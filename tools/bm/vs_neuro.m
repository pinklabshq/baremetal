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

#include <baremetal/neuro.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define NVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define NVS_PARTS 10u
#define NVS_TRIAL_SAMPLES 3
#define NVS_TRIAL_WARM_NS 8000000ull
#define NVS_SPIN_TIMEOUT_NS 60000000000ull
#define NVS_SETTLE_CALLS 8

typedef enum nvs_case {
    NVS_SNN = 0,
    NVS_HINES = 1,
    NVS_STDP = 2,
    NVS_SMATCH = 3,
    NVS_SLOC = 4,
    NVS_CONN = 5,
} nvs_case;

typedef enum nvs_cand {
    NC_GCD10 = 0,
    NC_VF_GCD = 1,
    NC_BLAS_GCD = 2,
    NC_LAP_BLAS = 3,
    NC_BLAS_VF = 4,
    NC_MG_EX1 = 5,
    NC_MG_EX1_EV = 6,
    NC_MG_EX0 = 7,
    NC_MG_EX0_EV = 8,
    NC_MG_L1 = 9,
    NC_MG_L1_EV = 10,
    NC_MG_L0 = 11,
    NC_MG_L0_EV = 12,
} nvs_cand;

static const char *nvs_cand_name(nvs_cand c)
{
    switch (c) {
    case NC_GCD10: return "gcd10";
    case NC_VF_GCD: return "vf+gcd10";
    case NC_BLAS_GCD: return "blas+gcd";
    case NC_LAP_BLAS: return "lap+blas";
    case NC_BLAS_VF: return "blas+vf";
    case NC_MG_EX1: return "ex1";
    case NC_MG_EX1_EV: return "ex1.ev";
    case NC_MG_EX0: return "ex0";
    case NC_MG_EX0_EV: return "ex0.ev";
    case NC_MG_L1: return "l1";
    case NC_MG_L1_EV: return "l1.ev";
    case NC_MG_L0: return "l0";
    case NC_MG_L0_EV: return "l0.ev";
    }
    return "unknown";
}

static int nvs_is_mpsg(nvs_cand c)
{
    return c >= NC_MG_EX1 && c <= NC_MG_L0_EV;
}

static id<MTLDevice> g_nvs_dev;
static id<MTLCommandQueue> g_nvs_queue;
static id<MTLSharedEvent> g_nvs_ev;
static uint64_t g_nvs_sig;

static bm_status open_nvs_metal(char *message, size_t message_size)
{
    if (g_nvs_dev != nil) return BM_OK;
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
    g_nvs_dev = dev;
    g_nvs_queue = q;
    g_nvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_nvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 0u ? bytes : 64u;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_nvs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_nvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_nvs_sig;
        [cb encodeSignalEvent:g_nvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_nvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > NVS_SPIN_TIMEOUT_NS) {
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

static int nvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double nvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), nvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double nvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void add_trial_str(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static uint64_t nvs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double nvs_u01(uint64_t *s)
{
    return (double)(nvs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double nvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static inline float nvs_exprel_inv(float u)
{
    if (fabsf(u) < 1e-2f) {
        const float u2 = u * u;
        return 1.0f + u * (0.5f + u * ((1.0f / 12.0f) - u2 * (1.0f / 720.0f)));
    }
    if (u < -80.0f) return 0.0f;
    if (u > 80.0f) return u;
    return u / (1.0f - expf(-u));
}

// ---------------------------------------------------------------------------
// ObjC-Managed Benchmark State (ARC-Safe & OOM-Safe Teardown)
// ---------------------------------------------------------------------------

@interface BmNeuroVsState : NSObject {
@public
    nvs_case kind;
    nvs_cand base_cand;
    bm_gpu_neuro *ours_ctx;
    dispatch_queue_t q_gcd;

    // Descriptors
    bm_neuro_snn_desc d_snn;
    bm_neuro_hines_desc d_hines;
    bm_neuro_stdp_desc d_stdp;
    bm_neuro_spike_match_desc d_sm;
    bm_neuro_source_loc_desc d_sloc;
    bm_neuro_connectome_desc d_conn;

    // Ours Metal buffers
    id<MTLBuffer> m_rp, m_ci, m_wt, m_inh, m_ie;
    id<MTLBuffer> m_vi, m_mi, m_hi, m_ni, m_gei, m_gii, m_rfi;
    id<MTLBuffer> m_vo, m_mo, m_ho, m_no, m_geo, m_gio, m_rfo, m_sco;

    id<MTLBuffer> m_par, m_gax, m_cm, m_gl, m_el, m_gsyn, m_esyn, m_iinj;

    id<MTLBuffer> m_uin, m_xin, m_presp, m_postsp, m_xpin, m_ypin;
    id<MTLBuffer> m_wout, m_uout, m_xout, m_xpout, m_ypout;

    id<MTLBuffer> m_rec, m_tpl, m_score, m_spcnt, m_spt, m_spk, m_spa;

    id<MTLBuffer> m_L, m_C, m_Y, m_J, m_norm;

    id<MTLBuffer> m_W, m_s0i, m_s1i, m_s0o, m_ord;

    // Base independent CPU inputs, outputs, and zero-malloc workspaces
    uint32_t *b_rp, *b_ci, *b_inh, *b_rfi, *b_rfo, *b_sco;
    uint32_t *b_presp, *b_postsp, *b_spcnt, *b_spt, *b_spk;
    int32_t *b_par;
    float *b_wt, *b_ie, *b_vi, *b_mi, *b_hi, *b_ni, *b_gei, *b_gii;
    float *b_vo, *b_mo, *b_ho, *b_no, *b_geo, *b_gio;
    float *b_gax, *b_cm, *b_gl, *b_el, *b_gsyn, *b_esyn, *b_iinj;
    float *b_uin, *b_xin, *b_xpin, *b_ypin, *b_wout, *b_uout, *b_xout;
    float *b_xpout, *b_ypout;
    float *b_rec, *b_tpl, *b_score, *b_spa;
    float *b_L, *b_C, *b_Y, *b_J, *b_norm;
    float *b_W, *b_WT, *b_s0i, *b_s1i, *b_s0o, *b_ord;

    // Zero-malloc scratch workspaces for CPU/Accelerate/GCD baselines
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7;
    uint32_t *wu0, *wu1, *wu2;

    // Independent MPSGraph buffers and compiled graphs
    MPSGraphDevice *mg_dev;
    MPSGraph *mg_l1, *mg_l0;
    MPSGraphExecutable *mg_ex_l1, *mg_ex_l0;
    NSArray<MPSGraphTensor *> *mg_ins_l1, *mg_outs_l1;
    NSArray<MPSGraphTensor *> *mg_ins_l0, *mg_outs_l0;
    NSArray<MPSGraphTensorData *> *mg_td_ins, *mg_td_outs;
    id<MTLBuffer> mg_b0, mg_b1, mg_b2;
    id<MTLBuffer> mg_o0, mg_o1, mg_o2, mg_o3;
}
@end

@implementation BmNeuroVsState
- (void)dealloc
{
    if (ours_ctx != NULL) {
        bm_gpu_neuro_free(ours_ctx);
        ours_ctx = NULL;
    }
    free(b_rp); free(b_ci); free(b_inh); free(b_rfi); free(b_rfo); free(b_sco);
    free(b_presp); free(b_postsp); free(b_spcnt); free(b_spt); free(b_spk);
    free(b_par);
    free(b_wt); free(b_ie); free(b_vi); free(b_mi); free(b_hi); free(b_ni);
    free(b_gei); free(b_gii);
    free(b_vo); free(b_mo); free(b_ho); free(b_no); free(b_geo); free(b_gio);
    free(b_gax); free(b_cm); free(b_gl); free(b_el); free(b_gsyn); free(b_esyn);
    free(b_iinj);
    free(b_uin); free(b_xin); free(b_xpin); free(b_ypin);
    free(b_wout); free(b_uout); free(b_xout); free(b_xpout); free(b_ypout);
    free(b_rec); free(b_tpl); free(b_score); free(b_spa);
    free(b_L); free(b_C); free(b_Y); free(b_J); free(b_norm);
    free(b_W); free(b_WT); free(b_s0i); free(b_s1i); free(b_s0o); free(b_ord);
    free(w0); free(w1); free(w2); free(w3); free(w4); free(w5); free(w6);
    free(w7);
    free(wu0); free(wu1); free(wu2);
}
@end

static void nvs_compile_mpsg_execs(BmNeuroVsState *st)
{
    if (!st->mg_dev || !st->mg_l1 || !st->mg_l0 || !st->mg_ins_l1 ||
        !st->mg_outs_l1 || !st->mg_td_ins) {
        return;
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f1 =
        [NSMutableDictionary dictionaryWithCapacity:st->mg_ins_l1.count];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *f0 =
        [NSMutableDictionary dictionaryWithCapacity:st->mg_ins_l0.count];
    for (NSUInteger i = 0u; i < st->mg_ins_l1.count; i++) {
        MPSGraphTensorData *td = st->mg_td_ins[i];
        MPSGraphShapedType *sh =
            [[MPSGraphShapedType alloc] initWithShape:td.shape
                                             dataType:td.dataType];
        f1[st->mg_ins_l1[i]] = sh;
        f0[st->mg_ins_l0[i]] = sh;
    }
    MPSGraphCompilationDescriptor *c1 =
        [[MPSGraphCompilationDescriptor alloc] init];
    c1.optimizationLevel = MPSGraphOptimizationLevel1;
    st->mg_ex_l1 = [st->mg_l1 compileWithDevice:st->mg_dev
                                          feeds:f1
                                  targetTensors:st->mg_outs_l1
                               targetOperations:nil
                          compilationDescriptor:c1];
    MPSGraphCompilationDescriptor *c0 =
        [[MPSGraphCompilationDescriptor alloc] init];
    c0.optimizationLevel = MPSGraphOptimizationLevel0;
    st->mg_ex_l0 = [st->mg_l0 compileWithDevice:st->mg_dev
                                          feeds:f0
                                  targetTensors:st->mg_outs_l0
                               targetOperations:nil
                          compilationDescriptor:c0];
}

static bm_status nvs_run_mpsg(BmNeuroVsState *st, nvs_cand c)
{
    @autoreleasepool {
        const int use_ev = (c == NC_MG_EX1_EV || c == NC_MG_EX0_EV ||
                            c == NC_MG_L1_EV || c == NC_MG_L0_EV);
        const int use_ex = (c == NC_MG_EX1 || c == NC_MG_EX1_EV ||
                            c == NC_MG_EX0 || c == NC_MG_EX0_EV);
        const int use_l1 = (c == NC_MG_EX1 || c == NC_MG_EX1_EV ||
                            c == NC_MG_L1 || c == NC_MG_L1_EV);
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_nvs_queue];
        if (!mcb) return BM_ERR_METAL;
        if (use_ex) {
            MPSGraphExecutable *ex = use_l1 ? st->mg_ex_l1 : st->mg_ex_l0;
            if (!ex) return BM_ERR_METAL;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:st->mg_td_ins
                         resultsArray:st->mg_td_outs
                  executionDescriptor:nil];
        } else {
            MPSGraph *g = use_l1 ? st->mg_l1 : st->mg_l0;
            NSArray<MPSGraphTensor *> *ins =
                use_l1 ? st->mg_ins_l1 : st->mg_ins_l0;
            NSArray<MPSGraphTensor *> *outs =
                use_l1 ? st->mg_outs_l1 : st->mg_outs_l0;
            if (!g || !ins || !outs) return BM_ERR_METAL;
            NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds =
                [NSMutableDictionary dictionaryWithCapacity:ins.count];
            NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
                [NSMutableDictionary dictionaryWithCapacity:outs.count];
            for (NSUInteger i = 0u; i < ins.count; i++) {
                feeds[ins[i]] = st->mg_td_ins[i];
            }
            for (NSUInteger i = 0u; i < outs.count; i++) {
                res[outs[i]] = st->mg_td_outs[i];
            }
            MPSGraphExecutionDescriptor *ed =
                [[MPSGraphExecutionDescriptor alloc] init];
            MPSGraphCompilationDescriptor *cd =
                [[MPSGraphCompilationDescriptor alloc] init];
            cd.optimizationLevel =
                use_l1 ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
            ed.compilationDescriptor = cd;
            [g encodeToCommandBuffer:mcb
                               feeds:feeds
                    targetOperations:nil
                   resultsDictionary:res
                 executionDescriptor:ed];
        }
        return wait_cb_nvs(mcb.commandBuffer, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Hodgkin-Huxley CSR SNN (10-core GCD and GCD + vForce)
// ---------------------------------------------------------------------------

static bm_status base_snn_run_cpu(BmNeuroVsState *st, int use_vforce)
{
    const bm_neuro_snn_desc *d = &st->d_snn;
    const uint32_t N = d->n_neurons, T = d->n_steps;
    const float dt = d->dt, cm = d->c_m, gl = d->g_l, el = d->e_l;
    const float gna = d->g_na, ena = d->e_na, gk = d->g_k, ek = d->e_k;
    const float eexc = d->e_exc, einh = d->e_inh;
    const float dece = expf(-dt / d->tau_exc), deci = expf(-dt / d->tau_inh);
    const float dt_cm = dt / cm, vth = d->v_thresh;
    const uint32_t ref_steps = d->refrac_steps;

    memcpy(st->b_vo, st->b_vi, (size_t)N * sizeof(float));
    memcpy(st->b_mo, st->b_mi, (size_t)N * sizeof(float));
    memcpy(st->b_ho, st->b_hi, (size_t)N * sizeof(float));
    memcpy(st->b_no, st->b_ni, (size_t)N * sizeof(float));
    memcpy(st->b_geo, st->b_gei, (size_t)N * sizeof(float));
    memcpy(st->b_gio, st->b_gii, (size_t)N * sizeof(float));
    memcpy(st->b_rfo, st->b_rfi, (size_t)N * sizeof(uint32_t));
    memset(st->b_sco, 0, (size_t)N * sizeof(uint32_t));

    const uint32_t parts = N < NVS_PARTS ? N : NVS_PARTS;
    for (uint32_t step = 0u; step < T; step++) {
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t i0 = (uint32_t)((uint64_t)p * N / parts);
            const uint32_t i1 = (uint32_t)((uint64_t)(p + 1u) * N / parts);
            const uint32_t len = i1 - i0;
            uint32_t *slist = st->wu0 + i0;
            uint32_t nsp = 0u;
            if (use_vforce && len > 0u) {
                float *ex_v = st->w0 + i0;
                float *ex_bm = st->w1 + i0;
                float *ex_ah = st->w2 + i0;
                float *ex_bh = st->w3 + i0;
                float *ex_bn = st->w4 + i0;
                float *ex_sm = st->w5 + i0;
                float *ex_sh = st->w6 + i0;
                float *ex_sn = st->w7 + i0;
                for (uint32_t k = 0u; k < len; k++) {
                    const uint32_t i = i0 + k;
                    const float vv = st->b_vo[i], vm = st->b_mo[i];
                    const float vh = st->b_ho[i], vn = st->b_no[i];
                    const float vge = st->b_geo[i], vgi = st->b_gio[i];
                    const float gna_e = gna * vm * vm * vm * vh;
                    const float gk_e = gk * vn * vn * vn * vn;
                    const float gtot = gl + gna_e + gk_e + vge + vgi;
                    ex_v[k] = -gtot * dt_cm;
                    const float vp65 = vv + 65.0f;
                    ex_bm[k] = fminf(-vp65 / 18.0f, 40.0f);
                    ex_ah[k] = fminf(-vp65 * 0.05f, 40.0f);
                    ex_bh[k] = fminf(-(vv + 35.0f) * 0.1f, 40.0f);
                    ex_bn[k] = fminf(-vp65 * 0.0125f, 40.0f);
                }
                int cnt = (int)len;
                vvexpf(ex_v, ex_v, &cnt);
                vvexpf(ex_bm, ex_bm, &cnt);
                vvexpf(ex_ah, ex_ah, &cnt);
                vvexpf(ex_bh, ex_bh, &cnt);
                vvexpf(ex_bn, ex_bn, &cnt);
                for (uint32_t k = 0u; k < len; k++) {
                    const uint32_t i = i0 + k;
                    const float vv = st->b_vo[i];
                    const float am = nvs_exprel_inv((vv + 40.0f) * 0.1f);
                    const float bm = 4.0f * ex_bm[k];
                    const float ah = 0.07f * ex_ah[k];
                    const float bh = 1.0f / (1.0f + ex_bh[k]);
                    const float an = 0.1f * nvs_exprel_inv((vv + 55.0f) * 0.1f);
                    const float bn = 0.125f * ex_bn[k];
                    ex_sm[k] = -(am + bm) * dt;
                    ex_sh[k] = -(ah + bh) * dt;
                    ex_sn[k] = -(an + bn) * dt;
                    ex_bm[k] = am / fmaxf(am + bm, 1e-30f);
                    ex_ah[k] = ah / fmaxf(ah + bh, 1e-30f);
                    ex_bn[k] = an / fmaxf(an + bn, 1e-30f);
                }
                vvexpf(ex_sm, ex_sm, &cnt);
                vvexpf(ex_sh, ex_sh, &cnt);
                vvexpf(ex_sn, ex_sn, &cnt);
                for (uint32_t k = 0u; k < len; k++) {
                    const uint32_t i = i0 + k;
                    const float vv = st->b_vo[i], vm = st->b_mo[i];
                    const float vh = st->b_ho[i], vn = st->b_no[i];
                    const float vge = st->b_geo[i], vgi = st->b_gio[i];
                    const float gna_e = gna * vm * vm * vm * vh;
                    const float gk_e = gk * vn * vn * vn * vn;
                    const float gtot = gl + gna_e + gk_e + vge + vgi;
                    const float idrv = st->b_ie[i] + gl * el + gna_e * ena +
                                       gk_e * ek + vge * eexc + vgi * einh;
                    const float x = gtot * dt_cm;
                    float vnew;
                    if (x < 1e-4f) {
                        vnew = vv + (idrv - gtot * vv) * dt_cm *
                                        (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
                    } else {
                        const float vinf = idrv / gtot;
                        vnew = vinf + (vv - vinf) * ex_v[k];
                    }
                    const float mnew =
                        fminf(fmaxf(ex_bm[k] + (vm - ex_bm[k]) * ex_sm[k], 0.0f), 1.0f);
                    const float hnew =
                        fminf(fmaxf(ex_ah[k] + (vh - ex_ah[k]) * ex_sh[k], 0.0f), 1.0f);
                    const float nnew =
                        fminf(fmaxf(ex_bn[k] + (vn - ex_bn[k]) * ex_sn[k], 0.0f), 1.0f);
                    st->b_vo[i] = vnew;
                    st->b_mo[i] = mnew;
                    st->b_ho[i] = hnew;
                    st->b_no[i] = nnew;
                    st->b_geo[i] = vge * dece;
                    st->b_gio[i] = vgi * deci;
                    if (st->b_rfo[i] > 0u) {
                        st->b_rfo[i] -= 1u;
                    } else if (vv < vth && vnew >= vth) {
                        st->b_sco[i] += 1u;
                        st->b_rfo[i] = ref_steps;
                        slist[nsp++] = i;
                    }
                }
            } else {
                for (uint32_t i = i0; i < i1; i++) {
                    const float vv = st->b_vo[i], vm = st->b_mo[i];
                    const float vh = st->b_ho[i], vn = st->b_no[i];
                    const float vge = st->b_geo[i], vgi = st->b_gio[i];
                    const float gna_e = gna * vm * vm * vm * vh;
                    const float gk_e = gk * vn * vn * vn * vn;
                    const float gtot = gl + gna_e + gk_e + vge + vgi;
                    const float idrv = st->b_ie[i] + gl * el + gna_e * ena +
                                       gk_e * ek + vge * eexc + vgi * einh;
                    const float x = gtot * dt_cm;
                    float vnew;
                    if (x < 1e-4f) {
                        vnew = vv + (idrv - gtot * vv) * dt_cm *
                                        (1.0f - 0.5f * x + (1.0f / 6.0f) * x * x);
                    } else {
                        const float vinf = idrv / gtot;
                        vnew = vinf + (vv - vinf) * expf(-x);
                    }
                    const float am = nvs_exprel_inv((vv + 40.0f) * 0.1f);
                    const float vp65 = vv + 65.0f;
                    const float bm = 4.0f * expf(fminf(-vp65 / 18.0f, 40.0f));
                    const float ah = 0.07f * expf(fminf(-vp65 * 0.05f, 40.0f));
                    const float bh =
                        1.0f / (1.0f + expf(fminf(-(vv + 35.0f) * 0.1f, 40.0f)));
                    const float an = 0.1f * nvs_exprel_inv((vv + 55.0f) * 0.1f);
                    const float bn = 0.125f * expf(fminf(-vp65 * 0.0125f, 40.0f));
                    const float sm = am + bm, sh = ah + bh, sn = an + bn;
                    const float minf = am / fmaxf(sm, 1e-30f);
                    const float hinf = ah / fmaxf(sh, 1e-30f);
                    const float ninf = an / fmaxf(sn, 1e-30f);
                    const float mnew =
                        fminf(fmaxf(minf + (vm - minf) * expf(-sm * dt), 0.0f), 1.0f);
                    const float hnew =
                        fminf(fmaxf(hinf + (vh - hinf) * expf(-sh * dt), 0.0f), 1.0f);
                    const float nnew =
                        fminf(fmaxf(ninf + (vn - ninf) * expf(-sn * dt), 0.0f), 1.0f);
                    st->b_vo[i] = vnew;
                    st->b_mo[i] = mnew;
                    st->b_ho[i] = hnew;
                    st->b_no[i] = nnew;
                    st->b_geo[i] = vge * dece;
                    st->b_gio[i] = vgi * deci;
                    if (st->b_rfo[i] > 0u) {
                        st->b_rfo[i] -= 1u;
                    } else if (vv < vth && vnew >= vth) {
                        st->b_sco[i] += 1u;
                        st->b_rfo[i] = ref_steps;
                        slist[nsp++] = i;
                    }
                }
            }
            st->wu1[p] = nsp;
        });
        for (uint32_t p = 0u; p < parts; p++) {
            const uint32_t i0 = (uint32_t)((uint64_t)p * N / parts);
            const uint32_t nsp = st->wu1[p];
            const uint32_t *slist = st->wu0 + i0;
            for (uint32_t k = 0u; k < nsp; k++) {
                const uint32_t pre = slist[k];
                const uint32_t e0 = st->b_rp[pre], e1 = st->b_rp[pre + 1u];
                for (uint32_t e = e0; e < e1; e++) {
                    const uint32_t post = st->b_ci[e];
                    if (st->b_inh[e] != 0u) st->b_gio[post] += st->b_wt[e];
                    else st->b_geo[post] += st->b_wt[e];
                }
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baseline: Zero-Malloc 10-Core GCD Branched-Tree Hines Solver
// ---------------------------------------------------------------------------

static bm_status base_hines_run_gcd(BmNeuroVsState *st)
{
    const bm_neuro_hines_desc *d = &st->d_hines;
    const uint32_t B = d->n_trees, C = d->n_compartments, T = d->n_steps;
    const float inv_th_dt = 2.0f / d->dt; // Crank-Nicolson theta = 0.5
    const uint32_t parts = B < NVS_PARTS ? B : NVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t b0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t b1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        float *diag = st->w0 + (size_t)p * C;
        float *invd = st->w1 + (size_t)p * C;
        float *fac  = st->w2 + (size_t)p * C;
        float *ff   = st->w3 + (size_t)p * C;
        float *cma  = st->w4 + (size_t)p * C;
        float *rhs  = st->w5 + (size_t)p * C;
        for (uint32_t b = b0; b < b1; b++) {
            const size_t off = (size_t)b * C;
            const float *ga = st->b_gax + off;
            const float *cm = st->b_cm + off;
            const float *gl = st->b_gl + off;
            const float *el = st->b_el + off;
            const float *gs = st->b_gsyn + off;
            const float *es = st->b_esyn + off;
            const float *ij = st->b_iinj + off;
            float *v = st->b_vo + off;
            memcpy(v, st->b_vi + off, (size_t)C * sizeof(float));
            for (uint32_t i = 0u; i < C; i++) {
                const float g_a = i > 0u ? ga[i] : 0.0f;
                const float c_i = cm[i] * inv_th_dt;
                cma[i] = c_i;
                diag[i] = c_i + gl[i] + gs[i] + g_a;
                ff[i] = gl[i] * el[i] + gs[i] * es[i] + ij[i];
            }
            for (uint32_t i = 1u; i < C; i++) {
                diag[(uint32_t)st->b_par[i]] += ga[i];
            }
            for (uint32_t i = C - 1u; i >= 1u; i--) {
                const uint32_t pr = (uint32_t)st->b_par[i];
                const float di = diag[i], gi = ga[i];
                const float f = gi / di;
                fac[i] = f;
                diag[pr] = (diag[pr] - gi) + gi * ((di - gi) / di);
            }
            for (uint32_t i = 0u; i < C; i++) invd[i] = 1.0f / diag[i];
            for (uint32_t step = 0u; step < T; step++) {
                for (uint32_t i = 0u; i < C; i++) rhs[i] = cma[i] * v[i] + ff[i];
                for (uint32_t i = C - 1u; i >= 1u; i--) {
                    rhs[(uint32_t)st->b_par[i]] += fac[i] * rhs[i];
                }
                rhs[0] *= invd[0];
                for (uint32_t i = 1u; i < C; i++) {
                    rhs[i] = (rhs[i] + ga[i] * rhs[(uint32_t)st->b_par[i]]) * invd[i];
                }
                for (uint32_t i = 0u; i < C; i++) v[i] = 2.0f * rhs[i] - v[i];
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baseline: Zero-Malloc 10-Core GCD Pair-Based STDP + Tsodyks-Markram
// ---------------------------------------------------------------------------

static bm_status base_stdp_run_gcd(BmNeuroVsState *st)
{
    const bm_neuro_stdp_desc *d = &st->d_stdp;
    const uint32_t N = d->n_neurons, E = d->n_synapses, T = d->n_steps;
    const uint32_t words = (N + 31u) >> 5u;
    const float dp = expf(-d->dt / d->tau_plus);
    const float dm = expf(-d->dt / d->tau_minus);
    const float drec = expf(-d->dt / d->tm_tau_rec);
    const float dfac = expf(-d->dt / d->tm_tau_fac);
    const float drec_all = expf(-(float)T * d->dt / d->tm_tau_rec);
    const float dfac_all = expf(-(float)T * d->dt / d->tm_tau_fac);
    const float ap = d->a_plus, am = d->a_minus, wmin = d->w_min, wmax = d->w_max;
    const float u0 = d->tm_u0;
    const int fast32 = (T <= 32u);

    const uint32_t parts_n = N < NVS_PARTS ? N : NVS_PARTS;
    dispatch_apply(parts_n, st->q_gcd, ^(size_t p) {
        const uint32_t i0 = (uint32_t)((uint64_t)p * N / parts_n);
        const uint32_t i1 = (uint32_t)((uint64_t)(p + 1u) * N / parts_n);
        for (uint32_t i = i0; i < i1; i++) {
            const uint32_t wi = i >> 5u, bi = 1u << (i & 31u);
            float x = st->b_xpin[i], y = st->b_ypin[i];
            uint32_t pm = 0u, qm = 0u;
            for (uint32_t t = 0u; t < T; t++) {
                x *= dp;
                y *= dm;
                st->w0[(size_t)t * N + i] = x;
                st->w1[(size_t)t * N + i] = y;
                const uint32_t sp = st->b_presp[(size_t)t * words + wi] & bi;
                const uint32_t sq = st->b_postsp[(size_t)t * words + wi] & bi;
                if (sp) { x += 1.0f; if (fast32) pm |= (1u << t); }
                if (sq) { y += 1.0f; if (fast32) qm |= (1u << t); }
            }
            st->b_xpout[i] = x;
            st->b_ypout[i] = y;
            if (fast32) { st->wu0[i] = pm; st->wu1[i] = qm; }
        }
    });

    const uint32_t parts_e = E < NVS_PARTS ? E : NVS_PARTS;
    dispatch_apply(parts_e, st->q_gcd, ^(size_t p) {
        const uint32_t e0 = (uint32_t)((uint64_t)p * E / parts_e);
        const uint32_t e1 = (uint32_t)((uint64_t)(p + 1u) * E / parts_e);
        // Binary search initial row
        uint32_t lo = 0u, hi = N;
        while (lo + 1u < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (st->b_rp[mid] <= e0) lo = mid; else hi = mid;
        }
        uint32_t row = lo;
        for (uint32_t e = e0; e < e1; e++) {
            while (row + 1u < N && e >= st->b_rp[row + 1u]) row++;
            const uint32_t col = st->b_ci[e];
            float w = st->b_wt[e], u = st->b_uin[e], x = st->b_xin[e];
            if (fast32) {
                const uint32_t pm = st->wu0[row], qm = st->wu1[col];
                uint32_t act = pm | qm;
                if (act == 0u) {
                    w = fminf(fmaxf(w, wmin), wmax);
                } else {
                    while (act != 0u) {
                        const uint32_t t = (uint32_t)__builtin_ctz(act);
                        act &= act - 1u;
                        const uint32_t bit = 1u << t;
                        if (pm & bit) w -= am * st->w1[(size_t)t * N + col];
                        if (qm & bit) w += ap * st->w0[(size_t)t * N + row];
                        w = fminf(fmaxf(w, wmin), wmax);
                    }
                }
                if (pm == 0u) {
                    u = u0 + (u - u0) * dfac_all;
                    x = 1.0f + (x - 1.0f) * drec_all;
                } else {
                    for (uint32_t t = 0u; t < T; t++) {
                        u = u0 + (u - u0) * dfac;
                        x = 1.0f + (x - 1.0f) * drec;
                        if (pm & (1u << t)) {
                            u += u0 * (1.0f - u);
                            x *= (1.0f - u);
                        }
                    }
                }
            } else {
                const uint32_t rw = row >> 5u, rb = 1u << (row & 31u);
                const uint32_t cw = col >> 5u, cb = 1u << (col & 31u);
                for (uint32_t t = 0u; t < T; t++) {
                    const uint32_t sp = st->b_presp[(size_t)t * words + rw] & rb;
                    const uint32_t sq = st->b_postsp[(size_t)t * words + cw] & cb;
                    if (sp) w -= am * st->w1[(size_t)t * N + col];
                    if (sq) w += ap * st->w0[(size_t)t * N + row];
                    w = fminf(fmaxf(w, wmin), wmax);
                    u = u0 + (u - u0) * dfac;
                    x = 1.0f + (x - 1.0f) * drec;
                    if (sp) { u += u0 * (1.0f - u); x *= (1.0f - u); }
                }
            }
            st->b_wout[e] = w;
            st->b_uout[e] = u;
            st->b_xout[e] = x;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: Multi-Channel Probe Spike Template Matching + NMS
// ---------------------------------------------------------------------------

static void base_sm_nms_from_best(const float *best_sc, const uint32_t *best_k,
                                  const float *norms, uint32_t t_out,
                                  uint32_t R, float thresh, uint32_t max_sp,
                                  uint32_t *cnt_out, uint32_t *t_arr,
                                  uint32_t *k_arr, float *a_arr)
{
    uint32_t cnt = 0u;
    for (uint32_t t = 0u; t < t_out; t++) {
        const float s = best_sc[t];
        if (s < thresh) continue;
        const uint32_t lo = t > R ? (t - R) : 0u;
        const uint32_t hi = (t + R < t_out) ? (t + R) : (t_out - 1u);
        int ok = 1;
        for (uint32_t j = lo; j < t; j++) {
            if (best_sc[j] >= s) { ok = 0; break; }
        }
        for (uint32_t j = t + 1u; j <= hi && ok; j++) {
            if (best_sc[j] > s) { ok = 0; break; }
        }
        if (ok) {
            if (cnt < max_sp) {
                const uint32_t k = best_k[t];
                t_arr[cnt] = t;
                k_arr[cnt] = k;
                a_arr[cnt] = s / norms[k];
            }
            cnt++;
        }
    }
    *cnt_out = cnt;
}

static bm_status base_sm_run_cpu(BmNeuroVsState *st, int use_blas)
{
    const bm_neuro_spike_match_desc *d = &st->d_sm;
    const uint32_t C = d->n_channels, T = d->n_samples;
    const uint32_t K = d->n_templates, W = d->width;
    const uint32_t t_out = T - W + 1u;
    float *norms = st->w0;
    for (uint32_t k = 0u; k < K; k++) {
        const float *tp = st->b_tpl + (size_t)k * C * W;
        float ssq = 0.0f;
        vDSP_svesq(tp, 1, &ssq, (vDSP_Length)((size_t)C * W));
        norms[k] = sqrtf(ssq);
    }

    if (use_blas) {
        // Pack normalized templates into [W][K][C] and accumulate per-lag cblas_sgemm
        // S_kt[K x t_out] = sum_{tau=0}^{W-1} Phi_tau[K x C] @ X[:, tau..tau+t_out)[C x t_out]
        float *phi_wkc = st->w1;
        float *score_kt = st->w2;
        for (uint32_t tau = 0u; tau < W; tau++) {
            float *dst = phi_wkc + (size_t)tau * K * C;
            for (uint32_t k = 0u; k < K; k++) {
                const float invn = 1.0f / norms[k];
                for (uint32_t c = 0u; c < C; c++) {
                    dst[(size_t)k * C + c] =
                        st->b_tpl[((size_t)k * C + c) * W + tau] * invn;
                }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)K,
                        (int)t_out, (int)C, 1.0f, dst, (int)C,
                        st->b_rec + tau, (int)T, tau == 0u ? 0.0f : 1.0f,
                        score_kt, (int)t_out);
        }
        // Transpose [K][t_out] -> [t_out][K] and compute argmax in parallel
        const uint32_t parts = t_out < NVS_PARTS ? t_out : NVS_PARTS;
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t t0 = (uint32_t)((uint64_t)p * t_out / parts);
            const uint32_t t1 = (uint32_t)((uint64_t)(p + 1u) * t_out / parts);
            for (uint32_t t = t0; t < t1; t++) {
                float *row = st->b_score + (size_t)t * K;
                float mx = -FLT_MAX;
                uint32_t mk = 0u;
                for (uint32_t k = 0u; k < K; k++) {
                    const float v = score_kt[(size_t)k * t_out + t];
                    row[k] = v;
                    if (v > mx) { mx = v; mk = k; }
                }
                st->w3[t] = mx;
                st->wu0[t] = mk;
            }
        });
    } else {
        float *phi_n = st->w1;
        for (uint32_t k = 0u; k < K; k++) {
            const float invn = 1.0f / norms[k];
            const size_t base = (size_t)k * C * W;
            for (size_t i = 0u; i < (size_t)C * W; i++) {
                phi_n[base + i] = st->b_tpl[base + i] * invn;
            }
        }
        const uint32_t parts = t_out < NVS_PARTS ? t_out : NVS_PARTS;
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t t0 = (uint32_t)((uint64_t)p * t_out / parts);
            const uint32_t t1 = (uint32_t)((uint64_t)(p + 1u) * t_out / parts);
            for (uint32_t t = t0; t < t1; t++) {
                float *row = st->b_score + (size_t)t * K;
                float mx = -FLT_MAX;
                uint32_t mk = 0u;
                for (uint32_t k = 0u; k < K; k++) {
                    const float *tp = phi_n + (size_t)k * C * W;
                    float sum = 0.0f;
                    for (uint32_t c = 0u; c < C; c++) {
                        const float *xr = st->b_rec + (size_t)c * T + t;
                        const float *tr = tp + (size_t)c * W;
                        for (uint32_t tau = 0u; tau < W; tau++) {
                            sum += xr[tau] * tr[tau];
                        }
                    }
                    row[k] = sum;
                    if (sum > mx) { mx = sum; mk = k; }
                }
                st->w3[t] = mx;
                st->wu0[t] = mk;
            }
        });
    }
    base_sm_nms_from_best(st->w3, st->wu0, norms, t_out, d->nms_radius,
                          d->threshold, d->max_spikes, st->b_spcnt, st->b_spt,
                          st->b_spk, st->b_spa);
    return BM_OK;
}

static void build_sm_mpsgraph(BmNeuroVsState *st, MPSGraph *g,
                              NSArray<MPSGraphTensor *> * __strong *ins_out,
                              NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger C = (NSInteger)st->d_sm.n_channels;
    const NSInteger T = (NSInteger)st->d_sm.n_samples;
    const NSInteger K = (NSInteger)st->d_sm.n_templates;
    const NSInteger W = (NSInteger)st->d_sm.width;
    const NSInteger TO = T - W + 1;
    MPSGraphTensor *t_x = [g placeholderWithShape:@[@1, @(C), @1, @(T)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"rec"];
    MPSGraphTensor *t_p = [g placeholderWithShape:@[@(K), @(C), @1, @(W)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"tpl"];
    MPSGraphTensor *p2 = [g squareWithTensor:t_p name:nil];
    MPSGraphTensor *ssq = [g reductionSumWithTensor:p2 axes:@[@1, @2, @3] name:nil];
    MPSGraphTensor *nrm = [g squareRootWithTensor:ssq name:nil];
    MPSGraphTensor *pn = [g divisionWithPrimaryTensor:t_p secondaryTensor:nrm name:nil];
    MPSGraphConvolution2DOpDescriptor *cd =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1
                          strideInY:1
                    dilationRateInX:1
                    dilationRateInY:1
                             groups:1
                       paddingStyle:MPSGraphPaddingStyleTF_VALID
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *cv = [g convolution2DWithSourceTensor:t_x
                                            weightsTensor:pn
                                               descriptor:cd
                                                     name:nil];
    MPSGraphTensor *cv2 = [g reshapeTensor:cv withShape:@[@(K), @(TO)] name:nil];
    MPSGraphTensor *sc = [g transposeTensor:cv2 dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *b_sc = [g reshapeTensor:[g reductionMaximumWithTensor:sc axis:1 name:nil]
                                  withShape:@[@(TO)]
                                       name:nil];
    MPSGraphTensor *b_k = [g reshapeTensor:[g reductionArgMaximumWithTensor:sc axis:1 name:nil]
                                 withShape:@[@(TO)]
                                      name:nil];
    MPSGraphTensor *nrm1 = [g reshapeTensor:nrm withShape:@[@(K)] name:nil];
    *ins_out = @[t_x, t_p];
    *outs_out = @[sc, b_sc, b_k, nrm1];
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: EEG/MEG Inverse Source Localization (sLORETA)
// ---------------------------------------------------------------------------

static bm_status base_sloc_run_cpu(BmNeuroVsState *st, int use_lap_blas)
{
    const bm_neuro_source_loc_desc *d = &st->d_sloc;
    const uint32_t M = d->n_sensors, D = d->n_dipoles, B = d->n_timepoints;
    const float lam = d->lambda;
    float *G = st->w0;      // [M x M]
    float *X = st->w1;      // [M x B]
    float *V = st->w2;      // [M x D]

    if (use_lap_blas) {
        // Build G = L @ L^T + lambda * sym(C) in column-major (= row-major for symmetric!)
        for (uint32_t i = 0u; i < M; i++) {
            for (uint32_t j = 0u; j < M; j++) {
                G[(size_t)i * M + j] =
                    0.5f * lam * (st->b_C[(size_t)i * M + j] + st->b_C[(size_t)j * M + i]);
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)M, (int)M,
                    (int)D, 1.0f, st->b_L, (int)D, st->b_L, (int)D, 1.0f, G, (int)M);
        // Symmetric G is identical in col-major; factor U^T U (so row-major lower R = U^T)
        // Call $NEWLAPACK spotrf_("U", ...) so upper triangle in col-major = lower triangle R in row-major!
        __LAPACK_int m_i = (__LAPACK_int)M, info = 0;
        char uplo = 'U';
        spotrf_(&uplo, &m_i, G, &m_i, &info);
        if (info != 0) return BM_ERR_RANGE;
        // Now row-major lower triangle of G is R (G_orig = R * R^T).
        // Solve R * R^T * X = Y using cblas_strsm (CblasRowMajor)!
        memcpy(X, st->b_Y, (size_t)M * B * sizeof(float));
        cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                    CblasNonUnit, (int)M, (int)B, 1.0f, G, (int)M, X, (int)B);
        cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans,
                    CblasNonUnit, (int)M, (int)B, 1.0f, G, (int)M, X, (int)B);
        // Solve R * V = L for V = R^{-1} L
        memcpy(V, st->b_L, (size_t)M * D * sizeof(float));
        cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                    CblasNonUnit, (int)M, (int)D, 1.0f, G, (int)M, V, (int)D);
        // Raw J = L^T @ X
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)D, (int)B,
                    (int)M, 1.0f, st->b_L, (int)D, X, (int)B, 0.0f, st->b_J, (int)B);
        // Column norms of V and scale rows of J in parallel across 10 cores
        const uint32_t parts = D < NVS_PARTS ? D : NVS_PARTS;
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t d0 = (uint32_t)((uint64_t)p * D / parts);
            const uint32_t d1 = (uint32_t)((uint64_t)(p + 1u) * D / parts);
            for (uint32_t j = d0; j < d1; j++) {
                float ssq = 0.0f;
                for (uint32_t i = 0u; i < M; i++) {
                    const float v = V[(size_t)i * D + j];
                    ssq += v * v;
                }
                const float nrm = sqrtf(ssq);
                st->b_norm[j] = nrm;
                float *jrow = st->b_J + (size_t)j * B;
                if (nrm > 0.0f) {
                    const float inv = 1.0f / nrm;
                    for (uint32_t b = 0u; b < B; b++) jrow[b] *= inv;
                } else {
                    memset(jrow, 0, (size_t)B * sizeof(float));
                }
            }
        });
        return BM_OK;
    }

    // Zero-malloc 10-core GCD scalar sLORETA
    const uint32_t parts_m = M < NVS_PARTS ? M : NVS_PARTS;
    dispatch_apply(parts_m, st->q_gcd, ^(size_t p) {
        const uint32_t i0 = (uint32_t)((uint64_t)p * M / parts_m);
        const uint32_t i1 = (uint32_t)((uint64_t)(p + 1u) * M / parts_m);
        for (uint32_t i = i0; i < i1; i++) {
            const float *li = st->b_L + (size_t)i * D;
            for (uint32_t j = 0u; j <= i; j++) {
                const float *lj = st->b_L + (size_t)j * D;
                float sum = 0.0f;
                for (uint32_t k = 0u; k < D; k++) sum += li[k] * lj[k];
                const float csym =
                    0.5f * (st->b_C[(size_t)i * M + j] + st->b_C[(size_t)j * M + i]);
                G[(size_t)i * M + j] = sum + lam * csym;
                G[(size_t)j * M + i] = sum + lam * csym;
            }
        }
    });
    for (uint32_t j = 0u; j < M; j++) {
        float s = G[(size_t)j * M + j];
        for (uint32_t k = 0u; k < j; k++) s -= G[(size_t)j * M + k] * G[(size_t)j * M + k];
        if (!(s > 0.0f)) return BM_ERR_RANGE;
        const float dj = sqrtf(s);
        G[(size_t)j * M + j] = dj;
        for (uint32_t i = j + 1u; i < M; i++) {
            float t = G[(size_t)i * M + j];
            for (uint32_t k = 0u; k < j; k++) t -= G[(size_t)i * M + k] * G[(size_t)j * M + k];
            G[(size_t)i * M + j] = t / dj;
        }
    }
    const uint32_t parts_b = B < NVS_PARTS ? B : NVS_PARTS;
    dispatch_apply(parts_b, st->q_gcd, ^(size_t p) {
        const uint32_t b0 = (uint32_t)((uint64_t)p * B / parts_b);
        const uint32_t b1 = (uint32_t)((uint64_t)(p + 1u) * B / parts_b);
        for (uint32_t b = b0; b < b1; b++) {
            for (uint32_t i = 0u; i < M; i++) {
                float s = st->b_Y[(size_t)i * B + b];
                for (uint32_t k = 0u; k < i; k++) s -= G[(size_t)i * M + k] * X[(size_t)k * B + b];
                X[(size_t)i * B + b] = s / G[(size_t)i * M + i];
            }
            for (uint32_t ii = M; ii > 0u; ii--) {
                const uint32_t i = ii - 1u;
                float s = X[(size_t)i * B + b];
                for (uint32_t k = i + 1u; k < M; k++) s -= G[(size_t)k * M + i] * X[(size_t)k * B + b];
                X[(size_t)i * B + b] = s / G[(size_t)i * M + i];
            }
        }
    });
    const uint32_t parts_d = D < NVS_PARTS ? D : NVS_PARTS;
    dispatch_apply(parts_d, st->q_gcd, ^(size_t p) {
        const uint32_t d0 = (uint32_t)((uint64_t)p * D / parts_d);
        const uint32_t d1 = (uint32_t)((uint64_t)(p + 1u) * D / parts_d);
        float *tmp = st->w3 + (size_t)p * M;
        for (uint32_t j = d0; j < d1; j++) {
            float ssq = 0.0f;
            for (uint32_t i = 0u; i < M; i++) {
                float s = st->b_L[(size_t)i * D + j];
                for (uint32_t k = 0u; k < i; k++) s -= G[(size_t)i * M + k] * tmp[k];
                const float v = s / G[(size_t)i * M + i];
                tmp[i] = v;
                ssq += v * v;
            }
            const float nrm = sqrtf(ssq);
            st->b_norm[j] = nrm;
            float *jrow = st->b_J + (size_t)j * B;
            const float inv = nrm > 0.0f ? (1.0f / nrm) : 0.0f;
            for (uint32_t b = 0u; b < B; b++) {
                float acc = 0.0f;
                for (uint32_t i = 0u; i < M; i++) {
                    acc += st->b_L[(size_t)i * D + j] * X[(size_t)i * B + b];
                }
                jrow[b] = acc * inv;
            }
        }
    });
    return BM_OK;
}

static void build_sloc_mpsgraph(BmNeuroVsState *st, MPSGraph *g,
                                NSArray<MPSGraphTensor *> * __strong *ins_out,
                                NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger M = (NSInteger)st->d_sloc.n_sensors;
    const NSInteger D = (NSInteger)st->d_sloc.n_dipoles;
    const NSInteger B = (NSInteger)st->d_sloc.n_timepoints;
    MPSGraphTensor *t_L = [g placeholderWithShape:@[@(M), @(D)] dataType:MPSDataTypeFloat32 name:@"L"];
    MPSGraphTensor *t_C = [g placeholderWithShape:@[@(M), @(M)] dataType:MPSDataTypeFloat32 name:@"C"];
    MPSGraphTensor *t_Y = [g placeholderWithShape:@[@(M), @(B)] dataType:MPSDataTypeFloat32 name:@"Y"];
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *lam = [g constantWithScalar:(double)st->d_sloc.lambda dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *CT = [g transposeTensor:t_C dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *Csym = [g multiplicationWithPrimaryTensor:half
                                              secondaryTensor:[g additionWithPrimaryTensor:t_C secondaryTensor:CT name:nil]
                                                         name:nil];
    MPSGraphTensor *LT = [g transposeTensor:t_L dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *LLT = [g matrixMultiplicationWithPrimaryTensor:t_L secondaryTensor:LT name:nil];
    MPSGraphTensor *G = [g additionWithPrimaryTensor:LLT
                                     secondaryTensor:[g multiplicationWithPrimaryTensor:lam secondaryTensor:Csym name:nil]
                                                name:nil];
    MPSGraphTensor *Ginv = [g inverseOfTensor:G name:nil];
    MPSGraphTensor *X = [g matrixMultiplicationWithPrimaryTensor:Ginv secondaryTensor:t_Y name:nil];
    MPSGraphTensor *GinvL = [g matrixMultiplicationWithPrimaryTensor:Ginv secondaryTensor:t_L name:nil];
    MPSGraphTensor *diag = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:t_L secondaryTensor:GinvL name:nil]
                                                axis:0
                                                name:nil];
    MPSGraphTensor *nrm_row = [g squareRootWithTensor:[g maximumWithPrimaryTensor:diag secondaryTensor:zero name:nil] name:nil];
    MPSGraphTensor *nrm_col = [g reshapeTensor:nrm_row withShape:@[@(D), @1] name:nil];
    MPSGraphTensor *nrm_1d = [g reshapeTensor:nrm_row withShape:@[@(D)] name:nil];
    MPSGraphTensor *J_raw = [g matrixMultiplicationWithPrimaryTensor:LT secondaryTensor:X name:nil];
    MPSGraphTensor *J = [g divisionWithPrimaryTensor:J_raw secondaryTensor:nrm_col name:nil];
    *ins_out = @[t_L, t_C, t_Y];
    *outs_out = @[J, nrm_1d];
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Whole-Brain Coupled Kuramoto Connectome RK4
// ---------------------------------------------------------------------------

static bm_status base_conn_run_cpu(BmNeuroVsState *st, int use_blas_vf)
{
    const bm_neuro_connectome_desc *d = &st->d_conn;
    const uint32_t B = d->n_realizations, N = d->n_regions, T = d->n_steps;
    const float kn = d->coupling_k / (float)N;
    const float dt = d->dt, hh = 0.5f * dt, h6 = dt / 6.0f;

    if (use_blas_vf) {
        const size_t bn = (size_t)B * N;
        float *th = st->b_s0o;
        float *td = st->w0, *cs = st->w1, *sn = st->w2;
        float *wc = st->w3, *ws = st->w4;
        float *k1 = st->w5, *k2 = st->w6, *k3 = st->w7;
        memcpy(th, st->b_s0i, bn * sizeof(float));
        int cnt = (int)bn;
        for (uint32_t step = 0u; step < T; step++) {
            // Stage 1
            vvsincosf(sn, cs, th, &cnt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, sn, (int)N, st->b_WT, (int)N, 0.0f, ws, (int)N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, cs, (int)N, st->b_WT, (int)N, 0.0f, wc, (int)N);
            for (size_t i = 0u; i < bn; i++) {
                k1[i] = st->b_s1i[i] + kn * (cs[i] * ws[i] - sn[i] * wc[i]);
                td[i] = th[i] + hh * k1[i];
            }
            // Stage 2
            vvsincosf(sn, cs, td, &cnt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, sn, (int)N, st->b_WT, (int)N, 0.0f, ws, (int)N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, cs, (int)N, st->b_WT, (int)N, 0.0f, wc, (int)N);
            for (size_t i = 0u; i < bn; i++) {
                k2[i] = st->b_s1i[i] + kn * (cs[i] * ws[i] - sn[i] * wc[i]);
                td[i] = th[i] + hh * k2[i];
            }
            // Stage 3
            vvsincosf(sn, cs, td, &cnt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, sn, (int)N, st->b_WT, (int)N, 0.0f, ws, (int)N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, cs, (int)N, st->b_WT, (int)N, 0.0f, wc, (int)N);
            for (size_t i = 0u; i < bn; i++) {
                k3[i] = st->b_s1i[i] + kn * (cs[i] * ws[i] - sn[i] * wc[i]);
                td[i] = th[i] + dt * k3[i];
            }
            // Stage 4
            vvsincosf(sn, cs, td, &cnt);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, sn, (int)N, st->b_WT, (int)N, 0.0f, ws, (int)N);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)N, (int)N,
                        1.0f, cs, (int)N, st->b_WT, (int)N, 0.0f, wc, (int)N);
            for (size_t i = 0u; i < bn; i++) {
                const float k4 = st->b_s1i[i] + kn * (cs[i] * ws[i] - sn[i] * wc[i]);
                th[i] += h6 * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4);
            }
            vvsincosf(sn, cs, th, &cnt);
            for (uint32_t b = 0u; b < B; b++) {
                float sc = 0.0f, ss = 0.0f;
                const float *cb = cs + (size_t)b * N, *sb = sn + (size_t)b * N;
                for (uint32_t i = 0u; i < N; i++) { sc += cb[i]; ss += sb[i]; }
                const float r = hypotf(sc, ss) / (float)N;
                st->b_ord[(size_t)b * T + step] = fminf(fmaxf(r, 0.0f), 1.0f);
            }
        }
        return BM_OK;
    }

    const uint32_t parts = B < NVS_PARTS ? B : NVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t b0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t b1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        float *cs = st->w0 + (size_t)p * N;
        float *sn = st->w1 + (size_t)p * N;
        float *k1 = st->w2 + (size_t)p * N;
        float *k2 = st->w3 + (size_t)p * N;
        float *k3 = st->w4 + (size_t)p * N;
        float *td = st->w5 + (size_t)p * N;
        for (uint32_t b = b0; b < b1; b++) {
            float *th = st->b_s0o + (size_t)b * N;
            const float *om = st->b_s1i + (size_t)b * N;
            memcpy(th, st->b_s0i + (size_t)b * N, (size_t)N * sizeof(float));
            for (uint32_t step = 0u; step < T; step++) {
                for (uint32_t i = 0u; i < N; i++) { cs[i] = cosf(th[i]); sn[i] = sinf(th[i]); }
                for (uint32_t i = 0u; i < N; i++) {
                    float ws = 0.0f, wc = 0.0f;
                    const float *wr = st->b_W + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) { ws += wr[j] * sn[j]; wc += wr[j] * cs[j]; }
                    k1[i] = om[i] + kn * (cs[i] * ws - sn[i] * wc);
                    td[i] = th[i] + hh * k1[i];
                }
                for (uint32_t i = 0u; i < N; i++) { cs[i] = cosf(td[i]); sn[i] = sinf(td[i]); }
                for (uint32_t i = 0u; i < N; i++) {
                    float ws = 0.0f, wc = 0.0f;
                    const float *wr = st->b_W + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) { ws += wr[j] * sn[j]; wc += wr[j] * cs[j]; }
                    k2[i] = om[i] + kn * (cs[i] * ws - sn[i] * wc);
                    td[i] = th[i] + hh * k2[i];
                }
                for (uint32_t i = 0u; i < N; i++) { cs[i] = cosf(td[i]); sn[i] = sinf(td[i]); }
                for (uint32_t i = 0u; i < N; i++) {
                    float ws = 0.0f, wc = 0.0f;
                    const float *wr = st->b_W + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) { ws += wr[j] * sn[j]; wc += wr[j] * cs[j]; }
                    k3[i] = om[i] + kn * (cs[i] * ws - sn[i] * wc);
                    td[i] = th[i] + dt * k3[i];
                }
                for (uint32_t i = 0u; i < N; i++) { cs[i] = cosf(td[i]); sn[i] = sinf(td[i]); }
                float sc = 0.0f, ss = 0.0f;
                for (uint32_t i = 0u; i < N; i++) {
                    float ws = 0.0f, wc = 0.0f;
                    const float *wr = st->b_W + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) { ws += wr[j] * sn[j]; wc += wr[j] * cs[j]; }
                    const float k4 = om[i] + kn * (cs[i] * ws - sn[i] * wc);
                    th[i] += h6 * (k1[i] + 2.0f * k2[i] + 2.0f * k3[i] + k4);
                    sc += cosf(th[i]);
                    ss += sinf(th[i]);
                }
                const float r = hypotf(sc, ss) / (float)N;
                st->b_ord[(size_t)b * T + step] = fminf(fmaxf(r, 0.0f), 1.0f);
            }
        }
    });
    return BM_OK;
}

static void build_conn_mpsgraph(BmNeuroVsState *st, MPSGraph *g,
                                NSArray<MPSGraphTensor *> * __strong *ins_out,
                                NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger B = (NSInteger)st->d_conn.n_realizations;
    const NSInteger N = (NSInteger)st->d_conn.n_regions;
    const NSInteger T = (NSInteger)st->d_conn.n_steps;
    MPSGraphTensor *t_WT = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"WT"];
    MPSGraphTensor *t_th0 = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"th0"];
    MPSGraphTensor *t_om = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"om"];
    MPSGraphTensor *ord0 = [g constantWithScalar:0.0 shape:@[@(B), @(T)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *nIter = [g constantWithScalar:(double)T dataType:MPSDataTypeInt32];

    MPSGraphTensor *kn = [g constantWithScalar:(double)(st->d_conn.coupling_k / (float)N) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dt = [g constantWithScalar:(double)st->d_conn.dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hh = [g constantWithScalar:(double)(0.5f * st->d_conn.dt) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *h6 = [g constantWithScalar:(double)(st->d_conn.dt / 6.0f) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *invN = [g constantWithScalar:(1.0 / (double)N) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^deriv)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *t) {
        MPSGraphTensor *c = [g cosWithTensor:t name:nil];
        MPSGraphTensor *s = [g sinWithTensor:t name:nil];
        MPSGraphTensor *ws = [g matrixMultiplicationWithPrimaryTensor:s secondaryTensor:t_WT name:nil];
        MPSGraphTensor *wc = [g matrixMultiplicationWithPrimaryTensor:c secondaryTensor:t_WT name:nil];
        MPSGraphTensor *coup = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c secondaryTensor:ws name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:s secondaryTensor:wc name:nil]
                                                          name:nil];
        return [g additionWithPrimaryTensor:t_om
                            secondaryTensor:[g multiplicationWithPrimaryTensor:kn secondaryTensor:coup name:nil]
                                       name:nil];
    };

    NSArray<MPSGraphTensor *> *res =
        [g forLoopWithNumberOfIterations:nIter
                    initialBodyArguments:@[t_th0, ord0]
                                    body:^NSArray<MPSGraphTensor *> *(
                                        MPSGraphTensor *idx,
                                        NSArray<MPSGraphTensor *> *args) {
        MPSGraphTensor *th = args[0];
        MPSGraphTensor *ord = args[1];
        MPSGraphTensor *k1 = deriv(th);
        MPSGraphTensor *k2 = deriv([g additionWithPrimaryTensor:th secondaryTensor:[g multiplicationWithPrimaryTensor:hh secondaryTensor:k1 name:nil] name:nil]);
        MPSGraphTensor *k3 = deriv([g additionWithPrimaryTensor:th secondaryTensor:[g multiplicationWithPrimaryTensor:hh secondaryTensor:k2 name:nil] name:nil]);
        MPSGraphTensor *k4 = deriv([g additionWithPrimaryTensor:th secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:k3 name:nil] name:nil]);
        MPSGraphTensor *rk = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil]
                                                     name:nil];
        MPSGraphTensor *th_n = [g additionWithPrimaryTensor:th secondaryTensor:[g multiplicationWithPrimaryTensor:h6 secondaryTensor:rk name:nil] name:nil];
        MPSGraphTensor *sc = [g reductionSumWithTensor:[g cosWithTensor:th_n name:nil] axis:1 name:nil];
        MPSGraphTensor *ss = [g reductionSumWithTensor:[g sinWithTensor:th_n name:nil] axis:1 name:nil];
        MPSGraphTensor *r2 = [g additionWithPrimaryTensor:[g squareWithTensor:sc name:nil]
                                          secondaryTensor:[g squareWithTensor:ss name:nil]
                                                     name:nil];
        MPSGraphTensor *r = [g clampWithTensor:[g multiplicationWithPrimaryTensor:[g squareRootWithTensor:r2 name:nil] secondaryTensor:invN name:nil]
                                minValueTensor:zero
                                maxValueTensor:one
                                          name:nil];
        MPSGraphTensor *r_b1 = [g reshapeTensor:r withShape:@[@(B), @1] name:nil];
        MPSGraphTensor *idx_b1 = [g broadcastTensor:[g reshapeTensor:idx withShape:@[@1, @1] name:nil]
                                            toShape:@[@(B), @1]
                                               name:nil];
        MPSGraphTensor *ord_n = [g scatterAlongAxis:1
                                     withDataTensor:ord
                                      updatesTensor:r_b1
                                      indicesTensor:idx_b1
                                               mode:MPSGraphScatterModeSet
                                               name:nil];
        return @[th_n, ord_n];
    }
                                    name:@"kura_loop"];
    *ins_out = @[t_WT, t_th0, t_om];
    *outs_out = @[res[0], res[1]];
}

// ---------------------------------------------------------------------------
// Execution Dispatchers, Verifiers, Corrupters, and Sampling
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmNeuroVsState *st)
{
    switch (st->kind) {
    case NVS_SNN:
        return bm_gpu_neuro_snn_step_f32(
            st->ours_ctx, &st->d_snn,
            (__bridge void *)st->m_rp, (__bridge void *)st->m_ci,
            (__bridge void *)st->m_wt, (__bridge void *)st->m_inh,
            (__bridge void *)st->m_ie, (__bridge void *)st->m_vi,
            (__bridge void *)st->m_mi, (__bridge void *)st->m_hi,
            (__bridge void *)st->m_ni, NULL,
            (__bridge void *)st->m_gei, (__bridge void *)st->m_gii,
            (__bridge void *)st->m_rfi, (__bridge void *)st->m_vo,
            (__bridge void *)st->m_mo, (__bridge void *)st->m_ho,
            (__bridge void *)st->m_no, NULL,
            (__bridge void *)st->m_geo, (__bridge void *)st->m_gio,
            (__bridge void *)st->m_rfo, (__bridge void *)st->m_sco,
            NULL, NULL, NULL);
    case NVS_HINES:
        return bm_gpu_neuro_hines_f32(
            st->ours_ctx, &st->d_hines,
            (__bridge void *)st->m_par, (__bridge void *)st->m_gax,
            (__bridge void *)st->m_cm, (__bridge void *)st->m_gl,
            (__bridge void *)st->m_el, (__bridge void *)st->m_gsyn,
            (__bridge void *)st->m_esyn, (__bridge void *)st->m_iinj,
            (__bridge void *)st->m_vi, (__bridge void *)st->m_vo,
            NULL, NULL, NULL);
    case NVS_STDP:
        return bm_gpu_neuro_stdp_f32(
            st->ours_ctx, &st->d_stdp,
            (__bridge void *)st->m_rp, (__bridge void *)st->m_ci,
            (__bridge void *)st->m_wt, (__bridge void *)st->m_uin,
            (__bridge void *)st->m_xin, (__bridge void *)st->m_presp,
            (__bridge void *)st->m_postsp, (__bridge void *)st->m_xpin,
            (__bridge void *)st->m_ypin, (__bridge void *)st->m_wout,
            (__bridge void *)st->m_uout, (__bridge void *)st->m_xout,
            (__bridge void *)st->m_xpout, (__bridge void *)st->m_ypout,
            NULL, NULL);
    case NVS_SMATCH:
        return bm_gpu_neuro_spike_match_f32(
            st->ours_ctx, &st->d_sm,
            (__bridge void *)st->m_rec, (__bridge void *)st->m_tpl,
            (__bridge void *)st->m_score, (__bridge void *)st->m_spcnt,
            (__bridge void *)st->m_spt, (__bridge void *)st->m_spk,
            (__bridge void *)st->m_spa, NULL, NULL);
    case NVS_SLOC:
        return bm_gpu_neuro_source_loc_f32(
            st->ours_ctx, &st->d_sloc,
            (__bridge void *)st->m_L, (__bridge void *)st->m_C,
            (__bridge void *)st->m_Y, (__bridge void *)st->m_J,
            (__bridge void *)st->m_norm, NULL, NULL);
    case NVS_CONN:
        return bm_gpu_neuro_connectome_f32(
            st->ours_ctx, &st->d_conn,
            (__bridge void *)st->m_W, (__bridge void *)st->m_s0i,
            (__bridge void *)st->m_s1i, NULL, NULL,
            (__bridge void *)st->m_s0o, NULL,
            (__bridge void *)st->m_ord, NULL, NULL, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmNeuroVsState *st, nvs_cand c)
{
    switch (st->kind) {
    case NVS_SNN:
        return base_snn_run_cpu(st, c == NC_VF_GCD);
    case NVS_HINES:
        return base_hines_run_gcd(st);
    case NVS_STDP:
        return base_stdp_run_gcd(st);
    case NVS_SMATCH:
        if (nvs_is_mpsg(c)) {
            bm_status s = nvs_run_mpsg(st, c);
            if (s != BM_OK) return s;
            const bm_neuro_spike_match_desc *d = &st->d_sm;
            const uint32_t t_out = d->n_samples - d->width + 1u;
            base_sm_nms_from_best((const float *)st->mg_o1.contents,
                                  (const uint32_t *)st->mg_o2.contents,
                                  (const float *)st->mg_o3.contents, t_out,
                                  d->nms_radius, d->threshold, d->max_spikes,
                                  st->b_spcnt, st->b_spt, st->b_spk, st->b_spa);
            return BM_OK;
        }
        return base_sm_run_cpu(st, c == NC_BLAS_GCD);
    case NVS_SLOC:
        if (nvs_is_mpsg(c)) return nvs_run_mpsg(st, c);
        return base_sloc_run_cpu(st, c == NC_LAP_BLAS);
    case NVS_CONN:
        if (nvs_is_mpsg(c)) return nvs_run_mpsg(st, c);
        return base_conn_run_cpu(st, c == NC_BLAS_VF);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmNeuroVsState *st, int side, nvs_cand c)
{
    switch (st->kind) {
    case NVS_SNN:
        if (side == VS_OURS) ((float *)st->m_vo.contents)[0] = NAN;
        else st->b_vo[0] = NAN;
        break;
    case NVS_HINES:
        if (side == VS_OURS) ((float *)st->m_vo.contents)[0] = NAN;
        else st->b_vo[0] = NAN;
        break;
    case NVS_STDP:
        if (side == VS_OURS) ((float *)st->m_wout.contents)[0] = NAN;
        else st->b_wout[0] = NAN;
        break;
    case NVS_SMATCH:
        if (side == VS_OURS) ((float *)st->m_score.contents)[0] = NAN;
        else if (nvs_is_mpsg(c)) ((float *)st->mg_o0.contents)[0] = NAN;
        else st->b_score[0] = NAN;
        break;
    case NVS_SLOC:
        if (side == VS_OURS) ((float *)st->m_J.contents)[0] = NAN;
        else if (nvs_is_mpsg(c)) ((float *)st->mg_o0.contents)[0] = NAN;
        else st->b_J[0] = NAN;
        break;
    case NVS_CONN:
        if (side == VS_OURS) ((float *)st->m_s0o.contents)[0] = NAN;
        else if (nvs_is_mpsg(c)) ((float *)st->mg_o0.contents)[0] = NAN;
        else st->b_s0o[0] = NAN;
        break;
    }
}

static int verify_side(BmNeuroVsState *st, int side, nvs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       uint32_t ref_u0, char *msg, size_t msz)
{
    switch (st->kind) {
    case NVS_SNN: {
        const size_t N = st->d_snn.n_neurons;
        const float *vo = (side == VS_OURS) ? (const float *)st->m_vo.contents : st->b_vo;
        const float *mo = (side == VS_OURS) ? (const float *)st->m_mo.contents : st->b_mo;
        const uint32_t *sc = (side == VS_OURS) ? (const uint32_t *)st->m_sco.contents : st->b_sco;
        const double ev = nvs_rel_l2(vo, ref0, N);
        const double em = nvs_rel_l2(mo, ref1, N);
        uint64_t tot = 0ull;
        for (size_t i = 0u; i < N; i++) tot += sc[i];
        const uint64_t diff = tot > ref_u0 ? (tot - ref_u0) : (ref_u0 - tot);
        const uint64_t tol_sp = (ref_u0 / 100u) + 8u;
        const int ok = isfinite(ev) && isfinite(em) && ev < 2e-3 && em < 2e-3 &&
                       diff <= tol_sp;
        snprintf(msg, msz, "v_rel=%.3g m_rel=%.3g spikes=%llu/%u", ev, em,
                 (unsigned long long)tot, ref_u0);
        return ok;
    }
    case NVS_HINES: {
        const size_t bc = (size_t)st->d_hines.n_trees * st->d_hines.n_compartments;
        const float *vo = (side == VS_OURS) ? (const float *)st->m_vo.contents : st->b_vo;
        const double ev = nvs_rel_l2(vo, ref0, bc);
        const int ok = isfinite(ev) && ev < 1e-4;
        snprintf(msg, msz, "v_rel=%.3g", ev);
        return ok;
    }
    case NVS_STDP: {
        const size_t E = st->d_stdp.n_synapses;
        const size_t N = st->d_stdp.n_neurons;
        const float *wo = (side == VS_OURS) ? (const float *)st->m_wout.contents : st->b_wout;
        const float *uo = (side == VS_OURS) ? (const float *)st->m_uout.contents : st->b_uout;
        const float *xo = (side == VS_OURS) ? (const float *)st->m_xout.contents : st->b_xout;
        const float *xp = (side == VS_OURS) ? (const float *)st->m_xpout.contents : st->b_xpout;
        const double ew = nvs_rel_l2(wo, ref0, E);
        const double eu = nvs_rel_l2(uo, ref1, E);
        const double ex = nvs_rel_l2(xo, ref2, E);
        int fin = 1;
        for (size_t i = 0u; i < N; i++) if (!isfinite(xp[i])) { fin = 0; break; }
        const int ok = fin && isfinite(ew) && isfinite(eu) && isfinite(ex) &&
                       ew < 1e-4 && eu < 1e-4 && ex < 1e-4;
        snprintf(msg, msz, "w=%.3g u=%.3g x=%.3g", ew, eu, ex);
        return ok;
    }
    case NVS_SMATCH: {
        const size_t t_out = st->d_sm.n_samples - st->d_sm.width + 1u;
        const size_t n_sc = t_out * st->d_sm.n_templates;
        const float *sc = (side == VS_OURS)
                              ? (const float *)st->m_score.contents
                              : (nvs_is_mpsg(c) ? (const float *)st->mg_o0.contents
                                                : st->b_score);
        const uint32_t cnt = (side == VS_OURS)
                                 ? ((const uint32_t *)st->m_spcnt.contents)[0]
                                 : st->b_spcnt[0];
        const double es = nvs_rel_l2(sc, ref0, n_sc);
        const uint32_t diff = cnt > ref_u0 ? (cnt - ref_u0) : (ref_u0 - cnt);
        const int ok = isfinite(es) && es < 5e-4 && diff <= 2u;
        snprintf(msg, msz, "score_rel=%.3g spikes=%u/%u", es, cnt, ref_u0);
        return ok;
    }
    case NVS_SLOC: {
        const size_t db = (size_t)st->d_sloc.n_dipoles * st->d_sloc.n_timepoints;
        const size_t D = st->d_sloc.n_dipoles;
        const float *J = (side == VS_OURS)
                             ? (const float *)st->m_J.contents
                             : (nvs_is_mpsg(c) ? (const float *)st->mg_o0.contents
                                               : st->b_J);
        const float *nm = (side == VS_OURS)
                              ? (const float *)st->m_norm.contents
                              : (nvs_is_mpsg(c) ? (const float *)st->mg_o1.contents
                                                : st->b_norm);
        const double ej = nvs_rel_l2(J, ref0, db);
        const double en = nvs_rel_l2(nm, ref1, D);
        const int ok = isfinite(ej) && isfinite(en) && ej < 5e-3 && en < 5e-3;
        snprintf(msg, msz, "J_rel=%.3g norm_rel=%.3g", ej, en);
        return ok;
    }
    case NVS_CONN: {
        const size_t bn = (size_t)st->d_conn.n_realizations * st->d_conn.n_regions;
        const size_t bt = (size_t)st->d_conn.n_realizations * st->d_conn.n_steps;
        const float *th = (side == VS_OURS)
                              ? (const float *)st->m_s0o.contents
                              : (nvs_is_mpsg(c) ? (const float *)st->mg_o0.contents
                                                : st->b_s0o);
        const float *op = (side == VS_OURS)
                              ? (const float *)st->m_ord.contents
                              : (nvs_is_mpsg(c) ? (const float *)st->mg_o1.contents
                                                : st->b_ord);
        const double et = nvs_rel_l2(th, ref0, bn);
        const double eo = nvs_rel_l2(op, ref1, bt);
        const int ok = isfinite(et) && isfinite(eo) && et < 5e-4 && eo < 5e-4;
        snprintf(msg, msz, "th_rel=%.3g R_rel=%.3g", et, eo);
        return ok;
    }
    }
    return 0;
}

static bm_status neuro_vs_sample(void *state, int side, uint32_t calls,
                                 uint64_t *ns)
{
    BmNeuroVsState *st = (__bridge BmNeuroVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void neuro_vs_release(void *state)
{
    if (state != NULL) {
        (void)(__bridge_transfer BmNeuroVsState *)state;
    }
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (Strict CLI Bounds, 6 GiB Cap, OOM-Safe ARC)
// ---------------------------------------------------------------------------

bm_status vs_neuro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "null request or pair");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    nvs_case kind;
    int need_dims = 0;
    bm_neuro_mode ours_mode = BM_NEURO_HETERO;
    if (strcmp(request->name, "gpu.neuro.snn_step.f32") == 0) {
        kind = NVS_SNN; need_dims = 3; ours_mode = BM_NEURO_GPU;
    } else if (strcmp(request->name, "neuro.hetero.hines.f32") == 0) {
        kind = NVS_HINES; need_dims = 3; ours_mode = BM_NEURO_HETERO;
    } else if (strcmp(request->name, "neuro.hetero.stdp.f32") == 0) {
        kind = NVS_STDP; need_dims = 3; ours_mode = BM_NEURO_HETERO;
    } else if (strcmp(request->name, "neuro.hetero.spike_match.f32") == 0) {
        kind = NVS_SMATCH; need_dims = 4; ours_mode = BM_NEURO_HETERO;
    } else if (strcmp(request->name, "neuro.hetero.source_loc.f32") == 0) {
        kind = NVS_SLOC; need_dims = 3; ours_mode = BM_NEURO_HETERO;
    } else if (strcmp(request->name, "neuro.hetero.connectome.f32") == 0) {
        kind = NVS_CONN; need_dims = 3; ours_mode = BM_NEURO_HETERO;
    } else {
        snprintf(message, message_size, "unknown neuro case %s", request->name);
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
        bm_status ms = open_nvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmNeuroVsState *st = [[BmNeuroVsState alloc] init];
        if (!st) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        ms = bm_gpu_neuro_create((__bridge void *)g_nvs_dev,
                                 (__bridge void *)g_nvs_queue, ours_mode,
                                 &st->ours_ctx, message, message_size);
        if (ms != BM_OK) return ms;

        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        uint32_t ref_u0 = 0u;
        double bytes = 0.0, flops = 0.0;
        nvs_cand cands[12];
        int ncands = 0;
        uint64_t seed = 0x5171beef12345678ull ^ ((uint64_t)kind << 32);

        if (kind == NVS_SNN) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t deg = (uint32_t)request->dims[1];
            const uint32_t T = (uint32_t)request->dims[2];
            const uint64_t E64 = (uint64_t)N * deg;
            if (N > BM_NEURO_MAX_NEURONS || E64 > BM_NEURO_MAX_SYNAPSES ||
                T > 4096u) {
                snprintf(message, message_size, "SNN dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint32_t E = (uint32_t)E64;
            const uint64_t est = (uint64_t)E * 28ull + (uint64_t)N * 240ull;
            if (est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "SNN exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_snn = bm_neuro_snn_desc_default(N, E, T, BM_NEURO_SNN_HH);

            st->b_rp  = (uint32_t *)malloc((size_t)(N + 1u) * 4u);
            st->b_ci  = (uint32_t *)malloc((size_t)E * 4u);
            st->b_wt  = (float *)malloc((size_t)E * 4u);
            st->b_inh = (uint32_t *)malloc((size_t)E * 4u);
            st->b_ie  = (float *)malloc((size_t)N * 4u);
            st->b_vi  = (float *)malloc((size_t)N * 4u);
            st->b_mi  = (float *)malloc((size_t)N * 4u);
            st->b_hi  = (float *)malloc((size_t)N * 4u);
            st->b_ni  = (float *)malloc((size_t)N * 4u);
            st->b_gei = (float *)calloc(N, 4u);
            st->b_gii = (float *)calloc(N, 4u);
            st->b_rfi = (uint32_t *)calloc(N, 4u);
            st->b_vo  = (float *)malloc((size_t)N * 4u);
            st->b_mo  = (float *)malloc((size_t)N * 4u);
            st->b_ho  = (float *)malloc((size_t)N * 4u);
            st->b_no  = (float *)malloc((size_t)N * 4u);
            st->b_geo = (float *)malloc((size_t)N * 4u);
            st->b_gio = (float *)malloc((size_t)N * 4u);
            st->b_rfo = (uint32_t *)malloc((size_t)N * 4u);
            st->b_sco = (uint32_t *)malloc((size_t)N * 4u);
            st->w0 = (float *)malloc((size_t)N * 4u);
            st->w1 = (float *)malloc((size_t)N * 4u);
            st->w2 = (float *)malloc((size_t)N * 4u);
            st->w3 = (float *)malloc((size_t)N * 4u);
            st->w4 = (float *)malloc((size_t)N * 4u);
            st->w5 = (float *)malloc((size_t)N * 4u);
            st->w6 = (float *)malloc((size_t)N * 4u);
            st->w7 = (float *)malloc((size_t)N * 4u);
            st->wu0 = (uint32_t *)malloc((size_t)N * 4u);
            st->wu1 = (uint32_t *)malloc(NVS_PARTS * 4u);
            if (!st->b_rp || !st->b_ci || !st->b_wt || !st->b_inh || !st->b_ie ||
                !st->b_vi || !st->b_mi || !st->b_hi || !st->b_ni || !st->b_gei ||
                !st->b_gii || !st->b_rfi || !st->b_vo || !st->b_mo || !st->b_ho ||
                !st->b_no || !st->b_geo || !st->b_gio || !st->b_rfo || !st->b_sco ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 ||
                !st->w6 || !st->w7 || !st->wu0 || !st->wu1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < N; i++) {
                st->b_rp[i] = i * deg;
                const float v0 = -65.0f + (float)(4.0 * (nvs_u01(&seed) - 0.5));
                st->b_vi[i] = v0;
                const float am = nvs_exprel_inv((v0 + 40.0f) * 0.1f);
                const float bm = 4.0f * expf(-(v0 + 65.0f) / 18.0f);
                const float ah = 0.07f * expf(-(v0 + 65.0f) * 0.05f);
                const float bh = 1.0f / (1.0f + expf(-(v0 + 35.0f) * 0.1f));
                const float an = 0.1f * nvs_exprel_inv((v0 + 55.0f) * 0.1f);
                const float bn = 0.125f * expf(-(v0 + 65.0f) * 0.0125f);
                st->b_mi[i] = am / (am + bm);
                st->b_hi[i] = ah / (ah + bh);
                st->b_ni[i] = an / (an + bn);
                st->b_ie[i] = (i % 5u == 0u) ? (float)(12.0 + 10.0 * nvs_u01(&seed))
                                             : (float)(2.0 + 4.0 * nvs_u01(&seed));
                for (uint32_t k = 0u; k < deg; k++) {
                    const uint32_t e = i * deg + k;
                    st->b_ci[e] = (uint32_t)(nvs_rng(&seed) % N);
                    st->b_wt[e] = (float)(0.004 + 0.006 * nvs_u01(&seed));
                    st->b_inh[e] = (k % 5u == 0u) ? 1u : 0u;
                }
            }
            st->b_rp[N] = E;

            st->m_rp  = new_nvs_sh((uint64_t)(N + 1u) * 4ull);
            st->m_ci  = new_nvs_sh((uint64_t)E * 4ull);
            st->m_wt  = new_nvs_sh((uint64_t)E * 4ull);
            st->m_inh = new_nvs_sh((uint64_t)E * 4ull);
            st->m_ie  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_vi  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_mi  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_hi  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_ni  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_gei = new_nvs_sh((uint64_t)N * 4ull);
            st->m_gii = new_nvs_sh((uint64_t)N * 4ull);
            st->m_rfi = new_nvs_sh((uint64_t)N * 4ull);
            st->m_vo  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_mo  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_ho  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_no  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_geo = new_nvs_sh((uint64_t)N * 4ull);
            st->m_gio = new_nvs_sh((uint64_t)N * 4ull);
            st->m_rfo = new_nvs_sh((uint64_t)N * 4ull);
            st->m_sco = new_nvs_sh((uint64_t)N * 4ull);
            if (!st->m_rp || !st->m_ci || !st->m_wt || !st->m_inh || !st->m_ie ||
                !st->m_vi || !st->m_mi || !st->m_hi || !st->m_ni || !st->m_gei ||
                !st->m_gii || !st->m_rfi || !st->m_vo || !st->m_mo || !st->m_ho ||
                !st->m_no || !st->m_geo || !st->m_gio || !st->m_rfo || !st->m_sco) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_rp.contents, st->b_rp, (size_t)(N + 1u) * 4u);
            memcpy(st->m_ci.contents, st->b_ci, (size_t)E * 4u);
            memcpy(st->m_wt.contents, st->b_wt, (size_t)E * 4u);
            memcpy(st->m_inh.contents, st->b_inh, (size_t)E * 4u);
            memcpy(st->m_ie.contents, st->b_ie, (size_t)N * 4u);
            memcpy(st->m_vi.contents, st->b_vi, (size_t)N * 4u);
            memcpy(st->m_mi.contents, st->b_mi, (size_t)N * 4u);
            memcpy(st->m_hi.contents, st->b_hi, (size_t)N * 4u);
            memcpy(st->m_ni.contents, st->b_ni, (size_t)N * 4u);
            memset(st->m_gei.contents, 0, (size_t)N * 4u);
            memset(st->m_gii.contents, 0, (size_t)N * 4u);
            memset(st->m_rfi.contents, 0, (size_t)N * 4u);

            base_snn_run_cpu(st, 0);
            ref0 = (float *)malloc((size_t)N * 4u);
            ref1 = (float *)malloc((size_t)N * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_vo, (size_t)N * 4u);
            memcpy(ref1, st->b_mo, (size_t)N * 4u);
            uint64_t ssum = 0ull;
            for (uint32_t i = 0u; i < N; i++) ssum += st->b_sco[i];
            ref_u0 = (uint32_t)ssum;

            bytes = (double)N * 64.0 + (double)E * 12.0;
            flops = (double)N * (double)T * 140.0 + (double)ssum * (double)deg * 2.0;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_VF_GCD;
        } else if (kind == NVS_HINES) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t C = (uint32_t)request->dims[1];
            const uint32_t T = (uint32_t)request->dims[2];
            if (B > BM_NEURO_MAX_TREES || C > BM_NEURO_MAX_COMPARTMENTS ||
                T > BM_NEURO_MAX_STEPS) {
                snprintf(message, message_size, "Hines dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t bc = (uint64_t)B * C;
            const uint64_t est = bc * 120ull + (uint64_t)C * NVS_PARTS * 24ull;
            if (bc * 4ull > (uint64_t)UINT32_MAX || est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "Hines exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_hines = (bm_neuro_hines_desc){
                B, C, T, BM_NEURO_HINES_CN, 0.05f, 0u};

            st->b_par  = (int32_t *)malloc((size_t)C * 4u);
            st->b_gax  = (float *)malloc((size_t)bc * 4u);
            st->b_cm   = (float *)malloc((size_t)bc * 4u);
            st->b_gl   = (float *)malloc((size_t)bc * 4u);
            st->b_el   = (float *)malloc((size_t)bc * 4u);
            st->b_gsyn = (float *)malloc((size_t)bc * 4u);
            st->b_esyn = (float *)malloc((size_t)bc * 4u);
            st->b_iinj = (float *)malloc((size_t)bc * 4u);
            st->b_vi   = (float *)malloc((size_t)bc * 4u);
            st->b_vo   = (float *)malloc((size_t)bc * 4u);
            st->w0 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            st->w1 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            st->w2 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            st->w3 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            st->w4 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            st->w5 = (float *)malloc((size_t)NVS_PARTS * C * 4u);
            if (!st->b_par || !st->b_gax || !st->b_cm || !st->b_gl || !st->b_el ||
                !st->b_gsyn || !st->b_esyn || !st->b_iinj || !st->b_vi || !st->b_vo ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            st->b_par[0] = -1;
            for (uint32_t i = 1u; i < C; i++) st->b_par[i] = (int32_t)((i - 1u) / 2u);
            for (uint64_t k = 0ull; k < bc; k++) {
                st->b_gax[k]  = (float)(0.8 + 0.6 * nvs_u01(&seed));
                st->b_cm[k]   = (float)(0.8 + 0.4 * nvs_u01(&seed));
                st->b_gl[k]   = (float)(0.05 + 0.05 * nvs_u01(&seed));
                st->b_el[k]   = -65.0f;
                st->b_gsyn[k] = (k % 7u == 0u) ? (float)(0.05 * nvs_u01(&seed)) : 0.0f;
                st->b_esyn[k] = (k % 14u == 0u) ? -75.0f : 0.0f;
                st->b_iinj[k] = (k % C == 0u) ? (float)(2.0 + 4.0 * nvs_u01(&seed)) : 0.0f;
                st->b_vi[k]   = -65.0f + (float)(2.0 * (nvs_u01(&seed) - 0.5));
            }

            st->m_par  = new_nvs_sh((uint64_t)C * 4ull);
            st->m_gax  = new_nvs_sh(bc * 4ull);
            st->m_cm   = new_nvs_sh(bc * 4ull);
            st->m_gl   = new_nvs_sh(bc * 4ull);
            st->m_el   = new_nvs_sh(bc * 4ull);
            st->m_gsyn = new_nvs_sh(bc * 4ull);
            st->m_esyn = new_nvs_sh(bc * 4ull);
            st->m_iinj = new_nvs_sh(bc * 4ull);
            st->m_vi   = new_nvs_sh(bc * 4ull);
            st->m_vo   = new_nvs_sh(bc * 4ull);
            if (!st->m_par || !st->m_gax || !st->m_cm || !st->m_gl || !st->m_el ||
                !st->m_gsyn || !st->m_esyn || !st->m_iinj || !st->m_vi || !st->m_vo) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_par.contents, st->b_par, (size_t)C * 4u);
            memcpy(st->m_gax.contents, st->b_gax, (size_t)bc * 4u);
            memcpy(st->m_cm.contents, st->b_cm, (size_t)bc * 4u);
            memcpy(st->m_gl.contents, st->b_gl, (size_t)bc * 4u);
            memcpy(st->m_el.contents, st->b_el, (size_t)bc * 4u);
            memcpy(st->m_gsyn.contents, st->b_gsyn, (size_t)bc * 4u);
            memcpy(st->m_esyn.contents, st->b_esyn, (size_t)bc * 4u);
            memcpy(st->m_iinj.contents, st->b_iinj, (size_t)bc * 4u);
            memcpy(st->m_vi.contents, st->b_vi, (size_t)bc * 4u);

            base_hines_run_gcd(st);
            ref0 = (float *)malloc((size_t)bc * 4u);
            if (!ref0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_vo, (size_t)bc * 4u);

            bytes = (double)bc * 36.0;
            flops = (double)bc * (double)T * 10.0 + (double)bc * 14.0;
            cands[ncands++] = NC_GCD10;
        } else if (kind == NVS_STDP) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t E = (uint32_t)request->dims[1];
            const uint32_t T = (uint32_t)request->dims[2];
            if (N > BM_NEURO_MAX_NEURONS || E > BM_NEURO_MAX_SYNAPSES ||
                T > 4096u) {
                snprintf(message, message_size, "STDP dimensions out of limits");
                return BM_ERR_RANGE;
            }
            const uint32_t words = (N + 31u) >> 5u;
            const uint64_t est = (uint64_t)E * 72ull + (uint64_t)N * T * 16ull;
            if ((uint64_t)E * 4ull > (uint64_t)UINT32_MAX ||
                est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "STDP exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_stdp = (bm_neuro_stdp_desc){
                N, E, T, 1.0f, 20.0f, 20.0f, 0.01f, 0.012f, 0.0f, 1.0f,
                0.25f, 200.0f, 50.0f, BM_NEURO_STDP_TM};

            st->b_rp     = (uint32_t *)malloc((size_t)(N + 1u) * 4u);
            st->b_ci     = (uint32_t *)malloc((size_t)E * 4u);
            st->b_wt     = (float *)malloc((size_t)E * 4u);
            st->b_uin    = (float *)malloc((size_t)E * 4u);
            st->b_xin    = (float *)malloc((size_t)E * 4u);
            st->b_presp  = (uint32_t *)calloc((size_t)T * words, 4u);
            st->b_postsp = (uint32_t *)calloc((size_t)T * words, 4u);
            st->b_xpin   = (float *)malloc((size_t)N * 4u);
            st->b_ypin   = (float *)malloc((size_t)N * 4u);
            st->b_wout   = (float *)malloc((size_t)E * 4u);
            st->b_uout   = (float *)malloc((size_t)E * 4u);
            st->b_xout   = (float *)malloc((size_t)E * 4u);
            st->b_xpout  = (float *)malloc((size_t)N * 4u);
            st->b_ypout  = (float *)malloc((size_t)N * 4u);
            st->w0       = (float *)malloc((size_t)T * N * 4u);
            st->w1       = (float *)malloc((size_t)T * N * 4u);
            st->wu0      = (uint32_t *)malloc((size_t)N * 4u);
            st->wu1      = (uint32_t *)malloc((size_t)N * 4u);
            if (!st->b_rp || !st->b_ci || !st->b_wt || !st->b_uin || !st->b_xin ||
                !st->b_presp || !st->b_postsp || !st->b_xpin || !st->b_ypin ||
                !st->b_wout || !st->b_uout || !st->b_xout || !st->b_xpout ||
                !st->b_ypout || !st->w0 || !st->w1 || !st->wu0 || !st->wu1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            const uint32_t base_deg = E / N;
            const uint32_t rem_deg = E % N;
            uint32_t cur = 0u;
            for (uint32_t i = 0u; i < N; i++) {
                st->b_rp[i] = cur;
                const uint32_t d_i = base_deg + (i < rem_deg ? 1u : 0u);
                for (uint32_t k = 0u; k < d_i; k++) {
                    st->b_ci[cur] = (uint32_t)(nvs_rng(&seed) % N);
                    st->b_wt[cur] = (float)(0.2 + 0.6 * nvs_u01(&seed));
                    st->b_uin[cur] = (float)(0.15 + 0.3 * nvs_u01(&seed));
                    st->b_xin[cur] = (float)(0.5 + 0.45 * nvs_u01(&seed));
                    cur++;
                }
                st->b_xpin[i] = (float)(0.2 * nvs_u01(&seed));
                st->b_ypin[i] = (float)(0.2 * nvs_u01(&seed));
            }
            st->b_rp[N] = E;
            for (uint32_t t = 0u; t < T; t++) {
                for (uint32_t i = 0u; i < N; i++) {
                    if ((nvs_rng(&seed) & 31u) == 0u) {
                        st->b_presp[(size_t)t * words + (i >> 5u)] |= (1u << (i & 31u));
                    }
                    if ((nvs_rng(&seed) & 31u) == 0u) {
                        st->b_postsp[(size_t)t * words + (i >> 5u)] |= (1u << (i & 31u));
                    }
                }
            }

            st->m_rp     = new_nvs_sh((uint64_t)(N + 1u) * 4ull);
            st->m_ci     = new_nvs_sh((uint64_t)E * 4ull);
            st->m_wt     = new_nvs_sh((uint64_t)E * 4ull);
            st->m_uin    = new_nvs_sh((uint64_t)E * 4ull);
            st->m_xin    = new_nvs_sh((uint64_t)E * 4ull);
            st->m_presp  = new_nvs_sh((uint64_t)T * words * 4ull);
            st->m_postsp = new_nvs_sh((uint64_t)T * words * 4ull);
            st->m_xpin   = new_nvs_sh((uint64_t)N * 4ull);
            st->m_ypin   = new_nvs_sh((uint64_t)N * 4ull);
            st->m_wout   = new_nvs_sh((uint64_t)E * 4ull);
            st->m_uout   = new_nvs_sh((uint64_t)E * 4ull);
            st->m_xout   = new_nvs_sh((uint64_t)E * 4ull);
            st->m_xpout  = new_nvs_sh((uint64_t)N * 4ull);
            st->m_ypout  = new_nvs_sh((uint64_t)N * 4ull);
            if (!st->m_rp || !st->m_ci || !st->m_wt || !st->m_uin || !st->m_xin ||
                !st->m_presp || !st->m_postsp || !st->m_xpin || !st->m_ypin ||
                !st->m_wout || !st->m_uout || !st->m_xout || !st->m_xpout ||
                !st->m_ypout) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_rp.contents, st->b_rp, (size_t)(N + 1u) * 4u);
            memcpy(st->m_ci.contents, st->b_ci, (size_t)E * 4u);
            memcpy(st->m_wt.contents, st->b_wt, (size_t)E * 4u);
            memcpy(st->m_uin.contents, st->b_uin, (size_t)E * 4u);
            memcpy(st->m_xin.contents, st->b_xin, (size_t)E * 4u);
            memcpy(st->m_presp.contents, st->b_presp, (size_t)T * words * 4u);
            memcpy(st->m_postsp.contents, st->b_postsp, (size_t)T * words * 4u);
            memcpy(st->m_xpin.contents, st->b_xpin, (size_t)N * 4u);
            memcpy(st->m_ypin.contents, st->b_ypin, (size_t)N * 4u);

            base_stdp_run_gcd(st);
            ref0 = (float *)malloc((size_t)E * 4u);
            ref1 = (float *)malloc((size_t)E * 4u);
            ref2 = (float *)malloc((size_t)E * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_wout, (size_t)E * 4u);
            memcpy(ref1, st->b_uout, (size_t)E * 4u);
            memcpy(ref2, st->b_xout, (size_t)E * 4u);

            bytes = (double)E * 28.0 + (double)N * 24.0;
            flops = (double)E * (double)T * 6.0 + (double)N * (double)T * 4.0;
            cands[ncands++] = NC_GCD10;
        } else if (kind == NVS_SMATCH) {
            const uint32_t C = (uint32_t)request->dims[0];
            const uint32_t T = (uint32_t)request->dims[1];
            const uint32_t K = (uint32_t)request->dims[2];
            const uint32_t W = (uint32_t)request->dims[3];
            if (T < W || T > BM_NEURO_MAX_SAMPLES || W > BM_NEURO_MAX_WIDTH ||
                C > BM_NEURO_MAX_CHANNELS || K > BM_NEURO_MAX_TEMPLATES) {
                snprintf(message, message_size, "spike_match dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint32_t t_out = T - W + 1u;
            const uint64_t ct = (uint64_t)C * T;
            const uint64_t kcw = (uint64_t)K * C * W;
            const uint64_t tk = (uint64_t)t_out * K;
            const uint64_t est = ct * 16ull + kcw * 20ull + tk * 20ull;
            if (ct * 4ull > (uint64_t)UINT32_MAX ||
                tk * 4ull > (uint64_t)UINT32_MAX || est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "spike_match exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_sm = (bm_neuro_spike_match_desc){
                C, T, K, W, (W / 2u > 0u ? (W / 2u) : 1u), 4096u, 8.0f,
                BM_NEURO_MATCH_NORMALIZE};
            const uint32_t msp = st->d_sm.max_spikes;

            st->b_rec   = (float *)malloc((size_t)ct * 4u);
            st->b_tpl   = (float *)malloc((size_t)kcw * 4u);
            st->b_score = (float *)malloc((size_t)tk * 4u);
            st->b_spcnt = (uint32_t *)malloc(4u);
            st->b_spt   = (uint32_t *)malloc((size_t)msp * 4u);
            st->b_spk   = (uint32_t *)malloc((size_t)msp * 4u);
            st->b_spa   = (float *)malloc((size_t)msp * 4u);
            st->w0      = (float *)malloc((size_t)K * 4u);
            st->w1      = (float *)malloc((size_t)kcw * 4u);
            st->w2      = (float *)malloc((size_t)tk * 4u);
            st->w3      = (float *)malloc((size_t)t_out * 4u);
            st->wu0     = (uint32_t *)malloc((size_t)t_out * 4u);
            if (!st->b_rec || !st->b_tpl || !st->b_score || !st->b_spcnt ||
                !st->b_spt || !st->b_spk || !st->b_spa || !st->w0 || !st->w1 ||
                !st->w2 || !st->w3 || !st->wu0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint64_t i = 0ull; i < ct; i++) {
                st->b_rec[i] = (float)(0.25 * (nvs_u01(&seed) - 0.5));
            }
            for (uint32_t k = 0u; k < K; k++) {
                for (uint32_t c = 0u; c < C; c++) {
                    const float spatial = expf(-0.08f * fabsf((float)c - (float)(k % C)));
                    for (uint32_t tau = 0u; tau < W; tau++) {
                        const float x = ((float)tau - 0.4f * (float)W) / (0.18f * (float)W);
                        st->b_tpl[((size_t)k * C + c) * W + tau] =
                            spatial * (1.0f - x * x) * expf(-0.5f * x * x);
                    }
                }
            }
            // Inject ~32 sparse ground-truth spikes so NMS detects clean peaks
            const uint32_t step_sp = t_out > 64u ? (t_out / 32u) : t_out;
            for (uint32_t pos = W; pos + W < T; pos += (step_sp > W ? step_sp : W + 1u)) {
                const uint32_t k = (pos / W) % K;
                for (uint32_t c = 0u; c < C; c++) {
                    for (uint32_t tau = 0u; tau < W; tau++) {
                        st->b_rec[(size_t)c * T + pos + tau] +=
                            4.5f * st->b_tpl[((size_t)k * C + c) * W + tau];
                    }
                }
            }

            st->m_rec   = new_nvs_sh(ct * 4ull);
            st->m_tpl   = new_nvs_sh(kcw * 4ull);
            st->m_score = new_nvs_sh(tk * 4ull);
            st->m_spcnt = new_nvs_sh(64ull);
            st->m_spt   = new_nvs_sh((uint64_t)msp * 4ull);
            st->m_spk   = new_nvs_sh((uint64_t)msp * 4ull);
            st->m_spa   = new_nvs_sh((uint64_t)msp * 4ull);
            if (!st->m_rec || !st->m_tpl || !st->m_score || !st->m_spcnt ||
                !st->m_spt || !st->m_spk || !st->m_spa) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_rec.contents, st->b_rec, (size_t)ct * 4u);
            memcpy(st->m_tpl.contents, st->b_tpl, (size_t)kcw * 4u);

            base_sm_run_cpu(st, 1);
            ref0 = (float *)malloc((size_t)tk * 4u);
            if (!ref0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_score, (size_t)tk * 4u);
            ref_u0 = st->b_spcnt[0];

            // Independent MPSGraph buffers
            st->mg_b0 = new_nvs_sh(ct * 4ull);
            st->mg_b1 = new_nvs_sh(kcw * 4ull);
            st->mg_o0 = new_nvs_sh(tk * 4ull);
            st->mg_o1 = new_nvs_sh((uint64_t)t_out * 4ull);
            st->mg_o2 = new_nvs_sh((uint64_t)t_out * 4ull);
            st->mg_o3 = new_nvs_sh((uint64_t)K * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_o0 || !st->mg_o1 ||
                !st->mg_o2 || !st->mg_o3) {
                free(ref0);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->mg_b0.contents, st->b_rec, (size_t)ct * 4u);
            memcpy(st->mg_b1.contents, st->b_tpl, (size_t)kcw * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_nvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_sm_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_sm_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@1, @(C), @1, @(T)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(K), @(C), @1, @(W)] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(t_out), @(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(t_out)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(t_out)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o3 shape:@[@(K)] dataType:MPSDataTypeFloat32],
            ];
            nvs_compile_mpsg_execs(st);

            bytes = (double)(ct + kcw + tk) * 4.0;
            flops = 2.0 * (double)t_out * (double)K * (double)C * (double)W;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_BLAS_GCD;
            cands[ncands++] = NC_MG_EX1;
            cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0;
            cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;
            cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;
            cands[ncands++] = NC_MG_L0_EV;
        } else if (kind == NVS_SLOC) {
            const uint32_t M = (uint32_t)request->dims[0];
            const uint32_t D = (uint32_t)request->dims[1];
            const uint32_t B = (uint32_t)request->dims[2];
            if (M > BM_NEURO_MAX_SENSORS || D > BM_NEURO_MAX_DIPOLES ||
                B > BM_NEURO_MAX_TIMEPOINTS) {
                snprintf(message, message_size, "source_loc dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t md = (uint64_t)M * D;
            const uint64_t mm = (uint64_t)M * M;
            const uint64_t mb = (uint64_t)M * B;
            const uint64_t db = (uint64_t)D * B;
            const uint64_t est = (md + mm + mb + db) * 16ull;
            if (db * 4ull > (uint64_t)UINT32_MAX || est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "source_loc exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_sloc = (bm_neuro_source_loc_desc){
                M, D, B, BM_NEURO_SOURCE_SLORETA, 0.05f, 0u};

            st->b_L    = (float *)malloc((size_t)md * 4u);
            st->b_C    = (float *)malloc((size_t)mm * 4u);
            st->b_Y    = (float *)malloc((size_t)mb * 4u);
            st->b_J    = (float *)malloc((size_t)db * 4u);
            st->b_norm = (float *)malloc((size_t)D * 4u);
            st->w0     = (float *)malloc((size_t)mm * 4u);
            st->w1     = (float *)malloc((size_t)mb * 4u);
            st->w2     = (float *)malloc((size_t)md * 4u);
            st->w3     = (float *)malloc((size_t)NVS_PARTS * M * 4u);
            if (!st->b_L || !st->b_C || !st->b_Y || !st->b_J || !st->b_norm ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint64_t i = 0ull; i < md; i++) {
                st->b_L[i] = (float)((nvs_u01(&seed) - 0.5) * 0.25);
            }
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    st->b_C[(size_t)i * M + j] =
                        (i == j) ? 1.5f
                                 : (0.15f * expf(-0.1f * fabsf((float)i - (float)j)));
                }
            }
            for (uint64_t i = 0ull; i < mb; i++) {
                st->b_Y[i] = (float)(nvs_u01(&seed) - 0.5);
            }

            st->m_L    = new_nvs_sh(md * 4ull);
            st->m_C    = new_nvs_sh(mm * 4ull);
            st->m_Y    = new_nvs_sh(mb * 4ull);
            st->m_J    = new_nvs_sh(db * 4ull);
            st->m_norm = new_nvs_sh((uint64_t)D * 4ull);
            if (!st->m_L || !st->m_C || !st->m_Y || !st->m_J || !st->m_norm) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_L.contents, st->b_L, (size_t)md * 4u);
            memcpy(st->m_C.contents, st->b_C, (size_t)mm * 4u);
            memcpy(st->m_Y.contents, st->b_Y, (size_t)mb * 4u);

            if (base_sloc_run_cpu(st, 1) != BM_OK) {
                snprintf(message, message_size, "source_loc reference failed");
                return BM_ERR_RANGE;
            }
            ref0 = (float *)malloc((size_t)db * 4u);
            ref1 = (float *)malloc((size_t)D * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_J, (size_t)db * 4u);
            memcpy(ref1, st->b_norm, (size_t)D * 4u);

            st->mg_b0 = new_nvs_sh(md * 4ull);
            st->mg_b1 = new_nvs_sh(mm * 4ull);
            st->mg_b2 = new_nvs_sh(mb * 4ull);
            st->mg_o0 = new_nvs_sh(db * 4ull);
            st->mg_o1 = new_nvs_sh((uint64_t)D * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_o0 || !st->mg_o1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->mg_b0.contents, st->b_L, (size_t)md * 4u);
            memcpy(st->mg_b1.contents, st->b_C, (size_t)mm * 4u);
            memcpy(st->mg_b2.contents, st->b_Y, (size_t)mb * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_nvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_sloc_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_sloc_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(M), @(D)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(M), @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(M), @(B)] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(D), @(B)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(D)] dataType:MPSDataTypeFloat32],
            ];
            nvs_compile_mpsg_execs(st);

            bytes = (double)(md + mm + mb + db + D) * 4.0;
            flops = 2.0 * (double)M * (double)M * (double)D +
                    2.0 * (double)D * (double)B * (double)M +
                    2.0 * (double)M * (double)M * (double)B +
                    (double)M * (double)M * (double)M / 3.0;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_LAP_BLAS;
            cands[ncands++] = NC_MG_EX1;
            cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0;
            cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;
            cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;
            cands[ncands++] = NC_MG_L0_EV;
        } else { // NVS_CONN
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            const uint32_t T = (uint32_t)request->dims[2];
            if (N > BM_NEURO_MAX_REGIONS || B > BM_NEURO_MAX_REALIZATIONS ||
                T > BM_NEURO_MAX_STEPS) {
                snprintf(message, message_size, "connectome dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t nn = (uint64_t)N * N;
            const uint64_t bn = (uint64_t)B * N;
            const uint64_t bt = (uint64_t)B * T;
            const uint64_t est = (nn * 16ull) + (bn * 76ull) + (bt * 16ull);
            if (bn * 4ull > (uint64_t)UINT32_MAX ||
                bt * 4ull > (uint64_t)UINT32_MAX || est > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "connectome exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            st->d_conn = bm_neuro_connectome_desc_default(
                B, N, T, BM_NEURO_CONN_KURAMOTO);

            st->b_W   = (float *)malloc((size_t)nn * 4u);
            st->b_WT  = (float *)malloc((size_t)nn * 4u);
            st->b_s0i = (float *)malloc((size_t)bn * 4u);
            st->b_s1i = (float *)malloc((size_t)bn * 4u);
            st->b_s0o = (float *)malloc((size_t)bn * 4u);
            st->b_ord = (float *)malloc((size_t)bt * 4u);
            const size_t wlen = (size_t)bn > (size_t)NVS_PARTS * N ? (size_t)bn : (size_t)NVS_PARTS * N;
            st->w0 = (float *)malloc(wlen * 4u);
            st->w1 = (float *)malloc(wlen * 4u);
            st->w2 = (float *)malloc(wlen * 4u);
            st->w3 = (float *)malloc(wlen * 4u);
            st->w4 = (float *)malloc(wlen * 4u);
            st->w5 = (float *)malloc(wlen * 4u);
            st->w6 = (float *)malloc(wlen * 4u);
            st->w7 = (float *)malloc(wlen * 4u);
            if (!st->b_W || !st->b_WT || !st->b_s0i || !st->b_s1i ||
                !st->b_s0o || !st->b_ord || !st->w0 || !st->w1 || !st->w2 ||
                !st->w3 || !st->w4 || !st->w5 || !st->w6 || !st->w7) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = i; j < N; j++) {
                    const float v = (i == j) ? 0.0f : (float)(0.2 + 0.8 * nvs_u01(&seed));
                    st->b_W[(size_t)i * N + j] = v;
                    st->b_W[(size_t)j * N + i] = v;
                    st->b_WT[(size_t)j * N + i] = v;
                    st->b_WT[(size_t)i * N + j] = v;
                }
            }
            for (uint64_t i = 0ull; i < bn; i++) {
                st->b_s0i[i] = (float)(6.2831853 * (nvs_u01(&seed) - 0.5));
                st->b_s1i[i] = (float)(1.0 + 0.5 * (nvs_u01(&seed) - 0.5));
            }

            st->m_W   = new_nvs_sh(nn * 4ull);
            st->m_s0i = new_nvs_sh(bn * 4ull);
            st->m_s1i = new_nvs_sh(bn * 4ull);
            st->m_s0o = new_nvs_sh(bn * 4ull);
            st->m_ord = new_nvs_sh(bt * 4ull);
            if (!st->m_W || !st->m_s0i || !st->m_s1i || !st->m_s0o || !st->m_ord) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_W.contents, st->b_W, (size_t)nn * 4u);
            memcpy(st->m_s0i.contents, st->b_s0i, (size_t)bn * 4u);
            memcpy(st->m_s1i.contents, st->b_s1i, (size_t)bn * 4u);

            base_conn_run_cpu(st, 0);
            ref0 = (float *)malloc((size_t)bn * 4u);
            ref1 = (float *)malloc((size_t)bt * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_s0o, (size_t)bn * 4u);
            memcpy(ref1, st->b_ord, (size_t)bt * 4u);

            st->mg_b0 = new_nvs_sh(nn * 4ull);
            st->mg_b1 = new_nvs_sh(bn * 4ull);
            st->mg_b2 = new_nvs_sh(bn * 4ull);
            st->mg_o0 = new_nvs_sh(bn * 4ull);
            st->mg_o1 = new_nvs_sh(bt * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_o0 || !st->mg_o1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->mg_b0.contents, st->b_WT, (size_t)nn * 4u);
            memcpy(st->mg_b1.contents, st->b_s0i, (size_t)bn * 4u);
            memcpy(st->mg_b2.contents, st->b_s1i, (size_t)bn * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_nvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_conn_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_conn_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(B), @(T)] dataType:MPSDataTypeFloat32],
            ];
            nvs_compile_mpsg_execs(st);

            bytes = (double)(nn + bn * 3ull + bt) * 4.0;
            flops = 16.0 * (double)B * (double)N * (double)N * (double)T +
                    80.0 * (double)B * (double)N * (double)T;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_BLAS_VF;
            cands[ncands++] = NC_MG_EX1;
            cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0;
            cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;
            cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;
            cands[ncands++] = NC_MG_L0_EV;
        }

        // Settle adaptive HETERO split and verify ours
        for (int i = 0; i < NVS_SETTLE_CALLS; i++) {
            ms = run_ours_once(st);
            if (ms != BM_OK) {
                snprintf(message, message_size, "ours failed with status %d", (int)ms);
                free(ref0); free(ref1); free(ref2);
                return ms;
            }
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, NC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, NC_GCD10, ref0, ref1, ref2, ref_u0,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every baseline candidate, verify outputs, pick fastest via shown_4g
        nvs_cand best_cand = cands[0];
        double best_ns = DBL_MAX;
        int any_ok = 0;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const nvs_cand c = cands[ci];
            bm_status cs = run_base_cand(st, c);
            char cmsg[160] = {0};
            int ok = (cs == BM_OK) &&
                     verify_side(st, VS_BASE, c, ref0, ref1, ref2, ref_u0,
                                 cmsg, sizeof cmsg);
            if (!ok) {
                add_trial_str(pair->trials, sizeof pair->trials,
                              nvs_cand_name(c), 0.0, 0);
                continue;
            }
            const uint64_t tw = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw < NVS_TRIAL_WARM_NS) {
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            }
            double ts[NVS_TRIAL_SAMPLES];
            for (int s = 0; s < NVS_TRIAL_SAMPLES && ok; s++) {
                const uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
                ts[s] = (double)(bm_cpu_now_ns() - t0);
            }
            if (!ok) {
                add_trial_str(pair->trials, sizeof pair->trials,
                              nvs_cand_name(c), 0.0, 0);
                continue;
            }
            const double med = nvs_median_d(ts, NVS_TRIAL_SAMPLES);
            add_trial_str(pair->trials, sizeof pair->trials,
                          nvs_cand_name(c), med, 1);
            const double shown = nvs_shown_4g(med);
            if (shown < best_ns) {
                best_ns = shown;
                best_cand = c;
                any_ok = 1;
            }
        }

        st->base_cand = best_cand;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 nvs_cand_name(best_cand));
        if (any_ok) {
            (void)run_base_cand(st, best_cand);
            if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, best_cand);
            pair->check_pass[VS_BASE] =
                verify_side(st, VS_BASE, best_cand, ref0, ref1, ref2, ref_u0,
                            pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        } else {
            pair->check_pass[VS_BASE] = 0;
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "no passing base candidate");
        }

        free(ref0); free(ref1); free(ref2);

        pair->state = (__bridge_retained void *)st;
        pair->sample = neuro_vs_sample;
        pair->release = neuro_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
