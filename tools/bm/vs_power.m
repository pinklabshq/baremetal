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

#include <baremetal/power.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define PVS_PARTS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 8000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_SETTLE_CALLS 8
#define PVS_PI 3.14159265358979323846264338327950288

typedef enum pvs_case {
    PVS_YBUS = 0,
    PVS_ACPF = 1,
    PVS_CONT = 2,
    PVS_DCOPF = 3,
    PVS_SWING = 4,
    PVS_SC = 5,
} pvs_case;

typedef enum pvs_cand {
    PC_GCD10 = 0,
    PC_VFORCE_GCD10 = 1,
    PC_LAP_GCD10 = 2,
    PC_BLAS_GCD10 = 3,
    PC_SGEMM = 4,
    PC_CGEMM = 5,
    PC_MPSG_EX_L1 = 6,
    PC_MPSG_EX_L1_EV = 7,
    PC_MPSG_EX_L0 = 8,
    PC_MPSG_EX_L0_EV = 9,
    PC_MPSG_L1 = 10,
    PC_MPSG_L1_EV = 11,
    PC_MPSG_L0 = 12,
    PC_MPSG_L0_EV = 13,
} pvs_cand;

static const char *pvs_cand_name(pvs_cand c)
{
    switch (c) {
    case PC_GCD10: return "gcd10";
    case PC_VFORCE_GCD10: return "vf+gcd10";
    case PC_LAP_GCD10: return "lap+gcd10";
    case PC_BLAS_GCD10: return "blas+gcd10";
    case PC_SGEMM: return "sgemm";
    case PC_CGEMM: return "cgemm";
    case PC_MPSG_EX_L1: return "mg.ex1";
    case PC_MPSG_EX_L1_EV: return "mg.ex1.ev";
    case PC_MPSG_EX_L0: return "mg.ex0";
    case PC_MPSG_EX_L0_EV: return "mg.ex0.ev";
    case PC_MPSG_L1: return "mg.l1";
    case PC_MPSG_L1_EV: return "mg.l1.ev";
    case PC_MPSG_L0: return "mg.l0";
    case PC_MPSG_L0_EV: return "mg.l0.ev";
    }
    return "unknown";
}

static int pvs_is_mpsg(pvs_cand c)
{
    return c >= PC_MPSG_EX_L1 && c <= PC_MPSG_L0_EV;
}

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_queue;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status open_pvs_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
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
    g_pvs_dev = dev;
    g_pvs_queue = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_pvs_sh(uint64_t bytes)
{
    return [g_pvs_dev newBufferWithLength:(NSUInteger)(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_pvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_pvs_sig;
        [cb encodeSignalEvent:g_pvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_pvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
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

static int pvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), pvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double pvs_shown_4g(double ns)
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

static uint64_t pvs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double pvs_u01(uint64_t *s)
{
    return (double)(pvs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double pvs_rel_l2(const float *a, const float *b, size_t n)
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

static double pvs_max_abs(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static int pvs_dense_lu_factor_f32(float *a, uint32_t *piv, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        float mx = fabsf(a[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            const float v = fabsf(a[(size_t)i * n + k]);
            if (v > mx) {
                mx = v;
                p = i;
            }
        }
        if (!(mx > 1e-12f)) return 0;
        if (p != k) {
            const uint32_t tmp = piv[k];
            piv[k] = piv[p];
            piv[p] = tmp;
            for (uint32_t j = 0u; j < n; j++) {
                const float tv = a[(size_t)k * n + j];
                a[(size_t)k * n + j] = a[(size_t)p * n + j];
                a[(size_t)p * n + j] = tv;
            }
        }
        const float diag = a[(size_t)k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            const float l = a[(size_t)i * n + k] / diag;
            a[(size_t)i * n + k] = l;
            for (uint32_t j = k + 1u; j < n; j++) {
                a[(size_t)i * n + j] -= l * a[(size_t)k * n + j];
            }
        }
    }
    return 1;
}

static void pvs_dense_lu_solve_f32(const float *lu, const uint32_t *piv,
                                   const float *b, float *x, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) x[i] = b[piv[i]];
    for (uint32_t i = 0u; i < n; i++) {
        float s = x[i];
        const float *row = lu + (size_t)i * n;
        for (uint32_t j = 0u; j < i; j++) s -= row[j] * x[j];
        x[i] = s;
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        const uint32_t i = ii - 1u;
        float s = x[i];
        const float *row = lu + (size_t)i * n;
        for (uint32_t j = i + 1u; j < n; j++) s -= row[j] * x[j];
        x[i] = s / row[i];
    }
}

static int pvs_dense_chol_factor_f32(float *a, uint32_t n)
{
    for (uint32_t j = 0u; j < n; j++) {
        float s = a[(size_t)j * n + j];
        for (uint32_t k = 0u; k < j; k++) {
            const float v = a[(size_t)j * n + k];
            s -= v * v;
        }
        if (!(s > 1e-12f)) return 0;
        const float d = sqrtf(s);
        a[(size_t)j * n + j] = d;
        for (uint32_t i = j + 1u; i < n; i++) {
            float t = a[(size_t)i * n + j];
            for (uint32_t k = 0u; k < j; k++) {
                t -= a[(size_t)i * n + k] * a[(size_t)j * n + k];
            }
            a[(size_t)i * n + j] = t / d;
        }
    }
    return 1;
}

static void pvs_dense_chol_solve_f32(const float *l, const float *b, float *x,
                                     uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        float s = b[i];
        const float *row = l + (size_t)i * n;
        for (uint32_t j = 0u; j < i; j++) s -= row[j] * x[j];
        x[i] = s / row[i];
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        const uint32_t i = ii - 1u;
        float s = x[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= l[(size_t)j * n + i] * x[j];
        x[i] = s / l[(size_t)i * n + i];
    }
}

// ---------------------------------------------------------------------------
// ObjC-managed Benchmark State (ARC-safe & OOM-safe teardown)
// ---------------------------------------------------------------------------

@interface BmPowerVsState : NSObject {
@public
    pvs_case kind;
    pvs_cand base_cand;
    bm_gpu_power *ours_ctx;
    dispatch_queue_t q_gcd;

    // Descriptors
    bm_power_ybus_desc d_ybus;
    bm_power_acpf_desc d_acpf;
    bm_power_cont_desc d_cont;
    bm_power_dcopf_desc d_dcopf;
    bm_power_swing_desc d_swing;
    bm_power_sc_desc d_sc;

    // Ours Metal buffers
    id<MTLBuffer> m_br, m_gs, m_bs, m_btype, m_rp, m_ci;
    id<MTLBuffer> m_vm, m_va, m_ps, m_qs;
    id<MTLBuffer> m_yg_o, m_yb_o, m_pc_o, m_qc_o, m_dp_o, m_dq_o, m_mm_o;
    id<MTLBuffer> m_vm_o, m_va_o, m_it_o, m_cv_o;

    id<MTLBuffer> m_bf, m_bt, m_bb, m_fm, m_xb, m_oi, m_f0;
    id<MTLBuffer> m_ml_o, m_wb_o, m_ov_o, m_sv_o, m_is_o;

    id<MTLBuffer> m_gb, m_c2, m_c1, m_pmn, m_pmx, m_pld;
    id<MTLBuffer> m_pg_o, m_th_o, m_fl_o, m_lm_o, m_cg_o, m_ob_o, m_pr_o, m_dr_o;

    id<MTLBuffer> m_mi, m_di, m_em, m_gf, m_ygb, m_ybb;
    id<MTLBuffer> m_pm, m_d0, m_w0, m_tf, m_tc, m_pre, m_flt, m_pst;
    id<MTLBuffer> m_do_o, m_wo_o, m_sp_o, m_cc_o, m_en_o, m_st_o;

    id<MTLBuffer> m_z0r, m_z0i, m_z1r, m_z1i, m_z2r, m_z2i;
    id<MTLBuffer> m_vpr, m_vpi, m_zfr, m_zfi;
    id<MTLBuffer> m_i3r_o, m_i3i_o, m_i3m_o, m_isr_o, m_isi_o, m_ism_o;
    id<MTLBuffer> m_vm3_o, m_s3_o, m_vms_o, m_ss_o;

    // Base independent CPU arrays & zero-malloc workspaces
    bm_power_branch *b_br;
    float *b_gs, *b_bs, *b_vm, *b_va, *b_ps, *b_qs;
    uint32_t *b_btype, *b_rp, *b_ci;
    float *b_yg, *b_yb, *b_pc, *b_qc, *b_dp, *b_dq, *b_mm;
    float *b_vm_o, *b_va_o;
    uint32_t *b_it_o, *b_cv_o;

    uint32_t *b_bf, *b_bt, *b_oi;
    float *b_bb, *b_fm, *b_xb, *b_f0;
    float *b_ml, *b_sv;
    uint32_t *b_wb, *b_ov, *b_is;

    uint32_t *b_gb;
    float *b_c2, *b_c1, *b_pmn, *b_pmx, *b_pld;
    float *b_pg, *b_th, *b_fl, *b_lm, *b_ob, *b_pr, *b_dr;
    uint32_t *b_cg, *b_cv;

    float *b_mi, *b_di, *b_em, *b_ygb, *b_ybb;
    uint32_t *b_gf, *b_pre, *b_flt, *b_pst;
    float *b_pm, *b_d0, *b_w0, *b_tf, *b_tc;
    float *b_do, *b_wo, *b_sp, *b_cc, *b_en;
    uint32_t *b_st;

    float *b_z0r, *b_z0i, *b_z1r, *b_z1i, *b_z2r, *b_z2i;
    float *b_vpr, *b_vpi, *b_zfr, *b_zfi;
    float *b_i3r, *b_i3i, *b_i3m, *b_isr, *b_isi, *b_ism;
    float *b_vm3, *b_vms;
    uint32_t *b_s3, *b_ss;

    // Zero-malloc scratch workspaces for CPU/Accelerate baselines
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7, *w8, *w9, *w10, *w11;
    uint32_t *wu0, *wu1, *wu2;
    __LAPACK_int *wl0, *wl1;
    uint32_t ybus_dmax; // ELL padded degree for MPSGraph Y_bus

    // MPSGraph state (L1, L0, compiled executables + shared-event variants)
    MPSGraphDevice *mg_dev;
    MPSGraph *mg_l1, *mg_l0;
    NSArray<MPSGraphTensor *> *mg_ins_l1, *mg_outs_l1;
    NSArray<MPSGraphTensor *> *mg_ins_l0, *mg_outs_l0;
    MPSGraphExecutable *mg_ex_l1, *mg_ex_l0;
    NSArray<MPSGraphTensorData *> *mg_td_ins, *mg_td_outs;
    id<MTLBuffer> mg_b0, mg_b1, mg_b2, mg_b3, mg_b4, mg_b5, mg_b6, mg_b7;
    id<MTLBuffer> mg_b8, mg_b9, mg_b10, mg_b11;
    id<MTLBuffer> mg_o0, mg_o1, mg_o2, mg_o3, mg_o4, mg_o5;
}
@end

@implementation BmPowerVsState
- (void)dealloc
{
    if (ours_ctx) bm_gpu_power_free(ours_ctx);
    free(b_br); free(b_gs); free(b_bs); free(b_vm); free(b_va); free(b_ps); free(b_qs);
    free(b_btype); free(b_rp); free(b_ci);
    free(b_yg); free(b_yb); free(b_pc); free(b_qc); free(b_dp); free(b_dq); free(b_mm);
    free(b_vm_o); free(b_va_o); free(b_it_o); free(b_cv_o);
    free(b_bf); free(b_bt); free(b_oi); free(b_bb); free(b_fm); free(b_xb); free(b_f0);
    free(b_ml); free(b_sv); free(b_wb); free(b_ov); free(b_is);
    free(b_gb); free(b_c2); free(b_c1); free(b_pmn); free(b_pmx); free(b_pld);
    free(b_pg); free(b_th); free(b_fl); free(b_lm); free(b_ob); free(b_pr); free(b_dr);
    free(b_cg); free(b_cv);
    free(b_mi); free(b_di); free(b_em); free(b_ygb); free(b_ybb);
    free(b_gf); free(b_pre); free(b_flt); free(b_pst);
    free(b_pm); free(b_d0); free(b_w0); free(b_tf); free(b_tc);
    free(b_do); free(b_wo); free(b_sp); free(b_cc); free(b_en); free(b_st);
    free(b_z0r); free(b_z0i); free(b_z1r); free(b_z1i); free(b_z2r); free(b_z2i);
    free(b_vpr); free(b_vpi); free(b_zfr); free(b_zfi);
    free(b_i3r); free(b_i3i); free(b_i3m); free(b_isr); free(b_isi); free(b_ism);
    free(b_vm3); free(b_vms); free(b_s3); free(b_ss);
    free(w0); free(w1); free(w2); free(w3); free(w4); free(w5);
    free(w6); free(w7); free(w8); free(w9); free(w10); free(w11);
    free(wu0); free(wu1); free(wu2);
    free(wl0); free(wl1);
}
@end

static void pvs_compile_mpsg_execs(BmPowerVsState *st)
{
    @autoreleasepool {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds1 =
            [NSMutableDictionary dictionaryWithCapacity:st->mg_ins_l1.count];
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *feeds0 =
            [NSMutableDictionary dictionaryWithCapacity:st->mg_ins_l0.count];
        for (NSUInteger i = 0u; i < st->mg_td_ins.count; i++) {
            MPSGraphTensorData *td = st->mg_td_ins[i];
            MPSGraphShapedType *sh =
                [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                 dataType:td.dataType];
            feeds1[st->mg_ins_l1[i]] = sh;
            feeds0[st->mg_ins_l0[i]] = sh;
        }
        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        st->mg_ex_l1 = [st->mg_l1 compileWithDevice:st->mg_dev
                                              feeds:feeds1
                                      targetTensors:st->mg_outs_l1
                                   targetOperations:nil
                              compilationDescriptor:cd1];
        st->mg_ex_l0 = [st->mg_l0 compileWithDevice:st->mg_dev
                                              feeds:feeds0
                                      targetTensors:st->mg_outs_l0
                                   targetOperations:nil
                              compilationDescriptor:cd0];
    }
}

static bm_status pvs_run_mpsg(BmPowerVsState *st, pvs_cand c)
{
    @autoreleasepool {
        const int use_ev = (c == PC_MPSG_EX_L1_EV || c == PC_MPSG_EX_L0_EV ||
                            c == PC_MPSG_L1_EV || c == PC_MPSG_L0_EV);
        const int use_ex = (c == PC_MPSG_EX_L1 || c == PC_MPSG_EX_L1_EV ||
                            c == PC_MPSG_EX_L0 || c == PC_MPSG_EX_L0_EV);
        const int use_l1 = (c == PC_MPSG_EX_L1 || c == PC_MPSG_EX_L1_EV ||
                            c == PC_MPSG_L1 || c == PC_MPSG_L1_EV);
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_queue];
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
        return wait_cb_pvs(mcb.commandBuffer, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Deterministic Meshed Transmission Grid Generator (for Cases 1, 2, 4)
// ---------------------------------------------------------------------------

static int pvs_build_grid(uint32_t n, uint64_t seed, int with_tx,
                          uint32_t *m_out, uint32_t *nnz_out,
                          bm_power_branch **br_out, float **gs_out,
                          float **bs_out, uint32_t **bt_out,
                          uint32_t **rp_out, uint32_t **ci_out)
{
    uint64_t st = seed;
    const uint32_t max_m = 2u * n;
    bm_power_branch *br = (bm_power_branch *)calloc(max_m, sizeof(bm_power_branch));
    float *gs = (float *)calloc(n, sizeof(float));
    float *bs = (float *)calloc(n, sizeof(float));
    uint32_t *bt = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *rp = (uint32_t *)calloc(n + 1u, sizeof(uint32_t));
    if (!br || !gs || !bs || !bt || !rp) {
        free(br); free(gs); free(bs); free(bt); free(rp);
        return 0;
    }
    uint32_t m = 0u;
    // Backbone ring (degree 2)
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t j = (i + 1u) % n;
        const float x = (float)(0.04 + 0.08 * pvs_u01(&st));
        const float r = (float)(x * (0.08 + 0.14 * pvs_u01(&st)));
        const float bsh = (float)(0.01 + 0.03 * pvs_u01(&st));
        float tap = 1.0f, shift = 0.0f;
        if (with_tx && (i % 5u == 0u)) {
            tap = (float)(0.96 + 0.08 * pvs_u01(&st));
            shift = (float)(-0.06 + 0.12 * pvs_u01(&st));
        }
        br[m++] = (bm_power_branch){i, j, r, x, bsh, tap, shift, 1.5f};
    }
    // Regular bounded-degree chords (step 5 and step 11 on even buses)
    const uint32_t n_ch = n >= 16u ? (n / 2u) : (n >= 6u ? (n / 3u) : 1u);
    for (uint32_t c = 0u; c < n_ch && m < max_m; c++) {
        const uint32_t i = (c * 2u) % n;
        const uint32_t step = (c & 1u) ? (n > 11u ? 11u : 3u) : (n > 5u ? 5u : 2u);
        const uint32_t j = (i + step) % n;
        if (i == j) continue;
        const float x = (float)(0.05 + 0.10 * pvs_u01(&st));
        const float r = (float)(x * (0.08 + 0.14 * pvs_u01(&st)));
        const float bsh = (float)(0.005 + 0.02 * pvs_u01(&st));
        br[m++] = (bm_power_branch){i, j, r, x, bsh, 1.0f, 0.0f, 1.5f};
    }
    for (uint32_t i = 0u; i < n; i++) {
        gs[i] = (float)(0.001 + 0.004 * pvs_u01(&st));
        bs[i] = (float)(-0.02 + 0.04 * pvs_u01(&st));
        if (i == 0u) bt[i] = BM_POWER_BUS_SLACK;
        else if (i % 7u == 0u) bt[i] = BM_POWER_BUS_PV;
        else bt[i] = BM_POWER_BUS_PQ;
    }
    uint32_t nnz = 0u;
    if (bm_power_ybus_pattern(n, m, br, rp, NULL, 0u, &nnz) != BM_OK) {
        free(br); free(gs); free(bs); free(bt); free(rp);
        return 0;
    }
    uint32_t *ci = (uint32_t *)malloc((size_t)nnz * sizeof(uint32_t));
    if (!ci || bm_power_ybus_pattern(n, m, br, rp, ci, nnz, &nnz) != BM_OK) {
        free(br); free(gs); free(bs); free(bt); free(rp); free(ci);
        return 0;
    }
    *m_out = m;
    *nnz_out = nnz;
    *br_out = br;
    *gs_out = gs;
    *bs_out = bs;
    *bt_out = bt;
    *rp_out = rp;
    *ci_out = ci;
    return 1;
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Y_bus Assembly + Batched Kirchhoff Power Mismatch
// ---------------------------------------------------------------------------

static void base_ybus_assemble_cpu(const bm_power_branch *br, const float *gs,
                                   const float *bs, const uint32_t *rp,
                                   const uint32_t *ci, uint32_t n, uint32_t m,
                                   uint32_t nnz, float *yg, float *yb)
{
    memset(yg, 0, (size_t)nnz * sizeof(float));
    memset(yb, 0, (size_t)nnz * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t lo = rp[i], hi = rp[i + 1u];
        while (lo < hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1u);
            if (ci[mid] < i) lo = mid + 1u;
            else hi = mid;
        }
        if (lo < rp[i + 1u] && ci[lo] == i) {
            yg[lo] += gs[i];
            yb[lo] += bs[i];
        }
    }
    for (uint32_t e = 0u; e < m; e++) {
        const uint32_t f = br[e].from_bus, t = br[e].to_bus;
        const float r = br[e].r, x = br[e].x, bsh = br[e].b_sh;
        const float tap = br[e].tap == 0.0f ? 1.0f : br[e].tap;
        const float sh = br[e].shift;
        const float sc = fmaxf(fabsf(r), fabsf(x));
        const float rs = r / sc, xs = x / sc;
        const float d = (rs * rs + xs * xs) * sc;
        const float g = rs / d, b = -xs / d;
        const float a2 = tap * tap;
        const float cs = cosf(sh), sn = sinf(sh);
        const float yff_g = g / a2, yff_b = (b + 0.5f * bsh) / a2;
        const float ytt_g = g, ytt_b = b + 0.5f * bsh;
        const float yft_g = -(g * cs - b * sn) / tap;
        const float yft_b = -(g * sn + b * cs) / tap;
        const float ytf_g = -(g * cs + b * sn) / tap;
        const float ytf_b = -(-g * sn + b * cs) / tap;

        // Helper inline binary search for CSR entries
        const uint32_t rows[4] = {f, t, f, t};
        const uint32_t cols[4] = {f, t, t, f};
        const float vg[4] = {yff_g, ytt_g, yft_g, ytf_g};
        const float vb[4] = {yff_b, ytt_b, yft_b, ytf_b};
        for (int k = 0; k < 4; k++) {
            uint32_t lo = rp[rows[k]], hi = rp[rows[k] + 1u];
            while (lo < hi) {
                const uint32_t mid = lo + ((hi - lo) >> 1u);
                if (ci[mid] < cols[k]) lo = mid + 1u;
                else hi = mid;
            }
            if (lo < rp[rows[k] + 1u] && ci[lo] == cols[k]) {
                yg[lo] += vg[k];
                yb[lo] += vb[k];
            }
        }
    }
}

static bm_status base_ybus_run_cpu(BmPowerVsState *st, int use_vforce)
{
    const uint32_t n = st->d_ybus.n_buses, m = st->d_ybus.n_branches;
    const uint32_t nnz = st->d_ybus.nnz, B = st->d_ybus.n_scenarios;
    base_ybus_assemble_cpu(st->b_br, st->b_gs, st->b_bs, st->b_rp, st->b_ci,
                           n, m, nnz, st->b_yg, st->b_yb);
    const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        float *vr = st->w0 + (size_t)p * n;
        float *vi = st->w1 + (size_t)p * n;
        for (uint32_t s = s0; s < s1; s++) {
            const float *vm = st->b_vm + (size_t)s * n;
            const float *va = st->b_va + (size_t)s * n;
            const float *ps = st->b_ps + (size_t)s * n;
            const float *qs = st->b_qs + (size_t)s * n;
            float *pc = st->b_pc + (size_t)s * n;
            float *qc = st->b_qc + (size_t)s * n;
            float *dp = st->b_dp + (size_t)s * n;
            float *dq = st->b_dq + (size_t)s * n;
            if (use_vforce) {
                int cnt = (int)n;
                vvsincosf(vi, vr, va, &cnt);
                for (uint32_t i = 0u; i < n; i++) {
                    vr[i] *= vm[i];
                    vi[i] *= vm[i];
                }
            } else {
                for (uint32_t i = 0u; i < n; i++) {
                    vr[i] = vm[i] * cosf(va[i]);
                    vi[i] = vm[i] * sinf(va[i]);
                }
            }
            float mm = 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                float ir = 0.0f, ii = 0.0f;
                const uint32_t a = st->b_rp[i], b = st->b_rp[i + 1u];
                for (uint32_t k = a; k < b; k++) {
                    const uint32_t j = st->b_ci[k];
                    const float g = st->b_yg[k], bb = st->b_yb[k];
                    ir += g * vr[j] - bb * vi[j];
                    ii += g * vi[j] + bb * vr[j];
                }
                const float p_c = vr[i] * ir + vi[i] * ii;
                const float q_c = vi[i] * ir - vr[i] * ii;
                pc[i] = p_c;
                qc[i] = q_c;
                const uint32_t bt = st->b_btype[i];
                const float d_p = (bt == BM_POWER_BUS_SLACK) ? 0.0f : (ps[i] - p_c);
                const float d_q = (bt == BM_POWER_BUS_PQ) ? (qs[i] - q_c) : 0.0f;
                dp[i] = d_p;
                dq[i] = d_q;
                const float e = fmaxf(fabsf(d_p), fabsf(d_q));
                if (e > mm) mm = e;
            }
            st->b_mm[s] = mm;
        }
    });
    return BM_OK;
}

static void build_ybus_mpsgraph(BmPowerVsState *st, MPSGraph *g,
                                NSArray<MPSGraphTensor *> * __strong *ins_out,
                                NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger B = (NSInteger)st->d_ybus.n_scenarios;
    const NSInteger N = (NSInteger)st->d_ybus.n_buses;
    const NSInteger D = (NSInteger)st->ybus_dmax;
    // Inputs: ell_col [N*D] i32, ell_g [1,N,D], ell_b [1,N,D],
    //         vm [B,N], va [B,N], ps [B,N], qs [B,N], pmask [1,N], qmask [1,N]
    MPSGraphTensor *t_col = [g placeholderWithShape:@[@(N * D)] dataType:MPSDataTypeInt32 name:@"col"];
    MPSGraphTensor *t_eg = [g placeholderWithShape:@[@1, @(N), @(D)] dataType:MPSDataTypeFloat32 name:@"eg"];
    MPSGraphTensor *t_eb = [g placeholderWithShape:@[@1, @(N), @(D)] dataType:MPSDataTypeFloat32 name:@"eb"];
    MPSGraphTensor *t_vm = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"vm"];
    MPSGraphTensor *t_va = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"va"];
    MPSGraphTensor *t_ps = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"ps"];
    MPSGraphTensor *t_qs = [g placeholderWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32 name:@"qs"];
    MPSGraphTensor *t_pm = [g placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32 name:@"pm"];
    MPSGraphTensor *t_qm = [g placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32 name:@"qm"];

    MPSGraphTensor *vr = [g multiplicationWithPrimaryTensor:t_vm secondaryTensor:[g cosWithTensor:t_va name:nil] name:nil];
    MPSGraphTensor *vi = [g multiplicationWithPrimaryTensor:t_vm secondaryTensor:[g sinWithTensor:t_va name:nil] name:nil];
    MPSGraphTensor *vr_g = [g gatherWithUpdatesTensor:vr indicesTensor:t_col axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *vi_g = [g gatherWithUpdatesTensor:vi indicesTensor:t_col axis:1 batchDimensions:0 name:nil];
    vr_g = [g reshapeTensor:vr_g withShape:@[@(B), @(N), @(D)] name:nil];
    vi_g = [g reshapeTensor:vi_g withShape:@[@(B), @(N), @(D)] name:nil];

    MPSGraphTensor *ir_t = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_eg secondaryTensor:vr_g name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:t_eb secondaryTensor:vi_g name:nil] name:nil];
    MPSGraphTensor *ii_t = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_eg secondaryTensor:vi_g name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:t_eb secondaryTensor:vr_g name:nil] name:nil];
    MPSGraphTensor *ir = [g reshapeTensor:[g reductionSumWithTensor:ir_t axis:-1 name:nil] withShape:@[@(B), @(N)] name:nil];
    MPSGraphTensor *ii = [g reshapeTensor:[g reductionSumWithTensor:ii_t axis:-1 name:nil] withShape:@[@(B), @(N)] name:nil];

    MPSGraphTensor *pc = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vr secondaryTensor:ir name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:ii name:nil] name:nil];
    MPSGraphTensor *qc = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:ir name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:vr secondaryTensor:ii name:nil] name:nil];
    MPSGraphTensor *dp = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_ps secondaryTensor:pc name:nil]
                                            secondaryTensor:t_pm name:nil];
    MPSGraphTensor *dq = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_qs secondaryTensor:qc name:nil]
                                            secondaryTensor:t_qm name:nil];
    MPSGraphTensor *em = [g maximumWithPrimaryTensor:[g absoluteWithTensor:dp name:nil]
                                     secondaryTensor:[g absoluteWithTensor:dq name:nil] name:nil];
    MPSGraphTensor *mm = [g reshapeTensor:[g reductionMaximumWithTensor:em axis:-1 name:nil] withShape:@[@(B)] name:nil];

    *ins_out = @[t_col, t_eg, t_eb, t_vm, t_va, t_ps, t_qs, t_pm, t_qm];
    *outs_out = @[pc, qc, dp, dq, mm];
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Batched Stott-Alsac FDLF AC Power Flow
// ---------------------------------------------------------------------------

static void base_fdlf_build_bp_bpp(BmPowerVsState *st, uint32_t *np_out,
                                   uint32_t *nq_out, uint32_t *pmap,
                                   uint32_t *qmap, float *bp, float *bpp)
{
    const uint32_t n = st->d_acpf.n_buses, m = st->d_acpf.n_branches;
    uint32_t np = 0u, nq = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        pmap[i] = UINT32_MAX;
        qmap[i] = UINT32_MAX;
        if (st->b_btype[i] != BM_POWER_BUS_SLACK) pmap[i] = np++;
        if (st->b_btype[i] == BM_POWER_BUS_PQ) qmap[i] = nq++;
    }
    *np_out = np;
    *nq_out = nq;
    memset(bp, 0, (size_t)np * np * sizeof(float));
    memset(bpp, 0, (size_t)nq * nq * sizeof(float));
    for (uint32_t e = 0u; e < m; e++) {
        const uint32_t f = st->b_br[e].from_bus, t = st->b_br[e].to_bus;
        const float r = st->b_br[e].r, x = st->b_br[e].x, bsh = st->b_br[e].b_sh;
        const float tap = st->b_br[e].tap == 0.0f ? 1.0f : st->b_br[e].tap;
        // XB Stott-Alsac: B' uses -1/x; B'' uses full B = -x/(r^2+x^2) + bsh/2
        const float b1 = 1.0f / x;
        const uint32_t pf = pmap[f], pt = pmap[t];
        if (pf != UINT32_MAX) bp[(size_t)pf * np + pf] += b1 / tap;
        if (pt != UINT32_MAX) bp[(size_t)pt * np + pt] += b1 / tap;
        if (pf != UINT32_MAX && pt != UINT32_MAX) {
            bp[(size_t)pf * np + pt] -= b1 / tap;
            bp[(size_t)pt * np + pf] -= b1 / tap;
        }
        const float sc = fmaxf(fabsf(r), fabsf(x));
        const float rs = r / sc, xs = x / sc;
        const float b2 = xs / ((rs * rs + xs * xs) * sc);
        const uint32_t qf = qmap[f], qt = qmap[t];
        if (qf != UINT32_MAX) bpp[(size_t)qf * nq + qf] += (b2 - 0.5f * bsh) / (tap * tap);
        if (qt != UINT32_MAX) bpp[(size_t)qt * nq + qt] += (b2 - 0.5f * bsh);
        if (qf != UINT32_MAX && qt != UINT32_MAX) {
            bpp[(size_t)qf * nq + qt] -= b2 / tap;
            bpp[(size_t)qt * nq + qf] -= b2 / tap;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (qmap[i] != UINT32_MAX) {
            bpp[(size_t)qmap[i] * nq + qmap[i]] -= st->b_bs[i];
        }
    }
}

static bm_status base_acpf_run(BmPowerVsState *st, pvs_cand cand)
{
    const uint32_t n = st->d_acpf.n_buses, m = st->d_acpf.n_branches;
    const uint32_t nnz = st->d_acpf.nnz, B = st->d_acpf.n_scenarios;
    const uint32_t max_it = st->d_acpf.max_iters;
    const float tol = st->d_acpf.tol;
    const float vmin = st->d_acpf.min_v, vmax = st->d_acpf.max_v;

    base_ybus_assemble_cpu(st->b_br, st->b_gs, st->b_bs, st->b_rp, st->b_ci,
                           n, m, nnz, st->b_yg, st->b_yb);
    uint32_t np = 0u, nq = 0u;
    uint32_t *pmap = st->wu0;
    uint32_t *qmap = st->wu1;
    float *bp = st->w0;
    float *bpp = st->w1;
    base_fdlf_build_bp_bpp(st, &np, &nq, pmap, qmap, bp, bpp);

    if (cand == PC_BLAS_GCD10) {
        // Accelerate $NEWLAPACK invert B' and B'', then batched cblas_sgemm + vForce!
        __LAPACK_int ni_p = (__LAPACK_int)np, ni_q = (__LAPACK_int)nq;
        __LAPACK_int info = 0;
        __LAPACK_int lwork = (__LAPACK_int)(np * 64u);
        if (lwork < 256) lwork = 256;
        if (np > 0u) {
            sgetrf_(&ni_p, &ni_p, bp, &ni_p, st->wl0, &info);
            if (info != 0) return BM_ERR_RANGE;
            sgetri_(&ni_p, bp, &ni_p, st->wl0, st->w7, &lwork, &info);
            if (info != 0) return BM_ERR_RANGE;
        }
        if (nq > 0u) {
            sgetrf_(&ni_q, &ni_q, bpp, &ni_q, st->wl1, &info);
            if (info != 0) return BM_ERR_RANGE;
            sgetri_(&ni_q, bpp, &ni_q, st->wl1, st->w7, &lwork, &info);
            if (info != 0) return BM_ERR_RANGE;
        }
        memcpy(st->b_vm_o, st->b_vm, (size_t)B * n * sizeof(float));
        memcpy(st->b_va_o, st->b_va, (size_t)B * n * sizeof(float));
        memset(st->b_cv_o, 0, (size_t)B * sizeof(uint32_t));
        memset(st->b_it_o, 0, (size_t)B * sizeof(uint32_t));

        float *rhs_p = st->w2; // [B, np]
        float *dx_p = st->w3;  // [B, np]
        float *rhs_q = st->w4; // [B, nq]
        float *dx_q = st->w5;  // [B, nq]
        const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;

        for (uint32_t it = 0u; it < max_it; it++) {
            // Compute P mismatch + check convergence
            __block uint32_t any_act = 0u;
            dispatch_apply(parts, st->q_gcd, ^(size_t p) {
                const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
                const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
                float *vr = st->w8 + (size_t)p * n;
                float *vi = st->w9 + (size_t)p * n;
                uint32_t loc_act = 0u;
                for (uint32_t s = s0; s < s1; s++) {
                    if (st->b_cv_o[s]) {
                        memset(rhs_p + (size_t)s * np, 0, np * sizeof(float));
                        continue;
                    }
                    const float *vm = st->b_vm_o + (size_t)s * n;
                    const float *va = st->b_va_o + (size_t)s * n;
                    const float *ps = st->b_ps + (size_t)s * n;
                    const float *qs = st->b_qs + (size_t)s * n;
                    float *pc = st->b_pc + (size_t)s * n;
                    float *qc = st->b_qc + (size_t)s * n;
                    int cnt = (int)n;
                    vvsincosf(vi, vr, va, &cnt);
                    for (uint32_t i = 0u; i < n; i++) {
                        vr[i] *= vm[i];
                        vi[i] *= vm[i];
                    }
                    float mm = 0.0f;
                    for (uint32_t i = 0u; i < n; i++) {
                        float ir = 0.0f, ii = 0.0f;
                        for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                            const uint32_t j = st->b_ci[k];
                            ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                            ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                        }
                        pc[i] = vr[i] * ir + vi[i] * ii;
                        qc[i] = vi[i] * ir - vr[i] * ii;
                        const uint32_t bt = st->b_btype[i];
                        const float dp = bt == BM_POWER_BUS_SLACK ? 0.0f : (ps[i] - pc[i]);
                        const float dq = bt == BM_POWER_BUS_PQ ? (qs[i] - qc[i]) : 0.0f;
                        const float e = fmaxf(fabsf(dp), fabsf(dq));
                        if (e > mm) mm = e;
                        if (pmap[i] != UINT32_MAX) {
                            rhs_p[(size_t)s * np + pmap[i]] = dp / fmaxf(vm[i], 1e-6f);
                        }
                    }
                    st->b_mm[s] = mm;
                    if (mm < tol) {
                        st->b_cv_o[s] = 1u;
                        st->b_it_o[s] = it;
                        memset(rhs_p + (size_t)s * np, 0, np * sizeof(float));
                    } else {
                        loc_act = 1u;
                    }
                }
                if (loc_act) __atomic_store_n(&any_act, 1u, __ATOMIC_RELAXED);
            });
            if (!any_act) break;

            // Batched angle update: dx_p[B, np] = rhs_p[B, np] * (B'^-1)^T
            if (np > 0u) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)B, (int)np, (int)np, 1.0f,
                            rhs_p, (int)np, bp, (int)np, 0.0f, dx_p, (int)np);
            }
            // Apply angle step & compute Q mismatch
            dispatch_apply(parts, st->q_gcd, ^(size_t p) {
                const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
                const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
                float *vr = st->w8 + (size_t)p * n;
                float *vi = st->w9 + (size_t)p * n;
                for (uint32_t s = s0; s < s1; s++) {
                    if (st->b_cv_o[s]) {
                        if (nq > 0u) memset(rhs_q + (size_t)s * nq, 0, nq * sizeof(float));
                        continue;
                    }
                    float *vm = st->b_vm_o + (size_t)s * n;
                    float *va = st->b_va_o + (size_t)s * n;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (pmap[i] != UINT32_MAX) va[i] += dx_p[(size_t)s * np + pmap[i]];
                    }
                    if (nq == 0u) continue;
                    int cnt = (int)n;
                    vvsincosf(vi, vr, va, &cnt);
                    for (uint32_t i = 0u; i < n; i++) {
                        vr[i] *= vm[i];
                        vi[i] *= vm[i];
                    }
                    const float *qs = st->b_qs + (size_t)s * n;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (qmap[i] == UINT32_MAX) continue;
                        float ir = 0.0f, ii = 0.0f;
                        for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                            const uint32_t j = st->b_ci[k];
                            ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                            ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                        }
                        const float qc = vi[i] * ir - vr[i] * ii;
                        rhs_q[(size_t)s * nq + qmap[i]] = (qs[i] - qc) / fmaxf(vm[i], 1e-6f);
                    }
                }
            });
            if (nq > 0u) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)B, (int)nq, (int)nq, 1.0f,
                            rhs_q, (int)nq, bpp, (int)nq, 0.0f, dx_q, (int)nq);
                dispatch_apply(parts, st->q_gcd, ^(size_t p) {
                    const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
                    const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
                    for (uint32_t s = s0; s < s1; s++) {
                        if (st->b_cv_o[s]) continue;
                        float *vm = st->b_vm_o + (size_t)s * n;
                        for (uint32_t i = 0u; i < n; i++) {
                            if (qmap[i] != UINT32_MAX) {
                                float nv = vm[i] + dx_q[(size_t)s * nq + qmap[i]];
                                if (nv < vmin) nv = vmin;
                                if (nv > vmax) nv = vmax;
                                vm[i] = nv;
                            }
                        }
                        st->b_it_o[s] = it + 1u;
                    }
                });
            }
        }
        // Final power injection & mismatch refresh for any non-converged scenarios
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
            const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
            float *vr = st->w8 + (size_t)p * n;
            float *vi = st->w9 + (size_t)p * n;
            for (uint32_t s = s0; s < s1; s++) {
                const float *vm = st->b_vm_o + (size_t)s * n;
                const float *va = st->b_va_o + (size_t)s * n;
                const float *ps = st->b_ps + (size_t)s * n;
                const float *qs = st->b_qs + (size_t)s * n;
                float *pc = st->b_pc + (size_t)s * n;
                float *qc = st->b_qc + (size_t)s * n;
                for (uint32_t i = 0u; i < n; i++) {
                    vr[i] = vm[i] * cosf(va[i]);
                    vi[i] = vm[i] * sinf(va[i]);
                }
                float mm = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float ir = 0.0f, ii = 0.0f;
                    for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                        const uint32_t j = st->b_ci[k];
                        ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                        ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                    }
                    pc[i] = vr[i] * ir + vi[i] * ii;
                    qc[i] = vi[i] * ir - vr[i] * ii;
                    const uint32_t bt = st->b_btype[i];
                    const float dp = bt == BM_POWER_BUS_SLACK ? 0.0f : (ps[i] - pc[i]);
                    const float dq = bt == BM_POWER_BUS_PQ ? (qs[i] - qc[i]) : 0.0f;
                    const float e = fmaxf(fabsf(dp), fabsf(dq));
                    if (e > mm) mm = e;
                }
                st->b_mm[s] = mm;
                if (mm < tol) st->b_cv_o[s] = 1u;
            }
        });
        return BM_OK;
    }

    // Factor B' and B'' once: either $NEWLAPACK sgetrf_ (lap+gcd10) or scalar LU (gcd10)
    const int use_lap = (cand == PC_LAP_GCD10);
    if (use_lap) {
        __LAPACK_int ni_p = (__LAPACK_int)np, ni_q = (__LAPACK_int)nq, info = 0;
        if (np > 0u) {
            sgetrf_(&ni_p, &ni_p, bp, &ni_p, st->wl0, &info);
            if (info != 0) return BM_ERR_RANGE;
        }
        if (nq > 0u) {
            sgetrf_(&ni_q, &ni_q, bpp, &ni_q, st->wl1, &info);
            if (info != 0) return BM_ERR_RANGE;
        }
    } else {
        if (np > 0u && !pvs_dense_lu_factor_f32(bp, st->wu2, np)) return BM_ERR_RANGE;
        if (nq > 0u && !pvs_dense_lu_factor_f32(bpp, st->wu2 + n, nq)) return BM_ERR_RANGE;
    }

    const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        float *vr = st->w8 + (size_t)p * n;
        float *vi = st->w9 + (size_t)p * n;
        float *rhs = st->w10 + (size_t)p * n;
        float *sol = st->w11 + (size_t)p * n;
        for (uint32_t s = s0; s < s1; s++) {
            float *vm = st->b_vm_o + (size_t)s * n;
            float *va = st->b_va_o + (size_t)s * n;
            memcpy(vm, st->b_vm + (size_t)s * n, n * sizeof(float));
            memcpy(va, st->b_va + (size_t)s * n, n * sizeof(float));
            const float *ps = st->b_ps + (size_t)s * n;
            const float *qs = st->b_qs + (size_t)s * n;
            float *pc = st->b_pc + (size_t)s * n;
            float *qc = st->b_qc + (size_t)s * n;
            uint32_t conv = 0u, it_used = 0u;
            float mm = 0.0f;
            for (uint32_t it = 0u; it < max_it; it++) {
                for (uint32_t i = 0u; i < n; i++) {
                    vr[i] = vm[i] * cosf(va[i]);
                    vi[i] = vm[i] * sinf(va[i]);
                }
                mm = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float ir = 0.0f, ii = 0.0f;
                    for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                        const uint32_t j = st->b_ci[k];
                        ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                        ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                    }
                    pc[i] = vr[i] * ir + vi[i] * ii;
                    qc[i] = vi[i] * ir - vr[i] * ii;
                    const uint32_t bt = st->b_btype[i];
                    const float dp = bt == BM_POWER_BUS_SLACK ? 0.0f : (ps[i] - pc[i]);
                    const float dq = bt == BM_POWER_BUS_PQ ? (qs[i] - qc[i]) : 0.0f;
                    const float e = fmaxf(fabsf(dp), fabsf(dq));
                    if (e > mm) mm = e;
                    if (pmap[i] != UINT32_MAX) rhs[pmap[i]] = dp / fmaxf(vm[i], 1e-6f);
                }
                if (mm < tol) {
                    conv = 1u;
                    it_used = it;
                    break;
                }
                if (np > 0u) {
                    if (use_lap) {
                        char tr = 'T'; // bp stored row-major, Fortran col-major sees bp^T
                        __LAPACK_int ni = (__LAPACK_int)np, nrhs = 1, info = 0;
                        sgetrs_(&tr, &ni, &nrhs, bp, &ni, st->wl0, rhs, &ni, &info);
                        for (uint32_t i = 0u; i < n; i++) {
                            if (pmap[i] != UINT32_MAX) va[i] += rhs[pmap[i]];
                        }
                    } else {
                        pvs_dense_lu_solve_f32(bp, st->wu2, rhs, sol, np);
                        for (uint32_t i = 0u; i < n; i++) {
                            if (pmap[i] != UINT32_MAX) va[i] += sol[pmap[i]];
                        }
                    }
                }
                if (nq > 0u) {
                    for (uint32_t i = 0u; i < n; i++) {
                        vr[i] = vm[i] * cosf(va[i]);
                        vi[i] = vm[i] * sinf(va[i]);
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        if (qmap[i] == UINT32_MAX) continue;
                        float ir = 0.0f, ii = 0.0f;
                        for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                            const uint32_t j = st->b_ci[k];
                            ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                            ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                        }
                        rhs[qmap[i]] = (qs[i] - (vi[i] * ir - vr[i] * ii)) / fmaxf(vm[i], 1e-6f);
                    }
                    if (use_lap) {
                        char tr = 'T';
                        __LAPACK_int ni = (__LAPACK_int)nq, nrhs = 1, info = 0;
                        sgetrs_(&tr, &ni, &nrhs, bpp, &ni, st->wl1, rhs, &ni, &info);
                        for (uint32_t i = 0u; i < n; i++) {
                            if (qmap[i] != UINT32_MAX) {
                                float nv = vm[i] + rhs[qmap[i]];
                                if (nv < vmin) nv = vmin;
                                if (nv > vmax) nv = vmax;
                                vm[i] = nv;
                            }
                        }
                    } else {
                        pvs_dense_lu_solve_f32(bpp, st->wu2 + n, rhs, sol, nq);
                        for (uint32_t i = 0u; i < n; i++) {
                            if (qmap[i] != UINT32_MAX) {
                                float nv = vm[i] + sol[qmap[i]];
                                if (nv < vmin) nv = vmin;
                                if (nv > vmax) nv = vmax;
                                vm[i] = nv;
                            }
                        }
                    }
                }
                it_used = it + 1u;
            }
            if (!conv) {
                for (uint32_t i = 0u; i < n; i++) {
                    vr[i] = vm[i] * cosf(va[i]);
                    vi[i] = vm[i] * sinf(va[i]);
                }
                mm = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float ir = 0.0f, ii = 0.0f;
                    for (uint32_t k = st->b_rp[i]; k < st->b_rp[i + 1u]; k++) {
                        const uint32_t j = st->b_ci[k];
                        ir += st->b_yg[k] * vr[j] - st->b_yb[k] * vi[j];
                        ii += st->b_yg[k] * vi[j] + st->b_yb[k] * vr[j];
                    }
                    pc[i] = vr[i] * ir + vi[i] * ii;
                    qc[i] = vi[i] * ir - vr[i] * ii;
                    const uint32_t bt = st->b_btype[i];
                    const float dp = bt == BM_POWER_BUS_SLACK ? 0.0f : (ps[i] - pc[i]);
                    const float dq = bt == BM_POWER_BUS_PQ ? (qs[i] - qc[i]) : 0.0f;
                    const float e = fmaxf(fabsf(dp), fabsf(dq));
                    if (e > mm) mm = e;
                }
                if (mm < tol) conv = 1u;
            }
            st->b_mm[s] = mm;
            st->b_it_o[s] = it_used;
            st->b_cv_o[s] = conv;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Woodbury N-1 Contingency & LODF/PTDF Screening
// ---------------------------------------------------------------------------

static bm_status base_cont_run_gcd(BmPowerVsState *st)
{
    const uint32_t n = st->d_cont.n_buses, m = st->d_cont.n_branches;
    const uint32_t K = st->d_cont.n_outages;
    const float eps = st->d_cont.island_tol;
    const uint32_t parts = K < PVS_PARTS ? K : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t k0 = (uint32_t)((uint64_t)p * K / parts);
        const uint32_t k1 = (uint32_t)((uint64_t)(p + 1u) * K / parts);
        for (uint32_t c = k0; c < k1; c++) {
            const uint32_t ko = st->b_oi[c];
            const uint32_t uk = st->b_bf[ko], vk = st->b_bt[ko];
            const float bk = st->b_bb[ko];
            const float *xu = st->b_xb + (size_t)uk * n;
            const float *xv = st->b_xb + (size_t)vk * n;
            const float ptdf_kk = bk * ((xu[uk] - xv[uk]) - (xu[vk] - xv[vk]));
            const float denom = 1.0f - ptdf_kk;
            if (fabsf(denom) < eps) {
                st->b_is[c] = 1u;
                st->b_ml[c] = 0.0f;
                st->b_wb[c] = ko;
                st->b_ov[c] = 0u;
                st->b_sv[c] = 0.0f;
                continue;
            }
            st->b_is[c] = 0u;
            const float fk0 = st->b_f0[ko];
            float mx = -1.0f, sev = 0.0f;
            uint32_t wb = 0u, ov = 0u;
            for (uint32_t l = 0u; l < m; l++) {
                float pf = 0.0f;
                if (l != ko) {
                    const uint32_t ul = st->b_bf[l], vl = st->b_bt[l];
                    const float ptdf_lk =
                        st->b_bb[l] * ((xu[ul] - xv[ul]) - (xu[vl] - xv[vl]));
                    pf = st->b_f0[l] + (ptdf_lk / denom) * fk0;
                }
                const float load = fabsf(pf) / st->b_fm[l];
                if (load > mx) {
                    mx = load;
                    wb = l;
                }
                if (load > 1.0f) ov++;
                sev += 0.5f * load * load;
            }
            st->b_ml[c] = mx < 0.0f ? 0.0f : mx;
            st->b_wb[c] = wb;
            st->b_ov[c] = ov;
            st->b_sv[c] = sev;
        }
    });
    return BM_OK;
}

static bm_status base_cont_run_sgemm(BmPowerVsState *st)
{
    // Accelerate cblas_sgemm: D_out[K, N] = X[uk, :] - X[vk, :],
    // PTDF[K, M] = D_out[K, N] * H_mon[N, M], then 10-core GCD LODF reduction!
    const uint32_t n = st->d_cont.n_buses, m = st->d_cont.n_branches;
    const uint32_t K = st->d_cont.n_outages;
    const float eps = st->d_cont.island_tol;
    float *d_out = st->w0;  // [K, N]
    float *h_mon = st->w1;  // [N, M] (pre-populated from br_from/br_to/br_b)
    float *ptdf = st->w2;   // [K, M]
    const uint32_t parts = K < PVS_PARTS ? K : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t k0 = (uint32_t)((uint64_t)p * K / parts);
        const uint32_t k1 = (uint32_t)((uint64_t)(p + 1u) * K / parts);
        for (uint32_t c = k0; c < k1; c++) {
            const uint32_t ko = st->b_oi[c];
            const float *xu = st->b_xb + (size_t)st->b_bf[ko] * n;
            const float *xv = st->b_xb + (size_t)st->b_bt[ko] * n;
            float *dst = d_out + (size_t)c * n;
            for (uint32_t i = 0u; i < n; i++) dst[i] = xu[i] - xv[i];
        }
    });
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)K, (int)m, (int)n, 1.0f,
                d_out, (int)n, h_mon, (int)m, 0.0f, ptdf, (int)m);
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t k0 = (uint32_t)((uint64_t)p * K / parts);
        const uint32_t k1 = (uint32_t)((uint64_t)(p + 1u) * K / parts);
        for (uint32_t c = k0; c < k1; c++) {
            const uint32_t ko = st->b_oi[c];
            const float *row = ptdf + (size_t)c * m;
            const float denom = 1.0f - row[ko];
            if (fabsf(denom) < eps) {
                st->b_is[c] = 1u;
                st->b_ml[c] = 0.0f;
                st->b_wb[c] = ko;
                st->b_ov[c] = 0u;
                st->b_sv[c] = 0.0f;
                continue;
            }
            st->b_is[c] = 0u;
            const float fk0 = st->b_f0[ko];
            float mx = -1.0f, sev = 0.0f;
            uint32_t wb = 0u, ov = 0u;
            for (uint32_t l = 0u; l < m; l++) {
                const float pf = (l == ko) ? 0.0f : (st->b_f0[l] + (row[l] / denom) * fk0);
                const float load = fabsf(pf) / st->b_fm[l];
                if (load > mx) {
                    mx = load;
                    wb = l;
                }
                if (load > 1.0f) ov++;
                sev += 0.5f * load * load;
            }
            st->b_ml[c] = mx < 0.0f ? 0.0f : mx;
            st->b_wb[c] = wb;
            st->b_ov[c] = ov;
            st->b_sv[c] = sev;
        }
    });
    return BM_OK;
}

static void build_cont_mpsgraph(BmPowerVsState *st, MPSGraph *g,
                                NSArray<MPSGraphTensor *> * __strong *ins_out,
                                NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger N = (NSInteger)st->d_cont.n_buses;
    const NSInteger M = (NSInteger)st->d_cont.n_branches;
    const NSInteger K = (NSInteger)st->d_cont.n_outages;
    MPSGraphTensor *t_xb = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"xb"];
    MPSGraphTensor *t_uk = [g placeholderWithShape:@[@(K)] dataType:MPSDataTypeInt32 name:@"uk"];
    MPSGraphTensor *t_vk = [g placeholderWithShape:@[@(K)] dataType:MPSDataTypeInt32 name:@"vk"];
    MPSGraphTensor *t_oi = [g placeholderWithShape:@[@(K)] dataType:MPSDataTypeInt32 name:@"oi"];
    MPSGraphTensor *t_ul = [g placeholderWithShape:@[@(M)] dataType:MPSDataTypeInt32 name:@"ul"];
    MPSGraphTensor *t_vl = [g placeholderWithShape:@[@(M)] dataType:MPSDataTypeInt32 name:@"vl"];
    MPSGraphTensor *t_bb = [g placeholderWithShape:@[@1, @(M)] dataType:MPSDataTypeFloat32 name:@"bb"];
    MPSGraphTensor *t_fm = [g placeholderWithShape:@[@1, @(M)] dataType:MPSDataTypeFloat32 name:@"fm"];
    MPSGraphTensor *t_f0 = [g placeholderWithShape:@[@1, @(M)] dataType:MPSDataTypeFloat32 name:@"f0"];

    MPSGraphTensor *xu = [g gatherWithUpdatesTensor:t_xb indicesTensor:t_uk axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *xv = [g gatherWithUpdatesTensor:t_xb indicesTensor:t_vk axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *dk = [g subtractionWithPrimaryTensor:xu secondaryTensor:xv name:nil]; // [K, N]
    MPSGraphTensor *du = [g gatherWithUpdatesTensor:dk indicesTensor:t_ul axis:1 batchDimensions:0 name:nil]; // [K, M]
    MPSGraphTensor *dv = [g gatherWithUpdatesTensor:dk indicesTensor:t_vl axis:1 batchDimensions:0 name:nil]; // [K, M]
    MPSGraphTensor *ptdf = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:du secondaryTensor:dv name:nil]
                                              secondaryTensor:t_bb name:nil]; // [K, M]
    MPSGraphTensor *oi_col = [g reshapeTensor:t_oi withShape:@[@(K), @1] name:nil];
    MPSGraphTensor *ptdf_kk = [g gatherAlongAxis:1 withUpdatesTensor:ptdf indicesTensor:oi_col name:nil]; // [K, 1]
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [g constantWithScalar:(double)st->d_cont.island_tol dataType:MPSDataTypeFloat32];
    MPSGraphTensor *denom = [g subtractionWithPrimaryTensor:one secondaryTensor:ptdf_kk name:nil];
    MPSGraphTensor *is_isl = [g lessThanWithPrimaryTensor:[g absoluteWithTensor:denom name:nil] secondaryTensor:eps name:nil];
    MPSGraphTensor *safe_den = [g selectWithPredicateTensor:is_isl truePredicateTensor:one falsePredicateTensor:denom name:nil];

    // Mask diagonal l == oi[c]
    MPSGraphTensor *m_idx = [g coordinateAlongAxis:0 withShape:@[@(M)] name:nil];
    m_idx = [g reshapeTensor:m_idx withShape:@[@1, @(M)] name:nil];
    MPSGraphTensor *is_self = [g equalWithPrimaryTensor:m_idx secondaryTensor:oi_col name:nil];
    MPSGraphTensor *fk0 = [g reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:t_f0 withShape:@[@(M)] name:nil]
                                                        indicesTensor:t_oi axis:0 batchDimensions:0 name:nil]
                                 withShape:@[@(K), @1] name:nil];
    MPSGraphTensor *lodf = [g divisionWithPrimaryTensor:ptdf secondaryTensor:safe_den name:nil];
    MPSGraphTensor *pf = [g additionWithPrimaryTensor:t_f0
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:lodf secondaryTensor:fk0 name:nil] name:nil];
    pf = [g selectWithPredicateTensor:is_self truePredicateTensor:zero falsePredicateTensor:pf name:nil];
    MPSGraphTensor *load = [g divisionWithPrimaryTensor:[g absoluteWithTensor:pf name:nil] secondaryTensor:t_fm name:nil];
    load = [g selectWithPredicateTensor:is_isl truePredicateTensor:zero falsePredicateTensor:load name:nil];

    MPSGraphTensor *ml = [g reshapeTensor:[g reductionMaximumWithTensor:load axis:1 name:nil] withShape:@[@(K)] name:nil];
    MPSGraphTensor *chalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sv = [g reshapeTensor:[g multiplicationWithPrimaryTensor:chalf
                                                             secondaryTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:load secondaryTensor:load name:nil] axis:1 name:nil] name:nil]
                                withShape:@[@(K)] name:nil];
    MPSGraphTensor *ov_f = [g castTensor:[g greaterThanWithPrimaryTensor:load secondaryTensor:one name:nil]
                                  toType:MPSDataTypeFloat32 name:@"ovf"];
    MPSGraphTensor *ov = [g reshapeTensor:[g reductionSumWithTensor:ov_f axis:1 name:nil] withShape:@[@(K)] name:nil];
    MPSGraphTensor *isl_f = [g reshapeTensor:[g castTensor:is_isl toType:MPSDataTypeFloat32 name:@"islf"] withShape:@[@(K)] name:nil];

    *ins_out = @[t_xb, t_uk, t_vk, t_oi, t_ul, t_vl, t_bb, t_fm, t_f0];
    *outs_out = @[ml, sv, ov, isl_f];
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: Batched DC-OPF Economic Dispatch & LMPs
// ---------------------------------------------------------------------------

static bm_status base_dcopf_run(BmPowerVsState *st, pvs_cand cand)
{
    const uint32_t n = st->d_dcopf.n_buses, m = st->d_dcopf.n_branches;
    const uint32_t g = st->d_dcopf.n_gens, B = st->d_dcopf.n_scenarios;
    const uint32_t nc = m + 1u;
    const uint32_t max_it = st->d_dcopf.max_iters;
    const float tol = st->d_dcopf.tol;
    const float alpha = st->d_dcopf.alpha;
    const uint32_t slack = st->d_dcopf.slack_bus;

    // 1. Scale normalization (same physical scaling as ours)
    float p_sc = 0.0f;
    for (size_t i = 0u; i < (size_t)B * g; i++) {
        p_sc = fmaxf(p_sc, fmaxf(fabsf(st->b_pmn[i]), fabsf(st->b_pmx[i])));
    }
    for (size_t i = 0u; i < (size_t)B * n; i++) p_sc = fmaxf(p_sc, fabsf(st->b_pld[i]));
    if (!(p_sc > 0.0f)) {
        for (uint32_t l = 0u; l < m; l++) p_sc = fmaxf(p_sc, fabsf(st->b_fm[l]));
    }
    if (!(p_sc > 0.0f)) p_sc = 1.0f;

    float c_sc = 0.0f;
    for (uint32_t k = 0u; k < g; k++) {
        c_sc = fmaxf(c_sc, fmaxf(fabsf(st->b_c2[k]) * p_sc, fabsf(st->b_c1[k])));
    }
    if (!(c_sc > 0.0f)) c_sc = 1.0f;
    const float cost_inv = 1.0f / c_sc;

    float *c2s = st->w0;  // [g]
    float *c1s = st->w1;  // [g]
    float *acon = st->w2; // [nc, g]
    float *qmat = st->w3; // [g, g]
    for (uint32_t k = 0u; k < g; k++) {
        c2s[k] = st->b_c2[k] * p_sc * cost_inv;
        c1s[k] = st->b_c1[k] * cost_inv;
    }
    // Constraint matrix A[nc, g]: row 0 = 1^T (system balance), rows 1..m = PTDF[:, gen_bus]
    for (uint32_t k = 0u; k < g; k++) acon[k] = 1.0f;
    for (uint32_t l = 0u; l < m; l++) {
        const uint32_t u = st->b_bf[l], v = st->b_bt[l];
        const float b = st->b_bb[l];
        const float *xu = st->b_xb + (size_t)u * n;
        const float *xv = st->b_xb + (size_t)v * n;
        float *row = acon + (size_t)(l + 1u) * g;
        for (uint32_t k = 0u; k < g; k++) {
            const uint32_t bk = st->b_gb[k];
            row[k] = b * (xu[bk] - xv[bk]);
        }
    }
    float tr_q = 0.0f;
    for (uint32_t k = 0u; k < g; k++) tr_q += c2s[k];
    const float avg_c2 = tr_q / (float)g;
    float rho = st->d_dcopf.rho > 0.0f ? st->d_dcopf.rho : fmaxf(avg_c2, 0.25f);
    if (rho < 0.05f) rho = 0.05f;
    if (rho > 50.0f) rho = 50.0f;

    // Form Q_admm = diag(c2s + rho) + rho * A^T A [g, g]
    if (cand == PC_BLAS_GCD10) {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                    (int)g, (int)g, (int)nc, rho,
                    acon, (int)g, acon, (int)g, 0.0f, qmat, (int)g);
        for (uint32_t k = 0u; k < g; k++) qmat[(size_t)k * g + k] += c2s[k] + rho;
        char uplo = 'L';
        __LAPACK_int ngi = (__LAPACK_int)g, info = 0;
        // Row-major symmetric == col-major symmetric; Fortran 'L' fills C row-major upper triangle!
        spotrf_(&uplo, &ngi, qmat, &ngi, &info);
        if (info != 0) return BM_ERR_RANGE;
        spotri_(&uplo, &ngi, qmat, &ngi, &info);
        if (info != 0) return BM_ERR_RANGE;
        for (uint32_t i = 0u; i < g; i++) {
            for (uint32_t j = i + 1u; j < g; j++) {
                qmat[(size_t)j * g + i] = qmat[(size_t)i * g + j];
            }
        }
        // Form M_at = Q^-1 * A^T [g, nc] scaled by rho
        float *mat_q = st->w4; // [g, nc]
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)g, (int)nc, (int)g, rho,
                    qmat, (int)g, acon, (int)g, 0.0f, mat_q, (int)nc);

        // w4 = mat_q [g, nc], w5 = plo[B,g] | phi[B,g] | zp[B,g] | yp[B,g] | pt[B,g] | rhs[B,g]
        // w6 = lcon[B,nc] | ucon[B,nc] | zc[B,nc] | yc[B,nc] | ax[B,nc] | tmp[B,nc]
        const size_t Bg = (size_t)B * g;
        const size_t Bnc = (size_t)B * nc;
        float *plo = st->w5;
        float *phi = plo + Bg;
        float *zp  = phi + Bg;
        float *yp  = zp  + Bg;
        float *pt  = yp  + Bg;
        float *rhs = pt  + Bg;
        float *lcon = st->w6;
        float *ucon = lcon + Bnc;
        float *zc   = ucon + Bnc;
        float *yc   = zc   + Bnc;
        float *ax   = yc   + Bnc;
        float *tmpc = ax   + Bnc;
        const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;

        // Initialize per-scenario bounds & base flow offsets
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
            const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
            for (uint32_t s = s0; s < s1; s++) {
                const float *pd = st->b_pld + (size_t)s * n;
                float tot_d = 0.0f;
                for (uint32_t i = 0u; i < n; i++) tot_d += pd[i];
                const float td_s = tot_d / p_sc;
                lcon[(size_t)s * nc + 0u] = td_s;
                ucon[(size_t)s * nc + 0u] = td_s;
                for (uint32_t l = 0u; l < m; l++) {
                    const uint32_t u = st->b_bf[l], v = st->b_bt[l];
                    const float b = st->b_bb[l];
                    const float *xu = st->b_xb + (size_t)u * n;
                    const float *xv = st->b_xb + (size_t)v * n;
                    float fl_d = 0.0f;
                    for (uint32_t i = 0u; i < n; i++) fl_d += (xu[i] - xv[i]) * pd[i];
                    fl_d *= b / p_sc;
                    const float fm_s = st->b_fm[l] / p_sc;
                    lcon[(size_t)s * nc + l + 1u] = fl_d - fm_s;
                    ucon[(size_t)s * nc + l + 1u] = fl_d + fm_s;
                }
                for (uint32_t k = 0u; k < g; k++) {
                    const float lo = st->b_pmn[(size_t)s * g + k] / p_sc;
                    const float hi = st->b_pmx[(size_t)s * g + k] / p_sc;
                    plo[(size_t)s * g + k] = lo;
                    phi[(size_t)s * g + k] = hi;
                    zp[(size_t)s * g + k] = 0.5f * (lo + hi);
                    yp[(size_t)s * g + k] = 0.0f;
                }
                for (uint32_t c = 0u; c < nc; c++) {
                    zc[(size_t)s * nc + c] = 0.5f * (lcon[(size_t)s * nc + c] + ucon[(size_t)s * nc + c]);
                    yc[(size_t)s * nc + c] = 0.0f;
                }
            }
        });

        const float stop_tol = 0.05f * tol;
        for (uint32_t it = 0u; it < max_it; it++) {
            dispatch_apply(parts, st->q_gcd, ^(size_t p) {
                const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
                const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
                for (uint32_t s = s0; s < s1; s++) {
                    for (uint32_t k = 0u; k < g; k++) {
                        const size_t idx = (size_t)s * g + k;
                        rhs[idx] = rho * zp[idx] - yp[idx] - c1s[k];
                    }
                    for (uint32_t c = 0u; c < nc; c++) {
                        const size_t idx = (size_t)s * nc + c;
                        tmpc[idx] = zc[idx] - yc[idx] / rho;
                    }
                }
            });
            // pt[B, g] = rhs[B, g] * Q^-1 + tmpc[B, nc] * (rho * Q^-1 A^T)^T
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)B, (int)g, (int)g, 1.0f,
                        rhs, (int)g, qmat, (int)g, 0.0f, pt, (int)g);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)B, (int)g, (int)nc, 1.0f,
                        tmpc, (int)nc, mat_q, (int)nc, 1.0f, pt, (int)g);
            // ax[B, nc] = pt[B, g] * A^T[g, nc]
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)B, (int)nc, (int)g, 1.0f,
                        pt, (int)g, acon, (int)g, 0.0f, ax, (int)nc);

            const int check_now = ((it + 1u) % 20u == 0u) || (it + 1u == max_it);
            __block uint32_t all_conv = 1u;
            dispatch_apply(parts, st->q_gcd, ^(size_t p) {
                const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
                const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
                uint32_t loc_all = 1u;
                for (uint32_t s = s0; s < s1; s++) {
                    float pr = 0.0f, dr = 0.0f;
                    for (uint32_t k = 0u; k < g; k++) {
                        const size_t idx = (size_t)s * g + k;
                        const float z_old = zp[idx];
                        const float prx = alpha * pt[idx] + (1.0f - alpha) * z_old;
                        float zn = prx + yp[idx] / rho;
                        if (zn < plo[idx]) zn = plo[idx];
                        if (zn > phi[idx]) zn = phi[idx];
                        yp[idx] += rho * (prx - zn);
                        zp[idx] = zn;
                        if (check_now) {
                            pr = fmaxf(pr, fabsf(pt[idx] - zn));
                            dr = fmaxf(dr, rho * fabsf(zn - z_old));
                        }
                    }
                    for (uint32_t c = 0u; c < nc; c++) {
                        const size_t idx = (size_t)s * nc + c;
                        const float z_old = zc[idx];
                        const float prx = alpha * ax[idx] + (1.0f - alpha) * z_old;
                        float zn = prx + yc[idx] / rho;
                        if (zn < lcon[idx]) zn = lcon[idx];
                        if (zn > ucon[idx]) zn = ucon[idx];
                        yc[idx] += rho * (prx - zn);
                        zc[idx] = zn;
                        if (check_now) {
                            pr = fmaxf(pr, fabsf(ax[idx] - zn));
                            dr = fmaxf(dr, rho * fabsf(zn - z_old));
                        }
                    }
                    if (check_now) {
                        st->b_pr[s] = pr * p_sc;
                        st->b_dr[s] = dr * c_sc;
                        const uint32_t cv = (pr <= stop_tol && dr <= stop_tol) ? 1u : 0u;
                        if (!cv) loc_all = 0u;
                    }
                }
                if (!loc_all) __atomic_store_n(&all_conv, 0u, __ATOMIC_RELAXED);
            });
            if (check_now && all_conv) break;
        }

        // Unscale outputs & recover exact theta, flow, LMPs, congestion flags
        dispatch_apply(parts, st->q_gcd, ^(size_t p) {
            const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
            const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
            float *pnet = st->w7 + (size_t)p * n;
            for (uint32_t s = s0; s < s1; s++) {
                float *pg = st->b_pg + (size_t)s * g;
                float *th = st->b_th + (size_t)s * n;
                float *fl = st->b_fl + (size_t)s * m;
                float *lm = st->b_lm + (size_t)s * n;
                uint32_t *cg = st->b_cg + (size_t)s * m;
                const float *pd = st->b_pld + (size_t)s * n;
                for (uint32_t i = 0u; i < n; i++) pnet[i] = -pd[i];
                float obj = 0.0f;
                for (uint32_t k = 0u; k < g; k++) {
                    const float pv = zp[(size_t)s * g + k] * p_sc;
                    pg[k] = pv;
                    pnet[st->b_gb[k]] += pv;
                    obj += 0.5f * st->b_c2[k] * pv * pv + st->b_c1[k] * pv;
                }
                for (uint32_t i = 0u; i < n; i++) {
                    if (i == slack) { th[i] = 0.0f; continue; }
                    const float *xr = st->b_xb + (size_t)i * n;
                    float sum = 0.0f;
                    for (uint32_t j = 0u; j < n; j++) sum += xr[j] * pnet[j];
                    th[i] = sum;
                }
                const float lam_e = -yc[(size_t)s * nc + 0u] * c_sc;
                for (uint32_t i = 0u; i < n; i++) lm[i] = lam_e;
                for (uint32_t l = 0u; l < m; l++) {
                    const uint32_t u = st->b_bf[l], v = st->b_bt[l];
                    const float b = st->b_bb[l];
                    const float f = b * (th[u] - th[v]);
                    fl[l] = f;
                    const float mu = yc[(size_t)s * nc + l + 1u] * c_sc;
                    if (mu > 1e-4f && f >= st->b_fm[l] - 1e-3f * p_sc) cg[l] = 1u;
                    else if (mu < -1e-4f && f <= -st->b_fm[l] + 1e-3f * p_sc) cg[l] = 2u;
                    else cg[l] = 0u;
                    if (fabsf(mu) > 0.0f) {
                        const float *xu = st->b_xb + (size_t)u * n;
                        const float *xv = st->b_xb + (size_t)v * n;
                        for (uint32_t i = 0u; i < n; i++) {
                            lm[i] -= mu * b * (xu[i] - xv[i]);
                        }
                    }
                }
                st->b_ob[s] = obj;
                st->b_cv[s] = (st->b_pr[s] <= tol * p_sc * 2.0f &&
                               st->b_dr[s] <= tol * c_sc * 2.0f) ? 1u : 0u;
            }
        });
        return BM_OK;
    }

    // Pure zero-malloc 10-core GCD scalar ADMM DC-OPF (gcd10)
    memset(qmat, 0, (size_t)g * g * sizeof(float));
    for (uint32_t c = 0u; c < nc; c++) {
        const float *row = acon + (size_t)c * g;
        for (uint32_t i = 0u; i < g; i++) {
            const float ri = rho * row[i];
            for (uint32_t j = 0u; j <= i; j++) {
                qmat[(size_t)i * g + j] += ri * row[j];
            }
        }
    }
    for (uint32_t i = 0u; i < g; i++) {
        qmat[(size_t)i * g + i] += c2s[i] + rho;
        for (uint32_t j = i + 1u; j < g; j++) qmat[(size_t)i * g + j] = qmat[(size_t)j * g + i];
    }
    if (!pvs_dense_chol_factor_f32(qmat, g)) return BM_ERR_RANGE;

    const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        const size_t stride = 6u * g + 5u * nc + n;
        float *ws = st->w8 + (size_t)p * stride;
        float *plo = ws;
        float *phi = plo + g;
        float *zp  = phi + g;
        float *yp  = zp  + g;
        float *pt  = yp  + g;
        float *rhs = pt  + g;
        float *lcon = rhs + g;
        float *ucon = lcon + nc;
        float *zc   = ucon + nc;
        float *yc   = zc   + nc;
        float *ax   = yc   + nc;
        float *pnet = ax   + nc;
        const float stop_tol = 0.05f * tol;

        for (uint32_t s = s0; s < s1; s++) {
            const float *pd = st->b_pld + (size_t)s * n;
            float tot_d = 0.0f;
            for (uint32_t i = 0u; i < n; i++) tot_d += pd[i];
            lcon[0] = ucon[0] = tot_d / p_sc;
            for (uint32_t l = 0u; l < m; l++) {
                const uint32_t u = st->b_bf[l], v = st->b_bt[l];
                const float b = st->b_bb[l];
                const float *xu = st->b_xb + (size_t)u * n;
                const float *xv = st->b_xb + (size_t)v * n;
                float fl_d = 0.0f;
                for (uint32_t i = 0u; i < n; i++) fl_d += (xu[i] - xv[i]) * pd[i];
                fl_d *= b / p_sc;
                const float fm_s = st->b_fm[l] / p_sc;
                lcon[l + 1u] = fl_d - fm_s;
                ucon[l + 1u] = fl_d + fm_s;
            }
            for (uint32_t k = 0u; k < g; k++) {
                plo[k] = st->b_pmn[(size_t)s * g + k] / p_sc;
                phi[k] = st->b_pmx[(size_t)s * g + k] / p_sc;
                zp[k] = 0.5f * (plo[k] + phi[k]);
                yp[k] = 0.0f;
            }
            for (uint32_t c = 0u; c < nc; c++) {
                zc[c] = 0.5f * (lcon[c] + ucon[c]);
                yc[c] = 0.0f;
            }
            float pr = 0.0f, dr = 0.0f;
            uint32_t conv = 0u;
            for (uint32_t it = 0u; it < max_it; it++) {
                for (uint32_t k = 0u; k < g; k++) rhs[k] = rho * zp[k] - yp[k] - c1s[k];
                for (uint32_t c = 0u; c < nc; c++) {
                    const float vc = rho * zc[c] - yc[c];
                    const float *row = acon + (size_t)c * g;
                    for (uint32_t k = 0u; k < g; k++) rhs[k] += vc * row[k];
                }
                pvs_dense_chol_solve_f32(qmat, rhs, pt, g);
                pr = 0.0f; dr = 0.0f;
                for (uint32_t k = 0u; k < g; k++) {
                    const float z_old = zp[k];
                    const float prx = alpha * pt[k] + (1.0f - alpha) * z_old;
                    float zn = prx + yp[k] / rho;
                    if (zn < plo[k]) zn = plo[k];
                    if (zn > phi[k]) zn = phi[k];
                    yp[k] += rho * (prx - zn);
                    zp[k] = zn;
                    pr = fmaxf(pr, fabsf(pt[k] - zn));
                    dr = fmaxf(dr, rho * fabsf(zn - z_old));
                }
                for (uint32_t c = 0u; c < nc; c++) {
                    const float *row = acon + (size_t)c * g;
                    float sum = 0.0f;
                    for (uint32_t k = 0u; k < g; k++) sum += row[k] * pt[k];
                    ax[c] = sum;
                    const float z_old = zc[c];
                    const float prx = alpha * sum + (1.0f - alpha) * z_old;
                    float zn = prx + yc[c] / rho;
                    if (zn < lcon[c]) zn = lcon[c];
                    if (zn > ucon[c]) zn = ucon[c];
                    yc[c] += rho * (prx - zn);
                    zc[c] = zn;
                    pr = fmaxf(pr, fabsf(sum - zn));
                    dr = fmaxf(dr, rho * fabsf(zn - z_old));
                }
                if (pr <= stop_tol && dr <= stop_tol) {
                    conv = 1u;
                    break;
                }
            }
            float *pg = st->b_pg + (size_t)s * g;
            float *th = st->b_th + (size_t)s * n;
            float *fl = st->b_fl + (size_t)s * m;
            float *lm = st->b_lm + (size_t)s * n;
            uint32_t *cg = st->b_cg + (size_t)s * m;
            for (uint32_t i = 0u; i < n; i++) pnet[i] = -pd[i];
            float obj = 0.0f;
            for (uint32_t k = 0u; k < g; k++) {
                const float pv = zp[k] * p_sc;
                pg[k] = pv;
                pnet[st->b_gb[k]] += pv;
                obj += 0.5f * st->b_c2[k] * pv * pv + st->b_c1[k] * pv;
            }
            for (uint32_t i = 0u; i < n; i++) {
                if (i == slack) { th[i] = 0.0f; continue; }
                const float *xr = st->b_xb + (size_t)i * n;
                float sum = 0.0f;
                for (uint32_t j = 0u; j < n; j++) sum += xr[j] * pnet[j];
                th[i] = sum;
            }
            const float lam_e = -yc[0] * c_sc;
            for (uint32_t i = 0u; i < n; i++) lm[i] = lam_e;
            for (uint32_t l = 0u; l < m; l++) {
                const uint32_t u = st->b_bf[l], v = st->b_bt[l];
                const float b = st->b_bb[l];
                const float f = b * (th[u] - th[v]);
                fl[l] = f;
                const float mu = yc[l + 1u] * c_sc;
                if (mu > 1e-4f && f >= st->b_fm[l] - 1e-3f * p_sc) cg[l] = 1u;
                else if (mu < -1e-4f && f <= -st->b_fm[l] + 1e-3f * p_sc) cg[l] = 2u;
                else cg[l] = 0u;
                if (fabsf(mu) > 0.0f) {
                    const float *xu = st->b_xb + (size_t)u * n;
                    const float *xv = st->b_xb + (size_t)v * n;
                    for (uint32_t i = 0u; i < n; i++) {
                        lm[i] -= mu * b * (xu[i] - xv[i]);
                    }
                }
            }
            st->b_ob[s] = obj;
            st->b_pr[s] = pr * p_sc;
            st->b_dr[s] = dr * c_sc;
            st->b_cv[s] = conv;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: Single-CB Multi-Machine RK4 Electromechanical Swing
// ---------------------------------------------------------------------------

static inline void swing_accel_cpu(uint32_t G, const float *mi, const float *di,
                                   const float *em, const uint32_t *gf,
                                   const float *yg, const float *yb,
                                   const float *pm, const float *del,
                                   const float *omg, float *u, float *v,
                                   float *acc, int use_vforce)
{
    if (use_vforce) {
        int cnt = (int)G;
        vvsincosf(v, u, del, &cnt);
        for (uint32_t i = 0u; i < G; i++) {
            u[i] *= em[i];
            v[i] *= em[i];
        }
    } else {
        for (uint32_t i = 0u; i < G; i++) {
            u[i] = em[i] * cosf(del[i]);
            v[i] = em[i] * sinf(del[i]);
        }
    }
    for (uint32_t i = 0u; i < G; i++) {
        if (gf && (gf[i] & BM_POWER_GEN_INFINITE)) {
            acc[i] = 0.0f;
            continue;
        }
        const float *gr = yg + (size_t)i * G;
        const float *br = yb + (size_t)i * G;
        float gu = 0.0f, bv = 0.0f, gv = 0.0f, bu = 0.0f;
        for (uint32_t j = 0u; j < G; j++) {
            gu += gr[j] * u[j];
            bv += br[j] * v[j];
            gv += gr[j] * v[j];
            bu += br[j] * u[j];
        }
        const float pe = u[i] * (gu - bv) + v[i] * (gv + bu);
        acc[i] = (pm[i] - pe - di[i] * omg[i]) / mi[i];
    }
}

static bm_status base_swing_run_cpu(BmPowerVsState *st, int use_vforce)
{
    const uint32_t G = st->d_swing.n_gens, B = st->d_swing.n_scenarios;
    const uint32_t T = st->d_swing.n_steps;
    const float dt = st->d_swing.dt;
    const size_t gg = (size_t)G * G;
    const uint32_t parts = B < PVS_PARTS ? B : PVS_PARTS;

    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t s0 = (uint32_t)((uint64_t)p * B / parts);
        const uint32_t s1 = (uint32_t)((uint64_t)(p + 1u) * B / parts);
        const size_t stride = 14u * G;
        float *ws = st->w0 + (size_t)p * stride;
        float *del = ws;
        float *omg = del + G;
        float *dtmp = omg + G;
        float *wtmp = dtmp + G;
        float *k1d = wtmp + G, *k1w = k1d + G;
        float *k2d = k1w + G, *k2w = k2d + G;
        float *k3d = k2w + G, *k3w = k3d + G;
        float *k4d = k3w + G, *k4w = k4d + G;
        float *u = k4w + G, *v = u + G;

        int inf_idx = -1;
        float m_tot = 0.0f;
        for (uint32_t i = 0u; i < G; i++) {
            if (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) {
                if (inf_idx < 0) inf_idx = (int)i;
            } else {
                m_tot += st->b_mi[i];
            }
        }
        if (!(m_tot > 0.0f)) m_tot = 1.0f;

        for (uint32_t s = s0; s < s1; s++) {
            const float *pm = st->b_pm + (size_t)s * G;
            memcpy(del, st->b_d0 + (size_t)s * G, G * sizeof(float));
            memcpy(omg, st->b_w0 + (size_t)s * G, G * sizeof(float));
            const float tf = st->b_tf[s], tc = st->b_tc[s];
            const uint32_t b_pre = st->b_pre[s], b_flt = st->b_flt[s], b_pst = st->b_pst[s];
            float coi0 = 0.0f;
            if (inf_idx >= 0) coi0 = del[inf_idx];
            else {
                for (uint32_t i = 0u; i < G; i++) coi0 += st->b_mi[i] * del[i];
                coi0 /= m_tot;
            }
            float max_sp = 0.0f;
            for (uint32_t i = 0u; i < G; i++) {
                if (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) continue;
                const float sp = fabsf(del[i] - coi0);
                if (sp > max_sp) max_sp = sp;
            }

            for (uint32_t step = 0u; step < T; step++) {
                const float t0 = (float)step * dt;
                const float t1 = (float)(step + 1u) * dt;
                float ts[4];
                uint32_t nt = 0u;
                ts[nt++] = t0;
                if (tf > t0 && tf < t1) ts[nt++] = tf;
                if (tc > t0 && tc < t1 && tc > ts[nt - 1u]) ts[nt++] = tc;
                ts[nt++] = t1;
                for (uint32_t seg = 0u; seg + 1u < nt; seg++) {
                    const float sa = ts[seg], sb = ts[seg + 1u];
                    const float h = sb - sa;
                    const uint32_t bk = (sb <= tf) ? b_pre : ((sa >= tc || tf == tc) ? b_pst : b_flt);
                    swing_accel_cpu(G, st->b_mi, st->b_di, st->b_em, st->b_gf,
                                    st->b_ygb + bk * gg, st->b_ybb + bk * gg,
                                    pm, del, omg, u, v, k1w, use_vforce);
                    for (uint32_t i = 0u; i < G; i++) {
                        k1d[i] = (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) ? 0.0f : omg[i];
                        dtmp[i] = del[i] + 0.5f * h * k1d[i];
                        wtmp[i] = omg[i] + 0.5f * h * k1w[i];
                    }
                    swing_accel_cpu(G, st->b_mi, st->b_di, st->b_em, st->b_gf,
                                    st->b_ygb + bk * gg, st->b_ybb + bk * gg,
                                    pm, dtmp, wtmp, u, v, k2w, use_vforce);
                    for (uint32_t i = 0u; i < G; i++) {
                        k2d[i] = (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) ? 0.0f : wtmp[i];
                        dtmp[i] = del[i] + 0.5f * h * k2d[i];
                        wtmp[i] = omg[i] + 0.5f * h * k2w[i];
                    }
                    swing_accel_cpu(G, st->b_mi, st->b_di, st->b_em, st->b_gf,
                                    st->b_ygb + bk * gg, st->b_ybb + bk * gg,
                                    pm, dtmp, wtmp, u, v, k3w, use_vforce);
                    for (uint32_t i = 0u; i < G; i++) {
                        k3d[i] = (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) ? 0.0f : wtmp[i];
                        dtmp[i] = del[i] + h * k3d[i];
                        wtmp[i] = omg[i] + h * k3w[i];
                    }
                    swing_accel_cpu(G, st->b_mi, st->b_di, st->b_em, st->b_gf,
                                    st->b_ygb + bk * gg, st->b_ybb + bk * gg,
                                    pm, dtmp, wtmp, u, v, k4w, use_vforce);
                    for (uint32_t i = 0u; i < G; i++) {
                        k4d[i] = (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) ? 0.0f : wtmp[i];
                        if (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) continue;
                        del[i] += (h / 6.0f) * (k1d[i] + 2.0f * k2d[i] + 2.0f * k3d[i] + k4d[i]);
                        omg[i] += (h / 6.0f) * (k1w[i] + 2.0f * k2w[i] + 2.0f * k3w[i] + k4w[i]);
                    }
                }
                float coi = 0.0f;
                if (inf_idx >= 0) coi = del[inf_idx];
                else {
                    for (uint32_t i = 0u; i < G; i++) coi += st->b_mi[i] * del[i];
                    coi /= m_tot;
                }
                for (uint32_t i = 0u; i < G; i++) {
                    if (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) continue;
                    const float sp = fabsf(del[i] - coi);
                    if (sp > max_sp) max_sp = sp;
                }
            }
            memcpy(st->b_do + (size_t)s * G, del, G * sizeof(float));
            memcpy(st->b_wo + (size_t)s * G, omg, G * sizeof(float));
            st->b_sp[s] = max_sp;
            st->b_cc[s] = (float)PVS_PI - max_sp;
            st->b_st[s] = (max_sp < (float)PVS_PI) ? 1u : 0u;

            // Final post-fault Hamiltonian energy
            const float *yb_p = st->b_ybb + b_pst * gg;
            float eng = 0.0f;
            for (uint32_t i = 0u; i < G; i++) {
                if (st->b_gf && (st->b_gf[i] & BM_POWER_GEN_INFINITE)) continue;
                eng += 0.5f * st->b_mi[i] * omg[i] * omg[i] - pm[i] * del[i];
                for (uint32_t j = i + 1u; j < G; j++) {
                    eng -= st->b_em[i] * st->b_em[j] * yb_p[(size_t)i * G + j] * cosf(del[i] - del[j]);
                }
            }
            st->b_en[s] = eng;
        }
    });
    return BM_OK;
}

static void build_swing_mpsgraph(BmPowerVsState *st, MPSGraph *g,
                                 NSArray<MPSGraphTensor *> * __strong *ins_out,
                                 NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    // Exact 3-bank (pre=0, fault=1, post=2) batched RK4 swing stability using
    // u = E*cos(delta), v = E*sin(delta) matmul identity inside forLoop!
    const NSInteger B = (NSInteger)st->d_swing.n_scenarios;
    const NSInteger G = (NSInteger)st->d_swing.n_gens;
    const NSInteger T = (NSInteger)st->d_swing.n_steps;
    const float dt = st->d_swing.dt;

    MPSGraphTensor *t_invm = [g placeholderWithShape:@[@1, @(G)] dataType:MPSDataTypeFloat32 name:@"invm"];
    MPSGraphTensor *t_d = [g placeholderWithShape:@[@1, @(G)] dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *t_e = [g placeholderWithShape:@[@1, @(G)] dataType:MPSDataTypeFloat32 name:@"e"];
    MPSGraphTensor *t_dyn = [g placeholderWithShape:@[@1, @(G)] dataType:MPSDataTypeFloat32 name:@"dyn"];
    MPSGraphTensor *t_mw = [g placeholderWithShape:@[@1, @(G)] dataType:MPSDataTypeFloat32 name:@"mw"];
    MPSGraphTensor *t_yg0 = [g placeholderWithShape:@[@(G), @(G)] dataType:MPSDataTypeFloat32 name:@"yg0"];
    MPSGraphTensor *t_yb0 = [g placeholderWithShape:@[@(G), @(G)] dataType:MPSDataTypeFloat32 name:@"yb0"];
    MPSGraphTensor *t_yg1 = [g placeholderWithShape:@[@(G), @(G)] dataType:MPSDataTypeFloat32 name:@"yg1"];
    MPSGraphTensor *t_yb1 = [g placeholderWithShape:@[@(G), @(G)] dataType:MPSDataTypeFloat32 name:@"yb1"];
    MPSGraphTensor *t_pm = [g placeholderWithShape:@[@(B), @(G)] dataType:MPSDataTypeFloat32 name:@"pm"];
    MPSGraphTensor *t_d0 = [g placeholderWithShape:@[@(B), @(G)] dataType:MPSDataTypeFloat32 name:@"d0"];
    MPSGraphTensor *t_w0 = [g placeholderWithShape:@[@(B), @(G)] dataType:MPSDataTypeFloat32 name:@"w0"];
    MPSGraphTensor *t_tf = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"tf"];
    MPSGraphTensor *t_tc = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"tc"];

    MPSGraphTensor *c_dt = [g constantWithScalar:(double)dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hdt = [g constantWithScalar:(double)(0.5f * dt) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt6 = [g constantWithScalar:(double)(dt / 6.0f) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_it = [g constantWithScalar:(double)T dataType:MPSDataTypeInt32];
    MPSGraphTensor *coi0 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:t_d0 secondaryTensor:t_mw name:nil] axis:1 name:nil];
    MPSGraphTensor *sp0 = [g reshapeTensor:[g reductionMaximumWithTensor:[g multiplicationWithPrimaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:t_d0 secondaryTensor:coi0 name:nil] name:nil]
                                                                                            secondaryTensor:t_dyn name:nil] axis:1 name:nil]
                                 withShape:@[@(B)] name:nil];

    MPSGraphTensor * (^eval_acc)(MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *) =
        ^MPSGraphTensor *(MPSGraphTensor *del, MPSGraphTensor *omg, MPSGraphTensor *t_now) {
            MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:t_e secondaryTensor:[g cosWithTensor:del name:nil] name:nil];
            MPSGraphTensor *v = [g multiplicationWithPrimaryTensor:t_e secondaryTensor:[g sinWithTensor:del name:nil] name:nil];
            // Bank 0 (intact / pre / post)
            MPSGraphTensor *gu0 = [g matrixMultiplicationWithPrimaryTensor:u secondaryTensor:t_yg0 name:nil];
            MPSGraphTensor *bv0 = [g matrixMultiplicationWithPrimaryTensor:v secondaryTensor:t_yb0 name:nil];
            MPSGraphTensor *gv0 = [g matrixMultiplicationWithPrimaryTensor:v secondaryTensor:t_yg0 name:nil];
            MPSGraphTensor *bu0 = [g matrixMultiplicationWithPrimaryTensor:u secondaryTensor:t_yb0 name:nil];
            MPSGraphTensor *pe0 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:u secondaryTensor:[g subtractionWithPrimaryTensor:gu0 secondaryTensor:bv0 name:nil] name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:v secondaryTensor:[g additionWithPrimaryTensor:gv0 secondaryTensor:bu0 name:nil] name:nil] name:nil];
            // Bank 1 (faulted)
            MPSGraphTensor *gu1 = [g matrixMultiplicationWithPrimaryTensor:u secondaryTensor:t_yg1 name:nil];
            MPSGraphTensor *bv1 = [g matrixMultiplicationWithPrimaryTensor:v secondaryTensor:t_yb1 name:nil];
            MPSGraphTensor *gv1 = [g matrixMultiplicationWithPrimaryTensor:v secondaryTensor:t_yg1 name:nil];
            MPSGraphTensor *bu1 = [g matrixMultiplicationWithPrimaryTensor:u secondaryTensor:t_yb1 name:nil];
            MPSGraphTensor *pe1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:u secondaryTensor:[g subtractionWithPrimaryTensor:gu1 secondaryTensor:bv1 name:nil] name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:v secondaryTensor:[g additionWithPrimaryTensor:gv1 secondaryTensor:bu1 name:nil] name:nil] name:nil];
            MPSGraphTensor *in_f = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:t_now secondaryTensor:t_tf name:nil]
                                                  secondaryTensor:[g lessThanWithPrimaryTensor:t_now secondaryTensor:t_tc name:nil] name:nil];
            MPSGraphTensor *pe = [g selectWithPredicateTensor:in_f truePredicateTensor:pe1 falsePredicateTensor:pe0 name:nil];
            MPSGraphTensor *rhs = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_pm secondaryTensor:pe name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:t_d secondaryTensor:omg name:nil] name:nil];
            return [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rhs secondaryTensor:t_invm name:nil]
                                      secondaryTensor:t_dyn name:nil];
        };

    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:c_it
        initialBodyArguments:@[t_d0, t_w0, sp0]
        body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *ia) {
            MPSGraphTensor *del = ia[0], *omg = ia[1], *msp = ia[2];
            MPSGraphTensor *t0 = [g multiplicationWithPrimaryTensor:[g castTensor:idx toType:MPSDataTypeFloat32 name:@"tfc"]
                                                    secondaryTensor:c_dt name:nil];
            MPSGraphTensor *tm = [g additionWithPrimaryTensor:t0 secondaryTensor:c_hdt name:nil];
            // Select bank once per step at midpoint tm (exact for step-aligned tf, tc)
            MPSGraphTensor *k1w = eval_acc(del, omg, tm);
            MPSGraphTensor *k1d = [g multiplicationWithPrimaryTensor:omg secondaryTensor:t_dyn name:nil];
            MPSGraphTensor *d2 = [g additionWithPrimaryTensor:del secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1d name:nil] name:nil];
            MPSGraphTensor *w2 = [g additionWithPrimaryTensor:omg secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1w name:nil] name:nil];

            MPSGraphTensor *k2w = eval_acc(d2, w2, tm);
            MPSGraphTensor *k2d = [g multiplicationWithPrimaryTensor:w2 secondaryTensor:t_dyn name:nil];
            MPSGraphTensor *d3 = [g additionWithPrimaryTensor:del secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2d name:nil] name:nil];
            MPSGraphTensor *w3 = [g additionWithPrimaryTensor:omg secondaryTensor:[g multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2w name:nil] name:nil];

            MPSGraphTensor *k3w = eval_acc(d3, w3, tm);
            MPSGraphTensor *k3d = [g multiplicationWithPrimaryTensor:w3 secondaryTensor:t_dyn name:nil];
            MPSGraphTensor *d4 = [g additionWithPrimaryTensor:del secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3d name:nil] name:nil];
            MPSGraphTensor *w4 = [g additionWithPrimaryTensor:omg secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3w name:nil] name:nil];

            MPSGraphTensor *k4w = eval_acc(d4, w4, tm);
            MPSGraphTensor *k4d = [g multiplicationWithPrimaryTensor:w4 secondaryTensor:t_dyn name:nil];

            MPSGraphTensor *dd = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1d secondaryTensor:k4d name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:[g additionWithPrimaryTensor:k2d secondaryTensor:k3d name:nil] name:nil] name:nil];
            MPSGraphTensor *dw = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:k1w secondaryTensor:k4w name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:[g additionWithPrimaryTensor:k2w secondaryTensor:k3w name:nil] name:nil] name:nil];
            MPSGraphTensor *dn = [g additionWithPrimaryTensor:del secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:dd name:nil] name:nil];
            MPSGraphTensor *wn = [g additionWithPrimaryTensor:omg secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:dw name:nil] name:nil];

            MPSGraphTensor *coi = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dn secondaryTensor:t_mw name:nil] axis:1 name:nil];
            MPSGraphTensor *sp = [g multiplicationWithPrimaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:dn secondaryTensor:coi name:nil] name:nil]
                                                    secondaryTensor:t_dyn name:nil];
            MPSGraphTensor *sp_cur = [g reshapeTensor:[g reductionMaximumWithTensor:sp axis:1 name:nil] withShape:@[@(B)] name:nil];
            MPSGraphTensor *msp_n = [g maximumWithPrimaryTensor:msp secondaryTensor:sp_cur name:nil];
            return @[dn, wn, msp_n];
        } name:nil];

    *ins_out = @[t_invm, t_d, t_e, t_dyn, t_mw, t_yg0, t_yb0, t_yg1, t_yb1,
                 t_pm, t_d0, t_w0, t_tf, t_tc];
    *outs_out = @[res[0], res[1], res[2]];
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: All-Bus Symmetrical-Component 3-Phase & SLG Short-Circuit
// ---------------------------------------------------------------------------

static bm_status base_sc_run_gcd(BmPowerVsState *st)
{
    const uint32_t n = st->d_sc.n_buses;
    const float sag = st->d_sc.v_sag_thresh;
    const float s3h = 0.8660254037844386f;
    const uint32_t parts = n < PVS_PARTS ? n : PVS_PARTS;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t k0 = (uint32_t)((uint64_t)p * n / parts);
        const uint32_t k1 = (uint32_t)((uint64_t)(p + 1u) * n / parts);
        for (uint32_t k = k0; k < k1; k++) {
            const float zfr = st->b_zfr ? st->b_zfr[k] : 0.0f;
            const float zfi = st->b_zfi ? st->b_zfi[k] : 0.0f;
            const float vkr = st->b_vpr[k], vki = st->b_vpi[k];

            const float z1kr = st->b_z1r[(size_t)k * n + k] + zfr;
            const float z1ki = st->b_z1i[(size_t)k * n + k] + zfi;
            const float sc1 = fmaxf(fabsf(z1kr), fabsf(z1ki));
            const float r1s = z1kr / sc1, i1s = z1ki / sc1;
            const float d1 = (r1s * r1s + i1s * i1s) * sc1;
            const float i3r = (vkr * r1s + vki * i1s) / d1;
            const float i3i = (vki * r1s - vkr * i1s) / d1;
            st->b_i3r[k] = i3r;
            st->b_i3i[k] = i3i;
            st->b_i3m[k] = hypotf(i3r, i3i);

            const float zsr = st->b_z0r[(size_t)k * n + k] +
                              st->b_z1r[(size_t)k * n + k] +
                              st->b_z2r[(size_t)k * n + k] + 3.0f * zfr;
            const float zsi = st->b_z0i[(size_t)k * n + k] +
                              st->b_z1i[(size_t)k * n + k] +
                              st->b_z2i[(size_t)k * n + k] + 3.0f * zfi;
            const float scs = fmaxf(fabsf(zsr), fabsf(zsi));
            const float rss = zsr / scs, iss = zsi / scs;
            const float ds = (rss * rss + iss * iss) * scs;
            const float ia1r = (vkr * rss + vki * iss) / ds;
            const float ia1i = (vki * rss - vkr * iss) / ds;
            st->b_isr[k] = 3.0f * ia1r;
            st->b_isi[k] = 3.0f * ia1i;
            st->b_ism[k] = hypotf(3.0f * ia1r, 3.0f * ia1i);

            const float *z0r = st->b_z0r + (size_t)k * n;
            const float *z0i = st->b_z0i + (size_t)k * n;
            const float *z1r = st->b_z1r + (size_t)k * n;
            const float *z1i = st->b_z1i + (size_t)k * n;
            const float *z2r = st->b_z2r + (size_t)k * n;
            const float *z2i = st->b_z2i + (size_t)k * n;
            float vm3 = FLT_MAX, vms = 0.0f;
            uint32_t s3 = 0u, ss = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                const float vr3 = st->b_vpr[i] - (z1r[i] * i3r - z1i[i] * i3i);
                const float vi3 = st->b_vpi[i] - (z1r[i] * i3i + z1i[i] * i3r);
                const float m3 = hypotf(vr3, vi3);
                if (i != k && m3 < vm3) vm3 = m3;
                if (m3 < sag) s3++;

                const float v0r = -(z0r[i] * ia1r - z0i[i] * ia1i);
                const float v0i = -(z0r[i] * ia1i + z0i[i] * ia1r);
                const float v1r = st->b_vpr[i] - (z1r[i] * ia1r - z1i[i] * ia1i);
                const float v1i = st->b_vpi[i] - (z1r[i] * ia1i + z1i[i] * ia1r);
                const float v2r = -(z2r[i] * ia1r - z2i[i] * ia1i);
                const float v2i = -(z2r[i] * ia1i + z2i[i] * ia1r);
                const float var = v0r + v1r + v2r, vai = v0i + v1i + v2i;
                const float vbr = v0r - 0.5f * (v1r + v2r) + s3h * (v1i - v2i);
                const float vbi = v0i - 0.5f * (v1i + v2i) - s3h * (v1r - v2r);
                const float vcr = v0r - 0.5f * (v1r + v2r) - s3h * (v1i - v2i);
                const float vci = v0i - 0.5f * (v1i + v2i) + s3h * (v1r - v2r);
                const float ma = hypotf(var, vai);
                const float mb = hypotf(vbr, vbi);
                const float mc = hypotf(vcr, vci);
                vms = fmaxf(vms, fmaxf(ma, fmaxf(mb, mc)));
                if (fminf(ma, fminf(mb, mc)) < sag) ss++;
            }
            st->b_vm3[k] = (n > 1u) ? vm3 : 0.0f;
            st->b_s3[k] = s3;
            st->b_vms[k] = vms;
            st->b_ss[k] = ss;
        }
    });
    return BM_OK;
}

static bm_status base_sc_run_cgemm(BmPowerVsState *st)
{
    // Uses Accelerate cblas_cgemm for the 3x3 Fortescue symmetrical-component
    // transform [Va, Vb, Vc]^T = A_fort * [V0, V1, V2]^T per fault bus block!
    const uint32_t n = st->d_sc.n_buses;
    const float sag = st->d_sc.v_sag_thresh;
    const float s3h = 0.8660254037844386f;
    // Interleaved complex 3x3 Fortescue matrix (row-major):
    // row 0: (1, 0), (1, 0), (1, 0)
    // row 1: (1, 0), (-0.5, -s3h), (-0.5, +s3h)
    // row 2: (1, 0), (-0.5, +s3h), (-0.5, -s3h)
    static const float a_fort_f[18] = {
        1.0f, 0.0f,  1.0f, 0.0f,   1.0f, 0.0f,
        1.0f, 0.0f, -0.5f, -0.8660254037844386f, -0.5f,  0.8660254037844386f,
        1.0f, 0.0f, -0.5f,  0.8660254037844386f, -0.5f, -0.8660254037844386f,
    };
    static const float c_one_f[2] = {1.0f, 0.0f};
    static const float c_zero_f[2] = {0.0f, 0.0f};
    const __LAPACK_float_complex *a_fort = (const __LAPACK_float_complex *)(const void *)a_fort_f;
    const __LAPACK_float_complex *c_one = (const __LAPACK_float_complex *)(const void *)c_one_f;
    const __LAPACK_float_complex *c_zero = (const __LAPACK_float_complex *)(const void *)c_zero_f;
    const uint32_t parts = n < PVS_PARTS ? n : PVS_PARTS;
    (void)s3h;
    dispatch_apply(parts, st->q_gcd, ^(size_t p) {
        const uint32_t k0 = (uint32_t)((uint64_t)p * n / parts);
        const uint32_t k1 = (uint32_t)((uint64_t)(p + 1u) * n / parts);
        float *vseq = st->w0 + (size_t)p * 6u * n; // [3, n] complex interleaved
        float *vph  = st->w1 + (size_t)p * 6u * n; // [3, n] complex interleaved
        for (uint32_t k = k0; k < k1; k++) {
            const float zfr = st->b_zfr ? st->b_zfr[k] : 0.0f;
            const float zfi = st->b_zfi ? st->b_zfi[k] : 0.0f;
            const float vkr = st->b_vpr[k], vki = st->b_vpi[k];

            const float z1kr = st->b_z1r[(size_t)k * n + k] + zfr;
            const float z1ki = st->b_z1i[(size_t)k * n + k] + zfi;
            const float sc1 = fmaxf(fabsf(z1kr), fabsf(z1ki));
            const float r1s = z1kr / sc1, i1s = z1ki / sc1;
            const float d1 = (r1s * r1s + i1s * i1s) * sc1;
            const float i3r = (vkr * r1s + vki * i1s) / d1;
            const float i3i = (vki * r1s - vkr * i1s) / d1;
            st->b_i3r[k] = i3r; st->b_i3i[k] = i3i; st->b_i3m[k] = hypotf(i3r, i3i);

            const float zsr = st->b_z0r[(size_t)k * n + k] + st->b_z1r[(size_t)k * n + k] +
                              st->b_z2r[(size_t)k * n + k] + 3.0f * zfr;
            const float zsi = st->b_z0i[(size_t)k * n + k] + st->b_z1i[(size_t)k * n + k] +
                              st->b_z2i[(size_t)k * n + k] + 3.0f * zfi;
            const float scs = fmaxf(fabsf(zsr), fabsf(zsi));
            const float rss = zsr / scs, iss = zsi / scs;
            const float ds = (rss * rss + iss * iss) * scs;
            const float ia1r = (vkr * rss + vki * iss) / ds;
            const float ia1i = (vki * rss - vkr * iss) / ds;
            st->b_isr[k] = 3.0f * ia1r; st->b_isi[k] = 3.0f * ia1i;
            st->b_ism[k] = hypotf(3.0f * ia1r, 3.0f * ia1i);

            const float *z0r = st->b_z0r + (size_t)k * n;
            const float *z0i = st->b_z0i + (size_t)k * n;
            const float *z1r = st->b_z1r + (size_t)k * n;
            const float *z1i = st->b_z1i + (size_t)k * n;
            const float *z2r = st->b_z2r + (size_t)k * n;
            const float *z2i = st->b_z2i + (size_t)k * n;
            float vm3 = FLT_MAX;
            uint32_t s3 = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                const float vr3 = st->b_vpr[i] - (z1r[i] * i3r - z1i[i] * i3i);
                const float vi3 = st->b_vpi[i] - (z1r[i] * i3i + z1i[i] * i3r);
                const float m3 = hypotf(vr3, vi3);
                if (i != k && m3 < vm3) vm3 = m3;
                if (m3 < sag) s3++;

                vseq[2u * i]             = -(z0r[i] * ia1r - z0i[i] * ia1i);
                vseq[2u * i + 1u]        = -(z0r[i] * ia1i + z0i[i] * ia1r);
                vseq[2u * (n + i)]       = st->b_vpr[i] - (z1r[i] * ia1r - z1i[i] * ia1i);
                vseq[2u * (n + i) + 1u]  = st->b_vpi[i] - (z1r[i] * ia1i + z1i[i] * ia1r);
                vseq[2u * (2u * n + i)]      = -(z2r[i] * ia1r - z2i[i] * ia1i);
                vseq[2u * (2u * n + i) + 1u] = -(z2r[i] * ia1i + z2i[i] * ia1r);
            }
            cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        3, (int)n, 3, c_one, a_fort, 3,
                        (const __LAPACK_float_complex *)(const void *)vseq, (int)n,
                        c_zero, (__LAPACK_float_complex *)(void *)vph, (int)n);
            float vms = 0.0f;
            uint32_t ss = 0u;
            for (uint32_t i = 0u; i < n; i++) {
                const float ma = hypotf(vph[2u * i], vph[2u * i + 1u]);
                const float mb = hypotf(vph[2u * (n + i)], vph[2u * (n + i) + 1u]);
                const float mc = hypotf(vph[2u * (2u * n + i)], vph[2u * (2u * n + i) + 1u]);
                vms = fmaxf(vms, fmaxf(ma, fmaxf(mb, mc)));
                if (fminf(ma, fminf(mb, mc)) < sag) ss++;
            }
            st->b_vm3[k] = (n > 1u) ? vm3 : 0.0f;
            st->b_s3[k] = s3;
            st->b_vms[k] = vms;
            st->b_ss[k] = ss;
        }
    });
    return BM_OK;
}

static void build_sc_mpsgraph(BmPowerVsState *st, MPSGraph *g,
                              NSArray<MPSGraphTensor *> * __strong *ins_out,
                              NSArray<MPSGraphTensor *> * __strong *outs_out)
{
    const NSInteger N = (NSInteger)st->d_sc.n_buses;
    MPSGraphTensor *t_z0r = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z0r"];
    MPSGraphTensor *t_z0i = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z0i"];
    MPSGraphTensor *t_z1r = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z1r"];
    MPSGraphTensor *t_z1i = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z1i"];
    MPSGraphTensor *t_z2r = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z2r"];
    MPSGraphTensor *t_z2i = [g placeholderWithShape:@[@(N), @(N)] dataType:MPSDataTypeFloat32 name:@"z2i"];
    MPSGraphTensor *t_vpr = [g placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32 name:@"vpr"];
    MPSGraphTensor *t_vpi = [g placeholderWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32 name:@"vpi"];
    MPSGraphTensor *t_zfr = [g placeholderWithShape:@[@(N), @1] dataType:MPSDataTypeFloat32 name:@"zfr"];
    MPSGraphTensor *t_zfi = [g placeholderWithShape:@[@(N), @1] dataType:MPSDataTypeFloat32 name:@"zfi"];

    // Extract diagonals Z_{k,k} via gatherAlongAxis
    MPSGraphTensor *idx = [g coordinateAlongAxis:0 withShape:@[@(N)] name:nil];
    MPSGraphTensor *icol = [g reshapeTensor:idx withShape:@[@(N), @1] name:nil];
    MPSGraphTensor *d0r = [g gatherAlongAxis:1 withUpdatesTensor:t_z0r indicesTensor:icol name:nil];
    MPSGraphTensor *d0i = [g gatherAlongAxis:1 withUpdatesTensor:t_z0i indicesTensor:icol name:nil];
    MPSGraphTensor *d1r = [g gatherAlongAxis:1 withUpdatesTensor:t_z1r indicesTensor:icol name:nil];
    MPSGraphTensor *d1i = [g gatherAlongAxis:1 withUpdatesTensor:t_z1i indicesTensor:icol name:nil];
    MPSGraphTensor *d2r = [g gatherAlongAxis:1 withUpdatesTensor:t_z2r indicesTensor:icol name:nil];
    MPSGraphTensor *d2i = [g gatherAlongAxis:1 withUpdatesTensor:t_z2i indicesTensor:icol name:nil];
    MPSGraphTensor *vkr = [g reshapeTensor:t_vpr withShape:@[@(N), @1] name:nil];
    MPSGraphTensor *vki = [g reshapeTensor:t_vpi withShape:@[@(N), @1] name:nil];

    MPSGraphTensor *c3 = [g constantWithScalar:3.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *chalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cs3h = [g constantWithScalar:0.8660254037844386 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *csag = [g constantWithScalar:(double)st->d_sc.v_sag_thresh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cbig = [g constantWithScalar:1e30 dataType:MPSDataTypeFloat32];

    // 3-phase fault current I_f3 = V_k / (Z1_{k,k} + Z_f)
    MPSGraphTensor *z1kr = [g additionWithPrimaryTensor:d1r secondaryTensor:t_zfr name:nil];
    MPSGraphTensor *z1ki = [g additionWithPrimaryTensor:d1i secondaryTensor:t_zfi name:nil];
    MPSGraphTensor *den1 = [g additionWithPrimaryTensor:[g squareWithTensor:z1kr name:nil]
                                        secondaryTensor:[g squareWithTensor:z1ki name:nil] name:nil];
    MPSGraphTensor *i3r = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vkr secondaryTensor:z1kr name:nil]
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:vki secondaryTensor:z1ki name:nil] name:nil]
                                       secondaryTensor:den1 name:nil];
    MPSGraphTensor *i3i = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vki secondaryTensor:z1kr name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:vkr secondaryTensor:z1ki name:nil] name:nil]
                                       secondaryTensor:den1 name:nil];
    MPSGraphTensor *i3m = [g reshapeTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:i3r name:nil]
                                                                                secondaryTensor:[g squareWithTensor:i3i name:nil] name:nil] name:nil]
                                 withShape:@[@(N)] name:nil];

    // SLG fault current I_a1 = V_k / (Z0 + Z1 + Z2 + 3*Z_f), I_slg = 3*I_a1
    MPSGraphTensor *zsr = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:d0r secondaryTensor:[g additionWithPrimaryTensor:d1r secondaryTensor:d2r name:nil] name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c3 secondaryTensor:t_zfr name:nil] name:nil];
    MPSGraphTensor *zsi = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:d0i secondaryTensor:[g additionWithPrimaryTensor:d1i secondaryTensor:d2i name:nil] name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c3 secondaryTensor:t_zfi name:nil] name:nil];
    MPSGraphTensor *dens = [g additionWithPrimaryTensor:[g squareWithTensor:zsr name:nil]
                                        secondaryTensor:[g squareWithTensor:zsi name:nil] name:nil];
    MPSGraphTensor *ia1r = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vkr secondaryTensor:zsr name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:vki secondaryTensor:zsi name:nil] name:nil]
                                        secondaryTensor:dens name:nil];
    MPSGraphTensor *ia1i = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vki secondaryTensor:zsr name:nil]
                                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:vkr secondaryTensor:zsi name:nil] name:nil]
                                        secondaryTensor:dens name:nil];
    MPSGraphTensor *ism = [g reshapeTensor:[g multiplicationWithPrimaryTensor:c3
                                                            secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:ia1r name:nil]
                                                                                                                 secondaryTensor:[g squareWithTensor:ia1i name:nil] name:nil] name:nil] name:nil]
                                 withShape:@[@(N)] name:nil];

    // 3-phase post-fault voltages [N, N]
    MPSGraphTensor *vr3 = [g subtractionWithPrimaryTensor:t_vpr
                                          secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z1r secondaryTensor:i3r name:nil]
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_z1i secondaryTensor:i3i name:nil] name:nil] name:nil];
    MPSGraphTensor *vi3 = [g subtractionWithPrimaryTensor:t_vpi
                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z1r secondaryTensor:i3i name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:t_z1i secondaryTensor:i3r name:nil] name:nil] name:nil];
    MPSGraphTensor *m3 = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:vr3 name:nil]
                                                              secondaryTensor:[g squareWithTensor:vi3 name:nil] name:nil] name:nil];
    MPSGraphTensor *jrow = [g reshapeTensor:idx withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *is_diag = [g equalWithPrimaryTensor:icol secondaryTensor:jrow name:nil];
    MPSGraphTensor *m3_off = [g selectWithPredicateTensor:is_diag truePredicateTensor:cbig falsePredicateTensor:m3 name:nil];
    MPSGraphTensor *vm3 = [g reshapeTensor:[g reductionMinimumWithTensor:m3_off axis:1 name:nil] withShape:@[@(N)] name:nil];
    MPSGraphTensor *s3 = [g reshapeTensor:[g reductionSumWithTensor:[g castTensor:[g lessThanWithPrimaryTensor:m3 secondaryTensor:csag name:nil]
                                                                           toType:MPSDataTypeFloat32 name:@"s3f"] axis:1 name:nil]
                                withShape:@[@(N)] name:nil];

    // SLG sequence -> Fortescue phase voltages [N, N]
    MPSGraphTensor *v0r = [g negativeWithTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z0r secondaryTensor:ia1r name:nil]
                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:t_z0i secondaryTensor:ia1i name:nil] name:nil] name:nil];
    MPSGraphTensor *v0i = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z0r secondaryTensor:ia1i name:nil]
                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:t_z0i secondaryTensor:ia1r name:nil] name:nil] name:nil];
    MPSGraphTensor *v1r = [g subtractionWithPrimaryTensor:t_vpr
                                          secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z1r secondaryTensor:ia1r name:nil]
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:t_z1i secondaryTensor:ia1i name:nil] name:nil] name:nil];
    MPSGraphTensor *v1i = [g subtractionWithPrimaryTensor:t_vpi
                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z1r secondaryTensor:ia1i name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:t_z1i secondaryTensor:ia1r name:nil] name:nil] name:nil];
    MPSGraphTensor *v2r = [g negativeWithTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z2r secondaryTensor:ia1r name:nil]
                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:t_z2i secondaryTensor:ia1i name:nil] name:nil] name:nil];
    MPSGraphTensor *v2i = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_z2r secondaryTensor:ia1i name:nil]
                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:t_z2i secondaryTensor:ia1r name:nil] name:nil] name:nil];

    MPSGraphTensor *v12r = [g additionWithPrimaryTensor:v1r secondaryTensor:v2r name:nil];
    MPSGraphTensor *v12i = [g additionWithPrimaryTensor:v1i secondaryTensor:v2i name:nil];
    MPSGraphTensor *d12r = [g subtractionWithPrimaryTensor:v1r secondaryTensor:v2r name:nil];
    MPSGraphTensor *d12i = [g subtractionWithPrimaryTensor:v1i secondaryTensor:v2i name:nil];
    MPSGraphTensor *base_r = [g subtractionWithPrimaryTensor:v0r secondaryTensor:[g multiplicationWithPrimaryTensor:chalf secondaryTensor:v12r name:nil] name:nil];
    MPSGraphTensor *base_i = [g subtractionWithPrimaryTensor:v0i secondaryTensor:[g multiplicationWithPrimaryTensor:chalf secondaryTensor:v12i name:nil] name:nil];
    MPSGraphTensor *rot_r = [g multiplicationWithPrimaryTensor:cs3h secondaryTensor:d12i name:nil];
    MPSGraphTensor *rot_i = [g multiplicationWithPrimaryTensor:cs3h secondaryTensor:d12r name:nil];

    MPSGraphTensor *var = [g additionWithPrimaryTensor:v0r secondaryTensor:v12r name:nil];
    MPSGraphTensor *vai = [g additionWithPrimaryTensor:v0i secondaryTensor:v12i name:nil];
    MPSGraphTensor *vbr = [g additionWithPrimaryTensor:base_r secondaryTensor:rot_r name:nil];
    MPSGraphTensor *vbi = [g subtractionWithPrimaryTensor:base_i secondaryTensor:rot_i name:nil];
    MPSGraphTensor *vcr = [g subtractionWithPrimaryTensor:base_r secondaryTensor:rot_r name:nil];
    MPSGraphTensor *vci = [g additionWithPrimaryTensor:base_i secondaryTensor:rot_i name:nil];

    MPSGraphTensor *ma = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:var name:nil] secondaryTensor:[g squareWithTensor:vai name:nil] name:nil] name:nil];
    MPSGraphTensor *mb = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:vbr name:nil] secondaryTensor:[g squareWithTensor:vbi name:nil] name:nil] name:nil];
    MPSGraphTensor *mc = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:vcr name:nil] secondaryTensor:[g squareWithTensor:vci name:nil] name:nil] name:nil];
    MPSGraphTensor *mx_ph = [g maximumWithPrimaryTensor:ma secondaryTensor:[g maximumWithPrimaryTensor:mb secondaryTensor:mc name:nil] name:nil];
    MPSGraphTensor *mn_ph = [g minimumWithPrimaryTensor:ma secondaryTensor:[g minimumWithPrimaryTensor:mb secondaryTensor:mc name:nil] name:nil];
    MPSGraphTensor *vms = [g reshapeTensor:[g reductionMaximumWithTensor:mx_ph axis:1 name:nil] withShape:@[@(N)] name:nil];
    MPSGraphTensor *ss = [g reshapeTensor:[g reductionSumWithTensor:[g castTensor:[g lessThanWithPrimaryTensor:mn_ph secondaryTensor:csag name:nil]
                                                                           toType:MPSDataTypeFloat32 name:@"ssf"] axis:1 name:nil]
                                withShape:@[@(N)] name:nil];

    *ins_out = @[t_z0r, t_z0i, t_z1r, t_z1i, t_z2r, t_z2i, t_vpr, t_vpi, t_zfr, t_zfi];
    *outs_out = @[i3m, ism, vm3, vms, s3, ss];
}

// ---------------------------------------------------------------------------
// Runners, Verification, Corruption, Sampling & Prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmPowerVsState *st)
{
    switch (st->kind) {
    case PVS_YBUS:
        return bm_gpu_power_ybus_mismatch_f32(
            st->ours_ctx, &st->d_ybus, (__bridge void *)st->m_br,
            (__bridge void *)st->m_gs, (__bridge void *)st->m_bs,
            (__bridge void *)st->m_btype, (__bridge void *)st->m_rp,
            (__bridge void *)st->m_ci, (__bridge void *)st->m_vm,
            (__bridge void *)st->m_va, (__bridge void *)st->m_ps,
            (__bridge void *)st->m_qs, (__bridge void *)st->m_yg_o,
            (__bridge void *)st->m_yb_o, (__bridge void *)st->m_pc_o,
            (__bridge void *)st->m_qc_o, (__bridge void *)st->m_dp_o,
            (__bridge void *)st->m_dq_o, (__bridge void *)st->m_mm_o,
            NULL, NULL);
    case PVS_ACPF:
        return bm_gpu_power_acpf_f32(
            st->ours_ctx, &st->d_acpf, (__bridge void *)st->m_br,
            (__bridge void *)st->m_gs, (__bridge void *)st->m_bs,
            (__bridge void *)st->m_btype, (__bridge void *)st->m_rp,
            (__bridge void *)st->m_ci, (__bridge void *)st->m_vm,
            (__bridge void *)st->m_va, (__bridge void *)st->m_ps,
            (__bridge void *)st->m_qs, NULL, NULL,
            (__bridge void *)st->m_vm_o, (__bridge void *)st->m_va_o,
            (__bridge void *)st->m_pc_o, (__bridge void *)st->m_qc_o,
            (__bridge void *)st->m_mm_o, (__bridge void *)st->m_it_o,
            (__bridge void *)st->m_cv_o, NULL, NULL, NULL);
    case PVS_CONT:
        return bm_gpu_power_contingency_n1_f32(
            st->ours_ctx, &st->d_cont, (__bridge void *)st->m_bf,
            (__bridge void *)st->m_bt, (__bridge void *)st->m_bb,
            (__bridge void *)st->m_fm, (__bridge void *)st->m_xb,
            (__bridge void *)st->m_oi, (__bridge void *)st->m_f0,
            (__bridge void *)st->m_ml_o, (__bridge void *)st->m_wb_o,
            (__bridge void *)st->m_ov_o, (__bridge void *)st->m_sv_o,
            (__bridge void *)st->m_is_o, NULL, NULL, NULL, NULL);
    case PVS_DCOPF:
        return bm_gpu_power_dcopf_f32(
            st->ours_ctx, &st->d_dcopf, (__bridge void *)st->m_bf,
            (__bridge void *)st->m_bt, (__bridge void *)st->m_bb,
            (__bridge void *)st->m_fm, (__bridge void *)st->m_xb,
            (__bridge void *)st->m_gb, (__bridge void *)st->m_c2,
            (__bridge void *)st->m_c1, (__bridge void *)st->m_pmn,
            (__bridge void *)st->m_pmx, (__bridge void *)st->m_pld,
            (__bridge void *)st->m_pg_o, (__bridge void *)st->m_th_o,
            (__bridge void *)st->m_fl_o, (__bridge void *)st->m_lm_o,
            (__bridge void *)st->m_cg_o, (__bridge void *)st->m_ob_o,
            (__bridge void *)st->m_pr_o, (__bridge void *)st->m_dr_o,
            (__bridge void *)st->m_cv_o, NULL, NULL);
    case PVS_SWING:
        return bm_gpu_power_transient_swing_f32(
            st->ours_ctx, &st->d_swing, (__bridge void *)st->m_mi,
            (__bridge void *)st->m_di, (__bridge void *)st->m_em,
            (__bridge void *)st->m_gf, (__bridge void *)st->m_ygb,
            (__bridge void *)st->m_ybb, (__bridge void *)st->m_pm,
            (__bridge void *)st->m_d0, (__bridge void *)st->m_w0,
            (__bridge void *)st->m_tf, (__bridge void *)st->m_tc,
            (__bridge void *)st->m_pre, (__bridge void *)st->m_flt,
            (__bridge void *)st->m_pst, (__bridge void *)st->m_do_o,
            (__bridge void *)st->m_wo_o, NULL, (__bridge void *)st->m_sp_o,
            (__bridge void *)st->m_cc_o, (__bridge void *)st->m_en_o,
            (__bridge void *)st->m_st_o, NULL, NULL);
    case PVS_SC:
        return bm_gpu_power_short_circuit_f32(
            st->ours_ctx, &st->d_sc, (__bridge void *)st->m_z0r,
            (__bridge void *)st->m_z0i, (__bridge void *)st->m_z1r,
            (__bridge void *)st->m_z1i, (__bridge void *)st->m_z2r,
            (__bridge void *)st->m_z2i, (__bridge void *)st->m_vpr,
            (__bridge void *)st->m_vpi, (__bridge void *)st->m_zfr,
            (__bridge void *)st->m_zfi, (__bridge void *)st->m_i3r_o,
            (__bridge void *)st->m_i3i_o, (__bridge void *)st->m_i3m_o,
            (__bridge void *)st->m_isr_o, (__bridge void *)st->m_isi_o,
            (__bridge void *)st->m_ism_o, (__bridge void *)st->m_vm3_o,
            (__bridge void *)st->m_s3_o, (__bridge void *)st->m_vms_o,
            (__bridge void *)st->m_ss_o, NULL, NULL, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmPowerVsState *st, pvs_cand c)
{
    if (pvs_is_mpsg(c)) return pvs_run_mpsg(st, c);
    switch (st->kind) {
    case PVS_YBUS:
        return base_ybus_run_cpu(st, c == PC_VFORCE_GCD10);
    case PVS_ACPF:
        return base_acpf_run(st, c);
    case PVS_CONT:
        return (c == PC_SGEMM) ? base_cont_run_sgemm(st) : base_cont_run_gcd(st);
    case PVS_DCOPF:
        return base_dcopf_run(st, c);
    case PVS_SWING:
        return base_swing_run_cpu(st, c == PC_VFORCE_GCD10);
    case PVS_SC:
        return (c == PC_CGEMM) ? base_sc_run_cgemm(st) : base_sc_run_gcd(st);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmPowerVsState *st, int side, pvs_cand c)
{
    if (side == VS_OURS) {
        switch (st->kind) {
        case PVS_YBUS:  ((float *)st->m_pc_o.contents)[0] = NAN; break;
        case PVS_ACPF:  ((float *)st->m_vm_o.contents)[0] = NAN; break;
        case PVS_CONT:  ((float *)st->m_ml_o.contents)[0] = NAN; break;
        case PVS_DCOPF: ((float *)st->m_pg_o.contents)[0] = NAN; break;
        case PVS_SWING: ((float *)st->m_do_o.contents)[0] = NAN; break;
        case PVS_SC:    ((float *)st->m_i3m_o.contents)[0] = NAN; break;
        }
    } else if (pvs_is_mpsg(c)) {
        if (st->mg_o0) ((float *)st->mg_o0.contents)[0] = NAN;
    } else {
        switch (st->kind) {
        case PVS_YBUS:  st->b_pc[0] = NAN; break;
        case PVS_ACPF:  st->b_vm_o[0] = NAN; break;
        case PVS_CONT:  st->b_ml[0] = NAN; break;
        case PVS_DCOPF: st->b_pg[0] = NAN; break;
        case PVS_SWING: st->b_do[0] = NAN; break;
        case PVS_SC:    st->b_i3m[0] = NAN; break;
        }
    }
}

static int verify_side(BmPowerVsState *st, int side, pvs_cand c,
                       const float *ref0, const float *ref1, const float *ref2,
                       const uint32_t *uref0, char *msg, size_t msz)
{
    const int is_mg = (side == VS_BASE && pvs_is_mpsg(c));
    switch (st->kind) {
    case PVS_YBUS: {
        const size_t bn = (size_t)st->d_ybus.n_scenarios * st->d_ybus.n_buses;
        const size_t B = st->d_ybus.n_scenarios;
        const float *pc = (side == VS_OURS) ? (const float *)st->m_pc_o.contents
                                            : (is_mg ? (const float *)st->mg_o0.contents : st->b_pc);
        const float *qc = (side == VS_OURS) ? (const float *)st->m_qc_o.contents
                                            : (is_mg ? (const float *)st->mg_o1.contents : st->b_qc);
        const float *mm = (side == VS_OURS) ? (const float *)st->m_mm_o.contents
                                            : (is_mg ? (const float *)st->mg_o4.contents : st->b_mm);
        const double ep = pvs_rel_l2(pc, ref0, bn);
        const double eq = pvs_rel_l2(qc, ref1, bn);
        const double em = pvs_rel_l2(mm, ref2, B);
        const int ok = isfinite(ep) && isfinite(eq) && isfinite(em) &&
                       ep < 2e-4 && eq < 2e-4 && em < 2e-4;
        snprintf(msg, msz, "%s p=%.2e q=%.2e m=%.2e", ok ? "pass" : "FAIL", ep, eq, em);
        return ok;
    }
    case PVS_ACPF: {
        const size_t bn = (size_t)st->d_acpf.n_scenarios * st->d_acpf.n_buses;
        const size_t B = st->d_acpf.n_scenarios;
        const float *vm = (side == VS_OURS) ? (const float *)st->m_vm_o.contents : st->b_vm_o;
        const float *va = (side == VS_OURS) ? (const float *)st->m_va_o.contents : st->b_va_o;
        const uint32_t *cv = (side == VS_OURS) ? (const uint32_t *)st->m_cv_o.contents : st->b_cv_o;
        const double ev = pvs_max_abs(vm, ref0, bn);
        const double ea = pvs_max_abs(va, ref1, bn);
        uint32_t nconv = 0u;
        for (size_t s = 0u; s < B; s++) nconv += (cv[s] == 1u);
        const int ok = isfinite(ev) && isfinite(ea) && ev < 5e-4 && ea < 5e-4 && nconv == B;
        snprintf(msg, msz, "%s vm=%.2e va=%.2e conv=%u/%zu", ok ? "pass" : "FAIL",
                 ev, ea, nconv, B);
        return ok;
    }
    case PVS_CONT: {
        const size_t K = st->d_cont.n_outages;
        const float *ml = (side == VS_OURS) ? (const float *)st->m_ml_o.contents
                                            : (is_mg ? (const float *)st->mg_o0.contents : st->b_ml);
        const float *sv = (side == VS_OURS) ? (const float *)st->m_sv_o.contents
                                            : (is_mg ? (const float *)st->mg_o1.contents : st->b_sv);
        const double eml = pvs_rel_l2(ml, ref0, K);
        const double esv = pvs_rel_l2(sv, ref1, K);
        uint32_t ov_diff = 0u;
        if (is_mg) {
            const float *ovf = (const float *)st->mg_o2.contents;
            for (size_t k = 0u; k < K; k++) {
                if (!isfinite(ovf[k]) || (uint32_t)lroundf(ovf[k]) != uref0[k]) ov_diff++;
            }
        } else {
            const uint32_t *ov = (side == VS_OURS) ? (const uint32_t *)st->m_ov_o.contents : st->b_ov;
            for (size_t k = 0u; k < K; k++) if (ov[k] != uref0[k]) ov_diff++;
        }
        const int ok = isfinite(eml) && isfinite(esv) && eml < 2e-4 && esv < 5e-4 && ov_diff == 0u;
        snprintf(msg, msz, "%s ml=%.2e sv=%.2e ovd=%u", ok ? "pass" : "FAIL", eml, esv, ov_diff);
        return ok;
    }
    case PVS_DCOPF: {
        const size_t bg = (size_t)st->d_dcopf.n_scenarios * st->d_dcopf.n_gens;
        const size_t bn = (size_t)st->d_dcopf.n_scenarios * st->d_dcopf.n_buses;
        const size_t B = st->d_dcopf.n_scenarios;
        const float *pg = (side == VS_OURS) ? (const float *)st->m_pg_o.contents : st->b_pg;
        const float *lm = (side == VS_OURS) ? (const float *)st->m_lm_o.contents : st->b_lm;
        const float *ob = (side == VS_OURS) ? (const float *)st->m_ob_o.contents : st->b_ob;
        const double epg = pvs_rel_l2(pg, ref0, bg);
        const double elm = pvs_rel_l2(lm, ref1, bn);
        const double eob = pvs_rel_l2(ob, ref2, B);
        const int ok = isfinite(epg) && isfinite(elm) && isfinite(eob) &&
                       epg < 1e-2 && elm < 1e-2 && eob < 1e-2;
        snprintf(msg, msz, "%s pg=%.2e lmp=%.2e obj=%.2e", ok ? "pass" : "FAIL", epg, elm, eob);
        return ok;
    }
    case PVS_SWING: {
        const size_t bg = (size_t)st->d_swing.n_scenarios * st->d_swing.n_gens;
        const size_t B = st->d_swing.n_scenarios;
        const float *dl = (side == VS_OURS) ? (const float *)st->m_do_o.contents
                                            : (is_mg ? (const float *)st->mg_o0.contents : st->b_do);
        const float *om = (side == VS_OURS) ? (const float *)st->m_wo_o.contents
                                            : (is_mg ? (const float *)st->mg_o1.contents : st->b_wo);
        const float *sp = (side == VS_OURS) ? (const float *)st->m_sp_o.contents
                                            : (is_mg ? (const float *)st->mg_o2.contents : st->b_sp);
        const double ed = pvs_rel_l2(dl, ref0, bg);
        const double ew = pvs_rel_l2(om, ref1, bg);
        const double es = pvs_rel_l2(sp, ref2, B);
        const int ok = isfinite(ed) && isfinite(ew) && isfinite(es) &&
                       ed < 5e-4 && ew < 5e-4 && es < 5e-4;
        snprintf(msg, msz, "%s d=%.2e w=%.2e sp=%.2e", ok ? "pass" : "FAIL", ed, ew, es);
        return ok;
    }
    case PVS_SC: {
        const size_t N = st->d_sc.n_buses;
        const float *i3 = (side == VS_OURS) ? (const float *)st->m_i3m_o.contents
                                            : (is_mg ? (const float *)st->mg_o0.contents : st->b_i3m);
        const float *is = (side == VS_OURS) ? (const float *)st->m_ism_o.contents
                                            : (is_mg ? (const float *)st->mg_o1.contents : st->b_ism);
        const float *vm3 = (side == VS_OURS) ? (const float *)st->m_vm3_o.contents
                                             : (is_mg ? (const float *)st->mg_o2.contents : st->b_vm3);
        const double e3 = pvs_rel_l2(i3, ref0, N);
        const double es = pvs_rel_l2(is, ref1, N);
        const double ev = pvs_rel_l2(vm3, ref2, N);
        const int ok = isfinite(e3) && isfinite(es) && isfinite(ev) &&
                       e3 < 2e-4 && es < 2e-4 && ev < 2e-4;
        snprintf(msg, msz, "%s i3=%.2e is=%.2e v=%.2e", ok ? "pass" : "FAIL", e3, es, ev);
        return ok;
    }
    }
    return 0;
}

static bm_status power_vs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    BmPowerVsState *st = (__bridge BmPowerVsState *)raw;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st) : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void power_vs_release(void *raw)
{
    if (!raw) return;
    @autoreleasepool {
        BmPowerVsState *st = (__bridge_transfer BmPowerVsState *)raw;
        (void)st;
    }
}

bm_status vs_power_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    if (!request || !request->name) {
        snprintf(message, message_size, "missing request");
        return BM_ERR_ARG;
    }
    pvs_case kind;
    int need_dims = 0;
    if (strcmp(request->name, "power.hetero.ybus_mismatch.f32") == 0) {
        kind = PVS_YBUS; need_dims = 2;
    } else if (strcmp(request->name, "power.hetero.acpf_batch.f32") == 0) {
        kind = PVS_ACPF; need_dims = 2;
    } else if (strcmp(request->name, "power.hetero.contingency_n1.f32") == 0) {
        kind = PVS_CONT; need_dims = 2;
    } else if (strcmp(request->name, "power.hetero.dcopf_batch.f32") == 0) {
        kind = PVS_DCOPF; need_dims = 2;
    } else if (strcmp(request->name, "power.hetero.transient_swing.f32") == 0) {
        kind = PVS_SWING; need_dims = 3;
    } else if (strcmp(request->name, "power.hetero.short_circuit.f32") == 0) {
        kind = PVS_SC; need_dims = 1;
    } else {
        snprintf(message, message_size, "unknown power case '%s'", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s wants %d dimension(s), got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < need_dims; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "%s dim[%d] out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
    }

    bm_status ms = open_pvs_metal(message, message_size);
    if (ms != BM_OK) return ms;

    @autoreleasepool {
        BmPowerVsState *st = [[BmPowerVsState alloc] init];
        if (!st) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        ms = bm_gpu_power_create((__bridge void *)g_pvs_dev,
                                 (__bridge void *)g_pvs_queue,
                                 BM_POWER_HETERO, &st->ours_ctx,
                                 message, message_size);
        if (ms != BM_OK) return ms;

        pvs_cand cands[12];
        int ncands = 0;
        double bytes = 0.0, flops = 0.0;
        uint64_t seed = 1670001ull + (uint64_t)kind * 9973ull;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        uint32_t *uref0 = NULL;

        if (kind == PVS_YBUS) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_POWER_MAX_SCENARIOS || N < 2u || N > BM_POWER_MAX_BUSES) {
                snprintf(message, message_size, "ybus dims out of range");
                return BM_ERR_RANGE;
            }
            const uint64_t est = (uint64_t)B * N * 96ull + (uint64_t)N * 256ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "ybus memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            uint32_t M = 0u, NNZ = 0u;
            if (!pvs_build_grid(N, seed, 1, &M, &NNZ, &st->b_br, &st->b_gs,
                                &st->b_bs, &st->b_btype, &st->b_rp, &st->b_ci)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            st->d_ybus = (bm_power_ybus_desc){N, M, NNZ, B, 0u};
            const size_t bn = (size_t)B * N;
            st->b_vm = (float *)malloc(bn * 4u);
            st->b_va = (float *)malloc(bn * 4u);
            st->b_ps = (float *)malloc(bn * 4u);
            st->b_qs = (float *)malloc(bn * 4u);
            st->b_yg = (float *)malloc((size_t)NNZ * 4u);
            st->b_yb = (float *)malloc((size_t)NNZ * 4u);
            st->b_pc = (float *)malloc(bn * 4u);
            st->b_qc = (float *)malloc(bn * 4u);
            st->b_dp = (float *)malloc(bn * 4u);
            st->b_dq = (float *)malloc(bn * 4u);
            st->b_mm = (float *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->w1 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            if (!st->b_vm || !st->b_va || !st->b_ps || !st->b_qs || !st->b_yg ||
                !st->b_yb || !st->b_pc || !st->b_qc || !st->b_dp || !st->b_dq ||
                !st->b_mm || !st->w0 || !st->w1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < bn; i++) {
                st->b_vm[i] = (float)(0.95 + 0.10 * pvs_u01(&seed));
                st->b_va[i] = (float)(-0.18 + 0.36 * pvs_u01(&seed));
                st->b_ps[i] = (float)(-0.30 + 0.60 * pvs_u01(&seed));
                st->b_qs[i] = (float)(-0.15 + 0.30 * pvs_u01(&seed));
            }
            st->m_br = new_pvs_sh((uint64_t)M * sizeof(bm_power_branch));
            st->m_gs = new_pvs_sh((uint64_t)N * 4ull);
            st->m_bs = new_pvs_sh((uint64_t)N * 4ull);
            st->m_btype = new_pvs_sh((uint64_t)N * 4ull);
            st->m_rp = new_pvs_sh(((uint64_t)N + 1ull) * 4ull);
            st->m_ci = new_pvs_sh((uint64_t)NNZ * 4ull);
            st->m_vm = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_va = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_ps = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_qs = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_yg_o = new_pvs_sh((uint64_t)NNZ * 4ull);
            st->m_yb_o = new_pvs_sh((uint64_t)NNZ * 4ull);
            st->m_pc_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_qc_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_dp_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_dq_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_mm_o = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->m_br || !st->m_gs || !st->m_bs || !st->m_btype || !st->m_rp ||
                !st->m_ci || !st->m_vm || !st->m_va || !st->m_ps || !st->m_qs ||
                !st->m_yg_o || !st->m_yb_o || !st->m_pc_o || !st->m_qc_o ||
                !st->m_dp_o || !st->m_dq_o || !st->m_mm_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_br.contents, st->b_br, (size_t)M * sizeof(bm_power_branch));
            memcpy(st->m_gs.contents, st->b_gs, (size_t)N * 4u);
            memcpy(st->m_bs.contents, st->b_bs, (size_t)N * 4u);
            memcpy(st->m_btype.contents, st->b_btype, (size_t)N * 4u);
            memcpy(st->m_rp.contents, st->b_rp, ((size_t)N + 1u) * 4u);
            memcpy(st->m_ci.contents, st->b_ci, (size_t)NNZ * 4u);
            memcpy(st->m_vm.contents, st->b_vm, bn * 4u);
            memcpy(st->m_va.contents, st->b_va, bn * 4u);
            memcpy(st->m_ps.contents, st->b_ps, bn * 4u);
            memcpy(st->m_qs.contents, st->b_qs, bn * 4u);

            // Reference via CPU baseline
            base_ybus_run_cpu(st, 0);
            ref0 = (float *)malloc(bn * 4u);
            ref1 = (float *)malloc(bn * 4u);
            ref2 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_pc, bn * 4u);
            memcpy(ref1, st->b_qc, bn * 4u);
            memcpy(ref2, st->b_mm, (size_t)B * 4u);

            // MPSGraph ELLPACK representation (bounded degree D_max <= 10)
            uint32_t dmax = 1u;
            for (uint32_t i = 0u; i < N; i++) {
                const uint32_t deg = st->b_rp[i + 1u] - st->b_rp[i];
                if (deg > dmax) dmax = deg;
            }
            st->ybus_dmax = dmax;
            st->mg_b0 = new_pvs_sh((uint64_t)N * dmax * 4ull);
            st->mg_b1 = new_pvs_sh((uint64_t)N * dmax * 4ull);
            st->mg_b2 = new_pvs_sh((uint64_t)N * dmax * 4ull);
            st->mg_b3 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_b4 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_b5 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_b6 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_b7 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_b8 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o0 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_o1 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_o2 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_o3 = new_pvs_sh((uint64_t)bn * 4ull);
            st->mg_o4 = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 || !st->mg_b4 ||
                !st->mg_b5 || !st->mg_b6 || !st->mg_b7 || !st->mg_b8 || !st->mg_o0 ||
                !st->mg_o1 || !st->mg_o2 || !st->mg_o3 || !st->mg_o4) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            int32_t *ec = (int32_t *)st->mg_b0.contents;
            float *eg = (float *)st->mg_b1.contents;
            float *eb = (float *)st->mg_b2.contents;
            float *pm = (float *)st->mg_b7.contents;
            float *qm = (float *)st->mg_b8.contents;
            for (uint32_t i = 0u; i < N; i++) {
                const uint32_t a = st->b_rp[i], b = st->b_rp[i + 1u];
                for (uint32_t k = 0u; k < dmax; k++) {
                    const size_t idx = (size_t)i * dmax + k;
                    if (a + k < b) {
                        ec[idx] = (int32_t)st->b_ci[a + k];
                        eg[idx] = st->b_yg[a + k];
                        eb[idx] = st->b_yb[a + k];
                    } else {
                        ec[idx] = 0;
                        eg[idx] = 0.0f;
                        eb[idx] = 0.0f;
                    }
                }
                pm[i] = (st->b_btype[i] == BM_POWER_BUS_SLACK) ? 0.0f : 1.0f;
                qm[i] = (st->b_btype[i] == BM_POWER_BUS_PQ) ? 1.0f : 0.0f;
            }
            memcpy(st->mg_b3.contents, st->b_vm, bn * 4u);
            memcpy(st->mg_b4.contents, st->b_va, bn * 4u);
            memcpy(st->mg_b5.contents, st->b_ps, bn * 4u);
            memcpy(st->mg_b6.contents, st->b_qs, bn * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_ybus_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_ybus_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@((NSInteger)N * (NSInteger)dmax)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@1, @(N), @(dmax)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@1, @(N), @(dmax)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b7 shape:@[@1, @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b8 shape:@[@1, @(N)] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o3 shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o4 shape:@[@(B)] dataType:MPSDataTypeFloat32],
            ];
            pvs_compile_mpsg_execs(st);

            bytes = (double)bn * 32.0 + (double)NNZ * 12.0;
            flops = (double)B * ((double)NNZ * 8.0 + (double)N * 24.0);
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_VFORCE_GCD10;
            cands[ncands++] = PC_MPSG_EX_L1;
            cands[ncands++] = PC_MPSG_EX_L1_EV;
            cands[ncands++] = PC_MPSG_EX_L0;
            cands[ncands++] = PC_MPSG_EX_L0_EV;
            cands[ncands++] = PC_MPSG_L1;
            cands[ncands++] = PC_MPSG_L1_EV;
            cands[ncands++] = PC_MPSG_L0;
            cands[ncands++] = PC_MPSG_L0_EV;

        } else if (kind == PVS_ACPF) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_POWER_MAX_SCENARIOS || N < 2u || N > BM_POWER_MAX_ACPF_BUSES) {
                snprintf(message, message_size, "acpf dims out of range");
                return BM_ERR_RANGE;
            }
            const uint64_t est = (uint64_t)B * N * 96ull + (uint64_t)N * N * 64ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "acpf memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            uint32_t M = 0u, NNZ = 0u;
            if (!pvs_build_grid(N, seed, 1, &M, &NNZ, &st->b_br, &st->b_gs,
                                &st->b_bs, &st->b_btype, &st->b_rp, &st->b_ci)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            st->d_acpf = (bm_power_acpf_desc){
                N, M, NNZ, B, BM_POWER_ACPF_FDLF_XB, 30u, 1e-4f, 0.2f, 2.0f, 0u};
            const size_t bn = (size_t)B * N;
            st->b_vm = (float *)malloc(bn * 4u);
            st->b_va = (float *)malloc(bn * 4u);
            st->b_ps = (float *)malloc(bn * 4u);
            st->b_qs = (float *)malloc(bn * 4u);
            st->b_yg = (float *)malloc((size_t)NNZ * 4u);
            st->b_yb = (float *)malloc((size_t)NNZ * 4u);
            st->b_vm_o = (float *)malloc(bn * 4u);
            st->b_va_o = (float *)malloc(bn * 4u);
            st->b_pc = (float *)malloc(bn * 4u);
            st->b_qc = (float *)malloc(bn * 4u);
            st->b_mm = (float *)malloc((size_t)B * 4u);
            st->b_it_o = (uint32_t *)malloc((size_t)B * 4u);
            st->b_cv_o = (uint32_t *)malloc((size_t)B * 4u);

            // Workspaces for gcd10, lap+gcd10, blas+gcd10
            st->w0 = (float *)malloc((size_t)N * N * 4u);
            st->w1 = (float *)malloc((size_t)N * N * 4u);
            st->w2 = (float *)malloc(bn * 4u);
            st->w3 = (float *)malloc(bn * 4u);
            st->w4 = (float *)malloc(bn * 4u);
            st->w5 = (float *)malloc(bn * 4u);
            st->w7 = (float *)malloc(((size_t)N * 64u + 256u) * 4u);
            st->w8 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->w9 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->w10 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->w11 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->wu0 = (uint32_t *)malloc((size_t)N * 4u);
            st->wu1 = (uint32_t *)malloc((size_t)N * 4u);
            st->wu2 = (uint32_t *)malloc((size_t)2u * N * 4u);
            st->wl0 = (__LAPACK_int *)malloc((size_t)N * sizeof(__LAPACK_int));
            st->wl1 = (__LAPACK_int *)malloc((size_t)N * sizeof(__LAPACK_int));
            if (!st->b_vm || !st->b_va || !st->b_ps || !st->b_qs || !st->b_yg ||
                !st->b_yb || !st->b_vm_o || !st->b_va_o || !st->b_pc || !st->b_qc ||
                !st->b_mm || !st->b_it_o || !st->b_cv_o || !st->w0 || !st->w1 ||
                !st->w2 || !st->w3 || !st->w4 || !st->w5 || !st->w7 || !st->w8 ||
                !st->w9 || !st->w10 || !st->w11 || !st->wu0 || !st->wu1 ||
                !st->wu2 || !st->wl0 || !st->wl1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Realistic operating points with diverse renewable/load scaling (all well within feasibility)
            for (uint32_t s = 0u; s < B; s++) {
                const float sc = 0.70f + 0.60f * (float)s / (float)(B > 1u ? B - 1u : 1u);
                for (uint32_t i = 0u; i < N; i++) {
                    st->b_vm[(size_t)s * N + i] = (st->b_btype[i] == BM_POWER_BUS_PQ) ? 1.0f : 1.02f;
                    st->b_va[(size_t)s * N + i] = 0.0f;
                    if (st->b_btype[i] == BM_POWER_BUS_SLACK) {
                        st->b_ps[(size_t)s * N + i] = 0.0f;
                        st->b_qs[(size_t)s * N + i] = 0.0f;
                    } else if (st->b_btype[i] == BM_POWER_BUS_PV) {
                        st->b_ps[(size_t)s * N + i] = (float)((0.12 + 0.14 * pvs_u01(&seed)) * sc);
                        st->b_qs[(size_t)s * N + i] = 0.0f;
                    } else {
                        st->b_ps[(size_t)s * N + i] = (float)(-(0.02 + 0.04 * pvs_u01(&seed)) * sc);
                        st->b_qs[(size_t)s * N + i] = (float)(-(0.005 + 0.015 * pvs_u01(&seed)) * sc);
                    }
                }
            }
            st->m_br = new_pvs_sh((uint64_t)M * sizeof(bm_power_branch));
            st->m_gs = new_pvs_sh((uint64_t)N * 4ull);
            st->m_bs = new_pvs_sh((uint64_t)N * 4ull);
            st->m_btype = new_pvs_sh((uint64_t)N * 4ull);
            st->m_rp = new_pvs_sh(((uint64_t)N + 1ull) * 4ull);
            st->m_ci = new_pvs_sh((uint64_t)NNZ * 4ull);
            st->m_vm = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_va = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_ps = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_qs = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_vm_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_va_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_pc_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_qc_o = new_pvs_sh((uint64_t)bn * 4ull);
            st->m_mm_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_it_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_cv_o = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->m_br || !st->m_gs || !st->m_bs || !st->m_btype || !st->m_rp ||
                !st->m_ci || !st->m_vm || !st->m_va || !st->m_ps || !st->m_qs ||
                !st->m_vm_o || !st->m_va_o || !st->m_pc_o || !st->m_qc_o ||
                !st->m_mm_o || !st->m_it_o || !st->m_cv_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_br.contents, st->b_br, (size_t)M * sizeof(bm_power_branch));
            memcpy(st->m_gs.contents, st->b_gs, (size_t)N * 4u);
            memcpy(st->m_bs.contents, st->b_bs, (size_t)N * 4u);
            memcpy(st->m_btype.contents, st->b_btype, (size_t)N * 4u);
            memcpy(st->m_rp.contents, st->b_rp, ((size_t)N + 1u) * 4u);
            memcpy(st->m_ci.contents, st->b_ci, (size_t)NNZ * 4u);
            memcpy(st->m_vm.contents, st->b_vm, bn * 4u);
            memcpy(st->m_va.contents, st->b_va, bn * 4u);
            memcpy(st->m_ps.contents, st->b_ps, bn * 4u);
            memcpy(st->m_qs.contents, st->b_qs, bn * 4u);

            ms = base_acpf_run(st, PC_GCD10);
            if (ms != BM_OK) {
                snprintf(message, message_size, "acpf reference failed");
                return ms;
            }
            ref0 = (float *)malloc(bn * 4u);
            ref1 = (float *)malloc(bn * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_vm_o, bn * 4u);
            memcpy(ref1, st->b_va_o, bn * 4u);

            bytes = (double)bn * 32.0 + (double)N * N * 8.0;
            flops = (double)B * 8.0 * (4.0 * (double)N * (double)N + 16.0 * (double)NNZ);
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_LAP_GCD10;
            cands[ncands++] = PC_BLAS_GCD10;

        } else if (kind == PVS_CONT) {
            const uint32_t K = (uint32_t)request->dims[0];
            const uint32_t M = (uint32_t)request->dims[1];
            if (K > M || M < 2u || M > BM_POWER_MAX_BRANCHES) {
                snprintf(message, message_size, "contingency dims out of range");
                return BM_ERR_RANGE;
            }
            const uint32_t N = (M / 2u < 1024u) ? (M / 2u > 4u ? M / 2u : 4u) : 1024u;
            const uint64_t est = (uint64_t)K * M * 16ull + (uint64_t)N * M * 8ull +
                                 (uint64_t)N * N * 8ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "contingency memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            st->d_cont = (bm_power_cont_desc){N, M, K, 1u, 0u, 1e-5f, 0u};
            st->b_bf = (uint32_t *)malloc((size_t)M * 4u);
            st->b_bt = (uint32_t *)malloc((size_t)M * 4u);
            st->b_bb = (float *)malloc((size_t)M * 4u);
            st->b_fm = (float *)malloc((size_t)M * 4u);
            st->b_xb = (float *)malloc((size_t)N * N * 4u);
            st->b_oi = (uint32_t *)malloc((size_t)K * 4u);
            st->b_f0 = (float *)malloc((size_t)M * 4u);
            st->b_ml = (float *)malloc((size_t)K * 4u);
            st->b_wb = (uint32_t *)malloc((size_t)K * 4u);
            st->b_ov = (uint32_t *)malloc((size_t)K * 4u);
            st->b_sv = (float *)malloc((size_t)K * 4u);
            st->b_is = (uint32_t *)malloc((size_t)K * 4u);
            // Workspaces for sgemm baseline
            st->w0 = (float *)malloc((size_t)K * N * 4u);
            st->w1 = (float *)calloc((size_t)N * M, 4u);
            st->w2 = (float *)malloc((size_t)K * M * 4u);
            if (!st->b_bf || !st->b_bt || !st->b_bb || !st->b_fm || !st->b_xb ||
                !st->b_oi || !st->b_f0 || !st->b_ml || !st->b_wb || !st->b_ov ||
                !st->b_sv || !st->b_is || !st->w0 || !st->w1 || !st->w2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Build biconnected meshed corridor grid with M branches over N buses
            for (uint32_t l = 0u; l < M; l++) {
                uint32_t u, v;
                if (l < N) {
                    u = l; v = (l + 1u) % N;
                } else {
                    u = l % N;
                    const uint32_t stride = 2u + (l / N) * 3u + (l % 7u);
                    v = (u + (stride % (N - 1u)) + 1u) % N;
                    if (u == v) v = (u + 1u) % N;
                }
                st->b_bf[l] = u;
                st->b_bt[l] = v;
                st->b_bb[l] = (float)(8.0 + 16.0 * pvs_u01(&seed));
                st->b_fm[l] = (float)(0.8 + 0.6 * pvs_u01(&seed));
                st->b_f0[l] = (float)(-0.75 + 1.50 * pvs_u01(&seed)) * st->b_fm[l];
                st->w1[(size_t)u * M + l] += st->b_bb[l];
                st->w1[(size_t)v * M + l] -= st->b_bb[l];
            }
            for (uint32_t c = 0u; c < K; c++) st->b_oi[c] = c;
            ms = bm_power_build_dc_xbus_f32(N, M, st->b_bf, st->b_bt, st->b_bb, 0u, st->b_xb);
            if (ms != BM_OK) {
                snprintf(message, message_size, "x_bus build failed");
                return ms;
            }

            st->m_bf = new_pvs_sh((uint64_t)M * 4ull);
            st->m_bt = new_pvs_sh((uint64_t)M * 4ull);
            st->m_bb = new_pvs_sh((uint64_t)M * 4ull);
            st->m_fm = new_pvs_sh((uint64_t)M * 4ull);
            st->m_xb = new_pvs_sh((uint64_t)N * N * 4ull);
            st->m_oi = new_pvs_sh((uint64_t)K * 4ull);
            st->m_f0 = new_pvs_sh((uint64_t)M * 4ull);
            st->m_ml_o = new_pvs_sh((uint64_t)K * 4ull);
            st->m_wb_o = new_pvs_sh((uint64_t)K * 4ull);
            st->m_ov_o = new_pvs_sh((uint64_t)K * 4ull);
            st->m_sv_o = new_pvs_sh((uint64_t)K * 4ull);
            st->m_is_o = new_pvs_sh((uint64_t)K * 4ull);
            if (!st->m_bf || !st->m_bt || !st->m_bb || !st->m_fm || !st->m_xb ||
                !st->m_oi || !st->m_f0 || !st->m_ml_o || !st->m_wb_o || !st->m_ov_o ||
                !st->m_sv_o || !st->m_is_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_bf.contents, st->b_bf, (size_t)M * 4u);
            memcpy(st->m_bt.contents, st->b_bt, (size_t)M * 4u);
            memcpy(st->m_bb.contents, st->b_bb, (size_t)M * 4u);
            memcpy(st->m_fm.contents, st->b_fm, (size_t)M * 4u);
            memcpy(st->m_xb.contents, st->b_xb, (size_t)N * N * 4u);
            memcpy(st->m_oi.contents, st->b_oi, (size_t)K * 4u);
            memcpy(st->m_f0.contents, st->b_f0, (size_t)M * 4u);

            base_cont_run_gcd(st);
            ref0 = (float *)malloc((size_t)K * 4u);
            ref1 = (float *)malloc((size_t)K * 4u);
            uref0 = (uint32_t *)malloc((size_t)K * 4u);
            if (!ref0 || !ref1 || !uref0) {
                free(ref0); free(ref1); free(uref0);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_ml, (size_t)K * 4u);
            memcpy(ref1, st->b_sv, (size_t)K * 4u);
            memcpy(uref0, st->b_ov, (size_t)K * 4u);

            // MPSGraph inputs/outputs
            st->mg_b0 = new_pvs_sh((uint64_t)N * N * 4ull);
            st->mg_b1 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_b2 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_b3 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_b4 = new_pvs_sh((uint64_t)M * 4ull);
            st->mg_b5 = new_pvs_sh((uint64_t)M * 4ull);
            st->mg_b6 = new_pvs_sh((uint64_t)M * 4ull);
            st->mg_b7 = new_pvs_sh((uint64_t)M * 4ull);
            st->mg_b8 = new_pvs_sh((uint64_t)M * 4ull);
            st->mg_o0 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_o1 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_o2 = new_pvs_sh((uint64_t)K * 4ull);
            st->mg_o3 = new_pvs_sh((uint64_t)K * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 || !st->mg_b4 ||
                !st->mg_b5 || !st->mg_b6 || !st->mg_b7 || !st->mg_b8 || !st->mg_o0 ||
                !st->mg_o1 || !st->mg_o2 || !st->mg_o3) {
                free(ref0); free(ref1); free(uref0);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->mg_b0.contents, st->b_xb, (size_t)N * N * 4u);
            int32_t *uk = (int32_t *)st->mg_b1.contents;
            int32_t *vk = (int32_t *)st->mg_b2.contents;
            int32_t *oi32 = (int32_t *)st->mg_b3.contents;
            for (uint32_t c = 0u; c < K; c++) {
                uk[c] = (int32_t)st->b_bf[st->b_oi[c]];
                vk[c] = (int32_t)st->b_bt[st->b_oi[c]];
                oi32[c] = (int32_t)st->b_oi[c];
            }
            memcpy(st->mg_b4.contents, st->b_bf, (size_t)M * 4u);
            memcpy(st->mg_b5.contents, st->b_bt, (size_t)M * 4u);
            memcpy(st->mg_b6.contents, st->b_bb, (size_t)M * 4u);
            memcpy(st->mg_b7.contents, st->b_fm, (size_t)M * 4u);
            memcpy(st->mg_b8.contents, st->b_f0, (size_t)M * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_cont_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_cont_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(K)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(K)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(K)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(M)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(M)] dataType:MPSDataTypeInt32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b7 shape:@[@1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b8 shape:@[@1, @(M)] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o3 shape:@[@(K)] dataType:MPSDataTypeFloat32],
            ];
            pvs_compile_mpsg_execs(st);

            bytes = (double)K * (double)N * 8.0 + (double)M * 20.0 + (double)K * 24.0;
            flops = (double)K * (double)M * 12.0;
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_SGEMM;
            cands[ncands++] = PC_MPSG_EX_L1;
            cands[ncands++] = PC_MPSG_EX_L1_EV;
            cands[ncands++] = PC_MPSG_EX_L0;
            cands[ncands++] = PC_MPSG_EX_L0_EV;
            cands[ncands++] = PC_MPSG_L1;
            cands[ncands++] = PC_MPSG_L1_EV;
            cands[ncands++] = PC_MPSG_L0;
            cands[ncands++] = PC_MPSG_L0_EV;

        } else if (kind == PVS_DCOPF) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_POWER_MAX_SCENARIOS || N < 3u || N > BM_POWER_MAX_DCOPF_BUSES) {
                snprintf(message, message_size, "dcopf dims out of range");
                return BM_ERR_RANGE;
            }
            uint32_t M = 0u, NNZ = 0u;
            if (!pvs_build_grid(N, seed, 0, &M, &NNZ, &st->b_br, &st->b_gs,
                                &st->b_bs, &st->b_btype, &st->b_rp, &st->b_ci)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            const uint32_t G = (N / 3u < 4u) ? 4u : ((N / 3u > 48u) ? 48u : (N / 3u));
            const uint32_t nc = M + 1u;
            const uint64_t est = (uint64_t)B * (G * 48ull + nc * 48ull + N * 32ull) +
                                 (uint64_t)N * N * 16ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "dcopf memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            st->d_dcopf = (bm_power_dcopf_desc){
                N, M, G, B, 0u, 600u, 1e-4f, 0.0f, 1.6f, 0u};

            st->b_bf = (uint32_t *)malloc((size_t)M * 4u);
            st->b_bt = (uint32_t *)malloc((size_t)M * 4u);
            st->b_bb = (float *)malloc((size_t)M * 4u);
            st->b_fm = (float *)malloc((size_t)M * 4u);
            st->b_xb = (float *)malloc((size_t)N * N * 4u);
            st->b_gb = (uint32_t *)malloc((size_t)G * 4u);
            st->b_c2 = (float *)malloc((size_t)G * 4u);
            st->b_c1 = (float *)malloc((size_t)G * 4u);
            st->b_pmn = (float *)malloc((size_t)B * G * 4u);
            st->b_pmx = (float *)malloc((size_t)B * G * 4u);
            st->b_pld = (float *)malloc((size_t)B * N * 4u);
            st->b_pg = (float *)malloc((size_t)B * G * 4u);
            st->b_th = (float *)malloc((size_t)B * N * 4u);
            st->b_fl = (float *)malloc((size_t)B * M * 4u);
            st->b_lm = (float *)malloc((size_t)B * N * 4u);
            st->b_cg = (uint32_t *)malloc((size_t)B * M * 4u);
            st->b_ob = (float *)malloc((size_t)B * 4u);
            st->b_pr = (float *)malloc((size_t)B * 4u);
            st->b_dr = (float *)malloc((size_t)B * 4u);
            st->b_cv = (uint32_t *)malloc((size_t)B * 4u);

            // Scratch workspaces for both blas+gcd10 and gcd10
            st->w0 = (float *)malloc((size_t)G * 4u);
            st->w1 = (float *)malloc((size_t)G * 4u);
            st->w2 = (float *)malloc((size_t)nc * G * 4u);
            st->w3 = (float *)malloc((size_t)G * G * 4u);
            st->w4 = (float *)malloc((size_t)G * nc * 4u);
            st->w5 = (float *)malloc((size_t)6u * B * G * 4u);
            st->w6 = (float *)malloc((size_t)6u * B * nc * 4u);
            st->w7 = (float *)malloc((size_t)PVS_PARTS * N * 4u);
            st->w8 = (float *)malloc((size_t)PVS_PARTS * (6u * G + 5u * nc + N) * 4u);
            if (!st->b_bf || !st->b_bt || !st->b_bb || !st->b_fm || !st->b_xb ||
                !st->b_gb || !st->b_c2 || !st->b_c1 || !st->b_pmn || !st->b_pmx ||
                !st->b_pld || !st->b_pg || !st->b_th || !st->b_fl || !st->b_lm ||
                !st->b_cg || !st->b_ob || !st->b_pr || !st->b_dr || !st->b_cv ||
                !st->w0 || !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 ||
                !st->w6 || !st->w7 || !st->w8) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t l = 0u; l < M; l++) {
                st->b_bf[l] = st->b_br[l].from_bus;
                st->b_bt[l] = st->b_br[l].to_bus;
                st->b_bb[l] = 1.0f / st->b_br[l].x;
                st->b_fm[l] = 65.0f;
            }
            ms = bm_power_build_dc_xbus_f32(N, M, st->b_bf, st->b_bt, st->b_bb, 0u, st->b_xb);
            if (ms != BM_OK) {
                snprintf(message, message_size, "x_bus build failed");
                return ms;
            }
            for (uint32_t k = 0u; k < G; k++) {
                st->b_gb[k] = (k * N / G) % N;
                st->b_c2[k] = (float)(0.03 + 0.05 * pvs_u01(&seed));
                st->b_c1[k] = (float)(10.0 + 25.0 * pvs_u01(&seed));
            }
            for (uint32_t s = 0u; s < B; s++) {
                const float sc = 0.75f + 0.50f * (float)s / (float)(B > 1u ? B - 1u : 1u);
                for (uint32_t k = 0u; k < G; k++) {
                    st->b_pmn[(size_t)s * G + k] = 2.0f;
                    st->b_pmx[(size_t)s * G + k] = 140.0f;
                }
                for (uint32_t i = 0u; i < N; i++) {
                    st->b_pld[(size_t)s * N + i] = (float)((3.5 + 3.0 * pvs_u01(&seed)) * sc);
                }
            }

            st->m_bf = new_pvs_sh((uint64_t)M * 4ull);
            st->m_bt = new_pvs_sh((uint64_t)M * 4ull);
            st->m_bb = new_pvs_sh((uint64_t)M * 4ull);
            st->m_fm = new_pvs_sh((uint64_t)M * 4ull);
            st->m_xb = new_pvs_sh((uint64_t)N * N * 4ull);
            st->m_gb = new_pvs_sh((uint64_t)G * 4ull);
            st->m_c2 = new_pvs_sh((uint64_t)G * 4ull);
            st->m_c1 = new_pvs_sh((uint64_t)G * 4ull);
            st->m_pmn = new_pvs_sh((uint64_t)B * G * 4ull);
            st->m_pmx = new_pvs_sh((uint64_t)B * G * 4ull);
            st->m_pld = new_pvs_sh((uint64_t)B * N * 4ull);
            st->m_pg_o = new_pvs_sh((uint64_t)B * G * 4ull);
            st->m_th_o = new_pvs_sh((uint64_t)B * N * 4ull);
            st->m_fl_o = new_pvs_sh((uint64_t)B * M * 4ull);
            st->m_lm_o = new_pvs_sh((uint64_t)B * N * 4ull);
            st->m_cg_o = new_pvs_sh((uint64_t)B * M * 4ull);
            st->m_ob_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_pr_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_dr_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_cv_o = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->m_bf || !st->m_bt || !st->m_bb || !st->m_fm || !st->m_xb ||
                !st->m_gb || !st->m_c2 || !st->m_c1 || !st->m_pmn || !st->m_pmx ||
                !st->m_pld || !st->m_pg_o || !st->m_th_o || !st->m_fl_o ||
                !st->m_lm_o || !st->m_cg_o || !st->m_ob_o || !st->m_pr_o ||
                !st->m_dr_o || !st->m_cv_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_bf.contents, st->b_bf, (size_t)M * 4u);
            memcpy(st->m_bt.contents, st->b_bt, (size_t)M * 4u);
            memcpy(st->m_bb.contents, st->b_bb, (size_t)M * 4u);
            memcpy(st->m_fm.contents, st->b_fm, (size_t)M * 4u);
            memcpy(st->m_xb.contents, st->b_xb, (size_t)N * N * 4u);
            memcpy(st->m_gb.contents, st->b_gb, (size_t)G * 4u);
            memcpy(st->m_c2.contents, st->b_c2, (size_t)G * 4u);
            memcpy(st->m_c1.contents, st->b_c1, (size_t)G * 4u);
            memcpy(st->m_pmn.contents, st->b_pmn, (size_t)B * G * 4u);
            memcpy(st->m_pmx.contents, st->b_pmx, (size_t)B * G * 4u);
            memcpy(st->m_pld.contents, st->b_pld, (size_t)B * N * 4u);

            ms = base_dcopf_run(st, PC_GCD10);
            if (ms != BM_OK) {
                snprintf(message, message_size, "dcopf reference failed");
                return ms;
            }
            ref0 = (float *)malloc((size_t)B * G * 4u);
            ref1 = (float *)malloc((size_t)B * N * 4u);
            ref2 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_pg, (size_t)B * G * 4u);
            memcpy(ref1, st->b_lm, (size_t)B * N * 4u);
            memcpy(ref2, st->b_ob, (size_t)B * 4u);

            bytes = (double)B * ((double)G * 16.0 + (double)N * 16.0 + (double)M * 8.0);
            flops = (double)B * 200.0 * (4.0 * (double)G * (double)nc + 2.0 * (double)G * (double)G);
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_BLAS_GCD10;

        } else if (kind == PVS_SWING) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t G = (uint32_t)request->dims[1];
            const uint32_t T = (uint32_t)request->dims[2];
            const uint32_t K = 2u; // bank 0 = intact/post, bank 1 = faulted
            if (B > BM_POWER_MAX_SCENARIOS || G < 2u || G > BM_POWER_MAX_GENS ||
                T == 0u || T > BM_POWER_MAX_SWING_STEPS) {
                snprintf(message, message_size, "swing dims out of range");
                return BM_ERR_RANGE;
            }
            const uint64_t est = (uint64_t)B * G * 64ull + (uint64_t)K * G * G * 16ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "swing memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            st->d_swing = (bm_power_swing_desc){
                G, B, T, K, BM_POWER_INTEG_RK4, 0.004f, 0u};
            const size_t bg = (size_t)B * G;
            const size_t kgg = (size_t)K * G * G;
            st->b_mi = (float *)malloc((size_t)G * 4u);
            st->b_di = (float *)malloc((size_t)G * 4u);
            st->b_em = (float *)malloc((size_t)G * 4u);
            st->b_gf = (uint32_t *)calloc((size_t)G, 4u);
            st->b_ygb = (float *)calloc(kgg, 4u);
            st->b_ybb = (float *)calloc(kgg, 4u);
            st->b_pm = (float *)malloc(bg * 4u);
            st->b_d0 = (float *)malloc(bg * 4u);
            st->b_w0 = (float *)calloc(bg, 4u);
            st->b_tf = (float *)malloc((size_t)B * 4u);
            st->b_tc = (float *)malloc((size_t)B * 4u);
            st->b_pre = (uint32_t *)calloc((size_t)B, 4u);
            st->b_flt = (uint32_t *)malloc((size_t)B * 4u);
            st->b_pst = (uint32_t *)calloc((size_t)B, 4u);
            st->b_do = (float *)malloc(bg * 4u);
            st->b_wo = (float *)malloc(bg * 4u);
            st->b_sp = (float *)malloc((size_t)B * 4u);
            st->b_cc = (float *)malloc((size_t)B * 4u);
            st->b_en = (float *)malloc((size_t)B * 4u);
            st->b_st = (uint32_t *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)PVS_PARTS * 14u * G * 4u);
            if (!st->b_mi || !st->b_di || !st->b_em || !st->b_gf || !st->b_ygb ||
                !st->b_ybb || !st->b_pm || !st->b_d0 || !st->b_w0 || !st->b_tf ||
                !st->b_tc || !st->b_pre || !st->b_flt || !st->b_pst || !st->b_do ||
                !st->b_wo || !st->b_sp || !st->b_cc || !st->b_en || !st->b_st ||
                !st->w0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float m_tot = 0.0f;
            for (uint32_t i = 0u; i < G; i++) {
                st->b_mi[i] = (float)(0.04 + 0.05 * pvs_u01(&seed));
                st->b_di[i] = (float)(0.008 + 0.012 * pvs_u01(&seed));
                st->b_em[i] = (float)(0.98 + 0.12 * pvs_u01(&seed));
                if (i == G - 1u) st->b_gf[i] = BM_POWER_GEN_INFINITE;
                else m_tot += st->b_mi[i];
            }
            const float invG = 1.0f / (float)G;
            for (uint32_t bk = 0u; bk < K; bk++) {
                const float fac = (bk == 0u) ? 1.0f : 0.30f;
                for (uint32_t i = 0u; i < G; i++) {
                    st->b_ygb[(size_t)bk * G * G + i * G + i] = 0.18f * fac;
                    for (uint32_t j = i + 1u; j < G; j++) {
                        const float b = (float)((0.6 + 1.4 * pvs_u01(&seed)) * invG * fac);
                        st->b_ybb[(size_t)bk * G * G + i * G + j] = b;
                        st->b_ybb[(size_t)bk * G * G + j * G + i] = b;
                    }
                }
            }
            for (uint32_t s = 0u; s < B; s++) {
                st->b_tf[s] = 5.0f * st->d_swing.dt;
                st->b_tc[s] = (float)(10u + (s % 20u)) * st->d_swing.dt;
                st->b_flt[s] = 1u;
                for (uint32_t i = 0u; i < G; i++) {
                    st->b_pm[(size_t)s * G + i] = (i == G - 1u) ? 0.0f : (float)(-0.25 + 0.50 * pvs_u01(&seed));
                    st->b_d0[(size_t)s * G + i] = (i == G - 1u) ? 0.0f : (float)(-0.20 + 0.40 * pvs_u01(&seed));
                }
            }

            st->m_mi = new_pvs_sh((uint64_t)G * 4ull);
            st->m_di = new_pvs_sh((uint64_t)G * 4ull);
            st->m_em = new_pvs_sh((uint64_t)G * 4ull);
            st->m_gf = new_pvs_sh((uint64_t)G * 4ull);
            st->m_ygb = new_pvs_sh((uint64_t)kgg * 4ull);
            st->m_ybb = new_pvs_sh((uint64_t)kgg * 4ull);
            st->m_pm = new_pvs_sh((uint64_t)bg * 4ull);
            st->m_d0 = new_pvs_sh((uint64_t)bg * 4ull);
            st->m_w0 = new_pvs_sh((uint64_t)bg * 4ull);
            st->m_tf = new_pvs_sh((uint64_t)B * 4ull);
            st->m_tc = new_pvs_sh((uint64_t)B * 4ull);
            st->m_pre = new_pvs_sh((uint64_t)B * 4ull);
            st->m_flt = new_pvs_sh((uint64_t)B * 4ull);
            st->m_pst = new_pvs_sh((uint64_t)B * 4ull);
            st->m_do_o = new_pvs_sh((uint64_t)bg * 4ull);
            st->m_wo_o = new_pvs_sh((uint64_t)bg * 4ull);
            st->m_sp_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_cc_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_en_o = new_pvs_sh((uint64_t)B * 4ull);
            st->m_st_o = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->m_mi || !st->m_di || !st->m_em || !st->m_gf || !st->m_ygb ||
                !st->m_ybb || !st->m_pm || !st->m_d0 || !st->m_w0 || !st->m_tf ||
                !st->m_tc || !st->m_pre || !st->m_flt || !st->m_pst || !st->m_do_o ||
                !st->m_wo_o || !st->m_sp_o || !st->m_cc_o || !st->m_en_o || !st->m_st_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_mi.contents, st->b_mi, (size_t)G * 4u);
            memcpy(st->m_di.contents, st->b_di, (size_t)G * 4u);
            memcpy(st->m_em.contents, st->b_em, (size_t)G * 4u);
            memcpy(st->m_gf.contents, st->b_gf, (size_t)G * 4u);
            memcpy(st->m_ygb.contents, st->b_ygb, kgg * 4u);
            memcpy(st->m_ybb.contents, st->b_ybb, kgg * 4u);
            memcpy(st->m_pm.contents, st->b_pm, bg * 4u);
            memcpy(st->m_d0.contents, st->b_d0, bg * 4u);
            memcpy(st->m_w0.contents, st->b_w0, bg * 4u);
            memcpy(st->m_tf.contents, st->b_tf, (size_t)B * 4u);
            memcpy(st->m_tc.contents, st->b_tc, (size_t)B * 4u);
            memcpy(st->m_pre.contents, st->b_pre, (size_t)B * 4u);
            memcpy(st->m_flt.contents, st->b_flt, (size_t)B * 4u);
            memcpy(st->m_pst.contents, st->b_pst, (size_t)B * 4u);

            base_swing_run_cpu(st, 0);
            ref0 = (float *)malloc(bg * 4u);
            ref1 = (float *)malloc(bg * 4u);
            ref2 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_do, bg * 4u);
            memcpy(ref1, st->b_wo, bg * 4u);
            memcpy(ref2, st->b_sp, (size_t)B * 4u);

            // MPSGraph inputs/outputs (note: matmul expects Y^T, which is symmetric here)
            st->mg_b0 = new_pvs_sh((uint64_t)G * 4ull); // invm
            st->mg_b1 = new_pvs_sh((uint64_t)G * 4ull); // d
            st->mg_b2 = new_pvs_sh((uint64_t)G * 4ull); // e
            st->mg_b3 = new_pvs_sh((uint64_t)G * 4ull); // dyn mask
            st->mg_b4 = new_pvs_sh((uint64_t)G * 4ull); // mw = m_i / m_tot
            st->mg_b5 = new_pvs_sh((uint64_t)G * G * 4ull); // yg0^T
            st->mg_b6 = new_pvs_sh((uint64_t)G * G * 4ull); // yb0^T
            st->mg_b7 = new_pvs_sh((uint64_t)G * G * 4ull); // yg1^T
            st->mg_b8 = new_pvs_sh((uint64_t)G * G * 4ull); // yb1^T
            st->mg_b9 = new_pvs_sh((uint64_t)bg * 4ull);    // pm
            st->mg_b10 = new_pvs_sh((uint64_t)bg * 4ull);   // d0
            st->mg_b11 = new_pvs_sh((uint64_t)bg * 4ull);   // w0
            id<MTLBuffer> mg_tf = new_pvs_sh((uint64_t)B * 4ull);
            id<MTLBuffer> mg_tc = new_pvs_sh((uint64_t)B * 4ull);
            st->mg_o0 = new_pvs_sh((uint64_t)bg * 4ull);
            st->mg_o1 = new_pvs_sh((uint64_t)bg * 4ull);
            st->mg_o2 = new_pvs_sh((uint64_t)B * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 || !st->mg_b4 ||
                !st->mg_b5 || !st->mg_b6 || !st->mg_b7 || !st->mg_b8 || !st->mg_b9 ||
                !st->mg_b10 || !st->mg_b11 || !mg_tf || !mg_tc || !st->mg_o0 ||
                !st->mg_o1 || !st->mg_o2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            float *invm = (float *)st->mg_b0.contents;
            float *dynm = (float *)st->mg_b3.contents;
            float *mw = (float *)st->mg_b4.contents;
            for (uint32_t i = 0u; i < G; i++) {
                const int inf = (st->b_gf[i] & BM_POWER_GEN_INFINITE) != 0u;
                invm[i] = 1.0f / st->b_mi[i];
                dynm[i] = inf ? 0.0f : 1.0f;
                // When an infinite bus is present (index G-1), COI = delta[inf_idx]
                mw[i] = (i == G - 1u) ? 1.0f : 0.0f;
            }
            (void)m_tot;
            memcpy(st->mg_b1.contents, st->b_di, (size_t)G * 4u);
            memcpy(st->mg_b2.contents, st->b_em, (size_t)G * 4u);
            // Transpose bank 0 & bank 1 into mg_b5..mg_b8
            float *yg0t = (float *)st->mg_b5.contents, *yb0t = (float *)st->mg_b6.contents;
            float *yg1t = (float *)st->mg_b7.contents, *yb1t = (float *)st->mg_b8.contents;
            for (uint32_t i = 0u; i < G; i++) {
                for (uint32_t j = 0u; j < G; j++) {
                    yg0t[(size_t)j * G + i] = st->b_ygb[(size_t)i * G + j];
                    yb0t[(size_t)j * G + i] = st->b_ybb[(size_t)i * G + j];
                    yg1t[(size_t)j * G + i] = st->b_ygb[(size_t)G * G + (size_t)i * G + j];
                    yb1t[(size_t)j * G + i] = st->b_ybb[(size_t)G * G + (size_t)i * G + j];
                }
            }
            memcpy(st->mg_b9.contents, st->b_pm, bg * 4u);
            memcpy(st->mg_b10.contents, st->b_d0, bg * 4u);
            memcpy(st->mg_b11.contents, st->b_w0, bg * 4u);
            memcpy(mg_tf.contents, st->b_tf, (size_t)B * 4u);
            memcpy(mg_tc.contents, st->b_tc, (size_t)B * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_swing_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_swing_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@1, @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@1, @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@1, @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@1, @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@1, @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(G), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@(G), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b7 shape:@[@(G), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b8 shape:@[@(G), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b9 shape:@[@(B), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b10 shape:@[@(B), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b11 shape:@[@(B), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:mg_tf shape:@[@(B), @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:mg_tc shape:@[@(B), @1] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(B), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(B), @(G)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(B)] dataType:MPSDataTypeFloat32],
            ];
            pvs_compile_mpsg_execs(st);

            bytes = (double)bg * 24.0 + (double)kgg * 8.0;
            flops = (double)B * (double)T * 4.0 * (8.0 * (double)G * (double)G + 32.0 * (double)G);
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_VFORCE_GCD10;
            cands[ncands++] = PC_MPSG_EX_L1;
            cands[ncands++] = PC_MPSG_EX_L1_EV;
            cands[ncands++] = PC_MPSG_EX_L0;
            cands[ncands++] = PC_MPSG_EX_L0_EV;
            cands[ncands++] = PC_MPSG_L1;
            cands[ncands++] = PC_MPSG_L1_EV;
            cands[ncands++] = PC_MPSG_L0;
            cands[ncands++] = PC_MPSG_L0_EV;

        } else { // PVS_SC
            const uint32_t N = (uint32_t)request->dims[0];
            if (N < 2u || N > BM_POWER_MAX_SC_BUSES) {
                snprintf(message, message_size, "short_circuit N out of range");
                return BM_ERR_RANGE;
            }
            const uint64_t nn = (uint64_t)N * N;
            const uint64_t est = nn * 72ull + (uint64_t)N * 256ull;
            if (est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "short_circuit memory exceeds 6 GiB");
                return BM_ERR_RANGE;
            }
            st->d_sc = (bm_power_sc_desc){N, BM_POWER_FAULT_BOTH, 0.85f, 0u};
            st->b_z0r = (float *)malloc((size_t)nn * 4u);
            st->b_z0i = (float *)malloc((size_t)nn * 4u);
            st->b_z1r = (float *)malloc((size_t)nn * 4u);
            st->b_z1i = (float *)malloc((size_t)nn * 4u);
            st->b_z2r = (float *)malloc((size_t)nn * 4u);
            st->b_z2i = (float *)malloc((size_t)nn * 4u);
            st->b_vpr = (float *)malloc((size_t)N * 4u);
            st->b_vpi = (float *)malloc((size_t)N * 4u);
            st->b_zfr = (float *)malloc((size_t)N * 4u);
            st->b_zfi = (float *)malloc((size_t)N * 4u);
            st->b_i3r = (float *)malloc((size_t)N * 4u);
            st->b_i3i = (float *)malloc((size_t)N * 4u);
            st->b_i3m = (float *)malloc((size_t)N * 4u);
            st->b_isr = (float *)malloc((size_t)N * 4u);
            st->b_isi = (float *)malloc((size_t)N * 4u);
            st->b_ism = (float *)malloc((size_t)N * 4u);
            st->b_vm3 = (float *)malloc((size_t)N * 4u);
            st->b_s3  = (uint32_t *)malloc((size_t)N * 4u);
            st->b_vms = (float *)malloc((size_t)N * 4u);
            st->b_ss  = (uint32_t *)malloc((size_t)N * 4u);
            st->w0 = (float *)malloc((size_t)PVS_PARTS * 6u * N * 4u);
            st->w1 = (float *)malloc((size_t)PVS_PARTS * 6u * N * 4u);
            if (!st->b_z0r || !st->b_z0i || !st->b_z1r || !st->b_z1i || !st->b_z2r ||
                !st->b_z2i || !st->b_vpr || !st->b_vpi || !st->b_zfr || !st->b_zfi ||
                !st->b_i3r || !st->b_i3i || !st->b_i3m || !st->b_isr || !st->b_isi ||
                !st->b_ism || !st->b_vm3 || !st->b_s3 || !st->b_vms || !st->b_ss ||
                !st->w0 || !st->w1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Synthesize realistic physically well-conditioned symmetric Z0, Z1, Z2 matrices
            for (uint32_t i = 0u; i < N; i++) {
                const double ang = -0.12 + 0.24 * pvs_u01(&seed);
                const double vm = 0.97 + 0.06 * pvs_u01(&seed);
                st->b_vpr[i] = (float)(vm * cos(ang));
                st->b_vpi[i] = (float)(vm * sin(ang));
                st->b_zfr[i] = (float)(0.005 + 0.015 * pvs_u01(&seed));
                st->b_zfi[i] = (float)(0.002 + 0.008 * pvs_u01(&seed));
                for (uint32_t j = i; j < N; j++) {
                    const uint32_t d = j - i;
                    const float dec = (d == 0u) ? 1.0f : (0.35f / (1.0f + 0.15f * (float)d));
                    const float r1 = (float)(0.015 + 0.025 * pvs_u01(&seed)) * dec;
                    const float x1 = (float)(0.10 + 0.10 * pvs_u01(&seed)) * dec;
                    st->b_z1r[(size_t)i * N + j] = st->b_z1r[(size_t)j * N + i] = r1;
                    st->b_z1i[(size_t)i * N + j] = st->b_z1i[(size_t)j * N + i] = x1;
                    st->b_z0r[(size_t)i * N + j] = st->b_z0r[(size_t)j * N + i] = 1.9f * r1;
                    st->b_z0i[(size_t)i * N + j] = st->b_z0i[(size_t)j * N + i] = 2.2f * x1;
                    st->b_z2r[(size_t)i * N + j] = st->b_z2r[(size_t)j * N + i] = 1.05f * r1;
                    st->b_z2i[(size_t)i * N + j] = st->b_z2i[(size_t)j * N + i] = 0.96f * x1;
                }
            }

            st->m_z0r = new_pvs_sh(nn * 4ull);
            st->m_z0i = new_pvs_sh(nn * 4ull);
            st->m_z1r = new_pvs_sh(nn * 4ull);
            st->m_z1i = new_pvs_sh(nn * 4ull);
            st->m_z2r = new_pvs_sh(nn * 4ull);
            st->m_z2i = new_pvs_sh(nn * 4ull);
            st->m_vpr = new_pvs_sh((uint64_t)N * 4ull);
            st->m_vpi = new_pvs_sh((uint64_t)N * 4ull);
            st->m_zfr = new_pvs_sh((uint64_t)N * 4ull);
            st->m_zfi = new_pvs_sh((uint64_t)N * 4ull);
            st->m_i3r_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_i3i_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_i3m_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_isr_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_isi_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_ism_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_vm3_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_s3_o  = new_pvs_sh((uint64_t)N * 4ull);
            st->m_vms_o = new_pvs_sh((uint64_t)N * 4ull);
            st->m_ss_o  = new_pvs_sh((uint64_t)N * 4ull);
            if (!st->m_z0r || !st->m_z0i || !st->m_z1r || !st->m_z1i || !st->m_z2r ||
                !st->m_z2i || !st->m_vpr || !st->m_vpi || !st->m_zfr || !st->m_zfi ||
                !st->m_i3r_o || !st->m_i3i_o || !st->m_i3m_o || !st->m_isr_o ||
                !st->m_isi_o || !st->m_ism_o || !st->m_vm3_o || !st->m_s3_o ||
                !st->m_vms_o || !st->m_ss_o) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_z0r.contents, st->b_z0r, (size_t)nn * 4u);
            memcpy(st->m_z0i.contents, st->b_z0i, (size_t)nn * 4u);
            memcpy(st->m_z1r.contents, st->b_z1r, (size_t)nn * 4u);
            memcpy(st->m_z1i.contents, st->b_z1i, (size_t)nn * 4u);
            memcpy(st->m_z2r.contents, st->b_z2r, (size_t)nn * 4u);
            memcpy(st->m_z2i.contents, st->b_z2i, (size_t)nn * 4u);
            memcpy(st->m_vpr.contents, st->b_vpr, (size_t)N * 4u);
            memcpy(st->m_vpi.contents, st->b_vpi, (size_t)N * 4u);
            memcpy(st->m_zfr.contents, st->b_zfr, (size_t)N * 4u);
            memcpy(st->m_zfi.contents, st->b_zfi, (size_t)N * 4u);

            base_sc_run_gcd(st);
            ref0 = (float *)malloc((size_t)N * 4u);
            ref1 = (float *)malloc((size_t)N * 4u);
            ref2 = (float *)malloc((size_t)N * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(ref0, st->b_i3m, (size_t)N * 4u);
            memcpy(ref1, st->b_ism, (size_t)N * 4u);
            memcpy(ref2, st->b_vm3, (size_t)N * 4u);

            // Separate MPSGraph buffers (independent copy from ours)
            st->mg_b0 = new_pvs_sh(nn * 4ull);
            st->mg_b1 = new_pvs_sh(nn * 4ull);
            st->mg_b2 = new_pvs_sh(nn * 4ull);
            st->mg_b3 = new_pvs_sh(nn * 4ull);
            st->mg_b4 = new_pvs_sh(nn * 4ull);
            st->mg_b5 = new_pvs_sh(nn * 4ull);
            st->mg_b6 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_b7 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_b8 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_b9 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o0 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o1 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o2 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o3 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o4 = new_pvs_sh((uint64_t)N * 4ull);
            st->mg_o5 = new_pvs_sh((uint64_t)N * 4ull);
            if (!st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 || !st->mg_b4 ||
                !st->mg_b5 || !st->mg_b6 || !st->mg_b7 || !st->mg_b8 || !st->mg_b9 ||
                !st->mg_o0 || !st->mg_o1 || !st->mg_o2 || !st->mg_o3 || !st->mg_o4 ||
                !st->mg_o5) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->mg_b0.contents, st->b_z0r, (size_t)nn * 4u);
            memcpy(st->mg_b1.contents, st->b_z0i, (size_t)nn * 4u);
            memcpy(st->mg_b2.contents, st->b_z1r, (size_t)nn * 4u);
            memcpy(st->mg_b3.contents, st->b_z1i, (size_t)nn * 4u);
            memcpy(st->mg_b4.contents, st->b_z2r, (size_t)nn * 4u);
            memcpy(st->mg_b5.contents, st->b_z2i, (size_t)nn * 4u);
            memcpy(st->mg_b6.contents, st->b_vpr, (size_t)N * 4u);
            memcpy(st->mg_b7.contents, st->b_vpi, (size_t)N * 4u);
            memcpy(st->mg_b8.contents, st->b_zfr, (size_t)N * 4u);
            memcpy(st->mg_b9.contents, st->b_zfi, (size_t)N * 4u);

            st->mg_dev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
            st->mg_l1 = [[MPSGraph alloc] init];
            st->mg_l0 = [[MPSGraph alloc] init];
            build_sc_mpsgraph(st, st->mg_l1, &st->mg_ins_l1, &st->mg_outs_l1);
            build_sc_mpsgraph(st, st->mg_l0, &st->mg_ins_l0, &st->mg_outs_l0);
            st->mg_td_ins = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b4 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b5 shape:@[@(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b6 shape:@[@1, @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b7 shape:@[@1, @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b8 shape:@[@(N), @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b9 shape:@[@(N), @1] dataType:MPSDataTypeFloat32],
            ];
            st->mg_td_outs = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o0 shape:@[@(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o1 shape:@[@(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o2 shape:@[@(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o3 shape:@[@(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o4 shape:@[@(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_o5 shape:@[@(N)] dataType:MPSDataTypeFloat32],
            ];
            pvs_compile_mpsg_execs(st);

            bytes = (double)nn * 24.0 + (double)N * 56.0;
            flops = (double)nn * 64.0;
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_CGEMM;
            cands[ncands++] = PC_MPSG_EX_L1;
            cands[ncands++] = PC_MPSG_EX_L1_EV;
            cands[ncands++] = PC_MPSG_EX_L0;
            cands[ncands++] = PC_MPSG_EX_L0_EV;
            cands[ncands++] = PC_MPSG_L1;
            cands[ncands++] = PC_MPSG_L1_EV;
            cands[ncands++] = PC_MPSG_L0;
            cands[ncands++] = PC_MPSG_L0_EV;
        }

        // Settle adaptive HETERO split & verify ours
        for (int i = 0; i < PVS_SETTLE_CALLS; i++) {
            ms = run_ours_once(st);
            if (ms != BM_OK) {
                snprintf(message, message_size, "ours failed with status %d", (int)ms);
                free(ref0); free(ref1); free(ref2); free(uref0);
                return ms;
            }
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, PC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, PC_GCD10, ref0, ref1, ref2, uref0,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every baseline candidate, check 100% outputs, pick fastest via shown_4g(med)
        pvs_cand best_cand = cands[0];
        double best_ns = DBL_MAX;
        int any_ok = 0;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const pvs_cand c = cands[ci];
            bm_status cs = run_base_cand(st, c);
            char cmsg[160] = {0};
            int ok = (cs == BM_OK) &&
                     verify_side(st, VS_BASE, c, ref0, ref1, ref2, uref0,
                                 cmsg, sizeof cmsg);
            if (!ok) {
                add_trial_str(pair->trials, sizeof pair->trials,
                              pvs_cand_name(c), 0.0, 0);
                continue;
            }
            const uint64_t tw = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw < PVS_TRIAL_WARM_NS) {
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            }
            double ts[PVS_TRIAL_SAMPLES];
            for (int s = 0; s < PVS_TRIAL_SAMPLES && ok; s++) {
                const uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
                ts[s] = (double)(bm_cpu_now_ns() - t0);
            }
            if (!ok) {
                add_trial_str(pair->trials, sizeof pair->trials,
                              pvs_cand_name(c), 0.0, 0);
                continue;
            }
            const double med = pvs_median_d(ts, PVS_TRIAL_SAMPLES);
            add_trial_str(pair->trials, sizeof pair->trials,
                          pvs_cand_name(c), med, 1);
            const double shown = pvs_shown_4g(med);
            if (shown < best_ns) {
                best_ns = shown;
                best_cand = c;
                any_ok = 1;
            }
        }

        st->base_cand = best_cand;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(best_cand));
        if (any_ok) {
            (void)run_base_cand(st, best_cand);
            if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, best_cand);
            pair->check_pass[VS_BASE] =
                verify_side(st, VS_BASE, best_cand, ref0, ref1, ref2, uref0,
                            pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        } else {
            pair->check_pass[VS_BASE] = 0;
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "no passing base candidate");
        }

        free(ref0); free(ref1); free(ref2); free(uref0);

        pair->state = (__bridge_retained void *)st;
        pair->sample = power_vs_sample;
        pair->release = power_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
