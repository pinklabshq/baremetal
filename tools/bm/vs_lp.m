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

#include <baremetal/lp.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define LV_TRIAL_SAMPLES 5
#define LV_TRIAL_WARM_NS 8000000ull
#define LV_SPIN_TIMEOUT_NS 60000000000ull
#define LV_GCD_PARTS 10u
#define LV_MAX_MEM_BYTES ((size_t)6u << 30)
#define LV_INV_SQRT2 0.70710678118654752440f

typedef enum lv_case {
    LV_CONE_HETERO = 0,
    LV_EQUIL_GPU = 1,
    LV_PDLP_GPU = 2,
    LV_QP_GPU = 3,
    LV_SOCP_GPU = 4,
    LV_BATCH_PDLP_HETERO = 5,
} lv_case;

typedef enum lv_cand_kind {
    LV_CAND_GCD10 = 0,
    LV_CAND_VFORCE_GCD10 = 1,
    LV_CAND_ACC_SPARSE = 2,
    LV_CAND_MPSG = 3,
} lv_cand_kind;

static id<MTLDevice> g_lv_dev;
static id<MTLCommandQueue> g_lv_queue;
static id<MTLSharedEvent> g_lv_ev;
static uint64_t g_lv_sig;

static bm_status open_lv_metal(char *msg, size_t msz)
{
    if (g_lv_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(msg, msz, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(msg, msz, "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_lv_dev = dev;
    g_lv_queue = q;
    g_lv_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_u01(uint64_t *s)
{
    return (float)((splitmix64(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

static float rand_sym(uint64_t *s) { return rand_u01(s) * 2.0f - 1.0f; }

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static id<MTLBuffer> lv_shared_buf(size_t bytes)
{
    return [g_lv_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                 options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_lv(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_lv_sig;
        [cb encodeSignalEvent:g_lv_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_lv_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > LV_SPIN_TIMEOUT_NS) {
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

@interface BMVsLpCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) lv_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSDictionary *feeds;
@property(nonatomic, strong) NSDictionary *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BMVsLpCand
@end

typedef struct lv_state {
    lv_case which;
    bm_gpu_lp *ours_ctx;

    // Dimensions & descriptors
    uint32_t m, n, nnz, p_nnz, n_batch, n_iters, deg;
    bm_lp_cone_desc cone_desc;
    bm_lp_equilibrate_desc equil_desc;
    bm_lp_pdlp_desc pdlp_desc;
    bm_lp_qp_desc qp_desc;
    bm_lp_socp_desc socp_desc;

    // Metal buffers for VS_BASE (0) and VS_OURS (1)
    id<MTLBuffer> a_rp[2], a_ci[2], a_v[2];
    id<MTLBuffer> at_rp[2], at_ci[2], at_v[2];
    id<MTLBuffer> p_rp[2], p_ci[2], p_v[2];
    id<MTLBuffer> vec_c[2], vec_b[2];
    id<MTLBuffer> lc[2], uc[2], lx[2], ux[2];
    id<MTLBuffer> ct[2], co[2];
    id<MTLBuffer> out0[2], out1[2], out2[2];

    // Accelerate Sparse Solvers matrices (CSC view of A and P for VS_BASE)
    long *acc_a_cols;
    int *acc_a_rows;
    SparseMatrix_Float acc_a;
    int has_acc_a;
    long *acc_p_cols;
    int *acc_p_rows;
    SparseMatrix_Float acc_p;
    int has_acc_p;

    // Pre-allocated zero-malloc CPU/GCD workspaces for VS_BASE
    float *ws_base;
    size_t ws_base_floats;
    float *diag_p;
    float *diag_aa;
    float init_spec_norm;

    // MPSGraph auxiliary buffers (equil col_idx as int32)
    id<MTLBuffer> mg_ci_i32;

    NSMutableArray<BMVsLpCand *> *cands;
    BMVsLpCand *winner;
} lv_state;

static void lv_release(void *p)
{
    if (p == NULL) return;
    @autoreleasepool {
        lv_state *st = (lv_state *)p;
        bm_gpu_lp_free(st->ours_ctx);
        free(st->acc_a_cols);
        free(st->acc_a_rows);
        free(st->acc_p_cols);
        free(st->acc_p_rows);
        free(st->ws_base);
        free(st->diag_p);
        free(st->diag_aa);
        for (int s = 0; s < 2; s++) {
            st->a_rp[s] = nil;
            st->a_ci[s] = nil;
            st->a_v[s] = nil;
            st->at_rp[s] = nil;
            st->at_ci[s] = nil;
            st->at_v[s] = nil;
            st->p_rp[s] = nil;
            st->p_ci[s] = nil;
            st->p_v[s] = nil;
            st->vec_c[s] = nil;
            st->vec_b[s] = nil;
            st->lc[s] = nil;
            st->uc[s] = nil;
            st->lx[s] = nil;
            st->ux[s] = nil;
            st->ct[s] = nil;
            st->co[s] = nil;
            st->out0[s] = nil;
            st->out1[s] = nil;
            st->out2[s] = nil;
        }
        st->mg_ci_i32 = nil;
        st->cands = nil;
        st->winner = nil;
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Reference & KKT verification helpers (pure double)
// ---------------------------------------------------------------------------

static int check_finite_f32(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static void proj_one_f32(uint32_t ct, uint32_t d, const float *z, float *x)
{
    if (ct == BM_LP_CONE_ZERO) {
        memset(x, 0, (size_t)d * sizeof(float));
    } else if (ct == BM_LP_CONE_FREE) {
        memcpy(x, z, (size_t)d * sizeof(float));
    } else if (ct == BM_LP_CONE_NONNEG) {
        for (uint32_t k = 0u; k < d; k++) x[k] = z[k] > 0.0f ? z[k] : 0.0f;
    } else if (ct == BM_LP_CONE_SOC) {
        float t = z[0];
        if (d == 1u) {
            x[0] = t > 0.0f ? t : 0.0f;
            return;
        }
        float sq = 0.0f;
        for (uint32_t k = 1u; k < d; k++) sq += z[k] * z[k];
        float s = sqrtf(sq);
        if (s <= t) {
            memcpy(x, z, (size_t)d * sizeof(float));
        } else if (s <= -t) {
            memset(x, 0, (size_t)d * sizeof(float));
        } else {
            float al = 0.5f * (1.0f + t / s);
            float t0 = 0.5f * (t + s);
            x[0] = t0 > 0.0f ? t0 : 0.0f;
            for (uint32_t k = 1u; k < d; k++) x[k] = z[k] * al;
        }
    } else if (ct == BM_LP_CONE_RSOC) {
        float u = z[0], v = z[1];
        float sq = 0.0f;
        for (uint32_t k = 2u; k < d; k++) sq += z[k] * z[k];
        float td = (u + v) * LV_INV_SQRT2;
        float v0 = (u - v) * LV_INV_SQRT2;
        float s = sqrtf(v0 * v0 + sq);
        if (s <= td) {
            memcpy(x, z, (size_t)d * sizeof(float));
        } else if (s <= -td) {
            memset(x, 0, (size_t)d * sizeof(float));
        } else {
            float al = 0.5f * (1.0f + td / s);
            float tp = 0.5f * (td + s);
            float v0p = al * v0;
            float uo = (tp + v0p) * LV_INV_SQRT2;
            float vo = (tp - v0p) * LV_INV_SQRT2;
            x[0] = uo > 0.0f ? uo : 0.0f;
            x[1] = vo > 0.0f ? vo : 0.0f;
            for (uint32_t k = 2u; k < d; k++) x[k] = z[k] * al;
        }
    }
}

static void ref_cone_f64(const bm_lp_cone_desc *d, const uint32_t *ct,
                         const uint32_t *co, const float *z, float *x)
{
    const double is2 = 0.70710678118654752440;
    for (uint32_t c = 0u; c < d->n_cones; c++) {
        uint32_t a = d->uniform_dim > 0u ? c * d->uniform_dim : co[c];
        uint32_t dim = d->uniform_dim > 0u ? d->uniform_dim : (co[c + 1u] - a);
        uint32_t t = d->uniform_dim > 0u ? (uint32_t)d->uniform_type : ct[c];
        const float *zc = z + a;
        float *xc = x + a;
        if (t == BM_LP_CONE_ZERO) {
            memset(xc, 0, (size_t)dim * sizeof(float));
        } else if (t == BM_LP_CONE_FREE) {
            memcpy(xc, zc, (size_t)dim * sizeof(float));
        } else if (t == BM_LP_CONE_NONNEG) {
            for (uint32_t k = 0u; k < dim; k++) xc[k] = zc[k] > 0.0f ? zc[k] : 0.0f;
        } else if (t == BM_LP_CONE_SOC) {
            double t0 = (double)zc[0], sq = 0.0;
            for (uint32_t k = 1u; k < dim; k++) sq += (double)zc[k] * (double)zc[k];
            double s = sqrt(sq);
            if (s <= t0) memcpy(xc, zc, (size_t)dim * sizeof(float));
            else if (s <= -t0) memset(xc, 0, (size_t)dim * sizeof(float));
            else {
                double al = 0.5 * (1.0 + t0 / s);
                double tp = 0.5 * (t0 + s);
                xc[0] = (float)(tp > 0.0 ? tp : 0.0);
                for (uint32_t k = 1u; k < dim; k++) xc[k] = (float)((double)zc[k] * al);
            }
        } else if (t == BM_LP_CONE_RSOC) {
            double u = (double)zc[0], v = (double)zc[1], sq = 0.0;
            for (uint32_t k = 2u; k < dim; k++) sq += (double)zc[k] * (double)zc[k];
            double td = (u + v) * is2, v0 = (u - v) * is2;
            double s = sqrt(v0 * v0 + sq);
            if (s <= td) memcpy(xc, zc, (size_t)dim * sizeof(float));
            else if (s <= -td) memset(xc, 0, (size_t)dim * sizeof(float));
            else {
                double al = 0.5 * (1.0 + td / s), tp = 0.5 * (td + s), v0p = al * v0;
                double uo = (tp + v0p) * is2, vo = (tp - v0p) * is2;
                xc[0] = (float)(uo > 0.0 ? uo : 0.0);
                xc[1] = (float)(vo > 0.0 ? vo : 0.0);
                for (uint32_t k = 2u; k < dim; k++) xc[k] = (float)((double)zc[k] * al);
            }
        }
    }
}

static void ref_equil_f64(uint32_t m, uint32_t n, uint32_t nnz,
                          const uint32_t *rp, const uint32_t *ci,
                          const float *val, uint32_t ruiz_iters,
                          uint32_t pc, float *dr_o, float *dc_o, float *as_o)
{
    double *dr = (double *)malloc(m * sizeof(double));
    double *dc = (double *)malloc(n * sizeof(double));
    double *rn = (double *)malloc(m * sizeof(double));
    double *cn = (double *)malloc(n * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) dr[i] = 1.0;
    for (uint32_t j = 0u; j < n; j++) dc[j] = 1.0;
    for (uint32_t k = 0u; k < ruiz_iters; k++) {
        memset(cn, 0, n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            double rm = 0.0;
            for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
                double v = fabs(dr[i] * (double)val[p] * dc[ci[p]]);
                if (v > rm) rm = v;
                if (v > cn[ci[p]]) cn[ci[p]] = v;
            }
            rn[i] = rm;
        }
        for (uint32_t i = 0u; i < m; i++) {
            if (rn[i] > 1e-6) {
                double v = dr[i] / sqrt(rn[i]);
                dr[i] = v < 1e-8 ? 1e-8 : (v > 1e8 ? 1e8 : v);
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            if (cn[j] > 1e-6) {
                double v = dc[j] / sqrt(cn[j]);
                dc[j] = v < 1e-8 ? 1e-8 : (v > 1e8 ? 1e8 : v);
            }
        }
    }
    if (pc) {
        memset(cn, 0, n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            double rs = 0.0;
            for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
                double v = fabs(dr[i] * (double)val[p] * dc[ci[p]]);
                rs += v;
                cn[ci[p]] += v;
            }
            rn[i] = rs;
        }
        for (uint32_t i = 0u; i < m; i++) {
            if (rn[i] > 1e-6) {
                double v = dr[i] / sqrt(rn[i]);
                dr[i] = v < 1e-8 ? 1e-8 : (v > 1e8 ? 1e8 : v);
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            if (cn[j] > 1e-6) {
                double v = dc[j] / sqrt(cn[j]);
                dc[j] = v < 1e-8 ? 1e-8 : (v > 1e8 ? 1e8 : v);
            }
        }
    }
    for (uint32_t i = 0u; i < m; i++) dr_o[i] = (float)dr[i];
    for (uint32_t j = 0u; j < n; j++) dc_o[j] = (float)dc[j];
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
            as_o[p] = (float)(dr[i] * (double)val[p] * dc[ci[p]]);
        }
    }
    (void)nnz;
    free(dr);
    free(dc);
    free(rn);
    free(cn);
}

static void eval_lp_kkt_f64(uint32_t m, uint32_t n, const uint32_t *rp,
                            const uint32_t *ci, const float *val,
                            const float *c, const float *lc, const float *uc,
                            const float *lx, const float *ux, const float *x,
                            const float *y, double *rp_o, double *rd_o,
                            double *rg_o)
{
    double *aty = (double *)calloc(n, sizeof(double));
    if (aty == NULL) {
        *rp_o = INFINITY;
        *rd_o = INFINITY;
        *rg_o = INFINITY;
        return;
    }
    double bi = 0.0, ci_m = 0.0, rpm = 0.0, hc = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
            ax += (double)val[p] * (double)x[ci[p]];
            aty[ci[p]] += (double)val[p] * (double)y[i];
        }
        double li = (double)lc[i], ui = (double)uc[i];
        double br = fabs(li) > fabs(ui) ? li : ui;
        if (fabs(br) > bi) bi = fabs(br);
        if (ax < li && li - ax > rpm) rpm = li - ax;
        if (ax > ui && ax - ui > rpm) rpm = ax - ui;
        if ((double)y[i] > 0.0) hc += li * (double)y[i];
        if ((double)y[i] < 0.0) hc += ui * (double)y[i];
    }
    double po = 0.0, hx = 0.0, rdm = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double cj = (double)c[j];
        if (fabs(cj) > ci_m) ci_m = fabs(cj);
        po += cj * (double)x[j];
        double r = cj - aty[j];
        double lxj = (double)lx[j], uxj = (double)ux[j];
        double lam = r;
        if (fabs(r - lam) > rdm) rdm = fabs(r - lam);
        if (lam > 0.0) hx += lxj * lam;
        if (lam < 0.0) hx += uxj * lam;
    }
    double dobj = hc + hx;
    *rp_o = rpm / (1.0 + bi);
    *rd_o = rdm / (1.0 + ci_m);
    *rg_o = fabs(po - dobj) / (1.0 + fabs(po) + fabs(dobj));
    free(aty);
}

static void eval_qp_kkt_f64(uint32_t m, uint32_t n, const uint32_t *prp,
                            const uint32_t *pci, const float *pv,
                            const uint32_t *arp, const uint32_t *aci,
                            const float *av, const float *q, const float *x,
                            const float *z, const float *y, double *rp_o,
                            double *rd_o, double *cs_o)
{
    double *aty = (double *)calloc(n, sizeof(double));
    if (aty == NULL) {
        *rp_o = INFINITY;
        *rd_o = INFINITY;
        *cs_o = INFINITY;
        return;
    }
    double rp = 0.0, yax = 0.0, yz = 0.0, psc = 1.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t p = arp[i]; p < arp[i + 1u]; p++) {
            ax += (double)av[p] * (double)x[aci[p]];
            aty[aci[p]] += (double)av[p] * (double)y[i];
        }
        double d = fabs(ax - (double)z[i]);
        if (d > rp) rp = d;
        if (fabs(ax) > psc) psc = fabs(ax);
        if (fabs((double)z[i]) > psc) psc = fabs((double)z[i]);
        yax += (double)y[i] * ax;
        yz += (double)y[i] * (double)z[i];
    }
    double rd = 0.0, dsc = 1.0;
    for (uint32_t j = 0u; j < n; j++) {
        double px = 0.0;
        for (uint32_t p = prp[j]; p < prp[j + 1u]; p++) {
            px += (double)pv[p] * (double)x[pci[p]];
        }
        double g = fabs(px + (double)q[j] + aty[j]);
        if (g > rd) rd = g;
        if (fabs(px) > dsc) dsc = fabs(px);
        if (fabs((double)q[j]) > dsc) dsc = fabs((double)q[j]);
        if (fabs(aty[j]) > dsc) dsc = fabs(aty[j]);
    }
    *rp_o = rp / psc;
    *rd_o = rd / dsc;
    *cs_o = fabs(yax - yz) / (1.0 + fabs(yax) + fabs(yz));
    free(aty);
}

static void eval_socp_kkt_f64(uint32_t m, uint32_t n, uint32_t nc,
                              const uint32_t *rp, const uint32_t *ci,
                              const float *av, const float *c, const float *b,
                              const uint32_t *ct, const uint32_t *co,
                              const float *x, const float *s, const float *y,
                              double *rp_o, double *rd_o, double *rg_o)
{
    double *aty = (double *)calloc(n, sizeof(double));
    if (aty == NULL) {
        *rp_o = INFINITY;
        *rd_o = INFINITY;
        *rg_o = INFINITY;
        return;
    }
    double bi = 0.0, ci_m = 0.0, rpm = 0.0, dobj = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
            ax += (double)av[p] * (double)x[ci[p]];
            aty[ci[p]] += (double)av[p] * (double)y[i];
        }
        double d = fabs(ax + (double)s[i] - (double)b[i]);
        if (d > rpm) rpm = d;
        if (fabs((double)b[i]) > bi) bi = fabs((double)b[i]);
        dobj -= (double)b[i] * (double)y[i];
    }
    double po = 0.0, rdm = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        if (fabs((double)c[j]) > ci_m) ci_m = fabs((double)c[j]);
        po += (double)c[j] * (double)x[j];
        double r = fabs(aty[j] + (double)c[j]);
        if (r > rdm) rdm = r;
    }
    (void)nc;
    (void)ct;
    (void)co;
    *rp_o = rpm / (1.0 + bi);
    *rd_o = rdm / (1.0 + ci_m);
    *rg_o = fabs(po - dobj) / (1.0 + fabs(po) + fabs(dobj));
    free(aty);
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (exL1/exL0/L1/L0 + .ev)
// ---------------------------------------------------------------------------

static BMVsLpCand *build_mpsg_cand(NSString *name, int use_exec, int use_event,
                                   MPSGraphOptimization opt, MPSGraph *g,
                                   NSDictionary *feeds, NSDictionary *results)
{
    BMVsLpCand *cand = [BMVsLpCand new];
    cand.name = name;
    cand.kind = LV_CAND_MPSG;
    cand.useExec = use_exec;
    cand.useEvent = use_event;
    cand.graph = g;
    cand.feeds = feeds;
    cand.results = results;

    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_lv_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:results.allKeys
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) return nil;
        NSMutableArray *ins = [NSMutableArray new];
        NSMutableArray *outs = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *td = feeds[t];
            if (td == nil) return nil;
            [ins addObject:td];
        }
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *td = results[t];
            if (td == nil) return nil;
            [outs addObject:td];
        }
        cand.exec = exec;
        cand.execIn = ins;
        cand.execOut = outs;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_cone_rsoc(lv_state *st)
{
    if (st->cone_desc.uniform_dim != 8u ||
        st->cone_desc.uniform_type != BM_LP_CONE_RSOC) {
        return;
    }
    const uint32_t nc = st->cone_desc.n_cones;
    NSArray<NSNumber *> *shape = @[ @(nc), @8 ];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *z =
        [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:@"z"];

    MPSGraphTensor *u = [g sliceTensor:z dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *v = [g sliceTensor:z dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *w = [g sliceTensor:z dimension:1 start:2 length:6 name:nil];

    MPSGraphTensor *is2 =
        [g constantWithScalar:(double)LV_INV_SQRT2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *half =
        [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one =
        [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps =
        [g constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *td = [g multiplicationWithPrimaryTensor:
                                [g additionWithPrimaryTensor:u
                                             secondaryTensor:v
                                                        name:nil]
                                            secondaryTensor:is2
                                                       name:nil];
    MPSGraphTensor *v0 = [g multiplicationWithPrimaryTensor:
                                [g subtractionWithPrimaryTensor:u
                                                secondaryTensor:v
                                                           name:nil]
                                            secondaryTensor:is2
                                                       name:nil];
    MPSGraphTensor *w2 = [g reductionSumWithTensor:[g squareWithTensor:w name:nil]
                                              axis:1
                                              name:nil];
    MPSGraphTensor *s =
        [g squareRootWithTensor:[g additionWithPrimaryTensor:
                                       [g squareWithTensor:v0 name:nil]
                                             secondaryTensor:w2
                                                        name:nil]
                           name:nil];
    MPSGraphTensor *s_safe =
        [g maximumWithPrimaryTensor:s secondaryTensor:eps name:nil];
    MPSGraphTensor *al = [g multiplicationWithPrimaryTensor:half
                                            secondaryTensor:
                                                [g additionWithPrimaryTensor:one
                                                             secondaryTensor:
                                                                 [g divisionWithPrimaryTensor:td
                                                                              secondaryTensor:s_safe
                                                                                         name:nil]
                                                                        name:nil]
                                                       name:nil];
    MPSGraphTensor *tp = [g multiplicationWithPrimaryTensor:half
                                            secondaryTensor:
                                                [g additionWithPrimaryTensor:td
                                                             secondaryTensor:s
                                                                        name:nil]
                                                       name:nil];
    MPSGraphTensor *v0p =
        [g multiplicationWithPrimaryTensor:al secondaryTensor:v0 name:nil];
    MPSGraphTensor *uo =
        [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:
                                           [g additionWithPrimaryTensor:tp
                                                        secondaryTensor:v0p
                                                                   name:nil]
                                                       secondaryTensor:is2
                                                                  name:nil]
                    secondaryTensor:zero
                               name:nil];
    MPSGraphTensor *vo =
        [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:
                                           [g subtractionWithPrimaryTensor:tp
                                                           secondaryTensor:v0p
                                                                      name:nil]
                                                       secondaryTensor:is2
                                                                  name:nil]
                    secondaryTensor:zero
                               name:nil];
    MPSGraphTensor *wo =
        [g multiplicationWithPrimaryTensor:w secondaryTensor:al name:nil];
    MPSGraphTensor *x_mid =
        [g concatTensors:@[ uo, vo, wo ] dimension:1 name:nil];

    MPSGraphTensor *in_cone =
        [g lessThanOrEqualToWithPrimaryTensor:s secondaryTensor:td name:nil];
    MPSGraphTensor *in_neg =
        [g lessThanOrEqualToWithPrimaryTensor:s
                              secondaryTensor:[g negativeWithTensor:td name:nil]
                                         name:nil];
    MPSGraphTensor *zeros =
        [g broadcastTensor:zero toShape:shape name:nil];
    MPSGraphTensor *x1 = [g selectWithPredicateTensor:in_neg
                                  truePredicateTensor:zeros
                                 falsePredicateTensor:x_mid
                                                 name:nil];
    MPSGraphTensor *x_out = [g selectWithPredicateTensor:in_cone
                                     truePredicateTensor:z
                                    falsePredicateTensor:x1
                                                    name:nil];

    MPSGraphTensorData *td_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->vec_c[VS_BASE]
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE]
                                                shape:shape
                                             dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{z : td_in};
    NSDictionary *res = @{x_out : td_out};

    struct {
        const char *tag;
        int ex, ev;
        MPSGraphOptimization opt;
    } specs[8] = {
        {"MPSGraph.exL1.ev", 1, 1, MPSGraphOptimizationLevel1},
        {"MPSGraph.exL1", 1, 0, MPSGraphOptimizationLevel1},
        {"MPSGraph.exL0.ev", 1, 1, MPSGraphOptimizationLevel0},
        {"MPSGraph.exL0", 1, 0, MPSGraphOptimizationLevel0},
        {"MPSGraph.L1.ev", 0, 1, MPSGraphOptimizationLevel1},
        {"MPSGraph.L1", 0, 0, MPSGraphOptimizationLevel1},
        {"MPSGraph.L0.ev", 0, 1, MPSGraphOptimizationLevel0},
        {"MPSGraph.L0", 0, 0, MPSGraphOptimizationLevel0},
    };
    for (int i = 0; i < 8; i++) {
        BMVsLpCand *c = build_mpsg_cand(
            [NSString stringWithUTF8String:specs[i].tag], specs[i].ex,
            specs[i].ev, specs[i].opt, g, feeds, res);
        if (c != nil) [st->cands addObject:c];
    }
}

static void add_mpsg_equil(lv_state *st)
{
    // Regular degree deg per row: val is [m, deg], col_idx is [m * deg] int32.
    const uint32_t m = st->m, n = st->n, deg = st->deg, nnz = st->nnz;
    if (deg == 0u || (uint64_t)m * deg != nnz) return;
    st->mg_ci_i32 = lv_shared_buf((size_t)nnz * sizeof(int32_t));
    if (st->mg_ci_i32 == nil) return;
    const uint32_t *ci_u = (const uint32_t *)st->a_ci[VS_BASE].contents;
    int32_t *ci_i = (int32_t *)st->mg_ci_i32.contents;
    for (uint32_t p = 0u; p < nnz; p++) ci_i[p] = (int32_t)ci_u[p];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *val_in = [g placeholderWithShape:@[ @(m), @(deg) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"val"];
    MPSGraphTensor *ci_in = [g placeholderWithShape:@[ @(nnz) ]
                                           dataType:MPSDataTypeInt32
                                               name:@"ci"];
    MPSGraphTensor *one =
        [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero =
        [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *minn =
        [g constantWithScalar:1.0e-6 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *lo_s =
        [g constantWithScalar:1.0e-8 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hi_s =
        [g constantWithScalar:1.0e8 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *dr = [g broadcastTensor:one toShape:@[ @(m) ] name:nil];
    MPSGraphTensor *dc = [g broadcastTensor:one toShape:@[ @(n) ] name:nil];
    MPSGraphTensor *z_col = [g broadcastTensor:zero toShape:@[ @(n) ] name:nil];

    const uint32_t ruiz = st->equil_desc.ruiz_iters;
    const uint32_t total_p = ruiz + (st->equil_desc.pock_chambolle ? 1u : 0u);
    for (uint32_t k = 0u; k < total_p; k++) {
        int is_l1 = (k >= ruiz);
        MPSGraphTensor *dr2 = [g reshapeTensor:dr withShape:@[ @(m), @1 ] name:nil];
        MPSGraphTensor *dc_g =
            [g reshapeTensor:[g gatherWithUpdatesTensor:dc
                                          indicesTensor:ci_in
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil]
                   withShape:@[ @(m), @(deg) ]
                        name:nil];
        MPSGraphTensor *av = [g absoluteWithTensor:
                                    [g multiplicationWithPrimaryTensor:
                                           [g multiplicationWithPrimaryTensor:dr2
                                                              secondaryTensor:val_in
                                                                         name:nil]
                                                       secondaryTensor:dc_g
                                                                  name:nil]
                                              name:nil];
        MPSGraphTensor *rn =
            is_l1 ? [g reductionSumWithTensor:av axis:1 name:nil]
                  : [g reductionMaximumWithTensor:av axis:1 name:nil];
        rn = [g reshapeTensor:rn withShape:@[ @(m) ] name:nil];
        MPSGraphTensor *av_flat =
            [g reshapeTensor:av withShape:@[ @(nnz) ] name:nil];
        MPSGraphTensor *cn =
            [g scatterAlongAxis:0
                 withDataTensor:z_col
                  updatesTensor:av_flat
                  indicesTensor:ci_in
                           mode:(is_l1 ? MPSGraphScatterModeAdd
                                       : MPSGraphScatterModeMax)
                           name:nil];
        MPSGraphTensor *r_ok =
            [g greaterThanWithPrimaryTensor:rn secondaryTensor:minn name:nil];
        MPSGraphTensor *rn_s =
            [g selectWithPredicateTensor:r_ok
                     truePredicateTensor:rn
                    falsePredicateTensor:one
                                    name:nil];
        MPSGraphTensor *dr_n =
            [g clampWithTensor:[g multiplicationWithPrimaryTensor:dr
                                                  secondaryTensor:
                                                      [g reciprocalSquareRootWithTensor:rn_s
                                                                                   name:nil]
                                                             name:nil]
                minValueTensor:lo_s
                maxValueTensor:hi_s
                          name:nil];
        dr = [g selectWithPredicateTensor:r_ok
                      truePredicateTensor:dr_n
                     falsePredicateTensor:dr
                                     name:nil];

        MPSGraphTensor *c_ok =
            [g greaterThanWithPrimaryTensor:cn secondaryTensor:minn name:nil];
        MPSGraphTensor *cn_s =
            [g selectWithPredicateTensor:c_ok
                     truePredicateTensor:cn
                    falsePredicateTensor:one
                                    name:nil];
        MPSGraphTensor *dc_n =
            [g clampWithTensor:[g multiplicationWithPrimaryTensor:dc
                                                  secondaryTensor:
                                                      [g reciprocalSquareRootWithTensor:cn_s
                                                                                   name:nil]
                                                             name:nil]
                minValueTensor:lo_s
                maxValueTensor:hi_s
                          name:nil];
        dc = [g selectWithPredicateTensor:c_ok
                      truePredicateTensor:dc_n
                     falsePredicateTensor:dc
                                     name:nil];
    }
    MPSGraphTensor *dr_f = [g reshapeTensor:dr withShape:@[ @(m), @1 ] name:nil];
    MPSGraphTensor *dc_f =
        [g reshapeTensor:[g gatherWithUpdatesTensor:dc
                                      indicesTensor:ci_in
                                               axis:0
                                    batchDimensions:0
                                               name:nil]
               withShape:@[ @(m), @(deg) ]
                    name:nil];
    MPSGraphTensor *as_out = [g multiplicationWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:dr_f
                                                       secondaryTensor:val_in
                                                                  name:nil]
                                                secondaryTensor:dc_f
                                                           name:nil];

    MPSGraphTensorData *td_val =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->a_v[VS_BASE]
                                                shape:@[ @(m), @(deg) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ci =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_ci_i32
                                                shape:@[ @(nnz) ]
                                             dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_dr =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE]
                                                shape:@[ @(m) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dc =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out1[VS_BASE]
                                                shape:@[ @(n) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_as =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out2[VS_BASE]
                                                shape:@[ @(m), @(deg) ]
                                             dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{val_in : td_val, ci_in : td_ci};
    NSDictionary *res = @{dr : td_dr, dc : td_dc, as_out : td_as};

    struct {
        const char *tag;
        int ex, ev;
        MPSGraphOptimization opt;
    } specs[4] = {
        {"MPSGraph.exL1.ev", 1, 1, MPSGraphOptimizationLevel1},
        {"MPSGraph.exL0.ev", 1, 1, MPSGraphOptimizationLevel0},
        {"MPSGraph.L1.ev", 0, 1, MPSGraphOptimizationLevel1},
        {"MPSGraph.L0.ev", 0, 1, MPSGraphOptimizationLevel0},
    };
    for (int i = 0; i < 4; i++) {
        BMVsLpCand *c = build_mpsg_cand(
            [NSString stringWithUTF8String:specs[i].tag], specs[i].ex,
            specs[i].ev, specs[i].opt, g, feeds, res);
        if (c != nil) [st->cands addObject:c];
    }
}

// ---------------------------------------------------------------------------
// Zero-malloc Apple Accelerate + 10-core GCD Baselines
// ---------------------------------------------------------------------------

static void base_cone_gcd(const lv_state *st, int use_vforce)
{
    const uint32_t nc = st->cone_desc.n_cones;
    const uint32_t udim = st->cone_desc.uniform_dim;
    const uint32_t utype = (uint32_t)st->cone_desc.uniform_type;
    const uint32_t *ct = st->ct[VS_BASE] ? (const uint32_t *)st->ct[VS_BASE].contents : NULL;
    const uint32_t *co = st->co[VS_BASE] ? (const uint32_t *)st->co[VS_BASE].contents : NULL;
    const float *z = (const float *)st->vec_c[VS_BASE].contents;
    float *x = (float *)st->out0[VS_BASE].contents;
    float *ws = st->ws_base;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / LV_GCD_PARTS);
        uint32_t c1 = (uint32_t)(((uint64_t)nc * (tid + 1u)) / LV_GCD_PARTS);
        if (use_vforce && udim == 8u && utype == BM_LP_CONE_RSOC) {
            // Chunked Accelerate vvsqrtf over 256 cones per slice (zero hot malloc).
            float *s_buf = ws + tid * 512u;
            float *td_buf = s_buf + 256u;
            for (uint32_t c = c0; c < c1; c += 256u) {
                uint32_t cnt = (c1 - c < 256u) ? (c1 - c) : 256u;
                for (uint32_t k = 0u; k < cnt; k++) {
                    const float *zk = z + (size_t)(c + k) * 8u;
                    float td = (zk[0] + zk[1]) * LV_INV_SQRT2;
                    float v0 = (zk[0] - zk[1]) * LV_INV_SQRT2;
                    float sq = v0 * v0 + zk[2] * zk[2] + zk[3] * zk[3] +
                               zk[4] * zk[4] + zk[5] * zk[5] + zk[6] * zk[6] +
                               zk[7] * zk[7];
                    td_buf[k] = td;
                    s_buf[k] = sq;
                }
                int icnt = (int)cnt;
                vvsqrtf(s_buf, s_buf, &icnt);
                for (uint32_t k = 0u; k < cnt; k++) {
                    const float *zk = z + (size_t)(c + k) * 8u;
                    float *xk = x + (size_t)(c + k) * 8u;
                    float td = td_buf[k], s = s_buf[k];
                    if (s <= td) {
                        memcpy(xk, zk, 8u * sizeof(float));
                    } else if (s <= -td) {
                        memset(xk, 0, 8u * sizeof(float));
                    } else {
                        float al = 0.5f * (1.0f + td / s);
                        float tp = 0.5f * (td + s);
                        float v0p = al * ((zk[0] - zk[1]) * LV_INV_SQRT2);
                        float uo = (tp + v0p) * LV_INV_SQRT2;
                        float vo = (tp - v0p) * LV_INV_SQRT2;
                        xk[0] = uo > 0.0f ? uo : 0.0f;
                        xk[1] = vo > 0.0f ? vo : 0.0f;
                        for (uint32_t j = 2u; j < 8u; j++) xk[j] = zk[j] * al;
                    }
                }
            }
        } else {
            for (uint32_t c = c0; c < c1; c++) {
                uint32_t a = udim > 0u ? c * udim : co[c];
                uint32_t d = udim > 0u ? udim : (co[c + 1u] - a);
                uint32_t t = udim > 0u ? utype : ct[c];
                proj_one_f32(t, d, z + a, x + a);
            }
        }
    });
}

static void base_equil_gcd(const lv_state *st, int use_vforce)
{
    const uint32_t m = st->m, n = st->n;
    const uint32_t *rp = (const uint32_t *)st->a_rp[VS_BASE].contents;
    const uint32_t *ci = (const uint32_t *)st->a_ci[VS_BASE].contents;
    const float *val = (const float *)st->a_v[VS_BASE].contents;
    float *dr = (float *)st->out0[VS_BASE].contents;
    float *dc = (float *)st->out1[VS_BASE].contents;
    float *as = (float *)st->out2[VS_BASE].contents;
    float *rn = st->ws_base;
    float *cn_tls = rn + m; // LV_GCD_PARTS * n
    float *cn = cn_tls + (size_t)LV_GCD_PARTS * n;
    float *inv_tmp = cn + n; // max(m, n)

    for (uint32_t i = 0u; i < m; i++) dr[i] = 1.0f;
    for (uint32_t j = 0u; j < n; j++) dc[j] = 1.0f;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint32_t ruiz = st->equil_desc.ruiz_iters;
    const uint32_t tot = ruiz + (st->equil_desc.pock_chambolle ? 1u : 0u);
    for (uint32_t pass = 0u; pass < tot; pass++) {
        const int is_l1 = (pass >= ruiz);
        dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
            float *lc = cn_tls + tid * n;
            memset(lc, 0, (size_t)n * sizeof(float));
            uint32_t r0 = (uint32_t)(((uint64_t)m * tid) / LV_GCD_PARTS);
            uint32_t r1 = (uint32_t)(((uint64_t)m * (tid + 1u)) / LV_GCD_PARTS);
            if (!is_l1) {
                for (uint32_t i = r0; i < r1; i++) {
                    float dri = dr[i], rm = 0.0f;
                    for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
                        uint32_t j = ci[p];
                        float v = fabsf(dri * val[p] * dc[j]);
                        if (v > rm) rm = v;
                        if (v > lc[j]) lc[j] = v;
                    }
                    rn[i] = rm;
                }
            } else {
                for (uint32_t i = r0; i < r1; i++) {
                    float dri = dr[i], rs = 0.0f;
                    for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
                        uint32_t j = ci[p];
                        float v = fabsf(dri * val[p] * dc[j]);
                        rs += v;
                        lc[j] += v;
                    }
                    rn[i] = rs;
                }
            }
        });
        dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
            uint32_t c0 = (uint32_t)(((uint64_t)n * tid) / LV_GCD_PARTS);
            uint32_t c1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / LV_GCD_PARTS);
            if (!is_l1) {
                for (uint32_t j = c0; j < c1; j++) {
                    float mx = cn_tls[j];
                    for (uint32_t t = 1u; t < LV_GCD_PARTS; t++) {
                        float v = cn_tls[(size_t)t * n + j];
                        if (v > mx) mx = v;
                    }
                    cn[j] = mx;
                }
            } else {
                for (uint32_t j = c0; j < c1; j++) {
                    float s = 0.0f;
                    for (uint32_t t = 0u; t < LV_GCD_PARTS; t++) {
                        s += cn_tls[(size_t)t * n + j];
                    }
                    cn[j] = s;
                }
            }
        });
        if (use_vforce) {
            int im = (int)m, in = (int)n;
            for (uint32_t i = 0u; i < m; i++) inv_tmp[i] = rn[i] > 1e-6f ? rn[i] : 1.0f;
            vvrsqrtf(inv_tmp, inv_tmp, &im);
            for (uint32_t i = 0u; i < m; i++) {
                if (rn[i] > 1e-6f) {
                    float v = dr[i] * inv_tmp[i];
                    dr[i] = v < 1e-8f ? 1e-8f : (v > 1e8f ? 1e8f : v);
                }
            }
            for (uint32_t j = 0u; j < n; j++) inv_tmp[j] = cn[j] > 1e-6f ? cn[j] : 1.0f;
            vvrsqrtf(inv_tmp, inv_tmp, &in);
            for (uint32_t j = 0u; j < n; j++) {
                if (cn[j] > 1e-6f) {
                    float v = dc[j] * inv_tmp[j];
                    dc[j] = v < 1e-8f ? 1e-8f : (v > 1e8f ? 1e8f : v);
                }
            }
        } else {
            for (uint32_t i = 0u; i < m; i++) {
                if (rn[i] > 1e-6f) {
                    float v = dr[i] / sqrtf(rn[i]);
                    dr[i] = v < 1e-8f ? 1e-8f : (v > 1e8f ? 1e8f : v);
                }
            }
            for (uint32_t j = 0u; j < n; j++) {
                if (cn[j] > 1e-6f) {
                    float v = dc[j] / sqrtf(cn[j]);
                    dc[j] = v < 1e-8f ? 1e-8f : (v > 1e8f ? 1e8f : v);
                }
            }
        }
    }
    dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
        uint32_t r0 = (uint32_t)(((uint64_t)m * tid) / LV_GCD_PARTS);
        uint32_t r1 = (uint32_t)(((uint64_t)m * (tid + 1u)) / LV_GCD_PARTS);
        for (uint32_t i = r0; i < r1; i++) {
            float dri = dr[i];
            for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
                as[p] = dri * val[p] * dc[ci[p]];
            }
        }
    });
}

static void gcd_spmv_f32(uint32_t rows, const uint32_t *rp, const uint32_t *ci,
                         const float *val, const float *x, float *y)
{
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
        uint32_t r0 = (uint32_t)(((uint64_t)rows * tid) / LV_GCD_PARTS);
        uint32_t r1 = (uint32_t)(((uint64_t)rows * (tid + 1u)) / LV_GCD_PARTS);
        for (uint32_t i = r0; i < r1; i++) {
            float s = 0.0f;
            for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
                s += val[p] * x[ci[p]];
            }
            y[i] = s;
        }
    });
}

static void serial_spmv_f32(uint32_t rows, const uint32_t *rp,
                            const uint32_t *ci, const float *val,
                            const float *x, float *y)
{
    for (uint32_t i = 0u; i < rows; i++) {
        float s = 0.0f;
        for (uint32_t p = rp[i], pe = rp[i + 1u]; p < pe; p++) {
            s += val[p] * x[ci[p]];
        }
        y[i] = s;
    }
}

static void base_pdlp_single(const lv_state *st, int use_acc)
{
    const uint32_t m = st->m, n = st->n, iters = st->n_iters;
    const uint32_t *arp = (const uint32_t *)st->a_rp[VS_BASE].contents;
    const uint32_t *aci = (const uint32_t *)st->a_ci[VS_BASE].contents;
    const float *av = (const float *)st->a_v[VS_BASE].contents;
    const uint32_t *atrp = (const uint32_t *)st->at_rp[VS_BASE].contents;
    const uint32_t *atci = (const uint32_t *)st->at_ci[VS_BASE].contents;
    const float *atv = (const float *)st->at_v[VS_BASE].contents;
    const float *c = (const float *)st->vec_c[VS_BASE].contents;
    const float *lc = (const float *)st->lc[VS_BASE].contents;
    const float *uc = (const float *)st->uc[VS_BASE].contents;
    const float *lx = (const float *)st->lx[VS_BASE].contents;
    const float *ux = (const float *)st->ux[VS_BASE].contents;
    float *x_io = (float *)st->out0[VS_BASE].contents;
    float *y_io = (float *)st->out1[VS_BASE].contents;

    float *x = st->ws_base;
    float *xn = x + n;
    float *xavg = xn + n;
    float *aty = xavg + n;
    float *y = aty + n;
    float *yn = y + m;
    float *yavg = yn + m;
    float *ax = yavg + m;
    float *axn = ax + m;
    float *axavg = axn + m;

    memset(x, 0, (size_t)n * sizeof(float));
    memset(xavg, 0, (size_t)n * sizeof(float));
    memset(y, 0, (size_t)m * sizeof(float));
    memset(yavg, 0, (size_t)m * sizeof(float));
    memset(ax, 0, (size_t)m * sizeof(float));
    memset(axavg, 0, (size_t)m * sizeof(float));

    float eta = 0.9f / (st->init_spec_norm > 1e-6f ? st->init_spec_norm : 1.0f);
    double csq = 0.0, bsq = 0.0;
    for (uint32_t j = 0u; j < n; j++) csq += (double)c[j] * (double)c[j];
    for (uint32_t i = 0u; i < m; i++) {
        double bi = fabs((double)lc[i]) > fabs((double)uc[i]) ? (double)lc[i]
                                                              : (double)uc[i];
        bsq += bi * bi;
    }
    float omega = 1.0f;
    if (csq > 1e-16 && bsq > 1e-16) {
        double om = sqrt(csq / bsq);
        if (om < 1e-2) om = 1e-2;
        if (om > 1e2) om = 1e2;
        omega = (float)om;
    }
    float avg_w = 0.0f;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t it = 1u; it <= iters; it++) {
        if (use_acc && st->has_acc_a) {
            DenseVector_Float YV = {.count = (int)m, .data = y};
            DenseVector_Float ATYV = {.count = (int)n, .data = aty};
            SparseMultiply(1.0f, SparseGetTranspose(st->acc_a), YV, ATYV);
        } else {
            gcd_spmv_f32(n, atrp, atci, atv, y, aty);
        }
        float tau = eta / omega;
        float sigma = eta * omega;
        __block double dx2 = 0.0;
        if (use_acc) {
            for (uint32_t j = 0u; j < n; j++) {
                float v = x[j] - tau * (c[j] - aty[j]);
                if (v < lx[j]) v = lx[j];
                if (v > ux[j]) v = ux[j];
                xn[j] = v;
                double d = (double)v - (double)x[j];
                dx2 += d * d;
            }
            DenseVector_Float XV = {.count = (int)n, .data = xn};
            DenseVector_Float AXV = {.count = (int)m, .data = axn};
            SparseMultiply(1.0f, st->acc_a, XV, AXV);
        } else {
            double p_dx[LV_GCD_PARTS] = {0};
            double *pdx = p_dx;
            dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
                uint32_t j0 = (uint32_t)(((uint64_t)n * tid) / LV_GCD_PARTS);
                uint32_t j1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / LV_GCD_PARTS);
                double s = 0.0;
                for (uint32_t j = j0; j < j1; j++) {
                    float v = x[j] - tau * (c[j] - aty[j]);
                    if (v < lx[j]) v = lx[j];
                    if (v > ux[j]) v = ux[j];
                    xn[j] = v;
                    double d = (double)v - (double)x[j];
                    s += d * d;
                }
                pdx[tid] = s;
            });
            for (uint32_t t = 0u; t < LV_GCD_PARTS; t++) dx2 += p_dx[t];
            gcd_spmv_f32(m, arp, aci, av, xn, axn);
        }

        double dy2 = 0.0, inter = 0.0;
        if (use_acc) {
            for (uint32_t i = 0u; i < m; i++) {
                float axbar = 2.0f * axn[i] - ax[i];
                float w = y[i] - sigma * axbar;
                float nv = 0.0f;
                if (w + sigma * lc[i] > 0.0f) nv = w + sigma * lc[i];
                else if (w + sigma * uc[i] < 0.0f) nv = w + sigma * uc[i];
                yn[i] = nv;
                double dy = (double)nv - (double)y[i];
                double dax = (double)axn[i] - (double)ax[i];
                dy2 += dy * dy;
                inter += dy * dax;
            }
        } else {
            double p_dy[LV_GCD_PARTS] = {0}, p_in[LV_GCD_PARTS] = {0};
            double *pdy = p_dy, *pin = p_in;
            dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
                uint32_t i0 = (uint32_t)(((uint64_t)m * tid) / LV_GCD_PARTS);
                uint32_t i1 = (uint32_t)(((uint64_t)m * (tid + 1u)) / LV_GCD_PARTS);
                double s1 = 0.0, s2 = 0.0;
                for (uint32_t i = i0; i < i1; i++) {
                    float axbar = 2.0f * axn[i] - ax[i];
                    float w = y[i] - sigma * axbar;
                    float nv = 0.0f;
                    if (w + sigma * lc[i] > 0.0f) nv = w + sigma * lc[i];
                    else if (w + sigma * uc[i] < 0.0f) nv = w + sigma * uc[i];
                    yn[i] = nv;
                    double dy = (double)nv - (double)y[i];
                    double dax = (double)axn[i] - (double)ax[i];
                    s1 += dy * dy;
                    s2 += dy * dax;
                }
                pdy[tid] = s1;
                pin[tid] = s2;
            });
            for (uint32_t t = 0u; t < LV_GCD_PARTS; t++) {
                dy2 += p_dy[t];
                inter += p_in[t];
            }
        }

        double mov = 0.5 * (double)omega * dx2 + (0.5 / (double)omega) * dy2;
        double ai = fabs(inter);
        double ebar = ai > 1e-30 ? (mov / ai) : 1e12;
        if ((double)eta > 0.99 * ebar && ai > 1e-30) {
            double en = 0.8 * ebar < 0.5 * (double)eta ? 0.8 * ebar : 0.5 * (double)eta;
            eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
        } else {
            float *tx = x; x = xn; xn = tx;
            float *ty = y; y = yn; yn = ty;
            float *ta = ax; ax = axn; axn = ta;
            float w = eta;
            vDSP_vsma(x, 1, &w, xavg, 1, xavg, 1, n);
            vDSP_vsma(y, 1, &w, yavg, 1, yavg, 1, m);
            vDSP_vsma(ax, 1, &w, axavg, 1, axavg, 1, m);
            avg_w += w;
            double grow = (double)eta * (1.0 + 0.35 / sqrt((double)it));
            double en = 0.95 * ebar < grow ? 0.95 * ebar : grow;
            eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
        }
        if ((it & 63u) == 0u && avg_w > 0.0f && it < iters) {
            float invw = 1.0f / avg_w;
            vDSP_vsmul(xavg, 1, &invw, x, 1, n);
            vDSP_vsmul(yavg, 1, &invw, y, 1, m);
            vDSP_vsmul(axavg, 1, &invw, ax, 1, m);
            memset(xavg, 0, (size_t)n * sizeof(float));
            memset(yavg, 0, (size_t)m * sizeof(float));
            memset(axavg, 0, (size_t)m * sizeof(float));
            avg_w = 0.0f;
        }
    }
    if (avg_w > 0.0f) {
        float invw = 1.0f / avg_w;
        vDSP_vsmul(xavg, 1, &invw, x_io, 1, n);
        vDSP_vsmul(yavg, 1, &invw, y_io, 1, m);
    } else {
        memcpy(x_io, x, (size_t)n * sizeof(float));
        memcpy(y_io, y, (size_t)m * sizeof(float));
    }
}

static void base_qp_single(const lv_state *st, int use_acc)
{
    const uint32_t m = st->m, n = st->n, iters = st->n_iters;
    const uint32_t cg_max = st->qp_desc.cg_max_iters;
    const uint32_t *prp = (const uint32_t *)st->p_rp[VS_BASE].contents;
    const uint32_t *pci = (const uint32_t *)st->p_ci[VS_BASE].contents;
    const float *pv = (const float *)st->p_v[VS_BASE].contents;
    const uint32_t *arp = (const uint32_t *)st->a_rp[VS_BASE].contents;
    const uint32_t *aci = (const uint32_t *)st->a_ci[VS_BASE].contents;
    const float *av = (const float *)st->a_v[VS_BASE].contents;
    const uint32_t *atrp = (const uint32_t *)st->at_rp[VS_BASE].contents;
    const uint32_t *atci = (const uint32_t *)st->at_ci[VS_BASE].contents;
    const float *atv = (const float *)st->at_v[VS_BASE].contents;
    const float *q = (const float *)st->vec_c[VS_BASE].contents;
    const float *l = (const float *)st->lc[VS_BASE].contents;
    const float *u = (const float *)st->uc[VS_BASE].contents;
    float *x_io = (float *)st->out0[VS_BASE].contents;
    float *z_io = (float *)st->out1[VS_BASE].contents;
    float *y_io = (float *)st->out2[VS_BASE].contents;

    float *x = st->ws_base;
    float *xt = x + n;
    float *r = xt + n;
    float *zcg = r + n;
    float *pcg = zcg + n;
    float *wcg = pcg + n;
    float *px = wcg + n;
    float *z = px + n;
    float *y = z + m;
    float *ax = y + m;
    float *ap = ax + m;

    memset(x, 0, (size_t)n * sizeof(float));
    memset(y, 0, (size_t)m * sizeof(float));
    for (uint32_t i = 0u; i < m; i++) {
        float zi = 0.0f;
        if (zi < l[i]) zi = l[i];
        if (zi > u[i]) zi = u[i];
        z[i] = zi;
    }

    const float rho = st->qp_desc.rho;
    const float inv_rho = 1.0f / rho;
    const float sigma = st->qp_desc.sigma;
    const float alpha = st->qp_desc.alpha;
    const float oma = 1.0f - alpha;
    const float *dp = st->diag_p, *daa = st->diag_aa;

    for (uint32_t it = 1u; it <= iters; it++) {
        if (use_acc && st->has_acc_a && st->has_acc_p) {
            DenseVector_Float XV = {.count = (int)n, .data = x};
            DenseVector_Float AXV = {.count = (int)m, .data = ax};
            DenseVector_Float PXV = {.count = (int)n, .data = px};
            SparseMultiply(1.0f, st->acc_a, XV, AXV);
            SparseMultiply(1.0f, st->acc_p, XV, PXV);
            for (uint32_t i = 0u; i < m; i++) ap[i] = y[i] + rho * (ax[i] - z[i]);
            DenseVector_Float APV = {.count = (int)m, .data = ap};
            DenseVector_Float WV = {.count = (int)n, .data = wcg};
            SparseMultiply(1.0f, SparseGetTranspose(st->acc_a), APV, WV);
        } else {
            gcd_spmv_f32(m, arp, aci, av, x, ax);
            gcd_spmv_f32(n, prp, pci, pv, x, px);
            for (uint32_t i = 0u; i < m; i++) ap[i] = y[i] + rho * (ax[i] - z[i]);
            gcd_spmv_f32(n, atrp, atci, atv, ap, wcg);
        }
        double rz = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            float rj = -(px[j] + q[j] + wcg[j]);
            float dj = dp[j] + sigma + rho * daa[j];
            if (dj < 1e-8f) dj = 1e-8f;
            float zj = rj / dj;
            xt[j] = x[j];
            r[j] = rj;
            zcg[j] = zj;
            pcg[j] = zj;
            rz += (double)rj * (double)zj;
        }
        for (uint32_t k = 0u; k < cg_max && rz > 1e-24; k++) {
            if (use_acc && st->has_acc_a && st->has_acc_p) {
                DenseVector_Float PV = {.count = (int)n, .data = pcg};
                DenseVector_Float APV = {.count = (int)m, .data = ap};
                DenseVector_Float PXV = {.count = (int)n, .data = px};
                DenseVector_Float WV = {.count = (int)n, .data = wcg};
                SparseMultiply(1.0f, st->acc_a, PV, APV);
                SparseMultiply(1.0f, st->acc_p, PV, PXV);
                SparseMultiply(1.0f, SparseGetTranspose(st->acc_a), APV, WV);
            } else {
                gcd_spmv_f32(m, arp, aci, av, pcg, ap);
                gcd_spmv_f32(n, prp, pci, pv, pcg, px);
                gcd_spmv_f32(n, atrp, atci, atv, ap, wcg);
            }
            double pq = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                float wj = px[j] + sigma * pcg[j] + rho * wcg[j];
                wcg[j] = wj;
                pq += (double)pcg[j] * (double)wj;
            }
            if (pq <= 1e-30) break;
            float acg = (float)(rz / pq);
            double rzn = 0.0;
            float rinf = 0.0f;
            for (uint32_t j = 0u; j < n; j++) {
                xt[j] += acg * pcg[j];
                float rj = r[j] - acg * wcg[j];
                r[j] = rj;
                float dj = dp[j] + sigma + rho * daa[j];
                if (dj < 1e-8f) dj = 1e-8f;
                float zj = rj / dj;
                zcg[j] = zj;
                rzn += (double)rj * (double)zj;
                if (fabsf(rj) > rinf) rinf = fabsf(rj);
            }
            if (rinf < 1e-4f || rzn <= 1e-24) break;
            float bcg = (float)(rzn / rz);
            for (uint32_t j = 0u; j < n; j++) pcg[j] = zcg[j] + bcg * pcg[j];
            rz = rzn;
        }
        if (use_acc && st->has_acc_a) {
            DenseVector_Float XTV = {.count = (int)n, .data = xt};
            DenseVector_Float AXV = {.count = (int)m, .data = ax};
            SparseMultiply(1.0f, st->acc_a, XTV, AXV);
        } else {
            gcd_spmv_f32(m, arp, aci, av, xt, ax);
        }
        for (uint32_t j = 0u; j < n; j++) x[j] = alpha * xt[j] + oma * x[j];
        for (uint32_t i = 0u; i < m; i++) {
            float zh = alpha * ax[i] + oma * z[i];
            float zn = zh + inv_rho * y[i];
            if (zn < l[i]) zn = l[i];
            if (zn > u[i]) zn = u[i];
            y[i] += rho * (zh - zn);
            z[i] = zn;
        }
    }
    memcpy(x_io, x, (size_t)n * sizeof(float));
    memcpy(z_io, z, (size_t)m * sizeof(float));
    memcpy(y_io, y, (size_t)m * sizeof(float));
}

static void base_socp_single(const lv_state *st, int use_acc)
{
    const uint32_t m = st->m, n = st->n, iters = st->n_iters;
    const uint32_t nc = st->socp_desc.n_cones;
    const uint32_t *arp = (const uint32_t *)st->a_rp[VS_BASE].contents;
    const uint32_t *aci = (const uint32_t *)st->a_ci[VS_BASE].contents;
    const float *av = (const float *)st->a_v[VS_BASE].contents;
    const uint32_t *atrp = (const uint32_t *)st->at_rp[VS_BASE].contents;
    const uint32_t *atci = (const uint32_t *)st->at_ci[VS_BASE].contents;
    const float *atv = (const float *)st->at_v[VS_BASE].contents;
    const float *c = (const float *)st->vec_c[VS_BASE].contents;
    const float *b = (const float *)st->vec_b[VS_BASE].contents;
    const uint32_t *ct = (const uint32_t *)st->ct[VS_BASE].contents;
    const uint32_t *co = (const uint32_t *)st->co[VS_BASE].contents;
    float *x_io = (float *)st->out0[VS_BASE].contents;
    float *s_io = (float *)st->out1[VS_BASE].contents;
    float *y_io = (float *)st->out2[VS_BASE].contents;

    float *x = st->ws_base;
    float *xn = x + n;
    float *xavg = xn + n;
    float *aty = xavg + n;
    float *y = aty + n;
    float *yn = y + m;
    float *yavg = yn + m;
    float *ax = yavg + m;
    float *axn = ax + m;
    float *axavg = axn + m;
    float *vd = axavg + m;

    memset(x, 0, (size_t)n * sizeof(float));
    memset(xavg, 0, (size_t)n * sizeof(float));
    memset(y, 0, (size_t)m * sizeof(float));
    memset(yavg, 0, (size_t)m * sizeof(float));
    memset(ax, 0, (size_t)m * sizeof(float));
    memset(axavg, 0, (size_t)m * sizeof(float));

    float eta = 0.9f / (st->init_spec_norm > 1e-6f ? st->init_spec_norm : 1.0f);
    double csq = 0.0, bsq = 0.0;
    for (uint32_t j = 0u; j < n; j++) csq += (double)c[j] * (double)c[j];
    for (uint32_t i = 0u; i < m; i++) bsq += (double)b[i] * (double)b[i];
    float omega = 1.0f;
    if (csq > 1e-16 && bsq > 1e-16) {
        double om = sqrt(csq / bsq);
        if (om < 1e-2) om = 1e-2;
        if (om > 1e2) om = 1e2;
        omega = (float)om;
    }
    float avg_w = 0.0f;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t it = 1u; it <= iters; it++) {
        if (use_acc && st->has_acc_a) {
            DenseVector_Float YV = {.count = (int)m, .data = y};
            DenseVector_Float ATYV = {.count = (int)n, .data = aty};
            SparseMultiply(1.0f, SparseGetTranspose(st->acc_a), YV, ATYV);
        } else {
            gcd_spmv_f32(n, atrp, atci, atv, y, aty);
        }
        float tau = eta / omega, sigma = eta * omega;
        double dx2 = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            float v = x[j] - tau * (c[j] + aty[j]);
            xn[j] = v;
            double d = (double)v - (double)x[j];
            dx2 += d * d;
        }
        if (use_acc && st->has_acc_a) {
            DenseVector_Float XV = {.count = (int)n, .data = xn};
            DenseVector_Float AXV = {.count = (int)m, .data = axn};
            SparseMultiply(1.0f, st->acc_a, XV, AXV);
        } else {
            gcd_spmv_f32(m, arp, aci, av, xn, axn);
        }
        for (uint32_t i = 0u; i < m; i++) {
            vd[i] = y[i] + sigma * (2.0f * axn[i] - ax[i] - b[i]);
        }
        dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
            uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / LV_GCD_PARTS);
            uint32_t c1 = (uint32_t)(((uint64_t)nc * (tid + 1u)) / LV_GCD_PARTS);
            for (uint32_t k = c0; k < c1; k++) {
                uint32_t a = co[k], d = co[k + 1u] - a, t = ct[k];
                if (t == BM_LP_CONE_ZERO) t = BM_LP_CONE_FREE;
                else if (t == BM_LP_CONE_FREE) t = BM_LP_CONE_ZERO;
                proj_one_f32(t, d, vd + a, yn + a);
            }
        });
        double dy2 = 0.0, inter = 0.0;
        for (uint32_t i = 0u; i < m; i++) {
            double dy = (double)yn[i] - (double)y[i];
            double dax = (double)axn[i] - (double)ax[i];
            dy2 += dy * dy;
            inter += dy * dax;
        }
        double mov = 0.5 * (double)omega * dx2 + (0.5 / (double)omega) * dy2;
        double ai = fabs(inter);
        double ebar = ai > 1e-30 ? (mov / ai) : 1e12;
        if ((double)eta > 0.99 * ebar && ai > 1e-30) {
            double en = 0.8 * ebar < 0.5 * (double)eta ? 0.8 * ebar : 0.5 * (double)eta;
            eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
        } else {
            float *tx = x; x = xn; xn = tx;
            float *ty = y; y = yn; yn = ty;
            float *ta = ax; ax = axn; axn = ta;
            float w = eta;
            vDSP_vsma(x, 1, &w, xavg, 1, xavg, 1, n);
            vDSP_vsma(y, 1, &w, yavg, 1, yavg, 1, m);
            vDSP_vsma(ax, 1, &w, axavg, 1, axavg, 1, m);
            avg_w += w;
            double grow = (double)eta * (1.0 + 0.35 / sqrt((double)it));
            double en = 0.95 * ebar < grow ? 0.95 * ebar : grow;
            eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
        }
        if ((it & 63u) == 0u && avg_w > 0.0f && it < iters) {
            float invw = 1.0f / avg_w;
            vDSP_vsmul(xavg, 1, &invw, x, 1, n);
            vDSP_vsmul(yavg, 1, &invw, y, 1, m);
            vDSP_vsmul(axavg, 1, &invw, ax, 1, m);
            memset(xavg, 0, (size_t)n * sizeof(float));
            memset(yavg, 0, (size_t)m * sizeof(float));
            memset(axavg, 0, (size_t)m * sizeof(float));
            avg_w = 0.0f;
        }
    }
    if (avg_w > 0.0f) {
        float invw = 1.0f / avg_w;
        vDSP_vsmul(xavg, 1, &invw, x_io, 1, n);
        vDSP_vsmul(yavg, 1, &invw, y_io, 1, m);
        vDSP_vsmul(axavg, 1, &invw, ax, 1, m);
    } else {
        memcpy(x_io, x, (size_t)n * sizeof(float));
        memcpy(y_io, y, (size_t)m * sizeof(float));
    }
    for (uint32_t i = 0u; i < m; i++) vd[i] = b[i] - ax[i];
    for (uint32_t k = 0u; k < nc; k++) {
        uint32_t a = co[k], d = co[k + 1u] - a;
        proj_one_f32(ct[k], d, vd + a, s_io + a);
    }
}

static void base_batch_pdlp_gcd(const lv_state *st, int use_acc)
{
    const uint32_t m = st->m, n = st->n, nb = st->n_batch, iters = st->n_iters;
    const uint32_t *arp = (const uint32_t *)st->a_rp[VS_BASE].contents;
    const uint32_t *aci = (const uint32_t *)st->a_ci[VS_BASE].contents;
    const float *av = (const float *)st->a_v[VS_BASE].contents;
    const uint32_t *atrp = (const uint32_t *)st->at_rp[VS_BASE].contents;
    const uint32_t *atci = (const uint32_t *)st->at_ci[VS_BASE].contents;
    const float *atv = (const float *)st->at_v[VS_BASE].contents;
    const float *c_all = (const float *)st->vec_c[VS_BASE].contents;
    const float *lc_all = (const float *)st->lc[VS_BASE].contents;
    const float *uc_all = (const float *)st->uc[VS_BASE].contents;
    const float *lx_all = (const float *)st->lx[VS_BASE].contents;
    const float *ux_all = (const float *)st->ux[VS_BASE].contents;
    float *x_all = (float *)st->out0[VS_BASE].contents;
    float *y_all = (float *)st->out1[VS_BASE].contents;
    const size_t per_t = (size_t)4u * n + (size_t)6u * m;
    float *ws = st->ws_base;
    const float spec = st->init_spec_norm > 1e-6f ? st->init_spec_norm : 1.0f;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(LV_GCD_PARTS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)nb * tid) / LV_GCD_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)nb * (tid + 1u)) / LV_GCD_PARTS);
        float *tw = ws + tid * per_t;
        for (uint32_t b = b0; b < b1; b++) {
            const float *c = c_all + (size_t)b * n;
            const float *lc = lc_all + (size_t)b * m;
            const float *uc = uc_all + (size_t)b * m;
            const float *lx = lx_all + (size_t)b * n;
            const float *ux = ux_all + (size_t)b * n;
            float *x = tw;
            float *xn = x + n;
            float *xavg = xn + n;
            float *aty = xavg + n;
            float *y = aty + n;
            float *yn = y + m;
            float *yavg = yn + m;
            float *ax = yavg + m;
            float *axn = ax + m;
            float *axavg = axn + m;
            memset(x, 0, (size_t)n * sizeof(float));
            memset(xavg, 0, (size_t)n * sizeof(float));
            memset(y, 0, (size_t)m * sizeof(float));
            memset(yavg, 0, (size_t)m * sizeof(float));
            memset(ax, 0, (size_t)m * sizeof(float));
            memset(axavg, 0, (size_t)m * sizeof(float));

            double csq = 0.0, bsq = 0.0;
            for (uint32_t j = 0u; j < n; j++) csq += (double)c[j] * (double)c[j];
            for (uint32_t i = 0u; i < m; i++) {
                double bi = fabs((double)lc[i]) > fabs((double)uc[i])
                                ? (double)lc[i]
                                : (double)uc[i];
                bsq += bi * bi;
            }
            float omega = 1.0f;
            if (csq > 1e-16 && bsq > 1e-16) {
                double om = sqrt(csq / bsq);
                if (om < 1e-2) om = 1e-2;
                if (om > 1e2) om = 1e2;
                omega = (float)om;
            }
            float eta = 0.9f / spec, avg_w = 0.0f;
            for (uint32_t it = 1u; it <= iters; it++) {
                if (use_acc && st->has_acc_a) {
                    DenseVector_Float YV = {.count = (int)m, .data = y};
                    DenseVector_Float ATYV = {.count = (int)n, .data = aty};
                    SparseMultiply(1.0f, SparseGetTranspose(st->acc_a), YV, ATYV);
                } else {
                    serial_spmv_f32(n, atrp, atci, atv, y, aty);
                }
                float tau = eta / omega, sigma = eta * omega;
                double dx2 = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    float v = x[j] - tau * (c[j] - aty[j]);
                    if (v < lx[j]) v = lx[j];
                    if (v > ux[j]) v = ux[j];
                    xn[j] = v;
                    double d = (double)v - (double)x[j];
                    dx2 += d * d;
                }
                if (use_acc && st->has_acc_a) {
                    DenseVector_Float XV = {.count = (int)n, .data = xn};
                    DenseVector_Float AXV = {.count = (int)m, .data = axn};
                    SparseMultiply(1.0f, st->acc_a, XV, AXV);
                } else {
                    serial_spmv_f32(m, arp, aci, av, xn, axn);
                }
                double dy2 = 0.0, inter = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    float axbar = 2.0f * axn[i] - ax[i];
                    float w = y[i] - sigma * axbar;
                    float nv = 0.0f;
                    if (w + sigma * lc[i] > 0.0f) nv = w + sigma * lc[i];
                    else if (w + sigma * uc[i] < 0.0f) nv = w + sigma * uc[i];
                    yn[i] = nv;
                    double dy = (double)nv - (double)y[i];
                    double dax = (double)axn[i] - (double)ax[i];
                    dy2 += dy * dy;
                    inter += dy * dax;
                }
                double mov = 0.5 * (double)omega * dx2 + (0.5 / (double)omega) * dy2;
                double ai = fabs(inter);
                double ebar = ai > 1e-30 ? (mov / ai) : 1e12;
                if ((double)eta > 0.99 * ebar && ai > 1e-30) {
                    double en = 0.8 * ebar < 0.5 * (double)eta ? 0.8 * ebar : 0.5 * (double)eta;
                    eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
                } else {
                    float *tx = x; x = xn; xn = tx;
                    float *ty = y; y = yn; yn = ty;
                    float *ta = ax; ax = axn; axn = ta;
                    float w = eta;
                    for (uint32_t j = 0u; j < n; j++) xavg[j] += w * x[j];
                    for (uint32_t i = 0u; i < m; i++) {
                        yavg[i] += w * y[i];
                        axavg[i] += w * ax[i];
                    }
                    avg_w += w;
                    double grow = (double)eta * (1.0 + 0.35 / sqrt((double)it));
                    double en = 0.95 * ebar < grow ? 0.95 * ebar : grow;
                    eta = (float)(en < 1e-7 ? 1e-7 : (en > 1e6 ? 1e6 : en));
                }
                if ((it & 63u) == 0u && avg_w > 0.0f && it < iters) {
                    float invw = 1.0f / avg_w;
                    for (uint32_t j = 0u; j < n; j++) {
                        x[j] = xavg[j] * invw;
                        xavg[j] = 0.0f;
                    }
                    for (uint32_t i = 0u; i < m; i++) {
                        y[i] = yavg[i] * invw;
                        ax[i] = axavg[i] * invw;
                        yavg[i] = 0.0f;
                        axavg[i] = 0.0f;
                    }
                    avg_w = 0.0f;
                }
            }
            float *xo = x_all + (size_t)b * n;
            float *yo = y_all + (size_t)b * m;
            if (avg_w > 0.0f) {
                float invw = 1.0f / avg_w;
                for (uint32_t j = 0u; j < n; j++) xo[j] = xavg[j] * invw;
                for (uint32_t i = 0u; i < m; i++) yo[i] = yavg[i] * invw;
            } else {
                memcpy(xo, x, (size_t)n * sizeof(float));
                memcpy(yo, y, (size_t)m * sizeof(float));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Execution Dispatchers (info == NULL strictly inside timed loops!)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(lv_state *st)
{
    switch (st->which) {
    case LV_CONE_HETERO:
        return bm_gpu_lp_cone_project_f32(
            st->ours_ctx, &st->cone_desc, (__bridge void *)st->ct[VS_OURS],
            (__bridge void *)st->co[VS_OURS],
            (__bridge void *)st->vec_c[VS_OURS], NULL, NULL,
            (__bridge void *)st->out0[VS_OURS], NULL, NULL);
    case LV_EQUIL_GPU:
        return bm_gpu_lp_equilibrate_f32(
            st->ours_ctx, &st->equil_desc, (__bridge void *)st->a_rp[VS_OURS],
            (__bridge void *)st->a_ci[VS_OURS],
            (__bridge void *)st->a_v[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], NULL, NULL);
    case LV_PDLP_GPU:
    case LV_BATCH_PDLP_HETERO:
        memset(st->out0[VS_OURS].contents, 0,
               (size_t)st->n_batch * st->n * sizeof(float));
        memset(st->out1[VS_OURS].contents, 0,
               (size_t)st->n_batch * st->m * sizeof(float));
        return bm_gpu_lp_pdlp_f32(
            st->ours_ctx, &st->pdlp_desc, (__bridge void *)st->a_rp[VS_OURS],
            (__bridge void *)st->a_ci[VS_OURS],
            (__bridge void *)st->a_v[VS_OURS],
            (__bridge void *)st->at_rp[VS_OURS],
            (__bridge void *)st->at_ci[VS_OURS],
            (__bridge void *)st->at_v[VS_OURS],
            (__bridge void *)st->vec_c[VS_OURS],
            (__bridge void *)st->lc[VS_OURS], (__bridge void *)st->uc[VS_OURS],
            (__bridge void *)st->lx[VS_OURS], (__bridge void *)st->ux[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL);
    case LV_QP_GPU:
        memset(st->out0[VS_OURS].contents, 0, (size_t)st->n * sizeof(float));
        memset(st->out1[VS_OURS].contents, 0, (size_t)st->m * sizeof(float));
        memset(st->out2[VS_OURS].contents, 0, (size_t)st->m * sizeof(float));
        return bm_gpu_lp_qp_admm_f32(
            st->ours_ctx, &st->qp_desc, (__bridge void *)st->p_rp[VS_OURS],
            (__bridge void *)st->p_ci[VS_OURS],
            (__bridge void *)st->p_v[VS_OURS],
            (__bridge void *)st->a_rp[VS_OURS],
            (__bridge void *)st->a_ci[VS_OURS],
            (__bridge void *)st->a_v[VS_OURS],
            (__bridge void *)st->at_rp[VS_OURS],
            (__bridge void *)st->at_ci[VS_OURS],
            (__bridge void *)st->at_v[VS_OURS],
            (__bridge void *)st->vec_c[VS_OURS],
            (__bridge void *)st->lc[VS_OURS], (__bridge void *)st->uc[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], NULL, NULL);
    case LV_SOCP_GPU:
        memset(st->out0[VS_OURS].contents, 0, (size_t)st->n * sizeof(float));
        memset(st->out1[VS_OURS].contents, 0, (size_t)st->m * sizeof(float));
        memset(st->out2[VS_OURS].contents, 0, (size_t)st->m * sizeof(float));
        return bm_gpu_lp_socp_f32(
            st->ours_ctx, &st->socp_desc, (__bridge void *)st->a_rp[VS_OURS],
            (__bridge void *)st->a_ci[VS_OURS],
            (__bridge void *)st->a_v[VS_OURS],
            (__bridge void *)st->at_rp[VS_OURS],
            (__bridge void *)st->at_ci[VS_OURS],
            (__bridge void *)st->at_v[VS_OURS],
            (__bridge void *)st->vec_c[VS_OURS],
            (__bridge void *)st->vec_b[VS_OURS],
            (__bridge void *)st->ct[VS_OURS], (__bridge void *)st->co[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(lv_state *st, BMVsLpCand *cand)
{
    if (cand.kind == LV_CAND_MPSG) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_lv_queue];
            if (mcb == nil) return BM_ERR_METAL;
            if (cand.useExec) {
                [cand.exec encodeToCommandBuffer:mcb
                                     inputsArray:cand.execIn
                                    resultsArray:cand.execOut
                             executionDescriptor:nil];
            } else {
                [cand.graph encodeToCommandBuffer:mcb
                                            feeds:cand.feeds
                                 targetOperations:nil
                                resultsDictionary:cand.results
                              executionDescriptor:cand.execDesc];
            }
            return wait_cb_lv(mcb.commandBuffer, cand.useEvent);
        }
    }
    switch (st->which) {
    case LV_CONE_HETERO:
        base_cone_gcd(st, cand.kind == LV_CAND_VFORCE_GCD10);
        return BM_OK;
    case LV_EQUIL_GPU:
        base_equil_gcd(st, cand.kind == LV_CAND_VFORCE_GCD10);
        return BM_OK;
    case LV_PDLP_GPU:
        base_pdlp_single(st, cand.kind == LV_CAND_ACC_SPARSE);
        return BM_OK;
    case LV_QP_GPU:
        base_qp_single(st, cand.kind == LV_CAND_ACC_SPARSE);
        return BM_OK;
    case LV_SOCP_GPU:
        base_socp_single(st, cand.kind == LV_CAND_ACC_SPARSE);
        return BM_OK;
    case LV_BATCH_PDLP_HETERO:
        base_batch_pdlp_gcd(st, cand.kind == LV_CAND_ACC_SPARSE);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status lv_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    lv_state *st = (lv_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            (side == VS_OURS) ? run_ours_once(st) : run_base_cand(st, st->winner);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Output Verification (100% checked against pure-double / KKT / Moreau!)
// ---------------------------------------------------------------------------

static int verify_side(const lv_state *st, int side, char *out, size_t osz)
{
    switch (st->which) {
    case LV_CONE_HETERO: {
        const float *x = (const float *)st->out0[side].contents;
        if (!check_finite_f32(x, st->n)) {
            snprintf(out, osz, "FAIL non-finite output");
            return 0;
        }
        float *ref = (float *)malloc((size_t)st->n * sizeof(float));
        if (ref == NULL) return 0;
        ref_cone_f64(&st->cone_desc,
                     st->ct[side] ? (const uint32_t *)st->ct[side].contents : NULL,
                     st->co[side] ? (const uint32_t *)st->co[side].contents : NULL,
                     (const float *)st->vec_c[side].contents, ref);
        double rel = rel_l2_f32(x, ref, st->n);
        free(ref);
        int ok = isfinite(rel) && rel < 1e-5;
        snprintf(out, osz, "%s rel_l2=%.2e (tol 1e-5)", ok ? "ok" : "FAIL", rel);
        return ok;
    }
    case LV_EQUIL_GPU: {
        const float *dr = (const float *)st->out0[side].contents;
        const float *dc = (const float *)st->out1[side].contents;
        const float *as = (const float *)st->out2[side].contents;
        if (!check_finite_f32(dr, st->m) || !check_finite_f32(dc, st->n) ||
            !check_finite_f32(as, st->nnz)) {
            snprintf(out, osz, "FAIL non-finite output");
            return 0;
        }
        float *dr_r = (float *)malloc(st->m * sizeof(float));
        float *dc_r = (float *)malloc(st->n * sizeof(float));
        float *as_r = (float *)malloc(st->nnz * sizeof(float));
        if (!dr_r || !dc_r || !as_r) {
            free(dr_r); free(dc_r); free(as_r);
            return 0;
        }
        ref_equil_f64(st->m, st->n, st->nnz,
                      (const uint32_t *)st->a_rp[side].contents,
                      (const uint32_t *)st->a_ci[side].contents,
                      (const float *)st->a_v[side].contents,
                      st->equil_desc.ruiz_iters, st->equil_desc.pock_chambolle,
                      dr_r, dc_r, as_r);
        double er = rel_l2_f32(dr, dr_r, st->m);
        double ec = rel_l2_f32(dc, dc_r, st->n);
        double ea = rel_l2_f32(as, as_r, st->nnz);
        double mx = er > ec ? er : ec;
        if (ea > mx) mx = ea;
        free(dr_r); free(dc_r); free(as_r);
        int ok = isfinite(mx) && mx < 1e-4;
        snprintf(out, osz, "%s max_rel_l2=%.2e (tol 1e-4)", ok ? "ok" : "FAIL",
                 mx);
        return ok;
    }
    case LV_PDLP_GPU:
    case LV_BATCH_PDLP_HETERO: {
        const float *x = (const float *)st->out0[side].contents;
        const float *y = (const float *)st->out1[side].contents;
        if (!check_finite_f32(x, (size_t)st->n_batch * st->n) ||
            !check_finite_f32(y, (size_t)st->n_batch * st->m)) {
            snprintf(out, osz, "FAIL non-finite output");
            return 0;
        }
        double wrp = 0.0, wrd = 0.0, wrg = 0.0;
        for (uint32_t b = 0u; b < st->n_batch; b++) {
            double rp, rd, rg;
            eval_lp_kkt_f64(st->m, st->n,
                            (const uint32_t *)st->a_rp[side].contents,
                            (const uint32_t *)st->a_ci[side].contents,
                            (const float *)st->a_v[side].contents,
                            (const float *)st->vec_c[side].contents + (size_t)b * st->n,
                            (const float *)st->lc[side].contents + (size_t)b * st->m,
                            (const float *)st->uc[side].contents + (size_t)b * st->m,
                            (const float *)st->lx[side].contents + (size_t)b * st->n,
                            (const float *)st->ux[side].contents + (size_t)b * st->n,
                            x + (size_t)b * st->n, y + (size_t)b * st->m,
                            &rp, &rd, &rg);
            if (rp > wrp) wrp = rp;
            if (rd > wrd) wrd = rd;
            if (rg > wrg) wrg = rg;
        }
        int ok = isfinite(wrp) && isfinite(wrd) && isfinite(wrg) &&
                 wrp < 5e-2 && wrd < 5e-2 && wrg < 5e-2;
        snprintf(out, osz, "%s rp=%.2e rd=%.2e gap=%.2e", ok ? "ok" : "FAIL",
                 wrp, wrd, wrg);
        return ok;
    }
    case LV_QP_GPU: {
        const float *x = (const float *)st->out0[side].contents;
        const float *z = (const float *)st->out1[side].contents;
        const float *y = (const float *)st->out2[side].contents;
        if (!check_finite_f32(x, st->n) || !check_finite_f32(z, st->m) ||
            !check_finite_f32(y, st->m)) {
            snprintf(out, osz, "FAIL non-finite output");
            return 0;
        }
        double rp, rd, cs;
        eval_qp_kkt_f64(st->m, st->n, (const uint32_t *)st->p_rp[side].contents,
                        (const uint32_t *)st->p_ci[side].contents,
                        (const float *)st->p_v[side].contents,
                        (const uint32_t *)st->a_rp[side].contents,
                        (const uint32_t *)st->a_ci[side].contents,
                        (const float *)st->a_v[side].contents,
                        (const float *)st->vec_c[side].contents, x, z, y, &rp,
                        &rd, &cs);
        int ok = isfinite(rp) && isfinite(rd) && isfinite(cs) && rp < 5e-2 &&
                 rd < 5e-2 && cs < 5e-2;
        snprintf(out, osz, "%s rp=%.2e rd=%.2e cs=%.2e", ok ? "ok" : "FAIL", rp,
                 rd, cs);
        return ok;
    }
    case LV_SOCP_GPU: {
        const float *x = (const float *)st->out0[side].contents;
        const float *s = (const float *)st->out1[side].contents;
        const float *y = (const float *)st->out2[side].contents;
        if (!check_finite_f32(x, st->n) || !check_finite_f32(s, st->m) ||
            !check_finite_f32(y, st->m)) {
            snprintf(out, osz, "FAIL non-finite output");
            return 0;
        }
        double rp, rd, rg;
        eval_socp_kkt_f64(st->m, st->n, st->socp_desc.n_cones,
                          (const uint32_t *)st->a_rp[side].contents,
                          (const uint32_t *)st->a_ci[side].contents,
                          (const float *)st->a_v[side].contents,
                          (const float *)st->vec_c[side].contents,
                          (const float *)st->vec_b[side].contents,
                          (const uint32_t *)st->ct[side].contents,
                          (const uint32_t *)st->co[side].contents, x, s, y, &rp,
                          &rd, &rg);
        int ok = isfinite(rp) && isfinite(rd) && isfinite(rg) && rp < 5e-2 &&
                 rd < 5e-2 && rg < 5e-2;
        snprintf(out, osz, "%s rp=%.2e rd=%.2e gap=%.2e", ok ? "ok" : "FAIL",
                 rp, rd, rg);
        return ok;
    }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Deterministic Problem Builders & Accelerate CSC View Setup
// ---------------------------------------------------------------------------

static int build_acc_csc(uint32_t m, uint32_t n, uint32_t nnz,
                         const uint32_t *at_rp, const uint32_t *at_ci,
                         float *at_val, long **cols_o, int **rows_o,
                         SparseMatrix_Float *mat_o)
{
    long *cols = (long *)malloc((size_t)(n + 1u) * sizeof(long));
    int *rows = (int *)malloc((nnz > 0u ? (size_t)nnz : 1u) * sizeof(int));
    if (cols == NULL || rows == NULL) {
        free(cols);
        free(rows);
        return 0;
    }
    for (uint32_t j = 0u; j <= n; j++) cols[j] = (long)at_rp[j];
    for (uint32_t p = 0u; p < nnz; p++) rows[p] = (int)at_ci[p];
    SparseMatrixStructure s = {
        .rowCount = (int)m,
        .columnCount = (int)n,
        .columnStarts = cols,
        .rowIndices = rows,
        .attributes = {.kind = SparseOrdinary},
        .blockSize = 1,
    };
    mat_o->structure = s;
    mat_o->data = at_val;
    *cols_o = cols;
    *rows_o = rows;
    return 1;
}

static float estimate_spec_norm(uint32_t m, uint32_t n, const uint32_t *arp,
                                const uint32_t *aci, const float *av,
                                const uint32_t *atrp, const uint32_t *atci,
                                const float *atv)
{
    float *v = (float *)malloc((size_t)n * sizeof(float));
    float *u = (float *)malloc((size_t)m * sizeof(float));
    if (!v || !u) {
        free(v); free(u);
        return 1.0f;
    }
    double nrm = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        uint32_t h = (j + 1u) * 2654435761u;
        h ^= h >> 16;
        v[j] = ((float)(h & 0xFFFFu) / 32768.0f) - 0.875f;
        nrm += (double)v[j] * (double)v[j];
    }
    nrm = sqrt(nrm);
    for (uint32_t j = 0u; j < n; j++) v[j] /= (float)(nrm > 0.0 ? nrm : 1.0);
    float spec = 1.0f;
    for (int k = 0; k < 8; k++) {
        serial_spmv_f32(m, arp, aci, av, v, u);
        double un = 0.0;
        for (uint32_t i = 0u; i < m; i++) un += (double)u[i] * (double)u[i];
        un = sqrt(un);
        if (un > 1e-12) {
            float inv = (float)(1.0 / un);
            for (uint32_t i = 0u; i < m; i++) u[i] *= inv;
        }
        serial_spmv_f32(n, atrp, atci, atv, u, v);
        double vn = 0.0;
        for (uint32_t j = 0u; j < n; j++) vn += (double)v[j] * (double)v[j];
        vn = sqrt(vn);
        spec = (float)vn;
        if (vn > 1e-12) {
            float inv = (float)(1.0 / vn);
            for (uint32_t j = 0u; j < n; j++) v[j] *= inv;
        }
    }
    free(v);
    free(u);
    return spec > 1e-6f ? spec : 1.0f;
}

static void fill_well_cond_csr(uint32_t m, uint32_t n, uint32_t deg,
                               uint64_t *rng, uint32_t *rp, uint32_t *ci,
                               float *val)
{
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        rp[i] = pos;
        uint32_t base = (uint32_t)(((uint64_t)i * n) / m);
        for (uint32_t k = 0u; k < deg; k++) {
            uint32_t col;
            float v;
            if (k == 0u) {
                col = base % n;
                v = 1.6f + 0.35f * rand_u01(rng);
            } else if (k == 1u && n > m) {
                col = (base + 1u) % n;
                v = 0.65f + 0.20f * rand_u01(rng);
            } else {
                uint32_t stride = (n > m) ? (k + 1u) : k;
                col = (base + stride * 3u + 1u) % n;
                if (col == base % n) col = (col + 1u) % n;
                v = 0.08f * (0.35f + 0.65f * rand_u01(rng)) *
                    ((k & 1u) ? -1.0f : 1.0f);
            }
            ci[pos] = col;
            val[pos] = v;
            pos++;
        }
    }
    rp[m] = pos;
}

static void fill_banded_csr(uint32_t m, uint32_t n, uint32_t deg, int ill_cond,
                            float scale, uint64_t *rng, uint32_t *rp,
                            uint32_t *ci, float *val)
{
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        rp[i] = pos;
        double rs = ill_cond ? pow(10.0, -3.0 + 6.0 * (double)i / (double)m) : 1.0;
        uint32_t base = (uint32_t)(((uint64_t)i * n) / m);
        for (uint32_t k = 0u; k < deg; k++) {
            uint32_t col = (base + k * 3u + (k & 1u)) % n;
            double cs =
                ill_cond ? pow(10.0, -2.0 + 4.0 * (double)col / (double)n) : 1.0;
            float v = scale * (0.35f + 0.65f * rand_u01(rng)) *
                      ((k & 1u) ? -1.0f : 1.0f);
            ci[pos] = col;
            val[pos] = (float)((double)v * rs * cs);
            pos++;
        }
    }
    rp[m] = pos;
}

static int fill_spd_5diag(uint32_t n, uint64_t *rng, uint32_t *rp,
                          uint32_t *ci, float *val, uint32_t *nnz_out)
{
    float *o1 = (float *)malloc((size_t)n * sizeof(float));
    float *o2 = (float *)malloc((size_t)n * sizeof(float));
    if (o1 == NULL || o2 == NULL) {
        free(o1);
        free(o2);
        return 0;
    }
    for (uint32_t i = 0u; i < n; i++) {
        o1[i] = -0.25f * (0.3f + 0.7f * rand_u01(rng));
        o2[i] = -0.10f * (0.3f + 0.7f * rand_u01(rng));
    }
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        rp[i] = pos;
        float diag = 3.0f + rand_u01(rng);
        if (i >= 2u) {
            ci[pos] = i - 2u;
            val[pos++] = o2[i - 2u];
            diag += fabsf(o2[i - 2u]);
        }
        if (i >= 1u) {
            ci[pos] = i - 1u;
            val[pos++] = o1[i - 1u];
            diag += fabsf(o1[i - 1u]);
        }
        uint32_t dpos = pos++;
        if (i + 1u < n) {
            ci[pos] = i + 1u;
            val[pos++] = o1[i];
            diag += fabsf(o1[i]);
        }
        if (i + 2u < n) {
            ci[pos] = i + 2u;
            val[pos++] = o2[i];
            diag += fabsf(o2[i]);
        }
        ci[dpos] = i;
        val[dpos] = diag;
    }
    rp[n] = pos;
    *nnz_out = pos;
    free(o1);
    free(o2);
    return 1;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_lp_prepare
// ---------------------------------------------------------------------------

bm_status vs_lp_prepare(const vs_request *request, vs_pair *pair, char *message,
                        size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    // Strict CLI dimension guards: > 0 and <= UINT32_MAX - 1u.
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "dimension out of supported range");
            return BM_ERR_RANGE;
        }
    }

    lv_case which;
    int need_dims = 0;
    bm_lp_mode mode = BM_LP_GPU;
    if (strcmp(request->name, "lp.hetero.cone_project.f32") == 0) {
        which = LV_CONE_HETERO;
        need_dims = 1;
        mode = BM_LP_HETERO;
    } else if (strcmp(request->name, "gpu.lp.equilibrate.f32") == 0) {
        which = LV_EQUIL_GPU;
        need_dims = 2;
        mode = BM_LP_GPU;
    } else if (strcmp(request->name, "gpu.lp.pdlp_solve.f32") == 0) {
        which = LV_PDLP_GPU;
        need_dims = 2;
        mode = BM_LP_GPU;
    } else if (strcmp(request->name, "gpu.lp.qp_admm.f32") == 0) {
        which = LV_QP_GPU;
        need_dims = 2;
        mode = BM_LP_GPU;
    } else if (strcmp(request->name, "gpu.lp.socp_solve.f32") == 0) {
        which = LV_SOCP_GPU;
        need_dims = 2;
        mode = BM_LP_GPU;
    } else if (strcmp(request->name, "lp.hetero.batch_pdlp.f32") == 0) {
        which = LV_BATCH_PDLP_HETERO;
        need_dims = 3;
        mode = BM_LP_HETERO;
    } else {
        snprintf(message, message_size, "unknown lp case %s", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != need_dims) {
        snprintf(message, message_size, "%s expects %d dimensions, got %d",
                 request->name, need_dims, request->dim_count);
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        bm_status st_m = open_lv_metal(message, message_size);
        if (st_m != BM_OK) return st_m;

        lv_state *st = (lv_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->which = which;
        st->cands = [NSMutableArray new];

        st_m = bm_gpu_lp_create((__bridge void *)g_lv_dev,
                                (__bridge void *)g_lv_queue, mode,
                                &st->ours_ctx, message, message_size);
        if (st_m != BM_OK) {
            lv_release(st);
            return st_m;
        }

        uint64_t rng = 0x51a2b3c4d5e6f708ull;
        size_t est_bytes = 0u;

        switch (which) {
        case LV_CONE_HETERO: {
            uint64_t n64 = request->dims[0];
            if (n64 > BM_LP_MAX_DIM) {
                lv_release(st);
                snprintf(message, message_size, "N exceeds BM_LP_MAX_DIM");
                return BM_ERR_RANGE;
            }
            st->n = (uint32_t)n64;
            if (mul_sz_ovf((size_t)st->n, 24u, &est_bytes) ||
                est_bytes > LV_MAX_MEM_BYTES) {
                lv_release(st);
                snprintf(message, message_size, "memory cap exceeded");
                return BM_ERR_RANGE;
            }
            if ((st->n % 8u) == 0u) {
                st->cone_desc = (bm_lp_cone_desc){st->n, st->n / 8u, 8u,
                                                  BM_LP_CONE_RSOC, 0u};
            } else {
                // Partition arbitrary N into valid RSOC(8) + final NONNEG tail.
                uint32_t q8 = st->n / 8u, rem = st->n % 8u;
                uint32_t nc = q8 + (rem > 0u ? 1u : 0u);
                st->cone_desc =
                    (bm_lp_cone_desc){st->n, nc, 0u, BM_LP_CONE_ZERO, 0u};
                for (int s = 0; s < 2; s++) {
                    st->ct[s] = lv_shared_buf((size_t)nc * 4u);
                    st->co[s] = lv_shared_buf((size_t)(nc + 1u) * 4u);
                    if (st->ct[s] == nil || st->co[s] == nil) {
                        lv_release(st);
                        return BM_ERR_MEMORY;
                    }
                    uint32_t *ct = (uint32_t *)st->ct[s].contents;
                    uint32_t *co = (uint32_t *)st->co[s].contents;
                    for (uint32_t c = 0u; c < q8; c++) {
                        ct[c] = BM_LP_CONE_RSOC;
                        co[c] = c * 8u;
                    }
                    if (rem > 0u) {
                        ct[q8] = BM_LP_CONE_NONNEG;
                        co[q8] = q8 * 8u;
                    }
                    co[nc] = st->n;
                }
            }
            for (int s = 0; s < 2; s++) {
                st->vec_c[s] = lv_shared_buf((size_t)st->n * 4u);
                st->out0[s] = lv_shared_buf((size_t)st->n * 4u);
                if (st->vec_c[s] == nil || st->out0[s] == nil) {
                    lv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *z0 = (float *)st->vec_c[0].contents;
            float *z1 = (float *)st->vec_c[1].contents;
            for (uint32_t i = 0u; i < st->n; i++) {
                float v = 2.0f * rand_sym(&rng);
                z0[i] = v;
                z1[i] = v;
            }
            st->ws_base = (float *)calloc((size_t)LV_GCD_PARTS * 512u, sizeof(float));
            if (st->ws_base == NULL) {
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            BMVsLpCand *c_vf = [BMVsLpCand new];
            c_vf.name = @"vForce+GCD10";
            c_vf.kind = LV_CAND_VFORCE_GCD10;
            [st->cands addObject:c_vf];
            BMVsLpCand *c_g = [BMVsLpCand new];
            c_g.name = @"GCD10";
            c_g.kind = LV_CAND_GCD10;
            [st->cands addObject:c_g];
            add_mpsg_cone_rsoc(st);

            pair->bytes = (double)st->n * 8.0;
            pair->flops = (double)st->n * 8.0;
            pair->calls = st->n <= 262144u ? 8u : (st->n <= 1048576u ? 4u : 2u);
            break;
        }
        case LV_EQUIL_GPU: {
            uint64_t m64 = request->dims[0], deg64 = request->dims[1];
            if (m64 > BM_LP_MAX_DIM || deg64 > 256ull) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            uint64_t nnz64 = m64 * deg64;
            if (nnz64 > BM_LP_MAX_NNZ) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            size_t b1 = 0u, b2 = 0u;
            if (mul_sz_ovf((size_t)nnz64, 48u, &b1) ||
                mul_sz_ovf((size_t)m64, 128u, &b2) ||
                add_sz_ovf(b1, b2, &est_bytes) ||
                est_bytes > LV_MAX_MEM_BYTES) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            st->m = (uint32_t)m64;
            st->n = (uint32_t)m64;
            st->deg = (uint32_t)deg64;
            st->nnz = (uint32_t)nnz64;
            st->equil_desc = (bm_lp_equilibrate_desc){st->m, st->n, st->nnz,
                                                      10u, 1u, 0u, 1e-6f, 1e8f};
            for (int s = 0; s < 2; s++) {
                st->a_rp[s] = lv_shared_buf((size_t)(st->m + 1u) * 4u);
                st->a_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->a_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->out0[s] = lv_shared_buf((size_t)st->m * 4u);
                st->out1[s] = lv_shared_buf((size_t)st->n * 4u);
                st->out2[s] = lv_shared_buf((size_t)st->nnz * 4u);
                if (!st->a_rp[s] || !st->a_ci[s] || !st->a_v[s] ||
                    !st->out0[s] || !st->out1[s] || !st->out2[s]) {
                    lv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            fill_banded_csr(st->m, st->n, st->deg, 1, 1.0f, &rng,
                            (uint32_t *)st->a_rp[0].contents,
                            (uint32_t *)st->a_ci[0].contents,
                            (float *)st->a_v[0].contents);
            memcpy(st->a_rp[1].contents, st->a_rp[0].contents,
                   (size_t)(st->m + 1u) * 4u);
            memcpy(st->a_ci[1].contents, st->a_ci[0].contents,
                   (size_t)st->nnz * 4u);
            memcpy(st->a_v[1].contents, st->a_v[0].contents,
                   (size_t)st->nnz * 4u);

            st->ws_base_floats =
                (size_t)st->m + (size_t)(LV_GCD_PARTS + 2u) * st->n;
            st->ws_base = (float *)calloc(st->ws_base_floats, sizeof(float));
            if (st->ws_base == NULL) {
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            BMVsLpCand *c_vf = [BMVsLpCand new];
            c_vf.name = @"vForce+GCD10";
            c_vf.kind = LV_CAND_VFORCE_GCD10;
            [st->cands addObject:c_vf];
            BMVsLpCand *c_g = [BMVsLpCand new];
            c_g.name = @"GCD10";
            c_g.kind = LV_CAND_GCD10;
            [st->cands addObject:c_g];
            add_mpsg_equil(st);

            double passes = 12.0; // 10 Ruiz + 1 PC + 1 final scale
            pair->bytes = ((double)st->nnz * 8.0 + (double)(st->m + st->n) * 8.0) * passes;
            pair->flops = (double)st->nnz * 4.0 * passes;
            pair->calls = st->nnz <= 262144u ? 4u : 2u;
            break;
        }
        case LV_PDLP_GPU:
        case LV_BATCH_PDLP_HETERO: {
            uint64_t nb64 = (which == LV_BATCH_PDLP_HETERO) ? request->dims[0] : 1ull;
            uint64_t n64 = (which == LV_BATCH_PDLP_HETERO) ? request->dims[1] : request->dims[0];
            uint64_t it64 = (which == LV_BATCH_PDLP_HETERO) ? request->dims[2] : request->dims[1];
            if (nb64 > BM_LP_MAX_BATCH || n64 > BM_LP_MAX_DIM ||
                it64 > BM_LP_MAX_ITERS || n64 < 2ull) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            uint64_t m64 = n64 / 2ull;
            uint32_t deg = 8u;
            if (deg > (uint32_t)n64) deg = (uint32_t)n64;
            uint64_t nnz64 = m64 * deg;
            if (nnz64 > BM_LP_MAX_NNZ || nb64 * n64 > BM_LP_MAX_DIM) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            size_t b1 = 0u, b2 = 0u;
            if (mul_sz_ovf((size_t)nnz64, 48u, &b1) ||
                mul_sz_ovf((size_t)(nb64 * n64), 96u, &b2) ||
                add_sz_ovf(b1, b2, &est_bytes) ||
                est_bytes > LV_MAX_MEM_BYTES) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            st->m = (uint32_t)m64;
            st->n = (uint32_t)n64;
            st->deg = deg;
            st->nnz = (uint32_t)nnz64;
            st->n_batch = (uint32_t)nb64;
            st->n_iters = (uint32_t)it64;
            st->pdlp_desc = (bm_lp_pdlp_desc){
                st->m, st->n, st->nnz, st->n_batch, st->n_iters, 64u,
                BM_LP_PDLP_FIXED_ITERS | BM_LP_PDLP_NO_INFEAS_CHECK,
                1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
            for (int s = 0; s < 2; s++) {
                st->a_rp[s] = lv_shared_buf((size_t)(st->m + 1u) * 4u);
                st->a_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->a_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_rp[s] = lv_shared_buf((size_t)(st->n + 1u) * 4u);
                st->at_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->vec_c[s] = lv_shared_buf((size_t)st->n_batch * st->n * 4u);
                st->lc[s] = lv_shared_buf((size_t)st->n_batch * st->m * 4u);
                st->uc[s] = lv_shared_buf((size_t)st->n_batch * st->m * 4u);
                st->lx[s] = lv_shared_buf((size_t)st->n_batch * st->n * 4u);
                st->ux[s] = lv_shared_buf((size_t)st->n_batch * st->n * 4u);
                st->out0[s] = lv_shared_buf((size_t)st->n_batch * st->n * 4u);
                st->out1[s] = lv_shared_buf((size_t)st->n_batch * st->m * 4u);
                if (!st->a_rp[s] || !st->a_ci[s] || !st->a_v[s] ||
                    !st->at_rp[s] || !st->at_ci[s] || !st->at_v[s] ||
                    !st->vec_c[s] || !st->lc[s] || !st->uc[s] || !st->lx[s] ||
                    !st->ux[s] || !st->out0[s] || !st->out1[s]) {
                    lv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            fill_well_cond_csr(st->m, st->n, deg, &rng,
                               (uint32_t *)st->a_rp[0].contents,
                               (uint32_t *)st->a_ci[0].contents,
                               (float *)st->a_v[0].contents);
            bm_status tst = bm_lp_csr_transpose_f32(
                st->m, st->n, st->nnz, (const uint32_t *)st->a_rp[0].contents,
                (const uint32_t *)st->a_ci[0].contents,
                (const float *)st->a_v[0].contents,
                (uint32_t *)st->at_rp[0].contents,
                (uint32_t *)st->at_ci[0].contents,
                (float *)st->at_v[0].contents);
            if (tst != BM_OK) {
                lv_release(st);
                return tst;
            }
            // Planted exact KKT primal-dual solution for each scenario.
            float *xs = (float *)malloc(st->n * sizeof(float));
            float *ys = (float *)malloc(st->m * sizeof(float));
            if (!xs || !ys) {
                free(xs); free(ys);
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            const uint32_t *arp = (const uint32_t *)st->a_rp[0].contents;
            const uint32_t *aci = (const uint32_t *)st->a_ci[0].contents;
            const float *av = (const float *)st->a_v[0].contents;
            const uint32_t *atrp = (const uint32_t *)st->at_rp[0].contents;
            const uint32_t *atci = (const uint32_t *)st->at_ci[0].contents;
            const float *atv = (const float *)st->at_v[0].contents;
            float *c0 = (float *)st->vec_c[0].contents;
            float *lc0 = (float *)st->lc[0].contents;
            float *uc0 = (float *)st->uc[0].contents;
            float *lx0 = (float *)st->lx[0].contents;
            float *ux0 = (float *)st->ux[0].contents;
            for (uint32_t b = 0u; b < st->n_batch; b++) {
                for (uint32_t j = 0u; j < st->n; j++) {
                    xs[j] = 0.5f + 0.5f * rand_u01(&rng);
                    lx0[(size_t)b * st->n + j] = 0.0f;
                    ux0[(size_t)b * st->n + j] = 2.0f;
                }
                for (uint32_t i = 0u; i < st->m; i++) {
                    float ax = 0.0f;
                    for (uint32_t p = arp[i]; p < arp[i + 1u]; p++) {
                        ax += av[p] * xs[aci[p]];
                    }
                    lc0[(size_t)b * st->m + i] = ax;
                    uc0[(size_t)b * st->m + i] = ax + 1.0f;
                    ys[i] = 0.4f + 0.6f * rand_u01(&rng);
                }
                for (uint32_t j = 0u; j < st->n; j++) {
                    float aty = 0.0f;
                    for (uint32_t p = atrp[j]; p < atrp[j + 1u]; p++) {
                        aty += atv[p] * ys[atci[p]];
                    }
                    c0[(size_t)b * st->n + j] = aty;
                }
            }
            free(xs);
            free(ys);

            memcpy(st->a_rp[1].contents, st->a_rp[0].contents, (size_t)(st->m + 1u) * 4u);
            memcpy(st->a_ci[1].contents, st->a_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->a_v[1].contents, st->a_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_rp[1].contents, st->at_rp[0].contents, (size_t)(st->n + 1u) * 4u);
            memcpy(st->at_ci[1].contents, st->at_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_v[1].contents, st->at_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->vec_c[1].contents, st->vec_c[0].contents, (size_t)st->n_batch * st->n * 4u);
            memcpy(st->lc[1].contents, st->lc[0].contents, (size_t)st->n_batch * st->m * 4u);
            memcpy(st->uc[1].contents, st->uc[0].contents, (size_t)st->n_batch * st->m * 4u);
            memcpy(st->lx[1].contents, st->lx[0].contents, (size_t)st->n_batch * st->n * 4u);
            memcpy(st->ux[1].contents, st->ux[0].contents, (size_t)st->n_batch * st->n * 4u);

            st->init_spec_norm = estimate_spec_norm(st->m, st->n, arp, aci, av,
                                                    atrp, atci, atv);
            st->has_acc_a = build_acc_csc(
                st->m, st->n, st->nnz, atrp, atci,
                (float *)st->at_v[0].contents, &st->acc_a_cols, &st->acc_a_rows,
                &st->acc_a);
            size_t mult = (which == LV_BATCH_PDLP_HETERO) ? LV_GCD_PARTS : 1u;
            st->ws_base_floats = mult * ((size_t)4u * st->n + (size_t)6u * st->m);
            st->ws_base = (float *)calloc(st->ws_base_floats, sizeof(float));
            if (st->ws_base == NULL) {
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            if (st->has_acc_a) {
                BMVsLpCand *c_acc = [BMVsLpCand new];
                c_acc.name = (which == LV_BATCH_PDLP_HETERO)
                                 ? @"SparseMultiply+GCD10"
                                 : @"SparseMultiply+vDSP";
                c_acc.kind = LV_CAND_ACC_SPARSE;
                [st->cands addObject:c_acc];
            }
            BMVsLpCand *c_g = [BMVsLpCand new];
            c_g.name = @"GCD10+vDSP";
            c_g.kind = LV_CAND_GCD10;
            [st->cands addObject:c_g];

            pair->bytes = (double)st->n_batch * (double)st->n_iters *
                          ((double)st->nnz * 16.0 + (double)(st->n + st->m) * 32.0);
            pair->flops = (double)st->n_batch * (double)st->n_iters *
                          ((double)st->nnz * 4.0 + (double)(st->n + st->m) * 12.0);
            pair->calls = 1u;
            break;
        }
        case LV_QP_GPU: {
            uint64_t n64 = request->dims[0], it64 = request->dims[1];
            if (n64 > BM_LP_MAX_DIM || it64 > BM_LP_MAX_ITERS || n64 < 2ull) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            uint64_t m64 = n64 / 2ull;
            uint32_t deg = 6u;
            if (deg > (uint32_t)n64) deg = (uint32_t)n64;
            uint64_t annz64 = m64 * deg;
            uint64_t pnnz_cap = n64 * 5ull;
            if (annz64 > BM_LP_MAX_NNZ || pnnz_cap > BM_LP_MAX_NNZ) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            size_t b1 = 0u, b2 = 0u;
            if (mul_sz_ovf((size_t)(annz64 + pnnz_cap), 48u, &b1) ||
                mul_sz_ovf((size_t)n64, 128u, &b2) ||
                add_sz_ovf(b1, b2, &est_bytes) ||
                est_bytes > LV_MAX_MEM_BYTES) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            st->m = (uint32_t)m64;
            st->n = (uint32_t)n64;
            st->n_batch = 1u;
            st->n_iters = (uint32_t)it64;
            st->nnz = (uint32_t)annz64;

            // Build P first to get exact p_nnz.
            uint32_t *prp_tmp = (uint32_t *)malloc((size_t)(st->n + 1u) * 4u);
            uint32_t *pci_tmp = (uint32_t *)malloc((size_t)pnnz_cap * 4u);
            float *pv_tmp = (float *)malloc((size_t)pnnz_cap * 4u);
            if (!prp_tmp || !pci_tmp || !pv_tmp) {
                free(prp_tmp); free(pci_tmp); free(pv_tmp);
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            if (!fill_spd_5diag(st->n, &rng, prp_tmp, pci_tmp, pv_tmp, &st->p_nnz)) {
                free(prp_tmp); free(pci_tmp); free(pv_tmp);
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            st->qp_desc = (bm_lp_qp_desc){
                st->m, st->n, st->p_nnz, st->nnz, 1u, st->n_iters, 8u, 32u,
                BM_LP_QP_FIXED_ITERS | BM_LP_QP_NO_ADAPT_RHO,
                0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 1e-4f};

            for (int s = 0; s < 2; s++) {
                st->p_rp[s] = lv_shared_buf((size_t)(st->n + 1u) * 4u);
                st->p_ci[s] = lv_shared_buf((size_t)st->p_nnz * 4u);
                st->p_v[s] = lv_shared_buf((size_t)st->p_nnz * 4u);
                st->a_rp[s] = lv_shared_buf((size_t)(st->m + 1u) * 4u);
                st->a_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->a_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_rp[s] = lv_shared_buf((size_t)(st->n + 1u) * 4u);
                st->at_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->vec_c[s] = lv_shared_buf((size_t)st->n * 4u);
                st->lc[s] = lv_shared_buf((size_t)st->m * 4u);
                st->uc[s] = lv_shared_buf((size_t)st->m * 4u);
                st->out0[s] = lv_shared_buf((size_t)st->n * 4u);
                st->out1[s] = lv_shared_buf((size_t)st->m * 4u);
                st->out2[s] = lv_shared_buf((size_t)st->m * 4u);
                if (!st->p_rp[s] || !st->p_ci[s] || !st->p_v[s] ||
                    !st->a_rp[s] || !st->a_ci[s] || !st->a_v[s] ||
                    !st->at_rp[s] || !st->at_ci[s] || !st->at_v[s] ||
                    !st->vec_c[s] || !st->lc[s] || !st->uc[s] ||
                    !st->out0[s] || !st->out1[s] || !st->out2[s]) {
                    free(prp_tmp); free(pci_tmp); free(pv_tmp);
                    lv_release(st);
                    return BM_ERR_MEMORY;
                }
                memcpy(st->p_rp[s].contents, prp_tmp, (size_t)(st->n + 1u) * 4u);
                memcpy(st->p_ci[s].contents, pci_tmp, (size_t)st->p_nnz * 4u);
                memcpy(st->p_v[s].contents, pv_tmp, (size_t)st->p_nnz * 4u);
            }
            free(prp_tmp); free(pci_tmp); free(pv_tmp);

            fill_banded_csr(st->m, st->n, deg, 0, 0.3f, &rng,
                            (uint32_t *)st->a_rp[0].contents,
                            (uint32_t *)st->a_ci[0].contents,
                            (float *)st->a_v[0].contents);
            bm_status tst = bm_lp_csr_transpose_f32(
                st->m, st->n, st->nnz, (const uint32_t *)st->a_rp[0].contents,
                (const uint32_t *)st->a_ci[0].contents,
                (const float *)st->a_v[0].contents,
                (uint32_t *)st->at_rp[0].contents,
                (uint32_t *)st->at_ci[0].contents,
                (float *)st->at_v[0].contents);
            if (tst != BM_OK) {
                lv_release(st);
                return tst;
            }
            float *q0 = (float *)st->vec_c[0].contents;
            float *l0 = (float *)st->lc[0].contents;
            float *u0 = (float *)st->uc[0].contents;
            for (uint32_t j = 0u; j < st->n; j++) q0[j] = rand_sym(&rng);
            for (uint32_t i = 0u; i < st->m; i++) {
                l0[i] = -0.35f;
                u0[i] = 0.35f;
            }
            memcpy(st->a_rp[1].contents, st->a_rp[0].contents, (size_t)(st->m + 1u) * 4u);
            memcpy(st->a_ci[1].contents, st->a_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->a_v[1].contents, st->a_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_rp[1].contents, st->at_rp[0].contents, (size_t)(st->n + 1u) * 4u);
            memcpy(st->at_ci[1].contents, st->at_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_v[1].contents, st->at_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->vec_c[1].contents, q0, (size_t)st->n * 4u);
            memcpy(st->lc[1].contents, l0, (size_t)st->m * 4u);
            memcpy(st->uc[1].contents, u0, (size_t)st->m * 4u);

            st->diag_p = (float *)calloc(st->n, sizeof(float));
            st->diag_aa = (float *)calloc(st->n, sizeof(float));
            st->ws_base_floats = (size_t)7u * st->n + (size_t)4u * st->m;
            st->ws_base = (float *)calloc(st->ws_base_floats, sizeof(float));
            if (!st->diag_p || !st->diag_aa || !st->ws_base) {
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            const uint32_t *prp = (const uint32_t *)st->p_rp[0].contents;
            const uint32_t *pci = (const uint32_t *)st->p_ci[0].contents;
            const float *pv = (const float *)st->p_v[0].contents;
            const uint32_t *atrp = (const uint32_t *)st->at_rp[0].contents;
            const uint32_t *atci = (const uint32_t *)st->at_ci[0].contents;
            const float *atv = (const float *)st->at_v[0].contents;
            for (uint32_t j = 0u; j < st->n; j++) {
                for (uint32_t p = prp[j]; p < prp[j + 1u]; p++) {
                    if (pci[p] == j) st->diag_p[j] += pv[p];
                }
                for (uint32_t p = atrp[j]; p < atrp[j + 1u]; p++) {
                    st->diag_aa[j] += atv[p] * atv[p];
                }
            }
            st->has_acc_a = build_acc_csc(
                st->m, st->n, st->nnz, atrp, atci,
                (float *)st->at_v[0].contents, &st->acc_a_cols, &st->acc_a_rows,
                &st->acc_a);
            st->has_acc_p = build_acc_csc(
                st->n, st->n, st->p_nnz, prp, pci,
                (float *)st->p_v[0].contents, &st->acc_p_cols, &st->acc_p_rows,
                &st->acc_p);
            if (st->has_acc_a && st->has_acc_p) {
                BMVsLpCand *c_acc = [BMVsLpCand new];
                c_acc.name = @"SparseMultiply+vDSP";
                c_acc.kind = LV_CAND_ACC_SPARSE;
                [st->cands addObject:c_acc];
            }
            BMVsLpCand *c_g = [BMVsLpCand new];
            c_g.name = @"GCD10+vDSP";
            c_g.kind = LV_CAND_GCD10;
            [st->cands addObject:c_g];

            double spmvs_per_it = 3.0 * 4.0 + 3.0; // ~4 CG avg + setup
            pair->bytes = (double)st->n_iters *
                          ((double)(st->p_nnz + 2u * st->nnz) * 8.0 * spmvs_per_it);
            pair->flops = (double)st->n_iters *
                          ((double)(st->p_nnz + 2u * st->nnz) * 2.0 * spmvs_per_it);
            pair->calls = 1u;
            break;
        }
        case LV_SOCP_GPU: {
            uint64_t n64 = request->dims[0], it64 = request->dims[1];
            if (n64 > BM_LP_MAX_DIM || it64 > BM_LP_MAX_ITERS || n64 < 8ull) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            uint64_t m64 = n64;
            uint32_t deg = 6u;
            if (deg > (uint32_t)n64) deg = (uint32_t)n64;
            uint64_t nnz64 = m64 * deg;
            if (nnz64 > BM_LP_MAX_NNZ) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            size_t b1 = 0u, b2 = 0u;
            if (mul_sz_ovf((size_t)nnz64, 48u, &b1) ||
                mul_sz_ovf((size_t)n64, 128u, &b2) ||
                add_sz_ovf(b1, b2, &est_bytes) ||
                est_bytes > LV_MAX_MEM_BYTES) {
                lv_release(st);
                return BM_ERR_RANGE;
            }
            st->m = (uint32_t)m64;
            st->n = (uint32_t)n64;
            st->n_batch = 1u;
            st->n_iters = (uint32_t)it64;
            st->nnz = (uint32_t)nnz64;
            uint32_t q8 = st->m / 8u, rem = st->m % 8u;
            uint32_t nc = q8 + (rem > 0u ? 1u : 0u);
            st->socp_desc = (bm_lp_socp_desc){
                st->m, st->n, st->nnz, nc, st->n_iters, 64u,
                BM_LP_SOCP_FIXED_ITERS | BM_LP_SOCP_NO_INFEAS_CHECK,
                1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
            for (int s = 0; s < 2; s++) {
                st->a_rp[s] = lv_shared_buf((size_t)(st->m + 1u) * 4u);
                st->a_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->a_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_rp[s] = lv_shared_buf((size_t)(st->n + 1u) * 4u);
                st->at_ci[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->at_v[s] = lv_shared_buf((size_t)st->nnz * 4u);
                st->vec_c[s] = lv_shared_buf((size_t)st->n * 4u);
                st->vec_b[s] = lv_shared_buf((size_t)st->m * 4u);
                st->ct[s] = lv_shared_buf((size_t)nc * 4u);
                st->co[s] = lv_shared_buf((size_t)(nc + 1u) * 4u);
                st->out0[s] = lv_shared_buf((size_t)st->n * 4u);
                st->out1[s] = lv_shared_buf((size_t)st->m * 4u);
                st->out2[s] = lv_shared_buf((size_t)st->m * 4u);
                if (!st->a_rp[s] || !st->a_ci[s] || !st->a_v[s] ||
                    !st->at_rp[s] || !st->at_ci[s] || !st->at_v[s] ||
                    !st->vec_c[s] || !st->vec_b[s] || !st->ct[s] ||
                    !st->co[s] || !st->out0[s] || !st->out1[s] || !st->out2[s]) {
                    lv_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint32_t *ct0 = (uint32_t *)st->ct[0].contents;
            uint32_t *co0 = (uint32_t *)st->co[0].contents;
            for (uint32_t k = 0u; k < q8; k++) {
                ct0[k] = (k % 3u == 0u) ? BM_LP_CONE_SOC
                       : ((k % 3u == 1u) ? BM_LP_CONE_RSOC : BM_LP_CONE_NONNEG);
                co0[k] = k * 8u;
            }
            if (rem > 0u) {
                ct0[q8] = BM_LP_CONE_NONNEG;
                co0[q8] = q8 * 8u;
            }
            co0[nc] = st->m;

            fill_well_cond_csr(st->m, st->n, deg, &rng,
                               (uint32_t *)st->a_rp[0].contents,
                               (uint32_t *)st->a_ci[0].contents,
                               (float *)st->a_v[0].contents);
            bm_status tst = bm_lp_csr_transpose_f32(
                st->m, st->n, st->nnz, (const uint32_t *)st->a_rp[0].contents,
                (const uint32_t *)st->a_ci[0].contents,
                (const float *)st->a_v[0].contents,
                (uint32_t *)st->at_rp[0].contents,
                (uint32_t *)st->at_ci[0].contents,
                (float *)st->at_v[0].contents);
            if (tst != BM_OK) {
                lv_release(st);
                return tst;
            }
            // Planted exact conic KKT solution using Moreau decomposition.
            float *xs = (float *)malloc(st->n * sizeof(float));
            float *zr = (float *)malloc(st->m * sizeof(float));
            float *ss = (float *)malloc(st->m * sizeof(float));
            float *ys = (float *)malloc(st->m * sizeof(float));
            if (!xs || !zr || !ss || !ys) {
                free(xs); free(zr); free(ss); free(ys);
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t j = 0u; j < st->n; j++) xs[j] = 0.5f + 0.5f * rand_u01(&rng);
            for (uint32_t i = 0u; i < st->m; i++) zr[i] = 0.6f * rand_sym(&rng);
            bm_lp_cone_desc cd = {st->m, nc, 0u, BM_LP_CONE_ZERO, 0u};
            ref_cone_f64(&cd, ct0, co0, zr, ss);
            for (uint32_t i = 0u; i < st->m; i++) ys[i] = ss[i] - zr[i];

            const uint32_t *arp = (const uint32_t *)st->a_rp[0].contents;
            const uint32_t *aci = (const uint32_t *)st->a_ci[0].contents;
            const float *av = (const float *)st->a_v[0].contents;
            const uint32_t *atrp = (const uint32_t *)st->at_rp[0].contents;
            const uint32_t *atci = (const uint32_t *)st->at_ci[0].contents;
            const float *atv = (const float *)st->at_v[0].contents;
            float *b0 = (float *)st->vec_b[0].contents;
            float *c0 = (float *)st->vec_c[0].contents;
            for (uint32_t i = 0u; i < st->m; i++) {
                float ax = 0.0f;
                for (uint32_t p = arp[i]; p < arp[i + 1u]; p++) ax += av[p] * xs[aci[p]];
                b0[i] = ax + ss[i];
            }
            for (uint32_t j = 0u; j < st->n; j++) {
                float aty = 0.0f;
                for (uint32_t p = atrp[j]; p < atrp[j + 1u]; p++) aty += atv[p] * ys[atci[p]];
                c0[j] = -aty;
            }
            free(xs); free(zr); free(ss); free(ys);

            memcpy(st->a_rp[1].contents, st->a_rp[0].contents, (size_t)(st->m + 1u) * 4u);
            memcpy(st->a_ci[1].contents, st->a_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->a_v[1].contents, st->a_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_rp[1].contents, st->at_rp[0].contents, (size_t)(st->n + 1u) * 4u);
            memcpy(st->at_ci[1].contents, st->at_ci[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->at_v[1].contents, st->at_v[0].contents, (size_t)st->nnz * 4u);
            memcpy(st->vec_c[1].contents, c0, (size_t)st->n * 4u);
            memcpy(st->vec_b[1].contents, b0, (size_t)st->m * 4u);
            memcpy(st->ct[1].contents, ct0, (size_t)nc * 4u);
            memcpy(st->co[1].contents, co0, (size_t)(nc + 1u) * 4u);

            st->init_spec_norm = estimate_spec_norm(st->m, st->n, arp, aci, av,
                                                    atrp, atci, atv);
            st->has_acc_a = build_acc_csc(
                st->m, st->n, st->nnz, atrp, atci,
                (float *)st->at_v[0].contents, &st->acc_a_cols, &st->acc_a_rows,
                &st->acc_a);
            st->ws_base_floats = (size_t)4u * st->n + (size_t)7u * st->m;
            st->ws_base = (float *)calloc(st->ws_base_floats, sizeof(float));
            if (st->ws_base == NULL) {
                lv_release(st);
                return BM_ERR_MEMORY;
            }
            if (st->has_acc_a) {
                BMVsLpCand *c_acc = [BMVsLpCand new];
                c_acc.name = @"SparseMultiply+GCD10";
                c_acc.kind = LV_CAND_ACC_SPARSE;
                [st->cands addObject:c_acc];
            }
            BMVsLpCand *c_g = [BMVsLpCand new];
            c_g.name = @"GCD10+vDSP";
            c_g.kind = LV_CAND_GCD10;
            [st->cands addObject:c_g];

            pair->bytes = (double)st->n_iters *
                          ((double)st->nnz * 16.0 + (double)(st->n + st->m) * 40.0);
            pair->flops = (double)st->n_iters *
                          ((double)st->nnz * 4.0 + (double)(st->n + st->m) * 18.0);
            pair->calls = 1u;
            break;
        }
        }

        // Trial every Apple baseline candidate and pick the fastest passing one.
        double best_ns = DBL_MAX;
        size_t tpos = 0u;
        char last_fail[160] = {0};
        pair->trials[0] = '\0';
        for (BMVsLpCand *cand in st->cands) {
            bm_status rc = run_base_cand(st, cand);
            char cmsg[160] = {0};
            int ok = (rc == BM_OK) && verify_side(st, VS_BASE, cmsg, sizeof cmsg);
            if (!ok) {
                snprintf(last_fail, sizeof last_fail, "%s: %s",
                         cand.name.UTF8String, cmsg);
                if (tpos < sizeof(pair->trials) - 1u) {
                    tpos += (size_t)snprintf(pair->trials + tpos,
                                             sizeof(pair->trials) - tpos,
                                             "%s%s=FAIL", tpos ? ", " : "",
                                             cand.name.UTF8String);
                }
                continue;
            }
            uint64_t tw0 = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw0 < LV_TRIAL_WARM_NS) {
                if (run_base_cand(st, cand) != BM_OK) break;
            }
            double samp[LV_TRIAL_SAMPLES];
            for (int k = 0; k < LV_TRIAL_SAMPLES; k++) {
                uint64_t ts0 = bm_cpu_now_ns();
                run_base_cand(st, cand);
                samp[k] = (double)(bm_cpu_now_ns() - ts0);
            }
            double med = median_double(samp, LV_TRIAL_SAMPLES);
            if (tpos < sizeof(pair->trials) - 1u) {
                tpos += (size_t)snprintf(pair->trials + tpos,
                                         sizeof(pair->trials) - tpos,
                                         "%s%s=%.0fns", tpos ? ", " : "",
                                         cand.name.UTF8String, med);
            }
            if (med < best_ns) {
                best_ns = med;
                st->winner = cand;
            }
        }
        if (st->winner == nil) {
            lv_release(st);
            snprintf(message, message_size, "no baseline candidate passed (%s)",
                     last_fail);
            return BM_ERR_ARG;
        }
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 st->winner.name.UTF8String);

        // Run both winning base and ours once, apply optional --corrupt, verify.
        bm_status rc_b = run_base_cand(st, st->winner);
        bm_status rc_o = run_ours_once(st);
        if (rc_b != BM_OK || rc_o != BM_OK) {
            lv_release(st);
            snprintf(message, message_size, "run failed (base=%d ours=%d)",
                     (int)rc_b, (int)rc_o);
            return rc_o != BM_OK ? rc_o : rc_b;
        }
        if (request->corrupt == VS_BASE) {
            ((float *)st->out0[VS_BASE].contents)[0] = NAN;
        } else if (request->corrupt == VS_OURS) {
            ((float *)st->out0[VS_OURS].contents)[0] = NAN;
        }

        pair->check_pass[VS_BASE] = verify_side(st, VS_BASE, pair->check[VS_BASE],
                                                sizeof pair->check[VS_BASE]);
        pair->check_pass[VS_OURS] = verify_side(st, VS_OURS, pair->check[VS_OURS],
                                                sizeof pair->check[VS_OURS]);

        pair->state = st;
        pair->sample = lv_sample;
        pair->release = lv_release;
        return BM_OK;
    }
}
