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

#include <baremetal/stat.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SVS_CPU_THREADS 10u
#define SVS_TRIAL_SAMPLES 3
#define SVS_TRIAL_WARM_NS 15000000ull
#define SVS_SPIN_TIMEOUT_NS 60000000000ull
#define SVS_MAX_CANDS 8
#define SVS_MAX_RAM_BYTES (6ull << 30)
#define SVS_LOG_2PI 1.83787706640934548356

typedef enum svs_kind {
    SVS_GLM = 0,
    SVS_ENET = 1,
    SVS_COX = 2,
    SVS_KRIG = 3,
    SVS_LMM = 4,
    SVS_BOOT = 5,
} svs_kind;

typedef enum svs_cand {
    SC_GCD_10C = 0,
    SC_ACC_10C = 1,
    SC_VFORCE_10C = 2,
    SC_MPSG_EXL1 = 3,
    SC_MPSG_EXL0 = 4,
    SC_MPSG_L1 = 5,
    SC_MPSG_L0 = 6,
} svs_cand;

static id<MTLDevice> g_svs_dev;
static id<MTLCommandQueue> g_svs_q;
static id<MTLSharedEvent> g_svs_ev;
static uint64_t g_svs_sig;

static bm_status svs_open_metal(char *message, size_t message_size)
{
    if (g_svs_dev != nil) return BM_OK;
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
    g_svs_dev = dev;
    g_svs_q = q;
    g_svs_ev = ev;
    return BM_OK;
}

static const char *svs_cand_name(svs_cand c)
{
    switch (c) {
    case SC_GCD_10C: return "gcd.10c";
    case SC_ACC_10C: return "acc.10c";
    case SC_VFORCE_10C: return "vforce.10c";
    case SC_MPSG_EXL1: return "mpsg.exl1";
    case SC_MPSG_EXL0: return "mpsg.exl0";
    case SC_MPSG_L1: return "mpsg.l1.ev";
    case SC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t svs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double svs_u01(uint64_t *st)
{
    return ((double)(svs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static inline double svs_randn(uint64_t *st)
{
    double u1 = svs_u01(st), u2 = svs_u01(st);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static int svs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double svs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> svs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_svs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_stat_buf svs_buf(id<MTLBuffer> b)
{
    return (bm_stat_buf){(__bridge void *)b, 0u};
}

static inline bm_stat_buf svs_null(void)
{
    return (bm_stat_buf){NULL, 0u};
}

static int svs_all_finite(const float *x, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static float svs_max_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static bm_status svs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_svs_sig;
    [mcb encodeSignalEvent:g_svs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_svs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > SVS_SPIN_TIMEOUT_NS) {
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

typedef struct svs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} svs_mps_bundle;

typedef struct svs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} svs_mps_args;

static void svs_mps_bundle_clear(svs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void svs_mps_args_clear(svs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int svs_bundle_compile(svs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    svs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_svs_dev];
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
        svs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        svs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int svs_args_bind(svs_mps_args *a, const svs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    svs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = feed_td[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = target_td[i];
    }
    a->feeds = fd;
    a->results = rd;
    NSMutableArray<MPSGraphTensorData *> *l1i = [NSMutableArray array];
    NSMutableArray<MPSGraphTensorData *> *l0i = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) {
        if (fd[t] == nil) return 0;
        [l1i addObject:fd[t]];
    }
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) {
        if (fd[t] == nil) return 0;
        [l0i addObject:fd[t]];
    }
    NSMutableArray<MPSGraphTensorData *> *l1o = [NSMutableArray array];
    NSMutableArray<MPSGraphTensorData *> *l0o = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) {
        if (rd[t] == nil) return 0;
        [l1o addObject:rd[t]];
    }
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) {
        if (rd[t] == nil) return 0;
        [l0o addObject:rd[t]];
    }
    a->ex_l1_in = l1i;
    a->ex_l1_out = l1o;
    a->ex_l0_in = l0i;
    a->ex_l0_out = l0o;
    return 1;
}

static bm_status svs_mps_run(const svs_mps_bundle *b, const svs_mps_args *a,
                             svs_cand cand)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_svs_q commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb =
            [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand == SC_MPSG_L1 || cand == SC_MPSG_L0) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:a->feeds
                       targetOperations:nil
                      resultsDictionary:a->results
                    executionDescriptor:(cand == SC_MPSG_L1 ? b->ed_l1
                                                            : b->ed_l0)];
        } else {
            MPSGraphExecutable *ex =
                (cand == SC_MPSG_EXL1) ? b->ex_l1 : b->ex_l0;
            NSArray<MPSGraphTensorData *> *inA =
                (cand == SC_MPSG_EXL1) ? a->ex_l1_in : a->ex_l0_in;
            NSArray<MPSGraphTensorData *> *outA =
                (cand == SC_MPSG_EXL1) ? a->ex_l1_out : a->ex_l0_out;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:inA
                         resultsArray:outA
                  executionDescriptor:nil];
        }
        return svs_wait_mps_cb(mcb);
    }
}

// Small host SPD Cholesky (scalar, zero malloc) for gcd.10c baselines
static int svs_chol_d(double *A, uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[(size_t)i * p + j];
            for (uint32_t k = 0u; k < j; k++) {
                s -= A[(size_t)i * p + k] * A[(size_t)j * p + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return 0;
                A[(size_t)i * p + i] = sqrt(s);
            } else {
                A[(size_t)i * p + j] = s / A[(size_t)j * p + j];
            }
        }
    }
    return 1;
}

static void svs_chol_solve_d(const double *L, const double *b, double *x,
                             uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[(size_t)i * p + k] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
    for (uint32_t ii = p; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = x[i];
        for (uint32_t k = i + 1u; k < p; k++) s -= L[(size_t)k * p + i] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
}

static void svs_chol_inv_diag_d(const double *L, double *diag, double *col,
                                uint32_t p)
{
    for (uint32_t j = 0u; j < p; j++) {
        for (uint32_t i = 0u; i < j; i++) col[i] = 0.0;
        col[j] = 1.0 / L[(size_t)j * p + j];
        double acc = col[j] * col[j];
        for (uint32_t i = j + 1u; i < p; i++) {
            double s = 0.0;
            for (uint32_t k = j; k < i; k++) s -= L[(size_t)i * p + k] * col[k];
            double v = s / L[(size_t)i * p + i];
            col[i] = v;
            acc += v * v;
        }
        diag[j] = acc;
    }
}

// Bit-exact Philox4x32-10 for Wild Bootstrap baselines
static inline void svs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int it = 0; it < 10; it++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        c0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        c1 = (uint32_t)p1;
        c2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c3 = (uint32_t)p0;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// ---------------------------------------------------------------------------
// Per-Case State Structures (Zero Malloc in Timed Loops)
// ---------------------------------------------------------------------------

typedef struct svs_glm_state {
    uint32_t n, p;
    bm_stat_glm_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> X_o, y_o, beta_o, se_o, z_o, met_o;
    id<MTLBuffer> X_b, y_b, beta_b, se_b, z_b, met_b;
    id<MTLBuffer> mps_beta, mps_H, mps_g;
    float *ref_beta, *ref_se;
    // Zero-malloc CPU workspace for acc.10c & gcd.10c
    float *eta, *mu, *res, *Xw, *H_f, *g_f;
    double *H_parts, *g_parts, *H_tot, *g_tot, *step_d, *col_d;
    int has_mps;
    svs_mps_bundle mps;
    svs_mps_args mps_a;
} svs_glm_state;

typedef struct svs_enet_state {
    uint32_t n, p, L;
    bm_stat_enet_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> X_o, y_o, lam_o, bp_o, ic_o;
    id<MTLBuffer> X_b, y_b, lam_b, bp_b, ic_b;
    float *ref_bp, *ref_ic;
    // Zero-malloc workspace
    float *G, *c_vec, *xm, *xs, *beta, *grad;
    float *G_parts;
    double *c_parts, *xm_parts, *ym_parts;
    uint32_t *active;
    uint8_t *in_act;
} svs_enet_state;

typedef struct svs_cox_rec {
    float time;
    uint32_t event;
    uint32_t orig_idx;
} svs_cox_rec;

typedef struct svs_cox_state {
    uint32_t n, p;
    bm_stat_cox_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> X_o, tm_o, ev_o, beta_o, se_o, met_o;
    id<MTLBuffer> X_b, tm_b, ev_b, beta_b, se_b, met_b;
    float *ref_beta, *ref_se, *ref_met;
    // Zero-malloc workspace
    svs_cox_rec *recs, *recs_tmp;
    uint32_t *blk_a, *blk_b, *bit;
    float *Xc, *Xw, *eta, *ew, *weff, *delta_s, *xmean, *H_f, *g_f;
    double *S0_blk, *D0_blk, *alpha_blk, *gamma_blk, *S1_blk, *D1_blk;
    double *H_parts, *g_parts, *H_tot, *g_tot, *step_d, *col_d;
    uint32_t *eta_rank_pos, *eta_tmp_pos;
    float *eta_rank_val, *eta_tmp_val;
} svs_cox_state;

typedef struct svs_krig_state {
    uint32_t n, m, dim, mb;
    bm_stat_kriging_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> oc_o, ov_o, qc_o, pr_o, vr_o;
    id<MTLBuffer> oc_b, ov_b, qc_b, pr_b, vr_b;
    id<MTLBuffer> mps_Linv, mps_aw, mps_vf, mps_qc_ch, mps_pr_ch, mps_vr_ch;
    float *ref_pr, *ref_vr;
    // Zero-malloc workspace
    float *K, *L, *Linv, *alpha_w, *Vf, *Ksq, *A_mat;
    float *dist_tmp; // for vForce vvsqrtf/vvexpf
    int has_mps;
    svs_mps_bundle mps;
    svs_mps_args mps_a;
} svs_krig_state;

typedef struct svs_lmm_state {
    uint32_t B, n, p, G;
    bm_stat_lmm_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> UtX_o, UtY_o, eig_o, beta_o, h2_o, ll_o, s2_o, blup_o;
    id<MTLBuffer> UtX_b, UtY_b, eig_b, beta_b, h2_b, ll_b, s2_b, blup_b;
    id<MTLBuffer> mps_W, mps_Q, mps_ld, mps_best_g, mps_best_ll;
    float *ref_beta, *ref_h2, *ref_ll;
    // Zero-malloc workspace
    float *W_grid, *Q_grid, *ld_grid, *Y2, *YW, *YQ;
    int32_t *best_g;
    float *best_ll;
    float *vf_tmp; // [SVS_CPU_THREADS * n]
    int has_mps;
    svs_mps_bundle mps;
    svs_mps_args mps_a;
} svs_lmm_state;

typedef struct svs_boot_state {
    uint32_t B, n, p;
    bm_stat_bootstrap_params params;
    bm_gpu_stat *ctx;
    id<MTLBuffer> X_o, y_o, bb_o, bh_o, cov_o, pwy_o;
    id<MTLBuffer> X_b, y_b, bb_b, bh_b, cov_b, pwy_b;
    id<MTLBuffer> mps_V, mps_A, mps_bh, mps_se;
    float *ref_bb, *ref_bh, *ref_cov, *ref_pwy;
    // Zero-malloc workspace
    float *A, *G, *Ginv, *rhs, *bhat, *se_hc0, *V, *bb_mean, *t_obs;
    int has_mps;
    svs_mps_bundle mps;
    svs_mps_args mps_a;
} svs_boot_state;

typedef struct svs_state {
    svs_kind kind;
    svs_cand best_cand;
    int has_glm, has_enet, has_cox, has_krig, has_lmm, has_boot;
    svs_glm_state glm;
    svs_enet_state enet;
    svs_cox_state cox;
    svs_krig_state krig;
    svs_lmm_state lmm;
    svs_boot_state boot;
} svs_state;

// ---------------------------------------------------------------------------
// Release / Teardown (Clean on OOM or Completion)
// ---------------------------------------------------------------------------

static void svs_release(void *raw)
{
    if (raw == NULL) return;
    svs_state *s = (svs_state *)raw;
    if (s->has_glm) {
        svs_glm_state *g = &s->glm;
        bm_gpu_stat_free(g->ctx);
        svs_mps_args_clear(&g->mps_a);
        svs_mps_bundle_clear(&g->mps);
        g->X_o = nil; g->y_o = nil; g->beta_o = nil; g->se_o = nil; g->z_o = nil; g->met_o = nil;
        g->X_b = nil; g->y_b = nil; g->beta_b = nil; g->se_b = nil; g->z_b = nil; g->met_b = nil;
        g->mps_beta = nil; g->mps_H = nil; g->mps_g = nil;
        free(g->ref_beta); free(g->ref_se);
        free(g->eta); free(g->mu); free(g->res); free(g->Xw); free(g->H_f); free(g->g_f);
        free(g->H_parts); free(g->g_parts); free(g->H_tot); free(g->g_tot);
        free(g->step_d); free(g->col_d);
    }
    if (s->has_enet) {
        svs_enet_state *e = &s->enet;
        bm_gpu_stat_free(e->ctx);
        e->X_o = nil; e->y_o = nil; e->lam_o = nil; e->bp_o = nil; e->ic_o = nil;
        e->X_b = nil; e->y_b = nil; e->lam_b = nil; e->bp_b = nil; e->ic_b = nil;
        free(e->ref_bp); free(e->ref_ic);
        free(e->G); free(e->c_vec); free(e->xm); free(e->xs); free(e->beta); free(e->grad);
        free(e->G_parts); free(e->c_parts); free(e->xm_parts); free(e->ym_parts);
        free(e->active); free(e->in_act);
    }
    if (s->has_cox) {
        svs_cox_state *c = &s->cox;
        bm_gpu_stat_free(c->ctx);
        c->X_o = nil; c->tm_o = nil; c->ev_o = nil; c->beta_o = nil; c->se_o = nil; c->met_o = nil;
        c->X_b = nil; c->tm_b = nil; c->ev_b = nil; c->beta_b = nil; c->se_b = nil; c->met_b = nil;
        free(c->ref_beta); free(c->ref_se); free(c->ref_met);
        free(c->recs); free(c->recs_tmp); free(c->blk_a); free(c->blk_b); free(c->bit);
        free(c->Xc); free(c->Xw); free(c->eta); free(c->ew); free(c->weff); free(c->delta_s);
        free(c->xmean); free(c->H_f); free(c->g_f);
        free(c->S0_blk); free(c->D0_blk); free(c->alpha_blk); free(c->gamma_blk);
        free(c->S1_blk); free(c->D1_blk);
        free(c->H_parts); free(c->g_parts); free(c->H_tot); free(c->g_tot);
        free(c->step_d); free(c->col_d);
        free(c->eta_rank_pos); free(c->eta_tmp_pos); free(c->eta_rank_val); free(c->eta_tmp_val);
    }
    if (s->has_krig) {
        svs_krig_state *k = &s->krig;
        bm_gpu_stat_free(k->ctx);
        svs_mps_args_clear(&k->mps_a);
        svs_mps_bundle_clear(&k->mps);
        k->oc_o = nil; k->ov_o = nil; k->qc_o = nil; k->pr_o = nil; k->vr_o = nil;
        k->oc_b = nil; k->ov_b = nil; k->qc_b = nil; k->pr_b = nil; k->vr_b = nil;
        k->mps_Linv = nil; k->mps_aw = nil; k->mps_vf = nil;
        k->mps_qc_ch = nil; k->mps_pr_ch = nil; k->mps_vr_ch = nil;
        free(k->ref_pr); free(k->ref_vr);
        free(k->K); free(k->L); free(k->Linv); free(k->alpha_w); free(k->Vf);
        free(k->Ksq); free(k->A_mat); free(k->dist_tmp);
    }
    if (s->has_lmm) {
        svs_lmm_state *l = &s->lmm;
        bm_gpu_stat_free(l->ctx);
        svs_mps_args_clear(&l->mps_a);
        svs_mps_bundle_clear(&l->mps);
        l->UtX_o = nil; l->UtY_o = nil; l->eig_o = nil; l->beta_o = nil; l->h2_o = nil;
        l->ll_o = nil; l->s2_o = nil; l->blup_o = nil;
        l->UtX_b = nil; l->UtY_b = nil; l->eig_b = nil; l->beta_b = nil; l->h2_b = nil;
        l->ll_b = nil; l->s2_b = nil; l->blup_b = nil;
        l->mps_W = nil; l->mps_Q = nil; l->mps_ld = nil; l->mps_best_g = nil; l->mps_best_ll = nil;
        free(l->ref_beta); free(l->ref_h2); free(l->ref_ll);
        free(l->W_grid); free(l->Q_grid); free(l->ld_grid); free(l->Y2); free(l->YW); free(l->YQ);
        free(l->best_g); free(l->best_ll); free(l->vf_tmp);
    }
    if (s->has_boot) {
        svs_boot_state *b = &s->boot;
        bm_gpu_stat_free(b->ctx);
        svs_mps_args_clear(&b->mps_a);
        svs_mps_bundle_clear(&b->mps);
        b->X_o = nil; b->y_o = nil; b->bb_o = nil; b->bh_o = nil; b->cov_o = nil; b->pwy_o = nil;
        b->X_b = nil; b->y_b = nil; b->bb_b = nil; b->bh_b = nil; b->cov_b = nil; b->pwy_b = nil;
        b->mps_V = nil; b->mps_A = nil; b->mps_bh = nil; b->mps_se = nil;
        free(b->ref_bb); free(b->ref_bh); free(b->ref_cov); free(b->ref_pwy);
        free(b->A); free(b->G); free(b->Ginv); free(b->rhs); free(b->bhat);
        free(b->se_hc0); free(b->V); free(b->bb_mean); free(b->t_obs);
    }
    free(s);
}

// ---------------------------------------------------------------------------
// Case 1: IRLS Logistic GLM Baselines (MPSGraph, Accelerate, 10c GCD)
// ---------------------------------------------------------------------------

static int svs_build_mps_glm(svs_glm_state *g)
{
    @autoreleasepool {
        MPSGraph *gr = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *shX = @[@(g->n), @(g->p)];
        NSArray<NSNumber *> *shy = @[@(g->n), @1];
        NSArray<NSNumber *> *shb = @[@(g->p), @1];
        NSArray<NSNumber *> *shH = @[@(g->p), @(g->p)];
        MPSGraphTensor *tX = [gr placeholderWithShape:shX dataType:MPSDataTypeFloat32 name:@"X"];
        MPSGraphTensor *ty = [gr placeholderWithShape:shy dataType:MPSDataTypeFloat32 name:@"y"];
        MPSGraphTensor *tb = [gr placeholderWithShape:shb dataType:MPSDataTypeFloat32 name:@"b"];
        MPSGraphTensor *eta = [gr matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tb name:@"eta"];
        MPSGraphTensor *mu = [gr sigmoidWithTensor:eta name:@"mu"];
        MPSGraphTensor *one = [gr constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *eps = [gr constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *w = [gr maximumWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:mu
                                                                             secondaryTensor:[gr subtractionWithPrimaryTensor:one secondaryTensor:mu name:nil]
                                                                                        name:nil]
                                         secondaryTensor:eps name:nil];
        MPSGraphTensor *sw = [gr squareRootWithTensor:w name:@"sw"];
        MPSGraphTensor *Xw = [gr multiplicationWithPrimaryTensor:tX secondaryTensor:sw name:@"Xw"];
        MPSGraphTensor *XwT = [gr transposeTensor:Xw dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *H = [gr matrixMultiplicationWithPrimaryTensor:XwT secondaryTensor:Xw name:@"H"];
        MPSGraphTensor *res = [gr subtractionWithPrimaryTensor:ty secondaryTensor:mu name:@"res"];
        MPSGraphTensor *XT = [gr transposeTensor:tX dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *gv = [gr matrixMultiplicationWithPrimaryTensor:XT secondaryTensor:res name:@"g"];
        NSArray<MPSGraphTensor *> *feeds = @[tX, ty, tb];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:shX dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shy dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shb dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensor *> *targets = @[H, gv];
        if (!svs_bundle_compile(&g->mps, gr, feeds, ftypes, targets)) return 0;
        MPSGraphTensorData *tdX = [[MPSGraphTensorData alloc] initWithMTLBuffer:g->X_b shape:shX dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdy = [[MPSGraphTensorData alloc] initWithMTLBuffer:g->y_b shape:shy dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdb = [[MPSGraphTensorData alloc] initWithMTLBuffer:g->mps_beta shape:shb dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdH = [[MPSGraphTensorData alloc] initWithMTLBuffer:g->mps_H shape:shH dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdg = [[MPSGraphTensorData alloc] initWithMTLBuffer:g->mps_g shape:shb dataType:MPSDataTypeFloat32];
        if (!svs_args_bind(&g->mps_a, &g->mps, @[tdX, tdy, tdb], @[tdH, tdg])) {
            svs_mps_bundle_clear(&g->mps);
            return 0;
        }
        return 1;
    }
}

static bm_status svs_glm_base_run(svs_glm_state *g, svs_cand cand)
{
    const uint32_t n = g->n, p = g->p;
    const float lam = g->params.l2_penalty;
    const uint32_t max_it = g->params.max_iters;
    const float tol = g->params.tol;
    const float *X = (const float *)g->X_b.contents;
    const float *y = (const float *)g->y_b.contents;
    float *beta = (float *)g->beta_b.contents;
    float *se = (float *)g->se_b.contents;
    float *zout = (float *)g->z_b.contents;
    float *met = (float *)g->met_b.contents;
    memset(beta, 0, (size_t)p * sizeof(float));

    if (cand == SC_MPSG_EXL1 || cand == SC_MPSG_EXL0 || cand == SC_MPSG_L1 ||
        cand == SC_MPSG_L0) {
        float *mb = (float *)g->mps_beta.contents;
        memset(mb, 0, (size_t)p * sizeof(float));
        uint32_t it_done = 0u;
        for (uint32_t it = 0u; it < max_it; it++) {
            bm_status st = svs_mps_run(&g->mps, &g->mps_a, cand);
            if (st != BM_OK) return st;
            const float *Hm = (const float *)g->mps_H.contents;
            const float *gm = (const float *)g->mps_g.contents;
            for (uint32_t i = 0u; i < p * p; i++) g->H_f[i] = Hm[i];
            for (uint32_t j = 0u; j < p; j++) {
                g->H_f[(size_t)j * p + j] += lam;
                g->g_f[j] = gm[j] - lam * mb[j];
            }
            char uplo = 'L';
            __LAPACK_int np = (__LAPACK_int)p, nrhs = 1, info = 0;
            spotrf_(&uplo, &np, g->H_f, &np, &info);
            if (info != 0) return BM_ERR_RANGE;
            spotrs_(&uplo, &np, &nrhs, g->H_f, &np, g->g_f, &np, &info);
            float ms = 0.0f, mbn = 1.0f;
            for (uint32_t j = 0u; j < p; j++) {
                mb[j] += g->g_f[j];
                if (fabsf(g->g_f[j]) > ms) ms = fabsf(g->g_f[j]);
                if (fabsf(mb[j]) > mbn) mbn = fabsf(mb[j]);
            }
            it_done = it + 1u;
            if (ms <= tol * mbn) break;
        }
        memcpy(beta, mb, (size_t)p * sizeof(float));
        // Final Fisher SE via one more GPU H eval + LAPACK spotri_
        bm_status st = svs_mps_run(&g->mps, &g->mps_a, cand);
        if (st != BM_OK) return st;
        const float *Hm = (const float *)g->mps_H.contents;
        for (uint32_t i = 0u; i < p * p; i++) g->H_f[i] = Hm[i];
        for (uint32_t j = 0u; j < p; j++) g->H_f[(size_t)j * p + j] += lam;
        char uplo = 'L';
        __LAPACK_int np = (__LAPACK_int)p, info = 0;
        spotrf_(&uplo, &np, g->H_f, &np, &info);
        if (info != 0) return BM_ERR_RANGE;
        spotri_(&uplo, &np, g->H_f, &np, &info);
        for (uint32_t j = 0u; j < p; j++) {
            float d = g->H_f[(size_t)j * p + j];
            se[j] = sqrtf(d > 0.0f ? d : 0.0f);
            zout[j] = se[j] > 0.0f ? (beta[j] / se[j]) : 0.0f;
        }
        met[3] = (float)it_done;
        return BM_OK;
    }

    if (cand == SC_ACC_10C) {
        // Accelerate cblas_sgemv + vForce vvexpf + 10c GCD weighting + cblas_ssyrk + $NEWLAPACK spotrf_/spotrs_
        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
        uint32_t it_done = 0u;
        for (uint32_t it = 0u; it <= max_it; it++) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)p, 1.0f, X,
                        (int)p, beta, 1, 0.0f, g->eta, 1);
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                int cnt = (int)(b - a);
                if (cnt <= 0) return;
                for (uint32_t i = a; i < b; i++) {
                    float e = g->eta[i];
                    g->mu[i] = e > 30.0f ? -30.0f : (e < -30.0f ? 30.0f : -e);
                }
                vvexpf(g->mu + a, g->mu + a, &cnt);
                for (uint32_t i = a; i < b; i++) {
                    float m = 1.0f / (1.0f + g->mu[i]);
                    g->mu[i] = m;
                    g->res[i] = y[i] - m;
                    float w = m * (1.0f - m);
                    if (w < 1e-12f) w = 1e-12f;
                    float sw = sqrtf(w);
                    const float *xi = X + (size_t)i * p;
                    float *xwi = g->Xw + (size_t)i * p;
                    for (uint32_t j = 0u; j < p; j++) xwi[j] = xi[j] * sw;
                }
            });
            cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)p, (int)n,
                        1.0f, g->Xw, (int)p, 0.0f, g->H_f, (int)p);
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)p, 1.0f, X,
                        (int)p, g->res, 1, 0.0f, g->g_f, 1);
            for (uint32_t j = 0u; j < p; j++) {
                g->H_f[(size_t)j * p + j] += lam;
                g->g_f[j] -= lam * beta[j];
            }
            // Note: RowMajor Lower == ColMajor Upper!
            char uplo = 'U';
            __LAPACK_int np = (__LAPACK_int)p, nrhs = 1, info = 0;
            spotrf_(&uplo, &np, g->H_f, &np, &info);
            if (info != 0) return BM_ERR_RANGE;
            if (it == max_it) break;
            spotrs_(&uplo, &np, &nrhs, g->H_f, &np, g->g_f, &np, &info);
            float ms = 0.0f, mbn = 1.0f;
            for (uint32_t j = 0u; j < p; j++) {
                beta[j] += g->g_f[j];
                if (fabsf(g->g_f[j]) > ms) ms = fabsf(g->g_f[j]);
                if (fabsf(beta[j]) > mbn) mbn = fabsf(beta[j]);
            }
            it_done = it + 1u;
            if (ms <= tol * mbn) { it = max_it - 1u; }
        }
        char uplo = 'U';
        __LAPACK_int np = (__LAPACK_int)p, info = 0;
        spotri_(&uplo, &np, g->H_f, &np, &info);
        for (uint32_t j = 0u; j < p; j++) {
            float d = g->H_f[(size_t)j * p + j];
            se[j] = sqrtf(d > 0.0f ? d : 0.0f);
            zout[j] = se[j] > 0.0f ? (beta[j] / se[j]) : 0.0f;
        }
        met[3] = (float)it_done;
        return BM_OK;
    }

    // Zero-malloc 10-core GCD scalar IRLS
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t it_done = 0u;
    for (uint32_t it = 0u; it <= max_it; it++) {
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
            uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
            double *Ht = g->H_parts + t * p * p;
            double *gt = g->g_parts + t * p;
            memset(Ht, 0, (size_t)p * p * sizeof(double));
            memset(gt, 0, (size_t)p * sizeof(double));
            for (uint32_t i = a; i < b; i++) {
                const float *xi = X + (size_t)i * p;
                double eta = 0.0;
                for (uint32_t j = 0u; j < p; j++) eta += (double)xi[j] * (double)beta[j];
                double m = eta >= 0.0 ? (1.0 / (1.0 + exp(-eta))) : (exp(eta) / (1.0 + exp(eta)));
                double sc = (double)y[i] - m;
                double w = fmax(m * (1.0 - m), 1e-12);
                for (uint32_t j = 0u; j < p; j++) {
                    double xj = (double)xi[j];
                    gt[j] += sc * xj;
                    double wxj = w * xj;
                    double *Hj = Ht + (size_t)j * p;
                    for (uint32_t k = 0u; k <= j; k++) Hj[k] += wxj * (double)xi[k];
                }
            }
        });
        memset(g->H_tot, 0, (size_t)p * p * sizeof(double));
        memset(g->g_tot, 0, (size_t)p * sizeof(double));
        for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) {
            const double *Ht = g->H_parts + (size_t)t * p * p;
            const double *gt = g->g_parts + (size_t)t * p;
            for (uint32_t j = 0u; j < p; j++) {
                g->g_tot[j] += gt[j];
                for (uint32_t k = 0u; k <= j; k++) {
                    g->H_tot[(size_t)j * p + k] += Ht[(size_t)j * p + k];
                }
            }
        }
        for (uint32_t j = 0u; j < p; j++) {
            g->g_tot[j] -= (double)lam * (double)beta[j];
            g->H_tot[(size_t)j * p + j] += (double)lam;
            for (uint32_t k = 0u; k < j; k++) {
                g->H_tot[(size_t)k * p + j] = g->H_tot[(size_t)j * p + k];
            }
        }
        if (!svs_chol_d(g->H_tot, p)) return BM_ERR_RANGE;
        if (it == max_it) break;
        svs_chol_solve_d(g->H_tot, g->g_tot, g->step_d, p);
        double ms = 0.0, mbn = 1.0;
        for (uint32_t j = 0u; j < p; j++) {
            beta[j] += (float)g->step_d[j];
            if (fabs(g->step_d[j]) > ms) ms = fabs(g->step_d[j]);
            if (fabs((double)beta[j]) > mbn) mbn = fabs((double)beta[j]);
        }
        it_done = it + 1u;
        if (ms <= (double)tol * mbn) { it = max_it - 1u; }
    }
    svs_chol_inv_diag_d(g->H_tot, g->step_d, g->col_d, p);
    for (uint32_t j = 0u; j < p; j++) {
        se[j] = (float)sqrt(fmax(g->step_d[j], 0.0));
        zout[j] = se[j] > 0.0f ? (beta[j] / se[j]) : 0.0f;
    }
    met[3] = (float)it_done;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2: Strong-Rule Elastic-Net Path Baselines (Accelerate + 10c GCD)
// ---------------------------------------------------------------------------

static bm_status svs_enet_base_run(svs_enet_state *e, svs_cand cand)
{
    const uint32_t n = e->n, p = e->p, L = e->L;
    const float *X = (const float *)e->X_b.contents;
    const float *y = (const float *)e->y_b.contents;
    const float *lams = (const float *)e->lam_b.contents;
    float *bp = (float *)e->bp_b.contents;
    float *ic = (float *)e->ic_b.contents;
    const float alpha = e->params.alpha;
    const float tol = e->params.tol;
    const uint32_t max_it = e->params.max_iters;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    double ysum = 0.0;
    if (cand == SC_ACC_10C) {
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)p, (int)n,
                    1.0f / (float)n, X, (int)p, 0.0f, e->G, (int)p);
        cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)p, 1.0f / (float)n,
                    X, (int)p, y, 1, 0.0f, e->c_vec, 1);
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
            uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
            double *xm = e->xm_parts + t * p;
            memset(xm, 0, (size_t)p * sizeof(double));
            double ys = 0.0;
            for (uint32_t i = a; i < b; i++) {
                ys += (double)y[i];
                const float *xi = X + (size_t)i * p;
                for (uint32_t j = 0u; j < p; j++) xm[j] += (double)xi[j];
            }
            e->ym_parts[t] = ys;
        });
        for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) ysum += e->ym_parts[t];
        for (uint32_t j = 0u; j < p; j++) {
            double s = 0.0;
            for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) s += e->xm_parts[t * p + j];
            e->xm[j] = (float)(s / (double)n);
        }
    } else {
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
            uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
            float *Gt = e->G_parts + t * p * p;
            double *ct = e->c_parts + t * p;
            double *xt = e->xm_parts + t * p;
            memset(Gt, 0, (size_t)p * p * sizeof(float));
            memset(ct, 0, (size_t)p * sizeof(double));
            memset(xt, 0, (size_t)p * sizeof(double));
            double ys = 0.0;
            for (uint32_t i = a; i < b; i++) {
                double yi = (double)y[i];
                ys += yi;
                const float *xi = X + (size_t)i * p;
                for (uint32_t u = 0u; u < p; u++) {
                    float xu = xi[u];
                    ct[u] += (double)xu * yi;
                    xt[u] += (double)xu;
                    float *Gu = Gt + (size_t)u * p;
                    for (uint32_t v = 0u; v <= u; v++) Gu[v] += xu * xi[v];
                }
            }
            e->ym_parts[t] = ys;
        });
        for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) ysum += e->ym_parts[t];
        const double inv_n = 1.0 / (double)n;
        for (uint32_t j = 0u; j < p; j++) {
            double sc = 0.0, sx = 0.0;
            for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) {
                sc += e->c_parts[t * p + j];
                sx += e->xm_parts[t * p + j];
            }
            e->c_vec[j] = (float)(sc * inv_n);
            e->xm[j] = (float)(sx * inv_n);
        }
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                double s = 0.0;
                for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) {
                    s += (double)e->G_parts[(size_t)t * p * p + (size_t)u * p + v];
                }
                e->G[(size_t)u * p + v] = (float)(s * inv_n);
            }
        }
    }

    float y_mean = (float)(ysum / (double)n);
    for (uint32_t j = 0u; j < p; j++) {
        float v = e->G[(size_t)j * p + j] - e->xm[j] * e->xm[j];
        e->xs[j] = v > 1e-12f ? sqrtf(v) : 0.0f;
        e->c_vec[j] = e->xs[j] > 0.0f ? ((e->c_vec[j] - e->xm[j] * y_mean) / e->xs[j]) : 0.0f;
    }
    for (uint32_t u = 0u; u < p; u++) {
        float su = e->xs[u], mu = e->xm[u];
        for (uint32_t v = 0u; v <= u; v++) {
            float sv = e->xs[v], mv = e->xm[v];
            float val = (su > 0.0f && sv > 0.0f)
                            ? ((e->G[(size_t)u * p + v] - mu * mv) / (su * sv))
                            : 0.0f;
            e->G[(size_t)u * p + v] = val;
            e->G[(size_t)v * p + u] = val;
        }
    }

    // Strong-rule active-set covariance-update Coordinate Descent
    memset(e->beta, 0, (size_t)p * sizeof(float));
    memcpy(e->grad, e->c_vec, (size_t)p * sizeof(float));
    memset(e->in_act, 0, p);
    uint32_t n_act = 0u;
    for (uint32_t l = 0u; l < L; l++) {
        float lam = lams[l], l1 = lam * alpha, l2 = lam * (1.0f - alpha);
        float thr = (l > 0u && lam <= lams[l - 1u])
                        ? fmaxf(0.0f, alpha * (2.0f * lam - lams[l - 1u]))
                        : l1;
        for (uint32_t j = 0u; j < p; j++) {
            if (!e->in_act[j] && fabsf(e->grad[j]) >= thr) {
                e->in_act[j] = 1u;
                e->active[n_act++] = j;
            }
        }
        uint32_t it_l = 0u;
        for (;;) {
            while (it_l < max_it) {
                float md = 0.0f;
                for (uint32_t ai = 0u; ai < n_act; ai++) {
                    uint32_t j = e->active[ai];
                    if (e->xs[j] == 0.0f) continue;
                    float gjj = e->G[(size_t)j * p + j];
                    float ob = e->beta[j];
                    float z = e->grad[j] + gjj * ob;
                    float st = z > l1 ? (z - l1) : (z < -l1 ? (z + l1) : 0.0f);
                    float nb = st / (gjj + l2);
                    float dl = nb - ob;
                    if (dl != 0.0f) {
                        e->beta[j] = nb;
                        if (fabsf(dl) > md) md = fabsf(dl);
                        const float *Gj = e->G + (size_t)j * p;
                        if (cand == SC_ACC_10C) {
                            cblas_saxpy((int)p, -dl, Gj, 1, e->grad, 1);
                        } else {
                            for (uint32_t k = 0u; k < p; k++) e->grad[k] -= dl * Gj[k];
                        }
                    }
                }
                it_l++;
                if (md <= tol) break;
            }
            // Exact gradient refresh & full-feature KKT check
            memcpy(e->grad, e->c_vec, (size_t)p * sizeof(float));
            for (uint32_t ai = 0u; ai < n_act; ai++) {
                uint32_t j = e->active[ai];
                float bj = e->beta[j];
                if (bj != 0.0f) {
                    const float *Gj = e->G + (size_t)j * p;
                    if (cand == SC_ACC_10C) {
                        cblas_saxpy((int)p, -bj, Gj, 1, e->grad, 1);
                    } else {
                        for (uint32_t k = 0u; k < p; k++) e->grad[k] -= bj * Gj[k];
                    }
                }
            }
            uint32_t viol = 0u;
            for (uint32_t j = 0u; j < p; j++) {
                if (e->xs[j] == 0.0f) continue;
                float bj = e->beta[j];
                if (bj == 0.0f) {
                    if (fabsf(e->grad[j]) > l1 + tol) {
                        if (!e->in_act[j]) { e->in_act[j] = 1u; e->active[n_act++] = j; }
                        viol++;
                    }
                } else {
                    float sg = bj > 0.0f ? 1.0f : -1.0f;
                    if (fabsf(e->grad[j] - l2 * bj - l1 * sg) > tol * (1.0f + fabsf(bj))) viol++;
                }
            }
            if (viol == 0u || it_l >= max_it) break;
        }
        float *dst = bp + (size_t)l * p;
        double icv = (double)y_mean;
        for (uint32_t j = 0u; j < p; j++) {
            float bv = e->xs[j] > 0.0f ? (e->beta[j] / e->xs[j]) : 0.0f;
            dst[j] = bv;
            icv -= (double)e->xm[j] * (double)bv;
        }
        ic[l] = (float)icv;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3: Cox Proportional-Hazards Baselines (vForce+Accelerate + 10c GCD)
// ---------------------------------------------------------------------------

static inline uint32_t svs_f32_asc_key(float f)
{
    uint32_t u = 0u;
    if (f == 0.0f) f = 0.0f;
    memcpy(&u, &f, 4u);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static void svs_radix_sort_cox(svs_cox_rec *a, svs_cox_rec *tmp, uint32_t n)
{
    uint32_t cnt[256];
    // 1-bit event ASC
    uint32_t c0 = 0u;
    for (uint32_t i = 0u; i < n; i++) if (a[i].event == 0u) c0++;
    uint32_t o0 = 0u, o1 = c0;
    for (uint32_t i = 0u; i < n; i++) tmp[a[i].event == 0u ? o0++ : o1++] = a[i];
    svs_cox_rec *src = tmp, *dst = a;
    for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
        memset(cnt, 0, sizeof cnt);
        for (uint32_t i = 0u; i < n; i++) cnt[(~svs_f32_asc_key(src[i].time) >> sh) & 0xFFu]++;
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 256u; b++) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t bk = (~svs_f32_asc_key(src[i].time) >> sh) & 0xFFu;
            dst[cnt[bk]++] = src[i];
        }
        svs_cox_rec *sw = src; src = dst; dst = sw;
    }
    if (src != a) memcpy(a, src, (size_t)n * sizeof(svs_cox_rec));
}

static bm_status svs_cox_base_run(svs_cox_state *c, svs_cand cand)
{
    const uint32_t n = c->n, p = c->p;
    const float *X = (const float *)c->X_b.contents;
    const float *tm = (const float *)c->tm_b.contents;
    const uint32_t *ev = (const uint32_t *)c->ev_b.contents;
    float *beta_out = (float *)c->beta_b.contents;
    float *se_out = (float *)c->se_b.contents;
    float *met_out = (float *)c->met_b.contents;
    const float lam = c->params.l2_penalty;
    const uint32_t max_it = c->params.max_iters;
    const double tol = (double)c->params.tol;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t i = 0u; i < n; i++) {
        c->recs[i].time = tm[i];
        c->recs[i].event = ev[i];
        c->recs[i].orig_idx = i;
    }
    svs_radix_sort_cox(c->recs, c->recs_tmp, n);

    uint32_t n_blocks = 0u;
    for (uint32_t i = 0u; i < n;) {
        uint32_t j = i + 1u;
        while (j < n && c->recs[j].time == c->recs[i].time) j++;
        c->blk_a[n_blocks] = i;
        c->blk_b[n_blocks] = j;
        n_blocks++;
        i = j;
    }
    // Center X and gather Xc
    memset(c->xmean, 0, (size_t)p * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        const float *xi = X + (size_t)i * p;
        for (uint32_t j = 0u; j < p; j++) c->xmean[j] += xi[j];
    }
    for (uint32_t j = 0u; j < p; j++) c->xmean[j] /= (float)n;
    dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
        uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
        for (uint32_t i = a; i < b; i++) {
            const float *src = X + (size_t)c->recs[i].orig_idx * p;
            float *dst = c->Xc + (size_t)i * p;
            for (uint32_t j = 0u; j < p; j++) dst[j] = src[j] - c->xmean[j];
        }
    });

    float beta_f[BM_STAT_MAX_COX_P];
    const float *beta_ptr = beta_f;
    memset(beta_f, 0, (size_t)p * sizeof(float));
    double ll = 0.0;
    uint32_t it_done = 0u;

    for (uint32_t it = 0u; it <= max_it; it++) {
        if (cand == SC_VFORCE_10C) {
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)p, 1.0f,
                        c->Xc, (int)p, beta_f, 1, 0.0f, c->eta, 1);
        } else {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = a; i < b; i++) {
                    const float *xi = c->Xc + (size_t)i * p;
                    float e = 0.0f;
                    for (uint32_t j = 0u; j < p; j++) e += xi[j] * beta_ptr[j];
                    c->eta[i] = e;
                }
            });
        }
        float emax = -FLT_MAX;
        for (uint32_t i = 0u; i < n; i++) if (c->eta[i] > emax) emax = c->eta[i];
        if (cand == SC_VFORCE_10C) {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                int cnt = (int)(b - a);
                if (cnt <= 0) return;
                for (uint32_t i = a; i < b; i++) {
                    float d = c->eta[i] - emax;
                    c->ew[i] = d < -80.0f ? -80.0f : d;
                }
                vvexpf(c->ew + a, c->ew + a, &cnt);
            });
        } else {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = a; i < b; i++) {
                    float d = c->eta[i] - emax;
                    c->ew[i] = d < -80.0f ? 0.0f : expf(d);
                }
            });
        }
        // Prefix scan s0, d0, s1, d1 + Efron alpha/gamma
        double S0 = 0.0;
        double S1_run[BM_STAT_MAX_COX_P];
        memset(S1_run, 0, (size_t)p * sizeof(double));
        ll = 0.0;
        for (uint32_t m = 0u; m < n_blocks; m++) {
            uint32_t a = c->blk_a[m], b = c->blk_b[m], dm = 0u;
            double D0 = 0.0, eev = 0.0;
            double *D1m = c->D1_blk + (size_t)m * p;
            memset(D1m, 0, (size_t)p * sizeof(double));
            for (uint32_t i = a; i < b; i++) {
                double ei = (double)c->ew[i];
                S0 += ei;
                const float *xi = c->Xc + (size_t)i * p;
                for (uint32_t j = 0u; j < p; j++) S1_run[j] += ei * (double)xi[j];
                if (c->recs[i].event != 0u) {
                    dm++; D0 += ei; eev += (double)c->eta[i] - (double)emax;
                    for (uint32_t j = 0u; j < p; j++) D1m[j] += ei * (double)xi[j];
                }
            }
            c->S0_blk[m] = S0; c->D0_blk[m] = D0;
            memcpy(c->S1_blk + (size_t)m * p, S1_run, (size_t)p * sizeof(double));
            double am = 0.0, gm = 0.0;
            if (dm > 0u) {
                ll += eev;
                for (uint32_t l = 0u; l < dm; l++) {
                    double f = (double)l / (double)dm;
                    double A0 = S0 - f * D0;
                    ll -= log(A0);
                    double inv = 1.0 / A0;
                    am += inv; gm += f * inv;
                }
            }
            c->alpha_blk[m] = am; c->gamma_blk[m] = gm;
        }
        double cum_a = 0.0;
        for (uint32_t mm = n_blocks; mm > 0u; mm--) {
            uint32_t m = mm - 1u;
            cum_a += c->alpha_blk[m];
            double gm = c->gamma_blk[m];
            for (uint32_t i = c->blk_a[m]; i < c->blk_b[m]; i++) {
                double w = (double)c->ew[i] * (cum_a - (c->recs[i].event ? gm : 0.0));
                if (w < 0.0) w = 0.0;
                c->weff[i] = (float)w;
                c->delta_s[i] = (float)((c->recs[i].event ? 1.0 : 0.0) - w);
            }
        }
        // Compute primary H1 + score + Hsub
        if (cand == SC_VFORCE_10C) {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                for (uint32_t i = a; i < b; i++) {
                    float sw = sqrtf(c->weff[i]);
                    const float *xi = c->Xc + (size_t)i * p;
                    float *xwi = c->Xw + (size_t)i * p;
                    for (uint32_t j = 0u; j < p; j++) xwi[j] = xi[j] * sw;
                }
            });
            cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)p, (int)n,
                        1.0f, c->Xw, (int)p, 0.0f, c->H_f, (int)p);
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)p, 1.0f,
                        c->Xc, (int)p, c->delta_s, 1, 0.0f, c->g_f, 1);
            for (uint32_t u = 0u; u < p; u++) {
                c->g_tot[u] = (double)c->g_f[u] - (double)lam * (double)beta_f[u];
                for (uint32_t v = 0u; v <= u; v++) {
                    c->H_tot[(size_t)u * p + v] = (double)c->H_f[(size_t)u * p + v];
                }
            }
        } else {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
                uint32_t b = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
                double *Ht = c->H_parts + t * p * p;
                double *gt = c->g_parts + t * p;
                memset(Ht, 0, (size_t)p * p * sizeof(double));
                memset(gt, 0, (size_t)p * sizeof(double));
                for (uint32_t i = a; i < b; i++) {
                    const float *xi = c->Xc + (size_t)i * p;
                    double ds = (double)c->delta_s[i], wi = (double)c->weff[i];
                    for (uint32_t u = 0u; u < p; u++) {
                        double xu = (double)xi[u];
                        gt[u] += ds * xu;
                        double wxu = wi * xu;
                        double *Hu = Ht + (size_t)u * p;
                        for (uint32_t v = 0u; v <= u; v++) Hu[v] += wxu * (double)xi[v];
                    }
                }
            });
            memset(c->H_tot, 0, (size_t)p * p * sizeof(double));
            memset(c->g_tot, 0, (size_t)p * sizeof(double));
            for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) {
                const double *Ht = c->H_parts + (size_t)t * p * p;
                const double *gt = c->g_parts + (size_t)t * p;
                for (uint32_t u = 0u; u < p; u++) {
                    c->g_tot[u] += gt[u];
                    for (uint32_t v = 0u; v <= u; v++) c->H_tot[(size_t)u * p + v] += Ht[(size_t)u * p + v];
                }
            }
            for (uint32_t u = 0u; u < p; u++) c->g_tot[u] -= (double)lam * (double)beta_f[u];
        }
        // Parallel Hsub subtraction
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t m0 = (uint32_t)(((uint64_t)n_blocks * t) / SVS_CPU_THREADS);
            uint32_t m1 = (uint32_t)(((uint64_t)n_blocks * (t + 1u)) / SVS_CPU_THREADS);
            double *Ht = c->H_parts + t * p * p;
            memset(Ht, 0, (size_t)p * p * sizeof(double));
            for (uint32_t m = m0; m < m1; m++) {
                uint32_t a = c->blk_a[m], b = c->blk_b[m], dm = 0u;
                for (uint32_t i = a; i < b; i++) dm += c->recs[i].event;
                if (dm == 0u) continue;
                double S0m = c->S0_blk[m], D0m = c->D0_blk[m];
                const double *s1_v = c->S1_blk + (size_t)m * p;
                const double *d1_v = c->D1_blk + (size_t)m * p;
                double css = 0.0, csd = 0.0, cdd = 0.0;
                for (uint32_t l = 0u; l < dm; l++) {
                    double f = (double)l / (double)dm;
                    double A0 = S0m - f * D0m;
                    double inv2 = 1.0 / (A0 * A0);
                    css += inv2; csd += f * inv2; cdd += f * f * inv2;
                }
                for (uint32_t u = 0u; u < p; u++) {
                    double su = s1_v[u], du = d1_v[u];
                    double *Hu = Ht + (size_t)u * p;
                    for (uint32_t v = 0u; v <= u; v++) {
                        Hu[v] += css * su * s1_v[v] - csd * (su * d1_v[v] + du * s1_v[v]) + cdd * du * d1_v[v];
                    }
                }
            }
        });
        for (uint32_t t = 0u; t < SVS_CPU_THREADS; t++) {
            const double *Ht = c->H_parts + (size_t)t * p * p;
            for (uint32_t u = 0u; u < p; u++) {
                for (uint32_t v = 0u; v <= u; v++) c->H_tot[(size_t)u * p + v] -= Ht[(size_t)u * p + v];
            }
        }
        for (uint32_t u = 0u; u < p; u++) {
            c->H_tot[(size_t)u * p + u] += (double)lam;
            for (uint32_t v = 0u; v < u; v++) c->H_tot[(size_t)v * p + u] = c->H_tot[(size_t)u * p + v];
        }
        if (!svs_chol_d(c->H_tot, p)) return BM_ERR_RANGE;
        if (it == max_it) break;
        svs_chol_solve_d(c->H_tot, c->g_tot, c->step_d, p);
        double ms = 0.0, mbn = 1.0;
        for (uint32_t j = 0u; j < p; j++) {
            beta_f[j] += (float)c->step_d[j];
            if (fabs(c->step_d[j]) > ms) ms = fabs(c->step_d[j]);
            if (fabs((double)beta_f[j]) > mbn) mbn = fabs((double)beta_f[j]);
        }
        it_done = it + 1u;
        if (ms <= tol * mbn) { it = max_it - 1u; }
    }

    memcpy(beta_out, beta_f, (size_t)p * sizeof(float));
    svs_chol_inv_diag_d(c->H_tot, c->step_d, c->col_d, p);
    for (uint32_t j = 0u; j < p; j++) se_out[j] = (float)sqrt(fmax(c->step_d[j], 0.0));

    // Exact O(N log N) Fenwick C-index (zero malloc)
    uint32_t cnt[256];
    for (uint32_t i = 0u; i < n; i++) {
        c->eta_rank_val[i] = c->eta[i];
        c->eta_rank_pos[i] = i;
    }
    float *vs = c->eta_rank_val, *vd = c->eta_tmp_val;
    uint32_t *ps = c->eta_rank_pos, *pd = c->eta_tmp_pos;
    for (uint32_t sh = 0u; sh < 32u; sh += 8u) {
        memset(cnt, 0, sizeof cnt);
        for (uint32_t i = 0u; i < n; i++) cnt[(svs_f32_asc_key(vs[i]) >> sh) & 0xFFu]++;
        uint32_t acc = 0u;
        for (uint32_t b = 0u; b < 256u; b++) { uint32_t cc = cnt[b]; cnt[b] = acc; acc += cc; }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t bk = (svs_f32_asc_key(vs[i]) >> sh) & 0xFFu;
            uint32_t d = cnt[bk]++;
            vd[d] = vs[i]; pd[d] = ps[i];
        }
        float *sv = vs; vs = vd; vd = sv;
        uint32_t *sp = ps; ps = pd; pd = sp;
    }
    uint32_t *rank_of = pd; // reuse tmp_pos
    uint32_t cur_r = 1u;
    rank_of[ps[0]] = 1u;
    for (uint32_t i = 1u; i < n; i++) {
        if (vs[i] != vs[i - 1u]) cur_r++;
        rank_of[ps[i]] = cur_r;
    }
    memset(c->bit, 0, ((size_t)cur_r + 1u) * sizeof(uint32_t));
    double conc = 0.0, tied = 0.0, comp = 0.0;
    uint32_t inserted = 0u;
    for (uint32_t m = 0u; m < n_blocks; m++) {
        uint32_t a = c->blk_a[m], b = c->blk_b[m];
        for (uint32_t i = a; i < b; i++) {
            if (c->recs[i].event == 0u) {
                for (uint32_t idx = rank_of[i]; idx <= cur_r; idx += idx & (~idx + 1u)) c->bit[idx]++;
                inserted++;
            }
        }
        for (uint32_t i = a; i < b; i++) {
            if (c->recs[i].event != 0u) {
                uint32_t r = rank_of[i];
                uint32_t s_le = 0u, s_lt = 0u;
                for (uint32_t idx = r; idx > 0u; idx -= idx & (~idx + 1u)) s_le += c->bit[idx];
                for (uint32_t idx = r - 1u; idx > 0u; idx -= idx & (~idx + 1u)) s_lt += c->bit[idx];
                conc += (double)s_lt;
                tied += (double)(s_le - s_lt);
                comp += (double)inserted;
            }
        }
        for (uint32_t i = a; i < b; i++) {
            if (c->recs[i].event != 0u) {
                for (uint32_t idx = rank_of[i]; idx <= cur_r; idx += idx & (~idx + 1u)) c->bit[idx]++;
                inserted++;
            }
        }
    }
    met_out[0] = (float)ll;
    met_out[1] = comp > 0.0 ? (float)((conc + 0.5 * tied) / comp) : 0.5f;
    met_out[2] = 0.0f;
    met_out[3] = (float)it_done;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4: Ordinary Spatial Kriging Baselines (MPSGraph, Accelerate, 10c GCD)
// ---------------------------------------------------------------------------

static int svs_build_mps_krig(svs_krig_state *k)
{
    @autoreleasepool {
        MPSGraph *gr = [[MPSGraph alloc] init];
        const uint32_t n = k->n, mb = k->mb;
        NSArray<NSNumber *> *shOc = @[@(n), @2];
        NSArray<NSNumber *> *shQc = @[@(mb), @2];
        NSArray<NSNumber *> *shLi = @[@(n), @(n)];
        NSArray<NSNumber *> *shAw = @[@(n), @1];
        NSArray<NSNumber *> *shVf = @[@(n), @1];
        NSArray<NSNumber *> *shOut = @[@(mb), @1];

        MPSGraphTensor *tOc = [gr placeholderWithShape:shOc dataType:MPSDataTypeFloat32 name:@"oc"];
        MPSGraphTensor *tQc = [gr placeholderWithShape:shQc dataType:MPSDataTypeFloat32 name:@"qc"];
        MPSGraphTensor *tLi = [gr placeholderWithShape:shLi dataType:MPSDataTypeFloat32 name:@"Li"];
        MPSGraphTensor *tAw = [gr placeholderWithShape:shAw dataType:MPSDataTypeFloat32 name:@"aw"];
        MPSGraphTensor *tVf = [gr placeholderWithShape:shVf dataType:MPSDataTypeFloat32 name:@"vf"];

        // Pairwise squared distance [n, mb] = ||oc||^2 + ||qc||^2 - 2 * oc @ qc^T
        MPSGraphTensor *oc2 = [gr reductionSumWithTensor:[gr squareWithTensor:tOc name:nil] axis:1 name:nil]; // [n,1]
        MPSGraphTensor *qc2 = [gr transposeTensor:[gr reductionSumWithTensor:[gr squareWithTensor:tQc name:nil] axis:1 name:nil]
                                        dimension:0 withDimension:1 name:nil]; // [1,mb]
        MPSGraphTensor *qcT = [gr transposeTensor:tQc dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *cross = [gr matrixMultiplicationWithPrimaryTensor:tOc secondaryTensor:qcT name:nil];
        MPSGraphTensor *m2 = [gr constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *zero = [gr constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *d2 = [gr maximumWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr additionWithPrimaryTensor:oc2 secondaryTensor:qc2 name:nil]
                                                                        secondaryTensor:[gr multiplicationWithPrimaryTensor:m2 secondaryTensor:cross name:nil]
                                                                                   name:nil]
                                          secondaryTensor:zero name:nil];
        MPSGraphTensor *dist = [gr squareRootWithTensor:d2 name:@"dist"];
        MPSGraphTensor *negInvR = [gr constantWithScalar:(-1.0 / (double)k->params.range) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sill = [gr constantWithScalar:(double)k->params.sill dataType:MPSDataTypeFloat32];
        MPSGraphTensor *Ksq = [gr multiplicationWithPrimaryTensor:sill
                                                  secondaryTensor:[gr exponentWithTensor:[gr multiplicationWithPrimaryTensor:dist secondaryTensor:negInvR name:nil] name:nil]
                                                             name:@"Ksq"];
        // A = Linv @ Ksq [n, mb]
        MPSGraphTensor *A = [gr matrixMultiplicationWithPrimaryTensor:tLi secondaryTensor:Ksq name:@"A"];
        // pred_k = Ksq^T @ alpha_w [mb, 1]
        MPSGraphTensor *KsqT = [gr transposeTensor:Ksq dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *pred_k = [gr matrixMultiplicationWithPrimaryTensor:KsqT secondaryTensor:tAw name:@"pred_k"];
        // asq = sum_i A^2 [1, mb] -> [mb, 1]
        MPSGraphTensor *asq = [gr transposeTensor:[gr reductionSumWithTensor:[gr squareWithTensor:A name:nil] axis:0 name:nil]
                                        dimension:0 withDimension:1 name:nil];
        // vfa = Vf^T @ A [1, mb] -> [mb, 1]
        MPSGraphTensor *vfT = [gr transposeTensor:tVf dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *vfa = [gr transposeTensor:[gr matrixMultiplicationWithPrimaryTensor:vfT secondaryTensor:A name:nil]
                                        dimension:0 withDimension:1 name:nil];
        // Return pred_k, asq, vfa -> host adds bgls and lagrange term (tiny O(mb))!
        NSArray<MPSGraphTensor *> *feeds = @[tOc, tQc, tLi, tAw, tVf];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:shOc dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shQc dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shLi dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shAw dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shVf dataType:MPSDataTypeFloat32],
        ];
        // Actually pack asq and vfa into vr_ch ([2, mb])? Even simpler: 2 targets: pred_k and var_raw!
        // Compute full var inside MPSGraph using vf2 = sum(vf^2)!
        MPSGraphTensor *one = [gr constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *vf2 = [gr reductionSumWithTensor:[gr squareWithTensor:tVf name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *u = [gr subtractionWithPrimaryTensor:one secondaryTensor:vfa name:nil];
        MPSGraphTensor *lagr = [gr divisionWithPrimaryTensor:[gr squareWithTensor:u name:nil] secondaryTensor:vf2 name:nil];
        MPSGraphTensor *var_out = [gr maximumWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr subtractionWithPrimaryTensor:sill secondaryTensor:asq name:nil]
                                                                             secondaryTensor:lagr name:nil]
                                               secondaryTensor:zero name:@"var"];
        NSArray<MPSGraphTensor *> *targets = @[pred_k, var_out];
        if (!svs_bundle_compile(&k->mps, gr, feeds, ftypes, targets)) return 0;
        MPSGraphTensorData *tdOc = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->oc_b shape:shOc dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdQc = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_qc_ch shape:shQc dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdLi = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_Linv shape:shLi dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdAw = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_aw shape:shAw dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdVf = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_vf shape:shVf dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdPr = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_pr_ch shape:shOut dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdVr = [[MPSGraphTensorData alloc] initWithMTLBuffer:k->mps_vr_ch shape:shOut dataType:MPSDataTypeFloat32];
        if (!svs_args_bind(&k->mps_a, &k->mps, @[tdOc, tdQc, tdLi, tdAw, tdVf], @[tdPr, tdVr])) {
            svs_mps_bundle_clear(&k->mps);
            return 0;
        }
        return 1;
    }
}

static bm_status svs_krig_base_run(svs_krig_state *k, svs_cand cand)
{
    const uint32_t n = k->n, m = k->m;
    const float *oc = (const float *)k->oc_b.contents;
    const float *ov = (const float *)k->ov_b.contents;
    const float *qc = (const float *)k->qc_b.contents;
    float *pr = (float *)k->pr_b.contents;
    float *vr = (float *)k->vr_b.contents;
    const float sill = k->params.sill, rng = k->params.range, nug = k->params.nugget;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Assemble K[n x n] (10-core GCD + optional vForce)
    dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
        for (uint32_t i = r0; i < r1; i++) {
            float x0 = oc[i * 2u], y0 = oc[i * 2u + 1u];
            float *Ki = k->L + (size_t)i * n;
            for (uint32_t j = 0u; j < n; j++) {
                if (i == j) Ki[j] = sill + nug;
                else {
                    float dx = x0 - oc[j * 2u], dy = y0 - oc[j * 2u + 1u];
                    Ki[j] = -(sqrtf(dx * dx + dy * dy) / rng);
                }
            }
            if (cand != SC_GCD_10C) {
                int cnt = (int)n;
                vvexpf(Ki, Ki, &cnt);
                for (uint32_t j = 0u; j < n; j++) Ki[j] = (i == j) ? (sill + nug) : (sill * Ki[j]);
            } else {
                for (uint32_t j = 0u; j < n; j++) Ki[j] = (i == j) ? (sill + nug) : (sill * expf(Ki[j]));
            }
        }
    });

    // 2. Factor K = L L^T
    if (cand != SC_GCD_10C) {
        // RowMajor Lower == ColMajor Upper
        char uplo = 'U';
        __LAPACK_int nn = (__LAPACK_int)n, info = 0;
        spotrf_(&uplo, &nn, k->L, &nn, &info);
        if (info != 0) return BM_ERR_RANGE;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = i + 1u; j < n; j++) k->L[(size_t)i * n + j] = 0.0f;
        }
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            float *Li = k->L + (size_t)i * n;
            for (uint32_t j = 0u; j <= i; j++) {
                float s = Li[j];
                const float *Lj = k->L + (size_t)j * n;
                for (uint32_t kk = 0u; kk < j; kk++) s -= Li[kk] * Lj[kk];
                if (i == j) {
                    if (!(s > 0.0f)) return BM_ERR_RANGE;
                    Li[i] = sqrtf(s);
                } else Li[j] = s / Lj[j];
            }
            for (uint32_t j = i + 1u; j < n; j++) Li[j] = 0.0f;
        }
    }

    // 3. GLS Ordinary Kriging (trend_order == 0 -> Vf = L^{-1} 1, vz = L^{-1} z)
    for (uint32_t i = 0u; i < n; i++) { k->Vf[i] = 1.0f; k->alpha_w[i] = ov[i]; }
    if (cand != SC_GCD_10C) {
        cblas_strsv(CblasRowMajor, CblasLower, CblasNoTrans, CblasNonUnit, (int)n, k->L, (int)n, k->Vf, 1);
        cblas_strsv(CblasRowMajor, CblasLower, CblasNoTrans, CblasNonUnit, (int)n, k->L, (int)n, k->alpha_w, 1);
    } else {
        for (uint32_t i = 0u; i < n; i++) {
            const float *Li = k->L + (size_t)i * n;
            float sf = k->Vf[i], sz = k->alpha_w[i];
            for (uint32_t kk = 0u; kk < i; kk++) { sf -= Li[kk] * k->Vf[kk]; sz -= Li[kk] * k->alpha_w[kk]; }
            k->Vf[i] = sf / Li[i];
            k->alpha_w[i] = sz / Li[i];
        }
    }
    double vf2 = 0.0, vfz = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        vf2 += (double)k->Vf[i] * (double)k->Vf[i];
        vfz += (double)k->Vf[i] * (double)k->alpha_w[i];
    }
    float bgls = (float)(vfz / vf2);
    for (uint32_t i = 0u; i < n; i++) k->alpha_w[i] -= k->Vf[i] * bgls;
    if (cand != SC_GCD_10C) {
        cblas_strsv(CblasRowMajor, CblasLower, CblasTrans, CblasNonUnit, (int)n, k->L, (int)n, k->alpha_w, 1);
    } else {
        for (uint32_t ii = n; ii > 0u; ii--) {
            uint32_t i = ii - 1u;
            float s = k->alpha_w[i];
            for (uint32_t kk = i + 1u; kk < n; kk++) s -= k->L[(size_t)kk * n + i] * k->alpha_w[kk];
            k->alpha_w[i] = s / k->L[(size_t)i * n + i];
        }
    }

    if (cand == SC_MPSG_EXL1 || cand == SC_MPSG_EXL0 || cand == SC_MPSG_L1 ||
        cand == SC_MPSG_L0) {
        // Compute Linv via $NEWLAPACK strtri_ (ColMajor Upper == RowMajor Lower)
        memcpy(k->mps_Linv.contents, k->L, (size_t)n * n * sizeof(float));
        char uplo = 'U', diag = 'N';
        __LAPACK_int nn = (__LAPACK_int)n, info = 0;
        strtri_(&uplo, &diag, &nn, (float *)k->mps_Linv.contents, &nn, &info);
        if (info != 0) return BM_ERR_RANGE;
        memcpy(k->mps_aw.contents, k->alpha_w, (size_t)n * sizeof(float));
        memcpy(k->mps_vf.contents, k->Vf, (size_t)n * sizeof(float));
        for (uint32_t q0 = 0u; q0 < m; q0 += k->mb) {
            uint32_t cnt = (m - q0) < k->mb ? (m - q0) : k->mb;
            memcpy(k->mps_qc_ch.contents, qc + (size_t)q0 * 2u, (size_t)cnt * 2u * sizeof(float));
            if (cnt < k->mb) {
                memset((float *)k->mps_qc_ch.contents + (size_t)cnt * 2u, 0,
                       (size_t)(k->mb - cnt) * 2u * sizeof(float));
            }
            bm_status st = svs_mps_run(&k->mps, &k->mps_a, cand);
            if (st != BM_OK) return st;
            const float *p_ch = (const float *)k->mps_pr_ch.contents;
            const float *v_ch = (const float *)k->mps_vr_ch.contents;
            for (uint32_t j = 0u; j < cnt; j++) {
                pr[q0 + j] = bgls + p_ch[j];
                vr[q0 + j] = v_ch[j];
            }
        }
        return BM_OK;
    }

    // Chunked query solve for acc.10c & gcd.10c (mb <= 1024)
    const uint32_t mb_step = 1024u;
    for (uint32_t q0 = 0u; q0 < m; q0 += mb_step) {
        uint32_t cnt = (m - q0) < mb_step ? (m - q0) : mb_step;
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t i0 = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
            uint32_t i1 = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
            for (uint32_t i = i0; i < i1; i++) {
                float x0 = oc[i * 2u], y0 = oc[i * 2u + 1u];
                float *Kr = k->Ksq + (size_t)i * cnt;
                for (uint32_t j = 0u; j < cnt; j++) {
                    float dx = x0 - qc[(q0 + j) * 2u], dy = y0 - qc[(q0 + j) * 2u + 1u];
                    Kr[j] = -(sqrtf(dx * dx + dy * dy) / rng);
                }
                if (cand == SC_ACC_10C) {
                    int cc = (int)cnt;
                    vvexpf(Kr, Kr, &cc);
                    for (uint32_t j = 0u; j < cnt; j++) Kr[j] *= sill;
                } else {
                    for (uint32_t j = 0u; j < cnt; j++) Kr[j] = sill * expf(Kr[j]);
                }
                memcpy(k->A_mat + (size_t)i * cnt, Kr, (size_t)cnt * sizeof(float));
            }
        });
        if (cand == SC_ACC_10C) {
            cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                        CblasNonUnit, (int)n, (int)cnt, 1.0f, k->L, (int)n,
                        k->A_mat, (int)cnt);
        } else {
            dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t j0 = (uint32_t)(((uint64_t)cnt * t) / SVS_CPU_THREADS);
                uint32_t j1 = (uint32_t)(((uint64_t)cnt * (t + 1u)) / SVS_CPU_THREADS);
                for (uint32_t j = j0; j < j1; j++) {
                    for (uint32_t i = 0u; i < n; i++) {
                        const float *Li = k->L + (size_t)i * n;
                        float s = k->A_mat[(size_t)i * cnt + j];
                        for (uint32_t kk = 0u; kk < i; kk++) s -= Li[kk] * k->A_mat[(size_t)kk * cnt + j];
                        k->A_mat[(size_t)i * cnt + j] = s / Li[i];
                    }
                }
            });
        }
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t j0 = (uint32_t)(((uint64_t)cnt * t) / SVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)cnt * (t + 1u)) / SVS_CPU_THREADS);
            for (uint32_t j = j0; j < j1; j++) {
                float p_acc = bgls, asq = 0.0f, vfa = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float kij = k->Ksq[(size_t)i * cnt + j];
                    float aij = k->A_mat[(size_t)i * cnt + j];
                    p_acc += kij * k->alpha_w[i];
                    asq += aij * aij;
                    vfa += k->Vf[i] * aij;
                }
                float u = 1.0f - vfa;
                float kv = sill - asq + (u * u) / (float)vf2;
                pr[q0 + j] = p_acc;
                vr[q0 + j] = kv > 0.0f ? kv : 0.0f;
            }
        });
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5: Batched Spectral LMM REML Baselines (MPSGraph, Accelerate, 10c GCD)
// ---------------------------------------------------------------------------

static int svs_build_mps_lmm(svs_lmm_state *l)
{
    @autoreleasepool {
        MPSGraph *gr = [[MPSGraph alloc] init];
        const uint32_t B = l->B, n = l->n, p = l->p, G = l->G;
        NSArray<NSNumber *> *shY = @[@(B), @(n)];
        NSArray<NSNumber *> *shW = @[@(n), @(G)];
        NSArray<NSNumber *> *shQ = @[@(n), @(G * p)];
        NSArray<NSNumber *> *shLd = @[@1, @(G)];
        NSArray<NSNumber *> *shBg = @[@(B)];

        MPSGraphTensor *tY = [gr placeholderWithShape:shY dataType:MPSDataTypeFloat32 name:@"Y"];
        MPSGraphTensor *tW = [gr placeholderWithShape:shW dataType:MPSDataTypeFloat32 name:@"W"];
        MPSGraphTensor *tQ = [gr placeholderWithShape:shQ dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor *tLd = [gr placeholderWithShape:shLd dataType:MPSDataTypeFloat32 name:@"ld"];

        MPSGraphTensor *Y2 = [gr squareWithTensor:tY name:nil];
        MPSGraphTensor *YW = [gr matrixMultiplicationWithPrimaryTensor:Y2 secondaryTensor:tW name:@"YW"]; // [B, G]
        MPSGraphTensor *YQ = [gr matrixMultiplicationWithPrimaryTensor:tY secondaryTensor:tQ name:@"YQ"]; // [B, G*P]
        MPSGraphTensor *YQ3 = [gr reshapeTensor:YQ withShape:@[@(B), @(G), @(p)] name:nil];
        MPSGraphTensor *quad = [gr reductionSumWithTensor:[gr squareWithTensor:YQ3 name:nil] axis:2 name:nil];
        MPSGraphTensor *quad2 = [gr reshapeTensor:quad withShape:@[@(B), @(G)] name:nil];
        MPSGraphTensor *eps = [gr constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *rss = [gr maximumWithPrimaryTensor:[gr subtractionWithPrimaryTensor:YW secondaryTensor:quad2 name:nil]
                                           secondaryTensor:eps name:@"rss"];
        double dof = (double)(n - p);
        MPSGraphTensor *cDof = [gr constantWithScalar:dof dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cCst = [gr constantWithScalar:(SVS_LOG_2PI + 1.0 - log(dof)) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cMhalf = [gr constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ll = [gr multiplicationWithPrimaryTensor:cMhalf
                                                 secondaryTensor:[gr additionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:cDof
                                                                                                                   secondaryTensor:[gr additionWithPrimaryTensor:[gr logarithmWithTensor:rss name:nil] secondaryTensor:cCst name:nil]
                                                                                                                              name:nil]
                                                                               secondaryTensor:tLd name:nil]
                                                            name:@"ll"];
        MPSGraphTensor *bg = [gr reductionArgMaximumWithTensor:ll axis:1 name:@"bg"];
        MPSGraphTensor *bg1 = [gr reshapeTensor:bg withShape:shBg name:@"bg1"];
        MPSGraphTensor *bll = [gr reshapeTensor:[gr reductionMaximumWithTensor:ll axis:1 name:nil] withShape:shBg name:@"bll"];

        NSArray<MPSGraphTensor *> *feeds = @[tY, tW, tQ, tLd];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:shY dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shW dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shQ dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shLd dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensor *> *targets = @[bg1, bll];
        if (!svs_bundle_compile(&l->mps, gr, feeds, ftypes, targets)) return 0;
        MPSGraphTensorData *tdY = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->UtY_b shape:shY dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdW = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->mps_W shape:shW dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdQ = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->mps_Q shape:shQ dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdLd = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->mps_ld shape:shLd dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdBg = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->mps_best_g shape:shBg dataType:MPSDataTypeInt32];
        MPSGraphTensorData *tdBl = [[MPSGraphTensorData alloc] initWithMTLBuffer:l->mps_best_ll shape:shBg dataType:MPSDataTypeFloat32];
        if (!svs_args_bind(&l->mps_a, &l->mps, @[tdY, tdW, tdQ, tdLd], @[tdBg, tdBl])) {
            svs_mps_bundle_clear(&l->mps);
            return 0;
        }
        return 1;
    }
}

static double svs_lmm_eval_h2(const float *UtX, const float *yb,
                              const float *eig, uint32_t n, uint32_t p,
                              double ld_XtX, double h2, double *beta_out,
                              double *s2_out)
{
    double A[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    double c[BM_STAT_MAX_LMM_P];
    memset(A, 0, (size_t)p * p * sizeof(double));
    memset(c, 0, (size_t)p * sizeof(double));
    double omh = 1.0 - h2, l0 = 0.0, ywy = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double vi = h2 * (double)eig[i] + omh;
        double wi = 1.0 / vi;
        l0 += log(vi);
        double yv = (double)yb[i];
        double wy = wi * yv;
        ywy += wy * yv;
        const float *xi = UtX + (size_t)i * p;
        for (uint32_t u = 0u; u < p; u++) {
            double xu = (double)xi[u];
            c[u] += wy * xu;
            double wxu = wi * xu;
            double *Au = A + (size_t)u * p;
            for (uint32_t v = 0u; v <= u; v++) Au[v] += wxu * (double)xi[v];
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) A[(size_t)v * p + u] = A[(size_t)u * p + v];
    }
    if (!svs_chol_d(A, p)) return -DBL_MAX;
    double lx = 0.0;
    for (uint32_t u = 0u; u < p; u++) lx += 2.0 * log(A[(size_t)u * p + u]);
    double z[BM_STAT_MAX_LMM_P], quad = 0.0;
    for (uint32_t i = 0u; i < p; i++) {
        double s = c[i];
        for (uint32_t k = 0u; k < i; k++) s -= A[(size_t)i * p + k] * z[k];
        z[i] = s / A[(size_t)i * p + i];
        quad += z[i] * z[i];
    }
    double rss = ywy - quad;
    if (rss < 1e-30 * (1.0 + ywy)) rss = 1e-30 * (1.0 + ywy);
    double dof = (double)(n - p);
    double s2 = rss / dof;
    double ll = -0.5 * (dof * (SVS_LOG_2PI + 1.0 + log(s2)) + (l0 + lx - ld_XtX));
    if (beta_out != NULL) {
        for (uint32_t ii = p; ii > 0u; ii--) {
            uint32_t i = ii - 1u;
            double s = z[i];
            for (uint32_t k = i + 1u; k < p; k++) s -= A[(size_t)k * p + i] * beta_out[k];
            beta_out[i] = s / A[(size_t)i * p + i];
        }
    }
    if (s2_out != NULL) *s2_out = s2;
    return ll;
}

static bm_status svs_lmm_base_run(svs_lmm_state *l, svs_cand cand)
{
    const uint32_t B = l->B, n = l->n, p = l->p, G = l->G;
    const float *UtX = (const float *)l->UtX_b.contents;
    const float *UtY = (const float *)l->UtY_b.contents;
    const float *eig = (const float *)l->eig_b.contents;
    float *bo = (float *)l->beta_b.contents;
    float *h2o = (float *)l->h2_b.contents;
    float *llo = (float *)l->ll_b.contents;
    float *s2o = (float *)l->s2_b.contents;
    float *blpo = (float *)l->blup_b.contents;
    const double hmin = (double)l->params.h2_min, hmax = (double)l->params.h2_max;
    const uint32_t bi = l->params.brent_iters;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Build shared G-point grid W_grid[n, G], Q_grid[n, G*p], ld_grid[G] + logdet(XtX)
    double XtX[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
    memset(XtX, 0, (size_t)p * p * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        const float *xi = UtX + (size_t)i * p;
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) XtX[(size_t)u * p + v] += (double)xi[u] * (double)xi[v];
        }
    }
    for (uint32_t u = 0u; u < p; u++)
        for (uint32_t v = 0u; v < u; v++) XtX[(size_t)v * p + u] = XtX[(size_t)u * p + v];
    if (!svs_chol_d(XtX, p)) return BM_ERR_RANGE;
    double ld_XtX = 0.0;
    for (uint32_t u = 0u; u < p; u++) ld_XtX += 2.0 * log(XtX[(size_t)u * p + u]);

    float *Wg_dst = (cand >= SC_MPSG_EXL1) ? (float *)l->mps_W.contents : l->W_grid;
    float *Qg_dst = (cand >= SC_MPSG_EXL1) ? (float *)l->mps_Q.contents : l->Q_grid;
    float *Ld_dst = (cand >= SC_MPSG_EXL1) ? (float *)l->mps_ld.contents : l->ld_grid;

    dispatch_apply(G, dq, ^(size_t g) {
        double h2 = hmin + (hmax - hmin) * ((double)g / (double)(G - 1u));
        double omh = 1.0 - h2, l0 = 0.0;
        double A[BM_STAT_MAX_LMM_P * BM_STAT_MAX_LMM_P];
        memset(A, 0, (size_t)p * p * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            double vi = h2 * (double)eig[i] + omh;
            double wi = 1.0 / vi;
            l0 += log(vi);
            Wg_dst[(size_t)i * G + g] = (float)wi;
            const float *xi = UtX + (size_t)i * p;
            for (uint32_t u = 0u; u < p; u++) {
                double wxu = wi * (double)xi[u];
                for (uint32_t v = 0u; v <= u; v++) A[(size_t)u * p + v] += wxu * (double)xi[v];
            }
        }
        for (uint32_t u = 0u; u < p; u++)
            for (uint32_t v = 0u; v < u; v++) A[(size_t)v * p + u] = A[(size_t)u * p + v];
        svs_chol_d(A, p);
        double lx = 0.0;
        for (uint32_t u = 0u; u < p; u++) lx += 2.0 * log(A[(size_t)u * p + u]);
        Ld_dst[g] = (float)(l0 + lx - ld_XtX);
        for (uint32_t i = 0u; i < n; i++) {
            double wi = (double)Wg_dst[(size_t)i * G + g];
            const float *xi = UtX + (size_t)i * p;
            double qv[BM_STAT_MAX_LMM_P];
            for (uint32_t k = 0u; k < p; k++) {
                double s = wi * (double)xi[k];
                for (uint32_t kk = 0u; kk < k; kk++) s -= A[(size_t)k * p + kk] * qv[kk];
                qv[k] = s / A[(size_t)k * p + k];
                Qg_dst[(size_t)i * (G * p) + g * p + k] = (float)qv[k];
            }
        }
    });

    const int32_t *bg_ptr = l->best_g;
    const float *bll_ptr = l->best_ll;
    if (cand >= SC_MPSG_EXL1) {
        bm_status st = svs_mps_run(&l->mps, &l->mps_a, cand);
        if (st != BM_OK) return st;
        bg_ptr = (const int32_t *)l->mps_best_g.contents;
        bll_ptr = (const float *)l->mps_best_ll.contents;
    } else if (cand == SC_ACC_10C) {
        // Accelerate batched GEMM for grid scan
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            size_t tot = (size_t)B * n;
            size_t a = (tot * t) / SVS_CPU_THREADS, b = (tot * (t + 1u)) / SVS_CPU_THREADS;
            for (size_t i = a; i < b; i++) l->Y2[i] = UtY[i] * UtY[i];
        });
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)G, (int)n,
                    1.0f, l->Y2, (int)n, Wg_dst, (int)G, 0.0f, l->YW, (int)G);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)(G * p), (int)n,
                    1.0f, UtY, (int)n, Qg_dst, (int)(G * p), 0.0f, l->YQ, (int)(G * p));
        double dof = (double)(n - p);
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t b0 = (uint32_t)(((uint64_t)B * t) / SVS_CPU_THREADS);
            uint32_t b1 = (uint32_t)(((uint64_t)B * (t + 1u)) / SVS_CPU_THREADS);
            for (uint32_t b = b0; b < b1; b++) {
                int32_t best = 0; float best_v = -FLT_MAX;
                for (uint32_t g = 0u; g < G; g++) {
                    double ywy = (double)l->YW[(size_t)b * G + g];
                    double quad = 0.0;
                    const float *qrow = l->YQ + (size_t)b * (G * p) + (size_t)g * p;
                    for (uint32_t k = 0u; k < p; k++) quad += (double)qrow[k] * (double)qrow[k];
                    double rss = fmax(ywy - quad, 1e-30);
                    float llv = (float)(-0.5 * (dof * (SVS_LOG_2PI + 1.0 + log(rss / dof)) + (double)Ld_dst[g]));
                    if (llv > best_v) { best_v = llv; best = (int32_t)g; }
                }
                l->best_g[b] = best;
                l->best_ll[b] = best_v;
            }
        });
    } else {
        double dof = (double)(n - p);
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t b0 = (uint32_t)(((uint64_t)B * t) / SVS_CPU_THREADS);
            uint32_t b1 = (uint32_t)(((uint64_t)B * (t + 1u)) / SVS_CPU_THREADS);
            for (uint32_t b = b0; b < b1; b++) {
                const float *yb = UtY + (size_t)b * n;
                int32_t best = 0; float best_v = -FLT_MAX;
                for (uint32_t g = 0u; g < G; g++) {
                    double ywy = 0.0, qv[BM_STAT_MAX_LMM_P] = {0};
                    for (uint32_t i = 0u; i < n; i++) {
                        double yv = (double)yb[i];
                        ywy += yv * yv * (double)Wg_dst[(size_t)i * G + g];
                        const float *qi = Qg_dst + (size_t)i * (G * p) + (size_t)g * p;
                        for (uint32_t k = 0u; k < p; k++) qv[k] += yv * (double)qi[k];
                    }
                    double quad = 0.0;
                    for (uint32_t k = 0u; k < p; k++) quad += qv[k] * qv[k];
                    double rss = fmax(ywy - quad, 1e-30);
                    float llv = (float)(-0.5 * (dof * (SVS_LOG_2PI + 1.0 + log(rss / dof)) + (double)Ld_dst[g]));
                    if (llv > best_v) { best_v = llv; best = (int32_t)g; }
                }
                l->best_g[b] = best;
                l->best_ll[b] = best_v;
            }
        });
    }

    // 2. Golden-section refinement + final GLS beta & BLUP across 10 cores
    const double inv_phi = 0.6180339887498948482;
    const double step_h = (hmax - hmin) / (double)(G - 1u);
    dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * t) / SVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (t + 1u)) / SVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *yb = UtY + (size_t)b * n;
            uint32_t bg = (uint32_t)(bg_ptr[b] < 0 ? 0 : (bg_ptr[b] >= (int32_t)G ? (int32_t)G - 1 : bg_ptr[b]));
            double lo = bg > 0u ? (hmin + (double)(bg - 1u) * step_h) : hmin;
            double hi = bg + 1u < G ? (hmin + (double)(bg + 1u) * step_h) : hmax;
            double best_h = hmin + (double)bg * step_h;
            double best_ll = (double)bll_ptr[b];
            double x1 = hi - inv_phi * (hi - lo), x2 = lo + inv_phi * (hi - lo);
            double f1 = svs_lmm_eval_h2(UtX, yb, eig, n, p, ld_XtX, x1, NULL, NULL);
            double f2 = svs_lmm_eval_h2(UtX, yb, eig, n, p, ld_XtX, x2, NULL, NULL);
            for (uint32_t it = 0u; it < bi; it++) {
                if (f1 > f2) {
                    hi = x2; x2 = x1; f2 = f1;
                    x1 = hi - inv_phi * (hi - lo);
                    f1 = svs_lmm_eval_h2(UtX, yb, eig, n, p, ld_XtX, x1, NULL, NULL);
                } else {
                    lo = x1; x1 = x2; f1 = f2;
                    x2 = lo + inv_phi * (hi - lo);
                    f2 = svs_lmm_eval_h2(UtX, yb, eig, n, p, ld_XtX, x2, NULL, NULL);
                }
            }
            if (f1 > best_ll) { best_ll = f1; best_h = x1; }
            if (f2 > best_ll) { best_ll = f2; best_h = x2; }
            double beta_d[BM_STAT_MAX_LMM_P], s2 = 0.0;
            double fll = svs_lmm_eval_h2(UtX, yb, eig, n, p, ld_XtX, best_h, beta_d, &s2);
            for (uint32_t j = 0u; j < p; j++) bo[(size_t)b * p + j] = (float)beta_d[j];
            h2o[b] = (float)best_h;
            llo[b] = (float)fll;
            s2o[b] = (float)s2;
            float *udst = blpo + (size_t)b * n;
            double omh = 1.0 - best_h;
            for (uint32_t i = 0u; i < n; i++) {
                const float *xi = UtX + (size_t)i * p;
                double xb = 0.0;
                for (uint32_t j = 0u; j < p; j++) xb += (double)xi[j] * beta_d[j];
                double dk = (double)eig[i];
                udst[i] = (float)(((best_h * dk) / (best_h * dk + omh)) * ((double)yb[i] - xb));
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6: Wild Bootstrap Baselines (MPSGraph, Accelerate cblas_sgemm, 10c GCD)
// ---------------------------------------------------------------------------

static int svs_build_mps_boot(svs_boot_state *b)
{
    @autoreleasepool {
        MPSGraph *gr = [[MPSGraph alloc] init];
        const uint32_t B = b->B, n = b->n, p = b->p;
        NSArray<NSNumber *> *shV = @[@(B), @(n)];
        NSArray<NSNumber *> *shA = @[@(n), @(p)];
        NSArray<NSNumber *> *shBh = @[@1, @(p)];
        NSArray<NSNumber *> *shSe = @[@1, @(p)];
        NSArray<NSNumber *> *shBb = @[@(B), @(p)];
        NSArray<NSNumber *> *shCv = @[@(p), @(p)];
        NSArray<NSNumber *> *shPw = @[@(p)];

        MPSGraphTensor *tV = [gr placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"V"];
        MPSGraphTensor *tA = [gr placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *tBh = [gr placeholderWithShape:shBh dataType:MPSDataTypeFloat32 name:@"bh"];
        MPSGraphTensor *tSe = [gr placeholderWithShape:shSe dataType:MPSDataTypeFloat32 name:@"se"];

        MPSGraphTensor *delta = [gr matrixMultiplicationWithPrimaryTensor:tV secondaryTensor:tA name:@"delta"];
        MPSGraphTensor *bb = [gr additionWithPrimaryTensor:delta secondaryTensor:tBh name:@"bb"];
        // Covariance = (bb - mean)^T (bb - mean) / (B - 1)
        MPSGraphTensor *mu = [gr meanOfTensor:bb axes:@[@0] name:nil];
        MPSGraphTensor *cen = [gr subtractionWithPrimaryTensor:bb secondaryTensor:mu name:nil];
        MPSGraphTensor *cenT = [gr transposeTensor:cen dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *invBm1 = [gr constantWithScalar:(1.0 / (double)(B - 1u)) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cov = [gr multiplicationWithPrimaryTensor:[gr matrixMultiplicationWithPrimaryTensor:cenT secondaryTensor:cen name:nil]
                                                  secondaryTensor:invBm1 name:@"cov"];
        // Westfall-Young max-T
        MPSGraphTensor *tstat = [gr divisionWithPrimaryTensor:[gr absoluteWithTensor:delta name:nil]
                                              secondaryTensor:tSe name:nil];
        MPSGraphTensor *maxT = [gr reductionMaximumWithTensor:tstat axis:1 name:nil]; // [B, 1]
        MPSGraphTensor *tobs = [gr divisionWithPrimaryTensor:[gr absoluteWithTensor:tBh name:nil]
                                             secondaryTensor:tSe name:nil]; // [1, p]
        MPSGraphTensor *ge = [gr castTensor:[gr greaterThanOrEqualToWithPrimaryTensor:maxT secondaryTensor:tobs name:nil]
                                     toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *cnt = [gr reshapeTensor:[gr reductionSumWithTensor:ge axis:0 name:nil] withShape:shPw name:nil];
        MPSGraphTensor *one = [gr constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *invBp1 = [gr constantWithScalar:(1.0 / (double)(B + 1u)) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *pwy = [gr multiplicationWithPrimaryTensor:[gr additionWithPrimaryTensor:cnt secondaryTensor:one name:nil]
                                                  secondaryTensor:invBp1 name:@"pwy"];

        NSArray<MPSGraphTensor *> *feeds = @[tV, tA, tBh, tSe];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:shV dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shBh dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shSe dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensor *> *targets = @[bb, cov, pwy];
        if (!svs_bundle_compile(&b->mps, gr, feeds, ftypes, targets)) return 0;
        MPSGraphTensorData *tdV = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->mps_V shape:shV dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdA = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->mps_A shape:shA dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdBh = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->mps_bh shape:shBh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdSe = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->mps_se shape:shSe dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdBb = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->bb_b shape:shBb dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdCv = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->cov_b shape:shCv dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *tdPw = [[MPSGraphTensorData alloc] initWithMTLBuffer:b->pwy_b shape:shPw dataType:MPSDataTypeFloat32];
        if (!svs_args_bind(&b->mps_a, &b->mps, @[tdV, tdA, tdBh, tdSe], @[tdBb, tdCv, tdPw])) {
            svs_mps_bundle_clear(&b->mps);
            return 0;
        }
        return 1;
    }
}

static bm_status svs_boot_base_run(svs_boot_state *b, svs_cand cand)
{
    const uint32_t B = b->B, n = b->n, p = b->p;
    const float *X = (const float *)b->X_b.contents;
    const float *y = (const float *)b->y_b.contents;
    float *bb = (float *)b->bb_b.contents;
    float *bh_out = (float *)b->bh_b.contents;
    float *cov_out = (float *)b->cov_b.contents;
    float *pwy_out = (float *)b->pwy_b.contents;
    const uint32_t k0 = (uint32_t)b->params.seed, k1 = (uint32_t)(b->params.seed >> 32);
    const uint32_t s0 = (uint32_t)b->params.stream, s1 = (uint32_t)(b->params.stream >> 32);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Base OLS + influence matrix A[n x p] + HC0 SE
    if (cand != SC_GCD_10C) {
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)p, (int)n,
                    1.0f, X, (int)p, 0.0f, b->G, (int)p);
        cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)p, 1.0f, X, (int)p,
                    y, 1, 0.0f, b->rhs, 1);
        for (uint32_t j = 0u; j < p; j++) b->G[(size_t)j * p + j] += b->params.l2_penalty;
        char uplo = 'U';
        __LAPACK_int np = (__LAPACK_int)p, nrhs = 1, info = 0;
        spotrf_(&uplo, &np, b->G, &np, &info);
        if (info != 0) return BM_ERR_RANGE;
        memcpy(b->bhat, b->rhs, (size_t)p * sizeof(float));
        spotrs_(&uplo, &np, &nrhs, b->G, &np, b->bhat, &np, &info);
        memcpy(b->Ginv, b->G, (size_t)p * p * sizeof(float));
        spotri_(&uplo, &np, b->Ginv, &np, &info);
        for (uint32_t u = 0u; u < p; u++)
            for (uint32_t v = 0u; v < u; v++) b->Ginv[(size_t)v * p + u] = b->Ginv[(size_t)u * p + v];
    } else {
        double Gd[BM_STAT_MAX_BOOT_P * BM_STAT_MAX_BOOT_P];
        double rd[BM_STAT_MAX_BOOT_P], bd[BM_STAT_MAX_BOOT_P];
        memset(Gd, 0, (size_t)p * p * sizeof(double));
        memset(rd, 0, (size_t)p * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            const float *xi = X + (size_t)i * p;
            double yi = (double)y[i];
            for (uint32_t u = 0u; u < p; u++) {
                rd[u] += (double)xi[u] * yi;
                for (uint32_t v = 0u; v <= u; v++) Gd[(size_t)u * p + v] += (double)xi[u] * (double)xi[v];
            }
        }
        for (uint32_t u = 0u; u < p; u++) {
            Gd[(size_t)u * p + u] += (double)b->params.l2_penalty;
            for (uint32_t v = 0u; v < u; v++) Gd[(size_t)v * p + u] = Gd[(size_t)u * p + v];
        }
        if (!svs_chol_d(Gd, p)) return BM_ERR_RANGE;
        svs_chol_solve_d(Gd, rd, bd, p);
        for (uint32_t j = 0u; j < p; j++) b->bhat[j] = (float)bd[j];
        for (uint32_t col = 0u; col < p; col++) {
            double e[BM_STAT_MAX_BOOT_P] = {0}, sol[BM_STAT_MAX_BOOT_P];
            e[col] = 1.0;
            svs_chol_solve_d(Gd, e, sol, p);
            for (uint32_t r = 0u; r < p; r++) b->Ginv[(size_t)r * p + col] = (float)sol[r];
        }
    }
    memcpy(bh_out, b->bhat, (size_t)p * sizeof(float));

    float *A_dst = (cand >= SC_MPSG_EXL1) ? (float *)b->mps_A.contents : b->A;
    dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t a = (uint32_t)(((uint64_t)n * t) / SVS_CPU_THREADS);
        uint32_t e = (uint32_t)(((uint64_t)n * (t + 1u)) / SVS_CPU_THREADS);
        for (uint32_t i = a; i < e; i++) {
            const float *xi = X + (size_t)i * p;
            float yh = 0.0f;
            for (uint32_t j = 0u; j < p; j++) yh += xi[j] * b->bhat[j];
            float ei = y[i] - yh;
            float *Ai = A_dst + (size_t)i * p;
            for (uint32_t j = 0u; j < p; j++) {
                float s = 0.0f;
                for (uint32_t k = 0u; k < p; k++) s += xi[k] * b->Ginv[(size_t)k * p + j];
                Ai[j] = ei * s;
            }
        }
    });
    for (uint32_t j = 0u; j < p; j++) {
        double s2 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double v = (double)A_dst[(size_t)i * p + j];
            s2 += v * v;
        }
        b->se_hc0[j] = (float)sqrt(s2 > 0.0 ? s2 : 1e-30);
    }

    if (cand >= SC_MPSG_EXL1 || cand == SC_ACC_10C) {
        float *V_dst = (cand >= SC_MPSG_EXL1) ? (float *)b->mps_V.contents : b->V;
        // Generate exact Philox4x32-10 Rademacher multipliers in parallel across 10 cores
        dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t b0 = (uint32_t)(((uint64_t)B * t) / SVS_CPU_THREADS);
            uint32_t b1 = (uint32_t)(((uint64_t)B * (t + 1u)) / SVS_CPU_THREADS);
            for (uint32_t r = b0; r < b1; r++) {
                float *Vr = V_dst + (size_t)r * n;
                uint32_t i = 0u;
                for (uint32_t ctr = 0u; i < n; ctr++) {
                    uint32_t out[4];
                    svs_philox4x32_10(r, ctr, s0, s1, k0, k1, out);
                    for (uint32_t w = 0u; w < 4u && i < n; w++) {
                        uint32_t bits = out[w];
                        uint32_t lim = (n - i) < 32u ? (n - i) : 32u;
                        for (uint32_t bt = 0u; bt < lim; bt++) {
                            Vr[i++] = ((bits >> bt) & 1u) ? 1.0f : -1.0f;
                        }
                    }
                }
            }
        });
        if (cand >= SC_MPSG_EXL1) {
            memcpy(b->mps_bh.contents, b->bhat, (size_t)p * sizeof(float));
            memcpy(b->mps_se.contents, b->se_hc0, (size_t)p * sizeof(float));
            return svs_mps_run(&b->mps, &b->mps_a, cand);
        }
        // Accelerate cblas_sgemm(V @ A) + cov + WY max-T
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)p,
                    (int)n, 1.0f, V_dst, (int)n, A_dst, (int)p, 0.0f, bb, (int)p);
        for (uint32_t j = 0u; j < p; j++) b->t_obs[j] = fabsf(b->bhat[j]) / b->se_hc0[j];
        uint32_t ge_tot[BM_STAT_MAX_BOOT_P] = {0};
        for (uint32_t r = 0u; r < B; r++) {
            float *br = bb + (size_t)r * p;
            float mt = 0.0f;
            for (uint32_t j = 0u; j < p; j++) {
                float tj = fabsf(br[j]) / b->se_hc0[j];
                if (tj > mt) mt = tj;
                br[j] += b->bhat[j];
            }
            for (uint32_t j = 0u; j < p; j++) if (mt >= b->t_obs[j]) ge_tot[j]++;
        }
        for (uint32_t j = 0u; j < p; j++) {
            pwy_out[j] = (float)(1u + ge_tot[j]) / (float)(B + 1u);
            double s = 0.0;
            for (uint32_t r = 0u; r < B; r++) s += (double)bb[(size_t)r * p + j];
            b->bb_mean[j] = (float)(s / (double)B);
        }
        // Compute centered cov via cblas_ssyrk using V_dst as scratch? Just direct on bb after copy or direct loop!
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, (int)p, (int)B,
                    1.0f / (float)(B - 1u), bb, (int)p, 0.0f, cov_out, (int)p);
        float scale_m = (float)B / (float)(B - 1u);
        for (uint32_t u = 0u; u < p; u++) {
            for (uint32_t v = 0u; v <= u; v++) {
                float cv = cov_out[(size_t)u * p + v] - scale_m * b->bb_mean[u] * b->bb_mean[v];
                cov_out[(size_t)u * p + v] = cv;
                cov_out[(size_t)v * p + u] = cv;
            }
        }
        return BM_OK;
    }

    // Zero-malloc 10-core GCD on-the-fly Philox4x32-10 Wild Bootstrap
    dispatch_apply(SVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * t) / SVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (t + 1u)) / SVS_CPU_THREADS);
        for (uint32_t r = b0; r < b1; r++) {
            float acc[BM_STAT_MAX_BOOT_P];
            memset(acc, 0, (size_t)p * sizeof(float));
            uint32_t i = 0u;
            for (uint32_t ctr = 0u; i < n; ctr++) {
                uint32_t out[4];
                svs_philox4x32_10(r, ctr, s0, s1, k0, k1, out);
                for (uint32_t w = 0u; w < 4u && i < n; w++) {
                    uint32_t bits = out[w];
                    uint32_t lim = (n - i) < 32u ? (n - i) : 32u;
                    for (uint32_t bt = 0u; bt < lim; bt++, i++) {
                        float mult = ((bits >> bt) & 1u) ? 1.0f : -1.0f;
                        const float *Ai = A_dst + (size_t)i * p;
                        for (uint32_t j = 0u; j < p; j++) acc[j] += mult * Ai[j];
                    }
                }
            }
            float *dst = bb + (size_t)r * p;
            for (uint32_t j = 0u; j < p; j++) dst[j] = b->bhat[j] + acc[j];
        }
    });
    for (uint32_t j = 0u; j < p; j++) {
        b->t_obs[j] = fabsf(b->bhat[j]) / b->se_hc0[j];
        double s = 0.0;
        for (uint32_t r = 0u; r < B; r++) s += (double)bb[(size_t)r * p + j];
        b->bb_mean[j] = (float)(s / (double)B);
    }
    uint32_t ge_tot[BM_STAT_MAX_BOOT_P] = {0};
    for (uint32_t r = 0u; r < B; r++) {
        const float *br = bb + (size_t)r * p;
        float mt = 0.0f;
        for (uint32_t j = 0u; j < p; j++) {
            float tj = fabsf(br[j] - b->bhat[j]) / b->se_hc0[j];
            if (tj > mt) mt = tj;
        }
        for (uint32_t j = 0u; j < p; j++) if (mt >= b->t_obs[j]) ge_tot[j]++;
    }
    for (uint32_t j = 0u; j < p; j++) pwy_out[j] = (float)(1u + ge_tot[j]) / (float)(B + 1u);
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v <= u; v++) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < B; r++) {
                acc += (double)(bb[(size_t)r * p + u] - b->bb_mean[u]) *
                       (double)(bb[(size_t)r * p + v] - b->bb_mean[v]);
            }
            float cv = (float)(acc / (double)(B - 1u));
            cov_out[(size_t)u * p + v] = cv;
            cov_out[(size_t)v * p + u] = cv;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dispatch, Corrupt, Verify & Timed Sample Runners
// ---------------------------------------------------------------------------

static bm_status svs_run_ours_once(svs_state *s)
{
    switch (s->kind) {
    case SVS_GLM: {
        svs_glm_state *g = &s->glm;
        return bm_gpu_stat_glm_fit_f32(
            g->ctx, svs_buf(g->X_o), svs_buf(g->y_o), svs_null(), svs_null(),
            svs_buf(g->beta_o), svs_buf(g->se_o), svs_buf(g->z_o), svs_null(),
            svs_buf(g->met_o), &g->params, NULL);
    }
    case SVS_ENET: {
        svs_enet_state *e = &s->enet;
        return bm_gpu_stat_enet_path_f32(
            e->ctx, svs_buf(e->X_o), svs_buf(e->y_o), svs_buf(e->lam_o),
            svs_buf(e->bp_o), svs_buf(e->ic_o), svs_null(), &e->params, NULL);
    }
    case SVS_COX: {
        svs_cox_state *c = &s->cox;
        return bm_gpu_stat_cox_fit_f32(
            c->ctx, svs_buf(c->X_o), svs_buf(c->tm_o), svs_buf(c->ev_o),
            svs_buf(c->beta_o), svs_buf(c->se_o), svs_null(),
            svs_buf(c->met_o), &c->params, NULL);
    }
    case SVS_KRIG: {
        svs_krig_state *k = &s->krig;
        return bm_gpu_stat_kriging_f32(
            k->ctx, svs_buf(k->oc_o), svs_buf(k->ov_o), svs_buf(k->qc_o),
            svs_buf(k->pr_o), svs_buf(k->vr_o), svs_null(), svs_null(),
            &k->params, NULL);
    }
    case SVS_LMM: {
        svs_lmm_state *l = &s->lmm;
        return bm_gpu_stat_lmm_reml_f32(
            l->ctx, svs_buf(l->UtX_o), svs_buf(l->UtY_o), svs_buf(l->eig_o),
            svs_buf(l->beta_o), svs_buf(l->h2_o), svs_buf(l->ll_o),
            svs_buf(l->s2_o), svs_null(), svs_null(), svs_null(),
            svs_buf(l->blup_o), &l->params, NULL);
    }
    case SVS_BOOT: {
        svs_boot_state *b = &s->boot;
        return bm_gpu_stat_bootstrap_f32(
            b->ctx, svs_buf(b->X_o), svs_buf(b->y_o), svs_buf(b->bb_o),
            svs_buf(b->bh_o), svs_buf(b->cov_o), svs_null(), svs_null(),
            svs_buf(b->pwy_o), &b->params, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status svs_run_base_once(svs_state *s, svs_cand cand)
{
    switch (s->kind) {
    case SVS_GLM: return svs_glm_base_run(&s->glm, cand);
    case SVS_ENET: return svs_enet_base_run(&s->enet, cand);
    case SVS_COX: return svs_cox_base_run(&s->cox, cand);
    case SVS_KRIG: return svs_krig_base_run(&s->krig, cand);
    case SVS_LMM: return svs_lmm_base_run(&s->lmm, cand);
    case SVS_BOOT: return svs_boot_base_run(&s->boot, cand);
    }
    return BM_ERR_ARG;
}

static void svs_corrupt_side(svs_state *s, int side)
{
    float *p = NULL;
    switch (s->kind) {
    case SVS_GLM:
        p = (float *)(side == VS_OURS ? s->glm.beta_o.contents : s->glm.beta_b.contents);
        break;
    case SVS_ENET:
        p = (float *)(side == VS_OURS ? s->enet.bp_o.contents : s->enet.bp_b.contents);
        break;
    case SVS_COX:
        p = (float *)(side == VS_OURS ? s->cox.beta_o.contents : s->cox.beta_b.contents);
        break;
    case SVS_KRIG:
        p = (float *)(side == VS_OURS ? s->krig.pr_o.contents : s->krig.pr_b.contents);
        break;
    case SVS_LMM:
        p = (float *)(side == VS_OURS ? s->lmm.beta_o.contents : s->lmm.beta_b.contents);
        break;
    case SVS_BOOT:
        p = (float *)(side == VS_OURS ? s->boot.bb_o.contents : s->boot.bb_b.contents);
        break;
    }
    if (p != NULL) p[0] = NAN;
}

static int svs_verify_side(svs_state *s, int side, char *note, size_t nsz)
{
    switch (s->kind) {
    case SVS_GLM: {
        svs_glm_state *g = &s->glm;
        const float *b = (const float *)(side == VS_OURS ? g->beta_o.contents : g->beta_b.contents);
        const float *se = (const float *)(side == VS_OURS ? g->se_o.contents : g->se_b.contents);
        if (!svs_all_finite(b, g->p) || !svs_all_finite(se, g->p)) {
            snprintf(note, nsz, "non-finite GLM beta/SE");
            return 0;
        }
        float db = svs_max_diff(b, g->ref_beta, g->p);
        float dse = svs_max_diff(se, g->ref_se, g->p);
        snprintf(note, nsz, "max|dbeta|=%.3g max|dSE|=%.3g", db, dse);
        return db < 5e-3f && dse < 5e-3f;
    }
    case SVS_ENET: {
        svs_enet_state *e = &s->enet;
        const float *bp = (const float *)(side == VS_OURS ? e->bp_o.contents : e->bp_b.contents);
        const float *ic = (const float *)(side == VS_OURS ? e->ic_o.contents : e->ic_b.contents);
        size_t tot = (size_t)e->L * e->p;
        if (!svs_all_finite(bp, tot) || !svs_all_finite(ic, e->L)) {
            snprintf(note, nsz, "non-finite Elastic-Net path");
            return 0;
        }
        float db = svs_max_diff(bp, e->ref_bp, tot);
        float di = svs_max_diff(ic, e->ref_ic, e->L);
        snprintf(note, nsz, "max|dbeta|=%.3g max|dicpt|=%.3g", db, di);
        return db < 5e-3f && di < 5e-3f;
    }
    case SVS_COX: {
        svs_cox_state *c = &s->cox;
        const float *b = (const float *)(side == VS_OURS ? c->beta_o.contents : c->beta_b.contents);
        const float *se = (const float *)(side == VS_OURS ? c->se_o.contents : c->se_b.contents);
        const float *met = (const float *)(side == VS_OURS ? c->met_o.contents : c->met_b.contents);
        if (!svs_all_finite(b, c->p) || !svs_all_finite(se, c->p) || !isfinite(met[1])) {
            snprintf(note, nsz, "non-finite Cox beta/SE/C-index");
            return 0;
        }
        float db = svs_max_diff(b, c->ref_beta, c->p);
        float dse = svs_max_diff(se, c->ref_se, c->p);
        float dc = fabsf(met[1] - c->ref_met[1]);
        snprintf(note, nsz, "max|dbeta|=%.3g max|dSE|=%.3g |dC|=%.3g", db, dse, dc);
        return db < 5e-3f && dse < 5e-3f && dc < 5e-3f;
    }
    case SVS_KRIG: {
        svs_krig_state *k = &s->krig;
        const float *pr = (const float *)(side == VS_OURS ? k->pr_o.contents : k->pr_b.contents);
        const float *vr = (const float *)(side == VS_OURS ? k->vr_o.contents : k->vr_b.contents);
        if (!svs_all_finite(pr, k->m) || !svs_all_finite(vr, k->m)) {
            snprintf(note, nsz, "non-finite Kriging pred/var");
            return 0;
        }
        float dp = svs_max_diff(pr, k->ref_pr, k->m);
        float dv = svs_max_diff(vr, k->ref_vr, k->m);
        snprintf(note, nsz, "max|dpred|=%.3g max|dvar|=%.3g", dp, dv);
        return dp < 5e-3f && dv < 5e-3f;
    }
    case SVS_LMM: {
        svs_lmm_state *l = &s->lmm;
        const float *b = (const float *)(side == VS_OURS ? l->beta_o.contents : l->beta_b.contents);
        const float *h = (const float *)(side == VS_OURS ? l->h2_o.contents : l->h2_b.contents);
        const float *ll = (const float *)(side == VS_OURS ? l->ll_o.contents : l->ll_b.contents);
        if (!svs_all_finite(b, (size_t)l->B * l->p) || !svs_all_finite(h, l->B) || !svs_all_finite(ll, l->B)) {
            snprintf(note, nsz, "non-finite LMM beta/h2/ll");
            return 0;
        }
        float db = svs_max_diff(b, l->ref_beta, (size_t)l->B * l->p);
        float dh = svs_max_diff(h, l->ref_h2, l->B);
        float dll = svs_max_diff(ll, l->ref_ll, l->B);
        snprintf(note, nsz, "max|dbeta|=%.3g max|dh2|=%.3g max|dll|=%.3g", db, dh, dll);
        return db < 5e-3f && dh < 1e-2f && dll < 5e-2f;
    }
    case SVS_BOOT: {
        svs_boot_state *b = &s->boot;
        const float *bb = (const float *)(side == VS_OURS ? b->bb_o.contents : b->bb_b.contents);
        const float *cv = (const float *)(side == VS_OURS ? b->cov_o.contents : b->cov_b.contents);
        const float *pw = (const float *)(side == VS_OURS ? b->pwy_o.contents : b->pwy_b.contents);
        size_t tot = (size_t)b->B * b->p;
        if (!svs_all_finite(bb, tot) || !svs_all_finite(cv, (size_t)b->p * b->p) || !svs_all_finite(pw, b->p)) {
            snprintf(note, nsz, "non-finite Bootstrap output");
            return 0;
        }
        float dbb = svs_max_diff(bb, b->ref_bb, tot);
        float dcv = svs_max_diff(cv, b->ref_cov, (size_t)b->p * b->p);
        float dpw = svs_max_diff(pw, b->ref_pwy, b->p);
        snprintf(note, nsz, "max|dbb|=%.3g max|dcov|=%.3g max|dp|=%.3g", dbb, dcv, dpw);
        return dbb < 5e-3f && dcv < 5e-3f && dpw < 5e-3f;
    }
    }
    return 0;
}

static bm_status svs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    svs_state *s = (svs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? svs_run_ours_once(s)
                                         : svs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_stat_prepare
// ---------------------------------------------------------------------------

bm_status vs_stat_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid vs_stat request");
            return BM_ERR_ARG;
        }
        bm_status st = svs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        svs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "stat.hetero.glm_fit.f32") == 0) {
            kind = SVS_GLM; want_dims = 2;
        } else if (strcmp(request->name, "stat.hetero.enet_path.f32") == 0) {
            kind = SVS_ENET; want_dims = 3;
        } else if (strcmp(request->name, "stat.hetero.cox_fit.f32") == 0) {
            kind = SVS_COX; want_dims = 2;
        } else if (strcmp(request->name, "stat.hetero.kriging.f32") == 0) {
            kind = SVS_KRIG; want_dims = 2;
        } else if (strcmp(request->name, "stat.hetero.lmm_reml.f32") == 0) {
            kind = SVS_LMM; want_dims = 3;
        } else if (strcmp(request->name, "stat.hetero.bootstrap.f32") == 0) {
            kind = SVS_BOOT; want_dims = 3;
        } else {
            snprintf(message, message_size, "unknown stat case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions", request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }

        svs_state *s = (svs_state *)calloc(1u, sizeof(svs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;

        svs_cand cands[SVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;
        uint64_t rng = 0x51A7F00Dull;

        if (kind == SVS_GLM) {
            uint32_t n = (uint32_t)request->dims[0];
            uint32_t p = (uint32_t)request->dims[1];
            bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_LOGISTIC);
            gp.l2_penalty = 1.0f; gp.max_iters = 10u; gp.tol = 1e-6f;
            st = bm_stat_glm_params_check(&gp);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid glm size %ux%u", n, p); return st; }
            uint64_t ram = 3ull * (uint64_t)n * p * 4ull + 10ull * (uint64_t)n * 4ull;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "glm exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_glm_state *g = &s->glm;
            s->has_glm = 1; g->n = n; g->p = p; g->params = gp;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &g->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t bX = (size_t)n * p * 4u, by = (size_t)n * 4u, bp = (size_t)p * 4u;
            g->X_o = svs_alloc_shared(bX); g->y_o = svs_alloc_shared(by);
            g->beta_o = svs_alloc_shared(bp); g->se_o = svs_alloc_shared(bp);
            g->z_o = svs_alloc_shared(bp); g->met_o = svs_alloc_shared(16u);
            g->X_b = svs_alloc_shared(bX); g->y_b = svs_alloc_shared(by);
            g->beta_b = svs_alloc_shared(bp); g->se_b = svs_alloc_shared(bp);
            g->z_b = svs_alloc_shared(bp); g->met_b = svs_alloc_shared(16u);
            g->mps_beta = svs_alloc_shared(bp); g->mps_H = svs_alloc_shared((size_t)p * p * 4u); g->mps_g = svs_alloc_shared(bp);
            g->ref_beta = (float *)malloc(bp); g->ref_se = (float *)malloc(bp);
            g->eta = (float *)malloc(by); g->mu = (float *)malloc(by); g->res = (float *)malloc(by);
            g->Xw = (float *)malloc(bX); g->H_f = (float *)malloc((size_t)p * p * 4u); g->g_f = (float *)malloc(bp);
            g->H_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * p * sizeof(double));
            g->g_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * sizeof(double));
            g->H_tot = (double *)malloc((size_t)p * p * sizeof(double));
            g->g_tot = (double *)malloc((size_t)p * sizeof(double));
            g->step_d = (double *)malloc((size_t)p * sizeof(double));
            g->col_d = (double *)malloc((size_t)p * sizeof(double));
            if (!g->X_o || !g->y_o || !g->beta_o || !g->se_o || !g->z_o || !g->met_o ||
                !g->X_b || !g->y_b || !g->beta_b || !g->se_b || !g->z_b || !g->met_b ||
                !g->mps_beta || !g->mps_H || !g->mps_g || !g->ref_beta || !g->ref_se ||
                !g->eta || !g->mu || !g->res || !g->Xw || !g->H_f || !g->g_f ||
                !g->H_parts || !g->g_parts || !g->H_tot || !g->g_tot || !g->step_d || !g->col_d) {
                svs_release(s); snprintf(message, message_size, "OOM allocating glm buffers"); return BM_ERR_MEMORY;
            }
            float *Xp = (float *)g->X_o.contents, *yp = (float *)g->y_o.contents;
            double btrue[BM_STAT_MAX_GLM_P];
            for (uint32_t j = 0u; j < p; j++) btrue[j] = 0.25 * svs_randn(&rng) / sqrt((double)p);
            for (uint32_t i = 0u; i < n; i++) {
                Xp[(size_t)i * p] = 1.0f;
                double eta = btrue[0];
                for (uint32_t j = 1u; j < p; j++) {
                    float v = (float)(0.5 * svs_randn(&rng));
                    Xp[(size_t)i * p + j] = v;
                    eta += btrue[j] * (double)v;
                }
                yp[i] = svs_u01(&rng) < (1.0 / (1.0 + exp(-eta))) ? 1.0f : 0.0f;
            }
            memcpy(g->X_b.contents, g->X_o.contents, bX);
            memcpy(g->y_b.contents, g->y_o.contents, by);
            st = bm_cpu_stat_glm_fit_f32(Xp, yp, NULL, NULL, g->ref_beta, g->ref_se, NULL, NULL, NULL, &g->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "glm reference failed"); return st; }
            g->has_mps = svs_build_mps_glm(g);
            if (g->has_mps) {
                cands[n_cands++] = SC_MPSG_EXL1;
                cands[n_cands++] = SC_MPSG_EXL0;
                cands[n_cands++] = SC_MPSG_L1;
                cands[n_cands++] = SC_MPSG_L0;
            }
            cands[n_cands++] = SC_ACC_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)(bX + by + 3u * bp) * 6.0;
            flops = 6.0 * (2.0 * (double)n * (double)p * (double)p + 4.0 * (double)n * (double)p);
        } else if (kind == SVS_ENET) {
            uint32_t n = (uint32_t)request->dims[0];
            uint32_t p = (uint32_t)request->dims[1];
            uint32_t L = (uint32_t)request->dims[2];
            bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, L, 0.5f);
            ep.standardize = 1u; ep.max_iters = 200u; ep.tol = 1e-5f;
            st = bm_stat_enet_params_check(&ep);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid enet size %ux%ux%u", n, p, L); return st; }
            uint64_t ram = 2ull * (uint64_t)n * p * 4ull + (uint64_t)(SVS_CPU_THREADS + 2u) * p * p * 4ull;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "enet exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_enet_state *e = &s->enet;
            s->has_enet = 1; e->n = n; e->p = p; e->L = L; e->params = ep;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &e->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t bX = (size_t)n * p * 4u, by = (size_t)n * 4u, bL = (size_t)L * 4u, bbp = (size_t)L * p * 4u;
            e->X_o = svs_alloc_shared(bX); e->y_o = svs_alloc_shared(by); e->lam_o = svs_alloc_shared(bL);
            e->bp_o = svs_alloc_shared(bbp); e->ic_o = svs_alloc_shared(bL);
            e->X_b = svs_alloc_shared(bX); e->y_b = svs_alloc_shared(by); e->lam_b = svs_alloc_shared(bL);
            e->bp_b = svs_alloc_shared(bbp); e->ic_b = svs_alloc_shared(bL);
            e->ref_bp = (float *)malloc(bbp); e->ref_ic = (float *)malloc(bL);
            e->G = (float *)malloc((size_t)p * p * 4u); e->c_vec = (float *)malloc((size_t)p * 4u);
            e->xm = (float *)malloc((size_t)p * 4u); e->xs = (float *)malloc((size_t)p * 4u);
            e->beta = (float *)malloc((size_t)p * 4u); e->grad = (float *)malloc((size_t)p * 4u);
            e->G_parts = (float *)malloc((size_t)SVS_CPU_THREADS * p * p * 4u);
            e->c_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * sizeof(double));
            e->xm_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * sizeof(double));
            e->ym_parts = (double *)malloc((size_t)SVS_CPU_THREADS * sizeof(double));
            e->active = (uint32_t *)malloc((size_t)p * sizeof(uint32_t));
            e->in_act = (uint8_t *)malloc(p);
            if (!e->X_o || !e->y_o || !e->lam_o || !e->bp_o || !e->ic_o ||
                !e->X_b || !e->y_b || !e->lam_b || !e->bp_b || !e->ic_b ||
                !e->ref_bp || !e->ref_ic || !e->G || !e->c_vec || !e->xm || !e->xs ||
                !e->beta || !e->grad || !e->G_parts || !e->c_parts || !e->xm_parts ||
                !e->ym_parts || !e->active || !e->in_act) {
                svs_release(s); snprintf(message, message_size, "OOM allocating enet buffers"); return BM_ERR_MEMORY;
            }
            float *Xp = (float *)e->X_o.contents, *yp = (float *)e->y_o.contents, *lp = (float *)e->lam_o.contents;
            for (uint32_t i = 0u; i < n; i++) {
                double z0 = svs_randn(&rng);
                for (uint32_t j = 0u; j < p; j++) {
                    Xp[(size_t)i * p + j] = (float)(0.25 * z0 + 0.9 * svs_randn(&rng));
                }
                yp[i] = (float)(1.0 + 1.8 * Xp[(size_t)i * p] - 1.3 * Xp[(size_t)i * p + 3u] +
                                0.9 * Xp[(size_t)i * p + 7u] + 0.5 * svs_randn(&rng));
            }
            for (uint32_t l = 0u; l < L; l++) lp[l] = 1.6f * powf(0.85f, (float)l);
            memcpy(e->X_b.contents, e->X_o.contents, bX);
            memcpy(e->y_b.contents, e->y_o.contents, by);
            memcpy(e->lam_b.contents, e->lam_o.contents, bL);
            st = bm_cpu_stat_enet_path_f32(Xp, yp, lp, e->ref_bp, e->ref_ic, NULL, &e->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "enet reference failed"); return st; }
            cands[n_cands++] = SC_ACC_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)(bX + by + bbp);
            flops = (double)n * (double)p * (double)p + 20.0 * (double)L * (double)p * (double)p;
        } else if (kind == SVS_COX) {
            uint32_t n = (uint32_t)request->dims[0];
            uint32_t p = (uint32_t)request->dims[1];
            bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, BM_STAT_COX_EFRON);
            cp.l2_penalty = 0.5f; cp.max_iters = 15u; cp.tol = 1e-6f;
            st = bm_stat_cox_params_check(&cp);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid cox size %ux%u", n, p); return st; }
            uint64_t ram = 4ull * (uint64_t)n * p * 4ull + 2ull * (uint64_t)n * p * 8ull + 128ull * (uint64_t)n;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "cox exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_cox_state *c = &s->cox;
            s->has_cox = 1; c->n = n; c->p = p; c->params = cp;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &c->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t bX = (size_t)n * p * 4u, bn = (size_t)n * 4u, bp = (size_t)p * 4u;
            c->X_o = svs_alloc_shared(bX); c->tm_o = svs_alloc_shared(bn); c->ev_o = svs_alloc_shared(bn);
            c->beta_o = svs_alloc_shared(bp); c->se_o = svs_alloc_shared(bp); c->met_o = svs_alloc_shared(16u);
            c->X_b = svs_alloc_shared(bX); c->tm_b = svs_alloc_shared(bn); c->ev_b = svs_alloc_shared(bn);
            c->beta_b = svs_alloc_shared(bp); c->se_b = svs_alloc_shared(bp); c->met_b = svs_alloc_shared(16u);
            c->ref_beta = (float *)malloc(bp); c->ref_se = (float *)malloc(bp); c->ref_met = (float *)malloc(16u);
            c->recs = (svs_cox_rec *)malloc((size_t)n * sizeof(svs_cox_rec));
            c->recs_tmp = (svs_cox_rec *)malloc((size_t)n * sizeof(svs_cox_rec));
            c->blk_a = (uint32_t *)malloc(bn); c->blk_b = (uint32_t *)malloc(bn);
            c->bit = (uint32_t *)malloc(((size_t)n + 2u) * sizeof(uint32_t));
            c->Xc = (float *)malloc(bX); c->Xw = (float *)malloc(bX);
            c->eta = (float *)malloc(bn); c->ew = (float *)malloc(bn);
            c->weff = (float *)malloc(bn); c->delta_s = (float *)malloc(bn);
            c->xmean = (float *)malloc(bp); c->H_f = (float *)malloc((size_t)p * p * 4u); c->g_f = (float *)malloc(bp);
            c->S0_blk = (double *)malloc((size_t)n * sizeof(double));
            c->D0_blk = (double *)malloc((size_t)n * sizeof(double));
            c->alpha_blk = (double *)malloc((size_t)n * sizeof(double));
            c->gamma_blk = (double *)malloc((size_t)n * sizeof(double));
            c->S1_blk = (double *)malloc((size_t)n * p * sizeof(double));
            c->D1_blk = (double *)malloc((size_t)n * p * sizeof(double));
            c->H_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * p * sizeof(double));
            c->g_parts = (double *)malloc((size_t)SVS_CPU_THREADS * p * sizeof(double));
            c->H_tot = (double *)malloc((size_t)p * p * sizeof(double));
            c->g_tot = (double *)malloc((size_t)p * sizeof(double));
            c->step_d = (double *)malloc((size_t)p * sizeof(double));
            c->col_d = (double *)malloc((size_t)p * sizeof(double));
            c->eta_rank_pos = (uint32_t *)malloc(bn); c->eta_tmp_pos = (uint32_t *)malloc(bn);
            c->eta_rank_val = (float *)malloc(bn); c->eta_tmp_val = (float *)malloc(bn);
            if (!c->X_o || !c->tm_o || !c->ev_o || !c->beta_o || !c->se_o || !c->met_o ||
                !c->X_b || !c->tm_b || !c->ev_b || !c->beta_b || !c->se_b || !c->met_b ||
                !c->ref_beta || !c->ref_se || !c->ref_met || !c->recs || !c->recs_tmp ||
                !c->blk_a || !c->blk_b || !c->bit || !c->Xc || !c->Xw || !c->eta || !c->ew ||
                !c->weff || !c->delta_s || !c->xmean || !c->H_f || !c->g_f || !c->S0_blk ||
                !c->D0_blk || !c->alpha_blk || !c->gamma_blk || !c->S1_blk || !c->D1_blk ||
                !c->H_parts || !c->g_parts || !c->H_tot || !c->g_tot || !c->step_d || !c->col_d ||
                !c->eta_rank_pos || !c->eta_tmp_pos || !c->eta_rank_val || !c->eta_tmp_val) {
                svs_release(s); snprintf(message, message_size, "OOM allocating cox buffers"); return BM_ERR_MEMORY;
            }
            float *Xp = (float *)c->X_o.contents, *tp = (float *)c->tm_o.contents;
            uint32_t *ep = (uint32_t *)c->ev_o.contents;
            double btrue[BM_STAT_MAX_COX_P];
            for (uint32_t j = 0u; j < p; j++) btrue[j] = 0.25 * svs_randn(&rng) / sqrt((double)p);
            for (uint32_t i = 0u; i < n; i++) {
                double eta = 0.0;
                for (uint32_t j = 0u; j < p; j++) {
                    float v = (float)(0.5 * svs_randn(&rng));
                    Xp[(size_t)i * p + j] = v;
                    eta += btrue[j] * (double)v;
                }
                double raw_t = -log(svs_u01(&rng)) / exp(eta);
                tp[i] = (float)(floor(raw_t * 256.0) / 256.0 + 0.01);
                ep[i] = svs_u01(&rng) < 0.7 ? 1u : 0u;
            }
            memcpy(c->X_b.contents, c->X_o.contents, bX);
            memcpy(c->tm_b.contents, c->tm_o.contents, bn);
            memcpy(c->ev_b.contents, c->ev_o.contents, bn);
            st = bm_cpu_stat_cox_fit_f32(Xp, tp, ep, c->ref_beta, c->ref_se, NULL, c->ref_met, &c->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "cox reference failed"); return st; }
            cands[n_cands++] = SC_VFORCE_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)(bX + 2u * bn) * 6.0;
            flops = 6.0 * (3.0 * (double)n * (double)p * (double)p);
        } else if (kind == SVS_KRIG) {
            uint32_t n = (uint32_t)request->dims[0];
            uint32_t m = (uint32_t)request->dims[1];
            bm_stat_kriging_params kp = bm_stat_kriging_params_default(n, m, 2u, BM_STAT_COV_EXPONENTIAL);
            kp.trend_order = 0u; kp.sill = 1.5f; kp.range = 1.2f; kp.nugget = 0.05f;
            st = bm_stat_kriging_params_check(&kp);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid kriging size %ux%u", n, m); return st; }
            uint32_t mb = m < 2048u ? m : 2048u;
            uint64_t ram = 3ull * (uint64_t)n * n * 4ull + 2ull * (uint64_t)n * 1024ull * 4ull + 6ull * (uint64_t)m * 4ull;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "kriging exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_krig_state *k = &s->krig;
            s->has_krig = 1; k->n = n; k->m = m; k->dim = 2u; k->mb = mb; k->params = kp;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &k->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t boc = (size_t)n * 2u * 4u, bov = (size_t)n * 4u, bqc = (size_t)m * 2u * 4u, bm = (size_t)m * 4u;
            k->oc_o = svs_alloc_shared(boc); k->ov_o = svs_alloc_shared(bov); k->qc_o = svs_alloc_shared(bqc);
            k->pr_o = svs_alloc_shared(bm); k->vr_o = svs_alloc_shared(bm);
            k->oc_b = svs_alloc_shared(boc); k->ov_b = svs_alloc_shared(bov); k->qc_b = svs_alloc_shared(bqc);
            k->pr_b = svs_alloc_shared(bm); k->vr_b = svs_alloc_shared(bm);
            k->mps_Linv = svs_alloc_shared((size_t)n * n * 4u);
            k->mps_aw = svs_alloc_shared(bov); k->mps_vf = svs_alloc_shared(bov);
            k->mps_qc_ch = svs_alloc_shared((size_t)mb * 2u * 4u);
            k->mps_pr_ch = svs_alloc_shared((size_t)mb * 4u); k->mps_vr_ch = svs_alloc_shared((size_t)mb * 4u);
            k->ref_pr = (float *)malloc(bm); k->ref_vr = (float *)malloc(bm);
            k->L = (float *)malloc((size_t)n * n * 4u);
            k->alpha_w = (float *)malloc(bov); k->Vf = (float *)malloc(bov);
            k->Ksq = (float *)malloc((size_t)n * 1024u * 4u);
            k->A_mat = (float *)malloc((size_t)n * 1024u * 4u);
            if (!k->oc_o || !k->ov_o || !k->qc_o || !k->pr_o || !k->vr_o ||
                !k->oc_b || !k->ov_b || !k->qc_b || !k->pr_b || !k->vr_b ||
                !k->mps_Linv || !k->mps_aw || !k->mps_vf || !k->mps_qc_ch || !k->mps_pr_ch || !k->mps_vr_ch ||
                !k->ref_pr || !k->ref_vr || !k->L || !k->alpha_w || !k->Vf || !k->Ksq || !k->A_mat) {
                svs_release(s); snprintf(message, message_size, "OOM allocating kriging buffers"); return BM_ERR_MEMORY;
            }
            float *oc = (float *)k->oc_o.contents, *ov = (float *)k->ov_o.contents, *qc = (float *)k->qc_o.contents;
            for (uint32_t i = 0u; i < n; i++) {
                oc[i * 2u] = (float)(10.0 * svs_u01(&rng));
                oc[i * 2u + 1u] = (float)(10.0 * svs_u01(&rng));
                ov[i] = sinf(0.5f * oc[i * 2u]) + cosf(0.5f * oc[i * 2u + 1u]) + 0.2f * (float)svs_randn(&rng);
            }
            for (uint32_t q = 0u; q < m; q++) {
                qc[q * 2u] = (float)(10.0 * svs_u01(&rng));
                qc[q * 2u + 1u] = (float)(10.0 * svs_u01(&rng));
            }
            memcpy(k->oc_b.contents, k->oc_o.contents, boc);
            memcpy(k->ov_b.contents, k->ov_o.contents, bov);
            memcpy(k->qc_b.contents, k->qc_o.contents, bqc);
            st = bm_cpu_stat_kriging_f32(oc, ov, qc, k->ref_pr, k->ref_vr, NULL, NULL, &k->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "kriging reference failed"); return st; }
            k->has_mps = svs_build_mps_krig(k);
            if (k->has_mps) {
                cands[n_cands++] = SC_MPSG_EXL1;
                cands[n_cands++] = SC_MPSG_EXL0;
                cands[n_cands++] = SC_MPSG_L1;
                cands[n_cands++] = SC_MPSG_L0;
            }
            cands[n_cands++] = SC_ACC_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)((size_t)n * n * 4u + (size_t)n * m * 4u + 2u * bm);
            flops = (1.0 / 3.0) * (double)n * (double)n * (double)n + (double)n * (double)n * (double)m;
        } else if (kind == SVS_LMM) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t p = (uint32_t)request->dims[2];
            uint32_t G = 32u;
            bm_stat_lmm_params lp = bm_stat_lmm_params_default(B, n, p, BM_STAT_LMM_REML);
            lp.grid_size = G; lp.brent_iters = 16u;
            st = bm_stat_lmm_params_check(&lp);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid lmm size %ux%ux%u", B, n, p); return st; }
            uint64_t ram = 5ull * (uint64_t)B * n * 4ull + 2ull * (uint64_t)B * G * p * 4ull + 2ull * (uint64_t)n * G * p * 4ull;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "lmm exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_lmm_state *l = &s->lmm;
            s->has_lmm = 1; l->B = B; l->n = n; l->p = p; l->G = G; l->params = lp;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &l->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t bX = (size_t)n * p * 4u, bY = (size_t)B * n * 4u, bn = (size_t)n * 4u, bBp = (size_t)B * p * 4u, bB = (size_t)B * 4u;
            l->UtX_o = svs_alloc_shared(bX); l->UtY_o = svs_alloc_shared(bY); l->eig_o = svs_alloc_shared(bn);
            l->beta_o = svs_alloc_shared(bBp); l->h2_o = svs_alloc_shared(bB); l->ll_o = svs_alloc_shared(bB);
            l->s2_o = svs_alloc_shared(bB); l->blup_o = svs_alloc_shared(bY);
            l->UtX_b = svs_alloc_shared(bX); l->UtY_b = svs_alloc_shared(bY); l->eig_b = svs_alloc_shared(bn);
            l->beta_b = svs_alloc_shared(bBp); l->h2_b = svs_alloc_shared(bB); l->ll_b = svs_alloc_shared(bB);
            l->s2_b = svs_alloc_shared(bB); l->blup_b = svs_alloc_shared(bY);
            l->mps_W = svs_alloc_shared((size_t)n * G * 4u);
            l->mps_Q = svs_alloc_shared((size_t)n * G * p * 4u);
            l->mps_ld = svs_alloc_shared((size_t)G * 4u);
            l->mps_best_g = svs_alloc_shared(bB); l->mps_best_ll = svs_alloc_shared(bB);
            l->ref_beta = (float *)malloc(bBp); l->ref_h2 = (float *)malloc(bB); l->ref_ll = (float *)malloc(bB);
            l->W_grid = (float *)malloc((size_t)n * G * 4u);
            l->Q_grid = (float *)malloc((size_t)n * G * p * 4u);
            l->ld_grid = (float *)malloc((size_t)G * 4u);
            l->Y2 = (float *)malloc(bY);
            l->YW = (float *)malloc((size_t)B * G * 4u);
            l->YQ = (float *)malloc((size_t)B * G * p * 4u);
            l->best_g = (int32_t *)malloc(bB); l->best_ll = (float *)malloc(bB);
            if (!l->UtX_o || !l->UtY_o || !l->eig_o || !l->beta_o || !l->h2_o || !l->ll_o || !l->s2_o || !l->blup_o ||
                !l->UtX_b || !l->UtY_b || !l->eig_b || !l->beta_b || !l->h2_b || !l->ll_b || !l->s2_b || !l->blup_b ||
                !l->mps_W || !l->mps_Q || !l->mps_ld || !l->mps_best_g || !l->mps_best_ll ||
                !l->ref_beta || !l->ref_h2 || !l->ref_ll || !l->W_grid || !l->Q_grid || !l->ld_grid ||
                !l->Y2 || !l->YW || !l->YQ || !l->best_g || !l->best_ll) {
                svs_release(s); snprintf(message, message_size, "OOM allocating lmm buffers"); return BM_ERR_MEMORY;
            }
            float *Xp = (float *)l->UtX_o.contents, *Yp = (float *)l->UtY_o.contents, *Ep = (float *)l->eig_o.contents;
            for (uint32_t i = 0u; i < n; i++) {
                Ep[i] = 0.05f + 4.0f * ((float)i / (float)n);
                Xp[(size_t)i * p] = 1.0f;
                for (uint32_t j = 1u; j < p; j++) Xp[(size_t)i * p + j] = (float)svs_randn(&rng);
            }
            for (uint32_t b = 0u; b < B; b++) {
                double h2t = 0.1 + 0.75 * ((double)b / (double)B);
                for (uint32_t i = 0u; i < n; i++) {
                    Yp[(size_t)b * n + i] = (float)(1.0 + 0.5 * Xp[(size_t)i * p + 1u] +
                                                    sqrt(h2t * (double)Ep[i] + (1.0 - h2t)) * svs_randn(&rng));
                }
            }
            memcpy(l->UtX_b.contents, l->UtX_o.contents, bX);
            memcpy(l->UtY_b.contents, l->UtY_o.contents, bY);
            memcpy(l->eig_b.contents, l->eig_o.contents, bn);
            st = bm_cpu_stat_lmm_reml_f32(Xp, Yp, Ep, l->ref_beta, l->ref_h2, l->ref_ll, NULL, NULL, NULL, NULL, NULL, &l->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "lmm reference failed"); return st; }
            l->has_mps = svs_build_mps_lmm(l);
            if (l->has_mps) {
                cands[n_cands++] = SC_MPSG_EXL1;
                cands[n_cands++] = SC_MPSG_EXL0;
                cands[n_cands++] = SC_MPSG_L1;
                cands[n_cands++] = SC_MPSG_L0;
            }
            cands[n_cands++] = SC_ACC_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)(bX + 2u * bY + bn + bBp + 3u * bB);
            flops = (double)B * (double)n * (2.0 * (double)G * (double)(p + 1u) + 18.0 * (double)p * (double)p);
        } else {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t p = (uint32_t)request->dims[2];
            bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(B, n, p, BM_STAT_BOOT_RADEMACHER);
            bp.seed = 0x173B007ull; bp.stream = 173ull;
            st = bm_stat_bootstrap_params_check(&bp);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "invalid bootstrap size %ux%ux%u", B, n, p); return st; }
            uint64_t ram = 2ull * (uint64_t)B * n * 4ull + 4ull * (uint64_t)B * p * 4ull + 4ull * (uint64_t)n * p * 4ull;
            if (ram > SVS_MAX_RAM_BYTES) { svs_release(s); snprintf(message, message_size, "bootstrap exceeds 6 GiB RAM cap"); return BM_ERR_RANGE; }
            svs_boot_state *b = &s->boot;
            s->has_boot = 1; b->B = B; b->n = n; b->p = p; b->params = bp;
            st = bm_gpu_stat_create((__bridge void *)g_svs_dev, (__bridge void *)g_svs_q,
                                    BM_STAT_HETERO, &b->ctx, message, message_size);
            if (st != BM_OK) { svs_release(s); return st; }
            size_t bX = (size_t)n * p * 4u, by = (size_t)n * 4u, bbb = (size_t)B * p * 4u, bpp = (size_t)p * p * 4u, bp4 = (size_t)p * 4u;
            b->X_o = svs_alloc_shared(bX); b->y_o = svs_alloc_shared(by); b->bb_o = svs_alloc_shared(bbb);
            b->bh_o = svs_alloc_shared(bp4); b->cov_o = svs_alloc_shared(bpp); b->pwy_o = svs_alloc_shared(bp4);
            b->X_b = svs_alloc_shared(bX); b->y_b = svs_alloc_shared(by); b->bb_b = svs_alloc_shared(bbb);
            b->bh_b = svs_alloc_shared(bp4); b->cov_b = svs_alloc_shared(bpp); b->pwy_b = svs_alloc_shared(bp4);
            b->mps_V = svs_alloc_shared((size_t)B * n * 4u);
            b->mps_A = svs_alloc_shared(bX); b->mps_bh = svs_alloc_shared(bp4); b->mps_se = svs_alloc_shared(bp4);
            b->ref_bb = (float *)malloc(bbb); b->ref_bh = (float *)malloc(bp4);
            b->ref_cov = (float *)malloc(bpp); b->ref_pwy = (float *)malloc(bp4);
            b->A = (float *)malloc(bX); b->G = (float *)malloc(bpp); b->Ginv = (float *)malloc(bpp);
            b->rhs = (float *)malloc(bp4); b->bhat = (float *)malloc(bp4); b->se_hc0 = (float *)malloc(bp4);
            b->V = (float *)malloc((size_t)B * n * 4u);
            b->bb_mean = (float *)malloc(bp4); b->t_obs = (float *)malloc(bp4);
            if (!b->X_o || !b->y_o || !b->bb_o || !b->bh_o || !b->cov_o || !b->pwy_o ||
                !b->X_b || !b->y_b || !b->bb_b || !b->bh_b || !b->cov_b || !b->pwy_b ||
                !b->mps_V || !b->mps_A || !b->mps_bh || !b->mps_se ||
                !b->ref_bb || !b->ref_bh || !b->ref_cov || !b->ref_pwy ||
                !b->A || !b->G || !b->Ginv || !b->rhs || !b->bhat || !b->se_hc0 ||
                !b->V || !b->bb_mean || !b->t_obs) {
                svs_release(s); snprintf(message, message_size, "OOM allocating bootstrap buffers"); return BM_ERR_MEMORY;
            }
            float *Xp = (float *)b->X_o.contents, *yp = (float *)b->y_o.contents;
            for (uint32_t i = 0u; i < n; i++) {
                Xp[(size_t)i * p] = 1.0f;
                for (uint32_t j = 1u; j < p; j++) Xp[(size_t)i * p + j] = (float)(0.5 * svs_randn(&rng));
                yp[i] = 1.0f + 0.8f * Xp[(size_t)i * p + 1u] + 0.4f * (float)svs_randn(&rng);
            }
            memcpy(b->X_b.contents, b->X_o.contents, bX);
            memcpy(b->y_b.contents, b->y_o.contents, by);
            st = bm_cpu_stat_bootstrap_f32(Xp, yp, b->ref_bb, b->ref_bh, b->ref_cov, NULL, NULL, b->ref_pwy, &b->params, NULL);
            if (st != BM_OK) { svs_release(s); snprintf(message, message_size, "bootstrap reference failed"); return st; }
            b->has_mps = svs_build_mps_boot(b);
            if (b->has_mps) {
                cands[n_cands++] = SC_MPSG_EXL1;
                cands[n_cands++] = SC_MPSG_EXL0;
                cands[n_cands++] = SC_MPSG_L1;
                cands[n_cands++] = SC_MPSG_L0;
            }
            cands[n_cands++] = SC_ACC_10C;
            cands[n_cands++] = SC_GCD_10C;
            bytes = (double)(bX + by + bbb + bpp);
            flops = 2.0 * (double)B * (double)n * (double)p + 2.0 * (double)B * (double)p * (double)p;
        }

        // Run ours once, apply optional corrupt, and verify against CPU reference
        st = svs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            svs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) svs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] =
            svs_verify_side(s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, keep fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            svs_cand c = cands[ci];
            bm_status cs = svs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && svs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < SVS_TRIAL_WARM_NS) {
                    if (svs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[SVS_TRIAL_SAMPLES];
                for (int r = 0; r < SVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = svs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, SVS_TRIAL_SAMPLES, sizeof(double), svs_cmp_double);
                    med = ts[SVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", svs_cand_name(c), med);
                double sh = svs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", svs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size, "all base candidates failed verification");
            svs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = svs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { svs_release(s); return st; }
        if (request->corrupt == VS_BASE) svs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] =
            svs_verify_side(s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)svs_run_ours_once(s);

        pair->state = s;
        pair->sample = svs_sample;
        pair->release = svs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", svs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
