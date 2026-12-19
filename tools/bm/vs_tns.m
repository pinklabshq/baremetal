// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/tns.h>

#define TVS_THREADS 10u
#define TVS_MAX_RAM_BYTES (6ull << 30)
#define TVS_TRIAL_SAMPLES 3
#define TVS_TRIAL_WARM_NS 15000000ull
#define TVS_SPIN_TIMEOUT_NS 60000000000ull
#define TVS_MAX_CANDS 6

typedef enum tvs_kind {
    TK_EXPECT = 0,
    TK_CANON = 1,
    TK_MPO_APPLY = 2,
    TK_TEBD = 3,
    TK_HEFF = 4,
    TK_DMRG = 5,
} tvs_kind;

typedef enum tvs_cand {
    TC_ACC_FAST = 0,   // cblas + $NEWLAPACK (sgesdd_/cgesdd_) on 10 cores
    TC_ACC_SVD = 1,    // cblas + $NEWLAPACK (sgesvd_/cgesvd_) on 10 cores
    TC_MPSG_EX_L1 = 2,
    TC_MPSG_EX_L0 = 3,
    TC_MPSG_L1 = 4,
    TC_MPSG_L0 = 5,
} tvs_cand;

static id<MTLDevice> g_tvs_dev;
static id<MTLCommandQueue> g_tvs_q;
static id<MTLSharedEvent> g_tvs_ev;
static uint64_t g_tvs_sig;

static bm_status tvs_open_metal(char *msg, size_t msz)
{
    if (g_tvs_dev != nil) return BM_OK;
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
    g_tvs_dev = dev;
    g_tvs_q = q;
    g_tvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg(tvs_cand c)
{
    return c >= TC_MPSG_EX_L1 && c <= TC_MPSG_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float rng_f(uint64_t *s, float lo, float hi)
{
    const double u = (double)(sm64(s) >> 11) * 0x1.0p-53;
    return (float)((double)lo + ((double)hi - (double)lo) * u);
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    return [g_tvs_dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_tvs_sig;
    [mcb encodeSignalEvent:g_tvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_tvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > TVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline size_t part_lo(size_t total, size_t tid)
{
    return (total * tid) / TVS_THREADS;
}

#define TVS_PAR(...)                                                           \
    dispatch_apply(TVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),     \
                   ^(size_t tid_) __VA_ARGS__)

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (exL1 / exL0 / L1 / L0 + .ev spin-wait)
// ---------------------------------------------------------------------------

typedef struct tvs_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} tvs_bundle;

typedef struct tvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in;
    NSArray<MPSGraphTensorData *> *l1_out;
    NSArray<MPSGraphTensorData *> *l0_in;
    NSArray<MPSGraphTensorData *> *l0_out;
} tvs_args;

static void bundle_compile(tvs_bundle *b, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *types,
                           NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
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
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fd[feeds[i]] = types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_tvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];
}

static NSArray<MPSGraphTensorData *> *map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *w in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src.count; i++) {
            if (src[i] == w) {
                found = vals[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void bundle_args(const tvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, tvs_args *a)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feeds.count];
    for (NSUInteger i = 0u; i < b->feeds.count; i++) fd[b->feeds[i]] = in[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->targets.count];
    for (NSUInteger i = 0u; i < b->targets.count; i++) {
        rd[b->targets[i]] = out[i];
    }
    a->feeds = fd;
    a->results = rd;
    a->l1_in = b->ex_l1 ? map_order(b->ex_l1.feedTensors, b->feeds, in) : nil;
    a->l1_out =
        b->ex_l1 ? map_order(b->ex_l1.targetTensors, b->targets, out) : nil;
    a->l0_in = b->ex_l0 ? map_order(b->ex_l0.feedTensors, b->feeds, in) : nil;
    a->l0_out =
        b->ex_l0 ? map_order(b->ex_l0.targetTensors, b->targets, out) : nil;
}

static bm_status bundle_encode(MPSCommandBuffer *mcb, const tvs_bundle *b,
                               const tvs_args *a, tvs_cand c)
{
    switch (c) {
    case TC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    case TC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    case TC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_METAL;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case TC_MPSG_EX_L0:
        if (b->ex_l0 == nil || a->l0_in == nil || a->l0_out == nil) {
            return BM_ERR_METAL;
        }
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->l0_in
                           resultsArray:a->l0_out
                    executionDescriptor:nil];
        return BM_OK;
    default:
        return BM_ERR_ARG;
    }
}

static void bundle_clear(tvs_bundle *b)
{
    b->g = nil;
    b->feeds = nil;
    b->targets = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void args_clear(tvs_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->l1_in = nil;
    a->l1_out = nil;
    a->l0_in = nil;
    a->l0_out = nil;
}

// ---------------------------------------------------------------------------
// Zero-Malloc Per-Thread Accelerate + $NEWLAPACK Scratch Workspace
// ---------------------------------------------------------------------------

typedef struct tvs_lapack_ws {
    float *fbuf;       // general float scratch (chain/env/M/U/Vt/T1/T2)
    float *lwork;      // LAPACK float work (sized via LWORK=-1 query)
    __LAPACK_int lwork_n;
    __LAPACK_int *iwork;
    __LAPACK_int iwork_n;
    float *rwork;      // complex SVD rwork
    size_t rwork_n;
    float *tau;
    float *svals;
} tvs_lapack_ws;

static void ws_free(tvs_lapack_ws *w)
{
    free(w->fbuf);
    free(w->lwork);
    free(w->iwork);
    free(w->rwork);
    free(w->tau);
    free(w->svals);
    memset(w, 0, sizeof *w);
}

// Checked real thin QR of column-major A[m x n] (m >= n), writing R[n x n] row-major
// and overwriting A with column-major Q[m x n]. Returns 0 on success, nonzero on LAPACK error.
static int lapack_qr_cm_f32(__LAPACK_int m, __LAPACK_int n, float *A_cm,
                            float *R_rm, tvs_lapack_ws *w)
{
    __LAPACK_int info = 0;
    sgeqrf_(&m, &n, A_cm, &m, w->tau, w->lwork, &w->lwork_n, &info);
    if (info != 0) return (int)info;
    memset(R_rm, 0, (size_t)n * (size_t)n * sizeof(float));
    for (__LAPACK_int j = 0; j < n; j++) {
        for (__LAPACK_int i = 0; i <= j; i++) {
            R_rm[(size_t)i * (size_t)n + (size_t)j] =
                A_cm[(size_t)j * (size_t)m + (size_t)i];
        }
    }
    sorgqr_(&m, &n, &n, A_cm, &m, w->tau, w->lwork, &w->lwork_n, &info);
    return (int)info;
}

// Checked real thin SVD of row-major M[m x n] via zero-transpose column-major M^T[n x m]:
// Outputs row-major U[m x k], S[k], row-major Vt[k x n] where k = min(m, n).
static int lapack_svd_rm_f32(__LAPACK_int m, __LAPACK_int n, float *M_rm,
                             float *U_rm, float *S, float *Vt_rm, int use_dd,
                             tvs_lapack_ws *w)
{
    const __LAPACK_int k = m < n ? m : n;
    __LAPACK_int info = 0;
    if (use_dd) {
        char jobz = 'S';
        sgesdd_(&jobz, &n, &m, M_rm, &n, S, Vt_rm, &n, U_rm, &k, w->lwork,
                &w->lwork_n, w->iwork, &info);
    } else {
        char jobu = 'S', jobvt = 'S';
        sgesvd_(&jobu, &jobvt, &n, &m, M_rm, &n, S, Vt_rm, &n, U_rm, &k,
                w->lwork, &w->lwork_n, &info);
    }
    return (int)info;
}

// Checked complex thin SVD of row-major M[m x n] (interleaved complex float2) via
// zero-transpose column-major M^T[n x m]. Outputs row-major U[m x k], S[k], Vh[k x n].
static int lapack_svd_rm_c32(__LAPACK_int m, __LAPACK_int n, float *M_rm,
                             float *U_rm, float *S, float *Vh_rm, int use_dd,
                             tvs_lapack_ws *w)
{
    const __LAPACK_int k = m < n ? m : n;
    __LAPACK_int info = 0;
    __LAPACK_int clwork = w->lwork_n / 2;
    if (use_dd) {
        char jobz = 'S';
        cgesdd_(&jobz, &n, &m, (__LAPACK_float_complex *)M_rm, &n, S,
                (__LAPACK_float_complex *)Vh_rm, &n,
                (__LAPACK_float_complex *)U_rm, &k,
                (__LAPACK_float_complex *)w->lwork, &clwork, w->rwork, w->iwork,
                &info);
    } else {
        char jobu = 'S', jobvt = 'S';
        cgesvd_(&jobu, &jobvt, &n, &m, (__LAPACK_float_complex *)M_rm, &n, S,
                (__LAPACK_float_complex *)Vh_rm, &n,
                (__LAPACK_float_complex *)U_rm, &k,
                (__LAPACK_float_complex *)w->lwork, &clwork, w->rwork, &info);
    }
    return (int)info;
}

static inline float vn_entropy_f32(const float *s, uint32_t k)
{
    double tot = 0.0;
    for (uint32_t i = 0u; i < k; i++) tot += (double)s[i] * (double)s[i];
    if (tot <= 0.0) return 0.0f;
    double ent = 0.0;
    for (uint32_t i = 0u; i < k; i++) {
        const double p = ((double)s[i] * (double)s[i]) / tot;
        if (p > 1e-30) ent -= p * log(p);
    }
    return (float)ent;
}

static inline uint32_t trunc_rank_f32(const float *s, uint32_t k,
                                      uint32_t chi_max, float cutoff,
                                      float *disc_out)
{
    uint32_t rk = k < chi_max ? k : chi_max;
    if (rk == 0u) rk = 1u;
    if (cutoff > 0.0f && k > 0u && s[0] > 0.0f) {
        const float thresh = cutoff * s[0];
        uint32_t rc = 1u;
        while (rc < rk && s[rc] >= thresh) rc++;
        rk = rc;
    }
    double d = 0.0;
    for (uint32_t i = rk; i < k; i++) d += (double)s[i] * (double)s[i];
    if (disc_out != NULL) *disc_out = (float)d;
    return rk;
}

// ---------------------------------------------------------------------------
// State Struct Shared by All 6 Cases
// ---------------------------------------------------------------------------

typedef struct tvs_state {
    tvs_kind kind;
    tvs_cand best_base;
    uint32_t L, d, chi, dw, batch, steps, n_sweeps, lanc_k;
    bm_gpu_tns *eng;

    // Our side buffers
    id<MTLBuffer> psi_in, mpo_buf, gf_buf, gh_buf;
    id<MTLBuffer> L_env, R_env, W1_buf, W2_buf, th_in;
    id<MTLBuffer> psi_out, ov_out, ex_out, ent_out, disc_out, norm_out;
    id<MTLBuffer> th_out, e_out, sw_e_out;

    // Base side buffers (separate copy of inputs & outputs)
    id<MTLBuffer> b_psi_in, b_mpo_buf, b_gf_buf, b_gh_buf;
    id<MTLBuffer> b_L_env, b_R_env, b_W1_buf, b_W2_buf, b_th_in;
    id<MTLBuffer> b_psi_out, b_ov_out, b_ex_out, b_ent_out, b_disc_out, b_norm_out;
    id<MTLBuffer> b_th_out, b_e_out, b_sw_e_out;

    // MPSGraph bundle + args (Cases 1 and 5)
    int has_mpsg;
    tvs_bundle bnd;
    tvs_args bargs;

    // Zero-malloc 10-core Accelerate / $NEWLAPACK workspaces
    tvs_lapack_ws ws[TVS_THREADS];
} tvs_state;

// ---------------------------------------------------------------------------
// 10-Core Accelerate Baselines (Zero-Malloc, Checked LAPACK Info)
// ---------------------------------------------------------------------------

static bm_status base_acc_expect(tvs_state *st)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi, dw = st->dw;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
    const size_t mpo_site = (size_t)dw * dw * D * D;
    const float *psi = (const float *)st->b_psi_in.contents;
    const float *mpo = (const float *)st->b_mpo_buf.contents;
    float *ov = (float *)st->b_ov_out.contents;
    float *ex = (float *)st->b_ex_out.contents;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        float *wk = st->ws[tid_].fbuf;
        float *E0 = wk;
        float *E1 = E0 + (size_t)dw * c2;
        float *U = E1 + (size_t)dw * c2;
        float *tmp = U + (size_t)dw * D * c2;
        for (size_t b = b0; b < b1; b++) {
            const float *pb = psi + b * (size_t)L * site;
            // Overlap <psi|psi>
            memset(E0, 0, c2 * sizeof(float));
            E0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                const float *Ai = pb + (size_t)i * site;
                memset(E1, 0, c2 * sizeof(float));
                for (uint32_t s = 0u; s < D; s++) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)dl, (int)dr, (int)dl, 1.0f, E0, (int)chi,
                                Ai + (size_t)s * c2, (int)chi, 0.0f, tmp,
                                (int)chi);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)dr, (int)dr, (int)dl, 1.0f,
                                Ai + (size_t)s * c2, (int)chi, tmp, (int)chi,
                                1.0f, E1, (int)chi);
                }
                float *sw = E0;
                E0 = E1;
                E1 = sw;
            }
            ov[b] = E0[0];
            // MPO expectation <psi|H|psi>
            memset(E0, 0, (size_t)dw * c2 * sizeof(float));
            E0[0] = 1.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                const uint32_t wl_m = (i == 0u) ? 1u : dw;
                const uint32_t wr_m = (i + 1u == L) ? 1u : dw;
                const float *Ai = pb + (size_t)i * site;
                const float *Wi = mpo + (size_t)i * mpo_site;
                memset(U, 0, (size_t)wr_m * D * c2 * sizeof(float));
                for (uint32_t wl = 0u; wl < wl_m; wl++) {
                    for (uint32_t s = 0u; s < D; s++) {
                        int nz = 0;
                        for (uint32_t wr = 0u; wr < wr_m && !nz; wr++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                if (Wi[(((size_t)wl * dw + wr) * D + sp) * D + s] != 0.0f) {
                                    nz = 1;
                                    break;
                                }
                            }
                        }
                        if (!nz) continue;
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)dl, (int)dr, (int)dl, 1.0f,
                                    E0 + (size_t)wl * c2, (int)chi,
                                    Ai + (size_t)s * c2, (int)chi, 0.0f, tmp,
                                    (int)chi);
                        for (uint32_t wr = 0u; wr < wr_m; wr++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                const float wv =
                                    Wi[(((size_t)wl * dw + wr) * D + sp) * D + s];
                                if (wv == 0.0f) continue;
                                float *dst = U + ((size_t)wr * D + sp) * c2;
                                for (uint32_t r = 0u; r < dl; r++) {
                                    cblas_saxpy((int)dr, wv,
                                                tmp + (size_t)r * chi, 1,
                                                dst + (size_t)r * chi, 1);
                                }
                            }
                        }
                    }
                }
                memset(E1, 0, (size_t)dw * c2 * sizeof(float));
                for (uint32_t wr = 0u; wr < wr_m; wr++) {
                    for (uint32_t sp = 0u; sp < D; sp++) {
                        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    (int)dr, (int)dr, (int)dl, 1.0f,
                                    Ai + (size_t)sp * c2, (int)chi,
                                    U + ((size_t)wr * D + sp) * c2, (int)chi,
                                    1.0f, E1 + (size_t)wr * c2, (int)chi);
                    }
                }
                float *sw = E0;
                E0 = E1;
                E1 = sw;
            }
            ex[b] = E0[0];
        }
    });
    return BM_OK;
}

static bm_status base_acc_canon(tvs_state *st, int use_dd)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
    const size_t chain = (size_t)L * site;
    const size_t max_m = (size_t)D * chi;
    const float *pin = (const float *)st->b_psi_in.contents;
    float *pout = (float *)st->b_psi_out.contents;
    float *ent = (float *)st->b_ent_out.contents;
    float *dsc = (float *)st->b_disc_out.contents;
    float *nrm = (float *)st->b_norm_out.contents;
    __block int any_err = 0;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        tvs_lapack_ws *w = &st->ws[tid_];
        float *cur = w->fbuf;
        float *M = cur + chain;
        float *U = M + max_m * chi;
        float *Vt = U + max_m * chi;
        float *R = Vt + chi * chi;
        float *tmp = R + max_m * chi;
        uint32_t r_dim[513];
        for (size_t b = b0; b < b1; b++) {
            memcpy(cur, pin + b * chain, chain * sizeof(float));
            float *po = pout + b * chain;
            memset(po, 0, chain * sizeof(float));
            for (uint32_t i = 0u; i <= L; i++) {
                r_dim[i] = (i == 0u || i == L) ? 1u : chi;
            }
            // Sweep 1: right-to-left QR
            for (int ii = (int)L - 1; ii >= 1; ii--) {
                const uint32_t i = (uint32_t)ii;
                const uint32_t dl = r_dim[i], dr = r_dim[i + 1u],
                               dlp = r_dim[i - 1u];
                const uint32_t rows = D * dr, cols = dl;
                float *Ai = cur + (size_t)i * site;
                float *Ap = cur + (size_t)(i - 1u) * site;
                if (rows >= cols) {
                    // Column-major M[rows x cols]
                    for (uint32_t a = 0u; a < cols; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                M[(size_t)a * rows + (size_t)s * dr + bt] =
                                    Ai[(size_t)s * c2 + (size_t)a * chi + bt];
                            }
                        }
                    }
                    if (lapack_qr_cm_f32((__LAPACK_int)rows, (__LAPACK_int)cols,
                                         M, R, w) != 0) {
                        __sync_fetch_and_or(&any_err, 1);
                        break;
                    }
                    memset(Ai, 0, site * sizeof(float));
                    for (uint32_t a = 0u; a < cols; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                Ai[(size_t)s * c2 + (size_t)a * chi + bt] =
                                    M[(size_t)a * rows + (size_t)s * dr + bt];
                            }
                        }
                    }
                    for (uint32_t s = 0u; s < D; s++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)dlp, (int)cols, (int)cols, 1.0f,
                                    Ap + (size_t)s * c2, (int)chi, R, (int)cols,
                                    0.0f, tmp, (int)chi);
                        memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                        for (uint32_t r = 0u; r < dlp; r++) {
                            memcpy(Ap + (size_t)s * c2 + (size_t)r * chi,
                                   tmp + (size_t)r * chi, cols * sizeof(float));
                        }
                    }
                } else {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                M[(size_t)a * rows + (size_t)s * dr + bt] =
                                    Ai[(size_t)s * c2 + (size_t)a * chi + bt];
                            }
                        }
                    }
                    memset(Ai, 0, site * sizeof(float));
                    for (uint32_t r = 0u; r < rows; r++) {
                        const uint32_t s = r / dr, bt = r - s * dr;
                        Ai[(size_t)s * c2 + (size_t)r * chi + bt] = 1.0f;
                    }
                    for (uint32_t s = 0u; s < D; s++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)dlp, (int)rows, (int)dl, 1.0f,
                                    Ap + (size_t)s * c2, (int)chi, M, (int)rows,
                                    0.0f, tmp, (int)chi);
                        memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                        for (uint32_t r = 0u; r < dlp; r++) {
                            memcpy(Ap + (size_t)s * c2 + (size_t)r * chi,
                                   tmp + (size_t)r * chi, rows * sizeof(float));
                        }
                    }
                    r_dim[i] = rows;
                }
            }
            // Sweep 2: left-to-right TT-SVD
            uint32_t cur_dl = 1u;
            float disc_tot = 0.0f;
            for (uint32_t i = 0u; i + 1u < L; i++) {
                const uint32_t dr = r_dim[i + 1u];
                const uint32_t m = D * cur_dl, n = dr;
                const uint32_t k = m < n ? m : n;
                const float *Ai = cur + (size_t)i * site;
                for (uint32_t s = 0u; s < D; s++) {
                    for (uint32_t a = 0u; a < cur_dl; a++) {
                        memcpy(M + (size_t)(s * cur_dl + a) * n,
                               Ai + (size_t)s * c2 + (size_t)a * chi,
                               n * sizeof(float));
                    }
                }
                if (lapack_svd_rm_f32((__LAPACK_int)m, (__LAPACK_int)n, M, U,
                                      w->svals, Vt, use_dd, w) != 0) {
                    __sync_fetch_and_or(&any_err, 1);
                    break;
                }
                float bd = 0.0f;
                const uint32_t rk = trunc_rank_f32(w->svals, k, chi, 0.0f, &bd);
                disc_tot += bd;
                ent[b * (L - 1u) + i] = vn_entropy_f32(w->svals, k);
                float *Ao = po + (size_t)i * site;
                for (uint32_t s = 0u; s < D; s++) {
                    for (uint32_t a = 0u; a < cur_dl; a++) {
                        memcpy(Ao + (size_t)s * c2 + (size_t)a * chi,
                               U + (size_t)(s * cur_dl + a) * k,
                               rk * sizeof(float));
                    }
                }
                for (uint32_t r = 0u; r < rk; r++) {
                    const float sv = w->svals[r];
                    for (uint32_t c = 0u; c < n; c++) {
                        R[(size_t)r * n + c] = sv * Vt[(size_t)r * n + c];
                    }
                }
                const uint32_t dr_n = r_dim[i + 2u];
                float *An = cur + (size_t)(i + 1u) * site;
                for (uint32_t s = 0u; s < D; s++) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)rk, (int)dr_n, (int)n, 1.0f, R, (int)n,
                                An + (size_t)s * c2, (int)chi, 0.0f, tmp,
                                (int)chi);
                    memset(An + (size_t)s * c2, 0, c2 * sizeof(float));
                    for (uint32_t r = 0u; r < rk; r++) {
                        memcpy(An + (size_t)s * c2 + (size_t)r * chi,
                               tmp + (size_t)r * chi, dr_n * sizeof(float));
                    }
                }
                cur_dl = rk;
            }
            const float *Al = cur + (size_t)(L - 1u) * site;
            float *Aol = po + (size_t)(L - 1u) * site;
            double n2 = 0.0;
            for (uint32_t s = 0u; s < D; s++) {
                for (uint32_t a = 0u; a < cur_dl; a++) {
                    const float v = Al[(size_t)s * c2 + (size_t)a * chi];
                    n2 += (double)v * (double)v;
                }
            }
            const float fn = (float)sqrt(n2);
            nrm[b] = fn;
            dsc[b] = disc_tot;
            const float inv = fn > 0.0f ? (1.0f / fn) : 1.0f;
            for (uint32_t s = 0u; s < D; s++) {
                for (uint32_t a = 0u; a < cur_dl; a++) {
                    Aol[(size_t)s * c2 + (size_t)a * chi] =
                        Al[(size_t)s * c2 + (size_t)a * chi] * inv;
                }
            }
        }
    });
    return any_err ? BM_ERR_NONFINITE : BM_OK;
}

static bm_status base_acc_mpo_apply(tvs_state *st, int use_dd)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi, dw = st->dw;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
    const size_t chain = (size_t)L * site;
    const size_t mpo_site = (size_t)dw * dw * D * D;
    const size_t max_m = (size_t)D * chi, max_n = (size_t)dw * chi;
    const size_t max_k = max_m < max_n ? max_m : max_n;
    const float *pin = (const float *)st->b_psi_in.contents;
    const float *mpo = (const float *)st->b_mpo_buf.contents;
    float *pout = (float *)st->b_psi_out.contents;
    float *dsc = (float *)st->b_disc_out.contents;
    __block int any_err = 0;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        tvs_lapack_ws *w = &st->ws[tid_];
        float *C = w->fbuf;
        float *T = C + (size_t)chi * max_n;
        float *M = T + (size_t)chi * dw * D * chi;
        float *U = M + max_m * max_n;
        float *Vt = U + max_m * max_k;
        for (size_t b = b0; b < b1; b++) {
            const float *pb = pin + b * chain;
            float *po = pout + b * chain;
            memset(po, 0, chain * sizeof(float));
            C[0] = 1.0f;
            uint32_t rc = 1u;
            float disc_tot = 0.0f;
            for (uint32_t i = 0u; i < L; i++) {
                const uint32_t dl = (i == 0u) ? 1u : chi;
                const uint32_t dr = (i + 1u == L) ? 1u : chi;
                const uint32_t wl_m = (i == 0u) ? 1u : dw;
                const uint32_t wr_m = (i + 1u == L) ? 1u : dw;
                const float *Ai = pb + (size_t)i * site;
                const float *Wi = mpo + (size_t)i * mpo_site;
                // T[r, wl, s, ar] = sum_al C[r, wl*dl + al] * Ai[s, al, ar]
                for (uint32_t wl = 0u; wl < wl_m; wl++) {
                    for (uint32_t s = 0u; s < D; s++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)rc, (int)dr, (int)dl, 1.0f,
                                    C + (size_t)wl * dl, (int)(wl_m * dl),
                                    Ai + (size_t)s * c2, (int)chi, 0.0f,
                                    T + ((size_t)wl * D + s) * (size_t)rc * dr,
                                    (int)dr);
                    }
                }
                const uint32_t m = D * rc, n = wr_m * dr;
                memset(M, 0, (size_t)m * n * sizeof(float));
                for (uint32_t wl = 0u; wl < wl_m; wl++) {
                    for (uint32_t wr = 0u; wr < wr_m; wr++) {
                        for (uint32_t sp = 0u; sp < D; sp++) {
                            for (uint32_t s = 0u; s < D; s++) {
                                const float wv =
                                    Wi[(((size_t)wl * dw + wr) * D + sp) * D + s];
                                if (wv == 0.0f) continue;
                                const float *src =
                                    T + ((size_t)wl * D + s) * (size_t)rc * dr;
                                for (uint32_t r = 0u; r < rc; r++) {
                                    float *dst =
                                        M + (size_t)(sp * rc + r) * n +
                                        (size_t)wr * dr;
                                    cblas_saxpy((int)dr, wv,
                                                src + (size_t)r * dr, 1, dst, 1);
                                }
                            }
                        }
                    }
                }
                float *Ao = po + (size_t)i * site;
                if (i + 1u == L) {
                    for (uint32_t sp = 0u; sp < D; sp++) {
                        for (uint32_t r = 0u; r < rc; r++) {
                            Ao[(size_t)sp * c2 + (size_t)r * chi] =
                                M[sp * rc + r];
                        }
                    }
                } else {
                    const uint32_t k = m < n ? m : n;
                    if (lapack_svd_rm_f32((__LAPACK_int)m, (__LAPACK_int)n, M,
                                          U, w->svals, Vt, use_dd, w) != 0) {
                        __sync_fetch_and_or(&any_err, 1);
                        break;
                    }
                    float bd = 0.0f;
                    const uint32_t rk =
                        trunc_rank_f32(w->svals, k, chi, 0.0f, &bd);
                    disc_tot += bd;
                    for (uint32_t sp = 0u; sp < D; sp++) {
                        for (uint32_t r = 0u; r < rc; r++) {
                            memcpy(Ao + (size_t)sp * c2 + (size_t)r * chi,
                                   U + (size_t)(sp * rc + r) * k,
                                   rk * sizeof(float));
                        }
                    }
                    for (uint32_t r = 0u; r < rk; r++) {
                        const float sv = w->svals[r];
                        for (uint32_t c = 0u; c < n; c++) {
                            C[(size_t)r * n + c] = sv * Vt[(size_t)r * n + c];
                        }
                    }
                    rc = rk;
                }
            }
            dsc[b] = disc_tot;
        }
    });
    return any_err ? BM_ERR_NONFINITE : BM_OK;
}

static bm_status base_acc_tebd(tvs_state *st, int use_dd)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi;
    const uint32_t p2 = D * D;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2 * 2u;
    const size_t chain = (size_t)L * site;
    const size_t max_d = (size_t)D * chi;
    const float *pin = (const float *)st->b_psi_in.contents;
    const float *gf = (const float *)st->b_gf_buf.contents;
    const float *gh = (const float *)st->b_gh_buf.contents;
    float *pout = (float *)st->b_psi_out.contents;
    float *dsc = (float *)st->b_disc_out.contents;
    float *ent = (float *)st->b_ent_out.contents;
    const __LAPACK_float_complex one_c = {1.0f, 0.0f};
    const __LAPACK_float_complex zero_c = {0.0f, 0.0f};
    __block int any_err = 0;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        tvs_lapack_ws *w = &st->ws[tid_];
        float *th = w->fbuf;
        float *th_g = th + (size_t)p2 * c2 * 2u;
        float *M = th_g + (size_t)p2 * c2 * 2u;
        float *U = M + max_d * max_d * 2u;
        float *Vh = U + max_d * max_d * 2u;

        void (^apply_bond)(float *, float *, const float *, uint32_t, float *,
                           float *, int) = ^(float *Ai, float *Aj,
                                             const float *G, uint32_t bond,
                                             float *bd_acc, float *ent_b,
                                             int sv_ent) {
            const uint32_t dl = (bond == 0u) ? 1u : chi;
            const uint32_t dr = (bond + 2u == L) ? 1u : chi;
            const uint32_t m = D * dl, n = D * dr;
            const uint32_t k = m < n ? m : n;
            const __LAPACK_float_complex alpha_c = one_c;
            const __LAPACK_float_complex beta_c = zero_c;
            for (uint32_t s1 = 0u; s1 < D; s1++) {
                for (uint32_t s2 = 0u; s2 < D; s2++) {
                    cblas_cgemm(
                        CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)dl,
                        (int)dr, (int)chi, &alpha_c,
                        (const __LAPACK_float_complex *)(Ai + (size_t)s1 * c2 * 2u),
                        (int)chi,
                        (const __LAPACK_float_complex *)(Aj + (size_t)s2 * c2 * 2u),
                        (int)chi, &beta_c,
                        (__LAPACK_float_complex *)(th + (size_t)(s1 * D + s2) * c2 * 2u),
                        (int)chi);
                }
            }
            // Apply 2-site complex gate G[p2 x p2]
            for (uint32_t s12p = 0u; s12p < p2; s12p++) {
                float *dst = th_g + (size_t)s12p * c2 * 2u;
                memset(dst, 0, c2 * 2u * sizeof(float));
                for (uint32_t s12 = 0u; s12 < p2; s12++) {
                    const float gr = G[(s12p * p2 + s12) * 2u];
                    const float gi = G[(s12p * p2 + s12) * 2u + 1u];
                    if (gr == 0.0f && gi == 0.0f) continue;
                    const float *src = th + (size_t)s12 * c2 * 2u;
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t bt = 0u; bt < dr; bt++) {
                            const size_t idx = ((size_t)a * chi + bt) * 2u;
                            const float sr = src[idx], si = src[idx + 1u];
                            dst[idx] += gr * sr - gi * si;
                            dst[idx + 1u] += gr * si + gi * sr;
                        }
                    }
                }
            }
            for (uint32_t s1 = 0u; s1 < D; s1++) {
                for (uint32_t a = 0u; a < dl; a++) {
                    const uint32_t r = s1 * dl + a;
                    for (uint32_t s2 = 0u; s2 < D; s2++) {
                        const float *src =
                            th_g + ((size_t)(s1 * D + s2) * c2 + (size_t)a * chi) * 2u;
                        memcpy(M + ((size_t)r * n + (size_t)s2 * dr) * 2u, src,
                               (size_t)dr * 2u * sizeof(float));
                    }
                }
            }
            if (lapack_svd_rm_c32((__LAPACK_int)m, (__LAPACK_int)n, M, U,
                                  w->svals, Vh, use_dd, w) != 0) {
                __sync_fetch_and_or(&any_err, 1);
                return;
            }
            float bd = 0.0f;
            const uint32_t rk = trunc_rank_f32(w->svals, k, chi, 0.0f, &bd);
            *bd_acc += bd;
            if (sv_ent) ent_b[bond] = vn_entropy_f32(w->svals, k);
            memset(Ai, 0, site * sizeof(float));
            memset(Aj, 0, site * sizeof(float));
            for (uint32_t s1 = 0u; s1 < D; s1++) {
                for (uint32_t a = 0u; a < dl; a++) {
                    const uint32_t r = s1 * dl + a;
                    float *da =
                        Ai + ((size_t)s1 * c2 + (size_t)a * chi) * 2u;
                    const float *su = U + (size_t)r * k * 2u;
                    for (uint32_t j = 0u; j < rk; j++) {
                        const float rt = sqrtf(w->svals[j]);
                        da[2u * j] = su[2u * j] * rt;
                        da[2u * j + 1u] = su[2u * j + 1u] * rt;
                    }
                }
            }
            for (uint32_t j = 0u; j < rk; j++) {
                const float rt = sqrtf(w->svals[j]);
                for (uint32_t s2 = 0u; s2 < D; s2++) {
                    float *db =
                        Aj + ((size_t)s2 * c2 + (size_t)j * chi) * 2u;
                    const float *sv =
                        Vh + ((size_t)j * n + (size_t)s2 * dr) * 2u;
                    for (uint32_t bt = 0u; bt < dr; bt++) {
                        db[2u * bt] = sv[2u * bt] * rt;
                        db[2u * bt + 1u] = sv[2u * bt + 1u] * rt;
                    }
                }
            }
        };

        for (size_t b = b0; b < b1; b++) {
            float *po = pout + b * chain;
            memcpy(po, pin + b * chain, chain * sizeof(float));
            float disc_tot = 0.0f;
            float *ent_b = ent + b * (L - 1u);
            for (uint32_t i = 0u; i + 1u < L; i += 2u) {
                apply_bond(po + (size_t)i * site, po + (size_t)(i + 1u) * site,
                           gh + (size_t)i * p2 * p2 * 2u, i, &disc_tot, ent_b,
                           0);
            }
            for (uint32_t s = 0u; s < st->steps; s++) {
                const int last = (s + 1u == st->steps);
                for (uint32_t i = 1u; i + 1u < L; i += 2u) {
                    apply_bond(po + (size_t)i * site,
                               po + (size_t)(i + 1u) * site,
                               gf + (size_t)i * p2 * p2 * 2u, i, &disc_tot,
                               ent_b, last);
                }
                const float *ge = last ? gh : gf;
                for (uint32_t i = 0u; i + 1u < L; i += 2u) {
                    apply_bond(po + (size_t)i * site,
                               po + (size_t)(i + 1u) * site,
                               ge + (size_t)i * p2 * p2 * 2u, i, &disc_tot,
                               ent_b, last);
                }
            }
            dsc[b] = disc_tot;
        }
    });
    return any_err ? BM_ERR_NONFINITE : BM_OK;
}

static bm_status base_acc_heff(tvs_state *st)
{
    const uint32_t B = st->batch, D = st->d, chi = st->chi, dw = st->dw;
    const uint32_t p2 = D * D;
    const size_t c2 = (size_t)chi * chi;
    const float *Le = (const float *)st->b_L_env.contents;
    const float *Re = (const float *)st->b_R_env.contents;
    const float *W1 = (const float *)st->b_W1_buf.contents;
    const float *W2 = (const float *)st->b_W2_buf.contents;
    const float *ti = (const float *)st->b_th_in.contents;
    float *to = (float *)st->b_th_out.contents;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        float *T1 = st->ws[tid_].fbuf;
        float *T2 = T1 + (size_t)dw * p2 * c2;
        for (size_t b = b0; b < b1; b++) {
            const float *Lb = Le + b * (size_t)dw * c2;
            const float *Rb = Re + b * (size_t)dw * c2;
            const float *Tb = ti + b * (size_t)p2 * c2;
            float *Yb = to + b * (size_t)p2 * c2;
            for (uint32_t wl = 0u; wl < dw; wl++) {
                for (uint32_t s12 = 0u; s12 < p2; s12++) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)chi, (int)chi, (int)chi, 1.0f,
                                Lb + (size_t)wl * c2, (int)chi,
                                Tb + (size_t)s12 * c2, (int)chi, 0.0f,
                                T1 + ((size_t)wl * p2 + s12) * c2, (int)chi);
                }
            }
            memset(T2, 0, (size_t)dw * p2 * c2 * sizeof(float));
            for (uint32_t wl = 0u; wl < dw; wl++) {
                for (uint32_t wm = 0u; wm < dw; wm++) {
                    for (uint32_t s1p = 0u; s1p < D; s1p++) {
                        for (uint32_t s1 = 0u; s1 < D; s1++) {
                            const float wv =
                                W1[(((size_t)wl * dw + wm) * D + s1p) * D + s1];
                            if (wv == 0.0f) continue;
                            for (uint32_t s2 = 0u; s2 < D; s2++) {
                                cblas_saxpy(
                                    (int)c2, wv,
                                    T1 + ((size_t)wl * p2 + s1 * D + s2) * c2,
                                    1,
                                    T2 + ((size_t)wm * p2 + s1p * D + s2) * c2,
                                    1);
                            }
                        }
                    }
                }
            }
            memset(T1, 0, (size_t)dw * p2 * c2 * sizeof(float));
            for (uint32_t wm = 0u; wm < dw; wm++) {
                for (uint32_t wr = 0u; wr < dw; wr++) {
                    for (uint32_t s2p = 0u; s2p < D; s2p++) {
                        for (uint32_t s2 = 0u; s2 < D; s2++) {
                            const float wv =
                                W2[(((size_t)wm * dw + wr) * D + s2p) * D + s2];
                            if (wv == 0.0f) continue;
                            for (uint32_t s1p = 0u; s1p < D; s1p++) {
                                cblas_saxpy(
                                    (int)c2, wv,
                                    T2 + ((size_t)wm * p2 + s1p * D + s2) * c2,
                                    1,
                                    T1 + ((size_t)wr * p2 + s1p * D + s2p) * c2,
                                    1);
                            }
                        }
                    }
                }
            }
            memset(Yb, 0, (size_t)p2 * c2 * sizeof(float));
            for (uint32_t wr = 0u; wr < dw; wr++) {
                for (uint32_t s12 = 0u; s12 < p2; s12++) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)chi, (int)chi, (int)chi, 1.0f,
                                T1 + ((size_t)wr * p2 + s12) * c2, (int)chi,
                                Rb + (size_t)wr * c2, (int)chi, 1.0f,
                                Yb + (size_t)s12 * c2, (int)chi);
                }
            }
        }
    });
    return BM_OK;
}

static bm_status base_acc_dmrg(tvs_state *st, int use_dd)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi,
                   dw = st->dw, lk = st->lanc_k;
    const uint32_t p2 = D * D;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
    const size_t chain = (size_t)L * site;
    const size_t env_sz = (size_t)dw * c2, th_sz = (size_t)p2 * c2;
    const size_t mpo_site = (size_t)dw * dw * p2;
    const size_t max_d = (size_t)D * chi;
    const float *pin = (const float *)st->b_psi_in.contents;
    const float *mpo = (const float *)st->b_mpo_buf.contents;
    float *pout = (float *)st->b_psi_out.contents;
    float *eout = (float *)st->b_e_out.contents;
    float *swe = (float *)st->b_sw_e_out.contents;
    float *ent = (float *)st->b_ent_out.contents;
    __block int any_err = 0;

    TVS_PAR({
        const size_t b0 = part_lo(B, tid_), b1 = part_lo(B, tid_ + 1u);
        tvs_lapack_ws *w = &st->ws[tid_];
        float *Lenv = w->fbuf;
        float *Renv = Lenv + (size_t)(L + 1u) * env_sz;
        float *Q_buf = Renv + (size_t)(L + 1u) * env_sz;
        float *w_buf = Q_buf + (size_t)lk * th_sz;
        float *theta = w_buf + th_sz;
        float *T1 = theta + th_sz;
        float *T2 = T1 + (size_t)dw * th_sz;
        float *M = T2 + (size_t)dw * th_sz;
        float *U = M + max_d * max_d;
        float *Vt = U + max_d * max_d;
        float *R_tmp = Vt + max_d * max_d;
        uint32_t r_dim[513];

        void (^upd_L)(uint32_t, uint32_t, uint32_t, uint32_t, const float *,
                      const float *, const float *, float *) =
            ^(uint32_t dl, uint32_t dr, uint32_t wl_m, uint32_t wr_m,
              const float *Lp, const float *Wi, const float *Ai, float *Ln) {
                memset(T1, 0, (size_t)wr_m * D * c2 * sizeof(float));
                for (uint32_t wl = 0u; wl < wl_m; wl++) {
                    for (uint32_t s = 0u; s < D; s++) {
                        int nz = 0;
                        for (uint32_t wr = 0u; wr < wr_m && !nz; wr++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                if (Wi[(((size_t)wl * dw + wr) * D + sp) * D + s] != 0.0f) {
                                    nz = 1;
                                    break;
                                }
                            }
                        }
                        if (!nz) continue;
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)dl, (int)dr, (int)dl, 1.0f,
                                    Lp + (size_t)wl * c2, (int)chi,
                                    Ai + (size_t)s * c2, (int)chi, 0.0f, M,
                                    (int)chi);
                        for (uint32_t wr = 0u; wr < wr_m; wr++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                const float wv =
                                    Wi[(((size_t)wl * dw + wr) * D + sp) * D + s];
                                if (wv == 0.0f) continue;
                                float *dst = T1 + ((size_t)wr * D + sp) * c2;
                                for (uint32_t r = 0u; r < dl; r++) {
                                    cblas_saxpy((int)dr, wv,
                                                M + (size_t)r * chi, 1,
                                                dst + (size_t)r * chi, 1);
                                }
                            }
                        }
                    }
                }
                memset(Ln, 0, env_sz * sizeof(float));
                for (uint32_t wr = 0u; wr < wr_m; wr++) {
                    for (uint32_t sp = 0u; sp < D; sp++) {
                        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    (int)dr, (int)dr, (int)dl, 1.0f,
                                    Ai + (size_t)sp * c2, (int)chi,
                                    T1 + ((size_t)wr * D + sp) * c2, (int)chi,
                                    1.0f, Ln + (size_t)wr * c2, (int)chi);
                    }
                }
            };

        void (^upd_R)(uint32_t, uint32_t, uint32_t, uint32_t, const float *,
                      const float *, const float *, float *) =
            ^(uint32_t dl, uint32_t dr, uint32_t wl_m, uint32_t wr_m,
              const float *Rn, const float *Wi, const float *Bi, float *Rp) {
                memset(T1, 0, (size_t)wl_m * D * c2 * sizeof(float));
                for (uint32_t wr = 0u; wr < wr_m; wr++) {
                    for (uint32_t s = 0u; s < D; s++) {
                        int nz = 0;
                        for (uint32_t wl = 0u; wl < wl_m && !nz; wl++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                if (Wi[(((size_t)wl * dw + wr) * D + sp) * D + s] != 0.0f) {
                                    nz = 1;
                                    break;
                                }
                            }
                        }
                        if (!nz) continue;
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)dl, (int)dr, (int)dr, 1.0f,
                                    Bi + (size_t)s * c2, (int)chi,
                                    Rn + (size_t)wr * c2, (int)chi, 0.0f, M,
                                    (int)chi);
                        for (uint32_t wl = 0u; wl < wl_m; wl++) {
                            for (uint32_t sp = 0u; sp < D; sp++) {
                                const float wv =
                                    Wi[(((size_t)wl * dw + wr) * D + sp) * D + s];
                                if (wv == 0.0f) continue;
                                float *dst = T1 + ((size_t)wl * D + sp) * c2;
                                for (uint32_t r = 0u; r < dl; r++) {
                                    cblas_saxpy((int)dr, wv,
                                                M + (size_t)r * chi, 1,
                                                dst + (size_t)r * chi, 1);
                                }
                            }
                        }
                    }
                }
                memset(Rp, 0, env_sz * sizeof(float));
                for (uint32_t wl = 0u; wl < wl_m; wl++) {
                    for (uint32_t sp = 0u; sp < D; sp++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)dl, (int)dl, (int)dr, 1.0f,
                                    Bi + (size_t)sp * c2, (int)chi,
                                    T1 + ((size_t)wl * D + sp) * c2, (int)chi,
                                    1.0f, Rp + (size_t)wl * c2, (int)chi);
                    }
                }
            };

        for (size_t b = b0; b < b1; b++) {
            float *po = pout + b * chain;
            memcpy(po, pin + b * chain, chain * sizeof(float));
            for (uint32_t i = 0u; i <= L; i++) {
                r_dim[i] = (i == 0u || i == L) ? 1u : chi;
            }
            // Right-canonicalize + normalize site 0
            for (int ii = (int)L - 1; ii >= 1; ii--) {
                const uint32_t i = (uint32_t)ii;
                const uint32_t dl = r_dim[i], dr = r_dim[i + 1u],
                               dlp = r_dim[i - 1u];
                const uint32_t rows = D * dr, cols = dl;
                float *Ai = po + (size_t)i * site;
                float *Ap = po + (size_t)(i - 1u) * site;
                if (rows >= cols) {
                    for (uint32_t a = 0u; a < cols; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                M[(size_t)a * rows + (size_t)s * dr + bt] =
                                    Ai[(size_t)s * c2 + (size_t)a * chi + bt];
                            }
                        }
                    }
                    if (lapack_qr_cm_f32((__LAPACK_int)rows, (__LAPACK_int)cols,
                                         M, R_tmp, w) != 0) {
                        __sync_fetch_and_or(&any_err, 1);
                        break;
                    }
                    memset(Ai, 0, site * sizeof(float));
                    for (uint32_t a = 0u; a < cols; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                Ai[(size_t)s * c2 + (size_t)a * chi + bt] =
                                    M[(size_t)a * rows + (size_t)s * dr + bt];
                            }
                        }
                    }
                    for (uint32_t s = 0u; s < D; s++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    (int)dlp, (int)cols, (int)cols, 1.0f,
                                    Ap + (size_t)s * c2, (int)chi, R_tmp,
                                    (int)cols, 0.0f, U, (int)chi);
                        memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                        for (uint32_t r = 0u; r < dlp; r++) {
                            memcpy(Ap + (size_t)s * c2 + (size_t)r * chi,
                                   U + (size_t)r * chi, cols * sizeof(float));
                        }
                    }
                } else {
                    for (uint32_t a = 0u; a < dl; a++) {
                        for (uint32_t s = 0u; s < D; s++) {
                            for (uint32_t bt = 0u; bt < dr; bt++) {
                                M[(size_t)a * rows + (size_t)s * dr + bt] =
                                    Ai[(size_t)s * c2 + (size_t)a * chi + bt];
                            }
                        }
                    }
                    memset(Ai, 0, site * sizeof(float));
                    for (uint32_t r = 0u; r < rows; r++) {
                        const uint32_t s = r / dr, bt = r - s * dr;
                        Ai[(size_t)s * c2 + (size_t)r * chi + bt] = 1.0f;
                    }
                    for (uint32_t s = 0u; s < D; s++) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)dlp, (int)rows, (int)dl, 1.0f,
                                    Ap + (size_t)s * c2, (int)chi, M, (int)rows,
                                    0.0f, U, (int)chi);
                        memset(Ap + (size_t)s * c2, 0, c2 * sizeof(float));
                        for (uint32_t r = 0u; r < dlp; r++) {
                            memcpy(Ap + (size_t)s * c2 + (size_t)r * chi,
                                   U + (size_t)r * chi, rows * sizeof(float));
                        }
                    }
                    r_dim[i] = rows;
                }
            }
            {
                const uint32_t dr0 = r_dim[1];
                double n2 = 0.0;
                for (uint32_t s = 0u; s < D; s++) {
                    for (uint32_t bt = 0u; bt < dr0; bt++) {
                        const float v = po[(size_t)s * c2 + bt];
                        n2 += (double)v * (double)v;
                    }
                }
                const float inv = (n2 > 0.0) ? (1.0f / (float)sqrt(n2)) : 1.0f;
                for (uint32_t s = 0u; s < D; s++) {
                    for (uint32_t bt = 0u; bt < dr0; bt++) {
                        po[(size_t)s * c2 + bt] *= inv;
                    }
                }
            }
            memset(Lenv, 0, env_sz * sizeof(float));
            memset(Renv + (size_t)L * env_sz, 0, env_sz * sizeof(float));
            Lenv[0] = 1.0f;
            Renv[(size_t)L * env_sz] = 1.0f;
            for (int ii = (int)L - 1; ii >= 2; ii--) {
                const uint32_t i = (uint32_t)ii;
                upd_R(r_dim[i], r_dim[i + 1u], dw, (i + 1u == L) ? 1u : dw,
                      Renv + (size_t)(i + 1u) * env_sz, mpo + (size_t)i * mpo_site,
                      po + (size_t)i * site, Renv + (size_t)i * env_sz);
            }

            float last_e = 0.0f;
            for (uint32_t sw = 0u; sw < st->n_sweeps; sw++) {
                for (uint32_t dir = 0u; dir < 2u; dir++) {
                    for (uint32_t step = 0u; step + 1u < L; step++) {
                        const uint32_t i = (dir == 0u) ? step : (L - 2u - step);
                        const uint32_t dl = r_dim[i], dm = r_dim[i + 1u],
                                       dr = r_dim[i + 2u];
                        float *Ai = po + (size_t)i * site;
                        float *Aj = po + (size_t)(i + 1u) * site;
                        memset(theta, 0, th_sz * sizeof(float));
                        for (uint32_t s1 = 0u; s1 < D; s1++) {
                            for (uint32_t s2 = 0u; s2 < D; s2++) {
                                cblas_sgemm(CblasRowMajor, CblasNoTrans,
                                            CblasNoTrans, (int)dl, (int)dr,
                                            (int)dm, 1.0f, Ai + (size_t)s1 * c2,
                                            (int)chi, Aj + (size_t)s2 * c2,
                                            (int)chi, 0.0f,
                                            theta + (size_t)(s1 * D + s2) * c2,
                                            (int)chi);
                            }
                        }
                        const float n0 = cblas_snrm2((int)th_sz, theta, 1);
                        const uint32_t k_lim = lk < p2 * dl * dr ? lk : p2 * dl * dr;
                        memcpy(Q_buf, theta, th_sz * sizeof(float));
                        if (n0 > 0.0f) cblas_sscal((int)th_sz, 1.0f / n0, Q_buf, 1);

                        float alpha[32], beta[32], zmat[32 * 32];
                        uint32_t m_used = 0u;
                        const float *Li = Lenv + (size_t)i * env_sz;
                        const float *Rj = Renv + (size_t)(i + 2u) * env_sz;
                        const float *W1i = mpo + (size_t)i * mpo_site;
                        const float *W2i = mpo + (size_t)(i + 1u) * mpo_site;
                        for (uint32_t k = 0u; k < k_lim; k++) {
                            const float *qk = Q_buf + (size_t)k * th_sz;
                            for (uint32_t wl = 0u; wl < dw; wl++) {
                                for (uint32_t s12 = 0u; s12 < p2; s12++) {
                                    cblas_sgemm(CblasRowMajor, CblasNoTrans,
                                                CblasNoTrans, (int)dl, (int)dr,
                                                (int)dl, 1.0f,
                                                Li + (size_t)wl * c2, (int)chi,
                                                qk + (size_t)s12 * c2, (int)chi,
                                                0.0f,
                                                T1 + ((size_t)wl * p2 + s12) * c2,
                                                (int)chi);
                                }
                            }
                            memset(T2, 0, (size_t)dw * th_sz * sizeof(float));
                            for (uint32_t wl = 0u; wl < dw; wl++) {
                                for (uint32_t wm = 0u; wm < dw; wm++) {
                                    for (uint32_t s1p = 0u; s1p < D; s1p++) {
                                        for (uint32_t s1 = 0u; s1 < D; s1++) {
                                            const float wv =
                                                W1i[(((size_t)wl * dw + wm) * D + s1p) * D + s1];
                                            if (wv == 0.0f) continue;
                                            for (uint32_t s2 = 0u; s2 < D; s2++) {
                                                const float *src = T1 + ((size_t)wl * p2 + s1 * D + s2) * c2;
                                                float *dst = T2 + ((size_t)wm * p2 + s1p * D + s2) * c2;
                                                for (uint32_t r = 0u; r < dl; r++) {
                                                    cblas_saxpy((int)dr, wv, src + (size_t)r * chi, 1, dst + (size_t)r * chi, 1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            memset(T1, 0, (size_t)dw * th_sz * sizeof(float));
                            for (uint32_t wm = 0u; wm < dw; wm++) {
                                for (uint32_t wr = 0u; wr < dw; wr++) {
                                    for (uint32_t s2p = 0u; s2p < D; s2p++) {
                                        for (uint32_t s2 = 0u; s2 < D; s2++) {
                                            const float wv =
                                                W2i[(((size_t)wm * dw + wr) * D + s2p) * D + s2];
                                            if (wv == 0.0f) continue;
                                            for (uint32_t s1p = 0u; s1p < D; s1p++) {
                                                const float *src = T2 + ((size_t)wm * p2 + s1p * D + s2) * c2;
                                                float *dst = T1 + ((size_t)wr * p2 + s1p * D + s2p) * c2;
                                                for (uint32_t r = 0u; r < dl; r++) {
                                                    cblas_saxpy((int)dr, wv, src + (size_t)r * chi, 1, dst + (size_t)r * chi, 1);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            memset(w_buf, 0, th_sz * sizeof(float));
                            for (uint32_t wr = 0u; wr < dw; wr++) {
                                for (uint32_t s12 = 0u; s12 < p2; s12++) {
                                    cblas_sgemm(CblasRowMajor, CblasNoTrans,
                                                CblasTrans, (int)dl, (int)dr,
                                                (int)dr, 1.0f,
                                                T1 + ((size_t)wr * p2 + s12) * c2,
                                                (int)chi, Rj + (size_t)wr * c2,
                                                (int)chi, 1.0f,
                                                w_buf + (size_t)s12 * c2,
                                                (int)chi);
                                }
                            }
                            const float ak = cblas_sdot((int)th_sz, qk, 1, w_buf, 1);
                            alpha[k] = ak;
                            m_used = k + 1u;
                            for (int pass = 0; pass < 2; pass++) {
                                for (uint32_t j = 0u; j <= k; j++) {
                                    const float *qj = Q_buf + (size_t)j * th_sz;
                                    const float h = cblas_sdot((int)th_sz, qj, 1, w_buf, 1);
                                    cblas_saxpy((int)th_sz, -h, qj, 1, w_buf, 1);
                                }
                            }
                            const float bk = cblas_snrm2((int)th_sz, w_buf, 1);
                            beta[k] = bk;
                            if (bk <= 1e-6f * (fabsf(ak) + 1.0f) || k + 1u == k_lim) {
                                break;
                            }
                            float *qn = Q_buf + (size_t)(k + 1u) * th_sz;
                            memcpy(qn, w_buf, th_sz * sizeof(float));
                            cblas_sscal((int)th_sz, 1.0f / bk, qn, 1);
                        }
                        // Checked $NEWLAPACK sstevd_ on m_used x m_used tridiagonal
                        float ev_d[32], ev_e[32];
                        memcpy(ev_d, alpha, m_used * sizeof(float));
                        if (m_used > 1u) memcpy(ev_e, beta, (m_used - 1u) * sizeof(float));
                        __LAPACK_int mn = (__LAPACK_int)m_used;
                        __LAPACK_int info = 0;
                        char jobz = 'V';
                        sstevd_(&jobz, &mn, ev_d, ev_e, zmat, &mn, w->lwork,
                                &w->lwork_n, w->iwork, &w->iwork_n, &info);
                        if (info != 0) {
                            __sync_fetch_and_or(&any_err, 1);
                            break;
                        }
                        if (ev_d[0] > alpha[0]) {
                            last_e = alpha[0];
                            memcpy(theta, Q_buf, th_sz * sizeof(float));
                        } else {
                            last_e = ev_d[0];
                            memset(theta, 0, th_sz * sizeof(float));
                            for (uint32_t j = 0u; j < m_used; j++) {
                                cblas_saxpy((int)th_sz, zmat[j],
                                            Q_buf + (size_t)j * th_sz, 1, theta,
                                            1);
                            }
                            const float tn = cblas_snrm2((int)th_sz, theta, 1);
                            if (tn > 0.0f) cblas_sscal((int)th_sz, 1.0f / tn, theta, 1);
                        }
                        const uint32_t m = D * dl, n = D * dr;
                        const uint32_t k_svd = m < n ? m : n;
                        for (uint32_t s1 = 0u; s1 < D; s1++) {
                            for (uint32_t a = 0u; a < dl; a++) {
                                const uint32_t r = s1 * dl + a;
                                for (uint32_t s2 = 0u; s2 < D; s2++) {
                                    memcpy(M + (size_t)r * n + (size_t)s2 * dr,
                                           theta + (size_t)(s1 * D + s2) * c2 +
                                               (size_t)a * chi,
                                           dr * sizeof(float));
                                }
                            }
                        }
                        if (lapack_svd_rm_f32((__LAPACK_int)m, (__LAPACK_int)n,
                                              M, U, w->svals, Vt, use_dd, w) != 0) {
                            __sync_fetch_and_or(&any_err, 1);
                            break;
                        }
                        const uint32_t rk =
                            trunc_rank_f32(w->svals, k_svd, chi, 1e-10f, NULL);
                        ent[b * (L - 1u) + i] = vn_entropy_f32(w->svals, k_svd);
                        double ss = 0.0;
                        for (uint32_t k = 0u; k < rk; k++) {
                            ss += (double)w->svals[k] * (double)w->svals[k];
                        }
                        const float inv_s = ss > 0.0 ? (1.0f / (float)sqrt(ss)) : 1.0f;
                        memset(Ai, 0, site * sizeof(float));
                        memset(Aj, 0, site * sizeof(float));
                        if (dir == 0u) {
                            for (uint32_t s1 = 0u; s1 < D; s1++) {
                                for (uint32_t a = 0u; a < dl; a++) {
                                    memcpy(Ai + (size_t)s1 * c2 + (size_t)a * chi,
                                           U + (size_t)(s1 * dl + a) * k_svd,
                                           rk * sizeof(float));
                                }
                            }
                            for (uint32_t k = 0u; k < rk; k++) {
                                const float sc = w->svals[k] * inv_s;
                                for (uint32_t s2 = 0u; s2 < D; s2++) {
                                    float *da = Aj + (size_t)s2 * c2 + (size_t)k * chi;
                                    const float *sv = Vt + (size_t)k * n + (size_t)s2 * dr;
                                    for (uint32_t bt = 0u; bt < dr; bt++) da[bt] = sc * sv[bt];
                                }
                            }
                            r_dim[i + 1u] = rk;
                            if (i + 2u < L) {
                                upd_L(dl, rk, (i == 0u) ? 1u : dw, dw,
                                      Lenv + (size_t)i * env_sz,
                                      mpo + (size_t)i * mpo_site, Ai,
                                      Lenv + (size_t)(i + 1u) * env_sz);
                            }
                        } else {
                            for (uint32_t s1 = 0u; s1 < D; s1++) {
                                for (uint32_t a = 0u; a < dl; a++) {
                                    float *da = Ai + (size_t)s1 * c2 + (size_t)a * chi;
                                    const float *su = U + (size_t)(s1 * dl + a) * k_svd;
                                    for (uint32_t k = 0u; k < rk; k++) {
                                        da[k] = su[k] * (w->svals[k] * inv_s);
                                    }
                                }
                            }
                            for (uint32_t k = 0u; k < rk; k++) {
                                for (uint32_t s2 = 0u; s2 < D; s2++) {
                                    memcpy(Aj + (size_t)s2 * c2 + (size_t)k * chi,
                                           Vt + (size_t)k * n + (size_t)s2 * dr,
                                           dr * sizeof(float));
                                }
                            }
                            r_dim[i + 1u] = rk;
                            if (i > 0u) {
                                upd_R(rk, dr, dw, (i + 2u == L) ? 1u : dw,
                                      Renv + (size_t)(i + 2u) * env_sz,
                                      mpo + (size_t)(i + 1u) * mpo_site, Aj,
                                      Renv + (size_t)(i + 1u) * env_sz);
                            }
                        }
                    }
                }
                swe[b * st->n_sweeps + sw] = last_e;
            }
            eout[b] = last_e;
        }
    });
    return any_err ? BM_ERR_NONFINITE : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Formulations (Case 1 Expect & Case 5 H_eff Matvec)
// ---------------------------------------------------------------------------

static void build_mpsg_heff(tvs_state *st)
{
    const NSInteger B = st->batch, D = st->d, chi = st->chi, dw = st->dw;
    const NSInteger p2 = D * D;
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *Le =
        [g placeholderWithShape:@[@(B), @(dw), @(chi), @(chi)]
                       dataType:MPSDataTypeFloat32
                           name:@"L"];
    MPSGraphTensor *Re =
        [g placeholderWithShape:@[@(B), @(dw), @(chi), @(chi)]
                       dataType:MPSDataTypeFloat32
                           name:@"R"];
    MPSGraphTensor *W1 =
        [g placeholderWithShape:@[@(dw), @(dw), @(D), @(D)]
                       dataType:MPSDataTypeFloat32
                           name:@"W1"];
    MPSGraphTensor *W2 =
        [g placeholderWithShape:@[@(dw), @(dw), @(D), @(D)]
                       dataType:MPSDataTypeFloat32
                           name:@"W2"];
    MPSGraphTensor *Th =
        [g placeholderWithShape:@[@(B), @(p2), @(chi), @(chi)]
                       dataType:MPSDataTypeFloat32
                           name:@"Th"];

    // 1. T1[B, dw, p2, chi, chi] = L[B, dw, 1, chi, chi] * Th[B, 1, p2, chi, chi]
    MPSGraphTensor *Le5 =
        [g reshapeTensor:Le withShape:@[@(B), @(dw), @1, @(chi), @(chi)] name:nil];
    MPSGraphTensor *Th5 =
        [g reshapeTensor:Th withShape:@[@(B), @1, @(p2), @(chi), @(chi)] name:nil];
    MPSGraphTensor *T1 = [g matrixMultiplicationWithPrimaryTensor:Le5
                                                  secondaryTensor:Th5
                                                             name:nil];

    // 2. Contract W12[dw_r * p2, dw_l * p2]:
    // W1[wl, wm, s1p, s1] -> [wl, s1p, s1, wm] -> [wl*D*D, wm]
    MPSGraphTensor *W1p =
        [g transposeTensor:W1 permutation:@[@0, @2, @3, @1] name:nil];
    MPSGraphTensor *W1m =
        [g reshapeTensor:W1p withShape:@[@(dw * p2), @(dw)] name:nil];
    // W2[wm, wr, s2p, s2] -> [wm, wr*D*D]
    MPSGraphTensor *W2m =
        [g reshapeTensor:W2 withShape:@[@(dw), @(dw * p2)] name:nil];
    // W12_raw[wl, s1p, s1, wr, s2p, s2] -> transpose to [wr, s1p, s2p, wl, s1, s2]
    MPSGraphTensor *W12r =
        [g matrixMultiplicationWithPrimaryTensor:W1m secondaryTensor:W2m name:nil];
    MPSGraphTensor *W12_6 =
        [g reshapeTensor:W12r
               withShape:@[@(dw), @(D), @(D), @(dw), @(D), @(D)]
                    name:nil];
    MPSGraphTensor *W12t =
        [g transposeTensor:W12_6 permutation:@[@3, @1, @4, @0, @2, @5] name:nil];
    MPSGraphTensor *W12m =
        [g reshapeTensor:W12t withShape:@[@1, @(dw * p2), @(dw * p2)] name:nil];

    MPSGraphTensor *T1m =
        [g reshapeTensor:T1 withShape:@[@(B), @(dw * p2), @(chi * chi)] name:nil];
    MPSGraphTensor *T3m =
        [g matrixMultiplicationWithPrimaryTensor:W12m secondaryTensor:T1m name:nil];
    MPSGraphTensor *T3 =
        [g reshapeTensor:T3m
               withShape:@[@(B), @(dw), @(p2), @(chi), @(chi)]
                    name:nil];

    // 3. Y[B, p2, chi, chi] = sum_{wr} T3[B, wr, p2, chi, chi] * R^T[B, wr, 1, chi, chi]
    MPSGraphTensor *Rt = [g transposeTensor:Re dimension:2 withDimension:3 name:nil];
    MPSGraphTensor *Rt5 =
        [g reshapeTensor:Rt withShape:@[@(B), @(dw), @1, @(chi), @(chi)] name:nil];
    MPSGraphTensor *Yw = [g matrixMultiplicationWithPrimaryTensor:T3
                                                  secondaryTensor:Rt5
                                                             name:nil];
    MPSGraphTensor *Ys = [g reductionSumWithTensor:Yw axis:1 name:nil];
    MPSGraphTensor *Y =
        [g reshapeTensor:Ys withShape:@[@(B), @(p2), @(chi), @(chi)] name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[Le, Re, W1, W2, Th];
    NSArray<MPSGraphShapedType *> *types = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(dw), @(chi), @(chi)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(dw), @(chi), @(chi)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(p2), @(chi), @(chi)] dataType:MPSDataTypeFloat32],
    ];
    bundle_compile(&st->bnd, g, feeds, types, @[Y]);
    MPSGraphTensorData *dL = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_L_env shape:@[@(B), @(dw), @(chi), @(chi)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dR = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_R_env shape:@[@(B), @(dw), @(chi), @(chi)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dW1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_W1_buf shape:@[@(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dW2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_W2_buf shape:@[@(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dTh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_th_in shape:@[@(B), @(p2), @(chi), @(chi)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dY = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_th_out shape:@[@(B), @(p2), @(chi), @(chi)] dataType:MPSDataTypeFloat32];
    bundle_args(&st->bnd, @[dL, dR, dW1, dW2, dTh], @[dY], &st->bargs);
    st->has_mpsg = 1;
}

static void build_mpsg_expect(tvs_state *st)
{
    const NSInteger B = st->batch, L = st->L, D = st->d, chi = st->chi,
                    dw = st->dw;
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *Psi =
        [g placeholderWithShape:@[@(B), @(L), @(D), @(chi), @(chi)]
                       dataType:MPSDataTypeFloat32
                           name:@"Psi"];
    MPSGraphTensor *Mpo =
        [g placeholderWithShape:@[@(L), @(dw), @(dw), @(D), @(D)]
                       dataType:MPSDataTypeFloat32
                           name:@"Mpo"];
    // Build initial E_ov[B, chi, chi] and E_ex[B, dw, chi, chi] with [b, 0, 0] = 1
    MPSGraphTensor *c1 = [g constantWithScalar:1.0 shape:@[@1, @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *e_ov0 = [g padTensor:c1
                         withPaddingMode:MPSGraphPaddingModeZero
                             leftPadding:@[@0, @0, @0]
                            rightPadding:@[@0, @(chi - 1), @(chi - 1)]
                           constantValue:0.0
                                    name:nil];
    e_ov0 = [g broadcastTensor:e_ov0 toShape:@[@(B), @(chi), @(chi)] name:nil];
    MPSGraphTensor *c1_4 = [g constantWithScalar:1.0 shape:@[@1, @1, @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *e_ex0 = [g padTensor:c1_4
                         withPaddingMode:MPSGraphPaddingModeZero
                             leftPadding:@[@0, @0, @0, @0]
                            rightPadding:@[@0, @(dw - 1), @(chi - 1), @(chi - 1)]
                           constantValue:0.0
                                    name:nil];
    e_ex0 = [g broadcastTensor:e_ex0 toShape:@[@(B), @(dw), @(chi), @(chi)] name:nil];

    MPSGraphTensor *lo = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *hi = [g constantWithScalar:L dataType:MPSDataTypeInt32];
    MPSGraphTensor *stp = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *loopOut =
        [g forLoopWithLowerBound:lo
                      upperBound:hi
                            step:stp
            initialBodyArguments:@[e_ov0, e_ex0]
                            body:^NSArray<MPSGraphTensor *> *(
                                MPSGraphTensor *idx,
                                NSArray<MPSGraphTensor *> *iterArgs) {
                                MPSGraphTensor *eov = iterArgs[0];
                                MPSGraphTensor *eex = iterArgs[1];
                                MPSGraphTensor *idx1 = [g reshapeTensor:idx withShape:@[@1] name:nil];
                                MPSGraphTensor *Ai_g = [g gatherWithUpdatesTensor:Psi indicesTensor:idx1 axis:1 batchDimensions:0 name:nil];
                                MPSGraphTensor *Ai = [g reshapeTensor:Ai_g withShape:@[@(B), @(D), @(chi), @(chi)] name:nil];
                                MPSGraphTensor *AiT = [g transposeTensor:Ai dimension:2 withDimension:3 name:nil];
                                // Overlap step
                                MPSGraphTensor *eov4 = [g reshapeTensor:eov withShape:@[@(B), @1, @(chi), @(chi)] name:nil];
                                MPSGraphTensor *Tov = [g matrixMultiplicationWithPrimaryTensor:eov4 secondaryTensor:Ai name:nil];
                                MPSGraphTensor *Eov_s = [g matrixMultiplicationWithPrimaryTensor:AiT secondaryTensor:Tov name:nil];
                                MPSGraphTensor *eov_n = [g reshapeTensor:[g reductionSumWithTensor:Eov_s axis:1 name:nil]
                                                               withShape:@[@(B), @(chi), @(chi)]
                                                                    name:nil];
                                // MPO step
                                MPSGraphTensor *Wi_g = [g gatherWithUpdatesTensor:Mpo indicesTensor:idx1 axis:0 batchDimensions:0 name:nil];
                                MPSGraphTensor *Wi = [g reshapeTensor:Wi_g withShape:@[@(dw), @(dw), @(D), @(D)] name:nil];
                                MPSGraphTensor *eex5 = [g reshapeTensor:eex withShape:@[@(B), @(dw), @1, @(chi), @(chi)] name:nil];
                                MPSGraphTensor *Ai5 = [g reshapeTensor:Ai withShape:@[@(B), @1, @(D), @(chi), @(chi)] name:nil];
                                MPSGraphTensor *Tex = [g matrixMultiplicationWithPrimaryTensor:eex5 secondaryTensor:Ai5 name:nil];
                                MPSGraphTensor *Texm = [g reshapeTensor:Tex withShape:@[@(B), @(dw * D), @(chi * chi)] name:nil];
                                // Wi[wl, wr, sp, s] -> [wr, sp, wl, s] -> [1, dw*D, dw*D]
                                MPSGraphTensor *Wit = [g transposeTensor:Wi permutation:@[@1, @2, @0, @3] name:nil];
                                MPSGraphTensor *Wim = [g reshapeTensor:Wit withShape:@[@1, @(dw * D), @(dw * D)] name:nil];
                                MPSGraphTensor *Um = [g matrixMultiplicationWithPrimaryTensor:Wim secondaryTensor:Texm name:nil];
                                MPSGraphTensor *U5 = [g reshapeTensor:Um withShape:@[@(B), @(dw), @(D), @(chi), @(chi)] name:nil];
                                MPSGraphTensor *AiT5 = [g reshapeTensor:AiT withShape:@[@(B), @1, @(D), @(chi), @(chi)] name:nil];
                                MPSGraphTensor *Eex_s = [g matrixMultiplicationWithPrimaryTensor:AiT5 secondaryTensor:U5 name:nil];
                                MPSGraphTensor *eex_n = [g reshapeTensor:[g reductionSumWithTensor:Eex_s axis:2 name:nil]
                                                               withShape:@[@(B), @(dw), @(chi), @(chi)]
                                                                    name:nil];
                                return @[eov_n, eex_n];
                            }
                            name:@"expect_loop"];

    MPSGraphTensor *ov_s = [g sliceTensor:loopOut[0] starts:@[@0, @0, @0] ends:@[@(B), @1, @1] strides:@[@1, @1, @1] name:nil];
    MPSGraphTensor *ov_out = [g reshapeTensor:ov_s withShape:@[@(B)] name:nil];
    MPSGraphTensor *ex_s = [g sliceTensor:loopOut[1] starts:@[@0, @0, @0, @0] ends:@[@(B), @1, @1, @1] strides:@[@1, @1, @1, @1] name:nil];
    MPSGraphTensor *ex_out = [g reshapeTensor:ex_s withShape:@[@(B)] name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[Psi, Mpo];
    NSArray<MPSGraphShapedType *> *types = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(L), @(D), @(chi), @(chi)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(L), @(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32],
    ];
    bundle_compile(&st->bnd, g, feeds, types, @[ov_out, ex_out]);
    MPSGraphTensorData *dPsi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_psi_in shape:@[@(B), @(L), @(D), @(chi), @(chi)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dMpo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mpo_buf shape:@[@(L), @(dw), @(dw), @(D), @(D)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dOv = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_ov_out shape:@[@(B)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dEx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_ex_out shape:@[@(B)] dataType:MPSDataTypeFloat32];
    bundle_args(&st->bnd, @[dPsi, dMpo], @[dOv, dEx], &st->bargs);
    st->has_mpsg = 1;
}

// ---------------------------------------------------------------------------
// Dispatch Runners, Checks, Release & vs_tns_prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(tvs_state *st)
{
    switch (st->kind) {
    case TK_EXPECT: {
        bm_tns_expect_desc ed = {
            .batch = st->batch, .L = st->L, .d = st->d, .chi = st->chi, .dw = st->dw};
        return bm_gpu_tns_expect_f32(
            st->eng, &ed, (__bridge void *)st->psi_in, NULL,
            (__bridge void *)st->mpo_buf, NULL, NULL,
            (__bridge void *)st->ov_out, (__bridge void *)st->ex_out, NULL,
            NULL, NULL, NULL, NULL);
    }
    case TK_CANON: {
        bm_tns_canon_desc cd = {.batch = st->batch,
                                .L = st->L,
                                .d = st->d,
                                .chi_in = st->chi,
                                .chi_out = st->chi,
                                .flags = BM_TNS_FLAG_NORMALIZE};
        return bm_gpu_tns_canonicalize_f32(
            st->eng, &cd, (__bridge void *)st->psi_in,
            (__bridge void *)st->psi_out, (__bridge void *)st->ent_out,
            (__bridge void *)st->disc_out, (__bridge void *)st->norm_out, NULL,
            NULL);
    }
    case TK_MPO_APPLY: {
        bm_tns_mpo_apply_desc md = {.batch = st->batch,
                                    .L = st->L,
                                    .d = st->d,
                                    .chi_in = st->chi,
                                    .chi_out = st->chi,
                                    .dw = st->dw};
        return bm_gpu_tns_mpo_apply_f32(
            st->eng, &md, (__bridge void *)st->psi_in,
            (__bridge void *)st->mpo_buf, (__bridge void *)st->psi_out,
            (__bridge void *)st->disc_out, NULL, NULL);
    }
    case TK_TEBD: {
        bm_tns_tebd_desc td = {.batch = st->batch,
                               .L = st->L,
                               .d = st->d,
                               .chi = st->chi,
                               .n_steps = st->steps,
                               .flags = BM_TNS_FLAG_COMPLEX};
        return bm_gpu_tns_tebd_f32(
            st->eng, &td, (__bridge void *)st->psi_in,
            (__bridge void *)st->gf_buf, (__bridge void *)st->gh_buf,
            (__bridge void *)st->psi_out, (__bridge void *)st->disc_out,
            (__bridge void *)st->ent_out, NULL, NULL);
    }
    case TK_HEFF: {
        bm_tns_heff_desc hd = {
            .batch = st->batch, .d = st->d, .chi = st->chi, .dw = st->dw};
        return bm_gpu_tns_heff_matvec_f32(
            st->eng, &hd, (__bridge void *)st->L_env,
            (__bridge void *)st->R_env, (__bridge void *)st->W1_buf,
            (__bridge void *)st->W2_buf, (__bridge void *)st->th_in,
            (__bridge void *)st->th_out, NULL, NULL);
    }
    case TK_DMRG: {
        bm_tns_dmrg_desc dd = {.batch = st->batch,
                               .L = st->L,
                               .d = st->d,
                               .chi = st->chi,
                               .dw = st->dw,
                               .n_sweeps = st->n_sweeps,
                               .lanczos_iters = st->lanc_k,
                               .cutoff = 1e-10f};
        return bm_gpu_tns_dmrg_sweep_f32(
            st->eng, &dd, (__bridge void *)st->psi_in,
            (__bridge void *)st->mpo_buf, (__bridge void *)st->psi_out,
            (__bridge void *)st->e_out, (__bridge void *)st->sw_e_out,
            (__bridge void *)st->ent_out, NULL, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_base_once(tvs_state *st, tvs_cand cand)
{
    if (is_mpsg(cand)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_tvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status s = bundle_encode(mcb, &st->bnd, &st->bargs, cand);
            if (s != BM_OK) return s;
            return wait_mps_cb(mcb);
        }
    }
    const int use_dd = (cand == TC_ACC_FAST) ? 1 : 0;
    switch (st->kind) {
    case TK_EXPECT:
        return base_acc_expect(st);
    case TK_CANON:
        return base_acc_canon(st, use_dd);
    case TK_MPO_APPLY:
        return base_acc_mpo_apply(st, use_dd);
    case TK_TEBD:
        return base_acc_tebd(st, use_dd);
    case TK_HEFF:
        return base_acc_heff(st);
    case TK_DMRG:
        return base_acc_dmrg(st, use_dd);
    }
    return BM_ERR_ARG;
}

static bm_status tvs_sample(void *state_ptr, int side, uint32_t calls,
                            uint64_t *ns)
{
    tvs_state *st = (tvs_state *)state_ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_once(st, st->best_base);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void tvs_release(void *state_ptr)
{
    tvs_state *st = (tvs_state *)state_ptr;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_tns_free(st->eng);
        for (uint32_t i = 0u; i < TVS_THREADS; i++) ws_free(&st->ws[i]);
        bundle_clear(&st->bnd);
        args_clear(&st->bargs);
        st->psi_in = nil; st->mpo_buf = nil; st->gf_buf = nil; st->gh_buf = nil;
        st->L_env = nil; st->R_env = nil; st->W1_buf = nil; st->W2_buf = nil; st->th_in = nil;
        st->psi_out = nil; st->ov_out = nil; st->ex_out = nil; st->ent_out = nil;
        st->disc_out = nil; st->norm_out = nil; st->th_out = nil; st->e_out = nil; st->sw_e_out = nil;
        st->b_psi_in = nil; st->b_mpo_buf = nil; st->b_gf_buf = nil; st->b_gh_buf = nil;
        st->b_L_env = nil; st->b_R_env = nil; st->b_W1_buf = nil; st->b_W2_buf = nil; st->b_th_in = nil;
        st->b_psi_out = nil; st->b_ov_out = nil; st->b_ex_out = nil; st->b_ent_out = nil;
        st->b_disc_out = nil; st->b_norm_out = nil; st->b_th_out = nil; st->b_e_out = nil; st->b_sw_e_out = nil;
        free(st);
    }
}

static int check_all_finite(const float *p, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static double calc_rel_l2(const float *a, const float *b, size_t n, int *fin_ok)
{
    double diff = 0.0, ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            *fin_ok = 0;
            return INFINITY;
        }
        const double d = (double)a[i] - (double)b[i];
        diff += d * d;
        ref += (double)b[i] * (double)b[i];
    }
    *fin_ok = 1;
    return (ref > 0.0) ? sqrt(diff / ref) : sqrt(diff);
}

static double calc_max_abs(const float *a, const float *b, size_t n, int *fin_ok)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            *fin_ok = 0;
            return INFINITY;
        }
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    *fin_ok = 1;
    return mx;
}

// Verify one side against a fresh CPU reference (gauge-invariant for MPS outputs).
static int check_side(const tvs_state *st, int side, const float *ref_a,
                      const float *ref_b, const float *ref_c, char *out,
                      size_t out_sz)
{
    const uint32_t B = st->batch, L = st->L, D = st->d, chi = st->chi;
    int fin = 1;
    switch (st->kind) {
    case TK_EXPECT: {
        const float *ov = (const float *)(side == VS_OURS ? st->ov_out.contents : st->b_ov_out.contents);
        const float *ex = (const float *)(side == VS_OURS ? st->ex_out.contents : st->b_ex_out.contents);
        const double e_ov = calc_rel_l2(ov, ref_a, B, &fin);
        int fin2 = 1;
        const double e_ex = calc_rel_l2(ex, ref_b, B, &fin2);
        const int ok = fin && fin2 && e_ov < 2e-3 && e_ex < 2e-3;
        snprintf(out, out_sz, "ov_rel=%.2e ex_rel=%.2e (%s)", e_ov, e_ex, ok ? "ok" : "FAIL");
        return ok;
    }
    case TK_CANON: {
        const float *po = (const float *)(side == VS_OURS ? st->psi_out.contents : st->b_psi_out.contents);
        const float *ent = (const float *)(side == VS_OURS ? st->ent_out.contents : st->b_ent_out.contents);
        const float *nrm = (const float *)(side == VS_OURS ? st->norm_out.contents : st->b_norm_out.contents);
        const size_t mps_n = (size_t)B * L * D * chi * chi;
        if (!check_all_finite(po, mps_n)) {
            snprintf(out, out_sz, "non-finite psi_out (FAIL)");
            return 0;
        }
        // Check gauge-invariant norm, entropy, and state overlap <po|ref_psi> == 1 on first 4 chains
        const uint32_t chk_b = B < 4u ? B : 4u;
        float ov_ab[4] = {0};
        bm_tns_expect_desc ed = {.batch = chk_b, .L = L, .d = D, .chi = chi, .dw = 0};
        if (bm_cpu_tns_expect_f32(&ed, po, ref_a, NULL, NULL, NULL, ov_ab, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK) {
            snprintf(out, out_sz, "expect overlap check failed (FAIL)");
            return 0;
        }
        double max_infid = 0.0;
        for (uint32_t k = 0u; k < chk_b; k++) {
            const double infid = fabs(1.0 - fabs((double)ov_ab[k]));
            if (!isfinite(ov_ab[k]) || infid > max_infid) max_infid = infid;
        }
        const double e_nrm = calc_rel_l2(nrm, ref_b, B, &fin);
        int fin2 = 1;
        const double e_ent = calc_max_abs(ent, ref_c, (size_t)B * (L - 1u), &fin2);
        const int ok = fin && fin2 && e_nrm < 2e-3 && e_ent < 2e-3 && max_infid < 5e-3;
        snprintf(out, out_sz, "norm=%.2e ent=%.2e infid=%.2e (%s)", e_nrm, e_ent, max_infid, ok ? "ok" : "FAIL");
        return ok;
    }
    case TK_MPO_APPLY: {
        const float *po = (const float *)(side == VS_OURS ? st->psi_out.contents : st->b_psi_out.contents);
        const float *dsc = (const float *)(side == VS_OURS ? st->disc_out.contents : st->b_disc_out.contents);
        const size_t mps_n = (size_t)B * L * D * chi * chi;
        if (!check_all_finite(po, mps_n) || !check_all_finite(dsc, B)) {
            snprintf(out, out_sz, "non-finite mpo_apply output (FAIL)");
            return 0;
        }
        const uint32_t chk_b = B < 4u ? B : 4u;
        float na[4] = {0}, nb[4] = {0}, ab[4] = {0};
        bm_tns_expect_desc ed = {.batch = chk_b, .L = L, .d = D, .chi = chi, .dw = 0};
        if (bm_cpu_tns_expect_f32(&ed, po, NULL, NULL, NULL, NULL, na, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK ||
            bm_cpu_tns_expect_f32(&ed, ref_a, NULL, NULL, NULL, NULL, nb, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK ||
            bm_cpu_tns_expect_f32(&ed, po, ref_a, NULL, NULL, NULL, ab, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK) {
            snprintf(out, out_sz, "expect state check failed (FAIL)");
            return 0;
        }
        double max_rel = 0.0;
        for (uint32_t k = 0u; k < chk_b; k++) {
            const double num = fabs((double)na[k] + (double)nb[k] - 2.0 * fabs((double)ab[k]));
            const double rel = (nb[k] > 0.0f) ? sqrt(num / (double)nb[k]) : sqrt(num);
            if (!isfinite(rel) || rel > max_rel) max_rel = rel;
        }
        const int ok = max_rel < 2e-2;
        snprintf(out, out_sz, "state_rel=%.2e (%s)", max_rel, ok ? "ok" : "FAIL");
        return ok;
    }
    case TK_TEBD: {
        const float *po = (const float *)(side == VS_OURS ? st->psi_out.contents : st->b_psi_out.contents);
        const float *ent = (const float *)(side == VS_OURS ? st->ent_out.contents : st->b_ent_out.contents);
        const size_t mps_n = (size_t)B * L * D * chi * chi * 2u;
        if (!check_all_finite(po, mps_n)) {
            snprintf(out, out_sz, "non-finite tebd psi_out (FAIL)");
            return 0;
        }
        const double e_ent = calc_max_abs(ent, ref_b, (size_t)B * (L - 1u), &fin);
        const uint32_t chk_b = B < 4u ? B : 4u;
        float na[8] = {0}, nb[8] = {0}, ab[8] = {0};
        bm_tns_expect_desc ed = {.batch = chk_b, .L = L, .d = D, .chi = chi, .dw = 0, .flags = BM_TNS_FLAG_COMPLEX};
        if (bm_cpu_tns_expect_f32(&ed, po, NULL, NULL, NULL, NULL, na, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK ||
            bm_cpu_tns_expect_f32(&ed, ref_a, NULL, NULL, NULL, NULL, nb, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK ||
            bm_cpu_tns_expect_f32(&ed, po, ref_a, NULL, NULL, NULL, ab, NULL, NULL, NULL, NULL, NULL, NULL) != BM_OK) {
            snprintf(out, out_sz, "complex expect check failed (FAIL)");
            return 0;
        }
        double max_infid = 0.0;
        for (uint32_t k = 0u; k < chk_b; k++) {
            const double mag = hypot((double)ab[2u * k], (double)ab[2u * k + 1u]);
            const double den = sqrt(fmax(0.0, (double)na[2u * k] * (double)nb[2u * k]));
            const double infid = (den > 0.0) ? fabs(1.0 - mag / den) : 1.0;
            if (!isfinite(infid) || infid > max_infid) max_infid = infid;
        }
        const int ok = fin && e_ent < 5e-3 && max_infid < 5e-3;
        snprintf(out, out_sz, "ent=%.2e infid=%.2e (%s)", e_ent, max_infid, ok ? "ok" : "FAIL");
        return ok;
    }
    case TK_HEFF: {
        const float *to = (const float *)(side == VS_OURS ? st->th_out.contents : st->b_th_out.contents);
        const size_t th_n = (size_t)B * D * D * chi * chi;
        const double err = calc_rel_l2(to, ref_a, th_n, &fin);
        const int ok = fin && err < 2e-3;
        snprintf(out, out_sz, "rel_l2=%.2e (%s)", err, ok ? "ok" : "FAIL");
        return ok;
    }
    case TK_DMRG: {
        const float *po = (const float *)(side == VS_OURS ? st->psi_out.contents : st->b_psi_out.contents);
        const float *eo = (const float *)(side == VS_OURS ? st->e_out.contents : st->b_e_out.contents);
        const size_t mps_n = (size_t)B * L * D * chi * chi;
        if (!check_all_finite(po, mps_n)) {
            snprintf(out, out_sz, "non-finite dmrg psi_out (FAIL)");
            return 0;
        }
        const double e_err = calc_max_abs(eo, ref_a, B, &fin);
        const int ok = fin && e_err < 2e-2;
        snprintf(out, out_sz, "energy_max_abs=%.2e (%s)", e_err, ok ? "ok" : "FAIL");
        return ok;
    }
    }
    return 0;
}

static void corrupt_side(tvs_state *st, int side)
{
    float *p = NULL;
    switch (st->kind) {
    case TK_EXPECT:
        p = (float *)(side == VS_OURS ? st->ex_out.contents : st->b_ex_out.contents);
        break;
    case TK_CANON:
    case TK_MPO_APPLY:
    case TK_TEBD:
        p = (float *)(side == VS_OURS ? st->psi_out.contents : st->b_psi_out.contents);
        break;
    case TK_HEFF:
        p = (float *)(side == VS_OURS ? st->th_out.contents : st->b_th_out.contents);
        break;
    case TK_DMRG:
        p = (float *)(side == VS_OURS ? st->e_out.contents : st->b_e_out.contents);
        break;
    }
    if (p != NULL) p[0] = NAN;
}

static const char *cand_name(tvs_kind k, tvs_cand c)
{
    switch (c) {
    case TC_ACC_FAST:
        if (k == TK_EXPECT || k == TK_HEFF) return "acc.cblas.10t";
        if (k == TK_TEBD) return "acc.cgesdd.10t";
        return "acc.sgesdd.10t";
    case TC_ACC_SVD:
        if (k == TK_TEBD) return "acc.cgesvd.10t";
        return "acc.sgesvd.10t";
    case TC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case TC_MPSG_EX_L0: return "mpsg.exL0.ev";
    case TC_MPSG_L1: return "mpsg.L1.ev";
    case TC_MPSG_L0: return "mpsg.L0.ev";
    }
    return "unknown";
}

// Allocate zero-malloc per-thread LAPACK workspaces using LWORK=-1 queries!
static int alloc_lapack_ws(tvs_state *st)
{
    const uint32_t L = st->L, D = st->d, chi = st->chi, dw = st->dw;
    const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
    const size_t max_m = (size_t)D * chi;
    const size_t max_n = (st->kind == TK_MPO_APPLY) ? (size_t)dw * chi : max_m;
    const size_t max_dim = max_m > max_n ? max_m : max_n;

    size_t f_need = 64u;
    if (st->kind == TK_EXPECT) {
        f_need = (2u * dw + dw * D + 1u) * c2;
    } else if (st->kind == TK_CANON) {
        f_need = (size_t)L * site + 4u * max_m * chi + chi * chi;
    } else if (st->kind == TK_MPO_APPLY) {
        const size_t max_k = max_m < max_n ? max_m : max_n;
        f_need = (size_t)chi * max_n + (size_t)chi * dw * D * chi +
                 max_m * max_n + max_m * max_k + max_k * max_n;
    } else if (st->kind == TK_TEBD) {
        f_need = (2u * D * D * c2 + 3u * max_m * max_m) * 2u;
    } else if (st->kind == TK_HEFF) {
        f_need = 2u * (size_t)dw * D * D * c2;
    } else if (st->kind == TK_DMRG) {
        const size_t env_sz = (size_t)dw * c2, th_sz = (size_t)D * D * c2;
        f_need = 2u * (size_t)(L + 1u) * env_sz +
                 ((size_t)st->lanc_k + 2u) * th_sz +
                 2u * (size_t)dw * th_sz + 4u * max_m * max_m;
    }

    // LWORK = -1 workspace queries for every LAPACK routine we may invoke
    __LAPACK_int lw = 4096;
    __LAPACK_int iw = (8 * (__LAPACK_int)max_dim) + 256;
    size_t rw = 0u;
    if (st->kind == TK_CANON || st->kind == TK_MPO_APPLY || st->kind == TK_DMRG) {
        __LAPACK_int m = (__LAPACK_int)max_n, n = (__LAPACK_int)max_m;
        __LAPACK_int kq = m < n ? m : n;
        __LAPACK_int lq = -1, info = 0;
        float wq = 0.0f;
        char jz = 'S', ju = 'S';
        sgesdd_(&jz, &m, &n, NULL, &m, NULL, NULL, &m, NULL, &kq, &wq, &lq, NULL, &info);
        if (info == 0 && (int)wq + 64 > lw) lw = (__LAPACK_int)wq + 64;
        sgesvd_(&ju, &ju, &m, &n, NULL, &m, NULL, NULL, &m, NULL, &kq, &wq, &lq, &info);
        if (info == 0 && (int)wq + 64 > lw) lw = (__LAPACK_int)wq + 64;
        __LAPACK_int qr_m = (__LAPACK_int)max_m, qr_n = (__LAPACK_int)chi;
        sgeqrf_(&qr_m, &qr_n, NULL, &qr_m, NULL, &wq, &lq, &info);
        if (info == 0 && (int)wq + 64 > lw) lw = (__LAPACK_int)wq + 64;
        sorgqr_(&qr_m, &qr_n, &qr_n, NULL, &qr_m, NULL, &wq, &lq, &info);
        if (info == 0 && (int)wq + 64 > lw) lw = (__LAPACK_int)wq + 64;
        if (st->kind == TK_DMRG) {
            __LAPACK_int tn = 32, iwq = 0;
            char jv = 'V';
            sstevd_(&jv, &tn, NULL, NULL, NULL, &tn, &wq, &lq, &iwq, &lq, &info);
            if (info == 0 && (int)wq + 64 > lw) lw = (__LAPACK_int)wq + 64;
            if (info == 0 && iwq + 64 > iw) iw = iwq + 64;
        }
    } else if (st->kind == TK_TEBD) {
        __LAPACK_int m = (__LAPACK_int)max_m, n = (__LAPACK_int)max_m;
        __LAPACK_int lq = -1, info = 0;
        __LAPACK_float_complex wq = {0.0f, 0.0f};
        char jz = 'S', ju = 'S';
        cgesdd_(&jz, &m, &n, NULL, &m, NULL, NULL, &m, NULL, &n, &wq, &lq, NULL, NULL, &info);
        if (info == 0 && 2 * ((int)__real__(wq) + 64) > lw) {
            lw = 2 * ((__LAPACK_int)__real__(wq) + 64);
        }
        cgesvd_(&ju, &ju, &m, &n, NULL, &m, NULL, NULL, &m, NULL, &n, &wq, &lq, NULL, &info);
        if (info == 0 && 2 * ((int)__real__(wq) + 64) > lw) {
            lw = 2 * ((__LAPACK_int)__real__(wq) + 64);
        }
        const size_t mn = max_m;
        rw = mn * (5u * mn + 7u) + 256u;
    }

    for (uint32_t t = 0u; t < TVS_THREADS; t++) {
        tvs_lapack_ws *w = &st->ws[t];
        w->fbuf = (float *)calloc(f_need, sizeof(float));
        w->lwork = (float *)calloc((size_t)lw, sizeof(float));
        w->lwork_n = lw;
        w->iwork = (__LAPACK_int *)calloc((size_t)iw, sizeof(__LAPACK_int));
        w->iwork_n = iw;
        w->tau = (float *)calloc(max_dim + 16u, sizeof(float));
        w->svals = (float *)calloc(max_dim + 16u, sizeof(float));
        if (rw > 0u) {
            w->rwork = (float *)calloc(rw, sizeof(float));
            w->rwork_n = rw;
        }
        if (w->fbuf == NULL || w->lwork == NULL || w->iwork == NULL ||
            w->tau == NULL || w->svals == NULL || (rw > 0u && w->rwork == NULL)) {
            return 0;
        }
    }
    return 1;
}

static int fill_bench_mps(uint64_t *seed, float *buf, uint32_t B, uint32_t L,
                          uint32_t D, uint32_t chi, int cpx)
{
    const size_t el = cpx ? 2u : 1u;
    const size_t c2 = (size_t)chi * chi;
    const size_t site = (size_t)D * c2 * el;
    const size_t ch = (size_t)L * site;
    const size_t row_cap = (size_t)D * chi * el;
    float *rows = (float *)calloc((size_t)chi * row_cap, sizeof(float));
    if (rows == NULL) return 0;
    memset(buf, 0, (size_t)B * ch * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t i = 0u; i < L; i++) {
            const uint32_t dl = (i == 0u) ? 1u : chi;
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            const uint32_t ncol = D * dr;
            float *Ai = buf + (size_t)b * ch + (size_t)i * site;
            // Build rows[dl, ncol] with well-conditioned O(1) norm so ||psi|| = O(1) at any L.
            const uint32_t n_orth = dl < ncol ? dl : ncol;
            const float g_sc = (i == 0u) ? 1.7f : ((i & 1u) ? (1.0f / 1.15f) : 1.15f);
            for (uint32_t a = 0u; a < dl; a++) {
                float *ra = rows + (size_t)a * ncol * el;
                for (uint32_t j = 0u; j < ncol * el; j++) {
                    ra[j] = rng_f(seed, -1.0f, 1.0f);
                }
                if (a < n_orth) {
                    for (uint32_t p = 0u; p < a; p++) {
                        const float *rp = rows + (size_t)p * ncol * el;
                        if (!cpx) {
                            double dot = 0.0;
                            for (uint32_t j = 0u; j < ncol; j++) {
                                dot += (double)rp[j] * (double)ra[j];
                            }
                            const float df = (float)dot;
                            for (uint32_t j = 0u; j < ncol; j++) {
                                ra[j] -= df * rp[j];
                            }
                        } else {
                            double dr_ = 0.0, di_ = 0.0;
                            for (uint32_t j = 0u; j < ncol; j++) {
                                const double pr = rp[2u * j], pi = rp[2u * j + 1u];
                                const double ar = ra[2u * j], ai = ra[2u * j + 1u];
                                dr_ += pr * ar + pi * ai;
                                di_ += pr * ai - pi * ar;
                            }
                            const float fr = (float)dr_, fi = (float)di_;
                            for (uint32_t j = 0u; j < ncol; j++) {
                                const float pr = rp[2u * j], pi = rp[2u * j + 1u];
                                ra[2u * j] -= (fr * pr - fi * pi);
                                ra[2u * j + 1u] -= (fr * pi + fi * pr);
                            }
                        }
                    }
                }
                double n2 = 0.0;
                for (uint32_t j = 0u; j < ncol * el; j++) {
                    n2 += (double)ra[j] * (double)ra[j];
                }
                const float inv = (n2 > 1e-20) ? (1.0f / (float)sqrt(n2)) : 0.0f;
                const float sc_row = (a < n_orth) ? inv : (inv / sqrtf((float)dl));
                for (uint32_t j = 0u; j < ncol * el; j++) ra[j] *= sc_row;
                for (uint32_t s = 0u; s < D; s++) {
                    for (uint32_t bt = 0u; bt < dr; bt++) {
                        const size_t dst = ((size_t)s * c2 + (size_t)a * chi + bt) * el;
                        const size_t src = ((size_t)s * dr + bt) * el;
                        Ai[dst] = ra[src] * g_sc;
                        if (cpx) Ai[dst + 1u] = ra[src + 1u] * g_sc;
                    }
                }
            }
        }
    }
    free(rows);
    return 1;
}

bm_status vs_tns_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    memset(pair, 0, sizeof *pair);

    tvs_kind kind;
    int want_dims = 3;
    bm_tns_mode mode = BM_TNS_HETERO;
    if (strcmp(request->name, "tns.hetero.expect.f32") == 0) {
        kind = TK_EXPECT;
    } else if (strcmp(request->name, "tns.hetero.canonicalize.f32") == 0) {
        kind = TK_CANON;
    } else if (strcmp(request->name, "tns.hetero.mpo_apply.f32") == 0) {
        kind = TK_MPO_APPLY;
    } else if (strcmp(request->name, "tns.hetero.tebd.f32") == 0) {
        kind = TK_TEBD;
        want_dims = 4;
    } else if (strcmp(request->name, "gpu.tns.heff_matvec.f32") == 0) {
        kind = TK_HEFF;
        mode = BM_TNS_GPU;
    } else if (strcmp(request->name, "gpu.tns.dmrg_sweep.f32") == 0) {
        kind = TK_DMRG;
        mode = BM_TNS_GPU;
    } else {
        snprintf(message, message_size, "unknown tns vs case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s wants %d dimensions", request->name,
                 want_dims);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < want_dims; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, i);
            return BM_ERR_RANGE;
        }
    }

    uint32_t L = 2u, D = 2u, chi = 1u, dw = 5u, B = 1u, steps = 1u;
    if (kind == TK_HEFF) {
        chi = (uint32_t)request->dims[0];
        dw = (uint32_t)request->dims[1];
        B = (uint32_t)request->dims[2];
        if (chi > BM_TNS_MAX_HEFF_CHI || dw > BM_TNS_MAX_DW ||
            B > BM_TNS_MAX_BATCH) {
            snprintf(message, message_size, "%s dimensions exceed API limits",
                     request->name);
            return BM_ERR_RANGE;
        }
    } else {
        L = (uint32_t)request->dims[0];
        chi = (uint32_t)request->dims[1];
        B = (uint32_t)request->dims[2];
        if (kind == TK_TEBD) steps = (uint32_t)request->dims[3];
        if (L < BM_TNS_MIN_L || L > BM_TNS_MAX_L || chi > BM_TNS_MAX_CHI ||
            B > BM_TNS_MAX_BATCH || steps > BM_TNS_MAX_STEPS) {
            snprintf(message, message_size, "%s dimensions exceed API limits",
                     request->name);
            return BM_ERR_RANGE;
        }
    }

    // Strict <= 6 GiB memory budget check BEFORE allocating anything!
    const uint64_t c2 = (uint64_t)chi * chi;
    const uint64_t el_b = (kind == TK_TEBD) ? 8ull : 4ull;
    const uint64_t est_bytes =
        (kind == TK_HEFF)
            ? (4ull * B * (2ull * dw + 2ull * D * D) * c2 * 4ull)
            : (6ull * B * L * D * c2 * el_b);
    if (est_bytes > TVS_MAX_RAM_BYTES) {
        snprintf(message, message_size, "%s exceeds 6 GiB memory cap",
                 request->name);
        return BM_ERR_RANGE;
    }

    @autoreleasepool {
        bm_status ms = tvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        tvs_state *st = (tvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->L = L;
        st->d = D;
        st->chi = chi;
        st->dw = dw;
        st->batch = B;
        st->steps = steps;
        st->n_sweeps = 2u;
        st->lanc_k = 10u;

        ms = bm_gpu_tns_create((__bridge void *)g_tvs_dev,
                               (__bridge void *)g_tvs_q, mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) {
            tvs_release(st);
            return ms;
        }
        if (!alloc_lapack_ws(st)) {
            tvs_release(st);
            snprintf(message, message_size, "out of memory for LAPACK scratch");
            return BM_ERR_MEMORY;
        }

        uint64_t seed = 0x7A57BEEF00001ull ^ ((uint64_t)kind << 16) ^ B ^ L ^ chi;
        const size_t mps_b = (size_t)B * L * D * c2 * (size_t)el_b;
        const size_t mpo_b = (size_t)L * dw * dw * D * D * 4u;

        // Allocate inputs & outputs for both sides (independent copies!)
        if (kind == TK_EXPECT) {
            st->psi_in = alloc_shared(mps_b);
            st->b_psi_in = alloc_shared(mps_b);
            st->mpo_buf = alloc_shared(mpo_b);
            st->b_mpo_buf = alloc_shared(mpo_b);
            st->ov_out = alloc_shared((size_t)B * 4u);
            st->b_ov_out = alloc_shared((size_t)B * 4u);
            st->ex_out = alloc_shared((size_t)B * 4u);
            st->b_ex_out = alloc_shared((size_t)B * 4u);
            if (st->psi_in == nil || st->b_psi_in == nil ||
                st->mpo_buf == nil || st->b_mpo_buf == nil ||
                st->ov_out == nil || st->b_ov_out == nil ||
                st->ex_out == nil || st->b_ex_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            if (!fill_bench_mps(&seed, (float *)st->psi_in.contents, B, L, D, chi, 0)) {
                tvs_release(st);
                snprintf(message, message_size, "out of memory initializing MPS");
                return BM_ERR_MEMORY;
            }
            memcpy(st->b_psi_in.contents, st->psi_in.contents, mps_b);
            ms = bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.1f, (float *)st->mpo_buf.contents);
            if (ms != BM_OK) {
                tvs_release(st);
                snprintf(message, message_size, "failed to build XXZ MPO");
                return ms;
            }
            memcpy(st->b_mpo_buf.contents, st->mpo_buf.contents, mpo_b);
            pair->bytes = (double)mps_b + (double)mpo_b + (double)B * 8.0;
            pair->flops = (double)B * L * (double)dw * D * 4.0 * (double)chi * chi * chi;
            build_mpsg_expect(st);
        } else if (kind == TK_CANON) {
            st->psi_in = alloc_shared(mps_b);
            st->b_psi_in = alloc_shared(mps_b);
            st->psi_out = alloc_shared(mps_b);
            st->b_psi_out = alloc_shared(mps_b);
            st->ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            st->b_ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            st->disc_out = alloc_shared((size_t)B * 4u);
            st->b_disc_out = alloc_shared((size_t)B * 4u);
            st->norm_out = alloc_shared((size_t)B * 4u);
            st->b_norm_out = alloc_shared((size_t)B * 4u);
            if (st->psi_in == nil || st->b_psi_in == nil ||
                st->psi_out == nil || st->b_psi_out == nil ||
                st->ent_out == nil || st->b_ent_out == nil ||
                st->disc_out == nil || st->b_disc_out == nil ||
                st->norm_out == nil || st->b_norm_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            if (!fill_bench_mps(&seed, (float *)st->psi_in.contents, B, L, D, chi, 0)) {
                tvs_release(st);
                snprintf(message, message_size, "out of memory initializing MPS");
                return BM_ERR_MEMORY;
            }
            memcpy(st->b_psi_in.contents, st->psi_in.contents, mps_b);
            pair->bytes = 2.0 * (double)mps_b + (double)B * (L + 1u) * 4.0;
            pair->flops = (double)B * L * 20.0 * (double)D * chi * chi * chi;
        } else if (kind == TK_MPO_APPLY) {
            st->psi_in = alloc_shared(mps_b);
            st->b_psi_in = alloc_shared(mps_b);
            st->mpo_buf = alloc_shared(mpo_b);
            st->b_mpo_buf = alloc_shared(mpo_b);
            st->psi_out = alloc_shared(mps_b);
            st->b_psi_out = alloc_shared(mps_b);
            st->disc_out = alloc_shared((size_t)B * 4u);
            st->b_disc_out = alloc_shared((size_t)B * 4u);
            if (st->psi_in == nil || st->b_psi_in == nil ||
                st->mpo_buf == nil || st->b_mpo_buf == nil ||
                st->psi_out == nil || st->b_psi_out == nil ||
                st->disc_out == nil || st->b_disc_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            if (!fill_bench_mps(&seed, (float *)st->psi_in.contents, B, L, D, chi, 0)) {
                tvs_release(st);
                snprintf(message, message_size, "out of memory initializing MPS");
                return BM_ERR_MEMORY;
            }
            memcpy(st->b_psi_in.contents, st->psi_in.contents, mps_b);
            ms = bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.1f, (float *)st->mpo_buf.contents);
            if (ms != BM_OK) {
                tvs_release(st);
                snprintf(message, message_size, "failed to build XXZ MPO");
                return ms;
            }
            memcpy(st->b_mpo_buf.contents, st->mpo_buf.contents, mpo_b);
            pair->bytes = 2.0 * (double)mps_b + (double)mpo_b + (double)B * 4.0;
            pair->flops = (double)B * L * 16.0 * (double)dw * D * chi * chi * chi;
        } else if (kind == TK_TEBD) {
            const size_t g_b = (size_t)(L - 1u) * 16u * 8u;
            st->psi_in = alloc_shared(mps_b);
            st->b_psi_in = alloc_shared(mps_b);
            st->gf_buf = alloc_shared(g_b);
            st->b_gf_buf = alloc_shared(g_b);
            st->gh_buf = alloc_shared(g_b);
            st->b_gh_buf = alloc_shared(g_b);
            st->psi_out = alloc_shared(mps_b);
            st->b_psi_out = alloc_shared(mps_b);
            st->disc_out = alloc_shared((size_t)B * 4u);
            st->b_disc_out = alloc_shared((size_t)B * 4u);
            st->ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            st->b_ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            if (st->psi_in == nil || st->b_psi_in == nil ||
                st->gf_buf == nil || st->b_gf_buf == nil ||
                st->gh_buf == nil || st->b_gh_buf == nil ||
                st->psi_out == nil || st->b_psi_out == nil ||
                st->disc_out == nil || st->b_disc_out == nil ||
                st->ent_out == nil || st->b_ent_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            if (!fill_bench_mps(&seed, (float *)st->psi_in.contents, B, L, D, chi, 1)) {
                tvs_release(st);
                snprintf(message, message_size, "out of memory initializing complex MPS");
                return BM_ERR_MEMORY;
            }
            memcpy(st->b_psi_in.contents, st->psi_in.contents, mps_b);
            const float h_heis[16] = {0.25f, 0, 0, 0, 0, -0.25f, 0.5f, 0,
                                      0, 0.5f, -0.25f, 0, 0, 0, 0, 0.25f};
            for (uint32_t i = 0u; i + 1u < L; i++) {
                if (bm_tns_tebd_gate_exp_f32(D, h_heis, 0.05f, 0,
                                             (float *)st->gf_buf.contents + i * 32u) != BM_OK ||
                    bm_tns_tebd_gate_exp_f32(D, h_heis, 0.025f, 0,
                                             (float *)st->gh_buf.contents + i * 32u) != BM_OK) {
                    tvs_release(st);
                    snprintf(message, message_size, "failed to build TEBD gates");
                    return BM_ERR_NONFINITE;
                }
            }
            memcpy(st->b_gf_buf.contents, st->gf_buf.contents, g_b);
            memcpy(st->b_gh_buf.contents, st->gh_buf.contents, g_b);
            pair->bytes = 2.0 * (double)mps_b + 2.0 * (double)g_b;
            const double dc = (double)D * chi;
            pair->flops = (double)B * (L - 1u) * steps * 64.0 * dc * dc * dc;
        } else if (kind == TK_HEFF) {
            const size_t env_b = (size_t)B * dw * c2 * 4u;
            const size_t w_b = (size_t)dw * dw * D * D * 4u;
            const size_t th_b = (size_t)B * D * D * c2 * 4u;
            st->L_env = alloc_shared(env_b);
            st->b_L_env = alloc_shared(env_b);
            st->R_env = alloc_shared(env_b);
            st->b_R_env = alloc_shared(env_b);
            st->W1_buf = alloc_shared(w_b);
            st->b_W1_buf = alloc_shared(w_b);
            st->W2_buf = alloc_shared(w_b);
            st->b_W2_buf = alloc_shared(w_b);
            st->th_in = alloc_shared(th_b);
            st->b_th_in = alloc_shared(th_b);
            st->th_out = alloc_shared(th_b);
            st->b_th_out = alloc_shared(th_b);
            if (st->L_env == nil || st->b_L_env == nil ||
                st->R_env == nil || st->b_R_env == nil ||
                st->W1_buf == nil || st->b_W1_buf == nil ||
                st->W2_buf == nil || st->b_W2_buf == nil ||
                st->th_in == nil || st->b_th_in == nil ||
                st->th_out == nil || st->b_th_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            float *Lp = (float *)st->L_env.contents;
            float *Rp = (float *)st->R_env.contents;
            float *Tp = (float *)st->th_in.contents;
            for (size_t k = 0u; k < env_b / 4u; k++) {
                Lp[k] = rng_f(&seed, -0.35f, 0.35f);
                Rp[k] = rng_f(&seed, -0.35f, 0.35f);
            }
            for (size_t k = 0u; k < th_b / 4u; k++) {
                Tp[k] = rng_f(&seed, -0.35f, 0.35f);
            }
            float *W1p = (float *)st->W1_buf.contents;
            float *W2p = (float *)st->W2_buf.contents;
            if (dw == 5u) {
                float mpo_tmp[4 * 100];
                bm_tns_mpo_heisenberg_xxz_f32(4, 1.0f, 1.0f, 0.1f, mpo_tmp);
                memcpy(W1p, mpo_tmp + 100, w_b);
                memcpy(W2p, mpo_tmp + 200, w_b);
            } else {
                // Sparse realistic Dw-channel MPO (J1-J2 / next-nearest-neighbor density ~30%)
                memset(W1p, 0, w_b);
                memset(W2p, 0, w_b);
                for (size_t k = 0u; k < w_b / 4u; k++) {
                    if ((sm64(&seed) % 4u) == 0u) W1p[k] = rng_f(&seed, -0.5f, 0.5f);
                    if ((sm64(&seed) % 4u) == 0u) W2p[k] = rng_f(&seed, -0.5f, 0.5f);
                }
            }
            memcpy(st->b_L_env.contents, Lp, env_b);
            memcpy(st->b_R_env.contents, Rp, env_b);
            memcpy(st->b_W1_buf.contents, W1p, w_b);
            memcpy(st->b_W2_buf.contents, W2p, w_b);
            memcpy(st->b_th_in.contents, Tp, th_b);
            pair->bytes = 2.0 * (double)env_b + 2.0 * (double)w_b + 2.0 * (double)th_b;
            pair->flops = (double)B * 4.0 * (double)dw * D * D * (double)chi * chi * chi;
            build_mpsg_heff(st);
        } else if (kind == TK_DMRG) {
            st->psi_in = alloc_shared(mps_b);
            st->b_psi_in = alloc_shared(mps_b);
            st->mpo_buf = alloc_shared(mpo_b);
            st->b_mpo_buf = alloc_shared(mpo_b);
            st->psi_out = alloc_shared(mps_b);
            st->b_psi_out = alloc_shared(mps_b);
            st->e_out = alloc_shared((size_t)B * 4u);
            st->b_e_out = alloc_shared((size_t)B * 4u);
            st->sw_e_out = alloc_shared((size_t)B * st->n_sweeps * 4u);
            st->b_sw_e_out = alloc_shared((size_t)B * st->n_sweeps * 4u);
            st->ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            st->b_ent_out = alloc_shared((size_t)B * (L - 1u) * 4u);
            if (st->psi_in == nil || st->b_psi_in == nil ||
                st->mpo_buf == nil || st->b_mpo_buf == nil ||
                st->psi_out == nil || st->b_psi_out == nil ||
                st->e_out == nil || st->b_e_out == nil ||
                st->sw_e_out == nil || st->b_sw_e_out == nil ||
                st->ent_out == nil || st->b_ent_out == nil) {
                tvs_release(st);
                snprintf(message, message_size, "out of Metal buffer memory");
                return BM_ERR_MEMORY;
            }
            if (!fill_bench_mps(&seed, (float *)st->psi_in.contents, B, L, D, chi, 0)) {
                tvs_release(st);
                snprintf(message, message_size, "out of memory initializing MPS");
                return BM_ERR_MEMORY;
            }
            memcpy(st->b_psi_in.contents, st->psi_in.contents, mps_b);
            ms = bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, (float *)st->mpo_buf.contents);
            if (ms != BM_OK) {
                tvs_release(st);
                snprintf(message, message_size, "failed to build DMRG XXZ MPO");
                return ms;
            }
            memcpy(st->b_mpo_buf.contents, st->mpo_buf.contents, mpo_b);
            pair->bytes = 2.0 * (double)mps_b + (double)mpo_b;
            pair->flops = (double)B * 2.0 * (L - 1u) * st->n_sweeps * st->lanc_k *
                          4.0 * (double)dw * D * D * (double)chi * chi * chi;
        }

        // Compute independent CPU reference outputs for checking BOTH sides!
        float *ref_a = NULL, *ref_b = NULL, *ref_c = NULL;
        bm_status ref_st = BM_OK;
        if (kind == TK_EXPECT) {
            ref_a = (float *)calloc(B, sizeof(float));
            ref_b = (float *)calloc(B, sizeof(float));
            if (ref_a == NULL || ref_b == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
                ref_st = bm_cpu_tns_expect_f32(&ed, (const float *)st->psi_in.contents, NULL,
                                               (const float *)st->mpo_buf.contents, NULL, NULL,
                                               ref_a, ref_b, NULL, NULL, NULL, NULL, NULL);
            }
        } else if (kind == TK_CANON) {
            ref_a = (float *)calloc(mps_b / 4u, sizeof(float));
            ref_b = (float *)calloc(B, sizeof(float));
            ref_c = (float *)calloc((size_t)B * (L - 1u), sizeof(float));
            if (ref_a == NULL || ref_b == NULL || ref_c == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_canon_desc cd = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
                ref_st = bm_cpu_tns_canonicalize_f32(&cd, (const float *)st->psi_in.contents,
                                                     ref_a, ref_c, NULL, ref_b, NULL, NULL);
            }
        } else if (kind == TK_MPO_APPLY) {
            ref_a = (float *)calloc(mps_b / 4u, sizeof(float));
            if (ref_a == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_mpo_apply_desc md = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .dw = dw};
                ref_st = bm_cpu_tns_mpo_apply_f32(&md, (const float *)st->psi_in.contents,
                                                  (const float *)st->mpo_buf.contents, ref_a,
                                                  NULL, NULL, NULL);
            }
        } else if (kind == TK_TEBD) {
            ref_a = (float *)calloc(mps_b / 4u, sizeof(float));
            ref_b = (float *)calloc((size_t)B * (L - 1u), sizeof(float));
            if (ref_a == NULL || ref_b == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_tebd_desc td = {.batch = B, .L = L, .d = D, .chi = chi, .n_steps = steps, .flags = BM_TNS_FLAG_COMPLEX};
                ref_st = bm_cpu_tns_tebd_f32(&td, (const float *)st->psi_in.contents,
                                             (const float *)st->gf_buf.contents,
                                             (const float *)st->gh_buf.contents, ref_a, NULL,
                                             ref_b, NULL, NULL);
            }
        } else if (kind == TK_HEFF) {
            const size_t th_n = (size_t)B * D * D * c2;
            ref_a = (float *)calloc(th_n, sizeof(float));
            if (ref_a == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
                ref_st = bm_cpu_tns_heff_matvec_f32(&hd, (const float *)st->L_env.contents,
                                                    (const float *)st->R_env.contents,
                                                    (const float *)st->W1_buf.contents,
                                                    (const float *)st->W2_buf.contents,
                                                    (const float *)st->th_in.contents, ref_a,
                                                    NULL, NULL);
            }
        } else if (kind == TK_DMRG) {
            float *tmp_psi = (float *)calloc(mps_b / 4u, sizeof(float));
            ref_a = (float *)calloc(B, sizeof(float));
            if (tmp_psi == NULL || ref_a == NULL) {
                ref_st = BM_ERR_MEMORY;
            } else {
                bm_tns_dmrg_desc dd = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw, .n_sweeps = st->n_sweeps, .lanczos_iters = st->lanc_k, .cutoff = 1e-10f};
                ref_st = bm_cpu_tns_dmrg_sweep_f32(&dd, (const float *)st->psi_in.contents,
                                                   (const float *)st->mpo_buf.contents,
                                                   tmp_psi, ref_a, NULL, NULL, NULL, NULL);
            }
            free(tmp_psi);
        }
        if (ref_st != BM_OK) {
            free(ref_a);
            free(ref_b);
            free(ref_c);
            tvs_release(st);
            snprintf(message, message_size, "CPU reference preparation failed (%d)",
                     (int)ref_st);
            return ref_st;
        }

        // Candidate trial list: race EVERY applicable Apple baseline!
        tvs_cand cands[TVS_MAX_CANDS];
        int n_cands = 0;
        if (kind == TK_EXPECT || kind == TK_HEFF) {
            cands[n_cands++] = TC_ACC_FAST;
            if (st->has_mpsg) {
                cands[n_cands++] = TC_MPSG_EX_L1;
                cands[n_cands++] = TC_MPSG_EX_L0;
                cands[n_cands++] = TC_MPSG_L1;
                cands[n_cands++] = TC_MPSG_L0;
            }
        } else {
            cands[n_cands++] = TC_ACC_FAST;
            cands[n_cands++] = TC_ACC_SVD;
        }

        // Trial all candidates, keep fastest passing Apple baseline!
        double best_ns = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        for (int ci = 0; ci < n_cands; ci++) {
            const tvs_cand c = cands[ci];
            bm_status rs = run_base_once(st, c);
            char chk_msg[160];
            int ok = (rs == BM_OK) &&
                     check_side(st, VS_BASE, ref_a, ref_b, ref_c, chk_msg,
                                sizeof chk_msg);
            if (!ok) {
                int nw = snprintf(trials_buf + tpos, sizeof trials_buf - tpos,
                                  "%s%s=FAIL", tpos ? " " : "",
                                  cand_name(kind, c));
                if (nw > 0) {
                    size_t add = (size_t)nw;
                    tpos = (tpos + add < sizeof trials_buf)
                               ? (tpos + add)
                               : (sizeof trials_buf - 1u);
                }
                continue;
            }
            // Brief warm-up + 3 timed trial samples
            const uint64_t wt0 = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - wt0 < TVS_TRIAL_WARM_NS) {
                if (run_base_once(st, c) != BM_OK) break;
            }
            double samp[TVS_TRIAL_SAMPLES];
            for (int k = 0; k < TVS_TRIAL_SAMPLES; k++) {
                const uint64_t s0 = bm_cpu_now_ns();
                if (run_base_once(st, c) != BM_OK) {
                    samp[k] = INFINITY;
                    continue;
                }
                samp[k] = (double)(bm_cpu_now_ns() - s0);
            }
            qsort(samp, TVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
            const double med = samp[TVS_TRIAL_SAMPLES / 2];
            int nw = snprintf(trials_buf + tpos, sizeof trials_buf - tpos,
                              "%s%s=%.4g", tpos ? " " : "", cand_name(kind, c),
                              med);
            if (nw > 0) {
                size_t add = (size_t)nw;
                tpos = (tpos + add < sizeof trials_buf)
                           ? (tpos + add)
                           : (sizeof trials_buf - 1u);
            }
            if (shown_4g(med) < shown_4g(best_ns)) {
                best_ns = med;
                best_idx = ci;
            }
        }
        if (best_idx < 0) {
            free(ref_a);
            free(ref_b);
            free(ref_c);
            tvs_release(st);
            snprintf(message, message_size,
                     "no Apple baseline passed verification (%s)", trials_buf);
            return BM_ERR_NONFINITE;
        }
        st->best_base = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(kind, st->best_base));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);

        // Fresh run of both sides for official check (plus --corrupt hook!)
        bm_status bs = run_base_once(st, st->best_base);
        bm_status os = run_ours_once(st);
        if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS);

        pair->check_pass[VS_BASE] =
            (bs == BM_OK) &&
            check_side(st, VS_BASE, ref_a, ref_b, ref_c, pair->check[VS_BASE],
                       sizeof pair->check[VS_BASE]);
        pair->check_pass[VS_OURS] =
            (os == BM_OK) &&
            check_side(st, VS_OURS, ref_a, ref_b, ref_c, pair->check[VS_OURS],
                       sizeof pair->check[VS_OURS]);

        free(ref_a);
        free(ref_b);
        free(ref_c);

        // Pick calls per hot sample (~5 ms target, >= 1, <= 64)
        const uint64_t o0 = bm_cpu_now_ns();
        run_ours_once(st);
        const double our_ns = (double)(bm_cpu_now_ns() - o0);
        const double faster = our_ns < best_ns ? our_ns : best_ns;
        uint32_t calls = (faster > 0.0) ? (uint32_t)(5e6 / faster) : 1u;
        if (calls < 1u) calls = 1u;
        if (calls > 64u) calls = 64u;

        pair->state = st;
        pair->sample = tvs_sample;
        pair->release = tvs_release;
        pair->calls = calls;
        return BM_OK;
    }
}
