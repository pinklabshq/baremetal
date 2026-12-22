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

#include <baremetal/ctrl.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_MAX_RAM_BYTES (6ull << 30)

typedef enum cvs_kind {
    CVS_RICCATI = 0,
    CVS_LYAP = 1,
    CVS_MPC = 2,
    CVS_BALRED = 3,
    CVS_ZONO = 4,
    CVS_MPPI = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_GCD_10C = 0,
    CC_ACC_10C = 1,
    CC_LAP_10C = 2,
    CC_VFORCE_10C = 3,
    CC_MPSG_EXL1 = 4,
    CC_MPSG_EXL0 = 5,
    CC_MPSG_L1 = 6,
    CC_MPSG_L0 = 7,
} cvs_cand;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_q;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status cvs_open_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) return BM_OK;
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
    g_cvs_dev = dev;
    g_cvs_q = q;
    g_cvs_ev = ev;
    return BM_OK;
}

static const char *cvs_cand_name(cvs_cand c)
{
    switch (c) {
    case CC_GCD_10C: return "gcd.10c";
    case CC_ACC_10C: return "acc.10c";
    case CC_LAP_10C: return "lap.10c";
    case CC_VFORCE_10C: return "vforce.10c";
    case CC_MPSG_EXL1: return "mpsg.exl1";
    case CC_MPSG_EXL0: return "mpsg.exl0";
    case CC_MPSG_L1: return "mpsg.l1.ev";
    case CC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t cvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double cvs_u01(uint64_t *st)
{
    return (double)(cvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int cvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double cvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> cvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_cvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_ctrl_buf cvs_buf(id<MTLBuffer> b)
{
    return (bm_ctrl_buf){(__bridge void *)b, 0u};
}

static bm_status cvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_cvs_sig;
    [mcb encodeSignalEvent:g_cvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_cvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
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

typedef struct cvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} cvs_mps_bundle;

typedef struct cvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} cvs_mps_args;

static void cvs_mps_bundle_clear(cvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void cvs_mps_args_clear(cvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int cvs_bundle_compile(cvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    cvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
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
        cvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        cvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int cvs_args_bind(cvs_mps_args *a, const cvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    cvs_mps_args_clear(a);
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

static bm_status cvs_mps_run(const cvs_mps_bundle *b, const cvs_mps_args *a,
                             cvs_cand cand)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_cvs_q commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb = [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand == CC_MPSG_L1 || cand == CC_MPSG_L0) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:a->feeds
                       targetOperations:nil
                      resultsDictionary:a->results
                    executionDescriptor:(cand == CC_MPSG_L1 ? b->ed_l1 : b->ed_l0)];
        } else {
            MPSGraphExecutable *ex = (cand == CC_MPSG_EXL1) ? b->ex_l1 : b->ex_l0;
            NSArray<MPSGraphTensorData *> *inA =
                (cand == CC_MPSG_EXL1) ? a->ex_l1_in : a->ex_l0_in;
            NSArray<MPSGraphTensorData *> *outA =
                (cand == CC_MPSG_EXL1) ? a->ex_l1_out : a->ex_l0_out;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:inA
                         resultsArray:outA
                  executionDescriptor:nil];
        }
        return cvs_wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Synthetic Control-System Problem Generators & Small Scalar Helpers
// ---------------------------------------------------------------------------

static void cvs_make_stable_discrete(float *A, uint32_t n, double max_rho,
                                     uint64_t *rng)
{
    double Q[32 * 32], T[32 * 32], D[32 * 32];
    for (uint32_t i = 0u; i < n * n; i++) Q[i] = cvs_u01(rng) - 0.5;
    for (uint32_t j = 0u; j < n; j++) {
        for (uint32_t k = 0u; k < j; k++) {
            double dot = 0.0;
            for (uint32_t i = 0u; i < n; i++) dot += Q[i * n + k] * Q[i * n + j];
            for (uint32_t i = 0u; i < n; i++) Q[i * n + j] -= dot * Q[i * n + k];
        }
        double nrm = 0.0;
        for (uint32_t i = 0u; i < n; i++) nrm += Q[i * n + j] * Q[i * n + j];
        nrm = sqrt(nrm);
        if (nrm < 1e-12) nrm = 1.0;
        for (uint32_t i = 0u; i < n; i++) Q[i * n + j] /= nrm;
    }
    memset(D, 0, sizeof D);
    for (uint32_t i = 0u; i < n; i++) {
        if (i + 1u < n && (i & 1u) == 0u) {
            double r = (0.35 + 0.55 * cvs_u01(rng)) * max_rho;
            double th = 0.2 + 2.5 * cvs_u01(rng);
            D[i * n + i] = r * cos(th);
            D[i * n + i + 1u] = r * sin(th);
            D[(i + 1u) * n + i] = -r * sin(th);
            D[(i + 1u) * n + i + 1u] = r * cos(th);
            i++;
        } else {
            double sgn = (cvs_sm64(rng) & 1ull) ? 1.0 : -1.0;
            D[i * n + i] = sgn * (0.25 + 0.65 * cvs_u01(rng)) * max_rho;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n; k++) s += Q[i * n + k] * D[k * n + j];
            T[i * n + j] = s;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n; k++) s += T[i * n + k] * Q[j * n + k];
            A[i * n + j] = (float)s;
        }
    }
}

static void cvs_make_spd(float *M, uint32_t n, double diag_boost, uint64_t *rng)
{
    double G[32 * 32];
    for (uint32_t i = 0u; i < n * n; i++) G[i] = (cvs_u01(rng) - 0.5) * 0.6;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double s = (i == j) ? diag_boost : 0.0;
            for (uint32_t k = 0u; k < n; k++) s += G[k * n + i] * G[k * n + j];
            M[i * n + j] = (float)s;
        }
    }
}

static int cvs_all_finite(const float *x, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

// Pure-double Cholesky solve A * X = B (A: m x m SPD, B/X: m x nrhs)
static int cvs_chol_solve_d(const double *A, const double *B, double *X,
                            uint32_t m, uint32_t nrhs)
{
    double L[32 * 32];
    memset(L, 0, (size_t)m * m * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[i * m + j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i * m + k] * L[j * m + k];
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return 0;
                L[i * m + j] = sqrt(s);
            } else {
                L[i * m + j] = s / L[j * m + j];
            }
        }
    }
    for (uint32_t c = 0u; c < nrhs; c++) {
        double y[32];
        for (uint32_t i = 0u; i < m; i++) {
            double s = B[i * nrhs + c];
            for (uint32_t k = 0u; k < i; k++) s -= L[i * m + k] * y[k];
            y[i] = s / L[i * m + i];
        }
        for (int i = (int)m - 1; i >= 0; i--) {
            double s = y[i];
            for (uint32_t k = (uint32_t)i + 1u; k < m; k++) {
                s -= L[k * m + (uint32_t)i] * X[k * nrhs + c];
            }
            X[(uint32_t)i * nrhs + c] = s / L[(uint32_t)i * m + (uint32_t)i];
        }
    }
    return 1;
}

// Scalar float32 small-matrix helpers for zero-malloc gcd.10c baselines
static void cvs_gemm_nn_f(uint32_t M, uint32_t N, uint32_t K, const float *A,
                          uint32_t lda, const float *B, uint32_t ldb, float *C,
                          uint32_t ldc)
{
    for (uint32_t i = 0u; i < M; i++) {
        float *ci = C + (size_t)i * ldc;
        const float *ai = A + (size_t)i * lda;
        for (uint32_t j = 0u; j < N; j++) ci[j] = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float aik = ai[k];
            const float *bk = B + (size_t)k * ldb;
            for (uint32_t j = 0u; j < N; j++) ci[j] += aik * bk[j];
        }
    }
}

static void cvs_gemm_nt_f(uint32_t M, uint32_t N, uint32_t K, const float *A,
                          uint32_t lda, const float *B, uint32_t ldb, float *C,
                          uint32_t ldc)
{
    for (uint32_t i = 0u; i < M; i++) {
        const float *ai = A + (size_t)i * lda;
        float *ci = C + (size_t)i * ldc;
        for (uint32_t j = 0u; j < N; j++) {
            const float *bj = B + (size_t)j * ldb;
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) s += ai[k] * bj[k];
            ci[j] = s;
        }
    }
}

static void cvs_gemm_tn_f(uint32_t M, uint32_t N, uint32_t K, const float *A,
                          uint32_t lda, const float *B, uint32_t ldb, float *C,
                          uint32_t ldc)
{
    for (uint32_t i = 0u; i < M; i++) {
        float *ci = C + (size_t)i * ldc;
        for (uint32_t j = 0u; j < N; j++) ci[j] = 0.0f;
    }
    for (uint32_t k = 0u; k < K; k++) {
        const float *ak = A + (size_t)k * lda;
        const float *bk = B + (size_t)k * ldb;
        for (uint32_t i = 0u; i < M; i++) {
            float aki = ak[i];
            float *ci = C + (size_t)i * ldc;
            for (uint32_t j = 0u; j < N; j++) ci[j] += aki * bk[j];
        }
    }
}

static int cvs_chol_f(const float *A, float *L, uint32_t n)
{
    memset(L, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float s = A[i * n + j];
            for (uint32_t k = 0u; k < j; k++) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!(s > 0.0f) || !isfinite(s)) return 0;
                L[i * n + j] = sqrtf(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return 1;
}

static void cvs_chol_solve_f(const float *L, const float *B, float *X,
                             uint32_t n, uint32_t nrhs)
{
    for (uint32_t c = 0u; c < nrhs; c++) {
        float y[32];
        for (uint32_t i = 0u; i < n; i++) {
            float s = B[i * nrhs + c];
            for (uint32_t k = 0u; k < i; k++) s -= L[i * n + k] * y[k];
            y[i] = s / L[i * n + i];
        }
        for (int i = (int)n - 1; i >= 0; i--) {
            float s = y[i];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                s -= L[k * n + (uint32_t)i] * X[k * nrhs + c];
            }
            X[(uint32_t)i * nrhs + c] = s / L[(uint32_t)i * n + (uint32_t)i];
        }
    }
}

static int cvs_lu_solve_f(const float *A_in, const float *B_in, float *X,
                          uint32_t n, uint32_t nrhs)
{
    float LU[32 * 32];
    uint32_t piv[32];
    memcpy(LU, A_in, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        float best = fabsf(LU[k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            float v = fabsf(LU[i * n + k]);
            if (v > best) { best = v; p = i; }
        }
        if (!(best > 1e-12f)) return 0;
        if (p != k) {
            uint32_t tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
            for (uint32_t j = 0u; j < n; j++) {
                float tv = LU[k * n + j]; LU[k * n + j] = LU[p * n + j]; LU[p * n + j] = tv;
            }
        }
        float diag = LU[k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            float mult = LU[i * n + k] / diag;
            LU[i * n + k] = mult;
            for (uint32_t j = k + 1u; j < n; j++) LU[i * n + j] -= mult * LU[k * n + j];
        }
    }
    for (uint32_t c = 0u; c < nrhs; c++) {
        float y[32];
        for (uint32_t i = 0u; i < n; i++) {
            float s = B_in[piv[i] * nrhs + c];
            for (uint32_t k = 0u; k < i; k++) s -= LU[i * n + k] * y[k];
            y[i] = s;
        }
        for (int i = (int)n - 1; i >= 0; i--) {
            float s = y[i];
            for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
                s -= LU[(uint32_t)i * n + k] * X[k * nrhs + c];
            }
            X[(uint32_t)i * nrhs + c] = s / LU[(uint32_t)i * n + (uint32_t)i];
        }
    }
    return 1;
}

static void cvs_sym_f(float *M, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            float v = 0.5f * (M[i * n + j] + M[j * n + i]);
            M[i * n + j] = v;
            M[j * n + i] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Op Benchmark States & Baseline Implementations (Zero-Malloc Timed)
// ---------------------------------------------------------------------------

typedef struct cvs_riccati_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, n, m;
    bm_ctrl_riccati_params params;
    id<MTLBuffer> A_o, B_o, Q_o, R_o, P_o, K_o;
    id<MTLBuffer> A_b, B_b, Q_b, R_b, P_b, K_b;
    cvs_mps_bundle mps;
    cvs_mps_args mps_a;
    int has_mps;
} cvs_riccati_state;

typedef struct cvs_lyap_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, n;
    bm_ctrl_lyap_params params;
    id<MTLBuffer> A_o, Q_o, X_o;
    id<MTLBuffer> A_b, Q_b, X_b;
    cvs_mps_bundle mps;
    cvs_mps_args mps_a;
    int has_mps;
} cvs_lyap_state;

typedef struct cvs_mpc_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, T, n, m;
    bm_ctrl_mpc_params params;
    id<MTLBuffer> A_o, B_o, c_o, Q_o, R_o, Qf_o, q_o, r_o, qf_o, x0_o;
    id<MTLBuffer> xmin_o, xmax_o, umin_o, umax_o, X_o, U_o;
    id<MTLBuffer> A_b, B_b, c_b, Q_b, R_b, Qf_b, q_b, r_b, qf_b, x0_b;
    id<MTLBuffer> xmin_b, xmax_b, umin_b, umax_b, X_b, U_b;
    float *ref_U;
    float *ws_threads; // preallocated zero-malloc per-thread scratch
    size_t ws_per_thread;
} cvs_mpc_state;

typedef struct cvs_balred_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, n, p, q, r;
    bm_ctrl_balred_params params;
    id<MTLBuffer> A_o, B_o, C_o, Ar_o, Br_o, Cr_o, hsv_o;
    id<MTLBuffer> A_b, B_b, C_b, Ar_b, Br_b, Cr_b, hsv_b;
    float *ref_hsv;
    float *lap_work;
    __LAPACK_int *lap_iwork;
    __LAPACK_int lap_lwork;
} cvs_balred_state;

typedef struct cvs_zono_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, T, n, m, g0, gu, gw, mg, nh;
    bm_ctrl_zonotope_params params;
    id<MTLBuffer> A_o, B_o, c0_o, G0_o, Gu_o, Gw_o, H_o, h_o;
    id<MTLBuffer> co_o, Go_o, marg_o, safe_o;
    id<MTLBuffer> A_b, B_b, c0_b, G0_b, Gu_b, Gw_b, H_b, h_b;
    id<MTLBuffer> co_b, Go_b, marg_b, safe_b;
    float *ref_c, *ref_marg;
    uint32_t *ref_safe;
    float *ws_threads;
    size_t ws_per_thread;
    cvs_mps_bundle mps;
    cvs_mps_args mps_a;
    int has_mps;
} cvs_zono_state;

typedef struct cvs_mppi_state {
    bm_gpu_ctrl *ctx;
    uint32_t B, K, T, n, m, n_obs;
    bm_ctrl_mppi_params params;
    id<MTLBuffer> A_o, B_o, Q_o, R_o, x0_o, obs_o, U_o, X_o, cost_o;
    id<MTLBuffer> A_b, B_b, Q_b, R_b, x0_b, obs_b, U_b, X_b, cost_b;
    float *ref_U, *ref_cost;
    float *ws_threads;
    size_t ws_per_thread;
} cvs_mppi_state;

typedef struct cvs_state {
    cvs_kind kind;
    cvs_cand best_cand;
    int has_riccati, has_lyap, has_mpc, has_balred, has_zono, has_mppi;
    cvs_riccati_state ric;
    cvs_lyap_state lyap;
    cvs_mpc_state mpc;
    cvs_balred_state bal;
    cvs_zono_state zono;
    cvs_mppi_state mppi;
} cvs_state;

static void cvs_ric_free(cvs_riccati_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->B_o = s->Q_o = s->R_o = s->P_o = s->K_o = nil;
    s->A_b = s->B_b = s->Q_b = s->R_b = s->P_b = s->K_b = nil;
    cvs_mps_bundle_clear(&s->mps);
    cvs_mps_args_clear(&s->mps_a);
}

static void cvs_lyap_free(cvs_lyap_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->Q_o = s->X_o = nil;
    s->A_b = s->Q_b = s->X_b = nil;
    cvs_mps_bundle_clear(&s->mps);
    cvs_mps_args_clear(&s->mps_a);
}

static void cvs_mpc_free(cvs_mpc_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->B_o = s->c_o = s->Q_o = s->R_o = s->Qf_o = nil;
    s->q_o = s->r_o = s->qf_o = s->x0_o = s->xmin_o = s->xmax_o = nil;
    s->umin_o = s->umax_o = s->X_o = s->U_o = nil;
    s->A_b = s->B_b = s->c_b = s->Q_b = s->R_b = s->Qf_b = nil;
    s->q_b = s->r_b = s->qf_b = s->x0_b = s->xmin_b = s->xmax_b = nil;
    s->umin_b = s->umax_b = s->X_b = s->U_b = nil;
    free(s->ref_U); s->ref_U = NULL;
    free(s->ws_threads); s->ws_threads = NULL;
}

static void cvs_bal_free(cvs_balred_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->B_o = s->C_o = s->Ar_o = s->Br_o = s->Cr_o = s->hsv_o = nil;
    s->A_b = s->B_b = s->C_b = s->Ar_b = s->Br_b = s->Cr_b = s->hsv_b = nil;
    free(s->ref_hsv); s->ref_hsv = NULL;
    free(s->lap_work); s->lap_work = NULL;
    free(s->lap_iwork); s->lap_iwork = NULL;
}

static void cvs_zono_free(cvs_zono_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->B_o = s->c0_o = s->G0_o = s->Gu_o = s->Gw_o = s->H_o = s->h_o = nil;
    s->co_o = s->Go_o = s->marg_o = s->safe_o = nil;
    s->A_b = s->B_b = s->c0_b = s->G0_b = s->Gu_b = s->Gw_b = s->H_b = s->h_b = nil;
    s->co_b = s->Go_b = s->marg_b = s->safe_b = nil;
    free(s->ref_c); s->ref_c = NULL;
    free(s->ref_marg); s->ref_marg = NULL;
    free(s->ref_safe); s->ref_safe = NULL;
    free(s->ws_threads); s->ws_threads = NULL;
    cvs_mps_bundle_clear(&s->mps);
    cvs_mps_args_clear(&s->mps_a);
}

static void cvs_mppi_free(cvs_mppi_state *s)
{
    bm_gpu_ctrl_free(s->ctx); s->ctx = NULL;
    s->A_o = s->B_o = s->Q_o = s->R_o = s->x0_o = s->obs_o = nil;
    s->U_o = s->X_o = s->cost_o = nil;
    s->A_b = s->B_b = s->Q_b = s->R_b = s->x0_b = s->obs_b = nil;
    s->U_b = s->X_b = s->cost_b = nil;
    free(s->ref_U); s->ref_U = NULL;
    free(s->ref_cost); s->ref_cost = NULL;
    free(s->ws_threads); s->ws_threads = NULL;
}

static void cvs_release(void *vstate)
{
    cvs_state *s = (cvs_state *)vstate;
    if (s == NULL) return;
    if (s->has_riccati) cvs_ric_free(&s->ric);
    if (s->has_lyap) cvs_lyap_free(&s->lyap);
    if (s->has_mpc) cvs_mpc_free(&s->mpc);
    if (s->has_balred) cvs_bal_free(&s->bal);
    if (s->has_zono) cvs_zono_free(&s->zono);
    if (s->has_mppi) cvs_mppi_free(&s->mppi);
    free(s);
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Batched DARE Riccati (MPSGraph, Accelerate+LAPACK, GCD)
// ---------------------------------------------------------------------------

static int cvs_build_mps_riccati(cvs_riccati_state *r)
{
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *shA = @[@(r->B), @(r->n), @(r->n)];
        NSArray<NSNumber *> *shB = @[@(r->B), @(r->n), @(r->m)];
        NSArray<NSNumber *> *shR = @[@(r->B), @(r->m), @(r->m)];
        NSArray<NSNumber *> *shK = @[@(r->B), @(r->m), @(r->n)];

        MPSGraphTensor *tA = [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *tB = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *tQ = [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor *tR = [g placeholderWithShape:shR dataType:MPSDataTypeFloat32 name:@"R"];

        // Constant identity I_n of shape [1, n, n]
        float *eye_n = (float *)calloc((size_t)r->n * r->n, sizeof(float));
        if (eye_n == NULL) return 0;
        for (uint32_t i = 0u; i < r->n; i++) eye_n[i * r->n + i] = 1.0f;
        NSData *eyeData = [NSData dataWithBytes:eye_n length:(size_t)r->n * r->n * 4u];
        free(eye_n);
        MPSGraphTensor *tI = [g constantWithData:eyeData
                                           shape:@[@1, @(r->n), @(r->n)]
                                        dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tHalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *tBT = [g transposeTensor:tB dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *tRinv = [g inverseOfTensor:tR name:nil];
        MPSGraphTensor *tBRinv = [g matrixMultiplicationWithPrimaryTensor:tB
                                                          secondaryTensor:tRinv name:nil];
        MPSGraphTensor *Gk = [g matrixMultiplicationWithPrimaryTensor:tBRinv
                                                      secondaryTensor:tBT name:nil];
        MPSGraphTensor *Ak = tA;
        MPSGraphTensor *Hk = tQ;

        // 10 quadratic-convergence SDA doubling steps (2^10 = 1024 effective steps)
        for (int it = 0; it < 10; it++) {
            MPSGraphTensor *GH = [g matrixMultiplicationWithPrimaryTensor:Gk
                                                          secondaryTensor:Hk name:nil];
            MPSGraphTensor *M = [g additionWithPrimaryTensor:tI secondaryTensor:GH name:nil];
            MPSGraphTensor *Minv = [g inverseOfTensor:M name:nil];
            MPSGraphTensor *W = [g matrixMultiplicationWithPrimaryTensor:Minv
                                                         secondaryTensor:Ak name:nil];
            MPSGraphTensor *Z = [g matrixMultiplicationWithPrimaryTensor:Minv
                                                         secondaryTensor:Gk name:nil];
            MPSGraphTensor *AkT = [g transposeTensor:Ak dimension:1 withDimension:2 name:nil];
            MPSGraphTensor *HW = [g matrixMultiplicationWithPrimaryTensor:Hk
                                                          secondaryTensor:W name:nil];
            MPSGraphTensor *dH = [g matrixMultiplicationWithPrimaryTensor:AkT
                                                          secondaryTensor:HW name:nil];
            Hk = [g additionWithPrimaryTensor:Hk secondaryTensor:dH name:nil];
            MPSGraphTensor *HkT = [g transposeTensor:Hk dimension:1 withDimension:2 name:nil];
            Hk = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:Hk secondaryTensor:HkT name:nil]
                                    secondaryTensor:tHalf name:nil];
            MPSGraphTensor *AZ = [g matrixMultiplicationWithPrimaryTensor:Ak
                                                          secondaryTensor:Z name:nil];
            MPSGraphTensor *dG = [g matrixMultiplicationWithPrimaryTensor:AZ
                                                          secondaryTensor:AkT name:nil];
            Gk = [g additionWithPrimaryTensor:Gk secondaryTensor:dG name:nil];
            MPSGraphTensor *GkT = [g transposeTensor:Gk dimension:1 withDimension:2 name:nil];
            Gk = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:Gk secondaryTensor:GkT name:nil]
                                    secondaryTensor:tHalf name:nil];
            Ak = [g matrixMultiplicationWithPrimaryTensor:Ak secondaryTensor:W name:nil];
        }

        // Optimal LQR gain K = (R + B^T P B)^{-1} B^T P A
        MPSGraphTensor *PB = [g matrixMultiplicationWithPrimaryTensor:Hk secondaryTensor:tB name:nil];
        MPSGraphTensor *BTPB = [g matrixMultiplicationWithPrimaryTensor:tBT secondaryTensor:PB name:nil];
        MPSGraphTensor *S = [g additionWithPrimaryTensor:tR secondaryTensor:BTPB name:nil];
        MPSGraphTensor *Sinv = [g inverseOfTensor:S name:nil];
        MPSGraphTensor *BTPA = [g matrixMultiplicationWithPrimaryTensor:[g transposeTensor:PB dimension:1 withDimension:2 name:nil]
                                                        secondaryTensor:tA name:nil];
        MPSGraphTensor *tK = [g matrixMultiplicationWithPrimaryTensor:Sinv secondaryTensor:BTPA name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[tA, tB, tQ, tR];
        NSArray<MPSGraphShapedType *> *ft = @[
            [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shR dataType:MPSDataTypeFloat32],
        ];
        if (!cvs_bundle_compile(&r->mps, g, feeds, ft, @[Hk, tK])) return 0;
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->A_b shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->B_b shape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->Q_b shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->R_b shape:shR dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->P_b shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:r->K_b shape:shK dataType:MPSDataTypeFloat32],
        ];
        return cvs_args_bind(&r->mps_a, &r->mps, ftd, ttd);
    }
}

static bm_status cvs_run_riccati_cpu(const cvs_riccati_state *r, int use_acc)
{
    const uint32_t B = r->B, n = r->n, m = r->m;
    const uint32_t nn = n * n, nm = n * m, mm = m * m;
    const float *A_all = (const float *)r->A_b.contents;
    const float *B_all = (const float *)r->B_b.contents;
    const float *Q_all = (const float *)r->Q_b.contents;
    const float *R_all = (const float *)r->R_b.contents;
    float *P_all = (float *)r->P_b.contents;
    float *K_all = (float *)r->K_b.contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float Ak[32*32], Gk[32*32], Hk[32*32], M[32*32], W[32*32], Z[32*32];
        float T1[32*32], T2[32*32], LR[16*16], Y[16*32], S[16*16], PB[32*16];
        __LAPACK_int ipiv[32];
        for (uint32_t b = b0; b < b1; b++) {
            const float *A = A_all + (size_t)b * nn;
            const float *Bm = B_all + (size_t)b * nm;
            const float *Q = Q_all + (size_t)b * nn;
            const float *R = R_all + (size_t)b * mm;
            float *P = P_all + (size_t)b * nn;
            float *K = K_all + (size_t)b * nm;

            memcpy(Ak, A, (size_t)nn * 4u);
            memcpy(Hk, Q, (size_t)nn * 4u);
            if (use_acc) {
                memcpy(LR, R, (size_t)mm * 4u);
                __LAPACK_int mi = (__LAPACK_int)m, ni = (__LAPACK_int)n, info = 0;
                spotrf_("U", &mi, LR, &mi, &info);
                // Solve R * Y = B^T -> Y col-major is row-major B^T? B row-major (n x m) IS col-major (m x n) = B^T!
                memcpy(Y, Bm, (size_t)nm * 4u);
                spotrs_("U", &mi, &ni, LR, &mi, Y, &mi, &info);
                // G0 = B * (R^{-1} B^T): B (n x m), Y is col-major (m x n) = row-major (n x m) B * R^{-1}!
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)n, (int)n, (int)m, 1.0f, Bm, (int)m, Y, (int)m, 0.0f, Gk, (int)n);
            } else {
                cvs_chol_f(R, LR, m);
                for (uint32_t r0 = 0u; r0 < m; r0++)
                    for (uint32_t c0 = 0u; c0 < n; c0++) T1[r0 * n + c0] = Bm[c0 * m + r0];
                cvs_chol_solve_f(LR, T1, Y, m, n);
                cvs_gemm_nn_f(n, n, m, Bm, m, Y, n, Gk, n);
            }
            cvs_sym_f(Gk, n);

            for (uint32_t it = 0u; it < 20u; it++) {
                float an = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) an += Ak[i] * Ak[i];
                if (sqrtf(an) <= 1.0e-7f) break;
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Gk, (int)n, Hk, (int)n, 0.0f, M, (int)n);
                    for (uint32_t i = 0u; i < n; i++) M[i * n + i] += 1.0f;
                    // Row-major M is col-major M^T; factor M^T then solve M*W = Ak via col-major transpose
                    __LAPACK_int ni = (__LAPACK_int)n, info = 0;
                    sgetrf_(&ni, &ni, M, &ni, ipiv, &info);
                    for (uint32_t r0 = 0u; r0 < n; r0++)
                        for (uint32_t c0 = 0u; c0 < n; c0++) {
                            W[c0 * n + r0] = Ak[r0 * n + c0];
                            Z[c0 * n + r0] = Gk[r0 * n + c0];
                        }
                    sgetrs_("T", &ni, &ni, M, &ni, ipiv, W, &ni, &info);
                    sgetrs_("T", &ni, &ni, M, &ni, ipiv, Z, &ni, &info);
                    for (uint32_t r0 = 0u; r0 < n; r0++)
                        for (uint32_t c0 = 0u; c0 < n; c0++) {
                            T1[r0 * n + c0] = W[c0 * n + r0];
                            T2[r0 * n + c0] = Z[c0 * n + r0];
                        }
                    memcpy(W, T1, (size_t)nn * 4u);
                    memcpy(Z, T2, (size_t)nn * 4u);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Hk, (int)n, W, (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, T1, (int)n, 0.0f, T2, (int)n);
                } else {
                    cvs_gemm_nn_f(n, n, n, Gk, n, Hk, n, M, n);
                    for (uint32_t i = 0u; i < n; i++) M[i * n + i] += 1.0f;
                    cvs_lu_solve_f(M, Ak, W, n, n);
                    cvs_lu_solve_f(M, Gk, Z, n, n);
                    cvs_gemm_nn_f(n, n, n, Hk, n, W, n, T1, n);
                    cvs_gemm_tn_f(n, n, n, Ak, n, T1, n, T2, n);
                }
                float diff = 0.0f, hn = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) {
                    float d = T2[i];
                    Hk[i] += d;
                    if (fabsf(d) > diff) diff = fabsf(d);
                    if (fabsf(Hk[i]) > hn) hn = fabsf(Hk[i]);
                }
                cvs_sym_f(Hk, n);
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Z, (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)n, (int)n, (int)n, 1.0f, T1, (int)n, Ak, (int)n, 1.0f, Gk, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, W, (int)n, 0.0f, T1, (int)n);
                } else {
                    cvs_gemm_nn_f(n, n, n, Ak, n, Z, n, T1, n);
                    cvs_gemm_nt_f(n, n, n, T1, n, Ak, n, T2, n);
                    for (uint32_t i = 0u; i < nn; i++) Gk[i] += T2[i];
                    cvs_gemm_nn_f(n, n, n, Ak, n, W, n, T1, n);
                }
                cvs_sym_f(Gk, n);
                memcpy(Ak, T1, (size_t)nn * 4u);
                if (diff <= 1.0e-6f * (hn + 1.0e-12f)) break;
            }
            memcpy(P, Hk, (size_t)nn * 4u);
            if (use_acc) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)n, (int)m, (int)n, 1.0f, P, (int)n, Bm, (int)m, 0.0f, PB, (int)m);
                memcpy(S, R, (size_t)mm * 4u);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            (int)m, (int)m, (int)n, 1.0f, Bm, (int)m, PB, (int)m, 1.0f, S, (int)m);
                cvs_sym_f(S, m);
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            (int)m, (int)n, (int)n, 1.0f, PB, (int)m, A, (int)n, 0.0f, T1, (int)n);
                __LAPACK_int mi = (__LAPACK_int)m, ni = (__LAPACK_int)n, info = 0;
                spotrf_("U", &mi, S, &mi, &info);
                for (uint32_t r0 = 0u; r0 < m; r0++)
                    for (uint32_t c0 = 0u; c0 < n; c0++) Y[c0 * m + r0] = T1[r0 * n + c0];
                spotrs_("U", &mi, &ni, S, &mi, Y, &mi, &info);
                for (uint32_t r0 = 0u; r0 < m; r0++)
                    for (uint32_t c0 = 0u; c0 < n; c0++) K[r0 * n + c0] = Y[c0 * m + r0];
            } else {
                cvs_gemm_nn_f(n, m, n, P, n, Bm, m, PB, m);
                cvs_gemm_tn_f(m, m, n, Bm, m, PB, m, S, m);
                for (uint32_t i = 0u; i < mm; i++) S[i] += R[i];
                cvs_sym_f(S, m);
                cvs_chol_f(S, LR, m);
                cvs_gemm_tn_f(m, n, n, PB, m, A, n, T1, n);
                cvs_chol_solve_f(LR, T1, K, m, n);
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Batched Discrete Lyapunov (MPSGraph, Accelerate, GCD)
// ---------------------------------------------------------------------------

static int cvs_build_mps_lyap(cvs_lyap_state *l)
{
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh = @[@(l->B), @(l->n), @(l->n)];
        MPSGraphTensor *tA = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *tQ = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"Q"];
        MPSGraphTensor *Ak = tA, *Xk = tQ;
        for (int it = 0; it < 10; it++) {
            MPSGraphTensor *AX = [g matrixMultiplicationWithPrimaryTensor:Ak secondaryTensor:Xk name:nil];
            MPSGraphTensor *AkT = [g transposeTensor:Ak dimension:1 withDimension:2 name:nil];
            MPSGraphTensor *dX = [g matrixMultiplicationWithPrimaryTensor:AX secondaryTensor:AkT name:nil];
            Xk = [g additionWithPrimaryTensor:Xk secondaryTensor:dX name:nil];
            Ak = [g matrixMultiplicationWithPrimaryTensor:Ak secondaryTensor:Ak name:nil];
        }
        NSArray<MPSGraphTensor *> *feeds = @[tA, tQ];
        NSArray<MPSGraphShapedType *> *ft = @[
            [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        ];
        if (!cvs_bundle_compile(&l->mps, g, feeds, ft, @[Xk])) return 0;
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:l->A_b shape:sh dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:l->Q_b shape:sh dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:l->X_b shape:sh dataType:MPSDataTypeFloat32],
        ];
        return cvs_args_bind(&l->mps_a, &l->mps, ftd, ttd);
    }
}

static bm_status cvs_run_lyap_cpu(const cvs_lyap_state *l, int use_acc)
{
    const uint32_t B = l->B, n = l->n, nn = n * n;
    const float *A_all = (const float *)l->A_b.contents;
    const float *Q_all = (const float *)l->Q_b.contents;
    float *X_all = (float *)l->X_b.contents;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float Ak[32*32], Xk[32*32], T1[32*32], T2[32*32];
        for (uint32_t b = b0; b < b1; b++) {
            memcpy(Ak, A_all + (size_t)b * nn, (size_t)nn * 4u);
            memcpy(Xk, Q_all + (size_t)b * nn, (size_t)nn * 4u);
            for (uint32_t it = 0u; it < 20u; it++) {
                float an = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) an += Ak[i] * Ak[i];
                if (sqrtf(an) <= 1.0e-7f) break;
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Xk, (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                (int)n, (int)n, (int)n, 1.0f, T1, (int)n, Ak, (int)n, 0.0f, T2, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Ak, (int)n, 0.0f, T1, (int)n);
                } else {
                    cvs_gemm_nn_f(n, n, n, Ak, n, Xk, n, T1, n);
                    cvs_gemm_nt_f(n, n, n, T1, n, Ak, n, T2, n);
                    cvs_gemm_nn_f(n, n, n, Ak, n, Ak, n, T1, n);
                }
                float diff = 0.0f, xn = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) {
                    Xk[i] += T2[i];
                    if (fabsf(T2[i]) > diff) diff = fabsf(T2[i]);
                    if (fabsf(Xk[i]) > xn) xn = fabsf(Xk[i]);
                }
                memcpy(Ak, T1, (size_t)nn * 4u);
                if (diff <= 1.0e-6f * (xn + 1.0e-12f)) break;
            }
            memcpy(X_all + (size_t)b * nn, Xk, (size_t)nn * 4u);
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Stage-Wise Riccati-ADMM MPC (Accelerate & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static bm_status cvs_run_mpc_cpu(const cvs_mpc_state *mp, int use_acc)
{
    const uint32_t B = mp->B, T = mp->T, n = mp->n, m = mp->m;
    const uint32_t nn = n * n, nm = n * m, mm = m * m;
    const uint32_t tn = T * n, tm = T * m, xsz = (T + 1u) * n;
    const float alpha = mp->params.alpha, eps_abs = mp->params.eps_abs, eps_rel = mp->params.eps_rel;
    const uint32_t max_it = mp->params.max_iters;
    const float *A_all = (const float *)mp->A_b.contents;
    const float *B_all = (const float *)mp->B_b.contents;
    const float *c_all = (const float *)mp->c_b.contents;
    const float *Q_all = (const float *)mp->Q_b.contents;
    const float *R_all = (const float *)mp->R_b.contents;
    const float *Qf_all = (const float *)mp->Qf_b.contents;
    const float *q_all = (const float *)mp->q_b.contents;
    const float *r_all = (const float *)mp->r_b.contents;
    const float *qf_all = (const float *)mp->qf_b.contents;
    const float *x0_all = (const float *)mp->x0_b.contents;
    const float *xmin_all = (const float *)mp->xmin_b.contents;
    const float *xmax_all = (const float *)mp->xmax_b.contents;
    const float *umin_all = (const float *)mp->umin_b.contents;
    const float *umax_all = (const float *)mp->umax_b.contents;
    float *X_all = (float *)mp->X_b.contents;
    float *U_all = (float *)mp->U_b.contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = mp->ws_threads + tid * mp->ws_per_thread;
        float *K_all = ws;
        float *L_all = K_all + (size_t)T * nm;
        float *Pc_all = L_all + (size_t)T * mm;
        float *d_all = Pc_all + tn;
        float *zx = d_all + tm;
        float *yx = zx + xsz;
        float *zu = yx + xsz;
        float *yu = zu + tm;
        float P[32*32], PA[32*32], PB[32*16], Sk[16*16], Mk[16*32], T1[32*32];
        float pk[32], pnext[32], vk[32], wk[16];

        for (uint32_t b = b0; b < b1; b++) {
            const float *A = A_all + (size_t)b * nn;
            const float *Bm = B_all + (size_t)b * nm;
            const float *c = c_all + (size_t)b * tn;
            const float *Q = Q_all + (size_t)b * nn;
            const float *R = R_all + (size_t)b * mm;
            const float *Qf = Qf_all + (size_t)b * nn;
            const float *qv = q_all + (size_t)b * tn;
            const float *rv = r_all + (size_t)b * tm;
            const float *qfv = qf_all + (size_t)b * n;
            const float *x0 = x0_all + (size_t)b * n;
            const float *xmin = xmin_all + (size_t)b * n;
            const float *xmax = xmax_all + (size_t)b * n;
            const float *umin = umin_all + (size_t)b * m;
            const float *umax = umax_all + (size_t)b * m;
            float *Xo = X_all + (size_t)b * xsz;
            float *Uo = U_all + (size_t)b * tm;

            float sQ = 0.0f, sR = 0.0f;
            for (uint32_t i = 0u; i < nn; i++) if (fabsf(Q[i]) > sQ) sQ = fabsf(Q[i]);
            for (uint32_t i = 0u; i < mm; i++) if (fabsf(R[i]) > sR) sR = fabsf(R[i]);
            float rho = sQ > 0.0f ? sqrtf(sQ * sR) : sR;
            if (rho < 1e-2f) rho = 1e-2f;
            if (rho > 1e3f) rho = 1e3f;

            // Backward Riccati factorization (once per solve)
            memcpy(P, Qf, (size_t)nn * 4u);
            for (uint32_t i = 0u; i < n; i++) P[i * n + i] += rho;
            for (int k = (int)T - 1; k >= 0; k--) {
                uint32_t ku = (uint32_t)k;
                float *Pck = Pc_all + (size_t)ku * n;
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < n; l++) s += P[i * n + l] * c[ku * n + l];
                    Pck[i] = s;
                }
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)m, (int)n, 1.0f, P, (int)n, Bm, (int)m, 0.0f, PB, (int)m);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, P, (int)n, A, (int)n, 0.0f, PA, (int)n);
                    memcpy(Sk, R, (size_t)mm * 4u);
                    for (uint32_t i = 0u; i < m; i++) Sk[i * m + i] += rho;
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)m, (int)m, (int)n, 1.0f, Bm, (int)m, PB, (int)m, 1.0f, Sk, (int)m);
                    cvs_sym_f(Sk, m);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)m, (int)n, (int)n, 1.0f, Bm, (int)m, PA, (int)n, 0.0f, Mk, (int)n);
                } else {
                    cvs_gemm_nn_f(n, m, n, P, n, Bm, m, PB, m);
                    cvs_gemm_nn_f(n, n, n, P, n, A, n, PA, n);
                    cvs_gemm_tn_f(m, m, n, Bm, m, PB, m, Sk, m);
                    for (uint32_t i = 0u; i < mm; i++) Sk[i] += R[i];
                    for (uint32_t i = 0u; i < m; i++) Sk[i * m + i] += rho;
                    cvs_sym_f(Sk, m);
                    cvs_gemm_tn_f(m, n, n, Bm, m, PA, n, Mk, n);
                }
                float *Lk = L_all + (size_t)ku * mm;
                float *Kk = K_all + (size_t)ku * nm;
                cvs_chol_f(Sk, Lk, m);
                cvs_chol_solve_f(Lk, Mk, Kk, m, n);
                if (use_acc) {
                    memcpy(P, Q, (size_t)nn * 4u);
                    if (k > 0) for (uint32_t i = 0u; i < n; i++) P[i * n + i] += rho;
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)n, (int)n, (int)n, 1.0f, A, (int)n, PA, (int)n, 1.0f, P, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                (int)n, (int)n, (int)m, -1.0f, Mk, (int)n, Kk, (int)n, 1.0f, P, (int)n);
                } else {
                    cvs_gemm_tn_f(n, n, n, A, n, PA, n, P, n);
                    cvs_gemm_tn_f(n, n, m, Mk, n, Kk, n, T1, n);
                    for (uint32_t i = 0u; i < nn; i++) P[i] += Q[i] - T1[i];
                    if (k > 0) for (uint32_t i = 0u; i < n; i++) P[i * n + i] += rho;
                }
                cvs_sym_f(P, n);
            }

            memset(zx, 0, (size_t)xsz * 4u);
            memset(yx, 0, (size_t)xsz * 4u);
            memset(zu, 0, (size_t)tm * 4u);
            memset(yu, 0, (size_t)tm * 4u);

            for (uint32_t it = 0u; it < max_it; it++) {
                for (uint32_t i = 0u; i < n; i++) {
                    pnext[i] = qfv[i] - rho * (zx[T * n + i] - yx[T * n + i]);
                }
                for (int k = (int)T - 1; k >= 0; k--) {
                    uint32_t ku = (uint32_t)k;
                    const float *Pck = Pc_all + (size_t)ku * n;
                    const float *Lk = L_all + (size_t)ku * mm;
                    const float *Kk = K_all + (size_t)ku * nm;
                    float *dk = d_all + (size_t)ku * m;
                    for (uint32_t i = 0u; i < n; i++) vk[i] = pnext[i] + Pck[i];
                    for (uint32_t j = 0u; j < m; j++) {
                        float s = rv[ku * m + j] - rho * (zu[ku * m + j] - yu[ku * m + j]);
                        for (uint32_t i = 0u; i < n; i++) s += Bm[i * m + j] * vk[i];
                        wk[j] = s;
                    }
                    cvs_chol_solve_f(Lk, wk, dk, m, 1u);
                    if (k > 0) {
                        for (uint32_t i = 0u; i < n; i++) {
                            float s = qv[ku * n + i] - rho * (zx[ku * n + i] - yx[ku * n + i]);
                            for (uint32_t l = 0u; l < n; l++) s += A[l * n + i] * vk[l];
                            for (uint32_t j = 0u; j < m; j++) s -= Kk[j * n + i] * wk[j];
                            pk[i] = s;
                        }
                        memcpy(pnext, pk, (size_t)n * 4u);
                    }
                }
                memcpy(Xo, x0, (size_t)n * 4u);
                for (uint32_t k = 0u; k < T; k++) {
                    const float *xk = Xo + (size_t)k * n;
                    float *uk = Uo + (size_t)k * m;
                    float *xn = Xo + (size_t)(k + 1u) * n;
                    const float *Kk = K_all + (size_t)k * nm;
                    const float *dk = d_all + (size_t)k * m;
                    for (uint32_t j = 0u; j < m; j++) {
                        float s = -dk[j];
                        for (uint32_t i = 0u; i < n; i++) s -= Kk[j * n + i] * xk[i];
                        uk[j] = s;
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        float s = c[k * n + i];
                        for (uint32_t l = 0u; l < n; l++) s += A[i * n + l] * xk[l];
                        for (uint32_t j = 0u; j < m; j++) s += Bm[i * m + j] * uk[j];
                        xn[i] = s;
                    }
                }
                float rp = 0.0f, rd = 0.0f, nx = 0.0f, nz = 0.0f, ny = 0.0f;
                for (uint32_t idx = 0u; idx < tm; idx++) {
                    uint32_t j = idx % m;
                    float uv = Uo[idx], zold = zu[idx];
                    float uhat = alpha * uv + (1.0f - alpha) * zold;
                    float znew = uhat + yu[idx];
                    if (znew < umin[j]) znew = umin[j];
                    if (znew > umax[j]) znew = umax[j];
                    float ynew = yu[idx] + uhat - znew;
                    yu[idx] = ynew; zu[idx] = znew;
                    if (fabsf(uv - znew) > rp) rp = fabsf(uv - znew);
                    if (rho * fabsf(znew - zold) > rd) rd = rho * fabsf(znew - zold);
                    if (fabsf(uv) > nx) nx = fabsf(uv);
                    if (fabsf(znew) > nz) nz = fabsf(znew);
                    if (rho * fabsf(ynew) > ny) ny = rho * fabsf(ynew);
                }
                for (uint32_t idx = n; idx < xsz; idx++) {
                    uint32_t i = idx % n;
                    float xv = Xo[idx], zold = zx[idx];
                    float xhat = alpha * xv + (1.0f - alpha) * zold;
                    float znew = xhat + yx[idx];
                    if (znew < xmin[i]) znew = xmin[i];
                    if (znew > xmax[i]) znew = xmax[i];
                    float ynew = yx[idx] + xhat - znew;
                    yx[idx] = ynew; zx[idx] = znew;
                    if (fabsf(xv - znew) > rp) rp = fabsf(xv - znew);
                    if (rho * fabsf(znew - zold) > rd) rd = rho * fabsf(znew - zold);
                    if (fabsf(xv) > nx) nx = fabsf(xv);
                    if (fabsf(znew) > nz) nz = fabsf(znew);
                    if (rho * fabsf(ynew) > ny) ny = rho * fabsf(ynew);
                }
                float nxz = nx > nz ? nx : nz;
                if (rp <= eps_abs + eps_rel * nxz && rd <= eps_abs + eps_rel * ny) break;
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: Balanced Truncation MOR (Accelerate LAPACK sgesdd_ & GCD)
// ---------------------------------------------------------------------------

static void cvs_jacobi_svd_f(const float *Z, float *U, float *sig, float *V, uint32_t n)
{
    float W[32 * 32];
    memcpy(W, Z, (size_t)n * n * 4u);
    memset(V, 0, (size_t)n * n * 4u);
    for (uint32_t i = 0u; i < n; i++) V[i * n + i] = 1.0f;
    for (uint32_t sw = 0u; sw < 20u; sw++) {
        int rot = 0;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                float gpp = 0.0f, gqq = 0.0f, gpq = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float wp = W[i * n + p], wq = W[i * n + q];
                    gpp += wp * wp; gqq += wq * wq; gpq += wp * wq;
                }
                float den = sqrtf(gpp) * sqrtf(gqq);
                if (den == 0.0f || fabsf(gpq) <= 1e-7f * den) continue;
                rot = 1;
                float tau = (gqq - gpp) / (2.0f * gpq);
                float t = tau >= 0.0f ? (1.0f / (tau + hypotf(1.0f, tau)))
                                      : (-1.0f / (-tau + hypotf(1.0f, tau)));
                float c = 1.0f / sqrtf(1.0f + t * t), s = t * c;
                for (uint32_t i = 0u; i < n; i++) {
                    float wp = W[i * n + p], wq = W[i * n + q];
                    W[i * n + p] = c * wp - s * wq;
                    W[i * n + q] = s * wp + c * wq;
                    float vp = V[i * n + p], vq = V[i * n + q];
                    V[i * n + p] = c * vp - s * vq;
                    V[i * n + q] = s * vp + c * vq;
                }
            }
        }
        if (!rot) break;
    }
    uint32_t perm[32];
    float sn[32];
    for (uint32_t j = 0u; j < n; j++) {
        float ss = 0.0f;
        for (uint32_t i = 0u; i < n; i++) ss += W[i * n + j] * W[i * n + j];
        sn[j] = sqrtf(ss); perm[j] = j;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) if (sn[perm[j]] > sn[perm[best]]) best = j;
        uint32_t t = perm[i]; perm[i] = perm[best]; perm[best] = t;
    }
    float Vtmp[32 * 32];
    memcpy(Vtmp, V, (size_t)n * n * 4u);
    for (uint32_t j = 0u; j < n; j++) {
        uint32_t src = perm[j];
        sig[j] = sn[src];
        for (uint32_t i = 0u; i < n; i++) {
            V[i * n + j] = Vtmp[i * n + src];
            U[i * n + j] = sn[src] > 0.0f ? (W[i * n + src] / sn[src]) : (i == j ? 1.0f : 0.0f);
        }
    }
}

static bm_status cvs_run_balred_cpu(const cvs_balred_state *bl, int use_lap)
{
    const uint32_t B = bl->B, n = bl->n, p = bl->p, q = bl->q, r = bl->r;
    const uint32_t nn = n * n;
    const float *A_all = (const float *)bl->A_b.contents;
    const float *B_all = (const float *)bl->B_b.contents;
    const float *C_all = (const float *)bl->C_b.contents;
    float *Ar_all = (float *)bl->Ar_b.contents;
    float *Br_all = (float *)bl->Br_b.contents;
    float *Cr_all = (float *)bl->Cr_b.contents;
    float *hsv_all = (float *)bl->hsv_b.contents;
    const __LAPACK_int lwork = bl->lap_lwork;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float Ak[32*32], Wc[32*32], Wo[32*32], Lc[32*32], Lo[32*32];
        float Z[32*32], U[32*32], V[32*32], T1[32*32], T2[32*32];
        float UrT[32*32], Vr[32*32], TL[32*32], TR[32*32], sig[32];
        float *work = bl->lap_work + tid * (size_t)lwork;
        __LAPACK_int *iwork = bl->lap_iwork + tid * (8u * 32u);

        for (uint32_t b = b0; b < b1; b++) {
            const float *A = A_all + (size_t)b * nn;
            const float *Bm = B_all + (size_t)b * n * p;
            const float *Cm = C_all + (size_t)b * q * n;
            float *Ar = Ar_all + (size_t)b * r * r;
            float *Br = Br_all + (size_t)b * r * p;
            float *Cr = Cr_all + (size_t)b * q * r;
            float *hs = hsv_all + (size_t)b * n;

            // 1. Wc via Smith doubling
            memcpy(Ak, A, (size_t)nn * 4u);
            if (use_lap) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)n, (int)n, (int)p, 1.0f, Bm, (int)p, Bm, (int)p, 0.0f, Wc, (int)n);
            } else {
                cvs_gemm_nt_f(n, n, p, Bm, p, Bm, p, Wc, n);
            }
            for (uint32_t it = 0u; it < 20u; it++) {
                float an = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) an += Ak[i] * Ak[i];
                if (sqrtf(an) <= 1e-7f) break;
                if (use_lap) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Wc, (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n, 1.0f, T1, (int)n, Ak, (int)n, 0.0f, T2, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Ak, (int)n, 0.0f, T1, (int)n);
                } else {
                    cvs_gemm_nn_f(n, n, n, Ak, n, Wc, n, T1, n);
                    cvs_gemm_nt_f(n, n, n, T1, n, Ak, n, T2, n);
                    cvs_gemm_nn_f(n, n, n, Ak, n, Ak, n, T1, n);
                }
                float df = 0.0f, wn = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) {
                    Wc[i] += T2[i];
                    if (fabsf(T2[i]) > df) df = fabsf(T2[i]);
                    if (fabsf(Wc[i]) > wn) wn = fabsf(Wc[i]);
                }
                memcpy(Ak, T1, (size_t)nn * 4u);
                if (df <= 1e-6f * (wn + 1e-12f)) break;
            }
            cvs_sym_f(Wc, n);

            // 2. Wo via Smith doubling on A^T
            for (uint32_t i = 0u; i < n; i++)
                for (uint32_t j = 0u; j < n; j++) Ak[i * n + j] = A[j * n + i];
            if (use_lap) {
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            (int)n, (int)n, (int)q, 1.0f, Cm, (int)n, Cm, (int)n, 0.0f, Wo, (int)n);
            } else {
                cvs_gemm_tn_f(n, n, q, Cm, n, Cm, n, Wo, n);
            }
            for (uint32_t it = 0u; it < 20u; it++) {
                float an = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) an += Ak[i] * Ak[i];
                if (sqrtf(an) <= 1e-7f) break;
                if (use_lap) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Wo, (int)n, 0.0f, T1, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)n, (int)n, 1.0f, T1, (int)n, Ak, (int)n, 0.0f, T2, (int)n);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)n, (int)n, 1.0f, Ak, (int)n, Ak, (int)n, 0.0f, T1, (int)n);
                } else {
                    cvs_gemm_nn_f(n, n, n, Ak, n, Wo, n, T1, n);
                    cvs_gemm_nt_f(n, n, n, T1, n, Ak, n, T2, n);
                    cvs_gemm_nn_f(n, n, n, Ak, n, Ak, n, T1, n);
                }
                float df = 0.0f, wn = 0.0f;
                for (uint32_t i = 0u; i < nn; i++) {
                    Wo[i] += T2[i];
                    if (fabsf(T2[i]) > df) df = fabsf(T2[i]);
                    if (fabsf(Wo[i]) > wn) wn = fabsf(Wo[i]);
                }
                memcpy(Ak, T1, (size_t)nn * 4u);
                if (df <= 1e-6f * (wn + 1e-12f)) break;
            }
            cvs_sym_f(Wo, n);

            // 3. Cholesky factors Lc, Lo (W = L L^T) and SVD of Z = Lo^T * Lc
            if (use_lap) {
                __LAPACK_int ni = (__LAPACK_int)n, info = 0;
                memcpy(Lc, Wc, (size_t)nn * 4u);
                spotrf_("U", &ni, Lc, &ni, &info);
                // spotrf_("U") writes col-major upper R so W = R^T R -> in row-major Lc IS lower L!
                for (uint32_t i = 0u; i < n; i++)
                    for (uint32_t j = i + 1u; j < n; j++) Lc[i * n + j] = 0.0f;
                memcpy(Lo, Wo, (size_t)nn * 4u);
                spotrf_("U", &ni, Lo, &ni, &info);
                for (uint32_t i = 0u; i < n; i++)
                    for (uint32_t j = i + 1u; j < n; j++) Lo[i * n + j] = 0.0f;
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                            (int)n, (int)n, (int)n, 1.0f, Lo, (int)n, Lc, (int)n, 0.0f, Z, (int)n);
                // Transpose Z to col-major in T1 for sgesdd_
                for (uint32_t i = 0u; i < n; i++)
                    for (uint32_t j = 0u; j < n; j++) T1[j * n + i] = Z[i * n + j];
                __LAPACK_int lw = lwork;
                sgesdd_("A", &ni, &ni, T1, &ni, sig, T2, &ni, V, &ni, work, &lw, iwork, &info);
                // T2 is col-major U -> transpose to row-major U; V is col-major V^T = row-major V!
                for (uint32_t i = 0u; i < n; i++)
                    for (uint32_t j = 0u; j < n; j++) U[i * n + j] = T2[j * n + i];
            } else {
                cvs_chol_f(Wc, Lc, n);
                cvs_chol_f(Wo, Lo, n);
                cvs_gemm_tn_f(n, n, n, Lo, n, Lc, n, Z, n);
                cvs_jacobi_svd_f(Z, U, sig, V, n);
            }
            memcpy(hs, sig, (size_t)n * 4u);

            for (uint32_t i = 0u; i < r; i++) {
                float isq = 1.0f / sqrtf(sig[i]);
                for (uint32_t j = 0u; j < n; j++) {
                    UrT[i * n + j] = U[j * n + i] * isq;
                    Vr[j * r + i] = V[j * n + i] * isq;
                }
            }
            if (use_lap) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)r, (int)n, (int)n, 1.0f, UrT, (int)n, Lo, (int)n, 0.0f, TL, (int)n);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n, (int)r, (int)n, 1.0f, Lc, (int)n, Vr, (int)r, 0.0f, TR, (int)r);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)r, (int)n, (int)n, 1.0f, TL, (int)n, A, (int)n, 0.0f, T1, (int)n);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)r, (int)r, (int)n, 1.0f, T1, (int)n, TR, (int)r, 0.0f, Ar, (int)r);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)r, (int)p, (int)n, 1.0f, TL, (int)n, Bm, (int)p, 0.0f, Br, (int)p);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)q, (int)r, (int)n, 1.0f, Cm, (int)n, TR, (int)r, 0.0f, Cr, (int)r);
            } else {
                cvs_gemm_nt_f(r, n, n, UrT, n, Lo, n, TL, n);
                cvs_gemm_nn_f(n, r, n, Lc, n, Vr, r, TR, r);
                cvs_gemm_nn_f(r, n, n, TL, n, A, n, T1, n);
                cvs_gemm_nn_f(r, r, n, T1, n, TR, r, Ar, r);
                cvs_gemm_nn_f(r, p, n, TL, n, Bm, p, Br, p);
                cvs_gemm_nn_f(q, r, n, Cm, n, TR, r, Cr, r);
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: Zonotope Reachability (MPSGraph, Accelerate, GCD)
// ---------------------------------------------------------------------------

static int cvs_build_mps_zono(cvs_zono_state *z)
{
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        const uint32_t B = z->B, T = z->T, n = z->n, m = z->m;
        const uint32_t g0 = z->g0, gu = z->gu, gw = z->gw, mg = z->mg, nh = z->nh;
        const uint32_t g_add = gu + gw, keep = mg - n;

        NSArray<NSNumber *> *shA = @[@(B), @(n), @(n)];
        NSArray<NSNumber *> *shB = @[@(B), @(n), @(m)];
        NSArray<NSNumber *> *shC0 = @[@(B), @(n), @1];
        NSArray<NSNumber *> *shG0 = @[@(B), @(n), @(g0)];
        NSArray<NSNumber *> *shGu = @[@(B), @(m), @(gu)];
        NSArray<NSNumber *> *shGw = @[@(B), @(n), @(gw)];
        NSArray<NSNumber *> *shH = @[@(B), @(nh), @(n)];
        NSArray<NSNumber *> *shh = @[@(B), @(nh), @1];

        MPSGraphTensor *tA = [g placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"A"];
        MPSGraphTensor *tB = [g placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"B"];
        MPSGraphTensor *tc0 = [g placeholderWithShape:shC0 dataType:MPSDataTypeFloat32 name:@"c0"];
        MPSGraphTensor *tG0 = [g placeholderWithShape:shG0 dataType:MPSDataTypeFloat32 name:@"G0"];
        MPSGraphTensor *tGu = [g placeholderWithShape:shGu dataType:MPSDataTypeFloat32 name:@"Gu"];
        MPSGraphTensor *tGw = [g placeholderWithShape:shGw dataType:MPSDataTypeFloat32 name:@"Gw"];
        MPSGraphTensor *tH = [g placeholderWithShape:shH dataType:MPSDataTypeFloat32 name:@"H"];
        MPSGraphTensor *th = [g placeholderWithShape:shh dataType:MPSDataTypeFloat32 name:@"h"];

        float *eye_n = (float *)calloc((size_t)n * n, sizeof(float));
        if (eye_n == NULL) return 0;
        for (uint32_t i = 0u; i < n; i++) eye_n[i * n + i] = 1.0f;
        NSData *eyeData = [NSData dataWithBytes:eye_n length:(size_t)n * n * 4u];
        free(eye_n);
        MPSGraphTensor *tI = [g constantWithData:eyeData shape:@[@1, @(n), @(n)] dataType:MPSDataTypeFloat32];

        MPSGraphTensor *tBGu = [g matrixMultiplicationWithPrimaryTensor:tB secondaryTensor:tGu name:nil];
        MPSGraphTensor *tGadd = [g concatTensors:@[tBGu, tGw] dimension:2 name:nil];

        NSMutableArray<MPSGraphTensor *> *c_steps = [NSMutableArray arrayWithCapacity:T + 1u];
        NSMutableArray<MPSGraphTensor *> *G_steps = [NSMutableArray arrayWithCapacity:T + 1u];
        NSMutableArray<MPSGraphTensor *> *m_steps = [NSMutableArray arrayWithCapacity:T + 1u];

        MPSGraphTensor *ck = tc0;
        MPSGraphTensor *Gk = tG0;
        for (uint32_t k = 0u; k <= T; k++) {
            [c_steps addObject:[g reshapeTensor:ck withShape:@[@(B), @1, @(n)] name:nil]];
            [G_steps addObject:[g reshapeTensor:Gk withShape:@[@(B), @1, @(n), @(mg)] name:nil]];
            // Margin: h - (H*c + sum_j |H*G|)
            MPSGraphTensor *Hc = [g matrixMultiplicationWithPrimaryTensor:tH secondaryTensor:ck name:nil];
            MPSGraphTensor *HG = [g matrixMultiplicationWithPrimaryTensor:tH secondaryTensor:Gk name:nil];
            MPSGraphTensor *HGabs = [g absoluteWithTensor:HG name:nil];
            MPSGraphTensor *HGl1 = [g reductionSumWithTensor:HGabs axis:2 name:nil];
            MPSGraphTensor *rho = [g additionWithPrimaryTensor:Hc secondaryTensor:HGl1 name:nil];
            MPSGraphTensor *marg = [g subtractionWithPrimaryTensor:th secondaryTensor:rho name:nil];
            [m_steps addObject:[g reshapeTensor:marg withShape:@[@(B), @1, @(nh)] name:nil]];
            if (k == T) break;

            // Propagate k -> k + 1
            ck = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:ck name:nil];
            MPSGraphTensor *AG = [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:Gk name:nil];
            MPSGraphTensor *Graw = [g concatTensors:@[AG, tGadd] dimension:2 name:nil];
            uint32_t g_tot = mg + g_add;
            // Exact Girard order reduction: score = ||g||_1 - ||g||_inf
            if (keep > 0u) {
                MPSGraphTensor *absG = [g absoluteWithTensor:Graw name:nil];
                MPSGraphTensor *l1 = [g reductionSumWithTensor:absG axis:1 name:nil]; // [B, 1, g_tot]
                MPSGraphTensor *li = [g reductionMaximumWithTensor:absG axis:1 name:nil];
                MPSGraphTensor *sc = [g subtractionWithPrimaryTensor:l1 secondaryTensor:li name:nil];
                MPSGraphTensor *ord = [g argSortWithTensor:sc axis:2 descending:YES name:nil];
                MPSGraphTensor *ordB = [g broadcastTensor:ord toShape:@[@(B), @(n), @(g_tot)] name:nil];
                MPSGraphTensor *Gord = [g gatherAlongAxis:2 withUpdatesTensor:Graw indicesTensor:ordB name:nil];
                MPSGraphTensor *Gkeep = [g sliceTensor:Gord dimension:2 start:0 length:(NSInteger)keep name:nil];
                MPSGraphTensor *Gdrop = [g sliceTensor:Gord dimension:2 start:(NSInteger)keep length:(NSInteger)(g_tot - keep) name:nil];
                MPSGraphTensor *box = [g reductionSumWithTensor:[g absoluteWithTensor:Gdrop name:nil] axis:2 name:nil]; // [B, n, 1]
                MPSGraphTensor *Gbox = [g multiplicationWithPrimaryTensor:box secondaryTensor:tI name:nil];
                Gk = [g concatTensors:@[Gkeep, Gbox] dimension:2 name:nil];
            } else {
                MPSGraphTensor *box = [g reductionSumWithTensor:[g absoluteWithTensor:Graw name:nil] axis:2 name:nil];
                Gk = [g multiplicationWithPrimaryTensor:box secondaryTensor:tI name:nil];
            }
        }

        MPSGraphTensor *tc_out = [g concatTensors:c_steps dimension:1 name:nil];
        MPSGraphTensor *tG_out = [g concatTensors:G_steps dimension:1 name:nil];
        MPSGraphTensor *tm_out = [g concatTensors:m_steps dimension:1 name:nil];
        MPSGraphTensor *tZero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mMin1 = [g reductionMinimumWithTensor:tm_out axis:1 name:nil];
        MPSGraphTensor *mMin2 = [g reductionMinimumWithTensor:mMin1 axis:2 name:nil];
        MPSGraphTensor *tSafeB = [g greaterThanOrEqualToWithPrimaryTensor:mMin2 secondaryTensor:tZero name:nil];
        MPSGraphTensor *tSafe = [g castTensor:[g reshapeTensor:tSafeB withShape:@[@(B)] name:nil]
                                       toType:MPSDataTypeUInt32 name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[tA, tB, tc0, tG0, tGu, tGw, tH, th];
        NSArray<MPSGraphShapedType *> *ft = @[
            [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shC0 dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shG0 dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shGu dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shGw dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shH dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shh dataType:MPSDataTypeFloat32],
        ];
        if (!cvs_bundle_compile(&z->mps, g, feeds, ft, @[tc_out, tG_out, tm_out, tSafe])) return 0;
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->A_b shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->B_b shape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->c0_b shape:shC0 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->G0_b shape:shG0 dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->Gu_b shape:shGu dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->Gw_b shape:shGw dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->H_b shape:shH dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->h_b shape:shh dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->co_b shape:@[@(B), @(T + 1u), @(n)] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->Go_b shape:@[@(B), @(T + 1u), @(n), @(mg)] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->marg_b shape:@[@(B), @(T + 1u), @(nh)] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:z->safe_b shape:@[@(B)] dataType:MPSDataTypeUInt32],
        ];
        return cvs_args_bind(&z->mps_a, &z->mps, ftd, ttd);
    }
}

static bm_status cvs_run_zono_cpu(const cvs_zono_state *z, int use_acc)
{
    const uint32_t B = z->B, T = z->T, n = z->n, m = z->m;
    const uint32_t g0 = z->g0, gu = z->gu, gw = z->gw, mg = z->mg, nh = z->nh;
    const uint32_t g_add = gu + gw, keep = mg - n;
    const float *A_all = (const float *)z->A_b.contents;
    const float *B_all = (const float *)z->B_b.contents;
    const float *c0_all = (const float *)z->c0_b.contents;
    const float *G0_all = (const float *)z->G0_b.contents;
    const float *Gu_all = (const float *)z->Gu_b.contents;
    const float *Gw_all = (const float *)z->Gw_b.contents;
    const float *H_all = (const float *)z->H_b.contents;
    const float *h_all = (const float *)z->h_b.contents;
    float *co_all = (float *)z->co_b.contents;
    float *Go_all = (float *)z->Go_b.contents;
    float *mg_all = (float *)z->marg_b.contents;
    uint32_t *sf_all = (uint32_t *)z->safe_b.contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = z->ws_threads + tid * z->ws_per_thread;
        float *G_add = ws;
        float *G_raw = G_add + (size_t)n * g_add;
        float *HG = G_raw + (size_t)n * (mg + g_add);
        float sc[384], l1[384];
        uint32_t idx[384];

        for (uint32_t b = b0; b < b1; b++) {
            const float *A = A_all + (size_t)b * n * n;
            const float *Bm = B_all + (size_t)b * n * m;
            const float *c0 = c0_all + (size_t)b * n;
            const float *G0 = G0_all + (size_t)b * n * g0;
            const float *Gu = Gu_all + (size_t)b * m * gu;
            const float *Gw = Gw_all + (size_t)b * n * gw;
            const float *H = H_all + (size_t)b * nh * n;
            const float *hv = h_all + (size_t)b * nh;
            float *co = co_all + (size_t)b * (T + 1u) * n;
            float *Go = Go_all + (size_t)b * (T + 1u) * n * mg;
            float *mo = mg_all + (size_t)b * (T + 1u) * nh;

            if (use_acc) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)n, (int)gu, (int)m, 1.0f, Bm, (int)m, Gu, (int)gu, 0.0f, G_add, (int)g_add);
            } else {
                cvs_gemm_nn_f(n, gu, m, Bm, m, Gu, gu, G_add, g_add);
            }
            for (uint32_t i = 0u; i < n; i++) {
                memcpy(G_add + (size_t)i * g_add + gu, Gw + (size_t)i * gw, (size_t)gw * 4u);
            }
            memcpy(co, c0, (size_t)n * 4u);
            memcpy(Go, G0, (size_t)n * mg * 4u);
            uint32_t safe = 1u;

            for (uint32_t k = 0u; k <= T; k++) {
                const float *ck = co + (size_t)k * n;
                const float *Gk = Go + (size_t)k * n * mg;
                float *mk = mo + (size_t)k * nh;
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)nh, (int)mg, (int)n, 1.0f, H, (int)n, Gk, (int)mg, 0.0f, HG, (int)mg);
                    for (uint32_t r0 = 0u; r0 < nh; r0++) {
                        float hc = 0.0f, l1h = 0.0f;
                        for (uint32_t i = 0u; i < n; i++) hc += H[r0 * n + i] * ck[i];
                        for (uint32_t j = 0u; j < mg; j++) l1h += fabsf(HG[r0 * mg + j]);
                        float mv = hv[r0] - (hc + l1h);
                        mk[r0] = mv;
                        if (mv < 0.0f) safe = 0u;
                    }
                } else {
                    for (uint32_t r0 = 0u; r0 < nh; r0++) {
                        float hc = 0.0f, l1h = 0.0f;
                        for (uint32_t i = 0u; i < n; i++) hc += H[r0 * n + i] * ck[i];
                        for (uint32_t j = 0u; j < mg; j++) {
                            float d = 0.0f;
                            for (uint32_t i = 0u; i < n; i++) d += H[r0 * n + i] * Gk[i * mg + j];
                            l1h += fabsf(d);
                        }
                        float mv = hv[r0] - (hc + l1h);
                        mk[r0] = mv;
                        if (mv < 0.0f) safe = 0u;
                    }
                }
                if (k == T) break;

                float *cn = co + (size_t)(k + 1u) * n;
                float *Gn = Go + (size_t)(k + 1u) * n * mg;
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < n; l++) s += A[i * n + l] * ck[l];
                    cn[i] = s;
                }
                const uint32_t g_tot = mg + g_add;
                if (use_acc) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)n, (int)mg, (int)n, 1.0f, A, (int)n, Gk, (int)mg, 0.0f, G_raw, (int)g_tot);
                } else {
                    cvs_gemm_nn_f(n, mg, n, A, n, Gk, mg, G_raw, g_tot);
                }
                for (uint32_t i = 0u; i < n; i++) {
                    memcpy(G_raw + (size_t)i * g_tot + mg, G_add + (size_t)i * g_add, (size_t)g_add * 4u);
                }
                for (uint32_t j = 0u; j < g_tot; j++) {
                    float s1 = 0.0f, si = 0.0f;
                    for (uint32_t i = 0u; i < n; i++) {
                        float av = fabsf(G_raw[i * g_tot + j]);
                        s1 += av; if (av > si) si = av;
                    }
                    l1[j] = s1; sc[j] = s1 - si; idx[j] = j;
                }
                for (uint32_t a = 0u; a < keep; a++) {
                    uint32_t best = a;
                    float bs = sc[idx[a]], bl1 = l1[idx[a]];
                    uint32_t bid = idx[a];
                    for (uint32_t c = a + 1u; c < g_tot; c++) {
                        uint32_t cid = idx[c];
                        if (sc[cid] > bs || (sc[cid] == bs && l1[cid] > bl1) ||
                            (sc[cid] == bs && l1[cid] == bl1 && cid < bid)) {
                            best = c; bs = sc[cid]; bl1 = l1[cid]; bid = cid;
                        }
                    }
                    uint32_t tmp = idx[a]; idx[a] = idx[best]; idx[best] = tmp;
                }
                for (uint32_t i = 0u; i < n; i++) {
                    for (uint32_t c = 0u; c < keep; c++) Gn[i * mg + c] = G_raw[i * g_tot + idx[c]];
                    float bx = 0.0f;
                    for (uint32_t c = keep; c < g_tot; c++) bx += fabsf(G_raw[i * g_tot + idx[c]]);
                    for (uint32_t c = 0u; c < n; c++) Gn[i * mg + keep + c] = (c == i) ? bx : 0.0f;
                }
            }
            sf_all[b] = safe;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Batched MPPI (10-Core GCD + vForce & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static inline void cvs_philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                              uint32_t k0, uint32_t k1, uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (uint32_t it = 0u; it < 10u; it++) {
        uint64_t p0 = (uint64_t)M0 * c0, p1 = (uint64_t)M1 * c2;
        c0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0; c1 = (uint32_t)p1;
        c2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1; c3 = (uint32_t)p0;
        k0 += W0; k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static bm_status cvs_run_mppi_cpu(const cvs_mppi_state *mp, int use_vforce)
{
    const uint32_t B = mp->B, K = mp->K, T = mp->T, n = mp->n, m = mp->m;
    const uint32_t nobs = mp->n_obs, n_iters = mp->params.n_iters;
    const float lambda = mp->params.lambda, nstd = mp->params.noise_std;
    const uint32_t slo = (uint32_t)mp->params.seed;
    const uint32_t shi = (uint32_t)(mp->params.seed >> 32);
    const uint32_t nn = n * n, nm = n * m, mm = m * m, tm = T * m, xsz = (T + 1u) * n;

    const float *A_all = (const float *)mp->A_b.contents;
    const float *B_all = (const float *)mp->B_b.contents;
    const float *Q_all = (const float *)mp->Q_b.contents;
    const float *R_all = (const float *)mp->R_b.contents;
    const float *x0_all = (const float *)mp->x0_b.contents;
    const float *obs_all = (const float *)mp->obs_b.contents;
    float *U_all = (float *)mp->U_b.contents;
    float *X_all = (float *)mp->X_b.contents;
    float *cost_all = (float *)mp->cost_b.contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(CVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = mp->ws_threads + tid * mp->ws_per_thread;
        // Layout: J[K], w[K], eps_all[K * T * m], u0_v[K*T*m], u1_v[K*T*m], s_v[K*T*m], c_v[K*T*m]
        float *J_buf = ws;
        float *w_buf = J_buf + K;
        float *eps_buf = w_buf + K;
        float *u0_v = eps_buf + (size_t)K * tm;
        float *u1_v = u0_v + (size_t)K * tm;
        float *s_v = u1_v + (size_t)K * tm;
        float *c_v = s_v + (size_t)K * tm;
        float Ru[256 * 16], uRu[256], num[256 * 16];

        for (uint32_t b = b0; b < b1; b++) {
            const float *A = A_all + (size_t)b * nn;
            const float *Bm = B_all + (size_t)b * nm;
            const float *Q = Q_all + (size_t)b * nn;
            const float *R = R_all + (size_t)b * mm;
            const float *x0 = x0_all + (size_t)b * n;
            const float *obs = obs_all + (size_t)b * nobs * 4u;
            float *U = U_all + (size_t)b * tm;
            float *Xo = X_all + (size_t)b * xsz;
            memset(U, 0, (size_t)tm * 4u);

            for (uint32_t it = 0u; it < n_iters; it++) {
                for (uint32_t t = 0u; t < T; t++) {
                    float q_u = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        float s = 0.0f;
                        for (uint32_t j = 0u; j < m; j++) s += R[i * m + j] * U[t * m + j];
                        Ru[t * m + i] = s;
                        q_u += U[t * m + i] * s;
                    }
                    uRu[t] = 0.5f * q_u;
                }

                // Generate Gaussian perturbations eps_buf[k, t, j]
                if (use_vforce) {
                    const uint32_t pairs_per_tm = (m + 1u) / 2u;
                    const uint32_t n_pairs = K * T * pairs_per_tm;
                    uint32_t pi = 0u;
                    for (uint32_t k = 0u; k < K; k++) {
                        for (uint32_t t = 0u; t < T; t++) {
                            uint32_t is_key = (it << 16) | t;
                            for (uint32_t blk = 0u; blk * 4u < m; blk++) {
                                uint32_t r4[4];
                                cvs_philox(b, k, is_key, blk, slo, shi, r4);
                                u0_v[pi] = ((float)(r4[0] >> 8) + 0.5f) * 5.9604644775390625e-8f;
                                u1_v[pi] = ((float)(r4[1] >> 8) + 0.5f) * 5.9604644775390625e-8f * 6.2831853071795865f;
                                pi++;
                                if (blk * 4u + 2u < m) {
                                    u0_v[pi] = ((float)(r4[2] >> 8) + 0.5f) * 5.9604644775390625e-8f;
                                    u1_v[pi] = ((float)(r4[3] >> 8) + 0.5f) * 5.9604644775390625e-8f * 6.2831853071795865f;
                                    pi++;
                                }
                            }
                        }
                    }
                    int np_i = (int)n_pairs;
                    vvlogf(u0_v, u0_v, &np_i);
                    for (uint32_t i = 0u; i < n_pairs; i++) u0_v[i] = -2.0f * u0_v[i];
                    vvsqrtf(u0_v, u0_v, &np_i);
                    vvsincosf(s_v, c_v, u1_v, &np_i);
                    pi = 0u;
                    for (uint32_t k = 0u; k < K; k++) {
                        for (uint32_t t = 0u; t < T; t++) {
                            float *ep = eps_buf + ((size_t)k * T + t) * m;
                            for (uint32_t j = 0u; j < m; j += 2u) {
                                float rad = nstd * u0_v[pi];
                                ep[j] = rad * c_v[pi];
                                if (j + 1u < m) ep[j + 1u] = rad * s_v[pi];
                                pi++;
                            }
                        }
                    }
                } else {
                    for (uint32_t k = 0u; k < K; k++) {
                        for (uint32_t t = 0u; t < T; t++) {
                            uint32_t is_key = (it << 16) | t;
                            float *ep = eps_buf + ((size_t)k * T + t) * m;
                            for (uint32_t blk = 0u; blk * 4u < m; blk++) {
                                uint32_t r4[4];
                                cvs_philox(b, k, is_key, blk, slo, shi, r4);
                                for (uint32_t pair = 0u; pair < 2u; pair++) {
                                    uint32_t j0 = blk * 4u + pair * 2u;
                                    if (j0 >= m) break;
                                    float u0 = ((float)(r4[pair * 2u] >> 8) + 0.5f) * 5.9604644775390625e-8f;
                                    float u1 = ((float)(r4[pair * 2u + 1u] >> 8) + 0.5f) * 5.9604644775390625e-8f;
                                    float rad = nstd * sqrtf(-2.0f * logf(u0));
                                    float ang = 6.2831853071795865f * u1;
                                    ep[j0] = rad * cosf(ang);
                                    if (j0 + 1u < m) ep[j0 + 1u] = rad * sinf(ang);
                                }
                            }
                        }
                    }
                }

                float J_min = FLT_MAX;
                for (uint32_t k = 0u; k < K; k++) {
                    float x[32], xn[32], v[16];
                    memcpy(x, x0, (size_t)n * 4u);
                    float J = 0.0f;
                    for (uint32_t t = 0u; t < T; t++) {
                        float qx = 0.0f;
                        for (uint32_t i = 0u; i < n; i++) {
                            float s = 0.0f;
                            for (uint32_t l = 0u; l < n; l++) s += Q[i * n + l] * x[l];
                            qx += x[i] * s;
                        }
                        J += 0.5f * qx;
                        const float *ep = eps_buf + ((size_t)k * T + t) * m;
                        float uRe = 0.0f;
                        for (uint32_t j = 0u; j < m; j++) {
                            v[j] = U[t * m + j] + ep[j];
                            uRe += Ru[t * m + j] * ep[j];
                        }
                        J += uRu[t] + uRe;
                        for (uint32_t i = 0u; i < n; i++) {
                            float s = 0.0f;
                            for (uint32_t l = 0u; l < n; l++) s += A[i * n + l] * x[l];
                            for (uint32_t j = 0u; j < m; j++) s += Bm[i * m + j] * v[j];
                            xn[i] = s;
                        }
                        memcpy(x, xn, (size_t)n * 4u);
                        for (uint32_t o = 0u; o < nobs; o++) {
                            float d = hypotf(x[0] - obs[4u * o], x[1] - obs[4u * o + 1u]);
                            float rad = obs[4u * o + 2u];
                            if (d < rad) {
                                float pen = 1.0f - d / rad;
                                J += obs[4u * o + 3u] * pen * pen;
                            }
                        }
                    }
                    float qf = 0.0f;
                    for (uint32_t i = 0u; i < n; i++) {
                        float s = 0.0f;
                        for (uint32_t l = 0u; l < n; l++) s += Q[i * n + l] * x[l];
                        qf += x[i] * s;
                    }
                    J += 0.5f * qf;
                    J_buf[k] = J;
                    if (J < J_min) J_min = J;
                }

                float Z = 0.0f;
                if (use_vforce) {
                    for (uint32_t k = 0u; k < K; k++) w_buf[k] = -((J_buf[k] - J_min) / lambda);
                    int ki = (int)K;
                    vvexpf(w_buf, w_buf, &ki);
                    for (uint32_t k = 0u; k < K; k++) Z += w_buf[k];
                } else {
                    for (uint32_t k = 0u; k < K; k++) {
                        float wk = expf(-((J_buf[k] - J_min) / lambda));
                        w_buf[k] = wk; Z += wk;
                    }
                }
                memset(num, 0, (size_t)tm * 4u);
                for (uint32_t k = 0u; k < K; k++) {
                    float wk = w_buf[k];
                    const float *ep = eps_buf + (size_t)k * tm;
                    for (uint32_t idx = 0u; idx < tm; idx++) num[idx] += wk * ep[idx];
                }
                for (uint32_t idx = 0u; idx < tm; idx++) U[idx] += num[idx] / Z;
            }

            // Deterministic closed-loop trajectory & cost
            float x[32], xn[32];
            memcpy(x, x0, (size_t)n * 4u);
            memcpy(Xo, x, (size_t)n * 4u);
            float tot = 0.0f;
            for (uint32_t t = 0u; t < T; t++) {
                float qx = 0.0f, qu = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < n; l++) s += Q[i * n + l] * x[l];
                    qx += x[i] * s;
                }
                for (uint32_t i = 0u; i < m; i++) {
                    float s = 0.0f;
                    for (uint32_t j = 0u; j < m; j++) s += R[i * m + j] * U[t * m + j];
                    qu += U[t * m + i] * s;
                }
                tot += 0.5f * (qx + qu);
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < n; l++) s += A[i * n + l] * x[l];
                    for (uint32_t j = 0u; j < m; j++) s += Bm[i * m + j] * U[t * m + j];
                    xn[i] = s;
                }
                memcpy(x, xn, (size_t)n * 4u);
                memcpy(Xo + (size_t)(t + 1u) * n, x, (size_t)n * 4u);
                for (uint32_t o = 0u; o < nobs; o++) {
                    float d = hypotf(x[0] - obs[4u * o], x[1] - obs[4u * o + 1u]);
                    float rad = obs[4u * o + 2u];
                    if (d < rad) {
                        float pen = 1.0f - d / rad;
                        tot += obs[4u * o + 3u] * pen * pen;
                    }
                }
            }
            float qf = 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                float s = 0.0f;
                for (uint32_t l = 0u; l < n; l++) s += Q[i * n + l] * x[l];
                qf += x[i] * s;
            }
            cost_all[b] = tot + 0.5f * qf;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Runners, Corrupt Injector, Exact Verifiers, Sampler & vs_ctrl_prepare
// ---------------------------------------------------------------------------

static bm_status cvs_run_ours_once(const cvs_state *s)
{
    switch (s->kind) {
    case CVS_RICCATI: {
        const cvs_riccati_state *r = &s->ric;
        return bm_gpu_ctrl_riccati_f32(
            r->ctx, cvs_buf(r->A_o), cvs_buf(r->B_o), cvs_buf(r->Q_o),
            cvs_buf(r->R_o), cvs_buf(r->P_o), cvs_buf(r->K_o),
            (bm_ctrl_buf){NULL, 0u}, (bm_ctrl_buf){NULL, 0u}, &r->params, NULL);
    }
    case CVS_LYAP: {
        const cvs_lyap_state *l = &s->lyap;
        return bm_gpu_ctrl_lyapunov_f32(
            l->ctx, cvs_buf(l->A_o), (bm_ctrl_buf){NULL, 0u}, cvs_buf(l->Q_o),
            cvs_buf(l->X_o), &l->params, NULL);
    }
    case CVS_MPC: {
        const cvs_mpc_state *m = &s->mpc;
        return bm_gpu_ctrl_mpc_solve_f32(
            m->ctx, cvs_buf(m->A_o), cvs_buf(m->B_o), cvs_buf(m->c_o),
            cvs_buf(m->Q_o), cvs_buf(m->R_o), cvs_buf(m->Qf_o),
            cvs_buf(m->q_o), cvs_buf(m->r_o), cvs_buf(m->qf_o),
            cvs_buf(m->x0_o), cvs_buf(m->xmin_o), cvs_buf(m->xmax_o),
            cvs_buf(m->umin_o), cvs_buf(m->umax_o), cvs_buf(m->X_o),
            cvs_buf(m->U_o), (bm_ctrl_buf){NULL, 0u}, (bm_ctrl_buf){NULL, 0u},
            &m->params, NULL);
    }
    case CVS_BALRED: {
        const cvs_balred_state *b = &s->bal;
        return bm_gpu_ctrl_balred_f32(
            b->ctx, cvs_buf(b->A_o), cvs_buf(b->B_o), cvs_buf(b->C_o),
            cvs_buf(b->Ar_o), cvs_buf(b->Br_o), cvs_buf(b->Cr_o),
            cvs_buf(b->hsv_o), &b->params, NULL);
    }
    case CVS_ZONO: {
        const cvs_zono_state *z = &s->zono;
        return bm_gpu_ctrl_zonotope_reach_f32(
            z->ctx, cvs_buf(z->A_o), cvs_buf(z->B_o), cvs_buf(z->c0_o),
            cvs_buf(z->G0_o), (bm_ctrl_buf){NULL, 0u}, cvs_buf(z->Gu_o),
            (bm_ctrl_buf){NULL, 0u}, cvs_buf(z->Gw_o), cvs_buf(z->H_o),
            cvs_buf(z->h_o), cvs_buf(z->co_o), cvs_buf(z->Go_o),
            cvs_buf(z->marg_o), cvs_buf(z->safe_o), &z->params, NULL);
    }
    case CVS_MPPI: {
        const cvs_mppi_state *p = &s->mppi;
        return bm_gpu_ctrl_mppi_f32(
            p->ctx, cvs_buf(p->A_o), cvs_buf(p->B_o), (bm_ctrl_buf){NULL, 0u},
            cvs_buf(p->Q_o), cvs_buf(p->R_o), (bm_ctrl_buf){NULL, 0u},
            cvs_buf(p->x0_o), (bm_ctrl_buf){NULL, 0u}, (bm_ctrl_buf){NULL, 0u},
            (bm_ctrl_buf){NULL, 0u}, (bm_ctrl_buf){NULL, 0u}, cvs_buf(p->obs_o),
            cvs_buf(p->U_o), cvs_buf(p->X_o), cvs_buf(p->cost_o),
            &p->params, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status cvs_run_base_once(const cvs_state *s, cvs_cand cand)
{
    switch (s->kind) {
    case CVS_RICCATI:
        if (cand == CC_MPSG_EXL1 || cand == CC_MPSG_EXL0 ||
            cand == CC_MPSG_L1 || cand == CC_MPSG_L0) {
            return s->ric.has_mps ? cvs_mps_run(&s->ric.mps, &s->ric.mps_a, cand)
                                  : BM_ERR_METAL;
        }
        return cvs_run_riccati_cpu(&s->ric, cand == CC_ACC_10C);
    case CVS_LYAP:
        if (cand == CC_MPSG_EXL1 || cand == CC_MPSG_EXL0 ||
            cand == CC_MPSG_L1 || cand == CC_MPSG_L0) {
            return s->lyap.has_mps ? cvs_mps_run(&s->lyap.mps, &s->lyap.mps_a, cand)
                                   : BM_ERR_METAL;
        }
        return cvs_run_lyap_cpu(&s->lyap, cand == CC_ACC_10C);
    case CVS_MPC:
        return cvs_run_mpc_cpu(&s->mpc, cand == CC_ACC_10C);
    case CVS_BALRED:
        return cvs_run_balred_cpu(&s->bal, cand == CC_LAP_10C);
    case CVS_ZONO:
        if (cand == CC_MPSG_EXL1 || cand == CC_MPSG_EXL0 ||
            cand == CC_MPSG_L1 || cand == CC_MPSG_L0) {
            return s->zono.has_mps ? cvs_mps_run(&s->zono.mps, &s->zono.mps_a, cand)
                                   : BM_ERR_METAL;
        }
        return cvs_run_zono_cpu(&s->zono, cand == CC_ACC_10C);
    case CVS_MPPI:
        return cvs_run_mppi_cpu(&s->mppi, cand == CC_VFORCE_10C);
    }
    return BM_ERR_ARG;
}

static void cvs_corrupt_side(const cvs_state *s, int side)
{
    switch (s->kind) {
    case CVS_RICCATI:
        ((float *)(side == VS_OURS ? s->ric.P_o.contents : s->ric.P_b.contents))[0] = NAN;
        break;
    case CVS_LYAP:
        ((float *)(side == VS_OURS ? s->lyap.X_o.contents : s->lyap.X_b.contents))[0] = NAN;
        break;
    case CVS_MPC:
        ((float *)(side == VS_OURS ? s->mpc.U_o.contents : s->mpc.U_b.contents))[0] = NAN;
        break;
    case CVS_BALRED:
        ((float *)(side == VS_OURS ? s->bal.Ar_o.contents : s->bal.Ar_b.contents))[0] = NAN;
        break;
    case CVS_ZONO:
        ((float *)(side == VS_OURS ? s->zono.co_o.contents : s->zono.co_b.contents))[0] = NAN;
        break;
    case CVS_MPPI:
        ((float *)(side == VS_OURS ? s->mppi.U_o.contents : s->mppi.U_b.contents))[0] = NAN;
        break;
    }
}

static int cvs_verify_side(const cvs_state *s, int side, char *note, size_t nsz)
{
    switch (s->kind) {
    case CVS_RICCATI: {
        const cvs_riccati_state *r = &s->ric;
        const uint32_t B = r->B, n = r->n, m = r->m;
        const float *A_all = (const float *)(side == VS_OURS ? r->A_o.contents : r->A_b.contents);
        const float *B_all = (const float *)(side == VS_OURS ? r->B_o.contents : r->B_b.contents);
        const float *Q_all = (const float *)(side == VS_OURS ? r->Q_o.contents : r->Q_b.contents);
        const float *R_all = (const float *)(side == VS_OURS ? r->R_o.contents : r->R_b.contents);
        const float *P_all = (const float *)(side == VS_OURS ? r->P_o.contents : r->P_b.contents);
        const float *K_all = (const float *)(side == VS_OURS ? r->K_o.contents : r->K_b.contents);
        if (!cvs_all_finite(P_all, (size_t)B * n * n) ||
            !cvs_all_finite(K_all, (size_t)B * m * n)) {
            snprintf(note, nsz, "non-finite P or K");
            return 0;
        }
        double max_res = 0.0, max_k = 0.0;
        uint32_t step = B > 32u ? (B / 32u) : 1u;
        for (uint32_t b = 0u; b < B; b += step) {
            const float *A = A_all + (size_t)b * n * n;
            const float *Bm = B_all + (size_t)b * n * m;
            const float *Q = Q_all + (size_t)b * n * n;
            const float *R = R_all + (size_t)b * m * m;
            const float *P = P_all + (size_t)b * n * n;
            const float *K = K_all + (size_t)b * m * n;
            double PA[32*32], PB[32*16], S[16*16], rhs[16*32], Kref[16*32];
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    double s0 = 0.0;
                    for (uint32_t l = 0u; l < n; l++) s0 += (double)P[i*n+l] * A[l*n+j];
                    PA[i*n+j] = s0;
                }
                for (uint32_t j = 0u; j < m; j++) {
                    double s0 = 0.0;
                    for (uint32_t l = 0u; l < n; l++) s0 += (double)P[i*n+l] * Bm[l*m+j];
                    PB[i*m+j] = s0;
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < m; j++) {
                    double s0 = R[i*m+j];
                    for (uint32_t l = 0u; l < n; l++) s0 += (double)Bm[l*m+i] * PB[l*m+j];
                    S[i*m+j] = s0;
                }
                for (uint32_t j = 0u; j < n; j++) {
                    double s0 = 0.0;
                    for (uint32_t l = 0u; l < n; l++) s0 += PB[l*m+i] * A[l*n+j];
                    rhs[i*n+j] = s0;
                }
            }
            if (!cvs_chol_solve_d(S, rhs, Kref, m, n)) {
                snprintf(note, nsz, "R+B^TPB not SPD");
                return 0;
            }
            double rn = 0.0, dn = 0.0, kn = 0.0, kd = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    double atpa = 0.0, sub = 0.0;
                    for (uint32_t l = 0u; l < n; l++) atpa += (double)A[l*n+i] * PA[l*n+j];
                    for (uint32_t l = 0u; l < m; l++) sub += rhs[l*n+i] * Kref[l*n+j];
                    double r_ij = atpa - (double)P[i*n+j] - sub + (double)Q[i*n+j];
                    rn += r_ij * r_ij;
                    dn += (double)Q[i*n+j] * Q[i*n+j] + (double)P[i*n+j] * P[i*n+j];
                }
            }
            for (uint32_t i = 0u; i < m * n; i++) {
                double d = (double)K[i] - Kref[i];
                kn += d * d; kd += Kref[i] * Kref[i];
            }
            double rel = sqrt(rn) / (sqrt(dn) + 1e-12);
            double krel = sqrt(kn) / (sqrt(kd) + 1.0);
            if (rel > max_res) max_res = rel;
            if (krel > max_k) max_k = krel;
        }
        snprintf(note, nsz, "dare_res=%.2e k_err=%.2e", max_res, max_k);
        return (max_res < 5.0e-4 && max_k < 5.0e-4);
    }
    case CVS_LYAP: {
        const cvs_lyap_state *l = &s->lyap;
        const uint32_t B = l->B, n = l->n;
        const float *A_all = (const float *)(side == VS_OURS ? l->A_o.contents : l->A_b.contents);
        const float *Q_all = (const float *)(side == VS_OURS ? l->Q_o.contents : l->Q_b.contents);
        const float *X_all = (const float *)(side == VS_OURS ? l->X_o.contents : l->X_b.contents);
        if (!cvs_all_finite(X_all, (size_t)B * n * n)) {
            snprintf(note, nsz, "non-finite X");
            return 0;
        }
        double max_res = 0.0;
        uint32_t step = B > 32u ? (B / 32u) : 1u;
        for (uint32_t b = 0u; b < B; b += step) {
            const float *A = A_all + (size_t)b * n * n;
            const float *Q = Q_all + (size_t)b * n * n;
            const float *X = X_all + (size_t)b * n * n;
            double AX[32 * 32];
            for (uint32_t i = 0u; i < n; i++)
                for (uint32_t j = 0u; j < n; j++) {
                    double s0 = 0.0;
                    for (uint32_t k = 0u; k < n; k++) s0 += (double)A[i*n+k] * X[k*n+j];
                    AX[i*n+j] = s0;
                }
            double rn = 0.0, dn = 0.0;
            for (uint32_t i = 0u; i < n; i++)
                for (uint32_t j = 0u; j < n; j++) {
                    double axat = 0.0;
                    for (uint32_t k = 0u; k < n; k++) axat += AX[i*n+k] * A[j*n+k];
                    double r_ij = axat - (double)X[i*n+j] + (double)Q[i*n+j];
                    rn += r_ij * r_ij;
                    dn += (double)Q[i*n+j] * Q[i*n+j] + (double)X[i*n+j] * X[i*n+j];
                }
            double rel = sqrt(rn) / (sqrt(dn) + 1e-12);
            if (rel > max_res) max_res = rel;
        }
        snprintf(note, nsz, "lyap_res=%.2e", max_res);
        return max_res < 5.0e-4;
    }
    case CVS_MPC: {
        const cvs_mpc_state *mp = &s->mpc;
        const uint32_t B = mp->B, T = mp->T, n = mp->n, m = mp->m;
        const float *A_all = (const float *)(side == VS_OURS ? mp->A_o.contents : mp->A_b.contents);
        const float *B_all = (const float *)(side == VS_OURS ? mp->B_o.contents : mp->B_b.contents);
        const float *c_all = (const float *)(side == VS_OURS ? mp->c_o.contents : mp->c_b.contents);
        const float *umin_all = (const float *)(side == VS_OURS ? mp->umin_o.contents : mp->umin_b.contents);
        const float *umax_all = (const float *)(side == VS_OURS ? mp->umax_o.contents : mp->umax_b.contents);
        const float *X_all = (const float *)(side == VS_OURS ? mp->X_o.contents : mp->X_b.contents);
        const float *U_all = (const float *)(side == VS_OURS ? mp->U_o.contents : mp->U_b.contents);
        if (!cvs_all_finite(X_all, (size_t)B * (T + 1u) * n) ||
            !cvs_all_finite(U_all, (size_t)B * T * m)) {
            snprintf(note, nsz, "non-finite X or U");
            return 0;
        }
        double max_dyn = 0.0, max_uviol = 0.0, max_udiff = 0.0;
        for (size_t i = 0u; i < (size_t)B * T * m; i++) {
            double d = fabs((double)U_all[i] - (double)mp->ref_U[i]);
            if (d > max_udiff) max_udiff = d;
        }
        uint32_t step = B > 16u ? (B / 16u) : 1u;
        for (uint32_t b = 0u; b < B; b += step) {
            const float *A = A_all + (size_t)b * n * n;
            const float *Bm = B_all + (size_t)b * n * m;
            const float *c = c_all + (size_t)b * T * n;
            const float *umin = umin_all + (size_t)b * m;
            const float *umax = umax_all + (size_t)b * m;
            const float *X = X_all + (size_t)b * (T + 1u) * n;
            const float *U = U_all + (size_t)b * T * m;
            for (uint32_t k = 0u; k < T; k++) {
                for (uint32_t j = 0u; j < m; j++) {
                    double uv = U[k * m + j];
                    if (umin[j] - uv > max_uviol) max_uviol = umin[j] - uv;
                    if (uv - umax[j] > max_uviol) max_uviol = uv - umax[j];
                }
                for (uint32_t i = 0u; i < n; i++) {
                    double pred = c[k * n + i];
                    for (uint32_t l = 0u; l < n; l++) pred += (double)A[i*n+l] * X[k*n+l];
                    for (uint32_t j = 0u; j < m; j++) pred += (double)Bm[i*m+j] * U[k*m+j];
                    double e = fabs((double)X[(k + 1u) * n + i] - pred);
                    if (e > max_dyn) max_dyn = e;
                }
            }
        }
        snprintf(note, nsz, "dyn=%.2e uviol=%.2e udiff=%.2e", max_dyn, max_uviol, max_udiff);
        return (max_dyn < 1.0e-3 && max_uviol < 5.0e-3 && max_udiff < 5.0e-3);
    }
    case CVS_BALRED: {
        const cvs_balred_state *bl = &s->bal;
        const uint32_t B = bl->B, n = bl->n, p = bl->p, q = bl->q, r = bl->r;
        const float *Ar = (const float *)(side == VS_OURS ? bl->Ar_o.contents : bl->Ar_b.contents);
        const float *Br = (const float *)(side == VS_OURS ? bl->Br_o.contents : bl->Br_b.contents);
        const float *Cr = (const float *)(side == VS_OURS ? bl->Cr_o.contents : bl->Cr_b.contents);
        const float *hsv = (const float *)(side == VS_OURS ? bl->hsv_o.contents : bl->hsv_b.contents);
        if (!cvs_all_finite(Ar, (size_t)B * r * r) ||
            !cvs_all_finite(Br, (size_t)B * r * p) ||
            !cvs_all_finite(Cr, (size_t)B * q * r) ||
            !cvs_all_finite(hsv, (size_t)B * n)) {
            snprintf(note, nsz, "non-finite balred output");
            return 0;
        }
        double max_rel = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            double sc = fabs((double)bl->ref_hsv[b * n]) + 1e-12;
            for (uint32_t i = 0u; i < n; i++) {
                double rel = fabs((double)hsv[b * n + i] - (double)bl->ref_hsv[b * n + i]) / sc;
                if (rel > max_rel) max_rel = rel;
            }
        }
        snprintf(note, nsz, "hsv_rel=%.2e", max_rel);
        return max_rel < 2.0e-3;
    }
    case CVS_ZONO: {
        const cvs_zono_state *z = &s->zono;
        const uint32_t B = z->B, T = z->T, n = z->n, mg = z->mg, nh = z->nh;
        const float *co = (const float *)(side == VS_OURS ? z->co_o.contents : z->co_b.contents);
        const float *Go = (const float *)(side == VS_OURS ? z->Go_o.contents : z->Go_b.contents);
        const float *mo = (const float *)(side == VS_OURS ? z->marg_o.contents : z->marg_b.contents);
        const uint32_t *sf = (const uint32_t *)(side == VS_OURS ? z->safe_o.contents : z->safe_b.contents);
        if (!cvs_all_finite(co, (size_t)B * (T + 1u) * n) ||
            !cvs_all_finite(Go, (size_t)B * (T + 1u) * n * mg) ||
            !cvs_all_finite(mo, (size_t)B * (T + 1u) * nh)) {
            snprintf(note, nsz, "non-finite zonotope output");
            return 0;
        }
        double max_c = 0.0, max_m = 0.0;
        for (size_t i = 0u; i < (size_t)B * (T + 1u) * n; i++) {
            double d = fabs((double)co[i] - (double)z->ref_c[i]);
            if (d > max_c) max_c = d;
        }
        for (size_t i = 0u; i < (size_t)B * (T + 1u) * nh; i++) {
            double d = fabs((double)mo[i] - (double)z->ref_marg[i]);
            if (d > max_m) max_m = d;
        }
        uint32_t smis = 0u;
        for (uint32_t b = 0u; b < B; b++) if (sf[b] != z->ref_safe[b]) smis++;
        snprintf(note, nsz, "c_err=%.2e m_err=%.2e smis=%u", max_c, max_m, smis);
        return (max_c < 5.0e-4 && max_m < 1.0e-3 && smis == 0u);
    }
    case CVS_MPPI: {
        const cvs_mppi_state *mp = &s->mppi;
        const uint32_t B = mp->B, T = mp->T, n = mp->n, m = mp->m;
        const float *U = (const float *)(side == VS_OURS ? mp->U_o.contents : mp->U_b.contents);
        const float *X = (const float *)(side == VS_OURS ? mp->X_o.contents : mp->X_b.contents);
        const float *co = (const float *)(side == VS_OURS ? mp->cost_o.contents : mp->cost_b.contents);
        if (!cvs_all_finite(U, (size_t)B * T * m) ||
            !cvs_all_finite(X, (size_t)B * (T + 1u) * n) ||
            !cvs_all_finite(co, B)) {
            snprintf(note, nsz, "non-finite MPPI output");
            return 0;
        }
        double max_u = 0.0, max_c = 0.0;
        for (size_t i = 0u; i < (size_t)B * T * m; i++) {
            double d = fabs((double)U[i] - (double)mp->ref_U[i]);
            if (d > max_u) max_u = d;
        }
        for (uint32_t b = 0u; b < B; b++) {
            double rel = fabs((double)co[b] - (double)mp->ref_cost[b]) /
                         (fabs((double)mp->ref_cost[b]) + 1.0);
            if (rel > max_c) max_c = rel;
        }
        snprintf(note, nsz, "u_err=%.2e cost_rel=%.2e", max_u, max_c);
        return (max_u < 1.0e-3 && max_c < 1.0e-3);
    }
    }
    return 0;
}

static bm_status cvs_sample(void *vstate, int side, uint32_t calls, uint64_t *ns)
{
    const cvs_state *s = (const cvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? cvs_run_ours_once(s)
                                         : cvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_ctrl_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        bm_status st = cvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        cvs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "ctrl.hetero.riccati.f32") == 0) {
            kind = CVS_RICCATI; want_dims = 3;
        } else if (strcmp(request->name, "ctrl.hetero.lyapunov.f32") == 0) {
            kind = CVS_LYAP; want_dims = 2;
        } else if (strcmp(request->name, "ctrl.hetero.mpc_solve.f32") == 0) {
            kind = CVS_MPC; want_dims = 4;
        } else if (strcmp(request->name, "ctrl.hetero.balred.f32") == 0) {
            kind = CVS_BALRED; want_dims = 3;
        } else if (strcmp(request->name, "ctrl.hetero.zonotope_reach.f32") == 0) {
            kind = CVS_ZONO; want_dims = 4;
        } else if (strcmp(request->name, "ctrl.hetero.mppi.f32") == 0) {
            kind = CVS_MPPI; want_dims = 4;
        } else {
            snprintf(message, message_size, "unknown ctrl case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
                snprintf(message, message_size, "%s dimension %d out of bounds",
                         request->name, i);
                return BM_ERR_RANGE;
            }
        }

        cvs_state *s = (cvs_state *)calloc(1u, sizeof(cvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "OOM allocating ctrl vs state");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        uint64_t rng = 0x170C7B10ull ^ (uint64_t)kind * 0x9E3779B9ull;
        cvs_cand cands[CVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == CVS_RICCATI) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t m = (uint32_t)request->dims[2];
            bm_ctrl_riccati_params rp =
                bm_ctrl_riccati_params_default(B, n, m, BM_CTRL_TIME_DISCRETE);
            st = bm_ctrl_riccati_params_check(&rp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid riccati size %ux%ux%u", B, n, m);
                return st;
            }
            uint64_t ram = 2ull * (uint64_t)B * (3ull * n * n + 2ull * n * m + m * m) * 4ull;
            if (ram > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "riccati exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_riccati_state *r = &s->ric;
            s->has_riccati = 1;
            r->B = B; r->n = n; r->m = m; r->params = rp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &r->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_nn = (size_t)B * n * n * 4u, b_nm = (size_t)B * n * m * 4u, b_mm = (size_t)B * m * m * 4u;
            r->A_o = cvs_alloc_shared(b_nn); r->B_o = cvs_alloc_shared(b_nm);
            r->Q_o = cvs_alloc_shared(b_nn); r->R_o = cvs_alloc_shared(b_mm);
            r->P_o = cvs_alloc_shared(b_nn); r->K_o = cvs_alloc_shared(b_nm);
            r->A_b = cvs_alloc_shared(b_nn); r->B_b = cvs_alloc_shared(b_nm);
            r->Q_b = cvs_alloc_shared(b_nn); r->R_b = cvs_alloc_shared(b_mm);
            r->P_b = cvs_alloc_shared(b_nn); r->K_b = cvs_alloc_shared(b_nm);
            if (!r->A_o || !r->B_o || !r->Q_o || !r->R_o || !r->P_o || !r->K_o ||
                !r->A_b || !r->B_b || !r->Q_b || !r->R_b || !r->P_b || !r->K_b) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating riccati buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)r->A_o.contents + (size_t)b * n * n, n, 0.90, &rng);
                for (uint32_t i = 0u; i < n * m; i++)
                    ((float *)r->B_o.contents)[(size_t)b * n * m + i] = (float)((cvs_u01(&rng) - 0.5) * 0.6);
                cvs_make_spd((float *)r->Q_o.contents + (size_t)b * n * n, n, 1.0, &rng);
                cvs_make_spd((float *)r->R_o.contents + (size_t)b * m * m, m, 1.5, &rng);
            }
            memcpy(r->A_b.contents, r->A_o.contents, b_nn);
            memcpy(r->B_b.contents, r->B_o.contents, b_nm);
            memcpy(r->Q_b.contents, r->Q_o.contents, b_nn);
            memcpy(r->R_b.contents, r->R_o.contents, b_mm);
            r->has_mps = cvs_build_mps_riccati(r);
            if (r->has_mps) {
                cands[n_cands++] = CC_MPSG_EXL1;
                cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;
                cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_ACC_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(3u * b_nn + 2u * b_nm + b_mm);
            flops = (double)B * 10.0 * (14.0 * (double)n * n * n);
        } else if (kind == CVS_LYAP) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            bm_ctrl_lyap_params lp =
                bm_ctrl_lyap_params_default(B, n, n, BM_CTRL_LYAP_DISCRETE);
            st = bm_ctrl_lyap_params_check(&lp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid lyapunov size %ux%u", B, n);
                return st;
            }
            uint64_t ram = 2ull * (uint64_t)B * 3ull * n * n * 4ull;
            if (ram > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "lyapunov exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_lyap_state *l = &s->lyap;
            s->has_lyap = 1;
            l->B = B; l->n = n; l->params = lp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &l->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_nn = (size_t)B * n * n * 4u;
            l->A_o = cvs_alloc_shared(b_nn); l->Q_o = cvs_alloc_shared(b_nn); l->X_o = cvs_alloc_shared(b_nn);
            l->A_b = cvs_alloc_shared(b_nn); l->Q_b = cvs_alloc_shared(b_nn); l->X_b = cvs_alloc_shared(b_nn);
            if (!l->A_o || !l->Q_o || !l->X_o || !l->A_b || !l->Q_b || !l->X_b) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating lyapunov buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)l->A_o.contents + (size_t)b * n * n, n, 0.88, &rng);
                cvs_make_spd((float *)l->Q_o.contents + (size_t)b * n * n, n, 1.0, &rng);
            }
            memcpy(l->A_b.contents, l->A_o.contents, b_nn);
            memcpy(l->Q_b.contents, l->Q_o.contents, b_nn);
            l->has_mps = cvs_build_mps_lyap(l);
            if (l->has_mps) {
                cands[n_cands++] = CC_MPSG_EXL1;
                cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;
                cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_ACC_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = 3.0 * (double)b_nn;
            flops = (double)B * 10.0 * (6.0 * (double)n * n * n);
        } else if (kind == CVS_MPC) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t T = (uint32_t)request->dims[1];
            uint32_t n = (uint32_t)request->dims[2];
            uint32_t m = (uint32_t)request->dims[3];
            bm_ctrl_mpc_params mp = bm_ctrl_mpc_params_default(B, T, n, m);
            mp.max_iters = 60u;
            st = bm_ctrl_mpc_params_check(&mp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid mpc size %ux%ux%ux%u", B, T, n, m);
                return st;
            }
            uint64_t per_b = (3ull*n*n + n*m + m*m + 2ull*T*n + 2ull*T*m + 4ull*n + 2ull*m + (T + 1ull)*n) * 4ull;
            if (2ull * (uint64_t)B * per_b > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "mpc exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_mpc_state *ms = &s->mpc;
            s->has_mpc = 1;
            ms->B = B; ms->T = T; ms->n = n; ms->m = m; ms->params = mp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &ms->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_nn = (size_t)B*n*n*4u, b_nm = (size_t)B*n*m*4u, b_mm = (size_t)B*m*m*4u;
            size_t b_tn = (size_t)B*T*n*4u, b_tm = (size_t)B*T*m*4u, b_x = (size_t)B*(T+1u)*n*4u;
            size_t b_n = (size_t)B*n*4u, b_m = (size_t)B*m*4u;
            ms->A_o = cvs_alloc_shared(b_nn); ms->B_o = cvs_alloc_shared(b_nm);
            ms->c_o = cvs_alloc_shared(b_tn); ms->Q_o = cvs_alloc_shared(b_nn);
            ms->R_o = cvs_alloc_shared(b_mm); ms->Qf_o = cvs_alloc_shared(b_nn);
            ms->q_o = cvs_alloc_shared(b_tn); ms->r_o = cvs_alloc_shared(b_tm);
            ms->qf_o = cvs_alloc_shared(b_n); ms->x0_o = cvs_alloc_shared(b_n);
            ms->xmin_o = cvs_alloc_shared(b_n); ms->xmax_o = cvs_alloc_shared(b_n);
            ms->umin_o = cvs_alloc_shared(b_m); ms->umax_o = cvs_alloc_shared(b_m);
            ms->X_o = cvs_alloc_shared(b_x); ms->U_o = cvs_alloc_shared(b_tm);
            ms->A_b = cvs_alloc_shared(b_nn); ms->B_b = cvs_alloc_shared(b_nm);
            ms->c_b = cvs_alloc_shared(b_tn); ms->Q_b = cvs_alloc_shared(b_nn);
            ms->R_b = cvs_alloc_shared(b_mm); ms->Qf_b = cvs_alloc_shared(b_nn);
            ms->q_b = cvs_alloc_shared(b_tn); ms->r_b = cvs_alloc_shared(b_tm);
            ms->qf_b = cvs_alloc_shared(b_n); ms->x0_b = cvs_alloc_shared(b_n);
            ms->xmin_b = cvs_alloc_shared(b_n); ms->xmax_b = cvs_alloc_shared(b_n);
            ms->umin_b = cvs_alloc_shared(b_m); ms->umax_b = cvs_alloc_shared(b_m);
            ms->X_b = cvs_alloc_shared(b_x); ms->U_b = cvs_alloc_shared(b_tm);
            ms->ref_U = (float *)malloc(b_tm);
            ms->ws_per_thread = (size_t)T * (n*m + m*m + n + 3u*m) + 2u * (size_t)(T + 1u) * n;
            ms->ws_threads = (float *)malloc(CVS_CPU_THREADS * ms->ws_per_thread * 4u);
            if (!ms->A_o || !ms->B_o || !ms->c_o || !ms->Q_o || !ms->R_o || !ms->Qf_o ||
                !ms->q_o || !ms->r_o || !ms->qf_o || !ms->x0_o || !ms->xmin_o || !ms->xmax_o ||
                !ms->umin_o || !ms->umax_o || !ms->X_o || !ms->U_o ||
                !ms->A_b || !ms->B_b || !ms->c_b || !ms->Q_b || !ms->R_b || !ms->Qf_b ||
                !ms->q_b || !ms->r_b || !ms->qf_b || !ms->x0_b || !ms->xmin_b || !ms->xmax_b ||
                !ms->umin_b || !ms->umax_b || !ms->X_b || !ms->U_b ||
                !ms->ref_U || !ms->ws_threads) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating mpc buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)ms->A_o.contents + (size_t)b*n*n, n, 0.92, &rng);
                for (uint32_t i = 0u; i < n*m; i++)
                    ((float *)ms->B_o.contents)[(size_t)b*n*m+i] = (float)((cvs_u01(&rng)-0.5)*0.5);
                for (uint32_t i = 0u; i < T*n; i++) {
                    ((float *)ms->c_o.contents)[(size_t)b*T*n+i] = (float)((cvs_u01(&rng)-0.5)*0.02);
                    ((float *)ms->q_o.contents)[(size_t)b*T*n+i] = (float)((cvs_u01(&rng)-0.5)*0.2);
                }
                for (uint32_t i = 0u; i < T*m; i++)
                    ((float *)ms->r_o.contents)[(size_t)b*T*m+i] = (float)((cvs_u01(&rng)-0.5)*0.1);
                cvs_make_spd((float *)ms->Q_o.contents + (size_t)b*n*n, n, 1.5, &rng);
                cvs_make_spd((float *)ms->Qf_o.contents + (size_t)b*n*n, n, 2.5, &rng);
                cvs_make_spd((float *)ms->R_o.contents + (size_t)b*m*m, m, 0.8, &rng);
                for (uint32_t i = 0u; i < n; i++) {
                    ((float *)ms->qf_o.contents)[(size_t)b*n+i] = (float)((cvs_u01(&rng)-0.5)*0.2);
                    ((float *)ms->x0_o.contents)[(size_t)b*n+i] = (float)((cvs_u01(&rng)-0.5)*1.2);
                    ((float *)ms->xmin_o.contents)[(size_t)b*n+i] = -2.0f;
                    ((float *)ms->xmax_o.contents)[(size_t)b*n+i] =  2.0f;
                }
                for (uint32_t j = 0u; j < m; j++) {
                    ((float *)ms->umin_o.contents)[(size_t)b*m+j] = -0.35f;
                    ((float *)ms->umax_o.contents)[(size_t)b*m+j] =  0.35f;
                }
            }
            memcpy(ms->A_b.contents, ms->A_o.contents, b_nn);
            memcpy(ms->B_b.contents, ms->B_o.contents, b_nm);
            memcpy(ms->c_b.contents, ms->c_o.contents, b_tn);
            memcpy(ms->Q_b.contents, ms->Q_o.contents, b_nn);
            memcpy(ms->R_b.contents, ms->R_o.contents, b_mm);
            memcpy(ms->Qf_b.contents, ms->Qf_o.contents, b_nn);
            memcpy(ms->q_b.contents, ms->q_o.contents, b_tn);
            memcpy(ms->r_b.contents, ms->r_o.contents, b_tm);
            memcpy(ms->qf_b.contents, ms->qf_o.contents, b_n);
            memcpy(ms->x0_b.contents, ms->x0_o.contents, b_n);
            memcpy(ms->xmin_b.contents, ms->xmin_o.contents, b_n);
            memcpy(ms->xmax_b.contents, ms->xmax_o.contents, b_n);
            memcpy(ms->umin_b.contents, ms->umin_o.contents, b_m);
            memcpy(ms->umax_b.contents, ms->umax_o.contents, b_m);
            // Reference solution on CPU
            st = bm_cpu_ctrl_mpc_solve_f32(
                (const float *)ms->A_o.contents, (const float *)ms->B_o.contents,
                (const float *)ms->c_o.contents, (const float *)ms->Q_o.contents,
                (const float *)ms->R_o.contents, (const float *)ms->Qf_o.contents,
                (const float *)ms->q_o.contents, (const float *)ms->r_o.contents,
                (const float *)ms->qf_o.contents, (const float *)ms->x0_o.contents,
                (const float *)ms->xmin_o.contents, (const float *)ms->xmax_o.contents,
                (const float *)ms->umin_o.contents, (const float *)ms->umax_o.contents,
                (float *)ms->X_b.contents, ms->ref_U, NULL, NULL, &ms->params, NULL);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "mpc reference failed");
                return st;
            }
            cands[n_cands++] = CC_GCD_10C;
            cands[n_cands++] = CC_ACC_10C;
            bytes = (double)((size_t)B * per_b);
            flops = (double)B * (double)T * (6.0*(double)n*n*n + 40.0*(4.0*(double)n*n + 4.0*(double)n*m));
        } else if (kind == CVS_BALRED) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t n = (uint32_t)request->dims[1];
            uint32_t r = (uint32_t)request->dims[2];
            uint32_t p = n < 4u ? n : 4u, q = p;
            bm_ctrl_balred_params bp =
                bm_ctrl_balred_params_default(B, n, p, q, r, BM_CTRL_TIME_DISCRETE);
            st = bm_ctrl_balred_params_check(&bp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid balred size %ux%ux%u", B, n, r);
                return st;
            }
            uint64_t ram = 2ull * (uint64_t)B * ((uint64_t)n*n + n*p + q*n + r*r + r*p + q*r + n) * 4ull;
            if (ram > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "balred exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_balred_state *bl = &s->bal;
            s->has_balred = 1;
            bl->B = B; bl->n = n; bl->p = p; bl->q = q; bl->r = r; bl->params = bp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &bl->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_nn = (size_t)B*n*n*4u, b_np = (size_t)B*n*p*4u, b_qn = (size_t)B*q*n*4u;
            size_t b_rr = (size_t)B*r*r*4u, b_rp = (size_t)B*r*p*4u, b_qr = (size_t)B*q*r*4u, b_h = (size_t)B*n*4u;
            bl->A_o = cvs_alloc_shared(b_nn); bl->B_o = cvs_alloc_shared(b_np); bl->C_o = cvs_alloc_shared(b_qn);
            bl->Ar_o = cvs_alloc_shared(b_rr); bl->Br_o = cvs_alloc_shared(b_rp); bl->Cr_o = cvs_alloc_shared(b_qr);
            bl->hsv_o = cvs_alloc_shared(b_h);
            bl->A_b = cvs_alloc_shared(b_nn); bl->B_b = cvs_alloc_shared(b_np); bl->C_b = cvs_alloc_shared(b_qn);
            bl->Ar_b = cvs_alloc_shared(b_rr); bl->Br_b = cvs_alloc_shared(b_rp); bl->Cr_b = cvs_alloc_shared(b_qr);
            bl->hsv_b = cvs_alloc_shared(b_h);
            bl->ref_hsv = (float *)malloc(b_h);
            __LAPACK_int ni = (__LAPACK_int)n, lwk = -1, info = 0;
            float wkq = 0.0f;
            __LAPACK_int iwk[8 * 32];
            sgesdd_("A", &ni, &ni, NULL, &ni, NULL, NULL, &ni, NULL, &ni, &wkq, &lwk, iwk, &info);
            bl->lap_lwork = (wkq > 4096.0f ? (__LAPACK_int)wkq : 4096);
            bl->lap_work = (float *)malloc(CVS_CPU_THREADS * (size_t)bl->lap_lwork * 4u);
            bl->lap_iwork = (__LAPACK_int *)malloc(CVS_CPU_THREADS * 8u * 32u * sizeof(__LAPACK_int));
            if (!bl->A_o || !bl->B_o || !bl->C_o || !bl->Ar_o || !bl->Br_o || !bl->Cr_o || !bl->hsv_o ||
                !bl->A_b || !bl->B_b || !bl->C_b || !bl->Ar_b || !bl->Br_b || !bl->Cr_b || !bl->hsv_b ||
                !bl->ref_hsv || !bl->lap_work || !bl->lap_iwork) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating balred buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)bl->A_o.contents + (size_t)b*n*n, n, 0.85, &rng);
                for (uint32_t i = 0u; i < n * p; i++)
                    ((float *)bl->B_o.contents)[(size_t)b*n*p+i] = (float)((cvs_u01(&rng)-0.5)*1.2);
                for (uint32_t i = 0u; i < q * n; i++)
                    ((float *)bl->C_o.contents)[(size_t)b*q*n+i] = (float)((cvs_u01(&rng)-0.5)*1.2);
            }
            memcpy(bl->A_b.contents, bl->A_o.contents, b_nn);
            memcpy(bl->B_b.contents, bl->B_o.contents, b_np);
            memcpy(bl->C_b.contents, bl->C_o.contents, b_qn);
            st = bm_cpu_ctrl_balred_f32(
                (const float *)bl->A_o.contents, (const float *)bl->B_o.contents,
                (const float *)bl->C_o.contents, (float *)bl->Ar_b.contents,
                (float *)bl->Br_b.contents, (float *)bl->Cr_b.contents,
                bl->ref_hsv, &bl->params, NULL);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "balred reference failed");
                return st;
            }
            cands[n_cands++] = CC_LAP_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(b_nn + b_np + b_qn + b_rr + b_rp + b_qr + b_h);
            flops = (double)B * (120.0 * (double)n * n * n);
        } else if (kind == CVS_ZONO) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t T = (uint32_t)request->dims[1];
            uint32_t n = (uint32_t)request->dims[2];
            uint32_t g = (uint32_t)request->dims[3];
            uint32_t m = n < 4u ? n : 4u;
            uint32_t gu = g < 4u ? g : 4u, gw = g < 4u ? g : 4u;
            uint32_t nh = 2u * n;
            bm_ctrl_zonotope_params zp = bm_ctrl_zonotope_params_default(B, T, n, m, g, g);
            zp.gu = gu; zp.gw = gw; zp.n_halfspaces = nh;
            st = bm_ctrl_zonotope_params_check(&zp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid zonotope size %ux%ux%ux%u", B, T, n, g);
                return st;
            }
            uint64_t b_co = (uint64_t)B * (T + 1u) * n * 4ull;
            uint64_t b_Go = (uint64_t)B * (T + 1u) * n * g * 4ull;
            uint64_t b_mg = (uint64_t)B * (T + 1u) * nh * 4ull;
            uint64_t b_in = (uint64_t)B * ((uint64_t)n*n + n*m + n + n*g + m*gu + n*gw + nh*n + nh + 1ull) * 4ull;
            uint64_t ws_pt = (uint64_t)n * (gu + gw) + (uint64_t)n * (g + gu + gw) + (uint64_t)nh * g;
            uint64_t ram = 2ull * (b_co + b_Go + b_mg + b_in) + b_co + b_mg + (uint64_t)B * 4ull +
                           (uint64_t)CVS_CPU_THREADS * ws_pt * 4ull;
            if (ram > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "zonotope exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_zono_state *z = &s->zono;
            s->has_zono = 1;
            z->B = B; z->T = T; z->n = n; z->m = m; z->g0 = g; z->gu = gu;
            z->gw = gw; z->mg = g; z->nh = nh; z->params = zp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &z->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_A = (size_t)B*n*n*4u, b_Bm = (size_t)B*n*m*4u, b_c0 = (size_t)B*n*4u;
            size_t b_G0 = (size_t)B*n*g*4u, b_Gu = (size_t)B*m*gu*4u, b_Gw = (size_t)B*n*gw*4u;
            size_t b_H = (size_t)B*nh*n*4u, b_h = (size_t)B*nh*4u, b_sf = (size_t)B*4u;
            z->A_o = cvs_alloc_shared(b_A); z->B_o = cvs_alloc_shared(b_Bm);
            z->c0_o = cvs_alloc_shared(b_c0); z->G0_o = cvs_alloc_shared(b_G0);
            z->Gu_o = cvs_alloc_shared(b_Gu); z->Gw_o = cvs_alloc_shared(b_Gw);
            z->H_o = cvs_alloc_shared(b_H); z->h_o = cvs_alloc_shared(b_h);
            z->co_o = cvs_alloc_shared((size_t)b_co); z->Go_o = cvs_alloc_shared((size_t)b_Go);
            z->marg_o = cvs_alloc_shared((size_t)b_mg); z->safe_o = cvs_alloc_shared(b_sf);
            z->A_b = cvs_alloc_shared(b_A); z->B_b = cvs_alloc_shared(b_Bm);
            z->c0_b = cvs_alloc_shared(b_c0); z->G0_b = cvs_alloc_shared(b_G0);
            z->Gu_b = cvs_alloc_shared(b_Gu); z->Gw_b = cvs_alloc_shared(b_Gw);
            z->H_b = cvs_alloc_shared(b_H); z->h_b = cvs_alloc_shared(b_h);
            z->co_b = cvs_alloc_shared((size_t)b_co); z->Go_b = cvs_alloc_shared((size_t)b_Go);
            z->marg_b = cvs_alloc_shared((size_t)b_mg); z->safe_b = cvs_alloc_shared(b_sf);
            z->ref_c = (float *)malloc((size_t)b_co);
            z->ref_marg = (float *)malloc((size_t)b_mg);
            z->ref_safe = (uint32_t *)malloc(b_sf);
            z->ws_per_thread = (size_t)n * (gu + gw) + (size_t)n * (g + gu + gw) + (size_t)nh * g;
            z->ws_threads = (float *)malloc(CVS_CPU_THREADS * z->ws_per_thread * 4u);
            if (!z->A_o || !z->B_o || !z->c0_o || !z->G0_o || !z->Gu_o || !z->Gw_o ||
                !z->H_o || !z->h_o || !z->co_o || !z->Go_o || !z->marg_o || !z->safe_o ||
                !z->A_b || !z->B_b || !z->c0_b || !z->G0_b || !z->Gu_b || !z->Gw_b ||
                !z->H_b || !z->h_b || !z->co_b || !z->Go_b || !z->marg_b || !z->safe_b ||
                !z->ref_c || !z->ref_marg || !z->ref_safe || !z->ws_threads) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating zonotope buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)z->A_o.contents + (size_t)b*n*n, n, 0.88, &rng);
                for (uint32_t i = 0u; i < n*m; i++)
                    ((float *)z->B_o.contents)[(size_t)b*n*m+i] = (float)((cvs_u01(&rng)-0.5)*0.4);
                for (uint32_t i = 0u; i < n; i++)
                    ((float *)z->c0_o.contents)[(size_t)b*n+i] = (float)(cvs_u01(&rng)-0.5);
                for (uint32_t i = 0u; i < n*g; i++)
                    ((float *)z->G0_o.contents)[(size_t)b*n*g+i] = (float)((cvs_u01(&rng)-0.5)*0.12);
                for (uint32_t i = 0u; i < m*gu; i++)
                    ((float *)z->Gu_o.contents)[(size_t)b*m*gu+i] = (float)((cvs_u01(&rng)-0.5)*0.08);
                for (uint32_t i = 0u; i < n*gw; i++)
                    ((float *)z->Gw_o.contents)[(size_t)b*n*gw+i] = (float)((cvs_u01(&rng)-0.5)*0.03);
                for (uint32_t r0 = 0u; r0 < nh; r0++) {
                    for (uint32_t i = 0u; i < n; i++)
                        ((float *)z->H_o.contents)[((size_t)b*nh+r0)*n+i] = (float)(cvs_u01(&rng)-0.5);
                    ((float *)z->h_o.contents)[(size_t)b*nh+r0] = 6.0f;
                }
            }
            memcpy(z->A_b.contents, z->A_o.contents, b_A);
            memcpy(z->B_b.contents, z->B_o.contents, b_Bm);
            memcpy(z->c0_b.contents, z->c0_o.contents, b_c0);
            memcpy(z->G0_b.contents, z->G0_o.contents, b_G0);
            memcpy(z->Gu_b.contents, z->Gu_o.contents, b_Gu);
            memcpy(z->Gw_b.contents, z->Gw_o.contents, b_Gw);
            memcpy(z->H_b.contents, z->H_o.contents, b_H);
            memcpy(z->h_b.contents, z->h_o.contents, b_h);
            st = bm_cpu_ctrl_zonotope_reach_f32(
                (const float *)z->A_o.contents, (const float *)z->B_o.contents,
                (const float *)z->c0_o.contents, (const float *)z->G0_o.contents,
                NULL, (const float *)z->Gu_o.contents, NULL, (const float *)z->Gw_o.contents,
                (const float *)z->H_o.contents, (const float *)z->h_o.contents,
                z->ref_c, (float *)z->Go_b.contents, z->ref_marg, z->ref_safe,
                &z->params, NULL);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "zonotope reference failed");
                return st;
            }
            z->has_mps = cvs_build_mps_zono(z);
            if (z->has_mps) {
                cands[n_cands++] = CC_MPSG_EXL1;
                cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;
                cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_ACC_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(b_A + b_Bm + b_G0 + b_co + b_Go + b_mg);
            flops = (double)B * (double)T * (2.0*(double)n*n*g + 2.0*(double)nh*n*g);
        } else {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t K = (uint32_t)request->dims[1];
            uint32_t T = (uint32_t)request->dims[2];
            uint32_t n = (uint32_t)request->dims[3];
            uint32_t m = n < 4u ? n : 4u, nobs = 4u;
            bm_ctrl_mppi_params pp = bm_ctrl_mppi_params_default(B, K, T, n, m);
            pp.n_obstacles = nobs; pp.n_iters = 2u; pp.noise_std = 0.35f; pp.lambda = 1.0f;
            st = bm_ctrl_mppi_params_check(&pp);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "invalid mppi size %ux%ux%ux%u", B, K, T, n);
                return st;
            }
            size_t ws_pt = 2u * (size_t)K + 5u * (size_t)K * T * m;
            uint64_t ram = (uint64_t)CVS_CPU_THREADS * ws_pt * 4ull +
                           2ull * (uint64_t)B * ((uint64_t)n*n*2u + n*m + m*m + (T+1u)*n + T*m) * 4ull;
            if (ram > CVS_MAX_RAM_BYTES) {
                cvs_release(s);
                snprintf(message, message_size, "mppi exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            cvs_mppi_state *mp = &s->mppi;
            s->has_mppi = 1;
            mp->B = B; mp->K = K; mp->T = T; mp->n = n; mp->m = m; mp->n_obs = nobs;
            mp->params = pp;
            st = bm_gpu_ctrl_create((__bridge void *)g_cvs_dev, (__bridge void *)g_cvs_q,
                                    BM_CTRL_HETERO, &mp->ctx, message, message_size);
            if (st != BM_OK) { cvs_release(s); return st; }
            size_t b_nn = (size_t)B*n*n*4u, b_nm = (size_t)B*n*m*4u, b_mm = (size_t)B*m*m*4u;
            size_t b_n = (size_t)B*n*4u, b_obs = (size_t)B*nobs*16u;
            size_t b_U = (size_t)B*T*m*4u, b_X = (size_t)B*(T+1u)*n*4u, b_co = (size_t)B*4u;
            mp->A_o = cvs_alloc_shared(b_nn); mp->B_o = cvs_alloc_shared(b_nm);
            mp->Q_o = cvs_alloc_shared(b_nn); mp->R_o = cvs_alloc_shared(b_mm);
            mp->x0_o = cvs_alloc_shared(b_n); mp->obs_o = cvs_alloc_shared(b_obs);
            mp->U_o = cvs_alloc_shared(b_U); mp->X_o = cvs_alloc_shared(b_X); mp->cost_o = cvs_alloc_shared(b_co);
            mp->A_b = cvs_alloc_shared(b_nn); mp->B_b = cvs_alloc_shared(b_nm);
            mp->Q_b = cvs_alloc_shared(b_nn); mp->R_b = cvs_alloc_shared(b_mm);
            mp->x0_b = cvs_alloc_shared(b_n); mp->obs_b = cvs_alloc_shared(b_obs);
            mp->U_b = cvs_alloc_shared(b_U); mp->X_b = cvs_alloc_shared(b_X); mp->cost_b = cvs_alloc_shared(b_co);
            mp->ref_U = (float *)malloc(b_U);
            mp->ref_cost = (float *)malloc(b_co);
            mp->ws_per_thread = ws_pt;
            mp->ws_threads = (float *)malloc(CVS_CPU_THREADS * ws_pt * 4u);
            if (!mp->A_o || !mp->B_o || !mp->Q_o || !mp->R_o || !mp->x0_o || !mp->obs_o ||
                !mp->U_o || !mp->X_o || !mp->cost_o ||
                !mp->A_b || !mp->B_b || !mp->Q_b || !mp->R_b || !mp->x0_b || !mp->obs_b ||
                !mp->U_b || !mp->X_b || !mp->cost_b || !mp->ref_U || !mp->ref_cost || !mp->ws_threads) {
                cvs_release(s);
                snprintf(message, message_size, "OOM allocating mppi buffers");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                cvs_make_stable_discrete((float *)mp->A_o.contents + (size_t)b*n*n, n, 0.90, &rng);
                for (uint32_t i = 0u; i < n*m; i++)
                    ((float *)mp->B_o.contents)[(size_t)b*n*m+i] = (float)((cvs_u01(&rng)-0.5)*0.5);
                cvs_make_spd((float *)mp->Q_o.contents + (size_t)b*n*n, n, 1.5, &rng);
                cvs_make_spd((float *)mp->R_o.contents + (size_t)b*m*m, m, 0.8, &rng);
                for (uint32_t i = 0u; i < n; i++)
                    ((float *)mp->x0_o.contents)[(size_t)b*n+i] = (float)((cvs_u01(&rng)-0.5)*1.5);
                for (uint32_t o = 0u; o < nobs; o++) {
                    float *ob = (float *)mp->obs_o.contents + ((size_t)b*nobs + o)*4u;
                    ob[0] = (float)((cvs_u01(&rng)-0.5)*1.2);
                    ob[1] = (float)((cvs_u01(&rng)-0.5)*1.2);
                    ob[2] = 0.45f; ob[3] = 25.0f;
                }
            }
            memcpy(mp->A_b.contents, mp->A_o.contents, b_nn);
            memcpy(mp->B_b.contents, mp->B_o.contents, b_nm);
            memcpy(mp->Q_b.contents, mp->Q_o.contents, b_nn);
            memcpy(mp->R_b.contents, mp->R_o.contents, b_mm);
            memcpy(mp->x0_b.contents, mp->x0_o.contents, b_n);
            memcpy(mp->obs_b.contents, mp->obs_o.contents, b_obs);
            st = bm_cpu_ctrl_mppi_f32(
                (const float *)mp->A_o.contents, (const float *)mp->B_o.contents, NULL,
                (const float *)mp->Q_o.contents, (const float *)mp->R_o.contents, NULL,
                (const float *)mp->x0_o.contents, NULL, NULL, NULL, NULL,
                (const float *)mp->obs_o.contents, mp->ref_U, (float *)mp->X_b.contents,
                mp->ref_cost, &mp->params, NULL);
            if (st != BM_OK) {
                cvs_release(s);
                snprintf(message, message_size, "mppi reference failed");
                return st;
            }
            cands[n_cands++] = CC_VFORCE_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(2u*b_nn + b_nm + b_mm + b_n + b_obs + b_U + b_X + b_co);
            flops = (double)B * (double)K * (double)T * (double)pp.n_iters *
                    (4.0*(double)n*n + 4.0*(double)n*m + 30.0*(double)m);
        }

        // Run ours once, apply optional corrupt, and verify
        st = cvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            cvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) cvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] =
            cvs_verify_side(s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, keep fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            cvs_cand c = cands[ci];
            bm_status cs = cvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && cvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < CVS_TRIAL_WARM_NS) {
                    if (cvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[CVS_TRIAL_SAMPLES];
                for (int r = 0; r < CVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = cvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, CVS_TRIAL_SAMPLES, sizeof(double), cvs_cmp_double);
                    med = ts[CVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", cvs_cand_name(c), med);
                double sh = cvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", cvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size, "all base candidates failed verification");
            cvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = cvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            cvs_release(s);
            return st;
        }
        if (request->corrupt == VS_BASE) cvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] =
            cvs_verify_side(s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)cvs_run_ours_once(s);

        pair->state = s;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", cvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
