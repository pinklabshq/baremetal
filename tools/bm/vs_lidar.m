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
#include <time.h>

#include "vs.h"

#include <baremetal/lidar.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Apple baselines in this file are written against Accelerate, MPSGraph and
// GCD only; the library is called for "ours" alone.

#define LVS_CPU_THREADS 10u
#define LVS_TRIAL_SAMPLES 3
#define LVS_TRIAL_WARM_NS 15000000ull
#define LVS_SPIN_TIMEOUT_NS 60000000000ull
#define LVS_MAX_CANDS 8
#define LVS_MAX_RAM_BYTES (6ull << 30)
#define LVS_GROUND_REFINE 2u
#define LVS_GROUND_TAU 0.1f
#define LVS_PILLAR_GRID 128u
#define LVS_PILLAR_CAP 32u
#define LVS_WAVE_ITERS 20u
#define LVS_COUNT_BLOCK 2048u

typedef enum lvs_kind {
    LVS_GROUND = 0,
    LVS_FPFH = 1,
    LVS_NDT = 2,
    LVS_GICP = 3,
    LVS_PILLAR = 4,
    LVS_WAVE = 5,
} lvs_kind;

typedef enum lvs_cand {
    LC_GCD_10C = 0,
    LC_CBLAS_10C = 1,
    LC_VFORCE_10C = 2,
    LC_VFLAPACK_10C = 3,
    LC_LAPACK_10C = 4,
    LC_MPSG_EXL1 = 5,
    LC_MPSG_EXL0 = 6,
    LC_MPSG_L1 = 7,
    LC_MPSG_L0 = 8,
} lvs_cand;

static id<MTLDevice> g_lvs_dev;
static id<MTLCommandQueue> g_lvs_q;
static id<MTLSharedEvent> g_lvs_ev;
static uint64_t g_lvs_sig;

static bm_status lvs_open_metal(char *message, size_t message_size)
{
    if (g_lvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size, "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_lvs_dev = dev;
    g_lvs_q = q;
    g_lvs_ev = ev;
    return BM_OK;
}

static const char *lvs_cand_name(lvs_cand c)
{
    switch (c) {
    case LC_GCD_10C: return "gcd.10c";
    case LC_CBLAS_10C: return "cblas.10c";
    case LC_VFORCE_10C: return "vforce.10c";
    case LC_VFLAPACK_10C: return "vforce+lapack.10c";
    case LC_LAPACK_10C: return "lapack.10c";
    case LC_MPSG_EXL1: return "mpsg.exl1";
    case LC_MPSG_EXL0: return "mpsg.exl0";
    case LC_MPSG_L1: return "mpsg.l1.ev";
    case LC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int lvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double lvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> lvs_alloc(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_lvs_dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static inline bm_lidar_buf lvs_buf(id<MTLBuffer> b)
{
    bm_lidar_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_lidar_buf lvs_null(void)
{
    bm_lidar_buf r = {NULL, 0u};
    return r;
}

static double lvs_max_abs(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double lvs_max_rel(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]) / (1.0 + fabs((double)b[i]));
        if (d > mx) mx = d;
    }
    return mx;
}

static bm_status lvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_lvs_sig;
    [mcb encodeSignalEvent:g_lvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    while (g_lvs_ev.signaledValue < sig) {
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 > LVS_SPIN_TIMEOUT_NS) {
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

typedef struct lvs_mps {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feed_map;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *result_map;
    NSArray<MPSGraphTensorData *> *ex1_in, *ex1_out, *ex0_in, *ex0_out;
} lvs_mps;

static void lvs_mps_clear(lvs_mps *b)
{
    b->g = nil;
    b->feeds = nil;
    b->targets = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->feed_map = nil;
    b->result_map = nil;
    b->ex1_in = nil;
    b->ex1_out = nil;
    b->ex0_in = nil;
    b->ex0_out = nil;
}

static NSArray<MPSGraphTensorData *> *lvs_order(NSArray<MPSGraphTensor *> *ts,
                                                NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *m)
{
    NSMutableArray<MPSGraphTensorData *> *a = [NSMutableArray arrayWithCapacity:ts.count];
    for (MPSGraphTensor *t in ts) [a addObject:m[t]];
    return a;
}

// Compiles both optimization levels and binds the tensor data once.
static int lvs_mps_compile(lvs_mps *b, MPSGraph *g, NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *types,
                           NSArray<MPSGraphTensor *> *targets,
                           NSArray<MPSGraphTensorData *> *in_data,
                           NSArray<MPSGraphTensorData *> *out_data)
{
    lvs_mps_clear(b);
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fm =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rm =
        [NSMutableDictionary dictionaryWithCapacity:targets.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) {
        fd[feeds[i]] = types[i];
        fm[feeds[i]] = in_data[i];
    }
    for (NSUInteger i = 0u; i < targets.count; i++) rm[targets[i]] = out_data[i];
    b->feed_map = fm;
    b->result_map = rm;
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_lvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev feeds:fd targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fd targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        lvs_mps_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        lvs_mps_clear(b);
        return 0;
    }
    b->ex1_in = lvs_order(b->ex_l1.feedTensors, fm);
    b->ex1_out = lvs_order(b->ex_l1.targetTensors, rm);
    b->ex0_in = lvs_order(b->ex_l0.feedTensors, fm);
    b->ex0_out = lvs_order(b->ex_l0.targetTensors, rm);
    return 1;
}

static bm_status lvs_mps_run(const lvs_mps *b, lvs_cand cand)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_lvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (cand == LC_MPSG_EXL1) {
            [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:b->ex1_in
                               resultsArray:b->ex1_out executionDescriptor:nil];
        } else if (cand == LC_MPSG_EXL0) {
            [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:b->ex0_in
                               resultsArray:b->ex0_out executionDescriptor:nil];
        } else {
            [b->g encodeToCommandBuffer:mcb feeds:b->feed_map targetOperations:nil
                      resultsDictionary:b->result_map
                    executionDescriptor:(cand == LC_MPSG_L1 ? b->ed_l1 : b->ed_l0)];
        }
        return lvs_wait_mps_cb(mcb);
    }
}

static inline uint32_t lvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float lvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(lvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

static inline float lvs_randn(uint32_t *s)
{
    float a = lvs_randf(s, 1.0e-7f, 1.0f), b = lvs_randf(s, 0.0f, 1.0f);
    return sqrtf(-2.0f * logf(a)) * cosf(6.2831853f * b);
}

// ---------------------------------------------------------------------------
// Benchmark State Shared Across All Six LiDAR Cases
// ---------------------------------------------------------------------------

typedef struct lvs_state {
    lvs_kind kind;
    lvs_cand best_cand;
    uint32_t d0, d1, d2;
    bm_gpu_lidar *ctx;

    bm_lidar_ground_params gp;
    bm_lidar_fpfh_params fp;
    bm_lidar_ndt_params np;
    bm_lidar_gicp_params cp;
    bm_lidar_pillar_params pp;
    bm_lidar_waveform_params wp;

    // Shared inputs, our outputs, base outputs.
    id<MTLBuffer> in0, in1, in2, in3;
    id<MTLBuffer> o0, o1;
    id<MTLBuffer> b0, b1;
    // MPSGraph-only side inputs (hypothesis triples, scratch).
    id<MTLBuffer> m0, m1;
    float *ref0, *ref1;
    size_t n0, n1;

    void *ws_base;
    size_t ws_stride;

    int has_mps;
    lvs_mps mps;
} lvs_state;

static void lvs_release(void *vstate)
{
    if (vstate == NULL) return;
    @autoreleasepool {
        lvs_state *s = (lvs_state *)vstate;
        if (s->ctx) bm_gpu_lidar_free(s->ctx);
        s->in0 = s->in1 = s->in2 = s->in3 = nil;
        s->o0 = s->o1 = s->b0 = s->b1 = nil;
        s->m0 = s->m1 = nil;
        lvs_mps_clear(&s->mps);
        free(s->ref0);
        free(s->ref1);
        free(s->ws_base);
        free(s);
    }
}

#define LVS_RANGE(n, tid, lo, hi)                                              \
    uint32_t lo = (uint32_t)(((uint64_t)(n) * (tid)) / LVS_CPU_THREADS);         \
    uint32_t hi = (uint32_t)(((uint64_t)(n) * ((tid) + 1u)) / LVS_CPU_THREADS)

// Symmetric 3x3 eigenvector of the smallest eigenvalue by cyclic Jacobi
// (double); returns the ascending eigenvalues in w.
static void lvs_eig3_min(double *A, double *w, double *nv)
{
    double V[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sweep = 0; sweep < 12; sweep++) {
        for (int pp = 0; pp < 2; pp++) {
            for (int qq = pp + 1; qq < 3; qq++) {
                double apq = A[pp * 3 + qq];
                if (apq == 0.0) continue;
                double th = (A[qq * 3 + qq] - A[pp * 3 + pp]) / (2.0 * apq);
                double t = (th >= 0.0 ? 1.0 : -1.0) / (fabs(th) + sqrt(th * th + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0), sn = t * c;
                for (int k = 0; k < 3; k++) {
                    double akp = A[k * 3 + pp], akq = A[k * 3 + qq];
                    A[k * 3 + pp] = c * akp - sn * akq;
                    A[k * 3 + qq] = sn * akp + c * akq;
                }
                for (int k = 0; k < 3; k++) {
                    double apk = A[pp * 3 + k], aqk = A[qq * 3 + k];
                    A[pp * 3 + k] = c * apk - sn * aqk;
                    A[qq * 3 + k] = sn * apk + c * aqk;
                }
                for (int k = 0; k < 3; k++) {
                    double vkp = V[k * 3 + pp], vkq = V[k * 3 + qq];
                    V[k * 3 + pp] = c * vkp - sn * vkq;
                    V[k * 3 + qq] = sn * vkp + c * vkq;
                }
            }
        }
    }
    double l[3] = {A[0], A[4], A[8]};
    int o[3] = {0, 1, 2};
    for (int a = 0; a < 3; a++) {
        for (int b = a + 1; b < 3; b++) {
            if (l[o[b]] < l[o[a]]) {
                int t = o[a];
                o[a] = o[b];
                o[b] = t;
            }
        }
    }
    for (int a = 0; a < 3; a++) w[a] = l[o[a]];
    double x = V[0 * 3 + o[0]], y = V[1 * 3 + o[0]], z = V[2 * 3 + o[0]];
    double len = sqrt(x * x + y * y + z * z);
    nv[0] = x / len;
    nv[1] = y / len;
    nv[2] = z / len;
}

static void lvs_rodrigues(const double *w, double *R)
{
    double th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2], th = sqrt(th2);
    double A = th < 1.0e-8 ? 1.0 : sin(th) / th;
    double B = th < 1.0e-8 ? 0.5 : (1.0 - cos(th)) / th2;
    double K[9] = {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0};
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double k2 = 0.0;
            for (int c = 0; c < 3; c++) k2 += K[a * 3 + c] * K[c * 3 + b];
            R[a * 3 + b] = (a == b ? 1.0 : 0.0) + A * K[a * 3 + b] + B * k2;
        }
    }
}

// T <- exp(xi) T on SE(3), then Gram-Schmidt on the rotation rows.
static void lvs_se3_update(double *R, double *t, const double *xi)
{
    double th2 = xi[0] * xi[0] + xi[1] * xi[1] + xi[2] * xi[2], th = sqrt(th2);
    double B = th < 1.0e-6 ? 0.5 - th2 / 24.0 : (1.0 - cos(th)) / th2;
    double C = th < 1.0e-6 ? 1.0 / 6.0 - th2 / 120.0 : (th - sin(th)) / (th2 * th);
    double E[9], K[9] = {0, -xi[2], xi[1], xi[2], 0, -xi[0], -xi[1], xi[0], 0}, V[9];
    lvs_rodrigues(xi, E);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            double k2 = 0.0;
            for (int c = 0; c < 3; c++) k2 += K[a * 3 + c] * K[c * 3 + b];
            V[a * 3 + b] = (a == b ? 1.0 : 0.0) + B * K[a * 3 + b] + C * k2;
        }
    }
    double Rn[9], tn[3];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) {
            Rn[a * 3 + b] = E[a * 3] * R[b] + E[a * 3 + 1] * R[3 + b] + E[a * 3 + 2] * R[6 + b];
        }
        tn[a] = E[a * 3] * t[0] + E[a * 3 + 1] * t[1] + E[a * 3 + 2] * t[2] + V[a * 3] * xi[3] +
                V[a * 3 + 1] * xi[4] + V[a * 3 + 2] * xi[5];
    }
    double n0 = sqrt(Rn[0] * Rn[0] + Rn[1] * Rn[1] + Rn[2] * Rn[2]);
    for (int k = 0; k < 3; k++) Rn[k] /= n0;
    double d = Rn[0] * Rn[3] + Rn[1] * Rn[4] + Rn[2] * Rn[5];
    for (int k = 0; k < 3; k++) Rn[3 + k] -= d * Rn[k];
    double n1 = sqrt(Rn[3] * Rn[3] + Rn[4] * Rn[4] + Rn[5] * Rn[5]);
    for (int k = 0; k < 3; k++) Rn[3 + k] /= n1;
    Rn[6] = Rn[1] * Rn[5] - Rn[2] * Rn[4];
    Rn[7] = Rn[2] * Rn[3] - Rn[0] * Rn[5];
    Rn[8] = Rn[0] * Rn[4] - Rn[1] * Rn[3];
    memcpy(R, Rn, sizeof Rn);
    memcpy(t, tn, sizeof tn);
}

// Damped 6x6 solve (H + lam diag H) x = -g: own Cholesky, or LAPACK dposv.
static int lvs_solve6(const double *H, const double *g, double lam, double *x, int use_lapack)
{
    double A[36], b[6];
    for (int i = 0; i < 36; i++) A[i] = H[i];
    for (int i = 0; i < 6; i++) {
        A[i * 7] = H[i * 7] * (1.0 + lam);
        b[i] = -g[i];
    }
    if (use_lapack) {
        __LAPACK_int n = 6, nrhs = 1, lda = 6, ldb = 6, info = 0;
        char uplo = 'L';
        dposv_(&uplo, &n, &nrhs, A, &lda, b, &ldb, &info);
        if (info != 0) return 0;
        for (int i = 0; i < 6; i++) x[i] = b[i];
    } else {
        for (int j = 0; j < 6; j++) {
            double d = A[j * 7];
            for (int k = 0; k < j; k++) d -= A[j * 6 + k] * A[j * 6 + k];
            if (!(d > 0.0)) return 0;
            double l = sqrt(d);
            A[j * 7] = l;
            for (int i = j + 1; i < 6; i++) {
                double v = A[i * 6 + j];
                for (int k = 0; k < j; k++) v -= A[i * 6 + k] * A[j * 6 + k];
                A[i * 6 + j] = v / l;
            }
        }
        for (int i = 0; i < 6; i++) {
            double v = b[i];
            for (int k = 0; k < i; k++) v -= A[i * 6 + k] * x[k];
            x[i] = v / A[i * 7];
        }
        for (int i = 5; i >= 0; i--) {
            double v = x[i];
            for (int k = i + 1; k < 6; k++) v -= A[k * 6 + i] * x[k];
            x[i] = v / A[i * 7];
        }
    }
    for (int i = 0; i < 6; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

// c * J^T S J and c * J^T S r for J = [-[q]x | I], u = S r.
static void lvs_gn_accum(double *H, double *g, double c, const double *q, const double *S,
                         const double *u)
{
    double gr[3] = {q[1] * u[2] - q[2] * u[1], q[2] * u[0] - q[0] * u[2], q[0] * u[1] - q[1] * u[0]};
    for (int k = 0; k < 3; k++) {
        g[k] += c * gr[k];
        g[3 + k] += c * u[k];
    }
    const double a[3][3] = {{0.0, -q[2], q[1]}, {q[2], 0.0, -q[0]}, {-q[1], q[0], 0.0}};
    double sa[3][3];
    for (int k = 0; k < 3; k++) {
        for (int r = 0; r < 3; r++) {
            sa[k][r] = S[r * 3] * a[k][0] + S[r * 3 + 1] * a[k][1] + S[r * 3 + 2] * a[k][2];
        }
    }
    for (int k = 0; k < 3; k++) {
        for (int l = 0; l < 3; l++) {
            H[k * 6 + l] += c * (a[k][0] * sa[l][0] + a[k][1] * sa[l][1] + a[k][2] * sa[l][2]);
            H[k * 6 + 3 + l] += c * sa[k][l];
            H[(3 + l) * 6 + k] += c * sa[k][l];
            H[(3 + k) * 6 + 3 + l] += c * S[k * 3 + l];
        }
    }
}

static inline uint32_t lvs_hash32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return x;
}

// ---------------------------------------------------------------------------
// Case 1: ground-plane RANSAC + PCA (zero-malloc GCD, cblas GCD, MPSGraph)
// ---------------------------------------------------------------------------

static void lvs_ground_triple(uint32_t n, uint32_t seed, uint32_t s, uint32_t h, uint32_t *tri)
{
    uint32_t base = seed ^ (s * 0x9E3779B1u) ^ (h * 0x85EBCA77u);
    uint32_t i0 = lvs_hash32(base ^ 0x27D4EB2Fu) % n;
    uint32_t i1 = lvs_hash32(base ^ 0x165667B1u) % n;
    uint32_t i2 = lvs_hash32(base ^ 0xD3A2646Cu) % n;
    if (i1 == i0) i1 = (i1 + 1u) % n;
    while (i2 == i0 || i2 == i1) i2 = (i2 + 1u) % n;
    tri[0] = i0;
    tri[1] = i1;
    tri[2] = i2;
}

static int lvs_ground_plane(const float *P, const uint32_t *tri, float min_nz, float *pl)
{
    const float *a = P + (size_t)tri[0] * 4u, *b = P + (size_t)tri[1] * 4u, *c = P + (size_t)tri[2] * 4u;
    double ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2];
    double vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
    double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    double len = sqrt(nx * nx + ny * ny + nz * nz);
    if (!(len > 1.0e-30)) return 0;
    nx /= len;
    ny /= len;
    nz /= len;
    if (!(fabs(nz) >= min_nz)) return 0;
    if (nz < 0.0) {
        nx = -nx;
        ny = -ny;
        nz = -nz;
    }
    pl[0] = (float)nx;
    pl[1] = (float)ny;
    pl[2] = (float)nz;
    pl[3] = (float)(-(nx * a[0] + ny * a[1] + nz * a[2]));
    return 1;
}

static void lvs_gen_ground(uint32_t ns, uint32_t np, float *P)
{
    uint32_t rs = 0x6A0D0u;
    for (uint32_t s = 0u; s < ns; s++) {
        float a = lvs_randf(&rs, -0.1f, 0.1f), b = lvs_randf(&rs, -0.1f, 0.1f);
        float c = lvs_randf(&rs, -0.25f, 0.25f);
        for (uint32_t i = 0u; i < np; i++) {
            float x = lvs_randf(&rs, -25.0f, 25.0f), y = lvs_randf(&rs, -25.0f, 25.0f);
            float z = a * x + b * y + c;
            if ((i % 5u) >= 2u) z += lvs_randf(&rs, -0.025f, 0.025f);
            else z += lvs_randf(&rs, 1.0f, 3.0f);
            float *q = P + ((size_t)s * np + i) * 4u;
            q[0] = x;
            q[1] = y;
            q[2] = z;
            q[3] = lvs_randf(&rs, 0.0f, 1.0f);
        }
    }
}

static void lvs_ground_base(const lvs_state *s, int use_blas)
{
    const uint32_t ns = s->d0, np = s->d1, nh = s->d2;
    const float *Pall = (const float *)s->in0.contents;
    float *plane_all = (float *)s->b0.contents, *h_all = (float *)s->b1.contents;
    const float tau = s->gp.dist_thresh, min_nz = s->gp.min_nz;
    const uint32_t seed = s->gp.seed, nref = s->gp.n_refine;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(ns, tid, s0, s1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *pl = ws;
        uint32_t *ok = (uint32_t *)(pl + (size_t)nh * 4u);
        uint32_t *cnt = ok + nh;
        float *blk = (float *)(cnt + nh);
        for (uint32_t sc = s0; sc < s1; sc++) {
            const float *P = Pall + (size_t)sc * np * 4u;
            for (uint32_t h = 0u; h < nh; h++) {
                uint32_t tri[3];
                lvs_ground_triple(np, seed, sc, h, tri);
                ok[h] = (uint32_t)lvs_ground_plane(P, tri, min_nz, pl + h * 4u);
                cnt[h] = 0u;
            }
            if (use_blas) {
                for (uint32_t b0 = 0u; b0 < np; b0 += LVS_COUNT_BLOCK) {
                    uint32_t m = np - b0 < LVS_COUNT_BLOCK ? np - b0 : LVS_COUNT_BLOCK;
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)nh, 3, 1.0f,
                                P + (size_t)b0 * 4u, 4, pl, 4, 0.0f, blk, (int)nh);
                    for (uint32_t i = 0u; i < m; i++) {
                        const float *row = blk + (size_t)i * nh;
                        for (uint32_t h = 0u; h < nh; h++) {
                            cnt[h] += fabsf(row[h] + pl[h * 4u + 3u]) <= tau ? 1u : 0u;
                        }
                    }
                }
            } else {
                for (uint32_t h = 0u; h < nh; h++) {
                    if (!ok[h]) continue;
                    const float nx = pl[h * 4u], ny = pl[h * 4u + 1u], nz = pl[h * 4u + 2u], d = pl[h * 4u + 3u];
                    uint32_t c = 0u;
                    for (uint32_t i = 0u; i < np; i++) {
                        const float *q = P + (size_t)i * 4u;
                        c += fabsf(nx * q[0] + ny * q[1] + nz * q[2] + d) <= tau ? 1u : 0u;
                    }
                    cnt[h] = c;
                }
            }
            uint32_t best = 0u, bc = 0u;
            for (uint32_t h = 0u; h < nh; h++) {
                if (ok[h] && cnt[h] > bc) {
                    bc = cnt[h];
                    best = h;
                }
            }
            double n[3] = {pl[best * 4u], pl[best * 4u + 1u], pl[best * 4u + 2u]}, d = pl[best * 4u + 3u];
            for (uint32_t it = 0u; it < nref; it++) {
                double m[3] = {0, 0, 0};
                uint32_t k = 0u;
                for (uint32_t i = 0u; i < np; i++) {
                    const float *q = P + (size_t)i * 4u;
                    if (fabs(n[0] * q[0] + n[1] * q[1] + n[2] * q[2] + d) <= tau) {
                        m[0] += q[0];
                        m[1] += q[1];
                        m[2] += q[2];
                        k++;
                    }
                }
                if (k < 3u) break;
                for (int a = 0; a < 3; a++) m[a] /= k;
                double C[9] = {0};
                for (uint32_t i = 0u; i < np; i++) {
                    const float *q = P + (size_t)i * 4u;
                    if (fabs(n[0] * q[0] + n[1] * q[1] + n[2] * q[2] + d) <= tau) {
                        double dx[3] = {q[0] - m[0], q[1] - m[1], q[2] - m[2]};
                        for (int a = 0; a < 3; a++) {
                            for (int b = 0; b < 3; b++) C[a * 3 + b] += dx[a] * dx[b];
                        }
                    }
                }
                double w[3], nv[3];
                lvs_eig3_min(C, w, nv);
                if (nv[2] < 0.0) {
                    for (int a = 0; a < 3; a++) nv[a] = -nv[a];
                }
                for (int a = 0; a < 3; a++) n[a] = nv[a];
                d = -(n[0] * m[0] + n[1] * m[1] + n[2] * m[2]);
            }
            float *po = plane_all + (size_t)sc * 4u;
            po[0] = (float)n[0];
            po[1] = (float)n[1];
            po[2] = (float)n[2];
            po[3] = (float)d;
            float *ho = h_all + (size_t)sc * np;
            for (uint32_t i = 0u; i < np; i++) {
                const float *q = P + (size_t)i * 4u;
                ho[i] = (float)(n[0] * q[0] + n[1] * q[1] + n[2] * q[2] + d);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 2: normals + FPFH (zero-malloc GCD, vForce GCD)
// ---------------------------------------------------------------------------

// Jittered height field on a W x H lattice; each point's K neighbours are the
// K nearest lattice offsets (reflected at the borders).
static void lvs_gen_fpfh(uint32_t n, uint32_t K, float *P, uint32_t *nbr)
{
    uint32_t W = (uint32_t)ceil(sqrt((double)n)), rs = 0xF9F4u;
    for (uint32_t i = 0u; i < n; i++) {
        float gx = (float)(i % W), gy = (float)(i / W);
        float x = 0.1f * gx + lvs_randf(&rs, -0.02f, 0.02f);
        float y = 0.1f * gy + lvs_randf(&rs, -0.02f, 0.02f);
        P[i * 4u] = x;
        P[i * 4u + 1u] = y;
        P[i * 4u + 2u] = 0.4f * sinf(0.7f * x) + 0.3f * cosf(0.5f * y) + lvs_randf(&rs, -0.005f, 0.005f);
        P[i * 4u + 3u] = 0.0f;
    }
    int offs[96][2];
    int no = 0;
    for (int r2 = 1; r2 <= 32 && no < 96; r2++) {
        for (int dy = -6; dy <= 6; dy++) {
            for (int dx = -6; dx <= 6; dx++) {
                if (dx * dx + dy * dy == r2 && no < 96) {
                    offs[no][0] = dx;
                    offs[no][1] = dy;
                    no++;
                }
            }
        }
    }
    const int H = (int)((n + W - 1u) / W);
    for (uint32_t i = 0u; i < n; i++) {
        int gx = (int)(i % W), gy = (int)(i / W);
        uint32_t c = 0u;
        for (int o = 0; o < no && c < K; o++) {
            int x = gx + offs[o][0], y = gy + offs[o][1];
            if (x < 0) x = -x;
            if (y < 0) y = -y;
            if (x >= (int)W) x = 2 * (int)W - 2 - x;
            if (y >= H) y = 2 * H - 2 - y;
            uint32_t j = (uint32_t)(y * (int)W + x);
            if (j >= n || j == i) j = (i + 1u + (uint32_t)o) % n;
            nbr[(size_t)i * K + c++] = j;
        }
    }
}

static int lvs_pair_bins(const float *p1, const float *n1, const float *p2, const float *n2,
                         float *fy, float *fx, float *f2, float *f3)
{
    float d[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    float f4 = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    if (!(f4 > 0.0f)) return 0;
    float a1 = (n1[0] * d[0] + n1[1] * d[1] + n1[2] * d[2]) / f4;
    float a2 = (n2[0] * d[0] + n2[1] * d[1] + n2[2] * d[2]) / f4;
    const float *sn = n1, *tn = n2;
    *f3 = a1;
    if (fabsf(a1) < fabsf(a2)) {
        sn = n2;
        tn = n1;
        for (int k = 0; k < 3; k++) d[k] = -d[k];
        *f3 = -a2;
    }
    float v[3] = {d[1] * sn[2] - d[2] * sn[1], d[2] * sn[0] - d[0] * sn[2], d[0] * sn[1] - d[1] * sn[0]};
    float vn = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (!(vn > 0.0f)) return 0;
    for (int k = 0; k < 3; k++) v[k] /= vn;
    float w[3] = {sn[1] * v[2] - sn[2] * v[1], sn[2] * v[0] - sn[0] * v[2], sn[0] * v[1] - sn[1] * v[0]};
    *f2 = v[0] * tn[0] + v[1] * tn[1] + v[2] * tn[2];
    *fy = w[0] * tn[0] + w[1] * tn[1] + w[2] * tn[2];
    *fx = sn[0] * tn[0] + sn[1] * tn[1] + sn[2] * tn[2];
    return 1;
}

static inline int lvs_bin(float t)
{
    int b = (int)floorf(t * 11.0f);
    return b < 0 ? 0 : (b > 10 ? 10 : b);
}

static void lvs_fpfh_base(const lvs_state *s, int use_vforce)
{
    const uint32_t n = s->d0, K = s->d1;
    const float *P = (const float *)s->in0.contents;
    const uint32_t *nb = (const uint32_t *)s->in1.contents;
    float *no = (float *)s->b0.contents, *fh = (float *)s->b1.contents;
    float *sp = (float *)s->m1.contents;
    const float vx = s->fp.view_x, vy = s->fp.view_y, vz = s->fp.view_z;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(n, tid, i0, i1);
        for (uint32_t i = i0; i < i1; i++) {
            double m[3] = {P[i * 4u], P[i * 4u + 1u], P[i * 4u + 2u]};
            for (uint32_t k = 0u; k < K; k++) {
                for (int a = 0; a < 3; a++) m[a] += P[(size_t)nb[(size_t)i * K + k] * 4u + a];
            }
            for (int a = 0; a < 3; a++) m[a] /= (double)(K + 1u);
            double C[9] = {0};
            for (uint32_t k = 0u; k <= K; k++) {
                uint32_t j = k == K ? i : nb[(size_t)i * K + k];
                double d[3] = {P[j * 4u] - m[0], P[j * 4u + 1u] - m[1], P[j * 4u + 2u] - m[2]};
                for (int a = 0; a < 3; a++) {
                    for (int b = 0; b < 3; b++) C[a * 3 + b] += d[a] * d[b] / (double)(K + 1u);
                }
            }
            double w[3], nv[3];
            lvs_eig3_min(C, w, nv);
            double vd = nv[0] * (vx - P[i * 4u]) + nv[1] * (vy - P[i * 4u + 1u]) + nv[2] * (vz - P[i * 4u + 2u]);
            if (vd < 0.0) {
                for (int a = 0; a < 3; a++) nv[a] = -nv[a];
            }
            double l0 = fmax(w[0], 0.0), sum = l0 + fmax(w[1], 0.0) + fmax(w[2], 0.0);
            no[i * 4u] = (float)nv[0];
            no[i * 4u + 1u] = (float)nv[1];
            no[i * 4u + 2u] = (float)nv[2];
            no[i * 4u + 3u] = sum > 0.0 ? (float)(l0 / sum) : 0.0f;
        }
    });
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(n, tid, i0, i1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *ay = ws, *ax = ay + K, *a2 = ax + K, *a3 = a2 + K, *at = a3 + K;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t hist[33] = {0}, valid = 0u;
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t j = nb[(size_t)i * K + k];
                if (j == i || !lvs_pair_bins(P + (size_t)i * 4u, no + (size_t)i * 4u, P + (size_t)j * 4u,
                                             no + (size_t)j * 4u, ay + valid, ax + valid, a2 + valid,
                                             a3 + valid)) {
                    continue;
                }
                valid++;
            }
            if (use_vforce) {
                int vn = (int)valid;
                vvatan2f(at, ay, ax, &vn);
            } else {
                for (uint32_t k = 0u; k < valid; k++) at[k] = atan2f(ay[k], ax[k]);
            }
            for (uint32_t k = 0u; k < valid; k++) {
                hist[lvs_bin((at[k] + 3.14159265f) / 6.28318531f)]++;
                hist[11 + lvs_bin((a2[k] + 1.0f) * 0.5f)]++;
                hist[22 + lvs_bin((a3[k] + 1.0f) * 0.5f)]++;
            }
            float inc = valid ? 100.0f / (float)valid : 0.0f;
            for (int b = 0; b < 33; b++) sp[(size_t)i * 33u + (uint32_t)b] = (float)hist[b] * inc;
        }
    });
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(n, tid, i0, i1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *dist = ws + 5u * K;
        for (uint32_t i = i0; i < i1; i++) {
            float sq[64];
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t j = nb[(size_t)i * K + k];
                float dx = P[j * 4u] - P[i * 4u], dy = P[j * 4u + 1u] - P[i * 4u + 1u],
                      dz = P[j * 4u + 2u] - P[i * 4u + 2u];
                sq[k] = dx * dx + dy * dy + dz * dz;
            }
            if (use_vforce) {
                int kn = (int)K;
                vvsqrtf(dist, sq, &kn);
            } else {
                for (uint32_t k = 0u; k < K; k++) dist[k] = sqrtf(sq[k]);
            }
            float h[33] = {0};
            uint32_t valid = 0u;
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t j = nb[(size_t)i * K + k];
                if (j == i || !(dist[k] > 0.0f)) continue;
                for (int b = 0; b < 33; b++) h[b] += sp[(size_t)j * 33u + (uint32_t)b] / dist[k];
                valid++;
            }
            for (int b = 0; b < 33; b++) h[b] = sp[(size_t)i * 33u + (uint32_t)b] + (valid ? h[b] / (float)valid : 0.0f);
            for (int g = 0; g < 3; g++) {
                float t = 0.0f;
                for (int b = 0; b < 11; b++) t += h[g * 11 + b];
                for (int b = 0; b < 11; b++) {
                    fh[(size_t)i * 33u + (uint32_t)(g * 11 + b)] = t > 0.0f ? h[g * 11 + b] / t * 100.0f : h[g * 11 + b];
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 3: NDT (zero-malloc GCD, vForce + LAPACK GCD)
// ---------------------------------------------------------------------------

// Wavy surface sampled into a dense Gaussian voxel map; each scan's sources are
// valid voxel means (plus 1 cm noise) seen from a small random pose.
static int lvs_gen_ndt(lvs_state *s, uint32_t ns, uint32_t np)
{
    bm_lidar_ndt_params *p = &s->np;
    const size_t nv = (size_t)p->grid_x * p->grid_y * p->grid_z;
    double *acc = (double *)calloc(nv * 10u, sizeof(double));
    if (acc == NULL) return 0;
    uint32_t rs = 0x0ED7u;
    const uint32_t nm = (uint32_t)(nv * 24u);
    for (uint32_t i = 0u; i < nm; i++) {
        double x = lvs_randf(&rs, p->origin_x, p->origin_x + p->voxel_size * p->grid_x);
        double y = lvs_randf(&rs, p->origin_y, p->origin_y + p->voxel_size * p->grid_y);
        double z = 0.9 * sin(0.21 * x) + 0.7 * cos(0.17 * y) + 0.05 * lvs_randn(&rs);
        if (i % 3u == 0u) z += lvs_randf(&rs, 0.0f, 2.0f);
        double fx = (x - p->origin_x) / p->voxel_size, fy = (y - p->origin_y) / p->voxel_size,
               fz = (z - p->origin_z) / p->voxel_size;
        if (!(fx >= 0 && fx < p->grid_x && fy >= 0 && fy < p->grid_y && fz >= 0 && fz < p->grid_z)) continue;
        double *a = acc + (((size_t)fz * p->grid_y + (size_t)fy) * p->grid_x + (size_t)fx) * 10u;
        a[0] += 1;
        a[1] += x;
        a[2] += y;
        a[3] += z;
        a[4] += x * x;
        a[5] += x * y;
        a[6] += x * z;
        a[7] += y * y;
        a[8] += y * z;
        a[9] += z * z;
    }
    float *vox = (float *)s->in1.contents;
    uint32_t *valid_idx = (uint32_t *)malloc(nv * sizeof(uint32_t));
    uint32_t nvalid = 0u;
    for (size_t v = 0u; v < nv; v++) {
        double *a = acc + v * 10u;
        float *o = vox + v * 12u;
        memset(o, 0, 48u);
        if (a[0] < 8.0) continue;
        double n = a[0], mx = a[1] / n, my = a[2] / n, mz = a[3] / n;
        double c00 = a[4] / n - mx * mx, c01 = a[5] / n - mx * my, c02 = a[6] / n - mx * mz;
        double c11 = a[7] / n - my * my, c12 = a[8] / n - my * mz, c22 = a[9] / n - mz * mz;
        double lam = 0.01 * (c00 + c11 + c22) + 1.0e-6;
        c00 += lam;
        c11 += lam;
        c22 += lam;
        double i00 = c11 * c22 - c12 * c12, i01 = c02 * c12 - c01 * c22, i02 = c01 * c12 - c02 * c11;
        double i11 = c00 * c22 - c02 * c02, i12 = c01 * c02 - c00 * c12, i22 = c00 * c11 - c01 * c01;
        double det = c00 * i00 + c01 * i01 + c02 * i02;
        if (!(det > 0.0)) continue;
        o[0] = (float)mx;
        o[1] = (float)my;
        o[2] = (float)mz;
        o[3] = 1.0f;
        o[4] = (float)(i00 / det);
        o[5] = (float)(i01 / det);
        o[6] = (float)(i02 / det);
        o[7] = (float)(i11 / det);
        o[8] = (float)(i12 / det);
        o[9] = (float)(i22 / det);
        // Sources come from means at least 0.15 voxel from every face, so the
        // converged cell of each point is unambiguous in float and double.
        double fr[3] = {(mx - p->origin_x) / p->voxel_size, (my - p->origin_y) / p->voxel_size,
                        (mz - p->origin_z) / p->voxel_size};
        int inner = 1;
        for (int a = 0; a < 3; a++) {
            double f = fr[a] - floor(fr[a]);
            inner &= f > 0.15 && f < 0.85;
        }
        if (valid_idx && inner) valid_idx[nvalid++] = (uint32_t)v;
    }
    free(acc);
    if (valid_idx == NULL || nvalid < 64u) {
        free(valid_idx);
        return 0;
    }
    float *P = (float *)s->in0.contents;
    for (uint32_t sc = 0u; sc < ns; sc++) {
        double w[3] = {lvs_randf(&rs, -0.005f, 0.005f), lvs_randf(&rs, -0.005f, 0.005f), lvs_randf(&rs, -0.01f, 0.01f)};
        double t[3] = {lvs_randf(&rs, -0.1f, 0.1f), lvs_randf(&rs, -0.1f, 0.1f), lvs_randf(&rs, -0.05f, 0.05f)};
        double R[9];
        lvs_rodrigues(w, R);
        for (uint32_t i = 0u; i < np; i++) {
            const float *mu = vox + (size_t)valid_idx[(i * 7919u + sc * 131u) % nvalid] * 12u;
            double q[3] = {mu[0] + 0.01 * lvs_randn(&rs) - t[0], mu[1] + 0.01 * lvs_randn(&rs) - t[1],
                           mu[2] + 0.01 * lvs_randn(&rs) - t[2]};
            float *o = P + ((size_t)sc * np + i) * 4u;
            for (int a = 0; a < 3; a++) o[a] = (float)(R[a] * q[0] + R[3 + a] * q[1] + R[6 + a] * q[2]);
            o[3] = 0.0f;
        }
    }
    free(valid_idx);
    return 1;
}

static void lvs_ndt_base(const lvs_state *s, int use_vf)
{
    const bm_lidar_ndt_params *p = &s->np;
    const uint32_t ns = s->d0, np = s->d1, nit = s->d2;
    const float *Pall = (const float *)s->in0.contents, *vox = (const float *)s->in1.contents;
    float *pose_all = (float *)s->b0.contents;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(ns, tid, s0, s1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *marg = ws, *mexp = ws + np;
        uint32_t *vid = (uint32_t *)(ws + 2u * (size_t)np);
        for (uint32_t sc = s0; sc < s1; sc++) {
            const float *P = Pall + (size_t)sc * np * 4u;
            double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3] = {0, 0, 0};
            for (uint32_t it = 0u; it < nit; it++) {
                double H[36] = {0}, g[6] = {0};
                uint32_t used = 0u;
                for (uint32_t i = 0u; i < np; i++) {
                    const float *q0 = P + (size_t)i * 4u;
                    double q[3];
                    for (int a = 0; a < 3; a++) q[a] = R[a * 3] * q0[0] + R[a * 3 + 1] * q0[1] + R[a * 3 + 2] * q0[2] + t[a];
                    double fx = (q[0] - p->origin_x) / p->voxel_size, fy = (q[1] - p->origin_y) / p->voxel_size,
                           fz = (q[2] - p->origin_z) / p->voxel_size;
                    vid[i] = UINT32_MAX;
                    marg[i] = -100.0f;
                    if (!(fx >= 0 && fx < p->grid_x && fy >= 0 && fy < p->grid_y && fz >= 0 && fz < p->grid_z)) continue;
                    uint32_t v = (uint32_t)((((size_t)fz * p->grid_y + (size_t)fy) * p->grid_x) + (size_t)fx);
                    const float *vv = vox + (size_t)v * 12u;
                    if (vv[3] == 0.0f) continue;
                    double r[3] = {q[0] - vv[0], q[1] - vv[1], q[2] - vv[2]};
                    double S[9] = {vv[4], vv[5], vv[6], vv[5], vv[7], vv[8], vv[6], vv[8], vv[9]};
                    double m = 0.0;
                    for (int a = 0; a < 3; a++) {
                        for (int b = 0; b < 3; b++) m += r[a] * S[a * 3 + b] * r[b];
                    }
                    marg[i] = (float)(-0.5 * m);
                    vid[i] = v;
                }
                if (use_vf) {
                    int nn = (int)np;
                    vvexpf(mexp, marg, &nn);
                } else {
                    for (uint32_t i = 0u; i < np; i++) mexp[i] = expf(marg[i]);
                }
                for (uint32_t i = 0u; i < np; i++) {
                    if (vid[i] == UINT32_MAX || marg[i] < -87.0f) continue;
                    const float *q0 = P + (size_t)i * 4u;
                    const float *vv = vox + (size_t)vid[i] * 12u;
                    double q[3];
                    for (int a = 0; a < 3; a++) q[a] = R[a * 3] * q0[0] + R[a * 3 + 1] * q0[1] + R[a * 3 + 2] * q0[2] + t[a];
                    double r[3] = {q[0] - vv[0], q[1] - vv[1], q[2] - vv[2]};
                    double S[9] = {vv[4], vv[5], vv[6], vv[5], vv[7], vv[8], vv[6], vv[8], vv[9]};
                    double u[3];
                    for (int a = 0; a < 3; a++) u[a] = S[a * 3] * r[0] + S[a * 3 + 1] * r[1] + S[a * 3 + 2] * r[2];
                    lvs_gn_accum(H, g, (double)mexp[i], q, S, u);
                    used++;
                }
                double xi[6];
                if (used < 6u || !lvs_solve6(H, g, 1.0e-4, xi, use_vf)) break;
                lvs_se3_update(R, t, xi);
            }
            float *po = pose_all + (size_t)sc * 12u;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) po[a * 4 + b] = (float)R[a * 3 + b];
                po[a * 4 + 3] = (float)t[a];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 4: GICP (zero-malloc GCD, LAPACK GCD)
// ---------------------------------------------------------------------------

static void lvs_gen_gicp(uint32_t ns, uint32_t np, float *src, float *tgt, float *ca, float *cb)
{
    uint32_t rs = 0x61C9u;
    for (uint32_t sc = 0u; sc < ns; sc++) {
        double w[3] = {lvs_randf(&rs, -0.05f, 0.05f), lvs_randf(&rs, -0.05f, 0.05f), lvs_randf(&rs, -0.1f, 0.1f)};
        double t[3] = {lvs_randf(&rs, -0.5f, 0.5f), lvs_randf(&rs, -0.5f, 0.5f), lvs_randf(&rs, -0.2f, 0.2f)};
        double R[9];
        lvs_rodrigues(w, R);
        for (uint32_t i = 0u; i < np; i++) {
            size_t j = (size_t)sc * np + i;
            float *ps = src + j * 4u, *pt = tgt + j * 4u;
            ps[0] = lvs_randf(&rs, -15.0f, 15.0f);
            ps[1] = lvs_randf(&rs, -15.0f, 15.0f);
            ps[2] = lvs_randf(&rs, -2.0f, 2.0f);
            ps[3] = 0.0f;
            for (int a = 0; a < 3; a++) {
                pt[a] = (float)(R[a * 3] * ps[0] + R[a * 3 + 1] * ps[1] + R[a * 3 + 2] * ps[2] + t[a] + 0.01 * lvs_randn(&rs));
            }
            pt[3] = 0.0f;
            float e = lvs_randf(&rs, 0.01f, 0.05f), f = lvs_randf(&rs, 0.01f, 0.05f);
            float *c1 = ca + j * 6u, *c2 = cb + j * 6u;
            c1[0] = 0.04f + e; c1[1] = 0.01f; c1[2] = 0.0f; c1[3] = 0.05f + e; c1[4] = 0.004f; c1[5] = 0.002f + e;
            c2[0] = 0.05f + f; c2[1] = -0.01f; c2[2] = 0.001f; c2[3] = 0.04f + f; c2[4] = 0.0f; c2[5] = 0.003f + f;
        }
    }
}

static int lvs_gicp_w(const float *ca, const float *cb, const double *R, double eps, double *W)
{
    double A[9] = {ca[0], ca[1], ca[2], ca[1], ca[3], ca[4], ca[2], ca[4], ca[5]};
    double M[9] = {cb[0], cb[1], cb[2], cb[1], cb[3], cb[4], cb[2], cb[4], cb[5]};
    double T[9];
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) T[a * 3 + b] = R[a * 3] * A[b] + R[a * 3 + 1] * A[3 + b] + R[a * 3 + 2] * A[6 + b];
    }
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 3; b++) M[a * 3 + b] += T[a * 3] * R[b * 3] + T[a * 3 + 1] * R[b * 3 + 1] + T[a * 3 + 2] * R[b * 3 + 2];
        M[a * 4] += eps;
    }
    double c00 = M[4] * M[8] - M[5] * M[7], c01 = M[2] * M[7] - M[1] * M[8], c02 = M[1] * M[5] - M[2] * M[4];
    double c11 = M[0] * M[8] - M[2] * M[6], c12 = M[2] * M[3] - M[0] * M[5], c22 = M[0] * M[4] - M[1] * M[3];
    double det = M[0] * c00 + M[1] * (M[5] * M[6] - M[3] * M[8]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
    if (!(det > 0.0)) return 0;
    W[0] = c00 / det;
    W[1] = c01 / det;
    W[2] = c02 / det;
    W[3] = W[1];
    W[4] = c11 / det;
    W[5] = c12 / det;
    W[6] = W[2];
    W[7] = W[5];
    W[8] = c22 / det;
    return 1;
}

static double lvs_huber(double e2, double k, double *w)
{
    double e = sqrt(e2);
    if (e <= k) {
        *w = 1.0;
        return 0.5 * e2;
    }
    *w = k / e;
    return k * (e - 0.5 * k);
}

static void lvs_gicp_base(const lvs_state *s, int use_lapack)
{
    const uint32_t ns = s->d0, np = s->d1, nit = s->d2;
    const float *src = (const float *)s->in0.contents, *tgt = (const float *)s->in1.contents;
    const float *ca = (const float *)s->in2.contents, *cb = (const float *)s->in3.contents;
    float *pose_all = (float *)s->b0.contents;
    const double kk = s->cp.robust_k, eps = s->cp.cov_eps;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(ns, tid, s0, s1);
        for (uint32_t sc = s0; sc < s1; sc++) {
            double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, t[3] = {0, 0, 0};
            double Rb[9], tb[3], Hb[36], gb[6], costb = 0.0, lam = 1.0e-4;
            int have = 0;
            for (uint32_t it = 0u; it < nit; it++) {
                double H[36] = {0}, g[6] = {0}, cost = 0.0, cdec = 0.0;
                for (uint32_t i = 0u; i < np; i++) {
                    size_t j = (size_t)sc * np + i;
                    const float *ps = src + j * 4u, *qt = tgt + j * 4u;
                    double q[3], r[3], W[9], u[3], w;
                    for (int a = 0; a < 3; a++) {
                        q[a] = R[a * 3] * ps[0] + R[a * 3 + 1] * ps[1] + R[a * 3 + 2] * ps[2] + t[a];
                        r[a] = q[a] - qt[a];
                    }
                    if (!lvs_gicp_w(ca + j * 6u, cb + j * 6u, R, eps, W)) continue;
                    for (int a = 0; a < 3; a++) u[a] = W[a * 3] * r[0] + W[a * 3 + 1] * r[1] + W[a * 3 + 2] * r[2];
                    double e2 = fmax(r[0] * u[0] + r[1] * u[1] + r[2] * u[2], 0.0);
                    double rho = lvs_huber(e2, kk, &w);
                    cost += rho;
                    if (have) {
                        double Wb[9], wb;
                        if (lvs_gicp_w(ca + j * 6u, cb + j * 6u, Rb, eps, Wb)) {
                            double eb = 0.0;
                            for (int a = 0; a < 3; a++) {
                                for (int b = 0; b < 3; b++) eb += r[a] * Wb[a * 3 + b] * r[b];
                            }
                            cdec += lvs_huber(fmax(eb, 0.0), kk, &wb);
                        }
                    }
                    lvs_gn_accum(H, g, w, q, W, u);
                }
                if (!have || cdec <= costb) {
                    have = 1;
                    costb = cost;
                    memcpy(Rb, R, sizeof Rb);
                    memcpy(tb, t, sizeof tb);
                    memcpy(Hb, H, sizeof Hb);
                    memcpy(gb, g, sizeof gb);
                    lam = fmax(lam / 3.0, 1.0e-12);
                } else {
                    lam = fmin(lam * 4.0, 1.0e12);
                }
                if (it + 1u == nit) break;
                double xi[6];
                if (!lvs_solve6(Hb, gb, lam, xi, use_lapack)) break;
                memcpy(R, Rb, sizeof R);
                memcpy(t, tb, sizeof t);
                lvs_se3_update(R, t, xi);
            }
            float *po = pose_all + (size_t)sc * 12u;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) po[a * 4 + b] = (float)Rb[a * 3 + b];
                po[a * 4 + 3] = (float)tb[a];
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 5: PointPillars BEV (zero-malloc GCD, cblas GCD, MPSGraph)
// ---------------------------------------------------------------------------

static void lvs_gen_pillar(uint32_t ns, uint32_t np, uint32_t C, float *P, float *W, float *bn)
{
    uint32_t rs = 0xB11u;
    for (size_t i = 0u; i < (size_t)ns * np; i++) {
        P[i * 4u] = lvs_randf(&rs, -45.0f, 45.0f);
        P[i * 4u + 1u] = lvs_randf(&rs, -45.0f, 45.0f);
        P[i * 4u + 2u] = lvs_randf(&rs, -4.0f, 4.0f);
        P[i * 4u + 3u] = lvs_randf(&rs, 0.0f, 1.0f);
    }
    for (uint32_t i = 0u; i < C * 9u; i++) W[i] = lvs_randf(&rs, -0.3f, 0.3f);
    for (uint32_t c = 0u; c < C; c++) {
        bn[c * 5u] = lvs_randf(&rs, -0.1f, 0.1f);
        bn[c * 5u + 1u] = lvs_randf(&rs, 0.5f, 1.5f);
        bn[c * 5u + 2u] = lvs_randf(&rs, 0.0f, 0.2f);
        bn[c * 5u + 3u] = lvs_randf(&rs, 0.0f, 0.1f);
        bn[c * 5u + 4u] = lvs_randf(&rs, 0.5f, 1.5f);
    }
}

static void lvs_pillar_base(const lvs_state *s, int use_blas)
{
    const bm_lidar_pillar_params *p = &s->pp;
    const uint32_t ns = s->d0, np = s->d1, C = s->d2, Wd = p->grid_w;
    const uint32_t HW = p->grid_w * p->grid_h;
    const float *Pall = (const float *)s->in0.contents, *Wt = (const float *)s->in1.contents;
    const float *bn = (const float *)s->in2.contents;
    float *bev_all = (float *)s->b0.contents;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(ns, tid, s0, s1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *wf = ws, *bf = wf + C * 9u, *sums = bf + C;
        uint32_t *cnt = (uint32_t *)(sums + (size_t)HW * 3u);
        uint32_t *cell = cnt + HW;
        float *F = (float *)(cell + np);
        float *Y = F + (size_t)np * 9u;
        for (uint32_t c = 0u; c < C; c++) {
            float sf = bn[c * 5u + 1u] / sqrtf(bn[c * 5u + 4u] + p->bn_eps);
            for (int j = 0; j < 9; j++) wf[c * 9u + (uint32_t)j] = Wt[c * 9u + (uint32_t)j] * sf;
            bf[c] = (bn[c * 5u] - bn[c * 5u + 3u]) * sf + bn[c * 5u + 2u];
        }
        for (uint32_t sc = s0; sc < s1; sc++) {
            const float *P = Pall + (size_t)sc * np * 4u;
            memset(sums, 0, (size_t)HW * 12u);
            memset(cnt, 0, (size_t)HW * 4u);
            for (uint32_t i = 0u; i < np; i++) {
                const float *q = P + (size_t)i * 4u;
                cell[i] = UINT32_MAX;
                if (!(q[2] >= p->z_min && q[2] <= p->z_max)) continue;
                float fx = (q[0] - p->x_min) / p->pillar_size, fy = (q[1] - p->y_min) / p->pillar_size;
                if (!(fx >= 0.0f && fx < (float)p->grid_w && fy >= 0.0f && fy < (float)p->grid_h)) continue;
                uint32_t c = (uint32_t)fy * Wd + (uint32_t)fx;
                if (cnt[c] >= p->max_per_pillar) continue;
                cnt[c]++;
                sums[c * 3u] += q[0];
                sums[c * 3u + 1u] += q[1];
                sums[c * 3u + 2u] += q[2];
                cell[i] = c;
            }
            uint32_t nk = 0u;
            for (uint32_t i = 0u; i < np; i++) {
                uint32_t c = cell[i];
                if (c == UINT32_MAX) continue;
                const float *q = P + (size_t)i * 4u;
                float n = (float)cnt[c];
                float *f = F + (size_t)nk * 9u;
                f[0] = q[0];
                f[1] = q[1];
                f[2] = q[2];
                f[3] = q[3];
                f[4] = q[0] - sums[c * 3u] / n;
                f[5] = q[1] - sums[c * 3u + 1u] / n;
                f[6] = q[2] - sums[c * 3u + 2u] / n;
                f[7] = q[0] - (p->x_min + ((float)(c % Wd) + 0.5f) * p->pillar_size);
                f[8] = q[1] - (p->y_min + ((float)(c / Wd) + 0.5f) * p->pillar_size);
                cell[nk] = c;
                nk++;
            }
            float *bev = bev_all + (size_t)sc * C * HW;
            memset(bev, 0, (size_t)C * HW * 4u);
            if (use_blas && nk > 0u) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nk, (int)C, 9, 1.0f, F, 9, wf, 9,
                            0.0f, Y, (int)C);
                for (uint32_t k = 0u; k < nk; k++) {
                    for (uint32_t c = 0u; c < C; c++) {
                        float v = Y[(size_t)k * C + c] + bf[c];
                        float *o = bev + (size_t)c * HW + cell[k];
                        if (v > *o) *o = v;
                    }
                }
            } else {
                for (uint32_t k = 0u; k < nk; k++) {
                    const float *f = F + (size_t)k * 9u;
                    for (uint32_t c = 0u; c < C; c++) {
                        const float *w = wf + c * 9u;
                        float v = bf[c];
                        for (int j = 0; j < 9; j++) v += w[j] * f[j];
                        float *o = bev + (size_t)c * HW + cell[k];
                        if (v > *o) *o = v;
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Case 6: full-waveform Gaussian LM (zero-malloc GCD, vForce + LAPACK GCD)
// ---------------------------------------------------------------------------

static void lvs_gen_wave(uint32_t n, uint32_t S, uint32_t K, float *Y)
{
    uint32_t rs = 0x3A7Eu;
    for (uint32_t i = 0u; i < n; i++) {
        float th[13];
        th[0] = lvs_randf(&rs, 0.2f, 0.5f);
        float span = 0.6f * (float)S / (float)K;
        for (uint32_t k = 0u; k < K; k++) {
            th[1u + 3u * k] = lvs_randf(&rs, 1.0f, 5.0f);
            th[2u + 3u * k] = 0.2f * (float)S + span * ((float)k + lvs_randf(&rs, 0.2f, 0.8f));
            th[3u + 3u * k] = lvs_randf(&rs, 1.5f, 3.0f);
        }
        for (uint32_t t = 0u; t < S; t++) {
            double m = th[0];
            for (uint32_t k = 0u; k < K; k++) {
                double u = ((double)t - th[2u + 3u * k]) / th[3u + 3u * k];
                m += th[1u + 3u * k] * exp(-0.5 * u * u);
            }
            Y[(size_t)i * S + t] = (float)m;
        }
    }
}

static inline float lvs_smooth(const float *y, uint32_t S, uint32_t t)
{
    uint32_t a = t > 0u ? t - 1u : 0u, c = t + 1u < S ? t + 1u : S - 1u;
    return 0.25f * y[a] + 0.5f * y[t] + 0.25f * y[c];
}

static void lvs_wave_base(const lvs_state *s, int use_vf)
{
    const uint32_t n = s->d0, S = s->d1, K = s->d2, np = 1u + 3u * K, nit = s->wp.n_iters;
    const float sig0 = s->wp.sigma_init, sig_min = s->wp.sigma_min;
    const float *Yall = (const float *)s->in0.contents;
    float *out = (float *)s->b0.contents;
    dispatch_apply(LVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        LVS_RANGE(n, tid, i0, i1);
        float *ws = (float *)s->ws_base + tid * s->ws_stride;
        float *J = ws, *res = J + (size_t)np * S, *arg = res + S, *ex = arg + (size_t)K * S;
        for (uint32_t pi = i0; pi < i1; pi++) {
            const float *y = Yall + (size_t)pi * S;
            float tt[13], tb[13];
            float hb = (y[0] + y[1] + y[2] + y[3]) * 0.25f, tl = (y[S - 4] + y[S - 3] + y[S - 2] + y[S - 1]) * 0.25f;
            float b = hb < tl ? hb : tl;
            tt[0] = b;
            for (uint32_t t = 0u; t < S; t++) res[t] = y[t] - b;
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t bi = UINT32_MAX;
                float bv = -INFINITY;
                for (uint32_t t = 1u; t + 1u < S; t++) {
                    float sm = lvs_smooth(y, S, t);
                    if (!(sm > lvs_smooth(y, S, t - 1u) && sm >= lvs_smooth(y, S, t + 1u))) continue;
                    int taken = 0;
                    for (uint32_t q = 0u; q < k; q++) taken |= tt[2u + 3u * q] == (float)t;
                    if (!taken && sm - b > bv) {
                        bv = sm - b;
                        bi = t;
                    }
                }
                if (bi == UINT32_MAX) {
                    bi = 0u;
                    for (uint32_t t = 1u; t < S; t++) {
                        if (res[t] > res[bi]) bi = t;
                    }
                }
                float A = res[bi] > 1.0e-6f ? res[bi] : 1.0e-6f;
                tt[1u + 3u * k] = A;
                tt[2u + 3u * k] = (float)bi;
                tt[3u + 3u * k] = sig0;
                for (uint32_t t = 0u; t < S; t++) {
                    float u = ((float)t - (float)bi) / sig0;
                    res[t] -= A * expf(-0.5f * u * u);
                }
            }
            double Hb[169], gb[13], costb = INFINITY, lam = 1.0e-3;
            int have = 0;
            for (uint32_t it = 0u; it < nit; it++) {
                int ok = 1;
                for (uint32_t k = 0u; k < K; k++) {
                    ok &= tt[1u + 3u * k] > 0.0f && tt[3u + 3u * k] >= sig_min && isfinite(tt[2u + 3u * k]);
                }
                double cost = INFINITY;
                if (ok) {
                    for (uint32_t k = 0u; k < K; k++) {
                        for (uint32_t t = 0u; t < S; t++) {
                            float u = ((float)t - tt[2u + 3u * k]) / tt[3u + 3u * k];
                            arg[k * S + t] = -0.5f * u * u;
                        }
                    }
                    if (use_vf) {
                        int nn = (int)(K * S);
                        vvexpf(ex, arg, &nn);
                    } else {
                        for (uint32_t q = 0u; q < K * S; q++) ex[q] = expf(arg[q]);
                    }
                    cost = 0.0;
                    for (uint32_t t = 0u; t < S; t++) {
                        float m = tt[0];
                        J[t] = 1.0f;
                        for (uint32_t k = 0u; k < K; k++) {
                            float A = tt[1u + 3u * k], sg = tt[3u + 3u * k];
                            float u = ((float)t - tt[2u + 3u * k]) / sg, e = ex[k * S + t];
                            m += A * e;
                            J[(size_t)(1u + 3u * k) * S + t] = e;
                            J[(size_t)(2u + 3u * k) * S + t] = A * e * u / sg;
                            J[(size_t)(3u + 3u * k) * S + t] = A * e * u * u / sg;
                        }
                        res[t] = m - y[t];
                        cost += (double)res[t] * res[t];
                    }
                }
                if (ok && isfinite(cost) && (!have || cost <= costb)) {
                    have = 1;
                    costb = cost;
                    memcpy(tb, tt, sizeof tb);
                    for (uint32_t a = 0u; a < np; a++) {
                        for (uint32_t c = a; c < np; c++) {
                            double v = 0.0;
                            for (uint32_t t = 0u; t < S; t++) v += (double)J[(size_t)a * S + t] * J[(size_t)c * S + t];
                            Hb[a * np + c] = Hb[c * np + a] = v;
                        }
                        double v = 0.0;
                        for (uint32_t t = 0u; t < S; t++) v += (double)J[(size_t)a * S + t] * res[t];
                        gb[a] = v;
                    }
                    lam = fmax(lam / 3.0, 1.0e-12);
                } else {
                    lam = fmin(lam * 4.0, 1.0e12);
                }
                if (it + 1u == nit || !have) break;
                double A[169], x[13];
                for (uint32_t a = 0u; a < np * np; a++) A[a] = Hb[a];
                for (uint32_t a = 0u; a < np; a++) {
                    A[a * np + a] *= 1.0 + lam;
                    x[a] = -gb[a];
                }
                __LAPACK_int nn = (__LAPACK_int)np, nrhs = 1, lda = nn, ldb = nn, info = 0;
                char uplo = 'L';
                if (use_vf) {
                    dposv_(&uplo, &nn, &nrhs, A, &lda, x, &ldb, &info);
                } else {
                    for (uint32_t j = 0u; j < np && info == 0; j++) {
                        double d = A[j * np + j];
                        for (uint32_t k = 0u; k < j; k++) d -= A[j * np + k] * A[j * np + k];
                        if (!(d > 0.0)) {
                            info = 1;
                            break;
                        }
                        A[j * np + j] = sqrt(d);
                        for (uint32_t i = j + 1u; i < np; i++) {
                            double v = A[i * np + j];
                            for (uint32_t k = 0u; k < j; k++) v -= A[i * np + k] * A[j * np + k];
                            A[i * np + j] = v / A[j * np + j];
                        }
                    }
                    if (info == 0) {
                        for (uint32_t i = 0u; i < np; i++) {
                            for (uint32_t k = 0u; k < i; k++) x[i] -= A[i * np + k] * x[k];
                            x[i] /= A[i * np + i];
                        }
                        for (uint32_t i = np; i-- > 0u;) {
                            for (uint32_t k = i + 1u; k < np; k++) x[i] -= A[k * np + i] * x[k];
                            x[i] /= A[i * np + i];
                        }
                    }
                }
                if (info != 0) break;
                for (uint32_t a = 0u; a < np; a++) tt[a] = (float)((double)tb[a] + x[a]);
            }
            for (uint32_t a = 1u; a < K; a++) {
                for (uint32_t c = a; c > 0u; c--) {
                    float *e1 = tb + 1u + 3u * (c - 1u), *e2 = tb + 1u + 3u * c;
                    if (e2[1] < e1[1]) {
                        float tmp[3] = {e1[0], e1[1], e1[2]};
                        memcpy(e1, e2, sizeof tmp);
                        memcpy(e2, tmp, sizeof tmp);
                    }
                }
            }
            memcpy(out + (size_t)pi * np, tb, np * sizeof(float));
        }
    });
}

// ---------------------------------------------------------------------------
// MPSGraph formulations (ground RANSAC + PCA, PointPillars BEV)
// ---------------------------------------------------------------------------

static MPSGraphTensor *lvs_sl(MPSGraph *g, MPSGraphTensor *t, NSUInteger dim, NSInteger start, NSInteger len)
{
    return [g sliceTensor:t dimension:dim start:start length:len name:nil];
}

static MPSGraphTensor *lvs_c(MPSGraph *g, double v)
{
    return [g constantWithScalar:v dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *lvs_add(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    return [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
}

static MPSGraphTensor *lvs_sub(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    return [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil];
}

static MPSGraphTensor *lvs_mul(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    return [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
}

static MPSGraphTensor *lvs_div(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    return [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil];
}

// Planes from hashed triples, inlier counts by one batched matmul,
// argmax, then least-squares refinement whose smallest covariance
// eigenvector comes from inverse power iteration on adj(C).
static int lvs_build_mps_ground(lvs_state *s)
{
    @autoreleasepool {
        const NSInteger S = s->d0, N = s->d1, H = s->d2;
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *P4 = [g placeholderWithShape:@[@(S * N), @4] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *TI = [g placeholderWithShape:@[@(S * H * 3)] dataType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *P3 = lvs_sl(g, P4, 1, 0, 3);
        MPSGraphTensor *G = [g reshapeTensor:[g gatherWithUpdatesTensor:P3 indicesTensor:TI axis:0 batchDimensions:0 name:nil]
                                   withShape:@[@(S), @(H), @3, @3] name:nil];
        MPSGraphTensor *A = [g reshapeTensor:lvs_sl(g, G, 2, 0, 1) withShape:@[@(S), @(H), @3] name:nil];
        MPSGraphTensor *B = [g reshapeTensor:lvs_sl(g, G, 2, 1, 1) withShape:@[@(S), @(H), @3] name:nil];
        MPSGraphTensor *Cc = [g reshapeTensor:lvs_sl(g, G, 2, 2, 1) withShape:@[@(S), @(H), @3] name:nil];
        MPSGraphTensor *U = lvs_sub(g, B, A), *V = lvs_sub(g, Cc, A);
        MPSGraphTensor *ux = lvs_sl(g, U, 2, 0, 1), *uy = lvs_sl(g, U, 2, 1, 1), *uz = lvs_sl(g, U, 2, 2, 1);
        MPSGraphTensor *vx = lvs_sl(g, V, 2, 0, 1), *vy = lvs_sl(g, V, 2, 1, 1), *vz = lvs_sl(g, V, 2, 2, 1);
        MPSGraphTensor *nx = lvs_sub(g, lvs_mul(g, uy, vz), lvs_mul(g, uz, vy));
        MPSGraphTensor *ny = lvs_sub(g, lvs_mul(g, uz, vx), lvs_mul(g, ux, vz));
        MPSGraphTensor *nz = lvs_sub(g, lvs_mul(g, ux, vy), lvs_mul(g, uy, vx));
        MPSGraphTensor *len = [g squareRootWithTensor:lvs_add(g, lvs_add(g, lvs_mul(g, nx, nx), lvs_mul(g, ny, ny)), lvs_mul(g, nz, nz)) name:nil];
        MPSGraphTensor *sgn = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:nz secondaryTensor:lvs_c(g, 0.0) name:nil]
                                       truePredicateTensor:lvs_c(g, -1.0) falsePredicateTensor:lvs_c(g, 1.0) name:nil];
        MPSGraphTensor *inv = lvs_div(g, sgn, [g maximumWithPrimaryTensor:len secondaryTensor:lvs_c(g, 1.0e-30) name:nil]);
        nx = lvs_mul(g, nx, inv);
        ny = lvs_mul(g, ny, inv);
        nz = lvs_mul(g, nz, inv);
        MPSGraphTensor *valid = [g castTensor:[g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:len secondaryTensor:lvs_c(g, 1.0e-30) name:nil]
                                                             secondaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:nz secondaryTensor:lvs_c(g, s->gp.min_nz) name:nil]
                                                                        name:nil]
                                       toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *Nh = [g concatTensors:@[nx, ny, nz] dimension:2 name:nil];
        MPSGraphTensor *dh = [g negativeWithTensor:[g reductionSumWithTensor:lvs_mul(g, Nh, A) axis:2 name:nil] name:nil];
        MPSGraphTensor *X = [g reshapeTensor:P3 withShape:@[@(S), @(N), @3] name:nil];
        MPSGraphTensor *Rm = lvs_add(g, [g matrixMultiplicationWithPrimaryTensor:X secondaryTensor:[g transposeTensor:Nh dimension:1 withDimension:2 name:nil] name:nil],
                                     [g reshapeTensor:dh withShape:@[@(S), @1, @(H)] name:nil]);
        MPSGraphTensor *inl = [g castTensor:[g lessThanOrEqualToWithPrimaryTensor:[g absoluteWithTensor:Rm name:nil]
                                                                  secondaryTensor:lvs_c(g, s->gp.dist_thresh) name:nil]
                                     toType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *cnt = lvs_mul(g, [g reshapeTensor:[g reductionSumWithTensor:inl axis:1 name:nil] withShape:@[@(S), @(H)] name:nil],
                                      [g reshapeTensor:valid withShape:@[@(S), @(H)] name:nil]);
        MPSGraphTensor *best = [g reductionArgMaximumWithTensor:cnt axis:1 name:nil];
        int32_t *offs = (int32_t *)malloc((size_t)S * sizeof(int32_t));
        if (offs == NULL) return 0;
        for (NSInteger k = 0; k < S; k++) offs[k] = (int32_t)(k * H);
        MPSGraphTensor *off = [g constantWithData:[NSData dataWithBytes:offs length:(size_t)S * 4u] shape:@[@(S), @1] dataType:MPSDataTypeInt32];
        free(offs);
        MPSGraphTensor *row = [g reshapeTensor:[g additionWithPrimaryTensor:[g castTensor:best toType:MPSDataTypeInt32 name:nil] secondaryTensor:off name:nil]
                                     withShape:@[@(S)] name:nil];
        MPSGraphTensor *n = [g reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:Nh withShape:@[@(S * H), @3] name:nil] indicesTensor:row axis:0 batchDimensions:0 name:nil]
                                   withShape:@[@(S), @3, @1] name:nil];
        MPSGraphTensor *d = [g reshapeTensor:[g gatherWithUpdatesTensor:[g reshapeTensor:dh withShape:@[@(S * H)] name:nil] indicesTensor:row axis:0 batchDimensions:0 name:nil]
                                   withShape:@[@(S), @1, @1] name:nil];
        MPSGraphTensor *tau = lvs_c(g, s->gp.dist_thresh);
        for (uint32_t it = 0u; it < s->gp.n_refine; it++) {
            MPSGraphTensor *hh = lvs_add(g, [g matrixMultiplicationWithPrimaryTensor:X secondaryTensor:n name:nil], d);
            MPSGraphTensor *mk = [g castTensor:[g lessThanOrEqualToWithPrimaryTensor:[g absoluteWithTensor:hh name:nil] secondaryTensor:tau name:nil]
                                        toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *m = [g reductionSumWithTensor:mk axis:1 name:nil];
            MPSGraphTensor *mean = lvs_div(g, [g reductionSumWithTensor:lvs_mul(g, X, mk) axis:1 name:nil], m);
            MPSGraphTensor *Xc = lvs_mul(g, lvs_sub(g, X, mean), mk);
            MPSGraphTensor *Cv = [g matrixMultiplicationWithPrimaryTensor:[g transposeTensor:Xc dimension:1 withDimension:2 name:nil] secondaryTensor:Xc name:nil];
            MPSGraphTensor *c00 = lvs_sl(g, lvs_sl(g, Cv, 1, 0, 1), 2, 0, 1), *c01 = lvs_sl(g, lvs_sl(g, Cv, 1, 0, 1), 2, 1, 1);
            MPSGraphTensor *c02 = lvs_sl(g, lvs_sl(g, Cv, 1, 0, 1), 2, 2, 1), *c11 = lvs_sl(g, lvs_sl(g, Cv, 1, 1, 1), 2, 1, 1);
            MPSGraphTensor *c12 = lvs_sl(g, lvs_sl(g, Cv, 1, 1, 1), 2, 2, 1), *c22 = lvs_sl(g, lvs_sl(g, Cv, 1, 2, 1), 2, 2, 1);
            MPSGraphTensor *a00 = lvs_sub(g, lvs_mul(g, c11, c22), lvs_mul(g, c12, c12));
            MPSGraphTensor *a01 = lvs_sub(g, lvs_mul(g, c02, c12), lvs_mul(g, c01, c22));
            MPSGraphTensor *a02 = lvs_sub(g, lvs_mul(g, c01, c12), lvs_mul(g, c02, c11));
            MPSGraphTensor *a11 = lvs_sub(g, lvs_mul(g, c00, c22), lvs_mul(g, c02, c02));
            MPSGraphTensor *a12 = lvs_sub(g, lvs_mul(g, c01, c02), lvs_mul(g, c00, c12));
            MPSGraphTensor *a22 = lvs_sub(g, lvs_mul(g, c00, c11), lvs_mul(g, c01, c01));
            MPSGraphTensor *Adj = [g concatTensors:@[[g concatTensors:@[a00, a01, a02] dimension:2 name:nil],
                                                     [g concatTensors:@[a01, a11, a12] dimension:2 name:nil],
                                                     [g concatTensors:@[a02, a12, a22] dimension:2 name:nil]]
                                         dimension:1 name:nil];
            MPSGraphTensor *v = n;
            for (int pw = 0; pw < 6; pw++) {
                v = [g matrixMultiplicationWithPrimaryTensor:Adj secondaryTensor:v name:nil];
                MPSGraphTensor *vl = [g squareRootWithTensor:[g reductionSumWithTensor:lvs_mul(g, v, v) axis:1 name:nil] name:nil];
                v = lvs_div(g, v, vl);
            }
            MPSGraphTensor *vz = lvs_sl(g, v, 1, 2, 1);
            v = lvs_mul(g, v, [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:vz secondaryTensor:lvs_c(g, 0.0) name:nil]
                                       truePredicateTensor:lvs_c(g, -1.0) falsePredicateTensor:lvs_c(g, 1.0) name:nil]);
            n = v;
            d = [g negativeWithTensor:[g matrixMultiplicationWithPrimaryTensor:mean secondaryTensor:n name:nil] name:nil];
        }
        MPSGraphTensor *heights = [g reshapeTensor:lvs_add(g, [g matrixMultiplicationWithPrimaryTensor:X secondaryTensor:n name:nil], d)
                                         withShape:@[@(S), @(N)] name:nil];
        MPSGraphTensor *planes = [g concatTensors:@[[g reshapeTensor:n withShape:@[@(S), @3] name:nil],
                                                    [g reshapeTensor:d withShape:@[@(S), @1] name:nil]]
                                        dimension:1 name:nil];
        NSArray *in_data = @[[[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:@[@(S * N), @4] dataType:MPSDataTypeFloat32],
                             [[MPSGraphTensorData alloc] initWithMTLBuffer:s->m0 shape:@[@(S * H * 3)] dataType:MPSDataTypeInt32]];
        NSArray *out_data = @[[[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(S), @4] dataType:MPSDataTypeFloat32],
                              [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:@[@(S), @(N)] dataType:MPSDataTypeFloat32]];
        NSArray *types = @[[[MPSGraphShapedType alloc] initWithShape:@[@(S * N), @4] dataType:MPSDataTypeFloat32],
                           [[MPSGraphShapedType alloc] initWithShape:@[@(S * H * 3)] dataType:MPSDataTypeInt32]];
        return lvs_mps_compile(&s->mps, g, @[P4, TI], types, @[planes, heights], in_data, out_data);
    }
}

// Pillar cells by floor, centroids by scatter-add, fused folded linear +
// ReLU by one matmul, max-pool by scatter-max into a padded [S][HW+1][C]
// grid (dropped points land in the extra cell). The per-pillar cap is not
// applied: the generated scans never exceed it, so this favours MPSGraph.
static int lvs_build_mps_pillar(lvs_state *s)
{
    @autoreleasepool {
        const bm_lidar_pillar_params *p = &s->pp;
        const NSInteger S = s->d0, N = s->d1, C = s->d2;
        const NSInteger HW = (NSInteger)p->grid_w * p->grid_h, R = HW + 1;
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *P4 = [g placeholderWithShape:@[@(S), @(N), @4] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *Wt = [g placeholderWithShape:@[@(C), @9] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *BN = [g placeholderWithShape:@[@(C), @5] dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *x = lvs_sl(g, P4, 2, 0, 1), *y = lvs_sl(g, P4, 2, 1, 1);
        MPSGraphTensor *z = lvs_sl(g, P4, 2, 2, 1), *it = lvs_sl(g, P4, 2, 3, 1);
        MPSGraphTensor *sz = lvs_c(g, p->pillar_size);
        MPSGraphTensor *fx = [g floorWithTensor:lvs_div(g, lvs_sub(g, x, lvs_c(g, p->x_min)), sz) name:nil];
        MPSGraphTensor *fy = [g floorWithTensor:lvs_div(g, lvs_sub(g, y, lvs_c(g, p->y_min)), sz) name:nil];
        MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:z secondaryTensor:lvs_c(g, p->z_min) name:nil]
                                            secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:z secondaryTensor:lvs_c(g, p->z_max) name:nil] name:nil];
        ok = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:fx secondaryTensor:lvs_c(g, 0.0) name:nil] name:nil];
        ok = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g lessThanWithPrimaryTensor:fx secondaryTensor:lvs_c(g, p->grid_w) name:nil] name:nil];
        ok = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:fy secondaryTensor:lvs_c(g, 0.0) name:nil] name:nil];
        ok = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g lessThanWithPrimaryTensor:fy secondaryTensor:lvs_c(g, p->grid_h) name:nil] name:nil];
        MPSGraphTensor *cell = [g selectWithPredicateTensor:ok truePredicateTensor:lvs_add(g, lvs_mul(g, fy, lvs_c(g, p->grid_w)), fx)
                                       falsePredicateTensor:lvs_c(g, (double)HW) name:nil];
        float *soff = (float *)malloc((size_t)S * sizeof(float));
        if (soff == NULL) return 0;
        for (NSInteger k = 0; k < S; k++) soff[k] = (float)(k * R);
        MPSGraphTensor *so = [g constantWithData:[NSData dataWithBytes:soff length:(size_t)S * 4u] shape:@[@(S), @1, @1] dataType:MPSDataTypeFloat32];
        free(soff);
        MPSGraphTensor *rowf = lvs_add(g, cell, so);
        MPSGraphTensor *row = [g reshapeTensor:[g castTensor:rowf toType:MPSDataTypeInt32 name:nil] withShape:@[@(S * N)] name:nil];
        MPSGraphTensor *zr = [g broadcastTensor:lvs_c(g, 0.0) toShape:@[@(S * R)] name:nil];
        MPSGraphTensor *(^ssum)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *v) {
            return [g scatterWithDataTensor:zr updatesTensor:[g reshapeTensor:v withShape:@[@(S * N)] name:nil]
                              indicesTensor:row axis:0 mode:MPSGraphScatterModeAdd name:nil];
        };
        MPSGraphTensor *(^back)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *v) {
            return [g reshapeTensor:[g gatherWithUpdatesTensor:v indicesTensor:row axis:0 batchDimensions:0 name:nil]
                          withShape:@[@(S), @(N), @1] name:nil];
        };
        MPSGraphTensor *one = [g broadcastTensor:lvs_c(g, 1.0) toShape:@[@(S), @(N), @1] name:nil];
        MPSGraphTensor *cntp = back(ssum(one));
        MPSGraphTensor *cx = lvs_div(g, back(ssum(x)), cntp), *cy = lvs_div(g, back(ssum(y)), cntp);
        MPSGraphTensor *cz = lvs_div(g, back(ssum(z)), cntp);
        MPSGraphTensor *half = lvs_c(g, 0.5);
        MPSGraphTensor *xp = lvs_add(g, lvs_c(g, p->x_min), lvs_mul(g, lvs_add(g, fx, half), sz));
        MPSGraphTensor *yp = lvs_add(g, lvs_c(g, p->y_min), lvs_mul(g, lvs_add(g, fy, half), sz));
        MPSGraphTensor *F = [g concatTensors:@[x, y, z, it, lvs_sub(g, x, cx), lvs_sub(g, y, cy), lvs_sub(g, z, cz),
                                               lvs_sub(g, x, xp), lvs_sub(g, y, yp)]
                                   dimension:2 name:nil];
        MPSGraphTensor *sf = lvs_div(g, lvs_sl(g, BN, 1, 1, 1),
                                     [g squareRootWithTensor:lvs_add(g, lvs_sl(g, BN, 1, 4, 1), lvs_c(g, p->bn_eps)) name:nil]);
        MPSGraphTensor *Wf = lvs_mul(g, Wt, sf);
        MPSGraphTensor *bf = lvs_add(g, lvs_mul(g, lvs_sub(g, lvs_sl(g, BN, 1, 0, 1), lvs_sl(g, BN, 1, 3, 1)), sf), lvs_sl(g, BN, 1, 2, 1));
        MPSGraphTensor *Y = [g matrixMultiplicationWithPrimaryTensor:[g reshapeTensor:F withShape:@[@(S * N), @9] name:nil]
                                                     secondaryTensor:[g transposeTensor:Wf dimension:0 withDimension:1 name:nil] name:nil];
        Y = [g reLUWithTensor:lvs_add(g, Y, [g reshapeTensor:bf withShape:@[@1, @(C)] name:nil]) name:nil];
        int32_t *ar = (int32_t *)malloc((size_t)C * sizeof(int32_t));
        if (ar == NULL) return 0;
        for (NSInteger k = 0; k < C; k++) ar[k] = (int32_t)k;
        MPSGraphTensor *cr = [g constantWithData:[NSData dataWithBytes:ar length:(size_t)C * 4u] shape:@[@1, @(C)] dataType:MPSDataTypeInt32];
        free(ar);
        MPSGraphTensor *Cc = [g constantWithScalar:(double)C dataType:MPSDataTypeInt32];
        MPSGraphTensor *fidx = [g reshapeTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:row withShape:@[@(S * N), @1] name:nil]
                                                                                              secondaryTensor:Cc name:nil]
                                                             secondaryTensor:cr name:nil]
                                      withShape:@[@(S * N * C)] name:nil];
        MPSGraphTensor *zb = [g broadcastTensor:lvs_c(g, 0.0) toShape:@[@(S * R * C)] name:nil];
        MPSGraphTensor *pool = [g scatterWithDataTensor:zb updatesTensor:[g reshapeTensor:Y withShape:@[@(S * N * C)] name:nil]
                                          indicesTensor:fidx axis:0 mode:MPSGraphScatterModeMax name:nil];
        MPSGraphTensor *grid = lvs_sl(g, [g reshapeTensor:pool withShape:@[@(S), @(R), @(C)] name:nil], 1, 0, HW);
        MPSGraphTensor *bev = [g transposeTensor:grid dimension:1 withDimension:2 name:nil];
        NSArray *in_data = @[[[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:@[@(S), @(N), @4] dataType:MPSDataTypeFloat32],
                             [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:@[@(C), @9] dataType:MPSDataTypeFloat32],
                             [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:@[@(C), @5] dataType:MPSDataTypeFloat32]];
        NSArray *out_data = @[[[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(S), @(C), @(HW)] dataType:MPSDataTypeFloat32]];
        NSArray *types = @[[[MPSGraphShapedType alloc] initWithShape:@[@(S), @(N), @4] dataType:MPSDataTypeFloat32],
                           [[MPSGraphShapedType alloc] initWithShape:@[@(C), @9] dataType:MPSDataTypeFloat32],
                           [[MPSGraphShapedType alloc] initWithShape:@[@(C), @5] dataType:MPSDataTypeFloat32]];
        return lvs_mps_compile(&s->mps, g, @[P4, Wt, BN], types, @[bev], in_data, out_data);
    }
}

// ---------------------------------------------------------------------------
// Runs, checks and the prepare entry point
// ---------------------------------------------------------------------------

static bm_status lvs_run_ours_once(lvs_state *s)
{
    switch (s->kind) {
    case LVS_GROUND:
        return bm_gpu_lidar_ground_f32(s->ctx, lvs_buf(s->in0), lvs_buf(s->o0), lvs_buf(s->o1),
                                       lvs_null(), lvs_null(), &s->gp, NULL);
    case LVS_FPFH:
        return bm_gpu_lidar_fpfh_f32(s->ctx, lvs_buf(s->in0), lvs_buf(s->in1), lvs_buf(s->o0),
                                     lvs_buf(s->o1), lvs_null(), &s->fp, NULL);
    case LVS_NDT:
        return bm_gpu_lidar_ndt_f32(s->ctx, lvs_buf(s->in0), lvs_buf(s->in1), lvs_null(),
                                    lvs_buf(s->o0), lvs_null(), &s->np, NULL);
    case LVS_GICP:
        return bm_gpu_lidar_gicp_f32(s->ctx, lvs_buf(s->in0), lvs_buf(s->in1), lvs_buf(s->in2),
                                     lvs_buf(s->in3), lvs_null(), lvs_buf(s->o0), lvs_null(),
                                     &s->cp, NULL);
    case LVS_PILLAR:
        return bm_gpu_lidar_pillar_f32(s->ctx, lvs_buf(s->in0), lvs_buf(s->in1), lvs_buf(s->in2),
                                       lvs_buf(s->o0), lvs_null(), lvs_null(), &s->pp, NULL);
    case LVS_WAVE:
        return bm_gpu_lidar_waveform_f32(s->ctx, lvs_buf(s->in0), lvs_null(), lvs_buf(s->o0),
                                         lvs_null(), &s->wp, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status lvs_run_base_once(const lvs_state *s, lvs_cand cand)
{
    if (cand >= LC_MPSG_EXL1) return lvs_mps_run(&s->mps, cand);
    switch (s->kind) {
    case LVS_GROUND: lvs_ground_base(s, cand == LC_CBLAS_10C); return BM_OK;
    case LVS_FPFH: lvs_fpfh_base(s, cand == LC_VFORCE_10C); return BM_OK;
    case LVS_NDT: lvs_ndt_base(s, cand == LC_VFLAPACK_10C); return BM_OK;
    case LVS_GICP: lvs_gicp_base(s, cand == LC_LAPACK_10C); return BM_OK;
    case LVS_PILLAR: lvs_pillar_base(s, cand == LC_CBLAS_10C); return BM_OK;
    case LVS_WAVE: lvs_wave_base(s, cand == LC_VFLAPACK_10C); return BM_OK;
    }
    return BM_ERR_ARG;
}

static void lvs_corrupt_side(const lvs_state *s, int side)
{
    id<MTLBuffer> b = (side == VS_OURS) ? s->o0 : s->b0;
    if (b != nil) ((float *)b.contents)[0] = NAN;
}

static int lvs_verify_side(const lvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = NULL;
    if (s->o1 != nil) p1 = (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents);
    switch (s->kind) {
    case LVS_GROUND: {
        double e0 = lvs_max_abs(p0, s->ref0, s->n0), e1 = lvs_max_abs(p1, s->ref1, s->n1);
        snprintf(note, nsz, "plane=%.2e height=%.2e (tol 1e-4/1e-3)", e0, e1);
        return isfinite(e0) && isfinite(e1) && e0 <= 1.0e-4 && e1 <= 1.0e-3;
    }
    case LVS_FPFH: {
        double e0 = lvs_max_abs(p0, s->ref0, s->n0);
        size_t bad = 0u, n = s->n1 / 33u;
        double e1 = 0.0;
        for (size_t i = 0u; i < n; i++) {
            double e = lvs_max_abs(p1 + i * 33u, s->ref1 + i * 33u, 33u);
            if (!isfinite(e)) {
                bad = n;
                break;
            }
            if (e > 0.05) bad++;
            else if (e > e1) e1 = e;
        }
        double frac = n ? (double)bad / (double)n : 1.0;
        snprintf(note, nsz, "normal=%.2e fpfh=%.2e binflip=%.2e (tol 1e-4/5e-2/2e-3)", e0, e1, frac);
        return isfinite(e0) && e0 <= 1.0e-4 && frac <= 2.0e-3;
    }
    case LVS_NDT:
    case LVS_GICP: {
        double e0 = lvs_max_abs(p0, s->ref0, s->n0);
        snprintf(note, nsz, "pose max_abs=%.2e (tol 1e-4)", e0);
        return isfinite(e0) && e0 <= 1.0e-4;
    }
    case LVS_PILLAR: {
        double e0 = lvs_max_rel(p0, s->ref0, s->n0);
        snprintf(note, nsz, "bev max_rel=%.2e (tol 1e-5)", e0);
        return isfinite(e0) && e0 <= 1.0e-5;
    }
    case LVS_WAVE: {
        double e0 = lvs_max_rel(p0, s->ref0, s->n0);
        snprintf(note, nsz, "params max_rel=%.2e (tol 1e-3)", e0);
        return isfinite(e0) && e0 <= 1.0e-3;
    }
    }
    return 0;
}

static bm_status lvs_sample(void *vstate, int side, uint32_t calls, uint64_t *ns)
{
    lvs_state *s = (lvs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? lvs_run_ours_once(s) : lvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static int lvs_alloc_ws(lvs_state *s, size_t stride_floats)
{
    s->ws_stride = stride_floats;
    s->ws_base = malloc(LVS_CPU_THREADS * stride_floats * sizeof(float));
    return s->ws_base != NULL;
}

// Sets up one case: inputs, our context and outputs, every base candidate,
// and the reference (the zero-malloc GCD base's own result).
static bm_status lvs_setup(lvs_state *s, lvs_cand *cands, int *n_cands, double *bytes,
                           double *flops, char *message, size_t message_size)
{
    const uint32_t d0 = s->d0, d1 = s->d1, d2 = s->d2;
    int nc = 0;
    switch (s->kind) {
    case LVS_GROUND: {
        if (d0 > BM_LIDAR_GROUND_MAX_SCANS || d1 < 64u || d1 > BM_LIDAR_GROUND_MAX_POINTS ||
            d2 > BM_LIDAR_GROUND_MAX_HYPS) {
            snprintf(message, message_size, "ground dims out of bounds");
            return BM_ERR_ARG;
        }
        uint64_t mem = (uint64_t)d0 * d1 * 24ull + (uint64_t)d0 * d1 * d2 * 4ull;
        if (mem > LVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "ground exceeds 6 GiB cap");
            return BM_ERR_MEMORY;
        }
        s->gp = bm_lidar_ground_params_default(d0, d1, d2);
        s->gp.dist_thresh = LVS_GROUND_TAU;
        s->gp.n_refine = LVS_GROUND_REFINE;
        s->in0 = lvs_alloc((size_t)d0 * d1 * 16u);
        s->o0 = lvs_alloc((size_t)d0 * 16u);
        s->o1 = lvs_alloc((size_t)d0 * d1 * 4u);
        s->b0 = lvs_alloc((size_t)d0 * 16u);
        s->b1 = lvs_alloc((size_t)d0 * d1 * 4u);
        s->m0 = lvs_alloc((size_t)d0 * d2 * 12u);
        s->n0 = (size_t)d0 * 4u;
        s->n1 = (size_t)d0 * d1;
        if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->m0 ||
            !lvs_alloc_ws(s, (size_t)d2 * 6u + (size_t)LVS_COUNT_BLOCK * d2)) {
            snprintf(message, message_size, "OOM allocating ground buffers");
            return BM_ERR_MEMORY;
        }
        lvs_gen_ground(d0, d1, (float *)s->in0.contents);
        int32_t *tri = (int32_t *)s->m0.contents;
        for (uint32_t sc = 0u; sc < d0; sc++) {
            for (uint32_t h = 0u; h < d2; h++) {
                uint32_t t3[3];
                lvs_ground_triple(d1, s->gp.seed, sc, h, t3);
                for (int k = 0; k < 3; k++) tri[((size_t)sc * d2 + h) * 3u + (uint32_t)k] = (int32_t)(sc * d1 + t3[k]);
            }
        }
        if (lvs_build_mps_ground(s)) {
            s->has_mps = 1;
            cands[nc++] = LC_MPSG_EXL1;
            cands[nc++] = LC_MPSG_EXL0;
            cands[nc++] = LC_MPSG_L1;
            cands[nc++] = LC_MPSG_L0;
        }
        cands[nc++] = LC_CBLAS_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * d1 * 20.0;
        *flops = (double)d0 * d1 * d2 * 7.0 + (double)d0 * d1 * 20.0 * LVS_GROUND_REFINE;
        break;
    }
    case LVS_FPFH: {
        if (d0 < 64u || d0 > BM_LIDAR_FPFH_MAX_POINTS || d1 < 4u || d1 > BM_LIDAR_FPFH_MAX_K) {
            snprintf(message, message_size, "fpfh dims out of bounds");
            return BM_ERR_ARG;
        }
        s->fp = bm_lidar_fpfh_params_default(d0, d1);
        s->fp.view_z = 50.0f;
        s->in0 = lvs_alloc((size_t)d0 * 16u);
        s->in1 = lvs_alloc((size_t)d0 * d1 * 4u);
        s->o0 = lvs_alloc((size_t)d0 * 16u);
        s->o1 = lvs_alloc((size_t)d0 * 33u * 4u);
        s->b0 = lvs_alloc((size_t)d0 * 16u);
        s->b1 = lvs_alloc((size_t)d0 * 33u * 4u);
        s->m1 = lvs_alloc((size_t)d0 * 33u * 4u);
        s->n0 = (size_t)d0 * 4u;
        s->n1 = (size_t)d0 * 33u;
        if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->m1 ||
            !lvs_alloc_ws(s, (size_t)d1 * 6u + 64u)) {
            snprintf(message, message_size, "OOM allocating fpfh buffers");
            return BM_ERR_MEMORY;
        }
        lvs_gen_fpfh(d0, d1, (float *)s->in0.contents, (uint32_t *)s->in1.contents);
        cands[nc++] = LC_VFORCE_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * (16.0 + 4.0 * d1 + 16.0 + 132.0);
        *flops = (double)d0 * d1 * (60.0 + 33.0 * 2.0);
        break;
    }
    case LVS_NDT: {
        if (d0 > BM_LIDAR_NDT_MAX_SCANS || d1 < 64u || d1 > BM_LIDAR_NDT_MAX_POINTS ||
            d2 == 0u || d2 > BM_LIDAR_NDT_MAX_ITERS) {
            snprintf(message, message_size, "ndt dims out of bounds");
            return BM_ERR_ARG;
        }
        s->np = bm_lidar_ndt_params_default(d0, d1, d2);
        s->np.grid_x = 96u;
        s->np.grid_y = 96u;
        s->np.grid_z = 8u;
        s->np.origin_x = -48.0f;
        s->np.origin_y = -48.0f;
        s->np.origin_z = -3.0f;
        const size_t nv = (size_t)96u * 96u * 8u;
        s->in0 = lvs_alloc((size_t)d0 * d1 * 16u);
        s->in1 = lvs_alloc(nv * 48u);
        s->o0 = lvs_alloc((size_t)d0 * 48u);
        s->b0 = lvs_alloc((size_t)d0 * 48u);
        s->n0 = (size_t)d0 * 12u;
        if (!s->in0 || !s->in1 || !s->o0 || !s->b0 || !lvs_alloc_ws(s, (size_t)d1 * 3u)) {
            snprintf(message, message_size, "OOM allocating ndt buffers");
            return BM_ERR_MEMORY;
        }
        if (!lvs_gen_ndt(s, d0, d1)) {
            snprintf(message, message_size, "ndt map generation failed");
            return BM_ERR_ARG;
        }
        cands[nc++] = LC_VFLAPACK_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * d1 * 16.0 + (double)nv * 48.0;
        *flops = (double)d0 * d1 * d2 * 140.0;
        break;
    }
    case LVS_GICP: {
        if (d0 > BM_LIDAR_GICP_MAX_SCANS || d1 < 64u || d1 > BM_LIDAR_GICP_MAX_PAIRS ||
            d2 == 0u || d2 > BM_LIDAR_GICP_MAX_ITERS) {
            snprintf(message, message_size, "gicp dims out of bounds");
            return BM_ERR_ARG;
        }
        uint64_t mem = (uint64_t)d0 * d1 * 80ull;
        if (mem > LVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "gicp exceeds 6 GiB cap");
            return BM_ERR_MEMORY;
        }
        s->cp = bm_lidar_gicp_params_default(d0, d1, d2);
        s->cp.robust = BM_LIDAR_ROBUST_HUBER;
        s->cp.robust_k = 3.0f;
        s->in0 = lvs_alloc((size_t)d0 * d1 * 16u);
        s->in1 = lvs_alloc((size_t)d0 * d1 * 16u);
        s->in2 = lvs_alloc((size_t)d0 * d1 * 24u);
        s->in3 = lvs_alloc((size_t)d0 * d1 * 24u);
        s->o0 = lvs_alloc((size_t)d0 * 48u);
        s->b0 = lvs_alloc((size_t)d0 * 48u);
        s->n0 = (size_t)d0 * 12u;
        if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->o0 || !s->b0 || !lvs_alloc_ws(s, 16u)) {
            snprintf(message, message_size, "OOM allocating gicp buffers");
            return BM_ERR_MEMORY;
        }
        lvs_gen_gicp(d0, d1, (float *)s->in0.contents, (float *)s->in1.contents,
                     (float *)s->in2.contents, (float *)s->in3.contents);
        cands[nc++] = LC_LAPACK_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * d1 * 80.0;
        *flops = (double)d0 * d1 * d2 * 260.0;
        break;
    }
    case LVS_PILLAR: {
        if (d0 > BM_LIDAR_PILLAR_MAX_SCANS || d1 < 64u || d1 > BM_LIDAR_PILLAR_MAX_POINTS ||
            d2 == 0u || d2 > BM_LIDAR_PILLAR_MAX_CHANNELS) {
            snprintf(message, message_size, "pillar dims out of bounds");
            return BM_ERR_ARG;
        }
        const size_t HW = (size_t)LVS_PILLAR_GRID * LVS_PILLAR_GRID;
        uint64_t mem = (uint64_t)d0 * (d1 * 16ull + d2 * HW * 8ull) +
                       (uint64_t)d0 * d1 * d2 * 4ull;
        if (mem > LVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "pillar exceeds 6 GiB cap");
            return BM_ERR_MEMORY;
        }
        s->pp = bm_lidar_pillar_params_default(d0, d1, d2);
        s->pp.grid_w = LVS_PILLAR_GRID;
        s->pp.grid_h = LVS_PILLAR_GRID;
        s->pp.max_per_pillar = LVS_PILLAR_CAP;
        s->in0 = lvs_alloc((size_t)d0 * d1 * 16u);
        s->in1 = lvs_alloc((size_t)d2 * 36u);
        s->in2 = lvs_alloc((size_t)d2 * 20u);
        s->o0 = lvs_alloc((size_t)d0 * d2 * HW * 4u);
        s->b0 = lvs_alloc((size_t)d0 * d2 * HW * 4u);
        s->n0 = (size_t)d0 * d2 * HW;
        if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->b0 ||
            !lvs_alloc_ws(s, (size_t)d2 * 10u + HW * 4u + (size_t)d1 * (1u + 9u + d2))) {
            snprintf(message, message_size, "OOM allocating pillar buffers");
            return BM_ERR_MEMORY;
        }
        lvs_gen_pillar(d0, d1, d2, (float *)s->in0.contents, (float *)s->in1.contents,
                       (float *)s->in2.contents);
        if (lvs_build_mps_pillar(s)) {
            s->has_mps = 1;
            cands[nc++] = LC_MPSG_EXL1;
            cands[nc++] = LC_MPSG_EXL0;
            cands[nc++] = LC_MPSG_L1;
            cands[nc++] = LC_MPSG_L0;
        }
        cands[nc++] = LC_CBLAS_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * d1 * 16.0 + (double)d0 * d2 * HW * 4.0;
        *flops = (double)d0 * d1 * d2 * 20.0;
        break;
    }
    case LVS_WAVE: {
        if (d0 > BM_LIDAR_WAVE_MAX_PULSES || d1 < 16u || d1 > BM_LIDAR_WAVE_MAX_SAMPLES || d2 == 0u ||
            d2 > BM_LIDAR_WAVE_MAX_ECHOES) {
            snprintf(message, message_size, "waveform dims out of bounds");
            return BM_ERR_ARG;
        }
        const uint32_t npar = 1u + 3u * d2;
        s->wp = bm_lidar_waveform_params_default(d0, d1, d2);
        s->wp.n_iters = LVS_WAVE_ITERS;
        s->in0 = lvs_alloc((size_t)d0 * d1 * 4u);
        s->o0 = lvs_alloc((size_t)d0 * npar * 4u);
        s->b0 = lvs_alloc((size_t)d0 * npar * 4u);
        s->n0 = (size_t)d0 * npar;
        if (!s->in0 || !s->o0 || !s->b0 || !lvs_alloc_ws(s, (size_t)d1 * (npar + 2u + 2u * d2))) {
            snprintf(message, message_size, "OOM allocating waveform buffers");
            return BM_ERR_MEMORY;
        }
        lvs_gen_wave(d0, d1, d2, (float *)s->in0.contents);
        cands[nc++] = LC_VFLAPACK_10C;
        cands[nc++] = LC_GCD_10C;
        *bytes = (double)d0 * (d1 + npar) * 4.0;
        *flops = (double)d0 * d1 * LVS_WAVE_ITERS * (12.0 * d2 + (double)(npar + 1u) * (npar + 2u));
        break;
    }
    }
    lvs_run_base_once(s, LC_GCD_10C);
    s->ref0 = (float *)malloc(s->n0 * sizeof(float));
    if (s->ref0 == NULL) return BM_ERR_MEMORY;
    memcpy(s->ref0, s->b0.contents, s->n0 * sizeof(float));
    if (s->n1 > 0u) {
        s->ref1 = (float *)malloc(s->n1 * sizeof(float));
        if (s->ref1 == NULL) return BM_ERR_MEMORY;
        memcpy(s->ref1, s->b1.contents, s->n1 * sizeof(float));
    }
    *n_cands = nc;
    return BM_OK;
}

bm_status vs_lidar_prepare(const vs_request *request, vs_pair *pair, char *message,
                           size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status st = lvs_open_metal(message, message_size);
        if (st != BM_OK) return st;
        lvs_kind kind;
        int want_dims = 3;
        if (strcmp(request->name, "lidar.hetero.ground.f32") == 0) {
            kind = LVS_GROUND;
        } else if (strcmp(request->name, "lidar.hetero.fpfh.f32") == 0) {
            kind = LVS_FPFH;
            want_dims = 2;
        } else if (strcmp(request->name, "lidar.hetero.ndt.f32") == 0) {
            kind = LVS_NDT;
        } else if (strcmp(request->name, "lidar.hetero.gicp.f32") == 0) {
            kind = LVS_GICP;
        } else if (strcmp(request->name, "lidar.hetero.pillar.f32") == 0) {
            kind = LVS_PILLAR;
        } else if (strcmp(request->name, "lidar.hetero.waveform.f32") == 0) {
            kind = LVS_WAVE;
        } else {
            snprintf(message, message_size, "unknown lidar case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "'%s' wants %d dimensions", request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }
        lvs_state *s = (lvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "OOM allocating lidar bench state");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 0u;
        st = bm_gpu_lidar_create((__bridge void *)g_lvs_dev, (__bridge void *)g_lvs_q,
                                 BM_LIDAR_HETERO, &s->ctx, message, message_size);
        if (st != BM_OK) {
            lvs_release(s);
            return st;
        }
        lvs_cand cands[LVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;
        st = lvs_setup(s, cands, &n_cands, &bytes, &flops, message, message_size);
        if (st != BM_OK) {
            lvs_release(s);
            return st;
        }

        st = lvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            lvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) lvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] =
            lvs_verify_side(s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;
        for (int ci = 0; ci < n_cands; ci++) {
            lvs_cand c = cands[ci];
            bm_status cs = lvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && lvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", lvs_cand_name(c), cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < LVS_TRIAL_WARM_NS) {
                    if (lvs_run_base_once(s, c) != BM_OK) {
                        cpass = 0;
                        break;
                    }
                }
            }
            if (cpass) {
                double ts[LVS_TRIAL_SAMPLES];
                for (int r = 0; r < LVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = lvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) {
                        cpass = 0;
                        break;
                    }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, LVS_TRIAL_SAMPLES, sizeof(double), lvs_cmp_double);
                    med = ts[LVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", lvs_cand_name(c), med);
                double sh = lvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", lvs_cand_name(c));
            }
            size_t el = strlen(entry);
            if (tpos + el + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, el + 1u);
                tpos += el;
            }
        }
        if (best_idx < 0) {
            snprintf(message, message_size, "all base candidates failed verification (trials: %s, last: %s)",
                     trials_buf, last_fail);
            lvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = lvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base failed: %s", bm_status_str(st));
            lvs_release(s);
            return st;
        }
        if (request->corrupt == VS_BASE) lvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] =
            lvs_verify_side(s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // One verified call above plus three calibration calls: four in all.
        for (int w = 0; w < 3; w++) (void)lvs_run_ours_once(s);

        pair->state = s;
        pair->sample = lvs_sample;
        pair->release = lvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", lvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
