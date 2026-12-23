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

#include <baremetal/mech.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define MVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define MVS_PARTS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 10000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull

typedef enum mvs_case {
    MVS_FRAME3D = 0,
    MVS_PLATE = 1,
    MVS_SEISMIC = 2,
    MVS_BUCKLING = 3,
    MVS_TOPOPT = 4,
    MVS_RESP_SPEC = 5,
} mvs_case;

typedef enum mvs_cand {
    MC_GCD10 = 0,
    MC_VDSP = 1,
    MC_VFORCE = 2,
    MC_LAPACK = 3,
    MC_MG_EX1 = 4,
    MC_MG_EX1_EV = 5,
    MC_MG_EX0 = 6,
    MC_MG_EX0_EV = 7,
    MC_MG_L1 = 8,
    MC_MG_L1_EV = 9,
    MC_MG_L0 = 10,
    MC_MG_L0_EV = 11,
} mvs_cand;

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD10: return "gcd10";
    case MC_VDSP: return "vdsp";
    case MC_VFORCE: return "vforce";
    case MC_LAPACK: return "lapack";
    case MC_MG_EX1: return "ex1";
    case MC_MG_EX1_EV: return "ex1.ev";
    case MC_MG_EX0: return "ex0";
    case MC_MG_EX0_EV: return "ex0.ev";
    case MC_MG_L1: return "l1";
    case MC_MG_L1_EV: return "l1.ev";
    case MC_MG_L0: return "l0";
    case MC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int mvs_is_mpsg(mvs_cand c)
{
    return c >= MC_MG_EX1 && c <= MC_MG_L0_EV;
}

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_q;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status open_mvs_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) return BM_OK;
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
    g_mvs_dev = dev;
    g_mvs_q = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_mvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_mvs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static inline bm_mech_buf mvs_buf(id<MTLBuffer> b)
{
    return (bm_mech_buf){(__bridge void *)b, 0u};
}

static inline bm_mech_buf mvs_null_buf(void)
{
    return (bm_mech_buf){NULL, 0u};
}

static bm_status wait_cb_mvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_mvs_sig;
        [cb encodeSignalEvent:g_mvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_mvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > MVS_SPIN_TIMEOUT_NS) {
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

static uint64_t mvs_rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float mvs_u01(uint64_t *st)
{
    return (float)((mvs_rng_next(st) >> 40) * (1.0 / 16777216.0));
}

static int mvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), mvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double mvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void mvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double mvs_rel_l2(const float *a, const float *b, size_t n)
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
// MPSGraph Compiled Step / Program Wrapper (Zero libbaremetal Dependencies)
// ---------------------------------------------------------------------------

@interface BmMechMgStep : NSObject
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

@implementation BmMechMgStep
@end

static BmMechMgStep *mvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmMechMgStep *s = [BmMechMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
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

static bm_status mvs_encode_step(MPSCommandBuffer *mcb, BmMechMgStep *s)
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
// Standalone Host Physics Helpers (Zero Calls Into libbaremetal)
// ---------------------------------------------------------------------------

// Builds MITC4 12x12 Ke, interior 9-pt 3x3 stencil W_int[81], and interior
// 3x3 block diagonal inverse Minv_int[9] (all-clamped BCs).
static void base_build_plate_mitc4(double hx, double hy, double E, double nu,
                                   double h, double kappa, float w_int[81],
                                   float minv_int[9])
{
    double D = E * h * h * h / (12.0 * (1.0 - nu * nu));
    double G = E / (2.0 * (1.0 + nu));
    double S = kappa * G * h;
    double Ke[12][12];
    memset(Ke, 0, sizeof Ke);
    const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    const double xi_n[4] = {-1.0, 1.0, 1.0, -1.0};
    const double et_n[4] = {-1.0, -1.0, 1.0, 1.0};
    double db00 = D, db01 = D * nu, db22 = D * 0.5 * (1.0 - nu);
    double jac = 0.25 * hx * hy;

    for (int gx = 0; gx < 2; gx++) {
        for (int gy = 0; gy < 2; gy++) {
            double xi = gp[gx], et = gp[gy];
            double dNx[4], dNy[4];
            for (int a = 0; a < 4; a++) {
                dNx[a] = 0.5 * xi_n[a] * (1.0 + et_n[a] * et) / hx;
                dNy[a] = 0.5 * et_n[a] * (1.0 + xi_n[a] * xi) / hy;
            }
            for (int a = 0; a < 4; a++) {
                int ia_tx = 3 * a + 1, ia_ty = 3 * a + 2;
                for (int b = 0; b < 4; b++) {
                    int ib_tx = 3 * b + 1, ib_ty = 3 * b + 2;
                    Ke[ia_tx][ib_tx] +=
                        jac * (db00 * dNx[a] * dNx[b] + db22 * dNy[a] * dNy[b]);
                    Ke[ia_tx][ib_ty] +=
                        jac * (db01 * dNx[a] * dNy[b] + db22 * dNy[a] * dNx[b]);
                    Ke[ia_ty][ib_tx] +=
                        jac * (db01 * dNy[a] * dNx[b] + db22 * dNx[a] * dNy[b]);
                    Ke[ia_ty][ib_ty] +=
                        jac * (db00 * dNy[a] * dNy[b] + db22 * dNx[a] * dNx[b]);
                }
            }
        }
    }
    double bB[12] = {0}, bT[12] = {0}, bL[12] = {0}, bR[12] = {0};
    bB[0] = -1.0 / hx; bB[3] = 1.0 / hx; bB[1] = -0.5; bB[4] = -0.5;
    bT[9] = -1.0 / hx; bT[6] = 1.0 / hx; bT[10] = -0.5; bT[7] = -0.5;
    bL[0] = -1.0 / hy; bL[9] = 1.0 / hy; bL[2] = -0.5; bL[11] = -0.5;
    bR[3] = -1.0 / hy; bR[6] = 1.0 / hy; bR[5] = -0.5; bR[8] = -0.5;
    double sf = S * hx * hy / 3.0;
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            Ke[i][j] += sf * (bB[i] * bB[j] +
                              0.5 * (bB[i] * bT[j] + bT[i] * bB[j]) +
                              bT[i] * bT[j] + bL[i] * bL[j] +
                              0.5 * (bL[i] * bR[j] + bR[i] * bL[j]) +
                              bR[i] * bR[j]);
        }
    }

    const int c_node[4] = {2, 3, 1, 0};
    const int ex_off[4] = {-1, 0, -1, 0};
    const int ey_off[4] = {-1, -1, 0, 0};
    const int nx_loc[4] = {0, 1, 1, 0};
    const int ny_loc[4] = {0, 0, 1, 1};
    double W[9][3][3];
    memset(W, 0, sizeof W);
    for (int q = 0; q < 4; q++) {
        int cn = c_node[q];
        for (int b = 0; b < 4; b++) {
            int di = ex_off[q] + nx_loc[b];
            int dj = ey_off[q] + ny_loc[b];
            int slot = (dj + 1) * 3 + (di + 1);
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    W[slot][r][c] += Ke[3 * cn + r][3 * b + c];
                }
            }
        }
    }
    for (int s = 0; s < 9; s++) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                w_int[s * 9 + r * 3 + c] = (float)W[s][r][c];
            }
        }
    }
    // Center block A = W[4]
    double A[3][3];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) A[r][c] = W[4][r][c];
    double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                 A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                 A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
    double inv[3][3] = {
        {(A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det,
         (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det,
         (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det},
        {(A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det,
         (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det,
         (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det},
        {(A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det,
         (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det,
         (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det}
    };
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) minv_int[r * 3 + c] = (float)inv[r][c];
}

// Standalone E=1 8x8 Q4 stiffness matrix for Apple TopOpt baselines.
static void base_build_q4_k0(double nu, float k0_out[64])
{
    double K[8][8];
    memset(K, 0, sizeof K);
    const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    const double xi_n[4] = {-1.0, 1.0, 1.0, -1.0};
    const double et_n[4] = {-1.0, -1.0, 1.0, 1.0};
    double c = 1.0 / (1.0 - nu * nu);
    double D00 = c, D01 = c * nu, D22 = c * 0.5 * (1.0 - nu);
    for (int gx = 0; gx < 2; gx++) {
        for (int gy = 0; gy < 2; gy++) {
            double xi = gp[gx], et = gp[gy];
            double dNx[4], dNy[4];
            for (int a = 0; a < 4; a++) {
                dNx[a] = 0.5 * xi_n[a] * (1.0 + et_n[a] * et);
                dNy[a] = 0.5 * et_n[a] * (1.0 + xi_n[a] * xi);
            }
            for (int a = 0; a < 4; a++) {
                for (int b = 0; b < 4; b++) {
                    K[2 * a][2 * b] +=
                        0.25 * (D00 * dNx[a] * dNx[b] + D22 * dNy[a] * dNy[b]);
                    K[2 * a][2 * b + 1] +=
                        0.25 * (D01 * dNx[a] * dNy[b] + D22 * dNy[a] * dNx[b]);
                    K[2 * a + 1][2 * b] +=
                        0.25 * (D01 * dNy[a] * dNx[b] + D22 * dNx[a] * dNy[b]);
                    K[2 * a + 1][2 * b + 1] +=
                        0.25 * (D00 * dNy[a] * dNy[b] + D22 * dNx[a] * dNx[b]);
                }
            }
        }
    }
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) k0_out[i * 8 + j] = (float)K[i][j];
}

// Well-conditioned 3D braced space frame generator for arbitrary N in [2, 64].
static uint32_t mvs_frame3d_num_elems(uint32_t N)
{
    if (N <= 2u) return 1u;
    if (N < 8u) return N - 1u;
    uint32_t stories = N / 4u;
    uint32_t rem = N % 4u;
    uint32_t M = (stories - 1u) * 10u + rem * 2u;
    if (M > BM_MECH_FRAME3D_MAX_ELEMS) M = BM_MECH_FRAME3D_MAX_ELEMS;
    return M < 1u ? 1u : M;
}

static void mvs_make_frame3d(uint32_t N, uint32_t M, uint64_t *seed,
                             float *xyz, uint32_t *en, float *ep, uint32_t *bc,
                             float *ld)
{
    if (N >= 8u) {
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t st = i / 4u, c = i % 4u;
            xyz[i * 3u + 0u] = (c & 1u) ? 4.0f : 0.0f;
            xyz[i * 3u + 1u] = (c & 2u) ? 3.5f : 0.0f;
            xyz[i * 3u + 2u] = (float)st * 3.0f;
            uint32_t fix = (i < 4u) ? 1u : 0u;
            for (uint32_t d = 0u; d < 6u; d++) {
                bc[i * 6u + d] = fix;
                ld[i * 6u + d] =
                    fix ? 0.0f : ((mvs_u01(seed) - 0.5f) * (d < 3u ? 20e3f : 4e3f));
            }
        }
        uint32_t e = 0u;
        uint32_t stories = N / 4u;
        const uint32_t edges[4][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}};
        for (uint32_t st = 0u; st + 1u < stories && e < M; st++) {
            uint32_t base = st * 4u, top = (st + 1u) * 4u;
            for (uint32_t c = 0u; c < 4u && e < M; c++) {
                en[e * 2u] = base + c;
                en[e * 2u + 1u] = top + c;
                e++;
            }
            for (uint32_t k = 0u; k < 4u && e < M; k++) {
                en[e * 2u] = top + edges[k][0];
                en[e * 2u + 1u] = top + edges[k][1];
                e++;
            }
            if (e < M) { en[e * 2u] = base + 0u; en[e * 2u + 1u] = top + 1u; e++; }
            if (e < M) { en[e * 2u] = base + 2u; en[e * 2u + 1u] = top + 3u; e++; }
        }
        uint32_t rem = N % 4u;
        uint32_t base_r = (stories - 1u) * 4u;
        uint32_t top_r = stories * 4u;
        for (uint32_t r = 0u; r < rem; r++) {
            if (e < M) { en[e * 2u] = base_r + r; en[e * 2u + 1u] = top_r + r; e++; }
            if (e < M) {
                en[e * 2u] = base_r + ((r + 1u) & 3u);
                en[e * 2u + 1u] = top_r + r;
                e++;
            }
        }
        while (e < M) {
            en[e * 2u] = 0u;
            en[e * 2u + 1u] = 4u + (e % (N - 4u));
            e++;
        }
    } else {
        for (uint32_t i = 0u; i < N; i++) {
            xyz[i * 3u + 0u] = (float)i * 2.0f;
            xyz[i * 3u + 1u] = 0.25f * sinf((float)i);
            xyz[i * 3u + 2u] = 0.15f * (float)(i & 1u);
            uint32_t fix = (i == 0u) ? 1u : 0u;
            for (uint32_t d = 0u; d < 6u; d++) {
                bc[i * 6u + d] = fix;
                ld[i * 6u + d] = fix ? 0.0f : ((mvs_u01(seed) - 0.5f) * 10e3f);
            }
        }
        for (uint32_t e = 0u; e < M; e++) {
            en[e * 2u] = e % (N - 1u);
            en[e * 2u + 1u] = en[e * 2u] + 1u;
        }
    }
    for (uint32_t e = 0u; e < M; e++) {
        float *q = ep + e * 12u;
        float sc = 0.85f + 0.30f * mvs_u01(seed);
        q[0] = 200e9f * sc;
        q[1] = 80e9f * sc;
        q[2] = 0.012f;
        q[3] = 2.0e-4f;
        q[4] = 2.5e-4f;
        q[5] = 3.0e-4f;
        q[6] = 0.8333333f;
        q[7] = 0.8333333f;
        q[8] = 0.12f;
        q[9] = 0.12f;
        q[10] = 0.15f * (mvs_u01(seed) - 0.5f);
        q[11] = 0.10f;
    }
}

// ---------------------------------------------------------------------------
// State Object Holding Inputs, Outputs, Scratch, and MPSGraph Programs
// ---------------------------------------------------------------------------

@interface BmMechVsState : NSObject {
@public
    mvs_case kind;
    bm_gpu_mech *ctx;
    mvs_cand base_cand;

    bm_mech_frame3d_params p_frame;
    bm_mech_plate_params p_plate;
    bm_mech_seismic_params p_seis;
    bm_mech_buckling_params p_buck;
    bm_mech_topopt_params p_top;
    bm_mech_resp_spec_params p_rs;

    // Host buffers for base side (separate copy from ours Metal buffers)
    float *b_in0, *b_in1, *b_in2, *b_in3;
    uint32_t *b_u0, *b_u1;
    float *b_out0, *b_out1, *b_out2, *b_out3;
    float *w0, *w1;
    int *wi0;
    size_t thr_stride_f, thr_stride_i;
    float plate_wint[81], plate_minv[9], top_k0[64];

    // Metal buffers for ours
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3, m_in4;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3;

    // Metal buffers for MPSGraph baselines
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3, mg_in4;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3, mg_a4, mg_a5, mg_a6;
    id<MTLBuffer> mg_out0, mg_out1;
    // Per optimization/exec variant (0=ex1, 1=ex0, 2=l1, 3=l0)
    BmMechMgStep *mg_pre[4];
    BmMechMgStep *mg_s0[4];
    BmMechMgStep *mg_s1[4];
    BmMechMgStep *mg_post[4];
    uint32_t mg_iters;
    int mg_ok[4];
}
@end

@implementation BmMechVsState
- (void)dealloc
{
    if (ctx) bm_gpu_mech_free(ctx);
    free(b_in0); free(b_in1); free(b_in2); free(b_in3);
    free(b_u0); free(b_u1);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3);
    free(w0); free(w1); free(wi0);
}
@end

// ---------------------------------------------------------------------------
// Pillar 1 Apple Baselines: Accelerate $NEWLAPACK sposv_ + 10c GCD & GCD10
// ---------------------------------------------------------------------------

static void base_frame3d_elem_k(const float *xyz, uint32_t n0, uint32_t n1,
                                const float *pr, double Ke[12][12],
                                double R[9], double *L_out)
{
    double E = pr[0], G = pr[1], A = pr[2], Iy = pr[3], Iz = pr[4], J = pr[5];
    double ky = pr[6], kz = pr[7], roll = pr[10];
    double dx = (double)xyz[n1 * 3u] - (double)xyz[n0 * 3u];
    double dy = (double)xyz[n1 * 3u + 1u] - (double)xyz[n0 * 3u + 1u];
    double dz = (double)xyz[n1 * 3u + 2u] - (double)xyz[n0 * 3u + 2u];
    double L = sqrt(dx * dx + dy * dy + dz * dz);
    *L_out = L;
    double ex[3] = {dx / L, dy / L, dz / L};
    double ref[3] = {0.0, 0.0, 1.0};
    if (fabs(ex[2]) >= 0.99) { ref[0] = 0.0; ref[1] = 1.0; ref[2] = 0.0; }
    double ey0[3] = {ref[1] * ex[2] - ref[2] * ex[1],
                     ref[2] * ex[0] - ref[0] * ex[2],
                     ref[0] * ex[1] - ref[1] * ex[0]};
    double eyn = sqrt(ey0[0] * ey0[0] + ey0[1] * ey0[1] + ey0[2] * ey0[2]);
    ey0[0] /= eyn; ey0[1] /= eyn; ey0[2] /= eyn;
    double ez0[3] = {ex[1] * ey0[2] - ex[2] * ey0[1],
                     ex[2] * ey0[0] - ex[0] * ey0[2],
                     ex[0] * ey0[1] - ex[1] * ey0[0]};
    double cr = cos(roll), sr = sin(roll);
    R[0] = ex[0]; R[1] = ex[1]; R[2] = ex[2];
    R[3] = cr * ey0[0] + sr * ez0[0];
    R[4] = cr * ey0[1] + sr * ez0[1];
    R[5] = cr * ey0[2] + sr * ez0[2];
    R[6] = -sr * ey0[0] + cr * ez0[0];
    R[7] = -sr * ey0[1] + cr * ez0[1];
    R[8] = -sr * ey0[2] + cr * ez0[2];

    double phi_y = ky > 0.0 ? (12.0 * E * Iz) / (ky * G * A * L * L) : 0.0;
    double phi_z = kz > 0.0 ? (12.0 * E * Iy) / (kz * G * A * L * L) : 0.0;
    double ka = E * A / L, kt = G * J / L;
    double L2 = L * L, L3 = L2 * L;
    double cz = (E * Iz) / ((1.0 + phi_y) * L3);
    double cy = (E * Iy) / ((1.0 + phi_z) * L3);
    double Kl[12][12];
    memset(Kl, 0, sizeof Kl);
    Kl[0][0] = Kl[6][6] = ka; Kl[0][6] = Kl[6][0] = -ka;
    Kl[3][3] = Kl[9][9] = kt; Kl[3][9] = Kl[9][3] = -kt;
    double b12z = 12.0 * cz, b6z = 6.0 * L * cz;
    double b4z = (4.0 + phi_y) * L2 * cz, b2z = (2.0 - phi_y) * L2 * cz;
    Kl[1][1] = Kl[7][7] = b12z; Kl[1][7] = Kl[7][1] = -b12z;
    Kl[1][5] = Kl[5][1] = Kl[1][11] = Kl[11][1] = b6z;
    Kl[7][5] = Kl[5][7] = Kl[7][11] = Kl[11][7] = -b6z;
    Kl[5][5] = Kl[11][11] = b4z; Kl[5][11] = Kl[11][5] = b2z;
    double b12y = 12.0 * cy, b6y = 6.0 * L * cy;
    double b4y = (4.0 + phi_z) * L2 * cy, b2y = (2.0 - phi_z) * L2 * cy;
    Kl[2][2] = Kl[8][8] = b12y; Kl[2][8] = Kl[8][2] = -b12y;
    Kl[2][4] = Kl[4][2] = Kl[2][10] = Kl[10][2] = -b6y;
    Kl[8][4] = Kl[4][8] = Kl[8][10] = Kl[10][8] = b6y;
    Kl[4][4] = Kl[10][10] = b4y; Kl[4][10] = Kl[10][4] = b2y;

    for (int bi = 0; bi < 4; bi++) {
        for (int bj = 0; bj < 4; bj++) {
            double tmp[3][3] = {{0}};
            for (int r = 0; r < 3; r++)
                for (int k = 0; k < 3; k++)
                    for (int c = 0; c < 3; c++)
                        tmp[r][c] += R[k * 3 + r] * Kl[bi * 3 + k][bj * 3 + c];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    double s = 0.0;
                    for (int k = 0; k < 3; k++) s += tmp[r][k] * R[k * 3 + c];
                    Ke[bi * 3 + r][bj * 3 + c] = s;
                }
        }
    }
}

static void base_frame3d_post(const float *xyz, const uint32_t *en,
                              const float *ep, const uint32_t *bc,
                              const float *ld, const float *disp,
                              float *ef_out, float *es_out, float *rx_out,
                              uint32_t N, uint32_t M)
{
    uint32_t D = 6u * N;
    for (uint32_t i = 0u; i < D; i++) rx_out[i] = 0.0f;
    for (uint32_t e = 0u; e < M; e++) {
        uint32_t n0 = en[e * 2u], n1 = en[e * 2u + 1u];
        const float *pr = ep + e * 12u;
        double Ke[12][12], R[9], L = 0.0;
        base_frame3d_elem_k(xyz, n0, n1, pr, Ke, R, &L);
        double ug[12];
        for (uint32_t k = 0u; k < 6u; k++) {
            ug[k] = disp[n0 * 6u + k];
            ug[6u + k] = disp[n1 * 6u + k];
        }
        double ul[12];
        for (int blk = 0; blk < 4; blk++) {
            for (int r = 0; r < 3; r++) {
                ul[blk * 3 + r] = R[r * 3] * ug[blk * 3] +
                                  R[r * 3 + 1] * ug[blk * 3 + 1] +
                                  R[r * 3 + 2] * ug[blk * 3 + 2];
            }
        }
        double E = pr[0], G = pr[1], A = pr[2], Iy = pr[3], Iz = pr[4], J = pr[5];
        double ky = pr[6], kz = pr[7], cy_f = pr[8], cz_f = pr[9], rt = pr[11];
        double phi_y = ky > 0.0 ? (12.0 * E * Iz) / (ky * G * A * L * L) : 0.0;
        double phi_z = kz > 0.0 ? (12.0 * E * Iy) / (kz * G * A * L * L) : 0.0;
        double ka = E * A / L, kt = G * J / L;
        double L2 = L * L, L3 = L2 * L;
        double cz = (E * Iz) / ((1.0 + phi_y) * L3);
        double cy = (E * Iy) / ((1.0 + phi_z) * L3);
        double fl[12];
        fl[0] = ka * (ul[0] - ul[6]); fl[6] = -fl[0];
        fl[3] = kt * (ul[3] - ul[9]); fl[9] = -fl[3];
        fl[1] = 12.0 * cz * (ul[1] - ul[7]) + 6.0 * L * cz * (ul[5] + ul[11]);
        fl[7] = -fl[1];
        fl[5] = 6.0 * L * cz * (ul[1] - ul[7]) +
                (4.0 + phi_y) * L2 * cz * ul[5] +
                (2.0 - phi_y) * L2 * cz * ul[11];
        fl[11] = 6.0 * L * cz * (ul[1] - ul[7]) +
                 (2.0 - phi_y) * L2 * cz * ul[5] +
                 (4.0 + phi_y) * L2 * cz * ul[11];
        fl[2] = 12.0 * cy * (ul[2] - ul[8]) - 6.0 * L * cy * (ul[4] + ul[10]);
        fl[8] = -fl[2];
        fl[4] = -6.0 * L * cy * (ul[2] - ul[8]) +
                (4.0 + phi_z) * L2 * cy * ul[4] +
                (2.0 - phi_z) * L2 * cy * ul[10];
        fl[10] = -6.0 * L * cy * (ul[2] - ul[8]) +
                 (2.0 - phi_z) * L2 * cy * ul[4] +
                 (4.0 + phi_z) * L2 * cy * ul[10];
        for (int k = 0; k < 12; k++) ef_out[e * 12u + k] = (float)fl[k];
        double sig0 = fabs(fl[0]) / A + fabs(fl[5]) * cy_f / Iz + fabs(fl[4]) * cz_f / Iy;
        double sig1 = fabs(fl[6]) / A + fabs(fl[11]) * cy_f / Iz + fabs(fl[10]) * cz_f / Iy;
        double sig = sig0 > sig1 ? sig0 : sig1;
        double tau = fabs(fl[3]) * rt / J + fabs(fl[1]) / A + fabs(fl[2]) / A;
        es_out[e] = (float)sqrt(sig * sig + 3.0 * tau * tau);

        for (int blk = 0; blk < 4; blk++) {
            uint32_t gbase = (blk < 2 ? n0 : n1) * 6u + (uint32_t)((blk & 1) * 3);
            for (int r = 0; r < 3; r++) {
                double fg = R[r] * fl[blk * 3] + R[3 + r] * fl[blk * 3 + 1] +
                            R[6 + r] * fl[blk * 3 + 2];
                if (bc[gbase + r]) rx_out[gbase + r] += (float)fg;
            }
        }
    }
    for (uint32_t i = 0u; i < D; i++) {
        if (bc[i]) rx_out[i] -= ld[i];
    }
}

static bm_status base_frame3d_run(BmMechVsState *st, int use_lapack)
{
    uint32_t B = st->p_frame.batch, N = st->p_frame.n_nodes,
             M = st->p_frame.n_elems, D = 6u * N;
    int shared_topo = (st->p_frame.flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u;
    const float *xyz_all = st->b_in0;
    const uint32_t *en_all = st->b_u0;
    const float *ep_all = st->b_in1;
    const uint32_t *bc_all = st->b_u1;
    const float *ld_all = st->b_in2;
    float *dp_all = st->b_out0;
    float *ef_all = st->b_out1;
    float *es_all = st->b_out2;
    float *rx_all = st->b_out3;
    float *w0 = st->w0;
    size_t stride = st->thr_stride_f;

    dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / MVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / MVS_PARTS);
        float *K = w0 + tid * stride;
        float *rhs = K + (size_t)D * D;
        float *scale = rhs + D;

        for (uint32_t b = b0; b < b1; b++) {
            const float *xyz = shared_topo ? xyz_all : xyz_all + (size_t)b * N * 3u;
            const uint32_t *en = shared_topo ? en_all : en_all + (size_t)b * M * 2u;
            const uint32_t *bc = shared_topo ? bc_all : bc_all + (size_t)b * D;
            const float *ep = ep_all + (size_t)b * M * 12u;
            const float *ld = ld_all + (size_t)b * D;
            float *dp = dp_all + (size_t)b * D;

            memset(K, 0, (size_t)D * D * sizeof(float));
            uint32_t bw = 5u;
            for (uint32_t e = 0u; e < M; e++) {
                uint32_t n0 = en[e * 2u], n1 = en[e * 2u + 1u];
                uint32_t dnode = n1 > n0 ? (n1 - n0) : (n0 - n1);
                uint32_t ebw = 6u * (dnode + 1u) - 1u;
                if (ebw > bw) bw = ebw;
                double Ke[12][12], R[9], L = 0.0;
                base_frame3d_elem_k(xyz, n0, n1, ep + e * 12u, Ke, R, &L);
                uint32_t gd[12];
                for (uint32_t k = 0u; k < 6u; k++) {
                    gd[k] = n0 * 6u + k;
                    gd[6u + k] = n1 * 6u + k;
                }
                for (int r = 0; r < 12; r++) {
                    for (int c = 0; c < 12; c++) {
                        K[(size_t)gd[r] * D + gd[c]] += (float)Ke[r][c];
                    }
                }
            }
            if (bw >= D) bw = D - 1u;
            for (uint32_t i = 0u; i < D; i++) {
                if (bc[i]) {
                    for (uint32_t j = 0u; j < D; j++) {
                        K[(size_t)i * D + j] = 0.0f;
                        K[(size_t)j * D + i] = 0.0f;
                    }
                    K[(size_t)i * D + i] = 1.0f;
                    rhs[i] = 0.0f;
                } else {
                    rhs[i] = ld[i];
                }
            }
            // Diagonal equilibration for float32 conditioning
            for (uint32_t i = 0u; i < D; i++) {
                float d = K[(size_t)i * D + i];
                scale[i] = d > 0.0f ? (1.0f / sqrtf(d)) : 1.0f;
            }
            for (uint32_t i = 0u; i < D; i++) {
                float si = scale[i];
                rhs[i] *= si;
                for (uint32_t j = 0u; j < D; j++) {
                    K[(size_t)i * D + j] *= si * scale[j];
                }
            }
            if (use_lapack) {
                char uplo = 'L';
                __LAPACK_int n_i = (__LAPACK_int)D, nrhs = 1, info = 0;
                // K is symmetric so row-major == col-major
                sposv_(&uplo, &n_i, &nrhs, K, &n_i, rhs, &n_i, &info);
            } else {
                // Zero-malloc banded Cholesky in-place
                for (uint32_t j = 0u; j < D; j++) {
                    double s = (double)K[(size_t)j * D + j];
                    uint32_t k0 = j > bw ? j - bw : 0u;
                    for (uint32_t k = k0; k < j; k++) {
                        double ljk = (double)K[(size_t)j * D + k];
                        s -= ljk * ljk;
                    }
                    double ljj = sqrt(s > 1e-30 ? s : 1e-30);
                    K[(size_t)j * D + j] = (float)ljj;
                    double inv = 1.0 / ljj;
                    uint32_t i1 = j + bw + 1u < D ? j + bw + 1u : D;
                    for (uint32_t i = j + 1u; i < i1; i++) {
                        double t = (double)K[(size_t)i * D + j];
                        uint32_t ks = i > bw ? i - bw : 0u;
                        for (uint32_t k = ks; k < j; k++) {
                            t -= (double)K[(size_t)i * D + k] *
                                 (double)K[(size_t)j * D + k];
                        }
                        K[(size_t)i * D + j] = (float)(t * inv);
                    }
                }
                for (uint32_t i = 0u; i < D; i++) {
                    double s = (double)rhs[i];
                    uint32_t k0 = i > bw ? i - bw : 0u;
                    for (uint32_t k = k0; k < i; k++)
                        s -= (double)K[(size_t)i * D + k] * (double)rhs[k];
                    rhs[i] = (float)(s / (double)K[(size_t)i * D + i]);
                }
                for (int i = (int)D - 1; i >= 0; i--) {
                    double s = (double)rhs[i];
                    uint32_t k1 = (uint32_t)i + bw + 1u < D ? (uint32_t)i + bw + 1u : D;
                    for (uint32_t k = (uint32_t)i + 1u; k < k1; k++)
                        s -= (double)K[(size_t)k * D + (uint32_t)i] * (double)rhs[k];
                    rhs[i] = (float)(s / (double)K[(size_t)i * D + (uint32_t)i]);
                }
            }
            for (uint32_t i = 0u; i < D; i++) dp[i] = bc[i] ? 0.0f : (rhs[i] * scale[i]);
            base_frame3d_post(xyz, en, ep, bc, ld, dp,
                              ef_all + (size_t)b * M * 12u,
                              es_all + (size_t)b * M,
                              rx_all + (size_t)b * D, N, M);
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Apple Baselines: MPSGraph (conv2d PCG), vDSP + 10c GCD, GCD10
// ---------------------------------------------------------------------------

static void build_plate_mpsgraphs(BmMechVsState *st)
{
    uint32_t nx = st->p_plate.nx, ny = st->p_plate.ny;
    uint32_t nit = st->p_plate.max_iters;
    st->mg_iters = nit;

    // Weight layout for conv2d NCHW -> [O=3, I=3, kH=3, kW=3]
    float *w_oihw = (float *)st->mg_in1.contents;
    for (int dj = 0; dj < 3; dj++) {
        for (int di = 0; di < 3; di++) {
            int slot = dj * 3 + di;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    w_oihw[((r * 3 + c) * 3 + dj) * 3 + di] =
                        st->plate_wint[slot * 9 + r * 3 + c];
                }
            }
        }
    }
    memcpy(st->mg_in2.contents, st->plate_minv, 9u * 4u);
    // Interior mask [1, 1, ny, nx]: 1 on [1..ny-2, 1..nx-2], 0 on clamped edges
    float *msk = (float *)st->mg_in3.contents;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            msk[(size_t)iy * nx + ix] =
                (ix > 0u && ix + 1u < nx && iy > 0u && iy + 1u < ny) ? 1.0f : 0.0f;
        }
    }

    NSArray<NSNumber *> *sh_x = @[@1, @3, @(ny), @(nx)];
    NSArray<NSNumber *> *sh_w = @[@3, @3, @3, @3];
    NSArray<NSNumber *> *sh_m = @[@3, @3, @1, @1];
    NSArray<NSNumber *> *sh_k = @[@1, @1, @(ny), @(nx)];
    NSArray<NSNumber *> *sh_1 = @[@1];

    MPSGraphTensorData *td_rhs = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in0 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in1 shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_minv = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in2 shape:sh_m dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_msk = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in3 shape:sh_k dataType:MPSDataTypeFloat32];

    // Ping-pong state: (u, r, p, rz) <-> (u1, r1, p1, rz1)
    MPSGraphTensorData *td_u0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a0 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a1 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a2 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rz0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a6 shape:sh_1 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *td_u1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a3 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a4 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a5 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rz1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_out1 shape:sh_1 dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0
    };
    const int use_ex[4] = {1, 1, 0, 0};

    MPSGraphConvolution2DOpDescriptor *cd_st =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1
                    dilationRateInX:1 dilationRateInY:1
                             groups:1
                        paddingLeft:1 paddingRight:1
                         paddingTop:1 paddingBottom:1
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphConvolution2DOpDescriptor *cd_1x1 =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1
                    dilationRateInX:1 dilationRateInY:1
                             groups:1
                        paddingLeft:0 paddingRight:0
                         paddingTop:0 paddingBottom:0
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];

    for (int v = 0; v < 4; v++) {
        // Pre-graph: u0 = 0, r0 = rhs, p0 = Minv * rhs * mask, rz0 = dot(r0, p0)
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *t_rhs = [gp placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *t_mi = [gp placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *t_mk = [gp placeholderWithShape:sh_k dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *z0 = [gp constantWithScalar:0.0 shape:sh_x dataType:MPSDataTypeFloat32];
        MPSGraphTensor *p_init = [gp multiplicationWithPrimaryTensor:
            [gp convolution2DWithSourceTensor:t_rhs weightsTensor:t_mi descriptor:cd_1x1 name:nil]
            secondaryTensor:t_mk name:nil];
        MPSGraphTensor *rz_init = [gp reductionSumWithTensor:
            [gp multiplicationWithPrimaryTensor:t_rhs secondaryTensor:p_init name:nil]
            axes:@[@0, @1, @2, @3] name:nil];
        rz_init = [gp reshapeTensor:rz_init withShape:sh_1 name:nil];
        st->mg_pre[v] = mvs_compile_step(
            gp, @{t_rhs: td_rhs, t_mi: td_minv, t_mk: td_msk},
            @{z0: td_u0, t_rhs: td_r0, p_init: td_p0, rz_init: td_rz0},
            opts[v], use_ex[v]);

        // Step-graph: 1 PCG iteration (s0: 0->1, s1: 1->0)
        for (int dir = 0; dir < 2; dir++) {
            MPSGraph *gs = [MPSGraph new];
            MPSGraphTensor *tu = [gs placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tr = [gs placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tp = [gs placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *trz = [gs placeholderWithShape:sh_1 dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tw = [gs placeholderWithShape:sh_w dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tmi = [gs placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tmk = [gs placeholderWithShape:sh_k dataType:MPSDataTypeFloat32 name:nil];

            MPSGraphTensor *ap = [gs multiplicationWithPrimaryTensor:
                [gs convolution2DWithSourceTensor:tp weightsTensor:tw descriptor:cd_st name:nil]
                secondaryTensor:tmk name:nil];
            MPSGraphTensor *pAp = [gs reductionSumWithTensor:
                [gs multiplicationWithPrimaryTensor:tp secondaryTensor:ap name:nil]
                axes:@[@0, @1, @2, @3] name:nil];
            pAp = [gs reshapeTensor:pAp withShape:sh_1 name:nil];
            MPSGraphTensor *eps = [gs constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *alpha = [gs divisionWithPrimaryTensor:trz
                secondaryTensor:[gs maximumWithPrimaryTensor:pAp secondaryTensor:eps name:nil] name:nil];
            MPSGraphTensor *a4 = [gs reshapeTensor:alpha withShape:@[@1, @1, @1, @1] name:nil];
            MPSGraphTensor *un = [gs additionWithPrimaryTensor:tu
                secondaryTensor:[gs multiplicationWithPrimaryTensor:a4 secondaryTensor:tp name:nil] name:nil];
            MPSGraphTensor *rn = [gs subtractionWithPrimaryTensor:tr
                secondaryTensor:[gs multiplicationWithPrimaryTensor:a4 secondaryTensor:ap name:nil] name:nil];
            MPSGraphTensor *zn = [gs multiplicationWithPrimaryTensor:
                [gs convolution2DWithSourceTensor:rn weightsTensor:tmi descriptor:cd_1x1 name:nil]
                secondaryTensor:tmk name:nil];
            MPSGraphTensor *rzn = [gs reductionSumWithTensor:
                [gs multiplicationWithPrimaryTensor:rn secondaryTensor:zn name:nil]
                axes:@[@0, @1, @2, @3] name:nil];
            rzn = [gs reshapeTensor:rzn withShape:sh_1 name:nil];
            MPSGraphTensor *beta = [gs divisionWithPrimaryTensor:rzn
                secondaryTensor:[gs maximumWithPrimaryTensor:trz secondaryTensor:eps name:nil] name:nil];
            MPSGraphTensor *b4 = [gs reshapeTensor:beta withShape:@[@1, @1, @1, @1] name:nil];
            MPSGraphTensor *pn = [gs additionWithPrimaryTensor:zn
                secondaryTensor:[gs multiplicationWithPrimaryTensor:b4 secondaryTensor:tp name:nil] name:nil];

            NSDictionary *fd = dir == 0
                ? @{tu: td_u0, tr: td_r0, tp: td_p0, trz: td_rz0, tw: td_w, tmi: td_minv, tmk: td_msk}
                : @{tu: td_u1, tr: td_r1, tp: td_p1, trz: td_rz1, tw: td_w, tmi: td_minv, tmk: td_msk};
            NSDictionary *rs = dir == 0
                ? @{un: td_u1, rn: td_r1, pn: td_p1, rzn: td_rz1}
                : @{un: td_u0, rn: td_r0, pn: td_p0, rzn: td_rz0};
            BmMechMgStep *step = mvs_compile_step(gs, fd, rs, opts[v], use_ex[v]);
            if (dir == 0) st->mg_s0[v] = step;
            else st->mg_s1[v] = step;
        }
        st->mg_ok[v] = (st->mg_pre[v] != nil && st->mg_s0[v] != nil && st->mg_s1[v] != nil);
    }
}

static bm_status base_plate_mpsg_run(BmMechVsState *st, int v, int use_event)
{
    if (!st->mg_ok[v]) return BM_ERR_METAL;
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    bm_status s = mvs_encode_step(mcb, st->mg_pre[v]);
    if (s != BM_OK) return s;
    for (uint32_t it = 0u; it < st->mg_iters; it++) {
        s = mvs_encode_step(mcb, (it & 1u) == 0u ? st->mg_s0[v] : st->mg_s1[v]);
        if (s != BM_OK) return s;
    }
    return wait_cb_mvs(mcb, use_event);
}

static bm_status base_plate_cpu_run(BmMechVsState *st, int use_vdsp)
{
    uint32_t nx = st->p_plate.nx, ny = st->p_plate.ny;
    uint32_t nit = st->p_plate.max_iters;
    size_t nn = (size_t)nx * ny, nd = 3u * nn;
    const float *q_in = st->b_in0;
    float *u = st->b_out0;
    float *r = st->w0;
    float *z = r + nd;
    float *p = z + nd;
    float *ap = p + nd;
    const float *W = st->plate_wint;
    const float *M = st->plate_minv;
    double hx = (double)st->p_plate.lx / (double)(nx - 1u);
    double hy = (double)st->p_plate.ly / (double)(ny - 1u);
    float area = (float)(hx * hy);

    memset(u, 0, nd * sizeof(float));
    memset(r, 0, nd * sizeof(float));
    memset(z, 0, nd * sizeof(float));
    memset(p, 0, nd * sizeof(float));
    for (uint32_t iy = 1u; iy + 1u < ny; iy++) {
        for (uint32_t ix = 1u; ix + 1u < nx; ix++) {
            size_t idx = (size_t)iy * nx + ix;
            float fv = q_in[idx] * area;
            r[idx] = fv;
            z[idx] = M[0] * fv;
            z[nn + idx] = M[3] * fv;
            z[2u * nn + idx] = M[6] * fv;
        }
    }
    memcpy(p, z, nd * sizeof(float));
    double rz = 0.0;
    if (use_vdsp) {
        float dot_f = 0.0f;
        vDSP_dotpr(r, 1, z, 1, &dot_f, (vDSP_Length)nd);
        rz = (double)dot_f;
    } else {
        for (size_t i = 0u; i < nd; i++) rz += (double)r[i] * (double)z[i];
    }

    double p_dots_buf[MVS_PARTS];
    double *p_dots = p_dots_buf;
    for (uint32_t it = 0u; it < nit; it++) {
        dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
            uint32_t y0 = 1u + (uint32_t)(((uint64_t)(ny - 2u) * tid) / MVS_PARTS);
            uint32_t y1 = 1u + (uint32_t)(((uint64_t)(ny - 2u) * (tid + 1u)) / MVS_PARTS);
            double ld = 0.0;
            const float *pw = p, *ptx = p + nn, *pty = p + 2u * nn;
            float *aw = ap, *atx = ap + nn, *aty = ap + 2u * nn;
            for (uint32_t iy = y0; iy < y1; iy++) {
                size_t rows[3] = {(size_t)(iy - 1u) * nx, (size_t)iy * nx, (size_t)(iy + 1u) * nx};
                for (uint32_t ix = 1u; ix + 1u < nx; ix++) {
                    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
                    for (int dj = 0; dj < 3; dj++) {
                        size_t rb = rows[dj];
                        for (int di = 0; di < 3; di++) {
                            size_t nb = rb + (size_t)(ix + (uint32_t)di - 1u);
                            const float *w = W + ((size_t)(dj * 3 + di)) * 9u;
                            float vw = pw[nb], vtx = ptx[nb], vty = pty[nb];
                            o0 += w[0] * vw + w[1] * vtx + w[2] * vty;
                            o1 += w[3] * vw + w[4] * vtx + w[5] * vty;
                            o2 += w[6] * vw + w[7] * vtx + w[8] * vty;
                        }
                    }
                    size_t cidx = rows[1] + ix;
                    aw[cidx] = o0; atx[cidx] = o1; aty[cidx] = o2;
                    ld += (double)pw[cidx] * (double)o0 +
                          (double)ptx[cidx] * (double)o1 +
                          (double)pty[cidx] * (double)o2;
                }
            }
            p_dots[tid] = ld;
        });
        double pAp = 0.0;
        for (uint32_t t = 0u; t < MVS_PARTS; t++) pAp += p_dots[t];
        if (!(pAp > 0.0)) break;
        float alpha = (float)(rz / pAp);
        float nalpha = -alpha;
        if (use_vdsp) {
            vDSP_vsma(p, 1, &alpha, u, 1, u, 1, (vDSP_Length)nd);
            vDSP_vsma(ap, 1, &nalpha, r, 1, r, 1, (vDSP_Length)nd);
        }
        dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
            uint32_t y0 = 1u + (uint32_t)(((uint64_t)(ny - 2u) * tid) / MVS_PARTS);
            uint32_t y1 = 1u + (uint32_t)(((uint64_t)(ny - 2u) * (tid + 1u)) / MVS_PARTS);
            double ld = 0.0;
            for (uint32_t iy = y0; iy < y1; iy++) {
                for (uint32_t ix = 1u; ix + 1u < nx; ix++) {
                    size_t idx = (size_t)iy * nx + ix;
                    if (!use_vdsp) {
                        u[idx] += alpha * p[idx];
                        u[nn + idx] += alpha * p[nn + idx];
                        u[2u * nn + idx] += alpha * p[2u * nn + idx];
                        r[idx] -= alpha * ap[idx];
                        r[nn + idx] -= alpha * ap[nn + idx];
                        r[2u * nn + idx] -= alpha * ap[2u * nn + idx];
                    }
                    float r0 = r[idx], r1 = r[nn + idx], r2 = r[2u * nn + idx];
                    float z0 = M[0] * r0 + M[1] * r1 + M[2] * r2;
                    float z1 = M[3] * r0 + M[4] * r1 + M[5] * r2;
                    float z2 = M[6] * r0 + M[7] * r1 + M[8] * r2;
                    z[idx] = z0; z[nn + idx] = z1; z[2u * nn + idx] = z2;
                    ld += (double)r0 * (double)z0 + (double)r1 * (double)z1 +
                          (double)r2 * (double)z2;
                }
            }
            p_dots[tid] = ld;
        });
        double rz_new = 0.0;
        for (uint32_t t = 0u; t < MVS_PARTS; t++) rz_new += p_dots[t];
        if (it + 1u == nit || !(rz_new > 0.0)) break;
        float beta = (float)(rz_new / rz);
        rz = rz_new;
        if (use_vdsp) {
            vDSP_vsma(p, 1, &beta, z, 1, p, 1, (vDSP_Length)nd);
        } else {
            dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                size_t i0 = (nd * tid) / MVS_PARTS;
                size_t i1 = (nd * (tid + 1u)) / MVS_PARTS;
                for (size_t i = i0; i < i1; i++) p[i] = z[i] + beta * p[i];
            });
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Apple Baselines: Accelerate vForce + 10c GCD & Zero-Malloc GCD10
// ---------------------------------------------------------------------------

static bm_status base_seismic_run(BmMechVsState *st, int use_vforce)
{
    uint32_t B = st->p_seis.batch, Ns = st->p_seis.n_stories,
             Nt = st->p_seis.n_steps;
    int shared_ag = (st->p_seis.flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) != 0u;
    int fixed_nr = (st->p_seis.flags & BM_MECH_SEISMIC_FLAG_FIXED_NEWTON) != 0u;
    double dt = (double)st->p_seis.dt;
    double aM = (double)st->p_seis.rayleigh_m;
    double aK = (double)st->p_seis.rayleigh_k;
    double ah = (double)st->p_seis.hht_alpha;
    double gamma = 0.5 - ah;
    double beta = 0.25 * (1.0 - ah) * (1.0 - ah);
    double inv_bdt2 = 1.0 / (beta * dt * dt);
    double c_vel = gamma / (beta * dt);
    double one_pa = 1.0 + ah;
    uint32_t max_nr = st->p_seis.max_newton == 0u ? 8u : st->p_seis.max_newton;
    double ntol = st->p_seis.newton_tol == 0.0f ? 1e-6 : (double)st->p_seis.newton_tol;

    const float *pr_all = st->b_in0;
    const float *ag_all = st->b_in1;
    float *sum_all = st->b_out0;
    float *eng_all = st->b_out1;

    dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / MVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / MVS_PARTS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *pr = pr_all + (size_t)b * Ns * 8u;
            const float *ag = shared_ag ? ag_all : ag_all + (size_t)b * Nt;
            double m[32], k0[32], al[32], Aw[32], bt[32], gm[32], nb[32], uy[32];
            double u[32] = {0}, v[32] = {0}, a[32] = {0}, z[32] = {0};
            double f_old[32] = {0}, c_old[32] = {0};
            for (uint32_t i = 0u; i < Ns; i++) {
                const float *q = pr + i * 8u;
                m[i] = q[0]; k0[i] = q[1]; al[i] = q[2]; Aw[i] = q[3];
                bt[i] = q[4]; gm[i] = q[5]; nb[i] = q[6]; uy[i] = q[7];
                a[i] = -(double)ag[0];
            }
            double pk_dr = 0.0, pk_bs = 0.0, pk_du = 0.0;
            double E_in = 0.0, E_d = 0.0, E_h = 0.0;
            double ag_prev = (double)ag[0];

            for (uint32_t step = 0u; step < Nt; step++) {
                double ag_now = (double)ag[step];
                double u_p[32], v_p[32], u_n[32], v_n[32], a_n[32], z_n[32];
                for (uint32_t i = 0u; i < Ns; i++) {
                    u_p[i] = u[i] + dt * v[i] + (0.5 - beta) * dt * dt * a[i];
                    v_p[i] = v[i] + (1.0 - gamma) * dt * a[i];
                    u_n[i] = u[i];
                    z_n[i] = z[i];
                }
                for (uint32_t nr = 0u; nr < max_nr; nr++) {
                    double dr[32], ddr[32], kt_s[32], fs_s[32], c_s[32], r_s[32];
                    float az_f[32], p1_f[32], nb_f[32], nbm1_f[32];
                    for (uint32_t i = 0u; i < Ns; i++) {
                        v_n[i] = v_p[i] + c_vel * (u_n[i] - u_p[i]);
                        a_n[i] = inv_bdt2 * (u_n[i] - u_p[i]);
                        double di_n = u_n[i] - (i > 0u ? u_n[i - 1u] : 0.0);
                        double di_o = u[i] - (i > 0u ? u[i - 1u] : 0.0);
                        dr[i] = di_n;
                        ddr[i] = di_n - di_o;
                        nb_f[i] = (float)nb[i];
                        nbm1_f[i] = (float)(nb[i] - 1.0);
                    }
                    // Solve local Bouc-Wen z_n[i] for each story
                    for (int bw_it = 0; bw_it < 5; bw_it++) {
                        if (use_vforce) {
                            for (uint32_t i = 0u; i < Ns; i++) {
                                az_f[i] = (float)fmax(fabs(z_n[i]), 1e-12);
                            }
                            int cnt = (int)Ns;
                            vvpowf(p1_f, nbm1_f, az_f, &cnt);
                            for (uint32_t i = 0u; i < Ns; i++) {
                                double sgn = (ddr[i] * z_n[i] >= 0.0) ? 1.0 : -1.0;
                                double zn_m1 = (double)p1_f[i];
                                double zn_n = zn_m1 * (double)az_f[i];
                                double phi = Aw[i] - (bt[i] * sgn + gm[i]) * zn_n;
                                double G = z_n[i] - z[i] - ddr[i] * phi;
                                double sz = z_n[i] >= 0.0 ? 1.0 : -1.0;
                                double dG = 1.0 + ddr[i] * (bt[i] * sgn + gm[i]) * nb[i] * zn_m1 * sz;
                                if (fabs(dG) > 1e-12) z_n[i] -= G / dG;
                            }
                        } else {
                            for (uint32_t i = 0u; i < Ns; i++) {
                                double az = fabs(z_n[i]);
                                double sgn = (ddr[i] * z_n[i] >= 0.0) ? 1.0 : -1.0;
                                double zn_m1 = nb[i] == 2.0 ? az : pow(fmax(az, 1e-12), nb[i] - 1.0);
                                double zn_n = zn_m1 * az;
                                double phi = Aw[i] - (bt[i] * sgn + gm[i]) * zn_n;
                                double G = z_n[i] - z[i] - ddr[i] * phi;
                                double sz = z_n[i] >= 0.0 ? 1.0 : -1.0;
                                double dG = 1.0 + ddr[i] * (bt[i] * sgn + gm[i]) * nb[i] * zn_m1 * sz;
                                if (fabs(dG) > 1e-12) z_n[i] -= G / dG;
                            }
                        }
                    }
                    for (uint32_t i = 0u; i < Ns; i++) {
                        double az = fabs(z_n[i]);
                        double sgn = (ddr[i] * z_n[i] >= 0.0) ? 1.0 : -1.0;
                        double zn_m1 = nb[i] == 2.0 ? az : pow(fmax(az, 1e-12), nb[i] - 1.0);
                        double phi = Aw[i] - (bt[i] * sgn + gm[i]) * zn_m1 * az;
                        double sz = z_n[i] >= 0.0 ? 1.0 : -1.0;
                        double dG = 1.0 + ddr[i] * (bt[i] * sgn + gm[i]) * nb[i] * zn_m1 * sz;
                        double dz_dd = fabs(dG) > 1e-12 ? (phi / dG) : 0.0;
                        fs_s[i] = al[i] * k0[i] * dr[i] + (1.0 - al[i]) * k0[i] * z_n[i];
                        kt_s[i] = al[i] * k0[i] + (1.0 - al[i]) * k0[i] * dz_dd;
                        double dvi = v_n[i] - (i > 0u ? v_n[i - 1u] : 0.0);
                        c_s[i] = aK * k0[i] * dvi;
                    }
                    double max_r = 0.0, scale_r = 0.0;
                    double d_tri[32], sub_tri[32], sup_tri[32];
                    for (uint32_t i = 0u; i < Ns; i++) {
                        double fi_n = fs_s[i] - (i + 1u < Ns ? fs_s[i + 1u] : 0.0);
                        double ci_n = aM * m[i] * v_n[i] + c_s[i] - (i + 1u < Ns ? c_s[i + 1u] : 0.0);
                        double ag_eff = one_pa * ag_now - ah * ag_prev;
                        double res = m[i] * a_n[i] + one_pa * (fi_n + ci_n) - ah * (f_old[i] + c_old[i]) + m[i] * ag_eff;
                        r_s[i] = -res;
                        if (fabs(res) > max_r) max_r = fabs(res);
                        double ref = fabs(m[i] * ag_eff) + fabs(fi_n) + 1.0;
                        if (ref > scale_r) scale_r = ref;

                        double kt_up = (i + 1u < Ns) ? kt_s[i + 1u] : 0.0;
                        double c_up = (i + 1u < Ns) ? (aK * k0[i + 1u]) : 0.0;
                        d_tri[i] = m[i] * inv_bdt2 + one_pa * (c_vel * (aM * m[i] + aK * k0[i] + c_up) + kt_s[i] + kt_up);
                        sub_tri[i] = i > 0u ? -one_pa * (c_vel * aK * k0[i] + kt_s[i]) : 0.0;
                        sup_tri[i] = i + 1u < Ns ? -one_pa * (c_vel * c_up + kt_up) : 0.0;
                    }
                    if (!fixed_nr && max_r <= ntol * scale_r) break;
                    // Thomas tridiagonal solve
                    for (uint32_t i = 1u; i < Ns; i++) {
                        double w = sub_tri[i] / d_tri[i - 1u];
                        d_tri[i] -= w * sup_tri[i - 1u];
                        r_s[i] -= w * r_s[i - 1u];
                    }
                    double du[32];
                    du[Ns - 1u] = r_s[Ns - 1u] / d_tri[Ns - 1u];
                    for (int i = (int)Ns - 2; i >= 0; i--) {
                        du[i] = (r_s[i] - sup_tri[i] * du[i + 1]) / d_tri[i];
                    }
                    for (uint32_t i = 0u; i < Ns; i++) u_n[i] += du[i];
                }
                // Recompute final z_n after Newton update and update energy/peaks
                double fn_s[32], cn_s[32];
                for (uint32_t i = 0u; i < Ns; i++) {
                    v_n[i] = v_p[i] + c_vel * (u_n[i] - u_p[i]);
                    a_n[i] = inv_bdt2 * (u_n[i] - u_p[i]);
                    double di_n = u_n[i] - (i > 0u ? u_n[i - 1u] : 0.0);
                    double di_o = u[i] - (i > 0u ? u[i - 1u] : 0.0);
                    double ddi = di_n - di_o;
                    double zm = pow(Aw[i] / (bt[i] + gm[i]), 1.0 / nb[i]);
                    double zc = z[i];
                    for (int bw_it = 0; bw_it < 6; bw_it++) {
                        double az = fabs(zc);
                        double sgn = (ddi * zc >= 0.0) ? 1.0 : -1.0;
                        double znm1 = nb[i] == 2.0 ? az : pow(fmax(az, 1e-12), nb[i] - 1.0);
                        double phi = Aw[i] - (bt[i] * sgn + gm[i]) * znm1 * az;
                        double G = zc - z[i] - ddi * phi;
                        double sz = zc >= 0.0 ? 1.0 : -1.0;
                        double dG = 1.0 + ddi * (bt[i] * sgn + gm[i]) * nb[i] * znm1 * sz;
                        if (fabs(dG) > 1e-12) zc -= G / dG;
                        if (zc > zm) zc = zm;
                        if (zc < -zm) zc = -zm;
                    }
                    z_n[i] = zc;
                    fn_s[i] = al[i] * k0[i] * di_n + (1.0 - al[i]) * k0[i] * z_n[i];
                    double dvi = v_n[i] - (i > 0u ? v_n[i - 1u] : 0.0);
                    cn_s[i] = aK * k0[i] * dvi;
                    if (fabs(di_n) > pk_dr) pk_dr = fabs(di_n);
                    double duc = fabs(di_n) / uy[i];
                    if (duc > pk_du) pk_du = duc;
                    E_h += (1.0 - al[i]) * k0[i] * 0.5 * (z[i] + z_n[i]) *
                           (ddi - (z_n[i] - z[i]));
                }
                if (fabs(fn_s[0]) > pk_bs) pk_bs = fabs(fn_s[0]);
                for (uint32_t i = 0u; i < Ns; i++) {
                    double fi_n = fn_s[i] - (i + 1u < Ns ? fn_s[i + 1u] : 0.0);
                    double ci_n = aM * m[i] * v_n[i] + cn_s[i] - (i + 1u < Ns ? cn_s[i + 1u] : 0.0);
                    double dui = u_n[i] - u[i];
                    E_d += 0.5 * (c_old[i] + ci_n) * dui;
                    E_in += -0.5 * m[i] * (ag_prev + ag_now) * dui;
                    f_old[i] = fi_n;
                    c_old[i] = ci_n;
                    u[i] = u_n[i]; v[i] = v_n[i]; a[i] = a_n[i]; z[i] = z_n[i];
                }
                ag_prev = ag_now;
            }
            double E_k = 0.0, E_e = 0.0;
            for (uint32_t i = 0u; i < Ns; i++) {
                double di = u[i] - (i > 0u ? u[i - 1u] : 0.0);
                E_k += 0.5 * m[i] * v[i] * v[i];
                E_e += 0.5 * al[i] * k0[i] * di * di +
                       0.5 * (1.0 - al[i]) * k0[i] * z[i] * z[i];
            }
            sum_all[b * 4u + 0u] = (float)pk_dr;
            sum_all[b * 4u + 1u] = (float)pk_bs;
            sum_all[b * 4u + 2u] = (float)pk_du;
            sum_all[b * 4u + 3u] = (float)E_h;
            eng_all[b * 5u + 0u] = (float)E_in;
            eng_all[b * 5u + 1u] = (float)E_k;
            eng_all[b * 5u + 2u] = (float)E_e;
            eng_all[b * 5u + 3u] = (float)E_d;
            eng_all[b * 5u + 4u] = (float)E_h;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Apple Baselines: Accelerate $NEWLAPACK ssygv_ + 10c GCD & GCD10
// ---------------------------------------------------------------------------

static bm_status base_buckling_run(BmMechVsState *st, int use_lapack)
{
    uint32_t B = st->p_buck.batch, N = st->p_buck.n_dofs, Nm = st->p_buck.n_modes;
    const float *ke_all = st->b_in0;
    const float *kg_all = st->b_in1;
    float *la_all = st->b_out0;
    float *mo_all = st->b_out1;
    float *w0 = st->w0;
    size_t stride = st->thr_stride_f;

    dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / MVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / MVS_PARTS);
        float *A = w0 + tid * stride;
        float *Bm = A + (size_t)N * N;
        float *W = Bm + (size_t)N * N;
        float *work = W + N;
        __LAPACK_int lwork = (__LAPACK_int)(4u * N + 64u);

        for (uint32_t b = b0; b < b1; b++) {
            const float *Ke = ke_all + (size_t)b * N * N;
            const float *Kg = kg_all + (size_t)b * N * N;
            float *la = la_all + (size_t)b * Nm;
            float *mo = mo_all + (size_t)b * Nm * N;

            if (use_lapack) {
                // Solve Kg phi = mu Ke phi (Ke SPD) via Accelerate $NEWLAPACK ssygv_
                memcpy(A, Kg, (size_t)N * N * sizeof(float));
                memcpy(Bm, Ke, (size_t)N * N * sizeof(float));
                __LAPACK_int itype = 1, n_i = (__LAPACK_int)N, info = 0;
                char jobz = 'V', uplo = 'L';
                ssygv_(&itype, &jobz, &uplo, &n_i, A, &n_i, Bm, &n_i, W, work,
                       &lwork, &info);
                // Sort modes: largest positive mu (= smallest positive lambda = 1/mu) first
                uint32_t idx[64];
                double lam_v[64];
                for (uint32_t i = 0u; i < N; i++) {
                    idx[i] = i;
                    lam_v[i] = fabs((double)W[i]) > 1e-18 ? (1.0 / (double)W[i]) : 1e30;
                }
                for (uint32_t i = 0u; i < N; i++) {
                    uint32_t best = i;
                    for (uint32_t j = i + 1u; j < N; j++) {
                        double a = lam_v[idx[j]], c = lam_v[idx[best]];
                        int a_pos = a > 0.0, c_pos = c > 0.0;
                        if ((a_pos && !c_pos) || (a_pos == c_pos && fabs(a) < fabs(c))) {
                            best = j;
                        }
                    }
                    uint32_t tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
                }
                for (uint32_t m = 0u; m < Nm; m++) {
                    uint32_t k = idx[m];
                    la[m] = (float)lam_v[k];
                    // Column k of A is eigenvector (col-major from LAPACK)
                    double q_kg = 0.0;
                    const float *vk = A + (size_t)k * N;
                    for (uint32_t r = 0u; r < N; r++) {
                        double s = 0.0;
                        for (uint32_t c = 0u; c < N; c++) s += (double)Kg[r * N + c] * (double)vk[c];
                        q_kg += (double)vk[r] * s;
                    }
                    double sc = fabs(q_kg) > 1e-30 ? (1.0 / sqrt(fabs(q_kg))) : 1.0;
                    double mx = 0.0;
                    uint32_t mi = 0u;
                    for (uint32_t r = 0u; r < N; r++) {
                        if (fabs((double)vk[r]) > mx) { mx = fabs((double)vk[r]); mi = r; }
                    }
                    if (vk[mi] < 0.0f) sc = -sc;
                    for (uint32_t r = 0u; r < N; r++) mo[(size_t)m * N + r] = (float)((double)vk[r] * sc);
                }
            } else {
                // Zero-malloc 10-core GCD Cholesky + Householder tred2 + tql2
                double L[64 * 64], C[64 * 64], Q[64 * 64], d[64], e[64];
                for (uint32_t i = 0u; i < N * N; i++) L[i] = (double)Ke[i];
                for (uint32_t j = 0u; j < N; j++) {
                    double s = L[j * N + j];
                    for (uint32_t k = 0u; k < j; k++) s -= L[j * N + k] * L[j * N + k];
                    double ljj = sqrt(s > 1e-30 ? s : 1e-30);
                    L[j * N + j] = ljj;
                    for (uint32_t i = j + 1u; i < N; i++) {
                        double t = L[i * N + j];
                        for (uint32_t k = 0u; k < j; k++) t -= L[i * N + k] * L[j * N + k];
                        L[i * N + j] = t / ljj;
                    }
                }
                // C = L^{-1} Kg L^{-T}
                for (uint32_t j = 0u; j < N; j++) {
                    for (uint32_t i = 0u; i < N; i++) {
                        double s = (double)Kg[i * N + j];
                        for (uint32_t k = 0u; k < i; k++) s -= L[i * N + k] * Q[k * N + j];
                        Q[i * N + j] = s / L[i * N + i];
                    }
                }
                for (uint32_t i = 0u; i < N; i++) {
                    for (uint32_t j = 0u; j < N; j++) {
                        double s = Q[i * N + j];
                        for (uint32_t k = 0u; k < j; k++) s -= L[j * N + k] * C[i * N + k];
                        C[i * N + j] = s / L[j * N + j];
                    }
                }
                for (uint32_t i = 0u; i < N; i++)
                    for (uint32_t j = i + 1u; j < N; j++) {
                        double av = 0.5 * (C[i * N + j] + C[j * N + i]);
                        C[i * N + j] = C[j * N + i] = av;
                    }
                // Householder tridiagonalization
                for (uint32_t i = 0u; i < N * N; i++) Q[i] = C[i];
                for (int i = (int)N - 1; i > 0; i--) {
                    double h = 0.0, sc = 0.0;
                    for (int k = 0; k < i; k++) sc += fabs(Q[i * N + k]);
                    if (sc == 0.0) { e[i] = Q[i * N + i - 1]; continue; }
                    for (int k = 0; k < i; k++) { Q[i * N + k] /= sc; h += Q[i * N + k] * Q[i * N + k]; }
                    double f = Q[i * N + i - 1];
                    double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                    e[i] = sc * g;
                    h -= f * g;
                    Q[i * N + i - 1] = f - g;
                    double f_acc = 0.0;
                    for (int j = 0; j < i; j++) {
                        Q[j * N + i] = Q[i * N + j] / h;
                        double gv = 0.0;
                        for (int k = 0; k <= j; k++) gv += Q[j * N + k] * Q[i * N + k];
                        for (int k = j + 1; k < i; k++) gv += Q[k * N + j] * Q[i * N + k];
                        e[j] = gv / h;
                        f_acc += e[j] * Q[i * N + j];
                    }
                    double hh = f_acc / (h + h);
                    for (int j = 0; j < i; j++) {
                        double fj = Q[i * N + j], gj = e[j] - hh * fj;
                        e[j] = gj;
                        for (int k = 0; k <= j; k++) Q[j * N + k] -= (fj * e[k] + gj * Q[i * N + k]);
                    }
                }
                e[0] = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    d[i] = Q[i * N + i];
                    if (i > 0u) {
                        for (uint32_t j = 0u; j < i; j++) {
                            double g = 0.0;
                            for (uint32_t k = 0u; k < i; k++) g += Q[i * N + k] * Q[k * N + j];
                            for (uint32_t k = 0u; k < i; k++) Q[k * N + j] -= g * Q[k * N + i];
                        }
                    }
                    Q[i * N + i] = 1.0;
                    for (uint32_t j = 0u; j < i; j++) Q[j * N + i] = Q[i * N + j] = 0.0;
                }
                // Implicit QL (tql2)
                for (uint32_t i = 1u; i < N; i++) e[i - 1u] = e[i];
                e[N - 1u] = 0.0;
                for (uint32_t l = 0u; l < N; l++) {
                    int iter = 0;
                    uint32_t m_idx;
                    do {
                        for (m_idx = l; m_idx + 1u < N; m_idx++) {
                            double dd = fabs(d[m_idx]) + fabs(d[m_idx + 1u]);
                            if (fabs(e[m_idx]) <= 1e-13 * dd) break;
                        }
                        if (m_idx != l) {
                            if (++iter > 60) break;
                            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
                            double r = hypot(g, 1.0);
                            g = d[m_idx] - d[l] + e[l] / (g + (g >= 0.0 ? fabs(r) : -fabs(r)));
                            double s = 1.0, c = 1.0, p = 0.0;
                            for (int i = (int)m_idx - 1; i >= (int)l; i--) {
                                double f = s * e[i], bb = c * e[i];
                                r = hypot(f, g);
                                e[i + 1] = r;
                                if (r == 0.0) { d[i + 1] -= p; e[m_idx] = 0.0; break; }
                                s = f / r; c = g / r;
                                g = d[i + 1] - p;
                                r = (d[i] - g) * s + 2.0 * c * bb;
                                p = s * r;
                                d[i + 1] = g + p;
                                g = c * r - bb;
                                for (uint32_t k = 0u; k < N; k++) {
                                    double tk = Q[k * N + i + 1];
                                    Q[k * N + i + 1] = s * Q[k * N + i] + c * tk;
                                    Q[k * N + i] = c * Q[k * N + i] - s * tk;
                                }
                            }
                            d[l] -= p; e[l] = g; e[m_idx] = 0.0;
                        }
                    } while (m_idx != l);
                }
                uint32_t idx[64];
                double lam_v[64];
                for (uint32_t i = 0u; i < N; i++) {
                    idx[i] = i;
                    lam_v[i] = fabs(d[i]) > 1e-18 ? (1.0 / d[i]) : 1e30;
                }
                for (uint32_t i = 0u; i < N; i++) {
                    uint32_t best = i;
                    for (uint32_t j = i + 1u; j < N; j++) {
                        double a = lam_v[idx[j]], c = lam_v[idx[best]];
                        int a_pos = a > 0.0, c_pos = c > 0.0;
                        if ((a_pos && !c_pos) || (a_pos == c_pos && fabs(a) < fabs(c))) best = j;
                    }
                    uint32_t tmp = idx[i]; idx[i] = idx[best]; idx[best] = tmp;
                }
                for (uint32_t m = 0u; m < Nm; m++) {
                    uint32_t k = idx[m];
                    la[m] = (float)lam_v[k];
                    double phi[64];
                    for (int i = (int)N - 1; i >= 0; i--) {
                        double s = Q[(uint32_t)i * N + k];
                        for (uint32_t j = (uint32_t)i + 1u; j < N; j++) s -= L[j * N + (uint32_t)i] * phi[j];
                        phi[i] = s / L[(uint32_t)i * N + (uint32_t)i];
                    }
                    double q_kg = 0.0;
                    for (uint32_t r = 0u; r < N; r++) {
                        double s = 0.0;
                        for (uint32_t c = 0u; c < N; c++) s += (double)Kg[r * N + c] * phi[c];
                        q_kg += phi[r] * s;
                    }
                    double sc = fabs(q_kg) > 1e-30 ? (1.0 / sqrt(fabs(q_kg))) : 1.0;
                    double mx = 0.0; uint32_t mi = 0u;
                    for (uint32_t r = 0u; r < N; r++) if (fabs(phi[r]) > mx) { mx = fabs(phi[r]); mi = r; }
                    if (phi[mi] < 0.0) sc = -sc;
                    for (uint32_t r = 0u; r < N; r++) mo[(size_t)m * N + r] = (float)(phi[r] * sc);
                }
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Apple Baselines: MPSGraph, Accelerate vDSP + 10c GCD, GCD10
// ---------------------------------------------------------------------------

static void build_topopt_mpsgraphs(BmMechVsState *st)
{
    // Exact 2D Q4 SIMP in MPSGraph: each SIMP iteration is 1 compiled graph
    // containing: E(rho), Jacobi diagonal, fixed-iter CG loop (forLoop),
    // element strain energy ce = u_e^T k0 u_e, 3x3 cone sensitivity filter
    // conv2d, and 32-step OC bisection (forLoop).
    uint32_t nx = st->p_top.nx, ny = st->p_top.ny;
    uint32_t nnx = nx + 1u, nny = ny + 1u;
    uint32_t nit = st->p_top.n_iters;
    uint32_t cg_it = st->p_top.cg_iters;
    st->mg_iters = nit;

    // Upload float free-mask [1, 2, nny, nnx] and loads [1, 2, nny, nnx]
    float *fmask = (float *)st->mg_in0.contents;
    size_t nn = (size_t)nnx * nny;
    for (size_t i = 0u; i < 2u * nn; i++) fmask[i] = st->b_u0[i] == 0u ? 1.0f : 0.0f;
    memcpy(st->mg_in1.contents, st->b_in0, 2u * nn * sizeof(float));

    // Cone filter 3x3 kernel [1, 1, 3, 3] for r_min = 1.5
    float *fk = (float *)st->mg_in2.contents;
    float rm = st->p_top.r_min;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            float w = rm - sqrtf((float)(dx * dx + dy * dy));
            fk[(dy + 1) * 3 + (dx + 1)] = w > 0.0f ? w : 0.0f;
        }
    }
    // 8x8 Q4 k0 matrix [8, 8]
    memcpy(st->mg_in3.contents, st->top_k0, 64u * sizeof(float));

    NSArray<NSNumber *> *sh_e = @[@1, @1, @(ny), @(nx)];
    NSArray<NSNumber *> *sh_u = @[@1, @2, @(nny), @(nnx)];
    NSArray<NSNumber *> *sh_fk = @[@1, @1, @3, @3];
    NSArray<NSNumber *> *sh_k0 = @[@8, @8];

    MPSGraphTensorData *td_fm = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in0 shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ld = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in1 shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fk = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in2 shape:sh_fk dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_k0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in3 shape:sh_k0 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *td_rho0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a0 shape:sh_e dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a1 shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rho1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a2 shape:sh_e dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_a3 shape:sh_u dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0
    };
    const int use_ex[4] = {1, 1, 0, 0};

    MPSGraphConvolution2DOpDescriptor *cd_flt =
        [MPSGraphConvolution2DOpDescriptor
            descriptorWithStrideInX:1 strideInY:1
                    dilationRateInX:1 dilationRateInY:1
                             groups:1
                        paddingLeft:1 paddingRight:1
                         paddingTop:1 paddingBottom:1
                       paddingStyle:MPSGraphPaddingStyleExplicit
                         dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                      weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];

    // Helper block to assemble K(E) * x on [1, 2, nny, nnx] cleanly via 4 corner slices!
    MPSGraphTensor *(^apply_q4_K)(MPSGraph *, MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *, MPSGraphTensor *) =
        ^MPSGraphTensor *(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *E,
                          MPSGraphTensor *k0t, MPSGraphTensor *fm) {
            // Gather 4 corners of each element: [1, 2, ny, nx] each -> concat to [8, ny*nx]
            MPSGraphTensor *c0 = [g sliceTensor:x dimension:2 start:0 length:ny name:nil];
            c0 = [g sliceTensor:c0 dimension:3 start:0 length:nx name:nil];
            MPSGraphTensor *c1 = [g sliceTensor:x dimension:2 start:0 length:ny name:nil];
            c1 = [g sliceTensor:c1 dimension:3 start:1 length:nx name:nil];
            MPSGraphTensor *c2 = [g sliceTensor:x dimension:2 start:1 length:ny name:nil];
            c2 = [g sliceTensor:c2 dimension:3 start:1 length:nx name:nil];
            MPSGraphTensor *c3 = [g sliceTensor:x dimension:2 start:1 length:ny name:nil];
            c3 = [g sliceTensor:c3 dimension:3 start:0 length:nx name:nil];
            MPSGraphTensor *ue = [g concatTensors:@[c0, c1, c2, c3] dimension:1 name:nil]; // [1,8,ny,nx]
            MPSGraphTensor *ue2 = [g reshapeTensor:ue withShape:@[@8, @((NSInteger)nx * ny)] name:nil];
            MPSGraphTensor *fe2 = [g matrixMultiplicationWithPrimaryTensor:k0t secondaryTensor:ue2 name:nil];
            MPSGraphTensor *Ef = [g reshapeTensor:E withShape:@[@1, @((NSInteger)nx * ny)] name:nil];
            fe2 = [g multiplicationWithPrimaryTensor:fe2 secondaryTensor:Ef name:nil];
            MPSGraphTensor *fe = [g reshapeTensor:fe2 withShape:@[@1, @8, @(ny), @(nx)] name:nil];
            // Scatter-add the 4 corners back to [1, 2, nny, nnx] via padWithTensor!
            MPSGraphTensor *f0 = [g sliceTensor:fe dimension:1 start:0 length:2 name:nil];
            MPSGraphTensor *f1 = [g sliceTensor:fe dimension:1 start:2 length:2 name:nil];
            MPSGraphTensor *f2 = [g sliceTensor:fe dimension:1 start:4 length:2 name:nil];
            MPSGraphTensor *f3 = [g sliceTensor:fe dimension:1 start:6 length:2 name:nil];
            MPSGraphTensor *p0 = [g padTensor:f0 withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @0, @0] rightPadding:@[@0, @0, @1, @1]
                                constantValue:0.0 name:nil];
            MPSGraphTensor *p1 = [g padTensor:f1 withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @0, @1] rightPadding:@[@0, @0, @1, @0]
                                constantValue:0.0 name:nil];
            MPSGraphTensor *p2 = [g padTensor:f2 withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @1, @1] rightPadding:@[@0, @0, @0, @0]
                                constantValue:0.0 name:nil];
            MPSGraphTensor *p3 = [g padTensor:f3 withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @1, @0] rightPadding:@[@0, @0, @0, @1]
                                constantValue:0.0 name:nil];
            MPSGraphTensor *y = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:p0 secondaryTensor:p1 name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:p2 secondaryTensor:p3 name:nil] name:nil];
            return [g multiplicationWithPrimaryTensor:y secondaryTensor:fm name:nil];
        };

    double e0 = st->p_top.young_e0, emin = st->p_top.young_emin, de = e0 - emin;
    double pen = st->p_top.penal, rmin = st->p_top.rho_min;
    double move = st->p_top.move_limit, vf = st->p_top.volfrac;
    double target = vf * (double)nx * (double)ny;
    float kd0 = st->top_k0[0]; // Q4 diagonal stiffness is identical for u,v at all 4 nodes

    for (int v = 0; v < 4; v++) {
        // Pre-graph: rho0 = volfrac, u0 = 0
        MPSGraph *gp = [MPSGraph new];
        MPSGraphTensor *tr = [gp constantWithScalar:vf shape:sh_e dataType:MPSDataTypeFloat32];
        MPSGraphTensor *tu = [gp constantWithScalar:0.0 shape:sh_u dataType:MPSDataTypeFloat32];
        st->mg_pre[v] = mvs_compile_step(gp, @{}, @{tr: td_rho0, tu: td_u0}, opts[v], use_ex[v]);

        for (int dir = 0; dir < 2; dir++) {
            MPSGraph *g = [MPSGraph new];
            MPSGraphTensor *t_rho = [g placeholderWithShape:sh_e dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *t_u = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *t_fm = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *t_ld = [g placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *t_fk = [g placeholderWithShape:sh_fk dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *t_k0 = [g placeholderWithShape:sh_k0 dataType:MPSDataTypeFloat32 name:nil];

            MPSGraphTensor *c_emin = [g constantWithScalar:emin dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_de = [g constantWithScalar:de dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_pen = [g constantWithScalar:pen dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];

            // E = emin + rho^p * de
            MPSGraphTensor *rho_p = [g powerWithPrimaryTensor:t_rho secondaryTensor:c_pen name:nil];
            MPSGraphTensor *E = [g additionWithPrimaryTensor:c_emin
                secondaryTensor:[g multiplicationWithPrimaryTensor:rho_p secondaryTensor:c_de name:nil] name:nil];

            // Jacobi diag: sum of incident element E * kd0
            MPSGraphTensor *e_kd = [g multiplicationWithPrimaryTensor:E
                secondaryTensor:[g constantWithScalar:kd0 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *d0 = [g padTensor:e_kd withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @0, @0] rightPadding:@[@0, @0, @1, @1] constantValue:0.0 name:nil];
            MPSGraphTensor *d1 = [g padTensor:e_kd withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @0, @1] rightPadding:@[@0, @0, @1, @0] constantValue:0.0 name:nil];
            MPSGraphTensor *d2 = [g padTensor:e_kd withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @1, @1] rightPadding:@[@0, @0, @0, @0] constantValue:0.0 name:nil];
            MPSGraphTensor *d3 = [g padTensor:e_kd withPaddingMode:MPSGraphPaddingModeZero
                                  leftPadding:@[@0, @0, @1, @0] rightPadding:@[@0, @0, @0, @1] constantValue:0.0 name:nil];
            MPSGraphTensor *dsum = [g additionWithPrimaryTensor:
                [g additionWithPrimaryTensor:d0 secondaryTensor:d1 name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:d2 secondaryTensor:d3 name:nil] name:nil];
            MPSGraphTensor *dinv = [g multiplicationWithPrimaryTensor:t_fm
                secondaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g maximumWithPrimaryTensor:dsum secondaryTensor:c_eps name:nil] name:nil] name:nil];

            // r = fm * (ld - K * u)
            MPSGraphTensor *ku = apply_q4_K(g, t_u, E, t_k0, t_fm);
            MPSGraphTensor *r0 = [g multiplicationWithPrimaryTensor:t_fm
                secondaryTensor:[g subtractionWithPrimaryTensor:t_ld secondaryTensor:ku name:nil] name:nil];
            MPSGraphTensor *p0 = [g multiplicationWithPrimaryTensor:dinv secondaryTensor:r0 name:nil];
            MPSGraphTensor *rz0 = [g reductionSumWithTensor:
                [g multiplicationWithPrimaryTensor:r0 secondaryTensor:p0 name:nil]
                axes:@[@0, @1, @2, @3] name:nil];
            rz0 = [g reshapeTensor:rz0 withShape:@[@1] name:nil];

            // Fixed-iteration PCG via MPSGraph forLoopWithNumberOfIterations
            NSArray<MPSGraphTensor *> *cg_out = [g forLoopWithNumberOfIterations:
                [g constantWithScalar:(double)cg_it dataType:MPSDataTypeInt32]
                initialBodyArguments:@[t_u, r0, p0, rz0]
                body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *index, NSArray<MPSGraphTensor *> *args) {
                    (void)index;
                    MPSGraphTensor *cu = args[0], *cr = args[1], *cp = args[2], *crz = args[3];
                    MPSGraphTensor *ap = apply_q4_K(g, cp, E, t_k0, t_fm);
                    MPSGraphTensor *pAp = [g reshapeTensor:
                        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:cp secondaryTensor:ap name:nil]
                                             axes:@[@0, @1, @2, @3] name:nil]
                        withShape:@[@1] name:nil];
                    MPSGraphTensor *al = [g divisionWithPrimaryTensor:crz
                        secondaryTensor:[g maximumWithPrimaryTensor:pAp secondaryTensor:c_eps name:nil] name:nil];
                    MPSGraphTensor *al4 = [g reshapeTensor:al withShape:@[@1, @1, @1, @1] name:nil];
                    MPSGraphTensor *un = [g additionWithPrimaryTensor:cu
                        secondaryTensor:[g multiplicationWithPrimaryTensor:al4 secondaryTensor:cp name:nil] name:nil];
                    MPSGraphTensor *rn = [g subtractionWithPrimaryTensor:cr
                        secondaryTensor:[g multiplicationWithPrimaryTensor:al4 secondaryTensor:ap name:nil] name:nil];
                    MPSGraphTensor *zn = [g multiplicationWithPrimaryTensor:dinv secondaryTensor:rn name:nil];
                    MPSGraphTensor *rzn = [g reshapeTensor:
                        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:rn secondaryTensor:zn name:nil]
                                             axes:@[@0, @1, @2, @3] name:nil]
                        withShape:@[@1] name:nil];
                    MPSGraphTensor *bt = [g divisionWithPrimaryTensor:rzn
                        secondaryTensor:[g maximumWithPrimaryTensor:crz secondaryTensor:c_eps name:nil] name:nil];
                    MPSGraphTensor *bt4 = [g reshapeTensor:bt withShape:@[@1, @1, @1, @1] name:nil];
                    MPSGraphTensor *pn = [g additionWithPrimaryTensor:zn
                        secondaryTensor:[g multiplicationWithPrimaryTensor:bt4 secondaryTensor:cp name:nil] name:nil];
                    return @[un, rn, pn, rzn];
                } name:nil];
            MPSGraphTensor *u_new = cg_out[0];

            // Element strain energy ce = sum(ue * (k0 @ ue)) and sensitivity dc
            MPSGraphTensor *c0 = [g sliceTensor:u_new dimension:2 start:0 length:ny name:nil];
            c0 = [g sliceTensor:c0 dimension:3 start:0 length:nx name:nil];
            MPSGraphTensor *c1 = [g sliceTensor:u_new dimension:2 start:0 length:ny name:nil];
            c1 = [g sliceTensor:c1 dimension:3 start:1 length:nx name:nil];
            MPSGraphTensor *c2 = [g sliceTensor:u_new dimension:2 start:1 length:ny name:nil];
            c2 = [g sliceTensor:c2 dimension:3 start:1 length:nx name:nil];
            MPSGraphTensor *c3 = [g sliceTensor:u_new dimension:2 start:1 length:ny name:nil];
            c3 = [g sliceTensor:c3 dimension:3 start:0 length:nx name:nil];
            MPSGraphTensor *ue = [g reshapeTensor:[g concatTensors:@[c0, c1, c2, c3] dimension:1 name:nil]
                                        withShape:@[@8, @((NSInteger)nx * ny)] name:nil];
            MPSGraphTensor *keu = [g matrixMultiplicationWithPrimaryTensor:t_k0 secondaryTensor:ue name:nil];
            MPSGraphTensor *ce = [g reshapeTensor:
                [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:ue secondaryTensor:keu name:nil]
                                     axes:@[@0] name:nil]
                withShape:sh_e name:nil];
            ce = [g maximumWithPrimaryTensor:ce secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *rpm1 = [g powerWithPrimaryTensor:t_rho
                secondaryTensor:[g constantWithScalar:(pen - 1.0) dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *dc = [g multiplicationWithPrimaryTensor:
                [g constantWithScalar:(-pen * de) dataType:MPSDataTypeFloat32]
                secondaryTensor:[g multiplicationWithPrimaryTensor:rpm1 secondaryTensor:ce name:nil] name:nil];

            // Cone sensitivity filter via 3x3 conv2d
            MPSGraphTensor *ones = [g constantWithScalar:1.0 shape:sh_e dataType:MPSDataTypeFloat32];
            MPSGraphTensor *num = [g convolution2DWithSourceTensor:
                [g multiplicationWithPrimaryTensor:t_rho secondaryTensor:dc name:nil]
                weightsTensor:t_fk descriptor:cd_flt name:nil];
            MPSGraphTensor *den = [g convolution2DWithSourceTensor:ones weightsTensor:t_fk descriptor:cd_flt name:nil];
            MPSGraphTensor *dc_f = [g divisionWithPrimaryTensor:num
                secondaryTensor:[g multiplicationWithPrimaryTensor:
                    [g maximumWithPrimaryTensor:t_rho secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil]
                    secondaryTensor:den name:nil] name:nil];

            // OC update via 36-step bisection in s = 1 / sqrt(lam)
            MPSGraphTensor *ndc = [g maximumWithPrimaryTensor:[g negativeWithTensor:dc_f name:nil]
                secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *oc_a = [g multiplicationWithPrimaryTensor:t_rho
                secondaryTensor:[g squareRootWithTensor:ndc name:nil] name:nil];
            MPSGraphTensor *lo_b = [g maximumWithPrimaryTensor:[g constantWithScalar:rmin dataType:MPSDataTypeFloat32]
                secondaryTensor:[g subtractionWithPrimaryTensor:t_rho secondaryTensor:[g constantWithScalar:move dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *hi_b = [g minimumWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32]
                secondaryTensor:[g additionWithPrimaryTensor:t_rho secondaryTensor:[g constantWithScalar:move dataType:MPSDataTypeFloat32] name:nil] name:nil];

            MPSGraphTensor *max_a = [g reshapeTensor:
                [g reductionMaximumWithTensor:oc_a axes:@[@0, @1, @2, @3] name:nil]
                withShape:@[@1] name:nil];
            MPSGraphTensor *s_lo0 = [g constantWithScalar:0.0 shape:@[@1] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *s_hi0 = [g divisionWithPrimaryTensor:[g constantWithScalar:1e6 shape:@[@1] dataType:MPSDataTypeFloat32]
                secondaryTensor:[g maximumWithPrimaryTensor:max_a secondaryTensor:c_eps name:nil] name:nil];
            MPSGraphTensor *c_tgt = [g constantWithScalar:target shape:@[@1] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];

            NSArray<MPSGraphTensor *> *oc_out = [g forLoopWithNumberOfIterations:
                [g constantWithScalar:36.0 dataType:MPSDataTypeInt32]
                initialBodyArguments:@[s_lo0, s_hi0]
                body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *index, NSArray<MPSGraphTensor *> *args) {
                    (void)index;
                    MPSGraphTensor *slo = args[0], *shi = args[1];
                    MPSGraphTensor *sm = [g multiplicationWithPrimaryTensor:c_half
                        secondaryTensor:[g additionWithPrimaryTensor:slo secondaryTensor:shi name:nil] name:nil];
                    MPSGraphTensor *sm4 = [g reshapeTensor:sm withShape:@[@1, @1, @1, @1] name:nil];
                    MPSGraphTensor *cand = [g clampWithTensor:[g multiplicationWithPrimaryTensor:oc_a secondaryTensor:sm4 name:nil]
                                               minValueTensor:lo_b maxValueTensor:hi_b name:nil];
                    MPSGraphTensor *vsum = [g reshapeTensor:
                        [g reductionSumWithTensor:cand axes:@[@0, @1, @2, @3] name:nil]
                        withShape:@[@1] name:nil];
                    MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:vsum secondaryTensor:c_tgt name:nil];
                    MPSGraphTensor *nlo = [g selectWithPredicateTensor:lt truePredicateTensor:sm falsePredicateTensor:slo name:nil];
                    MPSGraphTensor *nhi = [g selectWithPredicateTensor:lt truePredicateTensor:shi falsePredicateTensor:sm name:nil];
                    return @[nlo, nhi];
                } name:nil];
            MPSGraphTensor *s_star = [g reshapeTensor:
                [g multiplicationWithPrimaryTensor:c_half
                    secondaryTensor:[g additionWithPrimaryTensor:oc_out[0] secondaryTensor:oc_out[1] name:nil] name:nil]
                withShape:@[@1, @1, @1, @1] name:nil];
            MPSGraphTensor *rho_new = [g clampWithTensor:[g multiplicationWithPrimaryTensor:oc_a secondaryTensor:s_star name:nil]
                                          minValueTensor:lo_b maxValueTensor:hi_b name:nil];

            NSDictionary *fd = dir == 0
                ? @{t_rho: td_rho0, t_u: td_u0, t_fm: td_fm, t_ld: td_ld, t_fk: td_fk, t_k0: td_k0}
                : @{t_rho: td_rho1, t_u: td_u1, t_fm: td_fm, t_ld: td_ld, t_fk: td_fk, t_k0: td_k0};
            NSDictionary *rs = dir == 0
                ? @{rho_new: td_rho1, u_new: td_u1}
                : @{rho_new: td_rho0, u_new: td_u0};
            BmMechMgStep *step = mvs_compile_step(g, fd, rs, opts[v], use_ex[v]);
            if (dir == 0) st->mg_s0[v] = step;
            else st->mg_s1[v] = step;
        }
        st->mg_ok[v] = (st->mg_pre[v] != nil && st->mg_s0[v] != nil && st->mg_s1[v] != nil);
    }
}

static bm_status base_topopt_mpsg_run(BmMechVsState *st, int v, int use_event)
{
    if (!st->mg_ok[v]) return BM_ERR_METAL;
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    bm_status s = mvs_encode_step(mcb, st->mg_pre[v]);
    if (s != BM_OK) return s;
    for (uint32_t it = 0u; it < st->mg_iters; it++) {
        s = mvs_encode_step(mcb, (it & 1u) == 0u ? st->mg_s0[v] : st->mg_s1[v]);
        if (s != BM_OK) return s;
    }
    return wait_cb_mvs(mcb, use_event);
}

static bm_status base_topopt_cpu_run(BmMechVsState *st, int use_vdsp)
{
    uint32_t nx = st->p_top.nx, ny = st->p_top.ny;
    uint32_t nnx = nx + 1u, nny = ny + 1u;
    size_t ne = (size_t)nx * ny, nn = (size_t)nnx * nny, nd = 2u * nn;
    const uint32_t *bcm = st->b_u0;
    const float *ld = st->b_in0;
    float *rho = st->b_out0;
    float *u = st->b_out1;
    float *r = st->w0;
    float *p = r + nd;
    float *ap = p + nd;
    float *diag = ap + nd;
    float *e_mat = diag + nd;
    float *dc_raw = e_mat + ne;
    float *dc_flt = dc_raw + ne;
    float *oc_a = dc_flt + ne;
    const float *k0 = st->top_k0;
    double e0 = st->p_top.young_e0, emin = st->p_top.young_emin, de = e0 - emin;
    double pen = st->p_top.penal;
    float rmin = st->p_top.rho_min, move = st->p_top.move_limit, rm = st->p_top.r_min;
    uint32_t nit = st->p_top.n_iters, cg_max = st->p_top.cg_iters;
    float kd0 = k0[0];

    for (size_t e = 0u; e < ne; e++) rho[e] = st->p_top.volfrac;
    memset(u, 0, nd * sizeof(float));

    static const int c_node[4] = {2, 3, 1, 0};
    static const int ex_off[4] = {-1, 0, -1, 0};
    static const int ey_off[4] = {-1, -1, 0, 0};
    static const int nx_loc[4] = {0, 1, 1, 0};
    static const int ny_loc[4] = {0, 0, 1, 1};
    double p_dots_buf[MVS_PARTS];
    double *p_dots = p_dots_buf;

    for (uint32_t iter = 0u; iter < nit; iter++) {
        for (size_t e = 0u; e < ne; e++) {
            float re = rho[e];
            e_mat[e] = (float)(emin + (double)(re * re * re) * de);
        }
        dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)nny * tid) / MVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)nny * (tid + 1u)) / MVS_PARTS);
            for (uint32_t iy = y0; iy < y1; iy++) {
                for (uint32_t ix = 0u; ix < nnx; ix++) {
                    size_t nidx = (size_t)iy * nnx + ix;
                    float d = 0.0f;
                    for (int q = 0; q < 4; q++) {
                        int ex = (int)ix + ex_off[q], ey = (int)iy + ey_off[q];
                        if (ex < 0 || ex >= (int)nx || ey < 0 || ey >= (int)ny) continue;
                        d += e_mat[(size_t)ey * nx + (size_t)ex] * kd0;
                    }
                    diag[nidx] = (bcm[nidx] == 0u && d > 0.0f) ? (1.0f / d) : 0.0f;
                    diag[nn + nidx] = (bcm[nn + nidx] == 0u && d > 0.0f) ? (1.0f / d) : 0.0f;
                }
            }
        });

        // Compute initial r = ld - K * u
        if (iter == 0u) {
            for (size_t i = 0u; i < nd; i++) r[i] = bcm[i] == 0u ? ld[i] : 0.0f;
        } else {
            dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                uint32_t y0 = (uint32_t)(((uint64_t)nny * tid) / MVS_PARTS);
                uint32_t y1 = (uint32_t)(((uint64_t)nny * (tid + 1u)) / MVS_PARTS);
                for (uint32_t iy = y0; iy < y1; iy++) {
                    for (uint32_t ix = 0u; ix < nnx; ix++) {
                        size_t nidx = (size_t)iy * nnx + ix;
                        float ou = 0.0f, ov = 0.0f;
                        if (bcm[nidx] == 0u || bcm[nn + nidx] == 0u) {
                            for (int q = 0; q < 4; q++) {
                                int ex = (int)ix + ex_off[q], ey = (int)iy + ey_off[q];
                                if (ex < 0 || ex >= (int)nx || ey < 0 || ey >= (int)ny) continue;
                                float ee = e_mat[(size_t)ey * nx + (size_t)ex];
                                int cn = c_node[q];
                                const float *kr0 = k0 + (size_t)(2 * cn) * 8u;
                                const float *kr1 = k0 + (size_t)(2 * cn + 1) * 8u;
                                float su = 0.0f, sv = 0.0f;
                                for (int b = 0; b < 4; b++) {
                                    size_t nb = (size_t)(ey + ny_loc[b]) * nnx + (size_t)(ex + nx_loc[b]);
                                    su += kr0[2 * b] * u[nb] + kr0[2 * b + 1] * u[nn + nb];
                                    sv += kr1[2 * b] * u[nb] + kr1[2 * b + 1] * u[nn + nb];
                                }
                                ou += ee * su; ov += ee * sv;
                            }
                        }
                        r[nidx] = bcm[nidx] == 0u ? (ld[nidx] - ou) : 0.0f;
                        r[nn + nidx] = bcm[nn + nidx] == 0u ? (ld[nn + nidx] - ov) : 0.0f;
                    }
                }
            });
        }
        double rz = 0.0;
        if (use_vdsp) {
            vDSP_vmul(diag, 1, r, 1, p, 1, (vDSP_Length)nd);
            float dot_f = 0.0f;
            vDSP_dotpr(r, 1, p, 1, &dot_f, (vDSP_Length)nd);
            rz = (double)dot_f;
        } else {
            for (size_t i = 0u; i < nd; i++) {
                p[i] = diag[i] * r[i];
                rz += (double)r[i] * (double)p[i];
            }
        }
        for (uint32_t cg = 0u; cg < cg_max; cg++) {
            dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                uint32_t y0 = (uint32_t)(((uint64_t)nny * tid) / MVS_PARTS);
                uint32_t y1 = (uint32_t)(((uint64_t)nny * (tid + 1u)) / MVS_PARTS);
                double ld_t = 0.0;
                for (uint32_t iy = y0; iy < y1; iy++) {
                    for (uint32_t ix = 0u; ix < nnx; ix++) {
                        size_t nidx = (size_t)iy * nnx + ix;
                        float ou = 0.0f, ov = 0.0f;
                        if (bcm[nidx] == 0u || bcm[nn + nidx] == 0u) {
                            for (int q = 0; q < 4; q++) {
                                int ex = (int)ix + ex_off[q], ey = (int)iy + ey_off[q];
                                if (ex < 0 || ex >= (int)nx || ey < 0 || ey >= (int)ny) continue;
                                float ee = e_mat[(size_t)ey * nx + (size_t)ex];
                                int cn = c_node[q];
                                const float *kr0 = k0 + (size_t)(2 * cn) * 8u;
                                const float *kr1 = k0 + (size_t)(2 * cn + 1) * 8u;
                                float su = 0.0f, sv = 0.0f;
                                for (int b = 0; b < 4; b++) {
                                    size_t nb = (size_t)(ey + ny_loc[b]) * nnx + (size_t)(ex + nx_loc[b]);
                                    su += kr0[2 * b] * p[nb] + kr0[2 * b + 1] * p[nn + nb];
                                    sv += kr1[2 * b] * p[nb] + kr1[2 * b + 1] * p[nn + nb];
                                }
                                ou += ee * su; ov += ee * sv;
                            }
                        }
                        ap[nidx] = bcm[nidx] == 0u ? ou : 0.0f;
                        ap[nn + nidx] = bcm[nn + nidx] == 0u ? ov : 0.0f;
                        ld_t += (double)p[nidx] * (double)ap[nidx] +
                                (double)p[nn + nidx] * (double)ap[nn + nidx];
                    }
                }
                p_dots[tid] = ld_t;
            });
            double pAp = 0.0;
            for (uint32_t t = 0u; t < MVS_PARTS; t++) pAp += p_dots[t];
            if (!(pAp > 0.0)) break;
            float alpha = (float)(rz / pAp), nalpha = -alpha;
            double rz_new = 0.0;
            if (use_vdsp) {
                vDSP_vsma(p, 1, &alpha, u, 1, u, 1, (vDSP_Length)nd);
                vDSP_vsma(ap, 1, &nalpha, r, 1, r, 1, (vDSP_Length)nd);
                for (size_t i = 0u; i < nd; i++) rz_new += (double)r[i] * (double)r[i] * (double)diag[i];
            } else {
                for (size_t i = 0u; i < nd; i++) {
                    u[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    rz_new += (double)r[i] * (double)r[i] * (double)diag[i];
                }
            }
            if (cg + 1u == cg_max || !(rz_new > 0.0)) break;
            float beta = (float)(rz_new / rz);
            rz = rz_new;
            for (size_t i = 0u; i < nd; i++) p[i] = diag[i] * r[i] + beta * p[i];
        }

        // Sensitivity + cone filter + OC
        dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / MVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / MVS_PARTS);
            for (uint32_t ey = y0; ey < y1; ey++) {
                for (uint32_t ex = 0u; ex < nx; ex++) {
                    size_t n0 = (size_t)ey * nnx + ex, n1 = n0 + 1u, n3 = n0 + nnx, n2 = n3 + 1u;
                    float ue[8] = {u[n0], u[nn + n0], u[n1], u[nn + n1], u[n2], u[nn + n2], u[n3], u[nn + n3]};
                    double ce = 0.0;
                    for (int a = 0; a < 8; a++) {
                        double s = 0.0;
                        for (int b = 0; b < 8; b++) s += (double)k0[a * 8 + b] * (double)ue[b];
                        ce += (double)ue[a] * s;
                    }
                    if (ce < 0.0) ce = 0.0;
                    size_t e = (size_t)ey * nx + ex;
                    double re = (double)rho[e];
                    dc_raw[e] = (float)(-pen * re * re * de * ce);
                }
            }
        });
        int rad = (int)ceilf(rm);
        dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / MVS_PARTS);
            uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / MVS_PARTS);
            for (uint32_t ey = y0; ey < y1; ey++) {
                int ylo = (int)ey - rad < 0 ? 0 : (int)ey - rad;
                int yhi = (int)ey + rad >= (int)ny ? (int)ny - 1 : (int)ey + rad;
                for (uint32_t ex = 0u; ex < nx; ex++) {
                    int xlo = (int)ex - rad < 0 ? 0 : (int)ex - rad;
                    int xhi = (int)ex + rad >= (int)nx ? (int)nx - 1 : (int)ex + rad;
                    double num = 0.0, den = 0.0;
                    for (int jy = ylo; jy <= yhi; jy++) {
                        double dy = (double)(jy - (int)ey);
                        for (int jx = xlo; jx <= xhi; jx++) {
                            double dx = (double)(jx - (int)ex);
                            double w = (double)rm - sqrt(dx * dx + dy * dy);
                            if (w > 0.0) {
                                size_t je = (size_t)jy * nx + (size_t)jx;
                                num += w * (double)rho[je] * (double)dc_raw[je];
                                den += w;
                            }
                        }
                    }
                    size_t e = (size_t)ey * nx + ex;
                    dc_flt[e] = (float)(num / (fmax((double)rho[e], 1e-6) * den));
                }
            }
        });
        double max_a = 0.0;
        for (size_t e = 0u; e < ne; e++) {
            double ndc = -(double)dc_flt[e];
            double ae = ndc > 0.0 ? (double)rho[e] * sqrt(ndc) : 0.0;
            oc_a[e] = (float)ae;
            if (ae > max_a) max_a = ae;
        }
        if (max_a > 0.0) {
            double target = (double)st->p_top.volfrac * (double)ne;
            double slo = 0.0, shi = 1.0 / fmax(max_a, 1e-30);
            for (int ex = 0; ex < 60; ex++) {
                double vs = 0.0;
                for (size_t e = 0u; e < ne; e++) {
                    double lo = fmax((double)rmin, (double)rho[e] - (double)move);
                    double hi = fmin(1.0, (double)rho[e] + (double)move);
                    double v = (double)oc_a[e] * shi;
                    vs += v < lo ? lo : (v > hi ? hi : v);
                }
                if (vs >= target) break;
                shi *= 4.0;
            }
            for (int bi = 0; bi < 40; bi++) {
                double sm = 0.5 * (slo + shi), vs = 0.0;
                for (size_t e = 0u; e < ne; e++) {
                    double lo = fmax((double)rmin, (double)rho[e] - (double)move);
                    double hi = fmin(1.0, (double)rho[e] + (double)move);
                    double v = (double)oc_a[e] * sm;
                    vs += v < lo ? lo : (v > hi ? hi : v);
                }
                if (vs < target) slo = sm; else shi = sm;
            }
            double ss = 0.5 * (slo + shi);
            for (size_t e = 0u; e < ne; e++) {
                double lo = fmax((double)rmin, (double)rho[e] - (double)move);
                double hi = fmin(1.0, (double)rho[e] + (double)move);
                double v = (double)oc_a[e] * ss;
                rho[e] = (float)(v < lo ? lo : (v > hi ? hi : v));
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Apple Baselines: MPSGraph, Accelerate vForce + 10c GCD, GCD10
// ---------------------------------------------------------------------------

static void base_nj_coeffs(double T, double zeta, double dt, float out10[10])
{
    double w = (2.0 * M_PI) / T;
    double th = w * dt;
    double sq = sqrt(1.0 - zeta * zeta);
    double wd = w * sq;
    double th_d = wd * dt;
    double ex = exp(-zeta * th);
    double sn = sin(th_d), cs = cos(th_d);
    double sinc_d = fabs(th_d) < 1e-4
                        ? (1.0 - (th_d * th_d) / 6.0 +
                           (th_d * th_d * th_d * th_d) / 120.0)
                        : (sn / th_d);
    double a11 = ex * (cs + (zeta / sq) * sn);
    double a12 = dt * ex * sinc_d;
    double a21 = -w * w * dt * ex * sinc_d;
    double a22 = ex * (cs - (zeta / sq) * sn);
    double b11, b12, b21, b22;
    if (th <= 0.2) {
        double p0_m2 = -0.5, p1_m2 = 0.0;
        double p0_m1 = (1.0 + 2.0 * zeta * th) / 6.0, p1_m1 = -1.0 / 6.0;
        double s10 = p0_m2 + p0_m1, s11 = p1_m2 + p1_m1;
        double s20 = 2.0 * p0_m2 + 3.0 * p0_m1, s21 = 2.0 * p1_m2 + 3.0 * p1_m1;
        double th2 = th * th, z2th = 2.0 * zeta * th;
        for (int m = 4; m <= 12; m++) {
            double dm = (double)m;
            double c1 = -z2th / dm;
            double c2 = -th2 / (dm * (dm - 1.0));
            double p0 = c1 * p0_m1 + c2 * p0_m2;
            double p1 = c1 * p1_m1 + c2 * p1_m2;
            s10 += p0; s11 += p1;
            s20 += dm * p0; s21 += dm * p1;
            p0_m2 = p0_m1; p1_m2 = p1_m1;
            p0_m1 = p0; p1_m1 = p1;
        }
        b11 = dt * dt * s10; b12 = dt * dt * s11;
        b21 = dt * s20;      b22 = dt * s21;
    } else {
        double iw2 = 1.0 / (w * w);
        double iw2dt = iw2 / dt;
        double z2w3dt = (2.0 * zeta) / (w * w * w * dt);
        b11 = a11 * (iw2 + z2w3dt) - a12 * iw2dt - z2w3dt;
        b12 = -a11 * z2w3dt + a12 * iw2dt - iw2 + z2w3dt;
        b21 = a21 * (iw2 + z2w3dt) - a22 * iw2dt + iw2dt;
        b22 = -a21 * z2w3dt + a22 * iw2dt - iw2dt;
    }
    out10[0] = (float)a11; out10[1] = (float)a12;
    out10[2] = (float)a21; out10[3] = (float)a22;
    out10[4] = (float)b11; out10[5] = (float)b12;
    out10[6] = (float)b21; out10[7] = (float)b22;
    out10[8] = (float)(2.0 * zeta * w);
    out10[9] = (float)(w * w);
}

static void build_resp_spec_mpsgraphs(BmMechVsState *st)
{
    uint32_t B = st->p_rs.batch, Nt = st->p_rs.n_steps,
             Np = st->p_rs.n_periods;
    // Precompute [10, Np] Nigam-Jennings coefficients on host (zero bm_* calls)
    float *cf = (float *)st->mg_in1.contents;
    for (uint32_t p = 0u; p < Np; p++) {
        float c10[10];
        base_nj_coeffs((double)st->b_in1[p], (double)st->p_rs.default_damping,
                       (double)st->p_rs.dt, c10);
        for (int k = 0; k < 10; k++) cf[(size_t)k * Np + p] = c10[k];
    }
    // Transpose ag [B, Nt] -> [Nt, B] for coalesced per-step slicing in MPSGraph
    float *ag_t = (float *)st->mg_in0.contents;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t k = 0u; k < Nt; k++) {
            ag_t[(size_t)k * B + b] = st->b_in0[(size_t)b * Nt + k];
        }
    }

    NSArray<NSNumber *> *sh_ag = @[@(Nt), @(B)];
    NSArray<NSNumber *> *sh_cf = @[@10, @(Np)];
    NSArray<NSNumber *> *sh_out = @[@(B), @(Np)];

    MPSGraphTensorData *td_ag = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in0 shape:sh_ag dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_cf = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_in1 shape:sh_cf dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sa = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->mg_out0 shape:sh_out dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0
    };
    const int use_ex[4] = {1, 1, 0, 0};

    for (int v = 0; v < 4; v++) {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *t_ag = [g placeholderWithShape:sh_ag dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *t_cf = [g placeholderWithShape:sh_cf dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor *c0 = [g sliceTensor:t_cf dimension:0 start:0 length:1 name:nil];
        MPSGraphTensor *c1 = [g sliceTensor:t_cf dimension:0 start:1 length:1 name:nil];
        MPSGraphTensor *c2 = [g sliceTensor:t_cf dimension:0 start:2 length:1 name:nil];
        MPSGraphTensor *c3 = [g sliceTensor:t_cf dimension:0 start:3 length:1 name:nil];
        MPSGraphTensor *c4 = [g sliceTensor:t_cf dimension:0 start:4 length:1 name:nil];
        MPSGraphTensor *c5 = [g sliceTensor:t_cf dimension:0 start:5 length:1 name:nil];
        MPSGraphTensor *c6 = [g sliceTensor:t_cf dimension:0 start:6 length:1 name:nil];
        MPSGraphTensor *c7 = [g sliceTensor:t_cf dimension:0 start:7 length:1 name:nil];
        MPSGraphTensor *c8 = [g sliceTensor:t_cf dimension:0 start:8 length:1 name:nil];
        MPSGraphTensor *c9 = [g sliceTensor:t_cf dimension:0 start:9 length:1 name:nil];
        MPSGraphTensor *z0 = [g constantWithScalar:0.0 shape:sh_out dataType:MPSDataTypeFloat32];
        NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:
            [g constantWithScalar:(double)(Nt - 1u) dataType:MPSDataTypeInt32]
            initialBodyArguments:@[z0, z0, z0]
            body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *args) {
                MPSGraphTensor *u = args[0], *vel = args[1], *mx = args[2];
                MPSGraphTensor *idx1 = [g additionWithPrimaryTensor:idx
                    secondaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeInt32] name:nil];
                MPSGraphTensor *a0 = [g reshapeTensor:[g gatherWithUpdatesTensor:t_ag indicesTensor:idx axis:0 batchDimensions:0 name:nil]
                                            withShape:@[@(B), @1] name:nil];
                MPSGraphTensor *a1 = [g reshapeTensor:[g gatherWithUpdatesTensor:t_ag indicesTensor:idx1 axis:0 batchDimensions:0 name:nil]
                                            withShape:@[@(B), @1] name:nil];
                MPSGraphTensor *un = [g additionWithPrimaryTensor:
                    [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c0 secondaryTensor:u name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c1 secondaryTensor:vel name:nil] name:nil]
                    secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c4 secondaryTensor:a0 name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c5 secondaryTensor:a1 name:nil] name:nil] name:nil];
                MPSGraphTensor *vn = [g additionWithPrimaryTensor:
                    [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:u name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c3 secondaryTensor:vel name:nil] name:nil]
                    secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c6 secondaryTensor:a0 name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c7 secondaryTensor:a1 name:nil] name:nil] name:nil];
                MPSGraphTensor *aa = [g absoluteWithTensor:
                    [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c8 secondaryTensor:vn name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c9 secondaryTensor:un name:nil] name:nil] name:nil];
                MPSGraphTensor *mn = [g maximumWithPrimaryTensor:mx secondaryTensor:aa name:nil];
                return @[un, vn, mn];
            } name:nil];
        st->mg_s0[v] = mvs_compile_step(g, @{t_ag: td_ag, t_cf: td_cf},
                                        @{res[2]: td_sa}, opts[v], use_ex[v]);
        st->mg_ok[v] = (st->mg_s0[v] != nil);
    }
}

static bm_status base_resp_spec_mpsg_run(BmMechVsState *st, int v, int use_event)
{
    if (!st->mg_ok[v]) return BM_ERR_METAL;
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    bm_status s = mvs_encode_step(mcb, st->mg_s0[v]);
    if (s != BM_OK) return s;
    return wait_cb_mvs(mcb, use_event);
}

static bm_status base_resp_spec_cpu_run(BmMechVsState *st, int use_vforce)
{
    uint32_t B = st->p_rs.batch, Nt = st->p_rs.n_steps,
             Np = st->p_rs.n_periods, Nm = st->p_rs.n_modes;
    double dt = (double)st->p_rs.dt;
    double zeta = (double)st->p_rs.default_damping;
    const float *ag_all = st->b_in0;
    const float *per = st->b_in1;
    const uint32_t *midx = st->b_u0;
    float *sa_all = st->b_out0;
    float *mc_all = st->b_out1;
    float *cf_all = st->w0; // [10 * Np]

    if (use_vforce) {
        // Compute exp/sin/cos across all Np periods using Apple Accelerate vForce
        float *th_a = cf_all + 10u * Np;
        float *arg_e = th_a + Np;
        float *arg_w = arg_e + Np;
        float *ex_a = arg_w + Np;
        float *sn_a = ex_a + Np;
        float *cs_a = sn_a + Np;
        double sq = sqrt(1.0 - zeta * zeta);
        for (uint32_t p = 0u; p < Np; p++) {
            double wn = (2.0 * M_PI) / (double)per[p];
            th_a[p] = (float)(wn * dt);
            arg_e[p] = (float)(-zeta * wn * dt);
            arg_w[p] = (float)(wn * sq * dt);
        }
        int npi = (int)Np;
        vvexpf(ex_a, arg_e, &npi);
        vvsincosf(sn_a, cs_a, arg_w, &npi);
        for (uint32_t p = 0u; p < Np; p++) {
            if (th_a[p] <= 0.2f) {
                float c10[10];
                base_nj_coeffs((double)per[p], zeta, dt, c10);
                for (int k = 0; k < 10; k++) cf_all[p * 10u + k] = c10[k];
            } else {
                double w = (2.0 * M_PI) / (double)per[p];
                double wd = w * sq, th_d = wd * dt;
                double ex = ex_a[p], sn = sn_a[p], cs = cs_a[p];
                double sinc_d = sn / th_d;
                double a11 = ex * (cs + (zeta / sq) * sn);
                double a12 = dt * ex * sinc_d;
                double a21 = -w * w * dt * ex * sinc_d;
                double a22 = ex * (cs - (zeta / sq) * sn);
                double iw2 = 1.0 / (w * w);
                double iw2dt = iw2 / dt;
                double z2w3dt = (2.0 * zeta) / (w * w * w * dt);
                cf_all[p * 10u + 0u] = (float)a11;
                cf_all[p * 10u + 1u] = (float)a12;
                cf_all[p * 10u + 2u] = (float)a21;
                cf_all[p * 10u + 3u] = (float)a22;
                cf_all[p * 10u + 4u] = (float)(a11 * (iw2 + z2w3dt) - a12 * iw2dt - z2w3dt);
                cf_all[p * 10u + 5u] = (float)(-a11 * z2w3dt + a12 * iw2dt - iw2 + z2w3dt);
                cf_all[p * 10u + 6u] = (float)(a21 * (iw2 + z2w3dt) - a22 * iw2dt + iw2dt);
                cf_all[p * 10u + 7u] = (float)(-a21 * z2w3dt + a22 * iw2dt - iw2dt);
                cf_all[p * 10u + 8u] = (float)(2.0 * zeta * w);
                cf_all[p * 10u + 9u] = (float)(w * w);
            }
        }
    } else {
        for (uint32_t p = 0u; p < Np; p++) {
            base_nj_coeffs((double)per[p], zeta, dt, cf_all + p * 10u);
        }
    }

    // Precompute Der Kiureghian CQC matrix
    float rho[64 * 64];
    for (uint32_t i = 0u; i < Nm; i++) {
        double Ti = (double)per[midx[i]];
        for (uint32_t j = 0u; j < Nm; j++) {
            double Tj = (double)per[midx[j]];
            double r = Ti < Tj ? (Ti / Tj) : (Tj / Ti);
            double num = 8.0 * zeta * zeta * (1.0 + r) * pow(r, 1.5);
            double den = (1.0 - r * r) * (1.0 - r * r) +
                         4.0 * zeta * zeta * r * (1.0 + r) * (1.0 + r);
            rho[i * Nm + j] = (float)(num / den);
        }
    }
    const float *rho_ptr = rho;

    dispatch_apply(MVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / MVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / MVS_PARTS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *ag = ag_all + (size_t)b * Nt;
            float *sa = sa_all + (size_t)b * Np;
            for (uint32_t p = 0u; p < Np; p++) {
                const float *c = cf_all + p * 10u;
                float A11 = c[0], A12 = c[1], A21 = c[2], A22 = c[3];
                float B11 = c[4], B12 = c[5], B21 = c[6], B22 = c[7];
                float c_2zw = c[8], c_w2 = c[9];
                float u = 0.0f, v = 0.0f, mx = 0.0f;
                for (uint32_t k = 0u; k + 1u < Nt; k++) {
                    float a0 = ag[k], a1 = ag[k + 1u];
                    float un = A11 * u + A12 * v + B11 * a0 + B12 * a1;
                    float vn = A21 * u + A22 * v + B21 * a0 + B22 * a1;
                    u = un; v = vn;
                    float aa = fabsf(c_2zw * v + c_w2 * u);
                    if (aa > mx) mx = aa;
                }
                sa[p] = mx;
            }
            if (Nm > 0u) {
                double cqc = 0.0, srss = 0.0;
                for (uint32_t i = 0u; i < Nm; i++) {
                    double ri = (double)sa[midx[i]];
                    srss += ri * ri;
                    for (uint32_t j = 0u; j < Nm; j++) {
                        cqc += (double)rho_ptr[i * Nm + j] * ri * (double)sa[midx[j]];
                    }
                }
                mc_all[b * 2u + 0u] = (float)sqrt(cqc > 0.0 ? cqc : 0.0);
                mc_all[b * 2u + 1u] = (float)sqrt(srss > 0.0 ? srss : 0.0);
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Unified Side Execution, Corruption, Verification, and Timing Callbacks
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmMechVsState *st)
{
    switch (st->kind) {
    case MVS_FRAME3D:
        return bm_gpu_mech_frame3d_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_in1),
            mvs_buf(st->m_in2), mvs_buf(st->m_in3), mvs_buf(st->m_in4),
            mvs_buf(st->m_out0), mvs_buf(st->m_out1), mvs_buf(st->m_out2),
            mvs_buf(st->m_out3), &st->p_frame, NULL);
    case MVS_PLATE:
        return bm_gpu_mech_plate_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_out0), mvs_null_buf(),
            mvs_null_buf(), &st->p_plate, NULL);
    case MVS_SEISMIC:
        return bm_gpu_mech_seismic_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_in1), mvs_null_buf(),
            mvs_buf(st->m_out0), mvs_null_buf(), mvs_null_buf(), mvs_null_buf(),
            mvs_buf(st->m_out1), &st->p_seis, NULL);
    case MVS_BUCKLING:
        return bm_gpu_mech_buckling_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_in1),
            mvs_buf(st->m_out0), mvs_buf(st->m_out1), mvs_null_buf(),
            &st->p_buck, NULL);
    case MVS_TOPOPT:
        return bm_gpu_mech_topopt_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_in1), mvs_null_buf(),
            mvs_buf(st->m_out0), mvs_buf(st->m_out1), mvs_null_buf(),
            mvs_null_buf(), &st->p_top, NULL);
    case MVS_RESP_SPEC:
        return bm_gpu_mech_resp_spec_f32(
            st->ctx, mvs_buf(st->m_in0), mvs_buf(st->m_in1), mvs_null_buf(),
            mvs_buf(st->m_in2), mvs_null_buf(), mvs_buf(st->m_out0),
            mvs_null_buf(), mvs_null_buf(), mvs_null_buf(), mvs_buf(st->m_out1),
            &st->p_rs, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmMechVsState *st, mvs_cand c)
{
    int mg_v = (int)(c - MC_MG_EX1) / 2;
    int mg_ev = ((int)(c - MC_MG_EX1) & 1) != 0;
    switch (st->kind) {
    case MVS_FRAME3D:
        return base_frame3d_run(st, c == MC_LAPACK);
    case MVS_PLATE:
        if (mvs_is_mpsg(c)) return base_plate_mpsg_run(st, mg_v, mg_ev);
        return base_plate_cpu_run(st, c == MC_VDSP);
    case MVS_SEISMIC:
        return base_seismic_run(st, c == MC_VFORCE);
    case MVS_BUCKLING:
        return base_buckling_run(st, c == MC_LAPACK);
    case MVS_TOPOPT:
        if (mvs_is_mpsg(c)) return base_topopt_mpsg_run(st, mg_v, mg_ev);
        return base_topopt_cpu_run(st, c == MC_VDSP);
    case MVS_RESP_SPEC:
        if (mvs_is_mpsg(c)) return base_resp_spec_mpsg_run(st, mg_v, mg_ev);
        return base_resp_spec_cpu_run(st, c == MC_VFORCE);
    }
    return BM_ERR_ARG;
}

static const float *get_side_out0(BmMechVsState *st, int side, mvs_cand c)
{
    if (side == VS_OURS) return (const float *)st->m_out0.contents;
    if (mvs_is_mpsg(c)) {
        if (st->kind == MVS_PLATE) {
            return (const float *)((st->mg_iters & 1u) ? st->mg_a3.contents
                                                       : st->mg_a0.contents);
        }
        if (st->kind == MVS_TOPOPT) {
            return (const float *)((st->mg_iters & 1u) ? st->mg_a2.contents
                                                       : st->mg_a0.contents);
        }
        if (st->kind == MVS_RESP_SPEC) {
            return (const float *)st->mg_out0.contents;
        }
    }
    return st->b_out0;
}

static void corrupt_side(BmMechVsState *st, int side, mvs_cand c)
{
    float *p = (float *)get_side_out0(st, side, c);
    if (p) p[0] = NAN;
}

static int verify_side(BmMechVsState *st, int side, mvs_cand c,
                       const float *ref0, const float *ref1,
                       char *chk, size_t chk_sz)
{
    const float *o0 = get_side_out0(st, side, c);
    size_t n0 = 0u;
    double tol = 5e-3;
    switch (st->kind) {
    case MVS_FRAME3D:
        n0 = (size_t)st->p_frame.batch * 6u * st->p_frame.n_nodes;
        tol = 2e-3;
        break;
    case MVS_PLATE:
        n0 = 3u * (size_t)st->p_plate.nx * st->p_plate.ny;
        tol = 5e-3;
        break;
    case MVS_SEISMIC:
        n0 = (size_t)st->p_seis.batch * 4u;
        tol = 2e-3;
        break;
    case MVS_BUCKLING:
        n0 = (size_t)st->p_buck.batch * st->p_buck.n_modes;
        tol = 2e-3;
        break;
    case MVS_TOPOPT:
        n0 = (size_t)st->p_top.nx * st->p_top.ny;
        tol = 1e-2;
        break;
    case MVS_RESP_SPEC:
        n0 = (size_t)st->p_rs.batch * st->p_rs.n_periods;
        tol = 2e-3;
        break;
    }
    double e0 = mvs_rel_l2(o0, ref0, n0);
    double e1 = 0.0;
    if (ref1 && !(side == VS_BASE && mvs_is_mpsg(c))) {
        const float *o1 = (side == VS_OURS) ? (const float *)st->m_out1.contents
                                            : st->b_out1;
        size_t n1 = 0u;
        if (st->kind == MVS_FRAME3D)
            n1 = (size_t)st->p_frame.batch * st->p_frame.n_elems * 12u;
        else if (st->kind == MVS_SEISMIC)
            n1 = (size_t)st->p_seis.batch * 5u;
        else if (st->kind == MVS_RESP_SPEC && st->p_rs.n_modes > 0u)
            n1 = (size_t)st->p_rs.batch * 2u;
        if (n1 > 0u && o1) e1 = mvs_rel_l2(o1, ref1, n1);
    }
    int pass = isfinite(e0) && isfinite(e1) && e0 <= tol && e1 <= tol * 2.0;
    snprintf(chk, chk_sz, "rel_l2=%.3e aux=%.3e (tol=%.1e)", e0, e1, tol);
    return pass;
}

static bm_status mech_vs_sample(void *state, int side, uint32_t calls,
                                uint64_t *ns)
{
    BmMechVsState *st = (__bridge BmMechVsState *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void mech_vs_release(void *state)
{
    BmMechVsState *st = (__bridge_transfer BmMechVsState *)state;
    (void)st;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_mech_prepare
// ---------------------------------------------------------------------------

bm_status vs_mech_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (!request || !pair) {
            snprintf(message, message_size, "null request or pair");
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        bm_status ms = open_mvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmMechVsState *st = [BmMechVsState new];
        bm_mech_mode ours_mode = BM_MECH_HETERO;
        int req_dims = 2;

        if (strcmp(request->name, "mech.hetero.frame3d.f32") == 0) {
            st->kind = MVS_FRAME3D; ours_mode = BM_MECH_HETERO; req_dims = 2;
        } else if (strcmp(request->name, "gpu.mech.plate.f32") == 0) {
            st->kind = MVS_PLATE; ours_mode = BM_MECH_GPU; req_dims = 3;
        } else if (strcmp(request->name, "mech.hetero.seismic.f32") == 0) {
            st->kind = MVS_SEISMIC; ours_mode = BM_MECH_HETERO; req_dims = 2;
        } else if (strcmp(request->name, "mech.hetero.buckling.f32") == 0) {
            st->kind = MVS_BUCKLING; ours_mode = BM_MECH_HETERO; req_dims = 2;
        } else if (strcmp(request->name, "gpu.mech.topopt.f32") == 0) {
            st->kind = MVS_TOPOPT; ours_mode = BM_MECH_GPU; req_dims = 3;
        } else if (strcmp(request->name, "mech.hetero.resp_spec.f32") == 0) {
            st->kind = MVS_RESP_SPEC; ours_mode = BM_MECH_HETERO; req_dims = 2;
        } else {
            snprintf(message, message_size, "unknown mech case '%s'",
                     request->name ? request->name : "");
            return BM_ERR_ARG;
        }

        if (request->dim_count != req_dims) {
            snprintf(message, message_size, "case '%s' expects %d dims, got %d",
                     request->name, req_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < req_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dim %d out of uint32 bounds", i);
                return BM_ERR_RANGE;
            }
        }

        ms = bm_gpu_mech_create((__bridge void *)g_mvs_dev,
                                (__bridge void *)g_mvs_q, ours_mode, &st->ctx,
                                message, message_size);
        if (ms != BM_OK) return ms;

        uint64_t seed = 0x5187BEEFull;
        double bytes = 0.0, flops = 0.0;
        float *ref0 = NULL, *ref1 = NULL;
        mvs_cand cands[12];
        int ncands = 0;

        if (st->kind == MVS_FRAME3D) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_MECH_FRAME3D_MAX_BATCH ||
                N < BM_MECH_FRAME3D_MIN_NODES ||
                N > BM_MECH_FRAME3D_MAX_NODES) {
                snprintf(message, message_size,
                         "frame3d dims out of limits (B<=16384, N in [2,64])");
                return BM_ERR_RANGE;
            }
            uint32_t M = mvs_frame3d_num_elems(N);
            uint32_t D = 6u * N;
            uint64_t b_xyz = (uint64_t)B * N * 3ull * 4ull;
            uint64_t b_en = (uint64_t)B * M * 2ull * 4ull;
            uint64_t b_ep = (uint64_t)B * M * 12ull * 4ull;
            uint64_t b_d = (uint64_t)B * D * 4ull;
            uint64_t total_mem = 2ull * (b_xyz + b_en + b_ep * 2ull + b_d * 4ull);
            if (b_ep > (uint64_t)UINT32_MAX || total_mem > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "frame3d exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_frame, 0, sizeof st->p_frame);
            st->p_frame.batch = B; st->p_frame.n_nodes = N; st->p_frame.n_elems = M;

            st->thr_stride_f = (size_t)D * D + 2u * D + 16u;
            st->b_in0 = (float *)malloc((size_t)b_xyz);
            st->b_u0 = (uint32_t *)malloc((size_t)b_en);
            st->b_in1 = (float *)malloc((size_t)b_ep);
            st->b_u1 = (uint32_t *)malloc((size_t)b_d);
            st->b_in2 = (float *)malloc((size_t)b_d);
            st->b_out0 = (float *)malloc((size_t)b_d);
            st->b_out1 = (float *)malloc((size_t)b_ep);
            st->b_out2 = (float *)malloc((size_t)B * M * 4u);
            st->b_out3 = (float *)malloc((size_t)b_d);
            st->w0 = (float *)malloc((size_t)MVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_mvs_sh(b_xyz);
            st->m_in1 = new_mvs_sh(b_en);
            st->m_in2 = new_mvs_sh(b_ep);
            st->m_in3 = new_mvs_sh(b_d);
            st->m_in4 = new_mvs_sh(b_d);
            st->m_out0 = new_mvs_sh(b_d);
            st->m_out1 = new_mvs_sh(b_ep);
            st->m_out2 = new_mvs_sh((uint64_t)B * M * 4ull);
            st->m_out3 = new_mvs_sh(b_d);
            if (!st->b_in0 || !st->b_u0 || !st->b_in1 || !st->b_u1 ||
                !st->b_in2 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_in2 || !st->m_in3 || !st->m_in4 || !st->m_out0 ||
                !st->m_out1 || !st->m_out2 || !st->m_out3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                mvs_make_frame3d(N, M, &seed, st->b_in0 + (size_t)b * N * 3u,
                                 st->b_u0 + (size_t)b * M * 2u,
                                 st->b_in1 + (size_t)b * M * 12u,
                                 st->b_u1 + (size_t)b * D,
                                 st->b_in2 + (size_t)b * D);
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)b_xyz);
            memcpy(st->m_in1.contents, st->b_u0, (size_t)b_en);
            memcpy(st->m_in2.contents, st->b_in1, (size_t)b_ep);
            memcpy(st->m_in3.contents, st->b_u1, (size_t)b_d);
            memcpy(st->m_in4.contents, st->b_in2, (size_t)b_d);

            ref0 = (float *)malloc((size_t)b_d);
            ref1 = (float *)malloc((size_t)b_ep);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_frame3d_f32(st->b_in0, st->b_u0, st->b_in1,
                                         st->b_u1, st->b_in2, ref0, ref1, NULL,
                                         NULL, &st->p_frame, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "frame3d cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)(b_xyz + b_en + 2ull * b_ep + 4ull * b_d);
            flops = (double)B * ((double)M * 2500.0 + (double)D * D * D / 3.0);
            cands[ncands++] = MC_LAPACK;
            cands[ncands++] = MC_GCD10;
        } else if (st->kind == MVS_PLATE) {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nit = (uint32_t)request->dims[2];
            if (nx < BM_MECH_PLATE_MIN_N || nx > BM_MECH_PLATE_MAX_N ||
                ny < BM_MECH_PLATE_MIN_N || ny > BM_MECH_PLATE_MAX_N ||
                nit > BM_MECH_PLATE_MAX_ITERS) {
                snprintf(message, message_size, "plate dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nn = (uint64_t)nx * ny, nd = 3ull * nn;
            if (nd * 4ull > (uint64_t)UINT32_MAX ||
                nd * 4ull * 16ull > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "plate exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_plate, 0, sizeof st->p_plate);
            st->p_plate.nx = nx; st->p_plate.ny = ny;
            st->p_plate.lx = 4.0f; st->p_plate.ly = 4.0f * (float)ny / (float)nx;
            st->p_plate.thickness = 0.25f; st->p_plate.young_e = 30e9f;
            st->p_plate.poisson_nu = 0.25f; st->p_plate.shear_kappa = 5.0f / 6.0f;
            for (int e = 0; e < 4; e++)
                st->p_plate.bc_edges[e] = BM_MECH_PLATE_BC_CLAMPED;
            st->p_plate.max_iters = nit;
            st->p_plate.tol = 1e-7f;
            st->p_plate.flags = BM_MECH_PLATE_FLAG_FIXED_ITERS;

            double hx = (double)st->p_plate.lx / (double)(nx - 1u);
            double hy = (double)st->p_plate.ly / (double)(ny - 1u);
            base_build_plate_mitc4(hx, hy, (double)st->p_plate.young_e,
                                   (double)st->p_plate.poisson_nu,
                                   (double)st->p_plate.thickness, 5.0 / 6.0,
                                   st->plate_wint, st->plate_minv);

            st->b_in0 = (float *)malloc((size_t)nn * 4u);
            st->b_out0 = (float *)malloc((size_t)nd * 4u);
            st->w0 = (float *)malloc((size_t)nd * 4u * 4u);
            st->m_in0 = new_mvs_sh(nn * 4ull);
            st->m_out0 = new_mvs_sh(nd * 4ull);
            st->mg_in0 = new_mvs_sh(nd * 4ull);
            st->mg_in1 = new_mvs_sh(81ull * 4ull);
            st->mg_in2 = new_mvs_sh(9ull * 4ull);
            st->mg_in3 = new_mvs_sh(nn * 4ull);
            st->mg_a0 = new_mvs_sh(nd * 4ull);
            st->mg_a1 = new_mvs_sh(nd * 4ull);
            st->mg_a2 = new_mvs_sh(nd * 4ull);
            st->mg_a3 = new_mvs_sh(nd * 4ull);
            st->mg_a4 = new_mvs_sh(nd * 4ull);
            st->mg_a5 = new_mvs_sh(nd * 4ull);
            st->mg_a6 = new_mvs_sh(64ull);
            st->mg_out1 = new_mvs_sh(64ull);
            if (!st->b_in0 || !st->b_out0 || !st->w0 || !st->m_in0 ||
                !st->m_out0 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_in3 || !st->mg_a0 || !st->mg_a1 || !st->mg_a2 ||
                !st->mg_a3 || !st->mg_a4 || !st->mg_a5 || !st->mg_a6 ||
                !st->mg_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            float *mg_rhs = (float *)st->mg_in0.contents;
            memset(mg_rhs, 0, (size_t)nd * 4u);
            float area = (float)(hx * hy);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                double sy = sin(M_PI * (double)iy / (double)(ny - 1u));
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    double sx = sin(M_PI * (double)ix / (double)(nx - 1u));
                    float qv = (float)(1200.0 * (0.4 + sx * sy));
                    st->b_in0[(size_t)iy * nx + ix] = qv;
                    if (ix > 0u && ix + 1u < nx && iy > 0u && iy + 1u < ny) {
                        mg_rhs[(size_t)iy * nx + ix] = qv * area;
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)nn * 4u);
            build_plate_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)nd * 4u);
            if (!ref0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_plate_f32(st->b_in0, ref0, NULL, NULL,
                                       &st->p_plate, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "plate cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)(nit + 1u) * (double)nd * 4.0 * 4.0;
            flops = (double)nit * (double)nn * 180.0;
            cands[ncands++] = MC_VDSP;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_MG_EX1; cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0; cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;  cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;  cands[ncands++] = MC_MG_L0_EV;
        } else if (st->kind == MVS_SEISMIC) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t Nt = (uint32_t)request->dims[1];
            uint32_t Ns = 8u;
            if (B > BM_MECH_SEISMIC_MAX_BATCH ||
                Nt > BM_MECH_SEISMIC_MAX_STEPS) {
                snprintf(message, message_size, "seismic dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t b_pr = (uint64_t)B * Ns * 8ull * 4ull;
            uint64_t b_ag = (uint64_t)Nt * 4ull;
            if (b_pr > (uint64_t)UINT32_MAX ||
                (b_pr * 2ull + b_ag * 2ull) > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "seismic exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_seis, 0, sizeof st->p_seis);
            st->p_seis.batch = B; st->p_seis.n_stories = Ns; st->p_seis.n_steps = Nt;
            st->p_seis.dt = 0.01f; st->p_seis.rayleigh_m = 0.35f;
            st->p_seis.rayleigh_k = 0.002f; st->p_seis.hht_alpha = -0.05f;
            st->p_seis.max_newton = 6u; st->p_seis.newton_tol = 1e-6f;
            st->p_seis.flags = BM_MECH_SEISMIC_FLAG_SHARED_AG;

            st->b_in0 = (float *)malloc((size_t)b_pr);
            st->b_in1 = (float *)malloc((size_t)b_ag);
            st->b_out0 = (float *)malloc((size_t)B * 16u);
            st->b_out1 = (float *)malloc((size_t)B * 20u);
            st->m_in0 = new_mvs_sh(b_pr);
            st->m_in1 = new_mvs_sh(b_ag);
            st->m_out0 = new_mvs_sh((uint64_t)B * 16ull);
            st->m_out1 = new_mvs_sh((uint64_t)B * 20ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->m_in0 || !st->m_in1 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < Nt; k++) {
                double t = (double)k * 0.01;
                st->b_in1[k] = (float)(6.5 * sin(8.5 * t) * exp(-0.25 * t) +
                                       3.2 * sin(19.0 * t) * exp(-0.4 * t));
            }
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t s_i = 0u; s_i < Ns; s_i++) {
                    float *q = st->b_in0 + ((size_t)b * Ns + s_i) * 8u;
                    q[0] = 1.0e5f * (0.80f + 0.40f * mvs_u01(&seed));
                    q[1] = 2.2e7f * (1.25f - 0.07f * (float)s_i) *
                           (0.85f + 0.30f * mvs_u01(&seed));
                    q[2] = 0.10f; q[3] = 1.0f; q[4] = 100.0f; q[5] = 30.0f;
                    q[6] = 2.0f; q[7] = 0.04f;
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)b_pr);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)b_ag);

            ref0 = (float *)malloc((size_t)B * 16u);
            ref1 = (float *)malloc((size_t)B * 20u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_seismic_f32(st->b_in0, st->b_in1, NULL, ref0, NULL,
                                         NULL, NULL, ref1, &st->p_seis, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "seismic cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)(b_pr + b_ag + (uint64_t)B * 36ull);
            flops = (double)B * (double)Nt * (double)Ns * 320.0;
            cands[ncands++] = MC_VFORCE;
            cands[ncands++] = MC_GCD10;
        } else if (st->kind == MVS_BUCKLING) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            if (B > BM_MECH_BUCKLING_MAX_BATCH ||
                N < BM_MECH_BUCKLING_MIN_DOFS ||
                N > BM_MECH_BUCKLING_MAX_DOFS) {
                snprintf(message, message_size,
                         "buckling dims out of limits (B<=16384, N in [2,64])");
                return BM_ERR_RANGE;
            }
            uint64_t bn2 = (uint64_t)B * N * N;
            if (bn2 * 4ull > (uint64_t)UINT32_MAX ||
                bn2 * 4ull * 8ull > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "buckling exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_buck, 0, sizeof st->p_buck);
            st->p_buck.batch = B; st->p_buck.n_dofs = N; st->p_buck.n_modes = N;
            st->p_buck.mode = BM_MECH_BUCKLING_GEOMETRIC;

            st->thr_stride_f = 2u * (size_t)N * N + 6u * N + 128u;
            st->b_in0 = (float *)malloc((size_t)bn2 * 4u);
            st->b_in1 = (float *)malloc((size_t)bn2 * 4u);
            st->b_out0 = (float *)malloc((size_t)B * N * 4u);
            st->b_out1 = (float *)malloc((size_t)bn2 * 4u);
            st->w0 = (float *)malloc((size_t)MVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_mvs_sh(bn2 * 4ull);
            st->m_in1 = new_mvs_sh(bn2 * 4ull);
            st->m_out0 = new_mvs_sh((uint64_t)B * N * 4ull);
            st->m_out1 = new_mvs_sh(bn2 * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->w0 || !st->m_in0 || !st->m_in1 || !st->m_out0 ||
                !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float *Ke = st->b_in0 + (size_t)b * N * N;
                float *Kg = st->b_in1 + (size_t)b * N * N;
                memset(Ke, 0, (size_t)N * N * 4u);
                memset(Kg, 0, (size_t)N * N * 4u);
                for (uint32_t i = 0u; i < N; i++) {
                    Ke[i * N + i] = 10.0f + 0.6f * (float)i + mvs_u01(&seed);
                    Kg[i * N + i] = 2.0f + 0.08f * (float)i + 0.3f * mvs_u01(&seed);
                    if (i + 1u < N) {
                        float c1 = -1.6f - 0.3f * mvs_u01(&seed);
                        float c2 = 0.20f + 0.05f * mvs_u01(&seed);
                        Ke[i * N + i + 1u] = Ke[(i + 1u) * N + i] = c1;
                        Kg[i * N + i + 1u] = Kg[(i + 1u) * N + i] = c2;
                    }
                    if (i + 2u < N) {
                        float c3 = 0.25f * mvs_u01(&seed);
                        Ke[i * N + i + 2u] = Ke[(i + 2u) * N + i] = c3;
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bn2 * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)bn2 * 4u);

            ref0 = (float *)malloc((size_t)B * N * 4u);
            if (!ref0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_buckling_f32(st->b_in0, st->b_in1, ref0, NULL,
                                          NULL, &st->p_buck, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "buckling cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)(3ull * bn2 + (uint64_t)B * N) * 4.0;
            flops = (double)B * 14.0 * (double)N * N * N;
            cands[ncands++] = MC_LAPACK;
            cands[ncands++] = MC_GCD10;
        } else if (st->kind == MVS_TOPOPT) {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nit = (uint32_t)request->dims[2];
            if (nx < BM_MECH_TOPOPT_MIN_N || nx > BM_MECH_TOPOPT_MAX_N ||
                ny < BM_MECH_TOPOPT_MIN_N || ny > BM_MECH_TOPOPT_MAX_N ||
                nit > BM_MECH_TOPOPT_MAX_ITERS) {
                snprintf(message, message_size, "topopt dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t ne = (uint64_t)nx * ny;
            uint64_t nn = (uint64_t)(nx + 1u) * (ny + 1u), nd = 2ull * nn;
            if (nd * 4ull > (uint64_t)UINT32_MAX ||
                nd * 4ull * 16ull > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "topopt exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_top, 0, sizeof st->p_top);
            st->p_top.nx = nx; st->p_top.ny = ny; st->p_top.nz = 1u;
            st->p_top.young_e0 = 1.0f; st->p_top.young_emin = 1e-6f;
            st->p_top.poisson_nu = 0.3f; st->p_top.penal = 3.0f;
            st->p_top.volfrac = 0.5f; st->p_top.rho_min = 1e-3f;
            st->p_top.r_min = 1.5f; st->p_top.move_limit = 0.2f;
            st->p_top.n_iters = nit; st->p_top.cg_iters = 20u;
            st->p_top.cg_tol = 1e-6f;
            st->p_top.flags = BM_MECH_TOPOPT_FLAG_FIXED_CG;

            base_build_q4_k0((double)st->p_top.poisson_nu, st->top_k0);

            st->b_u0 = (uint32_t *)calloc((size_t)nd, sizeof(uint32_t));
            st->b_in0 = (float *)calloc((size_t)nd, sizeof(float));
            st->b_out0 = (float *)malloc((size_t)ne * 4u);
            st->b_out1 = (float *)malloc((size_t)nd * 4u);
            st->w0 = (float *)malloc((size_t)(4ull * nd + 4ull * ne) * 4u);
            st->m_in0 = new_mvs_sh(nd * 4ull);
            st->m_in1 = new_mvs_sh(nd * 4ull);
            st->m_out0 = new_mvs_sh(ne * 4ull);
            st->m_out1 = new_mvs_sh(nd * 4ull);
            st->mg_in0 = new_mvs_sh(nd * 4ull);
            st->mg_in1 = new_mvs_sh(nd * 4ull);
            st->mg_in2 = new_mvs_sh(64ull);
            st->mg_in3 = new_mvs_sh(64ull * 4ull);
            st->mg_a0 = new_mvs_sh(ne * 4ull);
            st->mg_a1 = new_mvs_sh(nd * 4ull);
            st->mg_a2 = new_mvs_sh(ne * 4ull);
            st->mg_a3 = new_mvs_sh(nd * 4ull);
            if (!st->b_u0 || !st->b_in0 || !st->b_out0 || !st->b_out1 ||
                !st->w0 || !st->m_in0 || !st->m_in1 || !st->m_out0 ||
                !st->m_out1 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_in3 || !st->mg_a0 || !st->mg_a1 || !st->mg_a2 ||
                !st->mg_a3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            // Double-clamped shear diaphragm with spatially varying seismic body force
            // (|grad f| > 0 everywhere so every Q4 element carries O(1) strain energy)
            for (uint32_t iy = 0u; iy <= ny; iy++) {
                size_t l_idx = (size_t)iy * (nx + 1u);
                size_t r_idx = l_idx + nx;
                st->b_u0[l_idx] = 1u; st->b_u0[nn + l_idx] = 1u;
                st->b_u0[r_idx] = 1u; st->b_u0[nn + r_idx] = 1u;
            }
            const double two_pi = 6.28318530717958647692;
            for (uint32_t iy = 0u; iy <= ny; iy++) {
                double yn = (double)iy / (double)ny;
                double cy = cos(3.0 * two_pi * yn);
                double sy = sin(3.0 * two_pi * yn);
                for (uint32_t ix = 1u; ix < nx; ix++) {
                    double xn = (double)ix / (double)nx;
                    size_t nidx = (size_t)iy * (nx + 1u) + ix;
                    st->b_in0[nidx] = (float)(0.5 * sin(3.0 * two_pi * xn) + 0.5 * cy);
                    st->b_in0[nn + nidx] = (float)(-0.5 * cos(3.0 * two_pi * xn) - 0.5 * sy);
                }
            }
            memcpy(st->m_in0.contents, st->b_u0, (size_t)nd * 4u);
            memcpy(st->m_in1.contents, st->b_in0, (size_t)nd * 4u);
            build_topopt_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)ne * 4u);
            if (!ref0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_topopt_f32(st->b_u0, st->b_in0, NULL, ref0, NULL,
                                        NULL, NULL, &st->p_top, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "topopt cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)nit * (double)(st->p_top.cg_iters + 4u) * (double)nd * 16.0;
            flops = (double)nit * (double)ne * (double)st->p_top.cg_iters * 140.0;
            cands[ncands++] = MC_VDSP;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_MG_EX1; cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0; cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;  cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;  cands[ncands++] = MC_MG_L0_EV;
        } else {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t Np = (uint32_t)request->dims[1];
            uint32_t Nt = 1024u;
            uint32_t Nm = Np >= 16u ? 16u : Np;
            if (B > BM_MECH_RESP_SPEC_MAX_BATCH ||
                Np > BM_MECH_RESP_SPEC_MAX_PERIODS) {
                snprintf(message, message_size, "resp_spec dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t bnt = (uint64_t)B * Nt, bnp = (uint64_t)B * Np;
            if (bnt * 4ull > (uint64_t)UINT32_MAX ||
                bnp * 4ull > (uint64_t)UINT32_MAX ||
                (bnt + bnp) * 4ull * 6ull > MVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "resp_spec exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_rs, 0, sizeof st->p_rs);
            st->p_rs.batch = B; st->p_rs.n_steps = Nt;
            st->p_rs.n_periods = Np; st->p_rs.n_modes = Nm;
            st->p_rs.dt = 0.01f; st->p_rs.default_damping = 0.05f;
            st->p_rs.flags = BM_MECH_RESP_SPEC_FLAG_SHARED_MODES;

            st->b_in0 = (float *)malloc((size_t)bnt * 4u);
            st->b_in1 = (float *)malloc((size_t)Np * 4u);
            st->b_u0 = (uint32_t *)malloc((size_t)(Nm > 0u ? Nm : 1u) * 4u);
            st->b_out0 = (float *)malloc((size_t)bnp * 4u);
            st->b_out1 = (float *)malloc((size_t)B * 8u);
            st->w0 = (float *)malloc((size_t)Np * 16u * 4u);
            st->m_in0 = new_mvs_sh(bnt * 4ull);
            st->m_in1 = new_mvs_sh((uint64_t)Np * 4ull);
            st->m_in2 = new_mvs_sh((uint64_t)(Nm > 0u ? Nm : 1u) * 4ull);
            st->m_out0 = new_mvs_sh(bnp * 4ull);
            st->m_out1 = new_mvs_sh((uint64_t)B * 8ull);
            st->mg_in0 = new_mvs_sh(bnt * 4ull);
            st->mg_in1 = new_mvs_sh((uint64_t)Np * 10ull * 4ull);
            st->mg_out0 = new_mvs_sh(bnp * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_u0 || !st->b_out0 ||
                !st->b_out1 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_in2 || !st->m_out0 || !st->m_out1 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_out0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float f1 = 5.0f + 0.01f * (float)b;
                float f2 = 17.0f + 0.02f * (float)(b & 63u);
                for (uint32_t k = 0u; k < Nt; k++) {
                    float t = (float)k * 0.01f;
                    st->b_in0[(size_t)b * Nt + k] =
                        4.0f * sinf(f1 * t) * expf(-0.25f * t) +
                        2.5f * cosf(f2 * t) * expf(-0.4f * t);
                }
            }
            for (uint32_t p = 0u; p < Np; p++) {
                double frac = Np > 1u ? (double)p / (double)(Np - 1u) : 0.0;
                st->b_in1[p] = (float)(0.02 * pow(250.0, frac));
            }
            for (uint32_t m = 0u; m < Nm; m++) {
                st->b_u0[m] = (uint32_t)(((uint64_t)m * Np) / Nm);
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bnt * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)Np * 4u);
            memcpy(st->m_in2.contents, st->b_u0, (size_t)Nm * 4u);
            build_resp_spec_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bnp * 4u);
            ref1 = (float *)malloc((size_t)B * 8u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_mech_resp_spec_f32(st->b_in0, st->b_in1, NULL, st->b_u0,
                                           NULL, ref0, NULL, NULL, NULL, ref1,
                                           &st->p_rs, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "resp_spec cpu ref failed (%d)",
                         (int)ms);
                return ms;
            }
            bytes = (double)(bnt + bnp + (uint64_t)Np + (uint64_t)B * 2ull) * 4.0;
            flops = (double)B * (double)Np * (double)Nt * 20.0;
            cands[ncands++] = MC_VFORCE;
            cands[ncands++] = MC_GCD10;
            cands[ncands++] = MC_MG_EX1; cands[ncands++] = MC_MG_EX1_EV;
            cands[ncands++] = MC_MG_EX0; cands[ncands++] = MC_MG_EX0_EV;
            cands[ncands++] = MC_MG_L1;  cands[ncands++] = MC_MG_L1_EV;
            cands[ncands++] = MC_MG_L0;  cands[ncands++] = MC_MG_L0_EV;
        }

        // Verify ours once
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, MC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, MC_GCD10, ref0, ref1, pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate and select fastest passing shown_4g
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            mvs_cand c = cands[ci];
            if (skip_slow_mpsg && mvs_is_mpsg(c)) {
                mvs_add_trial(pair->trials, sizeof pair->trials,
                              mvs_cand_name(c), INFINITY, 0);
                continue;
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            if (mvs_is_mpsg(c) && best_pass && verify_ns >= 2000000000ull &&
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
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0 < MVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[MVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < MVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = mvs_median_d(samp, MVS_TRIAL_SAMPLES);
                }
            }
            mvs_add_trial(pair->trials, sizeof pair->trials, mvs_cand_name(c),
                          med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? mvs_shown_4g(med_ns) : INFINITY;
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
                 mvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Standard 4-call settle for adaptive HETERO calibration (never over-warm --cold)
        if (ours_mode == BM_MECH_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 4; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = mech_vs_sample;
        pair->release = mech_vs_release;
        return BM_OK;
    }
}
