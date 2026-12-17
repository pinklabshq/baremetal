// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/gp.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GP_VS_TRIAL_SAMPLES 5
#define GP_VS_TRIAL_WARM_NS 10000000ull
#define GP_VS_SPIN_TIMEOUT_NS 60000000000ull
#define GP_VS_GCD_PARTS 10u
#define GP_VS_MAX_MEM_BYTES ((size_t)6u << 30)

#define GP_VS_SQRT5 2.23606797749978969641
#define GP_VS_INV_SQRT2 0.70710678118654752440
#define GP_VS_INV_SQRT2PI 0.39894228040143267794
#define GP_VS_LOG_2PI 1.83787706640934548356
#define GP_VS_LOG_INV_SQRT2PI (-0.91893853320467274178)
#define GP_VS_TWO_PI 6.28318530717958647692

typedef enum gp_vs_case {
    GP_VS_KERNEL_HETERO = 0,
    GP_VS_MVM_HETERO = 1,
    GP_VS_FIT_GPU = 2,
    GP_VS_SGPR_HETERO = 3,
    GP_VS_CG_GPU = 4,
    GP_VS_ACQ_HETERO = 5,
} gp_vs_case;

typedef enum gp_cand_kind {
    GP_CAND_ACCEL = 0,
    GP_CAND_GCD10 = 1,
    GP_CAND_MPSGRAPH = 2,
    GP_CAND_MPSGRAPH_TILED = 3,
    GP_CAND_MPS_CHOL = 4,
    GP_CAND_MPSG_PCG = 5,
} gp_cand_kind;

static id<MTLDevice> g_gp_vs_dev;
static id<MTLCommandQueue> g_gp_vs_queue;
static id<MTLSharedEvent> g_gp_vs_ev;
static uint64_t g_gp_vs_sig;

static bm_status open_gp_vs_metal(char *message, size_t message_size)
{
    if (g_gp_vs_dev != nil) {
        return BM_OK;
    }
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
    g_gp_vs_dev = dev;
    g_gp_vs_queue = q;
    g_gp_vs_ev = ev;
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

static double rand_f64(uint64_t *s, double lo, double hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    return (float)rand_f64(s, (double)lo, (double)hi);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_gp_vs_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                    options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gp_vs_sig;
        [cb encodeSignalEvent:g_gp_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gp_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > GP_VS_SPIN_TIMEOUT_NS) {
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

// Exact Philox4x32-10 + Box-Muller matching bm_cpu_gp_acq_f32 / bm_gpu_gp_acq_f32
static void vs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                             uint32_t k0, uint32_t k1, uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int step = 0; step < 10; step++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0;
        c1 = nc1;
        c2 = nc2;
        c3 = nc3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static void vs_philox_bm4_f64(uint32_t s, uint32_t grp, uint64_t seed,
                              double z4[4])
{
    uint32_t bits[4];
    vs_philox4x32_10(s, grp, 0x4750424Fu, 0u, (uint32_t)(seed & 0xFFFFFFFFull),
                     (uint32_t)(seed >> 32), bits);
    const double s23 = 1.0 / 8388608.0;
    const double h24 = 1.0 / 16777216.0;
    for (int p = 0; p < 2; p++) {
        double u1 = (double)(bits[p * 2] >> 9) * s23 + h24;
        double u2 = (double)(bits[p * 2 + 1] >> 9) * s23 + h24;
        double r = sqrt(-2.0 * log(u1));
        double th = GP_VS_TWO_PI * u2;
        z4[p * 2 + 0] = r * cos(th);
        z4[p * 2 + 1] = r * sin(th);
    }
}

static double vs_log_h_f64(double z)
{
    if (z > -3.0) {
        double phi = GP_VS_INV_SQRT2PI * exp(-0.5 * z * z);
        double Phi = 0.5 * erfc(-z * GP_VS_INV_SQRT2);
        double h = z * Phi + phi;
        return log(h > 1e-300 ? h : 1e-300);
    }
    double t = -z;
    double cf = t;
    for (int k = 18; k >= 2; k--) {
        cf = t + (double)k / cf;
    }
    double inv_tail = 1.0 / (t * cf + 1.0);
    return GP_VS_LOG_INV_SQRT2PI - 0.5 * z * z + log(inv_tail);
}

static float vs_log_h_f32(float z)
{
    if (z > -3.0f) {
        float phi = (float)GP_VS_INV_SQRT2PI * expf(-0.5f * z * z);
        float Phi = 0.5f * erfcf(-z * (float)GP_VS_INV_SQRT2);
        float h = fmaf(z, Phi, phi);
        return logf(h > 1e-37f ? h : 1e-37f);
    }
    float t = -z;
    float cf = t;
    for (int k = 12; k >= 2; k--) {
        cf = t + (float)k / cf;
    }
    return (float)GP_VS_LOG_INV_SQRT2PI - 0.5f * z * z - logf(fmaf(t, cf, 1.0f));
}

@interface BMVsGpCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) gp_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@property(nonatomic) uint32_t tileBN;
@end

@implementation BMVsGpCand
@end

typedef struct gp_vs_ref {
    double *out0;
    size_t n0;
    double *out1;
    size_t n1;
    double *out2;
    size_t n2;
    double scalar0; // lml or elbo
    uint32_t best_idx;
} gp_vs_ref;

static void ref_free(gp_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->out2);
    memset(r, 0, sizeof *r);
}

typedef struct gp_vs_state {
    gp_vs_case which;
    int is_hetero;
    bm_gpu_gp *ctx;
    BMVsGpCand *winner;

    // Descriptors
    bm_gp_kernel_desc k_desc;
    bm_gp_mvm_desc mvm_desc;
    bm_gp_fit_desc fit_desc;
    bm_gp_sgpr_desc sgpr_desc;
    bm_gp_cg_desc cg_desc;
    bm_gp_acq_desc acq_desc;

    // Ours buffers
    id<MTLBuffer> o_in0;
    id<MTLBuffer> o_in1;
    id<MTLBuffer> o_in2;
    id<MTLBuffer> o_in3;
    id<MTLBuffer> o_out0;
    id<MTLBuffer> o_out1;
    id<MTLBuffer> o_out2;
    id<MTLBuffer> o_out3;
    double o_scalar0;
    uint32_t o_iters;

    // Base buffers (disjoint from ours)
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_in2;
    id<MTLBuffer> b_in3;
    id<MTLBuffer> b_out0;
    id<MTLBuffer> b_out1;
    id<MTLBuffer> b_out2;
    id<MTLBuffer> b_out3;
    double b_scalar0;
    uint32_t b_iters;

    // Pre-allocated base tiled Metal buffers (zero malloc in timed loops)
    id<MTLBuffer> b_tile_x;
    id<MTLBuffer> b_tile_y;
    id<MTLBuffer> b_tile_o0;
    id<MTLBuffer> b_tile_o1;
    id<MTLBuffer> b_tile_o2;
    id<MTLBuffer> b_aux0; // e.g. Z[n_mc, q], L_m^{-T}, or MPS scratch
    id<MTLBuffer> b_aux1;
    id<MTLBuffer> b_aux2;
    id<MTLBuffer> b_aux3;

    // MPS Cholesky objects for fit_exact GPU baseline
    MPSMatrixDecompositionCholesky *mps_chol;
    MPSMatrix *mps_mK;
    MPSMatrix *mps_mL;
    id<MTLBuffer> mps_status_buf;

    // Pre-allocated CPU scratch buffers for Accelerate & GCD baselines (zero malloc in timed loops)
    float *sc0;
    float *sc1;
    float *sc2;
    float *sc3;
    float *sc4;
    double *dsc0;
    double *dsc1;
    uint32_t *usc0;
} gp_vs_state;

static void gp_vs_release(void *p)
{
    if (p == NULL) return;
    gp_vs_state *st = (gp_vs_state *)p;
    @autoreleasepool {
        if (st->ctx != NULL) {
            bm_gpu_gp_free(st->ctx);
            st->ctx = NULL;
        }
        st->winner = nil;
        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_in2 = nil;
        st->o_in3 = nil;
        st->o_out0 = nil;
        st->o_out1 = nil;
        st->o_out2 = nil;
        st->o_out3 = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_in2 = nil;
        st->b_in3 = nil;
        st->b_out0 = nil;
        st->b_out1 = nil;
        st->b_out2 = nil;
        st->b_out3 = nil;
        st->b_tile_x = nil;
        st->b_tile_y = nil;
        st->b_tile_o0 = nil;
        st->b_tile_o1 = nil;
        st->b_tile_o2 = nil;
        st->b_aux0 = nil;
        st->b_aux1 = nil;
        st->b_aux2 = nil;
        st->b_aux3 = nil;
        st->mps_chol = nil;
        st->mps_mK = nil;
        st->mps_mL = nil;
        st->mps_status_buf = nil;
    }
    free(st->sc0);
    free(st->sc1);
    free(st->sc2);
    free(st->sc3);
    free(st->sc4);
    free(st->dsc0);
    free(st->dsc1);
    free(st->usc0);
    free(st);
}

// ---------------------------------------------------------------------------
// MPSGraph Helpers (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mpsg_f32(MPSGraph *g, float v)
{
    return [g constantWithScalar:(double)v dataType:MPSDataTypeFloat32];
}

static BMVsGpCand *make_mpsg_cand(
    NSString *name, gp_cand_kind kind, uint32_t tile_bn, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    NSArray<id<MTLBuffer>> *owned, MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsGpCand *cand = [BMVsGpCand new];
    cand.name = name;
    cand.kind = kind;
    cand.tileBN = tile_bn;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.graph = g;
    cand.feeds = feeds;
    cand.res = res;
    cand.ownedBufs = owned;

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        NSArray<MPSGraphTensor *> *targets = res.allKeys;
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_gp_vs_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:targets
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
        cand.exec = exec;
        cand.execIn = in_a;
        cand.execOut = out_a;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_variants(
    NSMutableArray<BMVsGpCand *> *list, NSString *prefix, gp_cand_kind kind,
    uint32_t tile_bn, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    NSArray<id<MTLBuffer>> *owned)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsGpCand *c = make_mpsg_cand(nm, kind, tile_bn, g, feeds, res,
                                           owned, opts[oi], ex);
            if (c != nil) [list addObject:c];
        }
    }
}

static bm_status run_mpsg_once(BMVsGpCand *cand, int use_event)
{
    @try {
        id<MTLCommandBuffer> raw = [g_gp_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb =
            [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execIn
                                resultsArray:cand.execOut
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.res
                          executionDescriptor:cand.execDesc];
        }
        return wait_cb_vs(mcb.commandBuffer, use_event);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }
}

// Build MPSGraph Matérn-5/2 kernel block K(X[N,D], Y[M,D]) with ARD ls[D]
static MPSGraphTensor *mpsg_matern52_block(MPSGraph *g, MPSGraphTensor *x,
                                           MPSGraphTensor *y,
                                           MPSGraphTensor *ls, float sf2)
{
    MPSGraphTensor *xs = [g divisionWithPrimaryTensor:x
                                      secondaryTensor:ls
                                                 name:nil];
    MPSGraphTensor *ys = [g divisionWithPrimaryTensor:y
                                      secondaryTensor:ls
                                                 name:nil];
    MPSGraphTensor *nx = [g reductionSumWithTensor:[g squareWithTensor:xs
                                                                  name:nil]
                                              axis:-1
                                              name:nil]; // [N, 1]
    MPSGraphTensor *ny = [g reductionSumWithTensor:[g squareWithTensor:ys
                                                                  name:nil]
                                              axis:-1
                                              name:nil]; // [M, 1]
    MPSGraphTensor *ny_t = [g transposeTensor:ny
                                    dimension:0
                                withDimension:1
                                         name:nil]; // [1, M]
    MPSGraphTensor *ys_t = [g transposeTensor:ys
                                    dimension:0
                                withDimension:1
                                         name:nil]; // [D, M]
    MPSGraphTensor *dot = [g matrixMultiplicationWithPrimaryTensor:xs
                                                   secondaryTensor:ys_t
                                                              name:nil];
    MPSGraphTensor *sum_n = [g additionWithPrimaryTensor:nx
                                         secondaryTensor:ny_t
                                                    name:nil];
    MPSGraphTensor *r2_raw = [g subtractionWithPrimaryTensor:sum_n
                                             secondaryTensor:
                                                 [g multiplicationWithPrimaryTensor:mpsg_f32(g, 2.0f)
                                                                    secondaryTensor:dot
                                                                               name:nil]
                                                        name:nil];
    MPSGraphTensor *r2 = [g maximumWithPrimaryTensor:r2_raw
                                     secondaryTensor:mpsg_f32(g, 0.0f)
                                                name:nil];
    MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:mpsg_f32(g, (float)GP_VS_SQRT5)
                                           secondaryTensor:[g squareRootWithTensor:r2
                                                                              name:nil]
                                                      name:nil];
    MPSGraphTensor *u2 = [g squareWithTensor:u name:nil];
    MPSGraphTensor *poly = [g additionWithPrimaryTensor:
                                  [g additionWithPrimaryTensor:mpsg_f32(g, 1.0f)
                                               secondaryTensor:u
                                                          name:nil]
                                        secondaryTensor:
                                            [g multiplicationWithPrimaryTensor:mpsg_f32(g, 1.0f / 3.0f)
                                                               secondaryTensor:u2
                                                                          name:nil]
                                                   name:nil];
    MPSGraphTensor *ex = [g exponentWithTensor:[g negativeWithTensor:u name:nil]
                                          name:nil];
    return [g multiplicationWithPrimaryTensor:mpsg_f32(g, sf2)
                              secondaryTensor:[g multiplicationWithPrimaryTensor:poly
                                                                 secondaryTensor:ex
                                                                            name:nil]
                                         name:nil];
}

// ---------------------------------------------------------------------------
// Case 1: gp.hetero.kernel_matern52.f32 Baselines
// ---------------------------------------------------------------------------

static bm_status run_kernel_accel(gp_vs_state *st)
{
    const uint32_t N = st->k_desc.n, M = st->k_desc.m, D = st->k_desc.d;
    const float sf2 =
        st->k_desc.kernel.signal_std * st->k_desc.kernel.signal_std;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    const float *ls = (const float *)st->b_in2.contents;
    float *K = (float *)st->b_out0.contents;
    float *xs = st->sc0;
    float *ys = st->sc1;
    float *nx = st->sc2;
    float *ny = st->sc3;

    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    const float *inv_ls_p = inv_ls;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          float n2 = 0.0f;
          const float *xr = X + (size_t)i * D;
          float *dr = xs + (size_t)i * D;
          for (uint32_t j = 0u; j < D; j++) {
              float s = xr[j] * inv_ls_p[j];
              dr[j] = s;
              n2 = fmaf(s, s, n2);
          }
          nx[i] = n2;
      }
      uint32_t c0 = (uint32_t)(((uint64_t)M * t) / GP_VS_GCD_PARTS);
      uint32_t c1 = (uint32_t)(((uint64_t)M * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = c0; i < c1; i++) {
          float n2 = 0.0f;
          const float *yr = Y + (size_t)i * D;
          float *dr = ys + (size_t)i * D;
          for (uint32_t j = 0u; j < D; j++) {
              float s = yr[j] * inv_ls_p[j];
              dr[j] = s;
              n2 = fmaf(s, s, n2);
          }
          ny[i] = n2;
      }
    });

    // Full GEMM via Apple Accelerate AMX cblas_sgemm: K = -2 * X_s * Y_s^T
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)M, (int)D,
                -2.0f, xs, (int)D, ys, (int)D, 0.0f, K, (int)M);

    // 10-core vForce epilogue (zero malloc — row buffers in sc4!)
    float *u_tmp = st->sc4; // [GP_VS_GCD_PARTS * M]
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      float *ut = u_tmp + t * (size_t)M;
      int im = (int)M;
      for (uint32_t i = r0; i < r1; i++) {
          float nxi = nx[i];
          float *kr = K + (size_t)i * M;
          for (uint32_t j = 0u; j < M; j++) {
              float r2 = kr[j] + nxi + ny[j];
              kr[j] = r2 > 0.0f ? r2 : 0.0f;
          }
          vvsqrtf(ut, kr, &im);
          for (uint32_t j = 0u; j < M; j++) {
              float u = (float)GP_VS_SQRT5 * ut[j];
              ut[j] = -u;
              kr[j] = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u);
          }
          vvexpf(ut, ut, &im);
          for (uint32_t j = 0u; j < M; j++) {
              kr[j] *= ut[j];
          }
      }
    });
    return BM_OK;
}

static bm_status run_kernel_gcd10(gp_vs_state *st)
{
    const uint32_t N = st->k_desc.n, M = st->k_desc.m, D = st->k_desc.d;
    const float sf2 =
        st->k_desc.kernel.signal_std * st->k_desc.kernel.signal_std;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    const float *ls = (const float *)st->b_in2.contents;
    float *K = (float *)st->b_out0.contents;
    float *xs = st->sc0;
    float *ys = st->sc1;
    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    const float *inv_ls_p = inv_ls;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          for (uint32_t j = 0u; j < D; j++) {
              xs[(size_t)i * D + j] = X[(size_t)i * D + j] * inv_ls_p[j];
          }
      }
      uint32_t c0 = (uint32_t)(((uint64_t)M * t) / GP_VS_GCD_PARTS);
      uint32_t c1 = (uint32_t)(((uint64_t)M * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = c0; i < c1; i++) {
          for (uint32_t j = 0u; j < D; j++) {
              ys[(size_t)i * D + j] = Y[(size_t)i * D + j] * inv_ls_p[j];
          }
      }
    });
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          const float *xr = xs + (size_t)i * D;
          float *kr = K + (size_t)i * M;
          for (uint32_t j = 0u; j < M; j++) {
              const float *yr = ys + (size_t)j * D;
              float r2 = 0.0f;
              for (uint32_t k = 0u; k < D; k++) {
                  float diff = xr[k] - yr[k];
                  r2 = fmaf(diff, diff, r2);
              }
              float u = (float)GP_VS_SQRT5 * sqrtf(r2);
              kr[j] = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u) * expf(-u);
          }
      }
    });
    return BM_OK;
}

static void build_kernel_mpsg_cands(gp_vs_state *st,
                                    NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->k_desc.n, M = st->k_desc.m, D = st->k_desc.d;
    const float sf2 =
        st->k_desc.kernel.signal_std * st->k_desc.kernel.signal_std;
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *px = [g placeholderWithShape:@[ @(N), @(D) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"X"];
    MPSGraphTensor *py = [g placeholderWithShape:@[ @(M), @(D) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"Y"];
    MPSGraphTensor *pls = [g placeholderWithShape:@[ @1, @(D) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"ls"];
    MPSGraphTensor *k_out = mpsg_matern52_block(g, px, py, pls, sf2);

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:@[ @(N), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dy =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                shape:@[ @(M), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dls =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                shape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dk =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0
                                                shape:@[ @(N), @(M) ]
                                             dataType:MPSDataTypeFloat32];
    add_mpsg_variants(cands, @"mpsg", GP_CAND_MPSGRAPH, 0u, g,
                      @{px : dx, py : dy, pls : dls}, @{k_out : dk}, @[]);
}

// ---------------------------------------------------------------------------
// Case 2: gp.hetero.kernel_mvm.f32 Baselines (Zero-Materialization Tiled!)
// ---------------------------------------------------------------------------

static bm_status run_mvm_accel_core(const float *X, const float *ls,
                                    const float *V, float *Out, uint32_t N,
                                    uint32_t D, uint32_t R, float sf2,
                                    float sn2, float *xs, float *nx,
                                    float *tile_bufs)
{
    const uint32_t BN = 256u, BM = 512u;
    const size_t tile_stride = 2u * (size_t)BN * BM;
    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    const float *inv_ls_p = inv_ls;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          float n2 = 0.0f;
          const float *xr = X + (size_t)i * D;
          float *dr = xs + (size_t)i * D;
          for (uint32_t j = 0u; j < D; j++) {
              float s = xr[j] * inv_ls_p[j];
              dr[j] = s;
              n2 = fmaf(s, s, n2);
          }
          nx[i] = n2;
      }
    });

    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / parts);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
      float *K_blk = tile_bufs + t * tile_stride;
      float *U_blk = K_blk + (size_t)BN * BM;
      for (uint32_t i0 = r0; i0 < r1; i0 += BN) {
          uint32_t nb = (i0 + BN < r1) ? BN : (r1 - i0);
          float *out_blk = Out + (size_t)i0 * R;
          for (uint32_t i = 0u; i < nb; i++) {
              const float *vi = V + (size_t)(i0 + i) * R;
              float *oi = out_blk + (size_t)i * R;
              for (uint32_t k = 0u; k < R; k++) oi[k] = sn2 * vi[k];
          }
          for (uint32_t j0 = 0u; j0 < N; j0 += BM) {
              uint32_t mb = (j0 + BM < N) ? BM : (N - j0);
              cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nb,
                          (int)mb, (int)D, -2.0f, xs + (size_t)i0 * D, (int)D,
                          xs + (size_t)j0 * D, (int)D, 0.0f, K_blk, (int)mb);
              int cnt = (int)(nb * mb);
              for (uint32_t i = 0u; i < nb; i++) {
                  float nxi = nx[i0 + i];
                  float *kr = K_blk + (size_t)i * mb;
                  for (uint32_t j = 0u; j < mb; j++) {
                      float r2 = kr[j] + nxi + nx[j0 + j];
                      kr[j] = r2 > 0.0f ? r2 : 0.0f;
                  }
              }
              vvsqrtf(U_blk, K_blk, &cnt);
              for (int idx = 0; idx < cnt; idx++) {
                  float u = (float)GP_VS_SQRT5 * U_blk[idx];
                  U_blk[idx] = -u;
                  K_blk[idx] = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u);
              }
              vvexpf(U_blk, U_blk, &cnt);
              for (int idx = 0; idx < cnt; idx++) K_blk[idx] *= U_blk[idx];
              if (i0 + nb > j0 && j0 + mb > i0) {
                  uint32_t ds = i0 > j0 ? i0 : j0;
                  uint32_t de = (i0 + nb < j0 + mb) ? (i0 + nb) : (j0 + mb);
                  for (uint32_t d_i = ds; d_i < de; d_i++) {
                      K_blk[(size_t)(d_i - i0) * mb + (d_i - j0)] = sf2;
                  }
              }
              cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nb,
                          (int)R, (int)mb, 1.0f, K_blk, (int)mb,
                          V + (size_t)j0 * R, (int)R, 1.0f, out_blk, (int)R);
          }
      }
    });
    return BM_OK;
}

static bm_status run_mvm_accel(gp_vs_state *st)
{
    const uint32_t N = st->mvm_desc.n, D = st->mvm_desc.d, R = st->mvm_desc.r;
    const float sf2 =
        st->mvm_desc.kernel.signal_std * st->mvm_desc.kernel.signal_std;
    const float sn2 =
        st->mvm_desc.kernel.noise_std * st->mvm_desc.kernel.noise_std;
    return run_mvm_accel_core((const float *)st->b_in0.contents,
                              (const float *)st->b_in1.contents,
                              (const float *)st->b_in2.contents,
                              (float *)st->b_out0.contents, N, D, R, sf2, sn2,
                              st->sc0, st->sc1, st->sc2);
}

static bm_status run_mvm_mpsg_tiled(gp_vs_state *st, BMVsGpCand *cand,
                                    int use_event)
{
    const uint32_t N = st->mvm_desc.n, D = st->mvm_desc.d, R = st->mvm_desc.r;
    const float sn2 =
        st->mvm_desc.kernel.noise_std * st->mvm_desc.kernel.noise_std;
    const uint32_t BN = cand.tileBN;
    const float *X = (const float *)st->b_in0.contents;
    const float *V = (const float *)st->b_in2.contents;
    float *Out = (float *)st->b_out0.contents;
    float *tx = (float *)st->b_tile_x.contents;
    const float *to = (const float *)st->b_tile_o0.contents;

    for (uint32_t r0 = 0u; r0 < N; r0 += BN) {
        uint32_t cur = (r0 + BN < N) ? BN : (N - r0);
        memcpy(tx, X + (size_t)r0 * D, (size_t)cur * D * sizeof(float));
        if (cur < BN) {
            memset(tx + (size_t)cur * D, 0,
                   (size_t)(BN - cur) * D * sizeof(float));
        }
        bm_status rc = run_mpsg_once(cand, use_event);
        if (rc != BM_OK) return rc;
        for (uint32_t i = 0u; i < cur; i++) {
            const float *vi = V + (size_t)(r0 + i) * R;
            const float *ti = to + (size_t)i * R;
            float *oi = Out + (size_t)(r0 + i) * R;
            for (uint32_t k = 0u; k < R; k++) {
                oi[k] = ti[k] + sn2 * vi[k];
            }
        }
    }
    return BM_OK;
}

static void build_mvm_mpsg_cands(gp_vs_state *st,
                                 NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->mvm_desc.n, D = st->mvm_desc.d, R = st->mvm_desc.r;
    const float sf2 =
        st->mvm_desc.kernel.signal_std * st->mvm_desc.kernel.signal_std;
    const float sn2 =
        st->mvm_desc.kernel.noise_std * st->mvm_desc.kernel.noise_std;

    if (N <= 4096u) {
        // Un-tiled single-shot MPSGraph for smaller N
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *px = [g placeholderWithShape:@[ @(N), @(D) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"X"];
        MPSGraphTensor *pls = [g placeholderWithShape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"ls"];
        MPSGraphTensor *pv = [g placeholderWithShape:@[ @(N), @(R) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"V"];
        MPSGraphTensor *k = mpsg_matern52_block(g, px, px, pls, sf2);
        MPSGraphTensor *kv = [g matrixMultiplicationWithPrimaryTensor:k
                                                      secondaryTensor:pv
                                                                 name:nil];
        MPSGraphTensor *out = [g additionWithPrimaryTensor:kv
                                           secondaryTensor:
                                               [g multiplicationWithPrimaryTensor:mpsg_f32(g, sn2)
                                                                  secondaryTensor:pv
                                                                             name:nil]
                                                      name:nil];
        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                    shape:@[ @(N), @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dls =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                    shape:@[ @1, @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dv =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                    shape:@[ @(N), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dout =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0
                                                    shape:@[ @(N), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg", GP_CAND_MPSGRAPH, 0u, g,
                          @{px : dx, pls : dls, pv : dv}, @{out : dout}, @[]);
    }

    // Row-tiled MPSGraph [BN, D] x [N, D] -> [BN, R] (fits in <256 MiB at N=65536!)
    uint32_t BN = 1024u;
    if (BN > N) BN = N;
    st->b_tile_x = new_shared_buf((size_t)BN * D * sizeof(float));
    st->b_tile_o0 = new_shared_buf((size_t)BN * R * sizeof(float));
    MPSGraph *gt = [MPSGraph new];
    MPSGraphTensor *ptx = [gt placeholderWithShape:@[ @(BN), @(D) ]
                                          dataType:MPSDataTypeFloat32
                                              name:@"Xt"];
    MPSGraphTensor *px = [gt placeholderWithShape:@[ @(N), @(D) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"X"];
    MPSGraphTensor *pls = [gt placeholderWithShape:@[ @1, @(D) ]
                                          dataType:MPSDataTypeFloat32
                                              name:@"ls"];
    MPSGraphTensor *pv = [gt placeholderWithShape:@[ @(N), @(R) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"V"];
    MPSGraphTensor *k = mpsg_matern52_block(gt, ptx, px, pls, sf2);
    MPSGraphTensor *kv = [gt matrixMultiplicationWithPrimaryTensor:k
                                                   secondaryTensor:pv
                                                              name:nil];
    MPSGraphTensorData *dtx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_x
                                                shape:@[ @(BN), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:@[ @(N), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dls =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                shape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dv =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                shape:@[ @(N), @(R) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dto =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_o0
                                                shape:@[ @(BN), @(R) ]
                                             dataType:MPSDataTypeFloat32];
    add_mpsg_variants(cands, @"mpsg.tiled", GP_CAND_MPSGRAPH_TILED, BN, gt,
                      @{ptx : dtx, px : dx, pls : dls, pv : dv}, @{kv : dto},
                      @[]);
}

// ---------------------------------------------------------------------------
// Case 3: gpu.gp.fit_exact_lml.f32 Baselines ($NEWLAPACK + MPS Cholesky)
// ---------------------------------------------------------------------------

static bm_status run_fit_accel_newlapack(gp_vs_state *st)
{
    const uint32_t N = st->fit_desc.n, D = st->fit_desc.d;
    const float sf2 =
        st->fit_desc.kernel.signal_std * st->fit_desc.kernel.signal_std;
    const float sn2 =
        st->fit_desc.kernel.noise_std * st->fit_desc.kernel.noise_std;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    const float *ls = (const float *)st->b_in2.contents;
    float *L = (float *)st->b_out0.contents;
    float *alpha = (float *)st->b_out1.contents;
    float *grad = (float *)st->b_out2.contents;

    float *xs = st->sc0;   // [N*D]
    float *nx = st->sc1;   // [N]
    float *psi = st->sc2;  // [N*N]
    float *kinv = st->sc3; // [N*N]
    float *aux = st->sc4;  // [GP_VS_GCD_PARTS * N + N*D]

    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    const float *inv_ls_p = inv_ls;

    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          float n2 = 0.0f;
          const float *xr = X + (size_t)i * D;
          float *dr = xs + (size_t)i * D;
          for (uint32_t j = 0u; j < D; j++) {
              float s = xr[j] * inv_ls_p[j];
              dr[j] = s;
              n2 = fmaf(s, s, n2);
          }
          nx[i] = n2;
      }
    });

    // K = -2 X_s X_s^T via Accelerate cblas_sgemm
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N, (int)D,
                -2.0f, xs, (int)D, xs, (int)D, 0.0f, L, (int)N);

    // 10-core vForce Matern-5/2 K + psi
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      float *ut = aux + t * (size_t)N;
      int in = (int)N;
      for (uint32_t i = r0; i < r1; i++) {
          float nxi = nx[i];
          float *kr = L + (size_t)i * N;
          float *pr = psi + (size_t)i * N;
          for (uint32_t j = 0u; j < N; j++) {
              float r2 = kr[j] + nxi + nx[j];
              kr[j] = r2 > 0.0f ? r2 : 0.0f;
          }
          vvsqrtf(ut, kr, &in);
          for (uint32_t j = 0u; j < N; j++) {
              float u = (float)GP_VS_SQRT5 * ut[j];
              ut[j] = -u;
              kr[j] = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u);
              pr[j] = sf2 * (5.0f / 3.0f) * (1.0f + u);
          }
          vvexpf(ut, ut, &in);
          for (uint32_t j = 0u; j < N; j++) {
              kr[j] *= ut[j];
              pr[j] *= ut[j];
          }
          kr[i] = sf2 + sn2;
          pr[i] = 0.0f;
      }
    });

    // Zero-layout-tax $NEWLAPACK: column-major "U" == row-major lower L!
    __LAPACK_int n_i = (__LAPACK_int)N;
    __LAPACK_int info = 0;
    char uplo = 'U';
    spotrf_(&uplo, &n_i, L, &n_i, &info);
    if (info != 0) return BM_ERR_RANGE;

    // Zero strictly upper triangle of row-major L and accumulate logdet_half
    double logdet_half = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        logdet_half += log((double)L[(size_t)r * N + r]);
        if (r + 1u < N) {
            memset(L + (size_t)r * N + r + 1u, 0,
                   (size_t)(N - r - 1u) * sizeof(float));
        }
    }

    // Solve K * alpha = y in-place via $NEWLAPACK spotrs_
    memcpy(alpha, Y, (size_t)N * sizeof(float));
    __LAPACK_int nrhs = 1;
    spotrs_(&uplo, &n_i, &nrhs, L, &n_i, alpha, &n_i, &info);
    if (info != 0) return BM_ERR_RANGE;

    double quad = 0.0, an2 = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        quad += (double)Y[i] * (double)alpha[i];
        an2 += (double)alpha[i] * (double)alpha[i];
    }
    st->b_scalar0 = -0.5 * quad - logdet_half - 0.5 * (double)N * GP_VS_LOG_2PI;

    // K^{-1} via $NEWLAPACK spotri_ directly from L (in lower triangle of kinv)
    memcpy(kinv, L, (size_t)N * N * sizeof(float));
    spotri_(&uplo, &n_i, kinv, &n_i, &info);
    if (info != 0) return BM_ERR_RANGE;

    // Mirror lower -> upper of kinv and compute tr(K^{-1})
    double tr_kinv = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        tr_kinv += (double)kinv[(size_t)r * N + r];
        for (uint32_t c = r + 1u; c < N; c++) {
            kinv[(size_t)r * N + c] = kinv[(size_t)c * N + r];
        }
    }
    double g_sn = (double)sn2 * (an2 - tr_kinv);
    double g_sf = quad - (double)N - g_sn;
    grad[0] = (float)g_sf;
    grad[1] = (float)g_sn;

    // G_ij = (alpha_i alpha_j - K^{-1}_ij) * psi_ij, row sums g_row[i]
    double *g_row = st->dsc0;
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t r = r0; r < r1; r++) {
          float ai = alpha[r];
          float *gr = psi + (size_t)r * N;
          const float *kr = kinv + (size_t)r * N;
          double rs = 0.0;
          for (uint32_t c = 0u; c < N; c++) {
              float gij = (r == c) ? 0.0f : (ai * alpha[c] - kr[c]) * gr[c];
              gr[c] = gij;
              rs += (double)gij;
          }
          g_row[r] = rs;
      }
    });

    // H = G * X_s via Accelerate cblas_sgemm -> grad_ell[k] = sum_i x_s[i,k]*(g_row[i]*x_s[i,k] - H[i,k])
    float *h_mat = aux; // [N*D]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D,
                (int)N, 1.0f, psi, (int)N, xs, (int)D, 0.0f, h_mat, (int)D);
    for (uint32_t k = 0u; k < D; k++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double xv = (double)xs[(size_t)i * D + k];
            double hv = (double)h_mat[(size_t)i * D + k];
            acc += xv * (g_row[i] * xv - hv);
        }
        grad[2u + k] = (float)acc;
    }
    return BM_OK;
}

static bm_status run_fit_mps_chol(gp_vs_state *st, BMVsGpCand *cand,
                                  int use_event)
{
    const uint32_t N = st->fit_desc.n, D = st->fit_desc.d;
    const float sf2 =
        st->fit_desc.kernel.signal_std * st->fit_desc.kernel.signal_std;
    const float sn2 =
        st->fit_desc.kernel.noise_std * st->fit_desc.kernel.noise_std;
    // Step 1: MPSGraph builds K + psi + X_s, then MPS Cholesky factors L on GPU!
    @try {
        id<MTLCommandBuffer> raw = [g_gp_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb =
            [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execIn
                                resultsArray:cand.execOut
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.res
                          executionDescriptor:cand.execDesc];
        }
        [st->mps_chol encodeToCommandBuffer:mcb
                               sourceMatrix:st->mps_mK
                               resultMatrix:st->mps_mL
                                     status:st->mps_status_buf];
        bm_status rc = wait_cb_vs(mcb.commandBuffer, use_event);
        if (rc != BM_OK) return rc;
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }

    int32_t mps_st = *(const int32_t *)st->mps_status_buf.contents;
    if (mps_st != 0) return BM_ERR_RANGE;

    float *L = (float *)st->b_out0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    float *alpha = (float *)st->b_out1.contents;
    float *grad = (float *)st->b_out2.contents;
    float *psi = (float *)st->b_aux0.contents;
    const float *xs = (const float *)st->b_aux1.contents;
    float *kinv = (float *)st->b_aux3.contents;
    (void)sf2;

    double logdet_half = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        logdet_half += log((double)L[(size_t)r * N + r]);
        if (r + 1u < N) {
            memset(L + (size_t)r * N + r + 1u, 0,
                   (size_t)(N - r - 1u) * sizeof(float));
        }
    }
    __LAPACK_int n_i = (__LAPACK_int)N, nrhs = 1, info = 0;
    char uplo = 'U';
    memcpy(alpha, Y, (size_t)N * sizeof(float));
    spotrs_(&uplo, &n_i, &nrhs, L, &n_i, alpha, &n_i, &info);
    if (info != 0) return BM_ERR_RANGE;

    memcpy(kinv, L, (size_t)N * N * sizeof(float));
    spotri_(&uplo, &n_i, kinv, &n_i, &info);
    if (info != 0) return BM_ERR_RANGE;

    double quad = 0.0, an2 = 0.0, tr_kinv = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        quad += (double)Y[r] * (double)alpha[r];
        an2 += (double)alpha[r] * (double)alpha[r];
        tr_kinv += (double)kinv[(size_t)r * N + r];
        for (uint32_t c = r + 1u; c < N; c++) {
            kinv[(size_t)r * N + c] = kinv[(size_t)c * N + r];
        }
    }
    st->b_scalar0 = -0.5 * quad - logdet_half - 0.5 * (double)N * GP_VS_LOG_2PI;
    double g_sn = (double)sn2 * (an2 - tr_kinv);
    grad[0] = (float)(quad - (double)N - g_sn);
    grad[1] = (float)g_sn;

    double *g_row = st->dsc0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t r = r0; r < r1; r++) {
          float ai = alpha[r];
          float *gr = psi + (size_t)r * N;
          const float *kr = kinv + (size_t)r * N;
          double rs = 0.0;
          for (uint32_t c = 0u; c < N; c++) {
              float gij = (r == c) ? 0.0f : (ai * alpha[c] - kr[c]) * gr[c];
              gr[c] = gij;
              rs += (double)gij;
          }
          g_row[r] = rs;
      }
    });
    float *h_mat = st->sc4;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D,
                (int)N, 1.0f, psi, (int)N, xs, (int)D, 0.0f, h_mat, (int)D);
    for (uint32_t k = 0u; k < D; k++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double xv = (double)xs[(size_t)i * D + k];
            double hv = (double)h_mat[(size_t)i * D + k];
            acc += xv * (g_row[i] * xv - hv);
        }
        grad[2u + k] = (float)acc;
    }
    return BM_OK;
}

static void build_fit_mps_cands(gp_vs_state *st,
                                NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->fit_desc.n, D = st->fit_desc.d;
    const float sf2 =
        st->fit_desc.kernel.signal_std * st->fit_desc.kernel.signal_std;
    const float sn2 =
        st->fit_desc.kernel.noise_std * st->fit_desc.kernel.noise_std;
    // Buffers for MPSGraph K+psi+Xs & MPS Cholesky/TRSM/LAUUM
    st->b_tile_x = new_shared_buf((size_t)N * N * sizeof(float)); // K_in
    st->b_aux0 = new_shared_buf((size_t)N * N * sizeof(float));   // psi
    st->b_aux1 = new_shared_buf((size_t)N * D * sizeof(float));   // X_s
    st->b_aux2 = new_shared_buf((size_t)N * N * sizeof(float));   // I -> L^{-1}
    st->b_aux3 = new_shared_buf((size_t)N * N * sizeof(float));   // K^{-1}
    st->mps_status_buf = new_shared_buf(64u);

    // Pre-build diag mask [N, N] with sn2 on diagonal
    id<MTLBuffer> eye_buf = new_shared_buf((size_t)N * N * sizeof(float));
    memset(eye_buf.contents, 0, (size_t)N * N * sizeof(float));
    for (uint32_t i = 0u; i < N; i++) {
        ((float *)eye_buf.contents)[(size_t)i * N + i] = sn2;
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *px = [g placeholderWithShape:@[ @(N), @(D) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"X"];
    MPSGraphTensor *pls = [g placeholderWithShape:@[ @1, @(D) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"ls"];
    MPSGraphTensor *peye = [g placeholderWithShape:@[ @(N), @(N) ]
                                          dataType:MPSDataTypeFloat32
                                              name:@"eye"];
    MPSGraphTensor *xs = [g divisionWithPrimaryTensor:px
                                      secondaryTensor:pls
                                                 name:nil];
    MPSGraphTensor *nx = [g reductionSumWithTensor:[g squareWithTensor:xs
                                                                  name:nil]
                                              axis:-1
                                              name:nil];
    MPSGraphTensor *nx_t = [g transposeTensor:nx
                                    dimension:0
                                withDimension:1
                                         name:nil];
    MPSGraphTensor *xs_t = [g transposeTensor:xs
                                    dimension:0
                                withDimension:1
                                         name:nil];
    MPSGraphTensor *dot = [g matrixMultiplicationWithPrimaryTensor:xs
                                                   secondaryTensor:xs_t
                                                              name:nil];
    MPSGraphTensor *r2 = [g maximumWithPrimaryTensor:
                                [g subtractionWithPrimaryTensor:
                                       [g additionWithPrimaryTensor:nx
                                                    secondaryTensor:nx_t
                                                               name:nil]
                                                secondaryTensor:
                                                    [g multiplicationWithPrimaryTensor:mpsg_f32(g, 2.0f)
                                                                       secondaryTensor:dot
                                                                                  name:nil]
                                                           name:nil]
                                     secondaryTensor:mpsg_f32(g, 0.0f)
                                                name:nil];
    MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:mpsg_f32(g, (float)GP_VS_SQRT5)
                                           secondaryTensor:[g squareRootWithTensor:r2
                                                                              name:nil]
                                                      name:nil];
    MPSGraphTensor *ex = [g exponentWithTensor:[g negativeWithTensor:u name:nil]
                                          name:nil];
    MPSGraphTensor *poly = [g additionWithPrimaryTensor:
                                  [g additionWithPrimaryTensor:mpsg_f32(g, 1.0f)
                                               secondaryTensor:u
                                                          name:nil]
                                        secondaryTensor:
                                            [g multiplicationWithPrimaryTensor:mpsg_f32(g, 1.0f / 3.0f)
                                                               secondaryTensor:[g squareWithTensor:u name:nil]
                                                                          name:nil]
                                                   name:nil];
    MPSGraphTensor *k_mat = [g additionWithPrimaryTensor:
                                   [g multiplicationWithPrimaryTensor:mpsg_f32(g, sf2)
                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:poly
                                                                                         secondaryTensor:ex
                                                                                                    name:nil]
                                                                 name:nil]
                                         secondaryTensor:peye
                                                    name:nil];
    MPSGraphTensor *psi_t =
        [g multiplicationWithPrimaryTensor:mpsg_f32(g, sf2 * (5.0f / 3.0f))
                           secondaryTensor:[g multiplicationWithPrimaryTensor:
                                                  [g additionWithPrimaryTensor:mpsg_f32(g, 1.0f)
                                                               secondaryTensor:u
                                                                          name:nil]
                                                              secondaryTensor:ex
                                                                         name:nil]
                                      name:nil];

    MPSGraphTensorData *dx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                shape:@[ @(N), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dls =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                shape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *deye =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:eye_buf
                                                shape:@[ @(N), @(N) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dk =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_x
                                                shape:@[ @(N), @(N) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dpsi =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux0
                                                shape:@[ @(N), @(N) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dxs =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux1
                                                shape:@[ @(N), @(D) ]
                                             dataType:MPSDataTypeFloat32];

    MPSMatrixDescriptor *mdNN =
        [MPSMatrixDescriptor matrixDescriptorWithRows:N
                                              columns:N
                                             rowBytes:(NSUInteger)N * 4u
                                             dataType:MPSDataTypeFloat32];
    st->mps_mK = [[MPSMatrix alloc] initWithBuffer:st->b_tile_x descriptor:mdNN];
    st->mps_mL = [[MPSMatrix alloc] initWithBuffer:st->b_out0 descriptor:mdNN];
    st->mps_chol = [[MPSMatrixDecompositionCholesky alloc]
        initWithDevice:g_gp_vs_dev
                 lower:YES
                 order:N];
    add_mpsg_variants(cands, @"mps.chol", GP_CAND_MPS_CHOL, 0u, g,
                      @{px : dx, pls : dls, peye : deye},
                      @{k_mat : dk, psi_t : dpsi, xs : dxs}, @[ eye_buf ]);
}

// ---------------------------------------------------------------------------
// Case 4: gp.hetero.sgpr_fit.f32 Baselines (Tiled Accelerate + Tiled MPSGraph)
// ---------------------------------------------------------------------------

static bm_status sgpr_finalize_m_cpu(const float *Z, const float *ls,
                                     uint32_t M, uint32_t D, float sf2,
                                     float jitter, float *Lm, float *Lm_inv_t)
{
    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    for (uint32_t i = 0u; i < M; i++) {
        Lm[(size_t)i * M + i] = sf2 + jitter;
        for (uint32_t j = i + 1u; j < M; j++) {
            float r2 = 0.0f;
            for (uint32_t k = 0u; k < D; k++) {
                float d = (Z[(size_t)i * D + k] - Z[(size_t)j * D + k]) *
                          inv_ls[k];
                r2 = fmaf(d, d, r2);
            }
            float u = (float)GP_VS_SQRT5 * sqrtf(r2);
            float kv = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u) * expf(-u);
            Lm[(size_t)i * M + j] = kv;
            Lm[(size_t)j * M + i] = kv;
        }
    }
    __LAPACK_int m_i = (__LAPACK_int)M, info = 0;
    char uplo = 'U';
    spotrf_(&uplo, &m_i, Lm, &m_i, &info);
    if (info != 0) return BM_ERR_RANGE;
    for (uint32_t r = 0u; r < M; r++) {
        if (r + 1u < M) {
            memset(Lm + (size_t)r * M + r + 1u, 0,
                   (size_t)(M - r - 1u) * sizeof(float));
        }
    }
    memset(Lm_inv_t, 0, (size_t)M * M * sizeof(float));
    for (uint32_t i = 0u; i < M; i++) Lm_inv_t[(size_t)i * M + i] = 1.0f;
    // Solve X * L_m^T = I -> X = L_m^{-T} (row-major Right, Lower, Trans)
    cblas_strsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                CblasNonUnit, (int)M, (int)M, 1.0f, Lm, (int)M, Lm_inv_t,
                (int)M);
    return BM_OK;
}

static bm_status sgpr_finish_la_cpu(uint32_t N, uint32_t M, float sf2,
                                    float sn2, const float *Lm,
                                    const double *a_acc, const double *c_acc,
                                    double yd, double tr_q, float *La,
                                    float *alpha_m, double *elbo_out)
{
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = r; c < M; c++) {
            double v = 0.5 * (a_acc[(size_t)r * M + c] +
                              a_acc[(size_t)c * M + r]);
            if (r == c) v += 1.0;
            La[(size_t)r * M + c] = (float)v;
            La[(size_t)c * M + r] = (float)v;
        }
    }
    __LAPACK_int m_i = (__LAPACK_int)M, info = 0;
    char uplo = 'U';
    spotrf_(&uplo, &m_i, La, &m_i, &info);
    if (info != 0) return BM_ERR_RANGE;
    double logdet_la = 0.0;
    for (uint32_t r = 0u; r < M; r++) {
        logdet_la += log((double)La[(size_t)r * M + r]);
        if (r + 1u < M) {
            memset(La + (size_t)r * M + r + 1u, 0,
                   (size_t)(M - r - 1u) * sizeof(float));
        }
    }
    for (uint32_t i = 0u; i < M; i++) alpha_m[i] = (float)c_acc[i];
    cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                CblasNonUnit, (int)M, 1, 1.0f, La, (int)M, alpha_m, 1);
    double beta2 = 0.0;
    for (uint32_t i = 0u; i < M; i++) {
        beta2 += (double)alpha_m[i] * (double)alpha_m[i];
    }
    cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                (int)M, 1, 1.0f, La, (int)M, alpha_m, 1);
    cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                (int)M, 1, 1.0f, Lm, (int)M, alpha_m, 1);
    double tr_diff = (double)N * (double)sf2 - tr_q;
    if (tr_diff < 0.0) tr_diff = 0.0;
    double trace_pen = 0.5 * tr_diff / (double)sn2;
    double logdet_half = 0.5 * (double)N * log((double)sn2) + logdet_la;
    *elbo_out = -0.5 * (double)N * GP_VS_LOG_2PI - logdet_half -
                0.5 * (yd - beta2) - trace_pen;
    return BM_OK;
}

static bm_status run_sgpr_accel(gp_vs_state *st)
{
    const uint32_t N = st->sgpr_desc.n, M = st->sgpr_desc.m,
                   D = st->sgpr_desc.d;
    const float sf2 =
        st->sgpr_desc.kernel.signal_std * st->sgpr_desc.kernel.signal_std;
    const float sn2 =
        st->sgpr_desc.kernel.noise_std * st->sgpr_desc.kernel.noise_std;
    const float inv_sn = 1.0f / st->sgpr_desc.kernel.noise_std;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    const float *Z = (const float *)st->b_in2.contents;
    const float *ls = (const float *)st->b_in3.contents;
    float *Lm = (float *)st->b_out0.contents;
    float *La = (float *)st->b_out1.contents;
    float *am = (float *)st->b_out2.contents;

    float *lm_inv_t = st->sc0; // [M*M]
    float *zs = st->sc1;       // [M*D]
    float *nz = st->sc2;       // [M]
    bm_status rc = sgpr_finalize_m_cpu(Z, ls, M, D, sf2, st->sgpr_desc.jitter,
                                       Lm, lm_inv_t);
    if (rc != BM_OK) return rc;

    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    for (uint32_t i = 0u; i < M; i++) {
        float n2 = 0.0f;
        for (uint32_t j = 0u; j < D; j++) {
            float s = Z[(size_t)i * D + j] * inv_ls[j];
            zs[(size_t)i * D + j] = s;
            n2 = fmaf(s, s, n2);
        }
        nz[i] = n2;
    }

    const uint32_t BN = 1024u;
    // Per-worker scratch in sc3: (BN*D + BN + 2*BN*M + M*M) floats per part
    const size_t w_stride =
        (size_t)BN * D + BN + 2u * (size_t)BN * M + (size_t)M * M;
    float *w_base = st->sc3;
    // Per-worker double accumulators in dsc0: (M*M + M + 2) doubles per part
    const size_t d_stride = (size_t)M * M + M + 2u;
    double *d_base = st->dsc0;
    const float *inv_ls_p = inv_ls;

    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / parts);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
      float *w = w_base + t * w_stride;
      float *xt = w;
      float *nxt = xt + (size_t)BN * D;
      float *kt = nxt + BN;
      float *bt = kt + (size_t)BN * M;
      float *at = bt + (size_t)BN * M;
      double *da = d_base + t * d_stride;
      double *dc = da + (size_t)M * M;
      double *dscal = dc + M;
      memset(da, 0, ((size_t)M * M + M + 2u) * sizeof(double));
      double yd_l = 0.0, trq_l = 0.0;

      for (uint32_t i0 = r0; i0 < r1; i0 += BN) {
          uint32_t nb = (i0 + BN < r1) ? BN : (r1 - i0);
          for (uint32_t i = 0u; i < nb; i++) {
              float n2 = 0.0f;
              const float *xr = X + (size_t)(i0 + i) * D;
              float *dr = xt + (size_t)i * D;
              for (uint32_t j = 0u; j < D; j++) {
                  float s = xr[j] * inv_ls_p[j];
                  dr[j] = s;
                  n2 = fmaf(s, s, n2);
              }
              nxt[i] = n2;
              double yv = (double)Y[i0 + i];
              yd_l += (yv * yv) / (double)sn2;
          }
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nb, (int)M,
                      (int)D, -2.0f, xt, (int)D, zs, (int)D, 0.0f, kt, (int)M);
          int cnt = (int)(nb * M);
          for (uint32_t i = 0u; i < nb; i++) {
              float nxi = nxt[i];
              float *kr = kt + (size_t)i * M;
              for (uint32_t j = 0u; j < M; j++) {
                  float r2 = kr[j] + nxi + nz[j];
                  kr[j] = r2 > 0.0f ? r2 : 0.0f;
              }
          }
          vvsqrtf(bt, kt, &cnt);
          for (int idx = 0; idx < cnt; idx++) {
              float u = (float)GP_VS_SQRT5 * bt[idx];
              bt[idx] = -u;
              kt[idx] = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u);
          }
          vvexpf(bt, bt, &cnt);
          for (int idx = 0; idx < cnt; idx++) kt[idx] *= bt[idx];
          // B_tile = inv_sn * K_tile * L_m^{-T}
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nb,
                      (int)M, (int)M, inv_sn, kt, (int)M, lm_inv_t, (int)M,
                      0.0f, bt, (int)M);
          // Accumulate tr(Q) = sn2 * ||B_tile||_F^2 and c_acc += B_tile^T * (y * inv_sn)
          double b2 = 0.0;
          for (int idx = 0; idx < cnt; idx++) {
              double bv = (double)bt[idx];
              b2 += bv * bv;
          }
          trq_l += (double)sn2 * b2;
          // Reuse nxt[0..nb-1] for y_sc
          for (uint32_t i = 0u; i < nb; i++) nxt[i] = Y[i0 + i] * inv_sn;
          cblas_sgemv(CblasRowMajor, CblasTrans, (int)nb, (int)M, 1.0f, bt,
                      (int)M, nxt, 1, 0.0f, kt, 1);
          for (uint32_t j = 0u; j < M; j++) dc[j] += (double)kt[j];
          // A_tile = B_tile^T * B_tile
          cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)M, (int)M,
                      (int)nb, 1.0f, bt, (int)M, bt, (int)M, 0.0f, at, (int)M);
          for (size_t idx = 0u; idx < (size_t)M * M; idx++) {
              da[idx] += (double)at[idx];
          }
      }
      dscal[0] = yd_l;
      dscal[1] = trq_l;
    });

    double *a_tot = st->dsc1;
    double *c_tot = a_tot + (size_t)M * M;
    memset(a_tot, 0, ((size_t)M * M + M) * sizeof(double));
    double yd = 0.0, tr_q = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        const double *da = d_base + t * d_stride;
        const double *dc = da + (size_t)M * M;
        for (size_t idx = 0u; idx < (size_t)M * M; idx++) a_tot[idx] += da[idx];
        for (uint32_t j = 0u; j < M; j++) c_tot[j] += dc[j];
        yd += dc[M + 0u];
        tr_q += dc[M + 1u];
    }
    return sgpr_finish_la_cpu(N, M, sf2, sn2, Lm, a_tot, c_tot, yd, tr_q, La,
                              am, &st->b_scalar0);
}

static bm_status run_sgpr_mpsg_tiled(gp_vs_state *st, BMVsGpCand *cand,
                                     int use_event)
{
    const uint32_t N = st->sgpr_desc.n, M = st->sgpr_desc.m,
                   D = st->sgpr_desc.d;
    const float sf2 =
        st->sgpr_desc.kernel.signal_std * st->sgpr_desc.kernel.signal_std;
    const float sn2 =
        st->sgpr_desc.kernel.noise_std * st->sgpr_desc.kernel.noise_std;
    const uint32_t BN = cand.tileBN;
    const float *X = (const float *)st->b_in0.contents;
    const float *Y = (const float *)st->b_in1.contents;
    const float *Z = (const float *)st->b_in2.contents;
    const float *ls = (const float *)st->b_in3.contents;
    float *Lm = (float *)st->b_out0.contents;
    float *La = (float *)st->b_out1.contents;
    float *am = (float *)st->b_out2.contents;

    bm_status rc = sgpr_finalize_m_cpu(Z, ls, M, D, sf2, st->sgpr_desc.jitter,
                                       Lm, (float *)st->b_aux0.contents);
    if (rc != BM_OK) return rc;

    double *a_tot = st->dsc1;
    double *c_tot = a_tot + (size_t)M * M;
    memset(a_tot, 0, ((size_t)M * M + M) * sizeof(double));
    double yd = 0.0, tr_q = 0.0;

    float *tx = (float *)st->b_tile_x.contents;
    float *ty = (float *)st->b_tile_y.contents;
    const float *to_a = (const float *)st->b_tile_o0.contents;
    const float *to_c = (const float *)st->b_tile_o1.contents;
    const float *to_s = (const float *)st->b_tile_o2.contents;

    for (uint32_t r0 = 0u; r0 < N; r0 += BN) {
        uint32_t cur = (r0 + BN < N) ? BN : (N - r0);
        memcpy(tx, X + (size_t)r0 * D, (size_t)cur * D * sizeof(float));
        memcpy(ty, Y + r0, (size_t)cur * sizeof(float));
        for (uint32_t i = 0u; i < cur; i++) {
            double yv = (double)Y[r0 + i];
            yd += (yv * yv) / (double)sn2;
        }
        if (cur < BN) {
            // Pad unused rows with distant points + 0 y so they contribute 0
            for (uint32_t i = cur; i < BN; i++) {
                for (uint32_t j = 0u; j < D; j++) {
                    tx[(size_t)i * D + j] = 1e6f;
                }
                ty[i] = 0.0f;
            }
        }
        rc = run_mpsg_once(cand, use_event);
        if (rc != BM_OK) return rc;
        for (size_t idx = 0u; idx < (size_t)M * M; idx++) {
            a_tot[idx] += (double)to_a[idx];
        }
        for (uint32_t j = 0u; j < M; j++) c_tot[j] += (double)to_c[j];
        tr_q += (double)sn2 * (double)to_s[0];
    }
    return sgpr_finish_la_cpu(N, M, sf2, sn2, Lm, a_tot, c_tot, yd, tr_q, La,
                              am, &st->b_scalar0);
}

static void build_sgpr_mpsg_cands(gp_vs_state *st,
                                  NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->sgpr_desc.n, M = st->sgpr_desc.m,
                   D = st->sgpr_desc.d;
    const float sf2 =
        st->sgpr_desc.kernel.signal_std * st->sgpr_desc.kernel.signal_std;
    const float inv_sn = 1.0f / st->sgpr_desc.kernel.noise_std;
    uint32_t BN = 8192u;
    if (BN > N) BN = N;
    st->b_aux0 = new_shared_buf((size_t)M * M * sizeof(float)); // L_m^{-T}
    st->b_tile_x = new_shared_buf((size_t)BN * D * sizeof(float));
    st->b_tile_y = new_shared_buf((size_t)BN * sizeof(float));
    st->b_tile_o0 = new_shared_buf((size_t)M * M * sizeof(float));
    st->b_tile_o1 = new_shared_buf((size_t)M * sizeof(float));
    st->b_tile_o2 = new_shared_buf(64u);

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *ptx = [g placeholderWithShape:@[ @(BN), @(D) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"Xt"];
    MPSGraphTensor *pty = [g placeholderWithShape:@[ @(BN), @1 ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"Yt"];
    MPSGraphTensor *pz = [g placeholderWithShape:@[ @(M), @(D) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"Z"];
    MPSGraphTensor *pls = [g placeholderWithShape:@[ @1, @(D) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"ls"];
    MPSGraphTensor *plmit = [g placeholderWithShape:@[ @(M), @(M) ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"Lmit"];
    MPSGraphTensor *k = mpsg_matern52_block(g, ptx, pz, pls, sf2);
    MPSGraphTensor *b =
        [g multiplicationWithPrimaryTensor:mpsg_f32(g, inv_sn)
                           secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:k
                                                                    secondaryTensor:plmit
                                                                               name:nil]
                                      name:nil]; // [BN, M]
    MPSGraphTensor *b_t = [g transposeTensor:b
                                   dimension:0
                               withDimension:1
                                        name:nil];
    MPSGraphTensor *a_tile = [g matrixMultiplicationWithPrimaryTensor:b_t
                                                      secondaryTensor:b
                                                                 name:nil];
    MPSGraphTensor *y_sc = [g multiplicationWithPrimaryTensor:mpsg_f32(g, inv_sn)
                                              secondaryTensor:pty
                                                         name:nil];
    MPSGraphTensor *c_tile = [g matrixMultiplicationWithPrimaryTensor:b_t
                                                      secondaryTensor:y_sc
                                                                 name:nil];
    MPSGraphTensor *b2_sum = [g reductionSumWithTensor:[g squareWithTensor:b
                                                                      name:nil]
                                                  axes:@[ @0, @1 ]
                                                  name:nil];

    MPSGraphTensorData *dtx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_x
                                                shape:@[ @(BN), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dty =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_y
                                                shape:@[ @(BN), @1 ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dz =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                shape:@[ @(M), @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dls =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3
                                                shape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dlmit =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux0
                                                shape:@[ @(M), @(M) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *da =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_o0
                                                shape:@[ @(M), @(M) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dc =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_o1
                                                shape:@[ @(M), @1 ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *ds =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_o2
                                                shape:@[ @1, @1 ]
                                             dataType:MPSDataTypeFloat32];
    add_mpsg_variants(
        cands, @"mpsg.tiled", GP_CAND_MPSGRAPH_TILED, BN, g,
        @{ptx : dtx, pty : dty, pz : dz, pls : dls, plmit : dlmit},
        @{a_tile : da, c_tile : dc, b2_sum : ds}, @[]);
}

// ---------------------------------------------------------------------------
// Case 5: gpu.gp.cg_solve.f32 Baselines (Accelerate Tiled PCG + MPSGraph PCG)
// ---------------------------------------------------------------------------

static bm_status run_cg_pcg_core(gp_vs_state *st, BMVsGpCand *mps_cand,
                                 int use_event)
{
    const uint32_t N = st->cg_desc.n, D = st->cg_desc.d, R = st->cg_desc.r;
    const uint32_t rank_req = st->cg_desc.precond_rank;
    const uint32_t max_it = st->cg_desc.max_iters;
    const double tol = (double)st->cg_desc.tol;
    const float sf2 =
        st->cg_desc.kernel.signal_std * st->cg_desc.kernel.signal_std;
    const float sn2 =
        st->cg_desc.kernel.noise_std * st->cg_desc.kernel.noise_std;
    const float inv_sn2 = 1.0f / sn2;

    const float *X = (const float *)st->b_in0.contents;
    const float *ls = (const float *)st->b_in1.contents;
    const float *B = (const float *)st->b_in2.contents;
    float *Sol = (float *)st->b_out0.contents;

    // Pre-allocated scratch layout for PCG:
    // sc0: xs[N*D], sc1: nx[N] + residual/dir/z/ap [4*N*R], sc2: tile_bufs,
    // sc3: U[N*rank] + L_cap[rank*rank] + diag[N] + tmp[rank*R]
    float *xs = st->sc0;
    float *nx = st->sc1;
    const size_t nr = (size_t)N * R;
    float *r_vec = nx + N;
    float *z_vec = r_vec + nr;
    float *p_vec = z_vec + nr;
    float *ap_vec = p_vec + nr;

    float inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0f / ls[j];
    for (uint32_t i = 0u; i < N; i++) {
        float n2 = 0.0f;
        for (uint32_t j = 0u; j < D; j++) {
            float s = X[(size_t)i * D + j] * inv_ls[j];
            xs[(size_t)i * D + j] = s;
            n2 = fmaf(s, s, n2);
        }
        nx[i] = n2;
    }

    // Build pivoted-Cholesky low-rank preconditioner K ~ U U^T (rank <= rank_req)
    uint32_t eff_rank = 0u;
    float *U = st->sc3;
    float *L_cap = U + (size_t)N * (rank_req > 0u ? rank_req : 1u);
    float *diag = L_cap + (size_t)(rank_req > 0u ? rank_req : 1u) *
                              (rank_req > 0u ? rank_req : 1u);
    float *tmp_k = diag + N;
    if (rank_req > 0u) {
        for (uint32_t i = 0u; i < N; i++) diag[i] = sf2;
        for (uint32_t m = 0u; m < rank_req; m++) {
            uint32_t piv = 0u;
            float best = -1.0f;
            for (uint32_t i = 0u; i < N; i++) {
                if (diag[i] > best) {
                    best = diag[i];
                    piv = i;
                }
            }
            if (!(best > 1e-6f * sf2)) break;
            float inv_s = 1.0f / sqrtf(best);
            const float *xp = xs + (size_t)piv * D;
            float *um = U + (size_t)m * N;
            for (uint32_t i = 0u; i < N; i++) {
                const float *xi = xs + (size_t)i * D;
                float r2 = 0.0f;
                for (uint32_t k = 0u; k < D; k++) {
                    float d = xi[k] - xp[k];
                    r2 = fmaf(d, d, r2);
                }
                float u = (float)GP_VS_SQRT5 * sqrtf(r2);
                float kv = sf2 * (1.0f + u + (1.0f / 3.0f) * u * u) * expf(-u);
                float dot_u = 0.0f;
                for (uint32_t p = 0u; p < m; p++) {
                    dot_u = fmaf(U[(size_t)p * N + i], U[(size_t)p * N + piv],
                                 dot_u);
                }
                float val = (kv - dot_u) * inv_s;
                um[i] = val;
                float dnew = diag[i] - val * val;
                diag[i] = dnew > 0.0f ? dnew : 0.0f;
            }
            eff_rank = m + 1u;
        }
        if (eff_rank > 0u) {
            // Capacitance M = I + sn^{-2} * U * U^T  (U is [eff_rank x N])
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)eff_rank,
                        (int)eff_rank, (int)N, inv_sn2, U, (int)N, U, (int)N,
                        0.0f, L_cap, (int)eff_rank);
            for (uint32_t m = 0u; m < eff_rank; m++) {
                L_cap[(size_t)m * eff_rank + m] += 1.0f;
            }
            __LAPACK_int er = (__LAPACK_int)eff_rank, info = 0;
            char uplo = 'U';
            spotrf_(&uplo, &er, L_cap, &er, &info);
            if (info != 0) eff_rank = 0u;
        }
    }

    // Helper block: z = P^{-1} r = sn^{-2} r - sn^{-4} U^T M^{-1} (U r)
    void (^apply_precond)(const float *, float *) = ^(const float *r_in,
                                                      float *z_out) {
      for (size_t i = 0u; i < nr; i++) z_out[i] = inv_sn2 * r_in[i];
      if (eff_rank == 0u) return;
      // tmp_k[eff_rank, R] = U[eff_rank, N] * r_in[N, R]
      cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)eff_rank,
                  (int)R, (int)N, 1.0f, U, (int)N, r_in, (int)R, 0.0f, tmp_k,
                  (int)R);
      cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                  CblasNonUnit, (int)eff_rank, (int)R, 1.0f, L_cap,
                  (int)eff_rank, tmp_k, (int)R);
      cblas_strsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans,
                  CblasNonUnit, (int)eff_rank, (int)R, 1.0f, L_cap,
                  (int)eff_rank, tmp_k, (int)R);
      // z_out -= sn^{-4} * U^T * tmp_k
      cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)N, (int)R,
                  (int)eff_rank, -(inv_sn2 * inv_sn2), U, (int)N, tmp_k, (int)R,
                  1.0f, z_out, (int)R);
    };

    memset(Sol, 0, nr * sizeof(float));
    memcpy(r_vec, B, nr * sizeof(float));
    double b_norm[BM_GP_MAX_MVM_RHS], rz[BM_GP_MAX_MVM_RHS];
    for (uint32_t c = 0u; c < R; c++) {
        double bn2 = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double bv = (double)B[(size_t)i * R + c];
            bn2 += bv * bv;
        }
        b_norm[c] = sqrt(bn2);
    }
    apply_precond(r_vec, z_vec);
    memcpy(p_vec, z_vec, nr * sizeof(float));
    for (uint32_t c = 0u; c < R; c++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            s += (double)r_vec[(size_t)i * R + c] *
                 (double)z_vec[(size_t)i * R + c];
        }
        rz[c] = s;
    }

    uint32_t it_done = 0u;
    for (uint32_t it = 0u; it < max_it; it++) {
        it_done = it + 1u;
        bm_status rc = BM_OK;
        if (mps_cand != nil) {
            // Run MPSGraph MVM on p_vec -> ap_vec
            memcpy(st->b_aux0.contents, p_vec, nr * sizeof(float));
            if (mps_cand.kind == GP_CAND_MPSGRAPH) {
                rc = run_mpsg_once(mps_cand, use_event);
                if (rc == BM_OK) {
                    memcpy(ap_vec, st->b_aux1.contents, nr * sizeof(float));
                }
            } else {
                const uint32_t BN = mps_cand.tileBN;
                float *tx = (float *)st->b_tile_x.contents;
                const float *to = (const float *)st->b_tile_o0.contents;
                for (uint32_t r0 = 0u; r0 < N; r0 += BN) {
                    uint32_t cur = (r0 + BN < N) ? BN : (N - r0);
                    memcpy(tx, X + (size_t)r0 * D,
                           (size_t)cur * D * sizeof(float));
                    if (cur < BN) {
                        memset(tx + (size_t)cur * D, 0,
                               (size_t)(BN - cur) * D * sizeof(float));
                    }
                    rc = run_mpsg_once(mps_cand, use_event);
                    if (rc != BM_OK) break;
                    for (uint32_t i = 0u; i < cur; i++) {
                        const float *pi = p_vec + (size_t)(r0 + i) * R;
                        const float *ti = to + (size_t)i * R;
                        float *api = ap_vec + (size_t)(r0 + i) * R;
                        for (uint32_t c = 0u; c < R; c++) {
                            api[c] = ti[c] + sn2 * pi[c];
                        }
                    }
                }
            }
        } else {
            rc = run_mvm_accel_core(X, ls, p_vec, ap_vec, N, D, R, sf2, sn2, xs,
                                    nx, st->sc2);
        }
        if (rc != BM_OK) return rc;

        double max_rel = 0.0;
        for (uint32_t c = 0u; c < R; c++) {
            double pap = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                pap += (double)p_vec[(size_t)i * R + c] *
                       (double)ap_vec[(size_t)i * R + c];
            }
            if (!(pap > 0.0)) continue;
            float a = (float)(rz[c] / pap);
            double rn2 = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                size_t idx = (size_t)i * R + c;
                Sol[idx] += a * p_vec[idx];
                float nr_v = r_vec[idx] - a * ap_vec[idx];
                r_vec[idx] = nr_v;
                rn2 += (double)nr_v * (double)nr_v;
            }
            double rel = (b_norm[c] > 0.0) ? (sqrt(rn2) / b_norm[c]) : sqrt(rn2);
            if (rel > max_rel) max_rel = rel;
        }
        if (max_rel <= tol) break;

        apply_precond(r_vec, z_vec);
        for (uint32_t c = 0u; c < R; c++) {
            double rz_new = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                rz_new += (double)r_vec[(size_t)i * R + c] *
                          (double)z_vec[(size_t)i * R + c];
            }
            float beta = (rz[c] > 0.0) ? (float)(rz_new / rz[c]) : 0.0f;
            rz[c] = rz_new;
            for (uint32_t i = 0u; i < N; i++) {
                size_t idx = (size_t)i * R + c;
                p_vec[idx] = z_vec[idx] + beta * p_vec[idx];
            }
        }
    }
    st->b_iters = it_done;
    return BM_OK;
}

static void build_cg_mpsg_cands(gp_vs_state *st,
                                NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->cg_desc.n, D = st->cg_desc.d, R = st->cg_desc.r;
    const float sf2 =
        st->cg_desc.kernel.signal_std * st->cg_desc.kernel.signal_std;
    const float sn2 =
        st->cg_desc.kernel.noise_std * st->cg_desc.kernel.noise_std;
    st->b_aux0 = new_shared_buf((size_t)N * R * sizeof(float)); // p_vec
    st->b_aux1 = new_shared_buf((size_t)N * R * sizeof(float)); // ap_vec

    if (N <= 8192u) {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *px = [g placeholderWithShape:@[ @(N), @(D) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"X"];
        MPSGraphTensor *pls = [g placeholderWithShape:@[ @1, @(D) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"ls"];
        MPSGraphTensor *pp = [g placeholderWithShape:@[ @(N), @(R) ]
                                            dataType:MPSDataTypeFloat32
                                                name:@"P"];
        MPSGraphTensor *k = mpsg_matern52_block(g, px, px, pls, sf2);
        MPSGraphTensor *kv = [g matrixMultiplicationWithPrimaryTensor:k
                                                      secondaryTensor:pp
                                                                 name:nil];
        MPSGraphTensor *out = [g additionWithPrimaryTensor:kv
                                           secondaryTensor:
                                               [g multiplicationWithPrimaryTensor:mpsg_f32(g, sn2)
                                                                  secondaryTensor:pp
                                                                             name:nil]
                                                      name:nil];
        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                    shape:@[ @(N), @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dls =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                    shape:@[ @1, @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dp =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux0
                                                    shape:@[ @(N), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dap =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux1
                                                    shape:@[ @(N), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.pcg", GP_CAND_MPSGRAPH, 0u, g,
                          @{px : dx, pls : dls, pp : dp}, @{out : dap}, @[]);
    } else {
        uint32_t BN = 1024u;
        st->b_tile_x = new_shared_buf((size_t)BN * D * sizeof(float));
        st->b_tile_o0 = new_shared_buf((size_t)BN * R * sizeof(float));
        MPSGraph *gt = [MPSGraph new];
        MPSGraphTensor *ptx = [gt placeholderWithShape:@[ @(BN), @(D) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"Xt"];
        MPSGraphTensor *px = [gt placeholderWithShape:@[ @(N), @(D) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"X"];
        MPSGraphTensor *pls = [gt placeholderWithShape:@[ @1, @(D) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"ls"];
        MPSGraphTensor *pp = [gt placeholderWithShape:@[ @(N), @(R) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"P"];
        MPSGraphTensor *k = mpsg_matern52_block(gt, ptx, px, pls, sf2);
        MPSGraphTensor *kv = [gt matrixMultiplicationWithPrimaryTensor:k
                                                       secondaryTensor:pp
                                                                  name:nil];
        MPSGraphTensorData *dtx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_x
                                                    shape:@[ @(BN), @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                    shape:@[ @(N), @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dls =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                    shape:@[ @1, @(D) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dp =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_aux0
                                                    shape:@[ @(N), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dto =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tile_o0
                                                    shape:@[ @(BN), @(R) ]
                                                 dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.tiled.pcg", GP_CAND_MPSG_PCG, BN, gt,
                          @{ptx : dtx, px : dx, pls : dls, pp : dp},
                          @{kv : dto}, @[]);
    }
}

// ---------------------------------------------------------------------------
// Case 6: gp.hetero.acq_ei.f32 Baselines (LogEI for q==1, qEI for q>1)
// ---------------------------------------------------------------------------

static bm_status run_acq_accel(gp_vs_state *st)
{
    const uint32_t N = st->acq_desc.n_cand, Q = st->acq_desc.q;
    const float best_y = st->acq_desc.f_best;
    const float *mu = (const float *)st->b_in0.contents;
    const float *vc = (const float *)st->b_in1.contents;
    float *sc = (float *)st->b_out0.contents;
    uint32_t *bidx = (uint32_t *)st->b_out1.contents;
    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    float p_val[GP_VS_GCD_PARTS];
    uint32_t p_idx[GP_VS_GCD_PARTS];
    float *pv_p = p_val;
    uint32_t *pi_p = p_idx;

    if (Q == 1u) {
        // 10-core zero-malloc Accelerate vForce LogEI + argmax
        const uint32_t BLK = 4096u;
        float *w_base = st->sc0; // [parts * 2 * BLK]
        dispatch_apply(parts, q, ^(size_t t) {
          uint32_t i0 = (uint32_t)(((uint64_t)N * t) / parts);
          uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
          float *sig = w_base + t * (2u * (size_t)BLK);
          float *lsig = sig + BLK;
          float bv = -INFINITY;
          uint32_t bi = i0;
          for (uint32_t base = i0; base < i1; base += BLK) {
              uint32_t cnt = (base + BLK < i1) ? BLK : (i1 - base);
              int ic = (int)cnt;
              vvsqrtf(sig, vc + base, &ic);
              vvlogf(lsig, sig, &ic);
              for (uint32_t k = 0u; k < cnt; k++) {
                  uint32_t idx = base + k;
                  float s = sig[k];
                  float val;
                  if (s <= 1e-18f) {
                      float diff = mu[idx] - best_y;
                      val = diff > 0.0f ? logf(diff) : -1e9f;
                  } else {
                      float z = (mu[idx] - best_y) / s;
                      val = lsig[k] + vs_log_h_f32(z);
                  }
                  sc[idx] = val;
                  if (val > bv || (val == bv && idx < bi)) {
                      bv = val;
                      bi = idx;
                  }
              }
          }
          pv_p[t] = bv;
          pi_p[t] = bi;
        });
    } else {
        // 10-core zero-malloc qEI: q x q Cholesky of cov + Z[n_mc, q]
        const uint32_t n_mc = st->acq_desc.n_mc;
        const float *Z = (const float *)st->b_aux0.contents;
        const float inv_mc = 1.0f / (float)n_mc;
        dispatch_apply(parts, q, ^(size_t t) {
          uint32_t i0 = (uint32_t)(((uint64_t)N * t) / parts);
          uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
          float bv = -INFINITY;
          uint32_t bi = i0;
          float l_loc[BM_GP_MAX_Q * BM_GP_MAX_Q];
          for (uint32_t c = i0; c < i1; c++) {
              const float *mc = mu + (size_t)c * Q;
              const float *cm = vc + (size_t)c * Q * Q;
              for (uint32_t r = 0u; r < Q; r++) {
                  for (uint32_t col = 0u; col < r; col++) {
                      float s = cm[r * Q + col];
                      for (uint32_t k = 0u; k < col; k++) {
                          s = fmaf(-l_loc[r * Q + k], l_loc[col * Q + k], s);
                      }
                      float lc = l_loc[col * Q + col];
                      l_loc[r * Q + col] = (lc > 0.0f) ? (s / lc) : 0.0f;
                  }
                  float dv = cm[r * Q + r];
                  for (uint32_t k = 0u; k < r; k++) {
                      dv = fmaf(-l_loc[r * Q + k], l_loc[r * Q + k], dv);
                  }
                  l_loc[r * Q + r] = (dv > 0.0f) ? sqrtf(dv) : 0.0f;
                  for (uint32_t col = r + 1u; col < Q; col++) {
                      l_loc[r * Q + col] = 0.0f;
                  }
              }
              float sum_imp = 0.0f;
              for (uint32_t s = 0u; s < n_mc; s++) {
                  const float *zs = Z + (size_t)s * Q;
                  float mx = 0.0f;
                  for (uint32_t i = 0u; i < Q; i++) {
                      const float *lr = l_loc + (size_t)i * Q;
                      float f = mc[i] - best_y;
                      for (uint32_t j = 0u; j <= i; j++) {
                          f = fmaf(lr[j], zs[j], f);
                      }
                      if (f > mx) mx = f;
                  }
                  sum_imp += mx;
              }
              float val = sum_imp * inv_mc;
              sc[c] = val;
              if (val > bv || (val == bv && c < bi)) {
                  bv = val;
                  bi = c;
              }
          }
          pv_p[t] = bv;
          pi_p[t] = bi;
        });
    }
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        if (p_val[t] > best_v || (p_val[t] == best_v && p_idx[t] < best_i)) {
            best_v = p_val[t];
            best_i = p_idx[t];
        }
    }
    *bidx = best_i;
    return BM_OK;
}

static void build_acq_mpsg_cands(gp_vs_state *st,
                                 NSMutableArray<BMVsGpCand *> *cands)
{
    const uint32_t N = st->acq_desc.n_cand, Q = st->acq_desc.q;
    const float best_y = st->acq_desc.f_best;

    if (Q == 1u) {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *pmu = [g placeholderWithShape:@[ @(N) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"mu"];
        MPSGraphTensor *pvar = [g placeholderWithShape:@[ @(N) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"var"];
        MPSGraphTensor *sig = [g squareRootWithTensor:
                                     [g maximumWithPrimaryTensor:pvar
                                                 secondaryTensor:mpsg_f32(g, 1e-36f)
                                                            name:nil]
                                                 name:nil];
        MPSGraphTensor *z =
            [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:pmu
                                                         secondaryTensor:mpsg_f32(g, best_y)
                                                                    name:nil]
                         secondaryTensor:sig
                                    name:nil];
        // Stable LogEI: normal branch for z > -3, 6-step Laplace CF for z <= -3
        MPSGraphTensor *z2h =
            [g multiplicationWithPrimaryTensor:mpsg_f32(g, -0.5f)
                               secondaryTensor:[g squareWithTensor:z name:nil]
                                          name:nil];
        MPSGraphTensor *phi =
            [g multiplicationWithPrimaryTensor:mpsg_f32(g, (float)GP_VS_INV_SQRT2PI)
                               secondaryTensor:[g exponentWithTensor:z2h name:nil]
                                          name:nil];
        MPSGraphTensor *Phi =
            [g multiplicationWithPrimaryTensor:mpsg_f32(g, 0.5f)
                               secondaryTensor:
                                   [g additionWithPrimaryTensor:mpsg_f32(g, 1.0f)
                                                secondaryTensor:
                                                    [g erfWithTensor:
                                                           [g multiplicationWithPrimaryTensor:z
                                                                              secondaryTensor:mpsg_f32(g, (float)GP_VS_INV_SQRT2)
                                                                                         name:nil]
                                                                name:nil]
                                                           name:nil]
                                          name:nil];
        MPSGraphTensor *h_pos = [g maximumWithPrimaryTensor:
                                       [g additionWithPrimaryTensor:
                                              [g multiplicationWithPrimaryTensor:z
                                                                 secondaryTensor:Phi
                                                                            name:nil]
                                                    secondaryTensor:phi
                                                               name:nil]
                                            secondaryTensor:mpsg_f32(g, 1e-37f)
                                                       name:nil];
        MPSGraphTensor *lh_pos = [g logarithmWithTensor:h_pos name:nil];

        MPSGraphTensor *t = [g maximumWithPrimaryTensor:[g negativeWithTensor:z name:nil]
                                        secondaryTensor:mpsg_f32(g, 1.0f)
                                                   name:nil];
        MPSGraphTensor *cf = t;
        for (int k = 10; k >= 2; k--) {
            cf = [g additionWithPrimaryTensor:t
                              secondaryTensor:[g divisionWithPrimaryTensor:mpsg_f32(g, (float)k)
                                                           secondaryTensor:cf
                                                                      name:nil]
                                         name:nil];
        }
        MPSGraphTensor *denom =
            [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t
                                                            secondaryTensor:cf
                                                                       name:nil]
                         secondaryTensor:mpsg_f32(g, 1.0f)
                                    name:nil];
        MPSGraphTensor *lh_neg =
            [g subtractionWithPrimaryTensor:
                   [g additionWithPrimaryTensor:mpsg_f32(g, (float)GP_VS_LOG_INV_SQRT2PI)
                                secondaryTensor:z2h
                                           name:nil]
                            secondaryTensor:[g logarithmWithTensor:denom name:nil]
                                       name:nil];
        MPSGraphTensor *mask =
            [g greaterThanWithPrimaryTensor:z
                            secondaryTensor:mpsg_f32(g, -3.0f)
                                       name:nil];
        MPSGraphTensor *lh = [g selectWithPredicateTensor:mask
                                      truePredicateTensor:lh_pos
                                     falsePredicateTensor:lh_neg
                                                     name:nil];
        MPSGraphTensor *score =
            [g additionWithPrimaryTensor:[g logarithmWithTensor:sig name:nil]
                         secondaryTensor:lh
                                    name:nil];
        MPSGraphTensor *amx = [g reductionArgMaximumWithTensor:score
                                                          axis:0
                                                          name:nil];
        MPSGraphTensor *amx_u32 = [g castTensor:amx
                                         toType:MPSDataTypeUInt32
                                           name:nil];
        MPSGraphTensorData *dmu =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                    shape:@[ @(N) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dvar =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                    shape:@[ @(N) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dsc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0
                                                    shape:@[ @(N) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *damx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1
                                                    shape:@[ @1 ]
                                                 dataType:MPSDataTypeUInt32];
        add_mpsg_variants(cands, @"mpsg", GP_CAND_MPSGRAPH, 0u, g,
                          @{pmu : dmu, pvar : dvar},
                          @{score : dsc, amx_u32 : damx}, @[]);
    } else {
        // Batched qEI: unrolled q x q Cholesky of Sigma[N,Q,Q] + L * Z^T + max + ReLU + mean
        const uint32_t n_mc = st->acq_desc.n_mc;
        id<MTLBuffer> zt_buf = new_shared_buf((size_t)Q * n_mc * sizeof(float));
        const float *Z = (const float *)st->b_aux0.contents;
        float *Zt = (float *)zt_buf.contents;
        for (uint32_t s = 0u; s < n_mc; s++) {
            for (uint32_t j = 0u; j < Q; j++) {
                Zt[(size_t)j * n_mc + s] = Z[(size_t)s * Q + j];
            }
        }
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *pmu = [g placeholderWithShape:@[ @(N), @(Q), @1 ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"mu"];
        MPSGraphTensor *pcov = [g placeholderWithShape:@[ @(N), @(Q), @(Q) ]
                                              dataType:MPSDataTypeFloat32
                                                  name:@"Cov"];
        MPSGraphTensor *pzt = [g placeholderWithShape:@[ @1, @(Q), @(n_mc) ]
                                             dataType:MPSDataTypeFloat32
                                                 name:@"Zt"];
        // Exact unrolled Cholesky on [N, Q, Q] -> L[N, Q, Q]
        MPSGraphTensor *zero1 =
            [g broadcastTensor:mpsg_f32(g, 0.0f) toShape:@[ @(N), @1, @1 ] name:nil];
        NSMutableArray<NSMutableArray<MPSGraphTensor *> *> *Lmat =
            [NSMutableArray arrayWithCapacity:Q];
        for (uint32_t r = 0u; r < Q; r++) {
            NSMutableArray<MPSGraphTensor *> *row =
                [NSMutableArray arrayWithCapacity:Q];
            for (uint32_t c = 0u; c < Q; c++) [row addObject:zero1];
            [Lmat addObject:row];
        }
        for (uint32_t r = 0u; r < Q; r++) {
            for (uint32_t c = 0u; c <= r; c++) {
                MPSGraphTensor *a_rc =
                    [g sliceTensor:pcov
                            starts:@[ @0, @(r), @(c) ]
                              ends:@[ @(N), @(r + 1u), @(c + 1u) ]
                           strides:@[ @1, @1, @1 ]
                              name:nil];
                MPSGraphTensor *s = a_rc;
                for (uint32_t k = 0u; k < c; k++) {
                    MPSGraphTensor *prod =
                        [g multiplicationWithPrimaryTensor:Lmat[r][k]
                                           secondaryTensor:Lmat[c][k]
                                                      name:nil];
                    s = [g subtractionWithPrimaryTensor:s
                                        secondaryTensor:prod
                                                   name:nil];
                }
                if (c < r) {
                    Lmat[r][c] = [g divisionWithPrimaryTensor:s
                                              secondaryTensor:Lmat[c][c]
                                                         name:nil];
                } else {
                    MPSGraphTensor *clamped =
                        [g maximumWithPrimaryTensor:s
                                    secondaryTensor:mpsg_f32(g, 1e-24f)
                                               name:nil];
                    Lmat[r][r] = [g squareRootWithTensor:clamped name:nil];
                }
            }
        }
        NSMutableArray<MPSGraphTensor *> *rows = [NSMutableArray arrayWithCapacity:Q];
        for (uint32_t r = 0u; r < Q; r++) {
            [rows addObject:[g concatTensors:Lmat[r] dimension:2 name:nil]];
        }
        MPSGraphTensor *pl = [g concatTensors:rows dimension:1 name:nil];
        MPSGraphTensor *lz = [g matrixMultiplicationWithPrimaryTensor:pl
                                                      secondaryTensor:pzt
                                                                 name:nil]; // [N, Q, n_mc]
        MPSGraphTensor *diff =
            [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:pmu
                                                         secondaryTensor:lz
                                                                    name:nil]
                            secondaryTensor:mpsg_f32(g, best_y)
                                       name:nil];
        MPSGraphTensor *mx_q = [g reductionMaximumWithTensor:diff
                                                        axis:1
                                                        name:nil]; // [N, 1, n_mc]
        MPSGraphTensor *imp = [g reLUWithTensor:mx_q name:nil];
        MPSGraphTensor *score3 = [g meanOfTensor:imp axes:@[ @1, @2 ] name:nil];
        MPSGraphTensor *score = [g reshapeTensor:score3
                                       withShape:@[ @(N) ]
                                            name:nil];
        MPSGraphTensor *amx = [g reductionArgMaximumWithTensor:score
                                                          axis:0
                                                          name:nil];
        MPSGraphTensor *amx_u32 = [g castTensor:amx
                                         toType:MPSDataTypeUInt32
                                           name:nil];
        MPSGraphTensorData *dmu =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                    shape:@[ @(N), @(Q), @1 ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dcov =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                    shape:@[ @(N), @(Q), @(Q) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dzt =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:zt_buf
                                                    shape:@[ @1, @(Q), @(n_mc) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dsc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0
                                                    shape:@[ @(N) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *damx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1
                                                    shape:@[ @1 ]
                                                 dataType:MPSDataTypeUInt32];
        add_mpsg_variants(cands, @"mpsg", GP_CAND_MPSGRAPH, 0u, g,
                          @{pmu : dmu, pcov : dcov, pzt : dzt},
                          @{score : dsc, amx_u32 : damx}, @[ zt_buf ]);
    }
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (Ours & Candidate Runners)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(gp_vs_state *st, int want_info)
{
    switch (st->which) {
    case GP_VS_KERNEL_HETERO:
        return bm_gpu_gp_kernel_f32(
            st->ctx, &st->k_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_out0, NULL, NULL);
    case GP_VS_MVM_HETERO:
        return bm_gpu_gp_kernel_mvm_f32(
            st->ctx, &st->mvm_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_out0, NULL, NULL);
    case GP_VS_FIT_GPU: {
        bm_gp_fit_info fi;
        bm_status rc = bm_gpu_gp_fit_exact_f32(
            st->ctx, &st->fit_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1,
            (__bridge void *)st->o_out2, NULL, want_info ? &fi : NULL);
        if (rc == BM_OK && want_info) st->o_scalar0 = fi.lml;
        return rc;
    }
    case GP_VS_SGPR_HETERO: {
        bm_gp_sgpr_info si;
        bm_status rc = bm_gpu_gp_sgpr_fit_f32(
            st->ctx, &st->sgpr_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_in3, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, (__bridge void *)st->o_out2, NULL,
            want_info ? &si : NULL);
        if (rc == BM_OK && want_info) st->o_scalar0 = si.elbo;
        return rc;
    }
    case GP_VS_CG_GPU: {
        bm_gp_cg_info ci;
        bm_status rc = bm_gpu_gp_cg_solve_f32(
            st->ctx, &st->cg_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2,
            (__bridge void *)st->o_out0, NULL, want_info ? &ci : NULL);
        if (rc == BM_OK && want_info) st->o_iters = ci.iters_done;
        return rc;
    }
    case GP_VS_ACQ_HETERO:
        return bm_gpu_gp_acq_f32(
            st->ctx, &st->acq_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(gp_vs_state *st, BMVsGpCand *cand, int use_event)
{
    switch (st->which) {
    case GP_VS_KERNEL_HETERO:
        if (cand.kind == GP_CAND_ACCEL) return run_kernel_accel(st);
        if (cand.kind == GP_CAND_GCD10) return run_kernel_gcd10(st);
        return run_mpsg_once(cand, use_event);
    case GP_VS_MVM_HETERO:
        if (cand.kind == GP_CAND_ACCEL) return run_mvm_accel(st);
        if (cand.kind == GP_CAND_MPSGRAPH) return run_mpsg_once(cand, use_event);
        return run_mvm_mpsg_tiled(st, cand, use_event);
    case GP_VS_FIT_GPU:
        if (cand.kind == GP_CAND_ACCEL) return run_fit_accel_newlapack(st);
        return run_fit_mps_chol(st, cand, use_event);
    case GP_VS_SGPR_HETERO:
        if (cand.kind == GP_CAND_ACCEL) return run_sgpr_accel(st);
        return run_sgpr_mpsg_tiled(st, cand, use_event);
    case GP_VS_CG_GPU:
        if (cand.kind == GP_CAND_ACCEL) return run_cg_pcg_core(st, nil, 0);
        return run_cg_pcg_core(st, cand, use_event);
    case GP_VS_ACQ_HETERO:
        if (cand.kind == GP_CAND_ACCEL) return run_acq_accel(st);
        return run_mpsg_once(cand, use_event);
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(gp_vs_state *st, BMVsGpCand *cand, int use_event,
                            double *median_ns_out)
{
    uint64_t t_warm = bm_cpu_now_ns();
    for (int w = 0; w < 2; w++) {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) return rc;
        if (bm_cpu_now_ns() - t_warm >= GP_VS_TRIAL_WARM_NS) break;
    }
    double times[GP_VS_TRIAL_SAMPLES];
    for (int s = 0; s < GP_VS_TRIAL_SAMPLES; s++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        times[s] = (double)(t1 - t0);
    }
    *median_ns_out = median_double(times, GP_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status gp_vs_sample(void *p, int side, uint32_t calls, uint64_t *ns)
{
    gp_vs_state *st = (gp_vs_state *)p;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rc =
                (side == VS_OURS)
                    ? run_ours_once(st, 0)
                    : run_cand_once(st, st->winner, st->winner.useEvent);
            if (rc != BM_OK) return rc;
        }
        uint64_t t1 = bm_cpu_now_ns();
        *ns = t1 - t0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Element Pure-Double Reference Builders (Atomic ref_oom Guarded!)
// ---------------------------------------------------------------------------

static bm_status build_ref_kernel(const gp_vs_state *st, gp_vs_ref *ref)
{
    const uint32_t N = st->k_desc.n, M = st->k_desc.m, D = st->k_desc.d;
    const double sf2 =
        (double)st->k_desc.kernel.signal_std * st->k_desc.kernel.signal_std;
    const float *X = (const float *)st->o_in0.contents;
    const float *Y = (const float *)st->o_in1.contents;
    const float *ls = (const float *)st->o_in2.contents;
    ref->n0 = (size_t)N * M;
    ref->out0 = (double *)malloc(ref->n0 * sizeof(double));
    double *xs = (double *)malloc((size_t)N * D * sizeof(double));
    double *ys = (double *)malloc((size_t)M * D * sizeof(double));
    double *nx = (double *)malloc((size_t)N * sizeof(double));
    double *ny = (double *)malloc((size_t)M * sizeof(double));
    if (ref->out0 == NULL || xs == NULL || ys == NULL || nx == NULL ||
        ny == NULL) {
        free(xs);
        free(ys);
        free(nx);
        free(ny);
        ref_free(ref);
        return BM_ERR_MEMORY;
    }
    double inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0 / (double)ls[j];
    for (uint32_t i = 0u; i < N; i++) {
        double n2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double s = (double)X[(size_t)i * D + j] * inv_ls[j];
            xs[(size_t)i * D + j] = s;
            n2 += s * s;
        }
        nx[i] = n2;
    }
    for (uint32_t i = 0u; i < M; i++) {
        double n2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double s = (double)Y[(size_t)i * D + j] * inv_ls[j];
            ys[(size_t)i * D + j] = s;
            n2 += s * s;
        }
        ny[i] = n2;
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)M, (int)D,
                -2.0, xs, (int)D, ys, (int)D, 0.0, ref->out0, (int)M);
    double *out0 = ref->out0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          double nxi = nx[i];
          double *kr = out0 + (size_t)i * M;
          for (uint32_t j = 0u; j < M; j++) {
              double r2 = kr[j] + nxi + ny[j];
              if (r2 < 0.0) r2 = 0.0;
              double u = GP_VS_SQRT5 * sqrt(r2);
              kr[j] = sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * exp(-u);
          }
      }
    });
    free(xs);
    free(ys);
    free(nx);
    free(ny);
    return BM_OK;
}

static bm_status eval_mvm_f64(const float *X, const float *ls, const float *V,
                              uint32_t N, uint32_t D, uint32_t R, double sf2,
                              double sn2, double *out_f64)
{
    double *xs = (double *)malloc((size_t)N * D * sizeof(double));
    double *nx = (double *)malloc((size_t)N * sizeof(double));
    double *vd = (double *)malloc((size_t)N * R * sizeof(double));
    if (xs == NULL || nx == NULL || vd == NULL) {
        free(xs);
        free(nx);
        free(vd);
        return BM_ERR_MEMORY;
    }
    double inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0 / (double)ls[j];
    for (uint32_t i = 0u; i < N; i++) {
        double n2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double s = (double)X[(size_t)i * D + j] * inv_ls[j];
            xs[(size_t)i * D + j] = s;
            n2 += s * s;
        }
        nx[i] = n2;
        for (uint32_t c = 0u; c < R; c++) {
            vd[(size_t)i * R + c] = (double)V[(size_t)i * R + c];
        }
    }

    const uint32_t BN = 256u, BM = 512u;
    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    __block atomic_int ref_oom = 0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t t) {
      double *kb = (double *)malloc((size_t)BN * BM * sizeof(double));
      if (kb == NULL) {
          atomic_store(&ref_oom, 1);
          return;
      }
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / parts);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
      for (uint32_t i0 = r0; i0 < r1; i0 += BN) {
          uint32_t nb = (i0 + BN < r1) ? BN : (r1 - i0);
          double *ob = out_f64 + (size_t)i0 * R;
          for (uint32_t i = 0u; i < nb; i++) {
              for (uint32_t c = 0u; c < R; c++) {
                  ob[(size_t)i * R + c] =
                      sn2 * vd[(size_t)(i0 + i) * R + c];
              }
          }
          for (uint32_t j0 = 0u; j0 < N; j0 += BM) {
              uint32_t mb = (j0 + BM < N) ? BM : (N - j0);
              cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nb,
                          (int)mb, (int)D, -2.0, xs + (size_t)i0 * D, (int)D,
                          xs + (size_t)j0 * D, (int)D, 0.0, kb, (int)mb);
              for (uint32_t i = 0u; i < nb; i++) {
                  double nxi = nx[i0 + i];
                  double *kr = kb + (size_t)i * mb;
                  for (uint32_t j = 0u; j < mb; j++) {
                      double r2 = kr[j] + nxi + nx[j0 + j];
                      if (r2 < 0.0) r2 = 0.0;
                      double u = GP_VS_SQRT5 * sqrt(r2);
                      kr[j] = sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * exp(-u);
                  }
              }
              if (i0 + nb > j0 && j0 + mb > i0) {
                  uint32_t ds = i0 > j0 ? i0 : j0;
                  uint32_t de = (i0 + nb < j0 + mb) ? (i0 + nb) : (j0 + mb);
                  for (uint32_t d_i = ds; d_i < de; d_i++) {
                      kb[(size_t)(d_i - i0) * mb + (d_i - j0)] = sf2;
                  }
              }
              cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nb,
                          (int)R, (int)mb, 1.0, kb, (int)mb,
                          vd + (size_t)j0 * R, (int)R, 1.0, ob, (int)R);
          }
      }
      free(kb);
    });
    free(xs);
    free(nx);
    free(vd);
    return atomic_load(&ref_oom) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status build_ref_mvm(const gp_vs_state *st, gp_vs_ref *ref)
{
    const uint32_t N = st->mvm_desc.n, D = st->mvm_desc.d, R = st->mvm_desc.r;
    const double sf2 =
        (double)st->mvm_desc.kernel.signal_std * st->mvm_desc.kernel.signal_std;
    const double sn2 =
        (double)st->mvm_desc.kernel.noise_std * st->mvm_desc.kernel.noise_std;
    ref->n0 = (size_t)N * R;
    ref->out0 = (double *)malloc(ref->n0 * sizeof(double));
    if (ref->out0 == NULL) return BM_ERR_MEMORY;
    bm_status rc = eval_mvm_f64((const float *)st->o_in0.contents,
                                (const float *)st->o_in1.contents,
                                (const float *)st->o_in2.contents, N, D, R, sf2,
                                sn2, ref->out0);
    if (rc != BM_OK) ref_free(ref);
    return rc;
}

static bm_status build_ref_fit(const gp_vs_state *st, gp_vs_ref *ref)
{
    const uint32_t N = st->fit_desc.n, D = st->fit_desc.d;
    const double sf2 =
        (double)st->fit_desc.kernel.signal_std * st->fit_desc.kernel.signal_std;
    const double sn2 =
        (double)st->fit_desc.kernel.noise_std * st->fit_desc.kernel.noise_std;
    const float *X = (const float *)st->o_in0.contents;
    const float *Y = (const float *)st->o_in1.contents;
    const float *ls = (const float *)st->o_in2.contents;

    ref->n0 = (size_t)N * N;
    ref->n1 = N;
    ref->n2 = 2u + D;
    ref->out0 = (double *)malloc(ref->n0 * sizeof(double));
    ref->out1 = (double *)malloc(ref->n1 * sizeof(double));
    ref->out2 = (double *)malloc(ref->n2 * sizeof(double));
    double *psi = (double *)malloc((size_t)N * N * sizeof(double));
    double *kinv = (double *)malloc((size_t)N * N * sizeof(double));
    double *xs = (double *)malloc((size_t)N * D * sizeof(double));
    double *nx = (double *)malloc((size_t)N * sizeof(double));
    double *h_mat = (double *)malloc((size_t)N * D * sizeof(double));
    double *g_row = (double *)malloc((size_t)N * sizeof(double));
    if (!ref->out0 || !ref->out1 || !ref->out2 || !psi || !kinv || !xs || !nx ||
        !h_mat || !g_row) {
        free(psi);
        free(kinv);
        free(xs);
        free(nx);
        free(h_mat);
        free(g_row);
        ref_free(ref);
        return BM_ERR_MEMORY;
    }
    double inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0 / (double)ls[j];
    for (uint32_t i = 0u; i < N; i++) {
        double n2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double s = (double)X[(size_t)i * D + j] * inv_ls[j];
            xs[(size_t)i * D + j] = s;
            n2 += s * s;
        }
        nx[i] = n2;
        ref->out1[i] = (double)Y[i];
    }
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N, (int)D,
                -2.0, xs, (int)D, xs, (int)D, 0.0, ref->out0, (int)N);
    double *L = ref->out0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t i = r0; i < r1; i++) {
          double nxi = nx[i];
          double *kr = L + (size_t)i * N;
          double *pr = psi + (size_t)i * N;
          for (uint32_t j = 0u; j < N; j++) {
              double r2 = kr[j] + nxi + nx[j];
              if (r2 < 0.0) r2 = 0.0;
              double u = GP_VS_SQRT5 * sqrt(r2);
              double e = exp(-u);
              kr[j] = sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * e;
              pr[j] = sf2 * (5.0 / 3.0) * (1.0 + u) * e;
          }
          kr[i] = sf2 + sn2;
          pr[i] = 0.0;
      }
    });
    __LAPACK_int n_i = (__LAPACK_int)N, nrhs = 1, info = 0;
    char uplo = 'U';
    dpotrf_(&uplo, &n_i, L, &n_i, &info);
    if (info != 0) {
        free(psi);
        free(kinv);
        free(xs);
        free(nx);
        free(h_mat);
        free(g_row);
        ref_free(ref);
        return BM_ERR_RANGE;
    }
    double logdet_half = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        logdet_half += log(L[(size_t)r * N + r]);
        if (r + 1u < N) {
            memset(L + (size_t)r * N + r + 1u, 0,
                   (size_t)(N - r - 1u) * sizeof(double));
        }
    }
    dpotrs_(&uplo, &n_i, &nrhs, L, &n_i, ref->out1, &n_i, &info);
    if (info != 0) {
        free(psi);
        free(kinv);
        free(xs);
        free(nx);
        free(h_mat);
        free(g_row);
        ref_free(ref);
        return BM_ERR_RANGE;
    }
    double quad = 0.0, an2 = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        quad += (double)Y[i] * ref->out1[i];
        an2 += ref->out1[i] * ref->out1[i];
    }
    ref->scalar0 = -0.5 * quad - logdet_half - 0.5 * (double)N * GP_VS_LOG_2PI;

    memcpy(kinv, L, (size_t)N * N * sizeof(double));
    dpotri_(&uplo, &n_i, kinv, &n_i, &info);
    if (info != 0) {
        free(psi);
        free(kinv);
        free(xs);
        free(nx);
        free(h_mat);
        free(g_row);
        ref_free(ref);
        return BM_ERR_RANGE;
    }
    double tr_kinv = 0.0;
    for (uint32_t r = 0u; r < N; r++) {
        tr_kinv += kinv[(size_t)r * N + r];
        for (uint32_t c = r + 1u; c < N; c++) {
            kinv[(size_t)r * N + c] = kinv[(size_t)c * N + r];
        }
    }
    double g_sn = sn2 * (an2 - tr_kinv);
    ref->out2[0] = quad - (double)N - g_sn;
    ref->out2[1] = g_sn;
    const double *alpha = ref->out1;
    dispatch_apply(GP_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / GP_VS_GCD_PARTS);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / GP_VS_GCD_PARTS);
      for (uint32_t r = r0; r < r1; r++) {
          double ai = alpha[r];
          double *gr = psi + (size_t)r * N;
          const double *kr = kinv + (size_t)r * N;
          double rs = 0.0;
          for (uint32_t c = 0u; c < N; c++) {
              double gij = (r == c) ? 0.0 : (ai * alpha[c] - kr[c]) * gr[c];
              gr[c] = gij;
              rs += gij;
          }
          g_row[r] = rs;
      }
    });
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N, (int)D,
                (int)N, 1.0, psi, (int)N, xs, (int)D, 0.0, h_mat, (int)D);
    for (uint32_t k = 0u; k < D; k++) {
        double acc = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double xv = xs[(size_t)i * D + k];
            acc += xv * (g_row[i] * xv - h_mat[(size_t)i * D + k]);
        }
        ref->out2[2u + k] = acc;
    }
    free(psi);
    free(kinv);
    free(xs);
    free(nx);
    free(h_mat);
    free(g_row);
    return BM_OK;
}

static bm_status build_ref_sgpr(const gp_vs_state *st, gp_vs_ref *ref)
{
    const uint32_t N = st->sgpr_desc.n, M = st->sgpr_desc.m,
                   D = st->sgpr_desc.d;
    const double sf2 = (double)st->sgpr_desc.kernel.signal_std *
                       st->sgpr_desc.kernel.signal_std;
    const double sn2 = (double)st->sgpr_desc.kernel.noise_std *
                       st->sgpr_desc.kernel.noise_std;
    const double inv_sn = 1.0 / (double)st->sgpr_desc.kernel.noise_std;
    const double jitter = (double)st->sgpr_desc.jitter;
    const float *X = (const float *)st->o_in0.contents;
    const float *Y = (const float *)st->o_in1.contents;
    const float *Z = (const float *)st->o_in2.contents;
    const float *ls = (const float *)st->o_in3.contents;

    ref->n0 = (size_t)M * M;
    ref->n1 = (size_t)M * M;
    ref->n2 = M;
    ref->out0 = (double *)malloc(ref->n0 * sizeof(double));
    ref->out1 = (double *)malloc(ref->n1 * sizeof(double));
    ref->out2 = (double *)malloc(ref->n2 * sizeof(double));
    double *lm_inv_t = (double *)calloc((size_t)M * M, sizeof(double));
    double *zs = (double *)malloc((size_t)M * D * sizeof(double));
    double *nz = (double *)malloc((size_t)M * sizeof(double));
    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    const size_t d_stride = (size_t)M * M + M + 2u;
    double *p_acc = (double *)calloc((size_t)parts * d_stride, sizeof(double));
    if (!ref->out0 || !ref->out1 || !ref->out2 || !lm_inv_t || !zs || !nz ||
        !p_acc) {
        free(lm_inv_t);
        free(zs);
        free(nz);
        free(p_acc);
        ref_free(ref);
        return BM_ERR_MEMORY;
    }

    double inv_ls[BM_GP_MAX_DIM];
    for (uint32_t j = 0u; j < D; j++) inv_ls[j] = 1.0 / (double)ls[j];
    for (uint32_t i = 0u; i < M; i++) {
        double n2 = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double s = (double)Z[(size_t)i * D + j] * inv_ls[j];
            zs[(size_t)i * D + j] = s;
            n2 += s * s;
        }
        nz[i] = n2;
    }
    for (uint32_t i = 0u; i < M; i++) {
        ref->out0[(size_t)i * M + i] = sf2 + jitter;
        for (uint32_t j = i + 1u; j < M; j++) {
            double r2 = 0.0;
            for (uint32_t k = 0u; k < D; k++) {
                double d = zs[(size_t)i * D + k] - zs[(size_t)j * D + k];
                r2 += d * d;
            }
            double u = GP_VS_SQRT5 * sqrt(r2);
            double kv = sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * exp(-u);
            ref->out0[(size_t)i * M + j] = kv;
            ref->out0[(size_t)j * M + i] = kv;
        }
    }
    __LAPACK_int m_i = (__LAPACK_int)M, info = 0;
    char uplo = 'U';
    dpotrf_(&uplo, &m_i, ref->out0, &m_i, &info);
    if (info != 0) {
        free(lm_inv_t);
        free(zs);
        free(nz);
        free(p_acc);
        ref_free(ref);
        return BM_ERR_RANGE;
    }
    for (uint32_t r = 0u; r < M; r++) {
        if (r + 1u < M) {
            memset(ref->out0 + (size_t)r * M + r + 1u, 0,
                   (size_t)(M - r - 1u) * sizeof(double));
        }
        lm_inv_t[(size_t)r * M + r] = 1.0;
    }
    cblas_dtrsm(CblasRowMajor, CblasRight, CblasLower, CblasTrans,
                CblasNonUnit, (int)M, (int)M, 1.0, ref->out0, (int)M, lm_inv_t,
                (int)M);

    const uint32_t BN = 1024u;
    const double *inv_ls_p = inv_ls;
    __block atomic_int ref_oom = 0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(parts, q, ^(size_t t) {
      double *xt = (double *)malloc((size_t)BN * D * sizeof(double));
      double *nxt = (double *)malloc((size_t)BN * sizeof(double));
      double *kt = (double *)malloc((size_t)BN * M * sizeof(double));
      double *bt = (double *)malloc((size_t)BN * M * sizeof(double));
      if (!xt || !nxt || !kt || !bt) {
          free(xt);
          free(nxt);
          free(kt);
          free(bt);
          atomic_store(&ref_oom, 1);
          return;
      }
      uint32_t r0 = (uint32_t)(((uint64_t)N * t) / parts);
      uint32_t r1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
      double *da = p_acc + t * d_stride;
      double *dc = da + (size_t)M * M;
      double yd_l = 0.0, trq_l = 0.0;
      for (uint32_t i0 = r0; i0 < r1; i0 += BN) {
          uint32_t nb = (i0 + BN < r1) ? BN : (r1 - i0);
          for (uint32_t i = 0u; i < nb; i++) {
              double n2 = 0.0;
              for (uint32_t j = 0u; j < D; j++) {
                  double s = (double)X[(size_t)(i0 + i) * D + j] * inv_ls_p[j];
                  xt[(size_t)i * D + j] = s;
                  n2 += s * s;
              }
              nxt[i] = n2;
              double yv = (double)Y[i0 + i];
              yd_l += (yv * yv) / sn2;
          }
          cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nb, (int)M,
                      (int)D, -2.0, xt, (int)D, zs, (int)D, 0.0, kt, (int)M);
          for (uint32_t i = 0u; i < nb; i++) {
              double nxi = nxt[i];
              double *kr = kt + (size_t)i * M;
              for (uint32_t j = 0u; j < M; j++) {
                  double r2 = kr[j] + nxi + nz[j];
                  if (r2 < 0.0) r2 = 0.0;
                  double u = GP_VS_SQRT5 * sqrt(r2);
                  kr[j] = sf2 * (1.0 + u + (1.0 / 3.0) * u * u) * exp(-u);
              }
          }
          cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)nb,
                      (int)M, (int)M, inv_sn, kt, (int)M, lm_inv_t, (int)M, 0.0,
                      bt, (int)M);
          double b2 = 0.0;
          for (size_t idx = 0u; idx < (size_t)nb * M; idx++) {
              b2 += bt[idx] * bt[idx];
          }
          trq_l += sn2 * b2;
          for (uint32_t i = 0u; i < nb; i++) nxt[i] = (double)Y[i0 + i] * inv_sn;
          cblas_dgemv(CblasRowMajor, CblasTrans, (int)nb, (int)M, 1.0, bt,
                      (int)M, nxt, 1, 1.0, dc, 1);
          cblas_dgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)M, (int)M,
                      (int)nb, 1.0, bt, (int)M, bt, (int)M, 1.0, da, (int)M);
      }
      dc[M + 0u] = yd_l;
      dc[M + 1u] = trq_l;
      free(xt);
      free(nxt);
      free(kt);
      free(bt);
    });
    if (atomic_load(&ref_oom)) {
        free(lm_inv_t);
        free(zs);
        free(nz);
        free(p_acc);
        ref_free(ref);
        return BM_ERR_MEMORY;
    }
    memset(ref->out1, 0, (size_t)M * M * sizeof(double));
    memset(ref->out2, 0, (size_t)M * sizeof(double));
    double yd = 0.0, tr_q = 0.0;
    for (uint32_t t = 0u; t < parts; t++) {
        const double *da = p_acc + t * d_stride;
        const double *dc = da + (size_t)M * M;
        for (size_t idx = 0u; idx < (size_t)M * M; idx++) {
            ref->out1[idx] += da[idx];
        }
        for (uint32_t j = 0u; j < M; j++) ref->out2[j] += dc[j];
        yd += dc[M + 0u];
        tr_q += dc[M + 1u];
    }
    for (uint32_t r = 0u; r < M; r++) {
        for (uint32_t c = r; c < M; c++) {
            double v = 0.5 * (ref->out1[(size_t)r * M + c] +
                              ref->out1[(size_t)c * M + r]);
            if (r == c) v += 1.0;
            ref->out1[(size_t)r * M + c] = v;
            ref->out1[(size_t)c * M + r] = v;
        }
    }
    dpotrf_(&uplo, &m_i, ref->out1, &m_i, &info);
    if (info != 0) {
        free(lm_inv_t);
        free(zs);
        free(nz);
        free(p_acc);
        ref_free(ref);
        return BM_ERR_RANGE;
    }
    double logdet_la = 0.0;
    for (uint32_t r = 0u; r < M; r++) {
        logdet_la += log(ref->out1[(size_t)r * M + r]);
        if (r + 1u < M) {
            memset(ref->out1 + (size_t)r * M + r + 1u, 0,
                   (size_t)(M - r - 1u) * sizeof(double));
        }
    }
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasNoTrans,
                CblasNonUnit, (int)M, 1, 1.0, ref->out1, (int)M, ref->out2, 1);
    double beta2 = 0.0;
    for (uint32_t i = 0u; i < M; i++) beta2 += ref->out2[i] * ref->out2[i];
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                (int)M, 1, 1.0, ref->out1, (int)M, ref->out2, 1);
    cblas_dtrsm(CblasRowMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit,
                (int)M, 1, 1.0, ref->out0, (int)M, ref->out2, 1);
    double tr_diff = (double)N * sf2 - tr_q;
    if (tr_diff < 0.0) tr_diff = 0.0;
    ref->scalar0 = -0.5 * (double)N * GP_VS_LOG_2PI -
                   (0.5 * (double)N * log(sn2) + logdet_la) -
                   0.5 * (yd - beta2) - 0.5 * tr_diff / sn2;

    free(lm_inv_t);
    free(zs);
    free(nz);
    free(p_acc);
    return BM_OK;
}

static bm_status build_ref_acq(const gp_vs_state *st, gp_vs_ref *ref)
{
    const uint32_t N = st->acq_desc.n_cand, Q = st->acq_desc.q;
    const double best_y = (double)st->acq_desc.f_best;
    const float *mu = (const float *)st->o_in0.contents;
    const float *vc = (const float *)st->o_in1.contents;
    ref->n0 = N;
    ref->out0 = (double *)malloc(ref->n0 * sizeof(double));
    if (ref->out0 == NULL) return BM_ERR_MEMORY;

    double *out0 = ref->out0;
    const uint32_t parts = N < GP_VS_GCD_PARTS ? N : GP_VS_GCD_PARTS;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (Q == 1u) {
        dispatch_apply(parts, q, ^(size_t t) {
          uint32_t i0 = (uint32_t)(((uint64_t)N * t) / parts);
          uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
          for (uint32_t i = i0; i < i1; i++) {
              double s = sqrt((double)vc[i]);
              if (s <= 1e-18) {
                  double diff = (double)mu[i] - best_y;
                  out0[i] = diff > 0.0 ? log(diff) : -1e9;
              } else {
                  double z = ((double)mu[i] - best_y) / s;
                  out0[i] = log(s) + vs_log_h_f64(z);
              }
          }
        });
    } else {
        const uint32_t n_mc = st->acq_desc.n_mc;
        const uint32_t half = (n_mc + 1u) / 2u;
        double *Z = (double *)malloc((size_t)n_mc * Q * sizeof(double));
        if (Z == NULL) {
            ref_free(ref);
            return BM_ERR_MEMORY;
        }
        for (uint32_t s = 0u; s < half; s++) {
            for (uint32_t g = 0u; g * 4u < Q; g++) {
                double z4[4];
                vs_philox_bm4_f64(s, g, st->acq_desc.seed, z4);
                for (uint32_t k = 0u; k < 4u && g * 4u + k < Q; k++) {
                    Z[(size_t)(2u * s) * Q + g * 4u + k] = z4[k];
                    if (2u * s + 1u < n_mc) {
                        Z[(size_t)(2u * s + 1u) * Q + g * 4u + k] = -z4[k];
                    }
                }
            }
        }
        dispatch_apply(parts, q, ^(size_t t) {
          uint32_t i0 = (uint32_t)(((uint64_t)N * t) / parts);
          uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / parts);
          double l_loc[BM_GP_MAX_Q * BM_GP_MAX_Q];
          for (uint32_t c = i0; c < i1; c++) {
              const float *mc = mu + (size_t)c * Q;
              const float *cm = vc + (size_t)c * Q * Q;
              for (uint32_t r = 0u; r < Q; r++) {
                  for (uint32_t col = 0u; col < r; col++) {
                      double s = 0.5 * ((double)cm[r * Q + col] +
                                        (double)cm[col * Q + r]);
                      for (uint32_t k = 0u; k < col; k++) {
                          s -= l_loc[r * Q + k] * l_loc[col * Q + k];
                      }
                      double lc = l_loc[col * Q + col];
                      l_loc[r * Q + col] = (lc > 0.0) ? (s / lc) : 0.0;
                  }
                  double dv = (double)cm[r * Q + r];
                  for (uint32_t k = 0u; k < r; k++) {
                      dv -= l_loc[r * Q + k] * l_loc[r * Q + k];
                  }
                  l_loc[r * Q + r] = (dv > 0.0) ? sqrt(dv) : 0.0;
                  for (uint32_t col = r + 1u; col < Q; col++) {
                      l_loc[r * Q + col] = 0.0;
                  }
              }
              double sum = 0.0;
              for (uint32_t s = 0u; s < n_mc; s++) {
                  const double *zs = Z + (size_t)s * Q;
                  double mx = 0.0;
                  for (uint32_t i = 0u; i < Q; i++) {
                      const double *lr = l_loc + (size_t)i * Q;
                      double f = (double)mc[i] - best_y;
                      for (uint32_t j = 0u; j <= i; j++) {
                          f += lr[j] * zs[j];
                      }
                      if (f > mx) mx = f;
                  }
                  sum += mx;
              }
              out0[c] = sum / (double)n_mc;
          }
        });
        free(Z);
    }

    double bv = -INFINITY;
    uint32_t bi = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        if (out0[i] > bv) {
            bv = out0[i];
            bi = i;
        }
    }
    ref->best_idx = bi;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Element Strict && Verification (with --corrupt injection!)
// ---------------------------------------------------------------------------

static int cmp_arr_f32_f64(const float *got, const double *ref, size_t n,
                           double *rel_l2_out, double *max_abs_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        float g = got[i];
        if (!isfinite(g)) {
            *rel_l2_out = INFINITY;
            *max_abs_out = INFINITY;
            return 0;
        }
        double d = (double)g - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        e2 += d * d;
        r2 += ref[i] * ref[i];
    }
    *rel_l2_out = sqrt(e2) / (sqrt(r2) + 1e-12);
    *max_abs_out = ma;
    return 1;
}

static void verify_side(gp_vs_state *st, const gp_vs_ref *ref, int side,
                        int corrupt, int *pass_out, char *buf, size_t buf_sz)
{
    id<MTLBuffer> b0 = (side == VS_OURS) ? st->o_out0 : st->b_out0;
    id<MTLBuffer> b1 = (side == VS_OURS) ? st->o_out1 : st->b_out1;
    id<MTLBuffer> b2 = (side == VS_OURS) ? st->o_out2 : st->b_out2;
    double sc0 = (side == VS_OURS) ? st->o_scalar0 : st->b_scalar0;

    if (corrupt && b0 != nil) {
        ((float *)b0.contents)[0] = NAN;
    }

    int ok = 0;
    if (st->which == GP_VS_KERNEL_HETERO) {
        double rl = 0.0, ma = 0.0;
        int fin = cmp_arr_f32_f64((const float *)b0.contents, ref->out0,
                                  ref->n0, &rl, &ma);
        ok = fin && (rl < 1e-4) && (ma < 5e-4);
        snprintf(buf, buf_sz, "rel=%.2e max=%.2e (%s)", rl, ma,
                 ok ? "pass" : "FAIL");
    } else if (st->which == GP_VS_MVM_HETERO) {
        double rl = 0.0, ma = 0.0;
        int fin = cmp_arr_f32_f64((const float *)b0.contents, ref->out0,
                                  ref->n0, &rl, &ma);
        double r_rms = 0.0;
        for (size_t i = 0u; i < ref->n0; i++) r_rms += ref->out0[i] * ref->out0[i];
        r_rms = sqrt(r_rms / (double)(ref->n0 > 0u ? ref->n0 : 1u));
        ok = fin && (rl < 2e-4) && (ma < 2e-3 * r_rms + 1e-3);
        snprintf(buf, buf_sz, "rel=%.2e max=%.2e (%s)", rl, ma,
                 ok ? "pass" : "FAIL");
    } else if (st->which == GP_VS_FIT_GPU) {
        double rl_l = 0.0, ma_l = 0.0, rl_a = 0.0, ma_a = 0.0, rl_g = 0.0,
               ma_g = 0.0;
        int f0 = cmp_arr_f32_f64((const float *)b0.contents, ref->out0, ref->n0,
                                 &rl_l, &ma_l);
        int f1 = cmp_arr_f32_f64((const float *)b1.contents, ref->out1, ref->n1,
                                 &rl_a, &ma_a);
        int f2 = cmp_arr_f32_f64((const float *)b2.contents, ref->out2, ref->n2,
                                 &rl_g, &ma_g);
        double lml_rel =
            isfinite(sc0) ? fabs(sc0 - ref->scalar0) / (fabs(ref->scalar0) + 1.0)
                          : INFINITY;
        ok = f0 && f1 && f2 && (rl_l < 1e-3) && (rl_a < 2e-3) &&
             (rl_g < 5e-3) && (lml_rel < 2e-4);
        snprintf(buf, buf_sz, "L=%.2e a=%.2e g=%.2e lml=%.2e (%s)", rl_l, rl_a,
                 rl_g, lml_rel, ok ? "pass" : "FAIL");
    } else if (st->which == GP_VS_SGPR_HETERO) {
        double rl_lm = 0.0, ma_lm = 0.0, rl_la = 0.0, ma_la = 0.0, rl_am = 0.0,
               ma_am = 0.0;
        int f0 = cmp_arr_f32_f64((const float *)b0.contents, ref->out0, ref->n0,
                                 &rl_lm, &ma_lm);
        int f1 = cmp_arr_f32_f64((const float *)b1.contents, ref->out1, ref->n1,
                                 &rl_la, &ma_la);
        int f2 = cmp_arr_f32_f64((const float *)b2.contents, ref->out2, ref->n2,
                                 &rl_am, &ma_am);
        double elbo_rel =
            isfinite(sc0) ? fabs(sc0 - ref->scalar0) / (fabs(ref->scalar0) + 1.0)
                          : INFINITY;
        ok = f0 && f1 && f2 && (rl_lm < 1e-3) && (rl_la < 2e-3) &&
             (rl_am < 3e-3) && (elbo_rel < 2e-4);
        snprintf(buf, buf_sz, "Lm=%.2e La=%.2e am=%.2e elbo=%.2e (%s)", rl_lm,
                 rl_la, rl_am, elbo_rel, ok ? "pass" : "FAIL");
    } else if (st->which == GP_VS_CG_GPU) {
        // 100%-element true pure-double residual ||(K+sn^2 I) X - B||_F / ||B||_F!
        const uint32_t N = st->cg_desc.n, D = st->cg_desc.d, R = st->cg_desc.r;
        const size_t nr = (size_t)N * R;
        const float *sol = (const float *)b0.contents;
        const float *B = (const float *)((side == VS_OURS) ? st->o_in2.contents
                                                           : st->b_in2.contents);
        int fin = 1;
        for (size_t i = 0u; i < nr; i++) {
            if (!isfinite(sol[i])) {
                fin = 0;
                break;
            }
        }
        double rel_res = INFINITY;
        if (fin) {
            double *ax = (double *)malloc(nr * sizeof(double));
            if (ax != NULL) {
                const double sf2 = (double)st->cg_desc.kernel.signal_std *
                                   st->cg_desc.kernel.signal_std;
                const double sn2 = (double)st->cg_desc.kernel.noise_std *
                                   st->cg_desc.kernel.noise_std;
                const float *X_s = (const float *)((side == VS_OURS)
                                                       ? st->o_in0.contents
                                                       : st->b_in0.contents);
                const float *ls_s = (const float *)((side == VS_OURS)
                                                        ? st->o_in1.contents
                                                        : st->b_in1.contents);
                bm_status rc = eval_mvm_f64(X_s, ls_s, sol, N, D, R, sf2, sn2,
                                            ax);
                if (rc == BM_OK) {
                    double r2 = 0.0, b2 = 0.0;
                    for (size_t i = 0u; i < nr; i++) {
                        double d = ax[i] - (double)B[i];
                        r2 += d * d;
                        b2 += (double)B[i] * (double)B[i];
                    }
                    rel_res = sqrt(r2) / (sqrt(b2) + 1e-12);
                }
                free(ax);
            }
        }
        ok = fin && (rel_res <= 5.0 * (double)st->cg_desc.tol);
        snprintf(buf, buf_sz, "res=%.2e it=%u (%s)", rel_res,
                 (side == VS_OURS) ? st->o_iters : st->b_iters,
                 ok ? "pass" : "FAIL");
    } else if (st->which == GP_VS_ACQ_HETERO) {
        double rl = 0.0, ma = 0.0;
        int fin = cmp_arr_f32_f64((const float *)b0.contents, ref->out0,
                                  ref->n0, &rl, &ma);
        uint32_t got_idx = *(const uint32_t *)b1.contents;
        int idx_ok = (got_idx < ref->n0) &&
                     (got_idx == ref->best_idx ||
                      fabs(ref->out0[got_idx] - ref->out0[ref->best_idx]) <
                          2e-4);
        ok = fin && idx_ok && (rl < 2e-4) && (ma < 1e-3);
        snprintf(buf, buf_sz, "rel=%.2e max=%.2e idx=%u (%s)", rl, ma, got_idx,
                 ok ? "pass" : "FAIL");
    }
    *pass_out = ok;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_gp_prepare
// ---------------------------------------------------------------------------

bm_status vs_gp_prepare(const vs_request *request, vs_pair *pair, char *message,
                        size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    bm_status rc = open_gp_vs_metal(message, message_size);
    if (rc != BM_OK) return rc;

    gp_vs_case which;
    int is_hetero = 0;
    if (strcmp(request->name, "gp.hetero.kernel_matern52.f32") == 0) {
        which = GP_VS_KERNEL_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gp.hetero.kernel_mvm.f32") == 0) {
        which = GP_VS_MVM_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.gp.fit_exact_lml.f32") == 0) {
        which = GP_VS_FIT_GPU;
        is_hetero = 0;
    } else if (strcmp(request->name, "gp.hetero.sgpr_fit.f32") == 0) {
        which = GP_VS_SGPR_HETERO;
        is_hetero = 1;
    } else if (strcmp(request->name, "gpu.gp.cg_solve.f32") == 0) {
        which = GP_VS_CG_GPU;
        is_hetero = 0;
    } else if (strcmp(request->name, "gp.hetero.acq_ei.f32") == 0) {
        which = GP_VS_ACQ_HETERO;
        is_hetero = 1;
    } else {
        snprintf(message, message_size, "unknown GP case: %s", request->name);
        return BM_ERR_ARG;
    }

    gp_vs_state *st = (gp_vs_state *)calloc(1u, sizeof(gp_vs_state));
    if (st == NULL) return BM_ERR_MEMORY;
    st->which = which;
    st->is_hetero = is_hetero;

    gp_vs_ref ref;
    memset(&ref, 0, sizeof ref);

    @autoreleasepool {
        rc = bm_gpu_gp_create((__bridge void *)g_gp_vs_dev,
                              (__bridge void *)g_gp_vs_queue,
                              is_hetero ? BM_GP_HETERO : BM_GP_GPU, &st->ctx,
                              message, message_size);
        if (rc != BM_OK) {
            gp_vs_release(st);
            return rc;
        }

        uint64_t rng = 0x4750565300000128ull ^ ((uint64_t)which * 0x9E3779B9ull);
        double ideal_bytes = 0.0, ideal_flops = 0.0;
        size_t est_mem = 0u;

        if (which == GP_VS_KERNEL_HETERO) {
            if (request->dim_count != 3) {
                snprintf(message, message_size,
                         "%s expects NxMxD (3 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t M = (uint32_t)request->dims[1];
            uint32_t D = (uint32_t)request->dims[2];
            if (N == 0u || M == 0u || D == 0u || D > BM_GP_MAX_DIM ||
                request->dims[0] > UINT32_MAX || request->dims[1] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N,M; 1<=D<=%u)",
                         request->name, BM_GP_MAX_DIM);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t nm = 0u, kb = 0u, k4 = 0u, xyb = 0u;
            if (mul_sz_ovf(N, M, &nm) || mul_sz_ovf(nm, 4u, &kb) ||
                mul_sz_ovf(kb, 4u, &k4) ||
                mul_sz_ovf((size_t)N + M, (size_t)D * 16u, &xyb) ||
                add_sz_ovf(k4, xyb, &est_mem) ||
                est_mem > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.25f, 1.0f, 0.0f,
                                      1.0f};
            st->k_desc = (bm_gp_kernel_desc){N, M, D, kp, 0u};
            st->o_in0 = new_shared_buf((size_t)N * D * 4u);
            st->o_in1 = new_shared_buf((size_t)M * D * 4u);
            st->o_in2 = new_shared_buf((size_t)D * 4u);
            st->o_out0 = new_shared_buf(kb);
            st->b_in0 = new_shared_buf((size_t)N * D * 4u);
            st->b_in1 = new_shared_buf((size_t)M * D * 4u);
            st->b_in2 = new_shared_buf((size_t)D * 4u);
            st->b_out0 = new_shared_buf(kb);
            st->sc0 = (float *)malloc((size_t)N * D * 4u);
            st->sc1 = (float *)malloc((size_t)M * D * 4u);
            st->sc2 = (float *)malloc((size_t)N * 4u);
            st->sc3 = (float *)malloc((size_t)M * 4u);
            st->sc4 = (float *)malloc((size_t)GP_VS_GCD_PARTS * M * 4u);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->sc0 || !st->sc1 || !st->sc2 || !st->sc3 || !st->sc4) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *xp = (float *)st->o_in0.contents;
            float *yp = (float *)st->o_in1.contents;
            float *lp = (float *)st->o_in2.contents;
            for (size_t i = 0u; i < (size_t)N * D; i++) {
                xp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (size_t i = 0u; i < (size_t)M * D; i++) {
                yp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t j = 0u; j < D; j++) {
                lp[j] = rand_f32(&rng, 0.7f, 2.0f);
            }
            memcpy(st->b_in0.contents, xp, (size_t)N * D * 4u);
            memcpy(st->b_in1.contents, yp, (size_t)M * D * 4u);
            memcpy(st->b_in2.contents, lp, (size_t)D * 4u);
            ideal_bytes =
                ((double)N * D + (double)M * D + (double)D + (double)N * M) *
                4.0;
            ideal_flops = (double)N * M * (2.0 * (double)D + 14.0);
            rc = build_ref_kernel(st, &ref);
        } else if (which == GP_VS_MVM_HETERO) {
            if (request->dim_count != 3) {
                snprintf(message, message_size,
                         "%s expects NxDxR (3 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            uint32_t R = (uint32_t)request->dims[2];
            if (N == 0u || D == 0u || D > BM_GP_MAX_DIM || R == 0u ||
                R > BM_GP_MAX_MVM_RHS || request->dims[0] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N; 1<=D<=%u; 1<=R<=%u)",
                         request->name, BM_GP_MAX_DIM, BM_GP_MAX_MVM_RHS);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t nd_b = 0u, nr_b = 0u;
            if (mul_sz_ovf(N, (size_t)D * 4u, &nd_b) ||
                mul_sz_ovf(N, (size_t)R * 4u, &nr_b) ||
                add_sz_ovf(nd_b * 4u, nr_b * 6u, &est_mem) ||
                est_mem > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.25f,
                                      1.0f};
            st->mvm_desc = (bm_gp_mvm_desc){N, D, R, kp, 0u};
            st->o_in0 = new_shared_buf(nd_b);
            st->o_in1 = new_shared_buf((size_t)D * 4u);
            st->o_in2 = new_shared_buf(nr_b);
            st->o_out0 = new_shared_buf(nr_b);
            st->b_in0 = new_shared_buf(nd_b);
            st->b_in1 = new_shared_buf((size_t)D * 4u);
            st->b_in2 = new_shared_buf(nr_b);
            st->b_out0 = new_shared_buf(nr_b);
            st->sc0 = (float *)malloc(nd_b);
            st->sc1 = (float *)malloc((size_t)N * 4u);
            st->sc2 =
                (float *)malloc((size_t)GP_VS_GCD_PARTS * 2u * 256u * 512u * 4u);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->sc0 || !st->sc1 || !st->sc2) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *xp = (float *)st->o_in0.contents;
            float *lp = (float *)st->o_in1.contents;
            float *vp = (float *)st->o_in2.contents;
            for (size_t i = 0u; i < (size_t)N * D; i++) {
                xp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t j = 0u; j < D; j++) {
                lp[j] = rand_f32(&rng, 0.8f, 2.0f);
            }
            for (size_t i = 0u; i < (size_t)N * R; i++) {
                vp[i] = rand_f32(&rng, -1.0f, 1.0f);
            }
            memcpy(st->b_in0.contents, xp, (size_t)N * D * 4u);
            memcpy(st->b_in1.contents, lp, (size_t)D * 4u);
            memcpy(st->b_in2.contents, vp, (size_t)N * R * 4u);
            ideal_bytes =
                ((double)N * D + (double)D + 2.0 * (double)N * R) * 4.0;
            ideal_flops =
                (double)N * N * (2.0 * (double)D + 14.0 + 2.0 * (double)R);
            rc = build_ref_mvm(st, &ref);
        } else if (which == GP_VS_FIT_GPU) {
            if (request->dim_count != 2) {
                snprintf(message, message_size,
                         "%s expects NxD (2 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            if (N == 0u || D == 0u || D > BM_GP_MAX_DIM ||
                request->dims[0] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N; 1<=D<=%u)",
                         request->name, BM_GP_MAX_DIM);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t nn = 0u, kb = 0u, k10 = 0u;
            if (mul_sz_ovf(N, N, &nn) || mul_sz_ovf(nn, 4u, &kb) ||
                mul_sz_ovf(kb, 10u, &k10) || k10 > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.25f, 1.0f, 0.35f,
                                      1.0f};
            st->fit_desc = (bm_gp_fit_desc){N, D, kp, 0u};
            st->o_in0 = new_shared_buf((size_t)N * D * 4u);
            st->o_in1 = new_shared_buf((size_t)N * 4u);
            st->o_in2 = new_shared_buf((size_t)D * 4u);
            st->o_out0 = new_shared_buf(kb);
            st->o_out1 = new_shared_buf((size_t)N * 4u);
            st->o_out2 = new_shared_buf((size_t)(2u + D) * 4u);
            st->b_in0 = new_shared_buf((size_t)N * D * 4u);
            st->b_in1 = new_shared_buf((size_t)N * 4u);
            st->b_in2 = new_shared_buf((size_t)D * 4u);
            st->b_out0 = new_shared_buf(kb);
            st->b_out1 = new_shared_buf((size_t)N * 4u);
            st->b_out2 = new_shared_buf((size_t)(2u + D) * 4u);
            st->sc0 = (float *)malloc((size_t)N * D * 4u);
            st->sc1 = (float *)malloc((size_t)N * 4u);
            st->sc2 = (float *)malloc(kb);
            st->sc3 = (float *)malloc(kb);
            size_t aux_n =
                (size_t)N * (D > GP_VS_GCD_PARTS ? D : GP_VS_GCD_PARTS);
            st->sc4 = (float *)malloc(aux_n * 4u);
            st->dsc0 = (double *)malloc((size_t)N * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->o_out1 || !st->o_out2 || !st->b_in0 || !st->b_in1 ||
                !st->b_in2 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->sc0 || !st->sc1 || !st->sc2 || !st->sc3 || !st->sc4 ||
                !st->dsc0) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *xp = (float *)st->o_in0.contents;
            float *yp = (float *)st->o_in1.contents;
            float *lp = (float *)st->o_in2.contents;
            for (size_t i = 0u; i < (size_t)N * D; i++) {
                xp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t i = 0u; i < N; i++) {
                yp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t j = 0u; j < D; j++) {
                lp[j] = rand_f32(&rng, 0.8f, 2.0f);
            }
            memcpy(st->b_in0.contents, xp, (size_t)N * D * 4u);
            memcpy(st->b_in1.contents, yp, (size_t)N * 4u);
            memcpy(st->b_in2.contents, lp, (size_t)D * 4u);
            ideal_bytes = ((double)N * D + (double)N + (double)D +
                           (double)N * N + (double)N + (double)(2u + D)) *
                          4.0;
            ideal_flops = (double)N * N * (2.0 * (double)D + 16.0) +
                          (7.0 / 3.0) * (double)N * N * N +
                          2.0 * (double)N * N * (double)D;
            rc = build_ref_fit(st, &ref);
        } else if (which == GP_VS_SGPR_HETERO) {
            if (request->dim_count != 3) {
                snprintf(message, message_size,
                         "%s expects NxMxD (3 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t M = (uint32_t)request->dims[1];
            uint32_t D = (uint32_t)request->dims[2];
            if (N == 0u || M == 0u || D == 0u || D > BM_GP_MAX_DIM ||
                request->dims[0] > UINT32_MAX || request->dims[1] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N,M; 1<=D<=%u)",
                         request->name, BM_GP_MAX_DIM);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            size_t nd_b = 0u, mm_el = 0u, w_stride = 0u, w_bytes = 0u;
            if (mul_sz_ovf(N, (size_t)D * 4u, &nd_b) ||
                mul_sz_ovf(M, M, &mm_el) ||
                add_sz_ovf((size_t)1024u * D + 1024u + 2u * (size_t)1024u * M,
                           mm_el, &w_stride) ||
                mul_sz_ovf((size_t)GP_VS_GCD_PARTS * 4u, w_stride, &w_bytes) ||
                add_sz_ovf(nd_b * 3u, w_bytes, &est_mem) ||
                est_mem > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.3f,
                                      1.0f};
            st->sgpr_desc =
                (bm_gp_sgpr_desc){N, M, D, BM_GP_SGPR_VFE, kp, 1e-4f, 0u};
            st->o_in0 = new_shared_buf(nd_b);
            st->o_in1 = new_shared_buf((size_t)N * 4u);
            st->o_in2 = new_shared_buf((size_t)M * D * 4u);
            st->o_in3 = new_shared_buf((size_t)D * 4u);
            st->o_out0 = new_shared_buf(mm_el * 4u);
            st->o_out1 = new_shared_buf(mm_el * 4u);
            st->o_out2 = new_shared_buf((size_t)M * 4u);
            st->b_in0 = new_shared_buf(nd_b);
            st->b_in1 = new_shared_buf((size_t)N * 4u);
            st->b_in2 = new_shared_buf((size_t)M * D * 4u);
            st->b_in3 = new_shared_buf((size_t)D * 4u);
            st->b_out0 = new_shared_buf(mm_el * 4u);
            st->b_out1 = new_shared_buf(mm_el * 4u);
            st->b_out2 = new_shared_buf((size_t)M * 4u);
            st->sc0 = (float *)malloc(mm_el * 4u);
            st->sc1 = (float *)malloc((size_t)M * D * 4u);
            st->sc2 = (float *)malloc((size_t)M * 4u);
            st->sc3 = (float *)malloc(w_bytes);
            const size_t d_stride = mm_el + M + 2u;
            st->dsc0 =
                (double *)malloc((size_t)GP_VS_GCD_PARTS * d_stride * 8u);
            st->dsc1 = (double *)malloc((mm_el + M) * 8u);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_out0 || !st->o_out1 || !st->o_out2 || !st->b_in0 ||
                !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->sc0 || !st->sc1 ||
                !st->sc2 || !st->sc3 || !st->dsc0 || !st->dsc1) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *xp = (float *)st->o_in0.contents;
            float *yp = (float *)st->o_in1.contents;
            float *zp = (float *)st->o_in2.contents;
            float *lp = (float *)st->o_in3.contents;
            for (size_t i = 0u; i < (size_t)N * D; i++) {
                xp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t i = 0u; i < N; i++) {
                yp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            // Pick well-spread inducing points from X
            for (uint32_t i = 0u; i < M; i++) {
                uint32_t src = (uint32_t)(((uint64_t)i * N) / M);
                memcpy(zp + (size_t)i * D, xp + (size_t)src * D,
                       (size_t)D * 4u);
            }
            for (uint32_t j = 0u; j < D; j++) {
                lp[j] = rand_f32(&rng, 0.8f, 2.0f);
            }
            memcpy(st->b_in0.contents, xp, (size_t)N * D * 4u);
            memcpy(st->b_in1.contents, yp, (size_t)N * 4u);
            memcpy(st->b_in2.contents, zp, (size_t)M * D * 4u);
            memcpy(st->b_in3.contents, lp, (size_t)D * 4u);
            ideal_bytes = ((double)N * D + (double)N + (double)M * D +
                           (double)D + 2.0 * (double)M * M + (double)M) *
                          4.0;
            ideal_flops = (double)N * M * (2.0 * (double)D + 14.0) +
                          4.0 * (double)N * M * M +
                          (2.0 / 3.0) * (double)M * M * M;
            rc = build_ref_sgpr(st, &ref);
        } else if (which == GP_VS_CG_GPU) {
            if (request->dim_count != 3) {
                snprintf(message, message_size,
                         "%s expects NxDxR (3 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            uint32_t R = (uint32_t)request->dims[2];
            if (N == 0u || D == 0u || D > BM_GP_MAX_DIM || R == 0u ||
                R > BM_GP_MAX_MVM_RHS || request->dims[0] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N; 1<=D<=%u; 1<=R<=%u)",
                         request->name, BM_GP_MAX_DIM, BM_GP_MAX_MVM_RHS);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t prank = (N >= 1024u) ? 32u : 16u;
            if (prank > N) prank = N;
            size_t nd_b = 0u, nr_b = 0u, pc_b = 0u;
            if (mul_sz_ovf(N, (size_t)D * 4u, &nd_b) ||
                mul_sz_ovf(N, (size_t)R * 4u, &nr_b) ||
                mul_sz_ovf(N, (size_t)(prank + 1u) * 4u, &pc_b) ||
                add_sz_ovf(nd_b * 4u, nr_b * 10u, &est_mem) ||
                add_sz_ovf(est_mem, pc_b, &est_mem) ||
                est_mem > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            bm_gp_kernel_params kp = {BM_GP_KERNEL_MATERN52, 1.2f, 1.0f, 0.5f,
                                      1.0f};
            st->cg_desc = (bm_gp_cg_desc){N, D, R, kp, prank, 40u, 1e-4f, 0u};
            st->o_in0 = new_shared_buf(nd_b);
            st->o_in1 = new_shared_buf((size_t)D * 4u);
            st->o_in2 = new_shared_buf(nr_b);
            st->o_out0 = new_shared_buf(nr_b);
            st->b_in0 = new_shared_buf(nd_b);
            st->b_in1 = new_shared_buf((size_t)D * 4u);
            st->b_in2 = new_shared_buf(nr_b);
            st->b_out0 = new_shared_buf(nr_b);
            st->sc0 = (float *)malloc(nd_b);
            st->sc1 = (float *)malloc(((size_t)N + 4u * (size_t)N * R) * 4u);
            st->sc2 =
                (float *)malloc((size_t)GP_VS_GCD_PARTS * 2u * 256u * 512u * 4u);
            size_t pc_el = (size_t)N * (prank + 1u) + (size_t)prank * prank +
                           (size_t)prank * R;
            st->sc3 = (float *)malloc(pc_el * 4u);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->sc0 || !st->sc1 || !st->sc2 || !st->sc3) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *xp = (float *)st->o_in0.contents;
            float *lp = (float *)st->o_in1.contents;
            float *bp = (float *)st->o_in2.contents;
            for (size_t i = 0u; i < (size_t)N * D; i++) {
                xp[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            for (uint32_t j = 0u; j < D; j++) {
                lp[j] = rand_f32(&rng, 0.8f, 2.0f);
            }
            for (size_t i = 0u; i < (size_t)N * R; i++) {
                bp[i] = rand_f32(&rng, -1.0f, 1.0f);
            }
            memcpy(st->b_in0.contents, xp, (size_t)N * D * 4u);
            memcpy(st->b_in1.contents, lp, (size_t)D * 4u);
            memcpy(st->b_in2.contents, bp, (size_t)N * R * 4u);
            ideal_bytes =
                ((double)N * D + (double)D + 2.0 * (double)N * R) * 4.0;
            // ideal_flops updated with measured iters below!
            rc = BM_OK;
        } else {
            // GP_VS_ACQ_HETERO: N_cand x q
            if (request->dim_count != 2) {
                snprintf(message, message_size,
                         "%s expects N_cand x q (2 dims)", request->name);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            uint32_t N = (uint32_t)request->dims[0];
            uint32_t Q = (uint32_t)request->dims[1];
            if (N == 0u || Q == 0u || Q > BM_GP_MAX_Q ||
                request->dims[0] > UINT32_MAX) {
                snprintf(message, message_size,
                         "%s: invalid dimensions (1<=N_cand; 1<=q<=%u)",
                         request->name, BM_GP_MAX_Q);
                gp_vs_release(st);
                return BM_ERR_ARG;
            }
            const uint32_t n_mc = (Q > 1u) ? 128u : 0u;
            size_t mu_b = 0u, vc_b = 0u, sc_b = 0u;
            if (mul_sz_ovf(N, (size_t)Q * 4u, &mu_b) ||
                mul_sz_ovf(N, (size_t)Q * Q * 4u, &vc_b) ||
                mul_sz_ovf(N, 4u, &sc_b) ||
                add_sz_ovf(mu_b * 2u, vc_b * 2u, &est_mem) ||
                add_sz_ovf(est_mem, sc_b * 4u, &est_mem) ||
                est_mem > GP_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size,
                         "%s: shape exceeds 6 GiB memory budget", request->name);
                gp_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->acq_desc = (bm_gp_acq_desc){
                N,
                Q,
                (Q == 1u) ? BM_GP_ACQ_LOG_EI : BM_GP_ACQ_QEI,
                1.25f,
                0.0f,
                2.0f,
                n_mc,
                0x128A01ull,
                0u};
            st->o_in0 = new_shared_buf(mu_b);
            st->o_in1 = new_shared_buf(vc_b);
            st->o_out0 = new_shared_buf(sc_b);
            st->o_out1 = new_shared_buf(64u);
            st->b_in0 = new_shared_buf(mu_b);
            st->b_in1 = new_shared_buf(vc_b);
            st->b_out0 = new_shared_buf(sc_b);
            st->b_out1 = new_shared_buf(64u);
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1) {
                gp_vs_release(st);
                return BM_ERR_MEMORY;
            }
            if (Q == 1u) {
                st->sc0 = (float *)malloc((size_t)GP_VS_GCD_PARTS * 2u * 4096u *
                                          4u);
                if (!st->sc0) {
                    gp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            } else {
                // Pre-generate exact antithetic Philox4x32-10 Z[n_mc, Q] for baselines
                st->b_aux0 = new_shared_buf((size_t)n_mc * Q * 4u);
                if (!st->b_aux0) {
                    gp_vs_release(st);
                    return BM_ERR_MEMORY;
                }
                float *Zp = (float *)st->b_aux0.contents;
                uint32_t half = (n_mc + 1u) / 2u;
                for (uint32_t s = 0u; s < half; s++) {
                    for (uint32_t g = 0u; g * 4u < Q; g++) {
                        double z4[4];
                        vs_philox_bm4_f64(s, g, st->acq_desc.seed, z4);
                        for (uint32_t k = 0u; k < 4u && g * 4u + k < Q; k++) {
                            Zp[(size_t)(2u * s) * Q + g * 4u + k] =
                                (float)z4[k];
                            if (2u * s + 1u < n_mc) {
                                Zp[(size_t)(2u * s + 1u) * Q + g * 4u + k] =
                                    -(float)z4[k];
                            }
                        }
                    }
                }
            }
            float *mp = (float *)st->o_in0.contents;
            float *vp = (float *)st->o_in1.contents;
            if (Q == 1u) {
                for (uint32_t i = 0u; i < N; i++) {
                    mp[i] = rand_f32(&rng, -6.0f, 3.0f);
                    vp[i] = rand_f32(&rng, 0.05f, 2.0f);
                }
                ideal_bytes = 3.0 * (double)N * 4.0;
                ideal_flops = 24.0 * (double)N;
            } else {
                float lg[BM_GP_MAX_Q * BM_GP_MAX_Q];
                for (uint32_t c = 0u; c < N; c++) {
                    float *mc = mp + (size_t)c * Q;
                    float *cov = vp + (size_t)c * Q * Q;
                    memset(lg, 0, (size_t)Q * Q * 4u);
                    for (uint32_t i = 0u; i < Q; i++) {
                        mc[i] = rand_f32(&rng, -1.0f, 2.5f);
                        lg[i * Q + i] = rand_f32(&rng, 0.35f, 1.2f);
                        for (uint32_t j = 0u; j < i; j++) {
                            lg[i * Q + j] = rand_f32(&rng, -0.25f, 0.25f);
                        }
                    }
                    // Symmetric SPD covariance Sigma = L * L^T
                    for (uint32_t r = 0u; r < Q; r++) {
                        for (uint32_t col = 0u; col <= r; col++) {
                            float s = 0.0f;
                            for (uint32_t k = 0u; k <= col; k++) {
                                s = fmaf(lg[r * Q + k], lg[col * Q + k], s);
                            }
                            cov[r * Q + col] = s;
                            cov[col * Q + r] = s;
                        }
                    }
                }
                ideal_bytes =
                    (double)N * ((double)Q + (double)Q * Q + 1.0) * 4.0;
                ideal_flops = (double)N * ((1.0 / 3.0) * Q * Q * Q +
                                           (double)n_mc *
                                               ((double)Q * (Q + 1.0) +
                                                4.0 * (double)Q));
            }
            memcpy(st->b_in0.contents, mp, mu_b);
            memcpy(st->b_in1.contents, vp, vc_b);
            rc = build_ref_acq(st, &ref);
        }

        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: reference build failed (%s)", request->name,
                     bm_status_str(rc));
            gp_vs_release(st);
            return rc;
        }

        // Assemble candidate baselines
        NSMutableArray<BMVsGpCand *> *cands = [NSMutableArray new];
        if (which == GP_VS_KERNEL_HETERO) {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = @"accel.sgemm.vforce";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            BMVsGpCand *cg = [BMVsGpCand new];
            cg.name = @"gcd.10c";
            cg.kind = GP_CAND_GCD10;
            [cands addObject:cg];
            build_kernel_mpsg_cands(st, cands);
        } else if (which == GP_VS_MVM_HETERO) {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = @"accel.tiled";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            build_mvm_mpsg_cands(st, cands);
        } else if (which == GP_VS_FIT_GPU) {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = @"accel.newlapack";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            build_fit_mps_cands(st, cands);
        } else if (which == GP_VS_SGPR_HETERO) {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = @"accel.tiled";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            build_sgpr_mpsg_cands(st, cands);
        } else if (which == GP_VS_CG_GPU) {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = @"accel.pcg";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            build_cg_mpsg_cands(st, cands);
        } else {
            BMVsGpCand *ca = [BMVsGpCand new];
            ca.name = (st->acq_desc.q == 1u) ? @"vforce.gcd10" : @"gcd.10c";
            ca.kind = GP_CAND_ACCEL;
            [cands addObject:ca];
            build_acq_mpsg_cands(st, cands);
        }

        // Verify and trial every candidate baseline
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        int trial_cnt = 0;

        BMVsGpCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsGpCand *cand in cands) {
            if (run_cand_once(st, cand, 0) != BM_OK) continue;
            int pass = 0;
            char tmp_chk[160] = {0};
            verify_side(st, &ref, VS_BASE, 0, &pass, tmp_chk, sizeof tmp_chk);
            if (!pass) continue;
            double wns = 0.0;
            if (trial_cand(st, cand, 0, &wns) != BM_OK) continue;
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            gp_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning GPU baseline
        if (winner.kind == GP_CAND_MPSGRAPH ||
            winner.kind == GP_CAND_MPSGRAPH_TILED ||
            winner.kind == GP_CAND_MPS_CHOL ||
            winner.kind == GP_CAND_MPSG_PCG) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;

        // Warm up our engine (calibrates adaptive split on HETERO)
        for (int w = 0; w < (st->is_hetero ? 6 : 2); w++) {
            rc = run_ours_once(st, 0);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                gp_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides + --corrupt injection
        rc = run_ours_once(st, 1);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: final check run failed (%s)", request->name,
                     bm_status_str(rc));
            gp_vs_release(st);
            return rc;
        }

        if (which == GP_VS_CG_GPU) {
            uint32_t it_ref = st->o_iters > 0u ? st->o_iters : 1u;
            ideal_flops = (double)it_ref * (double)st->cg_desc.n *
                          (double)st->cg_desc.n *
                          (2.0 * (double)st->cg_desc.d + 14.0 +
                           2.0 * (double)st->cg_desc.r);
        }

        verify_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                    &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                    sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns)
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int oc = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rc_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rc_cnt++] = i;
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int tmp = rem[a];
                    rem[a] = rem[b];
                    rem[b] = tmp;
                }
            }
        }
        for (int k = 0; k < rc_cnt; k++) order[oc++] = rem[k];
        size_t pos = 0u;
        for (int k = 0; k < oc; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = gp_vs_sample;
        pair->release = gp_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
