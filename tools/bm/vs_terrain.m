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

#include <baremetal/status.h>
#include <baremetal/terrain.h>
#include <baremetal/timing.h>

#define RVS_CPU_THREADS 10u
#define RVS_TRIAL_SAMPLES 3
#define RVS_TRIAL_WARM_NS 15000000ull
#define RVS_SPIN_TIMEOUT_NS 60000000000ull
#define RVS_MAX_CANDS 8
#define RVS_MAX_RAM_BYTES (6ull << 30)
#define RVS_PI 3.14159265358979323846264338327950288
#define RVS_TWO_PI 6.28318530717958647692528676655900577
#define RVS_DEG2RAD (RVS_PI / 180.0)
#define RVS_RAD2DEG (180.0 / RVS_PI)

typedef enum rvs_kind {
    RVS_HETERO_GEOD = 0,
    RVS_HETERO_MORPH = 1,
    RVS_GPU_FILL = 2,
    RVS_GPU_FLOW = 3,
    RVS_HETERO_VIEW = 4,
    RVS_HETERO_PIP = 5,
} rvs_kind;

typedef enum rvs_cand {
    RC_GCD_10C = 0,
    RC_VFORCE_10C = 1,
    RC_VDSP_10C = 2,
    RC_BARNES_1T = 3,
    RC_KAHN_1T = 4,
    RC_GCD_HIZ = 5,
    RC_GCD_AABB = 6,
    RC_MPSG_L1 = 7,
    RC_MPSG_L0 = 8,
    RC_MPSG_EXL1 = 9,
    RC_MPSG_EXL0 = 10,
} rvs_cand;

static id<MTLDevice> g_rvs_dev;
static id<MTLCommandQueue> g_rvs_q;
static id<MTLSharedEvent> g_rvs_ev;
static uint64_t g_rvs_sig;

static bm_status rvs_open_metal(char *message, size_t message_size)
{
    if (g_rvs_dev != nil) return BM_OK;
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
    g_rvs_dev = dev;
    g_rvs_q = q;
    g_rvs_ev = ev;
    return BM_OK;
}

static const char *rvs_cand_name(rvs_cand c)
{
    switch (c) {
    case RC_GCD_10C: return "gcd.10c";
    case RC_VFORCE_10C: return "vforce.10c";
    case RC_VDSP_10C: return "vdsp.10c";
    case RC_BARNES_1T: return "barnes.1t";
    case RC_KAHN_1T: return "kahn.1t";
    case RC_GCD_HIZ: return "gcd.hiz";
    case RC_GCD_AABB: return "gcd.aabb";
    case RC_MPSG_L1: return "mpsg.l1.ev";
    case RC_MPSG_L0: return "mpsg.l0.ev";
    case RC_MPSG_EXL1: return "mpsg.exl1";
    case RC_MPSG_EXL0: return "mpsg.exl0";
    }
    return "unknown";
}

static inline uint64_t rvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rvs_u01(uint64_t *st)
{
    return (double)(rvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int rvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double rvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> rvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_rvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_terrain_buf rvs_buf(id<MTLBuffer> b)
{
    return (bm_terrain_buf){(__bridge void *)b, 0u};
}

static bm_status rvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_rvs_sig;
    [mcb encodeSignalEvent:g_rvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_rvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > RVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct rvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} rvs_mps_bundle;

typedef struct rvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} rvs_mps_args;

static void rvs_mps_bundle_clear(rvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void rvs_mps_args_clear(rvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int rvs_bundle_compile(rvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    rvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_rvs_dev];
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
        rvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        rvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int rvs_args_bind(rvs_mps_args *a, const rvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    rvs_mps_args_clear(a);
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

static bm_status rvs_mps_run(const rvs_mps_bundle *b, const rvs_mps_args *a,
                             rvs_cand cand)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_rvs_q commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb = [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        if (cand == RC_MPSG_L1 || cand == RC_MPSG_L0) {
            [b->g encodeToCommandBuffer:mcb
                                  feeds:a->feeds
                       targetOperations:nil
                      resultsDictionary:a->results
                    executionDescriptor:(cand == RC_MPSG_L1 ? b->ed_l1 : b->ed_l0)];
        } else {
            MPSGraphExecutable *ex = (cand == RC_MPSG_EXL1) ? b->ex_l1 : b->ex_l0;
            NSArray<MPSGraphTensorData *> *inA =
                (cand == RC_MPSG_EXL1) ? a->ex_l1_in : a->ex_l0_in;
            NSArray<MPSGraphTensorData *> *outA =
                (cand == RC_MPSG_EXL1) ? a->ex_l1_out : a->ex_l0_out;
            [ex encodeToCommandBuffer:mcb
                          inputsArray:inA
                         resultsArray:outA
                  executionDescriptor:nil];
        }
        return rvs_wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Synthetic DEM & Geodesic / Polygon Generators + Exact References
// ---------------------------------------------------------------------------

static void rvs_make_dem(float *dem, uint32_t H, uint32_t Wd, uint64_t seed)
{
    uint64_t st = seed;
    for (uint32_t y = 0u; y < H; y++) {
        double ny = (double)y / (double)(H - 1u);
        for (uint32_t x = 0u; x < Wd; x++) {
            double nx = (double)x / (double)(Wd - 1u);
            double ridge = 320.0 * sin(RVS_PI * nx) * sin(RVS_PI * ny) +
                           110.0 * sin(5.0 * RVS_PI * nx + 0.4) * cos(4.0 * RVS_PI * ny) +
                           45.0 * cos(11.0 * RVS_PI * nx) * sin(9.0 * RVS_PI * ny);
            double d1 = hypot(nx - 0.35, ny - 0.40);
            double d2 = hypot(nx - 0.68, ny - 0.62);
            double d3 = hypot(nx - 0.50, ny - 0.25);
            double craters = -160.0 * exp(-d1 * d1 / 0.006) -
                             130.0 * exp(-d2 * d2 / 0.005) -
                             90.0 * exp(-d3 * d3 / 0.004);
            double noise = 6.0 * (rvs_u01(&st) - 0.5);
            dem[(size_t)y * Wd + x] = (float)(400.0 + ridge + craters + noise);
        }
    }
}

static double rvs_wgs84_ref_d(double lat1, double lon1, double lat2, double lon2)
{
    const double a = BM_TERRAIN_WGS84_A, f = BM_TERRAIN_WGS84_F;
    const double b = a * (1.0 - f);
    const double omf = 1.0 - f;
    const double ep2 = (f * (2.0 - f)) / (omf * omf);
    double dl = remainder(lon2 - lon1, 360.0);
    if (dl <= -180.0) dl += 360.0;
    if (dl > 180.0) dl -= 360.0;
    if (lat1 == lat2 && dl == 0.0) return 0.0;
    double U1 = atan(omf * tan(lat1 * RVS_DEG2RAD));
    double U2 = atan(omf * tan(lat2 * RVS_DEG2RAD));
    double sU1 = sin(U1), cU1 = cos(U1), sU2 = sin(U2), cU2 = cos(U2);
    double L = fabs(dl) * RVS_DEG2RAD;
    double lam = L, sinS = 0.0, cosS = 1.0, sig = 0.0, c2a = 1.0, c2m = 0.0;
    for (int it = 0; it < 40; it++) {
        double sL = sin(lam), cL = cos(lam);
        double shl = sin(0.5 * lam);
        double t1 = cU2 * sL;
        double t2 = sin(U2 - U1) + 2.0 * sU1 * cU2 * shl * shl;
        sinS = hypot(t1, t2);
        if (sinS == 0.0) return 0.0;
        cosS = sU1 * sU2 + cU1 * cU2 * cL;
        sig = atan2(sinS, cosS);
        double sA = (cU1 * cU2 * sL) / sinS;
        c2a = fmax(0.0, 1.0 - sA * sA);
        c2m = c2a > 1e-18 ? (cosS - 2.0 * sU1 * sU2 / c2a) : 0.0;
        double C = (f / 16.0) * c2a * (4.0 + f * (4.0 - 3.0 * c2a));
        double lp = lam;
        lam = L + (1.0 - C) * f * sA * (sig + C * sinS * (c2m + C * cosS * (-1.0 + 2.0 * c2m * c2m)));
        if (fabs(lam - lp) <= 1e-12) break;
    }
    double u2 = ep2 * c2a;
    double A = 1.0 + (u2 / 16384.0) * (4096.0 + u2 * (-768.0 + u2 * (320.0 - 175.0 * u2)));
    double B = (u2 / 1024.0) * (256.0 + u2 * (-128.0 + u2 * (74.0 - 47.0 * u2)));
    double dsig = B * sinS * (c2m + 0.25 * B * (cosS * (-1.0 + 2.0 * c2m * c2m) - (B / 6.0) * c2m * (-3.0 + 4.0 * sinS * sinS) * (-3.0 + 4.0 * c2m * c2m)));
    return b * A * (sig - dsig);
}

// ---------------------------------------------------------------------------
// Case 1: terrain.hetero.geodesic.f32
// ---------------------------------------------------------------------------

typedef struct rvs_geod_state {
    uint32_t M, N;
    bm_terrain_geodesic_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> pa_o, pb_o, dist_o;
    id<MTLBuffer> pa_b, pb_b, dist_b;
    // Precomputed reduced-lat tables for vForce & MPSGraph baselines
    id<MTLBuffer> m_sU1, m_cU1, m_U1, m_L1;
    id<MTLBuffer> m_sU2, m_cU2, m_U2, m_L2;
    float *vf_tmp; // per-thread zero-malloc scratch for vForce (10 * 10 * N floats)
    int has_mps;
    rvs_mps_bundle mb;
    rvs_mps_args ma;
} rvs_geod_state;

static void rvs_geod_free(rvs_geod_state *g)
{
    if (g->ctx) { bm_gpu_terrain_free(g->ctx); g->ctx = NULL; }
    free(g->vf_tmp); g->vf_tmp = NULL;
    rvs_mps_args_clear(&g->ma);
    rvs_mps_bundle_clear(&g->mb);
    g->pa_o = nil; g->pb_o = nil; g->dist_o = nil;
    g->pa_b = nil; g->pb_b = nil; g->dist_b = nil;
    g->m_sU1 = nil; g->m_cU1 = nil; g->m_U1 = nil; g->m_L1 = nil;
    g->m_sU2 = nil; g->m_cU2 = nil; g->m_U2 = nil; g->m_L2 = nil;
}

static void rvs_geod_run_gcd(const rvs_geod_state *g)
{
    const float *pa = (const float *)g->pa_b.contents;
    const float *pb = (const float *)g->pb_b.contents;
    float *dst = (float *)g->dist_b.contents;
    const uint32_t M = g->M, N = g->N;
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)M * t) / RVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)M * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t i = r0; i < r1; i++) {
            double la1 = pa[2u * i], lo1 = pa[2u * i + 1u];
            float *row = dst + (size_t)i * N;
            for (uint32_t j = 0u; j < N; j++) {
                row[j] = (float)rvs_wgs84_ref_d(la1, lo1, pb[2u * j], pb[2u * j + 1u]);
            }
        }
    });
}

static void rvs_geod_run_vforce(const rvs_geod_state *g)
{
    const float *sU1 = (const float *)g->m_sU1.contents;
    const float *cU1 = (const float *)g->m_cU1.contents;
    const float *U1 = (const float *)g->m_U1.contents;
    const float *L1 = (const float *)g->m_L1.contents;
    const float *sU2 = (const float *)g->m_sU2.contents;
    const float *cU2 = (const float *)g->m_cU2.contents;
    const float *U2 = (const float *)g->m_U2.contents;
    const float *L2 = (const float *)g->m_L2.contents;
    float *dst = (float *)g->dist_b.contents;
    const uint32_t M = g->M, N = g->N;
    const int n_i = (int)N;
    const float f = (float)BM_TERRAIN_WGS84_F;
    const float b = (float)(BM_TERRAIN_WGS84_A * (1.0 - BM_TERRAIN_WGS84_F));
    const float ep2 = (float)((BM_TERRAIN_WGS84_F * (2.0 - BM_TERRAIN_WGS84_F)) /
                              ((1.0 - BM_TERRAIN_WGS84_F) * (1.0 - BM_TERRAIN_WGS84_F)));
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t r0 = (uint32_t)(((uint64_t)M * t) / RVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)M * (t + 1u)) / RVS_CPU_THREADS);
        float *buf = g->vf_tmp + (size_t)t * 10u * N;
        float *lam = buf + 0u * N, *sL = buf + 1u * N, *cL = buf + 2u * N;
        float *shl = buf + 3u * N, *chl = buf + 4u * N, *sinS = buf + 5u * N;
        float *cosS = buf + 6u * N, *sig = buf + 7u * N, *sin_dU = buf + 8u * N;
        float *Lv = buf + 9u * N;
        for (uint32_t i = r0; i < r1; i++) {
            float su1 = sU1[i], cu1 = cU1[i], u1 = U1[i], l1 = L1[i];
            for (uint32_t j = 0u; j < N; j++) {
                float d = L2[j] - l1;
                if (d > (float)RVS_PI) d -= (float)RVS_TWO_PI;
                if (d < -(float)RVS_PI) d += (float)RVS_TWO_PI;
                Lv[j] = fabsf(d);
                lam[j] = Lv[j];
                sin_dU[j] = U2[j] - u1;
            }
            vvsinf(sin_dU, sin_dU, &n_i);
            for (int it = 0; it < 4; it++) {
                vvsincosf(sL, cL, lam, &n_i);
                for (uint32_t j = 0u; j < N; j++) shl[j] = 0.5f * lam[j];
                vvsincosf(shl, chl, shl, &n_i);
                for (uint32_t j = 0u; j < N; j++) {
                    float t1 = cU2[j] * sL[j];
                    float t2 = sin_dU[j] + 2.0f * su1 * cU2[j] * shl[j] * shl[j];
                    sinS[j] = t1 * t1 + t2 * t2;
                    cosS[j] = su1 * sU2[j] + cu1 * cU2[j] * cL[j];
                }
                vvsqrtf(sinS, sinS, &n_i);
                vvatan2f(sig, sinS, cosS, &n_i);
                for (uint32_t j = 0u; j < N; j++) {
                    float ss = sinS[j];
                    if (ss < 1e-12f) continue;
                    float sa = (cu1 * cU2[j] * sL[j]) / ss;
                    float c2a = fmaxf(0.0f, 1.0f - sa * sa);
                    float c2m = c2a > 1e-12f ? (cosS[j] - 2.0f * su1 * sU2[j] / c2a) : 0.0f;
                    float C = (f * 0.0625f) * c2a * (4.0f + f * (4.0f - 3.0f * c2a));
                    lam[j] = Lv[j] + (1.0f - C) * f * sa *
                                         (sig[j] + C * ss * (c2m + C * cosS[j] * (-1.0f + 2.0f * c2m * c2m)));
                }
            }
            float *row = dst + (size_t)i * N;
            for (uint32_t j = 0u; j < N; j++) {
                float ss = sinS[j];
                if (ss < 1e-12f) { row[j] = 0.0f; continue; }
                float sa = (cu1 * cU2[j] * sL[j]) / ss;
                float c2a = fmaxf(0.0f, 1.0f - sa * sa);
                float c2m = c2a > 1e-12f ? (cosS[j] - 2.0f * su1 * sU2[j] / c2a) : 0.0f;
                float u2 = ep2 * c2a;
                float A = 1.0f + (u2 / 16384.0f) * (4096.0f + u2 * (-768.0f + u2 * (320.0f - 175.0f * u2)));
                float B = (u2 / 1024.0f) * (256.0f + u2 * (-128.0f + u2 * (74.0f - 47.0f * u2)));
                float dsig = B * ss * (c2m + 0.25f * B * (cosS[j] * (-1.0f + 2.0f * c2m * c2m) - (B / 6.0f) * c2m * (-3.0f + 4.0f * ss * ss) * (-3.0f + 4.0f * c2m * c2m)));
                row[j] = b * A * (sig[j] - dsig);
            }
        }
    });
}

static int rvs_geod_build_mps(rvs_geod_state *g)
{
    // Cap MPSGraph at <= 2048x2048 to keep peak MPSGraph internal intermediates within 6 GiB
    if ((uint64_t)g->M * g->N > 4194304ull) return 0;
    @autoreleasepool {
        MPSGraph *gr = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *shA = @[@(g->M), @1];
        NSArray<NSNumber *> *shB = @[@1, @(g->N)];
        MPSGraphTensor *sU1 = [gr placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"sU1"];
        MPSGraphTensor *cU1 = [gr placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"cU1"];
        MPSGraphTensor *U1 = [gr placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"U1"];
        MPSGraphTensor *L1 = [gr placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"L1"];
        MPSGraphTensor *sU2 = [gr placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"sU2"];
        MPSGraphTensor *cU2 = [gr placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"cU2"];
        MPSGraphTensor *U2 = [gr placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"U2"];
        MPSGraphTensor *L2 = [gr placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"L2"];

        MPSGraphTensor *c_pi = [gr constantWithScalar:RVS_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2pi = [gr constantWithScalar:RVS_TWO_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_half = [gr constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_two = [gr constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_one = [gr constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_zero = [gr constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_eps = [gr constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_f = [gr constantWithScalar:BM_TERRAIN_WGS84_F dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_f16 = [gr constantWithScalar:(BM_TERRAIN_WGS84_F / 16.0) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_4 = [gr constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_3 = [gr constantWithScalar:3.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_m1 = [gr constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *dL = [gr subtractionWithPrimaryTensor:L2 secondaryTensor:L1 name:nil];
        // wrap dL into [-pi, pi]
        MPSGraphTensor *dL_gt = [gr greaterThanWithPrimaryTensor:dL secondaryTensor:c_pi name:nil];
        dL = [gr selectWithPredicateTensor:dL_gt truePredicateTensor:[gr subtractionWithPrimaryTensor:dL secondaryTensor:c_2pi name:nil] falsePredicateTensor:dL name:nil];
        MPSGraphTensor *dL_lt = [gr lessThanWithPrimaryTensor:dL secondaryTensor:[gr negativeWithTensor:c_pi name:nil] name:nil];
        dL = [gr selectWithPredicateTensor:dL_lt truePredicateTensor:[gr additionWithPrimaryTensor:dL secondaryTensor:c_2pi name:nil] falsePredicateTensor:dL name:nil];
        MPSGraphTensor *L = [gr absoluteWithTensor:dL name:nil];

        MPSGraphTensor *sin_dU = [gr sinWithTensor:[gr subtractionWithPrimaryTensor:U2 secondaryTensor:U1 name:nil] name:nil];
        MPSGraphTensor *s1s2 = [gr multiplicationWithPrimaryTensor:sU1 secondaryTensor:sU2 name:nil];
        MPSGraphTensor *c1c2 = [gr multiplicationWithPrimaryTensor:cU1 secondaryTensor:cU2 name:nil];
        MPSGraphTensor *two_s1c2 = [gr multiplicationWithPrimaryTensor:c_two secondaryTensor:[gr multiplicationWithPrimaryTensor:sU1 secondaryTensor:cU2 name:nil] name:nil];

        MPSGraphTensor *lam = L;
        MPSGraphTensor *sinS = nil, *cosS = nil, *sig = nil, *c2a = nil, *c2m = nil;
        for (int it = 0; it < 4; it++) {
            MPSGraphTensor *sL = [gr sinWithTensor:lam name:nil];
            MPSGraphTensor *cL = [gr cosWithTensor:lam name:nil];
            MPSGraphTensor *shl = [gr sinWithTensor:[gr multiplicationWithPrimaryTensor:c_half secondaryTensor:lam name:nil] name:nil];
            MPSGraphTensor *t1 = [gr multiplicationWithPrimaryTensor:cU2 secondaryTensor:sL name:nil];
            MPSGraphTensor *t2 = [gr additionWithPrimaryTensor:sin_dU secondaryTensor:[gr multiplicationWithPrimaryTensor:two_s1c2 secondaryTensor:[gr squareWithTensor:shl name:nil] name:nil] name:nil];
            sinS = [gr squareRootWithTensor:[gr additionWithPrimaryTensor:[gr squareWithTensor:t1 name:nil] secondaryTensor:[gr squareWithTensor:t2 name:nil] name:nil] name:nil];
            cosS = [gr additionWithPrimaryTensor:s1s2 secondaryTensor:[gr multiplicationWithPrimaryTensor:c1c2 secondaryTensor:cL name:nil] name:nil];
            sig = [gr atan2WithPrimaryTensor:sinS secondaryTensor:cosS name:nil];
            MPSGraphTensor *sinS_safe = [gr maximumWithPrimaryTensor:sinS secondaryTensor:c_eps name:nil];
            MPSGraphTensor *sA = [gr divisionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:c1c2 secondaryTensor:sL name:nil] secondaryTensor:sinS_safe name:nil];
            c2a = [gr maximumWithPrimaryTensor:c_zero secondaryTensor:[gr subtractionWithPrimaryTensor:c_one secondaryTensor:[gr squareWithTensor:sA name:nil] name:nil] name:nil];
            MPSGraphTensor *c2a_safe = [gr maximumWithPrimaryTensor:c2a secondaryTensor:c_eps name:nil];
            c2m = [gr subtractionWithPrimaryTensor:cosS secondaryTensor:[gr divisionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:c_two secondaryTensor:s1s2 name:nil] secondaryTensor:c2a_safe name:nil] name:nil];
            MPSGraphTensor *C = [gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:c_f16 secondaryTensor:c2a name:nil] secondaryTensor:[gr additionWithPrimaryTensor:c_4 secondaryTensor:[gr multiplicationWithPrimaryTensor:c_f secondaryTensor:[gr subtractionWithPrimaryTensor:c_4 secondaryTensor:[gr multiplicationWithPrimaryTensor:c_3 secondaryTensor:c2a name:nil] name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *c2m2 = [gr squareWithTensor:c2m name:nil];
            MPSGraphTensor *inner = [gr additionWithPrimaryTensor:c2m secondaryTensor:[gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:C secondaryTensor:cosS name:nil] secondaryTensor:[gr additionWithPrimaryTensor:c_m1 secondaryTensor:[gr multiplicationWithPrimaryTensor:c_two secondaryTensor:c2m2 name:nil] name:nil] name:nil] name:nil];
            lam = [gr additionWithPrimaryTensor:L secondaryTensor:[gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:[gr subtractionWithPrimaryTensor:c_one secondaryTensor:C name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:c_f secondaryTensor:sA name:nil] name:nil] secondaryTensor:[gr additionWithPrimaryTensor:sig secondaryTensor:[gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:C secondaryTensor:sinS name:nil] secondaryTensor:inner name:nil] name:nil] name:nil] name:nil];
        }
        double ep2 = (BM_TERRAIN_WGS84_F * (2.0 - BM_TERRAIN_WGS84_F)) /
                     ((1.0 - BM_TERRAIN_WGS84_F) * (1.0 - BM_TERRAIN_WGS84_F));
        double b_val = BM_TERRAIN_WGS84_A * (1.0 - BM_TERRAIN_WGS84_F);
        MPSGraphTensor *u2 = [gr multiplicationWithPrimaryTensor:[gr constantWithScalar:ep2 dataType:MPSDataTypeFloat32] secondaryTensor:c2a name:nil];
        MPSGraphTensor *A = [gr additionWithPrimaryTensor:c_one secondaryTensor:[gr multiplicationWithPrimaryTensor:[gr divisionWithPrimaryTensor:u2 secondaryTensor:[gr constantWithScalar:16384.0 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:[gr additionWithPrimaryTensor:[gr constantWithScalar:4096.0 dataType:MPSDataTypeFloat32] secondaryTensor:[gr multiplicationWithPrimaryTensor:u2 secondaryTensor:[gr additionWithPrimaryTensor:[gr constantWithScalar:-768.0 dataType:MPSDataTypeFloat32] secondaryTensor:[gr multiplicationWithPrimaryTensor:u2 secondaryTensor:[gr constantWithScalar:320.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *B = [gr multiplicationWithPrimaryTensor:[gr divisionWithPrimaryTensor:u2 secondaryTensor:[gr constantWithScalar:1024.0 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:[gr additionWithPrimaryTensor:[gr constantWithScalar:256.0 dataType:MPSDataTypeFloat32] secondaryTensor:[gr multiplicationWithPrimaryTensor:u2 secondaryTensor:[gr constantWithScalar:-128.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
        MPSGraphTensor *c2m2 = [gr squareWithTensor:c2m name:nil];
        MPSGraphTensor *dsig = [gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:B secondaryTensor:sinS name:nil] secondaryTensor:[gr additionWithPrimaryTensor:c2m secondaryTensor:[gr multiplicationWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:[gr constantWithScalar:0.25 dataType:MPSDataTypeFloat32] secondaryTensor:B name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:cosS secondaryTensor:[gr additionWithPrimaryTensor:c_m1 secondaryTensor:[gr multiplicationWithPrimaryTensor:c_two secondaryTensor:c2m2 name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *dist = [gr multiplicationWithPrimaryTensor:[gr constantWithScalar:b_val dataType:MPSDataTypeFloat32] secondaryTensor:[gr multiplicationWithPrimaryTensor:A secondaryTensor:[gr subtractionWithPrimaryTensor:sig secondaryTensor:dsig name:nil] name:nil] name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[sU1, cU1, U1, L1, sU2, cU2, U2, L2];
        MPSGraphShapedType *stA = [[MPSGraphShapedType alloc] initWithShape:shA dataType:MPSDataTypeFloat32];
        MPSGraphShapedType *stB = [[MPSGraphShapedType alloc] initWithShape:shB dataType:MPSDataTypeFloat32];
        NSArray<MPSGraphShapedType *> *fts = @[stA, stA, stA, stA, stB, stB, stB, stB];
        if (!rvs_bundle_compile(&g->mb, gr, feeds, fts, @[dist])) return 0;

        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_sU1 shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_cU1 shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_U1 shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_L1 shape:shA dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_sU2 shape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_cU2 shape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_U2 shape:shB dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->m_L2 shape:shB dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:g->dist_b shape:@[@(g->M), @(g->N)] dataType:MPSDataTypeFloat32],
        ];
        if (!rvs_args_bind(&g->ma, &g->mb, ftd, ttd)) {
            rvs_mps_bundle_clear(&g->mb);
            return 0;
        }
        return 1;
    }
}

static int rvs_geod_verify(const rvs_geod_state *g, const float *out,
                           char *note, size_t nsz)
{
    const float *pa = (const float *)g->pa_o.contents;
    const float *pb = (const float *)g->pb_o.contents;
    const uint32_t M = g->M, N = g->N;
    if (!isfinite(out[0])) {
        snprintf(note, nsz, "out[0]=nonfinite");
        return 0;
    }
    uint64_t st = 168501ull;
    double max_rel = 0.0;
    uint32_t samples = 2048u;
    for (uint32_t k = 0u; k < samples; k++) {
        uint32_t i = (k == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % M);
        uint32_t j = (k == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % N);
        float got = out[(size_t)i * N + j];
        if (!isfinite(got)) {
            snprintf(note, nsz, "nonfinite at (%u,%u)", i, j);
            return 0;
        }
        double ref = rvs_wgs84_ref_d(pa[2u * i], pa[2u * i + 1u],
                                     pb[2u * j], pb[2u * j + 1u]);
        double rel = fabs((double)got - ref) / fmax(1.0, ref);
        if (rel > max_rel) max_rel = rel;
    }
    snprintf(note, nsz, "rel=%.2e", max_rel);
    return max_rel < 1e-4;
}

// ---------------------------------------------------------------------------
// Case 2: terrain.hetero.morphometry.f32
// ---------------------------------------------------------------------------

typedef struct rvs_morph_state {
    uint32_t H, W;
    bm_terrain_morph_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> dem_o, sl_o, asp_o, pl_o, pr_o, sh_o;
    id<MTLBuffer> dem_b, sl_b, asp_b, pl_b, pr_b, sh_b;
    id<MTLBuffer> m_kern; // 5 x 1 x 3 x 3 float weights for MPSGraph conv2d
    float *vdsp_tmp;      // 10 * 5 * W scratch for vDSP row transforms
    int has_mps;
    rvs_mps_bundle mb;
    rvs_mps_args ma;
} rvs_morph_state;

static void rvs_morph_free(rvs_morph_state *m)
{
    if (m->ctx) { bm_gpu_terrain_free(m->ctx); m->ctx = NULL; }
    free(m->vdsp_tmp); m->vdsp_tmp = NULL;
    rvs_mps_args_clear(&m->ma);
    rvs_mps_bundle_clear(&m->mb);
    m->dem_o = nil; m->sl_o = nil; m->asp_o = nil; m->pl_o = nil; m->pr_o = nil; m->sh_o = nil;
    m->dem_b = nil; m->sl_b = nil; m->asp_b = nil; m->pl_b = nil; m->pr_b = nil; m->sh_b = nil;
    m->m_kern = nil;
}

static void rvs_morph_run_gcd(const rvs_morph_state *m)
{
    const float *dem = (const float *)m->dem_b.contents;
    float *sl_o = (float *)m->sl_b.contents, *asp_o = (float *)m->asp_b.contents;
    float *pl_o = (float *)m->pl_b.contents, *pr_o = (float *)m->pr_b.contents;
    float *sh_o = (float *)m->sh_b.contents;
    const uint32_t H = m->H, W = m->W;
    const float cx = m->params.cell_x, cy = m->params.cell_y;
    const double alt = m->params.sun_altitude_deg * RVS_DEG2RAD;
    const double az = m->params.sun_azimuth_deg * RVS_DEG2RAD;
    const float se = (float)(cos(alt) * sin(az)), sn = (float)(cos(alt) * cos(az)), su = (float)sin(alt);
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            uint32_t ym = y > 0u ? y - 1u : 0u, yp = y + 1u < H ? y + 1u : H - 1u;
            const float *r0 = dem + (size_t)ym * W, *r1 = dem + (size_t)y * W, *r2 = dem + (size_t)yp * W;
            size_t ro = (size_t)y * W;
            for (uint32_t x = 0u; x < W; x++) {
                uint32_t xm = x > 0u ? x - 1u : 0u, xp = x + 1u < W ? x + 1u : W - 1u;
                float z0 = r0[xm], z1 = r0[x], z2 = r0[xp];
                float z3 = r1[xm], z4 = r1[x], z5 = r1[xp];
                float z6 = r2[xm], z7 = r2[x], z8 = r2[xp];
                float p = (0.125f * ((z2 - z0) + (z8 - z6)) + 0.25f * (z5 - z3)) / cx;
                float q = (0.125f * ((z6 - z0) + (z8 - z2)) + 0.25f * (z7 - z1)) / cy;
                float g = hypotf(p, q);
                sl_o[ro + x] = atanf(g);
                float asp = 0.0f;
                if (g > 0.0f) { asp = atan2f(-p, q); if (asp < 0.0f) asp += (float)RVS_TWO_PI; }
                asp_o[ro + x] = asp;
                float s_n = hypotf(g, 1.0f);
                float sh = (-p * se + q * sn + su) / s_n;
                sh_o[ro + x] = sh < 0.0f ? 0.0f : (sh > 1.0f ? 1.0f : sh);
                float D = ((0.5f * (z3 - z4) + 0.5f * (z5 - z4)) / cx) / cx;
                float E = ((0.5f * (z1 - z4) + 0.5f * (z7 - z4)) / cy) / cy;
                float F = ((0.25f * ((z8 - z6) - (z2 - z0))) / cx) / cy;
                float G = (0.5f * (z5 - z3)) / cx, Hc = (0.5f * (z7 - z1)) / cy;
                float g2 = G * G + Hc * Hc;
                pr_o[ro + x] = g2 > 0.0f ? -2.0f * (D * G * G + E * Hc * Hc + F * G * Hc) / g2 : 0.0f;
                pl_o[ro + x] = g2 > 0.0f ? 2.0f * (D * Hc * Hc + E * G * G - F * G * Hc) / g2 : 0.0f;
            }
        }
    });
}

static void rvs_morph_run_vdsp(const rvs_morph_state *m)
{
    const float *dem = (const float *)m->dem_b.contents;
    float *sl_o = (float *)m->sl_b.contents, *asp_o = (float *)m->asp_b.contents;
    float *pl_o = (float *)m->pl_b.contents, *pr_o = (float *)m->pr_b.contents;
    float *sh_o = (float *)m->sh_b.contents;
    const uint32_t H = m->H, W = m->W;
    const int wi = (int)W;
    const float cx = m->params.cell_x, cy = m->params.cell_y;
    const double alt = m->params.sun_altitude_deg * RVS_DEG2RAD;
    const double az = m->params.sun_azimuth_deg * RVS_DEG2RAD;
    const float se = (float)(cos(alt) * sin(az)), sn = (float)(cos(alt) * cos(az)), su = (float)sin(alt);
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        float *pv = m->vdsp_tmp + (size_t)t * 5u * W;
        float *qv = pv + W, *gv = pv + 2u * W, *nv = pv + 3u * W, *npv = pv + 4u * W;
        for (uint32_t y = y0; y < y1; y++) {
            uint32_t ym = y > 0u ? y - 1u : 0u, yp = y + 1u < H ? y + 1u : H - 1u;
            const float *r0 = dem + (size_t)ym * W, *r1 = dem + (size_t)y * W, *r2 = dem + (size_t)yp * W;
            size_t ro = (size_t)y * W;
            for (uint32_t x = 0u; x < W; x++) {
                uint32_t xm = x > 0u ? x - 1u : 0u, xp = x + 1u < W ? x + 1u : W - 1u;
                float z0 = r0[xm], z1 = r0[x], z2 = r0[xp];
                float z3 = r1[xm], z4 = r1[x], z5 = r1[xp];
                float z6 = r2[xm], z7 = r2[x], z8 = r2[xp];
                float p = (0.125f * ((z2 - z0) + (z8 - z6)) + 0.25f * (z5 - z3)) / cx;
                float q = (0.125f * ((z6 - z0) + (z8 - z2)) + 0.25f * (z7 - z1)) / cy;
                pv[x] = p; qv[x] = q; npv[x] = -p;
                gv[x] = p * p + q * q;
                nv[x] = gv[x] + 1.0f;
                float D = ((0.5f * (z3 - z4) + 0.5f * (z5 - z4)) / cx) / cx;
                float E = ((0.5f * (z1 - z4) + 0.5f * (z7 - z4)) / cy) / cy;
                float F = ((0.25f * ((z8 - z6) - (z2 - z0))) / cx) / cy;
                float G = (0.5f * (z5 - z3)) / cx, Hc = (0.5f * (z7 - z1)) / cy;
                float g2 = G * G + Hc * Hc;
                pr_o[ro + x] = g2 > 0.0f ? -2.0f * (D * G * G + E * Hc * Hc + F * G * Hc) / g2 : 0.0f;
                pl_o[ro + x] = g2 > 0.0f ? 2.0f * (D * Hc * Hc + E * G * G - F * G * Hc) / g2 : 0.0f;
            }
            vvsqrtf(gv, gv, &wi);
            vvatanf(sl_o + ro, gv, &wi);
            vvatan2f(asp_o + ro, npv, qv, &wi);
            vvrsqrtf(nv, nv, &wi);
            for (uint32_t x = 0u; x < W; x++) {
                float a = gv[x] > 0.0f ? asp_o[ro + x] : 0.0f;
                if (a < 0.0f) a += (float)RVS_TWO_PI;
                asp_o[ro + x] = a;
                float sh = (-pv[x] * se + qv[x] * sn + su) * nv[x];
                sh_o[ro + x] = sh < 0.0f ? 0.0f : (sh > 1.0f ? 1.0f : sh);
            }
        }
    });
}

static int rvs_morph_build_mps(rvs_morph_state *m)
{
    if ((uint64_t)m->H * m->W > 16777216ull) return 0; // <= 4096x4096 keeps peak RAM < 6 GiB
    @autoreleasepool {
        // 7 x 3x3 filters: Horn p, Horn q, ZT D, ZT E, ZT F, ZT G, ZT H
        const float cx = m->params.cell_x, cy = m->params.cell_y;
        float kdata[7 * 9] = {
            // 0: Horn p
            -0.125f/cx, 0, 0.125f/cx,  -0.25f/cx, 0, 0.25f/cx,  -0.125f/cx, 0, 0.125f/cx,
            // 1: Horn q
            -0.125f/cy, -0.25f/cy, -0.125f/cy,  0, 0, 0,  0.125f/cy, 0.25f/cy, 0.125f/cy,
            // 2: ZT D
            0, 0, 0,  0.5f/(cx*cx), -1.0f/(cx*cx), 0.5f/(cx*cx),  0, 0, 0,
            // 3: ZT E
            0, 0.5f/(cy*cy), 0,  0, -1.0f/(cy*cy), 0,  0, 0.5f/(cy*cy), 0,
            // 4: ZT F
            0.25f/(cx*cy), 0, -0.25f/(cx*cy),  0, 0, 0,  -0.25f/(cx*cy), 0, 0.25f/(cx*cy),
            // 5: ZT G
            0, 0, 0,  -0.5f/cx, 0, 0.5f/cx,  0, 0, 0,
            // 6: ZT H
            0, -0.5f/cy, 0,  0, 0, 0,  0, 0.5f/cy, 0,
        };
        m->m_kern = rvs_alloc_shared(sizeof kdata);
        if (m->m_kern == nil) return 0;
        memcpy(m->m_kern.contents, kdata, sizeof kdata);

        MPSGraph *gr = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *shIn = @[@1, @1, @(m->H), @(m->W)];
        NSArray<NSNumber *> *shW = @[@7, @1, @3, @3];
        NSArray<NSNumber *> *shOut = @[@(m->H), @(m->W)];
        MPSGraphTensor *x = [gr placeholderWithShape:shIn dataType:MPSDataTypeFloat32 name:@"dem"];
        MPSGraphTensor *w = [gr placeholderWithShape:shW dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *xpad = [gr padTensor:x
                                withPaddingMode:MPSGraphPaddingModeClampToEdge
                                    leftPadding:@[@0, @0, @1, @1]
                                   rightPadding:@[@0, @0, @1, @1]
                                  constantValue:0.0
                                           name:nil];
        MPSGraphConvolution2DOpDescriptor *cdesc =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1
                                                            strideInY:1
                                                      dilationRateInX:1
                                                      dilationRateInY:1
                                                               groups:1
                                                         paddingStyle:MPSGraphPaddingStyleExplicit
                                                           dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                        weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        MPSGraphTensor *conv = [gr convolution2DWithSourceTensor:xpad weightsTensor:w descriptor:cdesc name:nil];
        MPSGraphTensor *p = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:0 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *q = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:1 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *D = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:2 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *E = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:3 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *F = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:4 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *G = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:5 length:1 name:nil] withShape:shOut name:nil];
        MPSGraphTensor *Hc = [gr reshapeTensor:[gr sliceTensor:conv dimension:1 start:6 length:1 name:nil] withShape:shOut name:nil];

        MPSGraphTensor *c0 = [gr constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [gr constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2 = [gr constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *cm2 = [gr constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2pi = [gr constantWithScalar:RVS_TWO_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ceps = [gr constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *g2 = [gr additionWithPrimaryTensor:[gr squareWithTensor:p name:nil] secondaryTensor:[gr squareWithTensor:q name:nil] name:nil];
        MPSGraphTensor *g = [gr squareRootWithTensor:g2 name:nil];
        MPSGraphTensor *sl = [gr atanWithTensor:g name:nil];
        MPSGraphTensor *asp = [gr atan2WithPrimaryTensor:[gr negativeWithTensor:p name:nil] secondaryTensor:q name:nil];
        asp = [gr selectWithPredicateTensor:[gr lessThanWithPrimaryTensor:asp secondaryTensor:c0 name:nil] truePredicateTensor:[gr additionWithPrimaryTensor:asp secondaryTensor:c2pi name:nil] falsePredicateTensor:asp name:nil];
        asp = [gr selectWithPredicateTensor:[gr greaterThanWithPrimaryTensor:g secondaryTensor:c0 name:nil] truePredicateTensor:asp falsePredicateTensor:c0 name:nil];

        double alt = m->params.sun_altitude_deg * RVS_DEG2RAD;
        double az = m->params.sun_azimuth_deg * RVS_DEG2RAD;
        MPSGraphTensor *se = [gr constantWithScalar:cos(alt) * sin(az) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sn = [gr constantWithScalar:cos(alt) * cos(az) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *su = [gr constantWithScalar:sin(alt) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *inv_s = [gr reciprocalSquareRootWithTensor:[gr additionWithPrimaryTensor:g2 secondaryTensor:c1 name:nil] name:nil];
        MPSGraphTensor *sh = [gr multiplicationWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:[gr negativeWithTensor:p name:nil] secondaryTensor:se name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:q secondaryTensor:sn name:nil] name:nil] secondaryTensor:su name:nil] secondaryTensor:inv_s name:nil];
        sh = [gr clampWithTensor:sh minValueTensor:c0 maxValueTensor:c1 name:nil];

        MPSGraphTensor *G2 = [gr squareWithTensor:G name:nil];
        MPSGraphTensor *H2 = [gr squareWithTensor:Hc name:nil];
        MPSGraphTensor *GH = [gr multiplicationWithPrimaryTensor:G secondaryTensor:Hc name:nil];
        MPSGraphTensor *den_raw = [gr additionWithPrimaryTensor:G2 secondaryTensor:H2 name:nil];
        MPSGraphTensor *den = [gr maximumWithPrimaryTensor:den_raw secondaryTensor:ceps name:nil];
        MPSGraphTensor *has_g = [gr greaterThanWithPrimaryTensor:den_raw secondaryTensor:c0 name:nil];
        MPSGraphTensor *pr = [gr divisionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:cm2 secondaryTensor:[gr additionWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:D secondaryTensor:G2 name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:E secondaryTensor:H2 name:nil] name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:F secondaryTensor:GH name:nil] name:nil] name:nil] secondaryTensor:den name:nil];
        MPSGraphTensor *pl = [gr divisionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:c2 secondaryTensor:[gr subtractionWithPrimaryTensor:[gr additionWithPrimaryTensor:[gr multiplicationWithPrimaryTensor:D secondaryTensor:H2 name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:E secondaryTensor:G2 name:nil] name:nil] secondaryTensor:[gr multiplicationWithPrimaryTensor:F secondaryTensor:GH name:nil] name:nil] name:nil] secondaryTensor:den name:nil];
        pr = [gr selectWithPredicateTensor:has_g truePredicateTensor:pr falsePredicateTensor:c0 name:nil];
        pl = [gr selectWithPredicateTensor:has_g truePredicateTensor:pl falsePredicateTensor:c0 name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[x, w];
        NSArray<MPSGraphShapedType *> *fts = @[
            [[MPSGraphShapedType alloc] initWithShape:shIn dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:shW dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensor *> *targs = @[sl, asp, pl, pr, sh];
        if (!rvs_bundle_compile(&m->mb, gr, feeds, fts, targs)) return 0;
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->dem_b shape:shIn dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->m_kern shape:shW dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->sl_b shape:shOut dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->asp_b shape:shOut dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->pl_b shape:shOut dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->pr_b shape:shOut dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:m->sh_b shape:shOut dataType:MPSDataTypeFloat32],
        ];
        if (!rvs_args_bind(&m->ma, &m->mb, ftd, ttd)) {
            rvs_mps_bundle_clear(&m->mb);
            return 0;
        }
        return 1;
    }
}

static int rvs_morph_verify(const rvs_morph_state *m, const float *sl,
                            const float *asp, const float *pl, const float *pr,
                            const float *sh, char *note, size_t nsz)
{
    const float *dem = (const float *)m->dem_o.contents;
    const uint32_t H = m->H, W = m->W;
    if (!isfinite(sl[0]) || !isfinite(sh[0])) {
        snprintf(note, nsz, "out[0]=nonfinite");
        return 0;
    }
    const double cx = m->params.cell_x, cy = m->params.cell_y;
    const double alt = m->params.sun_altitude_deg * RVS_DEG2RAD;
    const double az = m->params.sun_azimuth_deg * RVS_DEG2RAD;
    const double se = cos(alt) * sin(az), sn = cos(alt) * cos(az), su = sin(alt);
    uint64_t st = 168502ull;
    double max_sl = 0.0, max_sh = 0.0, max_cv = 0.0;
    for (uint32_t k = 0u; k < 2048u; k++) {
        uint32_t y = (k == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % H);
        uint32_t x = (k == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % W);
        uint32_t ym = y > 0u ? y - 1u : 0u, yp = y + 1u < H ? y + 1u : H - 1u;
        uint32_t xm = x > 0u ? x - 1u : 0u, xp = x + 1u < W ? x + 1u : W - 1u;
        double z0 = dem[(size_t)ym*W+xm], z1 = dem[(size_t)ym*W+x], z2 = dem[(size_t)ym*W+xp];
        double z3 = dem[(size_t)y*W+xm],  z4 = dem[(size_t)y*W+x],  z5 = dem[(size_t)y*W+xp];
        double z6 = dem[(size_t)yp*W+xm], z7 = dem[(size_t)yp*W+x], z8 = dem[(size_t)yp*W+xp];
        double p = (0.125 * ((z2 - z0) + (z8 - z6)) + 0.25 * (z5 - z3)) / cx;
        double q = (0.125 * ((z6 - z0) + (z8 - z2)) + 0.25 * (z7 - z1)) / cy;
        double g = hypot(p, q);
        double rsl = atan(g);
        double rsh = (-p * se + q * sn + su) / hypot(g, 1.0);
        if (rsh < 0.0) rsh = 0.0;
        if (rsh > 1.0) rsh = 1.0;
        double D = ((0.5 * (z3 - z4) + 0.5 * (z5 - z4)) / cx) / cx;
        double E = ((0.5 * (z1 - z4) + 0.5 * (z7 - z4)) / cy) / cy;
        double F = ((0.25 * ((z8 - z6) - (z2 - z0))) / cx) / cy;
        double G = (0.5 * (z5 - z3)) / cx, Hc = (0.5 * (z7 - z1)) / cy;
        double g2 = G * G + Hc * Hc;
        double rpr = g2 > 0.0 ? -2.0 * (D * G * G + E * Hc * Hc + F * G * Hc) / g2 : 0.0;
        double rpl = g2 > 0.0 ? 2.0 * (D * Hc * Hc + E * G * G - F * G * Hc) / g2 : 0.0;
        size_t i = (size_t)y * W + x;
        if (!isfinite(sl[i]) || !isfinite(asp[i]) || !isfinite(pl[i]) ||
            !isfinite(pr[i]) || !isfinite(sh[i]) || sh[i] < 0.0f || sh[i] > 1.0f) {
            snprintf(note, nsz, "bad value at (%u,%u)", y, x);
            return 0;
        }
        double esl = fabs((double)sl[i] - rsl);
        double esh = fabs((double)sh[i] - rsh);
        double ecv = fmax(fabs((double)pr[i] - rpr), fabs((double)pl[i] - rpl)) /
                     fmax(1.0, fmax(fabs(rpr), fabs(rpl)));
        if (esl > max_sl) max_sl = esl;
        if (esh > max_sh) max_sh = esh;
        if (ecv > max_cv) max_cv = ecv;
    }
    snprintf(note, nsz, "sl=%.1e sh=%.1e cv=%.1e", max_sl, max_sh, max_cv);
    return max_sl < 1e-4 && max_sh < 1e-4 && max_cv < 5e-4;
}

// ---------------------------------------------------------------------------
// Case 3: gpu.terrain.fill_sinks.f32
// ---------------------------------------------------------------------------

typedef struct rvs_pf_node {
    float w;
    uint32_t idx;
} rvs_pf_node;

typedef struct rvs_fill_state {
    uint32_t H, W;
    bm_terrain_fill_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> dem_o, w_o;
    id<MTLBuffer> dem_b, w_b;
    float *ref_w;
    // Zero-malloc preallocated scratch for Barnes Priority-Flood & 10c GCD PD
    rvs_pf_node *pf_heap;
    uint8_t *pf_vis;
    uint8_t *pd_act0, *pd_act1;
} rvs_fill_state;

static void rvs_fill_free(rvs_fill_state *f)
{
    if (f->ctx) { bm_gpu_terrain_free(f->ctx); f->ctx = NULL; }
    free(f->ref_w); f->ref_w = NULL;
    free(f->pf_heap); f->pf_heap = NULL;
    free(f->pf_vis); f->pf_vis = NULL;
    free(f->pd_act0); f->pd_act0 = NULL;
    free(f->pd_act1); f->pd_act1 = NULL;
    f->dem_o = nil; f->w_o = nil;
    f->dem_b = nil; f->w_b = nil;
}

static void rvs_fill_run_barnes(const rvs_fill_state *f, float *out_w)
{
    const float *dem = (const float *)f->dem_b.contents;
    const uint32_t H = f->H, W = f->W;
    const size_t N = (size_t)H * W;
    const float eps = f->params.epsilon;
    rvs_pf_node *heap = f->pf_heap;
    uint8_t *vis = f->pf_vis;
    memset(vis, 0, N);
    size_t hsz = 0u;
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            if (y == 0u || y + 1u == H || x == 0u || x + 1u == W) {
                uint32_t idx = y * W + x;
                vis[idx] = 1u;
                out_w[idx] = dem[idx];
                size_t k = hsz++;
                heap[k] = (rvs_pf_node){dem[idx], idx};
                while (k > 0u) {
                    size_t p = (k - 1u) >> 1;
                    if (heap[p].w < heap[k].w ||
                        (heap[p].w == heap[k].w && heap[p].idx < heap[k].idx)) break;
                    rvs_pf_node t = heap[k]; heap[k] = heap[p]; heap[p] = t;
                    k = p;
                }
            }
        }
    }
    while (hsz > 0u) {
        rvs_pf_node top = heap[0];
        hsz--;
        if (hsz > 0u) {
            heap[0] = heap[hsz];
            size_t k = 0u;
            for (;;) {
                size_t l = (k << 1) + 1u, r = l + 1u, b = k;
                if (l < hsz && (heap[l].w < heap[b].w ||
                                (heap[l].w == heap[b].w && heap[l].idx < heap[b].idx))) b = l;
                if (r < hsz && (heap[r].w < heap[b].w ||
                                (heap[r].w == heap[b].w && heap[r].idx < heap[b].idx))) b = r;
                if (b == k) break;
                rvs_pf_node t = heap[k]; heap[k] = heap[b]; heap[b] = t;
                k = b;
            }
        }
        uint32_t cy = top.idx / W, cx = top.idx - cy * W;
        for (int k = 0; k < 8; k++) {
            int nx = (int)cx + dx[k], ny = (int)cy + dy[k];
            if (nx < 0 || ny < 0 || (uint32_t)nx >= W || (uint32_t)ny >= H) continue;
            uint32_t nidx = (uint32_t)ny * W + (uint32_t)nx;
            if (vis[nidx]) continue;
            vis[nidx] = 1u;
            float zn = dem[nidx];
            float cand = top.w + eps;
            float nw = zn >= cand ? zn : cand;
            out_w[nidx] = nw;
            size_t pos = hsz++;
            heap[pos] = (rvs_pf_node){nw, nidx};
            while (pos > 0u) {
                size_t p = (pos - 1u) >> 1;
                if (heap[p].w < heap[pos].w ||
                    (heap[p].w == heap[pos].w && heap[p].idx < heap[pos].idx)) break;
                rvs_pf_node t = heap[pos]; heap[pos] = heap[p]; heap[p] = t;
                pos = p;
            }
        }
    }
}

static void rvs_fill_run_gcd(const rvs_fill_state *f)
{
    const float *dem = (const float *)f->dem_b.contents;
    float *W = (float *)f->w_b.contents;
    const uint32_t H = f->H, Wd = f->W;
    const float eps = f->params.epsilon;
    const uint32_t ts = 64u;
    const uint32_t ntx = (Wd + ts - 1u) / ts, nty = (H + ts - 1u) / ts;
    const size_t ntiles = (size_t)ntx * nty;
    uint8_t *a0 = f->pd_act0, *a1 = f->pd_act1;
    memset(a0, 1, ntiles);
    memset(a1, 0, ntiles);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            const float *zr = dem + (size_t)y * Wd;
            float *wr = W + (size_t)y * Wd;
            if (y == 0u || y + 1u == H) {
                memcpy(wr, zr, (size_t)Wd * 4u);
            } else {
                wr[0] = zr[0]; wr[Wd - 1u] = zr[Wd - 1u];
                float cur = zr[0];
                for (uint32_t x = 1u; x + 1u < Wd; x++) {
                    float c = cur + eps; cur = zr[x] >= c ? zr[x] : c; wr[x] = cur;
                }
                cur = zr[Wd - 1u];
                for (uint32_t x = Wd - 2u; x >= 1u; x--) {
                    float c = cur + eps; float nw = zr[x] >= c ? zr[x] : c;
                    if (nw < wr[x]) wr[x] = nw; cur = wr[x];
                }
            }
        }
    });
    dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
        uint32_t x0 = 1u + (uint32_t)(((uint64_t)(Wd - 2u) * t) / RVS_CPU_THREADS);
        uint32_t x1 = 1u + (uint32_t)(((uint64_t)(Wd - 2u) * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t x = x0; x < x1; x++) {
            float cur = W[x];
            for (uint32_t y = 1u; y + 1u < H; y++) {
                size_t i = (size_t)y * Wd + x;
                float c = cur + eps; float nw = dem[i] >= c ? dem[i] : c;
                if (nw < W[i]) W[i] = nw; cur = W[i];
            }
            cur = W[(size_t)(H - 1u) * Wd + x];
            for (uint32_t y = H - 2u; y >= 1u; y--) {
                size_t i = (size_t)y * Wd + x;
                float c = cur + eps; float nw = dem[i] >= c ? dem[i] : c;
                if (nw < W[i]) W[i] = nw; cur = W[i];
            }
        }
    });

    for (uint32_t sw = 0u; sw < 4u * (ntx + nty) + 64u; sw++) {
        __block int any = 0;
        for (uint32_t col = 0u; col < 4u; col++) {
            uint32_t cy = col >> 1, cx = col & 1u;
            uint32_t nyc = nty > cy ? ((nty - cy + 1u) >> 1) : 0u;
            uint32_t nxc = ntx > cx ? ((ntx - cx + 1u) >> 1) : 0u;
            uint32_t tot = nyc * nxc;
            if (tot == 0u) continue;
            dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
                uint32_t s0 = (uint32_t)(((uint64_t)tot * t) / RVS_CPU_THREADS);
                uint32_t s1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / RVS_CPU_THREADS);
                for (uint32_t ti = s0; ti < s1; ti++) {
                    uint32_t ty = cy + 2u * (ti / nxc), tx = cx + 2u * (ti % nxc);
                    uint32_t tid = ty * ntx + tx;
                    if (!a0[tid]) continue;
                    a0[tid] = 0u;
                    uint32_t yl = ty * ts; if (yl == 0u) yl = 1u;
                    uint32_t yh = ty * ts + ts; if (yh >= H) yh = H - 1u;
                    uint32_t xl = tx * ts; if (xl == 0u) xl = 1u;
                    uint32_t xh = tx * ts + ts; if (xh >= Wd) xh = Wd - 1u;
                    int tc = 0;
                    for (int loc = 0; loc < 64; loc++) {
                        int sub = 0;
                        for (uint32_t y = yl; y < yh; y++) {
                            const float *r0 = W + (size_t)(y - 1u) * Wd;
                            float *r1 = W + (size_t)y * Wd;
                            const float *r2 = W + (size_t)(y + 1u) * Wd;
                            const float *zr = dem + (size_t)y * Wd;
                            for (uint32_t x = xl; x < xh; x++) {
                                if (r1[x] <= zr[x]) continue;
                                float mn = fminf(fminf(fminf(r0[x-1], r0[x]), fminf(r0[x+1], r1[x-1])),
                                                 fminf(fminf(r1[x+1], r2[x-1]), fminf(r2[x], r2[x+1])));
                                float nw = fmaxf(zr[x], mn + eps);
                                if (nw < r1[x]) { r1[x] = nw; sub = 1; }
                            }
                        }
                        for (uint32_t y = yh; y-- > yl;) {
                            const float *r0 = W + (size_t)(y - 1u) * Wd;
                            float *r1 = W + (size_t)y * Wd;
                            const float *r2 = W + (size_t)(y + 1u) * Wd;
                            const float *zr = dem + (size_t)y * Wd;
                            for (uint32_t x = xh; x-- > xl;) {
                                if (r1[x] <= zr[x]) continue;
                                float mn = fminf(fminf(fminf(r0[x-1], r0[x]), fminf(r0[x+1], r1[x-1])),
                                                 fminf(fminf(r1[x+1], r2[x-1]), fminf(r2[x], r2[x+1])));
                                float nw = fmaxf(zr[x], mn + eps);
                                if (nw < r1[x]) { r1[x] = nw; sub = 1; }
                            }
                        }
                        if (!sub) break;
                        tc = 1;
                    }
                    if (tc) {
                        __atomic_store_n(&any, 1, __ATOMIC_RELAXED);
                        for (int dy = -1; dy <= 1; dy++) {
                            int ny = (int)ty + dy;
                            if (ny < 0 || (uint32_t)ny >= nty) continue;
                            for (int dx = -1; dx <= 1; dx++) {
                                int nx = (int)tx + dx;
                                if (nx < 0 || (uint32_t)nx >= ntx) continue;
                                __atomic_store_n(&a1[(uint32_t)ny * ntx + (uint32_t)nx], 1u, __ATOMIC_RELAXED);
                            }
                        }
                    }
                }
            });
        }
        if (!any) break;
        for (size_t i = 0u; i < ntiles; i++) if (a1[i]) { a0[i] = 1u; a1[i] = 0u; }
    }
}

static int rvs_fill_verify(const rvs_fill_state *f, const float *W,
                           char *note, size_t nsz)
{
    const float *dem = (const float *)f->dem_o.contents;
    const size_t N = (size_t)f->H * f->W;
    double max_abs = 0.0;
    uint32_t sinks = 0u, bad = 0u;
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    for (uint32_t y = 0u; y < f->H; y++) {
        for (uint32_t x = 0u; x < f->W; x++) {
            size_t i = (size_t)y * f->W + x;
            float w = W[i];
            if (!isfinite(w) || w < dem[i]) { bad++; continue; }
            double e = fabs((double)w - (double)f->ref_w[i]);
            if (e > max_abs) max_abs = e;
            if (y == 0u || y + 1u == f->H || x == 0u || x + 1u == f->W) {
                if (w != dem[i]) bad++;
            } else {
                int ok = 0;
                for (int k = 0; k < 8; k++) {
                    if (W[(size_t)((int)y + dy[k]) * f->W + (size_t)((int)x + dx[k])] < w) {
                        ok = 1; break;
                    }
                }
                if (!ok) sinks++;
            }
        }
    }
    (void)N;
    snprintf(note, nsz, "max_abs=%.2e sinks=%u bad=%u", max_abs, sinks, bad);
    return bad == 0u && sinks == 0u && max_abs < 1e-4;
}

// ---------------------------------------------------------------------------
// Case 4: gpu.terrain.flow_accum.f32
// ---------------------------------------------------------------------------

typedef struct rvs_flow_state {
    uint32_t H, W;
    bm_terrain_flow_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> dem_o, acc_o, d8_o, twi_o;
    id<MTLBuffer> dem_b, acc_b, d8_b, twi_b;
    float *ref_acc;
    uint32_t *ref_d8;
    // Zero-malloc scratch for 1T Kahn & 10c GCD level-set Kahn
    uint32_t *indeg, *acc_u, *q0, *q1;
} rvs_flow_state;

static void rvs_flow_free(rvs_flow_state *f)
{
    if (f->ctx) { bm_gpu_terrain_free(f->ctx); f->ctx = NULL; }
    free(f->ref_acc); f->ref_acc = NULL;
    free(f->ref_d8); f->ref_d8 = NULL;
    free(f->indeg); f->indeg = NULL;
    free(f->acc_u); f->acc_u = NULL;
    free(f->q0); f->q0 = NULL;
    free(f->q1); f->q1 = NULL;
    f->dem_o = nil; f->acc_o = nil; f->d8_o = nil; f->twi_o = nil;
    f->dem_b = nil; f->acc_b = nil; f->d8_b = nil; f->twi_b = nil;
}

static void rvs_flow_run_kahn_1t(const rvs_flow_state *f, float *acc_out,
                                 uint32_t *d8_out, float *twi_out)
{
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    const float *dem = (const float *)f->dem_b.contents;
    const uint32_t H = f->H, W = f->W;
    const size_t N = (size_t)H * W;
    const float cx = f->params.cell_x, cy = f->params.cell_y, dg = hypotf(cx, cy);
    const float dist[8] = {cx, dg, cy, dg, cx, dg, cy, dg};
    uint32_t *indeg = f->indeg, *au = f->acc_u, *q = f->q0;
    memset(indeg, 0, N * 4u);
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            size_t i = (size_t)y * W + x;
            au[i] = 1u;
            if (y == 0u || y + 1u == H || x == 0u || x + 1u == W) {
                d8_out[i] = 0u;
                continue;
            }
            float zc = dem[i], bs = 0.0f; uint32_t bd = 0u;
            for (uint32_t k = 0u; k < 8u; k++) {
                float dz = zc - dem[(size_t)((int)y + dy[k]) * W + (size_t)((int)x + dx[k])];
                if (dz > 0.0f) {
                    float s = dz / dist[k];
                    if (s > bs) { bs = s; bd = k + 1u; }
                }
            }
            d8_out[i] = bd;
            if (bd > 0u) {
                indeg[(size_t)((int)y + dy[bd - 1u]) * W + (size_t)((int)x + dx[bd - 1u])]++;
            }
        }
    }
    size_t qh = 0u, qt = 0u;
    for (size_t i = 0u; i < N; i++) if (indeg[i] == 0u) q[qt++] = (uint32_t)i;
    while (qh < qt) {
        uint32_t u = q[qh++];
        uint32_t bd = d8_out[u];
        if (bd == 0u) continue;
        uint32_t uy = u / W, ux = u - uy * W;
        uint32_t v = (uint32_t)((int)uy + dy[bd - 1u]) * W + (uint32_t)((int)ux + dx[bd - 1u]);
        au[v] += au[u];
        if (--indeg[v] == 0u) q[qt++] = v;
    }
    const float cl = sqrtf(cx) * sqrtf(cy);
    for (size_t i = 0u; i < N; i++) {
        float a = (float)au[i];
        acc_out[i] = a;
        if (twi_out) {
            uint32_t bd = d8_out[i];
            float tb = f->params.min_slope;
            if (bd > 0u) {
                uint32_t y = (uint32_t)(i / W), x = (uint32_t)(i - (size_t)y * W);
                float dz = dem[i] - dem[(size_t)((int)y + dy[bd - 1u]) * W + (size_t)((int)x + dx[bd - 1u])];
                float s = dz / dist[bd - 1u];
                if (s > tb) tb = s;
            }
            twi_out[i] = logf(a) + logf(cl) - logf(tb);
        }
    }
}

static void rvs_flow_run_gcd(const rvs_flow_state *f)
{
    static const int dx[8] = {1, 1, 0, -1, -1, -1, 0, 1};
    static const int dy[8] = {0, -1, -1, -1, 0, 1, 1, 1};
    const float *dem = (const float *)f->dem_b.contents;
    float *acc_out = (float *)f->acc_b.contents;
    uint32_t *d8_out = (uint32_t *)f->d8_b.contents;
    float *twi_out = (float *)f->twi_b.contents;
    const uint32_t H = f->H, W = f->W;
    const float cx = f->params.cell_x, cy = f->params.cell_y, dg = hypotf(cx, cy);
    const float dist[8] = {cx, dg, cy, dg, cx, dg, cy, dg};
    const float *dist_p = dist;
    uint32_t *indeg = f->indeg, *au = f->acc_u, *qc = f->q0, *qn = f->q1;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Parallel D8 direction
    dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                size_t i = (size_t)y * W + x;
                au[i] = 1u;
                if (y == 0u || y + 1u == H || x == 0u || x + 1u == W) {
                    d8_out[i] = 0u;
                    continue;
                }
                float zc = dem[i], bs = 0.0f; uint32_t bd = 0u;
                for (uint32_t k = 0u; k < 8u; k++) {
                    float dz = zc - dem[(size_t)((int)y + dy[k]) * W + (size_t)((int)x + dx[k])];
                    if (dz > 0.0f) {
                        float s = dz / dist_p[k];
                        if (s > bs) { bs = s; bd = k + 1u; }
                    }
                }
                d8_out[i] = bd;
            }
        }
    });
    // Parallel pull-based indeg + initial frontier
    __block uint32_t qcnt = 0u;
    dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        uint32_t loc_buf[1024], lcnt = 0u;
        for (uint32_t y = y0; y < y1; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                uint32_t deg = 0u;
                for (uint32_t k = 0u; k < 8u; k++) {
                    int nx = (int)x + dx[k], ny = (int)y + dy[k];
                    if (nx < 0 || ny < 0 || (uint32_t)nx >= W || (uint32_t)ny >= H) continue;
                    uint32_t opp = ((k + 4u) & 7u) + 1u;
                    if (d8_out[(size_t)ny * W + (size_t)nx] == opp) deg++;
                }
                uint32_t i = y * W + x;
                indeg[i] = deg;
                if (deg == 0u) {
                    loc_buf[lcnt++] = i;
                    if (lcnt == 1024u) {
                        uint32_t pos = __atomic_fetch_add(&qcnt, lcnt, __ATOMIC_RELAXED);
                        memcpy(qc + pos, loc_buf, lcnt * 4u);
                        lcnt = 0u;
                    }
                }
            }
        }
        if (lcnt > 0u) {
            uint32_t pos = __atomic_fetch_add(&qcnt, lcnt, __ATOMIC_RELAXED);
            memcpy(qc + pos, loc_buf, lcnt * 4u);
        }
    });
    // Parallel frontier Kahn peeling
    while (qcnt > 0u) {
        if (qcnt < 2048u) {
            uint32_t ncnt = 0u;
            for (uint32_t i = 0u; i < qcnt; i++) {
                uint32_t u = qc[i], bd = d8_out[u];
                if (bd == 0u) continue;
                uint32_t uy = u / W, ux = u - uy * W;
                uint32_t v = (uint32_t)((int)uy + dy[bd - 1u]) * W + (uint32_t)((int)ux + dx[bd - 1u]);
                au[v] += au[u];
                if (--indeg[v] == 0u) qn[ncnt++] = v;
            }
            qcnt = ncnt;
        } else {
            __block uint32_t ncnt = 0u;
            uint32_t cur_n = qcnt;
            dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
                uint32_t s0 = (uint32_t)(((uint64_t)cur_n * t) / RVS_CPU_THREADS);
                uint32_t s1 = (uint32_t)(((uint64_t)cur_n * (t + 1u)) / RVS_CPU_THREADS);
                uint32_t loc_buf[1024], lcnt = 0u;
                for (uint32_t i = s0; i < s1; i++) {
                    uint32_t u = qc[i], bd = d8_out[u];
                    if (bd == 0u) continue;
                    uint32_t uy = u / W, ux = u - uy * W;
                    uint32_t v = (uint32_t)((int)uy + dy[bd - 1u]) * W + (uint32_t)((int)ux + dx[bd - 1u]);
                    __atomic_fetch_add(&au[v], au[u], __ATOMIC_RELAXED);
                    if (__atomic_sub_fetch(&indeg[v], 1u, __ATOMIC_ACQ_REL) == 0u) {
                        loc_buf[lcnt++] = v;
                        if (lcnt == 1024u) {
                            uint32_t pos = __atomic_fetch_add(&ncnt, lcnt, __ATOMIC_RELAXED);
                            memcpy(qn + pos, loc_buf, lcnt * 4u);
                            lcnt = 0u;
                        }
                    }
                }
                if (lcnt > 0u) {
                    uint32_t pos = __atomic_fetch_add(&ncnt, lcnt, __ATOMIC_RELAXED);
                    memcpy(qn + pos, loc_buf, lcnt * 4u);
                }
            });
            qcnt = ncnt;
        }
        uint32_t *tmp = qc; qc = qn; qn = tmp;
    }
    const float cl = sqrtf(cx) * sqrtf(cy);
    dispatch_apply(RVS_CPU_THREADS, q, ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            for (uint32_t x = 0u; x < W; x++) {
                size_t i = (size_t)y * W + x;
                float a = (float)au[i];
                acc_out[i] = a;
                uint32_t bd = d8_out[i];
                float tb = f->params.min_slope;
                if (bd > 0u) {
                    float dz = dem[i] - dem[(size_t)((int)y + dy[bd - 1u]) * W + (size_t)((int)x + dx[bd - 1u])];
                    float s = dz / dist_p[bd - 1u];
                    if (s > tb) tb = s;
                }
                twi_out[i] = logf(a) + logf(cl) - logf(tb);
            }
        }
    });
}

static int rvs_flow_verify(const rvs_flow_state *f, const float *acc,
                           const uint32_t *d8, char *note, size_t nsz)
{
    const size_t N = (size_t)f->H * f->W;
    double omass = 0.0, max_e = 0.0;
    uint32_t d_mism = 0u, bad = 0u;
    for (size_t i = 0u; i < N; i++) {
        if (!isfinite(acc[i])) { bad++; continue; }
        if (d8[i] != f->ref_d8[i]) d_mism++;
        double e = fabs((double)acc[i] - (double)f->ref_acc[i]);
        if (e > max_e) max_e = e;
        if (d8[i] == 0u) omass += (double)acc[i];
    }
    int mass_ok = (fabs(omass - (double)N) < 0.5);
    snprintf(note, nsz, "mass=%d dmism=%u max_e=%.1e", mass_ok, d_mism, max_e);
    return bad == 0u && d_mism == 0u && mass_ok && max_e < 0.5;
}

// ---------------------------------------------------------------------------
// Case 5: terrain.hetero.viewshed.f32
// ---------------------------------------------------------------------------

typedef struct rvs_view_state {
    uint32_t H, W, K;
    bm_terrain_viewshed_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> dem_o, obs_o, vis_o;
    id<MTLBuffer> dem_b, obs_b, vis_b;
    float *hiz_buf; // preallocated Hi-Z scratch for gcd.hiz baseline
    uint32_t lh[4], lw[4];
} rvs_view_state;

static void rvs_view_free(rvs_view_state *v)
{
    if (v->ctx) { bm_gpu_terrain_free(v->ctx); v->ctx = NULL; }
    free(v->hiz_buf); v->hiz_buf = NULL;
    v->dem_o = nil; v->obs_o = nil; v->vis_o = nil;
    v->dem_b = nil; v->obs_b = nil; v->vis_b = nil;
}

static inline float rvs_sample_dem(const float *dem, uint32_t H, uint32_t W,
                                   float x, float y)
{
    uint32_t x0 = (uint32_t)x < W ? (uint32_t)x : W - 1u;
    uint32_t y0 = (uint32_t)y < H ? (uint32_t)y : H - 1u;
    uint32_t x1 = x0 + 1u < W ? x0 + 1u : x0;
    uint32_t y1 = y0 + 1u < H ? y0 + 1u : y0;
    float fx = x - (float)x0, fy = y - (float)y0;
    float a = (1.0f - fx) * dem[(size_t)y0*W+x0] + fx * dem[(size_t)y0*W+x1];
    float b = (1.0f - fx) * dem[(size_t)y1*W+x0] + fx * dem[(size_t)y1*W+x1];
    return (1.0f - fy) * a + fy * b;
}

static void rvs_view_run_gcd(const rvs_view_state *v, int use_hiz)
{
    const float *dem = (const float *)v->dem_b.contents;
    const float *obs = (const float *)v->obs_b.contents;
    float *vis_out = (float *)v->vis_b.contents;
    const uint32_t H = v->H, W = v->W, K = v->K;
    const float cx = v->params.cell_x, cy = v->params.cell_y;
    const float cfac = 0.5f * (1.0f - v->params.refraction_coeff) / v->params.earth_radius;
    float oz[BM_TERRAIN_MAX_VIEWSHED_OBS];
    uint32_t oix[BM_TERRAIN_MAX_VIEWSHED_OBS], oiy[BM_TERRAIN_MAX_VIEWSHED_OBS];
    for (uint32_t k = 0u; k < K; k++) {
        oz[k] = rvs_sample_dem(dem, H, W, obs[4u*k], obs[4u*k+1]) + obs[4u*k+2];
        uint32_t ix = (uint32_t)floorf(obs[4u*k] + 0.5f);
        uint32_t iy = (uint32_t)floorf(obs[4u*k+1] + 0.5f);
        oix[k] = ix < W ? ix : W - 1u;
        oiy[k] = iy < H ? iy : H - 1u;
    }
    float *hiz3 = NULL;
    if (use_hiz) {
        size_t off = 0u;
        const float *src = dem; uint32_t sh = H, sw = W;
        for (int l = 0; l < 4; l++) {
            float *dst = v->hiz_buf + off;
            uint32_t dh = v->lh[l], dw = v->lw[l];
            for (uint32_t y = 0u; y < dh; y++) {
                uint32_t sy0 = y << 1, sy1 = sy0 + 1u < sh ? sy0 + 1u : sy0;
                const float *r0 = src + (size_t)sy0*sw, *r1 = src + (size_t)sy1*sw;
                float *dr = dst + (size_t)y*dw;
                for (uint32_t x = 0u; x < dw; x++) {
                    uint32_t sx0 = x << 1, sx1 = sx0 + 1u < sw ? sx0 + 1u : sx0;
                    dr[x] = fmaxf(fmaxf(r0[sx0], r0[sx1]), fmaxf(r1[sx0], r1[sx1]));
                }
            }
            if (l == 3) hiz3 = dst;
            off += (size_t)dh * dw;
            src = dst; sh = dh; sw = dw;
        }
    }
    const float *oz_p = oz; const uint32_t *oix_p = oix, *oiy_p = oiy;
    const uint32_t lh3 = v->lh[3], lw3 = v->lw[3];
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t y0 = (uint32_t)(((uint64_t)H * t) / RVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            size_t ro = (size_t)y * W;
            for (uint32_t x = 0u; x < W; x++) {
                uint32_t cnt = 0u;
                for (uint32_t k = 0u; k < K; k++) {
                    float ox = obs[4u*k], oy = obs[4u*k+1], mr = obs[4u*k+3];
                    float dx_c = (float)x - ox, dy_c = (float)y - oy;
                    float dist = hypotf(dx_c * cx, dy_c * cy);
                    if (mr > 0.0f && dist > mr) continue;
                    float dz_tgt = dem[ro + x] - cfac * dist * dist - oz_p[k];
                    uint32_t ns = (uint32_t)ceilf(fmaxf(fabsf(dx_c), fabsf(dy_c)));
                    if (ns <= 1u) { cnt++; continue; }
                    float inv_n = 1.0f / (float)ns;
                    int vis = 1;
                    for (uint32_t s = 1u; s < ns;) {
                        uint32_t se = use_hiz ? (s + 15u < ns ? s + 15u : ns - 1u) : (ns - 1u);
                        if (use_hiz && se - s >= 7u) {
                            float t0 = (float)s * inv_n, t1 = (float)se * inv_n;
                            float px0 = ox + t0*dx_c, px1 = ox + t1*dx_c;
                            float py0 = oy + t0*dy_c, py1 = oy + t1*dy_c;
                            uint32_t ix0 = (uint32_t)floorf(fminf(px0, px1) + 0.5f);
                            uint32_t ix1 = (uint32_t)floorf(fmaxf(px0, px1) + 0.5f);
                            uint32_t iy0 = (uint32_t)floorf(fminf(py0, py1) + 0.5f);
                            uint32_t iy1 = (uint32_t)floorf(fmaxf(py0, py1) + 0.5f);
                            uint32_t bx0 = ix0 >> 4, bx1 = (ix1 < W ? ix1 : W - 1u) >> 4;
                            uint32_t by0 = iy0 >> 4, by1 = (iy1 < H ? iy1 : H - 1u) >> 4;
                            if (bx1 >= lw3) bx1 = lw3 - 1u;
                            if (by1 >= lh3) by1 = lh3 - 1u;
                            float bm = -FLT_MAX;
                            for (uint32_t by = by0; by <= by1; by++)
                                for (uint32_t bx = bx0; bx <= bx1; bx++)
                                    if (hiz3[(size_t)by*lw3 + bx] > bm) bm = hiz3[(size_t)by*lw3 + bx];
                            float d0 = t0 * dist;
                            if (bm - cfac * d0 * d0 <= oz_p[k] + fminf(t0 * dz_tgt, t1 * dz_tgt)) {
                                s = se + 1u; continue;
                            }
                        }
                        for (uint32_t p = s; p <= se; p++) {
                            float tf = (float)p * inv_n;
                            uint32_t ix = (uint32_t)floorf(ox + tf * dx_c + 0.5f);
                            uint32_t iy = (uint32_t)floorf(oy + tf * dy_c + 0.5f);
                            if (ix >= W) ix = W - 1u;
                            if (iy >= H) iy = H - 1u;
                            if ((ix == oix_p[k] && iy == oiy_p[k]) || (ix == x && iy == y)) continue;
                            float ds = tf * dist;
                            if ((dem[(size_t)iy*W + ix] - cfac * ds * ds - oz_p[k]) > tf * dz_tgt) {
                                vis = 0; break;
                            }
                        }
                        if (!vis) break;
                        s = se + 1u;
                    }
                    cnt += (uint32_t)vis;
                }
                vis_out[ro + x] = (float)cnt;
            }
        }
    });
}

static int rvs_view_verify(const rvs_view_state *v, const float *vis,
                           char *note, size_t nsz)
{
    const float *dem = (const float *)v->dem_o.contents;
    const float *obs = (const float *)v->obs_o.contents;
    const uint32_t H = v->H, W = v->W, K = v->K;
    if (!isfinite(vis[0])) { snprintf(note, nsz, "out[0]=nonfinite"); return 0; }
    const double cx = v->params.cell_x, cy = v->params.cell_y;
    const double cfac = 0.5 * (1.0 - v->params.refraction_coeff) / v->params.earth_radius;
    uint64_t st = 168505ull;
    uint32_t mism = 0u, samples = 1024u;
    for (uint32_t s = 0u; s < samples; s++) {
        uint32_t y = (s == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % H);
        uint32_t x = (s == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % W);
        float got = vis[(size_t)y * W + x];
        if (!isfinite(got) || got < 0.0f || got > (float)K) {
            snprintf(note, nsz, "bad vis at (%u,%u)", y, x);
            return 0;
        }
        uint32_t ref_c = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            double ox = obs[4u*k], oy = obs[4u*k+1], oh = obs[4u*k+2], mr = obs[4u*k+3];
            uint32_t x0 = (uint32_t)ox, y0 = (uint32_t)oy;
            uint32_t x1 = x0 + 1u < W ? x0 + 1u : x0, y1 = y0 + 1u < H ? y0 + 1u : y0;
            double fx = ox - x0, fy = oy - y0;
            double zg = (1.0 - fy) * ((1.0 - fx) * dem[(size_t)y0*W+x0] + fx * dem[(size_t)y0*W+x1]) +
                        fy * ((1.0 - fx) * dem[(size_t)y1*W+x0] + fx * dem[(size_t)y1*W+x1]);
            double zo = zg + oh;
            double dx_c = (double)x - ox, dy_c = (double)y - oy;
            double dist = hypot(dx_c * cx, dy_c * cy);
            if (mr > 0.0 && dist > mr) continue;
            double dz_t = (double)dem[(size_t)y*W + x] - cfac * dist * dist - zo;
            uint32_t ns = (uint32_t)ceil(fmax(fabs(dx_c), fabs(dy_c)));
            uint32_t oix = (uint32_t)floor(ox + 0.5), oiy = (uint32_t)floor(oy + 0.5);
            int ok = 1;
            for (uint32_t p = 1u; p < ns; p++) {
                double tf = (double)p / (double)ns;
                uint32_t ix = (uint32_t)floor(ox + tf * dx_c + 0.5);
                uint32_t iy = (uint32_t)floor(oy + tf * dy_c + 0.5);
                if (ix >= W) ix = W - 1u;
                if (iy >= H) iy = H - 1u;
                if ((ix == oix && iy == oiy) || (ix == x && iy == y)) continue;
                double ds = tf * dist;
                if (((double)dem[(size_t)iy*W + ix] - cfac * ds * ds - zo) > tf * dz_t) {
                    ok = 0; break;
                }
            }
            ref_c += (uint32_t)ok;
        }
        if ((uint32_t)got != ref_c) mism++;
    }
    double rate = (double)mism / (double)samples;
    snprintf(note, nsz, "mism=%u/%u", mism, samples);
    return rate < 1e-2 && vis[0] == (float)vis[0] && (mism == 0u || (uint32_t)vis[0] <= K) && rate < 5e-3;
}

// ---------------------------------------------------------------------------
// Case 6: terrain.hetero.pip_join.f32
// ---------------------------------------------------------------------------

typedef struct rvs_bb { float x0, y0, x1, y1; } rvs_bb;
typedef struct rvs_bvh { rvs_bb box; uint32_t l, r, s, c; } rvs_bvh;
typedef struct rvs_mit { uint32_t code, pid; } rvs_mit;

typedef struct rvs_pip_state {
    uint32_t n_pts, n_polys, n_verts;
    bm_terrain_pip_params params;
    bm_gpu_terrain *ctx;
    id<MTLBuffer> pts_o, pv_o, ro_o, pid_o, hc_o, bb_o;
    id<MTLBuffer> pts_b, pv_b, ro_b, pid_b, hc_b, bb_b;
    rvs_bb *pbox;
    rvs_mit *items;
    rvs_bvh *nodes;
} rvs_pip_state;

static void rvs_pip_free(rvs_pip_state *p)
{
    if (p->ctx) { bm_gpu_terrain_free(p->ctx); p->ctx = NULL; }
    free(p->pbox); p->pbox = NULL;
    free(p->items); p->items = NULL;
    free(p->nodes); p->nodes = NULL;
    p->pts_o = nil; p->pv_o = nil; p->ro_o = nil; p->pid_o = nil; p->hc_o = nil; p->bb_o = nil;
    p->pts_b = nil; p->pv_b = nil; p->ro_b = nil; p->pid_b = nil; p->hc_b = nil; p->bb_b = nil;
}

static inline int rvs_pip_poly(float px, float py, uint32_t pid,
                               const float *verts, const uint32_t *ro)
{
    uint32_t v0 = ro[pid], v1 = ro[pid + 1u];
    int wn = 0;
    double ax = verts[2u*(v1-1u)], ay = verts[2u*(v1-1u)+1u];
    for (uint32_t v = v0; v < v1; v++) {
        double bx = verts[2u*v], by = verts[2u*v+1u];
        double cr = (bx - ax) * ((double)py - ay) - (by - ay) * ((double)px - ax);
        if (cr == 0.0 && px >= fmin(ax, bx) && px <= fmax(ax, bx) &&
            py >= fmin(ay, by) && py <= fmax(ay, by)) return 1;
        if (ay <= py) { if (by > py && cr > 0.0) wn++; }
        else          { if (by <= py && cr < 0.0) wn--; }
        ax = bx; ay = by;
    }
    return wn != 0;
}

static int rvs_cmp_mit(const void *a, const void *b)
{
    const rvs_mit *x = (const rvs_mit *)a, *y = (const rvs_mit *)b;
    if (x->code != y->code) return x->code < y->code ? -1 : 1;
    return x->pid < y->pid ? -1 : (x->pid > y->pid ? 1 : 0);
}

static uint32_t rvs_bvh_build(rvs_bvh *nd, uint32_t *nn, const rvs_mit *it,
                              const rvs_bb *pb, uint32_t lo, uint32_t hi)
{
    uint32_t i = (*nn)++;
    rvs_bb bb = pb[it[lo].pid];
    for (uint32_t k = lo + 1u; k < hi; k++) {
        rvs_bb b = pb[it[k].pid];
        if (b.x0 < bb.x0) bb.x0 = b.x0; if (b.y0 < bb.y0) bb.y0 = b.y0;
        if (b.x1 > bb.x1) bb.x1 = b.x1; if (b.y1 > bb.y1) bb.y1 = b.y1;
    }
    nd[i].box = bb;
    uint32_t cnt = hi - lo;
    if (cnt <= 4u) { nd[i].l = nd[i].r = UINT32_MAX; nd[i].s = lo; nd[i].c = cnt; return i; }
    uint32_t mid = lo + (cnt >> 1);
    nd[i].s = 0u; nd[i].c = 0u;
    nd[i].l = rvs_bvh_build(nd, nn, it, pb, lo, mid);
    nd[i].r = rvs_bvh_build(nd, nn, it, pb, mid, hi);
    return i;
}

static void rvs_pip_run_gcd(const rvs_pip_state *p, int use_bvh)
{
    const float *pts = (const float *)p->pts_b.contents;
    const float *verts = (const float *)p->pv_b.contents;
    const uint32_t *ro = (const uint32_t *)p->ro_b.contents;
    int32_t *pid_o = (int32_t *)p->pid_b.contents;
    uint32_t *hc_o = (uint32_t *)p->hc_b.contents;
    uint32_t *bb_o = (uint32_t *)p->bb_b.contents;
    const uint32_t NP = p->n_polys, N = p->n_pts;
    // Build AABBs + optional BVH from scratch inside timed call (matches ours!)
    float gx0 = FLT_MAX, gy0 = FLT_MAX, gx1 = -FLT_MAX, gy1 = -FLT_MAX;
    for (uint32_t k = 0u; k < NP; k++) {
        uint32_t v0 = ro[k], v1 = ro[k + 1u];
        rvs_bb b = {verts[2u*v0], verts[2u*v0+1u], verts[2u*v0], verts[2u*v0+1u]};
        for (uint32_t v = v0 + 1u; v < v1; v++) {
            float vx = verts[2u*v], vy = verts[2u*v+1u];
            if (vx < b.x0) b.x0 = vx; if (vx > b.x1) b.x1 = vx;
            if (vy < b.y0) b.y0 = vy; if (vy > b.y1) b.y1 = vy;
        }
        p->pbox[k] = b;
        float cx = 0.5f * (b.x0 + b.x1), cy = 0.5f * (b.y0 + b.y1);
        if (cx < gx0) gx0 = cx; if (cx > gx1) gx1 = cx;
        if (cy < gy0) gy0 = cy; if (cy > gy1) gy1 = cy;
    }
    if (use_bvh) {
        float sx = gx1 > gx0 ? gx1 - gx0 : 1.0f, sy = gy1 > gy0 ? gy1 - gy0 : 1.0f;
        for (uint32_t k = 0u; k < NP; k++) {
            uint32_t qx = (uint32_t)(((0.5f*(p->pbox[k].x0+p->pbox[k].x1) - gx0) / sx) * 65535.0f);
            uint32_t qy = (uint32_t)(((0.5f*(p->pbox[k].y0+p->pbox[k].y1) - gy0) / sy) * 65535.0f);
            qx = (qx | (qx << 8)) & 0x00FF00FFu; qx = (qx | (qx << 4)) & 0x0F0F0F0Fu;
            qx = (qx | (qx << 2)) & 0x33333333u; qx = (qx | (qx << 1)) & 0x55555555u;
            qy = (qy | (qy << 8)) & 0x00FF00FFu; qy = (qy | (qy << 4)) & 0x0F0F0F0Fu;
            qy = (qy | (qy << 2)) & 0x33333333u; qy = (qy | (qy << 1)) & 0x55555555u;
            p->items[k] = (rvs_mit){(qy << 1) | qx, k};
        }
        qsort(p->items, NP, sizeof(rvs_mit), rvs_cmp_mit);
        uint32_t nn = 0u;
        rvs_bvh_build(p->nodes, &nn, p->items, p->pbox, 0u, NP);
    }
    dispatch_apply(RVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)N * t) / RVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)N * (t + 1u)) / RVS_CPU_THREADS);
        for (uint32_t i = s0; i < s1; i++) {
            float px = pts[2u*i], py = pts[2u*i+1u];
            int32_t best = -1; uint32_t h = 0u, bb = 0u;
            if (use_bvh) {
                uint32_t stk[64], sp = 1u; stk[0] = 0u;
                while (sp > 0u) {
                    const rvs_bvh *nd = &p->nodes[stk[--sp]];
                    if (px < nd->box.x0 || px > nd->box.x1 || py < nd->box.y0 || py > nd->box.y1) continue;
                    if (nd->c > 0u) {
                        for (uint32_t k = 0u; k < nd->c; k++) {
                            uint32_t pid = p->items[nd->s + k].pid;
                            rvs_bb b = p->pbox[pid];
                            if (px < b.x0 || px > b.x1 || py < b.y0 || py > b.y1) continue;
                            bb++;
                            if (rvs_pip_poly(px, py, pid, verts, ro)) {
                                h++; if (best < 0 || (int32_t)pid < best) best = (int32_t)pid;
                            }
                        }
                    } else { stk[sp++] = nd->r; stk[sp++] = nd->l; }
                }
            } else {
                for (uint32_t pid = 0u; pid < NP; pid++) {
                    rvs_bb b = p->pbox[pid];
                    if (px < b.x0 || px > b.x1 || py < b.y0 || py > b.y1) continue;
                    bb++;
                    if (rvs_pip_poly(px, py, pid, verts, ro)) {
                        h++; if (best < 0) best = (int32_t)pid;
                    }
                }
            }
            pid_o[i] = best; hc_o[i] = h; bb_o[i] = bb;
        }
    });
}

static int rvs_pip_verify(const rvs_pip_state *p, const int32_t *pid_o,
                          const uint32_t *hc_o, const uint32_t *bb_o,
                          char *note, size_t nsz)
{
    const float *pts = (const float *)p->pts_o.contents;
    const float *verts = (const float *)p->pv_o.contents;
    const uint32_t *ro = (const uint32_t *)p->ro_o.contents;
    if (pid_o[0] < -1 || pid_o[0] >= (int32_t)p->n_polys) {
        snprintf(note, nsz, "pid[0]=%d invalid", pid_o[0]);
        return 0;
    }
    uint64_t st = 168506ull;
    uint32_t mism = 0u, samples = 2048u;
    for (uint32_t s = 0u; s < samples; s++) {
        uint32_t i = (s == 0u) ? 0u : (uint32_t)(rvs_sm64(&st) % p->n_pts);
        float px = pts[2u*i], py = pts[2u*i+1u];
        int32_t rbest = -1; uint32_t rh = 0u, rbb = 0u;
        for (uint32_t pid = 0u; pid < p->n_polys; pid++) {
            uint32_t v0 = ro[pid], v1 = ro[pid + 1u];
            float x0 = verts[2u*v0], x1 = x0, y0 = verts[2u*v0+1u], y1 = y0;
            for (uint32_t v = v0 + 1u; v < v1; v++) {
                float vx = verts[2u*v], vy = verts[2u*v+1u];
                if (vx < x0) x0 = vx; if (vx > x1) x1 = vx;
                if (vy < y0) y0 = vy; if (vy > y1) y1 = vy;
            }
            if (px < x0 || px > x1 || py < y0 || py > y1) continue;
            rbb++;
            if (rvs_pip_poly(px, py, pid, verts, ro)) {
                rh++; if (rbest < 0) rbest = (int32_t)pid;
            }
        }
        if (pid_o[i] != rbest || hc_o[i] != rh || bb_o[i] != rbb) mism++;
    }
    snprintf(note, nsz, "mism=%u/%u", mism, samples);
    return mism == 0u;
}

// ---------------------------------------------------------------------------
// Unified Wrapper, Candidate Trial Selector & vs_terrain_prepare
// ---------------------------------------------------------------------------

typedef struct rvs_state {
    rvs_kind kind;
    rvs_cand best_cand;
    int has_geod, has_morph, has_fill, has_flow, has_view, has_pip;
    rvs_geod_state geod;
    rvs_morph_state morph;
    rvs_fill_state fill;
    rvs_flow_state flow;
    rvs_view_state view;
    rvs_pip_state pip;
} rvs_state;

static void rvs_release(void *vstate)
{
    rvs_state *st = (rvs_state *)vstate;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->has_geod) rvs_geod_free(&st->geod);
        if (st->has_morph) rvs_morph_free(&st->morph);
        if (st->has_fill) rvs_fill_free(&st->fill);
        if (st->has_flow) rvs_flow_free(&st->flow);
        if (st->has_view) rvs_view_free(&st->view);
        if (st->has_pip) rvs_pip_free(&st->pip);
    }
    free(st);
}

static bm_status rvs_run_ours_once(rvs_state *st)
{
    switch (st->kind) {
    case RVS_HETERO_GEOD:
        return bm_gpu_terrain_geodesic_f32(
            st->geod.ctx, rvs_buf(st->geod.pa_o), rvs_buf(st->geod.pb_o),
            rvs_buf(st->geod.dist_o), rvs_buf(nil), rvs_buf(nil),
            &st->geod.params, NULL);
    case RVS_HETERO_MORPH:
        return bm_gpu_terrain_morphometry_f32(
            st->morph.ctx, rvs_buf(st->morph.dem_o), rvs_buf(st->morph.sl_o),
            rvs_buf(st->morph.asp_o), rvs_buf(st->morph.pl_o),
            rvs_buf(st->morph.pr_o), rvs_buf(nil), rvs_buf(st->morph.sh_o),
            rvs_buf(nil), &st->morph.params, NULL);
    case RVS_GPU_FILL:
        return bm_gpu_terrain_fill_sinks_f32(
            st->fill.ctx, rvs_buf(st->fill.dem_o), rvs_buf(st->fill.w_o),
            &st->fill.params, NULL);
    case RVS_GPU_FLOW:
        return bm_gpu_terrain_flow_accum_f32(
            st->flow.ctx, rvs_buf(st->flow.dem_o), rvs_buf(st->flow.acc_o),
            rvs_buf(st->flow.d8_o), rvs_buf(nil), rvs_buf(st->flow.twi_o),
            &st->flow.params, NULL);
    case RVS_HETERO_VIEW:
        return bm_gpu_terrain_viewshed_f32(
            st->view.ctx, rvs_buf(st->view.dem_o), rvs_buf(st->view.obs_o),
            rvs_buf(st->view.vis_o), rvs_buf(nil), &st->view.params, NULL);
    case RVS_HETERO_PIP:
        return bm_gpu_terrain_pip_join_f32(
            st->pip.ctx, rvs_buf(st->pip.pts_o), rvs_buf(st->pip.pv_o),
            rvs_buf(st->pip.ro_o), rvs_buf(nil), rvs_buf(st->pip.pid_o),
            rvs_buf(st->pip.hc_o), rvs_buf(st->pip.bb_o), &st->pip.params, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status rvs_run_base_once(rvs_state *st, rvs_cand c)
{
    switch (st->kind) {
    case RVS_HETERO_GEOD:
        if (c == RC_GCD_10C) { rvs_geod_run_gcd(&st->geod); return BM_OK; }
        if (c == RC_VFORCE_10C) { rvs_geod_run_vforce(&st->geod); return BM_OK; }
        return rvs_mps_run(&st->geod.mb, &st->geod.ma, c);
    case RVS_HETERO_MORPH:
        if (c == RC_GCD_10C) { rvs_morph_run_gcd(&st->morph); return BM_OK; }
        if (c == RC_VDSP_10C) { rvs_morph_run_vdsp(&st->morph); return BM_OK; }
        return rvs_mps_run(&st->morph.mb, &st->morph.ma, c);
    case RVS_GPU_FILL:
        if (c == RC_BARNES_1T) {
            rvs_fill_run_barnes(&st->fill, (float *)st->fill.w_b.contents);
            return BM_OK;
        }
        rvs_fill_run_gcd(&st->fill);
        return BM_OK;
    case RVS_GPU_FLOW:
        if (c == RC_KAHN_1T) {
            rvs_flow_run_kahn_1t(&st->flow, (float *)st->flow.acc_b.contents,
                                 (uint32_t *)st->flow.d8_b.contents,
                                 (float *)st->flow.twi_b.contents);
            return BM_OK;
        }
        rvs_flow_run_gcd(&st->flow);
        return BM_OK;
    case RVS_HETERO_VIEW:
        rvs_view_run_gcd(&st->view, c == RC_GCD_HIZ ? 1 : 0);
        return BM_OK;
    case RVS_HETERO_PIP:
        rvs_pip_run_gcd(&st->pip, c == RC_GCD_10C ? 1 : 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void rvs_corrupt_side(rvs_state *st, int side)
{
    switch (st->kind) {
    case RVS_HETERO_GEOD:
        ((float *)(side == VS_OURS ? st->geod.dist_o.contents : st->geod.dist_b.contents))[0] = NAN;
        break;
    case RVS_HETERO_MORPH:
        ((float *)(side == VS_OURS ? st->morph.sl_o.contents : st->morph.sl_b.contents))[0] = NAN;
        break;
    case RVS_GPU_FILL:
        ((float *)(side == VS_OURS ? st->fill.w_o.contents : st->fill.w_b.contents))[0] = NAN;
        break;
    case RVS_GPU_FLOW:
        ((float *)(side == VS_OURS ? st->flow.acc_o.contents : st->flow.acc_b.contents))[0] = NAN;
        break;
    case RVS_HETERO_VIEW:
        ((float *)(side == VS_OURS ? st->view.vis_o.contents : st->view.vis_b.contents))[0] = NAN;
        break;
    case RVS_HETERO_PIP:
        ((int32_t *)(side == VS_OURS ? st->pip.pid_o.contents : st->pip.pid_b.contents))[0] = 0x7FC00000;
        break;
    }
}

static int rvs_verify_side(const rvs_state *st, int side, char *note, size_t nsz)
{
    switch (st->kind) {
    case RVS_HETERO_GEOD:
        return rvs_geod_verify(
            &st->geod,
            (const float *)(side == VS_OURS ? st->geod.dist_o.contents : st->geod.dist_b.contents),
            note, nsz);
    case RVS_HETERO_MORPH:
        return rvs_morph_verify(
            &st->morph,
            (const float *)(side == VS_OURS ? st->morph.sl_o.contents : st->morph.sl_b.contents),
            (const float *)(side == VS_OURS ? st->morph.asp_o.contents : st->morph.asp_b.contents),
            (const float *)(side == VS_OURS ? st->morph.pl_o.contents : st->morph.pl_b.contents),
            (const float *)(side == VS_OURS ? st->morph.pr_o.contents : st->morph.pr_b.contents),
            (const float *)(side == VS_OURS ? st->morph.sh_o.contents : st->morph.sh_b.contents),
            note, nsz);
    case RVS_GPU_FILL:
        return rvs_fill_verify(
            &st->fill,
            (const float *)(side == VS_OURS ? st->fill.w_o.contents : st->fill.w_b.contents),
            note, nsz);
    case RVS_GPU_FLOW:
        return rvs_flow_verify(
            &st->flow,
            (const float *)(side == VS_OURS ? st->flow.acc_o.contents : st->flow.acc_b.contents),
            (const uint32_t *)(side == VS_OURS ? st->flow.d8_o.contents : st->flow.d8_b.contents),
            note, nsz);
    case RVS_HETERO_VIEW:
        return rvs_view_verify(
            &st->view,
            (const float *)(side == VS_OURS ? st->view.vis_o.contents : st->view.vis_b.contents),
            note, nsz);
    case RVS_HETERO_PIP:
        return rvs_pip_verify(
            &st->pip,
            (const int32_t *)(side == VS_OURS ? st->pip.pid_o.contents : st->pip.pid_b.contents),
            (const uint32_t *)(side == VS_OURS ? st->pip.hc_o.contents : st->pip.hc_b.contents),
            (const uint32_t *)(side == VS_OURS ? st->pip.bb_o.contents : st->pip.bb_b.contents),
            note, nsz);
    }
    return 0;
}

static bm_status rvs_sample(void *vstate, int side, uint32_t calls, uint64_t *ns)
{
    rvs_state *st = (rvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = side == VS_OURS ? rvs_run_ours_once(st)
                                      : rvs_run_base_once(st, st->best_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_terrain_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size, "dimension out of uint32 range");
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        bm_status st = rvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        rvs_kind kind;
        if (strcmp(request->name, "terrain.hetero.geodesic.f32") == 0) {
            kind = RVS_HETERO_GEOD;
            if (request->dim_count != 2) {
                snprintf(message, message_size, "geodesic expects MxN");
                return BM_ERR_ARG;
            }
        } else if (strcmp(request->name, "terrain.hetero.morphometry.f32") == 0) {
            kind = RVS_HETERO_MORPH;
            if (request->dim_count != 2 || request->dims[0] < 3 || request->dims[1] < 3) {
                snprintf(message, message_size, "morphometry expects HxW (>=3)");
                return BM_ERR_ARG;
            }
        } else if (strcmp(request->name, "gpu.terrain.fill_sinks.f32") == 0) {
            kind = RVS_GPU_FILL;
            if (request->dim_count != 2 || request->dims[0] < 3 || request->dims[1] < 3) {
                snprintf(message, message_size, "fill_sinks expects HxW (>=3)");
                return BM_ERR_ARG;
            }
        } else if (strcmp(request->name, "gpu.terrain.flow_accum.f32") == 0) {
            kind = RVS_GPU_FLOW;
            if (request->dim_count != 2 || request->dims[0] < 3 || request->dims[1] < 3) {
                snprintf(message, message_size, "flow_accum expects HxW (>=3)");
                return BM_ERR_ARG;
            }
        } else if (strcmp(request->name, "terrain.hetero.viewshed.f32") == 0) {
            kind = RVS_HETERO_VIEW;
            if (request->dim_count != 3 || request->dims[0] < 2 || request->dims[1] < 2 ||
                request->dims[2] > BM_TERRAIN_MAX_VIEWSHED_OBS) {
                snprintf(message, message_size, "viewshed expects HxWxK (K<=%u)",
                         BM_TERRAIN_MAX_VIEWSHED_OBS);
                return BM_ERR_ARG;
            }
        } else if (strcmp(request->name, "terrain.hetero.pip_join.f32") == 0) {
            kind = RVS_HETERO_PIP;
            if (request->dim_count != 2) {
                snprintf(message, message_size, "pip_join expects N_ptsxN_polys");
                return BM_ERR_ARG;
            }
        } else {
            snprintf(message, message_size, "unknown terrain case '%s'", request->name);
            return BM_ERR_ARG;
        }

        rvs_state *s = (rvs_state *)calloc(1u, sizeof(rvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;

        rvs_cand cands[RVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;
        uint64_t rng = 168777ull;

        if (kind == RVS_HETERO_GEOD) {
            uint32_t M = (uint32_t)request->dims[0], N = (uint32_t)request->dims[1];
            uint64_t ram = 2ull * (uint64_t)M * N * 4ull + 10ull * 10ull * N * 4ull;
            if (ram > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "geodesic exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_geod_state *g = &s->geod;
            g->M = M; g->N = N;
            g->params = bm_terrain_geodesic_params_default(M, N);
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_HETERO, &g->ctx, message, message_size);
            if (st != BM_OK) { rvs_geod_free(g); rvs_release(s); return st; }
            g->pa_o = rvs_alloc_shared((size_t)M * 8u);
            g->pb_o = rvs_alloc_shared((size_t)N * 8u);
            g->dist_o = rvs_alloc_shared((size_t)M * N * 4u);
            g->pa_b = rvs_alloc_shared((size_t)M * 8u);
            g->pb_b = rvs_alloc_shared((size_t)N * 8u);
            g->dist_b = rvs_alloc_shared((size_t)M * N * 4u);
            g->m_sU1 = rvs_alloc_shared((size_t)M * 4u); g->m_cU1 = rvs_alloc_shared((size_t)M * 4u);
            g->m_U1 = rvs_alloc_shared((size_t)M * 4u);  g->m_L1 = rvs_alloc_shared((size_t)M * 4u);
            g->m_sU2 = rvs_alloc_shared((size_t)N * 4u); g->m_cU2 = rvs_alloc_shared((size_t)N * 4u);
            g->m_U2 = rvs_alloc_shared((size_t)N * 4u);  g->m_L2 = rvs_alloc_shared((size_t)N * 4u);
            g->vf_tmp = (float *)malloc((size_t)RVS_CPU_THREADS * 10u * N * 4u);
            if (!g->pa_o || !g->pb_o || !g->dist_o || !g->pa_b || !g->pb_b || !g->dist_b ||
                !g->m_sU1 || !g->m_cU1 || !g->m_U1 || !g->m_L1 || !g->m_sU2 || !g->m_cU2 ||
                !g->m_U2 || !g->m_L2 || !g->vf_tmp) {
                rvs_geod_free(g); rvs_release(s);
                snprintf(message, message_size, "OOM allocating geodesic buffers");
                return BM_ERR_MEMORY;
            }
            s->has_geod = 1;
            float *pa = (float *)g->pa_o.contents, *pb = (float *)g->pb_o.contents;
            const double omf = 1.0 - BM_TERRAIN_WGS84_F;
            for (uint32_t i = 0u; i < M; i++) {
                double la = -65.0 + 130.0 * rvs_u01(&rng);
                double lo = -120.0 + 240.0 * rvs_u01(&rng);
                pa[2u*i] = (float)la; pa[2u*i+1u] = (float)lo;
                double U = atan(omf * tan(la * RVS_DEG2RAD));
                ((float *)g->m_sU1.contents)[i] = (float)sin(U);
                ((float *)g->m_cU1.contents)[i] = (float)cos(U);
                ((float *)g->m_U1.contents)[i] = (float)U;
                ((float *)g->m_L1.contents)[i] = (float)(lo * RVS_DEG2RAD);
            }
            for (uint32_t j = 0u; j < N; j++) {
                double la = -65.0 + 130.0 * rvs_u01(&rng);
                double lo = -120.0 + 240.0 * rvs_u01(&rng);
                pb[2u*j] = (float)la; pb[2u*j+1u] = (float)lo;
                double U = atan(omf * tan(la * RVS_DEG2RAD));
                ((float *)g->m_sU2.contents)[j] = (float)sin(U);
                ((float *)g->m_cU2.contents)[j] = (float)cos(U);
                ((float *)g->m_U2.contents)[j] = (float)U;
                ((float *)g->m_L2.contents)[j] = (float)(lo * RVS_DEG2RAD);
            }
            memcpy(g->pa_b.contents, pa, (size_t)M * 8u);
            memcpy(g->pb_b.contents, pb, (size_t)N * 8u);
            cands[n_cands++] = RC_VFORCE_10C;
            cands[n_cands++] = RC_GCD_10C;
            g->has_mps = rvs_geod_build_mps(g);
            if (g->has_mps) {
                cands[n_cands++] = RC_MPSG_EXL1;
                cands[n_cands++] = RC_MPSG_EXL0;
                cands[n_cands++] = RC_MPSG_L1;
                cands[n_cands++] = RC_MPSG_L0;
            }
            bytes = (double)((size_t)M * 8u + (size_t)N * 8u + (size_t)M * N * 4u);
            flops = (double)M * (double)N * 140.0;
        } else if (kind == RVS_HETERO_MORPH) {
            uint32_t H = (uint32_t)request->dims[0], W = (uint32_t)request->dims[1];
            uint64_t nb = (uint64_t)H * W * 4ull;
            if (12ull * nb > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "morphometry exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_morph_state *m = &s->morph;
            m->H = H; m->W = W;
            m->params = bm_terrain_morph_params_default(H, W, 10.0f, 10.0f);
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_HETERO, &m->ctx, message, message_size);
            if (st != BM_OK) { rvs_morph_free(m); rvs_release(s); return st; }
            m->dem_o = rvs_alloc_shared(nb); m->sl_o = rvs_alloc_shared(nb);
            m->asp_o = rvs_alloc_shared(nb); m->pl_o = rvs_alloc_shared(nb);
            m->pr_o = rvs_alloc_shared(nb);  m->sh_o = rvs_alloc_shared(nb);
            m->dem_b = rvs_alloc_shared(nb); m->sl_b = rvs_alloc_shared(nb);
            m->asp_b = rvs_alloc_shared(nb); m->pl_b = rvs_alloc_shared(nb);
            m->pr_b = rvs_alloc_shared(nb);  m->sh_b = rvs_alloc_shared(nb);
            m->vdsp_tmp = (float *)malloc((size_t)RVS_CPU_THREADS * 5u * W * 4u);
            if (!m->dem_o || !m->sl_o || !m->asp_o || !m->pl_o || !m->pr_o || !m->sh_o ||
                !m->dem_b || !m->sl_b || !m->asp_b || !m->pl_b || !m->pr_b || !m->sh_b ||
                !m->vdsp_tmp) {
                rvs_morph_free(m); rvs_release(s);
                snprintf(message, message_size, "OOM allocating morphometry buffers");
                return BM_ERR_MEMORY;
            }
            s->has_morph = 1;
            rvs_make_dem((float *)m->dem_o.contents, H, W, 168102ull);
            memcpy(m->dem_b.contents, m->dem_o.contents, nb);
            cands[n_cands++] = RC_GCD_10C;
            cands[n_cands++] = RC_VDSP_10C;
            m->has_mps = rvs_morph_build_mps(m);
            if (m->has_mps) {
                cands[n_cands++] = RC_MPSG_EXL1;
                cands[n_cands++] = RC_MPSG_EXL0;
                cands[n_cands++] = RC_MPSG_L1;
                cands[n_cands++] = RC_MPSG_L0;
            }
            bytes = 6.0 * (double)nb;
            flops = 65.0 * (double)H * (double)W;
        } else if (kind == RVS_GPU_FILL) {
            uint32_t H = (uint32_t)request->dims[0], W = (uint32_t)request->dims[1];
            uint64_t N = (uint64_t)H * W, nb = N * 4ull;
            if (N * 28ull > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "fill_sinks exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_fill_state *f = &s->fill;
            f->H = H; f->W = W;
            f->params = bm_terrain_fill_params_default(H, W);
            f->params.epsilon = 1e-3f;
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_GPU, &f->ctx, message, message_size);
            if (st != BM_OK) { rvs_fill_free(f); rvs_release(s); return st; }
            uint32_t ntx = (W + 63u) / 64u, nty = (H + 63u) / 64u;
            f->dem_o = rvs_alloc_shared(nb); f->w_o = rvs_alloc_shared(nb);
            f->dem_b = rvs_alloc_shared(nb); f->w_b = rvs_alloc_shared(nb);
            f->ref_w = (float *)malloc(nb);
            f->pf_heap = (rvs_pf_node *)malloc(N * sizeof(rvs_pf_node));
            f->pf_vis = (uint8_t *)malloc(N);
            f->pd_act0 = (uint8_t *)malloc((size_t)ntx * nty);
            f->pd_act1 = (uint8_t *)malloc((size_t)ntx * nty);
            if (!f->dem_o || !f->w_o || !f->dem_b || !f->w_b || !f->ref_w ||
                !f->pf_heap || !f->pf_vis || !f->pd_act0 || !f->pd_act1) {
                rvs_fill_free(f); rvs_release(s);
                snprintf(message, message_size, "OOM allocating fill_sinks buffers");
                return BM_ERR_MEMORY;
            }
            s->has_fill = 1;
            rvs_make_dem((float *)f->dem_o.contents, H, W, 168103ull);
            memcpy(f->dem_b.contents, f->dem_o.contents, nb);
            rvs_fill_run_barnes(f, f->ref_w);
            cands[n_cands++] = RC_GCD_10C;
            cands[n_cands++] = RC_BARNES_1T;
            bytes = 2.0 * (double)nb;
            flops = 32.0 * (double)N;
        } else if (kind == RVS_GPU_FLOW) {
            uint32_t H = (uint32_t)request->dims[0], W = (uint32_t)request->dims[1];
            uint64_t N = (uint64_t)H * W, nb = N * 4ull;
            if (N * 56ull > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "flow_accum exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_flow_state *f = &s->flow;
            f->H = H; f->W = W;
            f->params = bm_terrain_flow_params_default(H, W, 10.0f, 10.0f);
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_GPU, &f->ctx, message, message_size);
            if (st != BM_OK) { rvs_flow_free(f); rvs_release(s); return st; }
            f->dem_o = rvs_alloc_shared(nb); f->acc_o = rvs_alloc_shared(nb);
            f->d8_o = rvs_alloc_shared(nb);  f->twi_o = rvs_alloc_shared(nb);
            f->dem_b = rvs_alloc_shared(nb); f->acc_b = rvs_alloc_shared(nb);
            f->d8_b = rvs_alloc_shared(nb);  f->twi_b = rvs_alloc_shared(nb);
            f->ref_acc = (float *)malloc(nb);
            f->ref_d8 = (uint32_t *)malloc(nb);
            f->indeg = (uint32_t *)malloc(nb);
            f->acc_u = (uint32_t *)malloc(nb);
            f->q0 = (uint32_t *)malloc(nb);
            f->q1 = (uint32_t *)malloc(nb);
            if (!f->dem_o || !f->acc_o || !f->d8_o || !f->twi_o || !f->dem_b ||
                !f->acc_b || !f->d8_b || !f->twi_b || !f->ref_acc || !f->ref_d8 ||
                !f->indeg || !f->acc_u || !f->q0 || !f->q1) {
                rvs_flow_free(f); rvs_release(s);
                snprintf(message, message_size, "OOM allocating flow_accum buffers");
                return BM_ERR_MEMORY;
            }
            s->has_flow = 1;
            // Start from filled DEM so realistic long river basins form
            float *raw = (float *)malloc(nb);
            if (raw == NULL) {
                rvs_release(s);
                snprintf(message, message_size, "OOM allocating raw DEM");
                return BM_ERR_MEMORY;
            }
            rvs_make_dem(raw, H, W, 168104ull);
            bm_terrain_fill_params fp = bm_terrain_fill_params_default(H, W);
            fp.epsilon = 1e-3f;
            bm_status fst = bm_cpu_terrain_fill_sinks_f32(raw, (float *)f->dem_o.contents, &fp, NULL);
            free(raw);
            if (fst != BM_OK) { rvs_release(s); return fst; }
            memcpy(f->dem_b.contents, f->dem_o.contents, nb);
            rvs_flow_run_kahn_1t(f, f->ref_acc, f->ref_d8, NULL);
            cands[n_cands++] = RC_GCD_10C;
            cands[n_cands++] = RC_KAHN_1T;
            bytes = 4.0 * (double)nb;
            flops = 24.0 * (double)N;
        } else if (kind == RVS_HETERO_VIEW) {
            uint32_t H = (uint32_t)request->dims[0], W = (uint32_t)request->dims[1],
                     K = (uint32_t)request->dims[2];
            uint64_t nb = (uint64_t)H * W * 4ull;
            if (6ull * nb > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "viewshed exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_view_state *v = &s->view;
            v->H = H; v->W = W; v->K = K;
            v->params = bm_terrain_viewshed_params_default(H, W, K, 15.0f, 15.0f);
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_HETERO, &v->ctx, message, message_size);
            if (st != BM_OK) { rvs_view_free(v); rvs_release(s); return st; }
            size_t hiz_tot = 0u; uint32_t ph = H, pw = W;
            for (int l = 0; l < 4; l++) {
                ph = (ph + 1u) >> 1; pw = (pw + 1u) >> 1;
                v->lh[l] = ph; v->lw[l] = pw;
                hiz_tot += (size_t)ph * pw;
            }
            v->dem_o = rvs_alloc_shared(nb); v->obs_o = rvs_alloc_shared((size_t)K * 16u);
            v->vis_o = rvs_alloc_shared(nb);
            v->dem_b = rvs_alloc_shared(nb); v->obs_b = rvs_alloc_shared((size_t)K * 16u);
            v->vis_b = rvs_alloc_shared(nb);
            v->hiz_buf = (float *)malloc(hiz_tot * 4u);
            if (!v->dem_o || !v->obs_o || !v->vis_o || !v->dem_b || !v->obs_b ||
                !v->vis_b || !v->hiz_buf) {
                rvs_view_free(v); rvs_release(s);
                snprintf(message, message_size, "OOM allocating viewshed buffers");
                return BM_ERR_MEMORY;
            }
            s->has_view = 1;
            rvs_make_dem((float *)v->dem_o.contents, H, W, 168105ull);
            memcpy(v->dem_b.contents, v->dem_o.contents, nb);
            float *op = (float *)v->obs_o.contents;
            for (uint32_t k = 0u; k < K; k++) {
                op[4u*k+0u] = (float)(0.15 + 0.70 * rvs_u01(&rng)) * (float)(W - 1u);
                op[4u*k+1u] = (float)(0.15 + 0.70 * rvs_u01(&rng)) * (float)(H - 1u);
                op[4u*k+2u] = 35.0f;
                op[4u*k+3u] = 0.0f;
            }
            memcpy(v->obs_b.contents, op, (size_t)K * 16u);
            cands[n_cands++] = RC_GCD_HIZ;
            cands[n_cands++] = RC_GCD_10C;
            bytes = 2.0 * (double)nb;
            flops = (double)H * (double)W * (double)K * 40.0;
        } else {
            uint32_t n_pts = (uint32_t)request->dims[0], n_pol = (uint32_t)request->dims[1];
            const uint32_t v_per = 16u;
            uint64_t nv64 = (uint64_t)n_pol * v_per;
            if (nv64 > (uint64_t)UINT32_MAX / 8ull) {
                rvs_release(s);
                snprintf(message, message_size, "too many polygon vertices");
                return BM_ERR_RANGE;
            }
            uint32_t n_verts = (uint32_t)nv64;
            uint64_t ram = 2ull * ((uint64_t)n_pts * 20ull + (uint64_t)n_verts * 8ull);
            if (ram > RVS_MAX_RAM_BYTES) {
                rvs_release(s);
                snprintf(message, message_size, "pip_join exceeds 6 GiB RAM cap");
                return BM_ERR_RANGE;
            }
            rvs_pip_state *p = &s->pip;
            p->n_pts = n_pts; p->n_polys = n_pol; p->n_verts = n_verts;
            p->params = bm_terrain_pip_params_default(n_pts, n_pol, n_pol, n_verts);
            st = bm_gpu_terrain_create((__bridge void *)g_rvs_dev, (__bridge void *)g_rvs_q,
                                       BM_TERRAIN_HETERO, &p->ctx, message, message_size);
            if (st != BM_OK) { rvs_pip_free(p); rvs_release(s); return st; }
            p->pts_o = rvs_alloc_shared((size_t)n_pts * 8u);
            p->pv_o = rvs_alloc_shared((size_t)n_verts * 8u);
            p->ro_o = rvs_alloc_shared(((size_t)n_pol + 1u) * 4u);
            p->pid_o = rvs_alloc_shared((size_t)n_pts * 4u);
            p->hc_o = rvs_alloc_shared((size_t)n_pts * 4u);
            p->bb_o = rvs_alloc_shared((size_t)n_pts * 4u);
            p->pts_b = rvs_alloc_shared((size_t)n_pts * 8u);
            p->pv_b = rvs_alloc_shared((size_t)n_verts * 8u);
            p->ro_b = rvs_alloc_shared(((size_t)n_pol + 1u) * 4u);
            p->pid_b = rvs_alloc_shared((size_t)n_pts * 4u);
            p->hc_b = rvs_alloc_shared((size_t)n_pts * 4u);
            p->bb_b = rvs_alloc_shared((size_t)n_pts * 4u);
            p->pbox = (rvs_bb *)malloc((size_t)n_pol * sizeof(rvs_bb));
            p->items = (rvs_mit *)malloc((size_t)n_pol * sizeof(rvs_mit));
            p->nodes = (rvs_bvh *)malloc((2u * (size_t)n_pol + 1u) * sizeof(rvs_bvh));
            if (!p->pts_o || !p->pv_o || !p->ro_o || !p->pid_o || !p->hc_o || !p->bb_o ||
                !p->pts_b || !p->pv_b || !p->ro_b || !p->pid_b || !p->hc_b || !p->bb_b ||
                !p->pbox || !p->items || !p->nodes) {
                rvs_pip_free(p); rvs_release(s);
                snprintf(message, message_size, "OOM allocating pip_join buffers");
                return BM_ERR_MEMORY;
            }
            s->has_pip = 1;
            float *pv = (float *)p->pv_o.contents, *qp = (float *)p->pts_o.contents;
            uint32_t *ro = (uint32_t *)p->ro_o.contents;
            double span = 1000.0;
            double rad_hi = span / (1.8 * sqrt((double)n_pol));
            for (uint32_t k = 0u; k < n_pol; k++) {
                ro[k] = k * v_per;
                double cx0 = -0.5 * span + span * rvs_u01(&rng);
                double cy0 = -0.5 * span + span * rvs_u01(&rng);
                for (uint32_t vi = 0u; vi < v_per; vi++) {
                    double a = (double)vi * RVS_TWO_PI / (double)v_per;
                    double r = (vi & 1u) == 0u ? rad_hi : (0.42 * rad_hi);
                    pv[2u * (k * v_per + vi)] = (float)(cx0 + r * cos(a));
                    pv[2u * (k * v_per + vi) + 1u] = (float)(cy0 + r * sin(a));
                }
            }
            ro[n_pol] = n_verts;
            for (uint32_t i = 0u; i < n_pts; i++) {
                qp[2u * i] = (float)(-0.55 * span + 1.10 * span * rvs_u01(&rng));
                qp[2u * i + 1u] = (float)(-0.55 * span + 1.10 * span * rvs_u01(&rng));
            }
            memcpy(p->pts_b.contents, qp, (size_t)n_pts * 8u);
            memcpy(p->pv_b.contents, pv, (size_t)n_verts * 8u);
            memcpy(p->ro_b.contents, ro, ((size_t)n_pol + 1u) * 4u);
            cands[n_cands++] = RC_GCD_10C;
            cands[n_cands++] = RC_GCD_AABB;
            bytes = (double)((size_t)n_pts * 20u + (size_t)n_verts * 8u);
            flops = (double)n_pts * 120.0;
        }

        // Run ours once (plus warmup for HETERO calibration), apply optional corrupt, and verify
        st = rvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            rvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) rvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] =
            rvs_verify_side(s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, keep fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char best_check[160] = "no passing candidate";
        char trials_buf[192] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            rvs_cand c = cands[ci];
            bm_status cs = rvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && rvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < RVS_TRIAL_WARM_NS) {
                    if (rvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[RVS_TRIAL_SAMPLES];
                for (int r = 0; r < RVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = rvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, RVS_TRIAL_SAMPLES, sizeof(double), rvs_cmp_double);
                    med = ts[RVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", rvs_cand_name(c), med);
                double sh = rvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                    snprintf(best_check, sizeof best_check, "%s", cnote);
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", rvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size, "all base candidates failed verification");
            rvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        // Re-run chosen base once so its output buffer holds the chosen candidate's result
        st = rvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            rvs_release(s);
            return st;
        }
        if (request->corrupt == VS_BASE) rvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] =
            rvs_verify_side(s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO calibration before timed blocks begin
        if (kind == RVS_HETERO_GEOD || kind == RVS_HETERO_MORPH ||
            kind == RVS_HETERO_VIEW || kind == RVS_HETERO_PIP) {
            for (int w = 0; w < 4; w++) (void)rvs_run_ours_once(s);
        }

        pair->state = s;
        pair->sample = rvs_sample;
        pair->release = rvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", rvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
