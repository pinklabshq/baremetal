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

#include <baremetal/battery.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BVS_CPU_THREADS 10u
#define BVS_TRIAL_SAMPLES 3
#define BVS_TRIAL_WARM_NS 15000000ull
#define BVS_SPIN_TIMEOUT_NS 60000000000ull
#define BVS_MAX_CANDS 8
#define BVS_MAX_RAM_BYTES (6ull << 30)
#define BVS_PI 3.14159265358979323846
#define BVS_TWO_PI_F 6.28318530717958647692f
#define BVS_HALF_PI_F 1.57079632679489661923f
#define BVS_F_CONST 96485.33212
#define BVS_R_CONST 8.314462618
#define BVS_F_CONST_F 96485.33212f
#define BVS_R_CONST_F 8.314462618f

typedef enum bvs_kind {
    BVS_SPME = 0,
    BVS_DFN = 1,
    BVS_EIS = 2,
    BVS_AGING = 3,
    BVS_THERMAL3D = 4,
    BVS_BMS_EKF = 5,
} bvs_kind;

typedef enum bvs_cand {
    BC_GCD_10C = 0,
    BC_VFORCE_10C = 1,
    BC_VDSP_10C = 2,
    BC_MPSG_EXL1 = 3,
    BC_MPSG_EXL0 = 4,
    BC_MPSG_L1 = 5,
    BC_MPSG_L0 = 6,
} bvs_cand;

static id<MTLDevice> g_bvs_dev;
static id<MTLCommandQueue> g_bvs_q;
static id<MTLSharedEvent> g_bvs_ev;
static uint64_t g_bvs_sig;

static bm_status bvs_open_metal(char *message, size_t message_size)
{
    if (g_bvs_dev != nil) return BM_OK;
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
    g_bvs_dev = dev;
    g_bvs_q = q;
    g_bvs_ev = ev;
    return BM_OK;
}

static const char *bvs_cand_name(bvs_cand c)
{
    switch (c) {
    case BC_GCD_10C: return "gcd.10c";
    case BC_VFORCE_10C: return "vforce.10c";
    case BC_VDSP_10C: return "vdsp.10c";
    case BC_MPSG_EXL1: return "mpsg.exl1";
    case BC_MPSG_EXL0: return "mpsg.exl0";
    case BC_MPSG_L1: return "mpsg.l1.ev";
    case BC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int bvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double bvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> bvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_bvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_battery_buf bvs_buf(id<MTLBuffer> b)
{
    return (bm_battery_buf){(__bridge void *)b, 0u};
}

static inline bm_battery_buf bvs_null(void) { return (bm_battery_buf){NULL, 0u}; }

static double bvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-12);
}

static bm_status bvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_bvs_sig;
    [mcb encodeSignalEvent:g_bvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_bvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > BVS_SPIN_TIMEOUT_NS) {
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

typedef struct bvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} bvs_mps_bundle;

typedef struct bvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} bvs_mps_args;

static void bvs_mps_bundle_clear(bvs_mps_bundle *b)
{
    b->g = nil; b->feed_order = nil; b->target_order = nil;
    b->ed_l1 = nil; b->ed_l0 = nil; b->ex_l1 = nil; b->ex_l0 = nil;
}

static void bvs_mps_args_clear(bvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
}

static int bvs_bundle_compile(bvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    bvs_mps_bundle_clear(b);
    b->g = g;
    b->feed_order = feeds;
    b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fdict[feeds[i]] = feed_types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_bvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        bvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int bvs_args_build(const bvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          bvs_mps_args *a)
{
    bvs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) fd[b->feed_order[i]] = in_data[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) rd[b->target_order[i]] = out_data[i];
    a->feeds = fd;
    a->results = rd;
    if (b->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l1.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l1.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.targetTensors) [eo addObject:rd[t]];
        a->ex_l1_in = ei; a->ex_l1_out = eo;
    }
    if (b->ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l0.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l0.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.targetTensors) [eo addObject:rd[t]];
        a->ex_l0_in = ei; a->ex_l0_out = eo;
    }
    return 1;
}

static void bvs_encode_mps_step(MPSCommandBuffer *mcb, const bvs_mps_bundle *b,
                                const bvs_mps_args *a, bvs_cand cand)
{
    if (cand == BC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
    } else if (cand == BC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out executionDescriptor:nil];
    } else if (cand == BC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
    }
}

// ---------------------------------------------------------------------------
// Deterministic Input Generators & Standalone OCV Helpers (Zero libbaremetal)
// ---------------------------------------------------------------------------

static inline uint32_t bvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline float bvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(bvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

static inline void bvs_ocv_cat_f(float y, float *u, float *du)
{
    float yc = y < 1.0e-4f ? 1.0e-4f : (y > 0.9999f ? 0.9999f : y);
    float th = tanhf(6.0f * (yc - 0.55f));
    float e1 = expf(-12.0f * yc), e2 = expf(10.0f * (yc - 1.0f));
    if (u) *u = 4.35f - 0.85f * yc - 0.12f * th + 0.06f * e1 - 0.05f * e2;
    if (du) *du = -0.85f - 0.72f * (1.0f - th * th) - 0.72f * e1 - 0.50f * e2;
}

static inline void bvs_ocv_ano_f(float x, float *u, float *du)
{
    float xc = x < 1.0e-4f ? 1.0e-4f : (x > 0.9999f ? 0.9999f : x);
    float th = tanhf(8.0f * (xc - 0.20f));
    float e1 = expf(-18.0f * xc), e2 = expf(12.0f * (xc - 1.0f));
    if (u) *u = 0.16f - 0.08f * th + 0.45f * e1 - 0.02f * e2;
    if (du) *du = -0.64f * (1.0f - th * th) - 8.10f * e1 - 0.24f * e2;
}

static inline void bvs_ocv_ecm_f(float z, float *u, float *du)
{
    float zc = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
    float th = tanhf(5.0f * (zc - 0.15f));
    float e1 = expf(-15.0f * zc), e2 = expf(8.0f * (zc - 1.0f));
    if (u) *u = 3.00f + 1.15f * zc + 0.12f * th - 0.08f * e1 + 0.06f * e2;
    if (du) *du = 1.15f + 0.60f * (1.0f - th * th) + 1.20f * e1 + 0.48f * e2;
}

static inline float bvs_one_minus_exp_neg_f(float u)
{
    if (u <= 0.0f) return 0.0f;
    if (u < 1.0e-3f) return u * (1.0f - 0.5f * u + (1.0f / 6.0f) * u * u);
    if (u > 80.0f) return 1.0f;
    return -expm1f(-u);
}

static void bvs_gen_spme(uint32_t B, uint32_t Nt, float *cfg, float *iapp)
{
    uint32_t rng = 0xB4710001u;
    for (uint32_t b = 0u; b < B; b++) {
        float soc = bvs_randf(&rng, 0.25f, 0.85f);
        float *c = cfg + (size_t)b * 16u;
        c[0] = (0.05f + 0.80f * soc) * 30555.0f;
        c[1] = (0.90f - 0.60f * soc) * 51554.0f;
        c[2] = bvs_randf(&rng, 950.0f, 1050.0f);
        c[3] = bvs_randf(&rng, 288.15f, 318.15f);
        c[4] = bvs_randf(&rng, 4.5e-6f, 5.5e-6f);
        c[5] = bvs_randf(&rng, 4.5e-6f, 5.5e-6f);
        c[6] = bvs_randf(&rng, 3.2e-14f, 4.8e-14f);
        c[7] = bvs_randf(&rng, 8.0e-14f, 1.2e-13f);
        c[8] = bvs_randf(&rng, 1.6e-11f, 2.4e-11f);
        c[9] = bvs_randf(&rng, 1.6e-11f, 2.4e-11f);
        c[10] = 8.0e-5f; c[11] = 2.5e-5f; c[12] = 7.5e-5f;
        c[13] = 0.55f; c[14] = 0.52f;
        c[15] = bvs_randf(&rng, 1.0e-3f, 2.5e-3f);
        float amp = bvs_randf(&rng, 10.0f, 30.0f);
        float ph = bvs_randf(&rng, 0.0f, 6.28f);
        for (uint32_t t = 0u; t < Nt; t++) {
            iapp[(size_t)b * Nt + t] = amp * (0.7f + 0.3f * sinf(0.08f * (float)t + ph));
        }
    }
}

static void bvs_gen_eis(uint32_t B, uint32_t Nf, float *cfg, float *freqs)
{
    uint32_t rng = 0xB4710003u;
    for (uint32_t k = 0u; k < Nf; k++) {
        freqs[k] = (float)pow(10.0, -3.0 + 8.0 * (double)k / (double)(Nf > 1u ? Nf - 1u : 1u));
    }
    for (uint32_t b = 0u; b < B; b++) {
        float *c = cfg + (size_t)b * 8u;
        c[0] = bvs_randf(&rng, 0.015f, 0.040f);
        c[1] = bvs_randf(&rng, 0.025f, 0.080f);
        c[2] = bvs_randf(&rng, 0.030f, 0.120f);
        c[3] = bvs_randf(&rng, 0.80f, 0.98f);
        c[4] = bvs_randf(&rng, 0.015f, 0.050f);
        c[5] = bvs_randf(&rng, 4.0f, 25.0f);
        c[6] = bvs_randf(&rng, 0.008f, 0.030f);
        c[7] = bvs_randf(&rng, 0.0f, 5.0e-7f);
    }
}

static void bvs_gen_aging(uint32_t B, float *cfg)
{
    uint32_t rng = 0xB4710004u;
    for (uint32_t b = 0u; b < B; b++) {
        float *c = cfg + (size_t)b * 12u;
        c[0] = bvs_randf(&rng, 4.0e-9f, 8.0e-9f);
        c[1] = bvs_randf(&rng, 4.5f, 5.5f);
        c[2] = bvs_randf(&rng, 0.018f, 0.028f);
        c[3] = bvs_randf(&rng, 268.15f, 323.15f);
        c[4] = bvs_randf(&rng, 0.5f, 2.5f);
        c[5] = bvs_randf(&rng, 0.5f, 2.0f);
        c[6] = bvs_randf(&rng, 0.5f, 0.95f);
        c[7] = bvs_randf(&rng, 0.35f, 0.75f);
        c[8] = 3600.0f;
        c[9] = bvs_randf(&rng, 0.0f, 3.0e-9f);
        c[10] = bvs_randf(&rng, -0.05f, 0.02f);
        c[11] = bvs_randf(&rng, 0.8f, 1.3f);
    }
}

static void bvs_gen_thermal3d(uint32_t nx, uint32_t ny, uint32_t nz,
                              float *tin, float *cin, float *elec)
{
    const uint32_t cx = nx / 2u, cy = ny / 2u, cz = nz / 2u;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = ((size_t)z * ny + y) * nx + x;
                float dx = (float)((int)x - (int)cx);
                float dy = (float)((int)y - (int)cy);
                float dz = (float)((int)z - (int)cz);
                float r2 = dx * dx + dy * dy + dz * dz;
                tin[idx] = 315.0f + 105.0f * expf(-r2 / 18.0f);
                cin[idx * 4u + 0u] = 0.85f;
                cin[idx * 4u + 1u] = 0.90f;
                cin[idx * 4u + 2u] = 0.80f;
                cin[idx * 4u + 3u] = 0.95f;
                elec[idx * 4u + 0u] = 1.5e4f;
                elec[idx * 4u + 1u] = 0.10f;
                elec[idx * 4u + 2u] = -1.5e-4f;
                elec[idx * 4u + 3u] = 250.0f;
            }
        }
    }
}

static void bvs_gen_ekf(uint32_t B, uint32_t Nt, float *x0, float *p0,
                        float *cfg, float *im, float *vm)
{
    uint32_t rng = 0xB4710006u;
    for (uint32_t b = 0u; b < B; b++) {
        float soc_t = bvs_randf(&rng, 0.30f, 0.85f);
        x0[b * 3u + 0u] = soc_t + bvs_randf(&rng, -0.05f, 0.05f);
        if (x0[b * 3u + 0u] < 0.05f) x0[b * 3u + 0u] = 0.05f;
        if (x0[b * 3u + 0u] > 0.95f) x0[b * 3u + 0u] = 0.95f;
        x0[b * 3u + 1u] = 0.0f; x0[b * 3u + 2u] = 0.0f;
        p0[b * 6u + 0u] = 0.01f; p0[b * 6u + 1u] = 0.0f; p0[b * 6u + 2u] = 0.0f;
        p0[b * 6u + 3u] = 1.0e-4f; p0[b * 6u + 4u] = 0.0f; p0[b * 6u + 5u] = 1.0e-4f;
        float *c = cfg + (size_t)b * 12u;
        c[0] = bvs_randf(&rng, 16000.0f, 20000.0f);
        c[1] = bvs_randf(&rng, 0.018f, 0.032f);
        c[2] = bvs_randf(&rng, 0.010f, 0.020f);
        c[3] = bvs_randf(&rng, 800.0f, 1200.0f);
        c[4] = bvs_randf(&rng, 0.015f, 0.025f);
        c[5] = bvs_randf(&rng, 4000.0f, 6000.0f);
        c[6] = 1.0e-7f; c[7] = 1.0e-7f; c[8] = 1.0e-7f;
        c[9] = 2.0e-4f; c[10] = 0.998f; c[11] = 1.0f;
        float a1 = expf(-1.0f / (c[2] * c[3])), a2 = expf(-1.0f / (c[4] * c[5]));
        float v1 = 0.0f, v2 = 0.0f, z = soc_t;
        float amp = bvs_randf(&rng, 8.0f, 20.0f);
        float ph = bvs_randf(&rng, 0.0f, 6.28f);
        for (uint32_t t = 0u; t < Nt; t++) {
            float ic = amp * (0.6f + 0.4f * sinf(0.06f * (float)t + ph));
            im[(size_t)b * Nt + t] = ic;
            z -= ic / c[0];
            if (z < 0.01f) z = 0.01f;
            if (z > 0.99f) z = 0.99f;
            v1 = a1 * v1 + c[2] * (1.0f - a1) * ic;
            v2 = a2 * v2 + c[4] * (1.0f - a2) * ic;
            float u = 0.0f;
            bvs_ocv_ecm_f(z, &u, NULL);
            vm[(size_t)b * Nt + t] = u - ic * c[1] - v1 - v2;
        }
    }
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct bvs_state {
    bvs_kind kind;
    uint32_t d0, d1, d2, d3;
    bm_gpu_battery *ctx;
    bm_battery_spme_params spme_p;
    bm_battery_dfn_params dfn_p;
    bm_battery_eis_params eis_p;
    bm_battery_aging_params aging_p;
    bm_battery_thermal3d_params th3d_p;
    bm_battery_bms_ekf_params ekf_p;
    id<MTLBuffer> in0, in1, in2, in3, in4;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;
    id<MTLBuffer> mps_tmp0, mps_tmp1, mps_tmp2, mps_tmp3;
    id<MTLBuffer> mps_inv_x, mps_inv_y, mps_inv_z;
    id<MTLBuffer> dfn_mn, dfn_mp, dfn_me, dfn_ls, dfn_le, dfn_j0i, dfn_pvec;
    id<MTLBuffer> dfn_init, dfn_st0, dfn_st1;
    NSArray<id<MTLBuffer>> *dfn_ibufs, *dfn_vbufs;
    NSArray<NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *> *dfn_f0, *dfn_r0, *dfn_f1, *dfn_r1;
    NSArray<NSArray<MPSGraphTensorData *> *> *dfn_el1_i0, *dfn_el1_o0, *dfn_el1_i1, *dfn_el1_o1;
    NSArray<NSArray<MPSGraphTensorData *> *> *dfn_el0_i0, *dfn_el0_o0, *dfn_el0_i1, *dfn_el0_o1;
    float *ref0, *ref1;
    void *ws_base;
    size_t ws_stride;
    int has_mps;
    bvs_mps_bundle mps_b;
    bvs_mps_args mps_a0, mps_a1;
    bvs_cand best_cand;
} bvs_state;

static void bvs_release(void *vp)
{
    bvs_state *s = (bvs_state *)vp;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_battery_free(s->ctx);
    bvs_mps_args_clear(&s->mps_a0);
    bvs_mps_args_clear(&s->mps_a1);
    bvs_mps_bundle_clear(&s->mps_b);
    free(s->ref0);
    free(s->ref1);
    free(s->ws_base);
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil; s->in4 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil;
    s->mps_tmp0 = nil; s->mps_tmp1 = nil; s->mps_tmp2 = nil; s->mps_tmp3 = nil;
    s->mps_inv_x = nil; s->mps_inv_y = nil; s->mps_inv_z = nil;
    s->dfn_mn = nil; s->dfn_mp = nil; s->dfn_me = nil; s->dfn_ls = nil; s->dfn_le = nil;
    s->dfn_j0i = nil; s->dfn_pvec = nil; s->dfn_init = nil; s->dfn_st0 = nil; s->dfn_st1 = nil;
    s->dfn_ibufs = nil; s->dfn_vbufs = nil;
    s->dfn_f0 = nil; s->dfn_r0 = nil; s->dfn_f1 = nil; s->dfn_r1 = nil;
    s->dfn_el1_i0 = nil; s->dfn_el1_o0 = nil; s->dfn_el1_i1 = nil; s->dfn_el1_o1 = nil;
    s->dfn_el0_i0 = nil; s->dfn_el0_o0 = nil; s->dfn_el0_i1 = nil; s->dfn_el0_o1 = nil;
    free(s);
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD & Accelerate vForce / vDSP Baselines
// (ZERO libbaremetal bm_* calls anywhere in baselines)
// ---------------------------------------------------------------------------

// --- Pillar 1: SPMe (gcd.10c & vforce.10c) ---
static void bvs_spme_base_gcd(const bvs_state *s)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const uint32_t nr = 16u, ne = 12u, nen = 4u, nep = 4u;
    const float dt = s->spme_p.dt, theta = 0.5f;
    const float cs_nm = 30555.0f, cs_pm = 51554.0f, tp = 0.363f;
    const float een = 0.30f, ees = 0.40f, eep = 0.30f;
    const float ke_n = 1.1f * powf(een, 1.5f), ke_s = 1.1f * powf(ees, 1.5f), ke_p = 1.1f * powf(eep, 1.5f);
    const float de_n = 7.5e-10f * powf(een, 1.5f), de_s = 7.5e-10f * powf(ees, 1.5f), de_p = 7.5e-10f * powf(eep, 1.5f);
    const float src_n = (1.0f - tp) / (BVS_F_CONST_F * (float)nen);
    const float src_p = -(1.0f - tp) / (BVS_F_CONST_F * (float)nep);
    const float *cfg_all = (const float *)s->in0.contents;
    const float *i_all = (const float *)s->in1.contents;
    float *v_all = (float *)s->b0.contents;
    float *sum_all = (float *)s->b1.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        float csn[16], csp[16], rhs[16], tn_cp[16], tn_id[16], tp_cp[16], tp_id[16];
        float ce[12], cer[12], cesub[12], cecp[12], ceid[12], cecap[12], cefl[12];
        for (uint32_t b = b0; b < b1; b++) {
            const float *c = cfg_all + (size_t)b * 16u;
            const float *ip = i_all + (size_t)b * Nt;
            float *vo = v_all + (size_t)b * Nt;
            float drn = c[4] / (float)nr, drp = c[5] / (float)nr;
            float lamn = c[6] * dt / (drn * drn), lamp = c[7] * dt / (drp * drp);
            float jdn = (3.0f * c[13] / c[4]) * BVS_F_CONST_F * c[10];
            float jdp = (3.0f * c[14] / c[5]) * BVS_F_CONST_F * c[12];
            float scn = 3.0f * (float)(nr * nr * nr) * dt / c[4];
            float scp = 3.0f * (float)(nr * nr * nr) * dt / c[5];
            float rt2 = (2.0f * BVS_R_CONST_F * c[3]) / BVS_F_CONST_F;
            float cpref = rt2 * (1.0f - tp);
            float rohm = c[10] / (3.0f * ke_n) + c[11] / ke_s + c[12] / (3.0f * ke_p) + c[15];
            float j0np = c[8] * cs_nm, j0pp = c[9] * cs_pm;
            float pn = 0.0f, pp = 0.0f;
            for (uint32_t k = 0u; k < nr; k++) {
                float vk = (float)(3u * k * k + 3u * k + 1u);
                float alo = k > 0u ? (float)(3u * k * k) : 0.0f;
                float ahi = (k + 1u < nr) ? (float)(3u * (k + 1u) * (k + 1u)) : 0.0f;
                tn_id[k] = 1.0f / ((vk + theta * lamn * (alo + ahi)) + theta * lamn * alo * pn);
                pn = (-theta * lamn * ahi) * tn_id[k]; tn_cp[k] = pn;
                tp_id[k] = 1.0f / ((vk + theta * lamp * (alo + ahi)) + theta * lamp * alo * pp);
                pp = (-theta * lamp * ahi) * tp_id[k]; tp_cp[k] = pp;
                csn[k] = c[0]; csp[k] = c[1];
            }
            float dxn = c[10] / 4.0f, dxs = c[11] / 4.0f, dxp = c[12] / 4.0f;
            for (uint32_t i = 0u; i < ne; i++) {
                cecap[i] = ((i < 4u) ? een * dxn : (i < 8u ? ees * dxs : eep * dxp)) / dt;
                ce[i] = c[2];
            }
            for (uint32_t i = 0u; i + 1u < ne; i++) {
                float d0 = (i < 4u) ? de_n : (i < 8u ? de_s : de_p);
                float d1 = (i + 1u < 4u) ? de_n : (i + 1u < 8u ? de_s : de_p);
                float x0 = (i < 4u) ? dxn : (i < 8u ? dxs : dxp);
                float x1 = (i + 1u < 4u) ? dxn : (i + 1u < 8u ? dxs : dxp);
                cefl[i] = 1.0f / (0.5f * (x0 / d0 + x1 / d1));
            }
            cefl[ne - 1u] = 0.0f;
            float pe = 0.0f;
            for (uint32_t i = 0u; i < ne; i++) {
                float flo = i > 0u ? cefl[i - 1u] : 0.0f, fhi = cefl[i];
                cesub[i] = -theta * flo;
                ceid[i] = 1.0f / ((cecap[i] + theta * (flo + fhi)) - cesub[i] * pe);
                pe = (-theta * fhi) * ceid[i]; cecp[i] = pe;
            }
            float vl = 0.0f, en = 0.0f, ep = 0.0f;
            for (uint32_t t = 0u; t < Nt; t++) {
                float ia = ip[t], jn = ia / jdn, jp = -ia / jdp;
                for (uint32_t k = 0u; k < nr; k++) {
                    float r = 0.0f;
                    if (k + 1u < nr) r += lamn * (float)(3u * (k + 1u) * (k + 1u)) * (csn[k + 1u] - csn[k]);
                    if (k > 0u) r -= lamn * (float)(3u * k * k) * (csn[k] - csn[k - 1u]);
                    if (k + 1u == nr) r -= scn * jn;
                    rhs[k] = r;
                }
                rhs[0] *= tn_id[0];
                for (uint32_t k = 1u; k < nr; k++) rhs[k] = (rhs[k] + theta * lamn * (float)(3u * k * k) * rhs[k - 1u]) * tn_id[k];
                csn[nr - 1u] += rhs[nr - 1u];
                for (uint32_t k = nr - 1u; k > 0u; k--) { rhs[k - 1u] -= tn_cp[k - 1u] * rhs[k]; csn[k - 1u] += rhs[k - 1u]; }
                for (uint32_t k = 0u; k < nr; k++) {
                    float r = 0.0f;
                    if (k + 1u < nr) r += lamp * (float)(3u * (k + 1u) * (k + 1u)) * (csp[k + 1u] - csp[k]);
                    if (k > 0u) r -= lamp * (float)(3u * k * k) * (csp[k] - csp[k - 1u]);
                    if (k + 1u == nr) r -= scp * jp;
                    rhs[k] = r;
                }
                rhs[0] *= tp_id[0];
                for (uint32_t k = 1u; k < nr; k++) rhs[k] = (rhs[k] + theta * lamp * (float)(3u * k * k) * rhs[k - 1u]) * tp_id[k];
                csp[nr - 1u] += rhs[nr - 1u];
                for (uint32_t k = nr - 1u; k > 0u; k--) { rhs[k - 1u] -= tp_cp[k - 1u] * rhs[k]; csp[k - 1u] += rhs[k - 1u]; }
                for (uint32_t i = 0u; i < ne; i++) {
                    float r = 0.0f;
                    if (i + 1u < ne) r += cefl[i] * (ce[i + 1u] - ce[i]);
                    if (i > 0u) r -= cefl[i - 1u] * (ce[i] - ce[i - 1u]);
                    if (i < 4u) r += ia * src_n;
                    else if (i >= 8u) r += ia * src_p;
                    cer[i] = r;
                }
                cer[0] *= ceid[0];
                for (uint32_t i = 1u; i < ne; i++) cer[i] = (cer[i] - cesub[i] * cer[i - 1u]) * ceid[i];
                ce[ne - 1u] += cer[ne - 1u];
                for (uint32_t i = ne - 1u; i > 0u; i--) { cer[i - 1u] -= cecp[i - 1u] * cer[i]; ce[i - 1u] += cer[i - 1u]; }
                float cen = 0.25f * (ce[0] + ce[1] + ce[2] + ce[3]);
                float cep = 0.25f * (ce[8] + ce[9] + ce[10] + ce[11]);
                if (cen < 1.0f) cen = 1.0f;
                if (cep < 1.0f) cep = 1.0f;
                float xs = csn[nr - 1u] / cs_nm, ys = csp[nr - 1u] / cs_pm;
                float xsc = xs < 1e-4f ? 1e-4f : (xs > 0.9999f ? 0.9999f : xs);
                float ysc = ys < 1e-4f ? 1e-4f : (ys > 0.9999f ? 0.9999f : ys);
                float un = 0.0f, up = 0.0f;
                bvs_ocv_ano_f(xsc, &un, NULL); bvs_ocv_cat_f(ysc, &up, NULL);
                float j0n = j0np * sqrtf(cen * xsc * (1.0f - xsc));
                float j0p = j0pp * sqrtf(cep * ysc * (1.0f - ysc));
                en = rt2 * asinhf(jn / (2.0f * j0n));
                ep = rt2 * asinhf(jp / (2.0f * j0p));
                vl = (up - un) + (ep - en) + cpref * logf(cep / cen) - ia * rohm;
                vo[t] = vl;
            }
            float wn = 0.0f, wp = 0.0f, cet = 0.0f;
            for (uint32_t k = 0u; k < nr; k++) { float vk = (float)(3u * k * k + 3u * k + 1u); wn += vk * csn[k]; wp += vk * csp[k]; }
            for (uint32_t i = 0u; i < ne; i++) cet += ce[i];
            float *sr = sum_all + (size_t)b * 8u;
            sr[0] = vl; sr[1] = csn[nr - 1u] / cs_nm; sr[2] = csp[nr - 1u] / cs_pm;
            sr[3] = wn / ((float)(nr * nr * nr) * cs_nm);
            sr[4] = wp / ((float)(nr * nr * nr) * cs_pm);
            sr[5] = en; sr[6] = ep; sr[7] = cet / (float)ne;
        }
    });
}

static void bvs_spme_base_vforce(const bvs_state *s)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const uint32_t nr = 16u, ne = 12u;
    const float dt = s->spme_p.dt, theta = 0.5f;
    const float cs_nm = 30555.0f, cs_pm = 51554.0f, tp = 0.363f;
    const float een = 0.30f, ees = 0.40f, eep = 0.30f;
    const float ke_n = 1.1f * powf(een, 1.5f), ke_s = 1.1f * powf(ees, 1.5f), ke_p = 1.1f * powf(eep, 1.5f);
    const float de_n = 7.5e-10f * powf(een, 1.5f), de_s = 7.5e-10f * powf(ees, 1.5f), de_p = 7.5e-10f * powf(eep, 1.5f);
    const float src_n = (1.0f - tp) / (BVS_F_CONST_F * 4.0f);
    const float src_p = -(1.0f - tp) / (BVS_F_CONST_F * 4.0f);
    const float *cfg_all = (const float *)s->in0.contents;
    const float *i_all = (const float *)s->in1.contents;
    float *v_all = (float *)s->b0.contents;
    float *sum_all = (float *)s->b1.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        // Process 32-cell tiles so Accelerate vForce (vvtanhf, vvexpf, vvasinhf, vvlogf, vvsqrtf)
        // operates on dense SIMD vectors across cells at each time step.
        float csn[16][32], csp[16][32], ce[12][32], rhs[16][32], cer[12][32];
        float tn_cp[16][32], tn_id[16][32], tp_cp[16][32], tp_id[16][32];
        float cesub[12][32], cecp[12][32], ceid[12][32], cefl[12][32];
        float lamn[32], lamp[32], jdn[32], jdp[32], scn[32], scp[32];
        float rt2[32], cpref[32], rohm[32], j0np[32], j0pp[32];
        float a1[32], a2[32], a3[32], o1[32], o2[32], o3[32], o4[32], o5[32], o6[32], o7[32];
        float o8[32], o9[32], en_a[32], ep_a[32], vl_a[32];

        for (uint32_t bb = b0; bb < b1; bb += 32u) {
            uint32_t nb = (bb + 32u <= b1) ? 32u : (b1 - bb);
            int nbi = (int)nb;
            for (uint32_t j = 0u; j < nb; j++) {
                const float *c = cfg_all + (size_t)(bb + j) * 16u;
                float drn = c[4] / 16.0f, drp = c[5] / 16.0f;
                lamn[j] = c[6] * dt / (drn * drn); lamp[j] = c[7] * dt / (drp * drp);
                jdn[j] = (3.0f * c[13] / c[4]) * BVS_F_CONST_F * c[10];
                jdp[j] = (3.0f * c[14] / c[5]) * BVS_F_CONST_F * c[12];
                scn[j] = 3.0f * 4096.0f * dt / c[4]; scp[j] = 3.0f * 4096.0f * dt / c[5];
                rt2[j] = (2.0f * BVS_R_CONST_F * c[3]) / BVS_F_CONST_F;
                cpref[j] = rt2[j] * (1.0f - tp);
                rohm[j] = c[10] / (3.0f * ke_n) + c[11] / ke_s + c[12] / (3.0f * ke_p) + c[15];
                j0np[j] = c[8] * cs_nm; j0pp[j] = c[9] * cs_pm;
                float pn = 0.0f, pp = 0.0f;
                for (uint32_t k = 0u; k < nr; k++) {
                    float vk = (float)(3u * k * k + 3u * k + 1u);
                    float alo = k > 0u ? (float)(3u * k * k) : 0.0f;
                    float ahi = (k + 1u < nr) ? (float)(3u * (k + 1u) * (k + 1u)) : 0.0f;
                    tn_id[k][j] = 1.0f / ((vk + theta * lamn[j] * (alo + ahi)) + theta * lamn[j] * alo * pn);
                    pn = (-theta * lamn[j] * ahi) * tn_id[k][j]; tn_cp[k][j] = pn;
                    tp_id[k][j] = 1.0f / ((vk + theta * lamp[j] * (alo + ahi)) + theta * lamp[j] * alo * pp);
                    pp = (-theta * lamp[j] * ahi) * tp_id[k][j]; tp_cp[k][j] = pp;
                    csn[k][j] = c[0]; csp[k][j] = c[1];
                }
                float dxn = c[10] / 4.0f, dxs = c[11] / 4.0f, dxp = c[12] / 4.0f;
                float cecap[12];
                for (uint32_t i = 0u; i < ne; i++) {
                    cecap[i] = ((i < 4u) ? een * dxn : (i < 8u ? ees * dxs : eep * dxp)) / dt;
                    ce[i][j] = c[2];
                }
                for (uint32_t i = 0u; i + 1u < ne; i++) {
                    float d0 = (i < 4u) ? de_n : (i < 8u ? de_s : de_p);
                    float d1 = (i + 1u < 4u) ? de_n : (i + 1u < 8u ? de_s : de_p);
                    float x0 = (i < 4u) ? dxn : (i < 8u ? dxs : dxp);
                    float x1 = (i + 1u < 4u) ? dxn : (i + 1u < 8u ? dxs : dxp);
                    cefl[i][j] = 1.0f / (0.5f * (x0 / d0 + x1 / d1));
                }
                cefl[ne - 1u][j] = 0.0f;
                float pe = 0.0f;
                for (uint32_t i = 0u; i < ne; i++) {
                    float flo = i > 0u ? cefl[i - 1u][j] : 0.0f, fhi = cefl[i][j];
                    cesub[i][j] = -theta * flo;
                    ceid[i][j] = 1.0f / ((cecap[i] + theta * (flo + fhi)) - cesub[i][j] * pe);
                    pe = (-theta * fhi) * ceid[i][j]; cecp[i][j] = pe;
                }
            }
            for (uint32_t t = 0u; t < Nt; t++) {
                float ia[32], jn[32], jp[32], cen[32], cep[32], xsc[32], ysc[32];
                for (uint32_t j = 0u; j < nb; j++) {
                    ia[j] = i_all[(size_t)(bb + j) * Nt + t];
                    jn[j] = ia[j] / jdn[j]; jp[j] = -ia[j] / jdp[j];
                }
                for (uint32_t k = 0u; k < nr; k++) {
                    float ahi = (float)(3u * (k + 1u) * (k + 1u)), alo = (float)(3u * k * k);
                    for (uint32_t j = 0u; j < nb; j++) {
                        float r = 0.0f;
                        if (k + 1u < nr) r += lamn[j] * ahi * (csn[k + 1u][j] - csn[k][j]);
                        if (k > 0u) r -= lamn[j] * alo * (csn[k][j] - csn[k - 1u][j]);
                        if (k + 1u == nr) r -= scn[j] * jn[j];
                        rhs[k][j] = r;
                    }
                }
                for (uint32_t j = 0u; j < nb; j++) rhs[0][j] *= tn_id[0][j];
                for (uint32_t k = 1u; k < nr; k++) {
                    float ak = theta * (float)(3u * k * k);
                    for (uint32_t j = 0u; j < nb; j++) rhs[k][j] = (rhs[k][j] + ak * lamn[j] * rhs[k - 1u][j]) * tn_id[k][j];
                }
                for (uint32_t j = 0u; j < nb; j++) csn[nr - 1u][j] += rhs[nr - 1u][j];
                for (uint32_t k = nr - 1u; k > 0u; k--) {
                    for (uint32_t j = 0u; j < nb; j++) { rhs[k - 1u][j] -= tn_cp[k - 1u][j] * rhs[k][j]; csn[k - 1u][j] += rhs[k - 1u][j]; }
                }
                for (uint32_t k = 0u; k < nr; k++) {
                    float ahi = (float)(3u * (k + 1u) * (k + 1u)), alo = (float)(3u * k * k);
                    for (uint32_t j = 0u; j < nb; j++) {
                        float r = 0.0f;
                        if (k + 1u < nr) r += lamp[j] * ahi * (csp[k + 1u][j] - csp[k][j]);
                        if (k > 0u) r -= lamp[j] * alo * (csp[k][j] - csp[k - 1u][j]);
                        if (k + 1u == nr) r -= scp[j] * jp[j];
                        rhs[k][j] = r;
                    }
                }
                for (uint32_t j = 0u; j < nb; j++) rhs[0][j] *= tp_id[0][j];
                for (uint32_t k = 1u; k < nr; k++) {
                    float ak = theta * (float)(3u * k * k);
                    for (uint32_t j = 0u; j < nb; j++) rhs[k][j] = (rhs[k][j] + ak * lamp[j] * rhs[k - 1u][j]) * tp_id[k][j];
                }
                for (uint32_t j = 0u; j < nb; j++) csp[nr - 1u][j] += rhs[nr - 1u][j];
                for (uint32_t k = nr - 1u; k > 0u; k--) {
                    for (uint32_t j = 0u; j < nb; j++) { rhs[k - 1u][j] -= tp_cp[k - 1u][j] * rhs[k][j]; csp[k - 1u][j] += rhs[k - 1u][j]; }
                }
                for (uint32_t i = 0u; i < ne; i++) {
                    for (uint32_t j = 0u; j < nb; j++) {
                        float r = 0.0f;
                        if (i + 1u < ne) r += cefl[i][j] * (ce[i + 1u][j] - ce[i][j]);
                        if (i > 0u) r -= cefl[i - 1u][j] * (ce[i][j] - ce[i - 1u][j]);
                        if (i < 4u) r += ia[j] * src_n;
                        else if (i >= 8u) r += ia[j] * src_p;
                        cer[i][j] = r;
                    }
                }
                for (uint32_t j = 0u; j < nb; j++) cer[0][j] *= ceid[0][j];
                for (uint32_t i = 1u; i < ne; i++) {
                    for (uint32_t j = 0u; j < nb; j++) cer[i][j] = (cer[i][j] - cesub[i][j] * cer[i - 1u][j]) * ceid[i][j];
                }
                for (uint32_t j = 0u; j < nb; j++) ce[ne - 1u][j] += cer[ne - 1u][j];
                for (uint32_t i = ne - 1u; i > 0u; i--) {
                    for (uint32_t j = 0u; j < nb; j++) { cer[i - 1u][j] -= cecp[i - 1u][j] * cer[i][j]; ce[i - 1u][j] += cer[i - 1u][j]; }
                }
                for (uint32_t j = 0u; j < nb; j++) {
                    cen[j] = fmaxf(0.25f * (ce[0][j] + ce[1][j] + ce[2][j] + ce[3][j]), 1.0f);
                    cep[j] = fmaxf(0.25f * (ce[8][j] + ce[9][j] + ce[10][j] + ce[11][j]), 1.0f);
                    xsc[j] = fminf(fmaxf(csn[nr - 1u][j] / cs_nm, 1e-4f), 0.9999f);
                    ysc[j] = fminf(fmaxf(csp[nr - 1u][j] / cs_pm, 1e-4f), 0.9999f);
                    a1[j] = 8.0f * (xsc[j] - 0.20f); a2[j] = -18.0f * xsc[j]; a3[j] = 12.0f * (xsc[j] - 1.0f);
                }
                vvtanhf(o1, a1, &nbi); vvexpf(o2, a2, &nbi); vvexpf(o3, a3, &nbi);
                for (uint32_t j = 0u; j < nb; j++) {
                    a1[j] = 6.0f * (ysc[j] - 0.55f); a2[j] = -12.0f * ysc[j]; a3[j] = 10.0f * (ysc[j] - 1.0f);
                }
                vvtanhf(o4, a1, &nbi); vvexpf(o5, a2, &nbi); vvexpf(o6, a3, &nbi);
                for (uint32_t j = 0u; j < nb; j++) {
                    a1[j] = cen[j] * xsc[j] * (1.0f - xsc[j]);
                    a2[j] = cep[j] * ysc[j] * (1.0f - ysc[j]);
                    a3[j] = cep[j] / cen[j];
                }
                vvsqrtf(o7, a1, &nbi); vvsqrtf(o8, a2, &nbi); vvlogf(o9, a3, &nbi);
                for (uint32_t j = 0u; j < nb; j++) {
                    a1[j] = jn[j] / (2.0f * j0np[j] * o7[j]);
                    a2[j] = jp[j] / (2.0f * j0pp[j] * o8[j]);
                }
                vvasinhf(o7, a1, &nbi); vvasinhf(o8, a2, &nbi);
                for (uint32_t j = 0u; j < nb; j++) {
                    float un = 0.16f - 0.08f * o1[j] + 0.45f * o2[j] - 0.02f * o3[j];
                    float up = 4.35f - 0.85f * ysc[j] - 0.12f * o4[j] + 0.06f * o5[j] - 0.05f * o6[j];
                    en_a[j] = rt2[j] * o7[j]; ep_a[j] = rt2[j] * o8[j];
                    vl_a[j] = (up - un) + (ep_a[j] - en_a[j]) + cpref[j] * o9[j] - ia[j] * rohm[j];
                    v_all[(size_t)(bb + j) * Nt + t] = vl_a[j];
                }
            }
            for (uint32_t j = 0u; j < nb; j++) {
                float wn = 0.0f, wp = 0.0f, cet = 0.0f;
                for (uint32_t k = 0u; k < nr; k++) { float vk = (float)(3u * k * k + 3u * k + 1u); wn += vk * csn[k][j]; wp += vk * csp[k][j]; }
                for (uint32_t i = 0u; i < ne; i++) cet += ce[i][j];
                float *sr = sum_all + (size_t)(bb + j) * 8u;
                sr[0] = vl_a[j]; sr[1] = csn[nr - 1u][j] / cs_nm; sr[2] = csp[nr - 1u][j] / cs_pm;
                sr[3] = wn / (4096.0f * cs_nm); sr[4] = wp / (4096.0f * cs_pm);
                sr[5] = en_a[j]; sr[6] = ep_a[j]; sr[7] = cet / 12.0f;
            }
        }
    });
}

// --- Pillar 2: DFN P2D (gcd.10c & vforce.10c) ---
static inline void bvs_dfn_bv_scalar(float dphi, float c_free, float alpha_s,
                                     float cs_max, float j0, float rt2,
                                     int is_cat, float *j_io, float *dj_out,
                                     float *cs_out)
{
    float j0_2 = 2.0f * j0, j = *j_io;
    float j_max = (c_free - 1.0e-4f * cs_max) / alpha_s;
    float j_min = (c_free - 0.9999f * cs_max) / alpha_s;
    if (j > j_max) j = j_max;
    if (j < j_min) j = j_min;
    float dphi_dj = 1.0f;
    for (int it = 0; it < 6; it++) {
        float cs = c_free - alpha_s * j;
        float s = cs / cs_max;
        if (s < 1.0e-4f) s = 1.0e-4f;
        if (s > 0.9999f) s = 0.9999f;
        float u = 0.0f, du = 0.0f;
        if (is_cat) bvs_ocv_cat_f(s, &u, &du);
        else bvs_ocv_ano_f(s, &u, &du);
        float f = (u + rt2 * asinhf(j / j0_2)) - dphi;
        dphi_dj = (rt2 / hypotf(j0_2, j)) - du * (alpha_s / cs_max);
        float jn = j - f / dphi_dj;
        if (jn > j_max) jn = 0.5f * (j + j_max);
        if (jn < j_min) jn = 0.5f * (j + j_min);
        j = jn;
        if (fabsf(f) <= 1.0e-7f) break;
    }
    *j_io = j;
    *dj_out = 1.0f / dphi_dj;
    *cs_out = c_free - alpha_s * j;
}

static void bvs_dfn_base_cpu(const bvs_state *s, int use_vforce)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const uint32_t nn = 10u, ns = 6u, np = 10u, nx = 26u, nr = 8u, max_nwt = 12u;
    const float dt = s->dfn_p.dt, tol = 1.0e-5f;
    const float cs_nm = 30555.0f, cs_pm = 51554.0f, tp = 0.363f;
    const float een = 0.30f, ees = 0.40f, eep = 0.30f;
    const float ke_n = 1.1f * powf(een, 1.5f), ke_s = 1.1f * powf(ees, 1.5f), ke_p = 1.1f * powf(eep, 1.5f);
    const float de_n = 7.5e-10f * powf(een, 1.5f), de_s = 7.5e-10f * powf(ees, 1.5f), de_p = 7.5e-10f * powf(eep, 1.5f);
    const float *cfg_all = (const float *)s->in0.contents;
    const float *i_all = (const float *)s->in1.contents;
    float *v_all = (float *)s->b0.contents;
    float *sum_all = (float *)s->b1.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        float cs_mat[26 * 8], csf_mat[26 * 8], gin[8], gip[8], rhs[8];
        float tn_cp[8], tn_id[8], tp_cp[8], tp_id[8];
        float ce[26], cep[26], cer[26], cesub[26], cecp[26], ceid[26], cecap[26], cefl[26], kefl[26], gsfl[26];
        float phis[26], phie[26], ja[26], dja[26], css[26];
        float ls[26], le[26], us[26], ue[26], d00[26], d01[26], d10[26], d11[26], r0[26], r1[26], dx0[26], dx1[26];
        float c00[26], c01[26], c10[26], c11[26], y0[26], y1[26];
        float ce_rat[26], log_rat[26];
        int nxi = (int)(nx - 1u);

        for (uint32_t b = b0; b < b1; b++) {
            const float *c = cfg_all + (size_t)b * 16u;
            const float *ip = i_all + (size_t)b * Nt;
            float *vo = v_all + (size_t)b * Nt;
            float sig_n = 100.0f * powf(c[13], 1.5f), sig_p = 10.0f * powf(c[14], 1.5f);
            float drn = c[4] / (float)nr, drp = c[5] / (float)nr;
            float lamn = c[6] * dt / (drn * drn), lamp = c[7] * dt / (drp * drp);
            float an = 3.0f * c[13] / c[4], ap = 3.0f * c[14] / c[5];
            float scn = 3.0f * (float)(nr * nr * nr) * dt / c[4];
            float scp = 3.0f * (float)(nr * nr * nr) * dt / c[5];
            float rt2 = (2.0f * BVS_R_CONST_F * c[3]) / BVS_F_CONST_F;
            float kd = rt2 * (1.0f - tp);
            float dxn = c[10] / (float)nn, dxs = c[11] / (float)ns, dxp = c[12] / (float)np;
            float gtab = 2.0f * sig_n / dxn, gsn = sig_n / dxn, gsp = sig_p / dxp;
            float pn = 0.0f, pp = 0.0f;
            for (uint32_t k = 0u; k < nr; k++) {
                float vk = (float)(3u * k * k + 3u * k + 1u);
                float alo = k > 0u ? (float)(3u * k * k) : 0.0f;
                float ahi = (k + 1u < nr) ? (float)(3u * (k + 1u) * (k + 1u)) : 0.0f;
                tn_id[k] = 1.0f / ((vk + lamn * (alo + ahi)) + lamn * alo * pn);
                pn = (-lamn * ahi) * tn_id[k]; tn_cp[k] = pn;
                tp_id[k] = 1.0f / ((vk + lamp * (alo + ahi)) + lamp * alo * pp);
                pp = (-lamp * ahi) * tp_id[k]; tp_cp[k] = pp;
            }
            for (uint32_t k = 0u; k < nr; k++) { gin[k] = 0.0f; gip[k] = 0.0f; }
            gin[nr - 1u] = scn * tn_id[nr - 1u]; gip[nr - 1u] = scp * tp_id[nr - 1u];
            for (uint32_t k = nr - 1u; k > 0u; k--) {
                gin[k - 1u] = -tn_cp[k - 1u] * gin[k];
                gip[k - 1u] = -tp_cp[k - 1u] * gip[k];
            }
            float aln = gin[nr - 1u], alp = gip[nr - 1u];
            float salt0 = 0.0f;
            for (uint32_t i = 0u; i < nx; i++) {
                float ei = i < nn ? een : (i < nn + ns ? ees : eep);
                float di = i < nn ? dxn : (i < nn + ns ? dxs : dxp);
                cecap[i] = ei * di / dt; ce[i] = c[2]; salt0 += ei * di * c[2];
            }
            for (uint32_t i = 0u; i + 1u < nx; i++) {
                float d0 = i < nn ? de_n : (i < nn + ns ? de_s : de_p);
                float d1 = i + 1u < nn ? de_n : (i + 1u < nn + ns ? de_s : de_p);
                float k0 = i < nn ? ke_n : (i < nn + ns ? ke_s : ke_p);
                float k1 = i + 1u < nn ? ke_n : (i + 1u < nn + ns ? ke_s : ke_p);
                float x0 = i < nn ? dxn : (i < nn + ns ? dxs : dxp);
                float x1 = i + 1u < nn ? dxn : (i + 1u < nn + ns ? dxs : dxp);
                cefl[i] = 1.0f / (0.5f * (x0 / d0 + x1 / d1));
                kefl[i] = 1.0f / (0.5f * (x0 / k0 + x1 / k1));
                gsfl[i] = (i + 1u < nn) ? gsn : (i >= nn + ns ? gsp : 0.0f);
            }
            cefl[nx - 1u] = kefl[nx - 1u] = gsfl[nx - 1u] = 0.0f;
            float pe = 0.0f;
            for (uint32_t i = 0u; i < nx; i++) {
                float flo = i > 0u ? cefl[i - 1u] : 0.0f, fhi = cefl[i];
                cesub[i] = -flo;
                ceid[i] = 1.0f / ((cecap[i] + flo + fhi) - cesub[i] * pe);
                pe = (-fhi) * ceid[i]; cecp[i] = pe;
            }
            float un0 = 0.0f, up0 = 0.0f;
            bvs_ocv_ano_f(c[0] / cs_nm, &un0, NULL); bvs_ocv_cat_f(c[1] / cs_pm, &up0, NULL);
            for (uint32_t i = 0u; i < nx; i++) {
                for (uint32_t k = 0u; k < nr; k++) cs_mat[i * nr + k] = i < nn ? c[0] : (i >= nn + ns ? c[1] : 0.0f);
                phis[i] = i >= nn + ns ? (up0 - un0) : 0.0f;
                phie[i] = -un0;
                css[i] = i < nn ? c[0] : (i >= nn + ns ? c[1] : 0.0f);
                ja[i] = 0.0f;
            }
            float j0np = c[8] * cs_nm, j0pp = c[9] * cs_pm;
            float aFn = an * BVS_F_CONST_F * dxn, aFp = ap * BVS_F_CONST_F * dxp;
            float omn = (1.0f - tp) * an * dxn, omp = (1.0f - tp) * ap * dxp;
            float v_last = up0 - un0, mr = 0.0f;
            uint32_t tit = 0u;

            for (uint32_t t = 0u; t < Nt; t++) {
                float ia = ip[t];
                memcpy(cep, ce, sizeof ce);
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i >= nn && i < nn + ns) continue;
                    int is_n = i < nn;
                    float lam = is_n ? lamn : lamp;
                    const float *id = is_n ? tn_id : tp_id;
                    const float *cp = is_n ? tn_cp : tp_cp;
                    const float *src = cs_mat + i * nr;
                    float *dst = csf_mat + i * nr;
                    for (uint32_t k = 0u; k < nr; k++) {
                        float r = 0.0f;
                        if (k + 1u < nr) r += lam * (float)(3u * (k + 1u) * (k + 1u)) * (src[k + 1u] - src[k]);
                        if (k > 0u) r -= lam * (float)(3u * k * k) * (src[k] - src[k - 1u]);
                        rhs[k] = r;
                    }
                    rhs[0] *= id[0];
                    for (uint32_t k = 1u; k < nr; k++) rhs[k] = (rhs[k] + lam * (float)(3u * k * k) * rhs[k - 1u]) * id[k];
                    dst[nr - 1u] = src[nr - 1u] + rhs[nr - 1u];
                    for (uint32_t k = nr - 1u; k > 0u; k--) {
                        rhs[k - 1u] -= cp[k - 1u] * rhs[k];
                        dst[k - 1u] = src[k - 1u] + rhs[k - 1u];
                    }
                }
                uint32_t iu = 0u;
                for (uint32_t nwt = 0u; nwt < max_nwt; nwt++) {
                    iu = nwt + 1u;
                    for (uint32_t i = 0u; i < nx; i++) {
                        if (i < nn) {
                            float cp = ce[i] > 1.0f ? ce[i] : 1.0f;
                            float se = fminf(fmaxf(css[i] / cs_nm, 1e-4f), 0.9999f);
                            bvs_dfn_bv_scalar(phis[i] - phie[i], csf_mat[i * nr + nr - 1u], aln, cs_nm,
                                              j0np * sqrtf(cp * se * (1.0f - se)), rt2, 0, &ja[i], &dja[i], &css[i]);
                        } else if (i >= nn + ns) {
                            float cp = ce[i] > 1.0f ? ce[i] : 1.0f;
                            float se = fminf(fmaxf(css[i] / cs_pm, 1e-4f), 0.9999f);
                            bvs_dfn_bv_scalar(phis[i] - phie[i], csf_mat[i * nr + nr - 1u], alp, cs_pm,
                                              j0pp * sqrtf(cp * se * (1.0f - se)), rt2, 1, &ja[i], &dja[i], &css[i]);
                        } else { ja[i] = dja[i] = css[i] = 0.0f; }
                    }
                    if (use_vforce) {
                        for (uint32_t i = 0u; i + 1u < nx; i++) {
                            float c0 = ce[i] > 1.0f ? ce[i] : 1.0f;
                            float c1 = ce[i + 1u] > 1.0f ? ce[i + 1u] : 1.0f;
                            ce_rat[i] = c1 / c0;
                        }
                        vvlogf(log_rat, ce_rat, &nxi);
                    }
                    float rn = 0.0f;
                    for (uint32_t i = 0u; i < nx; i++) {
                        float gls = i > 0u ? gsfl[i - 1u] : 0.0f, gus = gsfl[i];
                        float gle = i > 0u ? kefl[i - 1u] : 0.0f, gue = kefl[i];
                        float fs = 0.0f, fe = 0.0f;
                        float ci = ce[i] > 1.0f ? ce[i] : 1.0f;
                        if (i > 0u) {
                            float lr = use_vforce ? log_rat[i - 1u] : logf(ci / fmaxf(ce[i - 1u], 1.0f));
                            fe += gle * ((phie[i] - phie[i - 1u]) - kd * lr);
                        }
                        if (i + 1u < nx) {
                            float lr = use_vforce ? -log_rat[i] : logf(ci / fmaxf(ce[i + 1u], 1.0f));
                            fe += gue * ((phie[i] - phie[i + 1u]) - kd * lr);
                        }
                        if (i < nn) {
                            float tc = i == 0u ? gtab : 0.0f;
                            fs = tc * phis[i];
                            if (i > 0u) fs += gls * (phis[i] - phis[i - 1u]);
                            if (i + 1u < nn) fs += gus * (phis[i] - phis[i + 1u]);
                            float src = aFn * ja[i], ds = aFn * dja[i];
                            fs += src; fe -= src;
                            ls[i] = -gls; us[i] = -gus; le[i] = -gle; ue[i] = -gue;
                            d00[i] = tc + gls + gus + ds; d01[i] = -ds; d10[i] = -ds; d11[i] = gle + gue + ds;
                        } else if (i >= nn + ns) {
                            if (i > nn + ns) fs += gls * (phis[i] - phis[i - 1u]);
                            if (i + 1u < nx) fs += gus * (phis[i] - phis[i + 1u]);
                            if (i + 1u == nx) fs += ia;
                            float src = aFp * ja[i], ds = aFp * dja[i];
                            fs += src; fe -= src;
                            ls[i] = -gls; us[i] = -gus; le[i] = -gle; ue[i] = -gue;
                            d00[i] = gls + gus + ds; d01[i] = -ds; d10[i] = -ds; d11[i] = gle + gue + ds;
                        } else {
                            ls[i] = us[i] = 0.0f; le[i] = -gle; ue[i] = -gue;
                            d00[i] = 1.0f; d01[i] = d10[i] = 0.0f; d11[i] = gle + gue;
                        }
                        r0[i] = -fs; r1[i] = -fe;
                        float m = fabsf(fs) > fabsf(fe) ? fabsf(fs) : fabsf(fe);
                        if (m > rn) rn = m;
                    }
                    for (uint32_t i = 0u; i < nx; i++) {
                        float m00 = d00[i], m01 = d01[i], m10 = d10[i], m11 = d11[i], bv0 = r0[i], bv1 = r1[i];
                        if (i > 0u) {
                            m00 -= ls[i] * c00[i - 1u]; m01 -= ls[i] * c01[i - 1u];
                            m10 -= le[i] * c10[i - 1u]; m11 -= le[i] * c11[i - 1u];
                            bv0 -= ls[i] * y0[i - 1u]; bv1 -= le[i] * y1[i - 1u];
                        }
                        float det = m00 * m11 - m01 * m10;
                        float i00 = m11 / det, i01 = -m01 / det, i10 = -m10 / det, i11 = m00 / det;
                        y0[i] = i00 * bv0 + i01 * bv1; y1[i] = i10 * bv0 + i11 * bv1;
                        c00[i] = i00 * us[i]; c01[i] = i01 * ue[i]; c10[i] = i10 * us[i]; c11[i] = i11 * ue[i];
                    }
                    dx0[nx - 1u] = y0[nx - 1u]; dx1[nx - 1u] = y1[nx - 1u];
                    for (uint32_t i = nx - 1u; i > 0u; i--) {
                        dx0[i - 1u] = y0[i - 1u] - c00[i - 1u] * dx0[i] - c01[i - 1u] * dx1[i];
                        dx1[i - 1u] = y1[i - 1u] - c10[i - 1u] * dx0[i] - c11[i - 1u] * dx1[i];
                    }
                    float mdp = 0.0f;
                    for (uint32_t i = 0u; i < nx; i++) {
                        float a0 = fabsf(dx0[i]), a1 = fabsf(dx1[i]);
                        if (a0 > mdp) mdp = a0;
                        if (a1 > mdp) mdp = a1;
                    }
                    float damp = mdp > 0.25f ? (0.25f / mdp) : 1.0f;
                    for (uint32_t i = 0u; i < nx; i++) {
                        if (i < nn || i >= nn + ns) phis[i] += damp * dx0[i];
                        phie[i] += damp * dx1[i];
                    }
                    for (uint32_t i = 0u; i < nx; i++) {
                        if (i < nn) {
                            float cp = ce[i] > 1.0f ? ce[i] : 1.0f;
                            float se = fminf(fmaxf(css[i] / cs_nm, 1e-4f), 0.9999f);
                            bvs_dfn_bv_scalar(phis[i] - phie[i], csf_mat[i * nr + nr - 1u], aln, cs_nm,
                                              j0np * sqrtf(cp * se * (1.0f - se)), rt2, 0, &ja[i], &dja[i], &css[i]);
                            cer[i] = cecap[i] * cep[i] + omn * ja[i];
                        } else if (i >= nn + ns) {
                            float cp = ce[i] > 1.0f ? ce[i] : 1.0f;
                            float se = fminf(fmaxf(css[i] / cs_pm, 1e-4f), 0.9999f);
                            bvs_dfn_bv_scalar(phis[i] - phie[i], csf_mat[i * nr + nr - 1u], alp, cs_pm,
                                              j0pp * sqrtf(cp * se * (1.0f - se)), rt2, 1, &ja[i], &dja[i], &css[i]);
                            cer[i] = cecap[i] * cep[i] + omp * ja[i];
                        } else { cer[i] = cecap[i] * cep[i]; }
                    }
                    cer[0] *= ceid[0];
                    for (uint32_t i = 1u; i < nx; i++) cer[i] = (cer[i] - cesub[i] * cer[i - 1u]) * ceid[i];
                    for (uint32_t i = nx - 1u; i > 0u; i--) cer[i - 1u] -= cecp[i - 1u] * cer[i];
                    float mdce = 0.0f;
                    for (uint32_t i = 0u; i < nx; i++) {
                        float dc = fabsf(cer[i] - ce[i]) / c[2];
                        if (dc > mdce) mdce = dc;
                        ce[i] = cer[i];
                    }
                    mr = rn;
                    float sc_r = fabsf(ia) > 1.0f ? fabsf(ia) : 1.0f;
                    if (nwt >= 1u && mdp <= tol && mdce <= tol && (rn / sc_r) <= tol) break;
                }
                tit += iu;
                for (uint32_t i = 0u; i < nx; i++) {
                    if (i >= nn && i < nn + ns) continue;
                    const float *gv = (i < nn) ? gin : gip;
                    for (uint32_t k = 0u; k < nr; k++) cs_mat[i * nr + k] = csf_mat[i * nr + k] - ja[i] * gv[k];
                    css[i] = cs_mat[i * nr + nr - 1u];
                }
                v_last = phis[nx - 1u] - (0.5f * dxp / sig_p) * ia - ia * c[15];
                vo[t] = v_last;
            }
            float qn = 0.0f, qp = 0.0f, sf = 0.0f, xns = 0.0f, yps = 0.0f;
            float inv_nr3 = 1.0f / (float)(nr * nr * nr);
            for (uint32_t i = 0u; i < nx; i++) {
                float ei = i < nn ? een : (i < nn + ns ? ees : eep);
                float di = i < nn ? dxn : (i < nn + ns ? dxs : dxp);
                sf += ei * di * ce[i];
                if (i < nn) {
                    qn += aFn * ja[i];
                    float wn = 0.0f;
                    for (uint32_t k = 0u; k < nr; k++) wn += (float)(3u * k * k + 3u * k + 1u) * cs_mat[i * nr + k];
                    xns += (wn * inv_nr3) / cs_nm;
                } else if (i >= nn + ns) {
                    qp += aFp * ja[i];
                    float wp = 0.0f;
                    for (uint32_t k = 0u; k < nr; k++) wp += (float)(3u * k * k + 3u * k + 1u) * cs_mat[i * nr + k];
                    yps += (wp * inv_nr3) / cs_pm;
                }
            }
            float il = ip[Nt - 1u], idn = fabsf(il) > 1.0f ? fabsf(il) : 1.0f;
            float *sr = sum_all + (size_t)b * 8u;
            sr[0] = v_last; sr[1] = (qn - il) / idn; sr[2] = (qp + il) / idn;
            sr[3] = (sf - salt0) / salt0; sr[4] = xns / (float)nn; sr[5] = yps / (float)np;
            sr[6] = mr; sr[7] = (float)tit / (float)Nt;
        }
    });
}

// --- Pillar 3: EIS P2D Spherical (gcd.10c & vforce.10c) ---
static inline void bvs_cdiv(float ar, float ai, float br, float bi, float *or_, float *oi_)
{
    if (fabsf(br) >= fabsf(bi)) {
        float r = bi / br, d = br + bi * r;
        *or_ = (ar + ai * r) / d; *oi_ = (ai - ar * r) / d;
    } else {
        float r = br / bi, d = bi + br * r;
        *or_ = (ar * r + ai) / d; *oi_ = (ai * r - ar) / d;
    }
}

static inline void bvs_csqrt(float xr, float xi, float *or_, float *oi_)
{
    float r = hypotf(xr, xi);
    if (r == 0.0f) { *or_ = *oi_ = 0.0f; return; }
    if (xr >= 0.0f) { float u = sqrtf(0.5f * (r + xr)); *or_ = u; *oi_ = 0.5f * xi / u; }
    else { float v = sqrtf(0.5f * (r - xr)); *or_ = 0.5f * fabsf(xi) / v; *oi_ = xi < 0.0f ? -v : v; }
}

static void bvs_eis_base_cpu(const bvs_state *s, int use_vforce)
{
    const uint32_t B = s->d0, Nf = s->d1;
    const float *cfg_all = (const float *)s->in0.contents;
    const float *fr_all = (const float *)s->in1.contents;
    float *zr_all = (float *)s->b0.contents;
    float *zi_all = (float *)s->b1.contents;
    float *ft_all = (float *)s->b2.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *om = ws, *log_om = ws + Nf, *tmp0 = ws + 2u * Nf, *tmp1 = ws + 3u * Nf;
        float *tmp2 = ws + 4u * Nf, *tmp3 = ws + 5u * Nf, *tmp4 = ws + 6u * Nf;
        int nfi = (int)Nf;
        for (uint32_t k = 0u; k < Nf; k++) om[k] = BVS_TWO_PI_F * fr_all[k];
        if (use_vforce) vvlogf(log_om, om, &nfi);

        for (uint32_t b = b0; b < b1; b++) {
            const float *c = cfg_all + (size_t)b * 8u;
            float r0 = c[0], rct = c[1], qdl = c[2], alpha = c[3];
            float rw = c[4], tau = c[5], rion = c[6], lind = c[7];
            float ang = BVS_HALF_PI_F * alpha;
            float cang = cosf(ang), sang = sinf(ang);
            float *zr = zr_all + (size_t)b * Nf;
            float *zi = zi_all + (size_t)b * Nf;

            if (use_vforce) {
                for (uint32_t k = 0u; k < Nf; k++) tmp0[k] = alpha * log_om[k];
                vvexpf(tmp1, tmp0, &nfi); // om^alpha
                for (uint32_t k = 0u; k < Nf; k++) tmp0[k] = 0.5f * om[k] * tau;
                vvsqrtf(tmp2, tmp0, &nfi); // u = sqrt(0.5*w*tau)
                for (uint32_t k = 0u; k < Nf; k++) {
                    tmp0[k] = -2.0f * fminf(tmp2[k], 15.0f);
                    tmp4[k] = 2.0f * tmp2[k];
                }
                vvexpf(tmp3, tmp0, &nfi); // exp(-2u)
                vvsincosf(tmp0, tmp4, tmp4, &nfi); // sin(2u)->tmp0, cos(2u)->tmp4
            }

            float fmax = -1.0f, zhf = 0.0f, fmin = FLT_MAX, zlf = 0.0f;
            float imin = FLT_MAX, fpk = fr_all[0], mmax = 0.0f, pmin = FLT_MAX;
            for (uint32_t k = 0u; k < Nf; k++) {
                float fk = fr_all[k], w = om[k];
                float wp = use_vforce ? tmp1[k] : powf(w, alpha);
                float yr = qdl * wp * cang, yi = qdl * wp * sang;
                float wt = w * tau;
                float wfr, wfi;
                if (wt < 1.0e-4f) {
                    wfr = 0.2f; wfi = -3.0f / wt - wt / 175.0f;
                } else {
                    float u = use_vforce ? tmp2[k] : sqrtf(0.5f * wt);
                    float thr, thi;
                    if (u > 12.0f) { thr = 1.0f; thi = 0.0f; }
                    else {
                        float e2 = use_vforce ? tmp3[k] : expf(-2.0f * u), e4 = e2 * e2;
                        float s2 = use_vforce ? tmp0[k] : sinf(2.0f * u);
                        float c2 = use_vforce ? tmp4[k] : cosf(2.0f * u);
                        float d = (1.0f + e4) + 2.0f * e2 * c2;
                        thr = (1.0f - e4) / d; thi = (2.0f * e2 * s2) / d;
                    }
                    bvs_cdiv(thr, thi, u - thr, u - thi, &wfr, &wfi);
                }
                float zfr = rct + rw * wfr, zfi = rw * wfi;
                float yfr, yfi, zir, zii;
                bvs_cdiv(1.0f, 0.0f, zfr, zfi, &yfr, &yfi);
                bvs_cdiv(1.0f, 0.0f, yr + yfr, yi + yfi, &zir, &zii);
                float zer = zir, zei = zii;
                if (rion > 0.0f) {
                    float rr, ri, gr, gi;
                    bvs_cdiv(rion, 0.0f, zir, zii, &rr, &ri);
                    bvs_csqrt(rr, ri, &gr, &gi);
                    if (hypotf(gr, gi) < 1.0e-3f) { zer = zir + rion / 3.0f; }
                    else {
                        float thr, thi;
                        if (gr > 12.0f) { thr = 1.0f; thi = 0.0f; }
                        else {
                            float e2 = expf(-2.0f * gr), e4 = e2 * e2;
                            float d = (1.0f + e4) + 2.0f * e2 * cosf(2.0f * gi);
                            thr = (1.0f - e4) / d; thi = (2.0f * e2 * sinf(2.0f * gi)) / d;
                        }
                        float z0r, z0i;
                        bvs_csqrt(rion * zir, rion * zii, &z0r, &z0i);
                        bvs_cdiv(z0r, z0i, thr, thi, &zer, &zei);
                    }
                }
                float zrv = r0 + zer, ziv = w * lind + zei;
                zr[k] = zrv; zi[k] = ziv;
                float mg = hypotf(zrv, ziv), ph = atan2f(ziv, zrv);
                if (fk > fmax) { fmax = fk; zhf = zrv; }
                if (fk < fmin) { fmin = fk; zlf = zrv; }
                if (ziv < imin) { imin = ziv; fpk = fk; }
                if (mg > mmax) mmax = mg;
                if (ph < pmin) pmin = ph;
            }
            float *ft = ft_all + (size_t)b * 8u;
            ft[0] = zhf; ft[1] = zlf; ft[2] = imin; ft[3] = fpk;
            ft[4] = mmax; ft[5] = pmin; ft[6] = zlf - zhf; ft[7] = 0.0f;
        }
    });
}

// --- Pillar 4: Aging (gcd.10c & vforce.10c) ---
static void bvs_aging_base_cpu(const bvs_state *s, int use_vforce)
{
    const uint32_t B = s->d0, Nc = s->d1;
    const bm_battery_aging_params *p = &s->aging_p;
    const float inv_tref = 1.0f / 298.15f;
    const float ea_sr = p->ea_sei / BVS_R_CONST_F, ea_pr = p->ea_pl / BVS_R_CONST_F;
    const float *cfg_all = (const float *)s->in0.contents;
    float *st_all = (float *)s->b0.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        if (!use_vforce) {
            for (uint32_t b = b0; b < b1; b++) {
                const float *c = cfg_all + (size_t)b * 12u;
                float l0 = c[0], q0 = c[1], r0 = c[2], tk = c[3], cc = c[4], cd = c[5];
                float dod = c[6], soc = c[7], dtc = c[8], llim = c[9], es = c[10], km = c[11];
                float dit = 1.0f / tk - inv_tref;
                float keff = p->k_sei_ref * km * expf(-ea_sr * dit - (p->alpha_sei * BVS_F_CONST_F * es) / (BVS_R_CONST_F * tk));
                float twok = 2.0f * keff * dtc;
                float cons = p->c_pl_crit * expf(-ea_pr * dit);
                float plp = p->k_pl_ref * ((cc > 0.0f && dod > 0.0f) ? (dod * 3600.0f / cc) : 0.0f);
                float plfrt = (0.5f * BVS_F_CONST_F) / (BVS_R_CONST_F * tk);
                float dlam = p->k_lam * powf(dod, 1.5f) * (cc + cd) * (1.0f + 0.2f * soc);
                float r0s = r0 > 1e-6f ? r0 : 1e-6f, iq0 = 1.0f / q0;
                float l = l0, qpl = 0.0f, lam = 0.0f, soh = 1.0f, rint = r0, eol = 0.0f;
                for (uint32_t cyc = 0u; cyc < Nc; cyc++) {
                    float u = l + llim;
                    float sq = sqrtf(u * u + twok);
                    l += (sq + u > 0.0f) ? (twok / (sq + u)) : 0.0f;
                    if (plp > 0.0f) {
                        float af = (1.0f - lam) > 0.2f ? (1.0f - lam) : 0.2f;
                        float ep = 0.05f * (cons - (cc / af) * (1.0f + 0.5f * (rint / r0s - 1.0f)));
                        if (ep < 0.0f) {
                            float arg = fminf(-plfrt * ep, 20.0f);
                            qpl += plp * expm1f(arg);
                        }
                    }
                    lam = fminf(lam + dlam, 0.99f);
                    float dlt = l - l0;
                    float lli = fminf((p->sei_cap_factor * dlt + qpl) * iq0, 1.0f);
                    float ps = soh;
                    soh = fmaxf(fminf(1.0f - lli, 1.0f - lam), 0.0f);
                    rint = r0 + p->sei_res_factor * dlt + 0.25f * r0 * lam;
                    if (eol == 0.0f && soh <= 0.80f) eol = (float)cyc + (ps > soh ? (ps - 0.80f) / (ps - soh) : 1.0f);
                }
                float lli = fminf((p->sei_cap_factor * (l - l0) + qpl) * iq0, 1.0f);
                float *sr = st_all + (size_t)b * 8u;
                sr[0] = l; sr[1] = soh; sr[2] = q0 * soh; sr[3] = rint;
                sr[4] = lli; sr[5] = lam; sr[6] = qpl; sr[7] = eol;
            }
        } else {
            // 64-cell tiles with Accelerate vForce (vvsqrtf, vvexpm1f)
            float l0[64], q0[64], r0[64], llim[64], twok[64], cons[64], cc[64], dlam[64], plp[64], plfrt[64], r0s[64], iq0[64];
            float l[64], qpl[64], lam[64], soh[64], rint[64], eol[64];
            float t1[64], t2[64], t3[64], t4[64];
            for (uint32_t bb = b0; bb < b1; bb += 64u) {
                uint32_t nb = (bb + 64u <= b1) ? 64u : (b1 - bb);
                int nbi = (int)nb;
                for (uint32_t j = 0u; j < nb; j++) {
                    const float *c = cfg_all + (size_t)(bb + j) * 12u;
                    l0[j] = c[0]; q0[j] = c[1]; r0[j] = c[2]; cc[j] = c[4]; llim[j] = c[9];
                    float dit = 1.0f / c[3] - inv_tref;
                    t1[j] = -ea_sr * dit - (p->alpha_sei * BVS_F_CONST_F * c[10]) / (BVS_R_CONST_F * c[3]);
                    t2[j] = -ea_pr * dit;
                    dlam[j] = p->k_lam * powf(c[6], 1.5f) * (c[4] + c[5]) * (1.0f + 0.2f * c[7]);
                    plp[j] = p->k_pl_ref * ((c[4] > 0.0f && c[6] > 0.0f) ? (c[6] * 3600.0f / c[4]) : 0.0f);
                    plfrt[j] = (0.5f * BVS_F_CONST_F) / (BVS_R_CONST_F * c[3]);
                    r0s[j] = c[2] > 1e-6f ? c[2] : 1e-6f; iq0[j] = 1.0f / c[1];
                }
                vvexpf(t3, t1, &nbi); vvexpf(t4, t2, &nbi);
                for (uint32_t j = 0u; j < nb; j++) {
                    const float *c = cfg_all + (size_t)(bb + j) * 12u;
                    twok[j] = 2.0f * p->k_sei_ref * c[11] * t3[j] * c[8];
                    cons[j] = p->c_pl_crit * t4[j];
                    l[j] = l0[j]; qpl[j] = 0.0f; lam[j] = 0.0f; soh[j] = 1.0f; rint[j] = r0[j]; eol[j] = 0.0f;
                }
                for (uint32_t cyc = 0u; cyc < Nc; cyc++) {
                    int any_pl = 0;
                    for (uint32_t j = 0u; j < nb; j++) {
                        float u = l[j] + llim[j];
                        t1[j] = u * u + twok[j];
                        float af = (1.0f - lam[j]) > 0.2f ? (1.0f - lam[j]) : 0.2f;
                        float ep = 0.05f * (cons[j] - (cc[j] / af) * (1.0f + 0.5f * (rint[j] / r0s[j] - 1.0f)));
                        if (ep < 0.0f && plp[j] > 0.0f) { t2[j] = fminf(-plfrt[j] * ep, 20.0f); any_pl = 1; }
                        else { t2[j] = 0.0f; }
                    }
                    vvsqrtf(t3, t1, &nbi);
                    if (any_pl) vvexpm1f(t4, t2, &nbi);
                    for (uint32_t j = 0u; j < nb; j++) {
                        float u = l[j] + llim[j];
                        l[j] += (t3[j] + u > 0.0f) ? (twok[j] / (t3[j] + u)) : 0.0f;
                        if (any_pl && t2[j] > 0.0f) qpl[j] += plp[j] * t4[j];
                        lam[j] = fminf(lam[j] + dlam[j], 0.99f);
                        float dlt = l[j] - l0[j];
                        float lli = fminf((p->sei_cap_factor * dlt + qpl[j]) * iq0[j], 1.0f);
                        float ps = soh[j];
                        soh[j] = fmaxf(fminf(1.0f - lli, 1.0f - lam[j]), 0.0f);
                        rint[j] = r0[j] + p->sei_res_factor * dlt + 0.25f * r0[j] * lam[j];
                        if (eol[j] == 0.0f && soh[j] <= 0.80f) {
                            eol[j] = (float)cyc + (ps > soh[j] ? (ps - 0.80f) / (ps - soh[j]) : 1.0f);
                        }
                    }
                }
                for (uint32_t j = 0u; j < nb; j++) {
                    float lli = fminf((p->sei_cap_factor * (l[j] - l0[j]) + qpl[j]) * iq0[j], 1.0f);
                    float *sr = st_all + (size_t)(bb + j) * 8u;
                    sr[0] = l[j]; sr[1] = soh[j]; sr[2] = q0[j] * soh[j]; sr[3] = rint[j];
                    sr[4] = lli; sr[5] = lam[j]; sr[6] = qpl[j]; sr[7] = eol[j];
                }
            }
        }
    });
}

// --- Pillar 5: Thermal3D ADI (gcd.10c & vdsp.10c) ---
static void bvs_adi_prefactor(uint32_t n, float alpha, float *sub, float *cp, float *invd)
{
    float prev = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        float s = i > 0u ? -alpha : 0.0f;
        float d = 1.0f + ((i == 0u || i + 1u == n) ? alpha : 2.0f * alpha);
        float u = i + 1u < n ? -alpha : 0.0f;
        sub[i] = s;
        invd[i] = 1.0f / (d - s * prev);
        prev = u * invd[i];
        cp[i] = prev;
    }
}

static void bvs_thermal3d_base_cpu(const bvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->d0, ny = s->d1, nz = s->d2, nst = s->d3;
    const size_t nxy = (size_t)nx * ny, N = nxy * nz;
    const bm_battery_thermal3d_params *p = &s->th3d_p;
    const float rcp = p->rho * p->cp, inv_rcp = 1.0f / rcp, dt = p->dt;
    float ax = (p->kx * dt) / (rcp * p->dx * p->dx);
    float ay = (p->ky * dt) / (rcp * p->dy * p->dy);
    float az = (p->kz * dt) / (rcp * p->dz * p->dz);
    float subx_a[256], cpx_a[256], idx_a[256], suby_a[256], cpy_a[256], idy_a[256], subz_a[256], cpz_a[256], idz_a[256];
    bvs_adi_prefactor(nx, ax, subx_a, cpx_a, idx_a);
    bvs_adi_prefactor(ny, ay, suby_a, cpy_a, idy_a);
    bvs_adi_prefactor(nz, az, subz_a, cpz_a, idz_a);
    float ea_r_a[4], adt_a[4];
    for (int k = 0; k < 4; k++) { ea_r_a[k] = p->arrh_ea[k] / BVS_R_CONST_F; adt_a[k] = p->arrh_dh[k] / p->cp; }
    const float *subx = subx_a, *cpx = cpx_a, *idx = idx_a;
    const float *suby = suby_a, *cpy = cpy_a, *idy = idy_a;
    const float *subz = subz_a, *cpz = cpz_a, *idz = idz_a;
    const float *ea_r = ea_r_a, *adt = adt_a;

    float *tcur = (float *)s->b0.contents;
    float *ccur = (float *)s->b1.contents;
    float *ttmp = (float *)s->ws_base;
    const float *elec = (const float *)s->in2.contents;
    memcpy(tcur, s->in0.contents, N * 4u);
    memcpy(ccur, s->in1.contents, N * 16u);

    const uint32_t nth = BVS_CPU_THREADS;
    for (uint32_t step = 0u; step < nst; step++) {
        dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / nth);
            uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / nth);
            float zb[256], ex_in[256], ex_out[256];
            int nzi = (int)nz;
            for (uint32_t y = y0; y < y1; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    if (use_vdsp) {
                        for (uint32_t z = 0u; z < nz; z++) {
                            size_t ix = (size_t)z * nxy + (size_t)y * nx + x;
                            float tv = tcur[ix];
                            const float *el = elec + ix * 4u;
                            zb[z] = tv + (el[0] * (el[1] - tv * el[2]) + el[3]) * dt * inv_rcp;
                        }
                        for (int k = 0; k < 4; k++) {
                            for (uint32_t z = 0u; z < nz; z++) {
                                size_t ix = (size_t)z * nxy + (size_t)y * nx + x;
                                float tp = fmaxf(tcur[ix], 1.0f);
                                ex_in[z] = fmaxf(-ea_r[k] / tp, -85.0f);
                            }
                            vvexpf(ex_out, ex_in, &nzi);
                            for (uint32_t z = 0u; z < nz; z++) {
                                size_t ix = (size_t)z * nxy + (size_t)y * nx + x;
                                float cs = ccur[ix * 4u + (uint32_t)k];
                                float rate = p->arrh_a[k] * ex_out[z];
                                if (k == 2) rate *= (1.0f - cs + 0.05f);
                                float dc = cs * bvs_one_minus_exp_neg_f(rate * dt);
                                ccur[ix * 4u + (uint32_t)k] = cs - dc;
                                zb[z] += adt[k] * dc;
                            }
                        }
                    } else {
                        for (uint32_t z = 0u; z < nz; z++) {
                            size_t ix = (size_t)z * nxy + (size_t)y * nx + x;
                            float tv = tcur[ix], tp = tv > 1.0f ? tv : 1.0f, dte = 0.0f;
                            float *cr = ccur + ix * 4u;
                            for (int k = 0; k < 4; k++) {
                                float cs = cr[k];
                                if (cs > 0.0f && p->arrh_a[k] > 0.0f) {
                                    float ex = -ea_r[k] / tp;
                                    float kv = ex < -85.0f ? 0.0f : (p->arrh_a[k] * expf(ex));
                                    float rt = (k == 2) ? (kv * (1.0f - cs + 0.05f)) : kv;
                                    float dc = cs * bvs_one_minus_exp_neg_f(rt * dt);
                                    cr[k] = cs - dc;
                                    dte += adt[k] * dc;
                                }
                            }
                            const float *el = elec + ix * 4u;
                            zb[z] = tv + dte + (el[0] * (el[1] - tv * el[2]) + el[3]) * dt * inv_rcp;
                        }
                    }
                    zb[0] *= idz[0];
                    for (uint32_t z = 1u; z < nz; z++) zb[z] = (zb[z] - subz[z] * zb[z - 1u]) * idz[z];
                    for (uint32_t z = nz - 1u; z > 0u; z--) zb[z - 1u] -= cpz[z - 1u] * zb[z];
                    for (uint32_t z = 0u; z < nz; z++) ttmp[(size_t)z * nxy + (size_t)y * nx + x] = zb[z];
                }
            }
        });
        dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t z0 = (uint32_t)(((uint64_t)nz * tid) / nth);
            uint32_t z1 = (uint32_t)(((uint64_t)nz * (tid + 1u)) / nth);
            float yb[256];
            for (uint32_t z = z0; z < z1; z++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    for (uint32_t y = 0u; y < ny; y++) yb[y] = ttmp[(size_t)z * nxy + (size_t)y * nx + x];
                    yb[0] *= idy[0];
                    for (uint32_t y = 1u; y < ny; y++) yb[y] = (yb[y] - suby[y] * yb[y - 1u]) * idy[y];
                    for (uint32_t y = ny - 1u; y > 0u; y--) yb[y - 1u] -= cpy[y - 1u] * yb[y];
                    for (uint32_t y = 0u; y < ny; y++) tcur[(size_t)z * nxy + (size_t)y * nx + x] = yb[y];
                }
            }
        });
        uint32_t nrows = ny * nz;
        dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            uint32_t r0 = (uint32_t)(((uint64_t)nrows * tid) / nth);
            uint32_t r1 = (uint32_t)(((uint64_t)nrows * (tid + 1u)) / nth);
            for (uint32_t r = r0; r < r1; r++) {
                float *row = tcur + (size_t)r * nx;
                row[0] *= idx[0];
                for (uint32_t x = 1u; x < nx; x++) row[x] = (row[x] - subx[x] * row[x - 1u]) * idx[x];
                for (uint32_t x = nx - 1u; x > 0u; x--) row[x - 1u] -= cpx[x - 1u] * row[x];
            }
        });
    }
}

// --- Pillar 6: BMS EKF (gcd.10c & vforce.10c) ---
static void bvs_ekf_base_cpu(const bvs_state *s, int use_vforce)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const float dt = s->ekf_p.dt, r0g = s->ekf_p.r0_adapt_rate, sohg = s->ekf_p.soh_adapt_rate;
    const float *x0_all = (const float *)s->in0.contents;
    const float *p0_all = (const float *)s->in1.contents;
    const float *cfg_all = (const float *)s->in2.contents;
    const float *im_all = (const float *)s->in3.contents;
    const float *vm_all = (const float *)s->in4.contents;
    float *soc_all = (float *)s->b0.contents;
    float *st_all = (float *)s->b1.contents;
    const uint32_t nth = B < BVS_CPU_THREADS ? B : BVS_CPU_THREADS;

    dispatch_apply(nth, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / nth);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / nth);
        if (!use_vforce) {
            for (uint32_t b = b0; b < b1; b++) {
                const float *x0 = x0_all + (size_t)b * 3u, *p0 = p0_all + (size_t)b * 6u;
                const float *c = cfg_all + (size_t)b * 12u;
                const float *im = im_all + (size_t)b * Nt, *vm = vm_all + (size_t)b * Nt;
                float *so = soc_all + (size_t)b * Nt;
                float om1 = bvs_one_minus_exp_neg_f(dt / (c[2] * c[3]));
                float om2 = bvs_one_minus_exp_neg_f(dt / (c[4] * c[5]));
                float a1 = 1.0f - om1, a2 = 1.0f - om2, b1c = c[2] * om1, b2c = c[4] * om2;
                float soc = x0[0], v1 = x0[1], v2 = x0[2];
                float P00 = p0[0], P01 = p0[1], P02 = p0[2], P11 = p0[3], P12 = p0[4], P22 = p0[5];
                float r0 = c[1], soh = c[11], ip = 0.0f;
                uint32_t flts = 0u;
                for (uint32_t t = 0u; t < Nt; t++) {
                    float ik = im[t], vk = vm[t], eff = ik < 0.0f ? c[10] : 1.0f;
                    float sm = fminf(fmaxf(soc - (eff * dt * ik) / (c[0] * soh), 0.0f), 1.0f);
                    float v1m = a1 * v1 + b1c * ik, v2m = a2 * v2 + b2c * ik;
                    float M00 = P00 + c[6], M01 = a1 * P01, M02 = a2 * P02;
                    float M11 = a1 * a1 * P11 + c[7], M12 = a1 * a2 * P12, M22 = a2 * a2 * P22 + c[8];
                    float ocv = 0.0f, h0 = 0.0f;
                    bvs_ocv_ecm_f(sm, &ocv, &h0);
                    float inn = vk - (ocv - v1m - v2m - r0 * ik);
                    float ph0 = M00 * h0 - M01 - M02, ph1 = M01 * h0 - M11 - M12, ph2 = M02 * h0 - M12 - M22;
                    float S = h0 * ph0 - ph1 - ph2 + c[9];
                    float K0 = ph0 / S, K1 = ph1 / S, K2 = ph2 / S;
                    if ((inn * inn) / S > 9.0f) flts++;
                    soc = fminf(fmaxf(sm + K0 * inn, 0.0f), 1.0f);
                    v1 = v1m + K1 * inn; v2 = v2m + K2 * inn;
                    float A00 = 1.0f - K0 * h0, A01 = K0, A02 = K0;
                    float A10 = -K1 * h0, A11 = 1.0f + K1, A12 = K1;
                    float A20 = -K2 * h0, A21 = K2, A22 = 1.0f + K2;
                    float T00 = A00 * M00 + A01 * M01 + A02 * M02, T01 = A00 * M01 + A01 * M11 + A02 * M12, T02 = A00 * M02 + A01 * M12 + A02 * M22;
                    float T10 = A10 * M00 + A11 * M01 + A12 * M02, T11 = A10 * M01 + A11 * M11 + A12 * M12, T12 = A10 * M02 + A11 * M12 + A12 * M22;
                    float T20 = A20 * M00 + A21 * M01 + A22 * M02, T21 = A20 * M01 + A21 * M11 + A22 * M12, T22 = A20 * M02 + A21 * M12 + A22 * M22;
                    P00 = T00 * A00 + T01 * A01 + T02 * A02 + c[9] * K0 * K0;
                    P01 = 0.5f * ((T00 * A10 + T01 * A11 + T02 * A12) + (T10 * A00 + T11 * A01 + T12 * A02)) + c[9] * K0 * K1;
                    P02 = 0.5f * ((T00 * A20 + T01 * A21 + T02 * A22) + (T20 * A00 + T21 * A01 + T22 * A02)) + c[9] * K0 * K2;
                    P11 = T10 * A10 + T11 * A11 + T12 * A12 + c[9] * K1 * K1;
                    P12 = 0.5f * ((T10 * A20 + T11 * A21 + T12 * A22) + (T20 * A10 + T21 * A11 + T22 * A12)) + c[9] * K1 * K2;
                    P22 = T20 * A20 + T21 * A21 + T22 * A22 + c[9] * K2 * K2;
                    if (r0g > 0.0f && fabsf(ik - ip) > 0.5f) {
                        r0 = fminf(fmaxf(r0 - r0g * (inn * ik) / (ik * ik + 1.0f), 0.5f * c[1]), 4.0f * c[1] + 1e-4f);
                    }
                    if (sohg > 0.0f && fabsf(ik) > 0.5f) {
                        soh = fminf(fmaxf(soh - sohg * (ik > 0.0f ? 1.0f : -1.0f) * K0 * inn, 0.3f), 1.2f);
                    }
                    ip = ik;
                    so[t] = soc;
                }
                float *sr = st_all + (size_t)b * 12u;
                sr[0] = soc; sr[1] = v1; sr[2] = v2;
                sr[3] = P00; sr[4] = P01; sr[5] = P02; sr[6] = P11; sr[7] = P12; sr[8] = P22;
                sr[9] = r0; sr[10] = soh; sr[11] = (float)flts;
            }
        } else {
            // 64-cell tiles with Accelerate vForce (vvtanhf, vvexpf)
            float soc[64], v1[64], v2[64], P00[64], P01[64], P02[64], P11[64], P12[64], P22[64];
            float qn[64], r0i[64], r0[64], a1[64], a2[64], b1c[64], b2c[64], qs[64], q1[64], q2[64], rm[64], ec[64], soh[64], ip[64];
            uint32_t flts[64];
            float sm[64], t1[64], t2[64], t3[64], o1[64], o2[64], o3[64];
            for (uint32_t bb = b0; bb < b1; bb += 64u) {
                uint32_t nb = (bb + 64u <= b1) ? 64u : (b1 - bb);
                int nbi = (int)nb;
                for (uint32_t j = 0u; j < nb; j++) {
                    const float *x0 = x0_all + (size_t)(bb + j) * 3u, *p0 = p0_all + (size_t)(bb + j) * 6u;
                    const float *c = cfg_all + (size_t)(bb + j) * 12u;
                    float om1 = bvs_one_minus_exp_neg_f(dt / (c[2] * c[3]));
                    float om2 = bvs_one_minus_exp_neg_f(dt / (c[4] * c[5]));
                    soc[j] = x0[0]; v1[j] = x0[1]; v2[j] = x0[2];
                    P00[j] = p0[0]; P01[j] = p0[1]; P02[j] = p0[2]; P11[j] = p0[3]; P12[j] = p0[4]; P22[j] = p0[5];
                    qn[j] = c[0]; r0i[j] = r0[j] = c[1]; a1[j] = 1.0f - om1; a2[j] = 1.0f - om2;
                    b1c[j] = c[2] * om1; b2c[j] = c[4] * om2;
                    qs[j] = c[6]; q1[j] = c[7]; q2[j] = c[8]; rm[j] = c[9]; ec[j] = c[10]; soh[j] = c[11];
                    ip[j] = 0.0f; flts[j] = 0u;
                }
                for (uint32_t t = 0u; t < Nt; t++) {
                    for (uint32_t j = 0u; j < nb; j++) {
                        float ik = im_all[(size_t)(bb + j) * Nt + t];
                        float eff = ik < 0.0f ? ec[j] : 1.0f;
                        sm[j] = fminf(fmaxf(soc[j] - (eff * dt * ik) / (qn[j] * soh[j]), 0.0f), 1.0f);
                        t1[j] = 5.0f * (sm[j] - 0.15f); t2[j] = -15.0f * sm[j]; t3[j] = 8.0f * (sm[j] - 1.0f);
                    }
                    vvtanhf(o1, t1, &nbi); vvexpf(o2, t2, &nbi); vvexpf(o3, t3, &nbi);
                    for (uint32_t j = 0u; j < nb; j++) {
                        float ik = im_all[(size_t)(bb + j) * Nt + t], vk = vm_all[(size_t)(bb + j) * Nt + t];
                        float v1m = a1[j] * v1[j] + b1c[j] * ik, v2m = a2[j] * v2[j] + b2c[j] * ik;
                        float M00 = P00[j] + qs[j], M01 = a1[j] * P01[j], M02 = a2[j] * P02[j];
                        float M11 = a1[j] * a1[j] * P11[j] + q1[j], M12 = a1[j] * a2[j] * P12[j], M22 = a2[j] * a2[j] * P22[j] + q2[j];
                        float ocv = 3.00f + 1.15f * sm[j] + 0.12f * o1[j] - 0.08f * o2[j] + 0.06f * o3[j];
                        float h0 = 1.15f + 0.60f * (1.0f - o1[j] * o1[j]) + 1.20f * o2[j] + 0.48f * o3[j];
                        float inn = vk - (ocv - v1m - v2m - r0[j] * ik);
                        float ph0 = M00 * h0 - M01 - M02, ph1 = M01 * h0 - M11 - M12, ph2 = M02 * h0 - M12 - M22;
                        float S = h0 * ph0 - ph1 - ph2 + rm[j];
                        float K0 = ph0 / S, K1 = ph1 / S, K2 = ph2 / S;
                        if ((inn * inn) / S > 9.0f) flts[j]++;
                        soc[j] = fminf(fmaxf(sm[j] + K0 * inn, 0.0f), 1.0f);
                        v1[j] = v1m + K1 * inn; v2[j] = v2m + K2 * inn;
                        float A00 = 1.0f - K0 * h0, A01 = K0, A02 = K0;
                        float A10 = -K1 * h0, A11 = 1.0f + K1, A12 = K1;
                        float A20 = -K2 * h0, A21 = K2, A22 = 1.0f + K2;
                        float T00 = A00 * M00 + A01 * M01 + A02 * M02, T01 = A00 * M01 + A01 * M11 + A02 * M12, T02 = A00 * M02 + A01 * M12 + A02 * M22;
                        float T10 = A10 * M00 + A11 * M01 + A12 * M02, T11 = A10 * M01 + A11 * M11 + A12 * M12, T12 = A10 * M02 + A11 * M12 + A12 * M22;
                        float T20 = A20 * M00 + A21 * M01 + A22 * M02, T21 = A20 * M01 + A21 * M11 + A22 * M12, T22 = A20 * M02 + A21 * M12 + A22 * M22;
                        P00[j] = T00 * A00 + T01 * A01 + T02 * A02 + rm[j] * K0 * K0;
                        P01[j] = 0.5f * ((T00 * A10 + T01 * A11 + T02 * A12) + (T10 * A00 + T11 * A01 + T12 * A02)) + rm[j] * K0 * K1;
                        P02[j] = 0.5f * ((T00 * A20 + T01 * A21 + T02 * A22) + (T20 * A00 + T21 * A01 + T22 * A02)) + rm[j] * K0 * K2;
                        P11[j] = T10 * A10 + T11 * A11 + T12 * A12 + rm[j] * K1 * K1;
                        P12[j] = 0.5f * ((T10 * A20 + T11 * A21 + T12 * A22) + (T20 * A10 + T21 * A11 + T22 * A12)) + rm[j] * K1 * K2;
                        P22[j] = T20 * A20 + T21 * A21 + T22 * A22 + rm[j] * K2 * K2;
                        if (r0g > 0.0f && fabsf(ik - ip[j]) > 0.5f) {
                            r0[j] = fminf(fmaxf(r0[j] - r0g * (inn * ik) / (ik * ik + 1.0f), 0.5f * r0i[j]), 4.0f * r0i[j] + 1e-4f);
                        }
                        if (sohg > 0.0f && fabsf(ik) > 0.5f) {
                            soh[j] = fminf(fmaxf(soh[j] - sohg * (ik > 0.0f ? 1.0f : -1.0f) * K0 * inn, 0.3f), 1.2f);
                        }
                        ip[j] = ik;
                        soc_all[(size_t)(bb + j) * Nt + t] = soc[j];
                    }
                }
                for (uint32_t j = 0u; j < nb; j++) {
                    float *sr = st_all + (size_t)(bb + j) * 12u;
                    sr[0] = soc[j]; sr[1] = v1[j]; sr[2] = v2[j];
                    sr[3] = P00[j]; sr[4] = P01[j]; sr[5] = P02[j]; sr[6] = P11[j]; sr[7] = P12[j]; sr[8] = P22[j];
                    sr[9] = r0[j]; sr[10] = soh[j]; sr[11] = (float)flts[j];
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (EIS, Thermal3D, DFN P2D)
// ---------------------------------------------------------------------------

static MPSGraphTensor *bvs_g_const(MPSGraph *g, float v)
{
    return [g constantWithScalar:(double)v dataType:MPSDataTypeFloat32];
}

static void bvs_g_cdiv(MPSGraph *g, MPSGraphTensor *ar, MPSGraphTensor *ai,
                       MPSGraphTensor *br, MPSGraphTensor *bi,
                       MPSGraphTensor **or_, MPSGraphTensor **oi_)
{
    MPSGraphTensor *den = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:br secondaryTensor:br name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:bi secondaryTensor:bi name:nil]
                                                  name:nil];
    MPSGraphTensor *num_r = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ar secondaryTensor:br name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:ai secondaryTensor:bi name:nil]
                                                    name:nil];
    MPSGraphTensor *num_i = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ai secondaryTensor:br name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:ar secondaryTensor:bi name:nil]
                                                       name:nil];
    *or_ = [g divisionWithPrimaryTensor:num_r secondaryTensor:den name:nil];
    *oi_ = [g divisionWithPrimaryTensor:num_i secondaryTensor:den name:nil];
}

static void bvs_g_csqrt(MPSGraph *g, MPSGraphTensor *xr, MPSGraphTensor *xi,
                        MPSGraphTensor **or_, MPSGraphTensor **oi_)
{
    MPSGraphTensor *r2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xr secondaryTensor:xr name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:xi secondaryTensor:xi name:nil]
                                                 name:nil];
    MPSGraphTensor *r = [g squareRootWithTensor:[g maximumWithPrimaryTensor:r2 secondaryTensor:bvs_g_const(g, 1.0e-30f) name:nil] name:nil];
    MPSGraphTensor *half = bvs_g_const(g, 0.5f);
    MPSGraphTensor *u = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:r secondaryTensor:xr name:nil] name:nil]
                                                            secondaryTensor:bvs_g_const(g, 1.0e-30f) name:nil] name:nil];
    MPSGraphTensor *v_abs = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g subtractionWithPrimaryTensor:r secondaryTensor:xr name:nil] name:nil]
                                                                secondaryTensor:bvs_g_const(g, 0.0f) name:nil] name:nil];
    MPSGraphTensor *neg = [g lessThanWithPrimaryTensor:xi secondaryTensor:bvs_g_const(g, 0.0f) name:nil];
    *or_ = u;
    *oi_ = [g selectWithPredicateTensor:neg truePredicateTensor:[g negativeWithTensor:v_abs name:nil] falsePredicateTensor:v_abs name:nil];
}

static void bvs_g_ctanh_pos(MPSGraph *g, MPSGraphTensor *x, MPSGraphTensor *y,
                            MPSGraphTensor **or_, MPSGraphTensor **oi_)
{
    MPSGraphTensor *xc = [g minimumWithPrimaryTensor:x secondaryTensor:bvs_g_const(g, 12.0f) name:nil];
    MPSGraphTensor *e2 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, -2.0f) secondaryTensor:xc name:nil] name:nil];
    MPSGraphTensor *e4 = [g multiplicationWithPrimaryTensor:e2 secondaryTensor:e2 name:nil];
    MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:bvs_g_const(g, 2.0f) secondaryTensor:y name:nil];
    MPSGraphTensor *c2 = [g cosWithTensor:ty name:nil];
    MPSGraphTensor *s2 = [g sinWithTensor:ty name:nil];
    MPSGraphTensor *one = bvs_g_const(g, 1.0f);
    MPSGraphTensor *den = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:one secondaryTensor:e4 name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 2.0f) secondaryTensor:e2 name:nil]
                                                                          secondaryTensor:c2 name:nil] name:nil];
    MPSGraphTensor *tr = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:e4 name:nil] secondaryTensor:den name:nil];
    MPSGraphTensor *ti = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 2.0f) secondaryTensor:e2 name:nil]
                                                                         secondaryTensor:s2 name:nil] secondaryTensor:den name:nil];
    MPSGraphTensor *big = [g greaterThanWithPrimaryTensor:x secondaryTensor:bvs_g_const(g, 12.0f) name:nil];
    *or_ = [g selectWithPredicateTensor:big truePredicateTensor:one falsePredicateTensor:tr name:nil];
    *oi_ = [g selectWithPredicateTensor:big truePredicateTensor:bvs_g_const(g, 0.0f) falsePredicateTensor:ti name:nil];
}

static int bvs_build_mps_eis(bvs_state *s)
{
    const uint32_t B = s->d0, Nf = s->d1;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_cfg = @[@(B), @8];
    NSArray<NSNumber *> *sh_fr = @[@1, @(Nf)];
    MPSGraphTensor *t_cfg = [g placeholderWithShape:sh_cfg dataType:MPSDataTypeFloat32 name:@"cfg"];
    MPSGraphTensor *t_fr = [g placeholderWithShape:sh_fr dataType:MPSDataTypeFloat32 name:@"fr"];

    MPSGraphTensor *r0 = [g sliceTensor:t_cfg dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *rct = [g sliceTensor:t_cfg dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *qdl = [g sliceTensor:t_cfg dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *alp = [g sliceTensor:t_cfg dimension:1 start:3 length:1 name:nil];
    MPSGraphTensor *rw = [g sliceTensor:t_cfg dimension:1 start:4 length:1 name:nil];
    MPSGraphTensor *tau = [g sliceTensor:t_cfg dimension:1 start:5 length:1 name:nil];
    MPSGraphTensor *rion = [g sliceTensor:t_cfg dimension:1 start:6 length:1 name:nil];
    MPSGraphTensor *lind = [g sliceTensor:t_cfg dimension:1 start:7 length:1 name:nil];

    MPSGraphTensor *om = [g multiplicationWithPrimaryTensor:bvs_g_const(g, BVS_TWO_PI_F) secondaryTensor:t_fr name:nil];
    MPSGraphTensor *wp = [g powerWithPrimaryTensor:om secondaryTensor:alp name:nil];
    MPSGraphTensor *ang = [g multiplicationWithPrimaryTensor:bvs_g_const(g, BVS_HALF_PI_F) secondaryTensor:alp name:nil];
    MPSGraphTensor *qw = [g multiplicationWithPrimaryTensor:qdl secondaryTensor:wp name:nil];
    MPSGraphTensor *yr = [g multiplicationWithPrimaryTensor:qw secondaryTensor:[g cosWithTensor:ang name:nil] name:nil];
    MPSGraphTensor *yi = [g multiplicationWithPrimaryTensor:qw secondaryTensor:[g sinWithTensor:ang name:nil] name:nil];

    MPSGraphTensor *wt = [g multiplicationWithPrimaryTensor:om secondaryTensor:tau name:nil];
    MPSGraphTensor *u = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.5f) secondaryTensor:wt name:nil] name:nil];
    MPSGraphTensor *thr, *thi, *wfr_g, *wfi_g;
    bvs_g_ctanh_pos(g, u, u, &thr, &thi);
    bvs_g_cdiv(g, thr, thi, [g subtractionWithPrimaryTensor:u secondaryTensor:thr name:nil],
               [g subtractionWithPrimaryTensor:u secondaryTensor:thi name:nil], &wfr_g, &wfi_g);
    MPSGraphTensor *sm_wt = [g lessThanWithPrimaryTensor:wt secondaryTensor:bvs_g_const(g, 1.0e-4f) name:nil];
    MPSGraphTensor *wt_safe = [g maximumWithPrimaryTensor:wt secondaryTensor:bvs_g_const(g, 1.0e-12f) name:nil];
    MPSGraphTensor *wfi_sm = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:bvs_g_const(g, -3.0f) secondaryTensor:wt_safe name:nil]
                                             secondaryTensor:[g divisionWithPrimaryTensor:wt secondaryTensor:bvs_g_const(g, 175.0f) name:nil] name:nil];
    MPSGraphTensor *wfr = [g selectWithPredicateTensor:sm_wt truePredicateTensor:bvs_g_const(g, 0.2f) falsePredicateTensor:wfr_g name:nil];
    MPSGraphTensor *wfi = [g selectWithPredicateTensor:sm_wt truePredicateTensor:wfi_sm falsePredicateTensor:wfi_g name:nil];

    MPSGraphTensor *zfr = [g additionWithPrimaryTensor:rct secondaryTensor:[g multiplicationWithPrimaryTensor:rw secondaryTensor:wfr name:nil] name:nil];
    MPSGraphTensor *zfi = [g multiplicationWithPrimaryTensor:rw secondaryTensor:wfi name:nil];
    MPSGraphTensor *one = bvs_g_const(g, 1.0f), *zero = bvs_g_const(g, 0.0f);
    MPSGraphTensor *yfr, *yfi, *zir, *zii;
    bvs_g_cdiv(g, one, zero, zfr, zfi, &yfr, &yfi);
    bvs_g_cdiv(g, one, zero, [g additionWithPrimaryTensor:yr secondaryTensor:yfr name:nil],
               [g additionWithPrimaryTensor:yi secondaryTensor:yfi name:nil], &zir, &zii);

    // de Levie porous TLM: Z_el = sqrt(R_ion * Z_int) / tanh(sqrt(R_ion / Z_int))
    MPSGraphTensor *rr, *ri, *gr, *gi, *tgr, *tgi, *z0r, *z0i, *zer, *zei;
    bvs_g_cdiv(g, rion, zero, zir, zii, &rr, &ri);
    bvs_g_csqrt(g, rr, ri, &gr, &gi);
    bvs_g_ctanh_pos(g, gr, gi, &tgr, &tgi);
    bvs_g_csqrt(g, [g multiplicationWithPrimaryTensor:rion secondaryTensor:zir name:nil],
                [g multiplicationWithPrimaryTensor:rion secondaryTensor:zii name:nil], &z0r, &z0i);
    bvs_g_cdiv(g, z0r, z0i, tgr, tgi, &zer, &zei);

    MPSGraphTensor *zr = [g additionWithPrimaryTensor:r0 secondaryTensor:zer name:nil];
    MPSGraphTensor *zi = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:om secondaryTensor:lind name:nil] secondaryTensor:zei name:nil];

    // Reduce Nyquist features [B, 8] inside same graph (freq is strictly ascending)
    MPSGraphTensor *zhf = [g sliceTensor:zr dimension:1 start:(NSInteger)(Nf - 1u) length:1 name:nil];
    MPSGraphTensor *zlf = [g sliceTensor:zr dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *imin = [g reductionMinimumWithTensor:zi axis:1 name:nil];
    MPSGraphTensor *fpk = [g broadcastTensor:zhf toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *mag = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:zr secondaryTensor:zr name:nil]
                                                               secondaryTensor:[g multiplicationWithPrimaryTensor:zi secondaryTensor:zi name:nil] name:nil] name:nil];
    MPSGraphTensor *mmax = [g reductionMaximumWithTensor:mag axis:1 name:nil];
    MPSGraphTensor *ph = [g atan2WithPrimaryTensor:zi secondaryTensor:zr name:nil];
    MPSGraphTensor *pmin = [g reductionMinimumWithTensor:ph axis:1 name:nil];
    MPSGraphTensor *rpol = [g subtractionWithPrimaryTensor:zlf secondaryTensor:zhf name:nil];
    MPSGraphTensor *kk0 = [g broadcastTensor:zero toShape:@[@(B), @1] name:nil];
    MPSGraphTensor *feat = [g concatTensors:@[zhf, zlf, imin, fpk, mmax, pmin, rpol, kk0] dimension:1 name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[t_cfg, t_fr];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_cfg dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_fr dataType:MPSDataTypeFloat32],
    ];
    if (!bvs_bundle_compile(&s->mps_b, g, feeds, ftypes, @[zr, zi, feat])) return 0;

    MPSGraphTensorData *td_cfg = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_cfg dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fr = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh_fr dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_zr = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(B), @(Nf)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_zi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:@[@(B), @(Nf)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ft = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:@[@(B), @8] dataType:MPSDataTypeFloat32];
    return bvs_args_build(&s->mps_b, @[td_cfg, td_fr], @[td_zr, td_zi, td_ft], &s->mps_a0);
}

static void bvs_build_inv_tridiag(uint32_t n, float alpha, int transpose, float *mat)
{
    float sub[256], cp[256], invd[256], rhs[256];
    bvs_adi_prefactor(n, alpha, sub, cp, invd);
    for (uint32_t col = 0u; col < n; col++) {
        memset(rhs, 0, n * sizeof(float));
        rhs[col] = 1.0f;
        rhs[0] *= invd[0];
        for (uint32_t i = 1u; i < n; i++) rhs[i] = (rhs[i] - sub[i] * rhs[i - 1u]) * invd[i];
        for (uint32_t i = n - 1u; i > 0u; i--) rhs[i - 1u] -= cp[i - 1u] * rhs[i];
        for (uint32_t row = 0u; row < n; row++) {
            if (transpose) mat[(size_t)col * n + row] = rhs[row];
            else mat[(size_t)row * n + col] = rhs[row];
        }
    }
}

static int bvs_build_mps_thermal3d(bvs_state *s)
{
    const uint32_t nx = s->d0, ny = s->d1, nz = s->d2;
    const bm_battery_thermal3d_params *p = &s->th3d_p;
    const float rcp = p->rho * p->cp, dt = p->dt;
    float ax = (p->kx * dt) / (rcp * p->dx * p->dx);
    float ay = (p->ky * dt) / (rcp * p->dy * p->dy);
    float az = (p->kz * dt) / (rcp * p->dz * p->dz);

    s->mps_inv_z = bvs_alloc_shared((size_t)nz * nz * 4u);
    s->mps_inv_y = bvs_alloc_shared((size_t)ny * ny * 4u);
    s->mps_inv_x = bvs_alloc_shared((size_t)nx * nx * 4u);
    if (!s->mps_inv_z || !s->mps_inv_y || !s->mps_inv_x) return 0;
    bvs_build_inv_tridiag(nz, az, 0, (float *)s->mps_inv_z.contents);
    bvs_build_inv_tridiag(ny, ay, 0, (float *)s->mps_inv_y.contents);
    bvs_build_inv_tridiag(nx, ax, 1, (float *)s->mps_inv_x.contents);

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_t = @[@(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *sh_c = @[@(nz), @(ny), @(nx), @4];
    NSArray<NSNumber *> *sh_iz = @[@(nz), @(nz)];
    NSArray<NSNumber *> *sh_iy = @[@1, @(ny), @(ny)];
    NSArray<NSNumber *> *sh_ix = @[@1, @(nx), @(nx)];

    MPSGraphTensor *t_in = [g placeholderWithShape:sh_t dataType:MPSDataTypeFloat32 name:@"t"];
    MPSGraphTensor *c_in = [g placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *el_in = [g placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"e"];
    MPSGraphTensor *iz = [g placeholderWithShape:sh_iz dataType:MPSDataTypeFloat32 name:@"iz"];
    MPSGraphTensor *iy = [g placeholderWithShape:sh_iy dataType:MPSDataTypeFloat32 name:@"iy"];
    MPSGraphTensor *ix = [g placeholderWithShape:sh_ix dataType:MPSDataTypeFloat32 name:@"ix"];

    MPSGraphTensor *t_pos = [g maximumWithPrimaryTensor:t_in secondaryTensor:bvs_g_const(g, 1.0f) name:nil];
    MPSGraphTensor *dt_exo = bvs_g_const(g, 0.0f);
    NSMutableArray<MPSGraphTensor *> *c_next = [NSMutableArray arrayWithCapacity:4];
    for (int k = 0; k < 4; k++) {
        MPSGraphTensor *cs4 = [g sliceTensor:c_in dimension:3 start:k length:1 name:nil];
        MPSGraphTensor *cs = [g reshapeTensor:cs4 withShape:sh_t name:nil];
        MPSGraphTensor *ex = [g divisionWithPrimaryTensor:bvs_g_const(g, -(p->arrh_ea[k] / BVS_R_CONST_F)) secondaryTensor:t_pos name:nil];
        MPSGraphTensor *ex_c = [g maximumWithPrimaryTensor:ex secondaryTensor:bvs_g_const(g, -85.0f) name:nil];
        MPSGraphTensor *kv = [g multiplicationWithPrimaryTensor:bvs_g_const(g, p->arrh_a[k]) secondaryTensor:[g exponentWithTensor:ex_c name:nil] name:nil];
        MPSGraphTensor *mask = [g greaterThanOrEqualToWithPrimaryTensor:ex secondaryTensor:bvs_g_const(g, -85.0f) name:nil];
        kv = [g selectWithPredicateTensor:mask truePredicateTensor:kv falsePredicateTensor:bvs_g_const(g, 0.0f) name:nil];
        if (k == 2) {
            kv = [g multiplicationWithPrimaryTensor:kv secondaryTensor:[g subtractionWithPrimaryTensor:bvs_g_const(g, 1.05f) secondaryTensor:cs name:nil] name:nil];
        }
        MPSGraphTensor *u = [g minimumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kv secondaryTensor:bvs_g_const(g, dt) name:nil]
                                        secondaryTensor:bvs_g_const(g, 80.0f) name:nil];
        MPSGraphTensor *om = [g subtractionWithPrimaryTensor:bvs_g_const(g, 1.0f)
                                             secondaryTensor:[g exponentWithTensor:[g negativeWithTensor:u name:nil] name:nil] name:nil];
        MPSGraphTensor *dc = [g multiplicationWithPrimaryTensor:cs secondaryTensor:om name:nil];
        MPSGraphTensor *cn = [g subtractionWithPrimaryTensor:cs secondaryTensor:dc name:nil];
        [c_next addObject:[g reshapeTensor:cn withShape:@[@(nz), @(ny), @(nx), @1] name:nil]];
        dt_exo = [g additionWithPrimaryTensor:dt_exo
                              secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, p->arrh_dh[k] / p->cp) secondaryTensor:dc name:nil] name:nil];
    }
    MPSGraphTensor *c_out = [g concatTensors:c_next dimension:3 name:nil];

    // Bernardi heating
    MPSGraphTensor *e0 = [g reshapeTensor:[g sliceTensor:el_in dimension:3 start:0 length:1 name:nil] withShape:sh_t name:nil];
    MPSGraphTensor *e1 = [g reshapeTensor:[g sliceTensor:el_in dimension:3 start:1 length:1 name:nil] withShape:sh_t name:nil];
    MPSGraphTensor *e2 = [g reshapeTensor:[g sliceTensor:el_in dimension:3 start:2 length:1 name:nil] withShape:sh_t name:nil];
    MPSGraphTensor *e3 = [g reshapeTensor:[g sliceTensor:el_in dimension:3 start:3 length:1 name:nil] withShape:sh_t name:nil];
    MPSGraphTensor *qe = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:e0
                                                                         secondaryTensor:[g subtractionWithPrimaryTensor:e1
                                                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:t_in secondaryTensor:e2 name:nil] name:nil] name:nil]
                                      secondaryTensor:e3 name:nil];
    MPSGraphTensor *rhs = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:t_in secondaryTensor:dt_exo name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:qe secondaryTensor:bvs_g_const(g, dt / rcp) name:nil] name:nil];

    // Exact 3-sweep ADI via dense inverse matmuls: Z -> Y -> X
    MPSGraphTensor *r_2d = [g reshapeTensor:rhs withShape:@[@(nz), @(ny * nx)] name:nil];
    MPSGraphTensor *tz = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:iz secondaryTensor:r_2d name:nil] withShape:sh_t name:nil];
    MPSGraphTensor *ty = [g matrixMultiplicationWithPrimaryTensor:iy secondaryTensor:tz name:nil];
    MPSGraphTensor *t_out = [g matrixMultiplicationWithPrimaryTensor:ty secondaryTensor:ix name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[t_in, c_in, el_in, iz, iy, ix];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_t dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_iz dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_iy dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_ix dataType:MPSDataTypeFloat32],
    ];
    if (!bvs_bundle_compile(&s->mps_b, g, feeds, ftypes, @[t_out, c_out])) return 0;

    MPSGraphTensorData *td_el = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_iz = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_inv_z shape:sh_iz dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_iy = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_inv_y shape:sh_iy dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ix = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_inv_x shape:sh_ix dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_t dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_tmp0 shape:sh_t dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_tmp1 shape:sh_c dataType:MPSDataTypeFloat32];
    if (!bvs_args_build(&s->mps_b, @[td_t0, td_c0, td_el, td_iz, td_iy, td_ix], @[td_t1, td_c1], &s->mps_a0)) return 0;
    return bvs_args_build(&s->mps_b, @[td_t1, td_c1, td_el, td_iz, td_iy, td_ix], @[td_t0, td_c0], &s->mps_a1);
}

static int bvs_invert_dense_d(int n, double *a, double *inv)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) inv[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (int k = 0; k < n; k++) {
        int piv = k;
        double mx = fabs(a[k * n + k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(a[i * n + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1.0e-28) return 0;
        if (piv != k) {
            for (int j = 0; j < n; j++) {
                double t = a[k * n + j]; a[k * n + j] = a[piv * n + j]; a[piv * n + j] = t;
                t = inv[k * n + j]; inv[k * n + j] = inv[piv * n + j]; inv[piv * n + j] = t;
            }
        }
        double d = 1.0 / a[k * n + k];
        for (int j = 0; j < n; j++) { a[k * n + j] *= d; inv[k * n + j] *= d; }
        for (int i = 0; i < n; i++) {
            if (i == k) continue;
            double f = a[i * n + k];
            if (f == 0.0) continue;
            for (int j = 0; j < n; j++) { a[i * n + j] -= f * a[k * n + j]; inv[i * n + j] -= f * inv[k * n + j]; }
        }
    }
    return 1;
}

static MPSGraphTensor *bvs_g_asinh(MPSGraph *g, MPSGraphTensor *x)
{
    MPSGraphTensor *ax = [g absoluteWithTensor:x name:nil];
    MPSGraphTensor *r = [g logarithmWithTensor:[g additionWithPrimaryTensor:ax
                                                            secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:ax name:nil]
                                                                                                                 secondaryTensor:bvs_g_const(g, 1.0f) name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *neg = [g lessThanWithPrimaryTensor:x secondaryTensor:bvs_g_const(g, 0.0f) name:nil];
    return [g selectWithPredicateTensor:neg truePredicateTensor:[g negativeWithTensor:r name:nil] falsePredicateTensor:r name:nil];
}

static int bvs_build_mps_dfn(bvs_state *s)
{
    const uint32_t B = s->d0, Nt = s->d1;
    const uint32_t nn = 10u, ns = 6u, np = 10u, nx = 26u, nr = 8u;
    if (Nt > 256u) return 0;
    const float dt = s->dfn_p.dt, cs_nm = 30555.0f, cs_pm = 51554.0f, tp = 0.363f;
    const float een = 0.30f, ees = 0.40f, eep = 0.30f;
    const float ke_n = 1.1f * powf(een, 1.5f), ke_s = 1.1f * powf(ees, 1.5f), ke_p = 1.1f * powf(eep, 1.5f);
    const float de_n = 7.5e-10f * powf(een, 1.5f), de_s = 7.5e-10f * powf(ees, 1.5f), de_p = 7.5e-10f * powf(eep, 1.5f);

    // Packed per-cell vectors pvec[B, 48]:
    //  0..7: gin[8], 8..15: gip[8], 16..41: cecap[26], 42: rt2, 43: kd, 44: j0np,
    //  45: j0pp, 46: aFn, 47: aFp, 48: omn, 49: omp, 50: v_ohm_p
    const uint32_t PSTR = 52u;
    const uint32_t SSTR = 264u; // cn[80], cp[80], ce[26], phis[26], phie[26], j[26]
    s->dfn_mn = bvs_alloc_shared((size_t)B * nr * nr * 4u);
    s->dfn_mp = bvs_alloc_shared((size_t)B * nr * nr * 4u);
    s->dfn_me = bvs_alloc_shared((size_t)B * nx * nx * 4u);
    s->dfn_ls = bvs_alloc_shared((size_t)B * nx * nx * 4u);
    s->dfn_le = bvs_alloc_shared((size_t)B * nx * nx * 4u);
    s->dfn_j0i = bvs_alloc_shared((size_t)B * 52u * 52u * 4u);
    s->dfn_pvec = bvs_alloc_shared((size_t)B * PSTR * 4u);
    s->dfn_init = bvs_alloc_shared((size_t)B * SSTR * 4u);
    s->dfn_st0 = bvs_alloc_shared((size_t)B * SSTR * 4u);
    s->dfn_st1 = bvs_alloc_shared((size_t)B * SSTR * 4u);
    if (!s->dfn_mn || !s->dfn_mp || !s->dfn_me || !s->dfn_ls || !s->dfn_le ||
        !s->dfn_j0i || !s->dfn_pvec || !s->dfn_init || !s->dfn_st0 || !s->dfn_st1) return 0;

    const float *cfg_all = (const float *)s->in0.contents;
    const float *i_all = (const float *)s->in1.contents;
    float *mn_all = (float *)s->dfn_mn.contents, *mp_all = (float *)s->dfn_mp.contents;
    float *me_all = (float *)s->dfn_me.contents, *ls_all = (float *)s->dfn_ls.contents;
    float *le_all = (float *)s->dfn_le.contents, *ji_all = (float *)s->dfn_j0i.contents;
    float *pv_all = (float *)s->dfn_pvec.contents, *in_all = (float *)s->dfn_init.contents;

    double mat8[64], inv8[64], mat26[676], inv26[676], mat52[2704], inv52[2704];
    for (uint32_t b = 0u; b < B; b++) {
        const float *c = cfg_all + (size_t)b * 16u;
        float sig_n = 100.0f * powf(c[13], 1.5f), sig_p = 10.0f * powf(c[14], 1.5f);
        float drn = c[4] / (float)nr, drp = c[5] / (float)nr;
        float lamn = c[6] * dt / (drn * drn), lamp = c[7] * dt / (drp * drp);
        float an = 3.0f * c[13] / c[4], ap = 3.0f * c[14] / c[5];
        float scn = 3.0f * (float)(nr * nr * nr) * dt / c[4];
        float scp = 3.0f * (float)(nr * nr * nr) * dt / c[5];
        float rt2 = (2.0f * BVS_R_CONST_F * c[3]) / BVS_F_CONST_F;
        float kd = rt2 * (1.0f - tp);
        float dxn = c[10] / (float)nn, dxs = c[11] / (float)ns, dxp = c[12] / (float)np;
        float gtab = 2.0f * sig_n / dxn, gsn = sig_n / dxn, gsp = sig_p / dxp;
        float aFn = an * BVS_F_CONST_F * dxn, aFp = ap * BVS_F_CONST_F * dxp;
        float omn = (1.0f - tp) * an * dxn, omp = (1.0f - tp) * ap * dxp;
        float *pv = pv_all + (size_t)b * PSTR;

        // Anode & cathode radial operators: M^{-1} V (transposed for row-vec @ M_T)
        for (int el = 0; el < 2; el++) {
            double lam = el == 0 ? lamn : lamp;
            double sc = el == 0 ? scn : scp;
            memset(mat8, 0, sizeof mat8);
            for (uint32_t k = 0u; k < nr; k++) {
                double vk = (double)(3u * k * k + 3u * k + 1u);
                double alo = k > 0u ? (double)(3u * k * k) : 0.0;
                double ahi = (k + 1u < nr) ? (double)(3u * (k + 1u) * (k + 1u)) : 0.0;
                mat8[k * nr + k] = vk + lam * (alo + ahi);
                if (k > 0u) mat8[k * nr + (k - 1u)] = -lam * alo;
                if (k + 1u < nr) mat8[k * nr + (k + 1u)] = -lam * ahi;
            }
            if (!bvs_invert_dense_d((int)nr, mat8, inv8)) return 0;
            float *dst = (el == 0 ? mn_all : mp_all) + (size_t)b * nr * nr;
            for (uint32_t r = 0u; r < nr; r++) {
                pv[(el == 0 ? 0u : 8u) + r] = (float)(inv8[r * nr + (nr - 1u)] * sc);
                for (uint32_t col = 0u; col < nr; col++) {
                    double vc = (double)(3u * col * col + 3u * col + 1u);
                    // store transposed so c_row @ M_T = M^{-1} V c
                    dst[col * nr + r] = (float)(inv8[r * nr + col] * vc);
                }
            }
        }
        // Electrolyte diffusion inverse Me_inv [26, 26] + L_s, L_e [26, 26]
        double cefl[26], kefl[26], gsfl[26];
        for (uint32_t i = 0u; i < nx; i++) {
            float ei = i < nn ? een : (i < nn + ns ? ees : eep);
            float di = i < nn ? dxn : (i < nn + ns ? dxs : dxp);
            pv[16u + i] = ei * di / dt;
        }
        for (uint32_t i = 0u; i + 1u < nx; i++) {
            float d0 = i < nn ? de_n : (i < nn + ns ? de_s : de_p);
            float d1 = i + 1u < nn ? de_n : (i + 1u < nn + ns ? de_s : de_p);
            float k0 = i < nn ? ke_n : (i < nn + ns ? ke_s : ke_p);
            float k1 = i + 1u < nn ? ke_n : (i + 1u < nn + ns ? ke_s : ke_p);
            float x0 = i < nn ? dxn : (i < nn + ns ? dxs : dxp);
            float x1 = i + 1u < nn ? dxn : (i + 1u < nn + ns ? dxs : dxp);
            cefl[i] = 1.0 / (0.5 * (x0 / d0 + x1 / d1));
            kefl[i] = 1.0 / (0.5 * (x0 / k0 + x1 / k1));
            gsfl[i] = (i + 1u < nn) ? gsn : (i >= nn + ns ? gsp : 0.0);
        }
        cefl[nx - 1u] = kefl[nx - 1u] = gsfl[nx - 1u] = 0.0;
        memset(mat26, 0, sizeof mat26);
        float *ls_m = ls_all + (size_t)b * nx * nx;
        float *le_m = le_all + (size_t)b * nx * nx;
        memset(ls_m, 0, nx * nx * 4u);
        memset(le_m, 0, nx * nx * 4u);
        for (uint32_t i = 0u; i < nx; i++) {
            double flo = i > 0u ? cefl[i - 1u] : 0.0, fhi = cefl[i];
            mat26[i * nx + i] = pv[16u + i] + flo + fhi;
            if (i > 0u) mat26[i * nx + (i - 1u)] = -flo;
            if (i + 1u < nx) mat26[i * nx + (i + 1u)] = -fhi;
            double gle = i > 0u ? kefl[i - 1u] : 0.0, gue = kefl[i];
            le_m[i * nx + i] = (float)(gle + gue);
            if (i > 0u) le_m[i * nx + (i - 1u)] = (float)(-gle);
            if (i + 1u < nx) le_m[i * nx + (i + 1u)] = (float)(-gue);
            if (i < nn) {
                double gls = i > 0u ? gsfl[i - 1u] : 0.0, gus = gsfl[i], tc = i == 0u ? gtab : 0.0;
                ls_m[i * nx + i] = (float)(tc + gls + gus);
                if (i > 0u) ls_m[i * nx + (i - 1u)] = (float)(-gls);
                if (i + 1u < nn) ls_m[i * nx + (i + 1u)] = (float)(-gus);
            } else if (i >= nn + ns) {
                double gls = i > nn + ns ? gsfl[i - 1u] : 0.0, gus = gsfl[i];
                ls_m[i * nx + i] = (float)(gls + gus);
                if (i > nn + ns) ls_m[i * nx + (i - 1u)] = (float)(-gls);
                if (i + 1u < nx) ls_m[i * nx + (i + 1u)] = (float)(-gus);
            } else {
                ls_m[i * nx + i] = 1.0f;
            }
        }
        if (!bvs_invert_dense_d((int)nx, mat26, inv26)) return 0;
        float *me_m = me_all + (size_t)b * nx * nx;
        for (uint32_t i = 0u; i < nx * nx; i++) me_m[i] = (float)inv26[i];

        // Equilibrium Jacobian J0 [52, 52]
        float un0 = 0.0f, dun0 = 0.0f, up0 = 0.0f, dup0 = 0.0f;
        bvs_ocv_ano_f(c[0] / cs_nm, &un0, &dun0);
        bvs_ocv_cat_f(c[1] / cs_pm, &up0, &dup0);
        double j0n = c[8] * cs_nm * sqrt((double)c[2] * (c[0] / cs_nm) * (1.0 - c[0] / cs_nm));
        double j0p = c[9] * cs_pm * sqrt((double)c[2] * (c[1] / cs_pm) * (1.0 - c[1] / cs_pm));
        double djn = 1.0 / (rt2 / (2.0 * j0n) - dun0 * (pv[7] / cs_nm));
        double djp = 1.0 / (rt2 / (2.0 * j0p) - dup0 * (pv[15] / cs_pm));
        memset(mat52, 0, sizeof mat52);
        for (uint32_t r = 0u; r < nx; r++) {
            for (uint32_t col = 0u; col < nx; col++) {
                mat52[r * 52u + col] = ls_m[r * nx + col];
                mat52[(r + nx) * 52u + (col + nx)] = le_m[r * nx + col];
            }
            if (r < nn) {
                double ds = aFn * djn;
                mat52[r * 52u + r] += ds; mat52[r * 52u + (r + nx)] -= ds;
                mat52[(r + nx) * 52u + r] -= ds; mat52[(r + nx) * 52u + (r + nx)] += ds;
            } else if (r >= nn + ns) {
                double ds = aFp * djp;
                mat52[r * 52u + r] += ds; mat52[r * 52u + (r + nx)] -= ds;
                mat52[(r + nx) * 52u + r] -= ds; mat52[(r + nx) * 52u + (r + nx)] += ds;
            }
        }
        if (!bvs_invert_dense_d(52, mat52, inv52)) return 0;
        float *ji_m = ji_all + (size_t)b * 52u * 52u;
        for (uint32_t i = 0u; i < 2704u; i++) ji_m[i] = (float)inv52[i];

        pv[42] = rt2; pv[43] = kd; pv[44] = c[8] * cs_nm; pv[45] = c[9] * cs_pm;
        pv[46] = aFn; pv[47] = aFp; pv[48] = omn; pv[49] = omp;
        pv[50] = (0.5f * dxp / sig_p) + c[15]; pv[51] = 0.0f;

        float *st0 = in_all + (size_t)b * SSTR;
        for (uint32_t i = 0u; i < 80u; i++) st0[i] = c[0];
        for (uint32_t i = 0u; i < 80u; i++) st0[80u + i] = c[1];
        for (uint32_t i = 0u; i < nx; i++) st0[160u + i] = c[2];
        for (uint32_t i = 0u; i < nx; i++) st0[186u + i] = (i >= nn + ns) ? (up0 - un0) : 0.0f;
        for (uint32_t i = 0u; i < nx; i++) st0[212u + i] = -un0;
        for (uint32_t i = 0u; i < nx; i++) st0[238u + i] = 0.0f;
    }

    // Build 1-step coupled DFN modified-Newton MPSGraph
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_st = @[@(B), @(SSTR)];
    NSArray<NSNumber *> *sh_i = @[@(B), @1];
    NSArray<NSNumber *> *sh_mn = @[@(B), @(nr), @(nr)];
    NSArray<NSNumber *> *sh_mx = @[@(B), @(nx), @(nx)];
    NSArray<NSNumber *> *sh_j52 = @[@(B), @52, @52];
    NSArray<NSNumber *> *sh_pv = @[@(B), @(PSTR)];

    MPSGraphTensor *t_st = [g placeholderWithShape:sh_st dataType:MPSDataTypeFloat32 name:@"st"];
    MPSGraphTensor *t_ia = [g placeholderWithShape:sh_i dataType:MPSDataTypeFloat32 name:@"ia"];
    MPSGraphTensor *t_mn = [g placeholderWithShape:sh_mn dataType:MPSDataTypeFloat32 name:@"mn"];
    MPSGraphTensor *t_mp = [g placeholderWithShape:sh_mn dataType:MPSDataTypeFloat32 name:@"mp"];
    MPSGraphTensor *t_me = [g placeholderWithShape:sh_mx dataType:MPSDataTypeFloat32 name:@"me"];
    MPSGraphTensor *t_ls = [g placeholderWithShape:sh_mx dataType:MPSDataTypeFloat32 name:@"ls"];
    MPSGraphTensor *t_le = [g placeholderWithShape:sh_mx dataType:MPSDataTypeFloat32 name:@"le"];
    MPSGraphTensor *t_ji = [g placeholderWithShape:sh_j52 dataType:MPSDataTypeFloat32 name:@"ji"];
    MPSGraphTensor *t_pv = [g placeholderWithShape:sh_pv dataType:MPSDataTypeFloat32 name:@"pv"];

    MPSGraphTensor *cn = [g reshapeTensor:[g sliceTensor:t_st dimension:1 start:0 length:80 name:nil] withShape:@[@(B), @10, @8] name:nil];
    MPSGraphTensor *cp = [g reshapeTensor:[g sliceTensor:t_st dimension:1 start:80 length:80 name:nil] withShape:@[@(B), @10, @8] name:nil];
    MPSGraphTensor *ce_prev = [g sliceTensor:t_st dimension:1 start:160 length:26 name:nil];
    MPSGraphTensor *phis = [g sliceTensor:t_st dimension:1 start:186 length:26 name:nil];
    MPSGraphTensor *phie = [g sliceTensor:t_st dimension:1 start:212 length:26 name:nil];
    MPSGraphTensor *j_cur = [g sliceTensor:t_st dimension:1 start:238 length:26 name:nil];

    MPSGraphTensor *gin = [g sliceTensor:t_pv dimension:1 start:0 length:8 name:nil];
    MPSGraphTensor *gip = [g sliceTensor:t_pv dimension:1 start:8 length:8 name:nil];
    MPSGraphTensor *aln = [g sliceTensor:t_pv dimension:1 start:7 length:1 name:nil];
    MPSGraphTensor *alp = [g sliceTensor:t_pv dimension:1 start:15 length:1 name:nil];
    MPSGraphTensor *cecap = [g sliceTensor:t_pv dimension:1 start:16 length:26 name:nil];
    MPSGraphTensor *rt2 = [g sliceTensor:t_pv dimension:1 start:42 length:1 name:nil];
    MPSGraphTensor *kd = [g sliceTensor:t_pv dimension:1 start:43 length:1 name:nil];
    MPSGraphTensor *j0np = [g sliceTensor:t_pv dimension:1 start:44 length:1 name:nil];
    MPSGraphTensor *j0pp = [g sliceTensor:t_pv dimension:1 start:45 length:1 name:nil];
    MPSGraphTensor *aFn = [g sliceTensor:t_pv dimension:1 start:46 length:1 name:nil];
    MPSGraphTensor *aFp = [g sliceTensor:t_pv dimension:1 start:47 length:1 name:nil];
    MPSGraphTensor *omn = [g sliceTensor:t_pv dimension:1 start:48 length:1 name:nil];
    MPSGraphTensor *omp = [g sliceTensor:t_pv dimension:1 start:49 length:1 name:nil];
    MPSGraphTensor *vohm = [g sliceTensor:t_pv dimension:1 start:50 length:1 name:nil];

    // 1. Exact zero-flux radial relaxation: c_free = c @ M_T
    MPSGraphTensor *cn_f = [g matrixMultiplicationWithPrimaryTensor:cn secondaryTensor:t_mn name:nil];
    MPSGraphTensor *cp_f = [g matrixMultiplicationWithPrimaryTensor:cp secondaryTensor:t_mp name:nil];
    MPSGraphTensor *cn_fs = [g reshapeTensor:[g sliceTensor:cn_f dimension:2 start:7 length:1 name:nil] withShape:@[@(B), @10] name:nil];
    MPSGraphTensor *cp_fs = [g reshapeTensor:[g sliceTensor:cp_f dimension:2 start:7 length:1 name:nil] withShape:@[@(B), @10] name:nil];

    MPSGraphTensor *ce = ce_prev;
    MPSGraphTensor *jn = [g sliceTensor:j_cur dimension:1 start:0 length:10 name:nil];
    MPSGraphTensor *jp = [g sliceTensor:j_cur dimension:1 start:16 length:10 name:nil];
    MPSGraphTensor *z6 = [g broadcastTensor:bvs_g_const(g, 0.0f) toShape:@[@(B), @6] name:nil];
    MPSGraphTensor *z25 = [g broadcastTensor:bvs_g_const(g, 0.0f) toShape:@[@(B), @25] name:nil];
    MPSGraphTensor *ibc = [g concatTensors:@[z25, t_ia] dimension:1 name:nil];
    MPSGraphTensor *one = bvs_g_const(g, 1.0f), *two = bvs_g_const(g, 2.0f);
    MPSGraphTensor *lo_s = bvs_g_const(g, 1.0e-4f), *hi_s = bvs_g_const(g, 0.9999f);
    MPSGraphTensor *c_nm = bvs_g_const(g, cs_nm), *c_pm = bvs_g_const(g, cs_pm);

    // 2. 6 coupled modified-Newton iterations
    for (int nwt = 0; nwt < 6; nwt++) {
        // Local BV solve on anode [B, 10] & cathode [B, 10] (4 inner Newton steps)
        MPSGraphTensor *dp_n = [g subtractionWithPrimaryTensor:[g sliceTensor:phis dimension:1 start:0 length:10 name:nil]
                                               secondaryTensor:[g sliceTensor:phie dimension:1 start:0 length:10 name:nil] name:nil];
        MPSGraphTensor *dp_p = [g subtractionWithPrimaryTensor:[g sliceTensor:phis dimension:1 start:16 length:10 name:nil]
                                               secondaryTensor:[g sliceTensor:phie dimension:1 start:16 length:10 name:nil] name:nil];
        MPSGraphTensor *cen = [g maximumWithPrimaryTensor:[g sliceTensor:ce dimension:1 start:0 length:10 name:nil] secondaryTensor:one name:nil];
        MPSGraphTensor *cep = [g maximumWithPrimaryTensor:[g sliceTensor:ce dimension:1 start:16 length:10 name:nil] secondaryTensor:one name:nil];
        MPSGraphTensor *sn0 = [g clampWithTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:cn_fs secondaryTensor:[g multiplicationWithPrimaryTensor:aln secondaryTensor:jn name:nil] name:nil] secondaryTensor:c_nm name:nil]
                                  minValueTensor:lo_s maxValueTensor:hi_s name:nil];
        MPSGraphTensor *sp0 = [g clampWithTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:cp_fs secondaryTensor:[g multiplicationWithPrimaryTensor:alp secondaryTensor:jp name:nil] name:nil] secondaryTensor:c_pm name:nil]
                                  minValueTensor:lo_s maxValueTensor:hi_s name:nil];
        MPSGraphTensor *j0_n2 = [g multiplicationWithPrimaryTensor:two secondaryTensor:[g multiplicationWithPrimaryTensor:j0np secondaryTensor:[g squareRootWithTensor:[g multiplicationWithPrimaryTensor:cen secondaryTensor:[g multiplicationWithPrimaryTensor:sn0 secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:sn0 name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *j0_p2 = [g multiplicationWithPrimaryTensor:two secondaryTensor:[g multiplicationWithPrimaryTensor:j0pp secondaryTensor:[g squareRootWithTensor:[g multiplicationWithPrimaryTensor:cep secondaryTensor:[g multiplicationWithPrimaryTensor:sp0 secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:sp0 name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];

        for (int bi = 0; bi < 4; bi++) {
            MPSGraphTensor *sn = [g clampWithTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:cn_fs secondaryTensor:[g multiplicationWithPrimaryTensor:aln secondaryTensor:jn name:nil] name:nil] secondaryTensor:c_nm name:nil] minValueTensor:lo_s maxValueTensor:hi_s name:nil];
            MPSGraphTensor *th = [g tanhWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 8.0f) secondaryTensor:[g subtractionWithPrimaryTensor:sn secondaryTensor:bvs_g_const(g, 0.20f) name:nil] name:nil] name:nil];
            MPSGraphTensor *e1 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, -18.0f) secondaryTensor:sn name:nil] name:nil];
            MPSGraphTensor *e2 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 12.0f) secondaryTensor:[g subtractionWithPrimaryTensor:sn secondaryTensor:one name:nil] name:nil] name:nil];
            MPSGraphTensor *u = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:bvs_g_const(g, 0.16f) secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.08f) secondaryTensor:th name:nil] name:nil]
                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.45f) secondaryTensor:e1 name:nil] name:nil]
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.02f) secondaryTensor:e2 name:nil] name:nil];
            MPSGraphTensor *du = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, -0.64f) secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:th secondaryTensor:th name:nil] name:nil] name:nil]
                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 8.10f) secondaryTensor:e1 name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.24f) secondaryTensor:e2 name:nil] name:nil];
            MPSGraphTensor *eta = [g multiplicationWithPrimaryTensor:rt2 secondaryTensor:bvs_g_asinh(g, [g divisionWithPrimaryTensor:jn secondaryTensor:j0_n2 name:nil]) name:nil];
            MPSGraphTensor *f = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:u secondaryTensor:eta name:nil] secondaryTensor:dp_n name:nil];
            MPSGraphTensor *df = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:rt2 secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j0_n2 secondaryTensor:j0_n2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:jn secondaryTensor:jn name:nil] name:nil] name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:du secondaryTensor:[g divisionWithPrimaryTensor:aln secondaryTensor:c_nm name:nil] name:nil] name:nil];
            jn = [g subtractionWithPrimaryTensor:jn secondaryTensor:[g divisionWithPrimaryTensor:f secondaryTensor:df name:nil] name:nil];

            MPSGraphTensor *sp = [g clampWithTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:cp_fs secondaryTensor:[g multiplicationWithPrimaryTensor:alp secondaryTensor:jp name:nil] name:nil] secondaryTensor:c_pm name:nil] minValueTensor:lo_s maxValueTensor:hi_s name:nil];
            MPSGraphTensor *thp = [g tanhWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 6.0f) secondaryTensor:[g subtractionWithPrimaryTensor:sp secondaryTensor:bvs_g_const(g, 0.55f) name:nil] name:nil] name:nil];
            MPSGraphTensor *ep1 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, -12.0f) secondaryTensor:sp name:nil] name:nil];
            MPSGraphTensor *ep2 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 10.0f) secondaryTensor:[g subtractionWithPrimaryTensor:sp secondaryTensor:one name:nil] name:nil] name:nil];
            MPSGraphTensor *up = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:bvs_g_const(g, 4.35f) secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.85f) secondaryTensor:sp name:nil] name:nil]
                                                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.12f) secondaryTensor:thp name:nil] name:nil]
                                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.06f) secondaryTensor:ep1 name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.05f) secondaryTensor:ep2 name:nil] name:nil];
            MPSGraphTensor *dup = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:bvs_g_const(g, -0.85f) secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.72f) secondaryTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:thp secondaryTensor:thp name:nil] name:nil] name:nil] name:nil]
                                                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.72f) secondaryTensor:ep1 name:nil] name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:bvs_g_const(g, 0.50f) secondaryTensor:ep2 name:nil] name:nil];
            MPSGraphTensor *etap = [g multiplicationWithPrimaryTensor:rt2 secondaryTensor:bvs_g_asinh(g, [g divisionWithPrimaryTensor:jp secondaryTensor:j0_p2 name:nil]) name:nil];
            MPSGraphTensor *fp = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:up secondaryTensor:etap name:nil] secondaryTensor:dp_p name:nil];
            MPSGraphTensor *dfp = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:rt2 secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:j0_p2 secondaryTensor:j0_p2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:jp secondaryTensor:jp name:nil] name:nil] name:nil] name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:dup secondaryTensor:[g divisionWithPrimaryTensor:alp secondaryTensor:c_pm name:nil] name:nil] name:nil];
            jp = [g subtractionWithPrimaryTensor:jp secondaryTensor:[g divisionWithPrimaryTensor:fp secondaryTensor:dfp name:nil] name:nil];
        }

        MPSGraphTensor *src_full = [g concatTensors:@[[g multiplicationWithPrimaryTensor:aFn secondaryTensor:jn name:nil], z6,
                                                      [g multiplicationWithPrimaryTensor:aFp secondaryTensor:jp name:nil]] dimension:1 name:nil];
        MPSGraphTensor *lce = [g logarithmWithTensor:[g maximumWithPrimaryTensor:ce secondaryTensor:one name:nil] name:nil];
        MPSGraphTensor *pe_eff = [g subtractionWithPrimaryTensor:phie secondaryTensor:[g multiplicationWithPrimaryTensor:kd secondaryTensor:lce name:nil] name:nil];
        MPSGraphTensor *rs = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_ls secondaryTensor:[g reshapeTensor:phis withShape:@[@(B), @26, @1] name:nil] name:nil] withShape:@[@(B), @26] name:nil]
                                                                       secondaryTensor:src_full name:nil]
                                          secondaryTensor:ibc name:nil];
        MPSGraphTensor *re = [g subtractionWithPrimaryTensor:[g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_le secondaryTensor:[g reshapeTensor:pe_eff withShape:@[@(B), @26, @1] name:nil] name:nil] withShape:@[@(B), @26] name:nil]
                                             secondaryTensor:src_full name:nil];
        MPSGraphTensor *r52 = [g reshapeTensor:[g concatTensors:@[rs, re] dimension:1 name:nil] withShape:@[@(B), @52, @1] name:nil];
        MPSGraphTensor *du52 = [g negativeWithTensor:[g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_ji secondaryTensor:r52 name:nil] withShape:@[@(B), @52] name:nil] name:nil];
        MPSGraphTensor *mdp = [g reductionMaximumWithTensor:[g absoluteWithTensor:du52 name:nil] axis:1 name:nil];
        MPSGraphTensor *damp = [g minimumWithPrimaryTensor:one secondaryTensor:[g divisionWithPrimaryTensor:bvs_g_const(g, 0.25f) secondaryTensor:[g maximumWithPrimaryTensor:mdp secondaryTensor:bvs_g_const(g, 1.0e-12f) name:nil] name:nil] name:nil];
        MPSGraphTensor *du_s = [g multiplicationWithPrimaryTensor:damp secondaryTensor:[g sliceTensor:du52 dimension:1 start:0 length:26 name:nil] name:nil];
        MPSGraphTensor *du_e = [g multiplicationWithPrimaryTensor:damp secondaryTensor:[g sliceTensor:du52 dimension:1 start:26 length:26 name:nil] name:nil];
        phis = [g additionWithPrimaryTensor:phis secondaryTensor:du_s name:nil];
        phie = [g additionWithPrimaryTensor:phie secondaryTensor:du_e name:nil];

        MPSGraphTensor *esrc = [g concatTensors:@[[g multiplicationWithPrimaryTensor:omn secondaryTensor:jn name:nil], z6,
                                                  [g multiplicationWithPrimaryTensor:omp secondaryTensor:jp name:nil]] dimension:1 name:nil];
        MPSGraphTensor *erhs = [g reshapeTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cecap secondaryTensor:ce_prev name:nil] secondaryTensor:esrc name:nil] withShape:@[@(B), @26, @1] name:nil];
        ce = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_me secondaryTensor:erhs name:nil] withShape:@[@(B), @26] name:nil];
    }

    // 3. Final radial update & terminal voltage
    MPSGraphTensor *cn_new = [g subtractionWithPrimaryTensor:cn_f
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:jn withShape:@[@(B), @10, @1] name:nil]
                                                                                secondaryTensor:[g reshapeTensor:gin withShape:@[@(B), @1, @8] name:nil] name:nil] name:nil];
    MPSGraphTensor *cp_new = [g subtractionWithPrimaryTensor:cp_f
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:jp withShape:@[@(B), @10, @1] name:nil]
                                                                                secondaryTensor:[g reshapeTensor:gip withShape:@[@(B), @1, @8] name:nil] name:nil] name:nil];
    MPSGraphTensor *j_new = [g concatTensors:@[jn, z6, jp] dimension:1 name:nil];
    MPSGraphTensor *st_out = [g concatTensors:@[[g reshapeTensor:cn_new withShape:@[@(B), @80] name:nil],
                                                [g reshapeTensor:cp_new withShape:@[@(B), @80] name:nil],
                                                ce, phis, phie, j_new] dimension:1 name:nil];
    MPSGraphTensor *v_out = [g subtractionWithPrimaryTensor:[g sliceTensor:phis dimension:1 start:25 length:1 name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:vohm secondaryTensor:t_ia name:nil] name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[t_st, t_ia, t_mn, t_mp, t_me, t_ls, t_le, t_ji, t_pv];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_st dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_i dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_mn dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_mn dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_mx dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_mx dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_mx dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_j52 dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_pv dataType:MPSDataTypeFloat32],
    ];
    if (!bvs_bundle_compile(&s->mps_b, g, feeds, ftypes, @[st_out, v_out])) return 0;

    // Pre-build per-step tensor-data arrays for zero-allocation execution inside 1 MPSCommandBuffer
    MPSGraphTensorData *td_mn = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_mn shape:sh_mn dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_mp shape:sh_mn dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_me = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_me shape:sh_mx dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ls = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_ls shape:sh_mx dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_le = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_le shape:sh_mx dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ji = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_j0i shape:sh_j52 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pv = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_pvec shape:sh_pv dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_st0 shape:sh_st dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->dfn_st1 shape:sh_st dataType:MPSDataTypeFloat32];

    NSMutableArray<id<MTLBuffer>> *ib = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray<id<MTLBuffer>> *vb = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *f0 = [NSMutableArray arrayWithCapacity:Nt], *r0 = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *f1 = [NSMutableArray arrayWithCapacity:Nt], *r1 = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *e1i0 = [NSMutableArray arrayWithCapacity:Nt], *e1o0 = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *e1i1 = [NSMutableArray arrayWithCapacity:Nt], *e1o1 = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *e0i0 = [NSMutableArray arrayWithCapacity:Nt], *e0o0 = [NSMutableArray arrayWithCapacity:Nt];
    NSMutableArray *e0i1 = [NSMutableArray arrayWithCapacity:Nt], *e0o1 = [NSMutableArray arrayWithCapacity:Nt];

    for (uint32_t t = 0u; t < Nt; t++) {
        id<MTLBuffer> bi = bvs_alloc_shared((size_t)B * 4u);
        id<MTLBuffer> bv = bvs_alloc_shared((size_t)B * 4u);
        if (!bi || !bv) return 0;
        float *ip = (float *)bi.contents;
        for (uint32_t b = 0u; b < B; b++) ip[b] = i_all[(size_t)b * Nt + t];
        [ib addObject:bi]; [vb addObject:bv];
        MPSGraphTensorData *td_i = [[MPSGraphTensorData alloc] initWithMTLBuffer:bi shape:sh_i dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:bv shape:sh_i dataType:MPSDataTypeFloat32];
        bvs_mps_args a0, a1;
        bvs_args_build(&s->mps_b, @[td_s0, td_i, td_mn, td_mp, td_me, td_ls, td_le, td_ji, td_pv], @[td_s1, td_v], &a0);
        bvs_args_build(&s->mps_b, @[td_s1, td_i, td_mn, td_mp, td_me, td_ls, td_le, td_ji, td_pv], @[td_s0, td_v], &a1);
        [f0 addObject:a0.feeds]; [r0 addObject:a0.results];
        [f1 addObject:a1.feeds]; [r1 addObject:a1.results];
        [e1i0 addObject:a0.ex_l1_in]; [e1o0 addObject:a0.ex_l1_out];
        [e1i1 addObject:a1.ex_l1_in]; [e1o1 addObject:a1.ex_l1_out];
        [e0i0 addObject:a0.ex_l0_in]; [e0o0 addObject:a0.ex_l0_out];
        [e0i1 addObject:a1.ex_l0_in]; [e0o1 addObject:a1.ex_l0_out];
    }
    s->dfn_ibufs = ib; s->dfn_vbufs = vb;
    s->dfn_f0 = f0; s->dfn_r0 = r0; s->dfn_f1 = f1; s->dfn_r1 = r1;
    s->dfn_el1_i0 = e1i0; s->dfn_el1_o0 = e1o0; s->dfn_el1_i1 = e1i1; s->dfn_el1_o1 = e1o1;
    s->dfn_el0_i0 = e0i0; s->dfn_el0_o0 = e0o0; s->dfn_el0_i1 = e0i1; s->dfn_el0_o1 = e0o1;
    return 1;
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (ours & base), Verification, Corruption, & Sample
// ---------------------------------------------------------------------------

static bm_status bvs_run_ours_once(const bvs_state *s)
{
    switch (s->kind) {
    case BVS_SPME:
        return bm_gpu_battery_spme_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->in1),
                                       bvs_buf(s->o0), bvs_null(), bvs_null(),
                                       bvs_null(), bvs_buf(s->o1), &s->spme_p, NULL);
    case BVS_DFN:
        return bm_gpu_battery_dfn_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->in1),
                                      bvs_buf(s->o0), bvs_null(), bvs_null(),
                                      bvs_null(), bvs_null(), bvs_null(),
                                      bvs_buf(s->o1), &s->dfn_p, NULL);
    case BVS_EIS:
        return bm_gpu_battery_eis_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->in1),
                                      bvs_buf(s->o0), bvs_buf(s->o1),
                                      bvs_buf(s->o2), &s->eis_p, NULL);
    case BVS_AGING:
        return bm_gpu_battery_aging_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->o0),
                                        bvs_null(), &s->aging_p, NULL);
    case BVS_THERMAL3D:
        return bm_gpu_battery_thermal3d_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->in1),
                                            bvs_buf(s->in2), bvs_buf(s->o0),
                                            bvs_buf(s->o1), bvs_null(),
                                            bvs_buf(s->o2), &s->th3d_p, NULL);
    case BVS_BMS_EKF:
        return bm_gpu_battery_bms_ekf_f32(s->ctx, bvs_buf(s->in0), bvs_buf(s->in1),
                                          bvs_buf(s->in2), bvs_buf(s->in3),
                                          bvs_buf(s->in4), bvs_null(),
                                          bvs_buf(s->o0), bvs_null(), bvs_null(),
                                          bvs_buf(s->o1), &s->ekf_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status bvs_run_base_once(const bvs_state *s, bvs_cand cand)
{
    if (cand == BC_MPSG_EXL1 || cand == BC_MPSG_EXL0 ||
        cand == BC_MPSG_L1 || cand == BC_MPSG_L0) {
        if (s->kind == BVS_DFN) {
            const uint32_t B = s->d0, Nt = s->d1;
            memcpy(s->dfn_st0.contents, s->dfn_init.contents, (size_t)B * 264u * 4u);
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            for (uint32_t t = 0u; t < Nt; t++) {
                int flip = (int)(t & 1u);
                if (cand == BC_MPSG_EXL1 && s->mps_b.ex_l1 != nil) {
                    [s->mps_b.ex_l1 encodeToCommandBuffer:mcb
                                              inputsArray:(flip ? s->dfn_el1_i1[t] : s->dfn_el1_i0[t])
                                             resultsArray:(flip ? s->dfn_el1_o1[t] : s->dfn_el1_o0[t])
                                      executionDescriptor:nil];
                } else if (cand == BC_MPSG_EXL0 && s->mps_b.ex_l0 != nil) {
                    [s->mps_b.ex_l0 encodeToCommandBuffer:mcb
                                              inputsArray:(flip ? s->dfn_el0_i1[t] : s->dfn_el0_i0[t])
                                             resultsArray:(flip ? s->dfn_el0_o1[t] : s->dfn_el0_o0[t])
                                      executionDescriptor:nil];
                } else if (cand == BC_MPSG_L1) {
                    [s->mps_b.g encodeToCommandBuffer:mcb
                                                feeds:(flip ? s->dfn_f1[t] : s->dfn_f0[t])
                                     targetOperations:nil
                                    resultsDictionary:(flip ? s->dfn_r1[t] : s->dfn_r0[t])
                                  executionDescriptor:s->mps_b.ed_l1];
                } else {
                    [s->mps_b.g encodeToCommandBuffer:mcb
                                                feeds:(flip ? s->dfn_f1[t] : s->dfn_f0[t])
                                     targetOperations:nil
                                    resultsDictionary:(flip ? s->dfn_r1[t] : s->dfn_r0[t])
                                  executionDescriptor:s->mps_b.ed_l0];
                }
            }
            bm_status st = bvs_wait_mps_cb(mcb);
            if (st != BM_OK) return st;
            float *vo = (float *)s->b0.contents;
            for (uint32_t t = 0u; t < Nt; t++) {
                const float *vt = (const float *)s->dfn_vbufs[t].contents;
                for (uint32_t b = 0u; b < B; b++) vo[(size_t)b * Nt + t] = vt[b];
            }
            return BM_OK;
        }
        if (s->kind == BVS_EIS) {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bvs_encode_mps_step(mcb, &s->mps_b, &s->mps_a0, cand);
            return bvs_wait_mps_cb(mcb);
        }
        if (s->kind == BVS_THERMAL3D) {
            const size_t N = (size_t)s->d0 * s->d1 * s->d2;
            const uint32_t nst = s->d3;
            // Even step count starts in (b0,b1) so result lands in (b0,b1); odd starts in (tmp0,tmp1)
            if ((nst & 1u) == 0u) {
                memcpy(s->b0.contents, s->in0.contents, N * 4u);
                memcpy(s->b1.contents, s->in1.contents, N * 16u);
            } else {
                memcpy(s->mps_tmp0.contents, s->in0.contents, N * 4u);
                memcpy(s->mps_tmp1.contents, s->in1.contents, N * 16u);
            }
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            int flip = (nst & 1u) ? 1 : 0;
            for (uint32_t step = 0u; step < nst; step++) {
                bvs_encode_mps_step(mcb, &s->mps_b, flip ? &s->mps_a1 : &s->mps_a0, cand);
                flip ^= 1;
            }
            return bvs_wait_mps_cb(mcb);
        }
        return BM_ERR_ARG;
    }

    switch (s->kind) {
    case BVS_SPME:
        if (cand == BC_VFORCE_10C) bvs_spme_base_vforce(s);
        else bvs_spme_base_gcd(s);
        return BM_OK;
    case BVS_DFN:
        bvs_dfn_base_cpu(s, cand == BC_VFORCE_10C);
        return BM_OK;
    case BVS_EIS:
        bvs_eis_base_cpu(s, cand == BC_VFORCE_10C);
        return BM_OK;
    case BVS_AGING:
        bvs_aging_base_cpu(s, cand == BC_VFORCE_10C);
        return BM_OK;
    case BVS_THERMAL3D:
        bvs_thermal3d_base_cpu(s, cand == BC_VDSP_10C);
        return BM_OK;
    case BVS_BMS_EKF:
        bvs_ekf_base_cpu(s, cand == BC_VFORCE_10C);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void bvs_corrupt_side(const bvs_state *s, int side)
{
    id<MTLBuffer> buf = (side == VS_OURS) ? s->o0 : s->b0;
    if (buf != nil) ((float *)buf.contents)[0] = NAN;
}

static int bvs_verify_side(const bvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (side == VS_OURS) ? (s->o1 ? (const float *)s->o1.contents : NULL)
                                        : (s->b1 ? (const float *)s->b1.contents : NULL);
    double e0 = 0.0, e1 = 0.0, tol = 1.0e-4;
    if (s->kind == BVS_SPME) {
        size_t n0 = (size_t)s->d0 * s->d1;
        e0 = bvs_rel_l2(p0, s->ref0, n0);
        e1 = bvs_rel_l2(p1, s->ref1, (size_t)s->d0 * 8u);
    } else if (s->kind == BVS_DFN) {
        size_t n0 = (size_t)s->d0 * s->d1;
        e0 = bvs_rel_l2(p0, s->ref0, n0);
        tol = 5.0e-4;
    } else if (s->kind == BVS_EIS) {
        size_t n0 = (size_t)s->d0 * s->d1;
        e0 = bvs_rel_l2(p0, s->ref0, n0);
        e1 = bvs_rel_l2(p1, s->ref1, n0);
    } else if (s->kind == BVS_AGING) {
        e0 = bvs_rel_l2(p0, s->ref0, (size_t)s->d0 * 8u);
    } else if (s->kind == BVS_THERMAL3D) {
        size_t n0 = (size_t)s->d0 * s->d1 * s->d2;
        e0 = bvs_rel_l2(p0, s->ref0, n0);
        e1 = bvs_rel_l2(p1, s->ref1, n0 * 4u);
    } else {
        size_t n0 = (size_t)s->d0 * s->d1;
        e0 = bvs_rel_l2(p0, s->ref0, n0);
        e1 = bvs_rel_l2(p1, s->ref1, (size_t)s->d0 * 12u);
    }
    double emax = e0 > e1 ? e0 : e1;
    int pass = isfinite(emax) && emax <= tol;
    snprintf(note, nsz, "rel_l2=%.2e", emax);
    return pass;
}

static bm_status bvs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    const bvs_state *s = (const bvs_state *)vp;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? bvs_run_ours_once(s)
                                         : bvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_battery_prepare
// ---------------------------------------------------------------------------

bm_status vs_battery_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid vs_battery request");
            return BM_ERR_ARG;
        }
        bm_status st = bvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        bvs_kind kind;
        int want_dims = 2;
        bm_battery_mode mode = BM_BATTERY_HETERO;
        if (strcmp(request->name, "battery.hetero.spme.f32") == 0) {
            kind = BVS_SPME; want_dims = 2; mode = BM_BATTERY_HETERO;
        } else if (strcmp(request->name, "gpu.battery.dfn.f32") == 0) {
            kind = BVS_DFN; want_dims = 2; mode = BM_BATTERY_GPU;
        } else if (strcmp(request->name, "battery.hetero.eis.f32") == 0) {
            kind = BVS_EIS; want_dims = 2; mode = BM_BATTERY_HETERO;
        } else if (strcmp(request->name, "battery.hetero.aging.f32") == 0) {
            kind = BVS_AGING; want_dims = 2; mode = BM_BATTERY_HETERO;
        } else if (strcmp(request->name, "gpu.battery.thermal3d.f32") == 0) {
            kind = BVS_THERMAL3D; want_dims = 4; mode = BM_BATTERY_GPU;
        } else if (strcmp(request->name, "battery.hetero.bms_ekf.f32") == 0) {
            kind = BVS_BMS_EKF; want_dims = 2; mode = BM_BATTERY_HETERO;
        } else {
            snprintf(message, message_size, "unknown battery vs case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimensions", request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of bounds", i);
                return BM_ERR_ARG;
            }
        }

        bvs_state *s = (bvs_state *)calloc(1u, sizeof(bvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = want_dims > 2 ? (uint32_t)request->dims[2] : 0u;
        s->d3 = want_dims > 3 ? (uint32_t)request->dims[3] : 0u;

        st = bm_gpu_battery_create((__bridge void *)g_bvs_dev,
                                   (__bridge void *)g_bvs_q, mode, &s->ctx,
                                   message, message_size);
        if (st != BM_OK) { bvs_release(s); return st; }

        bvs_cand cands[BVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == BVS_SPME) {
            uint32_t B = s->d0, Nt = s->d1;
            if (B > BM_BATTERY_SPME_MAX_BATCH || Nt > BM_BATTERY_SPME_MAX_STEPS) {
                snprintf(message, message_size, "spme dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bt = (uint64_t)B * Nt * 4ull, bc = (uint64_t)B * 16ull * 4ull, bs = (uint64_t)B * 8ull * 4ull;
            if (bt * 4ull + bc + bs * 3ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "spme exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->spme_p = bm_battery_spme_params_default(B, Nt, 1.0f);
            s->in0 = bvs_alloc_shared((size_t)bc);
            s->in1 = bvs_alloc_shared((size_t)bt);
            s->o0 = bvs_alloc_shared((size_t)bt); s->o1 = bvs_alloc_shared((size_t)bs);
            s->b0 = bvs_alloc_shared((size_t)bt); s->b1 = bvs_alloc_shared((size_t)bs);
            s->ref0 = (float *)malloc((size_t)bt); s->ref1 = (float *)malloc((size_t)bs);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory allocating spme buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_spme(B, Nt, (float *)s->in0.contents, (float *)s->in1.contents);
            // Independent standalone reference (zero libbaremetal calls)
            bvs_spme_base_gcd(s);
            memcpy(s->ref0, s->b0.contents, (size_t)bt);
            memcpy(s->ref1, s->b1.contents, (size_t)bs);
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bc + bt * 2ull + bs);
            flops = 850.0 * (double)B * Nt;
        } else if (kind == BVS_DFN) {
            uint32_t B = s->d0, Nt = s->d1;
            if (B > BM_BATTERY_DFN_MAX_BATCH || Nt > BM_BATTERY_DFN_MAX_STEPS) {
                snprintf(message, message_size, "dfn dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bt = (uint64_t)B * Nt * 4ull, bc = (uint64_t)B * 16ull * 4ull, bs = (uint64_t)B * 8ull * 4ull;
            if (bt * 4ull + bc + bs * 3ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "dfn exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->dfn_p = bm_battery_dfn_params_default(B, Nt, 1.0f);
            s->in0 = bvs_alloc_shared((size_t)bc);
            s->in1 = bvs_alloc_shared((size_t)bt);
            s->o0 = bvs_alloc_shared((size_t)bt); s->o1 = bvs_alloc_shared((size_t)bs);
            s->b0 = bvs_alloc_shared((size_t)bt); s->b1 = bvs_alloc_shared((size_t)bs);
            s->ref0 = (float *)malloc((size_t)bt); s->ref1 = (float *)malloc((size_t)bs);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory allocating dfn buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_spme(B, Nt, (float *)s->in0.contents, (float *)s->in1.contents);
            bvs_dfn_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bt);
            memcpy(s->ref1, s->b1.contents, (size_t)bs);
            if (bvs_build_mps_dfn(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bc + bt * 2ull + bs);
            flops = 28000.0 * (double)B * Nt;
        } else if (kind == BVS_EIS) {
            uint32_t B = s->d0, Nf = s->d1;
            if (B > BM_BATTERY_EIS_MAX_BATCH || Nf > BM_BATTERY_EIS_MAX_FREQS) {
                snprintf(message, message_size, "eis dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bz = (uint64_t)B * Nf * 4ull, bc = (uint64_t)B * 8ull * 4ull;
            if (bz * 6ull + bc * 4ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "eis exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->eis_p = bm_battery_eis_params_default(B, Nf, BM_BATTERY_EIS_P2D_SPHERICAL);
            s->in0 = bvs_alloc_shared((size_t)bc);
            s->in1 = bvs_alloc_shared((size_t)Nf * 4u);
            s->o0 = bvs_alloc_shared((size_t)bz); s->o1 = bvs_alloc_shared((size_t)bz);
            s->o2 = bvs_alloc_shared((size_t)bc);
            s->b0 = bvs_alloc_shared((size_t)bz); s->b1 = bvs_alloc_shared((size_t)bz);
            s->b2 = bvs_alloc_shared((size_t)bc);
            s->ref0 = (float *)malloc((size_t)bz); s->ref1 = (float *)malloc((size_t)bz);
            s->ws_stride = (size_t)Nf * 8u * 4u + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory allocating eis buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_eis(B, Nf, (float *)s->in0.contents, (float *)s->in1.contents);
            bvs_eis_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bz);
            memcpy(s->ref1, s->b1.contents, (size_t)bz);
            if (bvs_build_mps_eis(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bc * 2ull + bz * 2ull + (uint64_t)Nf * 4ull);
            flops = 140.0 * (double)B * Nf;
        } else if (kind == BVS_AGING) {
            uint32_t B = s->d0, Nc = s->d1;
            if (B > BM_BATTERY_AGING_MAX_BATCH || Nc > BM_BATTERY_AGING_MAX_CYCLES) {
                snprintf(message, message_size, "aging dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bi = (uint64_t)B * 12ull * 4ull, bo = (uint64_t)B * 8ull * 4ull;
            if (bi + bo * 3ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "aging exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->aging_p = bm_battery_aging_params_default(B, Nc);
            s->in0 = bvs_alloc_shared((size_t)bi);
            s->o0 = bvs_alloc_shared((size_t)bo);
            s->b0 = bvs_alloc_shared((size_t)bo);
            s->ref0 = (float *)malloc((size_t)bo);
            if (!s->in0 || !s->o0 || !s->b0 || !s->ref0) {
                snprintf(message, message_size, "out of memory allocating aging buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_aging(B, (float *)s->in0.contents);
            bvs_aging_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bo);
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bi + bo);
            flops = 45.0 * (double)B * Nc;
        } else if (kind == BVS_THERMAL3D) {
            uint32_t nx = s->d0, ny = s->d1, nz = s->d2, nst = s->d3;
            uint64_t n = (uint64_t)nx * ny * nz;
            if (nx < 4u || nx > 256u || ny < 4u || ny > 256u || nz < 4u || nz > 256u ||
                n > BM_BATTERY_THERMAL_MAX_CELLS || nst > BM_BATTERY_THERMAL_MAX_STEPS) {
                snprintf(message, message_size, "thermal3d dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bn = n * 4ull, bn4 = n * 16ull;
            if (bn * 6ull + bn4 * 6ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "thermal3d exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->th3d_p = bm_battery_thermal3d_params_default(nx, ny, nz, nst, 0.5f);
            s->in0 = bvs_alloc_shared((size_t)bn);
            s->in1 = bvs_alloc_shared((size_t)bn4);
            s->in2 = bvs_alloc_shared((size_t)bn4);
            s->o0 = bvs_alloc_shared((size_t)bn);
            s->o1 = bvs_alloc_shared((size_t)bn4);
            s->o2 = bvs_alloc_shared(32u);
            s->b0 = bvs_alloc_shared((size_t)bn);
            s->b1 = bvs_alloc_shared((size_t)bn4);
            s->mps_tmp0 = bvs_alloc_shared((size_t)bn);
            s->mps_tmp1 = bvs_alloc_shared((size_t)bn4);
            s->ref0 = (float *)malloc((size_t)bn);
            s->ref1 = (float *)malloc((size_t)bn4);
            s->ws_base = malloc((size_t)bn);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->mps_tmp0 || !s->mps_tmp1 ||
                !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory allocating thermal3d buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_thermal3d(nx, ny, nz, (float *)s->in0.contents,
                              (float *)s->in1.contents, (float *)s->in2.contents);
            bvs_thermal3d_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bn);
            memcpy(s->ref1, s->b1.contents, (size_t)bn4);
            if (bvs_build_mps_thermal3d(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VDSP_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)((bn * 2ull + bn4 * 3ull) * (uint64_t)nst);
            flops = 120.0 * (double)n * (double)nst;
        } else {
            // BVS_BMS_EKF
            uint32_t B = s->d0, Nt = s->d1;
            if (B > BM_BATTERY_EKF_MAX_BATCH || Nt > BM_BATTERY_EKF_MAX_STEPS) {
                snprintf(message, message_size, "bms_ekf dims out of bounds");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bt = (uint64_t)B * Nt * 4ull, b12 = (uint64_t)B * 12ull * 4ull;
            if (bt * 5ull + b12 * 4ull > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bms_ekf exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->ekf_p = bm_battery_bms_ekf_params_default(B, Nt, 1.0f);
            s->ekf_p.r0_adapt_rate = 1.0e-3f;
            s->ekf_p.soh_adapt_rate = 1.0e-4f;
            s->in0 = bvs_alloc_shared((size_t)B * 12u);
            s->in1 = bvs_alloc_shared((size_t)B * 24u);
            s->in2 = bvs_alloc_shared((size_t)b12);
            s->in3 = bvs_alloc_shared((size_t)bt);
            s->in4 = bvs_alloc_shared((size_t)bt);
            s->o0 = bvs_alloc_shared((size_t)bt); s->o1 = bvs_alloc_shared((size_t)b12);
            s->b0 = bvs_alloc_shared((size_t)bt); s->b1 = bvs_alloc_shared((size_t)b12);
            s->ref0 = (float *)malloc((size_t)bt); s->ref1 = (float *)malloc((size_t)b12);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 ||
                !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory allocating bms_ekf buffers");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            bvs_gen_ekf(B, Nt, (float *)s->in0.contents, (float *)s->in1.contents,
                        (float *)s->in2.contents, (float *)s->in3.contents,
                        (float *)s->in4.contents);
            bvs_ekf_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)bt);
            memcpy(s->ref1, s->b1.contents, (size_t)b12);
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bt * 3ull + b12 * 2ull);
            flops = 240.0 * (double)B * Nt;
        }

        // Run ours once, apply --corrupt ours if requested, verify against standalone ref
        st = bvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            bvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) bvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = bvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            bvs_cand c = cands[ci];
            bm_status cs = bvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && bvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", bvs_cand_name(c), cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < BVS_TRIAL_WARM_NS) {
                    if (bvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[BVS_TRIAL_SAMPLES];
                for (int r = 0; r < BVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = bvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, BVS_TRIAL_SAMPLES, sizeof(double), bvs_cmp_double);
                    med = ts[BVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", bvs_cand_name(c), med);
                double sh = bvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", bvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size,
                     "all base candidates failed verification (trials: %s, last: %s)",
                     trials_buf, last_fail);
            bvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = bvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { bvs_release(s); return st; }
        if (request->corrupt == VS_BASE) bvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = bvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)bvs_run_ours_once(s);

        pair->state = s;
        pair->sample = bvs_sample;
        pair->release = bvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 bvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
