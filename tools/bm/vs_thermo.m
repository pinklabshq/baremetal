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
#include <baremetal/thermo.h>
#include <baremetal/timing.h>

#define THVS_CPU_THREADS 10u
#define THVS_TRIAL_SAMPLES 3
#define THVS_TRIAL_WARM_NS 15000000ull
#define THVS_SPIN_TIMEOUT_NS 60000000000ull
#define THVS_MAX_CANDS 8
#define THVS_MAX_RAM_BYTES (6ull << 30)

#define THVS_RU 8.31446261815324
#define THVS_PREF 101325.0
#define THVS_SIGMA 5.670374419e-8
#define THVS_C_MU 8.44107268023071e-5
#define THVS_C_D 8.42281353683416e-4
#define THVS_SQRT2 1.4142135623730950488

typedef enum thvs_kind {
    THVS_VLE = 0,
    THVS_CHEM = 1,
    THVS_REACTOR = 2,
    THVS_TRANSPORT = 3,
    THVS_GIBBS = 4,
    THVS_RADIOSITY = 5,
} thvs_kind;

typedef enum thvs_cand {
    THC_GCD_10C = 0,
    THC_VFORCE_10C = 1,
    THC_LAPACK_10C = 2,
    THC_MPSG_EX_L1 = 3,
    THC_MPSG_EX_L0 = 4,
    THC_MPSG_L1 = 5,
    THC_MPSG_L0 = 6,
} thvs_cand;

static id<MTLDevice> g_thvs_dev;
static id<MTLCommandQueue> g_thvs_q;
static id<MTLSharedEvent> g_thvs_ev;
static uint64_t g_thvs_sig;

static bm_status thvs_open_metal(char *message, size_t message_size)
{
    if (g_thvs_dev != nil) return BM_OK;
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
    g_thvs_dev = dev;
    g_thvs_q = q;
    g_thvs_ev = ev;
    return BM_OK;
}

// Short candidate names (all <= 10 chars) keep pair->trials[192] untruncated.
static const char *thvs_cand_name(thvs_cand c)
{
    switch (c) {
    case THC_GCD_10C: return "gcd.10c";
    case THC_VFORCE_10C: return "vforce.10c";
    case THC_LAPACK_10C: return "lapack.10c";
    case THC_MPSG_EX_L1: return "exL1.ev";
    case THC_MPSG_EX_L0: return "exL0.ev";
    case THC_MPSG_L1: return "L1.ev";
    case THC_MPSG_L0: return "L0.ev";
    }
    return "unknown";
}

static inline uint64_t thvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double thvs_u01(uint64_t *st)
{
    return (double)(thvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int thvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double thvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> thvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_thvs_dev newBufferWithLength:sz
                                   options:MTLResourceStorageModeShared];
}

static inline bm_thermo_buf thvs_buf(id<MTLBuffer> b)
{
    return (bm_thermo_buf){(__bridge void *)b, 0u};
}

static inline bm_thermo_buf thvs_null_buf(void)
{
    return (bm_thermo_buf){NULL, 0u};
}

static bm_status thvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_thvs_sig;
    [mcb encodeSignalEvent:g_thvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_thvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > THVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

typedef struct thvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} thvs_mps_bundle;

typedef struct thvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} thvs_mps_args;

static void thvs_mps_bundle_clear(thvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void thvs_mps_args_clear(thvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int thvs_bundle_compile(thvs_mps_bundle *b, MPSGraph *g,
                               NSArray<MPSGraphTensor *> *feeds,
                               NSArray<MPSGraphShapedType *> *feed_types,
                               NSArray<MPSGraphTensor *> *targets)
{
    thvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_thvs_dev];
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
        thvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        thvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int thvs_args_bind(thvs_mps_args *a, const thvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *feed_td,
                          NSArray<MPSGraphTensorData *> *target_td)
{
    thvs_mps_args_clear(a);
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
    NSMutableArray<MPSGraphTensorData *> *i1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *i0 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o0 = [NSMutableArray new];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i0 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o0 addObject:td];
    }
    a->ex_l1_in = i1;
    a->ex_l1_out = o1;
    a->ex_l0_in = i0;
    a->ex_l0_out = o0;
    return 1;
}

static void thvs_encode_bundle(MPSCommandBuffer *mcb, const thvs_mps_bundle *b,
                               const thvs_mps_args *a, thvs_cand c)
{
    if (c == THC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == THC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == THC_MPSG_EX_L1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    }
}

// ---------------------------------------------------------------------------
// Benchmark State Container & Clean ARC/Heap Teardown
// ---------------------------------------------------------------------------

typedef struct thvs_state {
    thvs_kind kind;
    thvs_cand base_cand;
    bm_gpu_thermo *ctx;

    bm_thermo_vle_params vle_p;
    bm_thermo_chem_params chem_p;
    bm_thermo_reactor_params react_p;
    bm_thermo_transport_params trans_p;
    bm_thermo_gibbs_params gibbs_p;
    bm_thermo_rad_params rad_p;

    // Ours buffers (up to 12 inputs + 6 outputs)
    id<MTLBuffer> in_b[12];
    id<MTLBuffer> out_b[6];

    // Independent Base buffers (disjoint from Ours)
    id<MTLBuffer> bin_b[12];
    id<MTLBuffer> bout_b[6];

    // Pre-allocated zero-malloc CPU scratch for GCD / Accelerate baselines
    void *base_ws;
    size_t base_ws_bytes;

    // MPSGraph state (Cases 2, 4, 6)
    int has_mps;
    thvs_mps_bundle mps_b;
    thvs_mps_args mps_a;
    id<MTLBuffer> mps_extra[6];
} thvs_state;

static void thvs_state_free(void *v)
{
    thvs_state *st = (thvs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_thermo_free(st->ctx);
        free(st->base_ws);
        thvs_mps_args_clear(&st->mps_a);
        thvs_mps_bundle_clear(&st->mps_b);
        for (int i = 0; i < 6; i++) st->mps_extra[i] = nil;
        for (int i = 0; i < 12; i++) {
            st->in_b[i] = nil;
            st->bin_b[i] = nil;
        }
        for (int i = 0; i < 6; i++) {
            st->out_b[i] = nil;
            st->bout_b[i] = nil;
        }
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Physical Fixtures (Realistic Multi-Component Mixtures, GRI-Mech, Enclosures)
// ---------------------------------------------------------------------------

static void thvs_fill_nasa7_species(uint32_t K, float *nasa7, float *mw)
{
    // 9 real GRI-Mech 3.0 species (H2, O2, H2O, OH, H, O, HO2, H2O2, N2)
    // plus realistic hydrocarbon/CO/CO2/CH4/NO/Ar extensions up to K=32.
    static const float base_mw[9] = {
        0.00201588f, 0.0319988f, 0.01801528f, 0.01700734f, 0.00100794f,
        0.0159994f,  0.0330067f, 0.03401468f, 0.0280134f,
    };
    static const float base_n7[9][15] = {
        {1000.0f, 2.34433112f, 7.98052075e-3f, -1.94781510e-5f, 2.01572094e-8f,
         -7.37611761e-12f, -917.935173f, 0.683010238f, 3.33727920f,
         -4.94024731e-5f, 4.99456778e-7f, -1.79566394e-10f, 2.00255376e-14f,
         -950.158922f, -3.20502331f},
        {1000.0f, 3.78245636f, -2.99673416e-3f, 9.84730201e-6f, -9.68129509e-9f,
         3.24372837e-12f, -1063.94356f, 3.65767573f, 3.28253784f,
         1.48308754e-3f, -7.57966669e-7f, 2.09470555e-10f, -2.16717794e-14f,
         -1088.45772f, 5.45323129f},
        {1000.0f, 4.19864056f, -2.03643410e-3f, 6.52040211e-6f, -5.48797062e-9f,
         1.77197817e-12f, -30293.7267f, -0.849032208f, 3.03399249f,
         2.17691804e-3f, -1.64072518e-7f, -9.70419870e-11f, 1.68200992e-14f,
         -30004.2971f, 4.96677010f},
        {1000.0f, 3.99201543f, -2.40131752e-3f, 4.61793841e-6f, -3.88113333e-9f,
         1.36411470e-12f, 3615.08056f, -0.103925458f, 3.09288767f,
         5.48429716e-4f, 1.26505228e-7f, -8.79461556e-11f, 1.17412376e-14f,
         3858.65700f, 4.47669610f},
        {1000.0f, 2.5f, 0.0f, 0.0f, 0.0f, 0.0f, 25473.6599f, -0.446682853f,
         2.5f, 0.0f, 0.0f, 0.0f, 0.0f, 25473.6599f, -0.446682853f},
        {1000.0f, 3.16826710f, -3.27931884e-3f, 6.64306396e-6f, -6.12806624e-9f,
         2.11265971e-12f, 29122.2592f, 2.05193346f, 2.56942078f,
         -8.59741137e-5f, 4.19484589e-8f, -1.00177799e-11f, 1.22833691e-15f,
         29217.5791f, 4.78433864f},
        {1000.0f, 4.30179801f, -4.74912051e-3f, 2.11582891e-5f, -2.42763894e-8f,
         9.29225124e-12f, 294.808040f, 3.71666245f, 4.01721090f,
         2.23982013e-3f, -6.33658150e-7f, 1.14246370e-10f, -1.07908535e-14f,
         111.856713f, 3.78510215f},
        {1000.0f, 4.27611269f, -5.42822417e-4f, 1.67335701e-5f, -2.15770813e-8f,
         8.62454363e-12f, -17702.5821f, 3.43505074f, 4.16500285f,
         4.90831694e-3f, -1.90139225e-6f, 3.71185986e-10f, -2.87908305e-14f,
         -17861.7877f, 2.91615662f},
        {1000.0f, 3.29867700f, 1.40824040e-3f, -3.96322200e-6f, 5.64151500e-9f,
         -2.44485400e-12f, -1020.89990f, 3.95037200f, 2.92664000f,
         1.48797680e-3f, -5.68476000e-7f, 1.00970380e-10f, -6.75335100e-15f,
         -922.797700f, 5.98052800f},
    };
    for (uint32_t k = 0u; k < K; k++) {
        uint32_t src = k < 9u ? k : (k % 9u);
        memcpy(nasa7 + (size_t)k * 15u, base_n7[src], 15u * sizeof(float));
        mw[k] = base_mw[src];
        if (k >= 9u) {
            // Moderate enthalpy/entropy offset keeping extended species within NASA-7 validity
            float sh = -80.0f * (float)(k - 8u);
            nasa7[k * 15u + 6u] += sh;
            nasa7[k * 15u + 13u] += sh;
            nasa7[k * 15u + 7u] += 0.08f * (float)(k - 8u);
            nasa7[k * 15u + 14u] += 0.08f * (float)(k - 8u);
        }
    }
}

static void thvs_fill_mech(uint32_t K, uint32_t R, float *nasa7, float *mw,
                           float *nu_fwd, float *nu_rev, float *arrh,
                           uint32_t *rtype, float *tb_eff, float *arrh_low,
                           float *troe, uint64_t *rng)
{
    thvs_fill_nasa7_species(K, nasa7, mw);
    memset(nu_fwd, 0, (size_t)R * K * sizeof(float));
    memset(nu_rev, 0, (size_t)R * K * sizeof(float));
    memset(arrh, 0, (size_t)R * 3u * sizeof(float));
    memset(rtype, 0, (size_t)R * sizeof(uint32_t));
    for (size_t i = 0u; i < (size_t)R * K; i++) tb_eff[i] = 1.0f;
    memset(arrh_low, 0, (size_t)R * 3u * sizeof(float));
    memset(troe, 0, (size_t)R * 4u * sizeof(float));

    // Seed real H2/O2 elementary, three-body, and Troe reactions for r < 10
    if (K >= 8u) {
        const uint32_t rbase = R < 10u ? R : 10u;
        const int f0[10] = {4, 5, 3, 3, 4, 4, 4, 4, 6, 3};
        const int f1[10] = {1, 0, 0, 3, 3, 1, 6, 6, 6, 3};
        const int p0[10] = {5, 4, 4, 5, 2, 6, 3, 1, 1, 7};
        const int p1[10] = {3, 3, 2, 2, -1, -1, 3, 0, 7, -1};
        const float A[10] = {2.65e9f, 3.87e-2f, 2.16e2f, 3.57e-2f, 2.2e9f,
                             2.8e6f,  8.4e6f,   4.48e6f, 1.3e5f,   7.4e6f};
        const float bb[10] = {-0.67f, 2.7f, 1.51f, 2.4f, -2.0f,
                              -0.86f, 0.0f, 0.0f,  0.0f, -0.37f};
        const float Ta[10] = {8576.0f, 3150.0f, 1726.0f, -1062.0f, 0.0f,
                              0.0f,    320.0f,  538.0f,  -820.0f,  0.0f};
        for (uint32_t r = 0u; r < rbase; r++) {
            nu_fwd[r * K + (uint32_t)f0[r]] += 1.0f;
            nu_fwd[r * K + (uint32_t)f1[r]] += 1.0f;
            nu_rev[r * K + (uint32_t)p0[r]] += 1.0f;
            if (p1[r] >= 0) nu_rev[r * K + (uint32_t)p1[r]] += 1.0f;
            arrh[r * 3u + 0u] = A[r];
            arrh[r * 3u + 1u] = bb[r];
            arrh[r * 3u + 2u] = Ta[r];
            if (r == 4u || r == 5u) {
                rtype[r] = BM_THERMO_RXN_THREE_BODY;
                tb_eff[r * K + 2u] = 6.0f;
                tb_eff[r * K + 0u] = 2.0f;
            } else if (r == 9u) {
                rtype[r] = BM_THERMO_RXN_TROE;
                arrh_low[r * 3u + 0u] = 2.3e6f;
                arrh_low[r * 3u + 1u] = -0.9f;
                arrh_low[r * 3u + 2u] = -855.0f;
                troe[r * 4u + 0u] = 0.7346f;
                troe[r * 4u + 1u] = 94.0f;
                troe[r * 4u + 2u] = 1756.0f;
                troe[r * 4u + 3u] = 5182.0f;
                tb_eff[r * K + 2u] = 6.0f;
            }
        }
    }
    // Fill remaining reactions with mass-conserving exchange/isomer channels
    const uint32_t rstart = (K >= 8u) ? (R < 10u ? R : 10u) : 0u;
    for (uint32_t r = rstart; r < R; r++) {
        uint32_t a = r % K;
        uint32_t b = (a + 1u + (r / K)) % K;
        if (b == a) b = (a + 1u) % K;
        uint32_t c = (a + 9u < K) ? (a + 9u) : a;
        uint32_t d = (b + 9u < K) ? (b + 9u) : b;
        if (c == a && d == b) {
            // Simple reversible mass-balanced channel using same-MW pairs or H2/O2 subset
            if (K >= 6u) {
                uint32_t mode = r % 3u;
                if (mode == 0u) {
                    nu_fwd[r * K + 4u] = 1.0f; nu_fwd[r * K + 1u] = 1.0f;
                    nu_rev[r * K + 5u] = 1.0f; nu_rev[r * K + 3u] = 1.0f;
                } else if (mode == 1u) {
                    nu_fwd[r * K + 5u] = 1.0f; nu_fwd[r * K + 0u] = 1.0f;
                    nu_rev[r * K + 4u] = 1.0f; nu_rev[r * K + 3u] = 1.0f;
                } else {
                    nu_fwd[r * K + 3u] = 1.0f; nu_fwd[r * K + 0u] = 1.0f;
                    nu_rev[r * K + 4u] = 1.0f; nu_rev[r * K + 2u] = 1.0f;
                }
            } else {
                nu_fwd[r * K + a] = 1.0f;
                nu_rev[r * K + b] = 1.0f;
            }
        } else {
            // mw[c] == mw[a] and mw[d] == mw[b] => exact mass conservation!
            nu_fwd[r * K + a] += 1.0f;
            nu_fwd[r * K + b] += 1.0f;
            nu_rev[r * K + c] += 1.0f;
            nu_rev[r * K + d] += 1.0f;
        }
        arrh[r * 3u + 0u] = (float)(2e3 * (0.5 + thvs_u01(rng)));
        arrh[r * 3u + 1u] = (float)(-0.2 + 0.4 * thvs_u01(rng));
        arrh[r * 3u + 2u] = (float)(2000.0 + 4000.0 * thvs_u01(rng));
        if (r % 7u == 3u) {
            rtype[r] = BM_THERMO_RXN_THREE_BODY;
            tb_eff[r * K + 0u] = 2.5f;
        } else if (r % 11u == 5u) {
            rtype[r] = BM_THERMO_RXN_TROE;
            arrh_low[r * 3u + 0u] = arrh[r * 3u + 0u] * 10.0f;
            arrh_low[r * 3u + 1u] = -0.5f;
            arrh_low[r * 3u + 2u] = 500.0f;
            troe[r * 4u + 0u] = 0.65f;
            troe[r * 4u + 1u] = 120.0f;
            troe[r * 4u + 2u] = 1800.0f;
            troe[r * 4u + 3u] = 4500.0f;
        }
    }
}

static void thvs_fill_closed_vf(uint32_t N, const float *area, float *F,
                                uint64_t *st)
{
    double *W = (double *)calloc((size_t)N * N, sizeof(double));
    double *d = (double *)malloc((size_t)N * sizeof(double));
    for (uint32_t i = 0u; i < N; i++) {
        d[i] = 1.0;
        for (uint32_t j = i + 1u; j < N; j++) {
            double v = 0.2 + 0.8 * thvs_u01(st);
            W[(size_t)i * N + j] = v * sqrt((double)area[i] * (double)area[j]);
            W[(size_t)j * N + i] = W[(size_t)i * N + j];
        }
    }
    for (int it = 0; it < 60; it++) {
        for (uint32_t i = 0u; i < N; i++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < N; j++) s += W[(size_t)i * N + j] * d[j];
            if (s > 0.0) d[i] = sqrt(d[i] * ((0.9 * (double)area[i]) / s));
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        double rs = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            double f = (d[i] * W[(size_t)i * N + j] * d[j]) / (double)area[i];
            F[(size_t)i * N + j] = (float)f;
            rs += f;
        }
        double rem = 1.0 - rs;
        F[(size_t)i * N + i] = (float)(rem > 0.0 ? rem : 0.0);
    }
    free(d);
    free(W);
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Peng-Robinson VLE Flash (10c GCD + vForce & 10c GCD)
// ---------------------------------------------------------------------------

static inline double thvs_pr_cubic(double A, double B, int want_max)
{
    const double c2 = -(1.0 - B);
    const double c1 = A - 3.0 * B * B - 2.0 * B;
    const double c0 = -(A * B - B * B - B * B * B);
    double p = c1 - (c2 * c2) / 3.0;
    double q = (2.0 * c2 * c2 * c2) / 27.0 - (c2 * c1) / 3.0 + c0;
    double disc = 0.25 * q * q + (p * p * p) / 27.0;
    double r[3];
    int nr = 0;
    if (disc >= 0.0) {
        double sd = sqrt(disc);
        r[nr++] = cbrt(-0.5 * q + sd) + cbrt(-0.5 * q - sd) - c2 / 3.0;
    } else {
        double rho = sqrt(fmax(-p / 3.0, 1e-30));
        double arg = -0.5 * q / (rho * rho * rho);
        if (arg < -1.0) arg = -1.0;
        if (arg > 1.0) arg = 1.0;
        double th = acos(arg) / 3.0;
        for (int m = 0; m < 3; m++) {
            r[nr++] = 2.0 * rho * cos(th - (2.0 * M_PI * (double)m) / 3.0) - c2 / 3.0;
        }
    }
    double best = B + 1e-6, best_g = 1e300;
    int found = 0;
    for (int m = 0; m < nr; m++) {
        if (r[m] <= B + 1e-12) continue;
        double zk = r[m];
        for (int it = 0; it < 3; it++) {
            double f = ((zk + c2) * zk + c1) * zk + c0;
            double df = (3.0 * zk + 2.0 * c2) * zk + c1;
            if (fabs(df) > 1e-30) {
                double nxt = zk - f / df;
                if (nxt > B + 1e-12) zk = nxt;
            }
        }
        if (zk <= B + 1e-14) continue;
        double num = zk + (1.0 + THVS_SQRT2) * B;
        double den = zk + (1.0 - THVS_SQRT2) * B;
        double lg = (B > 1e-15 && num > 0.0 && den > 0.0)
                        ? (log(num / den) / (2.0 * THVS_SQRT2 * B))
                        : 0.0;
        double gk = (zk - 1.0) - log(fmax(zk - B, 1e-30)) - A * lg;
        if (!found || gk < best_g - 1e-12 ||
            (fabs(gk - best_g) <= 1e-12 &&
             (want_max ? (zk > best) : (zk < best)))) {
            best_g = gk;
            best = zk;
            found = 1;
        }
    }
    return best;
}

static void thvs_vle_fug(uint32_t C, const double *comp, const double *sqA,
                         const double *Bi, const float *kij, int is_vap,
                         double *Z_out, double *ln_phi)
{
    double A = 0.0, B = 0.0, Am[32];
    for (uint32_t i = 0u; i < C; i++) {
        B += comp[i] * Bi[i];
        double si = 0.0;
        for (uint32_t j = 0u; j < C; j++) {
            double k = kij != NULL ? (double)kij[i * C + j] : 0.0;
            si += comp[j] * (1.0 - k) * sqA[i] * sqA[j];
        }
        Am[i] = si;
        A += comp[i] * si;
    }
    double Z = thvs_pr_cubic(A, B, is_vap);
    *Z_out = Z;
    double lzb = log(fmax(Z - B, 1e-30));
    double num = Z + (1.0 + THVS_SQRT2) * B;
    double den = Z + (1.0 - THVS_SQRT2) * B;
    double lg = (B > 1e-15 && num > 0.0 && den > 0.0)
                    ? (log(num / den) / (2.0 * THVS_SQRT2 * B))
                    : 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        double br = (B > 1e-15) ? (Bi[i] / B) : 0.0;
        double ar = (A > 1e-30) ? (2.0 * Am[i] / A - br) : 0.0;
        ln_phi[i] = br * (Z - 1.0) - lzb - A * ar * lg;
    }
}

static int thvs_vle_tpd(uint32_t C, const double *z, const double *ln_fz,
                        const double *sqA, const double *Bi, const float *kij,
                        const double *K, int trial_vap, double *K_out)
{
    double W[32], x[32], lpw[32];
    double sumW = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        W[i] = trial_vap ? (z[i] * K[i]) : (z[i] / K[i]);
        sumW += W[i];
    }
    if (!(sumW > 1e-30)) return 0;
    for (int it = 0; it < 28; it++) {
        double invS = 1.0 / sumW;
        for (uint32_t i = 0u; i < C; i++) x[i] = W[i] * invS;
        double Z = 1.0;
        thvs_vle_fug(C, x, sqA, Bi, kij, trial_vap, &Z, lpw);
        double newS = 0.0, triv = 0.0, res = 0.0;
        double lnS = log(sumW);
        for (uint32_t i = 0u; i < C; i++) {
            if (z[i] <= 0.0) { W[i] = 0.0; continue; }
            double lnw = ln_fz[i] - lpw[i];
            if (lnw > 40.0) lnw = 40.0;
            if (lnw < -40.0) lnw = -40.0;
            double r = fabs(log(x[i] > 1e-30 ? x[i] : 1e-30) + lpw[i] - ln_fz[i] + lnS);
            if (r > res) res = r;
            double d = log((W[i] > 1e-30 ? W[i] : 1e-30) / z[i]);
            triv += d * d;
            W[i] = exp(lnw);
            newS += W[i];
        }
        sumW = newS;
        if (!(sumW > 1e-30)) return 0;
        if (triv < 1e-7 && it >= 3) return 0;
        if (sumW > 1.0 + 1e-5 && (res < 1e-4 || it >= 6)) {
            double invN = 1.0 / sumW;
            for (uint32_t i = 0u; i < C; i++) {
                double xi = W[i] * invN;
                double r = (z[i] > 1e-30 && xi > 1e-30) ? (trial_vap ? (xi / z[i]) : (z[i] / xi)) : K[i];
                K_out[i] = fmin(fmax(r, 1e-12), 1e12);
            }
            return 1;
        }
        if (res < 1e-6) break;
    }
    if (sumW > 1.0 + 1e-5) {
        double invN = 1.0 / sumW;
        for (uint32_t i = 0u; i < C; i++) {
            double xi = W[i] * invN;
            double r = (z[i] > 1e-30 && xi > 1e-30) ? (trial_vap ? (xi / z[i]) : (z[i] / xi)) : K[i];
            K_out[i] = fmin(fmax(r, 1e-12), 1e12);
        }
        return 1;
    }
    return 0;
}

static void thvs_vle_base_run(thvs_state *st, int use_vforce)
{
    const uint32_t B = st->vle_p.batch, C = st->vle_p.n_comp;
    const uint32_t max_it = st->vle_p.max_iters;
    const double tol = (double)st->vle_p.tol;
    const float *tc = (const float *)st->bin_b[0].contents;
    const float *pc = (const float *)st->bin_b[1].contents;
    const float *om = (const float *)st->bin_b[2].contents;
    const float *kij = (const float *)st->bin_b[3].contents;
    const float *temp = (const float *)st->bin_b[4].contents;
    const float *pres = (const float *)st->bin_b[5].contents;
    const float *zf = (const float *)st->bin_b[6].contents;
    float *beta_o = (float *)st->bout_b[0].contents;
    float *x_o = (float *)st->bout_b[1].contents;
    float *y_o = (float *)st->bout_b[2].contents;
    const uint32_t nthr = THVS_CPU_THREADS;
    float *ws_all = (float *)st->base_ws;
    const size_t thr_stride = 128u; // per-thread vForce chunk scratch

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       float *vf_in = ws_all + tid * thr_stride;
                       float *vf_out = vf_in + 64u;
                       double kap[32];
                       for (uint32_t i = 0u; i < C; i++) {
                           double w = (double)om[i];
                           kap[i] = 0.37464 + 1.54226 * w - 0.26992 * w * w;
                       }
                       for (uint32_t b = b0; b < b1; b++) {
                           double T = (double)temp[b], P = (double)pres[b];
                           double z[32], sqA[32], Bi[32], K[32], x[32], y[32];
                           double lpL[32], lpV[32];
                           double zs = 0.0;
                           for (uint32_t i = 0u; i < C; i++) {
                               z[i] = (double)zf[(size_t)b * C + i];
                               zs += z[i];
                           }
                           for (uint32_t i = 0u; i < C; i++) z[i] /= zs;
                           if (use_vforce) {
                               int nC = (int)C;
                               for (uint32_t i = 0u; i < C; i++) {
                                   vf_in[i] = (float)(T / (double)tc[i]);
                               }
                               vvsqrtf(vf_out, vf_in, &nC);
                               for (uint32_t i = 0u; i < C; i++) {
                                   double Tr = (double)vf_in[i];
                                   double Pr = P / (double)pc[i];
                                   double rt = 1.0 + kap[i] * (1.0 - (double)vf_out[i]);
                                   sqA[i] = sqrt(0.4572355289213822 * Pr / (Tr * Tr)) * fabs(rt);
                                   Bi[i] = 0.07779607390388846 * Pr / Tr;
                                   vf_in[i] = (float)(5.373 * (1.0 + (double)om[i]) * (1.0 - 1.0 / Tr));
                               }
                               vvexpf(vf_out, vf_in, &nC);
                               for (uint32_t i = 0u; i < C; i++) {
                                   K[i] = ((double)pc[i] / P) * (double)vf_out[i];
                                   if (K[i] < 1e-12) K[i] = 1e-12;
                                   if (K[i] > 1e12) K[i] = 1e12;
                               }
                           } else {
                               for (uint32_t i = 0u; i < C; i++) {
                                   double Tr = T / (double)tc[i], Pr = P / (double)pc[i];
                                   double rt = 1.0 + kap[i] * (1.0 - sqrt(Tr));
                                   sqA[i] = sqrt(0.4572355289213822 * Pr / (Tr * Tr)) * fabs(rt);
                                   Bi[i] = 0.07779607390388846 * Pr / Tr;
                                   double wk = (1.0 / Pr) * exp(5.373 * (1.0 + (double)om[i]) * (1.0 - 1.0 / Tr));
                                   K[i] = fmin(fmax(wk, 1e-12), 1e12);
                               }
                           }
                           double Zz = 1.0, lpz[32], ln_fz[32], Kt[32];
                           thvs_vle_fug(C, z, sqA, Bi, kij, 0, &Zz, lpz);
                           double g0_w = 0.0, g1_w = 0.0;
                           for (uint32_t i = 0u; i < C; i++) {
                               ln_fz[i] = (z[i] > 0.0) ? (log(z[i]) + lpz[i]) : -1e30;
                               g0_w += z[i] * (K[i] - 1.0);
                               g1_w += z[i] * (1.0 - 1.0 / K[i]);
                           }
                           int unstable = 0;
                           if (thvs_vle_tpd(C, z, ln_fz, sqA, Bi, kij, K, 1, Kt)) {
                               unstable = 1;
                               for (uint32_t i = 0u; i < C; i++) K[i] = Kt[i];
                           } else if (thvs_vle_tpd(C, z, ln_fz, sqA, Bi, kij, K, 0, Kt)) {
                               unstable = 1;
                               for (uint32_t i = 0u; i < C; i++) K[i] = Kt[i];
                           } else if (g0_w > 0.0 && g1_w < 0.0) {
                               unstable = 1;
                           }
                           if (!unstable) {
                               beta_o[b] = (g0_w <= 0.0) ? 0.0f : 1.0f;
                               for (uint32_t i = 0u; i < C; i++) {
                                   x_o[(size_t)b * C + i] = (float)z[i];
                                   y_o[(size_t)b * C + i] = (float)z[i];
                               }
                               continue;
                           }
                           double beta = 0.5, ZL = 1.0, ZV = 1.0;
                           int single_phase = 0;
                           double g_prev[32], lnK[32];
                           for (uint32_t i = 0u; i < C; i++) {
                               lnK[i] = log(K[i]);
                               g_prev[i] = 0.0;
                           }
                           for (uint32_t it = 0u; it < max_it; it++) {
                               double f0 = 0.0, f1 = 0.0;
                               for (uint32_t i = 0u; i < C; i++) {
                                   f0 += z[i] * (K[i] - 1.0);
                                   f1 += z[i] * (K[i] - 1.0) / K[i];
                               }
                               if (f0 <= 0.0) {
                                   beta = 0.0;
                                   for (uint32_t i = 0u; i < C; i++) { x[i] = z[i]; y[i] = z[i] * K[i]; }
                               } else if (f1 >= 0.0) {
                                   beta = 1.0;
                                   for (uint32_t i = 0u; i < C; i++) { y[i] = z[i]; x[i] = z[i] / K[i]; }
                               } else {
                                   double lo = 0.0, hi = 1.0;
                                   for (uint32_t i = 0u; i < C; i++) {
                                       double km = K[i] - 1.0;
                                       if (km > 1e-15) {
                                           double bmin = (K[i] * z[i] - 1.0) / km;
                                           if (bmin > lo) lo = bmin;
                                       } else if (km < -1e-15) {
                                           double bmax = (1.0 - z[i]) / (-km);
                                           if (bmax < hi) hi = bmax;
                                       }
                                   }
                                   if (!(beta > lo && beta < hi)) beta = 0.5 * (lo + hi);
                                   for (int ri = 0; ri < 30; ri++) {
                                       double f = 0.0, df = 0.0;
                                       for (uint32_t i = 0u; i < C; i++) {
                                           double km = K[i] - 1.0;
                                           double d = 1.0 + beta * km;
                                           double t = km / d;
                                           f += z[i] * t;
                                           df -= z[i] * t * t;
                                       }
                                       if (fabs(f) < 1e-12) break;
                                       if (f > 0.0) lo = beta; else hi = beta;
                                       double bn = (fabs(df) > 1e-30) ? (beta - f / df) : 0.5 * (lo + hi);
                                       beta = (bn > lo && bn < hi) ? bn : 0.5 * (lo + hi);
                                   }
                                   for (uint32_t i = 0u; i < C; i++) {
                                       x[i] = z[i] / (1.0 + beta * (K[i] - 1.0));
                                       y[i] = K[i] * x[i];
                                   }
                               }
                               double sx = 0.0, sy = 0.0;
                               for (uint32_t i = 0u; i < C; i++) { sx += x[i]; sy += y[i]; }
                               for (uint32_t i = 0u; i < C; i++) { x[i] /= sx; y[i] /= sy; }
                               thvs_vle_fug(C, x, sqA, Bi, kij, 0, &ZL, lpL);
                               thvs_vle_fug(C, y, sqA, Bi, kij, 1, &ZV, lpV);
                               double err = 0.0, max_lnk = 0.0, g_cur[32];
                               for (uint32_t i = 0u; i < C; i++) {
                                   double d = lpL[i] - lpV[i];
                                   g_cur[i] = d - lnK[i];
                                   if (z[i] > 1e-12) {
                                       double e = fabs(g_cur[i]);
                                       if (e > err) err = e;
                                       double ak = fabs(lnK[i]);
                                       if (ak > max_lnk) max_lnk = ak;
                                   }
                               }
                               if (max_lnk < 1e-6 && it >= 5u) { single_phase = 1; break; }
                               if (err < tol && beta > 0.0 && beta < 1.0) break;
                               if ((beta <= 0.0 || beta >= 1.0) && err < tol && it >= 3u) {
                                   single_phase = 1;
                                   break;
                               }
                               double lam_dem = 1.0;
                               if (it >= 5u && (it % 5u) == 0u) {
                                   double b12 = 0.0, b22 = 0.0;
                                   for (uint32_t i = 0u; i < C; i++) {
                                       if (z[i] > 1e-12) {
                                           b12 += g_cur[i] * g_prev[i];
                                           b22 += g_prev[i] * g_prev[i];
                                       }
                                   }
                                   if (b22 > 1e-24 && b12 > 0.0) {
                                       double r = b12 / b22;
                                       if (r > 0.0 && r < 0.90) lam_dem = 1.0 + r / (1.0 - r);
                                   }
                               }
                               if (use_vforce) {
                                   int nC = (int)C;
                                   for (uint32_t i = 0u; i < C; i++) {
                                       double step = fmin(fmax(g_cur[i] * lam_dem, -4.0), 4.0);
                                       double nlk = fmin(fmax(lnK[i] + step, -30.0), 30.0);
                                       lnK[i] = nlk;
                                       g_prev[i] = g_cur[i];
                                       vf_in[i] = (float)nlk;
                                   }
                                   vvexpf(vf_out, vf_in, &nC);
                                   for (uint32_t i = 0u; i < C; i++) K[i] = (double)vf_out[i];
                               } else {
                                   for (uint32_t i = 0u; i < C; i++) {
                                       double step = fmin(fmax(g_cur[i] * lam_dem, -4.0), 4.0);
                                       double nlk = fmin(fmax(lnK[i] + step, -30.0), 30.0);
                                       lnK[i] = nlk;
                                       g_prev[i] = g_cur[i];
                                       K[i] = exp(nlk);
                                   }
                               }
                           }
                           // Single-phase check
                           if (single_phase || beta <= 1e-9 || beta >= 1.0 - 1e-9) {
                               beta = (beta >= 0.5) ? 1.0 : 0.0;
                               for (uint32_t i = 0u; i < C; i++) { x[i] = z[i]; y[i] = z[i]; }
                           }
                           beta_o[b] = (float)beta;
                           for (uint32_t i = 0u; i < C; i++) {
                               x_o[(size_t)b * C + i] = (float)x[i];
                               y_o[(size_t)b * C + i] = (float)y[i];
                           }
                       }
                   });
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: NASA-7 Chem Rates (MPSGraph + 10c GCD vForce + 10c GCD)
// ---------------------------------------------------------------------------

static int thvs_build_chem_mps(thvs_state *st)
{
    const uint32_t B = st->chem_p.batch, K = st->chem_p.n_species, R = st->chem_p.n_rxns;
    const float *nasa7 = (const float *)st->bin_b[0].contents;
    const float *mw = (const float *)st->bin_b[1].contents;
    const float *nf = (const float *)st->bin_b[2].contents;
    const float *nr = (const float *)st->bin_b[3].contents;
    const float *ar = (const float *)st->bin_b[4].contents;
    const uint32_t *rt = (const uint32_t *)st->bin_b[5].contents;
    const float *tb = (const float *)st->bin_b[6].contents;
    const float *al = (const float *)st->bin_b[7].contents;
    const float *tr = (const float *)st->bin_b[8].contents;

    // Pack mechanism constants into compact NSData blobs
    float *tmid = (float *)malloc(K * 4u);
    float *alo = (float *)malloc(K * 7u * 4u);
    float *ahi = (float *)malloc(K * 7u * 4u);
    float *imw = (float *)malloc(K * 4u);
    float *net = (float *)malloc((size_t)R * K * 4u);
    float *lnA = (float *)malloc(R * 4u), *br = (float *)malloc(R * 4u), *Ta = (float *)malloc(R * 4u);
    float *snet = (float *)malloc(R * 4u);
    float *is_tb = (float *)malloc(R * 4u), *is_tr = (float *)malloc(R * 4u);
    float *lnA0 = (float *)malloc(R * 4u), *b0 = (float *)malloc(R * 4u), *Ta0 = (float *)malloc(R * 4u);
    float *ta = (float *)malloc(R * 4u), *iT3 = (float *)malloc(R * 4u);
    float *iT1 = (float *)malloc(R * 4u), *T2 = (float *)malloc(R * 4u);
    if (!tmid || !alo || !ahi || !imw || !net || !lnA || !br || !Ta || !snet ||
        !is_tb || !is_tr || !lnA0 || !b0 || !Ta0 || !ta || !iT3 || !iT1 || !T2) {
        free(tmid); free(alo); free(ahi); free(imw); free(net); free(lnA);
        free(br); free(Ta); free(snet); free(is_tb); free(is_tr); free(lnA0);
        free(b0); free(Ta0); free(ta); free(iT3); free(iT1); free(T2);
        return 0;
    }
    for (uint32_t k = 0u; k < K; k++) {
        tmid[k] = nasa7[k * 15u];
        memcpy(alo + k * 7u, nasa7 + k * 15u + 1u, 7u * 4u);
        memcpy(ahi + k * 7u, nasa7 + k * 15u + 8u, 7u * 4u);
        imw[k] = 1.0f / mw[k];
    }
    for (uint32_t r = 0u; r < R; r++) {
        float sn = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float d = nr[r * K + k] - nf[r * K + k];
            net[r * K + k] = d;
            sn += d;
        }
        snet[r] = sn;
        lnA[r] = logf(fmaxf(ar[r * 3u], 1e-30f));
        br[r] = ar[r * 3u + 1u];
        Ta[r] = ar[r * 3u + 2u];
        is_tb[r] = (rt[r] == BM_THERMO_RXN_THREE_BODY) ? 1.0f : 0.0f;
        is_tr[r] = (rt[r] == BM_THERMO_RXN_TROE) ? 1.0f : 0.0f;
        lnA0[r] = (rt[r] == BM_THERMO_RXN_TROE) ? logf(fmaxf(al[r * 3u], 1e-30f)) : 0.0f;
        b0[r] = (rt[r] == BM_THERMO_RXN_TROE) ? al[r * 3u + 1u] : 0.0f;
        Ta0[r] = (rt[r] == BM_THERMO_RXN_TROE) ? al[r * 3u + 2u] : 0.0f;
        ta[r] = (rt[r] == BM_THERMO_RXN_TROE) ? tr[r * 4u + 0u] : 0.0f;
        iT3[r] = (rt[r] == BM_THERMO_RXN_TROE && tr[r * 4u + 1u] > 1e-12f) ? (-1.0f / tr[r * 4u + 1u]) : -1e20f;
        iT1[r] = (rt[r] == BM_THERMO_RXN_TROE && tr[r * 4u + 2u] > 1e-12f) ? (-1.0f / tr[r * 4u + 2u]) : -1e20f;
        T2[r] = (rt[r] == BM_THERMO_RXN_TROE && tr[r * 4u + 3u] > 1e-12f) ? (-tr[r * 4u + 3u]) : -1e20f;
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *T_in = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"T"];
    MPSGraphTensor *P_in = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"P"];
    MPSGraphTensor *Y_in = [g placeholderWithShape:@[@(B), @(K)] dataType:MPSDataTypeFloat32 name:@"Y"];

    #define MK_CONST(ptr, cnt, ...)                                            \
        [g constantWithData:[NSData dataWithBytes:(ptr) length:(cnt) * 4u]     \
                      shape:(__VA_ARGS__)                                      \
                   dataType:MPSDataTypeFloat32]

    MPSGraphTensor *t_tmid = MK_CONST(tmid, K, @[@1, @(K)]);
    MPSGraphTensor *t_imw = MK_CONST(imw, K, @[@1, @(K)]);
    MPSGraphTensor *t_nf = MK_CONST(nf, (size_t)R * K, @[@(R), @(K)]);
    MPSGraphTensor *t_nr = MK_CONST(nr, (size_t)R * K, @[@(R), @(K)]);
    MPSGraphTensor *t_net = MK_CONST(net, (size_t)R * K, @[@(R), @(K)]);
    MPSGraphTensor *t_tb = MK_CONST(tb, (size_t)R * K, @[@(R), @(K)]);
    MPSGraphTensor *t_lnA = MK_CONST(lnA, R, @[@1, @(R)]);
    MPSGraphTensor *t_br = MK_CONST(br, R, @[@1, @(R)]);
    MPSGraphTensor *t_Ta = MK_CONST(Ta, R, @[@1, @(R)]);
    MPSGraphTensor *t_snet = MK_CONST(snet, R, @[@1, @(R)]);
    MPSGraphTensor *t_istb = MK_CONST(is_tb, R, @[@1, @(R)]);
    MPSGraphTensor *t_istr = MK_CONST(is_tr, R, @[@1, @(R)]);
    MPSGraphTensor *t_lnA0 = MK_CONST(lnA0, R, @[@1, @(R)]);
    MPSGraphTensor *t_b0 = MK_CONST(b0, R, @[@1, @(R)]);
    MPSGraphTensor *t_Ta0 = MK_CONST(Ta0, R, @[@1, @(R)]);
    MPSGraphTensor *t_ta = MK_CONST(ta, R, @[@1, @(R)]);
    MPSGraphTensor *t_iT3 = MK_CONST(iT3, R, @[@1, @(R)]);
    MPSGraphTensor *t_iT1 = MK_CONST(iT1, R, @[@1, @(R)]);
    MPSGraphTensor *t_T2 = MK_CONST(T2, R, @[@1, @(R)]);

    // Transpose NASA coefficients to [7, K] so each coefficient slice is [1, K]
    float *alo_t = (float *)malloc(K * 7u * 4u);
    float *ahi_t = (float *)malloc(K * 7u * 4u);
    for (uint32_t j = 0u; j < 7u; j++) {
        for (uint32_t k = 0u; k < K; k++) {
            alo_t[j * K + k] = alo[k * 7u + j];
            ahi_t[j * K + k] = ahi[k * 7u + j];
        }
    }
    MPSGraphTensor *use_lo = [g lessThanOrEqualToWithPrimaryTensor:T_in secondaryTensor:t_tmid name:nil];
    MPSGraphTensor *ac[7];
    for (uint32_t j = 0u; j < 7u; j++) {
        MPSGraphTensor *cl = MK_CONST(alo_t + j * K, K, @[@1, @(K)]);
        MPSGraphTensor *ch = MK_CONST(ahi_t + j * K, K, @[@1, @(K)]);
        ac[j] = [g selectWithPredicateTensor:use_lo truePredicateTensor:cl falsePredicateTensor:ch name:nil];
    }
    #undef MK_CONST
    free(alo_t); free(ahi_t);
    free(tmid); free(alo); free(ahi); free(imw); free(net); free(lnA);
    free(br); free(Ta); free(snet); free(is_tb); free(is_tr); free(lnA0);
    free(b0); free(Ta0); free(ta); free(iT3); free(iT1); free(T2);

    MPSGraphTensor *lnT = [g logarithmWithTensor:T_in name:nil];
    MPSGraphTensor *invT = [g reciprocalWithTensor:T_in name:nil];
    MPSGraphTensor *T2p = [g multiplicationWithPrimaryTensor:T_in secondaryTensor:T_in name:nil];
    MPSGraphTensor *T3p = [g multiplicationWithPrimaryTensor:T2p secondaryTensor:T_in name:nil];
    MPSGraphTensor *T4p = [g multiplicationWithPrimaryTensor:T2p secondaryTensor:T2p name:nil];
    MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_third = [g constantWithScalar:(1.0 / 3.0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_qtr = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_fifth = [g constantWithScalar:0.2 dataType:MPSDataTypeFloat32];

    // G/RT = H/RT - S/R
    MPSGraphTensor *H_rt = ac[0];
    H_rt = [g additionWithPrimaryTensor:H_rt secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[1] secondaryTensor:c_half name:nil] secondaryTensor:T_in name:nil] name:nil];
    H_rt = [g additionWithPrimaryTensor:H_rt secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[2] secondaryTensor:c_third name:nil] secondaryTensor:T2p name:nil] name:nil];
    H_rt = [g additionWithPrimaryTensor:H_rt secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[3] secondaryTensor:c_qtr name:nil] secondaryTensor:T3p name:nil] name:nil];
    H_rt = [g additionWithPrimaryTensor:H_rt secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[4] secondaryTensor:c_fifth name:nil] secondaryTensor:T4p name:nil] name:nil];
    H_rt = [g additionWithPrimaryTensor:H_rt secondaryTensor:[g multiplicationWithPrimaryTensor:ac[5] secondaryTensor:invT name:nil] name:nil];

    MPSGraphTensor *S_r = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[0] secondaryTensor:lnT name:nil] secondaryTensor:ac[6] name:nil];
    S_r = [g additionWithPrimaryTensor:S_r secondaryTensor:[g multiplicationWithPrimaryTensor:ac[1] secondaryTensor:T_in name:nil] name:nil];
    S_r = [g additionWithPrimaryTensor:S_r secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[2] secondaryTensor:c_half name:nil] secondaryTensor:T2p name:nil] name:nil];
    S_r = [g additionWithPrimaryTensor:S_r secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[3] secondaryTensor:c_third name:nil] secondaryTensor:T3p name:nil] name:nil];
    S_r = [g additionWithPrimaryTensor:S_r secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ac[4] secondaryTensor:c_qtr name:nil] secondaryTensor:T4p name:nil] name:nil];
    MPSGraphTensor *G_rt = [g subtractionWithPrimaryTensor:H_rt secondaryTensor:S_r name:nil];

    // Molar concentrations C [B, K]
    MPSGraphTensor *Y_invW = [g multiplicationWithPrimaryTensor:Y_in secondaryTensor:t_imw name:nil];
    MPSGraphTensor *sum_YinvW = [g reductionSumWithTensor:Y_invW axis:1 name:nil];
    MPSGraphTensor *c_invRu = [g constantWithScalar:(1.0 / THVS_RU) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_tot = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:P_in secondaryTensor:invT name:nil] secondaryTensor:c_invRu name:nil];
    MPSGraphTensor *X = [g divisionWithPrimaryTensor:Y_invW secondaryTensor:sum_YinvW name:nil];
    MPSGraphTensor *C_sp = [g multiplicationWithPrimaryTensor:X secondaryTensor:c_tot name:nil];
    MPSGraphTensor *eps_c = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *logC = [g logarithmWithTensor:[g maximumWithPrimaryTensor:C_sp secondaryTensor:eps_c name:nil] name:nil];

    // Forward Arrhenius log_kf [B, R]
    MPSGraphTensor *log_kf = [g additionWithPrimaryTensor:t_lnA secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_br secondaryTensor:lnT name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_Ta secondaryTensor:invT name:nil] name:nil] name:nil];

    // Third-body [M] = C @ tb^T [B, R]
    MPSGraphTensor *t_tb_T = [g transposeTensor:t_tb dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *M_tb = [g matrixMultiplicationWithPrimaryTensor:C_sp secondaryTensor:t_tb_T name:nil];
    MPSGraphTensor *log_M = [g logarithmWithTensor:[g maximumWithPrimaryTensor:M_tb secondaryTensor:eps_c name:nil] name:nil];
    MPSGraphTensor *log_kf_tb = [g additionWithPrimaryTensor:log_kf secondaryTensor:log_M name:nil];

    // Troe falloff log adjustment
    MPSGraphTensor *log_k0 = [g additionWithPrimaryTensor:t_lnA0 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_b0 secondaryTensor:lnT name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_Ta0 secondaryTensor:invT name:nil] name:nil] name:nil];
    MPSGraphTensor *log_Pr = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:log_k0 secondaryTensor:log_M name:nil] secondaryTensor:log_kf name:nil];
    MPSGraphTensor *Pr_v = [g exponentWithTensor:[g clampWithTensor:log_Pr minValueTensor:[g constantWithScalar:-40.0 dataType:MPSDataTypeFloat32] maxValueTensor:[g constantWithScalar:40.0 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *e1 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:T_in secondaryTensor:t_iT3 name:nil] name:nil];
    MPSGraphTensor *e2 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:T_in secondaryTensor:t_iT1 name:nil] name:nil];
    MPSGraphTensor *e3 = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:t_T2 secondaryTensor:invT name:nil] name:nil];
    MPSGraphTensor *Fcent = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:t_ta name:nil] secondaryTensor:e1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:t_ta secondaryTensor:e2 name:nil] name:nil] secondaryTensor:e3 name:nil];
    MPSGraphTensor *log10_Fc = [g logarithmBase10WithTensor:[g maximumWithPrimaryTensor:Fcent secondaryTensor:eps_c name:nil] name:nil];
    MPSGraphTensor *log10_Pr = [g multiplicationWithPrimaryTensor:log_Pr secondaryTensor:[g constantWithScalar:0.4342944819032518 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *cc = [g subtractionWithPrimaryTensor:[g constantWithScalar:-0.4 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.67 dataType:MPSDataTypeFloat32] secondaryTensor:log10_Fc name:nil] name:nil];
    MPSGraphTensor *nn = [g subtractionWithPrimaryTensor:[g constantWithScalar:0.75 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.27 dataType:MPSDataTypeFloat32] secondaryTensor:log10_Fc name:nil] name:nil];
    MPSGraphTensor *num_t = [g additionWithPrimaryTensor:log10_Pr secondaryTensor:cc name:nil];
    MPSGraphTensor *den_t = [g subtractionWithPrimaryTensor:nn secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.14 dataType:MPSDataTypeFloat32] secondaryTensor:num_t name:nil] name:nil];
    MPSGraphTensor *rat_t = [g divisionWithPrimaryTensor:num_t secondaryTensor:den_t name:nil];
    MPSGraphTensor *log10_F = [g divisionWithPrimaryTensor:log10_Fc secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g multiplicationWithPrimaryTensor:rat_t secondaryTensor:rat_t name:nil] name:nil] name:nil];
    MPSGraphTensor *ln_F = [g multiplicationWithPrimaryTensor:log10_F secondaryTensor:[g constantWithScalar:2.302585092994046 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *log_kf_tr = [g additionWithPrimaryTensor:log_kf secondaryTensor:[g additionWithPrimaryTensor:[g logarithmWithTensor:[g divisionWithPrimaryTensor:Pr_v secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:Pr_v name:nil] name:nil] name:nil] secondaryTensor:ln_F name:nil] name:nil];

    // Blend elementary / 3-body / Troe cleanly via predicate select
    MPSGraphTensor *use_tb = [g greaterThanWithPrimaryTensor:t_istb secondaryTensor:c_half name:nil];
    MPSGraphTensor *use_tr = [g greaterThanWithPrimaryTensor:t_istr secondaryTensor:c_half name:nil];
    MPSGraphTensor *log_kf_eff = [g selectWithPredicateTensor:use_tb
                                          truePredicateTensor:log_kf_tb
                                         falsePredicateTensor:[g selectWithPredicateTensor:use_tr
                                                                       truePredicateTensor:log_kf_tr
                                                                      falsePredicateTensor:log_kf
                                                                                      name:nil]
                                                         name:nil];

    // Equilibrium constant Kc and reverse rate
    MPSGraphTensor *t_net_T = [g transposeTensor:t_net dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *dG = [g matrixMultiplicationWithPrimaryTensor:G_rt secondaryTensor:t_net_T name:nil];
    MPSGraphTensor *ln_cref = [g logarithmWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(THVS_PREF / THVS_RU) dataType:MPSDataTypeFloat32] secondaryTensor:invT name:nil] name:nil];
    MPSGraphTensor *log_Kc = [g clampWithTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_snet secondaryTensor:ln_cref name:nil] secondaryTensor:dG name:nil]
                                 minValueTensor:[g constantWithScalar:-85.0 dataType:MPSDataTypeFloat32]
                                 maxValueTensor:[g constantWithScalar:85.0 dataType:MPSDataTypeFloat32]
                                           name:nil];
    MPSGraphTensor *log_kr = [g subtractionWithPrimaryTensor:log_kf_eff secondaryTensor:log_Kc name:nil];

    // q_net = exp(log_kf_eff + logC @ nu_fwd^T) - exp(log_kr + logC @ nu_rev^T)
    MPSGraphTensor *t_nf_T = [g transposeTensor:t_nf dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *t_nr_T = [g transposeTensor:t_nr dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *log_pf = [g additionWithPrimaryTensor:log_kf_eff secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:logC secondaryTensor:t_nf_T name:nil] name:nil];
    MPSGraphTensor *log_pr = [g additionWithPrimaryTensor:log_kr secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:logC secondaryTensor:t_nr_T name:nil] name:nil];
    MPSGraphTensor *qf = [g exponentWithTensor:log_pf name:nil];
    MPSGraphTensor *qr = [g exponentWithTensor:log_pr name:nil];
    MPSGraphTensor *qnet = [g subtractionWithPrimaryTensor:qf secondaryTensor:qr name:nil];
    MPSGraphTensor *wdot = [g matrixMultiplicationWithPrimaryTensor:qnet secondaryTensor:t_net name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[T_in, P_in, Y_in];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(K)] dataType:MPSDataTypeFloat32],
    ];
    if (!thvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[wdot])) return 0;

    MPSGraphTensorData *td_T = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[9] shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_P = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[10] shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_Y = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[11] shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_W = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[0] shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32];
    return thvs_args_bind(&st->mps_a, &st->mps_b, @[td_T, td_P, td_Y], @[td_W]);
}

static void thvs_chem_base_run(thvs_state *st, int use_vforce)
{
    const uint32_t B = st->chem_p.batch, K = st->chem_p.n_species, R = st->chem_p.n_rxns;
    const float *nasa7 = (const float *)st->bin_b[0].contents;
    const float *mw = (const float *)st->bin_b[1].contents;
    const float *nf = (const float *)st->bin_b[2].contents;
    const float *nr = (const float *)st->bin_b[3].contents;
    const float *ar = (const float *)st->bin_b[4].contents;
    const uint32_t *rt = (const uint32_t *)st->bin_b[5].contents;
    const float *tb = (const float *)st->bin_b[6].contents;
    const float *al = (const float *)st->bin_b[7].contents;
    const float *tr = (const float *)st->bin_b[8].contents;
    const float *temp = (const float *)st->bin_b[9].contents;
    const float *pres = (const float *)st->bin_b[10].contents;
    const float *ym = (const float *)st->bin_b[11].contents;
    float *wdot = (float *)st->bout_b[0].contents;
    const uint32_t nthr = THVS_CPU_THREADS;
    float *ws_all = (float *)st->base_ws;
    const size_t thr_stride = 512u;

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       float *vf_in = ws_all + tid * thr_stride;
                       float *vf_out = vf_in + 256u;
                       double inv_mw[32];
                       for (uint32_t k = 0u; k < K; k++) inv_mw[k] = 1.0 / (double)mw[k];
                       for (uint32_t b = b0; b < b1; b++) {
                           double T = (double)temp[b], P = (double)pres[b];
                           double lnT = log(T), invT = 1.0 / T;
                           double G_rt[32], Csp[32], wd[32];
                           double sum_yw = 0.0;
                           for (uint32_t k = 0u; k < K; k++) {
                               const float *a = (T <= (double)nasa7[k * 15u])
                                                    ? (nasa7 + k * 15u + 1u)
                                                    : (nasa7 + k * 15u + 8u);
                               double h = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]*invT;
                               double s = (((a[4]*0.25*T + a[3]/3.0)*T + a[2]*0.5)*T + a[1])*T + a[0]*lnT + a[6];
                               G_rt[k] = h - s;
                               sum_yw += (double)ym[(size_t)b * K + k] * inv_mw[k];
                               wd[k] = 0.0;
                           }
                           double ctot = P / (THVS_RU * T);
                           for (uint32_t k = 0u; k < K; k++) {
                               Csp[k] = ctot * ((double)ym[(size_t)b * K + k] * inv_mw[k] / sum_yw);
                           }
                           double ln_cref = log(THVS_PREF / (THVS_RU * T));
                           if (use_vforce) {
                               int nR = (int)R;
                               for (uint32_t r = 0u; r < R; r++) {
                                   vf_in[r] = (float)(log(fmax((double)ar[r * 3u], 1e-30)) +
                                                      (double)ar[r * 3u + 1u] * lnT -
                                                      (double)ar[r * 3u + 2u] * invT);
                               }
                               vvexpf(vf_out, vf_in, &nR);
                           }
                           for (uint32_t r = 0u; r < R; r++) {
                               double kf = use_vforce
                                               ? (double)vf_out[r]
                                               : ((double)ar[r * 3u] * exp((double)ar[r * 3u + 1u] * lnT - (double)ar[r * 3u + 2u] * invT));
                               if (rt[r] != 0u) {
                                   double M = 0.0;
                                   for (uint32_t k = 0u; k < K; k++) M += (double)tb[r * K + k] * Csp[k];
                                   if (rt[r] == BM_THERMO_RXN_THREE_BODY) {
                                       kf *= M;
                                   } else {
                                       double k0 = (double)al[r * 3u] * exp((double)al[r * 3u + 1u] * lnT - (double)al[r * 3u + 2u] * invT);
                                       double Pr = (k0 * M) / fmax(kf, 1e-30);
                                       double Fc = (1.0 - (double)tr[r * 4u]) * exp(-T / fmax((double)tr[r * 4u + 1u], 1e-12)) +
                                                   (double)tr[r * 4u] * exp(-T / fmax((double)tr[r * 4u + 2u], 1e-12)) +
                                                   ((tr[r * 4u + 3u] > 1e-12f) ? exp(-(double)tr[r * 4u + 3u] * invT) : 0.0);
                                       double lFc = log10(fmax(Fc, 1e-30));
                                       double lPr = log10(fmax(Pr, 1e-30));
                                       double cc = -0.4 - 0.67 * lFc, nn = 0.75 - 1.27 * lFc;
                                       double rv = (lPr + cc) / (nn - 0.14 * (lPr + cc));
                                       double F = pow(10.0, lFc / (1.0 + rv * rv));
                                       kf *= (Pr / (1.0 + Pr)) * F;
                                   }
                               }
                               double dG = 0.0, snet = 0.0, pf = 1.0, pr = 1.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   double vnf = (double)nf[r * K + k], vnr = (double)nr[r * K + k];
                                   double vn = vnr - vnf;
                                   if (vn != 0.0) { dG += vn * G_rt[k]; snet += vn; }
                                   if (vnf > 0.0) pf *= (vnf == 1.0) ? Csp[k] : ((vnf == 2.0) ? Csp[k] * Csp[k] : pow(Csp[k], vnf));
                                   if (vnr > 0.0) pr *= (vnr == 1.0) ? Csp[k] : ((vnr == 2.0) ? Csp[k] * Csp[k] : pow(Csp[k], vnr));
                               }
                               double Kc = exp(fmin(fmax(snet * ln_cref - dG, -80.0), 80.0));
                               double q = kf * (pf - pr / fmax(Kc, 1e-30));
                               for (uint32_t k = 0u; k < K; k++) {
                                   double vn = (double)nr[r * K + k] - (double)nf[r * K + k];
                                   if (vn != 0.0) wd[k] += vn * q;
                               }
                           }
                           for (uint32_t k = 0u; k < K; k++) wdot[(size_t)b * K + k] = (float)wd[k];
                       }
                   });
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Stiff 0D Rosenbrock-2 Reactor ($NEWLAPACK + GCD & GCD)
// ---------------------------------------------------------------------------

static void thvs_react_rhs_jac(uint32_t K, uint32_t R, const float *nasa7,
                               const float *mw, const float *nf, const float *nr,
                               const float *ar, const uint32_t *rt, const float *tb,
                               const float *al, const float *tr, double T, double P,
                               const double *Y, double *rhs, double *J)
{
    const uint32_t N = K + 1u;
    double lnT = log(T), invT = 1.0 / T;
    double cp[32], dcp[32], h[32], g[32], inv_mw[32], C[32], wdot[32], dw_dT[32];
    double dw_dC[32 * 32];
    double sum_yw = 0.0, cp_mix = 0.0, dcp_mix = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        inv_mw[k] = 1.0 / (double)mw[k];
        const float *a = (T <= (double)nasa7[k * 15u]) ? (nasa7 + k * 15u + 1u)
                                                       : (nasa7 + k * 15u + 8u);
        double cp_r = (((a[4]*T + a[3])*T + a[2])*T + a[1])*T + a[0];
        double dcp_r = ((4.0*a[4]*T + 3.0*a[3])*T + 2.0*a[2])*T + a[1];
        double h_rt = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]*invT;
        double s_r = (((a[4]*0.25*T + a[3]/3.0)*T + a[2]*0.5)*T + a[1])*T + a[0]*lnT + a[6];
        cp[k] = cp_r * THVS_RU * inv_mw[k];
        dcp[k] = dcp_r * THVS_RU * inv_mw[k];
        h[k] = h_rt * THVS_RU * T * inv_mw[k];
        g[k] = h_rt - s_r;
        double yk = fmax(Y[k], 0.0);
        sum_yw += yk * inv_mw[k];
        cp_mix += yk * cp[k];
        dcp_mix += yk * dcp[k];
        wdot[k] = 0.0;
        dw_dT[k] = 0.0;
    }
    double Wmix = 1.0 / fmax(sum_yw, 1e-30);
    double rho = P * Wmix / (THVS_RU * T);
    if (!(cp_mix > 1.0)) cp_mix = 1.0;
    for (uint32_t k = 0u; k < K; k++) C[k] = rho * fmax(Y[k], 0.0) * inv_mw[k];
    double ln_cref = log(THVS_PREF / (THVS_RU * T));
    if (J != NULL) memset(dw_dC, 0, (size_t)K * K * sizeof(double));
    for (uint32_t r = 0u; r < R; r++) {
        double kf = (double)ar[r * 3u] * exp((double)ar[r * 3u + 1u] * lnT - (double)ar[r * 3u + 2u] * invT);
        double dlnk_dT = ((double)ar[r * 3u + 1u] + (double)ar[r * 3u + 2u] * invT) * invT;
        double M = 1.0;
        if (rt[r] != 0u) {
            M = 0.0;
            for (uint32_t k = 0u; k < K; k++) M += (double)tb[r * K + k] * C[k];
            if (rt[r] == BM_THERMO_RXN_THREE_BODY) {
                kf *= M;
            } else {
                double k0 = (double)al[r * 3u] * exp((double)al[r * 3u + 1u] * lnT - (double)al[r * 3u + 2u] * invT);
                double Pr = (k0 * M) / fmax(kf, 1e-30);
                double Fc = (1.0 - (double)tr[r * 4u]) * exp(-T / fmax((double)tr[r * 4u + 1u], 1e-12)) +
                            (double)tr[r * 4u] * exp(-T / fmax((double)tr[r * 4u + 2u], 1e-12)) +
                            ((tr[r * 4u + 3u] > 1e-12f) ? exp(-(double)tr[r * 4u + 3u] * invT) : 0.0);
                double lFc = log10(fmax(Fc, 1e-30)), lPr = log10(fmax(Pr, 1e-30));
                double cc = -0.4 - 0.67 * lFc, nn = 0.75 - 1.27 * lFc;
                double rv = (lPr + cc) / (nn - 0.14 * (lPr + cc));
                kf *= (Pr / (1.0 + Pr)) * pow(10.0, lFc / (1.0 + rv * rv));
            }
        }
        double dG = 0.0, dH = 0.0, snet = 0.0, pf = 1.0, pr = 1.0;
        for (uint32_t k = 0u; k < K; k++) {
            double vnf = (double)nf[r * K + k], vnr = (double)nr[r * K + k], vn = vnr - vnf;
            if (vn != 0.0) { dG += vn * g[k]; dH += vn * h[k] * (double)mw[k]; snet += vn; }
            if (vnf > 0.0) pf *= (vnf == 1.0) ? C[k] : ((vnf == 2.0) ? C[k] * C[k] : pow(C[k], vnf));
            if (vnr > 0.0) pr *= (vnr == 1.0) ? C[k] : ((vnr == 2.0) ? C[k] * C[k] : pow(C[k], vnr));
        }
        double inv_kc = exp(fmin(fmax(dG - snet * ln_cref, -85.0), 85.0));
        double kr = kf * inv_kc;
        double qf = kf * pf, qr = kr * pr, q = qf - qr;
        double dlnKc_dT = (dH / (THVS_RU * T * T)) - snet * invT;
        double dq_dT = qf * dlnk_dT - qr * (dlnk_dT - dlnKc_dT);
        for (uint32_t k = 0u; k < K; k++) {
            double vnk = (double)nr[r * K + k] - (double)nf[r * K + k];
            if (vnk == 0.0) continue;
            wdot[k] += vnk * q;
            if (J == NULL) continue;
            dw_dT[k] += vnk * dq_dT;
            for (uint32_t j = 0u; j < K; j++) {
                double vfj = (double)nf[r * K + j], vrj = (double)nr[r * K + j];
                if (vfj > 0.0) {
                    double dqf;
                    if (C[j] > 1e-20) dqf = qf * (vfj / C[j]);
                    else {
                        dqf = kf * vfj * (vfj > 1.0 ? pow(C[j], vfj - 1.0) : 1.0);
                        for (uint32_t m = 0u; m < K; m++) {
                            if (m != j && nf[r * K + m] > 0.0f) {
                                double vm = (double)nf[r * K + m];
                                dqf *= (vm == 1.0) ? C[m] : ((vm == 2.0) ? C[m] * C[m] : pow(C[m], vm));
                            }
                        }
                    }
                    dw_dC[k * K + j] += vnk * dqf;
                }
                if (vrj > 0.0) {
                    double dqb;
                    if (C[j] > 1e-20) dqb = qr * (vrj / C[j]);
                    else {
                        dqb = kr * vrj * (vrj > 1.0 ? pow(C[j], vrj - 1.0) : 1.0);
                        for (uint32_t m = 0u; m < K; m++) {
                            if (m != j && nr[r * K + m] > 0.0f) {
                                double vm = (double)nr[r * K + m];
                                dqb *= (vm == 1.0) ? C[m] : ((vm == 2.0) ? C[m] * C[m] : pow(C[m], vm));
                            }
                        }
                    }
                    dw_dC[k * K + j] -= vnk * dqb;
                }
                if (rt[r] == BM_THERMO_RXN_THREE_BODY && M > 1e-20) {
                    dw_dC[k * K + j] += vnk * (q / M) * (double)tb[r * K + j];
                }
            }
        }
    }
    double qh = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        rhs[k] = wdot[k] * (double)mw[k] / rho;
        qh += h[k] * rhs[k];
    }
    rhs[K] = -qh / cp_mix;
    if (J == NULL) return;
    for (uint32_t k = 0u; k < K; k++) {
        double wk_rho = (double)mw[k] / rho;
        double sum_dc = 0.0;
        for (uint32_t m = 0u; m < K; m++) sum_dc += dw_dC[k * K + m] * C[m];
        for (uint32_t j = 0u; j < K; j++) {
            double dwy = dw_dC[k * K + j] * (rho * inv_mw[j]);
            double ww = Wmix * inv_mw[j];
            J[k * N + j] = wk_rho * (dwy - sum_dc * ww) + rhs[k] * ww;
        }
        J[k * N + K] = wk_rho * (dw_dT[k] - sum_dc * invT) + rhs[k] * invT;
    }
    for (uint32_t j = 0u; j < N; j++) {
        double s = 0.0;
        for (uint32_t k = 0u; k < K; k++) s += h[k] * J[k * N + j];
        if (j < K) {
            J[K * N + j] = (-s - rhs[K] * cp[j]) / cp_mix;
        } else {
            double sc = 0.0;
            for (uint32_t k = 0u; k < K; k++) sc += cp[k] * rhs[k];
            J[K * N + K] = (-(s + sc) - rhs[K] * dcp_mix) / cp_mix;
        }
    }
}

static void thvs_react_lu_solve(uint32_t N, double *A, double *b)
{
    for (uint32_t k = 0u; k < N; k++) {
        uint32_t p = k;
        double mx = fabs(A[k * N + k]);
        for (uint32_t i = k + 1u; i < N; i++) {
            double v = fabs(A[i * N + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (p != k) {
            for (uint32_t j = k; j < N; j++) {
                double t = A[k * N + j]; A[k * N + j] = A[p * N + j]; A[p * N + j] = t;
            }
            double tb = b[k]; b[k] = b[p]; b[p] = tb;
        }
        double piv = A[k * N + k];
        if (fabs(piv) < 1e-30) piv = 1e-30;
        for (uint32_t i = k + 1u; i < N; i++) {
            double f = A[i * N + k] / piv;
            A[i * N + k] = f;
            for (uint32_t j = k + 1u; j < N; j++) A[i * N + j] -= f * A[k * N + j];
            b[i] -= f * b[k];
        }
    }
    for (uint32_t ii = N; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = b[i];
        for (uint32_t j = i + 1u; j < N; j++) s -= A[i * N + j] * b[j];
        double piv = A[i * N + i];
        b[i] = s / (fabs(piv) > 1e-30 ? piv : 1e-30);
    }
}

static void thvs_react_base_run(thvs_state *st, int use_lapack)
{
    const uint32_t B = st->react_p.batch, K = st->react_p.n_species;
    const uint32_t R = st->react_p.n_rxns, n_sub = st->react_p.n_sub;
    const double dt_sub = (double)st->react_p.dt / (double)n_sub;
    const double gam = 1.0 - 0.5 * THVS_SQRT2;
    const float *nasa7 = (const float *)st->bin_b[0].contents;
    const float *mw = (const float *)st->bin_b[1].contents;
    const float *nf = (const float *)st->bin_b[2].contents;
    const float *nr = (const float *)st->bin_b[3].contents;
    const float *ar = (const float *)st->bin_b[4].contents;
    const uint32_t *rt = (const uint32_t *)st->bin_b[5].contents;
    const float *tb = (const float *)st->bin_b[6].contents;
    const float *al = (const float *)st->bin_b[7].contents;
    const float *tr = (const float *)st->bin_b[8].contents;
    const float *ti = (const float *)st->bin_b[9].contents;
    const float *pi = (const float *)st->bin_b[10].contents;
    const float *yi = (const float *)st->bin_b[11].contents;
    float *to = (float *)st->bout_b[0].contents;
    float *yo = (float *)st->bout_b[1].contents;
    const uint32_t N = K + 1u, nthr = THVS_CPU_THREADS;

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       double Y[32], Y1[32], f0[33], f1[33], k1[33], k2[33];
                       double J[33 * 33], A[33 * 33];
                       float Af[33 * 33], bf[33];
                       __LAPACK_int ipiv[33];
                       for (uint32_t b = b0; b < b1; b++) {
                           double T = (double)ti[b], P = (double)pi[b];
                           double h_init = 0.0;
                           for (uint32_t k = 0u; k < K; k++) {
                               Y[k] = (double)yi[(size_t)b * K + k];
                               const float *a = (T <= (double)nasa7[k * 15u]) ? (nasa7 + k * 15u + 1u) : (nasa7 + k * 15u + 8u);
                               double h_rt = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]/T;
                               h_init += Y[k] * h_rt * THVS_RU * T / (double)mw[k];
                           }
                           for (uint32_t s = 0u; s < n_sub; s++) {
                               thvs_react_rhs_jac(K, R, nasa7, mw, nf, nr, ar, rt, tb, al, tr, T, P, Y, f0, J);
                               for (uint32_t i = 0u; i < N; i++) {
                                   for (uint32_t j = 0u; j < N; j++) {
                                       double v = (i == j ? 1.0 : 0.0) - gam * dt_sub * J[i * N + j];
                                       A[i * N + j] = v;
                                       Af[j * N + i] = (float)v; // col-major for LAPACK
                                   }
                                   k1[i] = f0[i];
                                   bf[i] = (float)f0[i];
                               }
                               if (use_lapack) {
                                   __LAPACK_int nn = (__LAPACK_int)N, nrhs = 1, info = 0;
                                   char trans = 'N';
                                   sgetrf_(&nn, &nn, Af, &nn, ipiv, &info);
                                   if (info == 0) sgetrs_(&trans, &nn, &nrhs, Af, &nn, ipiv, bf, &nn, &info);
                                   for (uint32_t i = 0u; i < N; i++) k1[i] = (double)bf[i];
                               } else {
                                   double Ac[33 * 33];
                                   memcpy(Ac, A, (size_t)N * N * sizeof(double));
                                   thvs_react_lu_solve(N, Ac, k1);
                               }
                               double y1s = 0.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   double v = Y[k] + dt_sub * k1[k];
                                   Y1[k] = (v > 0.0 && isfinite(v)) ? v : 0.0;
                                   y1s += Y1[k];
                               }
                               if (y1s > 1e-12) {
                                   for (uint32_t k = 0u; k < K; k++) Y1[k] /= y1s;
                               } else {
                                   for (uint32_t k = 0u; k < K; k++) Y1[k] = Y[k];
                               }
                               double T1 = T + dt_sub * k1[K];
                               if (!(T1 > 50.0) || !isfinite(T1)) T1 = 50.0;
                               if (T1 > 6000.0) T1 = 6000.0;
                               thvs_react_rhs_jac(K, R, nasa7, mw, nf, nr, ar, rt, tb, al, tr, T1, P, Y1, f1, NULL);
                               for (uint32_t i = 0u; i < N; i++) {
                                   k2[i] = f1[i] - 2.0 * k1[i];
                                   bf[i] = (float)k2[i];
                               }
                               if (use_lapack) {
                                   __LAPACK_int nn = (__LAPACK_int)N, nrhs = 1, info = 0;
                                   char trans = 'N';
                                   sgetrs_(&trans, &nn, &nrhs, Af, &nn, ipiv, bf, &nn, &info);
                                   for (uint32_t i = 0u; i < N; i++) k2[i] = (double)bf[i];
                               } else {
                                   thvs_react_lu_solve(N, A, k2);
                               }
                               double ys = 0.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   Y[k] = fmax(Y[k] + dt_sub * (1.5 * k1[k] + 0.5 * k2[k]), 0.0);
                                   ys += Y[k];
                               }
                               for (uint32_t k = 0u; k < K; k++) Y[k] /= fmax(ys, 1e-30);
                               T = fmin(fmax(T + dt_sub * (1.5 * k1[K] + 0.5 * k2[K]), 50.0), 6000.0);
                               // Exact First-Law enthalpy Newton polish on T per substep
                               for (int it = 0; it < 3; it++) {
                                   double hcur = 0.0, cpcur = 0.0;
                                   for (uint32_t k = 0u; k < K; k++) {
                                       const float *a = (T <= (double)nasa7[k * 15u]) ? (nasa7 + k * 15u + 1u) : (nasa7 + k * 15u + 8u);
                                       double cp_r = (((a[4]*T + a[3])*T + a[2])*T + a[1])*T + a[0];
                                       double h_rt = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]/T;
                                       hcur += Y[k] * h_rt * THVS_RU * T / (double)mw[k];
                                       cpcur += Y[k] * cp_r * THVS_RU / (double)mw[k];
                                   }
                                   if (!(cpcur > 1.0)) break;
                                   double dT = (h_init - hcur) / cpcur;
                                   if (dT > 400.0) dT = 400.0;
                                   if (dT < -400.0) dT = -400.0;
                                   T += dT;
                                   if (T < 50.0) T = 50.0;
                                   if (fabs(dT) < 1e-9 * T) break;
                               }
                           }
                           to[b] = (float)T;
                           for (uint32_t k = 0u; k < K; k++) yo[(size_t)b * K + k] = (float)Y[k];
                       }
                   });
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: Chapman-Enskog Transport (MPSGraph + vForce + 10c GCD)
// ---------------------------------------------------------------------------

static int thvs_build_transport_mps(thvs_state *st)
{
    const uint32_t B = st->trans_p.batch, K = st->trans_p.n_species;
    const float *mw = (const float *)st->bin_b[0].contents;
    const float *sig = (const float *)st->bin_b[1].contents;
    const float *eps = (const float *)st->bin_b[2].contents;
    const float *cpr = (const float *)st->bin_b[3].contents;

    float *inve = (float *)malloc(K * 4u);
    float *c_mu_k = (float *)malloc(K * 4u);
    float *c_lam_k = (float *)malloc(K * 4u);
    float *w_a = (float *)malloc((size_t)K * K * 4u);
    float *w_b = (float *)malloc((size_t)K * K * 4u);
    float *inve_jk = (float *)malloc((size_t)K * K * 4u);
    float *c_d_jk = (float *)malloc((size_t)K * K * 4u);
    float *off_mask = (float *)malloc((size_t)K * K * 4u);
    if (!inve || !c_mu_k || !c_lam_k || !w_a || !w_b || !inve_jk || !c_d_jk || !off_mask) {
        free(inve); free(c_mu_k); free(c_lam_k); free(w_a); free(w_b);
        free(inve_jk); free(c_d_jk); free(off_mask);
        return 0;
    }
    for (uint32_t k = 0u; k < K; k++) {
        inve[k] = 1.0f / eps[k];
        c_mu_k[k] = (float)(THVS_C_MU * sqrt((double)mw[k]) / ((double)sig[k] * (double)sig[k]));
        c_lam_k[k] = (float)((1.32 * (double)cpr[k] + 0.45) * THVS_RU / (double)mw[k]);
        for (uint32_t j = 0u; j < K; j++) {
            double r = (double)mw[k] / (double)mw[j];
            w_a[k * K + j] = (float)(1.0 / sqrt(8.0 * (1.0 + r)));
            w_b[k * K + j] = (float)pow((double)mw[j] / (double)mw[k], 0.25);
            double s_jk = 0.5 * ((double)sig[k] + (double)sig[j]);
            double e_jk = sqrt((double)eps[k] * (double)eps[j]);
            double m_red = 2.0 / (1.0 / (double)mw[k] + 1.0 / (double)mw[j]);
            inve_jk[k * K + j] = (float)(1.0 / e_jk);
            c_d_jk[k * K + j] = (float)(THVS_C_D / (sqrt(m_red) * s_jk * s_jk));
            off_mask[k * K + j] = (k == j) ? 0.0f : 1.0f;
        }
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *T_in = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"T"];
    MPSGraphTensor *P_in = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"P"];
    MPSGraphTensor *X_in = [g placeholderWithShape:@[@(B), @(K)] dataType:MPSDataTypeFloat32 name:@"X"];

    #define MKC(ptr, cnt, ...)                                                 \
        [g constantWithData:[NSData dataWithBytes:(ptr) length:(cnt) * 4u]     \
                      shape:(__VA_ARGS__)                                      \
                   dataType:MPSDataTypeFloat32]

    MPSGraphTensor *t_mw = MKC(mw, K, @[@1, @(K)]);
    MPSGraphTensor *t_inve = MKC(inve, K, @[@1, @(K)]);
    MPSGraphTensor *t_cmuk = MKC(c_mu_k, K, @[@1, @(K)]);
    MPSGraphTensor *t_clam = MKC(c_lam_k, K, @[@1, @(K)]);
    MPSGraphTensor *t_wa = MKC(w_a, (size_t)K * K, @[@1, @(K), @(K)]);
    MPSGraphTensor *t_wb = MKC(w_b, (size_t)K * K, @[@1, @(K), @(K)]);
    MPSGraphTensor *t_inve_jk = MKC(inve_jk, (size_t)K * K, @[@1, @(K), @(K)]);
    MPSGraphTensor *t_cd_jk = MKC(c_d_jk, (size_t)K * K, @[@1, @(K), @(K)]);
    MPSGraphTensor *t_off = MKC(off_mask, (size_t)K * K, @[@1, @(K), @(K)]);
    #undef MKC
    free(inve); free(c_mu_k); free(c_lam_k); free(w_a); free(w_b);
    free(inve_jk); free(c_d_jk); free(off_mask);

    // Neufeld Omega22(T*) [B, K]
    MPSGraphTensor *Ts = [g clampWithTensor:[g multiplicationWithPrimaryTensor:T_in secondaryTensor:t_inve name:nil]
                             minValueTensor:[g constantWithScalar:0.3 dataType:MPSDataTypeFloat32]
                             maxValueTensor:[g constantWithScalar:100.0 dataType:MPSDataTypeFloat32]
                                       name:nil];
    MPSGraphTensor *om22 = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:[g constantWithScalar:1.16145 dataType:MPSDataTypeFloat32]
                           secondaryTensor:[g powerWithPrimaryTensor:Ts secondaryTensor:[g constantWithScalar:-0.14874 dataType:MPSDataTypeFloat32] name:nil] name:nil]
        secondaryTensor:[g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.52487 dataType:MPSDataTypeFloat32]
                               secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-0.77320 dataType:MPSDataTypeFloat32] secondaryTensor:Ts name:nil] name:nil] name:nil]
            secondaryTensor:
            [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.16178 dataType:MPSDataTypeFloat32]
                               secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-2.43787 dataType:MPSDataTypeFloat32] secondaryTensor:Ts name:nil] name:nil] name:nil]
            name:nil] name:nil];

    MPSGraphTensor *sqT = [g squareRootWithTensor:T_in name:nil];
    MPSGraphTensor *mu_k = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_cmuk secondaryTensor:sqT name:nil] secondaryTensor:om22 name:nil];
    MPSGraphTensor *lam_k = [g multiplicationWithPrimaryTensor:mu_k secondaryTensor:t_clam name:nil];

    // Wilke viscosity: Phi_ij = w_a * (1 + sqrt(mu_i / mu_j) * w_b)^2
    MPSGraphTensor *mu_i = [g reshapeTensor:mu_k withShape:@[@(B), @(K), @1] name:nil];
    MPSGraphTensor *mu_j = [g reshapeTensor:mu_k withShape:@[@(B), @1, @(K)] name:nil];
    MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inner = [g additionWithPrimaryTensor:c_one secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareRootWithTensor:[g divisionWithPrimaryTensor:mu_i secondaryTensor:mu_j name:nil] name:nil] secondaryTensor:t_wb name:nil] name:nil];
    MPSGraphTensor *Phi = [g multiplicationWithPrimaryTensor:t_wa secondaryTensor:[g multiplicationWithPrimaryTensor:inner secondaryTensor:inner name:nil] name:nil];
    MPSGraphTensor *X_col = [g reshapeTensor:X_in withShape:@[@(B), @(K), @1] name:nil];
    MPSGraphTensor *denom_w = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Phi secondaryTensor:X_col name:nil] withShape:@[@(B), @(K)] name:nil];
    MPSGraphTensor *mu_mix = [g reshapeTensor:[g reductionSumWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:X_in secondaryTensor:mu_k name:nil] secondaryTensor:denom_w name:nil] axis:1 name:nil] withShape:@[@(B)] name:nil];

    // Mathur-Todon-Saxena conductivity: 0.5 * (sum(X*lam) + 1 / sum(X/lam))
    MPSGraphTensor *s1 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:X_in secondaryTensor:lam_k name:nil] axis:1 name:nil];
    MPSGraphTensor *s2 = [g reductionSumWithTensor:[g divisionWithPrimaryTensor:X_in secondaryTensor:lam_k name:nil] axis:1 name:nil];
    MPSGraphTensor *lam_mix = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:s1 secondaryTensor:[g reciprocalWithTensor:s2 name:nil] name:nil] name:nil] withShape:@[@(B)] name:nil];

    // Binary diffusion D_jk [B, K, K] & mixture-averaged D_{k,m} [B, K]
    MPSGraphTensor *T3 = [g reshapeTensor:T_in withShape:@[@(B), @1, @1] name:nil];
    MPSGraphTensor *P3 = [g reshapeTensor:P_in withShape:@[@(B), @1, @1] name:nil];
    MPSGraphTensor *Ts_jk = [g clampWithTensor:[g multiplicationWithPrimaryTensor:T3 secondaryTensor:t_inve_jk name:nil]
                                minValueTensor:[g constantWithScalar:0.3 dataType:MPSDataTypeFloat32]
                                maxValueTensor:[g constantWithScalar:100.0 dataType:MPSDataTypeFloat32]
                                          name:nil];
    MPSGraphTensor *om11 = [g additionWithPrimaryTensor:
        [g multiplicationWithPrimaryTensor:[g constantWithScalar:1.06036 dataType:MPSDataTypeFloat32]
                           secondaryTensor:[g powerWithPrimaryTensor:Ts_jk secondaryTensor:[g constantWithScalar:-0.15610 dataType:MPSDataTypeFloat32] name:nil] name:nil]
        secondaryTensor:[g additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.19300 dataType:MPSDataTypeFloat32]
                               secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-0.47635 dataType:MPSDataTypeFloat32] secondaryTensor:Ts_jk name:nil] name:nil] name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:[g constantWithScalar:1.03587 dataType:MPSDataTypeFloat32]
                                   secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-1.52996 dataType:MPSDataTypeFloat32] secondaryTensor:Ts_jk name:nil] name:nil] name:nil]
                secondaryTensor:
                [g multiplicationWithPrimaryTensor:[g constantWithScalar:1.76474 dataType:MPSDataTypeFloat32]
                                   secondaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-3.89411 dataType:MPSDataTypeFloat32] secondaryTensor:Ts_jk name:nil] name:nil] name:nil]
                name:nil] name:nil] name:nil];
    MPSGraphTensor *T15 = [g multiplicationWithPrimaryTensor:T3 secondaryTensor:[g squareRootWithTensor:T3 name:nil] name:nil];
    MPSGraphTensor *inv_D = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:P3 secondaryTensor:om11 name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:t_cd_jk secondaryTensor:T15 name:nil] name:nil];
    MPSGraphTensor *inv_D_off = [g multiplicationWithPrimaryTensor:inv_D secondaryTensor:t_off name:nil];
    MPSGraphTensor *den_d = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:inv_D_off secondaryTensor:X_col name:nil] withShape:@[@(B), @(K)] name:nil];
    MPSGraphTensor *XW = [g multiplicationWithPrimaryTensor:X_in secondaryTensor:t_mw name:nil];
    MPSGraphTensor *Wmix = [g reductionSumWithTensor:XW axis:1 name:nil];
    MPSGraphTensor *Y_sp = [g divisionWithPrimaryTensor:XW secondaryTensor:Wmix name:nil];
    MPSGraphTensor *dkm = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_one secondaryTensor:Y_sp name:nil]
                                       secondaryTensor:[g maximumWithPrimaryTensor:den_d secondaryTensor:[g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32] name:nil] name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[T_in, P_in, X_in];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(K)] dataType:MPSDataTypeFloat32],
    ];
    if (!thvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[mu_mix, lam_mix, dkm])) return 0;

    MPSGraphTensorData *td_T = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[4] shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_P = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[5] shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_X = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[6] shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mu = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[0] shape:@[@(B)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_lm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[1] shape:@[@(B)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dk = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[2] shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32];
    return thvs_args_bind(&st->mps_a, &st->mps_b, @[td_T, td_P, td_X], @[td_mu, td_lm, td_dk]);
}

static void thvs_trans_base_run(thvs_state *st, int use_vforce)
{
    const uint32_t B = st->trans_p.batch, K = st->trans_p.n_species;
    const float *mw = (const float *)st->bin_b[0].contents;
    const float *sig = (const float *)st->bin_b[1].contents;
    const float *eps = (const float *)st->bin_b[2].contents;
    const float *cpr = (const float *)st->bin_b[3].contents;
    const float *temp = (const float *)st->bin_b[4].contents;
    const float *pres = (const float *)st->bin_b[5].contents;
    const float *X = (const float *)st->bin_b[6].contents;
    float *mu_o = (float *)st->bout_b[0].contents;
    float *lm_o = (float *)st->bout_b[1].contents;
    float *dk_o = (float *)st->bout_b[2].contents;
    const uint32_t nthr = THVS_CPU_THREADS;
    float *ws_all = (float *)st->base_ws;
    const size_t thr_stride = 4096u;

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       float *vf_a = ws_all + tid * thr_stride;
                       float *vf_b = vf_a + 1024u;
                       float *vf_c = vf_b + 1024u;
                       float *vf_d = vf_c + 1024u;
                       double w_a[32 * 32], w_b[32 * 32], inve_jk[32 * 32], cd_jk[32 * 32];
                       for (uint32_t i = 0u; i < K; i++) {
                           for (uint32_t j = 0u; j < K; j++) {
                               w_a[i * K + j] = 1.0 / sqrt(8.0 * (1.0 + (double)mw[i] / (double)mw[j]));
                               w_b[i * K + j] = pow((double)mw[j] / (double)mw[i], 0.25);
                               double sjk = 0.5 * ((double)sig[i] + (double)sig[j]);
                               double ejk = sqrt((double)eps[i] * (double)eps[j]);
                               double mr = 2.0 / (1.0 / (double)mw[i] + 1.0 / (double)mw[j]);
                               inve_jk[i * K + j] = 1.0 / ejk;
                               cd_jk[i * K + j] = THVS_C_D / (sqrt(mr) * sjk * sjk);
                           }
                       }
                       for (uint32_t b = b0; b < b1; b++) {
                           double T = (double)temp[b], P = (double)pres[b];
                           double sqT = sqrt(T), T15 = T * sqT;
                           double mu[32], lam[32], xv[32], xs = 0.0, wmix = 0.0;
                           for (uint32_t k = 0u; k < K; k++) {
                               xv[k] = (double)X[(size_t)b * K + k];
                               xs += xv[k];
                           }
                           for (uint32_t k = 0u; k < K; k++) {
                               xv[k] /= xs;
                               wmix += xv[k] * (double)mw[k];
                           }
                           for (uint32_t k = 0u; k < K; k++) {
                               double Ts = fmin(fmax(T / (double)eps[k], 0.3), 100.0);
                               double om = 1.16145 * pow(Ts, -0.14874) + 0.52487 * exp(-0.77320 * Ts) + 2.16178 * exp(-2.43787 * Ts);
                               mu[k] = THVS_C_MU * sqrt((double)mw[k] * T) / ((double)sig[k] * (double)sig[k] * om);
                               lam[k] = mu[k] * ((1.32 * (double)cpr[k] + 0.45) * THVS_RU / (double)mw[k]);
                           }
                           double mum = 0.0, l1 = 0.0, l2 = 0.0;
                           for (uint32_t i = 0u; i < K; i++) {
                               double den = 0.0;
                               for (uint32_t j = 0u; j < K; j++) {
                                   double t = 1.0 + sqrt(mu[i] / mu[j]) * w_b[i * K + j];
                                   den += xv[j] * w_a[i * K + j] * t * t;
                               }
                               mum += xv[i] * mu[i] / den;
                               l1 += xv[i] * lam[i];
                               l2 += xv[i] / lam[i];
                           }
                           mu_o[b] = (float)mum;
                           lm_o[b] = (float)(0.5 * (l1 + 1.0 / l2));
                           // Binary diffusion symmetric upper triangle
                           double invD[32 * 32];
                           if (use_vforce) {
                               int np = 0;
                               for (uint32_t i = 0u; i < K; i++) {
                                   for (uint32_t j = i; j < K; j++) {
                                       float ts = (float)fmin(fmax(T * inve_jk[i * K + j], 0.3), 100.0);
                                       vf_a[np] = ts;
                                       vf_b[np] = -0.15610f;
                                       np++;
                                   }
                               }
                               vvpowf(vf_c, vf_b, vf_a, &np);
                               for (int q = 0; q < np; q++) vf_b[q] = -0.47635f * vf_a[q];
                               vvexpf(vf_d, vf_b, &np);
                               for (int q = 0; q < np; q++) vf_c[q] = 1.06036f * vf_c[q] + 0.19300f * vf_d[q];
                               for (int q = 0; q < np; q++) vf_b[q] = -1.52996f * vf_a[q];
                               vvexpf(vf_d, vf_b, &np);
                               for (int q = 0; q < np; q++) vf_c[q] += 1.03587f * vf_d[q];
                               for (int q = 0; q < np; q++) vf_b[q] = -3.89411f * vf_a[q];
                               vvexpf(vf_d, vf_b, &np);
                               int idx = 0;
                               for (uint32_t i = 0u; i < K; i++) {
                                   for (uint32_t j = i; j < K; j++) {
                                       double om = (double)vf_c[idx] + 1.76474 * (double)vf_d[idx];
                                       double idv = (P * om) / (cd_jk[i * K + j] * T15);
                                       invD[i * K + j] = idv;
                                       invD[j * K + i] = idv;
                                       idx++;
                                   }
                               }
                           } else {
                               for (uint32_t i = 0u; i < K; i++) {
                                   for (uint32_t j = i; j < K; j++) {
                                       double ts = fmin(fmax(T * inve_jk[i * K + j], 0.3), 100.0);
                                       double om = 1.06036 * pow(ts, -0.15610) +
                                                   0.19300 * exp(-0.47635 * ts) +
                                                   1.03587 * exp(-1.52996 * ts) +
                                                   1.76474 * exp(-3.89411 * ts);
                                       double idv = (P * om) / (cd_jk[i * K + j] * T15);
                                       invD[i * K + j] = idv;
                                       invD[j * K + i] = idv;
                                   }
                               }
                           }
                           for (uint32_t k = 0u; k < K; k++) {
                               double num = 0.0, den = 0.0;
                               for (uint32_t j = 0u; j < K; j++) {
                                   if (j == k) continue;
                                   num += xv[j] * (double)mw[j];
                                   den += xv[j] * invD[k * K + j];
                               }
                               double dkm = (den > 1e-30) ? ((num / wmix) / den) : (1.0 / invD[k * K + k]);
                               dk_o[(size_t)b * K + k] = (float)dkm;
                           }
                       }
                   });
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: NASA CEA Gibbs Equilibrium ($NEWLAPACK + GCD & GCD)
// ---------------------------------------------------------------------------

static void thvs_gibbs_base_run(thvs_state *st, int use_lapack)
{
    const uint32_t B = st->gibbs_p.batch, K = st->gibbs_p.n_species, E = st->gibbs_p.n_elems;
    const uint32_t M = E + 1u, max_it = st->gibbs_p.max_iters;
    const double tol = (double)st->gibbs_p.tol;
    const float *nasa7 = (const float *)st->bin_b[0].contents;
    const float *em = (const float *)st->bin_b[1].contents;
    const float *temp = (const float *)st->bin_b[2].contents;
    const float *pres = (const float *)st->bin_b[3].contents;
    const float *bel = (const float *)st->bin_b[4].contents;
    float *no = (float *)st->bout_b[0].contents;
    const uint32_t nthr = THVS_CPU_THREADS;

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       double g0[32], ln_n[32], n[32], mu[32], dln[32];
                       double A[10 * 10], Ad[10 * 10], rhs[10];
                       __LAPACK_int ipiv[10];
                       for (uint32_t b = b0; b < b1; b++) {
                           double T = (double)temp[b], P = (double)pres[b];
                           double lnT = log(T), invT = 1.0 / T, lnP = log(P / THVS_PREF);
                           double bval[8], bsum = 0.0, bmax = 1.0;
                           for (uint32_t e = 0u; e < E; e++) {
                               bval[e] = (double)bel[(size_t)b * E + e];
                               bsum += bval[e];
                               if (bval[e] > bmax) bmax = bval[e];
                           }
                           for (uint32_t k = 0u; k < K; k++) {
                               const float *a = (T <= (double)nasa7[k * 15u]) ? (nasa7 + k * 15u + 1u) : (nasa7 + k * 15u + 8u);
                               double h = ((((a[4]*0.2*T + a[3]*0.25)*T + a[2]/3.0)*T + a[1]*0.5)*T + a[0]) + a[5]*invT;
                               double s = (((a[4]*0.25*T + a[3]/3.0)*T + a[2]*0.5)*T + a[1])*T + a[0]*lnT + a[6];
                               g0[k] = h - s;
                           }
                           double ntot = 0.5 * bsum, ln_ntot = log(ntot);
                           for (uint32_t k = 0u; k < K; k++) {
                               n[k] = ntot / (double)K;
                               ln_n[k] = log(n[k]);
                           }
                           for (uint32_t it = 0u; it < max_it; it++) {
                               double sum_n = 0.0, sum_nmu = 0.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   mu[k] = g0[k] + (ln_n[k] - ln_ntot) + lnP;
                                   sum_n += n[k];
                                   sum_nmu += n[k] * mu[k];
                               }
                               memset(A, 0, sizeof A);
                               for (uint32_t e = 0u; e < E; e++) {
                                   double re = 0.0, rmu = 0.0;
                                   for (uint32_t k = 0u; k < K; k++) {
                                       double aek = (double)em[e * K + k];
                                       if (aek == 0.0) continue;
                                       re += aek * n[k];
                                       rmu += aek * n[k] * mu[k];
                                   }
                                   for (uint32_t f = e; f < E; f++) {
                                       double s = 0.0;
                                       for (uint32_t k = 0u; k < K; k++) s += (double)em[e * K + k] * (double)em[f * K + k] * n[k];
                                       A[e * M + f] = s;
                                       A[f * M + e] = s;
                                   }
                                   A[e * M + E] = re;
                                   A[E * M + e] = re;
                                   rhs[e] = (bval[e] - re) + rmu;
                               }
                               A[E * M + E] = sum_n - ntot;
                               rhs[E] = (ntot - sum_n) + sum_nmu;
                               if (use_lapack) {
                                   for (uint32_t i = 0u; i < M; i++) {
                                       for (uint32_t j = 0u; j < M; j++) Ad[j * M + i] = A[i * M + j];
                                   }
                                   __LAPACK_int nn = (__LAPACK_int)M, nrhs = 1, info = 0;
                                   dgesv_(&nn, &nrhs, Ad, &nn, ipiv, rhs, &nn, &info);
                                   if (info != 0) break;
                               } else {
                                   thvs_react_lu_solve(M, A, rhs);
                               }
                               double dln_nt = rhs[E];
                               double max_maj = fabs(dln_nt);
                               double lam2 = 1.0, max_kkt = 0.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   double pi_dot = 0.0;
                                   for (uint32_t e = 0u; e < E; e++) pi_dot += (double)em[e * K + k] * rhs[e];
                                   double dk = pi_dot + dln_nt - mu[k];
                                   dln[k] = dk;
                                   double xk = n[k] / ntot;
                                   if (xk > 1e-8) {
                                       if (fabs(dk) > max_maj) max_maj = fabs(dk);
                                   } else if (dk > 0.0) {
                                       double den = dk - dln_nt;
                                       if (den > 1e-12) {
                                           double cap = fabs((-log(fmax(xk, 1e-30)) - 9.21034037) / den);
                                           if (cap < lam2) lam2 = cap;
                                       }
                                   }
                                   if (xk > 1e-10) {
                                       double ak = fabs(mu[k] - pi_dot);
                                       if (ak > max_kkt) max_kkt = ak;
                                   }
                               }
                               double eres = 0.0;
                               for (uint32_t e = 0u; e < E; e++) {
                                   double re = 0.0;
                                   for (uint32_t k = 0u; k < K; k++) re += (double)em[e * K + k] * n[k];
                                   double d = fabs(re - bval[e]) / (bmax + 1e-12);
                                   if (d > eres) eres = d;
                               }
                               if (eres < tol && fabs(sum_n - ntot) / (ntot + 1e-30) < tol &&
                                   max_kkt < tol && fabs(dln_nt) < tol) break;
                               double lam1 = (max_maj > 2.0) ? (2.0 / max_maj) : 1.0;
                               double lam = fmin(fmax(fmin(lam1, lam2), 1e-4), 1.0);
                               ln_ntot = fmin(fmax(ln_ntot + lam * dln_nt, -50.0), 50.0);
                               ntot = exp(ln_ntot);
                               double min_ln = ln_ntot - 42.0;
                               for (uint32_t k = 0u; k < K; k++) {
                                   ln_n[k] = fmin(fmax(ln_n[k] + lam * dln[k], min_ln), ln_ntot + 2.0);
                                   n[k] = exp(ln_n[k]);
                               }
                           }
                           for (uint32_t k = 0u; k < K; k++) no[(size_t)b * K + k] = (float)n[k];
                       }
                   });
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Gray Enclosure Radiosity (MPSGraph + $NEWLAPACK + GCD)
// ---------------------------------------------------------------------------

static int thvs_build_rad_mps(thvs_state *st)
{
    const uint32_t B = st->rad_p.batch, N = st->rad_p.n_surf;
    const float *vf = (const float *)st->bin_b[0].contents;
    const float *eps = (const float *)st->bin_b[2].contents;
    const uint32_t *bct = (const uint32_t *)st->bin_b[3].contents;
    const float *bcv = (const float *)st->bin_b[4].contents;

    // Precompute dimensionless rho [B, N, 1] and rhs [B, N, 1] + scale E_ref [B, 1]
    // so MPSGraph solves exact linear M_b * J_b = rhs_b via batched inverseOfTensor + matmul!
    float *rho = (float *)malloc((size_t)B * N * 4u);
    float *rhs = (float *)malloc((size_t)B * N * 4u);
    float *eref = (float *)malloc((size_t)B * 4u);
    float *eye = (float *)calloc((size_t)N * N, 4u);
    if (!rho || !rhs || !eref || !eye) {
        free(rho); free(rhs); free(eref); free(eye);
        return 0;
    }
    for (uint32_t i = 0u; i < N; i++) eye[i * N + i] = 1.0f;
    for (uint32_t b = 0u; b < B; b++) {
        double ts = 0.0; uint32_t tc = 0u;
        for (uint32_t i = 0u; i < N; i++) {
            if (bct[b * N + i] == 0u) { ts += (double)bcv[b * N + i]; tc++; }
        }
        double tr = tc > 0u ? (ts / (double)tc) : 300.0;
        double er = THVS_SIGMA * tr * tr * tr * tr;
        eref[b] = (float)er;
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t bt = bct[b * N + i];
            float ei = eps[b * N + i];
            if (bt == 0u) {
                rho[b * N + i] = 1.0f - ei;
                double ti = (double)bcv[b * N + i] / tr;
                rhs[b * N + i] = (float)((double)ei * ti * ti * ti * ti);
            } else {
                rho[b * N + i] = 1.0f;
                rhs[b * N + i] = (float)((double)bcv[b * N + i] / er);
            }
        }
    }
    st->mps_extra[0] = thvs_alloc_shared((size_t)B * N * 4u);
    st->mps_extra[1] = thvs_alloc_shared((size_t)B * N * 4u);
    st->mps_extra[2] = thvs_alloc_shared((size_t)B * 4u);
    if (!st->mps_extra[0] || !st->mps_extra[1] || !st->mps_extra[2]) {
        free(rho); free(rhs); free(eref); free(eye);
        return 0;
    }
    memcpy(st->mps_extra[0].contents, rho, (size_t)B * N * 4u);
    memcpy(st->mps_extra[1].contents, rhs, (size_t)B * N * 4u);
    memcpy(st->mps_extra[2].contents, eref, (size_t)B * 4u);
    free(rho); free(rhs); free(eref);

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *F_in = [g placeholderWithShape:@[@1, @(N), @(N)] dataType:MPSDataTypeFloat32 name:@"F"];
    MPSGraphTensor *RHO_in = [g placeholderWithShape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32 name:@"rho"];
    MPSGraphTensor *RHS_in = [g placeholderWithShape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32 name:@"rhs"];
    MPSGraphTensor *EREF_in = [g placeholderWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32 name:@"eref"];
    MPSGraphTensor *t_eye = [g constantWithData:[NSData dataWithBytes:eye length:(size_t)N * N * 4u]
                                          shape:@[@1, @(N), @(N)]
                                       dataType:MPSDataTypeFloat32];
    free(eye);
    (void)vf;

    MPSGraphTensor *M_mat = [g subtractionWithPrimaryTensor:t_eye
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:RHO_in secondaryTensor:F_in name:nil]
                                                       name:nil];
    MPSGraphTensor *M_inv = [g inverseOfTensor:M_mat name:nil];
    MPSGraphTensor *Jt_col = [g matrixMultiplicationWithPrimaryTensor:M_inv secondaryTensor:RHS_in name:nil];
    MPSGraphTensor *Gt_col = [g matrixMultiplicationWithPrimaryTensor:F_in secondaryTensor:Jt_col name:nil];
    MPSGraphTensor *Jt = [g reshapeTensor:Jt_col withShape:@[@(B), @(N)] name:nil];
    MPSGraphTensor *Gt = [g reshapeTensor:Gt_col withShape:@[@(B), @(N)] name:nil];
    MPSGraphTensor *J_out = [g multiplicationWithPrimaryTensor:Jt secondaryTensor:EREF_in name:nil];
    MPSGraphTensor *Q_out = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:Jt secondaryTensor:Gt name:nil] secondaryTensor:EREF_in name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[F_in, RHO_in, RHS_in, EREF_in];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@1, @(N), @(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @1] dataType:MPSDataTypeFloat32],
    ];
    if (!thvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[J_out, Q_out])) return 0;

    MPSGraphTensorData *td_F = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[0] shape:@[@1, @(N), @(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_extra[0] shape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_extra[1] shape:@[@(B), @(N), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_extra[2] shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_J = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[0] shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_Q = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[1] shape:@[@(B), @(N)] dataType:MPSDataTypeFloat32];
    return thvs_args_bind(&st->mps_a, &st->mps_b, @[td_F, td_r, td_b, td_e], @[td_J, td_Q]);
}

static void thvs_rad_base_run(thvs_state *st, int use_lapack)
{
    const uint32_t B = st->rad_p.batch, N = st->rad_p.n_surf;
    const float *vf = (const float *)st->bin_b[0].contents;
    const float *eps = (const float *)st->bin_b[2].contents;
    const uint32_t *bct = (const uint32_t *)st->bin_b[3].contents;
    const float *bcv = (const float *)st->bin_b[4].contents;
    float *jo = (float *)st->bout_b[0].contents;
    float *qo = (float *)st->bout_b[1].contents;
    float *to = (float *)st->bout_b[2].contents;
    const uint32_t nthr = THVS_CPU_THREADS;
    const size_t n2 = (size_t)N * N;
    const size_t thr_floats = n2 + 4u * (size_t)N;
    float *ws_all = (float *)st->base_ws;

    dispatch_apply((size_t)nthr,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t b0 = (uint32_t)((size_t)B * tid / nthr);
                       uint32_t b1 = (uint32_t)((size_t)B * (tid + 1u) / nthr);
                       float *M = ws_all + tid * thr_floats;
                       float *rhs = M + n2;
                       float *J = rhs + N;
                       float *G = J + N;
                       __LAPACK_int ipiv[512];
                       for (uint32_t b = b0; b < b1; b++) {
                           double ts = 0.0; uint32_t tc = 0u;
                           for (uint32_t i = 0u; i < N; i++) {
                               if (bct[b * N + i] == 0u) { ts += (double)bcv[b * N + i]; tc++; }
                           }
                           double tr = tc > 0u ? (ts / (double)tc) : 300.0;
                           double er = THVS_SIGMA * tr * tr * tr * tr;
                           for (uint32_t i = 0u; i < N; i++) {
                               uint32_t bt = bct[b * N + i];
                               float ei = eps[b * N + i];
                               float ri = (bt == 0u) ? (1.0f - ei) : 1.0f;
                               if (use_lapack) {
                                   // Column-major M[j * N + i] = delta_ij - ri * F[i * N + j]
                                   for (uint32_t j = 0u; j < N; j++) {
                                       M[(size_t)j * N + i] = (i == j ? 1.0f : 0.0f) - ri * vf[(size_t)i * N + j];
                                   }
                               } else {
                                   for (uint32_t j = 0u; j < N; j++) {
                                       M[(size_t)i * N + j] = (i == j ? 1.0f : 0.0f) - ri * vf[(size_t)i * N + j];
                                   }
                               }
                               if (bt == 0u) {
                                   double ti = (double)bcv[b * N + i] / tr;
                                   rhs[i] = (float)((double)ei * ti * ti * ti * ti);
                               } else {
                                   rhs[i] = (float)((double)bcv[b * N + i] / er);
                               }
                           }
                           if (use_lapack) {
                               memcpy(J, rhs, (size_t)N * 4u);
                               __LAPACK_int nn = (__LAPACK_int)N, nrhs = 1, info = 0;
                               sgesv_(&nn, &nrhs, M, &nn, ipiv, J, &nn, &info);
                               cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)N, (int)N,
                                           1.0f, vf, (int)N, J, 1, 0.0f, G, 1);
                           } else {
                               // Scalar row-major pivoted LU
                               uint32_t piv[512];
                               for (uint32_t i = 0u; i < N; i++) piv[i] = i;
                               for (uint32_t k = 0u; k < N; k++) {
                                   uint32_t p = k;
                                   float mx = fabsf(M[(size_t)k * N + k]);
                                   for (uint32_t i = k + 1u; i < N; i++) {
                                       float v = fabsf(M[(size_t)i * N + k]);
                                       if (v > mx) { mx = v; p = i; }
                                   }
                                   if (p != k) {
                                       uint32_t tp = piv[k]; piv[k] = piv[p]; piv[p] = tp;
                                       for (uint32_t j = 0u; j < N; j++) {
                                           float t = M[(size_t)k * N + j];
                                           M[(size_t)k * N + j] = M[(size_t)p * N + j];
                                           M[(size_t)p * N + j] = t;
                                       }
                                   }
                                   float akk = M[(size_t)k * N + k];
                                   for (uint32_t i = k + 1u; i < N; i++) {
                                       float f = M[(size_t)i * N + k] / akk;
                                       M[(size_t)i * N + k] = f;
                                       for (uint32_t j = k + 1u; j < N; j++) {
                                           M[(size_t)i * N + j] -= f * M[(size_t)k * N + j];
                                       }
                                   }
                               }
                               for (uint32_t i = 0u; i < N; i++) {
                                   double s = (double)rhs[piv[i]];
                                   for (uint32_t j = 0u; j < i; j++) s -= (double)M[(size_t)i * N + j] * (double)J[j];
                                   J[i] = (float)s;
                               }
                               for (uint32_t ii = N; ii > 0u; ii--) {
                                   uint32_t i = ii - 1u;
                                   double s = (double)J[i];
                                   for (uint32_t j = i + 1u; j < N; j++) s -= (double)M[(size_t)i * N + j] * (double)J[j];
                                   J[i] = (float)(s / (double)M[(size_t)i * N + i]);
                               }
                               for (uint32_t i = 0u; i < N; i++) {
                                   double s = 0.0;
                                   for (uint32_t j = 0u; j < N; j++) s += (double)vf[(size_t)i * N + j] * (double)J[j];
                                   G[i] = (float)s;
                               }
                           }
                           for (uint32_t i = 0u; i < N; i++) {
                               double jp = (double)J[i] * er;
                               double qp = ((double)J[i] - (double)G[i]) * er;
                               jo[(size_t)b * N + i] = (float)jp;
                               qo[(size_t)b * N + i] = (float)qp;
                               uint32_t bt = bct[b * N + i];
                               if (bt == 0u) {
                                   to[(size_t)b * N + i] = bcv[b * N + i];
                               } else {
                                   double ei = (double)eps[b * N + i];
                                   double eb = (double)J[i] + ((1.0 - ei) / ei) * ((double)bcv[b * N + i] / er);
                                   to[(size_t)b * N + i] = (float)(tr * sqrt(sqrt(fmax(eb, 1e-12))));
                               }
                           }
                       }
                   });
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers & Timing Harness (info = NULL in timed loops!)
// ---------------------------------------------------------------------------

static bm_status thvs_run_ours(thvs_state *st)
{
    switch (st->kind) {
    case THVS_VLE:
        return bm_gpu_thermo_vle_flash_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_buf(st->in_b[5]), thvs_buf(st->in_b[6]), thvs_buf(st->out_b[0]),
            thvs_buf(st->out_b[1]), thvs_buf(st->out_b[2]), thvs_null_buf(),
            thvs_null_buf(), thvs_null_buf(), &st->vle_p, NULL);
    case THVS_CHEM:
        return bm_gpu_thermo_chem_rates_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_buf(st->in_b[5]), thvs_buf(st->in_b[6]), thvs_buf(st->in_b[7]),
            thvs_buf(st->in_b[8]), thvs_buf(st->in_b[9]), thvs_buf(st->in_b[10]),
            thvs_buf(st->in_b[11]), thvs_buf(st->out_b[0]), thvs_null_buf(),
            thvs_null_buf(), thvs_null_buf(), thvs_null_buf(), thvs_null_buf(),
            &st->chem_p, NULL);
    case THVS_REACTOR:
        return bm_gpu_thermo_reactor_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_buf(st->in_b[5]), thvs_buf(st->in_b[6]), thvs_buf(st->in_b[7]),
            thvs_buf(st->in_b[8]), thvs_buf(st->in_b[9]), thvs_buf(st->in_b[10]),
            thvs_buf(st->in_b[11]), thvs_buf(st->out_b[0]), thvs_null_buf(),
            thvs_buf(st->out_b[1]), thvs_null_buf(), &st->react_p, NULL);
    case THVS_TRANSPORT:
        return bm_gpu_thermo_transport_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_buf(st->in_b[5]), thvs_buf(st->in_b[6]), thvs_null_buf(),
            thvs_buf(st->out_b[0]), thvs_buf(st->out_b[1]), thvs_buf(st->out_b[2]),
            thvs_null_buf(), thvs_null_buf(), &st->trans_p, NULL);
    case THVS_GIBBS:
        return bm_gpu_thermo_gibbs_eq_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_null_buf(), thvs_buf(st->out_b[0]), thvs_null_buf(),
            thvs_null_buf(), thvs_null_buf(), thvs_null_buf(), &st->gibbs_p, NULL);
    case THVS_RADIOSITY:
        return bm_gpu_thermo_radiosity_f32(
            st->ctx, thvs_buf(st->in_b[0]), thvs_buf(st->in_b[1]),
            thvs_buf(st->in_b[2]), thvs_buf(st->in_b[3]), thvs_buf(st->in_b[4]),
            thvs_null_buf(), thvs_null_buf(), thvs_buf(st->out_b[0]),
            thvs_buf(st->out_b[1]), thvs_buf(st->out_b[2]), thvs_null_buf(),
            &st->rad_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status thvs_run_base_cand(thvs_state *st, thvs_cand c)
{
    @autoreleasepool {
        if (c == THC_MPSG_EX_L1 || c == THC_MPSG_EX_L0 ||
            c == THC_MPSG_L1 || c == THC_MPSG_L0) {
            if (!st->has_mps) return BM_ERR_UNSUPPORTED;
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_thvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            thvs_encode_bundle(mcb, &st->mps_b, &st->mps_a, c);
            return thvs_wait_mps_cb(mcb);
        }
        switch (st->kind) {
        case THVS_VLE:
            thvs_vle_base_run(st, c == THC_VFORCE_10C);
            return BM_OK;
        case THVS_CHEM:
            thvs_chem_base_run(st, c == THC_VFORCE_10C);
            return BM_OK;
        case THVS_REACTOR:
            thvs_react_base_run(st, c == THC_LAPACK_10C);
            return BM_OK;
        case THVS_TRANSPORT:
            thvs_trans_base_run(st, c == THC_VFORCE_10C);
            return BM_OK;
        case THVS_GIBBS:
            thvs_gibbs_base_run(st, c == THC_LAPACK_10C);
            return BM_OK;
        case THVS_RADIOSITY:
            thvs_rad_base_run(st, c == THC_LAPACK_10C);
            return BM_OK;
        }
        return BM_ERR_ARG;
    }
}

static bm_status thvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    thvs_state *st = (thvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? thvs_run_ours(st)
                                        : thvs_run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void thvs_check_f32_arr(const float *got, const float *ref, size_t n,
                               double rtol, double atol, int *pass_out,
                               double *err_out)
{
    int ok = 1;
    double max_rel = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            ok = 0;
            max_rel = INFINITY;
            break;
        }
        double denom = fabs(r) + atol;
        double e = fabs(g - r) / (denom > 1e-30 ? denom : 1.0);
        if (e > max_rel) max_rel = e;
        if (fabs(g - r) > rtol * fabs(r) + atol) ok = 0;
    }
    *pass_out = ok;
    *err_out = max_rel;
}

bm_status vs_thermo_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    @autoreleasepool {
        bm_status ms = thvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        thvs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "thermo.hetero.vle_flash.f32") == 0) {
            kind = THVS_VLE; want_dims = 2;
        } else if (strcmp(request->name, "thermo.hetero.chem_rates.f32") == 0) {
            kind = THVS_CHEM; want_dims = 3;
        } else if (strcmp(request->name, "thermo.hetero.reactor.f32") == 0) {
            kind = THVS_REACTOR; want_dims = 3;
        } else if (strcmp(request->name, "thermo.hetero.transport.f32") == 0) {
            kind = THVS_TRANSPORT; want_dims = 2;
        } else if (strcmp(request->name, "thermo.hetero.gibbs_eq.f32") == 0) {
            kind = THVS_GIBBS; want_dims = 3;
        } else if (strcmp(request->name, "thermo.hetero.radiosity.f32") == 0) {
            kind = THVS_RADIOSITY; want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown thermo case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dims", request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "dimension %d out of uint32 bounds", i);
                return BM_ERR_ARG;
            }
        }

        thvs_state *st = (thvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "OOM allocating thermo state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        ms = bm_gpu_thermo_create((__bridge void *)g_thvs_dev,
                                  (__bridge void *)g_thvs_q, BM_THERMO_HETERO,
                                  &st->ctx, message, message_size);
        if (ms != BM_OK) {
            thvs_state_free(st);
            return ms;
        }

        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        uint64_t rng = 0x5172CAFEBEEFull;

        if (kind == THVS_VLE) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t C = (uint32_t)request->dims[1];
            if (C < 1u || C > BM_THERMO_MAX_SPECIES || B > 2000000u) {
                snprintf(message, message_size, "vle_flash requires 1<=C<=32, B<=2M");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bc4 = (size_t)B * C * 4u, b4 = (size_t)B * 4u;
            const size_t cc4 = (size_t)C * C * 4u, c4 = (size_t)C * 4u;
            const size_t ws_b = (size_t)THVS_CPU_THREADS * 128u * 4u;
            const size_t ram = 2u * (3u * c4 + cc4 + 3u * b4 + 3u * bc4) + ws_b + b4 + 2u * bc4;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "vle_flash exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->vle_p = (bm_thermo_vle_params){
                .batch = B, .n_comp = C, .eos = BM_THERMO_EOS_PR,
                .max_iters = 120u, .tol = 1e-5f};
            st->in_b[0] = thvs_alloc_shared(c4); st->in_b[1] = thvs_alloc_shared(c4);
            st->in_b[2] = thvs_alloc_shared(c4); st->in_b[3] = thvs_alloc_shared(cc4);
            st->in_b[4] = thvs_alloc_shared(b4); st->in_b[5] = thvs_alloc_shared(b4);
            st->in_b[6] = thvs_alloc_shared(bc4);
            st->out_b[0] = thvs_alloc_shared(b4); st->out_b[1] = thvs_alloc_shared(bc4);
            st->out_b[2] = thvs_alloc_shared(bc4);
            st->bin_b[0] = thvs_alloc_shared(c4); st->bin_b[1] = thvs_alloc_shared(c4);
            st->bin_b[2] = thvs_alloc_shared(c4); st->bin_b[3] = thvs_alloc_shared(cc4);
            st->bin_b[4] = thvs_alloc_shared(b4); st->bin_b[5] = thvs_alloc_shared(b4);
            st->bin_b[6] = thvs_alloc_shared(bc4);
            st->bout_b[0] = thvs_alloc_shared(b4); st->bout_b[1] = thvs_alloc_shared(bc4);
            st->bout_b[2] = thvs_alloc_shared(bc4);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(b4);
            ref1 = (float *)malloc(bc4);
            ref2 = (float *)malloc(bc4);
            if (!st->in_b[0] || !st->in_b[1] || !st->in_b[2] || !st->in_b[3] ||
                !st->in_b[4] || !st->in_b[5] || !st->in_b[6] || !st->out_b[0] ||
                !st->out_b[1] || !st->out_b[2] || !st->bin_b[0] || !st->bin_b[1] ||
                !st->bin_b[2] || !st->bin_b[3] || !st->bin_b[4] || !st->bin_b[5] ||
                !st->bin_b[6] || !st->bout_b[0] || !st->bout_b[1] || !st->bout_b[2] ||
                !st->base_ws || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing vle_flash");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *tc = st->in_b[0].contents, *pc = st->in_b[1].contents;
            float *om = st->in_b[2].contents, *kj = st->in_b[3].contents;
            for (uint32_t i = 0u; i < C; i++) {
                float u = (C > 1u) ? ((float)i / (float)(C - 1u)) : 0.0f;
                tc[i] = 190.5f + 370.0f * u;
                pc[i] = 4.6e6f - 2.1e6f * u;
                om[i] = 0.0115f + 0.36f * u;
            }
            for (uint32_t i = 0u; i < C; i++) {
                for (uint32_t j = 0u; j < C; j++) {
                    kj[i * C + j] = (i == j) ? 0.0f : 0.025f;
                }
            }
            float *tp = st->in_b[4].contents, *pr = st->in_b[5].contents, *zf = st->in_b[6].contents;
            for (uint32_t b = 0u; b < B; b++) {
                tp[b] = (float)(245.0 + 95.0 * thvs_u01(&rng));
                pr[b] = (float)(1.5e6 + 2.2e6 * thvs_u01(&rng));
                float zs = 0.0f;
                for (uint32_t i = 0u; i < C; i++) {
                    float v = (float)(0.08 + thvs_u01(&rng) * (i == 0u ? 3.0 : 1.0));
                    zf[(size_t)b * C + i] = v;
                    zs += v;
                }
                for (uint32_t i = 0u; i < C; i++) zf[(size_t)b * C + i] /= zs;
            }
            for (int i = 0; i < 7; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, st->in_b[i].length);
            }
            ms = bm_cpu_thermo_vle_flash_f32(tc, pc, om, kj, tp, pr, zf, ref0,
                                             ref1, ref2, NULL, NULL, NULL,
                                             &st->vle_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "vle ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
        } else if (kind == THVS_CHEM) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t K = (uint32_t)request->dims[1];
            const uint32_t R = (uint32_t)request->dims[2];
            if (K < 2u || K > BM_THERMO_MAX_SPECIES || R < 1u || R > BM_THERMO_MAX_RXNS || B > 2000000u) {
                snprintf(message, message_size, "chem_rates requires 2<=K<=32, 1<=R<=256, B<=2M");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bk4 = (size_t)B * K * 4u, b4 = (size_t)B * 4u;
            const size_t br4 = (size_t)B * R * 4u;
            const size_t rk4 = (size_t)R * K * 4u, ws_b = (size_t)THVS_CPU_THREADS * 512u * 4u;
            const size_t ram = 2u * (2u * b4 + 2u * bk4 + 3u * rk4 + K * 64u + R * 64u) + ws_b + bk4 + 8u * br4;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "chem_rates exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->chem_p = (bm_thermo_chem_params){.batch = B, .n_species = K, .n_rxns = R};
            size_t isz[12] = {K * 15u * 4u, K * 4u, rk4, rk4, R * 3u * 4u, R * 4u,
                              rk4, R * 3u * 4u, R * 4u * 4u, b4, b4, bk4};
            int ok_a = 1;
            for (int i = 0; i < 12; i++) {
                st->in_b[i] = thvs_alloc_shared(isz[i]);
                st->bin_b[i] = thvs_alloc_shared(isz[i]);
                if (!st->in_b[i] || !st->bin_b[i]) ok_a = 0;
            }
            st->out_b[0] = thvs_alloc_shared(bk4);
            st->bout_b[0] = thvs_alloc_shared(bk4);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(bk4);
            if (!ok_a || !st->out_b[0] || !st->bout_b[0] || !st->base_ws || !ref0) {
                free(ref0);
                snprintf(message, message_size, "OOM preparing chem_rates");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            thvs_fill_mech(K, R, st->in_b[0].contents, st->in_b[1].contents,
                           st->in_b[2].contents, st->in_b[3].contents,
                           st->in_b[4].contents, st->in_b[5].contents,
                           st->in_b[6].contents, st->in_b[7].contents,
                           st->in_b[8].contents, &rng);
            float *tp = st->in_b[9].contents, *pr = st->in_b[10].contents, *ym = st->in_b[11].contents;
            for (uint32_t b = 0u; b < B; b++) {
                tp[b] = (float)(850.0 + 1450.0 * thvs_u01(&rng));
                pr[b] = (float)(8e4 + 4e5 * thvs_u01(&rng));
                float ys = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    float v = (float)(0.02 + thvs_u01(&rng));
                    ym[(size_t)b * K + k] = v;
                    ys += v;
                }
                for (uint32_t k = 0u; k < K; k++) ym[(size_t)b * K + k] /= ys;
            }
            for (int i = 0; i < 12; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            }
            ms = bm_cpu_thermo_chem_rates_f32(
                st->in_b[0].contents, st->in_b[1].contents, st->in_b[2].contents,
                st->in_b[3].contents, st->in_b[4].contents, st->in_b[5].contents,
                st->in_b[6].contents, st->in_b[7].contents, st->in_b[8].contents,
                tp, pr, ym, ref0, NULL, NULL, NULL, NULL, NULL, &st->chem_p, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "chem_rates ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
            st->has_mps = thvs_build_chem_mps(st);
        } else if (kind == THVS_REACTOR) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t K = (uint32_t)request->dims[1];
            const uint32_t n_sub = (uint32_t)request->dims[2];
            const uint32_t R = (K * 2u <= 32u) ? (K * 2u) : 32u;
            if (K < 2u || K > BM_THERMO_MAX_SPECIES || n_sub < 1u || n_sub > 1024u || B > 500000u) {
                snprintf(message, message_size, "reactor requires 2<=K<=32, 1<=n_sub<=1024");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bk4 = (size_t)B * K * 4u, b4 = (size_t)B * 4u, rk4 = (size_t)R * K * 4u;
            const size_t ram = 2u * (3u * b4 + 2u * bk4 + 3u * rk4 + K * 64u + R * 64u) + b4 + bk4;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "reactor exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->react_p = (bm_thermo_reactor_params){
                .batch = B, .n_species = K, .n_rxns = R, .n_sub = n_sub,
                .mode = BM_THERMO_REACTOR_CONST_P, .dt = 2e-6f};
            size_t isz[12] = {K * 15u * 4u, K * 4u, rk4, rk4, R * 3u * 4u, R * 4u,
                              rk4, R * 3u * 4u, R * 4u * 4u, b4, b4, bk4};
            int ok_a = 1;
            for (int i = 0; i < 12; i++) {
                st->in_b[i] = thvs_alloc_shared(isz[i]);
                st->bin_b[i] = thvs_alloc_shared(isz[i]);
                if (!st->in_b[i] || !st->bin_b[i]) ok_a = 0;
            }
            st->out_b[0] = thvs_alloc_shared(b4); st->out_b[1] = thvs_alloc_shared(bk4);
            st->bout_b[0] = thvs_alloc_shared(b4); st->bout_b[1] = thvs_alloc_shared(bk4);
            ref0 = (float *)malloc(b4);
            ref1 = (float *)malloc(bk4);
            if (!ok_a || !st->out_b[0] || !st->out_b[1] || !st->bout_b[0] ||
                !st->bout_b[1] || !ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM preparing reactor");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            thvs_fill_mech(K, R, st->in_b[0].contents, st->in_b[1].contents,
                           st->in_b[2].contents, st->in_b[3].contents,
                           st->in_b[4].contents, st->in_b[5].contents,
                           st->in_b[6].contents, st->in_b[7].contents,
                           st->in_b[8].contents, &rng);
            float *tp = st->in_b[9].contents, *pr = st->in_b[10].contents, *ym = st->in_b[11].contents;
            for (uint32_t b = 0u; b < B; b++) {
                tp[b] = (float)(1150.0 + 350.0 * thvs_u01(&rng));
                pr[b] = (float)(101325.0 * (1.0 + 1.5 * thvs_u01(&rng)));
                float ys = 0.0f;
                const uint32_t bath = (K > 8u) ? 8u : 2u;
                for (uint32_t k = 0u; k < K; k++) {
                    float v = (k == 0u) ? 0.025f
                            : ((k == 1u) ? 0.20f
                            : ((k == bath) ? 0.774f
                            : ((k >= 9u) ? 0.002f : 1e-5f)));
                    v *= (float)(0.8 + 0.4 * thvs_u01(&rng));
                    ym[(size_t)b * K + k] = v;
                    ys += v;
                }
                for (uint32_t k = 0u; k < K; k++) ym[(size_t)b * K + k] /= ys;
            }
            for (int i = 0; i < 12; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            }
            ms = bm_cpu_thermo_reactor_f32(
                st->in_b[0].contents, st->in_b[1].contents, st->in_b[2].contents,
                st->in_b[3].contents, st->in_b[4].contents, st->in_b[5].contents,
                st->in_b[6].contents, st->in_b[7].contents, st->in_b[8].contents,
                tp, pr, ym, ref0, NULL, ref1, NULL, &st->react_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "reactor ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
        } else if (kind == THVS_TRANSPORT) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t K = (uint32_t)request->dims[1];
            if (K < 2u || K > BM_THERMO_MAX_SPECIES || B > 2000000u) {
                snprintf(message, message_size, "transport requires 2<=K<=32, B<=2M");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bk4 = (size_t)B * K * 4u, b4 = (size_t)B * 4u, k4 = (size_t)K * 4u;
            const size_t ws_b = (size_t)THVS_CPU_THREADS * 4096u * 4u;
            const size_t ram = 2u * (4u * k4 + 4u * b4 + 2u * bk4) + ws_b + 2u * b4 + bk4;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "transport exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->trans_p = (bm_thermo_transport_params){
                .batch = B, .n_species = K, .cond_rule = BM_THERMO_COND_MATHUR};
            size_t isz[7] = {k4, k4, k4, k4, b4, b4, bk4};
            int ok_a = 1;
            for (int i = 0; i < 7; i++) {
                st->in_b[i] = thvs_alloc_shared(isz[i]);
                st->bin_b[i] = thvs_alloc_shared(isz[i]);
                if (!st->in_b[i] || !st->bin_b[i]) ok_a = 0;
            }
            st->out_b[0] = thvs_alloc_shared(b4); st->out_b[1] = thvs_alloc_shared(b4);
            st->out_b[2] = thvs_alloc_shared(bk4);
            st->bout_b[0] = thvs_alloc_shared(b4); st->bout_b[1] = thvs_alloc_shared(b4);
            st->bout_b[2] = thvs_alloc_shared(bk4);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(b4); ref1 = (float *)malloc(b4); ref2 = (float *)malloc(bk4);
            if (!ok_a || !st->out_b[0] || !st->out_b[1] || !st->out_b[2] ||
                !st->bout_b[0] || !st->bout_b[1] || !st->bout_b[2] ||
                !st->base_ws || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing transport");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *mw = st->in_b[0].contents, *sig = st->in_b[1].contents;
            float *eps = st->in_b[2].contents, *cpr = st->in_b[3].contents;
            for (uint32_t k = 0u; k < K; k++) {
                mw[k] = 0.004f + 0.003f * (float)k;
                sig[k] = 2.75f + 0.08f * (float)k;
                eps[k] = 55.0f + 18.0f * (float)k;
                cpr[k] = 3.4f + 0.06f * (float)k;
            }
            float *tp = st->in_b[4].contents, *pr = st->in_b[5].contents, *X = st->in_b[6].contents;
            for (uint32_t b = 0u; b < B; b++) {
                tp[b] = (float)(350.0 + 1850.0 * thvs_u01(&rng));
                pr[b] = (float)(6e4 + 4.5e5 * thvs_u01(&rng));
                float xs = 0.0f;
                for (uint32_t k = 0u; k < K; k++) {
                    float v = (float)(0.05 + thvs_u01(&rng));
                    X[(size_t)b * K + k] = v;
                    xs += v;
                }
                for (uint32_t k = 0u; k < K; k++) X[(size_t)b * K + k] /= xs;
            }
            for (int i = 0; i < 7; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            }
            ms = bm_cpu_thermo_transport_f32(mw, sig, eps, cpr, tp, pr, X, NULL,
                                             ref0, ref1, ref2, NULL, NULL,
                                             &st->trans_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "transport ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
            st->has_mps = thvs_build_transport_mps(st);
        } else if (kind == THVS_GIBBS) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t K = (uint32_t)request->dims[1];
            const uint32_t E = (uint32_t)request->dims[2];
            if (K < 2u || K > BM_THERMO_MAX_SPECIES || E < 1u || E > 8u || E > K || B > 500000u) {
                snprintf(message, message_size, "gibbs_eq requires 2<=K<=32, 1<=E<=8, E<=K");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bk4 = (size_t)B * K * 4u, be4 = (size_t)B * E * 4u, b4 = (size_t)B * 4u;
            const size_t ram = 2u * (K * 60u + E * K * 4u + 2u * b4 + be4 + bk4) + bk4;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "gibbs_eq exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->gibbs_p = (bm_thermo_gibbs_params){
                .batch = B, .n_species = K, .n_elems = E,
                .mode = BM_THERMO_GIBBS_TP, .max_iters = 80u, .tol = 1e-5f};
            size_t isz[5] = {K * 15u * 4u, (size_t)E * K * 4u, b4, b4, be4};
            int ok_a = 1;
            for (int i = 0; i < 5; i++) {
                st->in_b[i] = thvs_alloc_shared(isz[i]);
                st->bin_b[i] = thvs_alloc_shared(isz[i]);
                if (!st->in_b[i] || !st->bin_b[i]) ok_a = 0;
            }
            st->out_b[0] = thvs_alloc_shared(bk4);
            st->bout_b[0] = thvs_alloc_shared(bk4);
            ref0 = (float *)malloc(bk4);
            if (!ok_a || !st->out_b[0] || !st->bout_b[0] || !ref0) {
                free(ref0);
                snprintf(message, message_size, "OOM preparing gibbs_eq");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float mw_tmp[32];
            thvs_fill_nasa7_species(K, st->in_b[0].contents, mw_tmp);
            // Full-rank nonnegative element matrix: species 0..E-1 are pure elemental carriers (2 atoms each),
            // remaining species K-E are multi-element compounds!
            float *em = st->in_b[1].contents;
            memset(em, 0, isz[1]);
            for (uint32_t e = 0u; e < E; e++) em[e * K + e] = 2.0f;
            for (uint32_t k = E; k < K; k++) {
                uint32_t e1 = k % E;
                uint32_t e2 = (k + 1u + (k / E)) % E;
                em[e1 * K + k] += 1.0f;
                em[e2 * K + k] += 1.0f;
                if (k % 3u == 0u) em[e1 * K + k] += 1.0f;
            }
            float *tp = st->in_b[2].contents, *pr = st->in_b[3].contents, *bel = st->in_b[4].contents;
            for (uint32_t b = 0u; b < B; b++) {
                tp[b] = (float)(1600.0 + 1400.0 * thvs_u01(&rng));
                pr[b] = (float)(101325.0 * (0.5 + 4.5 * thvs_u01(&rng)));
                for (uint32_t e = 0u; e < E; e++) {
                    bel[(size_t)b * E + e] = (float)(1.5 + 3.5 * thvs_u01(&rng));
                }
            }
            for (int i = 0; i < 5; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            }
            ms = bm_cpu_thermo_gibbs_eq_f32(st->in_b[0].contents, em, tp, pr, bel,
                                            NULL, ref0, NULL, NULL, NULL, NULL,
                                            &st->gibbs_p, NULL);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "gibbs_eq ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
        } else {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            if (N < 2u || N > BM_THERMO_MAX_SURFACES || B > 65536u) {
                snprintf(message, message_size, "radiosity requires 2<=N<=512, B<=65536");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            const size_t bn4 = (size_t)B * N * 4u, nn4 = (size_t)N * N * 4u;
            const size_t ld = ((size_t)N + 15u) & ~(size_t)15u;
            const size_t ws_b = (size_t)THVS_CPU_THREADS * ((size_t)N * N + 4u * (size_t)N) * 4u;
            const size_t ram = 2u * (nn4 + 7u * bn4) + ws_b + 3u * bn4 + (size_t)B * ld * ld * 4u;
            if (ram > THVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "radiosity exceeds 6 GiB RAM cap");
                thvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->rad_p = (bm_thermo_rad_params){
                .batch = B, .n_surf = N, .max_iters = 40u, .tol = 1e-5f,
                .flags = BM_THERMO_RAD_FLAG_SHARED_VF};
            size_t isz[5] = {nn4, bn4, bn4, bn4, bn4};
            int ok_a = 1;
            for (int i = 0; i < 5; i++) {
                st->in_b[i] = thvs_alloc_shared(isz[i]);
                st->bin_b[i] = thvs_alloc_shared(isz[i]);
                if (!st->in_b[i] || !st->bin_b[i]) ok_a = 0;
            }
            for (int i = 0; i < 3; i++) {
                st->out_b[i] = thvs_alloc_shared(bn4);
                st->bout_b[i] = thvs_alloc_shared(bn4);
                if (!st->out_b[i] || !st->bout_b[i]) ok_a = 0;
            }
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc(bn4); ref1 = (float *)malloc(bn4); ref2 = (float *)malloc(bn4);
            if (!ok_a || !st->base_ws || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing radiosity");
                thvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *area = st->in_b[1].contents, *eps = st->in_b[2].contents;
            uint32_t *bct = st->in_b[3].contents;
            float *bcv = st->in_b[4].contents;
            for (uint32_t i = 0u; i < N; i++) area[i] = (float)(0.5 + 2.0 * thvs_u01(&rng));
            thvs_fill_closed_vf(N, area, st->in_b[0].contents, &rng);
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t i = 0u; i < N; i++) {
                    area[(size_t)b * N + i] = area[i];
                    eps[(size_t)b * N + i] = (float)(0.25 + 0.70 * thvs_u01(&rng));
                    uint32_t bt = (i % 4u == 0u) ? BM_THERMO_RAD_SPEC_Q : BM_THERMO_RAD_SPEC_T;
                    bct[(size_t)b * N + i] = bt;
                    bcv[(size_t)b * N + i] = (bt == 0u) ? (float)(450.0 + 650.0 * thvs_u01(&rng)) : 0.0f;
                }
            }
            for (int i = 0; i < 5; i++) {
                memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            }
            ms = bm_cpu_thermo_radiosity_f32(st->in_b[0].contents, area, eps,
                                             bct, bcv, NULL, NULL, ref0, ref1,
                                             ref2, NULL, &st->rad_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "radiosity ref failed (%d)", (int)ms);
                thvs_state_free(st);
                return ms;
            }
            st->has_mps = thvs_build_rad_mps(st);
        }

        // -------------------------------------------------------------------
        // Independent Verifier Block (--corrupt ours|base MUST exit 1!)
        // -------------------------------------------------------------------
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == THVS_VLE) {
                    const uint32_t B = st->vle_p.batch, C = st->vle_p.n_comp;
                    float *bo = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *xo = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    float *yo = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    if (do_corrupt) bo[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    thvs_check_f32_arr(bo, ref0, B, 2e-3, 2e-3, &p0, &r0);
                    thvs_check_f32_arr(xo, ref1, (size_t)B * C, 2e-3, 2e-3, &p1, &r1);
                    thvs_check_f32_arr(yo, ref2, (size_t)B * C, 2e-3, 2e-3, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "beta=%.2e x=%.2e y=%.2e", r0, r1, r2);
                } else if (kind == THVS_CHEM) {
                    const uint32_t B = st->chem_p.batch, K = st->chem_p.n_species;
                    float *wo = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    if (do_corrupt) wo[0] = NAN;
                    int ok = 1;
                    double max_rel = 0.0;
                    for (uint32_t b = 0u; b < B && ok; b++) {
                        double row_sc = 1.0;
                        for (uint32_t k = 0u; k < K; k++) {
                            double rv = fabs((double)ref0[(size_t)b * K + k]);
                            if (rv > row_sc) row_sc = rv;
                        }
                        for (uint32_t k = 0u; k < K; k++) {
                            double g = (double)wo[(size_t)b * K + k];
                            double r = (double)ref0[(size_t)b * K + k];
                            if (!isfinite(g) || !isfinite(r)) { ok = 0; max_rel = INFINITY; break; }
                            double rel = fabs(g - r) / row_sc;
                            if (rel > max_rel) max_rel = rel;
                            if (rel > 5e-3) ok = 0;
                        }
                    }
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "wdot=%.2e", max_rel);
                } else if (kind == THVS_REACTOR) {
                    const uint32_t B = st->react_p.batch, K = st->react_p.n_species;
                    float *to = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *yo = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    if (do_corrupt) to[0] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    thvs_check_f32_arr(to, ref0, B, 5e-3, 2.0, &p0, &r0);
                    thvs_check_f32_arr(yo, ref1, (size_t)B * K, 5e-3, 2e-3, &p1, &r1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "T=%.2e Y=%.2e", r0, r1);
                } else if (kind == THVS_TRANSPORT) {
                    const uint32_t B = st->trans_p.batch, K = st->trans_p.n_species;
                    float *mo = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *lo = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    float *dk = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    if (do_corrupt) mo[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0; double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    thvs_check_f32_arr(mo, ref0, B, 5e-4, 1e-9, &p0, &r0);
                    thvs_check_f32_arr(lo, ref1, B, 5e-4, 1e-7, &p1, &r1);
                    thvs_check_f32_arr(dk, ref2, (size_t)B * K, 5e-4, 1e-9, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "mu=%.2e lam=%.2e dkm=%.2e", r0, r1, r2);
                } else if (kind == THVS_GIBBS) {
                    const uint32_t B = st->gibbs_p.batch, K = st->gibbs_p.n_species;
                    float *no = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    if (do_corrupt) no[0] = NAN;
                    int p0 = 0; double r0 = 0.0;
                    thvs_check_f32_arr(no, ref0, (size_t)B * K, 2e-3, 1e-4, &p0, &r0);
                    *pass_out = p0;
                    snprintf(chk, chk_sz, "n=%.2e", r0);
                } else {
                    const uint32_t B = st->rad_p.batch, N = st->rad_p.n_surf;
                    float *jo = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *qo = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    if (do_corrupt) jo[0] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    thvs_check_f32_arr(jo, ref0, (size_t)B * N, 1e-3, 1.0, &p0, &r0);
                    // Radiative flux tolerance scaled against J_ref magnitude
                    double j_scale = 1.0;
                    for (size_t i = 0u; i < (size_t)B * N; i++) {
                        if (fabs((double)ref0[i]) > j_scale) j_scale = fabs((double)ref0[i]);
                    }
                    thvs_check_f32_arr(qo, ref1, (size_t)B * N, 1e-3, 1e-4 * j_scale, &p1, &r1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "J=%.2e q=%.2e", r0, r1);
                }
            };

        ms = thvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            thvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        thvs_cand cands[THVS_MAX_CANDS];
        int ncands = 0;
        if (kind == THVS_VLE) {
            cands[ncands++] = THC_VFORCE_10C;
            cands[ncands++] = THC_GCD_10C;
        } else if (kind == THVS_CHEM || kind == THVS_TRANSPORT) {
            if (st->has_mps) {
                cands[ncands++] = THC_MPSG_EX_L1;
                cands[ncands++] = THC_MPSG_EX_L0;
                cands[ncands++] = THC_MPSG_L1;
                cands[ncands++] = THC_MPSG_L0;
            }
            cands[ncands++] = THC_VFORCE_10C;
            cands[ncands++] = THC_GCD_10C;
        } else if (kind == THVS_REACTOR || kind == THVS_GIBBS) {
            cands[ncands++] = THC_LAPACK_10C;
            cands[ncands++] = THC_GCD_10C;
        } else {
            if (st->has_mps) {
                cands[ncands++] = THC_MPSG_EX_L1;
                cands[ncands++] = THC_MPSG_EX_L0;
                cands[ncands++] = THC_MPSG_L1;
                cands[ncands++] = THC_MPSG_L0;
            }
            cands[ncands++] = THC_LAPACK_10C;
            cands[ncands++] = THC_GCD_10C;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            thvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = thvs_run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) verify_side(0, &c_pass, c_chk, sizeof c_chk);
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0 < THVS_TRIAL_WARM_NS && wr < 3)) {
                        if (thvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[THVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < THVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (thvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, THVS_TRIAL_SAMPLES, sizeof(double), thvs_cmp_double);
                        med_ns = samples[THVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = thvs_cand_name(c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem_sz = sizeof pair->trials - tpos;
                int nwr = snprintf(pair->trials + tpos, rem_sz, "%s%s=%.4g",
                                   tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    tpos = ((size_t)nwr < rem_sz)
                               ? (tpos + (size_t)nwr)
                               : (sizeof pair->trials - 1u);
                }
            }
            double sh = isfinite(med_ns) ? thvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            thvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 thvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == THVS_VLE) {
            double b = (double)st->vle_p.batch, c = (double)st->vle_p.n_comp;
            pair->bytes = (3.0 * c + c * c + b * (3.0 + 3.0 * c)) * 4.0;
            pair->flops = b * (40.0 * c * c + 250.0 * c);
        } else if (kind == THVS_CHEM) {
            double b = (double)st->chem_p.batch, k = (double)st->chem_p.n_species;
            double r = (double)st->chem_p.n_rxns;
            pair->bytes = (b * (2.0 + 2.0 * k) + r * k * 3.0) * 4.0;
            pair->flops = b * (k * 35.0 + r * (6.0 * k + 40.0));
        } else if (kind == THVS_REACTOR) {
            double b = (double)st->react_p.batch, k = (double)st->react_p.n_species;
            double r = (double)st->react_p.n_rxns, ns = (double)st->react_p.n_sub;
            double n = k + 1.0;
            pair->bytes = b * (3.0 + 2.0 * k) * 4.0;
            pair->flops = b * ns * ((2.0 / 3.0) * n * n * n + 4.0 * r * k * k + 40.0 * r);
        } else if (kind == THVS_TRANSPORT) {
            double b = (double)st->trans_p.batch, k = (double)st->trans_p.n_species;
            pair->bytes = b * (4.0 + 2.0 * k) * 4.0;
            pair->flops = b * (35.0 * k * k + 60.0 * k);
        } else if (kind == THVS_GIBBS) {
            double b = (double)st->gibbs_p.batch, k = (double)st->gibbs_p.n_species;
            double e = (double)st->gibbs_p.n_elems;
            pair->bytes = b * (2.0 + e + k) * 4.0;
            pair->flops = b * 14.0 * (e * e * k + (2.0 / 3.0) * (e + 1.0) * (e + 1.0) * (e + 1.0) + 40.0 * k);
        } else {
            double b = (double)st->rad_p.batch, n = (double)st->rad_p.n_surf;
            pair->bytes = (n * n + b * 6.0 * n) * 4.0;
            pair->flops = b * ((2.0 / 3.0) * n * n * n + 4.0 * n * n);
        }

        pair->calls = 1u;
        pair->state = st;
        pair->sample = thvs_sample;
        pair->release = thvs_state_free;
        return BM_OK;
    }
}
