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

#include <baremetal/combust.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_MAX_RAM_BYTES (6ull << 30)

#define CVS_RU_F 8.3144626f
#define CVS_RU_D 8.31446261815324
#define CVS_PREF_F 101325.0f
#define CVS_LOG10E_F 0.4342944819f
#define CVS_LN10_F 2.3025850930f
#define CVS_PI_F 3.1415926536f
#define CVS_ROS2_GAMMA 1.7071067812f

typedef enum cvs_kind {
    CVS_KINETICS = 0,
    CVS_IGNITE = 1,
    CVS_EQUIL = 2,
    CVS_FLAME1D = 3,
    CVS_DETONATION = 4,
    CVS_SPRAY = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_GCD_10C = 0,
    CC_VFORCE_10C = 1,
    CC_VDSP_10C = 2,
    CC_LAPACK_10C = 3,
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
    case CC_VFORCE_10C: return "vforce.10c";
    case CC_VDSP_10C: return "vdsp.10c";
    case CC_LAPACK_10C: return "lapack.10c";
    case CC_MPSG_EXL1: return "mpsg.exl1";
    case CC_MPSG_EXL0: return "mpsg.exl0";
    case CC_MPSG_L1: return "mpsg.l1.ev";
    case CC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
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

static inline bm_combust_buf cvs_buf(id<MTLBuffer> b)
{
    bm_combust_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_combust_buf cvs_null(void)
{
    bm_combust_buf r = {NULL, 0u};
    return r;
}

static double cvs_rel_l2(const float *a, const float *b, size_t n)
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
    b->g = nil; b->feed_order = nil; b->target_order = nil;
    b->ed_l1 = nil; b->ed_l0 = nil; b->ex_l1 = nil; b->ex_l0 = nil;
}

static void cvs_mps_args_clear(cvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        cvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int cvs_args_build(const cvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          cvs_mps_args *a)
{
    cvs_mps_args_clear(a);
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

static void cvs_encode_mps_step(MPSCommandBuffer *mcb, const cvs_mps_bundle *b,
                                const cvs_mps_args *a, cvs_cand cand)
{
    if (cand == CC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
    } else if (cand == CC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out executionDescriptor:nil];
    } else if (cand == CC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
    }
}

static inline uint32_t cvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static inline float cvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(cvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

// ---------------------------------------------------------------------------
// Benchmark State Shared Across All 6 Computational Combustion Cases
// ---------------------------------------------------------------------------

typedef struct cvs_state {
    cvs_kind kind;
    cvs_cand best_cand;
    uint32_t d0, d1, d2;
    bm_gpu_combust *ctx;

    bm_combust_kinetics_params kin_p;
    bm_combust_ignite_params ign_p;
    bm_combust_equil_params eq_p;
    bm_combust_flame1d_params fl_p;
    bm_combust_detonation_params det_p;
    bm_combust_spray_params sp_p;

    // Shared Metal buffers: inputs, ours outputs, base outputs, MPS ping-pong
    id<MTLBuffer> in0, in1, in2, in3, in4, in5, in6, in7;
    id<MTLBuffer> o0, o1, o2, o3;
    id<MTLBuffer> b0, b1, b2, b3;
    id<MTLBuffer> tmp0, tmp1, tmp2, tmp3;

    // Standalone reference outputs
    float *ref0, *ref1, *ref2, *ref3;

    // Pre-allocated zero-malloc CPU workspaces
    void *ws_base;
    size_t ws_stride;

    // MPSGraph bundles & pre-bound argument tables
    int has_mps;
    cvs_mps_bundle m0;
    cvs_mps_args a_first, a_ping, a_pong, a_last_ping, a_last_pong, a_single;
} cvs_state;

static void cvs_release(void *vstate)
{
    if (vstate == NULL) return;
    @autoreleasepool {
        cvs_state *s = (cvs_state *)vstate;
        bm_gpu_combust_free(s->ctx);
        free(s->ref0); free(s->ref1); free(s->ref2); free(s->ref3);
        free(s->ws_base);
        s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil;
        s->in4 = nil; s->in5 = nil; s->in6 = nil; s->in7 = nil;
        s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil;
        s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil;
        s->tmp0 = nil; s->tmp1 = nil; s->tmp2 = nil; s->tmp3 = nil;
        cvs_mps_bundle_clear(&s->m0);
        cvs_mps_args_clear(&s->a_first);
        cvs_mps_args_clear(&s->a_ping);
        cvs_mps_args_clear(&s->a_pong);
        cvs_mps_args_clear(&s->a_last_ping);
        cvs_mps_args_clear(&s->a_last_pong);
        cvs_mps_args_clear(&s->a_single);
        free(s);
    }
}

// ---------------------------------------------------------------------------
// Standalone Problem Generators (Zero libbaremetal calls)
// ---------------------------------------------------------------------------

static void cvs_make_nasa7(float *dst16, float W, float cp_R, float h_form,
                           float s_298, float a1)
{
    const double Tref = 298.15;
    double a5 = (double)h_form / CVS_RU_D - (double)cp_R * Tref -
                0.5 * (double)a1 * Tref * Tref;
    double a6 = (double)s_298 - (double)cp_R * log(Tref) - (double)a1 * Tref;
    dst16[0] = 1000.0f;
    dst16[1] = W;
    float c[7] = {cp_R, a1, 0.0f, 0.0f, 0.0f, (float)a5, (float)a6};
    for (int i = 0; i < 7; i++) {
        dst16[2 + i] = c[i];
        dst16[9 + i] = c[i];
    }
}

// Build a stoichiometrically balanced ns-species, nr-reaction gas-phase
// mechanism covering elementary, third-body, Lindemann, and Troe channels.
static void cvs_gen_mech(uint32_t ns, uint32_t nr, float *nasa7, float *rxn_cfg,
                         float *nu_fwd, float *nu_rev, float *tb_eff,
                         int stiff_ignite)
{
    memset(nasa7, 0, (size_t)ns * 16u * sizeof(float));
    memset(rxn_cfg, 0, (size_t)nr * 16u * sizeof(float));
    memset(nu_fwd, 0, (size_t)nr * ns * sizeof(float));
    memset(nu_rev, 0, (size_t)nr * ns * sizeof(float));
    memset(tb_eff, 0, (size_t)nr * ns * sizeof(float));

    // Constant molar mass pairs/triplets for exact mass balance across any ns:
    // Use atomic building blocks W_A = 0.014, W_B = 0.016 so every reaction
    // preserves exact molar mass sum(W_k * dnu_k) == 0.
    const float W_base = 0.028f;
    for (uint32_t k = 0u; k < ns; k++) {
        float cp_r = 3.5f + 0.15f * (float)(k % 6u);
        float hf = (stiff_ignite ? -4500.0f : -35000.0f) * (float)(k % 5u);
        float s0 = 21.0f + 0.7f * (float)(k % 7u);
        float a1 = 2.0e-4f + 1.0e-4f * (float)(k % 4u);
        cvs_make_nasa7(nasa7 + (size_t)k * 16u, W_base, cp_r, hf, s0, a1);
    }

    uint32_t rng = stiff_ignite ? 0x19200002u : 0x19200001u;
    for (uint32_t r = 0u; r < nr; r++) {
        float *rc = rxn_cfg + (size_t)r * 16u;
        float *nf = nu_fwd + (size_t)r * ns;
        float *nrv = nu_rev + (size_t)r * ns;
        float *tb = tb_eff + (size_t)r * ns;

        uint32_t sp_a = r % ns;
        uint32_t sp_b = (r + 1u) % ns;
        uint32_t sp_c = (r + 2u) % ns;
        uint32_t sp_d = (r + 3u) % ns;
        if (ns >= 4u) {
            // Bimolecular exchange A + B <=> C + D (exact dnu = 0, exact mass balance)
            nf[sp_a] = 1.0f; nf[sp_b] = 1.0f;
            nrv[sp_c] = 1.0f; nrv[sp_d] = 1.0f;
        } else {
            nf[sp_a] = 1.0f; nrv[sp_b] = 1.0f;
        }

        uint32_t rtype = stiff_ignite ? (r % 2u) : (r % 4u);
        rc[0] = stiff_ignite ? cvs_randf(&rng, 5.0e1f, 3.0e2f)
                             : cvs_randf(&rng, 1.0e4f, 5.0e5f);
        rc[1] = cvs_randf(&rng, -0.2f, 0.3f);
        rc[2] = cvs_randf(&rng, 5.5e4f, 1.1e5f);
        rc[3] = cvs_randf(&rng, 5.0e2f, 8.0e3f);
        rc[4] = cvs_randf(&rng, -0.3f, 0.2f);
        rc[5] = cvs_randf(&rng, 4.5e4f, 9.5e4f);
        rc[6] = 0.55f; rc[7] = 280.0f; rc[8] = 1750.0f; rc[9] = 4200.0f;
        rc[10] = (float)rtype;
        rc[11] = stiff_ignite ? 1.0f : ((r % 5u == 4u) ? 0.0f : 1.0f);

        for (uint32_t k = 0u; k < ns; k++) {
            tb[k] = (k == 0u) ? 2.5f : ((k == 2u) ? 5.0f : 1.0f);
        }
    }
}

static void cvs_gen_cells_ty(uint32_t nc, uint32_t ns, float *t_in, float *p_in,
                             float *y_in, uint32_t seed)
{
    uint32_t rng = seed;
    for (uint32_t c = 0u; c < nc; c++) {
        t_in[c] = cvs_randf(&rng, 950.0f, 2250.0f);
        p_in[c] = cvs_randf(&rng, 60000.0f, 450000.0f);
        float s = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            float v = cvs_randf(&rng, 0.03f, 0.25f);
            y_in[(size_t)c * ns + k] = v;
            s += v;
        }
        float inv_s = 1.0f / s;
        for (uint32_t k = 0u; k < ns; k++) y_in[(size_t)c * ns + k] *= inv_s;
    }
}

static void cvs_gen_equil(uint32_t nst, uint32_t ns, uint32_t ne, float *t_in,
                          float *p_in, float *n0_in, float *nasa7,
                          float *elem_mat)
{
    memset(nasa7, 0, (size_t)ns * 16u * sizeof(float));
    memset(elem_mat, 0, (size_t)ne * ns * sizeof(float));
    // First ne species are pure elemental dimers/monomers so rank == ne always;
    // remaining species are binary/ternary compounds with distinct formation enthalpies.
    for (uint32_t k = 0u; k < ns; k++) {
        float cp_r = 3.5f + 0.2f * (float)(k % 5u);
        float hf = (k < ne) ? 0.0f : (-85000.0f - 45000.0f * (float)(k % 4u));
        float s0 = 20.0f + 1.1f * (float)(k % 6u);
        float a1 = 2.0e-4f + 1.5e-4f * (float)(k % 4u);
        cvs_make_nasa7(nasa7 + (size_t)k * 16u, 0.016f + 0.004f * (float)(k % 7u),
                       cp_r, hf, s0, a1);
        if (k < ne) {
            elem_mat[(size_t)k * ns + k] = 2.0f;
        } else {
            uint32_t e0 = k % ne;
            uint32_t e1 = (k + 1u + (k / ne)) % ne;
            if (e1 == e0) e1 = (e0 + 1u) % ne;
            elem_mat[(size_t)e0 * ns + k] = 1.0f + (float)(k % 2u);
            elem_mat[(size_t)e1 * ns + k] = 1.0f;
        }
    }
    uint32_t rng = 0x19200003u;
    for (uint32_t s = 0u; s < nst; s++) {
        t_in[s] = cvs_randf(&rng, 500.0f, 1200.0f);
        p_in[s] = cvs_randf(&rng, 80000.0f, 500000.0f);
        for (uint32_t k = 0u; k < ns; k++) {
            n0_in[(size_t)s * ns + k] = (k < ne)
                                            ? cvs_randf(&rng, 0.4f, 1.6f)
                                            : cvs_randf(&rng, 0.01f, 0.15f);
        }
    }
}

static void cvs_gen_flame1d(uint32_t B, uint32_t N, float *yf, float *yo,
                            float *yp, float *T, float *cfg)
{
    memset(cfg, 0, (size_t)B * 16u * sizeof(float));
    uint32_t rng = 0x19200004u;
    for (uint32_t f = 0u; f < B; f++) {
        float *cf = cfg + (size_t)f * 16u;
        float chi_st = cvs_randf(&rng, 2.0f, 12.0f);
        float s_st = 3.0f;
        float Q = cvs_randf(&rng, 2.2e6f, 3.2e6f);
        float cp = 1200.0f;
        float a_pre = cvs_randf(&rng, 5.0e4f, 2.5e5f);
        float t_act = cvs_randf(&rng, 3500.0f, 5500.0f);
        float yo0 = cvs_randf(&rng, 0.22f, 0.35f);
        float yf1 = cvs_randf(&rng, 0.45f, 0.70f);
        cf[0] = chi_st; cf[1] = 1.0f; cf[2] = s_st; cf[3] = Q;
        cf[4] = cp; cf[5] = a_pre; cf[6] = t_act; cf[7] = 1.0f;
        cf[8] = 0.0f; cf[9] = yo0; cf[10] = 0.0f; cf[11] = 350.0f;
        cf[12] = yf1; cf[13] = 0.0f; cf[14] = 0.0f; cf[15] = 350.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float z = (float)i / (float)(N - 1u);
            size_t idx = (size_t)f * N + i;
            yf[idx] = yf1 * z;
            yo[idx] = yo0 * (1.0f - z);
            yp[idx] = 0.0f;
            T[idx] = 350.0f + 900.0f * 4.0f * z * (1.0f - z);
        }
    }
}

static void cvs_gen_detonation(uint32_t B, uint32_t N, float *rho, float *u,
                               float *p, float *lam, float *cfg)
{
    memset(cfg, 0, (size_t)B * 16u * sizeof(float));
    uint32_t rng = 0x19200005u;
    for (uint32_t b = 0u; b < B; b++) {
        float *cf = cfg + (size_t)b * 16u;
        float gam = 1.4f;
        float q_h = cvs_randf(&rng, 1.5e6f, 2.5e6f);
        float rho0 = cvs_randf(&rng, 1.0f, 1.5f);
        float p0 = cvs_randf(&rng, 90000.0f, 140000.0f);
        cf[0] = gam; cf[1] = q_h; cf[2] = 287.0f;
        cf[3] = cvs_randf(&rng, 1.5e6f, 4.0e6f);
        cf[4] = 7500.0f; cf[5] = 450.0f; cf[6] = rho0; cf[7] = p0;
        uint32_t hot_n = N / 8u;
        if (hot_n < 4u) hot_n = 4u;
        for (uint32_t i = 0u; i < N; i++) {
            size_t idx = (size_t)b * N + i;
            int hot = (i < hot_n);
            rho[idx] = hot ? (2.0f * rho0) : rho0;
            u[idx] = 0.0f;
            p[idx] = hot ? (16.0f * p0) : p0;
            lam[idx] = hot ? 1.0f : 0.0f;
        }
    }
}

static void cvs_gen_spray(uint32_t nd, float *drop, float *gas, float *soot)
{
    uint32_t rng = 0x19200006u;
    for (uint32_t d = 0u; d < nd; d++) {
        float *dr = drop + (size_t)d * 8u;
        float *gs = gas + (size_t)d * 8u;
        float *st = soot + (size_t)d * 4u;
        dr[0] = cvs_randf(&rng, 0.0f, 0.05f);
        dr[1] = cvs_randf(&rng, -0.02f, 0.02f);
        dr[2] = cvs_randf(&rng, 15.0f, 45.0f);
        dr[3] = cvs_randf(&rng, -8.0f, 8.0f);
        dr[4] = cvs_randf(&rng, 80.0e-6f, 160.0e-6f);
        dr[5] = cvs_randf(&rng, 300.0f, 360.0f);
        dr[6] = 0.0f; dr[7] = 0.0f;
        gs[0] = cvs_randf(&rng, 2.0f, 10.0f);
        gs[1] = cvs_randf(&rng, -2.0f, 2.0f);
        gs[2] = cvs_randf(&rng, 750.0f, 1450.0f);
        gs[3] = cvs_randf(&rng, 101325.0f, 600000.0f);
        gs[4] = gs[3] / (287.0f * gs[2]);
        gs[5] = 3.5e-5f;
        gs[6] = cvs_randf(&rng, 0.0f, 0.05f);
        gs[7] = cvs_randf(&rng, 0.2f, 1.5f);
        st[0] = cvs_randf(&rng, 1.0e14f, 5.0e15f);
        st[1] = st[0] * 2.0e-22f;
        st[2] = st[1] * 2.5e-22f;
        st[3] = 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Standalone Scalar Helpers (Zero libbaremetal calls)
// ---------------------------------------------------------------------------

static inline void cvs_nasa7_eval(const float *nk, float T, float lnT,
                                  float *cpr, float *hrt, float *sr, float *grt)
{
    const float *a = (T < nk[0]) ? (nk + 2) : (nk + 9);
    float T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
    float cp = a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])));
    float h = a[0] + 0.5f * a[1] * T + (1.0f / 3.0f) * a[2] * T2 +
              0.25f * a[3] * T3 + 0.2f * a[4] * T4 + a[5] / T;
    float s = a[0] * lnT + a[1] * T + 0.5f * a[2] * T2 +
              (1.0f / 3.0f) * a[3] * T3 + 0.25f * a[4] * T4 + a[6];
    *cpr = cp; *hrt = h; *sr = s; *grt = h - s;
}

static inline float cvs_pow_nu(float c, float nu)
{
    if (nu == 1.0f) return c;
    if (nu == 2.0f) return c * c;
    if (nu == 3.0f) return (c * c) * c;
    return c > 0.0f ? powf(c, nu) : 0.0f;
}

static void cvs_lu_solve_small(float *A, uint32_t M, const float *b, float *x)
{
    uint32_t piv[36];
    for (uint32_t k = 0u; k < M; k++) {
        uint32_t p = k;
        float mx = fabsf(A[k * M + k]);
        for (uint32_t i = k + 1u; i < M; i++) {
            float v = fabsf(A[i * M + k]);
            if (v > mx) { mx = v; p = i; }
        }
        piv[k] = p;
        if (p != k) {
            for (uint32_t j = 0u; j < M; j++) {
                float t = A[k * M + j]; A[k * M + j] = A[p * M + j]; A[p * M + j] = t;
            }
        }
        float dg = A[k * M + k];
        if (fabsf(dg) < 1.0e-30f) { dg = dg < 0.0f ? -1.0e-30f : 1.0e-30f; A[k * M + k] = dg; }
        for (uint32_t i = k + 1u; i < M; i++) {
            float f = A[i * M + k] / dg;
            A[i * M + k] = f;
            for (uint32_t j = k + 1u; j < M; j++) A[i * M + j] -= f * A[k * M + j];
        }
    }
    for (uint32_t i = 0u; i < M; i++) x[i] = b[i];
    for (uint32_t k = 0u; k < M; k++) {
        uint32_t p = piv[k];
        if (p != k) { float t = x[k]; x[k] = x[p]; x[p] = t; }
    }
    for (uint32_t k = 0u; k < M; k++) {
        for (uint32_t i = k + 1u; i < M; i++) x[i] -= A[i * M + k] * x[k];
    }
    for (int i = (int)M - 1; i >= 0; i--) {
        float sm = x[i];
        for (uint32_t j = (uint32_t)i + 1u; j < M; j++) sm -= A[(uint32_t)i * M + j] * x[j];
        x[i] = sm / A[(uint32_t)i * M + (uint32_t)i];
    }
}

// ---------------------------------------------------------------------------
// Pillar 1 Base: Kinetics (Accelerate vForce + 10c GCD & Zero-Malloc 10c GCD)
// ---------------------------------------------------------------------------

static void cvs_kinetics_base_cpu(const cvs_state *s, int use_vforce)
{
    const uint32_t nc = s->d0, ns = s->d1, nr = s->d2;
    const float *t_in = (const float *)s->in0.contents;
    const float *p_in = (const float *)s->in1.contents;
    const float *y_in = (const float *)s->in2.contents;
    const float *n7 = (const float *)s->in3.contents;
    const float *rc_all = (const float *)s->in4.contents;
    const float *nf_all = (const float *)s->in5.contents;
    const float *nr_all = (const float *)s->in6.contents;
    const float *tb_all = (const float *)s->in7.contents;
    float *om_out = (float *)s->b0.contents;
    float *th_out = (float *)s->b1.contents;
    const float ln_pref = logf(CVS_PREF_F);
    float *ws_all = (float *)s->ws_base;
    const size_t ws_st = s->ws_stride;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / CVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)nc * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = ws_all + tid * ws_st;
        // Workspace layout for vForce: lnT[64], exp_in[nr*4], exp_out[nr*4]
        float *v_in = ws;
        float *v_out = ws + 512u;

        for (uint32_t c = c0; c < c1; c++) {
            float T = t_in[c], P = p_in[c];
            float lnT = logf(T), rt = CVS_RU_F * T;
            const float *yk = y_in + (size_t)c * ns;
            float inv_w = 0.0f;
            float cp_k[64], h_k[64], g_rt[64], conc[64], om[64];
            for (uint32_t k = 0u; k < ns; k++) {
                const float *nk = n7 + (size_t)k * 16u;
                float cpr, hrt, sr, grt;
                cvs_nasa7_eval(nk, T, lnT, &cpr, &hrt, &sr, &grt);
                cp_k[k] = cpr * CVS_RU_F;
                h_k[k] = hrt * rt;
                g_rt[k] = grt;
                inv_w += yk[k] / nk[1];
                om[k] = 0.0f;
            }
            float w_mean = 1.0f / inv_w;
            float rho = (P * w_mean) / rt;
            float cp_mix = 0.0f, c_tot = P / rt;
            for (uint32_t k = 0u; k < ns; k++) {
                float wk = n7[(size_t)k * 16u + 1u];
                conc[k] = (rho * yk[k]) / wk;
                cp_mix += yk[k] * (cp_k[k] / wk);
            }
            float ln_c_std = ln_pref - logf(rt);

            if (use_vforce) {
                int nr_i = (int)nr;
                for (uint32_t r = 0u; r < nr; r++) {
                    const float *rc = rc_all + (size_t)r * 16u;
                    v_in[r] = rc[1] * lnT - (rc[2] / CVS_RU_F) / T;
                    v_in[nr + r] = rc[4] * lnT - (rc[5] / CVS_RU_F) / T;
                }
                int n2 = 2 * nr_i;
                vvexpf(v_out, v_in, &n2);
                for (uint32_t r = 0u; r < nr; r++) {
                    const float *rc = rc_all + (size_t)r * 16u;
                    const float *nf = nf_all + (size_t)r * ns;
                    const float *nrv = nr_all + (size_t)r * ns;
                    const float *tb = tb_all + (size_t)r * ns;
                    int rtype = (int)rc[10], rev = (int)rc[11];
                    float kf = rc[0] * v_out[r];
                    if (rtype != 0) {
                        float mc = 0.0f;
                        for (uint32_t k = 0u; k < ns; k++) mc += tb[k] * conc[k];
                        if (rtype == 1) kf *= mc;
                        else {
                            float k0 = rc[3] * v_out[nr + r];
                            float pr = (k0 * mc) / kf;
                            float F = 1.0f;
                            if (rtype == 3 && pr > 0.0f) {
                                float fc = (1.0f - rc[6]) * expf(-T / rc[7]) +
                                           rc[6] * expf(-T / rc[8]) +
                                           (rc[9] > 0.0f ? expf(-rc[9] / T) : 0.0f);
                                if (fc < 1.0e-30f) fc = 1.0e-30f;
                                float lfc = logf(fc) * CVS_LOG10E_F;
                                float cc = -0.4f - 0.67f * lfc, nn = 0.75f - 1.27f * lfc;
                                float x = logf(pr) * CVS_LOG10E_F + cc;
                                float u = x / (nn - 0.14f * x);
                                F = expf((lfc / (1.0f + u * u)) * CVS_LN10_F);
                            }
                            kf = kf * (pr / (1.0f + pr)) * F;
                        }
                    }
                    float pf = 1.0f, pr_v = 1.0f, dg = 0.0f, dnu_s = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) {
                        if (nf[k] > 0.0f) pf *= cvs_pow_nu(conc[k], nf[k]);
                        if (rev && nrv[k] > 0.0f) pr_v *= cvs_pow_nu(conc[k], nrv[k]);
                        float dn = nrv[k] - nf[k];
                        if (dn != 0.0f) { dg += dn * g_rt[k]; dnu_s += dn; }
                    }
                    float qnet = kf * pf;
                    if (rev) qnet -= (kf * expf(-(-dg + dnu_s * ln_c_std))) * pr_v;
                    for (uint32_t k = 0u; k < ns; k++) {
                        float dn = nrv[k] - nf[k];
                        if (dn != 0.0f) om[k] += dn * qnet;
                    }
                }
            } else {
                for (uint32_t r = 0u; r < nr; r++) {
                    const float *rc = rc_all + (size_t)r * 16u;
                    const float *nf = nf_all + (size_t)r * ns;
                    const float *nrv = nr_all + (size_t)r * ns;
                    const float *tb = tb_all + (size_t)r * ns;
                    int rtype = (int)rc[10], rev = (int)rc[11];
                    float kf = rc[0] * expf(rc[1] * lnT - (rc[2] / CVS_RU_F) / T);
                    if (rtype != 0) {
                        float mc = 0.0f;
                        for (uint32_t k = 0u; k < ns; k++) mc += tb[k] * conc[k];
                        if (rtype == 1) kf *= mc;
                        else {
                            float k0 = rc[3] * expf(rc[4] * lnT - (rc[5] / CVS_RU_F) / T);
                            float pr = (k0 * mc) / kf;
                            float F = 1.0f;
                            if (rtype == 3 && pr > 0.0f) {
                                float fc = (1.0f - rc[6]) * expf(-T / rc[7]) +
                                           rc[6] * expf(-T / rc[8]) +
                                           (rc[9] > 0.0f ? expf(-rc[9] / T) : 0.0f);
                                if (fc < 1.0e-30f) fc = 1.0e-30f;
                                float lfc = logf(fc) * CVS_LOG10E_F;
                                float cc = -0.4f - 0.67f * lfc, nn = 0.75f - 1.27f * lfc;
                                float x = logf(pr) * CVS_LOG10E_F + cc;
                                float u = x / (nn - 0.14f * x);
                                F = expf((lfc / (1.0f + u * u)) * CVS_LN10_F);
                            }
                            kf = kf * (pr / (1.0f + pr)) * F;
                        }
                    }
                    float pf = 1.0f, pr_v = 1.0f, dg = 0.0f, dnu_s = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) {
                        if (nf[k] > 0.0f) pf *= cvs_pow_nu(conc[k], nf[k]);
                        if (rev && nrv[k] > 0.0f) pr_v *= cvs_pow_nu(conc[k], nrv[k]);
                        float dn = nrv[k] - nf[k];
                        if (dn != 0.0f) { dg += dn * g_rt[k]; dnu_s += dn; }
                    }
                    float qnet = kf * pf;
                    if (rev) qnet -= (kf * expf(-(-dg + dnu_s * ln_c_std))) * pr_v;
                    for (uint32_t k = 0u; k < ns; k++) {
                        float dn = nrv[k] - nf[k];
                        if (dn != 0.0f) om[k] += dn * qnet;
                    }
                }
            }
            float q_dot = 0.0f;
            float *wo = om_out + (size_t)c * ns;
            for (uint32_t k = 0u; k < ns; k++) {
                wo[k] = om[k];
                q_dot -= h_k[k] * om[k];
            }
            float *to = th_out + (size_t)c * 4u;
            to[0] = rho; to[1] = w_mean; to[2] = cp_mix; to[3] = q_dot;
            (void)c_tot;
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 2 Base: Stiff 0D Autoignition (vForce + 10c GCD & Zero-Malloc 10c GCD)
// ---------------------------------------------------------------------------

static void cvs_ign_rhs_jac(const float *n7, const float *rc_all,
                            const float *nf_all, const float *nr_all,
                            const float *tb_all, uint32_t ns, uint32_t nr,
                            float P0, const float *z, float *f, float *J,
                            int use_vforce, float *v_in, float *v_out)
{
    const uint32_t M = ns + 1u;
    float T = z[ns], lnT = logf(T), rt = CVS_RU_F * T;
    float y[32], wk[32], cpk[32], ek[32], hmol[32], grt[32], conc[32], om[32];
    float inv_w = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        y[k] = z[k] > 0.0f ? z[k] : 0.0f;
        const float *nk = n7 + (size_t)k * 16u;
        wk[k] = nk[1];
        inv_w += y[k] / wk[k];
        float cpr, hrt, sr, gv;
        cvs_nasa7_eval(nk, T, lnT, &cpr, &hrt, &sr, &gv);
        hmol[k] = hrt * rt; grt[k] = gv;
        cpk[k] = (cpr * CVS_RU_F) / wk[k];
        ek[k] = hmol[k] / wk[k];
        om[k] = 0.0f;
    }
    float w_mean = 1.0f / inv_w;
    float rho = (P0 * w_mean) / rt;
    float cx = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        conc[k] = (rho * y[k]) / wk[k];
        cx += y[k] * cpk[k];
    }
    float dw_dC[32 * 32], dw_dT[32];
    if (J != NULL) {
        memset(dw_dC, 0, (size_t)ns * ns * sizeof(float));
        memset(dw_dT, 0, (size_t)ns * sizeof(float));
    }
    float ln_c_std = logf(CVS_PREF_F) - logf(rt);

    if (use_vforce) {
        int nr_i = (int)nr;
        for (uint32_t r = 0u; r < nr; r++) {
            const float *rc = rc_all + (size_t)r * 16u;
            v_in[r] = rc[1] * lnT - (rc[2] / CVS_RU_F) / T;
        }
        vvexpf(v_out, v_in, &nr_i);
    }

    for (uint32_t r = 0u; r < nr; r++) {
        const float *rc = rc_all + (size_t)r * 16u;
        const float *nf = nf_all + (size_t)r * ns;
        const float *nrv = nr_all + (size_t)r * ns;
        const float *tb = tb_all + (size_t)r * ns;
        int rtype = (int)rc[10], rev = (int)rc[11];
        float kinf = rc[0] * (use_vforce ? v_out[r]
                                         : expf(rc[1] * lnT - (rc[2] / CVS_RU_F) / T));
        float dlnkf_dT = rc[1] / T + (rc[2] / CVS_RU_F) / (T * T);
        float kf = kinf, dkf_dM = 0.0f;
        if (rtype == 1) {
            float mc = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) mc += tb[k] * conc[k];
            kf = kinf * mc; dkf_dM = kinf;
        }
        float inv_kc = 0.0f, dh_r = 0.0f, dnu_s = 0.0f;
        if (rev) {
            float dg = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                float dn = nrv[k] - nf[k];
                if (dn != 0.0f) {
                    dg += dn * grt[k]; dnu_s += dn;
                    if (J != NULL) dh_r += dn * hmol[k];
                }
            }
            float nl = -(-dg + dnu_s * ln_c_std);
            if (nl > 80.0f) nl = 80.0f; if (nl < -80.0f) nl = -80.0f;
            inv_kc = expf(nl);
        }
        float kr = rev ? (kf * inv_kc) : 0.0f;
        float pf = 1.0f, pr_v = 1.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            if (nf[k] > 0.0f) pf *= cvs_pow_nu(conc[k], nf[k]);
            if (rev && nrv[k] > 0.0f) pr_v *= cvs_pow_nu(conc[k], nrv[k]);
        }
        float qf = kf * pf, qr = rev ? (kr * pr_v) : 0.0f;
        float qnet = qf - qr;
        for (uint32_t k = 0u; k < ns; k++) {
            float dn = nrv[k] - nf[k];
            if (dn != 0.0f) om[k] += dn * qnet;
        }
        if (J != NULL) {
            float dlnkr_dT = rev ? (dlnkf_dT - dh_r / (rt * T) + dnu_s / T) : 0.0f;
            float dq_dT = qf * dlnkf_dT - qr * dlnkr_dT;
            float m_term = dkf_dM * pf - (rev ? (dkf_dM * inv_kc * pr_v) : 0.0f);
            float dq_dC[32];
            for (uint32_t j = 0u; j < ns; j++) {
                float dqf = 0.0f, dqr = 0.0f;
                if (nf[j] > 0.0f) {
                    float pj = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) { if (nf[j] > 1.0f) pj *= cvs_pow_nu(conc[j], nf[j] - 1.0f); }
                        else if (nf[m] > 0.0f) pj *= cvs_pow_nu(conc[m], nf[m]);
                    }
                    dqf = kf * nf[j] * pj;
                }
                if (rev && nrv[j] > 0.0f) {
                    float pj = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) { if (nrv[j] > 1.0f) pj *= cvs_pow_nu(conc[j], nrv[j] - 1.0f); }
                        else if (nrv[m] > 0.0f) pj *= cvs_pow_nu(conc[m], nrv[m]);
                    }
                    dqr = kr * nrv[j] * pj;
                }
                dq_dC[j] = (dqf - dqr) + (rtype != 0 ? (m_term * tb[j]) : 0.0f);
            }
            for (uint32_t i = 0u; i < ns; i++) {
                float dn = nrv[i] - nf[i];
                if (dn == 0.0f) continue;
                dw_dT[i] += dn * dq_dT;
                for (uint32_t j = 0u; j < ns; j++) dw_dC[i * ns + j] += dn * dq_dC[j];
            }
        }
    }
    float qe = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        f[k] = (om[k] * wk[k]) / rho;
        qe -= ek[k] * om[k] * wk[k];
    }
    float fT = qe / (rho * cx);
    f[ns] = fT;
    if (J != NULL) {
        memset(J, 0, (size_t)M * M * sizeof(float));
        float sum_dwCC[32];
        for (uint32_t i = 0u; i < ns; i++) {
            float sm = 0.0f;
            for (uint32_t m = 0u; m < ns; m++) sm += dw_dC[i * ns + m] * conc[m];
            sum_dwCC[i] = sm;
        }
        for (uint32_t i = 0u; i < ns; i++) {
            float sc_i = wk[i] / rho;
            for (uint32_t j = 0u; j < ns; j++) {
                float dwi_dYj = dw_dC[i * ns + j] * (rho / wk[j]);
                float dlnr = -w_mean / wk[j];
                J[i * M + j] = sc_i * (dwi_dYj + sum_dwCC[i] * dlnr) - f[i] * dlnr;
            }
            J[i * M + ns] = sc_i * (dw_dT[i] - sum_dwCC[i] / T) + f[i] / T;
        }
        for (uint32_t j = 0u; j < ns; j++) {
            float sm = 0.0f;
            for (uint32_t i = 0u; i < ns; i++) sm += ek[i] * J[i * M + j];
            J[ns * M + j] = (-sm - fT * cpk[j]) / cx;
        }
        float sm = 0.0f;
        for (uint32_t i = 0u; i < ns; i++) sm += ek[i] * J[i * M + ns] + cpk[i] * f[i];
        J[ns * M + ns] = -sm / cx;
    }
}

static void cvs_ignite_base_cpu(const cvs_state *s, int use_vforce)
{
    const uint32_t nc = s->d0, ns = s->d1, nr = s->ign_p.n_rxns;
    const uint32_t nst = s->d2, M = ns + 1u;
    const float h = s->ign_p.dt;
    const float *t_in = (const float *)s->in0.contents;
    const float *p_in = (const float *)s->in1.contents;
    const float *y_in = (const float *)s->in2.contents;
    const float *n7 = (const float *)s->in3.contents;
    const float *rc_all = (const float *)s->in4.contents;
    const float *nf_all = (const float *)s->in5.contents;
    const float *nr_all = (const float *)s->in6.contents;
    const float *tb_all = (const float *)s->in7.contents;
    float *y_out = (float *)s->b0.contents;
    float *t_out = (float *)s->b1.contents;
    float *p_out = (float *)s->b2.contents;
    float *ws_all = (float *)s->ws_base;
    const size_t ws_st = s->ws_stride;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / CVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)nc * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = ws_all + tid * ws_st;
        float *v_in = ws, *v_out = ws + 128u;
        float z[33], z1[33], f0[33], f1[33], rhs[33], k1[33], k2[33];
        float J[33 * 33], A[33 * 33], A_copy[33 * 33];

        for (uint32_t c = c0; c < c1; c++) {
            float T0 = t_in[c], P0 = p_in[c];
            for (uint32_t k = 0u; k < ns; k++) z[k] = y_in[(size_t)c * ns + k];
            z[ns] = T0;
            float e0 = 0.0f;
            {
                float lnT = logf(T0), rt = CVS_RU_F * T0;
                for (uint32_t k = 0u; k < ns; k++) {
                    float cpr, hrt, sr, grt;
                    cvs_nasa7_eval(n7 + (size_t)k * 16u, T0, lnT, &cpr, &hrt, &sr, &grt);
                    e0 += z[k] * ((hrt * rt) / n7[(size_t)k * 16u + 1u]);
                }
            }
            for (uint32_t st = 0u; st < nst; st++) {
                cvs_ign_rhs_jac(n7, rc_all, nf_all, nr_all, tb_all, ns, nr, P0,
                                z, f0, J, use_vforce, v_in, v_out);
                float gh = CVS_ROS2_GAMMA * h;
                for (uint32_t i = 0u; i < M; i++) {
                    for (uint32_t j = 0u; j < M; j++) {
                        A[i * M + j] = (i == j ? 1.0f : 0.0f) - gh * J[i * M + j];
                    }
                    rhs[i] = h * f0[i];
                }
                memcpy(A_copy, A, (size_t)M * M * sizeof(float));
                cvs_lu_solve_small(A_copy, M, rhs, k1);
                for (uint32_t i = 0u; i < M; i++) z1[i] = z[i] + k1[i];
                if (z1[ns] < 50.0f) z1[ns] = 50.0f;
                if (z1[ns] > 25000.0f) z1[ns] = 25000.0f;
                cvs_ign_rhs_jac(n7, rc_all, nf_all, nr_all, tb_all, ns, nr, P0,
                                z1, f1, NULL, use_vforce, v_in, v_out);
                for (uint32_t i = 0u; i < M; i++) rhs[i] = h * f1[i] - 2.0f * k1[i];
                cvs_lu_solve_small(A, M, rhs, k2);
                float zn[33];
                int bad_u = 0;
                for (uint32_t i = 0u; i < M; i++) {
                    zn[i] = z[i] + 1.5f * k1[i] + 0.5f * k2[i];
                    if (!isfinite(zn[i]) || (i < ns && zn[i] < -0.25f)) bad_u = 1;
                }
                if (bad_u || zn[ns] < 50.0f || zn[ns] > 25000.0f) {
                    float max_inv = 1.0f;
                    for (uint32_t i = 0u; i < M; i++) {
                        float inv_a = 1.0f;
                        if (i < ns && k1[i] < 0.0f && z[i] + k1[i] < 0.0f) {
                            float den = 0.9f * fmaxf(0.0f, z[i]);
                            inv_a = den > 1.0e-12f ? ((-k1[i]) / den) : 1.0e6f;
                        } else if (i == ns && fabsf(k1[i]) > 0.25f * z[i]) {
                            inv_a = fabsf(k1[i]) / (0.25f * z[i]);
                        }
                        if (inv_a > max_inv) max_inv = inv_a;
                    }
                    float alpha = 1.0f / fmaxf(1.0f, max_inv);
                    for (uint32_t i = 0u; i < M; i++) zn[i] = z[i] + alpha * k1[i];
                }
                for (uint32_t i = 0u; i < M; i++) z[i] = zn[i];
                float ysum = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) {
                    if (z[k] < 0.0f) z[k] = 0.0f;
                    ysum += z[k];
                }
                if (ysum > 0.0f) for (uint32_t k = 0u; k < ns; k++) z[k] /= ysum;
                // Energy projection
                float Tp = z[ns];
                if (Tp < 50.0f) Tp = 50.0f; if (Tp > 25000.0f) Tp = 25000.0f;
                for (int it = 0; it < 8; it++) {
                    float lnT = logf(Tp), rt = CVS_RU_F * Tp, ep = 0.0f, cp = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) {
                        float cpr, hrt, sr, grt;
                        cvs_nasa7_eval(n7 + (size_t)k * 16u, Tp, lnT, &cpr, &hrt, &sr, &grt);
                        float wk = n7[(size_t)k * 16u + 1u];
                        ep += z[k] * ((hrt * rt) / wk);
                        cp += z[k] * ((cpr * CVS_RU_F) / wk);
                    }
                    float dT = (e0 - ep) / cp;
                    if (fabsf(dT) > 500.0f) dT = dT > 0.0f ? 500.0f : -500.0f;
                    Tp += dT;
                    if (Tp < 50.0f) Tp = 50.0f; if (Tp > 25000.0f) Tp = 25000.0f;
                    if (fabsf(dT) < 1.0e-5f * Tp) break;
                }
                z[ns] = Tp;
            }
            for (uint32_t k = 0u; k < ns; k++) y_out[(size_t)c * ns + k] = z[k];
            t_out[c] = z[ns];
            p_out[c] = P0;
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 3 Base: Gibbs Equilibrium ($NEWLAPACK sgesv_ + 10c GCD & 10c GCD)
// ---------------------------------------------------------------------------

static void cvs_equil_base_cpu(const cvs_state *s, int use_lapack)
{
    const uint32_t nst = s->d0, ns = s->d1, ne = s->d2;
    const uint32_t max_it = s->eq_p.max_iters;
    const float tol = s->eq_p.tol;
    const float ln_pref = logf(CVS_PREF_F);
    const float *t_in = (const float *)s->in0.contents;
    const float *p_in = (const float *)s->in1.contents;
    const float *n0_in = (const float *)s->in2.contents;
    const float *n7 = (const float *)s->in3.contents;
    const float *em = (const float *)s->in4.contents;
    float *xo = (float *)s->b0.contents;
    float *to = (float *)s->b1.contents;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)nst * tid) / CVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)nst * (tid + 1u)) / CVS_CPU_THREADS);
        float b_vec[8], nk[32], ln_nk[32], cpr[32], hrt[32], mu[32], dln_nk[32];
        float A[100], rhs[10], sol[10];
        const uint32_t M = ne + 2u;

        for (uint32_t idx = s0; idx < s1; idx++) {
            float T0 = t_in[idx], P = p_in[idx];
            const float *n0 = n0_in + (size_t)idx * ns;
            float n0_sum = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) n0_sum += n0[k];
            for (uint32_t e = 0u; e < ne; e++) {
                float sm = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) sm += em[(size_t)e * ns + k] * n0[k];
                b_vec[e] = sm;
            }
            float H0 = 0.0f, lnT0 = logf(T0), rt0 = CVS_RU_F * T0;
            for (uint32_t k = 0u; k < ns; k++) {
                if (n0[k] > 0.0f) {
                    float cp_, h_, s_, g_;
                    cvs_nasa7_eval(n7 + (size_t)k * 16u, T0, lnT0, &cp_, &h_, &s_, &g_);
                    H0 += n0[k] * (h_ * rt0);
                }
            }
            float n_tot = 0.0f, seed_fl = (0.1f * n0_sum) / (float)ns;
            for (uint32_t k = 0u; k < ns; k++) {
                float v = n0[k] > seed_fl ? n0[k] : seed_fl;
                nk[k] = v; ln_nk[k] = logf(v); n_tot += v;
            }
            float ln_n = logf(n_tot);
            float T = T0 < 2000.0f ? 2000.0f : T0;
            float lnT = logf(T);
            float ln_p_rat = logf(P) - ln_pref;

            for (uint32_t it = 0u; it < max_it; it++) {
                float rt = CVS_RU_F * T, sum_n = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) {
                    float s_, g_;
                    cvs_nasa7_eval(n7 + (size_t)k * 16u, T, lnT, &cpr[k], &hrt[k], &s_, &g_);
                    mu[k] = g_ + (ln_nk[k] - ln_n) + ln_p_rat;
                    sum_n += nk[k];
                }
                memset(A, 0, (size_t)M * M * sizeof(float));
                memset(rhs, 0, (size_t)M * sizeof(float));
                for (uint32_t ii = 0u; ii < ne; ii++) {
                    const float *eri = em + (size_t)ii * ns;
                    float s_en = 0.0f, s_eng = 0.0f, s_enh = 0.0f;
                    for (uint32_t jj = ii; jj < ne; jj++) {
                        const float *erj = em + (size_t)jj * ns;
                        float aij = 0.0f;
                        for (uint32_t k = 0u; k < ns; k++) aij += eri[k] * erj[k] * nk[k];
                        A[ii * M + jj] = aij; A[jj * M + ii] = aij;
                    }
                    for (uint32_t k = 0u; k < ns; k++) {
                        float en = eri[k] * nk[k];
                        s_en += en; s_eng += en * mu[k]; s_enh += en * hrt[k];
                    }
                    A[ii * M + ne] = s_en; A[ne * M + ii] = s_en;
                    A[ii * M + ne + 1u] = s_enh; A[(ne + 1u) * M + ii] = s_enh;
                    rhs[ii] = (b_vec[ii] - s_en) + s_eng;
                }
                float s_ng = 0.0f, s_nh = 0.0f, s_nhg = 0.0f, s_ncp = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) {
                    float nh = nk[k] * hrt[k];
                    s_ng += nk[k] * mu[k];
                    s_nh += nh; s_nhg += nh * mu[k];
                    s_ncp += nk[k] * (cpr[k] + hrt[k] * hrt[k]);
                }
                A[ne * M + ne] = sum_n - n_tot;
                rhs[ne] = (n_tot - sum_n) + s_ng;
                A[ne * M + ne + 1u] = s_nh; A[(ne + 1u) * M + ne] = s_nh;
                A[(ne + 1u) * M + ne + 1u] = s_ncp;
                rhs[ne + 1u] = (H0 / rt - s_nh) + s_nhg;

                if (use_lapack) {
                    // A is symmetric so row-major == col-major for LAPACK sgesv_
                    __LAPACK_int n_lap = (__LAPACK_int)M, nrhs = 1, info = 0;
                    __LAPACK_int ipiv[10];
                    memcpy(sol, rhs, (size_t)M * sizeof(float));
                    sgesv_(&n_lap, &nrhs, A, &n_lap, ipiv, sol, &n_lap, &info);
                } else {
                    cvs_lu_solve_small(A, M, rhs, sol);
                }
                float dln_n = sol[ne], dln_T = sol[ne + 1u];
                float lam = 1.0f, max_step = 0.0f;
                if (fabsf(dln_T) > 0.4f) { float lt = 0.4f / fabsf(dln_T); if (lt < lam) lam = lt; }
                if (fabsf(dln_n) > 2.0f) { float ln_l = 2.0f / fabsf(dln_n); if (ln_l < lam) lam = ln_l; }
                for (uint32_t k = 0u; k < ns; k++) {
                    float pe = 0.0f;
                    for (uint32_t ii = 0u; ii < ne; ii++) pe += em[(size_t)ii * ns + k] * sol[ii];
                    float dk = pe + dln_n + hrt[k] * dln_T - mu[k];
                    dln_nk[k] = dk;
                    float xk = nk[k] / n_tot;
                    if (xk > 1.0e-8f) {
                        if (fabsf(dk) > 2.0f) { float lk = 2.0f / fabsf(dk); if (lk < lam) lam = lk; }
                        float wt = xk * fabsf(dk); if (wt > max_step) max_step = wt;
                    } else if (dk > 0.0f) {
                        float gap = ln_n - ln_nk[k] - 9.21034f;
                        float lim = gap > 2.0f ? gap : 2.0f;
                        if (dk > lim) { float lk = lim / dk; if (lk < lam) lam = lk; }
                    }
                }
                ln_n += lam * dln_n;
                if (ln_n < -60.0f) ln_n = -60.0f; if (ln_n > 60.0f) ln_n = 60.0f;
                n_tot = expf(ln_n);
                lnT += lam * dln_T;
                T = expf(lnT);
                if (T < 200.0f) { T = 200.0f; lnT = logf(T); }
                else if (T > 6000.0f) { T = 6000.0f; lnT = logf(T); }
                float min_ln = ln_n - 42.0f;
                for (uint32_t k = 0u; k < ns; k++) {
                    float v = ln_nk[k] + lam * dln_nk[k];
                    if (v < min_ln) v = min_ln; if (v > ln_n + 2.0f) v = ln_n + 2.0f;
                    ln_nk[k] = v; nk[k] = expf(v);
                }
                float e_err = 0.0f;
                for (uint32_t ii = 0u; ii < ne; ii++) {
                    float sm = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) sm += em[(size_t)ii * ns + k] * nk[k];
                    float re = fabsf(sm - b_vec[ii]) / (b_vec[ii] + 1.0e-12f);
                    if (re > e_err) e_err = re;
                }
                float sn = 0.0f; for (uint32_t k = 0u; k < ns; k++) sn += nk[k];
                float n_err = fabsf(sn - n_tot) / (n_tot + 1.0e-12f);
                if (e_err < tol && n_err < tol && max_step < tol &&
                    fabsf(dln_T) < tol && fabsf(dln_n) < tol) break;
            }
            float sf = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) sf += nk[k];
            for (uint32_t k = 0u; k < ns; k++) xo[(size_t)idx * ns + k] = nk[k] / sf;
            to[idx] = T;
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 4 Base: 1D Flamelets (Accelerate vDSP + 10c GCD & Zero-Malloc 10c GCD)
// ---------------------------------------------------------------------------

static inline float cvs_flame_xi(float yf0, float yo0, float T0, float dt_h,
                                 float a_pre, float t_act, float stoich_s,
                                 float q_over_cp)
{
    if (a_pre <= 0.0f || yf0 <= 0.0f || yo0 <= 0.0f) return 0.0f;
    float xi_max = yf0 < (yo0 / stoich_s) ? yf0 : (yo0 / stoich_s);
    if (xi_max <= 0.0f) return 0.0f;
    float dta = dt_h * a_pre;
    float lo = 0.0f, hi = xi_max;
    float ex0 = t_act > 0.0f ? expf(-t_act / T0) : 1.0f;
    float r0 = dta * yf0 * yo0 * ex0;
    float xi = r0 / (1.0f + dta * ex0 * (yo0 + stoich_s * yf0));
    if (xi > xi_max) xi = xi_max;
    for (int it = 0; it < 10; it++) {
        float yfi = yf0 - xi, yoi = yo0 - stoich_s * xi, Ti = T0 + q_over_cp * xi;
        float ex = (t_act > 0.0f && Ti > 1.0e-6f) ? expf(-t_act / Ti) : 1.0f;
        float prod = yfi * yoi;
        float g = xi - dta * prod * ex;
        if (g < 0.0f) lo = xi; else hi = xi;
        if (fabsf(g) <= 1.0e-7f * (xi_max + 1.0e-6f) || (hi - lo) <= 1.0e-7f * xi_max) break;
        float dprod = -(yoi + stoich_s * yfi);
        float dln = (t_act > 0.0f && Ti > 1.0e-6f) ? ((t_act * q_over_cp) / (Ti * Ti)) : 0.0f;
        float dg = 1.0f - dta * ex * (dprod + prod * dln);
        float nxt = 0.5f * (lo + hi);
        if (fabsf(dg) > 1.0e-12f && isfinite(dg)) {
            float cand = xi - g / dg;
            if (cand > lo && cand < hi) nxt = cand;
        }
        xi = nxt;
    }
    if (xi < 0.0f) xi = 0.0f; if (xi > xi_max) xi = xi_max;
    return xi;
}

static void cvs_flame1d_base_cpu(const cvs_state *s, int use_vdsp)
{
    const uint32_t B = s->d0, N = s->d1, nst = s->d2;
    const float dx = 1.0f / (float)(N - 1u);
    const float inv_dx2 = 1.0f / (dx * dx);
    const float dt = s->fl_p.dt, dt_h = 0.5f * dt;
    const float *yfi = (const float *)s->in0.contents;
    const float *yoi = (const float *)s->in1.contents;
    const float *ypi = (const float *)s->in2.contents;
    const float *ti  = (const float *)s->in3.contents;
    const float *cfg = (const float *)s->in4.contents;
    float *yfo = (float *)s->b0.contents;
    float *yoo = (float *)s->b1.contents;
    float *ypo = (float *)s->b2.contents;
    float *to  = (float *)s->b3.contents;
    float *ws_all = (float *)s->ws_base;
    const size_t ws_st = s->ws_stride;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t f0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t f1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = ws_all + tid * ws_st;
        float *u0 = ws, *u1 = ws + N, *u2 = ws + 2u * N, *u3 = ws + 3u * N;
        float *rv = ws + 4u * N, *cp_w = ws + 5u * N, *dp_w = ws + 6u * N;
        float *rhs_w = ws + 7u * N, *tmp_w = ws + 8u * N;
        float *fields[4] = {u0, u1, u2, u3};

        for (uint32_t f = f0; f < f1; f++) {
            const float *cf = cfg + (size_t)f * 16u;
            const size_t base = (size_t)f * N;
            float chi_st = cf[0], stoich_s = cf[2], heat_q = cf[3], cp_v = cf[4];
            float a_pre = cf[5], t_act = cf[6];
            float bc0[4] = {cf[8], cf[9], cf[10], cf[11]};
            float bc1[4] = {cf[12], cf[13], cf[14], cf[15]};
            float q_over_cp = heat_q / cp_v;

            memcpy(u0, yfi + base, (size_t)N * 4u);
            memcpy(u1, yoi + base, (size_t)N * 4u);
            memcpy(u2, ypi + base, (size_t)N * 4u);
            memcpy(u3, ti + base, (size_t)N * 4u);
            for (uint32_t i = 0u; i < N; i++) {
                float z = (float)i / (float)(N - 1u);
                float sz = sinf(CVS_PI_F * z);
                rv[i] = (0.25f * dt * (chi_st * sz * sz)) * inv_dx2;
            }
            // Precompute Thomas cp_w (identical across all 4 fields & steps!)
            cp_w[0] = 0.0f;
            for (uint32_t i = 1u; i + 1u < N; i++) {
                float r = rv[i];
                float denom = (1.0f + 2.0f * r) + r * cp_w[i - 1u];
                cp_w[i] = -r / denom;
            }
            cp_w[N - 1u] = 0.0f;

            for (uint32_t st = 0u; st < nst; st++) {
                for (uint32_t i = 1u; i + 1u < N; i++) {
                    float xi = cvs_flame_xi(u0[i], u1[i], u3[i], dt_h, a_pre,
                                            t_act, stoich_s, q_over_cp);
                    u0[i] -= xi; u1[i] -= stoich_s * xi;
                    u2[i] += (1.0f + stoich_s) * xi; u3[i] += q_over_cp * xi;
                }
                for (uint32_t m = 0u; m < 4u; m++) {
                    float *u = fields[m];
                    if (use_vdsp) {
                        vDSP_Length ni = (vDSP_Length)(N - 2u);
                        // tmp_w = u[i-1] + u[i+1] - 2*u[i]
                        float neg2 = -2.0f;
                        vDSP_vadd(u, 1, u + 2, 1, tmp_w, 1, ni);
                        vDSP_vsma(u + 1, 1, &neg2, tmp_w, 1, tmp_w, 1, ni);
                        // rhs_w[1..N-2] = u[1..N-2] + rv[1..N-2] * tmp_w
                        vDSP_vma(rv + 1, 1, tmp_w, 1, u + 1, 1, rhs_w + 1, 1, ni);
                        dp_w[0] = bc0[m];
                        for (uint32_t i = 1u; i + 1u < N; i++) {
                            float r = rv[i];
                            float denom = (1.0f + 2.0f * r) + r * cp_w[i - 1u];
                            dp_w[i] = (rhs_w[i] + r * dp_w[i - 1u]) / denom;
                        }
                    } else {
                        dp_w[0] = bc0[m];
                        for (uint32_t i = 1u; i + 1u < N; i++) {
                            float r = rv[i];
                            float d = r * u[i - 1u] + (1.0f - 2.0f * r) * u[i] + r * u[i + 1u];
                            float denom = (1.0f + 2.0f * r) + r * cp_w[i - 1u];
                            dp_w[i] = (d + r * dp_w[i - 1u]) / denom;
                        }
                    }
                    u[N - 1u] = bc1[m];
                    for (int i = (int)N - 2; i >= 0; i--) u[i] = dp_w[i] - cp_w[i] * u[i + 1];
                }
                for (uint32_t i = 1u; i + 1u < N; i++) {
                    float xi = cvs_flame_xi(u0[i], u1[i], u3[i], dt_h, a_pre,
                                            t_act, stoich_s, q_over_cp);
                    u0[i] -= xi; u1[i] -= stoich_s * xi;
                    u2[i] += (1.0f + stoich_s) * xi; u3[i] += q_over_cp * xi;
                }
            }
            memcpy(yfo + base, u0, (size_t)N * 4u);
            memcpy(yoo + base, u1, (size_t)N * 4u);
            memcpy(ypo + base, u2, (size_t)N * 4u);
            memcpy(to + base, u3, (size_t)N * 4u);
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 5 Base: 1D Reactive Euler Detonation (vDSP + 10c GCD & 10c GCD)
// ---------------------------------------------------------------------------

static inline float cvs_minmod(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline float cvs_det_burn(float lam0, float e_th0, float gam,
                                 float q_heat, float r_spec, float k_arrh,
                                 float t_act, float t_ign, float dt_h)
{
    if (k_arrh <= 0.0f || lam0 >= 1.0f) return lam0 > 1.0f ? 1.0f : lam0;
    const float gm1_r = (gam - 1.0f) / r_spec;
    float T0 = gm1_r * e_th0;
    if (T0 <= 1.0e-6f || (t_ign > 0.0f && T0 < t_ign)) return lam0;
    float lo = lam0, hi = 1.0f, dtk = dt_h * k_arrh;
    float ex0 = t_act > 0.0f ? expf(-t_act / T0) : 1.0f;
    float lam = lam0 + (dtk * (1.0f - lam0) * ex0) / (1.0f + dtk * ex0);
    if (lam > 1.0f) lam = 1.0f;
    for (int it = 0; it < 10; it++) {
        float rem = 1.0f - lam;
        float Ti = gm1_r * (e_th0 + q_heat * (lam - lam0));
        float ex = (t_act > 0.0f && Ti > 1.0e-6f) ? expf(-t_act / Ti) : 1.0f;
        float g = (lam - lam0) - dtk * rem * ex;
        if (g < 0.0f) lo = lam; else hi = lam;
        if (fabsf(g) <= 1.0e-7f || (hi - lo) <= 1.0e-7f) break;
        float dln = (t_act > 0.0f && Ti > 1.0e-6f) ? ((t_act * gm1_r * q_heat) / (Ti * Ti)) : 0.0f;
        float dg = 1.0f - dtk * ex * (-1.0f + rem * dln);
        float nxt = 0.5f * (lo + hi);
        if (fabsf(dg) > 1.0e-12f && isfinite(dg)) {
            float cand = lam - g / dg;
            if (cand > lo && cand < hi) nxt = cand;
        }
        lam = nxt;
    }
    if (lam < lam0) lam = lam0; if (lam > 1.0f) lam = 1.0f;
    return lam;
}

static inline void cvs_hllc(float rL, float uL, float pL, float lL,
                            float rR, float uR, float pR, float lR,
                            float gam, float q_heat, float *f0, float *f1,
                            float *f2, float *f3)
{
    const float gm1 = gam - 1.0f;
    float cL = sqrtf(fmaxf(1.0e-12f, (gam * pL) / rL));
    float cR = sqrtf(fmaxf(1.0e-12f, (gam * pR) / rR));
    float sL = fminf(uL - cL, uR - cR);
    float sR = fmaxf(uL + cL, uR + cR);
    float EL = pL / gm1 + 0.5f * rL * uL * uL + rL * q_heat * (1.0f - lL);
    float ER = pR / gm1 + 0.5f * rR * uR * uR + rR * q_heat * (1.0f - lR);
    float fL0 = rL * uL, fL1 = rL * uL * uL + pL, fL2 = (EL + pL) * uL, fL3 = rL * uL * lL;
    if (sL >= 0.0f) { *f0 = fL0; *f1 = fL1; *f2 = fL2; *f3 = fL3; return; }
    float fR0 = rR * uR, fR1 = rR * uR * uR + pR, fR2 = (ER + pR) * uR, fR3 = rR * uR * lR;
    if (sR <= 0.0f) { *f0 = fR0; *f1 = fR1; *f2 = fR2; *f3 = fR3; return; }
    float num_s = pR - pL + rL * uL * (sL - uL) - rR * uR * (sR - uR);
    float den_s = rL * (sL - uL) - rR * (sR - uR);
    float sM = fabsf(den_s) > 1.0e-20f ? (num_s / den_s) : (0.5f * (uL + uR));
    if (sM >= 0.0f) {
        float den = sL - sM;
        float fac = fabsf(den) > 1.0e-20f ? (rL * (sL - uL) / den) : rL;
        *f0 = fL0 + sL * (fac - rL);
        *f1 = fL1 + sL * (fac * sM - rL * uL);
        *f2 = fL2 + sL * (fac * (EL / rL + (sM - uL) * (sM + pL / (rL * (sL - uL)))) - EL);
        *f3 = fL3 + sL * (fac * lL - rL * lL);
    } else {
        float den = sR - sM;
        float fac = fabsf(den) > 1.0e-20f ? (rR * (sR - uR) / den) : rR;
        *f0 = fR0 + sR * (fac - rR);
        *f1 = fR1 + sR * (fac * sM - rR * uR);
        *f2 = fR2 + sR * (fac * (ER / rR + (sM - uR) * (sM + pR / (rR * (sR - uR)))) - ER);
        *f3 = fR3 + sR * (fac * lR - rR * lR);
    }
}

static void cvs_detonation_base_cpu(const cvs_state *s, int use_vdsp)
{
    const uint32_t B = s->d0, N = s->d1, nst = s->d2;
    const float dtdx = s->det_p.dt / s->det_p.dx;
    const float dt_h = 0.5f * s->det_p.dt;
    const float *ri = (const float *)s->in0.contents;
    const float *ui = (const float *)s->in1.contents;
    const float *pi = (const float *)s->in2.contents;
    const float *li = (const float *)s->in3.contents;
    const float *cfg = (const float *)s->in4.contents;
    float *ro = (float *)s->b0.contents;
    float *uo = (float *)s->b1.contents;
    float *po = (float *)s->b2.contents;
    float *lo = (float *)s->b3.contents;
    float *ws_all = (float *)s->ws_base;
    const size_t ws_st = s->ws_stride;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t t0 = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        uint32_t t1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        float *ws = ws_all + tid * ws_st;
        // SoA buffers: U0[4*N], U1[4*N], P[4*N], S[4*N], F[4*(N+1)], df[N]
        float *U0 = ws;
        float *U1 = U0 + 4u * N;
        float *P  = U1 + 4u * N;
        float *S  = P + 4u * N;
        float *F  = S + 4u * N;
        float *df_t = F + 4u * (N + 1u);

        for (uint32_t b = t0; b < t1; b++) {
            const float *cf = cfg + (size_t)b * 16u;
            float gam = cf[0], q_h = cf[1], r_sp = cf[2], k_ar = cf[3];
            float t_act = cf[4], t_ign = cf[5], gm1 = gam - 1.0f;
            const size_t base = (size_t)b * N;
            for (uint32_t i = 0u; i < N; i++) {
                float r = ri[base + i], u = ui[base + i], p = pi[base + i], l = li[base + i];
                U0[0u * N + i] = r; U0[1u * N + i] = r * u;
                U0[2u * N + i] = p / gm1 + 0.5f * r * u * u + r * q_h * (1.0f - l);
                U0[3u * N + i] = r * l;
            }
            for (uint32_t st = 0u; st < nst; st++) {
                // Half-step burn
                for (uint32_t i = 0u; i < N; i++) {
                    float r = fmaxf(1.0e-12f, U0[i]), u = U0[N + i] / r;
                    float l = U0[3u * N + i] / r;
                    if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                    float eth = U0[2u * N + i] / r - 0.5f * u * u - q_h * (1.0f - l);
                    U0[3u * N + i] = r * cvs_det_burn(l, eth, gam, q_h, r_sp, k_ar, t_act, t_ign, dt_h);
                }
                // 2-stage SSP-RK2 (Wall BC)
                for (int rk = 0; rk < 2; rk++) {
                    const float *Uc = (rk == 0) ? U0 : U1;
                    float *Ud = (rk == 0) ? U1 : U0;
                    for (uint32_t i = 0u; i < N; i++) {
                        float r = fmaxf(1.0e-12f, Uc[i]), u = Uc[N + i] / r;
                        float l = Uc[3u * N + i] / r;
                        if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                        float eth = Uc[2u * N + i] / r - 0.5f * u * u - q_h * (1.0f - l);
                        P[0u * N + i] = r; P[1u * N + i] = u;
                        P[2u * N + i] = fmaxf(1.0e-10f, gm1 * r * eth); P[3u * N + i] = l;
                    }
                    float gL[4] = {P[0], -P[N], P[2u * N], P[3u * N]};
                    float gR[4] = {P[N - 1u], -P[2u * N - 1u], P[3u * N - 1u], P[4u * N - 1u]};
                    for (uint32_t m = 0u; m < 4u; m++) {
                        const float *pm = P + m * N;
                        float *sm = S + m * N;
                        sm[0] = cvs_minmod(pm[0] - gL[m], pm[1] - pm[0]);
                        for (uint32_t i = 1u; i + 1u < N; i++) {
                            sm[i] = cvs_minmod(pm[i] - pm[i - 1u], pm[i + 1u] - pm[i]);
                        }
                        sm[N - 1u] = cvs_minmod(pm[N - 1u] - pm[N - 2u], gR[m] - pm[N - 1u]);
                    }
                    const uint32_t N1 = N + 1u;
                    for (uint32_t j = 0u; j <= N; j++) {
                        float rL, uL, pL, lL, rR, uR, pR, lR;
                        if (j == 0u) {
                            rL = gL[0]; uL = gL[1]; pL = gL[2]; lL = gL[3];
                            rR = P[0] - 0.5f * S[0]; uR = P[N] - 0.5f * S[N];
                            pR = P[2u * N] - 0.5f * S[2u * N]; lR = P[3u * N] - 0.5f * S[3u * N];
                        } else if (j == N) {
                            uint32_t i = N - 1u;
                            rL = P[i] + 0.5f * S[i]; uL = P[N + i] + 0.5f * S[N + i];
                            pL = P[2u * N + i] + 0.5f * S[2u * N + i]; lL = P[3u * N + i] + 0.5f * S[3u * N + i];
                            rR = gR[0]; uR = gR[1]; pR = gR[2]; lR = gR[3];
                        } else {
                            uint32_t iL = j - 1u, iR = j;
                            rL = P[iL] + 0.5f * S[iL]; uL = P[N + iL] + 0.5f * S[N + iL];
                            pL = P[2u * N + iL] + 0.5f * S[2u * N + iL]; lL = P[3u * N + iL] + 0.5f * S[3u * N + iL];
                            rR = P[iR] - 0.5f * S[iR]; uR = P[N + iR] - 0.5f * S[N + iR];
                            pR = P[2u * N + iR] - 0.5f * S[2u * N + iR]; lR = P[3u * N + iR] - 0.5f * S[3u * N + iR];
                        }
                        if (rL < 1.0e-12f) rL = 1.0e-12f; if (rR < 1.0e-12f) rR = 1.0e-12f;
                        if (pL < 1.0e-10f) pL = 1.0e-10f; if (pR < 1.0e-10f) pR = 1.0e-10f;
                        if (lL < 0.0f) lL = 0.0f; else if (lL > 1.0f) lL = 1.0f;
                        if (lR < 0.0f) lR = 0.0f; else if (lR > 1.0f) lR = 1.0f;
                        cvs_hllc(rL, uL, pL, lL, rR, uR, pR, lR, gam, q_h,
                                 &F[0u * N1 + j], &F[1u * N1 + j], &F[2u * N1 + j], &F[3u * N1 + j]);
                    }
                    if (use_vdsp) {
                        float neg_dtdx = -dtdx, half = 0.5f;
                        for (uint32_t m = 0u; m < 4u; m++) {
                            const float *fm = F + m * N1;
                            vDSP_vsub(fm, 1, fm + 1, 1, df_t, 1, N); // F[i+1] - F[i]
                            if (rk == 0) {
                                vDSP_vsma(df_t, 1, &neg_dtdx, Uc + m * N, 1, Ud + m * N, 1, N);
                            } else {
                                vDSP_vsma(df_t, 1, &neg_dtdx, Uc + m * N, 1, df_t, 1, N);
                                vDSP_vadd(U0 + m * N, 1, df_t, 1, Ud + m * N, 1, N);
                                vDSP_vsmul(Ud + m * N, 1, &half, Ud + m * N, 1, N);
                            }
                        }
                    } else {
                        for (uint32_t m = 0u; m < 4u; m++) {
                            const float *fm = F + m * N1;
                            const float *ucm = Uc + m * N;
                            float *udm = Ud + m * N;
                            const float *u0m = U0 + m * N;
                            if (rk == 0) {
                                for (uint32_t i = 0u; i < N; i++) udm[i] = ucm[i] - dtdx * (fm[i + 1u] - fm[i]);
                            } else {
                                for (uint32_t i = 0u; i < N; i++) {
                                    udm[i] = 0.5f * (u0m[i] + (ucm[i] - dtdx * (fm[i + 1u] - fm[i])));
                                }
                            }
                        }
                    }
                }
                // Half-step burn
                for (uint32_t i = 0u; i < N; i++) {
                    float r = fmaxf(1.0e-12f, U0[i]), u = U0[N + i] / r;
                    float l = U0[3u * N + i] / r;
                    if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                    float eth = U0[2u * N + i] / r - 0.5f * u * u - q_h * (1.0f - l);
                    U0[3u * N + i] = r * cvs_det_burn(l, eth, gam, q_h, r_sp, k_ar, t_act, t_ign, dt_h);
                }
            }
            for (uint32_t i = 0u; i < N; i++) {
                float r = U0[i], u = U0[N + i] / r, l = U0[3u * N + i] / r;
                if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                float pr = fmaxf(1.0e-10f, gm1 * r * (U0[2u * N + i] / r - 0.5f * u * u - q_h * (1.0f - l)));
                ro[base + i] = r; uo[base + i] = u; po[base + i] = pr; lo[base + i] = l;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 6 Base: Evaporating Spray & MOMIC Soot (vForce + 10c GCD & 10c GCD)
// ---------------------------------------------------------------------------

static inline void cvs_momic_half(float *m0, float *m1, float *m2, float dt_h,
                                  float ssrc, float k_nuc, float m_nuc,
                                  float k_sg, float k_ox)
{
    float rn = k_nuc * ssrc;
    if (rn > 0.0f) {
        float dm0 = rn * dt_h;
        *m0 += dm0;
        *m1 += m_nuc * dm0;
        *m2 += (m_nuc * m_nuc) * dm0;
    }
    float ks = (k_sg - k_ox) * ssrc;
    if (ks != 0.0f && *m0 > 1.0e-30f && *m1 > 1.0e-38f && *m2 > 1.0e-38f) {
        float l0 = logf(*m0), l1 = logf(*m1), l2 = logf(*m2);
        float m23 = expf((2.0f / 9.0f) * l0 + (8.0f / 9.0f) * l1 - (1.0f / 9.0f) * l2);
        float m53 = expf((-1.0f / 9.0f) * l0 + (5.0f / 9.0f) * l1 + (5.0f / 9.0f) * l2);
        float n1 = *m1 + ks * m23 * dt_h;
        float n2 = *m2 + 2.0f * ks * m53 * dt_h;
        *m1 = n1 > 0.0f ? n1 : 0.0f;
        *m2 = n2 > 0.0f ? n2 : 0.0f;
    }
}

static void cvs_spray_base_cpu(const cvs_state *s, int use_vforce)
{
    const uint32_t nd = s->d0, nst = s->d1;
    const bm_combust_spray_params *p = &s->sp_p;
    const float *di = (const float *)s->in0.contents;
    const float *gi = (const float *)s->in1.contents;
    const float *si = (const float *)s->in2.contents;
    float *do_b = (float *)s->b0.contents;
    float *so_b = (float *)s->b1.contents;
    const float dt = p->dt, dt_h = 0.5f * dt;
    const float inv_tboil = 1.0f / p->t_boil;
    const float cc = (p->lv_heat * p->w_vap) / CVS_RU_F;
    const float sc_c = cbrtf(p->schmidt), pr_c = cbrtf(p->prandtl);
    const float phi_b = (p->cp_vap / p->cp_gas) * (p->prandtl / p->schmidt);
    const float pi_r6 = (CVS_PI_F * p->rho_l) / 6.0f;
    const float d_min = 1.0e-9f;
    float *ws_all = (float *)s->ws_base;
    const size_t ws_st = s->ws_stride;

    dispatch_apply(CVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t d0 = (uint32_t)(((uint64_t)nd * tid) / CVS_CPU_THREADS);
        uint32_t d1 = (uint32_t)(((uint64_t)nd * (tid + 1u)) / CVS_CPU_THREADS);
        if (use_vforce) {
            enum { CH = 64 };
            float *ws = ws_all + tid * ws_st;
            float *x = ws, *y = x + CH, *vx = y + CH, *vy = vx + CH;
            float *D = vy + CH, *D2 = D + CH, *Td = D2 + CH, *mv = Td + CH, *qg = mv + CH;
            float *m0 = qg + CH, *m1 = m0 + CH, *m2 = m1 + CH;
            float *t0 = m2 + CH, *t1 = t0 + CH, *t2 = t1 + CH, *t3 = t2 + CH;
            for (uint32_t base = d0; base < d1; base += CH) {
                int len = (int)((base + CH <= d1) ? CH : (d1 - base));
                for (int i = 0; i < len; i++) {
                    const float *dr = di + (size_t)(base + (uint32_t)i) * 8u;
                    const float *st = si + (size_t)(base + (uint32_t)i) * 4u;
                    x[i] = dr[0]; y[i] = dr[1]; vx[i] = dr[2]; vy[i] = dr[3];
                    D[i] = dr[4]; D2[i] = dr[4] * dr[4]; Td[i] = dr[5]; mv[i] = dr[6]; qg[i] = dr[7];
                    m0[i] = st[0]; m1[i] = st[1]; m2[i] = st[2];
                }
                for (uint32_t st = 0u; st < nst; st++) {
                    for (int i = 0; i < len; i++) {
                        const float *gs = gi + (size_t)(base + (uint32_t)i) * 8u;
                        float rvx = vx[i] - gs[0], rvy = vy[i] - gs[1];
                        t0[i] = rvx * rvx + rvy * rvy;
                        float cca = cc * (inv_tboil - 1.0f / Td[i]);
                        if (cca > 40.0f) cca = 40.0f; if (cca < -60.0f) cca = -60.0f;
                        t1[i] = cca;
                    }
                    vvsqrtf(t2, t0, &len); // vrel
                    vvexpf(t3, t1, &len);  // exp(cc_arg)
                    for (int i = 0; i < len; i++) {
                        const float *gs = gi + (size_t)(base + (uint32_t)i) * 8u;
                        float Di = D[i];
                        if (Di > d_min) {
                            float Re = (gs[4] * t2[i] * Di) / gs[5];
                            float fD = (Re <= 1000.0f) ? (1.0f + 0.15f * powf(Re, 0.687f))
                                                       : ((0.44f * Re) / 24.0f);
                            float tau_p = (p->rho_l * D2[i]) / (18.0f * gs[5]);
                            t0[i] = (tau_p > 1.0e-20f) ? (-(fD * dt) / tau_p) : -80.0f;
                            float ps = p->p_ref * t3[i];
                            float xs = ps / gs[3];
                            if (xs > 0.999999f) xs = 0.999999f;
                            float ys = (xs * p->w_vap) / (xs * p->w_vap + (1.0f - xs) * p->w_gas);
                            float bm = (ys > gs[6]) ? ((ys - gs[6]) / (1.0f - ys)) : 0.0f;
                            t1[i] = 1.0f + bm;
                            t2[i] = Re;
                        } else {
                            t0[i] = 0.0f; t1[i] = 1.0f; t2[i] = 0.0f;
                        }
                    }
                    vvexpf(t0, t0, &len);  // decay
                    vvlogf(t1, t1, &len);  // ln(1 + B_M)
                    vvsqrtf(t3, t2, &len); // sqrt(Re)
                    for (int i = 0; i < len; i++) {
                        const float *gs = gi + (size_t)(base + (uint32_t)i) * 8u;
                        float Di = D[i];
                        if (Di > d_min) {
                            float rvx = vx[i] - gs[0], rvy = vy[i] - gs[1];
                            float vxn = gs[0] + rvx * t0[i];
                            float vyn = gs[1] + rvy * t0[i];
                            x[i] += 0.5f * (vx[i] + vxn) * dt;
                            y[i] += 0.5f * (vy[i] + vyn) * dt;
                            vx[i] = vxn; vy[i] = vyn;

                            float sqRe = t3[i], ln1bm = t1[i];
                            float Sh = 2.0f + 0.6f * sqRe * sc_c;
                            float Nu = 2.0f + 0.6f * sqRe * pr_c;
                            float kevap = ((4.0f * gs[5]) / (p->rho_l * p->schmidt)) * Sh * ln1bm;
                            float D2n = D2[i] - kevap * dt;
                            if (D2n < 0.0f) D2n = 0.0f;
                            float Dn = sqrtf(D2n);
                            float m_old = pi_r6 * (Di * D2[i]);
                            float m_new = pi_r6 * (Dn * D2n);
                            float dm = m_old - m_new;
                            if (dm < 0.0f) dm = 0.0f;
                            mv[i] += dm;
                            if (m_old > 1.0e-30f) {
                                float phi = phi_b * (Sh / Nu);
                                float ln1bt = phi * ln1bm;
                                float bt = expf(ln1bt) - 1.0f;
                                float fT = (bt > 1.0e-5f) ? (ln1bt / bt) : (1.0f - 0.5f * bt);
                                float d_mid = 0.5f * (Di + Dn);
                                float h_cond = CVS_PI_F * p->k_gas * d_mid * Nu * fT;
                                float mcp = m_old * p->cp_l;
                                float alpha_t = (h_cond * dt) / mcp;
                                float lat_dT = (dm * p->lv_heat) / mcp;
                                float Tdn = (Td[i] + alpha_t * gs[2] - lat_dT) / (1.0f + alpha_t);
                                if (Tdn < 100.0f) Tdn = 100.0f;
                                if (Tdn > p->t_boil) Tdn = p->t_boil;
                                qg[i] += h_cond * (gs[2] - Tdn) * dt;
                                Td[i] = Tdn;
                            }
                            D2[i] = D2n; D[i] = Dn;
                        } else {
                            x[i] += vx[i] * dt; y[i] += vy[i] * dt;
                        }
                        float m0v = m0[i], m1v = m1[i], m2v = m2[i];
                        cvs_momic_half(&m0v, &m1v, &m2v, dt_h, gs[7], p->k_nuc, p->m_nuc, p->k_sg, p->k_ox);
                        if (p->beta_coag > 0.0f) {
                            float bdt = p->beta_coag * dt;
                            m0v = m0v / (1.0f + 0.5f * bdt * m0v);
                            m2v = m2v + bdt * (m1v * m1v);
                        }
                        cvs_momic_half(&m0v, &m1v, &m2v, dt_h, gs[7], p->k_nuc, p->m_nuc, p->k_sg, p->k_ox);
                        m0[i] = m0v; m1[i] = m1v; m2[i] = m2v;
                    }
                }
                for (int i = 0; i < len; i++) {
                    float *dro = do_b + (size_t)(base + (uint32_t)i) * 8u;
                    float *sto = so_b + (size_t)(base + (uint32_t)i) * 4u;
                    dro[0] = x[i]; dro[1] = y[i]; dro[2] = vx[i]; dro[3] = vy[i];
                    dro[4] = D[i]; dro[5] = Td[i]; dro[6] = mv[i]; dro[7] = qg[i];
                    sto[0] = m0[i]; sto[1] = m1[i]; sto[2] = m2[i]; sto[3] = 0.0f;
                }
            }
        } else {
            for (uint32_t d = d0; d < d1; d++) {
                const float *dr = di + (size_t)d * 8u;
                const float *gs = gi + (size_t)d * 8u;
                const float *st = si + (size_t)d * 4u;
                float x = dr[0], y = dr[1], vx = dr[2], vy = dr[3];
                float D = dr[4], D2 = D * D, Td = dr[5], mv = dr[6], qg = dr[7];
                float m0 = st[0], m1 = st[1], m2 = st[2];
                const float kevap_fac = (4.0f * gs[5]) / (p->rho_l * p->schmidt);
                for (uint32_t k = 0u; k < nst; k++) {
                    if (D > d_min) {
                        float rvx = vx - gs[0], rvy = vy - gs[1];
                        float vrel = sqrtf(rvx * rvx + rvy * rvy);
                        float Re = (gs[4] * vrel * D) / gs[5];
                        float fD = (Re <= 1000.0f) ? (1.0f + 0.15f * powf(Re, 0.687f))
                                                   : ((0.44f * Re) / 24.0f);
                        float tau_p = (p->rho_l * D2) / (18.0f * gs[5]);
                        float decay = (tau_p > 1.0e-20f) ? expf(-(fD * dt) / tau_p) : 0.0f;
                        float vxn = gs[0] + rvx * decay, vyn = gs[1] + rvy * decay;
                        x += 0.5f * (vx + vxn) * dt; y += 0.5f * (vy + vyn) * dt;
                        vx = vxn; vy = vyn;

                        float sqRe = sqrtf(Re);
                        float Sh = 2.0f + 0.6f * sqRe * sc_c;
                        float Nu = 2.0f + 0.6f * sqRe * pr_c;
                        float cca = cc * (inv_tboil - 1.0f / Td);
                        if (cca > 40.0f) cca = 40.0f; if (cca < -60.0f) cca = -60.0f;
                        float ps = p->p_ref * expf(cca);
                        float xs = ps / gs[3];
                        if (xs > 0.999999f) xs = 0.999999f;
                        float ys = (xs * p->w_vap) / (xs * p->w_vap + (1.0f - xs) * p->w_gas);
                        float bm = (ys > gs[6]) ? ((ys - gs[6]) / (1.0f - ys)) : 0.0f;
                        float ln1bm = logf(1.0f + bm);
                        float kevap = kevap_fac * Sh * ln1bm;
                        float D2n = D2 - kevap * dt;
                        if (D2n < 0.0f) D2n = 0.0f;
                        float Dn = sqrtf(D2n);
                        float m_old = pi_r6 * (D * D2);
                        float m_new = pi_r6 * (Dn * D2n);
                        float dm = m_old - m_new;
                        if (dm < 0.0f) dm = 0.0f;
                        mv += dm;
                        if (m_old > 1.0e-30f) {
                            float phi = phi_b * (Sh / Nu);
                            float ln1bt = phi * ln1bm;
                            float bt = expf(ln1bt) - 1.0f;
                            float fT = (bt > 1.0e-5f) ? (ln1bt / bt) : (1.0f - 0.5f * bt);
                            float d_mid = 0.5f * (D + Dn);
                            float h_cond = CVS_PI_F * p->k_gas * d_mid * Nu * fT;
                            float mcp = m_old * p->cp_l;
                            float alpha_t = (h_cond * dt) / mcp;
                            float lat_dT = (dm * p->lv_heat) / mcp;
                            float Tdn = (Td + alpha_t * gs[2] - lat_dT) / (1.0f + alpha_t);
                            if (Tdn < 100.0f) Tdn = 100.0f;
                            if (Tdn > p->t_boil) Tdn = p->t_boil;
                            qg += h_cond * (gs[2] - Tdn) * dt;
                            Td = Tdn;
                        }
                        D2 = D2n; D = Dn;
                    } else {
                        x += vx * dt; y += vy * dt;
                    }
                    cvs_momic_half(&m0, &m1, &m2, dt_h, gs[7], p->k_nuc, p->m_nuc, p->k_sg, p->k_ox);
                    if (p->beta_coag > 0.0f) {
                        float bdt = p->beta_coag * dt;
                        m0 = m0 / (1.0f + 0.5f * bdt * m0);
                        m2 = m2 + bdt * (m1 * m1);
                    }
                    cvs_momic_half(&m0, &m1, &m2, dt_h, gs[7], p->k_nuc, p->m_nuc, p->k_sg, p->k_ox);
                }
                float *dro = do_b + (size_t)d * 8u;
                float *sto = so_b + (size_t)d * 4u;
                dro[0] = x; dro[1] = y; dro[2] = vx; dro[3] = vy;
                dro[4] = D; dro[5] = Td; dro[6] = mv; dro[7] = qg;
                sto[0] = m0; sto[1] = m1; sto[2] = m2; sto[3] = 0.0f;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Pillars 1, 4, 5 — Zero libbaremetal calls)
// ---------------------------------------------------------------------------

static MPSGraphTensor *cvs_const_f32(MPSGraph *g, const float *vals,
                                     NSArray<NSNumber *> *shape)
{
    NSUInteger n = 1u;
    for (NSNumber *d in shape) n *= d.unsignedIntegerValue;
    NSData *data = [NSData dataWithBytes:vals length:n * sizeof(float)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
}

// Pillar 1 MPSGraph: Batched NASA-7 + Arrhenius/Third-body/Lindemann/Troe + Kc
static int cvs_build_mps_kinetics(cvs_state *s)
{
    const uint32_t nc = s->d0, ns = s->d1, nr = s->d2;
    const float *n7 = (const float *)s->in3.contents;
    const float *rc_all = (const float *)s->in4.contents;
    const float *nf_all = (const float *)s->in5.contents;
    const float *nr_all = (const float *)s->in6.contents;
    const float *tb_all = (const float *)s->in7.contents;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *shT = @[@(nc), @1];
    NSArray<NSNumber *> *shY = @[@(nc), @(ns)];
    NSArray<NSNumber *> *shTh = @[@(nc), @4];

    MPSGraphTensor *tT = [g placeholderWithShape:shT dataType:MPSDataTypeFloat32 name:@"T"];
    MPSGraphTensor *tP = [g placeholderWithShape:shT dataType:MPSDataTypeFloat32 name:@"P"];
    MPSGraphTensor *tY = [g placeholderWithShape:shY dataType:MPSDataTypeFloat32 name:@"Y"];

    // Pack NASA-7 species constants [1, ns]
    float tmid[64], wk[64], inv_wk[64];
    float alo[7][64], ahi[7][64];
    for (uint32_t k = 0u; k < ns; k++) {
        const float *nk = n7 + (size_t)k * 16u;
        tmid[k] = nk[0]; wk[k] = nk[1]; inv_wk[k] = 1.0f / nk[1];
        for (int j = 0; j < 7; j++) { alo[j][k] = nk[2 + j]; ahi[j][k] = nk[9 + j]; }
    }
    NSArray<NSNumber *> *sh1S = @[@1, @(ns)];
    NSArray<NSNumber *> *shS1 = @[@(ns), @1];
    MPSGraphTensor *cTmid = cvs_const_f32(g, tmid, sh1S);
    MPSGraphTensor *cInvW = cvs_const_f32(g, inv_wk, sh1S);
    MPSGraphTensor *cInvW_col = cvs_const_f32(g, inv_wk, shS1);
    MPSGraphTensor *cRU = [g constantWithScalar:CVS_RU_F dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cLnPref = [g constantWithScalar:logf(CVS_PREF_F) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *isLo = [g lessThanWithPrimaryTensor:tT secondaryTensor:cTmid name:nil];

    MPSGraphTensor *a[7];
    for (int j = 0; j < 7; j++) {
        a[j] = [g selectWithPredicateTensor:isLo
                        truePredicateTensor:cvs_const_f32(g, alo[j], sh1S)
                       falsePredicateTensor:cvs_const_f32(g, ahi[j], sh1S) name:nil];
    }
    MPSGraphTensor *lnT = [g logarithmWithTensor:tT name:nil];
    MPSGraphTensor *T2 = [g multiplicationWithPrimaryTensor:tT secondaryTensor:tT name:nil];
    MPSGraphTensor *T3 = [g multiplicationWithPrimaryTensor:T2 secondaryTensor:tT name:nil];
    MPSGraphTensor *T4 = [g multiplicationWithPrimaryTensor:T2 secondaryTensor:T2 name:nil];
    MPSGraphTensor *rt = [g multiplicationWithPrimaryTensor:tT secondaryTensor:cRU name:nil];

    // Cp/R, H/RT, S/R, G/RT [nc, ns]
    MPSGraphTensor *cpr = [g additionWithPrimaryTensor:a[3]
        secondaryTensor:[g multiplicationWithPrimaryTensor:a[4] secondaryTensor:tT name:nil] name:nil];
    cpr = [g additionWithPrimaryTensor:a[2] secondaryTensor:[g multiplicationWithPrimaryTensor:cpr secondaryTensor:tT name:nil] name:nil];
    cpr = [g additionWithPrimaryTensor:a[1] secondaryTensor:[g multiplicationWithPrimaryTensor:cpr secondaryTensor:tT name:nil] name:nil];
    cpr = [g additionWithPrimaryTensor:a[0] secondaryTensor:[g multiplicationWithPrimaryTensor:cpr secondaryTensor:tT name:nil] name:nil];

    MPSGraphTensor *hrt = [g additionWithPrimaryTensor:a[0]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[1] secondaryTensor:tT name:nil] name:nil] name:nil];
    hrt = [g additionWithPrimaryTensor:hrt
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(1.0f/3.0f) dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[2] secondaryTensor:T2 name:nil] name:nil] name:nil];
    hrt = [g additionWithPrimaryTensor:hrt
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.25f dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[3] secondaryTensor:T3 name:nil] name:nil] name:nil];
    hrt = [g additionWithPrimaryTensor:hrt
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.2f dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[4] secondaryTensor:T4 name:nil] name:nil] name:nil];
    hrt = [g additionWithPrimaryTensor:hrt
        secondaryTensor:[g divisionWithPrimaryTensor:a[5] secondaryTensor:tT name:nil] name:nil];

    MPSGraphTensor *sr = [g additionWithPrimaryTensor:a[6]
        secondaryTensor:[g multiplicationWithPrimaryTensor:a[0] secondaryTensor:lnT name:nil] name:nil];
    sr = [g additionWithPrimaryTensor:sr secondaryTensor:[g multiplicationWithPrimaryTensor:a[1] secondaryTensor:tT name:nil] name:nil];
    sr = [g additionWithPrimaryTensor:sr
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[2] secondaryTensor:T2 name:nil] name:nil] name:nil];
    sr = [g additionWithPrimaryTensor:sr
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(1.0f/3.0f) dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[3] secondaryTensor:T3 name:nil] name:nil] name:nil];
    sr = [g additionWithPrimaryTensor:sr
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.25f dataType:MPSDataTypeFloat32]
            secondaryTensor:[g multiplicationWithPrimaryTensor:a[4] secondaryTensor:T4 name:nil] name:nil] name:nil];

    MPSGraphTensor *grt = [g subtractionWithPrimaryTensor:hrt secondaryTensor:sr name:nil];
    MPSGraphTensor *h_k = [g multiplicationWithPrimaryTensor:hrt secondaryTensor:rt name:nil];
    MPSGraphTensor *cp_k = [g multiplicationWithPrimaryTensor:cpr secondaryTensor:cRU name:nil];

    MPSGraphTensor *invW = [g matrixMultiplicationWithPrimaryTensor:tY secondaryTensor:cInvW_col name:nil];
    MPSGraphTensor *wMean = [g divisionWithPrimaryTensor:[g constantWithScalar:1.0f dataType:MPSDataTypeFloat32]
                                         secondaryTensor:invW name:nil];
    MPSGraphTensor *rho = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tP secondaryTensor:wMean name:nil]
                                       secondaryTensor:rt name:nil];
    MPSGraphTensor *conc = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rho secondaryTensor:tY name:nil]
                                              secondaryTensor:cInvW name:nil];
    MPSGraphTensor *cpMix = [g reductionSumWithTensor:
        [g multiplicationWithPrimaryTensor:tY
                           secondaryTensor:[g multiplicationWithPrimaryTensor:cp_k secondaryTensor:cInvW name:nil] name:nil]
                                                 axis:1 name:nil];

    // Pack reaction matrices: [ns, nr] transposed and [nr, ns]
    float *nfT = (float *)calloc((size_t)ns * nr, sizeof(float));
    float *nrT = (float *)calloc((size_t)ns * nr, sizeof(float));
    float *dnuT = (float *)calloc((size_t)ns * nr, sizeof(float));
    float *dnuM = (float *)calloc((size_t)nr * ns, sizeof(float));
    float *tbT = (float *)calloc((size_t)ns * nr, sizeof(float));
    float *aInf = (float *)calloc(nr, sizeof(float));
    float *bInf = (float *)calloc(nr, sizeof(float));
    float *eaInf = (float *)calloc(nr, sizeof(float));
    float *a0 = (float *)calloc(nr, sizeof(float));
    float *b0 = (float *)calloc(nr, sizeof(float));
    float *ea0 = (float *)calloc(nr, sizeof(float));
    float *alT = (float *)calloc(nr, sizeof(float));
    float *t3v = (float *)calloc(nr, sizeof(float));
    float *t1v = (float *)calloc(nr, sizeof(float));
    float *t2v = (float *)calloc(nr, sizeof(float));
    float *dnuS = (float *)calloc(nr, sizeof(float));
    float *revM = (float *)calloc(nr, sizeof(float));
    float *isTb = (float *)calloc(nr, sizeof(float));
    float *isFall = (float *)calloc(nr, sizeof(float));
    float *isTroe = (float *)calloc(nr, sizeof(float));
    if (!nfT||!nrT||!dnuT||!dnuM||!tbT||!aInf||!bInf||!eaInf||!a0||!b0||!ea0||
        !alT||!t3v||!t1v||!t2v||!dnuS||!revM||!isTb||!isFall||!isTroe) {
        free(nfT); free(nrT); free(dnuT); free(dnuM); free(tbT);
        free(aInf); free(bInf); free(eaInf); free(a0); free(b0); free(ea0);
        free(alT); free(t3v); free(t1v); free(t2v); free(dnuS);
        free(revM); free(isTb); free(isFall); free(isTroe);
        return 0;
    }
    for (uint32_t r = 0u; r < nr; r++) {
        const float *rc = rc_all + (size_t)r * 16u;
        aInf[r] = rc[0]; bInf[r] = rc[1]; eaInf[r] = rc[2] / CVS_RU_F;
        a0[r] = rc[3] > 0.0f ? rc[3] : 1.0f; b0[r] = rc[4]; ea0[r] = rc[5] / CVS_RU_F;
        alT[r] = rc[6]; t3v[r] = rc[7] > 0.0f ? rc[7] : 1.0f;
        t1v[r] = rc[8] > 0.0f ? rc[8] : 1.0f; t2v[r] = rc[9];
        int rt_i = (int)rc[10];
        revM[r] = rc[11];
        isTb[r] = (rt_i == 1) ? 1.0f : 0.0f;
        isFall[r] = (rt_i == 2 || rt_i == 3) ? 1.0f : 0.0f;
        isTroe[r] = (rt_i == 3) ? 1.0f : 0.0f;
        float ds = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            float fv = nf_all[(size_t)r * ns + k], rv = nr_all[(size_t)r * ns + k];
            nfT[(size_t)k * nr + r] = fv; nrT[(size_t)k * nr + r] = rv;
            dnuT[(size_t)k * nr + r] = rv - fv; dnuM[(size_t)r * ns + k] = rv - fv;
            tbT[(size_t)k * nr + r] = tb_all[(size_t)r * ns + k];
            ds += rv - fv;
        }
        dnuS[r] = ds;
    }

    NSArray<NSNumber *> *sh1R = @[@1, @(nr)];
    NSArray<NSNumber *> *shSR = @[@(ns), @(nr)];
    NSArray<NSNumber *> *shRS = @[@(nr), @(ns)];

    MPSGraphTensor *kInf = [g multiplicationWithPrimaryTensor:cvs_const_f32(g, aInf, sh1R)
        secondaryTensor:[g exponentWithTensor:[g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cvs_const_f32(g, bInf, sh1R) secondaryTensor:lnT name:nil]
            secondaryTensor:[g divisionWithPrimaryTensor:cvs_const_f32(g, eaInf, sh1R) secondaryTensor:tT name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *k0 = [g multiplicationWithPrimaryTensor:cvs_const_f32(g, a0, sh1R)
        secondaryTensor:[g exponentWithTensor:[g subtractionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:cvs_const_f32(g, b0, sh1R) secondaryTensor:lnT name:nil]
            secondaryTensor:[g divisionWithPrimaryTensor:cvs_const_f32(g, ea0, sh1R) secondaryTensor:tT name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *mConc = [g matrixMultiplicationWithPrimaryTensor:conc secondaryTensor:cvs_const_f32(g, tbT, shSR) name:nil];
    MPSGraphTensor *pr = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:k0 secondaryTensor:mConc name:nil]
                                      secondaryTensor:[g maximumWithPrimaryTensor:kInf secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *cOne = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *lind = [g divisionWithPrimaryTensor:pr secondaryTensor:[g additionWithPrimaryTensor:cOne secondaryTensor:pr name:nil] name:nil];

    // Troe F factor
    MPSGraphTensor *cAl = cvs_const_f32(g, alT, sh1R);
    MPSGraphTensor *e3 = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:tT secondaryTensor:cvs_const_f32(g, t3v, sh1R) name:nil] name:nil] name:nil];
    MPSGraphTensor *e1 = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:tT secondaryTensor:cvs_const_f32(g, t1v, sh1R) name:nil] name:nil] name:nil];
    MPSGraphTensor *cT2 = cvs_const_f32(g, t2v, sh1R);
    MPSGraphTensor *hasT2 = [g greaterThanWithPrimaryTensor:cT2 secondaryTensor:[g constantWithScalar:0.0f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *e2 = [g selectWithPredicateTensor:hasT2
        truePredicateTensor:[g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:cT2 secondaryTensor:tT name:nil] name:nil] name:nil]
       falsePredicateTensor:[g constantWithScalar:0.0f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *fc = [g additionWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:cOne secondaryTensor:cAl name:nil] secondaryTensor:e3 name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:cAl secondaryTensor:e1 name:nil] name:nil]
        secondaryTensor:e2 name:nil];
    fc = [g maximumWithPrimaryTensor:fc secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *lfc = [g multiplicationWithPrimaryTensor:[g logarithmWithTensor:fc name:nil]
                                             secondaryTensor:[g constantWithScalar:CVS_LOG10E_F dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *ccT = [g subtractionWithPrimaryTensor:[g constantWithScalar:-0.4f dataType:MPSDataTypeFloat32]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.67f dataType:MPSDataTypeFloat32] secondaryTensor:lfc name:nil] name:nil];
    MPSGraphTensor *nnT = [g subtractionWithPrimaryTensor:[g constantWithScalar:0.75f dataType:MPSDataTypeFloat32]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.27f dataType:MPSDataTypeFloat32] secondaryTensor:lfc name:nil] name:nil];
    MPSGraphTensor *lpr = [g multiplicationWithPrimaryTensor:[g logarithmWithTensor:[g maximumWithPrimaryTensor:pr secondaryTensor:[g constantWithScalar:1.0e-30f dataType:MPSDataTypeFloat32] name:nil] name:nil]
                                             secondaryTensor:[g constantWithScalar:CVS_LOG10E_F dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *xT = [g additionWithPrimaryTensor:lpr secondaryTensor:ccT name:nil];
    MPSGraphTensor *denT = [g subtractionWithPrimaryTensor:nnT
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.14f dataType:MPSDataTypeFloat32] secondaryTensor:xT name:nil] name:nil];
    MPSGraphTensor *uT = [g divisionWithPrimaryTensor:xT secondaryTensor:denT name:nil];
    MPSGraphTensor *logF = [g divisionWithPrimaryTensor:lfc
        secondaryTensor:[g additionWithPrimaryTensor:cOne secondaryTensor:[g multiplicationWithPrimaryTensor:uT secondaryTensor:uT name:nil] name:nil] name:nil];
    MPSGraphTensor *Ftroe = [g exponentWithTensor:[g multiplicationWithPrimaryTensor:logF secondaryTensor:[g constantWithScalar:CVS_LN10_F dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *cIsTroe = [g greaterThanWithPrimaryTensor:cvs_const_f32(g, isTroe, sh1R) secondaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *Ffac = [g selectWithPredicateTensor:cIsTroe truePredicateTensor:Ftroe falsePredicateTensor:cOne name:nil];
    MPSGraphTensor *kFall = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kInf secondaryTensor:lind name:nil] secondaryTensor:Ffac name:nil];
    MPSGraphTensor *kTb = [g multiplicationWithPrimaryTensor:kInf secondaryTensor:mConc name:nil];

    MPSGraphTensor *cIsTb = [g greaterThanWithPrimaryTensor:cvs_const_f32(g, isTb, sh1R) secondaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *cIsFall = [g greaterThanWithPrimaryTensor:cvs_const_f32(g, isFall, sh1R) secondaryTensor:[g constantWithScalar:0.5f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *kf = [g selectWithPredicateTensor:cIsTb truePredicateTensor:kTb falsePredicateTensor:kInf name:nil];
    kf = [g selectWithPredicateTensor:cIsFall truePredicateTensor:kFall falsePredicateTensor:kf name:nil];

    MPSGraphTensor *lnC = [g logarithmWithTensor:[g maximumWithPrimaryTensor:conc secondaryTensor:[g constantWithScalar:1.0e-38f dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *prodF = [g exponentWithTensor:[g matrixMultiplicationWithPrimaryTensor:lnC secondaryTensor:cvs_const_f32(g, nfT, shSR) name:nil] name:nil];
    MPSGraphTensor *prodR = [g exponentWithTensor:[g matrixMultiplicationWithPrimaryTensor:lnC secondaryTensor:cvs_const_f32(g, nrT, shSR) name:nil] name:nil];
    MPSGraphTensor *dG = [g matrixMultiplicationWithPrimaryTensor:grt secondaryTensor:cvs_const_f32(g, dnuT, shSR) name:nil];
    MPSGraphTensor *lnCstd = [g subtractionWithPrimaryTensor:cLnPref secondaryTensor:[g logarithmWithTensor:rt name:nil] name:nil];
    MPSGraphTensor *lnKc = [g additionWithPrimaryTensor:[g negativeWithTensor:dG name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cvs_const_f32(g, dnuS, sh1R) secondaryTensor:lnCstd name:nil] name:nil];
    MPSGraphTensor *kr = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kf secondaryTensor:[g exponentWithTensor:[g negativeWithTensor:lnKc name:nil] name:nil] name:nil]
                                            secondaryTensor:cvs_const_f32(g, revM, sh1R) name:nil];
    MPSGraphTensor *qnet = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kf secondaryTensor:prodF name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:kr secondaryTensor:prodR name:nil] name:nil];
    MPSGraphTensor *omega = [g matrixMultiplicationWithPrimaryTensor:qnet secondaryTensor:cvs_const_f32(g, dnuM, shRS) name:nil];
    MPSGraphTensor *qDot = [g negativeWithTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:h_k secondaryTensor:omega name:nil] axis:1 name:nil] name:nil];
    MPSGraphTensor *thermo = [g concatTensors:@[rho, wMean, cpMix, qDot] dimension:1 name:nil];

    free(nfT); free(nrT); free(dnuT); free(dnuM); free(tbT);
    free(aInf); free(bInf); free(eaInf); free(a0); free(b0); free(ea0);
    free(alT); free(t3v); free(t1v); free(t2v); free(dnuS);
    free(revM); free(isTb); free(isFall); free(isTroe);

    NSArray<MPSGraphTensor *> *feeds = @[tT, tP, tY];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:shT dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:shT dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:shY dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensor *> *targets = @[omega, thermo];
    if (!cvs_bundle_compile(&s->m0, g, feeds, ftypes, targets)) return 0;

    MPSGraphTensorData *dT = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shT dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dP = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shT dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dY = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shY dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dOm = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shY dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dTh = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shTh dataType:MPSDataTypeFloat32];
    return cvs_args_build(&s->m0, @[dT, dP, dY], @[dOm, dTh], &s->a_single);
}

// Helper: 1-step MPSGraph bracketed Newton chemistry for Pillar 4 flamelet
static void cvs_mps_flame_chem(MPSGraph *g, MPSGraphTensor *yf, MPSGraphTensor *yo,
                               MPSGraphTensor *yp, MPSGraphTensor *T,
                               MPSGraphTensor *cDta, MPSGraphTensor *cTact,
                               MPSGraphTensor *cS, MPSGraphTensor *cQcp,
                               MPSGraphTensor *cMaskInt,
                               MPSGraphTensor **yf_o, MPSGraphTensor **yo_o,
                               MPSGraphTensor **yp_o, MPSGraphTensor **T_o)
{
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cEps = [g constantWithScalar:1.0e-12f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1pS = [g additionWithPrimaryTensor:c1 secondaryTensor:cS name:nil];

    MPSGraphTensor *yfP = [g maximumWithPrimaryTensor:yf secondaryTensor:c0 name:nil];
    MPSGraphTensor *yoP = [g maximumWithPrimaryTensor:yo secondaryTensor:c0 name:nil];
    MPSGraphTensor *xiMax = [g minimumWithPrimaryTensor:yfP
        secondaryTensor:[g divisionWithPrimaryTensor:yoP secondaryTensor:cS name:nil] name:nil];
    MPSGraphTensor *lo = c0, *hi = xiMax;
    MPSGraphTensor *ex0 = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:cTact secondaryTensor:T name:nil] name:nil] name:nil];
    MPSGraphTensor *r0 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDta secondaryTensor:[g multiplicationWithPrimaryTensor:yfP secondaryTensor:yoP name:nil] name:nil] secondaryTensor:ex0 name:nil];
    MPSGraphTensor *den0 = [g additionWithPrimaryTensor:c1
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDta secondaryTensor:ex0 name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:yoP secondaryTensor:[g multiplicationWithPrimaryTensor:cS secondaryTensor:yfP name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *xi = [g minimumWithPrimaryTensor:[g divisionWithPrimaryTensor:r0 secondaryTensor:den0 name:nil] secondaryTensor:xiMax name:nil];

    for (int it = 0; it < 8; it++) {
        MPSGraphTensor *yfi = [g subtractionWithPrimaryTensor:yfP secondaryTensor:xi name:nil];
        MPSGraphTensor *yoi = [g subtractionWithPrimaryTensor:yoP secondaryTensor:[g multiplicationWithPrimaryTensor:cS secondaryTensor:xi name:nil] name:nil];
        MPSGraphTensor *Ti = [g additionWithPrimaryTensor:T secondaryTensor:[g multiplicationWithPrimaryTensor:cQcp secondaryTensor:xi name:nil] name:nil];
        MPSGraphTensor *ex = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:cTact secondaryTensor:Ti name:nil] name:nil] name:nil];
        MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:yfi secondaryTensor:yoi name:nil];
        MPSGraphTensor *gv = [g subtractionWithPrimaryTensor:xi secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDta secondaryTensor:prod name:nil] secondaryTensor:ex name:nil] name:nil];
        MPSGraphTensor *isNeg = [g lessThanWithPrimaryTensor:gv secondaryTensor:c0 name:nil];
        lo = [g selectWithPredicateTensor:isNeg truePredicateTensor:xi falsePredicateTensor:lo name:nil];
        hi = [g selectWithPredicateTensor:isNeg truePredicateTensor:hi falsePredicateTensor:xi name:nil];
        MPSGraphTensor *dprod = [g negativeWithTensor:[g additionWithPrimaryTensor:yoi secondaryTensor:[g multiplicationWithPrimaryTensor:cS secondaryTensor:yfi name:nil] name:nil] name:nil];
        MPSGraphTensor *dln = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cTact secondaryTensor:cQcp name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:Ti secondaryTensor:Ti name:nil] name:nil];
        MPSGraphTensor *dg = [g subtractionWithPrimaryTensor:c1
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDta secondaryTensor:ex name:nil]
                secondaryTensor:[g additionWithPrimaryTensor:dprod secondaryTensor:[g multiplicationWithPrimaryTensor:prod secondaryTensor:dln name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *safeDg = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:dg name:nil] secondaryTensor:cEps name:nil]
                                          truePredicateTensor:dg falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *cand = [g subtractionWithPrimaryTensor:xi secondaryTensor:[g divisionWithPrimaryTensor:gv secondaryTensor:safeDg name:nil] name:nil];
        MPSGraphTensor *mid = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:lo secondaryTensor:hi name:nil] name:nil];
        MPSGraphTensor *inB = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cand secondaryTensor:lo name:nil]
                                             secondaryTensor:[g lessThanWithPrimaryTensor:cand secondaryTensor:hi name:nil] name:nil];
        xi = [g selectWithPredicateTensor:inB truePredicateTensor:cand falsePredicateTensor:mid name:nil];
    }
    xi = [g multiplicationWithPrimaryTensor:xi secondaryTensor:cMaskInt name:nil];
    *yf_o = [g subtractionWithPrimaryTensor:yf secondaryTensor:xi name:nil];
    *yo_o = [g subtractionWithPrimaryTensor:yo secondaryTensor:[g multiplicationWithPrimaryTensor:cS secondaryTensor:xi name:nil] name:nil];
    *yp_o = [g additionWithPrimaryTensor:yp secondaryTensor:[g multiplicationWithPrimaryTensor:c1pS secondaryTensor:xi name:nil] name:nil];
    *T_o = [g additionWithPrimaryTensor:T secondaryTensor:[g multiplicationWithPrimaryTensor:cQcp secondaryTensor:xi name:nil] name:nil];
}

// Pillar 4 MPSGraph: 1-step Strang-split implicit Arrhenius + Crank-Nicolson PCR
static int cvs_build_mps_flame1d(cvs_state *s)
{
    const uint32_t B = s->d0, N = s->d1;
    const float dx = 1.0f / (float)(N - 1u);
    const float inv_dx2 = 1.0f / (dx * dx);
    const float dt = s->fl_p.dt, dt_h = 0.5f * dt;
    const float *cfg = (const float *)s->in4.contents;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(B), @(N)];
    NSArray<NSNumber *> *sh4 = @[@(B), @4, @(N)];
    MPSGraphTensor *tYf = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"yf"];
    MPSGraphTensor *tYo = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"yo"];
    MPSGraphTensor *tYp = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"yp"];
    MPSGraphTensor *tT  = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"T"];

    float *rArr = (float *)calloc((size_t)B * N, sizeof(float));
    float *bc0Arr = (float *)calloc((size_t)B * 4u, sizeof(float));
    float *bc1Arr = (float *)calloc((size_t)B * 4u, sizeof(float));
    float *dtaArr = (float *)calloc(B, sizeof(float));
    float *tactArr = (float *)calloc(B, sizeof(float));
    float *sArr = (float *)calloc(B, sizeof(float));
    float *qcpArr = (float *)calloc(B, sizeof(float));
    float *maskInt = (float *)calloc(N, sizeof(float));
    if (!rArr||!bc0Arr||!bc1Arr||!dtaArr||!tactArr||!sArr||!qcpArr||!maskInt) {
        free(rArr); free(bc0Arr); free(bc1Arr); free(dtaArr);
        free(tactArr); free(sArr); free(qcpArr); free(maskInt);
        return 0;
    }
    for (uint32_t i = 1u; i + 1u < N; i++) maskInt[i] = 1.0f;
    for (uint32_t f = 0u; f < B; f++) {
        const float *cf = cfg + (size_t)f * 16u;
        dtaArr[f] = dt_h * cf[5]; tactArr[f] = cf[6];
        sArr[f] = cf[2]; qcpArr[f] = cf[3] / cf[4];
        for (uint32_t m = 0u; m < 4u; m++) {
            bc0Arr[f * 4u + m] = cf[8 + m]; bc1Arr[f * 4u + m] = cf[12 + m];
        }
        for (uint32_t i = 0u; i < N; i++) {
            float z = (float)i / (float)(N - 1u);
            float sz = sinf(CVS_PI_F * z);
            rArr[(size_t)f * N + i] = (i == 0u || i + 1u == N) ? 0.0f : ((0.25f * dt * cf[0] * sz * sz) * inv_dx2);
        }
    }

    MPSGraphTensor *cDta = cvs_const_f32(g, dtaArr, @[@(B), @1]);
    MPSGraphTensor *cTact = cvs_const_f32(g, tactArr, @[@(B), @1]);
    MPSGraphTensor *cS = cvs_const_f32(g, sArr, @[@(B), @1]);
    MPSGraphTensor *cQcp = cvs_const_f32(g, qcpArr, @[@(B), @1]);
    MPSGraphTensor *cMaskInt = cvs_const_f32(g, maskInt, @[@1, @(N)]);
    MPSGraphTensor *cR = cvs_const_f32(g, rArr, @[@(B), @1, @(N)]);
    MPSGraphTensor *cBc0 = cvs_const_f32(g, bc0Arr, @[@(B), @4, @1]);
    MPSGraphTensor *cBc1 = cvs_const_f32(g, bc1Arr, @[@(B), @4, @1]);

    free(rArr); free(bc0Arr); free(bc1Arr); free(dtaArr);
    free(tactArr); free(sArr); free(qcpArr); free(maskInt);

    // Step 1: half-step chemistry
    MPSGraphTensor *yf1, *yo1, *yp1, *T1;
    cvs_mps_flame_chem(g, tYf, tYo, tYp, tT, cDta, cTact, cS, cQcp, cMaskInt, &yf1, &yo1, &yp1, &T1);

    // Step 2: Crank-Nicolson via Parallel Cyclic Reduction on [B, 4, N]
    MPSGraphTensor *U = [g stackTensors:@[yf1, yo1, yp1, T1] axis:1 name:nil];
    MPSGraphTensor *uL = [g sliceTensor:U dimension:2 start:0 length:(NSInteger)(N - 2u) name:nil];
    MPSGraphTensor *uC = [g sliceTensor:U dimension:2 start:1 length:(NSInteger)(N - 2u) name:nil];
    MPSGraphTensor *uR = [g sliceTensor:U dimension:2 start:2 length:(NSInteger)(N - 2u) name:nil];
    MPSGraphTensor *rInt = [g sliceTensor:cR dimension:2 start:1 length:(NSInteger)(N - 2u) name:nil];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2 = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rhsInt = [g additionWithPrimaryTensor:uC
        secondaryTensor:[g multiplicationWithPrimaryTensor:rInt
            secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:uL secondaryTensor:uR name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:uC name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *dd = [g concatTensors:@[cBc0, rhsInt, cBc1] dimension:2 name:nil];
    MPSGraphTensor *aa = [g negativeWithTensor:cR name:nil]; // [B, 1, N]
    MPSGraphTensor *cc = aa;
    MPSGraphTensor *bb = [g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:cR name:nil] name:nil];

    // Exact log2(N) Parallel Cyclic Reduction stages
    for (uint32_t stride = 1u; stride < N; stride <<= 1u) {
        NSInteger st = (NSInteger)stride;
        NSInteger rem = (NSInteger)(N - stride);
        MPSGraphTensor *z1 = [g broadcastTensor:c0 toShape:@[@(B), @1, @(stride)] name:nil];
        MPSGraphTensor *o1 = [g broadcastTensor:c1 toShape:@[@(B), @1, @(stride)] name:nil];
        MPSGraphTensor *z4 = [g broadcastTensor:c0 toShape:@[@(B), @4, @(stride)] name:nil];

        MPSGraphTensor *aL = [g concatTensors:@[z1, [g sliceTensor:aa dimension:2 start:0 length:rem name:nil]] dimension:2 name:nil];
        MPSGraphTensor *bL = [g concatTensors:@[o1, [g sliceTensor:bb dimension:2 start:0 length:rem name:nil]] dimension:2 name:nil];
        MPSGraphTensor *cL = [g concatTensors:@[z1, [g sliceTensor:cc dimension:2 start:0 length:rem name:nil]] dimension:2 name:nil];
        MPSGraphTensor *dL = [g concatTensors:@[z4, [g sliceTensor:dd dimension:2 start:0 length:rem name:nil]] dimension:2 name:nil];

        MPSGraphTensor *aR = [g concatTensors:@[[g sliceTensor:aa dimension:2 start:st length:rem name:nil], z1] dimension:2 name:nil];
        MPSGraphTensor *bR = [g concatTensors:@[[g sliceTensor:bb dimension:2 start:st length:rem name:nil], o1] dimension:2 name:nil];
        MPSGraphTensor *cR_s = [g concatTensors:@[[g sliceTensor:cc dimension:2 start:st length:rem name:nil], z1] dimension:2 name:nil];
        MPSGraphTensor *dR = [g concatTensors:@[[g sliceTensor:dd dimension:2 start:st length:rem name:nil], z4] dimension:2 name:nil];

        MPSGraphTensor *k1 = [g divisionWithPrimaryTensor:aa secondaryTensor:bL name:nil];
        MPSGraphTensor *k2 = [g divisionWithPrimaryTensor:cc secondaryTensor:bR name:nil];
        aa = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:aL name:nil] name:nil];
        cc = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:cR_s name:nil] name:nil];
        bb = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:bb
            secondaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:cL name:nil] name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:aR name:nil] name:nil];
        dd = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:dd
            secondaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:dL name:nil] name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:dR name:nil] name:nil];
    }
    MPSGraphTensor *U_diff = [g divisionWithPrimaryTensor:dd secondaryTensor:bb name:nil];
    MPSGraphTensor *yf2 = [g squeezeTensor:[g sliceTensor:U_diff dimension:1 start:0 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *yo2 = [g squeezeTensor:[g sliceTensor:U_diff dimension:1 start:1 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *yp2 = [g squeezeTensor:[g sliceTensor:U_diff dimension:1 start:2 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *T2  = [g squeezeTensor:[g sliceTensor:U_diff dimension:1 start:3 length:1 name:nil] axis:1 name:nil];

    // Step 3: half-step chemistry
    MPSGraphTensor *yf3, *yo3, *yp3, *T3;
    cvs_mps_flame_chem(g, yf2, yo2, yp2, T2, cDta, cTact, cS, cQcp, cMaskInt, &yf3, &yo3, &yp3, &T3);
    (void)sh4;

    NSArray<MPSGraphTensor *> *feeds = @[tYf, tYo, tYp, tT];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensor *> *targets = @[yf3, yo3, yp3, T3];
    if (!cvs_bundle_compile(&s->m0, g, feeds, ftypes, targets)) return 0;

    NSArray<MPSGraphTensorData *> *inD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensorData *> *tmpD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensorData *> *outD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    return cvs_args_build(&s->m0, inD, outD, &s->a_single) &&
           cvs_args_build(&s->m0, inD, tmpD, &s->a_first) &&
           cvs_args_build(&s->m0, tmpD, outD, &s->a_ping) &&
           cvs_args_build(&s->m0, outD, tmpD, &s->a_pong);
}

// Pillar 5 MPSGraph helpers: minmod, burn, and HLLC stage
static MPSGraphTensor *cvs_mps_minmod(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *same = [g greaterThanWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]
                                           secondaryTensor:c0 name:nil];
    MPSGraphTensor *aSm = [g lessThanWithPrimaryTensor:[g absoluteWithTensor:a name:nil]
                                       secondaryTensor:[g absoluteWithTensor:b name:nil] name:nil];
    MPSGraphTensor *pick = [g selectWithPredicateTensor:aSm truePredicateTensor:a falsePredicateTensor:b name:nil];
    return [g selectWithPredicateTensor:same truePredicateTensor:pick falsePredicateTensor:c0 name:nil];
}

static MPSGraphTensor *cvs_mps_det_burn(MPSGraph *g, MPSGraphTensor *u0, MPSGraphTensor *u1,
                                        MPSGraphTensor *u2, MPSGraphTensor *u3,
                                        MPSGraphTensor *cGm1R, MPSGraphTensor *cQ,
                                        MPSGraphTensor *cDtk, MPSGraphTensor *cTact,
                                        MPSGraphTensor *cTign)
{
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cMinR = [g constantWithScalar:1.0e-12f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *r = [g maximumWithPrimaryTensor:u0 secondaryTensor:cMinR name:nil];
    MPSGraphTensor *u = [g divisionWithPrimaryTensor:u1 secondaryTensor:r name:nil];
    MPSGraphTensor *lam0 = [g clampWithTensor:[g divisionWithPrimaryTensor:u3 secondaryTensor:r name:nil]
                               minValueTensor:c0 maxValueTensor:c1 name:nil];
    MPSGraphTensor *eth0 = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:u2 secondaryTensor:r name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:u secondaryTensor:u name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cQ secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:lam0 name:nil] name:nil] name:nil];
    MPSGraphTensor *T0 = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGm1R secondaryTensor:eth0 name:nil]
                                     secondaryTensor:[g constantWithScalar:1.0e-3f dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *hot = [g greaterThanOrEqualToWithPrimaryTensor:T0 secondaryTensor:cTign name:nil];
    MPSGraphTensor *lo = lam0, *hi = c1;
    MPSGraphTensor *ex0 = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:cTact secondaryTensor:T0 name:nil] name:nil] name:nil];
    MPSGraphTensor *lam = [g minimumWithPrimaryTensor:c1 secondaryTensor:[g additionWithPrimaryTensor:lam0
        secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDtk secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:lam0 name:nil] name:nil] secondaryTensor:ex0 name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:cDtk secondaryTensor:ex0 name:nil] name:nil] name:nil] name:nil] name:nil];
    for (int it = 0; it < 8; it++) {
        MPSGraphTensor *rem = [g subtractionWithPrimaryTensor:c1 secondaryTensor:lam name:nil];
        MPSGraphTensor *Ti = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGm1R
            secondaryTensor:[g additionWithPrimaryTensor:eth0 secondaryTensor:[g multiplicationWithPrimaryTensor:cQ secondaryTensor:[g subtractionWithPrimaryTensor:lam secondaryTensor:lam0 name:nil] name:nil] name:nil] name:nil]
            secondaryTensor:[g constantWithScalar:1.0e-3f dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *ex = [g exponentWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:cTact secondaryTensor:Ti name:nil] name:nil] name:nil];
        MPSGraphTensor *gv = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:lam secondaryTensor:lam0 name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDtk secondaryTensor:rem name:nil] secondaryTensor:ex name:nil] name:nil];
        MPSGraphTensor *isNeg = [g lessThanWithPrimaryTensor:gv secondaryTensor:c0 name:nil];
        lo = [g selectWithPredicateTensor:isNeg truePredicateTensor:lam falsePredicateTensor:lo name:nil];
        hi = [g selectWithPredicateTensor:isNeg truePredicateTensor:hi falsePredicateTensor:lam name:nil];
        MPSGraphTensor *dln = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cTact secondaryTensor:cGm1R name:nil] secondaryTensor:cQ name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:Ti secondaryTensor:Ti name:nil] name:nil];
        MPSGraphTensor *dg = [g subtractionWithPrimaryTensor:c1
            secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cDtk secondaryTensor:ex name:nil]
                secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rem secondaryTensor:dln name:nil] secondaryTensor:c1 name:nil] name:nil] name:nil];
        MPSGraphTensor *safeDg = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:dg name:nil] secondaryTensor:cMinR name:nil]
                                          truePredicateTensor:dg falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *cand = [g subtractionWithPrimaryTensor:lam secondaryTensor:[g divisionWithPrimaryTensor:gv secondaryTensor:safeDg name:nil] name:nil];
        MPSGraphTensor *mid = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:lo secondaryTensor:hi name:nil] name:nil];
        MPSGraphTensor *inB = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cand secondaryTensor:lo name:nil]
                                             secondaryTensor:[g lessThanWithPrimaryTensor:cand secondaryTensor:hi name:nil] name:nil];
        MPSGraphTensor *cTol = [g constantWithScalar:1.0e-7f dataType:MPSDataTypeFloat32];
        MPSGraphTensor *done = [g logicalORWithPrimaryTensor:[g lessThanOrEqualToWithPrimaryTensor:[g absoluteWithTensor:gv name:nil] secondaryTensor:cTol name:nil]
                                             secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:[g subtractionWithPrimaryTensor:hi secondaryTensor:lo name:nil] secondaryTensor:cTol name:nil] name:nil];
        MPSGraphTensor *nxt = [g selectWithPredicateTensor:inB truePredicateTensor:cand falsePredicateTensor:mid name:nil];
        lam = [g selectWithPredicateTensor:done truePredicateTensor:lam falsePredicateTensor:nxt name:nil];
    }
    lam = [g selectWithPredicateTensor:hot truePredicateTensor:lam falsePredicateTensor:lam0 name:nil];
    return [g multiplicationWithPrimaryTensor:r secondaryTensor:lam name:nil];
}

static void cvs_mps_det_stage(MPSGraph *g, uint32_t N,
                              MPSGraphTensor *u0, MPSGraphTensor *u1,
                              MPSGraphTensor *u2, MPSGraphTensor *u3,
                              MPSGraphTensor *cGam, MPSGraphTensor *cGm1,
                              MPSGraphTensor *cQ, MPSGraphTensor *cDtdx,
                              MPSGraphTensor **d0, MPSGraphTensor **d1,
                              MPSGraphTensor **d2, MPSGraphTensor **d3)
{
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cMinR = [g constantWithScalar:1.0e-12f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cMinP = [g constantWithScalar:1.0e-10f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cEps = [g constantWithScalar:1.0e-20f dataType:MPSDataTypeFloat32];

    MPSGraphTensor *r = [g maximumWithPrimaryTensor:u0 secondaryTensor:cMinR name:nil];
    MPSGraphTensor *u = [g divisionWithPrimaryTensor:u1 secondaryTensor:r name:nil];
    MPSGraphTensor *l = [g clampWithTensor:[g divisionWithPrimaryTensor:u3 secondaryTensor:r name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];
    MPSGraphTensor *eth = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:u2 secondaryTensor:r name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:u secondaryTensor:u name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cQ secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:l name:nil] name:nil] name:nil];
    MPSGraphTensor *p = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGm1 secondaryTensor:[g multiplicationWithPrimaryTensor:r secondaryTensor:eth name:nil] name:nil]
                                    secondaryTensor:cMinP name:nil];

    // Wall ghost padding on axis 1 -> [B, N+2]
    MPSGraphTensor *rG0 = [g sliceTensor:r dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *rGN = [g sliceTensor:r dimension:1 start:(NSInteger)(N - 1u) length:1 name:nil];
    MPSGraphTensor *uG0 = [g negativeWithTensor:[g sliceTensor:u dimension:1 start:0 length:1 name:nil] name:nil];
    MPSGraphTensor *uGN = [g negativeWithTensor:[g sliceTensor:u dimension:1 start:(NSInteger)(N - 1u) length:1 name:nil] name:nil];
    MPSGraphTensor *pG0 = [g sliceTensor:p dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *pGN = [g sliceTensor:p dimension:1 start:(NSInteger)(N - 1u) length:1 name:nil];
    MPSGraphTensor *lG0 = [g sliceTensor:l dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *lGN = [g sliceTensor:l dimension:1 start:(NSInteger)(N - 1u) length:1 name:nil];

    MPSGraphTensor *rP = [g concatTensors:@[rG0, r, rGN] dimension:1 name:nil];
    MPSGraphTensor *uP = [g concatTensors:@[uG0, u, uGN] dimension:1 name:nil];
    MPSGraphTensor *pP = [g concatTensors:@[pG0, p, pGN] dimension:1 name:nil];
    MPSGraphTensor *lP = [g concatTensors:@[lG0, l, lGN] dimension:1 name:nil];

    // Slopes [B, N]
    MPSGraphTensor *sr = cvs_mps_minmod(g, [g subtractionWithPrimaryTensor:r secondaryTensor:[g sliceTensor:rP dimension:1 start:0 length:(NSInteger)N name:nil] name:nil],
                                           [g subtractionWithPrimaryTensor:[g sliceTensor:rP dimension:1 start:2 length:(NSInteger)N name:nil] secondaryTensor:r name:nil]);
    MPSGraphTensor *su = cvs_mps_minmod(g, [g subtractionWithPrimaryTensor:u secondaryTensor:[g sliceTensor:uP dimension:1 start:0 length:(NSInteger)N name:nil] name:nil],
                                           [g subtractionWithPrimaryTensor:[g sliceTensor:uP dimension:1 start:2 length:(NSInteger)N name:nil] secondaryTensor:u name:nil]);
    MPSGraphTensor *sp = cvs_mps_minmod(g, [g subtractionWithPrimaryTensor:p secondaryTensor:[g sliceTensor:pP dimension:1 start:0 length:(NSInteger)N name:nil] name:nil],
                                           [g subtractionWithPrimaryTensor:[g sliceTensor:pP dimension:1 start:2 length:(NSInteger)N name:nil] secondaryTensor:p name:nil]);
    MPSGraphTensor *sl = cvs_mps_minmod(g, [g subtractionWithPrimaryTensor:l secondaryTensor:[g sliceTensor:lP dimension:1 start:0 length:(NSInteger)N name:nil] name:nil],
                                           [g subtractionWithPrimaryTensor:[g sliceTensor:lP dimension:1 start:2 length:(NSInteger)N name:nil] secondaryTensor:l name:nil]);

    // Left and right interface states [B, N+1]
    MPSGraphTensor *rL = [g maximumWithPrimaryTensor:[g concatTensors:@[rG0, [g additionWithPrimaryTensor:r secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sr name:nil] name:nil]] dimension:1 name:nil] secondaryTensor:cMinR name:nil];
    MPSGraphTensor *uL = [g concatTensors:@[uG0, [g additionWithPrimaryTensor:u secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:su name:nil] name:nil]] dimension:1 name:nil];
    MPSGraphTensor *pL = [g maximumWithPrimaryTensor:[g concatTensors:@[pG0, [g additionWithPrimaryTensor:p secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sp name:nil] name:nil]] dimension:1 name:nil] secondaryTensor:cMinP name:nil];
    MPSGraphTensor *lL = [g clampWithTensor:[g concatTensors:@[lG0, [g additionWithPrimaryTensor:l secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sl name:nil] name:nil]] dimension:1 name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];

    MPSGraphTensor *rR = [g maximumWithPrimaryTensor:[g concatTensors:@[[g subtractionWithPrimaryTensor:r secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sr name:nil] name:nil], rGN] dimension:1 name:nil] secondaryTensor:cMinR name:nil];
    MPSGraphTensor *uR = [g concatTensors:@[[g subtractionWithPrimaryTensor:u secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:su name:nil] name:nil], uGN] dimension:1 name:nil];
    MPSGraphTensor *pR = [g maximumWithPrimaryTensor:[g concatTensors:@[[g subtractionWithPrimaryTensor:p secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sp name:nil] name:nil], pGN] dimension:1 name:nil] secondaryTensor:cMinP name:nil];
    MPSGraphTensor *lR = [g clampWithTensor:[g concatTensors:@[[g subtractionWithPrimaryTensor:l secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:sl name:nil] name:nil], lGN] dimension:1 name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];

    // HLLC interface fluxes [B, N+1]
    MPSGraphTensor *cL = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGam secondaryTensor:pL name:nil] secondaryTensor:rL name:nil] secondaryTensor:cMinR name:nil] name:nil];
    MPSGraphTensor *cR = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGam secondaryTensor:pR name:nil] secondaryTensor:rR name:nil] secondaryTensor:cMinR name:nil] name:nil];
    MPSGraphTensor *sL = [g minimumWithPrimaryTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:cL name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:uR secondaryTensor:cR name:nil] name:nil];
    MPSGraphTensor *sR = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:uL secondaryTensor:cL name:nil] secondaryTensor:[g additionWithPrimaryTensor:uR secondaryTensor:cR name:nil] name:nil];

    MPSGraphTensor *EL = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:pL secondaryTensor:cGm1 name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:rL secondaryTensor:[g multiplicationWithPrimaryTensor:uL secondaryTensor:uL name:nil] name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rL secondaryTensor:cQ name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:lL name:nil] name:nil] name:nil];
    MPSGraphTensor *ER = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:pR secondaryTensor:cGm1 name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:rR secondaryTensor:[g multiplicationWithPrimaryTensor:uR secondaryTensor:uR name:nil] name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:rR secondaryTensor:cQ name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:lR name:nil] name:nil] name:nil];

    MPSGraphTensor *fL0 = [g multiplicationWithPrimaryTensor:rL secondaryTensor:uL name:nil];
    MPSGraphTensor *fL1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fL0 secondaryTensor:uL name:nil] secondaryTensor:pL name:nil];
    MPSGraphTensor *fL2 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:EL secondaryTensor:pL name:nil] secondaryTensor:uL name:nil];
    MPSGraphTensor *fL3 = [g multiplicationWithPrimaryTensor:fL0 secondaryTensor:lL name:nil];

    MPSGraphTensor *fR0 = [g multiplicationWithPrimaryTensor:rR secondaryTensor:uR name:nil];
    MPSGraphTensor *fR1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fR0 secondaryTensor:uR name:nil] secondaryTensor:pR name:nil];
    MPSGraphTensor *fR2 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:ER secondaryTensor:pR name:nil] secondaryTensor:uR name:nil];
    MPSGraphTensor *fR3 = [g multiplicationWithPrimaryTensor:fR0 secondaryTensor:lR name:nil];

    MPSGraphTensor *sLmuL = [g subtractionWithPrimaryTensor:sL secondaryTensor:uL name:nil];
    MPSGraphTensor *sRmuR = [g subtractionWithPrimaryTensor:sR secondaryTensor:uR name:nil];
    MPSGraphTensor *rLsL = [g multiplicationWithPrimaryTensor:rL secondaryTensor:sLmuL name:nil];
    MPSGraphTensor *rRsR = [g multiplicationWithPrimaryTensor:rR secondaryTensor:sRmuR name:nil];
    MPSGraphTensor *denS = [g subtractionWithPrimaryTensor:rLsL secondaryTensor:rRsR name:nil];
    MPSGraphTensor *safeDenS = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:denS name:nil] secondaryTensor:cEps name:nil]
                                        truePredicateTensor:denS falsePredicateTensor:c1 name:nil];
    MPSGraphTensor *sM = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:pR secondaryTensor:pL name:nil]
        secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fL0 secondaryTensor:sLmuL name:nil]
            secondaryTensor:[g multiplicationWithPrimaryTensor:fR0 secondaryTensor:sRmuR name:nil] name:nil] name:nil]
        secondaryTensor:safeDenS name:nil];

    MPSGraphTensor *dSL = [g subtractionWithPrimaryTensor:sL secondaryTensor:sM name:nil];
    MPSGraphTensor *sDSL = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:dSL name:nil] secondaryTensor:cEps name:nil] truePredicateTensor:dSL falsePredicateTensor:c1 name:nil];
    MPSGraphTensor *facL = [g divisionWithPrimaryTensor:rLsL secondaryTensor:sDSL name:nil];
    MPSGraphTensor *sRLsL = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:rLsL name:nil] secondaryTensor:cEps name:nil] truePredicateTensor:rLsL falsePredicateTensor:c1 name:nil];
    MPSGraphTensor *uSL2 = [g multiplicationWithPrimaryTensor:facL secondaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:EL secondaryTensor:rL name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:sM secondaryTensor:uL name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:sM secondaryTensor:[g divisionWithPrimaryTensor:pL secondaryTensor:sRLsL name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fSL0 = [g additionWithPrimaryTensor:fL0 secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:[g subtractionWithPrimaryTensor:facL secondaryTensor:rL name:nil] name:nil] name:nil];
    MPSGraphTensor *fSL1 = [g additionWithPrimaryTensor:fL1 secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:facL secondaryTensor:sM name:nil] secondaryTensor:fL0 name:nil] name:nil] name:nil];
    MPSGraphTensor *fSL2 = [g additionWithPrimaryTensor:fL2 secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:[g subtractionWithPrimaryTensor:uSL2 secondaryTensor:EL name:nil] name:nil] name:nil];
    MPSGraphTensor *fSL3 = [g additionWithPrimaryTensor:fL3 secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:facL secondaryTensor:lL name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:rL secondaryTensor:lL name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *dSR = [g subtractionWithPrimaryTensor:sR secondaryTensor:sM name:nil];
    MPSGraphTensor *sDSR = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:dSR name:nil] secondaryTensor:cEps name:nil] truePredicateTensor:dSR falsePredicateTensor:c1 name:nil];
    MPSGraphTensor *facR = [g divisionWithPrimaryTensor:rRsR secondaryTensor:sDSR name:nil];
    MPSGraphTensor *sRRsR = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:rRsR name:nil] secondaryTensor:cEps name:nil] truePredicateTensor:rRsR falsePredicateTensor:c1 name:nil];
    MPSGraphTensor *uSR2 = [g multiplicationWithPrimaryTensor:facR secondaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:ER secondaryTensor:rR name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:sM secondaryTensor:uR name:nil]
            secondaryTensor:[g additionWithPrimaryTensor:sM secondaryTensor:[g divisionWithPrimaryTensor:pR secondaryTensor:sRRsR name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fSR0 = [g additionWithPrimaryTensor:fR0 secondaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:[g subtractionWithPrimaryTensor:facR secondaryTensor:rR name:nil] name:nil] name:nil];
    MPSGraphTensor *fSR1 = [g additionWithPrimaryTensor:fR1 secondaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:facR secondaryTensor:sM name:nil] secondaryTensor:fR0 name:nil] name:nil] name:nil];
    MPSGraphTensor *fSR2 = [g additionWithPrimaryTensor:fR2 secondaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:[g subtractionWithPrimaryTensor:uSR2 secondaryTensor:ER name:nil] name:nil] name:nil];
    MPSGraphTensor *fSR3 = [g additionWithPrimaryTensor:fR3 secondaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:facR secondaryTensor:lR name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:rR secondaryTensor:lR name:nil] name:nil] name:nil] name:nil];

    MPSGraphTensor *pSM = [g greaterThanOrEqualToWithPrimaryTensor:sM secondaryTensor:c0 name:nil];
    MPSGraphTensor *pSL = [g greaterThanOrEqualToWithPrimaryTensor:sL secondaryTensor:c0 name:nil];
    MPSGraphTensor *pSR = [g lessThanOrEqualToWithPrimaryTensor:sR secondaryTensor:c0 name:nil];
    MPSGraphTensor *F0 = [g selectWithPredicateTensor:pSL truePredicateTensor:fL0 falsePredicateTensor:[g selectWithPredicateTensor:pSR truePredicateTensor:fR0 falsePredicateTensor:[g selectWithPredicateTensor:pSM truePredicateTensor:fSL0 falsePredicateTensor:fSR0 name:nil] name:nil] name:nil];
    MPSGraphTensor *F1 = [g selectWithPredicateTensor:pSL truePredicateTensor:fL1 falsePredicateTensor:[g selectWithPredicateTensor:pSR truePredicateTensor:fR1 falsePredicateTensor:[g selectWithPredicateTensor:pSM truePredicateTensor:fSL1 falsePredicateTensor:fSR1 name:nil] name:nil] name:nil];
    MPSGraphTensor *F2 = [g selectWithPredicateTensor:pSL truePredicateTensor:fL2 falsePredicateTensor:[g selectWithPredicateTensor:pSR truePredicateTensor:fR2 falsePredicateTensor:[g selectWithPredicateTensor:pSM truePredicateTensor:fSL2 falsePredicateTensor:fSR2 name:nil] name:nil] name:nil];
    MPSGraphTensor *F3 = [g selectWithPredicateTensor:pSL truePredicateTensor:fL3 falsePredicateTensor:[g selectWithPredicateTensor:pSR truePredicateTensor:fR3 falsePredicateTensor:[g selectWithPredicateTensor:pSM truePredicateTensor:fSL3 falsePredicateTensor:fSR3 name:nil] name:nil] name:nil];

    *d0 = [g multiplicationWithPrimaryTensor:cDtdx secondaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:F0 dimension:1 start:1 length:(NSInteger)N name:nil] secondaryTensor:[g sliceTensor:F0 dimension:1 start:0 length:(NSInteger)N name:nil] name:nil] name:nil];
    *d1 = [g multiplicationWithPrimaryTensor:cDtdx secondaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:F1 dimension:1 start:1 length:(NSInteger)N name:nil] secondaryTensor:[g sliceTensor:F1 dimension:1 start:0 length:(NSInteger)N name:nil] name:nil] name:nil];
    *d2 = [g multiplicationWithPrimaryTensor:cDtdx secondaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:F2 dimension:1 start:1 length:(NSInteger)N name:nil] secondaryTensor:[g sliceTensor:F2 dimension:1 start:0 length:(NSInteger)N name:nil] name:nil] name:nil];
    *d3 = [g multiplicationWithPrimaryTensor:cDtdx secondaryTensor:[g subtractionWithPrimaryTensor:[g sliceTensor:F3 dimension:1 start:1 length:(NSInteger)N name:nil] secondaryTensor:[g sliceTensor:F3 dimension:1 start:0 length:(NSInteger)N name:nil] name:nil] name:nil];
}

static int cvs_build_mps_detonation(cvs_state *s)
{
    const uint32_t B = s->d0, N = s->d1;
    const float dtdx = s->det_p.dt / s->det_p.dx;
    const float dt_h = 0.5f * s->det_p.dt;
    const float *cfg = (const float *)s->in4.contents;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(B), @(N)];
    MPSGraphTensor *tR = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *tU = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *tP = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *tL = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"l"];

    float *gamA = (float *)calloc(B, sizeof(float));
    float *gm1A = (float *)calloc(B, sizeof(float));
    float *gm1RA = (float *)calloc(B, sizeof(float));
    float *qA = (float *)calloc(B, sizeof(float));
    float *dtkA = (float *)calloc(B, sizeof(float));
    float *tactA = (float *)calloc(B, sizeof(float));
    float *tignA = (float *)calloc(B, sizeof(float));
    if (!gamA||!gm1A||!gm1RA||!qA||!dtkA||!tactA||!tignA) {
        free(gamA); free(gm1A); free(gm1RA); free(qA);
        free(dtkA); free(tactA); free(tignA);
        return 0;
    }
    for (uint32_t b = 0u; b < B; b++) {
        const float *cf = cfg + (size_t)b * 16u;
        gamA[b] = cf[0]; gm1A[b] = cf[0] - 1.0f; gm1RA[b] = (cf[0] - 1.0f) / cf[2];
        qA[b] = cf[1]; dtkA[b] = dt_h * cf[3]; tactA[b] = cf[4]; tignA[b] = cf[5];
    }
    NSArray<NSNumber *> *shB1 = @[@(B), @1];
    MPSGraphTensor *cGam = cvs_const_f32(g, gamA, shB1);
    MPSGraphTensor *cGm1 = cvs_const_f32(g, gm1A, shB1);
    MPSGraphTensor *cGm1R = cvs_const_f32(g, gm1RA, shB1);
    MPSGraphTensor *cQ = cvs_const_f32(g, qA, shB1);
    MPSGraphTensor *cDtk = cvs_const_f32(g, dtkA, shB1);
    MPSGraphTensor *cTact = cvs_const_f32(g, tactA, shB1);
    MPSGraphTensor *cTign = cvs_const_f32(g, tignA, shB1);
    MPSGraphTensor *cDtdx = [g constantWithScalar:dtdx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cHalf = [g constantWithScalar:0.5f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c0 = [g constantWithScalar:0.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0f dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cMinP = [g constantWithScalar:1.0e-10f dataType:MPSDataTypeFloat32];
    free(gamA); free(gm1A); free(gm1RA); free(qA);
    free(dtkA); free(tactA); free(tignA);

    // Prim -> Cons
    MPSGraphTensor *u0 = tR;
    MPSGraphTensor *u1 = [g multiplicationWithPrimaryTensor:tR secondaryTensor:tU name:nil];
    MPSGraphTensor *u2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:tP secondaryTensor:cGm1 name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:u1 secondaryTensor:tU name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tR secondaryTensor:cQ name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:tL name:nil] name:nil] name:nil];
    MPSGraphTensor *u3 = [g multiplicationWithPrimaryTensor:tR secondaryTensor:tL name:nil];

    // Half-step burn
    u3 = cvs_mps_det_burn(g, u0, u1, u2, u3, cGm1R, cQ, cDtk, cTact, cTign);

    // SSP-RK2 Stage 1
    MPSGraphTensor *df0, *df1, *df2, *df3;
    cvs_mps_det_stage(g, N, u0, u1, u2, u3, cGam, cGm1, cQ, cDtdx, &df0, &df1, &df2, &df3);
    MPSGraphTensor *w0 = [g subtractionWithPrimaryTensor:u0 secondaryTensor:df0 name:nil];
    MPSGraphTensor *w1 = [g subtractionWithPrimaryTensor:u1 secondaryTensor:df1 name:nil];
    MPSGraphTensor *w2 = [g subtractionWithPrimaryTensor:u2 secondaryTensor:df2 name:nil];
    MPSGraphTensor *w3 = [g subtractionWithPrimaryTensor:u3 secondaryTensor:df3 name:nil];

    // SSP-RK2 Stage 2
    MPSGraphTensor *dg0, *dg1, *dg2, *dg3;
    cvs_mps_det_stage(g, N, w0, w1, w2, w3, cGam, cGm1, cQ, cDtdx, &dg0, &dg1, &dg2, &dg3);
    u0 = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:u0 secondaryTensor:[g subtractionWithPrimaryTensor:w0 secondaryTensor:dg0 name:nil] name:nil] name:nil];
    u1 = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:u1 secondaryTensor:[g subtractionWithPrimaryTensor:w1 secondaryTensor:dg1 name:nil] name:nil] name:nil];
    u2 = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:u2 secondaryTensor:[g subtractionWithPrimaryTensor:w2 secondaryTensor:dg2 name:nil] name:nil] name:nil];
    u3 = [g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g additionWithPrimaryTensor:u3 secondaryTensor:[g subtractionWithPrimaryTensor:w3 secondaryTensor:dg3 name:nil] name:nil] name:nil];

    // Half-step burn
    u3 = cvs_mps_det_burn(g, u0, u1, u2, u3, cGm1R, cQ, cDtk, cTact, cTign);

    // Cons -> Prim
    MPSGraphTensor *rO = u0;
    MPSGraphTensor *uO = [g divisionWithPrimaryTensor:u1 secondaryTensor:rO name:nil];
    MPSGraphTensor *lO = [g clampWithTensor:[g divisionWithPrimaryTensor:u3 secondaryTensor:rO name:nil] minValueTensor:c0 maxValueTensor:c1 name:nil];
    MPSGraphTensor *pO = [g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cGm1
        secondaryTensor:[g multiplicationWithPrimaryTensor:rO
            secondaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:u2 secondaryTensor:rO name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:cHalf secondaryTensor:[g multiplicationWithPrimaryTensor:uO secondaryTensor:uO name:nil] name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:cQ secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:lO name:nil] name:nil] name:nil] name:nil] name:nil]
        secondaryTensor:cMinP name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[tR, tU, tP, tL];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensor *> *targets = @[rO, uO, pO, lO];
    if (!cvs_bundle_compile(&s->m0, g, feeds, ftypes, targets)) return 0;

    NSArray<MPSGraphTensorData *> *inD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensorData *> *tmpD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    NSArray<MPSGraphTensorData *> *outD = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b3 shape:sh dataType:MPSDataTypeFloat32],
    ];
    return cvs_args_build(&s->m0, inD, outD, &s->a_single) &&
           cvs_args_build(&s->m0, inD, tmpD, &s->a_first) &&
           cvs_args_build(&s->m0, tmpD, outD, &s->a_ping) &&
           cvs_args_build(&s->m0, outD, tmpD, &s->a_pong);
}

// ---------------------------------------------------------------------------
// Unified Ours / Base Runners, Corruption Probes, Verifier & Prepare
// ---------------------------------------------------------------------------

static bm_status cvs_run_ours_once(cvs_state *s)
{
    switch (s->kind) {
    case CVS_KINETICS:
        return bm_gpu_combust_kinetics_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->in5), cvs_buf(s->in6),
            cvs_buf(s->in7), cvs_buf(s->o0), cvs_buf(s->o1), cvs_null(),
            cvs_null(), &s->kin_p, NULL);
    case CVS_IGNITE:
        return bm_gpu_combust_ignite_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->in5), cvs_buf(s->in6),
            cvs_buf(s->in7), cvs_buf(s->o0), cvs_buf(s->o1), cvs_buf(s->o2),
            cvs_null(), &s->ign_p, NULL);
    case CVS_EQUIL:
        return bm_gpu_combust_equil_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->o0), cvs_buf(s->o1),
            cvs_null(), cvs_null(), &s->eq_p, NULL);
    case CVS_FLAME1D:
        return bm_gpu_combust_flame1d_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_null(), cvs_buf(s->o0),
            cvs_buf(s->o1), cvs_buf(s->o2), cvs_buf(s->o3), cvs_null(),
            &s->fl_p, NULL);
    case CVS_DETONATION:
        return bm_gpu_combust_detonation_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->o0), cvs_buf(s->o1),
            cvs_buf(s->o2), cvs_buf(s->o3), cvs_null(), &s->det_p, NULL);
    case CVS_SPRAY:
        return bm_gpu_combust_spray_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->o0), cvs_buf(s->o1), &s->sp_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status cvs_run_mps_steps(const cvs_state *s, cvs_cand cand,
                                   uint32_t n_steps)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (n_steps == 1u) {
            cvs_encode_mps_step(mcb, &s->m0, &s->a_single, cand);
        } else if ((n_steps & 1u) == 0u) {
            // Even: in -> tmp (step 0), then tmp -> b, b -> tmp ... ending at b
            cvs_encode_mps_step(mcb, &s->m0, &s->a_first, cand);
            for (uint32_t st = 1u; st < n_steps; st++) {
                const cvs_mps_args *a = ((st & 1u) == 1u) ? &s->a_ping : &s->a_pong;
                cvs_encode_mps_step(mcb, &s->m0, a, cand);
            }
        } else {
            // Odd >= 3: in -> b (step 0), then b -> tmp, tmp -> b ... ending at b
            cvs_encode_mps_step(mcb, &s->m0, &s->a_single, cand);
            for (uint32_t st = 1u; st < n_steps; st++) {
                const cvs_mps_args *a = ((st & 1u) == 1u) ? &s->a_pong : &s->a_ping;
                cvs_encode_mps_step(mcb, &s->m0, a, cand);
            }
        }
        return cvs_wait_mps_cb(mcb);
    }
}

static bm_status cvs_run_base_once(const cvs_state *s, cvs_cand cand)
{
    if (cand == CC_MPSG_EXL1 || cand == CC_MPSG_EXL0 || cand == CC_MPSG_L1 ||
        cand == CC_MPSG_L0) {
        if (!s->has_mps) return BM_ERR_METAL;
        uint32_t nst = (s->kind == CVS_KINETICS) ? 1u : s->d2;
        return cvs_run_mps_steps(s, cand, nst);
    }
    switch (s->kind) {
    case CVS_KINETICS:
        cvs_kinetics_base_cpu(s, cand == CC_VFORCE_10C);
        return BM_OK;
    case CVS_IGNITE:
        cvs_ignite_base_cpu(s, cand == CC_VFORCE_10C);
        return BM_OK;
    case CVS_EQUIL:
        cvs_equil_base_cpu(s, cand == CC_LAPACK_10C);
        return BM_OK;
    case CVS_FLAME1D:
        cvs_flame1d_base_cpu(s, cand == CC_VDSP_10C);
        return BM_OK;
    case CVS_DETONATION:
        cvs_detonation_base_cpu(s, cand == CC_VDSP_10C);
        return BM_OK;
    case CVS_SPRAY:
        cvs_spray_base_cpu(s, cand == CC_VFORCE_10C);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void cvs_corrupt_side(cvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int cvs_verify_side(const cvs_state *s, int side, char *note,
                           size_t note_sz)
{
    id<MTLBuffer> m0 = (side == VS_OURS) ? s->o0 : s->b0;
    id<MTLBuffer> m1 = (side == VS_OURS) ? s->o1 : s->b1;
    id<MTLBuffer> m2 = (side == VS_OURS) ? s->o2 : s->b2;
    id<MTLBuffer> m3 = (side == VS_OURS) ? s->o3 : s->b3;
    const float *p0 = m0 ? (const float *)m0.contents : NULL;
    const float *p1 = m1 ? (const float *)m1.contents : NULL;
    const float *p2 = m2 ? (const float *)m2.contents : NULL;
    const float *p3 = m3 ? (const float *)m3.contents : NULL;

    double e0 = 0.0, e1 = 0.0, e2 = 0.0, e3 = 0.0;
    double tol = 1.0e-4;
    if (s->kind == CVS_KINETICS) {
        e0 = cvs_rel_l2(p0, s->ref0, (size_t)s->d0 * s->d1);
        e1 = cvs_rel_l2(p1, s->ref1, (size_t)s->d0 * 4u);
        tol = 5.0e-4;
        snprintf(note, note_sz, "om=%.2e th=%.2e", e0, e1);
    } else if (s->kind == CVS_IGNITE) {
        e0 = cvs_rel_l2(p0, s->ref0, (size_t)s->d0 * s->d1);
        e1 = cvs_rel_l2(p1, s->ref1, (size_t)s->d0);
        e2 = cvs_rel_l2(p2, s->ref2, (size_t)s->d0);
        tol = 5.0e-4;
        snprintf(note, note_sz, "Y=%.2e T=%.2e P=%.2e", e0, e1, e2);
    } else if (s->kind == CVS_EQUIL) {
        e0 = cvs_rel_l2(p0, s->ref0, (size_t)s->d0 * s->d1);
        e1 = cvs_rel_l2(p1, s->ref1, (size_t)s->d0);
        tol = 5.0e-4;
        snprintf(note, note_sz, "X=%.2e T=%.2e", e0, e1);
    } else if (s->kind == CVS_FLAME1D) {
        size_t n = (size_t)s->d0 * s->d1;
        e0 = cvs_rel_l2(p0, s->ref0, n);
        e1 = cvs_rel_l2(p1, s->ref1, n);
        e2 = cvs_rel_l2(p2, s->ref2, n);
        e3 = cvs_rel_l2(p3, s->ref3, n);
        tol = 5.0e-4;
        snprintf(note, note_sz, "yf=%.2e yo=%.2e yp=%.2e T=%.2e", e0, e1, e2, e3);
    } else if (s->kind == CVS_DETONATION) {
        size_t n = (size_t)s->d0 * s->d1;
        e0 = cvs_rel_l2(p0, s->ref0, n);
        e1 = cvs_rel_l2(p1, s->ref1, n);
        e2 = cvs_rel_l2(p2, s->ref2, n);
        e3 = cvs_rel_l2(p3, s->ref3, n);
        tol = 1.0e-3;
        snprintf(note, note_sz, "r=%.2e u=%.2e p=%.2e l=%.2e", e0, e1, e2, e3);
    } else {
        e0 = cvs_rel_l2(p0, s->ref0, (size_t)s->d0 * 8u);
        e1 = cvs_rel_l2(p1, s->ref1, (size_t)s->d0 * 4u);
        tol = 5.0e-4;
        snprintf(note, note_sz, "dr=%.2e so=%.2e", e0, e1);
    }
    double emax = e0;
    if (e1 > emax) emax = e1;
    if (e2 > emax) emax = e2;
    if (e3 > emax) emax = e3;
    return isfinite(emax) && emax < tol;
}

static bm_status cvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    cvs_state *s = (cvs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? cvs_run_ours_once(s)
                                         : cvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_combust_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) return BM_ERR_ARG;
        bm_status st = cvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        cvs_kind kind;
        int want_dims = 3;
        bm_combust_mode mode = BM_COMBUST_HETERO;
        if (strcmp(request->name, "combust.hetero.kinetics.f32") == 0) {
            kind = CVS_KINETICS; want_dims = 3; mode = BM_COMBUST_HETERO;
        } else if (strcmp(request->name, "combust.hetero.ignite.f32") == 0) {
            kind = CVS_IGNITE; want_dims = 3; mode = BM_COMBUST_HETERO;
        } else if (strcmp(request->name, "combust.hetero.equil.f32") == 0) {
            kind = CVS_EQUIL; want_dims = 3; mode = BM_COMBUST_HETERO;
        } else if (strcmp(request->name, "gpu.combust.flame1d.f32") == 0) {
            kind = CVS_FLAME1D; want_dims = 3; mode = BM_COMBUST_GPU;
        } else if (strcmp(request->name, "gpu.combust.detonation.f32") == 0) {
            kind = CVS_DETONATION; want_dims = 3; mode = BM_COMBUST_GPU;
        } else if (strcmp(request->name, "combust.hetero.spray.f32") == 0) {
            kind = CVS_SPRAY; want_dims = 2; mode = BM_COMBUST_HETERO;
        } else {
            snprintf(message, message_size, "unknown combust case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim %d out of uint32 range", request->name, i);
                return BM_ERR_ARG;
            }
        }

        cvs_state *s = (cvs_state *)calloc(1, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of memory allocating combust state");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 1u;

        st = bm_gpu_combust_create((__bridge void *)g_cvs_dev,
                                   (__bridge void *)g_cvs_q, mode, &s->ctx,
                                   message, message_size);
        if (st != BM_OK) { cvs_release(s); return st; }

        cvs_cand cands[CVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == CVS_KINETICS) {
            uint32_t nc = s->d0, ns = s->d1, nr = s->d2;
            if (nc > BM_COMBUST_KIN_MAX_CELLS || ns > BM_COMBUST_KIN_MAX_SPECIES ||
                nr > BM_COMBUST_KIN_MAX_RXNS) {
                snprintf(message, message_size, "kinetics dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t mem = (uint64_t)nc * (ns * 3ull + 10ull) * 4ull + (uint64_t)nr * ns * 12ull;
            if (mem > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "kinetics exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->kin_p = bm_combust_kinetics_params_default(nc, ns, nr);
            s->in0 = cvs_alloc_shared((size_t)nc * 4u);
            s->in1 = cvs_alloc_shared((size_t)nc * 4u);
            s->in2 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->in3 = cvs_alloc_shared((size_t)ns * 16u * 4u);
            s->in4 = cvs_alloc_shared((size_t)nr * 16u * 4u);
            s->in5 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->in6 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->in7 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->o0 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->o1 = cvs_alloc_shared((size_t)nc * 4u * 4u);
            s->b0 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->b1 = cvs_alloc_shared((size_t)nc * 4u * 4u);
            s->ref0 = (float *)malloc((size_t)nc * ns * 4u);
            s->ref1 = (float *)malloc((size_t)nc * 4u * 4u);
            s->ws_stride = 1024u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||!s->in5||!s->in6||!s->in7||
                !s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1||!s->ws_base) {
                snprintf(message, message_size, "OOM allocating kinetics buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_mech(ns, nr, (float *)s->in3.contents, (float *)s->in4.contents,
                         (float *)s->in5.contents, (float *)s->in6.contents,
                         (float *)s->in7.contents, 0);
            cvs_gen_cells_ty(nc, ns, (float *)s->in0.contents, (float *)s->in1.contents,
                             (float *)s->in2.contents, 0x19200011u);
            cvs_kinetics_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)nc * ns * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)nc * 4u * 4u);
            if (cvs_build_mps_kinetics(s)) {
                s->has_mps = 1;
                cands[n_cands++] = CC_MPSG_EXL1; cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;   cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_VFORCE_10C; cands[n_cands++] = CC_GCD_10C;
            bytes = (double)((uint64_t)nc * (2ull * ns + 6ull) * 4ull);
            flops = (double)nc * (35.0 * (double)ns + 55.0 * (double)nr);
        } else if (kind == CVS_IGNITE) {
            uint32_t nc = s->d0, ns = s->d1, nst = s->d2;
            uint32_t nr = ns;
            if (nc > BM_COMBUST_IGN_MAX_CELLS || ns > BM_COMBUST_IGN_MAX_SPECIES ||
                nr > BM_COMBUST_IGN_MAX_RXNS || nst > BM_COMBUST_IGN_MAX_STEPS) {
                snprintf(message, message_size, "ignite dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t mem = (uint64_t)nc * (ns * 3ull + 8ull) * 4ull;
            if (mem > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ignite exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->ign_p = bm_combust_ignite_params_default(nc, ns, nr, nst, 2.0e-6f);
            s->ign_p.max_substeps = 1u;
            s->ign_p.reactor_mode = BM_COMBUST_IGNITE_HP;
            s->ign_p.flags = BM_COMBUST_IGN_FLAG_ENERGY_PROJ;
            s->in0 = cvs_alloc_shared((size_t)nc * 4u);
            s->in1 = cvs_alloc_shared((size_t)nc * 4u);
            s->in2 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->in3 = cvs_alloc_shared((size_t)ns * 16u * 4u);
            s->in4 = cvs_alloc_shared((size_t)nr * 16u * 4u);
            s->in5 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->in6 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->in7 = cvs_alloc_shared((size_t)nr * ns * 4u);
            s->o0 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->o1 = cvs_alloc_shared((size_t)nc * 4u);
            s->o2 = cvs_alloc_shared((size_t)nc * 4u);
            s->b0 = cvs_alloc_shared((size_t)nc * ns * 4u);
            s->b1 = cvs_alloc_shared((size_t)nc * 4u);
            s->b2 = cvs_alloc_shared((size_t)nc * 4u);
            s->ref0 = (float *)malloc((size_t)nc * ns * 4u);
            s->ref1 = (float *)malloc((size_t)nc * 4u);
            s->ref2 = (float *)malloc((size_t)nc * 4u);
            s->ws_stride = 256u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||!s->in5||!s->in6||!s->in7||
                !s->o0||!s->o1||!s->o2||!s->b0||!s->b1||!s->b2||
                !s->ref0||!s->ref1||!s->ref2||!s->ws_base) {
                snprintf(message, message_size, "OOM allocating ignite buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_mech(ns, nr, (float *)s->in3.contents, (float *)s->in4.contents,
                         (float *)s->in5.contents, (float *)s->in6.contents,
                         (float *)s->in7.contents, 1);
            cvs_gen_cells_ty(nc, ns, (float *)s->in0.contents, (float *)s->in1.contents,
                             (float *)s->in2.contents, 0x19200022u);
            cvs_ignite_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)nc * ns * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)nc * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)nc * 4u);
            cands[n_cands++] = CC_VFORCE_10C; cands[n_cands++] = CC_GCD_10C;
            double Md = (double)(ns + 1u);
            bytes = (double)((uint64_t)nc * (2ull * ns + 4ull) * 4ull);
            flops = (double)nc * (double)nst * ((2.0 / 3.0) * Md * Md * Md + 4.0 * Md * Md + 90.0 * (double)nr);
        } else if (kind == CVS_EQUIL) {
            uint32_t nst = s->d0, ns = s->d1, ne = s->d2;
            if (nst > BM_COMBUST_EQ_MAX_STATES || ns > BM_COMBUST_EQ_MAX_SPECIES ||
                ne > BM_COMBUST_EQ_MAX_ELEMS || ne > ns) {
                snprintf(message, message_size, "equil dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t mem = (uint64_t)nst * (ns * 3ull + 5ull) * 4ull;
            if (mem > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "equil exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->eq_p = bm_combust_equil_params_default(nst, ns, ne);
            s->eq_p.equil_mode = BM_COMBUST_EQUIL_HP;
            s->eq_p.max_iters = 20u;
            s->eq_p.tol = 1.0e-5f;
            s->in0 = cvs_alloc_shared((size_t)nst * 4u);
            s->in1 = cvs_alloc_shared((size_t)nst * 4u);
            s->in2 = cvs_alloc_shared((size_t)nst * ns * 4u);
            s->in3 = cvs_alloc_shared((size_t)ns * 16u * 4u);
            s->in4 = cvs_alloc_shared((size_t)ne * ns * 4u);
            s->o0 = cvs_alloc_shared((size_t)nst * ns * 4u);
            s->o1 = cvs_alloc_shared((size_t)nst * 4u);
            s->b0 = cvs_alloc_shared((size_t)nst * ns * 4u);
            s->b1 = cvs_alloc_shared((size_t)nst * 4u);
            s->ref0 = (float *)malloc((size_t)nst * ns * 4u);
            s->ref1 = (float *)malloc((size_t)nst * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||
                !s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1) {
                snprintf(message, message_size, "OOM allocating equil buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_equil(nst, ns, ne, (float *)s->in0.contents, (float *)s->in1.contents,
                          (float *)s->in2.contents, (float *)s->in3.contents, (float *)s->in4.contents);
            cvs_equil_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)nst * ns * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)nst * 4u);
            cands[n_cands++] = CC_LAPACK_10C; cands[n_cands++] = CC_GCD_10C;
            double Md = (double)(ne + 2u);
            bytes = (double)((uint64_t)nst * (2ull * ns + 3ull) * 4ull);
            flops = (double)nst * 15.0 * (2.0 * (double)ne * (double)ne * (double)ns + (2.0 / 3.0) * Md * Md * Md + 40.0 * (double)ns);
        } else if (kind == CVS_FLAME1D) {
            uint32_t B = s->d0, N = s->d1, nst = s->d2;
            uint64_t tot = (uint64_t)B * N;
            if (B > BM_COMBUST_FLAME_MAX_FLAMES || N < BM_COMBUST_FLAME_MIN_CELLS ||
                N > BM_COMBUST_FLAME_MAX_CELLS || tot > BM_COMBUST_FLAME_MAX_TOTAL ||
                nst > BM_COMBUST_FLAME_MAX_STEPS) {
                snprintf(message, message_size, "flame1d dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            if (tot * 4ull * 20ull > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "flame1d exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->fl_p = bm_combust_flame1d_params_default(B, N, nst, 0.0f, 2.0e-3f);
            s->fl_p.flame_mode = BM_COMBUST_FLAME1D_FLAMELET;
            s->in0 = cvs_alloc_shared((size_t)tot * 4u);
            s->in1 = cvs_alloc_shared((size_t)tot * 4u);
            s->in2 = cvs_alloc_shared((size_t)tot * 4u);
            s->in3 = cvs_alloc_shared((size_t)tot * 4u);
            s->in4 = cvs_alloc_shared((size_t)B * 16u * 4u);
            s->o0 = cvs_alloc_shared((size_t)tot * 4u); s->o1 = cvs_alloc_shared((size_t)tot * 4u);
            s->o2 = cvs_alloc_shared((size_t)tot * 4u); s->o3 = cvs_alloc_shared((size_t)tot * 4u);
            s->b0 = cvs_alloc_shared((size_t)tot * 4u); s->b1 = cvs_alloc_shared((size_t)tot * 4u);
            s->b2 = cvs_alloc_shared((size_t)tot * 4u); s->b3 = cvs_alloc_shared((size_t)tot * 4u);
            s->tmp0 = cvs_alloc_shared((size_t)tot * 4u); s->tmp1 = cvs_alloc_shared((size_t)tot * 4u);
            s->tmp2 = cvs_alloc_shared((size_t)tot * 4u); s->tmp3 = cvs_alloc_shared((size_t)tot * 4u);
            s->ref0 = (float *)malloc((size_t)tot * 4u); s->ref1 = (float *)malloc((size_t)tot * 4u);
            s->ref2 = (float *)malloc((size_t)tot * 4u); s->ref3 = (float *)malloc((size_t)tot * 4u);
            s->ws_stride = (size_t)N * 9u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||
                !s->o0||!s->o1||!s->o2||!s->o3||!s->b0||!s->b1||!s->b2||!s->b3||
                !s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3||
                !s->ref0||!s->ref1||!s->ref2||!s->ref3||!s->ws_base) {
                snprintf(message, message_size, "OOM allocating flame1d buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_flame1d(B, N, (float *)s->in0.contents, (float *)s->in1.contents,
                            (float *)s->in2.contents, (float *)s->in3.contents, (float *)s->in4.contents);
            cvs_flame1d_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)tot * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)tot * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)tot * 4u);
            memcpy(s->ref3, s->b3.contents, (size_t)tot * 4u);
            if (cvs_build_mps_flame1d(s)) {
                s->has_mps = 1;
                cands[n_cands++] = CC_MPSG_EXL1; cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;   cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_VDSP_10C; cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(tot * 4ull * 8ull * (uint64_t)nst);
            flops = 260.0 * (double)tot * (double)nst;
        } else if (kind == CVS_DETONATION) {
            uint32_t B = s->d0, N = s->d1, nst = s->d2;
            uint64_t tot = (uint64_t)B * N;
            if (B > BM_COMBUST_DET_MAX_TUBES || N < BM_COMBUST_DET_MIN_CELLS ||
                N > BM_COMBUST_DET_MAX_CELLS || tot > BM_COMBUST_DET_MAX_TOTAL ||
                nst > BM_COMBUST_DET_MAX_STEPS) {
                snprintf(message, message_size, "detonation dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            if (tot * 4ull * 20ull > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "detonation exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->det_p = bm_combust_detonation_params_default(B, N, nst, 0.01f, 1.0e-6f);
            s->det_p.bc_mode = BM_COMBUST_DET_BC_WALL;
            s->in0 = cvs_alloc_shared((size_t)tot * 4u);
            s->in1 = cvs_alloc_shared((size_t)tot * 4u);
            s->in2 = cvs_alloc_shared((size_t)tot * 4u);
            s->in3 = cvs_alloc_shared((size_t)tot * 4u);
            s->in4 = cvs_alloc_shared((size_t)B * 16u * 4u);
            s->o0 = cvs_alloc_shared((size_t)tot * 4u); s->o1 = cvs_alloc_shared((size_t)tot * 4u);
            s->o2 = cvs_alloc_shared((size_t)tot * 4u); s->o3 = cvs_alloc_shared((size_t)tot * 4u);
            s->b0 = cvs_alloc_shared((size_t)tot * 4u); s->b1 = cvs_alloc_shared((size_t)tot * 4u);
            s->b2 = cvs_alloc_shared((size_t)tot * 4u); s->b3 = cvs_alloc_shared((size_t)tot * 4u);
            s->tmp0 = cvs_alloc_shared((size_t)tot * 4u); s->tmp1 = cvs_alloc_shared((size_t)tot * 4u);
            s->tmp2 = cvs_alloc_shared((size_t)tot * 4u); s->tmp3 = cvs_alloc_shared((size_t)tot * 4u);
            s->ref0 = (float *)malloc((size_t)tot * 4u); s->ref1 = (float *)malloc((size_t)tot * 4u);
            s->ref2 = (float *)malloc((size_t)tot * 4u); s->ref3 = (float *)malloc((size_t)tot * 4u);
            s->ws_stride = (size_t)(21u * N + 4u);
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||
                !s->o0||!s->o1||!s->o2||!s->o3||!s->b0||!s->b1||!s->b2||!s->b3||
                !s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3||
                !s->ref0||!s->ref1||!s->ref2||!s->ref3||!s->ws_base) {
                snprintf(message, message_size, "OOM allocating detonation buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_detonation(B, N, (float *)s->in0.contents, (float *)s->in1.contents,
                               (float *)s->in2.contents, (float *)s->in3.contents, (float *)s->in4.contents);
            cvs_detonation_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)tot * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)tot * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)tot * 4u);
            memcpy(s->ref3, s->b3.contents, (size_t)tot * 4u);
            if (cvs_build_mps_detonation(s)) {
                s->has_mps = 1;
                cands[n_cands++] = CC_MPSG_EXL1; cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;   cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_VDSP_10C; cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(tot * 4ull * 8ull * (uint64_t)nst);
            flops = 340.0 * (double)tot * (double)nst;
        } else {
            // CVS_SPRAY
            uint32_t nd = s->d0, nst = s->d1;
            if (nd > BM_COMBUST_SPRAY_MAX_DROPS || nst > BM_COMBUST_SPRAY_MAX_STEPS) {
                snprintf(message, message_size, "spray dims out of bounds");
                cvs_release(s); return BM_ERR_ARG;
            }
            if ((uint64_t)nd * 48ull * 4ull > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "spray exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->sp_p = bm_combust_spray_params_default(nd, nst, 1.0e-4f);
            s->sp_p.beta_coag = 1.0e-15f;
            s->sp_p.k_nuc = 5.0e14f; s->sp_p.m_nuc = 2.0e-22f;
            s->sp_p.k_sg = 1.0e-21f; s->sp_p.k_ox = 2.0e-22f;
            s->in0 = cvs_alloc_shared((size_t)nd * 8u * 4u);
            s->in1 = cvs_alloc_shared((size_t)nd * 8u * 4u);
            s->in2 = cvs_alloc_shared((size_t)nd * 4u * 4u);
            s->o0 = cvs_alloc_shared((size_t)nd * 8u * 4u);
            s->o1 = cvs_alloc_shared((size_t)nd * 4u * 4u);
            s->b0 = cvs_alloc_shared((size_t)nd * 8u * 4u);
            s->b1 = cvs_alloc_shared((size_t)nd * 4u * 4u);
            s->ref0 = (float *)malloc((size_t)nd * 8u * 4u);
            s->ref1 = (float *)malloc((size_t)nd * 4u * 4u);
            s->ws_stride = 64u * 17u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->o0||!s->o1||!s->b0||!s->b1||
                !s->ref0||!s->ref1||!s->ws_base) {
                snprintf(message, message_size, "OOM allocating spray buffers");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            cvs_gen_spray(nd, (float *)s->in0.contents, (float *)s->in1.contents,
                          (float *)s->in2.contents);
            cvs_spray_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)nd * 8u * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)nd * 4u * 4u);
            cands[n_cands++] = CC_VFORCE_10C; cands[n_cands++] = CC_GCD_10C;
            bytes = (double)((uint64_t)nd * 32ull * 4ull);
            flops = 120.0 * (double)nd * (double)nst;
        }

        // Run ours once, apply --corrupt ours if requested, verify against standalone ref
        st = cvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            cvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) cvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = cvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            cvs_cand c = cands[ci];
            bm_status cs = cvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && cvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", cvs_cand_name(c), cnote);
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
            snprintf(message, message_size,
                     "all base candidates failed verification (trials: %s, last: %s)",
                     trials_buf, last_fail);
            cvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = cvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base failed: %s", bm_status_str(st));
            cvs_release(s); return st;
        }
        if (request->corrupt == VS_BASE) cvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = cvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration (1 verify + 3 warmup = 4 total calls <= 4)
        for (int w = 0; w < 3; w++) (void)cvs_run_ours_once(s);

        pair->state = s;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
