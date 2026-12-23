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

#include <baremetal/hydro.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define HVS_CPU_THREADS 10u
#define HVS_TRIAL_SAMPLES 3
#define HVS_TRIAL_WARM_NS 15000000ull
#define HVS_SPIN_TIMEOUT_NS 60000000000ull
#define HVS_MAX_CANDS 8
#define HVS_MAX_RAM_BYTES (6ull << 30)

typedef enum hvs_kind {
    HVS_SWE2D = 0,
    HVS_SV = 1,
    HVS_RICHARDS = 2,
    HVS_AQUIFER = 3,
    HVS_RUNOFF = 4,
    HVS_SEDIMENT = 5,
} hvs_kind;

typedef enum hvs_cand {
    HC_GCD_10C = 0,
    HC_VDSP_10C = 1,
    HC_VFORCE_10C = 2,
    HC_MPSG_EXL1 = 3,
    HC_MPSG_EXL0 = 4,
    HC_MPSG_L1 = 5,
    HC_MPSG_L0 = 6,
} hvs_cand;

static id<MTLDevice> g_hvs_dev;
static id<MTLCommandQueue> g_hvs_q;
static id<MTLSharedEvent> g_hvs_ev;
static uint64_t g_hvs_sig;

static bm_status hvs_open_metal(char *message, size_t message_size)
{
    if (g_hvs_dev != nil) return BM_OK;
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
    g_hvs_dev = dev;
    g_hvs_q = q;
    g_hvs_ev = ev;
    return BM_OK;
}

static const char *hvs_cand_name(hvs_cand c)
{
    switch (c) {
    case HC_GCD_10C: return "gcd.10c";
    case HC_VDSP_10C: return "vdsp.10c";
    case HC_VFORCE_10C: return "vforce.10c";
    case HC_MPSG_EXL1: return "mpsg.exl1";
    case HC_MPSG_EXL0: return "mpsg.exl0";
    case HC_MPSG_L1: return "mpsg.l1.ev";
    case HC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int hvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double hvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> hvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_hvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_hydro_buf hvs_buf(id<MTLBuffer> b)
{
    bm_hydro_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_hydro_buf hvs_null(void)
{
    bm_hydro_buf r = {NULL, 0u};
    return r;
}

static double hvs_rel_l2(const float *a, const float *b, size_t n)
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

static bm_status hvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_hvs_sig;
    [mcb encodeSignalEvent:g_hvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_hvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > HVS_SPIN_TIMEOUT_NS) {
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

typedef struct hvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} hvs_mps_bundle;

typedef struct hvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} hvs_mps_args;

static void hvs_mps_bundle_clear(hvs_mps_bundle *b)
{
    b->g = nil; b->feed_order = nil; b->target_order = nil;
    b->ed_l1 = nil; b->ed_l0 = nil; b->ex_l1 = nil; b->ex_l0 = nil;
}

static void hvs_mps_args_clear(hvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
}

static int hvs_bundle_compile(hvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    hvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_hvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        hvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int hvs_args_build(const hvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          hvs_mps_args *a)
{
    hvs_mps_args_clear(a);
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

static void hvs_encode_mps_step(MPSCommandBuffer *mcb, const hvs_mps_bundle *b,
                                const hvs_mps_args *a, hvs_cand cand)
{
    if (cand == HC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
    } else if (cand == HC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out executionDescriptor:nil];
    } else if (cand == HC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
    }
}

static inline uint32_t hvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static inline float hvs_randf(uint32_t *s, float lo, float hi)
{
    return lo + (hi - lo) * ((float)(hvs_rng(s) & 0xFFFFFFu) / 16777216.0f);
}

static inline float hvs_harm2(float a, float b)
{
    float mn = a < b ? a : b;
    if (mn <= 0.0f) return 0.0f;
    return (2.0f * mn) / ((mn / a) + (mn / b));
}

static inline float hvs_minmod(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline float hvs_sv_depth(float a, float b, float m)
{
    if (a <= 0.0f) return 0.0f;
    if (m <= 0.0f) return a / b;
    return (2.0f * a) / (b + sqrtf(b * b + 4.0f * m * a));
}

// ---------------------------------------------------------------------------
// Benchmark State Shared Across All 6 Computational Hydrology Cases
// ---------------------------------------------------------------------------

typedef struct hvs_state {
    hvs_kind kind;
    hvs_cand best_cand;
    uint32_t d0, d1, d2;
    bm_gpu_hydro *ctx;

    bm_hydro_swe2d_params swe_p;
    bm_hydro_saint_venant_params sv_p;
    bm_hydro_richards_params rich_p;
    bm_hydro_aquifer_params aq_p;
    bm_hydro_runoff_params run_p;
    bm_hydro_sediment_params sed_p;

    // Shared Metal buffers: inputs, ours outputs, base outputs, scratch
    id<MTLBuffer> in0, in1, in2, in3, in4;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;
    id<MTLBuffer> tmp0, tmp1, tmp2, tmp3, tmp4, tmp5, tmp6, tmp7;

    // Standalone reference outputs
    float *ref0, *ref1, *ref2;

    // Pre-allocated zero-malloc CPU workspaces
    void *ws_base;
    size_t ws_stride;

    // MPSGraph bundles & pre-bound argument tables
    int has_mps;
    hvs_mps_bundle m0, m1, m2;
    hvs_mps_args a0, a1, a2, a3, a4, a5;
} hvs_state;

static void hvs_release(void *vstate)
{
    if (vstate == NULL) return;
    @autoreleasepool {
        hvs_state *s = (hvs_state *)vstate;
        bm_gpu_hydro_free(s->ctx);
        free(s->ref0); free(s->ref1); free(s->ref2);
        free(s->ws_base);
        s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil; s->in4 = nil;
        s->o0 = nil; s->o1 = nil; s->o2 = nil;
        s->b0 = nil; s->b1 = nil; s->b2 = nil;
        s->tmp0 = nil; s->tmp1 = nil; s->tmp2 = nil; s->tmp3 = nil;
        s->tmp4 = nil; s->tmp5 = nil; s->tmp6 = nil; s->tmp7 = nil;
        hvs_mps_bundle_clear(&s->m0); hvs_mps_bundle_clear(&s->m1); hvs_mps_bundle_clear(&s->m2);
        hvs_mps_args_clear(&s->a0); hvs_mps_args_clear(&s->a1); hvs_mps_args_clear(&s->a2);
        hvs_mps_args_clear(&s->a3); hvs_mps_args_clear(&s->a4); hvs_mps_args_clear(&s->a5);
        free(s);
    }
}

// ---------------------------------------------------------------------------
// Standalone Problem Generators (Deterministic, Physically Realistic)
// ---------------------------------------------------------------------------

static void hvs_gen_swe2d(uint32_t nx, uint32_t ny, float *h, float *qx,
                          float *qy, float *zb)
{
    const float pi2 = 6.28318530717958647692f;
    for (uint32_t j = 0u; j < ny; j++) {
        float fy = (float)j / (float)ny;
        for (uint32_t i = 0u; i < nx; i++) {
            float fx = (float)i / (float)nx;
            size_t idx = (size_t)j * nx + i;
            float z = 0.25f * sinf(pi2 * fx) * cosf(pi2 * fy) +
                      0.12f * cosf(2.0f * pi2 * fx);
            float dx0 = fx - 0.35f, dy0 = fy - 0.45f;
            float bump = 0.6f * expf(-45.0f * (dx0 * dx0 + dy0 * dy0));
            zb[idx] = z;
            h[idx] = fmaxf(0.15f, 1.4f - z + bump);
            qx[idx] = 0.25f * h[idx];
            qy[idx] = -0.15f * h[idx];
        }
    }
}

static void hvs_gen_sv(uint32_t R, uint32_t N, float *y, float *q, float *cfg)
{
    uint32_t rng = 0x18900002u;
    for (uint32_t r = 0u; r < R; r++) {
        float b = hvs_randf(&rng, 5.0f, 15.0f);
        float m = hvs_randf(&rng, 0.5f, 2.0f);
        float s0 = hvs_randf(&rng, 4.0e-4f, 1.5e-3f);
        float nm = hvs_randf(&rng, 0.020f, 0.035f);
        float y0 = hvs_randf(&rng, 1.2f, 2.5f);
        float a0 = (b + m * y0) * y0;
        float p0 = b + 2.0f * y0 * sqrtf(1.0f + m * m);
        float rh0 = a0 / p0;
        float q0 = (a0 * powf(rh0, 2.0f / 3.0f) * sqrtf(s0)) / nm;
        float *cf = cfg + (size_t)r * 8u;
        cf[0] = b; cf[1] = m; cf[2] = s0; cf[3] = nm;
        cf[4] = q0 * 1.15f; cf[5] = 0.0f; cf[6] = 0.0f; cf[7] = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float fi = (float)i / (float)N;
            float yi = y0 * (1.0f + 0.12f * expf(-80.0f * (fi - 0.25f) * (fi - 0.25f)));
            y[(size_t)r * N + i] = yi;
            q[(size_t)r * N + i] = q0;
        }
    }
}

static void hvs_gen_richards(uint32_t C, uint32_t N, float *psi, float *cfg)
{
    uint32_t rng = 0x18900003u;
    for (uint32_t c = 0u; c < C; c++) {
        float *cf = cfg + (size_t)c * 8u;
        cf[0] = hvs_randf(&rng, 0.05f, 0.09f);     // theta_r
        cf[1] = hvs_randf(&rng, 0.38f, 0.46f);     // theta_s
        cf[2] = hvs_randf(&rng, 1.8f, 4.5f);       // alpha
        cf[3] = hvs_randf(&rng, 1.35f, 2.1f);      // n_vg
        cf[4] = hvs_randf(&rng, 1.0e-5f, 5.0e-5f); // k_sat
        cf[5] = hvs_randf(&rng, -0.08f, -0.02f);   // psi_top
        cf[6] = -1.5f;                              // psi_bot
        cf[7] = 0.0f;                               // q_top
        float p_init = hvs_randf(&rng, -1.6f, -0.9f);
        for (uint32_t k = 0u; k < N; k++) {
            psi[(size_t)c * N + k] = p_init + 0.05f * ((float)k / (float)N);
        }
    }
}

static void hvs_gen_aquifer(uint32_t nx, uint32_t ny, float *hi, float *tk,
                            float *zb, float *w, float *bc)
{
    const float pi2 = 6.28318530717958647692f;
    for (uint32_t j = 0u; j < ny; j++) {
        float fy = (float)j / (float)ny;
        for (uint32_t i = 0u; i < nx; i++) {
            float fx = (float)i / (float)(nx - 1u);
            size_t idx = (size_t)j * nx + i;
            hi[idx] = 18.0f - 6.0f * fx;
            tk[idx] = 1.5e-3f * (1.0f + 0.4f * sinf(pi2 * fx) * cosf(pi2 * fy));
            zb[idx] = 2.0f + 0.5f * sinf(pi2 * fy);
            w[idx] = (i == nx / 2u && j == ny / 2u) ? -4.0e-4f : 1.0e-7f;
            bc[idx] = (i == 0u || i + 1u == nx) ? 1.0f : 0.0f;
        }
    }
}

static void hvs_gen_runoff(uint32_t B, uint32_t Nt, float *pr, float *tm,
                           float *cfg)
{
    uint32_t rng = 0x18900005u;
    memset(cfg, 0, (size_t)B * 16u * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) {
        float *cf = cfg + (size_t)b * 16u;
        cf[0] = hvs_randf(&rng, 58.0f, 88.0f);  // cn
        cf[1] = 0.2f;                            // ia_ratio
        cf[2] = 0.0f;                            // t_snow
        cf[3] = 0.5f;                            // t_melt
        cf[4] = hvs_randf(&rng, 1.0f, 3.0f);    // ddf
        cf[5] = hvs_randf(&rng, 0.0f, 15.0f);   // swe_init
        cf[6] = hvs_randf(&rng, 3.0f, 12.0f);   // k_res
        cf[7] = 1.0f;                            // n_nash = 1
        cf[8] = 1.0f;                            // linear res_exp = 1
        cf[9] = hvs_randf(&rng, 0.5f, 3.0f);    // s_init
        cf[10] = hvs_randf(&rng, 1.5f, 5.0f);   // mc_k
        cf[11] = hvs_randf(&rng, 0.1f, 0.3f);   // mc_x
        cf[12] = 0.2f;                           // q_init
        cf[13] = hvs_randf(&rng, 5.0f, 40.0f);  // area_km2
        cf[14] = 254.0f;                         // cn_scale
        cf[15] = 1.0f;                           // q_ref0
        float ph = hvs_randf(&rng, 0.0f, 6.28f);
        float amp = hvs_randf(&rng, 2.0f, 8.0f);
        for (uint32_t t = 0u; t < Nt; t++) {
            float ft = (float)t / (float)Nt;
            float s1 = sinf(18.0f * ft + ph);
            pr[(size_t)b * Nt + t] = s1 > 0.2f ? amp * (s1 - 0.2f) : 0.0f;
            tm[(size_t)b * Nt + t] = -3.0f + 14.0f * ft + 2.0f * cosf(12.0f * ft);
        }
    }
}

static void hvs_gen_sediment(uint32_t nx, uint32_t ny, float *hi, float *ui,
                             float *vi, float *ci, float *zi)
{
    const float pi2 = 6.28318530717958647692f;
    for (uint32_t j = 0u; j < ny; j++) {
        float fy = (float)j / (float)ny;
        for (uint32_t i = 0u; i < nx; i++) {
            float fx = (float)i / (float)nx;
            size_t idx = (size_t)j * nx + i;
            hi[idx] = 2.0f + 0.15f * sinf(pi2 * fx);
            ui[idx] = 1.75f + 0.35f * sinf(pi2 * fx) * cosf(pi2 * fy);
            vi[idx] = 0.30f * cosf(pi2 * fy);
            float dx0 = fx - 0.4f, dy0 = fy - 0.5f;
            ci[idx] = expf(-60.0f * (dx0 * dx0 + dy0 * dy0));
            zi[idx] = 0.5f + 0.08f * sinf(pi2 * fx) * cosf(pi2 * fy);
        }
    }
}

// ---------------------------------------------------------------------------
// Standalone Apple CPU Baselines (10-Core GCD & Accelerate vDSP / vForce)
// ZERO calls to any bm_* library function!
// ---------------------------------------------------------------------------

static inline void hvs_swe_flux1d(float hL, float uL, float vL,
                                  float hR, float uR, float vR, float g,
                                  float *fh, float *fq, float *ft)
{
    if (hL <= 0.0f && hR <= 0.0f) { *fh = 0.0f; *fq = 0.0f; *ft = 0.0f; return; }
    float cL = hL > 0.0f ? sqrtf(g * hL) : 0.0f;
    float cR = hR > 0.0f ? sqrtf(g * hR) : 0.0f;
    float qL = hL * uL, qR = hR * uR;
    float fl = qL * uL + 0.5f * g * hL * hL;
    float fr = qR * uR + 0.5f * g * hR * hR;
    float sL, sR;
    if (hL <= 0.0f) { sL = uR - 2.0f * cR; sR = uR + cR; }
    else if (hR <= 0.0f) { sL = uL - cL; sR = uL + 2.0f * cL; }
    else {
        float us = 0.5f * (uL + uR) + cL - cR;
        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);
        sL = fminf(uL - cL, us - cs);
        sR = fmaxf(uR + cR, us + cs);
    }
    float fhv, fqv;
    if (sL >= 0.0f) { fhv = qL; fqv = fl; }
    else if (sR <= 0.0f) { fhv = qR; fqv = fr; }
    else {
        float ds = sR - sL;
        fhv = (sR * qL - sL * qR + sL * sR * (hR - hL)) / ds;
        fqv = (sR * fl - sL * fr + sL * sR * (qR - qL)) / ds;
    }
    *fh = fhv; *fq = fqv; *ft = fhv >= 0.0f ? fhv * vL : fhv * vR;
}

static void hvs_swe2d_base_cpu(hvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->swe_p.nx, ny = s->swe_p.ny, nst = s->swe_p.n_steps;
    const size_t n = (size_t)nx * ny;
    const float dx = s->swe_p.dx, dy = s->swe_p.dy, dt = s->swe_p.dt;
    const float dtdx = dt / dx, dtdy = dt / dy, g = s->swe_p.gravity;
    const float half_g = 0.5f * g, hd = s->swe_p.h_dry;
    const float mn = s->swe_p.manning_const, rn = s->swe_p.rain_const;
    const float cf = dt * g * mn * mn;
    const float *zb = (const float *)s->in3.contents;
    float *ws = (float *)s->ws_base;
    float *h0 = ws, *qx0 = h0 + n, *qy0 = qx0 + n;
    float *h1 = qy0 + n, *qx1 = h1 + n, *qy1 = qx1 + n;
    float *h2 = qy1 + n, *qx2 = h2 + n, *qy2 = qx2 + n;
    memcpy(h0, s->in0.contents, n * 4u);
    memcpy(qx0, s->in1.contents, n * 4u);
    memcpy(qy0, s->in2.contents, n * 4u);

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t step = 0u; step < nst; step++) {
        for (int stg = 0; stg < 2; stg++) {
            const float *sh = (stg == 0) ? h0 : h1;
            const float *sqx = (stg == 0) ? qx0 : qx1;
            const float *sqy = (stg == 0) ? qy0 : qy1;
            float *dh = (stg == 0) ? h1 : h2;
            float *dqx = (stg == 0) ? qx1 : qx2;
            float *dqy = (stg == 0) ? qy1 : qy2;
            dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / HVS_CPU_THREADS);
                uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / HVS_CPU_THREADS);
                for (uint32_t j = j0; j < j1; j++) {
                    size_t row = (size_t)j * nx;
                    size_t rowB = (j > 0u ? (size_t)(j - 1u) : (size_t)(ny - 1u)) * nx;
                    size_t rowT = (j + 1u < ny ? (size_t)(j + 1u) : 0u) * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        size_t idx = row + i;
                        size_t iL = row + (i > 0u ? i - 1u : nx - 1u);
                        size_t iR = row + (i + 1u < nx ? i + 1u : 0u);
                        size_t iB = rowB + i, iT = rowT + i;
                        float hC = sh[idx], qxC = sqx[idx], qyC = sqy[idx], zC = zb[idx];
                        float uC = hC > hd ? qxC / hC : 0.0f, vC = hC > hd ? qyC / hC : 0.0f;
                        float hL = sh[iL], uL = hL > hd ? sqx[iL] / hL : 0.0f, vL = hL > hd ? sqy[iL] / hL : 0.0f, zL = zb[iL];
                        float hR = sh[iR], uR = hR > hd ? sqx[iR] / hR : 0.0f, vR = hR > hd ? sqy[iR] / hR : 0.0f, zR = zb[iR];
                        float hB = sh[iB], uB = hB > hd ? sqx[iB] / hB : 0.0f, vB = hB > hd ? sqy[iB] / hB : 0.0f, zB = zb[iB];
                        float hT = sh[iT], uT = hT > hd ? sqx[iT] / hT : 0.0f, vT = hT > hd ? sqy[iT] / hT : 0.0f, zT = zb[iT];
                        float zxm = fmaxf(zL, zC), zxp = fmaxf(zC, zR), zym = fmaxf(zB, zC), zyp = fmaxf(zC, zT);
                        float hLxm = fmaxf(0.0f, hL + zL - zxm), hCxm = fmaxf(0.0f, hC + zC - zxm);
                        float hCxp = fmaxf(0.0f, hC + zC - zxp), hRxp = fmaxf(0.0f, hR + zR - zxp);
                        float hBym = fmaxf(0.0f, hB + zB - zym), hCym = fmaxf(0.0f, hC + zC - zym);
                        float hCyp = fmaxf(0.0f, hC + zC - zyp), hTyp = fmaxf(0.0f, hT + zT - zyp);
                        float fLh, fLq, fLt, fRh, fRq, fRt, gBh, gBq, gBt, gTh, gTq, gTt;
                        hvs_swe_flux1d(hLxm, uL, vL, hCxm, uC, vC, g, &fLh, &fLq, &fLt);
                        hvs_swe_flux1d(hCxp, uC, vC, hRxp, uR, vR, g, &fRh, &fRq, &fRt);
                        hvs_swe_flux1d(hBym, vB, uB, hCym, vC, uC, g, &gBh, &gBq, &gBt);
                        hvs_swe_flux1d(hCyp, vC, uC, hTyp, vT, uT, g, &gTh, &gTq, &gTt);
                        float hn = hC - dtdx * (fRh - fLh) - dtdy * (gTh - gBh) + dt * rn;
                        float qxn = qxC - dtdx * ((fRq - half_g * hCxp * hCxp) - (fLq - half_g * hCxm * hCxm))
                                        - dtdy * (gTt - gBt);
                        float qyn = qyC - dtdy * ((gTq - half_g * hCyp * hCyp) - (gBq - half_g * hCym * hCym))
                                        - dtdx * (fRt - fLt);
                        if (hn <= 0.0f) { hn = 0.0f; qxn = 0.0f; qyn = 0.0f; }
                        dh[idx] = hn; dqx[idx] = qxn; dqy[idx] = qyn;
                    }
                    if (stg == 1) {
                        if (use_vdsp) {
                            float half = 0.5f;
                            vDSP_vadd(h0 + row, 1, dh + row, 1, dh + row, 1, nx);
                            vDSP_vsmul(dh + row, 1, &half, dh + row, 1, nx);
                            vDSP_vadd(qx0 + row, 1, dqx + row, 1, dqx + row, 1, nx);
                            vDSP_vsmul(dqx + row, 1, &half, dqx + row, 1, nx);
                            vDSP_vadd(qy0 + row, 1, dqy + row, 1, dqy + row, 1, nx);
                            vDSP_vsmul(dqy + row, 1, &half, dqy + row, 1, nx);
                        } else {
                            for (uint32_t i = 0u; i < nx; i++) {
                                size_t idx = row + i;
                                dh[idx] = 0.5f * (h0[idx] + dh[idx]);
                                dqx[idx] = 0.5f * (qx0[idx] + dqx[idx]);
                                dqy[idx] = 0.5f * (qy0[idx] + dqy[idx]);
                            }
                        }
                        for (uint32_t i = 0u; i < nx; i++) {
                            size_t idx = row + i;
                            float hn = dh[idx];
                            if (hn <= hd) { dqx[idx] = 0.0f; dqy[idx] = 0.0f; }
                            else if (cf > 0.0f) {
                                float sp = hypotf(dqx[idx], dqy[idx]) / hn;
                                float dn = 1.0f + (cf * sp) / (hn * cbrtf(hn));
                                dqx[idx] /= dn; dqy[idx] /= dn;
                            }
                        }
                    }
                }
            });
        }
        float *th = h0; h0 = h2; h2 = th;
        float *tqx = qx0; qx0 = qx2; qx2 = tqx;
        float *tqy = qy0; qy0 = qy2; qy2 = tqy;
    }
    memcpy(s->b0.contents, h0, n * 4u);
    memcpy(s->b1.contents, qx0, n * 4u);
    memcpy(s->b2.contents, qy0, n * 4u);
}

static inline void hvs_sv_flux1d(float yL, float uL, float bL,
                                 float yR, float uR, float bR,
                                 float m, float g, float *fa, float *fq)
{
    if (yL <= 0.0f && yR <= 0.0f) { *fa = 0.0f; *fq = 0.0f; return; }
    float aL = (bL + m * yL) * yL, aR = (bR + m * yR) * yR;
    float qL = aL * uL, qR = aR * uR;
    float cL = yL > 0.0f ? sqrtf((g * aL) / (bL + 2.0f * m * yL)) : 0.0f;
    float cR = yR > 0.0f ? sqrtf((g * aR) / (bR + 2.0f * m * yR)) : 0.0f;
    float fl = qL * uL + g * yL * yL * (0.5f * bL + (1.0f / 3.0f) * m * yL);
    float fr = qR * uR + g * yR * yR * (0.5f * bR + (1.0f / 3.0f) * m * yR);
    float sL, sR;
    if (yL <= 0.0f) { sL = uR - 2.0f * cR; sR = uR + cR; }
    else if (yR <= 0.0f) { sL = uL - cL; sR = uL + 2.0f * cL; }
    else {
        float us = 0.5f * (uL + uR) + cL - cR;
        float cs = 0.5f * (cL + cR) + 0.25f * (uL - uR);
        sL = fminf(uL - cL, us - cs);
        sR = fmaxf(uR + cR, us + cs);
    }
    if (sL >= 0.0f) { *fa = qL; *fq = fl; }
    else if (sR <= 0.0f) { *fa = qR; *fq = fr; }
    else {
        float ds = sR - sL;
        *fa = (sR * qL - sL * qR + sL * sR * (aR - aL)) / ds;
        *fq = (sR * fl - sL * fr + sL * sR * (qR - qL)) / ds;
    }
}

static void hvs_sv_base_cpu(hvs_state *s, int use_vforce)
{
    const uint32_t R = s->sv_p.n_reaches, N = s->sv_p.n_cells, Nt = s->sv_p.n_steps;
    const float dx = s->sv_p.dx, dt = s->sv_p.dt, dtdx = dt / dx, g = s->sv_p.gravity;
    const float yd = s->sv_p.y_dry;
    const float *yi = (const float *)s->in0.contents;
    const float *qi = (const float *)s->in1.contents;
    const float *cfgi = (const float *)s->in2.contents;
    float *yo = (float *)s->b0.contents, *qo = (float *)s->b1.contents;
    float *ws_all = (float *)s->ws_base;
    const size_t wstride = s->ws_stride;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t r0 = (uint32_t)(((uint64_t)R * tid) / HVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)(((uint64_t)R * (tid + 1u)) / HVS_CPU_THREADS);
        float *w = ws_all + tid * wstride;
        float *a0 = w, *q0 = a0 + N, *a1 = q0 + N, *q1 = a1 + N;
        float *yv = q1 + N, *uv = yv + N, *tv = uv + N;
        int ni = (int)N;
        for (uint32_t r = r0; r < r1; r++) {
            const float *cf = cfgi + (size_t)r * 8u;
            float b = cf[0], m = cf[1], s0 = cf[2], nm = cf[3], qup = cf[4];
            float sh = sqrtf(1.0f + m * m), cf_m = dt * g * nm * nm;
            size_t base = (size_t)r * N;
            for (uint32_t i = 0u; i < N; i++) {
                float y = yi[base + i];
                a0[i] = (b + m * y) * y;
                q0[i] = qi[base + i];
            }
            float *ca = a0, *cq = q0, *na = a1, *nq = q1;
            for (uint32_t st = 0u; st < Nt; st++) {
                if (use_vforce && m > 0.0f) {
                    for (uint32_t i = 0u; i < N; i++) tv[i] = b * b + 4.0f * m * fmaxf(ca[i], 0.0f);
                    vvsqrtf(yv, tv, &ni);
                    for (uint32_t i = 0u; i < N; i++) {
                        float y = ca[i] > 0.0f ? (2.0f * ca[i]) / (b + yv[i]) : 0.0f;
                        yv[i] = y;
                        uv[i] = (y > yd && ca[i] > 0.0f) ? (cq[i] / ca[i]) : 0.0f;
                    }
                } else {
                    for (uint32_t i = 0u; i < N; i++) {
                        float y = hvs_sv_depth(ca[i], b, m);
                        yv[i] = y;
                        uv[i] = (y > yd && ca[i] > 0.0f) ? (cq[i] / ca[i]) : 0.0f;
                    }
                }
                float fLa = 0.0f, fLq = 0.0f;
                {
                    float y0 = yv[0], ag = (b + m * y0) * y0;
                    float ug = (y0 > yd && ag > 0.0f) ? (qup / ag) : 0.0f;
                    hvs_sv_flux1d(y0, ug, b, y0, uv[0], b, m, g, &fLa, &fLq);
                }
                for (uint32_t i = 0u; i < N; i++) {
                    float fRa, fRq;
                    if (i + 1u == N) {
                        hvs_sv_flux1d(yv[i], uv[i], b, yv[i], uv[i], b, m, g, &fRa, &fRq);
                    } else {
                        float yL = yv[i], uL = uv[i], yR = yv[i + 1u], uR = uv[i + 1u];
                        if (i >= 1u) {
                            yL = fmaxf(0.0f, yL + 0.5f * hvs_minmod(yv[i] - yv[i - 1u], yR - yv[i]));
                            uL += 0.5f * hvs_minmod(uv[i] - uv[i - 1u], uR - uv[i]);
                        }
                        if (i + 2u < N) {
                            yR = fmaxf(0.0f, yR - 0.5f * hvs_minmod(yR - yv[i], yv[i + 2u] - yR));
                            uR -= 0.5f * hvs_minmod(uR - uv[i], uv[i + 2u] - uR);
                        }
                        hvs_sv_flux1d(yL, uL, b, yR, uR, b, m, g, &fRa, &fRq);
                    }
                    float an = ca[i] - dtdx * (fRa - fLa);
                    float qn = cq[i] - dtdx * (fRq - fLq) + dt * g * ca[i] * s0;
                    if (an <= 0.0f) { an = 0.0f; qn = 0.0f; }
                    na[i] = an; nq[i] = qn;
                    fLa = fRa; fLq = fRq;
                }
                if (use_vforce) {
                    for (uint32_t i = 0u; i < N; i++) {
                        float an = na[i], yn = hvs_sv_depth(an, b, m);
                        tv[i] = (yn > yd && an > 0.0f) ? (an / (b + 2.0f * yn * sh)) : 0.0f;
                    }
                    vvcbrtf(yv, tv, &ni);
                    for (uint32_t i = 0u; i < N; i++) {
                        if (tv[i] <= 0.0f) nq[i] = 0.0f;
                        else if (cf_m > 0.0f) {
                            float gam = (cf_m * fabsf(uv[i])) / (tv[i] * yv[i]);
                            nq[i] /= (1.0f + gam);
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < N; i++) {
                        float an = na[i], yn = hvs_sv_depth(an, b, m);
                        if (yn <= yd) nq[i] = 0.0f;
                        else if (cf_m > 0.0f) {
                            float rh = an / (b + 2.0f * yn * sh);
                            nq[i] /= (1.0f + (cf_m * fabsf(uv[i])) / (rh * cbrtf(rh)));
                        }
                    }
                }
                float *t1 = ca; ca = na; na = t1;
                float *t2 = cq; cq = nq; nq = t2;
            }
            for (uint32_t i = 0u; i < N; i++) {
                yo[base + i] = hvs_sv_depth(ca[i], b, m);
                qo[base + i] = cq[i];
            }
        }
    });
}

static inline void hvs_vgm_eval(float psi, float thr, float ths, float alp,
                                float nvg, float mvg, float ks,
                                float *th, float *cap, float *kv)
{
    if (psi >= 0.0f) { *th = ths; *cap = 0.0f; *kv = ks; return; }
    float a = alp * (-psi);
    float lna = logf(a), ul = nvg * lna;
    float u = expf(ul), opu = 1.0f + u;
    float se = expf(-mvg * logf(opu));
    float c = ((ths - thr) * alp * (nvg - 1.0f) * se * expf((nvg - 1.0f) * lna)) / opu;
    float br = 1.0f - expf(mvg * logf(u / opu));
    *th = thr + (ths - thr) * se;
    *cap = c;
    *kv = ks * sqrtf(se) * br * br;
}

static void hvs_richards_base_cpu(hvs_state *s, int use_vforce)
{
    const uint32_t C = s->rich_p.n_cols, N = s->rich_p.n_layers, Nt = s->rich_p.n_steps;
    const uint32_t mpic = s->rich_p.max_picard;
    const float dz = s->rich_p.dz, dt = s->rich_p.dt, dz2 = dz * dz;
    const float *pi = (const float *)s->in0.contents;
    const float *cfgi = (const float *)s->in1.contents;
    float *po = (float *)s->b0.contents, *to = (float *)s->b1.contents;
    float *ws_all = (float *)s->ws_base;
    const size_t wstride = s->ws_stride;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * tid) / HVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)C * (tid + 1u)) / HVS_CPU_THREADS);
        float *w = ws_all + tid * wstride;
        float *psi = w, *th = psi + N, *cap = th + N, *kv = cap + N;
        float *thn = kv + N, *cp = thn + N, *rp = cp + N, *t0 = rp + N, *t1 = t0 + N;
        int ni = (int)N;
        for (uint32_t c = c0; c < c1; c++) {
            const float *cf = cfgi + (size_t)c * 8u;
            float thr = cf[0], ths = cf[1], alp = cf[2], nvg = cf[3], ks = cf[4], ptop = cf[5];
            float mvg = 1.0f - (1.0f / nvg);
            float kt_bc, d1, d2;
            hvs_vgm_eval(ptop, thr, ths, alp, nvg, mvg, ks, &d1, &d2, &kt_bc);
            size_t base = (size_t)c * N;
            memcpy(psi, pi + base, N * 4u);
            for (uint32_t k = 0u; k < N; k++) hvs_vgm_eval(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
            for (uint32_t st = 0u; st < Nt; st++) {
                memcpy(thn, th, N * 4u);
                for (uint32_t it = 0u; it < mpic; it++) {
                    if (use_vforce) {
                        for (uint32_t k = 0u; k < N; k++) t0[k] = psi[k] < 0.0f ? (alp * (-psi[k])) : 1.0f;
                        vvlogf(t1, t0, &ni);
                        for (uint32_t k = 0u; k < N; k++) t0[k] = nvg * t1[k];
                        vvexpf(t0, t0, &ni); // u
                        for (uint32_t k = 0u; k < N; k++) {
                            if (psi[k] >= 0.0f) { th[k] = ths; cap[k] = 0.0f; kv[k] = ks; continue; }
                            float u = t0[k], opu = 1.0f + u;
                            float se = expf(-mvg * logf(opu));
                            float anm1 = expf((nvg - 1.0f) * t1[k]);
                            float br = 1.0f - expf(mvg * logf(u / opu));
                            th[k] = thr + (ths - thr) * se;
                            cap[k] = ((ths - thr) * alp * (nvg - 1.0f) * se * anm1) / opu;
                            kv[k] = ks * sqrtf(se) * br * br;
                        }
                    } else {
                        for (uint32_t k = 0u; k < N; k++) {
                            hvs_vgm_eval(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
                        }
                    }
                    float pc = 0.0f, pr = 0.0f;
                    for (uint32_t k = 0u; k < N; k++) {
                        float ak = 0.0f, ck = 0.0f, dk = cap[k] / dt, qb, qt;
                        if (k == 0u) qb = kv[0];
                        else { float km = 0.5f * (kv[k - 1u] + kv[k]); qb = km * ((psi[k] - psi[k - 1u]) / dz + 1.0f); ak = -km / dz2; dk += km / dz2; }
                        if (k + 1u == N) { float kt = 0.5f * (kv[k] + kt_bc); qt = kt * ((ptop - psi[k]) / (0.5f * dz) + 1.0f); dk += (2.0f * kt) / dz2; }
                        else { float kp = 0.5f * (kv[k] + kv[k + 1u]); qt = kp * ((psi[k + 1u] - psi[k]) / dz + 1.0f); ck = -kp / dz2; dk += kp / dz2; }
                        float res = (qt - qb) / dz - (th[k] - thn[k]) / dt;
                        float dn = dk - ak * pc; if (dn <= 0.0f) dn = 1.0e-20f;
                        pc = ck / dn; pr = (res - ak * pr) / dn;
                        cp[k] = pc; rp[k] = pr;
                    }
                    float dnxt = 0.0f;
                    for (int ki = (int)N - 1; ki >= 0; ki--) {
                        float dp = rp[ki] - cp[ki] * dnxt;
                        dnxt = dp; psi[ki] += dp;
                    }
                }
                for (uint32_t k = 0u; k < N; k++) hvs_vgm_eval(psi[k], thr, ths, alp, nvg, mvg, ks, &th[k], &cap[k], &kv[k]);
            }
            memcpy(po + base, psi, N * 4u);
            memcpy(to + base, th, N * 4u);
        }
    });
}

static void hvs_aquifer_base_cpu(hvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->aq_p.nx, ny = s->aq_p.ny;
    const uint32_t npic = s->aq_p.n_picard, nit = s->aq_p.n_iters;
    const size_t n = (size_t)nx * ny;
    const float idx2 = 1.0f / (s->aq_p.dx * s->aq_p.dx);
    const float idy2 = 1.0f / (s->aq_p.dy * s->aq_p.dy);
    const float s_dt = s->aq_p.storage_s / s->aq_p.dt;
    const float hmin = s->aq_p.h_min_sat;
    const float *hi = (const float *)s->in0.contents;
    const float *tk = (const float *)s->in1.contents;
    const float *zb = (const float *)s->in2.contents;
    const float *wi = (const float *)s->in3.contents;
    const float *bc = (const float *)s->in4.contents;
    float *h = (float *)s->b0.contents;
    float *ws = (float *)s->ws_base;
    float *tx = ws, *ty = tx + n, *diag = ty + n, *invd = diag + n;
    float *rhs = invd + n, *rv = rhs + n, *zv = rv + n, *pv = zv + n, *ap = pv + n;
    memcpy(h, hi, n * 4u);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t pic = 0u; pic < npic; pic++) {
        dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / HVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / HVS_CPU_THREADS);
            for (uint32_t j = j0; j < j1; j++) {
                size_t row = (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = row + i;
                    float bc_s = fmaxf(h[idx] - zb[idx], hmin);
                    if (i + 1u < nx) {
                        float br = fmaxf(h[idx + 1u] - zb[idx + 1u], hmin);
                        tx[idx] = hvs_harm2(tk[idx], tk[idx + 1u]) * 0.5f * (bc_s + br) * idx2;
                    } else tx[idx] = 0.0f;
                    if (j + 1u < ny) {
                        float bt = fmaxf(h[idx + nx] - zb[idx + nx], hmin);
                        ty[idx] = hvs_harm2(tk[idx], tk[idx + nx]) * 0.5f * (bc_s + bt) * idy2;
                    } else ty[idx] = 0.0f;
                }
            }
        });
        double p_rz_a[HVS_CPU_THREADS];
        double *p_rz = p_rz_a;
        dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
            uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / HVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / HVS_CPU_THREADS);
            double lrz = 0.0;
            for (uint32_t j = j0; j < j1; j++) {
                size_t row = (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t idx = row + i;
                    if (bc[idx] > 0.5f) {
                        diag[idx] = 1.0f; invd[idx] = 1.0f; rhs[idx] = hi[idx];
                        h[idx] = hi[idx]; rv[idx] = 0.0f; zv[idx] = 0.0f; pv[idx] = 0.0f;
                        continue;
                    }
                    float tW = i > 0u ? tx[idx - 1u] : 0.0f;
                    float tE = i + 1u < nx ? tx[idx] : 0.0f;
                    float tS = j > 0u ? ty[idx - nx] : 0.0f;
                    float tN = j + 1u < ny ? ty[idx] : 0.0f;
                    float d = tW + tE + tS + tN + s_dt;
                    diag[idx] = d; invd[idx] = 1.0f / d;
                    float b = wi[idx] + s_dt * hi[idx];
                    if (i > 0u && bc[idx - 1u] > 0.5f) b += tW * hi[idx - 1u];
                    if (i + 1u < nx && bc[idx + 1u] > 0.5f) b += tE * hi[idx + 1u];
                    if (j > 0u && bc[idx - nx] > 0.5f) b += tS * hi[idx - nx];
                    if (j + 1u < ny && bc[idx + nx] > 0.5f) b += tN * hi[idx + nx];
                    rhs[idx] = b;
                    float ah = d * h[idx];
                    if (i > 0u && bc[idx - 1u] <= 0.5f) ah -= tW * h[idx - 1u];
                    if (i + 1u < nx && bc[idx + 1u] <= 0.5f) ah -= tE * h[idx + 1u];
                    if (j > 0u && bc[idx - nx] <= 0.5f) ah -= tS * h[idx - nx];
                    if (j + 1u < ny && bc[idx + nx] <= 0.5f) ah -= tN * h[idx + nx];
                    float rval = b - ah, zval = rval * invd[idx];
                    rv[idx] = rval; zv[idx] = zval; pv[idx] = zval;
                    lrz += (double)rval * (double)zval;
                }
            }
            p_rz[tid] = lrz;
        });
        double rz_old = 0.0;
        for (uint32_t t = 0u; t < HVS_CPU_THREADS; t++) rz_old += p_rz[t];

        for (uint32_t it = 0u; it < nit; it++) {
            double p_pap_a[HVS_CPU_THREADS];
            double *p_pap = p_pap_a;
            dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / HVS_CPU_THREADS);
                uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / HVS_CPU_THREADS);
                double lpap = 0.0;
                for (uint32_t j = j0; j < j1; j++) {
                    size_t row = (size_t)j * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        size_t idx = row + i;
                        if (bc[idx] > 0.5f) { ap[idx] = 0.0f; continue; }
                        float val = diag[idx] * pv[idx];
                        if (i > 0u && bc[idx - 1u] <= 0.5f) val -= tx[idx - 1u] * pv[idx - 1u];
                        if (i + 1u < nx && bc[idx + 1u] <= 0.5f) val -= tx[idx] * pv[idx + 1u];
                        if (j > 0u && bc[idx - nx] <= 0.5f) val -= ty[idx - nx] * pv[idx - nx];
                        if (j + 1u < ny && bc[idx + nx] <= 0.5f) val -= ty[idx] * pv[idx + nx];
                        ap[idx] = val;
                        lpap += (double)pv[idx] * (double)val;
                    }
                }
                p_pap[tid] = lpap;
            });
            double pap = 0.0;
            for (uint32_t t = 0u; t < HVS_CPU_THREADS; t++) pap += p_pap[t];
            if (pap <= 1.0e-36) break;
            float alpha = (float)(rz_old / pap), neg_alpha = -alpha;

            double p_rzn_a[HVS_CPU_THREADS];
            double *p_rzn = p_rzn_a;
            dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
                size_t s0 = (n * tid) / HVS_CPU_THREADS;
                size_t s1 = (n * (tid + 1u)) / HVS_CPU_THREADS;
                size_t len = s1 - s0;
                if (use_vdsp) {
                    vDSP_vsma(pv + s0, 1, &alpha, h + s0, 1, h + s0, 1, len);
                    vDSP_vsma(ap + s0, 1, &neg_alpha, rv + s0, 1, rv + s0, 1, len);
                    vDSP_vmul(rv + s0, 1, invd + s0, 1, zv + s0, 1, len);
                    float dot = 0.0f;
                    vDSP_dotpr(rv + s0, 1, zv + s0, 1, &dot, len);
                    p_rzn[tid] = (double)dot;
                } else {
                    double lrzn = 0.0;
                    for (size_t i = s0; i < s1; i++) {
                        h[i] += alpha * pv[i];
                        float rval = rv[i] - alpha * ap[i];
                        float zval = rval * invd[i];
                        rv[i] = rval; zv[i] = zval;
                        lrzn += (double)rval * (double)zval;
                    }
                    p_rzn[tid] = lrzn;
                }
            });
            double rz_new = 0.0;
            for (uint32_t t = 0u; t < HVS_CPU_THREADS; t++) rz_new += p_rzn[t];
            if (rz_old <= 1.0e-36) break;
            float beta = (float)(rz_new / rz_old);
            rz_old = rz_new;
            dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
                size_t s0 = (n * tid) / HVS_CPU_THREADS;
                size_t s1 = (n * (tid + 1u)) / HVS_CPU_THREADS;
                if (use_vdsp) {
                    vDSP_vsma(pv + s0, 1, &beta, zv + s0, 1, pv + s0, 1, s1 - s0);
                } else {
                    for (size_t i = s0; i < s1; i++) pv[i] = zv[i] + beta * pv[i];
                }
            });
        }
    }
}

static void hvs_runoff_base_cpu(hvs_state *s, int use_vforce)
{
    const uint32_t B = s->run_p.n_basins, Nt = s->run_p.n_steps;
    const float dt = s->run_p.dt_hr;
    const float *pr = (const float *)s->in0.contents;
    const float *tm = (const float *)s->in1.contents;
    const float *cfgi = (const float *)s->in2.contents;
    float *qo = (float *)s->b0.contents;
    float *ws = (float *)s->ws_base;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / HVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / HVS_CPU_THREADS);
        float *ebuf = ws + tid * s->ws_stride;
        if (use_vforce && b1 > b0) {
            int nb = (int)(b1 - b0);
            for (uint32_t b = b0; b < b1; b++) {
                float kr = cfgi[(size_t)b * 16u + 6u];
                ebuf[b - b0] = kr > 0.0f ? (-dt / kr) : 0.0f;
            }
            vvexpf(ebuf, ebuf, &nb);
        }
        for (uint32_t b = b0; b < b1; b++) {
            const float *cf = cfgi + (size_t)b * 16u;
            float cn = cf[0], ia_r = cf[1], t_sn = cf[2], t_ml = cf[3], ddf = cf[4];
            float swe = cf[5], kres = cf[6], stg = cf[9], mck = cf[10], mcx = cf[11];
            float qinit = cf[12], area = cf[13], cn_sc = cf[14] == 0.0f ? 254.0f : cf[14];
            float smax = cn >= 100.0f ? 0.0f : cn_sc * (100.0f / cn - 1.0f);
            float ia = ia_r * smax, asc = area > 0.0f ? area * (1000.0f / 3600.0f) : 1.0f;
            float exr = (use_vforce && kres > 0.0f) ? ebuf[b - b0] : (kres > 0.0f ? expf(-dt / kres) : 0.0f);
            float omr = 1.0f - exr;
            float c0 = 1.0f, c1 = 0.0f, c2 = 0.0f;
            if (mck > 0.0f) {
                float km = mck, xe = mcx;
                if (2.0f * km * xe > dt) xe = dt / (2.0f * km);
                if (2.0f * km * (1.0f - xe) < dt) km = dt / (2.0f * (1.0f - xe));
                float den = 2.0f * km * (1.0f - xe) + dt;
                c0 = fmaxf(0.0f, (dt - 2.0f * km * xe) / den);
                c1 = fmaxf(0.0f, (dt + 2.0f * km * xe) / den);
                c2 = fmaxf(0.0f, (2.0f * km * (1.0f - xe) - dt) / den);
                float cs = c0 + c1 + c2; c0 /= cs; c1 /= cs; c2 /= cs;
            }
            float pcum = 0.0f, qcp = 0.0f, ip = qinit, qp = qinit;
            const float *pb = pr + (size_t)b * Nt, *tb = tm + (size_t)b * Nt;
            float *qb = qo + (size_t)b * Nt;
            for (uint32_t t = 0u; t < Nt; t++) {
                float pt = pb[t], tt = tb[t], pl = 0.0f;
                if (tt <= t_sn) swe += pt; else pl = pt;
                float melt = 0.0f;
                if (ddf > 0.0f && tt > t_ml && swe > 0.0f) {
                    float mp = ddf * (tt - t_ml) * dt;
                    melt = mp < swe ? mp : swe; swe -= melt;
                }
                pcum += pl + melt;
                float qcum = smax <= 0.0f ? pcum : (pcum > ia ? ((pcum - ia) * ((pcum - ia) / (pcum - ia + smax))) : 0.0f);
                float dq = fmaxf(0.0f, qcum - qcp); qcp = qcum;
                float qres = dq / dt;
                if (kres > 0.0f) {
                    float sn = stg * exr + qres * kres * omr;
                    qres = fmaxf(0.0f, qres + (stg - sn) / dt);
                    stg = sn;
                }
                float iq = qres * asc;
                float qc = c0 * iq + c1 * ip + c2 * qp;
                ip = iq; qp = qc; qb[t] = qc;
            }
        }
    });
}

static void hvs_sediment_base_cpu(hvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->sed_p.nx, ny = s->sed_p.ny, nst = s->sed_p.n_steps;
    const size_t n = (size_t)nx * ny;
    const float dx = s->sed_p.dx, dy = s->sed_p.dy, dt = s->sed_p.dt;
    const float dtdx = dt / dx, dtdy = dt / dy, hd = s->sed_p.h_dry;
    const float om_por = 1.0f - s->sed_p.porosity, beta_s = s->sed_p.beta_slope;
    const float dec = expf(-s->sed_p.k_decay * dt);
    const float g = s->sed_p.gravity, sg = (s->sed_p.rho_s - s->sed_p.rho_w) / s->sed_p.rho_w;
    const float sh_den = sg * s->sed_p.d50;
    const float mpm_sc = s->sed_p.mpm_coeff * sqrtf(g * sg * s->sed_p.d50) * s->sed_p.d50;
    const float n2 = s->sed_p.manning_n * s->sed_p.manning_n, thc = s->sed_p.theta_crit;
    const float *hi = (const float *)s->in0.contents;
    const float *ui = (const float *)s->in1.contents;
    const float *vi = (const float *)s->in2.contents;
    float *ws = (float *)s->ws_base;
    float *dxx = ws, *dyy = dxx + n, *dxy = dyy + n, *qbx = dxy + n, *qby = qbx + n, *qbm = qby + n;
    float *c0 = qbm + n, *z0 = c0 + n, *c1 = z0 + n, *z1 = c1 + n, *c2 = z1 + n, *z2 = c2 + n;
    memcpy(c0, s->in3.contents, n * 4u);
    memcpy(z0, s->in4.contents, n * 4u);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
        size_t s0 = (n * tid) / HVS_CPU_THREADS, s1 = (n * (tid + 1u)) / HVS_CPU_THREADS;
        for (size_t i = s0; i < s1; i++) {
            float hv = hi[i], uv = ui[i], vv = vi[i], sp = hypotf(uv, vv);
            float dl = s->sed_p.d_long + s->sed_p.alpha_l * sp;
            float dt_d = s->sed_p.d_trans + s->sed_p.alpha_t * sp;
            if (sp > 1.0e-12f) {
                float ex = uv / sp, ey = vv / sp;
                dxx[i] = dl * ex * ex + dt_d * ey * ey;
                dyy[i] = dl * ey * ey + dt_d * ex * ex;
                dxy[i] = (dl - dt_d) * ex * ey;
            } else { dxx[i] = dl; dyy[i] = dt_d; dxy[i] = 0.0f; }
            float qm = 0.0f, qx = 0.0f, qy = 0.0f;
            if (hv > hd && sp > 1.0e-12f && n2 > 0.0f && mpm_sc > 0.0f) {
                float ths = (n2 * sp * sp) / (sh_den * cbrtf(hv));
                if (ths > thc) {
                    float ex = ths - thc;
                    qm = mpm_sc * ex * sqrtf(ex);
                    qx = qm * (uv / sp); qy = qm * (vv / sp);
                }
            }
            qbm[i] = qm; qbx[i] = qx; qby[i] = qy;
        }
    });

    for (uint32_t step = 0u; step < nst; step++) {
        for (int stg = 0; stg < 2; stg++) {
            const float *cs = (stg == 0) ? c0 : c1, *zs = (stg == 0) ? z0 : z1;
            float *cd = (stg == 0) ? c1 : c2, *zd = (stg == 0) ? z1 : z2;
            dispatch_apply(HVS_CPU_THREADS, dq, ^(size_t tid) {
                uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / HVS_CPU_THREADS);
                uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / HVS_CPU_THREADS);
                for (uint32_t j = j0; j < j1; j++) {
                    uint32_t jm = j > 0u ? j - 1u : ny - 1u;
                    uint32_t jm2 = jm > 0u ? jm - 1u : ny - 1u;
                    uint32_t jp = j + 1u < ny ? j + 1u : 0u;
                    uint32_t jp2 = jp + 1u < ny ? jp + 1u : 0u;
                    size_t row = (size_t)j * nx, rB = (size_t)jm * nx, rB2 = (size_t)jm2 * nx;
                    size_t rT = (size_t)jp * nx, rT2 = (size_t)jp2 * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        uint32_t im = i > 0u ? i - 1u : nx - 1u;
                        uint32_t im2 = im > 0u ? im - 1u : nx - 1u;
                        uint32_t ip = i + 1u < nx ? i + 1u : 0u;
                        uint32_t ip2 = ip + 1u < nx ? ip + 1u : 0u;
                        size_t idx = row + i, iL = row + im, iR = row + ip;
                        size_t iB = rB + i, iT = rT + i;
                        float hC = hi[idx], uC = ui[idx], vC = vi[idx], cC = cs[idx], zC = zs[idx];
                        float fCL, fCR, gCB, gCT;
                        {
                            float qx = 0.5f * (hi[iL] * ui[iL] + hC * uC);
                            float cf = qx >= 0.0f ? (cs[iL] + 0.5f * hvs_minmod(cs[iL] - cs[row + im2], cC - cs[iL]))
                                                  : (cC - 0.5f * hvs_minmod(cC - cs[iL], cs[iR] - cC));
                            float dcdy = (cs[rT + i] + cs[rT + im] - cs[rB + i] - cs[rB + im]) / (4.0f * dy);
                            fCL = qx * cf - 0.5f * (hi[iL] + hC) * (0.5f * (dxx[iL] + dxx[idx]) * ((cC - cs[iL]) / dx) + 0.5f * (dxy[iL] + dxy[idx]) * dcdy);
                        }
                        {
                            float qx = 0.5f * (hC * uC + hi[iR] * ui[iR]);
                            float cf = qx >= 0.0f ? (cC + 0.5f * hvs_minmod(cC - cs[iL], cs[iR] - cC))
                                                  : (cs[iR] - 0.5f * hvs_minmod(cs[iR] - cC, cs[row + ip2] - cs[iR]));
                            float dcdy = (cs[rT + ip] + cs[rT + i] - cs[rB + ip] - cs[rB + i]) / (4.0f * dy);
                            fCR = qx * cf - 0.5f * (hC + hi[iR]) * (0.5f * (dxx[idx] + dxx[iR]) * ((cs[iR] - cC) / dx) + 0.5f * (dxy[idx] + dxy[iR]) * dcdy);
                        }
                        {
                            float qy = 0.5f * (hi[iB] * vi[iB] + hC * vC);
                            float cf = qy >= 0.0f ? (cs[iB] + 0.5f * hvs_minmod(cs[iB] - cs[rB2 + i], cC - cs[iB]))
                                                  : (cC - 0.5f * hvs_minmod(cC - cs[iB], cs[iT] - cC));
                            float dcdx = (cs[row + ip] + cs[rB + ip] - cs[row + im] - cs[rB + im]) / (4.0f * dx);
                            gCB = qy * cf - 0.5f * (hi[iB] + hC) * (0.5f * (dyy[iB] + dyy[idx]) * ((cC - cs[iB]) / dy) + 0.5f * (dxy[iB] + dxy[idx]) * dcdx);
                        }
                        {
                            float qy = 0.5f * (hC * vC + hi[iT] * vi[iT]);
                            float cf = qy >= 0.0f ? (cC + 0.5f * hvs_minmod(cC - cs[iB], cs[iT] - cC))
                                                  : (cs[iT] - 0.5f * hvs_minmod(cs[iT] - cC, cs[rT2 + i] - cs[iT]));
                            float dcdx = (cs[rT + ip] + cs[row + ip] - cs[rT + im] - cs[row + im]) / (4.0f * dx);
                            gCT = qy * cf - 0.5f * (hC + hi[iT]) * (0.5f * (dyy[idx] + dyy[iT]) * ((cs[iT] - cC) / dy) + 0.5f * (dxy[idx] + dxy[iT]) * dcdx);
                        }
                        float fBL = (0.5f * (ui[iL] + uC) >= 0.0f ? qbx[iL] : qbx[idx]) - beta_s * 0.5f * (qbm[iL] + qbm[idx]) * ((zC - zs[iL]) / dx);
                        float fBR = (0.5f * (uC + ui[iR]) >= 0.0f ? qbx[idx] : qbx[iR]) - beta_s * 0.5f * (qbm[idx] + qbm[iR]) * ((zs[iR] - zC) / dx);
                        float gBB = (0.5f * (vi[iB] + vC) >= 0.0f ? qby[iB] : qby[idx]) - beta_s * 0.5f * (qbm[iB] + qbm[idx]) * ((zC - zs[iB]) / dy);
                        float gBT = (0.5f * (vC + vi[iT]) >= 0.0f ? qby[idx] : qby[iT]) - beta_s * 0.5f * (qbm[idx] + qbm[iT]) * ((zs[iT] - zC) / dy);
                        cd[idx] = (hC * cC - dtdx * (fCR - fCL) - dtdy * (gCT - gCB)) / hC;
                        zd[idx] = zC - (dtdx / om_por) * (fBR - fBL) - (dtdy / om_por) * (gBT - gBB);
                    }
                    if (stg == 1) {
                        if (use_vdsp) {
                            float hdec = 0.5f * dec, half = 0.5f;
                            vDSP_vadd(c0 + row, 1, cd + row, 1, cd + row, 1, nx);
                            vDSP_vsmul(cd + row, 1, &hdec, cd + row, 1, nx);
                            vDSP_vadd(z0 + row, 1, zd + row, 1, zd + row, 1, nx);
                            vDSP_vsmul(zd + row, 1, &half, zd + row, 1, nx);
                        } else {
                            for (uint32_t i = 0u; i < nx; i++) {
                                size_t idx = row + i;
                                cd[idx] = 0.5f * (c0[idx] + cd[idx]) * dec;
                                zd[idx] = 0.5f * (z0[idx] + zd[idx]);
                            }
                        }
                    }
                }
            });
        }
        float *tc = c0; c0 = c2; c2 = tc;
        float *tz = z0; z0 = z2; z2 = tz;
    }
    memcpy(s->b0.contents, c0, n * 4u);
    memcpy(s->b1.contents, z0, n * 4u);
}

// ---------------------------------------------------------------------------
// Standalone Apple MPSGraph GPU Baselines (exL1 / exL0 / L1 / L0 + .ev)
// Single MPSCommandBuffer, zero mid-step CPU synchronization, exact physics!
// ---------------------------------------------------------------------------

static MPSGraphTensor *hvs_mps_c(MPSGraph *g, float v)
{
    return [g constantWithScalar:(double)v dataType:MPSDataTypeFloat32];
}

// Circular shift along axis (0 or 1) for 2D tensor of length dim:
// shift = +1 puts element (i - 1) mod dim at i (left/bottom neighbor)
// shift = -1 puts element (i + 1) mod dim at i (right/top neighbor)
static MPSGraphTensor *hvs_mps_roll2d(MPSGraph *g, MPSGraphTensor *x,
                                      NSInteger axis, NSInteger shift,
                                      NSInteger dim)
{
    if (shift == 1) {
        MPSGraphTensor *a = [g sliceTensor:x dimension:axis start:dim - 1 length:1 name:nil];
        MPSGraphTensor *b = [g sliceTensor:x dimension:axis start:0 length:dim - 1 name:nil];
        return [g concatTensors:@[a, b] dimension:axis name:nil];
    }
    if (shift == -1) {
        MPSGraphTensor *a = [g sliceTensor:x dimension:axis start:1 length:dim - 1 name:nil];
        MPSGraphTensor *b = [g sliceTensor:x dimension:axis start:0 length:1 name:nil];
        return [g concatTensors:@[a, b] dimension:axis name:nil];
    }
    if (shift == 2) {
        MPSGraphTensor *a = [g sliceTensor:x dimension:axis start:dim - 2 length:2 name:nil];
        MPSGraphTensor *b = [g sliceTensor:x dimension:axis start:0 length:dim - 2 name:nil];
        return [g concatTensors:@[a, b] dimension:axis name:nil];
    }
    MPSGraphTensor *a = [g sliceTensor:x dimension:axis start:2 length:dim - 2 name:nil];
    MPSGraphTensor *b = [g sliceTensor:x dimension:axis start:0 length:2 name:nil];
    return [g concatTensors:@[a, b] dimension:axis name:nil];
}

static MPSGraphTensor *hvs_mps_minmod(MPSGraph *g, MPSGraphTensor *a,
                                      MPSGraphTensor *b)
{
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f);
    MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    MPSGraphTensor *same = [g greaterThanWithPrimaryTensor:prod secondaryTensor:z0 name:nil];
    MPSGraphTensor *aa = [g absoluteWithTensor:a name:nil];
    MPSGraphTensor *ab = [g absoluteWithTensor:b name:nil];
    MPSGraphTensor *pick_a = [g lessThanWithPrimaryTensor:aa secondaryTensor:ab name:nil];
    MPSGraphTensor *sm = [g selectWithPredicateTensor:pick_a truePredicateTensor:a falsePredicateTensor:b name:nil];
    return [g selectWithPredicateTensor:same truePredicateTensor:sm falsePredicateTensor:z0 name:nil];
}

static void hvs_mps_swe_flux1d(MPSGraph *g, MPSGraphTensor *hL,
                               MPSGraphTensor *uL, MPSGraphTensor *vL,
                               MPSGraphTensor *hR, MPSGraphTensor *uR,
                               MPSGraphTensor *vR, float gv,
                               MPSGraphTensor **fh_out, MPSGraphTensor **fq_out,
                               MPSGraphTensor **ft_out)
{
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c_g = hvs_mps_c(g, gv);
    MPSGraphTensor *c_half = hvs_mps_c(g, 0.5f), *c_qtr = hvs_mps_c(g, 0.25f);
    MPSGraphTensor *c_two = hvs_mps_c(g, 2.0f), *c_hg = hvs_mps_c(g, 0.5f * gv);
    MPSGraphTensor *c_eps = hvs_mps_c(g, 1.0e-20f);

    MPSGraphTensor *hLp = [g maximumWithPrimaryTensor:hL secondaryTensor:z0 name:nil];
    MPSGraphTensor *hRp = [g maximumWithPrimaryTensor:hR secondaryTensor:z0 name:nil];
    MPSGraphTensor *cL = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:hLp name:nil] name:nil];
    MPSGraphTensor *cR = [g squareRootWithTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:hRp name:nil] name:nil];
    MPSGraphTensor *qL = [g multiplicationWithPrimaryTensor:hLp secondaryTensor:uL name:nil];
    MPSGraphTensor *qR = [g multiplicationWithPrimaryTensor:hRp secondaryTensor:uR name:nil];
    MPSGraphTensor *fl = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qL secondaryTensor:uL name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hLp name:nil] name:nil] name:nil];
    MPSGraphTensor *fr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qR secondaryTensor:uR name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hRp name:nil] name:nil] name:nil];

    MPSGraphTensor *us = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:uL secondaryTensor:uR name:nil] name:nil]
                                      secondaryTensor:[g subtractionWithPrimaryTensor:cL secondaryTensor:cR name:nil] name:nil];
    MPSGraphTensor *cs = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:cL secondaryTensor:cR name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_qtr secondaryTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:uR name:nil] name:nil] name:nil];
    MPSGraphTensor *sL_w = [g minimumWithPrimaryTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:cL name:nil]
                                       secondaryTensor:[g subtractionWithPrimaryTensor:us secondaryTensor:cs name:nil] name:nil];
    MPSGraphTensor *sR_w = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:uR secondaryTensor:cR name:nil]
                                       secondaryTensor:[g additionWithPrimaryTensor:us secondaryTensor:cs name:nil] name:nil];

    MPSGraphTensor *dryL = [g lessThanOrEqualToWithPrimaryTensor:hL secondaryTensor:z0 name:nil];
    MPSGraphTensor *dryR = [g lessThanOrEqualToWithPrimaryTensor:hR secondaryTensor:z0 name:nil];
    MPSGraphTensor *sL = [g selectWithPredicateTensor:dryL
                                  truePredicateTensor:[g subtractionWithPrimaryTensor:uR secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:cR name:nil] name:nil]
                                 falsePredicateTensor:[g selectWithPredicateTensor:dryR truePredicateTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:cL name:nil] falsePredicateTensor:sL_w name:nil] name:nil];
    MPSGraphTensor *sR = [g selectWithPredicateTensor:dryL
                                  truePredicateTensor:[g additionWithPrimaryTensor:uR secondaryTensor:cR name:nil]
                                 falsePredicateTensor:[g selectWithPredicateTensor:dryR truePredicateTensor:[g additionWithPrimaryTensor:uL secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:cL name:nil] name:nil] falsePredicateTensor:sR_w name:nil] name:nil];

    MPSGraphTensor *ds = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:sR secondaryTensor:sL name:nil] secondaryTensor:c_eps name:nil];
    MPSGraphTensor *sLsR = [g multiplicationWithPrimaryTensor:sL secondaryTensor:sR name:nil];
    MPSGraphTensor *fh_m = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:qL name:nil]
                                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:qR name:nil] name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sLsR secondaryTensor:[g subtractionWithPrimaryTensor:hRp secondaryTensor:hLp name:nil] name:nil] name:nil]
                                        secondaryTensor:ds name:nil];
    MPSGraphTensor *fq_m = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:fl name:nil]
                                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:fr name:nil] name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sLsR secondaryTensor:[g subtractionWithPrimaryTensor:qR secondaryTensor:qL name:nil] name:nil] name:nil]
                                        secondaryTensor:ds name:nil];
    MPSGraphTensor *pL = [g greaterThanOrEqualToWithPrimaryTensor:sL secondaryTensor:z0 name:nil];
    MPSGraphTensor *pR = [g lessThanOrEqualToWithPrimaryTensor:sR secondaryTensor:z0 name:nil];
    MPSGraphTensor *fh = [g selectWithPredicateTensor:pL truePredicateTensor:qL
                                 falsePredicateTensor:[g selectWithPredicateTensor:pR truePredicateTensor:qR falsePredicateTensor:fh_m name:nil] name:nil];
    MPSGraphTensor *fq = [g selectWithPredicateTensor:pL truePredicateTensor:fl
                                 falsePredicateTensor:[g selectWithPredicateTensor:pR truePredicateTensor:fr falsePredicateTensor:fq_m name:nil] name:nil];
    MPSGraphTensor *both_dry = [g logicalANDWithPrimaryTensor:dryL secondaryTensor:dryR name:nil];
    fh = [g selectWithPredicateTensor:both_dry truePredicateTensor:z0 falsePredicateTensor:fh name:nil];
    fq = [g selectWithPredicateTensor:both_dry truePredicateTensor:z0 falsePredicateTensor:fq name:nil];
    MPSGraphTensor *fpos = [g greaterThanOrEqualToWithPrimaryTensor:fh secondaryTensor:z0 name:nil];
    MPSGraphTensor *ft = [g multiplicationWithPrimaryTensor:fh secondaryTensor:[g selectWithPredicateTensor:fpos truePredicateTensor:vL falsePredicateTensor:vR name:nil] name:nil];
    *fh_out = fh; *fq_out = fq; *ft_out = ft;
}

static void hvs_mps_swe_euler_stage(MPSGraph *g, MPSGraphTensor *h,
                                    MPSGraphTensor *qx, MPSGraphTensor *qy,
                                    MPSGraphTensor *zb,
                                    const bm_hydro_swe2d_params *pm,
                                    MPSGraphTensor **hn_o,
                                    MPSGraphTensor **qxn_o,
                                    MPSGraphTensor **qyn_o)
{
    NSInteger nx = (NSInteger)pm->nx, ny = (NSInteger)pm->ny;
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c_hd = hvs_mps_c(g, pm->h_dry);
    MPSGraphTensor *c_dtdx = hvs_mps_c(g, pm->dt / pm->dx);
    MPSGraphTensor *c_dtdy = hvs_mps_c(g, pm->dt / pm->dy);
    MPSGraphTensor *c_hg = hvs_mps_c(g, 0.5f * pm->gravity);
    MPSGraphTensor *c_dtr = hvs_mps_c(g, pm->dt * pm->rain_const);
    MPSGraphTensor *wet = [g greaterThanWithPrimaryTensor:h secondaryTensor:c_hd name:nil];
    MPSGraphTensor *hsafe = [g maximumWithPrimaryTensor:h secondaryTensor:c_hd name:nil];
    MPSGraphTensor *u = [g selectWithPredicateTensor:wet truePredicateTensor:[g divisionWithPrimaryTensor:qx secondaryTensor:hsafe name:nil] falsePredicateTensor:z0 name:nil];
    MPSGraphTensor *v = [g selectWithPredicateTensor:wet truePredicateTensor:[g divisionWithPrimaryTensor:qy secondaryTensor:hsafe name:nil] falsePredicateTensor:z0 name:nil];

    // Right face (i + 1/2): center (h, u, v, zb) vs shifted -1 along axis 1 (x)
    MPSGraphTensor *hR = hvs_mps_roll2d(g, h, 1, -1, nx);
    MPSGraphTensor *uR = hvs_mps_roll2d(g, u, 1, -1, nx);
    MPSGraphTensor *vR = hvs_mps_roll2d(g, v, 1, -1, nx);
    MPSGraphTensor *zR = hvs_mps_roll2d(g, zb, 1, -1, nx);
    MPSGraphTensor *zxp = [g maximumWithPrimaryTensor:zb secondaryTensor:zR name:nil];
    MPSGraphTensor *hCxp = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:h secondaryTensor:zb name:nil] secondaryTensor:zxp name:nil] name:nil];
    MPSGraphTensor *hRxp = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hR secondaryTensor:zR name:nil] secondaryTensor:zxp name:nil] name:nil];
    MPSGraphTensor *fRh, *fRq, *fRt;
    hvs_mps_swe_flux1d(g, hCxp, u, v, hRxp, uR, vR, pm->gravity, &fRh, &fRq, &fRt);
    // Left face (i - 1/2) is literally Right face shifted +1 along axis 1!
    MPSGraphTensor *fLh = hvs_mps_roll2d(g, fRh, 1, 1, nx);
    MPSGraphTensor *fLq = hvs_mps_roll2d(g, fRq, 1, 1, nx);
    MPSGraphTensor *fLt = hvs_mps_roll2d(g, fRt, 1, 1, nx);
    MPSGraphTensor *hCxm = hvs_mps_roll2d(g, hRxp, 1, 1, nx);

    // Top face (j + 1/2): shift -1 along axis 0 (y), swap u <-> v
    MPSGraphTensor *hT = hvs_mps_roll2d(g, h, 0, -1, ny);
    MPSGraphTensor *uT = hvs_mps_roll2d(g, u, 0, -1, ny);
    MPSGraphTensor *vT = hvs_mps_roll2d(g, v, 0, -1, ny);
    MPSGraphTensor *zT = hvs_mps_roll2d(g, zb, 0, -1, ny);
    MPSGraphTensor *zyp = [g maximumWithPrimaryTensor:zb secondaryTensor:zT name:nil];
    MPSGraphTensor *hCyp = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:h secondaryTensor:zb name:nil] secondaryTensor:zyp name:nil] name:nil];
    MPSGraphTensor *hTyp = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hT secondaryTensor:zT name:nil] secondaryTensor:zyp name:nil] name:nil];
    MPSGraphTensor *gTh, *gTq, *gTt;
    hvs_mps_swe_flux1d(g, hCyp, v, u, hTyp, vT, uT, pm->gravity, &gTh, &gTq, &gTt);
    MPSGraphTensor *gBh = hvs_mps_roll2d(g, gTh, 0, 1, ny);
    MPSGraphTensor *gBq = hvs_mps_roll2d(g, gTq, 0, 1, ny);
    MPSGraphTensor *gBt = hvs_mps_roll2d(g, gTt, 0, 1, ny);
    MPSGraphTensor *hCym = hvs_mps_roll2d(g, hTyp, 0, 1, ny);

    MPSGraphTensor *hn = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:h
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:fRh secondaryTensor:fLh name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdy secondaryTensor:[g subtractionWithPrimaryTensor:gTh secondaryTensor:gBh name:nil] name:nil] name:nil]
        secondaryTensor:c_dtr name:nil];
    MPSGraphTensor *pRx = [g subtractionWithPrimaryTensor:fRq secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hCxp name:nil] name:nil] name:nil];
    MPSGraphTensor *pLx = [g subtractionWithPrimaryTensor:fLq secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hCxm name:nil] name:nil] name:nil];
    MPSGraphTensor *qxn = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:qx
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:pRx secondaryTensor:pLx name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdy secondaryTensor:[g subtractionWithPrimaryTensor:gTt secondaryTensor:gBt name:nil] name:nil] name:nil];
    MPSGraphTensor *pTy = [g subtractionWithPrimaryTensor:gTq secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hCyp name:nil] name:nil] name:nil];
    MPSGraphTensor *pBy = [g subtractionWithPrimaryTensor:gBq secondaryTensor:[g multiplicationWithPrimaryTensor:c_hg secondaryTensor:[g squareWithTensor:hCym name:nil] name:nil] name:nil];
    MPSGraphTensor *qyn = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:qy
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdy secondaryTensor:[g subtractionWithPrimaryTensor:pTy secondaryTensor:pBy name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:fRt secondaryTensor:fLt name:nil] name:nil] name:nil];

    MPSGraphTensor *pos = [g greaterThanWithPrimaryTensor:hn secondaryTensor:z0 name:nil];
    *hn_o = [g selectWithPredicateTensor:pos truePredicateTensor:hn falsePredicateTensor:z0 name:nil];
    *qxn_o = [g selectWithPredicateTensor:pos truePredicateTensor:qxn falsePredicateTensor:z0 name:nil];
    *qyn_o = [g selectWithPredicateTensor:pos truePredicateTensor:qyn falsePredicateTensor:z0 name:nil];
}

static int hvs_build_mps_swe2d(hvs_state *s)
{
    NSArray<NSNumber *> *shp = @[@(s->swe_p.ny), @(s->swe_p.nx)];
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *th = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"h"];
    MPSGraphTensor *tqx = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"qx"];
    MPSGraphTensor *tqy = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"qy"];
    MPSGraphTensor *tzb = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"zb"];

    MPSGraphTensor *h1, *qx1, *qy1, *h2, *qx2, *qy2;
    hvs_mps_swe_euler_stage(g, th, tqx, tqy, tzb, &s->swe_p, &h1, &qx1, &qy1);
    hvs_mps_swe_euler_stage(g, h1, qx1, qy1, tzb, &s->swe_p, &h2, &qx2, &qy2);

    MPSGraphTensor *half = hvs_mps_c(g, 0.5f), *z0 = hvs_mps_c(g, 0.0f);
    MPSGraphTensor *c_hd = hvs_mps_c(g, s->swe_p.h_dry);
    MPSGraphTensor *hn = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:th secondaryTensor:h2 name:nil] name:nil];
    MPSGraphTensor *qxn = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:tqx secondaryTensor:qx2 name:nil] name:nil];
    MPSGraphTensor *qyn = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:tqy secondaryTensor:qy2 name:nil] name:nil];
    MPSGraphTensor *wet = [g greaterThanWithPrimaryTensor:hn secondaryTensor:c_hd name:nil];
    float cf = s->swe_p.dt * s->swe_p.gravity * s->swe_p.manning_const * s->swe_p.manning_const;
    if (cf > 0.0f) {
        MPSGraphTensor *hs = [g maximumWithPrimaryTensor:hn secondaryTensor:c_hd name:nil];
        MPSGraphTensor *sp = [g divisionWithPrimaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:qxn name:nil] secondaryTensor:[g squareWithTensor:qyn name:nil] name:nil] name:nil] secondaryTensor:hs name:nil];
        MPSGraphTensor *h43 = [g powerWithPrimaryTensor:hs secondaryTensor:hvs_mps_c(g, 4.0f / 3.0f) name:nil];
        MPSGraphTensor *dn = [g additionWithPrimaryTensor:hvs_mps_c(g, 1.0f) secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hvs_mps_c(g, cf) secondaryTensor:sp name:nil] secondaryTensor:h43 name:nil] name:nil];
        qxn = [g selectWithPredicateTensor:wet truePredicateTensor:[g divisionWithPrimaryTensor:qxn secondaryTensor:dn name:nil] falsePredicateTensor:z0 name:nil];
        qyn = [g selectWithPredicateTensor:wet truePredicateTensor:[g divisionWithPrimaryTensor:qyn secondaryTensor:dn name:nil] falsePredicateTensor:z0 name:nil];
    } else {
        qxn = [g selectWithPredicateTensor:wet truePredicateTensor:qxn falsePredicateTensor:z0 name:nil];
        qyn = [g selectWithPredicateTensor:wet truePredicateTensor:qyn falsePredicateTensor:z0 name:nil];
    }

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:shp dataType:MPSDataTypeFloat32];
    if (!hvs_bundle_compile(&s->m0, g, @[th, tqx, tqy, tzb], @[st, st, st, st], @[hn, qxn, qyn])) return 0;

    size_t n = (size_t)s->swe_p.nx * s->swe_p.ny;
    s->tmp0 = hvs_alloc_shared(n * 4u); s->tmp1 = hvs_alloc_shared(n * 4u); s->tmp2 = hvs_alloc_shared(n * 4u);
    s->tmp3 = hvs_alloc_shared(n * 4u); s->tmp4 = hvs_alloc_shared(n * 4u); s->tmp5 = hvs_alloc_shared(n * 4u);
    if (!s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3||!s->tmp4||!s->tmp5) return 0;

    MPSGraphTensorData *d_in0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_in1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_in2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zb  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t0  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t1  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t2  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t3  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t4  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp4 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t5  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp5 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_b0  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_b1  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_b2  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:shp dataType:MPSDataTypeFloat32];

    hvs_args_build(&s->m0, @[d_in0, d_in1, d_in2, d_zb], @[d_t0, d_t1, d_t2], &s->a0); // step 0: in -> A
    hvs_args_build(&s->m0, @[d_t0, d_t1, d_t2, d_zb], @[d_t3, d_t4, d_t5], &s->a1);    // A -> B
    hvs_args_build(&s->m0, @[d_t3, d_t4, d_t5, d_zb], @[d_t0, d_t1, d_t2], &s->a2);    // B -> A
    hvs_args_build(&s->m0, @[d_t0, d_t1, d_t2, d_zb], @[d_b0, d_b1, d_b2], &s->a3);    // A -> out
    hvs_args_build(&s->m0, @[d_t3, d_t4, d_t5, d_zb], @[d_b0, d_b1, d_b2], &s->a4);    // B -> out
    hvs_args_build(&s->m0, @[d_in0, d_in1, d_in2, d_zb], @[d_b0, d_b1, d_b2], &s->a5); // 1-step in -> out
    return 1;
}

static bm_status hvs_run_mps_swe2d(hvs_state *s, hvs_cand cand)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_hvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    uint32_t nst = s->swe_p.n_steps;
    if (nst == 1u) {
        hvs_encode_mps_step(mcb, &s->m0, &s->a5, cand);
    } else {
        hvs_encode_mps_step(mcb, &s->m0, &s->a0, cand);
        int cur = 0; // 0 = A (tmp0..2), 1 = B (tmp3..5)
        for (uint32_t st = 1u; st + 1u < nst; st++) {
            hvs_encode_mps_step(mcb, &s->m0, cur == 0 ? &s->a1 : &s->a2, cand);
            cur ^= 1;
        }
        hvs_encode_mps_step(mcb, &s->m0, cur == 0 ? &s->a3 : &s->a4, cand);
    }
    return hvs_wait_mps_cb(mcb);
}

static void hvs_mps_sv_flux(MPSGraph *g, MPSGraphTensor *yL, MPSGraphTensor *uL,
                            MPSGraphTensor *yR, MPSGraphTensor *uR,
                            MPSGraphTensor *bw, MPSGraphTensor *ms, float gv,
                            MPSGraphTensor **fa_o, MPSGraphTensor **fq_o)
{
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c_g = hvs_mps_c(g, gv);
    MPSGraphTensor *c_half = hvs_mps_c(g, 0.5f), *c_qtr = hvs_mps_c(g, 0.25f);
    MPSGraphTensor *c_two = hvs_mps_c(g, 2.0f), *c_third = hvs_mps_c(g, 1.0f / 3.0f);
    MPSGraphTensor *c_eps = hvs_mps_c(g, 1.0e-20f);

    MPSGraphTensor *yLp = [g maximumWithPrimaryTensor:yL secondaryTensor:z0 name:nil];
    MPSGraphTensor *yRp = [g maximumWithPrimaryTensor:yR secondaryTensor:z0 name:nil];
    MPSGraphTensor *aL = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yLp name:nil] name:nil] secondaryTensor:yLp name:nil];
    MPSGraphTensor *aR = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yRp name:nil] name:nil] secondaryTensor:yRp name:nil];
    MPSGraphTensor *qL = [g multiplicationWithPrimaryTensor:aL secondaryTensor:uL name:nil];
    MPSGraphTensor *qR = [g multiplicationWithPrimaryTensor:aR secondaryTensor:uR name:nil];
    MPSGraphTensor *twL = [g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yLp name:nil] name:nil] name:nil];
    MPSGraphTensor *twR = [g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yRp name:nil] name:nil] name:nil];
    MPSGraphTensor *cL = [g squareRootWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:aL name:nil] secondaryTensor:twL name:nil] name:nil];
    MPSGraphTensor *cR = [g squareRootWithTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:aR name:nil] secondaryTensor:twR name:nil] name:nil];
    MPSGraphTensor *iL = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:[g squareWithTensor:yLp name:nil] name:nil]
                                            secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:bw name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_third secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yLp name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *iR = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_g secondaryTensor:[g squareWithTensor:yRp name:nil] name:nil]
                                            secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:bw name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_third secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:yRp name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fl = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qL secondaryTensor:uL name:nil] secondaryTensor:iL name:nil];
    MPSGraphTensor *fr = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qR secondaryTensor:uR name:nil] secondaryTensor:iR name:nil];

    MPSGraphTensor *us = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:uL secondaryTensor:uR name:nil] name:nil]
                                      secondaryTensor:[g subtractionWithPrimaryTensor:cL secondaryTensor:cR name:nil] name:nil];
    MPSGraphTensor *cs = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:cL secondaryTensor:cR name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_qtr secondaryTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:uR name:nil] name:nil] name:nil];
    MPSGraphTensor *sL = [g minimumWithPrimaryTensor:[g subtractionWithPrimaryTensor:uL secondaryTensor:cL name:nil]
                                     secondaryTensor:[g subtractionWithPrimaryTensor:us secondaryTensor:cs name:nil] name:nil];
    MPSGraphTensor *sR = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:uR secondaryTensor:cR name:nil]
                                     secondaryTensor:[g additionWithPrimaryTensor:us secondaryTensor:cs name:nil] name:nil];
    MPSGraphTensor *ds = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:sR secondaryTensor:sL name:nil] secondaryTensor:c_eps name:nil];
    MPSGraphTensor *sLsR = [g multiplicationWithPrimaryTensor:sL secondaryTensor:sR name:nil];
    MPSGraphTensor *fa_m = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:qL name:nil]
                                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:qR name:nil] name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sLsR secondaryTensor:[g subtractionWithPrimaryTensor:aR secondaryTensor:aL name:nil] name:nil] name:nil]
                                        secondaryTensor:ds name:nil];
    MPSGraphTensor *fq_m = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sR secondaryTensor:fl name:nil]
                                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sL secondaryTensor:fr name:nil] name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sLsR secondaryTensor:[g subtractionWithPrimaryTensor:qR secondaryTensor:qL name:nil] name:nil] name:nil]
                                        secondaryTensor:ds name:nil];
    MPSGraphTensor *pL = [g greaterThanOrEqualToWithPrimaryTensor:sL secondaryTensor:z0 name:nil];
    MPSGraphTensor *pR = [g lessThanOrEqualToWithPrimaryTensor:sR secondaryTensor:z0 name:nil];
    *fa_o = [g selectWithPredicateTensor:pL truePredicateTensor:qL falsePredicateTensor:[g selectWithPredicateTensor:pR truePredicateTensor:qR falsePredicateTensor:fa_m name:nil] name:nil];
    *fq_o = [g selectWithPredicateTensor:pL truePredicateTensor:fl falsePredicateTensor:[g selectWithPredicateTensor:pR truePredicateTensor:fr falsePredicateTensor:fq_m name:nil] name:nil];
}

static int hvs_build_mps_sv(hvs_state *s)
{
    NSInteger R = (NSInteger)s->sv_p.n_reaches, N = (NSInteger)s->sv_p.n_cells;
    NSArray<NSNumber *> *shp = @[@(R), @(N)];
    NSArray<NSNumber *> *shp_c = @[@(R), @(8)];
    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:shp dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *stc = [[MPSGraphShapedType alloc] initWithShape:shp_c dataType:MPSDataTypeFloat32];

    // m0: 1 step (y, q, cfg) -> (y_next, q_next) directly!
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *ty = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"y"];
    MPSGraphTensor *tq = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *tc = [g placeholderWithShape:shp_c dataType:MPSDataTypeFloat32 name:@"cfg"];

    MPSGraphTensor *bw = [g sliceTensor:tc dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *ms = [g sliceTensor:tc dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *s0 = [g sliceTensor:tc dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *nm = [g sliceTensor:tc dimension:1 start:3 length:1 name:nil];
    MPSGraphTensor *qup = [g sliceTensor:tc dimension:1 start:4 length:1 name:nil];

    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c_one = hvs_mps_c(g, 1.0f);
    MPSGraphTensor *c_two = hvs_mps_c(g, 2.0f), *c_four = hvs_mps_c(g, 4.0f);
    MPSGraphTensor *c_half = hvs_mps_c(g, 0.5f), *c_yd = hvs_mps_c(g, s->sv_p.y_dry);
    MPSGraphTensor *c_dtdx = hvs_mps_c(g, s->sv_p.dt / s->sv_p.dx);
    MPSGraphTensor *c_dtg = hvs_mps_c(g, s->sv_p.dt * s->sv_p.gravity);

    MPSGraphTensor *area = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:ty name:nil] name:nil] secondaryTensor:ty name:nil];
    MPSGraphTensor *wet = [g greaterThanWithPrimaryTensor:ty secondaryTensor:c_yd name:nil];
    MPSGraphTensor *asafe = [g maximumWithPrimaryTensor:area secondaryTensor:hvs_mps_c(g, 1.0e-12f) name:nil];
    MPSGraphTensor *u = [g selectWithPredicateTensor:wet truePredicateTensor:[g divisionWithPrimaryTensor:tq secondaryTensor:asafe name:nil] falsePredicateTensor:z0 name:nil];

    // Interior faces (N - 1 faces) with MUSCL-minmod slopes
    MPSGraphTensor *y_m = [g sliceTensor:ty dimension:1 start:0 length:N - 1 name:nil];
    MPSGraphTensor *y_p = [g sliceTensor:ty dimension:1 start:1 length:N - 1 name:nil];
    MPSGraphTensor *u_m = [g sliceTensor:u dimension:1 start:0 length:N - 1 name:nil];
    MPSGraphTensor *u_p = [g sliceTensor:u dimension:1 start:1 length:N - 1 name:nil];

    // Slopes for left states of interior faces (0 at face 0, minmod at faces 1..N-2)
    MPSGraphTensor *dy_all = [g subtractionWithPrimaryTensor:y_p secondaryTensor:y_m name:nil];
    MPSGraphTensor *du_all = [g subtractionWithPrimaryTensor:u_p secondaryTensor:u_m name:nil];
    MPSGraphTensor *z_col = [g broadcastTensor:z0 toShape:@[@(R), @(1)] name:nil];
    MPSGraphTensor *sl_y = [g concatTensors:@[z_col, hvs_mps_minmod(g, [g sliceTensor:dy_all dimension:1 start:0 length:N - 2 name:nil],
                                                                       [g sliceTensor:dy_all dimension:1 start:1 length:N - 2 name:nil]), z_col] dimension:1 name:nil];
    MPSGraphTensor *sl_u = [g concatTensors:@[z_col, hvs_mps_minmod(g, [g sliceTensor:du_all dimension:1 start:0 length:N - 2 name:nil],
                                                                       [g sliceTensor:du_all dimension:1 start:1 length:N - 2 name:nil]), z_col] dimension:1 name:nil];
    MPSGraphTensor *yL_i = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g additionWithPrimaryTensor:y_m secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g sliceTensor:sl_y dimension:1 start:0 length:N - 1 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *uL_i = [g additionWithPrimaryTensor:u_m secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g sliceTensor:sl_u dimension:1 start:0 length:N - 1 name:nil] name:nil] name:nil];
    MPSGraphTensor *yR_i = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:y_p secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g sliceTensor:sl_y dimension:1 start:1 length:N - 1 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *uR_i = [g subtractionWithPrimaryTensor:u_p secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g sliceTensor:sl_u dimension:1 start:1 length:N - 1 name:nil] name:nil] name:nil];

    // Upstream ghost face 0 & downstream ghost face N
    MPSGraphTensor *y0 = [g sliceTensor:ty dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *u0 = [g sliceTensor:u dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *a0 = [g sliceTensor:asafe dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *ug0 = [g divisionWithPrimaryTensor:qup secondaryTensor:a0 name:nil];
    MPSGraphTensor *yN = [g sliceTensor:ty dimension:1 start:N - 1 length:1 name:nil];
    MPSGraphTensor *uN = [g sliceTensor:u dimension:1 start:N - 1 length:1 name:nil];

    MPSGraphTensor *yL_all = [g concatTensors:@[y0, yL_i, yN] dimension:1 name:nil];
    MPSGraphTensor *uL_all = [g concatTensors:@[ug0, uL_i, uN] dimension:1 name:nil];
    MPSGraphTensor *yR_all = [g concatTensors:@[y0, yR_i, yN] dimension:1 name:nil];
    MPSGraphTensor *uR_all = [g concatTensors:@[u0, uR_i, uN] dimension:1 name:nil];

    MPSGraphTensor *fa_f, *fq_f;
    hvs_mps_sv_flux(g, yL_all, uL_all, yR_all, uR_all, bw, ms, s->sv_p.gravity, &fa_f, &fq_f);
    MPSGraphTensor *fLa = [g sliceTensor:fa_f dimension:1 start:0 length:N name:nil];
    MPSGraphTensor *fRa = [g sliceTensor:fa_f dimension:1 start:1 length:N name:nil];
    MPSGraphTensor *fLq = [g sliceTensor:fq_f dimension:1 start:0 length:N name:nil];
    MPSGraphTensor *fRq = [g sliceTensor:fq_f dimension:1 start:1 length:N name:nil];

    MPSGraphTensor *an = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:area secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:fRa secondaryTensor:fLa name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *qn = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:tq secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:fRq secondaryTensor:fLq name:nil] name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtg secondaryTensor:[g multiplicationWithPrimaryTensor:area secondaryTensor:s0 name:nil] name:nil] name:nil];
    MPSGraphTensor *disc = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:bw name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_four secondaryTensor:[g multiplicationWithPrimaryTensor:ms secondaryTensor:an name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *yn = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:an name:nil] secondaryTensor:[g additionWithPrimaryTensor:bw secondaryTensor:disc name:nil] name:nil];
    MPSGraphTensor *sh = [g squareRootWithTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:[g squareWithTensor:ms name:nil] name:nil] name:nil];
    MPSGraphTensor *pn = [g additionWithPrimaryTensor:bw secondaryTensor:[g multiplicationWithPrimaryTensor:c_two secondaryTensor:[g multiplicationWithPrimaryTensor:yn secondaryTensor:sh name:nil] name:nil] name:nil];
    MPSGraphTensor *rh = [g maximumWithPrimaryTensor:[g divisionWithPrimaryTensor:an secondaryTensor:pn name:nil] secondaryTensor:hvs_mps_c(g, 1.0e-12f) name:nil];
    MPSGraphTensor *rh43 = [g powerWithPrimaryTensor:rh secondaryTensor:hvs_mps_c(g, 4.0f / 3.0f) name:nil];
    MPSGraphTensor *gam = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_dtg secondaryTensor:[g squareWithTensor:nm name:nil] name:nil] secondaryTensor:[g absoluteWithTensor:u name:nil] name:nil] secondaryTensor:rh43 name:nil];
    MPSGraphTensor *qn_f = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:yn secondaryTensor:c_yd name:nil]
                                    truePredicateTensor:[g divisionWithPrimaryTensor:qn secondaryTensor:[g additionWithPrimaryTensor:c_one secondaryTensor:gam name:nil] name:nil]
                                   falsePredicateTensor:z0 name:nil];

    if (!hvs_bundle_compile(&s->m0, g, @[ty, tq, tc], @[st, st, stc], @[yn, qn_f])) return 0;

    size_t tot = (size_t)R * (size_t)N;
    s->tmp0 = hvs_alloc_shared(tot * 4u); s->tmp1 = hvs_alloc_shared(tot * 4u);
    s->tmp2 = hvs_alloc_shared(tot * 4u); s->tmp3 = hvs_alloc_shared(tot * 4u);
    if (!s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3) return 0;

    MPSGraphTensorData *d_yi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_qi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_cf = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shp_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_t3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_b0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_b1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shp dataType:MPSDataTypeFloat32];

    hvs_args_build(&s->m0, @[d_yi, d_qi, d_cf], @[d_t0, d_t1], &s->a0);
    hvs_args_build(&s->m0, @[d_t0, d_t1, d_cf], @[d_t2, d_t3], &s->a1);
    hvs_args_build(&s->m0, @[d_t2, d_t3, d_cf], @[d_t0, d_t1], &s->a2);
    hvs_args_build(&s->m0, @[d_t0, d_t1, d_cf], @[d_b0, d_b1], &s->a3);
    hvs_args_build(&s->m0, @[d_t2, d_t3, d_cf], @[d_b0, d_b1], &s->a4);
    hvs_args_build(&s->m0, @[d_yi, d_qi, d_cf], @[d_b0, d_b1], &s->a5);
    return 1;
}

static bm_status hvs_run_mps_sv(hvs_state *s, hvs_cand cand)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_hvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    uint32_t nst = s->sv_p.n_steps;
    if (nst == 1u) {
        hvs_encode_mps_step(mcb, &s->m0, &s->a5, cand);
    } else {
        hvs_encode_mps_step(mcb, &s->m0, &s->a0, cand);
        int cur = 0;
        for (uint32_t st = 1u; st + 1u < nst; st++) {
            hvs_encode_mps_step(mcb, &s->m0, cur == 0 ? &s->a1 : &s->a2, cand);
            cur ^= 1;
        }
        hvs_encode_mps_step(mcb, &s->m0, cur == 0 ? &s->a3 : &s->a4, cand);
    }
    return hvs_wait_mps_cb(mcb);
}

// Helper: zero-padded neighbor shift for Aquifer 5-pt stencil
static MPSGraphTensor *hvs_mps_shift_zero(MPSGraph *g, MPSGraphTensor *x,
                                          NSInteger axis, NSInteger shift,
                                          NSInteger nx, NSInteger ny)
{
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f);
    if (axis == 1) {
        MPSGraphTensor *zc = [g broadcastTensor:z0 toShape:@[@(ny), @(1)] name:nil];
        if (shift == 1) return [g concatTensors:@[zc, [g sliceTensor:x dimension:1 start:0 length:nx - 1 name:nil]] dimension:1 name:nil];
        return [g concatTensors:@[[g sliceTensor:x dimension:1 start:1 length:nx - 1 name:nil], zc] dimension:1 name:nil];
    } else {
        MPSGraphTensor *zr = [g broadcastTensor:z0 toShape:@[@(1), @(nx)] name:nil];
        if (shift == 1) return [g concatTensors:@[zr, [g sliceTensor:x dimension:0 start:0 length:ny - 1 name:nil]] dimension:0 name:nil];
        return [g concatTensors:@[[g sliceTensor:x dimension:0 start:1 length:ny - 1 name:nil], zr] dimension:0 name:nil];
    }
}

static int hvs_build_mps_aquifer(hvs_state *s)
{
    NSInteger nx = (NSInteger)s->aq_p.nx, ny = (NSInteger)s->aq_p.ny;
    NSArray<NSNumber *> *shp = @[@(ny), @(nx)];
    NSArray<NSNumber *> *shp1 = @[@(1)];
    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:shp dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st1 = [[MPSGraphShapedType alloc] initWithShape:shp1 dataType:MPSDataTypeFloat32];
    float idx2 = 1.0f / (s->aq_p.dx * s->aq_p.dx), idy2 = 1.0f / (s->aq_p.dy * s->aq_p.dy);
    float s_dt = s->aq_p.storage_s / s->aq_p.dt;

    // m0: Picard face build + PCG init: (h, hi, tk, zb, w, bc) -> (tx, ty, diag, invd, r, p, rz)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *th = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"h"];
        MPSGraphTensor *thi = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"hi"];
        MPSGraphTensor *ttk = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"tk"];
        MPSGraphTensor *tzb = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"zb"];
        MPSGraphTensor *tw = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"w"];
        MPSGraphTensor *tbc = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"bc"];
        MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c1 = hvs_mps_c(g, 1.0f);
        MPSGraphTensor *c_half = hvs_mps_c(g, 0.5f), *c_hm = hvs_mps_c(g, s->aq_p.h_min_sat);
        MPSGraphTensor *is_bc = [g greaterThanWithPrimaryTensor:tbc secondaryTensor:c_half name:nil];
        MPSGraphTensor *m_int = [g selectWithPredicateTensor:is_bc truePredicateTensor:z0 falsePredicateTensor:c1 name:nil];

        MPSGraphTensor *bs = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:th secondaryTensor:tzb name:nil] secondaryTensor:c_hm name:nil];
        // tx[i] for i < nx-1
        MPSGraphTensor *kR = hvs_mps_shift_zero(g, ttk, 1, -1, nx, ny);
        MPSGraphTensor *bR = hvs_mps_shift_zero(g, bs, 1, -1, nx, ny);
        MPSGraphTensor *khx = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hvs_mps_c(g, 2.0f) secondaryTensor:[g multiplicationWithPrimaryTensor:ttk secondaryTensor:kR name:nil] name:nil]
                                           secondaryTensor:[g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:ttk secondaryTensor:kR name:nil] secondaryTensor:hvs_mps_c(g, 1.0e-30f) name:nil] name:nil];
        MPSGraphTensor *tx = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:khx secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:bs secondaryTensor:bR name:nil] name:nil] name:nil] secondaryTensor:hvs_mps_c(g, idx2) name:nil];
        MPSGraphTensor *kT = hvs_mps_shift_zero(g, ttk, 0, -1, nx, ny);
        MPSGraphTensor *bT = hvs_mps_shift_zero(g, bs, 0, -1, nx, ny);
        MPSGraphTensor *khy = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hvs_mps_c(g, 2.0f) secondaryTensor:[g multiplicationWithPrimaryTensor:ttk secondaryTensor:kT name:nil] name:nil]
                                           secondaryTensor:[g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:ttk secondaryTensor:kT name:nil] secondaryTensor:hvs_mps_c(g, 1.0e-30f) name:nil] name:nil];
        MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:khy secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:bs secondaryTensor:bT name:nil] name:nil] name:nil] secondaryTensor:hvs_mps_c(g, idy2) name:nil];

        MPSGraphTensor *tW = hvs_mps_shift_zero(g, tx, 1, 1, nx, ny);
        MPSGraphTensor *tS = hvs_mps_shift_zero(g, ty, 0, 1, nx, ny);
        MPSGraphTensor *d_raw = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:tW secondaryTensor:tx name:nil] secondaryTensor:[g additionWithPrimaryTensor:tS secondaryTensor:ty name:nil] name:nil] secondaryTensor:hvs_mps_c(g, s_dt) name:nil];
        MPSGraphTensor *diag = [g selectWithPredicateTensor:is_bc truePredicateTensor:c1 falsePredicateTensor:d_raw name:nil];
        MPSGraphTensor *invd = [g divisionWithPrimaryTensor:c1 secondaryTensor:diag name:nil];

        MPSGraphTensor *h_bc = [g selectWithPredicateTensor:is_bc truePredicateTensor:thi falsePredicateTensor:z0 name:nil];
        MPSGraphTensor *h_int = [g selectWithPredicateTensor:is_bc truePredicateTensor:z0 falsePredicateTensor:th name:nil];
        MPSGraphTensor *rhs_bc = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tW secondaryTensor:hvs_mps_shift_zero(g, h_bc, 1, 1, nx, ny) name:nil]
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:tx secondaryTensor:hvs_mps_shift_zero(g, h_bc, 1, -1, nx, ny) name:nil] name:nil]
                                              secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tS secondaryTensor:hvs_mps_shift_zero(g, h_bc, 0, 1, nx, ny) name:nil]
                                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:hvs_mps_shift_zero(g, h_bc, 0, -1, nx, ny) name:nil] name:nil] name:nil];
        MPSGraphTensor *rhs = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:tw secondaryTensor:[g multiplicationWithPrimaryTensor:hvs_mps_c(g, s_dt) secondaryTensor:thi name:nil] name:nil] secondaryTensor:rhs_bc name:nil];
        MPSGraphTensor *ah = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:diag secondaryTensor:h_int name:nil]
                                             secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tW secondaryTensor:hvs_mps_shift_zero(g, h_int, 1, 1, nx, ny) name:nil]
                                                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:tx secondaryTensor:hvs_mps_shift_zero(g, h_int, 1, -1, nx, ny) name:nil] name:nil]
                                                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tS secondaryTensor:hvs_mps_shift_zero(g, h_int, 0, 1, nx, ny) name:nil]
                                                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:hvs_mps_shift_zero(g, h_int, 0, -1, nx, ny) name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *rv = [g multiplicationWithPrimaryTensor:m_int secondaryTensor:[g subtractionWithPrimaryTensor:rhs secondaryTensor:ah name:nil] name:nil];
        MPSGraphTensor *pv = [g multiplicationWithPrimaryTensor:rv secondaryTensor:invd name:nil];
        MPSGraphTensor *rz = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:rv secondaryTensor:pv name:nil] axes:@[@0, @1] name:nil] withShape:shp1 name:nil];
        MPSGraphTensor *h_out = [g selectWithPredicateTensor:is_bc truePredicateTensor:thi falsePredicateTensor:th name:nil];

        if (!hvs_bundle_compile(&s->m0, g, @[th, thi, ttk, tzb, tw, tbc],
                                @[st, st, st, st, st, st],
                                @[tx, ty, diag, invd, rv, pv, rz, h_out])) return 0;
    }

    // m1: 1 Jacobi-PCG iteration: (h, r, p, rz, tx, ty, diag, invd, bc) -> (h', r', p', rz')
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *th = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"h"];
        MPSGraphTensor *tr = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"r"];
        MPSGraphTensor *tp = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *trz = [g placeholderWithShape:shp1 dataType:MPSDataTypeFloat32 name:@"rz"];
        MPSGraphTensor *tx = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"tx"];
        MPSGraphTensor *ty = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"ty"];
        MPSGraphTensor *td = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"diag"];
        MPSGraphTensor *tid = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"invd"];
        MPSGraphTensor *tbc = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"bc"];
        MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c1 = hvs_mps_c(g, 1.0f);
        MPSGraphTensor *m_int = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:tbc secondaryTensor:hvs_mps_c(g, 0.5f) name:nil] truePredicateTensor:z0 falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *pm = [g multiplicationWithPrimaryTensor:tp secondaryTensor:m_int name:nil];
        MPSGraphTensor *tW = hvs_mps_shift_zero(g, tx, 1, 1, nx, ny);
        MPSGraphTensor *tS = hvs_mps_shift_zero(g, ty, 0, 1, nx, ny);
        MPSGraphTensor *ap = [g multiplicationWithPrimaryTensor:m_int secondaryTensor:
            [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:td secondaryTensor:pm name:nil]
                            secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tW secondaryTensor:hvs_mps_shift_zero(g, pm, 1, 1, nx, ny) name:nil]
                                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:tx secondaryTensor:hvs_mps_shift_zero(g, pm, 1, -1, nx, ny) name:nil] name:nil]
                                                         secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tS secondaryTensor:hvs_mps_shift_zero(g, pm, 0, 1, nx, ny) name:nil]
                                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:ty secondaryTensor:hvs_mps_shift_zero(g, pm, 0, -1, nx, ny) name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *pap = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:ap name:nil] axes:@[@0, @1] name:nil] withShape:shp1 name:nil];
        MPSGraphTensor *al = [g divisionWithPrimaryTensor:trz secondaryTensor:[g maximumWithPrimaryTensor:pap secondaryTensor:hvs_mps_c(g, 1.0e-36f) name:nil] name:nil];
        MPSGraphTensor *hn = [g additionWithPrimaryTensor:th secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:pm name:nil] name:nil];
        MPSGraphTensor *rn = [g subtractionWithPrimaryTensor:tr secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:ap name:nil] name:nil];
        MPSGraphTensor *zn = [g multiplicationWithPrimaryTensor:rn secondaryTensor:tid name:nil];
        MPSGraphTensor *rzn = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:rn secondaryTensor:zn name:nil] axes:@[@0, @1] name:nil] withShape:shp1 name:nil];
        MPSGraphTensor *be = [g divisionWithPrimaryTensor:rzn secondaryTensor:[g maximumWithPrimaryTensor:trz secondaryTensor:hvs_mps_c(g, 1.0e-36f) name:nil] name:nil];
        MPSGraphTensor *pn = [g additionWithPrimaryTensor:zn secondaryTensor:[g multiplicationWithPrimaryTensor:be secondaryTensor:pm name:nil] name:nil];

        if (!hvs_bundle_compile(&s->m1, g, @[th, tr, tp, trz, tx, ty, td, tid, tbc],
                                @[st, st, st, st1, st, st, st, st, st],
                                @[hn, rn, pn, rzn])) return 0;
    }

    size_t n = (size_t)nx * (size_t)ny;
    // Pack tx, ty, diag, invd into tmp0..tmp3; ping-pong (r, p, rz) & h into tmp4..tmp7 + b0/b1/b2
    s->tmp0 = hvs_alloc_shared(n * 4u); s->tmp1 = hvs_alloc_shared(n * 4u);
    s->tmp2 = hvs_alloc_shared(n * 4u); s->tmp3 = hvs_alloc_shared(n * 4u);
    s->tmp4 = hvs_alloc_shared(n * 4u); s->tmp5 = hvs_alloc_shared(n * 4u);
    s->tmp6 = hvs_alloc_shared(n * 4u); s->tmp7 = hvs_alloc_shared(n * 4u);
    s->b1 = hvs_alloc_shared(n * 4u); s->b2 = hvs_alloc_shared(64u);
    if (!s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3||!s->tmp4||!s->tmp5||!s->tmp6||!s->tmp7||!s->b1||!s->b2) return 0;

    MPSGraphTensorData *d_hi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_tk = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zb = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_w  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_bc = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in4 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_tx = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_ty = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dg = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_id = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_rA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp4 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_pA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp5 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_rB = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp6 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_pB = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp7 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_hA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_hB = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_rzA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:shp1 dataType:MPSDataTypeFloat32];
    id<MTLBuffer> rzB_buf = hvs_alloc_shared(64u);
    if (!rzB_buf) return 0;
    MPSGraphTensorData *d_rzB = [[MPSGraphTensorData alloc] initWithMTLBuffer:rzB_buf shape:shp1 dataType:MPSDataTypeFloat32];

    // a0: picard 0 init from hi -> hA; a1: picard >0 init from hA -> hA; a2: picard >0 init from hB -> hA
    hvs_args_build(&s->m0, @[d_hi, d_hi, d_tk, d_zb, d_w, d_bc], @[d_tx, d_ty, d_dg, d_id, d_rA, d_pA, d_rzA, d_hA], &s->a0);
    hvs_args_build(&s->m0, @[d_hA, d_hi, d_tk, d_zb, d_w, d_bc], @[d_tx, d_ty, d_dg, d_id, d_rA, d_pA, d_rzA, d_hA], &s->a1);
    hvs_args_build(&s->m0, @[d_hB, d_hi, d_tk, d_zb, d_w, d_bc], @[d_tx, d_ty, d_dg, d_id, d_rA, d_pA, d_rzA, d_hA], &s->a2);
    // a3: PCG iter A -> B; a4: PCG iter B -> A
    hvs_args_build(&s->m1, @[d_hA, d_rA, d_pA, d_rzA, d_tx, d_ty, d_dg, d_id, d_bc], @[d_hB, d_rB, d_pB, d_rzB], &s->a3);
    hvs_args_build(&s->m1, @[d_hB, d_rB, d_pB, d_rzB, d_tx, d_ty, d_dg, d_id, d_bc], @[d_hA, d_rA, d_pA, d_rzA], &s->a4);
    return 1;
}

static bm_status hvs_run_mps_aquifer(hvs_state *s, hvs_cand cand)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_hvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    int h_in_B = 0;
    for (uint32_t pic = 0u; pic < s->aq_p.n_picard; pic++) {
        if (pic == 0u) hvs_encode_mps_step(mcb, &s->m0, &s->a0, cand);
        else hvs_encode_mps_step(mcb, &s->m0, h_in_B ? &s->a2 : &s->a1, cand);
        h_in_B = 0;
        for (uint32_t it = 0u; it < s->aq_p.n_iters; it++) {
            hvs_encode_mps_step(mcb, &s->m1, h_in_B ? &s->a4 : &s->a3, cand);
            h_in_B ^= 1;
        }
    }
    if (h_in_B) {
        id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
        [bl copyFromBuffer:s->b1 sourceOffset:0 toBuffer:s->b0 destinationOffset:0
                      size:(size_t)s->aq_p.nx * s->aq_p.ny * 4u];
        [bl endEncoding];
    }
    return hvs_wait_mps_cb(mcb);
}

static void hvs_mps_sed_euler_stage(MPSGraph *g, MPSGraphTensor *cc,
                                    MPSGraphTensor *zz, MPSGraphTensor *hh,
                                    MPSGraphTensor *uu, MPSGraphTensor *vv,
                                    MPSGraphTensor *dxx, MPSGraphTensor *dyy,
                                    MPSGraphTensor *dxy, MPSGraphTensor *qbx,
                                    MPSGraphTensor *qby, MPSGraphTensor *qbm,
                                    const bm_hydro_sediment_params *pm,
                                    MPSGraphTensor **cn_o,
                                    MPSGraphTensor **zn_o)
{
    NSInteger nx = (NSInteger)pm->nx, ny = (NSInteger)pm->ny;
    MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f), *c_half = hvs_mps_c(g, 0.5f);
    MPSGraphTensor *c_idx = hvs_mps_c(g, 1.0f / pm->dx), *c_idy = hvs_mps_c(g, 1.0f / pm->dy);
    MPSGraphTensor *c_i4dx = hvs_mps_c(g, 0.25f / pm->dx), *c_i4dy = hvs_mps_c(g, 0.25f / pm->dy);
    MPSGraphTensor *c_dtdx = hvs_mps_c(g, pm->dt / pm->dx), *c_dtdy = hvs_mps_c(g, pm->dt / pm->dy);
    MPSGraphTensor *c_edtx = hvs_mps_c(g, (pm->dt / pm->dx) / (1.0f - pm->porosity));
    MPSGraphTensor *c_edty = hvs_mps_c(g, (pm->dt / pm->dy) / (1.0f - pm->porosity));
    MPSGraphTensor *c_bs = hvs_mps_c(g, pm->beta_slope);

    // Right x-face (i + 1/2)
    MPSGraphTensor *cL = hvs_mps_roll2d(g, cc, 1, 1, nx);
    MPSGraphTensor *cR = hvs_mps_roll2d(g, cc, 1, -1, nx);
    MPSGraphTensor *cRR = hvs_mps_roll2d(g, cc, 1, -2, nx);
    MPSGraphTensor *cT = hvs_mps_roll2d(g, cc, 0, -1, ny);
    MPSGraphTensor *cB = hvs_mps_roll2d(g, cc, 0, 1, ny);
    MPSGraphTensor *hR = hvs_mps_roll2d(g, hh, 1, -1, nx);
    MPSGraphTensor *uR = hvs_mps_roll2d(g, uu, 1, -1, nx);
    MPSGraphTensor *qx = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hh secondaryTensor:uu name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:hR secondaryTensor:uR name:nil] name:nil] name:nil];
    MPSGraphTensor *cf_pos = [g additionWithPrimaryTensor:cc secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:hvs_mps_minmod(g, [g subtractionWithPrimaryTensor:cc secondaryTensor:cL name:nil], [g subtractionWithPrimaryTensor:cR secondaryTensor:cc name:nil]) name:nil] name:nil];
    MPSGraphTensor *cf_neg = [g subtractionWithPrimaryTensor:cR secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:hvs_mps_minmod(g, [g subtractionWithPrimaryTensor:cR secondaryTensor:cc name:nil], [g subtractionWithPrimaryTensor:cRR secondaryTensor:cR name:nil]) name:nil] name:nil];
    MPSGraphTensor *cfx = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:qx secondaryTensor:z0 name:nil] truePredicateTensor:cf_pos falsePredicateTensor:cf_neg name:nil];
    MPSGraphTensor *hf_x = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:hh secondaryTensor:hR name:nil] name:nil];
    MPSGraphTensor *dxx_x = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:dxx secondaryTensor:hvs_mps_roll2d(g, dxx, 1, -1, nx) name:nil] name:nil];
    MPSGraphTensor *dxy_x = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:dxy secondaryTensor:hvs_mps_roll2d(g, dxy, 1, -1, nx) name:nil] name:nil];
    MPSGraphTensor *dcdx_x = [g multiplicationWithPrimaryTensor:c_idx secondaryTensor:[g subtractionWithPrimaryTensor:cR secondaryTensor:cc name:nil] name:nil];
    MPSGraphTensor *dcdy_x = [g multiplicationWithPrimaryTensor:c_i4dy secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hvs_mps_roll2d(g, cT, 1, -1, nx) secondaryTensor:cT name:nil] secondaryTensor:[g additionWithPrimaryTensor:hvs_mps_roll2d(g, cB, 1, -1, nx) secondaryTensor:cB name:nil] name:nil] name:nil];
    MPSGraphTensor *fCR = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qx secondaryTensor:cfx name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:hf_x secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dxx_x secondaryTensor:dcdx_x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dxy_x secondaryTensor:dcdy_x name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fCL = hvs_mps_roll2d(g, fCR, 1, 1, nx);

    MPSGraphTensor *zR = hvs_mps_roll2d(g, zz, 1, -1, nx);
    MPSGraphTensor *ua = [g additionWithPrimaryTensor:uu secondaryTensor:uR name:nil];
    MPSGraphTensor *qbxR = hvs_mps_roll2d(g, qbx, 1, -1, nx);
    MPSGraphTensor *qmR = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:qbm secondaryTensor:hvs_mps_roll2d(g, qbm, 1, -1, nx) name:nil] name:nil];
    MPSGraphTensor *fBR = [g subtractionWithPrimaryTensor:[g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:ua secondaryTensor:z0 name:nil] truePredicateTensor:qbx falsePredicateTensor:qbxR name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_bs secondaryTensor:[g multiplicationWithPrimaryTensor:qmR secondaryTensor:[g multiplicationWithPrimaryTensor:c_idx secondaryTensor:[g subtractionWithPrimaryTensor:zR secondaryTensor:zz name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fBL = hvs_mps_roll2d(g, fBR, 1, 1, nx);

    // Top y-face (j + 1/2)
    MPSGraphTensor *cTT = hvs_mps_roll2d(g, cc, 0, -2, ny);
    MPSGraphTensor *hT = hvs_mps_roll2d(g, hh, 0, -1, ny);
    MPSGraphTensor *vT = hvs_mps_roll2d(g, vv, 0, -1, ny);
    MPSGraphTensor *qy = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hh secondaryTensor:vv name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:hT secondaryTensor:vT name:nil] name:nil] name:nil];
    MPSGraphTensor *cg_pos = [g additionWithPrimaryTensor:cc secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:hvs_mps_minmod(g, [g subtractionWithPrimaryTensor:cc secondaryTensor:cB name:nil], [g subtractionWithPrimaryTensor:cT secondaryTensor:cc name:nil]) name:nil] name:nil];
    MPSGraphTensor *cg_neg = [g subtractionWithPrimaryTensor:cT secondaryTensor:[g multiplicationWithPrimaryTensor:c_half secondaryTensor:hvs_mps_minmod(g, [g subtractionWithPrimaryTensor:cT secondaryTensor:cc name:nil], [g subtractionWithPrimaryTensor:cTT secondaryTensor:cT name:nil]) name:nil] name:nil];
    MPSGraphTensor *cfy = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:qy secondaryTensor:z0 name:nil] truePredicateTensor:cg_pos falsePredicateTensor:cg_neg name:nil];
    MPSGraphTensor *hf_y = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:hh secondaryTensor:hT name:nil] name:nil];
    MPSGraphTensor *dyy_y = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:dyy secondaryTensor:hvs_mps_roll2d(g, dyy, 0, -1, ny) name:nil] name:nil];
    MPSGraphTensor *dxy_y = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:dxy secondaryTensor:hvs_mps_roll2d(g, dxy, 0, -1, ny) name:nil] name:nil];
    MPSGraphTensor *dcdy_y = [g multiplicationWithPrimaryTensor:c_idy secondaryTensor:[g subtractionWithPrimaryTensor:cT secondaryTensor:cc name:nil] name:nil];
    MPSGraphTensor *dcdx_y = [g multiplicationWithPrimaryTensor:c_i4dx secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:hvs_mps_roll2d(g, cR, 0, -1, ny) secondaryTensor:cR name:nil] secondaryTensor:[g additionWithPrimaryTensor:hvs_mps_roll2d(g, cL, 0, -1, ny) secondaryTensor:cL name:nil] name:nil] name:nil];
    MPSGraphTensor *gCT = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qy secondaryTensor:cfy name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:hf_y secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dyy_y secondaryTensor:dcdy_y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dxy_y secondaryTensor:dcdx_y name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *gCB = hvs_mps_roll2d(g, gCT, 0, 1, ny);

    MPSGraphTensor *zT = hvs_mps_roll2d(g, zz, 0, -1, ny);
    MPSGraphTensor *va = [g additionWithPrimaryTensor:vv secondaryTensor:vT name:nil];
    MPSGraphTensor *qbyT = hvs_mps_roll2d(g, qby, 0, -1, ny);
    MPSGraphTensor *qmT = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:qbm secondaryTensor:hvs_mps_roll2d(g, qbm, 0, -1, ny) name:nil] name:nil];
    MPSGraphTensor *gBT = [g subtractionWithPrimaryTensor:[g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:va secondaryTensor:z0 name:nil] truePredicateTensor:qby falsePredicateTensor:qbyT name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_bs secondaryTensor:[g multiplicationWithPrimaryTensor:qmT secondaryTensor:[g multiplicationWithPrimaryTensor:c_idy secondaryTensor:[g subtractionWithPrimaryTensor:zT secondaryTensor:zz name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *gBB = hvs_mps_roll2d(g, gBT, 0, 1, ny);

    *cn_o = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hh secondaryTensor:cc name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdx secondaryTensor:[g subtractionWithPrimaryTensor:fCR secondaryTensor:fCL name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_dtdy secondaryTensor:[g subtractionWithPrimaryTensor:gCT secondaryTensor:gCB name:nil] name:nil] name:nil] secondaryTensor:hh name:nil];
    *zn_o = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:zz
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_edtx secondaryTensor:[g subtractionWithPrimaryTensor:fBR secondaryTensor:fBL name:nil] name:nil] name:nil]
        secondaryTensor:[g multiplicationWithPrimaryTensor:c_edty secondaryTensor:[g subtractionWithPrimaryTensor:gBT secondaryTensor:gBB name:nil] name:nil] name:nil];
}

static int hvs_build_mps_sediment(hvs_state *s)
{
    NSInteger nx = (NSInteger)s->sed_p.nx, ny = (NSInteger)s->sed_p.ny;
    NSArray<NSNumber *> *shp = @[@(ny), @(nx)];
    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:shp dataType:MPSDataTypeFloat32];

    // m0: prep (h, u, v) -> (dxx, dyy, dxy, qbx, qby, qbm)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *th = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"h"];
        MPSGraphTensor *tu = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *tv = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"v"];
        MPSGraphTensor *z0 = hvs_mps_c(g, 0.0f);
        MPSGraphTensor *sp2 = [g additionWithPrimaryTensor:[g squareWithTensor:tu name:nil] secondaryTensor:[g squareWithTensor:tv name:nil] name:nil];
        MPSGraphTensor *sp = [g squareRootWithTensor:[g maximumWithPrimaryTensor:sp2 secondaryTensor:hvs_mps_c(g, 1.0e-24f) name:nil] name:nil];
        MPSGraphTensor *ex = [g divisionWithPrimaryTensor:tu secondaryTensor:sp name:nil];
        MPSGraphTensor *ey = [g divisionWithPrimaryTensor:tv secondaryTensor:sp name:nil];
        MPSGraphTensor *dl = hvs_mps_c(g, s->sed_p.d_long), *dt = hvs_mps_c(g, s->sed_p.d_trans);
        MPSGraphTensor *dxx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dl secondaryTensor:[g squareWithTensor:ex name:nil] name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g squareWithTensor:ey name:nil] name:nil] name:nil];
        MPSGraphTensor *dyy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dl secondaryTensor:[g squareWithTensor:ey name:nil] name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g squareWithTensor:ex name:nil] name:nil] name:nil];
        MPSGraphTensor *dxy = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:dl secondaryTensor:dt name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ex secondaryTensor:ey name:nil] name:nil];
        float sg = (s->sed_p.rho_s - s->sed_p.rho_w) / s->sed_p.rho_w;
        float sh_den = sg * s->sed_p.d50;
        float mpm_sc = s->sed_p.mpm_coeff * sqrtf(s->sed_p.gravity * sg * s->sed_p.d50) * s->sed_p.d50;
        float n2 = s->sed_p.manning_n * s->sed_p.manning_n;
        MPSGraphTensor *h13 = [g powerWithPrimaryTensor:th secondaryTensor:hvs_mps_c(g, 1.0f / 3.0f) name:nil];
        MPSGraphTensor *ths = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hvs_mps_c(g, n2 / sh_den) secondaryTensor:sp2 name:nil] secondaryTensor:h13 name:nil];
        MPSGraphTensor *exc = [g maximumWithPrimaryTensor:z0 secondaryTensor:[g subtractionWithPrimaryTensor:ths secondaryTensor:hvs_mps_c(g, s->sed_p.theta_crit) name:nil] name:nil];
        MPSGraphTensor *qbm = [g multiplicationWithPrimaryTensor:hvs_mps_c(g, mpm_sc) secondaryTensor:[g multiplicationWithPrimaryTensor:exc secondaryTensor:[g squareRootWithTensor:exc name:nil] name:nil] name:nil];
        MPSGraphTensor *qbx = [g multiplicationWithPrimaryTensor:qbm secondaryTensor:ex name:nil];
        MPSGraphTensor *qby = [g multiplicationWithPrimaryTensor:qbm secondaryTensor:ey name:nil];
        if (!hvs_bundle_compile(&s->m0, g, @[th, tu, tv], @[st, st, st], @[dxx, dyy, dxy, qbx, qby, qbm])) return 0;
    }

    // m1: 1 SSP-RK2 step (c, z, h, u, v, dxx, dyy, dxy, qbx, qby, qbm) -> (c', z')
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tc = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"c"];
        MPSGraphTensor *tz = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"z"];
        MPSGraphTensor *th = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"h"];
        MPSGraphTensor *tu = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"u"];
        MPSGraphTensor *tv = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"v"];
        MPSGraphTensor *dxx = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"dxx"];
        MPSGraphTensor *dyy = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"dyy"];
        MPSGraphTensor *dxy = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"dxy"];
        MPSGraphTensor *qbx = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"qbx"];
        MPSGraphTensor *qby = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"qby"];
        MPSGraphTensor *qbm = [g placeholderWithShape:shp dataType:MPSDataTypeFloat32 name:@"qbm"];
        MPSGraphTensor *c1, *z1, *c2, *z2;
        hvs_mps_sed_euler_stage(g, tc, tz, th, tu, tv, dxx, dyy, dxy, qbx, qby, qbm, &s->sed_p, &c1, &z1);
        hvs_mps_sed_euler_stage(g, c1, z1, th, tu, tv, dxx, dyy, dxy, qbx, qby, qbm, &s->sed_p, &c2, &z2);
        float dec = expf(-s->sed_p.k_decay * s->sed_p.dt);
        MPSGraphTensor *cn = [g multiplicationWithPrimaryTensor:hvs_mps_c(g, 0.5f * dec) secondaryTensor:[g additionWithPrimaryTensor:tc secondaryTensor:c2 name:nil] name:nil];
        MPSGraphTensor *zn = [g multiplicationWithPrimaryTensor:hvs_mps_c(g, 0.5f) secondaryTensor:[g additionWithPrimaryTensor:tz secondaryTensor:z2 name:nil] name:nil];
        if (!hvs_bundle_compile(&s->m1, g,
                                @[tc, tz, th, tu, tv, dxx, dyy, dxy, qbx, qby, qbm],
                                @[st, st, st, st, st, st, st, st, st, st, st],
                                @[cn, zn])) return 0;
    }

    size_t n = (size_t)nx * (size_t)ny;
    s->tmp0 = hvs_alloc_shared(n * 4u); s->tmp1 = hvs_alloc_shared(n * 4u);
    s->tmp2 = hvs_alloc_shared(n * 4u); s->tmp3 = hvs_alloc_shared(n * 4u);
    s->tmp4 = hvs_alloc_shared(n * 4u); s->tmp5 = hvs_alloc_shared(n * 4u);
    s->tmp6 = hvs_alloc_shared(n * 4u); s->tmp7 = hvs_alloc_shared(n * 4u);
    id<MTLBuffer> p2c = hvs_alloc_shared(n * 4u), p2z = hvs_alloc_shared(n * 4u);
    if (!s->tmp0||!s->tmp1||!s->tmp2||!s->tmp3||!s->tmp4||!s->tmp5||!s->tmp6||!s->tmp7||!p2c||!p2z) return 0;

    MPSGraphTensorData *d_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_ci = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in4 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dxx = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dyy = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp1 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_dxy = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp2 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_qbx = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp3 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_qby = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp4 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_qbm = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp5 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_cA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp6 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->tmp7 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_cB = [[MPSGraphTensorData alloc] initWithMTLBuffer:p2c shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zB = [[MPSGraphTensorData alloc] initWithMTLBuffer:p2z shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_co = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:shp dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zo = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:shp dataType:MPSDataTypeFloat32];

    hvs_args_build(&s->m0, @[d_h, d_u, d_v], @[d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], &s->a0);
    hvs_args_build(&s->m1, @[d_ci, d_zi, d_h, d_u, d_v, d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], @[d_cA, d_zA], &s->a1);
    hvs_args_build(&s->m1, @[d_cA, d_zA, d_h, d_u, d_v, d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], @[d_cB, d_zB], &s->a2);
    hvs_args_build(&s->m1, @[d_cB, d_zB, d_h, d_u, d_v, d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], @[d_cA, d_zA], &s->a3);
    hvs_args_build(&s->m1, @[d_cA, d_zA, d_h, d_u, d_v, d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], @[d_co, d_zo], &s->a4);
    hvs_args_build(&s->m1, @[d_cB, d_zB, d_h, d_u, d_v, d_dxx, d_dyy, d_dxy, d_qbx, d_qby, d_qbm], @[d_co, d_zo], &s->a5);
    return 1;
}

static bm_status hvs_run_mps_sediment(hvs_state *s, hvs_cand cand)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_hvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    hvs_encode_mps_step(mcb, &s->m0, &s->a0, cand);
    uint32_t nst = s->sed_p.n_steps;
    if (nst == 1u) {
        hvs_encode_mps_step(mcb, &s->m1, &s->a1, cand);
        id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
        size_t nb = (size_t)s->sed_p.nx * s->sed_p.ny * 4u;
        [bl copyFromBuffer:s->tmp6 sourceOffset:0 toBuffer:s->b0 destinationOffset:0 size:nb];
        [bl copyFromBuffer:s->tmp7 sourceOffset:0 toBuffer:s->b1 destinationOffset:0 size:nb];
        [bl endEncoding];
    } else {
        hvs_encode_mps_step(mcb, &s->m1, &s->a1, cand);
        int cur = 0;
        for (uint32_t st = 1u; st + 1u < nst; st++) {
            hvs_encode_mps_step(mcb, &s->m1, cur == 0 ? &s->a2 : &s->a3, cand);
            cur ^= 1;
        }
        hvs_encode_mps_step(mcb, &s->m1, cur == 0 ? &s->a4 : &s->a5, cand);
    }
    return hvs_wait_mps_cb(mcb);
}

// ---------------------------------------------------------------------------
// Dispatch, Verification, Corruption, Sampling, and Prepare Entry Point
// ---------------------------------------------------------------------------

static bm_status hvs_run_ours_once(hvs_state *s)
{
    switch (s->kind) {
    case HVS_SWE2D:
        return bm_gpu_hydro_swe2d_f32(s->ctx, hvs_buf(s->in0), hvs_buf(s->in1),
                                      hvs_buf(s->in2), hvs_buf(s->in3),
                                      hvs_null(), hvs_null(), hvs_buf(s->o0),
                                      hvs_buf(s->o1), hvs_buf(s->o2),
                                      hvs_null(), &s->swe_p, NULL);
    case HVS_SV:
        return bm_gpu_hydro_saint_venant_f32(
            s->ctx, hvs_buf(s->in0), hvs_buf(s->in1), hvs_buf(s->in2),
            hvs_null(), hvs_null(), hvs_null(), hvs_null(), hvs_buf(s->o0),
            hvs_buf(s->o1), hvs_null(), &s->sv_p, NULL);
    case HVS_RICHARDS:
        return bm_gpu_hydro_richards_f32(
            s->ctx, hvs_buf(s->in0), hvs_buf(s->in1), hvs_null(),
            hvs_buf(s->o0), hvs_buf(s->o1), hvs_null(), &s->rich_p, NULL);
    case HVS_AQUIFER:
        return bm_gpu_hydro_aquifer_f32(
            s->ctx, hvs_buf(s->in0), hvs_buf(s->in1), hvs_buf(s->in2),
            hvs_buf(s->in3), hvs_buf(s->in4), hvs_null(), hvs_null(),
            hvs_buf(s->o0), hvs_null(), hvs_null(), hvs_null(), &s->aq_p, NULL);
    case HVS_RUNOFF:
        return bm_gpu_hydro_runoff_f32(
            s->ctx, hvs_buf(s->in0), hvs_buf(s->in1), hvs_buf(s->in2),
            hvs_buf(s->o0), hvs_null(), hvs_null(), hvs_null(), &s->run_p, NULL);
    case HVS_SEDIMENT:
        return bm_gpu_hydro_sediment_f32(
            s->ctx, hvs_buf(s->in0), hvs_buf(s->in1), hvs_buf(s->in2),
            hvs_buf(s->in3), hvs_buf(s->in4), hvs_buf(s->o0), hvs_buf(s->o1),
            hvs_null(), hvs_null(), hvs_null(), &s->sed_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status hvs_run_base_once(hvs_state *s, hvs_cand cand)
{
    int is_mps = (cand == HC_MPSG_EXL1 || cand == HC_MPSG_EXL0 ||
                  cand == HC_MPSG_L1 || cand == HC_MPSG_L0);
    switch (s->kind) {
    case HVS_SWE2D:
        if (is_mps) return hvs_run_mps_swe2d(s, cand);
        hvs_swe2d_base_cpu(s, cand == HC_VDSP_10C);
        return BM_OK;
    case HVS_SV:
        if (is_mps) return hvs_run_mps_sv(s, cand);
        hvs_sv_base_cpu(s, cand == HC_VFORCE_10C);
        return BM_OK;
    case HVS_RICHARDS:
        hvs_richards_base_cpu(s, cand == HC_VFORCE_10C);
        return BM_OK;
    case HVS_AQUIFER:
        if (is_mps) return hvs_run_mps_aquifer(s, cand);
        hvs_aquifer_base_cpu(s, cand == HC_VDSP_10C);
        return BM_OK;
    case HVS_RUNOFF:
        hvs_runoff_base_cpu(s, cand == HC_VFORCE_10C);
        return BM_OK;
    case HVS_SEDIMENT:
        if (is_mps) return hvs_run_mps_sediment(s, cand);
        hvs_sediment_base_cpu(s, cand == HC_VDSP_10C);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void hvs_corrupt_side(hvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int hvs_verify_side(const hvs_state *s, int side, char *note,
                           size_t note_size)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (side == VS_OURS)
                          ? (s->o1 != nil ? (const float *)s->o1.contents : NULL)
                          : (s->b1 != nil ? (const float *)s->b1.contents : NULL);
    const float *p2 = (side == VS_OURS)
                          ? (s->o2 != nil ? (const float *)s->o2.contents : NULL)
                          : (s->b2 != nil ? (const float *)s->b2.contents : NULL);
    double e0 = 0.0, e1 = 0.0, e2 = 0.0, lim = 2.0e-4;
    if (s->kind == HVS_SWE2D) {
        size_t n = (size_t)s->swe_p.nx * s->swe_p.ny;
        e0 = hvs_rel_l2(p0, s->ref0, n);
        e1 = hvs_rel_l2(p1, s->ref1, n);
        e2 = hvs_rel_l2(p2, s->ref2, n);
    } else if (s->kind == HVS_SV) {
        size_t n = (size_t)s->sv_p.n_reaches * s->sv_p.n_cells;
        e0 = hvs_rel_l2(p0, s->ref0, n);
        e1 = hvs_rel_l2(p1, s->ref1, n);
    } else if (s->kind == HVS_RICHARDS) {
        size_t n = (size_t)s->rich_p.n_cols * s->rich_p.n_layers;
        e0 = hvs_rel_l2(p0, s->ref0, n);
        e1 = hvs_rel_l2(p1, s->ref1, n);
        lim = 5.0e-4;
    } else if (s->kind == HVS_AQUIFER) {
        size_t n = (size_t)s->aq_p.nx * s->aq_p.ny;
        e0 = hvs_rel_l2(p0, s->ref0, n);
        lim = 5.0e-4;
    } else if (s->kind == HVS_RUNOFF) {
        size_t n = (size_t)s->run_p.n_basins * s->run_p.n_steps;
        e0 = hvs_rel_l2(p0, s->ref0, n);
    } else {
        size_t n = (size_t)s->sed_p.nx * s->sed_p.ny;
        e0 = hvs_rel_l2(p0, s->ref0, n);
        e1 = hvs_rel_l2(p1, s->ref1, n);
    }
    double mx = fmax(e0, fmax(e1, e2));
    int ok = isfinite(mx) && mx <= lim;
    snprintf(note, note_size, "%s rel_l2=%.3e (lim=%.1e)", ok ? "pass" : "FAIL",
             mx, lim);
    return ok;
}

static bm_status hvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    @autoreleasepool {
        hvs_state *s = (hvs_state *)vstate;
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status st = (side == VS_OURS) ? hvs_run_ours_once(s)
                                             : hvs_run_base_once(s, s->best_cand);
            if (st != BM_OK) return st;
        }
        uint64_t t1 = bm_cpu_now_ns();
        *ns = t1 - t0;
        return BM_OK;
    }
}

bm_status vs_hydro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid hydro vs request");
            return BM_ERR_ARG;
        }
        bm_status st = hvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        hvs_kind kind;
        int want_dims = 3;
        bm_hydro_mode hmode = BM_HYDRO_GPU;
        if (strcmp(request->name, "gpu.hydro.swe2d.f32") == 0) {
            kind = HVS_SWE2D; want_dims = 3; hmode = BM_HYDRO_GPU;
        } else if (strcmp(request->name, "gpu.hydro.saint_venant.f32") == 0) {
            kind = HVS_SV; want_dims = 3; hmode = BM_HYDRO_GPU;
        } else if (strcmp(request->name, "hydro.hetero.richards.f32") == 0) {
            kind = HVS_RICHARDS; want_dims = 3; hmode = BM_HYDRO_HETERO;
        } else if (strcmp(request->name, "gpu.hydro.aquifer.f32") == 0) {
            kind = HVS_AQUIFER; want_dims = 3; hmode = BM_HYDRO_GPU;
        } else if (strcmp(request->name, "hydro.hetero.runoff.f32") == 0) {
            kind = HVS_RUNOFF; want_dims = 2; hmode = BM_HYDRO_HETERO;
        } else if (strcmp(request->name, "gpu.hydro.sediment.f32") == 0) {
            kind = HVS_SEDIMENT; want_dims = 3; hmode = BM_HYDRO_GPU;
        } else {
            snprintf(message, message_size, "unknown hydro case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u || request->dims[i] >= UINT32_MAX) {
                snprintf(message, message_size, "%s dim[%d] out of uint32 bounds",
                         request->name, i);
                return BM_ERR_ARG;
            }
        }

        hvs_state *s = (hvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of memory allocating hydro state");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 0u;

        st = bm_gpu_hydro_create((__bridge void *)g_hvs_dev,
                                 (__bridge void *)g_hvs_q, hmode, &s->ctx,
                                 message, message_size);
        if (st != BM_OK) { hvs_release(s); return st; }

        hvs_cand cands[HVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == HVS_SWE2D) {
            uint32_t nx = s->d0, ny = s->d1, nst = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_HYDRO_SWE2D_MIN_DIM || nx > BM_HYDRO_SWE2D_MAX_DIM ||
                ny < BM_HYDRO_SWE2D_MIN_DIM || ny > BM_HYDRO_SWE2D_MAX_DIM ||
                n > BM_HYDRO_SWE2D_MAX_CELLS || nst > BM_HYDRO_SWE2D_MAX_STEPS) {
                snprintf(message, message_size, "swe2d dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 32ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "swe2d exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            s->swe_p = bm_hydro_swe2d_params_default(nx, ny, nst, 2.0f, 2.0f, 0.04f);
            s->swe_p.manning_const = 0.025f;
            s->swe_p.rain_const = 5.0e-5f;
            s->swe_p.flags = BM_HYDRO_SWE2D_FLAG_PERIODIC;
            s->in0 = hvs_alloc_shared((size_t)n * 4u); s->in1 = hvs_alloc_shared((size_t)n * 4u);
            s->in2 = hvs_alloc_shared((size_t)n * 4u); s->in3 = hvs_alloc_shared((size_t)n * 4u);
            s->o0 = hvs_alloc_shared((size_t)n * 4u); s->o1 = hvs_alloc_shared((size_t)n * 4u); s->o2 = hvs_alloc_shared((size_t)n * 4u);
            s->b0 = hvs_alloc_shared((size_t)n * 4u); s->b1 = hvs_alloc_shared((size_t)n * 4u); s->b2 = hvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u); s->ref1 = (float *)malloc((size_t)n * 4u); s->ref2 = (float *)malloc((size_t)n * 4u);
            s->ws_base = malloc((size_t)n * 9u * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->o0||!s->o1||!s->o2||!s->b0||!s->b1||!s->b2||!s->ref0||!s->ref1||!s->ref2||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating swe2d buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_swe2d(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents,
                          (float *)s->in2.contents, (float *)s->in3.contents);
            hvs_swe2d_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)n * 4u);
            memcpy(s->ref2, s->b2.contents, (size_t)n * 4u);
            if (hvs_build_mps_swe2d(s)) {
                s->has_mps = 1;
                cands[n_cands++] = HC_MPSG_EXL1; cands[n_cands++] = HC_MPSG_EXL0;
                cands[n_cands++] = HC_MPSG_L1;   cands[n_cands++] = HC_MPSG_L0;
            }
            cands[n_cands++] = HC_VDSP_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(n * 4ull * 16ull * (uint64_t)nst);
            flops = 260.0 * (double)n * (double)nst;
        } else if (kind == HVS_SV) {
            uint32_t R = s->d0, N = s->d1, Nt = s->d2;
            uint64_t tot = (uint64_t)R * N;
            if (R > BM_HYDRO_SV_MAX_REACHES || N < BM_HYDRO_SV_MIN_CELLS ||
                N > BM_HYDRO_SV_MAX_CELLS || tot > BM_HYDRO_SV_MAX_TOTAL ||
                Nt > BM_HYDRO_SV_MAX_STEPS) {
                snprintf(message, message_size, "saint_venant dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (tot * 4ull * 16ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "saint_venant exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            s->sv_p = bm_hydro_saint_venant_params_default(R, N, Nt, 5.0f, 0.1f);
            s->in0 = hvs_alloc_shared((size_t)tot * 4u); s->in1 = hvs_alloc_shared((size_t)tot * 4u);
            s->in2 = hvs_alloc_shared((size_t)R * 8u * 4u);
            s->o0 = hvs_alloc_shared((size_t)tot * 4u); s->o1 = hvs_alloc_shared((size_t)tot * 4u);
            s->b0 = hvs_alloc_shared((size_t)tot * 4u); s->b1 = hvs_alloc_shared((size_t)tot * 4u);
            s->ref0 = (float *)malloc((size_t)tot * 4u); s->ref1 = (float *)malloc((size_t)tot * 4u);
            s->ws_stride = (size_t)N * 7u;
            s->ws_base = malloc(HVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating saint_venant buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_sv(R, N, (float *)s->in0.contents, (float *)s->in1.contents, (float *)s->in2.contents);
            hvs_sv_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)tot * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)tot * 4u);
            if (hvs_build_mps_sv(s)) {
                s->has_mps = 1;
                cands[n_cands++] = HC_MPSG_EXL1; cands[n_cands++] = HC_MPSG_EXL0;
                cands[n_cands++] = HC_MPSG_L1;   cands[n_cands++] = HC_MPSG_L0;
            }
            cands[n_cands++] = HC_VFORCE_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(tot * 4ull * 4ull + (uint64_t)R * 32ull);
            flops = 120.0 * (double)tot * (double)Nt;
        } else if (kind == HVS_RICHARDS) {
            uint32_t C = s->d0, N = s->d1, Nt = s->d2;
            uint64_t tot = (uint64_t)C * N;
            if (C > BM_HYDRO_RICHARDS_MAX_COLS || N < BM_HYDRO_RICHARDS_MIN_LAYERS ||
                N > BM_HYDRO_RICHARDS_MAX_LAYERS || tot > BM_HYDRO_RICHARDS_MAX_TOTAL ||
                Nt > BM_HYDRO_RICHARDS_MAX_STEPS) {
                snprintf(message, message_size, "richards dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (tot * 4ull * 10ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "richards exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            s->rich_p = bm_hydro_richards_params_default(C, N, Nt, 0.03f, 20.0f);
            s->rich_p.max_picard = 6u;
            s->rich_p.flags = BM_HYDRO_RICHARDS_FLAG_FIXED_PICARD;
            s->in0 = hvs_alloc_shared((size_t)tot * 4u); s->in1 = hvs_alloc_shared((size_t)C * 8u * 4u);
            s->o0 = hvs_alloc_shared((size_t)tot * 4u); s->o1 = hvs_alloc_shared((size_t)tot * 4u);
            s->b0 = hvs_alloc_shared((size_t)tot * 4u); s->b1 = hvs_alloc_shared((size_t)tot * 4u);
            s->ref0 = (float *)malloc((size_t)tot * 4u); s->ref1 = (float *)malloc((size_t)tot * 4u);
            s->ws_stride = (size_t)N * 9u;
            s->ws_base = malloc(HVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating richards buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_richards(C, N, (float *)s->in0.contents, (float *)s->in1.contents);
            hvs_richards_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)tot * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)tot * 4u);
            cands[n_cands++] = HC_VFORCE_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(tot * 4ull * 3ull + (uint64_t)C * 32ull);
            flops = 85.0 * (double)tot * (double)Nt * (double)s->rich_p.max_picard;
        } else if (kind == HVS_AQUIFER) {
            uint32_t nx = s->d0, ny = s->d1, nit = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_HYDRO_AQUIFER_MIN_DIM || nx > BM_HYDRO_AQUIFER_MAX_DIM ||
                ny < BM_HYDRO_AQUIFER_MIN_DIM || ny > BM_HYDRO_AQUIFER_MAX_DIM ||
                n > BM_HYDRO_AQUIFER_MAX_CELLS || nit > BM_HYDRO_AQUIFER_MAX_ITERS) {
                snprintf(message, message_size, "aquifer dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 32ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "aquifer exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            uint32_t npic = nit >= 2u ? 2u : 1u;
            uint32_t it_per = nit >= 2u ? (nit / 2u) : 1u;
            s->aq_p = bm_hydro_aquifer_params_default(nx, ny, it_per, 10.0f, 10.0f, 1000.0f);
            s->aq_p.storage_s = 0.15f;
            s->aq_p.n_picard = npic;
            s->aq_p.n_steps = 1u;
            s->aq_p.flags = BM_HYDRO_AQUIFER_FLAG_UNCONFINED | BM_HYDRO_AQUIFER_FLAG_FIXED_ITERS;
            s->in0 = hvs_alloc_shared((size_t)n * 4u); s->in1 = hvs_alloc_shared((size_t)n * 4u);
            s->in2 = hvs_alloc_shared((size_t)n * 4u); s->in3 = hvs_alloc_shared((size_t)n * 4u);
            s->in4 = hvs_alloc_shared((size_t)n * 4u);
            s->o0 = hvs_alloc_shared((size_t)n * 4u); s->b0 = hvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u);
            s->ws_base = malloc((size_t)n * 9u * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||!s->o0||!s->b0||!s->ref0||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating aquifer buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_aquifer(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents,
                            (float *)s->in2.contents, (float *)s->in3.contents, (float *)s->in4.contents);
            hvs_aquifer_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            if (hvs_build_mps_aquifer(s)) {
                s->has_mps = 1;
                cands[n_cands++] = HC_MPSG_EXL1; cands[n_cands++] = HC_MPSG_EXL0;
                cands[n_cands++] = HC_MPSG_L1;   cands[n_cands++] = HC_MPSG_L0;
            }
            cands[n_cands++] = HC_VDSP_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(n * 4ull * 10ull * (uint64_t)(npic * it_per));
            flops = 28.0 * (double)n * (double)(npic * it_per);
        } else if (kind == HVS_RUNOFF) {
            uint32_t B = s->d0, Nt = s->d1;
            uint64_t tot = (uint64_t)B * Nt;
            if (B > BM_HYDRO_RUNOFF_MAX_BASINS || Nt > BM_HYDRO_RUNOFF_MAX_STEPS ||
                tot > BM_HYDRO_RUNOFF_MAX_TOTAL) {
                snprintf(message, message_size, "runoff dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (tot * 4ull * 6ull + (uint64_t)B * 64ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "runoff exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            s->run_p = bm_hydro_runoff_params_default(B, Nt, 0.5f);
            s->in0 = hvs_alloc_shared((size_t)tot * 4u); s->in1 = hvs_alloc_shared((size_t)tot * 4u);
            s->in2 = hvs_alloc_shared((size_t)B * 16u * 4u);
            s->o0 = hvs_alloc_shared((size_t)tot * 4u); s->b0 = hvs_alloc_shared((size_t)tot * 4u);
            s->ref0 = (float *)malloc((size_t)tot * 4u);
            s->ws_stride = (size_t)((B + HVS_CPU_THREADS - 1u) / HVS_CPU_THREADS);
            s->ws_base = malloc(HVS_CPU_THREADS * s->ws_stride * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->o0||!s->b0||!s->ref0||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating runoff buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_runoff(B, Nt, (float *)s->in0.contents, (float *)s->in1.contents, (float *)s->in2.contents);
            hvs_runoff_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)tot * 4u);
            cands[n_cands++] = HC_VFORCE_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(tot * 4ull * 3ull + (uint64_t)B * 64ull);
            flops = 32.0 * (double)tot;
        } else {
            // HVS_SEDIMENT
            uint32_t nx = s->d0, ny = s->d1, nst = s->d2;
            uint64_t n = (uint64_t)nx * ny;
            if (nx < BM_HYDRO_SED_MIN_DIM || nx > BM_HYDRO_SED_MAX_DIM ||
                ny < BM_HYDRO_SED_MIN_DIM || ny > BM_HYDRO_SED_MAX_DIM ||
                n > BM_HYDRO_SED_MAX_CELLS || nst > BM_HYDRO_SED_MAX_STEPS) {
                snprintf(message, message_size, "sediment dims out of bounds");
                hvs_release(s); return BM_ERR_ARG;
            }
            if (n * 4ull * 32ull > HVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "sediment exceeds 6 GiB cap");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            s->sed_p = bm_hydro_sediment_params_default(nx, ny, nst, 1.0f, 1.0f, 0.02f);
            s->sed_p.d_long = 0.4f; s->sed_p.d_trans = 0.15f; s->sed_p.k_decay = 0.02f;
            s->sed_p.manning_n = 0.03f; s->sed_p.d50 = 1.0e-3f; s->sed_p.beta_slope = 0.5f;
            s->sed_p.flags = BM_HYDRO_SED_FLAG_PERIODIC;
            s->in0 = hvs_alloc_shared((size_t)n * 4u); s->in1 = hvs_alloc_shared((size_t)n * 4u);
            s->in2 = hvs_alloc_shared((size_t)n * 4u); s->in3 = hvs_alloc_shared((size_t)n * 4u);
            s->in4 = hvs_alloc_shared((size_t)n * 4u);
            s->o0 = hvs_alloc_shared((size_t)n * 4u); s->o1 = hvs_alloc_shared((size_t)n * 4u);
            s->b0 = hvs_alloc_shared((size_t)n * 4u); s->b1 = hvs_alloc_shared((size_t)n * 4u);
            s->ref0 = (float *)malloc((size_t)n * 4u); s->ref1 = (float *)malloc((size_t)n * 4u);
            s->ws_base = malloc((size_t)n * 12u * 4u);
            if (!s->in0||!s->in1||!s->in2||!s->in3||!s->in4||!s->o0||!s->o1||!s->b0||!s->b1||!s->ref0||!s->ref1||!s->ws_base) {
                snprintf(message, message_size, "out of memory allocating sediment buffers");
                hvs_release(s); return BM_ERR_MEMORY;
            }
            hvs_gen_sediment(nx, ny, (float *)s->in0.contents, (float *)s->in1.contents,
                             (float *)s->in2.contents, (float *)s->in3.contents, (float *)s->in4.contents);
            hvs_sediment_base_cpu(s, 0);
            memcpy(s->ref0, s->b0.contents, (size_t)n * 4u);
            memcpy(s->ref1, s->b1.contents, (size_t)n * 4u);
            if (hvs_build_mps_sediment(s)) {
                s->has_mps = 1;
                cands[n_cands++] = HC_MPSG_EXL1; cands[n_cands++] = HC_MPSG_EXL0;
                cands[n_cands++] = HC_MPSG_L1;   cands[n_cands++] = HC_MPSG_L0;
            }
            cands[n_cands++] = HC_VDSP_10C; cands[n_cands++] = HC_GCD_10C;
            bytes = (double)(n * 4ull * 16ull * (uint64_t)nst);
            flops = 240.0 * (double)n * (double)nst;
        }

        // Run ours once, apply --corrupt ours if requested, verify against standalone ref
        st = hvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            hvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) hvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = hvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        char last_fail[160] = "";
        size_t tpos = 0u;

        for (int ci = 0; ci < n_cands; ci++) {
            hvs_cand c = cands[ci];
            bm_status cs = hvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && hvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) snprintf(last_fail, sizeof last_fail, "%s:%s", hvs_cand_name(c), cnote);
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < HVS_TRIAL_WARM_NS) {
                    if (hvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[HVS_TRIAL_SAMPLES];
                for (int r = 0; r < HVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = hvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, HVS_TRIAL_SAMPLES, sizeof(double), hvs_cmp_double);
                    med = ts[HVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", hvs_cand_name(c), med);
                double sh = hvs_shown_4g(med);
                if (sh < best_shown) {
                    best_shown = sh;
                    best_idx = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", hvs_cand_name(c));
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
            hvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = hvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base failed: %s", bm_status_str(st));
            hvs_release(s); return st;
        }
        if (request->corrupt == VS_BASE) hvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = hvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration (<= 4 calls so --cold stays honest)
        for (int w = 0; w < 4; w++) (void)hvs_run_ours_once(s);

        pair->state = s;
        pair->sample = hvs_sample;
        pair->release = hvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 hvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
