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

#include <baremetal/acoustics.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define AVS_CPU_THREADS 10u
#define AVS_TRIAL_SAMPLES 3
#define AVS_TRIAL_WARM_NS 15000000ull
#define AVS_SPIN_TIMEOUT_NS 60000000000ull
#define AVS_MAX_CANDS 8
#define AVS_MAX_RAM_BYTES (6ull << 30)
#define AVS_PI 3.14159265358979323846
#define AVS_TWO_PI 6.28318530717958647692
#define AVS_INV_FOUR_PI 0.07957747154594766788

typedef enum avs_kind {
    AVS_KWAVE = 0,
    AVS_BF = 1,
    AVS_RIR = 2,
    AVS_HOA = 3,
    AVS_PE = 4,
    AVS_RAY = 5,
} avs_kind;

typedef enum avs_cand {
    AC_GCD_10C = 0,
    AC_VDSP_10C = 1,
    AC_VFORCE_10C = 2,
    AC_CBLAS_10C = 3,
    AC_MPSG_EXL1 = 4,
    AC_MPSG_EXL0 = 5,
    AC_MPSG_L1 = 6,
    AC_MPSG_L0 = 7,
} avs_cand;

static id<MTLDevice> g_avs_dev;
static id<MTLCommandQueue> g_avs_q;
static id<MTLSharedEvent> g_avs_ev;
static uint64_t g_avs_sig;

static bm_status avs_open_metal(char *message, size_t message_size)
{
    if (g_avs_dev != nil) return BM_OK;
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
    g_avs_dev = dev;
    g_avs_q = q;
    g_avs_ev = ev;
    return BM_OK;
}

static const char *avs_cand_name(avs_cand c)
{
    switch (c) {
    case AC_GCD_10C: return "gcd.10c";
    case AC_VDSP_10C: return "vdsp.10c";
    case AC_VFORCE_10C: return "vforce.10c";
    case AC_CBLAS_10C: return "cblas.10c";
    case AC_MPSG_EXL1: return "mpsg.exl1";
    case AC_MPSG_EXL0: return "mpsg.exl0";
    case AC_MPSG_L1: return "mpsg.l1.ev";
    case AC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t avs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double avs_u01(uint64_t *st)
{
    return ((double)(avs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int avs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double avs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> avs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_avs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_acoustics_buf avs_buf(id<MTLBuffer> b)
{
    return (bm_acoustics_buf){(__bridge void *)b, 0u};
}

static inline bm_acoustics_buf avs_null(void)
{
    return (bm_acoustics_buf){NULL, 0u};
}

static double avs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-30);
}

static int avs_all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static uint32_t avs_next_pow2(uint32_t n)
{
    if (n <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < n && p < 0x80000000u) p <<= 1u;
    return p;
}

static uint32_t avs_log2_u32(uint32_t n)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    return lg;
}

static inline float avs_ipow_f32(float base, int32_t exp)
{
    float res = 1.0f, b = base;
    int32_t e = exp;
    while (e > 0) {
        if (e & 1) res *= b;
        b *= b;
        e >>= 1;
    }
    return res;
}

static inline float avs_philox_gauss(uint32_t mic, uint32_t sample_idx,
                                     uint64_t seed)
{
    uint32_t c0 = sample_idx, c1 = mic, c2 = 0xA5A55A5Au, c3 = 0x13579BDFu;
    uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    uint32_t k1 = (uint32_t)(seed >> 32) ^ 0x9E3779B9u;
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (uint32_t r = 0u; r < 10u; r++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
    }
    const float sc = 1.0f / 16777216.0f;
    float u0 = (float)(c0 >> 8) * sc - 0.5f;
    float u1 = (float)(c1 >> 8) * sc - 0.5f;
    float u2 = (float)(c2 >> 8) * sc - 0.5f;
    float u3 = (float)(c3 >> 8) * sc - 0.5f;
    return ((u0 + u1) + (u2 + u3)) * 1.7320508075688772f;
}

static bm_status avs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_avs_sig;
    [mcb encodeSignalEvent:g_avs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_avs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > AVS_SPIN_TIMEOUT_NS) {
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

typedef struct avs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} avs_mps_bundle;

typedef struct avs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} avs_mps_args;

static void avs_mps_bundle_clear(avs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void avs_mps_args_clear(avs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int avs_bundle_compile(avs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    avs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_avs_dev];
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
        avs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int avs_args_build(const avs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          avs_mps_args *a)
{
    avs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = in_data[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = out_data[i];
    }
    a->feeds = fd;
    a->results = rd;
    if (b->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l1.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l1.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.targetTensors) [eo addObject:rd[t]];
        a->ex_l1_in = ei;
        a->ex_l1_out = eo;
    }
    if (b->ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l0.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l0.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.targetTensors) [eo addObject:rd[t]];
        a->ex_l0_in = ei;
        a->ex_l0_out = eo;
    }
    return 1;
}

static void avs_encode_mps(MPSCommandBuffer *mcb, const avs_mps_bundle *b,
                           const avs_mps_args *a, avs_cand c)
{
    if (c == AC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (c == AC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (c == AC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == AC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    }
}

// ---------------------------------------------------------------------------
// Portable 1D Radix-2 C2C FFT for zero-malloc GCD baselines
// ---------------------------------------------------------------------------

typedef struct avs_fft_plan {
    uint32_t n;
    uint32_t *br;
    float *twr, *twi;
    float *dc, *ds;
} avs_fft_plan;

static int avs_fft_plan_init(avs_fft_plan *pl, uint32_t n)
{
    memset(pl, 0, sizeof *pl);
    pl->n = n;
    pl->br = (uint32_t *)malloc(n * sizeof(uint32_t));
    pl->twr = (float *)malloc(n * sizeof(float));
    pl->twi = (float *)malloc(n * sizeof(float));
    pl->dc = (float *)malloc(n * sizeof(float));
    pl->ds = (float *)malloc(n * sizeof(float));
    if (!pl->br || !pl->twr || !pl->twi || !pl->dc || !pl->ds) {
        free(pl->br); free(pl->twr); free(pl->twi); free(pl->dc); free(pl->ds);
        memset(pl, 0, sizeof *pl);
        return 0;
    }
    uint32_t lg = avs_log2_u32(n);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t r = 0u, v = i;
        for (uint32_t b = 0u; b < lg; b++) { r = (r << 1u) | (v & 1u); v >>= 1u; }
        pl->br[i] = r;
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t hn = len >> 1u;
        for (uint32_t k = 0u; k < hn; k++) {
            double a = -AVS_TWO_PI * (double)k / (double)len;
            pl->twr[hn + k] = (float)cos(a);
            pl->twi[hn + k] = (float)sin(a);
        }
    }
    for (uint32_t m = 0u; m < n; m++) {
        double a = AVS_PI * (double)m / (2.0 * (double)n);
        pl->dc[m] = (float)cos(a);
        pl->ds[m] = (float)sin(a);
    }
    return 1;
}

static void avs_fft_plan_free(avs_fft_plan *pl)
{
    free(pl->br); free(pl->twr); free(pl->twi); free(pl->dc); free(pl->ds);
    memset(pl, 0, sizeof *pl);
}

static void avs_fft1d(const avs_fft_plan *pl, float *re, float *im, int inv)
{
    const uint32_t n = pl->n;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = pl->br[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sgn = inv ? -1.0f : 1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t hn = len >> 1u;
        const float *wr = pl->twr + hn, *wi = pl->twi + hn;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < hn; k++) {
                float cr = wr[k], ci = wi[k] * sgn;
                float vr = re[i + k + hn], vi = im[i + k + hn];
                float tr = vr * cr - vi * ci;
                float ti = vr * ci + vi * cr;
                float ur = re[i + k], ui = im[i + k];
                re[i + k] = ur + tr; im[i + k] = ui + ti;
                re[i + k + hn] = ur - tr; im[i + k + hn] = ui - ti;
            }
        }
    }
    if (inv) {
        const float inv_n = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= inv_n; im[i] *= inv_n; }
    }
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct avs_state {
    avs_kind kind;
    avs_cand best_cand;
    bm_gpu_acoustics *ctx;

    // Shape dimensions
    uint32_t d0, d1, d2;
    uint32_t nx, ny, nz, M, S, K, C, M_spk, R, F, n_imgs, nfft;

    // Parameters
    bm_acoustics_kwave_params kw_p;
    bm_acoustics_ultrasound_bf_params bf_p;
    bm_acoustics_room_rir_params rir_p;
    bm_acoustics_ambisonics_params hoa_p;
    bm_acoustics_underwater_pe_params pe_p;
    bm_acoustics_ray_trace_params ray_p;

    // Shared Metal buffers (inputs, ours outputs, base outputs)
    id<MTLBuffer> in0, in1, in2, in3, in4, in5;
    id<MTLBuffer> o0, o1, o2, o3;
    id<MTLBuffer> b0, b1, b2, b3;

    // MPSGraph state (with ping-pong scratch buffers for iterative cases)
    int has_mps;
    avs_mps_bundle mps_b;
    avs_mps_args mps_a[2]; // ping-pong args (0 -> 1, 1 -> 0)
    id<MTLBuffer> mps_s[16];
    NSArray<MPSGraphTensorData *> *mps_step_in[2];
    NSArray<MPSGraphTensorData *> *mps_step_out[2];

    // Pre-allocated CPU workspaces & FFT setups for zero-malloc GCD/vDSP baselines
    FFTSetup vdsp_x, vdsp_y, vdsp_1d;
    avs_fft_plan fpx, fpy, fp1;
    void *ws_base;
    size_t ws_stride;
    float *aux0, *aux1, *aux2, *aux3, *aux4, *aux5, *aux6, *aux7;

    // Independent pure-double verification references (sampled or full)
    uint32_t n_chk;
    uint32_t *chk_idx;
    double *ref_chk;
    float *ref_full;
    size_t ref_full_n;
} avs_state;

static void avs_release(void *state)
{
    avs_state *s = (avs_state *)state;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_acoustics_free(s->ctx);
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil; s->in4 = nil; s->in5 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil;
    avs_mps_bundle_clear(&s->mps_b);
    avs_mps_args_clear(&s->mps_a[0]);
    avs_mps_args_clear(&s->mps_a[1]);
    for (int i = 0; i < 16; i++) s->mps_s[i] = nil;
    s->mps_step_in[0] = nil; s->mps_step_in[1] = nil;
    s->mps_step_out[0] = nil; s->mps_step_out[1] = nil;
    if (s->vdsp_x != NULL) vDSP_destroy_fftsetup(s->vdsp_x);
    if (s->vdsp_y != NULL) vDSP_destroy_fftsetup(s->vdsp_y);
    if (s->vdsp_1d != NULL) vDSP_destroy_fftsetup(s->vdsp_1d);
    avs_fft_plan_free(&s->fpx);
    avs_fft_plan_free(&s->fpy);
    avs_fft_plan_free(&s->fp1);
    free(s->ws_base);
    free(s->aux0); free(s->aux1); free(s->aux2); free(s->aux3);
    free(s->aux4); free(s->aux5); free(s->aux6); free(s->aux7);
    free(s->chk_idx);
    free(s->ref_chk);
    free(s->ref_full);
    free(s);
}

// ===========================================================================
// CASE 1: 2D Nonlinear k-Space Pseudospectral Westervelt Solver (kwave)
// ===========================================================================

static void avs_kwave_build_pml(uint32_t n, uint32_t pml_size, float pml_alpha,
                                float c_ref, float h, float dt, float *pml_r,
                                float *pml_u)
{
    for (uint32_t i = 0u; i < n; i++) { pml_r[i] = 1.0f; pml_u[i] = 1.0f; }
    if (pml_size == 0u || pml_alpha == 0.0f) return;
    const float sc = pml_alpha * (c_ref / h) * (0.5f * dt);
    for (uint32_t i = 0u; i < pml_size && i < n; i++) {
        float x_r = (float)(pml_size - i) / (float)pml_size;
        float x_u = ((float)(pml_size - i) - 0.5f) / (float)pml_size;
        if (x_u < 0.0f) x_u = 0.0f;
        float gr = expf(-sc * x_r * x_r * x_r * x_r);
        float gu = expf(-sc * x_u * x_u * x_u * x_u);
        pml_r[i] = gr;
        pml_r[n - 1u - i] = gr;
        pml_u[i] = gu;
        pml_u[n - 1u - i] = gu;
    }
}

static void avs_kwave_fft2d_exec(avs_state *s, int use_vdsp, float *re,
                                 float *im, int inv)
{
    const uint32_t nx = s->nx, ny = s->ny;
    const uint32_t lgx = avs_log2_u32(nx), lgy = avs_log2_u32(ny);
    const FFTDirection dir = inv ? kFFTDirection_Inverse : kFFTDirection_Forward;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Rows in parallel across 10 cores
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t y0 = (uint32_t)((uint64_t)ny * t / AVS_CPU_THREADS);
        uint32_t y1 = (uint32_t)((uint64_t)ny * (t + 1u) / AVS_CPU_THREADS);
        for (uint32_t y = y0; y < y1; y++) {
            float *rr = re + (size_t)y * nx;
            float *ri = im + (size_t)y * nx;
            if (use_vdsp) {
                DSPSplitComplex sc = {rr, ri};
                vDSP_fft_zip(s->vdsp_x, &sc, 1, lgx, dir);
            } else {
                avs_fft1d(&s->fpx, rr, ri, inv);
            }
        }
    });
    // Columns in parallel across 10 cores using per-thread contiguous buffer
    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t x0 = (uint32_t)((uint64_t)nx * t / AVS_CPU_THREADS);
        uint32_t x1 = (uint32_t)((uint64_t)nx * (t + 1u) / AVS_CPU_THREADS);
        float *tr = (float *)((char *)s->ws_base + t * s->ws_stride);
        float *ti = tr + ny;
        for (uint32_t x = x0; x < x1; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                tr[y] = re[(size_t)y * nx + x];
                ti[y] = im[(size_t)y * nx + x];
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {tr, ti};
                vDSP_fft_zip(s->vdsp_y, &sc, 1, lgy, dir);
            } else {
                avs_fft1d(&s->fpy, tr, ti, inv);
            }
            if (use_vdsp && inv) {
                float scf = 1.0f / (float)((size_t)nx * ny);
                for (uint32_t y = 0u; y < ny; y++) {
                    re[(size_t)y * nx + x] = tr[y] * scf;
                    im[(size_t)y * nx + x] = ti[y] * scf;
                }
            } else {
                for (uint32_t y = 0u; y < ny; y++) {
                    re[(size_t)y * nx + x] = tr[y];
                    im[(size_t)y * nx + x] = ti[y];
                }
            }
        }
    });
}

static bm_status avs_kwave_run_cpu(avs_state *s, int use_vdsp)
{
    const uint32_t nx = s->nx, ny = s->ny, steps = s->kw_p.n_steps;
    const size_t N = (size_t)nx * ny;
    const float *p_in = (const float *)s->in0.contents;
    const float *c0 = (const float *)s->in1.contents;
    const float *rho0 = (const float *)s->in2.contents;
    const float *bon_a = (const float *)s->in3.contents;
    float *p_out = (float *)s->b0.contents;

    // aux0: pcur/ux/uy/rx/ry/dp (6*N), aux1: sp_re/sp_im/wk_re/wk_im (4*N)
    // aux2: dxp_r/dxp_i/dyp_r/dyp_i/dxm_r/dxm_i/dym_r/dym_i (8*N)
    // aux3: pml_rx, pml_ux (2*nx), pml_ry, pml_uy (2*ny)
    float *pcur = s->aux0;
    float *ux = pcur + N;
    float *uy = ux + N;
    float *rx = uy + N;
    float *ry = rx + N;
    float *rtot = ry + N;
    float *sp_re = s->aux1;
    float *sp_im = sp_re + N;
    float *wk_re = sp_im + N;
    float *wk_im = wk_re + N;
    const float *dxp_r = s->aux2;
    const float *dxp_i = dxp_r + N;
    const float *dyp_r = dxp_i + N;
    const float *dyp_i = dyp_r + N;
    const float *dxm_r = dyp_i + N;
    const float *dxm_i = dxm_r + N;
    const float *dym_r = dxm_i + N;
    const float *dym_i = dym_r + N;
    const float *pml_rx = s->aux3;
    const float *pml_ux = pml_rx + nx;
    const float *pml_ry = pml_ux + nx;
    const float *pml_uy = pml_ry + ny;
    const float dt = s->kw_p.dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        size_t i0 = N * t / AVS_CPU_THREADS;
        size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
        for (size_t i = i0; i < i1; i++) {
            float pv = p_in[i];
            float c0v = c0[i];
            float r0e = ((pv / c0v) / c0v) * 0.5f;
            pcur[i] = pv; ux[i] = 0.0f; uy[i] = 0.0f;
            rx[i] = r0e; ry[i] = r0e;
        }
    });

    for (uint32_t step = 0u; step < steps; step++) {
        memcpy(sp_re, pcur, N * sizeof(float));
        memset(sp_im, 0, N * sizeof(float));
        avs_kwave_fft2d_exec(s, use_vdsp, sp_re, sp_im, 0);

        // dp/dx -> ux
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = N * t / AVS_CPU_THREADS;
            size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
            for (size_t i = i0; i < i1; i++) {
                float pr = sp_re[i], pi = sp_im[i];
                wk_re[i] = pr * dxp_r[i] - pi * dxp_i[i];
                wk_im[i] = pr * dxp_i[i] + pi * dxp_r[i];
            }
        });
        avs_kwave_fft2d_exec(s, use_vdsp, wk_re, wk_im, 1);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t y0 = (uint32_t)((uint64_t)ny * t / AVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)((uint64_t)ny * (t + 1u) / AVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) {
                size_t r = (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    float pm = pml_ux[x];
                    ux[r + x] = pm * (pm * ux[r + x] - (dt * wk_re[r + x]) / rho0[r + x]);
                }
            }
        });

        // dp/dy -> uy
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = N * t / AVS_CPU_THREADS;
            size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
            for (size_t i = i0; i < i1; i++) {
                float pr = sp_re[i], pi = sp_im[i];
                wk_re[i] = pr * dyp_r[i] - pi * dyp_i[i];
                wk_im[i] = pr * dyp_i[i] + pi * dyp_r[i];
            }
        });
        avs_kwave_fft2d_exec(s, use_vdsp, wk_re, wk_im, 1);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t y0 = (uint32_t)((uint64_t)ny * t / AVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)((uint64_t)ny * (t + 1u) / AVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) {
                size_t r = (size_t)y * nx;
                float pm = pml_uy[y];
                for (uint32_t x = 0u; x < nx; x++) {
                    uy[r + x] = pm * (pm * uy[r + x] - (dt * wk_re[r + x]) / rho0[r + x]);
                }
            }
        });

        // Save pre-step total density
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = N * t / AVS_CPU_THREADS;
            size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
            for (size_t i = i0; i < i1; i++) rtot[i] = rx[i] + ry[i];
        });

        // du_x/dx -> rx
        memcpy(sp_re, ux, N * sizeof(float));
        memset(sp_im, 0, N * sizeof(float));
        avs_kwave_fft2d_exec(s, use_vdsp, sp_re, sp_im, 0);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = N * t / AVS_CPU_THREADS;
            size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
            for (size_t i = i0; i < i1; i++) {
                float ur = sp_re[i], ui = sp_im[i];
                wk_re[i] = ur * dxm_r[i] - ui * dxm_i[i];
                wk_im[i] = ur * dxm_i[i] + ui * dxm_r[i];
            }
        });
        avs_kwave_fft2d_exec(s, use_vdsp, wk_re, wk_im, 1);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t y0 = (uint32_t)((uint64_t)ny * t / AVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)((uint64_t)ny * (t + 1u) / AVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) {
                size_t r = (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = r + x;
                    float pm = pml_rx[x];
                    float reff = rho0[i] + (bon_a[i] > 0.0f ? 2.0f * rtot[i] : 0.0f);
                    rx[i] = pm * (pm * rx[i] - dt * reff * wk_re[i]);
                }
            }
        });

        // du_y/dy -> ry + EOS -> pcur
        memcpy(sp_re, uy, N * sizeof(float));
        memset(sp_im, 0, N * sizeof(float));
        avs_kwave_fft2d_exec(s, use_vdsp, sp_re, sp_im, 0);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = N * t / AVS_CPU_THREADS;
            size_t i1 = N * (t + 1u) / AVS_CPU_THREADS;
            for (size_t i = i0; i < i1; i++) {
                float ur = sp_re[i], ui = sp_im[i];
                wk_re[i] = ur * dym_r[i] - ui * dym_i[i];
                wk_im[i] = ur * dym_i[i] + ui * dym_r[i];
            }
        });
        avs_kwave_fft2d_exec(s, use_vdsp, wk_re, wk_im, 1);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t y0 = (uint32_t)((uint64_t)ny * t / AVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)((uint64_t)ny * (t + 1u) / AVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) {
                size_t r = (size_t)y * nx;
                float pm = pml_ry[y];
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t i = r + x;
                    float reff = rho0[i] + (bon_a[i] > 0.0f ? 2.0f * rtot[i] : 0.0f);
                    ry[i] = pm * (pm * ry[i] - dt * reff * wk_re[i]);
                    float rt = rx[i] + ry[i];
                    float eos = rt + 0.5f * bon_a[i] * ((rt * rt) / rho0[i]);
                    pcur[i] = (c0[i] * c0[i]) * eos;
                }
            }
        });
    }
    memcpy(p_out, pcur, N * sizeof(float));
    return BM_OK;
}

static int avs_build_mps_kwave(avs_state *s)
{
    @autoreleasepool {
        const uint32_t nx = s->nx, ny = s->ny, nxh = (nx >> 1u) + 1u;
        const size_t N = (size_t)nx * ny;
        const size_t Nc = (size_t)ny * nxh;
        NSArray<NSNumber *> *sh_r = @[@(ny), @(nx)];
        NSArray<NSNumber *> *sh_c = @[@(ny), @(nxh)];

        // Allocate ping-pong state buffers (2 sets of p, ux, uy, rx, ry = 10 bufs)
        // plus 4 spectral operator buffers (dxp, dyp, dxm, dym) and 2 PML buffers
        for (int i = 0; i < 10; i++) {
            s->mps_s[i] = avs_alloc_shared(N * sizeof(float));
            if (s->mps_s[i] == nil) return 0;
        }
        for (int i = 10; i < 14; i++) {
            s->mps_s[i] = avs_alloc_shared(Nc * 2u * sizeof(float));
            if (s->mps_s[i] == nil) return 0;
        }
        s->mps_s[14] = avs_alloc_shared(nx * 2u * sizeof(float)); // pml_rx, pml_ux
        s->mps_s[15] = avs_alloc_shared(ny * 2u * sizeof(float)); // pml_ry, pml_uy
        if (s->mps_s[14] == nil || s->mps_s[15] == nil) return 0;

        // Pack half-spectrum D_j+- into MPSDataTypeComplexFloat32 [ny, nxh]
        float *dxp = (float *)s->mps_s[10].contents;
        float *dyp = (float *)s->mps_s[11].contents;
        float *dxm = (float *)s->mps_s[12].contents;
        float *dym = (float *)s->mps_s[13].contents;
        const float *a2 = s->aux2;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nxh; x++) {
                size_t si = (size_t)y * nx + x;
                size_t di = ((size_t)y * nxh + x) * 2u;
                dxp[di + 0u] = a2[0u * N + si]; dxp[di + 1u] = a2[1u * N + si];
                dyp[di + 0u] = a2[2u * N + si]; dyp[di + 1u] = a2[3u * N + si];
                dxm[di + 0u] = a2[4u * N + si]; dxm[di + 1u] = a2[5u * N + si];
                dym[di + 0u] = a2[6u * N + si]; dym[di + 1u] = a2[7u * N + si];
            }
        }
        memcpy(s->mps_s[14].contents, s->aux3, 2u * nx * sizeof(float));
        memcpy(s->mps_s[15].contents, s->aux3 + 2u * nx, 2u * ny * sizeof(float));

        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tp = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"p"];
            MPSGraphTensor *tux = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"ux"];
            MPSGraphTensor *tuy = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"uy"];
            MPSGraphTensor *trx = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"rx"];
            MPSGraphTensor *try_t = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"ry"];
            MPSGraphTensor *tc0 = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"c0"];
            MPSGraphTensor *tr0 = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"r0"];
            MPSGraphTensor *tba = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"ba"];
            MPSGraphTensor *tdxp = [g placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"dxp"];
            MPSGraphTensor *tdyp = [g placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"dyp"];
            MPSGraphTensor *tdxm = [g placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"dxm"];
            MPSGraphTensor *tdym = [g placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"dym"];
            MPSGraphTensor *tpx = [g placeholderWithShape:@[@2, @(nx)] dataType:MPSDataTypeFloat32 name:@"px"];
            MPSGraphTensor *tpy = [g placeholderWithShape:@[@2, @(ny)] dataType:MPSDataTypeFloat32 name:@"py"];

            MPSGraphTensor *prx = [g sliceTensor:tpx dimension:0 start:0 length:1 name:nil];
            MPSGraphTensor *pux = [g sliceTensor:tpx dimension:0 start:1 length:1 name:nil];
            MPSGraphTensor *pry = [g transposeTensor:[g sliceTensor:tpy dimension:0 start:0 length:1 name:nil]
                                           dimension:0 withDimension:1 name:nil];
            MPSGraphTensor *puy = [g transposeTensor:[g sliceTensor:tpy dimension:0 start:1 length:1 name:nil]
                                           dimension:0 withDimension:1 name:nil];
            MPSGraphTensor *cdt = [g constantWithScalar:s->kw_p.dt dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *chalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];

            MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
            fd.inverse = NO;
            fd.scalingMode = MPSGraphFFTScalingModeNone;
            MPSGraphFFTDescriptor *id_d = [MPSGraphFFTDescriptor descriptor];
            id_d.inverse = YES;
            id_d.scalingMode = MPSGraphFFTScalingModeSize;
            id_d.roundToOddHermitean = NO;

            MPSGraphTensor *sp = [g realToHermiteanFFTWithTensor:tp axes:@[@0, @1] descriptor:fd name:nil];
            MPSGraphTensor *dpx = [g HermiteanToRealFFTWithTensor:
                [g multiplicationWithPrimaryTensor:sp secondaryTensor:tdxp name:nil]
                axes:@[@0, @1] descriptor:id_d name:nil];
            MPSGraphTensor *dpy = [g HermiteanToRealFFTWithTensor:
                [g multiplicationWithPrimaryTensor:sp secondaryTensor:tdyp name:nil]
                axes:@[@0, @1] descriptor:id_d name:nil];

            MPSGraphTensor *ux_n = [g multiplicationWithPrimaryTensor:pux secondaryTensor:
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pux secondaryTensor:tux name:nil]
                    secondaryTensor:[g divisionWithPrimaryTensor:
                        [g multiplicationWithPrimaryTensor:cdt secondaryTensor:dpx name:nil]
                        secondaryTensor:tr0 name:nil] name:nil] name:nil];
            MPSGraphTensor *uy_n = [g multiplicationWithPrimaryTensor:puy secondaryTensor:
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:puy secondaryTensor:tuy name:nil]
                    secondaryTensor:[g divisionWithPrimaryTensor:
                        [g multiplicationWithPrimaryTensor:cdt secondaryTensor:dpy name:nil]
                        secondaryTensor:tr0 name:nil] name:nil] name:nil];

            MPSGraphTensor *rtot = [g additionWithPrimaryTensor:trx secondaryTensor:try_t name:nil];
            MPSGraphTensor *reff = [g additionWithPrimaryTensor:tr0 secondaryTensor:
                [g multiplicationWithPrimaryTensor:c2 secondaryTensor:rtot name:nil] name:nil];

            MPSGraphTensor *sux = [g realToHermiteanFFTWithTensor:ux_n axes:@[@0, @1] descriptor:fd name:nil];
            MPSGraphTensor *suy = [g realToHermiteanFFTWithTensor:uy_n axes:@[@0, @1] descriptor:fd name:nil];
            MPSGraphTensor *dux = [g HermiteanToRealFFTWithTensor:
                [g multiplicationWithPrimaryTensor:sux secondaryTensor:tdxm name:nil]
                axes:@[@0, @1] descriptor:id_d name:nil];
            MPSGraphTensor *duy = [g HermiteanToRealFFTWithTensor:
                [g multiplicationWithPrimaryTensor:suy secondaryTensor:tdym name:nil]
                axes:@[@0, @1] descriptor:id_d name:nil];

            MPSGraphTensor *rx_n = [g multiplicationWithPrimaryTensor:prx secondaryTensor:
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:prx secondaryTensor:trx name:nil]
                    secondaryTensor:[g multiplicationWithPrimaryTensor:cdt secondaryTensor:
                        [g multiplicationWithPrimaryTensor:reff secondaryTensor:dux name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *ry_n = [g multiplicationWithPrimaryTensor:pry secondaryTensor:
                [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:pry secondaryTensor:try_t name:nil]
                    secondaryTensor:[g multiplicationWithPrimaryTensor:cdt secondaryTensor:
                        [g multiplicationWithPrimaryTensor:reff secondaryTensor:duy name:nil] name:nil] name:nil] name:nil];

            MPSGraphTensor *rn = [g additionWithPrimaryTensor:rx_n secondaryTensor:ry_n name:nil];
            MPSGraphTensor *eos = [g additionWithPrimaryTensor:rn secondaryTensor:
                [g multiplicationWithPrimaryTensor:chalf secondaryTensor:
                    [g multiplicationWithPrimaryTensor:tba secondaryTensor:
                        [g divisionWithPrimaryTensor:
                            [g multiplicationWithPrimaryTensor:rn secondaryTensor:rn name:nil]
                            secondaryTensor:tr0 name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *p_n = [g multiplicationWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:tc0 secondaryTensor:tc0 name:nil]
                secondaryTensor:eos name:nil];

            NSArray<MPSGraphTensor *> *feeds = @[
                tp, tux, tuy, trx, try_t, tc0, tr0, tba, tdxp, tdyp, tdxm, tdym, tpx, tpy
            ];
            MPSGraphShapedType *st_r = [[MPSGraphShapedType alloc] initWithShape:sh_r dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *st_c = [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeComplexFloat32];
            MPSGraphShapedType *st_px = [[MPSGraphShapedType alloc] initWithShape:@[@2, @(nx)] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *st_py = [[MPSGraphShapedType alloc] initWithShape:@[@2, @(ny)] dataType:MPSDataTypeFloat32];
            NSArray<MPSGraphShapedType *> *ftypes = @[
                st_r, st_r, st_r, st_r, st_r, st_r, st_r, st_r,
                st_c, st_c, st_c, st_c, st_px, st_py
            ];
            NSArray<MPSGraphTensor *> *targets = @[p_n, ux_n, uy_n, rx_n, ry_n];
            if (!avs_bundle_compile(&s->mps_b, g, feeds, ftypes, targets)) return 0;

            MPSGraphTensorData *td_c0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh_r dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh_r dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_ba = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:sh_r dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_dxp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[10] shape:sh_c dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *td_dyp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[11] shape:sh_c dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *td_dxm = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[12] shape:sh_c dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *td_dym = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[13] shape:sh_c dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *td_px = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[14] shape:@[@2, @(nx)] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_py = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[15] shape:@[@2, @(ny)] dataType:MPSDataTypeFloat32];

            MPSGraphTensorData *stA[5], *stB[5];
            for (int k = 0; k < 5; k++) {
                stA[k] = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[k] shape:sh_r dataType:MPSDataTypeFloat32];
                stB[k] = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[5 + k] shape:sh_r dataType:MPSDataTypeFloat32];
            }
            NSArray *in0 = @[stA[0], stA[1], stA[2], stA[3], stA[4], td_c0, td_r0, td_ba, td_dxp, td_dyp, td_dxm, td_dym, td_px, td_py];
            NSArray *out0 = @[stB[0], stB[1], stB[2], stB[3], stB[4]];
            NSArray *in1 = @[stB[0], stB[1], stB[2], stB[3], stB[4], td_c0, td_r0, td_ba, td_dxp, td_dyp, td_dxm, td_dym, td_px, td_py];
            NSArray *out1 = @[stA[0], stA[1], stA[2], stA[3], stA[4]];
            avs_args_build(&s->mps_b, in0, out0, &s->mps_a[0]);
            avs_args_build(&s->mps_b, in1, out1, &s->mps_a[1]);
        } @catch (NSException *ex) {
            (void)ex;
            avs_mps_bundle_clear(&s->mps_b);
            return 0;
        }
        return 1;
    }
}

static bm_status avs_kwave_run_mps(avs_state *s, avs_cand c)
{
    @autoreleasepool {
        const size_t N = (size_t)s->nx * s->ny;
        const float *p_in = (const float *)s->in0.contents;
        const float *c0 = (const float *)s->in1.contents;
        float *p0 = (float *)s->mps_s[0].contents;
        float *ux0 = (float *)s->mps_s[1].contents;
        float *uy0 = (float *)s->mps_s[2].contents;
        float *rx0 = (float *)s->mps_s[3].contents;
        float *ry0 = (float *)s->mps_s[4].contents;
        for (size_t i = 0u; i < N; i++) {
            float pv = p_in[i], cv = c0[i];
            float r0e = ((pv / cv) / cv) * 0.5f;
            p0[i] = pv; ux0[i] = 0.0f; uy0[i] = 0.0f; rx0[i] = r0e; ry0[i] = r0e;
        }
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            for (uint32_t step = 0u; step < s->kw_p.n_steps; step++) {
                avs_encode_mps(mcb, &s->mps_b, &s->mps_a[step & 1u], c);
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        bm_status st = avs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;
        int fin_slot = (s->kw_p.n_steps & 1u) ? 5 : 0;
        memcpy(s->b0.contents, s->mps_s[fin_slot].contents, N * sizeof(float));
        return BM_OK;
    }
}

// ===========================================================================
// CASE 2: Medical Ultrasound DAS + Coherence-Factor B-Mode Beamformer
// ===========================================================================

static bm_status avs_bf_run_cpu(avs_state *s, int use_vforce)
{
    const bm_acoustics_ultrasound_bf_params *p = &s->bf_p;
    const uint32_t B = p->batch, nx = p->nx_img, nz = p->nz_img;
    const uint32_t M = p->n_elements, S = p->n_samples;
    const uint32_t nfft = s->nfft, lg = avs_log2_u32(nfft);
    const float *rf_data = (const float *)s->in0.contents;
    const float *ex = (const float *)s->in1.contents;
    const float *ez = (const float *)s->in2.contents;
    const float *gx = (const float *)s->in3.contents;
    const float *gz = (const float *)s->in4.contents;
    float *rf_out = (float *)s->b0.contents;
    float *env_out = (float *)s->b1.contents;
    float *bm_out = (float *)s->b2.contents;
    const float fs_c = p->fs / p->c0;
    const float t0_s = p->t0 * p->fs;
    const float sin_tx = sinf(p->tx_angle), cos_tx = cosf(p->tx_angle);
    const float fnum = p->f_number, s_max = (float)(S - 1u);
    const float db_floor = -p->dynamic_range_db, ref_amp = p->ref_amp;
    const uint32_t total_lines = B * nx;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t l0 = (uint32_t)((uint64_t)total_lines * t / AVS_CPU_THREADS);
        uint32_t l1 = (uint32_t)((uint64_t)total_lines * (t + 1u) / AVS_CPU_THREADS);
        float *ws = (float *)((char *)s->ws_base + t * s->ws_stride);
        float *hr = ws;
        float *hi = hr + nfft;
        float *tmp_sq = hi + nfft;
        float *tmp_d = tmp_sq + M;
        float *tmp_w = tmp_d + M;
        float *ybuf = tmp_w + M;

        for (uint32_t line = l0; line < l1; line++) {
            uint32_t b = line / nx, ix = line % nx;
            float xp = gx[ix];
            const float *rf_b = rf_data + (size_t)b * M * S;
            size_t off = ((size_t)b * nx + ix) * nz;
            float *ro = rf_out + off, *eo = env_out + off, *bo = bm_out + off;

            for (uint32_t iz = 0u; iz < nz; iz++) {
                float zp = gz[iz];
                float d_tx = xp * sin_tx + zp * cos_tx;
                float half_ap = (fnum > 0.0f) ? (fabsf(zp) / (2.0f * fnum)) : 0.0f;
                float sum_w = 0.0f, sum_wv = 0.0f, ymax = 0.0f;
                uint32_t m_act = 0u;

                if (use_vforce) {
                    int mi = (int)M;
                    for (uint32_t m = 0u; m < M; m++) {
                        float dxm = xp - ex[m], dzm = zp - ez[m];
                        tmp_sq[m] = dxm * dxm + dzm * dzm;
                        float adx = fabsf(dxm);
                        tmp_w[m] = (fnum > 0.0f && half_ap > 0.0f && adx < half_ap)
                                       ? ((float)(0.5 * AVS_PI) * (adx / half_ap))
                                       : (float)(0.5 * AVS_PI);
                    }
                    vvsqrtf(tmp_d, tmp_sq, &mi);
                    vvcosf(tmp_sq, tmp_w, &mi);
                    for (uint32_t m = 0u; m < M; m++) {
                        float dxm = xp - ex[m];
                        float w = 1.0f;
                        if (fnum > 0.0f) {
                            if (half_ap <= 0.0f) { if (dxm != 0.0f) continue; }
                            else {
                                if (fabsf(dxm) >= half_ap) continue;
                                w = tmp_sq[m] * tmp_sq[m];
                            }
                        }
                        float s_idx = (d_tx + tmp_d[m]) * fs_c - t0_s;
                        if (s_idx < 0.0f || s_idx > s_max) continue;
                        int32_t i0 = (int32_t)floorf(s_idx);
                        float val;
                        const float *sig = rf_b + (size_t)m * S;
                        if ((uint32_t)i0 >= S - 1u) val = sig[S - 1u];
                        else {
                            float a = s_idx - (float)i0;
                            val = sig[i0] + a * (sig[i0 + 1] - sig[i0]);
                        }
                        sum_w += w;
                        sum_wv += w * val;
                        ybuf[m_act++] = val;
                        float av = fabsf(val);
                        if (av > ymax) ymax = av;
                    }
                } else {
                    for (uint32_t m = 0u; m < M; m++) {
                        float dxm = xp - ex[m];
                        float w = 1.0f;
                        if (fnum > 0.0f) {
                            float adx = fabsf(dxm);
                            if (adx >= half_ap) continue;
                            float u = adx / half_ap;
                            float ch = cosf((float)(0.5 * AVS_PI) * u);
                            w = ch * ch;
                        }
                        float dzm = zp - ez[m];
                        float d_rx = sqrtf(fmaf(dxm, dxm, dzm * dzm));
                        float s_idx = fmaf(d_tx + d_rx, fs_c, -t0_s);
                        if (s_idx < 0.0f || s_idx > s_max) continue;
                        int32_t i0 = (int32_t)floorf(s_idx);
                        float val;
                        const float *sig = rf_b + (size_t)m * S;
                        if ((uint32_t)i0 >= S - 1u) val = sig[S - 1u];
                        else {
                            float a = s_idx - (float)i0;
                            val = fmaf(a, sig[i0 + 1] - sig[i0], sig[i0]);
                        }
                        sum_w += w;
                        sum_wv += w * val;
                        ybuf[m_act++] = val;
                        float av = fabsf(val);
                        if (av > ymax) ymax = av;
                    }
                }
                float das = (sum_w > 0.0f) ? (sum_wv / sum_w) : 0.0f;
                float cf = 0.0f;
                if (m_act > 0u && ymax > 0.0f) {
                    float qs = 0.0f, qq = 0.0f;
                    for (uint32_t k = 0u; k < m_act; k++) {
                        float q = ybuf[k] / ymax;
                        qs += q; qq += q * q;
                    }
                    cf = (qs * qs) / ((float)m_act * qq);
                    if (cf < 0.0f) cf = 0.0f;
                    if (cf > 1.0f) cf = 1.0f;
                }
                float rv = p->use_cf ? (cf * das) : das;
                ro[iz] = rv;
                hr[iz] = rv;
                hi[iz] = 0.0f;
            }
            for (uint32_t k = nz; k < nfft; k++) { hr[k] = 0.0f; hi[k] = 0.0f; }
            if (use_vforce) {
                DSPSplitComplex sc = {hr, hi};
                vDSP_fft_zip(s->vdsp_1d, &sc, 1, lg, kFFTDirection_Forward);
                uint32_t hn = nfft >> 1u;
                for (uint32_t k = 1u; k < hn; k++) { hr[k] *= 2.0f; hi[k] *= 2.0f; }
                for (uint32_t k = hn + 1u; k < nfft; k++) { hr[k] = 0.0f; hi[k] = 0.0f; }
                vDSP_fft_zip(s->vdsp_1d, &sc, 1, lg, kFFTDirection_Inverse);
                float inv_n = 1.0f / (float)nfft;
                vDSP_vsmul(hr, 1, &inv_n, hr, 1, nz);
                vDSP_vsmul(hi, 1, &inv_n, hi, 1, nz);
                int nzi = (int)nz;
                vDSP_vdist(hr, 1, hi, 1, eo, 1, nz);
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    float r = eo[iz] / ref_amp;
                    hr[iz] = r > 1e-30f ? r : 1e-30f;
                }
                vvlog10f(hi, hr, &nzi);
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    float db = (eo[iz] > 0.0f) ? (20.0f * hi[iz]) : db_floor;
                    bo[iz] = db < db_floor ? db_floor : db;
                }
            } else {
                avs_fft1d(&s->fp1, hr, hi, 0);
                uint32_t hn = nfft >> 1u;
                for (uint32_t k = 1u; k < hn; k++) { hr[k] *= 2.0f; hi[k] *= 2.0f; }
                for (uint32_t k = hn + 1u; k < nfft; k++) { hr[k] = 0.0f; hi[k] = 0.0f; }
                avs_fft1d(&s->fp1, hr, hi, 1);
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    float ev = hypotf(hr[iz], hi[iz]);
                    eo[iz] = ev;
                    float ratio = ev / ref_amp;
                    float db = (ratio > 0.0f) ? (20.0f * log10f(ratio)) : db_floor;
                    bo[iz] = db < db_floor ? db_floor : db;
                }
            }
        }
    });
    return BM_OK;
}

static int avs_build_mps_bf(avs_state *s)
{
    @autoreleasepool {
        const bm_acoustics_ultrasound_bf_params *p = &s->bf_p;
        const uint32_t nx = p->nx_img, nz = p->nz_img, M = p->n_elements, S = p->n_samples;
        const uint32_t nfft = s->nfft;
        // 1-frame graph encoded B times in 1 MPSCommandBuffer to stay well inside RAM cap
        if ((uint64_t)nx * nz * M * 16ull > (512ull << 20)) return 0;

        s->mps_s[0] = avs_alloc_shared((size_t)M * S * sizeof(float)); // 1-frame rf
        s->mps_s[1] = avs_alloc_shared((size_t)nx * nz * sizeof(float)); // 1-frame rf_out
        s->mps_s[2] = avs_alloc_shared((size_t)nx * nz * sizeof(float)); // 1-frame env_out
        s->mps_s[3] = avs_alloc_shared((size_t)nx * nz * sizeof(float)); // 1-frame bm_out
        if (!s->mps_s[0] || !s->mps_s[1] || !s->mps_s[2] || !s->mps_s[3]) return 0;

        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *trf = [g placeholderWithShape:@[@(M), @(S)] dataType:MPSDataTypeFloat32 name:@"rf"];
            MPSGraphTensor *tex = [g placeholderWithShape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32 name:@"ex"];
            MPSGraphTensor *tez = [g placeholderWithShape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32 name:@"ez"];
            MPSGraphTensor *tgx = [g placeholderWithShape:@[@(nx), @1, @1] dataType:MPSDataTypeFloat32 name:@"gx"];
            MPSGraphTensor *tgz = [g placeholderWithShape:@[@1, @(nz), @1] dataType:MPSDataTypeFloat32 name:@"gz"];

            MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:tgx secondaryTensor:tex name:nil];
            MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:tgz secondaryTensor:tez name:nil];
            MPSGraphTensor *d_rx = [g squareRootWithTensor:
                [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:dx name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:dz name:nil] name:nil] name:nil];
            MPSGraphTensor *d_tx = [g additionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:tgx secondaryTensor:[g constantWithScalar:sinf(p->tx_angle) dataType:MPSDataTypeFloat32] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:tgz secondaryTensor:[g constantWithScalar:cosf(p->tx_angle) dataType:MPSDataTypeFloat32] name:nil] name:nil];

            MPSGraphTensor *c_fsc = [g constantWithScalar:(p->fs / p->c0) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_t0s = [g constantWithScalar:(p->t0 * p->fs) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *s_idx = [g subtractionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:d_tx secondaryTensor:d_rx name:nil]
                                   secondaryTensor:c_fsc name:nil]
                secondaryTensor:c_t0s name:nil];

            // Apodization weight w [nx, nz, M]
            MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *c_smax = [g constantWithScalar:(float)(S - 1u) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *in_rng = [g logicalANDWithPrimaryTensor:
                [g greaterThanOrEqualToWithPrimaryTensor:s_idx secondaryTensor:c_zero name:nil]
                secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:s_idx secondaryTensor:c_smax name:nil] name:nil];
            MPSGraphTensor *w;
            if (p->f_number > 0.0f) {
                MPSGraphTensor *half_ap = [g divisionWithPrimaryTensor:[g absoluteWithTensor:tgz name:nil]
                                                       secondaryTensor:[g constantWithScalar:(2.0f * p->f_number) dataType:MPSDataTypeFloat32] name:nil];
                MPSGraphTensor *adx = [g absoluteWithTensor:dx name:nil];
                MPSGraphTensor *u_ok = [g lessThanWithPrimaryTensor:adx secondaryTensor:half_ap name:nil];
                MPSGraphTensor *u_cl = [g clampWithTensor:[g divisionWithPrimaryTensor:adx secondaryTensor:half_ap name:nil] minValueTensor:c_zero maxValueTensor:c_one name:nil];
                MPSGraphTensor *ch = [g cosWithTensor:[g multiplicationWithPrimaryTensor:u_cl secondaryTensor:[g constantWithScalar:(float)(0.5 * AVS_PI) dataType:MPSDataTypeFloat32] name:nil] name:nil];
                MPSGraphTensor *w_raw = [g multiplicationWithPrimaryTensor:ch secondaryTensor:ch name:nil];
                in_rng = [g logicalANDWithPrimaryTensor:in_rng secondaryTensor:u_ok name:nil];
                w = [g selectWithPredicateTensor:in_rng truePredicateTensor:w_raw falsePredicateTensor:c_zero name:nil];
            } else {
                w = [g selectWithPredicateTensor:in_rng truePredicateTensor:c_one falsePredicateTensor:c_zero name:nil];
            }

            // Linear gather from rf [M, S] flattened to [M * S]
            MPSGraphTensor *s_cl = [g clampWithTensor:s_idx minValueTensor:c_zero maxValueTensor:c_smax name:nil];
            MPSGraphTensor *s_fl = [g floorWithTensor:s_cl name:nil];
            MPSGraphTensor *frac = [g subtractionWithPrimaryTensor:s_cl secondaryTensor:s_fl name:nil];
            MPSGraphTensor *i0 = [g castTensor:s_fl toType:MPSDataTypeInt32 name:nil];
            MPSGraphTensor *i1 = [g minimumWithPrimaryTensor:[g additionWithPrimaryTensor:i0 secondaryTensor:[g constantWithScalar:1 dataType:MPSDataTypeInt32] name:nil]
                                             secondaryTensor:[g constantWithScalar:(int32_t)(S - 1u) dataType:MPSDataTypeInt32] name:nil];
            MPSGraphTensor *m_idx = [g coordinateAlongAxis:2 withShape:@[@1, @1, @(M)] name:nil];
            MPSGraphTensor *m_off = [g multiplicationWithPrimaryTensor:m_idx secondaryTensor:[g constantWithScalar:(int32_t)S dataType:MPSDataTypeInt32] name:nil];
            MPSGraphTensor *rf_flat = [g reshapeTensor:trf withShape:@[@(M * S)] name:nil];
            MPSGraphTensor *g0 = [g gatherWithUpdatesTensor:rf_flat indicesTensor:[g additionWithPrimaryTensor:m_off secondaryTensor:i0 name:nil] axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *g1 = [g gatherWithUpdatesTensor:rf_flat indicesTensor:[g additionWithPrimaryTensor:m_off secondaryTensor:i1 name:nil] axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *val_raw = [g additionWithPrimaryTensor:g0 secondaryTensor:
                [g multiplicationWithPrimaryTensor:frac secondaryTensor:[g subtractionWithPrimaryTensor:g1 secondaryTensor:g0 name:nil] name:nil] name:nil];
            MPSGraphTensor *val = [g selectWithPredicateTensor:in_rng truePredicateTensor:val_raw falsePredicateTensor:c_zero name:nil];

            MPSGraphTensor *sum_w = [g reductionSumWithTensor:w axis:2 name:nil];
            MPSGraphTensor *sum_wv = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:w secondaryTensor:val name:nil] axis:2 name:nil];
            MPSGraphTensor *c_eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *das = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:sum_w secondaryTensor:c_zero name:nil]
                                           truePredicateTensor:[g divisionWithPrimaryTensor:sum_wv secondaryTensor:[g maximumWithPrimaryTensor:sum_w secondaryTensor:c_eps name:nil] name:nil]
                                          falsePredicateTensor:c_zero name:nil];
            MPSGraphTensor *m_act = [g reductionSumWithTensor:[g castTensor:in_rng toType:MPSDataTypeFloat32 name:nil] axis:2 name:nil];
            MPSGraphTensor *q_sum = [g reductionSumWithTensor:val axis:2 name:nil];
            MPSGraphTensor *q_sq = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:val secondaryTensor:val name:nil] axis:2 name:nil];
            MPSGraphTensor *cf_den = [g multiplicationWithPrimaryTensor:m_act secondaryTensor:q_sq name:nil];
            MPSGraphTensor *cf_raw = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q_sum secondaryTensor:q_sum name:nil]
                                                  secondaryTensor:[g maximumWithPrimaryTensor:cf_den secondaryTensor:c_eps name:nil] name:nil];
            MPSGraphTensor *cf = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:cf_den secondaryTensor:c_zero name:nil]
                                          truePredicateTensor:[g clampWithTensor:cf_raw minValueTensor:c_zero maxValueTensor:c_one name:nil]
                                         falsePredicateTensor:c_zero name:nil];
            MPSGraphTensor *rf_2d = [g reshapeTensor:(p->use_cf ? [g multiplicationWithPrimaryTensor:cf secondaryTensor:das name:nil] : das)
                                           withShape:@[@(nx), @(nz)] name:nil];

            // Analytic Hilbert envelope via FFT along axis 1
            MPSGraphTensor *rf_pad = (nfft > nz)
                ? [g padTensor:rf_2d withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @0] rightPadding:@[@0, @(nfft - nz)] constantValue:0.0 name:nil]
                : rf_2d;
            MPSGraphTensor *rf_c = [g complexTensorWithRealTensor:rf_pad imaginaryTensor:[g constantWithScalar:0.0 shape:@[@(nx), @(nfft)] dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
            fd.inverse = NO; fd.scalingMode = MPSGraphFFTScalingModeNone;
            MPSGraphFFTDescriptor *id_d = [MPSGraphFFTDescriptor descriptor];
            id_d.inverse = YES; id_d.scalingMode = MPSGraphFFTScalingModeSize;
            MPSGraphTensor *spec = [g fastFourierTransformWithTensor:rf_c axes:@[@1] descriptor:fd name:nil];
            // Hilbert multiplier h[k]: 1 at 0 and nfft/2, 2 for 1..nfft/2-1, 0 for > nfft/2
            float *hm = (float *)calloc((size_t)nfft * 2u, sizeof(float));
            hm[0] = 1.0f; hm[(nfft >> 1u) * 2u] = 1.0f;
            for (uint32_t k = 1u; k < (nfft >> 1u); k++) hm[k * 2u] = 2.0f;
            NSData *hdata = [NSData dataWithBytes:hm length:(size_t)nfft * 8u];
            free(hm);
            MPSGraphTensor *th = [g constantWithData:hdata shape:@[@1, @(nfft)] dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensor *an = [g fastFourierTransformWithTensor:[g multiplicationWithPrimaryTensor:spec secondaryTensor:th name:nil]
                                                              axes:@[@1] descriptor:id_d name:nil];
            MPSGraphTensor *an_sl = [g sliceTensor:an dimension:1 start:0 length:(NSInteger)nz name:nil];
            MPSGraphTensor *ar = [g realPartOfTensor:an_sl name:nil];
            MPSGraphTensor *ai = [g imaginaryPartOfTensor:an_sl name:nil];
            MPSGraphTensor *env_2d = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ar secondaryTensor:ar name:nil]
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:ai secondaryTensor:ai name:nil] name:nil] name:nil];
            MPSGraphTensor *ratio = [g divisionWithPrimaryTensor:env_2d secondaryTensor:[g constantWithScalar:p->ref_amp dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *db_raw = [g multiplicationWithPrimaryTensor:[g constantWithScalar:20.0 dataType:MPSDataTypeFloat32]
                secondaryTensor:[g logarithmBase10WithTensor:[g maximumWithPrimaryTensor:ratio secondaryTensor:c_eps name:nil] name:nil] name:nil];
            MPSGraphTensor *db_fl = [g constantWithScalar:(-p->dynamic_range_db) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *bm_2d = [g maximumWithPrimaryTensor:[g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:ratio secondaryTensor:c_zero name:nil]
                                                                         truePredicateTensor:db_raw falsePredicateTensor:db_fl name:nil]
                                                secondaryTensor:db_fl name:nil];

            NSArray *feeds = @[trf, tex, tez, tgx, tgz];
            NSArray *ftypes = @[
                [[MPSGraphShapedType alloc] initWithShape:@[@(M), @(S)] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@(nx), @1, @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@1, @(nz), @1] dataType:MPSDataTypeFloat32],
            ];
            NSArray *targets = @[rf_2d, env_2d, bm_2d];
            if (!avs_bundle_compile(&s->mps_b, g, feeds, ftypes, targets)) return 0;

            NSArray *in_d = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[0] shape:@[@(M), @(S)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:@[@1, @1, @(M)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:@[@(nx), @1, @1] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in4 shape:@[@1, @(nz), @1] dataType:MPSDataTypeFloat32],
            ];
            NSArray *out_d = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[1] shape:@[@(nx), @(nz)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[2] shape:@[@(nx), @(nz)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[3] shape:@[@(nx), @(nz)] dataType:MPSDataTypeFloat32],
            ];
            avs_args_build(&s->mps_b, in_d, out_d, &s->mps_a[0]);
        } @catch (NSException *ex) {
            (void)ex;
            avs_mps_bundle_clear(&s->mps_b);
            return 0;
        }
        return 1;
    }
}

static bm_status avs_bf_run_mps(avs_state *s, avs_cand c)
{
    @autoreleasepool {
        const bm_acoustics_ultrasound_bf_params *p = &s->bf_p;
        const size_t rf_frame = (size_t)p->n_elements * p->n_samples * sizeof(float);
        const size_t img_frame = (size_t)p->nx_img * p->nz_img * sizeof(float);
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            for (uint32_t b = 0u; b < p->batch; b++) {
                id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
                [bl1 copyFromBuffer:s->in0 sourceOffset:(size_t)b * rf_frame
                           toBuffer:s->mps_s[0] destinationOffset:0u size:rf_frame];
                [bl1 endEncoding];
                avs_encode_mps(mcb, &s->mps_b, &s->mps_a[0], c);
                id<MTLBlitCommandEncoder> bl2 = [mcb blitCommandEncoder];
                [bl2 copyFromBuffer:s->mps_s[1] sourceOffset:0u toBuffer:s->b0 destinationOffset:(size_t)b * img_frame size:img_frame];
                [bl2 copyFromBuffer:s->mps_s[2] sourceOffset:0u toBuffer:s->b1 destinationOffset:(size_t)b * img_frame size:img_frame];
                [bl2 copyFromBuffer:s->mps_s[3] sourceOffset:0u toBuffer:s->b2 destinationOffset:(size_t)b * img_frame size:img_frame];
                [bl2 endEncoding];
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        return avs_wait_mps_cb(mcb);
    }
}

// ===========================================================================
// CASE 3: 3D Image-Source Method + Philox Late-Tail Room RIR & Schroeder
// ===========================================================================

static bm_status avs_rir_run_cpu(avs_state *s, int use_vforce)
{
    const bm_acoustics_room_rir_params *p = &s->rir_p;
    const uint32_t M = p->n_mics, T = p->n_samples;
    const int32_t H = (int32_t)p->sinc_half_width;
    const uint32_t n_imgs = s->n_imgs;
    const float *mic_pos = (const float *)s->in0.contents;
    float *rir_out = (float *)s->b0.contents;
    float *edc_out = (float *)s->b1.contents;
    float *met_out = (float *)s->b2.contents;
    // Build image table inside timed call (matches ours!)
    const int32_t K = (int32_t)p->ism_order;
    const float Lx = p->room_dims[0], Ly = p->room_dims[1], Lz = p->room_dims[2];
    const float sx = p->src_pos[0], sy = p->src_pos[1], sz = p->src_pos[2];
    float bx0 = sqrtf(1.0f - p->wall_alpha[0]), bx1 = sqrtf(1.0f - p->wall_alpha[1]);
    float by0 = sqrtf(1.0f - p->wall_alpha[2]), by1 = sqrtf(1.0f - p->wall_alpha[3]);
    float bz0 = sqrtf(1.0f - p->wall_alpha[4]), bz1 = sqrtf(1.0f - p->wall_alpha[5]);
    float *ix_arr = s->aux0, *iy_arr = ix_arr + n_imgs, *iz_arr = iy_arr + n_imgs, *ig_arr = iz_arr + n_imgs;
    uint32_t cnt = 0u;
    for (int32_t ix = -K; ix <= K; ix++) {
        int32_t ax = ix < 0 ? -ix : ix;
        float px = ((ix & 1) == 0) ? ((float)ix * Lx + sx) : ((float)(ix + 1) * Lx - sx);
        float gx = avs_ipow_f32(bx0, ix >= 0 ? ix / 2 : (ax + 1) / 2) *
                   avs_ipow_f32(bx1, ix >= 0 ? (ix + 1) / 2 : ax / 2);
        int32_t rem_y = K - ax;
        for (int32_t iy = -rem_y; iy <= rem_y; iy++) {
            int32_t ay = iy < 0 ? -iy : iy;
            float py = ((iy & 1) == 0) ? ((float)iy * Ly + sy) : ((float)(iy + 1) * Ly - sy);
            float gxy = gx * avs_ipow_f32(by0, iy >= 0 ? iy / 2 : (ay + 1) / 2) *
                        avs_ipow_f32(by1, iy >= 0 ? (iy + 1) / 2 : ay / 2);
            int32_t rem_z = rem_y - ay;
            for (int32_t iz = -rem_z; iz <= rem_z; iz++) {
                int32_t az = iz < 0 ? -iz : iz;
                float pz = ((iz & 1) == 0) ? ((float)iz * Lz + sz) : ((float)(iz + 1) * Lz - sz);
                float g = gxy * avs_ipow_f32(bz0, iz >= 0 ? iz / 2 : (az + 1) / 2) *
                          avs_ipow_f32(bz1, iz >= 0 ? (iz + 1) / 2 : az / 2);
                ix_arr[cnt] = px; iy_arr[cnt] = py; iz_arr[cnt] = pz; ig_arr[cnt] = g;
                cnt++;
            }
        }
    }
    // Exact Sabine/Eyring late-tail parameters matching bm_acoustics_rir_late_params
    double V = (double)Lx * Ly * Lz;
    double Sx = (double)Ly * Lz, Sy = (double)Lx * Lz, Sz = (double)Lx * Ly;
    double Stot = 2.0 * (Sx + Sy + Sz);
    double alpha_bar =
        ((double)(p->wall_alpha[0] + p->wall_alpha[1]) * Sx +
         (double)(p->wall_alpha[2] + p->wall_alpha[3]) * Sy +
         (double)(p->wall_alpha[4] + p->wall_alpha[5]) * Sz) / Stot;
    float late_amp = 0.0f, late_decay = 0.0f, t_lo = 0.0f, t_hi = 0.0f;
    if (p->late_tail_gain > 0.0f && alpha_bar < 1.0 - 1e-7) {
        double mfp = (4.0 * V) / Stot;
        double td = (alpha_bar > 0.0) ? ((double)p->c0 * Stot * (-log(1.0 - alpha_bar)) / (8.0 * V)) : 0.0;
        double tmix = ((double)(p->ism_order + 1u) * mfp) / (double)p->c0;
        t_lo = (float)(0.85 * tmix);
        t_hi = (float)(1.15 * tmix);
        late_decay = (float)td;
        late_amp = (float)((double)p->late_tail_gain * sqrt(1.0 / (4.0 * AVS_PI * V * (double)p->fs)));
    }

    const double fs_c_d = (double)p->fs / (double)p->c0;
    const float inv_fs = 1.0f / p->fs, inv_H = 1.0f / (float)H;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t m0 = (uint32_t)((uint64_t)M * t / AVS_CPU_THREADS);
        uint32_t m1 = (uint32_t)((uint64_t)M * (t + 1u) / AVS_CPU_THREADS);
        float *ws = (float *)((char *)s->ws_base + t * s->ws_stride);
        float *tmp0 = ws, *tmp1 = tmp0 + T;

        for (uint32_t m = m0; m < m1; m++) {
            float mx = mic_pos[3u * m + 0u], my = mic_pos[3u * m + 1u], mz = mic_pos[3u * m + 2u];
            float *rir = rir_out + (size_t)m * T;
            float *edc = edc_out + (size_t)m * T;
            memset(rir, 0, (size_t)T * sizeof(float));

            for (uint32_t ii = 0u; ii < cnt; ii++) {
                float g = ig_arr[ii];
                if (g == 0.0f) continue;
                double ddx = (double)ix_arr[ii] - mx, ddy = (double)iy_arr[ii] - my, ddz = (double)iz_arr[ii] - mz;
                double d = sqrt(ddx * ddx + ddy * ddy + ddz * ddz);
                double tau = d * fs_c_d;
                if (tau - (double)H >= (double)T) continue;
                float amp = (float)(((double)g * AVS_INV_FOUR_PI) / d);
                double n0_d = floor(tau);
                int32_t n0 = (int32_t)n0_d;
                float f = (float)(tau - n0_d);
                int32_t j_lo = -H + 1, j_hi = H;
                if (n0 + j_lo < 0) j_lo = -n0;
                if (n0 + j_hi >= (int32_t)T) j_hi = (int32_t)T - 1 - n0;
                if (j_lo > j_hi) continue;
                if (f < 1e-6f) { if (n0 >= 0 && n0 < (int32_t)T) rir[n0] += amp; }
                else if (f > 1.0f - 1e-6f) { if (n0 + 1 >= 0 && n0 + 1 < (int32_t)T) rir[n0 + 1] += amp; }
                else {
                    float s_base = -sinf((float)AVS_PI * f);
                    float sn = ((j_lo & 1) != 0) ? -s_base : s_base;
                    for (int32_t j = j_lo; j <= j_hi; j++) {
                        float u = (float)j - f;
                        if (fabsf(u) < (float)H) {
                            float wh = 0.5f * (1.0f + cosf((float)AVS_PI * u * inv_H));
                            rir[n0 + j] += amp * wh * (sn / ((float)AVS_PI * u));
                        }
                        sn = -sn;
                    }
                }
            }
            if (late_amp > 0.0f) {
                float span = t_hi - t_lo;
                if (use_vforce) {
                    int ti = (int)T;
                    for (uint32_t i = 0u; i < T; i++) tmp0[i] = -late_decay * ((float)i * inv_fs);
                    vvexpf(tmp1, tmp0, &ti);
                    for (uint32_t i = 0u; i < T; i++) {
                        float ts = (float)i * inv_fs;
                        if (ts <= t_lo) continue;
                        float env = 1.0f;
                        if (ts < t_hi && span > 0.0f) env = 0.5f * (1.0f - cosf((float)AVS_PI * (ts - t_lo) / span));
                        rir[i] += late_amp * env * tmp1[i] * avs_philox_gauss(m, i, p->seed);
                    }
                } else {
                    for (uint32_t i = 0u; i < T; i++) {
                        float ts = (float)i * inv_fs;
                        if (ts <= t_lo) continue;
                        float env = 1.0f;
                        if (ts < t_hi && span > 0.0f) env = 0.5f * (1.0f - cosf((float)AVS_PI * (ts - t_lo) / span));
                        rir[i] += late_amp * env * expf(-late_decay * ts) * avs_philox_gauss(m, i, p->seed);
                    }
                }
            }
            // Schroeder EDC + metrics
            float hmax = 0.0f;
            uint32_t tpk = 0u;
            for (uint32_t i = 0u; i < T; i++) {
                float av = fabsf(rir[i]);
                if (av > hmax) { hmax = av; tpk = i; }
            }
            double etot = 0.0, e50 = 0.0, e80 = 0.0, epk = 0.0;
            double d50 = (double)tpk + floor(0.050 * (double)p->fs);
            double d80 = (double)tpk + floor(0.080 * (double)p->fs);
            uint32_t n50 = (d50 >= (double)T) ? T : (uint32_t)d50;
            uint32_t n80 = (d80 >= (double)T) ? T : (uint32_t)d80;
            for (int32_t i = (int32_t)T - 1; i >= 0; i--) {
                double q = hmax > 0.0f ? ((double)rir[i] / (double)hmax) : 0.0;
                double q2 = q * q;
                etot += q2;
                if ((uint32_t)i >= tpk) {
                    epk += q2;
                    if ((uint32_t)i < n50) e50 += q2;
                    if ((uint32_t)i < n80) e80 += q2;
                }
            }
            double run = 0.0;
            for (int32_t i = (int32_t)T - 1; i >= 0; i--) {
                double q = hmax > 0.0f ? ((double)rir[i] / (double)hmax) : 0.0;
                run += q * q;
                double ratio = etot > 0.0 ? (run / etot) : 0.0;
                double db = ratio > 1e-12 ? (10.0 * log10(ratio)) : -120.0;
                if (db < -120.0) db = -120.0;
                if (db > 0.0) db = 0.0;
                edc[i] = (float)db;
            }
            float *mo = met_out + (size_t)m * 4u;
            mo[0] = 0.0f; mo[1] = 0.0f;
            // Fit T20 & EDT
            const float bounds[2][2] = {{-5.0f, -25.0f}, {0.0f, -10.0f}};
            for (int fi = 0; fi < 2; fi++) {
                uint32_t i0 = tpk; while (i0 < T && edc[i0] > bounds[fi][0]) i0++;
                uint32_t i1 = i0; while (i1 < T && edc[i1] > bounds[fi][1]) i1++;
                if (i1 > i0 + 1u) {
                    double n = (double)(i1 - i0), st = 0, sy = 0, stt = 0, sty = 0;
                    for (uint32_t i = i0; i < i1; i++) {
                        double tv = (double)(i - i0) / p->fs, yv = edc[i];
                        st += tv; sy += yv; stt += tv * tv; sty += tv * yv;
                    }
                    double den = n * stt - st * st;
                    double sl = den > 1e-24 ? ((n * sty - st * sy) / den) : 0.0;
                    mo[fi] = (sl < -1e-6) ? (float)(-60.0 / sl) : 0.0f;
                }
            }
            double late80 = epk - e80;
            mo[2] = (late80 > 1e-15 * epk && e80 > 0.0) ? (float)(10.0 * log10(e80 / late80)) : (e80 > 0.0 ? 60.0f : -60.0f);
            mo[3] = epk > 0.0 ? (float)(e50 / epk) : 0.0f;
        }
    });
    return BM_OK;
}

// ===========================================================================
// CASE 4: HOA Order-7 Encoding, Exact Wigner-D Rotation & Decoding
// ===========================================================================

static void avs_eval_sh(float az, float el, uint32_t order,
                        bm_acoustics_sh_norm norm, float *y_out)
{
    double ce = cos((double)el), se = sin((double)el);
    double z = se, rxy = ce;
    double cos_m[8], sin_m[8];
    cos_m[0] = 1.0; sin_m[0] = 0.0;
    double c1 = cos((double)az), s1 = sin((double)az);
    for (uint32_t m = 1u; m <= order; m++) {
        cos_m[m] = cos_m[m - 1u] * c1 - sin_m[m - 1u] * s1;
        sin_m[m] = sin_m[m - 1u] * c1 + cos_m[m - 1u] * s1;
    }
    double pt[8][8];
    pt[0][0] = 1.0;
    if (order >= 1u) {
        pt[1][1] = rxy;
        for (uint32_t m = 2u; m <= order; m++) {
            pt[m][m] = sqrt((double)(2u * m - 1u) / (double)(2u * m)) * rxy * pt[m - 1u][m - 1u];
        }
    }
    for (uint32_t m = 0u; m <= order; m++) {
        if (m + 1u <= order) pt[m + 1u][m] = sqrt((double)(2u * m + 1u)) * z * pt[m][m];
        for (uint32_t n = m + 2u; n <= order; n++) {
            double a = (double)(2u * n - 1u) * z * pt[n - 1u][m];
            double b = sqrt((double)((n - 1u) * (n - 1u) - m * m)) * pt[n - 2u][m];
            pt[n][m] = (a - b) / sqrt((double)(n * n - m * m));
        }
    }
    for (uint32_t n = 0u; n <= order; n++) {
        double scale = (norm == BM_ACOUSTICS_SH_ORTHO)
                           ? sqrt((double)(2u * n + 1u) * AVS_INV_FOUR_PI) : 1.0;
        uint32_t c0 = n * (n + 1u);
        y_out[c0] = (float)(scale * pt[n][0]);
        for (uint32_t m = 1u; m <= n; m++) {
            double v = scale * pt[n][m];
            y_out[c0 + m] = (float)(v * cos_m[m]);
            y_out[c0 - m] = (float)(v * sin_m[m]);
        }
    }
}

static inline double avs_ir_get(const double D[8][15][15], int l, int m, int mp)
{
    return D[l][m + l][mp + l];
}

static inline double avs_ir_P(const double D[8][15][15], int i, int l, int a, int b)
{
    if (b == l) {
        return avs_ir_get(D, 1, i, 1) * avs_ir_get(D, l - 1, a, l - 1) -
               avs_ir_get(D, 1, i, -1) * avs_ir_get(D, l - 1, a, -(l - 1));
    }
    if (b == -l) {
        return avs_ir_get(D, 1, i, 1) * avs_ir_get(D, l - 1, a, -(l - 1)) +
               avs_ir_get(D, 1, i, -1) * avs_ir_get(D, l - 1, a, l - 1);
    }
    return avs_ir_get(D, 1, i, 0) * avs_ir_get(D, l - 1, a, b);
}

static void avs_build_wigner_d(float alpha, float beta, float gamma,
                               uint32_t order, float *d_full_out)
{
    double ca = cos((double)alpha), sa = sin((double)alpha);
    double cb = cos((double)beta), sb = sin((double)beta);
    double cg = cos((double)gamma), sg = sin((double)gamma);
    double R[3][3] = {
        {ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb},
        {sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb},
        {-sb * cg, sb * sg, cb},
    };
    double D[8][15][15];
    memset(D, 0, sizeof D);
    D[0][0][0] = 1.0;
    if (order >= 1u) {
        static const int ax[3] = {1, 2, 0};
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) D[1][r][c] = R[ax[r]][ax[c]];
    }
    for (int l = 2; l <= (int)order; l++) {
        for (int m = -l; m <= l; m++) {
            int am = m < 0 ? -m : m;
            for (int mp = -l; mp <= l; mp++) {
                int amp = mp < 0 ? -mp : mp;
                double den = (amp < l) ? (double)((l + mp) * (l - mp))
                                       : (double)(2 * l * (2 * l - 1));
                double u = sqrt((double)((l + m) * (l - m)) / den);
                double d0 = (m == 0) ? 1.0 : 0.0;
                double v = 0.5 * sqrt((1.0 + d0) * (double)((l + am - 1) * (l + am)) / den) * (1.0 - 2.0 * d0);
                double w = -0.5 * sqrt((double)((l - am - 1) * (l - am)) / den) * (1.0 - d0);
                double val = 0.0;
                if (u != 0.0) val += u * avs_ir_P(D, 0, l, m, mp);
                if (v != 0.0) {
                    double V = 0.0;
                    if (m == 0) V = avs_ir_P(D, 1, l, 1, mp) + avs_ir_P(D, -1, l, -1, mp);
                    else if (m == 1) V = sqrt(2.0) * avs_ir_P(D, 1, l, 0, mp);
                    else if (m == -1) V = sqrt(2.0) * avs_ir_P(D, -1, l, 0, mp);
                    else if (m > 1) V = avs_ir_P(D, 1, l, m - 1, mp) - avs_ir_P(D, -1, l, -(m - 1), mp);
                    else V = avs_ir_P(D, 1, l, m + 1, mp) + avs_ir_P(D, -1, l, -(m + 1), mp);
                    val += v * V;
                }
                if (w != 0.0) {
                    double W = (m > 0) ? (avs_ir_P(D, 1, l, m + 1, mp) + avs_ir_P(D, -1, l, -(m + 1), mp))
                                       : (avs_ir_P(D, 1, l, m - 1, mp) - avs_ir_P(D, -1, l, -(m - 1), mp));
                    val += w * W;
                }
                D[l][m + l][mp + l] = val;
            }
        }
    }
    const uint32_t C = (order + 1u) * (order + 1u);
    memset(d_full_out, 0, (size_t)C * C * sizeof(float));
    for (uint32_t l = 0u; l <= order; l++) {
        uint32_t base = l * l, dim = 2u * l + 1u;
        for (uint32_t r = 0u; r < dim; r++)
            for (uint32_t c = 0u; c < dim; c++)
                d_full_out[(base + r) * C + (base + c)] = (float)D[l][r][c];
    }
}

static void avs_hoa_prep_block(const float *dirs_b, const float *eul_b,
                               uint32_t K, uint32_t L, uint32_t C,
                               bm_acoustics_sh_norm sh_norm, float *Y,
                               float *D_mat, float *W_rot)
{
    float ycol[BM_ACOUSTICS_MAX_HOA_CHANNELS];
    for (uint32_t k = 0u; k < K; k++) {
        avs_eval_sh(dirs_b[2u * k], dirs_b[2u * k + 1u], L, sh_norm, ycol);
        for (uint32_t ch = 0u; ch < C; ch++) Y[(size_t)ch * K + k] = ycol[ch];
    }
    avs_build_wigner_d(eul_b[0], eul_b[1], eul_b[2], L, D_mat);
    for (uint32_t l = 0u; l <= L; l++) {
        uint32_t base = l * l, dim = 2u * l + 1u;
        for (uint32_t r = 0u; r < dim; r++) {
            float *wr = W_rot + (size_t)(base + r) * K;
            for (uint32_t k = 0u; k < K; k++) {
                float acc = 0.0f;
                for (uint32_t col = 0u; col < dim; col++) {
                    acc += D_mat[(base + r) * C + (base + col)] * Y[(size_t)(base + col) * K + k];
                }
                wr[k] = acc;
            }
        }
    }
}

static bm_status avs_hoa_run_cpu(avs_state *s, int use_cblas)
{
    const bm_acoustics_ambisonics_params *p = &s->hoa_p;
    const uint32_t B = p->batch, S = p->n_samples, K = p->n_sources;
    const uint32_t L = p->order, C = s->C, M = p->n_speakers;
    const float *aud = (const float *)s->in0.contents;
    const float *dirs = (const float *)s->in1.contents;
    const float *eul = (const float *)s->in2.contents;
    const float *dec = (const float *)s->in3.contents;
    float *hoa = (float *)s->b0.contents;
    float *spk = (float *)s->b1.contents;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t b0 = (uint32_t)((uint64_t)B * t / AVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)((uint64_t)B * (t + 1u) / AVS_CPU_THREADS);
        float *ws = (float *)((char *)s->ws_base + t * s->ws_stride);
        float *Y = ws;
        float *D = Y + (size_t)C * K;
        float *W = D + (size_t)C * C;
        float *W_dec = W + (size_t)C * K;
        for (uint32_t b = b0; b < b1; b++) {
            avs_hoa_prep_block(dirs + (size_t)b * K * 2u, eul + (size_t)b * 3u,
                               K, L, C, p->sh_norm, Y, D, W);
            const float *ab = aud + (size_t)b * K * S;
            float *hb = hoa + (size_t)b * C * S;
            float *sb = spk + (size_t)b * M * S;
            if (use_cblas) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)C, (int)S, (int)K, 1.0f, W, (int)K, ab, (int)S,
                            0.0f, hb, (int)S);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)M, (int)K, (int)C, 1.0f, dec, (int)C, W, (int)K,
                            0.0f, W_dec, (int)K);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)M, (int)S, (int)K, 1.0f, W_dec, (int)K, ab, (int)S,
                            0.0f, sb, (int)S);
            } else {
                for (uint32_t r = 0u; r < C; r++) {
                    float *hr = hb + (size_t)r * S;
                    const float *wr = W + (size_t)r * K;
                    memset(hr, 0, (size_t)S * sizeof(float));
                    for (uint32_t k = 0u; k < K; k++) {
                        float wv = wr[k];
                        const float *ak = ab + (size_t)k * S;
                        for (uint32_t j = 0u; j < S; j++) hr[j] += wv * ak[j];
                    }
                }
                for (uint32_t r = 0u; r < M; r++) {
                    for (uint32_t k = 0u; k < K; k++) {
                        float a = 0.0f;
                        for (uint32_t c = 0u; c < C; c++) a += dec[(size_t)r * C + c] * W[(size_t)c * K + k];
                        W_dec[(size_t)r * K + k] = a;
                    }
                    float *sr = sb + (size_t)r * S;
                    const float *wr = W_dec + (size_t)r * K;
                    memset(sr, 0, (size_t)S * sizeof(float));
                    for (uint32_t k = 0u; k < K; k++) {
                        float wv = wr[k];
                        const float *ak = ab + (size_t)k * S;
                        for (uint32_t j = 0u; j < S; j++) sr[j] += wv * ak[j];
                    }
                }
            }
        }
    });
    return BM_OK;
}

static int avs_build_mps_hoa(avs_state *s)
{
    @autoreleasepool {
        const uint32_t B = s->hoa_p.batch, S = s->hoa_p.n_samples, K = s->hoa_p.n_sources;
        const uint32_t C = s->C, M = s->hoa_p.n_speakers;
        s->mps_s[0] = avs_alloc_shared((size_t)B * C * K * sizeof(float)); // W_rot
        if (s->mps_s[0] == nil) return 0;

        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tW = [g placeholderWithShape:@[@(B), @(C), @(K)] dataType:MPSDataTypeFloat32 name:@"W"];
            MPSGraphTensor *tA = [g placeholderWithShape:@[@(B), @(K), @(S)] dataType:MPSDataTypeFloat32 name:@"A"];
            MPSGraphTensor *tD = [g placeholderWithShape:@[@1, @(M), @(C)] dataType:MPSDataTypeFloat32 name:@"D"];
            MPSGraphTensor *tH = [g matrixMultiplicationWithPrimaryTensor:tW secondaryTensor:tA name:@"hoa"];
            MPSGraphTensor *tS = [g matrixMultiplicationWithPrimaryTensor:tD secondaryTensor:tH name:@"spk"];

            NSArray *feeds = @[tW, tA, tD];
            NSArray *ftypes = @[
                [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(C), @(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(K), @(S)] dataType:MPSDataTypeFloat32],
                [[MPSGraphShapedType alloc] initWithShape:@[@1, @(M), @(C)] dataType:MPSDataTypeFloat32],
            ];
            if (!avs_bundle_compile(&s->mps_b, g, feeds, ftypes, @[tH, tS])) return 0;
            NSArray *in_d = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[0] shape:@[@(B), @(C), @(K)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:@[@(B), @(K), @(S)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:@[@1, @(M), @(C)] dataType:MPSDataTypeFloat32],
            ];
            NSArray *out_d = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:@[@(B), @(C), @(S)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:@[@(B), @(M), @(S)] dataType:MPSDataTypeFloat32],
            ];
            avs_args_build(&s->mps_b, in_d, out_d, &s->mps_a[0]);
        } @catch (NSException *ex) {
            (void)ex;
            avs_mps_bundle_clear(&s->mps_b);
            return 0;
        }
        return 1;
    }
}

static bm_status avs_hoa_run_mps(avs_state *s, avs_cand c)
{
    @autoreleasepool {
        const bm_acoustics_ambisonics_params *p = &s->hoa_p;
        const uint32_t B = p->batch, K = p->n_sources, L = p->order, C = s->C;
        const float *dirs = (const float *)s->in1.contents;
        const float *eul = (const float *)s->in2.contents;
        float *W_all = (float *)s->mps_s[0].contents;
        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t b0 = (uint32_t)((uint64_t)B * t / AVS_CPU_THREADS);
            uint32_t b1 = (uint32_t)((uint64_t)B * (t + 1u) / AVS_CPU_THREADS);
            float *ws = (float *)((char *)s->ws_base + t * s->ws_stride);
            float *Y = ws, *D = Y + (size_t)C * K;
            for (uint32_t b = b0; b < b1; b++) {
                avs_hoa_prep_block(dirs + (size_t)b * K * 2u, eul + (size_t)b * 3u,
                                   K, L, C, p->sh_norm, Y, D, W_all + (size_t)b * C * K);
            }
        });
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            avs_encode_mps(mcb, &s->mps_b, &s->mps_a[0], c);
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        return avs_wait_mps_cb(mcb);
    }
}

// ===========================================================================
// CASE 5: Underwater Wide-Angle Thomson-Chapman SSF Parabolic Equation
// ===========================================================================

static bm_status avs_pe_run_cpu(avs_state *s, int use_vdsp)
{
    const bm_acoustics_underwater_pe_params *p = &s->pe_p;
    const uint32_t nz = p->nz, R = p->n_ranges, F = p->n_freqs;
    const uint32_t hn = nz >> 1u, lg = avs_log2_u32(nz);
    const float *freqs = (const float *)s->in0.contents;
    const float *c_prof = (const float *)s->in1.contents;
    const float *psi_in = (const float *)s->in2.contents;
    float *tl_out = (float *)s->b0.contents;
    float *psi_out = (float *)s->b1.contents;
    const float *sponge = s->aux0;
    const float *dc = s->fp1.dc, *ds = s->fp1.ds;
    const double dkz = AVS_PI / ((double)nz * p->dz);
    const float inv_n = 1.0f / (float)nz;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(F, dq, ^(size_t fi) {
        uint32_t f = (uint32_t)fi;
        float *ws = (float *)((char *)s->ws_base + fi * s->ws_stride);
        float *pr = ws, *pi = pr + nz, *sr = pi + nz, *si = sr + nz;
        float *tr = si + nz, *ti = tr + nz;
        float *dr_r = ti + nz, *dr_i = dr_r + nz;
        float *rf_r = dr_i + nz, *rf_i = rf_r + nz;

        double k0 = (AVS_TWO_PI * (double)freqs[f]) / (double)p->c_ref;
        for (uint32_t m = 1u; m <= nz; m++) {
            double kz = dkz * (double)m;
            double diff = k0 * k0 - kz * kz;
            if (diff >= 0.0) {
                double ph = (double)p->dr * (sqrt(diff) - k0);
                dr_r[m - 1u] = (float)cos(ph); dr_i[m - 1u] = (float)sin(ph);
            } else {
                double damp = exp(-(double)p->dr * sqrt(-diff));
                double ph = -(double)p->dr * k0;
                dr_r[m - 1u] = (float)(damp * cos(ph)); dr_i[m - 1u] = (float)(damp * sin(ph));
            }
        }
        double half_dr = 0.5 * (double)p->dr;
        for (uint32_t j = 0u; j < nz; j++) {
            double ph = k0 * half_dr * (((double)p->c_ref - (double)c_prof[j]) / (double)c_prof[j]);
            double damp = sponge[j] > 0.0f ? exp(-(double)sponge[j] * half_dr) : 1.0;
            rf_r[j] = (float)(damp * cos(ph)); rf_i[j] = (float)(damp * sin(ph));
            pr[j] = psi_in[((size_t)f * nz + j) * 2u + 0u];
            pi[j] = psi_in[((size_t)f * nz + j) * 2u + 1u];
        }
        float *tl_f = tl_out + (size_t)f * R * nz;
        for (uint32_t step = 0u; step < R; step++) {
            // Half refraction + pack DST-II
            for (uint32_t k = 0u; k < hn; k++) {
                uint32_t je = 2u * k, jo = je + 1u;
                float er = pr[je] * rf_r[je] - pi[je] * rf_i[je];
                float ei = pr[je] * rf_i[je] + pi[je] * rf_r[je];
                float or_ = pr[jo] * rf_r[jo] - pi[jo] * rf_i[jo];
                float oi = pr[jo] * rf_i[jo] + pi[jo] * rf_r[jo];
                tr[k] = er; ti[k] = ei;
                tr[nz - 1u - k] = -or_; ti[nz - 1u - k] = -oi;
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {tr, ti};
                vDSP_fft_zip(s->vdsp_1d, &sc, 1, lg, kFFTDirection_Forward);
            } else {
                avs_fft1d(&s->fp1, tr, ti, 0);
            }
            // Unpack DST-II -> diffraction -> repack DST-III
            sr[nz - 1u] = tr[0] * dr_r[nz - 1u] - ti[0] * dr_i[nz - 1u];
            si[nz - 1u] = tr[0] * dr_i[nz - 1u] + ti[0] * dr_r[nz - 1u];
            for (uint32_t m = 1u; m < nz; m++) {
                uint32_t nm = nz - m;
                float ur_re = 0.5f * (tr[m] + tr[nm]), ur_im = 0.5f * (ti[m] - ti[nm]);
                float ui_re = 0.5f * (ti[m] + ti[nm]), ui_im = 0.5f * (tr[nm] - tr[m]);
                float cv = dc[m], sv = ds[m];
                float sm_r = ur_re * sv - ur_im * cv, sm_i = ui_re * sv - ui_im * cv;
                sr[m - 1u] = sm_r * dr_r[m - 1u] - sm_i * dr_i[m - 1u];
                si[m - 1u] = sm_r * dr_i[m - 1u] + sm_i * dr_r[m - 1u];
            }
            tr[0] = sr[nz - 1u]; ti[0] = si[nz - 1u];
            for (uint32_t m = 1u; m < nz; m++) {
                float srm = sr[m - 1u], srnm = sr[nz - m - 1u];
                float sim = si[m - 1u], sinm = si[nz - m - 1u];
                float cv = dc[m], sv = ds[m];
                float zr_re = cv * srnm + sv * srm, zr_im = sv * srnm - cv * srm;
                float zi_re = cv * sinm + sv * sim, zi_im = sv * sinm - cv * sim;
                tr[m] = zr_re - zi_im; ti[m] = zr_im + zi_re;
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {tr, ti};
                vDSP_fft_zip(s->vdsp_1d, &sc, 1, lg, kFFTDirection_Inverse);
                vDSP_vsmul(tr, 1, &inv_n, tr, 1, nz);
                vDSP_vsmul(ti, 1, &inv_n, ti, 1, nz);
            } else {
                avs_fft1d(&s->fp1, tr, ti, 1);
            }
            float r_cur = p->r0 + (float)(step + 1u) * p->dr;
            float r_db = 10.0f * log10f(r_cur);
            float *tl_row = tl_f + (size_t)step * nz;
            for (uint32_t k = 0u; k < hn; k++) {
                uint32_t je = 2u * k, jo = je + 1u;
                float er = tr[k], ei = ti[k], or_ = -tr[nz - 1u - k], oi = -ti[nz - 1u - k];
                float nr0 = er * rf_r[je] - ei * rf_i[je], ni0 = er * rf_i[je] + ei * rf_r[je];
                float nr1 = or_ * rf_r[jo] - oi * rf_i[jo], ni1 = or_ * rf_i[jo] + oi * rf_r[jo];
                pr[je] = nr0; pi[je] = ni0; pr[jo] = nr1; pi[jo] = ni1;
                float m0 = hypotf(nr0, ni0), m1 = hypotf(nr1, ni1);
                tl_row[je] = m0 > 1e-20f ? (r_db - 20.0f * log10f(m0)) : (r_db + 400.0f);
                tl_row[jo] = m1 > 1e-20f ? (r_db - 20.0f * log10f(m1)) : (r_db + 400.0f);
            }
        }
        float *po = psi_out + (size_t)f * nz * 2u;
        for (uint32_t j = 0u; j < nz; j++) { po[2u * j] = pr[j]; po[2u * j + 1u] = pi[j]; }
    });
    return BM_OK;
}

static int avs_build_mps_pe(avs_state *s)
{
    @autoreleasepool {
        const bm_acoustics_underwater_pe_params *p = &s->pe_p;
        const uint32_t nz = p->nz, F = p->n_freqs, hn = nz >> 1u;
        // Ping-pong psiA/psiB [F, nz] complex, refraction [F, nz] complex,
        // diffraction [F, nz] complex, and 1-step mag output [F, nz] float
        s->mps_s[0] = avs_alloc_shared((size_t)F * nz * 8u); // psiA
        s->mps_s[1] = avs_alloc_shared((size_t)F * nz * 8u); // psiB
        s->mps_s[2] = avs_alloc_shared((size_t)F * nz * 8u); // refrac [F, nz]
        s->mps_s[3] = avs_alloc_shared((size_t)F * nz * 8u); // diff [F, nz] (idx 0 = m=N, idx 1..N-1 = m)
        s->mps_s[4] = avs_alloc_shared((size_t)F * nz * 4u); // step TL mag
        if (!s->mps_s[0] || !s->mps_s[1] || !s->mps_s[2] || !s->mps_s[3] || !s->mps_s[4]) return 0;

        // Precompute refrac & diff operators matching PE physics
        const float *freqs = (const float *)s->in0.contents;
        const float *c_prof = (const float *)s->in1.contents;
        const float *sponge = s->aux0;
        const double dkz = AVS_PI / ((double)nz * p->dz);
        float *rfp = (float *)s->mps_s[2].contents;
        float *dfp = (float *)s->mps_s[3].contents;
        for (uint32_t f = 0u; f < F; f++) {
            double k0 = (AVS_TWO_PI * (double)freqs[f]) / (double)p->c_ref;
            double half_dr = 0.5 * (double)p->dr;
            for (uint32_t j = 0u; j < nz; j++) {
                double ph = k0 * half_dr * (((double)p->c_ref - (double)c_prof[j]) / (double)c_prof[j]);
                double damp = sponge[j] > 0.0f ? exp(-(double)sponge[j] * half_dr) : 1.0;
                rfp[((size_t)f * nz + j) * 2u + 0u] = (float)(damp * cos(ph));
                rfp[((size_t)f * nz + j) * 2u + 1u] = (float)(damp * sin(ph));
            }
            for (uint32_t m = 1u; m <= nz; m++) {
                double kz = dkz * (double)m;
                double diff = k0 * k0 - kz * kz;
                float dr_r, dr_i;
                if (diff >= 0.0) {
                    double ph = (double)p->dr * (sqrt(diff) - k0);
                    dr_r = (float)cos(ph); dr_i = (float)sin(ph);
                } else {
                    double damp = exp(-(double)p->dr * sqrt(-diff));
                    double ph = -(double)p->dr * k0;
                    dr_r = (float)(damp * cos(ph)); dr_i = (float)(damp * sin(ph));
                }
                dfp[((size_t)f * nz + (m - 1u)) * 2u + 0u] = dr_r;
                dfp[((size_t)f * nz + (m - 1u)) * 2u + 1u] = dr_i;
            }
        }

        // Index maps for Makhoul length-N FFT DST-II/III inside MPSGraph
        int32_t *pack_idx = (int32_t *)malloc(nz * sizeof(int32_t));
        float *pack_sgn = (float *)malloc(nz * sizeof(float));
        int32_t *unpk_idx = (int32_t *)malloc(nz * sizeof(int32_t));
        float *unpk_sgn = (float *)malloc(nz * sizeof(float));
        int32_t *rev_idx = (int32_t *)malloc(nz * sizeof(int32_t));
        int32_t *sm_rev = (int32_t *)malloc(nz * sizeof(int32_t));
        float *dc_arr = (float *)malloc(nz * sizeof(float));
        float *ds_arr = (float *)malloc(nz * sizeof(float));
        for (uint32_t k = 0u; k < hn; k++) {
            pack_idx[k] = (int32_t)(2u * k); pack_sgn[k] = 1.0f;
            pack_idx[nz - 1u - k] = (int32_t)(2u * k + 1u); pack_sgn[nz - 1u - k] = -1.0f;
            unpk_idx[2u * k] = (int32_t)k; unpk_sgn[2u * k] = 1.0f;
            unpk_idx[2u * k + 1u] = (int32_t)(nz - 1u - k); unpk_sgn[2u * k + 1u] = -1.0f;
        }
        rev_idx[0] = 0;
        for (uint32_t m = 1u; m < nz; m++) rev_idx[m] = (int32_t)(nz - m);
        // For mode m (stored at m-1 for m=1..N-1, and N-1 for m=N):
        // Map U[0..N-1] -> S[m-1] via shift, and S[N-m] for repack
        sm_rev[0] = (int32_t)(nz - 1u); // unused for m=0
        for (uint32_t m = 1u; m < nz; m++) sm_rev[m] = (int32_t)(nz - m - 1u);
        for (uint32_t m = 0u; m < nz; m++) {
            double a = AVS_PI * (double)m / (2.0 * (double)nz);
            dc_arr[m] = (float)cos(a); ds_arr[m] = (float)sin(a);
        }

        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            NSArray *sh = @[@(F), @(nz)];
            MPSGraphTensor *tpsi = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"psi"];
            MPSGraphTensor *trf = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"rf"];
            MPSGraphTensor *tdf = [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"df"];

            MPSGraphTensor *t_pidx = [g constantWithData:[NSData dataWithBytes:pack_idx length:nz * 4u] shape:@[@(nz)] dataType:MPSDataTypeInt32];
            MPSGraphTensor *t_psgn = [g constantWithData:[NSData dataWithBytes:pack_sgn length:nz * 4u] shape:@[@1, @(nz)] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t_uidx = [g constantWithData:[NSData dataWithBytes:unpk_idx length:nz * 4u] shape:@[@(nz)] dataType:MPSDataTypeInt32];
            MPSGraphTensor *t_usgn = [g constantWithData:[NSData dataWithBytes:unpk_sgn length:nz * 4u] shape:@[@1, @(nz)] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t_rev = [g constantWithData:[NSData dataWithBytes:rev_idx length:nz * 4u] shape:@[@(nz)] dataType:MPSDataTypeInt32];
            MPSGraphTensor *t_dc = [g constantWithData:[NSData dataWithBytes:dc_arr length:nz * 4u] shape:@[@1, @(nz)] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t_ds = [g constantWithData:[NSData dataWithBytes:ds_arr length:nz * 4u] shape:@[@1, @(nz)] dataType:MPSDataTypeFloat32];

            // 1. Half refraction + pack DST-II
            MPSGraphTensor *p1 = [g multiplicationWithPrimaryTensor:tpsi secondaryTensor:trf name:nil];
            MPSGraphTensor *p1_r = [g multiplicationWithPrimaryTensor:[g gatherWithUpdatesTensor:[g realPartOfTensor:p1 name:nil] indicesTensor:t_pidx axis:1 batchDimensions:0 name:nil] secondaryTensor:t_psgn name:nil];
            MPSGraphTensor *p1_i = [g multiplicationWithPrimaryTensor:[g gatherWithUpdatesTensor:[g imaginaryPartOfTensor:p1 name:nil] indicesTensor:t_pidx axis:1 batchDimensions:0 name:nil] secondaryTensor:t_psgn name:nil];
            MPSGraphTensor *v_in = [g complexTensorWithRealTensor:p1_r imaginaryTensor:p1_i name:nil];

            // 2. Forward FFT(Nz)
            MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
            fd.inverse = NO; fd.scalingMode = MPSGraphFFTScalingModeNone;
            MPSGraphFFTDescriptor *id_d = [MPSGraphFFTDescriptor descriptor];
            id_d.inverse = YES; id_d.scalingMode = MPSGraphFFTScalingModeSize;
            MPSGraphTensor *U = [g fastFourierTransformWithTensor:v_in axes:@[@1] descriptor:fd name:nil];
            MPSGraphTensor *Ur = [g realPartOfTensor:U name:nil];
            MPSGraphTensor *Ui = [g imaginaryPartOfTensor:U name:nil];
            MPSGraphTensor *Ur_rev = [g gatherWithUpdatesTensor:Ur indicesTensor:t_rev axis:1 batchDimensions:0 name:nil];
            MPSGraphTensor *Ui_rev = [g gatherWithUpdatesTensor:Ui indicesTensor:t_rev axis:1 batchDimensions:0 name:nil];

            MPSGraphTensor *c_half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ur_re = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:Ur secondaryTensor:Ur_rev name:nil] name:nil];
            MPSGraphTensor *ur_im = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g subtractionWithPrimaryTensor:Ui secondaryTensor:Ui_rev name:nil] name:nil];
            MPSGraphTensor *ui_re = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g additionWithPrimaryTensor:Ui secondaryTensor:Ui_rev name:nil] name:nil];
            MPSGraphTensor *ui_im = [g multiplicationWithPrimaryTensor:c_half secondaryTensor:[g subtractionWithPrimaryTensor:Ur_rev secondaryTensor:Ur name:nil] name:nil];

            // For m=1..N-1: S_m at slot m; for m=0: S_N = U[0]
            MPSGraphTensor *Sr_mid = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ur_re secondaryTensor:t_ds name:nil]
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:ur_im secondaryTensor:t_dc name:nil] name:nil];
            MPSGraphTensor *Si_mid = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ui_re secondaryTensor:t_ds name:nil]
                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:ui_im secondaryTensor:t_dc name:nil] name:nil];
            // Align slots: index 0..N-2 -> modes 1..N-1, index N-1 -> mode N (from index 0 of U)
            MPSGraphTensor *Sr = [g concatTensors:@[[g sliceTensor:Sr_mid dimension:1 start:1 length:(NSInteger)(nz - 1u) name:nil],
                                                    [g sliceTensor:Ur dimension:1 start:0 length:1 name:nil]] dimension:1 name:nil];
            MPSGraphTensor *Si = [g concatTensors:@[[g sliceTensor:Si_mid dimension:1 start:1 length:(NSInteger)(nz - 1u) name:nil],
                                                    [g sliceTensor:Ui dimension:1 start:0 length:1 name:nil]] dimension:1 name:nil];
            MPSGraphTensor *Sc = [g multiplicationWithPrimaryTensor:[g complexTensorWithRealTensor:Sr imaginaryTensor:Si name:nil]
                                                    secondaryTensor:tdf name:nil];
            MPSGraphTensor *Sdr = [g realPartOfTensor:Sc name:nil];
            MPSGraphTensor *Sdi = [g imaginaryPartOfTensor:Sc name:nil];

            // Repack DST-III Z[0..N-1]: Z[0] = S_N (slot N-1), Z[m] for m=1..N-1 uses S_m (slot m-1) and S_{N-m} (slot N-m-1)
            MPSGraphTensor *Sdr_shift = [g concatTensors:@[[g sliceTensor:Sdr dimension:1 start:(NSInteger)(nz - 1u) length:1 name:nil],
                                                           [g sliceTensor:Sdr dimension:1 start:0 length:(NSInteger)(nz - 1u) name:nil]] dimension:1 name:nil];
            MPSGraphTensor *Sdi_shift = [g concatTensors:@[[g sliceTensor:Sdi dimension:1 start:(NSInteger)(nz - 1u) length:1 name:nil],
                                                           [g sliceTensor:Sdi dimension:1 start:0 length:(NSInteger)(nz - 1u) name:nil]] dimension:1 name:nil];
            MPSGraphTensor *Sdr_nm = [g gatherWithUpdatesTensor:Sdr_shift indicesTensor:t_rev axis:1 batchDimensions:0 name:nil];
            MPSGraphTensor *Sdi_nm = [g gatherWithUpdatesTensor:Sdi_shift indicesTensor:t_rev axis:1 batchDimensions:0 name:nil];
            MPSGraphTensor *zr_re = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_dc secondaryTensor:Sdr_nm name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:t_ds secondaryTensor:Sdr_shift name:nil] name:nil];
            MPSGraphTensor *zr_im = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ds secondaryTensor:Sdr_nm name:nil]
                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:t_dc secondaryTensor:Sdr_shift name:nil] name:nil];
            MPSGraphTensor *zi_re = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_dc secondaryTensor:Sdi_nm name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:t_ds secondaryTensor:Sdi_shift name:nil] name:nil];
            MPSGraphTensor *zi_im = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_ds secondaryTensor:Sdi_nm name:nil]
                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:t_dc secondaryTensor:Sdi_shift name:nil] name:nil];
            MPSGraphTensor *Zr_1 = [g subtractionWithPrimaryTensor:zr_re secondaryTensor:zi_im name:nil];
            MPSGraphTensor *Zi_1 = [g additionWithPrimaryTensor:zr_im secondaryTensor:zi_re name:nil];
            MPSGraphTensor *Zr = [g concatTensors:@[[g sliceTensor:Sdr dimension:1 start:(NSInteger)(nz - 1u) length:1 name:nil],
                                                    [g sliceTensor:Zr_1 dimension:1 start:1 length:(NSInteger)(nz - 1u) name:nil]] dimension:1 name:nil];
            MPSGraphTensor *Zi = [g concatTensors:@[[g sliceTensor:Sdi dimension:1 start:(NSInteger)(nz - 1u) length:1 name:nil],
                                                    [g sliceTensor:Zi_1 dimension:1 start:1 length:(NSInteger)(nz - 1u) name:nil]] dimension:1 name:nil];

            // 3. Inverse FFT(Nz) + unpack + second half refraction
            MPSGraphTensor *v_out = [g fastFourierTransformWithTensor:[g complexTensorWithRealTensor:Zr imaginaryTensor:Zi name:nil]
                                                                 axes:@[@1] descriptor:id_d name:nil];
            MPSGraphTensor *pr2 = [g multiplicationWithPrimaryTensor:[g gatherWithUpdatesTensor:[g realPartOfTensor:v_out name:nil] indicesTensor:t_uidx axis:1 batchDimensions:0 name:nil] secondaryTensor:t_usgn name:nil];
            MPSGraphTensor *pi2 = [g multiplicationWithPrimaryTensor:[g gatherWithUpdatesTensor:[g imaginaryPartOfTensor:v_out name:nil] indicesTensor:t_uidx axis:1 batchDimensions:0 name:nil] secondaryTensor:t_usgn name:nil];
            MPSGraphTensor *psi_next = [g multiplicationWithPrimaryTensor:[g complexTensorWithRealTensor:pr2 imaginaryTensor:pi2 name:nil]
                                                          secondaryTensor:trf name:nil];
            MPSGraphTensor *nr = [g realPartOfTensor:psi_next name:nil];
            MPSGraphTensor *ni = [g imaginaryPartOfTensor:psi_next name:nil];
            MPSGraphTensor *mag = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nr secondaryTensor:nr name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:ni secondaryTensor:ni name:nil] name:nil] name:nil];

            MPSGraphShapedType *st_c = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeComplexFloat32];
            if (!avs_bundle_compile(&s->mps_b, g, @[tpsi, trf, tdf], @[st_c, st_c, st_c], @[psi_next, mag])) {
                free(pack_idx); free(pack_sgn); free(unpk_idx); free(unpk_sgn);
                free(rev_idx); free(sm_rev); free(dc_arr); free(ds_arr);
                return 0;
            }
            MPSGraphTensorData *tdA = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[0] shape:sh dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *tdB = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[1] shape:sh dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *tdRf = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[2] shape:sh dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *tdDf = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[3] shape:sh dataType:MPSDataTypeComplexFloat32];
            MPSGraphTensorData *tdMg = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_s[4] shape:sh dataType:MPSDataTypeFloat32];
            avs_args_build(&s->mps_b, @[tdA, tdRf, tdDf], @[tdB, tdMg], &s->mps_a[0]);
            avs_args_build(&s->mps_b, @[tdB, tdRf, tdDf], @[tdA, tdMg], &s->mps_a[1]);
        } @catch (NSException *ex) {
            (void)ex;
            avs_mps_bundle_clear(&s->mps_b);
            free(pack_idx); free(pack_sgn); free(unpk_idx); free(unpk_sgn);
            free(rev_idx); free(sm_rev); free(dc_arr); free(ds_arr);
            return 0;
        }
        free(pack_idx); free(pack_sgn); free(unpk_idx); free(unpk_sgn);
        free(rev_idx); free(sm_rev); free(dc_arr); free(ds_arr);
        return 1;
    }
}

static bm_status avs_pe_run_mps(avs_state *s, avs_cand c)
{
    @autoreleasepool {
        const bm_acoustics_underwater_pe_params *p = &s->pe_p;
        const uint32_t nz = p->nz, R = p->n_ranges, F = p->n_freqs;
        memcpy(s->mps_s[0].contents, s->in2.contents, (size_t)F * nz * 8u);
        // Pipelined chunks of 64 steps per MPSCommandBuffer (avoids Metal's
        // per-CB encoder limit at R=512/1024 while keeping full GPU overlap).
        const uint32_t chunk = 64u;
        MPSCommandBuffer *last_cb = nil;
        @try {
            for (uint32_t s0 = 0u; s0 < R; s0 += chunk) {
                uint32_t s1 = (s0 + chunk < R) ? (s0 + chunk) : R;
                MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_avs_q];
                if (mcb == nil) return BM_ERR_METAL;
                for (uint32_t step = s0; step < s1; step++) {
                    avs_encode_mps(mcb, &s->mps_b, &s->mps_a[step & 1u], c);
                    id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
                    for (uint32_t f = 0u; f < F; f++) {
                        [bl copyFromBuffer:s->mps_s[4]
                              sourceOffset:(size_t)f * nz * 4u
                                  toBuffer:s->b0
                         destinationOffset:((size_t)f * R + step) * nz * 4u
                                      size:(size_t)nz * 4u];
                    }
                    [bl endEncoding];
                }
                if (s1 < R) {
                    [mcb commit];
                } else {
                    last_cb = mcb;
                }
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_METAL;
        }
        if (last_cb == nil) return BM_ERR_METAL;
        bm_status st = avs_wait_mps_cb(last_cb);
        if (st != BM_OK) return st;
        int fin = (R & 1u) ? 1 : 0;
        memcpy(s->b1.contents, s->mps_s[fin].contents, (size_t)F * nz * 8u);
        // Convert stored magnitudes to Transmission Loss dB across 10 cores
        float *tl = (float *)s->b0.contents;
        dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_apply(F, dq, ^(size_t fi) {
            float *tl_f = tl + fi * R * nz;
            for (uint32_t step = 0u; step < R; step++) {
                float r_db = 10.0f * log10f(p->r0 + (float)(step + 1u) * p->dr);
                float *row = tl_f + (size_t)step * nz;
                for (uint32_t j = 0u; j < nz; j++) {
                    float mg = row[j];
                    row[j] = mg > 1e-20f ? (r_db - 20.0f * log10f(mg)) : (r_db + 400.0f);
                }
            }
        });
        return BM_OK;
    }
}

// ===========================================================================
// CASE 6: Stratified-Medium Cubic-Spline RK4 Acoustic Ray Tracing
// ===========================================================================

static void avs_ray_build_spline(const float *ct, uint32_t nz, float dz, float *coef)
{
    const uint32_t segs = nz - 1u;
    float *h = coef + 4u * segs;
    float *c = h + nz;
    float *mu = c + nz;
    float *z = mu + nz;
    mu[0] = 0.0f; z[0] = 0.0f;
    for (uint32_t i = 1u; i < segs; i++) {
        float al = (3.0f / dz) * (ct[i + 1u] - 2.0f * ct[i] + ct[i - 1u]);
        float l = 4.0f * dz - dz * mu[i - 1u];
        mu[i] = dz / l;
        z[i] = (al - dz * z[i - 1u]) / l;
    }
    c[segs] = 0.0f;
    for (int32_t i = (int32_t)segs - 1; i >= 0; i--) {
        c[i] = z[i] - mu[i] * c[i + 1];
        coef[4u * (uint32_t)i + 0u] = ct[i];
        coef[4u * (uint32_t)i + 1u] = (ct[i + 1] - ct[i]) / dz - dz * (c[i + 1] + 2.0f * c[i]) / 3.0f;
        coef[4u * (uint32_t)i + 2u] = c[i];
        coef[4u * (uint32_t)i + 3u] = (c[i + 1] - c[i]) / (3.0f * dz);
    }
}

static inline void avs_ray_eval_c(const float *coef, uint32_t segs, float dz,
                                  float z, float *cv, float *dc, float *d2c)
{
    float zmax = (float)segs * dz;
    float zc = z < 0.0f ? 0.0f : (z > zmax ? zmax : z);
    uint32_t seg = (uint32_t)floorf(zc / dz);
    if (seg >= segs) seg = segs - 1u;
    float t = zc - (float)seg * dz;
    float a = coef[4u * seg + 0u], b = coef[4u * seg + 1u];
    float c = coef[4u * seg + 2u], d = coef[4u * seg + 3u];
    *cv = ((d * t + c) * t + b) * t + a;
    *dc = (3.0f * d * t + 2.0f * c) * t + b;
    *d2c = 6.0f * d * t + 2.0f * c;
}

static inline void avs_ray_rk4_sub(const float *coef, uint32_t segs, float dz,
                                   float h, float xi_x, float xi_y, float xi_h2,
                                   float *x, float *y, float *z, float *xi_z,
                                   float *q, float *p_dyn, float *tau)
{
    float c1, dc1, d2c1;
    avs_ray_eval_c(coef, segs, dz, *z, &c1, &dc1, &d2c1);
    float k1x = c1 * xi_x, k1y = c1 * xi_y, k1z = c1 * (*xi_z);
    float k1xz = -dc1 / (c1 * c1);
    float k1q = c1 * (*p_dyn), k1p = -(d2c1 * xi_h2) * (*q), k1t = 1.0f / c1;

    float c2, dc2, d2c2;
    avs_ray_eval_c(coef, segs, dz, *z + 0.5f * h * k1z, &c2, &dc2, &d2c2);
    float k2x = c2 * xi_x, k2y = c2 * xi_y, k2z = c2 * (*xi_z + 0.5f * h * k1xz);
    float k2xz = -dc2 / (c2 * c2);
    float k2q = c2 * (*p_dyn + 0.5f * h * k1p), k2p = -(d2c2 * xi_h2) * (*q + 0.5f * h * k1q), k2t = 1.0f / c2;

    float c3, dc3, d2c3;
    avs_ray_eval_c(coef, segs, dz, *z + 0.5f * h * k2z, &c3, &dc3, &d2c3);
    float k3x = c3 * xi_x, k3y = c3 * xi_y, k3z = c3 * (*xi_z + 0.5f * h * k2xz);
    float k3xz = -dc3 / (c3 * c3);
    float k3q = c3 * (*p_dyn + 0.5f * h * k2p), k3p = -(d2c3 * xi_h2) * (*q + 0.5f * h * k2q), k3t = 1.0f / c3;

    float c4, dc4, d2c4;
    avs_ray_eval_c(coef, segs, dz, *z + h * k3z, &c4, &dc4, &d2c4);
    float k4x = c4 * xi_x, k4y = c4 * xi_y, k4z = c4 * (*xi_z + h * k3xz);
    float k4xz = -dc4 / (c4 * c4);
    float k4q = c4 * (*p_dyn + h * k3p), k4p = -(d2c4 * xi_h2) * (*q + h * k3q), k4t = 1.0f / c4;

    float h6 = h * (1.0f / 6.0f);
    *x += h6 * (k1x + 2.0f * (k2x + k3x) + k4x);
    *y += h6 * (k1y + 2.0f * (k2y + k3y) + k4y);
    *z += h6 * (k1z + 2.0f * (k2z + k3z) + k4z);
    *xi_z += h6 * (k1xz + 2.0f * (k2xz + k3xz) + k4xz);
    *q += h6 * (k1q + 2.0f * (k2q + k3q) + k4q);
    *p_dyn += h6 * (k1p + 2.0f * (k2p + k3p) + k4p);
    *tau += h6 * (k1t + 2.0f * (k2t + k3t) + k4t);
}

static bm_status avs_ray_run_cpu(avs_state *s, int use_vforce)
{
    const bm_acoustics_ray_trace_params *p = &s->ray_p;
    const uint32_t nr = p->n_rays, n_steps = p->n_steps, nz = p->n_z, segs = nz - 1u;
    const float dz = p->dz, ds = p->ds, zmax = (float)segs * dz;
    const float *ct = (const float *)s->in0.contents;
    const float *ri = (const float *)s->in1.contents;
    float *eo = (float *)s->b0.contents;
    float *coef = s->aux0;
    avs_ray_build_spline(ct, nz, dz, coef);
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(AVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t r0 = (uint32_t)((uint64_t)nr * t / AVS_CPU_THREADS);
        uint32_t r1 = (uint32_t)((uint64_t)nr * (t + 1u) / AVS_CPU_THREADS);
        float *ws = (float *)((char *)s->ws_base + t * s->ws_stride);
        uint32_t cnt = r1 - r0;
        for (uint32_t r = r0; r < r1; r++) {
            float x0 = ri[5u * r + 0u], y0 = ri[5u * r + 1u], z0 = ri[5u * r + 2u];
            float th0 = ri[5u * r + 3u], ph0 = ri[5u * r + 4u];
            float x = x0, y = y0, z = z0;
            float c0, dc0, d2c0;
            avs_ray_eval_c(coef, segs, dz, z, &c0, &dc0, &d2c0);
            float cth = cosf(th0), sth = sinf(th0), cph = cosf(ph0), sph = sinf(ph0);
            float xi_x = (cth * cph) / c0, xi_y = (cth * sph) / c0, xi_z = sth / c0;
            float xi_h2 = xi_x * xi_x + xi_y * xi_y;
            float q = 0.0f, p_dyn = 1.0f / c0, tau = 0.0f, refl_amp = 1.0f;

            for (uint32_t step = 0u; step < n_steps; step++) {
                float rem = ds;
                for (int sub = 0; sub < 8 && rem > 1e-9f * ds; sub++) {
                    float ox = x, oy = y, oz = z, oxz = xi_z, oq = q, op = p_dyn, ot = tau;
                    avs_ray_rk4_sub(coef, segs, dz, rem, xi_x, xi_y, xi_h2,
                                    &x, &y, &z, &xi_z, &q, &p_dyn, &tau);
                    if (z < 0.0f || z > zmax) {
                        float zb = z < 0.0f ? 0.0f : zmax;
                        float denom = z - oz;
                        float frac = fabsf(denom) > 1e-12f ? ((zb - oz) / denom) : 0.0f;
                        if (frac < 0.0f) frac = 0.0f;
                        if (frac > 1.0f) frac = 1.0f;
                        float h1 = rem * frac;
                        x = ox; y = oy; z = oz; xi_z = oxz; q = oq; p_dyn = op; tau = ot;
                        if (h1 > 0.0f) {
                            avs_ray_rk4_sub(coef, segs, dz, h1, xi_x, xi_y, xi_h2,
                                            &x, &y, &z, &xi_z, &q, &p_dyn, &tau);
                        }
                        z = zb;
                        if (zb == 0.0f) { if (xi_z < 0.0f) xi_z = -xi_z; refl_amp *= p->refl_surf; }
                        else { if (xi_z > 0.0f) xi_z = -xi_z; refl_amp *= p->refl_bot; }
                        rem -= h1;
                    } else {
                        rem = 0.0f;
                    }
                }
                if (z < 0.0f) z = 0.0f;
                if (z > zmax) z = zmax;
            }
            float c_end, dc_e, d2c_e;
            avs_ray_eval_c(coef, segs, dz, z, &c_end, &dc_e, &d2c_e);
            float r_h = hypotf(x - x0, y - y0);
            float s_tot = (float)n_steps * ds;
            float q_eff = fabsf(q) > p->q_min ? fabsf(q) : p->q_min;
            float r_eff = r_h > p->q_min ? r_h : p->q_min;
            float cos_eff = fabsf(cth) > 1e-6f ? fabsf(cth) : 1e-6f;
            float spread = sqrtf((c_end * cos_eff) / (r_eff * c0 * q_eff));
            float att = p->vol_atten > 0.0f ? expf(-p->vol_atten * s_tot) : 1.0f;
            float amp = refl_amp * att * spread;
            eo[8u * r + 0u] = x; eo[8u * r + 1u] = y; eo[8u * r + 2u] = z;
            eo[8u * r + 3u] = xi_x; eo[8u * r + 4u] = xi_y; eo[8u * r + 5u] = xi_z;
            eo[8u * r + 6u] = tau; eo[8u * r + 7u] = amp;
            if (use_vforce) ws[r - r0] = amp > 1e-20f ? amp : 1e-20f;
        }
        if (use_vforce && cnt > 0u) {
            int ci = (int)cnt;
            vvlog10f(ws + cnt, ws, &ci);
            for (uint32_t i = 0u; i < cnt; i++) {
                uint32_t r = r0 + i;
                float amp = eo[8u * r + 7u];
                eo[8u * r + 7u] = amp > 1e-20f ? (-20.0f * ws[cnt + i]) : 400.0f;
            }
        } else {
            for (uint32_t r = r0; r < r1; r++) {
                float amp = eo[8u * r + 7u];
                eo[8u * r + 7u] = amp > 1e-20f ? (-20.0f * log10f(amp)) : 400.0f;
            }
        }
    });
    return BM_OK;
}

// ===========================================================================
// Unified Runners, Independent Pure-Double Verification & Corruption Checks
// ===========================================================================

static bm_status avs_run_ours_once(avs_state *s)
{
    switch (s->kind) {
    case AVS_KWAVE:
        return bm_gpu_acoustics_kwave_f32(
            s->ctx, avs_buf(s->in0), avs_null(), avs_buf(s->in1),
            avs_buf(s->in2), avs_buf(s->in3), avs_null(), avs_null(),
            avs_null(), avs_buf(s->o0), avs_null(), avs_null(), &s->kw_p, NULL);
    case AVS_BF:
        return bm_gpu_acoustics_ultrasound_bf_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2),
            avs_buf(s->in3), avs_buf(s->in4), avs_buf(s->o0), avs_buf(s->o1),
            avs_buf(s->o2), avs_null(), &s->bf_p, NULL);
    case AVS_RIR:
        return bm_gpu_acoustics_room_rir_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->o0), avs_buf(s->o1),
            avs_buf(s->o2), &s->rir_p, NULL);
    case AVS_HOA:
        return bm_gpu_acoustics_ambisonics_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->in2),
            avs_buf(s->in3), avs_buf(s->o0), avs_buf(s->o1), avs_null(),
            avs_null(), &s->hoa_p, NULL);
    case AVS_PE:
        return bm_gpu_acoustics_underwater_pe_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_null(),
            avs_buf(s->in2), avs_buf(s->o0), avs_buf(s->o1), &s->pe_p, NULL);
    case AVS_RAY:
        return bm_gpu_acoustics_ray_trace_f32(
            s->ctx, avs_buf(s->in0), avs_buf(s->in1), avs_buf(s->o0),
            avs_null(), avs_null(), &s->ray_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status avs_run_base_once(avs_state *s, avs_cand c)
{
    switch (s->kind) {
    case AVS_KWAVE:
        if (c >= AC_MPSG_EXL1) return avs_kwave_run_mps(s, c);
        return avs_kwave_run_cpu(s, c == AC_VDSP_10C);
    case AVS_BF:
        if (c >= AC_MPSG_EXL1) return avs_bf_run_mps(s, c);
        return avs_bf_run_cpu(s, c == AC_VFORCE_10C);
    case AVS_RIR:
        return avs_rir_run_cpu(s, c == AC_VFORCE_10C);
    case AVS_HOA:
        if (c >= AC_MPSG_EXL1) return avs_hoa_run_mps(s, c);
        return avs_hoa_run_cpu(s, c == AC_CBLAS_10C);
    case AVS_PE:
        if (c >= AC_MPSG_EXL1) return avs_pe_run_mps(s, c);
        return avs_pe_run_cpu(s, c == AC_VDSP_10C);
    case AVS_RAY:
        return avs_ray_run_cpu(s, c == AC_VFORCE_10C);
    }
    return BM_ERR_ARG;
}

static bm_status avs_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns_out)
{
    avs_state *s = (avs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = (side == VS_OURS) ? avs_run_ours_once(s)
                                         : avs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns_out = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void avs_corrupt_side(avs_state *s, int side)
{
    id<MTLBuffer> dst = (side == VS_OURS) ? s->o0 : s->b0;
    if (dst == nil) return;
    float *p = (float *)dst.contents;
    uint32_t idx = (s->n_chk > 0u && s->chk_idx != NULL) ? s->chk_idx[0] : 0u;
    float bump = (s->kind == AVS_KWAVE) ? 5.0e4f : 13.75f;
    p[idx] += bump;
    if (s->kind == AVS_PE) {
        id<MTLBuffer> d1 = (side == VS_OURS) ? s->o1 : s->b1;
        if (d1 != nil) ((float *)d1.contents)[0] += 13.75f;
    }
}

static double avs_max_rel_diff(const float *a, const float *b, size_t n)
{
    double max_d = 0.0, max_b = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        double ab = fabs((double)b[i]);
        if (d > max_d) max_d = d;
        if (ab > max_b) max_b = ab;
    }
    return max_d / (max_b + 1e-30);
}

static int avs_verify_side(const avs_state *s, int side, char *note,
                           size_t note_size)
{
    const float *got0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *got1 = NULL;
    if (side == VS_OURS && s->o1 != nil) got1 = (const float *)s->o1.contents;
    if (side == VS_BASE && s->b1 != nil) got1 = (const float *)s->b1.contents;

    // 1. Full output finiteness & reference L2 check
    if (!avs_all_finite(got0, s->ref_full_n)) {
        snprintf(note, note_size, "non-finite primary output");
        return 0;
    }
    double rel_full = 0.0, max_rel = 0.0;
    if (s->ref_full != NULL) {
        if (s->kind == AVS_PE) {
            // Verify complex psi_out globally AND TL over full 90 dB illuminated dynamic range
            const float *psi_got = got1;
            const size_t n_psi = (size_t)s->F * s->nz * 2u;
            if (psi_got == NULL || !avs_all_finite(psi_got, n_psi)) {
                snprintf(note, note_size, "non-finite PE psi_out");
                return 0;
            }
            rel_full = avs_rel_l2(psi_got, s->ref_full, n_psi);
            max_rel = avs_max_rel_diff(psi_got, s->ref_full, n_psi);
            // Also check primary tl_out against sampled illuminated double reference
            if (s->n_chk > 0u) {
                double num = 0.0, den = 0.0;
                for (uint32_t k = 0u; k < s->n_chk; k++) {
                    double v = (double)got0[s->chk_idx[k]];
                    double r = s->ref_chk[k];
                    double d = v - r;
                    num += d * d; den += r * r;
                }
                double rel_tl = sqrt(num) / (sqrt(den) + 1e-30);
                if (!isfinite(rel_tl) || rel_tl >= 1e-4) {
                    snprintf(note, note_size, "PE TL rel_l2=%.2e >= 1e-4", rel_tl);
                    return 0;
                }
            }
        } else {
            rel_full = avs_rel_l2(got0, s->ref_full, s->ref_full_n);
            max_rel = avs_max_rel_diff(got0, s->ref_full, s->ref_full_n);
        }
    }

    // 2. Independent pure-double check on deterministic verification indices (incl. index 0)
    double rel_dbl = 0.0;
    if (s->n_chk > 0u && s->ref_chk != NULL && s->kind != AVS_PE) {
        double num = 0.0, den = 0.0;
        for (uint32_t k = 0u; k < s->n_chk; k++) {
            double v = (double)got0[s->chk_idx[k]];
            double r = s->ref_chk[k];
            if (!isfinite(v)) {
                snprintf(note, note_size, "non-finite at idx %u", s->chk_idx[k]);
                return 0;
            }
            double d = v - r;
            num += d * d; den += r * r;
        }
        rel_dbl = sqrt(num) / (sqrt(den) + 1e-30);
    }

    double lim = (s->kind == AVS_KWAVE || s->kind == AVS_RIR || s->kind == AVS_RAY) ? 5e-5 : 2e-5;
    if (s->kind == AVS_PE) lim = 1e-4;
    double dbl_lim = (s->kind == AVS_BF) ? 1.5e-4 : lim;
    if (!isfinite(rel_full) || rel_full >= lim || !isfinite(max_rel) || max_rel >= 5e-3) {
        snprintf(note, note_size, "rel_l2=%.2e max_rel=%.2e", rel_full, max_rel);
        return 0;
    }
    if (s->n_chk > 0u && s->kind != AVS_PE && (!isfinite(rel_dbl) || rel_dbl >= dbl_lim)) {
        snprintf(note, note_size, "dbl rel_l2=%.2e >= %.1e", rel_dbl, dbl_lim);
        return 0;
    }
    snprintf(note, note_size, "rel=%.2e dbl=%.2e", rel_full, rel_dbl);
    return 1;
}

// Pure-double independent spot reference helpers (verifies both ours & base)
static void avs_build_double_ref_bf(avs_state *s)
{
    const bm_acoustics_ultrasound_bf_params *p = &s->bf_p;
    const uint32_t B = p->batch, nx = p->nx_img, nz = p->nz_img;
    const uint32_t M = p->n_elements, S = p->n_samples;
    const size_t total = (size_t)B * nx * nz;
    const uint32_t nchk = total < 128u ? (uint32_t)total : 128u;
    s->n_chk = nchk;
    s->chk_idx = (uint32_t *)malloc(nchk * sizeof(uint32_t));
    s->ref_chk = (double *)malloc(nchk * sizeof(double));
    const float *rf = (const float *)s->in0.contents;
    const float *ex = (const float *)s->in1.contents;
    const float *ez = (const float *)s->in2.contents;
    const float *gx = (const float *)s->in3.contents;
    const float *gz = (const float *)s->in4.contents;
    const double fs_c = (double)p->fs / (double)p->c0;
    const double t0_s = (double)p->t0 * (double)p->fs;
    const double sin_tx = sin((double)p->tx_angle), cos_tx = cos((double)p->tx_angle);

    for (uint32_t k = 0u; k < nchk; k++) {
        uint32_t idx = (k == 0u) ? 0u : (uint32_t)(((uint64_t)k * total) / nchk);
        s->chk_idx[k] = idx;
        uint32_t b = idx / (nx * nz);
        uint32_t rem = idx - b * nx * nz;
        uint32_t ix = rem / nz, iz = rem - ix * nz;
        double xp = gx[ix], zp = gz[iz];
        double d_tx = xp * sin_tx + zp * cos_tx;
        double half_ap = p->f_number > 0.0f ? fabs(zp) / (2.0 * p->f_number) : 0.0;
        double sw = 0.0, swv = 0.0, qs = 0.0, qq = 0.0;
        uint32_t ma = 0u;
        const float *rf_b = rf + (size_t)b * M * S;
        for (uint32_t m = 0u; m < M; m++) {
            double dxm = xp - ex[m], w = 1.0;
            if (p->f_number > 0.0f) {
                double adx = fabs(dxm);
                if (adx >= half_ap) continue;
                double ch = cos(0.5 * AVS_PI * (adx / half_ap));
                w = ch * ch;
            }
            double d_rx = hypot(dxm, zp - ez[m]);
            double s_idx = (d_tx + d_rx) * fs_c - t0_s;
            if (s_idx < 0.0 || s_idx > (double)(S - 1u)) continue;
            int32_t i0 = (int32_t)floor(s_idx);
            const float *sig = rf_b + (size_t)m * S;
            double val = ((uint32_t)i0 >= S - 1u)
                             ? (double)sig[S - 1u]
                             : ((double)sig[i0] + (s_idx - i0) * ((double)sig[i0 + 1] - sig[i0]));
            sw += w; swv += w * val; qs += val; qq += val * val; ma++;
        }
        double das = sw > 0.0 ? (swv / sw) : 0.0;
        double cf = (ma > 0u && qq > 0.0) ? ((qs * qs) / ((double)ma * qq)) : 0.0;
        if (cf < 0.0) cf = 0.0; if (cf > 1.0) cf = 1.0;
        s->ref_chk[k] = p->use_cf ? (cf * das) : das;
    }
}

static void avs_build_double_ref_rir(avs_state *s)
{
    const bm_acoustics_room_rir_params *p = &s->rir_p;
    const uint32_t M = p->n_mics, K = p->ism_order, T = p->n_samples;
    const int32_t H = (int32_t)p->sinc_half_width;
    const float *mp = (const float *)s->in0.contents;
    const size_t total = (size_t)M * T;
    const uint32_t nchk = total < 64u ? (uint32_t)total : 64u;
    s->n_chk = nchk;
    s->chk_idx = (uint32_t *)malloc(nchk * sizeof(uint32_t));
    s->ref_chk = (double *)malloc(nchk * sizeof(double));
    const double Lx = p->room_dims[0], Ly = p->room_dims[1], Lz = p->room_dims[2];
    const double sx = p->src_pos[0], sy = p->src_pos[1], sz = p->src_pos[2];
    double refw[6];
    for (int i = 0; i < 6; i++) refw[i] = sqrt(fmax(0.0, 1.0 - (double)p->wall_alpha[i]));
    const double inv_4pi = 1.0 / (4.0 * AVS_PI);
    const double fs_c = (double)p->fs / (double)p->c0;
    const double inv_H = H > 0 ? (1.0 / (double)H) : 0.0;
    const double V = Lx * Ly * Lz;
    const double Sx = Ly * Lz, Sy = Lx * Lz, Sz = Lx * Ly, Stot = 2.0 * (Sx + Sy + Sz);
    const double a_bar = (((double)p->wall_alpha[0] + p->wall_alpha[1]) * Sx +
                          ((double)p->wall_alpha[2] + p->wall_alpha[3]) * Sy +
                          ((double)p->wall_alpha[4] + p->wall_alpha[5]) * Sz) / Stot;
    const double mfp = (4.0 * V) / Stot;
    const double decay = a_bar > 0.0 ? ((double)p->c0 * Stot * (-log(1.0 - a_bar)) / (8.0 * V)) : 0.0;
    const double t_mix = ((double)(K + 1u) * mfp) / (double)p->c0;
    const double t_lo = 0.85 * t_mix, t_hi = 1.15 * t_mix, span = t_hi - t_lo;
    const double base_a = (double)p->late_tail_gain * sqrt(1.0 / (4.0 * AVS_PI * V * (double)p->fs));
    const int iK = (int)K;

    for (uint32_t ci = 0u; ci < nchk; ci++) {
        uint32_t idx;
        if (ci == 0u) {
            idx = 0u;
        } else {
            uint32_t m_pick = ci % M;
            uint32_t t_pick = (uint32_t)(((uint64_t)ci * 2654435761ull) % T);
            idx = m_pick * T + t_pick;
        }
        s->chk_idx[ci] = idx;
        uint32_t m = idx / T, ti = idx - m * T;
        double mx = mp[3u * m + 0u], my = mp[3u * m + 1u], mz = mp[3u * m + 2u];
        double acc = 0.0;
        for (int nx = -iK; nx <= iK; nx++) {
            int anx = nx < 0 ? -nx : nx;
            for (int ny = -(iK - anx); ny <= (iK - anx); ny++) {
                int any_v = ny < 0 ? -ny : ny;
                int nz_lim = iK - anx - any_v;
                for (int nz = -nz_lim; nz <= nz_lim; nz++) {
                    double ix = ((nx & 1) ? ((double)(nx + 1) * Lx - sx) : ((double)nx * Lx + sx));
                    double iy = ((ny & 1) ? ((double)(ny + 1) * Ly - sy) : ((double)ny * Ly + sy));
                    double iz = ((nz & 1) ? ((double)(nz + 1) * Lz - sz) : ((double)nz * Lz + sz));
                    double d = sqrt((ix - mx) * (ix - mx) + (iy - my) * (iy - my) + (iz - mz) * (iz - mz));
                    if (d < 1e-4) d = 1e-4;
                    double tau = d * fs_c;
                    int32_t tc = (int32_t)floor(tau + 0.5);
                    if ((int32_t)ti < tc - H || (int32_t)ti > tc + H) continue;
                    int hx = nx > 0 ? ((nx + 1) / 2) : ((-nx) / 2);
                    int lx = nx > 0 ? (nx / 2) : ((-nx + 1) / 2);
                    int hy = ny > 0 ? ((ny + 1) / 2) : ((-ny) / 2);
                    int ly = ny > 0 ? (ny / 2) : ((-ny + 1) / 2);
                    int hz = nz > 0 ? ((nz + 1) / 2) : ((-nz) / 2);
                    int lz = nz > 0 ? (nz / 2) : ((-nz + 1) / 2);
                    double g = pow(refw[0], lx) * pow(refw[1], hx) *
                               pow(refw[2], ly) * pow(refw[3], hy) *
                               pow(refw[4], lz) * pow(refw[5], hz) * inv_4pi / d;
                    double u = (double)ti - tau;
                    double au = fabs(u);
                    if (H == 0) {
                        if ((int32_t)ti == tc) acc += g;
                    } else if (au < (double)H) {
                        double sc = au < 1e-9 ? 1.0 : (sin(AVS_PI * u) / (AVS_PI * u));
                        double win = 0.5 * (1.0 + cos(AVS_PI * u * inv_H));
                        acc += g * sc * win;
                    }
                }
            }
        }
        if (p->late_tail_gain > 0.0f && a_bar < 1.0 - 1e-7) {
            double ts = (double)ti / (double)p->fs;
            if (ts > t_lo) {
                double env = (ts < t_hi && span > 0.0) ? (0.5 * (1.0 - cos(AVS_PI * (ts - t_lo) / span))) : 1.0;
                acc += base_a * env * exp(-decay * ts) * (double)avs_philox_gauss(m, ti, p->seed);
            }
        }
        s->ref_chk[ci] = acc;
    }
}

static void avs_build_double_ref_hoa(avs_state *s)
{
    const bm_acoustics_ambisonics_params *p = &s->hoa_p;
    const uint32_t B = p->batch, S = p->n_samples, K = p->n_sources, L = p->order, C = s->C;
    const size_t total = (size_t)B * C * S;
    const uint32_t nchk = total < 128u ? (uint32_t)total : 128u;
    s->n_chk = nchk;
    s->chk_idx = (uint32_t *)malloc(nchk * sizeof(uint32_t));
    s->ref_chk = (double *)malloc(nchk * sizeof(double));
    const float *aud = (const float *)s->in0.contents;
    const float *dirs = (const float *)s->in1.contents;
    const float *eul = (const float *)s->in2.contents;
    float *Y = (float *)malloc((size_t)C * K * sizeof(float));
    float *D = (float *)malloc((size_t)C * C * sizeof(float));
    float *W = (float *)malloc((size_t)C * K * sizeof(float));
    uint32_t cur_b = UINT32_MAX;
    for (uint32_t k = 0u; k < nchk; k++) {
        uint32_t idx = (k == 0u) ? 0u : (uint32_t)(((uint64_t)k * total) / nchk);
        s->chk_idx[k] = idx;
        uint32_t b = idx / (C * S);
        uint32_t rem = idx - b * C * S;
        uint32_t ch = rem / S, si = rem - ch * S;
        if (b != cur_b) {
            avs_hoa_prep_block(dirs + (size_t)b * K * 2u, eul + (size_t)b * 3u,
                               K, L, C, p->sh_norm, Y, D, W);
            cur_b = b;
        }
        double acc = 0.0;
        const float *ab = aud + (size_t)b * K * S;
        for (uint32_t j = 0u; j < K; j++) acc += (double)W[(size_t)ch * K + j] * (double)ab[(size_t)j * S + si];
        s->ref_chk[k] = acc;
    }
    free(Y); free(D); free(W);
}

static void avs_fft1d_dbl(uint32_t n, double *re, double *im, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = (inv ? AVS_TWO_PI : -AVS_TWO_PI) / (double)len;
        double wr = cos(ang), wi = sin(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            double cr = 1.0, ci = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j, v = u + half;
                double vr = re[v] * cr - im[v] * ci;
                double vi = re[v] * ci + im[v] * cr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                double nr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr; cr = nr;
            }
        }
    }
    if (inv) {
        double s = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= s; im[i] *= s; }
    }
}

static void avs_build_double_ref_pe(avs_state *s, float *tl_ref_out)
{
    const bm_acoustics_underwater_pe_params *p = &s->pe_p;
    const uint32_t nz = p->nz, R = p->n_ranges, F = p->n_freqs, hn = nz >> 1u;
    const float *fr = (const float *)s->in0.contents;
    const float *cp = (const float *)s->in1.contents;
    const float *pin = (const float *)s->in2.contents;
    const float *sponge = s->aux0;
    const double dkz = AVS_PI / ((double)nz * (double)p->dz);
    double *dc = (double *)malloc(nz * sizeof(double));
    double *ds = (double *)malloc(nz * sizeof(double));
    for (uint32_t m = 0u; m < nz; m++) {
        double a = AVS_PI * (double)m / (2.0 * (double)nz);
        dc[m] = cos(a); ds[m] = sin(a);
    }
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(F, dq, ^(size_t fi) {
        uint32_t f = (uint32_t)fi;
        double *ws = (double *)malloc(10u * nz * sizeof(double));
        double *pr = ws, *pi = pr + nz, *tr = pi + nz, *ti = tr + nz;
        double *sr = ti + nz, *si = sr + nz, *drr = si + nz, *dri = drr + nz;
        double *rfr = dri + nz, *rfi = rfr + nz;
        double k0 = (AVS_TWO_PI * (double)fr[f]) / (double)p->c_ref;
        for (uint32_t m = 1u; m <= nz; m++) {
            double kz = dkz * (double)m;
            double diff = k0 * k0 - kz * kz;
            if (diff >= 0.0) {
                double ph = (-(double)p->dr * kz * kz) / (sqrt(diff) + k0);
                drr[m - 1u] = cos(ph); dri[m - 1u] = sin(ph);
            } else {
                double dp = exp(-(double)p->dr * sqrt(-diff));
                double ph = -(double)p->dr * k0;
                drr[m - 1u] = dp * cos(ph); dri[m - 1u] = dp * sin(ph);
            }
        }
        double half_dr = 0.5 * (double)p->dr;
        for (uint32_t j = 0u; j < nz; j++) {
            double ph = k0 * half_dr * (((double)p->c_ref - (double)cp[j]) / (double)cp[j]);
            double dp = sponge[j] > 0.0f ? exp(-(double)sponge[j] * half_dr) : 1.0;
            rfr[j] = dp * cos(ph); rfi[j] = dp * sin(ph);
            pr[j] = (double)pin[((size_t)f * nz + j) * 2u + 0u];
            pi[j] = (double)pin[((size_t)f * nz + j) * 2u + 1u];
        }
        float *tl_f = tl_ref_out + (size_t)f * R * nz;
        for (uint32_t step = 0u; step < R; step++) {
            for (uint32_t k = 0u; k < hn; k++) {
                uint32_t je = 2u * k, jo = je + 1u;
                tr[k] = pr[je] * rfr[je] - pi[je] * rfi[je];
                ti[k] = pr[je] * rfi[je] + pi[je] * rfr[je];
                tr[nz - 1u - k] = -(pr[jo] * rfr[jo] - pi[jo] * rfi[jo]);
                ti[nz - 1u - k] = -(pr[jo] * rfi[jo] + pi[jo] * rfr[jo]);
            }
            avs_fft1d_dbl(nz, tr, ti, 0);
            sr[nz - 1u] = tr[0] * drr[nz - 1u] - ti[0] * dri[nz - 1u];
            si[nz - 1u] = tr[0] * dri[nz - 1u] + ti[0] * drr[nz - 1u];
            for (uint32_t m = 1u; m < nz; m++) {
                uint32_t nm = nz - m;
                double ur_r = 0.5 * (tr[m] + tr[nm]), ur_i = 0.5 * (ti[m] - ti[nm]);
                double ui_r = 0.5 * (ti[m] + ti[nm]), ui_i = 0.5 * (tr[nm] - tr[m]);
                double smr = ur_r * ds[m] - ur_i * dc[m];
                double smi = ui_r * ds[m] - ui_i * dc[m];
                sr[m - 1u] = smr * drr[m - 1u] - smi * dri[m - 1u];
                si[m - 1u] = smr * dri[m - 1u] + smi * drr[m - 1u];
            }
            tr[0] = sr[nz - 1u]; ti[0] = si[nz - 1u];
            for (uint32_t m = 1u; m < nz; m++) {
                double srm = sr[m - 1u], srnm = sr[nz - m - 1u];
                double sim = si[m - 1u], sinm = si[nz - m - 1u];
                double zrr = dc[m] * srnm + ds[m] * srm, zri = ds[m] * srnm - dc[m] * srm;
                double zir = dc[m] * sinm + ds[m] * sim, zii = ds[m] * sinm - dc[m] * sim;
                tr[m] = zrr - zii; ti[m] = zri + zir;
            }
            avs_fft1d_dbl(nz, tr, ti, 1);
            double r_db = 10.0 * log10((double)p->r0 + (double)(step + 1u) * (double)p->dr);
            float *tl_row = tl_f + (size_t)step * nz;
            for (uint32_t k = 0u; k < hn; k++) {
                uint32_t je = 2u * k, jo = je + 1u;
                double er = tr[k], ei = ti[k], or_ = -tr[nz - 1u - k], oi = -ti[nz - 1u - k];
                double nr0 = er * rfr[je] - ei * rfi[je], ni0 = er * rfi[je] + ei * rfr[je];
                double nr1 = or_ * rfr[jo] - oi * rfi[jo], ni1 = or_ * rfi[jo] + oi * rfr[jo];
                pr[je] = nr0; pi[je] = ni0; pr[jo] = nr1; pi[jo] = ni1;
                double m0 = hypot(nr0, ni0), m1 = hypot(nr1, ni1);
                tl_row[je] = (float)(m0 > 1e-20 ? (r_db - 20.0 * log10(m0)) : (r_db + 400.0));
                tl_row[jo] = (float)(m1 > 1e-20 ? (r_db - 20.0 * log10(m1)) : (r_db + 400.0));
            }
        }
        float *po = s->ref_full + (size_t)f * nz * 2u;
        for (uint32_t j = 0u; j < nz; j++) {
            po[2u * j + 0u] = (float)pr[j];
            po[2u * j + 1u] = (float)pi[j];
        }
        free(ws);
    });
    free(dc); free(ds);
}

static void avs_build_double_ref_ray(avs_state *s)
{
    const bm_acoustics_ray_trace_params *p = &s->ray_p;
    const uint32_t nr = p->n_rays, n_steps = p->n_steps, nz = p->n_z, segs = nz - 1u;
    const double dz = p->dz, ds = p->ds, zmax = (double)segs * dz;
    const float *ct = (const float *)s->in0.contents;
    const float *ri = (const float *)s->in1.contents;
    // Pure-double cubic spline
    double *c = (double *)calloc(nz, sizeof(double));
    double *mu = (double *)calloc(nz, sizeof(double));
    double *zv = (double *)calloc(nz, sizeof(double));
    double *cf = (double *)malloc(4u * segs * sizeof(double));
    for (uint32_t i = 1u; i < segs; i++) {
        double al = (3.0 / dz) * ((double)ct[i + 1u] - 2.0 * ct[i] + ct[i - 1u]);
        double l = 4.0 * dz - dz * mu[i - 1u];
        mu[i] = dz / l; zv[i] = (al - dz * zv[i - 1u]) / l;
    }
    for (int32_t i = (int32_t)segs - 1; i >= 0; i--) {
        c[i] = zv[i] - mu[i] * c[i + 1];
        cf[4u * (uint32_t)i + 0u] = ct[i];
        cf[4u * (uint32_t)i + 1u] = ((double)ct[i + 1] - ct[i]) / dz - dz * (c[i + 1] + 2.0 * c[i]) / 3.0;
        cf[4u * (uint32_t)i + 2u] = c[i];
        cf[4u * (uint32_t)i + 3u] = (c[i + 1] - c[i]) / (3.0 * dz);
    }
    const uint32_t n_rays_chk = nr < 16u ? nr : 16u;
    s->n_chk = n_rays_chk * 8u;
    s->chk_idx = (uint32_t *)malloc(s->n_chk * sizeof(uint32_t));
    s->ref_chk = (double *)malloc(s->n_chk * sizeof(double));

    for (uint32_t k = 0u; k < n_rays_chk; k++) {
        uint32_t r = (k == 0u) ? 0u : (uint32_t)(((uint64_t)k * nr) / n_rays_chk);
        double x0 = ri[5u * r + 0u], y0 = ri[5u * r + 1u], z0 = ri[5u * r + 2u];
        double th0 = ri[5u * r + 3u], ph0 = ri[5u * r + 4u];
        double x = x0, y = y0, z = z0;
        uint32_t seg = (uint32_t)floor(fmax(0.0, fmin(z, zmax)) / dz);
        if (seg >= segs) seg = segs - 1u;
        double t = z - seg * dz;
        double c0 = ((cf[4u * seg + 3u] * t + cf[4u * seg + 2u]) * t + cf[4u * seg + 1u]) * t + cf[4u * seg + 0u];
        double cth = cos(th0), sth = sin(th0), cph = cos(ph0), sph = sin(ph0);
        double xix = (cth * cph) / c0, xiy = (cth * sph) / c0, xiz = sth / c0;
        double xih2 = xix * xix + xiy * xiy;
        double q = 0.0, pd = 1.0 / c0, tau = 0.0, ramp = 1.0;

        for (uint32_t step = 0u; step < n_steps; step++) {
            double rem = ds;
            for (int sub = 0; sub < 8 && rem > 1e-9 * ds; sub++) {
                double ox = x, oy = y, oz = z, oxz = xiz, oq = q, op = pd, ot = tau;
                double h = rem;
                // Inline pure-double RK4 substep
                double zk[4] = {z, 0, 0, 0}, kx[4], ky[4], kz[4], kxz[4], kq[4], kp[4], kt[4];
                double wz[4] = {0.0, 0.5, 0.5, 1.0};
                for (int st = 0; st < 4; st++) {
                    double zz = st == 0 ? z : (z + wz[st] * h * kz[st - 1]);
                    double xz_v = st == 0 ? xiz : (xiz + wz[st] * h * kxz[st - 1]);
                    double q_v = st == 0 ? q : (q + wz[st] * h * kq[st - 1]);
                    double p_v = st == 0 ? pd : (pd + wz[st] * h * kp[st - 1]);
                    double zc = zz < 0.0 ? 0.0 : (zz > zmax ? zmax : zz);
                    uint32_t sg = (uint32_t)floor(zc / dz); if (sg >= segs) sg = segs - 1u;
                    double dt = zc - sg * dz;
                    double a = cf[4u * sg], b = cf[4u * sg + 1u], cc = cf[4u * sg + 2u], d = cf[4u * sg + 3u];
                    double cv = ((d * dt + cc) * dt + b) * dt + a;
                    double dc = (3.0 * d * dt + 2.0 * cc) * dt + b;
                    double d2c = 6.0 * d * dt + 2.0 * cc;
                    kx[st] = cv * xix; ky[st] = cv * xiy; kz[st] = cv * xz_v;
                    kxz[st] = -dc / (cv * cv); kq[st] = cv * p_v; kp[st] = -(d2c * xih2) * q_v;
                    kt[st] = 1.0 / cv;
                }
                double h6 = h / 6.0;
                x += h6 * (kx[0] + 2.0 * (kx[1] + kx[2]) + kx[3]);
                y += h6 * (ky[0] + 2.0 * (ky[1] + ky[2]) + ky[3]);
                z += h6 * (kz[0] + 2.0 * (kz[1] + kz[2]) + kz[3]);
                xiz += h6 * (kxz[0] + 2.0 * (kxz[1] + kxz[2]) + kxz[3]);
                q += h6 * (kq[0] + 2.0 * (kq[1] + kq[2]) + kq[3]);
                pd += h6 * (kp[0] + 2.0 * (kp[1] + kp[2]) + kp[3]);
                tau += h6 * (kt[0] + 2.0 * (kt[1] + kt[2]) + kt[3]);
                (void)zk;
                if (z < 0.0 || z > zmax) {
                    double zb = z < 0.0 ? 0.0 : zmax;
                    double den = z - oz;
                    double frac = fabs(den) > 1e-12 ? ((zb - oz) / den) : 0.0;
                    if (frac < 0.0) frac = 0.0; if (frac > 1.0) frac = 1.0;
                    double h1 = rem * frac;
                    x = ox; y = oy; z = oz; xiz = oxz; q = oq; pd = op; tau = ot;
                    if (h1 > 0.0) {
                        for (int st = 0; st < 4; st++) {
                            double zz = st == 0 ? z : (z + wz[st] * h1 * kz[st - 1]);
                            double xz_v = st == 0 ? xiz : (xiz + wz[st] * h1 * kxz[st - 1]);
                            double q_v = st == 0 ? q : (q + wz[st] * h1 * kq[st - 1]);
                            double p_v = st == 0 ? pd : (pd + wz[st] * h1 * kp[st - 1]);
                            double zc = zz < 0.0 ? 0.0 : (zz > zmax ? zmax : zz);
                            uint32_t sg = (uint32_t)floor(zc / dz); if (sg >= segs) sg = segs - 1u;
                            double dt = zc - sg * dz;
                            double a = cf[4u * sg], b = cf[4u * sg + 1u], cc = cf[4u * sg + 2u], d = cf[4u * sg + 3u];
                            double cv = ((d * dt + cc) * dt + b) * dt + a;
                            double dc = (3.0 * d * dt + 2.0 * cc) * dt + b;
                            double d2c = 6.0 * d * dt + 2.0 * cc;
                            kx[st] = cv * xix; ky[st] = cv * xiy; kz[st] = cv * xz_v;
                            kxz[st] = -dc / (cv * cv); kq[st] = cv * p_v; kp[st] = -(d2c * xih2) * q_v;
                            kt[st] = 1.0 / cv;
                        }
                        double h16 = h1 / 6.0;
                        x += h16 * (kx[0] + 2.0 * (kx[1] + kx[2]) + kx[3]);
                        y += h16 * (ky[0] + 2.0 * (ky[1] + ky[2]) + ky[3]);
                        z += h16 * (kz[0] + 2.0 * (kz[1] + kz[2]) + kz[3]);
                        xiz += h16 * (kxz[0] + 2.0 * (kxz[1] + kxz[2]) + kxz[3]);
                        q += h16 * (kq[0] + 2.0 * (kq[1] + kq[2]) + kq[3]);
                        pd += h16 * (kp[0] + 2.0 * (kp[1] + kp[2]) + kp[3]);
                        tau += h16 * (kt[0] + 2.0 * (kt[1] + kt[2]) + kt[3]);
                    }
                    z = zb;
                    if (zb == 0.0) { if (xiz < 0.0) xiz = -xiz; ramp *= p->refl_surf; }
                    else { if (xiz > 0.0) xiz = -xiz; ramp *= p->refl_bot; }
                    rem -= h1;
                } else {
                    rem = 0.0;
                }
            }
            if (z < 0.0) z = 0.0; if (z > zmax) z = zmax;
        }
        uint32_t sg = (uint32_t)floor(fmax(0.0, fmin(z, zmax)) / dz); if (sg >= segs) sg = segs - 1u;
        double dt = z - sg * dz;
        double c_end = ((cf[4u * sg + 3u] * dt + cf[4u * sg + 2u]) * dt + cf[4u * sg + 1u]) * dt + cf[4u * sg + 0u];
        double r_h = hypot(x - x0, y - y0);
        double q_eff = fabs(q) > p->q_min ? fabs(q) : p->q_min;
        double r_eff = r_h > p->q_min ? r_h : p->q_min;
        double cos_eff = fabs(cth) > 1e-6 ? fabs(cth) : 1e-6;
        double amp = ramp * (p->vol_atten > 0.0f ? exp(-p->vol_atten * n_steps * ds) : 1.0) *
                     sqrt((c_end * cos_eff) / (r_eff * c0 * q_eff));
        double tl = amp > 1e-20 ? (-20.0 * log10(amp)) : 400.0;
        double vals[8] = {x, y, z, xix, xiy, xiz, tau, tl};
        for (uint32_t j = 0u; j < 8u; j++) {
            s->chk_idx[8u * k + j] = 8u * r + j;
            s->ref_chk[8u * k + j] = vals[j];
        }
    }
    free(c); free(mu); free(zv); free(cf);
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_acoustics_prepare
// ---------------------------------------------------------------------------

bm_status vs_acoustics_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "null request or pair");
            return BM_ERR_ARG;
        }
        avs_kind kind;
        int want_dims = 3;
        bm_acoustics_mode bm_mode = BM_ACOUSTICS_HETERO;
        if (strcmp(request->name, "gpu.acoustics.kwave.f32") == 0) {
            kind = AVS_KWAVE; want_dims = 3; bm_mode = BM_ACOUSTICS_GPU;
        } else if (strcmp(request->name, "acoustics.hetero.ultrasound_bf.f32") == 0) {
            kind = AVS_BF; want_dims = 3; bm_mode = BM_ACOUSTICS_HETERO;
        } else if (strcmp(request->name, "acoustics.hetero.room_rir.f32") == 0) {
            kind = AVS_RIR; want_dims = 3; bm_mode = BM_ACOUSTICS_HETERO;
        } else if (strcmp(request->name, "acoustics.hetero.ambisonics.f32") == 0) {
            kind = AVS_HOA; want_dims = 3; bm_mode = BM_ACOUSTICS_HETERO;
        } else if (strcmp(request->name, "gpu.acoustics.underwater_pe.f32") == 0) {
            kind = AVS_PE; want_dims = 3; bm_mode = BM_ACOUSTICS_GPU;
        } else if (strcmp(request->name, "acoustics.hetero.ray_trace.f32") == 0) {
            kind = AVS_RAY; want_dims = 2; bm_mode = BM_ACOUSTICS_HETERO;
        } else {
            snprintf(message, message_size, "unknown acoustics case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimensions, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of uint32 range", i);
                return BM_ERR_ARG;
            }
        }

        bm_status st = avs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        avs_state *s = (avs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of host memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_acoustics_create((__bridge void *)g_avs_dev,
                                     (__bridge void *)g_avs_q, bm_mode,
                                     &s->ctx, message, message_size);
        if (st != BM_OK) { avs_release(s); return st; }

        uint64_t rng = 0x5179AC00571C5ull ^ ((uint64_t)kind << 48);
        avs_cand cands[AVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == AVS_KWAVE) {
            s->nx = (uint32_t)request->dims[0];
            s->ny = (uint32_t)request->dims[1];
            uint32_t steps = (uint32_t)request->dims[2];
            if (s->nx < 8u || s->nx > BM_ACOUSTICS_MAX_KWAVE_2D || (s->nx & (s->nx - 1u)) != 0u ||
                s->ny < 8u || s->ny > BM_ACOUSTICS_MAX_KWAVE_2D || (s->ny & (s->ny - 1u)) != 0u ||
                steps == 0u || steps > 100000u) {
                snprintf(message, message_size, "kwave requires pow2 Nx,Ny in [8,1024] and steps in [1,100000]");
                avs_release(s);
                return BM_ERR_ARG;
            }
            const size_t N = (size_t)s->nx * s->ny;
            if ((uint64_t)N * 144ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "kwave exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            const float c_ref = 1500.0f, dx = 1e-4f, dt = 0.3f * dx / c_ref;
            s->kw_p = bm_acoustics_kwave_params_default(s->nx, s->ny, 1u, steps, dx, dt, c_ref);
            s->kw_p.pml_size = (s->nx >= 32u && s->ny >= 32u) ? 8u : 0u;
            s->kw_p.pml_alpha = (s->kw_p.pml_size > 0u) ? 2.0f : 0.0f;

            s->in0 = avs_alloc_shared(N * 4u);
            s->in1 = avs_alloc_shared(N * 4u);
            s->in2 = avs_alloc_shared(N * 4u);
            s->in3 = avs_alloc_shared(N * 4u);
            s->o0 = avs_alloc_shared(N * 4u);
            s->b0 = avs_alloc_shared(N * 4u);
            s->aux0 = (float *)malloc(6u * N * sizeof(float));
            s->aux1 = (float *)malloc(4u * N * sizeof(float));
            s->aux2 = (float *)malloc(8u * N * sizeof(float));
            s->aux3 = (float *)malloc((2u * s->nx + 2u * s->ny) * sizeof(float));
            s->ws_stride = (2u * s->ny * sizeof(float)) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc(N * sizeof(float));
            s->ref_full_n = N;
            s->vdsp_x = vDSP_create_fftsetup(avs_log2_u32(s->nx), kFFTRadix2);
            s->vdsp_y = vDSP_create_fftsetup(avs_log2_u32(s->ny), kFFTRadix2);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->o0 || !s->b0 ||
                !s->aux0 || !s->aux1 || !s->aux2 || !s->aux3 || !s->ws_base ||
                !s->ref_full || !s->vdsp_x || !s->vdsp_y ||
                !avs_fft_plan_init(&s->fpx, s->nx) || !avs_fft_plan_init(&s->fpy, s->ny)) {
                snprintf(message, message_size, "out of memory allocating kwave buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *pi = (float *)s->in0.contents, *c0 = (float *)s->in1.contents;
            float *r0 = (float *)s->in2.contents, *ba = (float *)s->in3.contents;
            double cx = 0.5 * s->nx, cy = 0.5 * s->ny, sig = 0.08 * (double)(s->nx < s->ny ? s->nx : s->ny);
            for (uint32_t y = 0u; y < s->ny; y++) {
                for (uint32_t x = 0u; x < s->nx; x++) {
                    size_t i = (size_t)y * s->nx + x;
                    double rx = (double)x - cx, ry = (double)y - cy;
                    pi[i] = (float)(1.5e5 * exp(-0.5 * (rx * rx + ry * ry) / (sig * sig)));
                    c0[i] = 1500.0f + 40.0f * sinf((float)(AVS_TWO_PI * x / s->nx)) * cosf((float)(AVS_TWO_PI * y / s->ny));
                    r0[i] = 1000.0f + 25.0f * cosf((float)(AVS_TWO_PI * y / s->ny));
                    ba[i] = 5.0f;
                }
            }
            // Precompute full 2D k-space operators for CPU vDSP/GCD & MPSGraph
            for (uint32_t y = 0u; y < s->ny; y++) {
                int32_t iy = (y <= (s->ny >> 1u)) ? (int32_t)y : (int32_t)y - (int32_t)s->ny;
                double ky = AVS_TWO_PI * (double)iy / ((double)s->ny * dx);
                for (uint32_t x = 0u; x < s->nx; x++) {
                    int32_t ix = (x <= (s->nx >> 1u)) ? (int32_t)x : (int32_t)x - (int32_t)s->nx;
                    double kx = AVS_TWO_PI * (double)ix / ((double)s->nx * dx);
                    double km = hypot(kx, ky);
                    double arg = 0.5 * c_ref * km * dt;
                    double kap = arg > 1e-6 ? (sin(arg) / arg) : 1.0;
                    double phx = 0.5 * kx * dx, phy = 0.5 * ky * dx;
                    size_t i = (size_t)y * s->nx + x;
                    s->aux2[0u * N + i] = (float)(-kx * kap * sin(phx));
                    s->aux2[1u * N + i] = (float)( kx * kap * cos(phx));
                    s->aux2[2u * N + i] = (float)(-ky * kap * sin(phy));
                    s->aux2[3u * N + i] = (float)( ky * kap * cos(phy));
                    s->aux2[4u * N + i] = (float)( kx * kap * sin(phx));
                    s->aux2[5u * N + i] = (float)( kx * kap * cos(phx));
                    s->aux2[6u * N + i] = (float)( ky * kap * sin(phy));
                    s->aux2[7u * N + i] = (float)( ky * kap * cos(phy));
                }
            }
            avs_kwave_build_pml(s->nx, s->kw_p.pml_size, s->kw_p.pml_alpha, c_ref, dx, dt, s->aux3, s->aux3 + s->nx);
            avs_kwave_build_pml(s->ny, s->kw_p.pml_size, s->kw_p.pml_alpha, c_ref, dx, dt, s->aux3 + 2u * s->nx, s->aux3 + 2u * s->nx + s->ny);

            st = bm_cpu_acoustics_kwave_f32(pi, NULL, c0, r0, ba, NULL, NULL, NULL, s->ref_full, NULL, NULL, &s->kw_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }

            if (avs_build_mps_kwave(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_VDSP_10C;
            cands[n_cands++] = AC_GCD_10C;
            // 7 2D R2C/C2R FFTs + field updates per step
            double lg2 = log2((double)N);
            bytes = (double)steps * (double)N * 4.0 * 20.0;
            flops = (double)steps * (double)N * (7.0 * 2.5 * lg2 + 24.0);
        } else if (kind == AVS_BF) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t pix = (uint32_t)request->dims[1];
            uint32_t M = (uint32_t)request->dims[2];
            if (M == 0u || M > BM_ACOUSTICS_MAX_BF_ELEMS) {
                snprintf(message, message_size, "ultrasound_bf requires elements in [1,1024]");
                avs_release(s);
                return BM_ERR_ARG;
            }
            // Exact factorization pix = nx * nz with nz <= 4096 (prefer nz near 256..512)
            uint32_t nz = 0u, nx = 0u;
            uint32_t pref[6] = {512u, 256u, 128u, 64u, 32u, 16u};
            for (int k = 0; k < 6; k++) {
                if (pix >= pref[k] && (pix % pref[k]) == 0u) {
                    nz = pref[k]; nx = pix / nz; break;
                }
            }
            if (nz == 0u) {
                // Find divisor closest to min(256, pix) with nz <= 4096
                uint32_t cap = pix < BM_ACOUSTICS_MAX_BF_NZ ? pix : BM_ACOUSTICS_MAX_BF_NZ;
                uint32_t target = cap < 256u ? cap : 256u;
                uint32_t best_d = 0u;
                uint32_t best_dist = UINT32_MAX;
                for (uint32_t d = 1u; (uint64_t)d * d <= pix; d++) {
                    if ((pix % d) == 0u) {
                        uint32_t d2 = pix / d;
                        if (d <= BM_ACOUSTICS_MAX_BF_NZ) {
                            uint32_t dist = d > target ? d - target : target - d;
                            if (dist < best_dist) { best_dist = dist; best_d = d; }
                        }
                        if (d2 <= BM_ACOUSTICS_MAX_BF_NZ) {
                            uint32_t dist = d2 > target ? d2 - target : target - d2;
                            if (dist < best_dist) { best_dist = dist; best_d = d2; }
                        }
                    }
                }
                if (best_d == 0u) {
                    snprintf(message, message_size, "ultrasound_bf Pixels=%u has no factor <= 4096", pix);
                    avs_release(s);
                    return BM_ERR_ARG;
                }
                nz = best_d;
                nx = pix / nz;
            }
            uint32_t S = (pix <= 1024u) ? 256u : 512u;
            uint64_t b_rf = (uint64_t)B * M * S * 4ull;
            uint64_t b_img = (uint64_t)B * pix * 4ull;
            if (b_rf + 8ull * b_img > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ultrasound_bf exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            s->nx = nx; s->nz = nz; s->M = M; s->S = S;
            s->nfft = nz >= 2u ? avs_next_pow2(nz) : 1u;
            s->bf_p = bm_acoustics_ultrasound_bf_params_default(B, nx, nz, M, S, 1540.0f, 40e6f);
            s->bf_p.interp_mode = BM_ACOUSTICS_INTERP_LINEAR;
            s->bf_p.use_cf = 1u;

            s->in0 = avs_alloc_shared((size_t)b_rf);
            s->in1 = avs_alloc_shared((size_t)M * 4u);
            s->in2 = avs_alloc_shared((size_t)M * 4u);
            s->in3 = avs_alloc_shared((size_t)nx * 4u);
            s->in4 = avs_alloc_shared((size_t)nz * 4u);
            s->o0 = avs_alloc_shared((size_t)b_img);
            s->o1 = avs_alloc_shared((size_t)b_img);
            s->o2 = avs_alloc_shared((size_t)b_img);
            s->b0 = avs_alloc_shared((size_t)b_img);
            s->b1 = avs_alloc_shared((size_t)b_img);
            s->b2 = avs_alloc_shared((size_t)b_img);
            s->ref_full = (float *)malloc((size_t)b_img);
            s->ref_full_n = (size_t)B * pix;
            s->ws_stride = ((size_t)2u * s->nfft + 4u * M) * sizeof(float) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (s->nfft >= 2u) {
                s->vdsp_1d = vDSP_create_fftsetup(avs_log2_u32(s->nfft), kFFTRadix2);
                if (!avs_fft_plan_init(&s->fp1, s->nfft)) { avs_release(s); return BM_ERR_MEMORY; }
            }
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->o0 ||
                !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 || !s->ref_full || !s->ws_base) {
                snprintf(message, message_size, "out of memory allocating ultrasound_bf buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *ex = (float *)s->in1.contents, *ez = (float *)s->in2.contents;
            float *gx = (float *)s->in3.contents, *gz = (float *)s->in4.contents;
            for (uint32_t m = 0u; m < M; m++) { ex[m] = ((float)m - 0.5f * (float)(M - 1u)) * 3e-4f; ez[m] = 0.0f; }
            for (uint32_t ix = 0u; ix < nx; ix++) gx[ix] = ((float)ix - 0.5f * (float)(nx - 1u)) * (0.030f / (float)(nx > 1u ? nx - 1u : 1u));
            for (uint32_t iz = 0u; iz < nz; iz++) gz[iz] = 0.004f + (float)iz * (0.014f / (float)(nz > 1u ? nz - 1u : 1u));
            float *rf = (float *)s->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float sx_p = ((float)(b % 7u) - 3.0f) * 2e-3f;
                float sz_p = 0.007f + (float)(b % 5u) * 1.5e-3f;
                for (uint32_t m = 0u; m < M; m++) {
                    float tau = (sz_p + hypotf(sx_p - ex[m], sz_p)) * (s->bf_p.fs / s->bf_p.c0);
                    float prev = (float)(avs_u01(&rng) - 0.5);
                    for (uint32_t si = 0u; si < S; si++) {
                        float cur = (float)(avs_u01(&rng) - 0.5);
                        float dt_s = (float)si - tau;
                        float echo = expf(-0.12f * dt_s * dt_s) * cosf((float)AVS_TWO_PI * 0.15f * dt_s);
                        rf[((size_t)b * M + m) * S + si] = echo + 0.05f * (prev + cur);
                        prev = cur;
                    }
                }
            }
            st = bm_cpu_acoustics_ultrasound_bf_f32(rf, ex, ez, gx, gz, s->ref_full, NULL, NULL, NULL, &s->bf_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            avs_build_double_ref_bf(s);

            if (avs_build_mps_bf(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_VFORCE_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(b_rf + 3ull * b_img);
            flops = (double)B * (double)pix * (double)M * 18.0;
        } else if (kind == AVS_RIR) {
            uint32_t M = (uint32_t)request->dims[0];
            uint32_t K = (uint32_t)request->dims[1];
            uint32_t T = (uint32_t)request->dims[2];
            if (K > BM_ACOUSTICS_MAX_ISM_ORDER || T < 16u) {
                snprintf(message, message_size, "room_rir requires order in [0,20] and samples >= 16");
                avs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t b_rir = (uint64_t)M * T * 4ull;
            if (b_rir * 6ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "room_rir exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            s->M = M; s->K = K; s->S = T;
            s->n_imgs = (4u * K * K * K + 6u * K * K + 8u * K) / 3u + 1u;
            s->rir_p = bm_acoustics_room_rir_params_default(M, K, T, 9.0f, 7.0f, 4.2f, 16000.0f);
            s->in0 = avs_alloc_shared((size_t)M * 3u * 4u);
            s->o0 = avs_alloc_shared((size_t)b_rir);
            s->o1 = avs_alloc_shared((size_t)b_rir);
            s->o2 = avs_alloc_shared((size_t)M * 4u * 4u);
            s->b0 = avs_alloc_shared((size_t)b_rir);
            s->b1 = avs_alloc_shared((size_t)b_rir);
            s->b2 = avs_alloc_shared((size_t)M * 4u * 4u);
            s->aux0 = (float *)malloc((size_t)s->n_imgs * 4u * sizeof(float));
            s->ws_stride = (size_t)2u * T * sizeof(float) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_rir);
            s->ref_full_n = (size_t)M * T;
            if (!s->in0 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->aux0 || !s->ws_base || !s->ref_full) {
                snprintf(message, message_size, "out of memory allocating room_rir buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *mp = (float *)s->in0.contents;
            for (uint32_t m = 0u; m < M; m++) {
                mp[3u * m + 0u] = 0.6f + (float)avs_u01(&rng) * 7.8f;
                mp[3u * m + 1u] = 0.6f + (float)avs_u01(&rng) * 5.8f;
                mp[3u * m + 2u] = 0.5f + (float)avs_u01(&rng) * 3.2f;
            }
            st = bm_cpu_acoustics_room_rir_f32(mp, s->ref_full, NULL, NULL, &s->rir_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            avs_build_double_ref_rir(s);

            cands[n_cands++] = AC_VFORCE_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(b_rir * 2ull + (uint64_t)M * 12ull);
            flops = (double)M * ((double)s->n_imgs * (16.0 * 12.0 + 16.0) + (double)T * 32.0);
        } else if (kind == AVS_HOA) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t S = (uint32_t)request->dims[1];
            uint32_t K = (uint32_t)request->dims[2];
            if (K == 0u || K > BM_ACOUSTICS_MAX_HOA_SRCS) {
                snprintf(message, message_size, "ambisonics requires sources in [1,256]");
                avs_release(s);
                return BM_ERR_ARG;
            }
            uint32_t L = 7u, C = 64u, M = 32u;
            uint64_t b_aud = (uint64_t)B * K * S * 4ull;
            uint64_t b_hoa = (uint64_t)B * C * S * 4ull;
            uint64_t b_spk = (uint64_t)B * M * S * 4ull;
            if (b_aud + 3ull * b_hoa + 2ull * b_spk > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ambisonics exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            s->C = C; s->K = K; s->S = S; s->M_spk = M;
            s->hoa_p = bm_acoustics_ambisonics_params_default(B, S, K, L, M);
            s->in0 = avs_alloc_shared((size_t)b_aud);
            s->in1 = avs_alloc_shared((size_t)B * K * 2u * 4u);
            s->in2 = avs_alloc_shared((size_t)B * 3u * 4u);
            s->in3 = avs_alloc_shared((size_t)M * C * 4u);
            s->o0 = avs_alloc_shared((size_t)b_hoa);
            s->o1 = avs_alloc_shared((size_t)b_spk);
            s->b0 = avs_alloc_shared((size_t)b_hoa);
            s->b1 = avs_alloc_shared((size_t)b_spk);
            s->ref_full = (float *)malloc((size_t)b_hoa);
            s->ref_full_n = (size_t)B * C * S;
            s->ws_stride = ((size_t)2u * C * K + (size_t)C * C + (size_t)M * K) * sizeof(float) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->o0 || !s->o1 ||
                !s->b0 || !s->b1 || !s->ref_full || !s->ws_base) {
                snprintf(message, message_size, "out of memory allocating ambisonics buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *aud = (float *)s->in0.contents, *dirs = (float *)s->in1.contents;
            float *eul = (float *)s->in2.contents, *dec = (float *)s->in3.contents;
            for (size_t i = 0u; i < (size_t)B * K * S; i++) aud[i] = (float)(avs_u01(&rng) - 0.5);
            for (size_t i = 0u; i < (size_t)B * K; i++) {
                dirs[2u * i + 0u] = (float)((avs_u01(&rng) * 2.0 - 1.0) * AVS_PI);
                dirs[2u * i + 1u] = (float)((avs_u01(&rng) - 0.5) * AVS_PI * 0.9);
            }
            for (size_t i = 0u; i < (size_t)B * 3u; i++) eul[i] = (float)(avs_u01(&rng) * AVS_TWO_PI);
            for (size_t i = 0u; i < (size_t)M * C; i++) dec[i] = (float)(0.12 * (avs_u01(&rng) - 0.5));

            st = bm_cpu_acoustics_ambisonics_f32(aud, dirs, eul, dec, s->ref_full, NULL, NULL, NULL, &s->hoa_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            avs_build_double_ref_hoa(s);

            if (avs_build_mps_hoa(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_CBLAS_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(b_aud + b_hoa + b_spk);
            flops = (double)B * (2.0 * (double)C * K * S + 2.0 * (double)M * C * S);
        } else if (kind == AVS_PE) {
            uint32_t nz = (uint32_t)request->dims[0];
            uint32_t R = (uint32_t)request->dims[1];
            uint32_t F = (uint32_t)request->dims[2];
            if (nz < 16u || nz > BM_ACOUSTICS_MAX_PE_NZ || (nz & (nz - 1u)) != 0u) {
                snprintf(message, message_size, "underwater_pe requires pow2 Nz in [16,4096]");
                avs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t b_tl = (uint64_t)F * R * nz * 4ull;
            uint64_t b_psi = (uint64_t)F * nz * 8ull;
            if (b_tl * 3ull + b_psi * 8ull > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "underwater_pe exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            s->nz = nz; s->R = R; s->F = F;
            s->pe_p = bm_acoustics_underwater_pe_params_default(nz, R, F, 2.0f, 20.0f, 1500.0f);
            s->in0 = avs_alloc_shared((size_t)F * 4u);
            s->in1 = avs_alloc_shared((size_t)nz * 4u);
            s->in2 = avs_alloc_shared((size_t)b_psi);
            s->o0 = avs_alloc_shared((size_t)b_tl);
            s->o1 = avs_alloc_shared((size_t)b_psi);
            s->b0 = avs_alloc_shared((size_t)b_tl);
            s->b1 = avs_alloc_shared((size_t)b_psi);
            s->aux0 = (float *)calloc(nz, sizeof(float)); // sponge
            s->ref_full = (float *)malloc((size_t)b_psi); // reference psi_out
            s->ref_full_n = (size_t)F * R * nz;
            s->ws_stride = (size_t)10u * nz * sizeof(float) + 64u;
            s->ws_base = malloc((size_t)F * s->ws_stride);
            s->vdsp_1d = vDSP_create_fftsetup(avs_log2_u32(nz), kFFTRadix2);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->aux0 || !s->ref_full || !s->ws_base || !s->vdsp_1d ||
                !avs_fft_plan_init(&s->fp1, nz)) {
                snprintf(message, message_size, "out of memory allocating underwater_pe buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *fr = (float *)s->in0.contents, *cp = (float *)s->in1.contents, *pin = (float *)s->in2.contents;
            for (uint32_t f = 0u; f < F; f++) fr[f] = 40.0f + 15.0f * (float)f;
            double z_axis = 0.4 * (double)nz * s->pe_p.dz;
            for (uint32_t j = 0u; j < nz; j++) {
                double z = ((double)j + 0.5) * s->pe_p.dz;
                double eta = 2.0 * (z - z_axis) / (z_axis + 1.0);
                cp[j] = (float)(1500.0 * (1.0 + 0.00737 * (eta + exp(-eta) - 1.0)));
            }
            if (s->pe_p.sponge_cells > 0u && s->pe_p.sponge_alpha > 0.0f) {
                uint32_t start = nz - s->pe_p.sponge_cells;
                for (uint32_t j = start; j < nz; j++) {
                    double u = (double)(j - start + 1u) / (double)s->pe_p.sponge_cells;
                    double sv = sin(0.5 * AVS_PI * u);
                    s->aux0[j] = (float)((double)s->pe_p.sponge_alpha * sv * sv);
                }
            }
            for (uint32_t f = 0u; f < F; f++) {
                for (uint32_t j = 0u; j < nz; j++) {
                    double z = ((double)j + 0.5) * s->pe_p.dz;
                    double env = exp(-0.5 * ((z - z_axis) / (0.08 * nz * s->pe_p.dz)) *
                                     ((z - z_axis) / (0.08 * nz * s->pe_p.dz)));
                    pin[((size_t)f * nz + j) * 2u + 0u] = (float)env;
                    pin[((size_t)f * nz + j) * 2u + 1u] = 0.0f;
                }
            }
            float *tl_ref_tmp = (float *)malloc((size_t)b_tl);
            if (tl_ref_tmp == NULL) { avs_release(s); return BM_ERR_MEMORY; }
            avs_build_double_ref_pe(s, tl_ref_tmp);
            // Sample 128 illuminated TL points (< 80 dB) for TL verification
            s->chk_idx = (uint32_t *)malloc(128u * sizeof(uint32_t));
            s->ref_chk = (double *)malloc(128u * sizeof(double));
            s->n_chk = 0u;
            size_t tot_tl = (size_t)F * R * nz;
            for (size_t i = 0u; i < tot_tl && s->n_chk < 128u; i += (tot_tl / 1024u + 1u)) {
                if (tl_ref_tmp[i] < 80.0f) {
                    s->chk_idx[s->n_chk] = (uint32_t)i;
                    s->ref_chk[s->n_chk] = (double)tl_ref_tmp[i];
                    s->n_chk++;
                }
            }
            free(tl_ref_tmp);

            if (avs_build_mps_pe(s)) {
                s->has_mps = 1;
                cands[n_cands++] = AC_MPSG_EXL1;
                cands[n_cands++] = AC_MPSG_EXL0;
                cands[n_cands++] = AC_MPSG_L1;
                cands[n_cands++] = AC_MPSG_L0;
            }
            cands[n_cands++] = AC_VDSP_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(b_tl + b_psi * 2ull);
            flops = (double)F * (double)R * (double)nz * (10.0 * log2((double)nz) + 36.0);
        } else {
            // AVS_RAY: Rays x Steps
            uint32_t nr = (uint32_t)request->dims[0];
            uint32_t n_steps = (uint32_t)request->dims[1];
            uint32_t nz = 256u;
            if (n_steps == 0u || n_steps > 65536u) {
                snprintf(message, message_size, "ray_trace requires steps in [1,65536]");
                avs_release(s);
                return BM_ERR_ARG;
            }
            uint64_t b_ri = (uint64_t)nr * 5u * 4ull;
            uint64_t b_eo = (uint64_t)nr * 8u * 4ull;
            if (b_ri + 4ull * b_eo > AVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ray_trace exceeds 6 GiB cap");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            s->ray_p = bm_acoustics_ray_trace_params_default(nr, n_steps, nz, 3u, 20.0f, 15.0f);
            s->in0 = avs_alloc_shared((size_t)nz * 4u);
            s->in1 = avs_alloc_shared((size_t)b_ri);
            s->o0 = avs_alloc_shared((size_t)b_eo);
            s->b0 = avs_alloc_shared((size_t)b_eo);
            s->aux0 = (float *)malloc((4u * (nz - 1u) + 4u * nz) * sizeof(float));
            s->ws_stride = (size_t)2u * ((nr / AVS_CPU_THREADS) + 16u) * sizeof(float) + 64u;
            s->ws_base = malloc(AVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_eo);
            s->ref_full_n = (size_t)nr * 8u;
            if (!s->in0 || !s->in1 || !s->o0 || !s->b0 || !s->aux0 || !s->ws_base || !s->ref_full) {
                snprintf(message, message_size, "out of memory allocating ray_trace buffers");
                avs_release(s);
                return BM_ERR_MEMORY;
            }
            float *ct = (float *)s->in0.contents, *ri = (float *)s->in1.contents;
            for (uint32_t j = 0u; j < nz; j++) {
                double z = (double)j * s->ray_p.dz;
                double eta = 2.0 * (z - 1300.0) / 1300.0;
                ct[j] = (float)(1500.0 * (1.0 + 0.00737 * (eta + exp(-eta) - 1.0)));
            }
            for (uint32_t r = 0u; r < nr; r++) {
                ri[5u * r + 0u] = 0.0f;
                ri[5u * r + 1u] = 0.0f;
                ri[5u * r + 2u] = 1000.0f + (float)(avs_u01(&rng) - 0.5) * 600.0f;
                ri[5u * r + 3u] = (float)((avs_u01(&rng) - 0.5) * 0.40);
                ri[5u * r + 4u] = (float)(avs_u01(&rng) * AVS_TWO_PI);
            }
            st = bm_cpu_acoustics_ray_trace_f32(ct, ri, s->ref_full, NULL, NULL, &s->ray_p, NULL);
            if (st != BM_OK) { avs_release(s); return st; }
            avs_build_double_ref_ray(s);

            cands[n_cands++] = AC_VFORCE_10C;
            cands[n_cands++] = AC_GCD_10C;
            bytes = (double)(b_ri + b_eo + (uint64_t)nz * 4ull);
            flops = (double)nr * (double)n_steps * 120.0;
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = avs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            avs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) avs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = avs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;

        char last_cnote[160] = "none";
        for (int ci = 0; ci < n_cands; ci++) {
            avs_cand c = cands[ci];
            bm_status cs = avs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && avs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         avs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < AVS_TRIAL_WARM_NS) {
                    if (avs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[AVS_TRIAL_SAMPLES];
                for (int r = 0; r < AVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = avs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, AVS_TRIAL_SAMPLES, sizeof(double), avs_cmp_double);
                    med = ts[AVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", avs_cand_name(c), med);
                double sh = avs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", avs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size,
                     "all base candidates failed verification (%s)", last_cnote);
            avs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = avs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { avs_release(s); return st; }
        if (request->corrupt == VS_BASE) avs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = avs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)avs_run_ours_once(s);

        pair->state = s;
        pair->sample = avs_sample;
        pair->release = avs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", avs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
