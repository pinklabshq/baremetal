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
#include <baremetal/timing.h>
#include <baremetal/ts.h>

#define TVS_CPU_THREADS 10u
#define TVS_TRIAL_SAMPLES 3
#define TVS_TRIAL_WARM_NS 15000000ull
#define TVS_SPIN_TIMEOUT_NS 60000000000ull
#define TVS_MAX_CANDS 8
#define TVS_MAX_RAM_BYTES (6ull << 30)
#define TVS_PI 3.14159265358979323846264338327950288
#define TVS_TWO_PI 6.28318530717958647692528676655900577

typedef enum tvs_kind {
    TVS_GPU_MP = 0,
    TVS_HETERO_PELT = 1,
    TVS_HETERO_LS = 2,
    TVS_HETERO_DMD = 3,
    TVS_HETERO_ETS = 4,
    TVS_HETERO_ACF_STL = 5,
} tvs_kind;

typedef enum tvs_cand {
    TC_GCD_10C = 0,
    TC_VDSP_10C = 1,
    TC_VFORCE_10C = 2,
    TC_CBLAS_10C = 3,
    TC_LAPACK_10C = 4,
    TC_MPSG_EX_L1 = 5,
    TC_MPSG_EX_L0 = 6,
    TC_MPSG_L1 = 7,
    TC_MPSG_L0 = 8,
} tvs_cand;

static id<MTLDevice> g_tvs_dev;
static id<MTLCommandQueue> g_tvs_q;
static id<MTLSharedEvent> g_tvs_ev;
static uint64_t g_tvs_sig;

static bm_status tvs_open_metal(char *message, size_t message_size)
{
    if (g_tvs_dev != nil) return BM_OK;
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
    g_tvs_dev = dev;
    g_tvs_q = q;
    g_tvs_ev = ev;
    return BM_OK;
}

// Short candidate names (all <= 10 chars) keep pair->trials[192] untruncated.
static const char *tvs_cand_name(tvs_cand c)
{
    switch (c) {
    case TC_GCD_10C: return "gcd.10c";
    case TC_VDSP_10C: return "vdsp.10c";
    case TC_VFORCE_10C: return "vforce.10c";
    case TC_CBLAS_10C: return "cblas.10c";
    case TC_LAPACK_10C: return "lapack.10c";
    case TC_MPSG_EX_L1: return "exL1.ev";
    case TC_MPSG_EX_L0: return "exL0.ev";
    case TC_MPSG_L1: return "L1.ev";
    case TC_MPSG_L0: return "L0.ev";
    }
    return "unknown";
}

static inline uint64_t tvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double tvs_u01(uint64_t *st)
{
    return (double)(tvs_sm64(st) >> 11) * 0x1.0p-53;
}

static inline double tvs_randn(uint64_t *st)
{
    double u1 = tvs_u01(st);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = tvs_u01(st);
    return sqrt(-2.0 * log(u1)) * cos(TVS_TWO_PI * u2);
}

static int tvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double tvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static uint32_t tvs_next_pow2_log(uint32_t x, uint32_t *pow_out)
{
    uint32_t p = 1u, lg = 0u;
    while (p < x && lg < 30u) { p <<= 1u; lg++; }
    if (pow_out != NULL) *pow_out = p;
    return lg;
}

static id<MTLBuffer> tvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_tvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_ts_buf tvs_buf(id<MTLBuffer> b)
{
    return (bm_ts_buf){(__bridge void *)b, 0u};
}

static inline bm_ts_buf tvs_null_buf(void)
{
    return (bm_ts_buf){NULL, 0u};
}

static bm_status tvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_tvs_sig;
    [mcb encodeSignalEvent:g_tvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_tvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > TVS_SPIN_TIMEOUT_NS) {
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

typedef struct tvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} tvs_mps_bundle;

typedef struct tvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} tvs_mps_args;

static void tvs_mps_bundle_clear(tvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void tvs_mps_args_clear(tvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int tvs_bundle_compile(tvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    tvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_tvs_dev];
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
        tvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        tvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int tvs_args_bind(tvs_mps_args *a, const tvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    tvs_mps_args_clear(a);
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

static void tvs_encode_bundle(MPSCommandBuffer *mcb, const tvs_mps_bundle *b,
                              const tvs_mps_args *a, tvs_cand c)
{
    if (c == TC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == TC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == TC_MPSG_EX_L1) {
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
// Benchmark State Container & Clean Teardown
// ---------------------------------------------------------------------------

typedef struct tvs_state {
    tvs_kind kind;
    tvs_cand base_cand;
    bm_gpu_ts *ctx;

    bm_ts_mp_params mp_p;
    bm_ts_pelt_params pelt_p;
    bm_ts_ls_params ls_p;
    bm_ts_dmd_params dmd_p;
    bm_ts_ets_params ets_p;
    bm_ts_acf_stl_params as_p;

    // Ours buffers
    id<MTLBuffer> in0, in1, in2, in3;
    id<MTLBuffer> out0, out1, out2, out3, out4, out5;

    // Independent Base buffers (disjoint from Ours)
    id<MTLBuffer> b_in0, b_in1, b_in2, b_in3;
    id<MTLBuffer> b_out0, b_out1, b_out2, b_out3, b_out4, b_out5;

    // Pre-allocated zero-malloc CPU scratch for GCD / Accelerate baselines
    void *base_ws;
    size_t base_ws_bytes;
    FFTSetup fft_setup;
    uint32_t fft_log2n;
    uint32_t fft_n;

    // Pre-allocated LAPACK workspace sizing (Case 4 DMD)
    __LAPACK_int lap_lwork_svd;
    __LAPACK_int lap_lwork_eig;
    size_t lap_thr_bytes;

    // MPSGraph state (Case 1 chunked Matrix Profile / Case 3 Lomb-Scargle)
    int has_mps;
    uint32_t mps_chunk;
    uint32_t mps_nchunks;
    tvs_mps_bundle mps_b0;
    tvs_mps_args mps_a0;
    tvs_mps_bundle mps_b1;
    tvs_mps_args *mps_chunks;
    id<MTLBuffer> mps_idx_buf;
    id<MTLBuffer> mps_z_buf;
    NSArray<id<MTLBuffer>> *mps_row_bufs;
    NSArray<id<MTLBuffer>> *mps_cdist_bufs;
    NSArray<id<MTLBuffer>> *mps_cidx_bufs;
} tvs_state;

static void tvs_state_free(void *v)
{
    tvs_state *st = (tvs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_ts_free(st->ctx);
        if (st->fft_setup != NULL) vDSP_destroy_fftsetup(st->fft_setup);
        free(st->base_ws);
        if (st->mps_chunks != NULL) {
            for (uint32_t i = 0u; i < st->mps_nchunks; i++) {
                tvs_mps_args_clear(&st->mps_chunks[i]);
            }
            free(st->mps_chunks);
        }
        tvs_mps_args_clear(&st->mps_a0);
        tvs_mps_bundle_clear(&st->mps_b0);
        tvs_mps_bundle_clear(&st->mps_b1);
        st->mps_idx_buf = nil;
        st->mps_z_buf = nil;
        st->mps_row_bufs = nil;
        st->mps_cdist_bufs = nil;
        st->mps_cidx_bufs = nil;
        st->in0 = nil; st->in1 = nil; st->in2 = nil; st->in3 = nil;
        st->out0 = nil; st->out1 = nil; st->out2 = nil;
        st->out3 = nil; st->out4 = nil; st->out5 = nil;
        st->b_in0 = nil; st->b_in1 = nil; st->b_in2 = nil; st->b_in3 = nil;
        st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil;
        st->b_out3 = nil; st->b_out4 = nil; st->b_out5 = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: Exact Z-Normalized Matrix Profile (vDSP FFT + GCD / MPSGraph)
// ---------------------------------------------------------------------------

static void tvs_mp_base_series(const float *x, uint32_t n, uint32_t m,
                               uint32_t excl, int use_vdsp, FFTSetup fft_setup,
                               uint32_t fft_log2n, uint32_t fft_n,
                               uint8_t *ws, float *prof_out, uint32_t *idx_out)
{
    const uint32_t L = n - m + 1u;
    const uint32_t nthr = TVS_CPU_THREADS;
    uint8_t *cur = ws;
    double *mu = (double *)cur; cur += (size_t)L * sizeof(double);
    double *invn = (double *)cur; cur += (size_t)L * sizeof(double);
    double *df = (double *)cur; cur += (size_t)L * sizeof(double);
    double *dg = (double *)cur; cur += (size_t)L * sizeof(double);
    uint8_t *flat = cur; cur += ((size_t)L + 7u) & ~(size_t)7u;
    double *qt0 = (double *)cur; cur += (size_t)L * sizeof(double);
    float *t_bc = (float *)cur; cur += (size_t)nthr * L * sizeof(float);
    uint32_t *t_bi = (uint32_t *)cur; cur += (size_t)nthr * L * sizeof(uint32_t);
    float *xr = (float *)cur; cur += (size_t)(fft_n / 2u) * sizeof(float);
    float *xi = (float *)cur; cur += (size_t)(fft_n / 2u) * sizeof(float);
    float *qr = (float *)cur; cur += (size_t)(fft_n / 2u) * sizeof(float);
    float *qi = (float *)cur; cur += (size_t)(fft_n / 2u) * sizeof(float);
    float *tmp_a = (float *)cur; cur += (size_t)fft_n * sizeof(float);
    float *tmp_b = (float *)cur;

    // Subsequence means, norms, and SCAMP incremental factors
    double sum = 0.0;
    for (uint32_t k = 0u; k < m; k++) sum += (double)x[k];
    for (uint32_t i = 0u; i < L; i++) {
        if (i > 0u) sum += (double)x[i + m - 1u] - (double)x[i - 1u];
        mu[i] = sum / (double)m;
    }
    dispatch_apply((size_t)nthr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t i0 = (uint32_t)((size_t)L * tid / nthr);
                       uint32_t i1 = (uint32_t)((size_t)L * (tid + 1u) / nthr);
                       for (uint32_t i = i0; i < i1; i++) {
                           double mi = mu[i], ss = 0.0;
                           for (uint32_t k = 0u; k < m; k++) {
                               double d = (double)x[i + k] - mi;
                               ss += d * d;
                           }
                           double sig = sqrt(ss / (double)m);
                           if (ss <= 0.0 || sig <= 1e-7 * fabs(mi)) {
                               flat[i] = 1u;
                               invn[i] = 0.0;
                           } else {
                               flat[i] = 0u;
                               invn[i] = 1.0 / sqrt(ss);
                           }
                           if (i + 1u < L) {
                               df[i] = 0.5 * ((double)x[i + m] - (double)x[i]);
                               dg[i] = ((double)x[i + m] - mu[i + 1u]) +
                                       ((double)x[i] - mi);
                           } else {
                               df[i] = 0.0;
                               dg[i] = 0.0;
                           }
                       }
                   });

    // First-row sliding dot product QT_0[j] = sum_k x[k] * x[j + k]
    if (use_vdsp && fft_setup != NULL) {
        memset(tmp_a, 0, (size_t)fft_n * sizeof(float));
        memset(tmp_b, 0, (size_t)fft_n * sizeof(float));
        memcpy(tmp_a, x, (size_t)n * sizeof(float));
        for (uint32_t k = 0u; k < m; k++) tmp_b[k] = x[m - 1u - k];
        DSPSplitComplex A = {xr, xi};
        DSPSplitComplex Q = {qr, qi};
        vDSP_ctoz((const DSPComplex *)tmp_a, 2, &A, 1, fft_n / 2u);
        vDSP_ctoz((const DSPComplex *)tmp_b, 2, &Q, 1, fft_n / 2u);
        vDSP_fft_zrip(fft_setup, &A, 1, fft_log2n, kFFTDirection_Forward);
        vDSP_fft_zrip(fft_setup, &Q, 1, fft_log2n, kFFTDirection_Forward);
        // Packed real-FFT pointwise multiply (DC in real[0], Nyquist in imag[0])
        float dc = A.realp[0] * Q.realp[0];
        float ny = A.imagp[0] * Q.imagp[0];
        A.realp[0] = 0.0f; A.imagp[0] = 0.0f;
        Q.realp[0] = 0.0f; Q.imagp[0] = 0.0f;
        vDSP_zvmul(&A, 1, &Q, 1, &A, 1, fft_n / 2u, 1);
        A.realp[0] = dc;
        A.imagp[0] = ny;
        vDSP_fft_zrip(fft_setup, &A, 1, fft_log2n, kFFTDirection_Inverse);
        vDSP_ztoc(&A, 1, (DSPComplex *)tmp_a, 2, fft_n / 2u);
        const double sc = 0.25 / (double)fft_n;
        for (uint32_t j = 0u; j < L; j++) {
            qt0[j] = (double)tmp_a[j + m - 1u] * sc;
        }
    } else {
        dispatch_apply((size_t)nthr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           uint32_t j0 = (uint32_t)((size_t)L * tid / nthr);
                           uint32_t j1 = (uint32_t)((size_t)L * (tid + 1u) / nthr);
                           for (uint32_t j = j0; j < j1; j++) {
                               double s = 0.0;
                               for (uint32_t k = 0u; k < m; k++) {
                                   s += (double)x[k] * (double)x[j + k];
                               }
                               qt0[j] = s;
                           }
                       });
    }

    // 10-core GCD diagonal STOMP / SCAMP across diagonals d in [excl+1, L-1]
    const uint32_t d_start = excl + 1u;
    dispatch_apply((size_t)nthr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       float *bc = t_bc + tid * (size_t)L;
                       uint32_t *bi = t_bi + tid * (size_t)L;
                       for (uint32_t i = 0u; i < L; i++) {
                           bc[i] = -2.0f;
                           bi[i] = UINT32_MAX;
                       }
                       for (uint32_t d = d_start + (uint32_t)tid; d < L; d += nthr) {
                           double cov = qt0[d] - (double)m * mu[0] * mu[d];
                           const uint32_t lim = L - d;
                           for (uint32_t i = 0u; i < lim; i++) {
                               uint32_t j = i + d;
                               float c;
                               if (flat[i] || flat[j]) {
                                   c = (flat[i] && flat[j]) ? 1.0f : 0.5f;
                               } else {
                                   double cd = cov * invn[i] * invn[j];
                                   if (cd > 1.0) cd = 1.0;
                                   if (cd < -1.0) cd = -1.0;
                                   c = (float)cd;
                               }
                               if (c > bc[i] || (c == bc[i] && j < bi[i])) {
                                   bc[i] = c; bi[i] = j;
                               }
                               if (c > bc[j] || (c == bc[j] && i < bi[j])) {
                                   bc[j] = c; bi[j] = i;
                               }
                               cov += df[i] * dg[j] + dg[i] * df[j];
                           }
                       }
                   });

    // Merge 10 per-thread best arrays + Stage-2 exact Z-normalized Euclidean distance
    const float max_d = 2.0f * sqrtf((float)m);
    const double sm = sqrt((double)m);
    dispatch_apply((size_t)nthr, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t i0 = (uint32_t)((size_t)L * tid / nthr);
                       uint32_t i1 = (uint32_t)((size_t)L * (tid + 1u) / nthr);
                       for (uint32_t i = i0; i < i1; i++) {
                           float bc = -2.0f;
                           uint32_t bi = UINT32_MAX;
                           for (uint32_t t = 0u; t < nthr; t++) {
                               float c = t_bc[(size_t)t * L + i];
                               uint32_t ii = t_bi[(size_t)t * L + i];
                               if (ii != UINT32_MAX &&
                                   (c > bc || (c == bc && ii < bi))) {
                                   bc = c; bi = ii;
                               }
                           }
                           idx_out[i] = bi;
                           if (bi >= L) {
                               prof_out[i] = max_d;
                           } else if (flat[i] && flat[bi]) {
                               prof_out[i] = 0.0f;
                           } else if (flat[i] || flat[bi]) {
                               prof_out[i] = (float)sm;
                           } else {
                               double acc = 0.0;
                               double mi = mu[i], mj = mu[bi];
                               double ki = invn[i] * sm, kj = invn[bi] * sm;
                               for (uint32_t k = 0u; k < m; k++) {
                                   double d = ((double)x[i + k] - mi) * ki -
                                              ((double)x[bi + k] - mj) * kj;
                                   acc += d * d;
                               }
                               prof_out[i] = (float)sqrt(acc > 0.0 ? acc : 0.0);
                           }
                       }
                   });
}

static bm_status tvs_run_base_mp(tvs_state *st, tvs_cand c)
{
    const uint32_t B = st->mp_p.batch, N = st->mp_p.len_a, m = st->mp_p.window;
    const uint32_t L = N - m + 1u;
    const uint32_t excl = st->mp_p.excl_zone > 0u ? st->mp_p.excl_zone : (m / 4u);
    const float *x = (const float *)st->b_in0.contents;
    float *po = (float *)st->b_out0.contents;
    uint32_t *io = (uint32_t *)st->b_out1.contents;

    if (c == TC_MPSG_EX_L1 || c == TC_MPSG_EX_L0 ||
        c == TC_MPSG_L1 || c == TC_MPSG_L0) {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_tvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        tvs_encode_bundle(mcb, &st->mps_b0, &st->mps_a0, c);
        for (uint32_t ci = 0u; ci < st->mps_nchunks; ci++) {
            tvs_encode_bundle(mcb, &st->mps_b1, &st->mps_chunks[ci], c);
        }
        bm_status ms = tvs_wait_mps_cb(mcb);
        if (ms != BM_OK) return ms;
        const uint32_t C = st->mps_chunk;
        for (uint32_t ci = 0u; ci < st->mps_nchunks; ci++) {
            uint32_t r0 = ci * C;
            uint32_t cnt = (r0 + C <= L) ? C : (L - r0);
            memcpy(po + r0, st->mps_cdist_bufs[ci].contents, (size_t)cnt * 4u);
            memcpy(io + r0, st->mps_cidx_bufs[ci].contents, (size_t)cnt * 4u);
        }
        return BM_OK;
    }

    const int use_vdsp = (c == TC_VDSP_10C);
    for (uint32_t b = 0u; b < B; b++) {
        tvs_mp_base_series(x + (size_t)b * N, N, m, excl, use_vdsp,
                           st->fft_setup, st->fft_log2n, st->fft_n,
                           (uint8_t *)st->base_ws,
                           po + (size_t)b * L, io + (size_t)b * L);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Batched Exact Delayed-Prune PELT (10-core GCD / vForce)
// ---------------------------------------------------------------------------

static bm_status tvs_run_base_pelt(tvs_state *st, tvs_cand c)
{
    const uint32_t B = st->pelt_p.batch, N = st->pelt_p.len;
    const bm_ts_pelt_cost model = st->pelt_p.cost;
    const uint32_t min_seg = st->pelt_p.min_seg_len;
    const uint32_t max_cps = st->pelt_p.max_cps;
    const double beta = (double)st->pelt_p.penalty;
    const double vfloor = st->pelt_p.var_floor > 0.0f
                              ? (double)st->pelt_p.var_floor
                              : 1e-6;
    const int use_vf = (c == TC_VFORCE_10C);
    const float *series = (const float *)st->b_in0.contents;
    uint32_t *cp_out = (uint32_t *)st->b_out0.contents;
    uint32_t *ncp_out = (uint32_t *)st->b_out1.contents;
    float *cost_out = (float *)st->b_out2.contents;
    const size_t thr_stride = st->base_ws_bytes / TVS_CPU_THREADS;
    uint8_t *ws_all = (uint8_t *)st->base_ws;

    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint8_t *cur = ws_all + tid * thr_stride;
                       double *pfx1 = (double *)cur; cur += (size_t)(N + 1u) * sizeof(double);
                       double *pfx2 = (double *)cur; cur += (size_t)(N + 1u) * sizeof(double);
                       double *F = (double *)cur; cur += (size_t)(N + 1u) * sizeof(double);
                       double *cval = (double *)cur; cur += (size_t)(N + 1u) * sizeof(double);
                       uint32_t *prev = (uint32_t *)cur; cur += (size_t)(N + 1u) * sizeof(uint32_t);
                       uint32_t *act = (uint32_t *)cur; cur += (size_t)(N + 1u) * sizeof(uint32_t);
                       uint32_t *kill = (uint32_t *)cur; cur += (size_t)(N + 1u) * sizeof(uint32_t);
                       float *vf_in = (float *)cur; cur += (size_t)(N + 1u) * sizeof(float);
                       float *vf_out = (float *)cur;

                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           const float *y = series + (size_t)b * N;
                           double shift = 0.0;
                           if (model != BM_TS_PELT_POISSON) {
                               for (uint32_t i = 0u; i < N; i++) shift += (double)y[i];
                               shift /= (double)N;
                           }
                           pfx1[0] = 0.0;
                           pfx2[0] = 0.0;
                           for (uint32_t i = 0u; i < N; i++) {
                               double d = (double)y[i] - shift;
                               pfx1[i + 1u] = pfx1[i] + d;
                               pfx2[i + 1u] = pfx2[i] + d * d;
                           }
                           F[0] = -beta;
                           prev[0] = 0u;
                           for (uint32_t t = 1u; t < min_seg; t++) {
                               F[t] = DBL_MAX; prev[t] = 0u;
                           }
                           uint32_t n_act = 1u;
                           act[0] = 0u;
                           kill[0] = N + 2u;

                           for (uint32_t t = min_seg; t <= N; t++) {
                               if (t >= 2u * min_seg) {
                                   uint32_t sn = t - min_seg;
                                   if (F[sn] < 0.5 * DBL_MAX) {
                                       act[n_act] = sn;
                                       kill[n_act] = N + 2u;
                                       n_act++;
                                   }
                               }
                               const double p1t = pfx1[t], p2t = pfx2[t];
                               double best_v = DBL_MAX;
                               uint32_t best_s = 0u;
                               if (use_vf && model == BM_TS_PELT_GAUSSIAN) {
                                   for (uint32_t k = 0u; k < n_act; k++) {
                                       uint32_t s = act[k];
                                       double s1 = p1t - pfx1[s], s2 = p2t - pfx2[s];
                                       double dn = (double)(t - s);
                                       double sse = s2 - (s1 * s1) / dn;
                                       if (sse < 0.0) sse = 0.0;
                                       vf_in[k] = (float)(sse / dn + vfloor);
                                   }
                                   int cnt = (int)n_act;
                                   vvlogf(vf_out, vf_in, &cnt);
                                   for (uint32_t k = 0u; k < n_act; k++) {
                                       uint32_t s = act[k];
                                       double v = F[s] + (double)(t - s) * (double)vf_out[k];
                                       cval[k] = v;
                                       if (v < best_v || (v == best_v && s < best_s)) {
                                           best_v = v; best_s = s;
                                       }
                                   }
                               } else {
                                   for (uint32_t k = 0u; k < n_act; k++) {
                                       uint32_t s = act[k];
                                       double s1 = p1t - pfx1[s], s2 = p2t - pfx2[s];
                                       double dn = (double)(t - s);
                                       double sc = 0.0;
                                       if (model == BM_TS_PELT_L2) {
                                           sc = s2 - (s1 * s1) / dn;
                                           if (sc < 0.0) sc = 0.0;
                                       } else if (model == BM_TS_PELT_GAUSSIAN) {
                                           double sse = s2 - (s1 * s1) / dn;
                                           if (sse < 0.0) sse = 0.0;
                                           sc = dn * log(sse / dn + vfloor);
                                       } else if (s1 > 0.0) {
                                           sc = 2.0 * s1 * (1.0 - log(s1 / dn));
                                       }
                                       double v = F[s] + sc;
                                       cval[k] = v;
                                       if (v < best_v || (v == best_v && s < best_s)) {
                                           best_v = v; best_s = s;
                                       }
                                   }
                               }
                               F[t] = best_v + beta;
                               prev[t] = best_s;
                               uint32_t w = 0u;
                               const uint32_t kt_new = t + min_seg;
                               for (uint32_t k = 0u; k < n_act; k++) {
                                   uint32_t kt = kill[k];
                                   if (cval[k] > F[t] && kt_new < kt) kt = kt_new;
                                   if (t + 1u < kt) {
                                       act[w] = act[k];
                                       kill[w] = kt;
                                       w++;
                                   }
                               }
                               n_act = w;
                           }

                           uint32_t cnt = 0u;
                           uint32_t cur_i = prev[N];
                           while (cur_i > 0u && cur_i < N) {
                               act[cnt++] = cur_i;
                               cur_i = prev[cur_i];
                           }
                           ncp_out[b] = cnt;
                           cost_out[b] = (float)F[N];
                           uint32_t *dst = cp_out + (size_t)b * max_cps;
                           uint32_t keep = cnt < max_cps ? cnt : max_cps;
                           for (uint32_t k = 0u; k < keep; k++) {
                               dst[k] = act[cnt - 1u - k];
                           }
                       }
                   });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Generalized Lomb-Scargle (MPSGraph / vForce+cblas / GCD)
// ---------------------------------------------------------------------------

static double tvs_ls_baluev(double pmax, double fmax, double var_t,
                            uint32_t n, bm_ts_ls_norm norm)
{
    if (!(pmax > 0.0) || !(fmax > 0.0) || !(var_t > 0.0)) return 1.0;
    if (pmax >= 1.0) return 0.0;
    double nk = (norm == BM_TS_LS_GENERALIZED) ? (double)(n - 3u) : (double)(n - 2u);
    if (nk <= 1.0) return 1.0;
    double w_eff = fmax * sqrt(4.0 * TVS_PI * var_t);
    double log_1mp = log1p(-pmax);
    double p_single = exp(0.5 * nk * log_1mp);
    double log_gam = lgamma(0.5 * nk) - lgamma(0.5 * (nk - 1.0));
    double log_tau = log(w_eff) + log_gam + 0.5 * log(pmax) +
                     0.5 * (nk - 1.0) * log_1mp;
    double tau = (log_tau < -700.0) ? 0.0 : exp(log_tau);
    double expo = (p_single >= 1.0) ? -1000.0 : (log1p(-p_single) - tau);
    double fap = (expo < -700.0) ? 1.0 : -expm1(expo);
    if (!isfinite(fap) || fap < 0.0) fap = 0.0;
    if (fap > 1.0) fap = 1.0;
    return fap;
}

static inline float tvs_ls_power(float C, float S, float YC, float YS,
                                 float CC, float CS, bm_ts_ls_norm norm)
{
    float SS = 1.0f - CC;
    float hCC = CC, hSS = SS, hCS = CS;
    if (norm == BM_TS_LS_GENERALIZED) {
        hCC -= C * C;
        hSS -= S * S;
        hCS -= C * S;
    }
    float th = 0.5f * atan2f(2.0f * hCS, hCC - hSS);
    float ct = cosf(th), st = sinf(th);
    float lam1 = ct * ct * hCC + 2.0f * ct * st * hCS + st * st * hSS;
    float lam2 = st * st * hCC - 2.0f * ct * st * hCS + ct * ct * hSS;
    float u1 = ct * YC + st * YS;
    float u2 = -st * YC + ct * YS;
    float p = 0.0f;
    if (lam1 > 1e-7f) p += (u1 * u1) / lam1;
    if (lam2 > 1e-7f) p += (u2 * u2) / lam2;
    if (!isfinite(p) || p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;
    return p;
}

static bm_status tvs_run_base_ls(tvs_state *st, tvs_cand c)
{
    const uint32_t B = st->ls_p.batch, N = st->ls_p.len, F = st->ls_p.n_freqs;
    const bm_ts_ls_norm norm = st->ls_p.norm;
    const float *times = (const float *)st->b_in0.contents;
    const float *values = (const float *)st->b_in1.contents;
    const float *freqs = (const float *)st->b_in2.contents;
    float *po = (float *)st->b_out0.contents;
    float *pf = (float *)st->b_out1.contents;
    float *pp = (float *)st->b_out2.contents;
    float *fap = (float *)st->b_out3.contents;

    if (c == TC_MPSG_EX_L1 || c == TC_MPSG_EX_L0 ||
        c == TC_MPSG_L1 || c == TC_MPSG_L0) {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_tvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        tvs_encode_bundle(mcb, &st->mps_b0, &st->mps_a0, c);
        bm_status ms = tvs_wait_mps_cb(mcb);
        if (ms != BM_OK) return ms;
        // Peak freq/power & Baluev FAP from GPU power spectrum
        double tmean = 0.0;
        for (uint32_t i = 0u; i < N; i++) tmean += (double)times[i];
        tmean /= (double)N;
        double var_t = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            double d = (double)times[i] - tmean;
            var_t += d * d;
        }
        var_t /= (double)N;
        double wmax = 0.0;
        for (uint32_t k = 0u; k < F; k++) {
            double a = fabs((double)freqs[k]);
            if (a > wmax) wmax = a;
        }
        double fmax = wmax / TVS_TWO_PI;
        for (uint32_t b = 0u; b < B; b++) {
            const float *pb = po + (size_t)b * F;
            float bp = -1.0f;
            uint32_t bk = 0u;
            for (uint32_t k = 0u; k < F; k++) {
                if (pb[k] > bp) { bp = pb[k]; bk = k; }
            }
            pf[b] = freqs[bk];
            pp[b] = bp;
            fap[b] = (float)tvs_ls_baluev((double)bp, fmax, var_t, N, norm);
        }
        return BM_OK;
    }

    // Center shared timestamps once
    uint8_t *cur = (uint8_t *)st->base_ws;
    float *ts = (float *)cur; cur += (size_t)N * sizeof(float);
    float *yn = (float *)cur; cur += (size_t)B * N * sizeof(float);
    float *Cmat = (float *)cur; cur += (size_t)F * N * sizeof(float);
    float *Smat = (float *)cur; cur += (size_t)F * N * sizeof(float);
    float *YCmat = (float *)cur; cur += (size_t)B * F * sizeof(float);
    float *YSmat = (float *)cur; cur += (size_t)B * F * sizeof(float);
    float *Cbar = (float *)cur; cur += (size_t)F * sizeof(float);
    float *Sbar = (float *)cur; cur += (size_t)F * sizeof(float);
    float *CCbar = (float *)cur; cur += (size_t)F * sizeof(float);
    float *CSbar = (float *)cur; cur += (size_t)F * sizeof(float);
    uint8_t *is_flat = cur;

    double tmean = 0.0;
    for (uint32_t i = 0u; i < N; i++) tmean += (double)times[i];
    tmean /= (double)N;
    double var_t = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double d = (double)times[i] - tmean;
        ts[i] = (float)d;
        var_t += d * d;
    }
    var_t /= (double)N;
    double wmax = 0.0;
    for (uint32_t k = 0u; k < F; k++) {
        double a = fabs((double)freqs[k]);
        if (a > wmax) wmax = a;
    }
    const double fmax = wmax / TVS_TWO_PI;
    const float inv_n = 1.0f / (float)N;

    // Normalize Y [B, N] across 10 cores
    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           const float *yb = values + (size_t)b * N;
                           float *yd = yn + (size_t)b * N;
                           double ym = 0.0;
                           for (uint32_t i = 0u; i < N; i++) ym += (double)yb[i];
                           ym /= (double)N;
                           double yy = 0.0;
                           for (uint32_t i = 0u; i < N; i++) {
                               double d = (double)yb[i] - ym;
                               yy += d * d;
                           }
                           double sig = sqrt(yy / (double)N);
                           if (!(sig > 0.0) || sig <= 1e-7 * fabs(ym)) {
                               is_flat[b] = 1u;
                               memset(yd, 0, (size_t)N * sizeof(float));
                           } else {
                               is_flat[b] = 0u;
                               float sc = (float)(1.0 / (sig * (double)N));
                               for (uint32_t i = 0u; i < N; i++) {
                                   yd[i] = (float)((double)yb[i] - ym) * sc;
                               }
                           }
                       }
                   });

    if (c == TC_CBLAS_10C) {
        // Compute Cmat, Smat [F, N] and Cbar, Sbar, CCbar, CSbar [F] via vForce + 10c GCD
        dispatch_apply((size_t)TVS_CPU_THREADS,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           uint32_t f0 = (uint32_t)((size_t)F * tid / TVS_CPU_THREADS);
                           uint32_t f1 = (uint32_t)((size_t)F * (tid + 1u) / TVS_CPU_THREADS);
                           int ni = (int)N;
                           for (uint32_t k = f0; k < f1; k++) {
                               float om = freqs[k];
                               float *cr = Cmat + (size_t)k * N;
                               float *sr = Smat + (size_t)k * N;
                               vDSP_vsmul(ts, 1, &om, sr, 1, N);
                               vvsincosf(sr, cr, sr, &ni);
                               float cs = 0.0f, ss = 0.0f, cc = 0.0f, cs2 = 0.0f;
                               vDSP_sve(cr, 1, &cs, N);
                               vDSP_sve(sr, 1, &ss, N);
                               vDSP_dotpr(cr, 1, cr, 1, &cc, N);
                               vDSP_dotpr(cr, 1, sr, 1, &cs2, N);
                               Cbar[k] = cs * inv_n;
                               Sbar[k] = ss * inv_n;
                               CCbar[k] = cc * inv_n;
                               CSbar[k] = cs2 * inv_n;
                           }
                       });
        // Y [B, N] * Cmat^T [N, F] -> YCmat [B, F], Y [B, N] * Smat^T [N, F] -> YSmat [B, F]
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)B, (int)F, (int)N, 1.0f, yn, (int)N,
                    Cmat, (int)N, 0.0f, YCmat, (int)F);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)B, (int)F, (int)N, 1.0f, yn, (int)N,
                    Smat, (int)N, 0.0f, YSmat, (int)F);
        dispatch_apply((size_t)TVS_CPU_THREADS,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                               float *pb = po + (size_t)b * F;
                               if (is_flat[b]) {
                                   memset(pb, 0, (size_t)F * sizeof(float));
                                   pf[b] = freqs[0]; pp[b] = 0.0f; fap[b] = 1.0f;
                                   continue;
                               }
                               const float *ycb = YCmat + (size_t)b * F;
                               const float *ysb = YSmat + (size_t)b * F;
                               float bp = -1.0f;
                               uint32_t bk = 0u;
                               for (uint32_t k = 0u; k < F; k++) {
                                   float p = tvs_ls_power(Cbar[k], Sbar[k],
                                                          ycb[k], ysb[k],
                                                          CCbar[k], CSbar[k], norm);
                                   pb[k] = p;
                                   if (p > bp) { bp = p; bk = k; }
                               }
                               pf[b] = freqs[bk];
                               pp[b] = bp;
                               fap[b] = (float)tvs_ls_baluev((double)bp, fmax, var_t, N, norm);
                           }
                       });
        return BM_OK;
    }

    // TC_VFORCE_10C or TC_GCD_10C: compute Cmat, Smat once, then 10c dot products
    const int use_vf = (c == TC_VFORCE_10C);
    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint32_t f0 = (uint32_t)((size_t)F * tid / TVS_CPU_THREADS);
                       uint32_t f1 = (uint32_t)((size_t)F * (tid + 1u) / TVS_CPU_THREADS);
                       int ni = (int)N;
                       for (uint32_t k = f0; k < f1; k++) {
                           float om = freqs[k];
                           float *cr = Cmat + (size_t)k * N;
                           float *sr = Smat + (size_t)k * N;
                           if (use_vf) {
                               for (uint32_t i = 0u; i < N; i++) sr[i] = om * ts[i];
                               vvsincosf(sr, cr, sr, &ni);
                           } else {
                               for (uint32_t i = 0u; i < N; i++) {
                                   float ph = om * ts[i];
                                   sr[i] = sinf(ph);
                                   cr[i] = cosf(ph);
                               }
                           }
                           float cs = 0.0f, ss = 0.0f, cc = 0.0f, cs2 = 0.0f;
                           for (uint32_t i = 0u; i < N; i++) {
                               float cv = cr[i], sv = sr[i];
                               cs += cv; ss += sv; cc += cv * cv; cs2 += cv * sv;
                           }
                           Cbar[k] = cs * inv_n;
                           Sbar[k] = ss * inv_n;
                           CCbar[k] = cc * inv_n;
                           CSbar[k] = cs2 * inv_n;
                       }
                   });
    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           float *pb = po + (size_t)b * F;
                           if (is_flat[b]) {
                               memset(pb, 0, (size_t)F * sizeof(float));
                               pf[b] = freqs[0]; pp[b] = 0.0f; fap[b] = 1.0f;
                               continue;
                           }
                           const float *yb = yn + (size_t)b * N;
                           float bp = -1.0f;
                           uint32_t bk = 0u;
                           for (uint32_t k = 0u; k < F; k++) {
                               const float *cr = Cmat + (size_t)k * N;
                               const float *sr = Smat + (size_t)k * N;
                               float yc = 0.0f, ys = 0.0f;
                               for (uint32_t i = 0u; i < N; i++) {
                                   yc += yb[i] * cr[i];
                                   ys += yb[i] * sr[i];
                               }
                               float p = tvs_ls_power(Cbar[k], Sbar[k], yc, ys,
                                                      CCbar[k], CSbar[k], norm);
                               pb[k] = p;
                               if (p > bp) { bp = p; bk = k; }
                           }
                           pf[b] = freqs[bk];
                           pp[b] = bp;
                           fap[b] = (float)tvs_ls_baluev((double)bp, fmax, var_t, N, norm);
                       }
                   });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: Batched Exact DMD (Accelerate $NEWLAPACK + GCD / Pure GCD)
// ---------------------------------------------------------------------------

static void tvs_sort_eigs_f32(float *er, float *ei, float *rr, float *ri,
                              uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            double ma = (double)er[j] * er[j] + (double)ei[j] * ei[j];
            double mb = (double)er[best] * er[best] + (double)ei[best] * ei[best];
            int better = 0;
            if (ma > mb + 1e-10 * (ma + mb + 1.0)) better = 1;
            else if (fabs(ma - mb) <= 1e-10 * (ma + mb + 1.0)) {
                if (er[j] > er[best] + 1e-6f) better = 1;
                else if (fabsf(er[j] - er[best]) <= 1e-6f && ei[j] > ei[best]) better = 1;
            }
            if (better) best = j;
        }
        if (best != i) {
            float t;
            t = er[i]; er[i] = er[best]; er[best] = t;
            t = ei[i]; ei[i] = ei[best]; ei[best] = t;
            if (rr != NULL) { t = rr[i]; rr[i] = rr[best]; rr[best] = t; }
            if (ri != NULL) { t = ri[i]; ri[i] = ri[best]; ri[best] = t; }
        }
    }
}

static void tvs_dmd_jacobi_svd_d(double *U_col, uint32_t m, uint32_t n,
                                 double *S_out, double *V_col)
{
    // U_col: m x n column-major (col j at U_col + j*m)
    // V_col: n x n column-major
    for (uint32_t j = 0u; j < n; j++) {
        double *vj = V_col + (size_t)j * n;
        for (uint32_t i = 0u; i < n; i++) vj[i] = (i == j) ? 1.0 : 0.0;
    }
    for (uint32_t sw = 0u; sw < 28u; sw++) {
        int rotated = 0;
        for (uint32_t p = 0u; p < n; p++) {
            double *up = U_col + (size_t)p * m;
            double *vp = V_col + (size_t)p * n;
            for (uint32_t q = p + 1u; q < n; q++) {
                double *uq = U_col + (size_t)q * m;
                double *vq = V_col + (size_t)q * n;
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    double a = up[i], b = uq[i];
                    app += a * a; aqq += b * b; apq += a * b;
                }
                if (fabs(apq) <= 1e-13 * sqrt(app * aqq)) continue;
                rotated = 1;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double cs = 1.0 / sqrt(1.0 + t * t);
                double sn = t * cs;
                for (uint32_t i = 0u; i < m; i++) {
                    double a = up[i], b = uq[i];
                    up[i] = cs * a - sn * b;
                    uq[i] = sn * a + cs * b;
                }
                for (uint32_t i = 0u; i < n; i++) {
                    double a = vp[i], b = vq[i];
                    vp[i] = cs * a - sn * b;
                    vq[i] = sn * a + cs * b;
                }
            }
        }
        if (!rotated) break;
    }
    for (uint32_t j = 0u; j < n; j++) {
        double *uj = U_col + (size_t)j * m;
        double n2 = 0.0;
        for (uint32_t i = 0u; i < m; i++) n2 += uj[i] * uj[i];
        double s = sqrt(n2);
        S_out[j] = s;
        if (s > 1e-30) {
            double inv = 1.0 / s;
            for (uint32_t i = 0u; i < m; i++) uj[i] *= inv;
        }
    }
    // Sort singular values descending
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (S_out[j] > S_out[best]) best = j;
        }
        if (best != i) {
            double ts = S_out[i]; S_out[i] = S_out[best]; S_out[best] = ts;
            double *ui = U_col + (size_t)i * m, *ub = U_col + (size_t)best * m;
            for (uint32_t k = 0u; k < m; k++) { double t = ui[k]; ui[k] = ub[k]; ub[k] = t; }
            double *vi = V_col + (size_t)i * n, *vb = V_col + (size_t)best * n;
            for (uint32_t k = 0u; k < n; k++) { double t = vi[k]; vi[k] = vb[k]; vb[k] = t; }
        }
    }
}

static void tvs_dmd_francis_eigs_d(double *H, uint32_t n, double *wr, double *wi)
{
    // Householder reduction to upper Hessenberg (row-major H[i*n + j])
    for (uint32_t k = 0u; k + 2u < n; k++) {
        double scale = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            double a = fabs(H[(size_t)i * n + k]);
            if (a > scale) scale = a;
        }
        if (!(scale > 1e-30)) continue;
        double s2 = 0.0;
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = H[(size_t)i * n + k] / scale;
            H[(size_t)i * n + k] = v;
            s2 += v * v;
        }
        double x0 = H[(size_t)(k + 1u) * n + k];
        double sn = (x0 >= 0.0) ? sqrt(s2) : -sqrt(s2);
        double v0 = x0 + sn;
        H[(size_t)(k + 1u) * n + k] = v0;
        double beta = 2.0 / (s2 - x0 * x0 + v0 * v0);
        for (uint32_t j = k + 1u; j < n; j++) {
            double dot = 0.0;
            for (uint32_t i = k + 1u; i < n; i++) dot += H[(size_t)i * n + k] * H[(size_t)i * n + j];
            dot *= beta;
            for (uint32_t i = k + 1u; i < n; i++) H[(size_t)i * n + j] -= dot * H[(size_t)i * n + k];
        }
        for (uint32_t i = 0u; i < n; i++) {
            double dot = 0.0;
            for (uint32_t j = k + 1u; j < n; j++) dot += H[(size_t)i * n + j] * H[(size_t)j * n + k];
            dot *= beta;
            for (uint32_t j = k + 1u; j < n; j++) H[(size_t)i * n + j] -= dot * H[(size_t)j * n + k];
        }
        H[(size_t)(k + 1u) * n + k] = -sn * scale;
        for (uint32_t i = k + 2u; i < n; i++) H[(size_t)i * n + k] = 0.0;
    }

    // Francis implicit double-shift QR iteration
    int hi = (int)n - 1;
    int iter = 0;
    const double eps = 2.220446049250313e-16;
    while (hi >= 0) {
        if (hi == 0) {
            wr[0] = H[0]; wi[0] = 0.0;
            break;
        }
        int lo = hi;
        while (lo > 0) {
            double s = fabs(H[(size_t)(lo - 1) * n + (lo - 1)]) +
                       fabs(H[(size_t)lo * n + lo]);
            if (s == 0.0) s = 1.0;
            if (fabs(H[(size_t)lo * n + (lo - 1)]) <= eps * s) {
                H[(size_t)lo * n + (lo - 1)] = 0.0;
                break;
            }
            lo--;
        }
        if (lo == hi) {
            wr[hi] = H[(size_t)hi * n + hi];
            wi[hi] = 0.0;
            hi--;
            iter = 0;
        } else if (lo == hi - 1) {
            double a = H[(size_t)lo * n + lo], b = H[(size_t)lo * n + hi];
            double c = H[(size_t)hi * n + lo], d = H[(size_t)hi * n + hi];
            double tr = 0.5 * (a + d);
            double diff = 0.5 * (a - d);
            double disc = diff * diff + b * c;
            if (disc >= 0.0) {
                double rt = sqrt(disc);
                wr[lo] = tr + rt; wi[lo] = 0.0;
                wr[hi] = tr - rt; wi[hi] = 0.0;
            } else {
                double rt = sqrt(-disc);
                wr[lo] = tr; wi[lo] = rt;
                wr[hi] = tr; wi[hi] = -rt;
            }
            hi -= 2;
            iter = 0;
        } else {
            if (++iter > 160 * (int)n) {
                for (int i = lo; i <= hi; i++) {
                    wr[i] = H[(size_t)i * n + i];
                    wi[i] = 0.0;
                }
                break;
            }
            double s, t;
            if (iter % 10 == 0) {
                double w = fabs(H[(size_t)hi * n + (hi - 1)]) +
                           fabs(H[(size_t)(hi - 1) * n + (hi - 2)]);
                s = 1.5 * w;
                t = 0.4375 * w * w;
            } else {
                double h11 = H[(size_t)(hi - 1) * n + (hi - 1)];
                double h12 = H[(size_t)(hi - 1) * n + hi];
                double h21 = H[(size_t)hi * n + (hi - 1)];
                double h22 = H[(size_t)hi * n + hi];
                s = h11 + h22;
                t = h11 * h22 - h12 * h21;
            }
            double p = 0.0, q = 0.0, r = 0.0;
            int m0 = hi - 2;
            for (; m0 >= lo; m0--) {
                double hmm = H[(size_t)m0 * n + m0];
                double h11 = H[(size_t)(m0 + 1) * n + (m0 + 1)];
                double h21 = H[(size_t)(m0 + 1) * n + m0];
                double h12 = H[(size_t)m0 * n + (m0 + 1)];
                double h32 = H[(size_t)(m0 + 2) * n + (m0 + 1)];
                p = hmm * (hmm - s) + t + h12 * h21;
                q = h21 * (hmm + h11 - s);
                r = h21 * h32;
                double sc = fabs(p) + fabs(q) + fabs(r);
                if (sc > 0.0) { p /= sc; q /= sc; r /= sc; }
                if (m0 == lo) break;
                double lhs = fabs(H[(size_t)m0 * n + (m0 - 1)]) * (fabs(q) + fabs(r));
                double rhs = eps * fabs(p) *
                             (fabs(H[(size_t)(m0 - 1) * n + (m0 - 1)]) +
                              fabs(hmm) + fabs(h11));
                if (lhs <= rhs) break;
            }
            for (int k = m0; k <= hi - 1; k++) {
                int last = (k == hi - 1);
                if (k != m0) {
                    p = H[(size_t)k * n + (k - 1)];
                    q = H[(size_t)(k + 1) * n + (k - 1)];
                    r = last ? 0.0 : H[(size_t)(k + 2) * n + (k - 1)];
                }
                double sc = fabs(p) + fabs(q) + fabs(r);
                if (sc == 0.0) continue;
                p /= sc; q /= sc; r /= sc;
                double nm = sqrt(p * p + q * q + r * r);
                if (p < 0.0) nm = -nm;
                if (k != m0) {
                    H[(size_t)k * n + (k - 1)] = -nm * sc;
                    H[(size_t)(k + 1) * n + (k - 1)] = 0.0;
                    if (!last) H[(size_t)(k + 2) * n + (k - 1)] = 0.0;
                } else if (m0 > lo) {
                    H[(size_t)k * n + (k - 1)] = -H[(size_t)k * n + (k - 1)];
                }
                double v0 = p + nm, v1 = q, v2 = r;
                double beta = 2.0 / (v0 * v0 + v1 * v1 + v2 * v2);
                for (int j = k; j < (int)n; j++) {
                    double dot = v0 * H[(size_t)k * n + j] + v1 * H[(size_t)(k + 1) * n + j];
                    if (!last) dot += v2 * H[(size_t)(k + 2) * n + j];
                    dot *= beta;
                    H[(size_t)k * n + j] -= dot * v0;
                    H[(size_t)(k + 1) * n + j] -= dot * v1;
                    if (!last) H[(size_t)(k + 2) * n + j] -= dot * v2;
                }
                int rmax = (k + 3 < hi) ? (k + 3) : hi;
                for (int i = 0; i <= rmax; i++) {
                    double dot = v0 * H[(size_t)i * n + k] + v1 * H[(size_t)i * n + (k + 1)];
                    if (!last) dot += v2 * H[(size_t)i * n + (k + 2)];
                    dot *= beta;
                    H[(size_t)i * n + k] -= dot * v0;
                    H[(size_t)i * n + (k + 1)] -= dot * v1;
                    if (!last) H[(size_t)i * n + (k + 2)] -= dot * v2;
                }
            }
        }
    }
}

static bm_status tvs_run_base_dmd(tvs_state *st, tvs_cand c)
{
    const uint32_t B = st->dmd_p.batch, D = st->dmd_p.dim, T = st->dmd_p.len;
    const uint32_t r_req = st->dmd_p.rank, H = st->dmd_p.horizon;
    const uint32_t M = T - 1u;
    const uint32_t P = D < M ? D : M;
    const double dt = st->dmd_p.dt > 0.0f ? (double)st->dmd_p.dt : 1.0;
    const double sv_tol = st->dmd_p.sv_tol > 0.0f ? (double)st->dmd_p.sv_tol : 1e-6;
    const float *snaps = (const float *)st->b_in0.contents;
    float *er_out = (float *)st->b_out0.contents;
    float *ei_out = (float *)st->b_out1.contents;
    float *rr_out = (float *)st->b_out2.contents;
    float *ri_out = (float *)st->b_out3.contents;
    float *fc_out = (float *)st->b_out4.contents;

    if (c == TC_GCD_10C) {
        // Standalone pure-C zero-malloc 10-core GCD Exact DMD (no Accelerate, no libbaremetal)
        uint8_t *ws_all = (uint8_t *)st->base_ws;
        const size_t thr_stride = st->lap_thr_bytes;
        dispatch_apply((size_t)TVS_CPU_THREADS,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           uint8_t *cur = ws_all + tid * thr_stride;
                           double *X = (double *)cur; cur += (size_t)D * M * sizeof(double);
                           double *Xp = (double *)cur; cur += (size_t)D * M * sizeof(double);
                           double *U_col = (double *)cur; cur += (size_t)D * P * sizeof(double);
                           double *V_col = (double *)cur; cur += (size_t)P * P * sizeof(double);
                           double *S_val = (double *)cur; cur += (size_t)P * sizeof(double);
                           double *Fr = (double *)cur; cur += (size_t)D * r_req * sizeof(double);
                           double *At = (double *)cur; cur += (size_t)r_req * r_req * sizeof(double);
                           double *Hm = (double *)cur; cur += (size_t)r_req * r_req * sizeof(double);
                           double *wr = (double *)cur; cur += (size_t)r_req * sizeof(double);
                           double *wi = (double *)cur; cur += (size_t)r_req * sizeof(double);
                           double *z0 = (double *)cur; cur += (size_t)r_req * sizeof(double);
                           double *z1 = (double *)cur; cur += (size_t)r_req * sizeof(double);
                           double *xl = (double *)cur; cur += (size_t)D * sizeof(double);
                           double *hv = (double *)cur;

                           for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                               const float *Y = snaps + (size_t)b * D * T;
                               for (uint32_t d = 0u; d < D; d++) {
                                   const float *yr = Y + (size_t)d * T;
                                   double *xr = X + (size_t)d * M;
                                   double *xpr = Xp + (size_t)d * M;
                                   for (uint32_t t = 0u; t < M; t++) {
                                       xr[t] = (double)yr[t];
                                       xpr[t] = (double)yr[t + 1u];
                                   }
                                   xl[d] = (double)yr[M];
                               }
                               if (D <= M) {
                                   // Householder LQ: X = L * Q, apply Q^T on right to Xp
                                   for (uint32_t k = 0u; k < D; k++) {
                                       double *xk = X + (size_t)k * M;
                                       double s2 = 0.0;
                                       for (uint32_t t = k; t < M; t++) {
                                           hv[t] = xk[t];
                                           s2 += xk[t] * xk[t];
                                       }
                                       if (!(s2 > 1e-30)) continue;
                                       double nm = sqrt(s2);
                                       double xkk = hv[k];
                                       double alpha = (xkk >= 0.0) ? -nm : nm;
                                       double v0 = xkk - alpha;
                                       hv[k] = v0;
                                       double v2 = s2 - xkk * xkk + v0 * v0;
                                       if (!(v2 > 1e-30)) continue;
                                       double beta = 2.0 / v2;
                                       xk[k] = alpha;
                                       for (uint32_t t = k + 1u; t < M; t++) xk[t] = 0.0;
                                       for (uint32_t i = k + 1u; i < D; i++) {
                                           double *xi = X + (size_t)i * M;
                                           double dot = 0.0;
                                           for (uint32_t t = k; t < M; t++) dot += xi[t] * hv[t];
                                           dot *= beta;
                                           for (uint32_t t = k; t < M; t++) xi[t] -= dot * hv[t];
                                       }
                                       for (uint32_t i = 0u; i < D; i++) {
                                           double *xpi = Xp + (size_t)i * M;
                                           double dot = 0.0;
                                           for (uint32_t t = k; t < M; t++) dot += xpi[t] * hv[t];
                                           dot *= beta;
                                           for (uint32_t t = k; t < M; t++) xpi[t] -= dot * hv[t];
                                       }
                                   }
                                   for (uint32_t j = 0u; j < D; j++) {
                                       double *uc = U_col + (size_t)j * D;
                                       for (uint32_t i = 0u; i < D; i++) {
                                           uc[i] = (i >= j) ? X[(size_t)i * M + j] : 0.0;
                                       }
                                   }
                               } else {
                                   for (uint32_t j = 0u; j < M; j++) {
                                       double *uc = U_col + (size_t)j * D;
                                       for (uint32_t i = 0u; i < D; i++) uc[i] = X[(size_t)i * M + j];
                                   }
                               }

                               tvs_dmd_jacobi_svd_d(U_col, D, P, S_val, V_col);

                               uint32_t r_eff = 0u;
                               double thr = sv_tol * S_val[0];
                               for (uint32_t k = 0u; k < r_req && k < P; k++) {
                                   if (S_val[k] > thr && S_val[k] > 0.0) r_eff++;
                                   else break;
                               }
                               float *ero = er_out + (size_t)b * r_req;
                               float *eio = ei_out + (size_t)b * r_req;
                               float *rro = rr_out + (size_t)b * r_req;
                               float *rio = ri_out + (size_t)b * r_req;
                               float *fco = fc_out + (size_t)b * D * H;
                               if (r_eff == 0u) {
                                   memset(ero, 0, (size_t)r_req * 4u);
                                   memset(eio, 0, (size_t)r_req * 4u);
                                   memset(rro, 0, (size_t)r_req * 4u);
                                   memset(rio, 0, (size_t)r_req * 4u);
                                   memset(fco, 0, (size_t)D * H * 4u);
                                   continue;
                               }

                               // Fr [D, r_eff] = Xp[:, 0:P] * V_col[:, 0:r_eff] * diag(1/S)
                               for (uint32_t j = 0u; j < r_eff; j++) {
                                   const double *vj = V_col + (size_t)j * P;
                                   double inv_s = 1.0 / S_val[j];
                                   for (uint32_t d = 0u; d < D; d++) {
                                       const double *xpd = Xp + (size_t)d * M;
                                       double sum = 0.0;
                                       for (uint32_t k = 0u; k < P; k++) sum += xpd[k] * vj[k];
                                       Fr[(size_t)d * r_eff + j] = sum * inv_s;
                                   }
                               }
                               // At [r_eff, r_eff] = U_col[:, 0:r_eff]^T * Fr
                               for (uint32_t i = 0u; i < r_eff; i++) {
                                   const double *ui = U_col + (size_t)i * D;
                                   for (uint32_t j = 0u; j < r_eff; j++) {
                                       double sum = 0.0;
                                       for (uint32_t d = 0u; d < D; d++) {
                                           sum += ui[d] * Fr[(size_t)d * r_eff + j];
                                       }
                                       At[(size_t)i * r_eff + j] = sum;
                                       Hm[(size_t)i * r_eff + j] = sum;
                                   }
                               }

                               tvs_dmd_francis_eigs_d(Hm, r_eff, wr, wi);
                               for (uint32_t k = 0u; k < r_req; k++) {
                                   if (k < r_eff) {
                                       ero[k] = (float)wr[k]; eio[k] = (float)wi[k];
                                       double rad = hypot(wr[k], wi[k]);
                                       rro[k] = rad > 1e-30 ? (float)(log(rad) / dt) : 0.0f;
                                       rio[k] = rad > 1e-30 ? (float)(atan2(wi[k], wr[k]) / dt) : 0.0f;
                                   } else {
                                       ero[k] = 0.0f; eio[k] = 0.0f;
                                       rro[k] = 0.0f; rio[k] = 0.0f;
                                   }
                               }
                               tvs_sort_eigs_f32(ero, eio, rro, rio, r_eff);

                               // Exact H-step Koopman forecast
                               for (uint32_t i = 0u; i < r_eff; i++) {
                                   const double *ui = U_col + (size_t)i * D;
                                   double sum = 0.0;
                                   for (uint32_t d = 0u; d < D; d++) sum += ui[d] * xl[d];
                                   z0[i] = sum;
                               }
                               for (uint32_t h = 0u; h < H; h++) {
                                   if (h > 0u) {
                                       for (uint32_t i = 0u; i < r_eff; i++) {
                                           const double *ar = At + (size_t)i * r_eff;
                                           double sum = 0.0;
                                           for (uint32_t j = 0u; j < r_eff; j++) sum += ar[j] * z0[j];
                                           z1[i] = sum;
                                       }
                                       memcpy(z0, z1, (size_t)r_eff * sizeof(double));
                                   }
                                   for (uint32_t d = 0u; d < D; d++) {
                                       const double *frd = Fr + (size_t)d * r_eff;
                                       double sum = 0.0;
                                       for (uint32_t j = 0u; j < r_eff; j++) sum += frd[j] * z0[j];
                                       fco[(size_t)d * H + h] = (float)sum;
                                   }
                               }
                           }
                       });
        return BM_OK;
    }

    // TC_LAPACK_10C: Accelerate $NEWLAPACK sgesdd_ + cblas_sgemm + sgeev_ (10-core GCD)
    uint8_t *ws_all = (uint8_t *)st->base_ws;
    const size_t thr_stride = st->lap_thr_bytes;
    const __LAPACK_int lwork_svd = st->lap_lwork_svd;
    const __LAPACK_int lwork_eig = st->lap_lwork_eig;

    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint8_t *cur = ws_all + tid * thr_stride;
                       float *X_col = (float *)cur; cur += (size_t)D * M * sizeof(float);
                       float *Xp_col = (float *)cur; cur += (size_t)D * M * sizeof(float);
                       float *U_col = (float *)cur; cur += (size_t)D * P * sizeof(float);
                       float *Vt_col = (float *)cur; cur += (size_t)P * M * sizeof(float);
                       float *S_val = (float *)cur; cur += (size_t)P * sizeof(float);
                       float *Fr_col = (float *)cur; cur += (size_t)D * r_req * sizeof(float);
                       float *At_col = (float *)cur; cur += (size_t)r_req * r_req * sizeof(float);
                       float *At_cpy = (float *)cur; cur += (size_t)r_req * r_req * sizeof(float);
                       float *wr = (float *)cur; cur += (size_t)r_req * sizeof(float);
                       float *wi = (float *)cur; cur += (size_t)r_req * sizeof(float);
                       float *z0 = (float *)cur; cur += (size_t)r_req * sizeof(float);
                       float *z1 = (float *)cur; cur += (size_t)r_req * sizeof(float);
                       float *x_last = (float *)cur; cur += (size_t)D * sizeof(float);
                       float *work_svd = (float *)cur; cur += (size_t)lwork_svd * sizeof(float);
                       float *work_eig = (float *)cur; cur += (size_t)lwork_eig * sizeof(float);
                       __LAPACK_int *iwork = (__LAPACK_int *)cur;

                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           const float *Y = snaps + (size_t)b * D * T;
                           // Pack column-major X [D, M] and Xp [D, M] for Fortran LAPACK
                           for (uint32_t t = 0u; t < M; t++) {
                               float *xc = X_col + (size_t)t * D;
                               float *xpc = Xp_col + (size_t)t * D;
                               for (uint32_t d = 0u; d < D; d++) {
                                   xc[d] = Y[(size_t)d * T + t];
                                   xpc[d] = Y[(size_t)d * T + t + 1u];
                               }
                           }
                           for (uint32_t d = 0u; d < D; d++) x_last[d] = Y[(size_t)d * T + M];

                           char jobz = 'S';
                           __LAPACK_int m_i = (__LAPACK_int)D;
                           __LAPACK_int n_i = (__LAPACK_int)M;
                           __LAPACK_int ldu = m_i;
                           __LAPACK_int ldvt = (__LAPACK_int)P;
                           __LAPACK_int lw = lwork_svd;
                           __LAPACK_int info = 0;
                           sgesdd_(&jobz, &m_i, &n_i, X_col, &m_i, S_val,
                                   U_col, &ldu, Vt_col, &ldvt,
                                   work_svd, &lw, iwork, &info);

                           uint32_t r_eff = 0u;
                           float thr = (float)(sv_tol * (double)S_val[0]);
                           for (uint32_t k = 0u; k < r_req && k < P; k++) {
                               if (S_val[k] > thr && S_val[k] > 0.0f) r_eff++;
                               else break;
                           }
                           float *ero = er_out + (size_t)b * r_req;
                           float *eio = ei_out + (size_t)b * r_req;
                           float *rro = rr_out + (size_t)b * r_req;
                           float *rio = ri_out + (size_t)b * r_req;
                           float *fco = fc_out + (size_t)b * D * H;
                           if (info != 0 || r_eff == 0u) {
                               memset(ero, 0, (size_t)r_req * 4u);
                               memset(eio, 0, (size_t)r_req * 4u);
                               memset(rro, 0, (size_t)r_req * 4u);
                               memset(rio, 0, (size_t)r_req * 4u);
                               memset(fco, 0, (size_t)D * H * 4u);
                               continue;
                           }

                           // Fr_col [D, r_eff] = Xp_col [D, M] * Vt_col[0:r_eff, :]^T
                           cblas_sgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                                       (int)D, (int)r_eff, (int)M, 1.0f,
                                       Xp_col, (int)D, Vt_col, (int)P,
                                       0.0f, Fr_col, (int)D);
                           for (uint32_t j = 0u; j < r_eff; j++) {
                               float inv_s = 1.0f / S_val[j];
                               float *col = Fr_col + (size_t)j * D;
                               for (uint32_t d = 0u; d < D; d++) col[d] *= inv_s;
                           }
                           // At_col [r_eff, r_eff] = U_col[:, 0:r_eff]^T * Fr_col
                           cblas_sgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                                       (int)r_eff, (int)r_eff, (int)D, 1.0f,
                                       U_col, (int)D, Fr_col, (int)D,
                                       0.0f, At_col, (int)r_eff);
                           memcpy(At_cpy, At_col, (size_t)r_eff * r_eff * sizeof(float));

                           char jvl = 'N', jvr = 'N';
                           __LAPACK_int ri = (__LAPACK_int)r_eff;
                           __LAPACK_int lwe = lwork_eig;
                           __LAPACK_int ld1 = 1;
                           float dummy = 0.0f;
                           sgeev_(&jvl, &jvr, &ri, At_cpy, &ri, wr, wi,
                                  &dummy, &ld1, &dummy, &ld1, work_eig, &lwe, &info);

                           for (uint32_t k = 0u; k < r_req; k++) {
                               if (k < r_eff) {
                                   ero[k] = wr[k]; eio[k] = wi[k];
                                   double rad = hypot((double)wr[k], (double)wi[k]);
                                   rro[k] = rad > 1e-30 ? (float)(log(rad) / dt) : 0.0f;
                                   rio[k] = rad > 1e-30 ? (float)(atan2((double)wi[k], (double)wr[k]) / dt) : 0.0f;
                               } else {
                                   ero[k] = 0.0f; eio[k] = 0.0f;
                                   rro[k] = 0.0f; rio[k] = 0.0f;
                               }
                           }
                           tvs_sort_eigs_f32(ero, eio, rro, rio, r_eff);

                           // Exact H-step Koopman forecast
                           cblas_sgemv(CblasColMajor, CblasTrans, (int)D, (int)r_eff,
                                       1.0f, U_col, (int)D, x_last, 1, 0.0f, z0, 1);
                           for (uint32_t h = 0u; h < H; h++) {
                               if (h > 0u) {
                                   cblas_sgemv(CblasColMajor, CblasNoTrans, (int)r_eff,
                                               (int)r_eff, 1.0f, At_col, (int)r_eff,
                                               z0, 1, 0.0f, z1, 1);
                                   memcpy(z0, z1, (size_t)r_eff * sizeof(float));
                               }
                               // fco[d * H + h] = (Fr_col * z0)[d]
                               for (uint32_t d = 0u; d < D; d++) {
                                   float s = 0.0f;
                                   for (uint32_t j = 0u; j < r_eff; j++) {
                                       s += Fr_col[(size_t)j * D + d] * z0[j];
                                   }
                                   fco[(size_t)d * H + h] = s;
                               }
                           }
                       }
                   });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baseline: Batched Holt-Winters (A, Ad, A) Grid Search + Forecast (10c GCD)
// ---------------------------------------------------------------------------

static double tvs_halton(uint32_t idx, uint32_t base)
{
    double f = 1.0, r = 0.0;
    uint32_t i = idx;
    while (i > 0u) {
        f /= (double)base;
        r += f * (double)(i % base);
        i /= base;
    }
    return r;
}

static void tvs_ets_cand(uint32_t g, float *ao, float *bo, float *go, float *po)
{
    static const float seeds[8][4] = {
        {0.20f, 0.05f, 0.10f, 0.98f}, {0.35f, 0.08f, 0.15f, 0.95f},
        {0.50f, 0.10f, 0.20f, 1.00f}, {0.15f, 0.02f, 0.05f, 0.90f},
        {0.70f, 0.15f, 0.10f, 0.97f}, {0.10f, 0.01f, 0.25f, 0.99f},
        {0.85f, 0.20f, 0.05f, 0.85f}, {0.40f, 0.20f, 0.30f, 0.92f},
    };
    double a, b, ga, ph;
    if (g < 8u) {
        a = seeds[g][0];
        b = fmin((double)seeds[g][1], a * 0.95);
        ga = fmin((double)seeds[g][2], (1.0 - a) * 0.95);
        ph = seeds[g][3];
    } else {
        uint32_t k = g - 7u;
        a = 0.04 + 0.92 * tvs_halton(k, 2u);
        b = a * 0.95 * tvs_halton(k, 3u);
        ga = (1.0 - a) * 0.95 * tvs_halton(k, 5u);
        ph = 0.80 + 0.20 * tvs_halton(k, 7u);
    }
    *ao = (float)a; *bo = (float)b; *go = (float)ga; *po = (float)ph;
}

static bm_status tvs_run_base_ets(tvs_state *st)
{
    const uint32_t B = st->ets_p.batch, T = st->ets_p.len;
    const uint32_t H = st->ets_p.horizon, m = st->ets_p.season_len;
    const uint32_t G = st->ets_p.grid_size > 0u ? st->ets_p.grid_size : 128u;
    const float *series = (const float *)st->b_in0.contents;
    float *hp_out = (float *)st->b_out0.contents;
    float *sse_out = (float *)st->b_out1.contents;
    float *aicc_out = (float *)st->b_out2.contents;
    float *fc_out = (float *)st->b_out3.contents;
    float *var_out = (float *)st->b_out4.contents;

    // Precomputed grid table stored in base_ws
    const float *grid_hp = (const float *)st->base_ws;
    const uint32_t k_par = 6u + m;

    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       float s0[BM_TS_MAX_ETS_SEASON];
                       float sring[BM_TS_MAX_ETS_SEASON];
                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           const float *y = series + (size_t)b * T;
                           double m0 = 0.0, m1 = 0.0;
                           for (uint32_t k = 0u; k < m; k++) {
                               m0 += (double)y[k];
                               m1 += (double)y[m + k];
                           }
                           m0 /= (double)m; m1 /= (double)m;
                           double b0 = (m1 - m0) / (double)m;
                           double l0 = m0 - b0 * 0.5 * (double)(m + 1u);
                           double smean = 0.0;
                           for (uint32_t k = 0u; k < m; k++) {
                               s0[k] = (float)((double)y[k] - (l0 + b0 * (double)(k + 1u)));
                               smean += (double)s0[k];
                           }
                           smean /= (double)m;
                           for (uint32_t k = 0u; k < m; k++) s0[k] -= (float)smean;
                           l0 += smean;

                           double best_sse = DBL_MAX;
                           uint32_t best_g = 0u;
                           for (uint32_t g = 0u; g < G; g++) {
                               float a = grid_hp[g * 4u + 0u];
                               float bt = grid_hp[g * 4u + 1u];
                               float ga = grid_hp[g * 4u + 2u];
                               float ph = grid_hp[g * 4u + 3u];
                               memcpy(sring, s0, (size_t)m * sizeof(float));
                               float lv = (float)l0, bv = (float)b0;
                               double sse = 0.0;
                               uint32_t sidx = 0u;
                               for (uint32_t t = 0u; t < T; t++) {
                                   float lt = lv + ph * bv;
                                   float sm = sring[sidx];
                                   float e = y[t] - (lt + sm);
                                   sse += (double)e * (double)e;
                                   lv = lt + a * e;
                                   bv = ph * bv + bt * e;
                                   sring[sidx] = sm + ga * e;
                                   sidx++;
                                   if (sidx == m) sidx = 0u;
                               }
                               if (sse < best_sse) { best_sse = sse; best_g = g; }
                           }
                           float a = grid_hp[best_g * 4u + 0u];
                           float bt = grid_hp[best_g * 4u + 1u];
                           float ga = grid_hp[best_g * 4u + 2u];
                           float ph = grid_hp[best_g * 4u + 3u];
                           memcpy(sring, s0, (size_t)m * sizeof(float));
                           double lv = l0, bv = b0, sse = 0.0;
                           uint32_t sidx = 0u;
                           for (uint32_t t = 0u; t < T; t++) {
                               double lt = lv + (double)ph * bv;
                               double sm = (double)sring[sidx];
                               double e = (double)y[t] - (lt + sm);
                               sse += e * e;
                               lv = lt + (double)a * e;
                               bv = (double)ph * bv + (double)bt * e;
                               sring[sidx] = (float)(sm + (double)ga * e);
                               sidx++;
                               if (sidx == m) sidx = 0u;
                           }
                           hp_out[b * 4u + 0u] = a;
                           hp_out[b * 4u + 1u] = bt;
                           hp_out[b * 4u + 2u] = ga;
                           hp_out[b * 4u + 3u] = ph;
                           sse_out[b] = (float)sse;
                           double sig2 = sse / (double)T;
                           double aic = (double)T * log(sig2 > 1e-30 ? sig2 : 1e-30) +
                                        2.0 * (double)k_par;
                           double corr = (T > k_par + 1u)
                                             ? (2.0 * (double)k_par * (double)(k_par + 1u) /
                                                (double)(T - k_par - 1u))
                                             : 0.0;
                           aicc_out[b] = (float)(aic + corr);
                           double phi_acc = 0.0, phi_pow = 1.0, cj_sq = 0.0;
                           for (uint32_t h = 0u; h < H; h++) {
                               phi_pow *= (double)ph;
                               phi_acc += phi_pow;
                               fc_out[(size_t)b * H + h] =
                                   (float)(lv + phi_acc * bv +
                                           (double)sring[(sidx + (h % m)) % m]);
                               if (h > 0u) {
                                   double c_j = (double)a + (double)bt * (phi_acc - phi_pow) +
                                                ((h % m == 0u) ? (double)ga : 0.0);
                                   cj_sq += c_j * c_j;
                               }
                               var_out[(size_t)b * H + h] = (float)(sig2 * (1.0 + cj_sq));
                           }
                       }
                   });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: ACF + Durbin-Levinson PACF + Robust Loess STL
// ---------------------------------------------------------------------------

static void tvs_loess_1d(const double *y, const double *rho, uint32_t n,
                         uint32_t win, uint32_t deg, double *out)
{
    uint32_t w = win < n ? win : n;
    if (w < 1u) w = 1u;
    uint32_t half = w / 2u;
    for (uint32_t t = 0u; t < n; t++) {
        uint32_t lo, hi;
        if (w >= n) { lo = 0u; hi = n - 1u; }
        else if (t < half) { lo = 0u; hi = w - 1u; }
        else if (t + half >= n) { hi = n - 1u; lo = n - w; }
        else { lo = t - half; hi = t + half; }
        uint32_t d1 = t - lo, d2 = hi - t;
        double h = (double)((d1 > d2 ? d1 : d2) + 1u);
        double m0 = 0.0, m1 = 0.0, m2 = 0.0, b0 = 0.0, b1 = 0.0;
        for (uint32_t j = lo; j <= hi; j++) {
            double x = ((double)j - (double)t) / h;
            double ax = fabs(x);
            double t3 = 1.0 - ax * ax * ax;
            double wj = (t3 > 0.0) ? (t3 * t3 * t3) : 0.0;
            if (rho != NULL) wj *= rho[j];
            if (wj <= 0.0) continue;
            double yj = y[j];
            m0 += wj; b0 += wj * yj;
            if (deg >= 1u) {
                double wx = wj * x;
                m1 += wx; m2 += wx * x; b1 += wx * yj;
            }
        }
        if (!(m0 > 1e-30)) { out[t] = y[t]; continue; }
        if (deg == 0u) out[t] = b0 / m0;
        else {
            double det = m0 * m2 - m1 * m1;
            out[t] = (fabs(det) > 1e-12 * m0 * m2) ? ((m2 * b0 - m1 * b1) / det)
                                                   : (b0 / m0);
        }
    }
}

static void tvs_ma_padded(const double *src, uint32_t n, uint32_t m,
                          uint32_t win, uint32_t deg, double *dst)
{
    const uint32_t hl = win / 2u, hr = win - 1u - hl;
    const double inv_w = 1.0 / (double)win;
    for (uint32_t t = 0u; t < n; t++) {
        double sum = 0.0;
        for (int64_t off = -(int64_t)hl; off <= (int64_t)hr; off++) {
            int64_t idx = (int64_t)t + off;
            double v;
            if (idx >= 0 && idx < (int64_t)n) v = src[idx];
            else if (idx < 0) {
                int64_t i1 = idx + (int64_t)m, i2 = idx + 2 * (int64_t)m;
                while (i1 < 0) { i1 += (int64_t)m; i2 += (int64_t)m; }
                v = (deg >= 1u && i2 < (int64_t)n) ? (2.0 * src[i1] - src[i2])
                                                   : src[i1 < (int64_t)n ? i1 : 0];
            } else {
                int64_t i1 = idx - (int64_t)m, i2 = idx - 2 * (int64_t)m;
                while (i1 >= (int64_t)n) { i1 -= (int64_t)m; i2 -= (int64_t)m; }
                v = (deg >= 1u && i2 >= 0) ? (2.0 * src[i1] - src[i2])
                                           : src[i1 >= 0 ? i1 : (int64_t)(n - 1u)];
            }
            sum += v;
        }
        dst[t] = sum * inv_w;
    }
}

static bm_status tvs_run_base_acf_stl(tvs_state *st, tvs_cand c)
{
    const uint32_t B = st->as_p.batch, N = st->as_p.len, L = st->as_p.max_lag;
    const uint32_t m = st->as_p.period;
    const uint32_t t_win = st->as_p.trend_window;
    const uint32_t s_win = st->as_p.seasonal_window;
    const uint32_t deg = st->as_p.loess_degree;
    const uint32_t n_in = st->as_p.inner_iters > 0u ? st->as_p.inner_iters : 2u;
    const uint32_t n_out = st->as_p.outer_iters;
    const int use_vdsp = (c == TC_VDSP_10C);
    const float *xin = (const float *)st->b_in0.contents;
    float *acf_o = (float *)st->b_out0.contents;
    float *pacf_o = (float *)st->b_out1.contents;
    float *tr_o = (float *)st->b_out2.contents;
    float *se_o = (float *)st->b_out3.contents;
    float *re_o = (float *)st->b_out4.contents;
    const size_t thr_stride = st->base_ws_bytes / TVS_CPU_THREADS;
    uint8_t *ws_all = (uint8_t *)st->base_ws;
    const uint32_t fft_n = st->fft_n, fft_lg = st->fft_log2n;
    FFTSetup fsetup = st->fft_setup;

    dispatch_apply((size_t)TVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       uint8_t *cur = ws_all + tid * thr_stride;
                       double *xc = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *T_a = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *S_a = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *R_a = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *rho = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *det = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *tmp0 = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *tmp1 = (double *)cur; cur += (size_t)N * sizeof(double);
                       double *acf_b = (double *)cur; cur += (size_t)(L + 1u) * sizeof(double);
                       double *phi = (double *)cur; cur += (size_t)(L + 1u) * sizeof(double);
                       double *phi_n = (double *)cur; cur += (size_t)(L + 1u) * sizeof(double);
                       float *f_buf = (float *)cur; cur += (size_t)fft_n * sizeof(float);
                       float *f_re = (float *)cur; cur += (size_t)(fft_n / 2u) * sizeof(float);
                       float *f_im = (float *)cur;

                       for (uint32_t b = (uint32_t)tid; b < B; b += TVS_CPU_THREADS) {
                           const float *x = xin + (size_t)b * N;
                           double xm = 0.0;
                           for (uint32_t i = 0u; i < N; i++) xm += (double)x[i];
                           xm /= (double)N;
                           double c0 = 0.0;
                           for (uint32_t i = 0u; i < N; i++) {
                               double d = (double)x[i] - xm;
                               xc[i] = d;
                               c0 += d * d;
                           }
                           float *ao = acf_o + (size_t)b * (L + 1u);
                           float *po = pacf_o + (size_t)b * (L + 1u);
                           if (!(c0 > 0.0)) {
                               for (uint32_t k = 0u; k <= L; k++) {
                                   acf_b[k] = (k == 0u) ? 1.0 : 0.0;
                                   ao[k] = (float)acf_b[k];
                                   po[k] = (k == 0u) ? 1.0f : 0.0f;
                               }
                           } else {
                               if (use_vdsp && fsetup != NULL) {
                                   memset(f_buf, 0, (size_t)fft_n * sizeof(float));
                                   for (uint32_t i = 0u; i < N; i++) f_buf[i] = (float)xc[i];
                                   DSPSplitComplex A = {f_re, f_im};
                                   vDSP_ctoz((const DSPComplex *)f_buf, 2, &A, 1, fft_n / 2u);
                                   vDSP_fft_zrip(fsetup, &A, 1, fft_lg, kFFTDirection_Forward);
                                   float dc = A.realp[0] * A.realp[0];
                                   float ny = A.imagp[0] * A.imagp[0];
                                   for (uint32_t i = 1u; i < fft_n / 2u; i++) {
                                       A.realp[i] = A.realp[i] * A.realp[i] + A.imagp[i] * A.imagp[i];
                                       A.imagp[i] = 0.0f;
                                   }
                                   A.realp[0] = dc; A.imagp[0] = ny;
                                   vDSP_fft_zrip(fsetup, &A, 1, fft_lg, kFFTDirection_Inverse);
                                   vDSP_ztoc(&A, 1, (DSPComplex *)f_buf, 2, fft_n / 2u);
                                   double r0 = (double)f_buf[0];
                                   acf_b[0] = 1.0;
                                   for (uint32_t k = 1u; k <= L; k++) {
                                       double r = r0 > 0.0 ? ((double)f_buf[k] / r0) : 0.0;
                                       if (r > 1.0) r = 1.0;
                                       if (r < -1.0) r = -1.0;
                                       acf_b[k] = r;
                                   }
                               } else {
                                   acf_b[0] = 1.0;
                                   for (uint32_t k = 1u; k <= L; k++) {
                                       double s = 0.0;
                                       for (uint32_t i = 0u; i < N - k; i++) s += xc[i] * xc[i + k];
                                       double r = s / c0;
                                       if (r > 1.0) r = 1.0;
                                       if (r < -1.0) r = -1.0;
                                       acf_b[k] = r;
                                   }
                               }
                               for (uint32_t k = 0u; k <= L; k++) ao[k] = (float)acf_b[k];
                               // Exact Durbin-Levinson PACF
                               po[0] = 1.0f;
                               double v = 1.0;
                               for (uint32_t k = 1u; k <= L; k++) {
                                   double num = acf_b[k];
                                   for (uint32_t j = 1u; j < k; j++) num -= phi[j] * acf_b[k - j];
                                   double kk = (v > 1e-12) ? (num / v) : 0.0;
                                   if (kk > 0.999999) kk = 0.999999;
                                   if (kk < -0.999999) kk = -0.999999;
                                   for (uint32_t j = 1u; j < k; j++) {
                                       phi_n[j] = phi[j] - kk * phi[k - j];
                                   }
                                   phi_n[k] = kk;
                                   for (uint32_t j = 1u; j <= k; j++) phi[j] = phi_n[j];
                                   v *= (1.0 - kk * kk);
                                   po[k] = (float)kk;
                               }
                           }

                           // Robust Loess STL decomposition
                           for (uint32_t i = 0u; i < N; i++) {
                               T_a[i] = 0.0; S_a[i] = 0.0; rho[i] = 1.0;
                           }
                           for (uint32_t oi = 0u; oi <= n_out; oi++) {
                               for (uint32_t ii = 0u; ii < n_in; ii++) {
                                   for (uint32_t i = 0u; i < N; i++) det[i] = (double)x[i] - T_a[i];
                                   for (uint32_t p0 = 0u; p0 < m; p0++) {
                                       uint32_t cnt = 0u;
                                       for (uint32_t i = p0; i < N; i += m) {
                                           tmp0[cnt] = det[i];
                                           tmp1[cnt] = rho[i];
                                           cnt++;
                                       }
                                       tvs_loess_1d(tmp0, tmp1, cnt, s_win, deg, R_a);
                                       for (uint32_t c0i = 0u; c0i < cnt; c0i++) {
                                           S_a[p0 + c0i * m] = R_a[c0i];
                                       }
                                   }
                                   tvs_ma_padded(S_a, N, m, m, deg, tmp0);
                                   tvs_ma_padded(tmp0, N, m, m, deg, tmp1);
                                   tvs_ma_padded(tmp1, N, m, 3u, deg, R_a);
                                   uint32_t lp_win = (m | 1u);
                                   if (lp_win < 3u) lp_win = 3u;
                                   tvs_loess_1d(R_a, NULL, N, lp_win, deg, tmp0);
                                   double smean = 0.0;
                                   for (uint32_t i = 0u; i < N; i++) {
                                       S_a[i] -= tmp0[i];
                                       smean += S_a[i];
                                   }
                                   smean /= (double)N;
                                   for (uint32_t i = 0u; i < N; i++) {
                                       S_a[i] -= smean;
                                       det[i] = (double)x[i] - S_a[i];
                                   }
                                   tvs_loess_1d(det, rho, N, t_win, deg, T_a);
                               }
                               for (uint32_t i = 0u; i < N; i++) {
                                   R_a[i] = (double)x[i] - T_a[i] - S_a[i];
                               }
                               if (oi < n_out) {
                                   for (uint32_t i = 0u; i < N; i++) tmp0[i] = fabs(R_a[i]);
                                   qsort(tmp0, N, sizeof(double), tvs_cmp_double);
                                   double med = (N & 1u) ? tmp0[N / 2u]
                                                         : 0.5 * (tmp0[N / 2u - 1u] + tmp0[N / 2u]);
                                   double h = 6.0 * med;
                                   for (uint32_t i = 0u; i < N; i++) {
                                       if (h <= 1e-12) rho[i] = 1.0;
                                       else {
                                           double u = fabs(R_a[i]) / h;
                                           double t = (u < 1.0) ? (1.0 - u * u) : 0.0;
                                           rho[i] = t * t;
                                       }
                                   }
                               }
                           }
                           float *to = tr_o + (size_t)b * N;
                           float *so = se_o + (size_t)b * N;
                           float *ro = re_o + (size_t)b * N;
                           for (uint32_t i = 0u; i < N; i++) {
                               to[i] = (float)T_a[i];
                               so[i] = (float)S_a[i];
                               ro[i] = (float)((double)x[i] - (double)to[i] - (double)so[i]);
                           }
                       }
                   });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dispatch Wrappers (info == NULL inside timed loops!)
// ---------------------------------------------------------------------------

static bm_status tvs_run_ours(tvs_state *st)
{
    switch (st->kind) {
    case TVS_GPU_MP:
        return bm_gpu_ts_matrix_profile_f32(
            st->ctx, tvs_buf(st->in0), tvs_null_buf(),
            tvs_buf(st->out0), tvs_buf(st->out1),
            tvs_null_buf(), tvs_null_buf(), &st->mp_p, NULL);
    case TVS_HETERO_PELT:
        return bm_gpu_ts_pelt_f32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->out0),
            tvs_buf(st->out1), tvs_buf(st->out2), &st->pelt_p, NULL);
    case TVS_HETERO_LS:
        return bm_gpu_ts_lomb_scargle_f32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->in1), tvs_null_buf(),
            tvs_buf(st->in2), tvs_buf(st->out0), tvs_buf(st->out1),
            tvs_buf(st->out2), tvs_buf(st->out3), &st->ls_p, NULL);
    case TVS_HETERO_DMD:
        return bm_gpu_ts_dmd_f32(
            st->ctx, tvs_buf(st->in0), tvs_buf(st->out0), tvs_buf(st->out1),
            tvs_buf(st->out2), tvs_buf(st->out3), tvs_null_buf(),
            tvs_buf(st->out4), tvs_null_buf(), &st->dmd_p, NULL);
    case TVS_HETERO_ETS:
        return bm_gpu_ts_ets_f32(
            st->ctx, tvs_buf(st->in0), tvs_null_buf(), tvs_buf(st->out0),
            tvs_buf(st->out1), tvs_buf(st->out2), tvs_buf(st->out3),
            tvs_buf(st->out4), tvs_null_buf(), tvs_null_buf(), &st->ets_p, NULL);
    case TVS_HETERO_ACF_STL:
        return bm_gpu_ts_acf_stl_f32(
            st->ctx, tvs_buf(st->in0), tvs_null_buf(), tvs_buf(st->out0),
            tvs_buf(st->out1), tvs_null_buf(), tvs_buf(st->out2),
            tvs_buf(st->out3), tvs_buf(st->out4), &st->as_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status tvs_run_base_cand(tvs_state *st, tvs_cand c)
{
    switch (st->kind) {
    case TVS_GPU_MP: return tvs_run_base_mp(st, c);
    case TVS_HETERO_PELT: return tvs_run_base_pelt(st, c);
    case TVS_HETERO_LS: return tvs_run_base_ls(st, c);
    case TVS_HETERO_DMD: return tvs_run_base_dmd(st, c);
    case TVS_HETERO_ETS: return tvs_run_base_ets(st);
    case TVS_HETERO_ACF_STL: return tvs_run_base_acf_stl(st, c);
    }
    return BM_ERR_ARG;
}

static bm_status tvs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    tvs_state *st = (tvs_state *)v;
    @autoreleasepool {
        const uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status ms = (side == VS_OURS)
                               ? tvs_run_ours(st)
                               : tvs_run_base_cand(st, st->base_cand);
            if (ms != BM_OK) return ms;
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Verification Helpers
// ---------------------------------------------------------------------------

static void tvs_check_f32_arr(const float *got, const float *ref, size_t n,
                              double tol, int *pass_out, double *rel_out)
{
    double num = 0.0, den = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            *pass_out = 0;
            *rel_out = INFINITY;
            return;
        }
        double d = (double)got[i] - (double)ref[i];
        num += d * d;
        den += (double)ref[i] * (double)ref[i];
        double ad = fabs(d);
        if (ad > max_abs) max_abs = ad;
    }
    double rel = (den > 1e-24) ? sqrt(num / den) : max_abs;
    *rel_out = rel;
    *pass_out = isfinite(rel) && (rel <= tol);
}

static double tvs_exact_zdist(const float *x, uint32_t i, uint32_t j, uint32_t m)
{
    double mi = 0.0, mj = 0.0;
    for (uint32_t k = 0u; k < m; k++) { mi += (double)x[i + k]; mj += (double)x[j + k]; }
    mi /= (double)m; mj /= (double)m;
    double si = 0.0, sj = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        double di = (double)x[i + k] - mi, dj = (double)x[j + k] - mj;
        si += di * di; sj += dj * dj;
    }
    if (si <= 0.0 && sj <= 0.0) return 0.0;
    if (si <= 0.0 || sj <= 0.0) return sqrt((double)m);
    double ki = sqrt((double)m / si), kj = sqrt((double)m / sj);
    double acc = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        double d = ((double)x[i + k] - mi) * ki - ((double)x[j + k] - mj) * kj;
        acc += d * d;
    }
    return sqrt(acc > 0.0 ? acc : 0.0);
}

// ---------------------------------------------------------------------------
// MPSGraph Builders (Case 1 Matrix Profile & Case 3 Lomb-Scargle)
// ---------------------------------------------------------------------------

static int tvs_build_mps_mp(tvs_state *st)
{
    const uint32_t B = st->mp_p.batch, N = st->mp_p.len_a, m = st->mp_p.window;
    const uint32_t L = N - m + 1u;
    const uint32_t excl = st->mp_p.excl_zone > 0u ? st->mp_p.excl_zone : (m / 4u);
    if (B != 1u || (uint64_t)L * (uint64_t)m > 16777216ull) return 0;

    // Choose chunk height C so [C, L] float32 stays <= 128 MiB
    uint32_t C = 512u;
    while (C > 64u && (uint64_t)C * (uint64_t)L * 4ull > (128ull << 20)) C >>= 1u;
    if (C > L) C = L;
    const uint32_t nchunks = (L + C - 1u) / C;

    st->mps_idx_buf = tvs_alloc_shared((size_t)L * m * sizeof(int32_t));
    st->mps_z_buf = tvs_alloc_shared((size_t)L * m * sizeof(float));
    if (st->mps_idx_buf == nil || st->mps_z_buf == nil) return 0;
    int32_t *gidx = (int32_t *)st->mps_idx_buf.contents;
    for (uint32_t i = 0u; i < L; i++) {
        for (uint32_t k = 0u; k < m; k++) gidx[(size_t)i * m + k] = (int32_t)(i + k);
    }

    // Graph 0: gather subsequences and L2-normalize -> Z [L, m]
    MPSGraph *g0 = [[MPSGraph alloc] init];
    MPSGraphTensor *t_x = [g0 placeholderWithShape:@[@(N)]
                                          dataType:MPSDataTypeFloat32
                                              name:@"x"];
    MPSGraphTensor *t_idx = [g0 placeholderWithShape:@[@((size_t)L * m)]
                                            dataType:MPSDataTypeInt32
                                                name:@"idx"];
    MPSGraphTensor *gath = [g0 gatherWithUpdatesTensor:t_x
                                         indicesTensor:t_idx
                                                  axis:0
                                       batchDimensions:0
                                                  name:nil];
    MPSGraphTensor *sub = [g0 reshapeTensor:gath withShape:@[@(L), @(m)] name:nil];
    MPSGraphTensor *mean = [g0 meanOfTensor:sub axes:@[@1] name:nil];
    MPSGraphTensor *cent = [g0 subtractionWithPrimaryTensor:sub secondaryTensor:mean name:nil];
    MPSGraphTensor *sq = [g0 squareWithTensor:cent name:nil];
    MPSGraphTensor *ss = [g0 reductionSumWithTensor:sq axis:1 name:nil];
    MPSGraphTensor *eps = [g0 constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv = [g0 reciprocalSquareRootWithTensor:[g0 additionWithPrimaryTensor:ss
                                                                           secondaryTensor:eps
                                                                                      name:nil]
                                                        name:nil];
    MPSGraphTensor *z_out = [g0 multiplicationWithPrimaryTensor:cent
                                                secondaryTensor:inv
                                                           name:@"Z"];
    NSArray<MPSGraphTensor *> *f0 = @[t_x, t_idx];
    NSArray<MPSGraphShapedType *> *ft0 = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@((size_t)L * m)] dataType:MPSDataTypeInt32]
    ];
    if (!tvs_bundle_compile(&st->mps_b0, g0, f0, ft0, @[z_out])) return 0;
    MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                                       shape:@[@(N)]
                                                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_idx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_idx_buf
                                                                         shape:@[@((size_t)L * m)]
                                                                      dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_z = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_z_buf
                                                                       shape:@[@(L), @(m)]
                                                                    dataType:MPSDataTypeFloat32];
    if (!tvs_args_bind(&st->mps_a0, &st->mps_b0, @[td_x, td_idx], @[td_z])) return 0;

    // Graph 1: chunked [C, m] @ [m, L] + exclusion mask + max/argmax
    MPSGraph *g1 = [[MPSGraph alloc] init];
    MPSGraphTensor *tz = [g1 placeholderWithShape:@[@(L), @(m)]
                                         dataType:MPSDataTypeFloat32
                                             name:@"Z"];
    MPSGraphTensor *trows = [g1 placeholderWithShape:@[@(C)]
                                            dataType:MPSDataTypeInt32
                                                name:@"rows"];
    MPSGraphTensor *zc = [g1 gatherWithUpdatesTensor:tz
                                       indicesTensor:trows
                                                axis:0
                                     batchDimensions:0
                                                name:nil];
    MPSGraphTensor *zt = [g1 transposeTensor:tz dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *corr = [g1 matrixMultiplicationWithPrimaryTensor:zc
                                                     secondaryTensor:zt
                                                                name:nil];
    MPSGraphTensor *r_col = [g1 reshapeTensor:trows withShape:@[@(C), @1] name:nil];
    MPSGraphTensor *cols = [g1 coordinateAlongAxis:1
                                         withShape:@[@1, @(L)]
                                              name:nil];
    MPSGraphTensor *diff = [g1 absoluteWithTensor:[g1 subtractionWithPrimaryTensor:r_col
                                                                   secondaryTensor:cols
                                                                              name:nil]
                                             name:nil];
    MPSGraphTensor *c_ex = [g1 constantWithScalar:(double)excl dataType:MPSDataTypeInt32];
    MPSGraphTensor *mask = [g1 lessThanOrEqualToWithPrimaryTensor:diff
                                                  secondaryTensor:c_ex
                                                             name:nil];
    MPSGraphTensor *neg2 = [g1 constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *mc = [g1 selectWithPredicateTensor:mask
                                   truePredicateTensor:neg2
                                  falsePredicateTensor:corr
                                                  name:nil];
    MPSGraphTensor *mx = [g1 reductionMaximumWithTensor:mc axis:1 name:nil];
    MPSGraphTensor *ax = [g1 reductionArgMaximumWithTensor:mc axis:1 name:nil];
    MPSGraphTensor *c_one = [g1 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g1 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2m = [g1 constantWithScalar:2.0 * (double)m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *d2 = [g1 maximumWithPrimaryTensor:c_zero
                                      secondaryTensor:[g1 multiplicationWithPrimaryTensor:c_2m
                                                                          secondaryTensor:[g1 subtractionWithPrimaryTensor:c_one
                                                                                                           secondaryTensor:mx
                                                                                                                      name:nil]
                                                                                     name:nil]
                                                 name:nil];
    MPSGraphTensor *dist = [g1 reshapeTensor:[g1 squareRootWithTensor:d2 name:nil]
                                   withShape:@[@(C)]
                                        name:@"dist"];
    MPSGraphTensor *idx_o = [g1 reshapeTensor:ax withShape:@[@(C)] name:@"idx_o"];

    NSArray<MPSGraphTensor *> *f1 = @[tz, trows];
    NSArray<MPSGraphShapedType *> *ft1 = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(L), @(m)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(C)] dataType:MPSDataTypeInt32]
    ];
    if (!tvs_bundle_compile(&st->mps_b1, g1, f1, ft1, @[dist, idx_o])) return 0;

    st->mps_chunks = (tvs_mps_args *)calloc(nchunks, sizeof(tvs_mps_args));
    if (st->mps_chunks == NULL) return 0;
    st->mps_nchunks = nchunks;
    NSMutableArray<id<MTLBuffer>> *rb = [NSMutableArray arrayWithCapacity:nchunks];
    NSMutableArray<id<MTLBuffer>> *db = [NSMutableArray arrayWithCapacity:nchunks];
    NSMutableArray<id<MTLBuffer>> *ib = [NSMutableArray arrayWithCapacity:nchunks];
    for (uint32_t ci = 0u; ci < nchunks; ci++) {
        id<MTLBuffer> b_r = tvs_alloc_shared((size_t)C * sizeof(int32_t));
        id<MTLBuffer> b_d = tvs_alloc_shared((size_t)C * sizeof(float));
        id<MTLBuffer> b_i = tvs_alloc_shared((size_t)C * sizeof(int32_t));
        if (b_r == nil || b_d == nil || b_i == nil) return 0;
        int32_t *rp = (int32_t *)b_r.contents;
        uint32_t r0 = ci * C;
        for (uint32_t k = 0u; k < C; k++) {
            uint32_t r = r0 + k;
            rp[k] = (int32_t)(r < L ? r : (L - 1u));
        }
        [rb addObject:b_r]; [db addObject:b_d]; [ib addObject:b_i];
        MPSGraphTensorData *td_r = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_r
                                                                           shape:@[@(C)]
                                                                        dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_d
                                                                           shape:@[@(C)]
                                                                        dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_i = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_i
                                                                           shape:@[@(C)]
                                                                        dataType:MPSDataTypeInt32];
        if (!tvs_args_bind(&st->mps_chunks[ci], &st->mps_b1, @[td_z, td_r], @[td_d, td_i])) {
            return 0;
        }
    }
    st->mps_chunk = C;
    st->mps_nchunks = nchunks;
    st->mps_row_bufs = rb;
    st->mps_cdist_bufs = db;
    st->mps_cidx_bufs = ib;
    return 1;
}

static int tvs_build_mps_ls(tvs_state *st)
{
    const uint32_t B = st->ls_p.batch, N = st->ls_p.len, F = st->ls_p.n_freqs;
    if ((uint64_t)F * (uint64_t)N * 4ull > (256ull << 20)) return 0;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *t_in = [g placeholderWithShape:@[@1, @(N)]
                                          dataType:MPSDataTypeFloat32
                                              name:@"t"];
    MPSGraphTensor *y_in = [g placeholderWithShape:@[@(B), @(N)]
                                          dataType:MPSDataTypeFloat32
                                              name:@"y"];
    MPSGraphTensor *f_in = [g placeholderWithShape:@[@(F), @1]
                                          dataType:MPSDataTypeFloat32
                                              name:@"f"];
    MPSGraphTensor *t_m = [g meanOfTensor:t_in axes:@[@1] name:nil];
    MPSGraphTensor *t_c = [g subtractionWithPrimaryTensor:t_in secondaryTensor:t_m name:nil];
    MPSGraphTensor *y_m = [g meanOfTensor:y_in axes:@[@1] name:nil];
    MPSGraphTensor *y_c = [g subtractionWithPrimaryTensor:y_in secondaryTensor:y_m name:nil];
    MPSGraphTensor *y_var = [g meanOfTensor:[g squareWithTensor:y_c name:nil] axes:@[@1] name:nil];
    MPSGraphTensor *eps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv_sig = [g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:y_var
                                                                             secondaryTensor:eps
                                                                                        name:nil]
                                                           name:nil];
    MPSGraphTensor *inv_n = [g constantWithScalar:(1.0 / (double)N) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *y_n = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:y_c
                                                                                secondaryTensor:inv_sig
                                                                                           name:nil]
                                             secondaryTensor:inv_n
                                                        name:nil];

    MPSGraphTensor *ph = [g multiplicationWithPrimaryTensor:f_in secondaryTensor:t_c name:nil];
    MPSGraphTensor *Cmat = [g cosWithTensor:ph name:nil]; // [F, N]
    MPSGraphTensor *Smat = [g sinWithTensor:ph name:nil]; // [F, N]
    MPSGraphTensor *Ct = [g transposeTensor:Cmat dimension:0 withDimension:1 name:nil]; // [N, F]
    MPSGraphTensor *St = [g transposeTensor:Smat dimension:0 withDimension:1 name:nil]; // [N, F]

    MPSGraphTensor *YC = [g matrixMultiplicationWithPrimaryTensor:y_n secondaryTensor:Ct name:nil];
    MPSGraphTensor *YS = [g matrixMultiplicationWithPrimaryTensor:y_n secondaryTensor:St name:nil];

    MPSGraphTensor *Cb = [g reshapeTensor:[g meanOfTensor:Cmat axes:@[@1] name:nil]
                                withShape:@[@1, @(F)] name:nil];
    MPSGraphTensor *Sb = [g reshapeTensor:[g meanOfTensor:Smat axes:@[@1] name:nil]
                                withShape:@[@1, @(F)] name:nil];
    MPSGraphTensor *CC = [g reshapeTensor:[g meanOfTensor:[g squareWithTensor:Cmat name:nil] axes:@[@1] name:nil]
                                withShape:@[@1, @(F)] name:nil];
    MPSGraphTensor *CS = [g reshapeTensor:[g meanOfTensor:[g multiplicationWithPrimaryTensor:Cmat secondaryTensor:Smat name:nil] axes:@[@1] name:nil]
                                withShape:@[@1, @(F)] name:nil];

    MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_tol = [g constantWithScalar:1e-7 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *hCC = [g subtractionWithPrimaryTensor:CC
                                          secondaryTensor:[g squareWithTensor:Cb name:nil]
                                                     name:nil];
    MPSGraphTensor *hSS = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:CC name:nil]
                                          secondaryTensor:[g squareWithTensor:Sb name:nil]
                                                     name:nil];
    MPSGraphTensor *hCS = [g subtractionWithPrimaryTensor:CS
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:Cb secondaryTensor:Sb name:nil]
                                                     name:nil];
    MPSGraphTensor *th = [g multiplicationWithPrimaryTensor:c05
                                            secondaryTensor:[g atan2WithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:hCS name:nil]
                                                                      secondaryTensor:[g subtractionWithPrimaryTensor:hCC secondaryTensor:hSS name:nil]
                                                                                 name:nil]
                                                       name:nil];
    MPSGraphTensor *ct = [g cosWithTensor:th name:nil];
    MPSGraphTensor *st_t = [g sinWithTensor:th name:nil];
    MPSGraphTensor *ct2 = [g squareWithTensor:ct name:nil];
    MPSGraphTensor *st2 = [g squareWithTensor:st_t name:nil];
    MPSGraphTensor *cs2 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:ct name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:hCS name:nil]
                                                        name:nil];
    MPSGraphTensor *lam1 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct2 secondaryTensor:hCC name:nil]
                                                                     secondaryTensor:cs2 name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:st2 secondaryTensor:hSS name:nil]
                                                   name:nil];
    MPSGraphTensor *lam2 = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st2 secondaryTensor:hCC name:nil]
                                                                        secondaryTensor:cs2 name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:ct2 secondaryTensor:hSS name:nil]
                                                   name:nil];
    MPSGraphTensor *u1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:YC name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:YS name:nil]
                                                 name:nil];
    MPSGraphTensor *u2 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:YS name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:st_t secondaryTensor:YC name:nil]
                                                    name:nil];
    MPSGraphTensor *p1 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:lam1 secondaryTensor:c_tol name:nil]
                                  truePredicateTensor:[g divisionWithPrimaryTensor:[g squareWithTensor:u1 name:nil]
                                                                   secondaryTensor:[g maximumWithPrimaryTensor:lam1 secondaryTensor:c_tol name:nil]
                                                                              name:nil]
                                 falsePredicateTensor:c0
                                                 name:nil];
    MPSGraphTensor *p2 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:lam2 secondaryTensor:c_tol name:nil]
                                  truePredicateTensor:[g divisionWithPrimaryTensor:[g squareWithTensor:u2 name:nil]
                                                                   secondaryTensor:[g maximumWithPrimaryTensor:lam2 secondaryTensor:c_tol name:nil]
                                                                              name:nil]
                                 falsePredicateTensor:c0
                                                 name:nil];
    MPSGraphTensor *p_raw = [g additionWithPrimaryTensor:p1 secondaryTensor:p2 name:nil];
    MPSGraphTensor *p_out = [g clampWithTensor:p_raw minValueTensor:c0 maxValueTensor:c1 name:@"P"];

    NSArray<MPSGraphTensor *> *feeds = @[t_in, y_in, f_in];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@1, @(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(N)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(F), @1] dataType:MPSDataTypeFloat32]
    ];
    if (!tvs_bundle_compile(&st->mps_b0, g, feeds, ft, @[p_out])) return 0;

    MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0
                                                                       shape:@[@1, @(N)]
                                                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_y = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1
                                                                       shape:@[@(B), @(N)]
                                                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_f = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2
                                                                       shape:@[@(F), @1]
                                                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0
                                                                       shape:@[@(B), @(F)]
                                                                    dataType:MPSDataTypeFloat32];
    return tvs_args_bind(&st->mps_a0, &st->mps_b0, @[td_t, td_y, td_f], @[td_p]);
}

// ---------------------------------------------------------------------------
// Main Case Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_ts_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    if (request == NULL || request->name == NULL) {
        snprintf(message, message_size, "null request");
        return BM_ERR_ARG;
    }

    // Strict CLI dimension bound check: reject 0 or > UINT32_MAX - 1
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
            snprintf(message, message_size,
                     "dimension %d (%llu) out of valid range", i,
                     (unsigned long long)request->dims[i]);
            return BM_ERR_ARG;
        }
    }

    tvs_kind kind;
    bm_ts_mode mode = BM_TS_HETERO;
    if (strcmp(request->name, "gpu.ts.matrix_profile.f32") == 0) {
        kind = TVS_GPU_MP;
        mode = BM_TS_GPU;
    } else if (strcmp(request->name, "ts.hetero.pelt.f32") == 0) {
        kind = TVS_HETERO_PELT;
    } else if (strcmp(request->name, "ts.hetero.lomb_scargle.f32") == 0) {
        kind = TVS_HETERO_LS;
    } else if (strcmp(request->name, "ts.hetero.dmd.f32") == 0) {
        kind = TVS_HETERO_DMD;
    } else if (strcmp(request->name, "ts.hetero.ets.f32") == 0) {
        kind = TVS_HETERO_ETS;
    } else if (strcmp(request->name, "ts.hetero.acf_stl.f32") == 0) {
        kind = TVS_HETERO_ACF_STL;
    } else {
        snprintf(message, message_size, "unknown ts case '%s'", request->name);
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        bm_status ms = tvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        tvs_state *st = (tvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "OOM allocating ts state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;

        ms = bm_gpu_ts_create((__bridge void *)g_tvs_dev,
                              (__bridge void *)g_tvs_q, mode, &st->ctx,
                              message, message_size);
        if (ms != BM_OK) {
            tvs_state_free(st);
            return ms;
        }

        // Exact reference buffers (freed before returning)
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL, *ref4 = NULL;
        uint32_t *ref_u0 = NULL, *ref_u1 = NULL;
        uint64_t rng = 0x5169CAFE00000001ull + (uint64_t)kind * 0x9E3779B9ull;

        if (kind == TVS_GPU_MP) {
            if (request->dim_count != 2 && request->dim_count != 3) {
                snprintf(message, message_size,
                         "gpu.ts.matrix_profile.f32 wants NxM or BxNxM");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (request->dim_count == 3) ? (uint32_t)request->dims[0] : 1u;
            uint32_t N = (uint32_t)request->dims[request->dim_count - 2];
            uint32_t m = (uint32_t)request->dims[request->dim_count - 1];
            if (N < 16u || N > BM_TS_MAX_SERIES_LEN || m < 4u || m + 4u > N) {
                snprintf(message, message_size,
                         "invalid matrix_profile dims %ux%ux%u", B, N, m);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->mp_p = (bm_ts_mp_params){
                .batch = B, .len_a = N, .len_b = 0u, .window = m,
                .excl_zone = m / 4u, .threads = 0u, .flags = 0u
            };
            const uint32_t L = N - m + 1u;
            uint32_t fft_n = 0u;
            uint32_t fft_lg = tvs_next_pow2_log(2u * N, &fft_n);
            const size_t x_b = (size_t)B * N * sizeof(float);
            const size_t p_b = (size_t)B * L * sizeof(float);
            const size_t i_b = (size_t)B * L * sizeof(uint32_t);
            const size_t ws_b = (size_t)L * (5u * sizeof(double) + 8u) +
                                (size_t)TVS_CPU_THREADS * L * (sizeof(float) + sizeof(uint32_t)) +
                                (size_t)fft_n * 4u * sizeof(float) + 256u;
            const size_t total_b = 2u * (x_b + p_b + i_b) + p_b + i_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "matrix_profile exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(x_b);
            st->out0 = tvs_alloc_shared(p_b);
            st->out1 = tvs_alloc_shared(i_b);
            st->b_in0 = tvs_alloc_shared(x_b);
            st->b_out0 = tvs_alloc_shared(p_b);
            st->b_out1 = tvs_alloc_shared(i_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            st->fft_setup = vDSP_create_fftsetup(fft_lg, kFFTRadix2);
            st->fft_log2n = fft_lg;
            st->fft_n = fft_n;
            ref0 = (float *)malloc(p_b);
            ref_u0 = (uint32_t *)malloc(i_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->b_in0 ||
                !st->b_out0 || !st->b_out1 || !st->base_ws || !st->fft_setup ||
                !ref0 || !ref_u0) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "OOM preparing matrix_profile");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *x = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float *xb = x + (size_t)b * N;
                for (uint32_t i = 0u; i < N; i++) {
                    double t = (double)i;
                    xb[i] = (float)(sin(0.037 * t + 0.3 * b) +
                                    0.5 * cos(0.091 * t) +
                                    0.35 * tvs_randn(&rng));
                }
                // Plant affine motif copy and anomaly discord
                uint32_t m0 = N / 5u, m1 = (3u * N) / 5u;
                if (m1 + m < N) {
                    for (uint32_t k = 0u; k < m; k++) {
                        xb[m1 + k] = 1.75f * xb[m0 + k] - 0.6f;
                    }
                }
                uint32_t disc = (4u * N) / 5u;
                if (disc + m < N) {
                    for (uint32_t k = 0u; k < m; k++) {
                        xb[disc + k] += (k % 2u == 0u ? 6.0f : -6.0f);
                    }
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, x_b);

            ms = bm_cpu_ts_matrix_profile_f32(
                x, NULL, ref0, ref_u0, NULL, NULL, &st->mp_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "mp ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
            st->has_mps = tvs_build_mps_mp(st);
        } else if (kind == TVS_HETERO_PELT) {
            if (request->dim_count != 2 && request->dim_count != 3) {
                snprintf(message, message_size,
                         "ts.hetero.pelt.f32 wants BxN or BxNxCost");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t cm = (request->dim_count == 3) ? (uint32_t)request->dims[2] : 1u;
            if (N < 32u || N > BM_TS_MAX_SERIES_LEN || cm > 2u) {
                snprintf(message, message_size,
                         "invalid pelt dims %ux%u (cost=%u)", B, N, cm);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            const uint32_t min_seg = N >= 128u ? 16u : 4u;
            const uint32_t max_cps = 64u;
            st->pelt_p = (bm_ts_pelt_params){
                .batch = B, .len = N, .cost = (bm_ts_pelt_cost)cm,
                .min_seg_len = min_seg, .max_cps = max_cps,
                .penalty = (cm == 1u ? 18.0f : (cm == 0u ? 32.0f : 12.0f)) * logf((float)N),
                .var_floor = 1e-4f, .threads = 0u, .flags = 0u
            };
            const size_t y_b = (size_t)B * N * sizeof(float);
            const size_t cp_b = (size_t)B * max_cps * sizeof(uint32_t);
            const size_t nc_b = (size_t)B * sizeof(uint32_t);
            const size_t co_b = (size_t)B * sizeof(float);
            const size_t thr_b = ((size_t)(N + 1u) * (4u * sizeof(double) + 5u * sizeof(uint32_t)) + 128u) & ~(size_t)63u;
            const size_t ws_b = thr_b * TVS_CPU_THREADS;
            const size_t total_b = 2u * (y_b + cp_b + nc_b + co_b) + cp_b + nc_b + co_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "pelt exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(y_b);
            st->out0 = tvs_alloc_shared(cp_b);
            st->out1 = tvs_alloc_shared(nc_b);
            st->out2 = tvs_alloc_shared(co_b);
            st->b_in0 = tvs_alloc_shared(y_b);
            st->b_out0 = tvs_alloc_shared(cp_b);
            st->b_out1 = tvs_alloc_shared(nc_b);
            st->b_out2 = tvs_alloc_shared(co_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref_u0 = (uint32_t *)malloc(cp_b);
            ref_u1 = (uint32_t *)malloc(nc_b);
            ref0 = (float *)malloc(co_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 ||
                !st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->base_ws || !ref_u0 || !ref_u1 || !ref0) {
                free(ref_u0); free(ref_u1); free(ref0);
                snprintf(message, message_size, "OOM preparing pelt");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *y = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float *yb = y + (size_t)b * N;
                uint32_t nseg = 5u + (b % 4u);
                for (uint32_t s = 0u; s < nseg; s++) {
                    uint32_t i0 = (s * N) / nseg;
                    uint32_t i1 = ((s + 1u) * N) / nseg;
                    double mean_v = (cm == 2u) ? (3.0 + 9.0 * (double)((s + b) % 3u))
                                               : (((s % 2u) == 0u ? -2.5 : 2.5) + 0.3 * (double)(s % 3u));
                    double std_v = (cm == 2u) ? 0.0 : ((s % 3u == 0u) ? 0.35 : ((s % 3u == 1u) ? 1.65 : 0.75));
                    for (uint32_t i = i0; i < i1; i++) {
                        double val = mean_v + std_v * tvs_randn(&rng);
                        if (cm == 2u && val < 0.0) val = 0.0;
                        yb[i] = (float)val;
                    }
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, y_b);

            ms = bm_cpu_ts_pelt_f32(y, ref_u0, ref_u1, ref0, &st->pelt_p, NULL);
            if (ms != BM_OK) {
                free(ref_u0); free(ref_u1); free(ref0);
                snprintf(message, message_size, "pelt ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
        } else if (kind == TVS_HETERO_LS) {
            if (request->dim_count != 3) {
                snprintf(message, message_size,
                         "ts.hetero.lomb_scargle.f32 wants BxNxF");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t F = (uint32_t)request->dims[2];
            if (N < 8u || N > BM_TS_MAX_SERIES_LEN || F < 4u) {
                snprintf(message, message_size,
                         "invalid lomb_scargle dims %ux%ux%u", B, N, F);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->ls_p = (bm_ts_ls_params){
                .batch = B, .len = N, .n_freqs = F,
                .norm = BM_TS_LS_GENERALIZED, .algo = BM_TS_LS_ALGO_DIRECT,
                .oversample = 4u, .threads = 0u,
                .flags = BM_TS_LS_FLAG_SHARED_TIMES
            };
            const size_t t_b = (size_t)N * sizeof(float);
            const size_t y_b = (size_t)B * N * sizeof(float);
            const size_t f_b = (size_t)F * sizeof(float);
            const size_t p_b = (size_t)B * F * sizeof(float);
            const size_t b_b = (size_t)B * sizeof(float);
            const size_t ws_b = (size_t)N * sizeof(float) + y_b +
                                2u * (size_t)F * N * sizeof(float) +
                                2u * p_b + 4u * f_b + (size_t)B + 128u;
            const size_t total_b = 2u * (t_b + y_b + f_b + p_b + 3u * b_b) +
                                   p_b + 3u * b_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "lomb_scargle exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(t_b);
            st->in1 = tvs_alloc_shared(y_b);
            st->in2 = tvs_alloc_shared(f_b);
            st->out0 = tvs_alloc_shared(p_b);
            st->out1 = tvs_alloc_shared(b_b);
            st->out2 = tvs_alloc_shared(b_b);
            st->out3 = tvs_alloc_shared(b_b);
            st->b_in0 = tvs_alloc_shared(t_b);
            st->b_in1 = tvs_alloc_shared(y_b);
            st->b_in2 = tvs_alloc_shared(f_b);
            st->b_out0 = tvs_alloc_shared(p_b);
            st->b_out1 = tvs_alloc_shared(b_b);
            st->b_out2 = tvs_alloc_shared(b_b);
            st->b_out3 = tvs_alloc_shared(b_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(p_b);
            ref1 = (float *)malloc(b_b);
            ref2 = (float *)malloc(b_b);
            ref3 = (float *)malloc(b_b);
            if (!st->in0 || !st->in1 || !st->in2 || !st->out0 || !st->out1 ||
                !st->out2 || !st->out3 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
                !st->base_ws || !ref0 || !ref1 || !ref2 || !ref3) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "OOM preparing lomb_scargle");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *times = (float *)st->in0.contents;
            float *vals = (float *)st->in1.contents;
            float *freqs = (float *)st->in2.contents;
            double tc = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                tc += 0.05 + 0.15 * tvs_u01(&rng);
                times[i] = (float)tc;
            }
            for (uint32_t k = 0u; k < F; k++) {
                // Non-uniform angular frequencies
                double u = (double)(k + 1u) / (double)F;
                freqs[k] = (float)(0.25 + 14.0 * u + 0.07 * sin(3.0 * u));
            }
            for (uint32_t b = 0u; b < B; b++) {
                uint32_t pk = (b * 13u + F / 3u) % F;
                double om = (double)freqs[pk];
                double om2 = (double)freqs[(pk + F / 5u) % F];
                float *yb = vals + (size_t)b * N;
                for (uint32_t i = 0u; i < N; i++) {
                    double t = (double)times[i];
                    yb[i] = (float)(1.8 * sin(om * t + 0.4 * (double)b) +
                                    0.6 * cos(om2 * t) + 0.25 * tvs_randn(&rng));
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, t_b);
            memcpy(st->b_in1.contents, st->in1.contents, y_b);
            memcpy(st->b_in2.contents, st->in2.contents, f_b);

            ms = bm_cpu_ts_lomb_scargle_f32(
                times, vals, NULL, freqs, ref0, ref1, ref2, ref3, &st->ls_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "ls ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
            st->has_mps = tvs_build_mps_ls(st);
        } else if (kind == TVS_HETERO_DMD) {
            if (request->dim_count != 3 && request->dim_count != 4) {
                snprintf(message, message_size,
                         "ts.hetero.dmd.f32 wants BxDxT or BxDxTxR");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t D = (uint32_t)request->dims[1];
            uint32_t T = (uint32_t)request->dims[2];
            uint32_t r = (request->dim_count == 4)
                             ? (uint32_t)request->dims[3]
                             : (D / 2u < 16u ? (D / 2u > 2u ? D / 2u : 2u) : 16u);
            if (D < 2u || D > BM_TS_MAX_DMD_DIM || T < 8u || r < 1u ||
                r > D || r > T - 1u || r > BM_TS_MAX_DMD_RANK) {
                snprintf(message, message_size,
                         "invalid dmd dims %ux%ux%u (r=%u)", B, D, T, r);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            const uint32_t H = 16u;
            const uint32_t M = T - 1u;
            const uint32_t P = D < M ? D : M;
            st->dmd_p = (bm_ts_dmd_params){
                .batch = B, .dim = D, .len = T, .rank = r, .horizon = H,
                .mode = BM_TS_DMD_EXACT, .delay_len = 0u,
                .dt = 0.05f, .sv_tol = 1e-5f, .threads = 0u, .flags = 0u
            };
            // Query exact LAPACK workspace sizes for sgesdd_ and sgeev_
            {
                char jz = 'S', jn = 'N';
                __LAPACK_int mi = (__LAPACK_int)D, ni = (__LAPACK_int)M;
                __LAPACK_int pi = (__LAPACK_int)P, ri = (__LAPACK_int)r;
                __LAPACK_int lq = -1, ld1 = 1, info = 0;
                float q1 = 0.0f, q2 = 0.0f, dummy = 0.0f;
                __LAPACK_int idummy = 0;
                sgesdd_(&jz, &mi, &ni, &dummy, &mi, &dummy, &dummy, &mi,
                        &dummy, &pi, &q1, &lq, &idummy, &info);
                sgeev_(&jn, &jn, &ri, &dummy, &ri, &dummy, &dummy,
                       &dummy, &ld1, &dummy, &ld1, &q2, &lq, &info);
                st->lap_lwork_svd = (q1 > 64.0f) ? (__LAPACK_int)q1 + 16 : 64;
                st->lap_lwork_eig = (q2 > 64.0f) ? (__LAPACK_int)q2 + 16 : 64;
            }
            const size_t lap_thr_b =
                ((2u * (size_t)D * M + (size_t)D * P + (size_t)P * M + (size_t)P +
                  (size_t)D * r + 2u * (size_t)r * r + 4u * (size_t)r + (size_t)D +
                  (size_t)st->lap_lwork_svd + (size_t)st->lap_lwork_eig) * sizeof(float) +
                 (size_t)(8u * P + 16u) * sizeof(__LAPACK_int) + 128u) & ~(size_t)63u;
            const size_t gcd_thr_b =
                ((2u * (size_t)D * M + (size_t)D * P + (size_t)P * P + (size_t)P +
                  (size_t)D * r + 2u * (size_t)r * r + 4u * (size_t)r + (size_t)D +
                  (size_t)M) * sizeof(double) + 128u) & ~(size_t)63u;
            const size_t thr_b = lap_thr_b > gcd_thr_b ? lap_thr_b : gcd_thr_b;
            st->lap_thr_bytes = thr_b;
            const size_t y_b = (size_t)B * D * T * sizeof(float);
            const size_t e_b = (size_t)B * r * sizeof(float);
            const size_t fc_b = (size_t)B * D * H * sizeof(float);
            const size_t ws_b = thr_b * TVS_CPU_THREADS;
            const size_t total_b = 2u * (y_b + 4u * e_b + fc_b) + 2u * e_b + fc_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "dmd exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(y_b);
            st->out0 = tvs_alloc_shared(e_b);
            st->out1 = tvs_alloc_shared(e_b);
            st->out2 = tvs_alloc_shared(e_b);
            st->out3 = tvs_alloc_shared(e_b);
            st->out4 = tvs_alloc_shared(fc_b);
            st->b_in0 = tvs_alloc_shared(y_b);
            st->b_out0 = tvs_alloc_shared(e_b);
            st->b_out1 = tvs_alloc_shared(e_b);
            st->b_out2 = tvs_alloc_shared(e_b);
            st->b_out3 = tvs_alloc_shared(e_b);
            st->b_out4 = tvs_alloc_shared(fc_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(e_b);
            ref1 = (float *)malloc(e_b);
            ref2 = (float *)malloc(fc_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->out4 || !st->b_in0 || !st->b_out0 || !st->b_out1 ||
                !st->b_out2 || !st->b_out3 || !st->b_out4 || !st->base_ws ||
                !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing dmd");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            // Synthesize rank-r exact linear damped-oscillator trajectories
            float *snaps = (float *)st->in0.contents;
            const uint32_t npairs = r / 2u;
            double *modes_c = (double *)malloc((size_t)D * r * sizeof(double));
            double *modes_s = (double *)malloc((size_t)D * r * sizeof(double));
            if (!modes_c || !modes_s) {
                free(modes_c); free(modes_s);
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM generating dmd data");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float *Y = snaps + (size_t)b * D * T;
                memset(Y, 0, (size_t)D * T * sizeof(float));
                for (uint32_t d = 0u; d < D; d++) {
                    for (uint32_t k = 0u; k < r; k++) {
                        modes_c[(size_t)d * r + k] = tvs_randn(&rng);
                        modes_s[(size_t)d * r + k] = tvs_randn(&rng);
                    }
                }
                for (uint32_t p = 0u; p < npairs; p++) {
                    double dec = exp(-0.002 * (double)(p + 1u));
                    double om = 0.08 + 0.17 * (double)p + 0.003 * (double)(b % 17u);
                    double amp = 1.0 / (1.0 + 0.15 * (double)p);
                    double cr = 1.0, ci = 0.0;
                    double dr = dec * cos(om), di = dec * sin(om);
                    for (uint32_t t = 0u; t < T; t++) {
                        for (uint32_t d = 0u; d < D; d++) {
                            Y[(size_t)d * T + t] +=
                                (float)(amp * (modes_c[(size_t)d * r + p] * cr -
                                               modes_s[(size_t)d * r + p] * ci));
                        }
                        double nr = cr * dr - ci * di;
                        double ni = cr * di + ci * dr;
                        cr = nr; ci = ni;
                    }
                }
                if ((r & 1u) != 0u) {
                    double lam = 0.992 - 0.001 * (double)(b % 7u);
                    double pw = 1.0;
                    for (uint32_t t = 0u; t < T; t++) {
                        for (uint32_t d = 0u; d < D; d++) {
                            Y[(size_t)d * T + t] += (float)(modes_c[(size_t)d * r + npairs] * pw);
                        }
                        pw *= lam;
                    }
                }
            }
            free(modes_c); free(modes_s);
            memcpy(st->b_in0.contents, st->in0.contents, y_b);

            ms = bm_cpu_ts_dmd_f32(snaps, ref0, ref1, NULL, NULL, NULL, ref2,
                                   NULL, &st->dmd_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "dmd ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
        } else if (kind == TVS_HETERO_ETS) {
            if (request->dim_count != 2 && request->dim_count != 3) {
                snprintf(message, message_size,
                         "ts.hetero.ets.f32 wants BxT or BxTxSeason");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t T = (uint32_t)request->dims[1];
            uint32_t m = (request->dim_count == 3)
                             ? (uint32_t)request->dims[2]
                             : (T >= 24u ? 12u : (T / 2u));
            if (T < 8u || T > BM_TS_MAX_SERIES_LEN || m < 2u ||
                m > BM_TS_MAX_ETS_SEASON || 2u * m > T) {
                snprintf(message, message_size,
                         "invalid ets dims %ux%u (m=%u)", B, T, m);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            const uint32_t H = 12u;
            const uint32_t G = 128u;
            st->ets_p = (bm_ts_ets_params){
                .batch = B, .len = T, .horizon = H, .season_len = m,
                .model = BM_TS_ETS_AAdA, .optimize = 1u, .grid_size = G,
                .nm_iters = 0u, .alpha = 0.0f, .beta = 0.0f, .gamma = 0.0f,
                .phi = 0.0f, .threads = 0u, .flags = 0u
            };
            const size_t y_b = (size_t)B * T * sizeof(float);
            const size_t hp_b = (size_t)B * 4u * sizeof(float);
            const size_t b_b = (size_t)B * sizeof(float);
            const size_t h_b = (size_t)B * H * sizeof(float);
            const size_t ws_b = (size_t)G * 4u * sizeof(float);
            const size_t total_b = 2u * (y_b + hp_b + 2u * b_b + 2u * h_b) +
                                   b_b + 2u * h_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "ets exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(y_b);
            st->out0 = tvs_alloc_shared(hp_b);
            st->out1 = tvs_alloc_shared(b_b);
            st->out2 = tvs_alloc_shared(b_b);
            st->out3 = tvs_alloc_shared(h_b);
            st->out4 = tvs_alloc_shared(h_b);
            st->b_in0 = tvs_alloc_shared(y_b);
            st->b_out0 = tvs_alloc_shared(hp_b);
            st->b_out1 = tvs_alloc_shared(b_b);
            st->b_out2 = tvs_alloc_shared(b_b);
            st->b_out3 = tvs_alloc_shared(h_b);
            st->b_out4 = tvs_alloc_shared(h_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            ref0 = (float *)malloc(b_b);
            ref1 = (float *)malloc(h_b);
            ref2 = (float *)malloc(h_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->out4 || !st->b_in0 || !st->b_out0 || !st->b_out1 ||
                !st->b_out2 || !st->b_out3 || !st->b_out4 || !st->base_ws ||
                !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM preparing ets");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *ghp = (float *)st->base_ws;
            for (uint32_t g = 0u; g < G; g++) {
                tvs_ets_cand(g, &ghp[g * 4u + 0u], &ghp[g * 4u + 1u],
                             &ghp[g * 4u + 2u], &ghp[g * 4u + 3u]);
            }
            float *y = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float *yb = y + (size_t)b * T;
                double lv = 50.0 + 10.0 * tvs_u01(&rng);
                double tr = 0.08 + 0.05 * tvs_u01(&rng);
                double amp = 4.0 + 3.0 * tvs_u01(&rng);
                double ph = TVS_TWO_PI * tvs_u01(&rng);
                for (uint32_t t = 0u; t < T; t++) {
                    double seas = amp * sin(TVS_TWO_PI * (double)t / (double)m + ph);
                    yb[t] = (float)(lv + tr * (double)t + seas + 0.65 * tvs_randn(&rng));
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, y_b);

            ms = bm_cpu_ts_ets_f32(y, NULL, NULL, ref0, NULL, ref1, ref2,
                                   NULL, NULL, &st->ets_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "ets ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
        } else {
            // TVS_HETERO_ACF_STL
            if (request->dim_count != 2 && request->dim_count != 3) {
                snprintf(message, message_size,
                         "ts.hetero.acf_stl.f32 wants BxN or BxNxLag");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t N = (uint32_t)request->dims[1];
            uint32_t L = (request->dim_count == 3)
                             ? (uint32_t)request->dims[2]
                             : (N / 4u < 64u ? N / 4u : 64u);
            if (N < 16u || N > BM_TS_MAX_SERIES_LEN || L < 1u || L >= N) {
                snprintf(message, message_size,
                         "invalid acf_stl dims %ux%u (L=%u)", B, N, L);
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            uint32_t period = (N >= 96u) ? 24u : (N / 4u >= 4u ? (N / 4u) : 4u);
            uint32_t twin = (N >= 39u) ? 37u : ((N - 1u) | 1u);
            if (twin < 3u) twin = 3u;
            st->as_p = (bm_ts_acf_stl_params){
                .batch = B, .len = N, .max_lag = L, .unbiased = 0u,
                .period = period, .trend_window = twin, .seasonal_window = 7u,
                .loess_degree = 1u, .inner_iters = 2u, .outer_iters = 2u,
                .threads = 0u, .flags = 0u
            };
            uint32_t fft_n = 0u;
            uint32_t fft_lg = tvs_next_pow2_log(2u * N, &fft_n);
            const size_t x_b = (size_t)B * N * sizeof(float);
            const size_t l_b = (size_t)B * (L + 1u) * sizeof(float);
            const size_t thr_b = ((8u * (size_t)N + 3u * (size_t)(L + 1u)) * sizeof(double) +
                                  2u * (size_t)fft_n * sizeof(float) + 128u) & ~(size_t)63u;
            const size_t ws_b = thr_b * TVS_CPU_THREADS;
            const size_t total_b = 2u * (4u * x_b + 2u * l_b) + 3u * x_b + 2u * l_b + ws_b;
            if (total_b > TVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "acf_stl exceeds 6 GiB RAM cap");
                tvs_state_free(st);
                return BM_ERR_ARG;
            }
            st->in0 = tvs_alloc_shared(x_b);
            st->out0 = tvs_alloc_shared(l_b);
            st->out1 = tvs_alloc_shared(l_b);
            st->out2 = tvs_alloc_shared(x_b);
            st->out3 = tvs_alloc_shared(x_b);
            st->out4 = tvs_alloc_shared(x_b);
            st->b_in0 = tvs_alloc_shared(x_b);
            st->b_out0 = tvs_alloc_shared(l_b);
            st->b_out1 = tvs_alloc_shared(l_b);
            st->b_out2 = tvs_alloc_shared(x_b);
            st->b_out3 = tvs_alloc_shared(x_b);
            st->b_out4 = tvs_alloc_shared(x_b);
            st->base_ws = malloc(ws_b);
            st->base_ws_bytes = ws_b;
            st->fft_setup = vDSP_create_fftsetup(fft_lg, kFFTRadix2);
            st->fft_log2n = fft_lg;
            st->fft_n = fft_n;
            ref0 = (float *)malloc(l_b);
            ref1 = (float *)malloc(l_b);
            ref2 = (float *)malloc(x_b);
            ref3 = (float *)malloc(x_b);
            ref4 = (float *)malloc(x_b);
            if (!st->in0 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->out4 || !st->b_in0 || !st->b_out0 || !st->b_out1 ||
                !st->b_out2 || !st->b_out3 || !st->b_out4 || !st->base_ws ||
                !st->fft_setup || !ref0 || !ref1 || !ref2 || !ref3 || !ref4) {
                free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
                snprintf(message, message_size, "OOM preparing acf_stl");
                tvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *x = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float *xb = x + (size_t)b * N;
                double slope = 0.008 + 0.004 * tvs_u01(&rng);
                double ph = TVS_TWO_PI * tvs_u01(&rng);
                double ar = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    ar = 0.65 * ar + 0.45 * tvs_randn(&rng);
                    double tr = 2.0 + slope * (double)i + 1.5 * sin(0.005 * (double)i);
                    double se = 3.2 * sin(TVS_TWO_PI * (double)i / (double)period + ph);
                    double spike = (i == N / 3u) ? 9.0 : 0.0;
                    xb[i] = (float)(tr + se + ar + spike);
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, x_b);

            ms = bm_cpu_ts_acf_stl_f32(x, NULL, ref0, ref1, NULL, ref2, ref3,
                                       ref4, &st->as_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
                snprintf(message, message_size, "acf_stl ref failed (%d)", (int)ms);
                tvs_state_free(st);
                return ms;
            }
        }

        // -------------------------------------------------------------------
        // Independent Verifier Block (--corrupt ours|base MUST exit 1!)
        // -------------------------------------------------------------------
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == TVS_GPU_MP) {
                    const uint32_t B = st->mp_p.batch, N = st->mp_p.len_a;
                    const uint32_t m = st->mp_p.window, L = N - m + 1u;
                    const uint32_t excl = st->mp_p.excl_zone > 0u ? st->mp_p.excl_zone : (m / 4u);
                    const float *x = (const float *)(is_ours ? st->in0.contents : st->b_in0.contents);
                    float *po = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *io = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) po[0] = NAN;
                    int ok = 1;
                    double max_d = 0.0, max_idx_err = 0.0;
                    for (uint32_t b = 0u; b < B && ok; b++) {
                        const float *xb = x + (size_t)b * N;
                        const float *pb = po + (size_t)b * L;
                        const float *rb = ref0 + (size_t)b * L;
                        const uint32_t *ib = io + (size_t)b * L;
                        const uint32_t *rib = ref_u0 + (size_t)b * L;
                        for (uint32_t i = 0u; i < L; i++) {
                            if (!isfinite(pb[i]) || ib[i] >= L) { ok = 0; break; }
                            uint32_t gap = (ib[i] > i) ? (ib[i] - i) : (i - ib[i]);
                            if (gap <= excl) { ok = 0; break; }
                            double d = fabs((double)pb[i] - (double)rb[i]);
                            if (d > max_d) max_d = d;
                            if (ib[i] != rib[i]) {
                                double zd = tvs_exact_zdist(xb, i, ib[i], m);
                                double ie = fabs(zd - (double)rb[i]);
                                if (ie > max_idx_err) max_idx_err = ie;
                            }
                        }
                    }
                    ok = ok && (max_d < 5e-3) && (max_idx_err < 5e-3);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "max_d=%.2e idx_e=%.2e", max_d, max_idx_err);
                } else if (kind == TVS_HETERO_PELT) {
                    const uint32_t B = st->pelt_p.batch, max_cps = st->pelt_p.max_cps;
                    uint32_t *cp = (uint32_t *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *nc = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *co = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    if (do_corrupt) co[0] = NAN;
                    int ok_c = 0; double rc = 0.0;
                    tvs_check_f32_arr(co, ref0, B, 2e-4, &ok_c, &rc);
                    uint32_t exact_s = 0u;
                    for (uint32_t b = 0u; b < B; b++) {
                        if (nc[b] == ref_u1[b]) {
                            uint32_t keep = nc[b] < max_cps ? nc[b] : max_cps;
                            if (keep == 0u ||
                                memcmp(cp + (size_t)b * max_cps,
                                       ref_u0 + (size_t)b * max_cps,
                                       (size_t)keep * sizeof(uint32_t)) == 0) {
                                exact_s++;
                            }
                        }
                    }
                    int ok = ok_c && (exact_s == B);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "exact=%u/%u cost=%.2e", exact_s, B, rc);
                } else if (kind == TVS_HETERO_LS) {
                    const uint32_t B = st->ls_p.batch, F = st->ls_p.n_freqs;
                    float *po = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *pf = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *pp = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    float *fa = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    if (do_corrupt) po[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0;
                    tvs_check_f32_arr(po, ref0, (size_t)B * F, 2e-4, &p0, &r0);
                    tvs_check_f32_arr(pf, ref1, B, 2e-4, &p1, &r1);
                    tvs_check_f32_arr(pp, ref2, B, 2e-4, &p2, &r2);
                    tvs_check_f32_arr(fa, ref3, B, 2e-3, &p3, &r3);
                    *pass_out = p0 && p1 && p2 && p3;
                    snprintf(chk, chk_sz, "P=%.2e pk=%.2e fap=%.2e", r0, r2, r3);
                } else if (kind == TVS_HETERO_DMD) {
                    const uint32_t B = st->dmd_p.batch, D = st->dmd_p.dim;
                    const uint32_t r = st->dmd_p.rank, H = st->dmd_p.horizon;
                    float *er = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *ei = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *fc = (float *)(is_ours ? st->out4.contents : st->b_out4.contents);
                    if (do_corrupt) fc[0] = NAN;
                    int pfc = 0; double rfc = 0.0;
                    tvs_check_f32_arr(fc, ref2, (size_t)B * D * H, 1e-3, &pfc, &rfc);
                    // Order-invariant complex eigenvalue matching per series
                    int peig = 1;
                    double max_e = 0.0;
                    for (uint32_t b = 0u; b < B && peig; b++) {
                        const float *gr = er + (size_t)b * r;
                        const float *gi = ei + (size_t)b * r;
                        const float *rr = ref0 + (size_t)b * r;
                        const float *ri = ref1 + (size_t)b * r;
                        for (uint32_t k = 0u; k < r; k++) {
                            if (!isfinite(gr[k]) || !isfinite(gi[k])) { peig = 0; break; }
                            double best = DBL_MAX;
                            for (uint32_t j = 0u; j < r; j++) {
                                double d = hypot((double)gr[k] - (double)rr[j],
                                                 (double)gi[k] - (double)ri[j]);
                                if (d < best) best = d;
                            }
                            if (best > max_e) max_e = best;
                        }
                    }
                    peig = peig && (max_e < 2e-3);
                    *pass_out = pfc && peig;
                    snprintf(chk, chk_sz, "eig=%.2e fc=%.2e", max_e, rfc);
                } else if (kind == TVS_HETERO_ETS) {
                    const uint32_t B = st->ets_p.batch, H = st->ets_p.horizon;
                    float *so = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *fo = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    float *vo = (float *)(is_ours ? st->out4.contents : st->b_out4.contents);
                    if (do_corrupt) fo[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, mono = 1;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    tvs_check_f32_arr(so, ref0, B, 2e-3, &p0, &r0);
                    tvs_check_f32_arr(fo, ref1, (size_t)B * H, 2e-3, &p1, &r1);
                    tvs_check_f32_arr(vo, ref2, (size_t)B * H, 5e-3, &p2, &r2);
                    for (uint32_t b = 0u; b < B && mono; b++) {
                        for (uint32_t h = 1u; h < H; h++) {
                            if (vo[(size_t)b * H + h] + 1e-6f < vo[(size_t)b * H + h - 1u]) {
                                mono = 0; break;
                            }
                        }
                    }
                    *pass_out = p0 && p1 && p2 && mono;
                    snprintf(chk, chk_sz, "sse=%.2e fc=%.2e var=%.2e", r0, r1, r2);
                } else {
                    const uint32_t B = st->as_p.batch, N = st->as_p.len;
                    const uint32_t L = st->as_p.max_lag;
                    const float *x = (const float *)(is_ours ? st->in0.contents : st->b_in0.contents);
                    float *ao = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *po = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *to = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    float *so = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    float *ro = (float *)(is_ours ? st->out4.contents : st->b_out4.contents);
                    if (do_corrupt) ao[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, add_ok = 1;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0, r3 = 0.0, r4 = 0.0;
                    tvs_check_f32_arr(ao, ref0, (size_t)B * (L + 1u), 5e-4, &p0, &r0);
                    tvs_check_f32_arr(po, ref1, (size_t)B * (L + 1u), 1e-3, &p1, &r1);
                    tvs_check_f32_arr(to, ref2, (size_t)B * N, 1e-3, &p2, &r2);
                    tvs_check_f32_arr(so, ref3, (size_t)B * N, 2e-3, &p3, &r3);
                    tvs_check_f32_arr(ro, ref4, (size_t)B * N, 2e-3, &p4, &r4);
                    for (size_t i = 0u; i < (size_t)B * N; i++) {
                        if (fabsf((to[i] + so[i] + ro[i]) - x[i]) > 1e-4f * (1.0f + fabsf(x[i]))) {
                            add_ok = 0; break;
                        }
                    }
                    *pass_out = p0 && p1 && p2 && p3 && p4 && add_ok;
                    snprintf(chk, chk_sz, "acf=%.2e pacf=%.2e stl=%.2e", r0, r1, r2);
                }
            };

        ms = tvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
            free(ref_u0); free(ref_u1);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            tvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify & trial every baseline candidate
        tvs_cand cands[TVS_MAX_CANDS];
        int ncands = 0;
        if (kind == TVS_GPU_MP) {
            cands[ncands++] = TC_VDSP_10C;
            cands[ncands++] = TC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = TC_MPSG_EX_L1;
                cands[ncands++] = TC_MPSG_EX_L0;
            }
        } else if (kind == TVS_HETERO_PELT) {
            cands[ncands++] = TC_GCD_10C;
            if (st->pelt_p.cost == BM_TS_PELT_GAUSSIAN) {
                cands[ncands++] = TC_VFORCE_10C;
            }
        } else if (kind == TVS_HETERO_LS) {
            cands[ncands++] = TC_CBLAS_10C;
            cands[ncands++] = TC_VFORCE_10C;
            cands[ncands++] = TC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = TC_MPSG_EX_L1;
                cands[ncands++] = TC_MPSG_EX_L0;
                cands[ncands++] = TC_MPSG_L1;
                cands[ncands++] = TC_MPSG_L0;
            }
        } else if (kind == TVS_HETERO_DMD) {
            cands[ncands++] = TC_LAPACK_10C;
            cands[ncands++] = TC_GCD_10C;
        } else if (kind == TVS_HETERO_ETS) {
            cands[ncands++] = TC_GCD_10C;
        } else {
            cands[ncands++] = TC_VDSP_10C;
            cands[ncands++] = TC_GCD_10C;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            tvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = tvs_run_base_cand(st, c);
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
                           (bm_cpu_now_ns() - w0 < TVS_TRIAL_WARM_NS && wr < 3)) {
                        if (tvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[TVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < TVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (tvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, TVS_TRIAL_SAMPLES, sizeof(double), tvs_cmp_double);
                        med_ns = samples[TVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = tvs_cand_name(c);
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
            double sh = isfinite(med_ns) ? tvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2); free(ref3); free(ref4);
        free(ref_u0); free(ref_u1);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            tvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 tvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == TVS_GPU_MP) {
            double b = (double)st->mp_p.batch, n = (double)st->mp_p.len_a;
            double l = (double)(st->mp_p.len_a - st->mp_p.window + 1u);
            pair->bytes = b * (n + 2.0 * l) * 4.0;
            pair->flops = b * 0.5 * l * l * 6.0;
        } else if (kind == TVS_HETERO_PELT) {
            double b = (double)st->pelt_p.batch, n = (double)st->pelt_p.len;
            pair->bytes = b * (n + 66.0) * 4.0;
            pair->flops = b * n * 180.0;
        } else if (kind == TVS_HETERO_LS) {
            double b = (double)st->ls_p.batch, n = (double)st->ls_p.len;
            double f = (double)st->ls_p.n_freqs;
            pair->bytes = (n + f + b * (n + f + 3.0)) * 4.0;
            pair->flops = b * n * f * 12.0;
        } else if (kind == TVS_HETERO_DMD) {
            double b = (double)st->dmd_p.batch, d = (double)st->dmd_p.dim;
            double t = (double)st->dmd_p.len, r = (double)st->dmd_p.rank;
            double h = (double)st->dmd_p.horizon;
            pair->bytes = b * (d * t + 4.0 * r + d * h) * 4.0;
            pair->flops = b * (4.0 * d * d * t + 14.0 * d * d * d + 20.0 * r * r * r);
        } else if (kind == TVS_HETERO_ETS) {
            double b = (double)st->ets_p.batch, t = (double)st->ets_p.len;
            double h = (double)st->ets_p.horizon, g = (double)st->ets_p.grid_size;
            pair->bytes = b * (t + 6.0 + 2.0 * h) * 4.0;
            pair->flops = b * g * t * 14.0;
        } else {
            double b = (double)st->as_p.batch, n = (double)st->as_p.len;
            double l = (double)st->as_p.max_lag;
            pair->bytes = b * (4.0 * n + 2.0 * (l + 1.0)) * 4.0;
            pair->flops = b * (2.0 * n * l + n * 280.0);
        }

        pair->calls = 1u;
        pair->state = st;
        pair->sample = tvs_sample;
        pair->release = tvs_state_free;
        return BM_OK;
    }
}
