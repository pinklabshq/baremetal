// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/comm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_MAX_RAM_BYTES (6ull << 30)
#define CVS_PI 3.14159265358979323846
#define CVS_QAM_CHUNK 512u

typedef enum cvs_kind {
    CVS_HETERO_OFDM = 0,
    CVS_HETERO_QAM = 1,
    CVS_GPU_MIMO = 2,
    CVS_HETERO_MIMO = 3,
    CVS_HETERO_LDPC = 4,
    CVS_HETERO_POLAR = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_VDSP_10C = 0,
    CC_VDSP_1T = 1,
    CC_VFORCE_10C = 2,
    CC_GCD_10C = 3,
    CC_GCD_1T = 4,
    CC_LAPACK_10C = 5,
    CC_LAPACK_1T = 6,
    CC_MPSG_L1 = 7,
    CC_MPSG_L0 = 8,
    CC_MPSG_EX_L1 = 9,
    CC_MPSG_EX_L0 = 10,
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

static inline int is_mpsg_cand(cvs_cand c)
{
    return c >= CC_MPSG_L1 && c <= CC_MPSG_EX_L0;
}

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_gauss(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * CVS_PI * u2);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_cvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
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

static inline uint32_t get_bit_u8(const uint8_t *buf, uint32_t idx)
{
    return (buf[idx >> 3u] >> (idx & 7u)) & 1u;
}

static inline void set_bit_u8(uint8_t *buf, uint32_t idx, uint32_t bit)
{
    if (bit) {
        buf[idx >> 3u] |= (uint8_t)(1u << (idx & 7u));
    } else {
        buf[idx >> 3u] &= (uint8_t)~(1u << (idx & 7u));
    }
}

// Strict && check across 100% of elements against pure-double reference.
static void check_f32_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs_scale, int *pass,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i];
        const double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        const double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        const double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    const double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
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
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void cvs_mps_args_clear(cvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int cvs_bundle_compile(cvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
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
    for (NSUInteger i = 0u; i < feeds.count; i++) {
        fdict[feeds[i]] = feed_types[i];
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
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
    return (b->g != nil);
}

static NSArray<MPSGraphTensorData *> *cvs_map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src_t,
    NSArray<MPSGraphTensorData *> *src_d)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *wt in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src_t.count; i++) {
            if (src_t[i] == wt) {
                found = src_d[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void cvs_build_args(const cvs_mps_bundle *b,
                           NSArray<MPSGraphTensorData *> *in_vals,
                           NSArray<MPSGraphTensorData *> *out_vals,
                           cvs_mps_args *dst)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = in_vals[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = out_vals[i];
    }
    dst->feeds = fd;
    dst->results = rd;
    dst->ex_l1_in = b->ex_l1
                        ? cvs_map_order(b->ex_l1.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l1_out = b->ex_l1
                         ? cvs_map_order(b->ex_l1.targetTensors, b->target_order, out_vals)
                         : nil;
    dst->ex_l0_in = b->ex_l0
                        ? cvs_map_order(b->ex_l0.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l0_out = b->ex_l0
                         ? cvs_map_order(b->ex_l0.targetTensors, b->target_order, out_vals)
                         : nil;
}

static bm_status cvs_encode_bundle(MPSCommandBuffer *mcb,
                                   const cvs_mps_bundle *b,
                                   const cvs_mps_args *a, cvs_cand c)
{
    if (c == CC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == CC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == CC_MPSG_EX_L1) {
        if (!b->ex_l1 || !a->ex_l1_in || !a->ex_l1_out) return BM_ERR_UNSUPPORTED;
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
        return BM_OK;
    }
    if (!b->ex_l0 || !a->ex_l0_in || !a->ex_l0_out) return BM_ERR_UNSUPPORTED;
    [b->ex_l0 encodeToCommandBuffer:mcb
                        inputsArray:a->ex_l0_in
                       resultsArray:a->ex_l0_out
                executionDescriptor:nil];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct cvs_state {
    cvs_kind kind;
    cvs_cand base_cand;
    bm_gpu_comm *comm;

    uint32_t d0, d1, d2;
    uint32_t n_pilots;
    uint32_t wiener_kw;
    uint32_t n_code;
    uint32_t n_bytes;
    uint32_t k_info;
    uint32_t info_bytes;

    bm_comm_ofdm_params ofdm_p;
    bm_comm_qam_params qam_p;
    bm_comm_mimo_params mimo_p;
    bm_comm_ldpc_graph ldpc_g;
    bm_gpu_comm_ldpc_graph *gpu_ldpc_g;
    int has_ldpc_g;
    bm_comm_ldpc_params ldpc_p;
    bm_comm_polar_params polar_p;

    // Ours Metal buffers
    id<MTLBuffer> o_in0, o_in1;
    id<MTLBuffer> o_out0, o_out1, o_out2, o_out3;

    // MPSGraph Metal buffers + bundle
    int has_mpsg;
    id<MTLBuffer> mg_in0, mg_in1;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2;
    cvs_mps_bundle mg_bun;
    cvs_mps_args mg_args;

    // CPU baseline input/output copies (independent of ours)
    float *b_in0, *b_in1;
    uint8_t *b_frozen;
    float *b_out0, *b_out1;
    uint8_t *b_bits0, *b_bits1, *b_u8_0;
    uint32_t *b_u32_0;

    // Pre-allocated zero-malloc baseline scratch
    FFTSetup vdsp_fft;
    uint32_t *w_p0;
    float *w_tab;
    float pam_levels[32];
    float *thr_f0;
    float *thr_f1;
    float *thr_f2;
    float *thr_f3;
    uint8_t *thr_u0;
    uint8_t *thr_u1;
    __LAPACK_float_complex *thr_c0;
    __LAPACK_float_complex *thr_c1;
} cvs_state;

static void cvs_release(void *vstate)
{
    cvs_state *st = (cvs_state *)vstate;
    if (!st) return;
    @autoreleasepool {
        if (st->gpu_ldpc_g) bm_gpu_comm_ldpc_graph_free(st->gpu_ldpc_g);
        if (st->comm) bm_gpu_comm_free(st->comm);
        if (st->has_ldpc_g) bm_comm_ldpc_graph_free(&st->ldpc_g);
        if (st->vdsp_fft) vDSP_destroy_fftsetup(st->vdsp_fft);
        st->o_in0 = nil; st->o_in1 = nil;
        st->o_out0 = nil; st->o_out1 = nil; st->o_out2 = nil; st->o_out3 = nil;
        st->mg_in0 = nil; st->mg_in1 = nil;
        st->mg_out0 = nil; st->mg_out1 = nil; st->mg_out2 = nil;
        cvs_mps_bundle_clear(&st->mg_bun);
        cvs_mps_args_clear(&st->mg_args);
        free(st->b_in0); free(st->b_in1); free(st->b_frozen);
        free(st->b_out0); free(st->b_out1);
        free(st->b_bits0); free(st->b_bits1); free(st->b_u8_0);
        free(st->b_u32_0);
        free(st->w_p0); free(st->w_tab);
        free(st->thr_f0); free(st->thr_f1); free(st->thr_f2); free(st->thr_f3);
        free(st->thr_u0); free(st->thr_u1);
        free(st->thr_c0); free(st->thr_c1);
        free(st);
    }
}

static const char *cvs_cand_name(cvs_kind k, cvs_cand c)
{
    switch (c) {
    case CC_VDSP_10C: return "vDSP_fft_zipt(10c)";
    case CC_VDSP_1T: return "vDSP_fft_zipt(1T)";
    case CC_VFORCE_10C: return "vForce+GCD(10c)";
    case CC_GCD_10C: return "GCD(10c)";
    case CC_GCD_1T: return "scalar(1T)";
    case CC_LAPACK_10C: return "LAPACK_cpotrf(10c)";
    case CC_LAPACK_1T: return "LAPACK_cpotrf(1T)";
    case CC_MPSG_L1: return k == CVS_HETERO_OFDM ? "MPSG_L1.ev" : "MPSG_L1.ev";
    case CC_MPSG_L0: return "MPSG_L0.ev";
    case CC_MPSG_EX_L1: return "MPSG_exL1.ev";
    case CC_MPSG_EX_L0: return "MPSG_exL0.ev";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Wiener LMMSE Table Helper (FP32 for baselines, FP64 for reference)
// ---------------------------------------------------------------------------

static void build_wiener_f32(uint32_t n_fft, uint32_t spacing, uint32_t offset,
                             uint32_t n_pilots, float noise_var, float corr_bw,
                             uint32_t *p0_out, float *w_out, uint32_t *kw_out)
{
    const uint32_t kw = n_pilots < BM_COMM_OFDM_WIENER_TAPS
                            ? n_pilots
                            : BM_COMM_OFDM_WIENER_TAPS;
    *kw_out = kw;
    const float bw = corr_bw > 0.0f ? corr_bw : 1.5f * (float)spacing;
    const float inv_2bw2 = 0.5f / (bw * bw);
    const float reg = noise_var > 1.0e-7f ? noise_var : 1.0e-7f;

    for (uint32_t k = 0u; k < n_fft; k++) {
        uint32_t p_near = 0u;
        if (k > offset) {
            p_near = (k - offset) / spacing;
            if (p_near >= n_pilots) p_near = n_pilots - 1u;
        }
        int p0 = (int)p_near - (int)(kw / 2u - 1u);
        if (p0 < 0) p0 = 0;
        if ((uint32_t)p0 + kw > n_pilots) p0 = (int)(n_pilots - kw);
        p0_out[k] = (uint32_t)p0;

        float L[BM_COMM_OFDM_WIENER_TAPS][BM_COMM_OFDM_WIENER_TAPS];
        float r[BM_COMM_OFDM_WIENER_TAPS];
        for (uint32_t i = 0u; i < kw; i++) {
            const float ki = (float)(offset + ((uint32_t)p0 + i) * spacing);
            const float dk = (float)k - ki;
            r[i] = expf(-dk * dk * inv_2bw2);
            for (uint32_t j = 0u; j <= i; j++) {
                const float kj = (float)(offset + ((uint32_t)p0 + j) * spacing);
                const float d = ki - kj;
                float val = expf(-d * d * inv_2bw2);
                if (i == j) val += reg;
                for (uint32_t t = 0u; t < j; t++) val -= L[i][t] * L[j][t];
                if (i == j) {
                    L[i][i] = sqrtf(val > 1.0e-20f ? val : 1.0e-20f);
                } else {
                    L[i][j] = val / L[j][j];
                }
            }
        }
        for (uint32_t i = 0u; i < kw; i++) {
            float s = r[i];
            for (uint32_t t = 0u; t < i; t++) s -= L[i][t] * r[t];
            r[i] = s / L[i][i];
        }
        for (int i = (int)kw - 1; i >= 0; i--) {
            float s = r[i];
            for (uint32_t t = (uint32_t)i + 1u; t < kw; t++) s -= L[t][i] * r[t];
            r[i] = s / L[i][i];
        }
        float *wk = w_out + (size_t)k * kw;
        for (uint32_t i = 0u; i < kw; i++) wk[i] = r[i];
    }
}

static void build_wiener_f64(uint32_t n_fft, uint32_t spacing, uint32_t offset,
                             uint32_t n_pilots, double noise_var, double corr_bw,
                             uint32_t *p0_out, double *w_out, uint32_t *kw_out)
{
    const uint32_t kw = n_pilots < BM_COMM_OFDM_WIENER_TAPS
                            ? n_pilots
                            : BM_COMM_OFDM_WIENER_TAPS;
    *kw_out = kw;
    const double bw = corr_bw > 0.0 ? corr_bw : 1.5 * (double)spacing;
    const double inv_2bw2 = 0.5 / (bw * bw);
    const double reg = noise_var > 1.0e-7 ? noise_var : 1.0e-7;

    for (uint32_t k = 0u; k < n_fft; k++) {
        uint32_t p_near = 0u;
        if (k > offset) {
            p_near = (k - offset) / spacing;
            if (p_near >= n_pilots) p_near = n_pilots - 1u;
        }
        int p0 = (int)p_near - (int)(kw / 2u - 1u);
        if (p0 < 0) p0 = 0;
        if ((uint32_t)p0 + kw > n_pilots) p0 = (int)(n_pilots - kw);
        p0_out[k] = (uint32_t)p0;

        double L[BM_COMM_OFDM_WIENER_TAPS][BM_COMM_OFDM_WIENER_TAPS];
        double r[BM_COMM_OFDM_WIENER_TAPS];
        for (uint32_t i = 0u; i < kw; i++) {
            const double ki = (double)(offset + ((uint32_t)p0 + i) * spacing);
            const double dk = (double)k - ki;
            r[i] = exp(-dk * dk * inv_2bw2);
            for (uint32_t j = 0u; j <= i; j++) {
                const double kj = (double)(offset + ((uint32_t)p0 + j) * spacing);
                const double d = ki - kj;
                double val = exp(-d * d * inv_2bw2);
                if (i == j) val += reg;
                for (uint32_t t = 0u; t < j; t++) val -= L[i][t] * L[j][t];
                if (i == j) {
                    L[i][i] = sqrt(val > 1.0e-20 ? val : 1.0e-20);
                } else {
                    L[i][j] = val / L[j][j];
                }
            }
        }
        for (uint32_t i = 0u; i < kw; i++) {
            double s = r[i];
            for (uint32_t t = 0u; t < i; t++) s -= L[i][t] * r[t];
            r[i] = s / L[i][i];
        }
        for (int i = (int)kw - 1; i >= 0; i--) {
            double s = r[i];
            for (uint32_t t = (uint32_t)i + 1u; t < kw; t++) s -= L[t][i] * r[t];
            r[i] = s / L[i][i];
        }
        double *wk = w_out + (size_t)k * kw;
        for (uint32_t i = 0u; i < kw; i++) wk[i] = r[i];
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Builders (Cases 1..6)
// ---------------------------------------------------------------------------

// 1. MPSGraph OFDM RX: CP-strip + unitary FFT + pilot LS + Wiener LMMSE + 1-tap MMSE EQ
static int build_mpsg_ofdm(uint32_t B, uint32_t n_fft, uint32_t cp_len,
                           uint32_t spacing, uint32_t offset, uint32_t n_pilots,
                           uint32_t kw, const uint32_t *w_p0, const float *w_tab,
                           float nv, id<MTLBuffer> brx, id<MTLBuffer> bpref,
                           id<MTLBuffer> bout, cvs_mps_bundle *bun,
                           cvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    const uint32_t sym_s = n_fft + cp_len;
    NSArray<NSNumber *> *sh_rx = @[ @(B), @(sym_s) ];
    NSArray<NSNumber *> *sh_pr = @[ @(n_pilots) ];
    NSArray<NSNumber *> *sh_eq = @[ @(B), @(n_fft) ];

    MPSGraphTensor *trx = [g placeholderWithShape:sh_rx
                                         dataType:MPSDataTypeComplexFloat32
                                             name:@"rx"];
    MPSGraphTensor *tpref = [g placeholderWithShape:sh_pr
                                           dataType:MPSDataTypeComplexFloat32
                                               name:@"pref"];

    // Strip cyclic prefix & run unitary forward FFT
    MPSGraphTensor *x_ncp = [g sliceTensor:trx dimension:1 start:(NSInteger)cp_len
                                    length:(NSInteger)n_fft name:nil];
    MPSGraphFFTDescriptor *fwd = [MPSGraphFFTDescriptor descriptor];
    fwd.inverse = NO;
    fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *Yf_raw = [g fastFourierTransformWithTensor:x_ncp axes:@[ @1 ]
                                                    descriptor:fwd name:nil];
    MPSGraphTensor *c_invsn = [g constantWithScalar:1.0 / sqrt((double)n_fft)
                                           dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Yr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:Yf_raw name:nil]
                                            secondaryTensor:c_invsn name:nil];
    MPSGraphTensor *Yi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:Yf_raw name:nil]
                                            secondaryTensor:c_invsn name:nil];

    // Gather pilot subcarriers [B, n_pilots]
    int32_t *pidx = (int32_t *)malloc((size_t)n_pilots * sizeof(int32_t));
    int32_t *widx = (int32_t *)malloc((size_t)n_fft * kw * sizeof(int32_t));
    if (!pidx || !widx) { free(pidx); free(widx); return 0; }
    for (uint32_t p = 0u; p < n_pilots; p++) pidx[p] = (int32_t)(offset + p * spacing);
    for (uint32_t k = 0u; k < n_fft; k++) {
        for (uint32_t t = 0u; t < kw; t++) {
            widx[(size_t)k * kw + t] = (int32_t)(w_p0[k] + t);
        }
    }
    MPSGraphTensor *t_pidx = [g constantWithData:[NSData dataWithBytes:pidx
                                                                length:(size_t)n_pilots * 4u]
                                           shape:@[ @(n_pilots) ]
                                        dataType:MPSDataTypeInt32];
    MPSGraphTensor *t_widx = [g constantWithData:[NSData dataWithBytes:widx
                                                                length:(size_t)n_fft * kw * 4u]
                                           shape:@[ @(n_fft * kw) ]
                                        dataType:MPSDataTypeInt32];
    MPSGraphTensor *t_wtab = [g constantWithData:[NSData dataWithBytes:w_tab
                                                                length:(size_t)n_fft * kw * 4u]
                                           shape:@[ @1, @(n_fft), @(kw) ]
                                        dataType:MPSDataTypeFloat32];
    free(pidx); free(widx);

    MPSGraphTensor *Ypr = [g gatherWithUpdatesTensor:Yr indicesTensor:t_pidx
                                                axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *Ypi = [g gatherWithUpdatesTensor:Yi indicesTensor:t_pidx
                                                axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *Xr = [g reshapeTensor:[g realPartOfTensor:tpref name:nil]
                                withShape:@[ @1, @(n_pilots) ] name:nil];
    MPSGraphTensor *Xi = [g reshapeTensor:[g imaginaryPartOfTensor:tpref name:nil]
                                withShape:@[ @1, @(n_pilots) ] name:nil];
    MPSGraphTensor *Xpwr = [g additionWithPrimaryTensor:[g squareWithTensor:Xr name:nil]
                                        secondaryTensor:[g squareWithTensor:Xi name:nil] name:nil];
    // H_p = Y_p * conj(X_p) / |X_p|^2
    MPSGraphTensor *Hpr = [g divisionWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Ypr secondaryTensor:Xr name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:Ypi secondaryTensor:Xi name:nil] name:nil]
                                       secondaryTensor:Xpwr name:nil];
    MPSGraphTensor *Hpi = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Ypi secondaryTensor:Xr name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:Ypr secondaryTensor:Xi name:nil] name:nil]
                                       secondaryTensor:Xpwr name:nil];

    // 8-tap Wiener LMMSE interpolation across all N_fft subcarriers
    MPSGraphTensor *Hgr = [g reshapeTensor:
        [g gatherWithUpdatesTensor:Hpr indicesTensor:t_widx axis:1 batchDimensions:0 name:nil]
                                 withShape:@[ @(B), @(n_fft), @(kw) ] name:nil];
    MPSGraphTensor *Hgi = [g reshapeTensor:
        [g gatherWithUpdatesTensor:Hpi indicesTensor:t_widx axis:1 batchDimensions:0 name:nil]
                                 withShape:@[ @(B), @(n_fft), @(kw) ] name:nil];
    MPSGraphTensor *Hr = [g reshapeTensor:
        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:Hgr secondaryTensor:t_wtab name:nil]
                             axes:@[ @2 ] name:nil]
                                withShape:sh_eq name:nil];
    MPSGraphTensor *Hi = [g reshapeTensor:
        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:Hgi secondaryTensor:t_wtab name:nil]
                             axes:@[ @2 ] name:nil]
                                withShape:sh_eq name:nil];

    // 1-tap MMSE equalization: Y * conj(H) / (|H|^2 + nv)
    MPSGraphTensor *c_nv = [g constantWithScalar:(double)nv dataType:MPSDataTypeFloat32];
    MPSGraphTensor *denom = [g additionWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g squareWithTensor:Hr name:nil]
                     secondaryTensor:[g squareWithTensor:Hi name:nil] name:nil]
                                         secondaryTensor:c_nv name:nil];
    MPSGraphTensor *Eqr = [g divisionWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Yr secondaryTensor:Hr name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:Yi secondaryTensor:Hi name:nil] name:nil]
                                       secondaryTensor:denom name:nil];
    MPSGraphTensor *Eqi = [g divisionWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Yi secondaryTensor:Hr name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:Yr secondaryTensor:Hi name:nil] name:nil]
                                       secondaryTensor:denom name:nil];
    MPSGraphTensor *Eqc = [g complexTensorWithRealTensor:Eqr imaginaryTensor:Eqi name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ trx, tpref ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_rx dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_pr dataType:MPSDataTypeComplexFloat32]
    ];
    if (!cvs_bundle_compile(bun, g, feeds, ft, @[ Eqc ])) return 0;
    MPSGraphTensorData *dx = [[MPSGraphTensorData alloc] initWithMTLBuffer:brx shape:sh_rx
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:bpref shape:sh_pr
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bout shape:sh_eq
                                                                   dataType:MPSDataTypeComplexFloat32];
    cvs_build_args(bun, @[ dx, dp ], @[ do0 ], args);
    return 1;
}

// 2. MPSGraph Gray QAM Exact Log-MAP Demapper (separable 1D PAM)
static int build_mpsg_qam(uint32_t n_sym, uint32_t m_bits, float nv,
                          const float *pam_levels, id<MTLBuffer> brx,
                          id<MTLBuffer> bllr, cvs_mps_bundle *bun,
                          cvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    const uint32_t half_m = m_bits / 2u;
    const uint32_t K = 1u << half_m;
    NSArray<NSNumber *> *sh_in = @[ @(n_sym), @2 ];
    NSArray<NSNumber *> *sh_out = @[ @(n_sym), @(m_bits) ];

    MPSGraphTensor *ty = [g placeholderWithShape:sh_in dataType:MPSDataTypeFloat32 name:@"y"];
    MPSGraphTensor *y3 = [g reshapeTensor:ty withShape:@[ @(n_sym), @2, @1 ] name:nil];
    MPSGraphTensor *t_c = [g constantWithData:[NSData dataWithBytes:pam_levels
                                                             length:(size_t)K * 4u]
                                        shape:@[ @1, @1, @(K) ]
                                     dataType:MPSDataTypeFloat32];

    float *m0 = (float *)calloc((size_t)K * half_m, sizeof(float));
    float *m1 = (float *)calloc((size_t)K * half_m, sizeof(float));
    if (!m0 || !m1) { free(m0); free(m1); return 0; }
    for (uint32_t k = 0u; k < K; k++) {
        const uint32_t gcode = k ^ (k >> 1u);
        for (uint32_t b = 0u; b < half_m; b++) {
            const uint32_t bit = (gcode >> (half_m - 1u - b)) & 1u;
            if (bit == 0u) m0[(size_t)k * half_m + b] = 1.0f;
            else m1[(size_t)k * half_m + b] = 1.0f;
        }
    }
    MPSGraphTensor *t_m0 = [g constantWithData:[NSData dataWithBytes:m0
                                                              length:(size_t)K * half_m * 4u]
                                         shape:@[ @(K), @(half_m) ]
                                      dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_m1 = [g constantWithData:[NSData dataWithBytes:m1
                                                              length:(size_t)K * half_m * 4u]
                                         shape:@[ @(K), @(half_m) ]
                                      dataType:MPSDataTypeFloat32];
    free(m0); free(m1);

    MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:y3 secondaryTensor:t_c name:nil];
    MPSGraphTensor *c_neg_inv = [g constantWithScalar:-1.0 / (double)nv
                                           dataType:MPSDataTypeFloat32];
    MPSGraphTensor *met = [g multiplicationWithPrimaryTensor:[g squareWithTensor:diff name:nil]
                                             secondaryTensor:c_neg_inv name:nil];
    MPSGraphTensor *mmax = [g reductionMaximumWithTensor:met axes:@[ @2 ] name:nil];
    MPSGraphTensor *ex = [g exponentWithTensor:[g subtractionWithPrimaryTensor:met
                                                              secondaryTensor:mmax name:nil]
                                          name:nil];
    // [2*n_sym, K] @ [K, half_m] -> [2*n_sym, half_m]
    MPSGraphTensor *ex2 = [g reshapeTensor:ex withShape:@[ @(2u * n_sym), @(K) ] name:nil];
    MPSGraphTensor *s0 = [g matrixMultiplicationWithPrimaryTensor:ex2 secondaryTensor:t_m0 name:nil];
    MPSGraphTensor *s1 = [g matrixMultiplicationWithPrimaryTensor:ex2 secondaryTensor:t_m1 name:nil];
    MPSGraphTensor *c_eps = [g constantWithScalar:1e-37 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *llr2 = [g subtractionWithPrimaryTensor:
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:s0 secondaryTensor:c_eps name:nil] name:nil]
                                           secondaryTensor:
        [g logarithmWithTensor:[g maximumWithPrimaryTensor:s1 secondaryTensor:c_eps name:nil] name:nil]
                                                      name:nil];
    // [n_sym, 2, half_m] -> transpose(1,2) -> [n_sym, half_m, 2] -> [n_sym, m_bits] (3GPP I/Q interleaved)
    MPSGraphTensor *llr3 = [g reshapeTensor:llr2 withShape:@[ @(n_sym), @2, @(half_m) ] name:nil];
    MPSGraphTensor *llrt = [g transposeTensor:llr3 dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *out = [g reshapeTensor:llrt withShape:sh_out name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ ty ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_in dataType:MPSDataTypeFloat32]
    ];
    if (!cvs_bundle_compile(bun, g, feeds, ft, @[ out ])) return 0;
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc] initWithMTLBuffer:brx shape:sh_in
                                                                  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bllr shape:sh_out
                                                                   dataType:MPSDataTypeFloat32];
    cvs_build_args(bun, @[ dy ], @[ do0 ], args);
    return 1;
}

// 3 & 4. MPSGraph Batched MIMO Unbiased MMSE + SINR via 2Nt x 2Nt Real SPD Inverse
static int build_mpsg_mimo(uint32_t n_sc, uint32_t nr, uint32_t nt, float nv,
                           id<MTLBuffer> bH, id<MTLBuffer> by,
                           id<MTLBuffer> bx, id<MTLBuffer> bsinr,
                           cvs_mps_bundle *bun, cvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_H = @[ @(n_sc), @(nr), @(nt), @2 ];
    NSArray<NSNumber *> *sh_y = @[ @(n_sc), @(nr), @2 ];
    NSArray<NSNumber *> *sh_x = @[ @(n_sc), @(nt), @2 ];
    NSArray<NSNumber *> *sh_s = @[ @(n_sc), @(nt) ];

    MPSGraphTensor *tH = [g placeholderWithShape:sh_H dataType:MPSDataTypeFloat32 name:@"H"];
    MPSGraphTensor *ty = [g placeholderWithShape:sh_y dataType:MPSDataTypeFloat32 name:@"y"];

    MPSGraphTensor *Hr = [g reshapeTensor:[g sliceTensor:tH dimension:3 start:0 length:1 name:nil]
                                withShape:@[ @(n_sc), @(nr), @(nt) ] name:nil];
    MPSGraphTensor *Hi = [g reshapeTensor:[g sliceTensor:tH dimension:3 start:1 length:1 name:nil]
                                withShape:@[ @(n_sc), @(nr), @(nt) ] name:nil];
    MPSGraphTensor *yr = [g reshapeTensor:[g sliceTensor:ty dimension:2 start:0 length:1 name:nil]
                                withShape:@[ @(n_sc), @(nr), @1 ] name:nil];
    MPSGraphTensor *yi = [g reshapeTensor:[g sliceTensor:ty dimension:2 start:1 length:1 name:nil]
                                withShape:@[ @(n_sc), @(nr), @1 ] name:nil];

    MPSGraphTensor *Hrt = [g transposeTensor:Hr dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *Hit = [g transposeTensor:Hi dimension:1 withDimension:2 name:nil];

    // A = H^H H + nv I
    MPSGraphTensor *Ar = [g additionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hrt secondaryTensor:Hr name:nil]
                                      secondaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hit secondaryTensor:Hi name:nil] name:nil];
    MPSGraphTensor *Ai = [g subtractionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hrt secondaryTensor:Hi name:nil]
                                         secondaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hit secondaryTensor:Hr name:nil] name:nil];

    float *eye = (float *)calloc((size_t)nt * nt, sizeof(float));
    float *eye1 = (float *)calloc((size_t)nt * nt, sizeof(float));
    if (!eye || !eye1) { free(eye); free(eye1); return 0; }
    for (uint32_t i = 0u; i < nt; i++) {
        eye[(size_t)i * nt + i] = nv;
        eye1[(size_t)i * nt + i] = 1.0f;
    }
    MPSGraphTensor *t_nvI = [g constantWithData:[NSData dataWithBytes:eye length:(size_t)nt * nt * 4u]
                                          shape:@[ @1, @(nt), @(nt) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_I = [g constantWithData:[NSData dataWithBytes:eye1 length:(size_t)nt * nt * 4u]
                                        shape:@[ @1, @(nt), @(nt) ] dataType:MPSDataTypeFloat32];
    free(eye); free(eye1);
    Ar = [g additionWithPrimaryTensor:Ar secondaryTensor:t_nvI name:nil];

    // b = H^H y
    MPSGraphTensor *br = [g additionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hrt secondaryTensor:yr name:nil]
                                      secondaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hit secondaryTensor:yi name:nil] name:nil];
    MPSGraphTensor *bi = [g subtractionWithPrimaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hrt secondaryTensor:yi name:nil]
                                         secondaryTensor:
        [g matrixMultiplicationWithPrimaryTensor:Hit secondaryTensor:yr name:nil] name:nil];

    // 2Nt x 2Nt real SPD: [[Ar, -Ai], [Ai, Ar]]
    MPSGraphTensor *top = [g concatTensors:@[ Ar, [g negativeWithTensor:Ai name:nil] ] dimension:2 name:nil];
    MPSGraphTensor *bot = [g concatTensors:@[ Ai, Ar ] dimension:2 name:nil];
    MPSGraphTensor *A2 = [g concatTensors:@[ top, bot ] dimension:1 name:nil];
    MPSGraphTensor *A2i = [g inverseOfTensor:A2 name:nil];

    MPSGraphTensor *b2 = [g concatTensors:@[ br, bi ] dimension:1 name:nil];
    MPSGraphTensor *x2 = [g matrixMultiplicationWithPrimaryTensor:A2i secondaryTensor:b2 name:nil];
    MPSGraphTensor *xr = [g sliceTensor:x2 dimension:1 start:0 length:(NSInteger)nt name:nil];
    MPSGraphTensor *xi = [g sliceTensor:x2 dimension:1 start:(NSInteger)nt length:(NSInteger)nt name:nil];

    // Extract diagonal of top-left Nt x Nt block of A2i -> d_ii = (A^{-1})_{ii}
    MPSGraphTensor *Ainv_r = [g sliceTensor:[g sliceTensor:A2i dimension:1 start:0 length:(NSInteger)nt name:nil]
                                  dimension:2 start:0 length:(NSInteger)nt name:nil];
    MPSGraphTensor *d_diag = [g reshapeTensor:
        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:Ainv_r secondaryTensor:t_I name:nil]
                             axes:@[ @2 ] name:nil]
                                    withShape:sh_s name:nil];

    MPSGraphTensor *c_nv = [g constantWithScalar:(double)nv dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_eps = [g constantWithScalar:1e-20 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_beps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *nvd = [g multiplicationWithPrimaryTensor:c_nv secondaryTensor:d_diag name:nil];
    MPSGraphTensor *sinr = [g maximumWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:c_1
                                                     secondaryTensor:[g maximumWithPrimaryTensor:nvd secondaryTensor:c_eps name:nil] name:nil]
                        secondaryTensor:c_1 name:nil]
                                       secondaryTensor:c_0 name:nil];
    MPSGraphTensor *bias = [g reshapeTensor:
        [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:nvd name:nil]
                    secondaryTensor:c_beps name:nil]
                                  withShape:@[ @(n_sc), @(nt), @1 ] name:nil];
    MPSGraphTensor *xr_u = [g divisionWithPrimaryTensor:xr secondaryTensor:bias name:nil];
    MPSGraphTensor *xi_u = [g divisionWithPrimaryTensor:xi secondaryTensor:bias name:nil];
    MPSGraphTensor *x_out = [g concatTensors:@[ xr_u, xi_u ] dimension:2 name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ tH, ty ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_H dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_y dataType:MPSDataTypeFloat32]
    ];
    if (!cvs_bundle_compile(bun, g, feeds, ft, @[ x_out, sinr ])) return 0;
    MPSGraphTensorData *dH = [[MPSGraphTensorData alloc] initWithMTLBuffer:bH shape:sh_H dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc] initWithMTLBuffer:by shape:sh_y dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *ds = [[MPSGraphTensorData alloc] initWithMTLBuffer:bsinr shape:sh_s dataType:MPSDataTypeFloat32];
    cvs_build_args(bun, @[ dH, dy ], @[ dx, ds ], args);
    return 1;
}

// 5. MPSGraph QC-LDPC Normalized Min-Sum BP (zero-scatter gather VNU + early-exit freeze)
static int build_mpsg_ldpc(uint32_t B, const bm_comm_ldpc_graph *gr,
                           uint32_t max_iters, float alpha, float clip,
                           id<MTLBuffer> bllr_in, id<MTLBuffer> bllr_out,
                           id<MTLBuffer> biters, id<MTLBuffer> bactive,
                           cvs_mps_bundle *bun, cvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    const uint32_t mb = gr->n_bg_rows;
    const uint32_t nb = gr->n_bg_cols;
    const uint32_t z = gr->lifting_z;
    const uint32_t n_code = nb * z;
    const uint32_t max_r = gr->max_row_deg;
    const uint32_t max_c = gr->max_col_deg;
    const uint32_t pr = mb * max_r;
    const uint32_t pr_z = pr * z;

    int32_t *r_vidx = (int32_t *)calloc((size_t)pr_z, sizeof(int32_t));
    float *r_valid = (float *)calloc((size_t)pr, sizeof(float));
    int32_t *c_eidx = (int32_t *)malloc((size_t)n_code * max_c * sizeof(int32_t));
    if (!r_vidx || !r_valid || !c_eidx) {
        free(r_vidx); free(r_valid); free(c_eidx);
        return 0;
    }
    for (size_t i = 0u; i < (size_t)n_code * max_c; i++) c_eidx[i] = (int32_t)pr_z;

    for (uint32_t r = 0u; r < mb; r++) {
        const uint32_t es = gr->row_ptr[r];
        const uint32_t ee = gr->row_ptr[r + 1u];
        const uint32_t deg = ee - es;
        for (uint32_t d = 0u; d < deg; d++) {
            const uint32_t e = es + d;
            const uint32_t col = gr->row_col[e];
            const uint32_t sh = gr->row_shift[e];
            r_valid[(size_t)r * max_r + d] = 1.0f;
            for (uint32_t i = 0u; i < z; i++) {
                uint32_t vi = i + sh;
                if (vi >= z) vi -= z;
                r_vidx[((size_t)r * max_r + d) * z + i] = (int32_t)(col * z + vi);
            }
        }
    }
    for (uint32_t c = 0u; c < nb; c++) {
        const uint32_t cs = gr->col_ptr[c];
        const uint32_t ce = gr->col_ptr[c + 1u];
        const uint32_t cdeg = ce - cs;
        for (uint32_t j = 0u; j < cdeg; j++) {
            const uint32_t e = gr->col_edge[cs + j];
            const uint32_t r = gr->edge_row[e];
            const uint32_t d = gr->edge_rpos[e];
            const uint32_t sh = gr->row_shift[e];
            for (uint32_t k = 0u; k < z; k++) {
                uint32_t i = (k + z - sh) % z;
                c_eidx[(size_t)(c * z + k) * max_c + j] =
                    (int32_t)(((size_t)r * max_r + d) * z + i);
            }
        }
    }

    NSArray<NSNumber *> *sh_llr = @[ @(B), @(n_code) ];
    NSArray<NSNumber *> *sh_b1 = @[ @(B), @1 ];
    MPSGraphTensor *t_in = [g placeholderWithShape:sh_llr dataType:MPSDataTypeFloat32 name:@"llr"];
    MPSGraphTensor *t_rv = [g constantWithData:[NSData dataWithBytes:r_vidx length:(size_t)pr_z * 4u]
                                         shape:@[ @(pr_z) ] dataType:MPSDataTypeInt32];
    MPSGraphTensor *t_val = [g constantWithData:[NSData dataWithBytes:r_valid length:(size_t)pr * 4u]
                                          shape:@[ @1, @(mb), @(max_r), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_ce = [g constantWithData:[NSData dataWithBytes:c_eidx length:(size_t)n_code * max_c * 4u]
                                         shape:@[ @(n_code * max_c) ] dataType:MPSDataTypeInt32];
    free(r_vidx); free(r_valid); free(c_eidx);

    int32_t *d_seq = (int32_t *)malloc((size_t)max_r * sizeof(int32_t));
    if (!d_seq) return 0;
    for (uint32_t d = 0u; d < max_r; d++) d_seq[d] = (int32_t)d;
    MPSGraphTensor *t_dseq = [g constantWithData:[NSData dataWithBytes:d_seq length:(size_t)max_r * 4u]
                                           shape:@[ @1, @1, @(max_r), @1 ] dataType:MPSDataTypeInt32];
    free(d_seq);

    MPSGraphTensor *c_0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m1 = [g constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_big = [g constantWithScalar:1.0e30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_al = [g constantWithScalar:(double)alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_lo = [g constantWithScalar:-(double)clip dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hi = [g constantWithScalar:(double)clip dataType:MPSDataTypeFloat32];
    MPSGraphTensor *v_bool = [g greaterThanWithPrimaryTensor:t_val secondaryTensor:c_05 name:nil];
    MPSGraphTensor *z_pad = [g constantWithScalar:0.0 shape:@[ @(B), @1 ] dataType:MPSDataTypeFloat32];

    // Helper block to evaluate unconverged mask [B, 1] (1.0f if syndrome != 0, else 0.0f)
    MPSGraphTensor *(^eval_unconv)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *post) {
        MPSGraphTensor *pe = [g reshapeTensor:
            [g gatherWithUpdatesTensor:post indicesTensor:t_rv axis:1 batchDimensions:0 name:nil]
                                    withShape:@[ @(B), @(mb), @(max_r), @(z) ] name:nil];
        MPSGraphTensor *neg = [g logicalANDWithPrimaryTensor:v_bool
                                             secondaryTensor:[g lessThanWithPrimaryTensor:pe secondaryTensor:c_0 name:nil] name:nil];
        MPSGraphTensor *sg = [g selectWithPredicateTensor:neg truePredicateTensor:c_m1 falsePredicateTensor:c_1 name:nil];
        MPSGraphTensor *rp = [g reductionProductWithTensor:sg axis:2 name:nil];
        MPSGraphTensor *mn = [g reductionMinimumWithTensor:rp axes:@[ @1, @2, @3 ] name:nil];
        MPSGraphTensor *mn2 = [g reshapeTensor:mn withShape:sh_b1 name:nil];
        return [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:mn2 secondaryTensor:c_0 name:nil]
                        truePredicateTensor:c_1 falsePredicateTensor:c_0 name:nil];
    };

    MPSGraphTensor *act0 = eval_unconv(t_in);
    MPSGraphTensor *c2v0 = [g constantWithScalar:0.0 shape:@[ @(B), @(mb), @(max_r), @(z) ]
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *it0 = [g constantWithScalar:0.0 shape:sh_b1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *n_it = [g constantWithScalar:(double)max_iters dataType:MPSDataTypeInt32];

    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:@[ t_in, c2v0, it0, act0 ]
                                                                 body:^NSArray<MPSGraphTensor *> *(
                                                                     MPSGraphTensor *idx,
                                                                     NSArray<MPSGraphTensor *> *ia) {
        (void)idx;
        MPSGraphTensor *post = ia[0];
        MPSGraphTensor *c2v = ia[1];
        MPSGraphTensor *its = ia[2];
        MPSGraphTensor *act = ia[3];

        MPSGraphTensor *pe = [g reshapeTensor:
            [g gatherWithUpdatesTensor:post indicesTensor:t_rv axis:1 batchDimensions:0 name:nil]
                                    withShape:@[ @(B), @(mb), @(max_r), @(z) ] name:nil];
        MPSGraphTensor *qv = [g clampWithTensor:[g subtractionWithPrimaryTensor:pe secondaryTensor:c2v name:nil]
                                 minValueTensor:c_lo maxValueTensor:c_hi name:nil];
        MPSGraphTensor *mag = [g selectWithPredicateTensor:v_bool
                                       truePredicateTensor:[g absoluteWithTensor:qv name:nil]
                                      falsePredicateTensor:c_big name:nil];
        MPSGraphTensor *qneg = [g logicalANDWithPrimaryTensor:v_bool
                                              secondaryTensor:[g lessThanWithPrimaryTensor:qv secondaryTensor:c_0 name:nil] name:nil];
        MPSGraphTensor *sgn = [g selectWithPredicateTensor:qneg truePredicateTensor:c_m1 falsePredicateTensor:c_1 name:nil];
        MPSGraphTensor *tot_s = [g reductionProductWithTensor:sgn axis:2 name:nil];
        MPSGraphTensor *min1 = [g reductionMinimumWithTensor:mag axis:2 name:nil];
        MPSGraphTensor *arg1 = [g reductionArgMinimumWithTensor:mag axis:2 name:nil];
        MPSGraphTensor *is_a1 = [g equalWithPrimaryTensor:t_dseq secondaryTensor:arg1 name:nil];
        MPSGraphTensor *mag2 = [g selectWithPredicateTensor:is_a1 truePredicateTensor:c_big falsePredicateTensor:mag name:nil];
        MPSGraphTensor *min2 = [g reductionMinimumWithTensor:mag2 axis:2 name:nil];
        MPSGraphTensor *om = [g selectWithPredicateTensor:is_a1 truePredicateTensor:min2 falsePredicateTensor:min1 name:nil];
        MPSGraphTensor *out_s = [g multiplicationWithPrimaryTensor:tot_s secondaryTensor:sgn name:nil];
        MPSGraphTensor *c2v_new = [g multiplicationWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:om secondaryTensor:c_al name:nil]
                               secondaryTensor:out_s name:nil]
                                                     secondaryTensor:t_val name:nil];

        // Zero-scatter VNU: append zero sentinel + gather max_c edges per variable node
        MPSGraphTensor *c2v_flat = [g reshapeTensor:c2v_new withShape:@[ @(B), @(pr_z) ] name:nil];
        MPSGraphTensor *c2v_pad = [g concatTensors:@[ c2v_flat, z_pad ] dimension:1 name:nil];
        MPSGraphTensor *ce_g = [g reshapeTensor:
            [g gatherWithUpdatesTensor:c2v_pad indicesTensor:t_ce axis:1 batchDimensions:0 name:nil]
                                      withShape:@[ @(B), @(n_code), @(max_c) ] name:nil];
        MPSGraphTensor *sum_c = [g reshapeTensor:[g reductionSumWithTensor:ce_g axes:@[ @2 ] name:nil]
                                       withShape:sh_llr name:nil];
        MPSGraphTensor *post_new = [g additionWithPrimaryTensor:t_in secondaryTensor:sum_c name:nil];

        MPSGraphTensor *ab = [g greaterThanWithPrimaryTensor:act secondaryTensor:c_05 name:nil];
        MPSGraphTensor *ab4 = [g reshapeTensor:ab withShape:@[ @(B), @1, @1, @1 ] name:nil];
        MPSGraphTensor *post_n = [g selectWithPredicateTensor:ab truePredicateTensor:post_new falsePredicateTensor:post name:nil];
        MPSGraphTensor *c2v_n = [g selectWithPredicateTensor:ab4 truePredicateTensor:c2v_new falsePredicateTensor:c2v name:nil];
        MPSGraphTensor *its_n = [g additionWithPrimaryTensor:its secondaryTensor:act name:nil];
        MPSGraphTensor *unc = eval_unconv(post_n);
        MPSGraphTensor *act_n = [g selectWithPredicateTensor:ab truePredicateTensor:unc falsePredicateTensor:c_0 name:nil];
        return @[ post_n, c2v_n, its_n, act_n ];
    } name:@"ldpc_bp"];

    NSArray<MPSGraphTensor *> *feeds = @[ t_in ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_llr dataType:MPSDataTypeFloat32]
    ];
    NSArray<MPSGraphTensor *> *targs = @[ res[0], res[2], res[3] ];
    if (!cvs_bundle_compile(bun, g, feeds, ft, targs)) return 0;
    MPSGraphTensorData *di = [[MPSGraphTensorData alloc] initWithMTLBuffer:bllr_in shape:sh_llr dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bllr_out shape:sh_llr dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:biters shape:sh_b1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bactive shape:sh_b1 dataType:MPSDataTypeFloat32];
    cvs_build_args(bun, @[ di ], @[ do0, do1, do2 ], args);
    return 1;
}

// 6. MPSGraph Batched Polar SCL (exact O(N log N) forLoop + ifWithPredicateTensor)
static int build_mpsg_polar(uint32_t B, uint32_t N, uint32_t L,
                            const uint8_t *frozen, id<MTLBuffer> bllr,
                            id<MTLBuffer> bu_all, id<MTLBuffer> bpm_all,
                            cvs_mps_bundle *bun, cvs_mps_args *args)
{
    // Cap MPSGraph Polar SCL compile/run at 1 GiB scratch so large shapes stay responsive.
    if ((uint64_t)B * N * L * 8ull > (512ull << 20)) return 0;
    const uint32_t n_log = (uint32_t)__builtin_ctz(N);
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_in = @[ @(B), @(N) ];
    NSArray<NSNumber *> *sh_u = @[ @(B), @(L), @(N) ];
    NSArray<NSNumber *> *sh_pm = @[ @(B), @(L) ];

    MPSGraphTensor *t_in = [g placeholderWithShape:sh_in dataType:MPSDataTypeFloat32 name:@"llr"];
    int32_t *f_i32 = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    int32_t *seq_n = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    float *pm_init = (float *)malloc((size_t)L * sizeof(float));
    if (!f_i32 || !seq_n || !pm_init) { free(f_i32); free(seq_n); free(pm_init); return 0; }
    for (uint32_t i = 0u; i < N; i++) { f_i32[i] = (int32_t)frozen[i]; seq_n[i] = (int32_t)i; }
    for (uint32_t l = 0u; l < L; l++) pm_init[l] = (l == 0u) ? 0.0f : 1.0e20f;

    MPSGraphTensor *t_frz = [g constantWithData:[NSData dataWithBytes:f_i32 length:(size_t)N * 4u]
                                          shape:@[ @(N) ] dataType:MPSDataTypeInt32];
    MPSGraphTensor *t_seqn = [g constantWithData:[NSData dataWithBytes:seq_n length:(size_t)N * 4u]
                                           shape:@[ @1, @1, @(N) ] dataType:MPSDataTypeInt32];
    MPSGraphTensor *t_pm0_row = [g constantWithData:[NSData dataWithBytes:pm_init length:(size_t)L * 4u]
                                              shape:@[ @1, @(L) ] dataType:MPSDataTypeFloat32];
    free(f_i32); free(seq_n); free(pm_init);

    MPSGraphTensor *a_top = [g broadcastTensor:[g reshapeTensor:t_in withShape:@[ @(B), @1, @(N) ] name:nil]
                                       toShape:sh_u name:nil];
    MPSGraphTensor *pm0 = [g broadcastTensor:t_pm0_row toShape:sh_pm name:nil];
    MPSGraphTensor *u0 = [g constantWithScalar:0 shape:sh_u dataType:MPSDataTypeInt32];

    // Loop-carried state: [ a[1..n_log-1], b_left[0..n_log-1], u_hist, pm ]
    NSMutableArray<MPSGraphTensor *> *init_args = [NSMutableArray array];
    for (uint32_t s = 1u; s < n_log; s++) {
        [init_args addObject:[g constantWithScalar:0.0 shape:@[ @(B), @(L), @(1u << s) ]
                                          dataType:MPSDataTypeFloat32]];
    }
    for (uint32_t s = 0u; s < n_log; s++) {
        [init_args addObject:[g constantWithScalar:0 shape:@[ @(B), @(L), @(1u << s) ]
                                          dataType:MPSDataTypeInt32]];
    }
    [init_args addObject:u0];
    [init_args addObject:pm0];

    MPSGraphTensor *c_f0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_i0 = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_i1 = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_lmask = [g constantWithScalar:(double)(L - 1u) dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_lsh = [g constantWithScalar:(double)__builtin_ctz(L) dataType:MPSDataTypeInt32];
    MPSGraphTensor *n_it = [g constantWithScalar:(double)N dataType:MPSDataTypeInt32];

    NSArray<MPSGraphTensor *> *res = [g forLoopWithNumberOfIterations:n_it
                                                 initialBodyArguments:init_args
                                                                 body:^NSArray<MPSGraphTensor *> *(
                                                                     MPSGraphTensor *phi,
                                                                     NSArray<MPSGraphTensor *> *ia) {
        NSMutableArray<MPSGraphTensor *> *a_arr = [NSMutableArray arrayWithCapacity:n_log + 1u];
        [a_arr addObject:[g constantWithScalar:0.0 shape:@[ @(B), @(L), @1 ] dataType:MPSDataTypeFloat32]];
        for (uint32_t s = 1u; s < n_log; s++) [a_arr addObject:ia[s - 1u]];
        [a_arr addObject:a_top];

        NSMutableArray<MPSGraphTensor *> *bl_arr = [NSMutableArray arrayWithCapacity:n_log];
        for (uint32_t s = 0u; s < n_log; s++) [bl_arr addObject:ia[(n_log - 1u) + s]];

        MPSGraphTensor *uh = ia[2u * n_log - 1u];
        MPSGraphTensor *pm = ia[2u * n_log];

        // Top-down alpha recursion for stages s = n_log-1 down to 0
        for (int si = (int)n_log - 1; si >= 0; si--) {
            const uint32_t s = (uint32_t)si;
            const uint32_t hsz = 1u << s;
            MPSGraphTensor *c_m = [g constantWithScalar:(double)(hsz - 1u) dataType:MPSDataTypeInt32];
            MPSGraphTensor *need = [g equalWithPrimaryTensor:[g bitwiseANDWithPrimaryTensor:phi secondaryTensor:c_m name:nil]
                                             secondaryTensor:c_i0 name:nil];
            MPSGraphTensor *a_par = a_arr[s + 1u];
            MPSGraphTensor *a_old = a_arr[s];
            MPSGraphTensor *bl_s = bl_arr[s];
            NSArray<MPSGraphTensor *> *upd = [g ifWithPredicateTensor:need thenBlock:^NSArray<MPSGraphTensor *> *{
                MPSGraphTensor *al = [g sliceTensor:a_par dimension:2 start:0 length:(NSInteger)hsz name:nil];
                MPSGraphTensor *ar = [g sliceTensor:a_par dimension:2 start:(NSInteger)hsz length:(NSInteger)hsz name:nil];
                MPSGraphTensor *c_s = [g constantWithScalar:(double)s dataType:MPSDataTypeInt32];
                MPSGraphTensor *is_r = [g notEqualWithPrimaryTensor:
                    [g bitwiseANDWithPrimaryTensor:[g bitwiseRightShiftWithPrimaryTensor:phi secondaryTensor:c_s name:nil]
                                   secondaryTensor:c_i1 name:nil]
                                                    secondaryTensor:c_i0 name:nil];
                // f(al, ar) = sign(al)*sign(ar)*min(|al|, |ar|)
                MPSGraphTensor *mn = [g minimumWithPrimaryTensor:[g absoluteWithTensor:al name:nil]
                                                 secondaryTensor:[g absoluteWithTensor:ar name:nil] name:nil];
                MPSGraphTensor *neg_f = [g notEqualWithPrimaryTensor:[g lessThanWithPrimaryTensor:al secondaryTensor:c_f0 name:nil]
                                                     secondaryTensor:[g lessThanWithPrimaryTensor:ar secondaryTensor:c_f0 name:nil] name:nil];
                MPSGraphTensor *fv = [g selectWithPredicateTensor:neg_f truePredicateTensor:[g negativeWithTensor:mn name:nil]
                                             falsePredicateTensor:mn name:nil];
                // g(al, ar, bl) = (bl ? -al : al) + ar
                MPSGraphTensor *gv = [g additionWithPrimaryTensor:
                    [g selectWithPredicateTensor:[g notEqualWithPrimaryTensor:bl_s secondaryTensor:c_i0 name:nil]
                             truePredicateTensor:[g negativeWithTensor:al name:nil]
                            falsePredicateTensor:al name:nil]
                                                  secondaryTensor:ar name:nil];
                return @[ [g selectWithPredicateTensor:is_r truePredicateTensor:gv falsePredicateTensor:fv name:nil] ];
            } elseBlock:^NSArray<MPSGraphTensor *> *{
                return @[ a_old ];
            } name:nil];
            a_arr[s] = upd[0];
        }

        // Leaf decision at stage 0
        MPSGraphTensor *a0 = [g reshapeTensor:a_arr[0] withShape:sh_pm name:nil];
        MPSGraphTensor *p0 = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:a0 secondaryTensor:c_f0 name:nil]
                                      truePredicateTensor:[g negativeWithTensor:a0 name:nil]
                                     falsePredicateTensor:c_f0 name:nil];
        MPSGraphTensor *p1 = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:a0 secondaryTensor:c_f0 name:nil]
                                      truePredicateTensor:a0
                                     falsePredicateTensor:c_f0 name:nil];
        MPSGraphTensor *frz_bit = [g gatherWithUpdatesTensor:t_frz indicesTensor:phi axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *is_frz = [g notEqualWithPrimaryTensor:frz_bit secondaryTensor:c_i0 name:nil];

        // Pack all state arrays for conditional path split
        NSMutableArray<MPSGraphTensor *> *st_frz = [NSMutableArray array];
        // Branch: frozen vs unfrozen
        NSArray<MPSGraphTensor *> *leaf_out = [g ifWithPredicateTensor:is_frz thenBlock:^NSArray<MPSGraphTensor *> *{
            NSMutableArray<MPSGraphTensor *> *out = [NSMutableArray array];
            for (uint32_t s = 1u; s < n_log; s++) [out addObject:a_arr[s]];
            for (uint32_t s = 0u; s < n_log; s++) [out addObject:bl_arr[s]];
            [out addObject:uh];
            [out addObject:[g additionWithPrimaryTensor:pm secondaryTensor:p0 name:nil]];
            [out addObject:[g constantWithScalar:0 shape:@[ @(B), @(L), @1 ] dataType:MPSDataTypeInt32]];
            return out;
        } elseBlock:^NSArray<MPSGraphTensor *> *{
            MPSGraphTensor *c_pm = [g concatTensors:@[
                [g additionWithPrimaryTensor:pm secondaryTensor:p0 name:nil],
                [g additionWithPrimaryTensor:pm secondaryTensor:p1 name:nil]
            ] dimension:1 name:nil];
            MPSGraphTensor *ord = [g argSortWithTensor:c_pm axis:1 descending:NO name:nil];
            MPSGraphTensor *top = [g sliceTensor:ord dimension:1 start:0 length:(NSInteger)L name:nil];
            MPSGraphTensor *par = [g bitwiseANDWithPrimaryTensor:top secondaryTensor:c_lmask name:nil];
            MPSGraphTensor *nbit = [g reshapeTensor:[g bitwiseRightShiftWithPrimaryTensor:top secondaryTensor:c_lsh name:nil]
                                          withShape:@[ @(B), @(L), @1 ] name:nil];
            MPSGraphTensor *pm_n = [g gatherWithUpdatesTensor:c_pm indicesTensor:top axis:1 batchDimensions:1 name:nil];
            NSMutableArray<MPSGraphTensor *> *out = [NSMutableArray array];
            for (uint32_t s = 1u; s < n_log; s++) {
                [out addObject:[g gatherWithUpdatesTensor:a_arr[s] indicesTensor:par axis:1 batchDimensions:1 name:nil]];
            }
            for (uint32_t s = 0u; s < n_log; s++) {
                [out addObject:[g gatherWithUpdatesTensor:bl_arr[s] indicesTensor:par axis:1 batchDimensions:1 name:nil]];
            }
            [out addObject:[g gatherWithUpdatesTensor:uh indicesTensor:par axis:1 batchDimensions:1 name:nil]];
            [out addObject:pm_n];
            [out addObject:nbit];
            return out;
        } name:nil];
        (void)st_frz;

        for (uint32_t s = 1u; s < n_log; s++) a_arr[s] = leaf_out[s - 1u];
        for (uint32_t s = 0u; s < n_log; s++) bl_arr[s] = leaf_out[(n_log - 1u) + s];
        uh = leaf_out[2u * n_log - 1u];
        pm = leaf_out[2u * n_log];
        MPSGraphTensor *nb_col = leaf_out[2u * n_log + 1u];

        // Record new bit into u_hist[:, :, phi]
        MPSGraphTensor *pmask = [g equalWithPrimaryTensor:t_seqn secondaryTensor:phi name:nil];
        uh = [g selectWithPredicateTensor:pmask truePredicateTensor:nb_col falsePredicateTensor:uh name:nil];

        // Bottom-up beta update across stages s = 0..n_log-1
        MPSGraphTensor *b_cur = nb_col;
        for (uint32_t s = 0u; s < n_log; s++) {
            const uint32_t sz = 1u << s;
            MPSGraphTensor *c_m = [g constantWithScalar:(double)(sz - 1u) dataType:MPSDataTypeInt32];
            MPSGraphTensor *c_s = [g constantWithScalar:(double)s dataType:MPSDataTypeInt32];
            MPSGraphTensor *done_sub = [g equalWithPrimaryTensor:[g bitwiseANDWithPrimaryTensor:phi secondaryTensor:c_m name:nil]
                                                 secondaryTensor:c_m name:nil];
            MPSGraphTensor *is_left = [g equalWithPrimaryTensor:
                [g bitwiseANDWithPrimaryTensor:[g bitwiseRightShiftWithPrimaryTensor:phi secondaryTensor:c_s name:nil]
                               secondaryTensor:c_i1 name:nil]
                                                secondaryTensor:c_i0 name:nil];
            MPSGraphTensor *save_l = [g logicalANDWithPrimaryTensor:done_sub secondaryTensor:is_left name:nil];
            bl_arr[s] = [g selectWithPredicateTensor:save_l truePredicateTensor:b_cur falsePredicateTensor:bl_arr[s] name:nil];
            if (s + 1u < n_log) {
                MPSGraphTensor *xored = [g bitwiseXORWithPrimaryTensor:bl_arr[s] secondaryTensor:b_cur name:nil];
                b_cur = [g concatTensors:@[ xored, b_cur ] dimension:2 name:nil];
            }
        }

        NSMutableArray<MPSGraphTensor *> *next_a = [NSMutableArray array];
        for (uint32_t s = 1u; s < n_log; s++) [next_a addObject:a_arr[s]];
        for (uint32_t s = 0u; s < n_log; s++) [next_a addObject:bl_arr[s]];
        [next_a addObject:uh];
        [next_a addObject:pm];
        return next_a;
    } name:@"polar_scl"];

    NSArray<MPSGraphTensor *> *feeds = @[ t_in ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_in dataType:MPSDataTypeFloat32]
    ];
    NSArray<MPSGraphTensor *> *targs = @[ res[2u * n_log - 1u], res[2u * n_log] ];
    if (!cvs_bundle_compile(bun, g, feeds, ft, targs)) return 0;
    MPSGraphTensorData *di = [[MPSGraphTensorData alloc] initWithMTLBuffer:bllr shape:sh_in dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bu_all shape:sh_u dataType:MPSDataTypeInt32];
    MPSGraphTensorData *do1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:bpm_all shape:sh_pm dataType:MPSDataTypeFloat32];
    cvs_build_args(bun, @[ di ], @[ do0, do1 ], args);
    return 1;
}

// ---------------------------------------------------------------------------
// Zero-Malloc CPU Baselines (Accelerate vDSP, vForce, $NEWLAPACK, GCD)
// ---------------------------------------------------------------------------

// 1. OFDM RX via Accelerate vDSP_fft_zipt (split-complex) + Wiener + MMSE EQ
static void base_ofdm_vdsp(cvs_state *st, uint32_t nthr)
{
    const uint32_t B = st->d0, N = st->d1;
    const uint32_t cp = st->ofdm_p.cp_len;
    const uint32_t sym_s = N + cp;
    const uint32_t sp = st->ofdm_p.pilot_spacing;
    const uint32_t off = st->ofdm_p.pilot_offset;
    const uint32_t np = st->n_pilots;
    const uint32_t kw = st->wiener_kw;
    const float nv = st->ofdm_p.noise_var;
    const float inv_sn = 1.0f / sqrtf((float)N);
    const vDSP_Length lg = (vDSP_Length)__builtin_ctz(N);

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *vr = st->thr_f0 + tid * N;
        float *vi = st->thr_f1 + tid * N;
        float *tr = st->thr_f2 + tid * N;
        float *ti = st->thr_f3 + tid * N;
        float hpr[BM_COMM_OFDM_MAX_FFT], hpi[BM_COMM_OFDM_MAX_FFT];
        DSPSplitComplex buf = {vr, vi}, tmp = {tr, ti};
        for (uint32_t s = lo; s < hi; s++) {
            const float *xin = st->b_in0 + ((size_t)s * sym_s + cp) * 2u;
            vDSP_ctoz((const DSPComplex *)xin, 2, &buf, 1, N);
            vDSP_fft_zipt(st->vdsp_fft, &buf, 1, &tmp, lg, kFFTDirection_Forward);
            vDSP_vsmul(vr, 1, &inv_sn, vr, 1, N);
            vDSP_vsmul(vi, 1, &inv_sn, vi, 1, N);
            for (uint32_t p = 0u; p < np; p++) {
                const uint32_t k = off + p * sp;
                const float yr = vr[k], yi = vi[k];
                const float xr = st->b_in1[2u * p], xi = st->b_in1[2u * p + 1u];
                const float inv_p = 1.0f / (xr * xr + xi * xi);
                hpr[p] = (yr * xr + yi * xi) * inv_p;
                hpi[p] = (yi * xr - yr * xi) * inv_p;
            }
            float *eq = st->b_out0 + (size_t)s * N * 2u;
            for (uint32_t k = 0u; k < N; k++) {
                const uint32_t p0 = st->w_p0[k];
                const float *wk = st->w_tab + (size_t)k * kw;
                float hr = 0.0f, hi_v = 0.0f;
                for (uint32_t t = 0u; t < kw; t++) {
                    hr = fmaf(wk[t], hpr[p0 + t], hr);
                    hi_v = fmaf(wk[t], hpi[p0 + t], hi_v);
                }
                const float inv_d = 1.0f / (hr * hr + hi_v * hi_v + nv);
                const float yr = vr[k], yi = vi[k];
                eq[2u * k] = (yr * hr + yi * hi_v) * inv_d;
                eq[2u * k + 1u] = (yi * hr - yr * hi_v) * inv_d;
            }
        }
    };
    if (nthr <= 1u) work(0u);
    else dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
}

// 2. QAM Log-MAP via 10-core Accelerate vForce (vvexpf/vvlogf) or scalar GCD
static void base_qam_cpu(cvs_state *st, int use_vforce)
{
    const uint32_t n_sym = st->d0;
    const uint32_t m_bits = st->d1;
    const uint32_t half_m = m_bits / 2u;
    const uint32_t K = 1u << half_m;
    const float neg_inv = -1.0f / st->qam_p.noise_var;

    uint32_t gcodes_arr[32];
    for (uint32_t k = 0u; k < K; k++) gcodes_arr[k] = k ^ (k >> 1u);
    const uint32_t *gcodes = gcodes_arr;

    dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n_sym * tid) / CVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)n_sym * (tid + 1u)) / CVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t s = lo; s < hi; s++) {
                float *dst = st->b_out0 + (size_t)s * m_bits;
                for (uint32_t comp = 0u; comp < 2u; comp++) {
                    const float y = st->b_in0[2u * s + comp];
                    float met[32], mmax = -INFINITY;
                    for (uint32_t k = 0u; k < K; k++) {
                        float d = y - st->pam_levels[k];
                        float v = d * d * neg_inv;
                        met[k] = v;
                        if (v > mmax) mmax = v;
                    }
                    float ex[32];
                    for (uint32_t k = 0u; k < K; k++) ex[k] = expf(met[k] - mmax);
                    for (uint32_t b = 0u; b < half_m; b++) {
                        const uint32_t bit_m = 1u << (half_m - 1u - b);
                        float s0 = 0.0f, s1 = 0.0f, m0 = -INFINITY, m1 = -INFINITY;
                        for (uint32_t k = 0u; k < K; k++) {
                            if ((gcodes[k] & bit_m) == 0u) {
                                s0 += ex[k];
                                if (met[k] > m0) m0 = met[k];
                            } else {
                                s1 += ex[k];
                                if (met[k] > m1) m1 = met[k];
                            }
                        }
                        dst[2u * b + comp] =
                            (s0 > 0.0f && s1 > 0.0f) ? logf(s0 / s1) : (m0 - m1);
                    }
                }
            }
            return;
        }
        // Chunked L1-hot Accelerate vForce vvexpf + vvlogf
        float *ebuf = st->thr_f0 + tid * (size_t)(CVS_QAM_CHUNK * 2u * 32u);
        float *s0b = st->thr_f1 + tid * (size_t)(CVS_QAM_CHUNK * 2u * 5u);
        float *s1b = st->thr_f2 + tid * (size_t)(CVS_QAM_CHUNK * 2u * 5u);
        for (uint32_t c0 = lo; c0 < hi; c0 += CVS_QAM_CHUNK) {
            const uint32_t cnt = (hi - c0) < CVS_QAM_CHUNK ? (hi - c0) : CVS_QAM_CHUNK;
            const uint32_t n2 = cnt * 2u;
            for (uint32_t idx = 0u; idx < n2; idx++) {
                const float y = st->b_in0[2u * c0 + idx];
                float *row = ebuf + (size_t)idx * K;
                float mm = -INFINITY;
                for (uint32_t k = 0u; k < K; k++) {
                    float d = y - st->pam_levels[k];
                    float v = d * d * neg_inv;
                    row[k] = v;
                    if (v > mm) mm = v;
                }
                for (uint32_t k = 0u; k < K; k++) row[k] -= mm;
            }
            const int n_exp = (int)(n2 * K);
            vvexpf(ebuf, ebuf, &n_exp);
            for (uint32_t idx = 0u; idx < n2; idx++) {
                const float *row = ebuf + (size_t)idx * K;
                float *o0 = s0b + (size_t)idx * half_m;
                float *o1 = s1b + (size_t)idx * half_m;
                for (uint32_t b = 0u; b < half_m; b++) { o0[b] = 0.0f; o1[b] = 0.0f; }
                for (uint32_t k = 0u; k < K; k++) {
                    const float ev = row[k];
                    const uint32_t gc = gcodes[k];
                    for (uint32_t b = 0u; b < half_m; b++) {
                        if ((gc & (1u << (half_m - 1u - b))) == 0u) o0[b] += ev;
                        else o1[b] += ev;
                    }
                }
                for (uint32_t b = 0u; b < half_m; b++) {
                    if (o0[b] < 1e-37f) o0[b] = 1e-37f;
                    if (o1[b] < 1e-37f) o1[b] = 1e-37f;
                }
            }
            const int n_log = (int)(n2 * half_m);
            vvlogf(s0b, s0b, &n_log);
            vvlogf(s1b, s1b, &n_log);
            float *dst = st->b_out0 + (size_t)c0 * m_bits;
            for (uint32_t s = 0u; s < cnt; s++) {
                float *ds = dst + (size_t)s * m_bits;
                const float *r0 = s0b + (size_t)(2u * s) * half_m;
                const float *r1 = s1b + (size_t)(2u * s) * half_m;
                const float *i0 = s0b + (size_t)(2u * s + 1u) * half_m;
                const float *i1 = s1b + (size_t)(2u * s + 1u) * half_m;
                for (uint32_t b = 0u; b < half_m; b++) {
                    ds[2u * b] = r0[b] - r1[b];
                    ds[2u * b + 1u] = i0[b] - i1[b];
                }
            }
        }
    });
}

// 3 & 4. Batched MIMO Unbiased MMSE + SINR via Accelerate $NEWLAPACK cpotrf_/cpotrs_/ctrtri_
static void base_mimo_lapack(cvs_state *st, uint32_t nthr)
{
    const uint32_t n_sc = st->d0, nr = st->d1, nt = st->d2;
    const float nv = st->mimo_p.noise_var;
    const size_t h_st = (size_t)nr * nt * 2u;
    const size_t y_st = (size_t)nr * 2u;

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n_sc * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)n_sc * (tid + 1u)) / nthr);
        __LAPACK_float_complex *A = st->thr_c0 + tid * (size_t)(nt * nt);
        __LAPACK_float_complex *b = st->thr_c1 + tid * (size_t)nt;
        const char uplo = 'L', diag = 'N';
        const __LAPACK_int n_i = (__LAPACK_int)nt, one = 1;
        __LAPACK_int info = 0;
        for (uint32_t s = lo; s < hi; s++) {
            const float *Hs = st->b_in0 + (size_t)s * h_st;
            const float *ys = st->b_in1 + (size_t)s * y_st;
            // Column-major lower triangle of A = H^H H + nv I and RHS b = H^H y
            for (uint32_t j = 0u; j < nt; j++) {
                for (uint32_t i = j; i < nt; i++) {
                    float sr = (i == j) ? nv : 0.0f, si = 0.0f;
                    for (uint32_t r = 0u; r < nr; r++) {
                        const float hir = Hs[(r * nt + i) * 2u];
                        const float hii = Hs[(r * nt + i) * 2u + 1u];
                        const float hjr = Hs[(r * nt + j) * 2u];
                        const float hji = Hs[(r * nt + j) * 2u + 1u];
                        sr = fmaf(hir, hjr, fmaf(hii, hji, sr));
                        si = fmaf(hir, hji, fmaf(-hii, hjr, si));
                    }
                    A[j * nt + i] = CMPLXF(sr, (i == j) ? 0.0f : si);
                }
            }
            for (uint32_t i = 0u; i < nt; i++) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t r = 0u; r < nr; r++) {
                    const float hir = Hs[(r * nt + i) * 2u];
                    const float hii = Hs[(r * nt + i) * 2u + 1u];
                    const float yr = ys[2u * r], yi = ys[2u * r + 1u];
                    sr = fmaf(hir, yr, fmaf(hii, yi, sr));
                    si = fmaf(hir, yi, fmaf(-hii, yr, si));
                }
                b[i] = CMPLXF(sr, si);
            }
            cpotrf_(&uplo, &n_i, A, &n_i, &info);
            cpotrs_(&uplo, &n_i, &one, A, &n_i, b, &n_i, &info);
            ctrtri_(&uplo, &diag, &n_i, A, &n_i, &info);
            float *xo = st->b_out0 + (size_t)s * nt * 2u;
            float *so = st->b_out1 + (size_t)s * nt;
            for (uint32_t i = 0u; i < nt; i++) {
                float d_ii = 0.0f;
                for (uint32_t k = i; k < nt; k++) {
                    float re = crealf(A[i * nt + k]), im = cimagf(A[i * nt + k]);
                    d_ii = fmaf(re, re, fmaf(im, im, d_ii));
                }
                const float nvd = nv * d_ii;
                const float bias = (1.0f - nvd) > 1e-12f ? (1.0f - nvd) : 1e-12f;
                const float sinr = (nvd > 1e-20f) ? (1.0f / nvd - 1.0f) : 1e20f;
                so[i] = sinr > 0.0f ? sinr : 0.0f;
                xo[2u * i] = crealf(b[i]) / bias;
                xo[2u * i + 1u] = cimagf(b[i]) / bias;
            }
        }
    };
    if (nthr <= 1u) work(0u);
    else dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
}

// 5. QC-LDPC Normalized Min-Sum BP via zero-malloc 10-core GCD / 1T
static void base_ldpc_cpu(cvs_state *st, uint32_t nthr)
{
    const bm_comm_ldpc_graph *g = &st->ldpc_g;
    const uint32_t B = st->d0, z = g->lifting_z, mb = g->n_bg_rows, nb = g->n_bg_cols;
    const uint32_t n_code = nb * z, n_bytes = st->n_bytes, ne = g->n_edges;
    const uint32_t max_it = st->ldpc_p.max_iters;
    const float alpha = st->ldpc_p.alpha, clip = st->ldpc_p.llr_clip;
    const size_t c2v_s = (size_t)ne * z;
    const size_t qrow_s = (size_t)g->max_row_deg * z;

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *post = st->thr_f0 + tid * n_code;
        float *c2v = st->thr_f1 + tid * c2v_s;
        float *qrow = st->thr_f2 + tid * qrow_s;
        for (uint32_t b = lo; b < hi; b++) {
            const float *lin = st->b_in0 + (size_t)b * n_code;
            memcpy(post, lin, (size_t)n_code * sizeof(float));
            int conv = 1;
            for (uint32_t r = 0u; r < mb && conv; r++) {
                const uint32_t es = g->row_ptr[r], ee = g->row_ptr[r + 1u];
                for (uint32_t i = 0u; i < z; i++) {
                    uint32_t par = 0u;
                    for (uint32_t e = es; e < ee; e++) {
                        uint32_t vi = i + g->row_shift[e];
                        if (vi >= z) vi -= z;
                        par ^= (post[g->row_col[e] * z + vi] < 0.0f) ? 1u : 0u;
                    }
                    if (par != 0u) { conv = 0; break; }
                }
            }
            uint32_t it_done = 0u;
            if (!conv) {
                memset(c2v, 0, c2v_s * sizeof(float));
                for (uint32_t it = 1u; it <= max_it; it++) {
                    for (uint32_t r = 0u; r < mb; r++) {
                        const uint32_t es = g->row_ptr[r], ee = g->row_ptr[r + 1u];
                        const uint32_t deg = ee - es;
                        for (uint32_t i = 0u; i < z; i++) {
                            float m1 = INFINITY, m2 = INFINITY;
                            uint32_t a1 = 0u, ts = 0u;
                            for (uint32_t d = 0u; d < deg; d++) {
                                const uint32_t e = es + d;
                                uint32_t vi = i + g->row_shift[e];
                                if (vi >= z) vi -= z;
                                float q = post[g->row_col[e] * z + vi] - c2v[(size_t)e * z + i];
                                if (q > clip) q = clip;
                                if (q < -clip) q = -clip;
                                qrow[(size_t)d * z + i] = q;
                                ts ^= (q < 0.0f) ? 1u : 0u;
                                float mg = fabsf(q);
                                if (mg < m1) { m2 = m1; m1 = mg; a1 = d; }
                                else if (mg < m2) { m2 = mg; }
                            }
                            const float sm1 = alpha * m1, sm2 = alpha * m2;
                            for (uint32_t d = 0u; d < deg; d++) {
                                const uint32_t e = es + d;
                                const uint32_t sg = (qrow[(size_t)d * z + i] < 0.0f) ? 1u : 0u;
                                const float om = (d == a1) ? sm2 : sm1;
                                c2v[(size_t)e * z + i] = ((ts ^ sg) != 0u) ? -om : om;
                            }
                        }
                    }
                    for (uint32_t c = 0u; c < nb; c++) {
                        const uint32_t cs = g->col_ptr[c], ce = g->col_ptr[c + 1u];
                        for (uint32_t k = 0u; k < z; k++) {
                            float acc = lin[c * z + k];
                            for (uint32_t j = cs; j < ce; j++) {
                                const uint32_t e = g->col_edge[j];
                                const uint32_t sh = g->row_shift[e];
                                const uint32_t ci = (k >= sh) ? (k - sh) : (k + z - sh);
                                acc += c2v[(size_t)e * z + ci];
                            }
                            post[c * z + k] = acc;
                        }
                    }
                    it_done = it;
                    conv = 1;
                    for (uint32_t r = 0u; r < mb && conv; r++) {
                        const uint32_t es = g->row_ptr[r], ee = g->row_ptr[r + 1u];
                        for (uint32_t i = 0u; i < z; i++) {
                            uint32_t par = 0u;
                            for (uint32_t e = es; e < ee; e++) {
                                uint32_t vi = i + g->row_shift[e];
                                if (vi >= z) vi -= z;
                                par ^= (post[g->row_col[e] * z + vi] < 0.0f) ? 1u : 0u;
                            }
                            if (par != 0u) { conv = 0; break; }
                        }
                    }
                    if (conv) break;
                }
            }
            memcpy(st->b_out0 + (size_t)b * n_code, post, (size_t)n_code * sizeof(float));
            uint8_t *bo = st->b_bits0 + (size_t)b * n_bytes;
            memset(bo, 0, n_bytes);
            for (uint32_t i = 0u; i < n_code; i++) {
                if (post[i] < 0.0f) set_bit_u8(bo, i, 1u);
            }
            st->b_u32_0[b] = it_done;
            st->b_u8_0[b] = (uint8_t)conv;
        }
    };
    if (nthr <= 1u) work(0u);
    else dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
}

static void extract_mpsg_ldpc_meta(cvs_state *st)
{
    const uint32_t B = st->d0, n_code = st->n_code, n_bytes = st->n_bytes;
    const float *post = (const float *)st->mg_out0.contents;
    const float *its = (const float *)st->mg_out1.contents;
    const float *act = (const float *)st->mg_out2.contents;
    for (uint32_t b = 0u; b < B; b++) {
        uint8_t *bo = st->b_bits0 + (size_t)b * n_bytes;
        memset(bo, 0, n_bytes);
        const float *pb = post + (size_t)b * n_code;
        for (uint32_t i = 0u; i < n_code; i++) {
            if (pb[i] < 0.0f) set_bit_u8(bo, i, 1u);
        }
        st->b_u32_0[b] = (uint32_t)(its[b] + 0.5f);
        st->b_u8_0[b] = (act[b] < 0.5f) ? 1u : 0u;
    }
}

// 6. Polar CA-SCL via zero-malloc 10-core GCD / 1T
static void polar_scl_rec_c(uint32_t stage, uint32_t base, uint32_t L,
                            const uint8_t *frozen, uint32_t *active_l,
                            float *alpha, uint8_t *beta, uint8_t *u_hat,
                            float *tmp_a, uint8_t *tmp_b, uint8_t *tmp_u,
                            float *pm, uint32_t N)
{
    const uint32_t sz = 1u << stage;
    const size_t a_st = (size_t)(2u * N);
    if (stage == 0u) {
        const uint32_t al = *active_l;
        if (frozen[base]) {
            for (uint32_t l = 0u; l < al; l++) {
                float a = alpha[l * a_st + 1u];
                if (a < 0.0f) pm[l] += -a;
                beta[l * a_st + 1u] = 0u;
                u_hat[l * N + base] = 0u;
            }
            return;
        }
        float c_pm[16];
        uint32_t c_par[16], c_bit[16];
        const uint32_t nc = 2u * al;
        for (uint32_t l = 0u; l < al; l++) {
            float a = alpha[l * a_st + 1u];
            c_pm[2u * l] = pm[l] + (a < 0.0f ? -a : 0.0f);
            c_par[2u * l] = l; c_bit[2u * l] = 0u;
            c_pm[2u * l + 1u] = pm[l] + (a > 0.0f ? a : 0.0f);
            c_par[2u * l + 1u] = l; c_bit[2u * l + 1u] = 1u;
        }
        uint32_t ord[16];
        for (uint32_t i = 0u; i < nc; i++) ord[i] = i;
        for (uint32_t i = 1u; i < nc; i++) {
            uint32_t key = ord[i], j = i;
            while (j > 0u && c_pm[ord[j - 1u]] > c_pm[key]) { ord[j] = ord[j - 1u]; j--; }
            ord[j] = key;
        }
        const uint32_t nl = nc < L ? nc : L;
        float npm[8];
        uint32_t npar[8], nbit[8], need[8] = {0};
        for (uint32_t i = 0u; i < nl; i++) {
            npm[i] = c_pm[ord[i]]; npar[i] = c_par[ord[i]]; nbit[i] = c_bit[ord[i]];
            need[npar[i]]++;
        }
        for (uint32_t l = 0u; l < al; l++) {
            if (need[l] > 0u) {
                memcpy(tmp_a + l * a_st, alpha + l * a_st, a_st * sizeof(float));
                memcpy(tmp_b + l * a_st, beta + l * a_st, a_st);
                memcpy(tmp_u + l * N, u_hat + l * N, base);
            }
        }
        for (uint32_t i = 0u; i < nl; i++) {
            const uint32_t p = npar[i];
            memcpy(alpha + i * a_st, tmp_a + p * a_st, a_st * sizeof(float));
            memcpy(beta + i * a_st, tmp_b + p * a_st, a_st);
            memcpy(u_hat + i * N, tmp_u + p * N, base);
            beta[i * a_st + 1u] = (uint8_t)nbit[i];
            u_hat[i * N + base] = (uint8_t)nbit[i];
            pm[i] = npm[i];
        }
        *active_l = nl;
        return;
    }
    const uint32_t hsz = sz >> 1u;
    const uint32_t al0 = *active_l;
    for (uint32_t l = 0u; l < al0; l++) {
        const float *ap = alpha + l * a_st + sz;
        float *ac = alpha + l * a_st + hsz;
        for (uint32_t i = 0u; i < hsz; i++) {
            float a = ap[i], b = ap[i + hsz];
            float m = fabsf(a) < fabsf(b) ? fabsf(a) : fabsf(b);
            ac[i] = ((a < 0.0f) != (b < 0.0f)) ? -m : m;
        }
    }
    polar_scl_rec_c(stage - 1u, base, L, frozen, active_l, alpha, beta, u_hat,
                    tmp_a, tmp_b, tmp_u, pm, N);
    const uint32_t al1 = *active_l;
    for (uint32_t l = 0u; l < al1; l++) {
        const float *ap = alpha + l * a_st + sz;
        float *ac = alpha + l * a_st + hsz;
        const uint8_t *bl = beta + l * a_st + hsz;
        uint8_t *bp = beta + l * a_st + sz;
        for (uint32_t i = 0u; i < hsz; i++) {
            bp[i] = bl[i];
            ac[i] = (bl[i] ? -ap[i] : ap[i]) + ap[i + hsz];
        }
    }
    polar_scl_rec_c(stage - 1u, base + hsz, L, frozen, active_l, alpha, beta,
                    u_hat, tmp_a, tmp_b, tmp_u, pm, N);
    const uint32_t al2 = *active_l;
    for (uint32_t l = 0u; l < al2; l++) {
        const uint8_t *br = beta + l * a_st + hsz;
        uint8_t *bp = beta + l * a_st + sz;
        for (uint32_t i = 0u; i < hsz; i++) {
            bp[i] ^= br[i];
            bp[i + hsz] = br[i];
        }
    }
}

static void polar_pick_crc(uint32_t N, uint32_t k_info, uint32_t al,
                           const uint8_t *frozen, const uint8_t *u_hat,
                           const float *pm, uint8_t *u_out, float *pm_out,
                           uint8_t *crc_ok_out)
{
    const uint32_t n_bytes = (N + 7u) >> 3u;
    uint32_t ord[8];
    for (uint32_t i = 0u; i < al; i++) ord[i] = i;
    for (uint32_t i = 1u; i < al; i++) {
        uint32_t key = ord[i], j = i;
        while (j > 0u && pm[ord[j - 1u]] > pm[key]) { ord[j] = ord[j - 1u]; j--; }
        ord[j] = key;
    }
    uint32_t best = ord[0];
    uint8_t best_ok = 0u;
    uint8_t tmp_info[1024];
    for (uint32_t r = 0u; r < al; r++) {
        const uint32_t l = ord[r];
        uint32_t ii = 0u;
        for (uint32_t j = 0u; j < N; j++) {
            if (!frozen[j]) tmp_info[ii++] = u_hat[l * N + j] & 1u;
        }
        if (bm_comm_crc_check(tmp_info, k_info, BM_COMM_CRC_11)) {
            best = l;
            best_ok = 1u;
            break;
        }
    }
    memset(u_out, 0, n_bytes);
    for (uint32_t j = 0u; j < N; j++) {
        if (u_hat[best * N + j]) set_bit_u8(u_out, j, 1u);
    }
    *pm_out = pm[best];
    *crc_ok_out = best_ok;
}

static void base_polar_cpu(cvs_state *st, uint32_t nthr)
{
    const uint32_t B = st->d0, N = st->d1, L = st->d2;
    const uint32_t n_log = (uint32_t)__builtin_ctz(N);
    const size_t a_st = (size_t)(2u * N);

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *alpha = st->thr_f0 + tid * (size_t)(L * a_st);
        float *tmp_a = st->thr_f1 + tid * (size_t)(L * a_st);
        uint8_t *beta = st->thr_u0 + tid * (size_t)(2u * L * a_st);
        uint8_t *tmp_b = beta + (size_t)(L * a_st);
        uint8_t *u_hat = st->thr_u1 + tid * (size_t)(2u * L * N);
        uint8_t *tmp_u = u_hat + (size_t)(L * N);
        for (uint32_t b = lo; b < hi; b++) {
            float pm[8] = {0};
            uint32_t al = 1u;
            memcpy(alpha + N, st->b_in0 + (size_t)b * N, (size_t)N * sizeof(float));
            polar_scl_rec_c(n_log, 0u, L, st->b_frozen, &al, alpha, beta, u_hat,
                            tmp_a, tmp_b, tmp_u, pm, N);
            polar_pick_crc(N, st->k_info, al, st->b_frozen, u_hat, pm,
                           st->b_bits0 + (size_t)b * st->n_bytes,
                           st->b_out0 + b, st->b_u8_0 + b);
        }
    };
    if (nthr <= 1u) work(0u);
    else dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
}

static void extract_mpsg_polar_meta(cvs_state *st)
{
    const uint32_t B = st->d0, N = st->d1, L = st->d2;
    const int32_t *u_all = (const int32_t *)st->mg_out0.contents;
    const float *pm_all = (const float *)st->mg_out1.contents;
    dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
        uint8_t u_tmp[8 * 1024];
        for (uint32_t b = lo; b < hi; b++) {
            const int32_t *ub = u_all + (size_t)b * L * N;
            for (uint32_t i = 0u; i < L * N; i++) u_tmp[i] = (uint8_t)(ub[i] & 1);
            polar_pick_crc(N, st->k_info, L, st->b_frozen, u_tmp,
                           pm_all + (size_t)b * L,
                           st->b_bits0 + (size_t)b * st->n_bytes,
                           st->b_out0 + b, st->b_u8_0 + b);
        }
    });
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (OURS & BASE)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(cvs_state *st)
{
    switch (st->kind) {
    case CVS_HETERO_OFDM:
        return bm_gpu_comm_ofdm_rx_f32(
            st->comm, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, NULL, &st->ofdm_p, NULL);
    case CVS_HETERO_QAM:
        return bm_gpu_comm_qam_demap_f32(
            st->comm, (__bridge void *)st->o_in0, NULL,
            (__bridge void *)st->o_out0, &st->qam_p, NULL);
    case CVS_GPU_MIMO:
    case CVS_HETERO_MIMO:
        return bm_gpu_comm_mimo_detect_f32(
            st->comm, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            NULL, (__bridge void *)st->o_out0, (__bridge void *)st->o_out1,
            &st->mimo_p, NULL);
    case CVS_HETERO_LDPC:
        return bm_gpu_comm_ldpc_decode_f32(
            st->comm, st->gpu_ldpc_g, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1,
            (__bridge void *)st->o_out2, (__bridge void *)st->o_out3,
            &st->ldpc_p, NULL);
    case CVS_HETERO_POLAR:
        return bm_gpu_comm_polar_decode_f32(
            st->comm, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1,
            (__bridge void *)st->o_out2, &st->polar_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(cvs_state *st, cvs_cand c)
{
    if (is_mpsg_cand(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status s = cvs_encode_bundle(mcb, &st->mg_bun, &st->mg_args, c);
            if (s != BM_OK) return s;
            s = wait_mps_cb(mcb);
            if (s == BM_OK && st->kind == CVS_HETERO_LDPC) {
                extract_mpsg_ldpc_meta(st);
            } else if (s == BM_OK && st->kind == CVS_HETERO_POLAR) {
                extract_mpsg_polar_meta(st);
            }
            return s;
        }
    }
    switch (st->kind) {
    case CVS_HETERO_OFDM:
        base_ofdm_vdsp(st, c == CC_VDSP_1T ? 1u : CVS_CPU_THREADS);
        return BM_OK;
    case CVS_HETERO_QAM:
        base_qam_cpu(st, c == CC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    case CVS_GPU_MIMO:
    case CVS_HETERO_MIMO:
        base_mimo_lapack(st, c == CC_LAPACK_1T ? 1u : CVS_CPU_THREADS);
        return BM_OK;
    case CVS_HETERO_LDPC:
        base_ldpc_cpu(st, c == CC_GCD_1T ? 1u : CVS_CPU_THREADS);
        return BM_OK;
    case CVS_HETERO_POLAR:
        base_polar_cpu(st, c == CC_GCD_1T ? 1u : CVS_CPU_THREADS);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status cvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    cvs_state *st = (cvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pure-Double Polar SCL Leaf-by-Leaf Reference (Zero Stack Bloat)
// ---------------------------------------------------------------------------

static void ref_polar_scl_f64_rec(uint32_t stage, uint32_t base, uint32_t L,
                                  const uint8_t *frozen, uint32_t *active_l,
                                  double *alpha, uint8_t *beta, uint8_t *u_hat,
                                  double *tmp_a, uint8_t *tmp_b, uint8_t *tmp_u,
                                  double *pm, uint32_t N)
{
    const uint32_t sz = 1u << stage;
    const size_t a_st = (size_t)(2u * N);
    if (stage == 0u) {
        const uint32_t al = *active_l;
        if (frozen[base]) {
            for (uint32_t l = 0u; l < al; l++) {
                double a = alpha[l * a_st + 1u];
                if (a < 0.0) pm[l] += -a;
                beta[l * a_st + 1u] = 0u;
                u_hat[l * N + base] = 0u;
            }
            return;
        }
        double c_pm[16];
        uint32_t c_par[16], c_bit[16];
        const uint32_t nc = 2u * al;
        for (uint32_t l = 0u; l < al; l++) {
            double a = alpha[l * a_st + 1u];
            c_pm[2u * l] = pm[l] + (a < 0.0 ? -a : 0.0);
            c_par[2u * l] = l; c_bit[2u * l] = 0u;
            c_pm[2u * l + 1u] = pm[l] + (a > 0.0 ? a : 0.0);
            c_par[2u * l + 1u] = l; c_bit[2u * l + 1u] = 1u;
        }
        uint32_t ord[16];
        for (uint32_t i = 0u; i < nc; i++) ord[i] = i;
        for (uint32_t i = 1u; i < nc; i++) {
            uint32_t key = ord[i], j = i;
            while (j > 0u && c_pm[ord[j - 1u]] > c_pm[key]) { ord[j] = ord[j - 1u]; j--; }
            ord[j] = key;
        }
        const uint32_t nl = nc < L ? nc : L;
        double npm[8];
        uint32_t npar[8], nbit[8], need[8] = {0};
        for (uint32_t i = 0u; i < nl; i++) {
            npm[i] = c_pm[ord[i]]; npar[i] = c_par[ord[i]]; nbit[i] = c_bit[ord[i]];
            need[npar[i]]++;
        }
        for (uint32_t l = 0u; l < al; l++) {
            if (need[l] > 0u) {
                memcpy(tmp_a + l * a_st, alpha + l * a_st, a_st * sizeof(double));
                memcpy(tmp_b + l * a_st, beta + l * a_st, a_st);
                memcpy(tmp_u + l * N, u_hat + l * N, base);
            }
        }
        for (uint32_t i = 0u; i < nl; i++) {
            const uint32_t p = npar[i];
            memcpy(alpha + i * a_st, tmp_a + p * a_st, a_st * sizeof(double));
            memcpy(beta + i * a_st, tmp_b + p * a_st, a_st);
            memcpy(u_hat + i * N, tmp_u + p * N, base);
            beta[i * a_st + 1u] = (uint8_t)nbit[i];
            u_hat[i * N + base] = (uint8_t)nbit[i];
            pm[i] = npm[i];
        }
        *active_l = nl;
        return;
    }
    const uint32_t hsz = sz >> 1u;
    const uint32_t al0 = *active_l;
    for (uint32_t l = 0u; l < al0; l++) {
        const double *ap = alpha + l * a_st + sz;
        double *ac = alpha + l * a_st + hsz;
        for (uint32_t i = 0u; i < hsz; i++) {
            double a = ap[i], b = ap[i + hsz];
            double m = fabs(a) < fabs(b) ? fabs(a) : fabs(b);
            ac[i] = ((a < 0.0) != (b < 0.0)) ? -m : m;
        }
    }
    ref_polar_scl_f64_rec(stage - 1u, base, L, frozen, active_l, alpha, beta,
                          u_hat, tmp_a, tmp_b, tmp_u, pm, N);
    const uint32_t al1 = *active_l;
    for (uint32_t l = 0u; l < al1; l++) {
        const double *ap = alpha + l * a_st + sz;
        double *ac = alpha + l * a_st + hsz;
        const uint8_t *bl = beta + l * a_st + hsz;
        uint8_t *bp = beta + l * a_st + sz;
        for (uint32_t i = 0u; i < hsz; i++) {
            bp[i] = bl[i];
            ac[i] = (bl[i] ? -ap[i] : ap[i]) + ap[i + hsz];
        }
    }
    ref_polar_scl_f64_rec(stage - 1u, base + hsz, L, frozen, active_l, alpha,
                          beta, u_hat, tmp_a, tmp_b, tmp_u, pm, N);
    const uint32_t al2 = *active_l;
    for (uint32_t l = 0u; l < al2; l++) {
        const uint8_t *br = beta + l * a_st + hsz;
        uint8_t *bp = beta + l * a_st + sz;
        for (uint32_t i = 0u; i < hsz; i++) {
            bp[i] ^= br[i];
            bp[i + hsz] = br[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Strict 100%-Element Verification Against Pure-Double References
// ---------------------------------------------------------------------------

static void verify_comm_outputs(const cvs_state *st, const float *out0,
                                const float *out1, const uint8_t *bits0,
                                const uint8_t *bits1, const uint32_t *u32_0,
                                const uint8_t *u8_0, const double *ref0,
                                const double *ref1, const uint8_t *ref_b0,
                                const uint8_t *ref_b1, const uint32_t *ref_u32,
                                const uint8_t *ref_u8, int *pass, char *chk,
                                size_t chk_sz)
{
    int ok = 0;
    double rl = 0.0, ma = 0.0;
    if (st->kind == CVS_HETERO_OFDM) {
        size_t n = (size_t)st->d0 * st->d1 * 2u;
        check_f32_strict(out0, ref0, n, 2e-4, 3e-3, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e", rl, ma);
    } else if (st->kind == CVS_HETERO_QAM) {
        size_t n = (size_t)st->d0 * st->d1;
        check_f32_strict(out0, ref0, n, 5e-4, 1e-2, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e", rl, ma);
    } else if (st->kind == CVS_GPU_MIMO || st->kind == CVS_HETERO_MIMO) {
        int ok0 = 0, ok1 = 0;
        double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0;
        check_f32_strict(out0, ref0, (size_t)st->d0 * st->d2 * 2u, 3e-4, 5e-3,
                         &ok0, &rl0, &ma0);
        check_f32_strict(out1, ref1, (size_t)st->d0 * st->d2, 5e-4, 1e-2,
                         &ok1, &rl1, &ma1);
        ok = ok0 && ok1;
        snprintf(chk, chk_sz, "x=%.2e sinr=%.2e", rl0, rl1);
    } else if (st->kind == CVS_HETERO_LDPC) {
        int ok_l = 0;
        check_f32_strict(out0, ref0, (size_t)st->d0 * st->n_code, 5e-4, 2e-2,
                         &ok_l, &rl, &ma);
        size_t bad_b = 0u, bad_m = 0u;
        const size_t tb = (size_t)st->d0 * st->n_bytes;
        for (size_t i = 0u; i < tb; i++) {
            if (bits0[i] != ref_b0[i]) bad_b++;
        }
        for (uint32_t b = 0u; b < st->d0; b++) {
            if (u32_0[b] != ref_u32[b] || u8_0[b] != ref_u8[b]) bad_m++;
        }
        ok = ok_l && (bad_b == 0u) && (bad_m == 0u);
        snprintf(chk, chk_sz, "rel=%.2e bad_b=%zu bad_m=%zu", rl, bad_b, bad_m);
    } else {
        (void)bits1;
        (void)ref_b1;
        int ok_pm = 0;
        check_f32_strict(out0, ref0, (size_t)st->d0, 5e-4, 2e-2, &ok_pm, &rl, &ma);
        size_t bad_u = 0u, bad_c = 0u;
        const size_t ub = (size_t)st->d0 * st->n_bytes;
        for (size_t i = 0u; i < ub; i++) {
            if (bits0[i] != ref_b0[i]) bad_u++;
        }
        for (uint32_t b = 0u; b < st->d0; b++) {
            if (u8_0[b] != ref_u8[b]) bad_c++;
        }
        ok = ok_pm && (bad_u == 0u) && (bad_c == 0u);
        snprintf(chk, chk_sz, "pm=%.2e bad_u=%zu bad_c=%zu", rl, bad_u, bad_c);
    }
    *pass = ok;
}

// ---------------------------------------------------------------------------
// Public vs_comm_prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_comm_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        cvs_kind kind;
        int want_dims = 2;
        if (strcmp(request->name, "comm.hetero.ofdm_rx.f32") == 0) {
            kind = CVS_HETERO_OFDM; want_dims = 2;
        } else if (strcmp(request->name, "comm.hetero.qam_demap.f32") == 0) {
            kind = CVS_HETERO_QAM; want_dims = 2;
        } else if (strcmp(request->name, "gpu.comm.mimo_mmse.f32") == 0) {
            kind = CVS_GPU_MIMO; want_dims = 3;
        } else if (strcmp(request->name, "comm.hetero.mimo_mmse.f32") == 0) {
            kind = CVS_HETERO_MIMO; want_dims = 3;
        } else if (strcmp(request->name, "comm.hetero.ldpc_decode.f32") == 0) {
            kind = CVS_HETERO_LDPC; want_dims = 3;
        } else if (strcmp(request->name, "comm.hetero.polar_scl.f32") == 0) {
            kind = CVS_HETERO_POLAR; want_dims = 3;
        } else {
            snprintf(message, message_size, "unknown comm vs case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims || request->dims[0] == 0ull ||
            request->dims[1] == 0ull ||
            (want_dims == 3 && request->dims[2] == 0ull)) {
            snprintf(message, message_size, "expected %d non-zero dims for '%s'",
                     want_dims, request->name);
            return BM_ERR_ARG;
        }
        if (request->dims[0] > (uint64_t)UINT32_MAX ||
            request->dims[1] > (uint64_t)UINT32_MAX ||
            (want_dims == 3 && request->dims[2] > (uint64_t)UINT32_MAX)) {
            snprintf(message, message_size, "dimension exceeds 32-bit range");
            return BM_ERR_RANGE;
        }
        const uint32_t D0 = (uint32_t)request->dims[0];
        const uint32_t D1 = (uint32_t)request->dims[1];
        const uint32_t D2 = want_dims == 3 ? (uint32_t)request->dims[2] : 1u;

        // Validate shape and enforce 6 GiB working-set cap before allocating.
        uint64_t est_ram = 0ull;
        if (kind == CVS_HETERO_OFDM) {
            if (D1 < 256u || D1 > 4096u || (D1 & (D1 - 1u)) != 0u) {
                snprintf(message, message_size, "ofdm n_fft must be power-of-2 in [256, 4096]");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * (D1 + D1 / 16u) * 8ull * 8ull;
        } else if (kind == CVS_HETERO_QAM) {
            if (D1 < 2u || D1 > 10u || (D1 & 1u) != 0u) {
                snprintf(message, message_size, "qam bits_per_sym must be even in [2, 10]");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * (D1 * 4ull * 5ull + 32ull);
        } else if (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO) {
            if (D2 < 1u || D2 > D1 || D1 > 16u) {
                snprintf(message, message_size, "mimo requires 1 <= N_tx <= N_rx <= 16");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * ((uint64_t)D1 * D2 * 8ull * 4ull + (uint64_t)D2 * 8ull * 8ull);
        } else if (kind == CVS_HETERO_LDPC) {
            if (D1 < 4u || D1 > BM_COMM_LDPC_MAX_Z || D2 == 0u || D2 > BM_COMM_LDPC_MAX_ITERS) {
                snprintf(message, message_size, "ldpc requires Z in [4, 384] and iters in [1, 64]");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * 16ull * D1 * 4ull * 8ull;
        } else {
            if (D1 < 64u || D1 > 1024u || (D1 & (D1 - 1u)) != 0u ||
                D2 < 1u || D2 > 8u || (D2 & (D2 - 1u)) != 0u) {
                snprintf(message, message_size, "polar requires N in {64..1024} and L in {1,2,4,8}");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * D1 * (D2 * 8ull + 32ull);
        }
        if (est_ram > CVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "shape exceeds 6 GiB working-set cap");
            return BM_ERR_RANGE;
        }

        bm_status ms = cvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        cvs_state *st = (cvs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->d0 = D0; st->d1 = D1; st->d2 = D2;

        const bm_comm_mode cmode =
            (kind == CVS_GPU_MIMO) ? BM_COMM_GPU : BM_COMM_HETERO;
        char err[256] = "";
        ms = bm_gpu_comm_create((__bridge void *)g_cvs_dev,
                                (__bridge void *)g_cvs_q, cmode, &st->comm,
                                err, sizeof err);
        if (ms != BM_OK || !st->comm) {
            snprintf(message, message_size, "bm_gpu_comm_create: %s", err);
            cvs_release(st);
            return ms != BM_OK ? ms : BM_ERR_METAL;
        }

        uint64_t seed = 0x133C0FFEE0ull ^ ((uint64_t)kind << 28) ^
                        ((uint64_t)D0 << 12) ^ D1 ^ ((uint64_t)D2 << 6);
        double *ref0 = NULL, *ref1 = NULL;
        uint8_t *ref_b0 = NULL, *ref_b1 = NULL, *ref_u8 = NULL;
        uint32_t *ref_u32 = NULL;
        __block int ref_oom = 0;

        if (kind == CVS_HETERO_OFDM) {
            const uint32_t B = D0, N = D1, cp = N / 16u;
            const uint32_t sp = 8u, off = 0u;
            const uint32_t np = bm_comm_ofdm_pilot_count(N, sp, off);
            st->n_pilots = np;
            st->ofdm_p = (bm_comm_ofdm_params){
                .n_symbols = B, .n_antennas = 1u, .n_fft = N, .cp_len = cp,
                .pilot_spacing = sp, .pilot_offset = off,
                .interp = BM_COMM_INTERP_WIENER,
                .noise_var = 0.01f, .corr_bw = 12.0f,
                .threads = 0u, .flags = 0u
            };
            const size_t rx_el = (size_t)B * (N + cp) * 2u;
            const size_t pr_el = (size_t)np * 2u;
            const size_t eq_el = (size_t)B * N * 2u;
            st->o_in0 = alloc_shared(rx_el * 4u);
            st->o_in1 = alloc_shared(pr_el * 4u);
            st->o_out0 = alloc_shared(eq_el * 4u);
            st->mg_in0 = alloc_shared(rx_el * 4u);
            st->mg_in1 = alloc_shared(pr_el * 4u);
            st->mg_out0 = alloc_shared(eq_el * 4u);
            st->b_in0 = (float *)malloc(rx_el * 4u);
            st->b_in1 = (float *)malloc(pr_el * 4u);
            st->b_out0 = (float *)malloc(eq_el * 4u);
            st->w_p0 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            st->w_tab = (float *)malloc((size_t)N * BM_COMM_OFDM_WIENER_TAPS * sizeof(float));
            st->thr_f0 = (float *)malloc((size_t)CVS_CPU_THREADS * N * 4u);
            st->thr_f1 = (float *)malloc((size_t)CVS_CPU_THREADS * N * 4u);
            st->thr_f2 = (float *)malloc((size_t)CVS_CPU_THREADS * N * 4u);
            st->thr_f3 = (float *)malloc((size_t)CVS_CPU_THREADS * N * 4u);
            st->vdsp_fft = vDSP_create_fftsetup((vDSP_Length)__builtin_ctz(N), kFFTRadix2);
            ref0 = (double *)malloc(eq_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_out0 || !st->b_in0 || !st->b_in1 ||
                !st->b_out0 || !st->w_p0 || !st->w_tab || !st->thr_f0 ||
                !st->thr_f1 || !st->thr_f2 || !st->thr_f3 || !st->vdsp_fft || !ref0) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            build_wiener_f32(N, sp, off, np, st->ofdm_p.noise_var,
                             st->ofdm_p.corr_bw, st->w_p0, st->w_tab, &st->wiener_kw);
            // Generate smooth multipath channel + QPSK pilots + QAM data -> TX IFFT + CP + AWGN
            const float inv_s2 = 0.70710678f;
            for (uint32_t p = 0u; p < np; p++) {
                uint64_t r = sm64(&seed);
                st->b_in1[2u * p] = (r & 1u) ? inv_s2 : -inv_s2;
                st->b_in1[2u * p + 1u] = (r & 2u) ? inv_s2 : -inv_s2;
            }
            float *freq_tmp = (float *)malloc(eq_el * 4u);
            if (!freq_tmp) { free(ref0); cvs_release(st); return BM_ERR_MEMORY; }
            for (uint32_t s = 0u; s < B; s++) {
                double ph0 = 0.1 * (double)(s % 13u);
                for (uint32_t k = 0u; k < N; k++) {
                    double ang = ph0 + 2.0 * CVS_PI * 3.0 * (double)k / (double)N;
                    double hr = 0.85 + 0.25 * cos(ang), hi = 0.20 * sin(ang);
                    double xr, xi;
                    if (k >= off && (k - off) % sp == 0u) {
                        uint32_t pi = (k - off) / sp;
                        xr = st->b_in1[2u * pi]; xi = st->b_in1[2u * pi + 1u];
                    } else {
                        uint64_t r = sm64(&seed);
                        xr = (r & 1u) ? inv_s2 : -inv_s2;
                        xi = (r & 2u) ? inv_s2 : -inv_s2;
                    }
                    freq_tmp[((size_t)s * N + k) * 2u] = (float)(hr * xr - hi * xi);
                    freq_tmp[((size_t)s * N + k) * 2u + 1u] = (float)(hr * xi + hi * xr);
                }
            }
            bm_comm_ofdm_params txp = st->ofdm_p;
            txp.flags = BM_COMM_FLAG_OFDM_RAW_FFT;
            bm_cpu_comm_ofdm_tx_f32(freq_tmp, st->b_in0, &txp);
            free(freq_tmp);
            for (size_t i = 0u; i < rx_el; i++) {
                st->b_in0[i] += (float)(0.02 * rng_gauss(&seed));
            }
            memcpy(st->o_in0.contents, st->b_in0, rx_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, pr_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, rx_el * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, pr_el * 4u);

            st->has_mpsg = build_mpsg_ofdm(B, N, cp, sp, off, np, st->wiener_kw,
                                           st->w_p0, st->w_tab, st->ofdm_p.noise_var,
                                           st->mg_in0, st->mg_in1, st->mg_out0,
                                           &st->mg_bun, &st->mg_args);

            // Pure-double independent OFDM RX reference via vDSP_fft_zopD
            const vDSP_Length lg = (vDSP_Length)__builtin_ctz(N);
            FFTSetupD sd = vDSP_create_fftsetupD(lg, kFFTRadix2);
            uint32_t *wp0_d = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            double *wt_d = (double *)malloc((size_t)N * BM_COMM_OFDM_WIENER_TAPS * sizeof(double));
            uint32_t kw_d = 0u;
            if (!sd || !wp0_d || !wt_d) {
                if (sd) vDSP_destroy_fftsetupD(sd);
                free(wp0_d); free(wt_d); free(ref0); cvs_release(st);
                return BM_ERR_MEMORY;
            }
            build_wiener_f64(N, sp, off, np, (double)st->ofdm_p.noise_var,
                             (double)st->ofdm_p.corr_bw, wp0_d, wt_d, &kw_d);
            const double inv_sn = 1.0 / sqrt((double)N);
            const double nv_d = (double)st->ofdm_p.noise_var;
            dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
                double *ir = (double *)malloc((size_t)N * sizeof(double));
                double *ii = (double *)malloc((size_t)N * sizeof(double));
                double *orr = (double *)malloc((size_t)N * sizeof(double));
                double *oi = (double *)malloc((size_t)N * sizeof(double));
                double *hpr = (double *)malloc((size_t)np * sizeof(double));
                double *hpi = (double *)malloc((size_t)np * sizeof(double));
                if (!ir || !ii || !orr || !oi || !hpr || !hpi) {
                    free(ir); free(ii); free(orr); free(oi); free(hpr); free(hpi);
                    __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
                    return;
                }
                DSPDoubleSplitComplex sin_c = {ir, ii}, sout_c = {orr, oi};
                for (uint32_t s = lo; s < hi; s++) {
                    const float *xin = st->b_in0 + ((size_t)s * (N + cp) + cp) * 2u;
                    for (uint32_t k = 0u; k < N; k++) { ir[k] = xin[2u * k]; ii[k] = xin[2u * k + 1u]; }
                    vDSP_fft_zopD(sd, &sin_c, 1, &sout_c, 1, lg, kFFTDirection_Forward);
                    for (uint32_t k = 0u; k < N; k++) { orr[k] *= inv_sn; oi[k] *= inv_sn; }
                    for (uint32_t p = 0u; p < np; p++) {
                        uint32_t k = off + p * sp;
                        double yr = orr[k], yi = oi[k];
                        double xr = st->b_in1[2u * p], xi = st->b_in1[2u * p + 1u];
                        double ip = 1.0 / (xr * xr + xi * xi);
                        hpr[p] = (yr * xr + yi * xi) * ip;
                        hpi[p] = (yi * xr - yr * xi) * ip;
                    }
                    double *eq = ref0 + (size_t)s * N * 2u;
                    for (uint32_t k = 0u; k < N; k++) {
                        uint32_t p0_k = wp0_d[k];
                        const double *wk = wt_d + (size_t)k * kw_d;
                        double hr = 0.0, hi_v = 0.0;
                        for (uint32_t t = 0u; t < kw_d; t++) {
                            hr += wk[t] * hpr[p0_k + t];
                            hi_v += wk[t] * hpi[p0_k + t];
                        }
                        double id = 1.0 / (hr * hr + hi_v * hi_v + nv_d);
                        eq[2u * k] = (orr[k] * hr + oi[k] * hi_v) * id;
                        eq[2u * k + 1u] = (oi[k] * hr - orr[k] * hi_v) * id;
                    }
                }
                free(ir); free(ii); free(orr); free(oi); free(hpr); free(hpi);
            });
            vDSP_destroy_fftsetupD(sd);
            free(wp0_d); free(wt_d);
        } else if (kind == CVS_HETERO_QAM) {
            const uint32_t n_sym = D0, m_bits = D1;
            const uint32_t half_m = m_bits / 2u, K = 1u << half_m;
            st->qam_p = (bm_comm_qam_params){
                .n_syms = n_sym, .bits_per_sym = m_bits,
                .mode = BM_COMM_QAM_LOG_MAP, .noise_var = 0.04f,
                .threads = 0u, .flags = 0u
            };
            const float nsc = bm_comm_qam_norm_scale(m_bits);
            for (uint32_t k = 0u; k < K; k++) {
                st->pam_levels[k] = (float)((int)(K - 1u) - 2 * (int)k) * nsc;
            }
            const size_t y_el = (size_t)n_sym * 2u;
            const size_t l_el = (size_t)n_sym * m_bits;
            st->o_in0 = alloc_shared(y_el * 4u);
            st->o_out0 = alloc_shared(l_el * 4u);
            st->mg_in0 = alloc_shared(y_el * 4u);
            st->mg_out0 = alloc_shared(l_el * 4u);
            st->b_in0 = (float *)malloc(y_el * 4u);
            st->b_out0 = (float *)malloc(l_el * 4u);
            st->thr_f0 = (float *)malloc((size_t)CVS_CPU_THREADS * CVS_QAM_CHUNK * 2u * 32u * 4u);
            st->thr_f1 = (float *)malloc((size_t)CVS_CPU_THREADS * CVS_QAM_CHUNK * 2u * 5u * 4u);
            st->thr_f2 = (float *)malloc((size_t)CVS_CPU_THREADS * CVS_QAM_CHUNK * 2u * 5u * 4u);
            ref0 = (double *)malloc(l_el * sizeof(double));
            if (!st->o_in0 || !st->o_out0 || !st->mg_in0 || !st->mg_out0 ||
                !st->b_in0 || !st->b_out0 || !st->thr_f0 || !st->thr_f1 ||
                !st->thr_f2 || !ref0) {
                free(ref0); cvs_release(st); return BM_ERR_MEMORY;
            }
            const double sig = sqrt((double)st->qam_p.noise_var * 0.5);
            for (uint32_t s = 0u; s < n_sym; s++) {
                uint64_t r = sm64(&seed);
                uint32_t kr = (uint32_t)(r & (K - 1u));
                uint32_t ki = (uint32_t)((r >> 8u) & (K - 1u));
                st->b_in0[2u * s] = st->pam_levels[kr] + (float)(sig * rng_gauss(&seed));
                st->b_in0[2u * s + 1u] = st->pam_levels[ki] + (float)(sig * rng_gauss(&seed));
            }
            memcpy(st->o_in0.contents, st->b_in0, y_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, y_el * 4u);

            st->has_mpsg = build_mpsg_qam(n_sym, m_bits, st->qam_p.noise_var,
                                          st->pam_levels, st->mg_in0, st->mg_out0,
                                          &st->mg_bun, &st->mg_args);

            // Pure-double exact separable Log-MAP reference across 10 cores
            const double neg_inv = -1.0 / (double)st->qam_p.noise_var;
            double c_d_arr[32];
            uint32_t gc_arr[32];
            const double nsc_d = 1.0 / sqrt(2.0 * ((double)((1u << m_bits) - 1u)) / 3.0);
            for (uint32_t k = 0u; k < K; k++) {
                c_d_arr[k] = (double)((int)(K - 1u) - 2 * (int)k) * nsc_d;
                gc_arr[k] = k ^ (k >> 1u);
            }
            const double *c_d = c_d_arr;
            const uint32_t *gc = gc_arr;
            dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)n_sym * tid) / CVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)n_sym * (tid + 1u)) / CVS_CPU_THREADS);
                for (uint32_t s = lo; s < hi; s++) {
                    double *dst = ref0 + (size_t)s * m_bits;
                    for (uint32_t comp = 0u; comp < 2u; comp++) {
                        const double y = (double)st->b_in0[2u * s + comp];
                        double met[32], mm = -INFINITY;
                        for (uint32_t k = 0u; k < K; k++) {
                            double d = y - c_d[k];
                            met[k] = d * d * neg_inv;
                            if (met[k] > mm) mm = met[k];
                        }
                        double ex[32];
                        for (uint32_t k = 0u; k < K; k++) ex[k] = exp(met[k] - mm);
                        for (uint32_t b = 0u; b < half_m; b++) {
                            const uint32_t bm_k = 1u << (half_m - 1u - b);
                            double s0 = 0.0, s1 = 0.0, m0 = -INFINITY, m1 = -INFINITY;
                            for (uint32_t k = 0u; k < K; k++) {
                                if ((gc[k] & bm_k) == 0u) {
                                    s0 += ex[k]; if (met[k] > m0) m0 = met[k];
                                } else {
                                    s1 += ex[k]; if (met[k] > m1) m1 = met[k];
                                }
                            }
                            dst[2u * b + comp] =
                                (s0 > 0.0 && s1 > 0.0) ? log(s0 / s1) : (m0 - m1);
                        }
                    }
                }
            });
        } else if (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO) {
            const uint32_t n_sc = D0, nr = D1, nt = D2;
            st->mimo_p = (bm_comm_mimo_params){
                .n_sc = n_sc, .n_rx = nr, .n_tx = nt, .n_sym = 1u,
                .method = BM_COMM_MIMO_MMSE, .sic_qam_bits = 0u,
                .noise_var = 0.05f, .threads = 0u,
                .flags = BM_COMM_FLAG_MIMO_UNBIASED
            };
            const size_t h_el = (size_t)n_sc * nr * nt * 2u;
            const size_t y_el = (size_t)n_sc * nr * 2u;
            const size_t x_el = (size_t)n_sc * nt * 2u;
            const size_t s_el = (size_t)n_sc * nt;
            st->o_in0 = alloc_shared(h_el * 4u);
            st->o_in1 = alloc_shared(y_el * 4u);
            st->o_out0 = alloc_shared(x_el * 4u);
            st->o_out1 = alloc_shared(s_el * 4u);
            st->mg_in0 = alloc_shared(h_el * 4u);
            st->mg_in1 = alloc_shared(y_el * 4u);
            st->mg_out0 = alloc_shared(x_el * 4u);
            st->mg_out1 = alloc_shared(s_el * 4u);
            st->b_in0 = (float *)malloc(h_el * 4u);
            st->b_in1 = (float *)malloc(y_el * 4u);
            st->b_out0 = (float *)malloc(x_el * 4u);
            st->b_out1 = (float *)malloc(s_el * 4u);
            st->thr_c0 = (__LAPACK_float_complex *)malloc((size_t)CVS_CPU_THREADS * nt * nt * sizeof(__LAPACK_float_complex));
            st->thr_c1 = (__LAPACK_float_complex *)malloc((size_t)CVS_CPU_THREADS * nt * sizeof(__LAPACK_float_complex));
            ref0 = (double *)malloc(x_el * sizeof(double));
            ref1 = (double *)malloc(s_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->mg_in0 || !st->mg_in1 || !st->mg_out0 || !st->mg_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->thr_c0 || !st->thr_c1 || !ref0 || !ref1) {
                free(ref0); free(ref1); cvs_release(st); return BM_ERR_MEMORY;
            }
            const double h_sc = 1.0 / sqrt(2.0 * (double)nr);
            const double n_sc_sd = sqrt((double)st->mimo_p.noise_var * 0.5);
            const double qv = 0.7071067811865475;
            for (uint32_t s = 0u; s < n_sc; s++) {
                float *Hs = st->b_in0 + (size_t)s * nr * nt * 2u;
                float *ys = st->b_in1 + (size_t)s * nr * 2u;
                double xtr[16], xti[16];
                for (uint32_t t = 0u; t < nt; t++) {
                    uint64_t r = sm64(&seed);
                    xtr[t] = (r & 1u) ? qv : -qv;
                    xti[t] = (r & 2u) ? qv : -qv;
                }
                for (uint32_t r = 0u; r < nr; r++) {
                    double yr = n_sc_sd * rng_gauss(&seed);
                    double yi = n_sc_sd * rng_gauss(&seed);
                    for (uint32_t t = 0u; t < nt; t++) {
                        double hr = h_sc * rng_gauss(&seed);
                        double hi = h_sc * rng_gauss(&seed);
                        Hs[(r * nt + t) * 2u] = (float)hr;
                        Hs[(r * nt + t) * 2u + 1u] = (float)hi;
                        yr += hr * xtr[t] - hi * xti[t];
                        yi += hr * xti[t] + hi * xtr[t];
                    }
                    ys[2u * r] = (float)yr;
                    ys[2u * r + 1u] = (float)yi;
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, h_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, y_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, h_el * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, y_el * 4u);

            st->has_mpsg = build_mpsg_mimo(n_sc, nr, nt, st->mimo_p.noise_var,
                                           st->mg_in0, st->mg_in1, st->mg_out0,
                                           st->mg_out1, &st->mg_bun, &st->mg_args);

            // Pure-double Hermitian Cholesky MMSE + unbiased SINR reference
            const double nv_d = (double)st->mimo_p.noise_var;
            dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)n_sc * tid) / CVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)n_sc * (tid + 1u)) / CVS_CPU_THREADS);
                double Ar[16 * 16], Ai[16 * 16], Lr[16 * 16], Li[16 * 16];
                double br[16], bi[16], zr[16], zi[16];
                for (uint32_t s = lo; s < hi; s++) {
                    const float *Hs = st->b_in0 + (size_t)s * nr * nt * 2u;
                    const float *ys = st->b_in1 + (size_t)s * nr * 2u;
                    for (uint32_t i = 0u; i < nt; i++) {
                        double bsr = 0.0, bsi = 0.0;
                        for (uint32_t r = 0u; r < nr; r++) {
                            double hir = Hs[(r * nt + i) * 2u], hii = Hs[(r * nt + i) * 2u + 1u];
                            double yr = ys[2u * r], yi = ys[2u * r + 1u];
                            bsr += hir * yr + hii * yi;
                            bsi += hir * yi - hii * yr;
                        }
                        br[i] = bsr; bi[i] = bsi;
                        for (uint32_t j = 0u; j <= i; j++) {
                            double sr = (i == j) ? nv_d : 0.0, si = 0.0;
                            for (uint32_t r = 0u; r < nr; r++) {
                                double hir = Hs[(r * nt + i) * 2u], hii = Hs[(r * nt + i) * 2u + 1u];
                                double hjr = Hs[(r * nt + j) * 2u], hji = Hs[(r * nt + j) * 2u + 1u];
                                sr += hir * hjr + hii * hji;
                                si += hir * hji - hii * hjr;
                            }
                            Ar[i * nt + j] = sr; Ai[i * nt + j] = (i == j) ? 0.0 : si;
                        }
                    }
                    for (uint32_t j = 0u; j < nt; j++) {
                        double d = Ar[j * nt + j];
                        for (uint32_t k = 0u; k < j; k++) d -= Lr[j * nt + k] * Lr[j * nt + k] + Li[j * nt + k] * Li[j * nt + k];
                        double ljj = sqrt(d);
                        Lr[j * nt + j] = ljj; Li[j * nt + j] = 0.0;
                        for (uint32_t i = j + 1u; i < nt; i++) {
                            double sr = Ar[i * nt + j], si = Ai[i * nt + j];
                            for (uint32_t k = 0u; k < j; k++) {
                                sr -= Lr[i * nt + k] * Lr[j * nt + k] + Li[i * nt + k] * Li[j * nt + k];
                                si -= Li[i * nt + k] * Lr[j * nt + k] - Lr[i * nt + k] * Li[j * nt + k];
                            }
                            Lr[i * nt + j] = sr / ljj; Li[i * nt + j] = si / ljj;
                        }
                    }
                    for (uint32_t i = 0u; i < nt; i++) {
                        double sr = br[i], si = bi[i];
                        for (uint32_t k = 0u; k < i; k++) {
                            sr -= Lr[i * nt + k] * zr[k] - Li[i * nt + k] * zi[k];
                            si -= Lr[i * nt + k] * zi[k] + Li[i * nt + k] * zr[k];
                        }
                        zr[i] = sr / Lr[i * nt + i]; zi[i] = si / Lr[i * nt + i];
                    }
                    double xr[16], xi[16];
                    for (int i = (int)nt - 1; i >= 0; i--) {
                        double sr = zr[i], si = zi[i];
                        for (uint32_t k = (uint32_t)i + 1u; k < nt; k++) {
                            sr -= Lr[k * nt + i] * xr[k] + Li[k * nt + i] * xi[k];
                            si -= Lr[k * nt + i] * xi[k] - Li[k * nt + i] * xr[k];
                        }
                        xr[i] = sr / Lr[i * nt + i]; xi[i] = si / Lr[i * nt + i];
                    }
                    double *xo = ref0 + (size_t)s * nt * 2u;
                    double *so = ref1 + (size_t)s * nt;
                    for (uint32_t col = 0u; col < nt; col++) {
                        double wr[16] = {0}, wi[16] = {0}, d_cc = 0.0;
                        wr[col] = 1.0 / Lr[col * nt + col];
                        d_cc += wr[col] * wr[col];
                        for (uint32_t i = col + 1u; i < nt; i++) {
                            double sr = 0.0, si = 0.0;
                            for (uint32_t k = col; k < i; k++) {
                                sr -= Lr[i * nt + k] * wr[k] - Li[i * nt + k] * wi[k];
                                si -= Lr[i * nt + k] * wi[k] + Li[i * nt + k] * wr[k];
                            }
                            wr[i] = sr / Lr[i * nt + i]; wi[i] = si / Lr[i * nt + i];
                            d_cc += wr[i] * wr[i] + wi[i] * wi[i];
                        }
                        double nvd = nv_d * d_cc;
                        double bias = (1.0 - nvd) > 1e-12 ? (1.0 - nvd) : 1e-12;
                        double sinr = (nvd > 1e-20) ? (1.0 / nvd - 1.0) : 1e20;
                        so[col] = sinr > 0.0 ? sinr : 0.0;
                        xo[2u * col] = xr[col] / bias;
                        xo[2u * col + 1u] = xi[col] / bias;
                    }
                }
            });
        } else if (kind == CVS_HETERO_LDPC) {
            const uint32_t B = D0, Z = D1, max_it = D2;
            ms = bm_comm_ldpc_make_nr_bg(8u, 16u, Z, &st->ldpc_g);
            if (ms != BM_OK) { cvs_release(st); return ms; }
            st->has_ldpc_g = 1;
            ms = bm_gpu_comm_ldpc_graph_create(st->comm, &st->ldpc_g, &st->gpu_ldpc_g);
            if (ms != BM_OK || !st->gpu_ldpc_g) {
                cvs_release(st);
                return ms != BM_OK ? ms : BM_ERR_METAL;
            }
            const uint32_t n_code = 16u * Z;
            const uint32_t n_bytes = (n_code + 7u) >> 3u;
            const uint32_t k_bytes = (8u * Z + 7u) >> 3u;
            st->n_code = n_code;
            st->n_bytes = n_bytes;
            st->ldpc_p = (bm_comm_ldpc_params){
                .batch = B, .max_iters = max_it, .method = BM_COMM_LDPC_NMS,
                .alpha = 0.75f, .beta = 0.0f, .llr_clip = 64.0f,
                .threads = 0u, .flags = BM_COMM_FLAG_LDPC_EARLY_EXIT
            };
            const size_t llr_el = (size_t)B * n_code;
            const size_t bit_el = (size_t)B * n_bytes;
            const size_t c2v_s = (size_t)st->ldpc_g.n_edges * Z;
            const size_t qrow_s = (size_t)st->ldpc_g.max_row_deg * Z;
            st->o_in0 = alloc_shared(llr_el * 4u);
            st->o_out0 = alloc_shared(llr_el * 4u);
            st->o_out1 = alloc_shared(bit_el);
            st->o_out2 = alloc_shared((size_t)B * 4u);
            st->o_out3 = alloc_shared(B);
            st->mg_in0 = alloc_shared(llr_el * 4u);
            st->mg_out0 = alloc_shared(llr_el * 4u);
            st->mg_out1 = alloc_shared((size_t)B * 4u);
            st->mg_out2 = alloc_shared((size_t)B * 4u);
            st->b_in0 = (float *)malloc(llr_el * 4u);
            st->b_out0 = (float *)malloc(llr_el * 4u);
            st->b_bits0 = (uint8_t *)malloc(bit_el);
            st->b_u32_0 = (uint32_t *)malloc((size_t)B * 4u);
            st->b_u8_0 = (uint8_t *)malloc(B);
            st->thr_f0 = (float *)malloc((size_t)CVS_CPU_THREADS * n_code * 4u);
            st->thr_f1 = (float *)malloc((size_t)CVS_CPU_THREADS * c2v_s * 4u);
            st->thr_f2 = (float *)malloc((size_t)CVS_CPU_THREADS * qrow_s * 4u);
            ref0 = (double *)malloc(llr_el * sizeof(double));
            ref_b0 = (uint8_t *)malloc(bit_el);
            ref_u32 = (uint32_t *)malloc((size_t)B * 4u);
            ref_u8 = (uint8_t *)malloc(B);
            uint8_t *info_tmp = (uint8_t *)malloc(k_bytes);
            uint8_t *cw_tmp = (uint8_t *)malloc(n_bytes);
            if (!st->o_in0 || !st->o_out0 || !st->o_out1 || !st->o_out2 ||
                !st->o_out3 || !st->mg_in0 || !st->mg_out0 || !st->mg_out1 ||
                !st->mg_out2 || !st->b_in0 || !st->b_out0 || !st->b_bits0 ||
                !st->b_u32_0 || !st->b_u8_0 || !st->thr_f0 || !st->thr_f1 ||
                !st->thr_f2 || !ref0 || !ref_b0 || !ref_u32 || !ref_u8 ||
                !info_tmp || !cw_tmp) {
                free(info_tmp); free(cw_tmp); free(ref0); free(ref_b0);
                free(ref_u32); free(ref_u8); cvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t i = 0u; i < k_bytes; i++) info_tmp[i] = (uint8_t)(sm64(&seed) & 0xFFu);
                bm_comm_ldpc_encode_bits(&st->ldpc_g, info_tmp, cw_tmp);
                const double sigma = ((b % 10u) == 9u) ? 0.72 : 0.56;
                const double inv_s2 = 2.0 / (sigma * sigma);
                for (uint32_t i = 0u; i < n_code; i++) {
                    double tx = get_bit_u8(cw_tmp, i) ? -1.0 : 1.0;
                    st->b_in0[(size_t)b * n_code + i] = (float)((tx + sigma * rng_gauss(&seed)) * inv_s2);
                }
            }
            free(info_tmp); free(cw_tmp);
            memcpy(st->o_in0.contents, st->b_in0, llr_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, llr_el * 4u);

            st->has_mpsg = build_mpsg_ldpc(B, &st->ldpc_g, max_it, st->ldpc_p.alpha,
                                           st->ldpc_p.llr_clip, st->mg_in0, st->mg_out0,
                                           st->mg_out1, st->mg_out2, &st->mg_bun,
                                           &st->mg_args);

            // Pure-double independent QC-LDPC NMS reference across 10 cores
            const bm_comm_ldpc_graph *gr = &st->ldpc_g;
            const double alpha_d = (double)st->ldpc_p.alpha;
            const double clip_d = (double)st->ldpc_p.llr_clip;
            dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
                double *post = (double *)malloc((size_t)n_code * sizeof(double));
                double *c2v = (double *)malloc(c2v_s * sizeof(double));
                double *qrow = (double *)malloc(qrow_s * sizeof(double));
                if (!post || !c2v || !qrow) {
                    free(post); free(c2v); free(qrow);
                    __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
                    return;
                }
                for (uint32_t b = lo; b < hi; b++) {
                    const float *lin = st->b_in0 + (size_t)b * n_code;
                    for (uint32_t i = 0u; i < n_code; i++) post[i] = (double)lin[i];
                    int conv = 1;
                    for (uint32_t r = 0u; r < gr->n_bg_rows && conv; r++) {
                        for (uint32_t i = 0u; i < Z; i++) {
                            uint32_t par = 0u;
                            for (uint32_t e = gr->row_ptr[r]; e < gr->row_ptr[r + 1u]; e++) {
                                uint32_t vi = (i + gr->row_shift[e]) % Z;
                                par ^= (post[gr->row_col[e] * Z + vi] < 0.0) ? 1u : 0u;
                            }
                            if (par) { conv = 0; break; }
                        }
                    }
                    uint32_t it_done = 0u;
                    if (!conv) {
                        memset(c2v, 0, c2v_s * sizeof(double));
                        for (uint32_t it = 1u; it <= max_it; it++) {
                            for (uint32_t r = 0u; r < gr->n_bg_rows; r++) {
                                const uint32_t es = gr->row_ptr[r], ee = gr->row_ptr[r + 1u];
                                const uint32_t deg = ee - es;
                                for (uint32_t i = 0u; i < Z; i++) {
                                    double m1 = INFINITY, m2 = INFINITY;
                                    uint32_t a1 = 0u, ts = 0u;
                                    for (uint32_t d = 0u; d < deg; d++) {
                                        const uint32_t e = es + d;
                                        uint32_t vi = (i + gr->row_shift[e]) % Z;
                                        double q = post[gr->row_col[e] * Z + vi] - c2v[(size_t)e * Z + i];
                                        if (q > clip_d) q = clip_d;
                                        if (q < -clip_d) q = -clip_d;
                                        qrow[(size_t)d * Z + i] = q;
                                        ts ^= (q < 0.0) ? 1u : 0u;
                                        double mg = fabs(q);
                                        if (mg < m1) { m2 = m1; m1 = mg; a1 = d; }
                                        else if (mg < m2) { m2 = mg; }
                                    }
                                    for (uint32_t d = 0u; d < deg; d++) {
                                        const uint32_t e = es + d;
                                        uint32_t sg = (qrow[(size_t)d * Z + i] < 0.0) ? 1u : 0u;
                                        double om = alpha_d * ((d == a1) ? m2 : m1);
                                        c2v[(size_t)e * Z + i] = ((ts ^ sg) != 0u) ? -om : om;
                                    }
                                }
                            }
                            for (uint32_t c = 0u; c < gr->n_bg_cols; c++) {
                                for (uint32_t k = 0u; k < Z; k++) {
                                    double acc = (double)lin[c * Z + k];
                                    for (uint32_t j = gr->col_ptr[c]; j < gr->col_ptr[c + 1u]; j++) {
                                        uint32_t e = gr->col_edge[j];
                                        uint32_t ci = (k + Z - gr->row_shift[e]) % Z;
                                        acc += c2v[(size_t)e * Z + ci];
                                    }
                                    post[c * Z + k] = acc;
                                }
                            }
                            it_done = it;
                            conv = 1;
                            for (uint32_t r = 0u; r < gr->n_bg_rows && conv; r++) {
                                for (uint32_t i = 0u; i < Z; i++) {
                                    uint32_t par = 0u;
                                    for (uint32_t e = gr->row_ptr[r]; e < gr->row_ptr[r + 1u]; e++) {
                                        uint32_t vi = (i + gr->row_shift[e]) % Z;
                                        par ^= (post[gr->row_col[e] * Z + vi] < 0.0) ? 1u : 0u;
                                    }
                                    if (par) { conv = 0; break; }
                                }
                            }
                            if (conv) break;
                        }
                    }
                    memcpy(ref0 + (size_t)b * n_code, post, (size_t)n_code * sizeof(double));
                    uint8_t *bo = ref_b0 + (size_t)b * n_bytes;
                    memset(bo, 0, n_bytes);
                    for (uint32_t i = 0u; i < n_code; i++) {
                        if (post[i] < 0.0) set_bit_u8(bo, i, 1u);
                    }
                    ref_u32[b] = it_done;
                    ref_u8[b] = (uint8_t)conv;
                }
                free(post); free(c2v); free(qrow);
            });
        } else {
            // Case 6: comm.hetero.polar_scl.f32
            const uint32_t B = D0, N = D1, L = D2;
            const uint32_t k_info = N / 2u;
            const uint32_t n_bytes = (N + 7u) >> 3u;
            const uint32_t info_bytes = (k_info + 7u) >> 3u;
            st->n_bytes = n_bytes;
            st->k_info = k_info;
            st->info_bytes = info_bytes;
            st->polar_p = (bm_comm_polar_params){
                .batch = B, .n_bits = N, .list_size = L,
                .f_mode = BM_COMM_POLAR_MINSUM, .crc_kind = BM_COMM_CRC_11,
                .threads = 0u, .flags = 0u
            };
            const size_t llr_el = (size_t)B * N;
            const size_t u_el = (size_t)B * n_bytes;
            const size_t a_st = (size_t)(2u * N);
            st->o_in0 = alloc_shared(llr_el * 4u);
            st->o_in1 = alloc_shared(N);
            st->o_out0 = alloc_shared(u_el);
            st->o_out1 = alloc_shared((size_t)B * 4u);
            st->o_out2 = alloc_shared(B);
            st->b_in0 = (float *)malloc(llr_el * 4u);
            st->b_frozen = (uint8_t *)malloc(N);
            st->b_out0 = (float *)malloc((size_t)B * 4u);
            st->b_bits0 = (uint8_t *)malloc(u_el);
            st->b_u8_0 = (uint8_t *)malloc(B);
            st->thr_f0 = (float *)malloc((size_t)CVS_CPU_THREADS * L * a_st * 4u);
            st->thr_f1 = (float *)malloc((size_t)CVS_CPU_THREADS * L * a_st * 4u);
            st->thr_u0 = (uint8_t *)malloc((size_t)CVS_CPU_THREADS * 2u * L * a_st);
            st->thr_u1 = (uint8_t *)malloc((size_t)CVS_CPU_THREADS * 2u * L * N);
            ref0 = (double *)malloc((size_t)B * sizeof(double));
            ref_b0 = (uint8_t *)malloc(u_el);
            ref_u8 = (uint8_t *)malloc(B);
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->o_out2 || !st->b_in0 || !st->b_frozen || !st->b_out0 ||
                !st->b_bits0 || !st->b_u8_0 || !st->thr_f0 || !st->thr_f1 ||
                !st->thr_u0 || !st->thr_u1 || !ref0 || !ref_b0 || !ref_u8) {
                free(ref0); free(ref_b0); free(ref_u8); cvs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_comm_polar_make_frozen_mask(N, k_info, st->b_frozen);
            uint8_t u_tmp[128], x_tmp[128], msg_bits[1024];
            const uint32_t pay_bits = k_info - 11u;
            const double sigma = 0.62;
            const double inv_s2 = 2.0 / (sigma * sigma);
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t i = 0u; i < pay_bits; i++) msg_bits[i] = (uint8_t)(sm64(&seed) & 1u);
                bm_comm_crc_append(msg_bits, pay_bits, BM_COMM_CRC_11);
                memset(u_tmp, 0, n_bytes);
                uint32_t ii = 0u;
                for (uint32_t j = 0u; j < N; j++) {
                    if (!st->b_frozen[j]) {
                        if (msg_bits[ii]) set_bit_u8(u_tmp, j, 1u);
                        ii++;
                    }
                }
                bm_comm_polar_encode_bits(u_tmp, x_tmp, N);
                for (uint32_t j = 0u; j < N; j++) {
                    double tx = get_bit_u8(x_tmp, j) ? -1.0 : 1.0;
                    st->b_in0[(size_t)b * N + j] = (float)((tx + sigma * rng_gauss(&seed)) * inv_s2);
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, llr_el * 4u);
            memcpy(st->o_in1.contents, st->b_frozen, N);

            // Optional MPSGraph Polar SCL buffer + compile
            st->mg_in0 = alloc_shared(llr_el * 4u);
            st->mg_out0 = alloc_shared((size_t)B * L * N * 4u);
            st->mg_out1 = alloc_shared((size_t)B * L * 4u);
            if (st->mg_in0 && st->mg_out0 && st->mg_out1) {
                memcpy(st->mg_in0.contents, st->b_in0, llr_el * 4u);
                st->has_mpsg = build_mpsg_polar(B, N, L, st->b_frozen,
                                                st->mg_in0, st->mg_out0,
                                                st->mg_out1, &st->mg_bun,
                                                &st->mg_args);
            }

            // Pure-double leaf-by-leaf CA-SCL reference across 10 cores
            const uint32_t n_log = (uint32_t)__builtin_ctz(N);
            dispatch_apply(CVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / CVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / CVS_CPU_THREADS);
                double *alpha = (double *)malloc((size_t)L * a_st * sizeof(double));
                double *tmp_a = (double *)malloc((size_t)L * a_st * sizeof(double));
                uint8_t *beta = (uint8_t *)malloc((size_t)L * a_st);
                uint8_t *tmp_b = (uint8_t *)malloc((size_t)L * a_st);
                uint8_t *u_hat = (uint8_t *)malloc((size_t)L * N);
                uint8_t *tmp_u = (uint8_t *)malloc((size_t)L * N);
                if (!alpha || !tmp_a || !beta || !tmp_b || !u_hat || !tmp_u) {
                    free(alpha); free(tmp_a); free(beta); free(tmp_b);
                    free(u_hat); free(tmp_u);
                    __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
                    return;
                }
                for (uint32_t b = lo; b < hi; b++) {
                    double pm[8] = {0};
                    uint32_t al = 1u;
                    for (uint32_t j = 0u; j < N; j++) alpha[N + j] = (double)st->b_in0[(size_t)b * N + j];
                    ref_polar_scl_f64_rec(n_log, 0u, L, st->b_frozen, &al,
                                          alpha, beta, u_hat, tmp_a, tmp_b,
                                          tmp_u, pm, N);
                    float pm_f[8], win_pm = 0.0f;
                    for (uint32_t l = 0u; l < al; l++) pm_f[l] = (float)pm[l];
                    polar_pick_crc(N, k_info, al, st->b_frozen, u_hat, pm_f,
                                   ref_b0 + (size_t)b * n_bytes, &win_pm,
                                   ref_u8 + b);
                    ref0[b] = (double)win_pm;
                }
                free(alpha); free(tmp_a); free(beta); free(tmp_b);
                free(u_hat); free(tmp_u);
            });
        }

        if (ref_oom) {
            free(ref0); free(ref1); free(ref_b0); free(ref_b1);
            free(ref_u32); free(ref_u8);
            cvs_release(st);
            return BM_ERR_MEMORY;
        }

        // Run OURS once and verify 100% of elements against pure-double reference.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref_b0); free(ref_b1);
            free(ref_u32); free(ref_u8);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            cvs_release(st);
            return ms;
        }
        float *oo0 = (kind == CVS_HETERO_POLAR)
                         ? (float *)st->o_out1.contents
                         : (float *)st->o_out0.contents;
        float *oo1 = (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO)
                         ? (float *)st->o_out1.contents
                         : NULL;
        uint8_t *ob0 = (kind == CVS_HETERO_LDPC)
                           ? (uint8_t *)st->o_out1.contents
                           : (kind == CVS_HETERO_POLAR ? (uint8_t *)st->o_out0.contents : NULL);
        uint8_t *ob1 = NULL;
        uint32_t *ou32 = (kind == CVS_HETERO_LDPC) ? (uint32_t *)st->o_out2.contents : NULL;
        uint8_t *ou8 = (kind == CVS_HETERO_LDPC)
                           ? (uint8_t *)st->o_out3.contents
                           : (kind == CVS_HETERO_POLAR ? (uint8_t *)st->o_out2.contents : NULL);
        if (request->corrupt == VS_OURS) {
            if (oo0) oo0[0] = NAN;
            if (ob0) ob0[0] ^= 0xFFu;
        }
        verify_comm_outputs(st, oo0, oo1, ob0, ob1, ou32, ou8, ref0, ref1,
                            ref_b0, ref_b1, ref_u32, ref_u8,
                            &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                            sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all baseline candidates; pick fastest passing.
        cvs_cand cands[CVS_MAX_CANDS];
        int ncands = 0;
        if (kind == CVS_HETERO_OFDM) {
            cands[ncands++] = CC_VDSP_10C;
            cands[ncands++] = CC_VDSP_1T;
        } else if (kind == CVS_HETERO_QAM) {
            cands[ncands++] = CC_VFORCE_10C;
            cands[ncands++] = CC_GCD_10C;
        } else if (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO) {
            cands[ncands++] = CC_LAPACK_10C;
            cands[ncands++] = CC_LAPACK_1T;
        } else {
            cands[ncands++] = CC_GCD_10C;
            cands[ncands++] = CC_GCD_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = CC_MPSG_L1;
            cands[ncands++] = CC_MPSG_L0;
            cands[ncands++] = CC_MPSG_EX_L1;
            cands[ncands++] = CC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            cvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo0 = (kind == CVS_HETERO_POLAR)
                                 ? st->b_out0
                                 : (is_mpsg_cand(c) ? (float *)st->mg_out0.contents : st->b_out0);
                float *bo1 = (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO)
                                 ? (is_mpsg_cand(c) ? (float *)st->mg_out1.contents : st->b_out1)
                                 : NULL;
                if (request->corrupt == VS_BASE) {
                    if (bo0) bo0[0] = NAN;
                    if (st->b_bits0) st->b_bits0[0] ^= 0xFFu;
                }
                verify_comm_outputs(st, bo0, bo1, st->b_bits0, st->b_bits1,
                                    st->b_u32_0, st->b_u8_0, ref0, ref1,
                                    ref_b0, ref_b1, ref_u32, ref_u8,
                                    &c_pass, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < CVS_TRIAL_WARM_NS && w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[CVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < CVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, CVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med_ns = samples[CVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = cvs_cand_name(kind, c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) tpos += (size_t)nwr;
            }
            double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            // If MPSG_L1 already ran >= 1.5 s and a verified baseline is > 20x
            // faster, skip the 3 sibling opt-level variants that cannot win.
            if (c == CC_MPSG_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 1500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.05) {
                break;
            }
        }

        free(ref0); free(ref1); free(ref_b0); free(ref_b1);
        free(ref_u32); free(ref_u8);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            cvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cvs_cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double d0 = (double)D0, d1 = (double)D1, d2 = (double)D2;
        if (kind == CVS_HETERO_OFDM) {
            const double cp = (double)(D1 / 16u);
            pair->bytes = d0 * ((d1 + cp) + d1) * 8.0 + (double)st->n_pilots * 8.0;
            pair->flops = d0 * (5.0 * d1 * log2(d1) + (double)st->wiener_kw * 4.0 * d1 + 10.0 * d1);
        } else if (kind == CVS_HETERO_QAM) {
            const double K = (double)(1u << (D1 / 2u));
            pair->bytes = d0 * (8.0 + d1 * 4.0);
            pair->flops = d0 * (2.0 * (3.0 * K + K * (d1 * 0.5) + d1));
        } else if (kind == CVS_GPU_MIMO || kind == CVS_HETERO_MIMO) {
            pair->bytes = d0 * ((d1 * d2 + d1 + d2) * 8.0 + d2 * 4.0);
            pair->flops = d0 * (4.0 * d1 * d2 * d2 + (4.0 / 3.0) * d2 * d2 * d2 + 8.0 * d2 * d2 + 8.0 * d1 * d2);
        } else if (kind == CVS_HETERO_LDPC) {
            const double nc = (double)st->n_code;
            const double ne = (double)st->ldpc_g.n_edges * d1;
            pair->bytes = d0 * (nc * 8.0 + (double)st->n_bytes);
            pair->flops = d0 * d2 * (6.0 * ne);
        } else {
            pair->bytes = d0 * (d1 * 4.0 + (double)st->n_bytes + (double)st->info_bytes);
            pair->flops = d0 * d2 * (3.0 * d1 * log2(d1));
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        return BM_OK;
    }
}
