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

#include <baremetal/rf.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define RFVS_CPU_THREADS 10u
#define RFVS_TRIAL_SAMPLES 3
#define RFVS_TRIAL_WARM_NS 15000000ull
#define RFVS_SPIN_TIMEOUT_NS 60000000000ull
#define RFVS_MAX_CANDS 8
#define RFVS_MAX_RAM_BYTES (6ull << 30)
#define RFVS_PI 3.14159265358979323846
#define RFVS_TWO_PI 6.28318530717958647692
#define RFVS_TAYLOR_F1 0.341897257
#define RFVS_TAYLOR_F2 (-0.0149964777)
#define RFVS_TAYLOR_F3 0.00372906027
#define RFVS_TAYLOR_INV_PEAK 0.601952851

typedef enum rfvs_kind {
    RVS_HETERO_PC = 0,
    RVS_GPU_RD = 1,
    RVS_GPU_CFAR = 2,
    RVS_HETERO_DAS = 3,
    RVS_GPU_MVDR = 4,
    RVS_GPU_MUSIC = 5,
} rfvs_kind;

typedef enum rfvs_cand {
    RC_VDSP_10C = 0,
    RC_VDSP_1T = 1,
    RC_GCD_10C = 2,
    RC_VFORCE_10C = 3,
    RC_LAPACK_10C = 4,
    RC_LAPACK_ALT_10C = 5,
    RC_LAPACK_1T = 6,
    RC_MPSG_L1 = 7,
    RC_MPSG_L0 = 8,
    RC_MPSG_EX_L1 = 9,
    RC_MPSG_EX_L0 = 10,
} rfvs_cand;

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

static inline int is_mpsg_cand(rfvs_cand c)
{
    return c >= RC_MPSG_L1 && c <= RC_MPSG_EX_L0;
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

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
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
    return [g_rvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_rvs_sig;
    [mcb encodeSignalEvent:g_rvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_rvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > RFVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline double eval_win_f64(bm_rf_window win, uint32_t i, uint32_t n)
{
    if (win == BM_RF_WIN_RECT || n <= 1u) return 1.0;
    const double t = (double)i / (double)n;
    if (win == BM_RF_WIN_HANN) return 0.5 - 0.5 * cos(RFVS_TWO_PI * t);
    if (win == BM_RF_WIN_HAMMING) return 0.54 - 0.46 * cos(RFVS_TWO_PI * t);
    if (win == BM_RF_WIN_BLACKMAN) {
        return 0.42 - 0.5 * cos(RFVS_TWO_PI * t) + 0.08 * cos(2.0 * RFVS_TWO_PI * t);
    }
    const double ph = RFVS_TWO_PI * ((double)i + 0.5) / (double)n;
    const double s = 1.0 + 2.0 * (-RFVS_TAYLOR_F1 * cos(ph) +
                                  RFVS_TAYLOR_F2 * cos(2.0 * ph) -
                                  RFVS_TAYLOR_F3 * cos(3.0 * ph));
    return s * RFVS_TAYLOR_INV_PEAK;
}

static inline int cfar_mirror(int idx, int n)
{
    if (n <= 1) return 0;
    while (idx < 0 || idx >= n) {
        if (idx < 0) idx = -idx;
        if (idx >= n) idx = 2 * n - 2 - idx;
    }
    return idx;
}

static inline int cfar_wrap(int idx, int n)
{
    int r = idx % n;
    return r < 0 ? r + n : r;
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_rvs_dev];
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

static NSArray<MPSGraphTensorData *> *rvs_map_order(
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

static void rvs_build_args(const rvs_mps_bundle *b,
                           NSArray<MPSGraphTensorData *> *in_vals,
                           NSArray<MPSGraphTensorData *> *out_vals,
                           rvs_mps_args *dst)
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
                        ? rvs_map_order(b->ex_l1.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l1_out = b->ex_l1
                         ? rvs_map_order(b->ex_l1.targetTensors, b->target_order, out_vals)
                         : nil;
    dst->ex_l0_in = b->ex_l0
                        ? rvs_map_order(b->ex_l0.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l0_out = b->ex_l0
                         ? rvs_map_order(b->ex_l0.targetTensors, b->target_order, out_vals)
                         : nil;
}

static bm_status rvs_encode_bundle(MPSCommandBuffer *mcb,
                                   const rvs_mps_bundle *b,
                                   const rvs_mps_args *a, rfvs_cand c)
{
    if (c == RC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == RC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == RC_MPSG_EX_L1) {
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

typedef struct rfvs_state {
    rfvs_kind kind;
    rfvs_cand base_cand;
    bm_gpu_rf *rf;

    // Shape fields
    uint32_t d0, d1, d2;
    uint32_t n_fft, ref_len, out_len, n_snap, n_sources;

    // Params
    bm_rf_pulse_compress_params pc_p;
    bm_rf_range_doppler_params rd_p;
    bm_rf_cfar2d_params cfar_p;
    bm_rf_das_params das_p;
    bm_rf_doa_params doa_p;

    // Ours Metal buffers
    id<MTLBuffer> o_in0, o_in1, o_in2, o_in3;
    id<MTLBuffer> o_out0, o_out1, o_out2, o_out3;

    // MPSGraph Metal buffers + bundle
    int has_mpsg;
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3;
    id<MTLBuffer> mg_out0, mg_out1;
    rvs_mps_bundle mg_bun;
    rvs_mps_args mg_args;

    // CPU baseline input/output copies (independent of ours!)
    float *b_in0, *b_in1, *b_in2, *b_in3;
    float *b_out0;
    uint8_t *b_mask;
    bm_rf_cfar_det *b_dets;
    uint32_t b_det_cnt;

    // Pre-allocated zero-malloc baseline scratch
    FFTSetup vdsp_fast;
    FFTSetup vdsp_slow;
    float *win_fast;
    float *win_slow;
    // Per-thread scratch pools (10 threads max)
    float *thr_f0; // vDSP vr / sat / R_row / DAS dist
    float *thr_f1; // vDSP vi / R_col / DAS tmp
    float *thr_f2; // vDSP tr / Y
    float *thr_f3; // vDSP ti / eig / rwork
    double *thr_sat; // CFAR integral images
    float *rd_thr_acc; // per-thread RD power maps
    float *rd_pc_buf; // per-thread pulse-compressed [n_pulses * n_samples * 2]
    uint32_t *cfar_pm_cnt;
    bm_rf_cfar_det *cfar_pm_dets;
    uint32_t cfar_pm_cap;
    // LAPACK workspaces (pre-queried per thread)
    __LAPACK_float_complex *lap_work;
    float *lap_rwork;
    __LAPACK_int *lap_iwork;
    __LAPACK_int lap_lwork, lap_lrwork, lap_liwork;
    __LAPACK_int lap_lwork_ev, lap_lrwork_ev;
} rfvs_state;

static void rfvs_release(void *ptr)
{
    rfvs_state *st = (rfvs_state *)ptr;
    if (st == NULL) return;
    bm_gpu_rf_free(st->rf);
    st->o_in0 = nil; st->o_in1 = nil; st->o_in2 = nil; st->o_in3 = nil;
    st->o_out0 = nil; st->o_out1 = nil; st->o_out2 = nil; st->o_out3 = nil;
    st->mg_in0 = nil; st->mg_in1 = nil; st->mg_in2 = nil; st->mg_in3 = nil;
    st->mg_out0 = nil; st->mg_out1 = nil;
    rvs_mps_bundle_clear(&st->mg_bun);
    rvs_mps_args_clear(&st->mg_args);
    free(st->b_in0); free(st->b_in1); free(st->b_in2); free(st->b_in3);
    free(st->b_out0); free(st->b_mask); free(st->b_dets);
    if (st->vdsp_fast) vDSP_destroy_fftsetup(st->vdsp_fast);
    if (st->vdsp_slow) vDSP_destroy_fftsetup(st->vdsp_slow);
    free(st->win_fast); free(st->win_slow);
    free(st->thr_f0); free(st->thr_f1); free(st->thr_f2); free(st->thr_f3);
    free(st->thr_sat); free(st->rd_thr_acc); free(st->rd_pc_buf);
    free(st->cfar_pm_cnt); free(st->cfar_pm_dets);
    free(st->lap_work); free(st->lap_rwork); free(st->lap_iwork);
    free(st);
}

static const char *rfvs_cand_name(rfvs_kind kind, rfvs_cand c)
{
    (void)kind;
    switch (c) {
    case RC_VDSP_10C: return "vDSP_10c";
    case RC_VDSP_1T: return "vDSP_1T";
    case RC_GCD_10C: return "gcd_10c";
    case RC_VFORCE_10C: return "vForce_10c";
    case RC_LAPACK_10C:
        return kind == RVS_GPU_MVDR ? "cpotrf_10c" : "cheevd_10c";
    case RC_LAPACK_ALT_10C: return "cheev_10c";
    case RC_LAPACK_1T:
        return kind == RVS_GPU_MVDR ? "cpotrf_1T" : "cheevd_1T";
    case RC_MPSG_L1: return "mpsg.L1.ev";
    case RC_MPSG_L0: return "mpsg.L0.ev";
    case RC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case RC_MPSG_EX_L0: return "mpsg.exL0.ev";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// MPSGraph Builders
// ---------------------------------------------------------------------------

// 1. MPSGraph Pulse Compression (Hamming window + FFT * conj(H) + IFFT + slice)
static int build_mpsg_pc(uint32_t B, uint32_t ns, uint32_t rl, uint32_t nf,
                         const float *win_f, id<MTLBuffer> bx,
                         id<MTLBuffer> bref, id<MTLBuffer> bout,
                         rvs_mps_bundle *bun, rvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_x = @[ @(B), @(ns) ];
    NSArray<NSNumber *> *sh_r = @[ @(rl) ];
    MPSGraphTensor *tx = [g placeholderWithShape:sh_x
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"x"];
    MPSGraphTensor *tr = [g placeholderWithShape:sh_r
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"ref"];
    NSData *wdata = [NSData dataWithBytes:win_f length:(size_t)ns * 4u];
    MPSGraphTensor *tw = [g constantWithData:wdata
                                       shape:@[ @1, @(ns) ]
                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensor *xr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:tx name:nil]
                                            secondaryTensor:tw name:nil];
    MPSGraphTensor *xi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:tx name:nil]
                                            secondaryTensor:tw name:nil];
    NSInteger pad_x = (NSInteger)(nf - ns);
    if (pad_x > 0) {
        xr = [g padTensor:xr withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0, @0 ] rightPadding:@[ @0, @(pad_x) ]
            constantValue:0.0 name:nil];
        xi = [g padTensor:xi withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0, @0 ] rightPadding:@[ @0, @(pad_x) ]
            constantValue:0.0 name:nil];
    }
    MPSGraphTensor *xc = [g complexTensorWithRealTensor:xr imaginaryTensor:xi name:nil];

    MPSGraphTensor *rr = [g realPartOfTensor:tr name:nil];
    MPSGraphTensor *ri = [g imaginaryPartOfTensor:tr name:nil];
    NSInteger pad_r = (NSInteger)(nf - rl);
    if (pad_r > 0) {
        rr = [g padTensor:rr withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0 ] rightPadding:@[ @(pad_r) ]
            constantValue:0.0 name:nil];
        ri = [g padTensor:ri withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0 ] rightPadding:@[ @(pad_r) ]
            constantValue:0.0 name:nil];
    }
    MPSGraphTensor *rc = [g complexTensorWithRealTensor:rr imaginaryTensor:ri name:nil];

    MPSGraphFFTDescriptor *fwd = [MPSGraphFFTDescriptor descriptor];
    fwd.inverse = NO;
    fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *inv = [MPSGraphFFTDescriptor descriptor];
    inv.inverse = YES;
    inv.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *Xf = [g fastFourierTransformWithTensor:xc axes:@[ @1 ]
                                                descriptor:fwd name:nil];
    MPSGraphTensor *Hf = [g fastFourierTransformWithTensor:rc axes:@[ @0 ]
                                                descriptor:fwd name:nil];
    MPSGraphTensor *Hc = [g reshapeTensor:[g conjugateWithTensor:Hf name:nil]
                                withShape:@[ @1, @(nf) ] name:nil];
    MPSGraphTensor *Yf = [g multiplicationWithPrimaryTensor:Xf secondaryTensor:Hc name:nil];
    MPSGraphTensor *yc = [g fastFourierTransformWithTensor:Yf axes:@[ @1 ]
                                                descriptor:inv name:nil];
    MPSGraphTensor *yo = [g sliceTensor:yc dimension:1 start:0 length:(NSInteger)ns name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ tx, tr ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_r dataType:MPSDataTypeComplexFloat32]
    ];
    if (!rvs_bundle_compile(bun, g, feeds, ft, @[ yo ])) return 0;
    MPSGraphTensorData *dx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:sh_x
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *dr = [[MPSGraphTensorData alloc] initWithMTLBuffer:bref shape:sh_r
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc] initWithMTLBuffer:bout shape:sh_x
                                                                  dataType:MPSDataTypeComplexFloat32];
    rvs_build_args(bun, @[ dx, dr ], @[ dy ], args);
    return 1;
}

// 2. MPSGraph Range-Doppler Cube (fast PC + slow Taylor FFT + fftshift + incoherent sum)
static int build_mpsg_rd(uint32_t nrx, uint32_t np, uint32_t ns, uint32_t rl,
                         uint32_t nf, const float *wf, const float *ws,
                         id<MTLBuffer> bcpi, id<MTLBuffer> bref,
                         id<MTLBuffer> brd, rvs_mps_bundle *bun,
                         rvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_c = @[ @(nrx), @(np), @(ns) ];
    NSArray<NSNumber *> *sh_r = @[ @(rl) ];
    NSArray<NSNumber *> *sh_o = @[ @(np), @(ns) ];
    MPSGraphTensor *tc = [g placeholderWithShape:sh_c
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"cpi"];
    MPSGraphTensor *tr = [g placeholderWithShape:sh_r
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"ref"];
    MPSGraphTensor *twf = [g constantWithData:[NSData dataWithBytes:wf length:(size_t)ns * 4u]
                                        shape:@[ @1, @1, @(ns) ]
                                     dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tws = [g constantWithData:[NSData dataWithBytes:ws length:(size_t)np * 4u]
                                        shape:@[ @1, @(np), @1 ]
                                     dataType:MPSDataTypeFloat32];

    MPSGraphTensor *xr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:tc name:nil]
                                            secondaryTensor:twf name:nil];
    MPSGraphTensor *xi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:tc name:nil]
                                            secondaryTensor:twf name:nil];
    NSInteger pad_x = (NSInteger)(nf - ns);
    if (pad_x > 0) {
        xr = [g padTensor:xr withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0, @0, @0 ] rightPadding:@[ @0, @0, @(pad_x) ]
            constantValue:0.0 name:nil];
        xi = [g padTensor:xi withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0, @0, @0 ] rightPadding:@[ @0, @0, @(pad_x) ]
            constantValue:0.0 name:nil];
    }
    MPSGraphTensor *xc = [g complexTensorWithRealTensor:xr imaginaryTensor:xi name:nil];

    MPSGraphTensor *rr = [g realPartOfTensor:tr name:nil];
    MPSGraphTensor *ri = [g imaginaryPartOfTensor:tr name:nil];
    NSInteger pad_r = (NSInteger)(nf - rl);
    if (pad_r > 0) {
        rr = [g padTensor:rr withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0 ] rightPadding:@[ @(pad_r) ]
            constantValue:0.0 name:nil];
        ri = [g padTensor:ri withPaddingMode:MPSGraphPaddingModeZero
              leftPadding:@[ @0 ] rightPadding:@[ @(pad_r) ]
            constantValue:0.0 name:nil];
    }
    MPSGraphTensor *rc = [g complexTensorWithRealTensor:rr imaginaryTensor:ri name:nil];

    MPSGraphFFTDescriptor *fwd = [MPSGraphFFTDescriptor descriptor];
    fwd.inverse = NO;
    fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *inv = [MPSGraphFFTDescriptor descriptor];
    inv.inverse = YES;
    inv.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *Xf = [g fastFourierTransformWithTensor:xc axes:@[ @2 ]
                                                descriptor:fwd name:nil];
    MPSGraphTensor *Hf = [g fastFourierTransformWithTensor:rc axes:@[ @0 ]
                                                descriptor:fwd name:nil];
    MPSGraphTensor *Hc = [g reshapeTensor:[g conjugateWithTensor:Hf name:nil]
                                withShape:@[ @1, @1, @(nf) ] name:nil];
    MPSGraphTensor *pc_full = [g fastFourierTransformWithTensor:
        [g multiplicationWithPrimaryTensor:Xf secondaryTensor:Hc name:nil]
                                                           axes:@[ @2 ]
                                                     descriptor:inv name:nil];
    MPSGraphTensor *pc = [g sliceTensor:pc_full dimension:2 start:0 length:(NSInteger)ns name:nil];
    MPSGraphTensor *pr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:pc name:nil]
                                            secondaryTensor:tws name:nil];
    MPSGraphTensor *pi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:pc name:nil]
                                            secondaryTensor:tws name:nil];
    MPSGraphTensor *dop = [g fastFourierTransformWithTensor:
        [g complexTensorWithRealTensor:pr imaginaryTensor:pi name:nil]
                                                       axes:@[ @1 ]
                                                 descriptor:fwd name:nil];
    MPSGraphTensor *dr_p = [g realPartOfTensor:dop name:nil];
    MPSGraphTensor *di_p = [g imaginaryPartOfTensor:dop name:nil];
    MPSGraphTensor *pw = [g additionWithPrimaryTensor:[g squareWithTensor:dr_p name:nil]
                                      secondaryTensor:[g squareWithTensor:di_p name:nil]
                                                 name:nil];
    MPSGraphTensor *sum_rx = [g reshapeTensor:[g reductionSumWithTensor:pw axes:@[ @0 ] name:nil]
                                    withShape:sh_o name:nil];
    NSInteger hd = (NSInteger)(np >> 1u);
    MPSGraphTensor *s0 = [g sliceTensor:sum_rx dimension:0 start:hd length:hd name:nil];
    MPSGraphTensor *s1 = [g sliceTensor:sum_rx dimension:0 start:0 length:hd name:nil];
    MPSGraphTensor *rd_out = [g concatTensors:@[ s0, s1 ] dimension:0 name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ tc, tr ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_r dataType:MPSDataTypeComplexFloat32]
    ];
    if (!rvs_bundle_compile(bun, g, feeds, ft, @[ rd_out ])) return 0;
    MPSGraphTensorData *dc = [[MPSGraphTensorData alloc] initWithMTLBuffer:bcpi shape:sh_c
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *dr = [[MPSGraphTensorData alloc] initWithMTLBuffer:bref shape:sh_r
                                                                  dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *do_ = [[MPSGraphTensorData alloc] initWithMTLBuffer:brd shape:sh_o
                                                                   dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, @[ dc, dr ], @[ do_ ], args);
    return 1;
}

// 3. MPSGraph 2D CA-CFAR + exact 3x3 NMS (Doppler wrap + Range mirror)
static int build_mpsg_cfar(uint32_t M, uint32_t D, uint32_t R,
                           const bm_rf_cfar2d_params *cp, id<MTLBuffer> bp,
                           id<MTLBuffer> bthr, id<MTLBuffer> bmask,
                           rvs_mps_bundle *bun, rvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_p = @[ @(M), @(D), @(R), @1 ];
    NSArray<NSNumber *> *sh_m = @[ @(M), @(D), @(R) ];
    MPSGraphTensor *tp = [g placeholderWithShape:sh_p
                                        dataType:MPSDataTypeFloat32
                                            name:@"power"];
    const uint32_t gd = cp->guard_doppler, gr = cp->guard_range;
    const uint32_t td = cp->train_doppler, tr = cp->train_range;
    const uint32_t hd = gd + td, hr = gr + tr;
    const uint32_t kh = 2u * hd + 1u, kw = 2u * hr + 1u;
    const uint32_t n_train = bm_rf_cfar2d_train_count(gd, gr, td, tr);

    // Circular wrap Doppler (axis 1), reflect-pad Range (axis 2)
    MPSGraphTensor *top = [g sliceTensor:tp dimension:1 start:(NSInteger)(D - hd)
                                  length:(NSInteger)hd name:nil];
    MPSGraphTensor *bot = [g sliceTensor:tp dimension:1 start:0
                                  length:(NSInteger)hd name:nil];
    MPSGraphTensor *pw_d = [g concatTensors:@[ top, tp, bot ] dimension:1 name:nil];
    MPSGraphTensor *pw_pad = [g padTensor:pw_d
                          withPaddingMode:MPSGraphPaddingModeReflect
                              leftPadding:@[ @0, @0, @(hr), @0 ]
                             rightPadding:@[ @0, @0, @(hr), @0 ]
                            constantValue:0.0 name:nil];

    float *kw_buf = (float *)calloc((size_t)kh * kw, sizeof(float));
    if (!kw_buf) return 0;
    const float wval = cp->alpha / (float)n_train;
    for (uint32_t y = 0u; y < kh; y++) {
        for (uint32_t x = 0u; x < kw; x++) {
            int dy = (int)y - (int)hd, dx = (int)x - (int)hr;
            if (abs(dy) <= (int)gd && abs(dx) <= (int)gr) continue;
            kw_buf[(size_t)y * kw + x] = wval;
        }
    }
    MPSGraphTensor *tw = [g constantWithData:[NSData dataWithBytes:kw_buf
                                                            length:(size_t)kh * kw * 4u]
                                       shape:@[ @(kh), @(kw), @1, @1 ]
                                    dataType:MPSDataTypeFloat32];
    free(kw_buf);
    MPSGraphConvolution2DOpDescriptor *cd =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1
                                                  dilationRateInX:1 dilationRateInY:1
                                                           groups:1
                                                     paddingStyle:MPSGraphPaddingStyleExplicit
                                                       dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                                                    weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphTensor *thr = [g convolution2DWithSourceTensor:pw_pad
                                             weightsTensor:tw
                                                descriptor:cd name:nil];
    MPSGraphTensor *hit = [g greaterThanWithPrimaryTensor:tp secondaryTensor:thr name:nil];

    // Exact 3x3 NMS with deterministic tie-break
    MPSGraphTensor *n_top = [g sliceTensor:tp dimension:1 start:(NSInteger)(D - 1u) length:1 name:nil];
    MPSGraphTensor *n_bot = [g sliceTensor:tp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *n_d = [g concatTensors:@[ n_top, tp, n_bot ] dimension:1 name:nil];
    MPSGraphTensor *n_pad = [g padTensor:n_d withPaddingMode:MPSGraphPaddingModeConstant
                             leftPadding:@[ @0, @0, @1, @0 ] rightPadding:@[ @0, @0, @1, @0 ]
                           constantValue:-1.0 name:nil];
    for (int dd = -1; dd <= 1; dd++) {
        for (int dr = -1; dr <= 1; dr++) {
            if (dd == 0 && dr == 0) continue;
            MPSGraphTensor *nb = [g sliceTensor:n_pad dimension:1 start:(dd + 1) length:(NSInteger)D name:nil];
            nb = [g sliceTensor:nb dimension:2 start:(dr + 1) length:(NSInteger)R name:nil];
            MPSGraphTensor *ok = (dd < 0 || (dd == 0 && dr < 0))
                                     ? [g greaterThanWithPrimaryTensor:tp secondaryTensor:nb name:nil]
                                     : [g greaterThanOrEqualToWithPrimaryTensor:tp secondaryTensor:nb name:nil];
            hit = [g logicalANDWithPrimaryTensor:hit secondaryTensor:ok name:nil];
        }
    }
    MPSGraphTensor *mask_u8 = [g castTensor:[g reshapeTensor:hit withShape:sh_m name:nil]
                                     toType:MPSDataTypeUInt8 name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ tp ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:MPSDataTypeFloat32]
    ];
    if (!rvs_bundle_compile(bun, g, feeds, ft, @[ thr, mask_u8 ])) return 0;
    MPSGraphTensorData *dp = [[MPSGraphTensorData alloc] initWithMTLBuffer:bp shape:sh_p
                                                                  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dt = [[MPSGraphTensorData alloc] initWithMTLBuffer:bthr shape:sh_p
                                                                  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dm = [[MPSGraphTensorData alloc] initWithMTLBuffer:bmask shape:sh_m
                                                                  dataType:MPSDataTypeUInt8];
    rvs_build_args(bun, @[ dp ], @[ dt, dm ], args);
    return 1;
}

// 4. MPSGraph Zero-Materialization 3D DAS (forLoop over sensors in chunks of 1)
static int build_mpsg_das(uint32_t nrx, uint32_t ns, uint32_t npts,
                          const bm_rf_das_params *dp, id<MTLBuffer> brx,
                          id<MTLBuffer> bpos, id<MTLBuffer> bpts,
                          id<MTLBuffer> bapod, id<MTLBuffer> bout,
                          rvs_mps_bundle *bun, rvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_rx = @[ @(nrx * ns) ];
    NSArray<NSNumber *> *sh_pos = @[ @(nrx), @3 ];
    NSArray<NSNumber *> *sh_pts = @[ @(npts), @3 ];
    NSArray<NSNumber *> *sh_ap = @[ @(nrx) ];
    NSArray<NSNumber *> *sh_o = @[ @(npts) ];

    MPSGraphTensor *trx = [g placeholderWithShape:sh_rx dataType:MPSDataTypeFloat32 name:@"rx"];
    MPSGraphTensor *tpos = [g placeholderWithShape:sh_pos dataType:MPSDataTypeFloat32 name:@"pos"];
    MPSGraphTensor *tpts = [g placeholderWithShape:sh_pts dataType:MPSDataTypeFloat32 name:@"pts"];
    MPSGraphTensor *tap = [g placeholderWithShape:sh_ap dataType:MPSDataTypeFloat32 name:@"ap"];

    MPSGraphTensor *px = [g sliceTensor:tpts dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *py = [g sliceTensor:tpts dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *pz = [g sliceTensor:tpts dimension:1 start:2 length:1 name:nil];
    px = [g reshapeTensor:px withShape:sh_o name:nil];
    py = [g reshapeTensor:py withShape:sh_o name:nil];
    pz = [g reshapeTensor:pz withShape:sh_o name:nil];

    // Two-way TX distance (tx_pos = {0, 0, 0})
    MPSGraphTensor *d_tx = [g squareRootWithTensor:
        [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:px name:nil]
                                                  secondaryTensor:[g squareWithTensor:py name:nil] name:nil]
                     secondaryTensor:[g squareWithTensor:pz name:nil] name:nil] name:nil];

    MPSGraphTensor *c_icfs = [g constantWithScalar:(double)dp->fs / (double)dp->c_sound
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_t0fs = [g constantWithScalar:(double)dp->t0 * (double)dp->fs
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_maxs = [g constantWithScalar:(double)(ns - 1u) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_i0 = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_im1 = [g constantWithScalar:-1 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_ip1 = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_ip2 = [g constantWithScalar:2 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_ihi = [g constantWithScalar:(double)(ns - 1u) dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_ns = [g constantWithScalar:(double)ns dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_m05 = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_p05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_15 = [g constantWithScalar:1.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m15 = [g constantWithScalar:-1.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m25 = [g constantWithScalar:-2.5 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *acc0 = [g constantWithScalar:0.0 shape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphTensor *n_it = [g constantWithScalar:(double)nrx dataType:MPSDataTypeInt32];
    NSArray<MPSGraphTensor *> *res =
        [g forLoopWithNumberOfIterations:n_it
                    initialBodyArguments:@[ acc0 ]
                                    body:^NSArray<MPSGraphTensor *> *(
                                        MPSGraphTensor *idx,
                                        NSArray<MPSGraphTensor *> *ia) {
        MPSGraphTensor *acc = ia[0];
        MPSGraphTensor *rp = [g reshapeTensor:
            [g gatherWithUpdatesTensor:tpos indicesTensor:idx axis:0 batchDimensions:0 name:nil]
                                    withShape:@[ @3 ] name:nil];
        MPSGraphTensor *rx0 = [g sliceTensor:rp dimension:0 start:0 length:1 name:nil];
        MPSGraphTensor *ry0 = [g sliceTensor:rp dimension:0 start:1 length:1 name:nil];
        MPSGraphTensor *rz0 = [g sliceTensor:rp dimension:0 start:2 length:1 name:nil];
        MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:px secondaryTensor:rx0 name:nil];
        MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:py secondaryTensor:ry0 name:nil];
        MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:pz secondaryTensor:rz0 name:nil];
        MPSGraphTensor *d_rx = [g squareRootWithTensor:
            [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                                                      secondaryTensor:[g squareWithTensor:dy name:nil] name:nil]
                         secondaryTensor:[g squareWithTensor:dz name:nil] name:nil] name:nil];
        MPSGraphTensor *dist = [g additionWithPrimaryTensor:d_tx secondaryTensor:d_rx name:nil];
        MPSGraphTensor *s = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dist secondaryTensor:c_icfs name:nil]
                                            secondaryTensor:c_t0fs name:nil];
        MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:s secondaryTensor:c_0 name:nil]
                                            secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:s secondaryTensor:c_maxs name:nil] name:nil];
        MPSGraphTensor *sc = [g clampWithTensor:s minValueTensor:c_0 maxValueTensor:c_maxs name:nil];
        MPSGraphTensor *fl = [g floorWithTensor:sc name:nil];
        MPSGraphTensor *f = [g subtractionWithPrimaryTensor:sc secondaryTensor:fl name:nil];
        MPSGraphTensor *i0 = [g castTensor:fl toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *base = [g multiplicationWithPrimaryTensor:idx secondaryTensor:c_ns name:nil];
        MPSGraphTensor *j0 = [g additionWithPrimaryTensor:base secondaryTensor:[g clampWithTensor:[g additionWithPrimaryTensor:i0 secondaryTensor:c_im1 name:nil] minValueTensor:c_i0 maxValueTensor:c_ihi name:nil] name:nil];
        MPSGraphTensor *j1 = [g additionWithPrimaryTensor:base secondaryTensor:i0 name:nil];
        MPSGraphTensor *j2 = [g additionWithPrimaryTensor:base secondaryTensor:[g clampWithTensor:[g additionWithPrimaryTensor:i0 secondaryTensor:c_ip1 name:nil] minValueTensor:c_i0 maxValueTensor:c_ihi name:nil] name:nil];
        MPSGraphTensor *j3 = [g additionWithPrimaryTensor:base secondaryTensor:[g clampWithTensor:[g additionWithPrimaryTensor:i0 secondaryTensor:c_ip2 name:nil] minValueTensor:c_i0 maxValueTensor:c_ihi name:nil] name:nil];
        MPSGraphTensor *y0 = [g gatherWithUpdatesTensor:trx indicesTensor:j0 axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *y1 = [g gatherWithUpdatesTensor:trx indicesTensor:j1 axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *y2 = [g gatherWithUpdatesTensor:trx indicesTensor:j2 axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *y3 = [g gatherWithUpdatesTensor:trx indicesTensor:j3 axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *w0 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m05 secondaryTensor:f name:nil] secondaryTensor:c_1 name:nil] secondaryTensor:f name:nil] secondaryTensor:c_m05 name:nil] secondaryTensor:f name:nil];
        MPSGraphTensor *w1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_15 secondaryTensor:f name:nil] secondaryTensor:c_m25 name:nil] secondaryTensor:f name:nil] secondaryTensor:f name:nil] secondaryTensor:c_1 name:nil];
        MPSGraphTensor *w2 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m15 secondaryTensor:f name:nil] secondaryTensor:c_2 name:nil] secondaryTensor:f name:nil] secondaryTensor:c_p05 name:nil] secondaryTensor:f name:nil];
        MPSGraphTensor *w3 = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_p05 secondaryTensor:f name:nil] secondaryTensor:c_m05 name:nil] secondaryTensor:f name:nil] secondaryTensor:f name:nil];
        MPSGraphTensor *val = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w0 secondaryTensor:y0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:w1 secondaryTensor:y1 name:nil] name:nil]
                                           secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:w2 secondaryTensor:y2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:w3 secondaryTensor:y3 name:nil] name:nil] name:nil];
        val = [g selectWithPredicateTensor:ok truePredicateTensor:val falsePredicateTensor:c_0 name:nil];
        MPSGraphTensor *aw = [g gatherWithUpdatesTensor:tap indicesTensor:idx axis:0 batchDimensions:0 name:nil];
        return @[ [g additionWithPrimaryTensor:acc secondaryTensor:[g multiplicationWithPrimaryTensor:aw secondaryTensor:val name:nil] name:nil] ];
    } name:nil];
    MPSGraphTensor *yout = res[0];

    NSArray<MPSGraphTensor *> *feeds = @[ trx, tpos, tpts, tap ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_rx dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_pos dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_pts dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_ap dataType:MPSDataTypeFloat32],
    ];
    if (!rvs_bundle_compile(bun, g, feeds, ft, @[ yout ])) return 0;
    NSArray<MPSGraphTensorData *> *in_d = @[
        [[MPSGraphTensorData alloc] initWithMTLBuffer:brx shape:sh_rx dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bpos shape:sh_pos dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bpts shape:sh_pts dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:bapod shape:sh_ap dataType:MPSDataTypeFloat32],
    ];
    MPSGraphTensorData *out_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:bout shape:sh_o dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, in_d, @[ out_d ], args);
    return 1;
}

// 5. MPSGraph MVDR DoA via 2M x 2M real-equivalent SPD matrix inverse
static int build_mpsg_mvdr(uint32_t B, uint32_t M, uint32_t K, uint32_t G,
                           float diag_load, float floor_eps,
                           id<MTLBuffer> bx, id<MTLBuffer> bst,
                           id<MTLBuffer> bspec, rvs_mps_bundle *bun,
                           rvs_mps_args *args)
{
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh_x = @[ @(B), @(M), @(K), @2 ];
    NSArray<NSNumber *> *sh_s = @[ @(G), @(M), @2 ];
    NSArray<NSNumber *> *sh_o = @[ @(B), @(G) ];
    MPSGraphTensor *tx = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"X"];
    MPSGraphTensor *ts = [g placeholderWithShape:sh_s dataType:MPSDataTypeFloat32 name:@"A"];

    MPSGraphTensor *xr = [g reshapeTensor:[g sliceTensor:tx dimension:3 start:0 length:1 name:nil]
                                withShape:@[ @(B), @(M), @(K) ] name:nil];
    MPSGraphTensor *xi = [g reshapeTensor:[g sliceTensor:tx dimension:3 start:1 length:1 name:nil]
                                withShape:@[ @(B), @(M), @(K) ] name:nil];
    MPSGraphTensor *xrt = [g transposeTensor:xr dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *xit = [g transposeTensor:xi dimension:1 withDimension:2 name:nil];

    MPSGraphTensor *c_ik = [g constantWithScalar:1.0 / (double)K dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Rr = [g multiplicationWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:xr secondaryTensor:xrt name:nil]
                     secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:xi secondaryTensor:xit name:nil] name:nil]
                                            secondaryTensor:c_ik name:nil];
    MPSGraphTensor *Ri = [g multiplicationWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:xi secondaryTensor:xrt name:nil]
                        secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:xr secondaryTensor:xit name:nil] name:nil]
                                            secondaryTensor:c_ik name:nil];
    // FBSS: R = 0.5 * (R + J * conj(R) * J) -> reverse axes 1 & 2, negate imag
    MPSGraphTensor *c_h = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Rr_rev = [g reverseTensor:Rr axes:@[ @1, @2 ] name:nil];
    MPSGraphTensor *Ri_rev = [g reverseTensor:Ri axes:@[ @1, @2 ] name:nil];
    Rr = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:Rr secondaryTensor:Rr_rev name:nil]
                            secondaryTensor:c_h name:nil];
    Ri = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:Ri secondaryTensor:Ri_rev name:nil]
                            secondaryTensor:c_h name:nil];
    // Add diag_load * I to Rr
    float *eye = (float *)calloc((size_t)M * M, sizeof(float));
    if (!eye) return 0;
    for (uint32_t i = 0u; i < M; i++) eye[(size_t)i * M + i] = diag_load;
    MPSGraphTensor *t_dl = [g constantWithData:[NSData dataWithBytes:eye length:(size_t)M * M * 4u]
                                         shape:@[ @1, @(M), @(M) ]
                                      dataType:MPSDataTypeFloat32];
    free(eye);
    Rr = [g additionWithPrimaryTensor:Rr secondaryTensor:t_dl name:nil];

    // Real 2M x 2M block SPD: [[Rr, -Ri], [Ri, Rr]]
    MPSGraphTensor *nRi = [g negativeWithTensor:Ri name:nil];
    MPSGraphTensor *top = [g concatTensors:@[ Rr, nRi ] dimension:2 name:nil];
    MPSGraphTensor *bot = [g concatTensors:@[ Ri, Rr ] dimension:2 name:nil];
    MPSGraphTensor *R2 = [g concatTensors:@[ top, bot ] dimension:1 name:nil];
    MPSGraphTensor *R2i = [g inverseOfTensor:R2 name:nil];

    // Steering A [G, M, 2] -> A2 [1, 2M, G] = [Ar^T; Ai^T]
    MPSGraphTensor *ar = [g transposeTensor:[g reshapeTensor:[g sliceTensor:ts dimension:2 start:0 length:1 name:nil]
                                                   withShape:@[ @(G), @(M) ] name:nil]
                                  dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *ai = [g transposeTensor:[g reshapeTensor:[g sliceTensor:ts dimension:2 start:1 length:1 name:nil]
                                                   withShape:@[ @(G), @(M) ] name:nil]
                                  dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *A2 = [g reshapeTensor:[g concatTensors:@[ ar, ai ] dimension:0 name:nil]
                                withShape:@[ @1, @(2u * M), @(G) ] name:nil];
    // Z2 = R2^{-1} * A2 [B, 2M, G]; denom = sum_{k=0..2M-1} A2[k,g] * Z2[b,k,g]
    MPSGraphTensor *Z2 = [g matrixMultiplicationWithPrimaryTensor:R2i secondaryTensor:A2 name:nil];
    MPSGraphTensor *denom = [g reshapeTensor:
        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:A2 secondaryTensor:Z2 name:nil]
                             axes:@[ @1 ] name:nil]
                                   withShape:sh_o name:nil];
    MPSGraphTensor *c_fe = [g constantWithScalar:(double)floor_eps dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_10 = [g constantWithScalar:10.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pv = [g divisionWithPrimaryTensor:c_1
                                      secondaryTensor:[g maximumWithPrimaryTensor:denom secondaryTensor:c_fe name:nil] name:nil];
    MPSGraphTensor *db = [g multiplicationWithPrimaryTensor:c_10
                                            secondaryTensor:[g logarithmBase10WithTensor:[g maximumWithPrimaryTensor:pv secondaryTensor:c_fe name:nil] name:nil] name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[ tx, ts ];
    NSArray<MPSGraphShapedType *> *ft = @[
        [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh_s dataType:MPSDataTypeFloat32]
    ];
    if (!rvs_bundle_compile(bun, g, feeds, ft, @[ db ])) return 0;
    MPSGraphTensorData *dx = [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *ds = [[MPSGraphTensorData alloc] initWithMTLBuffer:bst shape:sh_s dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *do_ = [[MPSGraphTensorData alloc] initWithMTLBuffer:bspec shape:sh_o dataType:MPSDataTypeFloat32];
    rvs_build_args(bun, @[ dx, ds ], @[ do_ ], args);
    return 1;
}

// ---------------------------------------------------------------------------
// Zero-Malloc CPU / Accelerate Baselines
// ---------------------------------------------------------------------------

static void base_pc_vdsp(rfvs_state *st, uint32_t nthr)
{
    const uint32_t B = st->d0, N = st->n_fft, ns = st->pc_p.n_samples,
                   rl = st->ref_len, ol = st->out_len;
    const vDSP_Length lg = (vDSP_Length)__builtin_ctz(N);
    const float inv_n = 1.0f / (float)N;
    // Compute conj(FFT(ref)) / N into thr_f0[0..N-1], thr_f1[0..N-1] (wait: use extra slot at offset nthr*N!)
    float *hr = st->thr_f0 + (size_t)RFVS_CPU_THREADS * N;
    float *hi = st->thr_f1 + (size_t)RFVS_CPU_THREADS * N;
    float *htr = st->thr_f2 + (size_t)RFVS_CPU_THREADS * N;
    float *hti = st->thr_f3 + (size_t)RFVS_CPU_THREADS * N;
    for (uint32_t i = 0u; i < rl; i++) {
        hr[i] = st->b_in1[2u * i];
        hi[i] = st->b_in1[2u * i + 1u];
    }
    if (rl < N) {
        memset(hr + rl, 0, (size_t)(N - rl) * sizeof(float));
        memset(hi + rl, 0, (size_t)(N - rl) * sizeof(float));
    }
    DSPSplitComplex hsc = {hr, hi}, htmp = {htr, hti};
    vDSP_fft_zipt(st->vdsp_fast, &hsc, 1, &htmp, lg, kFFTDirection_Forward);
    for (uint32_t i = 0u; i < N; i++) {
        hr[i] *= inv_n;
        hi[i] = -hi[i] * inv_n;
    }

    const float *win = st->win_fast;
    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi_b = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *vr = st->thr_f0 + tid * N;
        float *vi = st->thr_f1 + tid * N;
        float *tr = st->thr_f2 + tid * N;
        float *ti = st->thr_f3 + tid * N;
        DSPSplitComplex vsc = {vr, vi}, tmp = {tr, ti};
        for (uint32_t b = lo; b < hi_b; b++) {
            const float *xb = st->b_in0 + (size_t)b * ns * 2u;
            for (uint32_t i = 0u; i < ns; i++) {
                float w = win[i];
                vr[i] = xb[2u * i] * w;
                vi[i] = xb[2u * i + 1u] * w;
            }
            if (ns < N) {
                memset(vr + ns, 0, (size_t)(N - ns) * sizeof(float));
                memset(vi + ns, 0, (size_t)(N - ns) * sizeof(float));
            }
            vDSP_fft_zipt(st->vdsp_fast, &vsc, 1, &tmp, lg, kFFTDirection_Forward);
            vDSP_zvmul(&vsc, 1, &hsc, 1, &vsc, 1, N, 1);
            vDSP_fft_zipt(st->vdsp_fast, &vsc, 1, &tmp, lg, kFFTDirection_Inverse);
            float *ob = st->b_out0 + (size_t)b * ol * 2u;
            for (uint32_t i = 0u; i < ol; i++) {
                ob[2u * i] = vr[i];
                ob[2u * i + 1u] = vi[i];
            }
        }
    };
    if (nthr <= 1u) {
        work(0u);
    } else {
        dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    }
}

static void base_rd_vdsp(rfvs_state *st, uint32_t nthr)
{
    const uint32_t nrx = st->d0, np = st->d1, ns = st->d2;
    const uint32_t nf = st->n_fft, rl = st->ref_len;
    const vDSP_Length lgf = (vDSP_Length)__builtin_ctz(nf);
    const vDSP_Length lgs = (vDSP_Length)__builtin_ctz(np);
    const float inv_nf = 1.0f / (float)nf;
    const size_t stride_f = nf > np ? nf : np;
    const size_t map_el = (size_t)np * ns;
    const uint32_t half_d = np >> 1u;

    float *hr = st->thr_f0 + (size_t)RFVS_CPU_THREADS * stride_f;
    float *hi = st->thr_f1 + (size_t)RFVS_CPU_THREADS * stride_f;
    float *htr = st->thr_f2 + (size_t)RFVS_CPU_THREADS * stride_f;
    float *hti = st->thr_f3 + (size_t)RFVS_CPU_THREADS * stride_f;
    for (uint32_t i = 0u; i < rl; i++) {
        hr[i] = st->b_in1[2u * i];
        hi[i] = st->b_in1[2u * i + 1u];
    }
    if (rl < nf) {
        memset(hr + rl, 0, (size_t)(nf - rl) * sizeof(float));
        memset(hi + rl, 0, (size_t)(nf - rl) * sizeof(float));
    }
    DSPSplitComplex hsc = {hr, hi}, htmp = {htr, hti};
    vDSP_fft_zipt(st->vdsp_fast, &hsc, 1, &htmp, lgf, kFFTDirection_Forward);
    for (uint32_t i = 0u; i < nf; i++) {
        hr[i] *= inv_nf;
        hi[i] = -hi[i] * inv_nf;
    }

    const float *wf = st->win_fast, *ws = st->win_slow;
    const uint32_t active = nrx < nthr ? nrx : nthr;
    dispatch_apply(active, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nrx * tid) / active);
        const uint32_t hi_r = (uint32_t)(((uint64_t)nrx * (tid + 1u)) / active);
        float *vr = st->thr_f0 + tid * stride_f;
        float *vi = st->thr_f1 + tid * stride_f;
        float *tr = st->thr_f2 + tid * stride_f;
        float *ti = st->thr_f3 + tid * stride_f;
        DSPSplitComplex vsc = {vr, vi}, tmp = {tr, ti};
        float *pc = st->rd_pc_buf + tid * (size_t)np * ns * 2u;
        float *acc = st->rd_thr_acc + tid * map_el;
        memset(acc, 0, map_el * sizeof(float));

        for (uint32_t rx = lo; rx < hi_r; rx++) {
            const float *cpi_rx = st->b_in0 + (size_t)rx * np * ns * 2u;
            for (uint32_t p = 0u; p < np; p++) {
                const float *row = cpi_rx + (size_t)p * ns * 2u;
                for (uint32_t s = 0u; s < ns; s++) {
                    float w = wf[s];
                    vr[s] = row[2u * s] * w;
                    vi[s] = row[2u * s + 1u] * w;
                }
                if (ns < nf) {
                    memset(vr + ns, 0, (size_t)(nf - ns) * sizeof(float));
                    memset(vi + ns, 0, (size_t)(nf - ns) * sizeof(float));
                }
                vDSP_fft_zipt(st->vdsp_fast, &vsc, 1, &tmp, lgf, kFFTDirection_Forward);
                vDSP_zvmul(&vsc, 1, &hsc, 1, &vsc, 1, nf, 1);
                vDSP_fft_zipt(st->vdsp_fast, &vsc, 1, &tmp, lgf, kFFTDirection_Inverse);
                float *po = pc + (size_t)p * ns * 2u;
                for (uint32_t s = 0u; s < ns; s++) {
                    po[2u * s] = vr[s];
                    po[2u * s + 1u] = vi[s];
                }
            }
            for (uint32_t s = 0u; s < ns; s++) {
                for (uint32_t p = 0u; p < np; p++) {
                    float w = ws[p];
                    vr[p] = pc[((size_t)p * ns + s) * 2u] * w;
                    vi[p] = pc[((size_t)p * ns + s) * 2u + 1u] * w;
                }
                vDSP_fft_zipt(st->vdsp_slow, &vsc, 1, &tmp, lgs, kFFTDirection_Forward);
                for (uint32_t d = 0u; d < np; d++) {
                    uint32_t dout = (d + half_d) & (np - 1u);
                    acc[(size_t)dout * ns + s] += vr[d] * vr[d] + vi[d] * vi[d];
                }
            }
        }
    });
    memcpy(st->b_out0, st->rd_thr_acc, map_el * sizeof(float));
    for (uint32_t t = 1u; t < active; t++) {
        vDSP_vadd(st->b_out0, 1, st->rd_thr_acc + (size_t)t * map_el, 1,
                  st->b_out0, 1, map_el);
    }
}

static void base_cfar_extract_dets(rfvs_state *st, const float *pmaps,
                                   const float *thresh, const uint8_t *mask)
{
    const uint32_t M = st->d0, D = st->d1, R = st->d2;
    const size_t map_el = (size_t)D * R;
    const float inv_alpha = 1.0f / st->cfar_p.alpha;
    const uint32_t cap = st->cfar_pm_cap;
    dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m) {
        const float *pm = pmaps + m * map_el;
        const float *th = thresh + m * map_el;
        const uint8_t *mk = mask + m * map_el;
        bm_rf_cfar_det *dst = st->cfar_pm_dets + m * cap;
        uint32_t cnt = 0u;
        for (uint32_t d = 0u; d < D; d++) {
            const uint8_t *mr = mk + (size_t)d * R;
            for (uint32_t r = 0u; r < R; r++) {
                if (mr[r]) {
                    if (cnt < cap) {
                        float pc = pm[(size_t)d * R + r];
                        float ns = th[(size_t)d * R + r] * inv_alpha;
                        dst[cnt].map_idx = (uint32_t)m;
                        dst[cnt].doppler_idx = d;
                        dst[cnt].range_idx = r;
                        dst[cnt].power = pc;
                        dst[cnt].snr = pc / (ns > 1e-30f ? ns : 1e-30f);
                    }
                    cnt++;
                }
            }
        }
        st->cfar_pm_cnt[m] = cnt;
    });
    uint32_t total = 0u, wr = 0u;
    for (uint32_t m = 0u; m < M; m++) {
        uint32_t c = st->cfar_pm_cnt[m];
        total += c;
        uint32_t avail = c < cap ? c : cap;
        uint32_t room = wr < st->cfar_p.max_dets ? (st->cfar_p.max_dets - wr) : 0u;
        uint32_t take = avail < room ? avail : room;
        if (take > 0u) {
            memcpy(st->b_dets + wr, st->cfar_pm_dets + (size_t)m * cap,
                   (size_t)take * sizeof(bm_rf_cfar_det));
            wr += take;
        }
    }
    st->b_det_cnt = total;
}

static void base_cfar_gcd(rfvs_state *st)
{
    const uint32_t M = st->d0, D = st->d1, R = st->d2;
    const uint32_t gd = st->cfar_p.guard_doppler, gr = st->cfar_p.guard_range;
    const uint32_t td = st->cfar_p.train_doppler, tr = st->cfar_p.train_range;
    const uint32_t hd = gd + td, hr = gr + tr;
    const uint32_t n_train = bm_rf_cfar2d_train_count(gd, gr, td, tr);
    const double inv_n = 1.0 / (double)n_train;
    const float alpha = st->cfar_p.alpha;
    const size_t map_el = (size_t)D * R;
    const uint32_t pad_h = D + 2u * hd, pad_w = R + 2u * hr;
    const uint32_t sat_w = pad_w + 1u;
    const size_t sat_el = (size_t)(pad_h + 1u) * sat_w;
    const uint32_t active = M < RFVS_CPU_THREADS ? M : RFVS_CPU_THREADS;
    const uint32_t cap = st->cfar_pm_cap;

    dispatch_apply(active, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)M * tid) / active);
        const uint32_t hi = (uint32_t)(((uint64_t)M * (tid + 1u)) / active);
        double *sat = st->thr_sat + tid * sat_el;
        for (uint32_t m = lo; m < hi; m++) {
            const float *pm = st->b_in0 + (size_t)m * map_el;
            float *th = st->b_out0 + (size_t)m * map_el;
            uint8_t *mk = st->b_mask + (size_t)m * map_el;
            bm_rf_cfar_det *dst = st->cfar_pm_dets + (size_t)m * cap;
            memset(sat, 0, (size_t)sat_w * sizeof(double));
            for (uint32_t py = 0u; py < pad_h; py++) {
                const uint32_t sd = (uint32_t)cfar_wrap((int)py - (int)hd, (int)D);
                const float *prow = pm + (size_t)sd * R;
                double *s_prev = sat + (size_t)py * sat_w;
                double *s_cur = sat + (size_t)(py + 1u) * sat_w;
                s_cur[0] = 0.0;
                double run = 0.0;
                for (uint32_t px = 0u; px < pad_w; px++) {
                    int sr = (int)px - (int)hr;
                    if (sr < 0 || sr >= (int)R) sr = cfar_mirror(sr, (int)R);
                    run += (double)prow[sr];
                    s_cur[px + 1u] = s_prev[px + 1u] + run;
                }
            }
            uint32_t cnt = 0u;
            for (uint32_t d = 0u; d < D; d++) {
                const uint32_t cy = d + hd;
                const uint32_t oy0 = cy - hd, oy1 = cy + hd + 1u;
                const uint32_t iy0 = cy - gd, iy1 = cy + gd + 1u;
                for (uint32_t r = 0u; r < R; r++) {
                    const uint32_t cx = r + hr;
                    const uint32_t ox0 = cx - hr, ox1 = cx + hr + 1u;
                    const uint32_t ix0 = cx - gr, ix1 = cx + gr + 1u;
                    double out_s = sat[(size_t)oy1 * sat_w + ox1] - sat[(size_t)oy0 * sat_w + ox1] -
                                   sat[(size_t)oy1 * sat_w + ox0] + sat[(size_t)oy0 * sat_w + ox0];
                    double in_s = sat[(size_t)iy1 * sat_w + ix1] - sat[(size_t)iy0 * sat_w + ix1] -
                                  sat[(size_t)iy1 * sat_w + ix0] + sat[(size_t)iy0 * sat_w + ix0];
                    float noise = (float)((out_s - in_s) * inv_n);
                    if (noise < 0.0f) noise = 0.0f;
                    float tv = alpha * noise;
                    th[(size_t)d * R + r] = tv;
                    float pc = pm[(size_t)d * R + r];
                    uint8_t hit = pc > tv ? 1u : 0u;
                    if (hit) {
                        for (int dd = -1; dd <= 1 && hit; dd++) {
                            uint32_t nd = (uint32_t)cfar_wrap((int)d + dd, (int)D);
                            for (int dr = -1; dr <= 1; dr++) {
                                if (dd == 0 && dr == 0) continue;
                                int rr = (int)r + dr;
                                if (rr < 0 || rr >= (int)R) continue;
                                float pn = pm[(size_t)nd * R + (uint32_t)rr];
                                if (dd < 0 || (dd == 0 && dr < 0)) {
                                    if (!(pc > pn)) { hit = 0u; break; }
                                } else {
                                    if (!(pc >= pn)) { hit = 0u; break; }
                                }
                            }
                        }
                    }
                    mk[(size_t)d * R + r] = hit;
                    if (hit) {
                        if (cnt < cap) {
                            dst[cnt].map_idx = m;
                            dst[cnt].doppler_idx = d;
                            dst[cnt].range_idx = r;
                            dst[cnt].power = pc;
                            dst[cnt].snr = pc / (noise > 1e-30f ? noise : 1e-30f);
                        }
                        cnt++;
                    }
                }
            }
            st->cfar_pm_cnt[m] = cnt;
        }
    });
    uint32_t total = 0u, wr = 0u;
    for (uint32_t m = 0u; m < M; m++) {
        uint32_t c = st->cfar_pm_cnt[m];
        total += c;
        uint32_t avail = c < cap ? c : cap;
        uint32_t room = wr < st->cfar_p.max_dets ? (st->cfar_p.max_dets - wr) : 0u;
        uint32_t take = avail < room ? avail : room;
        if (take > 0u) {
            memcpy(st->b_dets + wr, st->cfar_pm_dets + (size_t)m * cap,
                   (size_t)take * sizeof(bm_rf_cfar_det));
            wr += take;
        }
    }
    st->b_det_cnt = total;
}

static void base_das_cpu(rfvs_state *st, int use_vforce)
{
    const uint32_t nrx = st->d0, npts = st->d1, ns = st->das_p.n_samples;
    const float inv_c_fs = (float)((double)st->das_p.fs / (double)st->das_p.c_sound);
    const float t0_fs = (float)((double)st->das_p.t0 * (double)st->das_p.fs);
    const float max_s = (float)(ns - 1u);
    const int hi_i = (int)ns - 1;
    const float *rx_data = st->b_in0, *rx_pos = st->b_in1, *pts = st->b_in2,
                *apod = st->b_in3;
    float *out = st->b_out0;

    dispatch_apply(RFVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)npts * tid) / RFVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)npts * (tid + 1u)) / RFVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t p = lo; p < hi; p++) {
                float px = pts[3u * p], py = pts[3u * p + 1u], pz = pts[3u * p + 2u];
                float d_tx = sqrtf(px * px + py * py + pz * pz);
                float acc = 0.0f;
                for (uint32_t r = 0u; r < nrx; r++) {
                    float dx = px - rx_pos[3u * r], dy = py - rx_pos[3u * r + 1u],
                          dz = pz - rx_pos[3u * r + 2u];
                    float s = (d_tx + sqrtf(dx * dx + dy * dy + dz * dz)) * inv_c_fs - t0_fs;
                    if (s < 0.0f || s > max_s) continue;
                    int i0 = (int)floorf(s);
                    if (i0 < 0) i0 = 0;
                    if (i0 > hi_i) i0 = hi_i;
                    float f = s - (float)i0;
                    const float *row = rx_data + (size_t)r * ns;
                    int im1 = i0 > 0 ? i0 - 1 : 0;
                    int ip1 = i0 + 1 <= hi_i ? i0 + 1 : hi_i;
                    int ip2 = i0 + 2 <= hi_i ? i0 + 2 : hi_i;
                    float w0 = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
                    float w1 = ((1.5f * f - 2.5f) * f) * f + 1.0f;
                    float w2 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
                    float w3 = ((0.5f * f - 0.5f) * f) * f;
                    acc += apod[r] * (w0 * row[im1] + w1 * row[i0] + w2 * row[ip1] + w3 * row[ip2]);
                }
                out[p] = acc;
            }
        } else {
            // Batched Accelerate vForce vvsqrtf over 256-point tiles
            const uint32_t T = 256u;
            float *d_tx_b = st->thr_f0 + tid * T;
            float *d_rx_b = st->thr_f1 + tid * T;
            float *acc_b = st->thr_f2 + tid * T;
            for (uint32_t p0 = lo; p0 < hi; p0 += T) {
                uint32_t cnt = (p0 + T <= hi) ? T : (hi - p0);
                int icnt = (int)cnt;
                for (uint32_t u = 0u; u < cnt; u++) {
                    float px = pts[3u * (p0 + u)], py = pts[3u * (p0 + u) + 1u],
                          pz = pts[3u * (p0 + u) + 2u];
                    d_tx_b[u] = px * px + py * py + pz * pz;
                    acc_b[u] = 0.0f;
                }
                vvsqrtf(d_tx_b, d_tx_b, &icnt);
                for (uint32_t r = 0u; r < nrx; r++) {
                    float rx = rx_pos[3u * r], ry = rx_pos[3u * r + 1u], rz = rx_pos[3u * r + 2u];
                    for (uint32_t u = 0u; u < cnt; u++) {
                        float dx = pts[3u * (p0 + u)] - rx;
                        float dy = pts[3u * (p0 + u) + 1u] - ry;
                        float dz = pts[3u * (p0 + u) + 2u] - rz;
                        d_rx_b[u] = dx * dx + dy * dy + dz * dz;
                    }
                    vvsqrtf(d_rx_b, d_rx_b, &icnt);
                    const float *row = rx_data + (size_t)r * ns;
                    const float aw = apod[r];
                    for (uint32_t u = 0u; u < cnt; u++) {
                        float s = (d_tx_b[u] + d_rx_b[u]) * inv_c_fs - t0_fs;
                        if (s < 0.0f || s > max_s) continue;
                        int i0 = (int)floorf(s);
                        if (i0 < 0) i0 = 0;
                        if (i0 > hi_i) i0 = hi_i;
                        float f = s - (float)i0;
                        int im1 = i0 > 0 ? i0 - 1 : 0;
                        int ip1 = i0 + 1 <= hi_i ? i0 + 1 : hi_i;
                        int ip2 = i0 + 2 <= hi_i ? i0 + 2 : hi_i;
                        float w0 = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
                        float w1 = ((1.5f * f - 2.5f) * f) * f + 1.0f;
                        float w2 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
                        float w3 = ((0.5f * f - 0.5f) * f) * f;
                        acc_b[u] += aw * (w0 * row[im1] + w1 * row[i0] + w2 * row[ip1] + w3 * row[ip2]);
                    }
                }
                memcpy(out + p0, acc_b, (size_t)cnt * sizeof(float));
            }
        }
    });
}

static void base_mvdr_lapack(rfvs_state *st, uint32_t nthr)
{
    const uint32_t B = st->d0, M = st->d1, G = st->d2, K = st->n_snap;
    const float diag_load = st->doa_p.diag_load;
    const float floor_eps = st->doa_p.floor_eps;
    const __LAPACK_float_complex inv_k_c = 1.0f / (float)K;
    const __LAPACK_float_complex zero_c = 0.0f;
    const __LAPACK_float_complex one_c = 1.0f;
    const size_t mm2 = (size_t)M * M * 2u;
    const size_t mg2 = (size_t)M * G * 2u;

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *R_row = st->thr_f0 + tid * mm2;
        float *R_col = st->thr_f1 + tid * mm2;
        float *Y = st->thr_f2 + tid * mg2;
        const __LAPACK_int n_i = (__LAPACK_int)M;
        const char uplo = 'L';
        for (uint32_t b = lo; b < hi; b++) {
            const float *Xb = st->b_in0 + (size_t)b * M * K * 2u;
            cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasConjTrans,
                        (int)M, (int)M, (int)K, &inv_k_c,
                        (const __LAPACK_float_complex *)Xb, (int)K,
                        (const __LAPACK_float_complex *)Xb, (int)K,
                        &zero_c, (__LAPACK_float_complex *)R_row, (int)M);
            // Hermitian symmetrize + FBSS + diag_load -> column-major R_col
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    size_t ij = ((size_t)i * M + j) * 2u;
                    size_t ji = ((size_t)j * M + i) * 2u;
                    float ar = 0.5f * (R_row[ij] + R_row[ji]);
                    float ai = (i == j) ? 0.0f : 0.5f * (R_row[ij + 1u] - R_row[ji + 1u]);
                    uint32_t mi = M - 1u - i, mj = M - 1u - j;
                    size_t mij = ((size_t)mi * M + mj) * 2u;
                    size_t mji = ((size_t)mj * M + mi) * 2u;
                    float br = 0.5f * (R_row[mij] + R_row[mji]);
                    float bi = (mi == mj) ? 0.0f : 0.5f * (R_row[mij + 1u] - R_row[mji + 1u]);
                    float hr = 0.5f * (ar + br) + (i == j ? diag_load : 0.0f);
                    float hi_v = (i == j) ? 0.0f : 0.5f * (ai - bi);
                    R_col[((size_t)j * M + i) * 2u] = hr;
                    R_col[((size_t)j * M + i) * 2u + 1u] = hi_v;
                }
            }
            __LAPACK_int info = 0;
            cpotrf_(&uplo, &n_i, (__LAPACK_float_complex *)R_col, &n_i, &info);
            memcpy(Y, st->b_in1, mg2 * sizeof(float));
            cblas_ctrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans,
                        CblasNonUnit, (int)M, (int)G, &one_c,
                        (const __LAPACK_float_complex *)R_col, (int)M,
                        (__LAPACK_float_complex *)Y, (int)M);
            float *so = st->b_out0 + (size_t)b * G;
            for (uint32_t g = 0u; g < G; g++) {
                const float *yg = Y + (size_t)g * M * 2u;
                float n2 = 0.0f;
                for (uint32_t m = 0u; m < M; m++) {
                    n2 += yg[2u * m] * yg[2u * m] + yg[2u * m + 1u] * yg[2u * m + 1u];
                }
                float pv = 1.0f / (n2 > floor_eps ? n2 : floor_eps);
                so[g] = 10.0f * log10f(pv > floor_eps ? pv : floor_eps);
            }
        }
    };
    if (nthr <= 1u) {
        work(0u);
    } else {
        dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    }
}

static void base_music_lapack(rfvs_state *st, uint32_t nthr, int use_cheev)
{
    const uint32_t B = st->d0, M = st->d1, G = st->d2, K = st->n_snap;
    const uint32_t n_noise = M - st->n_sources;
    const float diag_load = st->doa_p.diag_load;
    const float floor_eps = st->doa_p.floor_eps;
    const __LAPACK_float_complex inv_k_c = 1.0f / (float)K;
    const __LAPACK_float_complex zero_c = 0.0f;
    const __LAPACK_float_complex one_c = 1.0f;
    const size_t mm2 = (size_t)M * M * 2u;
    const size_t ng2 = (size_t)n_noise * G * 2u;
    const __LAPACK_int lw = use_cheev ? st->lap_lwork_ev : st->lap_lwork;
    const __LAPACK_int lrw = use_cheev ? st->lap_lrwork_ev : st->lap_lrwork;
    const __LAPACK_int liw = st->lap_liwork;

    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / nthr);
        const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / nthr);
        float *R_row = st->thr_f0 + tid * mm2;
        float *R_col = st->thr_f1 + tid * mm2;
        float *Y = st->thr_f2 + tid * ng2;
        float *eig = st->thr_f3 + tid * M;
        __LAPACK_float_complex *wk = st->lap_work + tid * (size_t)st->lap_lwork;
        float *rwk = st->lap_rwork + tid * (size_t)st->lap_lrwork;
        __LAPACK_int *iwk = st->lap_iwork + tid * (size_t)st->lap_liwork;
        const __LAPACK_int n_i = (__LAPACK_int)M;
        const char jobz = 'V', uplo = 'L';
        for (uint32_t b = lo; b < hi; b++) {
            const float *Xb = st->b_in0 + (size_t)b * M * K * 2u;
            cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasConjTrans,
                        (int)M, (int)M, (int)K, &inv_k_c,
                        (const __LAPACK_float_complex *)Xb, (int)K,
                        (const __LAPACK_float_complex *)Xb, (int)K,
                        &zero_c, (__LAPACK_float_complex *)R_row, (int)M);
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    size_t ij = ((size_t)i * M + j) * 2u;
                    size_t ji = ((size_t)j * M + i) * 2u;
                    float ar = 0.5f * (R_row[ij] + R_row[ji]);
                    float ai = (i == j) ? 0.0f : 0.5f * (R_row[ij + 1u] - R_row[ji + 1u]);
                    uint32_t mi = M - 1u - i, mj = M - 1u - j;
                    size_t mij = ((size_t)mi * M + mj) * 2u;
                    size_t mji = ((size_t)mj * M + mi) * 2u;
                    float br = 0.5f * (R_row[mij] + R_row[mji]);
                    float bi = (mi == mj) ? 0.0f : 0.5f * (R_row[mij + 1u] - R_row[mji + 1u]);
                    float hr = 0.5f * (ar + br) + (i == j ? diag_load : 0.0f);
                    float hi_v = (i == j) ? 0.0f : 0.5f * (ai - bi);
                    R_col[((size_t)j * M + i) * 2u] = hr;
                    R_col[((size_t)j * M + i) * 2u + 1u] = hi_v;
                }
            }
            __LAPACK_int info = 0;
            if (use_cheev) {
                cheev_(&jobz, &uplo, &n_i, (__LAPACK_float_complex *)R_col, &n_i,
                       eig, wk, &lw, rwk, &info);
            } else {
                cheevd_(&jobz, &uplo, &n_i, (__LAPACK_float_complex *)R_col, &n_i,
                        eig, wk, &lw, rwk, &lrw, iwk, &liw, &info);
            }
            // Y = U_N^H * A (col-major [n_noise, G]), where A = steering [M, G] col-major!
            cblas_cgemm(CblasColMajor, CblasConjTrans, CblasNoTrans,
                        (int)n_noise, (int)G, (int)M, &one_c,
                        (const __LAPACK_float_complex *)R_col, (int)M,
                        (const __LAPACK_float_complex *)st->b_in1, (int)M,
                        &zero_c, (__LAPACK_float_complex *)Y, (int)n_noise);
            float *so = st->b_out0 + (size_t)b * G;
            for (uint32_t g = 0u; g < G; g++) {
                const float *yg = Y + (size_t)g * n_noise * 2u;
                float n2 = 0.0f;
                for (uint32_t m = 0u; m < n_noise; m++) {
                    n2 += yg[2u * m] * yg[2u * m] + yg[2u * m + 1u] * yg[2u * m + 1u];
                }
                float pv = 1.0f / (n2 > floor_eps ? n2 : floor_eps);
                so[g] = 10.0f * log10f(pv > floor_eps ? pv : floor_eps);
            }
        }
    };
    if (nthr <= 1u) {
        work(0u);
    } else {
        dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    }
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (OURS & BASE)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(rfvs_state *st)
{
    switch (st->kind) {
    case RVS_HETERO_PC:
        return bm_gpu_rf_pulse_compress_f32(
            st->rf, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, &st->pc_p, NULL);
    case RVS_GPU_RD:
        return bm_gpu_rf_range_doppler_f32(
            st->rf, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, &st->rd_p, NULL);
    case RVS_GPU_CFAR:
        return bm_gpu_rf_cfar2d_f32(
            st->rf, (__bridge void *)st->o_in0, (__bridge void *)st->o_out1,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out2,
            (__bridge void *)st->o_out3, &st->cfar_p, NULL);
    case RVS_HETERO_DAS:
        return bm_gpu_rf_beamform_das_f32(
            st->rf, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_in2, (__bridge void *)st->o_in3,
            (__bridge void *)st->o_out0, &st->das_p, NULL);
    case RVS_GPU_MVDR:
    case RVS_GPU_MUSIC:
        return bm_gpu_rf_mvdr_music_f32(
            st->rf, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, NULL, NULL, &st->doa_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(rfvs_state *st, rfvs_cand c)
{
    if (is_mpsg_cand(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_rvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            bm_status s = rvs_encode_bundle(mcb, &st->mg_bun, &st->mg_args, c);
            if (s != BM_OK) return s;
            s = wait_mps_cb(mcb);
            if (s == BM_OK && st->kind == RVS_GPU_CFAR) {
                base_cfar_extract_dets(st, (const float *)st->mg_in0.contents,
                                       (const float *)st->mg_out0.contents,
                                       (const uint8_t *)st->mg_out1.contents);
            }
            return s;
        }
    }
    switch (st->kind) {
    case RVS_HETERO_PC:
        base_pc_vdsp(st, c == RC_VDSP_1T ? 1u : RFVS_CPU_THREADS);
        return BM_OK;
    case RVS_GPU_RD:
        base_rd_vdsp(st, RFVS_CPU_THREADS);
        return BM_OK;
    case RVS_GPU_CFAR:
        base_cfar_gcd(st);
        return BM_OK;
    case RVS_HETERO_DAS:
        base_das_cpu(st, c == RC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    case RVS_GPU_MVDR:
        base_mvdr_lapack(st, c == RC_LAPACK_1T ? 1u : RFVS_CPU_THREADS);
        return BM_OK;
    case RVS_GPU_MUSIC:
        base_music_lapack(st, c == RC_LAPACK_1T ? 1u : RFVS_CPU_THREADS,
                          c == RC_LAPACK_ALT_10C ? 1 : 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status rfvs_sample(void *state, int side, uint32_t calls,
                             uint64_t *ns)
{
    rfvs_state *st = (rfvs_state *)state;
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
// Independent Pure-Double Reference Verifier (100% of elements, atomic ref_oom)
// ---------------------------------------------------------------------------

static void verify_rf_outputs(const rfvs_state *st, const float *out0,
                              const uint8_t *mask0, const bm_rf_cfar_det *dets0,
                              uint32_t dcnt0, const double *ref0,
                              const uint8_t *ref_mask, uint32_t ref_dcnt,
                              int *pass, char *chk, size_t chk_sz)
{
    double rl = 0.0, ma = 0.0;
    int ok = 0;
    if (st->kind == RVS_HETERO_PC) {
        size_t n = (size_t)st->d0 * st->out_len * 2u;
        check_f32_strict(out0, ref0, n, 1e-5, 2e-4, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e", rl, ma);
    } else if (st->kind == RVS_GPU_RD) {
        size_t n = (size_t)st->d1 * st->d2;
        check_f32_strict(out0, ref0, n, 2e-5, 5e-4, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e", rl, ma);
    } else if (st->kind == RVS_GPU_CFAR) {
        size_t n = (size_t)st->d0 * st->d1 * st->d2;
        check_f32_strict(out0, ref0, n, 1e-5, 1e-4, &ok, &rl, &ma);
        size_t bad_m = 0u;
        for (size_t i = 0u; i < n; i++) {
            if (mask0[i] != ref_mask[i]) bad_m++;
        }
        int det_ok = (dcnt0 == ref_dcnt) && (bad_m == 0u);
        if (det_ok && dets0 != NULL) {
            uint32_t chk_n = dcnt0 < st->cfar_p.max_dets ? dcnt0 : st->cfar_p.max_dets;
            for (uint32_t i = 0u; i < chk_n; i++) {
                if (!isfinite(dets0[i].power) || !isfinite(dets0[i].snr)) det_ok = 0;
                if (i > 0u) {
                    const bm_rf_cfar_det *a = &dets0[i - 1u], *b = &dets0[i];
                    if (a->map_idx > b->map_idx ||
                        (a->map_idx == b->map_idx && a->doppler_idx > b->doppler_idx) ||
                        (a->map_idx == b->map_idx && a->doppler_idx == b->doppler_idx &&
                         a->range_idx >= b->range_idx)) {
                        det_ok = 0;
                    }
                }
            }
        }
        ok = ok && det_ok;
        snprintf(chk, chk_sz, "rel=%.2e bad_m=%zu dets=%u/%u", rl, bad_m, dcnt0, ref_dcnt);
    } else if (st->kind == RVS_HETERO_DAS) {
        size_t n = st->d1;
        check_f32_strict(out0, ref0, n, 2e-4, 2e-3, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e", rl, ma);
    } else if (st->kind == RVS_GPU_MVDR) {
        size_t n = (size_t)st->d0 * st->d2;
        check_f32_strict(out0, ref0, n, 2e-4, 5e-3, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e dB", rl, ma);
    } else {
        size_t n = (size_t)st->d0 * st->d2;
        check_f32_strict(out0, ref0, n, 2e-3, 5e-2, &ok, &rl, &ma);
        snprintf(chk, chk_sz, "rel=%.2e max=%.2e dB", rl, ma);
    }
    *pass = ok;
}

// Pure-double Hermitian cyclic-Jacobi eigensolver for MUSIC reference
static void ref_jacobi_herm_f64(double *Ar, double *Ai, double *Ur, double *Ui,
                                uint32_t M)
{
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < M; j++) {
            Ur[(size_t)i * M + j] = (i == j) ? 1.0 : 0.0;
            Ui[(size_t)i * M + j] = 0.0;
        }
    }
    double sc = 0.0;
    for (uint32_t i = 0u; i < M; i++) {
        double d = fabs(Ar[(size_t)i * M + i]);
        if (d > sc) sc = d;
    }
    const double tol = 1e-13 * (sc > 1.0 ? sc : 1.0);
    for (uint32_t sw = 0u; sw < 25u; sw++) {
        int rot = 0;
        for (uint32_t p = 0u; p < M; p++) {
            for (uint32_t q = p + 1u; q < M; q++) {
                double apr = Ar[(size_t)p * M + q], api = Ai[(size_t)p * M + q];
                double r = hypot(apr, api);
                if (r <= tol) continue;
                rot = 1;
                double app = Ar[(size_t)p * M + p], aqq = Ar[(size_t)q * M + q];
                double tau = (aqq - app) / (2.0 * r);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double scr = s * (apr / r), sci = s * (api / r);
                for (uint32_t k = 0u; k < M; k++) {
                    double kpr = Ar[(size_t)k * M + p], kpi = Ai[(size_t)k * M + p];
                    double kqr = Ar[(size_t)k * M + q], kqi = Ai[(size_t)k * M + q];
                    Ar[(size_t)k * M + p] = c * kpr - (scr * kqr + sci * kqi);
                    Ai[(size_t)k * M + p] = c * kpi - (scr * kqi - sci * kqr);
                    Ar[(size_t)k * M + q] = (scr * kpr - sci * kpi) + c * kqr;
                    Ai[(size_t)k * M + q] = (scr * kpi + sci * kpr) + c * kqi;
                    double upr = Ur[(size_t)k * M + p], upi = Ui[(size_t)k * M + p];
                    double uqr = Ur[(size_t)k * M + q], uqi = Ui[(size_t)k * M + q];
                    Ur[(size_t)k * M + p] = c * upr - (scr * uqr + sci * uqi);
                    Ui[(size_t)k * M + p] = c * upi - (scr * uqi - sci * uqr);
                    Ur[(size_t)k * M + q] = (scr * upr - sci * upi) + c * uqr;
                    Ui[(size_t)k * M + q] = (scr * upi + sci * upr) + c * uqi;
                }
                for (uint32_t k = 0u; k < M; k++) {
                    double pkr = Ar[(size_t)p * M + k], pki = Ai[(size_t)p * M + k];
                    double qkr = Ar[(size_t)q * M + k], qki = Ai[(size_t)q * M + k];
                    Ar[(size_t)p * M + k] = c * pkr - (scr * qkr - sci * qki);
                    Ai[(size_t)p * M + k] = c * pki - (scr * qki + sci * qkr);
                    Ar[(size_t)q * M + k] = (scr * pkr + sci * pki) + c * qkr;
                    Ai[(size_t)q * M + k] = (scr * pki - sci * pkr) + c * qki;
                }
                Ar[(size_t)p * M + q] = 0.0; Ai[(size_t)p * M + q] = 0.0;
                Ar[(size_t)q * M + p] = 0.0; Ai[(size_t)q * M + p] = 0.0;
                Ai[(size_t)p * M + p] = 0.0; Ai[(size_t)q * M + q] = 0.0;
            }
        }
        if (!rot) break;
    }
}

// ---------------------------------------------------------------------------
// Public vs_rf_prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_rf_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size)
{
    @autoreleasepool {
        rfvs_kind kind;
        int want_dims = 2;
        if (strcmp(request->name, "rf.hetero.pulse_compress.f32") == 0) {
            kind = RVS_HETERO_PC; want_dims = 2;
        } else if (strcmp(request->name, "gpu.rf.range_doppler.f32") == 0) {
            kind = RVS_GPU_RD; want_dims = 3;
        } else if (strcmp(request->name, "gpu.rf.cfar2d.f32") == 0) {
            kind = RVS_GPU_CFAR; want_dims = 3;
        } else if (strcmp(request->name, "rf.hetero.beamform_das.f32") == 0) {
            kind = RVS_HETERO_DAS; want_dims = 2;
        } else if (strcmp(request->name, "gpu.rf.mvdr_doa.f32") == 0) {
            kind = RVS_GPU_MVDR; want_dims = 3;
        } else if (strcmp(request->name, "gpu.rf.music_doa.f32") == 0) {
            kind = RVS_GPU_MUSIC; want_dims = 3;
        } else {
            snprintf(message, message_size, "unknown rf case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u || request->dims[i] > 16777216u) {
                snprintf(message, message_size, "invalid dimension %llu",
                         (unsigned long long)request->dims[i]);
                return BM_ERR_ARG;
            }
        }
        const uint32_t D0 = (uint32_t)request->dims[0];
        const uint32_t D1 = (uint32_t)request->dims[1];
        const uint32_t D2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 0u;

        // Validate case-specific dimension constraints & enforce <= 6 GiB RAM cap.
        uint64_t est_ram = 0ull;
        if (kind == RVS_HETERO_PC) {
            if (D1 < 32u || D1 > 4096u || (D1 & (D1 - 1u)) != 0u) {
                snprintf(message, message_size, "pulse_compress N must be pow2 in [32, 4096]");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * D1 * 8ull * 8ull;
        } else if (kind == RVS_GPU_RD) {
            if (D1 < 16u || D1 > 4096u || (D1 & (D1 - 1u)) != 0u ||
                D2 < 32u || D2 > 2048u) {
                snprintf(message, message_size, "range_doppler requires pow2 pulses in [16,4096] and samples in [32,2048]");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * D1 * D2 * 8ull * 5ull;
        } else if (kind == RVS_GPU_CFAR) {
            if (D1 < 32u || D2 < 32u) {
                snprintf(message, message_size, "cfar2d requires D >= 32 and R >= 32");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * D1 * D2 * 4ull * 9ull;
        } else if (kind == RVS_HETERO_DAS) {
            if (D0 > 4096u) {
                snprintf(message, message_size, "das n_rx exceeds 4096");
                return BM_ERR_RANGE;
            }
            est_ram = ((uint64_t)D0 * 1024ull + (uint64_t)D1 * 8ull) * 16ull;
        } else {
            if (D1 < 4u || D1 > BM_RF_DOA_MAX_RX || D2 < 8u) {
                snprintf(message, message_size, "doa requires M in [4, 64] and G >= 8");
                return BM_ERR_RANGE;
            }
            est_ram = (uint64_t)D0 * D1 * 256ull * 8ull * 4ull +
                      (uint64_t)D0 * D2 * 4ull * 6ull;
        }
        if (est_ram > RFVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "shape exceeds 6 GiB working-set cap");
            return BM_ERR_RANGE;
        }

        bm_status ms = rvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        rfvs_state *st = (rfvs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->d0 = D0; st->d1 = D1; st->d2 = D2;

        const bm_rf_mode rf_mode =
            (kind == RVS_HETERO_PC || kind == RVS_HETERO_DAS) ? BM_RF_HETERO
                                                              : BM_RF_GPU;
        char err[256] = "";
        ms = bm_gpu_rf_create((__bridge void *)g_rvs_dev,
                              (__bridge void *)g_rvs_q, rf_mode, &st->rf, err,
                              sizeof err);
        if (ms != BM_OK || !st->rf) {
            snprintf(message, message_size, "bm_gpu_rf_create: %s", err);
            rfvs_release(st);
            return ms != BM_OK ? ms : BM_ERR_METAL;
        }

        uint64_t seed = 0x129BEEF000ull ^ ((uint64_t)kind << 24) ^
                        ((uint64_t)D0 << 12) ^ D1 ^ ((uint64_t)D2 << 6);
        double *ref0 = NULL;
        uint8_t *ref_mask = NULL;
        uint32_t ref_dcnt = 0u;
        __block int ref_oom = 0;

        if (kind == RVS_HETERO_PC) {
            const uint32_t B = D0, N = D1;
            const uint32_t ns = (N * 3u) / 4u;
            const uint32_t rl = (N / 4u) + 1u;
            st->n_fft = N; st->ref_len = rl; st->out_len = ns;
            st->pc_p = (bm_rf_pulse_compress_params){
                .batch = B, .n_samples = ns, .ref_len = rl, .n_fft = N,
                .out_len = ns, .window = BM_RF_WIN_HAMMING,
                .flags = 0u
            };
            const size_t x_el = (size_t)B * ns * 2u;
            const size_t r_el = (size_t)rl * 2u;
            st->o_in0 = alloc_shared(x_el * 4u);
            st->o_in1 = alloc_shared(r_el * 4u);
            st->o_out0 = alloc_shared(x_el * 4u);
            st->mg_in0 = alloc_shared(x_el * 4u);
            st->mg_in1 = alloc_shared(r_el * 4u);
            st->mg_out0 = alloc_shared(x_el * 4u);
            st->b_in0 = (float *)malloc(x_el * 4u);
            st->b_in1 = (float *)malloc(r_el * 4u);
            st->b_out0 = (float *)malloc(x_el * 4u);
            st->win_fast = (float *)malloc(ns * 4u);
            st->thr_f0 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * N * 4u);
            st->thr_f1 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * N * 4u);
            st->thr_f2 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * N * 4u);
            st->thr_f3 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * N * 4u);
            st->vdsp_fast = vDSP_create_fftsetup((vDSP_Length)__builtin_ctz(N), kFFTRadix2);
            ref0 = (double *)malloc(x_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_out0 || !st->b_in0 || !st->b_in1 ||
                !st->b_out0 || !st->win_fast || !st->thr_f0 || !st->thr_f1 ||
                !st->thr_f2 || !st->thr_f3 || !st->vdsp_fast || !ref0) {
                free(ref0); rfvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < ns; i++)
                st->win_fast[i] = (float)eval_win_f64(BM_RF_WIN_HAMMING, i, ns);
            for (uint32_t i = 0u; i < rl; i++) {
                double t = ((double)i / (double)rl) - 0.5;
                double ph = RFVS_PI * 0.4 * (double)rl * t * t;
                st->b_in1[2u * i] = (float)cos(ph);
                st->b_in1[2u * i + 1u] = (float)sin(ph);
            }
            for (size_t i = 0u; i < x_el; i++) st->b_in0[i] = (float)rng_sym(&seed);
            memcpy(st->o_in0.contents, st->b_in0, x_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, r_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, x_el * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, r_el * 4u);

            // Pure-double independent reference via vDSP_fft_zopD across 10 cores
            const vDSP_Length lg = (vDSP_Length)__builtin_ctz(N);
            FFTSetupD sd = vDSP_create_fftsetupD(lg, kFFTRadix2);
            double *hr = (double *)calloc(N, sizeof(double));
            double *hi = (double *)calloc(N, sizeof(double));
            double *or_h = (double *)malloc(N * sizeof(double));
            double *oi_h = (double *)malloc(N * sizeof(double));
            if (!sd || !hr || !hi || !or_h || !oi_h) {
                if (sd) vDSP_destroy_fftsetupD(sd);
                free(hr); free(hi); free(or_h); free(oi_h); free(ref0);
                rfvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < rl; i++) {
                hr[i] = st->b_in1[2u * i]; hi[i] = st->b_in1[2u * i + 1u];
            }
            DSPDoubleSplitComplex sh = {hr, hi}, soh = {or_h, oi_h};
            vDSP_fft_zopD(sd, &sh, 1, &soh, 1, lg, kFFTDirection_Forward);
            for (uint32_t i = 0u; i < N; i++) {
                or_h[i] /= (double)N; oi_h[i] = -oi_h[i] / (double)N;
            }
            dispatch_apply(RFVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / RFVS_CPU_THREADS);
                const uint32_t hi_b = (uint32_t)(((uint64_t)B * (tid + 1u)) / RFVS_CPU_THREADS);
                double *ir = (double *)malloc(N * sizeof(double));
                double *ii = (double *)malloc(N * sizeof(double));
                double *fr = (double *)malloc(N * sizeof(double));
                double *fi = (double *)malloc(N * sizeof(double));
                if (!ir || !ii || !fr || !fi) {
                    __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
                    free(ir); free(ii); free(fr); free(fi); return;
                }
                DSPDoubleSplitComplex si = {ir, ii}, sf = {fr, fi};
                for (uint32_t b = lo; b < hi_b; b++) {
                    const float *xb = st->b_in0 + (size_t)b * ns * 2u;
                    for (uint32_t i = 0u; i < ns; i++) {
                        double w = eval_win_f64(BM_RF_WIN_HAMMING, i, ns);
                        ir[i] = xb[2u * i] * w; ii[i] = xb[2u * i + 1u] * w;
                    }
                    for (uint32_t i = ns; i < N; i++) { ir[i] = 0.0; ii[i] = 0.0; }
                    vDSP_fft_zopD(sd, &si, 1, &sf, 1, lg, kFFTDirection_Forward);
                    for (uint32_t i = 0u; i < N; i++) {
                        double r = fr[i] * or_h[i] - fi[i] * oi_h[i];
                        double im = fr[i] * oi_h[i] + fi[i] * or_h[i];
                        ir[i] = r; ii[i] = im;
                    }
                    vDSP_fft_zopD(sd, &si, 1, &sf, 1, lg, kFFTDirection_Inverse);
                    double *ro = ref0 + (size_t)b * ns * 2u;
                    for (uint32_t i = 0u; i < ns; i++) {
                        ro[2u * i] = fr[i]; ro[2u * i + 1u] = fi[i];
                    }
                }
                free(ir); free(ii); free(fr); free(fi);
            });
            vDSP_destroy_fftsetupD(sd);
            free(hr); free(hi); free(or_h); free(oi_h);

            st->has_mpsg = build_mpsg_pc(B, ns, rl, N, st->win_fast, st->mg_in0,
                                         st->mg_in1, st->mg_out0, &st->mg_bun,
                                         &st->mg_args);
        } else if (kind == RVS_GPU_RD) {
            const uint32_t nrx = D0, np = D1, ns = D2;
            const uint32_t rl = ns >= 256u ? (ns / 8u) : 32u;
            const uint32_t nf = bm_rf_next_pow2(ns + rl - 1u, BM_RF_MIN_FFT);
            st->n_fft = nf; st->ref_len = rl; st->out_len = ns;
            st->rd_p = (bm_rf_range_doppler_params){
                .n_rx = nrx, .n_pulses = np, .n_samples = ns, .ref_len = rl,
                .n_fft_range = nf, .n_range = ns, .n_doppler = np,
                .fast_window = BM_RF_WIN_HAMMING, .slow_window = BM_RF_WIN_TAYLOR,
                .combine = BM_RF_RD_NONCOHERENT, .output = BM_RF_OUT_POWER,
                .log_floor = 0.0f,
                .flags = BM_RF_FLAG_DOPPLER_SHIFT
            };
            const size_t cpi_el = (size_t)nrx * np * ns * 2u;
            const size_t r_el = (size_t)rl * 2u;
            const size_t map_el = (size_t)np * ns;
            const size_t stride_f = nf > np ? nf : np;
            const uint32_t active = nrx < RFVS_CPU_THREADS ? nrx : RFVS_CPU_THREADS;
            st->o_in0 = alloc_shared(cpi_el * 4u);
            st->o_in1 = alloc_shared(r_el * 4u);
            st->o_out0 = alloc_shared(map_el * 4u);
            st->mg_in0 = alloc_shared(cpi_el * 4u);
            st->mg_in1 = alloc_shared(r_el * 4u);
            st->mg_out0 = alloc_shared(map_el * 4u);
            st->b_in0 = (float *)malloc(cpi_el * 4u);
            st->b_in1 = (float *)malloc(r_el * 4u);
            st->b_out0 = (float *)malloc(map_el * 4u);
            st->win_fast = (float *)malloc(ns * 4u);
            st->win_slow = (float *)malloc(np * 4u);
            st->thr_f0 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * stride_f * 4u);
            st->thr_f1 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * stride_f * 4u);
            st->thr_f2 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * stride_f * 4u);
            st->thr_f3 = (float *)malloc((size_t)(RFVS_CPU_THREADS + 1u) * stride_f * 4u);
            st->rd_pc_buf = (float *)malloc((size_t)active * np * ns * 2u * 4u);
            st->rd_thr_acc = (float *)malloc((size_t)active * map_el * 4u);
            st->vdsp_fast = vDSP_create_fftsetup((vDSP_Length)__builtin_ctz(nf), kFFTRadix2);
            st->vdsp_slow = vDSP_create_fftsetup((vDSP_Length)__builtin_ctz(np), kFFTRadix2);
            ref0 = (double *)calloc(map_el, sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_out0 || !st->b_in0 || !st->b_in1 ||
                !st->b_out0 || !st->win_fast || !st->win_slow || !st->thr_f0 ||
                !st->thr_f1 || !st->thr_f2 || !st->thr_f3 || !st->rd_pc_buf ||
                !st->rd_thr_acc || !st->vdsp_fast || !st->vdsp_slow || !ref0) {
                free(ref0); rfvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < ns; i++)
                st->win_fast[i] = (float)eval_win_f64(BM_RF_WIN_HAMMING, i, ns);
            for (uint32_t i = 0u; i < np; i++)
                st->win_slow[i] = (float)eval_win_f64(BM_RF_WIN_TAYLOR, i, np);
            for (uint32_t i = 0u; i < rl; i++) {
                double t = ((double)i / (double)rl) - 0.5;
                double ph = RFVS_PI * 0.4 * (double)rl * t * t;
                st->b_in1[2u * i] = (float)cos(ph);
                st->b_in1[2u * i + 1u] = (float)sin(ph);
            }
            for (size_t i = 0u; i < cpi_el; i++) st->b_in0[i] = (float)rng_sym(&seed);
            memcpy(st->o_in0.contents, st->b_in0, cpi_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, r_el * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, cpi_el * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, r_el * 4u);

            // Pure-double independent Range-Doppler reference across RX
            const vDSP_Length lgf = (vDSP_Length)__builtin_ctz(nf);
            const vDSP_Length lgs = (vDSP_Length)__builtin_ctz(np);
            FFTSetupD sdf = vDSP_create_fftsetupD(lgf, kFFTRadix2);
            FFTSetupD sds = vDSP_create_fftsetupD(lgs, kFFTRadix2);
            double *hr = (double *)calloc(nf, sizeof(double));
            double *hi = (double *)calloc(nf, sizeof(double));
            double *or_h = (double *)malloc(nf * sizeof(double));
            double *oi_h = (double *)malloc(nf * sizeof(double));
            double *thr_ref = (double *)calloc((size_t)active * map_el, sizeof(double));
            if (!sdf || !sds || !hr || !hi || !or_h || !oi_h || !thr_ref) {
                if (sdf) vDSP_destroy_fftsetupD(sdf);
                if (sds) vDSP_destroy_fftsetupD(sds);
                free(hr); free(hi); free(or_h); free(oi_h); free(thr_ref); free(ref0);
                rfvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < rl; i++) {
                hr[i] = st->b_in1[2u * i]; hi[i] = st->b_in1[2u * i + 1u];
            }
            DSPDoubleSplitComplex sh = {hr, hi}, soh = {or_h, oi_h};
            vDSP_fft_zopD(sdf, &sh, 1, &soh, 1, lgf, kFFTDirection_Forward);
            for (uint32_t i = 0u; i < nf; i++) {
                or_h[i] /= (double)nf; oi_h[i] = -oi_h[i] / (double)nf;
            }
            const uint32_t half_d = np >> 1u;
            dispatch_apply(active, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nrx * tid) / active);
                const uint32_t hi_r = (uint32_t)(((uint64_t)nrx * (tid + 1u)) / active);
                double *ir = (double *)malloc(stride_f * sizeof(double));
                double *ii = (double *)malloc(stride_f * sizeof(double));
                double *fr = (double *)malloc(stride_f * sizeof(double));
                double *fi = (double *)malloc(stride_f * sizeof(double));
                double *pc_r = (double *)malloc((size_t)np * ns * sizeof(double));
                double *pc_i = (double *)malloc((size_t)np * ns * sizeof(double));
                if (!ir || !ii || !fr || !fi || !pc_r || !pc_i) {
                    __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED);
                    free(ir); free(ii); free(fr); free(fi); free(pc_r); free(pc_i); return;
                }
                DSPDoubleSplitComplex si = {ir, ii}, sf = {fr, fi};
                double *acc = thr_ref + tid * map_el;
                for (uint32_t rx = lo; rx < hi_r; rx++) {
                    const float *cpi_rx = st->b_in0 + (size_t)rx * np * ns * 2u;
                    for (uint32_t p = 0u; p < np; p++) {
                        const float *row = cpi_rx + (size_t)p * ns * 2u;
                        for (uint32_t s = 0u; s < ns; s++) {
                            double w = eval_win_f64(BM_RF_WIN_HAMMING, s, ns);
                            ir[s] = row[2u * s] * w; ii[s] = row[2u * s + 1u] * w;
                        }
                        for (uint32_t s = ns; s < nf; s++) { ir[s] = 0.0; ii[s] = 0.0; }
                        vDSP_fft_zopD(sdf, &si, 1, &sf, 1, lgf, kFFTDirection_Forward);
                        for (uint32_t s = 0u; s < nf; s++) {
                            double r = fr[s] * or_h[s] - fi[s] * oi_h[s];
                            double im = fr[s] * oi_h[s] + fi[s] * or_h[s];
                            ir[s] = r; ii[s] = im;
                        }
                        vDSP_fft_zopD(sdf, &si, 1, &sf, 1, lgf, kFFTDirection_Inverse);
                        for (uint32_t s = 0u; s < ns; s++) {
                            pc_r[(size_t)p * ns + s] = fr[s];
                            pc_i[(size_t)p * ns + s] = fi[s];
                        }
                    }
                    for (uint32_t s = 0u; s < ns; s++) {
                        for (uint32_t p = 0u; p < np; p++) {
                            double w = eval_win_f64(BM_RF_WIN_TAYLOR, p, np);
                            ir[p] = pc_r[(size_t)p * ns + s] * w;
                            ii[p] = pc_i[(size_t)p * ns + s] * w;
                        }
                        vDSP_fft_zopD(sds, &si, 1, &sf, 1, lgs, kFFTDirection_Forward);
                        for (uint32_t d = 0u; d < np; d++) {
                            uint32_t dout = (d + half_d) & (np - 1u);
                            acc[(size_t)dout * ns + s] += fr[d] * fr[d] + fi[d] * fi[d];
                        }
                    }
                }
                free(ir); free(ii); free(fr); free(fi); free(pc_r); free(pc_i);
            });
            for (uint32_t t = 0u; t < active; t++) {
                for (size_t i = 0u; i < map_el; i++) ref0[i] += thr_ref[t * map_el + i];
            }
            vDSP_destroy_fftsetupD(sdf); vDSP_destroy_fftsetupD(sds);
            free(hr); free(hi); free(or_h); free(oi_h); free(thr_ref);

            st->has_mpsg = build_mpsg_rd(nrx, np, ns, rl, nf, st->win_fast,
                                         st->win_slow, st->mg_in0, st->mg_in1,
                                         st->mg_out0, &st->mg_bun, &st->mg_args);
        } else if (kind == RVS_GPU_CFAR) {
            const uint32_t M = D0, D = D1, R = D2;
            const uint32_t max_dets = 4096u;
            st->cfar_p = (bm_rf_cfar2d_params){
                .n_maps = M, .n_doppler = D, .n_range = R,
                .guard_doppler = 2u, .guard_range = 2u,
                .train_doppler = 4u, .train_range = 4u,
                .method = BM_RF_CFAR_CA, .range_bc = BM_RF_RANGE_BC_MIRROR,
                .os_rank = 0u, .alpha = 12.0f, .max_dets = max_dets,
                .flags = BM_RF_FLAG_CFAR_NMS_3X3
            };
            const size_t cells = (size_t)M * D * R;
            const uint32_t hd = 6u, hr = 6u;
            const size_t sat_el = (size_t)(D + 2u * hd + 1u) * (size_t)(R + 2u * hr + 1u);
            const uint32_t active = M < RFVS_CPU_THREADS ? M : RFVS_CPU_THREADS;
            st->cfar_pm_cap = 256u;
            st->o_in0 = alloc_shared(cells * 4u);
            st->o_out0 = alloc_shared(cells * 4u);
            st->o_out1 = alloc_shared(cells);
            st->o_out2 = alloc_shared((size_t)max_dets * sizeof(bm_rf_cfar_det));
            st->o_out3 = alloc_shared(16u);
            st->mg_in0 = alloc_shared(cells * 4u);
            st->mg_out0 = alloc_shared(cells * 4u);
            st->mg_out1 = alloc_shared(cells);
            st->b_in0 = (float *)malloc(cells * 4u);
            st->b_out0 = (float *)malloc(cells * 4u);
            st->b_mask = (uint8_t *)malloc(cells);
            st->b_dets = (bm_rf_cfar_det *)malloc((size_t)max_dets * sizeof(bm_rf_cfar_det));
            st->thr_sat = (double *)malloc((size_t)active * sat_el * sizeof(double));
            st->cfar_pm_cnt = (uint32_t *)calloc(M, sizeof(uint32_t));
            st->cfar_pm_dets = (bm_rf_cfar_det *)malloc((size_t)M * st->cfar_pm_cap * sizeof(bm_rf_cfar_det));
            ref0 = (double *)malloc(cells * sizeof(double));
            ref_mask = (uint8_t *)malloc(cells);
            if (!st->o_in0 || !st->o_out0 || !st->o_out1 || !st->o_out2 ||
                !st->o_out3 || !st->mg_in0 || !st->mg_out0 || !st->mg_out1 ||
                !st->b_in0 || !st->b_out0 || !st->b_mask || !st->b_dets ||
                !st->thr_sat || !st->cfar_pm_cnt || !st->cfar_pm_dets ||
                !ref0 || !ref_mask) {
                free(ref0); free(ref_mask); rfvs_release(st); return BM_ERR_MEMORY;
            }
            // Smooth bounded clutter [0.5, 1.5] + 4 strong well-separated targets per map
            // so no cell sits within float32 rounding of threshold (0 boundary ambiguity!).
            for (size_t i = 0u; i < cells; i++) {
                st->b_in0[i] = 0.5f + (float)rng_u01(&seed);
            }
            for (uint32_t m = 0u; m < M; m++) {
                for (uint32_t k = 0u; k < 4u; k++) {
                    uint32_t td = (D / 5u) * (k + 1u) + (m % 7u);
                    uint32_t tr = (R / 5u) * (k + 1u) + ((m * 13u) % 19u);
                    if (td < D && tr < R) {
                        st->b_in0[((size_t)m * D + td) * R + tr] = 60.0f + (float)k * 10.0f;
                    }
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, cells * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, cells * 4u);

            // Independent pure-double reference (exact 2D ring sums + 3x3 NMS)
            __block uint32_t ref_tot = 0u;
            const double inv_nt = 1.0 / (double)bm_rf_cfar2d_train_count(2u, 2u, 4u, 4u);
            const double alpha_d = (double)st->cfar_p.alpha;
            dispatch_apply(active, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)M * tid) / active);
                const uint32_t hi = (uint32_t)(((uint64_t)M * (tid + 1u)) / active);
                const uint32_t pad_h = D + 2u * hd, pad_w = R + 2u * hr, sw = pad_w + 1u;
                double *sat = (double *)malloc((size_t)(pad_h + 1u) * sw * sizeof(double));
                if (!sat) { __atomic_store_n(&ref_oom, 1, __ATOMIC_RELAXED); return; }
                uint32_t lcnt = 0u;
                for (uint32_t m = lo; m < hi; m++) {
                    const float *pm = st->b_in0 + (size_t)m * D * R;
                    double *rt = ref0 + (size_t)m * D * R;
                    uint8_t *rm = ref_mask + (size_t)m * D * R;
                    memset(sat, 0, (size_t)sw * sizeof(double));
                    for (uint32_t py = 0u; py < pad_h; py++) {
                        uint32_t sd = (uint32_t)cfar_wrap((int)py - (int)hd, (int)D);
                        double run = 0.0;
                        sat[(size_t)(py + 1u) * sw] = 0.0;
                        for (uint32_t px = 0u; px < pad_w; px++) {
                            int sr = (int)px - (int)hr;
                            if (sr < 0 || sr >= (int)R) sr = cfar_mirror(sr, (int)R);
                            run += (double)pm[(size_t)sd * R + (uint32_t)sr];
                            sat[(size_t)(py + 1u) * sw + px + 1u] =
                                sat[(size_t)py * sw + px + 1u] + run;
                        }
                    }
                    for (uint32_t d = 0u; d < D; d++) {
                        uint32_t cy = d + hd;
                        for (uint32_t r = 0u; r < R; r++) {
                            uint32_t cx = r + hr;
                            double os = sat[(size_t)(cy + hd + 1u) * sw + cx + hr + 1u] -
                                        sat[(size_t)(cy - hd) * sw + cx + hr + 1u] -
                                        sat[(size_t)(cy + hd + 1u) * sw + cx - hr] +
                                        sat[(size_t)(cy - hd) * sw + cx - hr];
                            double is = sat[(size_t)(cy + 2u + 1u) * sw + cx + 2u + 1u] -
                                        sat[(size_t)(cy - 2u) * sw + cx + 2u + 1u] -
                                        sat[(size_t)(cy + 2u + 1u) * sw + cx - 2u] +
                                        sat[(size_t)(cy - 2u) * sw + cx - 2u];
                            double tv = alpha_d * ((os - is) * inv_nt);
                            rt[(size_t)d * R + r] = tv;
                            double pc = (double)pm[(size_t)d * R + r];
                            uint8_t hit = pc > tv ? 1u : 0u;
                            if (hit) {
                                for (int dd = -1; dd <= 1 && hit; dd++) {
                                    uint32_t nd = (uint32_t)cfar_wrap((int)d + dd, (int)D);
                                    for (int dr = -1; dr <= 1; dr++) {
                                        if (dd == 0 && dr == 0) continue;
                                        int rr = (int)r + dr;
                                        if (rr < 0 || rr >= (int)R) continue;
                                        double pn = (double)pm[(size_t)nd * R + (uint32_t)rr];
                                        if (dd < 0 || (dd == 0 && dr < 0)) {
                                            if (!(pc > pn)) { hit = 0u; break; }
                                        } else {
                                            if (!(pc >= pn)) { hit = 0u; break; }
                                        }
                                    }
                                }
                            }
                            rm[(size_t)d * R + r] = hit;
                            lcnt += hit;
                        }
                    }
                }
                free(sat);
                __atomic_fetch_add(&ref_tot, lcnt, __ATOMIC_RELAXED);
            });
            ref_dcnt = ref_tot;

            st->has_mpsg = build_mpsg_cfar(M, D, R, &st->cfar_p, st->mg_in0,
                                           st->mg_out0, st->mg_out1,
                                           &st->mg_bun, &st->mg_args);
        } else if (kind == RVS_HETERO_DAS) {
            const uint32_t nrx = D0, npts = D1, ns = 1024u;
            st->das_p = (bm_rf_das_params){
                .n_rx = nrx, .n_samples = ns, .n_pts = npts,
                .signal_kind = BM_RF_SIGNAL_REAL, .interp = BM_RF_INTERP_CUBIC,
                .fs = 20e6f, .c_sound = 1540.0f, .t0 = 0.0f, .f_carrier = 0.0f,
                .tx_pos = {0.0f, 0.0f, 0.0f},
                .flags = BM_RF_FLAG_DAS_TWO_WAY
            };
            st->o_in0 = alloc_shared((size_t)nrx * ns * 4u);
            st->o_in1 = alloc_shared((size_t)nrx * 3u * 4u);
            st->o_in2 = alloc_shared((size_t)npts * 3u * 4u);
            st->o_in3 = alloc_shared((size_t)nrx * 4u);
            st->o_out0 = alloc_shared((size_t)npts * 4u);
            st->mg_in0 = alloc_shared((size_t)nrx * ns * 4u);
            st->mg_in1 = alloc_shared((size_t)nrx * 3u * 4u);
            st->mg_in2 = alloc_shared((size_t)npts * 3u * 4u);
            st->mg_in3 = alloc_shared((size_t)nrx * 4u);
            st->mg_out0 = alloc_shared((size_t)npts * 4u);
            st->b_in0 = (float *)malloc((size_t)nrx * ns * 4u);
            st->b_in1 = (float *)malloc((size_t)nrx * 3u * 4u);
            st->b_in2 = (float *)malloc((size_t)npts * 3u * 4u);
            st->b_in3 = (float *)malloc((size_t)nrx * 4u);
            st->b_out0 = (float *)malloc((size_t)npts * 4u);
            st->thr_f0 = (float *)malloc((size_t)RFVS_CPU_THREADS * 256u * 4u);
            st->thr_f1 = (float *)malloc((size_t)RFVS_CPU_THREADS * 256u * 4u);
            st->thr_f2 = (float *)malloc((size_t)RFVS_CPU_THREADS * 256u * 4u);
            ref0 = (double *)malloc((size_t)npts * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_in3 ||
                !st->o_out0 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_in3 || !st->mg_out0 || !st->b_in0 || !st->b_in1 ||
                !st->b_in2 || !st->b_in3 || !st->b_out0 || !st->thr_f0 ||
                !st->thr_f1 || !st->thr_f2 || !ref0) {
                free(ref0); rfvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t r = 0u; r < nrx; r++) {
                st->b_in1[3u * r] = ((float)r - 0.5f * (float)(nrx - 1u)) * 0.0003f;
                st->b_in1[3u * r + 1u] = 0.0f;
                st->b_in1[3u * r + 2u] = 0.0f;
                st->b_in3[r] = (float)eval_win_f64(BM_RF_WIN_HAMMING, r, nrx);
                // Smooth bandlimited RF signal per channel
                double ph0 = rng_u01(&seed) * RFVS_TWO_PI;
                for (uint32_t s = 0u; s < ns; s++) {
                    double t = (double)s / 20e6;
                    st->b_in0[(size_t)r * ns + s] =
                        (float)(0.7 * cos(RFVS_TWO_PI * 2.5e6 * t + ph0) +
                                0.3 * sin(RFVS_TWO_PI * 1.1e6 * t + 0.5 * ph0));
                }
            }
            for (uint32_t p = 0u; p < npts; p++) {
                st->b_in2[3u * p] = (float)(rng_sym(&seed) * 0.015);
                st->b_in2[3u * p + 1u] = (float)(rng_sym(&seed) * 0.005);
                st->b_in2[3u * p + 2u] = (float)(0.004 + rng_u01(&seed) * 0.026);
            }
            memcpy(st->o_in0.contents, st->b_in0, (size_t)nrx * ns * 4u);
            memcpy(st->o_in1.contents, st->b_in1, (size_t)nrx * 3u * 4u);
            memcpy(st->o_in2.contents, st->b_in2, (size_t)npts * 3u * 4u);
            memcpy(st->o_in3.contents, st->b_in3, (size_t)nrx * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)nrx * ns * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)nrx * 3u * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)npts * 3u * 4u);
            memcpy(st->mg_in3.contents, st->b_in3, (size_t)nrx * 4u);

            // Pure-double DAS reference
            dispatch_apply(RFVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)npts * tid) / RFVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)npts * (tid + 1u)) / RFVS_CPU_THREADS);
                const double icfs = 20e6 / 1540.0;
                const int hi_i = (int)ns - 1;
                for (uint32_t p = lo; p < hi; p++) {
                    double px = st->b_in2[3u * p], py = st->b_in2[3u * p + 1u],
                           pz = st->b_in2[3u * p + 2u];
                    double d_tx = sqrt(px * px + py * py + pz * pz);
                    double acc = 0.0;
                    for (uint32_t r = 0u; r < nrx; r++) {
                        double dx = px - st->b_in1[3u * r];
                        double dy = py - st->b_in1[3u * r + 1u];
                        double dz = pz - st->b_in1[3u * r + 2u];
                        double s = (d_tx + sqrt(dx * dx + dy * dy + dz * dz)) * icfs;
                        if (s < 0.0 || s > (double)hi_i) continue;
                        int i0 = (int)floor(s);
                        if (i0 < 0) i0 = 0;
                        if (i0 > hi_i) i0 = hi_i;
                        double f = s - (double)i0;
                        const float *row = st->b_in0 + (size_t)r * ns;
                        int im1 = i0 > 0 ? i0 - 1 : 0;
                        int ip1 = i0 + 1 <= hi_i ? i0 + 1 : hi_i;
                        int ip2 = i0 + 2 <= hi_i ? i0 + 2 : hi_i;
                        double w0 = ((-0.5 * f + 1.0) * f - 0.5) * f;
                        double w1 = ((1.5 * f - 2.5) * f) * f + 1.0;
                        double w2 = ((-1.5 * f + 2.0) * f + 0.5) * f;
                        double w3 = ((0.5 * f - 0.5) * f) * f;
                        acc += (double)st->b_in3[r] *
                               (w0 * row[im1] + w1 * row[i0] + w2 * row[ip1] + w3 * row[ip2]);
                    }
                    ref0[p] = acc;
                }
            });

            st->has_mpsg = build_mpsg_das(nrx, ns, npts, &st->das_p, st->mg_in0,
                                          st->mg_in1, st->mg_in2, st->mg_in3,
                                          st->mg_out0, &st->mg_bun, &st->mg_args);
        } else {
            // RVS_GPU_MVDR or RVS_GPU_MUSIC
            const uint32_t B = D0, M = D1, G = D2, K = 256u;
            const int is_music = (kind == RVS_GPU_MUSIC);
            const uint32_t nsrc = is_music ? (M > 4u ? 3u : 1u) : 0u;
            st->n_snap = K; st->n_sources = nsrc;
            st->doa_p = (bm_rf_doa_params){
                .n_bins = B, .n_rx = M, .n_snap = K, .n_grid = G,
                .n_sources = nsrc,
                .method = is_music ? BM_RF_DOA_MUSIC : BM_RF_DOA_MVDR,
                .diag_load = is_music ? 1e-3f : 1e-2f,
                .floor_eps = 1e-6f, .max_jacobi_sweeps = 15u,
                .flags = BM_RF_FLAG_DOA_FBSS | BM_RF_FLAG_OUT_LOG_DB
            };
            const size_t x_el = (size_t)B * M * K * 2u;
            const size_t st_el = (size_t)G * M * 2u;
            const size_t sp_el = (size_t)B * G;
            const size_t mm2 = (size_t)M * M * 2u;
            const size_t mg2 = (size_t)M * G * 2u;
            st->o_in0 = alloc_shared(x_el * 4u);
            st->o_in1 = alloc_shared(st_el * 4u);
            st->o_out0 = alloc_shared(sp_el * 4u);
            st->b_in0 = (float *)malloc(x_el * 4u);
            st->b_in1 = (float *)malloc(st_el * 4u);
            st->b_out0 = (float *)malloc(sp_el * 4u);
            st->thr_f0 = (float *)malloc((size_t)RFVS_CPU_THREADS * mm2 * 4u);
            st->thr_f1 = (float *)malloc((size_t)RFVS_CPU_THREADS * mm2 * 4u);
            st->thr_f2 = (float *)malloc((size_t)RFVS_CPU_THREADS * mg2 * 4u);
            st->thr_f3 = (float *)malloc((size_t)RFVS_CPU_THREADS * M * 4u);
            ref0 = (double *)malloc(sp_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->b_in0 ||
                !st->b_in1 || !st->b_out0 || !st->thr_f0 || !st->thr_f1 ||
                !st->thr_f2 || !st->thr_f3 || !ref0) {
                free(ref0); rfvs_release(st); return BM_ERR_MEMORY;
            }
            // Shared ULA steering matrix [G, M] over [-60, +60] deg
            for (uint32_t g = 0u; g < G; g++) {
                double deg = -60.0 + 120.0 * (double)g / (double)(G - 1u);
                double s = sin(deg * RFVS_PI / 180.0);
                for (uint32_t m = 0u; m < M; m++) {
                    double ph = -RFVS_PI * (double)m * s;
                    st->b_in1[((size_t)g * M + m) * 2u] = (float)cos(ph);
                    st->b_in1[((size_t)g * M + m) * 2u + 1u] = (float)sin(ph);
                }
            }
            // Synthetic well-separated phased-array snapshot data (3 sources + white noise)
            const double src_deg[3] = {-22.0, 5.0, 31.0};
            const uint32_t n_s = is_music ? nsrc : 3u;
            for (uint32_t b = 0u; b < B; b++) {
                float *Xb = st->b_in0 + (size_t)b * M * K * 2u;
                double s_shift = ((double)(b % 11u) - 5.0) * 0.7;
                double ar[3][64], ai[3][64];
                for (uint32_t s = 0u; s < n_s; s++) {
                    double sv = sin((src_deg[s] + s_shift) * RFVS_PI / 180.0);
                    for (uint32_t m = 0u; m < M; m++) {
                        double ph = -RFVS_PI * (double)m * sv;
                        ar[s][m] = cos(ph); ai[s][m] = sin(ph);
                    }
                }
                for (uint32_t k = 0u; k < K; k++) {
                    double sr[3], si[3];
                    for (uint32_t s = 0u; s < n_s; s++) {
                        sr[s] = 3.0 * rng_sym(&seed);
                        si[s] = 3.0 * rng_sym(&seed);
                    }
                    for (uint32_t m = 0u; m < M; m++) {
                        double vr = 0.25 * rng_sym(&seed), vi = 0.25 * rng_sym(&seed);
                        for (uint32_t s = 0u; s < n_s; s++) {
                            vr += ar[s][m] * sr[s] - ai[s][m] * si[s];
                            vi += ar[s][m] * si[s] + ai[s][m] * sr[s];
                        }
                        Xb[((size_t)m * K + k) * 2u] = (float)vr;
                        Xb[((size_t)m * K + k) * 2u + 1u] = (float)vi;
                    }
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, x_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, st_el * 4u);

            if (is_music) {
                // Pre-query optimal $NEWLAPACK cheevd_ and cheev_ workspaces (zero malloc in loop!)
                const char jobz = 'V', uplo = 'L';
                const __LAPACK_int n_i = (__LAPACK_int)M, q_i = -1;
                __LAPACK_float_complex wq1 = {0}, wq2 = {0};
                float rwq1 = 0.0f;
                __LAPACK_int iwq1 = 0, info = 0;
                cheevd_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq1, &q_i,
                        &rwq1, &q_i, &iwq1, &q_i, &info);
                cheev_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq2, &q_i, NULL, &info);
                __LAPACK_int lw1 = (__LAPACK_int)crealf(wq1) + 16;
                __LAPACK_int lw2 = (__LAPACK_int)crealf(wq2) + 16;
                __LAPACK_int lrw1 = (__LAPACK_int)rwq1 + 16;
                __LAPACK_int lrw2 = 3 * n_i + 16;
                st->lap_lwork = lw1 > lw2 ? lw1 : lw2;
                st->lap_lwork_ev = lw2;
                st->lap_lrwork = lrw1 > lrw2 ? lrw1 : lrw2;
                st->lap_lrwork_ev = lrw2;
                st->lap_liwork = iwq1 > 32 ? (iwq1 + 16) : 32;
                st->lap_work = (__LAPACK_float_complex *)malloc(
                    (size_t)RFVS_CPU_THREADS * (size_t)st->lap_lwork * sizeof(__LAPACK_float_complex));
                st->lap_rwork = (float *)malloc(
                    (size_t)RFVS_CPU_THREADS * (size_t)st->lap_lrwork * sizeof(float));
                st->lap_iwork = (__LAPACK_int *)malloc(
                    (size_t)RFVS_CPU_THREADS * (size_t)st->lap_liwork * sizeof(__LAPACK_int));
                if (!st->lap_work || !st->lap_rwork || !st->lap_iwork) {
                    free(ref0); rfvs_release(st); return BM_ERR_MEMORY;
                }
            } else {
                st->mg_in0 = alloc_shared(x_el * 4u);
                st->mg_in1 = alloc_shared(st_el * 4u);
                st->mg_out0 = alloc_shared(sp_el * 4u);
                if (st->mg_in0 && st->mg_in1 && st->mg_out0) {
                    memcpy(st->mg_in0.contents, st->b_in0, x_el * 4u);
                    memcpy(st->mg_in1.contents, st->b_in1, st_el * 4u);
                    st->has_mpsg = build_mpsg_mvdr(B, M, K, G, st->doa_p.diag_load,
                                                   st->doa_p.floor_eps, st->mg_in0,
                                                   st->mg_in1, st->mg_out0,
                                                   &st->mg_bun, &st->mg_args);
                }
            }

            // Pure-double independent DoA reference across 10 cores
            const double inv_k = 1.0 / (double)K;
            const double dl = (double)st->doa_p.diag_load;
            const double fe = (double)st->doa_p.floor_eps;
            dispatch_apply(RFVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)B * tid) / RFVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)B * (tid + 1u)) / RFVS_CPU_THREADS);
                double Rr[64 * 64], Ri[64 * 64], Hr[64 * 64], Hi[64 * 64];
                double Ur[64 * 64], Ui[64 * 64];
                for (uint32_t b = lo; b < hi; b++) {
                    const float *Xb = st->b_in0 + (size_t)b * M * K * 2u;
                    for (uint32_t i = 0u; i < M; i++) {
                        for (uint32_t j = 0u; j <= i; j++) {
                            double sr = 0.0, si = 0.0;
                            const float *xi = Xb + (size_t)i * K * 2u;
                            const float *xj = Xb + (size_t)j * K * 2u;
                            for (uint32_t k = 0u; k < K; k++) {
                                double ar = xi[2u * k], ai = xi[2u * k + 1u];
                                double br = xj[2u * k], bi = xj[2u * k + 1u];
                                sr += ar * br + ai * bi;
                                si += ai * br - ar * bi;
                            }
                            sr *= inv_k;
                            si = (i == j) ? 0.0 : (si * inv_k);
                            Rr[i * M + j] = sr; Ri[i * M + j] = si;
                            Rr[j * M + i] = sr; Ri[j * M + i] = -si;
                        }
                    }
                    for (uint32_t i = 0u; i < M; i++) {
                        for (uint32_t j = 0u; j < M; j++) {
                            uint32_t mi = M - 1u - i, mj = M - 1u - j;
                            Hr[i * M + j] = 0.5 * (Rr[i * M + j] + Rr[mi * M + mj]) +
                                            (i == j ? dl : 0.0);
                            Hi[i * M + j] = (i == j) ? 0.0 : 0.5 * (Ri[i * M + j] - Ri[mi * M + mj]);
                        }
                    }
                    double *so = ref0 + (size_t)b * G;
                    if (!is_music) {
                        // Cholesky H = L L^H
                        for (uint32_t j = 0u; j < M; j++) {
                            double d = Hr[j * M + j];
                            for (uint32_t k = 0u; k < j; k++) {
                                double lr = Hr[j * M + k], li = Hi[j * M + k];
                                d -= lr * lr + li * li;
                            }
                            double ljj = sqrt(d);
                            Hr[j * M + j] = ljj; Hi[j * M + j] = 0.0;
                            for (uint32_t i = j + 1u; i < M; i++) {
                                double sr = Hr[i * M + j], si = Hi[i * M + j];
                                for (uint32_t k = 0u; k < j; k++) {
                                    double lir = Hr[i * M + k], lii = Hi[i * M + k];
                                    double ljr = Hr[j * M + k], lji = Hi[j * M + k];
                                    sr -= lir * ljr + lii * lji;
                                    si -= lii * ljr - lir * lji;
                                }
                                Hr[i * M + j] = sr / ljj; Hi[i * M + j] = si / ljj;
                            }
                        }
                        for (uint32_t g = 0u; g < G; g++) {
                            const float *ag = st->b_in1 + (size_t)g * M * 2u;
                            double yr[64], yi[64], n2 = 0.0;
                            for (uint32_t i = 0u; i < M; i++) {
                                double sr = ag[2u * i], si = ag[2u * i + 1u];
                                for (uint32_t k = 0u; k < i; k++) {
                                    double lr = Hr[i * M + k], li = Hi[i * M + k];
                                    sr -= lr * yr[k] - li * yi[k];
                                    si -= lr * yi[k] + li * yr[k];
                                }
                                yr[i] = sr / Hr[i * M + i];
                                yi[i] = si / Hr[i * M + i];
                                n2 += yr[i] * yr[i] + yi[i] * yi[i];
                            }
                            double pv = 1.0 / (n2 > fe ? n2 : fe);
                            so[g] = 10.0 * log10(pv > fe ? pv : fe);
                        }
                    } else {
                        ref_jacobi_herm_f64(Hr, Hi, Ur, Ui, M);
                        uint32_t ord[64];
                        for (uint32_t i = 0u; i < M; i++) ord[i] = i;
                        for (uint32_t i = 1u; i < M; i++) {
                            uint32_t key = ord[i], j = i;
                            while (j > 0u && Hr[ord[j - 1u] * M + ord[j - 1u]] > Hr[key * M + key]) {
                                ord[j] = ord[j - 1u]; j--;
                            }
                            ord[j] = key;
                        }
                        const uint32_t nn = M - nsrc;
                        for (uint32_t g = 0u; g < G; g++) {
                            const float *ag = st->b_in1 + (size_t)g * M * 2u;
                            double n2 = 0.0;
                            for (uint32_t q = 0u; q < nn; q++) {
                                uint32_t col = ord[q];
                                double dr = 0.0, di = 0.0;
                                for (uint32_t m = 0u; m < M; m++) {
                                    double ur = Ur[m * M + col], ui = Ui[m * M + col];
                                    double ar = ag[2u * m], ai = ag[2u * m + 1u];
                                    dr += ur * ar + ui * ai;
                                    di += ur * ai - ui * ar;
                                }
                                n2 += dr * dr + di * di;
                            }
                            double pv = 1.0 / (n2 > fe ? n2 : fe);
                            so[g] = 10.0 * log10(pv > fe ? pv : fe);
                        }
                    }
                }
            });
        }

        if (ref_oom) {
            free(ref0); free(ref_mask); rfvs_release(st); return BM_ERR_MEMORY;
        }

        // Run OURS once and verify 100% of elements against pure-double reference.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref_mask);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            rfvs_release(st);
            return ms;
        }
        float *oo0 = (float *)st->o_out0.contents;
        uint8_t *om0 = st->o_out1 ? (uint8_t *)st->o_out1.contents : NULL;
        bm_rf_cfar_det *od0 = st->o_out2 ? (bm_rf_cfar_det *)st->o_out2.contents : NULL;
        uint32_t odc0 = st->o_out3 ? *(const uint32_t *)st->o_out3.contents : 0u;
        if (request->corrupt == VS_OURS && oo0) oo0[0] = NAN;
        verify_rf_outputs(st, oo0, om0, od0, odc0, ref0, ref_mask, ref_dcnt,
                          &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                          sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all base candidates; pick fastest passing.
        rfvs_cand cands[RFVS_MAX_CANDS];
        int ncands = 0;
        if (kind == RVS_HETERO_PC) {
            cands[ncands++] = RC_VDSP_10C;
            cands[ncands++] = RC_VDSP_1T;
        } else if (kind == RVS_GPU_RD) {
            cands[ncands++] = RC_VDSP_10C;
        } else if (kind == RVS_GPU_CFAR) {
            cands[ncands++] = RC_GCD_10C;
        } else if (kind == RVS_HETERO_DAS) {
            cands[ncands++] = RC_VFORCE_10C;
            cands[ncands++] = RC_GCD_10C;
        } else if (kind == RVS_GPU_MVDR) {
            cands[ncands++] = RC_LAPACK_10C;
            cands[ncands++] = RC_LAPACK_1T;
        } else {
            cands[ncands++] = RC_LAPACK_10C;
            cands[ncands++] = RC_LAPACK_ALT_10C;
            cands[ncands++] = RC_LAPACK_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = RC_MPSG_L1;
            cands[ncands++] = RC_MPSG_L0;
            cands[ncands++] = RC_MPSG_EX_L1;
            cands[ncands++] = RC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            rfvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo0 = is_mpsg_cand(c) ? (float *)st->mg_out0.contents : st->b_out0;
                uint8_t *bm0 = is_mpsg_cand(c)
                                   ? (st->mg_out1 ? (uint8_t *)st->mg_out1.contents : NULL)
                                   : st->b_mask;
                if (request->corrupt == VS_BASE && bo0) bo0[0] = NAN;
                verify_rf_outputs(st, bo0, bm0, st->b_dets, st->b_det_cnt,
                                  ref0, ref_mask, ref_dcnt, &c_pass, c_chk,
                                  sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < RFVS_TRIAL_WARM_NS && w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[RFVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < RFVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, RFVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med_ns = samples[RFVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = rfvs_cand_name(kind, c);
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
        }

        free(ref0); free(ref_mask);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            rfvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 rfvs_cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double d0 = (double)D0, d1 = (double)D1, d2 = (double)D2;
        if (kind == RVS_HETERO_PC) {
            const double nf = (double)st->n_fft, ns = (double)st->out_len;
            pair->bytes = (2.0 * d0 * ns + (double)st->ref_len) * 8.0;
            pair->flops = d0 * (10.0 * nf * log2(nf) + 6.0 * nf);
        } else if (kind == RVS_GPU_RD) {
            const double nf = (double)st->n_fft;
            pair->bytes = (d0 * d1 * d2 * 8.0) + (d1 * d2 * 4.0);
            pair->flops = d0 * d1 * (10.0 * nf * log2(nf) + 6.0 * nf) +
                          d0 * d2 * (5.0 * d1 * log2(d1)) + 4.0 * d0 * d1 * d2;
        } else if (kind == RVS_GPU_CFAR) {
            pair->bytes = d0 * d1 * d2 * (4.0 + 4.0 + 1.0);
            pair->flops = d0 * d1 * d2 * 155.0; // 144 training ring + threshold + 3x3 NMS
        } else if (kind == RVS_HETERO_DAS) {
            pair->bytes = (d0 * 1024.0 + d0 * 4.0 + d1 * 4.0) * 4.0;
            pair->flops = d0 * d1 * 34.0; // 3D Euclidean dist + 4-tap Catmull-Rom + FMA
        } else if (kind == RVS_GPU_MVDR) {
            const double K = (double)st->n_snap;
            pair->bytes = (d0 * d1 * K * 8.0) + (d2 * d1 * 8.0) + (d0 * d2 * 4.0);
            pair->flops = d0 * (8.0 * d1 * d1 * K + (4.0 / 3.0) * d1 * d1 * d1 +
                                8.0 * d1 * d1 * d2);
        } else {
            const double K = (double)st->n_snap;
            const double nn = (double)(D1 - st->n_sources);
            pair->bytes = (d0 * d1 * K * 8.0) + (d2 * d1 * 8.0) + (d0 * d2 * 4.0);
            pair->flops = d0 * (8.0 * d1 * d1 * K + 24.0 * d1 * d1 * d1 +
                                8.0 * nn * d1 * d2);
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = rfvs_sample;
        pair->release = rfvs_release;
        return BM_OK;
    }
}
