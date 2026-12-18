// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/sar.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SARVS_CPU_THREADS 10u
#define SARVS_TRIAL_SAMPLES 3
#define SARVS_TRIAL_WARM_NS 15000000ull
#define SARVS_SPIN_TIMEOUT_NS 60000000000ull
#define SARVS_MAX_CANDS 8
#define SARVS_MAX_RAM_BYTES (6ull << 30)
#define SARVS_PI 3.14159265358979323846
#define SARVS_TWO_PI 6.28318530717958647692
#define SARVS_SQRT2 1.41421356237309504880
#define SARVS_SQRT1_2 0.70710678118654752440
#define SARVS_TAY_F1 0.387482295404
#define SARVS_TAY_F2 (-0.009564288749)
#define SARVS_TAY_F3 0.004696303137
#define SARVS_TAY_F4 (-0.001333991071)
#define SARVS_TAY_IPK 0.567356367070

typedef enum sarvs_kind {
    SVS_HETERO_RC = 0,
    SVS_HETERO_BP = 1,
    SVS_GPU_BP = 2,
    SVS_GPU_OK = 3,
    SVS_GPU_PGA = 4,
    SVS_HETERO_INSAR = 5,
} sarvs_kind;

typedef enum sarvs_cand {
    SC_VDSP_10C = 0,
    SC_VDSP_1T = 1,
    SC_VFORCE_10C = 2,
    SC_GCD_10C = 3,
    SC_MPSG_L1 = 4,
    SC_MPSG_L0 = 5,
    SC_MPSG_EX_L1 = 6,
    SC_MPSG_EX_L0 = 7,
} sarvs_cand;

static id<MTLDevice> g_svs_dev;
static id<MTLCommandQueue> g_svs_q;
static id<MTLSharedEvent> g_svs_ev;
static uint64_t g_svs_sig;

static bm_status svs_open_metal(char *message, size_t message_size)
{
    if (g_svs_dev != nil) return BM_OK;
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
    g_svs_dev = dev;
    g_svs_q = q;
    g_svs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(sarvs_cand c)
{
    return c >= SC_MPSG_L1 && c <= SC_MPSG_EX_L0;
}

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline uint32_t log2_pow2_u32(uint32_t x)
{
    uint32_t r = 0u;
    while (x > 1u) {
        x >>= 1u;
        r++;
    }
    return r;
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

static inline double rng_gauss(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1.0e-12) u1 = 1.0e-12;
    return sqrt(-2.0 * log(u1)) * cos(SARVS_TWO_PI * rng_u01(s));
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
    return [g_svs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_svs_sig;
    [mcb encodeSignalEvent:g_svs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_svs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > SARVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline double eval_win_f64(bm_sar_window win, uint32_t i, uint32_t len)
{
    if (win == BM_SAR_WIN_RECT || len <= 1u) return 1.0;
    const double ph = SARVS_TWO_PI * ((double)i + 0.5) / (double)len;
    if (win == BM_SAR_WIN_HANN) return 0.5 - 0.5 * cos(ph);
    if (win == BM_SAR_WIN_HAMMING) return 0.54 - 0.46 * cos(ph);
    const double v =
        1.0 + 2.0 * (-SARVS_TAY_F1 * cos(ph) + SARVS_TAY_F2 * cos(2.0 * ph) -
                     SARVS_TAY_F3 * cos(3.0 * ph) +
                     SARVS_TAY_F4 * cos(4.0 * ph));
    return v * SARVS_TAY_IPK;
}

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
    const double rl = sqrt(e2) / (sqrt(r2) + 1.0e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct svs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} svs_mps_bundle;

typedef struct svs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} svs_mps_args;

static void svs_mps_bundle_clear(svs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void svs_mps_args_clear(svs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int svs_bundle_compile(svs_mps_bundle *b, MPSGraph *g,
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_svs_dev];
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

static NSArray<MPSGraphTensorData *> *svs_map_order(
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

static void svs_build_args(const svs_mps_bundle *b,
                           NSArray<MPSGraphTensorData *> *in_vals,
                           NSArray<MPSGraphTensorData *> *out_vals,
                           svs_mps_args *dst)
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
                        ? svs_map_order(b->ex_l1.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l1_out = b->ex_l1
                         ? svs_map_order(b->ex_l1.targetTensors, b->target_order, out_vals)
                         : nil;
    dst->ex_l0_in = b->ex_l0
                        ? svs_map_order(b->ex_l0.feedTensors, b->feed_order, in_vals)
                        : nil;
    dst->ex_l0_out = b->ex_l0
                         ? svs_map_order(b->ex_l0.targetTensors, b->target_order, out_vals)
                         : nil;
}

static bm_status svs_encode_bundle(MPSCommandBuffer *mcb,
                                   const svs_mps_bundle *b,
                                   const svs_mps_args *a, sarvs_cand c)
{
    if (c == SC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == SC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == SC_MPSG_EX_L1 && b->ex_l1 != nil && a->ex_l1_in != nil &&
        a->ex_l1_out != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
        return BM_OK;
    }
    if (c == SC_MPSG_EX_L0 && b->ex_l0 != nil && a->ex_l0_in != nil &&
        a->ex_l0_out != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static MPSGraphTensor *svs_const_f32(MPSGraph *g, const float *data,
                                     NSArray<NSNumber *> *shape)
{
    size_t n = 1u;
    for (NSNumber *s in shape) n *= (size_t)s.unsignedLongValue;
    NSData *nd = [NSData dataWithBytes:data length:n * sizeof(float)];
    return [g constantWithData:nd shape:shape dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *svs_const_i32(MPSGraph *g, const int32_t *data,
                                     NSArray<NSNumber *> *shape)
{
    size_t n = 1u;
    for (NSNumber *s in shape) n *= (size_t)s.unsignedLongValue;
    NSData *nd = [NSData dataWithBytes:data length:n * sizeof(int32_t)];
    return [g constantWithData:nd shape:shape dataType:MPSDataTypeInt32];
}

// ---------------------------------------------------------------------------
// Pure-Double Independent References (10-core GCD for fast prepare)
// ---------------------------------------------------------------------------

static void ref_fft_1d_f64(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const double ang = (inv ? 1.0 : -1.0) * SARVS_TWO_PI / (double)len;
        const uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                const double wr = cos(ang * (double)k);
                const double wi = sin(ang * (double)k);
                const double ur = re[i + k], ui = im[i + k];
                const double vr = re[i + k + half] * wr - im[i + k + half] * wi;
                const double vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
    }
}

static void ref_dct2_1d_f64(const double *in, double *out, uint32_t n,
                            double *zre, double *zim)
{
    const uint32_t m = n >> 1u, mh = m >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        zre[j] = in[4u * j];
        zim[j] = in[4u * j + 2u];
        const uint32_t hi = m - 1u - j;
        zre[hi] = in[4u * j + 3u];
        zim[hi] = in[4u * j + 1u];
    }
    ref_fft_1d_f64(zre, zim, m, 0);
    out[0u] = zre[0u] + zim[0u];
    out[m] = (zre[0u] - zim[0u]) * SARVS_SQRT1_2;
    {
        const double a = -SARVS_PI * (double)mh / (2.0 * (double)n);
        const double wr = cos(a), wi = sin(a);
        const double ar = zre[mh], ai = -zim[mh];
        out[mh] = ar * wr - ai * wi;
        out[n - mh] = -(ar * wi + ai * wr);
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const double ar = zre[k], ai = zim[k];
        const double br = zre[mk], bi = zim[mk];
        const double er = 0.5 * (ar + br), ei = 0.5 * (ai - bi);
        const double or_ = 0.5 * (ai + bi), oi = 0.5 * (br - ar);
        const double ha = -SARVS_TWO_PI * (double)k / (double)n;
        const double hr = cos(ha), hi = sin(ha);
        const double wr = hr * or_ - hi * oi, wi = hr * oi + hi * or_;
        const double vkr = er + wr, vki = ei + wi;
        const double vmr = er - wr, vmi = -(ei - wi);
        const double a1 = -SARVS_PI * (double)k / (2.0 * (double)n);
        const double d1r = cos(a1), d1i = sin(a1);
        out[k] = vkr * d1r - vki * d1i;
        out[n - k] = -(vkr * d1i + vki * d1r);
        const double a2 = -SARVS_PI * (double)mk / (2.0 * (double)n);
        const double d2r = cos(a2), d2i = sin(a2);
        out[mk] = vmr * d2r - vmi * d2i;
        out[n - mk] = -(vmr * d2i + vmi * d2r);
    }
}

static void ref_idct2_1d_f64(const double *in, double *out, uint32_t n,
                             double *zre, double *zim)
{
    const uint32_t m = n >> 1u, mh = m >> 1u;
    const double v0 = in[0u], vm = SARVS_SQRT2 * in[m];
    zre[0u] = v0 + vm;
    zim[0u] = v0 - vm;
    {
        const double a = SARVS_PI * (double)mh / (2.0 * (double)n);
        const double dr = cos(a), di = sin(a);
        const double xr = in[mh], xi = -in[n - mh];
        zre[mh] = 2.0 * (xr * dr - xi * di);
        zim[mh] = -2.0 * (xr * di + xi * dr);
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const double a1 = SARVS_PI * (double)k / (2.0 * (double)n);
        const double d1r = cos(a1), d1i = sin(a1);
        const double x1r = in[k], x1i = -in[n - k];
        const double ar = x1r * d1r - x1i * d1i, ai = x1r * d1i + x1i * d1r;
        const double a2 = SARVS_PI * (double)mk / (2.0 * (double)n);
        const double d2r = cos(a2), d2i = sin(a2);
        const double x2r = in[mk], x2i = -in[n - mk];
        const double br = x2r * d2r - x2i * d2i, bi = x2r * d2i + x2i * d2r;
        const double e2r = ar + br, e2i = ai - bi;
        const double dr_ = ar - br, di_ = ai + bi;
        const double ha = SARVS_TWO_PI * (double)k / (double)n;
        const double hr = cos(ha), hi = sin(ha);
        const double o2r = hr * dr_ - hi * di_, o2i = hr * di_ + hi * dr_;
        zre[k] = e2r - o2i;
        zim[k] = e2i + o2r;
        zre[mk] = e2r + o2i;
        zim[mk] = -e2i + o2r;
    }
    ref_fft_1d_f64(zre, zim, m, 1);
    const double inv_n = 1.0 / (double)n;
    for (uint32_t j = 0u; j < mh; j++) {
        out[4u * j] = zre[j] * inv_n;
        out[4u * j + 2u] = zim[j] * inv_n;
        const uint32_t hi = m - 1u - j;
        out[4u * j + 3u] = zre[hi] * inv_n;
        out[4u * j + 1u] = zim[hi] * inv_n;
    }
}

static inline void ref_cubic_c64(const double *re, const double *im,
                                 uint32_t len, double u, double *or_out,
                                 double *oi_out)
{
    if (u < 0.0 || u > (double)(len - 1u)) {
        *or_out = 0.0;
        *oi_out = 0.0;
        return;
    }
    const double fl = floor(u);
    const int i0 = (int)fl;
    const double t = u - fl, t2 = t * t, t3 = t2 * t;
    const double ws[4] = {-0.5 * t + t2 - 0.5 * t3,
                          1.0 - 2.5 * t2 + 1.5 * t3,
                          0.5 * t + 2.0 * t2 - 1.5 * t3,
                          -0.5 * t2 + 0.5 * t3};
    double sr = 0.0, si = 0.0;
    for (int m = -1; m <= 2; m++) {
        int idx = i0 + m;
        if (idx >= 0 && idx < (int)len) {
            sr += ws[m + 1] * re[idx];
            si += ws[m + 1] * im[idx];
        }
    }
    *or_out = sr;
    *oi_out = si;
}

static inline double wrap_f64(double x)
{
    return x - SARVS_TWO_PI * rint(x / SARVS_TWO_PI);
}

static void ref_dct_poisson_f64(double *rhs_out, uint32_t ny, uint32_t nx)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi =
            (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        double *zre = (double *)malloc((nx >> 1u) * sizeof(double));
        double *zim = (double *)malloc((nx >> 1u) * sizeof(double));
        double *tmp = (double *)malloc(nx * sizeof(double));
        for (uint32_t y = lo; y < hi; y++) {
            double *row = rhs_out + (size_t)y * nx;
            ref_dct2_1d_f64(row, tmp, nx, zre, zim);
            memcpy(row, tmp, nx * sizeof(double));
        }
        free(zre);
        free(zim);
        free(tmp);
    });
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nx * tid) / SARVS_CPU_THREADS);
        const uint32_t hi =
            (uint32_t)(((uint64_t)nx * (tid + 1u)) / SARVS_CPU_THREADS);
        double *zre = (double *)malloc((ny >> 1u) * sizeof(double));
        double *zim = (double *)malloc((ny >> 1u) * sizeof(double));
        double *col = (double *)malloc(ny * sizeof(double));
        double *tmp = (double *)malloc(ny * sizeof(double));
        for (uint32_t x = lo; x < hi; x++) {
            const double sx = sin(SARVS_PI * (double)x / (2.0 * (double)nx));
            const double ev_x = 4.0 * sx * sx;
            for (uint32_t y = 0u; y < ny; y++) col[y] = rhs_out[(size_t)y * nx + x];
            ref_dct2_1d_f64(col, tmp, ny, zre, zim);
            for (uint32_t y = 0u; y < ny; y++) {
                if (x == 0u && y == 0u) {
                    tmp[0u] = 0.0;
                } else {
                    const double sy =
                        sin(SARVS_PI * (double)y / (2.0 * (double)ny));
                    tmp[y] /= (4.0 * sy * sy + ev_x);
                }
            }
            ref_idct2_1d_f64(tmp, col, ny, zre, zim);
            for (uint32_t y = 0u; y < ny; y++) rhs_out[(size_t)y * nx + x] = col[y];
        }
        free(zre);
        free(zim);
        free(col);
        free(tmp);
    });
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi =
            (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        double *zre = (double *)malloc((nx >> 1u) * sizeof(double));
        double *zim = (double *)malloc((nx >> 1u) * sizeof(double));
        double *tmp = (double *)malloc(nx * sizeof(double));
        for (uint32_t y = lo; y < hi; y++) {
            double *row = rhs_out + (size_t)y * nx;
            ref_idct2_1d_f64(row, tmp, nx, zre, zim);
            memcpy(row, tmp, nx * sizeof(double));
        }
        free(zre);
        free(zim);
        free(tmp);
    });
}

// ---------------------------------------------------------------------------
// Benchmark State & Zero-Malloc Accelerate (vDSP / vForce) + GCD Baselines
// ---------------------------------------------------------------------------

#define SARVS_MAX_BP_CHUNKS 64

typedef struct sarvs_state {
    sarvs_kind kind;
    sarvs_cand base_cand;
    uint32_t d0, d1, d2;
    uint32_t ref_len, n_fft, out_len, n_range_bp;

    bm_sar_range_compress_params rc_p;
    bm_sar_backproject_params bp_p;
    bm_sar_omega_k_params ok_p;
    bm_sar_pga_params pga_p;
    bm_sar_insar_params insar_p;

    bm_gpu_sar *ctx;

    // Ours Metal shared buffers
    id<MTLBuffer> o_in0, o_in1, o_in2;
    id<MTLBuffer> o_out0, o_out1;

    // CPU baseline buffers (zero malloc in timed loops)
    float *b_in0, *b_in1, *b_in2;
    float *b_out0, *b_out1;

    // Precomputed vDSP FFT setups & per-thread workspaces
    FFTSetup fft_r, fft_a, fft_p, fft_dx, fft_dy;
    uint32_t log2_r, log2_a, log2_p, log2_dx, log2_dy;
    float *thr_f0, *thr_f1, *thr_f2, *thr_f3;
    float *b_ws0, *b_ws1, *b_ws2, *b_ws3, *b_ws4, *b_ws5, *b_ws6;
    float *b_dct_re_x, *b_dct_im_x, *b_half_re_x, *b_half_im_x;
    float *b_dct_re_y, *b_dct_im_y, *b_half_re_y, *b_half_im_y;
    float *b_hann_p, *b_gold_wsum, *b_ev_2d;

    // MPSGraph buffers, bundles, and prebuilt argument dictionaries
    int has_mpsg;
    id<MTLBuffer> mg_in0, mg_in1, mg_in2;
    id<MTLBuffer> mg_out0, mg_out1;
    id<MTLBuffer> mg_tmp0, mg_tmp1, mg_tmp2, mg_tmp3, mg_tmp4, mg_tmp5;
    id<MTLBuffer> mg_tmp6, mg_tmp7, mg_tmp8, mg_tmp9, mg_hw0, mg_hw1;
    id<MTLBuffer> mg_bp_zero;
    svs_mps_bundle mg_bun0;
    svs_mps_bundle mg_bun1;
    svs_mps_args mg_args0;
    svs_mps_args mg_args_ping[2];
    svs_mps_args mg_bp_chunks[SARVS_MAX_BP_CHUNKS];
    uint32_t mg_n_bp_chunks;
    uint32_t mg_pga_iters;
    svs_mps_args mg_pga_steps[BM_SAR_MAX_PGA_ITERS];
    id<MTLBuffer> mg_pga_hfl[BM_SAR_MAX_PGA_ITERS];
    id<MTLBuffer> mg_pga_first[2];
} sarvs_state;

static void sarvs_release(void *vstate)
{
    sarvs_state *st = (sarvs_state *)vstate;
    if (!st) return;
    if (st->ctx) bm_gpu_sar_free(st->ctx);
    if (st->fft_r) vDSP_destroy_fftsetup(st->fft_r);
    if (st->fft_a) vDSP_destroy_fftsetup(st->fft_a);
    if (st->fft_p) vDSP_destroy_fftsetup(st->fft_p);
    if (st->fft_dx) vDSP_destroy_fftsetup(st->fft_dx);
    if (st->fft_dy) vDSP_destroy_fftsetup(st->fft_dy);
    free(st->b_in0);
    free(st->b_in1);
    free(st->b_in2);
    free(st->b_out0);
    free(st->b_out1);
    free(st->thr_f0);
    free(st->thr_f1);
    free(st->thr_f2);
    free(st->thr_f3);
    free(st->b_ws0);
    free(st->b_ws1);
    free(st->b_ws2);
    free(st->b_ws3);
    free(st->b_ws4);
    free(st->b_ws5);
    free(st->b_ws6);
    free(st->b_dct_re_x);
    free(st->b_dct_im_x);
    free(st->b_half_re_x);
    free(st->b_half_im_x);
    free(st->b_dct_re_y);
    free(st->b_dct_im_y);
    free(st->b_half_re_y);
    free(st->b_half_im_y);
    free(st->b_hann_p);
    free(st->b_gold_wsum);
    free(st->b_ev_2d);
    svs_mps_bundle_clear(&st->mg_bun0);
    svs_mps_bundle_clear(&st->mg_bun1);
    svs_mps_args_clear(&st->mg_args0);
    svs_mps_args_clear(&st->mg_args_ping[0]);
    svs_mps_args_clear(&st->mg_args_ping[1]);
    for (uint32_t i = 0u; i < SARVS_MAX_BP_CHUNKS; i++) {
        svs_mps_args_clear(&st->mg_bp_chunks[i]);
    }
    for (uint32_t i = 0u; i < BM_SAR_MAX_PGA_ITERS; i++) {
        svs_mps_args_clear(&st->mg_pga_steps[i]);
        st->mg_pga_hfl[i] = nil;
    }
    st->mg_pga_first[0] = nil;
    st->mg_pga_first[1] = nil;
    st->o_in0 = nil; st->o_in1 = nil; st->o_in2 = nil;
    st->o_out0 = nil; st->o_out1 = nil;
    st->mg_in0 = nil; st->mg_in1 = nil; st->mg_in2 = nil;
    st->mg_out0 = nil; st->mg_out1 = nil;
    st->mg_tmp0 = nil; st->mg_tmp1 = nil; st->mg_tmp2 = nil; st->mg_tmp3 = nil;
    st->mg_tmp4 = nil; st->mg_tmp5 = nil; st->mg_tmp6 = nil; st->mg_tmp7 = nil;
    st->mg_tmp8 = nil; st->mg_tmp9 = nil; st->mg_hw0 = nil; st->mg_hw1 = nil;
    st->mg_bp_zero = nil;
    free(st);
}

// --- vDSP 1D split-complex Makhoul DCT-II / IDCT-II helper (zero malloc) ---
static void vdsp_dct2_1d(const float *in, float *out, uint32_t n,
                         FFTSetup setup, uint32_t log2_m,
                         const float *dre, const float *dim,
                         const float *hre, const float *him,
                         float *zr, float *zi, float *tr, float *ti)
{
    const uint32_t m = n >> 1u, mh = m >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        zr[j] = in[4u * j];
        zi[j] = in[4u * j + 2u];
        const uint32_t hi = m - 1u - j;
        zr[hi] = in[4u * j + 3u];
        zi[hi] = in[4u * j + 1u];
    }
    DSPSplitComplex sc = {zr, zi};
    DSPSplitComplex tmp = {tr, ti};
    vDSP_fft_zipt(setup, &sc, 1, &tmp, (vDSP_Length)log2_m, kFFTDirection_Forward);
    out[0u] = zr[0u] + zi[0u];
    out[m] = (zr[0u] - zi[0u]) * (float)SARVS_SQRT1_2;
    {
        const float ar = zr[mh], ai = -zi[mh];
        out[mh] = fmaf(ar, dre[mh], -ai * dim[mh]);
        out[n - mh] = -fmaf(ar, dim[mh], ai * dre[mh]);
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const float ar = zr[k], ai = zi[k];
        const float br = zr[mk], bi = zi[mk];
        const float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi);
        const float or_ = 0.5f * (ai + bi), oi = 0.5f * (br - ar);
        const float wr = fmaf(hre[k], or_, -him[k] * oi);
        const float wi = fmaf(hre[k], oi, him[k] * or_);
        const float vkr = er + wr, vki = ei + wi;
        const float vmr = er - wr, vmi = -(ei - wi);
        out[k] = fmaf(vkr, dre[k], -vki * dim[k]);
        out[n - k] = -fmaf(vkr, dim[k], vki * dre[k]);
        out[mk] = fmaf(vmr, dre[mk], -vmi * dim[mk]);
        out[n - mk] = -fmaf(vmr, dim[mk], vmi * dre[mk]);
    }
}

static void vdsp_idct2_1d(const float *in, float *out, uint32_t n,
                          FFTSetup setup, uint32_t log2_m,
                          const float *dre, const float *dim,
                          const float *hre, const float *him,
                          float *zr, float *zi, float *tr, float *ti)
{
    const uint32_t m = n >> 1u, mh = m >> 1u;
    const float v0 = in[0u], vm = (float)SARVS_SQRT2 * in[m];
    zr[0u] = v0 + vm;
    zi[0u] = v0 - vm;
    {
        const float xr = in[mh], xi = -in[n - mh];
        const float dr = dre[mh], di = -dim[mh];
        zr[mh] = 2.0f * fmaf(xr, dr, -xi * di);
        zi[mh] = -2.0f * fmaf(xr, di, xi * dr);
    }
    for (uint32_t k = 1u; k < mh; k++) {
        const uint32_t mk = m - k;
        const float x1r = in[k], x1i = -in[n - k];
        const float ar = fmaf(x1r, dre[k], x1i * dim[k]);
        const float ai = fmaf(x1r, -dim[k], x1i * dre[k]);
        const float x2r = in[mk], x2i = -in[n - mk];
        const float br = fmaf(x2r, dre[mk], x2i * dim[mk]);
        const float bi = fmaf(x2r, -dim[mk], x2i * dre[mk]);
        const float e2r = ar + br, e2i = ai - bi;
        const float dr_ = ar - br, di_ = ai + bi;
        const float o2r = fmaf(hre[k], dr_, him[k] * di_);
        const float o2i = fmaf(hre[k], di_, -him[k] * dr_);
        zr[k] = e2r - o2i;
        zi[k] = e2i + o2r;
        zr[mk] = e2r + o2i;
        zi[mk] = -e2i + o2r;
    }
    DSPSplitComplex sc = {zr, zi};
    DSPSplitComplex tmp = {tr, ti};
    vDSP_fft_zipt(setup, &sc, 1, &tmp, (vDSP_Length)log2_m, kFFTDirection_Inverse);
    const float inv_n = 1.0f / (float)n;
    for (uint32_t j = 0u; j < mh; j++) {
        out[4u * j] = zr[j] * inv_n;
        out[4u * j + 2u] = zi[j] * inv_n;
        const uint32_t hi = m - 1u - j;
        out[4u * j + 3u] = zr[hi] * inv_n;
        out[4u * j + 1u] = zi[hi] * inv_n;
    }
}

// --- Case 1 CPU baselines: Accelerate vDSP_fft_zipt + vDSP_zvmul ---
static bm_status base_rc_vdsp(sarvs_state *st, int multi)
{
    const uint32_t na = st->rc_p.n_az, nr = st->rc_p.n_range;
    const uint32_t rl = st->rc_p.ref_len, nf = st->n_fft, ol = st->out_len;
    const uint32_t log2_n = st->log2_r;
    const float inv_n = 1.0f / (float)nf;
    // Reference chirp spectrum in b_ws0 (re) / b_ws1 (im)
    float *hr = st->b_ws0, *hi = st->b_ws1;
    for (uint32_t i = 0u; i < rl; i++) {
        const float w = (float)eval_win_f64(st->rc_p.window, i, rl);
        hr[i] = st->b_in1[2u * i] * w;
        hi[i] = st->b_in1[2u * i + 1u] * w;
    }
    if (nf > rl) {
        memset(hr + rl, 0, (size_t)(nf - rl) * sizeof(float));
        memset(hi + rl, 0, (size_t)(nf - rl) * sizeof(float));
    }
    DSPSplitComplex hsc = {hr, hi};
    DSPSplitComplex htmp = {st->thr_f0, st->thr_f1};
    vDSP_fft_zipt(st->fft_r, &hsc, 1, &htmp, (vDSP_Length)log2_n,
                  kFFTDirection_Forward);
    float sc_pos = inv_n, sc_neg = -inv_n;
    vDSP_vsmul(hr, 1, &sc_pos, hr, 1, (vDSP_Length)nf);
    vDSP_vsmul(hi, 1, &sc_neg, hi, 1, (vDSP_Length)nf);

    const uint32_t n_thr = multi ? SARVS_CPU_THREADS : 1u;
    void (^work)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / n_thr);
        const uint32_t hi_a = (uint32_t)(((uint64_t)na * (tid + 1u)) / n_thr);
        float *xr = st->thr_f0 + tid * (size_t)nf;
        float *xi = st->thr_f1 + tid * (size_t)nf;
        float *tr = st->thr_f2 + tid * (size_t)nf;
        float *ti = st->thr_f3 + tid * (size_t)nf;
        DSPSplitComplex xsc = {xr, xi};
        DSPSplitComplex tsc = {tr, ti};
        DSPSplitComplex rsc = {hr, hi};
        for (uint32_t a = lo; a < hi_a; a++) {
            const DSPComplex *in_row =
                (const DSPComplex *)(st->b_in0 + (size_t)a * nr * 2u);
            vDSP_ctoz(in_row, 2, &xsc, 1, (vDSP_Length)nr);
            if (nf > nr) {
                memset(xr + nr, 0, (size_t)(nf - nr) * sizeof(float));
                memset(xi + nr, 0, (size_t)(nf - nr) * sizeof(float));
            }
            vDSP_fft_zipt(st->fft_r, &xsc, 1, &tsc, (vDSP_Length)log2_n,
                          kFFTDirection_Forward);
            vDSP_zvmul(&xsc, 1, &rsc, 1, &xsc, 1, (vDSP_Length)nf, 1);
            vDSP_fft_zipt(st->fft_r, &xsc, 1, &tsc, (vDSP_Length)log2_n,
                          kFFTDirection_Inverse);
            DSPComplex *out_row =
                (DSPComplex *)(st->b_out0 + (size_t)a * ol * 2u);
            vDSP_ztoc(&xsc, 1, out_row, 2, (vDSP_Length)ol);
        }
    };
    if (multi) {
        dispatch_apply(n_thr,
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       work);
    } else {
        work(0u);
    }
    return BM_OK;
}

// --- Case 2 & 3 CPU baselines: Accelerate vForce (vvsqrtf + vvsincosf) & GCD ---
static bm_status base_bp_cpu(sarvs_state *st, int use_vforce)
{
    const bm_sar_backproject_params *p = &st->bp_p;
    const uint32_t ny = p->ny, nx = p->nx, na = p->n_az, nr = p->n_range;
    const float x0 = p->x0, dx_g = p->dx, y0 = p->y0, dy_g = p->dy;
    const float r0 = p->r0, inv_dr = 1.0f / p->dr;
    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    const double alpha = 2.0 * (double)p->f_carrier / cl;
    const float alpha_f = (float)alpha;
    const float r_ref = p->r_ref;
    const float nr_lim = (float)(nr - 1u);

    dispatch_apply(
        SARVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
            float *r_buf = st->thr_f0 + tid * (size_t)nx;
            float *ph_buf = st->thr_f1 + tid * (size_t)nx;
            float *sn_buf = st->thr_f2 + tid * (size_t)nx;
            float *cs_buf = st->thr_f3 + tid * (size_t)nx;
            const int n_i = (int)nx;

            for (uint32_t y = lo; y < hi; y++) {
                const float gy = fmaf((float)y, dy_g, y0);
                const float *dem_row = st->b_in2 + (size_t)y * nx;
                float *out_row = st->b_out0 + (size_t)y * nx * 2u;
                memset(out_row, 0, (size_t)nx * 8u);

                if (use_vforce) {
                    for (uint32_t k = 0u; k < na; k++) {
                        const float px = st->b_in1[3u * k];
                        const float py = st->b_in1[3u * k + 1u];
                        const float pz = st->b_in1[3u * k + 2u];
                        const float dy = py - gy;
                        const float dy2 = dy * dy;
                        for (uint32_t x = 0u; x < nx; x++) {
                            const float dx = px - fmaf((float)x, dx_g, x0);
                            const float dz = pz - dem_row[x];
                            r_buf[x] = fmaf(dx, dx, fmaf(dz, dz, dy2));
                        }
                        vvsqrtf(r_buf, r_buf, &n_i);
                        for (uint32_t x = 0u; x < nx; x++) {
                            const float cyc = alpha_f * (r_buf[x] - r_ref);
                            ph_buf[x] = (float)SARVS_TWO_PI * (cyc - rintf(cyc));
                        }
                        vvsincosf(sn_buf, cs_buf, ph_buf, &n_i);
                        const float *rc_k = st->b_in0 + (size_t)k * nr * 2u;
                        for (uint32_t x = 0u; x < nx; x++) {
                            const float u = (r_buf[x] - r0) * inv_dr;
                            if (u < 0.0f || u > nr_lim) continue;
                            const float fl = floorf(u);
                            const int i0 = (int)fl;
                            const float t = u - fl, t2 = t * t, t3 = t2 * t;
                            const float w0 = -0.5f * t + t2 - 0.5f * t3;
                            const float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;
                            const float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;
                            const float w3 = -0.5f * t2 + 0.5f * t3;
                            float vr = 0.0f, vi = 0.0f;
                            if (i0 >= 1 && i0 + 2 < (int)nr) {
                                const float *q = rc_k + 2u * (uint32_t)(i0 - 1);
                                vr = fmaf(w0, q[0],
                                          fmaf(w1, q[2], fmaf(w2, q[4], w3 * q[6])));
                                vi = fmaf(w0, q[1],
                                          fmaf(w1, q[3], fmaf(w2, q[5], w3 * q[7])));
                            } else {
                                const float ws[4] = {w0, w1, w2, w3};
                                for (int m = -1; m <= 2; m++) {
                                    int idx = i0 + m;
                                    if (idx >= 0 && idx < (int)nr) {
                                        vr = fmaf(ws[m + 1], rc_k[2u * (uint32_t)idx], vr);
                                        vi = fmaf(ws[m + 1], rc_k[2u * (uint32_t)idx + 1u], vi);
                                    }
                                }
                            }
                            const float cs = cs_buf[x], sn = sn_buf[x];
                            out_row[2u * x] = fmaf(vr, cs, fmaf(-vi, sn, out_row[2u * x]));
                            out_row[2u * x + 1u] = fmaf(vr, sn, fmaf(vi, cs, out_row[2u * x + 1u]));
                        }
                    }
                } else {
                    for (uint32_t x = 0u; x < nx; x++) {
                        const float gx = fmaf((float)x, dx_g, x0);
                        const float gz = dem_row[x];
                        float sr = 0.0f, si = 0.0f;
                        for (uint32_t k = 0u; k < na; k++) {
                            const float dx = st->b_in1[3u * k] - gx;
                            const float dy = st->b_in1[3u * k + 1u] - gy;
                            const float dz = st->b_in1[3u * k + 2u] - gz;
                            const float R = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
                            const float u = (R - r0) * inv_dr;
                            if (u < 0.0f || u > nr_lim) continue;
                            const float fl = floorf(u);
                            const int i0 = (int)fl;
                            const float t = u - fl, t2 = t * t, t3 = t2 * t;
                            const float w0 = -0.5f * t + t2 - 0.5f * t3;
                            const float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;
                            const float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;
                            const float w3 = -0.5f * t2 + 0.5f * t3;
                            const float *rc_k = st->b_in0 + (size_t)k * nr * 2u;
                            float vr = 0.0f, vi = 0.0f;
                            if (i0 >= 1 && i0 + 2 < (int)nr) {
                                const float *q = rc_k + 2u * (uint32_t)(i0 - 1);
                                vr = fmaf(w0, q[0],
                                          fmaf(w1, q[2], fmaf(w2, q[4], w3 * q[6])));
                                vi = fmaf(w0, q[1],
                                          fmaf(w1, q[3], fmaf(w2, q[5], w3 * q[7])));
                            } else {
                                const float ws[4] = {w0, w1, w2, w3};
                                for (int m = -1; m <= 2; m++) {
                                    int idx = i0 + m;
                                    if (idx >= 0 && idx < (int)nr) {
                                        vr = fmaf(ws[m + 1], rc_k[2u * (uint32_t)idx], vr);
                                        vi = fmaf(ws[m + 1], rc_k[2u * (uint32_t)idx + 1u], vi);
                                    }
                                }
                            }
                            const float cyc = alpha_f * (R - r_ref);
                            const float ph = (float)SARVS_TWO_PI * (cyc - rintf(cyc));
                            const float cs = cosf(ph), sn = sinf(ph);
                            sr = fmaf(vr, cs, fmaf(-vi, sn, sr));
                            si = fmaf(vr, sn, fmaf(vi, cs, si));
                        }
                        out_row[2u * x] = sr;
                        out_row[2u * x + 1u] = si;
                    }
                }
            }
        });
    return BM_OK;
}

// --- Case 4 CPU baseline: 10-core vDSP 2D FFT + RFM + Stolt + 2D IFFT ---
static bm_status base_ok_vdsp(sarvs_state *st)
{
    const bm_sar_omega_k_params *p = &st->ok_p;
    const uint32_t na = p->n_az, nr = p->n_range, half_r = nr >> 1u;
    const uint32_t l2r = st->log2_r, l2a = st->log2_a;
    float *re = st->b_ws0, *im = st->b_ws1;
    float *tr_re = st->b_ws2, *tr_im = st->b_ws3;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Deinterleave + forward range FFTs
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
        float *t0 = st->thr_f0 + tid * (size_t)(na > nr ? na : nr);
        float *t1 = st->thr_f1 + tid * (size_t)(na > nr ? na : nr);
        DSPSplitComplex tmp = {t0, t1};
        for (uint32_t a = lo; a < hi; a++) {
            DSPSplitComplex rsc = {re + (size_t)a * nr, im + (size_t)a * nr};
            vDSP_ctoz((const DSPComplex *)(st->b_in0 + (size_t)a * nr * 2u), 2,
                      &rsc, 1, (vDSP_Length)nr);
            vDSP_fft_zipt(st->fft_r, &rsc, 1, &tmp, (vDSP_Length)l2r,
                          kFFTDirection_Forward);
        }
    });
    // 2. Transpose [na, nr] -> [nr, na] + forward azimuth FFTs + transpose back
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
        float *t0 = st->thr_f0 + tid * (size_t)(na > nr ? na : nr);
        float *t1 = st->thr_f1 + tid * (size_t)(na > nr ? na : nr);
        DSPSplitComplex tmp = {t0, t1};
        for (uint32_t r = lo; r < hi; r++) {
            float *cr = tr_re + (size_t)r * na;
            float *ci = tr_im + (size_t)r * na;
            for (uint32_t a = 0u; a < na; a++) {
                cr[a] = re[(size_t)a * nr + r];
                ci[a] = im[(size_t)a * nr + r];
            }
            DSPSplitComplex csc = {cr, ci};
            vDSP_fft_zipt(st->fft_a, &csc, 1, &tmp, (vDSP_Length)l2a,
                          kFFTDirection_Forward);
        }
    });
    // 3. Transpose back + RFM + Stolt + inverse range FFT
    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    const double kr0 = 2.0 * SARVS_TWO_PI * (double)p->f_carrier / cl;
    const double dkr = SARVS_TWO_PI / ((double)nr * (double)p->dr);
    const double inv_dkr = 1.0 / dkr;
    const double dkx = SARVS_TWO_PI / ((double)na * (double)p->dx_az);
    const double sq = (double)p->squint_rad;
    const double kxc = kr0 * sin(sq), ky0 = kr0 * cos(sq);
    const double kx_span = (double)na * dkx;
    const double r_ref = (double)p->r0 + 0.5 * (double)nr * (double)p->dr;
    const double r_sh = r_ref - (double)p->r0;
    const double sh_cyc_step = r_sh / ((double)nr * (double)p->dr);

    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
        const size_t stride = (size_t)(na > nr ? na : nr);
        float *t0 = st->thr_f0 + tid * stride;
        float *t1 = st->thr_f1 + tid * stride;
        float *sr = st->thr_f2 + tid * stride;
        float *si = st->thr_f3 + tid * stride;
        DSPSplitComplex tmp = {t0, t1};
        for (uint32_t a = lo; a < hi; a++) {
            float *rr = re + (size_t)a * nr;
            float *ri = im + (size_t)a * nr;
            const double raw_kx = dkx * (double)a;
            const double kx =
                kxc + (raw_kx - kxc) - kx_span * rint((raw_kx - kxc) / kx_span);
            const double kx2 = kx * kx;
            for (uint32_t r = 0u; r < nr; r++) {
                const int qs = (r < half_r) ? (int)r : ((int)r - (int)nr);
                const double dk = dkr * (double)qs;
                const double kr = kr0 + dk;
                const uint32_t q_sh = (r + half_r) & (nr - 1u);
                if (kr <= 0.0 || kr * kr <= kx2) {
                    sr[q_sh] = 0.0f;
                    si[q_sh] = 0.0f;
                } else {
                    const double kz = sqrt(kr * kr - kx2);
                    const double cyc =
                        (r_ref * (kz - kr)) / SARVS_TWO_PI + sh_cyc_step * (double)qs;
                    const double ph = SARVS_TWO_PI * (cyc - rint(cyc));
                    const float cs = (float)cos(ph), sn = (float)sin(ph);
                    const float xr = tr_re[(size_t)r * na + a];
                    const float xi = tr_im[(size_t)r * na + a];
                    sr[q_sh] = fmaf(xr, cs, -xi * sn);
                    si[q_sh] = fmaf(xr, sn, xi * cs);
                }
            }
            for (uint32_t r = 0u; r < nr; r++) {
                const int qs = (r < half_r) ? (int)r : ((int)r - (int)nr);
                const double dk = dkr * (double)qs;
                const double ky = ky0 + dk;
                if (ky <= 0.0) {
                    rr[r] = 0.0f;
                    ri[r] = 0.0f;
                    continue;
                }
                const double kr_s = sqrt(ky * ky + kx2);
                const float u = (float)((kr_s - kr0) * inv_dkr + (double)half_r);
                if (u < 0.0f || u > (float)(nr - 1u)) {
                    rr[r] = 0.0f;
                    ri[r] = 0.0f;
                    continue;
                }
                const float fl = floorf(u);
                const int i0 = (int)fl;
                const float t = u - fl, t2 = t * t, t3 = t2 * t;
                const float ws[4] = {-0.5f * t + t2 - 0.5f * t3,
                                     1.0f - 2.5f * t2 + 1.5f * t3,
                                     0.5f * t + 2.0f * t2 - 1.5f * t3,
                                     -0.5f * t2 + 0.5f * t3};
                float vr = 0.0f, vi = 0.0f;
                for (int m = -1; m <= 2; m++) {
                    int idx = i0 + m;
                    if (idx >= 0 && idx < (int)nr) {
                        vr = fmaf(ws[m + 1], sr[idx], vr);
                        vi = fmaf(ws[m + 1], si[idx], vi);
                    }
                }
                const double cyc = -sh_cyc_step * (double)qs;
                const double ph = SARVS_TWO_PI * (cyc - rint(cyc));
                const float cs = (float)cos(ph), sn = (float)sin(ph);
                rr[r] = fmaf(vr, cs, -vi * sn);
                ri[r] = fmaf(vr, sn, vi * cs);
            }
            DSPSplitComplex rsc = {rr, ri};
            vDSP_fft_zipt(st->fft_r, &rsc, 1, &tmp, (vDSP_Length)l2r,
                          kFFTDirection_Inverse);
        }
    });
    // 4. Inverse azimuth FFT + scale 1/(na*nr) + interleave to b_out0
    const float inv_n = 1.0f / ((float)na * (float)nr);
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
        const size_t stride = (size_t)(na > nr ? na : nr);
        float *t0 = st->thr_f0 + tid * stride;
        float *t1 = st->thr_f1 + tid * stride;
        DSPSplitComplex tmp = {t0, t1};
        for (uint32_t r = lo; r < hi; r++) {
            float *cr = tr_re + (size_t)r * na;
            float *ci = tr_im + (size_t)r * na;
            for (uint32_t a = 0u; a < na; a++) {
                cr[a] = re[(size_t)a * nr + r];
                ci[a] = im[(size_t)a * nr + r];
            }
            DSPSplitComplex csc = {cr, ci};
            vDSP_fft_zipt(st->fft_a, &csc, 1, &tmp, (vDSP_Length)l2a,
                          kFFTDirection_Inverse);
            for (uint32_t a = 0u; a < na; a++) {
                st->b_out0[((size_t)a * nr + r) * 2u] = cr[a] * inv_n;
                st->b_out0[((size_t)a * nr + r) * 2u + 1u] = ci[a] * inv_n;
            }
        }
    });
    return BM_OK;
}

// --- Case 5 CPU baseline: 10-core vDSP Wahl-Eichel PGA ---
static bm_status base_pga_vdsp(sarvs_state *st)
{
    const bm_sar_pga_params *p = &st->pga_p;
    const uint32_t na = p->n_az, nr = p->n_range, half_a = na >> 1u;
    const uint32_t mask = na - 1u, l2a = st->log2_a;
    float *wr = st->b_ws0, *wi = st->b_ws1;
    uint32_t *pk_ix = (uint32_t *)st->b_ws2;
    double *prof_p = (double *)st->b_ws3;
    double *cre_p = (double *)st->b_ws4;
    double *cim_p = (double *)st->b_ws5;
    float *comp_r = st->b_ws6, *comp_i = st->b_ws6 + na;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
        for (uint32_t r = lo; r < hi; r++) {
            float *rr = wr + (size_t)r * na;
            float *ri = wi + (size_t)r * na;
            for (uint32_t a = 0u; a < na; a++) {
                rr[a] = st->b_in0[((size_t)a * nr + r) * 2u];
                ri[a] = st->b_in0[((size_t)a * nr + r) * 2u + 1u];
            }
        }
    });

    const uint32_t init_h = na >> 2u;
    uint32_t min_h = na >> 3u;
    if (min_h > 8u) min_h = 8u;
    if (min_h < 2u) min_h = 2u;
    uint32_t prev_hw = init_h;
    const double m_bar = 0.5 * (double)(na - 1u);
    const double sum_dm2 = (double)na * ((double)na * (double)na - 1.0) / 12.0;
    const float inv_na = 1.0f / (float)na;
    double prof_sum[4096], phi_step[4096];

    for (uint32_t it = 0u; it < p->n_iters; it++) {
        dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
            double *mp = prof_p + tid * (size_t)na;
            memset(mp, 0, (size_t)na * sizeof(double));
            for (uint32_t r = lo; r < hi; r++) {
                const float *rr = wr + (size_t)r * na;
                const float *ri = wi + (size_t)r * na;
                uint32_t ba = 0u;
                float bp = -1.0f;
                for (uint32_t a = 0u; a < na; a++) {
                    const float pv = fmaf(rr[a], rr[a], ri[a] * ri[a]);
                    if (pv > bp) { bp = pv; ba = a; }
                }
                pk_ix[r] = ba;
                for (uint32_t a = 0u; a < na; a++) {
                    const uint32_t sa = (a + ba) & mask;
                    mp[a] += (double)rr[sa] * (double)rr[sa] +
                             (double)ri[sa] * (double)ri[sa];
                }
            }
        });
        for (uint32_t a = 0u; a < na; a++) {
            double s = 0.0;
            for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) {
                s += prof_p[(size_t)t * na + a];
            }
            prof_sum[a] = s;
        }
        const double p_pk = prof_sum[0u];
        double p_fl = 0.0;
        const uint32_t q1 = na >> 2u, q3 = q1 + half_a;
        for (uint32_t a = q1; a < q3; a++) p_fl += prof_sum[a];
        p_fl /= (double)(q3 - q1);
        const double thr = fmax(0.02 * p_pk, 3.0 * p_fl);
        uint32_t h_cap =
            (it == 0u) ? init_h
                       : (prev_hw > min_h ? (uint32_t)((prev_hw * 4u) / 5u)
                                          : min_h);
        if (it > 0u && h_cap == prev_hw && h_cap > min_h) h_cap--;
        if (h_cap < min_h) h_cap = min_h;
        uint32_t h_floor = (it < 31u) ? (init_h >> it) : min_h;
        if (h_floor < min_h) h_floor = min_h;
        uint32_t h_meas = h_floor;
        if (p_pk > 0.0) {
            for (uint32_t d = h_cap; d >= 1u; d--) {
                if (0.5 * (prof_sum[d] + prof_sum[na - d]) > thr) {
                    h_meas = (3u * d + 1u) >> 1u;
                    break;
                }
                if (d == 1u) break;
            }
        }
        uint32_t hw = h_meas < h_floor ? h_floor : h_meas;
        if (hw > h_cap) hw = h_cap;
        if (hw > prev_hw) hw = prev_hw;
        prev_hw = hw;

        dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
            double *cr = cre_p + tid * (size_t)na;
            double *ci = cim_p + tid * (size_t)na;
            memset(cr, 0, (size_t)na * sizeof(double));
            memset(ci, 0, (size_t)na * sizeof(double));
            float *xr = st->thr_f0 + tid * (size_t)na;
            float *xi = st->thr_f1 + tid * (size_t)na;
            float *tr = st->thr_f2 + tid * (size_t)na;
            float *ti = st->thr_f3 + tid * (size_t)na;
            DSPSplitComplex xsc = {xr, xi}, tsc = {tr, ti};
            for (uint32_t r = lo; r < hi; r++) {
                const float *rr = wr + (size_t)r * na;
                const float *ri = wi + (size_t)r * na;
                const uint32_t pk = pk_ix[r];
                for (uint32_t a = 0u; a < na; a++) {
                    const uint32_t dist = (a <= half_a) ? a : (na - a);
                    if (dist <= hw) {
                        const uint32_t sa = (a + pk) & mask;
                        xr[a] = rr[sa];
                        xi[a] = ri[sa];
                    } else {
                        xr[a] = 0.0f;
                        xi[a] = 0.0f;
                    }
                }
                vDSP_fft_zipt(st->fft_a, &xsc, 1, &tsc, (vDSP_Length)l2a,
                              kFFTDirection_Forward);
                for (uint32_t m = 0u; m + 1u < na; m++) {
                    const uint32_t k0 = (m + half_a) & mask;
                    const uint32_t k1 = (m + 1u + half_a) & mask;
                    const double g0r = xr[k0], g0i = xi[k0];
                    const double g1r = xr[k1], g1i = xi[k1];
                    cr[m] += g1r * g0r + g1i * g0i;
                    ci[m] += g1i * g0r - g1r * g0i;
                }
            }
        });

        phi_step[0u] = 0.0;
        for (uint32_t m = 0u; m + 1u < na; m++) {
            double cr = 0.0, ci = 0.0;
            for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) {
                cr += cre_p[(size_t)t * na + m];
                ci += cim_p[(size_t)t * na + m];
            }
            phi_step[m + 1u] =
                phi_step[m] + ((cr == 0.0 && ci == 0.0) ? 0.0 : atan2(ci, cr));
        }
        double mp = 0.0, ns = 0.0;
        for (uint32_t m = 0u; m < na; m++) mp += phi_step[m];
        mp /= (double)na;
        for (uint32_t m = 0u; m < na; m++) ns += ((double)m - m_bar) * (phi_step[m] - mp);
        const double sl = ns / sum_dm2;
        for (uint32_t m = 0u; m < na; m++) {
            const double dp = (phi_step[m] - mp) - sl * ((double)m - m_bar);
            const uint32_t k = (m + half_a) & mask;
            comp_r[k] = (float)cos(-dp) * inv_na;
            comp_i[k] = (float)sin(-dp) * inv_na;
        }
        dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
            float *tr = st->thr_f2 + tid * (size_t)na;
            float *ti = st->thr_f3 + tid * (size_t)na;
            DSPSplitComplex tsc = {tr, ti}, hsc = {comp_r, comp_i};
            for (uint32_t r = lo; r < hi; r++) {
                DSPSplitComplex rsc = {wr + (size_t)r * na, wi + (size_t)r * na};
                vDSP_fft_zipt(st->fft_a, &rsc, 1, &tsc, (vDSP_Length)l2a,
                              kFFTDirection_Forward);
                vDSP_zvmul(&rsc, 1, &hsc, 1, &rsc, 1, (vDSP_Length)na, 1);
                vDSP_fft_zipt(st->fft_a, &rsc, 1, &tsc, (vDSP_Length)l2a,
                              kFFTDirection_Inverse);
            }
        });
    }

    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
        for (uint32_t a = lo; a < hi; a++) {
            float *dst = st->b_out0 + (size_t)a * nr * 2u;
            for (uint32_t r = 0u; r < nr; r++) {
                dst[2u * r] = wr[(size_t)r * na + a];
                dst[2u * r + 1u] = wi[(size_t)r * na + a];
            }
        }
    });
    return BM_OK;
}

// --- Case 6 CPU baseline: 10-core Accelerate vDSP InSAR + Goldstein + DCT WLS-PCG ---
static void vdsp_dct_poisson_2d(sarvs_state *st, const float *rhs, float *dst)
{
    const uint32_t ny = st->insar_p.ny, nx = st->insar_p.nx;
    const size_t stride = (size_t)(nx > ny ? nx : ny);
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        float *zr = st->thr_f0 + tid * stride, *zi = st->thr_f1 + tid * stride;
        float *tr = st->thr_f2 + tid * stride, *ti = st->thr_f3 + tid * stride;
        for (uint32_t y = lo; y < hi; y++) {
            vdsp_dct2_1d(rhs + (size_t)y * nx, dst + (size_t)y * nx, nx,
                         st->fft_dx, st->log2_dx, st->b_dct_re_x,
                         st->b_dct_im_x, st->b_half_re_x, st->b_half_im_x, zr,
                         zi, tr, ti);
        }
    });
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)nx * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)nx * (tid + 1u)) / SARVS_CPU_THREADS);
        float *zr = st->thr_f0 + tid * stride, *zi = st->thr_f1 + tid * stride;
        float *tr = st->thr_f2 + tid * stride, *ti = st->thr_f3 + tid * stride;
        float col[4096], tmp[4096];
        for (uint32_t x = lo; x < hi; x++) {
            for (uint32_t y = 0u; y < ny; y++) col[y] = dst[(size_t)y * nx + x];
            vdsp_dct2_1d(col, tmp, ny, st->fft_dy, st->log2_dy, st->b_dct_re_y,
                         st->b_dct_im_y, st->b_half_re_y, st->b_half_im_y, zr,
                         zi, tr, ti);
            for (uint32_t y = 0u; y < ny; y++) {
                tmp[y] *= st->b_ev_2d[(size_t)y * nx + x];
            }
            vdsp_idct2_1d(tmp, col, ny, st->fft_dy, st->log2_dy, st->b_dct_re_y,
                          st->b_dct_im_y, st->b_half_re_y, st->b_half_im_y, zr,
                          zi, tr, ti);
            for (uint32_t y = 0u; y < ny; y++) dst[(size_t)y * nx + x] = col[y];
        }
    });
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        float *zr = st->thr_f0 + tid * stride, *zi = st->thr_f1 + tid * stride;
        float *tr = st->thr_f2 + tid * stride, *ti = st->thr_f3 + tid * stride;
        float tmp[4096];
        for (uint32_t y = lo; y < hi; y++) {
            vdsp_idct2_1d(dst + (size_t)y * nx, tmp, nx, st->fft_dx,
                          st->log2_dx, st->b_dct_re_x, st->b_dct_im_x,
                          st->b_half_re_x, st->b_half_im_x, zr, zi, tr, ti);
            memcpy(dst + (size_t)y * nx, tmp, (size_t)nx * sizeof(float));
        }
    });
}

static bm_status base_insar_vdsp(sarvs_state *st)
{
    const bm_sar_insar_params *p = &st->insar_p;
    const uint32_t ny = p->ny, nx = p->nx, n_pix = ny * nx;
    const uint32_t ry = p->ml_ry, rx = p->ml_rx, P = p->goldstein_patch;
    const uint32_t half_p = P >> 1u;
    const float alpha = p->goldstein_alpha, wf = p->weight_floor;
    float *interf = st->b_ws0;       // [n_pix, 2]
    float *acc_gold = st->b_ws1;     // [n_pix, 2]
    float *wrap = st->b_ws2;         // [n_pix]
    float *rhs = st->b_ws3;          // [n_pix]
    float *r_v = st->b_ws4;          // [n_pix]
    float *z_v = st->b_ws5;          // [n_pix]
    float *p_v = st->b_ws6;          // [n_pix]
    float *ap_v = st->b_ws6 + n_pix; // [n_pix]
    float *w_v = st->b_ws6 + 2u * n_pix;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Stage 1: Multilook interferogram + coherence
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        for (uint32_t y = lo; y < hi; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double ir = 0.0, ii = 0.0, p1 = 0.0, p2 = 0.0;
                for (int dy = -(int)ry; dy <= (int)ry; dy++) {
                    int yy = (int)y + dy;
                    if (yy < 0) yy = 0;
                    if (yy >= (int)ny) yy = (int)ny - 1;
                    const size_t rb = (size_t)yy * nx;
                    for (int dx = -(int)rx; dx <= (int)rx; dx++) {
                        int xx = (int)x + dx;
                        if (xx < 0) xx = 0;
                        if (xx >= (int)nx) xx = (int)nx - 1;
                        const size_t o = (rb + (size_t)xx) * 2u;
                        const double a1 = st->b_in0[o], b1 = st->b_in0[o + 1u];
                        const double a2 = st->b_in1[o], b2 = st->b_in1[o + 1u];
                        ir += a1 * a2 + b1 * b2;
                        ii += b1 * a2 - a1 * b2;
                        p1 += a1 * a1 + b1 * b1;
                        p2 += a2 * a2 + b2 * b2;
                    }
                }
                const size_t idx = (size_t)y * nx + x;
                interf[2u * idx] = (float)ir;
                interf[2u * idx + 1u] = (float)ii;
                const double den = sqrt(p1 * p2);
                double g = den > 0.0 ? hypot(ir, ii) / den : 0.0;
                if (g > 1.0) g = 1.0;
                st->b_out1[idx] = (float)g;
            }
        }
    });

    // Stage 2: 4-color 50%-overlap Goldstein filter via vDSP 2D FFT
    memset(acc_gold, 0, (size_t)n_pix * 8u);
    const uint32_t npy = (ny - P) / half_p + 1u;
    const uint32_t npx = (nx - P) / half_p + 1u;
    const float inv_p2 = 1.0f / ((float)P * (float)P);
    for (uint32_t cy = 0u; cy < 2u; cy++) {
        for (uint32_t cx = 0u; cx < 2u; cx++) {
            const uint32_t ny_c = (npy > cy) ? ((npy - cy + 1u) >> 1u) : 0u;
            const uint32_t nx_c = (npx > cx) ? ((npx - cx + 1u) >> 1u) : 0u;
            const uint32_t nt = ny_c * nx_c;
            if (nt == 0u) continue;
            dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nt * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)nt * (tid + 1u)) / SARVS_CPU_THREADS);
                float zr[64 * 64], zi[64 * 64], tr[64], ti[64];
                DSPSplitComplex tsc = {tr, ti};
                for (uint32_t ti_idx = lo; ti_idx < hi; ti_idx++) {
                    const uint32_t py = cy + 2u * (ti_idx / nx_c);
                    const uint32_t px = cx + 2u * (ti_idx % nx_c);
                    const uint32_t y0 = py * half_p, x0 = px * half_p;
                    for (uint32_t j = 0u; j < P; j++) {
                        const float hj = st->b_hann_p[j];
                        for (uint32_t i = 0u; i < P; i++) {
                            const float w = hj * st->b_hann_p[i];
                            const size_t o = ((size_t)(y0 + j) * nx + (x0 + i)) * 2u;
                            zr[j * P + i] = interf[o] * w;
                            zi[j * P + i] = interf[o + 1u] * w;
                        }
                    }
                    DSPSplitComplex sc = {zr, zi};
                    vDSP_fft2d_zipt(st->fft_p, &sc, 1, 0, &tsc,
                                    (vDSP_Length)st->log2_p,
                                    (vDSP_Length)st->log2_p,
                                    kFFTDirection_Forward);
                    float mag_t[64 * 64], sm_t[64 * 64];
                    for (uint32_t k = 0u; k < P * P; k++) {
                        mag_t[k] = hypotf(zr[k], zi[k]);
                    }
                    const uint32_t pm = P - 1u;
                    float max_m = 0.0f;
                    for (uint32_t j = 0u; j < P; j++) {
                        const uint32_t jm = (j - 1u) & pm, jp = (j + 1u) & pm;
                        for (uint32_t i = 0u; i < P; i++) {
                            const uint32_t im = (i - 1u) & pm, ip = (i + 1u) & pm;
                            const float s =
                                (mag_t[jm * P + im] + mag_t[jm * P + i] + mag_t[jm * P + ip] +
                                 mag_t[j * P + im] + mag_t[j * P + i] + mag_t[j * P + ip] +
                                 mag_t[jp * P + im] + mag_t[jp * P + i] + mag_t[jp * P + ip]) *
                                (1.0f / 9.0f);
                            sm_t[j * P + i] = s;
                            if (s > max_m) max_m = s;
                        }
                    }
                    if (max_m > 1.0e-30f) {
                        const float inv_m = 1.0f / max_m;
                        for (uint32_t k = 0u; k < P * P; k++) {
                            const float m = sm_t[k] * inv_m;
                            const float g = m > 0.0f ? powf(m, alpha) * inv_p2 : 0.0f;
                            zr[k] *= g;
                            zi[k] *= g;
                        }
                    } else {
                        memset(zr, 0, (size_t)P * P * sizeof(float));
                        memset(zi, 0, (size_t)P * P * sizeof(float));
                    }
                    vDSP_fft2d_zipt(st->fft_p, &sc, 1, 0, &tsc,
                                    (vDSP_Length)st->log2_p,
                                    (vDSP_Length)st->log2_p,
                                    kFFTDirection_Inverse);
                    for (uint32_t j = 0u; j < P; j++) {
                        for (uint32_t i = 0u; i < P; i++) {
                            const size_t o = ((size_t)(y0 + j) * nx + (x0 + i)) * 2u;
                            acc_gold[o] += zr[j * P + i];
                            acc_gold[o + 1u] += zi[j * P + i];
                        }
                    }
                }
            });
        }
    }
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n_pix * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)n_pix * (tid + 1u)) / SARVS_CPU_THREADS);
        for (uint32_t i = lo; i < hi; i++) {
            const float inv_w = st->b_gold_wsum[i];
            const float gr = acc_gold[2u * i] * inv_w;
            const float gi = acc_gold[2u * i + 1u] * inv_w;
            wrap[i] = (gr == 0.0f && gi == 0.0f) ? 0.0f : atan2f(gi, gr);
            const float c = st->b_out1[i];
            const float ww = c * c;
            w_v[i] = ww > wf ? ww : wf;
        }
    });

    // Stage 3: Weighted divergence RHS + DCT-II preconditioner + WLS-PCG
    dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
        const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
        for (uint32_t y = lo; y < hi; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t i = (size_t)y * nx + x;
                const float c = wrap[i], wc = w_v[i];
                float acc = 0.0f;
                if (x + 1u < nx) {
                    const float we = wc < w_v[i + 1u] ? wc : w_v[i + 1u];
                    const float d = c - wrap[i + 1u];
                    acc += we * (d - (float)SARVS_TWO_PI * rintf(d / (float)SARVS_TWO_PI));
                }
                if (x > 0u) {
                    const float we = wc < w_v[i - 1u] ? wc : w_v[i - 1u];
                    const float d = c - wrap[i - 1u];
                    acc += we * (d - (float)SARVS_TWO_PI * rintf(d / (float)SARVS_TWO_PI));
                }
                if (y + 1u < ny) {
                    const float we = wc < w_v[i + nx] ? wc : w_v[i + nx];
                    const float d = c - wrap[i + nx];
                    acc += we * (d - (float)SARVS_TWO_PI * rintf(d / (float)SARVS_TWO_PI));
                }
                if (y > 0u) {
                    const float we = wc < w_v[i - nx] ? wc : w_v[i - nx];
                    const float d = c - wrap[i - nx];
                    acc += we * (d - (float)SARVS_TWO_PI * rintf(d / (float)SARVS_TWO_PI));
                }
                rhs[i] = acc;
            }
        }
    });

    memset(st->b_out0, 0, (size_t)n_pix * sizeof(float));
    memcpy(r_v, rhs, (size_t)n_pix * sizeof(float));
    vdsp_dct_poisson_2d(st, r_v, z_v);
    memcpy(p_v, z_v, (size_t)n_pix * sizeof(float));
    double rz = 0.0;
    for (uint32_t i = 0u; i < n_pix; i++) rz += (double)r_v[i] * (double)z_v[i];

    for (uint32_t it = 0u; it < p->wls_iters; it++) {
        double pap_arr[SARVS_CPU_THREADS];
        double *pap_parts = pap_arr;
        dispatch_apply(SARVS_CPU_THREADS, q, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
            double lp = 0.0;
            for (uint32_t y = lo; y < hi; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    const size_t i = (size_t)y * nx + x;
                    const float c = p_v[i], wc = w_v[i];
                    float acc = 0.0f;
                    if (x + 1u < nx) acc += (wc < w_v[i + 1u] ? wc : w_v[i + 1u]) * (c - p_v[i + 1u]);
                    if (x > 0u) acc += (wc < w_v[i - 1u] ? wc : w_v[i - 1u]) * (c - p_v[i - 1u]);
                    if (y + 1u < ny) acc += (wc < w_v[i + nx] ? wc : w_v[i + nx]) * (c - p_v[i + nx]);
                    if (y > 0u) acc += (wc < w_v[i - nx] ? wc : w_v[i - nx]) * (c - p_v[i - nx]);
                    ap_v[i] = acc;
                    lp += (double)c * (double)acc;
                }
            }
            pap_parts[tid] = lp;
        });
        double pap = 0.0;
        for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) pap += pap_parts[t];
        if (pap <= 1.0e-30) break;
        const float al = (float)(rz / pap);
        const float neg_al = -al;
        vDSP_vsma(p_v, 1, &al, st->b_out0, 1, st->b_out0, 1, (vDSP_Length)n_pix);
        vDSP_vsma(ap_v, 1, &neg_al, r_v, 1, r_v, 1, (vDSP_Length)n_pix);
        if (it + 1u >= p->wls_iters) break;
        vdsp_dct_poisson_2d(st, r_v, z_v);
        double rz_n = 0.0;
        for (uint32_t i = 0u; i < n_pix; i++) rz_n += (double)r_v[i] * (double)z_v[i];
        const float bt = rz > 1.0e-30 ? (float)(rz_n / rz) : 0.0f;
        vDSP_vsma(p_v, 1, &bt, z_v, 1, p_v, 1, (vDSP_Length)n_pix);
        rz = rz_n;
    }
    double mu = 0.0;
    for (uint32_t i = 0u; i < n_pix; i++) mu += (double)st->b_out0[i];
    const float neg_mu = -(float)(mu / (double)n_pix);
    vDSP_vsadd(st->b_out0, 1, &neg_mu, st->b_out0, 1, (vDSP_Length)n_pix);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

static int build_mpsg_rc(sarvs_state *st)
{
    const uint32_t na = st->rc_p.n_az, nr = st->rc_p.n_range;
    const uint32_t rl = st->rc_p.ref_len, nf = st->n_fft, ol = st->out_len;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *raw_sh = @[@(na), @(nr)];
    NSArray<NSNumber *> *ref_sh = @[@(rl)];
    MPSGraphTensor *raw_t = [g placeholderWithShape:raw_sh
                                           dataType:MPSDataTypeComplexFloat32
                                               name:@"raw"];
    MPSGraphTensor *ref_t = [g placeholderWithShape:ref_sh
                                           dataType:MPSDataTypeComplexFloat32
                                               name:@"ref"];

    // Windowed reference chirp -> FFT -> conjugate
    float *win_v = (float *)malloc((size_t)rl * sizeof(float));
    if (!win_v) return 0;
    for (uint32_t i = 0u; i < rl; i++) {
        win_v[i] = (float)eval_win_f64(st->rc_p.window, i, rl);
    }
    MPSGraphTensor *win_c = svs_const_f32(g, win_v, ref_sh);
    free(win_v);
    MPSGraphTensor *rw_r =
        [g multiplicationWithPrimaryTensor:[g realPartOfTensor:ref_t name:nil]
                           secondaryTensor:win_c
                                      name:nil];
    MPSGraphTensor *rw_i =
        [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:ref_t name:nil]
                           secondaryTensor:win_c
                                      name:nil];
    if (nf > rl) {
        rw_r = [g padTensor:rw_r
            withPaddingMode:MPSGraphPaddingModeZero
                leftPadding:@[@0]
               rightPadding:@[@(nf - rl)]
              constantValue:0.0
                       name:nil];
        rw_i = [g padTensor:rw_i
            withPaddingMode:MPSGraphPaddingModeZero
                leftPadding:@[@0]
               rightPadding:@[@(nf - rl)]
              constantValue:0.0
                       name:nil];
    }
    MPSGraphTensor *ref_pad =
        [g complexTensorWithRealTensor:rw_r imaginaryTensor:rw_i name:nil];

    MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
    fd_fwd.inverse = NO;
    fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
    fd_inv.inverse = YES;
    fd_inv.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *H = [g fastFourierTransformWithTensor:ref_pad
                                                     axes:@[@0]
                                               descriptor:fd_fwd
                                                     name:nil];
    MPSGraphTensor *H_conj = [g
        complexTensorWithRealTensor:[g realPartOfTensor:H name:nil]
                    imaginaryTensor:[g negativeWithTensor:[g imaginaryPartOfTensor:H
                                                                              name:nil]
                                                     name:nil]
                               name:nil];
    H_conj = [g reshapeTensor:H_conj withShape:@[@1, @(nf)] name:nil];

    MPSGraphTensor *x_in = raw_t;
    if (nf > nr) {
        MPSGraphTensor *xr = [g padTensor:[g realPartOfTensor:raw_t name:nil]
                          withPaddingMode:MPSGraphPaddingModeZero
                              leftPadding:@[@0, @0]
                             rightPadding:@[@0, @(nf - nr)]
                            constantValue:0.0
                                     name:nil];
        MPSGraphTensor *xi = [g padTensor:[g imaginaryPartOfTensor:raw_t name:nil]
                          withPaddingMode:MPSGraphPaddingModeZero
                              leftPadding:@[@0, @0]
                             rightPadding:@[@0, @(nf - nr)]
                            constantValue:0.0
                                     name:nil];
        x_in = [g complexTensorWithRealTensor:xr imaginaryTensor:xi name:nil];
    }
    MPSGraphTensor *X = [g fastFourierTransformWithTensor:x_in
                                                     axes:@[@1]
                                               descriptor:fd_fwd
                                                     name:nil];
    MPSGraphTensor *Y = [g multiplicationWithPrimaryTensor:X
                                           secondaryTensor:H_conj
                                                      name:nil];
    MPSGraphTensor *y = [g fastFourierTransformWithTensor:Y
                                                     axes:@[@1]
                                               descriptor:fd_inv
                                                     name:nil];
    if (ol < nf) {
        y = [g sliceTensor:y dimension:1 start:0 length:(NSInteger)ol name:nil];
    }

    NSArray<MPSGraphTensor *> *feeds = @[raw_t, ref_t];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:raw_sh
                                         dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:ref_sh
                                         dataType:MPSDataTypeComplexFloat32],
    ];
    if (!svs_bundle_compile(&st->mg_bun0, g, feeds, ftypes, @[y])) return 0;

    MPSGraphTensorData *d_raw =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0
                                                shape:raw_sh
                                             dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_ref =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1
                                                shape:ref_sh
                                             dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0
                                                shape:@[@(na), @(ol)]
                                             dataType:MPSDataTypeComplexFloat32];
    svs_build_args(&st->mg_bun0, @[d_raw, d_ref], @[d_out], &st->mg_args0);
    return 1;
}

static int build_mpsg_bp(sarvs_state *st)
{
    const bm_sar_backproject_params *p = &st->bp_p;
    const uint32_t ny = p->ny, nx = p->nx, na = p->n_az, nr = p->n_range;
    const uint32_t n_pix = ny * nx;
    // Choose chunk size Bk dividing na cleanly with peak chunk working set <= 32 MiB
    uint32_t bk = 32u;
    while (bk > 4u && (uint64_t)bk * n_pix * 4ull > (32ull << 20)) bk >>= 1u;
    while (bk > 1u && (na % bk) != 0u) bk >>= 1u;
    const uint32_t n_chunks = na / bk;
    if (n_chunks > SARVS_MAX_BP_CHUNKS) return 0;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *rc_sh = @[@(bk), @(nr), @2];
    NSArray<NSNumber *> *pos_sh = @[@(bk), @3];
    NSArray<NSNumber *> *dem_sh = @[@(ny), @(nx)];
    NSArray<NSNumber *> *acc_sh = @[@(ny), @(nx), @2];

    MPSGraphTensor *rc_t =
        [g placeholderWithShape:rc_sh dataType:MPSDataTypeFloat32 name:@"rc"];
    MPSGraphTensor *pos_t =
        [g placeholderWithShape:pos_sh dataType:MPSDataTypeFloat32 name:@"pos"];
    MPSGraphTensor *dem_t =
        [g placeholderWithShape:dem_sh dataType:MPSDataTypeFloat32 name:@"dem"];
    MPSGraphTensor *acc_t =
        [g placeholderWithShape:acc_sh dataType:MPSDataTypeFloat32 name:@"acc"];

    float *gx_v = (float *)malloc((size_t)nx * sizeof(float));
    float *gy_v = (float *)malloc((size_t)ny * sizeof(float));
    if (!gx_v || !gy_v) { free(gx_v); free(gy_v); return 0; }
    for (uint32_t x = 0u; x < nx; x++) gx_v[x] = fmaf((float)x, p->dx, p->x0);
    for (uint32_t y = 0u; y < ny; y++) gy_v[y] = fmaf((float)y, p->dy, p->y0);
    MPSGraphTensor *gx_c = svs_const_f32(g, gx_v, @[@1, @1, @(nx)]);
    MPSGraphTensor *gy_c = svs_const_f32(g, gy_v, @[@1, @(ny), @1]);
    free(gx_v);
    free(gy_v);

    MPSGraphTensor *px = [g sliceTensor:pos_t dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *py = [g sliceTensor:pos_t dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *pz = [g sliceTensor:pos_t dimension:1 start:2 length:1 name:nil];
    px = [g reshapeTensor:px withShape:@[@(bk), @1, @1] name:nil];
    py = [g reshapeTensor:py withShape:@[@(bk), @1, @1] name:nil];
    pz = [g reshapeTensor:pz withShape:@[@(bk), @1, @1] name:nil];
    MPSGraphTensor *gz = [g reshapeTensor:dem_t withShape:@[@1, @(ny), @(nx)] name:nil];

    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:px secondaryTensor:gx_c name:nil];
    MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:py secondaryTensor:gy_c name:nil];
    MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:pz secondaryTensor:gz name:nil];
    MPSGraphTensor *d2 = [g additionWithPrimaryTensor:
                             [g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                                          secondaryTensor:[g squareWithTensor:dy name:nil]
                                                     name:nil]
                                      secondaryTensor:[g squareWithTensor:dz name:nil]
                                                 name:nil];
    MPSGraphTensor *R = [g squareRootWithTensor:d2 name:nil];

    MPSGraphTensor *c_r0 = [g constantWithScalar:p->r0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_idr = [g constantWithScalar:(1.0 / (double)p->dr) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_maxu = [g constantWithScalar:(double)(nr - 1u) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:
                            [g subtractionWithPrimaryTensor:R secondaryTensor:c_r0 name:nil]
                                           secondaryTensor:c_idr
                                                      name:nil];
    MPSGraphTensor *in_b = [g logicalANDWithPrimaryTensor:
                               [g greaterThanOrEqualToWithPrimaryTensor:u secondaryTensor:c_zero name:nil]
                                          secondaryTensor:
                               [g lessThanOrEqualToWithPrimaryTensor:u secondaryTensor:c_maxu name:nil]
                                                     name:nil];
    MPSGraphTensor *u_c = [g clampWithTensor:u minValueTensor:c_zero maxValueTensor:c_maxu name:nil];
    MPSGraphTensor *fl = [g floorWithTensor:u_c name:nil];
    MPSGraphTensor *t = [g subtractionWithPrimaryTensor:u_c secondaryTensor:fl name:nil];
    MPSGraphTensor *t2 = [g squareWithTensor:t name:nil];
    MPSGraphTensor *t3 = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:t name:nil];

    MPSGraphTensor *c_m05 = [g constantWithScalar:-0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_15 = [g constantWithScalar:1.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m25 = [g constantWithScalar:-2.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *w0 = [g additionWithPrimaryTensor:
                             [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m05 secondaryTensor:t name:nil]
                                          secondaryTensor:t2 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_m05 secondaryTensor:t3 name:nil]
                                                 name:nil];
    MPSGraphTensor *w1 = [g additionWithPrimaryTensor:
                             [g additionWithPrimaryTensor:c_1
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_m25 secondaryTensor:t2 name:nil]
                                                     name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_15 secondaryTensor:t3 name:nil]
                                                 name:nil];
    MPSGraphTensor *w2 = [g subtractionWithPrimaryTensor:
                             [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_05 secondaryTensor:t name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t2 name:nil]
                                                     name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_15 secondaryTensor:t3 name:nil]
                                                    name:nil];
    MPSGraphTensor *w3 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_m05 secondaryTensor:t2 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c_05 secondaryTensor:t3 name:nil]
                                                 name:nil];
    MPSGraphTensor *ws[4] = {w0, w1, w2, w3};

    MPSGraphTensor *i0 = [g castTensor:fl toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *i_min = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *i_max = [g constantWithScalar:(int32_t)(nr - 1u) dataType:MPSDataTypeInt32];
    MPSGraphTensor *v_acc = nil;
    for (int m = -1; m <= 2; m++) {
        MPSGraphTensor *off = [g constantWithScalar:m dataType:MPSDataTypeInt32];
        MPSGraphTensor *im = [g additionWithPrimaryTensor:i0 secondaryTensor:off name:nil];
        MPSGraphTensor *vm = [g logicalANDWithPrimaryTensor:
                                 [g greaterThanOrEqualToWithPrimaryTensor:im secondaryTensor:i_min name:nil]
                                            secondaryTensor:
                                 [g lessThanOrEqualToWithPrimaryTensor:im secondaryTensor:i_max name:nil]
                                                       name:nil];
        MPSGraphTensor *ic = [g clampWithTensor:im minValueTensor:i_min maxValueTensor:i_max name:nil];
        MPSGraphTensor *iflat = [g reshapeTensor:ic withShape:@[@(bk), @(n_pix)] name:nil];
        MPSGraphTensor *gath = [g gatherWithUpdatesTensor:rc_t
                                            indicesTensor:iflat
                                                     axis:1
                                          batchDimensions:1
                                                     name:nil];
        gath = [g reshapeTensor:gath withShape:@[@(bk), @(ny), @(nx), @2] name:nil];
        MPSGraphTensor *wm = [g selectWithPredicateTensor:vm
                                      truePredicateTensor:ws[m + 1]
                                     falsePredicateTensor:c_zero
                                                     name:nil];
        wm = [g reshapeTensor:wm withShape:@[@(bk), @(ny), @(nx), @1] name:nil];
        MPSGraphTensor *term = [g multiplicationWithPrimaryTensor:gath secondaryTensor:wm name:nil];
        v_acc = (v_acc == nil) ? term
                               : [g additionWithPrimaryTensor:v_acc secondaryTensor:term name:nil];
    }

    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    const double alpha = 2.0 * (double)p->f_carrier / cl;
    MPSGraphTensor *c_al = [g constantWithScalar:alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_rr = [g constantWithScalar:p->r_ref dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2pi = [g constantWithScalar:SARVS_TWO_PI dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cyc = [g multiplicationWithPrimaryTensor:c_al
                                             secondaryTensor:[g subtractionWithPrimaryTensor:R secondaryTensor:c_rr name:nil]
                                                        name:nil];
    MPSGraphTensor *frac = [g subtractionWithPrimaryTensor:cyc
                                           secondaryTensor:[g roundWithTensor:cyc name:nil]
                                                      name:nil];
    MPSGraphTensor *ph = [g multiplicationWithPrimaryTensor:c_2pi secondaryTensor:frac name:nil];
    MPSGraphTensor *cs = [g cosWithTensor:ph name:nil];
    MPSGraphTensor *sn = [g sinWithTensor:ph name:nil];
    MPSGraphTensor *in_f = [g castTensor:in_b toType:MPSDataTypeFloat32 name:nil];
    cs = [g multiplicationWithPrimaryTensor:cs secondaryTensor:in_f name:nil];
    sn = [g multiplicationWithPrimaryTensor:sn secondaryTensor:in_f name:nil];

    MPSGraphTensor *vr = [g reshapeTensor:[g sliceTensor:v_acc dimension:3 start:0 length:1 name:nil]
                                withShape:@[@(bk), @(ny), @(nx)] name:nil];
    MPSGraphTensor *vi = [g reshapeTensor:[g sliceTensor:v_acc dimension:3 start:1 length:1 name:nil]
                                withShape:@[@(bk), @(ny), @(nx)] name:nil];
    MPSGraphTensor *rr = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vr secondaryTensor:cs name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:sn name:nil]
                                                    name:nil];
    MPSGraphTensor *ri = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vr secondaryTensor:sn name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:vi secondaryTensor:cs name:nil]
                                                 name:nil];
    MPSGraphTensor *sr = [g reductionSumWithTensor:rr axis:0 name:nil];
    MPSGraphTensor *si = [g reductionSumWithTensor:ri axis:0 name:nil];
    sr = [g reshapeTensor:sr withShape:@[@(ny), @(nx), @1] name:nil];
    si = [g reshapeTensor:si withShape:@[@(ny), @(nx), @1] name:nil];
    MPSGraphTensor *delta = [g concatTensors:@[sr, si] dimension:2 name:nil];
    MPSGraphTensor *out_t = [g additionWithPrimaryTensor:acc_t secondaryTensor:delta name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[rc_t, pos_t, dem_t, acc_t];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:rc_sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:pos_sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:dem_sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:acc_sh dataType:MPSDataTypeFloat32],
    ];
    if (!svs_bundle_compile(&st->mg_bun0, g, feeds, ftypes, @[out_t])) return 0;

    st->mg_bp_zero = alloc_shared((size_t)n_pix * 8u);
    st->mg_tmp0 = alloc_shared((size_t)n_pix * 8u);
    if (!st->mg_bp_zero || !st->mg_tmp0) return 0;
    memset(st->mg_bp_zero.contents, 0, (size_t)n_pix * 8u);

    MPSGraphTensorData *d_dem =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:dem_sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_zero =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_bp_zero shape:acc_sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:acc_sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_tmp =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp0 shape:acc_sh dataType:MPSDataTypeFloat32];

    // Ensure final chunk always lands in mg_out0!
    // Allocate compact per-chunk MTLBuffers (exact same total bytes as 1 copy of rc+pos!)
    st->mg_n_bp_chunks = n_chunks;
    for (uint32_t c = 0u; c < n_chunks; c++) {
        id<MTLBuffer> b_rc = alloc_shared((size_t)bk * nr * 8u);
        id<MTLBuffer> b_pos = alloc_shared((size_t)bk * 12u);
        if (!b_rc || !b_pos) return 0;
        memcpy(b_rc.contents, st->b_in0 + (size_t)(c * bk) * nr * 2u, (size_t)bk * nr * 8u);
        memcpy(b_pos.contents, st->b_in1 + (size_t)(c * bk) * 3u, (size_t)bk * 12u);
        MPSGraphTensorData *d_rc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_rc shape:rc_sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *d_pos =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_pos shape:pos_sh dataType:MPSDataTypeFloat32];
        // Parity so chunk (n_chunks - 1) writes to d_out!
        const int last_even = ((n_chunks - 1u) & 1u) == 0u;
        MPSGraphTensorData *dst_acc =
            (((c & 1u) == 0u) == last_even) ? d_out : d_tmp;
        MPSGraphTensorData *src_acc =
            (c == 0u) ? d_zero : (dst_acc == d_out ? d_tmp : d_out);
        svs_build_args(&st->mg_bun0, @[d_rc, d_pos, d_dem, src_acc], @[dst_acc],
                       &st->mg_bp_chunks[c]);
    }
    return 1;
}

static int build_mpsg_ok(sarvs_state *st)
{
    const bm_sar_omega_k_params *p = &st->ok_p;
    const uint32_t na = p->n_az, nr = p->n_range, half_r = nr >> 1u;
    const size_t n = (size_t)na * nr;
    // Precompute geometry-only RFM phasor, Stolt gather indices & Catmull-Rom weights,
    // and origin-shift-back phasor so MPSGraph runs at peak possible speed!
    float *rfm_re = (float *)calloc(n, sizeof(float));
    float *rfm_im = (float *)calloc(n, sizeof(float));
    float *shb_re = (float *)calloc(n, sizeof(float));
    float *shb_im = (float *)calloc(n, sizeof(float));
    int32_t *idx_t[4];
    float *wt_t[4];
    for (int m = 0; m < 4; m++) {
        idx_t[m] = (int32_t *)calloc(n, sizeof(int32_t));
        wt_t[m] = (float *)calloc(n, sizeof(float));
    }
    int32_t *sh_idx = (int32_t *)malloc((size_t)nr * sizeof(int32_t));
    if (!rfm_re || !rfm_im || !shb_re || !shb_im || !sh_idx ||
        !idx_t[0] || !idx_t[1] || !idx_t[2] || !idx_t[3] ||
        !wt_t[0] || !wt_t[1] || !wt_t[2] || !wt_t[3]) {
        free(rfm_re); free(rfm_im); free(shb_re); free(shb_im); free(sh_idx);
        for (int m = 0; m < 4; m++) { free(idx_t[m]); free(wt_t[m]); }
        return 0;
    }
    for (uint32_t q = 0u; q < nr; q++) {
        // row_sh[q] comes from row[(q + half_r) % nr]
        sh_idx[q] = (int32_t)((q + half_r) & (nr - 1u));
    }
    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    const double kr0 = 2.0 * SARVS_TWO_PI * (double)p->f_carrier / cl;
    const double dkr = SARVS_TWO_PI / ((double)nr * (double)p->dr);
    const double inv_dkr = 1.0 / dkr;
    const double dkx = SARVS_TWO_PI / ((double)na * (double)p->dx_az);
    const double sq = (double)p->squint_rad;
    const double kxc = kr0 * sin(sq), ky0 = kr0 * cos(sq);
    const double kx_span = (double)na * dkx;
    const double r_ref = (double)p->r0 + 0.5 * (double)nr * (double)p->dr;
    const double sh_step = (r_ref - (double)p->r0) / ((double)nr * (double)p->dr);

    for (uint32_t a = 0u; a < na; a++) {
        const double raw_kx = dkx * (double)a;
        const double kx =
            kxc + (raw_kx - kxc) - kx_span * rint((raw_kx - kxc) / kx_span);
        const double kx2 = kx * kx;
        for (uint32_t q = 0u; q < nr; q++) {
            const size_t o = (size_t)a * nr + q;
            const int qs = (q < half_r) ? (int)q : ((int)q - (int)nr);
            const double dk = dkr * (double)qs;
            const double kr = kr0 + dk;
            if (kr > 0.0 && kr * kr > kx2) {
                const double kz = sqrt(kr * kr - kx2);
                const double cyc =
                    (r_ref * (kz - kr)) / SARVS_TWO_PI + sh_step * (double)qs;
                const double ph = SARVS_TWO_PI * (cyc - rint(cyc));
                rfm_re[o] = (float)cos(ph);
                rfm_im[o] = (float)sin(ph);
            }
            const double ky = ky0 + dk;
            if (ky > 0.0) {
                const double kr_s = sqrt(ky * ky + kx2);
                const double u = (kr_s - kr0) * inv_dkr + (double)half_r;
                if (u >= 0.0 && u <= (double)(nr - 1u)) {
                    const double fl = floor(u);
                    const int i0 = (int)fl;
                    const double t = u - fl, t2 = t * t, t3 = t2 * t;
                    const double ws[4] = {-0.5 * t + t2 - 0.5 * t3,
                                          1.0 - 2.5 * t2 + 1.5 * t3,
                                          0.5 * t + 2.0 * t2 - 1.5 * t3,
                                          -0.5 * t2 + 0.5 * t3};
                    for (int m = -1; m <= 2; m++) {
                        int idx = i0 + m;
                        if (idx >= 0 && idx < (int)nr) {
                            idx_t[m + 1][o] = idx;
                            wt_t[m + 1][o] = (float)ws[m + 1];
                        } else {
                            idx_t[m + 1][o] = 0;
                            wt_t[m + 1][o] = 0.0f;
                        }
                    }
                    const double cycb = -sh_step * (double)qs;
                    const double phb = SARVS_TWO_PI * (cycb - rint(cycb));
                    shb_re[o] = (float)cos(phb);
                    shb_im[o] = (float)sin(phb);
                }
            }
        }
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(na), @(nr)];
    MPSGraphTensor *in_t =
        [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"in"];
    MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
    fd_fwd.inverse = NO;
    fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
    fd_inv.inverse = YES;
    fd_inv.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *spec = [g fastFourierTransformWithTensor:in_t
                                                        axes:@[@0, @1]
                                                  descriptor:fd_fwd
                                                        name:nil];
    MPSGraphTensor *rfm_c = [g complexTensorWithRealTensor:svs_const_f32(g, rfm_re, sh)
                                           imaginaryTensor:svs_const_f32(g, rfm_im, sh)
                                                      name:nil];
    MPSGraphTensor *s_rfm = [g multiplicationWithPrimaryTensor:spec
                                               secondaryTensor:rfm_c
                                                          name:nil];
    // FFTSHIFT along range axis 1
    MPSGraphTensor *sh_c = svs_const_i32(g, sh_idx, @[@(nr)]);
    MPSGraphTensor *sr_sh =
        [g gatherWithUpdatesTensor:[g realPartOfTensor:s_rfm name:nil]
                     indicesTensor:sh_c axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *si_sh =
        [g gatherWithUpdatesTensor:[g imaginaryPartOfTensor:s_rfm name:nil]
                     indicesTensor:sh_c axis:1 batchDimensions:0 name:nil];
    // 4-tap Catmull-Rom Stolt interpolation
    MPSGraphTensor *vr = nil, *vi = nil;
    for (int m = 0; m < 4; m++) {
        MPSGraphTensor *im_c = svs_const_i32(g, idx_t[m], sh);
        MPSGraphTensor *wm_c = svs_const_f32(g, wt_t[m], sh);
        MPSGraphTensor *gr = [g gatherWithUpdatesTensor:sr_sh indicesTensor:im_c
                                                   axis:1 batchDimensions:1 name:nil];
        MPSGraphTensor *gi = [g gatherWithUpdatesTensor:si_sh indicesTensor:im_c
                                                   axis:1 batchDimensions:1 name:nil];
        MPSGraphTensor *tr = [g multiplicationWithPrimaryTensor:gr secondaryTensor:wm_c name:nil];
        MPSGraphTensor *ti = [g multiplicationWithPrimaryTensor:gi secondaryTensor:wm_c name:nil];
        vr = (vr == nil) ? tr : [g additionWithPrimaryTensor:vr secondaryTensor:tr name:nil];
        vi = (vi == nil) ? ti : [g additionWithPrimaryTensor:vi secondaryTensor:ti name:nil];
    }
    MPSGraphTensor *stolt_c = [g complexTensorWithRealTensor:vr imaginaryTensor:vi name:nil];
    MPSGraphTensor *shb_c = [g complexTensorWithRealTensor:svs_const_f32(g, shb_re, sh)
                                           imaginaryTensor:svs_const_f32(g, shb_im, sh)
                                                      name:nil];
    MPSGraphTensor *migr = [g multiplicationWithPrimaryTensor:stolt_c
                                              secondaryTensor:shb_c
                                                         name:nil];
    MPSGraphTensor *out_t = [g fastFourierTransformWithTensor:migr
                                                         axes:@[@0, @1]
                                                   descriptor:fd_inv
                                                         name:nil];

    free(rfm_re); free(rfm_im); free(shb_re); free(shb_im); free(sh_idx);
    for (int m = 0; m < 4; m++) { free(idx_t[m]); free(wt_t[m]); }

    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeComplexFloat32],
    ];
    if (!svs_bundle_compile(&st->mg_bun0, g, @[in_t], ftypes, @[out_t])) return 0;

    MPSGraphTensorData *d_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];
    svs_build_args(&st->mg_bun0, @[d_in], @[d_out], &st->mg_args0);
    return 1;
}

static int build_mpsg_pga(sarvs_state *st)
{
    const bm_sar_pga_params *p = &st->pga_p;
    const uint32_t na = p->n_az, nr = p->n_range, half_a = na >> 1u;
    const uint32_t init_h = na >> 2u;
    uint32_t min_h = na >> 3u;
    if (min_h > 8u) min_h = 8u;
    if (min_h < 2u) min_h = 2u;

    MPSGraph *g = [[MPSGraph alloc] init];
    NSArray<NSNumber *> *sh = @[@(na), @(nr)];
    MPSGraphTensor *slc_t =
        [g placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"slc"];
    MPSGraphTensor *prev_hw_t =
        [g placeholderWithShape:@[@1] dataType:MPSDataTypeInt32 name:@"prev_hw"];
    MPSGraphTensor *h_fl_t =
        [g placeholderWithShape:@[@1] dataType:MPSDataTypeInt32 name:@"h_floor"];
    MPSGraphTensor *is_first_t =
        [g placeholderWithShape:@[@1] dataType:MPSDataTypeInt32 name:@"is_first"];

    // 1. Strongest target per range bin + circular shift to zero-Doppler
    MPSGraphTensor *re = [g realPartOfTensor:slc_t name:nil];
    MPSGraphTensor *im = [g imaginaryPartOfTensor:slc_t name:nil];
    MPSGraphTensor *mag2 = [g additionWithPrimaryTensor:[g squareWithTensor:re name:nil]
                                        secondaryTensor:[g squareWithTensor:im name:nil]
                                                   name:nil];
    MPSGraphTensor *pk = [g castTensor:[g reductionArgMaximumWithTensor:mag2 axis:0 name:nil]
                                toType:MPSDataTypeInt32
                                  name:nil]; // [1, nr]
    int32_t *ar_a = (int32_t *)malloc((size_t)na * sizeof(int32_t));
    int32_t *dist_v = (int32_t *)malloc((size_t)na * sizeof(int32_t));
    int32_t *rev_d = (int32_t *)malloc((size_t)na * sizeof(int32_t));
    int32_t *sh_m = (int32_t *)malloc((size_t)na * sizeof(int32_t));
    float *dm_v = (float *)malloc((size_t)na * sizeof(float));
    if (!ar_a || !dist_v || !rev_d || !sh_m || !dm_v) {
        free(ar_a); free(dist_v); free(rev_d); free(sh_m); free(dm_v);
        return 0;
    }
    const double m_bar = 0.5 * (double)(na - 1u);
    for (uint32_t a = 0u; a < na; a++) {
        ar_a[a] = (int32_t)a;
        dist_v[a] = (int32_t)((a <= half_a) ? a : (na - a));
        rev_d[a] = (int32_t)((na - a) & (na - 1u));
        sh_m[a] = (int32_t)((a + half_a) & (na - 1u));
        dm_v[a] = (float)((double)a - m_bar);
    }
    MPSGraphTensor *ar_c = svs_const_i32(g, ar_a, @[@(na), @1]);
    MPSGraphTensor *dist_c = svs_const_i32(g, dist_v, @[@(na), @1]);
    MPSGraphTensor *rev_c = svs_const_i32(g, rev_d, @[@(na)]);
    MPSGraphTensor *shm_c = svs_const_i32(g, sh_m, @[@(na)]);
    MPSGraphTensor *dm_c = svs_const_f32(g, dm_v, @[@(na)]);
    free(ar_a); free(dist_v); free(rev_d); free(sh_m); free(dm_v);

    MPSGraphTensor *mask_c = [g constantWithScalar:(int32_t)(na - 1u) dataType:MPSDataTypeInt32];
    MPSGraphTensor *sidx = [g bitwiseANDWithPrimaryTensor:
                               [g additionWithPrimaryTensor:ar_c secondaryTensor:pk name:nil]
                                          secondaryTensor:mask_c
                                                     name:nil]; // [na, nr]
    // Transpose [na, nr] -> [nr, na] for batchDimensions:1 gather along axis 1
    MPSGraphTensor *re_T = [g transposeTensor:re dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *im_T = [g transposeTensor:im dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *sidx_T = [g transposeTensor:sidx dimension:0 withDimension:1 name:nil];
    MPSGraphTensor *sr_T = [g gatherWithUpdatesTensor:re_T indicesTensor:sidx_T
                                                 axis:1 batchDimensions:1 name:nil];
    MPSGraphTensor *si_T = [g gatherWithUpdatesTensor:im_T indicesTensor:sidx_T
                                                 axis:1 batchDimensions:1 name:nil];
    MPSGraphTensor *sm2_T = [g additionWithPrimaryTensor:[g squareWithTensor:sr_T name:nil]
                                         secondaryTensor:[g squareWithTensor:si_T name:nil]
                                                    name:nil];
    MPSGraphTensor *prof = [g reshapeTensor:[g reductionSumWithTensor:sm2_T axis:0 name:nil]
                                  withShape:@[@(na)] name:nil];

    // 2. Adaptive half-window matching cpu_sar.c / gpu_sar.m
    MPSGraphTensor *p_pk = [g sliceTensor:prof dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *p_fl_sl = [g sliceTensor:prof dimension:0 start:(NSInteger)(na >> 2u)
                                      length:(NSInteger)half_a name:nil];
    MPSGraphTensor *p_fl = [g meanOfTensor:p_fl_sl axes:@[@0] name:nil];
    MPSGraphTensor *thr = [g maximumWithPrimaryTensor:
                              [g multiplicationWithPrimaryTensor:p_pk
                                                 secondaryTensor:[g constantWithScalar:0.02 dataType:MPSDataTypeFloat32]
                                                            name:nil]
                                      secondaryTensor:
                              [g multiplicationWithPrimaryTensor:p_fl
                                                 secondaryTensor:[g constantWithScalar:3.0 dataType:MPSDataTypeFloat32]
                                                            name:nil]
                                                 name:nil];
    MPSGraphTensor *prof_rev = [g gatherAlongAxis:0 withUpdatesTensor:prof indicesTensor:rev_c name:nil];
    MPSGraphTensor *sym = [g multiplicationWithPrimaryTensor:
                              [g additionWithPrimaryTensor:prof secondaryTensor:prof_rev name:nil]
                                             secondaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                        name:nil];
    MPSGraphTensor *c_minh = [g constantWithScalar:(int32_t)min_h dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_1i = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
    MPSGraphTensor *c_0i = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *shrunk = [g divisionWithPrimaryTensor:
                                 [g multiplicationWithPrimaryTensor:prev_hw_t
                                                    secondaryTensor:[g constantWithScalar:4 dataType:MPSDataTypeInt32]
                                                               name:nil]
                                          secondaryTensor:[g constantWithScalar:5 dataType:MPSDataTypeInt32]
                                                     name:nil];
    MPSGraphTensor *same_and_gt = [g logicalANDWithPrimaryTensor:
                                      [g equalWithPrimaryTensor:shrunk secondaryTensor:prev_hw_t name:nil]
                                                 secondaryTensor:
                                      [g greaterThanWithPrimaryTensor:shrunk secondaryTensor:c_minh name:nil]
                                                            name:nil];
    shrunk = [g selectWithPredicateTensor:same_and_gt
                      truePredicateTensor:[g subtractionWithPrimaryTensor:shrunk secondaryTensor:c_1i name:nil]
                     falsePredicateTensor:shrunk
                                     name:nil];
    shrunk = [g maximumWithPrimaryTensor:shrunk secondaryTensor:c_minh name:nil];
    MPSGraphTensor *h_cap = [g selectWithPredicateTensor:
                                [g greaterThanWithPrimaryTensor:is_first_t secondaryTensor:c_0i name:nil]
                                     truePredicateTensor:prev_hw_t
                                    falsePredicateTensor:shrunk
                                                    name:nil];
    MPSGraphTensor *d_1d = [g reshapeTensor:ar_c withShape:@[@(na)] name:nil];
    MPSGraphTensor *d_ok = [g logicalANDWithPrimaryTensor:
                               [g logicalANDWithPrimaryTensor:
                                   [g greaterThanOrEqualToWithPrimaryTensor:d_1d secondaryTensor:c_1i name:nil]
                                              secondaryTensor:
                                   [g lessThanOrEqualToWithPrimaryTensor:d_1d secondaryTensor:h_cap name:nil]
                                                         name:nil]
                                          secondaryTensor:
                               [g greaterThanWithPrimaryTensor:sym secondaryTensor:thr name:nil]
                                                     name:nil];
    MPSGraphTensor *d_max = [g reductionMaximumWithTensor:
                                [g selectWithPredicateTensor:d_ok truePredicateTensor:d_1d
                                        falsePredicateTensor:c_0i name:nil]
                                                     axis:0 name:nil];
    MPSGraphTensor *h_meas = [g divisionWithPrimaryTensor:
                                 [g additionWithPrimaryTensor:
                                     [g multiplicationWithPrimaryTensor:d_max
                                                        secondaryTensor:[g constantWithScalar:3 dataType:MPSDataTypeInt32]
                                                                   name:nil]
                                              secondaryTensor:c_1i name:nil]
                                          secondaryTensor:[g constantWithScalar:2 dataType:MPSDataTypeInt32]
                                                     name:nil];
    MPSGraphTensor *hw_out = [g minimumWithPrimaryTensor:prev_hw_t
                                         secondaryTensor:
                                 [g minimumWithPrimaryTensor:h_cap
                                             secondaryTensor:[g maximumWithPrimaryTensor:h_meas
                                                                         secondaryTensor:h_fl_t name:nil]
                                                        name:nil]
                                                    name:nil];

    // 3. Window shifted data -> 1D FFT along axis 1 -> Wahl-Eichel cross-correlation
    MPSGraphTensor *w_mask = [g castTensor:
                                 [g lessThanOrEqualToWithPrimaryTensor:
                                     [g reshapeTensor:dist_c withShape:@[@1, @(na)] name:nil]
                                                       secondaryTensor:hw_out
                                                                  name:nil]
                                    toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *w_c = [g complexTensorWithRealTensor:[g multiplicationWithPrimaryTensor:sr_T secondaryTensor:w_mask name:nil]
                                         imaginaryTensor:[g multiplicationWithPrimaryTensor:si_T secondaryTensor:w_mask name:nil]
                                                    name:nil];
    MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
    fd_fwd.inverse = NO;
    fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
    fd_inv.inverse = YES;
    fd_inv.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *G = [g fastFourierTransformWithTensor:w_c axes:@[@1] descriptor:fd_fwd name:nil];
    MPSGraphTensor *Gr = [g gatherWithUpdatesTensor:[g realPartOfTensor:G name:nil]
                                      indicesTensor:shm_c axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *Gi = [g gatherWithUpdatesTensor:[g imaginaryPartOfTensor:G name:nil]
                                      indicesTensor:shm_c axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *g0r = [g sliceTensor:Gr dimension:1 start:0 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *g0i = [g sliceTensor:Gi dimension:1 start:0 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *g1r = [g sliceTensor:Gr dimension:1 start:1 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *g1i = [g sliceTensor:Gi dimension:1 start:1 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *cr = [g reshapeTensor:[g reductionSumWithTensor:
                                              [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1r secondaryTensor:g0r name:nil]
                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:g1i secondaryTensor:g0i name:nil]
                                                                      name:nil]
                                                               axis:0 name:nil]
                                withShape:@[@(na - 1u)] name:nil];
    MPSGraphTensor *ci = [g reshapeTensor:[g reductionSumWithTensor:
                                              [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1i secondaryTensor:g0r name:nil]
                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:g1r secondaryTensor:g0i name:nil]
                                                                         name:nil]
                                                               axis:0 name:nil]
                                withShape:@[@(na - 1u)] name:nil];
    MPSGraphTensor *dphi = [g atan2WithPrimaryTensor:ci secondaryTensor:cr name:nil];
    MPSGraphTensor *dphi_pad = [g padTensor:dphi withPaddingMode:MPSGraphPaddingModeZero
                                leftPadding:@[@1] rightPadding:@[@0] constantValue:0.0 name:nil];
    MPSGraphTensor *phi_s = [g cumulativeSumWithTensor:dphi_pad axis:0 exclusive:NO reverse:NO name:nil];
    MPSGraphTensor *mean_p = [g meanOfTensor:phi_s axes:@[@0] name:nil];
    MPSGraphTensor *pc = [g subtractionWithPrimaryTensor:phi_s secondaryTensor:mean_p name:nil];
    const double sum_dm2 = (double)na * ((double)na * (double)na - 1.0) / 12.0;
    MPSGraphTensor *slope = [g multiplicationWithPrimaryTensor:
                                [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dm_c secondaryTensor:pc name:nil]
                                                     axis:0 name:nil]
                                               secondaryTensor:[g constantWithScalar:(1.0 / sum_dm2) dataType:MPSDataTypeFloat32]
                                                          name:nil];
    MPSGraphTensor *dp = [g subtractionWithPrimaryTensor:pc
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:slope secondaryTensor:dm_c name:nil]
                                                    name:nil];
    // Un-fftshift dp back to native FFT order (shm_c is self-inverse since na is even!)
    MPSGraphTensor *dp_nat = [g gatherAlongAxis:0 withUpdatesTensor:dp indicesTensor:shm_c name:nil];
    MPSGraphTensor *neg_dp = [g negativeWithTensor:dp_nat name:nil];
    MPSGraphTensor *comp = [g complexTensorWithRealTensor:[g reshapeTensor:[g cosWithTensor:neg_dp name:nil] withShape:@[@(na), @1] name:nil]
                                          imaginaryTensor:[g reshapeTensor:[g sinWithTensor:neg_dp name:nil] withShape:@[@(na), @1] name:nil]
                                                     name:nil];
    MPSGraphTensor *S = [g fastFourierTransformWithTensor:slc_t axes:@[@0] descriptor:fd_fwd name:nil];
    MPSGraphTensor *Sc = [g multiplicationWithPrimaryTensor:S secondaryTensor:comp name:nil];
    MPSGraphTensor *out_t = [g fastFourierTransformWithTensor:Sc axes:@[@0] descriptor:fd_inv name:nil];

    NSArray<MPSGraphTensor *> *feeds = @[slc_t, prev_hw_t, h_fl_t, is_first_t];
    NSArray<MPSGraphShapedType *> *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@1] dataType:MPSDataTypeInt32],
        [[MPSGraphShapedType alloc] initWithShape:@[@1] dataType:MPSDataTypeInt32],
        [[MPSGraphShapedType alloc] initWithShape:@[@1] dataType:MPSDataTypeInt32],
    ];
    if (!svs_bundle_compile(&st->mg_bun0, g, feeds, ftypes, @[out_t, hw_out])) return 0;

    st->mg_tmp0 = alloc_shared((size_t)na * nr * 8u);
    st->mg_hw0 = alloc_shared(64u);
    st->mg_hw1 = alloc_shared(64u);
    st->mg_pga_first[0] = alloc_shared(64u);
    st->mg_pga_first[1] = alloc_shared(64u);
    if (!st->mg_tmp0 || !st->mg_hw0 || !st->mg_hw1 ||
        !st->mg_pga_first[0] || !st->mg_pga_first[1]) {
        return 0;
    }
    *(int32_t *)st->mg_hw0.contents = (int32_t)init_h;
    *(int32_t *)st->mg_hw1.contents = (int32_t)init_h;
    *(int32_t *)st->mg_pga_first[0].contents = 0;
    *(int32_t *)st->mg_pga_first[1].contents = 1;

    MPSGraphTensorData *d_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_tmp =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp0 shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_hw0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_hw0 shape:@[@1] dataType:MPSDataTypeInt32];
    MPSGraphTensorData *d_hw1 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_hw1 shape:@[@1] dataType:MPSDataTypeInt32];
    MPSGraphTensorData *d_f0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pga_first[0] shape:@[@1] dataType:MPSDataTypeInt32];
    MPSGraphTensorData *d_f1 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pga_first[1] shape:@[@1] dataType:MPSDataTypeInt32];

    const uint32_t nit = p->n_iters;
    st->mg_pga_iters = nit;
    const int last_even = ((nit - 1u) & 1u) == 0u;
    for (uint32_t it = 0u; it < nit; it++) {
        st->mg_pga_hfl[it] = alloc_shared(64u);
        if (!st->mg_pga_hfl[it]) return 0;
        uint32_t hf = (it < 31u) ? (init_h >> it) : min_h;
        if (hf < min_h) hf = min_h;
        *(int32_t *)st->mg_pga_hfl[it].contents = (int32_t)hf;
        MPSGraphTensorData *d_hf =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_pga_hfl[it]
                                                    shape:@[@1]
                                                 dataType:MPSDataTypeInt32];
        MPSGraphTensorData *dst_s =
            (((it & 1u) == 0u) == last_even) ? d_out : d_tmp;
        MPSGraphTensorData *src_s =
            (it == 0u) ? d_in : (dst_s == d_out ? d_tmp : d_out);
        MPSGraphTensorData *src_h = (it & 1u) ? d_hw1 : d_hw0;
        MPSGraphTensorData *dst_h = (it & 1u) ? d_hw0 : d_hw1;
        svs_build_args(&st->mg_bun0, @[src_s, src_h, d_hf, it == 0u ? d_f1 : d_f0],
                       @[dst_s, dst_h], &st->mg_pga_steps[it]);
    }
    return 1;
}

// MPSGraph exact Makhoul 1D DCT-II / IDCT-II along axis (0 or 1) using R2C/C2R FFT!
static MPSGraphTensor *mpsg_dct2_axis(MPSGraph *g, MPSGraphTensor *x, uint32_t n,
                                      NSInteger axis)
{
    const uint32_t h = n >> 1u;
    int32_t *perm = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *rev = (int32_t *)malloc((size_t)(h - 1u) * sizeof(int32_t));
    float *tw_r = (float *)malloc((size_t)(h + 1u) * sizeof(float));
    float *tw_i = (float *)malloc((size_t)(h + 1u) * sizeof(float));
    if (!perm || !rev || !tw_r || !tw_i) {
        free(perm); free(rev); free(tw_r); free(tw_i);
        return nil;
    }
    for (uint32_t j = 0u; j < h; j++) {
        perm[j] = (int32_t)(2u * j);
        perm[n - 1u - j] = (int32_t)(2u * j + 1u);
    }
    for (uint32_t k = 0u; k < h - 1u; k++) rev[k] = (int32_t)(h - 1u - k);
    for (uint32_t k = 0u; k <= h; k++) {
        const double a = -SARVS_PI * (double)k / (2.0 * (double)n);
        tw_r[k] = (float)cos(a);
        tw_i[k] = (float)sin(a);
    }
    MPSGraphTensor *v = [g gatherWithUpdatesTensor:x
                                     indicesTensor:svs_const_i32(g, perm, @[@(n)])
                                              axis:axis batchDimensions:0 name:nil];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *V = [g realToHermiteanFFTWithTensor:v axes:@[@(axis)] descriptor:fd name:nil];
    NSArray<NSNumber *> *tw_sh = (axis == 1) ? @[@1, @(h + 1u)] : @[@(h + 1u), @1];
    MPSGraphTensor *tw = [g complexTensorWithRealTensor:svs_const_f32(g, tw_r, tw_sh)
                                        imaginaryTensor:svs_const_f32(g, tw_i, tw_sh) name:nil];
    MPSGraphTensor *W = [g multiplicationWithPrimaryTensor:V secondaryTensor:tw name:nil];
    MPSGraphTensor *c_lo = [g realPartOfTensor:W name:nil]; // length h+1 (0..h)
    MPSGraphTensor *im_mid = [g sliceTensor:[g imaginaryPartOfTensor:W name:nil]
                                  dimension:axis start:1 length:(NSInteger)(h - 1u) name:nil];
    // Gather reversed indices 0..h-2 -> h-2..0
    for (uint32_t k = 0u; k < h - 1u; k++) rev[k] = (int32_t)(h - 2u - k);
    MPSGraphTensor *c_hi = [g negativeWithTensor:
                               [g gatherWithUpdatesTensor:im_mid
                                            indicesTensor:svs_const_i32(g, rev, @[@(h - 1u)])
                                                     axis:axis batchDimensions:0 name:nil]
                                            name:nil];
    free(perm); free(rev); free(tw_r); free(tw_i);
    return [g concatTensors:@[c_lo, c_hi] dimension:axis name:nil];
}

static MPSGraphTensor *mpsg_idct2_axis(MPSGraph *g, MPSGraphTensor *c, uint32_t n,
                                       NSInteger axis)
{
    const uint32_t h = n >> 1u;
    int32_t *inv_p = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    int32_t *rev = (int32_t *)malloc((size_t)(h - 1u) * sizeof(int32_t));
    float *tw_r = (float *)malloc((size_t)(h + 1u) * sizeof(float));
    float *tw_i = (float *)malloc((size_t)(h + 1u) * sizeof(float));
    if (!inv_p || !rev || !tw_r || !tw_i) {
        free(inv_p); free(rev); free(tw_r); free(tw_i);
        return nil;
    }
    for (uint32_t j = 0u; j < h; j++) {
        inv_p[2u * j] = (int32_t)j;
        inv_p[2u * j + 1u] = (int32_t)(n - 1u - j);
    }
    for (uint32_t k = 0u; k < h - 1u; k++) rev[k] = (int32_t)(h - 2u - k);
    for (uint32_t k = 0u; k <= h; k++) {
        if (k == h) {
            tw_r[k] = (float)SARVS_SQRT2;
            tw_i[k] = 0.0f;
        } else {
            const double a = SARVS_PI * (double)k / (2.0 * (double)n);
            tw_r[k] = (float)cos(a);
            tw_i[k] = (float)sin(a);
        }
    }
    MPSGraphTensor *w_re = [g sliceTensor:c dimension:axis start:0 length:(NSInteger)(h + 1u) name:nil];
    MPSGraphTensor *hi_s = [g sliceTensor:c dimension:axis start:(NSInteger)(h + 1u)
                                   length:(NSInteger)(h - 1u) name:nil];
    MPSGraphTensor *hi_rev = [g negativeWithTensor:
                                 [g gatherWithUpdatesTensor:hi_s
                                              indicesTensor:svs_const_i32(g, rev, @[@(h - 1u)])
                                                       axis:axis batchDimensions:0 name:nil]
                                              name:nil];
    NSArray<NSNumber *> *lp = (axis == 1) ? @[@0, @1] : @[@1, @0];
    NSArray<NSNumber *> *rp = (axis == 1) ? @[@0, @1] : @[@1, @0];
    MPSGraphTensor *w_im = [g padTensor:hi_rev withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:lp rightPadding:rp constantValue:0.0 name:nil];
    MPSGraphTensor *W = [g complexTensorWithRealTensor:w_re imaginaryTensor:w_im name:nil];
    NSArray<NSNumber *> *tw_sh = (axis == 1) ? @[@1, @(h + 1u)] : @[@(h + 1u), @1];
    MPSGraphTensor *tw = [g complexTensorWithRealTensor:svs_const_f32(g, tw_r, tw_sh)
                                        imaginaryTensor:svs_const_f32(g, tw_i, tw_sh) name:nil];
    MPSGraphTensor *V = [g multiplicationWithPrimaryTensor:W secondaryTensor:tw name:nil];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = YES;
    fd.scalingMode = MPSGraphFFTScalingModeSize;
    fd.roundToOddHermitean = NO;
    MPSGraphTensor *v = [g HermiteanToRealFFTWithTensor:V axes:@[@(axis)] descriptor:fd name:nil];
    MPSGraphTensor *out = [g gatherWithUpdatesTensor:v
                                       indicesTensor:svs_const_i32(g, inv_p, @[@(n)])
                                                axis:axis batchDimensions:0 name:nil];
    free(inv_p); free(rev); free(tw_r); free(tw_i);
    return out;
}

static MPSGraphTensor *mpsg_dct_poisson_2d(MPSGraph *g, MPSGraphTensor *rhs,
                                           uint32_t ny, uint32_t nx,
                                           MPSGraphTensor *inv_ev_c)
{
    MPSGraphTensor *t = mpsg_dct2_axis(g, rhs, nx, 1);
    if (!t) return nil;
    t = mpsg_dct2_axis(g, t, ny, 0);
    if (!t) return nil;
    t = [g multiplicationWithPrimaryTensor:t secondaryTensor:inv_ev_c name:nil];
    t = mpsg_idct2_axis(g, t, ny, 0);
    if (!t) return nil;
    return mpsg_idct2_axis(g, t, nx, 1);
}

static MPSGraphTensor *mpsg_wlap(MPSGraph *g, MPSGraphTensor *u, MPSGraphTensor *w,
                                 uint32_t ny, uint32_t nx, int wrap_diff)
{
    MPSGraphTensor *c_2pi = [g constantWithScalar:SARVS_TWO_PI dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_i2pi = [g constantWithScalar:(1.0 / SARVS_TWO_PI) dataType:MPSDataTypeFloat32];
    // Horizontal edges: u[:, 0..nx-2] - u[:, 1..nx-1]
    MPSGraphTensor *ul = [g sliceTensor:u dimension:1 start:0 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *ur = [g sliceTensor:u dimension:1 start:1 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *wl = [g sliceTensor:w dimension:1 start:0 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *wr = [g sliceTensor:w dimension:1 start:1 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *wx = [g minimumWithPrimaryTensor:wl secondaryTensor:wr name:nil];
    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:ul secondaryTensor:ur name:nil];
    if (wrap_diff) {
        MPSGraphTensor *k = [g roundWithTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:c_i2pi name:nil] name:nil];
        dx = [g subtractionWithPrimaryTensor:dx secondaryTensor:[g multiplicationWithPrimaryTensor:k secondaryTensor:c_2pi name:nil] name:nil];
    }
    MPSGraphTensor *fx = [g multiplicationWithPrimaryTensor:wx secondaryTensor:dx name:nil];
    MPSGraphTensor *fx_r = [g padTensor:fx withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@0, @0] rightPadding:@[@0, @1] constantValue:0.0 name:nil];
    MPSGraphTensor *fx_l = [g padTensor:fx withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@0, @1] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *ax = [g subtractionWithPrimaryTensor:fx_r secondaryTensor:fx_l name:nil];

    // Vertical edges: u[0..ny-2, :] - u[1..ny-1, :]
    MPSGraphTensor *ut = [g sliceTensor:u dimension:0 start:0 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *ub = [g sliceTensor:u dimension:0 start:1 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *wt = [g sliceTensor:w dimension:0 start:0 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *wb = [g sliceTensor:w dimension:0 start:1 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *wy = [g minimumWithPrimaryTensor:wt secondaryTensor:wb name:nil];
    MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:ut secondaryTensor:ub name:nil];
    if (wrap_diff) {
        MPSGraphTensor *k = [g roundWithTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:c_i2pi name:nil] name:nil];
        dy = [g subtractionWithPrimaryTensor:dy secondaryTensor:[g multiplicationWithPrimaryTensor:k secondaryTensor:c_2pi name:nil] name:nil];
    }
    MPSGraphTensor *fy = [g multiplicationWithPrimaryTensor:wy secondaryTensor:dy name:nil];
    MPSGraphTensor *fy_b = [g padTensor:fy withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@0, @0] rightPadding:@[@1, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *fy_t = [g padTensor:fy withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@1, @0] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *ay = [g subtractionWithPrimaryTensor:fy_b secondaryTensor:fy_t name:nil];
    return [g additionWithPrimaryTensor:ax secondaryTensor:ay name:nil];
}

static MPSGraphTensor *mpsg_box_sum_clamp(MPSGraph *g, MPSGraphTensor *t,
                                          uint32_t ny, uint32_t nx,
                                          uint32_t ry, uint32_t rx)
{
    MPSGraphTensor *cur = t;
    if (rx > 0u) {
        MPSGraphTensor *pad = [g padTensor:cur withPaddingMode:MPSGraphPaddingModeClampToEdge
                               leftPadding:@[@0, @(rx)] rightPadding:@[@0, @(rx)]
                             constantValue:0.0 name:nil];
        MPSGraphTensor *acc = nil;
        for (uint32_t d = 0u; d <= 2u * rx; d++) {
            MPSGraphTensor *sl = [g sliceTensor:pad dimension:1 start:(NSInteger)d
                                         length:(NSInteger)nx name:nil];
            acc = (acc == nil) ? sl : [g additionWithPrimaryTensor:acc secondaryTensor:sl name:nil];
        }
        cur = acc;
    }
    if (ry > 0u) {
        MPSGraphTensor *pad = [g padTensor:cur withPaddingMode:MPSGraphPaddingModeClampToEdge
                               leftPadding:@[@(ry), @0] rightPadding:@[@(ry), @0]
                             constantValue:0.0 name:nil];
        MPSGraphTensor *acc = nil;
        for (uint32_t d = 0u; d <= 2u * ry; d++) {
            MPSGraphTensor *sl = [g sliceTensor:pad dimension:0 start:(NSInteger)d
                                         length:(NSInteger)ny name:nil];
            acc = (acc == nil) ? sl : [g additionWithPrimaryTensor:acc secondaryTensor:sl name:nil];
        }
        cur = acc;
    }
    return cur;
}

static int build_mpsg_insar(sarvs_state *st)
{
    const bm_sar_insar_params *p = &st->insar_p;
    const uint32_t ny = p->ny, nx = p->nx, P = p->goldstein_patch, hp = P >> 1u;
    NSArray<NSNumber *> *sh = @[@(ny), @(nx)];

    // Graph 0: Stage 1 (clamped box multilook + coherence) + Stage 2 (4-color Goldstein) + Stage 3 init
    MPSGraph *g0 = [[MPSGraph alloc] init];
    MPSGraphTensor *s1_t = [g0 placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"s1"];
    MPSGraphTensor *s2_t = [g0 placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"s2"];
    MPSGraphTensor *a1 = [g0 realPartOfTensor:s1_t name:nil];
    MPSGraphTensor *b1 = [g0 imaginaryPartOfTensor:s1_t name:nil];
    MPSGraphTensor *a2 = [g0 realPartOfTensor:s2_t name:nil];
    MPSGraphTensor *b2 = [g0 imaginaryPartOfTensor:s2_t name:nil];
    MPSGraphTensor *ir0 = [g0 additionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:a1 secondaryTensor:a2 name:nil]
                                        secondaryTensor:[g0 multiplicationWithPrimaryTensor:b1 secondaryTensor:b2 name:nil] name:nil];
    MPSGraphTensor *ii0 = [g0 subtractionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:b1 secondaryTensor:a2 name:nil]
                                           secondaryTensor:[g0 multiplicationWithPrimaryTensor:a1 secondaryTensor:b2 name:nil] name:nil];
    MPSGraphTensor *p1_0 = [g0 additionWithPrimaryTensor:[g0 squareWithTensor:a1 name:nil]
                                         secondaryTensor:[g0 squareWithTensor:b1 name:nil] name:nil];
    MPSGraphTensor *p2_0 = [g0 additionWithPrimaryTensor:[g0 squareWithTensor:a2 name:nil]
                                         secondaryTensor:[g0 squareWithTensor:b2 name:nil] name:nil];

    MPSGraphTensor *ir = mpsg_box_sum_clamp(g0, ir0, ny, nx, p->ml_ry, p->ml_rx);
    MPSGraphTensor *ii = mpsg_box_sum_clamp(g0, ii0, ny, nx, p->ml_ry, p->ml_rx);
    MPSGraphTensor *p1 = mpsg_box_sum_clamp(g0, p1_0, ny, nx, p->ml_ry, p->ml_rx);
    MPSGraphTensor *p2 = mpsg_box_sum_clamp(g0, p2_0, ny, nx, p->ml_ry, p->ml_rx);

    MPSGraphTensor *mag = [g0 squareRootWithTensor:
                              [g0 additionWithPrimaryTensor:[g0 squareWithTensor:ir name:nil]
                                            secondaryTensor:[g0 squareWithTensor:ii name:nil] name:nil]
                                              name:nil];
    MPSGraphTensor *den = [g0 squareRootWithTensor:[g0 multiplicationWithPrimaryTensor:p1 secondaryTensor:p2 name:nil] name:nil];
    MPSGraphTensor *c0 = [g0 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g0 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *safe_den = [g0 maximumWithPrimaryTensor:den
                                            secondaryTensor:[g0 constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *coh_t = [g0 selectWithPredicateTensor:[g0 greaterThanWithPrimaryTensor:den secondaryTensor:c0 name:nil]
                                      truePredicateTensor:[g0 clampWithTensor:[g0 divisionWithPrimaryTensor:mag secondaryTensor:safe_den name:nil]
                                                               minValueTensor:c0 maxValueTensor:c1 name:nil]
                                     falsePredicateTensor:c0 name:nil];

    // 4-color 50%-overlap Hann Goldstein filter (P=32)
    float *hann2d = (float *)malloc((size_t)P * P * sizeof(float));
    if (!hann2d) return 0;
    for (uint32_t j = 0u; j < P; j++) {
        for (uint32_t i = 0u; i < P; i++) {
            hann2d[j * P + i] = st->b_hann_p[j] * st->b_hann_p[i];
        }
    }
    MPSGraphTensor *hann_c = svs_const_f32(g0, hann2d, @[@1, @1, @(P), @(P)]);
    free(hann2d);
    MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
    fd_fwd.inverse = NO;
    fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
    fd_inv.inverse = YES;
    fd_inv.scalingMode = MPSGraphFFTScalingModeSize;
    MPSGraphTensor *al_c = [g0 constantWithScalar:p->goldstein_alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps_c = [g0 constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];

    int32_t *idx_m1 = (int32_t *)malloc((size_t)P * sizeof(int32_t));
    int32_t *idx_p1 = (int32_t *)malloc((size_t)P * sizeof(int32_t));
    if (!idx_m1 || !idx_p1) { free(idx_m1); free(idx_p1); return 0; }
    for (uint32_t k = 0u; k < P; k++) {
        idx_m1[k] = (int32_t)((k + P - 1u) & (P - 1u));
        idx_p1[k] = (int32_t)((k + 1u) & (P - 1u));
    }
    MPSGraphTensor *m1_c = svs_const_i32(g0, idx_m1, @[@(P)]);
    MPSGraphTensor *p1_c = svs_const_i32(g0, idx_p1, @[@(P)]);
    free(idx_m1); free(idx_p1);
    MPSGraphTensor *inv9_c = [g0 constantWithScalar:(1.0 / 9.0) dataType:MPSDataTypeFloat32];

    MPSGraphTensor *acc_r = nil, *acc_i = nil;
    for (uint32_t cy = 0u; cy < 2u; cy++) {
        for (uint32_t cx = 0u; cx < 2u; cx++) {
            const uint32_t y0 = cy * hp, x0 = cx * hp;
            const uint32_t ty = (ny - y0) / P, tx = (nx - x0) / P;
            if (ty == 0u || tx == 0u) continue;
            const uint32_t sy = ty * P, sx = tx * P;
            MPSGraphTensor *sub_r = [g0 sliceTensor:[g0 sliceTensor:ir dimension:0 start:(NSInteger)y0 length:(NSInteger)sy name:nil]
                                          dimension:1 start:(NSInteger)x0 length:(NSInteger)sx name:nil];
            MPSGraphTensor *sub_i = [g0 sliceTensor:[g0 sliceTensor:ii dimension:0 start:(NSInteger)y0 length:(NSInteger)sy name:nil]
                                          dimension:1 start:(NSInteger)x0 length:(NSInteger)sx name:nil];
            MPSGraphTensor *tr0 = [g0 transposeTensor:[g0 reshapeTensor:sub_r withShape:@[@(ty), @(P), @(tx), @(P)] name:nil]
                                            dimension:1 withDimension:2 name:nil];
            MPSGraphTensor *ti0 = [g0 transposeTensor:[g0 reshapeTensor:sub_i withShape:@[@(ty), @(P), @(tx), @(P)] name:nil]
                                            dimension:1 withDimension:2 name:nil];
            // Analysis Hann window BEFORE 2D FFT
            MPSGraphTensor *tiles = [g0 complexTensorWithRealTensor:[g0 multiplicationWithPrimaryTensor:tr0 secondaryTensor:hann_c name:nil]
                                                    imaginaryTensor:[g0 multiplicationWithPrimaryTensor:ti0 secondaryTensor:hann_c name:nil] name:nil];
            MPSGraphTensor *Z = [g0 fastFourierTransformWithTensor:tiles axes:@[@2, @3] descriptor:fd_fwd name:nil];
            MPSGraphTensor *zr = [g0 realPartOfTensor:Z name:nil];
            MPSGraphTensor *zi = [g0 imaginaryPartOfTensor:Z name:nil];
            MPSGraphTensor *zm = [g0 squareRootWithTensor:
                                     [g0 additionWithPrimaryTensor:[g0 squareWithTensor:zr name:nil]
                                                   secondaryTensor:[g0 squareWithTensor:zi name:nil] name:nil] name:nil];
            // 3x3 circular box smoothing of |Z|
            MPSGraphTensor *sx_sum = [g0 additionWithPrimaryTensor:zm
                                                   secondaryTensor:[g0 additionWithPrimaryTensor:
                                                                       [g0 gatherWithUpdatesTensor:zm indicesTensor:m1_c axis:3 batchDimensions:0 name:nil]
                                                                                   secondaryTensor:
                                                                       [g0 gatherWithUpdatesTensor:zm indicesTensor:p1_c axis:3 batchDimensions:0 name:nil]
                                                                                              name:nil] name:nil];
            MPSGraphTensor *sm = [g0 multiplicationWithPrimaryTensor:inv9_c
                                                     secondaryTensor:[g0 additionWithPrimaryTensor:sx_sum
                                                                                   secondaryTensor:[g0 additionWithPrimaryTensor:
                                                                                                       [g0 gatherWithUpdatesTensor:sx_sum indicesTensor:m1_c axis:2 batchDimensions:0 name:nil]
                                                                                                                   secondaryTensor:
                                                                                                       [g0 gatherWithUpdatesTensor:sx_sum indicesTensor:p1_c axis:2 batchDimensions:0 name:nil]
                                                                                                                              name:nil] name:nil] name:nil];
            MPSGraphTensor *zmax = [g0 reductionMaximumWithTensor:sm axes:@[@2, @3] name:nil];
            MPSGraphTensor *zn = [g0 divisionWithPrimaryTensor:sm
                                               secondaryTensor:[g0 maximumWithPrimaryTensor:zmax secondaryTensor:eps_c name:nil] name:nil];
            MPSGraphTensor *gain = [g0 selectWithPredicateTensor:[g0 greaterThanWithPrimaryTensor:sm secondaryTensor:c0 name:nil]
                                             truePredicateTensor:[g0 powerWithPrimaryTensor:[g0 maximumWithPrimaryTensor:zn secondaryTensor:eps_c name:nil]
                                                                            secondaryTensor:al_c name:nil]
                                            falsePredicateTensor:c0 name:nil];
            MPSGraphTensor *Zf = [g0 complexTensorWithRealTensor:[g0 multiplicationWithPrimaryTensor:zr secondaryTensor:gain name:nil]
                                                 imaginaryTensor:[g0 multiplicationWithPrimaryTensor:zi secondaryTensor:gain name:nil] name:nil];
            MPSGraphTensor *ft = [g0 fastFourierTransformWithTensor:Zf axes:@[@2, @3] descriptor:fd_inv name:nil];
            MPSGraphTensor *fr = [g0 realPartOfTensor:ft name:nil];
            MPSGraphTensor *fi = [g0 imaginaryPartOfTensor:ft name:nil];
            fr = [g0 reshapeTensor:[g0 transposeTensor:fr dimension:1 withDimension:2 name:nil] withShape:@[@(sy), @(sx)] name:nil];
            fi = [g0 reshapeTensor:[g0 transposeTensor:fi dimension:1 withDimension:2 name:nil] withShape:@[@(sy), @(sx)] name:nil];
            if (y0 > 0u || x0 > 0u || sy < ny || sx < nx) {
                fr = [g0 padTensor:fr withPaddingMode:MPSGraphPaddingModeZero
                       leftPadding:@[@(y0), @(x0)] rightPadding:@[@(ny - y0 - sy), @(nx - x0 - sx)]
                     constantValue:0.0 name:nil];
                fi = [g0 padTensor:fi withPaddingMode:MPSGraphPaddingModeZero
                       leftPadding:@[@(y0), @(x0)] rightPadding:@[@(ny - y0 - sy), @(nx - x0 - sx)]
                     constantValue:0.0 name:nil];
            }
            acc_r = (acc_r == nil) ? fr : [g0 additionWithPrimaryTensor:acc_r secondaryTensor:fr name:nil];
            acc_i = (acc_i == nil) ? fi : [g0 additionWithPrimaryTensor:acc_i secondaryTensor:fi name:nil];
        }
    }
    MPSGraphTensor *inv_ws = svs_const_f32(g0, st->b_gold_wsum, sh);
    MPSGraphTensor *gr = [g0 multiplicationWithPrimaryTensor:acc_r secondaryTensor:inv_ws name:nil];
    MPSGraphTensor *gi = [g0 multiplicationWithPrimaryTensor:acc_i secondaryTensor:inv_ws name:nil];
    MPSGraphTensor *wrap_t = [g0 atan2WithPrimaryTensor:gi secondaryTensor:gr name:nil];
    MPSGraphTensor *w_t = [g0 maximumWithPrimaryTensor:[g0 squareWithTensor:coh_t name:nil]
                                       secondaryTensor:[g0 constantWithScalar:p->weight_floor dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *rhs_t = mpsg_wlap(g0, wrap_t, w_t, ny, nx, 1);
    MPSGraphTensor *inv_ev0 = svs_const_f32(g0, st->b_ev_2d, sh);
    MPSGraphTensor *z0_t = mpsg_dct_poisson_2d(g0, rhs_t, ny, nx, inv_ev0);
    if (!z0_t) return 0;
    MPSGraphTensor *rz0_t = [g0 reshapeTensor:
                                [g0 reductionSumWithTensor:[g0 multiplicationWithPrimaryTensor:rhs_t secondaryTensor:z0_t name:nil]
                                                      axes:@[@0, @1] name:nil]
                                    withShape:@[@1] name:nil];
    MPSGraphTensor *x0_t = [g0 constantWithScalar:0.0 shape:sh dataType:MPSDataTypeFloat32];

    NSArray<MPSGraphShapedType *> *ft0 = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeComplexFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeComplexFloat32],
    ];
    if (!svs_bundle_compile(&st->mg_bun0, g0, @[s1_t, s2_t], ft0,
                            @[coh_t, w_t, x0_t, rhs_t, z0_t, rz0_t])) {
        return 0;
    }

    // Graph 1: One WLS-PCG iteration (ping-ponged wls_iters times in ONE MPSCommandBuffer!)
    MPSGraph *g1 = [[MPSGraph alloc] init];
    MPSGraphTensor *w_in = [g1 placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *x_in = [g1 placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"x"];
    MPSGraphTensor *r_in = [g1 placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *p_in = [g1 placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *rz_in = [g1 placeholderWithShape:@[@1] dataType:MPSDataTypeFloat32 name:@"rz"];
    MPSGraphTensor *ap = mpsg_wlap(g1, p_in, w_in, ny, nx, 0);
    MPSGraphTensor *pap = [g1 reshapeTensor:
                              [g1 reductionSumWithTensor:[g1 multiplicationWithPrimaryTensor:p_in secondaryTensor:ap name:nil]
                                                    axes:@[@0, @1] name:nil]
                                  withShape:@[@1] name:nil];
    MPSGraphTensor *c_eps1 = [g1 constantWithScalar:1.0e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_z1 = [g1 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *alpha_t = [g1 selectWithPredicateTensor:[g1 greaterThanWithPrimaryTensor:pap secondaryTensor:c_eps1 name:nil]
                                        truePredicateTensor:[g1 divisionWithPrimaryTensor:rz_in
                                                                          secondaryTensor:[g1 maximumWithPrimaryTensor:pap secondaryTensor:c_eps1 name:nil] name:nil]
                                       falsePredicateTensor:c_z1 name:nil];
    MPSGraphTensor *x_n = [g1 additionWithPrimaryTensor:x_in
                                        secondaryTensor:[g1 multiplicationWithPrimaryTensor:alpha_t secondaryTensor:p_in name:nil] name:nil];
    // Subtract mean on every step so final x_n is canonical zero-mean!
    x_n = [g1 subtractionWithPrimaryTensor:x_n secondaryTensor:[g1 meanOfTensor:x_n axes:@[@0, @1] name:nil] name:nil];
    MPSGraphTensor *r_n = [g1 subtractionWithPrimaryTensor:r_in
                                           secondaryTensor:[g1 multiplicationWithPrimaryTensor:alpha_t secondaryTensor:ap name:nil] name:nil];
    MPSGraphTensor *inv_ev1 = svs_const_f32(g1, st->b_ev_2d, sh);
    MPSGraphTensor *z_n = mpsg_dct_poisson_2d(g1, r_n, ny, nx, inv_ev1);
    if (!z_n) return 0;
    MPSGraphTensor *rz_n = [g1 reshapeTensor:
                               [g1 reductionSumWithTensor:[g1 multiplicationWithPrimaryTensor:r_n secondaryTensor:z_n name:nil]
                                                     axes:@[@0, @1] name:nil]
                                   withShape:@[@1] name:nil];
    MPSGraphTensor *beta_t = [g1 selectWithPredicateTensor:[g1 greaterThanWithPrimaryTensor:rz_in secondaryTensor:c_eps1 name:nil]
                                       truePredicateTensor:[g1 divisionWithPrimaryTensor:rz_n
                                                                         secondaryTensor:[g1 maximumWithPrimaryTensor:rz_in secondaryTensor:c_eps1 name:nil] name:nil]
                                      falsePredicateTensor:c_z1 name:nil];
    MPSGraphTensor *p_n = [g1 additionWithPrimaryTensor:z_n
                                        secondaryTensor:[g1 multiplicationWithPrimaryTensor:beta_t secondaryTensor:p_in name:nil] name:nil];

    NSArray<MPSGraphShapedType *> *ft1 = @[
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@1] dataType:MPSDataTypeFloat32],
    ];
    if (!svs_bundle_compile(&st->mg_bun1, g1, @[w_in, x_in, r_in, p_in, rz_in],
                            ft1, @[x_n, r_n, p_n, rz_n])) {
        return 0;
    }

    const size_t r_bytes = (size_t)ny * nx * 4u;
    st->mg_tmp0 = alloc_shared(r_bytes); // w
    st->mg_tmp1 = alloc_shared(r_bytes); // x_alt
    st->mg_tmp2 = alloc_shared(r_bytes); // r0
    st->mg_tmp3 = alloc_shared(r_bytes); // r1
    st->mg_tmp4 = alloc_shared(r_bytes); // p0
    st->mg_tmp5 = alloc_shared(r_bytes); // p1
    st->mg_tmp6 = alloc_shared(64u);     // rz0
    st->mg_tmp7 = alloc_shared(64u);     // rz1
    if (!st->mg_tmp0 || !st->mg_tmp1 || !st->mg_tmp2 || !st->mg_tmp3 ||
        !st->mg_tmp4 || !st->mg_tmp5 || !st->mg_tmp6 || !st->mg_tmp7) {
        return 0;
    }
    MPSGraphTensorData *d_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_s2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *d_coh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_xalt = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_r1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp3 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_p0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp4 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_p1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp5 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_rz0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp6 shape:@[@1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *d_rz1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_tmp7 shape:@[@1] dataType:MPSDataTypeFloat32];

    // If wls_iters is even (8): x0 starts in d_out -> ping writes d_xalt -> pong writes d_out!
    const int even_it = (p->wls_iters & 1u) == 0u;
    MPSGraphTensorData *x_init = even_it ? d_out : d_xalt;
    MPSGraphTensorData *x_other = even_it ? d_xalt : d_out;
    svs_build_args(&st->mg_bun0, @[d_s1, d_s2],
                   @[d_coh, d_w, x_init, d_r0, d_p0, d_rz0], &st->mg_args0);
    svs_build_args(&st->mg_bun1, @[d_w, x_init, d_r0, d_p0, d_rz0],
                   @[x_other, d_r1, d_p1, d_rz1], &st->mg_args_ping[0]);
    svs_build_args(&st->mg_bun1, @[d_w, x_other, d_r1, d_p1, d_rz1],
                   @[x_init, d_r0, d_p0, d_rz0], &st->mg_args_ping[1]);
    return 1;
}

// ---------------------------------------------------------------------------
// Dispatch Runners & Timed Sampling (info = NULL in all timed loops!)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(sarvs_state *st)
{
    if (st->kind == SVS_HETERO_RC) {
        return bm_gpu_sar_range_compress_f32(
            st->ctx, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_out0, &st->rc_p, NULL);
    }
    if (st->kind == SVS_HETERO_BP || st->kind == SVS_GPU_BP) {
        return bm_gpu_sar_backproject_f32(
            st->ctx, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
            (__bridge void *)st->o_in2, (__bridge void *)st->o_out0, &st->bp_p,
            NULL);
    }
    if (st->kind == SVS_GPU_OK) {
        return bm_gpu_sar_omega_k_f32(st->ctx, (__bridge void *)st->o_in0,
                                      (__bridge void *)st->o_out0, &st->ok_p,
                                      NULL);
    }
    if (st->kind == SVS_GPU_PGA) {
        return bm_gpu_sar_pga_autofocus_f32(st->ctx, (__bridge void *)st->o_in0,
                                            (__bridge void *)st->o_out0, NULL,
                                            &st->pga_p, NULL);
    }
    return bm_gpu_sar_insar_unwrap_f32(
        st->ctx, (__bridge void *)st->o_in0, (__bridge void *)st->o_in1,
        (__bridge void *)st->o_out0, (__bridge void *)st->o_out1, NULL, NULL,
        &st->insar_p, NULL);
}

static bm_status run_base_cand(sarvs_state *st, sarvs_cand c)
{
    if (!is_mpsg_cand(c)) {
        if (st->kind == SVS_HETERO_RC) {
            return base_rc_vdsp(st, c == SC_VDSP_10C ? 1 : 0);
        }
        if (st->kind == SVS_HETERO_BP || st->kind == SVS_GPU_BP) {
            return base_bp_cpu(st, c == SC_VFORCE_10C ? 1 : 0);
        }
        if (st->kind == SVS_GPU_OK) return base_ok_vdsp(st);
        if (st->kind == SVS_GPU_PGA) return base_pga_vdsp(st);
        return base_insar_vdsp(st);
    }
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_svs_q];
        if (mcb == nil) return BM_ERR_METAL;
        bm_status ms = BM_OK;
        if (st->kind == SVS_HETERO_RC || st->kind == SVS_GPU_OK) {
            ms = svs_encode_bundle(mcb, &st->mg_bun0, &st->mg_args0, c);
        } else if (st->kind == SVS_HETERO_BP || st->kind == SVS_GPU_BP) {
            for (uint32_t i = 0u; i < st->mg_n_bp_chunks && ms == BM_OK; i++) {
                ms = svs_encode_bundle(mcb, &st->mg_bun0, &st->mg_bp_chunks[i],
                                       c);
            }
        } else if (st->kind == SVS_GPU_PGA) {
            *(int32_t *)st->mg_hw0.contents = (int32_t)(st->pga_p.n_az >> 2u);
            for (uint32_t it = 0u; it < st->mg_pga_iters && ms == BM_OK; it++) {
                ms = svs_encode_bundle(mcb, &st->mg_bun0, &st->mg_pga_steps[it],
                                       c);
            }
        } else {
            ms = svs_encode_bundle(mcb, &st->mg_bun0, &st->mg_args0, c);
            for (uint32_t it = 0u; it < st->insar_p.wls_iters && ms == BM_OK;
                 it++) {
                ms = svs_encode_bundle(mcb, &st->mg_bun1,
                                       &st->mg_args_ping[it & 1u], c);
            }
        }
        if (ms != BM_OK) return ms;
        return wait_mps_cb(mcb);
    }
}

static bm_status sarvs_sample(void *vstate, int side, uint32_t calls,
                              uint64_t *ns)
{
    sarvs_state *st = (sarvs_state *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static const char *sarvs_cand_name(sarvs_cand c)
{
    switch (c) {
    case SC_VDSP_10C: return "vDSP.10c";
    case SC_VDSP_1T: return "vDSP.1T";
    case SC_VFORCE_10C: return "vForce.10c";
    case SC_GCD_10C: return "GCD.10c";
    case SC_MPSG_L1: return "MPSG.L1.ev";
    case SC_MPSG_L0: return "MPSG.L0.ev";
    case SC_MPSG_EX_L1: return "MPSG.exL1.ev";
    case SC_MPSG_EX_L0: return "MPSG.exL0.ev";
    }
    return "base";
}

// ---------------------------------------------------------------------------
// Output Verification & vs_sar_prepare
// ---------------------------------------------------------------------------

static void verify_sar_outputs(const sarvs_state *st, const float *out0,
                               const float *out1, const double *ref0,
                               const double *ref1, int *pass, char *msg,
                               size_t msg_sz)
{
    double rl0 = 0.0, ma0 = 0.0;
    int ok0 = 0;
    if (st->kind == SVS_HETERO_RC) {
        const size_t n = (size_t)st->rc_p.n_az * st->out_len * 2u;
        check_f32_strict(out0, ref0, n, 1.0e-4, 1.0e-3, &ok0, &rl0, &ma0);
        *pass = ok0;
        snprintf(msg, msg_sz, "rel=%.2e max=%.2e", rl0, ma0);
    } else if (st->kind == SVS_HETERO_BP || st->kind == SVS_GPU_BP) {
        const size_t n = (size_t)st->bp_p.ny * st->bp_p.nx * 2u;
        check_f32_strict(out0, ref0, n, 1.0e-3, 5.0e-3, &ok0, &rl0, &ma0);
        *pass = ok0;
        snprintf(msg, msg_sz, "rel=%.2e max=%.2e", rl0, ma0);
    } else if (st->kind == SVS_GPU_OK) {
        const size_t n = (size_t)st->ok_p.n_az * st->ok_p.n_range * 2u;
        check_f32_strict(out0, ref0, n, 5.0e-4, 5.0e-3, &ok0, &rl0, &ma0);
        *pass = ok0;
        snprintf(msg, msg_sz, "rel=%.2e max=%.2e", rl0, ma0);
    } else if (st->kind == SVS_GPU_PGA) {
        const size_t n = (size_t)st->pga_p.n_az * st->pga_p.n_range * 2u;
        check_f32_strict(out0, ref0, n, 1.0e-3, 1.0e-2, &ok0, &rl0, &ma0);
        *pass = ok0;
        snprintf(msg, msg_sz, "rel=%.2e max=%.2e", rl0, ma0);
    } else {
        const size_t n = (size_t)st->insar_p.ny * st->insar_p.nx;
        double rl1 = 0.0, ma1 = 0.0;
        int ok1 = 0;
        check_f32_strict(out0, ref0, n, 1.5e-3, 1.5e-2, &ok0, &rl0, &ma0);
        check_f32_strict(out1, ref1, n, 5.0e-4, 5.0e-3, &ok1, &rl1, &ma1);
        *pass = ok0 && ok1;
        snprintf(msg, msg_sz, "unw=%.2e coh=%.2e", rl0, rl1);
    }
}

bm_status vs_sar_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        memset(pair, 0, sizeof *pair);
        sarvs_kind kind;
        int want_dims = 2;
        if (strcmp(request->name, "sar.hetero.range_compress.f32") == 0) {
            kind = SVS_HETERO_RC;
            want_dims = 2;
        } else if (strcmp(request->name, "sar.hetero.backproject.f32") == 0) {
            kind = SVS_HETERO_BP;
            want_dims = 3;
        } else if (strcmp(request->name, "gpu.sar.backproject.f32") == 0) {
            kind = SVS_GPU_BP;
            want_dims = 3;
        } else if (strcmp(request->name, "gpu.sar.omega_k.f32") == 0) {
            kind = SVS_GPU_OK;
            want_dims = 2;
        } else if (strcmp(request->name, "gpu.sar.pga_autofocus.f32") == 0) {
            kind = SVS_GPU_PGA;
            want_dims = 3;
        } else if (strcmp(request->name, "sar.hetero.insar_unwrap.f32") == 0) {
            kind = SVS_HETERO_INSAR;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown sar case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1ull) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_RANGE;
            }
        }

        const uint32_t D0 = (uint32_t)request->dims[0];
        const uint32_t D1 = (uint32_t)request->dims[1];
        const uint32_t D2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 1u;

        // Validate domain-specific shape rules + 6 GiB memory ceiling up front
        uint64_t est_bytes = 0ull;
        if (kind == SVS_HETERO_RC) {
            const uint32_t nf = bm_sar_next_pow2(D1, BM_SAR_MIN_FFT);
            if (nf == 0u || nf > BM_SAR_MAX_FFT) {
                snprintf(message, message_size, "n_range=%u exceeds max FFT", D1);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)D0 * (uint64_t)D1 * 8ull * 8ull;
        } else if (kind == SVS_HETERO_BP || kind == SVS_GPU_BP) {
            const uint32_t nr_bp = 512u;
            est_bytes = (uint64_t)D0 * (uint64_t)D1 * 8ull * 10ull +
                        (uint64_t)D2 * (uint64_t)nr_bp * 8ull * 6ull;
        } else if (kind == SVS_GPU_OK) {
            if (!is_pow2_u32(D0) || !is_pow2_u32(D1) || D0 < BM_SAR_MIN_FFT ||
                D0 > BM_SAR_MAX_2D_FFT || D1 < BM_SAR_MIN_FFT ||
                D1 > BM_SAR_MAX_2D_FFT) {
                snprintf(message, message_size,
                         "omega_k needs power-of-2 dims in [%u, %u]",
                         BM_SAR_MIN_FFT, BM_SAR_MAX_2D_FFT);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)D0 * (uint64_t)D1 * 8ull * 18ull;
        } else if (kind == SVS_GPU_PGA) {
            if (!is_pow2_u32(D0) || D0 < BM_SAR_MIN_FFT ||
                D0 > BM_SAR_MAX_2D_FFT || D2 == 0u || D2 > BM_SAR_MAX_PGA_ITERS) {
                snprintf(message, message_size,
                         "pga needs pow2 n_az in [%u, %u] and iters in [1, %u]",
                         BM_SAR_MIN_FFT, BM_SAR_MAX_2D_FFT,
                         BM_SAR_MAX_PGA_ITERS);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)D0 * (uint64_t)D1 * 8ull * 12ull;
        } else {
            if (!is_pow2_u32(D0) || !is_pow2_u32(D1) || D0 < 32u ||
                D0 > BM_SAR_MAX_2D_FFT || D1 < 32u || D1 > BM_SAR_MAX_2D_FFT) {
                snprintf(message, message_size,
                         "insar_unwrap needs pow2 dims in [32, %u]",
                         BM_SAR_MAX_2D_FFT);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)D0 * (uint64_t)D1 * 4ull * 42ull;
        }
        if (est_bytes > SARVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "size exceeds 6 GiB memory budget (est %.2f GiB)",
                     (double)est_bytes / (double)(1ull << 30));
            return BM_ERR_MEMORY;
        }

        bm_status ms = svs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        sarvs_state *st = (sarvs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->d0 = D0;
        st->d1 = D1;
        st->d2 = D2;

        const bm_sar_mode mode =
            (kind == SVS_HETERO_RC || kind == SVS_HETERO_BP ||
             kind == SVS_HETERO_INSAR)
                ? BM_SAR_HETERO
                : BM_SAR_GPU;
        ms = bm_gpu_sar_create((__bridge void *)g_svs_dev,
                               (__bridge void *)g_svs_q, mode, &st->ctx,
                               message, message_size);
        if (ms != BM_OK) {
            sarvs_release(st);
            return ms;
        }

        double *ref0 = NULL;
        double *ref1 = NULL;
        uint64_t seed = 0x5A414400ull ^ ((uint64_t)D0 << 24) ^
                        ((uint64_t)D1 << 12) ^ (uint64_t)D2 ^ (uint64_t)kind;
        dispatch_queue_t gq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        if (kind == SVS_HETERO_RC) {
            const uint32_t na = D0, nr = D1;
            uint32_t rl = nr >> 2u;
            if (rl < 16u) rl = nr < 16u ? nr : 16u;
            const uint32_t nf = bm_sar_next_pow2(nr, BM_SAR_MIN_FFT);
            const uint32_t ol = nr;
            st->ref_len = rl;
            st->n_fft = nf;
            st->out_len = ol;
            st->rc_p = (bm_sar_range_compress_params){
                na, nr, rl, nf, ol, BM_SAR_WIN_TAYLOR, 0u, 0u};

            const size_t raw_el = (size_t)na * nr * 2u;
            const size_t ref_el = (size_t)rl * 2u;
            const size_t out_el = (size_t)na * ol * 2u;
            st->o_in0 = alloc_shared(raw_el * 4u);
            st->o_in1 = alloc_shared(ref_el * 4u);
            st->o_out0 = alloc_shared(out_el * 4u);
            st->b_in0 = (float *)malloc(raw_el * 4u);
            st->b_in1 = (float *)malloc(ref_el * 4u);
            st->b_out0 = (float *)malloc(out_el * 4u);
            st->b_ws0 = (float *)malloc((size_t)nf * 4u);
            st->b_ws1 = (float *)malloc((size_t)nf * 4u);
            st->thr_f0 = (float *)malloc((size_t)SARVS_CPU_THREADS * nf * 4u);
            st->thr_f1 = (float *)malloc((size_t)SARVS_CPU_THREADS * nf * 4u);
            st->thr_f2 = (float *)malloc((size_t)SARVS_CPU_THREADS * nf * 4u);
            st->thr_f3 = (float *)malloc((size_t)SARVS_CPU_THREADS * nf * 4u);
            st->log2_r = log2_pow2_u32(nf);
            st->fft_r = vDSP_create_fftsetup((vDSP_Length)st->log2_r, kFFTRadix2);
            ref0 = (double *)malloc(out_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->b_in0 ||
                !st->b_in1 || !st->b_out0 || !st->b_ws0 || !st->b_ws1 ||
                !st->thr_f0 || !st->thr_f1 || !st->thr_f2 || !st->thr_f3 ||
                !st->fft_r || !ref0) {
                free(ref0); sarvs_release(st); return BM_ERR_MEMORY;
            }
            const float fs = 100.0e6f, bw = 40.0e6f;
            const float kr = bw / ((float)rl / fs);
            if (bm_sar_gen_lfm_chirp_f32(st->b_in1, rl, kr, fs) != BM_OK) {
                free(ref0); sarvs_release(st); return BM_ERR_ARG;
            }
            for (size_t i = 0u; i < raw_el; i++) {
                st->b_in0[i] = (float)(0.25 * rng_sym(&seed));
            }
            for (uint32_t a = 0u; a < na; a++) {
                const uint32_t tgt = (nr >> 2u) + ((a * 7u) % (nr >> 1u));
                if (tgt + rl <= nr) {
                    float *row = st->b_in0 + ((size_t)a * nr + tgt) * 2u;
                    for (uint32_t i = 0u; i < rl; i++) {
                        row[2u * i] += 2.0f * st->b_in1[2u * i];
                        row[2u * i + 1u] += 2.0f * st->b_in1[2u * i + 1u];
                    }
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, raw_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, ref_el * 4u);

            st->mg_in0 = alloc_shared(raw_el * 4u);
            st->mg_in1 = alloc_shared(ref_el * 4u);
            st->mg_out0 = alloc_shared(out_el * 4u);
            if (st->mg_in0 && st->mg_in1 && st->mg_out0) {
                memcpy(st->mg_in0.contents, st->b_in0, raw_el * 4u);
                memcpy(st->mg_in1.contents, st->b_in1, ref_el * 4u);
                st->has_mpsg = build_mpsg_rc(st);
            }

            // Pure-double reference
            double *hr = (double *)calloc(nf, sizeof(double));
            double *hi = (double *)calloc(nf, sizeof(double));
            if (!hr || !hi) {
                free(hr); free(hi); free(ref0); sarvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < rl; i++) {
                const double w = eval_win_f64(st->rc_p.window, i, rl);
                hr[i] = (double)st->b_in1[2u * i] * w;
                hi[i] = (double)st->b_in1[2u * i + 1u] * w;
            }
            ref_fft_1d_f64(hr, hi, nf, 0);
            for (uint32_t i = 0u; i < nf; i++) {
                hr[i] /= (double)nf;
                hi[i] = -hi[i] / (double)nf;
            }
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
                const uint32_t hi_a = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
                double *xr = (double *)malloc(nf * sizeof(double));
                double *xi = (double *)malloc(nf * sizeof(double));
                for (uint32_t a = lo; a < hi_a; a++) {
                    memset(xr, 0, nf * sizeof(double));
                    memset(xi, 0, nf * sizeof(double));
                    const float *row = st->b_in0 + (size_t)a * nr * 2u;
                    for (uint32_t i = 0u; i < nr; i++) {
                        xr[i] = row[2u * i];
                        xi[i] = row[2u * i + 1u];
                    }
                    ref_fft_1d_f64(xr, xi, nf, 0);
                    for (uint32_t i = 0u; i < nf; i++) {
                        const double ar = xr[i], ai = xi[i];
                        xr[i] = ar * hr[i] - ai * hi[i];
                        xi[i] = ar * hi[i] + ai * hr[i];
                    }
                    ref_fft_1d_f64(xr, xi, nf, 1);
                    for (uint32_t i = 0u; i < ol; i++) {
                        ref0[((size_t)a * ol + i) * 2u] = xr[i];
                        ref0[((size_t)a * ol + i) * 2u + 1u] = xi[i];
                    }
                }
                free(xr);
                free(xi);
            });
            free(hr);
            free(hi);
        } else if (kind == SVS_HETERO_BP || kind == SVS_GPU_BP) {
            const uint32_t ny = D0, nx = D1, na = D2, nr = 512u;
            st->n_range_bp = nr;
            const float dx_g = 0.5f, dy_g = 0.5f;
            const float x0 = -0.5f * (float)nx * dx_g;
            const float y0 = -0.5f * (float)ny * dy_g;
            // UHF/P-band SAR geometry (R ~ 250..790 m, fc = 300 MHz -> alpha = 2 cyc/m)
            // with full swath [200 m, 966.5 m] so zero pixels clip on u = nr-1!
            st->bp_p = (bm_sar_backproject_params){
                ny,     nx,      na,      nr,     x0,
                y0,     0.0f,    dx_g,    dy_g,   200.0f,
                1.5f,   300.0e6f, 0.0f,   500.0f, BM_SAR_INTERP_CUBIC,
                0u,     0u};

            const size_t rc_el = (size_t)na * nr * 2u;
            const size_t pos_el = (size_t)na * 3u;
            const size_t dem_el = (size_t)ny * nx;
            const size_t slc_el = (size_t)ny * nx * 2u;
            st->o_in0 = alloc_shared(rc_el * 4u);
            st->o_in1 = alloc_shared(pos_el * 4u);
            st->o_in2 = alloc_shared(dem_el * 4u);
            st->o_out0 = alloc_shared(slc_el * 4u);
            st->b_in0 = (float *)malloc(rc_el * 4u);
            st->b_in1 = (float *)malloc(pos_el * 4u);
            st->b_in2 = (float *)malloc(dem_el * 4u);
            st->b_out0 = (float *)malloc(slc_el * 4u);
            st->thr_f0 = (float *)malloc((size_t)SARVS_CPU_THREADS * nx * 4u);
            st->thr_f1 = (float *)malloc((size_t)SARVS_CPU_THREADS * nx * 4u);
            st->thr_f2 = (float *)malloc((size_t)SARVS_CPU_THREADS * nx * 4u);
            st->thr_f3 = (float *)malloc((size_t)SARVS_CPU_THREADS * nx * 4u);
            ref0 = (double *)malloc(slc_el * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->thr_f0 || !st->thr_f1 || !st->thr_f2 || !st->thr_f3 ||
                !ref0) {
                free(ref0); sarvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < na; k++) {
                const double u = ((double)k - 0.5 * (double)(na - 1u)) / (double)na;
                st->b_in1[3u * k] = (float)(120.0 * u + 3.0 * sin(4.0 * u));
                st->b_in1[3u * k + 1u] = (float)(-400.0 + 8.0 * cos(3.0 * u));
                st->b_in1[3u * k + 2u] = (float)(300.0 + 5.0 * sin(2.0 * u));
            }
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    st->b_in2[(size_t)y * nx + x] =
                        (float)(12.0 * sin(0.03 * (double)x) * cos(0.03 * (double)y));
                }
            }
            for (size_t i = 0u; i < rc_el; i++) {
                st->b_in0[i] = (float)(0.5 * rng_sym(&seed));
            }
            memcpy(st->o_in0.contents, st->b_in0, rc_el * 4u);
            memcpy(st->o_in1.contents, st->b_in1, pos_el * 4u);
            memcpy(st->o_in2.contents, st->b_in2, dem_el * 4u);

            st->mg_in0 = alloc_shared(64u);
            st->mg_in2 = alloc_shared(dem_el * 4u);
            st->mg_out0 = alloc_shared(slc_el * 4u);
            if (st->mg_in0 && st->mg_in2 && st->mg_out0) {
                memcpy(st->mg_in2.contents, st->b_in2, dem_el * 4u);
                st->has_mpsg = build_mpsg_bp(st);
            }

            // Pure-double TDBP reference across 10 cores
            const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
            const double alpha = 2.0 * (double)st->bp_p.f_carrier / cl;
            const double r0_d = (double)st->bp_p.r0, dr_d = (double)st->bp_p.dr;
            const double rr_d = (double)st->bp_p.r_ref;
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
                for (uint32_t y = lo; y < hi; y++) {
                    const double gy = (double)y0 + (double)y * (double)dy_g;
                    for (uint32_t x = 0u; x < nx; x++) {
                        const double gx = (double)x0 + (double)x * (double)dx_g;
                        const double gz = (double)st->b_in2[(size_t)y * nx + x];
                        double sr = 0.0, si = 0.0;
                        for (uint32_t k = 0u; k < na; k++) {
                            const double dx = (double)st->b_in1[3u * k] - gx;
                            const double dy = (double)st->b_in1[3u * k + 1u] - gy;
                            const double dz = (double)st->b_in1[3u * k + 2u] - gz;
                            const double R = sqrt(dx * dx + dy * dy + dz * dz);
                            const double u = (R - r0_d) / dr_d;
                            if (u < 0.0 || u > (double)(nr - 1u)) continue;
                            const double fl = floor(u);
                            const int i0 = (int)fl;
                            const double t = u - fl, t2 = t * t, t3 = t2 * t;
                            const double ws[4] = {-0.5 * t + t2 - 0.5 * t3,
                                                  1.0 - 2.5 * t2 + 1.5 * t3,
                                                  0.5 * t + 2.0 * t2 - 1.5 * t3,
                                                  -0.5 * t2 + 0.5 * t3};
                            const float *rk = st->b_in0 + (size_t)k * nr * 2u;
                            double vr = 0.0, vi = 0.0;
                            for (int m = -1; m <= 2; m++) {
                                int idx = i0 + m;
                                if (idx >= 0 && idx < (int)nr) {
                                    vr += ws[m + 1] * (double)rk[2u * (uint32_t)idx];
                                    vi += ws[m + 1] * (double)rk[2u * (uint32_t)idx + 1u];
                                }
                            }
                            const double cyc = alpha * (R - rr_d);
                            const double ph = SARVS_TWO_PI * (cyc - rint(cyc));
                            const double cs = cos(ph), sn = sin(ph);
                            sr += vr * cs - vi * sn;
                            si += vr * sn + vi * cs;
                        }
                        ref0[((size_t)y * nx + x) * 2u] = sr;
                        ref0[((size_t)y * nx + x) * 2u + 1u] = si;
                    }
                }
            });
        } else if (kind == SVS_GPU_OK) {
            const uint32_t na = D0, nr = D1;
            const uint32_t mx_d = na > nr ? na : nr;
            st->ok_p = (bm_sar_omega_k_params){
                na,     nr,     0.5f,   0.5f, 300.0f, 0.0f,
                0.75e9f, 0.0f,  0.05f,  BM_SAR_INTERP_CUBIC, 0u, 0u};
            const size_t n = (size_t)na * nr;
            st->o_in0 = alloc_shared(n * 8u);
            st->o_out0 = alloc_shared(n * 8u);
            st->b_in0 = (float *)malloc(n * 8u);
            st->b_out0 = (float *)malloc(n * 8u);
            st->b_ws0 = (float *)malloc(n * 4u);
            st->b_ws1 = (float *)malloc(n * 4u);
            st->b_ws2 = (float *)malloc(n * 4u);
            st->b_ws3 = (float *)malloc(n * 4u);
            st->thr_f0 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f1 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f2 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f3 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->log2_r = log2_pow2_u32(nr);
            st->log2_a = log2_pow2_u32(na);
            st->fft_r = vDSP_create_fftsetup((vDSP_Length)st->log2_r, kFFTRadix2);
            st->fft_a = vDSP_create_fftsetup((vDSP_Length)st->log2_a, kFFTRadix2);
            ref0 = (double *)malloc(n * 2u * sizeof(double));
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0 ||
                !st->b_ws0 || !st->b_ws1 || !st->b_ws2 || !st->b_ws3 ||
                !st->thr_f0 || !st->thr_f1 || !st->thr_f2 || !st->thr_f3 ||
                !st->fft_r || !st->fft_a || !ref0) {
                free(ref0); sarvs_release(st); return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < n * 2u; i++) {
                st->b_in0[i] = (float)(0.5 * rng_sym(&seed));
            }
            memcpy(st->o_in0.contents, st->b_in0, n * 8u);

            st->mg_in0 = alloc_shared(n * 8u);
            st->mg_out0 = alloc_shared(n * 8u);
            if (st->mg_in0 && st->mg_out0) {
                memcpy(st->mg_in0.contents, st->b_in0, n * 8u);
                st->has_mpsg = build_mpsg_ok(st);
            }

            // Pure-double Omega-K reference across 10 cores
            double *dre = (double *)malloc(n * sizeof(double));
            double *dim = (double *)malloc(n * sizeof(double));
            if (!dre || !dim) {
                free(dre); free(dim); free(ref0); sarvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < n; i++) {
                dre[i] = st->b_in0[2u * i];
                dim[i] = st->b_in0[2u * i + 1u];
            }
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
                for (uint32_t a = lo; a < hi; a++) {
                    ref_fft_1d_f64(dre + (size_t)a * nr, dim + (size_t)a * nr, nr, 0);
                }
            });
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
                double *cr = (double *)malloc(na * sizeof(double));
                double *ci = (double *)malloc(na * sizeof(double));
                for (uint32_t r = lo; r < hi; r++) {
                    for (uint32_t a = 0u; a < na; a++) {
                        cr[a] = dre[(size_t)a * nr + r];
                        ci[a] = dim[(size_t)a * nr + r];
                    }
                    ref_fft_1d_f64(cr, ci, na, 0);
                    for (uint32_t a = 0u; a < na; a++) {
                        dre[(size_t)a * nr + r] = cr[a];
                        dim[(size_t)a * nr + r] = ci[a];
                    }
                }
                free(cr);
                free(ci);
            });
            const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
            const double kr0 = 2.0 * SARVS_TWO_PI * (double)st->ok_p.f_carrier / cl;
            const double dkr = SARVS_TWO_PI / ((double)nr * (double)st->ok_p.dr);
            const double inv_dkr = 1.0 / dkr;
            const double dkx = SARVS_TWO_PI / ((double)na * (double)st->ok_p.dx_az);
            const double sq = (double)st->ok_p.squint_rad;
            const double kxc = kr0 * sin(sq), ky0 = kr0 * cos(sq);
            const double kx_span = (double)na * dkx;
            const double r_ref = (double)st->ok_p.r0 + 0.5 * (double)nr * (double)st->ok_p.dr;
            const double r_sh = r_ref - (double)st->ok_p.r0;
            const uint32_t half_r = nr >> 1u;
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)na * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)na * (tid + 1u)) / SARVS_CPU_THREADS);
                double *sr = (double *)malloc(nr * sizeof(double));
                double *si = (double *)malloc(nr * sizeof(double));
                for (uint32_t a = lo; a < hi; a++) {
                    const double raw_kx = dkx * (double)a;
                    const double kx = kxc + (raw_kx - kxc) - kx_span * rint((raw_kx - kxc) / kx_span);
                    const double kx2 = kx * kx;
                    double *rr = dre + (size_t)a * nr, *ri = dim + (size_t)a * nr;
                    for (uint32_t q = 0u; q < nr; q++) {
                        const int qs = (q < half_r) ? (int)q : ((int)q - (int)nr);
                        const double dk = dkr * (double)qs;
                        const double kr = kr0 + dk;
                        const uint32_t q_sh = (q + half_r) & (nr - 1u);
                        if (kr <= 0.0 || kr * kr <= kx2) {
                            sr[q_sh] = 0.0; si[q_sh] = 0.0;
                        } else {
                            const double kz = sqrt(kr * kr - kx2);
                            const double ph = r_ref * (kz - kr) + r_sh * dk;
                            const double cs = cos(ph), sn = sin(ph);
                            sr[q_sh] = rr[q] * cs - ri[q] * sn;
                            si[q_sh] = rr[q] * sn + ri[q] * cs;
                        }
                    }
                    for (uint32_t q = 0u; q < nr; q++) {
                        const int qs = (q < half_r) ? (int)q : ((int)q - (int)nr);
                        const double dk = dkr * (double)qs;
                        const double ky = ky0 + dk;
                        if (ky <= 0.0) { rr[q] = 0.0; ri[q] = 0.0; continue; }
                        const double kr_s = sqrt(ky * ky + kx2);
                        const double u = (kr_s - kr0) * inv_dkr + (double)half_r;
                        double vr = 0.0, vi = 0.0;
                        ref_cubic_c64(sr, si, nr, u, &vr, &vi);
                        const double cs = cos(-r_sh * dk), sn = sin(-r_sh * dk);
                        rr[q] = vr * cs - vi * sn;
                        ri[q] = vr * sn + vi * cs;
                    }
                    ref_fft_1d_f64(rr, ri, nr, 1);
                }
                free(sr);
                free(si);
            });
            const double inv_n = 1.0 / ((double)na * (double)nr);
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
                double *cr = (double *)malloc(na * sizeof(double));
                double *ci = (double *)malloc(na * sizeof(double));
                for (uint32_t r = lo; r < hi; r++) {
                    for (uint32_t a = 0u; a < na; a++) {
                        cr[a] = dre[(size_t)a * nr + r];
                        ci[a] = dim[(size_t)a * nr + r];
                    }
                    ref_fft_1d_f64(cr, ci, na, 1);
                    for (uint32_t a = 0u; a < na; a++) {
                        ref0[((size_t)a * nr + r) * 2u] = cr[a] * inv_n;
                        ref0[((size_t)a * nr + r) * 2u + 1u] = ci[a] * inv_n;
                    }
                }
                free(cr);
                free(ci);
            });
            free(dre);
            free(dim);
        } else if (kind == SVS_GPU_PGA) {
            const uint32_t na = D0, nr = D1, nit = D2, half_a = na >> 1u;
            st->pga_p = (bm_sar_pga_params){na, nr, nit, 0u, 0u, 0.0f, 0u, 0u};
            const size_t n = (size_t)na * nr;
            st->o_in0 = alloc_shared(n * 8u);
            st->o_out0 = alloc_shared(n * 8u);
            st->b_in0 = (float *)malloc(n * 8u);
            st->b_out0 = (float *)malloc(n * 8u);
            st->b_ws0 = (float *)malloc(n * 4u);
            st->b_ws1 = (float *)malloc(n * 4u);
            st->b_ws2 = (float *)malloc((size_t)nr * sizeof(uint32_t));
            st->b_ws3 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            st->b_ws4 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            st->b_ws5 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            st->b_ws6 = (float *)malloc((size_t)na * 2u * sizeof(float));
            st->thr_f0 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * 4u);
            st->thr_f1 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * 4u);
            st->thr_f2 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * 4u);
            st->thr_f3 = (float *)malloc((size_t)SARVS_CPU_THREADS * na * 4u);
            st->log2_a = log2_pow2_u32(na);
            st->fft_a = vDSP_create_fftsetup((vDSP_Length)st->log2_a, kFFTRadix2);
            ref0 = (double *)malloc(n * 2u * sizeof(double));
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0 ||
                !st->b_ws0 || !st->b_ws1 || !st->b_ws2 || !st->b_ws3 ||
                !st->b_ws4 || !st->b_ws5 || !st->b_ws6 || !st->thr_f0 ||
                !st->thr_f1 || !st->thr_f2 || !st->thr_f3 || !st->fft_a ||
                !ref0) {
                free(ref0); sarvs_release(st); return BM_ERR_MEMORY;
            }
            // Synthesize point scatterers + mild clutter blurred by quadratic+cubic+sin phase error
            double *phi_t = (double *)malloc(na * sizeof(double));
            double *re_l = (double *)malloc(na * sizeof(double));
            double *im_l = (double *)malloc(na * sizeof(double));
            if (!phi_t || !re_l || !im_l) {
                free(phi_t); free(re_l); free(im_l); free(ref0);
                sarvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t m = 0u; m < na; m++) {
                const double u = ((double)m - (double)half_a) / (double)half_a;
                phi_t[m] = 6.0 * u * u + 2.0 * u * u * u + 1.2 * sin(2.0 * SARVS_PI * u);
            }
            for (uint32_t r = 0u; r < nr; r++) {
                const uint32_t apk = (uint32_t)(sm64(&seed) % na);
                const double amp = 8.0 + 4.0 * rng_u01(&seed);
                const double ph0 = SARVS_TWO_PI * rng_u01(&seed);
                for (uint32_t a = 0u; a < na; a++) {
                    re_l[a] = 0.03 * rng_gauss(&seed);
                    im_l[a] = 0.03 * rng_gauss(&seed);
                }
                re_l[apk] += amp * cos(ph0);
                im_l[apk] += amp * sin(ph0);
                ref_fft_1d_f64(re_l, im_l, na, 0);
                for (uint32_t m = 0u; m < na; m++) {
                    const uint32_t k = (m + half_a) & (na - 1u);
                    const double cs = cos(phi_t[m]), sn = sin(phi_t[m]);
                    const double ar = re_l[k], ai = im_l[k];
                    re_l[k] = ar * cs - ai * sn;
                    im_l[k] = ar * sn + ai * cs;
                }
                ref_fft_1d_f64(re_l, im_l, na, 1);
                for (uint32_t a = 0u; a < na; a++) {
                    st->b_in0[((size_t)a * nr + r) * 2u] = (float)(re_l[a] / (double)na);
                    st->b_in0[((size_t)a * nr + r) * 2u + 1u] = (float)(im_l[a] / (double)na);
                }
            }
            free(phi_t); free(re_l); free(im_l);
            memcpy(st->o_in0.contents, st->b_in0, n * 8u);

            st->mg_in0 = alloc_shared(n * 8u);
            st->mg_out0 = alloc_shared(n * 8u);
            if (st->mg_in0 && st->mg_out0) {
                memcpy(st->mg_in0.contents, st->b_in0, n * 8u);
                st->has_mpsg = build_mpsg_pga(st);
            }

            // Pure-double PGA reference across 10 cores
            double *wre = (double *)malloc(n * sizeof(double));
            double *wim = (double *)malloc(n * sizeof(double));
            uint32_t *pk_d = (uint32_t *)malloc(nr * sizeof(uint32_t));
            if (!wre || !wim || !pk_d) {
                free(wre); free(wim); free(pk_d); free(ref0);
                sarvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t r = 0u; r < nr; r++) {
                for (uint32_t a = 0u; a < na; a++) {
                    wre[(size_t)r * na + a] = st->b_in0[((size_t)a * nr + r) * 2u];
                    wim[(size_t)r * na + a] = st->b_in0[((size_t)a * nr + r) * 2u + 1u];
                }
            }
            const uint32_t init_h = na >> 2u;
            uint32_t min_h = na >> 3u;
            if (min_h > 8u) min_h = 8u;
            if (min_h < 2u) min_h = 2u;
            uint32_t prev_hw = init_h;
            const double m_bar = 0.5 * (double)(na - 1u);
            const double sum_dm2 = (double)na * ((double)na * (double)na - 1.0) / 12.0;
            const uint32_t mask = na - 1u;
            double *prof_t = (double *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            double *cr_t = (double *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            double *ci_t = (double *)malloc((size_t)SARVS_CPU_THREADS * na * sizeof(double));
            if (!prof_t || !cr_t || !ci_t) {
                free(prof_t); free(cr_t); free(ci_t);
                free(wre); free(wim); free(pk_d); free(ref0);
                sarvs_release(st); return BM_ERR_MEMORY;
            }
            double prof_s[4096], ph_s[4096], cmp_r[4096], cmp_i[4096];
            for (uint32_t it = 0u; it < nit; it++) {
                dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
                    double *mp = prof_t + tid * (size_t)na;
                    memset(mp, 0, na * sizeof(double));
                    for (uint32_t r = lo; r < hi; r++) {
                        const double *rr = wre + (size_t)r * na, *ri = wim + (size_t)r * na;
                        uint32_t ba = 0u; double bp = -1.0;
                        for (uint32_t a = 0u; a < na; a++) {
                            double pv = rr[a] * rr[a] + ri[a] * ri[a];
                            if (pv > bp) { bp = pv; ba = a; }
                        }
                        pk_d[r] = ba;
                        for (uint32_t a = 0u; a < na; a++) {
                            uint32_t sa = (a + ba) & mask;
                            mp[a] += rr[sa] * rr[sa] + ri[sa] * ri[sa];
                        }
                    }
                });
                for (uint32_t a = 0u; a < na; a++) {
                    double s = 0.0;
                    for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) s += prof_t[(size_t)t * na + a];
                    prof_s[a] = s;
                }
                double p_fl = 0.0;
                const uint32_t q1 = na >> 2u, q3 = q1 + half_a;
                for (uint32_t a = q1; a < q3; a++) p_fl += prof_s[a];
                p_fl /= (double)(q3 - q1);
                const double thr = fmax(0.02 * prof_s[0u], 3.0 * p_fl);
                uint32_t h_cap = (it == 0u) ? init_h : (prev_hw > min_h ? (uint32_t)((prev_hw * 4u) / 5u) : min_h);
                if (it > 0u && h_cap == prev_hw && h_cap > min_h) h_cap--;
                if (h_cap < min_h) h_cap = min_h;
                uint32_t h_fl = (it < 31u) ? (init_h >> it) : min_h;
                if (h_fl < min_h) h_fl = min_h;
                uint32_t h_meas = h_fl;
                if (prof_s[0u] > 0.0) {
                    for (uint32_t d = h_cap; d >= 1u; d--) {
                        if (0.5 * (prof_s[d] + prof_s[na - d]) > thr) { h_meas = (3u * d + 1u) >> 1u; break; }
                        if (d == 1u) break;
                    }
                }
                uint32_t hw = h_meas < h_fl ? h_fl : h_meas;
                if (hw > h_cap) hw = h_cap;
                if (hw > prev_hw) hw = prev_hw;
                prev_hw = hw;
                dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
                    double *cr = cr_t + tid * (size_t)na, *ci = ci_t + tid * (size_t)na;
                    memset(cr, 0, na * sizeof(double)); memset(ci, 0, na * sizeof(double));
                    double *br = (double *)malloc(na * sizeof(double));
                    double *bi = (double *)malloc(na * sizeof(double));
                    for (uint32_t r = lo; r < hi; r++) {
                        const double *rr = wre + (size_t)r * na, *ri = wim + (size_t)r * na;
                        const uint32_t pk = pk_d[r];
                        for (uint32_t a = 0u; a < na; a++) {
                            const uint32_t dist = (a <= half_a) ? a : (na - a);
                            if (dist <= hw) { uint32_t sa = (a + pk) & mask; br[a] = rr[sa]; bi[a] = ri[sa]; }
                            else { br[a] = 0.0; bi[a] = 0.0; }
                        }
                        ref_fft_1d_f64(br, bi, na, 0);
                        for (uint32_t m = 0u; m + 1u < na; m++) {
                            uint32_t k0 = (m + half_a) & mask, k1 = (m + 1u + half_a) & mask;
                            cr[m] += br[k1] * br[k0] + bi[k1] * bi[k0];
                            ci[m] += bi[k1] * br[k0] - br[k1] * bi[k0];
                        }
                    }
                    free(br); free(bi);
                });
                ph_s[0u] = 0.0;
                for (uint32_t m = 0u; m + 1u < na; m++) {
                    double cr = 0.0, ci = 0.0;
                    for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) {
                        cr += cr_t[(size_t)t * na + m]; ci += ci_t[(size_t)t * na + m];
                    }
                    ph_s[m + 1u] = ph_s[m] + ((cr == 0.0 && ci == 0.0) ? 0.0 : atan2(ci, cr));
                }
                double mp = 0.0, ns = 0.0;
                for (uint32_t m = 0u; m < na; m++) mp += ph_s[m];
                mp /= (double)na;
                for (uint32_t m = 0u; m < na; m++) ns += ((double)m - m_bar) * (ph_s[m] - mp);
                const double sl = ns / sum_dm2;
                for (uint32_t m = 0u; m < na; m++) {
                    const double dp = (ph_s[m] - mp) - sl * ((double)m - m_bar);
                    uint32_t k = (m + half_a) & mask;
                    cmp_r[k] = cos(-dp) / (double)na;
                    cmp_i[k] = sin(-dp) / (double)na;
                }
                const double *cmp_rp = cmp_r, *cmp_ip = cmp_i;
                dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)nr * tid) / SARVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)nr * (tid + 1u)) / SARVS_CPU_THREADS);
                    for (uint32_t r = lo; r < hi; r++) {
                        double *rr = wre + (size_t)r * na, *ri = wim + (size_t)r * na;
                        ref_fft_1d_f64(rr, ri, na, 0);
                        for (uint32_t k = 0u; k < na; k++) {
                            double ar = rr[k], ai = ri[k];
                            rr[k] = ar * cmp_rp[k] - ai * cmp_ip[k];
                            ri[k] = ar * cmp_ip[k] + ai * cmp_rp[k];
                        }
                        ref_fft_1d_f64(rr, ri, na, 1);
                    }
                });
            }
            for (uint32_t a = 0u; a < na; a++) {
                for (uint32_t r = 0u; r < nr; r++) {
                    ref0[((size_t)a * nr + r) * 2u] = wre[(size_t)r * na + a];
                    ref0[((size_t)a * nr + r) * 2u + 1u] = wim[(size_t)r * na + a];
                }
            }
            free(wre); free(wim); free(pk_d); free(prof_t); free(cr_t); free(ci_t);
        } else {
            // SVS_HETERO_INSAR
            const uint32_t ny = D0, nx = D1, n_pix = ny * nx;
            const uint32_t P = 32u, hp = P >> 1u;
            const uint32_t mx_d = nx > ny ? nx : ny;
            st->insar_p = (bm_sar_insar_params){
                ny, nx, 2u, 2u, 0.5f, P, 8u, 1.0e-12f, 0.05f, 0u,
                BM_SAR_FLAG_INSAR_FIXED_ITERS};
            st->o_in0 = alloc_shared((size_t)n_pix * 8u);
            st->o_in1 = alloc_shared((size_t)n_pix * 8u);
            st->o_out0 = alloc_shared((size_t)n_pix * 4u);
            st->o_out1 = alloc_shared((size_t)n_pix * 4u);
            st->b_in0 = (float *)malloc((size_t)n_pix * 8u);
            st->b_in1 = (float *)malloc((size_t)n_pix * 8u);
            st->b_out0 = (float *)malloc((size_t)n_pix * 4u);
            st->b_out1 = (float *)malloc((size_t)n_pix * 4u);
            st->b_ws0 = (float *)malloc((size_t)n_pix * 8u);
            st->b_ws1 = (float *)malloc((size_t)n_pix * 8u);
            st->b_ws2 = (float *)malloc((size_t)n_pix * 4u);
            st->b_ws3 = (float *)malloc((size_t)n_pix * 4u);
            st->b_ws4 = (float *)malloc((size_t)n_pix * 4u);
            st->b_ws5 = (float *)malloc((size_t)n_pix * 4u);
            st->b_ws6 = (float *)malloc((size_t)n_pix * 12u);
            st->thr_f0 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f1 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f2 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->thr_f3 = (float *)malloc((size_t)SARVS_CPU_THREADS * mx_d * 4u);
            st->b_dct_re_x = (float *)malloc((size_t)(nx >> 1u) * 4u);
            st->b_dct_im_x = (float *)malloc((size_t)(nx >> 1u) * 4u);
            st->b_half_re_x = (float *)malloc((size_t)(nx >> 1u) * 4u);
            st->b_half_im_x = (float *)malloc((size_t)(nx >> 1u) * 4u);
            st->b_dct_re_y = (float *)malloc((size_t)(ny >> 1u) * 4u);
            st->b_dct_im_y = (float *)malloc((size_t)(ny >> 1u) * 4u);
            st->b_half_re_y = (float *)malloc((size_t)(ny >> 1u) * 4u);
            st->b_half_im_y = (float *)malloc((size_t)(ny >> 1u) * 4u);
            st->b_hann_p = (float *)malloc((size_t)P * 4u);
            st->b_gold_wsum = (float *)calloc(n_pix, sizeof(float));
            st->b_ev_2d = (float *)malloc((size_t)n_pix * 4u);
            st->log2_p = log2_pow2_u32(P);
            st->log2_dx = log2_pow2_u32(nx >> 1u);
            st->log2_dy = log2_pow2_u32(ny >> 1u);
            st->fft_p = vDSP_create_fftsetup((vDSP_Length)st->log2_p, kFFTRadix2);
            st->fft_dx = vDSP_create_fftsetup((vDSP_Length)st->log2_dx, kFFTRadix2);
            st->fft_dy = vDSP_create_fftsetup((vDSP_Length)st->log2_dy, kFFTRadix2);
            ref0 = (double *)malloc((size_t)n_pix * sizeof(double));
            ref1 = (double *)malloc((size_t)n_pix * sizeof(double));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->b_ws0 || !st->b_ws1 || !st->b_ws2 || !st->b_ws3 ||
                !st->b_ws4 || !st->b_ws5 || !st->b_ws6 || !st->thr_f0 ||
                !st->thr_f1 || !st->thr_f2 || !st->thr_f3 || !st->b_dct_re_x ||
                !st->b_dct_im_x || !st->b_half_re_x || !st->b_half_im_x ||
                !st->b_dct_re_y || !st->b_dct_im_y || !st->b_half_re_y ||
                !st->b_half_im_y || !st->b_hann_p || !st->b_gold_wsum ||
                !st->b_ev_2d || !st->fft_p || !st->fft_dx || !st->fft_dy ||
                !ref0 || !ref1) {
                free(ref0); free(ref1); sarvs_release(st); return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < (nx >> 1u); k++) {
                double ad = -SARVS_PI * (double)k / (2.0 * (double)nx);
                double ah = -SARVS_TWO_PI * (double)k / (double)nx;
                st->b_dct_re_x[k] = (float)cos(ad); st->b_dct_im_x[k] = (float)sin(ad);
                st->b_half_re_x[k] = (float)cos(ah); st->b_half_im_x[k] = (float)sin(ah);
            }
            for (uint32_t k = 0u; k < (ny >> 1u); k++) {
                double ad = -SARVS_PI * (double)k / (2.0 * (double)ny);
                double ah = -SARVS_TWO_PI * (double)k / (double)ny;
                st->b_dct_re_y[k] = (float)cos(ad); st->b_dct_im_y[k] = (float)sin(ad);
                st->b_half_re_y[k] = (float)cos(ah); st->b_half_im_y[k] = (float)sin(ah);
            }
            for (uint32_t i = 0u; i < P; i++) {
                st->b_hann_p[i] = (float)(0.5 - 0.5 * cos(SARVS_TWO_PI * ((double)i + 0.5) / (double)P));
            }
            const uint32_t npy = (ny - P) / hp + 1u, npx = (nx - P) / hp + 1u;
            for (uint32_t py = 0u; py < npy; py++) {
                for (uint32_t px = 0u; px < npx; px++) {
                    for (uint32_t j = 0u; j < P; j++) {
                        for (uint32_t i = 0u; i < P; i++) {
                            st->b_gold_wsum[(size_t)(py * hp + j) * nx + (px * hp + i)] +=
                                st->b_hann_p[j] * st->b_hann_p[i];
                        }
                    }
                }
            }
            for (uint32_t i = 0u; i < n_pix; i++) {
                st->b_gold_wsum[i] =
                    st->b_gold_wsum[i] > 1.0e-12f ? (1.0f / st->b_gold_wsum[i]) : 0.0f;
            }
            for (uint32_t y = 0u; y < ny; y++) {
                const double sy = sin(SARVS_PI * (double)y / (2.0 * (double)ny));
                const double ey = 4.0 * sy * sy;
                for (uint32_t x = 0u; x < nx; x++) {
                    if (x == 0u && y == 0u) {
                        st->b_ev_2d[0u] = 0.0f;
                    } else {
                        const double sx = sin(SARVS_PI * (double)x / (2.0 * (double)nx));
                        st->b_ev_2d[(size_t)y * nx + x] = (float)(1.0 / (ey + 4.0 * sx * sx));
                    }
                }
            }
            // Synthesize correlated SLC pair with smooth > 8*pi topographic phase + mild speckle
            for (uint32_t y = 0u; y < ny; y++) {
                const double yn = ((double)y - 0.5 * (double)ny) / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    const double xn = ((double)x - 0.5 * (double)nx) / (double)nx;
                    const double phi =
                        24.0 * exp(-6.0 * (xn * xn + yn * yn)) +
                        4.0 * sin(SARVS_TWO_PI * xn) * cos(SARVS_TWO_PI * yn);
                    const double a1 = 0.8 + 0.4 * rng_u01(&seed);
                    const double p0 = SARVS_TWO_PI * rng_u01(&seed);
                    const double r1 = a1 * cos(p0), i1 = a1 * sin(p0);
                    const double cs = cos(-phi), sn = sin(-phi);
                    const double r2 = (r1 * cs - i1 * sn) + 0.12 * rng_gauss(&seed);
                    const double i2 = (r1 * sn + i1 * cs) + 0.12 * rng_gauss(&seed);
                    const size_t o = ((size_t)y * nx + x) * 2u;
                    st->b_in0[o] = (float)r1; st->b_in0[o + 1u] = (float)i1;
                    st->b_in1[o] = (float)r2; st->b_in1[o + 1u] = (float)i2;
                }
            }
            memcpy(st->o_in0.contents, st->b_in0, (size_t)n_pix * 8u);
            memcpy(st->o_in1.contents, st->b_in1, (size_t)n_pix * 8u);

            st->mg_in0 = alloc_shared((size_t)n_pix * 8u);
            st->mg_in1 = alloc_shared((size_t)n_pix * 8u);
            st->mg_out0 = alloc_shared((size_t)n_pix * 4u);
            st->mg_out1 = alloc_shared((size_t)n_pix * 4u);
            if (st->mg_in0 && st->mg_in1 && st->mg_out0 && st->mg_out1) {
                memcpy(st->mg_in0.contents, st->b_in0, (size_t)n_pix * 8u);
                memcpy(st->mg_in1.contents, st->b_in1, (size_t)n_pix * 8u);
                st->has_mpsg = build_mpsg_insar(st);
            }

            // Pure-double InSAR reference across 10 cores
            double *ir_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *ii_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *gr_d = (double *)calloc(n_pix, sizeof(double));
            double *gi_d = (double *)calloc(n_pix, sizeof(double));
            double *gw_d = (double *)calloc(n_pix, sizeof(double));
            double *wr_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *w_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *rhs_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *r_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *z_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *p_d = (double *)malloc((size_t)n_pix * sizeof(double));
            double *ap_d = (double *)malloc((size_t)n_pix * sizeof(double));
            if (!ir_d || !ii_d || !gr_d || !gi_d || !gw_d || !wr_d || !w_d ||
                !rhs_d || !r_d || !z_d || !p_d || !ap_d) {
                free(ir_d); free(ii_d); free(gr_d); free(gi_d); free(gw_d);
                free(wr_d); free(w_d); free(rhs_d); free(r_d); free(z_d);
                free(p_d); free(ap_d); free(ref0); free(ref1);
                sarvs_release(st); return BM_ERR_MEMORY;
            }
            const int ry_i = (int)st->insar_p.ml_ry, rx_i = (int)st->insar_p.ml_rx;
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
                for (uint32_t y = lo; y < hi; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        double ir = 0.0, ii = 0.0, p1 = 0.0, p2 = 0.0;
                        for (int dy = -ry_i; dy <= ry_i; dy++) {
                            int yy = (int)y + dy;
                            if (yy < 0) yy = 0;
                            if (yy >= (int)ny) yy = (int)ny - 1;
                            for (int dx = -rx_i; dx <= rx_i; dx++) {
                                int xx = (int)x + dx;
                                if (xx < 0) xx = 0;
                                if (xx >= (int)nx) xx = (int)nx - 1;
                                const size_t o = ((size_t)yy * nx + (size_t)xx) * 2u;
                                double a1 = st->b_in0[o], b1 = st->b_in0[o + 1u];
                                double a2 = st->b_in1[o], b2 = st->b_in1[o + 1u];
                                ir += a1 * a2 + b1 * b2;
                                ii += b1 * a2 - a1 * b2;
                                p1 += a1 * a1 + b1 * b1;
                                p2 += a2 * a2 + b2 * b2;
                            }
                        }
                        const size_t idx = (size_t)y * nx + x;
                        ir_d[idx] = ir; ii_d[idx] = ii;
                        const double den = sqrt(p1 * p2);
                        double c = den > 0.0 ? hypot(ir, ii) / den : 0.0;
                        if (c > 1.0) c = 1.0;
                        ref1[idx] = c;
                        w_d[idx] = fmax(c * c, (double)st->insar_p.weight_floor);
                    }
                }
            });
            const double inv_p2 = 1.0 / ((double)P * (double)P);
            for (uint32_t cy = 0u; cy < 2u; cy++) {
                for (uint32_t cx = 0u; cx < 2u; cx++) {
                    const uint32_t ny_c = (npy > cy) ? ((npy - cy + 1u) >> 1u) : 0u;
                    const uint32_t nx_c = (npx > cx) ? ((npx - cx + 1u) >> 1u) : 0u;
                    const uint32_t nt = ny_c * nx_c;
                    if (nt == 0u) continue;
                    dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                        const uint32_t lo = (uint32_t)(((uint64_t)nt * tid) / SARVS_CPU_THREADS);
                        const uint32_t hi = (uint32_t)(((uint64_t)nt * (tid + 1u)) / SARVS_CPU_THREADS);
                        double tr[32 * 32], ti[32 * 32], cr[32], ci[32], mg[32 * 32], sm[32 * 32];
                        for (uint32_t k = lo; k < hi; k++) {
                            const uint32_t py = cy + 2u * (k / nx_c);
                            const uint32_t px = cx + 2u * (k % nx_c);
                            const uint32_t y0 = py * hp, x0 = px * hp;
                            for (uint32_t j = 0u; j < P; j++) {
                                const double hj = 0.5 - 0.5 * cos(SARVS_TWO_PI * ((double)j + 0.5) / (double)P);
                                for (uint32_t i = 0u; i < P; i++) {
                                    const double hi_w = 0.5 - 0.5 * cos(SARVS_TWO_PI * ((double)i + 0.5) / (double)P);
                                    const double w = hj * hi_w;
                                    const size_t idx = (size_t)(y0 + j) * nx + (x0 + i);
                                    tr[j * P + i] = ir_d[idx] * w;
                                    ti[j * P + i] = ii_d[idx] * w;
                                    gw_d[idx] += w;
                                }
                                ref_fft_1d_f64(tr + j * P, ti + j * P, P, 0);
                            }
                            for (uint32_t i = 0u; i < P; i++) {
                                for (uint32_t j = 0u; j < P; j++) { cr[j] = tr[j * P + i]; ci[j] = ti[j * P + i]; }
                                ref_fft_1d_f64(cr, ci, P, 0);
                                for (uint32_t j = 0u; j < P; j++) { tr[j * P + i] = cr[j]; ti[j * P + i] = ci[j]; }
                            }
                            for (uint32_t q = 0u; q < P * P; q++) mg[q] = hypot(tr[q], ti[q]);
                            double mm = 0.0;
                            const uint32_t pm = P - 1u;
                            for (uint32_t j = 0u; j < P; j++) {
                                const uint32_t jm = (j - 1u) & pm, jp = (j + 1u) & pm;
                                for (uint32_t i = 0u; i < P; i++) {
                                    const uint32_t im = (i - 1u) & pm, ip = (i + 1u) & pm;
                                    const double s =
                                        (mg[jm * P + im] + mg[jm * P + i] + mg[jm * P + ip] +
                                         mg[j * P + im] + mg[j * P + i] + mg[j * P + ip] +
                                         mg[jp * P + im] + mg[jp * P + i] + mg[jp * P + ip]) / 9.0;
                                    sm[j * P + i] = s;
                                    if (s > mm) mm = s;
                                }
                            }
                            if (mm > 1.0e-30) {
                                for (uint32_t q = 0u; q < P * P; q++) {
                                    double m = sm[q] / mm;
                                    double g = m > 0.0 ? pow(m, (double)st->insar_p.goldstein_alpha) * inv_p2 : 0.0;
                                    tr[q] *= g; ti[q] *= g;
                                }
                            } else {
                                memset(tr, 0, sizeof tr);
                                memset(ti, 0, sizeof ti);
                            }
                            for (uint32_t i = 0u; i < P; i++) {
                                for (uint32_t j = 0u; j < P; j++) { cr[j] = tr[j * P + i]; ci[j] = ti[j * P + i]; }
                                ref_fft_1d_f64(cr, ci, P, 1);
                                for (uint32_t j = 0u; j < P; j++) { tr[j * P + i] = cr[j]; ti[j * P + i] = ci[j]; }
                            }
                            for (uint32_t j = 0u; j < P; j++) {
                                ref_fft_1d_f64(tr + j * P, ti + j * P, P, 1);
                                for (uint32_t i = 0u; i < P; i++) {
                                    const size_t idx = (size_t)(y0 + j) * nx + (x0 + i);
                                    gr_d[idx] += tr[j * P + i];
                                    gi_d[idx] += ti[j * P + i];
                                }
                            }
                        }
                    });
                }
            }
            for (uint32_t i = 0u; i < n_pix; i++) {
                double gr = gw_d[i] > 1.0e-12 ? gr_d[i] / gw_d[i] : 0.0;
                double gi = gw_d[i] > 1.0e-12 ? gi_d[i] / gw_d[i] : 0.0;
                wr_d[i] = (gr == 0.0 && gi == 0.0) ? 0.0 : atan2(gi, gr);
            }
            dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
                const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
                for (uint32_t y = lo; y < hi; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t i = (size_t)y * nx + x;
                        double c = wr_d[i], wc = w_d[i], acc = 0.0;
                        if (x + 1u < nx) acc += fmin(wc, w_d[i + 1u]) * wrap_f64(c - wr_d[i + 1u]);
                        if (x > 0u) acc += fmin(wc, w_d[i - 1u]) * wrap_f64(c - wr_d[i - 1u]);
                        if (y + 1u < ny) acc += fmin(wc, w_d[i + nx]) * wrap_f64(c - wr_d[i + nx]);
                        if (y > 0u) acc += fmin(wc, w_d[i - nx]) * wrap_f64(c - wr_d[i - nx]);
                        rhs_d[i] = acc;
                    }
                }
            });
            memset(ref0, 0, (size_t)n_pix * sizeof(double));
            memcpy(r_d, rhs_d, (size_t)n_pix * sizeof(double));
            memcpy(z_d, r_d, (size_t)n_pix * sizeof(double));
            ref_dct_poisson_f64(z_d, ny, nx);
            memcpy(p_d, z_d, (size_t)n_pix * sizeof(double));
            double rz = 0.0;
            for (uint32_t i = 0u; i < n_pix; i++) rz += r_d[i] * z_d[i];
            for (uint32_t it = 0u; it < st->insar_p.wls_iters; it++) {
                double pap_arr[SARVS_CPU_THREADS];
                double *pap_p = pap_arr;
                dispatch_apply(SARVS_CPU_THREADS, gq, ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)ny * tid) / SARVS_CPU_THREADS);
                    const uint32_t hi = (uint32_t)(((uint64_t)ny * (tid + 1u)) / SARVS_CPU_THREADS);
                    double lp = 0.0;
                    for (uint32_t y = lo; y < hi; y++) {
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t i = (size_t)y * nx + x;
                            double c = p_d[i], wc = w_d[i], acc = 0.0;
                            if (x + 1u < nx) acc += fmin(wc, w_d[i + 1u]) * (c - p_d[i + 1u]);
                            if (x > 0u) acc += fmin(wc, w_d[i - 1u]) * (c - p_d[i - 1u]);
                            if (y + 1u < ny) acc += fmin(wc, w_d[i + nx]) * (c - p_d[i + nx]);
                            if (y > 0u) acc += fmin(wc, w_d[i - nx]) * (c - p_d[i - nx]);
                            ap_d[i] = acc;
                            lp += c * acc;
                        }
                    }
                    pap_p[tid] = lp;
                });
                double pap = 0.0;
                for (uint32_t t = 0u; t < SARVS_CPU_THREADS; t++) pap += pap_p[t];
                if (pap <= 1.0e-30) break;
                double al = rz / pap;
                for (uint32_t i = 0u; i < n_pix; i++) {
                    ref0[i] += al * p_d[i];
                    r_d[i] -= al * ap_d[i];
                }
                if (it + 1u >= st->insar_p.wls_iters) break;
                memcpy(z_d, r_d, (size_t)n_pix * sizeof(double));
                ref_dct_poisson_f64(z_d, ny, nx);
                double rz_n = 0.0;
                for (uint32_t i = 0u; i < n_pix; i++) rz_n += r_d[i] * z_d[i];
                double bt = rz > 1.0e-30 ? (rz_n / rz) : 0.0;
                for (uint32_t i = 0u; i < n_pix; i++) p_d[i] = z_d[i] + bt * p_d[i];
                rz = rz_n;
            }
            double mu = 0.0;
            for (uint32_t i = 0u; i < n_pix; i++) mu += ref0[i];
            mu /= (double)n_pix;
            for (uint32_t i = 0u; i < n_pix; i++) ref0[i] -= mu;
            free(ir_d); free(ii_d); free(gr_d); free(gi_d); free(gw_d);
            free(wr_d); free(w_d); free(rhs_d); free(r_d); free(z_d);
            free(p_d); free(ap_d);
        }

        // Run OURS once and verify 100% of elements against pure-double reference
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1);
            snprintf(message, message_size, "ours execution failed (%d)", (int)ms);
            sarvs_release(st);
            return ms;
        }
        float *oo0 = (float *)st->o_out0.contents;
        float *oo1 = st->o_out1 ? (float *)st->o_out1.contents : NULL;
        if (request->corrupt == VS_OURS && oo0) oo0[0] = NAN;
        verify_sar_outputs(st, oo0, oo1, ref0, ref1,
                           &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                           sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all base candidates; pick fastest passing
        sarvs_cand cands[SARVS_MAX_CANDS];
        int ncands = 0;
        if (kind == SVS_HETERO_RC) {
            cands[ncands++] = SC_VDSP_10C;
            cands[ncands++] = SC_VDSP_1T;
        } else if (kind == SVS_HETERO_BP || kind == SVS_GPU_BP) {
            cands[ncands++] = SC_VFORCE_10C;
            cands[ncands++] = SC_GCD_10C;
        } else {
            cands[ncands++] = SC_VDSP_10C;
        }
        if (st->has_mpsg) {
            cands[ncands++] = SC_MPSG_EX_L1;
            cands[ncands++] = SC_MPSG_EX_L0;
            cands[ncands++] = SC_MPSG_L1;
            cands[ncands++] = SC_MPSG_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            sarvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo0 = is_mpsg_cand(c) ? (float *)st->mg_out0.contents : st->b_out0;
                float *bo1 = is_mpsg_cand(c)
                                 ? (st->mg_out1 ? (float *)st->mg_out1.contents : NULL)
                                 : st->b_out1;
                if (request->corrupt == VS_BASE && bo0) bo0[0] = NAN;
                verify_sar_outputs(st, bo0, bo1, ref0, ref1, &c_pass, c_chk,
                                   sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (!is_mpsg_cand(c) && verify_ns >= 1000000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < SARVS_TRIAL_WARM_NS && w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[SARVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < SARVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, SARVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med_ns = samples[SARVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = sarvs_cand_name(c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos, sizeof pair->trials - tpos,
                                   "%s%s=%.4g", tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    const size_t avail = sizeof pair->trials - 1u - tpos;
                    tpos += ((size_t)nwr < avail) ? (size_t)nwr : avail;
                }
            }
            double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0);
        free(ref1);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            sarvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 sarvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double d0 = (double)D0, d1 = (double)D1, d2 = (double)D2;
        if (kind == SVS_HETERO_RC) {
            const double nf = (double)st->n_fft;
            pair->bytes = (2.0 * d0 * d1 + (double)st->ref_len) * 8.0;
            pair->flops = d0 * (10.0 * nf * log2(nf) + 6.0 * nf);
        } else if (kind == SVS_HETERO_BP || kind == SVS_GPU_BP) {
            pair->bytes = d2 * (double)st->n_range_bp * 8.0 + d2 * 12.0 +
                          d0 * d1 * 12.0;
            pair->flops = d0 * d1 * d2 * 48.0; // 3D range + 4-tap cubic + sincos + cmul
        } else if (kind == SVS_GPU_OK) {
            const double n = d0 * d1;
            pair->bytes = 2.0 * n * 8.0;
            pair->flops = 10.0 * n * (log2(d0) + log2(d1)) + 44.0 * n;
        } else if (kind == SVS_GPU_PGA) {
            const double n = d0 * d1;
            pair->bytes = 2.0 * n * 8.0;
            pair->flops = d2 * (15.0 * n * log2(d0) + 20.0 * n);
        } else {
            const double n = d0 * d1;
            const double ml_k = (2.0 * st->insar_p.ml_ry + 1.0) * (2.0 * st->insar_p.ml_rx + 1.0);
            const double P = (double)st->insar_p.goldstein_patch;
            const double dct_f = 5.0 * n * (log2(d0) + log2(d1));
            pair->bytes = n * (16.0 + 8.0); // 2 complex inputs + unwrapped + coh outputs
            pair->flops = n * (10.0 * ml_k) + 4.0 * n * (20.0 * log2(P) + 12.0) +
                          ((double)st->insar_p.wls_iters + 1.0) * (dct_f + 24.0 * n);
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = sarvs_sample;
        pair->release = sarvs_release;
        return BM_OK;
    }
}
