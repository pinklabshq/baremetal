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

#include <baremetal/mag.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MVS_CPU_THREADS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 15000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull
#define MVS_MAX_CANDS 8
#define MVS_MAX_RAM_BYTES (6ull << 30)
#define MVS_PI 3.14159265358979323846264338327950288
#define MVS_TWO_PI 6.28318530717958647692528676655900577
#define MVS_FOUR_PI 12.5663706143591729538505735331180115
#define MVS_PHILOX_M0 0xD2511F53u
#define MVS_PHILOX_M1 0xCD9E8D57u
#define MVS_PHILOX_W0 0x9E3779B9u
#define MVS_PHILOX_W1 0xBB67AE85u
#define MVS_PHILOX_TAG 0x4D414754u

typedef enum mvs_kind {
    MVS_LLG = 0,
    MVS_DEMAG = 1,
    MVS_SKYRMION = 2,
    MVS_HYSTERESIS = 3,
    MVS_GNEB = 4,
    MVS_THERMAL = 5,
} mvs_kind;

typedef enum mvs_cand {
    MC_GCD_10C = 0,
    MC_VDSP_10C = 1,
    MC_VFORCE_10C = 2,
    MC_MPSG_EXL1 = 3,
    MC_MPSG_EXL0 = 4,
    MC_MPSG_L1 = 5,
    MC_MPSG_L0 = 6,
} mvs_cand;

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_q;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status mvs_open_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) return BM_OK;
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
    g_mvs_dev = dev;
    g_mvs_q = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD_10C: return "gcd.10c";
    case MC_VDSP_10C: return "vdsp.10c";
    case MC_VFORCE_10C: return "vforce.10c";
    case MC_MPSG_EXL1: return "mpsg.exl1";
    case MC_MPSG_EXL0: return "mpsg.exl0";
    case MC_MPSG_L1: return "mpsg.l1.ev";
    case MC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t mvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double mvs_u01(uint64_t *st)
{
    return ((double)(mvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static inline void mvs_rand_dir3(uint64_t *st, float *mx, float *my, float *mz)
{
    double u = 2.0 * mvs_u01(st) - 1.0;
    double phi = MVS_TWO_PI * mvs_u01(st);
    double r = sqrt(fmax(0.0, 1.0 - u * u));
    *mx = (float)(r * cos(phi));
    *my = (float)(r * sin(phi));
    *mz = (float)u;
}

static int mvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> mvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_mvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_mag_buf mvs_buf(id<MTLBuffer> b)
{
    return (bm_mag_buf){(__bridge void *)b, 0u};
}

static inline bm_mag_buf mvs_null(void) { return (bm_mag_buf){NULL, 0u}; }

static int mvs_all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double mvs_rel_l2(const float *a, const float *b, size_t n)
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

static bm_status mvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_mvs_sig;
    [mcb encodeSignalEvent:g_mvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_mvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > MVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static uint32_t mvs_next_pow2(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

static uint32_t mvs_log2_u32(uint32_t v)
{
    uint32_t k = 0u;
    while ((1u << k) < v) k++;
    return k;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (exL1 / exL0 / L1 / L0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct mvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} mvs_mps_bundle;

typedef struct mvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} mvs_mps_args;

static void mvs_mps_bundle_clear(mvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void mvs_mps_args_clear(mvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int mvs_bundle_compile(mvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    mvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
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
        mvs_mps_bundle_clear(b);
        return 0;
    }
    return (b->ex_l1 != nil && b->ex_l0 != nil);
}

static void mvs_args_bind(mvs_mps_args *a, const mvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data)
{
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
    NSMutableArray<MPSGraphTensorData *> *l1i = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) [l1i addObject:fd[t]];
    NSMutableArray<MPSGraphTensorData *> *l1o = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) [l1o addObject:rd[t]];
    NSMutableArray<MPSGraphTensorData *> *l0i = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) [l0i addObject:fd[t]];
    NSMutableArray<MPSGraphTensorData *> *l0o = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) [l0o addObject:rd[t]];
    a->ex_l1_in = l1i;
    a->ex_l1_out = l1o;
    a->ex_l0_in = l0i;
    a->ex_l0_out = l0o;
}

static void mvs_bundle_encode(MPSCommandBuffer *mcb, const mvs_mps_bundle *b,
                              const mvs_mps_args *a, mvs_cand cand)
{
    if (cand == MC_MPSG_EXL1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (cand == MC_MPSG_EXL0) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (cand == MC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    }
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct mvs_state {
    mvs_kind kind;
    bm_gpu_mag *ctx;
    mvs_cand best_cand;

    bm_mag_llg_params llg_p;
    bm_mag_demag_params dem_p;
    bm_mag_skyrmion_params sky_p;
    bm_mag_hysteresis_params hys_p;
    bm_mag_gneb_params gneb_p;
    bm_mag_thermal_params th_p;

    // Shared Metal buffers (inputs, ours outputs, base outputs, MPS ping-pong)
    id<MTLBuffer> in0, in1;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;
    id<MTLBuffer> mps_tmp;

    // Preallocated zero-malloc CPU baseline scratch
    float *aux0, *aux1, *aux2, *aux3, *aux4;
    void *ws_base;
    size_t ws_stride;

    // Independent Demag Newell kernel & Accelerate vDSP FFT setup (ZERO libbaremetal)
    uint32_t dem_px, dem_py, dem_pz, dem_pxh, dem_ncomp;
    float *dem_khat;
    FFTSetup vdsp_fft;
    uint32_t vdsp_log2;

    // Independent pure-double verification references
    float *ref0, *ref1, *ref2;
    size_t ref0_n, ref1_n, ref2_n;

    // MPSGraph bundles (step 0: in->tmp or b0; ping-pong a/b for multi-step)
    int has_mps;
    mvs_mps_bundle mb_step;
    mvs_mps_args ma_init, ma_ab, ma_ba;
} mvs_state;

static void mvs_release(void *raw)
{
    mvs_state *s = (mvs_state *)raw;
    if (s == NULL) return;
    @autoreleasepool {
        if (s->ctx != NULL) bm_gpu_mag_free(s->ctx);
        if (s->vdsp_fft != NULL) vDSP_destroy_fftsetup(s->vdsp_fft);
        free(s->dem_khat);
        free(s->aux0); free(s->aux1); free(s->aux2); free(s->aux3); free(s->aux4);
        free(s->ws_base);
        free(s->ref0); free(s->ref1); free(s->ref2);
        mvs_mps_args_clear(&s->ma_init);
        mvs_mps_args_clear(&s->ma_ab);
        mvs_mps_args_clear(&s->ma_ba);
        mvs_mps_bundle_clear(&s->mb_step);
        s->in0 = nil; s->in1 = nil;
        s->o0 = nil; s->o1 = nil; s->o2 = nil;
        s->b0 = nil; s->b1 = nil; s->b2 = nil;
        s->mps_tmp = nil;
        free(s);
    }
}

// ---------------------------------------------------------------------------
// Independent Mathematical Helpers (ZERO libbaremetal calls!)
// ---------------------------------------------------------------------------

static double mvs_newell_f(double x, double y, double z)
{
    x = fabs(x); y = fabs(y); z = fabs(z);
    double r = sqrt(x * x + y * y + z * z);
    if (r == 0.0) return 0.0;
    double res = (2.0 * x * x - y * y - z * z) * r / 6.0;
    if (x > 0.0 && y > 0.0 && z > 0.0) {
        res -= x * y * z * atan((y * z) / (x * r));
    }
    double hxz = hypot(x, z);
    if (y > 0.0 && hxz > 0.0) res += 0.5 * y * (z * z - x * x) * asinh(y / hxz);
    double hxy = hypot(x, y);
    if (z > 0.0 && hxy > 0.0) res += 0.5 * z * (y * y - x * x) * asinh(z / hxy);
    return res;
}

static double mvs_newell_g(double x, double y, double z)
{
    if (x == 0.0 || y == 0.0) return 0.0;
    double az = fabs(z);
    double r = sqrt(x * x + y * y + az * az);
    double res = -(x * y * r) / 3.0;
    if (az > 0.0) {
        res += x * y * az * asinh(az / hypot(x, y));
        res -= (az * az * az / 6.0) * atan((x * y) / (az * r));
        res -= (az * y * y / 2.0) * atan((x * az) / (y * r));
        res -= (az * x * x / 2.0) * atan((y * az) / (x * r));
    }
    res += (y / 6.0) * (3.0 * az * az - y * y) * asinh(x / hypot(y, az));
    res += (x / 6.0) * (3.0 * az * az - x * x) * asinh(y / hypot(x, az));
    return res;
}

static void mvs_newell_cell(int i, int j, int k, double a, double b, double c,
                            double out6[6])
{
    double X = (double)i * a, Y = (double)j * b, Z = (double)k * c;
    double lmax = fmax(a, fmax(b, c));
    if (sqrt(X * X + Y * Y + Z * Z) > 12.0 * lmax) {
        const double u = 0.6324555320336758664;
        const double pts[3] = {-u, 0.0, u};
        const double wts[3] = {5.0 / 24.0, 7.0 / 12.0, 5.0 / 24.0};
        double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0, n4 = 0.0, n5 = 0.0;
        for (int ix = 0; ix < 3; ix++) {
            double rx = X + pts[ix] * a;
            for (int iy = 0; iy < 3; iy++) {
                double ry = Y + pts[iy] * b;
                double wxy = wts[ix] * wts[iy];
                for (int iz = 0; iz < 3; iz++) {
                    double rz = Z + pts[iz] * c;
                    double r2 = rx * rx + ry * ry + rz * rz;
                    double w = wxy * wts[iz] / (r2 * r2 * sqrt(r2));
                    n0 += w * (r2 - 3.0 * rx * rx);
                    n1 += w * (r2 - 3.0 * ry * ry);
                    n2 += w * (r2 - 3.0 * rz * rz);
                    n3 += w * (-3.0 * rx * ry);
                    n4 += w * (-3.0 * rx * rz);
                    n5 += w * (-3.0 * ry * rz);
                }
            }
        }
        double sc = (a * b * c) / MVS_FOUR_PI;
        out6[0] = sc * n0; out6[1] = sc * n1; out6[2] = sc * n2;
        out6[3] = sc * n3; out6[4] = sc * n4; out6[5] = sc * n5;
        return;
    }
    static const double wtab[3] = {1.0, -2.0, 1.0};
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0, s4 = 0.0, s5 = 0.0;
    for (int ix = -1; ix <= 1; ix++) {
        for (int iy = -1; iy <= 1; iy++) {
            double wxy = wtab[ix + 1] * wtab[iy + 1];
            for (int iz = -1; iz <= 1; iz++) {
                double w = wxy * wtab[iz + 1];
                double xv = X + ix * a, yv = Y + iy * b, zv = Z + iz * c;
                s0 += w * mvs_newell_f(xv, yv, zv);
                s1 += w * mvs_newell_f(yv, zv, xv);
                s2 += w * mvs_newell_f(zv, xv, yv);
                s3 += w * mvs_newell_g(xv, yv, zv);
                s4 += w * mvs_newell_g(xv, zv, yv);
                s5 += w * mvs_newell_g(yv, zv, xv);
            }
        }
    }
    double inv = -1.0 / (MVS_FOUR_PI * a * b * c);
    out6[0] = s0 * inv; out6[1] = s1 * inv; out6[2] = s2 * inv;
    out6[3] = s3 * inv; out6[4] = s4 * inv; out6[5] = s5 * inv;
}

static void mvs_fft1d_d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sign * (MVS_TWO_PI / (double)len);
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr; wr = nwr;
            }
        }
    }
}

static void mvs_fft1d_f(float *re, float *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sign * (MVS_TWO_PI / (double)len);
        float wlr = (float)cos(ang), wli = (float)sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t j = 0u; j < half; j++) {
                float ur = re[i + j], ui = im[i + j];
                float vr = re[i + j + half] * wr - im[i + j + half] * wi;
                float vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr; im[i + j] = ui + vi;
                re[i + j + half] = ur - vr; im[i + j + half] = ui - vi;
                float nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr; wr = nwr;
            }
        }
    }
}

static int mvs_build_demag_khat(mvs_state *s)
{
    const uint32_t nx = s->dem_p.nx, ny = s->dem_p.ny, nz = s->dem_p.nz;
    uint32_t px = mvs_next_pow2(nx > 1u ? (2u * nx - 1u) : 1u);
    uint32_t py = mvs_next_pow2(ny > 1u ? (2u * ny - 1u) : 1u);
    uint32_t pz = (nz <= 1u) ? 1u : mvs_next_pow2(2u * nz - 1u);
    if (nx == 1u && ny == 1u && nz == 1u) { px = py = pz = 1u; }
    else {
        if (px < 4u) px = 4u;
        if (py < 4u) py = 4u;
        if (nz > 1u && pz < 4u) pz = 4u;
    }
    const uint32_t ncomp = (nz == 1u) ? 4u : 6u;
    const uint32_t pxh = (px == 1u) ? 1u : ((px >> 1u) + 1u);
    const size_t spec_n = (size_t)pz * py * pxh;
    s->dem_px = px; s->dem_py = py; s->dem_pz = pz;
    s->dem_pxh = pxh; s->dem_ncomp = ncomp;
    s->dem_khat = (float *)malloc((size_t)ncomp * spec_n * sizeof(float));
    if (s->dem_khat == NULL) return 0;

    double lmax = fmax((double)s->dem_p.dx, fmax((double)s->dem_p.dy, (double)s->dem_p.dz));
    double a = (double)s->dem_p.dx / lmax, b = (double)s->dem_p.dy / lmax,
           c = (double)s->dem_p.dz / lmax;
    if (px == 1u) {
        double v6[6];
        mvs_newell_cell(0, 0, 0, a, b, c, v6);
        for (uint32_t cc = 0u; cc < 4u; cc++) s->dem_khat[cc] = (float)v6[cc];
        return 1;
    }
    size_t oct_n = (size_t)nx * ny * nz;
    double *oct = (double *)malloc((size_t)ncomp * oct_n * sizeof(double));
    if (oct == NULL) return 0;
    dispatch_apply(ny * nz, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t row) {
                       uint32_t k = (uint32_t)(row / ny), j = (uint32_t)(row - k * ny);
                       size_t base = ((size_t)k * ny + j) * nx;
                       for (uint32_t i = 0u; i < nx; i++) {
                           double v6[6];
                           mvs_newell_cell((int)i, (int)j, (int)k, a, b, c, v6);
                           for (uint32_t cc = 0u; cc < ncomp; cc++) {
                               oct[(size_t)cc * oct_n + base + i] = v6[cc];
                           }
                       }
                   });

    static const double sx_tab[6] = {1.0, 1.0, 1.0, -1.0, -1.0, 1.0};
    static const double sy_tab[6] = {1.0, 1.0, 1.0, -1.0, 1.0, -1.0};
    static const double sz_tab[6] = {1.0, 1.0, 1.0, 1.0, -1.0, -1.0};
    __block int ok = 1;
    dispatch_apply(ncomp, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t cc) {
                       uint32_t md = px > py ? px : py;
                       if (pz > md) md = pz;
                       double *rb = (double *)malloc(spec_n * sizeof(double));
                       double *ib = (double *)malloc(spec_n * sizeof(double));
                       double *lr = (double *)malloc(md * sizeof(double));
                       double *li = (double *)malloc(md * sizeof(double));
                       if (!rb || !ib || !lr || !li) {
                           free(rb); free(ib); free(lr); free(li);
                           ok = 0; return;
                       }
                       const double *src = oct + cc * oct_n;
                       for (uint32_t kz = 0u; kz < pz; kz++) {
                           uint32_t ka = (kz < nz) ? kz : (pz - kz);
                           int kv = (kz < nz) || (kz > pz - nz);
                           double zk = (kz < nz) ? 1.0 : sz_tab[cc];
                           for (uint32_t ky = 0u; ky < py; ky++) {
                               uint32_t ja = (ky < ny) ? ky : (py - ky);
                               int jv = (ky < ny) || (ky > py - ny);
                               double yk = (ky < ny) ? 1.0 : sy_tab[cc];
                               size_t ro = ((size_t)kz * py + ky) * pxh;
                               if (!kv || !jv) {
                                   memset(rb + ro, 0, pxh * sizeof(double));
                                   memset(ib + ro, 0, pxh * sizeof(double));
                                   continue;
                               }
                               memset(lr, 0, px * sizeof(double));
                               memset(li, 0, px * sizeof(double));
                               size_t ob = ((size_t)ka * ny + ja) * nx;
                               double zyk = zk * yk;
                               lr[0] = zyk * src[ob];
                               for (uint32_t i = 1u; i < nx; i++) {
                                   double v = zyk * src[ob + i];
                                   lr[i] = v; lr[px - i] = sx_tab[cc] * v;
                               }
                               mvs_fft1d_d(lr, li, px, 0);
                               memcpy(rb + ro, lr, pxh * sizeof(double));
                               memcpy(ib + ro, li, pxh * sizeof(double));
                           }
                       }
                       for (uint32_t kz = 0u; kz < pz; kz++) {
                           for (uint32_t kx = 0u; kx < pxh; kx++) {
                               for (uint32_t ky = 0u; ky < py; ky++) {
                                   size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                                   lr[ky] = rb[idx]; li[ky] = ib[idx];
                               }
                               mvs_fft1d_d(lr, li, py, 0);
                               for (uint32_t ky = 0u; ky < py; ky++) {
                                   size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                                   rb[idx] = lr[ky]; ib[idx] = li[ky];
                               }
                           }
                       }
                       if (pz > 1u) {
                           for (uint32_t ky = 0u; ky < py; ky++) {
                               for (uint32_t kx = 0u; kx < pxh; kx++) {
                                   for (uint32_t kz = 0u; kz < pz; kz++) {
                                       size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                                       lr[kz] = rb[idx]; li[kz] = ib[idx];
                                   }
                                   mvs_fft1d_d(lr, li, pz, 0);
                                   for (uint32_t kz = 0u; kz < pz; kz++) {
                                       rb[((size_t)kz * py + ky) * pxh + kx] = lr[kz];
                                   }
                               }
                           }
                       }
                       float *dst = s->dem_khat + cc * spec_n;
                       for (size_t i = 0u; i < spec_n; i++) dst[i] = (float)rb[i];
                       free(rb); free(ib); free(lr); free(li);
                   });
    free(oct);
    return ok;
}

static inline void mvs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (uint32_t pass = 0u; pass < 10u; pass++) {
        uint64_t pr0 = (uint64_t)MVS_PHILOX_M0 * (uint64_t)c0;
        uint64_t pr1 = (uint64_t)MVS_PHILOX_M1 * (uint64_t)c2;
        uint32_t n0 = (uint32_t)(pr1 >> 32) ^ c1 ^ k0;
        uint32_t n1 = (uint32_t)pr1;
        uint32_t n2 = (uint32_t)(pr0 >> 32) ^ c3 ^ k1;
        uint32_t n3 = (uint32_t)pr0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += MVS_PHILOX_W0; k1 += MVS_PHILOX_W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Verification References (ZERO libbaremetal calls!)
// ---------------------------------------------------------------------------

static void mvs_llg_ref_d(const mvs_state *s, float *out_f)
{
    const bm_mag_llg_params *p = &s->llg_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t vox = (size_t)nx * ny * nz;
    const float *min_f = (const float *)s->in0.contents;
    double *cur = (double *)malloc(3u * vox * sizeof(double));
    double *acc = (double *)malloc(3u * vox * sizeof(double));
    double *s0 = (double *)malloc(3u * vox * sizeof(double));
    double *s1 = (double *)malloc(3u * vox * sizeof(double));
    if (!cur || !acc || !s0 || !s1) {
        free(cur); free(acc); free(s0); free(s1);
        return;
    }
    for (size_t i = 0u; i < 3u * vox; i++) cur[i] = (double)min_f[i];
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double gp = (double)p->gamma / (1.0 + (double)p->alpha * (double)p->alpha);
    const double cex = (2.0 * (double)p->a_ex) / mu0_ms;
    const double cx = cex / ((double)p->dx * (double)p->dx);
    const double cy = cex / ((double)p->dy * (double)p->dy);
    const double cz = cex / ((double)p->dz * (double)p->dz);
    const double cani = (2.0 * (double)p->k_u) / mu0_ms;
    const double stt_dl = gp * ((double)p->stt_dl - (double)p->alpha * (double)p->stt_fl);
    const double stt_fl = gp * ((double)p->stt_fl + (double)p->alpha * (double)p->stt_dl);
    const double hx0 = p->h_ext[0], hy0 = p->h_ext[1], hz0 = p->h_ext[2];
    const double al = p->alpha, dt = p->dt;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const double *srcs[4] = {cur, s0, s1, s0};
        double *dsts[4] = {s0, s1, s0, cur};
        const double d_acc[4] = {dt / 6.0, dt / 3.0, dt / 3.0, dt / 6.0};
        const double d_stg[4] = {0.5 * dt, 0.5 * dt, dt, 0.0};
        for (int stg = 0; stg < 4; stg++) {
            const double *src = srcs[stg];
            double *dst = dsts[stg];
            double da = d_acc[stg], ds = d_stg[stg];
            dispatch_apply(nz, dq, ^(size_t z) {
                size_t zm = z > 0u ? z - 1u : 0u;
                size_t zp = z + 1u < nz ? z + 1u : (size_t)nz - 1u;
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t ym = y > 0u ? y - 1u : 0u;
                    size_t yp = y + 1u < ny ? y + 1u : (size_t)ny - 1u;
                    size_t row = (z * ny + y) * nx;
                    size_t r_ym = (z * ny + ym) * nx, r_yp = (z * ny + yp) * nx;
                    size_t r_zm = (zm * ny + y) * nx, r_zp = (zp * ny + y) * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        uint32_t xm = x > 0u ? x - 1u : 0u;
                        uint32_t xp = x + 1u < nx ? x + 1u : nx - 1u;
                        size_t i = row + x;
                        double mx = src[i], my = src[vox + i], mz = src[2u * vox + i];
                        double hx = hx0, hy = hy0, hz = hz0 + cani * mz;
                        if (nx > 1u) {
                            hx += cx * (src[row + xm] + src[row + xp] - 2.0 * mx);
                            hy += cx * (src[vox + row + xm] + src[vox + row + xp] - 2.0 * my);
                            hz += cx * (src[2u * vox + row + xm] + src[2u * vox + row + xp] - 2.0 * mz);
                        }
                        if (ny > 1u) {
                            hx += cy * (src[r_ym + x] + src[r_yp + x] - 2.0 * mx);
                            hy += cy * (src[vox + r_ym + x] + src[vox + r_yp + x] - 2.0 * my);
                            hz += cy * (src[2u * vox + r_ym + x] + src[2u * vox + r_yp + x] - 2.0 * mz);
                        }
                        if (nz > 1u) {
                            hx += cz * (src[r_zm + x] + src[r_zp + x] - 2.0 * mx);
                            hy += cz * (src[vox + r_zm + x] + src[vox + r_zp + x] - 2.0 * my);
                            hz += cz * (src[2u * vox + r_zm + x] + src[2u * vox + r_zp + x] - 2.0 * mz);
                        }
                        double c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;
                        double c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;
                        double kx = -gp * (c1x + al * c2x);
                        double ky = -gp * (c1y + al * c2y);
                        double kz = -gp * (c1z + al * c2z);
                        // p_spin = (0, 0, 1): q1 = (my, -mx, 0), q2 = (mx*mz, my*mz, -(mx^2+my^2))
                        double q1x = my, q1y = -mx;
                        double q2x = mx * mz, q2y = my * mz, q2z = -(mx * mx + my * my);
                        kx += stt_dl * q2x - stt_fl * q1x;
                        ky += stt_dl * q2y - stt_fl * q1y;
                        kz += stt_dl * q2z;
                        if (stg == 0) {
                            acc[i] = mx + da * kx; acc[vox + i] = my + da * ky; acc[2u * vox + i] = mz + da * kz;
                            dst[i] = mx + ds * kx; dst[vox + i] = my + ds * ky; dst[2u * vox + i] = mz + ds * kz;
                        } else if (stg < 3) {
                            acc[i] += da * kx; acc[vox + i] += da * ky; acc[2u * vox + i] += da * kz;
                            dst[i] = cur[i] + ds * kx; dst[vox + i] = cur[vox + i] + ds * ky; dst[2u * vox + i] = cur[2u * vox + i] + ds * kz;
                        } else {
                            double rx = acc[i] + da * kx, ry = acc[vox + i] + da * ky, rz = acc[2u * vox + i] + da * kz;
                            double inv = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
                            dst[i] = rx * inv; dst[vox + i] = ry * inv; dst[2u * vox + i] = rz * inv;
                        }
                    }
                }
            });
        }
    }
    for (size_t i = 0u; i < 3u * vox; i++) out_f[i] = (float)cur[i];
    free(cur); free(acc); free(s0); free(s1);
}

static void mvs_demag_ref_d(const mvs_state *s, float *out_f)
{
    const uint32_t nx = s->dem_p.nx, ny = s->dem_p.ny, nz = s->dem_p.nz;
    const uint32_t px = s->dem_px, py = s->dem_py, pz = s->dem_pz, pxh = s->dem_pxh;
    const size_t vox = (size_t)nx * ny * nz;
    const size_t spec_n = (size_t)pz * py * pxh;
    const float *min_f = (const float *)s->in0.contents;
    if (px == 1u) {
        out_f[0] = -s->dem_p.m_s * s->dem_khat[0] * min_f[0];
        out_f[1] = -s->dem_p.m_s * s->dem_khat[1] * min_f[1];
        out_f[2] = -s->dem_p.m_s * s->dem_khat[2] * min_f[2];
        return;
    }
    double *sre = (double *)calloc(3u * spec_n, sizeof(double));
    double *sim = (double *)calloc(3u * spec_n, sizeof(double));
    if (!sre || !sim) { free(sre); free(sim); return; }
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(3u * nz * ny, dq, ^(size_t job) {
        uint32_t cc = (uint32_t)(job / (nz * ny));
        uint32_t rem = (uint32_t)(job - cc * (nz * ny));
        uint32_t z = rem / ny, y = rem - z * ny;
        double *lr = (double *)calloc(px, sizeof(double));
        double *li = (double *)calloc(px, sizeof(double));
        const float *src = min_f + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
        for (uint32_t x = 0u; x < nx; x++) lr[x] = (double)src[x];
        mvs_fft1d_d(lr, li, px, 0);
        size_t o = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
        memcpy(sre + o, lr, pxh * sizeof(double));
        memcpy(sim + o, li, pxh * sizeof(double));
        free(lr); free(li);
    });
    if (pz == 1u) {
        dispatch_apply(pxh, dq, ^(size_t kx) {
            double *r0 = (double *)calloc(py, sizeof(double)), *i0 = (double *)calloc(py, sizeof(double));
            double *r1 = (double *)calloc(py, sizeof(double)), *i1 = (double *)calloc(py, sizeof(double));
            double *r2 = (double *)calloc(py, sizeof(double)), *i2 = (double *)calloc(py, sizeof(double));
            for (uint32_t y = 0u; y < ny; y++) {
                size_t id = (size_t)y * pxh + kx;
                r0[y] = sre[id]; i0[y] = sim[id];
                r1[y] = sre[spec_n + id]; i1[y] = sim[spec_n + id];
                r2[y] = sre[2u * spec_n + id]; i2[y] = sim[2u * spec_n + id];
            }
            mvs_fft1d_d(r0, i0, py, 0); mvs_fft1d_d(r1, i1, py, 0); mvs_fft1d_d(r2, i2, py, 0);
            for (uint32_t ky = 0u; ky < py; ky++) {
                size_t ki = (size_t)ky * pxh + kx;
                double nxx = s->dem_khat[ki], nyy = s->dem_khat[spec_n + ki];
                double nzz = s->dem_khat[2u * spec_n + ki], nxy = s->dem_khat[3u * spec_n + ki];
                double a0 = r0[ky], b0 = i0[ky], a1 = r1[ky], b1 = i1[ky];
                r0[ky] = nxx * a0 + nxy * a1; i0[ky] = nxx * b0 + nxy * b1;
                r1[ky] = nxy * a0 + nyy * a1; i1[ky] = nxy * b0 + nyy * b1;
                r2[ky] *= nzz; i2[ky] *= nzz;
            }
            mvs_fft1d_d(r0, i0, py, 1); mvs_fft1d_d(r1, i1, py, 1); mvs_fft1d_d(r2, i2, py, 1);
            for (uint32_t y = 0u; y < ny; y++) {
                size_t id = (size_t)y * pxh + kx;
                sre[id] = r0[y]; sim[id] = i0[y];
                sre[spec_n + id] = r1[y]; sim[spec_n + id] = i1[y];
                sre[2u * spec_n + id] = r2[y]; sim[2u * spec_n + id] = i2[y];
            }
            free(r0); free(i0); free(r1); free(i1); free(r2); free(i2);
        });
    } else {
        dispatch_apply(3u * nz * pxh, dq, ^(size_t job) {
            uint32_t cc = (uint32_t)(job / (nz * pxh));
            uint32_t rem = (uint32_t)(job - cc * (nz * pxh));
            uint32_t z = rem / pxh, kx = rem - z * pxh;
            double *lr = (double *)calloc(py, sizeof(double)), *li = (double *)calloc(py, sizeof(double));
            size_t base = (size_t)cc * spec_n + (size_t)z * py * pxh + kx;
            for (uint32_t y = 0u; y < ny; y++) { lr[y] = sre[base + (size_t)y * pxh]; li[y] = sim[base + (size_t)y * pxh]; }
            mvs_fft1d_d(lr, li, py, 0);
            for (uint32_t y = 0u; y < py; y++) { sre[base + (size_t)y * pxh] = lr[y]; sim[base + (size_t)y * pxh] = li[y]; }
            free(lr); free(li);
        });
        dispatch_apply(py * pxh, dq, ^(size_t pen) {
            double *r0 = (double *)calloc(pz, sizeof(double)), *i0 = (double *)calloc(pz, sizeof(double));
            double *r1 = (double *)calloc(pz, sizeof(double)), *i1 = (double *)calloc(pz, sizeof(double));
            double *r2 = (double *)calloc(pz, sizeof(double)), *i2 = (double *)calloc(pz, sizeof(double));
            size_t stride = (size_t)py * pxh;
            for (uint32_t z = 0u; z < nz; z++) {
                size_t id = (size_t)z * stride + pen;
                r0[z] = sre[id]; i0[z] = sim[id];
                r1[z] = sre[spec_n + id]; i1[z] = sim[spec_n + id];
                r2[z] = sre[2u * spec_n + id]; i2[z] = sim[2u * spec_n + id];
            }
            mvs_fft1d_d(r0, i0, pz, 0); mvs_fft1d_d(r1, i1, pz, 0); mvs_fft1d_d(r2, i2, pz, 0);
            for (uint32_t kz = 0u; kz < pz; kz++) {
                size_t ki = (size_t)kz * stride + pen;
                double nxx = s->dem_khat[ki], nyy = s->dem_khat[spec_n + ki], nzz = s->dem_khat[2u * spec_n + ki];
                double nxy = s->dem_khat[3u * spec_n + ki], nxz = s->dem_khat[4u * spec_n + ki], nyz = s->dem_khat[5u * spec_n + ki];
                double a0 = r0[kz], b0 = i0[kz], a1 = r1[kz], b1 = i1[kz], a2 = r2[kz], b2 = i2[kz];
                r0[kz] = nxx * a0 + nxy * a1 + nxz * a2; i0[kz] = nxx * b0 + nxy * b1 + nxz * b2;
                r1[kz] = nxy * a0 + nyy * a1 + nyz * a2; i1[kz] = nxy * b0 + nyy * b1 + nyz * b2;
                r2[kz] = nxz * a0 + nyz * a1 + nzz * a2; i2[kz] = nxz * b0 + nyz * b1 + nzz * b2;
            }
            mvs_fft1d_d(r0, i0, pz, 1); mvs_fft1d_d(r1, i1, pz, 1); mvs_fft1d_d(r2, i2, pz, 1);
            for (uint32_t z = 0u; z < nz; z++) {
                size_t id = (size_t)z * stride + pen;
                sre[id] = r0[z]; sim[id] = i0[z];
                sre[spec_n + id] = r1[z]; sim[spec_n + id] = i1[z];
                sre[2u * spec_n + id] = r2[z]; sim[2u * spec_n + id] = i2[z];
            }
            free(r0); free(i0); free(r1); free(i1); free(r2); free(i2);
        });
        dispatch_apply(3u * nz * pxh, dq, ^(size_t job) {
            uint32_t cc = (uint32_t)(job / (nz * pxh));
            uint32_t rem = (uint32_t)(job - cc * (nz * pxh));
            uint32_t z = rem / pxh, kx = rem - z * pxh;
            double *lr = (double *)calloc(py, sizeof(double)), *li = (double *)calloc(py, sizeof(double));
            size_t base = (size_t)cc * spec_n + (size_t)z * py * pxh + kx;
            for (uint32_t y = 0u; y < py; y++) { lr[y] = sre[base + (size_t)y * pxh]; li[y] = sim[base + (size_t)y * pxh]; }
            mvs_fft1d_d(lr, li, py, 1);
            for (uint32_t y = 0u; y < ny; y++) { sre[base + (size_t)y * pxh] = lr[y]; sim[base + (size_t)y * pxh] = li[y]; }
            free(lr); free(li);
        });
    }
    const double sc = -(double)s->dem_p.m_s / ((double)px * (double)py * (double)pz);
    dispatch_apply(3u * nz * ny, dq, ^(size_t job) {
        uint32_t cc = (uint32_t)(job / (nz * ny));
        uint32_t rem = (uint32_t)(job - cc * (nz * ny));
        uint32_t z = rem / ny, y = rem - z * ny;
        double *lr = (double *)malloc(px * sizeof(double)), *li = (double *)malloc(px * sizeof(double));
        size_t o = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
        for (uint32_t k = 0u; k < pxh; k++) { lr[k] = sre[o + k]; li[k] = sim[o + k]; }
        for (uint32_t k = 1u; k < px - pxh + 1u; k++) { lr[px - k] = lr[k]; li[px - k] = -li[k]; }
        mvs_fft1d_d(lr, li, px, 1);
        float *dst = out_f + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
        for (uint32_t x = 0u; x < nx; x++) dst[x] = (float)(lr[x] * sc);
        free(lr); free(li);
    });
    free(sre); free(sim);
}

static void mvs_sky_metrics_from_f32(const float *m_soa, const bm_mag_skyrmion_params *p,
                                     float met_out[4])
{
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t n = (size_t)nx * ny;
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double cex = (2.0 * (double)p->a_ex) / mu0_ms;
    const double cx = cex / ((double)p->dx * (double)p->dx);
    const double cy = cex / ((double)p->dy * (double)p->dy);
    const double cdx = (double)p->d_dmi / (mu0_ms * (double)p->dx);
    const double cdy = (double)p->d_dmi / (mu0_ms * (double)p->dy);
    const double vol = (double)p->dx * (double)p->dy * (double)p->thickness;
    double q_sum = 0.0, q_abs = 0.0, e_tot = 0.0;
    double sxc = 0.0, sxs = 0.0, syc = 0.0, sys = 0.0;
    const double inv4pi = 1.0 / MVS_FOUR_PI;
    for (uint32_t y = 0u; y < ny; y++) {
        uint32_t ym = (y > 0u) ? (y - 1u) : (ny - 1u);
        uint32_t yp = (y + 1u < ny) ? (y + 1u) : 0u;
        double ay = MVS_TWO_PI * ((double)y + 0.5) / (double)ny;
        double cy_ang = cos(ay), sy_ang = sin(ay);
        for (uint32_t x = 0u; x < nx; x++) {
            uint32_t xm = (x > 0u) ? (x - 1u) : (nx - 1u);
            uint32_t xp = (x + 1u < nx) ? (x + 1u) : 0u;
            size_t i = (size_t)y * nx + x;
            size_t i_xp = (size_t)y * nx + xp, i_xm = (size_t)y * nx + xm;
            size_t i_yp = (size_t)yp * nx + x, i_ym = (size_t)ym * nx + x;
            size_t i_xy = (size_t)yp * nx + xp;
            double m1x = m_soa[i], m1y = m_soa[n + i], m1z = m_soa[2u * n + i];
            double m2x = m_soa[i_xp], m2y = m_soa[n + i_xp], m2z = m_soa[2u * n + i_xp];
            double m3x = m_soa[i_xy], m3y = m_soa[n + i_xy], m3z = m_soa[2u * n + i_xy];
            double m4x = m_soa[i_yp], m4y = m_soa[n + i_yp], m4z = m_soa[2u * n + i_yp];
            double n1 = m1x * (m2y * m3z - m2z * m3y) + m1y * (m2z * m3x - m2x * m3z) + m1z * (m2x * m3y - m2y * m3x);
            double d1 = 1.0 + (m1x * m2x + m1y * m2y + m1z * m2z) + (m2x * m3x + m2y * m3y + m2z * m3z) + (m3x * m1x + m3y * m1y + m3z * m1z);
            double n2 = m1x * (m3y * m4z - m3z * m4y) + m1y * (m3z * m4x - m3x * m4z) + m1z * (m3x * m4y - m3y * m4x);
            double d2 = 1.0 + (m1x * m3x + m1y * m3y + m1z * m3z) + (m3x * m4x + m3y * m4y + m3z * m4z) + (m4x * m1x + m4y * m1y + m4z * m1z);
            double ql = 2.0 * (atan2(n1, d1) + atan2(n2, d2)) * inv4pi;
            q_sum += ql; q_abs += fabs(ql);
            double ax = MVS_TWO_PI * ((double)x + 0.5) / (double)nx;
            sxc += fabs(ql) * cos(ax); sxs += fabs(ql) * sin(ax);
            syc += fabs(ql) * cy_ang; sys += fabs(ql) * sy_ang;
            double hex_x = cx * (m_soa[i_xm] + m2x - 2.0 * m1x) + cy * (m_soa[i_ym] + m4x - 2.0 * m1x);
            double hex_y = cx * (m_soa[n + i_xm] + m2y - 2.0 * m1y) + cy * (m_soa[n + i_ym] + m4y - 2.0 * m1y);
            double hex_z = cx * (m_soa[2u * n + i_xm] + m2z - 2.0 * m1z) + cy * (m_soa[2u * n + i_ym] + m4z - 2.0 * m1z);
            double hdm_x = cdx * (m2z - m_soa[2u * n + i_xm]);
            double hdm_y = cdy * (m4z - m_soa[2u * n + i_ym]);
            double hdm_z = -cdx * (m2x - m_soa[i_xm]) - cdy * (m4y - m_soa[n + i_ym]);
            e_tot += -0.5 * mu0_ms * (m1x * (hex_x + hdm_x) + m1y * (hex_y + hdm_y) + m1z * (hex_z + hdm_z))
                     - (double)p->k_u * m1z * m1z
                     - mu0_ms * (m1x * p->h_ext[0] + m1y * p->h_ext[1] + m1z * p->h_ext[2]);
        }
    }
    double x_c = 0.5 * (double)nx * (double)p->dx;
    double y_c = 0.5 * (double)ny * (double)p->dy;
    if (q_abs > 1e-12) {
        double ax = atan2(sxs, sxc); if (ax < 0.0) ax += MVS_TWO_PI;
        double ay = atan2(sys, syc); if (ay < 0.0) ay += MVS_TWO_PI;
        x_c = (ax / MVS_TWO_PI) * (double)nx * (double)p->dx - 0.5 * (double)p->dx;
        y_c = (ay / MVS_TWO_PI) * (double)ny * (double)p->dy - 0.5 * (double)p->dy;
        if (x_c < 0.0) x_c += (double)nx * (double)p->dx;
        if (y_c < 0.0) y_c += (double)ny * (double)p->dy;
    }
    met_out[0] = (float)q_sum;
    met_out[1] = (float)x_c;
    met_out[2] = (float)y_c;
    met_out[3] = (float)(e_tot * vol);
}

static void mvs_sky_ref_d(const mvs_state *s, float *out_f, float met_out[4])
{
    const bm_mag_skyrmion_params *p = &s->sky_p;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t n = (size_t)nx * ny;
    const float *min_f = (const float *)s->in0.contents;
    double *cur = (double *)malloc(3u * n * sizeof(double));
    double *acc = (double *)malloc(3u * n * sizeof(double));
    double *s0 = (double *)malloc(3u * n * sizeof(double));
    double *s1 = (double *)malloc(3u * n * sizeof(double));
    if (!cur || !acc || !s0 || !s1) { free(cur); free(acc); free(s0); free(s1); return; }
    for (size_t i = 0u; i < 3u * n; i++) cur[i] = (double)min_f[i];
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double a2p1 = 1.0 + (double)p->alpha * (double)p->alpha;
    const double gp = (double)p->gamma / a2p1;
    const double cex = (2.0 * (double)p->a_ex) / mu0_ms;
    const double cx = cex / ((double)p->dx * (double)p->dx);
    const double cy = cex / ((double)p->dy * (double)p->dy);
    const double cani = (2.0 * (double)p->k_u) / mu0_ms;
    const double cdx = (double)p->d_dmi / (mu0_ms * (double)p->dx);
    const double cdy = (double)p->d_dmi / (mu0_ms * (double)p->dy);
    const double sot_dl = gp * ((double)p->sot_dl - (double)p->alpha * (double)p->sot_fl);
    const double sot_fl = gp * ((double)p->sot_fl + (double)p->alpha * (double)p->sot_dl);
    const double jn = hypot((double)p->j_dir[0], (double)p->j_dir[1]);
    const double psx = -(double)p->j_dir[1] / jn, psy = (double)p->j_dir[0] / jn;
    const double zux = 0.5 * ((double)p->u_zl[0] / (double)p->dx);
    const double zuy = 0.5 * ((double)p->u_zl[1] / (double)p->dy);
    const double zc1 = (1.0 + (double)p->alpha * (double)p->beta_zl) / a2p1;
    const double zc2 = ((double)p->beta_zl - (double)p->alpha) / a2p1;
    const double hx0 = p->h_ext[0], hy0 = p->h_ext[1], hz0 = p->h_ext[2];
    const double al = p->alpha, dt = p->dt;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const double *srcs[4] = {cur, s0, s1, s0};
        double *dsts[4] = {s0, s1, s0, cur};
        const double d_acc[4] = {dt / 6.0, dt / 3.0, dt / 3.0, dt / 6.0};
        const double d_stg[4] = {0.5 * dt, 0.5 * dt, dt, 0.0};
        for (int stg = 0; stg < 4; stg++) {
            const double *src = srcs[stg];
            double *dst = dsts[stg];
            double da = d_acc[stg], ds = d_stg[stg];
            dispatch_apply(ny, dq, ^(size_t y) {
                size_t ym = y > 0u ? y - 1u : (size_t)ny - 1u;
                size_t yp = y + 1u < ny ? y + 1u : 0u;
                size_t row = y * nx, r_ym = ym * nx, r_yp = yp * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    uint32_t xm = x > 0u ? x - 1u : nx - 1u;
                    uint32_t xp = x + 1u < nx ? x + 1u : 0u;
                    size_t i = row + x;
                    double mx = src[i], my = src[n + i], mz = src[2u * n + i];
                    double mx_l = src[row + xm], mx_r = src[row + xp];
                    double my_l = src[n + row + xm], my_r = src[n + row + xp];
                    double mz_l = src[2u * n + row + xm], mz_r = src[2u * n + row + xp];
                    double mx_d = src[r_ym + x], mx_u = src[r_yp + x];
                    double my_d = src[n + r_ym + x], my_u = src[n + r_yp + x];
                    double mz_d = src[2u * n + r_ym + x], mz_u = src[2u * n + r_yp + x];
                    double hx = hx0 + cx * (mx_l + mx_r - 2.0 * mx) + cy * (mx_d + mx_u - 2.0 * mx) + cdx * (mz_r - mz_l);
                    double hy = hy0 + cx * (my_l + my_r - 2.0 * my) + cy * (my_d + my_u - 2.0 * my) + cdy * (mz_u - mz_d);
                    double hz = hz0 + cani * mz + cx * (mz_l + mz_r - 2.0 * mz) + cy * (mz_d + mz_u - 2.0 * mz)
                              - cdx * (mx_r - mx_l) - cdy * (my_u - my_d);
                    double c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;
                    double c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;
                    double kx = -gp * (c1x + al * c2x);
                    double ky = -gp * (c1y + al * c2y);
                    double kz = -gp * (c1z + al * c2z);
                    double q1x = -mz * psy, q1y = mz * psx, q1z = mx * psy - my * psx;
                    double q2x = my * q1z - mz * q1y, q2y = mz * q1x - mx * q1z, q2z = mx * q1y - my * q1x;
                    kx += sot_dl * q2x - sot_fl * q1x;
                    ky += sot_dl * q2y - sot_fl * q1y;
                    kz += sot_dl * q2z - sot_fl * q1z;
                    double dux = zux * (mx_r - mx_l) + zuy * (mx_u - mx_d);
                    double duy = zux * (my_r - my_l) + zuy * (my_u - my_d);
                    double duz = zux * (mz_r - mz_l) + zuy * (mz_u - mz_d);
                    double md_u = mx * dux + my * duy + mz * duz;
                    double tx = dux - md_u * mx, ty = duy - md_u * my, tz = duz - md_u * mz;
                    double mxt_x = my * tz - mz * ty, mxt_y = mz * tx - mx * tz, mxt_z = mx * ty - my * tx;
                    kx += -zc1 * tx + zc2 * mxt_x;
                    ky += -zc1 * ty + zc2 * mxt_y;
                    kz += -zc1 * tz + zc2 * mxt_z;
                    if (stg == 0) {
                        acc[i] = mx + da * kx; acc[n + i] = my + da * ky; acc[2u * n + i] = mz + da * kz;
                        dst[i] = mx + ds * kx; dst[n + i] = my + ds * ky; dst[2u * n + i] = mz + ds * kz;
                    } else if (stg < 3) {
                        acc[i] += da * kx; acc[n + i] += da * ky; acc[2u * n + i] += da * kz;
                        dst[i] = cur[i] + ds * kx; dst[n + i] = cur[n + i] + ds * ky; dst[2u * n + i] = cur[2u * n + i] + ds * kz;
                    } else {
                        double rx = acc[i] + da * kx, ry = acc[n + i] + da * ky, rz = acc[2u * n + i] + da * kz;
                        double inv = 1.0 / sqrt(rx * rx + ry * ry + rz * rz);
                        dst[i] = rx * inv; dst[n + i] = ry * inv; dst[2u * n + i] = rz * inv;
                    }
                }
            });
        }
    }
    for (size_t i = 0u; i < 3u * n; i++) out_f[i] = (float)cur[i];
    mvs_sky_metrics_from_f32(out_f, p, met_out);
    free(cur); free(acc); free(s0); free(s1);
}

static double mvs_sw_solve_d(double th, double psi, double hk, double hc,
                             double h, uint32_t max_it, double tol)
{
    double scale = fmax(fabs(hk) + fabs(hc) + fabs(h), 1.0);
    double eps = tol * scale;
    for (uint32_t it = 0u; it < max_it; it++) {
        double d = th - psi;
        double s2 = sin(2.0 * d), c2 = cos(2.0 * d);
        double g = 0.5 * hk * s2 + h * sin(th);
        double curv = hk * c2 + h * cos(th);
        if (hc != 0.0) {
            g += 0.25 * hc * sin(4.0 * d);
            curv += hc * cos(4.0 * d);
        }
        if (fabs(g) <= eps && curv > 0.0) break;
        double step;
        if (curv > 1e-4 * scale) {
            step = -g / curv;
            if (step > 0.5) step = 0.5;
            if (step < -0.5) step = -0.5;
        } else {
            double dir = (fabs(g) > 1e-12 * scale) ? (g > 0.0 ? -1.0 : 1.0)
                                                   : (sin(th) >= 0.0 ? 1.0 : -1.0);
            step = 0.25 * dir;
        }
        th += step;
    }
    return th;
}

static void mvs_hyst_grain_d(const float gp[4], const bm_mag_hysteresis_params *p,
                             float *lout, float *mout)
{
    const uint32_t nf = p->n_field_steps, n2 = 2u * nf;
    const double hmax = p->h_max, mu0 = p->mu0, tol = p->tol;
    const double inv_nfm1 = 1.0 / (double)(nf - 1u), dh = 2.0 * hmax * inv_nfm1;
    const double psi = gp[0], ku = gp[1], ms = gp[2], kc = gp[3];
    const double mu0_ms = mu0 * ms;
    const double hk = (2.0 * ku) / mu0_ms, hc = (2.0 * kc) / mu0_ms;
    double th_d = 0.0, th_u = MVS_PI, prev_th = 0.0, best_jmp = 0.0, best_th_hi = 0.0;
    uint32_t best_j = 0u;
    for (uint32_t k = 0u; k < nf; k++) {
        double hd = hmax * (1.0 - 2.0 * (double)k * inv_nfm1);
        th_d = mvs_sw_solve_d(th_d, psi, hk, hc, hd, p->max_iters, tol);
        th_u = mvs_sw_solve_d(th_u, psi, hk, hc, -hd, p->max_iters, tol);
        float md = (float)cos(th_d), mu = (float)cos(th_u);
        lout[k] = md; lout[nf + k] = mu;
        if (k > 0u) {
            double jmp = fabs((double)md - (double)lout[k - 1u]) + fabs(th_d - prev_th);
            if (jmp > best_jmp) { best_jmp = jmp; best_j = k - 1u; best_th_hi = prev_th; }
        }
        prev_th = th_d;
    }
    double rev_err = 0.0, loss = 0.0;
    for (uint32_t k = 0u; k < nf; k++) {
        double d0 = (double)lout[k] - (double)lout[n2 - 1u - k];
        if (fabs(d0) > rev_err) rev_err = fabs(d0);
        if (k + 1u < nf) {
            double d1 = (double)lout[k + 1u] - (double)lout[n2 - 2u - k];
            loss += 0.5 * (d0 + d1) * dh;
        }
    }
    loss = fabs(loss) * mu0_ms;
    double mr = 0.0, h_c = 0.0, h_sw = 0.0;
    if (rev_err <= 1e-3) {
        loss = 0.0;
    } else {
        double kf = 0.5 * (double)(nf - 1u);
        uint32_t k0 = (uint32_t)kf;
        double fr = kf - (double)k0;
        mr = (1.0 - fr) * (double)lout[k0] + fr * (double)lout[k0 + 1u];
        if (best_jmp > 0.15) {
            double h_hi = hmax * (1.0 - 2.0 * (double)best_j * inv_nfm1);
            double h_lo = hmax * (1.0 - 2.0 * (double)(best_j + 1u) * inv_nfm1);
            double th_hi = best_th_hi;
            for (int bi = 0; bi < 22; bi++) {
                double hm = 0.5 * (h_hi + h_lo);
                double tm = mvs_sw_solve_d(th_hi, psi, hk, hc, hm, p->max_iters, tol);
                if (fabs(tm - th_hi) > 0.20) h_lo = hm;
                else { h_hi = hm; th_hi = tm; }
            }
            h_sw = fabs(0.5 * (h_hi + h_lo));
        }
        for (uint32_t k = 0u; k + 1u < nf; k++) {
            double a = lout[k], b = lout[k + 1u];
            if (a >= 0.0 && b <= 0.0) {
                double ha = hmax * (1.0 - 2.0 * (double)k * inv_nfm1);
                double hb = hmax * (1.0 - 2.0 * (double)(k + 1u) * inv_nfm1);
                if (k == best_j && h_sw > 0.0 && fabs(a - b) > 0.3) {
                    h_c = h_sw;
                } else if (a - b > 1e-12) {
                    h_c = fabs(ha + (a / (a - b)) * (hb - ha));
                } else {
                    h_c = fabs(0.5 * (ha + hb));
                }
                break;
            }
        }
    }
    mout[0] = (float)h_c; mout[1] = (float)mr;
    mout[2] = (float)loss; mout[3] = (float)h_sw;
}

static void mvs_hyst_ref_d(const mvs_state *s, float *lout, float *mout)
{
    const float *gr = (const float *)s->in0.contents;
    const uint32_t B = s->hys_p.n_grains, n2 = 2u * s->hys_p.n_field_steps;
    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t g) {
                       mvs_hyst_grain_d(gr + g * 4u, &s->hys_p,
                                        lout + g * n2, mout + g * 4u);
                   });
}

static void mvs_gneb_sys_d(const float *sp, const float *pin,
                           const bm_mag_gneb_params *p, float *pout,
                           float *eout, float *bout)
{
    const uint32_t P = p->n_images, Ns = p->n_spins, n_iters = p->n_iters;
    const uint32_t ci_start = (n_iters / 4u > 1u) ? (n_iters / 4u) : 1u;
    double m[64][8][3], v[64][8][3], F[64][8][3], tau[64][8][3], E[64];
    double ux = sp[0], uy = sp[1], uz = sp[2];
    double un = sqrt(ux * ux + uy * uy + uz * uz);
    ux /= un; uy /= un; uz /= un;
    double kuv = (double)sp[3] * (double)sp[5];
    double mmv = (double)p->mu0 * (double)sp[4] * (double)sp[5];
    double hx = sp[6], hy = sp[7], hz = sp[8], jex = sp[9];
    double esc = fmax(kuv, fmax(mmv * sqrt(hx * hx + hy * hy + hz * hz), fabs(jex)));
    double inv_esc = 1.0 / esc;
    for (uint32_t k = 0u; k < P; k++) {
        for (uint32_t s = 0u; s < Ns; s++) {
            const float *mv = pin + ((size_t)k * Ns + s) * 3u;
            double nrm = sqrt((double)mv[0]*mv[0] + (double)mv[1]*mv[1] + (double)mv[2]*mv[2]);
            m[k][s][0] = mv[0] / nrm; m[k][s][1] = mv[1] / nrm; m[k][s][2] = mv[2] / nrm;
            v[k][s][0] = v[k][s][1] = v[k][s][2] = 0.0;
        }
    }
    for (uint32_t it = 0u; it < n_iters; it++) {
        for (uint32_t k = 0u; k < P; k++) {
            double e = 0.0;
            for (uint32_t s = 0u; s < Ns; s++) {
                double md = m[k][s][0]*ux + m[k][s][1]*uy + m[k][s][2]*uz;
                e += kuv * (1.0 - md * md) - mmv * (m[k][s][0]*hx + m[k][s][1]*hy + m[k][s][2]*hz);
                if (jex != 0.0 && s + 1u < Ns) {
                    e += jex * (1.0 - (m[k][s][0]*m[k][s+1][0] + m[k][s][1]*m[k][s+1][1] + m[k][s][2]*m[k][s+1][2]));
                }
            }
            E[k] = e;
        }
        uint32_t k_ci = 1u;
        for (uint32_t k = 2u; k + 1u < P; k++) if (E[k] > E[k_ci]) k_ci = k;
        for (uint32_t k = 1u; k + 1u < P; k++) {
            double lp2 = 0.0, lm2 = 0.0, tp[8][3], tm[8][3];
            for (uint32_t s = 0u; s < Ns; s++) {
                double dxp = m[k+1][s][0]-m[k][s][0], dyp = m[k+1][s][1]-m[k][s][1], dzp = m[k+1][s][2]-m[k][s][2];
                double sxp = m[k+1][s][0]+m[k][s][0], syp = m[k+1][s][1]+m[k][s][1], szp = m[k+1][s][2]+m[k][s][2];
                double lps = 2.0 * atan2(sqrt(dxp*dxp+dyp*dyp+dzp*dzp), sqrt(sxp*sxp+syp*syp+szp*szp));
                double dxm = m[k][s][0]-m[k-1][s][0], dym = m[k][s][1]-m[k-1][s][1], dzm = m[k][s][2]-m[k-1][s][2];
                double sxm = m[k][s][0]+m[k-1][s][0], sym = m[k][s][1]+m[k-1][s][1], szm = m[k][s][2]+m[k-1][s][2];
                double lms = 2.0 * atan2(sqrt(dxm*dxm+dym*dym+dzm*dzm), sqrt(sxm*sxm+sym*sym+szm*szm));
                lp2 += lps * lps; lm2 += lms * lms;
                double dp = m[k+1][s][0]*m[k][s][0] + m[k+1][s][1]*m[k][s][1] + m[k+1][s][2]*m[k][s][2];
                double tpx = m[k+1][s][0]-dp*m[k][s][0], tpy = m[k+1][s][1]-dp*m[k][s][1], tpz = m[k+1][s][2]-dp*m[k][s][2];
                double ntp = sqrt(tpx*tpx+tpy*tpy+tpz*tpz);
                if (ntp > 1e-10) { tp[s][0]=tpx*lps/ntp; tp[s][1]=tpy*lps/ntp; tp[s][2]=tpz*lps/ntp; }
                else { tp[s][0]=tp[s][1]=tp[s][2]=0.0; }
                double dm = m[k-1][s][0]*m[k][s][0] + m[k-1][s][1]*m[k][s][1] + m[k-1][s][2]*m[k][s][2];
                double tmx = -(m[k-1][s][0]-dm*m[k][s][0]), tmy = -(m[k-1][s][1]-dm*m[k][s][1]), tmz = -(m[k-1][s][2]-dm*m[k][s][2]);
                double ntm = sqrt(tmx*tmx+tmy*tmy+tmz*tmz);
                if (ntm > 1e-10) { tm[s][0]=tmx*lms/ntm; tm[s][1]=tmy*lms/ntm; tm[s][2]=tmz*lms/ntm; }
                else { tm[s][0]=tm[s][1]=tm[s][2]=0.0; }
            }
            double lp = sqrt(lp2), lm = sqrt(lm2);
            double wp = 1.0, wm = 0.0;
            if (E[k+1] > E[k] && E[k] > E[k-1]) { wp = 1.0; wm = 0.0; }
            else if (E[k+1] < E[k] && E[k] < E[k-1]) { wp = 0.0; wm = 1.0; }
            else {
                double dmax = fmax(fabs(E[k+1]-E[k]), fabs(E[k-1]-E[k]));
                double dmin = fmin(fabs(E[k+1]-E[k]), fabs(E[k-1]-E[k]));
                if (dmax > 0.0) { double r = dmin / dmax; wp = (E[k+1]>E[k-1])?1.0:r; wm = (E[k+1]>E[k-1])?r:1.0; }
                else { wp = 1.0; wm = 1.0; }
            }
            double tn2 = 0.0;
            for (uint32_t s = 0u; s < Ns; s++) {
                double tx = wp*tp[s][0]+wm*tm[s][0], ty = wp*tp[s][1]+wm*tm[s][1], tz = wp*tp[s][2]+wm*tm[s][2];
                double d = tx*m[k][s][0]+ty*m[k][s][1]+tz*m[k][s][2];
                tau[k][s][0]=tx-d*m[k][s][0]; tau[k][s][1]=ty-d*m[k][s][1]; tau[k][s][2]=tz-d*m[k][s][2];
                tn2 += tau[k][s][0]*tau[k][s][0]+tau[k][s][1]*tau[k][s][1]+tau[k][s][2]*tau[k][s][2];
            }
            if (tn2 > 1e-24) {
                double itn = 1.0 / sqrt(tn2);
                for (uint32_t s = 0u; s < Ns; s++) { tau[k][s][0]*=itn; tau[k][s][1]*=itn; tau[k][s][2]*=itn; }
            }
            double fg[8][3], fpar = 0.0;
            for (uint32_t s = 0u; s < Ns; s++) {
                double md = m[k][s][0]*ux+m[k][s][1]*uy+m[k][s][2]*uz;
                double gx = mmv*hx + 2.0*kuv*md*ux, gy = mmv*hy + 2.0*kuv*md*uy, gz = mmv*hz + 2.0*kuv*md*uz;
                if (jex != 0.0) {
                    if (s > 0u) { gx += jex*m[k][s-1][0]; gy += jex*m[k][s-1][1]; gz += jex*m[k][s-1][2]; }
                    if (s + 1u < Ns) { gx += jex*m[k][s+1][0]; gy += jex*m[k][s+1][1]; gz += jex*m[k][s+1][2]; }
                }
                gx *= inv_esc; gy *= inv_esc; gz *= inv_esc;
                double d = gx*m[k][s][0]+gy*m[k][s][1]+gz*m[k][s][2];
                fg[s][0]=gx-d*m[k][s][0]; fg[s][1]=gy-d*m[k][s][1]; fg[s][2]=gz-d*m[k][s][2];
                fpar += fg[s][0]*tau[k][s][0]+fg[s][1]*tau[k][s][1]+fg[s][2]*tau[k][s][2];
            }
            int is_ci = (p->climbing_image != 0u && it >= ci_start && k == k_ci);
            double pc = is_ci ? (-2.0 * fpar) : ((double)p->spring_k * (lp - lm) - fpar);
            for (uint32_t s = 0u; s < Ns; s++) {
                F[k][s][0] = fg[s][0] + pc * tau[k][s][0];
                F[k][s][1] = fg[s][1] + pc * tau[k][s][1];
                F[k][s][2] = fg[s][2] + pc * tau[k][s][2];
            }
        }
        for (uint32_t k = 1u; k + 1u < P; k++) {
            double pv = 0.0, v2 = 0.0, f2 = 0.0;
            for (uint32_t s = 0u; s < Ns; s++) {
                pv += v[k][s][0]*F[k][s][0]+v[k][s][1]*F[k][s][1]+v[k][s][2]*F[k][s][2];
                v2 += v[k][s][0]*v[k][s][0]+v[k][s][1]*v[k][s][1]+v[k][s][2]*v[k][s][2];
                f2 += F[k][s][0]*F[k][s][0]+F[k][s][1]*F[k][s][1]+F[k][s][2]*F[k][s][2];
            }
            if (pv > 0.0 && f2 > 1e-24) {
                double bl = (double)p->damping * sqrt(v2 / f2);
                for (uint32_t s = 0u; s < Ns; s++) {
                    v[k][s][0] = (1.0 - p->damping)*v[k][s][0] + bl*F[k][s][0];
                    v[k][s][1] = (1.0 - p->damping)*v[k][s][1] + bl*F[k][s][1];
                    v[k][s][2] = (1.0 - p->damping)*v[k][s][2] + bl*F[k][s][2];
                }
            } else {
                for (uint32_t s = 0u; s < Ns; s++) v[k][s][0] = v[k][s][1] = v[k][s][2] = 0.0;
            }
            for (uint32_t s = 0u; s < Ns; s++) {
                v[k][s][0] += p->step_size * F[k][s][0];
                v[k][s][1] += p->step_size * F[k][s][1];
                v[k][s][2] += p->step_size * F[k][s][2];
                double dmx = p->step_size*v[k][s][0], dmy = p->step_size*v[k][s][1], dmz = p->step_size*v[k][s][2];
                double th = sqrt(dmx*dmx+dmy*dmy+dmz*dmz);
                if (th > 0.25) { double c = 0.25/th; dmx*=c; dmy*=c; dmz*=c; th=0.25; }
                if (th > 1e-10) {
                    double dx = dmx/th, dy = dmy/th, dz = dmz/th;
                    double ct = cos(th), stv = sin(th);
                    double mnx = ct*m[k][s][0]+stv*dx, mny = ct*m[k][s][1]+stv*dy, mnz = ct*m[k][s][2]+stv*dz;
                    double inv = 1.0 / sqrt(mnx*mnx+mny*mny+mnz*mnz);
                    double rx = mnx*inv, ry = mny*inv, rz = mnz*inv;
                    double vu = v[k][s][0]*dx + v[k][s][1]*dy + v[k][s][2]*dz;
                    double vnx = v[k][s][0] - (stv*m[k][s][0]+(1.0-ct)*dx)*vu;
                    double vny = v[k][s][1] - (stv*m[k][s][1]+(1.0-ct)*dy)*vu;
                    double vnz = v[k][s][2] - (stv*m[k][s][2]+(1.0-ct)*dz)*vu;
                    double vm = vnx*rx + vny*ry + vnz*rz;
                    v[k][s][0] = vnx - vm*rx; v[k][s][1] = vny - vm*ry; v[k][s][2] = vnz - vm*rz;
                    m[k][s][0] = rx; m[k][s][1] = ry; m[k][s][2] = rz;
                }
            }
        }
    }
    for (uint32_t k = 0u; k < P; k++) {
        double e = 0.0;
        for (uint32_t s = 0u; s < Ns; s++) {
            double md = m[k][s][0]*ux + m[k][s][1]*uy + m[k][s][2]*uz;
            e += kuv * (1.0 - md * md) - mmv * (m[k][s][0]*hx + m[k][s][1]*hy + m[k][s][2]*hz);
            if (jex != 0.0 && s + 1u < Ns) {
                e += jex * (1.0 - (m[k][s][0]*m[k][s+1][0] + m[k][s][1]*m[k][s+1][1] + m[k][s][2]*m[k][s+1][2]));
            }
            size_t o = ((size_t)k * Ns + s) * 3u;
            pout[o] = (float)m[k][s][0]; pout[o + 1u] = (float)m[k][s][1]; pout[o + 2u] = (float)m[k][s][2];
        }
        E[k] = e; eout[k] = (float)e;
    }
    uint32_t k_ci = 1u;
    for (uint32_t k = 2u; k + 1u < P; k++) if (E[k] > E[k_ci]) k_ci = k;
    double g2 = 0.0;
    for (uint32_t s = 0u; s < Ns; s++) {
        double md = m[k_ci][s][0]*ux+m[k_ci][s][1]*uy+m[k_ci][s][2]*uz;
        double gx = mmv*hx + 2.0*kuv*md*ux, gy = mmv*hy + 2.0*kuv*md*uy, gz = mmv*hz + 2.0*kuv*md*uz;
        if (jex != 0.0) {
            if (s > 0u) { gx += jex*m[k_ci][s-1][0]; gy += jex*m[k_ci][s-1][1]; gz += jex*m[k_ci][s-1][2]; }
            if (s + 1u < Ns) { gx += jex*m[k_ci][s+1][0]; gy += jex*m[k_ci][s+1][1]; gz += jex*m[k_ci][s+1][2]; }
        }
        gx *= inv_esc; gy *= inv_esc; gz *= inv_esc;
        double d = gx*m[k_ci][s][0]+gy*m[k_ci][s][1]+gz*m[k_ci][s][2];
        double fx = gx-d*m[k_ci][s][0], fy = gy-d*m[k_ci][s][1], fz = gz-d*m[k_ci][s][2];
        g2 += fx*fx + fy*fy + fz*fz;
    }
    bout[0] = (float)(E[k_ci] - E[0]);
    bout[1] = (float)(E[k_ci] - E[P - 1u]);
    bout[2] = (float)sqrt(g2);
    bout[3] = (float)k_ci;
}

static void mvs_gneb_ref_d(const mvs_state *s, float *pout, float *eout, float *bout)
{
    const float *sys = (const float *)s->in0.contents;
    const float *pin = (const float *)s->in1.contents;
    const uint32_t B = s->gneb_p.n_systems, P = s->gneb_p.n_images, Ns = s->gneb_p.n_spins;
    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) {
                       mvs_gneb_sys_d(sys + i * 10u, pin + i * P * Ns * 3u,
                                      &s->gneb_p, pout + i * P * Ns * 3u,
                                      eout + i * P, bout + i * 4u);
                   });
}

static void mvs_thermal_ref_d(const mvs_state *s, float *mout, float *aout)
{
    const bm_mag_thermal_params *p = &s->th_p;
    const float *min_f = (const float *)s->in0.contents;
    const uint32_t B = p->n_spins, ns = p->n_steps;
    const uint32_t k0 = (uint32_t)(p->seed & 0xFFFFFFFFu), k1 = (uint32_t)(p->seed >> 32);
    const double dt = p->dt, hdt = 0.5 * dt, al = p->alpha;
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double gp = (double)p->gamma / (1.0 + al * al);
    const double cani = (2.0 * (double)p->k_u) / mu0_ms;
    const double sig = sqrt((2.0 * al * ((double)p->k_b / (double)p->vol) * (double)p->temp_k / mu0_ms) / ((double)p->gamma * dt));
    const double hx = p->h_ext[0], hy = p->h_ext[1], hz = p->h_ext[2];
    dispatch_apply(B, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t i) {
                       double mx = min_f[3u * i], my = min_f[3u * i + 1u], mz = min_f[3u * i + 2u];
                       double n0 = sqrt(mx * mx + my * my + mz * mz);
                       mx /= n0; my /= n0; mz /= n0;
                       double smx = 0.0, smy = 0.0, smz = 0.0;
                       for (uint32_t step = 0u; step < ns; step++) {
                           uint32_t r[4];
                           mvs_philox4x32_10((uint32_t)i, step, MVS_PHILOX_TAG, 0u, k0, k1, r);
                           double u0 = ((double)r[0] + 0.5) / 4294967296.0;
                           double u1 = ((double)r[1] + 0.5) / 4294967296.0;
                           double u2 = ((double)r[2] + 0.5) / 4294967296.0;
                           double u3 = ((double)r[3] + 0.5) / 4294967296.0;
                           double rad0 = sqrt(-2.0 * log(u0)), ang0 = MVS_TWO_PI * u1;
                           double rad1 = sqrt(-2.0 * log(u2)), ang1 = MVS_TWO_PI * u3;
                           double htx = hx + sig * rad0 * cos(ang0);
                           double hty = hy + sig * rad0 * sin(ang0);
                           double htz = hz + sig * rad1 * cos(ang1);
                           double h1z = htz + cani * mz;
                           double c1x = my * h1z - mz * hty, c1y = mz * htx - mx * h1z, c1z = mx * hty - my * htx;
                           double d1x = my * c1z - mz * c1y, d1y = mz * c1x - mx * c1z, d1z = mx * c1y - my * c1x;
                           double k1x = -gp * (c1x + al * d1x), k1y = -gp * (c1y + al * d1y), k1z = -gp * (c1z + al * d1z);
                           double px = mx + dt * k1x, py = my + dt * k1y, pz = mz + dt * k1z;
                           double np = 1.0 / sqrt(px * px + py * py + pz * pz);
                           px *= np; py *= np; pz *= np;
                           double h2z = htz + cani * pz;
                           double c2x = py * h2z - pz * hty, c2y = pz * htx - px * h2z, c2z = px * hty - py * htx;
                           double d2x = py * c2z - pz * c2y, d2y = pz * c2x - px * c2z, d2z = px * c2y - py * c2x;
                           double k2x = -gp * (c2x + al * d2x), k2y = -gp * (c2y + al * d2y), k2z = -gp * (c2z + al * d2z);
                           mx += hdt * (k1x + k2x); my += hdt * (k1y + k2y); mz += hdt * (k1z + k2z);
                           double nm = 1.0 / sqrt(mx * mx + my * my + mz * mz);
                           mx *= nm; my *= nm; mz *= nm;
                           smx += mx; smy += my; smz += mz;
                       }
                       mout[3u * i] = (float)mx; mout[3u * i + 1u] = (float)my; mout[3u * i + 2u] = (float)mz;
                       double inv = 1.0 / (double)ns;
                       aout[4u * i] = (float)(smx * inv);
                       aout[4u * i + 1u] = (float)(smy * inv);
                       aout[4u * i + 2u] = (float)(smz * inv);
                       aout[4u * i + 3u] = (float)(((double)p->k_u * (1.0 - mz * mz) - mu0_ms * (mx * hx + my * hy + mz * hz)) * (double)p->vol);
                   });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (LLG, Demag FFT, Skyrmion)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mvs_mps_llg_rhs(MPSGraph *g, MPSGraphTensor *m,
                                       const bm_mag_llg_params *p)
{
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double gp = (double)p->gamma / (1.0 + (double)p->alpha * (double)p->alpha);
    const double cex = (2.0 * (double)p->a_ex) / mu0_ms;
    const double cx = cex / ((double)p->dx * (double)p->dx);
    const double cy = cex / ((double)p->dy * (double)p->dy);
    const double cz = cex / ((double)p->dz * (double)p->dz);
    const double cani = (2.0 * (double)p->k_u) / mu0_ms;
    const double stt_dl = gp * ((double)p->stt_dl - (double)p->alpha * (double)p->stt_fl);
    const double stt_fl = gp * ((double)p->stt_fl + (double)p->alpha * (double)p->stt_dl);

    MPSGraphTensor *t2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *m2 = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:m name:nil];
    MPSGraphTensor *lap = nil;
    if (nx > 1u) {
        MPSGraphTensor *px = [g padTensor:m withPaddingMode:MPSGraphPaddingModeClampToEdge
                              leftPadding:@[@0, @0, @0, @1] rightPadding:@[@0, @0, @0, @1]
                            constantValue:0.0 name:nil];
        MPSGraphTensor *xl = [g sliceTensor:px dimension:3 start:0 length:nx name:nil];
        MPSGraphTensor *xr = [g sliceTensor:px dimension:3 start:2 length:nx name:nil];
        MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:xl secondaryTensor:xr name:nil] secondaryTensor:m2 name:nil];
        lap = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cx dataType:MPSDataTypeFloat32] secondaryTensor:dx name:nil];
    }
    if (ny > 1u) {
        MPSGraphTensor *py = [g padTensor:m withPaddingMode:MPSGraphPaddingModeClampToEdge
                              leftPadding:@[@0, @0, @1, @0] rightPadding:@[@0, @0, @1, @0]
                            constantValue:0.0 name:nil];
        MPSGraphTensor *yl = [g sliceTensor:py dimension:2 start:0 length:ny name:nil];
        MPSGraphTensor *yr = [g sliceTensor:py dimension:2 start:2 length:ny name:nil];
        MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:yl secondaryTensor:yr name:nil] secondaryTensor:m2 name:nil];
        MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cy dataType:MPSDataTypeFloat32] secondaryTensor:dy name:nil];
        lap = lap ? [g additionWithPrimaryTensor:lap secondaryTensor:ty name:nil] : ty;
    }
    if (nz > 1u) {
        MPSGraphTensor *pz = [g padTensor:m withPaddingMode:MPSGraphPaddingModeClampToEdge
                              leftPadding:@[@0, @1, @0, @0] rightPadding:@[@0, @1, @0, @0]
                            constantValue:0.0 name:nil];
        MPSGraphTensor *zl = [g sliceTensor:pz dimension:1 start:0 length:nz name:nil];
        MPSGraphTensor *zr = [g sliceTensor:pz dimension:1 start:2 length:nz name:nil];
        MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:zl secondaryTensor:zr name:nil] secondaryTensor:m2 name:nil];
        MPSGraphTensor *tz = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cz dataType:MPSDataTypeFloat32] secondaryTensor:dz name:nil];
        lap = lap ? [g additionWithPrimaryTensor:lap secondaryTensor:tz name:nil] : tz;
    }
    MPSGraphTensor *mx = [g sliceTensor:m dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *my = [g sliceTensor:m dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *mz = [g sliceTensor:m dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *hx = [g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:0 length:1 name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[0] dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *hy = [g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:1 length:1 name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[1] dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *hz_ani = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cani dataType:MPSDataTypeFloat32] secondaryTensor:mz name:nil];
    MPSGraphTensor *hz = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:2 length:1 name:nil] secondaryTensor:hz_ani name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[2] dataType:MPSDataTypeFloat32] name:nil];

    MPSGraphTensor *c1x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:hz name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:hy name:nil] name:nil];
    MPSGraphTensor *c1y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:hx name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:hz name:nil] name:nil];
    MPSGraphTensor *c1z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:hy name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:hx name:nil] name:nil];
    MPSGraphTensor *c2x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:c1z name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:c1y name:nil] name:nil];
    MPSGraphTensor *c2y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:c1x name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:c1z name:nil] name:nil];
    MPSGraphTensor *c2z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:c1y name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:c1x name:nil] name:nil];
    MPSGraphTensor *tal = [g constantWithScalar:p->alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tngp = [g constantWithScalar:-gp dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kx = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1x secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2x name:nil] name:nil] name:nil];
    MPSGraphTensor *ky = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1y secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2y name:nil] name:nil] name:nil];
    MPSGraphTensor *kz = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1z secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2z name:nil] name:nil] name:nil];

    // STT with p_spin = (0,0,1)
    MPSGraphTensor *tsdl = [g constantWithScalar:stt_dl dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tsfl = [g constantWithScalar:stt_fl dataType:MPSDataTypeFloat32];
    MPSGraphTensor *q2x = [g multiplicationWithPrimaryTensor:mx secondaryTensor:mz name:nil];
    MPSGraphTensor *q2y = [g multiplicationWithPrimaryTensor:my secondaryTensor:mz name:nil];
    MPSGraphTensor *q2z = [g negativeWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:mx name:nil] secondaryTensor:[g squareWithTensor:my name:nil] name:nil] name:nil];
    kx = [g additionWithPrimaryTensor:kx secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tsfl secondaryTensor:my name:nil] name:nil] name:nil];
    ky = [g additionWithPrimaryTensor:ky secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tsfl secondaryTensor:mx name:nil] name:nil] name:nil];
    kz = [g additionWithPrimaryTensor:kz secondaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2z name:nil] name:nil];
    return [g concatTensors:@[kx, ky, kz] dimension:0 name:nil];
}

static int mvs_build_mps_llg(mvs_state *s)
{
    NSArray<NSNumber *> *sh = @[@3, @(s->llg_p.nz), @(s->llg_p.ny), @(s->llg_p.nx)];
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *m0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m0"];
    const double dt = s->llg_p.dt;
    MPSGraphTensor *k1 = mvs_mps_llg_rhs(g, m0, &s->llg_p);
    MPSGraphTensor *m1 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * dt dataType:MPSDataTypeFloat32] secondaryTensor:k1 name:nil] name:nil];
    MPSGraphTensor *k2 = mvs_mps_llg_rhs(g, m1, &s->llg_p);
    MPSGraphTensor *m2 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * dt dataType:MPSDataTypeFloat32] secondaryTensor:k2 name:nil] name:nil];
    MPSGraphTensor *k3 = mvs_mps_llg_rhs(g, m2, &s->llg_p);
    MPSGraphTensor *m3 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:dt dataType:MPSDataTypeFloat32] secondaryTensor:k3 name:nil] name:nil];
    MPSGraphTensor *k4 = mvs_mps_llg_rhs(g, m3, &s->llg_p);
    MPSGraphTensor *s14 = [g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil];
    MPSGraphTensor *s23 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil];
    MPSGraphTensor *raw = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:dt / 6.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:s14 secondaryTensor:s23 name:nil] name:nil] name:nil];
    MPSGraphTensor *nrm = [g squareRootWithTensor:[g reductionSumWithTensor:[g squareWithTensor:raw name:nil] axis:0 name:nil] name:nil];
    MPSGraphTensor *out = [g divisionWithPrimaryTensor:raw secondaryTensor:nrm name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!mvs_bundle_compile(&s->mb_step, g, @[m0], @[st], @[out])) return 0;

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tmp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_tmp shape:sh dataType:MPSDataTypeFloat32];
    // Ensure final step lands in td_b0
    int odd = (s->llg_p.n_steps & 1u) != 0u;
    mvs_args_bind(&s->ma_init, &s->mb_step, @[td_in], @[odd ? td_b0 : td_tmp]);
    mvs_args_bind(&s->ma_ab, &s->mb_step, @[odd ? td_b0 : td_tmp], @[odd ? td_tmp : td_b0]);
    mvs_args_bind(&s->ma_ba, &s->mb_step, @[odd ? td_tmp : td_b0], @[odd ? td_b0 : td_tmp]);
    return 1;
}

static int mvs_build_mps_demag(mvs_state *s)
{
    const uint32_t nx = s->dem_p.nx, ny = s->dem_p.ny, nz = s->dem_p.nz;
    const uint32_t px = s->dem_px, py = s->dem_py, pz = s->dem_pz, pxh = s->dem_pxh;
    if (px == 1u) return 0;
    const int is2d = (pz == 1u);
    NSArray<NSNumber *> *sh_in = is2d ? @[@3, @(ny), @(nx)] : @[@3, @(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *sh_k = is2d ? @[@1, @(py), @(pxh)] : @[@1, @(pz), @(py), @(pxh)];
    NSArray<NSNumber *> *axes = is2d ? @[@1, @2] : @[@1, @2, @3];
    const size_t spec_n = (size_t)pz * py * pxh;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *m0 = [g placeholderWithShape:sh_in dataType:MPSDataTypeFloat32 name:@"m0"];
    MPSGraphTensor *mp = is2d
        ? [g padTensor:m0 withPaddingMode:MPSGraphPaddingModeZero
           leftPadding:@[@0, @0, @0] rightPadding:@[@0, @(py - ny), @(px - nx)]
         constantValue:0.0 name:nil]
        : [g padTensor:m0 withPaddingMode:MPSGraphPaddingModeZero
           leftPadding:@[@0, @0, @0, @0] rightPadding:@[@0, @(pz - nz), @(py - ny), @(px - nx)]
         constantValue:0.0 name:nil];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    fd_f.roundToOddHermitean = NO;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;
    fd_i.roundToOddHermitean = NO;

    MPSGraphTensor *F = [g realToHermiteanFFTWithTensor:mp axes:axes descriptor:fd_f name:nil];
    MPSGraphTensor *Fr = [g realPartOfTensor:F name:nil];
    MPSGraphTensor *Fi = [g imaginaryPartOfTensor:F name:nil];
    MPSGraphTensor *rx = [g sliceTensor:Fr dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *ry = [g sliceTensor:Fr dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *rz = [g sliceTensor:Fr dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *ix = [g sliceTensor:Fi dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *iy = [g sliceTensor:Fi dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *iz = [g sliceTensor:Fi dimension:0 start:2 length:1 name:nil];

    NSData *d0 = [NSData dataWithBytes:s->dem_khat length:spec_n * sizeof(float)];
    NSData *d1 = [NSData dataWithBytes:s->dem_khat + spec_n length:spec_n * sizeof(float)];
    NSData *d2 = [NSData dataWithBytes:s->dem_khat + 2u * spec_n length:spec_n * sizeof(float)];
    NSData *d3 = [NSData dataWithBytes:s->dem_khat + 3u * spec_n length:spec_n * sizeof(float)];
    MPSGraphTensor *nxx = [g constantWithData:d0 shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *nyy = [g constantWithData:d1 shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *nzz = [g constantWithData:d2 shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *nxy = [g constantWithData:d3 shape:sh_k dataType:MPSDataTypeFloat32];

    MPSGraphTensor *hrx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxx secondaryTensor:rx name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:nxy secondaryTensor:ry name:nil] name:nil];
    MPSGraphTensor *hix = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxx secondaryTensor:ix name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:nxy secondaryTensor:iy name:nil] name:nil];
    MPSGraphTensor *hry = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxy secondaryTensor:rx name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:nyy secondaryTensor:ry name:nil] name:nil];
    MPSGraphTensor *hiy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxy secondaryTensor:ix name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:nyy secondaryTensor:iy name:nil] name:nil];
    MPSGraphTensor *hrz = [g multiplicationWithPrimaryTensor:nzz secondaryTensor:rz name:nil];
    MPSGraphTensor *hiz = [g multiplicationWithPrimaryTensor:nzz secondaryTensor:iz name:nil];

    if (!is2d) {
        NSData *d4 = [NSData dataWithBytes:s->dem_khat + 4u * spec_n length:spec_n * sizeof(float)];
        NSData *d5 = [NSData dataWithBytes:s->dem_khat + 5u * spec_n length:spec_n * sizeof(float)];
        MPSGraphTensor *nxz = [g constantWithData:d4 shape:sh_k dataType:MPSDataTypeFloat32];
        MPSGraphTensor *nyz = [g constantWithData:d5 shape:sh_k dataType:MPSDataTypeFloat32];
        hrx = [g additionWithPrimaryTensor:hrx secondaryTensor:[g multiplicationWithPrimaryTensor:nxz secondaryTensor:rz name:nil] name:nil];
        hix = [g additionWithPrimaryTensor:hix secondaryTensor:[g multiplicationWithPrimaryTensor:nxz secondaryTensor:iz name:nil] name:nil];
        hry = [g additionWithPrimaryTensor:hry secondaryTensor:[g multiplicationWithPrimaryTensor:nyz secondaryTensor:rz name:nil] name:nil];
        hiy = [g additionWithPrimaryTensor:hiy secondaryTensor:[g multiplicationWithPrimaryTensor:nyz secondaryTensor:iz name:nil] name:nil];
        hrz = [g additionWithPrimaryTensor:hrz secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxz secondaryTensor:rx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:nyz secondaryTensor:ry name:nil] name:nil] name:nil];
        hiz = [g additionWithPrimaryTensor:hiz secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:nxz secondaryTensor:ix name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:nyz secondaryTensor:iy name:nil] name:nil] name:nil];
    }

    MPSGraphTensor *Hr = [g concatTensors:@[hrx, hry, hrz] dimension:0 name:nil];
    MPSGraphTensor *Hi = [g concatTensors:@[hix, hiy, hiz] dimension:0 name:nil];
    MPSGraphTensor *Hc = [g complexTensorWithRealTensor:Hr imaginaryTensor:Hi name:nil];
    MPSGraphTensor *hp = [g HermiteanToRealFFTWithTensor:Hc axes:axes descriptor:fd_i name:nil];
    MPSGraphTensor *hs = [g multiplicationWithPrimaryTensor:[g constantWithScalar:-(double)s->dem_p.m_s dataType:MPSDataTypeFloat32] secondaryTensor:hp name:nil];
    MPSGraphTensor *out = hs;
    if (is2d) {
        out = [g sliceTensor:out dimension:1 start:0 length:ny name:nil];
        out = [g sliceTensor:out dimension:2 start:0 length:nx name:nil];
    } else {
        out = [g sliceTensor:out dimension:1 start:0 length:nz name:nil];
        out = [g sliceTensor:out dimension:2 start:0 length:ny name:nil];
        out = [g sliceTensor:out dimension:3 start:0 length:nx name:nil];
    }

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh_in dataType:MPSDataTypeFloat32];
    if (!mvs_bundle_compile(&s->mb_step, g, @[m0], @[st], @[out])) return 0;
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_in dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_in dataType:MPSDataTypeFloat32];
    mvs_args_bind(&s->ma_init, &s->mb_step, @[td_in], @[td_b0]);
    return 1;
}

static MPSGraphTensor *mvs_mps_roll_x(MPSGraph *g, MPSGraphTensor *t, uint32_t nx, int shift)
{
    if (shift == 1) {
        MPSGraphTensor *a = [g sliceTensor:t dimension:2 start:nx - 1u length:1 name:nil];
        MPSGraphTensor *b = [g sliceTensor:t dimension:2 start:0 length:nx - 1u name:nil];
        return [g concatTensors:@[a, b] dimension:2 name:nil];
    }
    MPSGraphTensor *a = [g sliceTensor:t dimension:2 start:1 length:nx - 1u name:nil];
    MPSGraphTensor *b = [g sliceTensor:t dimension:2 start:0 length:1 name:nil];
    return [g concatTensors:@[a, b] dimension:2 name:nil];
}

static MPSGraphTensor *mvs_mps_roll_y(MPSGraph *g, MPSGraphTensor *t, uint32_t ny, int shift)
{
    if (shift == 1) {
        MPSGraphTensor *a = [g sliceTensor:t dimension:1 start:ny - 1u length:1 name:nil];
        MPSGraphTensor *b = [g sliceTensor:t dimension:1 start:0 length:ny - 1u name:nil];
        return [g concatTensors:@[a, b] dimension:1 name:nil];
    }
    MPSGraphTensor *a = [g sliceTensor:t dimension:1 start:1 length:ny - 1u name:nil];
    MPSGraphTensor *b = [g sliceTensor:t dimension:1 start:0 length:1 name:nil];
    return [g concatTensors:@[a, b] dimension:1 name:nil];
}

static MPSGraphTensor *mvs_mps_sky_rhs(MPSGraph *g, MPSGraphTensor *m,
                                       const bm_mag_skyrmion_params *p)
{
    const uint32_t nx = p->nx, ny = p->ny;
    const double mu0_ms = (double)p->mu0 * (double)p->m_s;
    const double a2p1 = 1.0 + (double)p->alpha * (double)p->alpha;
    const double gp = (double)p->gamma / a2p1;
    const double cex = (2.0 * (double)p->a_ex) / mu0_ms;
    const double cx = cex / ((double)p->dx * (double)p->dx);
    const double cy = cex / ((double)p->dy * (double)p->dy);
    const double cani = (2.0 * (double)p->k_u) / mu0_ms;
    const double cdx = (double)p->d_dmi / (mu0_ms * (double)p->dx);
    const double cdy = (double)p->d_dmi / (mu0_ms * (double)p->dy);
    const double sot_dl = gp * ((double)p->sot_dl - (double)p->alpha * (double)p->sot_fl);
    const double sot_fl = gp * ((double)p->sot_fl + (double)p->alpha * (double)p->sot_dl);
    const double jn = hypot((double)p->j_dir[0], (double)p->j_dir[1]);
    const double psx = -(double)p->j_dir[1] / jn, psy = (double)p->j_dir[0] / jn;
    const double zux = 0.5 * ((double)p->u_zl[0] / (double)p->dx);
    const double zuy = 0.5 * ((double)p->u_zl[1] / (double)p->dy);
    const double zc1 = (1.0 + (double)p->alpha * (double)p->beta_zl) / a2p1;
    const double zc2 = ((double)p->beta_zl - (double)p->alpha) / a2p1;

    MPSGraphTensor *ml = mvs_mps_roll_x(g, m, nx, 1);
    MPSGraphTensor *mr = mvs_mps_roll_x(g, m, nx, -1);
    MPSGraphTensor *md = mvs_mps_roll_y(g, m, ny, 1);
    MPSGraphTensor *mu = mvs_mps_roll_y(g, m, ny, -1);
    MPSGraphTensor *m2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:m name:nil];
    MPSGraphTensor *lx = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cx dataType:MPSDataTypeFloat32]
                                          secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:ml secondaryTensor:mr name:nil] secondaryTensor:m2 name:nil] name:nil];
    MPSGraphTensor *ly = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cy dataType:MPSDataTypeFloat32]
                                          secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:md secondaryTensor:mu name:nil] secondaryTensor:m2 name:nil] name:nil];
    MPSGraphTensor *lap = [g additionWithPrimaryTensor:lx secondaryTensor:ly name:nil];
    MPSGraphTensor *dmx = [g subtractionWithPrimaryTensor:mr secondaryTensor:ml name:nil];
    MPSGraphTensor *dmy = [g subtractionWithPrimaryTensor:mu secondaryTensor:md name:nil];

    MPSGraphTensor *mx = [g sliceTensor:m dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *my = [g sliceTensor:m dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *mz = [g sliceTensor:m dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *dmx_x = [g sliceTensor:dmx dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *dmx_z = [g sliceTensor:dmx dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *dmy_y = [g sliceTensor:dmy dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *dmy_z = [g sliceTensor:dmy dimension:0 start:2 length:1 name:nil];

    MPSGraphTensor *tcdx = [g constantWithScalar:cdx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tcdy = [g constantWithScalar:cdy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hx = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:0 length:1 name:nil]
                                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:tcdx secondaryTensor:dmx_z name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[0] dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *hy = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:1 length:1 name:nil]
                                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:tcdy secondaryTensor:dmy_z name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[1] dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *hdm_z = [g negativeWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tcdx secondaryTensor:dmx_x name:nil]
                                                               secondaryTensor:[g multiplicationWithPrimaryTensor:tcdy secondaryTensor:dmy_y name:nil] name:nil] name:nil];
    MPSGraphTensor *hz = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g sliceTensor:lap dimension:0 start:2 length:1 name:nil]
                                                                   secondaryTensor:[g additionWithPrimaryTensor:hdm_z secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:cani dataType:MPSDataTypeFloat32] secondaryTensor:mz name:nil] name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:p->h_ext[2] dataType:MPSDataTypeFloat32] name:nil];

    MPSGraphTensor *c1x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:hz name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:hy name:nil] name:nil];
    MPSGraphTensor *c1y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:hx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:hz name:nil] name:nil];
    MPSGraphTensor *c1z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:hy name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:hx name:nil] name:nil];
    MPSGraphTensor *c2x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:c1z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:c1y name:nil] name:nil];
    MPSGraphTensor *c2y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:c1x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:c1z name:nil] name:nil];
    MPSGraphTensor *c2z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:c1y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:c1x name:nil] name:nil];
    MPSGraphTensor *tal = [g constantWithScalar:p->alpha dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tngp = [g constantWithScalar:-gp dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kx = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1x secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2x name:nil] name:nil] name:nil];
    MPSGraphTensor *ky = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1y secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2y name:nil] name:nil] name:nil];
    MPSGraphTensor *kz = [g multiplicationWithPrimaryTensor:tngp secondaryTensor:[g additionWithPrimaryTensor:c1z secondaryTensor:[g multiplicationWithPrimaryTensor:tal secondaryTensor:c2z name:nil] name:nil] name:nil];

    // SOT (p_s = (psx, psy, 0))
    MPSGraphTensor *tpsx = [g constantWithScalar:psx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tpsy = [g constantWithScalar:psy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *q1x = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:tpsy name:nil] name:nil];
    MPSGraphTensor *q1y = [g multiplicationWithPrimaryTensor:mz secondaryTensor:tpsx name:nil];
    MPSGraphTensor *q1z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:tpsy name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:tpsx name:nil] name:nil];
    MPSGraphTensor *q2x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:q1z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:q1y name:nil] name:nil];
    MPSGraphTensor *q2y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:q1x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:q1z name:nil] name:nil];
    MPSGraphTensor *q2z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:q1y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:q1x name:nil] name:nil];
    MPSGraphTensor *tsdl = [g constantWithScalar:sot_dl dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tsfl = [g constantWithScalar:sot_fl dataType:MPSDataTypeFloat32];
    kx = [g additionWithPrimaryTensor:kx secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tsfl secondaryTensor:q1x name:nil] name:nil] name:nil];
    ky = [g additionWithPrimaryTensor:ky secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2y name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tsfl secondaryTensor:q1y name:nil] name:nil] name:nil];
    kz = [g additionWithPrimaryTensor:kz secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tsdl secondaryTensor:q2z name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tsfl secondaryTensor:q1z name:nil] name:nil] name:nil];

    // Zhang-Li
    MPSGraphTensor *du = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:zux dataType:MPSDataTypeFloat32] secondaryTensor:dmx name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:zuy dataType:MPSDataTypeFloat32] secondaryTensor:dmy name:nil] name:nil];
    MPSGraphTensor *mdu = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:m secondaryTensor:du name:nil] axis:0 name:nil];
    MPSGraphTensor *tt = [g subtractionWithPrimaryTensor:du secondaryTensor:[g multiplicationWithPrimaryTensor:mdu secondaryTensor:m name:nil] name:nil];
    MPSGraphTensor *tx = [g sliceTensor:tt dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *ty = [g sliceTensor:tt dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *tz = [g sliceTensor:tt dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *mxt_x = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:tz name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:ty name:nil] name:nil];
    MPSGraphTensor *mxt_y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mz secondaryTensor:tx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:tz name:nil] name:nil];
    MPSGraphTensor *mxt_z = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mx secondaryTensor:ty name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:my secondaryTensor:tx name:nil] name:nil];
    MPSGraphTensor *tz1 = [g constantWithScalar:-zc1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tz2 = [g constantWithScalar:zc2 dataType:MPSDataTypeFloat32];
    kx = [g additionWithPrimaryTensor:kx secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tz1 secondaryTensor:tx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tz2 secondaryTensor:mxt_x name:nil] name:nil] name:nil];
    ky = [g additionWithPrimaryTensor:ky secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tz1 secondaryTensor:ty name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tz2 secondaryTensor:mxt_y name:nil] name:nil] name:nil];
    kz = [g additionWithPrimaryTensor:kz secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tz1 secondaryTensor:tz name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:tz2 secondaryTensor:mxt_z name:nil] name:nil] name:nil];
    return [g concatTensors:@[kx, ky, kz] dimension:0 name:nil];
}

static int mvs_build_mps_skyrmion(mvs_state *s)
{
    NSArray<NSNumber *> *sh = @[@3, @(s->sky_p.ny), @(s->sky_p.nx)];
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *m0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"m0"];
    const double dt = s->sky_p.dt;
    MPSGraphTensor *k1 = mvs_mps_sky_rhs(g, m0, &s->sky_p);
    MPSGraphTensor *m1 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * dt dataType:MPSDataTypeFloat32] secondaryTensor:k1 name:nil] name:nil];
    MPSGraphTensor *k2 = mvs_mps_sky_rhs(g, m1, &s->sky_p);
    MPSGraphTensor *m2 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * dt dataType:MPSDataTypeFloat32] secondaryTensor:k2 name:nil] name:nil];
    MPSGraphTensor *k3 = mvs_mps_sky_rhs(g, m2, &s->sky_p);
    MPSGraphTensor *m3 = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:dt dataType:MPSDataTypeFloat32] secondaryTensor:k3 name:nil] name:nil];
    MPSGraphTensor *k4 = mvs_mps_sky_rhs(g, m3, &s->sky_p);
    MPSGraphTensor *s14 = [g additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil];
    MPSGraphTensor *s23 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil];
    MPSGraphTensor *raw = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:dt / 6.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:s14 secondaryTensor:s23 name:nil] name:nil] name:nil];
    MPSGraphTensor *nrm = [g squareRootWithTensor:[g reductionSumWithTensor:[g squareWithTensor:raw name:nil] axis:0 name:nil] name:nil];
    MPSGraphTensor *out = [g divisionWithPrimaryTensor:raw secondaryTensor:nrm name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!mvs_bundle_compile(&s->mb_step, g, @[m0], @[st], @[out])) return 0;

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tmp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_tmp shape:sh dataType:MPSDataTypeFloat32];
    int odd = (s->sky_p.n_steps & 1u) != 0u;
    mvs_args_bind(&s->ma_init, &s->mb_step, @[td_in], @[odd ? td_b0 : td_tmp]);
    mvs_args_bind(&s->ma_ab, &s->mb_step, @[odd ? td_b0 : td_tmp], @[odd ? td_tmp : td_b0]);
    mvs_args_bind(&s->ma_ba, &s->mb_step, @[odd ? td_tmp : td_b0], @[odd ? td_b0 : td_tmp]);
    return 1;
}

// ---------------------------------------------------------------------------
// Accelerate (vDSP / vForce) + 10c GCD & Zero-Malloc 10c GCD Baselines
// (ZERO calls into libbaremetal!)
// ---------------------------------------------------------------------------

static void mvs_run_llg_cpu(mvs_state *s, int use_vdsp)
{
    const bm_mag_llg_params *p = &s->llg_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t vox = (size_t)nx * ny * nz;
    const float *min_f = (const float *)s->in0.contents;
    float *mout = (float *)s->b0.contents;
    float *cur = s->aux0, *acc = s->aux1, *s0 = s->aux2, *s1 = s->aux3;
    memcpy(cur, min_f, 3u * vox * sizeof(float));
    const float mu0_ms = p->mu0 * p->m_s;
    const float gp = p->gamma / (1.0f + p->alpha * p->alpha);
    const float cex = (2.0f * p->a_ex) / mu0_ms;
    const float cx = cex / (p->dx * p->dx), cy = cex / (p->dy * p->dy), cz = cex / (p->dz * p->dz);
    const float cani = (2.0f * p->k_u) / mu0_ms;
    const float stt_dl = gp * (p->stt_dl - p->alpha * p->stt_fl);
    const float stt_fl = gp * (p->stt_fl + p->alpha * p->stt_dl);
    const float hx0 = p->h_ext[0], hy0 = p->h_ext[1], hz0 = p->h_ext[2];
    const float al = p->alpha, dt = p->dt;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const float *srcs[4] = {cur, s0, s1, s0};
        float *dsts[4] = {s0, s1, s0, (step + 1u == p->n_steps) ? mout : cur};
        const float d_acc[4] = {dt / 6.0f, dt / 3.0f, dt / 3.0f, dt / 6.0f};
        const float d_stg[4] = {0.5f * dt, 0.5f * dt, dt, 0.0f};
        for (int stg = 0; stg < 4; stg++) {
            const float *src = srcs[stg];
            float *dst = dsts[stg];
            float da = d_acc[stg], ds = d_stg[stg];
            dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t rows = ny * nz;
                uint32_t r0 = (uint32_t)(((uint64_t)rows * t) / MVS_CPU_THREADS);
                uint32_t r1 = (uint32_t)(((uint64_t)rows * (t + 1u)) / MVS_CPU_THREADS);
                float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
                float *whx = ws, *why = ws + nx, *whz = ws + 2u * nx;
                float *wkx = ws + 3u * nx, *wky = ws + 4u * nx, *wkz = ws + 5u * nx;
                float *wnrm = ws + 6u * nx;
                for (uint32_t row_id = r0; row_id < r1; row_id++) {
                    uint32_t z = row_id / ny, y = row_id - z * ny;
                    uint32_t zm = z > 0u ? z - 1u : 0u, zp = z + 1u < nz ? z + 1u : nz - 1u;
                    uint32_t ym = y > 0u ? y - 1u : 0u, yp = y + 1u < ny ? y + 1u : ny - 1u;
                    size_t row = (size_t)row_id * nx;
                    size_t r_ym = ((size_t)z * ny + ym) * nx, r_yp = ((size_t)z * ny + yp) * nx;
                    size_t r_zm = ((size_t)zm * ny + y) * nx, r_zp = ((size_t)zp * ny + y) * nx;
                    if (use_vdsp && nx >= 4u) {
                        const float *sx = src + row, *sy = src + vox + row, *sz = src + 2u * vox + row;
                        float m2cx = -2.0f * (cx + cy + cz);
                        vDSP_vfill(&hx0, whx, 1, nx);
                        vDSP_vfill(&hy0, why, 1, nx);
                        vDSP_vfill(&hz0, whz, 1, nx);
                        vDSP_vsma(sx, 1, &m2cx, whx, 1, whx, 1, nx);
                        vDSP_vsma(sy, 1, &m2cx, why, 1, why, 1, nx);
                        float m2z = m2cx + cani;
                        vDSP_vsma(sz, 1, &m2z, whz, 1, whz, 1, nx);
                        vDSP_vsma(src + r_ym, 1, &cy, whx, 1, whx, 1, nx);
                        vDSP_vsma(src + r_yp, 1, &cy, whx, 1, whx, 1, nx);
                        vDSP_vsma(src + vox + r_ym, 1, &cy, why, 1, why, 1, nx);
                        vDSP_vsma(src + vox + r_yp, 1, &cy, why, 1, why, 1, nx);
                        vDSP_vsma(src + 2u * vox + r_ym, 1, &cy, whz, 1, whz, 1, nx);
                        vDSP_vsma(src + 2u * vox + r_yp, 1, &cy, whz, 1, whz, 1, nx);
                        vDSP_vsma(src + r_zm, 1, &cz, whx, 1, whx, 1, nx);
                        vDSP_vsma(src + r_zp, 1, &cz, whx, 1, whx, 1, nx);
                        vDSP_vsma(src + vox + r_zm, 1, &cz, why, 1, why, 1, nx);
                        vDSP_vsma(src + vox + r_zp, 1, &cz, why, 1, why, 1, nx);
                        vDSP_vsma(src + 2u * vox + r_zm, 1, &cz, whz, 1, whz, 1, nx);
                        vDSP_vsma(src + 2u * vox + r_zp, 1, &cz, whz, 1, whz, 1, nx);
                        vDSP_vsma(sx, 1, &cx, whx + 1u, 1, whx + 1u, 1, nx - 1u);
                        vDSP_vsma(sx + 1u, 1, &cx, whx, 1, whx, 1, nx - 1u);
                        whx[0] += cx * sx[0]; whx[nx - 1u] += cx * sx[nx - 1u];
                        vDSP_vsma(sy, 1, &cx, why + 1u, 1, why + 1u, 1, nx - 1u);
                        vDSP_vsma(sy + 1u, 1, &cx, why, 1, why, 1, nx - 1u);
                        why[0] += cx * sy[0]; why[nx - 1u] += cx * sy[nx - 1u];
                        vDSP_vsma(sz, 1, &cx, whz + 1u, 1, whz + 1u, 1, nx - 1u);
                        vDSP_vsma(sz + 1u, 1, &cx, whz, 1, whz, 1, nx - 1u);
                        whz[0] += cx * sz[0]; whz[nx - 1u] += cx * sz[nx - 1u];
                        for (uint32_t x = 0u; x < nx; x++) {
                            float mx = sx[x], my = sy[x], mz = sz[x];
                            float hx = whx[x], hy = why[x], hz = whz[x];
                            float c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;
                            float c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;
                            wkx[x] = -gp * (c1x + al * c2x) + stt_dl * (mx * mz) - stt_fl * my;
                            wky[x] = -gp * (c1y + al * c2y) + stt_dl * (my * mz) + stt_fl * mx;
                            wkz[x] = -gp * (c1z + al * c2z) - stt_dl * (mx * mx + my * my);
                        }
                        if (stg == 0) {
                            vDSP_vsma(wkx, 1, &da, sx, 1, acc + row, 1, nx);
                            vDSP_vsma(wky, 1, &da, sy, 1, acc + vox + row, 1, nx);
                            vDSP_vsma(wkz, 1, &da, sz, 1, acc + 2u * vox + row, 1, nx);
                            vDSP_vsma(wkx, 1, &ds, sx, 1, dst + row, 1, nx);
                            vDSP_vsma(wky, 1, &ds, sy, 1, dst + vox + row, 1, nx);
                            vDSP_vsma(wkz, 1, &ds, sz, 1, dst + 2u * vox + row, 1, nx);
                        } else if (stg < 3) {
                            vDSP_vsma(wkx, 1, &da, acc + row, 1, acc + row, 1, nx);
                            vDSP_vsma(wky, 1, &da, acc + vox + row, 1, acc + vox + row, 1, nx);
                            vDSP_vsma(wkz, 1, &da, acc + 2u * vox + row, 1, acc + 2u * vox + row, 1, nx);
                            vDSP_vsma(wkx, 1, &ds, cur + row, 1, dst + row, 1, nx);
                            vDSP_vsma(wky, 1, &ds, cur + vox + row, 1, dst + vox + row, 1, nx);
                            vDSP_vsma(wkz, 1, &ds, cur + 2u * vox + row, 1, dst + 2u * vox + row, 1, nx);
                        } else {
                            vDSP_vsma(wkx, 1, &da, acc + row, 1, whx, 1, nx);
                            vDSP_vsma(wky, 1, &da, acc + vox + row, 1, why, 1, nx);
                            vDSP_vsma(wkz, 1, &da, acc + 2u * vox + row, 1, whz, 1, nx);
                            vDSP_vsq(whx, 1, wnrm, 1, nx);
                            vDSP_vma(why, 1, why, 1, wnrm, 1, wnrm, 1, nx);
                            vDSP_vma(whz, 1, whz, 1, wnrm, 1, wnrm, 1, nx);
                            int nxi = (int)nx;
                            vvrsqrtf(wnrm, wnrm, &nxi);
                            vDSP_vmul(whx, 1, wnrm, 1, dst + row, 1, nx);
                            vDSP_vmul(why, 1, wnrm, 1, dst + vox + row, 1, nx);
                            vDSP_vmul(whz, 1, wnrm, 1, dst + 2u * vox + row, 1, nx);
                        }
                    } else {
                        for (uint32_t x = 0u; x < nx; x++) {
                            uint32_t xm = x > 0u ? x - 1u : 0u, xp = x + 1u < nx ? x + 1u : nx - 1u;
                            size_t i = row + x;
                            float mx = src[i], my = src[vox + i], mz = src[2u * vox + i];
                            float hx = hx0 + cx * (src[row + xm] + src[row + xp] - 2.0f * mx)
                                           + cy * (src[r_ym + x] + src[r_yp + x] - 2.0f * mx)
                                           + cz * (src[r_zm + x] + src[r_zp + x] - 2.0f * mx);
                            float hy = hy0 + cx * (src[vox + row + xm] + src[vox + row + xp] - 2.0f * my)
                                           + cy * (src[vox + r_ym + x] + src[vox + r_yp + x] - 2.0f * my)
                                           + cz * (src[vox + r_zm + x] + src[vox + r_zp + x] - 2.0f * my);
                            float hz = hz0 + cani * mz
                                           + cx * (src[2u * vox + row + xm] + src[2u * vox + row + xp] - 2.0f * mz)
                                           + cy * (src[2u * vox + r_ym + x] + src[2u * vox + r_yp + x] - 2.0f * mz)
                                           + cz * (src[2u * vox + r_zm + x] + src[2u * vox + r_zp + x] - 2.0f * mz);
                            float c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;
                            float c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;
                            float kx = -gp * (c1x + al * c2x) + stt_dl * (mx * mz) - stt_fl * my;
                            float ky = -gp * (c1y + al * c2y) + stt_dl * (my * mz) + stt_fl * mx;
                            float kz = -gp * (c1z + al * c2z) - stt_dl * (mx * mx + my * my);
                            if (stg == 0) {
                                acc[i] = mx + da * kx; acc[vox + i] = my + da * ky; acc[2u * vox + i] = mz + da * kz;
                                dst[i] = mx + ds * kx; dst[vox + i] = my + ds * ky; dst[2u * vox + i] = mz + ds * kz;
                            } else if (stg < 3) {
                                acc[i] += da * kx; acc[vox + i] += da * ky; acc[2u * vox + i] += da * kz;
                                dst[i] = cur[i] + ds * kx; dst[vox + i] = cur[vox + i] + ds * ky; dst[2u * vox + i] = cur[2u * vox + i] + ds * kz;
                            } else {
                                float rx = acc[i] + da * kx, ry = acc[vox + i] + da * ky, rz = acc[2u * vox + i] + da * kz;
                                float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
                                dst[i] = rx * inv; dst[vox + i] = ry * inv; dst[2u * vox + i] = rz * inv;
                            }
                        }
                    }
                }
            });
        }
    }
}

static void mvs_run_demag_cpu(mvs_state *s, int use_vdsp)
{
    const uint32_t nx = s->dem_p.nx, ny = s->dem_p.ny, nz = s->dem_p.nz;
    const uint32_t px = s->dem_px, py = s->dem_py, pz = s->dem_pz, pxh = s->dem_pxh;
    const size_t vox = (size_t)nx * ny * nz;
    const size_t spec_n = (size_t)pz * py * pxh;
    const float *min_f = (const float *)s->in0.contents;
    float *hout = (float *)s->b0.contents;
    if (px == 1u) {
        hout[0] = -s->dem_p.m_s * s->dem_khat[0] * min_f[0];
        hout[1] = -s->dem_p.m_s * s->dem_khat[1] * min_f[1];
        hout[2] = -s->dem_p.m_s * s->dem_khat[2] * min_f[2];
        return;
    }
    float *sre = s->aux0, *sim = s->aux1;
    const uint32_t lx = mvs_log2_u32(px), ly = mvs_log2_u32(py), lz = pz > 1u ? mvs_log2_u32(pz) : 0u;
    const uint32_t half_x = px >> 1u;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Phase 1: X forward R2C
    dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t tot = 3u * nz * ny;
        uint32_t j0 = (uint32_t)(((uint64_t)tot * t) / MVS_CPU_THREADS);
        uint32_t j1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / MVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        float *lr = ws, *li = ws + px, *tmp = ws + 2u * px;
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * ny), rem = job - cc * (nz * ny);
            uint32_t z = rem / ny, y = rem - z * ny;
            const float *src = min_f + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
            size_t doff = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
            if (use_vdsp) {
                memcpy(tmp, src, nx * sizeof(float));
                memset(tmp + nx, 0, (px - nx) * sizeof(float));
                DSPSplitComplex sc = {lr, li};
                vDSP_ctoz((const DSPComplex *)tmp, 2, &sc, 1, half_x);
                vDSP_fft_zrip(s->vdsp_fft, &sc, 1, lx, kFFTDirection_Forward);
                sre[doff] = lr[0]; sim[doff] = 0.0f;
                sre[doff + half_x] = li[0]; sim[doff + half_x] = 0.0f;
                memcpy(sre + doff + 1u, lr + 1u, (half_x - 1u) * sizeof(float));
                memcpy(sim + doff + 1u, li + 1u, (half_x - 1u) * sizeof(float));
            } else {
                memcpy(lr, src, nx * sizeof(float));
                memset(lr + nx, 0, (px - nx) * sizeof(float));
                memset(li, 0, px * sizeof(float));
                mvs_fft1d_f(lr, li, px, 0);
                memcpy(sre + doff, lr, pxh * sizeof(float));
                memcpy(sim + doff, li, pxh * sizeof(float));
            }
        }
    });

    if (pz == 1u) {
        dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t x0 = (uint32_t)(((uint64_t)pxh * t) / MVS_CPU_THREADS);
            uint32_t x1 = (uint32_t)(((uint64_t)pxh * (t + 1u)) / MVS_CPU_THREADS);
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *r0 = ws, *i0 = r0 + py, *r1 = i0 + py, *i1 = r1 + py, *r2 = i1 + py, *i2 = r2 + py;
            for (uint32_t kx = x0; kx < x1; kx++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t id = (size_t)y * pxh + kx;
                    r0[y] = sre[id]; i0[y] = sim[id];
                    r1[y] = sre[spec_n + id]; i1[y] = sim[spec_n + id];
                    r2[y] = sre[2u * spec_n + id]; i2[y] = sim[2u * spec_n + id];
                }
                memset(r0 + ny, 0, (py - ny) * sizeof(float)); memset(i0 + ny, 0, (py - ny) * sizeof(float));
                memset(r1 + ny, 0, (py - ny) * sizeof(float)); memset(i1 + ny, 0, (py - ny) * sizeof(float));
                memset(r2 + ny, 0, (py - ny) * sizeof(float)); memset(i2 + ny, 0, (py - ny) * sizeof(float));
                if (use_vdsp) {
                    DSPSplitComplex c0 = {r0, i0}, c1 = {r1, i1}, c2 = {r2, i2};
                    vDSP_fft_zip(s->vdsp_fft, &c0, 1, ly, kFFTDirection_Forward);
                    vDSP_fft_zip(s->vdsp_fft, &c1, 1, ly, kFFTDirection_Forward);
                    vDSP_fft_zip(s->vdsp_fft, &c2, 1, ly, kFFTDirection_Forward);
                } else {
                    mvs_fft1d_f(r0, i0, py, 0); mvs_fft1d_f(r1, i1, py, 0); mvs_fft1d_f(r2, i2, py, 0);
                }
                for (uint32_t ky = 0u; ky < py; ky++) {
                    size_t ki = (size_t)ky * pxh + kx;
                    float nxx = s->dem_khat[ki], nyy = s->dem_khat[spec_n + ki];
                    float nzz = s->dem_khat[2u * spec_n + ki], nxy = s->dem_khat[3u * spec_n + ki];
                    float a0 = r0[ky], b0 = i0[ky], a1 = r1[ky], b1 = i1[ky];
                    r0[ky] = nxx * a0 + nxy * a1; i0[ky] = nxx * b0 + nxy * b1;
                    r1[ky] = nxy * a0 + nyy * a1; i1[ky] = nxy * b0 + nyy * b1;
                    r2[ky] *= nzz; i2[ky] *= nzz;
                }
                if (use_vdsp) {
                    DSPSplitComplex c0 = {r0, i0}, c1 = {r1, i1}, c2 = {r2, i2};
                    vDSP_fft_zip(s->vdsp_fft, &c0, 1, ly, kFFTDirection_Inverse);
                    vDSP_fft_zip(s->vdsp_fft, &c1, 1, ly, kFFTDirection_Inverse);
                    vDSP_fft_zip(s->vdsp_fft, &c2, 1, ly, kFFTDirection_Inverse);
                } else {
                    mvs_fft1d_f(r0, i0, py, 1); mvs_fft1d_f(r1, i1, py, 1); mvs_fft1d_f(r2, i2, py, 1);
                }
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t id = (size_t)y * pxh + kx;
                    sre[id] = r0[y]; sim[id] = i0[y];
                    sre[spec_n + id] = r1[y]; sim[spec_n + id] = i1[y];
                    sre[2u * spec_n + id] = r2[y]; sim[2u * spec_n + id] = i2[y];
                }
            }
        });
    } else {
        dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t tot = 3u * nz * pxh;
            uint32_t j0 = (uint32_t)(((uint64_t)tot * t) / MVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / MVS_CPU_THREADS);
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *lr = ws, *li = ws + py;
            for (uint32_t job = j0; job < j1; job++) {
                uint32_t cc = job / (nz * pxh), rem = job - cc * (nz * pxh);
                uint32_t z = rem / pxh, kx = rem - z * pxh;
                size_t base = (size_t)cc * spec_n + (size_t)z * py * pxh + kx;
                for (uint32_t y = 0u; y < ny; y++) { lr[y] = sre[base + (size_t)y * pxh]; li[y] = sim[base + (size_t)y * pxh]; }
                memset(lr + ny, 0, (py - ny) * sizeof(float)); memset(li + ny, 0, (py - ny) * sizeof(float));
                if (use_vdsp) { DSPSplitComplex c = {lr, li}; vDSP_fft_zip(s->vdsp_fft, &c, 1, ly, kFFTDirection_Forward); }
                else mvs_fft1d_f(lr, li, py, 0);
                for (uint32_t y = 0u; y < py; y++) { sre[base + (size_t)y * pxh] = lr[y]; sim[base + (size_t)y * pxh] = li[y]; }
            }
        });
        dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t tot = py * pxh;
            uint32_t j0 = (uint32_t)(((uint64_t)tot * t) / MVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / MVS_CPU_THREADS);
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *r0 = ws, *i0 = r0 + pz, *r1 = i0 + pz, *i1 = r1 + pz, *r2 = i1 + pz, *i2 = r2 + pz;
            size_t stride = (size_t)py * pxh;
            for (uint32_t pen = j0; pen < j1; pen++) {
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t id = (size_t)z * stride + pen;
                    r0[z] = sre[id]; i0[z] = sim[id];
                    r1[z] = sre[spec_n + id]; i1[z] = sim[spec_n + id];
                    r2[z] = sre[2u * spec_n + id]; i2[z] = sim[2u * spec_n + id];
                }
                memset(r0 + nz, 0, (pz - nz) * sizeof(float)); memset(i0 + nz, 0, (pz - nz) * sizeof(float));
                memset(r1 + nz, 0, (pz - nz) * sizeof(float)); memset(i1 + nz, 0, (pz - nz) * sizeof(float));
                memset(r2 + nz, 0, (pz - nz) * sizeof(float)); memset(i2 + nz, 0, (pz - nz) * sizeof(float));
                if (use_vdsp) {
                    DSPSplitComplex c0 = {r0, i0}, c1 = {r1, i1}, c2 = {r2, i2};
                    vDSP_fft_zip(s->vdsp_fft, &c0, 1, lz, kFFTDirection_Forward);
                    vDSP_fft_zip(s->vdsp_fft, &c1, 1, lz, kFFTDirection_Forward);
                    vDSP_fft_zip(s->vdsp_fft, &c2, 1, lz, kFFTDirection_Forward);
                } else {
                    mvs_fft1d_f(r0, i0, pz, 0); mvs_fft1d_f(r1, i1, pz, 0); mvs_fft1d_f(r2, i2, pz, 0);
                }
                for (uint32_t kz = 0u; kz < pz; kz++) {
                    size_t ki = (size_t)kz * stride + pen;
                    float nxx = s->dem_khat[ki], nyy = s->dem_khat[spec_n + ki], nzz = s->dem_khat[2u * spec_n + ki];
                    float nxy = s->dem_khat[3u * spec_n + ki], nxz = s->dem_khat[4u * spec_n + ki], nyz = s->dem_khat[5u * spec_n + ki];
                    float a0 = r0[kz], b0 = i0[kz], a1 = r1[kz], b1 = i1[kz], a2 = r2[kz], b2 = i2[kz];
                    r0[kz] = nxx * a0 + nxy * a1 + nxz * a2; i0[kz] = nxx * b0 + nxy * b1 + nxz * b2;
                    r1[kz] = nxy * a0 + nyy * a1 + nyz * a2; i1[kz] = nxy * b0 + nyy * b1 + nyz * b2;
                    r2[kz] = nxz * a0 + nyz * a1 + nzz * a2; i2[kz] = nxz * b0 + nyz * b1 + nzz * b2;
                }
                if (use_vdsp) {
                    DSPSplitComplex c0 = {r0, i0}, c1 = {r1, i1}, c2 = {r2, i2};
                    vDSP_fft_zip(s->vdsp_fft, &c0, 1, lz, kFFTDirection_Inverse);
                    vDSP_fft_zip(s->vdsp_fft, &c1, 1, lz, kFFTDirection_Inverse);
                    vDSP_fft_zip(s->vdsp_fft, &c2, 1, lz, kFFTDirection_Inverse);
                } else {
                    mvs_fft1d_f(r0, i0, pz, 1); mvs_fft1d_f(r1, i1, pz, 1); mvs_fft1d_f(r2, i2, pz, 1);
                }
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t id = (size_t)z * stride + pen;
                    sre[id] = r0[z]; sim[id] = i0[z];
                    sre[spec_n + id] = r1[z]; sim[spec_n + id] = i1[z];
                    sre[2u * spec_n + id] = r2[z]; sim[2u * spec_n + id] = i2[z];
                }
            }
        });
        dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t tot = 3u * nz * pxh;
            uint32_t j0 = (uint32_t)(((uint64_t)tot * t) / MVS_CPU_THREADS);
            uint32_t j1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / MVS_CPU_THREADS);
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *lr = ws, *li = ws + py;
            for (uint32_t job = j0; job < j1; job++) {
                uint32_t cc = job / (nz * pxh), rem = job - cc * (nz * pxh);
                uint32_t z = rem / pxh, kx = rem - z * pxh;
                size_t base = (size_t)cc * spec_n + (size_t)z * py * pxh + kx;
                for (uint32_t y = 0u; y < py; y++) { lr[y] = sre[base + (size_t)y * pxh]; li[y] = sim[base + (size_t)y * pxh]; }
                if (use_vdsp) { DSPSplitComplex c = {lr, li}; vDSP_fft_zip(s->vdsp_fft, &c, 1, ly, kFFTDirection_Inverse); }
                else mvs_fft1d_f(lr, li, py, 1);
                for (uint32_t y = 0u; y < ny; y++) { sre[base + (size_t)y * pxh] = lr[y]; sim[base + (size_t)y * pxh] = li[y]; }
            }
        });
    }

    const float sc = use_vdsp
        ? (float)(-(double)s->dem_p.m_s / (2.0 * (double)px * (double)py * (double)pz))
        : (float)(-(double)s->dem_p.m_s / ((double)px * (double)py * (double)pz));
    dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t tot = 3u * nz * ny;
        uint32_t j0 = (uint32_t)(((uint64_t)tot * t) / MVS_CPU_THREADS);
        uint32_t j1 = (uint32_t)(((uint64_t)tot * (t + 1u)) / MVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        float *lr = ws, *li = ws + px, *tmp = ws + 2u * px;
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * ny), rem = job - cc * (nz * ny);
            uint32_t z = rem / ny, y = rem - z * ny;
            size_t soff = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
            float *dst = hout + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
            if (use_vdsp) {
                lr[0] = sre[soff]; li[0] = sre[soff + half_x];
                memcpy(lr + 1u, sre + soff + 1u, (half_x - 1u) * sizeof(float));
                memcpy(li + 1u, sim + soff + 1u, (half_x - 1u) * sizeof(float));
                DSPSplitComplex c = {lr, li};
                vDSP_fft_zrip(s->vdsp_fft, &c, 1, lx, kFFTDirection_Inverse);
                vDSP_ztoc(&c, 1, (DSPComplex *)tmp, 2, half_x);
                vDSP_vsmul(tmp, 1, &sc, dst, 1, nx);
            } else {
                for (uint32_t k = 0u; k < pxh; k++) { lr[k] = sre[soff + k]; li[k] = sim[soff + k]; }
                for (uint32_t k = 1u; k < px - pxh + 1u; k++) { lr[px - k] = lr[k]; li[px - k] = -li[k]; }
                mvs_fft1d_f(lr, li, px, 1);
                for (uint32_t x = 0u; x < nx; x++) dst[x] = lr[x] * sc;
            }
        }
    });
}

static void mvs_run_sky_cpu(mvs_state *s, int use_vdsp)
{
    const bm_mag_skyrmion_params *p = &s->sky_p;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t n = (size_t)nx * ny;
    const float *min_f = (const float *)s->in0.contents;
    float *mout = (float *)s->b0.contents;
    float *met = (float *)s->b1.contents;
    float *cur = s->aux0, *acc = s->aux1, *s0 = s->aux2, *s1 = s->aux3;
    memcpy(cur, min_f, 3u * n * sizeof(float));
    const float mu0_ms = p->mu0 * p->m_s;
    const float a2p1 = 1.0f + p->alpha * p->alpha;
    const float gp = p->gamma / a2p1;
    const float cex = (2.0f * p->a_ex) / mu0_ms;
    const float cx = cex / (p->dx * p->dx), cy = cex / (p->dy * p->dy);
    const float cani = (2.0f * p->k_u) / mu0_ms;
    const float cdx = p->d_dmi / (mu0_ms * p->dx), cdy = p->d_dmi / (mu0_ms * p->dy);
    const float sot_dl = gp * (p->sot_dl - p->alpha * p->sot_fl);
    const float sot_fl = gp * (p->sot_fl + p->alpha * p->sot_dl);
    const float jn = hypotf(p->j_dir[0], p->j_dir[1]);
    const float psx = -p->j_dir[1] / jn, psy = p->j_dir[0] / jn;
    const float zux = 0.5f * (p->u_zl[0] / p->dx), zuy = 0.5f * (p->u_zl[1] / p->dy);
    const float zc1 = (1.0f + p->alpha * p->beta_zl) / a2p1;
    const float zc2 = (p->beta_zl - p->alpha) / a2p1;
    const float hx0 = p->h_ext[0], hy0 = p->h_ext[1], hz0 = p->h_ext[2];
    const float al = p->alpha, dt = p->dt;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const float *srcs[4] = {cur, s0, s1, s0};
        float *dsts[4] = {s0, s1, s0, (step + 1u == p->n_steps) ? mout : cur};
        const float d_acc[4] = {dt / 6.0f, dt / 3.0f, dt / 3.0f, dt / 6.0f};
        const float d_stg[4] = {0.5f * dt, 0.5f * dt, dt, 0.0f};
        for (int stg = 0; stg < 4; stg++) {
            const float *src = srcs[stg];
            float *dst = dsts[stg];
            float da = d_acc[stg], ds = d_stg[stg];
            dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
                uint32_t y0 = (uint32_t)(((uint64_t)ny * t) / MVS_CPU_THREADS);
                uint32_t y1 = (uint32_t)(((uint64_t)ny * (t + 1u)) / MVS_CPU_THREADS);
                float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
                float *wkx = ws, *wky = ws + nx, *wkz = ws + 2u * nx;
                float *wrx = ws + 3u * nx, *wry = ws + 4u * nx, *wrz = ws + 5u * nx, *wnrm = ws + 6u * nx;
                for (uint32_t y = y0; y < y1; y++) {
                    uint32_t ym = y > 0u ? y - 1u : ny - 1u, yp = y + 1u < ny ? y + 1u : 0u;
                    size_t row = (size_t)y * nx, r_ym = (size_t)ym * nx, r_yp = (size_t)yp * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        uint32_t xm = x > 0u ? x - 1u : nx - 1u, xp = x + 1u < nx ? x + 1u : 0u;
                        size_t i = row + x;
                        float mx = src[i], my = src[n + i], mz = src[2u * n + i];
                        float mxl = src[row + xm], mxr = src[row + xp];
                        float myl = src[n + row + xm], myr = src[n + row + xp];
                        float mzl = src[2u * n + row + xm], mzr = src[2u * n + row + xp];
                        float mxd = src[r_ym + x], mxu = src[r_yp + x];
                        float myd = src[n + r_ym + x], myu = src[n + r_yp + x];
                        float mzd = src[2u * n + r_ym + x], mzu = src[2u * n + r_yp + x];
                        float hx = hx0 + cx * (mxl + mxr - 2.0f * mx) + cy * (mxd + mxu - 2.0f * mx) + cdx * (mzr - mzl);
                        float hy = hy0 + cx * (myl + myr - 2.0f * my) + cy * (myd + myu - 2.0f * my) + cdy * (mzu - mzd);
                        float hz = hz0 + cani * mz + cx * (mzl + mzr - 2.0f * mz) + cy * (mzd + mzu - 2.0f * mz)
                                 - cdx * (mxr - mxl) - cdy * (myu - myd);
                        float c1x = my * hz - mz * hy, c1y = mz * hx - mx * hz, c1z = mx * hy - my * hx;
                        float c2x = my * c1z - mz * c1y, c2y = mz * c1x - mx * c1z, c2z = mx * c1y - my * c1x;
                        float kx = -gp * (c1x + al * c2x), ky = -gp * (c1y + al * c2y), kz = -gp * (c1z + al * c2z);
                        float q1x = -mz * psy, q1y = mz * psx, q1z = mx * psy - my * psx;
                        float q2x = my * q1z - mz * q1y, q2y = mz * q1x - mx * q1z, q2z = mx * q1y - my * q1x;
                        kx += sot_dl * q2x - sot_fl * q1x;
                        ky += sot_dl * q2y - sot_fl * q1y;
                        kz += sot_dl * q2z - sot_fl * q1z;
                        float dux = zux * (mxr - mxl) + zuy * (mxu - mxd);
                        float duy = zux * (myr - myl) + zuy * (myu - myd);
                        float duz = zux * (mzr - mzl) + zuy * (mzu - mzd);
                        float mdu = mx * dux + my * duy + mz * duz;
                        float tx = dux - mdu * mx, ty = duy - mdu * my, tz = duz - mdu * mz;
                        kx += -zc1 * tx + zc2 * (my * tz - mz * ty);
                        ky += -zc1 * ty + zc2 * (mz * tx - mx * tz);
                        kz += -zc1 * tz + zc2 * (mx * ty - my * tx);
                        if (use_vdsp) {
                            wkx[x] = kx; wky[x] = ky; wkz[x] = kz;
                        } else if (stg == 0) {
                            acc[i] = mx + da * kx; acc[n + i] = my + da * ky; acc[2u * n + i] = mz + da * kz;
                            dst[i] = mx + ds * kx; dst[n + i] = my + ds * ky; dst[2u * n + i] = mz + ds * kz;
                        } else if (stg < 3) {
                            acc[i] += da * kx; acc[n + i] += da * ky; acc[2u * n + i] += da * kz;
                            dst[i] = cur[i] + ds * kx; dst[n + i] = cur[n + i] + ds * ky; dst[2u * n + i] = cur[2u * n + i] + ds * kz;
                        } else {
                            float rx = acc[i] + da * kx, ry = acc[n + i] + da * ky, rz = acc[2u * n + i] + da * kz;
                            float inv = 1.0f / sqrtf(rx * rx + ry * ry + rz * rz);
                            dst[i] = rx * inv; dst[n + i] = ry * inv; dst[2u * n + i] = rz * inv;
                        }
                    }
                    if (use_vdsp) {
                        const float *sx = src + row, *sy = src + n + row, *sz = src + 2u * n + row;
                        if (stg == 0) {
                            vDSP_vsma(wkx, 1, &da, sx, 1, acc + row, 1, nx);
                            vDSP_vsma(wky, 1, &da, sy, 1, acc + n + row, 1, nx);
                            vDSP_vsma(wkz, 1, &da, sz, 1, acc + 2u * n + row, 1, nx);
                            vDSP_vsma(wkx, 1, &ds, sx, 1, dst + row, 1, nx);
                            vDSP_vsma(wky, 1, &ds, sy, 1, dst + n + row, 1, nx);
                            vDSP_vsma(wkz, 1, &ds, sz, 1, dst + 2u * n + row, 1, nx);
                        } else if (stg < 3) {
                            vDSP_vsma(wkx, 1, &da, acc + row, 1, acc + row, 1, nx);
                            vDSP_vsma(wky, 1, &da, acc + n + row, 1, acc + n + row, 1, nx);
                            vDSP_vsma(wkz, 1, &da, acc + 2u * n + row, 1, acc + 2u * n + row, 1, nx);
                            vDSP_vsma(wkx, 1, &ds, cur + row, 1, dst + row, 1, nx);
                            vDSP_vsma(wky, 1, &ds, cur + n + row, 1, dst + n + row, 1, nx);
                            vDSP_vsma(wkz, 1, &ds, cur + 2u * n + row, 1, dst + 2u * n + row, 1, nx);
                        } else {
                            vDSP_vsma(wkx, 1, &da, acc + row, 1, wrx, 1, nx);
                            vDSP_vsma(wky, 1, &da, acc + n + row, 1, wry, 1, nx);
                            vDSP_vsma(wkz, 1, &da, acc + 2u * n + row, 1, wrz, 1, nx);
                            vDSP_vsq(wrx, 1, wnrm, 1, nx);
                            vDSP_vma(wry, 1, wry, 1, wnrm, 1, wnrm, 1, nx);
                            vDSP_vma(wrz, 1, wrz, 1, wnrm, 1, wnrm, 1, nx);
                            int nxi = (int)nx;
                            vvrsqrtf(wnrm, wnrm, &nxi);
                            vDSP_vmul(wrx, 1, wnrm, 1, dst + row, 1, nx);
                            vDSP_vmul(wry, 1, wnrm, 1, dst + n + row, 1, nx);
                            vDSP_vmul(wrz, 1, wnrm, 1, dst + 2u * n + row, 1, nx);
                        }
                    }
                }
            });
        }
    }
    mvs_sky_metrics_from_f32(mout, p, met);
}

static void mvs_run_hyst_cpu(mvs_state *s, int use_vforce)
{
    const float *gr = (const float *)s->in0.contents;
    float *lout = (float *)s->b0.contents, *mout = (float *)s->b1.contents;
    const uint32_t B = s->hys_p.n_grains, nf = s->hys_p.n_field_steps, n2 = 2u * nf;
    const uint32_t max_it = s->hys_p.max_iters;
    const float hmax = s->hys_p.h_max, mu0 = s->hys_p.mu0, tol = s->hys_p.tol;
    const float inv_nfm1 = 1.0f / (float)(nf - 1u), dh = 2.0f * hmax * inv_nfm1;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t g0 = (uint32_t)(((uint64_t)B * t) / MVS_CPU_THREADS);
        uint32_t g1 = (uint32_t)(((uint64_t)B * (t + 1u)) / MVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t g = g0; g < g1; g++) {
                mvs_hyst_grain_d(gr + g * 4u, &s->hys_p, lout + g * n2, mout + g * 4u);
            }
            return;
        }
        // Apple Accelerate vForce batched vvsincosf over 32-grain blocks!
        const uint32_t CH = 32u;
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        float *psi_b = ws, *hk_b = psi_b + CH, *hc_b = hk_b + CH, *mums_b = hc_b + CH;
        float *thd = mums_b + CH, *thu = thd + CH, *pth = thu + CH;
        float *bjmp = pth + CH, *bthh = bjmp + CH;
        float *ang = bthh + CH, *sn = ang + 4u * CH, *cs = sn + 4u * CH;
        uint32_t bj[32];
        for (uint32_t gb = g0; gb < g1; gb += CH) {
            uint32_t cnt = (gb + CH <= g1) ? CH : (g1 - gb);
            int cnt4 = (int)(4u * cnt);
            for (uint32_t i = 0u; i < cnt; i++) {
                const float *gp = gr + (gb + i) * 4u;
                psi_b[i] = gp[0];
                mums_b[i] = mu0 * gp[2];
                hk_b[i] = (2.0f * gp[1]) / mums_b[i];
                hc_b[i] = (2.0f * gp[3]) / mums_b[i];
                thd[i] = 0.0f; thu[i] = (float)MVS_PI; pth[i] = 0.0f;
                bjmp[i] = 0.0f; bthh[i] = 0.0f; bj[i] = 0u;
            }
            for (uint32_t k = 0u; k < nf; k++) {
                float hd = hmax * (1.0f - 2.0f * (float)k * inv_nfm1);
                for (uint32_t it = 0u; it < max_it; it++) {
                    for (uint32_t i = 0u; i < cnt; i++) {
                        ang[i] = thd[i];
                        ang[cnt + i] = 2.0f * (thd[i] - psi_b[i]);
                        ang[2u * cnt + i] = thu[i];
                        ang[3u * cnt + i] = 2.0f * (thu[i] - psi_b[i]);
                    }
                    vvsincosf(sn, cs, ang, &cnt4);
                    int any = 0;
                    for (uint32_t i = 0u; i < cnt; i++) {
                        float sc = fmaxf(fabsf(hk_b[i]) + fabsf(hc_b[i]) + fabsf(hd), 1.0f);
                        float eps = tol * sc;
                        // Down
                        float s2 = sn[cnt + i], c2 = cs[cnt + i];
                        float g = 0.5f * hk_b[i] * s2 + hd * sn[i];
                        float cv = hk_b[i] * c2 + hd * cs[i];
                        if (hc_b[i] != 0.0f) {
                            g += 0.25f * hc_b[i] * (2.0f * s2 * c2);
                            cv += hc_b[i] * (2.0f * c2 * c2 - 1.0f);
                        }
                        if (!(fabsf(g) <= eps && cv > 0.0f)) {
                            any = 1;
                            float st = (cv > 1e-4f * sc)
                                ? fminf(0.5f, fmaxf(-0.5f, -g / cv))
                                : 0.25f * ((fabsf(g) > 1e-12f * sc) ? (g > 0.0f ? -1.0f : 1.0f) : (sn[i] >= 0.0f ? 1.0f : -1.0f));
                            thd[i] += st;
                        }
                        // Up
                        float s2u = sn[3u * cnt + i], c2u = cs[3u * cnt + i];
                        float gu = 0.5f * hk_b[i] * s2u - hd * sn[2u * cnt + i];
                        float cvu = hk_b[i] * c2u - hd * cs[2u * cnt + i];
                        if (hc_b[i] != 0.0f) {
                            gu += 0.25f * hc_b[i] * (2.0f * s2u * c2u);
                            cvu += hc_b[i] * (2.0f * c2u * c2u - 1.0f);
                        }
                        if (!(fabsf(gu) <= eps && cvu > 0.0f)) {
                            any = 1;
                            float stu = (cvu > 1e-4f * sc)
                                ? fminf(0.5f, fmaxf(-0.5f, -gu / cvu))
                                : 0.25f * ((fabsf(gu) > 1e-12f * sc) ? (gu > 0.0f ? -1.0f : 1.0f) : (sn[2u * cnt + i] >= 0.0f ? 1.0f : -1.0f));
                            thu[i] += stu;
                        }
                    }
                    if (!any) break;
                }
                int cnt2 = (int)(2u * cnt);
                for (uint32_t i = 0u; i < cnt; i++) { ang[i] = thd[i]; ang[cnt + i] = thu[i]; }
                vvcosf(cs, ang, &cnt2);
                for (uint32_t i = 0u; i < cnt; i++) {
                    float *lo = lout + (size_t)(gb + i) * n2;
                    lo[k] = cs[i]; lo[nf + k] = cs[cnt + i];
                    if (k > 0u) {
                        float jmp = fabsf(cs[i] - lo[k - 1u]) + fabsf(thd[i] - pth[i]);
                        if (jmp > bjmp[i]) { bjmp[i] = jmp; bj[i] = k - 1u; bthh[i] = pth[i]; }
                    }
                    pth[i] = thd[i];
                }
            }
            for (uint32_t i = 0u; i < cnt; i++) {
                float *lo = lout + (size_t)(gb + i) * n2;
                float *mo = mout + (size_t)(gb + i) * 4u;
                double rev = 0.0, loss = 0.0;
                for (uint32_t k = 0u; k < nf; k++) {
                    double d0 = (double)lo[k] - (double)lo[n2 - 1u - k];
                    if (fabs(d0) > rev) rev = fabs(d0);
                    if (k + 1u < nf) loss += 0.5 * (d0 + (double)lo[k + 1u] - (double)lo[n2 - 2u - k]) * (double)dh;
                }
                loss = fabs(loss) * (double)mums_b[i];
                double mr = 0.0, hc_v = 0.0, hsw = 0.0;
                if (rev <= 1e-3) { loss = 0.0; }
                else {
                    double kf = 0.5 * (double)(nf - 1u); uint32_t k0 = (uint32_t)kf; double fr = kf - (double)k0;
                    mr = (1.0 - fr) * lo[k0] + fr * lo[k0 + 1u];
                    if (bjmp[i] > 0.15f) {
                        double h_hi = (double)hmax * (1.0 - 2.0 * (double)bj[i] * (double)inv_nfm1);
                        double h_lo = (double)hmax * (1.0 - 2.0 * (double)(bj[i] + 1u) * (double)inv_nfm1);
                        double th_hi = bthh[i];
                        for (int bi = 0; bi < 22; bi++) {
                            double hm = 0.5 * (h_hi + h_lo);
                            double tm = mvs_sw_solve_d(th_hi, psi_b[i], hk_b[i], hc_b[i], hm, max_it, tol);
                            if (fabs(tm - th_hi) > 0.20) h_lo = hm; else { h_hi = hm; th_hi = tm; }
                        }
                        hsw = fabs(0.5 * (h_hi + h_lo));
                    }
                    for (uint32_t k = 0u; k + 1u < nf; k++) {
                        double a = lo[k], b = lo[k + 1u];
                        if (a >= 0.0 && b <= 0.0) {
                            double ha = (double)hmax * (1.0 - 2.0 * (double)k * (double)inv_nfm1);
                            double hb = (double)hmax * (1.0 - 2.0 * (double)(k + 1u) * (double)inv_nfm1);
                            if (k == bj[i] && hsw > 0.0 && fabs(a - b) > 0.3) hc_v = hsw;
                            else if (a - b > 1e-12) hc_v = fabs(ha + (a / (a - b)) * (hb - ha));
                            else hc_v = fabs(0.5 * (ha + hb));
                            break;
                        }
                    }
                }
                mo[0] = (float)hc_v; mo[1] = (float)mr; mo[2] = (float)loss; mo[3] = (float)hsw;
            }
        }
    });
}

static void mvs_run_gneb_cpu(mvs_state *s, int use_vforce)
{
    const float *sys = (const float *)s->in0.contents;
    const float *pin = (const float *)s->in1.contents;
    float *pout = (float *)s->b0.contents, *eout = (float *)s->b1.contents, *bout = (float *)s->b2.contents;
    const uint32_t B = s->gneb_p.n_systems, P = s->gneb_p.n_images, Ns = s->gneb_p.n_spins;
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)B * t) / MVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)B * (t + 1u)) / MVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t i = s0; i < s1; i++) {
                mvs_gneb_sys_d(sys + i * 10u, pin + i * P * Ns * 3u, &s->gneb_p,
                               pout + i * P * Ns * 3u, eout + i * P, bout + i * 4u);
            }
            return;
        }
        // Apple Accelerate vForce f32 GNEB using batched vvatan2f + vvsincosf over P*Ns
        const uint32_t n_iters = s->gneb_p.n_iters;
        const uint32_t ci_start = (n_iters / 4u > 1u) ? (n_iters / 4u) : 1u;
        float m[64][8][3], v[64][8][3], F[64][8][3], tau[64][8][3], E[64];
        float th_a[512], sn_a[512], cs_a[512], dy_a[512], dx_a[512], dist_a[512];
        for (uint32_t i = s0; i < s1; i++) {
            const float *sp = sys + i * 10u;
            const float *pi = pin + (size_t)i * P * Ns * 3u;
            float ux = sp[0], uy = sp[1], uz = sp[2];
            float un = sqrtf(ux * ux + uy * uy + uz * uz);
            ux /= un; uy /= un; uz /= un;
            float kuv = sp[3] * sp[5], mmv = s->gneb_p.mu0 * sp[4] * sp[5];
            float hx = sp[6], hy = sp[7], hz = sp[8], jex = sp[9];
            float esc = fmaxf(kuv, fmaxf(mmv * sqrtf(hx * hx + hy * hy + hz * hz), fabsf(jex)));
            float inv_esc = 1.0f / esc;
            for (uint32_t k = 0u; k < P; k++) {
                for (uint32_t j = 0u; j < Ns; j++) {
                    const float *mv = pi + ((size_t)k * Ns + j) * 3u;
                    float nm = sqrtf(mv[0]*mv[0] + mv[1]*mv[1] + mv[2]*mv[2]);
                    m[k][j][0] = mv[0]/nm; m[k][j][1] = mv[1]/nm; m[k][j][2] = mv[2]/nm;
                    v[k][j][0] = v[k][j][1] = v[k][j][2] = 0.0f;
                }
            }
            int n_seg = (int)((P - 1u) * Ns);
            int n_int = (int)((P - 2u) * Ns);
            for (uint32_t it = 0u; it < n_iters; it++) {
                for (uint32_t k = 0u; k < P; k++) {
                    float e = 0.0f;
                    for (uint32_t j = 0u; j < Ns; j++) {
                        float md = m[k][j][0]*ux+m[k][j][1]*uy+m[k][j][2]*uz;
                        e += kuv * (1.0f - md * md) - mmv * (m[k][j][0]*hx+m[k][j][1]*hy+m[k][j][2]*hz);
                        if (jex != 0.0f && j + 1u < Ns) {
                            e += jex * (1.0f - (m[k][j][0]*m[k][j+1][0]+m[k][j][1]*m[k][j+1][1]+m[k][j][2]*m[k][j+1][2]));
                        }
                    }
                    E[k] = e;
                }
                for (uint32_t k = 0u; k + 1u < P; k++) {
                    for (uint32_t j = 0u; j < Ns; j++) {
                        uint32_t q = k * Ns + j;
                        float dx = m[k+1][j][0]-m[k][j][0], dy = m[k+1][j][1]-m[k][j][1], dz = m[k+1][j][2]-m[k][j][2];
                        float sx = m[k+1][j][0]+m[k][j][0], sy = m[k+1][j][1]+m[k][j][1], sz = m[k+1][j][2]+m[k][j][2];
                        dy_a[q] = dx*dx + dy*dy + dz*dz;
                        dx_a[q] = sx*sx + sy*sy + sz*sz;
                    }
                }
                vvsqrtf(dy_a, dy_a, &n_seg);
                vvsqrtf(dx_a, dx_a, &n_seg);
                vvatan2f(dist_a, dy_a, dx_a, &n_seg);
                uint32_t k_ci = 1u;
                for (uint32_t k = 2u; k + 1u < P; k++) if (E[k] > E[k_ci]) k_ci = k;
                for (uint32_t k = 1u; k + 1u < P; k++) {
                    float lp2 = 0.0f, lm2 = 0.0f, tp[8][3], tm[8][3];
                    for (uint32_t j = 0u; j < Ns; j++) {
                        float lps = 2.0f * dist_a[k * Ns + j], lms = 2.0f * dist_a[(k - 1u) * Ns + j];
                        lp2 += lps * lps; lm2 += lms * lms;
                        float dp = m[k+1][j][0]*m[k][j][0]+m[k+1][j][1]*m[k][j][1]+m[k+1][j][2]*m[k][j][2];
                        float tpx = m[k+1][j][0]-dp*m[k][j][0], tpy = m[k+1][j][1]-dp*m[k][j][1], tpz = m[k+1][j][2]-dp*m[k][j][2];
                        float ntp = sqrtf(tpx*tpx+tpy*tpy+tpz*tpz);
                        if (ntp > 1e-7f) { tp[j][0]=tpx*lps/ntp; tp[j][1]=tpy*lps/ntp; tp[j][2]=tpz*lps/ntp; }
                        else tp[j][0]=tp[j][1]=tp[j][2]=0.0f;
                        float dm = m[k-1][j][0]*m[k][j][0]+m[k-1][j][1]*m[k][j][1]+m[k-1][j][2]*m[k][j][2];
                        float tmx = -(m[k-1][j][0]-dm*m[k][j][0]), tmy = -(m[k-1][j][1]-dm*m[k][j][1]), tmz = -(m[k-1][j][2]-dm*m[k][j][2]);
                        float ntm = sqrtf(tmx*tmx+tmy*tmy+tmz*tmz);
                        if (ntm > 1e-7f) { tm[j][0]=tmx*lms/ntm; tm[j][1]=tmy*lms/ntm; tm[j][2]=tmz*lms/ntm; }
                        else tm[j][0]=tm[j][1]=tm[j][2]=0.0f;
                    }
                    float lp = sqrtf(lp2), lm = sqrtf(lm2), wp = 1.0f, wm = 0.0f;
                    if (E[k+1] > E[k] && E[k] > E[k-1]) { wp = 1.0f; wm = 0.0f; }
                    else if (E[k+1] < E[k] && E[k] < E[k-1]) { wp = 0.0f; wm = 1.0f; }
                    else {
                        float dmax = fmaxf(fabsf(E[k+1]-E[k]), fabsf(E[k-1]-E[k]));
                        float dmin = fminf(fabsf(E[k+1]-E[k]), fabsf(E[k-1]-E[k]));
                        if (dmax > 0.0f) { float r = dmin/dmax; wp = (E[k+1]>E[k-1])?1.0f:r; wm = (E[k+1]>E[k-1])?r:1.0f; }
                        else { wp = 1.0f; wm = 1.0f; }
                    }
                    float tn2 = 0.0f;
                    for (uint32_t j = 0u; j < Ns; j++) {
                        float tx = wp*tp[j][0]+wm*tm[j][0], ty = wp*tp[j][1]+wm*tm[j][1], tz = wp*tp[j][2]+wm*tm[j][2];
                        float d = tx*m[k][j][0]+ty*m[k][j][1]+tz*m[k][j][2];
                        tau[k][j][0]=tx-d*m[k][j][0]; tau[k][j][1]=ty-d*m[k][j][1]; tau[k][j][2]=tz-d*m[k][j][2];
                        tn2 += tau[k][j][0]*tau[k][j][0]+tau[k][j][1]*tau[k][j][1]+tau[k][j][2]*tau[k][j][2];
                    }
                    if (tn2 > 1e-24f) { float itn = 1.0f/sqrtf(tn2); for (uint32_t j = 0u; j < Ns; j++) { tau[k][j][0]*=itn; tau[k][j][1]*=itn; tau[k][j][2]*=itn; } }
                    float fg[8][3], fpar = 0.0f;
                    for (uint32_t j = 0u; j < Ns; j++) {
                        float md = m[k][j][0]*ux+m[k][j][1]*uy+m[k][j][2]*uz;
                        float gx = mmv*hx+2.0f*kuv*md*ux, gy = mmv*hy+2.0f*kuv*md*uy, gz = mmv*hz+2.0f*kuv*md*uz;
                        if (jex != 0.0f) {
                            if (j > 0u) { gx+=jex*m[k][j-1][0]; gy+=jex*m[k][j-1][1]; gz+=jex*m[k][j-1][2]; }
                            if (j + 1u < Ns) { gx+=jex*m[k][j+1][0]; gy+=jex*m[k][j+1][1]; gz+=jex*m[k][j+1][2]; }
                        }
                        gx *= inv_esc; gy *= inv_esc; gz *= inv_esc;
                        float d = gx*m[k][j][0]+gy*m[k][j][1]+gz*m[k][j][2];
                        fg[j][0]=gx-d*m[k][j][0]; fg[j][1]=gy-d*m[k][j][1]; fg[j][2]=gz-d*m[k][j][2];
                        fpar += fg[j][0]*tau[k][j][0]+fg[j][1]*tau[k][j][1]+fg[j][2]*tau[k][j][2];
                    }
                    int is_ci = (s->gneb_p.climbing_image != 0u && it >= ci_start && k == k_ci);
                    float pc = is_ci ? (-2.0f * fpar) : (s->gneb_p.spring_k * (lp - lm) - fpar);
                    for (uint32_t j = 0u; j < Ns; j++) {
                        F[k][j][0]=fg[j][0]+pc*tau[k][j][0]; F[k][j][1]=fg[j][1]+pc*tau[k][j][1]; F[k][j][2]=fg[j][2]+pc*tau[k][j][2];
                    }
                }
                for (uint32_t k = 1u; k + 1u < P; k++) {
                    float pv = 0.0f, v2 = 0.0f, f2 = 0.0f;
                    for (uint32_t j = 0u; j < Ns; j++) {
                        pv += v[k][j][0]*F[k][j][0]+v[k][j][1]*F[k][j][1]+v[k][j][2]*F[k][j][2];
                        v2 += v[k][j][0]*v[k][j][0]+v[k][j][1]*v[k][j][1]+v[k][j][2]*v[k][j][2];
                        f2 += F[k][j][0]*F[k][j][0]+F[k][j][1]*F[k][j][1]+F[k][j][2]*F[k][j][2];
                    }
                    if (pv > 0.0f && f2 > 1e-24f) {
                        float bl = s->gneb_p.damping * sqrtf(v2 / f2);
                        for (uint32_t j = 0u; j < Ns; j++) {
                            v[k][j][0]=(1.0f-s->gneb_p.damping)*v[k][j][0]+bl*F[k][j][0];
                            v[k][j][1]=(1.0f-s->gneb_p.damping)*v[k][j][1]+bl*F[k][j][1];
                            v[k][j][2]=(1.0f-s->gneb_p.damping)*v[k][j][2]+bl*F[k][j][2];
                        }
                    } else {
                        for (uint32_t j = 0u; j < Ns; j++) v[k][j][0]=v[k][j][1]=v[k][j][2]=0.0f;
                    }
                    for (uint32_t j = 0u; j < Ns; j++) {
                        v[k][j][0]+=s->gneb_p.step_size*F[k][j][0];
                        v[k][j][1]+=s->gneb_p.step_size*F[k][j][1];
                        v[k][j][2]+=s->gneb_p.step_size*F[k][j][2];
                        float dmx = s->gneb_p.step_size*v[k][j][0], dmy = s->gneb_p.step_size*v[k][j][1], dmz = s->gneb_p.step_size*v[k][j][2];
                        float th = sqrtf(dmx*dmx+dmy*dmy+dmz*dmz);
                        th_a[(k - 1u) * Ns + j] = fminf(th, 0.25f);
                    }
                }
                vvsincosf(sn_a, cs_a, th_a, &n_int);
                for (uint32_t k = 1u; k + 1u < P; k++) {
                    for (uint32_t j = 0u; j < Ns; j++) {
                        float th = th_a[(k - 1u) * Ns + j];
                        if (th > 1e-7f) {
                            float dmx = s->gneb_p.step_size*v[k][j][0], dmy = s->gneb_p.step_size*v[k][j][1], dmz = s->gneb_p.step_size*v[k][j][2];
                            float raw_th = sqrtf(dmx*dmx+dmy*dmy+dmz*dmz);
                            float dx = dmx/raw_th, dy = dmy/raw_th, dz = dmz/raw_th;
                            float ct = cs_a[(k - 1u) * Ns + j], stv = sn_a[(k - 1u) * Ns + j];
                            float mnx = ct*m[k][j][0]+stv*dx, mny = ct*m[k][j][1]+stv*dy, mnz = ct*m[k][j][2]+stv*dz;
                            float inv = 1.0f / sqrtf(mnx*mnx+mny*mny+mnz*mnz);
                            float rx = mnx*inv, ry = mny*inv, rz = mnz*inv;
                            float vu = v[k][j][0]*dx+v[k][j][1]*dy+v[k][j][2]*dz;
                            float vnx = v[k][j][0]-(stv*m[k][j][0]+(1.0f-ct)*dx)*vu;
                            float vny = v[k][j][1]-(stv*m[k][j][1]+(1.0f-ct)*dy)*vu;
                            float vnz = v[k][j][2]-(stv*m[k][j][2]+(1.0f-ct)*dz)*vu;
                            float vm = vnx*rx+vny*ry+vnz*rz;
                            v[k][j][0]=vnx-vm*rx; v[k][j][1]=vny-vm*ry; v[k][j][2]=vnz-vm*rz;
                            m[k][j][0]=rx; m[k][j][1]=ry; m[k][j][2]=rz;
                        }
                    }
                }
            }
            float *po = pout + (size_t)i * P * Ns * 3u, *eo = eout + (size_t)i * P, *bo = bout + (size_t)i * 4u;
            for (uint32_t k = 0u; k < P; k++) {
                float e = 0.0f;
                for (uint32_t j = 0u; j < Ns; j++) {
                    float md = m[k][j][0]*ux+m[k][j][1]*uy+m[k][j][2]*uz;
                    e += kuv*(1.0f-md*md)-mmv*(m[k][j][0]*hx+m[k][j][1]*hy+m[k][j][2]*hz);
                    if (jex!=0.0f && j+1u<Ns) e+=jex*(1.0f-(m[k][j][0]*m[k][j+1][0]+m[k][j][1]*m[k][j+1][1]+m[k][j][2]*m[k][j+1][2]));
                    size_t o = ((size_t)k * Ns + j) * 3u;
                    po[o]=m[k][j][0]; po[o+1u]=m[k][j][1]; po[o+2u]=m[k][j][2];
                }
                E[k]=e; eo[k]=e;
            }
            uint32_t k_ci = 1u;
            for (uint32_t k = 2u; k + 1u < P; k++) if (E[k] > E[k_ci]) k_ci = k;
            float g2 = 0.0f;
            for (uint32_t j = 0u; j < Ns; j++) {
                float md = m[k_ci][j][0]*ux+m[k_ci][j][1]*uy+m[k_ci][j][2]*uz;
                float gx = mmv*hx+2.0f*kuv*md*ux, gy = mmv*hy+2.0f*kuv*md*uy, gz = mmv*hz+2.0f*kuv*md*uz;
                if (jex!=0.0f) {
                    if (j>0u) { gx+=jex*m[k_ci][j-1][0]; gy+=jex*m[k_ci][j-1][1]; gz+=jex*m[k_ci][j-1][2]; }
                    if (j+1u<Ns) { gx+=jex*m[k_ci][j+1][0]; gy+=jex*m[k_ci][j+1][1]; gz+=jex*m[k_ci][j+1][2]; }
                }
                gx*=inv_esc; gy*=inv_esc; gz*=inv_esc;
                float d = gx*m[k_ci][j][0]+gy*m[k_ci][j][1]+gz*m[k_ci][j][2];
                float fx=gx-d*m[k_ci][j][0], fy=gy-d*m[k_ci][j][1], fz=gz-d*m[k_ci][j][2];
                g2 += fx*fx+fy*fy+fz*fz;
            }
            bo[0]=E[k_ci]-E[0]; bo[1]=E[k_ci]-E[P-1u]; bo[2]=sqrtf(g2); bo[3]=(float)k_ci;
        }
    });
}

static void mvs_run_thermal_cpu(mvs_state *s, int use_vforce)
{
    const bm_mag_thermal_params *p = &s->th_p;
    const float *min_f = (const float *)s->in0.contents;
    float *mout = (float *)s->b0.contents, *aout = (float *)s->b1.contents;
    const uint32_t B = p->n_spins, ns = p->n_steps;
    const uint32_t k0 = (uint32_t)(p->seed & 0xFFFFFFFFu), k1 = (uint32_t)(p->seed >> 32);
    const float dt = p->dt, hdt = 0.5f * dt, al = p->alpha;
    const float mu0_ms = p->mu0 * p->m_s;
    const float gp = p->gamma / (1.0f + al * al);
    const float cani = (2.0f * p->k_u) / mu0_ms;
    const float sig = sqrtf((2.0f * al * ((p->k_b / p->vol) * p->temp_k / mu0_ms)) / (p->gamma * dt));
    const float hx = p->h_ext[0], hy = p->h_ext[1], hz = p->h_ext[2];
    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    dispatch_apply(MVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t s0 = (uint32_t)(((uint64_t)B * t) / MVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)B * (t + 1u)) / MVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t i = s0; i < s1; i++) {
                float mx = min_f[3u * i], my = min_f[3u * i + 1u], mz = min_f[3u * i + 2u];
                float smx = 0.0f, smy = 0.0f, smz = 0.0f;
                for (uint32_t step = 0u; step < ns; step++) {
                    uint32_t r[4];
                    mvs_philox4x32_10(i, step, MVS_PHILOX_TAG, 0u, k0, k1, r);
                    float u0 = ((float)r[0] + 0.5f) * (1.0f / 4294967296.0f);
                    float u1 = ((float)r[1] + 0.5f) * (1.0f / 4294967296.0f);
                    float u2 = ((float)r[2] + 0.5f) * (1.0f / 4294967296.0f);
                    float u3 = ((float)r[3] + 0.5f) * (1.0f / 4294967296.0f);
                    float r0 = sqrtf(-2.0f * logf(u0)), a0 = (float)MVS_TWO_PI * u1;
                    float r1 = sqrtf(-2.0f * logf(u2)), a1 = (float)MVS_TWO_PI * u3;
                    float htx = hx + sig * r0 * cosf(a0), hty = hy + sig * r0 * sinf(a0), htz = hz + sig * r1 * cosf(a1);
                    float h1z = htz + cani * mz;
                    float c1x = my*h1z-mz*hty, c1y = mz*htx-mx*h1z, c1z = mx*hty-my*htx;
                    float d1x = my*c1z-mz*c1y, d1y = mz*c1x-mx*c1z, d1z = mx*c1y-my*c1x;
                    float k1x = -gp*(c1x+al*d1x), k1y = -gp*(c1y+al*d1y), k1z = -gp*(c1z+al*d1z);
                    float px = mx+dt*k1x, py = my+dt*k1y, pz = mz+dt*k1z;
                    float ip = 1.0f / sqrtf(px*px+py*py+pz*pz); px*=ip; py*=ip; pz*=ip;
                    float h2z = htz + cani * pz;
                    float c2x = py*h2z-pz*hty, c2y = pz*htx-px*h2z, c2z = px*hty-py*htx;
                    float d2x = py*c2z-pz*c2y, d2y = pz*c2x-px*c2z, d2z = px*c2y-py*c2x;
                    float k2x = -gp*(c2x+al*d2x), k2y = -gp*(c2y+al*d2y), k2z = -gp*(c2z+al*d2z);
                    mx += hdt*(k1x+k2x); my += hdt*(k1y+k2y); mz += hdt*(k1z+k2z);
                    float im = 1.0f / sqrtf(mx*mx+my*my+mz*mz); mx*=im; my*=im; mz*=im;
                    smx += mx; smy += my; smz += mz;
                }
                mout[3u*i]=mx; mout[3u*i+1u]=my; mout[3u*i+2u]=mz;
                float inv = 1.0f / (float)ns;
                aout[4u*i]=smx*inv; aout[4u*i+1u]=smy*inv; aout[4u*i+2u]=smz*inv;
                aout[4u*i+3u]=(p->k_u*(1.0f-mz*mz)-mu0_ms*(mx*hx+my*hy+mz*hz))*p->vol;
            }
            return;
        }
        // Apple Accelerate vForce batched vvlogf + vvsqrtf + vvsincosf over 64-spin chunks
        const uint32_t CH = 64u;
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        float *mx_b = ws, *my_b = mx_b + CH, *mz_b = my_b + CH;
        float *sx_b = mz_b + CH, *sy_b = sx_b + CH, *sz_b = sy_b + CH;
        float *u0_b = sz_b + CH, *a0_b = u0_b + 2u * CH, *sn_b = a0_b + 2u * CH, *cs_b = sn_b + 2u * CH;
        for (uint32_t sb = s0; sb < s1; sb += CH) {
            uint32_t cnt = (sb + CH <= s1) ? CH : (s1 - sb);
            int cnt2 = (int)(2u * cnt);
            for (uint32_t j = 0u; j < cnt; j++) {
                mx_b[j] = min_f[3u * (sb + j)];
                my_b[j] = min_f[3u * (sb + j) + 1u];
                mz_b[j] = min_f[3u * (sb + j) + 2u];
                sx_b[j] = sy_b[j] = sz_b[j] = 0.0f;
            }
            for (uint32_t step = 0u; step < ns; step++) {
                for (uint32_t j = 0u; j < cnt; j++) {
                    uint32_t r[4];
                    mvs_philox4x32_10(sb + j, step, MVS_PHILOX_TAG, 0u, k0, k1, r);
                    u0_b[j] = ((float)r[0] + 0.5f) * (1.0f / 4294967296.0f);
                    u0_b[cnt + j] = ((float)r[2] + 0.5f) * (1.0f / 4294967296.0f);
                    a0_b[j] = (float)MVS_TWO_PI * (((float)r[1] + 0.5f) * (1.0f / 4294967296.0f));
                    a0_b[cnt + j] = (float)MVS_TWO_PI * (((float)r[3] + 0.5f) * (1.0f / 4294967296.0f));
                }
                vvlogf(u0_b, u0_b, &cnt2);
                float m2 = -2.0f;
                vDSP_vsmul(u0_b, 1, &m2, u0_b, 1, (vDSP_Length)cnt2);
                vvsqrtf(u0_b, u0_b, &cnt2);
                vvsincosf(sn_b, cs_b, a0_b, &cnt2);
                for (uint32_t j = 0u; j < cnt; j++) {
                    float mx = mx_b[j], my = my_b[j], mz = mz_b[j];
                    float htx = hx + sig * u0_b[j] * cs_b[j];
                    float hty = hy + sig * u0_b[j] * sn_b[j];
                    float htz = hz + sig * u0_b[cnt + j] * cs_b[cnt + j];
                    float h1z = htz + cani * mz;
                    float c1x = my*h1z-mz*hty, c1y = mz*htx-mx*h1z, c1z = mx*hty-my*htx;
                    float d1x = my*c1z-mz*c1y, d1y = mz*c1x-mx*c1z, d1z = mx*c1y-my*c1x;
                    float k1x = -gp*(c1x+al*d1x), k1y = -gp*(c1y+al*d1y), k1z = -gp*(c1z+al*d1z);
                    float px = mx+dt*k1x, py = my+dt*k1y, pz = mz+dt*k1z;
                    float ip = 1.0f / sqrtf(px*px+py*py+pz*pz); px*=ip; py*=ip; pz*=ip;
                    float h2z = htz + cani * pz;
                    float c2x = py*h2z-pz*hty, c2y = pz*htx-px*h2z, c2z = px*hty-py*htx;
                    float d2x = py*c2z-pz*c2y, d2y = pz*c2x-px*c2z, d2z = px*c2y-py*c2x;
                    float k2x = -gp*(c2x+al*d2x), k2y = -gp*(c2y+al*d2y), k2z = -gp*(c2z+al*d2z);
                    mx += hdt*(k1x+k2x); my += hdt*(k1y+k2y); mz += hdt*(k1z+k2z);
                    float im = 1.0f / sqrtf(mx*mx+my*my+mz*mz); mx*=im; my*=im; mz*=im;
                    mx_b[j]=mx; my_b[j]=my; mz_b[j]=mz;
                    sx_b[j]+=mx; sy_b[j]+=my; sz_b[j]+=mz;
                }
            }
            float inv = 1.0f / (float)ns;
            for (uint32_t j = 0u; j < cnt; j++) {
                uint32_t id = sb + j;
                float mx = mx_b[j], my = my_b[j], mz = mz_b[j];
                mout[3u*id]=mx; mout[3u*id+1u]=my; mout[3u*id+2u]=mz;
                aout[4u*id]=sx_b[j]*inv; aout[4u*id+1u]=sy_b[j]*inv; aout[4u*id+2u]=sz_b[j]*inv;
                aout[4u*id+3u]=(p->k_u*(1.0f-mz*mz)-mu0_ms*(mx*hx+my*hy+mz*hz))*p->vol;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Dispatchers, Corruption, Verification & Timing Sample
// ---------------------------------------------------------------------------

static bm_status mvs_run_ours_once(mvs_state *s)
{
    switch (s->kind) {
    case MVS_LLG:
        return bm_gpu_mag_llg_f32(s->ctx, mvs_buf(s->in0), mvs_null(),
                                  mvs_null(), mvs_buf(s->o0), mvs_null(),
                                  mvs_null(), &s->llg_p, NULL);
    case MVS_DEMAG:
        return bm_gpu_mag_demag_f32(s->ctx, mvs_buf(s->in0), mvs_buf(s->o0),
                                    mvs_null(), &s->dem_p, NULL);
    case MVS_SKYRMION:
        return bm_gpu_mag_skyrmion_f32(s->ctx, mvs_buf(s->in0), mvs_buf(s->o0),
                                       mvs_null(), mvs_null(), mvs_buf(s->o1),
                                       &s->sky_p, NULL);
    case MVS_HYSTERESIS:
        return bm_gpu_mag_hysteresis_f32(s->ctx, mvs_buf(s->in0), mvs_buf(s->o0),
                                         mvs_buf(s->o1), mvs_null(), &s->hys_p,
                                         NULL);
    case MVS_GNEB:
        return bm_gpu_mag_gneb_f32(s->ctx, mvs_buf(s->in0), mvs_buf(s->in1),
                                   mvs_buf(s->o0), mvs_buf(s->o1),
                                   mvs_buf(s->o2), mvs_null(), &s->gneb_p,
                                   NULL);
    case MVS_THERMAL:
        return bm_gpu_mag_thermal_f32(s->ctx, mvs_buf(s->in0), mvs_null(),
                                      mvs_buf(s->o0), mvs_buf(s->o1),
                                      &s->th_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status mvs_run_base_once(mvs_state *s, mvs_cand c)
{
    @autoreleasepool {
        if (c == MC_MPSG_EXL1 || c == MC_MPSG_EXL0 || c == MC_MPSG_L1 ||
            c == MC_MPSG_L0) {
            if (!s->has_mps) return BM_ERR_UNSUPPORTED;
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            if (s->kind == MVS_DEMAG) {
                mvs_bundle_encode(mcb, &s->mb_step, &s->ma_init, c);
                return mvs_wait_mps_cb(mcb);
            }
            uint32_t ns = (s->kind == MVS_LLG) ? s->llg_p.n_steps : s->sky_p.n_steps;
            mvs_bundle_encode(mcb, &s->mb_step, &s->ma_init, c);
            for (uint32_t st = 1u; st < ns; st++) {
                mvs_bundle_encode(mcb, &s->mb_step,
                                  (st & 1u) ? &s->ma_ab : &s->ma_ba, c);
            }
            bm_status wst = mvs_wait_mps_cb(mcb);
            if (wst != BM_OK) return wst;
            if (s->kind == MVS_SKYRMION) {
                mvs_sky_metrics_from_f32((const float *)s->b0.contents,
                                         &s->sky_p, (float *)s->b1.contents);
            }
            return BM_OK;
        }
        int use_acc = (c == MC_VDSP_10C || c == MC_VFORCE_10C);
        switch (s->kind) {
        case MVS_LLG: mvs_run_llg_cpu(s, use_acc); return BM_OK;
        case MVS_DEMAG: mvs_run_demag_cpu(s, use_acc); return BM_OK;
        case MVS_SKYRMION: mvs_run_sky_cpu(s, use_acc); return BM_OK;
        case MVS_HYSTERESIS: mvs_run_hyst_cpu(s, use_acc); return BM_OK;
        case MVS_GNEB: mvs_run_gneb_cpu(s, use_acc); return BM_OK;
        case MVS_THERMAL: mvs_run_thermal_cpu(s, use_acc); return BM_OK;
        }
        return BM_ERR_ARG;
    }
}

static void mvs_corrupt_side(mvs_state *s, int side)
{
    id<MTLBuffer> buf = (side == VS_OURS) ? s->o0 : s->b0;
    if (buf != nil) {
        float *p = (float *)buf.contents;
        p[0] += 5.0e4f;
        if (s->ref0_n > 3u) p[s->ref0_n / 2u] -= 5.0e4f;
    }
}

static int mvs_verify_side(const mvs_state *s, int side, char *note, size_t nsz)
{
    const float *a0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *a1 = (s->ref1_n > 0u) ? (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents) : NULL;
    const float *a2 = (s->ref2_n > 0u) ? (const float *)((side == VS_OURS) ? s->o2.contents : s->b2.contents) : NULL;
    if (!mvs_all_finite(a0, s->ref0_n) ||
        (a1 != NULL && !mvs_all_finite(a1, s->ref1_n)) ||
        (a2 != NULL && !mvs_all_finite(a2, s->ref2_n))) {
        snprintf(note, nsz, "non-finite output");
        return 0;
    }
    double e0 = mvs_rel_l2(a0, s->ref0, s->ref0_n);
    double e1 = a1 != NULL ? mvs_rel_l2(a1, s->ref1, s->ref1_n) : 0.0;
    double e2 = a2 != NULL ? mvs_rel_l2(a2, s->ref2, s->ref2_n) : 0.0;
    double tol0 = 1e-3, tol1 = 2e-3, tol2 = 2e-3;
    if (s->kind == MVS_LLG || s->kind == MVS_DEMAG || s->kind == MVS_SKYRMION) {
        tol0 = 2e-4;
        tol1 = 5e-4;
    } else if (s->kind == MVS_GNEB) {
        tol0 = 3e-3;
        tol1 = 3e-3;
        tol2 = 5e-4;
    }
    int ok = isfinite(e0) && isfinite(e1) && isfinite(e2) &&
             e0 <= tol0 && e1 <= tol1 && e2 <= tol2;
    if (a2 != NULL) {
        snprintf(note, nsz, "rel=%.2e/%.2e/%.2e", e0, e1, e2);
    } else if (a1 != NULL) {
        snprintf(note, nsz, "rel=%.2e/%.2e", e0, e1);
    } else {
        snprintf(note, nsz, "rel=%.2e", e0);
    }
    return ok;
}

static bm_status mvs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    mvs_state *s = (mvs_state *)raw;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status st = (side == VS_OURS)
                               ? mvs_run_ours_once(s)
                               : mvs_run_base_once(s, s->best_cand);
            if (st != BM_OK) return st;
        }
        *ns = bm_cpu_now_ns() - t0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_mag_prepare
// ---------------------------------------------------------------------------

bm_status vs_mag_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) {
        snprintf(message, message_size, "invalid vs_mag_prepare argument");
        return BM_ERR_ARG;
    }
    bm_status st = mvs_open_metal(message, message_size);
    if (st != BM_OK) return st;

    mvs_kind kind;
    int want_dims = 0;
    bm_mag_mode mode = BM_MAG_GPU;
    if (strcmp(request->name, "gpu.mag.llg.f32") == 0) {
        kind = MVS_LLG; want_dims = 4; mode = BM_MAG_GPU;
    } else if (strcmp(request->name, "gpu.mag.demag.f32") == 0) {
        kind = MVS_DEMAG; want_dims = 3; mode = BM_MAG_GPU;
    } else if (strcmp(request->name, "gpu.mag.skyrmion.f32") == 0) {
        kind = MVS_SKYRMION; want_dims = 3; mode = BM_MAG_GPU;
    } else if (strcmp(request->name, "mag.hetero.hysteresis.f32") == 0) {
        kind = MVS_HYSTERESIS; want_dims = 2; mode = BM_MAG_HETERO;
    } else if (strcmp(request->name, "mag.hetero.gneb.f32") == 0) {
        kind = MVS_GNEB; want_dims = 3; mode = BM_MAG_HETERO;
    } else if (strcmp(request->name, "mag.hetero.thermal.f32") == 0) {
        kind = MVS_THERMAL; want_dims = 2; mode = BM_MAG_HETERO;
    } else {
        snprintf(message, message_size, "unknown mag case '%s'", request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s wants %d dimensions, got %d",
                 request->name, want_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int d = 0; d < want_dims; d++) {
        if (request->dims[d] == 0ull || request->dims[d] > (uint64_t)(UINT32_MAX - 1u)) {
            snprintf(message, message_size, "%s dimension %d out of range",
                     request->name, d);
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        mvs_state *s = (mvs_state *)calloc(1u, sizeof(mvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_mag_create((__bridge void *)g_mvs_dev,
                               (__bridge void *)g_mvs_q, mode, &s->ctx, message,
                               message_size);
        if (st != BM_OK) { mvs_release(s); return st; }

        uint64_t seed = 188202600ull + (uint64_t)kind * 7919ull;
        mvs_cand cands[MVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == MVS_LLG) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2], ns = (uint32_t)request->dims[3];
            s->llg_p = bm_mag_llg_params_default(nx, ny, nz, ns, 5e-9f, 5e-14f);
            s->llg_p.h_ext[0] = 1.0e4f; s->llg_p.h_ext[1] = -5.0e3f; s->llg_p.h_ext[2] = 8.0e4f;
            s->llg_p.stt_dl = 2.0e4f; s->llg_p.stt_fl = -5.0e3f;
            if (bm_mag_llg_params_check(&s->llg_p) != BM_OK) {
                snprintf(message, message_size, "llg dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            uint64_t vox = (uint64_t)nx * ny * nz;
            uint64_t b3 = vox * 3ull * sizeof(float);
            if (14ull * b3 > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "llg exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)b3);
            s->o0 = mvs_alloc_shared((size_t)b3);
            s->b0 = mvs_alloc_shared((size_t)b3);
            s->mps_tmp = mvs_alloc_shared((size_t)b3);
            s->aux0 = (float *)malloc((size_t)b3);
            s->aux1 = (float *)malloc((size_t)b3);
            s->aux2 = (float *)malloc((size_t)b3);
            s->aux3 = (float *)malloc((size_t)b3);
            s->ws_stride = (size_t)8u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(MVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b3);
            s->ref0_n = (size_t)(3ull * vox);
            if (!s->in0 || !s->o0 || !s->b0 || !s->mps_tmp || !s->aux0 ||
                !s->aux1 || !s->aux2 || !s->aux3 || !s->ws_base || !s->ref0) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *mi = (float *)s->in0.contents;
            for (size_t i = 0u; i < (size_t)vox; i++) {
                mvs_rand_dir3(&seed, &mi[i], &mi[vox + i], &mi[2u * vox + i]);
            }
            mvs_llg_ref_d(s, s->ref0);
            if (mvs_build_mps_llg(s)) {
                s->has_mps = 1;
                cands[n_cands++] = MC_MPSG_EXL1;
                cands[n_cands++] = MC_MPSG_EXL0;
                cands[n_cands++] = MC_MPSG_L1;
                cands[n_cands++] = MC_MPSG_L0;
            }
            cands[n_cands++] = MC_VDSP_10C;
            cands[n_cands++] = MC_GCD_10C;
            bytes = (double)(2ull * b3);
            flops = (double)vox * (double)ns * 4.0 * 118.0;
        } else if (kind == MVS_DEMAG) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2];
            s->dem_p = bm_mag_demag_params_default(nx, ny, nz, 5e-9f, 5e-9f, 5e-9f);
            if (bm_mag_demag_params_check(&s->dem_p) != BM_OK) {
                snprintf(message, message_size, "demag dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            if (!mvs_build_demag_khat(s)) {
                snprintf(message, message_size, "out of memory building Newell kernel");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            uint64_t vox = (uint64_t)nx * ny * nz;
            uint64_t b3 = vox * 3ull * sizeof(float);
            uint64_t spec_n = (uint64_t)s->dem_pz * s->dem_py * s->dem_pxh;
            uint64_t sb = 3ull * spec_n * sizeof(float);
            if (4ull * b3 + 4ull * sb > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "demag exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)b3);
            s->o0 = mvs_alloc_shared((size_t)b3);
            s->b0 = mvs_alloc_shared((size_t)b3);
            s->aux0 = (float *)malloc((size_t)sb);
            s->aux1 = (float *)malloc((size_t)sb);
            uint32_t max_d = s->dem_px > s->dem_py ? s->dem_px : s->dem_py;
            if (s->dem_pz > max_d) max_d = s->dem_pz;
            s->ws_stride = (size_t)6u * max_d * sizeof(float) + 64u;
            s->ws_base = malloc(MVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b3);
            s->ref0_n = (size_t)(3ull * vox);
            s->vdsp_log2 = mvs_log2_u32(max_d > 4u ? max_d : 4u);
            s->vdsp_fft = vDSP_create_fftsetup(s->vdsp_log2, kFFTRadix2);
            if (!s->in0 || !s->o0 || !s->b0 || !s->aux0 || !s->aux1 ||
                !s->ws_base || !s->ref0 || !s->vdsp_fft) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *mi = (float *)s->in0.contents;
            for (size_t i = 0u; i < (size_t)vox; i++) {
                mvs_rand_dir3(&seed, &mi[i], &mi[vox + i], &mi[2u * vox + i]);
            }
            mvs_demag_ref_d(s, s->ref0);
            if (mvs_build_mps_demag(s)) {
                s->has_mps = 1;
                cands[n_cands++] = MC_MPSG_EXL1;
                cands[n_cands++] = MC_MPSG_EXL0;
                cands[n_cands++] = MC_MPSG_L1;
                cands[n_cands++] = MC_MPSG_L0;
            }
            cands[n_cands++] = MC_VDSP_10C;
            cands[n_cands++] = MC_GCD_10C;
            uint64_t pad_vox = (uint64_t)s->dem_px * s->dem_py * s->dem_pz;
            double lg = log2((double)(pad_vox > 1u ? pad_vox : 2u));
            bytes = (double)(2ull * b3 + (uint64_t)s->dem_ncomp * spec_n * sizeof(float));
            flops = 3.0 * 2.0 * 5.0 * (double)pad_vox * lg + 36.0 * (double)spec_n;
        } else if (kind == MVS_SKYRMION) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1],
                     ns = (uint32_t)request->dims[2];
            s->sky_p = bm_mag_skyrmion_params_default(nx, ny, ns, 2e-9f, 5e-14f);
            s->sky_p.bc = BM_MAG_BC_PERIODIC;
            s->sky_p.sot_dl = 6.0e4f; s->sky_p.sot_fl = 1.0e4f;
            s->sky_p.u_zl[0] = 40.0f; s->sky_p.u_zl[1] = 0.0f;
            if (bm_mag_skyrmion_params_check(&s->sky_p) != BM_OK) {
                snprintf(message, message_size, "skyrmion dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            uint64_t n = (uint64_t)nx * ny;
            uint64_t b3 = n * 3ull * sizeof(float);
            if (14ull * b3 > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "skyrmion exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)b3);
            s->o0 = mvs_alloc_shared((size_t)b3);
            s->o1 = mvs_alloc_shared(16u);
            s->b0 = mvs_alloc_shared((size_t)b3);
            s->b1 = mvs_alloc_shared(16u);
            s->mps_tmp = mvs_alloc_shared((size_t)b3);
            s->aux0 = (float *)malloc((size_t)b3);
            s->aux1 = (float *)malloc((size_t)b3);
            s->aux2 = (float *)malloc((size_t)b3);
            s->aux3 = (float *)malloc((size_t)b3);
            s->ws_stride = (size_t)8u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(MVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b3);
            s->ref1 = (float *)malloc(4u * sizeof(float));
            s->ref0_n = (size_t)(3ull * n);
            s->ref1_n = 4u;
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->mps_tmp ||
                !s->aux0 || !s->aux1 || !s->aux2 || !s->aux3 || !s->ws_base ||
                !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *mi = (float *)s->in0.contents;
            double cx = 0.5 * (double)nx, cy = 0.5 * (double)ny;
            double rad = fmax(4.0, 0.12 * fmin((double)nx, (double)ny));
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    double rx = (double)x - cx, ry = (double)y - cy;
                    double rr = sqrt(rx * rx + ry * ry);
                    double phi = atan2(ry, rx);
                    double theta = 0.0;
                    if (rr < 3.0 * rad) {
                        double u = rr / (3.0 * rad);
                        theta = MVS_PI * exp(-(rr * rr) / (rad * rad)) * 0.5 * (1.0 + cos(MVS_PI * u));
                    }
                    size_t idx = (size_t)y * nx + x;
                    mi[idx] = (float)(sin(theta) * cos(phi));
                    mi[n + idx] = (float)(sin(theta) * sin(phi));
                    mi[2u * n + idx] = (float)cos(theta);
                }
            }
            mvs_sky_ref_d(s, s->ref0, s->ref1);
            if (mvs_build_mps_skyrmion(s)) {
                s->has_mps = 1;
                cands[n_cands++] = MC_MPSG_EXL1;
                cands[n_cands++] = MC_MPSG_EXL0;
                cands[n_cands++] = MC_MPSG_L1;
                cands[n_cands++] = MC_MPSG_L0;
            }
            cands[n_cands++] = MC_VDSP_10C;
            cands[n_cands++] = MC_GCD_10C;
            bytes = (double)(2ull * b3);
            flops = (double)n * (double)ns * 4.0 * 150.0;
        } else if (kind == MVS_HYSTERESIS) {
            uint32_t B = (uint32_t)request->dims[0], nf = (uint32_t)request->dims[1];
            s->hys_p = bm_mag_hysteresis_params_default(B, nf, 2.0e6f);
            if (bm_mag_hysteresis_params_check(&s->hys_p) != BM_OK) {
                snprintf(message, message_size, "hysteresis dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bg = (uint64_t)B * 4ull * sizeof(float);
            uint64_t bl = (uint64_t)B * 2ull * nf * sizeof(float);
            if (4ull * bg + 4ull * bl > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "hysteresis exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)bg);
            s->o0 = mvs_alloc_shared((size_t)bl);
            s->o1 = mvs_alloc_shared((size_t)bg);
            s->b0 = mvs_alloc_shared((size_t)bl);
            s->b1 = mvs_alloc_shared((size_t)bg);
            s->ws_stride = (size_t)25u * 32u * sizeof(float) + 64u;
            s->ws_base = malloc(MVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)bl);
            s->ref1 = (float *)malloc((size_t)bg);
            s->ref0_n = (size_t)((uint64_t)B * 2ull * nf);
            s->ref1_n = (size_t)((uint64_t)B * 4ull);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ws_base || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *gr = (float *)s->in0.contents;
            for (uint32_t g = 0u; g < B; g++) {
                gr[4u * g + 0u] = (float)(0.02 + 0.48 * MVS_PI * mvs_u01(&seed));
                gr[4u * g + 1u] = (float)(3.0e5 + 4.0e5 * mvs_u01(&seed));
                gr[4u * g + 2u] = (float)(8.0e5 + 4.0e5 * mvs_u01(&seed));
                gr[4u * g + 3u] = (g & 3u) == 0u ? (float)(1.0e5 * mvs_u01(&seed)) : 0.0f;
            }
            mvs_hyst_ref_d(s, s->ref0, s->ref1);
            cands[n_cands++] = MC_VFORCE_10C;
            cands[n_cands++] = MC_GCD_10C;
            bytes = (double)(2ull * bg + bl);
            flops = (double)B * (double)(2u * nf) * 8.0 * 28.0;
        } else if (kind == MVS_GNEB) {
            uint32_t B = (uint32_t)request->dims[0], P = (uint32_t)request->dims[1],
                     ni = (uint32_t)request->dims[2];
            uint32_t Ns = 2u;
            s->gneb_p = bm_mag_gneb_params_default(B, P, Ns, ni);
            if (bm_mag_gneb_params_check(&s->gneb_p) != BM_OK) {
                snprintf(message, message_size, "gneb dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bs = (uint64_t)B * 10ull * sizeof(float);
            uint64_t bp = (uint64_t)B * P * Ns * 3ull * sizeof(float);
            uint64_t be = (uint64_t)B * P * sizeof(float);
            uint64_t bb = (uint64_t)B * 4ull * sizeof(float);
            if (bs + 5ull * bp + 4ull * be + 4ull * bb > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "gneb exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)bs);
            s->in1 = mvs_alloc_shared((size_t)bp);
            s->o0 = mvs_alloc_shared((size_t)bp);
            s->o1 = mvs_alloc_shared((size_t)be);
            s->o2 = mvs_alloc_shared((size_t)bb);
            s->b0 = mvs_alloc_shared((size_t)bp);
            s->b1 = mvs_alloc_shared((size_t)be);
            s->b2 = mvs_alloc_shared((size_t)bb);
            s->ref0 = (float *)malloc((size_t)bp);
            s->ref1 = (float *)malloc((size_t)be);
            s->ref2 = (float *)malloc((size_t)bb);
            s->ref0_n = (size_t)((uint64_t)B * P * Ns * 3ull);
            s->ref1_n = (size_t)((uint64_t)B * P);
            s->ref2_n = (size_t)((uint64_t)B * 4ull);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *sys = (float *)s->in0.contents, *pin = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < B; i++) {
                float *r = sys + 10u * i;
                r[0] = 0.0f; r[1] = 0.0f; r[2] = 1.0f;
                r[3] = (float)(4.0e5 + 3.0e5 * mvs_u01(&seed));
                r[4] = 1.0e6f; r[5] = 1.0e-24f;
                r[6] = 0.0f; r[7] = 0.0f; r[8] = (float)(1.5e5 * mvs_u01(&seed));
                r[9] = 1.5e-19f;
                double ph = MVS_TWO_PI * mvs_u01(&seed);
                for (uint32_t k = 0u; k < P; k++) {
                    double th = MVS_PI * (1.0 - (double)k / (double)(P - 1u));
                    for (uint32_t j = 0u; j < Ns; j++) {
                        double ts = fmin(MVS_PI, fmax(0.0, th + 0.04 * (double)j * sin(th)));
                        size_t o = (((size_t)i * P + k) * Ns + j) * 3u;
                        pin[o] = (float)(sin(ts) * cos(ph));
                        pin[o + 1u] = (float)(sin(ts) * sin(ph));
                        pin[o + 2u] = (float)cos(ts);
                    }
                }
            }
            mvs_gneb_ref_d(s, s->ref0, s->ref1, s->ref2);
            cands[n_cands++] = MC_VFORCE_10C;
            cands[n_cands++] = MC_GCD_10C;
            bytes = (double)(bs + 2ull * bp + be + bb);
            flops = (double)B * (double)P * (double)Ns * (double)ni * 120.0;
        } else {
            // MVS_THERMAL: B x Steps
            uint32_t B = (uint32_t)request->dims[0], ns = (uint32_t)request->dims[1];
            s->th_p = bm_mag_thermal_params_default(B, ns, 5e-13f, 1882026ull);
            s->th_p.alpha = 0.2f; s->th_p.k_u = 2.0e5f; s->th_p.temp_k = 300.0f;
            s->th_p.h_ext[0] = 1.0e4f; s->th_p.h_ext[1] = -1.0e4f; s->th_p.h_ext[2] = 1.0e5f;
            if (bm_mag_thermal_params_check(&s->th_p) != BM_OK) {
                snprintf(message, message_size, "thermal dims out of range");
                mvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b3 = (uint64_t)B * 3ull * sizeof(float);
            uint64_t b4 = (uint64_t)B * 4ull * sizeof(float);
            if (5ull * b3 + 4ull * b4 > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "thermal exceeds 6 GiB cap");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = mvs_alloc_shared((size_t)b3);
            s->o0 = mvs_alloc_shared((size_t)b3);
            s->o1 = mvs_alloc_shared((size_t)b4);
            s->b0 = mvs_alloc_shared((size_t)b3);
            s->b1 = mvs_alloc_shared((size_t)b4);
            s->ws_stride = (size_t)16u * 64u * sizeof(float) + 64u;
            s->ws_base = malloc(MVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b3);
            s->ref1 = (float *)malloc((size_t)b4);
            s->ref0_n = (size_t)((uint64_t)B * 3ull);
            s->ref1_n = (size_t)((uint64_t)B * 4ull);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ws_base || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                mvs_release(s); return BM_ERR_MEMORY;
            }
            float *mi = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < B; i++) {
                mvs_rand_dir3(&seed, &mi[3u * i], &mi[3u * i + 1u], &mi[3u * i + 2u]);
            }
            mvs_thermal_ref_d(s, s->ref0, s->ref1);
            cands[n_cands++] = MC_VFORCE_10C;
            cands[n_cands++] = MC_GCD_10C;
            bytes = (double)(2ull * b3 + b4);
            flops = (double)B * (double)ns * 165.0;
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = mvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            mvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) mvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = mvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate, pick fastest passing via shown_4g
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            mvs_cand c = cands[ci];
            bm_status cs = mvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && mvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         mvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < MVS_TRIAL_WARM_NS) {
                    if (mvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[MVS_TRIAL_SAMPLES];
                for (int r = 0; r < MVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = mvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, MVS_TRIAL_SAMPLES, sizeof(double), mvs_cmp_double);
                    med = ts[MVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", mvs_cand_name(c), med);
                double sh = mvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", mvs_cand_name(c));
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
            mvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = mvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { mvs_release(s); return st; }
        if (request->corrupt == VS_BASE) mvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = mvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Honest 4-call prepare settle (covers HETERO EMA calibration & Metal warm)
        for (int w = 0; w < 4; w++) (void)mvs_run_ours_once(s);

        pair->state = s;
        pair->sample = mvs_sample;
        pair->release = mvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 mvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
