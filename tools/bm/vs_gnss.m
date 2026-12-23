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

#include <baremetal/gnss.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GNVS_CPU_THREADS 10u
#define GNVS_TRIAL_SAMPLES 3
#define GNVS_TRIAL_WARM_NS 15000000ull
#define GNVS_SPIN_TIMEOUT_NS 60000000000ull
#define GNVS_MAX_CANDS 8
#define GNVS_MAX_RAM_BYTES (6ull << 30)

#define GNVS_PI 3.14159265358979323846
#define GNVS_TWO_PI 6.28318530717958647692
#define GNVS_C_LIGHT 299792458.0
#define GNVS_MU_E 3.986005e14
#define GNVS_OMEGA_E 7.2921151467e-5
#define GNVS_F_REL -4.442807633e-10
#define GNVS_WGS84_A 6378137.0
#define GNVS_WGS84_F (1.0 / 298.257223563)
#define GNVS_WGS84_E2 (GNVS_WGS84_F * (2.0 - GNVS_WGS84_F))
#define GNVS_WGS84_B (GNVS_WGS84_A * (1.0 - GNVS_WGS84_F))
#define GNVS_WGS84_EP2 \
    ((GNVS_WGS84_A * GNVS_WGS84_A - GNVS_WGS84_B * GNVS_WGS84_B) / \
     (GNVS_WGS84_B * GNVS_WGS84_B))
#define GNVS_L1_LAM (GNVS_C_LIGHT / 1575.42e6)

typedef enum gnvs_kind {
    GNVS_ACQUIRE = 0,
    GNVS_TRACK = 1,
    GNVS_EPHEM = 2,
    GNVS_PVT = 3,
    GNVS_LAMBDA = 4,
    GNVS_RTK = 5,
} gnvs_kind;

typedef enum gnvs_cand {
    GNC_GCD_10C = 0,
    GNC_VDSP_10C = 1,
    GNC_VFORCE_10C = 2,
    GNC_LAPACK_10C = 3,
    GNC_MPSG_EX_L1 = 4,
    GNC_MPSG_EX_L0 = 5,
    GNC_MPSG_L1 = 6,
    GNC_MPSG_L0 = 7,
} gnvs_cand;

static id<MTLDevice> g_gnvs_dev;
static id<MTLCommandQueue> g_gnvs_q;
static id<MTLSharedEvent> g_gnvs_ev;
static uint64_t g_gnvs_sig;

static bm_status gnvs_open_metal(char *message, size_t message_size)
{
    if (g_gnvs_dev != nil) return BM_OK;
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
    g_gnvs_dev = dev;
    g_gnvs_q = q;
    g_gnvs_ev = ev;
    return BM_OK;
}

// Short candidate names (all <= 10 chars) keep pair->trials[192] untruncated.
static const char *gnvs_cand_name(gnvs_cand c)
{
    switch (c) {
    case GNC_GCD_10C: return "gcd.10c";
    case GNC_VDSP_10C: return "vdsp.10c";
    case GNC_VFORCE_10C: return "vforce.10c";
    case GNC_LAPACK_10C: return "lapack.10c";
    case GNC_MPSG_EX_L1: return "exL1.ev";
    case GNC_MPSG_EX_L0: return "exL0.ev";
    case GNC_MPSG_L1: return "L1.ev";
    case GNC_MPSG_L0: return "L0.ev";
    }
    return "unknown";
}

static inline uint64_t gnvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double gnvs_u01(uint64_t *st)
{
    return (double)(gnvs_sm64(st) >> 11) * 0x1.0p-53;
}

static inline double gnvs_signed(uint64_t *st)
{
    return 2.0 * gnvs_u01(st) - 1.0;
}

static int gnvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double gnvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> gnvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_gnvs_dev newBufferWithLength:sz
                                   options:MTLResourceStorageModeShared];
}

static inline bm_gnss_buf gnvs_buf(id<MTLBuffer> b)
{
    return (bm_gnss_buf){(__bridge void *)b, 0u};
}

static inline bm_gnss_buf gnvs_null_buf(void)
{
    return (bm_gnss_buf){NULL, 0u};
}

static bm_status gnvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_gnvs_sig;
    [mcb encodeSignalEvent:g_gnvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_gnvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > GNVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

typedef struct gnvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} gnvs_mps_bundle;

typedef struct gnvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} gnvs_mps_args;

static void gnvs_mps_bundle_clear(gnvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void gnvs_mps_args_clear(gnvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int gnvs_bundle_compile(gnvs_mps_bundle *b, MPSGraph *g,
                               NSArray<MPSGraphTensor *> *feeds,
                               NSArray<MPSGraphShapedType *> *feed_types,
                               NSArray<MPSGraphTensor *> *targets)
{
    gnvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gnvs_dev];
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
        gnvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        gnvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int gnvs_args_bind(gnvs_mps_args *a, const gnvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *feed_td,
                          NSArray<MPSGraphTensorData *> *target_td)
{
    gnvs_mps_args_clear(a);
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

static void gnvs_encode_bundle(MPSCommandBuffer *mcb, const gnvs_mps_bundle *b,
                               const gnvs_mps_args *a, gnvs_cand c)
{
    if (c == GNC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == GNC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == GNC_MPSG_EX_L1) {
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
// Geometry & Synthetic Data Helpers
// ---------------------------------------------------------------------------

static void gnvs_geodetic_to_ecef(double lat, double lon, double h, double p[3])
{
    double sl = sin(lat), cl = cos(lat), so = sin(lon), co = cos(lon);
    double N = GNVS_WGS84_A / sqrt(1.0 - GNVS_WGS84_E2 * sl * sl);
    p[0] = (N + h) * cl * co;
    p[1] = (N + h) * cl * so;
    p[2] = (N * (1.0 - GNVS_WGS84_E2) + h) * sl;
}

static void gnvs_ecef_to_geodetic(double x, double y, double z,
                                  double *lat_o, double *lon_o, double *h_o)
{
    double p = hypot(x, y);
    double lon = (p > 0.0) ? atan2(y, x) : 0.0;
    if (p < 1e-9) {
        *lat_o = (z >= 0.0) ? (0.5 * GNVS_PI) : (-0.5 * GNVS_PI);
        *lon_o = 0.0;
        *h_o = fabs(z) - GNVS_WGS84_B;
        return;
    }
    double th = atan2(z * GNVS_WGS84_A, p * GNVS_WGS84_B);
    double st = sin(th), ct = cos(th);
    double lat = atan2(z + GNVS_WGS84_EP2 * GNVS_WGS84_B * st * st * st,
                       p - GNVS_WGS84_E2 * GNVS_WGS84_A * ct * ct * ct);
    for (int it = 0; it < 2; it++) {
        double sl = sin(lat);
        double N = GNVS_WGS84_A / sqrt(1.0 - GNVS_WGS84_E2 * sl * sl);
        lat = atan2(z + GNVS_WGS84_E2 * N * sl, p);
    }
    double sl = sin(lat), cl = cos(lat);
    double N = GNVS_WGS84_A / sqrt(1.0 - GNVS_WGS84_E2 * sl * sl);
    *lat_o = lat;
    *lon_o = lon;
    *h_o = (fabs(cl) > 0.1) ? (p / cl - N)
                            : (z / sl - N * (1.0 - GNVS_WGS84_E2));
}

static void gnvs_enu_rot(double lat, double lon, double R[9])
{
    double sl = sin(lat), cl = cos(lat), so = sin(lon), co = cos(lon);
    R[0] = -so;      R[1] = co;       R[2] = 0.0;
    R[3] = -sl * co; R[4] = -sl * so; R[5] = cl;
    R[6] = cl * co;  R[7] = cl * so;  R[8] = sl;
}

static void gnvs_fill_ephem_rec(float ep[BM_GNSS_EPHEM_STRIDE], uint32_t s,
                                double ecc, double inc, double om0, double m0)
{
    memset(ep, 0, BM_GNSS_EPHEM_STRIDE * sizeof(float));
    ep[0] = 360000.0f;
    ep[1] = 5153.65f + 0.25f * (float)(s % 6u);
    ep[2] = (float)ecc;
    ep[3] = (float)m0;
    ep[4] = 4.5e-9f;
    ep[5] = 0.7f + 0.11f * (float)s;
    ep[6] = (float)om0;
    ep[7] = -8.1e-9f;
    ep[8] = (float)inc;
    ep[9] = 2.0e-10f;
    ep[10] = 1.2e-6f;  ep[11] = 8.5e-6f;
    ep[12] = 210.0f;   ep[13] = -18.5f;
    ep[14] = -5.0e-8f; ep[15] = 9.0e-8f;
    ep[16] = 360000.0f;
    ep[17] = -2.4e-4f + 1.1e-5f * (float)s;
    ep[18] = -3.2e-12f;
    ep[19] = 0.0f;
    ep[20] = -8.4e-9f;
}

static void gnvs_fill_constellation(const double rx[3], uint32_t S,
                                    uint64_t *rng, float *sat_out,
                                    float *vel_out)
{
    double lat = 0.0, lon = 0.0, h = 0.0;
    gnvs_ecef_to_geodetic(rx[0], rx[1], rx[2], &lat, &lon, &h);
    double R[9];
    gnvs_enu_rot(lat, lon, R);
    for (uint32_t s = 0u; s < S; s++) {
        double az = GNVS_TWO_PI * ((double)s + 0.3 * gnvs_u01(rng)) / (double)S;
        double el = (15.0 + 65.0 * (0.2 + 0.8 * ((double)((s * 7u) % S) / (double)S))) *
                    (GNVS_PI / 180.0);
        double range = 2.15e7 + 2.5e6 * gnvs_u01(rng);
        double le = range * cos(el) * sin(az);
        double ln = range * cos(el) * cos(az);
        double lu = range * sin(el);
        double sx = rx[0] + R[0] * le + R[3] * ln + R[6] * lu;
        double sy = rx[1] + R[1] * le + R[4] * ln + R[7] * lu;
        double sz = rx[2] + R[2] * le + R[5] * ln + R[8] * lu;
        sat_out[s * 3u + 0u] = (float)sx;
        sat_out[s * 3u + 1u] = (float)sy;
        sat_out[s * 3u + 2u] = (float)sz;
        if (vel_out != NULL) {
            vel_out[s * 3u + 0u] = (float)(-2200.0 * sin(az));
            vel_out[s * 3u + 1u] = (float)(2200.0 * cos(az));
            vel_out[s * 3u + 2u] = (float)(700.0 * sin(el));
        }
    }
}

static void gnvs_fill_illcond_spd(float *Q_out, uint32_t n, double cond,
                                  uint64_t *rng)
{
    double L[32 * 32];
    memset(L, 0, sizeof L);
    for (uint32_t i = 0u; i < n; i++) {
        double frac = (n > 1u) ? ((double)i / (double)(n - 1u)) : 0.0;
        double d = 0.04 * pow(cond, 0.5 * frac);
        L[i * n + i] = d;
        for (uint32_t j = 0u; j < i; j++) {
            L[i * n + j] = (0.65 * gnvs_signed(rng)) * d;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k <= j; k++) s += L[i * n + k] * L[j * n + k];
            Q_out[i * n + j] = (float)s;
            Q_out[j * n + i] = (float)s;
        }
    }
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct gnvs_state {
    gnvs_kind kind;
    gnvs_cand base_cand;
    bm_gpu_gnss *ctx;

    bm_gnss_acquire_params acq_p;
    bm_gnss_track_params trk_p;
    bm_gnss_ephem_params eph_p;
    bm_gnss_pvt_params pvt_p;
    bm_gnss_lambda_params lam_p;
    bm_gnss_rtk_params rtk_p;

    // Shared Metal buffers (ours + base copies)
    id<MTLBuffer> in_b[8];
    id<MTLBuffer> out_b[8];
    id<MTLBuffer> bin_b[8];
    id<MTLBuffer> bout_b[8];
    int n_in;
    int n_out;

    // Extra MPSGraph helper buffers (e.g. CA table, flat peak index, sec peak)
    id<MTLBuffer> mps_aux[4];
    int has_mps;
    gnvs_mps_bundle mps_b;
    gnvs_mps_args mps_a;

    // Pre-allocated zero-malloc CPU baseline scratch
    FFTSetup vdsp_setup;
    uint32_t vdsp_log2;
    uint32_t acq_M; // FFT length (N if pow2 else next_pow2(2N-1))
    float *acq_tw;  // radix-2 twiddles for gcd.10c [M * 2]
    float *acq_chirp; // Bluestein chirp [N * 2] if non-pow2
    float *acq_bfft;  // Bluestein kernel FFT [M * 2] if non-pow2
    float *acq_x_fft; // [D * K * M * 2] (interleaved for gcd, split for vdsp)
    float *acq_x_re;  // [D * K * M] split real for vdsp
    float *acq_x_im;  // [D * K * M] split imag for vdsp
    float *acq_r_re;  // [S * M]
    float *acq_r_im;  // [S * M]
    float *acq_thr;   // per-thread scratch [10 * thr_stride]
    size_t acq_thr_stride;
    int8_t ca_table[32][BM_GNSS_CA_LEN];

    float *trk_thr;   // per-thread vForce scratch [10 * 3 * N]
    float *eph_thr;   // per-thread vForce scratch [10 * 16 * 256]
    double *rtk_thr;  // per-thread LAPACK scratch [10 * 4096]
} gnvs_state;

static void gnvs_state_free(void *v)
{
    gnvs_state *st = (gnvs_state *)v;
    if (st == NULL) return;
    if (st->ctx != NULL) bm_gpu_gnss_free(st->ctx);
    gnvs_mps_args_clear(&st->mps_a);
    gnvs_mps_bundle_clear(&st->mps_b);
    for (int i = 0; i < 8; i++) {
        st->in_b[i] = nil;
        st->out_b[i] = nil;
        st->bin_b[i] = nil;
        st->bout_b[i] = nil;
    }
    for (int i = 0; i < 4; i++) st->mps_aux[i] = nil;
    if (st->vdsp_setup != NULL) vDSP_destroy_fftsetup(st->vdsp_setup);
    free(st->acq_tw);
    free(st->acq_chirp);
    free(st->acq_bfft);
    free(st->acq_x_fft);
    free(st->acq_x_re);
    free(st->acq_x_im);
    free(st->acq_r_re);
    free(st->acq_r_im);
    free(st->acq_thr);
    free(st->trk_thr);
    free(st->eph_thr);
    free(st->rtk_thr);
    free(st);
}

// ---------------------------------------------------------------------------
// Case 1 Baselines: PCPS 2D Doppler-Delay FFT Acquisition
// ---------------------------------------------------------------------------

static void gnvs_fft_pow2_c32(float *buf, uint32_t M, int dir, const float *tw)
{
    for (uint32_t i = 1u, j = 0u; i < M; i++) {
        uint32_t bit = M >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = buf[2u * i], ti = buf[2u * i + 1u];
            buf[2u * i] = buf[2u * j]; buf[2u * i + 1u] = buf[2u * j + 1u];
            buf[2u * j] = tr; buf[2u * j + 1u] = ti;
        }
    }
    const float sgn = (dir < 0) ? -1.0f : 1.0f;
    for (uint32_t len = 2u; len <= M; len <<= 1u) {
        uint32_t half = len >> 1u, step = M / len;
        for (uint32_t i = 0u; i < M; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                float wr = tw[2u * (k * step)], wi = sgn * tw[2u * (k * step) + 1u];
                uint32_t i0 = 2u * (i + k), i1 = 2u * (i + k + half);
                float ur = buf[i0], ui = buf[i0 + 1u];
                float vr = buf[i1] * wr - buf[i1 + 1u] * wi;
                float vi = buf[i1] * wi + buf[i1 + 1u] * wr;
                buf[i0] = ur + vr; buf[i0 + 1u] = ui + vi;
                buf[i1] = ur - vr; buf[i1 + 1u] = ui - vi;
            }
        }
    }
}

static void gnvs_acq_fft_exec(const gnvs_state *st, const float *in, float *out,
                              int dir, float *work)
{
    const uint32_t N = st->acq_p.n_samples, M = st->acq_M;
    if (N == M) {
        if (in != out) memcpy(out, in, (size_t)N * 2u * sizeof(float));
        gnvs_fft_pow2_c32(out, M, dir, st->acq_tw);
        return;
    }
    for (uint32_t n = 0u; n < N; n++) {
        float xr = in[2u * n];
        float xi = (dir > 0) ? -in[2u * n + 1u] : in[2u * n + 1u];
        float wr = st->acq_chirp[2u * n], wi = st->acq_chirp[2u * n + 1u];
        work[2u * n] = xr * wr - xi * wi;
        work[2u * n + 1u] = xr * wi + xi * wr;
    }
    memset(&work[2u * N], 0, (size_t)(M - N) * 2u * sizeof(float));
    gnvs_fft_pow2_c32(work, M, -1, st->acq_tw);
    const float invM = 1.0f / (float)M;
    for (uint32_t k = 0u; k < M; k++) {
        float ar = work[2u * k], ai = work[2u * k + 1u];
        float br = st->acq_bfft[2u * k], bi = st->acq_bfft[2u * k + 1u];
        work[2u * k] = (ar * br - ai * bi) * invM;
        work[2u * k + 1u] = (ar * bi + ai * br) * invM;
    }
    gnvs_fft_pow2_c32(work, M, +1, st->acq_tw);
    for (uint32_t k = 0u; k < N; k++) {
        float ar = work[2u * k], ai = work[2u * k + 1u];
        float wr = st->acq_chirp[2u * k], wi = st->acq_chirp[2u * k + 1u];
        out[2u * k] = ar * wr - ai * wi;
        float yi = ar * wi + ai * wr;
        out[2u * k + 1u] = (dir > 0) ? -yi : yi;
    }
}

static void gnvs_acq_extract_peaks(const float *grid_s, uint32_t D, uint32_t N,
                                   uint32_t excl, double f_start, double f_step,
                                   double fs_hz, double code_rate,
                                   float *p_code, float *p_dop, float *p_snr,
                                   float *p_pow)
{
    double best_v = -1.0;
    uint32_t best_d = 0u, best_t = 0u;
    for (uint32_t d = 0u; d < D; d++) {
        const float *row = grid_s + (size_t)d * N;
        for (uint32_t tau = 0u; tau < N; tau++) {
            double v = (double)row[tau];
            if (v > best_v) { best_v = v; best_d = d; best_t = tau; }
        }
    }
    const float *brow = grid_s + (size_t)best_d * N;
    double sec_v = 0.0;
    for (uint32_t tau = 0u; tau < N; tau++) {
        uint32_t diff = tau >= best_t ? (tau - best_t) : (best_t - tau);
        uint32_t cd = (N - diff < diff) ? (N - diff) : diff;
        if (cd > excl && (double)brow[tau] > sec_v) sec_v = (double)brow[tau];
    }
    uint32_t tm = (best_t == 0u) ? (N - 1u) : (best_t - 1u);
    uint32_t tp = (best_t + 1u == N) ? 0u : (best_t + 1u);
    double mm = sqrt(fmax(0.0, (double)brow[tm]));
    double m0 = sqrt(fmax(0.0, best_v));
    double mp = sqrt(fmax(0.0, (double)brow[tp]));
    double den = mm - 2.0 * m0 + mp;
    double d_sub = 0.0;
    if (den < -1e-12 * m0 && m0 > 0.0) {
        d_sub = 0.5 * (mm - mp) / den;
        if (d_sub < -0.5) d_sub = -0.5;
        if (d_sub > 0.5) d_sub = 0.5;
    }
    double chips = fmod(((double)best_t + d_sub) * (code_rate / fs_hz),
                        (double)BM_GNSS_CA_LEN);
    if (chips < 0.0) chips += (double)BM_GNSS_CA_LEN;
    if (chips >= (double)BM_GNSS_CA_LEN) chips = 0.0;
    double ddop = 0.0;
    if (D >= 3u && best_d > 0u && best_d + 1u < D) {
        double dm = sqrt(fmax(0.0, (double)grid_s[(size_t)(best_d - 1u) * N + best_t]));
        double dp = sqrt(fmax(0.0, (double)grid_s[(size_t)(best_d + 1u) * N + best_t]));
        double dden = dm - 2.0 * m0 + dp;
        if (dden < -1e-12 * m0 && m0 > 0.0) {
            ddop = 0.5 * (dm - dp) / dden;
            if (ddop < -0.5) ddop = -0.5;
            if (ddop > 0.5) ddop = 0.5;
        }
    }
    *p_code = (float)chips;
    *p_dop = (float)(f_start + ((double)best_d + ddop) * f_step);
    *p_snr = (sec_v > 1e-30) ? (float)(best_v / sec_v) : 1.0e30f;
    *p_pow = (float)best_v;
}

static bm_status gnvs_acq_run_gcd(gnvs_state *st)
{
    const bm_gnss_acquire_params *p = &st->acq_p;
    const uint32_t S = p->n_prn, D = p->n_doppler, N = p->n_samples, K = p->n_epochs;
    const double fs = (double)p->fs_hz;
    const double crate = p->code_rate_hz > 0.0f ? (double)p->code_rate_hz : 1.023e6;
    const uint32_t excl = p->excl_samples > 0u ? p->excl_samples : (uint32_t)ceil(fs / crate);
    const float *iq_in = (const float *)st->bin_b[0].contents;
    const uint32_t *prns = (const uint32_t *)st->bin_b[1].contents;
    float *grid_out = (float *)st->bout_b[0].contents;
    float *pc_out = (float *)st->bout_b[1].contents;
    float *pd_out = (float *)st->bout_b[2].contents;
    float *ps_out = (float *)st->bout_b[3].contents;
    float *pp_out = (float *)st->bout_b[4].contents;
    const double inv_n2 = 1.0 / ((double)N * (double)N);
    const double inv_k = 1.0 / (double)K;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    // Phase 1: Doppler wipeoff + forward FFT of IQ [D * K]
    uint32_t dk_tot = D * K;
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)dk_tot * tid) / GNVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)dk_tot * (tid + 1u)) / GNVS_CPU_THREADS);
        float *work = st->acq_thr + tid * st->acq_thr_stride;
        float *buf = work + 2u * st->acq_M;
        for (uint32_t dk = i0; dk < i1; dk++) {
            uint32_t d = dk / K, ep = dk % K;
            double fd = (double)p->doppler_start_hz + (double)d * (double)p->doppler_step_hz;
            double ws = -GNVS_TWO_PI * fd / fs;
            const float *iq = iq_in + (size_t)ep * N * 2u;
            for (uint32_t n = 0u; n < N; n++) {
                double ang = ws * (double)n;
                double cr = cos(ang), ci = sin(ang);
                double ir = (double)iq[2u * n], ii = (double)iq[2u * n + 1u];
                buf[2u * n] = (float)(ir * cr - ii * ci);
                buf[2u * n + 1u] = (float)(ir * ci + ii * cr);
            }
            gnvs_acq_fft_exec(st, buf, st->acq_x_fft + (size_t)dk * N * 2u, -1, work);
        }
    });
    // Phase 2: Per-PRN correlation
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)S * tid) / GNVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)S * (tid + 1u)) / GNVS_CPU_THREADS);
        float *work = st->acq_thr + tid * st->acq_thr_stride;
        float *r_fft = work + 2u * st->acq_M;
        float *prod = r_fft + 2u * N;
        for (uint32_t s = s0; s < s1; s++) {
            const int8_t *ca = st->ca_table[prns[s] - 1u];
            for (uint32_t n = 0u; n < N; n++) {
                uint32_t ci = (uint32_t)((uint64_t)floor((double)n * crate / fs) % BM_GNSS_CA_LEN);
                r_fft[2u * n] = (float)ca[ci];
                r_fft[2u * n + 1u] = 0.0f;
            }
            gnvs_acq_fft_exec(st, r_fft, r_fft, -1, work);
            for (uint32_t k = 0u; k < N; k++) r_fft[2u * k + 1u] = -r_fft[2u * k + 1u];
            float *gs = grid_out + (size_t)s * D * N;
            for (uint32_t d = 0u; d < D; d++) {
                float *row = gs + (size_t)d * N;
                memset(row, 0, (size_t)N * sizeof(float));
                for (uint32_t ep = 0u; ep < K; ep++) {
                    const float *xf = st->acq_x_fft + ((size_t)d * K + ep) * N * 2u;
                    for (uint32_t k = 0u; k < N; k++) {
                        float xr = xf[2u * k], xi = xf[2u * k + 1u];
                        float rr = r_fft[2u * k], ri = r_fft[2u * k + 1u];
                        prod[2u * k] = xr * rr - xi * ri;
                        prod[2u * k + 1u] = xr * ri + xi * rr;
                    }
                    gnvs_acq_fft_exec(st, prod, prod, +1, work);
                    for (uint32_t tau = 0u; tau < N; tau++) {
                        double yr = (double)prod[2u * tau] * inv_n2;
                        double yi = (double)prod[2u * tau + 1u] * inv_n2;
                        row[tau] += (float)((yr * yr + yi * yi) * inv_k);
                    }
                }
            }
            gnvs_acq_extract_peaks(gs, D, N, excl, p->doppler_start_hz,
                                   p->doppler_step_hz, fs, crate,
                                   &pc_out[s], &pd_out[s], &ps_out[s], &pp_out[s]);
        }
    });
    return BM_OK;
}

static bm_status gnvs_acq_run_vdsp(gnvs_state *st)
{
    const bm_gnss_acquire_params *p = &st->acq_p;
    const uint32_t S = p->n_prn, D = p->n_doppler, N = p->n_samples, K = p->n_epochs;
    if ((N & (N - 1u)) != 0u) return BM_ERR_UNSUPPORTED; // pow2 vDSP_fft_zipt
    const vDSP_Length log2n = st->vdsp_log2;
    const double fs = (double)p->fs_hz;
    const double crate = p->code_rate_hz > 0.0f ? (double)p->code_rate_hz : 1.023e6;
    const uint32_t excl = p->excl_samples > 0u ? p->excl_samples : (uint32_t)ceil(fs / crate);
    const float *iq_in = (const float *)st->bin_b[0].contents;
    const uint32_t *prns = (const uint32_t *)st->bin_b[1].contents;
    float *grid_out = (float *)st->bout_b[0].contents;
    float *pc_out = (float *)st->bout_b[1].contents;
    float *pd_out = (float *)st->bout_b[2].contents;
    float *ps_out = (float *)st->bout_b[3].contents;
    float *pp_out = (float *)st->bout_b[4].contents;
    const float scale = (float)(1.0 / ((double)N * (double)N * (double)N * (double)N * (double)K));

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    // Phase 1: Doppler wipeoff + vDSP_fft_zipt of IQ [D * K]
    uint32_t dk_tot = D * K;
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)dk_tot * tid) / GNVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)dk_tot * (tid + 1u)) / GNVS_CPU_THREADS);
        float *work = st->acq_thr + tid * st->acq_thr_stride;
        DSPSplitComplex tmp = {work, work + N};
        float *ang = work + 2u * N;
        float *sbuf = ang + N;
        float *cbuf = sbuf + N;
        int n_int = (int)N;
        for (uint32_t dk = i0; dk < i1; dk++) {
            uint32_t d = dk / K, ep = dk % K;
            float ws = (float)(-GNVS_TWO_PI *
                               ((double)p->doppler_start_hz + (double)d * (double)p->doppler_step_hz) /
                               fs);
            for (uint32_t n = 0u; n < N; n++) ang[n] = ws * (float)n;
            vvsincosf(sbuf, cbuf, ang, &n_int);
            const float *iq = iq_in + (size_t)ep * N * 2u;
            float *xr = st->acq_x_re + (size_t)dk * N;
            float *xi = st->acq_x_im + (size_t)dk * N;
            for (uint32_t n = 0u; n < N; n++) {
                float ir = iq[2u * n], ii = iq[2u * n + 1u];
                xr[n] = ir * cbuf[n] - ii * sbuf[n];
                xi[n] = ir * sbuf[n] + ii * cbuf[n];
            }
            DSPSplitComplex xd = {xr, xi};
            vDSP_fft_zipt(st->vdsp_setup, &xd, 1, &tmp, log2n, kFFTDirection_Forward);
        }
    });
    // Phase 2: Per-PRN vDSP_fft_zipt + vDSP_zvmul + IFFT + vDSP_zvmags
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)S * tid) / GNVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)S * (tid + 1u)) / GNVS_CPU_THREADS);
        float *work = st->acq_thr + tid * st->acq_thr_stride;
        DSPSplitComplex tmp = {work, work + N};
        DSPSplitComplex pr = {work + 2u * N, work + 3u * N};
        float *mag = work + 4u * N;
        for (uint32_t s = s0; s < s1; s++) {
            const int8_t *ca = st->ca_table[prns[s] - 1u];
            float *rr = st->acq_r_re + (size_t)s * N;
            float *ri = st->acq_r_im + (size_t)s * N;
            for (uint32_t n = 0u; n < N; n++) {
                uint32_t ci = (uint32_t)((uint64_t)floor((double)n * crate / fs) % BM_GNSS_CA_LEN);
                rr[n] = (float)ca[ci];
                ri[n] = 0.0f;
            }
            DSPSplitComplex rd = {rr, ri};
            vDSP_fft_zipt(st->vdsp_setup, &rd, 1, &tmp, log2n, kFFTDirection_Forward);
            float *gs = grid_out + (size_t)s * D * N;
            for (uint32_t d = 0u; d < D; d++) {
                float *row = gs + (size_t)d * N;
                vDSP_vclr(row, 1, N);
                for (uint32_t ep = 0u; ep < K; ep++) {
                    size_t dk = (size_t)d * K + ep;
                    DSPSplitComplex xd = {st->acq_x_re + dk * N, st->acq_x_im + dk * N};
                    // vDSP_zvmul(A, ..., B, ..., C, ..., N, -1) computes conj(A) * B
                    vDSP_zvmul(&rd, 1, &xd, 1, &pr, 1, N, -1);
                    vDSP_fft_zipt(st->vdsp_setup, &pr, 1, &tmp, log2n, kFFTDirection_Inverse);
                    vDSP_zvmags(&pr, 1, mag, 1, N);
                    vDSP_vsma(mag, 1, &scale, row, 1, row, 1, N);
                }
            }
            gnvs_acq_extract_peaks(gs, D, N, excl, p->doppler_start_hz,
                                   p->doppler_step_hz, fs, crate,
                                   &pc_out[s], &pd_out[s], &ps_out[s], &pp_out[s]);
        }
    });
    return BM_OK;
}

static int gnvs_build_acq_mps(gnvs_state *st)
{
    const bm_gnss_acquire_params *p = &st->acq_p;
    const uint32_t S = p->n_prn, D = p->n_doppler, N = p->n_samples, K = p->n_epochs;
    const double fs = (double)p->fs_hz;
    const double crate = p->code_rate_hz > 0.0f ? (double)p->code_rate_hz : 1.023e6;
    const uint32_t excl = p->excl_samples > 0u ? p->excl_samples : (uint32_t)ceil(fs / crate);

    // Precompute CA chip table [32, N] float32 in mps_aux[0] (fixed GPS standard)
    // and flat peak index / sec_peak outputs in mps_aux[1], mps_aux[2]
    st->mps_aux[0] = gnvs_alloc_shared((size_t)32u * N * sizeof(float));
    st->mps_aux[1] = gnvs_alloc_shared((size_t)S * sizeof(int32_t));
    st->mps_aux[2] = gnvs_alloc_shared((size_t)S * sizeof(float));
    if (st->mps_aux[0] == nil || st->mps_aux[1] == nil || st->mps_aux[2] == nil) {
        return 0;
    }
    float *ca_n = (float *)st->mps_aux[0].contents;
    for (uint32_t pr = 0u; pr < 32u; pr++) {
        for (uint32_t n = 0u; n < N; n++) {
            uint32_t ci = (uint32_t)((uint64_t)floor((double)n * crate / fs) % BM_GNSS_CA_LEN);
            ca_n[(size_t)pr * N + n] = (float)st->ca_table[pr][ci];
        }
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *iq_t = [g placeholderWithShape:@[@(K), @(N), @2]
                                          dataType:MPSDataTypeFloat32 name:@"iq"];
    MPSGraphTensor *prn_t = [g placeholderWithShape:@[@(S)]
                                           dataType:MPSDataTypeInt32 name:@"prns"];
    MPSGraphTensor *ca_t = [g placeholderWithShape:@[@32, @(N)]
                                          dataType:MPSDataTypeFloat32 name:@"ca"];

    // Gather local PRN codes [S, N] from PRN IDs (1..32 -> 0..31)
    MPSGraphTensor *one_i = [g constantWithScalar:1.0 shape:@[@1] dataType:MPSDataTypeInt32];
    MPSGraphTensor *prn0 = [g subtractionWithPrimaryTensor:prn_t secondaryTensor:one_i name:nil];
    MPSGraphTensor *codes = [g gatherWithUpdatesTensor:ca_t indicesTensor:prn0
                                                  axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *zeros_sn = [g constantWithScalar:0.0 shape:@[@(S), @(N)]
                                            dataType:MPSDataTypeFloat32];
    MPSGraphTensor *codes_c = [g complexTensorWithRealTensor:codes
                                             imaginaryTensor:zeros_sn name:nil];

    MPSGraphFFTDescriptor *fd_fwd = [MPSGraphFFTDescriptor descriptor];
    fd_fwd.inverse = NO;
    fd_fwd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_inv = [MPSGraphFFTDescriptor descriptor];
    fd_inv.inverse = YES;
    fd_inv.scalingMode = MPSGraphFFTScalingModeSize; // divides by N

    MPSGraphTensor *C_fft = [g fastFourierTransformWithTensor:codes_c axes:@[@1]
                                                   descriptor:fd_fwd name:nil];
    MPSGraphTensor *C_conj = [g complexTensorWithRealTensor:[g realPartOfTensor:C_fft name:nil]
                                            imaginaryTensor:[g negativeWithTensor:[g imaginaryPartOfTensor:C_fft name:nil] name:nil]
                                                       name:nil];
    C_conj = [g reshapeTensor:C_conj withShape:@[@(S), @1, @(N)] name:nil];

    // Doppler frequency carrier [D, N]: exp(-i 2pi (f_start + d*f_step) * n / fs)
    MPSGraphTensor *d_idx = [g castTensor:[g coordinateAlongAxis:0 withShape:@[@(D), @1] name:nil]
                                   toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *n_idx = [g castTensor:[g coordinateAlongAxis:1 withShape:@[@1, @(N)] name:nil]
                                   toType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *f0_t = [g constantWithScalar:(double)p->doppler_start_hz dataType:MPSDataTypeFloat32];
    MPSGraphTensor *df_t = [g constantWithScalar:(double)p->doppler_step_hz dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fd_v = [g additionWithPrimaryTensor:f0_t
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:d_idx secondaryTensor:df_t name:nil]
                                                   name:nil];
    MPSGraphTensor *ang = [g multiplicationWithPrimaryTensor:
                               [g multiplicationWithPrimaryTensor:fd_v secondaryTensor:n_idx name:nil]
                                             secondaryTensor:[g constantWithScalar:(-GNVS_TWO_PI / fs) dataType:MPSDataTypeFloat32]
                                                        name:nil];
    MPSGraphTensor *car_c = [g complexTensorWithRealTensor:[g cosWithTensor:ang name:nil]
                                           imaginaryTensor:[g sinWithTensor:ang name:nil]
                                                      name:nil];

    // Accumulate non-coherent power over K epochs into grid [S, D, N]
    MPSGraphTensor *inv_n2k = [g constantWithScalar:(1.0 / ((double)N * (double)N * (double)K))
                                           dataType:MPSDataTypeFloat32];
    MPSGraphTensor *grid = nil;
    for (uint32_t ep = 0u; ep < K; ep++) {
        MPSGraphTensor *iq_ep = [g sliceTensor:iq_t dimension:0 start:(NSInteger)ep length:1 name:nil];
        MPSGraphTensor *ir = [g reshapeTensor:[g sliceTensor:iq_ep dimension:2 start:0 length:1 name:nil]
                                    withShape:@[@1, @(N)] name:nil];
        MPSGraphTensor *ii = [g reshapeTensor:[g sliceTensor:iq_ep dimension:2 start:1 length:1 name:nil]
                                    withShape:@[@1, @(N)] name:nil];
        MPSGraphTensor *iq_c = [g complexTensorWithRealTensor:ir imaginaryTensor:ii name:nil];
        MPSGraphTensor *mixed = [g multiplicationWithPrimaryTensor:iq_c secondaryTensor:car_c name:nil];
        MPSGraphTensor *X_fft = [g fastFourierTransformWithTensor:mixed axes:@[@1]
                                                       descriptor:fd_fwd name:nil];
        X_fft = [g reshapeTensor:X_fft withShape:@[@1, @(D), @(N)] name:nil];
        MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:X_fft secondaryTensor:C_conj name:nil];
        MPSGraphTensor *corr = [g fastFourierTransformWithTensor:prod axes:@[@2]
                                                      descriptor:fd_inv name:nil];
        MPSGraphTensor *cr = [g realPartOfTensor:corr name:nil];
        MPSGraphTensor *ci = [g imaginaryPartOfTensor:corr name:nil];
        MPSGraphTensor *pw = [g multiplicationWithPrimaryTensor:
                                  [g additionWithPrimaryTensor:[g squareWithTensor:cr name:nil]
                                               secondaryTensor:[g squareWithTensor:ci name:nil] name:nil]
                                                secondaryTensor:inv_n2k name:nil];
        grid = (grid == nil) ? pw : [g additionWithPrimaryTensor:grid secondaryTensor:pw name:nil];
    }

    // ArgMax over [D*N] per satellite + circular-exclusion second peak
    MPSGraphTensor *g_flat = [g reshapeTensor:grid withShape:@[@(S), @((NSInteger)D * N)] name:nil];
    MPSGraphTensor *flat_idx = [g reductionArgMaximumWithTensor:g_flat axis:1 name:nil];
    flat_idx = [g reshapeTensor:flat_idx withShape:@[@(S)] name:nil];
    MPSGraphTensor *N_i = [g constantWithScalar:(double)N shape:@[@1] dataType:MPSDataTypeInt32];
    MPSGraphTensor *d_best = [g divisionWithPrimaryTensor:flat_idx secondaryTensor:N_i name:nil];
    MPSGraphTensor *t_best = [g moduloWithPrimaryTensor:flat_idx secondaryTensor:N_i name:nil];
    // Gather best Doppler row [S, N] via gatherAlongAxis
    MPSGraphTensor *d_idx3 = [g broadcastTensor:[g reshapeTensor:d_best withShape:@[@(S), @1, @1] name:nil]
                                        toShape:@[@(S), @1, @(N)] name:nil];
    MPSGraphTensor *brow = [g reshapeTensor:[g gatherAlongAxis:1 withUpdatesTensor:grid
                                                 indicesTensor:d_idx3 name:nil]
                                  withShape:@[@(S), @(N)] name:nil];
    MPSGraphTensor *t_coord = [g coordinateAlongAxis:1 withShape:@[@1, @(N)] name:nil];
    MPSGraphTensor *diff = [g absoluteWithTensor:[g subtractionWithPrimaryTensor:t_coord
                                                                 secondaryTensor:[g reshapeTensor:t_best withShape:@[@(S), @1] name:nil]
                                                                            name:nil] name:nil];
    MPSGraphTensor *cd = [g minimumWithPrimaryTensor:diff
                                     secondaryTensor:[g subtractionWithPrimaryTensor:N_i secondaryTensor:diff name:nil]
                                                name:nil];
    MPSGraphTensor *mask = [g greaterThanWithPrimaryTensor:cd
                                           secondaryTensor:[g constantWithScalar:(double)excl shape:@[@1] dataType:MPSDataTypeInt32]
                                                      name:nil];
    MPSGraphTensor *z_sn = [g constantWithScalar:0.0 shape:@[@(S), @(N)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *masked = [g selectWithPredicateTensor:mask truePredicateTensor:brow
                                     falsePredicateTensor:z_sn name:nil];
    MPSGraphTensor *sec_pk = [g reshapeTensor:[g reductionMaximumWithTensor:masked axis:1 name:nil]
                                    withShape:@[@(S)] name:nil];

    NSArray *feeds = @[iq_t, prn_t, ca_t];
    NSArray *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(K), @(N), @2] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(S)] dataType:MPSDataTypeInt32],
        [[MPSGraphShapedType alloc] initWithShape:@[@32, @(N)] dataType:MPSDataTypeFloat32],
    ];
    NSArray *targets = @[grid, flat_idx, sec_pk];
    if (!gnvs_bundle_compile(&st->mps_b, g, feeds, ftypes, targets)) return 0;

    MPSGraphTensorData *td_iq = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[0]
                                                                        shape:@[@(K), @(N), @2]
                                                                     dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[1]
                                                                        shape:@[@(S)]
                                                                     dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_ca = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_aux[0]
                                                                        shape:@[@32, @(N)]
                                                                     dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_gr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[0]
                                                                        shape:@[@(S), @(D), @(N)]
                                                                     dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_aux[1]
                                                                        shape:@[@(S)]
                                                                     dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_sp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mps_aux[2]
                                                                        shape:@[@(S)]
                                                                     dataType:MPSDataTypeFloat32];
    return gnvs_args_bind(&st->mps_a, &st->mps_b, @[td_iq, td_pr, td_ca],
                          @[td_gr, td_fi, td_sp]);
}

static bm_status gnvs_acq_run_mps(gnvs_state *st, gnvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gnvs_q];
    gnvs_encode_bundle(mcb, &st->mps_b, &st->mps_a, c);
    bm_status ms = gnvs_wait_mps_cb(mcb);
    if (ms != BM_OK) return ms;
    const bm_gnss_acquire_params *p = &st->acq_p;
    const uint32_t S = p->n_prn, D = p->n_doppler, N = p->n_samples;
    const double fs = (double)p->fs_hz;
    const double crate = p->code_rate_hz > 0.0f ? (double)p->code_rate_hz : 1.023e6;
    const float *grid = (const float *)st->bout_b[0].contents;
    const int32_t *fidx = (const int32_t *)st->mps_aux[1].contents;
    const float *sec = (const float *)st->mps_aux[2].contents;
    float *pc_out = (float *)st->bout_b[1].contents;
    float *pd_out = (float *)st->bout_b[2].contents;
    float *ps_out = (float *)st->bout_b[3].contents;
    float *pp_out = (float *)st->bout_b[4].contents;
    for (uint32_t s = 0u; s < S; s++) {
        uint32_t fi = (uint32_t)fidx[s];
        if (fi >= D * N) return BM_ERR_GPU;
        uint32_t bd = fi / N, bt = fi % N;
        const float *gs = grid + (size_t)s * D * N;
        const float *brow = gs + (size_t)bd * N;
        uint32_t tm = (bt == 0u) ? (N - 1u) : (bt - 1u);
        uint32_t tp = (bt + 1u == N) ? 0u : (bt + 1u);
        double y0 = (double)brow[bt];
        double mm = sqrt(fmax(0.0, (double)brow[tm]));
        double m0 = sqrt(fmax(0.0, y0));
        double mp = sqrt(fmax(0.0, (double)brow[tp]));
        double den = mm - 2.0 * m0 + mp;
        double ds = 0.0;
        if (den < -1e-12 * m0 && m0 > 0.0) {
            ds = 0.5 * (mm - mp) / den;
            if (ds < -0.5) ds = -0.5;
            if (ds > 0.5) ds = 0.5;
        }
        double chips = fmod(((double)bt + ds) * (crate / fs),
                            (double)BM_GNSS_CA_LEN);
        if (chips < 0.0) chips += (double)BM_GNSS_CA_LEN;
        if (chips >= (double)BM_GNSS_CA_LEN) chips = 0.0;
        double ddop = 0.0;
        if (D >= 3u && bd > 0u && bd + 1u < D) {
            double dm = sqrt(fmax(0.0, (double)gs[(size_t)(bd - 1u) * N + bt]));
            double dp = sqrt(fmax(0.0, (double)gs[(size_t)(bd + 1u) * N + bt]));
            double dden = dm - 2.0 * m0 + dp;
            if (dden < -1e-12 * m0 && m0 > 0.0) {
                ddop = 0.5 * (dm - dp) / dden;
                if (ddop < -0.5) ddop = -0.5;
                if (ddop > 0.5) ddop = 0.5;
            }
        }
        pc_out[s] = (float)chips;
        pd_out[s] = (float)((double)p->doppler_start_hz +
                            ((double)bd + ddop) * (double)p->doppler_step_hz);
        double sv = (double)sec[s];
        ps_out[s] = (sv > 1e-30) ? (float)(y0 / sv) : 1.0e30f;
        pp_out[s] = (float)y0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: Multi-Channel EPL Code/Carrier Tracking
// ---------------------------------------------------------------------------

static inline uint32_t gnvs_wrap_chip(double ph)
{
    double m = fmod(floor(ph), (double)BM_GNSS_CA_LEN);
    int32_t i = (int32_t)m;
    if (i < 0) i += (int32_t)BM_GNSS_CA_LEN;
    if (i >= (int32_t)BM_GNSS_CA_LEN) i -= (int32_t)BM_GNSS_CA_LEN;
    return (uint32_t)i;
}

static void gnvs_loop_gains(double bw, double zeta, double t_coh,
                            double *k1, double *k2)
{
    if (bw <= 0.0) { *k1 = 0.0; *k2 = 0.0; return; }
    double wn = bw * (8.0 * zeta) / (4.0 * zeta * zeta + 1.0);
    *k1 = wn * wn * t_coh;
    *k2 = 2.0 * zeta * wn;
}

static bm_status gnvs_trk_run_cpu(gnvs_state *st, int use_vforce)
{
    const bm_gnss_track_params *p = &st->trk_p;
    const uint32_t C = p->n_chan, T = p->n_epochs, N = p->n_samples;
    const double fs = (double)p->fs_hz;
    const double sp = p->spacing_chips > 0.0f ? (double)p->spacing_chips : 0.5;
    const double half_d = 0.5 * sp, dll_scale = 1.0 - half_d;
    const double zeta = p->damping > 0.0f ? (double)p->damping : 0.7071067811865475;
    const double t_coh = (double)N / fs, inv_n = 1.0 / (double)N;
    double k1_d = 0.0, k2_d = 0.0, k1_p = 0.0, k2_p = 0.0;
    gnvs_loop_gains((double)p->dll_bw_hz, zeta, t_coh, &k1_d, &k2_d);
    gnvs_loop_gains((double)p->pll_bw_hz, zeta, t_coh, &k1_p, &k2_p);

    const float *iq_in = (const float *)st->bin_b[0].contents;
    const uint32_t *prns = (const uint32_t *)st->bin_b[1].contents;
    const float *init_st = (const float *)st->bin_b[2].contents;
    float *corr_out = (float *)st->bout_b[0].contents;
    float *disc_out = (float *)st->bout_b[1].contents;
    float *fin_out = (float *)st->bout_b[2].contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)C * tid) / GNVS_CPU_THREADS);
        uint32_t c1 = (uint32_t)(((uint64_t)C * (tid + 1u)) / GNVS_CPU_THREADS);
        float *ang = st->trk_thr + tid * 3u * N;
        float *sbuf = ang + N, *cbuf = sbuf + N;
        int n_int = (int)N;
        for (uint32_t c = c0; c < c1; c++) {
            const int8_t *ca = st->ca_table[prns[c] - 1u];
            const float *s0 = init_st + (size_t)c * 6u;
            double cph = fmod((double)s0[0], 1023.0);
            if (cph < 0.0) cph += 1023.0;
            double crate = (double)s0[1];
            double carph = remainder((double)s0[2], GNVS_TWO_PI);
            double carf = (double)s0[3];
            double pdll = (double)s0[4], ppll = (double)s0[5];
            for (uint32_t ep = 0u; ep < T; ep++) {
                const float *iq = iq_in + (size_t)ep * N * 2u;
                double ws = -GNVS_TWO_PI * carf / fs;
                double cs = crate / fs;
                double ie = 0.0, qe = 0.0, ip = 0.0, qp = 0.0, il = 0.0, ql = 0.0;
                if (use_vforce) {
                    for (uint32_t n = 0u; n < N; n++) {
                        ang[n] = (float)(-carph + ws * (double)n);
                    }
                    vvsincosf(sbuf, cbuf, ang, &n_int);
                    for (uint32_t n = 0u; n < N; n++) {
                        double ph = cph + (double)n * cs;
                        double ir = (double)iq[2u * n], ii = (double)iq[2u * n + 1u];
                        double cr = (double)cbuf[n], ci = (double)sbuf[n];
                        double zr = ir * cr - ii * ci, zi = ir * ci + ii * cr;
                        double ce = (double)ca[gnvs_wrap_chip(ph + half_d)];
                        double cp = (double)ca[gnvs_wrap_chip(ph)];
                        double cl = (double)ca[gnvs_wrap_chip(ph - half_d)];
                        ie += zr * ce; qe += zi * ce;
                        ip += zr * cp; qp += zi * cp;
                        il += zr * cl; ql += zi * cl;
                    }
                } else {
                    double dcr = cos(ws), dci = sin(ws);
                    for (uint32_t n0 = 0u; n0 < N; n0 += 32u) {
                        uint32_t n1 = n0 + 32u < N ? n0 + 32u : N;
                        double a0 = -carph + remainder(ws * (double)n0, GNVS_TWO_PI);
                        double cr = cos(a0), ci = sin(a0);
                        double ph = cph + (double)n0 * cs;
                        for (uint32_t n = n0; n < n1; n++) {
                            double ir = (double)iq[2u * n], ii = (double)iq[2u * n + 1u];
                            double zr = ir * cr - ii * ci, zi = ir * ci + ii * cr;
                            double ce = (double)ca[gnvs_wrap_chip(ph + half_d)];
                            double cp = (double)ca[gnvs_wrap_chip(ph)];
                            double cl = (double)ca[gnvs_wrap_chip(ph - half_d)];
                            ie += zr * ce; qe += zi * ce;
                            ip += zr * cp; qp += zi * cp;
                            il += zr * cl; ql += zi * cl;
                            double ncr = cr * dcr - ci * dci;
                            double nci = cr * dci + ci * dcr;
                            cr = ncr; ci = nci;
                            ph += cs;
                        }
                    }
                }
                ie *= inv_n; qe *= inv_n; ip *= inv_n; qp *= inv_n; il *= inv_n; ql *= inv_n;
                float *co = corr_out + ((size_t)c * T + ep) * 6u;
                co[0] = (float)ie; co[1] = (float)qe;
                co[2] = (float)ip; co[3] = (float)qp;
                co[4] = (float)il; co[5] = (float)ql;
                double me = hypot(ie, qe), ml = hypot(il, ql), es = me + ml;
                double edll = es > 0.0 ? (dll_scale * (me - ml) / es) : 0.0;
                double epll = (ip != 0.0 || qp != 0.0)
                    ? (ip == 0.0 ? (qp > 0.0 ? 0.25 : -0.25) : atan(qp / ip) / GNVS_TWO_PI)
                    : 0.0;
                float *dout = disc_out + ((size_t)c * T + ep) * 2u;
                dout[0] = (float)edll; dout[1] = (float)epll;
                cph = fmod(cph + crate * t_coh, 1023.0);
                if (cph < 0.0) cph += 1023.0;
                carph = remainder(carph + fmod(carf * t_coh, 1.0) * GNVS_TWO_PI, GNVS_TWO_PI);
                if (k1_d > 0.0 || k2_d > 0.0) {
                    crate += k1_d * edll + k2_d * (edll - pdll);
                    if (crate < 1.0) crate = 1.0;
                    pdll = edll;
                }
                if (k1_p > 0.0 || k2_p > 0.0) {
                    carf += k1_p * epll + k2_p * (epll - ppll);
                    ppll = epll;
                }
            }
            float *fo = fin_out + (size_t)c * 6u;
            fo[0] = (float)cph; fo[1] = (float)crate;
            fo[2] = (float)carph; fo[3] = (float)carf;
            fo[4] = (float)pdll; fo[5] = (float)ppll;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 3 Baselines: Broadcast Ephemeris + Klobuchar / Saastamoinen Atmosphere
// ---------------------------------------------------------------------------

static bm_status gnvs_eph_run_gcd(gnvs_state *st)
{
    const uint32_t B = st->eph_p.batch, S = st->eph_p.n_sat;
    const float *ephem = (const float *)st->bin_b[0].contents;
    const float *t_tx_all = (const float *)st->bin_b[1].contents;
    const float *rx_all = (const float *)st->bin_b[2].contents;
    float *sat_out = (float *)st->bout_b[0].contents;
    float *clk_out = (float *)st->bout_b[1].contents;
    float *atm_out = (float *)st->bout_b[2].contents;
    float *ea_out = (float *)st->bout_b[3].contents;
    static const double ka[4] = {1.1176e-8, 2.2352e-8, -5.9605e-8, -1.1921e-7};
    static const double kb[4] = {1.1674e5, 3.2768e4, -1.9661e5, -1.9661e5};

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GNVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GNVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *rx = rx_all + (size_t)b * 3u;
            double rx_x = rx[0], rx_y = rx[1], rx_z = rx[2];
            double lat = 0.0, lon = 0.0, h = 0.0;
            gnvs_ecef_to_geodetic(rx_x, rx_y, rx_z, &lat, &lon, &h);
            double R[9]; gnvs_enu_rot(lat, lon, R);
            double hc = h < 0.0 ? 0.0 : (h > 40000.0 ? 40000.0 : h);
            double tf = 1.0 - 2.2557e-5 * hc; if (tf < 0.05) tf = 0.05;
            double P_hPa = 1013.25 * pow(tf, 5.2568);
            double T_K = 288.15 - 0.0065 * hc; if (T_K < 180.0) T_K = 180.0;
            double ew = 6.108 * 0.5 * exp((17.15 * T_K - 4684.0) / (T_K - 38.45));
            double zd = 1.0 - 0.00266 * cos(2.0 * lat) - 2.8e-7 * (h > 0.0 ? h : 0.0);
            if (zd < 0.1) zd = 0.1;
            double zt = (0.0022768 * P_hPa) / zd + 0.002277 * (1255.0 / T_K + 0.05) * ew;
            double phi_u = lat / GNVS_PI, lam_u = lon / GNVS_PI;
            for (uint32_t s = 0u; s < S; s++) {
                size_t bs = (size_t)b * S + s;
                const float *ep = ephem + (size_t)s * BM_GNSS_EPHEM_STRIDE;
                double t_tx = t_tx_all[bs], t_oe = ep[0];
                double tk = t_tx - t_oe;
                if (tk > 302400.0) tk -= 604800.0;
                if (tk < -302400.0) tk += 604800.0;
                double sqa = ep[1], ecc = ep[2], A = sqa * sqa;
                double n_m = sqrt(GNVS_MU_E / (A * A * A)) + (double)ep[4];
                double Mk = remainder((double)ep[3] + n_m * tk, GNVS_TWO_PI);
                double Ek = Mk + ecc * sin(Mk);
                for (int it = 0; it < 10; it++) {
                    double dE = (Ek - ecc * sin(Ek) - Mk) / (1.0 - ecc * cos(Ek));
                    Ek -= dE; if (fabs(dE) < 1e-12) break;
                }
                double sE = sin(Ek), cE = cos(Ek);
                double nu = atan2(sqrt(1.0 - ecc * ecc) * sE, cE - ecc);
                double pk = nu + (double)ep[5];
                double s2p = sin(2.0 * pk), c2p = cos(2.0 * pk);
                double uk = pk + (double)ep[11] * s2p + (double)ep[10] * c2p;
                double rk = A * (1.0 - ecc * cE) + (double)ep[13] * s2p + (double)ep[12] * c2p;
                double ik = (double)ep[8] + (double)ep[15] * s2p + (double)ep[14] * c2p + (double)ep[9] * tk;
                double xp = rk * cos(uk), yp = rk * sin(uk);
                double omk = (double)ep[6] + ((double)ep[7] - GNVS_OMEGA_E) * tk - GNVS_OMEGA_E * t_oe;
                double som = sin(omk), com = cos(omk), si = sin(ik), ci = cos(ik);
                double x0 = xp * com - yp * ci * som, y0 = xp * som + yp * ci * com, z0 = yp * si;
                double dtc = t_tx - (double)ep[16];
                if (dtc > 302400.0) dtc -= 604800.0;
                if (dtc < -302400.0) dtc += 604800.0;
                double clk = (double)ep[17] + (double)ep[18] * dtc + (double)ep[19] * dtc * dtc +
                             GNVS_F_REL * ecc * sqa * sE - (double)ep[20];
                double rng = sqrt((x0 - rx_x) * (x0 - rx_x) + (y0 - rx_y) * (y0 - rx_y) + (z0 - rx_z) * (z0 - rx_z));
                double the = GNVS_OMEGA_E * (rng / GNVS_C_LIGHT);
                double ce = cos(the), se = sin(the);
                double sx = x0 * ce + y0 * se, sy = -x0 * se + y0 * ce, sz = z0;
                double dx = sx - rx_x, dy = sy - rx_y, dz = sz - rx_z;
                double ee = R[0] * dx + R[1] * dy + R[2] * dz;
                double en = R[3] * dx + R[4] * dy + R[5] * dz;
                double eu = R[6] * dx + R[7] * dy + R[8] * dz;
                double el = atan2(eu, hypot(ee, en));
                double az = atan2(ee, en); if (az < 0.0) az += GNVS_TWO_PI;
                double esc = (el > 0.0 ? el : 0.0) / GNVS_PI;
                double psi = 0.0137 / (esc + 0.11) - 0.022;
                double pi_i = phi_u + psi * cos(az);
                if (pi_i > 0.416) pi_i = 0.416;
                if (pi_i < -0.416) pi_i = -0.416;
                double li = lam_u + (psi * sin(az)) / cos(GNVS_PI * pi_i);
                double pm = pi_i + 0.064 * cos(GNVS_PI * (li - 1.617));
                double tl = fmod(43200.0 * li + t_tx, 86400.0); if (tl < 0.0) tl += 86400.0;
                double dm = 0.53 - esc, fio = 1.0 + 16.0 * dm * dm * dm;
                double per = kb[0] + pm * (kb[1] + pm * (kb[2] + pm * kb[3]));
                if (per < 72000.0) per = 72000.0;
                double amp = ka[0] + pm * (ka[1] + pm * (ka[2] + pm * ka[3]));
                if (amp < 0.0) amp = 0.0;
                double xph = GNVS_TWO_PI * (tl - 50400.0) / per;
                double tio = 5.0e-9;
                if (fabs(xph) < 1.57) { double x2 = xph * xph; tio += amp * (1.0 - 0.5 * x2 + (x2 * x2) / 24.0); }
                double iono = GNVS_C_LIGHT * fio * tio;
                double elc = el > (5.0 * GNVS_PI / 180.0) ? el : (5.0 * GNVS_PI / 180.0);
                double sel = sin(elc);
                double trop = (1.001 / sqrt(0.002001 + sel * sel)) * zt;
                sat_out[bs * 3u + 0u] = (float)sx;
                sat_out[bs * 3u + 1u] = (float)sy;
                sat_out[bs * 3u + 2u] = (float)sz;
                clk_out[bs] = (float)clk;
                atm_out[bs * 2u + 0u] = (float)iono;
                atm_out[bs * 2u + 1u] = (float)trop;
                ea_out[bs * 2u + 0u] = (float)el;
                ea_out[bs * 2u + 1u] = (float)az;
            }
        }
    });
    return BM_OK;
}

static bm_status gnvs_eph_run_vforce(gnvs_state *st)
{
    const uint32_t B = st->eph_p.batch, S = st->eph_p.n_sat;
    const float *ephem = (const float *)st->bin_b[0].contents;
    const float *t_tx_all = (const float *)st->bin_b[1].contents;
    const float *rx_all = (const float *)st->bin_b[2].contents;
    float *sat_out = (float *)st->bout_b[0].contents;
    float *clk_out = (float *)st->bout_b[1].contents;
    float *atm_out = (float *)st->bout_b[2].contents;
    float *ea_out = (float *)st->bout_b[3].contents;
    static const float ka[4] = {1.1176e-8f, 2.2352e-8f, -5.9605e-8f, -1.1921e-7f};
    static const float kb[4] = {1.1674e5f, 3.2768e4f, -1.9661e5f, -1.9661e5f};

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GNVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GNVS_CPU_THREADS);
        float *scr = st->eph_thr + tid * 16u * 256u;
        float *v_Mk = scr, *v_Ek = scr + 256, *v_sE = scr + 512, *v_cE = scr + 768;
        float *v_uk = scr + 1024, *v_su = scr + 1280, *v_cu = scr + 1536;
        float *v_om = scr + 1792, *v_so = scr + 2048, *v_co = scr + 2304;
        float *v_ik = scr + 2560, *v_si = scr + 2816, *v_ci = scr + 3072;
        float *v_tk = scr + 3328, *v_rk = scr + 3584, *v_az = scr + 3840;
        const uint32_t b_chunk = 256u / S > 0u ? 256u / S : 1u;
        for (uint32_t bb = b0; bb < b1; bb += b_chunk) {
            uint32_t bc = (bb + b_chunk < b1) ? (bb + b_chunk - bb) : (b1 - bb);
            int cnt = (int)(bc * S);
            for (uint32_t bi = 0u; bi < bc; bi++) {
                uint32_t b = bb + bi;
                for (uint32_t s = 0u; s < S; s++) {
                    uint32_t idx = bi * S + s;
                    const float *ep = ephem + (size_t)s * BM_GNSS_EPHEM_STRIDE;
                    double tk = (double)t_tx_all[(size_t)b * S + s] - (double)ep[0];
                    if (tk > 302400.0) tk -= 604800.0;
                    if (tk < -302400.0) tk += 604800.0;
                    double sqa = ep[1], A = sqa * sqa;
                    double nm = sqrt(GNVS_MU_E / (A * A * A)) + (double)ep[4];
                    double Mk = remainder((double)ep[3] + nm * tk, GNVS_TWO_PI);
                    v_tk[idx] = (float)tk;
                    v_Mk[idx] = (float)Mk;
                    v_Ek[idx] = (float)Mk;
                    v_om[idx] = (float)remainder((double)ep[6] + ((double)ep[7] - GNVS_OMEGA_E) * tk - GNVS_OMEGA_E * (double)ep[0], GNVS_TWO_PI);
                }
            }
            for (int it = 0; it < 5; it++) {
                vvsincosf(v_sE, v_cE, v_Ek, &cnt);
                for (int i = 0; i < cnt; i++) {
                    float ecc = ephem[((uint32_t)i % S) * BM_GNSS_EPHEM_STRIDE + 2u];
                    v_Ek[i] -= (v_Ek[i] - ecc * v_sE[i] - v_Mk[i]) / (1.0f - ecc * v_cE[i]);
                }
            }
            vvsincosf(v_sE, v_cE, v_Ek, &cnt);
            for (int i = 0; i < cnt; i++) {
                const float *ep = ephem + ((uint32_t)i % S) * BM_GNSS_EPHEM_STRIDE;
                float ecc = ep[2], sqa = ep[1];
                float nu = atan2f(sqrtf(1.0f - ecc * ecc) * v_sE[i], v_cE[i] - ecc);
                float pk = nu + ep[5];
                float s2p = sinf(2.0f * pk), c2p = cosf(2.0f * pk);
                v_uk[i] = pk + ep[11] * s2p + ep[10] * c2p;
                v_rk[i] = sqa * sqa * (1.0f - ecc * v_cE[i]) + ep[13] * s2p + ep[12] * c2p;
                v_ik[i] = ep[8] + ep[15] * s2p + ep[14] * c2p + ep[9] * v_tk[i];
            }
            vvsincosf(v_su, v_cu, v_uk, &cnt);
            vvsincosf(v_so, v_co, v_om, &cnt);
            vvsincosf(v_si, v_ci, v_ik, &cnt);
            for (uint32_t bi = 0u; bi < bc; bi++) {
                uint32_t b = bb + bi;
                const float *rx = rx_all + (size_t)b * 3u;
                double lat = 0.0, lon = 0.0, h = 0.0;
                gnvs_ecef_to_geodetic(rx[0], rx[1], rx[2], &lat, &lon, &h);
                double R[9]; gnvs_enu_rot(lat, lon, R);
                double hc = h < 0.0 ? 0.0 : (h > 40000.0 ? 40000.0 : h);
                double tf = 1.0 - 2.2557e-5 * hc; if (tf < 0.05) tf = 0.05;
                double P_hPa = 1013.25 * pow(tf, 5.2568);
                double T_K = 288.15 - 0.0065 * hc; if (T_K < 180.0) T_K = 180.0;
                double ew = 6.108 * 0.5 * exp((17.15 * T_K - 4684.0) / (T_K - 38.45));
                double zd = 1.0 - 0.00266 * cos(2.0 * lat) - 2.8e-7 * (h > 0.0 ? h : 0.0);
                if (zd < 0.1) zd = 0.1;
                float zt = (float)((0.0022768 * P_hPa) / zd + 0.002277 * (1255.0 / T_K + 0.05) * ew);
                float phi_u = (float)(lat / GNVS_PI), lam_u = (float)(lon / GNVS_PI);
                for (uint32_t s = 0u; s < S; s++) {
                    uint32_t i = bi * S + s;
                    size_t bs = (size_t)b * S + s;
                    const float *ep = ephem + (size_t)s * BM_GNSS_EPHEM_STRIDE;
                    float xp = v_rk[i] * v_cu[i], yp = v_rk[i] * v_su[i];
                    float x0 = xp * v_co[i] - yp * v_ci[i] * v_so[i];
                    float y0 = xp * v_so[i] + yp * v_ci[i] * v_co[i];
                    float z0 = yp * v_si[i];
                    float dx0 = x0 - rx[0], dy0 = y0 - rx[1], dz0 = z0 - rx[2];
                    float rng = sqrtf(dx0 * dx0 + dy0 * dy0 + dz0 * dz0);
                    float the = (float)GNVS_OMEGA_E * (rng / (float)GNVS_C_LIGHT);
                    float ce = cosf(the), se = sinf(the);
                    float sx = x0 * ce + y0 * se, sy = -x0 * se + y0 * ce, sz = z0;
                    float dtc = t_tx_all[bs] - ep[16];
                    if (dtc > 302400.0f) dtc -= 604800.0f;
                    if (dtc < -302400.0f) dtc += 604800.0f;
                    float clk = ep[17] + ep[18] * dtc + ep[19] * dtc * dtc +
                                (float)GNVS_F_REL * ep[2] * ep[1] * v_sE[i] - ep[20];
                    float dx = sx - rx[0], dy = sy - rx[1], dz = sz - rx[2];
                    float ee = (float)R[0] * dx + (float)R[1] * dy + (float)R[2] * dz;
                    float en = (float)R[3] * dx + (float)R[4] * dy + (float)R[5] * dz;
                    float eu = (float)R[6] * dx + (float)R[7] * dy + (float)R[8] * dz;
                    float el = atan2f(eu, hypotf(ee, en));
                    float az = atan2f(ee, en); if (az < 0.0f) az += (float)GNVS_TWO_PI;
                    v_az[i] = az;
                    float esc = (el > 0.0f ? el : 0.0f) / (float)GNVS_PI;
                    float psi = 0.0137f / (esc + 0.11f) - 0.022f;
                    float pi_i = phi_u + psi * cosf(az);
                    if (pi_i > 0.416f) pi_i = 0.416f;
                    if (pi_i < -0.416f) pi_i = -0.416f;
                    float li = lam_u + (psi * sinf(az)) / cosf((float)GNVS_PI * pi_i);
                    float pm = pi_i + 0.064f * cosf((float)GNVS_PI * (li - 1.617f));
                    float tl = fmodf(43200.0f * li + t_tx_all[bs], 86400.0f); if (tl < 0.0f) tl += 86400.0f;
                    float dm = 0.53f - esc, fio = 1.0f + 16.0f * dm * dm * dm;
                    float per = kb[0] + pm * (kb[1] + pm * (kb[2] + pm * kb[3]));
                    if (per < 72000.0f) per = 72000.0f;
                    float amp = ka[0] + pm * (ka[1] + pm * (ka[2] + pm * ka[3]));
                    if (amp < 0.0f) amp = 0.0f;
                    float xph = (float)GNVS_TWO_PI * (tl - 50400.0f) / per;
                    float tio = 5.0e-9f;
                    if (fabsf(xph) < 1.57f) { float x2 = xph * xph; tio += amp * (1.0f - 0.5f * x2 + (x2 * x2) / 24.0f); }
                    float iono = (float)GNVS_C_LIGHT * fio * tio;
                    float elc = el > (float)(5.0 * GNVS_PI / 180.0) ? el : (float)(5.0 * GNVS_PI / 180.0);
                    float sel = sinf(elc);
                    float trop = (1.001f / sqrtf(0.002001f + sel * sel)) * zt;
                    sat_out[bs * 3u + 0u] = sx; sat_out[bs * 3u + 1u] = sy; sat_out[bs * 3u + 2u] = sz;
                    clk_out[bs] = clk;
                    atm_out[bs * 2u + 0u] = iono; atm_out[bs * 2u + 1u] = trop;
                    ea_out[bs * 2u + 0u] = el; ea_out[bs * 2u + 1u] = az;
                }
            }
        }
    });
    return BM_OK;
}

static int gnvs_build_eph_mps(gnvs_state *st)
{
    const uint32_t B = st->eph_p.batch, S = st->eph_p.n_sat;
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *ep_t = [g placeholderWithShape:@[@(S), @24] dataType:MPSDataTypeFloat32 name:@"ep"];
    MPSGraphTensor *tt_t = [g placeholderWithShape:@[@(B), @(S)] dataType:MPSDataTypeFloat32 name:@"tt"];
    MPSGraphTensor *rx_t = [g placeholderWithShape:@[@(B), @3] dataType:MPSDataTypeFloat32 name:@"rx"];

    MPSGraphTensor *(^epCol)(NSInteger) = ^(NSInteger k) {
        return [g reshapeTensor:[g sliceTensor:ep_t dimension:1 start:k length:1 name:nil]
                      withShape:@[@1, @(S)] name:nil];
    };
    MPSGraphTensor *c_pi = [g constantWithScalar:GNVS_PI dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2pi = [g constantWithScalar:GNVS_TWO_PI dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_oe = [g constantWithScalar:GNVS_OMEGA_E dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_c = [g constantWithScalar:GNVS_C_LIGHT dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];

    // Receiver Bowring geodetic [B, 1]
    MPSGraphTensor *rxx = [g sliceTensor:rx_t dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *rxy = [g sliceTensor:rx_t dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *rxz = [g sliceTensor:rx_t dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *p_xy = [g squareRootWithTensor:
        [g additionWithPrimaryTensor:[g squareWithTensor:rxx name:nil]
                     secondaryTensor:[g squareWithTensor:rxy name:nil] name:nil] name:nil];
    MPSGraphTensor *lon = [g atan2WithPrimaryTensor:rxy secondaryTensor:rxx name:nil];
    MPSGraphTensor *th = [g atan2WithPrimaryTensor:[g multiplicationWithPrimaryTensor:rxz secondaryTensor:[g constantWithScalar:GNVS_WGS84_A dataType:MPSDataTypeFloat32] name:nil]
                                   secondaryTensor:[g multiplicationWithPrimaryTensor:p_xy secondaryTensor:[g constantWithScalar:GNVS_WGS84_B dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *sth = [g sinWithTensor:th name:nil], *cth = [g cosWithTensor:th name:nil];
    MPSGraphTensor *sth3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:sth name:nil] secondaryTensor:sth name:nil];
    MPSGraphTensor *cth3 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:cth name:nil] secondaryTensor:cth name:nil];
    MPSGraphTensor *lat = [g atan2WithPrimaryTensor:[g additionWithPrimaryTensor:rxz secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(GNVS_WGS84_EP2 * GNVS_WGS84_B) dataType:MPSDataTypeFloat32] secondaryTensor:sth3 name:nil] name:nil]
                                    secondaryTensor:[g subtractionWithPrimaryTensor:p_xy secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(GNVS_WGS84_E2 * GNVS_WGS84_A) dataType:MPSDataTypeFloat32] secondaryTensor:cth3 name:nil] name:nil] name:nil];
    MPSGraphTensor *sl = [g sinWithTensor:lat name:nil], *cl = [g cosWithTensor:lat name:nil];
    MPSGraphTensor *so = [g sinWithTensor:lon name:nil], *co = [g cosWithTensor:lon name:nil];
    MPSGraphTensor *N_r = [g divisionWithPrimaryTensor:[g constantWithScalar:GNVS_WGS84_A dataType:MPSDataTypeFloat32]
                                       secondaryTensor:[g squareRootWithTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:GNVS_WGS84_E2 dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:sl name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *h_r = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:p_xy secondaryTensor:[g maximumWithPrimaryTensor:cl secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil]
                                          secondaryTensor:N_r name:nil];
    MPSGraphTensor *hc = [g clampWithTensor:h_r minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] maxValueTensor:[g constantWithScalar:40000.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *tf = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.2557e-5 dataType:MPSDataTypeFloat32] secondaryTensor:hc name:nil] name:nil]
                                     secondaryTensor:[g constantWithScalar:0.05 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *P_h = [g multiplicationWithPrimaryTensor:[g constantWithScalar:1013.25 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g powerWithPrimaryTensor:tf secondaryTensor:[g constantWithScalar:5.2568 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *T_k = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:288.15 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.0065 dataType:MPSDataTypeFloat32] secondaryTensor:hc name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:180.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *ew = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(6.108 * 0.5) dataType:MPSDataTypeFloat32]
                                            secondaryTensor:[g exponentWithTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:17.15 dataType:MPSDataTypeFloat32] secondaryTensor:T_k name:nil] secondaryTensor:[g constantWithScalar:4684.0 dataType:MPSDataTypeFloat32] name:nil]
                                                                                               secondaryTensor:[g subtractionWithPrimaryTensor:T_k secondaryTensor:[g constantWithScalar:38.45 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *zd = [g maximumWithPrimaryTensor:
        [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.00266 dataType:MPSDataTypeFloat32] secondaryTensor:[g cosWithTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:lat name:nil] name:nil] name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.8e-7 dataType:MPSDataTypeFloat32] secondaryTensor:[g maximumWithPrimaryTensor:h_r secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil]
                                     secondaryTensor:[g constantWithScalar:0.1 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *zt = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.0022768 dataType:MPSDataTypeFloat32] secondaryTensor:P_h name:nil] secondaryTensor:zd name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.002277 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:1255.0 dataType:MPSDataTypeFloat32] secondaryTensor:T_k name:nil] secondaryTensor:[g constantWithScalar:0.05 dataType:MPSDataTypeFloat32] name:nil] name:nil] secondaryTensor:ew name:nil] name:nil];

    // Ephemeris Kepler [B, S]
    MPSGraphTensor *toe = epCol(0), *sqa = epCol(1), *ecc = epCol(2), *m0 = epCol(3);
    MPSGraphTensor *dn = epCol(4), *om = epCol(5), *om0 = epCol(6), *omd = epCol(7);
    MPSGraphTensor *i0 = epCol(8), *idot = epCol(9), *cuc = epCol(10), *cus = epCol(11);
    MPSGraphTensor *crc = epCol(12), *crs = epCol(13), *cic = epCol(14), *cis = epCol(15);
    MPSGraphTensor *toc = epCol(16), *af0 = epCol(17), *af1 = epCol(18), *af2 = epCol(19), *tgd = epCol(20);
    MPSGraphTensor *tk = [g subtractionWithPrimaryTensor:tt_t secondaryTensor:toe name:nil];
    MPSGraphTensor *A = [g squareWithTensor:sqa name:nil];
    MPSGraphTensor *a32 = [g multiplicationWithPrimaryTensor:A secondaryTensor:sqa name:nil];
    MPSGraphTensor *nm = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:sqrt(GNVS_MU_E) dataType:MPSDataTypeFloat32] secondaryTensor:a32 name:nil] secondaryTensor:dn name:nil];
    MPSGraphTensor *Mk = [g additionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:nm secondaryTensor:tk name:nil] name:nil];
    MPSGraphTensor *Ek = [g additionWithPrimaryTensor:Mk secondaryTensor:[g multiplicationWithPrimaryTensor:ecc secondaryTensor:[g sinWithTensor:Mk name:nil] name:nil] name:nil];
    for (int it = 0; it < 5; it++) {
        MPSGraphTensor *f = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:Ek secondaryTensor:[g multiplicationWithPrimaryTensor:ecc secondaryTensor:[g sinWithTensor:Ek name:nil] name:nil] name:nil] secondaryTensor:Mk name:nil];
        MPSGraphTensor *df = [g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:ecc secondaryTensor:[g cosWithTensor:Ek name:nil] name:nil] name:nil];
        Ek = [g subtractionWithPrimaryTensor:Ek secondaryTensor:[g divisionWithPrimaryTensor:f secondaryTensor:df name:nil] name:nil];
    }
    MPSGraphTensor *sE = [g sinWithTensor:Ek name:nil], *cE = [g cosWithTensor:Ek name:nil];
    MPSGraphTensor *nu = [g atan2WithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g squareRootWithTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g squareWithTensor:ecc name:nil] name:nil] name:nil] secondaryTensor:sE name:nil]
                                   secondaryTensor:[g subtractionWithPrimaryTensor:cE secondaryTensor:ecc name:nil] name:nil];
    MPSGraphTensor *pk = [g additionWithPrimaryTensor:nu secondaryTensor:om name:nil];
    MPSGraphTensor *p2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:pk name:nil];
    MPSGraphTensor *s2p = [g sinWithTensor:p2 name:nil], *c2p = [g cosWithTensor:p2 name:nil];
    MPSGraphTensor *uk = [g additionWithPrimaryTensor:pk secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cus secondaryTensor:s2p name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:cuc secondaryTensor:c2p name:nil] name:nil] name:nil];
    MPSGraphTensor *rk = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:A secondaryTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:ecc secondaryTensor:cE name:nil] name:nil] name:nil]
                                      secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:crs secondaryTensor:s2p name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:crc secondaryTensor:c2p name:nil] name:nil] name:nil];
    MPSGraphTensor *ik = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:i0 secondaryTensor:[g multiplicationWithPrimaryTensor:idot secondaryTensor:tk name:nil] name:nil]
                                      secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cis secondaryTensor:s2p name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:cic secondaryTensor:c2p name:nil] name:nil] name:nil];
    MPSGraphTensor *xp = [g multiplicationWithPrimaryTensor:rk secondaryTensor:[g cosWithTensor:uk name:nil] name:nil];
    MPSGraphTensor *yp = [g multiplicationWithPrimaryTensor:rk secondaryTensor:[g sinWithTensor:uk name:nil] name:nil];
    MPSGraphTensor *omk = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:om0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:omd secondaryTensor:c_oe name:nil] secondaryTensor:tk name:nil] name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:c_oe secondaryTensor:toe name:nil] name:nil];
    MPSGraphTensor *som = [g sinWithTensor:omk name:nil], *com = [g cosWithTensor:omk name:nil];
    MPSGraphTensor *si = [g sinWithTensor:ik name:nil], *ci = [g cosWithTensor:ik name:nil];
    MPSGraphTensor *ypci = [g multiplicationWithPrimaryTensor:yp secondaryTensor:ci name:nil];
    MPSGraphTensor *x0 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xp secondaryTensor:com name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ypci secondaryTensor:som name:nil] name:nil];
    MPSGraphTensor *y0 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xp secondaryTensor:som name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ypci secondaryTensor:com name:nil] name:nil];
    MPSGraphTensor *z0 = [g multiplicationWithPrimaryTensor:yp secondaryTensor:si name:nil];

    MPSGraphTensor *dtc = [g subtractionWithPrimaryTensor:tt_t secondaryTensor:toc name:nil];
    MPSGraphTensor *clk = [g subtractionWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:af0 secondaryTensor:[g multiplicationWithPrimaryTensor:af1 secondaryTensor:dtc name:nil] name:nil]
                     secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:af2 secondaryTensor:[g squareWithTensor:dtc name:nil] name:nil]
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:GNVS_F_REL dataType:MPSDataTypeFloat32] secondaryTensor:ecc name:nil]
                                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:sqa secondaryTensor:sE name:nil] name:nil] name:nil] name:nil]
                                          secondaryTensor:tgd name:nil];

    // Sagnac rotation
    MPSGraphTensor *dx0 = [g subtractionWithPrimaryTensor:x0 secondaryTensor:rxx name:nil];
    MPSGraphTensor *dy0 = [g subtractionWithPrimaryTensor:y0 secondaryTensor:rxy name:nil];
    MPSGraphTensor *dz0 = [g subtractionWithPrimaryTensor:z0 secondaryTensor:rxz name:nil];
    MPSGraphTensor *rng = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dx0 name:nil] secondaryTensor:[g squareWithTensor:dy0 name:nil] name:nil] secondaryTensor:[g squareWithTensor:dz0 name:nil] name:nil] name:nil];
    MPSGraphTensor *the = [g multiplicationWithPrimaryTensor:c_oe secondaryTensor:[g divisionWithPrimaryTensor:rng secondaryTensor:c_c name:nil] name:nil];
    MPSGraphTensor *ce = [g cosWithTensor:the name:nil], *se = [g sinWithTensor:the name:nil];
    MPSGraphTensor *sx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x0 secondaryTensor:ce name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:y0 secondaryTensor:se name:nil] name:nil];
    MPSGraphTensor *sy = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:y0 secondaryTensor:ce name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:x0 secondaryTensor:se name:nil] name:nil];
    MPSGraphTensor *sz = z0;

    // ENU + Klobuchar + Saastamoinen
    MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:sx secondaryTensor:rxx name:nil];
    MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:sy secondaryTensor:rxy name:nil];
    MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:sz secondaryTensor:rxz name:nil];
    MPSGraphTensor *ee = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:co secondaryTensor:dy name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:so secondaryTensor:dx name:nil] name:nil];
    MPSGraphTensor *en = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cl secondaryTensor:dz name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:sl secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:co secondaryTensor:dx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:so secondaryTensor:dy name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *eu = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cl secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:co secondaryTensor:dx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:so secondaryTensor:dy name:nil] name:nil] name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:sl secondaryTensor:dz name:nil] name:nil];
    MPSGraphTensor *el = [g atan2WithPrimaryTensor:eu secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g squareWithTensor:ee name:nil] secondaryTensor:[g squareWithTensor:en name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *az0 = [g atan2WithPrimaryTensor:ee secondaryTensor:en name:nil];
    MPSGraphTensor *az = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:az0 secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil]
                                  truePredicateTensor:[g additionWithPrimaryTensor:az0 secondaryTensor:c_2pi name:nil]
                                 falsePredicateTensor:az0 name:nil];

    MPSGraphTensor *esc = [g divisionWithPrimaryTensor:[g maximumWithPrimaryTensor:el secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:c_pi name:nil];
    MPSGraphTensor *psi = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:0.0137 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:esc secondaryTensor:[g constantWithScalar:0.11 dataType:MPSDataTypeFloat32] name:nil] name:nil] secondaryTensor:[g constantWithScalar:0.022 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *pi_i = [g clampWithTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:lat secondaryTensor:c_pi name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:psi secondaryTensor:[g cosWithTensor:az name:nil] name:nil] name:nil]
                               minValueTensor:[g constantWithScalar:-0.416 dataType:MPSDataTypeFloat32] maxValueTensor:[g constantWithScalar:0.416 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *li = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:lon secondaryTensor:c_pi name:nil]
                                      secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:psi secondaryTensor:[g sinWithTensor:az name:nil] name:nil]
                                                                   secondaryTensor:[g cosWithTensor:[g multiplicationWithPrimaryTensor:c_pi secondaryTensor:pi_i name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *pm = [g additionWithPrimaryTensor:pi_i secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.064 dataType:MPSDataTypeFloat32] secondaryTensor:[g cosWithTensor:[g multiplicationWithPrimaryTensor:c_pi secondaryTensor:[g subtractionWithPrimaryTensor:li secondaryTensor:[g constantWithScalar:1.617 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *tl_raw = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:43200.0 dataType:MPSDataTypeFloat32] secondaryTensor:li name:nil] secondaryTensor:tt_t name:nil];
    MPSGraphTensor *c_86400 = [g constantWithScalar:86400.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tl = [g subtractionWithPrimaryTensor:tl_raw secondaryTensor:[g multiplicationWithPrimaryTensor:[g floorWithTensor:[g divisionWithPrimaryTensor:tl_raw secondaryTensor:c_86400 name:nil] name:nil] secondaryTensor:c_86400 name:nil] name:nil];
    MPSGraphTensor *dm = [g subtractionWithPrimaryTensor:[g constantWithScalar:0.53 dataType:MPSDataTypeFloat32] secondaryTensor:esc name:nil];
    MPSGraphTensor *fio = [g additionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:16.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:dm name:nil] secondaryTensor:dm name:nil] name:nil] name:nil];
    MPSGraphTensor *per = [g maximumWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g constantWithScalar:1.1674e5 dataType:MPSDataTypeFloat32]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:3.2768e4 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-1.9661e5 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g constantWithScalar:-1.9661e5 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:72000.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *amp = [g maximumWithPrimaryTensor:
        [g additionWithPrimaryTensor:[g constantWithScalar:1.1176e-8 dataType:MPSDataTypeFloat32]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:2.2352e-8 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-5.9605e-8 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:pm secondaryTensor:[g constantWithScalar:-1.1921e-7 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil]
                                      secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *xph = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_2pi secondaryTensor:[g subtractionWithPrimaryTensor:tl secondaryTensor:[g constantWithScalar:50400.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] secondaryTensor:per name:nil];
    MPSGraphTensor *x2 = [g squareWithTensor:xph name:nil];
    MPSGraphTensor *poly = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c_1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:x2 name:nil] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(1.0 / 24.0) dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:x2 name:nil] name:nil] name:nil];
    MPSGraphTensor *tio = [g additionWithPrimaryTensor:[g constantWithScalar:5.0e-9 dataType:MPSDataTypeFloat32]
                                       secondaryTensor:[g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:[g absoluteWithTensor:xph name:nil] secondaryTensor:[g constantWithScalar:1.57 dataType:MPSDataTypeFloat32] name:nil]
                                                                truePredicateTensor:[g multiplicationWithPrimaryTensor:amp secondaryTensor:poly name:nil]
                                                               falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *iono = [g multiplicationWithPrimaryTensor:c_c secondaryTensor:[g multiplicationWithPrimaryTensor:fio secondaryTensor:tio name:nil] name:nil];
    MPSGraphTensor *elc = [g maximumWithPrimaryTensor:el secondaryTensor:[g constantWithScalar:(5.0 * GNVS_PI / 180.0) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *sel = [g sinWithTensor:elc name:nil];
    MPSGraphTensor *trop = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:1.001 dataType:MPSDataTypeFloat32] secondaryTensor:[g squareRootWithTensor:[g additionWithPrimaryTensor:[g constantWithScalar:0.002001 dataType:MPSDataTypeFloat32] secondaryTensor:[g squareWithTensor:sel name:nil] name:nil] name:nil] name:nil] secondaryTensor:zt name:nil];

    MPSGraphTensor *sat_out = [g stackTensors:@[sx, sy, sz] axis:2 name:nil];
    MPSGraphTensor *atm_out = [g stackTensors:@[iono, trop] axis:2 name:nil];
    MPSGraphTensor *ea_out = [g stackTensors:@[el, az] axis:2 name:nil];

    NSArray *feeds = @[ep_t, tt_t, rx_t];
    NSArray *ftypes = @[
        [[MPSGraphShapedType alloc] initWithShape:@[@(S), @24] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @(S)] dataType:MPSDataTypeFloat32],
        [[MPSGraphShapedType alloc] initWithShape:@[@(B), @3] dataType:MPSDataTypeFloat32],
    ];
    NSArray *targets = @[sat_out, clk, atm_out, ea_out];
    if (!gnvs_bundle_compile(&st->mps_b, g, feeds, ftypes, targets)) return 0;

    MPSGraphTensorData *td_ep = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[0] shape:@[@(S), @24] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tt = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[1] shape:@[@(B), @(S)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bin_b[2] shape:@[@(B), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[0] shape:@[@(B), @(S), @3] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ck = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[1] shape:@[@(B), @(S)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_at = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[2] shape:@[@(B), @(S), @2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ea = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->bout_b[3] shape:@[@(B), @(S), @2] dataType:MPSDataTypeFloat32];
    return gnvs_args_bind(&st->mps_a, &st->mps_b, @[td_ep, td_tt, td_rx],
                          @[td_sa, td_ck, td_at, td_ea]);
}

// ---------------------------------------------------------------------------
// Case 4 Baseline: Zero-Malloc 10-Core GCD Weighted Huber IRLS PVT + DOP
// ---------------------------------------------------------------------------

static int gnvs_chol4_solve(const double N[10], const double g[4], double L[10],
                            double x[4])
{
    static const int off[4] = {0, 1, 3, 6};
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j <= i; j++) {
            double s = N[off[i] + j];
            for (int k = 0; k < j; k++) s -= L[off[i] + k] * L[off[j] + k];
            if (i == j) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                L[off[i] + i] = sqrt(s);
            } else {
                L[off[i] + j] = s / L[off[j] + j];
            }
        }
    }
    double y[4];
    for (int i = 0; i < 4; i++) {
        double s = g[i];
        for (int k = 0; k < i; k++) s -= L[off[i] + k] * y[k];
        y[i] = s / L[off[i] + i];
    }
    for (int i = 3; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < 4; k++) s -= L[off[k] + i] * x[k];
        x[i] = s / L[off[i] + i];
    }
    return 1;
}

static bm_status gnvs_pvt_run_gcd(gnvs_state *st)
{
    const bm_gnss_pvt_params *p = &st->pvt_p;
    const uint32_t B = p->batch, S = p->n_sat;
    const uint32_t max_it = p->max_iters > 0u ? p->max_iters : 20u;
    const double hk = p->huber_k > 0.0f ? (double)p->huber_k : 10.0;
    const double tol = p->tol > 0.0f ? (double)p->tol : 1e-5;
    const float *sat_all = (const float *)st->bin_b[0].contents;
    const float *pr_all = (const float *)st->bin_b[1].contents;
    const float *w_all = (const float *)st->bin_b[2].contents;
    const float *sv_all = (const float *)st->bin_b[3].contents;
    const float *rr_all = (const float *)st->bin_b[4].contents;
    const float *ini_all = (const float *)st->bin_b[5].contents;
    float *pos_out = (float *)st->bout_b[0].contents;
    float *geo_out = (float *)st->bout_b[1].contents;
    float *dop_out = (float *)st->bout_b[2].contents;
    float *vel_out = (float *)st->bout_b[3].contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GNVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GNVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            size_t bs0 = (size_t)b * S;
            const float *sat = sat_all + bs0 * 3u;
            const float *pr = pr_all + bs0;
            const float *w_in = w_all + bs0;
            const float *sv = sv_all + bs0 * 3u;
            const float *rr = rr_all + bs0;
            double rx = ini_all[b * 4u + 0u], ry = ini_all[b * 4u + 1u];
            double rz = ini_all[b * 4u + 2u], rb = ini_all[b * 4u + 3u];
            double L[10], step[4];
            for (uint32_t it = 0u; it < max_it; it++) {
                double N[10] = {0}, g[4] = {0};
                for (uint32_t s = 0u; s < S; s++) {
                    double vx = (double)sat[s * 3u + 0u] - rx;
                    double vy = (double)sat[s * 3u + 1u] - ry;
                    double vz = (double)sat[s * 3u + 2u] - rz;
                    double rng = sqrt(vx * vx + vy * vy + vz * vz);
                    double u0 = -vx / rng, u1 = -vy / rng, u2 = -vz / rng;
                    double r = (double)pr[s] - (rng + rb);
                    double wr = 1.0, ar = fabs(r);
                    if (ar > hk) wr = hk / ar;
                    double w = (double)w_in[s] * wr;
                    N[0] += w * u0 * u0; N[1] += w * u1 * u0; N[2] += w * u1 * u1;
                    N[3] += w * u2 * u0; N[4] += w * u2 * u1; N[5] += w * u2 * u2;
                    N[6] += w * u0; N[7] += w * u1; N[8] += w * u2; N[9] += w;
                    g[0] += w * u0 * r; g[1] += w * u1 * r; g[2] += w * u2 * r; g[3] += w * r;
                }
                if (!gnvs_chol4_solve(N, g, L, step)) break;
                rx += step[0]; ry += step[1]; rz += step[2]; rb += step[3];
                if (sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2] + step[3] * step[3]) <= tol) {
                    break;
                }
            }
            // Final factor, velocity & DOP
            double Nf[10] = {0}, gv[4] = {0};
            for (uint32_t s = 0u; s < S; s++) {
                double vx = (double)sat[s * 3u + 0u] - rx;
                double vy = (double)sat[s * 3u + 1u] - ry;
                double vz = (double)sat[s * 3u + 2u] - rz;
                double rng = sqrt(vx * vx + vy * vy + vz * vz);
                double u0 = -vx / rng, u1 = -vy / rng, u2 = -vz / rng;
                double r = (double)pr[s] - (rng + rb);
                double wr = 1.0, ar = fabs(r);
                if (ar > hk) wr = hk / ar;
                double w = (double)w_in[s] * wr;
                Nf[0] += w * u0 * u0; Nf[1] += w * u1 * u0; Nf[2] += w * u1 * u1;
                Nf[3] += w * u2 * u0; Nf[4] += w * u2 * u1; Nf[5] += w * u2 * u2;
                Nf[6] += w * u0; Nf[7] += w * u1; Nf[8] += w * u2; Nf[9] += w;
                double yv = (double)rr[s] + u0 * sv[s * 3u + 0u] + u1 * sv[s * 3u + 1u] + u2 * sv[s * 3u + 2u];
                gv[0] += w * u0 * yv; gv[1] += w * u1 * yv; gv[2] += w * u2 * yv; gv[3] += w * yv;
            }
            double vsol[4] = {0};
            gnvs_chol4_solve(Nf, gv, L, vsol);
            pos_out[b * 4u + 0u] = (float)rx; pos_out[b * 4u + 1u] = (float)ry;
            pos_out[b * 4u + 2u] = (float)rz; pos_out[b * 4u + 3u] = (float)rb;
            vel_out[b * 4u + 0u] = (float)vsol[0]; vel_out[b * 4u + 1u] = (float)vsol[1];
            vel_out[b * 4u + 2u] = (float)vsol[2]; vel_out[b * 4u + 3u] = (float)vsol[3];
            double lat = 0.0, lon = 0.0, h = 0.0;
            gnvs_ecef_to_geodetic(rx, ry, rz, &lat, &lon, &h);
            geo_out[b * 3u + 0u] = (float)lat; geo_out[b * 3u + 1u] = (float)lon; geo_out[b * 3u + 2u] = (float)h;
            double Q[16];
            for (int col = 0; col < 4; col++) {
                double ec[4] = {0}, xc[4] = {0};
                ec[col] = 1.0;
                double y[4];
                static const int off[4] = {0, 1, 3, 6};
                for (int i = 0; i < 4; i++) {
                    double s = ec[i];
                    for (int k = 0; k < i; k++) s -= L[off[i] + k] * y[k];
                    y[i] = s / L[off[i] + i];
                }
                for (int i = 3; i >= 0; i--) {
                    double s = y[i];
                    for (int k = i + 1; k < 4; k++) s -= L[off[k] + i] * xc[k];
                    xc[i] = s / L[off[i] + i];
                }
                for (int r = 0; r < 4; r++) Q[r * 4 + col] = xc[r];
            }
            double pd2 = Q[0] + Q[5] + Q[10]; if (pd2 < 0.0) pd2 = 0.0;
            double td2 = Q[15]; if (td2 < 0.0) td2 = 0.0;
            double R[9]; gnvs_enu_rot(lat, lon, R);
            double qe[3] = {0};
            for (int r = 0; r < 3; r++) {
                double acc = 0.0;
                for (int c1 = 0; c1 < 3; c1++) {
                    double t = 0.0;
                    for (int c2 = 0; c2 < 3; c2++) t += Q[c1 * 4 + c2] * R[r * 3 + c2];
                    acc += R[r * 3 + c1] * t;
                }
                qe[r] = acc > 0.0 ? acc : 0.0;
            }
            dop_out[b * 5u + 0u] = (float)sqrt(pd2 + td2);
            dop_out[b * 5u + 1u] = (float)sqrt(pd2);
            dop_out[b * 5u + 2u] = (float)sqrt(qe[0] + qe[1]);
            dop_out[b * 5u + 3u] = (float)sqrt(qe[2]);
            dop_out[b * 5u + 4u] = (float)sqrt(td2);
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baseline: Zero-Malloc 10-Core GCD Exact LAMBDA (LDL^T + Z + SE)
// ---------------------------------------------------------------------------

static int gnvs_lambda_solve_one(const double *a_flt, const double *q_in,
                                 uint32_t n, uint32_t max_nodes,
                                 int32_t *a_best, int32_t *a_sec,
                                 double *d1_out, double *d2_out)
{
    double A[32 * 32], L[32 * 32], D[32];
    int64_t Z[32 * 32], U[32 * 32];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            A[i * n + j] = 0.5 * (q_in[i * n + j] + q_in[j * n + i]);
            L[i * n + j] = (i == j) ? 1.0 : 0.0;
            Z[i * n + j] = (i == j) ? 1 : 0;
            U[i * n + j] = (i == j) ? 1 : 0;
        }
    }
    for (int k = (int)n - 1; k >= 0; k--) {
        double dk = A[(uint32_t)k * n + (uint32_t)k];
        if (!(dk > 1e-18) || !isfinite(dk)) return 0;
        D[k] = dk;
        for (int j = 0; j < k; j++) L[(uint32_t)k * n + (uint32_t)j] = A[(uint32_t)k * n + (uint32_t)j] / dk;
        for (int i = 0; i < k; i++) {
            double aki = A[(uint32_t)k * n + (uint32_t)i];
            for (int j = 0; j <= i; j++) {
                A[(uint32_t)i * n + (uint32_t)j] -= aki * L[(uint32_t)k * n + (uint32_t)j];
            }
        }
    }
    int k = (int)n - 2, k1 = (int)n - 2;
    uint32_t swaps = 0u, max_sw = 200u * n * n;
    while (k >= 0 && swaps < max_sw) {
        if (k <= k1) {
            for (int i = k + 1; i < (int)n; i++) {
                double muf = rint(L[(uint32_t)i * n + (uint32_t)k]);
                if (muf != 0.0) {
                    int64_t mu = (int64_t)muf;
                    for (int r = i; r < (int)n; r++) L[(uint32_t)r * n + (uint32_t)k] -= muf * L[(uint32_t)r * n + (uint32_t)i];
                    for (uint32_t r = 0u; r < n; r++) {
                        Z[r * n + (uint32_t)k] -= mu * Z[r * n + (uint32_t)i];
                        U[r * n + (uint32_t)i] += mu * U[r * n + (uint32_t)k];
                    }
                }
            }
        }
        double eta = L[(uint32_t)(k + 1) * n + (uint32_t)k];
        double del = D[k] + eta * eta * D[k + 1];
        if (del < 0.999999 * D[k + 1]) {
            swaps++;
            double lam = D[k + 1] / del;
            double en = eta * lam;
            D[k] = D[k] * lam;
            D[k + 1] = del;
            L[(uint32_t)(k + 1) * n + (uint32_t)k] = en;
            for (int j = 0; j < k; j++) {
                double lk = L[(uint32_t)k * n + (uint32_t)j];
                double lk1 = L[(uint32_t)(k + 1) * n + (uint32_t)j];
                double nlk = lk1 - eta * lk;
                L[(uint32_t)k * n + (uint32_t)j] = nlk;
                L[(uint32_t)(k + 1) * n + (uint32_t)j] = lk + en * nlk;
            }
            for (int r = k + 2; r < (int)n; r++) {
                double t = L[(uint32_t)r * n + (uint32_t)k];
                L[(uint32_t)r * n + (uint32_t)k] = L[(uint32_t)r * n + (uint32_t)(k + 1)];
                L[(uint32_t)r * n + (uint32_t)(k + 1)] = t;
            }
            for (uint32_t r = 0u; r < n; r++) {
                int64_t tz = Z[r * n + (uint32_t)k]; Z[r * n + (uint32_t)k] = Z[r * n + (uint32_t)(k + 1)]; Z[r * n + (uint32_t)(k + 1)] = tz;
                int64_t tu = U[r * n + (uint32_t)k]; U[r * n + (uint32_t)k] = U[r * n + (uint32_t)(k + 1)]; U[r * n + (uint32_t)(k + 1)] = tu;
            }
            k1 = k;
            if (k < (int)n - 2) k++;
        } else {
            k--;
        }
    }
    double z_hat[32], dist[32], zb[32], zc[32], step[32], bz0[32] = {0}, bz1[32] = {0};
    for (uint32_t j = 0u; j < n; j++) {
        double s = 0.0;
        for (uint32_t i = 0u; i < n; i++) s += (double)Z[i * n + j] * a_flt[i];
        z_hat[j] = s;
    }
    double bd0 = INFINITY, bd1 = INFINITY;
    int lev = (int)n - 1;
    dist[lev] = 0.0; zb[lev] = z_hat[lev];
    zc[lev] = rint(zb[lev]);
    step[lev] = (zb[lev] >= zc[lev]) ? 1.0 : -1.0;
    uint32_t nodes = 0u, found = 0u;
    while (nodes < max_nodes) {
        nodes++;
        double y = zc[lev] - zb[lev];
        double nd = dist[lev] + (y * y) / D[lev];
        if (nd < bd1) {
            if (lev != 0) {
                lev--;
                dist[lev] = nd;
                double s = z_hat[lev];
                for (int j = lev + 1; j < (int)n; j++) s += L[(uint32_t)j * n + (uint32_t)lev] * (zc[j] - zb[j]);
                zb[lev] = s;
                zc[lev] = rint(s);
                step[lev] = (s >= zc[lev]) ? 1.0 : -1.0;
            } else {
                if (nd < bd0) {
                    bd1 = bd0; memcpy(bz1, bz0, n * sizeof(double));
                    bd0 = nd; memcpy(bz0, zc, n * sizeof(double));
                } else {
                    bd1 = nd; memcpy(bz1, zc, n * sizeof(double));
                }
                if (found < 2u) found++;
                zc[0] += step[0];
                step[0] = -step[0] - (step[0] > 0.0 ? 1.0 : -1.0);
            }
        } else {
            if (lev == (int)n - 1) break;
            lev++;
            zc[lev] += step[lev];
            step[lev] = -step[lev] - (step[lev] > 0.0 ? 1.0 : -1.0);
        }
    }
    if (found < 2u) return 0;
    for (uint32_t i = 0u; i < n; i++) {
        int64_t a1 = 0, a2 = 0;
        for (uint32_t j = 0u; j < n; j++) {
            a1 += U[i * n + j] * (int64_t)llround(bz0[j]);
            a2 += U[i * n + j] * (int64_t)llround(bz1[j]);
        }
        a_best[i] = (int32_t)a1;
        if (a_sec != NULL) a_sec[i] = (int32_t)a2;
    }
    *d1_out = bd0; *d2_out = bd1;
    return 1;
}

static bm_status gnvs_lam_run_gcd(gnvs_state *st)
{
    const uint32_t B = st->lam_p.batch, n = st->lam_p.n_amb;
    const uint32_t mn = st->lam_p.max_nodes > 0u ? st->lam_p.max_nodes : 200000u;
    const float *af_all = (const float *)st->bin_b[0].contents;
    const float *qa_all = (const float *)st->bin_b[1].contents;
    int32_t *ab_out = (int32_t *)st->bout_b[0].contents;
    int32_t *as_out = (int32_t *)st->bout_b[1].contents;
    float *d_out = (float *)st->bout_b[2].contents;
    float *r_out = (float *)st->bout_b[3].contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GNVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GNVS_CPU_THREADS);
        double af[32], qa[32 * 32];
        for (uint32_t b = b0; b < b1; b++) {
            for (uint32_t i = 0u; i < n; i++) af[i] = (double)af_all[(size_t)b * n + i];
            for (uint32_t i = 0u; i < n * n; i++) qa[i] = (double)qa_all[(size_t)b * n * n + i];
            double d1 = 0.0, d2 = 0.0;
            gnvs_lambda_solve_one(af, qa, n, mn, ab_out + (size_t)b * n,
                                  as_out + (size_t)b * n, &d1, &d2);
            d_out[b * 2u + 0u] = (float)d1;
            d_out[b * 2u + 1u] = (float)d2;
            r_out[b] = (d1 > 0.0) ? (float)(d2 / d1) : 1.0e30f;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: Double-Difference RTK + RAIM ($NEWLAPACK & 10-Core GCD)
// ---------------------------------------------------------------------------

static double gnvs_default_chi2_thresh(uint32_t dof)
{
    const double d = (double)(dof > 0u ? dof : 1u);
    const double z = 4.264890793922825; // Phi^{-1}(1 - 1e-5)
    double t = 1.0 - 2.0 / (9.0 * d) + z * sqrt(2.0 / (9.0 * d));
    return d * t * t * t;
}

static void gnvs_inv3(const double M[9], double Minv[9])
{
    double L3[9] = {0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j <= i; j++) {
            double s = M[i * 3 + j];
            for (int k = 0; k < j; k++) s -= L3[i * 3 + k] * L3[j * 3 + k];
            L3[i * 3 + j] = (i == j) ? sqrt(s) : (s / L3[j * 3 + j]);
        }
    }
    for (int col = 0; col < 3; col++) {
        double y[3], x[3];
        for (int i = 0; i < 3; i++) {
            double s = (i == col) ? 1.0 : 0.0;
            for (int k = 0; k < i; k++) s -= L3[i * 3 + k] * y[k];
            y[i] = s / L3[i * 3 + i];
        }
        for (int i = 2; i >= 0; i--) {
            double s = y[i];
            for (int k = i + 1; k < 3; k++) s -= L3[k * 3 + i] * x[k];
            x[i] = s / L3[i * 3 + i];
        }
        for (int i = 0; i < 3; i++) Minv[i * 3 + col] = x[i];
    }
}

static bm_status gnvs_rtk_run_cpu(gnvs_state *st, int use_lapack)
{
    const bm_gnss_rtk_params *p = &st->rtk_p;
    const uint32_t B = p->batch, S = p->n_sat, m = S - 1u, E = p->n_epochs;
    const double lam = p->wavelength_m > 0.0f ? (double)p->wavelength_m : GNVS_L1_LAM;
    const double sig_p = p->sigma_code > 0.0f ? (double)p->sigma_code : 0.30;
    const double sig_ph = p->sigma_phase > 0.0f ? (double)p->sigma_phase : 0.003;
    const double wp_s = 1.0 / (sig_p * sig_p);
    const double wph_s = 1.0 / (sig_ph * sig_ph);
    const double pbias = p->pbias > 0.0f ? (double)p->pbias : 5.33;
    const double chi2_th = p->chi2_thresh > 0.0f ? (double)p->chi2_thresh
                                                 : gnvs_default_chi2_thresh(m - 3u);
    const float *los_all = (const float *)st->bin_b[0].contents;
    const float *ddp_all = (const float *)st->bin_b[1].contents;
    const float *ddph_all = (const float *)st->bin_b[2].contents;
    const float *base_all = (const float *)st->bin_b[3].contents;
    float *bf_out = (float *)st->bout_b[0].contents;
    float *bx_out = (float *)st->bout_b[1].contents;
    float *qa_out = (float *)st->bout_b[2].contents;
    float *rm_out = (float *)st->bout_b[3].contents;
    uint32_t *fi_out = (uint32_t *)st->bout_b[4].contents;

    dispatch_queue_t dq = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(GNVS_CPU_THREADS, dq, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GNVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GNVS_CPU_THREADS);
        double *scr = st->rtk_thr + tid * 4096u;
        const uint32_t dim = 3u + m;
        for (uint32_t b = b0; b < b1; b++) {
            double Wdd[31 * 31];
            double inv_ws = 1.0 / (double)S;
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < m; j++) {
                    Wdd[i * m + j] = ((i == j) ? 1.0 : 0.0) - inv_ws;
                }
            }
            double Nbb[9] = {0}, Nba[3 * 31] = {0}, Nbb_c[9] = {0};
            double gb[3] = {0}, ga[31] = {0}, gb_c[3] = {0};
            double H0[31 * 3] = {0}, yp0[31] = {0};
            for (uint32_t ep = 0u; ep < E; ep++) {
                const float *los = los_all + ((size_t)b * E + ep) * S * 3u;
                double e0x = los[0], e0y = los[1], e0z = los[2];
                double n0 = sqrt(e0x * e0x + e0y * e0y + e0z * e0z);
                e0x /= n0; e0y /= n0; e0z /= n0;
                double H[31 * 3], yp[31], yph[31];
                const float *cp = ddp_all + ((size_t)b * E + ep) * m;
                const float *cph = ddph_all + ((size_t)b * E + ep) * m;
                for (uint32_t k = 0u; k < m; k++) {
                    double ex = los[(k + 1u) * 3u + 0u];
                    double ey = los[(k + 1u) * 3u + 1u];
                    double ez = los[(k + 1u) * 3u + 2u];
                    double nk = sqrt(ex * ex + ey * ey + ez * ez);
                    H[k * 3u + 0u] = e0x - ex / nk;
                    H[k * 3u + 1u] = e0y - ey / nk;
                    H[k * 3u + 2u] = e0z - ez / nk;
                    yp[k] = (double)cp[k]; yph[k] = (double)cph[k];
                    if (ep == 0u) {
                        H0[k * 3u + 0u] = H[k * 3u + 0u];
                        H0[k * 3u + 1u] = H[k * 3u + 1u];
                        H0[k * 3u + 2u] = H[k * 3u + 2u];
                        yp0[k] = yp[k];
                    }
                }
                double sh0 = 0.0, sh1 = 0.0, sh2 = 0.0, syp = 0.0, syph = 0.0;
                for (uint32_t k = 0u; k < m; k++) {
                    sh0 += H[k * 3u + 0u]; sh1 += H[k * 3u + 1u]; sh2 += H[k * 3u + 2u];
                    syp += yp[k]; syph += yph[k];
                }
                sh0 *= inv_ws; sh1 *= inv_ws; sh2 *= inv_ws; syp *= inv_ws; syph *= inv_ws;
                for (uint32_t k = 0u; k < m; k++) {
                    double wh0 = H[k * 3u + 0u] - sh0;
                    double wh1 = H[k * 3u + 1u] - sh1;
                    double wh2 = H[k * 3u + 2u] - sh2;
                    double wyp = yp[k] - syp, wyph = yph[k] - syph;
                    double wsum = wp_s + wph_s;
                    Nbb[0] += wsum * H[k * 3u + 0u] * wh0;
                    Nbb[1] += wsum * H[k * 3u + 0u] * wh1;
                    Nbb[2] += wsum * H[k * 3u + 0u] * wh2;
                    Nbb[4] += wsum * H[k * 3u + 1u] * wh1;
                    Nbb[5] += wsum * H[k * 3u + 1u] * wh2;
                    Nbb[8] += wsum * H[k * 3u + 2u] * wh2;
                    double rb = wp_s * wyp + wph_s * wyph;
                    gb[0] += H[k * 3u + 0u] * rb;
                    gb[1] += H[k * 3u + 1u] * rb;
                    gb[2] += H[k * 3u + 2u] * rb;
                    Nba[0 * m + k] += lam * wph_s * wh0;
                    Nba[1 * m + k] += lam * wph_s * wh1;
                    Nba[2 * m + k] += lam * wph_s * wh2;
                    ga[k] += lam * wph_s * wyph;
                    if (ep == 0u) {
                        Nbb_c[0] += wp_s * H[k * 3u + 0u] * wh0;
                        Nbb_c[1] += wp_s * H[k * 3u + 0u] * wh1;
                        Nbb_c[2] += wp_s * H[k * 3u + 0u] * wh2;
                        Nbb_c[4] += wp_s * H[k * 3u + 1u] * wh1;
                        Nbb_c[5] += wp_s * H[k * 3u + 1u] * wh2;
                        Nbb_c[8] += wp_s * H[k * 3u + 2u] * wh2;
                        gb_c[0] += wp_s * H[k * 3u + 0u] * wyp;
                        gb_c[1] += wp_s * H[k * 3u + 1u] * wyp;
                        gb_c[2] += wp_s * H[k * 3u + 2u] * wyp;
                    }
                }
            }
            Nbb[3] = Nbb[1]; Nbb[6] = Nbb[2]; Nbb[7] = Nbb[5];
            Nbb_c[3] = Nbb_c[1]; Nbb_c[6] = Nbb_c[2]; Nbb_c[7] = Nbb_c[5];

            double b_hat[3], a_hat[31], Q_a[31 * 31], Mba[3 * 31], P_code[9];
            if (use_lapack) {
                // Full (3+m)x(3+m) normal equations via Accelerate $NEWLAPACK dpotrf_/dpotrs_/dpotri_
                double *Nfull = scr;
                double *rhs = scr + dim * dim;
                memset(Nfull, 0, dim * dim * sizeof(double));
                for (uint32_t r = 0u; r < 3u; r++) {
                    rhs[r] = gb[r];
                    for (uint32_t c = 0u; c < 3u; c++) Nfull[c * dim + r] = Nbb[r * 3u + c];
                    for (uint32_t c = 0u; c < m; c++) {
                        Nfull[(3u + c) * dim + r] = Nba[r * m + c];
                        Nfull[r * dim + (3u + c)] = Nba[r * m + c];
                    }
                }
                double c_aa = (double)E * lam * lam * wph_s;
                for (uint32_t r = 0u; r < m; r++) {
                    rhs[3u + r] = ga[r];
                    for (uint32_t c = 0u; c < m; c++) {
                        Nfull[(3u + c) * dim + (3u + r)] = c_aa * Wdd[r * m + c];
                    }
                }
                __LAPACK_int n_l = (__LAPACK_int)dim, nrhs = 1, info = 0;
                char uplo = 'L';
                dpotrf_(&uplo, &n_l, Nfull, &n_l, &info);
                dpotrs_(&uplo, &n_l, &nrhs, Nfull, &n_l, rhs, &n_l, &info);
                dpotri_(&uplo, &n_l, Nfull, &n_l, &info);
                for (uint32_t r = 0u; r < 3u; r++) b_hat[r] = rhs[r];
                for (uint32_t r = 0u; r < m; r++) a_hat[r] = rhs[3u + r];
                for (uint32_t r = 0u; r < m; r++) {
                    for (uint32_t c = 0u; c <= r; c++) {
                        double qv = Nfull[(3u + c) * dim + (3u + r)];
                        Q_a[r * m + c] = qv; Q_a[c * m + r] = qv;
                    }
                }
                // Solve Nbb * Mba = Nba for fixed update via dpotrf_/dpotrs_
                double nb_f[9];
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) nb_f[c * 3 + r] = Nbb[r * 3 + c];
                double mba_col[3 * 31];
                for (uint32_t r = 0u; r < 3u; r++) for (uint32_t c = 0u; c < m; c++) mba_col[c * 3u + r] = Nba[r * m + c];
                __LAPACK_int n3 = 3, nm = (__LAPACK_int)m;
                dpotrf_(&uplo, &n3, nb_f, &n3, &info);
                dpotrs_(&uplo, &n3, &nm, nb_f, &n3, mba_col, &n3, &info);
                for (uint32_t r = 0u; r < 3u; r++) for (uint32_t c = 0u; c < m; c++) Mba[r * m + c] = mba_col[c * 3u + r];
                // P_code = Nbb_c^{-1}
                double nc_f[9];
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) nc_f[c * 3 + r] = Nbb_c[r * 3 + c];
                dpotrf_(&uplo, &n3, nc_f, &n3, &info);
                dpotri_(&uplo, &n3, nc_f, &n3, &info);
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c <= r; c++) {
                        P_code[r * 3 + c] = nc_f[c * 3 + r];
                        P_code[c * 3 + r] = nc_f[c * 3 + r];
                    }
                }
            } else {
                // Direct Schur complement + Cholesky in pure C (zero malloc)
                double Nbb_inv[9];
                gnvs_inv3(Nbb, Nbb_inv);
                gnvs_inv3(Nbb_c, P_code);
                double b0_v[3];
                for (int r = 0; r < 3; r++) b0_v[r] = Nbb_inv[r * 3 + 0] * gb[0] + Nbb_inv[r * 3 + 1] * gb[1] + Nbb_inv[r * 3 + 2] * gb[2];
                for (uint32_t c = 0u; c < m; c++) {
                    for (int r = 0; r < 3; r++) {
                        Mba[r * m + c] = Nbb_inv[r * 3 + 0] * Nba[0 * m + c] +
                                         Nbb_inv[r * 3 + 1] * Nba[1 * m + c] +
                                         Nbb_inv[r * 3 + 2] * Nba[2 * m + c];
                    }
                }
                double Saa[31 * 31], rhs_a[31];
                double c_aa = (double)E * lam * lam * wph_s;
                for (uint32_t r = 0u; r < m; r++) {
                    rhs_a[r] = ga[r] - (Nba[0 * m + r] * b0_v[0] + Nba[1 * m + r] * b0_v[1] + Nba[2 * m + r] * b0_v[2]);
                    for (uint32_t c = 0u; c <= r; c++) {
                        double t = Nba[0 * m + r] * Mba[0 * m + c] + Nba[1 * m + r] * Mba[1 * m + c] + Nba[2 * m + r] * Mba[2 * m + c];
                        Saa[r * m + c] = c_aa * Wdd[r * m + c] - t;
                        Saa[c * m + r] = Saa[r * m + c];
                    }
                }
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j <= i; j++) {
                        double s = Saa[i * m + j];
                        for (uint32_t k = 0u; k < j; k++) s -= Saa[i * m + k] * Saa[j * m + k];
                        Saa[i * m + j] = (i == j) ? sqrt(s) : (s / Saa[j * m + j]);
                    }
                }
                double ya[31];
                for (uint32_t i = 0u; i < m; i++) {
                    double s = rhs_a[i];
                    for (uint32_t k = 0u; k < i; k++) s -= Saa[i * m + k] * ya[k];
                    ya[i] = s / Saa[i * m + i];
                }
                for (int i = (int)m - 1; i >= 0; i--) {
                    double s = ya[i];
                    for (uint32_t k = (uint32_t)i + 1u; k < m; k++) s -= Saa[k * m + (uint32_t)i] * a_hat[k];
                    a_hat[i] = s / Saa[(uint32_t)i * m + (uint32_t)i];
                }
                for (uint32_t col = 0u; col < m; col++) {
                    double yc[31], xc[31];
                    for (uint32_t i = 0u; i < m; i++) {
                        double s = (i == col) ? 1.0 : 0.0;
                        for (uint32_t k = 0u; k < i; k++) s -= Saa[i * m + k] * yc[k];
                        yc[i] = s / Saa[i * m + i];
                    }
                    for (int i = (int)m - 1; i >= 0; i--) {
                        double s = yc[i];
                        for (uint32_t k = (uint32_t)i + 1u; k < m; k++) s -= Saa[k * m + (uint32_t)i] * xc[k];
                        xc[i] = s / Saa[(uint32_t)i * m + (uint32_t)i];
                    }
                    for (uint32_t i = 0u; i < m; i++) Q_a[i * m + col] = xc[i];
                }
                for (int r = 0; r < 3; r++) {
                    double s = b0_v[r];
                    for (uint32_t c = 0u; c < m; c++) s -= Mba[r * m + c] * a_hat[c];
                    b_hat[r] = s;
                }
            }
            // Internal exact LAMBDA fixing + fixed baseline update
            int32_t afix[31];
            double d1 = 0.0, d2 = 0.0;
            gnvs_lambda_solve_one(a_hat, Q_a, m, 200000u, afix, NULL, &d1, &d2);
            double b_fix[3];
            for (int r = 0; r < 3; r++) {
                double s = b_hat[r];
                for (uint32_t c = 0u; c < m; c++) s += Mba[r * m + c] * (a_hat[c] - (double)afix[c]);
                b_fix[r] = s;
            }
            for (int r = 0; r < 3; r++) {
                bf_out[b * 3u + r] = (float)b_hat[r];
                bx_out[b * 3u + r] = (float)b_fix[r];
            }
            for (uint32_t k = 0u; k < m * m; k++) qa_out[(size_t)b * m * m + k] = (float)Q_a[k];

            // RAIM on epoch-0 code
            double bp[3];
            for (int r = 0; r < 3; r++) bp[r] = P_code[r * 3 + 0] * gb_c[0] + P_code[r * 3 + 1] * gb_c[1] + P_code[r * 3 + 2] * gb_c[2];
            double vres[31], sv = 0.0, sh0 = 0.0, sh1 = 0.0, sh2 = 0.0;
            for (uint32_t k = 0u; k < m; k++) {
                vres[k] = yp0[k] - (H0[k * 3u + 0u] * bp[0] + H0[k * 3u + 1u] * bp[1] + H0[k * 3u + 2u] * bp[2]);
                sv += vres[k]; sh0 += H0[k * 3u + 0u]; sh1 += H0[k * 3u + 1u]; sh2 += H0[k * 3u + 2u];
            }
            sv *= inv_ws; sh0 *= inv_ws; sh1 *= inv_ws; sh2 *= inv_ws;
            double R[9];
            double lat = 0.0, lon = 0.0, h = 0.0;
            gnvs_ecef_to_geodetic(base_all[b * 3u + 0u], base_all[b * 3u + 1u], base_all[b * 3u + 2u], &lat, &lon, &h);
            gnvs_enu_rot(lat, lon, R);
            double chi2 = 0.0, max_w = 0.0, max_hs = 0.0, max_vs = 0.0;
            uint32_t max_wi = 0u;
            for (uint32_t k = 0u; k < m; k++) {
                double wvk = wp_s * (vres[k] - sv);
                chi2 += vres[k] * wvk;
                double a0 = wp_s * (H0[k * 3u + 0u] - sh0);
                double a1 = wp_s * (H0[k * 3u + 1u] - sh1);
                double a2 = wp_s * (H0[k * 3u + 2u] - sh2);
                double Kk[3];
                for (int r = 0; r < 3; r++) Kk[r] = P_code[r * 3 + 0] * a0 + P_code[r * 3 + 1] * a1 + P_code[r * 3 + 2] * a2;
                double wp_kk = wp_s * (1.0 - inv_ws);
                double mkk = wp_kk - (a0 * Kk[0] + a1 * Kk[1] + a2 * Kk[2]);
                double wk = 0.0;
                if (mkk > 1e-12 * wp_kk) {
                    double sm = sqrt(mkk);
                    wk = fabs(wvk) / sm;
                    double ke = R[0] * Kk[0] + R[1] * Kk[1] + R[2] * Kk[2];
                    double kn = R[3] * Kk[0] + R[4] * Kk[1] + R[5] * Kk[2];
                    double ku = R[6] * Kk[0] + R[7] * Kk[1] + R[8] * Kk[2];
                    double hs = hypot(ke, kn) / sm, vs = fabs(ku) / sm;
                    if (hs > max_hs) max_hs = hs;
                    if (vs > max_vs) max_vs = vs;
                }
                if (wk > max_w) { max_w = wk; max_wi = k; }
            }
            if (chi2 < 0.0) chi2 = 0.0;
            rm_out[b * 4u + 0u] = (float)chi2;
            rm_out[b * 4u + 1u] = (float)max_w;
            rm_out[b * 4u + 2u] = (float)(max_hs * pbias);
            rm_out[b * 4u + 3u] = (float)(max_vs * pbias);
            fi_out[b] = (chi2 > chi2_th) ? max_wi : BM_GNSS_NO_FAULT;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Unified Dispatchers & Timed Sampler
// ---------------------------------------------------------------------------

static bm_status gnvs_run_ours(gnvs_state *st)
{
    switch (st->kind) {
    case GNVS_ACQUIRE:
        return bm_gpu_gnss_acquire_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_buf(st->out_b[0]), gnvs_buf(st->out_b[1]),
            gnvs_buf(st->out_b[2]), gnvs_buf(st->out_b[3]),
            gnvs_buf(st->out_b[4]), &st->acq_p, NULL);
    case GNVS_TRACK:
        return bm_gpu_gnss_track_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_buf(st->in_b[2]), gnvs_buf(st->out_b[0]),
            gnvs_buf(st->out_b[1]), gnvs_buf(st->out_b[2]), &st->trk_p, NULL);
    case GNVS_EPHEM:
        return bm_gpu_gnss_ephem_atmos_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_buf(st->in_b[2]), gnvs_null_buf(), gnvs_null_buf(),
            gnvs_null_buf(), gnvs_buf(st->out_b[0]), gnvs_buf(st->out_b[1]),
            gnvs_buf(st->out_b[2]), gnvs_buf(st->out_b[3]), &st->eph_p, NULL);
    case GNVS_PVT:
        return bm_gpu_gnss_pvt_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_null_buf(), gnvs_buf(st->in_b[2]), gnvs_buf(st->in_b[3]),
            gnvs_buf(st->in_b[4]), gnvs_buf(st->in_b[5]),
            gnvs_buf(st->out_b[0]), gnvs_null_buf(), gnvs_buf(st->out_b[1]),
            gnvs_buf(st->out_b[2]), gnvs_buf(st->out_b[3]), gnvs_null_buf(),
            &st->pvt_p, NULL);
    case GNVS_LAMBDA:
        return bm_gpu_gnss_lambda_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_buf(st->out_b[0]), gnvs_buf(st->out_b[1]),
            gnvs_buf(st->out_b[2]), gnvs_buf(st->out_b[3]), gnvs_null_buf(),
            gnvs_null_buf(), &st->lam_p, NULL);
    case GNVS_RTK:
        return bm_gpu_gnss_rtk_raim_f32(
            st->ctx, gnvs_buf(st->in_b[0]), gnvs_buf(st->in_b[1]),
            gnvs_buf(st->in_b[2]), gnvs_null_buf(), gnvs_buf(st->in_b[3]),
            gnvs_null_buf(), gnvs_buf(st->out_b[0]), gnvs_buf(st->out_b[1]),
            gnvs_null_buf(), gnvs_null_buf(), gnvs_buf(st->out_b[2]),
            gnvs_buf(st->out_b[3]), gnvs_buf(st->out_b[4]), gnvs_null_buf(),
            &st->rtk_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status gnvs_run_base_cand(gnvs_state *st, gnvs_cand c)
{
    @autoreleasepool {
        switch (st->kind) {
        case GNVS_ACQUIRE:
            if (c == GNC_VDSP_10C) return gnvs_acq_run_vdsp(st);
            if (c == GNC_GCD_10C) return gnvs_acq_run_gcd(st);
            return gnvs_acq_run_mps(st, c);
        case GNVS_TRACK:
            return gnvs_trk_run_cpu(st, c == GNC_VFORCE_10C);
        case GNVS_EPHEM:
            if (c == GNC_VFORCE_10C) return gnvs_eph_run_vforce(st);
            if (c == GNC_GCD_10C) return gnvs_eph_run_gcd(st);
            {
                MPSCommandBuffer *mcb =
                    [MPSCommandBuffer commandBufferFromCommandQueue:g_gnvs_q];
                gnvs_encode_bundle(mcb, &st->mps_b, &st->mps_a, c);
                return gnvs_wait_mps_cb(mcb);
            }
        case GNVS_PVT:
            return gnvs_pvt_run_gcd(st);
        case GNVS_LAMBDA:
            return gnvs_lam_run_gcd(st);
        case GNVS_RTK:
            return gnvs_rtk_run_cpu(st, c == GNC_LAPACK_10C);
        }
    }
    return BM_ERR_ARG;
}

static bm_status gnvs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    gnvs_state *st = (gnvs_state *)v;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status ms = (side == VS_OURS) ? gnvs_run_ours(st)
                                         : gnvs_run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void gnvs_check_f32_arr(const float *got, const float *ref, size_t n,
                               double rel_tol, double abs_tol, int *pass,
                               double *max_err)
{
    int ok = 1;
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i], r = (double)ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            ok = 0; mx = INFINITY; break;
        }
        double d = fabs(g - r);
        double scale = fabs(r);
        double rel = (scale > 1e-12) ? (d / scale) : d;
        if (rel > mx) mx = rel;
        if (d > abs_tol && d > rel_tol * scale) ok = 0;
    }
    *pass = ok;
    *max_err = mx;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_gnss_prepare
// ---------------------------------------------------------------------------

bm_status vs_gnss_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid request");
            return BM_ERR_ARG;
        }
        gnvs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "gnss.hetero.acquire.f32") == 0) {
            kind = GNVS_ACQUIRE; want_dims = 3;
        } else if (strcmp(request->name, "gnss.hetero.track.f32") == 0) {
            kind = GNVS_TRACK; want_dims = 3;
        } else if (strcmp(request->name, "gnss.hetero.ephem_atmos.f32") == 0) {
            kind = GNVS_EPHEM; want_dims = 2;
        } else if (strcmp(request->name, "gnss.hetero.pvt.f32") == 0) {
            kind = GNVS_PVT; want_dims = 2;
        } else if (strcmp(request->name, "gnss.hetero.lambda.f32") == 0) {
            kind = GNVS_LAMBDA; want_dims = 2;
        } else if (strcmp(request->name, "gnss.hetero.rtk_raim.f32") == 0) {
            kind = GNVS_RTK; want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown gnss case %s", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of bounds", i);
                return BM_ERR_RANGE;
            }
        }
        bm_status ms = gnvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        gnvs_state *st = (gnvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        for (uint32_t pr = 0u; pr < 32u; pr++) {
            bm_gnss_ca_code(pr + 1u, st->ca_table[pr], NULL);
        }

        ms = bm_gpu_gnss_create((__bridge void *)g_gnvs_dev,
                                (__bridge void *)g_gnvs_q, BM_GNSS_HETERO,
                                &st->ctx, message, message_size);
        if (ms != BM_OK) {
            gnvs_state_free(st);
            return ms;
        }

        uint64_t rng = 0x1750000ull + (uint64_t)kind * 977ull;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        int32_t *iref0 = NULL, *iref1 = NULL;
        uint32_t *uref0 = NULL;

        // -------------------------------------------------------------------
        // Per-Case Parameter Validation, RAM Guard, Allocation & CPU Reference
        // -------------------------------------------------------------------
        if (kind == GNVS_ACQUIRE) {
            const uint32_t S = (uint32_t)request->dims[0];
            const uint32_t D = (uint32_t)request->dims[1];
            const uint32_t N = (uint32_t)request->dims[2];
            const uint32_t K = 2u;
            st->acq_p = (bm_gnss_acquire_params){
                .n_prn = S, .n_doppler = D, .n_samples = N, .n_epochs = K,
                .fs_hz = (float)N * 1000.0f,
                .doppler_start_hz = -5000.0f,
                .doppler_step_hz = (D > 1u) ? (10000.0f / (float)(D - 1u)) : 0.0f,
                .code_rate_hz = 1.023e6f,
            };
            ms = bm_gnss_acquire_params_check(&st->acq_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid acquire size %ux%ux%u", S, D, N);
                gnvs_state_free(st);
                return ms;
            }
            const size_t grid_b = (size_t)S * D * N * sizeof(float);
            const size_t est_ram = grid_b * 3u + (size_t)D * K * N * 32u + (64ull << 20);
            if (est_ram > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            size_t isz[2] = {(size_t)K * N * 2u * sizeof(float), (size_t)S * sizeof(uint32_t)};
            size_t osz[5] = {grid_b, (size_t)S * sizeof(float), (size_t)S * sizeof(float),
                             (size_t)S * sizeof(float), (size_t)S * sizeof(float)};
            st->n_in = 2; st->n_out = 5;
            for (int i = 0; i < 2; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            for (int i = 0; i < 5; i++) {
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal output buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint32_t *prns = (uint32_t *)st->in_b[1].contents;
            for (uint32_t s = 0u; s < S; s++) prns[s] = (s % 32u) + 1u;
            // Synthetic baseband with all distinct PRNs injected at unambiguous
            // non-midpoint Doppler bins (CDMA Gold-code orthogonality > 15 dB).
            float *iq = (float *)st->in_b[0].contents;
            const double fs = (double)st->acq_p.fs_hz;
            const double crate = 1.023e6;
            const uint32_t n_inj = S < 32u ? S : 32u;
            for (uint32_t ep = 0u; ep < K; ep++) {
                for (uint32_t n = 0u; n < N; n++) {
                    double re = 0.25 * gnvs_signed(&rng), im = 0.25 * gnvs_signed(&rng);
                    for (uint32_t inj = 0u; inj < n_inj; inj++) {
                        uint32_t pr = prns[inj] - 1u;
                        double shift = fmod(37.0 + 73.0 * (double)inj, 1023.0);
                        uint32_t dbin = (inj * 7u + 3u) % D;
                        double dfd = (double)st->acq_p.doppler_start_hz +
                                     ((double)dbin + (D > 1u ? 0.13 : 0.0)) *
                                         (double)st->acq_p.doppler_step_hz;
                        uint32_t ci = (uint32_t)((uint64_t)floor(shift + (double)n * crate / fs) % BM_GNSS_CA_LEN);
                        double ang = GNVS_TWO_PI * dfd * ((double)(ep * N + n) / fs);
                        re += 0.9 * (double)st->ca_table[pr][ci] * cos(ang);
                        im += 0.9 * (double)st->ca_table[pr][ci] * sin(ang);
                    }
                    iq[((size_t)ep * N + n) * 2u + 0u] = (float)re;
                    iq[((size_t)ep * N + n) * 2u + 1u] = (float)im;
                }
            }
            for (int i = 0; i < 2; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);

            // Pre-allocate CPU FFT scratch (pow2 & Bluestein)
            uint32_t M = ((N & (N - 1u)) == 0u) ? N : 1u;
            while (M < 2u * N - 1u && (N & (N - 1u)) != 0u) M <<= 1u;
            st->acq_M = M;
            uint32_t l2 = 0u; while ((1u << l2) < M) l2++;
            st->vdsp_log2 = l2;
            if ((N & (N - 1u)) == 0u) st->vdsp_setup = vDSP_create_fftsetup(l2, FFT_RADIX2);
            st->acq_tw = (float *)malloc((size_t)M * 2u * sizeof(float));
            st->acq_x_fft = (float *)malloc((size_t)D * K * N * 2u * sizeof(float));
            st->acq_x_re = (float *)malloc((size_t)D * K * N * sizeof(float));
            st->acq_x_im = (float *)malloc((size_t)D * K * N * sizeof(float));
            st->acq_r_re = (float *)malloc((size_t)S * N * sizeof(float));
            st->acq_r_im = (float *)malloc((size_t)S * N * sizeof(float));
            st->acq_thr_stride = (size_t)M * 2u + (size_t)N * 5u;
            st->acq_thr = (float *)malloc((size_t)GNVS_CPU_THREADS * st->acq_thr_stride * sizeof(float));
            ref0 = (float *)malloc(grid_b);
            ref1 = (float *)malloc((size_t)S * sizeof(float));
            ref2 = (float *)malloc((size_t)S * sizeof(float));
            if (st->acq_tw == NULL || st->acq_x_fft == NULL || st->acq_x_re == NULL ||
                st->acq_x_im == NULL || st->acq_r_re == NULL || st->acq_r_im == NULL ||
                st->acq_thr == NULL || ref0 == NULL || ref1 == NULL || ref2 == NULL) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "host scratch OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < M; k++) {
                double a = GNVS_TWO_PI * (double)k / (double)M;
                st->acq_tw[2u * k] = (float)cos(a);
                st->acq_tw[2u * k + 1u] = (float)sin(a);
            }
            if (M != N) {
                st->acq_chirp = (float *)malloc((size_t)N * 2u * sizeof(float));
                st->acq_bfft = (float *)calloc((size_t)M * 2u, sizeof(float));
                if (st->acq_chirp == NULL || st->acq_bfft == NULL) {
                    free(ref0); free(ref1); free(ref2);
                    snprintf(message, message_size, "Bluestein scratch OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
                for (uint32_t n = 0u; n < N; n++) {
                    uint64_t n2 = ((uint64_t)n * (uint64_t)n) % (2ull * (uint64_t)N);
                    double a = GNVS_PI * (double)n2 / (double)N;
                    float c = (float)cos(a), s = (float)sin(a);
                    st->acq_chirp[2u * n] = c; st->acq_chirp[2u * n + 1u] = -s;
                    st->acq_bfft[2u * n] = c; st->acq_bfft[2u * n + 1u] = s;
                    if (n > 0u) { st->acq_bfft[2u * (M - n)] = c; st->acq_bfft[2u * (M - n) + 1u] = s; }
                }
                gnvs_fft_pow2_c32(st->acq_bfft, M, -1, st->acq_tw);
            }
            float *tmp_snr = (float *)malloc((size_t)S * sizeof(float));
            float *tmp_pow = (float *)malloc((size_t)S * sizeof(float));
            ms = bm_cpu_gnss_acquire_f32(st->in_b[0].contents, st->in_b[1].contents,
                                         ref0, ref1, ref2, tmp_snr, tmp_pow,
                                         &st->acq_p, NULL);
            free(tmp_snr); free(tmp_pow);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "acquire ref failed (%d)", (int)ms);
                gnvs_state_free(st);
                return ms;
            }
            st->has_mps = gnvs_build_acq_mps(st);
        } else if (kind == GNVS_TRACK) {
            const uint32_t C = (uint32_t)request->dims[0];
            const uint32_t T = (uint32_t)request->dims[1];
            const uint32_t N = (uint32_t)request->dims[2];
            st->trk_p = (bm_gnss_track_params){
                .n_chan = C, .n_epochs = T, .n_samples = N,
                .fs_hz = (float)N * 1000.0f,
                .spacing_chips = 0.5f,
                .dll_bw_hz = 2.0f,
                .pll_bw_hz = 18.0f,
                .damping = 0.70710678f,
            };
            ms = bm_gnss_track_params_check(&st->trk_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid track size %ux%ux%u", C, T, N);
                gnvs_state_free(st);
                return ms;
            }
            size_t isz[3] = {(size_t)T * N * 2u * sizeof(float),
                             (size_t)C * sizeof(uint32_t),
                             (size_t)C * 6u * sizeof(float)};
            size_t osz[3] = {(size_t)C * T * 6u * sizeof(float),
                             (size_t)C * T * 2u * sizeof(float),
                             (size_t)C * 6u * sizeof(float)};
            if ((isz[0] + osz[0]) * 4u > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->n_in = 3; st->n_out = 3;
            for (int i = 0; i < 3; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil ||
                    st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *iq = (float *)st->in_b[0].contents;
            uint32_t *prns = (uint32_t *)st->in_b[1].contents;
            float *ini = (float *)st->in_b[2].contents;
            const double fs = (double)st->trk_p.fs_hz;
            const double crate = 1.023e6;
            for (uint32_t c = 0u; c < C; c++) {
                prns[c] = (c % 32u) + 1u;
                ini[c * 6u + 0u] = (float)((c * 29u) % 1023u) + 0.37f;
                ini[c * 6u + 1u] = (float)crate;
                ini[c * 6u + 2u] = 0.2f * (float)(c % 16u);
                ini[c * 6u + 3u] = -2000.0f + 65.0f * (float)(c % 64u);
                ini[c * 6u + 4u] = 0.0f;
                ini[c * 6u + 5u] = 0.0f;
            }
            for (uint32_t ep = 0u; ep < T; ep++) {
                for (uint32_t n = 0u; n < N; n++) {
                    double re = 0.3 * gnvs_signed(&rng), im = 0.3 * gnvs_signed(&rng);
                    for (uint32_t s = 0u; s < 4u; s++) {
                        uint64_t g = (uint64_t)ep * N + n;
                        double cph = (double)ini[s * 6u + 0u] + (double)g * (crate / fs);
                        uint32_t ci = (uint32_t)((uint64_t)floor(cph) % BM_GNSS_CA_LEN);
                        double ang = (double)ini[s * 6u + 2u] +
                                     GNVS_TWO_PI * (double)ini[s * 6u + 3u] * ((double)g / fs);
                        re += 0.6 * (double)st->ca_table[prns[s] - 1u][ci] * cos(ang);
                        im += 0.6 * (double)st->ca_table[prns[s] - 1u][ci] * sin(ang);
                    }
                    iq[((size_t)ep * N + n) * 2u + 0u] = (float)re;
                    iq[((size_t)ep * N + n) * 2u + 1u] = (float)im;
                }
            }
            for (int i = 0; i < 3; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            st->trk_thr = (float *)malloc((size_t)GNVS_CPU_THREADS * 3u * N * sizeof(float));
            ref0 = (float *)malloc(osz[0]);
            ref1 = (float *)malloc(osz[1]);
            ref2 = (float *)malloc(osz[2]);
            if (st->trk_thr == NULL || ref0 == NULL || ref1 == NULL || ref2 == NULL) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "track scratch OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_gnss_track_f32(st->in_b[0].contents, st->in_b[1].contents,
                                       st->in_b[2].contents, ref0, ref1, ref2,
                                       &st->trk_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "track ref failed (%d)", (int)ms);
                gnvs_state_free(st);
                return ms;
            }
        } else if (kind == GNVS_EPHEM) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t S = (uint32_t)request->dims[1];
            st->eph_p = (bm_gnss_ephem_params){
                .batch = B, .n_sat = S, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
            ms = bm_gnss_ephem_params_check(&st->eph_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid ephem size %ux%u", B, S);
                gnvs_state_free(st);
                return ms;
            }
            size_t isz[3] = {(size_t)S * BM_GNSS_EPHEM_STRIDE * sizeof(float),
                             (size_t)B * S * sizeof(float),
                             (size_t)B * 3u * sizeof(float)};
            size_t osz[4] = {(size_t)B * S * 3u * sizeof(float),
                             (size_t)B * S * sizeof(float),
                             (size_t)B * S * 2u * sizeof(float),
                             (size_t)B * S * 2u * sizeof(float)};
            if ((isz[1] + osz[0] + osz[1] + osz[2] + osz[3]) * 3u > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->n_in = 3; st->n_out = 4;
            for (int i = 0; i < 3; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            for (int i = 0; i < 4; i++) {
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal output buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *ep = (float *)st->in_b[0].contents;
            float *tt = (float *)st->in_b[1].contents;
            float *rx = (float *)st->in_b[2].contents;
            for (uint32_t s = 0u; s < S; s++) {
                gnvs_fill_ephem_rec(ep + (size_t)s * BM_GNSS_EPHEM_STRIDE, s,
                                    0.008 + 0.001 * (double)(s % 8u), 0.96,
                                    0.4 * (double)s, 0.35 * (double)s);
            }
            for (uint32_t b = 0u; b < B; b++) {
                double p_r[3];
                gnvs_geodetic_to_ecef(gnvs_signed(&rng) * 1.2,
                                      gnvs_signed(&rng) * GNVS_PI,
                                      50.0 + 1500.0 * gnvs_u01(&rng), p_r);
                rx[b * 3u + 0u] = (float)p_r[0];
                rx[b * 3u + 1u] = (float)p_r[1];
                rx[b * 3u + 2u] = (float)p_r[2];
                // Keep |t_tx - t_oe| within 2h broadcast ephemeris validity window
                float dt = -3600.0f + 7200.0f * (float)gnvs_u01(&rng);
                for (uint32_t s = 0u; s < S; s++) tt[(size_t)b * S + s] = 360000.0f + dt;
            }
            for (int i = 0; i < 3; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            st->eph_thr = (float *)malloc((size_t)GNVS_CPU_THREADS * 16u * 256u * sizeof(float));
            ref0 = (float *)malloc(osz[0]);
            ref1 = (float *)malloc(osz[1]);
            ref2 = (float *)malloc(osz[2]);
            if (st->eph_thr == NULL || ref0 == NULL || ref1 == NULL || ref2 == NULL) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "ephem scratch OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_gnss_ephem_atmos_f32(st->in_b[0].contents, st->in_b[1].contents,
                                             st->in_b[2].contents, NULL, NULL, NULL,
                                             ref0, ref1, ref2, NULL, &st->eph_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "ephem ref failed (%d)", (int)ms);
                gnvs_state_free(st);
                return ms;
            }
            st->has_mps = gnvs_build_eph_mps(st);
        } else if (kind == GNVS_PVT) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t S = (uint32_t)request->dims[1];
            st->pvt_p = (bm_gnss_pvt_params){
                .batch = B, .n_sat = S, .max_iters = 20u,
                .loss = BM_GNSS_LOSS_HUBER, .huber_k = 12.0f, .tol = 1e-4f};
            ms = bm_gnss_pvt_params_check(&st->pvt_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid pvt size %ux%u", B, S);
                gnvs_state_free(st);
                return ms;
            }
            size_t isz[6] = {(size_t)B * S * 3u * sizeof(float),
                             (size_t)B * S * sizeof(float),
                             (size_t)B * S * sizeof(float),
                             (size_t)B * S * 3u * sizeof(float),
                             (size_t)B * S * sizeof(float),
                             (size_t)B * 4u * sizeof(float)};
            size_t osz[4] = {(size_t)B * 4u * sizeof(float),
                             (size_t)B * 3u * sizeof(float),
                             (size_t)B * 5u * sizeof(float),
                             (size_t)B * 4u * sizeof(float)};
            size_t tot_b = (isz[0] + isz[1] + isz[2] + isz[3] + isz[4] + isz[5] +
                            osz[0] + osz[1] + osz[2] + osz[3]) * 3u;
            if (tot_b > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->n_in = 6; st->n_out = 4;
            for (int i = 0; i < 6; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            for (int i = 0; i < 4; i++) {
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal output buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *sat = (float *)st->in_b[0].contents;
            float *pr = (float *)st->in_b[1].contents;
            float *wt = (float *)st->in_b[2].contents;
            float *sv = (float *)st->in_b[3].contents;
            float *rr = (float *)st->in_b[4].contents;
            float *ini = (float *)st->in_b[5].contents;
            for (uint32_t b = 0u; b < B; b++) {
                double tp[3];
                gnvs_geodetic_to_ecef(gnvs_signed(&rng) * 1.1,
                                      gnvs_signed(&rng) * GNVS_PI,
                                      20.0 + 500.0 * gnvs_u01(&rng), tp);
                double tb = 150.0 * gnvs_signed(&rng);
                double tv[4] = {10.0 * gnvs_signed(&rng), 10.0 * gnvs_signed(&rng),
                                2.0 * gnvs_signed(&rng), 0.5 * gnvs_signed(&rng)};
                gnvs_fill_constellation(tp, S, &rng, sat + (size_t)b * S * 3u,
                                        sv + (size_t)b * S * 3u);
                ini[b * 4u + 0u] = (float)(tp[0] + 60.0 * gnvs_signed(&rng));
                ini[b * 4u + 1u] = (float)(tp[1] + 60.0 * gnvs_signed(&rng));
                ini[b * 4u + 2u] = (float)(tp[2] + 60.0 * gnvs_signed(&rng));
                ini[b * 4u + 3u] = (float)(tb + 20.0 * gnvs_signed(&rng));
                for (uint32_t s = 0u; s < S; s++) {
                    size_t k = (size_t)b * S + s;
                    double dx = (double)sat[k * 3u + 0u] - tp[0];
                    double dy = (double)sat[k * 3u + 1u] - tp[1];
                    double dz = (double)sat[k * 3u + 2u] - tp[2];
                    double r = sqrt(dx * dx + dy * dy + dz * dz);
                    double outl = ((b % 10u) == 0u && s == 2u) ? 250.0 : 0.0;
                    pr[k] = (float)(r + tb + 1.5 * gnvs_signed(&rng) + outl);
                    wt[k] = 0.5f + 1.0f * (float)gnvs_u01(&rng);
                    double u0 = -dx / r, u1 = -dy / r, u2 = -dz / r;
                    rr[k] = (float)(u0 * (tv[0] - sv[k * 3u + 0u]) +
                                    u1 * (tv[1] - sv[k * 3u + 1u]) +
                                    u2 * (tv[2] - sv[k * 3u + 2u]) + tv[3]);
                }
            }
            for (int i = 0; i < 6; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            ref0 = (float *)malloc(osz[0]);
            ref1 = (float *)malloc(osz[2]);
            ref2 = (float *)malloc(osz[3]);
            if (ref0 == NULL || ref1 == NULL || ref2 == NULL) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "pvt ref OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_gnss_pvt_f32(st->in_b[0].contents, st->in_b[1].contents,
                                     NULL, st->in_b[2].contents, st->in_b[3].contents,
                                     st->in_b[4].contents, st->in_b[5].contents,
                                     ref0, NULL, NULL, ref1, ref2, NULL,
                                     &st->pvt_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "pvt ref failed (%d)", (int)ms);
                gnvs_state_free(st);
                return ms;
            }
        } else if (kind == GNVS_LAMBDA) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t n = (uint32_t)request->dims[1];
            st->lam_p = (bm_gnss_lambda_params){.batch = B, .n_amb = n};
            ms = bm_gnss_lambda_params_check(&st->lam_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid lambda size %ux%u", B, n);
                gnvs_state_free(st);
                return ms;
            }
            size_t isz[2] = {(size_t)B * n * sizeof(float),
                             (size_t)B * n * n * sizeof(float)};
            size_t osz[4] = {(size_t)B * n * sizeof(int32_t),
                             (size_t)B * n * sizeof(int32_t),
                             (size_t)B * 2u * sizeof(float),
                             (size_t)B * sizeof(float)};
            if ((isz[0] + isz[1] + osz[0] + osz[1] + osz[2] + osz[3]) * 3u > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->n_in = 2; st->n_out = 4;
            for (int i = 0; i < 2; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            for (int i = 0; i < 4; i++) {
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal output buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *af = (float *)st->in_b[0].contents;
            float *qa = (float *)st->in_b[1].contents;
            for (uint32_t b = 0u; b < B; b++) {
                gnvs_fill_illcond_spd(qa + (size_t)b * n * n, n, 2000.0, &rng);
                for (uint32_t i = 0u; i < n; i++) {
                    double iv = rint(25.0 * gnvs_signed(&rng));
                    af[(size_t)b * n + i] = (float)(iv + 0.14 * gnvs_signed(&rng));
                }
            }
            for (int i = 0; i < 2; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            iref0 = (int32_t *)malloc(osz[0]);
            iref1 = (int32_t *)malloc(osz[1]);
            ref0 = (float *)malloc(osz[2]);
            if (iref0 == NULL || iref1 == NULL || ref0 == NULL) {
                free(iref0); free(iref1); free(ref0);
                snprintf(message, message_size, "lambda ref OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_gnss_lambda_f32(st->in_b[0].contents, st->in_b[1].contents,
                                        iref0, iref1, ref0, NULL, NULL, NULL,
                                        &st->lam_p, NULL);
            if (ms != BM_OK) {
                free(iref0); free(iref1); free(ref0);
                snprintf(message, message_size, "lambda ref failed (%d)", (int)ms);
                gnvs_state_free(st);
                return ms;
            }
        } else {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t S = (uint32_t)request->dims[1];
            const uint32_t m = S - 1u, E = 4u;
            st->rtk_p = (bm_gnss_rtk_params){
                .batch = B, .n_sat = S, .n_epochs = E,
                .wavelength_m = (float)GNVS_L1_LAM,
                .sigma_code = 0.30f, .sigma_phase = 0.003f};
            ms = bm_gnss_rtk_params_check(&st->rtk_p);
            if (ms != BM_OK) {
                snprintf(message, message_size, "invalid rtk size %ux%u", B, S);
                gnvs_state_free(st);
                return ms;
            }
            size_t isz[4] = {(size_t)B * E * S * 3u * sizeof(float),
                             (size_t)B * E * m * sizeof(float),
                             (size_t)B * E * m * sizeof(float),
                             (size_t)B * 3u * sizeof(float)};
            size_t osz[5] = {(size_t)B * 3u * sizeof(float),
                             (size_t)B * 3u * sizeof(float),
                             (size_t)B * m * m * sizeof(float),
                             (size_t)B * 4u * sizeof(float),
                             (size_t)B * sizeof(uint32_t)};
            size_t tot_b = (isz[0] + isz[1] + isz[2] + isz[3] +
                            osz[0] + osz[1] + osz[2] + osz[3] + osz[4]) * 3u;
            if (tot_b > GNVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "size exceeds 6 GiB memory cap");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            st->n_in = 4; st->n_out = 5;
            for (int i = 0; i < 4; i++) {
                st->in_b[i] = gnvs_alloc_shared(isz[i]);
                st->bin_b[i] = gnvs_alloc_shared(isz[i]);
                if (st->in_b[i] == nil || st->bin_b[i] == nil) {
                    snprintf(message, message_size, "Metal buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            for (int i = 0; i < 5; i++) {
                st->out_b[i] = gnvs_alloc_shared(osz[i]);
                st->bout_b[i] = gnvs_alloc_shared(osz[i]);
                if (st->out_b[i] == nil || st->bout_b[i] == nil) {
                    snprintf(message, message_size, "Metal output buffer OOM");
                    gnvs_state_free(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *los = (float *)st->in_b[0].contents;
            float *ddp = (float *)st->in_b[1].contents;
            float *ddph = (float *)st->in_b[2].contents;
            float *be = (float *)st->in_b[3].contents;
            double bp0[3];
            gnvs_geodetic_to_ecef(37.7749 * GNVS_PI / 180.0, -122.4194 * GNVS_PI / 180.0, 30.0, bp0);
            float sat_e[32 * 3];
            for (uint32_t b = 0u; b < B; b++) {
                be[b * 3u + 0u] = (float)bp0[0];
                be[b * 3u + 1u] = (float)bp0[1];
                be[b * 3u + 2u] = (float)bp0[2];
                double tb[3] = {10.0 * gnvs_signed(&rng), 10.0 * gnvs_signed(&rng), 3.0 * gnvs_signed(&rng)};
                int32_t tamb[31];
                for (uint32_t k = 0u; k < m; k++) tamb[k] = (int32_t)llround(20.0 * gnvs_signed(&rng));
                for (uint32_t ep = 0u; ep < E; ep++) {
                    uint64_t er = 0x7700ull + (uint64_t)(b % 64u) * 19u + (uint64_t)ep * 43u;
                    gnvs_fill_constellation(bp0, S, &er, sat_e, NULL);
                    double u[32][3];
                    for (uint32_t s = 0u; s < S; s++) {
                        double dx = (double)sat_e[s * 3u + 0u] - bp0[0];
                        double dy = (double)sat_e[s * 3u + 1u] - bp0[1];
                        double dz = (double)sat_e[s * 3u + 2u] - bp0[2];
                        double nm = sqrt(dx * dx + dy * dy + dz * dz);
                        u[s][0] = dx / nm; u[s][1] = dy / nm; u[s][2] = dz / nm;
                        size_t lo = ((size_t)b * E + ep) * S * 3u + s * 3u;
                        los[lo + 0u] = (float)u[s][0]; los[lo + 1u] = (float)u[s][1]; los[lo + 2u] = (float)u[s][2];
                    }
                    for (uint32_t k = 0u; k < m; k++) {
                        double h0 = -(u[k + 1u][0] - u[0][0]);
                        double h1 = -(u[k + 1u][1] - u[0][1]);
                        double h2 = -(u[k + 1u][2] - u[0][2]);
                        double geom = h0 * tb[0] + h1 * tb[1] + h2 * tb[2];
                        size_t idx = ((size_t)b * E + ep) * m + k;
                        double flt = (ep == 0u && (b % 20u) == 0u && k == 1u) ? 8.0 : 0.0;
                        ddp[idx] = (float)(geom + 0.04 * gnvs_signed(&rng) + flt);
                        ddph[idx] = (float)(geom + (double)tamb[k] * GNVS_L1_LAM + 0.0005 * gnvs_signed(&rng));
                    }
                }
            }
            for (int i = 0; i < 4; i++) memcpy(st->bin_b[i].contents, st->in_b[i].contents, isz[i]);
            st->rtk_thr = (double *)malloc((size_t)GNVS_CPU_THREADS * 4096u * sizeof(double));
            ref0 = (float *)malloc(osz[0]);
            ref1 = (float *)malloc(osz[1]);
            ref2 = (float *)malloc(osz[3]);
            uref0 = (uint32_t *)malloc(osz[4]);
            if (st->rtk_thr == NULL || ref0 == NULL || ref1 == NULL || ref2 == NULL || uref0 == NULL) {
                free(ref0); free(ref1); free(ref2); free(uref0);
                snprintf(message, message_size, "rtk scratch OOM");
                gnvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_gnss_rtk_raim_f32(st->in_b[0].contents, st->in_b[1].contents,
                                          st->in_b[2].contents, NULL, st->in_b[3].contents,
                                          NULL, ref0, ref1, NULL, NULL, NULL, ref2, uref0,
                                          NULL, &st->rtk_p, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(uref0);
                snprintf(message, message_size, "rtk ref failed (%d)", (int)ms);
                gnvs_state_free(st);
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
                if (kind == GNVS_ACQUIRE) {
                    const uint32_t S = st->acq_p.n_prn, D = st->acq_p.n_doppler, N = st->acq_p.n_samples;
                    float *go = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *pc = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    float *pd = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    if (do_corrupt) go[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0; double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    gnvs_check_f32_arr(go, ref0, (size_t)S * D * N, 5e-3, 1e-4, &p0, &r0);
                    gnvs_check_f32_arr(pc, ref1, S, 1e-3, 0.25, &p1, &r1);
                    gnvs_check_f32_arr(pd, ref2, S, 1e-3, 1.0, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "grid=%.2e code=%.2e dop=%.2e", r0, r1, r2);
                } else if (kind == GNVS_TRACK) {
                    const uint32_t C = st->trk_p.n_chan, T = st->trk_p.n_epochs;
                    float *co = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *di = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    if (do_corrupt) co[0] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    gnvs_check_f32_arr(co, ref0, (size_t)C * T * 6u, 5e-3, 2e-3, &p0, &r0);
                    gnvs_check_f32_arr(di, ref1, (size_t)C * T * 2u, 1e-2, 5e-3, &p1, &r1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "corr=%.2e disc=%.2e", r0, r1);
                } else if (kind == GNVS_EPHEM) {
                    const uint32_t B = st->eph_p.batch, S = st->eph_p.n_sat;
                    float *se = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *ck = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    float *at = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    if (do_corrupt) se[0] = NAN;
                    int p0 = 1; double r0 = 0.0;
                    for (size_t bs = 0u; bs < (size_t)B * S; bs++) {
                        double gx = se[bs * 3u], gy = se[bs * 3u + 1u], gz = se[bs * 3u + 2u];
                        double rx = ref0[bs * 3u], ry = ref0[bs * 3u + 1u], rz = ref0[bs * 3u + 2u];
                        if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) { p0 = 0; r0 = INFINITY; break; }
                        double d = sqrt((gx - rx) * (gx - rx) + (gy - ry) * (gy - ry) + (gz - rz) * (gz - rz));
                        double nm = sqrt(rx * rx + ry * ry + rz * rz);
                        double rel = d / (nm + 1.0);
                        if (rel > r0) r0 = rel;
                        if (rel > 5e-4) p0 = 0;
                    }
                    int p1 = 0, p2 = 0; double r1 = 0.0, r2 = 0.0;
                    gnvs_check_f32_arr(ck, ref1, (size_t)B * S, 1e-3, 1e-7, &p1, &r1);
                    gnvs_check_f32_arr(at, ref2, (size_t)B * S * 2u, 2e-3, 5e-2, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "ecef=%.2e clk=%.2e atm=%.2e", r0, r1, r2);
                } else if (kind == GNVS_PVT) {
                    const uint32_t B = st->pvt_p.batch;
                    float *po = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *dp = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    float *vo = (float *)(is_ours ? st->out_b[3].contents : st->bout_b[3].contents);
                    if (do_corrupt) po[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0; double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    gnvs_check_f32_arr(po, ref0, (size_t)B * 4u, 1e-5, 2.0, &p0, &r0);
                    gnvs_check_f32_arr(dp, ref1, (size_t)B * 5u, 1e-3, 1e-3, &p1, &r1);
                    gnvs_check_f32_arr(vo, ref2, (size_t)B * 4u, 1e-3, 1e-2, &p2, &r2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "pos=%.2e dop=%.2e vel=%.2e", r0, r1, r2);
                } else if (kind == GNVS_LAMBDA) {
                    const uint32_t B = st->lam_p.batch, n = st->lam_p.n_amb;
                    int32_t *ab = (int32_t *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *di = (float *)(is_ours ? st->out_b[2].contents : st->bout_b[2].contents);
                    if (do_corrupt) di[0] = NAN;
                    int p0 = 0; double r0 = 0.0;
                    gnvs_check_f32_arr(di, ref0, (size_t)B * 2u, 1e-3, 1e-3, &p0, &r0);
                    size_t mism = 0u;
                    for (size_t i = 0u; i < (size_t)B * n; i++) {
                        if (ab[i] != iref0[i]) mism++;
                    }
                    *pass_out = p0 && (mism == 0u);
                    snprintf(chk, chk_sz, "dist=%.2e int_mism=%zu", r0, mism);
                } else {
                    const uint32_t B = st->rtk_p.batch;
                    float *bf = (float *)(is_ours ? st->out_b[0].contents : st->bout_b[0].contents);
                    float *bx = (float *)(is_ours ? st->out_b[1].contents : st->bout_b[1].contents);
                    float *rm = (float *)(is_ours ? st->out_b[3].contents : st->bout_b[3].contents);
                    uint32_t *fi = (uint32_t *)(is_ours ? st->out_b[4].contents : st->bout_b[4].contents);
                    if (do_corrupt) bx[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0; double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    gnvs_check_f32_arr(bf, ref0, (size_t)B * 3u, 1e-3, 1e-2, &p0, &r0);
                    gnvs_check_f32_arr(bx, ref1, (size_t)B * 3u, 1e-3, 1e-3, &p1, &r1);
                    gnvs_check_f32_arr(rm, ref2, (size_t)B * 4u, 2e-3, 1e-2, &p2, &r2);
                    size_t fm = 0u;
                    for (uint32_t b = 0u; b < B; b++) if (fi[b] != uref0[b]) fm++;
                    *pass_out = p0 && p1 && p2 && (fm == 0u);
                    snprintf(chk, chk_sz, "bflt=%.2e bfix=%.2e raim=%.2e fm=%zu", r0, r1, r2, fm);
                }
            };

        ms = gnvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(iref0); free(iref1); free(uref0);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            gnvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        gnvs_cand cands[GNVS_MAX_CANDS];
        int ncands = 0;
        if (kind == GNVS_ACQUIRE) {
            if (st->has_mps) {
                cands[ncands++] = GNC_MPSG_EX_L1;
                cands[ncands++] = GNC_MPSG_EX_L0;
                cands[ncands++] = GNC_MPSG_L1;
                cands[ncands++] = GNC_MPSG_L0;
            }
            if (st->vdsp_setup != NULL) cands[ncands++] = GNC_VDSP_10C;
            cands[ncands++] = GNC_GCD_10C;
        } else if (kind == GNVS_TRACK) {
            cands[ncands++] = GNC_VFORCE_10C;
            cands[ncands++] = GNC_GCD_10C;
        } else if (kind == GNVS_EPHEM) {
            if (st->has_mps) {
                cands[ncands++] = GNC_MPSG_EX_L1;
                cands[ncands++] = GNC_MPSG_EX_L0;
                cands[ncands++] = GNC_MPSG_L1;
                cands[ncands++] = GNC_MPSG_L0;
            }
            cands[ncands++] = GNC_VFORCE_10C;
            cands[ncands++] = GNC_GCD_10C;
        } else if (kind == GNVS_PVT || kind == GNVS_LAMBDA) {
            cands[ncands++] = GNC_GCD_10C;
        } else {
            cands[ncands++] = GNC_LAPACK_10C;
            cands[ncands++] = GNC_GCD_10C;
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            gnvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = gnvs_run_base_cand(st, c);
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
                           (bm_cpu_now_ns() - w0 < GNVS_TRIAL_WARM_NS && wr < 3)) {
                        if (gnvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[GNVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < GNVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (gnvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, GNVS_TRIAL_SAMPLES, sizeof(double), gnvs_cmp_double);
                        med_ns = samples[GNVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = gnvs_cand_name(c);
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
            double sh = isfinite(med_ns) ? gnvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2); free(iref0); free(iref1); free(uref0);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            gnvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 gnvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == GNVS_ACQUIRE) {
            double s = st->acq_p.n_prn, d = st->acq_p.n_doppler, n = st->acq_p.n_samples, k = st->acq_p.n_epochs;
            pair->bytes = (k * n * 2.0 + s * d * n + s * 5.0) * 4.0;
            pair->flops = (d * k + s + s * d * k) * (5.0 * n * log2(n)) + s * d * k * 8.0 * n;
        } else if (kind == GNVS_TRACK) {
            double c = st->trk_p.n_chan, t = st->trk_p.n_epochs, n = st->trk_p.n_samples;
            pair->bytes = (t * n * 2.0 + c * (13.0 + t * 8.0)) * 4.0;
            pair->flops = c * t * (28.0 * n + 80.0);
        } else if (kind == GNVS_EPHEM) {
            double b = st->eph_p.batch, s = st->eph_p.n_sat;
            pair->bytes = (s * 24.0 + b * (3.0 + s * 9.0)) * 4.0;
            pair->flops = b * (80.0 + s * 320.0);
        } else if (kind == GNVS_PVT) {
            double b = st->pvt_p.batch, s = st->pvt_p.n_sat;
            pair->bytes = b * (20.0 + s * 9.0) * 4.0;
            pair->flops = b * (8.0 * (s * 55.0 + 180.0) + 400.0);
        } else if (kind == GNVS_LAMBDA) {
            double b = st->lam_p.batch, n = st->lam_p.n_amb;
            pair->bytes = b * (n * n + 3.0 * n + 3.0) * 4.0;
            pair->flops = b * (3.0 * n * n * n + 60.0 * n * n);
        } else {
            double b = st->rtk_p.batch, s = st->rtk_p.n_sat, m = s - 1.0, e = st->rtk_p.n_epochs;
            pair->bytes = b * (e * (s * 3.0 + m * 2.0) + m * m + 14.0) * 4.0;
            pair->flops = b * (e * m * 80.0 + 4.0 * m * m * m + 80.0 * m * m);
        }

        pair->calls = 1u;
        pair->state = st;
        pair->sample = gnvs_sample;
        pair->release = gnvs_state_free;
        return BM_OK;
    }
}
