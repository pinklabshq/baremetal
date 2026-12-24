// SPDX-License-Identifier: Apache-2.0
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
#include <time.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/ultrasound.h>

// Head-to-head imaging cases. Every Apple baseline below is written against
// Accelerate, MPSGraph or plain C and GCD only; libbaremetal is called solely
// for "ours". Each side is checked against a double-precision reference
// computed here.

#define UVS_THREADS 10u
#define UVS_TRIAL_SAMPLES 3
#define UVS_TRIAL_WARM_NS 15000000ull
#define UVS_SPIN_TIMEOUT_NS 60000000000ull
#define UVS_MAX_RAM_BYTES (6ull << 30)
#define UVS_MAX_CANDS 6
#define UVS_CHUNK_ELEMS 8388608ull
#define UVS_MAX_CHUNKS 64u
#define UVS_MAX_BINDS 1024u
#define UVS_MAX_BUFS 512u
#define UVS_REL_TOL 1.0e-3
#define UVS_PI 3.14159265358979323846

typedef enum uvs_kind {
    UVS_DAS = 0,
    UVS_CPWC = 1,
    UVS_STOLT = 2,
    UVS_WV = 3,
    UVS_DOP = 4,
    UVS_PAT = 5,
} uvs_kind;

typedef enum uvs_cand {
    UC_GCD = 0,
    UC_ACC = 1,
    UC_MPSG_EXL1 = 2,
    UC_MPSG_EXL0 = 3,
    UC_MPSG_L1 = 4,
    UC_MPSG_L0 = 5,
} uvs_cand;

static id<MTLDevice> g_uvs_dev;
static id<MTLCommandQueue> g_uvs_q;
static id<MTLSharedEvent> g_uvs_ev;
static uint64_t g_uvs_sig;

static bm_status uvs_open_metal(char *message, size_t message_size)
{
    if (g_uvs_dev != nil) return BM_OK;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size, "Metal refused a queue or shared event");
        return BM_ERR_METAL;
    }
    g_uvs_dev = dev;
    g_uvs_q = q;
    g_uvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> uvs_alloc(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_uvs_dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static inline bm_ultrasound_buf uvs_buf(id<MTLBuffer> b)
{
    bm_ultrasound_buf r = {(__bridge void *)b, 0u};
    return r;
}

static inline bm_ultrasound_buf uvs_none(void)
{
    bm_ultrasound_buf r = {NULL, 0u};
    return r;
}

static const char *uvs_cand_name(uvs_kind k, uvs_cand c)
{
    switch (c) {
    case UC_GCD: return "gcd.10c";
    case UC_ACC:
        return (k == UVS_STOLT || k == UVS_WV || k == UVS_DOP) ? "vdsp.10c"
                                                               : "vforce.10c";
    case UC_MPSG_EXL1: return "mpsg.exl1";
    case UC_MPSG_EXL0: return "mpsg.exl0";
    case UC_MPSG_L1: return "mpsg.l1.ev";
    case UC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static int uvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double uvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static double uvs_rel_l2(const float *a, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return INFINITY;
        double d = (double)a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-30);
}

static inline uint32_t uvs_rng(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static inline double uvs_randu(uint32_t *s)
{
    return (double)(uvs_rng(s) & 0xFFFFFFu) / 16777216.0;
}

static bm_status uvs_wait_mps(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_uvs_sig;
    [mcb encodeSignalEvent:g_uvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
    while (g_uvs_ev.signaledValue < sig) {
        if (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0 > UVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph executables at both optimization levels, run either as compiled
// executables or as graph encodes with an execution descriptor
// ---------------------------------------------------------------------------

typedef struct uvs_graph {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
    MPSGraphExecutionDescriptor *ed1;
    MPSGraphExecutionDescriptor *ed0;
    MPSGraphExecutable *ex1;
    MPSGraphExecutable *ex0;
} uvs_graph;

typedef struct uvs_bind {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *in1, *out1, *in0, *out0;
} uvs_bind;

static int uvs_graph_compile(uvs_graph *b, MPSGraph *g,
                             NSArray<MPSGraphTensor *> *feeds,
                             NSArray<MPSGraphShapedType *> *types,
                             NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
    MPSGraphCompilationDescriptor *c1 = [[MPSGraphCompilationDescriptor alloc] init];
    c1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *c0 = [[MPSGraphCompilationDescriptor alloc] init];
    c0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed1.compilationDescriptor = c1;
    b->ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed0.compilationDescriptor = c0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fd[feeds[i]] = types[i];
    MPSGraphDevice *md = [MPSGraphDevice deviceWithMTLDevice:g_uvs_dev];
    @try {
        b->ex1 = [g compileWithDevice:md feeds:fd targetTensors:targets
                     targetOperations:nil compilationDescriptor:c1];
        b->ex0 = [g compileWithDevice:md feeds:fd targetTensors:targets
                     targetOperations:nil compilationDescriptor:c0];
    } @catch (NSException *ex) {
        (void)ex;
        b->g = nil;
        b->ex1 = nil;
        b->ex0 = nil;
        return 0;
    }
    return b->ex1 != nil && b->ex0 != nil;
}

static MPSGraphTensorData *uvs_td(id<MTLBuffer> buf, NSArray<NSNumber *> *shape,
                                  MPSDataType t)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf shape:shape dataType:t];
}

static void uvs_bind_make(const uvs_graph *b, NSArray<MPSGraphTensorData *> *ins,
                          NSArray<MPSGraphTensorData *> *outs, uvs_bind *a)
{
    NSMutableDictionary *fd = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0u; i < b->feeds.count; i++) fd[b->feeds[i]] = ins[i];
    NSMutableDictionary *rd = [NSMutableDictionary dictionary];
    for (NSUInteger i = 0u; i < b->targets.count; i++) rd[b->targets[i]] = outs[i];
    a->feeds = fd;
    a->results = rd;
    NSMutableArray *i1 = [NSMutableArray array], *o1 = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex1.feedTensors) [i1 addObject:fd[t]];
    for (MPSGraphTensor *t in b->ex1.targetTensors) [o1 addObject:rd[t]];
    NSMutableArray *i0 = [NSMutableArray array], *o0 = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex0.feedTensors) [i0 addObject:fd[t]];
    for (MPSGraphTensor *t in b->ex0.targetTensors) [o0 addObject:rd[t]];
    a->in1 = i1;
    a->out1 = o1;
    a->in0 = i0;
    a->out0 = o0;
}

static void uvs_encode(MPSCommandBuffer *mcb, const uvs_graph *b,
                       const uvs_bind *a, uvs_cand c)
{
    if (c == UC_MPSG_EXL1) {
        [b->ex1 encodeToCommandBuffer:mcb inputsArray:a->in1 resultsArray:a->out1
                  executionDescriptor:nil];
    } else if (c == UC_MPSG_EXL0) {
        [b->ex0 encodeToCommandBuffer:mcb inputsArray:a->in0 resultsArray:a->out0
                  executionDescriptor:nil];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:(c == UC_MPSG_L1 ? b->ed1 : b->ed0)];
    }
}

static MPSGraphTensor *K(MPSGraph *g, double v)
{
    return [g constantWithScalar:v dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *KI(MPSGraph *g, int32_t v)
{
    return [g constantWithScalar:v dataType:MPSDataTypeInt32];
}

static MPSGraphTensor *KD(MPSGraph *g, const float *v, NSArray<NSNumber *> *shape,
                          size_t n)
{
    NSData *d = [NSData dataWithBytes:v length:n * sizeof(float)];
    return [g constantWithData:d shape:shape dataType:MPSDataTypeFloat32];
}

#define G_ADD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SUB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_MUL(a, b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_DIV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SEL(p, a, b)                                                           \
    [g selectWithPredicateTensor:(p) truePredicateTensor:(a)                   \
            falsePredicateTensor:(b) name:nil]
#define G_AND(a, b) [g logicalANDWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_GE(a, b)                                                               \
    [g greaterThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_LE(a, b)                                                               \
    [g lessThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_GT(a, b) [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define G_SQRT(a) [g squareRootWithTensor:(a) name:nil]
#define G_COS(a) [g cosWithTensor:(a) name:nil]
#define G_SIN(a) [g sinWithTensor:(a) name:nil]
#define G_FLOOR(a) [g floorWithTensor:(a) name:nil]
#define G_ABS(a) [g absoluteWithTensor:(a) name:nil]
#define G_SUMAX(a, ax) [g reductionSumWithTensor:(a) axis:(ax) name:nil]
#define G_TOI(a) [g castTensor:(a) toType:MPSDataTypeInt32 name:nil]
#define G_TOF(a) [g castTensor:(a) toType:MPSDataTypeFloat32 name:nil]
#define G_GATHER(t, i) [g gatherWithUpdatesTensor:(t) indicesTensor:(i) axis:0 batchDimensions:0 name:nil]
#define G_CLAMP(a, lo, hi)                                                       \
    [g clampWithTensor:(a) minValueTensor:(lo) maxValueTensor:(hi) name:nil]

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

typedef struct uvs_state uvs_state;
struct uvs_state {
    uvs_kind kind;
    uvs_cand best;
    uint32_t d0, d1, d2;
    bm_gpu_ultrasound *ctx;
    bm_ultrasound_das_params das;
    bm_ultrasound_cpwc_params cpwc;
    bm_ultrasound_stolt_params stolt;
    bm_ultrasound_westervelt_params wv;
    bm_ultrasound_doppler_params dop;
    bm_ultrasound_pat_params pat;

    id<MTLBuffer> in0, in1, in2;
    id<MTLBuffer> ours;
    id<MTLBuffer> base;
    size_t out_n;
    double *ref;

    float *ws;
    size_t ws_stride;
    float *aux;
    float *aux2;
    float twr[UVS_MAX_CHUNKS];

    int has_mps;
    uint32_t n_chunks;
    uint32_t chunk_rows;
    uvs_graph mg_pre, mg_main;
    uvs_bind mb_pre;
    uvs_bind mb_main[UVS_MAX_BINDS];
    uint32_t n_main;
    id<MTLBuffer> mbuf[UVS_MAX_BUFS];
    uint32_t n_mbuf;
    id<MTLBuffer> mout[UVS_MAX_CHUNKS];

    FFTSetup fft_t;
    FFTSetup fft_x;
};

static void uvs_release(void *v)
{
    if (v == NULL) return;
    @autoreleasepool {
        uvs_state *s = (uvs_state *)v;
        bm_gpu_ultrasound_free(s->ctx);
        free(s->ref);
        free(s->ws);
        free(s->aux);
        free(s->aux2);
        if (s->fft_t != NULL) vDSP_destroy_fftsetup(s->fft_t);
        if (s->fft_x != NULL) vDSP_destroy_fftsetup(s->fft_x);
        s->in0 = nil;
        s->in1 = nil;
        s->in2 = nil;
        s->ours = nil;
        s->base = nil;
        s->mg_pre.g = nil;
        s->mg_pre.ex0 = nil;
        s->mg_pre.ex1 = nil;
        s->mg_main.g = nil;
        s->mg_main.ex0 = nil;
        s->mg_main.ex1 = nil;
        s->mb_pre.feeds = nil;
        s->mb_pre.results = nil;
        s->mb_pre.in1 = s->mb_pre.out1 = s->mb_pre.in0 = s->mb_pre.out0 = nil;
        for (uint32_t i = 0u; i < UVS_MAX_BINDS; i++) {
            s->mb_main[i].feeds = nil;
            s->mb_main[i].results = nil;
            s->mb_main[i].in1 = s->mb_main[i].out1 = nil;
            s->mb_main[i].in0 = s->mb_main[i].out0 = nil;
        }
        for (uint32_t i = 0u; i < UVS_MAX_BUFS; i++) s->mbuf[i] = nil;
        for (uint32_t i = 0u; i < UVS_MAX_CHUNKS; i++) s->mout[i] = nil;
        free(s);
    }
}

// Rows [r0, r1) of n split across UVS_THREADS GCD workers.
static void uvs_par(uint32_t n, void (^body)(uint32_t r0, uint32_t r1, uint32_t t))
{
    uint32_t parts = n < UVS_THREADS ? (n > 0u ? n : 1u) : UVS_THREADS;
    dispatch_apply(parts, DISPATCH_APPLY_AUTO, ^(size_t t) {
      uint32_t a = (uint32_t)((uint64_t)n * t / parts);
      uint32_t b = (uint32_t)((uint64_t)n * (t + 1u) / parts);
      body(a, b, (uint32_t)t);
    });
}

// ===========================================================================
// Delay-and-sum and plane-wave compounding share one receive model
// ===========================================================================

typedef struct uvs_rx {
    uint32_t na, ne, ns, nz, nx;
    float c, fs, t0, fd, z0, dz, x0, dx, fnum;
} uvs_rx;

static uvs_rx uvs_rx_of_das(const bm_ultrasound_das_params *p)
{
    uvs_rx r = {1u, p->n_elem, p->n_samp, p->nz, p->nx, p->c, p->fs, p->t0,
                p->f_demod, p->z0, p->dz, p->x0, p->dx, p->f_number};
    return r;
}

static uvs_rx uvs_rx_of_cpwc(const bm_ultrasound_cpwc_params *p)
{
    uvs_rx r = {p->n_angles, p->n_elem, p->n_samp, p->nz, p->nx, p->c, p->fs, p->t0,
                p->f_demod, p->z0, p->dz, p->x0, p->dx, p->f_number};
    return r;
}

// Geometry: a 0.3 mm pitch array, the image spanning the aperture from 5 mm
// to 45 mm deep, Gaussian-envelope point echoes demodulated at 5 MHz plus
// noise, all from one seed.
static void uvs_rx_scene(const uvs_rx *r, const float *ang, float *iq, float *ex)
{
    const double pitch = 3.0e-4;
    for (uint32_t e = 0u; e < r->ne; e++) {
        ex[e] = (float)(((double)e - 0.5 * (double)(r->ne - 1u)) * pitch);
    }
    uint32_t seed = 0x203u;
    const uint32_t n_scat = 24u;
    double sx[24], sz[24], sa[24];
    for (uint32_t k = 0u; k < n_scat; k++) {
        sx[k] = (double)r->x0 + uvs_randu(&seed) * (double)r->nx * r->dx;
        sz[k] = (double)r->z0 + (0.05 + 0.9 * uvs_randu(&seed)) * (double)r->nz * r->dz;
        sa[k] = 0.3 + 0.7 * uvs_randu(&seed);
    }
    const double sig = 6.0 / (double)r->fs;
    for (uint32_t a = 0u; a < r->na; a++) {
        double th = ang != NULL ? (double)ang[a] : 0.0;
        for (uint32_t e = 0u; e < r->ne; e++) {
            float *ch = iq + ((size_t)a * r->ne + e) * r->ns * 2u;
            for (uint32_t t = 0u; t < r->ns; t++) {
                ch[2u * t] = (float)(0.01 * (uvs_randu(&seed) - 0.5));
                ch[2u * t + 1u] = (float)(0.01 * (uvs_randu(&seed) - 0.5));
            }
            for (uint32_t k = 0u; k < n_scat; k++) {
                double rr = sqrt((sx[k] - ex[e]) * (sx[k] - ex[e]) + sz[k] * sz[k]);
                double tau = (sz[k] * cos(th) + sx[k] * sin(th) + rr) / (double)r->c;
                double ph = -2.0 * UVS_PI * (double)r->fd * tau;
                double cph = cos(ph), sph = sin(ph);
                double tc = tau * (double)r->fs;
                int32_t lo = (int32_t)floor(tc - 6.0 * 6.0), hi = (int32_t)ceil(tc + 36.0);
                if (lo < 0) lo = 0;
                if (hi > (int32_t)r->ns) hi = (int32_t)r->ns;
                for (int32_t t = lo; t < hi; t++) {
                    double u = ((double)t / (double)r->fs - tau) / sig;
                    double am = sa[k] * exp(-0.5 * u * u);
                    ch[2u * (uint32_t)t] += (float)(am * cph);
                    ch[2u * (uint32_t)t + 1u] += (float)(am * sph);
                }
            }
        }
    }
}

static uint32_t uvs_rx_samples(uint32_t nz, uint32_t nx, double z0, double dz,
                               double x0, double dx, uint32_t ne, double maxang,
                               double c, double fs)
{
    double zmax = z0 + (double)nz * dz;
    double xa = fmax(fabs(x0), fabs(x0 + nx * dx));
    double ea = 0.5 * (double)ne * 3.0e-4;
    double far = sqrt((xa + ea) * (xa + ea) + zmax * zmax);
    double t = (zmax * 1.0 + xa * sin(maxang) + far) / c;
    return (uint32_t)ceil(t * fs) + 64u;
}

// Hann-windowed linear-interpolation DAS of one angle at one pixel (double).
static void uvs_ref_rx_pixel(const uvs_rx *r, const float *iq_a, const float *ex,
                             double ca, double sa, double xf, double zf,
                             double *yr, double *yi)
{
    double ha = zf / (2.0 * r->fnum), ar = 0.0, ai = 0.0, ws = 0.0;
    for (uint32_t e = 0u; e < r->ne; e++) {
        double ddx = xf - (double)ex[e];
        if (fabs(ddx) > ha) continue;
        double tau = (zf * ca + xf * sa + sqrt(ddx * ddx + zf * zf)) / (double)r->c;
        double sm = (tau - (double)r->t0) * (double)r->fs;
        if (!(sm >= 0.0) || !(sm < (double)(r->ns - 1u))) continue;
        double fl = floor(sm), f = sm - fl;
        const float *q = iq_a + (size_t)e * r->ns * 2u + 2u * (uint32_t)fl;
        double vr = q[0] + f * ((double)q[2] - q[0]);
        double vi = q[1] + f * ((double)q[3] - q[1]);
        double ph = 2.0 * UVS_PI * (double)r->fd * tau;
        double w = 0.5 + 0.5 * cos(UVS_PI * ddx / ha);
        ar += w * (vr * cos(ph) - vi * sin(ph));
        ai += w * (vr * sin(ph) + vi * cos(ph));
        ws += w;
    }
    *yr = ws > 0.0 ? ar / ws : 0.0;
    *yi = ws > 0.0 ? ai / ws : 0.0;
}

static void uvs_ref_rx(const uvs_rx *r, const float *iq, const float *ang,
                       const float *ex, double *out)
{
    uvs_par(r->nz, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      for (uint32_t iz = r0; iz < r1; iz++) {
          double zf = (double)r->z0 + (double)iz * r->dz;
          for (uint32_t ix = 0u; ix < r->nx; ix++) {
              double xf = (double)r->x0 + (double)ix * r->dx, tr = 0.0, ti = 0.0;
              for (uint32_t a = 0u; a < r->na; a++) {
                  double th = ang != NULL ? (double)ang[a] : 0.0, yr, yi;
                  uvs_ref_rx_pixel(r, iq + (size_t)a * r->ne * r->ns * 2u, ex, cos(th),
                                   sin(th), xf, zf, &yr, &yi);
                  tr += yr;
                  ti += yi;
              }
              out[2u * ((size_t)iz * r->nx + ix)] = tr;
              out[2u * ((size_t)iz * r->nx + ix) + 1u] = ti;
          }
      }
    });
}

// Zero-malloc scalar float baseline on 10 GCD workers.
static void uvs_gcd_rx(const uvs_rx *r, const float *iq, const float *ca_t,
                       const float *sa_t, const float *ex, float *out)
{
    uvs_par(r->nz, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      const float tp = 6.28318530718f;
      for (uint32_t iz = r0; iz < r1; iz++) {
          float zf = r->z0 + (float)iz * r->dz;
          float ha = zf / (2.0f * r->fnum);
          for (uint32_t ix = 0u; ix < r->nx; ix++) {
              float xf = r->x0 + (float)ix * r->dx, tr = 0.0f, ti = 0.0f;
              for (uint32_t a = 0u; a < r->na; a++) {
                  const float *iq_a = iq + (size_t)a * r->ne * r->ns * 2u;
                  float txd = zf * ca_t[a] + xf * sa_t[a];
                  float ar = 0.0f, ai = 0.0f, ws = 0.0f;
                  for (uint32_t e = 0u; e < r->ne; e++) {
                      float ddx = xf - ex[e];
                      if (fabsf(ddx) > ha) continue;
                      float tau = (txd + sqrtf(ddx * ddx + zf * zf)) / r->c;
                      float sm = (tau - r->t0) * r->fs;
                      if (!(sm >= 0.0f) || !(sm < (float)(r->ns - 1u))) continue;
                      float fl = floorf(sm), f = sm - fl;
                      const float *q = iq_a + (size_t)e * r->ns * 2u + 2u * (uint32_t)fl;
                      float vr = q[0] + f * (q[2] - q[0]);
                      float vi = q[1] + f * (q[3] - q[1]);
                      float cyc = r->fd * tau;
                      cyc -= floorf(cyc);
                      float sn = sinf(tp * cyc), cs = cosf(tp * cyc);
                      float w = 0.5f + 0.5f * cosf(3.14159265f * ddx / ha);
                      ar += w * (vr * cs - vi * sn);
                      ai += w * (vr * sn + vi * cs);
                      ws += w;
                  }
                  if (ws > 0.0f) {
                      tr += ar / ws;
                      ti += ai / ws;
                  }
              }
              out[2u * ((size_t)iz * r->nx + ix)] = tr;
              out[2u * ((size_t)iz * r->nx + ix) + 1u] = ti;
          }
      }
    });
}

// vForce baseline: per (row, angle, element) the geometry, phase and window
// for a whole image row go through vDSP and vForce; the gather stays scalar.
// Workspace per worker: 10 rows of nx floats.
static void uvs_acc_rx(const uvs_rx *r, const float *iq, const float *ca_t,
                       const float *sa_t, const float *ex, const float *xs,
                       float *ws_all, size_t ws_stride, float *out)
{
    uvs_par(r->nz, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      const vDSP_Length n = r->nx;
      const int nn = (int)r->nx;
      float *w = ws_all + (size_t)t * ws_stride;
      float *ddx = w, *rr = w + n, *tau = w + 2u * n, *sm = w + 3u * n;
      float *cyc = w + 4u * n, *sn = w + 5u * n, *cs = w + 6u * n;
      float *ap = w + 7u * n, *acc = w + 8u * n, *wsum = w + 10u * n;
      for (uint32_t iz = r0; iz < r1; iz++) {
          float zf = r->z0 + (float)iz * r->dz, z2 = zf * zf;
          float ha = zf / (2.0f * r->fnum), inv_ha = 1.0f / ha;
          float *orow = out + (size_t)iz * r->nx * 2u;
          memset(orow, 0, (size_t)r->nx * 8u);
          for (uint32_t a = 0u; a < r->na; a++) {
              const float *iq_a = iq + (size_t)a * r->ne * r->ns * 2u;
              memset(acc, 0, (size_t)n * 8u);
              memset(wsum, 0, (size_t)n * 4u);
              float tz = zf * ca_t[a];
              for (uint32_t e = 0u; e < r->ne; e++) {
                  float m_ex = -ex[e];
                  vDSP_vsadd(xs, 1, &m_ex, ddx, 1, n);
                  vDSP_vsq(ddx, 1, rr, 1, n);
                  vDSP_vsadd(rr, 1, &z2, rr, 1, n);
                  vvsqrtf(rr, rr, &nn);
                  vDSP_vsma(xs, 1, &sa_t[a], rr, 1, tau, 1, n);
                  float inv_c = 1.0f / r->c;
                  vDSP_vsadd(tau, 1, &tz, tau, 1, n);
                  vDSP_vsmul(tau, 1, &inv_c, tau, 1, n);
                  float mt0 = -r->t0;
                  vDSP_vsadd(tau, 1, &mt0, sm, 1, n);
                  vDSP_vsmul(sm, 1, &r->fs, sm, 1, n);
                  vDSP_vsmul(tau, 1, &r->fd, cyc, 1, n);
                  vvfloorf(sn, cyc, &nn);
                  vDSP_vsub(sn, 1, cyc, 1, cyc, 1, n);
                  float two_pi = 6.28318530718f;
                  vDSP_vsmul(cyc, 1, &two_pi, cyc, 1, n);
                  vvsincosf(sn, cs, cyc, &nn);
                  vDSP_vsmul(ddx, 1, &inv_ha, ap, 1, n);
                  vvcospif(ap, ap, &nn);
                  const float *ch = iq_a + (size_t)e * r->ns * 2u;
                  for (uint32_t ix = 0u; ix < r->nx; ix++) {
                      if (fabsf(ddx[ix]) > ha) continue;
                      float s = sm[ix];
                      if (!(s >= 0.0f) || !(s < (float)(r->ns - 1u))) continue;
                      float fl = floorf(s), f = s - fl;
                      const float *q = ch + 2u * (uint32_t)fl;
                      float vr = q[0] + f * (q[2] - q[0]);
                      float vi = q[1] + f * (q[3] - q[1]);
                      float wt = 0.5f + 0.5f * ap[ix];
                      acc[2u * ix] += wt * (vr * cs[ix] - vi * sn[ix]);
                      acc[2u * ix + 1u] += wt * (vr * sn[ix] + vi * cs[ix]);
                      wsum[ix] += wt;
                  }
              }
              for (uint32_t ix = 0u; ix < r->nx; ix++) {
                  if (wsum[ix] > 0.0f) {
                      orow[2u * ix] += acc[2u * ix] / wsum[ix];
                      orow[2u * ix + 1u] += acc[2u * ix + 1u] / wsum[ix];
                  }
              }
          }
      }
    });
}

// One-angle receive graph over a block of R rows: inputs channel data
// [ne * ns * 2], the block's depths [R, 1, 1], (cos, sin) of the angle [2]
// and the running sum [R, nx, 2]; output the running sum plus this angle.
static int uvs_build_rx_graph(uvs_state *s, const uvs_rx *r, const float *ex,
                              uint32_t R)
{
    @autoreleasepool {
        const uint32_t ne = r->ne, ns = r->ns, nx = r->nx;
        float *xs = (float *)malloc((size_t)nx * 4u);
        float *exs = (float *)malloc((size_t)ne * 4u);
        int32_t *eo = (int32_t *)malloc((size_t)ne * 4u);
        if (xs == NULL || exs == NULL || eo == NULL) {
            free(xs);
            free(exs);
            free(eo);
            return 0;
        }
        for (uint32_t i = 0u; i < nx; i++) xs[i] = r->x0 + (float)i * r->dx;
        for (uint32_t e = 0u; e < ne; e++) {
            exs[e] = ex[e];
            eo[e] = (int32_t)(e * ns * 2u);
        }
        int ok = 0;
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tiq = [g placeholderWithShape:@[@(ne * ns * 2u)]
                                                 dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tz = [g placeholderWithShape:@[@(R), @1, @1]
                                                dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *ttr = [g placeholderWithShape:@[@2]
                                                 dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tacc = [g placeholderWithShape:@[@(R), @(nx), @2]
                                                  dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *cx = KD(g, xs, @[@1, @(nx), @1], nx);
            MPSGraphTensor *cex = KD(g, exs, @[@1, @1, @(ne)], ne);
            NSData *eod = [NSData dataWithBytes:eo length:(size_t)ne * 4u];
            MPSGraphTensor *ceo = [g constantWithData:eod shape:@[@1, @1, @(ne)]
                                             dataType:MPSDataTypeInt32];
            MPSGraphTensor *ca = [g sliceTensor:ttr dimension:0 start:0 length:1 name:nil];
            MPSGraphTensor *sa = [g sliceTensor:ttr dimension:0 start:1 length:1 name:nil];
            MPSGraphTensor *ddx = G_SUB(cx, cex);
            MPSGraphTensor *rr = G_SQRT(G_ADD(G_MUL(ddx, ddx), G_MUL(tz, tz)));
            MPSGraphTensor *txd = G_ADD(G_MUL(tz, ca), G_MUL(cx, sa));
            MPSGraphTensor *tau = G_DIV(G_ADD(txd, rr), K(g, r->c));
            MPSGraphTensor *sm = G_MUL(G_SUB(tau, K(g, r->t0)), K(g, r->fs));
            MPSGraphTensor *ha = G_DIV(tz, K(g, 2.0 * r->fnum));
            MPSGraphTensor *valid = G_AND(G_AND(G_GE(sm, K(g, 0.0)), G_LT(sm, K(g, (double)(ns - 1u)))),
                                        G_LE(G_ABS(ddx), ha));
            MPSGraphTensor *scl = G_CLAMP(sm, K(g, 0.0), K(g, (double)(ns - 2u)));
            MPSGraphTensor *fl = G_FLOOR(scl);
            MPSGraphTensor *f = G_SUB(scl, fl);
            MPSGraphTensor *idx = G_ADD(ceo, G_MUL(G_TOI(fl), KI(g, 2)));
            MPSGraphTensor *r0 = G_GATHER(tiq, idx);
            MPSGraphTensor *i0 = G_GATHER(tiq, G_ADD(idx, KI(g, 1)));
            MPSGraphTensor *r1 = G_GATHER(tiq, G_ADD(idx, KI(g, 2)));
            MPSGraphTensor *i1 = G_GATHER(tiq, G_ADD(idx, KI(g, 3)));
            MPSGraphTensor *vr = G_ADD(r0, G_MUL(f, G_SUB(r1, r0)));
            MPSGraphTensor *vi = G_ADD(i0, G_MUL(f, G_SUB(i1, i0)));
            MPSGraphTensor *cyc = G_MUL(tau, K(g, r->fd));
            MPSGraphTensor *ph = G_MUL(G_SUB(cyc, G_FLOOR(cyc)), K(g, 2.0 * UVS_PI));
            MPSGraphTensor *cs = G_COS(ph), *sn = G_SIN(ph);
            MPSGraphTensor *w = G_ADD(K(g, 0.5), G_MUL(K(g, 0.5), G_COS(G_MUL(G_DIV(ddx, ha), K(g, UVS_PI)))));
            w = G_SEL(valid, w, K(g, 0.0));
            MPSGraphTensor *qr = G_MUL(w, G_SUB(G_MUL(vr, cs), G_MUL(vi, sn)));
            MPSGraphTensor *qi = G_MUL(w, G_ADD(G_MUL(vr, sn), G_MUL(vi, cs)));
            MPSGraphTensor *sw = G_SUMAX(w, 2);
            MPSGraphTensor *pos = G_GT(sw, K(g, 0.0));
            MPSGraphTensor *den = G_SEL(pos, sw, K(g, 1.0));
            MPSGraphTensor *yr = G_SEL(pos, G_DIV(G_SUMAX(qr, 2), den), K(g, 0.0));
            MPSGraphTensor *yi = G_SEL(pos, G_DIV(G_SUMAX(qi, 2), den), K(g, 0.0));
            MPSGraphTensor *y = [g concatTensors:@[yr, yi] dimension:2 name:nil];
            MPSGraphTensor *out = G_ADD(tacc, y);
            MPSGraphShapedType *t_iq = [[MPSGraphShapedType alloc]
                initWithShape:@[@(ne * ns * 2u)] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *t_z = [[MPSGraphShapedType alloc]
                initWithShape:@[@(R), @1, @1] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *t_tr = [[MPSGraphShapedType alloc]
                initWithShape:@[@2] dataType:MPSDataTypeFloat32];
            MPSGraphShapedType *t_acc = [[MPSGraphShapedType alloc]
                initWithShape:@[@(R), @(nx), @2] dataType:MPSDataTypeFloat32];
            ok = uvs_graph_compile(&s->mg_main, g, @[tiq, tz, ttr, tacc],
                                   @[t_iq, t_z, t_tr, t_acc], @[out]);
        } @catch (NSException *ex) {
            (void)ex;
            ok = 0;
        }
        free(xs);
        free(exs);
        free(eo);
        return ok;
    }
}

// Binds: per row block k and angle a, inputs (iq_a, z_k, trig_a, acc) and
// output acc'. Angles ping-pong between two sums per block; the first angle
// reads a zero buffer.
static int uvs_setup_rx_mps(uvs_state *s, const uvs_rx *r, const float *iq,
                            const float *ang, const float *ex)
{
    const uint64_t per_row = (uint64_t)r->nx * r->ne;
    uint32_t R = r->nz;
    while (R > 1u && ((uint64_t)R * per_row > UVS_CHUNK_ELEMS || r->nz % R != 0u)) R--;
    uint32_t nchunks = r->nz / R;
    if (nchunks > UVS_MAX_CHUNKS || (uint64_t)nchunks * r->na > UVS_MAX_BINDS ||
        2u * r->na + 1u + 3u * nchunks > UVS_MAX_BUFS) {
        return 0;
    }
    if (!uvs_build_rx_graph(s, r, ex, R)) return 0;
    s->chunk_rows = R;
    s->n_chunks = nchunks;
    uint32_t nb = 0u;
    // Per-angle channel copies, depths per block, trig per angle, zero sum.
    id<MTLBuffer> iqa[BM_ULTRASOUND_MAX_ANGLES];
    id<MTLBuffer> trig[BM_ULTRASOUND_MAX_ANGLES];
    const size_t ch_bytes = (size_t)r->ne * r->ns * 8u;
    for (uint32_t a = 0u; a < r->na; a++) {
        iqa[a] = uvs_alloc(ch_bytes);
        trig[a] = uvs_alloc(8u);
        if (iqa[a] == nil || trig[a] == nil) return 0;
        memcpy(iqa[a].contents, iq + (size_t)a * r->ne * r->ns * 2u, ch_bytes);
        float th = ang != NULL ? ang[a] : 0.0f;
        ((float *)trig[a].contents)[0] = cosf(th);
        ((float *)trig[a].contents)[1] = sinf(th);
        s->mbuf[nb++] = iqa[a];
        s->mbuf[nb++] = trig[a];
    }
    id<MTLBuffer> zero = uvs_alloc((size_t)R * r->nx * 8u);
    if (zero == nil) return 0;
    memset(zero.contents, 0, zero.length);
    s->mbuf[nb++] = zero;
    NSArray *sh_iq = @[@(r->ne * r->ns * 2u)], *sh_z = @[@(R), @1, @1];
    NSArray *sh_acc = @[@(R), @(r->nx), @2];
    s->n_main = 0u;
    for (uint32_t k = 0u; k < nchunks; k++) {
        id<MTLBuffer> zb = uvs_alloc((size_t)R * 4u);
        id<MTLBuffer> acc0 = uvs_alloc((size_t)R * r->nx * 8u);
        id<MTLBuffer> acc1 = uvs_alloc((size_t)R * r->nx * 8u);
        if (zb == nil || acc0 == nil || acc1 == nil) {
            return 0;
        }
        for (uint32_t i = 0u; i < R; i++) {
            ((float *)zb.contents)[i] = r->z0 + (float)(k * R + i) * r->dz;
        }
        s->mbuf[nb++] = zb;
        s->mbuf[nb++] = acc0;
        s->mbuf[nb++] = acc1;
        id<MTLBuffer> prev = zero;
        for (uint32_t a = 0u; a < r->na; a++) {
            id<MTLBuffer> dst = (a & 1u) ? acc1 : acc0;
            uvs_bind_make(&s->mg_main,
                          @[uvs_td(iqa[a], sh_iq, MPSDataTypeFloat32),
                            uvs_td(zb, sh_z, MPSDataTypeFloat32),
                            uvs_td(trig[a], @[@2], MPSDataTypeFloat32),
                            uvs_td(prev, sh_acc, MPSDataTypeFloat32)],
                          @[uvs_td(dst, sh_acc, MPSDataTypeFloat32)],
                          &s->mb_main[s->n_main++]);
            prev = dst;
        }
        s->mout[k] = prev;
    }
    s->n_mbuf = nb;
    return 1;
}

// ===========================================================================
// Stolt migration
// ===========================================================================

static uint32_t uvs_log2(uint32_t v)
{
    uint32_t b = 0u;
    while ((1u << b) < v) b++;
    return b;
}

// Remap of one kx column: spectrum col (interleaved, length nt) to out.
static void uvs_stolt_remap(const float *col, float *out, uint32_t nt, uint32_t kx,
                            uint32_t nx, double rho2, int jac_on)
{
    double jx = kx < nx / 2u ? (double)kx : (double)kx - (double)nx;
    double q = rho2 * jx * jx;
    double lim = (double)(nt / 2u) - 1.0;
    for (uint32_t m = 0u; m < nt; m++) {
        double mm = m < nt / 2u ? (double)m : (double)m - (double)nt;
        float vr = 0.0f, vi = 0.0f;
        if (mm != 0.0 && mm * mm >= q) {
            double b = mm + q / mm;
            if (fabs(b) <= lim) {
                double fl = floor(b);
                float f = (float)(b - fl);
                uint32_t ia = (uint32_t)(int32_t)fl & (nt - 1u);
                uint32_t ib = (ia + 1u) & (nt - 1u);
                float w = jac_on ? (float)(1.0 - q / (mm * mm)) : 1.0f;
                vr = w * (col[2u * ia] + f * (col[2u * ib] - col[2u * ia]));
                vi = w * (col[2u * ia + 1u] + f * (col[2u * ib + 1u] - col[2u * ia + 1u]));
            }
        }
        out[2u * m] = vr;
        out[2u * m + 1u] = vi;
    }
}

// Iterative radix-2 FFT on interleaved data with a precomputed twiddle table
// tw[k] = exp(-2 pi i k / nmax), k < nmax / 2.
static void uvs_fft(float *d, uint32_t n, const float *tw, uint32_t nmax, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = d[2u * i], ti = d[2u * i + 1u];
            d[2u * i] = d[2u * j];
            d[2u * i + 1u] = d[2u * j + 1u];
            d[2u * j] = tr;
            d[2u * j + 1u] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t step = nmax / len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < len / 2u; k++) {
                float wr = tw[2u * k * step], wi = tw[2u * k * step + 1u];
                if (inv) wi = -wi;
                float *a = d + 2u * (i + k), *b = d + 2u * (i + k + len / 2u);
                float vr = b[0] * wr - b[1] * wi, vi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - vr;
                b[1] = a[1] - vi;
                a[0] += vr;
                a[1] += vi;
            }
        }
    }
}

static void uvs_fft_d(double *d, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = d[2u * i], ti = d[2u * i + 1u];
            d[2u * i] = d[2u * j];
            d[2u * i + 1u] = d[2u * j + 1u];
            d[2u * j] = tr;
            d[2u * j + 1u] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        for (uint32_t k = 0u; k < len / 2u; k++) {
            double ang = (inv ? 2.0 : -2.0) * UVS_PI * (double)k / (double)len;
            double wr = cos(ang), wi = sin(ang);
            for (uint32_t i = 0u; i < n; i += len) {
                double *a = d + 2u * (i + k), *b = d + 2u * (i + k + len / 2u);
                double vr = b[0] * wr - b[1] * wi, vi = b[0] * wi + b[1] * wr;
                b[0] = a[0] - vr;
                b[1] = a[1] - vi;
                a[0] += vr;
                a[1] += vi;
            }
        }
    }
}

static void uvs_ref_stolt(const bm_ultrasound_stolt_params *p, const float *rf,
                          double *out)
{
    const uint32_t nt = p->nt, nx = p->nx;
    const double rho = (double)nt * p->c / (2.0 * nx * (double)p->dx * p->fs);
    const double rho2 = rho * rho;
    uvs_par(p->n_frames, ^(uint32_t f0, uint32_t f1, uint32_t t) {
      (void)t;
      double *a = (double *)calloc((size_t)nt * nx * 2u, sizeof(double));
      double *col = (double *)calloc((size_t)2u * (nt > nx ? nt : nx), sizeof(double));
      double *q = (double *)calloc((size_t)2u * nt, sizeof(double));
      if (a == NULL || col == NULL || q == NULL) {
          free(a);
          free(col);
          free(q);
          return;
      }
      for (uint32_t f = f0; f < f1; f++) {
          const float *x = rf + (size_t)f * nt * nx;
          for (uint32_t t2 = 0u; t2 < nt; t2++) {
              double *row = a + 2u * (size_t)t2 * nx;
              for (uint32_t j = 0u; j < nx; j++) {
                  row[2u * j] = x[(size_t)t2 * nx + j];
                  row[2u * j + 1u] = 0.0;
              }
              uvs_fft_d(row, nx, 0);
          }
          for (uint32_t kx = 0u; kx < nx; kx++) {
              for (uint32_t t2 = 0u; t2 < nt; t2++) {
                  col[2u * t2] = a[2u * ((size_t)t2 * nx + kx)];
                  col[2u * t2 + 1u] = a[2u * ((size_t)t2 * nx + kx) + 1u];
              }
              uvs_fft_d(col, nt, 0);
              double jx = kx < nx / 2u ? (double)kx : (double)kx - nx;
              double qq = rho2 * jx * jx;
              for (uint32_t m = 0u; m < nt; m++) {
                  double mm = m < nt / 2u ? (double)m : (double)m - nt, vr = 0.0, vi = 0.0;
                  if (mm != 0.0 && mm * mm >= qq) {
                      double b = mm + qq / mm;
                      if (fabs(b) <= (double)(nt / 2u) - 1.0) {
                          double fl = floor(b), fr = b - fl;
                          uint32_t ia = (uint32_t)(int32_t)fl & (nt - 1u), ib = (ia + 1u) & (nt - 1u);
                          double w = 1.0 - qq / (mm * mm);
                          vr = w * (col[2u * ia] + fr * (col[2u * ib] - col[2u * ia]));
                          vi = w * (col[2u * ia + 1u] + fr * (col[2u * ib + 1u] - col[2u * ia + 1u]));
                      }
                  }
                  q[2u * m] = vr;
                  q[2u * m + 1u] = vi;
              }
              uvs_fft_d(q, nt, 1);
              for (uint32_t t2 = 0u; t2 < nt; t2++) {
                  a[2u * ((size_t)t2 * nx + kx)] = q[2u * t2];
                  a[2u * ((size_t)t2 * nx + kx) + 1u] = q[2u * t2 + 1u];
              }
          }
          for (uint32_t t2 = 0u; t2 < nt; t2++) {
              double *row = a + 2u * (size_t)t2 * nx;
              uvs_fft_d(row, nx, 1);
              for (uint32_t j = 0u; j < nx; j++) {
                  size_t o = ((size_t)f * nt + t2) * nx + j;
                  out[2u * o] = row[2u * j] / ((double)nt * nx);
                  out[2u * o + 1u] = row[2u * j + 1u] / ((double)nt * nx);
              }
          }
      }
      free(a);
      free(col);
      free(q);
    });
}

static void uvs_gcd_stolt(uvs_state *s, const float *rf, float *img)
{
    const bm_ultrasound_stolt_params *p = &s->stolt;
    const uint32_t nt = p->nt, nx = p->nx, nf = p->n_frames;
    const uint32_t nmax = nt > nx ? nt : nx;
    const double rho = (double)nt * p->c / (2.0 * nx * (double)p->dx * p->fs);
    const double rho2 = rho * rho;
    const float *tw = s->aux;
    uvs_par(nf * nt, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      for (uint32_t li = r0; li < r1; li++) {
          float *row = img + (size_t)li * nx * 2u;
          const float *x = rf + (size_t)li * nx;
          for (uint32_t j = 0u; j < nx; j++) {
              row[2u * j] = x[j];
              row[2u * j + 1u] = 0.0f;
          }
          uvs_fft(row, nx, tw, nmax, 0);
      }
    });
    uvs_par(nf * nx, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *col = s->ws + (size_t)t * s->ws_stride, *q = col + 2u * nt;
      for (uint32_t li = r0; li < r1; li++) {
          uint32_t f = li / nx, kx = li % nx;
          float *im = img + (size_t)f * nt * nx * 2u;
          for (uint32_t t2 = 0u; t2 < nt; t2++) {
              col[2u * t2] = im[2u * ((size_t)t2 * nx + kx)];
              col[2u * t2 + 1u] = im[2u * ((size_t)t2 * nx + kx) + 1u];
          }
          uvs_fft(col, nt, tw, nmax, 0);
          uvs_stolt_remap(col, q, nt, kx, nx, rho2, 1);
          uvs_fft(q, nt, tw, nmax, 1);
          for (uint32_t t2 = 0u; t2 < nt; t2++) {
              im[2u * ((size_t)t2 * nx + kx)] = q[2u * t2];
              im[2u * ((size_t)t2 * nx + kx) + 1u] = q[2u * t2 + 1u];
          }
      }
    });
    const float sc = 1.0f / ((float)nt * (float)nx);
    uvs_par(nf * nt, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      for (uint32_t li = r0; li < r1; li++) {
          float *row = img + (size_t)li * nx * 2u;
          uvs_fft(row, nx, tw, nmax, 1);
          for (uint32_t j = 0u; j < 2u * nx; j++) row[j] *= sc;
      }
    });
}

static void uvs_acc_stolt(uvs_state *s, const float *rf, float *img)
{
    const bm_ultrasound_stolt_params *p = &s->stolt;
    const uint32_t nt = p->nt, nx = p->nx, nf = p->n_frames;
    const vDSP_Length lx = uvs_log2(nx), lt = uvs_log2(nt);
    const double rho = (double)nt * p->c / (2.0 * nx * (double)p->dx * p->fs);
    const double rho2 = rho * rho;
    FFTSetup fs_x = s->fft_x, fs_t = s->fft_t;
    uvs_par(nf * nt, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *re = s->ws + (size_t)t * s->ws_stride, *imv = re + nx;
      DSPSplitComplex z = {re, imv};
      for (uint32_t li = r0; li < r1; li++) {
          memcpy(re, rf + (size_t)li * nx, (size_t)nx * 4u);
          memset(imv, 0, (size_t)nx * 4u);
          vDSP_fft_zip(fs_x, &z, 1, lx, FFT_FORWARD);
          vDSP_ztoc(&z, 1, (DSPComplex *)(img + (size_t)li * nx * 2u), 2, nx);
      }
    });
    uvs_par(nf * nx, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *w = s->ws + (size_t)t * s->ws_stride;
      float *col = w, *q = w + 2u * nt, *re = w + 4u * nt, *imv = w + 5u * nt;
      DSPSplitComplex z = {re, imv};
      for (uint32_t li = r0; li < r1; li++) {
          uint32_t f = li / nx, kx = li % nx;
          float *im = img + (size_t)f * nt * nx * 2u;
          vDSP_ctoz((const DSPComplex *)(im + 2u * kx), (vDSP_Stride)(2u * nx), &z, 1, nt);
          vDSP_fft_zip(fs_t, &z, 1, lt, FFT_FORWARD);
          vDSP_ztoc(&z, 1, (DSPComplex *)col, 2, nt);
          uvs_stolt_remap(col, q, nt, kx, nx, rho2, 1);
          vDSP_ctoz((const DSPComplex *)q, 2, &z, 1, nt);
          vDSP_fft_zip(fs_t, &z, 1, lt, FFT_INVERSE);
          vDSP_ztoc(&z, 1, (DSPComplex *)(im + 2u * kx), (vDSP_Stride)(2u * nx), nt);
      }
    });
    const float sc = 1.0f / ((float)nt * (float)nx);
    uvs_par(nf * nt, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *re = s->ws + (size_t)t * s->ws_stride, *imv = re + nx;
      DSPSplitComplex z = {re, imv};
      for (uint32_t li = r0; li < r1; li++) {
          float *row = img + (size_t)li * nx * 2u;
          vDSP_ctoz((const DSPComplex *)row, 2, &z, 1, nx);
          vDSP_fft_zip(fs_x, &z, 1, lx, FFT_INVERSE);
          vDSP_vsmul(re, 1, &sc, re, 1, nx);
          vDSP_vsmul(imv, 1, &sc, imv, 1, nx);
          vDSP_ztoc(&z, 1, (DSPComplex *)row, 2, nx);
      }
    });
}

static int uvs_build_stolt_mps(uvs_state *s, const float *rf)
{
    const bm_ultrasound_stolt_params *p = &s->stolt;
    const uint32_t nt = p->nt, nx = p->nx, nf = p->n_frames;
    if ((uint64_t)nf * nt * nx * 8u * 12u > (1ull << 30)) return 0;
    const double rho = (double)nt * p->c / (2.0 * nx * (double)p->dx * p->fs);
    const double rho2 = rho * rho;
    const size_t n2 = (size_t)nt * nx;
    int32_t *ia = (int32_t *)malloc(n2 * 4u), *ib = (int32_t *)malloc(n2 * 4u);
    float *fr = (float *)malloc(n2 * 4u), *wt = (float *)malloc(n2 * 4u);
    int ok = 0;
    if (ia != NULL && ib != NULL && fr != NULL && wt != NULL) {
        for (uint32_t m = 0u; m < nt; m++) {
            double mm = m < nt / 2u ? (double)m : (double)m - nt;
            for (uint32_t kx = 0u; kx < nx; kx++) {
                double jx = kx < nx / 2u ? (double)kx : (double)kx - nx, q = rho2 * jx * jx;
                size_t o = (size_t)m * nx + kx;
                ia[o] = 0;
                ib[o] = 0;
                fr[o] = 0.0f;
                wt[o] = 0.0f;
                if (mm != 0.0 && mm * mm >= q) {
                    double b = mm + q / mm;
                    if (fabs(b) <= (double)(nt / 2u) - 1.0) {
                        double fl = floor(b);
                        ia[o] = (int32_t)((uint32_t)(int32_t)fl & (nt - 1u));
                        ib[o] = (int32_t)(((uint32_t)ia[o] + 1u) & (nt - 1u));
                        fr[o] = (float)(b - fl);
                        wt[o] = (float)(1.0 - q / (mm * mm));
                    }
                }
            }
        }
        @autoreleasepool {
            @try {
                MPSGraph *g = [[MPSGraph alloc] init];
                NSArray *sh = @[@(nf), @(nt), @(nx)];
                MPSGraphTensor *trf = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:nil];
                MPSGraphTensor *zc = [g complexTensorWithRealTensor:trf
                                                   imaginaryTensor:[g constantWithScalar:0.0 shape:sh dataType:MPSDataTypeFloat32]
                                                              name:nil];
                MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
                fd.inverse = NO;
                fd.scalingMode = MPSGraphFFTScalingModeNone;
                MPSGraphFFTDescriptor *id_d = [MPSGraphFFTDescriptor descriptor];
                id_d.inverse = YES;
                id_d.scalingMode = MPSGraphFFTScalingModeSize;
                MPSGraphTensor *sp = [g fastFourierTransformWithTensor:zc axes:@[@1, @2] descriptor:fd name:nil];
                MPSGraphTensor *sr = [g realPartOfTensor:sp name:nil];
                MPSGraphTensor *si = [g imaginaryPartOfTensor:sp name:nil];
                NSArray *sh2 = @[@1, @(nt), @(nx)];
                MPSGraphTensor *tia = [g broadcastTensor:[g constantWithData:[NSData dataWithBytes:ia length:n2 * 4u] shape:sh2 dataType:MPSDataTypeInt32] toShape:sh name:nil];
                MPSGraphTensor *tib = [g broadcastTensor:[g constantWithData:[NSData dataWithBytes:ib length:n2 * 4u] shape:sh2 dataType:MPSDataTypeInt32] toShape:sh name:nil];
                MPSGraphTensor *tfr = KD(g, fr, sh2, n2), *twt = KD(g, wt, sh2, n2);
                MPSGraphTensor *ar = [g gatherAlongAxis:1 withUpdatesTensor:sr indicesTensor:tia name:nil];
                MPSGraphTensor *br = [g gatherAlongAxis:1 withUpdatesTensor:sr indicesTensor:tib name:nil];
                MPSGraphTensor *ai = [g gatherAlongAxis:1 withUpdatesTensor:si indicesTensor:tia name:nil];
                MPSGraphTensor *bi = [g gatherAlongAxis:1 withUpdatesTensor:si indicesTensor:tib name:nil];
                MPSGraphTensor *qr = G_MUL(twt, G_ADD(ar, G_MUL(tfr, G_SUB(br, ar))));
                MPSGraphTensor *qi = G_MUL(twt, G_ADD(ai, G_MUL(tfr, G_SUB(bi, ai))));
                MPSGraphTensor *qc = [g complexTensorWithRealTensor:qr imaginaryTensor:qi name:nil];
                MPSGraphTensor *im = [g fastFourierTransformWithTensor:qc axes:@[@1, @2] descriptor:id_d name:nil];
                NSArray *sh4 = @[@(nf), @(nt), @(nx), @1];
                MPSGraphTensor *o = [g concatTensors:@[[g reshapeTensor:[g realPartOfTensor:im name:nil] withShape:sh4 name:nil],
                                                       [g reshapeTensor:[g imaginaryPartOfTensor:im name:nil] withShape:sh4 name:nil]]
                                           dimension:3 name:nil];
                MPSGraphShapedType *t_rf = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
                ok = uvs_graph_compile(&s->mg_main, g, @[trf], @[t_rf], @[o]);
                if (ok) {
                    s->mout[0] = uvs_alloc((size_t)nf * n2 * 8u);
                    ok = s->mout[0] != nil;
                }
                if (ok) {
                    uvs_bind_make(&s->mg_main, @[uvs_td(s->in0, sh, MPSDataTypeFloat32)],
                                  @[uvs_td(s->mout[0], @[@(nf), @(nt), @(nx), @2], MPSDataTypeFloat32)],
                                  &s->mb_main[0]);
                    s->n_main = 1u;
                    s->n_chunks = 1u;
                }
            } @catch (NSException *ex) {
                (void)ex;
                ok = 0;
            }
        }
    }
    (void)rf;
    free(ia);
    free(ib);
    free(fr);
    free(wt);
    return ok;
}

// ===========================================================================
// Westervelt
// ===========================================================================

typedef struct uvs_wvk {
    float c2, k2, dt2, idt, delta, i12h2, h2;
} uvs_wvk;

static uvs_wvk uvs_wv_consts(const bm_ultrasound_westervelt_params *p)
{
    uvs_wvk k;
    double c2 = (double)p->c * p->c;
    k.c2 = (float)c2;
    k.k2 = (float)(2.0 * p->beta / (p->rho * c2));
    k.dt2 = (float)((double)p->dt * p->dt);
    k.idt = (float)(1.0 / p->dt);
    k.delta = p->delta;
    k.i12h2 = (float)(1.0 / (12.0 * (double)p->h * p->h));
    k.h2 = (float)((double)p->h * p->h);
    return k;
}

static void uvs_wv_scene(const bm_ultrasound_westervelt_params *p, float *f)
{
    uint32_t seed = 0x2031u;
    for (size_t i = 0u; i < (size_t)p->nz * p->nx; i++) f[i] = 0.0f;
    for (int k = 0; k < 6; k++) {
        double cz = (0.25 + 0.5 * uvs_randu(&seed)) * p->nz;
        double cx = (0.25 + 0.5 * uvs_randu(&seed)) * p->nx;
        double a = 4.0e5 * (0.5 + uvs_randu(&seed));
        for (uint32_t iz = 0u; iz < p->nz; iz++) {
            for (uint32_t ix = 0u; ix < p->nx; ix++) {
                double r2 = (iz - cz) * (iz - cz) + (ix - cx) * (ix - cx);
                if (r2 < 400.0) f[(size_t)iz * p->nx + ix] += (float)(a * exp(-r2 / 12.0));
            }
        }
    }
}

static inline double uvs_wv_atd(const double *f, uint32_t nx, uint32_t nz, int iz, int ix)
{
    double sg = 1.0;
    if (ix == -1 || ix == (int)nx || iz == -1 || iz == (int)nz) return 0.0;
    if (ix == -2) { ix = 0; sg = -sg; }
    if (ix == (int)nx + 1) { ix = (int)nx - 1; sg = -sg; }
    if (iz == -2) { iz = 0; sg = -sg; }
    if (iz == (int)nz + 1) { iz = (int)nz - 1; sg = -sg; }
    return sg * f[(size_t)iz * nx + (uint32_t)ix];
}

static inline float uvs_wv_atf(const float *f, uint32_t nx, uint32_t nz, int iz, int ix)
{
    float sg = 1.0f;
    if (ix == -1 || ix == (int)nx || iz == -1 || iz == (int)nz) return 0.0f;
    if (ix == -2) { ix = 0; sg = -sg; }
    if (ix == (int)nx + 1) { ix = (int)nx - 1; sg = -sg; }
    if (iz == -2) { iz = 0; sg = -sg; }
    if (iz == (int)nz + 1) { iz = (int)nz - 1; sg = -sg; }
    return sg * f[(size_t)iz * nx + (uint32_t)ix];
}

static double uvs_sponge_d(uint32_t d, uint32_t w, double s)
{
    if (d >= w) return 1.0;
    double t = (double)(w - d) / w;
    return 1.0 - s * t * t;
}

static void uvs_ref_wv(const bm_ultrasound_westervelt_params *p, const float *p0,
                       double *out)
{
    const uint32_t nz = p->nz, nx = p->nx;
    const size_t n = (size_t)nz * nx;
    double *bufs = (double *)calloc(3u * n, sizeof(double));
    if (bufs == NULL) return;
    double *pm = bufs, *pc = bufs + n, *pn = bufs + 2u * n;
    for (size_t i = 0u; i < n; i++) pm[i] = pc[i] = p0[i];
    const double c2 = (double)p->c * p->c, k2 = 2.0 * p->beta / (p->rho * c2);
    const double dt = p->dt, h = p->h;
    for (uint32_t st = 0u; st < p->n_steps; st++) {
        double *a = pm, *b = pc, *cn = pn;
        uvs_par(nz, ^(uint32_t r0, uint32_t r1, uint32_t t) {
          (void)t;
          for (uint32_t iz = r0; iz < r1; iz++) {
              for (uint32_t ix = 0u; ix < nx; ix++) {
                  int z = (int)iz, x = (int)ix;
                  size_t o = (size_t)iz * nx + ix;
                  double lc = (16.0 * (uvs_wv_atd(b, nx, nz, z, x - 1) + uvs_wv_atd(b, nx, nz, z, x + 1)) -
                               (uvs_wv_atd(b, nx, nz, z, x - 2) + uvs_wv_atd(b, nx, nz, z, x + 2)) - 30.0 * b[o] +
                               16.0 * (uvs_wv_atd(b, nx, nz, z - 1, x) + uvs_wv_atd(b, nx, nz, z + 1, x)) -
                               (uvs_wv_atd(b, nx, nz, z - 2, x) + uvs_wv_atd(b, nx, nz, z + 2, x)) - 30.0 * b[o]) /
                              (12.0 * h * h);
                  double lm = (16.0 * (uvs_wv_atd(a, nx, nz, z, x - 1) + uvs_wv_atd(a, nx, nz, z, x + 1)) -
                               (uvs_wv_atd(a, nx, nz, z, x - 2) + uvs_wv_atd(a, nx, nz, z, x + 2)) - 30.0 * a[o] +
                               16.0 * (uvs_wv_atd(a, nx, nz, z - 1, x) + uvs_wv_atd(a, nx, nz, z + 1, x)) -
                               (uvs_wv_atd(a, nx, nz, z - 2, x) + uvs_wv_atd(a, nx, nz, z + 2, x)) - 30.0 * a[o]) /
                              (12.0 * h * h);
                  double v = (b[o] - a[o]) / dt;
                  double acc = c2 * lc + p->delta * (lc - lm) / dt + k2 * v * v;
                  double ptt = acc / (1.0 - k2 * b[o]);
                  uint32_t dxd = ix < nx - 1u - ix ? ix : nx - 1u - ix;
                  uint32_t dzd = iz < nz - 1u - iz ? iz : nz - 1u - iz;
                  double gg = uvs_sponge_d(dxd, p->sponge_width, p->sponge_strength) *
                              uvs_sponge_d(dzd, p->sponge_width, p->sponge_strength);
                  cn[o] = gg * (2.0 * b[o] - gg * a[o] + dt * dt * ptt);
              }
          }
        });
        double *t = pm;
        pm = pc;
        pc = pn;
        pn = t;
    }
    memcpy(out, pc, n * sizeof(double));
    free(bufs);
}

// Planes in s->ws: three nz x nx planes; sponge factors in s->aux (nz x nx).
static void uvs_wv_base(uvs_state *s, int use_vdsp, float *out)
{
    const bm_ultrasound_westervelt_params *p = &s->wv;
    const uint32_t nz = p->nz, nx = p->nx;
    const size_t n = (size_t)nz * nx;
    const uvs_wvk k = uvs_wv_consts(p);
    const float *g = s->aux;
    float *pl[3] = {s->ws, s->ws + n, s->ws + 2u * n};
    memcpy(pl[0], s->in0.contents, n * 4u);
    memcpy(pl[1], s->in0.contents, n * 4u);
    int im = 0, ic = 1, in = 2;
    for (uint32_t st = 0u; st < p->n_steps; st++) {
        const float *a = pl[im], *b = pl[ic];
        float *cn = pl[in];
        uvs_par(nz, ^(uint32_t r0, uint32_t r1, uint32_t t) {
          float *tmp = s->aux2 + (size_t)t * 4u * nx;
          for (uint32_t iz = r0; iz < r1; iz++) {
              int z = (int)iz;
              uint32_t lo = 0u, hi = nx;
              if (use_vdsp && iz >= 2u && iz + 2u < nz && nx > 8u) {
                  const float *bc = b + (size_t)iz * nx, *ac = a + (size_t)iz * nx;
                  const vDSP_Length m = nx - 4u;
                  float *lap = tmp, *lam = tmp + nx, *t1 = tmp + 2u * nx, *t2 = tmp + 3u * nx;
                  const float c16 = 16.0f, cm30 = -30.0f;
                  for (int pass = 0; pass < 2; pass++) {
                      const float *f = pass == 0 ? bc : ac;
                      float *dst = pass == 0 ? lap : lam;
                      vDSP_vadd(f + 1, 1, f + 3, 1, t1, 1, m);
                      vDSP_vadd(f + 2 - nx, 1, f + 2 + nx, 1, t2, 1, m);
                      vDSP_vadd(t1, 1, t2, 1, t1, 1, m);
                      vDSP_vsmul(t1, 1, &c16, dst, 1, m);
                      vDSP_vadd(f, 1, f + 4, 1, t1, 1, m);
                      vDSP_vadd(f + 2 - 2u * nx, 1, f + 2 + 2u * nx, 1, t2, 1, m);
                      vDSP_vadd(t1, 1, t2, 1, t1, 1, m);
                      vDSP_vsub(t1, 1, dst, 1, dst, 1, m);
                      vDSP_vsma(f + 2, 1, &cm30, dst, 1, dst, 1, m);
                      vDSP_vsma(f + 2, 1, &cm30, dst, 1, dst, 1, m);
                      vDSP_vsmul(dst, 1, &k.i12h2, dst, 1, m);
                  }
                  for (uint32_t ix = 2u; ix + 2u < nx; ix++) {
                      size_t o = (size_t)iz * nx + ix;
                      float lc = lap[ix - 2u], lm = lam[ix - 2u];
                      float v = (b[o] - a[o]) * k.idt;
                      float acc = k.c2 * lc + k.delta * (lc - lm) * k.idt + k.k2 * v * v;
                      float ptt = acc / (1.0f - k.k2 * b[o]);
                      float gg = g[o];
                      cn[o] = gg * (2.0f * b[o] - gg * a[o] + k.dt2 * ptt);
                  }
                  lo = 2u;
                  hi = nx - 2u;
              }
              for (uint32_t ix = 0u; ix < nx; ix++) {
                  if (ix >= lo && ix < hi) continue;
                  int x = (int)ix;
                  size_t o = (size_t)iz * nx + ix;
                  float lc = (16.0f * (uvs_wv_atf(b, nx, nz, z, x - 1) + uvs_wv_atf(b, nx, nz, z, x + 1)) -
                              (uvs_wv_atf(b, nx, nz, z, x - 2) + uvs_wv_atf(b, nx, nz, z, x + 2)) - 60.0f * b[o] +
                              16.0f * (uvs_wv_atf(b, nx, nz, z - 1, x) + uvs_wv_atf(b, nx, nz, z + 1, x)) -
                              (uvs_wv_atf(b, nx, nz, z - 2, x) + uvs_wv_atf(b, nx, nz, z + 2, x))) * k.i12h2;
                  float lm = (16.0f * (uvs_wv_atf(a, nx, nz, z, x - 1) + uvs_wv_atf(a, nx, nz, z, x + 1)) -
                              (uvs_wv_atf(a, nx, nz, z, x - 2) + uvs_wv_atf(a, nx, nz, z, x + 2)) - 60.0f * a[o] +
                              16.0f * (uvs_wv_atf(a, nx, nz, z - 1, x) + uvs_wv_atf(a, nx, nz, z + 1, x)) -
                              (uvs_wv_atf(a, nx, nz, z - 2, x) + uvs_wv_atf(a, nx, nz, z + 2, x))) * k.i12h2;
                  float v = (b[o] - a[o]) * k.idt;
                  float acc = k.c2 * lc + k.delta * (lc - lm) * k.idt + k.k2 * v * v;
                  float ptt = acc / (1.0f - k.k2 * b[o]);
                  float gg = g[o];
                  cn[o] = gg * (2.0f * b[o] - gg * a[o] + k.dt2 * ptt);
              }
          }
        });
        int t = im;
        im = ic;
        ic = in;
        in = t;
    }
    memcpy(out, pl[ic], n * 4u);
}

static MPSGraphTensor *uvs_lap_graph(MPSGraph *g, MPSGraphTensor *f, uint32_t nz,
                                     uint32_t nx, float i12h2)
{
    MPSGraphTensor *zc = [g constantWithScalar:0.0 shape:@[@(nz), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *l2 = [g negativeWithTensor:[g sliceTensor:f dimension:1 start:0 length:1 name:nil] name:nil];
    MPSGraphTensor *r2 = [g negativeWithTensor:[g sliceTensor:f dimension:1 start:(NSInteger)nx - 1 length:1 name:nil] name:nil];
    MPSGraphTensor *px = [g concatTensors:@[l2, zc, f, zc, r2] dimension:1 name:nil];
    MPSGraphTensor *sx = G_SUB(G_SUB(G_MUL(K(g, 16.0), G_ADD([g sliceTensor:px dimension:1 start:1 length:nx name:nil],
                                                     [g sliceTensor:px dimension:1 start:3 length:nx name:nil])),
                                 G_ADD([g sliceTensor:px dimension:1 start:0 length:nx name:nil],
                                     [g sliceTensor:px dimension:1 start:4 length:nx name:nil])),
                             G_MUL(K(g, 30.0), f));
    MPSGraphTensor *zr = [g constantWithScalar:0.0 shape:@[@1, @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *u2 = [g negativeWithTensor:[g sliceTensor:f dimension:0 start:0 length:1 name:nil] name:nil];
    MPSGraphTensor *d2 = [g negativeWithTensor:[g sliceTensor:f dimension:0 start:(NSInteger)nz - 1 length:1 name:nil] name:nil];
    MPSGraphTensor *pz = [g concatTensors:@[u2, zr, f, zr, d2] dimension:0 name:nil];
    MPSGraphTensor *sz = G_SUB(G_SUB(G_MUL(K(g, 16.0), G_ADD([g sliceTensor:pz dimension:0 start:1 length:nz name:nil],
                                                     [g sliceTensor:pz dimension:0 start:3 length:nz name:nil])),
                                 G_ADD([g sliceTensor:pz dimension:0 start:0 length:nz name:nil],
                                     [g sliceTensor:pz dimension:0 start:4 length:nz name:nil])),
                             G_MUL(K(g, 30.0), f));
    return G_MUL(G_ADD(sx, sz), K(g, i12h2));
}

static int uvs_build_wv_mps(uvs_state *s)
{
    const bm_ultrasound_westervelt_params *p = &s->wv;
    const uint32_t nz = p->nz, nx = p->nx;
    const size_t n = (size_t)nz * nx;
    const uvs_wvk k = uvs_wv_consts(p);
    @autoreleasepool {
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            NSArray *sh = @[@(nz), @(nx)];
            MPSGraphTensor *tm = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tc = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *tg = KD(g, s->aux, sh, n);
            MPSGraphTensor *lc = uvs_lap_graph(g, tc, nz, nx, k.i12h2);
            MPSGraphTensor *lm = uvs_lap_graph(g, tm, nz, nx, k.i12h2);
            MPSGraphTensor *v = G_MUL(G_SUB(tc, tm), K(g, k.idt));
            MPSGraphTensor *acc = G_ADD(G_ADD(G_MUL(K(g, k.c2), lc), G_MUL(K(g, k.delta * k.idt), G_SUB(lc, lm))),
                                      G_MUL(K(g, k.k2), G_MUL(v, v)));
            MPSGraphTensor *ptt = G_DIV(acc, G_SUB(K(g, 1.0), G_MUL(K(g, k.k2), tc)));
            MPSGraphTensor *pn = G_MUL(tg, G_ADD(G_SUB(G_MUL(K(g, 2.0), tc), G_MUL(tg, tm)), G_MUL(K(g, k.dt2), ptt)));
            MPSGraphShapedType *ty = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
            if (!uvs_graph_compile(&s->mg_main, g, @[tm, tc], @[ty, ty], @[pn])) return 0;
            id<MTLBuffer> A = uvs_alloc(n * 4u), B = uvs_alloc(n * 4u), C = uvs_alloc(n * 4u);
            if (A == nil || B == nil || C == nil) return 0;
            s->mbuf[0] = A;
            s->mbuf[1] = B;
            s->mbuf[2] = C;
            s->n_mbuf = 3u;
            MPSGraphTensorData *dA = uvs_td(A, sh, MPSDataTypeFloat32);
            MPSGraphTensorData *dB = uvs_td(B, sh, MPSDataTypeFloat32);
            MPSGraphTensorData *dC = uvs_td(C, sh, MPSDataTypeFloat32);
            MPSGraphTensorData *d0 = uvs_td(s->in0, sh, MPSDataTypeFloat32);
            uvs_bind_make(&s->mg_main, @[d0, d0], @[dC], &s->mb_main[0]);
            uvs_bind_make(&s->mg_main, @[d0, dC], @[dA], &s->mb_main[1]);
            uvs_bind_make(&s->mg_main, @[dC, dA], @[dB], &s->mb_main[2]);
            uvs_bind_make(&s->mg_main, @[dA, dB], @[dC], &s->mb_main[3]);
            uvs_bind_make(&s->mg_main, @[dB, dC], @[dA], &s->mb_main[4]);
            s->n_main = 5u;
            uint32_t st = p->n_steps;
            s->mout[0] = st == 1u ? C : (st == 2u ? A : (((st - 3u) % 3u == 0u) ? B : (((st - 3u) % 3u == 1u) ? C : A)));
            s->n_chunks = 1u;
            return 1;
        } @catch (NSException *ex) {
            (void)ex;
            return 0;
        }
    }
}

// ===========================================================================
// Kasai Doppler
// ===========================================================================

// Orthogonal projector P = I - sum_k b_k b_k^T for polynomial order wall - 1.
static void uvs_dop_projector(uint32_t np, uint32_t wall, double *P)
{
    double q[3][BM_ULTRASOUND_DOP_MAX_PULSES];
    for (uint32_t k = 0u; k < wall; k++) {
        double mid = 0.5 * (np - 1u);
        for (uint32_t n = 0u; n < np; n++) {
            double t = ((double)n - mid) / mid;
            q[k][n] = k == 0u ? 1.0 : (k == 1u ? t : t * t);
        }
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            for (uint32_t j = 0u; j < k; j++) {
                double d = 0.0;
                for (uint32_t n = 0u; n < np; n++) d += q[j][n] * q[k][n];
                for (uint32_t n = 0u; n < np; n++) q[k][n] -= d * q[j][n];
            }
        }
        double nr = 0.0;
        for (uint32_t n = 0u; n < np; n++) nr += q[k][n] * q[k][n];
        for (uint32_t n = 0u; n < np; n++) q[k][n] /= sqrt(nr);
    }
    for (uint32_t i = 0u; i < np; i++) {
        for (uint32_t j = 0u; j < np; j++) {
            double v = i == j ? 1.0 : 0.0;
            for (uint32_t k = 0u; k < wall; k++) v -= q[k][i] * q[k][j];
            P[(size_t)i * np + j] = v;
        }
    }
}

static void uvs_dop_scene(uint32_t npix, uint32_t np, float *iq)
{
    uint32_t seed = 0x2032u;
    for (uint32_t q = 0u; q < npix; q++) {
        double sg = uvs_randu(&seed) < 0.5 ? -1.0 : 1.0;
        double w = sg * (0.5 + 2.0 * uvs_randu(&seed)), a = 0.2 + uvs_randu(&seed);
        double ph = 6.0 * uvs_randu(&seed), cr = 4.0 * (uvs_randu(&seed) - 0.5);
        double ci = 4.0 * (uvs_randu(&seed) - 0.5), drift = 0.02 * (uvs_randu(&seed) - 0.5);
        for (uint32_t n = 0u; n < np; n++) {
            iq[2u * ((size_t)q * np + n)] = (float)(cr + drift * n + a * cos(ph + w * n));
            iq[2u * ((size_t)q * np + n) + 1u] = (float)(ci - drift * n + a * sin(ph + w * n));
        }
    }
}

static void uvs_ref_dop(const bm_ultrasound_doppler_params *p, const float *iq,
                        const double *P, double *out)
{
    const uint32_t np = p->n_pulses;
    const double vs = (double)p->c * p->prf / (4.0 * UVS_PI * p->f0);
    uvs_par(p->n_pix, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      double rr[BM_ULTRASOUND_DOP_MAX_PULSES], ri[BM_ULTRASOUND_DOP_MAX_PULSES];
      for (uint32_t q = r0; q < r1; q++) {
          const float *z = iq + (size_t)q * np * 2u;
          for (uint32_t i = 0u; i < np; i++) {
              double a = 0.0, b = 0.0;
              for (uint32_t j = 0u; j < np; j++) {
                  a += P[(size_t)i * np + j] * z[2u * j];
                  b += P[(size_t)i * np + j] * z[2u * j + 1u];
              }
              rr[i] = a;
              ri[i] = b;
          }
          double sr = 0.0, si = 0.0;
          for (uint32_t n = 1u; n < np; n++) {
              sr += rr[n] * rr[n - 1u] + ri[n] * ri[n - 1u];
              si += ri[n] * rr[n - 1u] - rr[n] * ri[n - 1u];
          }
          out[q] = vs * atan2(si, sr);
      }
    });
}

// Scalar baseline: projection by the matrix in s->aux (np x np, float).
static void uvs_gcd_dop(uvs_state *s, const float *iq, float *vel)
{
    const bm_ultrasound_doppler_params *p = &s->dop;
    const uint32_t np = p->n_pulses;
    const float vs = (float)((double)p->c * p->prf / (4.0 * UVS_PI * p->f0));
    const float *P = s->aux;
    uvs_par(p->n_pix, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *rr = s->ws + (size_t)t * s->ws_stride, *ri = rr + np;
      for (uint32_t q = r0; q < r1; q++) {
          const float *z = iq + (size_t)q * np * 2u;
          for (uint32_t i = 0u; i < np; i++) {
              float a = 0.0f, b = 0.0f;
              for (uint32_t j = 0u; j < np; j++) {
                  a += P[(size_t)i * np + j] * z[2u * j];
                  b += P[(size_t)i * np + j] * z[2u * j + 1u];
              }
              rr[i] = a;
              ri[i] = b;
          }
          float sr = 0.0f, si = 0.0f;
          for (uint32_t n = 1u; n < np; n++) {
              sr += rr[n] * rr[n - 1u] + ri[n] * ri[n - 1u];
              si += ri[n] * rr[n - 1u] - rr[n] * ri[n - 1u];
          }
          vel[q] = vs * atan2f(si, sr);
      }
    });
}

// vDSP baseline: blocks of 256 pixels, de-interleaved, projected by one
// matrix multiply per component, lag-one sums by vDSP and atan2 by vForce.
static void uvs_acc_dop(uvs_state *s, const float *iq, float *vel)
{
    const bm_ultrasound_doppler_params *p = &s->dop;
    const uint32_t np = p->n_pulses, blk = 256u;
    const float vs = (float)((double)p->c * p->prf / (4.0 * UVS_PI * p->f0));
    const float *PT = s->aux;
    const uint32_t nblk = (p->n_pix + blk - 1u) / blk;
    uvs_par(nblk, ^(uint32_t b0, uint32_t b1, uint32_t t) {
      float *w = s->ws + (size_t)t * s->ws_stride;
      float *xr = w, *xi = w + (size_t)blk * np, *rr = w + 2u * (size_t)blk * np;
      float *ri = w + 3u * (size_t)blk * np, *s1 = w + 4u * (size_t)blk * np, *s2 = s1 + blk;
      float *ta = s2 + blk, *tb = ta + blk;
      for (uint32_t bk = b0; bk < b1; bk++) {
          uint32_t q0 = bk * blk, cnt = p->n_pix - q0 < blk ? p->n_pix - q0 : blk;
          DSPSplitComplex z = {xr, xi};
          vDSP_ctoz((const DSPComplex *)(iq + (size_t)q0 * np * 2u), 2, &z, 1, (vDSP_Length)cnt * np);
          vDSP_mmul(xr, 1, PT, 1, rr, 1, cnt, np, np);
          vDSP_mmul(xi, 1, PT, 1, ri, 1, cnt, np, np);
          for (uint32_t q = 0u; q < cnt; q++) {
              const float *a = rr + (size_t)q * np, *b = ri + (size_t)q * np;
              float d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;
              vDSP_dotpr(a + 1, 1, a, 1, &d1, np - 1u);
              vDSP_dotpr(b + 1, 1, b, 1, &d2, np - 1u);
              vDSP_dotpr(b + 1, 1, a, 1, &d3, np - 1u);
              vDSP_dotpr(a + 1, 1, b, 1, &d4, np - 1u);
              s1[q] = d1 + d2;
              s2[q] = d3 - d4;
          }
          int ni = (int)cnt;
          vvatan2f(ta, s2, s1, &ni);
          vDSP_vsmul(ta, 1, &vs, vel + q0, 1, cnt);
          (void)tb;
      }
    });
}

static int uvs_build_dop_mps(uvs_state *s)
{
    const bm_ultrasound_doppler_params *p = &s->dop;
    const uint32_t np = p->n_pulses, npix = p->n_pix;
    const float vs = (float)((double)p->c * p->prf / (4.0 * UVS_PI * p->f0));
    @autoreleasepool {
        @try {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *tiq = [g placeholderWithShape:@[@(npix), @(np), @2] dataType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *re = [g reshapeTensor:[g sliceTensor:tiq dimension:2 start:0 length:1 name:nil] withShape:@[@(npix), @(np)] name:nil];
            MPSGraphTensor *im = [g reshapeTensor:[g sliceTensor:tiq dimension:2 start:1 length:1 name:nil] withShape:@[@(npix), @(np)] name:nil];
            MPSGraphTensor *tp = KD(g, s->aux, @[@(np), @(np)], (size_t)np * np);
            MPSGraphTensor *rr = [g matrixMultiplicationWithPrimaryTensor:re secondaryTensor:tp name:nil];
            MPSGraphTensor *ri = [g matrixMultiplicationWithPrimaryTensor:im secondaryTensor:tp name:nil];
            MPSGraphTensor *a1 = [g sliceTensor:rr dimension:1 start:1 length:np - 1u name:nil];
            MPSGraphTensor *a0 = [g sliceTensor:rr dimension:1 start:0 length:np - 1u name:nil];
            MPSGraphTensor *b1 = [g sliceTensor:ri dimension:1 start:1 length:np - 1u name:nil];
            MPSGraphTensor *b0 = [g sliceTensor:ri dimension:1 start:0 length:np - 1u name:nil];
            MPSGraphTensor *sr = G_SUMAX(G_ADD(G_MUL(a1, a0), G_MUL(b1, b0)), 1);
            MPSGraphTensor *si = G_SUMAX(G_SUB(G_MUL(b1, a0), G_MUL(a1, b0)), 1);
            MPSGraphTensor *v = G_MUL(K(g, vs), [g atan2WithPrimaryTensor:si secondaryTensor:sr name:nil]);
            v = [g reshapeTensor:v withShape:@[@(npix)] name:nil];
            MPSGraphShapedType *ty = [[MPSGraphShapedType alloc] initWithShape:@[@(npix), @(np), @2] dataType:MPSDataTypeFloat32];
            if (!uvs_graph_compile(&s->mg_main, g, @[tiq], @[ty], @[v])) return 0;
            s->mout[0] = uvs_alloc((size_t)npix * 4u);
            if (s->mout[0] == nil) return 0;
            uvs_bind_make(&s->mg_main, @[uvs_td(s->in0, @[@(npix), @(np), @2], MPSDataTypeFloat32)],
                          @[uvs_td(s->mout[0], @[@(npix)], MPSDataTypeFloat32)], &s->mb_main[0]);
            s->n_main = 1u;
            s->n_chunks = 1u;
            return 1;
        } @catch (NSException *ex) {
            (void)ex;
            return 0;
        }
    }
}

// ===========================================================================
// Photoacoustic universal back-projection
// ===========================================================================

static void uvs_pat_scene(const bm_ultrasound_pat_params *p, float *xy, float *sig)
{
    const double rad = 0.75 * p->nx * (double)p->dx;
    for (uint32_t d = 0u; d < p->n_sensors; d++) {
        double th = 2.0 * UVS_PI * d / p->n_sensors;
        xy[2u * d] = (float)(rad * cos(th));
        xy[2u * d + 1u] = (float)(rad * sin(th));
    }
    uint32_t seed = 0x2033u;
    memset(sig, 0, (size_t)p->n_sensors * p->n_t * 4u);
    const double a = 2.0 * p->dx;
    for (int k = 0; k < 8; k++) {
        double sx = (uvs_randu(&seed) - 0.5) * 0.8 * p->nx * p->dx;
        double sy = (uvs_randu(&seed) - 0.5) * 0.8 * p->ny * p->dy;
        double amp = 0.5 + uvs_randu(&seed);
        for (uint32_t d = 0u; d < p->n_sensors; d++) {
            double rd = hypot(xy[2u * d] - sx, xy[2u * d + 1u] - sy);
            for (uint32_t i = 0u; i < p->n_t; i++) {
                double u = rd - p->c * (p->t0 + (double)i / p->fs);
                double gg = exp(-0.5 * (u / a) * (u / a));
                if (gg > 1.0e-9) sig[(size_t)d * p->n_t + i] += (float)(amp * gg * u / (2.0 * rd));
            }
        }
    }
}

static void uvs_ref_pat(const bm_ultrasound_pat_params *p, const float *xy,
                        const float *sig, double *out)
{
    const uint32_t ns = p->n_sensors, nt = p->n_t;
    double *b = (double *)malloc((size_t)ns * nt * sizeof(double));
    if (b == NULL) return;
    for (uint32_t d = 0u; d < ns; d++) {
        const float *y = sig + (size_t)d * nt;
        for (uint32_t k = 0u; k < nt; k++) {
            double dy = k == 0u ? ((double)y[1] - y[0]) * p->fs
                        : (k + 1u == nt ? ((double)y[nt - 1u] - y[nt - 2u]) * p->fs
                                        : ((double)y[k + 1u] - y[k - 1u]) * 0.5 * p->fs);
            b[(size_t)d * nt + k] = 2.0 * y[k] - 2.0 * ((double)p->t0 + (double)k / p->fs) * dy;
        }
    }
    uvs_par(p->ny, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      for (uint32_t iy = r0; iy < r1; iy++) {
          double yf = (double)p->y0 + (double)iy * p->dy;
          for (uint32_t ix = 0u; ix < p->nx; ix++) {
              double xf = (double)p->x0 + (double)ix * p->dx, acc = 0.0;
              for (uint32_t d = 0u; d < ns; d++) {
                  double r = hypot(xf - xy[2u * d], yf - xy[2u * d + 1u]);
                  double sm = (r / p->c - p->t0) * p->fs;
                  if (!(sm >= 0.0) || !(sm < (double)(nt - 1u))) continue;
                  double fl = floor(sm);
                  const double *bd = b + (size_t)d * nt + (uint32_t)fl;
                  acc += bd[0] + (sm - fl) * (bd[1] - bd[0]);
              }
              out[(size_t)iy * p->nx + ix] = acc / ns;
          }
      }
    });
    free(b);
}

// s->aux holds the derivative traces b (ns x nt) for both CPU baselines.
static void uvs_pat_deriv(uvs_state *s, const float *sig, int use_vdsp)
{
    const bm_ultrasound_pat_params *p = &s->pat;
    const uint32_t nt = p->n_t;
    float *b = s->aux;
    const float *tk = s->aux2;
    uvs_par(p->n_sensors, ^(uint32_t d0, uint32_t d1, uint32_t t) {
      float *tmp = s->ws + (size_t)t * s->ws_stride;
      for (uint32_t d = d0; d < d1; d++) {
          const float *y = sig + (size_t)d * nt;
          float *bd = b + (size_t)d * nt;
          if (use_vdsp) {
              float hf = 0.5f * p->fs, m2 = -2.0f, two = 2.0f;
              vDSP_vsub(y, 1, y + 2, 1, tmp + 1, 1, nt - 2u);
              vDSP_vsmul(tmp + 1, 1, &hf, tmp + 1, 1, nt - 2u);
              tmp[0] = (y[1] - y[0]) * p->fs;
              tmp[nt - 1u] = (y[nt - 1u] - y[nt - 2u]) * p->fs;
              vDSP_vmul(tmp, 1, tk, 1, tmp, 1, nt);
              vDSP_vsmul(tmp, 1, &m2, tmp, 1, nt);
              vDSP_vsma(y, 1, &two, tmp, 1, bd, 1, nt);
          } else {
              for (uint32_t k = 0u; k < nt; k++) {
                  float dy = k == 0u ? (y[1] - y[0]) * p->fs
                             : (k + 1u == nt ? (y[nt - 1u] - y[nt - 2u]) * p->fs
                                             : (y[k + 1u] - y[k - 1u]) * (0.5f * p->fs));
                  bd[k] = 2.0f * y[k] - 2.0f * tk[k] * dy;
              }
          }
      }
    });
}

static void uvs_gcd_pat(uvs_state *s, const float *xy, float *out)
{
    const bm_ultrasound_pat_params *p = &s->pat;
    const uint32_t ns = p->n_sensors, nt = p->n_t;
    const float *b = s->aux;
    const float inv_c = 1.0f / p->c, inv_ns = 1.0f / (float)ns;
    uvs_par(p->ny, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      (void)t;
      for (uint32_t iy = r0; iy < r1; iy++) {
          float yf = p->y0 + (float)iy * p->dy;
          for (uint32_t ix = 0u; ix < p->nx; ix++) {
              float xf = p->x0 + (float)ix * p->dx, acc = 0.0f;
              for (uint32_t d = 0u; d < ns; d++) {
                  float ddx = xf - xy[2u * d], ddy = yf - xy[2u * d + 1u];
                  float sm = (sqrtf(ddx * ddx + ddy * ddy) * inv_c - p->t0) * p->fs;
                  if (!(sm >= 0.0f) || !(sm < (float)(nt - 1u))) continue;
                  float fl = floorf(sm);
                  const float *bd = b + (size_t)d * nt + (uint32_t)fl;
                  acc += bd[0] + (sm - fl) * (bd[1] - bd[0]);
              }
              out[(size_t)iy * p->nx + ix] = acc * inv_ns;
          }
      }
    });
}

static void uvs_acc_pat(uvs_state *s, const float *xy, const float *xs, float *out)
{
    const bm_ultrasound_pat_params *p = &s->pat;
    const uint32_t ns = p->n_sensors, nt = p->n_t, nx = p->nx;
    const float *b = s->aux;
    const float inv_c = 1.0f / p->c, inv_ns = 1.0f / (float)ns;
    uvs_par(p->ny, ^(uint32_t r0, uint32_t r1, uint32_t t) {
      float *w = s->ws + (size_t)t * s->ws_stride;
      float *dx = w, *sm = w + nx, *fl = w + 2u * nx, *acc = w + 3u * nx;
      const int nn = (int)nx;
      for (uint32_t iy = r0; iy < r1; iy++) {
          float yf = p->y0 + (float)iy * p->dy;
          memset(acc, 0, (size_t)nx * 4u);
          for (uint32_t d = 0u; d < ns; d++) {
              float mx = -xy[2u * d], dy = yf - xy[2u * d + 1u], dy2 = dy * dy;
              vDSP_vsadd(xs, 1, &mx, dx, 1, nx);
              vDSP_vsq(dx, 1, sm, 1, nx);
              vDSP_vsadd(sm, 1, &dy2, sm, 1, nx);
              vvsqrtf(sm, sm, &nn);
              float a = inv_c * p->fs, c0 = -p->t0 * p->fs;
              vDSP_vsmsa(sm, 1, &a, &c0, sm, 1, nx);
              vvfloorf(fl, sm, &nn);
              const float *bd = b + (size_t)d * nt;
              for (uint32_t ix = 0u; ix < nx; ix++) {
                  float s0 = sm[ix];
                  if (!(s0 >= 0.0f) || !(s0 < (float)(nt - 1u))) continue;
                  uint32_t i0 = (uint32_t)fl[ix];
                  acc[ix] += bd[i0] + (s0 - fl[ix]) * (bd[i0 + 1u] - bd[i0]);
              }
          }
          vDSP_vsmul(acc, 1, &inv_ns, out + (size_t)iy * nx, 1, nx);
      }
    });
}

static int uvs_build_pat_mps(uvs_state *s)
{
    const bm_ultrasound_pat_params *p = &s->pat;
    const uint32_t ns = p->n_sensors, nt = p->n_t, nx = p->nx, ny = p->ny;
    const uint64_t per_row = (uint64_t)nx * ns;
    uint32_t R = ny;
    while (R > 1u && ((uint64_t)R * per_row > UVS_CHUNK_ELEMS || ny % R != 0u)) R--;
    uint32_t nch = ny / R;
    if (nch > UVS_MAX_CHUNKS) return 0;
    float *xs = (float *)malloc((size_t)nx * 4u), *sx = (float *)malloc((size_t)ns * 4u);
    float *sy = (float *)malloc((size_t)ns * 4u), *tk = (float *)malloc((size_t)nt * 4u);
    int32_t *off = (int32_t *)malloc((size_t)ns * 4u);
    int ok = 0;
    if (xs != NULL && sx != NULL && sy != NULL && tk != NULL && off != NULL) {
        const float *xy = (const float *)s->in1.contents;
        for (uint32_t i = 0u; i < nx; i++) xs[i] = p->x0 + (float)i * p->dx;
        for (uint32_t d = 0u; d < ns; d++) {
            sx[d] = xy[2u * d];
            sy[d] = xy[2u * d + 1u];
            off[d] = (int32_t)(d * nt);
        }
        for (uint32_t k = 0u; k < nt; k++) tk[k] = p->t0 + (float)k / p->fs;
        @autoreleasepool {
            @try {
                MPSGraph *g0 = [[MPSGraph alloc] init];
                MPSGraph *g = g0;
                MPSGraphTensor *ty = [g placeholderWithShape:@[@(ns), @(nt)] dataType:MPSDataTypeFloat32 name:nil];
                MPSGraphTensor *dmid = G_MUL(G_SUB([g sliceTensor:ty dimension:1 start:2 length:nt - 2u name:nil],
                                               [g sliceTensor:ty dimension:1 start:0 length:nt - 2u name:nil]), K(g, 0.5 * p->fs));
                MPSGraphTensor *dfi = G_MUL(G_SUB([g sliceTensor:ty dimension:1 start:1 length:1 name:nil],
                                              [g sliceTensor:ty dimension:1 start:0 length:1 name:nil]), K(g, p->fs));
                MPSGraphTensor *dla = G_MUL(G_SUB([g sliceTensor:ty dimension:1 start:nt - 1u length:1 name:nil],
                                              [g sliceTensor:ty dimension:1 start:nt - 2u length:1 name:nil]), K(g, p->fs));
                MPSGraphTensor *dyt = [g concatTensors:@[dfi, dmid, dla] dimension:1 name:nil];
                MPSGraphTensor *bt = G_SUB(G_MUL(K(g, 2.0), ty), G_MUL(G_MUL(K(g, 2.0), KD(g, tk, @[@1, @(nt)], nt)), dyt));
                bt = [g reshapeTensor:bt withShape:@[@(ns * nt)] name:nil];
                MPSGraphShapedType *t_y = [[MPSGraphShapedType alloc] initWithShape:@[@(ns), @(nt)] dataType:MPSDataTypeFloat32];
                ok = uvs_graph_compile(&s->mg_pre, g, @[ty], @[t_y], @[bt]);

                MPSGraph *g1 = [[MPSGraph alloc] init];
                g = g1;
                MPSGraphTensor *tb = [g placeholderWithShape:@[@(ns * nt)] dataType:MPSDataTypeFloat32 name:nil];
                MPSGraphTensor *tyy = [g placeholderWithShape:@[@(R), @1, @1] dataType:MPSDataTypeFloat32 name:nil];
                MPSGraphTensor *cx = KD(g, xs, @[@1, @(nx), @1], nx);
                MPSGraphTensor *csx = KD(g, sx, @[@1, @1, @(ns)], ns);
                MPSGraphTensor *csy = KD(g, sy, @[@1, @1, @(ns)], ns);
                MPSGraphTensor *coff = [g constantWithData:[NSData dataWithBytes:off length:(size_t)ns * 4u]
                                                     shape:@[@1, @1, @(ns)] dataType:MPSDataTypeInt32];
                MPSGraphTensor *ddx = G_SUB(cx, csx), *ddy = G_SUB(tyy, csy);
                MPSGraphTensor *sm = G_MUL(G_SUB(G_DIV(G_SQRT(G_ADD(G_MUL(ddx, ddx), G_MUL(ddy, ddy))), K(g, p->c)), K(g, p->t0)), K(g, p->fs));
                MPSGraphTensor *valid = G_AND(G_GE(sm, K(g, 0.0)), G_LT(sm, K(g, (double)(nt - 1u))));
                MPSGraphTensor *scl = G_CLAMP(sm, K(g, 0.0), K(g, (double)(nt - 2u)));
                MPSGraphTensor *fl = G_FLOOR(scl);
                MPSGraphTensor *idx = G_ADD(coff, G_TOI(fl));
                MPSGraphTensor *v0 = G_GATHER(tb, idx), *v1 = G_GATHER(tb, G_ADD(idx, KI(g, 1)));
                MPSGraphTensor *v = G_SEL(valid, G_ADD(v0, G_MUL(G_SUB(scl, fl), G_SUB(v1, v0))), K(g, 0.0));
                MPSGraphTensor *o = G_MUL(G_SUMAX(v, 2), K(g, 1.0 / ns));
                o = [g reshapeTensor:o withShape:@[@(R), @(nx)] name:nil];
                MPSGraphShapedType *t_b = [[MPSGraphShapedType alloc] initWithShape:@[@(ns * nt)] dataType:MPSDataTypeFloat32];
                MPSGraphShapedType *t_r = [[MPSGraphShapedType alloc] initWithShape:@[@(R), @1, @1] dataType:MPSDataTypeFloat32];
                ok = ok && uvs_graph_compile(&s->mg_main, g, @[tb, tyy], @[t_b, t_r], @[o]);
                id<MTLBuffer> bbuf = ok ? uvs_alloc((size_t)ns * nt * 4u) : nil;
                if (bbuf == nil) ok = 0;
                if (ok) {
                    s->mbuf[0] = bbuf;
                    s->n_mbuf = 1u;
                    uvs_bind_make(&s->mg_pre, @[uvs_td(s->in0, @[@(ns), @(nt)], MPSDataTypeFloat32)],
                                  @[uvs_td(bbuf, @[@(ns * nt)], MPSDataTypeFloat32)], &s->mb_pre);
                    for (uint32_t k = 0u; k < nch && ok; k++) {
                        id<MTLBuffer> yb = uvs_alloc((size_t)R * 4u), ob = uvs_alloc((size_t)R * nx * 4u);
                        if (yb == nil || ob == nil) {
                            ok = 0;
                            break;
                        }
                        for (uint32_t i = 0u; i < R; i++) {
                            ((float *)yb.contents)[i] = p->y0 + (float)(k * R + i) * p->dy;
                        }
                        s->mbuf[s->n_mbuf++] = yb;
                        s->mout[k] = ob;
                        uvs_bind_make(&s->mg_main,
                                      @[uvs_td(bbuf, @[@(ns * nt)], MPSDataTypeFloat32),
                                        uvs_td(yb, @[@(R), @1, @1], MPSDataTypeFloat32)],
                                      @[uvs_td(ob, @[@(R), @(nx)], MPSDataTypeFloat32)], &s->mb_main[k]);
                    }
                    s->n_main = nch;
                    s->n_chunks = nch;
                    s->chunk_rows = R;
                }
            } @catch (NSException *ex) {
                (void)ex;
                ok = 0;
            }
        }
    }
    free(xs);
    free(sx);
    free(sy);
    free(tk);
    free(off);
    return ok;
}

// ===========================================================================
// Running and checking both sides
// ===========================================================================

static bm_status uvs_run_ours(uvs_state *s)
{
    switch (s->kind) {
    case UVS_DAS:
        return bm_gpu_ultrasound_das_f32(s->ctx, uvs_buf(s->in0), uvs_buf(s->in1),
                                         uvs_buf(s->ours), uvs_none(), uvs_none(),
                                         &s->das, NULL);
    case UVS_CPWC:
        return bm_gpu_ultrasound_cpwc_f32(s->ctx, uvs_buf(s->in0), uvs_buf(s->in1),
                                          uvs_buf(s->in2), uvs_buf(s->ours),
                                          uvs_none(), &s->cpwc, NULL);
    case UVS_STOLT:
        return bm_gpu_ultrasound_stolt_f32(s->ctx, uvs_buf(s->in0), uvs_buf(s->ours),
                                           &s->stolt, NULL);
    case UVS_WV:
        return bm_gpu_ultrasound_westervelt_f32(
            s->ctx, uvs_buf(s->in0), uvs_none(), uvs_none(), uvs_none(), uvs_none(),
            uvs_buf(s->ours), uvs_none(), uvs_none(), uvs_none(), &s->wv, NULL);
    case UVS_DOP:
        return bm_gpu_ultrasound_doppler_f32(s->ctx, uvs_buf(s->in0), uvs_buf(s->ours),
                                             uvs_none(), uvs_none(), uvs_none(),
                                             &s->dop, NULL);
    case UVS_PAT:
        return bm_gpu_ultrasound_pat_f32(s->ctx, uvs_buf(s->in0), uvs_buf(s->in1),
                                         uvs_none(), uvs_buf(s->ours), &s->pat, NULL);
    }
    return BM_ERR_ARG;
}

static void uvs_trig(const uvs_state *s, float *ca, float *sa, uint32_t *na)
{
    if (s->kind == UVS_CPWC) {
        const float *ang = (const float *)s->in1.contents;
        *na = s->cpwc.n_angles;
        for (uint32_t a = 0u; a < *na; a++) {
            ca[a] = cosf(ang[a]);
            sa[a] = sinf(ang[a]);
        }
    } else {
        *na = 1u;
        ca[0] = 1.0f;
        sa[0] = 0.0f;
    }
}

static bm_status uvs_run_base(uvs_state *s, uvs_cand c)
{
    if (c >= UC_MPSG_EXL1) {
        @autoreleasepool {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_uvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            if (s->kind == UVS_WV) {
                uint32_t st = s->wv.n_steps;
                uvs_encode(mcb, &s->mg_main, &s->mb_main[0], c);
                if (st >= 2u) uvs_encode(mcb, &s->mg_main, &s->mb_main[1], c);
                for (uint32_t i = 3u; i <= st; i++) {
                    uvs_encode(mcb, &s->mg_main, &s->mb_main[2u + (i - 3u) % 3u], c);
                }
            } else if (s->kind == UVS_PAT) {
                uvs_encode(mcb, &s->mg_pre, &s->mb_pre, c);
                for (uint32_t k = 0u; k < s->n_main; k++) {
                    uvs_encode(mcb, &s->mg_main, &s->mb_main[k], c);
                }
            } else {
                for (uint32_t k = 0u; k < s->n_main; k++) {
                    uvs_encode(mcb, &s->mg_main, &s->mb_main[k], c);
                }
            }
            return uvs_wait_mps(mcb);
        }
    }
    const int acc = c == UC_ACC;
    float *out = (float *)s->base.contents;
    switch (s->kind) {
    case UVS_DAS:
    case UVS_CPWC: {
        float ca[BM_ULTRASOUND_MAX_ANGLES], sa[BM_ULTRASOUND_MAX_ANGLES];
        uint32_t na = 0u;
        uvs_trig(s, ca, sa, &na);
        uvs_rx r = s->kind == UVS_DAS ? uvs_rx_of_das(&s->das) : uvs_rx_of_cpwc(&s->cpwc);
        const float *ex = (const float *)(s->kind == UVS_DAS ? s->in1 : s->in2).contents;
        const float *iq = (const float *)s->in0.contents;
        if (acc) {
            uvs_acc_rx(&r, iq, ca, sa, ex, s->aux, s->ws, s->ws_stride, out);
        } else {
            uvs_gcd_rx(&r, iq, ca, sa, ex, out);
        }
        return BM_OK;
    }
    case UVS_STOLT:
        if (acc) {
            uvs_acc_stolt(s, (const float *)s->in0.contents, out);
        } else {
            uvs_gcd_stolt(s, (const float *)s->in0.contents, out);
        }
        return BM_OK;
    case UVS_WV:
        uvs_wv_base(s, acc, out);
        return BM_OK;
    case UVS_DOP:
        if (acc) {
            uvs_acc_dop(s, (const float *)s->in0.contents, out);
        } else {
            uvs_gcd_dop(s, (const float *)s->in0.contents, out);
        }
        return BM_OK;
    case UVS_PAT: {
        const float *xy = (const float *)s->in1.contents;
        uvs_pat_deriv(s, (const float *)s->in0.contents, acc);
        if (acc) {
            uvs_acc_pat(s, xy, s->aux2 + s->pat.n_t, out);
        } else {
            uvs_gcd_pat(s, xy, out);
        }
        return BM_OK;
    }
    }
    return BM_ERR_ARG;
}

// Copies an MPSGraph result held in per-block buffers into s->base.
static void uvs_collect(uvs_state *s)
{
    float *dst = (float *)s->base.contents;
    if (s->n_chunks <= 1u) {
        memcpy(dst, s->mout[0].contents, s->out_n * sizeof(float));
        return;
    }
    size_t per = s->out_n / s->n_chunks;
    for (uint32_t k = 0u; k < s->n_chunks; k++) {
        memcpy(dst + (size_t)k * per, s->mout[k].contents, per * sizeof(float));
    }
}

static int uvs_verify(uvs_state *s, int side, uvs_cand c, char *note, size_t nsz)
{
    if (side == VS_BASE && c >= UC_MPSG_EXL1) uvs_collect(s);
    const float *o = (const float *)(side == VS_OURS ? s->ours : s->base).contents;
    double e = uvs_rel_l2(o, s->ref, s->out_n);
    snprintf(note, nsz, "rel_l2=%.2e (lim %.1e)", e, UVS_REL_TOL);
    return isfinite(e) && e <= UVS_REL_TOL;
}

static void uvs_corrupt(uvs_state *s, int side, uvs_cand c)
{
    if (side == VS_OURS) {
        ((float *)s->ours.contents)[0] = NAN;
    } else if (c >= UC_MPSG_EXL1) {
        ((float *)s->mout[0].contents)[0] = NAN;
    } else {
        ((float *)s->base.contents)[0] = NAN;
    }
}

static bm_status uvs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    uvs_state *s = (uvs_state *)v;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status st = side == VS_OURS ? uvs_run_ours(s) : uvs_run_base(s, s->best);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ===========================================================================
// Case setup
// ===========================================================================

static bm_status uvs_fail(uvs_state *s, char *m, size_t ms, bm_status st,
                          const char *what)
{
    snprintf(m, ms, "%s", what);
    uvs_release(s);
    return st;
}

static int uvs_alloc_common(uvs_state *s, size_t out_floats, size_t ws_per_thread,
                            size_t aux_n, size_t aux2_n)
{
    s->out_n = out_floats;
    s->ours = uvs_alloc(out_floats * 4u);
    s->base = uvs_alloc(out_floats * 4u);
    s->ref = (double *)calloc(out_floats, sizeof(double));
    s->ws_stride = ws_per_thread;
    s->ws = (float *)calloc(UVS_THREADS * ws_per_thread + 16u, sizeof(float));
    s->aux = (float *)calloc(aux_n + 16u, sizeof(float));
    s->aux2 = (float *)calloc(aux2_n + 16u, sizeof(float));
    return s->ours != nil && s->base != nil && s->ref != NULL && s->ws != NULL &&
           s->aux != NULL && s->aux2 != NULL;
}

static bm_status uvs_setup(uvs_state *s, char *m, size_t ms, double *bytes,
                           double *flops)
{
    switch (s->kind) {
    case UVS_DAS:
    case UVS_CPWC: {
        const int cp = s->kind == UVS_CPWC;
        const uint32_t nz = s->d0, nx = s->d1;
        const uint32_t ne = cp ? 128u : s->d2, na = cp ? s->d2 : 1u;
        if (nz > BM_ULTRASOUND_MAX_GRID || nx > BM_ULTRASOUND_MAX_GRID ||
            ne > BM_ULTRASOUND_MAX_ELEMS || na > BM_ULTRASOUND_MAX_ANGLES) {
            return uvs_fail(s, m, ms, BM_ERR_ARG, "dimensions out of bounds");
        }
        const double pitch = 3.0e-4, aperture = ne * pitch;
        const double maxang = cp ? 12.0 * UVS_PI / 180.0 : 0.0;
        float dx = (float)(aperture / nx), dz = (float)(0.040 / nz);
        float x0 = (float)(-0.5 * aperture + 0.5 * dx), z0 = 0.005f;
        uint32_t ns = uvs_rx_samples(nz, nx, z0, dz, x0, dx, ne, maxang, 1540.0, 20.0e6);
        uint64_t mem = (uint64_t)na * ne * ns * 8u + (uint64_t)nz * nx * 40u;
        if (ns > BM_ULTRASOUND_MAX_SAMPLES || mem > UVS_MAX_RAM_BYTES) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "case exceeds the memory cap");
        }
        float *ang = NULL;
        if (cp) {
            s->cpwc = bm_ultrasound_cpwc_params_default(1u, na, ne, ns, nz, nx);
            s->cpwc.beamformer = BM_ULTRASOUND_BF_DAS;
            s->cpwc.apod = BM_ULTRASOUND_APOD_HANN;
            s->cpwc.f_number = 1.5f;
            s->cpwc.dx = dx;
            s->cpwc.dz = dz;
            s->cpwc.x0 = x0;
            s->cpwc.z0 = z0;
            s->in1 = uvs_alloc((size_t)na * 4u);
            s->in2 = uvs_alloc((size_t)ne * 4u);
            if (s->in1 == nil || s->in2 == nil) {
                return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
            }
            ang = (float *)s->in1.contents;
            for (uint32_t a = 0u; a < na; a++) {
                ang[a] = na == 1u ? 0.0f : (float)(-maxang + 2.0 * maxang * a / (na - 1u));
            }
        } else {
            s->das = bm_ultrasound_das_params_default(1u, ne, ns, nz, nx);
            s->das.apod = BM_ULTRASOUND_APOD_HANN;
            s->das.f_number = 1.5f;
            s->das.dx = dx;
            s->das.dz = dz;
            s->das.x0 = x0;
            s->das.z0 = z0;
            s->in1 = uvs_alloc((size_t)ne * 4u);
            if (s->in1 == nil) return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        s->in0 = uvs_alloc((size_t)na * ne * ns * 8u);
        if (s->in0 == nil ||
            !uvs_alloc_common(s, (size_t)nz * nx * 2u, 11u * (size_t)nx, nx, 0u)) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        uvs_rx r = cp ? uvs_rx_of_cpwc(&s->cpwc) : uvs_rx_of_das(&s->das);
        float *ex = (float *)(cp ? s->in2 : s->in1).contents;
        uvs_rx_scene(&r, ang, (float *)s->in0.contents, ex);
        for (uint32_t i = 0u; i < nx; i++) s->aux[i] = x0 + (float)i * dx;
        uvs_ref_rx(&r, (const float *)s->in0.contents, ang, ex, s->ref);
        s->has_mps = uvs_setup_rx_mps(s, &r, (const float *)s->in0.contents, ang, ex);
        *bytes = (double)na * ne * ns * 8.0 + (double)nz * nx * 8.0;
        *flops = (double)nz * nx * ne * na * 40.0;
        return BM_OK;
    }
    case UVS_STOLT: {
        const uint32_t nf = s->d0, nt = s->d1, nx = s->d2;
        s->stolt = bm_ultrasound_stolt_params_default(nf, nt, nx);
        s->stolt.dx = 3.0e-4f;
        if (bm_ultrasound_stolt_params_check(&s->stolt) != BM_OK) {
            return uvs_fail(s, m, ms, BM_ERR_ARG,
                            "stolt needs power-of-two Nz and Nx in [8, 1024]");
        }
        const uint32_t nmax = nt > nx ? nt : nx;
        uint64_t mem = (uint64_t)nf * nt * nx * 40u;
        if (mem > UVS_MAX_RAM_BYTES) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "case exceeds the memory cap");
        }
        s->in0 = uvs_alloc((size_t)nf * nt * nx * 4u);
        if (s->in0 == nil ||
            !uvs_alloc_common(s, (size_t)nf * nt * nx * 2u, 6u * (size_t)nmax, nmax, 0u)) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        float *rf = (float *)s->in0.contents;
        uint32_t seed = 0x2034u;
        const double c = s->stolt.c, fsr = s->stolt.fs, ddx = s->stolt.dx;
        const double dzz = c / (2.0 * fsr), sig = 2.0 / fsr, f0 = 0.25 * fsr;
        for (uint32_t f = 0u; f < nf; f++) {
            float *fr = rf + (size_t)f * nt * nx;
            for (size_t i = 0u; i < (size_t)nt * nx; i++) {
                fr[i] = (float)(0.02 * (uvs_randu(&seed) - 0.5));
            }
            for (int k = 0; k < 6; k++) {
                double xs = (0.25 + 0.5 * uvs_randu(&seed)) * nx * ddx;
                double zs = (0.15 + 0.5 * uvs_randu(&seed)) * nt * dzz;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = x * ddx;
                    double tau = (zs + sqrt((xx - xs) * (xx - xs) + zs * zs)) / c;
                    int32_t tc = (int32_t)(tau * fsr);
                    for (int32_t t = tc - 12; t <= tc + 12; t++) {
                        if (t < 0 || t >= (int32_t)nt) continue;
                        double tt = (double)t / fsr - tau;
                        fr[(size_t)t * nx + x] += (float)(exp(-0.5 * (tt / sig) * (tt / sig)) *
                                                         cos(2.0 * UVS_PI * f0 * tt));
                    }
                }
            }
        }
        for (uint32_t k = 0u; k < nmax / 2u; k++) {
            s->aux[2u * k] = (float)cos(-2.0 * UVS_PI * k / nmax);
            s->aux[2u * k + 1u] = (float)sin(-2.0 * UVS_PI * k / nmax);
        }
        s->fft_t = vDSP_create_fftsetup(uvs_log2(nmax), kFFTRadix2);
        s->fft_x = vDSP_create_fftsetup(uvs_log2(nmax), kFFTRadix2);
        if (s->fft_t == NULL || s->fft_x == NULL) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "vDSP FFT setup failed");
        }
        uvs_ref_stolt(&s->stolt, rf, s->ref);
        s->has_mps = uvs_build_stolt_mps(s, rf);
        *bytes = (double)nf * nt * nx * 12.0;
        *flops = (double)nf * nt * nx * (10.0 * (uvs_log2(nt) + uvs_log2(nx)) + 20.0);
        return BM_OK;
    }
    case UVS_WV: {
        const uint32_t n = s->d0, steps = s->d1;
        s->wv = bm_ultrasound_westervelt_params_default(1u, n, n, steps);
        s->wv.beta = 3.5f;
        s->wv.delta = 4.5e-6f;
        s->wv.sponge_width = n / 16u;
        s->wv.sponge_strength = 0.3f;
        if (bm_ultrasound_westervelt_params_check(&s->wv) != BM_OK) {
            return uvs_fail(s, m, ms, BM_ERR_ARG, "westervelt dimensions out of bounds");
        }
        const size_t cells = (size_t)n * n;
        if (cells * 4u * 12u > UVS_MAX_RAM_BYTES) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "case exceeds the memory cap");
        }
        s->in0 = uvs_alloc(cells * 4u);
        if (s->in0 == nil || !uvs_alloc_common(s, cells, cells, cells, UVS_THREADS * 4u * n)) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        free(s->ws);
        s->ws = (float *)calloc(3u * cells, sizeof(float));
        if (s->ws == NULL) return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        uvs_wv_scene(&s->wv, (float *)s->in0.contents);
        for (uint32_t iz = 0u; iz < n; iz++) {
            for (uint32_t ix = 0u; ix < n; ix++) {
                uint32_t dxd = ix < n - 1u - ix ? ix : n - 1u - ix;
                uint32_t dzd = iz < n - 1u - iz ? iz : n - 1u - iz;
                s->aux[(size_t)iz * n + ix] =
                    (float)(uvs_sponge_d(dxd, s->wv.sponge_width, s->wv.sponge_strength) *
                            uvs_sponge_d(dzd, s->wv.sponge_width, s->wv.sponge_strength));
            }
        }
        uvs_ref_wv(&s->wv, (const float *)s->in0.contents, s->ref);
        s->has_mps = uvs_build_wv_mps(s);
        *bytes = (double)cells * 12.0 * steps;
        *flops = (double)cells * 45.0 * steps;
        return BM_OK;
    }
    case UVS_DOP: {
        const uint32_t npix = s->d0, np = s->d1;
        s->dop = bm_ultrasound_doppler_params_default(npix, np);
        s->dop.wall = BM_ULTRASOUND_WALL_LINEAR;
        if (bm_ultrasound_doppler_params_check(&s->dop) != BM_OK) {
            return uvs_fail(s, m, ms, BM_ERR_ARG, "doppler dimensions out of bounds");
        }
        if ((uint64_t)npix * np * 8u * 3u > UVS_MAX_RAM_BYTES) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "case exceeds the memory cap");
        }
        s->in0 = uvs_alloc((size_t)npix * np * 8u);
        if (s->in0 == nil ||
            !uvs_alloc_common(s, npix, 4u * 256u * (size_t)np + 4u * 256u, (size_t)np * np, 0u)) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        uvs_dop_scene(npix, np, (float *)s->in0.contents);
        double *P = (double *)malloc((size_t)np * np * sizeof(double));
        if (P == NULL) return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        uvs_dop_projector(np, s->dop.wall, P);
        for (size_t i = 0u; i < (size_t)np * np; i++) s->aux[i] = (float)P[i];
        uvs_ref_dop(&s->dop, (const float *)s->in0.contents, P, s->ref);
        free(P);
        s->has_mps = uvs_build_dop_mps(s);
        *bytes = (double)npix * np * 8.0 + (double)npix * 4.0;
        *flops = (double)npix * np * 30.0;
        return BM_OK;
    }
    case UVS_PAT: {
        const uint32_t n = s->d0, ns = s->d1;
        s->pat = bm_ultrasound_pat_params_default(1u, ns, 8u, n, n);
        s->pat.dx = 1.0e-4f;
        s->pat.dy = 1.0e-4f;
        s->pat.x0 = -(float)(n / 2u) * s->pat.dx;
        s->pat.y0 = s->pat.x0;
        double rad = 0.75 * n * 1.0e-4;
        s->pat.n_t = (uint32_t)ceil((rad + 0.75 * n * 1.0e-4) / s->pat.c * s->pat.fs) + 8u;
        if (bm_ultrasound_pat_params_check(&s->pat) != BM_OK) {
            return uvs_fail(s, m, ms, BM_ERR_ARG, "pat dimensions out of bounds");
        }
        const uint32_t nt = s->pat.n_t;
        if ((uint64_t)ns * nt * 12u + (uint64_t)n * n * 24u > UVS_MAX_RAM_BYTES) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "case exceeds the memory cap");
        }
        s->in0 = uvs_alloc((size_t)ns * nt * 4u);
        s->in1 = uvs_alloc((size_t)ns * 8u);
        size_t wsn = 4u * (size_t)n > nt ? 4u * (size_t)n : nt;
        if (s->in0 == nil || s->in1 == nil ||
            !uvs_alloc_common(s, (size_t)n * n, wsn, (size_t)ns * nt, (size_t)nt + n)) {
            return uvs_fail(s, m, ms, BM_ERR_MEMORY, "out of memory");
        }
        uvs_pat_scene(&s->pat, (float *)s->in1.contents, (float *)s->in0.contents);
        for (uint32_t k = 0u; k < nt; k++) s->aux2[k] = s->pat.t0 + (float)k / s->pat.fs;
        for (uint32_t i = 0u; i < n; i++) s->aux2[nt + i] = s->pat.x0 + (float)i * s->pat.dx;
        uvs_ref_pat(&s->pat, (const float *)s->in1.contents, (const float *)s->in0.contents,
                    s->ref);
        s->has_mps = uvs_build_pat_mps(s);
        *bytes = (double)ns * nt * 4.0 + (double)n * n * 4.0;
        *flops = (double)n * n * ns * 15.0;
        return BM_OK;
    }
    }
    return uvs_fail(s, m, ms, BM_ERR_ARG, "unknown case");
}

bm_status vs_ultrasound_prepare(const vs_request *request, vs_pair *pair,
                                char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status st = uvs_open_metal(message, message_size);
        if (st != BM_OK) return st;
        static const struct {
            const char *name;
            uvs_kind kind;
            int dims;
        } table[] = {
            {"ultrasound.hetero.das.f32", UVS_DAS, 3},
            {"ultrasound.hetero.cpwc.f32", UVS_CPWC, 3},
            {"gpu.ultrasound.stolt.f32", UVS_STOLT, 3},
            {"gpu.ultrasound.westervelt.f32", UVS_WV, 2},
            {"ultrasound.hetero.doppler.f32", UVS_DOP, 2},
            {"ultrasound.hetero.pat.f32", UVS_PAT, 2},
        };
        int ti = -1;
        for (int i = 0; i < 6; i++) {
            if (strcmp(request->name, table[i].name) == 0) ti = i;
        }
        if (ti < 0) {
            snprintf(message, message_size, "unknown ultrasound case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != table[ti].dims) {
            snprintf(message, message_size, "'%s' wants %d dimensions", request->name,
                     table[ti].dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < table[ti].dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of range", i);
                return BM_ERR_ARG;
            }
        }
        uvs_state *s = (uvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = table[ti].kind;
        s->d0 = (uint32_t)request->dims[0];
        s->d1 = (uint32_t)request->dims[1];
        s->d2 = table[ti].dims >= 3 ? (uint32_t)request->dims[2] : 0u;
        // The two single-command-buffer solvers run on the GPU alone; the
        // other four split rows, pixels or frames with the CPU.
        bm_ultrasound_mode mode = (s->kind == UVS_STOLT || s->kind == UVS_WV)
                                      ? BM_ULTRASOUND_GPU
                                      : BM_ULTRASOUND_HETERO;
        st = bm_gpu_ultrasound_create((__bridge void *)g_uvs_dev, (__bridge void *)g_uvs_q,
                                      mode, &s->ctx, message, message_size);
        if (st != BM_OK) {
            uvs_release(s);
            return st;
        }
        double bytes = 0.0, flops = 0.0;
        st = uvs_setup(s, message, message_size, &bytes, &flops);
        if (st != BM_OK) return st;

        st = uvs_run_ours(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            uvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) uvs_corrupt(s, VS_OURS, UC_GCD);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = uvs_verify(s, VS_OURS, UC_GCD, pair->check[VS_OURS],
                                               sizeof pair->check[VS_OURS]);

        uvs_cand cands[UVS_MAX_CANDS];
        int nc = 0;
        if (s->has_mps) {
            cands[nc++] = UC_MPSG_EXL1;
            cands[nc++] = UC_MPSG_EXL0;
            cands[nc++] = UC_MPSG_L1;
            cands[nc++] = UC_MPSG_L0;
        }
        cands[nc++] = UC_ACC;
        cands[nc++] = UC_GCD;
        double best = INFINITY;
        int bi = -1;
        char trials[192] = "", last_fail[160] = "";
        size_t tp = 0u;
        for (int ci = 0; ci < nc; ci++) {
            uvs_cand c = cands[ci];
            char note[160] = "";
            bm_status cs = uvs_run_base(s, c);
            int ok = cs == BM_OK && uvs_verify(s, VS_BASE, c, note, sizeof note);
            if (!ok) snprintf(last_fail, sizeof last_fail, "%s:%s", uvs_cand_name(s->kind, c), note);
            double med = INFINITY;
            if (ok) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < UVS_TRIAL_WARM_NS) {
                    if (uvs_run_base(s, c) != BM_OK) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (ok) {
                double ts[UVS_TRIAL_SAMPLES];
                for (int r = 0; r < UVS_TRIAL_SAMPLES && ok; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    if (uvs_run_base(s, c) != BM_OK) ok = 0;
                    ts[r] = (double)(bm_cpu_now_ns() - t0);
                }
                if (ok) {
                    qsort(ts, UVS_TRIAL_SAMPLES, sizeof(double), uvs_cmp_double);
                    med = ts[UVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (ok && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", uvs_cand_name(s->kind, c), med);
                double sh = uvs_shown_4g(med);
                if (sh < best) {
                    best = sh;
                    bi = ci;
                }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", uvs_cand_name(s->kind, c));
            }
            size_t el = strlen(entry);
            if (tp + el + 2u < sizeof trials) {
                if (tp > 0u) trials[tp++] = ' ';
                memcpy(trials + tp, entry, el + 1u);
                tp += el;
            }
        }
        if (bi < 0) {
            snprintf(message, message_size, "no baseline passed (trials: %s, last: %s)", trials,
                     last_fail);
            uvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best = cands[bi];
        st = uvs_run_base(s, s->best);
        if (st != BM_OK) {
            snprintf(message, message_size, "baseline failed: %s", bm_status_str(st));
            uvs_release(s);
            return st;
        }
        if (request->corrupt == VS_BASE) uvs_corrupt(s, VS_BASE, s->best);
        pair->check_pass[VS_BASE] = uvs_verify(s, VS_BASE, s->best, pair->check[VS_BASE],
                                               sizeof pair->check[VS_BASE]);
        for (int w = 0; w < 3; w++) (void)uvs_run_ours(s);
        pair->state = s;
        pair->sample = uvs_sample;
        pair->release = uvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", uvs_cand_name(s->kind, s->best));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials);
        return BM_OK;
    }
}
