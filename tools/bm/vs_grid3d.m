// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/grid3d.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define G3D_VS_TRIAL_SAMPLES 5
#define G3D_VS_TRIAL_WARM_NS 10000000ull
#define G3D_VS_SPIN_TIMEOUT_NS 20000000000ull

typedef enum g3d_vs_case {
    G3D_VS_FFT3D_GPU = 0,
    G3D_VS_STENCIL7_GPU = 1,
    G3D_VS_STENCIL7_HETERO = 2,
    G3D_VS_STENCIL27_GPU = 3,
    G3D_VS_WAVE3D_GPU = 4,
    G3D_VS_DWCONV3D_GPU = 5,
} g3d_vs_case;

static id<MTLDevice> g_g3d_dev;
static id<MTLCommandQueue> g_g3d_queue;
static id<MTLSharedEvent> g_g3d_ev;
static uint64_t g_g3d_sig;

static bm_status open_g3d_metal(char *message, size_t message_size)
{
    if (g_g3d_dev != nil) {
        return BM_OK;
    }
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
    g_g3d_dev = dev;
    g_g3d_queue = q;
    g_g3d_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [g_g3d_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                  options:MTLResourceStorageModeShared];
}

static void fill_f32(float *p, size_t n, uint64_t seed, double scale)
{
    uint64_t rng = seed;
    for (size_t i = 0u; i < n; i++) {
        int32_t v = (int32_t)(splitmix64(&rng) & 2047u) - 1024;
        p[i] = (float)(((double)v / 1024.0) * scale);
    }
}

static int is_pow2_u32(uint32_t n)
{
    return n >= 2u && (n & (n - 1u)) == 0u;
}

static uint32_t log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) {
        k++;
    }
    return k;
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t sig = ++g_g3d_sig;
        [cb encodeSignalEvent:g_g3d_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_g3d_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > G3D_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
        return BM_ERR_GPU;
    }
    if (gpu_ns_out != NULL) {
        CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
        *gpu_ns_out = (e > s && s > 0.0) ? (e - s) * 1e9 : 0.0;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Candidate Object (MPSGraph L1/L0/exL1/exL0 + 10-core Accelerate vDSP)
// ---------------------------------------------------------------------------

@interface BMVsGrid3dCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) int isCpuVdsp;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execInputs;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execResults;
@end

@implementation BMVsGrid3dCand
@end

static BMVsGrid3dCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsGrid3dCand *cand = [BMVsGrid3dCand new];
    cand.name = name;
    cand.isCpuVdsp = 0;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.graph = g;
    cand.feeds = feeds;
    cand.results = results;

    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        NSArray<MPSGraphTensor *> *targets = results.allKeys;
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_g3d_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:targets
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) {
            return nil;
        }
        NSMutableArray<MPSGraphTensorData *> *ord_in = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *td = feeds[t];
            if (td == nil) {
                return nil;
            }
            [ord_in addObject:td];
        }
        NSMutableArray<MPSGraphTensorData *> *ord_out = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *td = results[t];
            if (td == nil) {
                return nil;
            }
            [ord_out addObject:td];
        }
        cand.exec = exec;
        cand.execInputs = ord_in;
        cand.execResults = ord_out;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_variants(
    NSMutableArray<BMVsGrid3dCand *> *list, NSString *prefix, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results)
{
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsGrid3dCand *c =
                make_mpsg_cand(nm, g, feeds, results, opts[oi], ex);
            if (c != nil) {
                [list addObject:c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct g3d_vs_state {
    g3d_vs_case which;
    uint32_t dz, dy, dx;
    uint32_t channels;
    uint32_t n_steps;

    bm_grid3d_fft_desc fft_desc;
    bm_grid3d_stencil_desc st_desc;
    bm_grid3d_wave_desc wave_desc;
    bm_grid3d_dw_conv_desc dw_desc;

    float w7[7];
    float w27[27];

    bm_gpu_grid3d *eng;
    int ours_use_event;
    int is_hetero;

    // Ours Metal buffers
    id<MTLBuffer> o_in0;
    id<MTLBuffer> o_in1;
    id<MTLBuffer> o_w;
    id<MTLBuffer> o_bias;
    id<MTLBuffer> o_out0;
    id<MTLBuffer> o_out1;

    // Base Metal buffers
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_w;
    id<MTLBuffer> b_bias;
    id<MTLBuffer> b_out0;
    id<MTLBuffer> b_out1;

    // Preallocated Accelerate vDSP buffers/setups (strictly outside timing!)
    FFTSetup vdsp_fft_setup;
    float *vdsp_re_in;
    float *vdsp_im_in;
    float *vdsp_re_out;
    float *vdsp_im_out;
    float *vdsp_in;
    float *vdsp_out;

    BMVsGrid3dCand *winner;
    double base_gpu_ns;
    double ours_gpu_ns;
} g3d_vs_state;

typedef struct g3d_vs_ref {
    double *re;
    double *im;
    double *out0;
    double *out1;
} g3d_vs_ref;

static void ref_free(g3d_vs_ref *r)
{
    free(r->re);
    free(r->im);
    free(r->out0);
    free(r->out1);
    memset(r, 0, sizeof *r);
}

static void g3d_vs_release(void *ptr)
{
    g3d_vs_state *st = (g3d_vs_state *)ptr;
    if (!st) {
        return;
    }
    @autoreleasepool {
        bm_gpu_grid3d_free(st->eng);
        if (st->vdsp_fft_setup) {
            vDSP_destroy_fftsetup(st->vdsp_fft_setup);
        }
        free(st->vdsp_re_in);
        free(st->vdsp_im_in);
        free(st->vdsp_re_out);
        free(st->vdsp_im_out);
        free(st->vdsp_in);
        free(st->vdsp_out);

        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_w = nil;
        st->o_bias = nil;
        st->o_out0 = nil;
        st->o_out1 = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_w = nil;
        st->b_bias = nil;
        st->b_out0 = nil;
        st->b_out1 = nil;
        st->winner = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Independent 10-Core Pure-Double References (100% Element Verification)
// ---------------------------------------------------------------------------

static void ref_fft1d_f64(double *re, double *im, uint32_t n)
{
    // Bit-reversal permutation
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    const double pi = 3.14159265358979323846264338327950288;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        double ang = -2.0 * pi / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t k = 0u; k < half; k++) {
                uint32_t u = i + k, v = i + k + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] = re[u] + vr;
                im[u] = im[u] + vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

static bm_status build_fft3d_ref(const g3d_vs_state *st, g3d_vs_ref *ref)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    size_t vol = (size_t)dz * plane;
    ref->re = (double *)malloc(vol * sizeof(double));
    ref->im = (double *)malloc(vol * sizeof(double));
    if (!ref->re || !ref->im) {
        return BM_ERR_MEMORY;
    }
    const bm_cfloat *src = (const bm_cfloat *)st->o_in0.contents;
    double *rr = ref->re, *ri = ref->im;
    for (size_t i = 0u; i < vol; i++) {
        rr[i] = (double)src[i].re;
        ri[i] = (double)src[i].im;
    }
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;

    // Pass 1: X-rows
    size_t nrows = (size_t)dz * dy;
    dispatch_apply(parts, q, ^(size_t p) {
        size_t r0 = (nrows * p) / parts;
        size_t r1 = (nrows * (p + 1u)) / parts;
        for (size_t r = r0; r < r1; r++) {
            ref_fft1d_f64(rr + r * dx, ri + r * dx, dx);
        }
    });

    // Pass 2: Y-columns within each Z plane
    dispatch_apply(parts, q, ^(size_t p) {
        size_t z0 = ((size_t)dz * p) / parts;
        size_t z1 = ((size_t)dz * (p + 1u)) / parts;
        double tr[512], ti[512];
        for (size_t z = z0; z < z1; z++) {
            double *pr = rr + z * plane;
            double *pi = ri + z * plane;
            for (uint32_t x = 0u; x < dx; x++) {
                for (uint32_t y = 0u; y < dy; y++) {
                    tr[y] = pr[(size_t)y * dx + x];
                    ti[y] = pi[(size_t)y * dx + x];
                }
                ref_fft1d_f64(tr, ti, dy);
                for (uint32_t y = 0u; y < dy; y++) {
                    pr[(size_t)y * dx + x] = tr[y];
                    pi[(size_t)y * dx + x] = ti[y];
                }
            }
        }
    });

    // Pass 3: Z-pencils
    dispatch_apply(parts, q, ^(size_t p) {
        size_t c0 = (plane * p) / parts;
        size_t c1 = (plane * (p + 1u)) / parts;
        double tr[512], ti[512];
        for (size_t c = c0; c < c1; c++) {
            for (uint32_t z = 0u; z < dz; z++) {
                tr[z] = rr[(size_t)z * plane + c];
                ti[z] = ri[(size_t)z * plane + c];
            }
            ref_fft1d_f64(tr, ti, dz);
            for (uint32_t z = 0u; z < dz; z++) {
                rr[(size_t)z * plane + c] = tr[z];
                ri[(size_t)z * plane + c] = ti[z];
            }
        }
    });
    return BM_OK;
}

static bm_status build_stencil7_ref(const g3d_vs_state *st, g3d_vs_ref *ref)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    size_t vol = (size_t)dz * plane;
    ref->out0 = (double *)malloc(vol * sizeof(double));
    if (!ref->out0) {
        return BM_ERR_MEMORY;
    }
    const float *in = (const float *)st->o_in0.contents;
    double *out = ref->out0;
    double w0 = st->w7[0], w1 = st->w7[1], w2 = st->w7[2], w3 = st->w7[3];
    double w4 = st->w7[4], w5 = st->w7[5], w6 = st->w7[6];
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;
    dispatch_apply(parts, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
        uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < dy; y++) {
                const float *rc = in + (size_t)z * plane + (size_t)y * dx;
                const float *rym = y > 0u ? (rc - dx) : NULL;
                const float *ryp = y + 1u < dy ? (rc + dx) : NULL;
                const float *rzm = z > 0u ? (rc - plane) : NULL;
                const float *rzp = z + 1u < dz ? (rc + plane) : NULL;
                double *dst = out + (size_t)z * plane + (size_t)y * dx;
                for (uint32_t x = 0u; x < dx; x++) {
                    double vc = (double)rc[x];
                    double xm = x > 0u ? (double)rc[x - 1u] : 0.0;
                    double xp = x + 1u < dx ? (double)rc[x + 1u] : 0.0;
                    double ym = rym ? (double)rym[x] : 0.0;
                    double yp = ryp ? (double)ryp[x] : 0.0;
                    double zm = rzm ? (double)rzm[x] : 0.0;
                    double zp = rzp ? (double)rzp[x] : 0.0;
                    dst[x] = w0 * vc + w1 * xm + w2 * xp + w3 * ym + w4 * yp +
                             w5 * zm + w6 * zp;
                }
            }
        }
    });
    return BM_OK;
}

static bm_status build_stencil27_ref(const g3d_vs_state *st, g3d_vs_ref *ref)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    size_t vol = (size_t)dz * plane;
    ref->out0 = (double *)malloc(vol * sizeof(double));
    if (!ref->out0) {
        return BM_ERR_MEMORY;
    }
    const float *in = (const float *)st->o_in0.contents;
    double *out = ref->out0;
    double w[27];
    for (int i = 0; i < 27; i++) {
        w[i] = (double)st->w27[i];
    }
    const double *wp = w;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;
    dispatch_apply(parts, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
        uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < dy; y++) {
                double *dst = out + (size_t)z * plane + (size_t)y * dx;
                for (uint32_t x = 0u; x < dx; x++) {
                    double acc = 0.0;
                    for (int oz = -1; oz <= 1; oz++) {
                        int zi = (int)z + oz;
                        if (zi < 0 || zi >= (int)dz) {
                            continue;
                        }
                        for (int oy = -1; oy <= 1; oy++) {
                            int yi = (int)y + oy;
                            if (yi < 0 || yi >= (int)dy) {
                                continue;
                            }
                            const float *row =
                                in + (size_t)zi * plane + (size_t)yi * dx;
                            int wbase = (oz + 1) * 9 + (oy + 1) * 3;
                            if (x > 0u) {
                                acc += wp[wbase] * (double)row[x - 1u];
                            }
                            acc += wp[wbase + 1] * (double)row[x];
                            if (x + 1u < dx) {
                                acc += wp[wbase + 2] * (double)row[x + 1u];
                            }
                        }
                    }
                    dst[x] = acc;
                }
            }
        }
    });
    return BM_OK;
}

static bm_status build_wave3d_ref(const g3d_vs_state *st, g3d_vs_ref *ref)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    size_t vol = (size_t)dz * plane;
    double *u0 = (double *)malloc(vol * sizeof(double));
    double *u1 = (double *)malloc(vol * sizeof(double));
    double *u2 = (double *)malloc(vol * sizeof(double));
    if (!u0 || !u1 || !u2) {
        free(u0);
        free(u1);
        free(u2);
        return BM_ERR_MEMORY;
    }
    const float *p_in = (const float *)st->o_in0.contents;
    const float *c_in = (const float *)st->o_in1.contents;
    for (size_t i = 0u; i < vol; i++) {
        u0[i] = (double)p_in[i];
        u1[i] = (double)c_in[i];
    }
    double c2 = (double)st->wave_desc.c2;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;
    double *prev = u0, *curr = u1, *next = u2;
    for (uint32_t s = 0u; s < st->n_steps; s++) {
        const double *cp = curr;
        const double *pp = prev;
        double *np = next;
        dispatch_apply(parts, q, ^(size_t p) {
            uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
            uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
            for (uint32_t z = z0; z < z1; z++) {
                for (uint32_t y = 0u; y < dy; y++) {
                    size_t row_off = (size_t)z * plane + (size_t)y * dx;
                    const double *rc = cp + row_off;
                    const double *rp = pp + row_off;
                    const double *rym = y > 0u ? (rc - dx) : NULL;
                    const double *ryp = y + 1u < dy ? (rc + dx) : NULL;
                    const double *rzm = z > 0u ? (rc - plane) : NULL;
                    const double *rzp = z + 1u < dz ? (rc + plane) : NULL;
                    double *dst = np + row_off;
                    for (uint32_t x = 0u; x < dx; x++) {
                        double vc = rc[x];
                        double xm = x > 0u ? rc[x - 1u] : 0.0;
                        double xp = x + 1u < dx ? rc[x + 1u] : 0.0;
                        double ym = rym ? rym[x] : 0.0;
                        double yp = ryp ? ryp[x] : 0.0;
                        double zm = rzm ? rzm[x] : 0.0;
                        double zp = rzp ? rzp[x] : 0.0;
                        double lap = xm + xp + ym + yp + zm + zp - 6.0 * vc;
                        dst[x] = 2.0 * vc - rp[x] + c2 * lap;
                    }
                }
            }
        });
        double *tmp = prev;
        prev = curr;
        curr = next;
        next = tmp;
    }
    free(next);
    ref->out0 = curr;
    ref->out1 = prev;
    return BM_OK;
}

static bm_status build_dwconv3d_ref(const g3d_vs_state *st, g3d_vs_ref *ref)
{
    uint32_t C = st->channels, dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    size_t vol = (size_t)dz * plane;
    size_t tot = (size_t)C * vol;
    ref->out0 = (double *)malloc(tot * sizeof(double));
    if (!ref->out0) {
        return BM_ERR_MEMORY;
    }
    const float *in = (const float *)st->o_in0.contents;
    const float *weights = (const float *)st->o_w.contents;
    const float *bias = (const float *)st->o_bias.contents;
    double *out = ref->out0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t total_z = (size_t)C * dz;
    const size_t parts = 10u;
    dispatch_apply(parts, q, ^(size_t p) {
        size_t cz0 = (total_z * p) / parts;
        size_t cz1 = (total_z * (p + 1u)) / parts;
        for (size_t cz = cz0; cz < cz1; cz++) {
            uint32_t c = (uint32_t)(cz / dz);
            uint32_t z = (uint32_t)(cz % dz);
            const float *cin = in + (size_t)c * vol;
            double *cout = out + (size_t)c * vol;
            const float *w = weights + (size_t)c * 27u;
            double bv = (double)bias[c];
            for (uint32_t y = 0u; y < dy; y++) {
                double *dst = cout + (size_t)z * plane + (size_t)y * dx;
                for (uint32_t x = 0u; x < dx; x++) {
                    double acc = bv;
                    for (int oz = -1; oz <= 1; oz++) {
                        int zi = (int)z + oz;
                        if (zi < 0 || zi >= (int)dz) {
                            continue;
                        }
                        for (int oy = -1; oy <= 1; oy++) {
                            int yi = (int)y + oy;
                            if (yi < 0 || yi >= (int)dy) {
                                continue;
                            }
                            const float *row =
                                cin + (size_t)zi * plane + (size_t)yi * dx;
                            int wbase = (oz + 1) * 9 + (oy + 1) * 3;
                            if (x > 0u) {
                                acc += (double)w[wbase] * (double)row[x - 1u];
                            }
                            acc += (double)w[wbase + 1] * (double)row[x];
                            if (x + 1u < dx) {
                                acc +=
                                    (double)w[wbase + 2] * (double)row[x + 1u];
                            }
                        }
                    }
                    dst[x] = acc > 0.0 ? acc : 0.0;
                }
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Element Parallel Pure-Double Verification
// ---------------------------------------------------------------------------

static void check_f32_arr(const float *got, const double *ref, size_t n,
                          double atol, double rtol, double *max_err_out,
                          size_t *bad_out, size_t *nonfin_out)
{
    const size_t parts = 10u;
    double p_max[10] = {0};
    size_t p_bad[10] = {0};
    size_t p_nf[10] = {0};
    double *pm = p_max;
    size_t *pb = p_bad;
    size_t *pnf = p_nf;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       size_t i0 = (n * p) / parts;
                       size_t i1 = (n * (p + 1u)) / parts;
                       double me = 0.0;
                       size_t b = 0u, nf = 0u;
                       for (size_t i = i0; i < i1; i++) {
                           float v = got[i];
                           if (!isfinite(v)) {
                               nf++;
                               continue;
                           }
                           double rv = ref[i];
                           double e = fabs((double)v - rv);
                           if (e > me) {
                               me = e;
                           }
                           if (e > atol + rtol * fabs(rv)) {
                               b++;
                           }
                       }
                       pm[p] = me;
                       pb[p] = b;
                       pnf[p] = nf;
                   });
    double me = 0.0;
    size_t bad = 0u, nf = 0u;
    for (size_t p = 0u; p < parts; p++) {
        if (p_max[p] > me) {
            me = p_max[p];
        }
        bad += p_bad[p];
        nf += p_nf[p];
    }
    *max_err_out = me;
    *bad_out = bad;
    *nonfin_out = nf;
}

static void check_fft_arr(const bm_cfloat *interleaved, const float *sp_re,
                          const float *sp_im, const double *ref_re,
                          const double *ref_im, size_t n, double *rel_l2_out,
                          double *max_err_out, size_t *nonfin_out)
{
    const size_t parts = 10u;
    double p_max[10] = {0};
    double p_en[10] = {0};
    double p_rn[10] = {0};
    size_t p_nf[10] = {0};
    double *pm = p_max, *pe = p_en, *pr = p_rn;
    size_t *pnf = p_nf;
    dispatch_apply(parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t p) {
                       size_t i0 = (n * p) / parts;
                       size_t i1 = (n * (p + 1u)) / parts;
                       double me = 0.0, en = 0.0, rn = 0.0;
                       size_t nf = 0u;
                       for (size_t i = i0; i < i1; i++) {
                           float gr = interleaved ? interleaved[i].re : sp_re[i];
                           float gi = interleaved ? interleaved[i].im : sp_im[i];
                           if (!isfinite(gr) || !isfinite(gi)) {
                               nf++;
                               continue;
                           }
                           double dr = (double)gr - ref_re[i];
                           double di = (double)gi - ref_im[i];
                           double ae = fmax(fabs(dr), fabs(di));
                           if (ae > me) {
                               me = ae;
                           }
                           en += dr * dr + di * di;
                           rn += ref_re[i] * ref_re[i] + ref_im[i] * ref_im[i];
                       }
                       pm[p] = me;
                       pe[p] = en;
                       pr[p] = rn;
                       pnf[p] = nf;
                   });
    double me = 0.0, en = 0.0, rn = 0.0;
    size_t nf = 0u;
    for (size_t p = 0u; p < parts; p++) {
        if (p_max[p] > me) {
            me = p_max[p];
        }
        en += p_en[p];
        rn += p_rn[p];
        nf += p_nf[p];
    }
    *max_err_out = me;
    *rel_l2_out = sqrt(en) / fmax(sqrt(rn), 1e-30);
    *nonfin_out = nf;
}

static void verify_side(const g3d_vs_state *st, const g3d_vs_ref *ref, int side,
                        int is_vdsp, int do_corrupt, int *pass_out, char *txt,
                        size_t txt_sz)
{
    size_t vol = (size_t)st->dz * st->dy * st->dx;
    switch (st->which) {
    case G3D_VS_FFT3D_GPU: {
        bm_cfloat *inter = NULL;
        float *sre = NULL, *sim = NULL;
        if (side == VS_OURS) {
            inter = (bm_cfloat *)st->o_out0.contents;
            if (do_corrupt) {
                inter[0].re = NAN;
            }
        } else if (is_vdsp) {
            sre = st->vdsp_re_out;
            sim = st->vdsp_im_out;
            if (do_corrupt) {
                sre[0] = NAN;
            }
        } else {
            inter = (bm_cfloat *)st->b_out0.contents;
            if (do_corrupt) {
                inter[0].re = NAN;
            }
        }
        double rel = 0.0, me = 0.0;
        size_t nf = 0u;
        check_fft_arr(inter, sre, sim, ref->re, ref->im, vol, &rel, &me, &nf);
        *pass_out = (nf == 0u && rel <= 1e-5) ? 1 : 0;
        snprintf(txt, txt_sz, "rel_l2=%.3g max_err=%.3g nf=%zu bound=acc_f32",
                 shown_4g(rel), shown_4g(me), nf);
        break;
    }
    case G3D_VS_STENCIL7_GPU:
    case G3D_VS_STENCIL7_HETERO:
    case G3D_VS_STENCIL27_GPU: {
        float *gp = NULL;
        if (side == VS_OURS) {
            gp = (float *)st->o_out0.contents;
        } else if (is_vdsp) {
            gp = st->vdsp_out;
        } else {
            gp = (float *)st->b_out0.contents;
        }
        if (do_corrupt) {
            gp[0] = NAN;
        }
        double me = 0.0;
        size_t bad = 0u, nf = 0u;
        check_f32_arr(gp, ref->out0, vol, 5e-5, 2e-5, &me, &bad, &nf);
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz, "max_err=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me), bad, nf);
        break;
    }
    case G3D_VS_WAVE3D_GPU: {
        float *gc = (float *)(side == VS_OURS ? st->o_out0.contents
                                              : st->b_out0.contents);
        float *gp = (float *)(side == VS_OURS ? st->o_out1.contents
                                              : st->b_out1.contents);
        if (do_corrupt) {
            gc[0] = NAN;
        }
        double me0 = 0.0, me1 = 0.0;
        size_t b0 = 0u, nf0 = 0u, b1 = 0u, nf1 = 0u;
        double atol = 5e-5 * (double)st->n_steps;
        double rtol = 2e-5 * (double)st->n_steps;
        check_f32_arr(gc, ref->out0, vol, atol, rtol, &me0, &b0, &nf0);
        check_f32_arr(gp, ref->out1, vol, atol, rtol, &me1, &b1, &nf1);
        double me = fmax(me0, me1);
        size_t bad = b0 + b1, nf = nf0 + nf1;
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz, "max_err=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me), bad, nf);
        break;
    }
    case G3D_VS_DWCONV3D_GPU: {
        size_t tot = (size_t)st->channels * vol;
        float *gp = NULL;
        if (side == VS_OURS) {
            gp = (float *)st->o_out0.contents;
        } else if (is_vdsp) {
            gp = st->vdsp_out;
        } else {
            gp = (float *)st->b_out0.contents;
        }
        if (do_corrupt) {
            gp[0] = NAN;
        }
        double me = 0.0;
        size_t bad = 0u, nf = 0u;
        check_f32_arr(gp, ref->out0, tot, 5e-5, 2e-5, &me, &bad, &nf);
        *pass_out = (bad == 0u && nf == 0u) ? 1 : 0;
        snprintf(txt, txt_sz, "max_err=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(me), bad, nf);
        break;
    }
    }
}

// ---------------------------------------------------------------------------
// 10-Core Accelerate vDSP Baselines (Zero Layout/Copy/Malloc Tax!)
// ---------------------------------------------------------------------------

static void run_vdsp_fft3d(const g3d_vs_state *st)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    vDSP_Length lx = log2_u32(dx);
    vDSP_Length ly = log2_u32(dy);
    vDSP_Length lz = log2_u32(dz);
    FFTSetup setup = st->vdsp_fft_setup;
    float *rin = st->vdsp_re_in, *iin = st->vdsp_im_in;
    float *rout = st->vdsp_re_out, *iout = st->vdsp_im_out;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;

    dispatch_apply(parts, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
        uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            size_t off = (size_t)z * plane;
            DSPSplitComplex a = {rin + off, iin + off};
            DSPSplitComplex c = {rout + off, iout + off};
            vDSP_fft2d_zop(setup, &a, 1, 0, &c, 1, 0, lx, ly,
                           kFFTDirection_Forward);
        }
    });

    dispatch_apply(parts, q, ^(size_t p) {
        size_t c0 = (plane * p) / parts;
        size_t c1 = (plane * (p + 1u)) / parts;
        if (c1 > c0) {
            DSPSplitComplex zc = {rout + c0, iout + c0};
            vDSP_fftm_zip(setup, &zc, (vDSP_Stride)plane, 1, lz,
                          (vDSP_Length)(c1 - c0), kFFTDirection_Forward);
        }
    });
}

static void run_vdsp_stencil7(const g3d_vs_state *st)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    size_t plane = (size_t)dy * dx;
    const float *in = st->vdsp_in;
    float *out = st->vdsp_out;
    float w0 = st->w7[0], w1 = st->w7[1], w2 = st->w7[2];
    float w3 = st->w7[3], w4 = st->w7[4], w5 = st->w7[5], w6 = st->w7[6];
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;

    dispatch_apply(parts, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
        uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < dy; y++) {
                size_t off = (size_t)z * plane + (size_t)y * dx;
                const float *rc = in + off;
                float *dst = out + off;
                vDSP_vsmul(rc, 1, &w0, dst, 1, dx);
                if (dx > 1u) {
                    vDSP_vsma(rc, 1, &w1, dst + 1u, 1, dst + 1u, 1, dx - 1u);
                    vDSP_vsma(rc + 1u, 1, &w2, dst, 1, dst, 1, dx - 1u);
                }
                if (y > 0u) {
                    vDSP_vsma(rc - dx, 1, &w3, dst, 1, dst, 1, dx);
                }
                if (y + 1u < dy) {
                    vDSP_vsma(rc + dx, 1, &w4, dst, 1, dst, 1, dx);
                }
                if (z > 0u) {
                    vDSP_vsma(rc - plane, 1, &w5, dst, 1, dst, 1, dx);
                }
                if (z + 1u < dz) {
                    vDSP_vsma(rc + plane, 1, &w6, dst, 1, dst, 1, dx);
                }
            }
        }
    });
}

static void run_vdsp_conv3x3x3_vol(const float *in, float *out, const float *w,
                                   float bias, int do_relu, uint32_t dz,
                                   uint32_t dy, uint32_t dx, uint32_t z0,
                                   uint32_t z1)
{
    size_t plane = (size_t)dy * dx;
    float zero = 0.0f;
    for (uint32_t z = z0; z < z1; z++) {
        for (uint32_t y = 0u; y < dy; y++) {
            float *dst = out + (size_t)z * plane + (size_t)y * dx;
            vDSP_vfill(&bias, dst, 1, dx);
            for (int oz = -1; oz <= 1; oz++) {
                int zi = (int)z + oz;
                if (zi < 0 || zi >= (int)dz) {
                    continue;
                }
                for (int oy = -1; oy <= 1; oy++) {
                    int yi = (int)y + oy;
                    if (yi < 0 || yi >= (int)dy) {
                        continue;
                    }
                    const float *row =
                        in + (size_t)zi * plane + (size_t)yi * dx;
                    int wb = (oz + 1) * 9 + (oy + 1) * 3;
                    float wl = w[wb], wc = w[wb + 1], wr = w[wb + 2];
                    if (dx > 1u && wl != 0.0f) {
                        vDSP_vsma(row, 1, &wl, dst + 1u, 1, dst + 1u, 1,
                                  dx - 1u);
                    }
                    if (wc != 0.0f) {
                        vDSP_vsma(row, 1, &wc, dst, 1, dst, 1, dx);
                    }
                    if (dx > 1u && wr != 0.0f) {
                        vDSP_vsma(row + 1u, 1, &wr, dst, 1, dst, 1, dx - 1u);
                    }
                }
            }
            if (do_relu) {
                vDSP_vthr(dst, 1, &zero, dst, 1, dx);
            }
        }
    }
}

static void run_vdsp_stencil27(const g3d_vs_state *st)
{
    uint32_t dz = st->dz, dy = st->dy, dx = st->dx;
    const float *in = st->vdsp_in;
    float *out = st->vdsp_out;
    const float *w = st->w27;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = 10u;
    dispatch_apply(parts, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)(((uint64_t)dz * p) / parts);
        uint32_t z1 = (uint32_t)(((uint64_t)dz * (p + 1u)) / parts);
        if (z1 > z0) {
            run_vdsp_conv3x3x3_vol(in, out, w, 0.0f, 0, dz, dy, dx, z0, z1);
        }
    });
}

static void run_vdsp_dwconv3d(const g3d_vs_state *st)
{
    uint32_t C = st->channels, dz = st->dz, dy = st->dy, dx = st->dx;
    size_t vol = (size_t)dz * dy * dx;
    const float *in = st->vdsp_in;
    float *out = st->vdsp_out;
    const float *weights = (const float *)st->o_w.contents;
    const float *bias = (const float *)st->o_bias.contents;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    size_t total_z = (size_t)C * dz;
    const size_t parts = 10u;
    dispatch_apply(parts, q, ^(size_t p) {
        size_t cz0 = (total_z * p) / parts;
        size_t cz1 = (total_z * (p + 1u)) / parts;
        size_t cz = cz0;
        while (cz < cz1) {
            uint32_t c = (uint32_t)(cz / dz);
            uint32_t z_start = (uint32_t)(cz % dz);
            uint32_t z_rem = dz - z_start;
            uint32_t z_take = (uint32_t)((cz1 - cz) < z_rem ? (cz1 - cz) : z_rem);
            run_vdsp_conv3x3x3_vol(in + (size_t)c * vol, out + (size_t)c * vol,
                                   weights + (size_t)c * 27u, bias[c], 1, dz,
                                   dy, dx, z_start, z_start + z_take);
            cz += z_take;
        }
    });
}

// ---------------------------------------------------------------------------
// Apple Candidate Builders (MPSGraph L1/L0/exL1/exL0 + 10-core vDSP)
// ---------------------------------------------------------------------------

static void build_fft3d_cands(g3d_vs_state *st,
                              NSMutableArray<BMVsGrid3dCand *> *cands)
{
    NSArray<NSNumber *> *sh = @[@(st->dz), @(st->dy), @(st->dx)];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *ti = [g placeholderWithShape:sh
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"x"];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *to = [g fastFourierTransformWithTensor:ti
                                                      axes:@[@0, @1, @2]
                                                descriptor:fd
                                                      name:@"fft3d"];
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in0
                    shape:sh
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:sh
                 dataType:MPSDataTypeComplexFloat32];
    add_mpsg_variants(cands, @"mpsg.fft3d", g, @{ti : td_in}, @{to : td_out});

    if (st->vdsp_fft_setup != NULL) {
        BMVsGrid3dCand *vc = [BMVsGrid3dCand new];
        vc.name = @"vdsp.3d";
        vc.isCpuVdsp = 1;
        [cands addObject:vc];
    }
}

static MPSGraphTensor *build_shift_laplacian(MPSGraph *g, MPSGraphTensor *u,
                                             uint32_t dz, uint32_t dy,
                                             uint32_t dx, const float w[7])
{
    MPSGraphTensor *pad =
        [g padTensor:u
            withPaddingMode:MPSGraphPaddingModeConstant
                leftPadding:@[@1, @1, @1]
               rightPadding:@[@1, @1, @1]
              constantValue:0.0
                       name:nil];
    NSArray<NSNumber *> *st = @[@1, @1, @1];
    MPSGraphTensor *xm = [g sliceTensor:pad
                                 starts:@[@1, @1, @0]
                                   ends:@[@(dz + 1u), @(dy + 1u), @(dx)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *xp = [g sliceTensor:pad
                                 starts:@[@1, @1, @2]
                                   ends:@[@(dz + 1u), @(dy + 1u), @(dx + 2u)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *ym = [g sliceTensor:pad
                                 starts:@[@1, @0, @1]
                                   ends:@[@(dz + 1u), @(dy), @(dx + 1u)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *yp = [g sliceTensor:pad
                                 starts:@[@1, @2, @1]
                                   ends:@[@(dz + 1u), @(dy + 2u), @(dx + 1u)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *zm = [g sliceTensor:pad
                                 starts:@[@0, @1, @1]
                                   ends:@[@(dz), @(dy + 1u), @(dx + 1u)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *zp = [g sliceTensor:pad
                                 starts:@[@2, @1, @1]
                                   ends:@[@(dz + 2u), @(dy + 1u), @(dx + 1u)]
                                strides:st
                                   name:nil];
    MPSGraphTensor *sum = [g additionWithPrimaryTensor:xm
                                       secondaryTensor:xp
                                                  name:nil];
    sum = [g additionWithPrimaryTensor:sum secondaryTensor:ym name:nil];
    sum = [g additionWithPrimaryTensor:sum secondaryTensor:yp name:nil];
    sum = [g additionWithPrimaryTensor:sum secondaryTensor:zm name:nil];
    sum = [g additionWithPrimaryTensor:sum secondaryTensor:zp name:nil];
    MPSGraphTensor *cw0 = [g constantWithScalar:(double)w[0]
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ct = [g multiplicationWithPrimaryTensor:u
                                            secondaryTensor:cw0
                                                       name:nil];
    if (w[1] == 1.0f && w[2] == 1.0f && w[3] == 1.0f && w[4] == 1.0f &&
        w[5] == 1.0f && w[6] == 1.0f) {
        return [g additionWithPrimaryTensor:ct secondaryTensor:sum name:nil];
    }
    MPSGraphTensor *cw1 = [g constantWithScalar:(double)w[1]
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *st1 = [g multiplicationWithPrimaryTensor:sum
                                             secondaryTensor:cw1
                                                        name:nil];
    return [g additionWithPrimaryTensor:ct secondaryTensor:st1 name:nil];
}

static void build_stencil7_cands(g3d_vs_state *st,
                                 NSMutableArray<BMVsGrid3dCand *> *cands)
{
    // Family 1: MPSGraph convolution3D (NCDHW + OIDHW)
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *xsh = @[@1, @1, @(st->dz), @(st->dy), @(st->dx)];
        NSArray<NSNumber *> *wsh = @[@1, @1, @3, @3, @3];
        MPSGraphTensor *tx = [g placeholderWithShape:xsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:wsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"w"];
        MPSGraphConvolution3DOpDescriptor *cd =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:1
                              strideInY:1
                              strideInZ:1
                        dilationRateInX:1
                        dilationRateInY:1
                        dilationRateInZ:1
                                 groups:1
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        [cd setExplicitPaddingWithPaddingLeft:1
                                 paddingRight:1
                                   paddingTop:1
                                paddingBottom:1
                                 paddingFront:1
                                  paddingBack:1];
        MPSGraphTensor *to = [g convolution3DWithSourceTensor:tx
                                                weightsTensor:tw
                                                   descriptor:cd
                                                         name:@"conv3d_s7"];
        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_w
                        shape:wsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.conv3d", g, @{tx : td_x, tw : td_w},
                          @{to : td_o});
    }
    // Family 2: MPSGraph pad + 7 slice-shifts
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *sh = @[@(st->dz), @(st->dy), @(st->dx)];
        MPSGraphTensor *tx = [g placeholderWithShape:sh
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *to =
            build_shift_laplacian(g, tx, st->dz, st->dy, st->dx, st->w7);
        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.shift", g, @{tx : td_x}, @{to : td_o});
    }
    // Family 3: 10-core Accelerate vDSP
    {
        BMVsGrid3dCand *vc = [BMVsGrid3dCand new];
        vc.name = @"vdsp.10c";
        vc.isCpuVdsp = 1;
        [cands addObject:vc];
    }
}

static void build_stencil27_cands(g3d_vs_state *st,
                                  NSMutableArray<BMVsGrid3dCand *> *cands)
{
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *xsh = @[@1, @1, @(st->dz), @(st->dy), @(st->dx)];
        NSArray<NSNumber *> *wsh = @[@1, @1, @3, @3, @3];
        MPSGraphTensor *tx = [g placeholderWithShape:xsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:wsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"w"];
        MPSGraphConvolution3DOpDescriptor *cd =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:1
                              strideInY:1
                              strideInZ:1
                        dilationRateInX:1
                        dilationRateInY:1
                        dilationRateInZ:1
                                 groups:1
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        [cd setExplicitPaddingWithPaddingLeft:1
                                 paddingRight:1
                                   paddingTop:1
                                paddingBottom:1
                                 paddingFront:1
                                  paddingBack:1];
        MPSGraphTensor *to = [g convolution3DWithSourceTensor:tx
                                                weightsTensor:tw
                                                   descriptor:cd
                                                         name:@"conv3d_s27"];
        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_w
                        shape:wsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.conv3d", g, @{tx : td_x, tw : td_w},
                          @{to : td_o});
    }
    {
        BMVsGrid3dCand *vc = [BMVsGrid3dCand new];
        vc.name = @"vdsp.10c";
        vc.isCpuVdsp = 1;
        [cands addObject:vc];
    }
}

static void build_wave3d_cands(g3d_vs_state *st,
                               NSMutableArray<BMVsGrid3dCand *> *cands)
{
    double c2 = (double)st->wave_desc.c2;
    // Family 1: Unrolled n_steps MPSGraph convolution3D
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *xsh = @[@1, @1, @(st->dz), @(st->dy), @(st->dx)];
        NSArray<NSNumber *> *wsh = @[@1, @1, @3, @3, @3];
        MPSGraphTensor *up = [g placeholderWithShape:xsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"u_prev"];
        MPSGraphTensor *uc = [g placeholderWithShape:xsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"u_curr"];
        MPSGraphTensor *tw = [g placeholderWithShape:wsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"w"];
        MPSGraphConvolution3DOpDescriptor *cd =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:1
                              strideInY:1
                              strideInZ:1
                        dilationRateInX:1
                        dilationRateInY:1
                        dilationRateInZ:1
                                 groups:1
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        [cd setExplicitPaddingWithPaddingLeft:1
                                 paddingRight:1
                                   paddingTop:1
                                paddingBottom:1
                                 paddingFront:1
                                  paddingBack:1];
        MPSGraphTensor *prev = up, *curr = uc;
        for (uint32_t s = 0u; s < st->n_steps; s++) {
            // tw already holds (2 - 6*c2) at center and c2 at 6 face neighbors!
            MPSGraphTensor *conv = [g convolution3DWithSourceTensor:curr
                                                      weightsTensor:tw
                                                         descriptor:cd
                                                               name:nil];
            MPSGraphTensor *nxt = [g subtractionWithPrimaryTensor:conv
                                                  secondaryTensor:prev
                                                             name:nil];
            prev = curr;
            curr = nxt;
        }
        MPSGraphTensorData *td_up = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in1
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_w
                        shape:wsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_oc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_op = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out1
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.conv3d", g,
                          @{up : td_up, uc : td_uc, tw : td_w},
                          @{curr : td_oc, prev : td_op});
    }
    // Family 2: Unrolled n_steps MPSGraph slice-shift
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *sh = @[@(st->dz), @(st->dy), @(st->dx)];
        MPSGraphTensor *up = [g placeholderWithShape:sh
                                            dataType:MPSDataTypeFloat32
                                                name:@"u_prev"];
        MPSGraphTensor *uc = [g placeholderWithShape:sh
                                            dataType:MPSDataTypeFloat32
                                                name:@"u_curr"];
        float wf[7] = {(float)(2.0 - 6.0 * c2),
                       (float)c2,
                       (float)c2,
                       (float)c2,
                       (float)c2,
                       (float)c2,
                       (float)c2};
        MPSGraphTensor *prev = up, *curr = uc;
        for (uint32_t s = 0u; s < st->n_steps; s++) {
            MPSGraphTensor *comb =
                build_shift_laplacian(g, curr, st->dz, st->dy, st->dx, wf);
            MPSGraphTensor *nxt = [g subtractionWithPrimaryTensor:comb
                                                  secondaryTensor:prev
                                                             name:nil];
            prev = curr;
            curr = nxt;
        }
        MPSGraphTensorData *td_up = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in1
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_oc = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_op = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out1
                        shape:sh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.shift", g, @{up : td_up, uc : td_uc},
                          @{curr : td_oc, prev : td_op});
    }
}

static void build_dwconv3d_cands(g3d_vs_state *st,
                                 NSMutableArray<BMVsGrid3dCand *> *cands)
{
    {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *xsh =
            @[@1, @(st->channels), @(st->dz), @(st->dy), @(st->dx)];
        NSArray<NSNumber *> *wsh = @[@(st->channels), @1, @3, @3, @3];
        NSArray<NSNumber *> *bsh = @[@1, @(st->channels), @1, @1, @1];
        MPSGraphTensor *tx = [g placeholderWithShape:xsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:wsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"w"];
        MPSGraphTensor *tb = [g placeholderWithShape:bsh
                                            dataType:MPSDataTypeFloat32
                                                name:@"b"];
        MPSGraphConvolution3DOpDescriptor *cd =
            [MPSGraphConvolution3DOpDescriptor
                descriptorWithStrideInX:1
                              strideInY:1
                              strideInZ:1
                        dilationRateInX:1
                        dilationRateInY:1
                        dilationRateInZ:1
                                 groups:st->channels
                           paddingStyle:MPSGraphPaddingStyleExplicit
                             dataLayout:MPSGraphTensorNamedDataLayoutNCDHW
                          weightsLayout:MPSGraphTensorNamedDataLayoutOIDHW];
        [cd setExplicitPaddingWithPaddingLeft:1
                                 paddingRight:1
                                   paddingTop:1
                                paddingBottom:1
                                 paddingFront:1
                                  paddingBack:1];
        MPSGraphTensor *cv = [g convolution3DWithSourceTensor:tx
                                                weightsTensor:tw
                                                   descriptor:cd
                                                         name:@"dw3d"];
        MPSGraphTensor *ad = [g additionWithPrimaryTensor:cv
                                          secondaryTensor:tb
                                                     name:@"bias"];
        MPSGraphTensor *to = [g reLUWithTensor:ad name:@"relu"];
        MPSGraphTensorData *td_x = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_w
                        shape:wsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_b = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_bias
                        shape:bsh
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:xsh
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.dw3d", g,
                          @{tx : td_x, tw : td_w, tb : td_b}, @{to : td_o});
    }
    {
        BMVsGrid3dCand *vc = [BMVsGrid3dCand new];
        vc.name = @"vdsp.10c";
        vc.isCpuVdsp = 1;
        [cands addObject:vc];
    }
}

// ---------------------------------------------------------------------------
// Single-Call Execution, Trials, and Sampling
// ---------------------------------------------------------------------------

static bm_status run_cand_once(g3d_vs_state *st, BMVsGrid3dCand *cand,
                               int use_event, double *gpu_ns_out)
{
    if (cand.isCpuVdsp) {
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = 0.0;
        }
        switch (st->which) {
        case G3D_VS_FFT3D_GPU:
            run_vdsp_fft3d(st);
            return BM_OK;
        case G3D_VS_STENCIL7_GPU:
        case G3D_VS_STENCIL7_HETERO:
            run_vdsp_stencil7(st);
            return BM_OK;
        case G3D_VS_STENCIL27_GPU:
            run_vdsp_stencil27(st);
            return BM_OK;
        case G3D_VS_DWCONV3D_GPU:
            run_vdsp_dwconv3d(st);
            return BM_OK;
        case G3D_VS_WAVE3D_GPU:
            return BM_ERR_UNSUPPORTED;
        }
    }

    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_g3d_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }
        if (cand.useExec) {
            [cand.exec encodeToCommandBuffer:mcb
                                 inputsArray:cand.execInputs
                                resultsArray:cand.execResults
                         executionDescriptor:nil];
        } else {
            [cand.graph encodeToCommandBuffer:mcb
                                        feeds:cand.feeds
                             targetOperations:nil
                            resultsDictionary:cand.results
                          executionDescriptor:cand.execDesc];
        }
        return wait_cb(mcb.commandBuffer, use_event, gpu_ns_out);
    }
}

static bm_status run_ours_once(g3d_vs_state *st, int use_event,
                               double *gpu_ns_out)
{
    if (st->is_hetero) {
        return bm_gpu_grid3d_stencil7(st->eng, &st->st_desc,
                                      (__bridge void *)st->o_in0,
                                      (__bridge void *)st->o_out0, st->w7,
                                      gpu_ns_out);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_g3d_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status rc = BM_OK;
        switch (st->which) {
        case G3D_VS_FFT3D_GPU:
            rc = bm_gpu_grid3d_fft_c2c_encode(st->eng, (__bridge void *)cb,
                                              &st->fft_desc,
                                              (__bridge void *)st->o_in0, 0u,
                                              (__bridge void *)st->o_out0, 0u);
            break;
        case G3D_VS_STENCIL7_GPU:
            rc = bm_gpu_grid3d_stencil7_encode(
                st->eng, (__bridge void *)cb, &st->st_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_out0, 0u,
                st->w7);
            break;
        case G3D_VS_STENCIL27_GPU:
            rc = bm_gpu_grid3d_stencil27_encode(
                st->eng, (__bridge void *)cb, &st->st_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_out0, 0u,
                st->w27);
            break;
        case G3D_VS_WAVE3D_GPU:
            rc = bm_gpu_grid3d_wave_steps_encode(
                st->eng, (__bridge void *)cb, &st->wave_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_in1, 0u,
                (__bridge void *)st->o_out0, 0u, (__bridge void *)st->o_out1,
                0u);
            break;
        case G3D_VS_DWCONV3D_GPU:
            rc = bm_gpu_grid3d_dw_conv3d_encode(
                st->eng, (__bridge void *)cb, &st->dw_desc,
                (__bridge void *)st->o_in0, 0u, (__bridge void *)st->o_w, 0u,
                (__bridge void *)st->o_bias, 0u, (__bridge void *)st->o_out0,
                0u);
            break;
        case G3D_VS_STENCIL7_HETERO:
            return BM_ERR_ARG;
        }
        if (rc != BM_OK) {
            return rc;
        }
        return wait_cb(cb, use_event, gpu_ns_out);
    }
}

static bm_status trial_cand(g3d_vs_state *st, BMVsGrid3dCand *cand,
                            int use_event, double first_ns, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    int warms = 0;
    while (warms < 2 ||
           (bm_cpu_now_ns() - w0 < G3D_VS_TRIAL_WARM_NS && warms < 64 &&
            first_ns < 5e7)) {
        bm_status rc = run_cand_once(st, cand, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        warms++;
    }
    double walls[G3D_VS_TRIAL_SAMPLES];
    double gpus[G3D_VS_TRIAL_SAMPLES];
    for (int i = 0; i < G3D_VS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_cand_once(st, cand, use_event, gpu_ns_out ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, G3D_VS_TRIAL_SAMPLES);
    if (gpu_ns_out) {
        *gpu_ns_out = median_double(gpus, G3D_VS_TRIAL_SAMPLES);
    }
    return BM_OK;
}

static bm_status trial_ours(g3d_vs_state *st, int use_event,
                            double *wall_ns_out, double *gpu_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    int min_warms = st->is_hetero ? 5 : 2;
    int warms = 0;
    while (warms < min_warms ||
           (bm_cpu_now_ns() - w0 < G3D_VS_TRIAL_WARM_NS && warms < 64)) {
        bm_status rc = run_ours_once(st, use_event, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        warms++;
    }
    double walls[G3D_VS_TRIAL_SAMPLES];
    double gpus[G3D_VS_TRIAL_SAMPLES];
    for (int i = 0; i < G3D_VS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_ours_once(st, use_event, gpu_ns_out ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, G3D_VS_TRIAL_SAMPLES);
    if (gpu_ns_out) {
        *gpu_ns_out = median_double(gpus, G3D_VS_TRIAL_SAMPLES);
    }
    return BM_OK;
}

static bm_status g3d_vs_sample(void *ptr, int side, uint32_t calls,
                               uint64_t *ns)
{
    g3d_vs_state *st = (g3d_vs_state *)ptr;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st, st->ours_use_event, NULL)
                           : run_cand_once(st, st->winner, st->winner.useEvent,
                                           NULL);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_grid3d_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (!request || !pair || !request->name) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    g3d_vs_case which;
    if (strcmp(request->name, "gpu.grid3d.fft3d.f32") == 0) {
        which = G3D_VS_FFT3D_GPU;
    } else if (strcmp(request->name, "gpu.grid3d.stencil7.f32") == 0) {
        which = G3D_VS_STENCIL7_GPU;
    } else if (strcmp(request->name, "grid3d.hetero.stencil7.f32") == 0) {
        which = G3D_VS_STENCIL7_HETERO;
    } else if (strcmp(request->name, "gpu.grid3d.stencil27.f32") == 0) {
        which = G3D_VS_STENCIL27_GPU;
    } else if (strcmp(request->name, "gpu.grid3d.wave3d.f32") == 0) {
        which = G3D_VS_WAVE3D_GPU;
    } else if (strcmp(request->name, "gpu.grid3d.dwconv3d.f32") == 0) {
        which = G3D_VS_DWCONV3D_GPU;
    } else {
        snprintf(message, message_size, "unknown grid3d case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    bm_status rc = open_g3d_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    g3d_vs_state *st = (g3d_vs_state *)calloc(1, sizeof *st);
    if (!st) {
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero = (which == G3D_VS_STENCIL7_HETERO) ? 1 : 0;

    // Validate requested dimensions
    if (which == G3D_VS_WAVE3D_GPU) {
        if (request->dim_count != 4 || request->dims[0] == 0u ||
            request->dims[1] == 0u || request->dims[2] == 0u ||
            request->dims[3] == 0u || request->dims[0] > 1024u ||
            request->dims[1] > 1024u || request->dims[2] > 1024u ||
            request->dims[3] > 64u) {
            snprintf(message, message_size,
                     "%s requires Dz x Dy x Dx x n_steps", request->name);
            g3d_vs_release(st);
            return BM_ERR_ARG;
        }
        st->dz = (uint32_t)request->dims[0];
        st->dy = (uint32_t)request->dims[1];
        st->dx = (uint32_t)request->dims[2];
        st->n_steps = (uint32_t)request->dims[3];
    } else if (which == G3D_VS_DWCONV3D_GPU) {
        if (request->dim_count != 4 || request->dims[0] == 0u ||
            request->dims[1] == 0u || request->dims[2] == 0u ||
            request->dims[3] == 0u || request->dims[0] > 512u ||
            request->dims[1] > 1024u || request->dims[2] > 1024u ||
            request->dims[3] > 1024u) {
            snprintf(message, message_size, "%s requires C x Dz x Dy x Dx",
                     request->name);
            g3d_vs_release(st);
            return BM_ERR_ARG;
        }
        st->channels = (uint32_t)request->dims[0];
        st->dz = (uint32_t)request->dims[1];
        st->dy = (uint32_t)request->dims[2];
        st->dx = (uint32_t)request->dims[3];
    } else {
        if (request->dim_count != 3 || request->dims[0] == 0u ||
            request->dims[1] == 0u || request->dims[2] == 0u ||
            request->dims[0] > 1024u || request->dims[1] > 1024u ||
            request->dims[2] > 1024u) {
            snprintf(message, message_size, "%s requires Dz x Dy x Dx",
                     request->name);
            g3d_vs_release(st);
            return BM_ERR_ARG;
        }
        st->dz = (uint32_t)request->dims[0];
        st->dy = (uint32_t)request->dims[1];
        st->dx = (uint32_t)request->dims[2];
        if (which == G3D_VS_FFT3D_GPU) {
            if (!is_pow2_u32(st->dz) || !is_pow2_u32(st->dy) ||
                !is_pow2_u32(st->dx) || st->dz > 512u || st->dy > 512u ||
                st->dx > 512u) {
                snprintf(message, message_size,
                         "%s requires power-of-2 dims in [2, 512]",
                         request->name);
                g3d_vs_release(st);
                return BM_ERR_ARG;
            }
        }
    }

    bm_grid3d_mode mode = st->is_hetero ? BM_GRID3D_HETERO : BM_GRID3D_GPU;
    rc = bm_gpu_grid3d_create((__bridge void *)g_g3d_dev,
                              (__bridge void *)g_g3d_queue, mode, &st->eng,
                              message, message_size);
    if (rc != BM_OK) {
        g3d_vs_release(st);
        return rc;
    }

    g3d_vs_ref ref;
    memset(&ref, 0, sizeof ref);
    double ideal_bytes = 0.0;
    double ideal_flops = 0.0;

    @autoreleasepool {
        size_t vol = (size_t)st->dz * st->dy * st->dx;

        // 1. Allocate inputs/outputs and build pure-double reference
        switch (which) {
        case G3D_VS_FFT3D_GPU: {
            st->fft_desc.dz = st->dz;
            st->fft_desc.dy = st->dy;
            st->fft_desc.dx = st->dx;
            st->fft_desc.dir = BM_GRID3D_FFT_FORWARD;
            st->fft_desc.scale = BM_GRID3D_FFT_SCALE_NONE;
            size_t cbytes = vol * sizeof(bm_cfloat);
            st->o_in0 = new_shared(cbytes);
            st->o_out0 = new_shared(cbytes);
            st->b_in0 = new_shared(cbytes);
            st->b_out0 = new_shared(cbytes);
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32((float *)st->o_in0.contents, vol * 2u, 0x3d01ull, 1.0);
            memcpy(st->b_in0.contents, st->o_in0.contents, cbytes);

            uint32_t max_d = st->dz;
            if (st->dy > max_d) max_d = st->dy;
            if (st->dx > max_d) max_d = st->dx;
            st->vdsp_fft_setup =
                vDSP_create_fftsetup(log2_u32(max_d), kFFTRadix2);
            st->vdsp_re_in = (float *)malloc(vol * sizeof(float));
            st->vdsp_im_in = (float *)malloc(vol * sizeof(float));
            st->vdsp_re_out = (float *)malloc(vol * sizeof(float));
            st->vdsp_im_out = (float *)malloc(vol * sizeof(float));
            if (!st->vdsp_fft_setup || !st->vdsp_re_in || !st->vdsp_im_in ||
                !st->vdsp_re_out || !st->vdsp_im_out) {
                rc = BM_ERR_MEMORY;
                break;
            }
            const bm_cfloat *ci = (const bm_cfloat *)st->o_in0.contents;
            for (size_t i = 0u; i < vol; i++) {
                st->vdsp_re_in[i] = ci[i].re;
                st->vdsp_im_in[i] = ci[i].im;
            }

            rc = build_fft3d_ref(st, &ref);
            ideal_bytes = 16.0 * (double)vol;
            ideal_flops = 5.0 * (double)vol * log2((double)vol);
            break;
        }
        case G3D_VS_STENCIL7_GPU:
        case G3D_VS_STENCIL7_HETERO: {
            st->st_desc.dz = st->dz;
            st->st_desc.dy = st->dy;
            st->st_desc.dx = st->dx;
            st->st_desc.bc = BM_GRID3D_BC_ZERO;
            // Canonical 7-point 3D Laplacian
            st->w7[0] = -6.0f;
            st->w7[1] = 1.0f;
            st->w7[2] = 1.0f;
            st->w7[3] = 1.0f;
            st->w7[4] = 1.0f;
            st->w7[5] = 1.0f;
            st->w7[6] = 1.0f;
            size_t fbytes = vol * sizeof(float);
            st->o_in0 = new_shared(fbytes);
            st->o_out0 = new_shared(fbytes);
            st->b_in0 = new_shared(fbytes);
            st->b_out0 = new_shared(fbytes);
            st->b_w = new_shared(27u * sizeof(float));
            st->vdsp_in = (float *)malloc(fbytes);
            st->vdsp_out = (float *)malloc(fbytes);
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0 ||
                !st->b_w || !st->vdsp_in || !st->vdsp_out) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32((float *)st->o_in0.contents, vol, 0x3d07ull, 1.0);
            memcpy(st->b_in0.contents, st->o_in0.contents, fbytes);
            memcpy(st->vdsp_in, st->o_in0.contents, fbytes);
            float *kw = (float *)st->b_w.contents;
            memset(kw, 0, 27u * sizeof(float));
            kw[13] = st->w7[0]; // (0, 0, 0)
            kw[12] = st->w7[1]; // (0, 0,-1)
            kw[14] = st->w7[2]; // (0, 0,+1)
            kw[10] = st->w7[3]; // (0,-1, 0)
            kw[16] = st->w7[4]; // (0,+1, 0)
            kw[4] = st->w7[5];  // (-1, 0, 0)
            kw[22] = st->w7[6]; // (+1, 0, 0)

            rc = build_stencil7_ref(st, &ref);
            ideal_bytes = 8.0 * (double)vol;
            ideal_flops = 13.0 * (double)vol;
            break;
        }
        case G3D_VS_STENCIL27_GPU: {
            st->st_desc.dz = st->dz;
            st->st_desc.dy = st->dy;
            st->st_desc.dx = st->dx;
            st->st_desc.bc = BM_GRID3D_BC_ZERO;
            fill_f32(st->w27, 27u, 0x3d27ull, 0.25);
            size_t fbytes = vol * sizeof(float);
            st->o_in0 = new_shared(fbytes);
            st->o_out0 = new_shared(fbytes);
            st->b_in0 = new_shared(fbytes);
            st->b_out0 = new_shared(fbytes);
            st->b_w = new_shared(27u * sizeof(float));
            st->vdsp_in = (float *)malloc(fbytes);
            st->vdsp_out = (float *)malloc(fbytes);
            if (!st->o_in0 || !st->o_out0 || !st->b_in0 || !st->b_out0 ||
                !st->b_w || !st->vdsp_in || !st->vdsp_out) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32((float *)st->o_in0.contents, vol, 0x3d28ull, 1.0);
            memcpy(st->b_in0.contents, st->o_in0.contents, fbytes);
            memcpy(st->vdsp_in, st->o_in0.contents, fbytes);
            memcpy(st->b_w.contents, st->w27, 27u * sizeof(float));

            rc = build_stencil27_ref(st, &ref);
            ideal_bytes = 8.0 * (double)vol;
            ideal_flops = 53.0 * (double)vol;
            break;
        }
        case G3D_VS_WAVE3D_GPU: {
            st->wave_desc.dz = st->dz;
            st->wave_desc.dy = st->dy;
            st->wave_desc.dx = st->dx;
            st->wave_desc.n_steps = st->n_steps;
            st->wave_desc.order = 2u;
            st->wave_desc.c2 = 0.08f;
            st->wave_desc.damping = 0.0f;
            st->wave_desc.pml_width = 0u;
            st->wave_desc.bc = BM_GRID3D_BC_ZERO;
            size_t fbytes = vol * sizeof(float);
            st->o_in0 = new_shared(fbytes);
            st->o_in1 = new_shared(fbytes);
            st->o_out0 = new_shared(fbytes);
            st->o_out1 = new_shared(fbytes);
            st->b_in0 = new_shared(fbytes);
            st->b_in1 = new_shared(fbytes);
            st->b_out0 = new_shared(fbytes);
            st->b_out1 = new_shared(fbytes);
            st->b_w = new_shared(27u * sizeof(float));
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->b_w) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32((float *)st->o_in0.contents, vol, 0x3da0ull, 0.5);
            fill_f32((float *)st->o_in1.contents, vol, 0x3da1ull, 0.5);
            memcpy(st->b_in0.contents, st->o_in0.contents, fbytes);
            memcpy(st->b_in1.contents, st->o_in1.contents, fbytes);
            float *kw = (float *)st->b_w.contents;
            memset(kw, 0, 27u * sizeof(float));
            float c2 = st->wave_desc.c2;
            kw[13] = 2.0f - 6.0f * c2;
            kw[12] = c2;
            kw[14] = c2;
            kw[10] = c2;
            kw[16] = c2;
            kw[4] = c2;
            kw[22] = c2;

            rc = build_wave3d_ref(st, &ref);
            ideal_bytes = 16.0 * (double)vol;
            ideal_flops = 16.0 * (double)vol * (double)st->n_steps;
            break;
        }
        case G3D_VS_DWCONV3D_GPU: {
            st->dw_desc.batch = 1u;
            st->dw_desc.channels = st->channels;
            st->dw_desc.dz = st->dz;
            st->dw_desc.dy = st->dy;
            st->dw_desc.dx = st->dx;
            st->dw_desc.ksize = 3u;
            st->dw_desc.bc = BM_GRID3D_BC_ZERO;
            st->dw_desc.act = BM_GRID3D_ACT_RELU;
            size_t tot = (size_t)st->channels * vol;
            size_t fbytes = tot * sizeof(float);
            size_t wbytes = (size_t)st->channels * 27u * sizeof(float);
            size_t bbytes = (size_t)st->channels * sizeof(float);
            st->o_in0 = new_shared(fbytes);
            st->o_w = new_shared(wbytes);
            st->o_bias = new_shared(bbytes);
            st->o_out0 = new_shared(fbytes);
            st->b_in0 = new_shared(fbytes);
            st->b_w = new_shared(wbytes);
            st->b_bias = new_shared(bbytes);
            st->b_out0 = new_shared(fbytes);
            st->vdsp_in = (float *)malloc(fbytes);
            st->vdsp_out = (float *)malloc(fbytes);
            if (!st->o_in0 || !st->o_w || !st->o_bias || !st->o_out0 ||
                !st->b_in0 || !st->b_w || !st->b_bias || !st->b_out0 ||
                !st->vdsp_in || !st->vdsp_out) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_f32((float *)st->o_in0.contents, tot, 0x3dc0ull, 1.0);
            fill_f32((float *)st->o_w.contents, (size_t)st->channels * 27u,
                     0x3dc1ull, 0.25);
            fill_f32((float *)st->o_bias.contents, st->channels, 0x3dc2ull,
                     0.2);
            memcpy(st->b_in0.contents, st->o_in0.contents, fbytes);
            memcpy(st->b_w.contents, st->o_w.contents, wbytes);
            memcpy(st->b_bias.contents, st->o_bias.contents, bbytes);
            memcpy(st->vdsp_in, st->o_in0.contents, fbytes);

            rc = build_dwconv3d_ref(st, &ref);
            ideal_bytes = 8.0 * (double)tot + 4.0 * (double)st->channels * 28.0;
            ideal_flops = 55.0 * (double)tot;
            break;
        }
        }

        if (rc != BM_OK) {
            if (message[0] == '\0') {
                snprintf(message, message_size, "%s setup failed: %s",
                         request->name, bm_status_str(rc));
            }
            ref_free(&ref);
            g3d_vs_release(st);
            return rc;
        }

        // 2. Build all Apple baseline candidates
        NSMutableArray<BMVsGrid3dCand *> *cands = [NSMutableArray new];
        switch (which) {
        case G3D_VS_FFT3D_GPU:
            build_fft3d_cands(st, cands);
            break;
        case G3D_VS_STENCIL7_GPU:
        case G3D_VS_STENCIL7_HETERO:
            build_stencil7_cands(st, cands);
            break;
        case G3D_VS_STENCIL27_GPU:
            build_stencil27_cands(st, cands);
            break;
        case G3D_VS_WAVE3D_GPU:
            build_wave3d_cands(st, cands);
            break;
        case G3D_VS_DWCONV3D_GPU:
            build_dwconv3d_cands(st, cands);
            break;
        }

        if (cands.count == 0u) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidates built", request->name);
            ref_free(&ref);
            g3d_vs_release(st);
            return BM_ERR_METAL;
        }

        // 3. Verify and trial every Apple candidate; only PASSING candidates
        // are eligible to win.
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        int chosen_idx = -1;
        BMVsGrid3dCand *winner = nil;
        double best_shown = INFINITY;
        double best_wall = INFINITY;
        double winner_gpu = 0.0;
        NSString *chosen_name = nil;

        for (BMVsGrid3dCand *cand in cands) {
            if (!cand.isCpuVdsp && st->b_out0 != nil) {
                memset(st->b_out0.contents, 0, st->b_out0.length);
            }
            if (!cand.isCpuVdsp && st->b_out1 != nil) {
                memset(st->b_out1.contents, 0, st->b_out1.length);
            }
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0, NULL);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) {
                continue;
            }
            int pass = 0;
            char chk[160] = {0};
            verify_side(st, &ref, VS_BASE, cand.isCpuVdsp, 0, &pass, chk,
                        sizeof chk);
            if (!pass) {
                continue;
            }
            double wns = 0.0, gns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns, &gns);
            if (s != BM_OK) {
                continue;
            }
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_shown[trial_cnt] = sh;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh;
                best_wall = wns;
                winner = cand;
                winner_gpu = gns;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            ref_free(&ref);
            g3d_vs_release(st);
            return BM_ERR_METAL;
        }

        // 4. Trial MTLSharedEvent spin-wait on the winning GPU baseline
        if (!winner.isCpuVdsp) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall, NULL) == BM_OK) {
                NSString *ev_nm =
                    [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_shown[trial_cnt] = ev_sh;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown ||
                    (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;
        st->base_gpu_ns = winner_gpu;

        // 5. Trial our side (wait vs .ev for GPU; calibrated HETERO for hetero)
        double ours_w = INFINITY, ours_ev = INFINITY, ours_gpu = 0.0;
        rc = trial_ours(st, 0, &ours_w, &ours_gpu);
        if (rc == BM_OK && !st->is_hetero) {
            rc = trial_ours(st, 1, &ours_ev, NULL);
            st->ours_use_event = (ours_ev < ours_w) ? 1 : 0;
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: ours trial failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            g3d_vs_release(st);
            return rc;
        }
        st->ours_gpu_ns = ours_gpu;

        // 6. Clean verification run on BOTH sides (+ --corrupt check!)
        if (st->o_out0) memset(st->o_out0.contents, 0, st->o_out0.length);
        if (st->o_out1) memset(st->o_out1.contents, 0, st->o_out1.length);
        if (st->b_out0) memset(st->b_out0.contents, 0, st->b_out0.length);
        if (st->b_out1) memset(st->b_out1.contents, 0, st->b_out1.length);
        if (st->vdsp_out) {
            size_t vn = (which == G3D_VS_DWCONV3D_GPU ? (size_t)st->channels
                                                      : 1u) *
                        vol * sizeof(float);
            memset(st->vdsp_out, 0, vn);
        }
        if (st->vdsp_re_out) memset(st->vdsp_re_out, 0, vol * sizeof(float));
        if (st->vdsp_im_out) memset(st->vdsp_im_out, 0, vol * sizeof(float));

        rc = run_ours_once(st, st->ours_use_event, NULL);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent, NULL);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            g3d_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, 0, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, winner.isCpuVdsp,
                    request->corrupt == VS_BASE, &pair->check_pass[VS_BASE],
                    pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);
        pair->trials[0] = '\0';
        {
            int order[32];
            uint8_t used_idx[32] = {0};
            int ord_cnt = 0;

            if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
                order[ord_cnt++] = chosen_idx;
                used_idx[chosen_idx] = 1u;
            }

            int rem[32];
            int rem_cnt = 0;
            for (int i = 0; i < trial_cnt; i++) {
                if (!used_idx[i]) {
                    rem[rem_cnt++] = i;
                }
            }
            for (int a = 0; a < rem_cnt; a++) {
                for (int b = a + 1; b < rem_cnt; b++) {
                    int ia = rem[a], ib = rem[b];
                    if (trial_shown[ib] < trial_shown[ia] ||
                        (trial_shown[ib] == trial_shown[ia] &&
                         trial_walls[ib] < trial_walls[ia])) {
                        rem[a] = ib;
                        rem[b] = ia;
                    }
                }
            }

            NSMutableSet<NSString *> *seen_fam = [NSMutableSet new];
            for (int k = 0; k < ord_cnt; k++) {
                NSString *nm = trial_names[(NSUInteger)order[k]];
                if ([nm hasSuffix:@".ev"]) {
                    nm = [nm substringToIndex:nm.length - 3u];
                }
                NSRange dot = [nm rangeOfString:@"."
                                        options:NSBackwardsSearch];
                NSString *fam = (dot.location != NSNotFound)
                                    ? [nm substringToIndex:dot.location]
                                    : nm;
                [seen_fam addObject:fam];
            }
            for (int k = 0; k < rem_cnt; k++) {
                int idx = rem[k];
                NSString *nm = trial_names[(NSUInteger)idx];
                if ([nm hasSuffix:@".ev"]) {
                    nm = [nm substringToIndex:nm.length - 3u];
                }
                NSRange dot = [nm rangeOfString:@"."
                                        options:NSBackwardsSearch];
                NSString *fam = (dot.location != NSNotFound)
                                    ? [nm substringToIndex:dot.location]
                                    : nm;
                if (![seen_fam containsObject:fam]) {
                    [seen_fam addObject:fam];
                    order[ord_cnt++] = idx;
                    used_idx[idx] = 1u;
                }
            }
            for (int k = 0; k < rem_cnt; k++) {
                int idx = rem[k];
                if (!used_idx[idx]) {
                    order[ord_cnt++] = idx;
                    used_idx[idx] = 1u;
                }
            }

            size_t pos = 0u;
            for (int k = 0; k < ord_cnt; k++) {
                int idx = order[k];
                char entry[96];
                int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                    pos == 0u ? "" : " ",
                                    trial_names[(NSUInteger)idx].UTF8String,
                                    trial_walls[idx]);
                if (elen <= 0 || (size_t)elen >= sizeof entry) {
                    continue;
                }
                if (pos + (size_t)elen < sizeof pair->trials) {
                    memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                    pos += (size_t)elen;
                }
            }
        }

        pair->state = st;
        pair->sample = g3d_vs_sample;
        pair->release = g3d_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
