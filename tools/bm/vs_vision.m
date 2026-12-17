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
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/vision.h>

#define VIS_VS_TRIAL_SAMPLES 5
#define VIS_VS_TRIAL_WARM_NS 10000000ull
#define VIS_VS_SPIN_TIMEOUT_NS 60000000000ull
#define VIS_VS_GCD_PARTS 10u
#define VIS_VS_MAX_MEM_BYTES ((size_t)6u << 30)
#define VIS_VS_PHILOX_MAGIC 0x5649534Eu

typedef enum vis_vs_case {
    VIS_VS_LK_HETERO = 0,
    VIS_VS_TVL1_GPU = 1,
    VIS_VS_SGM_GPU = 2,
    VIS_VS_SGM_HETERO = 3,
    VIS_VS_RANSAC_H_HETERO = 4,
    VIS_VS_RANSAC_F_HETERO = 5,
} vis_vs_case;

typedef enum vis_cand_kind {
    VIS_CAND_ACCEL = 0,
    VIS_CAND_GCD10 = 1,
    VIS_CAND_MPSG = 2,
} vis_cand_kind;

static id<MTLDevice> g_vis_vs_dev;
static id<MTLCommandQueue> g_vis_vs_queue;
static id<MTLSharedEvent> g_vis_vs_ev;
static uint64_t g_vis_vs_sig;

static bm_status open_vis_vs_metal(char *message, size_t message_size)
{
    if (g_vis_vs_dev != nil) return BM_OK;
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
    g_vis_vs_dev = dev;
    g_vis_vs_queue = q;
    g_vis_vs_ev = ev;
    return BM_OK;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int add_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) return 1;
    *out = a + b;
    return 0;
}

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline double rand_f64(uint64_t *s, double lo, double hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return lo + u * (hi - lo);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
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

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_vis_vs_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                     options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_vis_vs_sig;
        [cb encodeSignalEvent:g_vis_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_vis_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > VIS_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? BM_OK : BM_ERR_GPU;
}

static inline uint32_t clamp_idx(int32_t v, uint32_t hi)
{
    if (v <= 0) return 0u;
    uint32_t u = (uint32_t)v;
    return u < hi ? u : hi - 1u;
}

static uint32_t max_pyr_levels_for(uint32_t w, uint32_t h, uint32_t want)
{
    uint32_t lv = 1u;
    while (lv < want && lv < BM_VISION_MAX_PYR_LEVELS) {
        uint32_t nw = (w + 1u) >> 1u;
        uint32_t nh = (h + 1u) >> 1u;
        if (nw < 2u || nh < 2u) break;
        w = nw;
        h = nh;
        lv++;
    }
    return lv;
}

static void pyr_dims(uint32_t w0, uint32_t h0, uint32_t lv, uint32_t *ws,
                     uint32_t *hs)
{
    ws[0] = w0;
    hs[0] = h0;
    for (uint32_t l = 1u; l < lv; l++) {
        ws[l] = (ws[l - 1u] + 1u) >> 1u;
        hs[l] = (hs[l - 1u] + 1u) >> 1u;
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Candidate Wrapper (supports L1/L0/exL1/exL0 + .ev)
// ---------------------------------------------------------------------------

@interface BMVsVisStep : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
@property(nonatomic, strong)
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BMVsVisStep
@end

@interface BMVsVisCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) vis_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic) MPSGraphOptimization optLevel;
// Primary single-step or multi-step executables for 1-CB encoding
@property(nonatomic, strong) NSArray<BMVsVisStep *> *steps;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@property(nonatomic) uint32_t chunkSize;
@end

@implementation BMVsVisCand
@end

static BMVsVisStep *compile_mpsg_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsVisStep *s = [BMVsVisStep new];
    s.graph = g;
    s.feeds = feeds;
    s.res = res;
    if (use_exec) {
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in feeds) {
            MPSGraphTensorData *td = feeds[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_vis_vs_dev];
        MPSGraphExecutable *exec = nil;
        @try {
            exec = [g compileWithDevice:gdev
                                  feeds:ft
                          targetTensors:res.allKeys
                       targetOperations:nil
                  compilationDescriptor:cd];
        } @catch (NSException *ex) {
            (void)ex;
            return nil;
        }
        if (exec == nil) return nil;
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.exec = exec;
        s.execIn = in_a;
        s.execOut = out_a;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        s.execDesc = ed;
    }
    return s;
}

static void encode_mpsg_step(MPSCommandBuffer *mcb, BMVsVisStep *s,
                             int use_exec)
{
    if (use_exec) {
        [s.exec encodeToCommandBuffer:mcb
                          inputsArray:s.execIn
                         resultsArray:s.execOut
                  executionDescriptor:nil];
    } else {
        [s.graph encodeToCommandBuffer:mcb
                                 feeds:s.feeds
                      targetOperations:nil
                     resultsDictionary:s.res
                   executionDescriptor:s.execDesc];
    }
}

static inline MPSGraphTensor *mpsg_c32(MPSGraph *g, float v)
{
    return [g constantWithScalar:v dataType:MPSDataTypeFloat32];
}

// ---------------------------------------------------------------------------
// Reference & Benchmark State Structs
// ---------------------------------------------------------------------------

typedef struct vis_vs_ref {
    double *out0;     // pts1[2*N] / u[HW] / disp[B*HW] / model[9]
    size_t n0;
    double *out1;     // v[HW]
    size_t n1;
    uint32_t *u32_0;  // status[N] / gt_inlier_mask[N]
    size_t nu0;
} vis_vs_ref;

static void ref_free(vis_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->u32_0);
    memset(r, 0, sizeof *r);
}

typedef struct vis_vs_state {
    vis_vs_case which;
    int is_hetero;
    bm_gpu_vision *ctx;
    BMVsVisCand *winner;

    // Descriptors
    bm_vision_lk_desc lk_desc;
    bm_vision_flow_tvl1_desc tvl1_desc;
    bm_vision_stereo_sgm_desc sgm_desc;
    bm_vision_ransac_desc ransac_desc;

    // Ours buffers
    id<MTLBuffer> o_in0;
    id<MTLBuffer> o_in1;
    id<MTLBuffer> o_in2;
    id<MTLBuffer> o_out0;
    id<MTLBuffer> o_out1;
    id<MTLBuffer> o_out2;

    // Base buffers (strictly disjoint from ours)
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_in2;
    id<MTLBuffer> b_out0;
    id<MTLBuffer> b_out1;
    id<MTLBuffer> b_out2;

    // Pre-allocated base Metal scratch (zero malloc in timed loops)
    id<MTLBuffer> b_aux0;
    id<MTLBuffer> b_aux1;
    id<MTLBuffer> b_aux2;
    id<MTLBuffer> b_aux3;

    // Pre-allocated host scratch for Accelerate / GCD baselines (zero malloc in timed loops)
    float *sc0;
    float *sc1;
    float *sc2;
    float *sc3;
    float *sc4;
    float *sc5;
    uint16_t *u16_0;
    uint16_t *u16_1;
    uint64_t *u64_0;
    uint64_t *u64_1;
    uint8_t *u8_0;
    void *vimg_tmp;
} vis_vs_state;

static void vis_vs_release(void *p)
{
    if (p == NULL) return;
    vis_vs_state *st = (vis_vs_state *)p;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_vision_free(st->ctx);
        st->winner = nil;
        st->o_in0 = nil; st->o_in1 = nil; st->o_in2 = nil;
        st->o_out0 = nil; st->o_out1 = nil; st->o_out2 = nil;
        st->b_in0 = nil; st->b_in1 = nil; st->b_in2 = nil;
        st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil;
        st->b_aux0 = nil; st->b_aux1 = nil; st->b_aux2 = nil; st->b_aux3 = nil;
        free(st->sc0); free(st->sc1); free(st->sc2);
        free(st->sc3); free(st->sc4); free(st->sc5);
        free(st->u16_0); free(st->u16_1);
        free(st->u64_0); free(st->u64_1);
        free(st->u8_0);
        free(st->vimg_tmp);
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Synthetic Scene & Shared Math Helpers (Philox-4x32-10, SVD, Bilinear)
// ---------------------------------------------------------------------------

static double synth_img_tex(double x, double y)
{
    return 128.0 + 42.0 * sin(0.13 * x + 0.09 * y) +
           36.0 * cos(0.19 * x - 0.15 * y) +
           28.0 * sin(0.07 * x - 0.23 * y) * cos(0.11 * x + 0.08 * y) +
           18.0 * cos(0.37 * x + 0.31 * y);
}

static double synth_stereo_tex(double x, double y)
{
    return 0.5 + 0.16 * sin(0.31 * x + 0.19 * y) +
           0.14 * cos(0.53 * x - 0.41 * y) +
           0.11 * sin(0.89 * x + 0.71 * y) +
           0.09 * cos(1.37 * x - 0.97 * y) +
           0.06 * sin(0.091 * x + 1.61 * y);
}

static inline void vs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                    uint32_t c3, uint32_t k0, uint32_t k1,
                                    uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    for (int step = 0; step < 10; step++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)p1;
        uint32_t nc2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)p0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += W0; k1 += W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static void vs_sample_distinct(uint32_t h, uint32_t tag, uint64_t seed,
                               uint32_t n_corr, uint32_t k, uint32_t *idx)
{
    const uint32_t k0 = (uint32_t)(seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t r0[4], r1[4];
    vs_philox4x32_10(h, 0u, VIS_VS_PHILOX_MAGIC, tag, k0, k1, r0);
    if (k > 4u) vs_philox4x32_10(h, 1u, VIS_VS_PHILOX_MAGIC, tag, k0, k1, r1);
    for (uint32_t i = 0u; i < k; i++) {
        uint32_t cand = ((i < 4u) ? r0[i] : r1[i - 4u]) % n_corr;
        for (uint32_t pr = 0u; pr < k; pr++) {
            int dup = 0;
            for (uint32_t j = 0u; j < i; j++) {
                if (idx[j] == cand) { dup = 1; break; }
            }
            if (!dup) break;
            cand = (cand + 1u < n_corr) ? (cand + 1u) : 0u;
        }
        idx[i] = cand;
    }
}

static inline float vs_bilin_f32(const float *img, uint32_t w, uint32_t h,
                                 float x, float y)
{
    float cx = fminf(fmaxf(x, 0.0f), (float)(w - 1u));
    float cy = fminf(fmaxf(y, 0.0f), (float)(h - 1u));
    float fx = floorf(cx), fy = floorf(cy);
    uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
    uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;
    float wx = cx - fx, wy = cy - fy;
    const float *r0 = img + (size_t)y0 * w;
    const float *r1 = img + (size_t)y1 * w;
    float top = fmaf(wx, r0[x1] - r0[x0], r0[x0]);
    float bot = fmaf(wx, r1[x1] - r1[x0], r1[x0]);
    return fmaf(wy, bot - top, top);
}

static inline double vs_bilin_f64(const double *img, uint32_t w, uint32_t h,
                                  double x, double y)
{
    double cx = fmin(fmax(x, 0.0), (double)(w - 1u));
    double cy = fmin(fmax(y, 0.0), (double)(h - 1u));
    double fx = floor(cx), fy = floor(cy);
    uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
    uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;
    double wx = cx - fx, wy = cy - fy;
    const double *r0 = img + (size_t)y0 * w;
    const double *r1 = img + (size_t)y1 * w;
    double top = r0[x0] + wx * (r0[x1] - r0[x0]);
    double bot = r1[x0] + wx * (r1[x1] - r1[x0]);
    return top + wy * (bot - top);
}

static inline float vs_med9_f32(float a[9])
{
#define VSW(i, j) do { if (a[i] > a[j]) { float t = a[i]; a[i] = a[j]; a[j] = t; } } while (0)
    VSW(0, 1); VSW(1, 2); VSW(0, 1);
    VSW(3, 4); VSW(4, 5); VSW(3, 4);
    VSW(6, 7); VSW(7, 8); VSW(6, 7);
    VSW(0, 3); VSW(3, 6);
    VSW(5, 8); VSW(2, 5);
    VSW(1, 4); VSW(4, 7); VSW(1, 4);
    VSW(2, 4); VSW(4, 6); VSW(2, 4);
#undef VSW
    return a[4];
}

static inline double vs_med9_f64(double a[9])
{
#define VSWD(i, j) do { if (a[i] > a[j]) { double t = a[i]; a[i] = a[j]; a[j] = t; } } while (0)
    VSWD(0, 1); VSWD(1, 2); VSWD(0, 1);
    VSWD(3, 4); VSWD(4, 5); VSWD(3, 4);
    VSWD(6, 7); VSWD(7, 8); VSWD(6, 7);
    VSWD(0, 3); VSWD(3, 6);
    VSWD(5, 8); VSWD(2, 5);
    VSWD(1, 4); VSWD(4, 7); VSWD(1, 4);
    VSWD(2, 4); VSWD(4, 6); VSWD(2, 4);
#undef VSWD
    return a[4];
}

static void vs_svd3_svals_d(const float M[9], double sv[3])
{
    double A[3][3] = {{0}};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 3; k++)
                A[i][j] += (double)M[k * 3 + i] * (double)M[k * 3 + j];
    static const int pq[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 25; sw++) {
        for (int k = 0; k < 3; k++) {
            int p = pq[k][0], q = pq[k][1];
            double apq = A[p][q];
            if (fabs(apq) <= 1e-20) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            double app = A[p][p], aqq = A[q][q];
            A[p][p] = app - t * apq;
            A[q][q] = aqq + t * apq;
            A[p][q] = A[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
    }
    sv[0] = sqrt(fmax(A[0][0], 0.0));
    sv[1] = sqrt(fmax(A[1][1], 0.0));
    sv[2] = sqrt(fmax(A[2][2], 0.0));
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            if (sv[j] > sv[i]) { double t = sv[i]; sv[i] = sv[j]; sv[j] = t; }
}

// ---------------------------------------------------------------------------
// Independent 100%-Element Pure-Double Reference Builders (Atomic ref_oom!)
// ---------------------------------------------------------------------------

static double *ref_pyr_down_d(const double *src, uint32_t ws, uint32_t hs,
                              uint32_t *wd_o, uint32_t *hd_o)
{
    uint32_t wd = (ws + 1u) >> 1u, hd = (hs + 1u) >> 1u;
    *wd_o = wd; *hd_o = hd;
    double *tmp = (double *)malloc((size_t)hs * wd * sizeof(double));
    double *dst = (double *)malloc((size_t)hd * wd * sizeof(double));
    if (!tmp || !dst) { free(tmp); free(dst); return NULL; }
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)hs * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)hs * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          const double *sr = src + (size_t)y * ws;
          double *tr = tmp + (size_t)y * wd;
          for (uint32_t xd = 0u; xd < wd; xd++) {
              int32_t cx = (int32_t)(2u * xd);
              tr[xd] = 0.0625 * (sr[clamp_idx(cx - 2, ws)] +
                                 sr[clamp_idx(cx + 2, ws)]) +
                       0.25 * (sr[clamp_idx(cx - 1, ws)] +
                               sr[clamp_idx(cx + 1, ws)]) +
                       0.375 * sr[clamp_idx(cx, ws)];
          }
      }
    });
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)hd * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)hd * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t yd = y0; yd < y1; yd++) {
          int32_t cy = (int32_t)(2u * yd);
          const double *rm2 = tmp + (size_t)clamp_idx(cy - 2, hs) * wd;
          const double *rm1 = tmp + (size_t)clamp_idx(cy - 1, hs) * wd;
          const double *r0 = tmp + (size_t)clamp_idx(cy, hs) * wd;
          const double *rp1 = tmp + (size_t)clamp_idx(cy + 1, hs) * wd;
          const double *rp2 = tmp + (size_t)clamp_idx(cy + 2, hs) * wd;
          double *dr = dst + (size_t)yd * wd;
          for (uint32_t xd = 0u; xd < wd; xd++) {
              dr[xd] = 0.0625 * (rm2[xd] + rp2[xd]) +
                       0.25 * (rm1[xd] + rp1[xd]) + 0.375 * r0[xd];
          }
      }
    });
    free(tmp);
    return dst;
}

static bm_status build_ref_lk(const vis_vs_state *st, vis_vs_ref *ref)
{
    const bm_vision_lk_desc *d = &st->lk_desc;
    const uint32_t lv = d->pyr_levels, n_pts = d->n_pts;
    const size_t hw = (size_t)d->height * d->width;
    double *p0[BM_VISION_MAX_PYR_LEVELS] = {0};
    double *p1[BM_VISION_MAX_PYR_LEVELS] = {0};
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    ws[0] = d->width; hs[0] = d->height;
    p0[0] = (double *)malloc(hw * sizeof(double));
    p1[0] = (double *)malloc(hw * sizeof(double));
    ref->out0 = (double *)malloc((size_t)2u * n_pts * sizeof(double));
    ref->u32_0 = (uint32_t *)malloc((size_t)n_pts * sizeof(uint32_t));
    ref->n0 = (size_t)2u * n_pts;
    ref->nu0 = n_pts;
    if (!p0[0] || !p1[0] || !ref->out0 || !ref->u32_0) {
        free(p0[0]); free(p1[0]);
        return BM_ERR_MEMORY;
    }
    const float *i0 = (const float *)st->o_in0.contents;
    const float *i1 = (const float *)st->o_in1.contents;
    const float *pts0 = (const float *)st->o_in2.contents;
    for (size_t i = 0u; i < hw; i++) {
        p0[0][i] = (double)i0[i];
        p1[0][i] = (double)i1[i];
    }
    for (uint32_t l = 1u; l < lv; l++) {
        p0[l] = ref_pyr_down_d(p0[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l], &hs[l]);
        p1[l] = ref_pyr_down_d(p1[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l], &hs[l]);
        if (!p0[l] || !p1[l]) {
            for (uint32_t k = 0u; k <= l; k++) { free(p0[k]); free(p1[k]); }
            return BM_ERR_MEMORY;
        }
    }

    const int32_t rad = (int32_t)d->win_radius;
    const uint32_t win = 2u * d->win_radius + 1u;
    const uint32_t npix = win * win;
    const double eps2 = (double)d->eps * (double)d->eps;
    const double min_eig_t = (double)d->min_eig_thresh;
    double *const *p0_a = p0;
    double *const *p1_a = p1;
    const uint32_t *ws_a = ws, *hs_a = hs;
    double *out0 = ref->out0;
    uint32_t *st_out = ref->u32_0;
    __block _Atomic int ref_oom = 0;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t k0 = (uint32_t)(((uint64_t)n_pts * t) / VIS_VS_GCD_PARTS);
      uint32_t k1 = (uint32_t)(((uint64_t)n_pts * (t + 1u)) / VIS_VS_GCD_PARTS);
      double *T = (double *)malloc((size_t)npix * sizeof(double));
      double *GX = (double *)malloc((size_t)npix * sizeof(double));
      double *GY = (double *)malloc((size_t)npix * sizeof(double));
      if (!T || !GX || !GY) {
          free(T); free(GX); free(GY);
          atomic_store(&ref_oom, 1);
          return;
      }
      for (uint32_t k = k0; k < k1; k++) {
          double x0 = (double)pts0[2u * k], y0 = (double)pts0[2u * k + 1u];
          double vx = 0.0, vy = 0.0;
          int ok = (x0 >= 0.0 && x0 <= (double)(ws_a[0] - 1u) && y0 >= 0.0 &&
                    y0 <= (double)(hs_a[0] - 1u));
          for (int l = (int)lv - 1; l >= 0 && ok; l--) {
              uint32_t wl = ws_a[l], hl = hs_a[l];
              double sc = 1.0 / (double)(1u << (uint32_t)l);
              double px = x0 * sc, py = y0 * sc;
              if (l < (int)lv - 1) { vx *= 2.0; vy *= 2.0; }
              if (px < 0.0 || px > (double)(wl - 1u) || py < 0.0 ||
                  py > (double)(hl - 1u) || px + vx < 0.0 ||
                  px + vx > (double)(wl - 1u) || py + vy < 0.0 ||
                  py + vy > (double)(hl - 1u)) { ok = 0; break; }
              double gxx = 0.0, gxy = 0.0, gyy = 0.0;
              for (uint32_t r = 0u; r < win; r++) {
                  double sy = py + (double)((int32_t)r - rad);
                  for (uint32_t c = 0u; c < win; c++) {
                      double sx = px + (double)((int32_t)c - rad);
                      uint32_t pi = r * win + c;
                      T[pi] = vs_bilin_f64(p0_a[l], wl, hl, sx, sy);
                      double v00 = vs_bilin_f64(p0_a[l], wl, hl, sx - 1.0, sy - 1.0);
                      double v01 = vs_bilin_f64(p0_a[l], wl, hl, sx,       sy - 1.0);
                      double v02 = vs_bilin_f64(p0_a[l], wl, hl, sx + 1.0, sy - 1.0);
                      double v10 = vs_bilin_f64(p0_a[l], wl, hl, sx - 1.0, sy);
                      double v12 = vs_bilin_f64(p0_a[l], wl, hl, sx + 1.0, sy);
                      double v20 = vs_bilin_f64(p0_a[l], wl, hl, sx - 1.0, sy + 1.0);
                      double v21 = vs_bilin_f64(p0_a[l], wl, hl, sx,       sy + 1.0);
                      double v22 = vs_bilin_f64(p0_a[l], wl, hl, sx + 1.0, sy + 1.0);
                      double gx = (3.0*(v02-v00) + 10.0*(v12-v10) + 3.0*(v22-v20)) * 0.03125;
                      double gy = (3.0*(v20-v00) + 10.0*(v21-v01) + 3.0*(v22-v02)) * 0.03125;
                      GX[pi] = gx; GY[pi] = gy;
                      gxx += gx * gx; gxy += gx * gy; gyy += gy * gy;
                  }
              }
              double det = gxx * gyy - gxy * gxy;
              double me = 0.5 * ((gxx + gyy) -
                                 sqrt(fmax(0.0, (gxx - gyy)*(gxx - gyy) + 4.0*gxy*gxy))) /
                          (double)npix;
              if (!(det > 1e-12) || me < min_eig_t) { ok = 0; break; }
              for (uint32_t it = 0u; it < d->max_iters; it++) {
                  double bx = 0.0, by = 0.0;
                  for (uint32_t r = 0u; r < win; r++) {
                      double wy = py + vy + (double)((int32_t)r - rad);
                      for (uint32_t c = 0u; c < win; c++) {
                          double wx = px + vx + (double)((int32_t)c - rad);
                          uint32_t pi = r * win + c;
                          double diff = T[pi] - vs_bilin_f64(p1_a[l], wl, hl, wx, wy);
                          bx += GX[pi] * diff; by += GY[pi] * diff;
                      }
                  }
                  double dvx = (gyy * bx - gxy * by) / det;
                  double dvy = (-gxy * bx + gxx * by) / det;
                  vx += dvx; vy += dvy;
                  if (px + vx < 0.0 || px + vx > (double)(wl - 1u) ||
                      py + vy < 0.0 || py + vy > (double)(hl - 1u)) { ok = 0; break; }
                  if (dvx * dvx + dvy * dvy <= eps2) break;
              }
          }
          st_out[k] = ok ? 1u : 0u;
          out0[2u * k] = ok ? (x0 + vx) : x0;
          out0[2u * k + 1u] = ok ? (y0 + vy) : y0;
      }
      free(T); free(GX); free(GY);
    });

    for (uint32_t l = 0u; l < lv; l++) { free(p0[l]); free(p1[l]); }
    return atomic_load(&ref_oom) ? BM_ERR_MEMORY : BM_OK;
}

static bm_status build_ref_tvl1(const vis_vs_state *st, vis_vs_ref *ref)
{
    const bm_vision_flow_tvl1_desc *d = &st->tvl1_desc;
    const uint32_t sc = d->n_scales;
    const size_t hw = (size_t)d->height * d->width;
    double *p0[BM_VISION_MAX_TVL1_SCALES] = {0};
    double *p1[BM_VISION_MAX_TVL1_SCALES] = {0};
    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    ws[0] = d->width; hs[0] = d->height;
    p0[0] = (double *)malloc(hw * sizeof(double));
    p1[0] = (double *)malloc(hw * sizeof(double));
    ref->out0 = (double *)malloc(hw * sizeof(double));
    ref->out1 = (double *)malloc(hw * sizeof(double));
    ref->n0 = hw; ref->n1 = hw;
    if (!p0[0] || !p1[0] || !ref->out0 || !ref->out1) {
        free(p0[0]); free(p1[0]); return BM_ERR_MEMORY;
    }
    const float *i0 = (const float *)st->o_in0.contents;
    const float *i1 = (const float *)st->o_in1.contents;
    for (size_t i = 0u; i < hw; i++) {
        p0[0][i] = (double)i0[i]; p1[0][i] = (double)i1[i];
    }
    for (uint32_t l = 1u; l < sc; l++) {
        p0[l] = ref_pyr_down_d(p0[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l], &hs[l]);
        p1[l] = ref_pyr_down_d(p1[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l], &hs[l]);
        if (!p0[l] || !p1[l]) {
            for (uint32_t k = 0u; k <= l; k++) { free(p0[k]); free(p1[k]); }
            return BM_ERR_MEMORY;
        }
    }

    double *buf = (double *)calloc(hw * 14u, sizeof(double));
    if (!buf) {
        for (uint32_t l = 0u; l < sc; l++) { free(p0[l]); free(p1[l]); }
        return BM_ERR_MEMORY;
    }
    double *u = buf + 0u * hw, *v = buf + 1u * hw;
    double *p11 = buf + 2u * hw, *p12 = buf + 3u * hw;
    double *p21 = buf + 4u * hw, *p22 = buf + 5u * hw;
    double *i1x = buf + 6u * hw, *i1y = buf + 7u * hw;
    double *gx = buf + 8u * hw, *gy = buf + 9u * hw;
    double *rc = buf + 10u * hw, *g2 = buf + 11u * hw;
    double *tu = buf + 12u * hw, *tv = buf + 13u * hw;
    const double lt = (double)d->lambda * (double)d->theta;
    const double th = (double)d->theta;
    const double taut = (double)d->tau / (double)d->theta;
    const int med = (d->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (int l = (int)sc - 1; l >= 0; l--) {
        const uint32_t w = ws[l], h = hs[l];
        const size_t n = (size_t)w * h;
        if (l == (int)sc - 1) {
            memset(u, 0, n * 8u); memset(v, 0, n * 8u);
            memset(p11, 0, n * 8u); memset(p12, 0, n * 8u);
            memset(p21, 0, n * 8u); memset(p22, 0, n * 8u);
        } else {
            const uint32_t sw = ws[l + 1], sh = hs[l + 1];
            double *arrs[6] = {u, v, p11, p12, p21, p22};
            const double scales[6] = {2.0, 2.0, 1.0, 1.0, 1.0, 1.0};
            for (int a = 0; a < 6; a++) {
                double *src_a = arrs[a];
                double sc_a = scales[a];
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++)
                      for (uint32_t x = 0u; x < w; x++)
                          tu[(size_t)y * w + x] =
                              sc_a * vs_bilin_f64(src_a, sw, sh, 0.5 * x, 0.5 * y);
                });
                memcpy(src_a, tu, n * 8u);
            }
        }
        const double *i0l = p0[l], *i1l = p1[l];
        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              uint32_t ym = y > 0u ? y - 1u : 0u;
              uint32_t yp = y + 1u < h ? y + 1u : h - 1u;
              for (uint32_t x = 0u; x < w; x++) {
                  uint32_t xm = x > 0u ? x - 1u : 0u;
                  uint32_t xp = x + 1u < w ? x + 1u : w - 1u;
                  i1x[(size_t)y * w + x] =
                      0.5 * (i1l[(size_t)y * w + xp] - i1l[(size_t)y * w + xm]);
                  i1y[(size_t)y * w + x] =
                      0.5 * (i1l[(size_t)yp * w + x] - i1l[(size_t)ym * w + x]);
              }
          }
        });
        for (uint32_t wp = 0u; wp < d->n_warps; wp++) {
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
              uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
              for (uint32_t y = y0; y < y1; y++) {
                  for (uint32_t x = 0u; x < w; x++) {
                      size_t idx = (size_t)y * w + x;
                      double wx = (double)x + u[idx], wy = (double)y + v[idx];
                      if (wx < 0.0 || wx > (double)(w - 1u) || wy < 0.0 ||
                          wy > (double)(h - 1u)) {
                          gx[idx] = gy[idx] = rc[idx] = g2[idx] = 0.0;
                      } else {
                          double wv = vs_bilin_f64(i1l, w, h, wx, wy);
                          double xw = vs_bilin_f64(i1x, w, h, wx, wy);
                          double yw = vs_bilin_f64(i1y, w, h, wx, wy);
                          gx[idx] = xw; gy[idx] = yw;
                          rc[idx] = wv - xw * u[idx] - yw * v[idx] - i0l[idx];
                          g2[idx] = xw * xw + yw * yw;
                      }
                  }
              }
            });
            for (uint32_t it = 0u; it < d->n_iters; it++) {
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      for (uint32_t x = 0u; x < w; x++) {
                          size_t idx = (size_t)y * w + x;
                          double r = rc[idx] + gx[idx] * u[idx] + gy[idx] * v[idx];
                          double gg = g2[idx], du = 0.0, dv = 0.0;
                          if (r < -lt * gg) { du = lt * gx[idx]; dv = lt * gy[idx]; }
                          else if (r > lt * gg) { du = -lt * gx[idx]; dv = -lt * gy[idx]; }
                          else if (gg > 1e-10) { double s = -r / gg; du = s * gx[idx]; dv = s * gy[idx]; }
                          double d1 = (x + 1u < w ? p11[idx] : 0.0) -
                                      (x > 0u ? p11[idx - 1u] : 0.0) +
                                      (y + 1u < h ? p12[idx] : 0.0) -
                                      (y > 0u ? p12[idx - w] : 0.0);
                          double d2 = (x + 1u < w ? p21[idx] : 0.0) -
                                      (x > 0u ? p21[idx - 1u] : 0.0) +
                                      (y + 1u < h ? p22[idx] : 0.0) -
                                      (y > 0u ? p22[idx - w] : 0.0);
                          u[idx] = (u[idx] + du) + th * d1;
                          v[idx] = (v[idx] + dv) + th * d2;
                      }
                  }
                });
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      for (uint32_t x = 0u; x < w; x++) {
                          size_t idx = (size_t)y * w + x;
                          double ux = x + 1u < w ? (u[idx + 1u] - u[idx]) : 0.0;
                          double uy = y + 1u < h ? (u[idx + w] - u[idx]) : 0.0;
                          double vx = x + 1u < w ? (v[idx + 1u] - v[idx]) : 0.0;
                          double vy = y + 1u < h ? (v[idx + w] - v[idx]) : 0.0;
                          double i1n = 1.0 / (1.0 + taut * sqrt(ux * ux + uy * uy));
                          double i2n = 1.0 / (1.0 + taut * sqrt(vx * vx + vy * vy));
                          p11[idx] = (p11[idx] + taut * ux) * i1n;
                          p12[idx] = (p12[idx] + taut * uy) * i1n;
                          p21[idx] = (p21[idx] + taut * vx) * i2n;
                          p22[idx] = (p22[idx] + taut * vy) * i2n;
                      }
                  }
                });
            }
            if (med) {
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      uint32_t ym = y > 0u ? y - 1u : 0u;
                      uint32_t yp = y + 1u < h ? y + 1u : h - 1u;
                      for (uint32_t x = 0u; x < w; x++) {
                          uint32_t xm = x > 0u ? x - 1u : 0u;
                          uint32_t xp = x + 1u < w ? x + 1u : w - 1u;
                          double au[9] = {u[(size_t)ym*w+xm], u[(size_t)ym*w+x], u[(size_t)ym*w+xp],
                                          u[(size_t)y*w+xm],  u[(size_t)y*w+x],  u[(size_t)y*w+xp],
                                          u[(size_t)yp*w+xm], u[(size_t)yp*w+x], u[(size_t)yp*w+xp]};
                          double av[9] = {v[(size_t)ym*w+xm], v[(size_t)ym*w+x], v[(size_t)ym*w+xp],
                                          v[(size_t)y*w+xm],  v[(size_t)y*w+x],  v[(size_t)y*w+xp],
                                          v[(size_t)yp*w+xm], v[(size_t)yp*w+x], v[(size_t)yp*w+xp]};
                          tu[(size_t)y * w + x] = vs_med9_f64(au);
                          tv[(size_t)y * w + x] = vs_med9_f64(av);
                      }
                  }
                });
                memcpy(u, tu, n * 8u);
                memcpy(v, tv, n * 8u);
            }
        }
    }
    memcpy(ref->out0, u, hw * sizeof(double));
    memcpy(ref->out1, v, hw * sizeof(double));
    free(buf);
    for (uint32_t l = 0u; l < sc; l++) { free(p0[l]); free(p1[l]); }
    return BM_OK;
}

static bm_status build_ref_sgm(const vis_vs_state *st, vis_vs_ref *ref)
{
    const bm_vision_stereo_sgm_desc *d = &st->sgm_desc;
    const uint32_t B = d->batch, H = d->height, W = d->width, D = d->num_disparities;
    const size_t hw = (size_t)H * W;
    ref->out0 = (double *)malloc((size_t)B * hw * sizeof(double));
    ref->n0 = (size_t)B * hw;
    if (!ref->out0) return BM_ERR_MEMORY;

    const int is7x9 = (d->census == BM_VISION_CENSUS_7X9);
    const int ry = is7x9 ? 3 : 2, rx = is7x9 ? 4 : 2;
    const uint16_t max_b = is7x9 ? 62u : 24u;
    const uint16_t p1 = (uint16_t)d->p1, p2 = (uint16_t)d->p2;
    const int subp = (d->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u;
    const int lr_chk = (d->flags & BM_VISION_SGM_LR_CHECK) != 0u;
    const double uniq = (double)d->uniqueness_ratio;
    const uint32_t lr_md = d->lr_max_diff;

    uint64_t *cl = (uint64_t *)malloc(hw * sizeof(uint64_t));
    uint64_t *cr = (uint64_t *)malloc(hw * sizeof(uint64_t));
    uint16_t *S = (uint16_t *)malloc(hw * (size_t)D * sizeof(uint16_t));
    uint16_t *dr_wta = (uint16_t *)malloc(hw * sizeof(uint16_t));
    if (!cl || !cr || !S || !dr_wta) {
        free(cl); free(cr); free(S); free(dr_wta);
        return BM_ERR_MEMORY;
    }

    static const int dirs[8][2] = {{0, 1},  {0, -1}, {1, 0},  {-1, 0},
                                   {1, 1},  {-1, -1}, {1, -1}, {-1, 1}};
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    __block _Atomic int ref_oom = 0;

    for (uint32_t b = 0u; b < B; b++) {
        const float *il = (const float *)st->o_in0.contents + (size_t)b * hw;
        const float *ir = (const float *)st->o_in1.contents + (size_t)b * hw;
        double *dout = ref->out0 + (size_t)b * hw;
        memset(S, 0, hw * (size_t)D * sizeof(uint16_t));

        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              for (uint32_t x = 0u; x < W; x++) {
                  float cvl = il[(size_t)y * W + x], cvr = ir[(size_t)y * W + x];
                  uint64_t bl = 0ull, br = 0ull;
                  uint32_t bit = 0u;
                  for (int dy = -ry; dy <= ry; dy++) {
                      uint32_t yy = clamp_idx((int32_t)y + dy, H);
                      for (int dx = -rx; dx <= rx; dx++) {
                          if (dy == 0 && dx == 0) continue;
                          uint32_t xx = clamp_idx((int32_t)x + dx, W);
                          if (il[(size_t)yy * W + xx] < cvl) bl |= (1ull << bit);
                          if (ir[(size_t)yy * W + xx] < cvr) br |= (1ull << bit);
                          bit++;
                      }
                  }
                  cl[(size_t)y * W + x] = bl;
                  cr[(size_t)y * W + x] = br;
              }
          }
        });

        for (uint32_t pi = 0u; pi < d->num_paths; pi++) {
            const int dy = dirs[pi][0], dx = dirs[pi][1];
            const uint32_t n_lines =
                (dy == 0) ? H : ((dx == 0) ? W : (W + H - 1u));
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t l0 = (uint32_t)(((uint64_t)n_lines * t) / VIS_VS_GCD_PARTS);
              uint32_t l1 = (uint32_t)(((uint64_t)n_lines * (t + 1u)) / VIS_VS_GCD_PARTS);
              uint16_t *prev = (uint16_t *)malloc((size_t)D * sizeof(uint16_t));
              uint16_t *cur = (uint16_t *)malloc((size_t)D * sizeof(uint16_t));
              if (!prev || !cur) {
                  free(prev); free(cur);
                  atomic_store(&ref_oom, 1);
                  return;
              }
              for (uint32_t li = l0; li < l1; li++) {
                  int y = 0, x = 0;
                  if (dy == 0 && dx == 1)       { y = (int)li; x = 0; }
                  else if (dy == 0 && dx == -1) { y = (int)li; x = (int)W - 1; }
                  else if (dy == 1 && dx == 0)  { y = 0; x = (int)li; }
                  else if (dy == -1 && dx == 0) { y = (int)H - 1; x = (int)li; }
                  else if (dy == 1 && dx == 1)  { if (li < W) { y = 0; x = (int)li; } else { y = (int)(li - W + 1u); x = 0; } }
                  else if (dy == -1 && dx == -1){ if (li < W) { y = (int)H - 1; x = (int)li; } else { y = (int)(H - 1u - (li - W + 1u)); x = (int)W - 1; } }
                  else if (dy == 1 && dx == -1) { if (li < W) { y = 0; x = (int)li; } else { y = (int)(li - W + 1u); x = (int)W - 1; } }
                  else                          { if (li < W) { y = (int)H - 1; x = (int)li; } else { y = (int)(H - 1u - (li - W + 1u)); x = 0; } }

                  int first = 1;
                  uint16_t prev_min = 0u;
                  while (y >= 0 && y < (int)H && x >= 0 && x < (int)W) {
                      const size_t px = (size_t)y * W + (size_t)x;
                      const uint64_t lv_c = cl[px];
                      const uint64_t *cr_r = cr + (size_t)y * W;
                      uint16_t *sd = S + px * (size_t)D;
                      uint16_t cmin = 0xFFFFu;
                      if (first) {
                          for (uint32_t dd = 0u; dd < D; dd++) {
                              uint16_t mc = (dd <= (uint32_t)x)
                                                ? (uint16_t)__builtin_popcountll(
                                                      lv_c ^ cr_r[(uint32_t)x - dd])
                                                : max_b;
                              cur[dd] = mc;
                              sd[dd] = (uint16_t)(sd[dd] + mc);
                              if (mc < cmin) cmin = mc;
                          }
                          first = 0;
                      } else {
                          const uint32_t p2_b = (uint32_t)prev_min + p2;
                          for (uint32_t dd = 0u; dd < D; dd++) {
                              uint16_t mc = (dd <= (uint32_t)x)
                                                ? (uint16_t)__builtin_popcountll(
                                                      lv_c ^ cr_r[(uint32_t)x - dd])
                                                : max_b;
                              uint32_t m = prev[dd];
                              if (dd > 0u) { uint32_t c0 = (uint32_t)prev[dd - 1u] + p1; if (c0 < m) m = c0; }
                              if (dd + 1u < D) { uint32_t c1 = (uint32_t)prev[dd + 1u] + p1; if (c1 < m) m = c1; }
                              if (p2_b < m) m = p2_b;
                              uint16_t lv = (uint16_t)((uint32_t)mc + m - prev_min);
                              cur[dd] = lv;
                              sd[dd] = (uint16_t)(sd[dd] + lv);
                              if (lv < cmin) cmin = lv;
                          }
                      }
                      prev_min = cmin;
                      uint16_t *sw = prev; prev = cur; cur = sw;
                      y += dy; x += dx;
                  }
              }
              free(prev); free(cur);
            });
            if (atomic_load(&ref_oom)) break;
        }
        if (atomic_load(&ref_oom)) break;

        if (lr_chk) {
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
              uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
              for (uint32_t y = y0; y < y1; y++) {
                  for (uint32_t xr = 0u; xr < W; xr++) {
                      uint32_t bd = 0u;
                      uint32_t bc = 0xFFFFFFFFu;
                      uint32_t dmax = (W - 1u - xr) < (D - 1u) ? (W - 1u - xr) : (D - 1u);
                      for (uint32_t dd = 0u; dd <= dmax; dd++) {
                          uint32_t c = S[((size_t)y * W + (xr + dd)) * (size_t)D + dd];
                          if (c < bc) { bc = c; bd = dd; }
                      }
                      dr_wta[(size_t)y * W + xr] = (uint16_t)bd;
                  }
              }
            });
        }
        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              for (uint32_t x = 0u; x < W; x++) {
                  const uint16_t *sd = S + ((size_t)y * W + x) * (size_t)D;
                  uint32_t bd = 0u, bc = 0xFFFFFFFFu;
                  for (uint32_t dd = 0u; dd < D; dd++) {
                      if (sd[dd] < bc) { bc = sd[dd]; bd = dd; }
                  }
                  int valid = 1;
                  if (uniq > 0.0 && D > 2u) {
                      uint32_t c2 = 0xFFFFFFFFu;
                      for (uint32_t dd = 0u; dd < D; dd++) {
                          if (dd + 1u >= bd && bd + 1u >= dd) continue;
                          if (sd[dd] < c2) c2 = sd[dd];
                      }
                      if (c2 < 0xFFFFFFFFu &&
                          (double)c2 < (double)bc + (double)bc * uniq)
                          valid = 0;
                  }
                  if (valid && lr_chk) {
                      if (bd > x) valid = 0;
                      else {
                          uint32_t rd = dr_wta[(size_t)y * W + (x - bd)];
                          uint32_t diff = bd >= rd ? (bd - rd) : (rd - bd);
                          if (diff > lr_md) valid = 0;
                      }
                  }
                  if (!valid) {
                      dout[(size_t)y * W + x] = (double)BM_VISION_DISP_INVALID;
                  } else {
                      double dv = (double)bd;
                      if (subp && bd > 0u && bd + 1u < D) {
                          double cm = (double)sd[bd - 1u], c0 = (double)sd[bd],
                                 cp = (double)sd[bd + 1u];
                          double den = 2.0 * (cm - 2.0 * c0 + cp);
                          if (den > 1e-6) {
                              double dl = (cm - cp) / den;
                              if (dl < -0.5) dl = -0.5;
                              if (dl > 0.5) dl = 0.5;
                              dv += dl;
                          }
                      }
                      dout[(size_t)y * W + x] = dv;
                  }
              }
          }
        });
    }
    free(cl); free(cr); free(S); free(dr_wta);
    return atomic_load(&ref_oom) ? BM_ERR_MEMORY : BM_OK;
}

// ---------------------------------------------------------------------------
// Case 1: vision.hetero.lk_track.f32 Baselines
//   1. vimage.gcd10: Accelerate vImageConvolve_PlanarF pyramid + 10-core GCD LK
//   2. gcd.10c:      Zero-malloc 10-core GCD pyramidal LK
//   3. mpsg.*:       Single-CB MPSGraph 4-level conv2D pyramid + sampleGrid LK
// ---------------------------------------------------------------------------

static void vs_pyr_down_gcd10(const float *src, uint32_t ws, uint32_t hs,
                              float *tmp, float *dst, dispatch_queue_t q)
{
    const uint32_t wd = (ws + 1u) >> 1u, hd = (hs + 1u) >> 1u;
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)hs * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)hs * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          const float *sr = src + (size_t)y * ws;
          float *tr = tmp + (size_t)y * wd;
          for (uint32_t xd = 0u; xd < wd; xd++) {
              int32_t cx = (int32_t)(2u * xd);
              tr[xd] = 0.0625f * (sr[clamp_idx(cx - 2, ws)] +
                                  sr[clamp_idx(cx + 2, ws)]) +
                       0.25f * (sr[clamp_idx(cx - 1, ws)] +
                                sr[clamp_idx(cx + 1, ws)]) +
                       0.375f * sr[clamp_idx(cx, ws)];
          }
      }
    });
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)hd * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)hd * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t yd = y0; yd < y1; yd++) {
          int32_t cy = (int32_t)(2u * yd);
          const float *rm2 = tmp + (size_t)clamp_idx(cy - 2, hs) * wd;
          const float *rm1 = tmp + (size_t)clamp_idx(cy - 1, hs) * wd;
          const float *r0 = tmp + (size_t)clamp_idx(cy, hs) * wd;
          const float *rp1 = tmp + (size_t)clamp_idx(cy + 1, hs) * wd;
          const float *rp2 = tmp + (size_t)clamp_idx(cy + 2, hs) * wd;
          float *dr = dst + (size_t)yd * wd;
          for (uint32_t xd = 0u; xd < wd; xd++) {
              dr[xd] = 0.0625f * (rm2[xd] + rp2[xd]) +
                       0.25f * (rm1[xd] + rp1[xd]) + 0.375f * r0[xd];
          }
      }
    });
}

static void vs_pyr_down_vimage(const float *src, uint32_t ws, uint32_t hs,
                               float *blur, float *dst, void *vimg_tmp,
                               dispatch_queue_t q)
{
    static const float k5[25] = {
        1.f/256.f,  4.f/256.f,  6.f/256.f,  4.f/256.f,  1.f/256.f,
        4.f/256.f, 16.f/256.f, 24.f/256.f, 16.f/256.f,  4.f/256.f,
        6.f/256.f, 24.f/256.f, 36.f/256.f, 24.f/256.f,  6.f/256.f,
        4.f/256.f, 16.f/256.f, 24.f/256.f, 16.f/256.f,  4.f/256.f,
        1.f/256.f,  4.f/256.f,  6.f/256.f,  4.f/256.f,  1.f/256.f,
    };
    vImage_Buffer vb_src = {(void *)src, hs, ws, (size_t)ws * sizeof(float)};
    vImage_Buffer vb_dst = {(void *)blur, hs, ws, (size_t)ws * sizeof(float)};
    vImageConvolve_PlanarF(&vb_src, &vb_dst, vimg_tmp, 0, 0, k5, 5, 5, 0.0f,
                           kvImageEdgeExtend);
    const uint32_t wd = (ws + 1u) >> 1u, hd = (hs + 1u) >> 1u;
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)hd * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)hd * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t yd = y0; yd < y1; yd++) {
          const float *sr = blur + (size_t)(2u * yd) * ws;
          float *dr = dst + (size_t)yd * wd;
          for (uint32_t xd = 0u; xd < wd; xd++) dr[xd] = sr[2u * xd];
      }
    });
}

static bm_status run_lk_cpu_base(vis_vs_state *st, int use_vimage)
{
    const bm_vision_lk_desc *d = &st->lk_desc;
    const uint32_t lv = d->pyr_levels, n_pts = d->n_pts;
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims(d->width, d->height, lv, ws, hs);
    const float *p0[BM_VISION_MAX_PYR_LEVELS];
    const float *p1[BM_VISION_MAX_PYR_LEVELS];
    p0[0] = (const float *)st->b_in0.contents;
    p1[0] = (const float *)st->b_in1.contents;
    float *cur0 = st->sc0, *cur1 = st->sc1, *tmp = st->sc2;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t l = 1u; l < lv; l++) {
        p0[l] = cur0; p1[l] = cur1;
        if (use_vimage) {
            vs_pyr_down_vimage(p0[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur0,
                               st->vimg_tmp, q);
            vs_pyr_down_vimage(p1[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur1,
                               st->vimg_tmp, q);
        } else {
            vs_pyr_down_gcd10(p0[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur0, q);
            vs_pyr_down_gcd10(p1[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur1, q);
        }
        cur0 += (size_t)ws[l] * hs[l];
        cur1 += (size_t)ws[l] * hs[l];
    }

    const float *pts0 = (const float *)st->b_in2.contents;
    float *pts1 = (float *)st->b_out0.contents;
    uint32_t *status = (uint32_t *)st->b_out1.contents;
    const int32_t rad = (int32_t)d->win_radius;
    const uint32_t win = 2u * d->win_radius + 1u;
    const uint32_t pside = win + 2u, npix = win * win;
    const float inv_npix = 1.0f / (float)npix;
    const float eps2 = d->eps * d->eps;
    const float min_eig_t = d->min_eig_thresh;
    const uint32_t max_it = d->max_iters;
    const float *const *p0_a = p0;
    const float *const *p1_a = p1;
    const uint32_t *ws_a = ws, *hs_a = hs;

    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t k0 = (uint32_t)(((uint64_t)n_pts * t) / VIS_VS_GCD_PARTS);
      uint32_t k1 = (uint32_t)(((uint64_t)n_pts * (t + 1u)) / VIS_VS_GCD_PARTS);
      float P[33 * 33], T[31 * 31], GX[31 * 31], GY[31 * 31];
      for (uint32_t k = k0; k < k1; k++) {
          float x0 = pts0[2u * k], y0 = pts0[2u * k + 1u];
          float vx = 0.0f, vy = 0.0f;
          int ok = (x0 >= 0.0f && x0 <= (float)(ws_a[0] - 1u) && y0 >= 0.0f &&
                    y0 <= (float)(hs_a[0] - 1u));
          for (int l = (int)lv - 1; l >= 0 && ok; l--) {
              uint32_t wl = ws_a[l], hl = hs_a[l];
              float sc = 1.0f / (float)(1u << (uint32_t)l);
              float px = x0 * sc, py = y0 * sc;
              if (l < (int)lv - 1) { vx *= 2.0f; vy *= 2.0f; }
              if (px < 0.0f || px > (float)(wl - 1u) || py < 0.0f ||
                  py > (float)(hl - 1u) || px + vx < 0.0f ||
                  px + vx > (float)(wl - 1u) || py + vy < 0.0f ||
                  py + vy > (float)(hl - 1u)) { ok = 0; break; }
              for (uint32_t r = 0u; r < pside; r++) {
                  float sy = py + (float)((int32_t)r - (rad + 1));
                  for (uint32_t c = 0u; c < pside; c++) {
                      float sx = px + (float)((int32_t)c - (rad + 1));
                      P[r * pside + c] = vs_bilin_f32(p0_a[l], wl, hl, sx, sy);
                  }
              }
              float gxx = 0.0f, gxy = 0.0f, gyy = 0.0f;
              for (uint32_t r = 0u; r < win; r++) {
                  const float *r0 = P + r * pside;
                  const float *r1 = r0 + pside;
                  const float *r2 = r1 + pside;
                  for (uint32_t c = 0u; c < win; c++) {
                      uint32_t pi = r * win + c;
                      T[pi] = r1[c + 1u];
                      float gx = (3.0f * (r0[c + 2u] - r0[c]) +
                                  10.0f * (r1[c + 2u] - r1[c]) +
                                  3.0f * (r2[c + 2u] - r2[c])) * 0.03125f;
                      float gy = (3.0f * (r2[c] - r0[c]) +
                                  10.0f * (r2[c + 1u] - r0[c + 1u]) +
                                  3.0f * (r2[c + 2u] - r0[c + 2u])) * 0.03125f;
                      GX[pi] = gx; GY[pi] = gy;
                      gxx = fmaf(gx, gx, gxx);
                      gxy = fmaf(gx, gy, gxy);
                      gyy = fmaf(gy, gy, gyy);
                  }
              }
              float det = gxx * gyy - gxy * gxy;
              float dg = gxx - gyy;
              float me = 0.5f * ((gxx + gyy) -
                                 sqrtf(fmaxf(0.0f, dg * dg + 4.0f * gxy * gxy))) *
                         inv_npix;
              if (!isfinite(det) || det <= 1e-12f || me < min_eig_t) { ok = 0; break; }
              float inv_det = 1.0f / det;
              for (uint32_t it = 0u; it < max_it; it++) {
                  float bx = 0.0f, by = 0.0f;
                  for (uint32_t r = 0u; r < win; r++) {
                      float wy = py + vy + (float)((int32_t)r - rad);
                      for (uint32_t c = 0u; c < win; c++) {
                          float wx = px + vx + (float)((int32_t)c - rad);
                          uint32_t pi = r * win + c;
                          float diff = T[pi] - vs_bilin_f32(p1_a[l], wl, hl, wx, wy);
                          bx = fmaf(GX[pi], diff, bx);
                          by = fmaf(GY[pi], diff, by);
                      }
                  }
                  float dvx = (gyy * bx - gxy * by) * inv_det;
                  float dvy = (-gxy * bx + gxx * by) * inv_det;
                  if (!isfinite(dvx) || !isfinite(dvy)) { ok = 0; break; }
                  vx += dvx; vy += dvy;
                  if (px + vx < 0.0f || px + vx > (float)(wl - 1u) ||
                      py + vy < 0.0f || py + vy > (float)(hl - 1u)) { ok = 0; break; }
                  if (dvx * dvx + dvy * dvy <= eps2) break;
              }
          }
          status[k] = ok ? 1u : 0u;
          pts1[2u * k] = ok ? (x0 + vx) : x0;
          pts1[2u * k + 1u] = ok ? (y0 + vy) : y0;
      }
    });
    return BM_OK;
}

static MPSGraphTensor *mpsg_pyr_down_5tap(MPSGraph *g, MPSGraphTensor *src_nhwc)
{
    static const float k5[25] = {
        1.f/256.f,  4.f/256.f,  6.f/256.f,  4.f/256.f,  1.f/256.f,
        4.f/256.f, 16.f/256.f, 24.f/256.f, 16.f/256.f,  4.f/256.f,
        6.f/256.f, 24.f/256.f, 36.f/256.f, 24.f/256.f,  6.f/256.f,
        4.f/256.f, 16.f/256.f, 24.f/256.f, 16.f/256.f,  4.f/256.f,
        1.f/256.f,  4.f/256.f,  6.f/256.f,  4.f/256.f,  1.f/256.f,
    };
    MPSGraphTensor *padded =
        [g padTensor:src_nhwc
         withPaddingMode:MPSGraphPaddingModeClampToEdge
             leftPadding:@[ @0, @2, @2, @0 ]
            rightPadding:@[ @0, @2, @2, @0 ]
           constantValue:0.0
                    name:nil];
    NSData *kd = [NSData dataWithBytes:k5 length:sizeof k5];
    MPSGraphTensor *wt = [g constantWithData:kd
                                       shape:@[ @5, @5, @1, @1 ]
                                    dataType:MPSDataTypeFloat32];
    MPSGraphConvolution2DOpDescriptor *cd = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:2
                      strideInY:2
                dilationRateInX:1
                dilationRateInY:1
                         groups:1
                    paddingLeft:0
                   paddingRight:0
                     paddingTop:0
                  paddingBottom:0
                   paddingStyle:MPSGraphPaddingStyleExplicit
                     dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                  weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    return [g convolution2DWithSourceTensor:padded
                              weightsTensor:wt
                                 descriptor:cd
                                       name:nil];
}

// MPSGraph single-CB LK baseline: GPU 5-tap Gaussian pyramid (conv2D) + GPU
// sampleGrid template setup & iterative Lucas-Kanade (L1/L0/exL1/exL0 + .ev).
static void build_lk_mpsg_cands(vis_vs_state *st,
                                NSMutableArray<BMVsVisCand *> *cands)
{
    const bm_vision_lk_desc *d = &st->lk_desc;
    const uint32_t lv = d->pyr_levels, n_pts = d->n_pts;
    const uint32_t win = 2u * d->win_radius + 1u, npix = win * win;
    const int32_t rad = (int32_t)d->win_radius;
    uint32_t ws[BM_VISION_MAX_PYR_LEVELS], hs[BM_VISION_MAX_PYR_LEVELS];
    pyr_dims(d->width, d->height, lv, ws, hs);

    // Check memory footprint for full-GPU MPSGraph LK
    size_t need = (size_t)n_pts * npix * 3u * 4u + (size_t)n_pts * 8u * 4u;
    for (uint32_t l = 1u; l < lv; l++) need += (size_t)ws[l] * hs[l] * 2u * 4u;
    if (need > ((size_t)1u << 30)) return;

    NSMutableArray<id<MTLBuffer>> *owned = [NSMutableArray new];
    id<MTLBuffer> p0_bufs[BM_VISION_MAX_PYR_LEVELS];
    id<MTLBuffer> p1_bufs[BM_VISION_MAX_PYR_LEVELS];
    p0_bufs[0] = st->b_in0;
    p1_bufs[0] = st->b_in1;
    for (uint32_t l = 1u; l < lv; l++) {
        p0_bufs[l] = new_shared_buf((size_t)ws[l] * hs[l] * 4u);
        p1_bufs[l] = new_shared_buf((size_t)ws[l] * hs[l] * 4u);
        if (!p0_bufs[l] || !p1_bufs[l]) return;
        [owned addObject:p0_bufs[l]];
        [owned addObject:p1_bufs[l]];
    }
    id<MTLBuffer> b_T = new_shared_buf((size_t)n_pts * npix * 4u);
    id<MTLBuffer> b_GX = new_shared_buf((size_t)n_pts * npix * 4u);
    id<MTLBuffer> b_GY = new_shared_buf((size_t)n_pts * npix * 4u);
    id<MTLBuffer> b_ginv = new_shared_buf((size_t)n_pts * 3u * 4u); // gxx,gxy,gyy
    id<MTLBuffer> b_v[2] = {new_shared_buf((size_t)n_pts * 2u * 4u),
                            new_shared_buf((size_t)n_pts * 2u * 4u)};
    id<MTLBuffer> b_ok[2] = {new_shared_buf((size_t)n_pts * 4u),
                             new_shared_buf((size_t)n_pts * 4u)};
    if (!b_T || !b_GX || !b_GY || !b_ginv || !b_v[0] || !b_v[1] || !b_ok[0] ||
        !b_ok[1]) {
        return;
    }
    [owned addObjectsFromArray:@[ b_T, b_GX, b_GY, b_ginv, b_v[0], b_v[1],
                                  b_ok[0], b_ok[1] ]];

    // Precompute patch offset grid [1, 1, npix, 2] as NSData
    float *offs = (float *)malloc((size_t)npix * 2u * sizeof(float));
    if (!offs) return;
    for (uint32_t r = 0u; r < win; r++)
        for (uint32_t c = 0u; c < win; c++) {
            offs[(r * win + c) * 2u] = (float)((int32_t)c - rad);
            offs[(r * win + c) * 2u + 1u] = (float)((int32_t)r - rad);
        }
    NSData *off_data = [NSData dataWithBytes:offs length:(size_t)npix * 8u];
    free(offs);

    MPSGraphTensorData *td_p0[BM_VISION_MAX_PYR_LEVELS];
    MPSGraphTensorData *td_p1[BM_VISION_MAX_PYR_LEVELS];
    for (uint32_t l = 0u; l < lv; l++) {
        td_p0[l] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:p0_bufs[l]
                        shape:@[ @1, @(hs[l]), @(ws[l]), @1 ]
                     dataType:MPSDataTypeFloat32];
        td_p1[l] = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:p1_bufs[l]
                        shape:@[ @1, @(hs[l]), @(ws[l]), @1 ]
                     dataType:MPSDataTypeFloat32];
    }
    MPSGraphTensorData *td_pts0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_in2
                    shape:@[ @(n_pts), @2 ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pts1 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out0
                    shape:@[ @(n_pts), @2 ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_st_u32 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_out1
                    shape:@[ @(n_pts) ]
                 dataType:MPSDataTypeUInt32];
    MPSGraphTensorData *td_T = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_T shape:@[ @(n_pts), @(npix) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_GX = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_GX shape:@[ @(n_pts), @(npix) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_GY = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_GY shape:@[ @(n_pts), @(npix) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ginv = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_ginv shape:@[ @(n_pts), @3 ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:b_v[0]
                                                shape:@[ @(n_pts), @2 ]
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:b_v[1]
                                                shape:@[ @(n_pts), @2 ]
                                             dataType:MPSDataTypeFloat32]};
    MPSGraphTensorData *td_ok[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ok[0]
                                                shape:@[ @(n_pts) ]
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ok[1]
                                                shape:@[ @(n_pts) ]
                                             dataType:MPSDataTypeFloat32]};

    // Build reusable graphs once, then compile into L1/L0/exL1/exL0 variants:
    // Step 0: Pyramid build (both images) + initialize v=0, ok=in_bounds
    MPSGraph *g_pyr = [MPSGraph new];
    MPSGraphTensor *ti0 = [g_pyr placeholderWithShape:@[ @1, @(hs[0]), @(ws[0]), @1 ]
                                             dataType:MPSDataTypeFloat32 name:@"i0"];
    MPSGraphTensor *ti1 = [g_pyr placeholderWithShape:@[ @1, @(hs[0]), @(ws[0]), @1 ]
                                             dataType:MPSDataTypeFloat32 name:@"i1"];
    MPSGraphTensor *tpts = [g_pyr placeholderWithShape:@[ @(n_pts), @2 ]
                                              dataType:MPSDataTypeFloat32 name:@"pts0"];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *pyr_res =
        [NSMutableDictionary new];
    MPSGraphTensor *c0 = ti0, *c1 = ti1;
    for (uint32_t l = 1u; l < lv; l++) {
        c0 = mpsg_pyr_down_5tap(g_pyr, c0);
        c1 = mpsg_pyr_down_5tap(g_pyr, c1);
        pyr_res[c0] = td_p0[l];
        pyr_res[c1] = td_p1[l];
    }
    MPSGraphTensor *v_zero = [g_pyr constantWithScalar:0.0
                                                 shape:@[ @(n_pts), @2 ]
                                              dataType:MPSDataTypeFloat32];
    MPSGraphTensor *px0 = [g_pyr sliceTensor:tpts dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *py0 = [g_pyr sliceTensor:tpts dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *in_x = [g_pyr logicalANDWithPrimaryTensor:
        [g_pyr greaterThanOrEqualToWithPrimaryTensor:px0 secondaryTensor:mpsg_c32(g_pyr, 0.0f) name:nil]
                                              secondaryTensor:
        [g_pyr lessThanOrEqualToWithPrimaryTensor:px0 secondaryTensor:mpsg_c32(g_pyr, (float)(ws[0] - 1u)) name:nil]
                                                         name:nil];
    MPSGraphTensor *in_y = [g_pyr logicalANDWithPrimaryTensor:
        [g_pyr greaterThanOrEqualToWithPrimaryTensor:py0 secondaryTensor:mpsg_c32(g_pyr, 0.0f) name:nil]
                                              secondaryTensor:
        [g_pyr lessThanOrEqualToWithPrimaryTensor:py0 secondaryTensor:mpsg_c32(g_pyr, (float)(hs[0] - 1u)) name:nil]
                                                         name:nil];
    MPSGraphTensor *ok_init = [g_pyr reshapeTensor:
        [g_pyr castTensor:[g_pyr logicalANDWithPrimaryTensor:in_x secondaryTensor:in_y name:nil]
                   toType:MPSDataTypeFloat32 name:nil]
                                         withShape:@[ @(n_pts) ] name:nil];
    pyr_res[v_zero] = td_v[0];
    pyr_res[ok_init] = td_ok[0];
    NSDictionary *pyr_feeds = @{ti0 : td_p0[0], ti1 : td_p1[0], tpts : td_pts0};

    // Per-level setup graph & per-level 1-iter ping-pong graphs (2 parity copies)
    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};

    // Pre-construct level graph templates once
    MPSGraph *g_setup[BM_VISION_MAX_PYR_LEVELS];
    NSDictionary *f_setup[BM_VISION_MAX_PYR_LEVELS];
    NSDictionary *r_setup[BM_VISION_MAX_PYR_LEVELS];
    MPSGraph *g_iter[BM_VISION_MAX_PYR_LEVELS][2];
    NSDictionary *f_iter[BM_VISION_MAX_PYR_LEVELS][2];
    NSDictionary *r_iter[BM_VISION_MAX_PYR_LEVELS][2];

    int cur_slot = 0; // tracks ping-pong parity across entire coarse-to-fine pass
    for (int l = (int)lv - 1; l >= 0; l--) {
        const uint32_t wl = ws[l], hl = hs[l];
        const float sc = 1.0f / (float)(1u << (uint32_t)l);
        const int is_top = (l == (int)lv - 1);
        const int s_in = cur_slot, s_out = 1 - cur_slot;

        // Setup graph: scale v by 2 (unless top), sample T & Scharr GX, GY, compute G_inv & ok
        MPSGraph *gs = [MPSGraph new];
        MPSGraphTensor *timg = [gs placeholderWithShape:@[ @1, @(hl), @(wl), @1 ]
                                               dataType:MPSDataTypeFloat32 name:@"img0"];
        MPSGraphTensor *tp = [gs placeholderWithShape:@[ @(n_pts), @2 ]
                                             dataType:MPSDataTypeFloat32 name:@"pts0"];
        MPSGraphTensor *tv = [gs placeholderWithShape:@[ @(n_pts), @2 ]
                                             dataType:MPSDataTypeFloat32 name:@"v"];
        MPSGraphTensor *tok = [gs placeholderWithShape:@[ @(n_pts) ]
                                              dataType:MPSDataTypeFloat32 name:@"ok"];
        MPSGraphTensor *tv_s = is_top ? tv
            : [gs multiplicationWithPrimaryTensor:tv secondaryTensor:mpsg_c32(gs, 2.0f) name:nil];
        MPSGraphTensor *base = [gs multiplicationWithPrimaryTensor:tp secondaryTensor:mpsg_c32(gs, sc) name:nil];
        MPSGraphTensor *base4 = [gs reshapeTensor:base withShape:@[ @1, @(n_pts), @1, @2 ] name:nil];
        MPSGraphTensor *off4 = [gs constantWithData:off_data shape:@[ @1, @1, @(npix), @2 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *grid = [gs additionWithPrimaryTensor:base4 secondaryTensor:off4 name:nil];

        // Sample 3x3 neighborhood around each patch point via sampleGrid for exact Scharr
        MPSGraphTensor *(^sample_shift)(float, float) =
            ^MPSGraphTensor *(float dx, float dy) {
            float sh[2] = {dx, dy};
            MPSGraphTensor *sv = [gs constantWithData:[NSData dataWithBytes:sh length:8]
                                                shape:@[ @1, @1, @1, @2 ]
                                             dataType:MPSDataTypeFloat32];
            MPSGraphTensor *g2 = [gs additionWithPrimaryTensor:grid secondaryTensor:sv name:nil];
            MPSGraphTensor *smp = [gs sampleGridWithSourceTensor:timg
                                                coordinateTensor:g2
                                                          layout:MPSGraphTensorNamedDataLayoutNHWC
                                            normalizeCoordinates:NO
                                             relativeCoordinates:NO
                                                    alignCorners:YES
                                                     paddingMode:MPSGraphPaddingModeClampToEdge
                                                    samplingMode:MPSGraphResizeBilinear
                                                   constantValue:0.0
                                                            name:nil];
            return [gs reshapeTensor:smp withShape:@[ @(n_pts), @(npix) ] name:nil];
        };
        MPSGraphTensor *T_t = sample_shift(0.0f, 0.0f);
        MPSGraphTensor *v00 = sample_shift(-1.0f, -1.0f);
        MPSGraphTensor *v01 = sample_shift( 0.0f, -1.0f);
        MPSGraphTensor *v02 = sample_shift( 1.0f, -1.0f);
        MPSGraphTensor *v10 = sample_shift(-1.0f,  0.0f);
        MPSGraphTensor *v12 = sample_shift( 1.0f,  0.0f);
        MPSGraphTensor *v20 = sample_shift(-1.0f,  1.0f);
        MPSGraphTensor *v21 = sample_shift( 0.0f,  1.0f);
        MPSGraphTensor *v22 = sample_shift( 1.0f,  1.0f);
        MPSGraphTensor *gx_num = [gs additionWithPrimaryTensor:
            [gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 3.0f)
                                secondaryTensor:[gs additionWithPrimaryTensor:[gs subtractionWithPrimaryTensor:v02 secondaryTensor:v00 name:nil]
                                                              secondaryTensor:[gs subtractionWithPrimaryTensor:v22 secondaryTensor:v20 name:nil] name:nil] name:nil]
                                               secondaryTensor:
            [gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 10.0f)
                                secondaryTensor:[gs subtractionWithPrimaryTensor:v12 secondaryTensor:v10 name:nil] name:nil] name:nil];
        MPSGraphTensor *GX_t = [gs multiplicationWithPrimaryTensor:gx_num secondaryTensor:mpsg_c32(gs, 0.03125f) name:nil];
        MPSGraphTensor *gy_num = [gs additionWithPrimaryTensor:
            [gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 3.0f)
                                secondaryTensor:[gs additionWithPrimaryTensor:[gs subtractionWithPrimaryTensor:v20 secondaryTensor:v00 name:nil]
                                                              secondaryTensor:[gs subtractionWithPrimaryTensor:v22 secondaryTensor:v02 name:nil] name:nil] name:nil]
                                               secondaryTensor:
            [gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 10.0f)
                                secondaryTensor:[gs subtractionWithPrimaryTensor:v21 secondaryTensor:v01 name:nil] name:nil] name:nil];
        MPSGraphTensor *GY_t = [gs multiplicationWithPrimaryTensor:gy_num secondaryTensor:mpsg_c32(gs, 0.03125f) name:nil];

        MPSGraphTensor *gxx = [gs reductionSumWithTensor:[gs squareWithTensor:GX_t name:nil] axis:1 name:nil]; // [N,1]
        MPSGraphTensor *gxy = [gs reductionSumWithTensor:[gs multiplicationWithPrimaryTensor:GX_t secondaryTensor:GY_t name:nil] axis:1 name:nil];
        MPSGraphTensor *gyy = [gs reductionSumWithTensor:[gs squareWithTensor:GY_t name:nil] axis:1 name:nil];
        MPSGraphTensor *det = [gs subtractionWithPrimaryTensor:[gs multiplicationWithPrimaryTensor:gxx secondaryTensor:gyy name:nil]
                                               secondaryTensor:[gs squareWithTensor:gxy name:nil] name:nil];
        MPSGraphTensor *dg = [gs subtractionWithPrimaryTensor:gxx secondaryTensor:gyy name:nil];
        MPSGraphTensor *disc = [gs squareRootWithTensor:[gs maximumWithPrimaryTensor:mpsg_c32(gs, 0.0f)
            secondaryTensor:[gs additionWithPrimaryTensor:[gs squareWithTensor:dg name:nil]
                                          secondaryTensor:[gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 4.0f)
                                                                              secondaryTensor:[gs squareWithTensor:gxy name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *me = [gs multiplicationWithPrimaryTensor:mpsg_c32(gs, 0.5f / (float)npix)
                                                 secondaryTensor:[gs subtractionWithPrimaryTensor:[gs additionWithPrimaryTensor:gxx secondaryTensor:gyy name:nil]
                                                                                  secondaryTensor:disc name:nil] name:nil];
        MPSGraphTensor *good_g = [gs logicalANDWithPrimaryTensor:
            [gs greaterThanWithPrimaryTensor:det secondaryTensor:mpsg_c32(gs, 1e-12f) name:nil]
                                                 secondaryTensor:
            [gs greaterThanOrEqualToWithPrimaryTensor:me secondaryTensor:mpsg_c32(gs, d->min_eig_thresh) name:nil] name:nil];
        MPSGraphTensor *safe_det = [gs selectWithPredicateTensor:good_g truePredicateTensor:det falsePredicateTensor:mpsg_c32(gs, 1.0f) name:nil];
        MPSGraphTensor *inv_det = [gs divisionWithPrimaryTensor:mpsg_c32(gs, 1.0f) secondaryTensor:safe_det name:nil];
        MPSGraphTensor *ginv = [gs concatTensors:@[
            [gs multiplicationWithPrimaryTensor:gyy secondaryTensor:inv_det name:nil],
            [gs multiplicationWithPrimaryTensor:[gs negativeWithTensor:gxy name:nil] secondaryTensor:inv_det name:nil],
            [gs multiplicationWithPrimaryTensor:gxx secondaryTensor:inv_det name:nil]
        ] dimension:1 name:nil]; // [N, 3] = (gyy/det, -gxy/det, gxx/det)
        MPSGraphTensor *ok_new = [gs multiplicationWithPrimaryTensor:tok
            secondaryTensor:[gs reshapeTensor:[gs castTensor:good_g toType:MPSDataTypeFloat32 name:nil] withShape:@[ @(n_pts) ] name:nil] name:nil];

        g_setup[l] = gs;
        f_setup[l] = @{timg : td_p0[l], tp : td_pts0, tv : td_v[s_in], tok : td_ok[s_in]};
        r_setup[l] = @{T_t : td_T, GX_t : td_GX, GY_t : td_GY, ginv : td_ginv, tv_s : td_v[s_out], ok_new : td_ok[s_out]};
        cur_slot = s_out;

        // 2 ping-pong iter graphs for level l (par = 0: slot0->slot1, par = 1: slot1->slot0)
        for (int par = 0; par < 2; par++) {
            MPSGraph *gi = [MPSGraph new];
            MPSGraphTensor *ti1_p = [gi placeholderWithShape:@[ @1, @(hl), @(wl), @1 ] dataType:MPSDataTypeFloat32 name:@"img1"];
            MPSGraphTensor *tp_p = [gi placeholderWithShape:@[ @(n_pts), @2 ] dataType:MPSDataTypeFloat32 name:@"pts0"];
            MPSGraphTensor *tv_p = [gi placeholderWithShape:@[ @(n_pts), @2 ] dataType:MPSDataTypeFloat32 name:@"v"];
            MPSGraphTensor *tok_p = [gi placeholderWithShape:@[ @(n_pts) ] dataType:MPSDataTypeFloat32 name:@"ok"];
            MPSGraphTensor *tT_p = [gi placeholderWithShape:@[ @(n_pts), @(npix) ] dataType:MPSDataTypeFloat32 name:@"T"];
            MPSGraphTensor *tGX_p = [gi placeholderWithShape:@[ @(n_pts), @(npix) ] dataType:MPSDataTypeFloat32 name:@"GX"];
            MPSGraphTensor *tGY_p = [gi placeholderWithShape:@[ @(n_pts), @(npix) ] dataType:MPSDataTypeFloat32 name:@"GY"];
            MPSGraphTensor *tgi_p = [gi placeholderWithShape:@[ @(n_pts), @3 ] dataType:MPSDataTypeFloat32 name:@"ginv"];

            MPSGraphTensor *cen = [gi additionWithPrimaryTensor:
                [gi multiplicationWithPrimaryTensor:tp_p secondaryTensor:mpsg_c32(gi, sc) name:nil]
                                                secondaryTensor:tv_p name:nil];
            MPSGraphTensor *cen4 = [gi reshapeTensor:cen withShape:@[ @1, @(n_pts), @1, @2 ] name:nil];
            MPSGraphTensor *offi = [gi constantWithData:off_data shape:@[ @1, @1, @(npix), @2 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensor *grd = [gi additionWithPrimaryTensor:cen4 secondaryTensor:offi name:nil];
            MPSGraphTensor *W_t = [gi reshapeTensor:
                [gi sampleGridWithSourceTensor:ti1_p coordinateTensor:grd
                                        layout:MPSGraphTensorNamedDataLayoutNHWC
                          normalizeCoordinates:NO relativeCoordinates:NO alignCorners:YES
                                   paddingMode:MPSGraphPaddingModeClampToEdge
                                  samplingMode:MPSGraphResizeBilinear
                                 constantValue:0.0 name:nil]
                                          withShape:@[ @(n_pts), @(npix) ] name:nil];
            MPSGraphTensor *diff = [gi subtractionWithPrimaryTensor:tT_p secondaryTensor:W_t name:nil];
            MPSGraphTensor *bx = [gi reductionSumWithTensor:[gi multiplicationWithPrimaryTensor:tGX_p secondaryTensor:diff name:nil] axis:1 name:nil];
            MPSGraphTensor *by = [gi reductionSumWithTensor:[gi multiplicationWithPrimaryTensor:tGY_p secondaryTensor:diff name:nil] axis:1 name:nil];
            MPSGraphTensor *m0 = [gi sliceTensor:tgi_p dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *m1 = [gi sliceTensor:tgi_p dimension:1 start:1 length:1 name:nil];
            MPSGraphTensor *m2 = [gi sliceTensor:tgi_p dimension:1 start:2 length:1 name:nil];
            MPSGraphTensor *dvx = [gi additionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:m0 secondaryTensor:bx name:nil]
                                                secondaryTensor:[gi multiplicationWithPrimaryTensor:m1 secondaryTensor:by name:nil] name:nil];
            MPSGraphTensor *dvy = [gi additionWithPrimaryTensor:[gi multiplicationWithPrimaryTensor:m1 secondaryTensor:bx name:nil]
                                                secondaryTensor:[gi multiplicationWithPrimaryTensor:m2 secondaryTensor:by name:nil] name:nil];
            MPSGraphTensor *dv = [gi concatTensors:@[ dvx, dvy ] dimension:1 name:nil];
            MPSGraphTensor *ok2 = [gi reshapeTensor:tok_p withShape:@[ @(n_pts), @1 ] name:nil];
            MPSGraphTensor *v_next = [gi additionWithPrimaryTensor:tv_p
                secondaryTensor:[gi multiplicationWithPrimaryTensor:dv secondaryTensor:ok2 name:nil] name:nil];
            MPSGraphTensor *ncen = [gi additionWithPrimaryTensor:
                [gi multiplicationWithPrimaryTensor:tp_p secondaryTensor:mpsg_c32(gi, sc) name:nil]
                                                 secondaryTensor:v_next name:nil];
            MPSGraphTensor *nx = [gi sliceTensor:ncen dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *ny = [gi sliceTensor:ncen dimension:1 start:1 length:1 name:nil];
            MPSGraphTensor *ib = [gi logicalANDWithPrimaryTensor:
                [gi logicalANDWithPrimaryTensor:[gi greaterThanOrEqualToWithPrimaryTensor:nx secondaryTensor:mpsg_c32(gi, 0.0f) name:nil]
                                secondaryTensor:[gi lessThanOrEqualToWithPrimaryTensor:nx secondaryTensor:mpsg_c32(gi, (float)(wl - 1u)) name:nil] name:nil]
                                                 secondaryTensor:
                [gi logicalANDWithPrimaryTensor:[gi greaterThanOrEqualToWithPrimaryTensor:ny secondaryTensor:mpsg_c32(gi, 0.0f) name:nil]
                                secondaryTensor:[gi lessThanOrEqualToWithPrimaryTensor:ny secondaryTensor:mpsg_c32(gi, (float)(hl - 1u)) name:nil] name:nil] name:nil];
            MPSGraphTensor *ok_next = [gi multiplicationWithPrimaryTensor:tok_p
                secondaryTensor:[gi reshapeTensor:[gi castTensor:ib toType:MPSDataTypeFloat32 name:nil] withShape:@[ @(n_pts) ] name:nil] name:nil];

            g_iter[l][par] = gi;
            f_iter[l][par] = @{ti1_p : td_p1[l], tp_p : td_pts0, tv_p : td_v[par],
                               tok_p : td_ok[par], tT_p : td_T, tGX_p : td_GX,
                               tGY_p : td_GY, tgi_p : td_ginv};
            r_iter[l][par] = @{v_next : td_v[1 - par], ok_next : td_ok[1 - par]};
        }
        cur_slot = (cur_slot + (int)(d->max_iters & 1u)) & 1;
    }

    // Finalize graph: write pts1 = ok ? (pts0 + v) : pts0, status = uint32(ok > 0.5)
    MPSGraph *g_fin = [MPSGraph new];
    MPSGraphTensor *fp0 = [g_fin placeholderWithShape:@[ @(n_pts), @2 ] dataType:MPSDataTypeFloat32 name:@"p0"];
    MPSGraphTensor *fv = [g_fin placeholderWithShape:@[ @(n_pts), @2 ] dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *fok = [g_fin placeholderWithShape:@[ @(n_pts) ] dataType:MPSDataTypeFloat32 name:@"ok"];
    MPSGraphTensor *fok2 = [g_fin reshapeTensor:fok withShape:@[ @(n_pts), @1 ] name:nil];
    MPSGraphTensor *fp1 = [g_fin additionWithPrimaryTensor:fp0
        secondaryTensor:[g_fin multiplicationWithPrimaryTensor:fv secondaryTensor:fok2 name:nil] name:nil];
    MPSGraphTensor *fst = [g_fin castTensor:[g_fin greaterThanWithPrimaryTensor:fok secondaryTensor:mpsg_c32(g_fin, 0.5f) name:nil]
                                     toType:MPSDataTypeUInt32 name:nil];
    NSDictionary *f_fin = @{fp0 : td_pts0, fv : td_v[cur_slot], fok : td_ok[cur_slot]};
    NSDictionary *r_fin = @{fp1 : td_pts1, fst : td_st_u32};

    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSMutableArray<BMVsVisStep *> *steps = [NSMutableArray new];
            BMVsVisStep *sp = compile_mpsg_step(g_pyr, pyr_feeds, pyr_res, opts[oi], ex);
            if (!sp) continue;
            [steps addObject:sp];
            int ok_all = 1;
            int slot = 0;
            for (int l = (int)lv - 1; l >= 0 && ok_all; l--) {
                BMVsVisStep *ss = compile_mpsg_step(g_setup[l], f_setup[l], r_setup[l], opts[oi], ex);
                BMVsVisStep *si0 = compile_mpsg_step(g_iter[l][0], f_iter[l][0], r_iter[l][0], opts[oi], ex);
                BMVsVisStep *si1 = compile_mpsg_step(g_iter[l][1], f_iter[l][1], r_iter[l][1], opts[oi], ex);
                if (!ss || !si0 || !si1) { ok_all = 0; break; }
                [steps addObject:ss];
                slot = 1 - slot;
                for (uint32_t it = 0u; it < d->max_iters; it++) {
                    [steps addObject:(slot == 0 ? si0 : si1)];
                    slot = 1 - slot;
                }
            }
            if (!ok_all) continue;
            BMVsVisStep *sf = compile_mpsg_step(g_fin, f_fin, r_fin, opts[oi], ex);
            if (!sf) continue;
            [steps addObject:sf];

            BMVsVisCand *cand = [BMVsVisCand new];
            cand.name = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            cand.kind = VIS_CAND_MPSG;
            cand.useExec = ex;
            cand.optLevel = opts[oi];
            cand.steps = steps;
            cand.ownedBufs = owned;
            [cands addObject:cand];
        }
    }
}

// ---------------------------------------------------------------------------
// Case 2: gpu.vision.flow_tvl1.f32 Baselines
//   1. vdsp.gcd10: Accelerate vDSP + 10-core GCD TV-L1
//   2. gcd.10c:    Zero-malloc 10-core GCD TV-L1
//   3. mpsg.*:     Single-CB MPSGraph TV-L1 (L1/L0/exL1/exL0 + .ev)
// ---------------------------------------------------------------------------

static bm_status run_tvl1_cpu_base(vis_vs_state *st, int use_vdsp)
{
    const bm_vision_flow_tvl1_desc *d = &st->tvl1_desc;
    const uint32_t sc = d->n_scales;
    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    pyr_dims(d->width, d->height, sc, ws, hs);
    const size_t hw = (size_t)d->width * d->height;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    const float *p0[BM_VISION_MAX_TVL1_SCALES];
    const float *p1[BM_VISION_MAX_TVL1_SCALES];
    p0[0] = (const float *)st->b_in0.contents;
    p1[0] = (const float *)st->b_in1.contents;
    float *cur0 = st->sc0, *cur1 = st->sc1, *tmp = st->sc2;
    for (uint32_t l = 1u; l < sc; l++) {
        p0[l] = cur0; p1[l] = cur1;
        vs_pyr_down_gcd10(p0[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur0, q);
        vs_pyr_down_gcd10(p1[l - 1u], ws[l - 1u], hs[l - 1u], tmp, cur1, q);
        cur0 += (size_t)ws[l] * hs[l];
        cur1 += (size_t)ws[l] * hs[l];
    }

    // Pre-allocated scratch slices inside st->sc3 (14 * hw floats)
    float *u = st->sc3 + 0u * hw,   *v = st->sc3 + 1u * hw;
    float *p11 = st->sc3 + 2u * hw, *p12 = st->sc3 + 3u * hw;
    float *p21 = st->sc3 + 4u * hw, *p22 = st->sc3 + 5u * hw;
    float *i1x = st->sc3 + 6u * hw, *i1y = st->sc3 + 7u * hw;
    float *gx = st->sc3 + 8u * hw,  *gy = st->sc3 + 9u * hw;
    float *rc = st->sc3 + 10u * hw, *g2 = st->sc3 + 11u * hw;
    float *tu = st->sc3 + 12u * hw, *tv = st->sc3 + 13u * hw;

    const float lt = d->lambda * d->theta, th = d->theta, taut = d->tau / d->theta;
    const int med = (d->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;

    for (int l = (int)sc - 1; l >= 0; l--) {
        const uint32_t w = ws[l], h = hs[l];
        const size_t n = (size_t)w * h;
        if (l == (int)sc - 1) {
            memset(u, 0, n * 4u); memset(v, 0, n * 4u);
            memset(p11, 0, n * 4u); memset(p12, 0, n * 4u);
            memset(p21, 0, n * 4u); memset(p22, 0, n * 4u);
        } else {
            const uint32_t sw = ws[l + 1], sh = hs[l + 1];
            float *arrs[6] = {u, v, p11, p12, p21, p22};
            const float scales[6] = {2.0f, 2.0f, 1.0f, 1.0f, 1.0f, 1.0f};
            for (int a = 0; a < 6; a++) {
                float *sa = arrs[a]; float sf = scales[a];
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++)
                      for (uint32_t x = 0u; x < w; x++)
                          tu[(size_t)y * w + x] =
                              sf * vs_bilin_f32(sa, sw, sh, 0.5f * x, 0.5f * y);
                });
                memcpy(sa, tu, n * 4u);
            }
        }
        const float *i0l = p0[l], *i1l = p1[l];
        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
          const float half = 0.5f;
          for (uint32_t y = y0; y < y1; y++) {
              const float *rm = i1l + (size_t)(y > 0u ? y - 1u : 0u) * w;
              const float *rcr = i1l + (size_t)y * w;
              const float *rp = i1l + (size_t)(y + 1u < h ? y + 1u : h - 1u) * w;
              float *xr = i1x + (size_t)y * w, *yr = i1y + (size_t)y * w;
              if (use_vdsp && w >= 4u) {
                  xr[0] = 0.5f * (rcr[1] - rcr[0]);
                  vDSP_vsub(rcr, 1, rcr + 2, 1, xr + 1, 1, w - 2u);
                  vDSP_vsmul(xr + 1, 1, &half, xr + 1, 1, w - 2u);
                  xr[w - 1u] = 0.5f * (rcr[w - 1u] - rcr[w - 2u]);
                  vDSP_vsub(rm, 1, rp, 1, yr, 1, w);
                  vDSP_vsmul(yr, 1, &half, yr, 1, w);
              } else {
                  for (uint32_t x = 0u; x < w; x++) {
                      uint32_t xm = x > 0u ? x - 1u : 0u;
                      uint32_t xp = x + 1u < w ? x + 1u : w - 1u;
                      xr[x] = 0.5f * (rcr[xp] - rcr[xm]);
                      yr[x] = 0.5f * (rp[x] - rm[x]);
                  }
              }
          }
        });
        for (uint32_t wp = 0u; wp < d->n_warps; wp++) {
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
              uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
              for (uint32_t y = y0; y < y1; y++) {
                  for (uint32_t x = 0u; x < w; x++) {
                      size_t idx = (size_t)y * w + x;
                      float wx = (float)x + u[idx], wy = (float)y + v[idx];
                      if (wx < 0.0f || wx > (float)(w - 1u) || wy < 0.0f ||
                          wy > (float)(h - 1u)) {
                          gx[idx] = gy[idx] = rc[idx] = g2[idx] = 0.0f;
                      } else {
                          float wv = vs_bilin_f32(i1l, w, h, wx, wy);
                          float xw = vs_bilin_f32(i1x, w, h, wx, wy);
                          float yw = vs_bilin_f32(i1y, w, h, wx, wy);
                          gx[idx] = xw; gy[idx] = yw;
                          rc[idx] = wv - xw * u[idx] - yw * v[idx] - i0l[idx];
                          g2[idx] = xw * xw + yw * yw;
                      }
                  }
              }
            });
            for (uint32_t it = 0u; it < d->n_iters; it++) {
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      for (uint32_t x = 0u; x < w; x++) {
                          size_t idx = (size_t)y * w + x;
                          float r = rc[idx] + gx[idx] * u[idx] + gy[idx] * v[idx];
                          float gg = g2[idx], du = 0.0f, dv = 0.0f;
                          if (r < -lt * gg) { du = lt * gx[idx]; dv = lt * gy[idx]; }
                          else if (r > lt * gg) { du = -lt * gx[idx]; dv = -lt * gy[idx]; }
                          else if (gg > 1e-10f) { float s = -r / gg; du = s * gx[idx]; dv = s * gy[idx]; }
                          float d1 = (x + 1u < w ? p11[idx] : 0.0f) -
                                     (x > 0u ? p11[idx - 1u] : 0.0f) +
                                     (y + 1u < h ? p12[idx] : 0.0f) -
                                     (y > 0u ? p12[idx - w] : 0.0f);
                          float d2 = (x + 1u < w ? p21[idx] : 0.0f) -
                                     (x > 0u ? p21[idx - 1u] : 0.0f) +
                                     (y + 1u < h ? p22[idx] : 0.0f) -
                                     (y > 0u ? p22[idx - w] : 0.0f);
                          u[idx] = (u[idx] + du) + th * d1;
                          v[idx] = (v[idx] + dv) + th * d2;
                      }
                  }
                });
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      const size_t row = (size_t)y * w;
                      if (use_vdsp && w >= 4u) {
                          float *ux = tu + row, *uy = tv + row;
                          vDSP_vsub(u + row, 1, u + row + 1, 1, ux, 1, w - 1u);
                          ux[w - 1u] = 0.0f;
                          if (y + 1u < h) vDSP_vsub(u + row, 1, u + row + w, 1, uy, 1, w);
                          else memset(uy, 0, (size_t)w * 4u);
                          for (uint32_t x = 0u; x < w; x++) {
                              float i1n = 1.0f / (1.0f + taut * sqrtf(ux[x]*ux[x] + uy[x]*uy[x]));
                              p11[row + x] = (p11[row + x] + taut * ux[x]) * i1n;
                              p12[row + x] = (p12[row + x] + taut * uy[x]) * i1n;
                          }
                          vDSP_vsub(v + row, 1, v + row + 1, 1, ux, 1, w - 1u);
                          ux[w - 1u] = 0.0f;
                          if (y + 1u < h) vDSP_vsub(v + row, 1, v + row + w, 1, uy, 1, w);
                          else memset(uy, 0, (size_t)w * 4u);
                          for (uint32_t x = 0u; x < w; x++) {
                              float i2n = 1.0f / (1.0f + taut * sqrtf(ux[x]*ux[x] + uy[x]*uy[x]));
                              p21[row + x] = (p21[row + x] + taut * ux[x]) * i2n;
                              p22[row + x] = (p22[row + x] + taut * uy[x]) * i2n;
                          }
                      } else {
                          for (uint32_t x = 0u; x < w; x++) {
                              size_t idx = row + x;
                              float ux = x + 1u < w ? (u[idx + 1u] - u[idx]) : 0.0f;
                              float uy = y + 1u < h ? (u[idx + w] - u[idx]) : 0.0f;
                              float vx = x + 1u < w ? (v[idx + 1u] - v[idx]) : 0.0f;
                              float vy = y + 1u < h ? (v[idx + w] - v[idx]) : 0.0f;
                              float i1n = 1.0f / (1.0f + taut * sqrtf(ux * ux + uy * uy));
                              float i2n = 1.0f / (1.0f + taut * sqrtf(vx * vx + vy * vy));
                              p11[idx] = (p11[idx] + taut * ux) * i1n;
                              p12[idx] = (p12[idx] + taut * uy) * i1n;
                              p21[idx] = (p21[idx] + taut * vx) * i2n;
                              p22[idx] = (p22[idx] + taut * vy) * i2n;
                          }
                      }
                  }
                });
            }
            if (med) {
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)h * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)h * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++) {
                      uint32_t ym = y > 0u ? y - 1u : 0u;
                      uint32_t yp = y + 1u < h ? y + 1u : h - 1u;
                      for (uint32_t x = 0u; x < w; x++) {
                          uint32_t xm = x > 0u ? x - 1u : 0u;
                          uint32_t xp = x + 1u < w ? x + 1u : w - 1u;
                          float au[9] = {u[(size_t)ym*w+xm], u[(size_t)ym*w+x], u[(size_t)ym*w+xp],
                                         u[(size_t)y*w+xm],  u[(size_t)y*w+x],  u[(size_t)y*w+xp],
                                         u[(size_t)yp*w+xm], u[(size_t)yp*w+x], u[(size_t)yp*w+xp]};
                          float av[9] = {v[(size_t)ym*w+xm], v[(size_t)ym*w+x], v[(size_t)ym*w+xp],
                                         v[(size_t)y*w+xm],  v[(size_t)y*w+x],  v[(size_t)y*w+xp],
                                         v[(size_t)yp*w+xm], v[(size_t)yp*w+x], v[(size_t)yp*w+xp]};
                          tu[(size_t)y * w + x] = vs_med9_f32(au);
                          tv[(size_t)y * w + x] = vs_med9_f32(av);
                      }
                  }
                });
                memcpy(u, tu, n * 4u);
                memcpy(v, tv, n * 4u);
            }
        }
    }
    memcpy(st->b_out0.contents, u, hw * 4u);
    memcpy(st->b_out1.contents, v, hw * 4u);
    return BM_OK;
}

static MPSGraphTensor *mpsg_med9_nhwc(MPSGraph *g, MPSGraphTensor *src,
                                      uint32_t h, uint32_t w)
{
    MPSGraphTensor *pad = [g padTensor:src
                       withPaddingMode:MPSGraphPaddingModeClampToEdge
                           leftPadding:@[ @0, @1, @1, @0 ]
                          rightPadding:@[ @0, @1, @1, @0 ]
                         constantValue:0.0
                                  name:nil];
    MPSGraphTensor *a[9];
    for (int dy = 0; dy < 3; dy++) {
        for (int dx = 0; dx < 3; dx++) {
            MPSGraphTensor *s1 = [g sliceTensor:pad dimension:1 start:dy length:(NSInteger)h name:nil];
            a[dy * 3 + dx] = [g sliceTensor:s1 dimension:2 start:dx length:(NSInteger)w name:nil];
        }
    }
    // Explicit lessThan + select avoids MPSGraph's min/max fusion bug on sliced
    // views while staying 240x faster than sortWithTensor.
#define GSW(i, j) do { \
    MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:a[i] secondaryTensor:a[j] name:nil]; \
    MPSGraphTensor *lo = [g selectWithPredicateTensor:lt truePredicateTensor:a[i] falsePredicateTensor:a[j] name:nil]; \
    MPSGraphTensor *hi = [g selectWithPredicateTensor:lt truePredicateTensor:a[j] falsePredicateTensor:a[i] name:nil]; \
    a[i] = lo; a[j] = hi; \
} while (0)
    GSW(0, 1); GSW(1, 2); GSW(0, 1);
    GSW(3, 4); GSW(4, 5); GSW(3, 4);
    GSW(6, 7); GSW(7, 8); GSW(6, 7);
    GSW(0, 3); GSW(3, 6);
    GSW(5, 8); GSW(2, 5);
    GSW(1, 4); GSW(4, 7); GSW(1, 4);
    GSW(2, 4); GSW(4, 6); GSW(2, 4);
#undef GSW
    return a[4];
}

// Single-CB MPSGraph coarse-to-fine TV-L1 baseline (L1/L0/exL1/exL0 + .ev)
static void build_tvl1_mpsg_cands(vis_vs_state *st,
                                  NSMutableArray<BMVsVisCand *> *cands)
{
    const bm_vision_flow_tvl1_desc *d = &st->tvl1_desc;
    const uint32_t sc = d->n_scales;
    const uint32_t W = d->width, H = d->height;
    const size_t hw = (size_t)W * H;
    uint32_t ws[BM_VISION_MAX_TVL1_SCALES], hs[BM_VISION_MAX_TVL1_SCALES];
    pyr_dims(W, H, sc, ws, hs);

    NSMutableArray<id<MTLBuffer>> *owned = [NSMutableArray new];
    id<MTLBuffer> p0_b[BM_VISION_MAX_TVL1_SCALES], p1_b[BM_VISION_MAX_TVL1_SCALES];
    p0_b[0] = st->b_in0; p1_b[0] = st->b_in1;
    for (uint32_t l = 1u; l < sc; l++) {
        p0_b[l] = new_shared_buf((size_t)ws[l] * hs[l] * 4u);
        p1_b[l] = new_shared_buf((size_t)ws[l] * hs[l] * 4u);
        if (!p0_b[l] || !p1_b[l]) return;
        [owned addObject:p0_b[l]]; [owned addObject:p1_b[l]];
    }
    id<MTLBuffer> b_uv[2] = {new_shared_buf(hw * 2u * 4u), new_shared_buf(hw * 2u * 4u)};
    id<MTLBuffer> b_du[2] = {new_shared_buf(hw * 4u * 4u), new_shared_buf(hw * 4u * 4u)};
    id<MTLBuffer> b_i1g = new_shared_buf(hw * 2u * 4u);
    id<MTLBuffer> b_wrp = new_shared_buf(hw * 4u * 4u);
    if (!b_uv[0] || !b_uv[1] || !b_du[0] || !b_du[1] || !b_i1g || !b_wrp) return;
    [owned addObjectsFromArray:@[ b_uv[0], b_uv[1], b_du[0], b_du[1], b_i1g, b_wrp ]];

    const float lt = d->lambda * d->theta, th = d->theta, taut = d->tau / d->theta;
    const int med = (d->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;

    // Step 0: Pyramid build
    MPSGraph *g_pyr = [MPSGraph new];
    MPSGraphTensor *ti0 = [g_pyr placeholderWithShape:@[ @1, @(H), @(W), @1 ] dataType:MPSDataTypeFloat32 name:@"i0"];
    MPSGraphTensor *ti1 = [g_pyr placeholderWithShape:@[ @1, @(H), @(W), @1 ] dataType:MPSDataTypeFloat32 name:@"i1"];
    MPSGraphTensorData *td_p0[BM_VISION_MAX_TVL1_SCALES], *td_p1[BM_VISION_MAX_TVL1_SCALES];
    for (uint32_t l = 0u; l < sc; l++) {
        td_p0[l] = [[MPSGraphTensorData alloc] initWithMTLBuffer:p0_b[l] shape:@[ @1, @(hs[l]), @(ws[l]), @1 ] dataType:MPSDataTypeFloat32];
        td_p1[l] = [[MPSGraphTensorData alloc] initWithMTLBuffer:p1_b[l] shape:@[ @1, @(hs[l]), @(ws[l]), @1 ] dataType:MPSDataTypeFloat32];
    }
    NSMutableDictionary *pyr_res = [NSMutableDictionary new];
    MPSGraphTensor *c0 = ti0, *c1 = ti1;
    for (uint32_t l = 1u; l < sc; l++) {
        c0 = mpsg_pyr_down_5tap(g_pyr, c0);
        c1 = mpsg_pyr_down_5tap(g_pyr, c1);
        pyr_res[c0] = td_p0[l];
        pyr_res[c1] = td_p1[l];
    }
    NSDictionary *pyr_feeds = @{ti0 : td_p0[0], ti1 : td_p1[0]};

    // Per-level graphs: init/upsample + grad, warp, pd_step[0..1], median[0..1]
    MPSGraph *g_init[BM_VISION_MAX_TVL1_SCALES];
    NSDictionary *f_init[BM_VISION_MAX_TVL1_SCALES], *r_init[BM_VISION_MAX_TVL1_SCALES];
    MPSGraph *g_warp[BM_VISION_MAX_TVL1_SCALES][2];
    NSDictionary *f_warp[BM_VISION_MAX_TVL1_SCALES][2], *r_warp[BM_VISION_MAX_TVL1_SCALES][2];
    MPSGraph *g_pd[BM_VISION_MAX_TVL1_SCALES][2];
    NSDictionary *f_pd[BM_VISION_MAX_TVL1_SCALES][2], *r_pd[BM_VISION_MAX_TVL1_SCALES][2];
    MPSGraph *g_med[BM_VISION_MAX_TVL1_SCALES][2];
    NSDictionary *f_med[BM_VISION_MAX_TVL1_SCALES][2], *r_med[BM_VISION_MAX_TVL1_SCALES][2];

    // Track exact ping-pong slot at every scale boundary
    int slot_sim = 0;
    int init_in_slot[BM_VISION_MAX_TVL1_SCALES] = {0};
    for (int l = (int)sc - 1; l >= 0; l--) {
        const uint32_t wl = ws[l], hl = hs[l];
        init_in_slot[l] = slot_sim;
        const int s_after_init = (l == (int)sc - 1) ? 0 : (1 - slot_sim);
        MPSGraphTensorData *td_uv[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_uv[0] shape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_uv[1] shape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_du[2] = {
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_du[0] shape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:b_du[1] shape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32]};
        MPSGraphTensorData *td_i1g = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_i1g shape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_wrp = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_wrp shape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32];

        // Init/Upsample + Grad graph
        MPSGraph *gi = [MPSGraph new];
        MPSGraphTensor *ti1l = [gi placeholderWithShape:@[ @1, @(hl), @(wl), @1 ] dataType:MPSDataTypeFloat32 name:@"i1"];
        MPSGraphTensor *p1_pad = [gi padTensor:ti1l withPaddingMode:MPSGraphPaddingModeClampToEdge
            leftPadding:@[@0, @1, @1, @0] rightPadding:@[@0, @1, @1, @0] constantValue:0.0 name:nil];
        MPSGraphTensor *gx_c = [gi multiplicationWithPrimaryTensor:mpsg_c32(gi, 0.5f)
            secondaryTensor:[gi subtractionWithPrimaryTensor:[gi sliceTensor:[gi sliceTensor:p1_pad dimension:1 start:1 length:(NSInteger)hl name:nil] dimension:2 start:2 length:(NSInteger)wl name:nil]
                                             secondaryTensor:[gi sliceTensor:[gi sliceTensor:p1_pad dimension:1 start:1 length:(NSInteger)hl name:nil] dimension:2 start:0 length:(NSInteger)wl name:nil] name:nil] name:nil];
        MPSGraphTensor *gy_c = [gi multiplicationWithPrimaryTensor:mpsg_c32(gi, 0.5f)
            secondaryTensor:[gi subtractionWithPrimaryTensor:[gi sliceTensor:[gi sliceTensor:p1_pad dimension:1 start:2 length:(NSInteger)hl name:nil] dimension:2 start:1 length:(NSInteger)wl name:nil]
                                             secondaryTensor:[gi sliceTensor:[gi sliceTensor:p1_pad dimension:1 start:0 length:(NSInteger)hl name:nil] dimension:2 start:1 length:(NSInteger)wl name:nil] name:nil] name:nil];
        MPSGraphTensor *i1g_t = [gi concatTensors:@[ gx_c, gy_c ] dimension:3 name:nil];

        if (l == (int)sc - 1) {
            MPSGraphTensor *z1 = [gi multiplicationWithPrimaryTensor:ti1l secondaryTensor:mpsg_c32(gi, 0.0f) name:nil];
            MPSGraphTensor *uv0 = [gi concatTensors:@[ z1, z1 ] dimension:3 name:nil];
            MPSGraphTensor *du0 = [gi concatTensors:@[ z1, z1, z1, z1 ] dimension:3 name:nil];
            g_init[l] = gi;
            f_init[l] = @{ti1l : td_p1[l]};
            r_init[l] = @{i1g_t : td_i1g, uv0 : td_uv[0], du0 : td_du[0]};
        } else {
            const uint32_t sw = ws[l + 1], sh = hs[l + 1];
            MPSGraphTensor *tuv_s = [gi placeholderWithShape:@[ @1, @(sh), @(sw), @2 ] dataType:MPSDataTypeFloat32 name:@"uv_s"];
            MPSGraphTensor *tdu_s = [gi placeholderWithShape:@[ @1, @(sh), @(sw), @4 ] dataType:MPSDataTypeFloat32 name:@"du_s"];
            MPSGraphTensor *cx = [gi multiplicationWithPrimaryTensor:mpsg_c32(gi, 0.5f)
                secondaryTensor:[gi castTensor:[gi coordinateAlongAxis:2 withShape:@[ @1, @(hl), @(wl), @1 ] name:nil] toType:MPSDataTypeFloat32 name:nil] name:nil];
            MPSGraphTensor *cy = [gi multiplicationWithPrimaryTensor:mpsg_c32(gi, 0.5f)
                secondaryTensor:[gi castTensor:[gi coordinateAlongAxis:1 withShape:@[ @1, @(hl), @(wl), @1 ] name:nil] toType:MPSDataTypeFloat32 name:nil] name:nil];
            MPSGraphTensor *coord = [gi concatTensors:@[ cx, cy ] dimension:3 name:nil];
            MPSGraphTensor *uv_u = [gi multiplicationWithPrimaryTensor:mpsg_c32(gi, 2.0f)
                secondaryTensor:[gi sampleGridWithSourceTensor:tuv_s coordinateTensor:coord layout:MPSGraphTensorNamedDataLayoutNHWC
                    normalizeCoordinates:NO relativeCoordinates:NO alignCorners:YES paddingMode:MPSGraphPaddingModeClampToEdge
                    samplingMode:MPSGraphResizeBilinear constantValue:0.0 name:nil] name:nil];
            MPSGraphTensor *du_u = [gi sampleGridWithSourceTensor:tdu_s coordinateTensor:coord layout:MPSGraphTensorNamedDataLayoutNHWC
                normalizeCoordinates:NO relativeCoordinates:NO alignCorners:YES paddingMode:MPSGraphPaddingModeClampToEdge
                samplingMode:MPSGraphResizeBilinear constantValue:0.0 name:nil];
            MPSGraphTensorData *td_uv_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_uv[slot_sim] shape:@[ @1, @(sh), @(sw), @2 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_du_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_du[slot_sim] shape:@[ @1, @(sh), @(sw), @4 ] dataType:MPSDataTypeFloat32];
            g_init[l] = gi;
            f_init[l] = @{ti1l : td_p1[l], tuv_s : td_uv_s, tdu_s : td_du_s};
            r_init[l] = @{i1g_t : td_i1g, uv_u : td_uv[s_after_init], du_u : td_du[s_after_init]};
        }

        // Warp, PD-step, Median for both parities (par = 0, 1)
        for (int par = 0; par < 2; par++) {
            // Warp
            MPSGraph *gw = [MPSGraph new];
            MPSGraphTensor *wi0 = [gw placeholderWithShape:@[ @1, @(hl), @(wl), @1 ] dataType:MPSDataTypeFloat32 name:@"i0"];
            MPSGraphTensor *wi1 = [gw placeholderWithShape:@[ @1, @(hl), @(wl), @1 ] dataType:MPSDataTypeFloat32 name:@"i1"];
            MPSGraphTensor *wi1g = [gw placeholderWithShape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32 name:@"i1g"];
            MPSGraphTensor *wuv = [gw placeholderWithShape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32 name:@"uv"];
            MPSGraphTensor *gx0 = [gw castTensor:[gw coordinateAlongAxis:2 withShape:@[ @1, @(hl), @(wl), @1 ] name:nil] toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *gy0 = [gw castTensor:[gw coordinateAlongAxis:1 withShape:@[ @1, @(hl), @(wl), @1 ] name:nil] toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *coord = [gw additionWithPrimaryTensor:[gw concatTensors:@[ gx0, gy0 ] dimension:3 name:nil] secondaryTensor:wuv name:nil];
            MPSGraphTensor *cx = [gw sliceTensor:coord dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *cy = [gw sliceTensor:coord dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *ib = [gw logicalANDWithPrimaryTensor:
                [gw logicalANDWithPrimaryTensor:[gw greaterThanOrEqualToWithPrimaryTensor:cx secondaryTensor:mpsg_c32(gw, 0.0f) name:nil]
                                secondaryTensor:[gw lessThanOrEqualToWithPrimaryTensor:cx secondaryTensor:mpsg_c32(gw, (float)(wl - 1u)) name:nil] name:nil]
                                                 secondaryTensor:
                [gw logicalANDWithPrimaryTensor:[gw greaterThanOrEqualToWithPrimaryTensor:cy secondaryTensor:mpsg_c32(gw, 0.0f) name:nil]
                                secondaryTensor:[gw lessThanOrEqualToWithPrimaryTensor:cy secondaryTensor:mpsg_c32(gw, (float)(hl - 1u)) name:nil] name:nil] name:nil];
            MPSGraphTensor *ibf = [gw castTensor:ib toType:MPSDataTypeFloat32 name:nil];
            MPSGraphTensor *i1w = [gw sampleGridWithSourceTensor:wi1 coordinateTensor:coord layout:MPSGraphTensorNamedDataLayoutNHWC
                normalizeCoordinates:NO relativeCoordinates:NO alignCorners:YES paddingMode:MPSGraphPaddingModeClampToEdge
                samplingMode:MPSGraphResizeBilinear constantValue:0.0 name:nil];
            MPSGraphTensor *gw2 = [gw sampleGridWithSourceTensor:wi1g coordinateTensor:coord layout:MPSGraphTensorNamedDataLayoutNHWC
                normalizeCoordinates:NO relativeCoordinates:NO alignCorners:YES paddingMode:MPSGraphPaddingModeClampToEdge
                samplingMode:MPSGraphResizeBilinear constantValue:0.0 name:nil];
            MPSGraphTensor *gwx = [gw sliceTensor:gw2 dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *gwy = [gw sliceTensor:gw2 dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *u0 = [gw sliceTensor:wuv dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *v0 = [gw sliceTensor:wuv dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *rc_t = [gw subtractionWithPrimaryTensor:[gw subtractionWithPrimaryTensor:[gw subtractionWithPrimaryTensor:i1w
                secondaryTensor:[gw multiplicationWithPrimaryTensor:gwx secondaryTensor:u0 name:nil] name:nil]
                secondaryTensor:[gw multiplicationWithPrimaryTensor:gwy secondaryTensor:v0 name:nil] name:nil]
                secondaryTensor:wi0 name:nil];
            MPSGraphTensor *g2_t = [gw additionWithPrimaryTensor:[gw squareWithTensor:gwx name:nil] secondaryTensor:[gw squareWithTensor:gwy name:nil] name:nil];
            MPSGraphTensor *wrp_o = [gw multiplicationWithPrimaryTensor:ibf
                secondaryTensor:[gw concatTensors:@[ gwx, gwy, rc_t, g2_t ] dimension:3 name:nil] name:nil];
            g_warp[l][par] = gw;
            f_warp[l][par] = @{wi0 : td_p0[l], wi1 : td_p1[l], wi1g : td_i1g, wuv : td_uv[par]};
            r_warp[l][par] = @{wrp_o : td_wrp};

            // Primal-Dual 1-step (reads slot par, writes slot 1-par)
            MPSGraph *gp = [MPSGraph new];
            MPSGraphTensor *puv = [gp placeholderWithShape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32 name:@"uv"];
            MPSGraphTensor *pdu = [gp placeholderWithShape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32 name:@"du"];
            MPSGraphTensor *pwr = [gp placeholderWithShape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32 name:@"wr"];
            MPSGraphTensor *pu = [gp sliceTensor:puv dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *pv = [gp sliceTensor:puv dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *wgx = [gp sliceTensor:pwr dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *wgy = [gp sliceTensor:pwr dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *wrc = [gp sliceTensor:pwr dimension:3 start:2 length:1 name:nil];
            MPSGraphTensor *wg2 = [gp sliceTensor:pwr dimension:3 start:3 length:1 name:nil];
            MPSGraphTensor *rho = [gp additionWithPrimaryTensor:wrc
                secondaryTensor:[gp additionWithPrimaryTensor:[gp multiplicationWithPrimaryTensor:wgx secondaryTensor:pu name:nil]
                                              secondaryTensor:[gp multiplicationWithPrimaryTensor:wgy secondaryTensor:pv name:nil] name:nil] name:nil];
            MPSGraphTensor *thr = [gp multiplicationWithPrimaryTensor:mpsg_c32(gp, lt) secondaryTensor:wg2 name:nil];
            MPSGraphTensor *m_lo = [gp lessThanWithPrimaryTensor:rho secondaryTensor:[gp negativeWithTensor:thr name:nil] name:nil];
            MPSGraphTensor *m_hi = [gp greaterThanWithPrimaryTensor:rho secondaryTensor:thr name:nil];
            MPSGraphTensor *m_g2 = [gp greaterThanWithPrimaryTensor:wg2 secondaryTensor:mpsg_c32(gp, 1e-10f) name:nil];
            MPSGraphTensor *sg2 = [gp selectWithPredicateTensor:m_g2 truePredicateTensor:wg2 falsePredicateTensor:mpsg_c32(gp, 1.0f) name:nil];
            MPSGraphTensor *s_mid = [gp selectWithPredicateTensor:m_g2
                truePredicateTensor:[gp divisionWithPrimaryTensor:[gp negativeWithTensor:rho name:nil] secondaryTensor:sg2 name:nil]
                falsePredicateTensor:mpsg_c32(gp, 0.0f) name:nil];
            MPSGraphTensor *scl = [gp selectWithPredicateTensor:m_lo truePredicateTensor:mpsg_c32(gp, lt)
                falsePredicateTensor:[gp selectWithPredicateTensor:m_hi truePredicateTensor:mpsg_c32(gp, -lt) falsePredicateTensor:s_mid name:nil] name:nil];
            MPSGraphTensor *v1 = [gp additionWithPrimaryTensor:pu secondaryTensor:[gp multiplicationWithPrimaryTensor:scl secondaryTensor:wgx name:nil] name:nil];
            MPSGraphTensor *v2 = [gp additionWithPrimaryTensor:pv secondaryTensor:[gp multiplicationWithPrimaryTensor:scl secondaryTensor:wgy name:nil] name:nil];

            // Backward divergence of dual (p11, p12, p21, p22) with zero boundary
            MPSGraphTensor *p11 = [gp sliceTensor:pdu dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *p12 = [gp sliceTensor:pdu dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *p21 = [gp sliceTensor:pdu dimension:3 start:2 length:1 name:nil];
            MPSGraphTensor *p22 = [gp sliceTensor:pdu dimension:3 start:3 length:1 name:nil];
            MPSGraphTensor *px_pair = [gp concatTensors:@[ p11, p21 ] dimension:3 name:nil];
            MPSGraphTensor *py_pair = [gp concatTensors:@[ p12, p22 ] dimension:3 name:nil];
            // Right-zeroed px_r: zero at x = wl - 1; left-shifted px_l: zero at x = 0
            MPSGraphTensor *px_r = [gp padTensor:[gp sliceTensor:px_pair dimension:2 start:0 length:(NSInteger)(wl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0,@0,@0,@0] rightPadding:@[@0,@0,@1,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *px_l = [gp padTensor:[gp sliceTensor:px_pair dimension:2 start:0 length:(NSInteger)(wl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0,@0,@1,@0] rightPadding:@[@0,@0,@0,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *py_d = [gp padTensor:[gp sliceTensor:py_pair dimension:1 start:0 length:(NSInteger)(hl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0,@0,@0,@0] rightPadding:@[@0,@1,@0,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *py_u = [gp padTensor:[gp sliceTensor:py_pair dimension:1 start:0 length:(NSInteger)(hl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0,@1,@0,@0] rightPadding:@[@0,@0,@0,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *div_uv = [gp additionWithPrimaryTensor:[gp subtractionWithPrimaryTensor:px_r secondaryTensor:px_l name:nil]
                                                   secondaryTensor:[gp subtractionWithPrimaryTensor:py_d secondaryTensor:py_u name:nil] name:nil];
            MPSGraphTensor *uv_new = [gp additionWithPrimaryTensor:[gp concatTensors:@[ v1, v2 ] dimension:3 name:nil]
                secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, th) secondaryTensor:div_uv name:nil] name:nil];

            // Forward gradient of uv_new + Chambolle dual projection
            MPSGraphTensor *uv_rx = [gp padTensor:[gp sliceTensor:uv_new dimension:2 start:1 length:(NSInteger)(wl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeClampToEdge leftPadding:@[@0,@0,@0,@0] rightPadding:@[@0,@0,@1,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *uv_dy = [gp padTensor:[gp sliceTensor:uv_new dimension:1 start:1 length:(NSInteger)(hl - 1u) name:nil]
                withPaddingMode:MPSGraphPaddingModeClampToEdge leftPadding:@[@0,@0,@0,@0] rightPadding:@[@0,@1,@0,@0] constantValue:0.0 name:nil];
            MPSGraphTensor *fx = [gp subtractionWithPrimaryTensor:uv_rx secondaryTensor:uv_new name:nil]; // [1,H,W,2]
            MPSGraphTensor *fy = [gp subtractionWithPrimaryTensor:uv_dy secondaryTensor:uv_new name:nil]; // [1,H,W,2]
            MPSGraphTensor *gn = [gp squareRootWithTensor:[gp additionWithPrimaryTensor:[gp squareWithTensor:fx name:nil]
                                                                        secondaryTensor:[gp squareWithTensor:fy name:nil] name:nil] name:nil]; // [1,H,W,2]
            MPSGraphTensor *inv_g = [gp divisionWithPrimaryTensor:mpsg_c32(gp, 1.0f)
                secondaryTensor:[gp additionWithPrimaryTensor:mpsg_c32(gp, 1.0f)
                    secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, taut) secondaryTensor:gn name:nil] name:nil] name:nil];
            MPSGraphTensor *inv1 = [gp sliceTensor:inv_g dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *inv2 = [gp sliceTensor:inv_g dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *ux_f = [gp sliceTensor:fx dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *vx_f = [gp sliceTensor:fx dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *uy_f = [gp sliceTensor:fy dimension:3 start:0 length:1 name:nil];
            MPSGraphTensor *vy_f = [gp sliceTensor:fy dimension:3 start:1 length:1 name:nil];
            MPSGraphTensor *np11 = [gp multiplicationWithPrimaryTensor:[gp additionWithPrimaryTensor:p11 secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, taut) secondaryTensor:ux_f name:nil] name:nil] secondaryTensor:inv1 name:nil];
            MPSGraphTensor *np12 = [gp multiplicationWithPrimaryTensor:[gp additionWithPrimaryTensor:p12 secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, taut) secondaryTensor:uy_f name:nil] name:nil] secondaryTensor:inv1 name:nil];
            MPSGraphTensor *np21 = [gp multiplicationWithPrimaryTensor:[gp additionWithPrimaryTensor:p21 secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, taut) secondaryTensor:vx_f name:nil] name:nil] secondaryTensor:inv2 name:nil];
            MPSGraphTensor *np22 = [gp multiplicationWithPrimaryTensor:[gp additionWithPrimaryTensor:p22 secondaryTensor:[gp multiplicationWithPrimaryTensor:mpsg_c32(gp, taut) secondaryTensor:vy_f name:nil] name:nil] secondaryTensor:inv2 name:nil];
            MPSGraphTensor *du_new = [gp concatTensors:@[ np11, np12, np21, np22 ] dimension:3 name:nil];

            g_pd[l][par] = gp;
            f_pd[l][par] = @{puv : td_uv[par], pdu : td_du[par], pwr : td_wrp};
            r_pd[l][par] = @{uv_new : td_uv[1 - par], du_new : td_du[1 - par]};

            // Median filter graph (reads slot par, writes slot 1-par; passes dual straight through)
            if (med) {
                MPSGraph *gm = [MPSGraph new];
                MPSGraphTensor *muv = [gm placeholderWithShape:@[ @1, @(hl), @(wl), @2 ] dataType:MPSDataTypeFloat32 name:@"uv"];
                MPSGraphTensor *mdu = [gm placeholderWithShape:@[ @1, @(hl), @(wl), @4 ] dataType:MPSDataTypeFloat32 name:@"du"];
                MPSGraphTensor *muv_o = mpsg_med9_nhwc(gm, muv, hl, wl);
                MPSGraphTensor *mdu_o = [gm additionWithPrimaryTensor:mdu secondaryTensor:mpsg_c32(gm, 0.0f) name:nil];
                g_med[l][par] = gm;
                f_med[l][par] = @{muv : td_uv[par], mdu : td_du[par]};
                r_med[l][par] = @{muv_o : td_uv[1 - par], mdu_o : td_du[1 - par]};
            }
        }
        slot_sim = s_after_init;
        for (uint32_t wp = 0u; wp < d->n_warps; wp++) {
            slot_sim = (slot_sim + (int)(d->n_iters & 1u)) & 1;
            if (med) slot_sim = 1 - slot_sim;
        }
    }

    // Final unpack graph: [1, H, W, 2] -> u[H*W], v[H*W]
    MPSGraph *g_unp = [MPSGraph new];
    MPSGraphTensor *fuv = [g_unp placeholderWithShape:@[ @1, @(H), @(W), @2 ] dataType:MPSDataTypeFloat32 name:@"uv"];
    MPSGraphTensor *fu = [g_unp reshapeTensor:[g_unp sliceTensor:fuv dimension:3 start:0 length:1 name:nil] withShape:@[ @(hw) ] name:nil];
    MPSGraphTensor *fv = [g_unp reshapeTensor:[g_unp sliceTensor:fuv dimension:3 start:1 length:1 name:nil] withShape:@[ @(hw) ] name:nil];
    MPSGraphTensorData *td_uv_fin = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_uv[slot_sim] shape:@[ @1, @(H), @(W), @2 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[ @(hw) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_vo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:@[ @(hw) ] dataType:MPSDataTypeFloat32];
    NSDictionary *f_unp = @{fuv : td_uv_fin};
    NSDictionary *r_unp = @{fu : td_uo, fv : td_vo};

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSMutableArray<BMVsVisStep *> *steps = [NSMutableArray new];
            if (sc > 1u) {
                BMVsVisStep *sp = compile_mpsg_step(g_pyr, pyr_feeds, pyr_res, opts[oi], ex);
                if (!sp) continue;
                [steps addObject:sp];
            }
            int ok_all = 1;
            int slot = 0;
            for (int l = (int)sc - 1; l >= 0 && ok_all; l--) {
                BMVsVisStep *si = compile_mpsg_step(g_init[l], f_init[l], r_init[l], opts[oi], ex);
                BMVsVisStep *sw0 = compile_mpsg_step(g_warp[l][0], f_warp[l][0], r_warp[l][0], opts[oi], ex);
                BMVsVisStep *sw1 = compile_mpsg_step(g_warp[l][1], f_warp[l][1], r_warp[l][1], opts[oi], ex);
                BMVsVisStep *sp0 = compile_mpsg_step(g_pd[l][0], f_pd[l][0], r_pd[l][0], opts[oi], ex);
                BMVsVisStep *sp1 = compile_mpsg_step(g_pd[l][1], f_pd[l][1], r_pd[l][1], opts[oi], ex);
                BMVsVisStep *sm0 = med ? compile_mpsg_step(g_med[l][0], f_med[l][0], r_med[l][0], opts[oi], ex) : nil;
                BMVsVisStep *sm1 = med ? compile_mpsg_step(g_med[l][1], f_med[l][1], r_med[l][1], opts[oi], ex) : nil;
                if (!si || !sw0 || !sw1 || !sp0 || !sp1 || (med && (!sm0 || !sm1))) { ok_all = 0; break; }
                [steps addObject:si];
                slot = (l == (int)sc - 1) ? 0 : (1 - init_in_slot[l]);
                for (uint32_t wp = 0u; wp < d->n_warps; wp++) {
                    [steps addObject:(slot == 0 ? sw0 : sw1)];
                    for (uint32_t it = 0u; it < d->n_iters; it++) {
                        [steps addObject:(slot == 0 ? sp0 : sp1)];
                        slot = 1 - slot;
                    }
                    if (med) {
                        [steps addObject:(slot == 0 ? sm0 : sm1)];
                        slot = 1 - slot;
                    }
                }
            }
            if (!ok_all) continue;
            BMVsVisStep *su = compile_mpsg_step(g_unp, f_unp, r_unp, opts[oi], ex);
            if (!su) continue;
            [steps addObject:su];

            BMVsVisCand *cand = [BMVsVisCand new];
            cand.name = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            cand.kind = VIS_CAND_MPSG;
            cand.useExec = ex;
            cand.optLevel = opts[oi];
            cand.steps = steps;
            cand.ownedBufs = owned;
            [cands addObject:cand];
        }
    }
}

// ---------------------------------------------------------------------------
// Case 3 & 4: gpu.vision.stereo_sgm.f32 & vision.hetero.stereo_sgm.f32
//   1. gcd.10c: Zero-malloc 10-core GCD Census + 8-path SGM + WTA + LR
//   2. mpsg.*:  MPSGraph GPU Census + Cost Volume + WTA (L1/L0/exL1/exL0 + .ev)
//               + 10-core GCD 8-path scanline aggregation
// ---------------------------------------------------------------------------

static void run_sgm_paths_gcd10(const uint64_t *cl, const uint64_t *cr,
                                uint16_t *S, uint16_t *line_sc, uint32_t W,
                                uint32_t H, uint32_t D, uint32_t num_paths,
                                uint16_t p1, uint16_t p2, uint16_t max_b,
                                dispatch_queue_t q)
{
    static const int dirs[8][2] = {{0, 1},  {0, -1}, {1, 0},  {-1, 0},
                                   {1, 1},  {-1, -1}, {1, -1}, {-1, 1}};
    for (uint32_t pi = 0u; pi < num_paths; pi++) {
        const int dy = dirs[pi][0], dx = dirs[pi][1];
        const uint32_t n_lines = (dy == 0) ? H : ((dx == 0) ? W : (W + H - 1u));
        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t l0 = (uint32_t)(((uint64_t)n_lines * t) / VIS_VS_GCD_PARTS);
          uint32_t l1 = (uint32_t)(((uint64_t)n_lines * (t + 1u)) / VIS_VS_GCD_PARTS);
          uint16_t *prev = line_sc + t * (size_t)(2u * D);
          uint16_t *cur = prev + D;
          for (uint32_t li = l0; li < l1; li++) {
              int y = 0, x = 0;
              if (dy == 0 && dx == 1)       { y = (int)li; x = 0; }
              else if (dy == 0 && dx == -1) { y = (int)li; x = (int)W - 1; }
              else if (dy == 1 && dx == 0)  { y = 0; x = (int)li; }
              else if (dy == -1 && dx == 0) { y = (int)H - 1; x = (int)li; }
              else if (dy == 1 && dx == 1)  { if (li < W) { y = 0; x = (int)li; } else { y = (int)(li - W + 1u); x = 0; } }
              else if (dy == -1 && dx == -1){ if (li < W) { y = (int)H - 1; x = (int)li; } else { y = (int)(H - 1u - (li - W + 1u)); x = (int)W - 1; } }
              else if (dy == 1 && dx == -1) { if (li < W) { y = 0; x = (int)li; } else { y = (int)(li - W + 1u); x = (int)W - 1; } }
              else                          { if (li < W) { y = (int)H - 1; x = (int)li; } else { y = (int)(H - 1u - (li - W + 1u)); x = 0; } }
              int first = 1;
              uint16_t prev_min = 0u;
              while (y >= 0 && y < (int)H && x >= 0 && x < (int)W) {
                  const size_t px = (size_t)y * W + (size_t)x;
                  const uint64_t lv_c = cl[px];
                  const uint64_t *cr_r = cr + (size_t)y * W;
                  uint16_t *sd = S + px * (size_t)D;
                  uint16_t cmin = 0xFFFFu;
                  if (first) {
                      for (uint32_t dd = 0u; dd < D; dd++) {
                          uint16_t mc = (dd <= (uint32_t)x)
                                            ? (uint16_t)__builtin_popcountll(
                                                  lv_c ^ cr_r[(uint32_t)x - dd])
                                            : max_b;
                          cur[dd] = mc;
                          sd[dd] = (uint16_t)(sd[dd] + mc);
                          if (mc < cmin) cmin = mc;
                      }
                      first = 0;
                  } else {
                      const uint32_t p2_b = (uint32_t)prev_min + p2;
                      for (uint32_t dd = 0u; dd < D; dd++) {
                          uint16_t mc = (dd <= (uint32_t)x)
                                            ? (uint16_t)__builtin_popcountll(
                                                  lv_c ^ cr_r[(uint32_t)x - dd])
                                            : max_b;
                          uint32_t m = prev[dd];
                          if (dd > 0u) { uint32_t c0 = (uint32_t)prev[dd - 1u] + p1; if (c0 < m) m = c0; }
                          if (dd + 1u < D) { uint32_t c1 = (uint32_t)prev[dd + 1u] + p1; if (c1 < m) m = c1; }
                          if (p2_b < m) m = p2_b;
                          uint16_t lv = (uint16_t)((uint32_t)mc + m - prev_min);
                          cur[dd] = lv;
                          sd[dd] = (uint16_t)(sd[dd] + lv);
                          if (lv < cmin) cmin = lv;
                      }
                  }
                  prev_min = cmin;
                  uint16_t *sw = prev; prev = cur; cur = sw;
                  y += dy; x += dx;
              }
          }
        });
    }
}

static void run_sgm_wta_gcd10(const uint16_t *S, uint16_t *dr_wta, float *dout,
                              uint32_t W, uint32_t H, uint32_t D, int subp,
                              int lr_chk, float uniq, uint32_t lr_md,
                              dispatch_queue_t q)
{
    if (lr_chk) {
        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              for (uint32_t xr = 0u; xr < W; xr++) {
                  uint32_t bd = 0u, bc = 0xFFFFFFFFu;
                  uint32_t dmax = (W - 1u - xr) < (D - 1u) ? (W - 1u - xr) : (D - 1u);
                  for (uint32_t dd = 0u; dd <= dmax; dd++) {
                      uint32_t c = S[((size_t)y * W + (xr + dd)) * (size_t)D + dd];
                      if (c < bc) { bc = c; bd = dd; }
                  }
                  dr_wta[(size_t)y * W + xr] = (uint16_t)bd;
              }
          }
        });
    }
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          for (uint32_t x = 0u; x < W; x++) {
              const uint16_t *sd = S + ((size_t)y * W + x) * (size_t)D;
              uint32_t bd = 0u, bc = 0xFFFFFFFFu;
              for (uint32_t dd = 0u; dd < D; dd++) {
                  if (sd[dd] < bc) { bc = sd[dd]; bd = dd; }
              }
              int valid = 1;
              if (uniq > 0.0f && D > 2u) {
                  uint32_t c2 = 0xFFFFFFFFu;
                  for (uint32_t dd = 0u; dd < D; dd++) {
                      if (dd + 1u >= bd && bd + 1u >= dd) continue;
                      if (sd[dd] < c2) c2 = sd[dd];
                  }
                  if (c2 < 0xFFFFFFFFu &&
                      (float)c2 < (float)bc + (float)bc * uniq)
                      valid = 0;
              }
              if (valid && lr_chk) {
                  if (bd > x) valid = 0;
                  else {
                      uint32_t rd = dr_wta[(size_t)y * W + (x - bd)];
                      uint32_t diff = bd >= rd ? (bd - rd) : (rd - bd);
                      if (diff > lr_md) valid = 0;
                  }
              }
              if (!valid) {
                  dout[(size_t)y * W + x] = BM_VISION_DISP_INVALID;
              } else {
                  float dv = (float)bd;
                  if (subp && bd > 0u && bd + 1u < D) {
                      float cm = (float)sd[bd - 1u], c0 = (float)sd[bd],
                            cp = (float)sd[bd + 1u];
                      float den = 2.0f * (cm - 2.0f * c0 + cp);
                      if (den > 1e-6f) {
                          float dl = (cm - cp) / den;
                          if (dl < -0.5f) dl = -0.5f;
                          if (dl > 0.5f) dl = 0.5f;
                          dv += dl;
                      }
                  }
                  dout[(size_t)y * W + x] = dv;
              }
          }
      }
    });
}

static bm_status run_sgm_gcd10(vis_vs_state *st)
{
    const bm_vision_stereo_sgm_desc *d = &st->sgm_desc;
    const uint32_t B = d->batch, H = d->height, W = d->width, D = d->num_disparities;
    const size_t hw = (size_t)H * W;
    const int is7x9 = (d->census == BM_VISION_CENSUS_7X9);
    const int ry = is7x9 ? 3 : 2, rx = is7x9 ? 4 : 2;
    const uint16_t max_b = is7x9 ? 62u : 24u;
    const uint16_t p1 = (uint16_t)d->p1, p2 = (uint16_t)d->p2;
    const int subp = (d->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u;
    const int lr_chk = (d->flags & BM_VISION_SGM_LR_CHECK) != 0u;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    uint64_t *cl = st->u64_0, *cr = st->u64_1;
    uint16_t *S = st->u16_0;
    uint16_t *dr_wta = st->u16_1;
    uint16_t *line_sc = dr_wta + hw;

    for (uint32_t b = 0u; b < B; b++) {
        const float *il = (const float *)st->b_in0.contents + (size_t)b * hw;
        const float *ir = (const float *)st->b_in1.contents + (size_t)b * hw;
        float *dout = (float *)st->b_out0.contents + (size_t)b * hw;
        memset(S, 0, hw * (size_t)D * sizeof(uint16_t));

        dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
          uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              for (uint32_t x = 0u; x < W; x++) {
                  float cvl = il[(size_t)y * W + x], cvr = ir[(size_t)y * W + x];
                  uint64_t bl = 0ull, br = 0ull;
                  uint32_t bit = 0u;
                  for (int dy = -ry; dy <= ry; dy++) {
                      uint32_t yy = clamp_idx((int32_t)y + dy, H);
                      for (int dx = -rx; dx <= rx; dx++) {
                          if (dy == 0 && dx == 0) continue;
                          uint32_t xx = clamp_idx((int32_t)x + dx, W);
                          if (il[(size_t)yy * W + xx] < cvl) bl |= (1ull << bit);
                          if (ir[(size_t)yy * W + xx] < cvr) br |= (1ull << bit);
                          bit++;
                      }
                  }
                  cl[(size_t)y * W + x] = bl;
                  cr[(size_t)y * W + x] = br;
              }
          }
        });

        run_sgm_paths_gcd10(cl, cr, S, line_sc, W, H, D, d->num_paths, p1, p2,
                            max_b, q);
        run_sgm_wta_gcd10(S, dr_wta, dout, W, H, D, subp, lr_chk,
                          d->uniqueness_ratio, d->lr_max_diff, q);
    }
    return BM_OK;
}

// MPSGraph GPU 5x5 Census + 10-core GCD 8-path SGM + WTA (L1/L0/exL1/exL0 + .ev)
static void build_sgm_mpsg_cands(vis_vs_state *st,
                                 NSMutableArray<BMVsVisCand *> *cands)
{
    const bm_vision_stereo_sgm_desc *d = &st->sgm_desc;
    if (d->census != BM_VISION_CENSUS_5X5) return;
    const uint32_t B = d->batch, H = d->height, W = d->width;
    const size_t hw = (size_t)H * W;
    // GPU MPSGraph computes exact 24-bit Census masks for all B frames in 1 CB!
    id<MTLBuffer> b_cl = new_shared_buf((size_t)B * hw * 4u);
    id<MTLBuffer> b_cr = new_shared_buf((size_t)B * hw * 4u);
    if (!b_cl || !b_cr) return;
    NSArray<id<MTLBuffer>> *owned = @[ b_cl, b_cr ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *til = [g placeholderWithShape:@[ @(B), @(H), @(W), @1 ]
                                         dataType:MPSDataTypeFloat32 name:@"il"];
    MPSGraphTensor *tir = [g placeholderWithShape:@[ @(B), @(H), @(W), @1 ]
                                         dataType:MPSDataTypeFloat32 name:@"ir"];
    MPSGraphTensor *(^census5x5)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *img) {
        MPSGraphTensor *pad = [g padTensor:img
                           withPaddingMode:MPSGraphPaddingModeClampToEdge
                               leftPadding:@[ @0, @2, @2, @0 ]
                              rightPadding:@[ @0, @2, @2, @0 ]
                             constantValue:0.0 name:nil];
        MPSGraphTensor *acc = [g constantWithScalar:0 shape:@[ @(B), @(H), @(W), @1 ]
                                           dataType:MPSDataTypeUInt32];
        uint32_t bit = 0u;
        for (int dy = 0; dy < 5; dy++) {
            for (int dx = 0; dx < 5; dx++) {
                if (dy == 2 && dx == 2) continue;
                MPSGraphTensor *nbr = [g sliceTensor:[g sliceTensor:pad dimension:1 start:dy length:(NSInteger)H name:nil]
                                           dimension:2 start:dx length:(NSInteger)W name:nil];
                MPSGraphTensor *lt = [g castTensor:[g lessThanWithPrimaryTensor:nbr secondaryTensor:img name:nil]
                                            toType:MPSDataTypeUInt32 name:nil];
                MPSGraphTensor *sh = [g multiplicationWithPrimaryTensor:lt
                    secondaryTensor:[g constantWithScalar:(double)(1u << bit) dataType:MPSDataTypeUInt32] name:nil];
                acc = [g additionWithPrimaryTensor:acc secondaryTensor:sh name:nil];
                bit++;
            }
        }
        return [g reshapeTensor:acc withShape:@[ @(B), @(H), @(W) ] name:nil];
    };
    MPSGraphTensor *cl_t = census5x5(til);
    MPSGraphTensor *cr_t = census5x5(tir);

    MPSGraphTensorData *td_il = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:@[ @(B), @(H), @(W), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ir = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:@[ @(B), @(H), @(W), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_cl = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_cl shape:@[ @(B), @(H), @(W) ] dataType:MPSDataTypeUInt32];
    MPSGraphTensorData *td_cr = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_cr shape:@[ @(B), @(H), @(W) ] dataType:MPSDataTypeUInt32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            BMVsVisStep *step = compile_mpsg_step(g, @{til : td_il, tir : td_ir},
                                                  @{cl_t : td_cl, cr_t : td_cr}, opts[oi], ex);
            if (!step) continue;
            BMVsVisCand *cand = [BMVsVisCand new];
            cand.name = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            cand.kind = VIS_CAND_MPSG;
            cand.useExec = ex;
            cand.optLevel = opts[oi];
            cand.steps = @[ step ];
            cand.ownedBufs = owned;
            [cands addObject:cand];
        }
    }
}

static bm_status run_sgm_mpsg(vis_vs_state *st, BMVsVisCand *cand, int use_event)
{
    @try {
        id<MTLCommandBuffer> raw = [g_vis_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb = [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        encode_mpsg_step(mcb, cand.steps[0], cand.useExec);
        bm_status rc = wait_cb_vs(mcb.commandBuffer, use_event);
        if (rc != BM_OK) return rc;
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }

    const bm_vision_stereo_sgm_desc *d = &st->sgm_desc;
    const uint32_t B = d->batch, H = d->height, W = d->width, D = d->num_disparities;
    const size_t hw = (size_t)H * W;
    const uint32_t *cl32 = (const uint32_t *)cand.ownedBufs[0].contents;
    const uint32_t *cr32 = (const uint32_t *)cand.ownedBufs[1].contents;
    uint64_t *cl = st->u64_0, *cr = st->u64_1;
    uint16_t *S = st->u16_0, *dr_wta = st->u16_1, *line_sc = dr_wta + hw;
    const int subp = (d->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u;
    const int lr_chk = (d->flags & BM_VISION_SGM_LR_CHECK) != 0u;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t b = 0u; b < B; b++) {
        const uint32_t *c0 = cl32 + (size_t)b * hw;
        const uint32_t *c1 = cr32 + (size_t)b * hw;
        for (size_t i = 0u; i < hw; i++) { cl[i] = c0[i]; cr[i] = c1[i]; }
        memset(S, 0, hw * (size_t)D * sizeof(uint16_t));
        run_sgm_paths_gcd10(cl, cr, S, line_sc, W, H, D, d->num_paths,
                            (uint16_t)d->p1, (uint16_t)d->p2, 24u, q);
        run_sgm_wta_gcd10(S, dr_wta, (float *)st->b_out0.contents + (size_t)b * hw,
                          W, H, D, subp, lr_chk, d->uniqueness_ratio,
                          d->lr_max_diff, q);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 & 6: vision.hetero.ransac_{homography,fundamental}.f32 Baselines
//   1. lapack.gcd10: Accelerate $NEWLAPACK (sgesdd_ + sposv_) + 10-core GCD
//   2. gcd.10c:      Zero-malloc 10-core GCD direct DLT/8-pt + MSAC + LM
//   3. mpsg.*:       10-core gen + GPU MPSGraph tiled MSAC scoring + LM
// ---------------------------------------------------------------------------

static inline void vs_canon_m3(float m[9])
{
    float n2 = 0.0f, amax = -1.0f;
    int km = 0;
    for (int i = 0; i < 9; i++) {
        n2 += m[i] * m[i];
        float a = fabsf(m[i]);
        if (a > amax) { amax = a; km = i; }
    }
    if (!(n2 > 0.0f) || !isfinite(n2)) return;
    float inv = 1.0f / sqrtf(n2);
    if (m[km] < 0.0f) inv = -inv;
    for (int i = 0; i < 9; i++) m[i] *= inv;
}

static inline int vs_inv3(const float m[9], float inv[9])
{
    float c00 = m[4]*m[8] - m[5]*m[7];
    float c01 = -(m[3]*m[8] - m[5]*m[6]);
    float c02 = m[3]*m[7] - m[4]*m[6];
    float det = m[0]*c00 + m[1]*c01 + m[2]*c02;
    if (!isfinite(det) || fabsf(det) < 1e-12f) return 0;
    float id = 1.0f / det;
    inv[0] = c00*id; inv[1] = -(m[1]*m[8] - m[2]*m[7])*id; inv[2] = (m[1]*m[5] - m[2]*m[4])*id;
    inv[3] = c01*id; inv[4] = (m[0]*m[8] - m[2]*m[6])*id;  inv[5] = -(m[0]*m[5] - m[2]*m[3])*id;
    inv[6] = c02*id; inv[7] = -(m[0]*m[7] - m[1]*m[6])*id; inv[8] = (m[0]*m[4] - m[1]*m[3])*id;
    return 1;
}

static int vs_hartley(const float *xs, const float *ys, int n, float *u,
                      float *v, float *cx_o, float *cy_o, float *s_o)
{
    float cx = 0.0f, cy = 0.0f;
    for (int i = 0; i < n; i++) { cx += xs[i]; cy += ys[i]; }
    cx /= (float)n; cy /= (float)n;
    float md = 0.0f;
    for (int i = 0; i < n; i++) {
        float dx = xs[i] - cx, dy = ys[i] - cy;
        md += sqrtf(dx * dx + dy * dy);
    }
    md /= (float)n;
    if (!(md > 1e-8f) || !isfinite(md)) return 0;
    float s = 1.4142135623730950488f / md;
    for (int i = 0; i < n; i++) { u[i] = (xs[i] - cx) * s; v[i] = (ys[i] - cy) * s; }
    *cx_o = cx; *cy_o = cy; *s_o = s;
    return 1;
}

static int vs_null8x9_direct(float A[8][9], float nv[9])
{
    int cp[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    for (int k = 0; k < 8; k++) {
        int pr = k, pc = k;
        float best = -1.0f;
        for (int r = k; r < 8; r++)
            for (int c = k; c < 9; c++) {
                float a = fabsf(A[r][c]);
                if (a > best) { best = a; pr = r; pc = c; }
            }
        if (!(best > 1e-10f) || !isfinite(best)) return 0;
        if (pr != k) for (int c = 0; c < 9; c++) { float t = A[k][c]; A[k][c] = A[pr][c]; A[pr][c] = t; }
        if (pc != k) {
            for (int r = 0; r < 8; r++) { float t = A[r][k]; A[r][k] = A[r][pc]; A[r][pc] = t; }
            int tc = cp[k]; cp[k] = cp[pc]; cp[pc] = tc;
        }
        float ip = 1.0f / A[k][k];
        for (int c = k; c < 9; c++) A[k][c] *= ip;
        for (int r = 0; r < 8; r++) {
            if (r == k) continue;
            float f = A[r][k];
            if (f == 0.0f) continue;
            for (int c = k; c < 9; c++) A[r][c] -= f * A[k][c];
        }
    }
    for (int i = 0; i < 9; i++) nv[i] = 0.0f;
    nv[cp[8]] = 1.0f;
    for (int r = 0; r < 8; r++) nv[cp[r]] = -A[r][8];
    vs_canon_m3(nv);
    return 1;
}

// $NEWLAPACK sgesdd_ nullspace of 8x9 matrix (zero malloc: stack workspaces!)
static int vs_null8x9_lapack(const float A_row[8][9], float nv[9])
{
    float A_col[8 * 9], S[8], U[8 * 8], VT[9 * 9], work[512];
    __LAPACK_int iwork[8 * 9];
    for (int r = 0; r < 8; r++)
        for (int c = 0; c < 9; c++) A_col[c * 8 + r] = A_row[r][c];
    char jobz = 'A';
    __LAPACK_int m = 8, n = 9, lda = 8, ldu = 8, ldvt = 9, lwork = 512, info = 0;
    sgesdd_(&jobz, &m, &n, A_col, &lda, S, U, &ldu, VT, &ldvt, work, &lwork, iwork, &info);
    if (info != 0) return 0;
    for (int c = 0; c < 9; c++) nv[c] = VT[c * 9 + 8];
    vs_canon_m3(nv);
    return 1;
}

static int vs_rank2_direct(float F[9])
{
    float A[3][3] = {
        {F[0]*F[0]+F[3]*F[3]+F[6]*F[6], F[0]*F[1]+F[3]*F[4]+F[6]*F[7], F[0]*F[2]+F[3]*F[5]+F[6]*F[8]},
        {0, F[1]*F[1]+F[4]*F[4]+F[7]*F[7], F[1]*F[2]+F[4]*F[5]+F[7]*F[8]},
        {0, 0, F[2]*F[2]+F[5]*F[5]+F[8]*F[8]}};
    A[1][0] = A[0][1]; A[2][0] = A[0][2]; A[2][1] = A[1][2];
    float Q[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    static const int pq[3][2] = {{0,1},{0,2},{1,2}};
    for (int sw = 0; sw < 15; sw++) {
        for (int k = 0; k < 3; k++) {
            int p = pq[k][0], q = pq[k][1];
            float apq = A[p][q];
            if (fabsf(apq) <= 1e-15f) continue;
            float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
            float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau*tau)))
                                    : (-1.0f / (-tau + sqrtf(1.0f + tau*tau)));
            float c = 1.0f / sqrtf(1.0f + t*t), s = t * c;
            A[p][p] -= t*apq; A[q][q] += t*apq; A[p][q] = A[q][p] = 0.0f;
            int r = 3 - p - q;
            float arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c*arp - s*arq;
            A[r][q] = A[q][r] = s*arp + c*arq;
            for (int i = 0; i < 3; i++) {
                float qip = Q[i][p], qiq = Q[i][q];
                Q[i][p] = c*qip - s*qiq; Q[i][q] = s*qip + c*qiq;
            }
        }
    }
    int imin = 0;
    if (A[1][1] < A[imin][imin]) imin = 1;
    if (A[2][2] < A[imin][imin]) imin = 2;
    float v2[3] = {Q[0][imin], Q[1][imin], Q[2][imin]};
    float fv2[3] = {F[0]*v2[0]+F[1]*v2[1]+F[2]*v2[2],
                    F[3]*v2[0]+F[4]*v2[1]+F[5]*v2[2],
                    F[6]*v2[0]+F[7]*v2[1]+F[8]*v2[2]};
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) F[i*3+j] -= fv2[i]*v2[j];
    vs_canon_m3(F);
    return 1;
}

static int vs_rank2_lapack(float F[9])
{
    float A[9], S[3], U[9], VT[9], work[128];
    __LAPACK_int iwork[32];
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++) A[c*3+r] = F[r*3+c];
    char jobz = 'A';
    __LAPACK_int m = 3, n = 3, lwork = 128, info = 0;
    sgesdd_(&jobz, &m, &n, A, &m, S, U, &m, VT, &n, work, &lwork, iwork, &info);
    if (info != 0 || !(S[0] > 1e-9f) || !(S[1] > 1e-9f)) return 0;
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            F[r*3+c] = S[0]*U[0*3+r]*VT[c*3+0] + S[1]*U[1*3+r]*VT[c*3+1];
    vs_canon_m3(F);
    return 1;
}

static void vs_denorm_f_f32(const float Fn[9], float cx0, float cy0, float s0,
                            float cx1, float cy1, float s1, float F[9])
{
    float M[9];
    for (int r = 0; r < 3; r++) {
        float f0 = Fn[r*3], f1 = Fn[r*3+1], f2 = Fn[r*3+2];
        M[r*3] = f0*s0; M[r*3+1] = f1*s0; M[r*3+2] = -f0*s0*cx0 - f1*s0*cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        float m0 = M[c], m1 = M[3+c], m2 = M[6+c];
        F[c] = s1*m0; F[3+c] = s1*m1; F[6+c] = -s1*cx1*m0 - s1*cy1*m1 + m2;
    }
}

static void vs_denorm_f_d(const double Fn[9], double cx0, double cy0, double s0,
                          double cx1, double cy1, double s1, double F[9])
{
    double M[9];
    for (int r = 0; r < 3; r++) {
        double f0 = Fn[r*3], f1 = Fn[r*3+1], f2 = Fn[r*3+2];
        M[r*3] = f0*s0; M[r*3+1] = f1*s0; M[r*3+2] = -f0*s0*cx0 - f1*s0*cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        double m0 = M[c], m1 = M[3+c], m2 = M[6+c];
        F[c] = s1*m0; F[3+c] = s1*m1; F[6+c] = -s1*cx1*m0 - s1*cy1*m1 + m2;
    }
}

static void vs_norm_f_d(const double F[9], double cx0, double cy0, double s0,
                        double cx1, double cy1, double s1, double Fn[9])
{
    double is0 = 1.0/s0, is1 = 1.0/s1, M[9];
    for (int r = 0; r < 3; r++) {
        double f0 = F[r*3], f1 = F[r*3+1], f2 = F[r*3+2];
        M[r*3] = f0*is0; M[r*3+1] = f1*is0; M[r*3+2] = f0*cx0 + f1*cy0 + f2;
    }
    for (int c = 0; c < 3; c++) {
        double m0 = M[c], m1 = M[3+c], m2 = M[6+c];
        Fn[c] = m0*is1; Fn[3+c] = m1*is1; Fn[6+c] = cx1*m0 + cy1*m1 + m2;
    }
}

static int vs_gen_h_model(const float *p0, const float *p1, uint32_t n_corr,
                          uint32_t h, uint64_t seed, int use_lapack,
                          float H[9], float Hi[9])
{
    uint32_t idx[4];
    vs_sample_distinct(h, 1u, seed, n_corr, 4u, idx);
    float x0[4], y0[4], x1[4], y1[4], u0[4], v0[4], u1[4], v1[4];
    for (int i = 0; i < 4; i++) {
        x0[i] = p0[2u*idx[i]]; y0[i] = p0[2u*idx[i]+1u];
        x1[i] = p1[2u*idx[i]]; y1[i] = p1[2u*idx[i]+1u];
    }
    float cx0, cy0, s0, cx1, cy1, s1;
    if (!vs_hartley(x0, y0, 4, u0, v0, &cx0, &cy0, &s0) ||
        !vs_hartley(x1, y1, 4, u1, v1, &cx1, &cy1, &s1)) return 0;
    static const int tri[4][3] = {{0,1,2},{0,1,3},{0,2,3},{1,2,3}};
    for (int t = 0; t < 4; t++) {
        int a = tri[t][0], b = tri[t][1], c = tri[t][2];
        if (fabsf((u0[b]-u0[a])*(v0[c]-v0[a]) - (v0[b]-v0[a])*(u0[c]-u0[a])) < 1e-4f ||
            fabsf((u1[b]-u1[a])*(v1[c]-v1[a]) - (v1[b]-v1[a])*(u1[c]-u1[a])) < 1e-4f)
            return 0;
    }
    float A[8][9];
    for (int i = 0; i < 4; i++) {
        A[2*i][0] = -u0[i]; A[2*i][1] = -v0[i]; A[2*i][2] = -1.f;
        A[2*i][3] = 0.f;    A[2*i][4] = 0.f;    A[2*i][5] = 0.f;
        A[2*i][6] = u1[i]*u0[i]; A[2*i][7] = u1[i]*v0[i]; A[2*i][8] = u1[i];
        A[2*i+1][0] = 0.f;    A[2*i+1][1] = 0.f;    A[2*i+1][2] = 0.f;
        A[2*i+1][3] = -u0[i]; A[2*i+1][4] = -v0[i]; A[2*i+1][5] = -1.f;
        A[2*i+1][6] = v1[i]*u0[i]; A[2*i+1][7] = v1[i]*v0[i]; A[2*i+1][8] = v1[i];
    }
    float Hn[9];
    if (!(use_lapack ? vs_null8x9_lapack(A, Hn) : vs_null8x9_direct(A, Hn))) return 0;
    float is1 = 1.0f / s1, M[9];
    for (int r = 0; r < 3; r++) {
        float h0 = Hn[r*3], h1 = Hn[r*3+1], h2 = Hn[r*3+2];
        M[r*3] = h0*s0; M[r*3+1] = h1*s0; M[r*3+2] = -h0*s0*cx0 - h1*s0*cy0 + h2;
    }
    for (int c = 0; c < 3; c++) {
        float m0 = M[c], m1 = M[3+c], m2 = M[6+c];
        H[c] = m0*is1 + cx1*m2; H[3+c] = m1*is1 + cy1*m2; H[6+c] = m2;
    }
    vs_canon_m3(H);
    return vs_inv3(H, Hi);
}

static int vs_gen_f_model(const float *p0, const float *p1, uint32_t n_corr,
                          uint32_t h, uint64_t seed, int use_lapack, float F[9])
{
    uint32_t idx[8];
    vs_sample_distinct(h, 2u, seed, n_corr, 8u, idx);
    float x0[8], y0[8], x1[8], y1[8], u0[8], v0[8], u1[8], v1[8];
    for (int i = 0; i < 8; i++) {
        x0[i] = p0[2u*idx[i]]; y0[i] = p0[2u*idx[i]+1u];
        x1[i] = p1[2u*idx[i]]; y1[i] = p1[2u*idx[i]+1u];
    }
    float cx0, cy0, s0, cx1, cy1, s1;
    if (!vs_hartley(x0, y0, 8, u0, v0, &cx0, &cy0, &s0) ||
        !vs_hartley(x1, y1, 8, u1, v1, &cx1, &cy1, &s1)) return 0;
    float A[8][9];
    for (int i = 0; i < 8; i++) {
        A[i][0] = u1[i]*u0[i]; A[i][1] = u1[i]*v0[i]; A[i][2] = u1[i];
        A[i][3] = v1[i]*u0[i]; A[i][4] = v1[i]*v0[i]; A[i][5] = v1[i];
        A[i][6] = u0[i];       A[i][7] = v0[i];       A[i][8] = 1.0f;
    }
    float Fn[9];
    if (!(use_lapack ? vs_null8x9_lapack(A, Fn) : vs_null8x9_direct(A, Fn))) return 0;
    if (!(use_lapack ? vs_rank2_lapack(Fn) : vs_rank2_direct(Fn))) return 0;
    vs_denorm_f_f32(Fn, cx0, cy0, s0, cx1, cy1, s1, F);
    vs_canon_m3(F);
    return 1;
}

static int vs_solve_spd_d(int dim, const double *A_up, const double *b,
                          double lam, int use_lapack, double *x)
{
    if (use_lapack) {
        double M[64], rhs[8];
        int p = 0;
        for (int i = 0; i < dim; i++) {
            rhs[i] = b[i];
            for (int j = i; j < dim; j++) {
                double v = A_up[p++];
                if (i == j) v += lam * (v > 1e-6 ? v : 1e-6);
                M[j * dim + i] = v;
                M[i * dim + j] = v;
            }
        }
        char uplo = 'L';
        __LAPACK_int n = dim, nrhs = 1, info = 0;
        dposv_(&uplo, &n, &nrhs, M, &n, rhs, &n, &info);
        if (info != 0) return 0;
        for (int i = 0; i < dim; i++) {
            if (!isfinite(rhs[i])) return 0;
            x[i] = rhs[i];
        }
        return 1;
    }
    double L[8][8];
    memset(L, 0, sizeof L);
    int p = 0;
    for (int i = 0; i < dim; i++) {
        for (int j = i; j < dim; j++) {
            double v = A_up[p++];
            if (i == j) v += lam * (v > 1e-6 ? v : 1e-6);
            L[j][i] = v;
        }
    }
    for (int j = 0; j < dim; j++) {
        double s = L[j][j];
        for (int k = 0; k < j; k++) s -= L[j][k] * L[j][k];
        if (!(s > 1e-18) || !isfinite(s)) return 0;
        double d = sqrt(s);
        L[j][j] = d;
        for (int i = j + 1; i < dim; i++) {
            double t = L[i][j];
            for (int k = 0; k < j; k++) t -= L[i][k] * L[j][k];
            L[i][j] = t / d;
        }
    }
    double y[8];
    for (int i = 0; i < dim; i++) {
        double s = b[i];
        for (int k = 0; k < i; k++) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = dim - 1; i >= 0; i--) {
        double s = y[i];
        for (int k = i + 1; k < dim; k++) s -= L[k][i] * x[k];
        x[i] = s / L[i][i];
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static void vs_rodrigues_d(const double w[3], double R[9])
{
    double th2 = w[0]*w[0] + w[1]*w[1] + w[2]*w[2], sc, cc;
    if (th2 < 1e-12) { sc = 1.0 - th2/6.0; cc = 0.5 - th2/24.0; }
    else { double th = sqrt(th2); sc = sin(th)/th; cc = (1.0 - cos(th))/th2; }
    double wx = w[0], wy = w[1], wz = w[2];
    R[0] = 1.0 - cc*(wy*wy+wz*wz); R[1] = -sc*wz + cc*wx*wy; R[2] = sc*wy + cc*wx*wz;
    R[3] = sc*wz + cc*wx*wy; R[4] = 1.0 - cc*(wx*wx+wz*wz); R[5] = -sc*wx + cc*wy*wz;
    R[6] = -sc*wy + cc*wx*wz; R[7] = sc*wx + cc*wy*wz; R[8] = 1.0 - cc*(wx*wx+wy*wy);
}

static void vs_m3mul_d(const double A[9], const double B[9], double C[9])
{
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            C[i*3+j] = A[i*3]*B[j] + A[i*3+1]*B[3+j] + A[i*3+2]*B[6+j];
}

// Shared zero-malloc LM refinement for H (8-DOF) and F (7-DOF rank-2) on CPU baselines
static void vs_refine_and_mask(const bm_vision_ransac_desc *desc, int is_f,
                               int use_lapack, const float *p0, const float *p1,
                               uint8_t *inl_flag, const float init_m[9],
                               float out_m[9], uint32_t *mask_out)
{
    const uint32_t n = desc->n_corr;
    const float t2 = desc->inlier_thresh * desc->inlier_thresh;
    float M[9], Hi[9];
    memcpy(M, init_m, 9u * sizeof(float));
    vs_canon_m3(M);
    uint32_t n_in = 0u;
    if (!is_f) {
        if (!vs_inv3(M, Hi)) { memcpy(out_m, M, 36u); return; }
        for (uint32_t i = 0u; i < n; i++) {
            float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
            float w1 = M[6]*x+M[7]*y+M[8], w0 = Hi[6]*xp+Hi[7]*yp+Hi[8];
            int ok = 0;
            if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
                float dx1 = (M[0]*x+M[1]*y+M[2])/w1 - xp, dy1 = (M[3]*x+M[4]*y+M[5])/w1 - yp;
                float dx0 = (Hi[0]*xp+Hi[1]*yp+Hi[2])/w0 - x, dy0 = (Hi[3]*xp+Hi[4]*yp+Hi[5])/w0 - y;
                if (dx1*dx1+dy1*dy1+dx0*dx0+dy0*dy0 <= t2) ok = 1;
            }
            inl_flag[i] = (uint8_t)ok; n_in += (uint32_t)ok;
        }
        if (desc->lm_max_iters > 0u && n_in >= 4u) {
            double Hd[9]; for (int i = 0; i < 9; i++) Hd[i] = (double)M[i];
            int kf = 0; for (int i = 1; i < 9; i++) if (fabs(Hd[i]) > fabs(Hd[kf])) kf = i;
            int fi[8]; for (int i = 0, q = 0; i < 9; i++) if (i != kf) fi[q++] = i;
            double lam = desc->lm_lambda > 0.f ? (double)desc->lm_lambda : 1e-3;
            double cc = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                double w = Hd[6]*x+Hd[7]*y+Hd[8]; if (fabs(w) <= 1e-12) continue;
                double rx = (Hd[0]*x+Hd[1]*y+Hd[2])/w - xp, ry = (Hd[3]*x+Hd[4]*y+Hd[5])/w - yp;
                cc += 0.5*(rx*rx + ry*ry);
            }
            for (uint32_t it = 0u; it < desc->lm_max_iters; it++) {
                double JtJ[36] = {0}, ng[8] = {0};
                for (uint32_t i = 0u; i < n; i++) {
                    if (!inl_flag[i]) continue;
                    double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                    double w = Hd[6]*x+Hd[7]*y+Hd[8]; if (fabs(w) <= 1e-12) continue;
                    double iw = 1.0/w, xh = (Hd[0]*x+Hd[1]*y+Hd[2])*iw, yh = (Hd[3]*x+Hd[4]*y+Hd[5])*iw;
                    double rx = xh - xp, ry = yh - yp;
                    double jx9[9] = {x*iw, y*iw, iw, 0,0,0, -xh*x*iw, -xh*y*iw, -xh*iw};
                    double jy9[9] = {0,0,0, x*iw, y*iw, iw, -yh*x*iw, -yh*y*iw, -yh*iw};
                    double jx[8], jy[8];
                    for (int a = 0; a < 8; a++) { jx[a] = jx9[fi[a]]; jy[a] = jy9[fi[a]]; ng[a] -= jx[a]*rx + jy[a]*ry; }
                    int q = 0; for (int a = 0; a < 8; a++) for (int b = a; b < 8; b++) JtJ[q++] += jx[a]*jx[b] + jy[a]*jy[b];
                }
                double dl[8];
                if (!vs_solve_spd_d(8, JtJ, ng, lam, use_lapack, dl)) { lam *= 10.0; if (lam > 1e12) break; continue; }
                double Hc[9]; memcpy(Hc, Hd, sizeof Hc);
                double dn2 = 0.0; for (int a = 0; a < 8; a++) { Hc[fi[a]] += dl[a]; dn2 += dl[a]*dl[a]; }
                double nc = 0.0; int vok = 1;
                for (uint32_t i = 0u; i < n; i++) {
                    if (!inl_flag[i]) continue;
                    double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                    double w = Hc[6]*x+Hc[7]*y+Hc[8]; if (fabs(w) <= 1e-12 || !isfinite(w)) { vok = 0; break; }
                    double rx = (Hc[0]*x+Hc[1]*y+Hc[2])/w - xp, ry = (Hc[3]*x+Hc[4]*y+Hc[5])/w - yp;
                    nc += 0.5*(rx*rx + ry*ry);
                }
                if (vok && isfinite(nc) && nc < cc) {
                    double rel = (cc - nc) / (cc + 1e-12);
                    memcpy(Hd, Hc, sizeof Hd); cc = nc; lam = fmax(lam * 0.3, 1e-12);
                    if (rel < 1e-9 || dn2 < 1e-18) break;
                } else { lam *= 5.0; if (lam > 1e12) break; }
            }
            float Hr[9], Hir[9]; for (int i = 0; i < 9; i++) Hr[i] = (float)Hd[i];
            vs_canon_m3(Hr);
            if (vs_inv3(Hr, Hir)) { memcpy(M, Hr, 36u); memcpy(Hi, Hir, 36u); }
        }
        memcpy(out_m, M, 36u);
        for (uint32_t i = 0u; i < n; i++) {
            float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
            float w1 = M[6]*x+M[7]*y+M[8], w0 = Hi[6]*xp+Hi[7]*yp+Hi[8];
            uint32_t ok = 0u;
            if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
                float dx1 = (M[0]*x+M[1]*y+M[2])/w1 - xp, dy1 = (M[3]*x+M[4]*y+M[5])/w1 - yp;
                float dx0 = (Hi[0]*xp+Hi[1]*yp+Hi[2])/w0 - x, dy0 = (Hi[3]*xp+Hi[4]*yp+Hi[5])/w0 - y;
                if (dx1*dx1+dy1*dy1+dx0*dx0+dy0*dy0 <= t2) ok = 1u;
            }
            mask_out[i] = ok;
        }
    } else {
        double cx0 = 0.0, cy0 = 0.0, cx1 = 0.0, cy1 = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
            float fx0 = M[0]*x+M[1]*y+M[2], fx1 = M[3]*x+M[4]*y+M[5], fx2 = M[6]*x+M[7]*y+M[8];
            float ftx0 = M[0]*xp+M[3]*yp+M[6], ftx1 = M[1]*xp+M[4]*yp+M[7];
            float num = xp*fx0 + yp*fx1 + fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
            int ok = (den > 1e-18f && (num*num)/den <= t2);
            inl_flag[i] = (uint8_t)ok;
            if (ok) { n_in++; cx0 += x; cy0 += y; cx1 += xp; cy1 += yp; }
        }
        if (desc->lm_max_iters > 0u && n_in >= 7u) {
            cx0 /= n_in; cy0 /= n_in; cx1 /= n_in; cy1 /= n_in;
            double md0 = 0.0, md1 = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                if (!inl_flag[i]) continue;
                md0 += hypot(p0[2u*i] - cx0, p0[2u*i+1u] - cy0);
                md1 += hypot(p1[2u*i] - cx1, p1[2u*i+1u] - cy1);
            }
            md0 /= n_in; md1 /= n_in;
            if (md0 > 1e-8 && md1 > 1e-8) {
                double s0 = 1.4142135623730950488 / md0, s1 = 1.4142135623730950488 / md1;
                double Fd0[9], Fnd[9];
                for (int i = 0; i < 9; i++) Fd0[i] = (double)M[i];
                vs_norm_f_d(Fd0, cx0, cy0, s0, cx1, cy1, s1, Fnd);
                // SVD of Fnd using dgesdd_ (exact rank-2 in double!)
                double Acol[9], S[3], Uc[9], VTc[9], work[256];
                __LAPACK_int iwork[32], m3 = 3, lw = 256, info = 0;
                char jobz = 'A';
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Acol[c*3+r] = Fnd[r*3+c];
                dgesdd_(&jobz, &m3, &m3, Acol, &m3, S, Uc, &m3, VTc, &m3, work, &lw, iwork, &info);
                if (info == 0 && S[0] > 1e-12 && S[1] > 1e-12) {
                    double U[9], V[9];
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++) { U[r*3+c] = Uc[c*3+r]; V[r*3+c] = VTc[r*3+c]; }
                    // Ensure det(U)=+1, det(V)=+1
                    double du = U[0]*(U[4]*U[8]-U[5]*U[7]) - U[1]*(U[3]*U[8]-U[5]*U[6]) + U[2]*(U[3]*U[7]-U[4]*U[6]);
                    if (du < 0.0) { U[2]=-U[2]; U[5]=-U[5]; U[8]=-U[8]; }
                    double dv = V[0]*(V[4]*V[8]-V[5]*V[7]) - V[1]*(V[3]*V[8]-V[5]*V[6]) + V[2]*(V[3]*V[7]-V[4]*V[6]);
                    if (dv < 0.0) { V[2]=-V[2]; V[5]=-V[5]; V[8]=-V[8]; }
                    double phi = atan2(S[1], S[0]);
                    double Fd[9];
                    double cs0 = cos(phi), cs1 = sin(phi);
                    for (int r = 0; r < 3; r++)
                        for (int c = 0; c < 3; c++)
                            Fnd[r*3+c] = cs0*U[r*3]*V[c*3] + cs1*U[r*3+1]*V[c*3+1];
                    vs_denorm_f_d(Fnd, cx0, cy0, s0, cx1, cy1, s1, Fd);
                    double lam = desc->lm_lambda > 0.f ? (double)desc->lm_lambda : 1e-3;
                    double cc = 0.0;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (!inl_flag[i]) continue;
                        double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                        double fx0 = Fd[0]*x+Fd[1]*y+Fd[2], fx1 = Fd[3]*x+Fd[4]*y+Fd[5], fx2 = Fd[6]*x+Fd[7]*y+Fd[8];
                        double ftx0 = Fd[0]*xp+Fd[3]*yp+Fd[6], ftx1 = Fd[1]*xp+Fd[4]*yp+Fd[7];
                        double num = xp*fx0+yp*fx1+fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
                        if (den > 1e-24) cc += 0.5*(num*num)/den;
                    }
                    static const double E[3][9] = {{0,0,0,0,0,-1,0,1,0},{0,0,1,0,0,0,-1,0,0},{0,-1,0,1,0,0,0,0,0}};
                    for (uint32_t it = 0u; it < desc->lm_max_iters; it++) {
                        double sn0 = cos(phi), sn1 = sin(phi);
                        double Dm[9] = {sn0,0,0,0,sn1,0,0,0,0}, Vt[9], DVt[9], UD[9];
                        for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) Vt[r*3+c] = V[c*3+r];
                        vs_m3mul_d(Dm, Vt, DVt); vs_m3mul_d(U, Dm, UD);
                        double B[7][9];
                        for (int k = 0; k < 3; k++) {
                            double UE[9], Bn[9], EVt[9];
                            vs_m3mul_d(U, E[k], UE); vs_m3mul_d(UE, DVt, Bn);
                            vs_denorm_f_d(Bn, cx0, cy0, s0, cx1, cy1, s1, B[k]);
                            vs_m3mul_d(E[k], Vt, EVt); vs_m3mul_d(UD, EVt, Bn);
                            for (int j = 0; j < 9; j++) Bn[j] = -Bn[j];
                            vs_denorm_f_d(Bn, cx0, cy0, s0, cx1, cy1, s1, B[3+k]);
                        }
                        double Bn6[9];
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 3; c++)
                                Bn6[r*3+c] = -sn1*U[r*3]*V[c*3] + sn0*U[r*3+1]*V[c*3+1];
                        vs_denorm_f_d(Bn6, cx0, cy0, s0, cx1, cy1, s1, B[6]);

                        double JtJ[28] = {0}, ng[7] = {0};
                        for (uint32_t i = 0u; i < n; i++) {
                            if (!inl_flag[i]) continue;
                            double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                            double fx0 = Fd[0]*x+Fd[1]*y+Fd[2], fx1 = Fd[3]*x+Fd[4]*y+Fd[5], fx2 = Fd[6]*x+Fd[7]*y+Fd[8];
                            double ftx0 = Fd[0]*xp+Fd[3]*yp+Fd[6], ftx1 = Fd[1]*xp+Fd[4]*yp+Fd[7];
                            double num = xp*fx0+yp*fx1+fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
                            if (den <= 1e-24) continue;
                            double sd = sqrt(den), is = 1.0/sd, rv = num*is, cf = -num/(den*sd);
                            double dr[9] = {is*xp*x + cf*(fx0*x+ftx0*xp), is*xp*y + cf*(fx0*y+ftx1*xp), is*xp + cf*fx0,
                                            is*yp*x + cf*(fx1*x+ftx0*yp), is*yp*y + cf*(fx1*y+ftx1*yp), is*yp + cf*fx1,
                                            is*x + cf*ftx0, is*y + cf*ftx1, is};
                            double J[7];
                            for (int k = 0; k < 7; k++) {
                                double sm = 0.0; for (int m = 0; m < 9; m++) sm += dr[m]*B[k][m];
                                J[k] = sm; ng[k] -= sm * rv;
                            }
                            int q = 0; for (int a = 0; a < 7; a++) for (int b = a; b < 7; b++) JtJ[q++] += J[a]*J[b];
                        }
                        double dl[7];
                        if (!vs_solve_spd_d(7, JtJ, ng, lam, use_lapack, dl)) { lam *= 10.0; if (lam > 1e12) break; continue; }
                        double Ru[9], Rv[9], Uc2[9], Vc2[9], Fnc[9], Fc[9];
                        vs_rodrigues_d(dl, Ru); vs_rodrigues_d(dl+3, Rv);
                        vs_m3mul_d(U, Ru, Uc2); vs_m3mul_d(V, Rv, Vc2);
                        double phic = phi + dl[6], c0 = cos(phic), c1 = sin(phic);
                        for (int r = 0; r < 3; r++)
                            for (int c = 0; c < 3; c++)
                                Fnc[r*3+c] = c0*Uc2[r*3]*Vc2[c*3] + c1*Uc2[r*3+1]*Vc2[c*3+1];
                        vs_denorm_f_d(Fnc, cx0, cy0, s0, cx1, cy1, s1, Fc);
                        double nc = 0.0;
                        for (uint32_t i = 0u; i < n; i++) {
                            if (!inl_flag[i]) continue;
                            double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                            double fx0 = Fc[0]*x+Fc[1]*y+Fc[2], fx1 = Fc[3]*x+Fc[4]*y+Fc[5], fx2 = Fc[6]*x+Fc[7]*y+Fc[8];
                            double ftx0 = Fc[0]*xp+Fc[3]*yp+Fc[6], ftx1 = Fc[1]*xp+Fc[4]*yp+Fc[7];
                            double num = xp*fx0+yp*fx1+fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
                            if (den > 1e-24) nc += 0.5*(num*num)/den;
                        }
                        if (isfinite(nc) && nc < cc) {
                            double rel = (cc - nc) / (cc + 1e-12);
                            memcpy(U, Uc2, sizeof U); memcpy(V, Vc2, sizeof V); memcpy(Fd, Fc, sizeof Fd);
                            phi = phic; cc = nc; lam = fmax(lam * 0.3, 1e-12);
                            double dn2 = 0.0; for (int k = 0; k < 7; k++) dn2 += dl[k]*dl[k];
                            if (rel < 1e-9 || dn2 < 1e-18) break;
                        } else { lam *= 5.0; if (lam > 1e12) break; }
                    }
                    for (int i = 0; i < 9; i++) M[i] = (float)Fd[i];
                    vs_canon_m3(M);
                }
            }
        }
        memcpy(out_m, M, 36u);
        for (uint32_t i = 0u; i < n; i++) {
            float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
            float fx0 = M[0]*x+M[1]*y+M[2], fx1 = M[3]*x+M[4]*y+M[5], fx2 = M[6]*x+M[7]*y+M[8];
            float ftx0 = M[0]*xp+M[3]*yp+M[6], ftx1 = M[1]*xp+M[4]*yp+M[7];
            float num = xp*fx0 + yp*fx1 + fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
            mask_out[i] = (den > 1e-18f && (num*num)/den <= t2) ? 1u : 0u;
        }
    }
}

typedef struct vs_ransac_win {
    int valid;
    uint32_t inl;
    float cost;
    uint32_t hyp;
    float m[9];
} vs_ransac_win;

static inline int vs_win_better(const vs_ransac_win *a, const vs_ransac_win *b)
{
    if (!a->valid) return 0;
    if (!b->valid) return 1;
    if (a->cost != b->cost) return a->cost < b->cost;
    if (a->inl != b->inl) return a->inl > b->inl;
    return a->hyp < b->hyp;
}

static bm_status run_ransac_cpu_base(vis_vs_state *st, int is_f, int use_lapack)
{
    const bm_vision_ransac_desc *d = &st->ransac_desc;
    const uint32_t n = d->n_corr, nh = d->n_hyp;
    const float t2 = d->inlier_thresh * d->inlier_thresh;
    const float *p0 = (const float *)st->b_in0.contents;
    const float *p1 = (const float *)st->b_in1.contents;
    __block vs_ransac_win pbest[VIS_VS_GCD_PARTS];
    memset(pbest, 0, sizeof pbest);
    vs_ransac_win *pb = pbest;

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t h0 = (uint32_t)(((uint64_t)nh * t) / VIS_VS_GCD_PARTS);
      uint32_t h1 = (uint32_t)(((uint64_t)nh * (t + 1u)) / VIS_VS_GCD_PARTS);
      vs_ransac_win best = {0, 0u, FLT_MAX, 0u, {0}};
      for (uint32_t h = h0; h < h1; h++) {
          float M[9], Hi[9];
          if (!is_f) {
              if (!vs_gen_h_model(p0, p1, n, h, d->seed, use_lapack, M, Hi)) continue;
              uint32_t inl = 0u;
              double cost = 0.0;
              for (uint32_t i = 0u; i < n; i++) {
                  float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                  float w1 = M[6]*x+M[7]*y+M[8], w0 = Hi[6]*xp+Hi[7]*yp+Hi[8];
                  if (fabsf(w1) > 1e-8f && fabsf(w0) > 1e-8f) {
                      float dx1 = (M[0]*x+M[1]*y+M[2])/w1 - xp, dy1 = (M[3]*x+M[4]*y+M[5])/w1 - yp;
                      float dx0 = (Hi[0]*xp+Hi[1]*yp+Hi[2])/w0 - x, dy0 = (Hi[3]*xp+Hi[4]*yp+Hi[5])/w0 - y;
                      float e2 = dx1*dx1+dy1*dy1+dx0*dx0+dy0*dy0;
                      if (e2 <= t2) { inl++; cost += e2; continue; }
                  }
                  cost += t2;
              }
              vs_ransac_win cur = {1, inl, (float)cost, h, {0}};
              memcpy(cur.m, M, 36u);
              if (vs_win_better(&cur, &best)) best = cur;
          } else {
              if (!vs_gen_f_model(p0, p1, n, h, d->seed, use_lapack, M)) continue;
              uint32_t inl = 0u;
              double cost = 0.0;
              for (uint32_t i = 0u; i < n; i++) {
                  float x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                  float fx0 = M[0]*x+M[1]*y+M[2], fx1 = M[3]*x+M[4]*y+M[5], fx2 = M[6]*x+M[7]*y+M[8];
                  float ftx0 = M[0]*xp+M[3]*yp+M[6], ftx1 = M[1]*xp+M[4]*yp+M[7];
                  float num = xp*fx0+yp*fx1+fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
                  if (den > 1e-18f) {
                      float e2 = (num*num)/den;
                      if (e2 <= t2) { inl++; cost += e2; continue; }
                  }
                  cost += t2;
              }
              vs_ransac_win cur = {1, inl, (float)cost, h, {0}};
              memcpy(cur.m, M, 36u);
              if (vs_win_better(&cur, &best)) best = cur;
          }
      }
      pb[t] = best;
    });

    vs_ransac_win win = {0, 0u, FLT_MAX, 0u, {0}};
    for (uint32_t t = 0u; t < VIS_VS_GCD_PARTS; t++) {
        if (vs_win_better(&pbest[t], &win)) win = pbest[t];
    }
    if (!win.valid) return BM_ERR_RANGE;
    vs_refine_and_mask(d, is_f, use_lapack, p0, p1, st->u8_0, win.m,
                       (float *)st->b_out0.contents,
                       (uint32_t *)st->b_out1.contents);
    return BM_OK;
}

// MPSGraph GPU batched MSAC scoring baseline for Homography & Fundamental
// Pre-allocates chunked MTLBuffers so all chunks encode into ONE MTLCommandBuffer!
static void build_ransac_mpsg_cands(vis_vs_state *st, int is_f,
                                    NSMutableArray<BMVsVisCand *> *cands)
{
    const bm_vision_ransac_desc *d = &st->ransac_desc;
    const uint32_t N = d->n_corr, NH = d->n_hyp;
    const uint32_t B = (NH < 256u) ? NH : 256u;
    const uint32_t n_ch = (NH + B - 1u) / B;
    const float t2 = d->inlier_thresh * d->inlier_thresh;
    const uint32_t mf = is_f ? 9u : 18u;

    // Peak intermediate tensor inside MPSGraph is [B, N] * 4 B <= 32 MiB!
    NSMutableArray<id<MTLBuffer>> *owned = [NSMutableArray new];
    // owned layout: [0..n_ch-1]=models, [n_ch..2*n_ch-1]=costs, [2*n_ch..3*n_ch-1]=inliers, [3*n_ch]=valid_u8
    for (uint32_t ch = 0u; ch < n_ch; ch++) {
        id<MTLBuffer> mb = new_shared_buf((size_t)B * mf * 4u);
        if (!mb) return;
        [owned addObject:mb];
    }
    for (uint32_t ch = 0u; ch < n_ch; ch++) {
        id<MTLBuffer> cb = new_shared_buf((size_t)B * 4u);
        if (!cb) return;
        [owned addObject:cb];
    }
    for (uint32_t ch = 0u; ch < n_ch; ch++) {
        id<MTLBuffer> ib = new_shared_buf((size_t)B * 4u);
        if (!ib) return;
        [owned addObject:ib];
    }
    id<MTLBuffer> vb = new_shared_buf((size_t)n_ch * B);
    if (!vb) return;
    [owned addObject:vb];

    // Build ONE chunk scoring MPSGraph: (pts0[N,2], pts1[N,2], M[B,mf]) -> (cost[B], inl[B])
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tp0 = [g placeholderWithShape:@[ @(N), @2 ] dataType:MPSDataTypeFloat32 name:@"p0"];
    MPSGraphTensor *tp1 = [g placeholderWithShape:@[ @(N), @2 ] dataType:MPSDataTypeFloat32 name:@"p1"];
    MPSGraphTensor *tm = [g placeholderWithShape:@[ @(B), @(mf) ] dataType:MPSDataTypeFloat32 name:@"M"];
    MPSGraphTensor *x = [g reshapeTensor:[g sliceTensor:tp0 dimension:1 start:0 length:1 name:nil] withShape:@[ @1, @(N) ] name:nil];
    MPSGraphTensor *y = [g reshapeTensor:[g sliceTensor:tp0 dimension:1 start:1 length:1 name:nil] withShape:@[ @1, @(N) ] name:nil];
    MPSGraphTensor *xp = [g reshapeTensor:[g sliceTensor:tp1 dimension:1 start:0 length:1 name:nil] withShape:@[ @1, @(N) ] name:nil];
    MPSGraphTensor *yp = [g reshapeTensor:[g sliceTensor:tp1 dimension:1 start:1 length:1 name:nil] withShape:@[ @1, @(N) ] name:nil];
    MPSGraphTensor *vt2 = mpsg_c32(g, t2);
    MPSGraphTensor *cost_b = nil, *inl_b = nil;

    if (!is_f) {
        MPSGraphTensor *m0 = [g sliceTensor:tm dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *m1 = [g sliceTensor:tm dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *m2 = [g sliceTensor:tm dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *m3 = [g sliceTensor:tm dimension:1 start:3 length:1 name:nil];
        MPSGraphTensor *m4 = [g sliceTensor:tm dimension:1 start:4 length:1 name:nil];
        MPSGraphTensor *m5 = [g sliceTensor:tm dimension:1 start:5 length:1 name:nil];
        MPSGraphTensor *m6 = [g sliceTensor:tm dimension:1 start:6 length:1 name:nil];
        MPSGraphTensor *m7 = [g sliceTensor:tm dimension:1 start:7 length:1 name:nil];
        MPSGraphTensor *m8 = [g sliceTensor:tm dimension:1 start:8 length:1 name:nil];
        MPSGraphTensor *i0 = [g sliceTensor:tm dimension:1 start:9 length:1 name:nil];
        MPSGraphTensor *i1 = [g sliceTensor:tm dimension:1 start:10 length:1 name:nil];
        MPSGraphTensor *i2 = [g sliceTensor:tm dimension:1 start:11 length:1 name:nil];
        MPSGraphTensor *i3 = [g sliceTensor:tm dimension:1 start:12 length:1 name:nil];
        MPSGraphTensor *i4 = [g sliceTensor:tm dimension:1 start:13 length:1 name:nil];
        MPSGraphTensor *i5 = [g sliceTensor:tm dimension:1 start:14 length:1 name:nil];
        MPSGraphTensor *i6 = [g sliceTensor:tm dimension:1 start:15 length:1 name:nil];
        MPSGraphTensor *i7 = [g sliceTensor:tm dimension:1 start:16 length:1 name:nil];
        MPSGraphTensor *i8 = [g sliceTensor:tm dimension:1 start:17 length:1 name:nil];

        MPSGraphTensor *w1 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:m6 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:m7 secondaryTensor:y name:nil] name:nil] secondaryTensor:m8 name:nil];
        MPSGraphTensor *w0 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:i6 secondaryTensor:xp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:i7 secondaryTensor:yp name:nil] name:nil] secondaryTensor:i8 name:nil];
        MPSGraphTensor *ok = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:w1 name:nil] secondaryTensor:mpsg_c32(g, 1e-8f) name:nil]
                                            secondaryTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:w0 name:nil] secondaryTensor:mpsg_c32(g, 1e-8f) name:nil] name:nil];
        MPSGraphTensor *sw1 = [g selectWithPredicateTensor:ok truePredicateTensor:w1 falsePredicateTensor:mpsg_c32(g, 1.0f) name:nil];
        MPSGraphTensor *sw0 = [g selectWithPredicateTensor:ok truePredicateTensor:w0 falsePredicateTensor:mpsg_c32(g, 1.0f) name:nil];
        MPSGraphTensor *dx1 = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:m0 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:m1 secondaryTensor:y name:nil] name:nil] secondaryTensor:m2 name:nil] secondaryTensor:sw1 name:nil] secondaryTensor:xp name:nil];
        MPSGraphTensor *dy1 = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:m3 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:m4 secondaryTensor:y name:nil] name:nil] secondaryTensor:m5 name:nil] secondaryTensor:sw1 name:nil] secondaryTensor:yp name:nil];
        MPSGraphTensor *dx0 = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:i0 secondaryTensor:xp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:i1 secondaryTensor:yp name:nil] name:nil] secondaryTensor:i2 name:nil] secondaryTensor:sw0 name:nil] secondaryTensor:x name:nil];
        MPSGraphTensor *dy0 = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:i3 secondaryTensor:xp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:i4 secondaryTensor:yp name:nil] name:nil] secondaryTensor:i5 name:nil] secondaryTensor:sw0 name:nil] secondaryTensor:y name:nil];
        MPSGraphTensor *e2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dx1 name:nil] secondaryTensor:[g squareWithTensor:dy1 name:nil] name:nil]
                                          secondaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:dx0 name:nil] secondaryTensor:[g squareWithTensor:dy0 name:nil] name:nil] name:nil];
        MPSGraphTensor *is_in = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:e2 secondaryTensor:vt2 name:nil] name:nil];
        MPSGraphTensor *tr = [g selectWithPredicateTensor:is_in truePredicateTensor:e2 falsePredicateTensor:vt2 name:nil];
        cost_b = [g reshapeTensor:[g reductionSumWithTensor:tr axis:1 name:nil] withShape:@[ @(B) ] name:nil];
        inl_b = [g reshapeTensor:[g reductionSumWithTensor:[g castTensor:is_in toType:MPSDataTypeFloat32 name:nil] axis:1 name:nil] withShape:@[ @(B) ] name:nil];
    } else {
        MPSGraphTensor *f0 = [g sliceTensor:tm dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *f1 = [g sliceTensor:tm dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *f2 = [g sliceTensor:tm dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *f3 = [g sliceTensor:tm dimension:1 start:3 length:1 name:nil];
        MPSGraphTensor *f4 = [g sliceTensor:tm dimension:1 start:4 length:1 name:nil];
        MPSGraphTensor *f5 = [g sliceTensor:tm dimension:1 start:5 length:1 name:nil];
        MPSGraphTensor *f6 = [g sliceTensor:tm dimension:1 start:6 length:1 name:nil];
        MPSGraphTensor *f7 = [g sliceTensor:tm dimension:1 start:7 length:1 name:nil];
        MPSGraphTensor *f8 = [g sliceTensor:tm dimension:1 start:8 length:1 name:nil];
        MPSGraphTensor *fx0 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:f0 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:f1 secondaryTensor:y name:nil] name:nil] secondaryTensor:f2 name:nil];
        MPSGraphTensor *fx1 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:f3 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:f4 secondaryTensor:y name:nil] name:nil] secondaryTensor:f5 name:nil];
        MPSGraphTensor *fx2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:f6 secondaryTensor:x name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:f7 secondaryTensor:y name:nil] name:nil] secondaryTensor:f8 name:nil];
        MPSGraphTensor *ftx0 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:f0 secondaryTensor:xp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:f3 secondaryTensor:yp name:nil] name:nil] secondaryTensor:f6 name:nil];
        MPSGraphTensor *ftx1 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:f1 secondaryTensor:xp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:f4 secondaryTensor:yp name:nil] name:nil] secondaryTensor:f7 name:nil];
        MPSGraphTensor *num = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:xp secondaryTensor:fx0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:yp secondaryTensor:fx1 name:nil] name:nil] secondaryTensor:fx2 name:nil];
        MPSGraphTensor *den = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:fx0 name:nil] secondaryTensor:[g squareWithTensor:fx1 name:nil] name:nil]
                                           secondaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:ftx0 name:nil] secondaryTensor:[g squareWithTensor:ftx1 name:nil] name:nil] name:nil];
        MPSGraphTensor *ok = [g greaterThanWithPrimaryTensor:den secondaryTensor:mpsg_c32(g, 1e-18f) name:nil];
        MPSGraphTensor *sden = [g selectWithPredicateTensor:ok truePredicateTensor:den falsePredicateTensor:mpsg_c32(g, 1.0f) name:nil];
        MPSGraphTensor *e2 = [g divisionWithPrimaryTensor:[g squareWithTensor:num name:nil] secondaryTensor:sden name:nil];
        MPSGraphTensor *is_in = [g logicalANDWithPrimaryTensor:ok secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:e2 secondaryTensor:vt2 name:nil] name:nil];
        MPSGraphTensor *tr = [g selectWithPredicateTensor:is_in truePredicateTensor:e2 falsePredicateTensor:vt2 name:nil];
        cost_b = [g reshapeTensor:[g reductionSumWithTensor:tr axis:1 name:nil] withShape:@[ @(B) ] name:nil];
        inl_b = [g reshapeTensor:[g reductionSumWithTensor:[g castTensor:is_in toType:MPSDataTypeFloat32 name:nil] axis:1 name:nil] withShape:@[ @(B) ] name:nil];
    }

    MPSGraphTensorData *td_p0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:@[ @(N), @2 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:@[ @(N), @2 ] dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            // Compile ONE executable once, then wrap per-chunk TensorData inputs/outputs
            MPSGraphTensorData *td_m0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[0] shape:@[ @(B), @(mf) ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_c0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[n_ch] shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_i0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[2u * n_ch] shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
            BMVsVisStep *base_step = compile_mpsg_step(g, @{tp0 : td_p0, tp1 : td_p1, tm : td_m0},
                                                       @{cost_b : td_c0, inl_b : td_i0}, opts[oi], ex);
            if (!base_step) continue;

            NSMutableArray<BMVsVisStep *> *steps = [NSMutableArray new];
            for (uint32_t ch = 0u; ch < n_ch; ch++) {
                MPSGraphTensorData *td_mc = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[ch] shape:@[ @(B), @(mf) ] dataType:MPSDataTypeFloat32];
                MPSGraphTensorData *td_cc = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[n_ch + ch] shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
                MPSGraphTensorData *td_ic = [[MPSGraphTensorData alloc] initWithMTLBuffer:owned[2u * n_ch + ch] shape:@[ @(B) ] dataType:MPSDataTypeFloat32];
                BMVsVisStep *sc = [BMVsVisStep new];
                sc.graph = base_step.graph;
                sc.exec = base_step.exec;
                sc.execDesc = base_step.execDesc;
                sc.feeds = @{tp0 : td_p0, tp1 : td_p1, tm : td_mc};
                sc.res = @{cost_b : td_cc, inl_b : td_ic};
                if (ex) {
                    NSMutableArray *ia = [NSMutableArray new];
                    for (MPSGraphTensor *t in base_step.exec.feedTensors) [ia addObject:sc.feeds[t]];
                    NSMutableArray *oa = [NSMutableArray new];
                    for (MPSGraphTensor *t in base_step.exec.targetTensors) [oa addObject:sc.res[t]];
                    sc.execIn = ia;
                    sc.execOut = oa;
                }
                [steps addObject:sc];
            }
            BMVsVisCand *cand = [BMVsVisCand new];
            cand.name = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            cand.kind = VIS_CAND_MPSG;
            cand.useExec = ex;
            cand.optLevel = opts[oi];
            cand.steps = steps;
            cand.ownedBufs = owned;
            cand.chunkSize = B;
            [cands addObject:cand];
        }
    }
}

static bm_status run_ransac_mpsg(vis_vs_state *st, int is_f, BMVsVisCand *cand,
                                 int use_event)
{
    const bm_vision_ransac_desc *d = &st->ransac_desc;
    const uint32_t N = d->n_corr, NH = d->n_hyp, B = cand.chunkSize;
    const uint32_t n_ch = (NH + B - 1u) / B;
    const uint32_t mf = is_f ? 9u : 18u;
    const float *p0 = (const float *)st->b_in0.contents;
    const float *p1 = (const float *)st->b_in1.contents;
    uint8_t *valid_all = (uint8_t *)cand.ownedBufs[3u * n_ch].contents;
    NSArray<id<MTLBuffer>> *owned = cand.ownedBufs;

    // 1. 10-core GCD minimal-sample hypothesis generation directly into chunk MTLBuffers
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
      uint32_t h0 = (uint32_t)(((uint64_t)NH * t) / VIS_VS_GCD_PARTS);
      uint32_t h1 = (uint32_t)(((uint64_t)NH * (t + 1u)) / VIS_VS_GCD_PARTS);
      for (uint32_t h = h0; h < h1; h++) {
          uint32_t ch = h / B, loc = h - ch * B;
          float *dst = (float *)owned[ch].contents + (size_t)loc * mf;
          int ok;
          if (!is_f) ok = vs_gen_h_model(p0, p1, N, h, d->seed, 0, dst, dst + 9);
          else       ok = vs_gen_f_model(p0, p1, N, h, d->seed, 0, dst);
          valid_all[h] = (uint8_t)ok;
          if (!ok) memset(dst, 0, (size_t)mf * 4u);
      }
    });

    // 2. Single-CB GPU MPSGraph MSAC scoring across all chunks
    @try {
        id<MTLCommandBuffer> raw = [g_vis_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb = [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        for (uint32_t ch = 0u; ch < n_ch; ch++) {
            encode_mpsg_step(mcb, cand.steps[ch], cand.useExec);
        }
        bm_status rc = wait_cb_vs(mcb.commandBuffer, use_event);
        if (rc != BM_OK) return rc;
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }

    // 3. Deterministic tie-broken best model reduction + exact LM refinement
    vs_ransac_win win = {0, 0u, FLT_MAX, 0u, {0}};
    for (uint32_t ch = 0u; ch < n_ch; ch++) {
        const float *cb = (const float *)owned[n_ch + ch].contents;
        const float *ib = (const float *)owned[2u * n_ch + ch].contents;
        const float *mb = (const float *)owned[ch].contents;
        uint32_t cnt = (ch + 1u == n_ch) ? (NH - ch * B) : B;
        for (uint32_t loc = 0u; loc < cnt; loc++) {
            uint32_t h = ch * B + loc;
            if (!valid_all[h]) continue;
            if (!isfinite(cb[loc]) || !isfinite(ib[loc])) continue;
            vs_ransac_win cur = {1, (uint32_t)llroundf(ib[loc]), cb[loc], h, {0}};
            if (vs_win_better(&cur, &win)) {
                memcpy(cur.m, mb + (size_t)loc * mf, 36u);
                win = cur;
            }
        }
    }
    if (!win.valid) return BM_ERR_RANGE;
    vs_refine_and_mask(d, is_f, 0, p0, p1, st->u8_0, win.m,
                       (float *)st->b_out0.contents,
                       (uint32_t *)st->b_out1.contents);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Unified Runner, Trial, Strict && 100%-Element Verification, & Prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(vis_vs_state *st, int want_info)
{
    (void)want_info;
    // Always pass info = NULL inside timed paths so GPU skips waitUntilCompleted timestamps!
    if (st->which == VIS_VS_LK_HETERO) {
        return bm_gpu_vision_lk_track_f32(
            st->ctx, &st->lk_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_in2, NULL,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1, NULL,
            NULL, NULL);
    }
    if (st->which == VIS_VS_TVL1_GPU) {
        return bm_gpu_vision_flow_tvl1_f32(
            st->ctx, &st->tvl1_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, NULL, NULL);
    }
    if (st->which == VIS_VS_SGM_GPU || st->which == VIS_VS_SGM_HETERO) {
        return bm_gpu_vision_stereo_sgm_f32(
            st->ctx, &st->sgm_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0, NULL,
            NULL);
    }
    if (st->which == VIS_VS_RANSAC_H_HETERO) {
        return bm_gpu_vision_ransac_homography_f32(
            st->ctx, &st->ransac_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0,
            (__bridge void *)st->o_out1, NULL, NULL);
    }
    return bm_gpu_vision_ransac_fundamental_f32(
        st->ctx, &st->ransac_desc, (__bridge void *)st->o_in0,
        (__bridge void *)st->o_in1, (__bridge void *)st->o_out0,
        (__bridge void *)st->o_out1, NULL, NULL);
}

static bm_status run_mpsg_steps_1cb(BMVsVisCand *cand, int use_event)
{
    @try {
        id<MTLCommandBuffer> raw = [g_vis_vs_queue commandBuffer];
        if (raw == nil) return BM_ERR_GPU;
        MPSCommandBuffer *mcb =
            [[MPSCommandBuffer alloc] initWithCommandBuffer:raw];
        for (BMVsVisStep *s in cand.steps) {
            encode_mpsg_step(mcb, s, cand.useExec);
        }
        return wait_cb_vs(mcb.commandBuffer, use_event);
    } @catch (NSException *ex) {
        (void)ex;
        return BM_ERR_METAL;
    }
}

static bm_status run_cand_once(vis_vs_state *st, BMVsVisCand *cand,
                               int use_event)
{
    if (st->which == VIS_VS_LK_HETERO) {
        if (cand.kind == VIS_CAND_ACCEL) return run_lk_cpu_base(st, 1);
        if (cand.kind == VIS_CAND_GCD10) return run_lk_cpu_base(st, 0);
        return run_mpsg_steps_1cb(cand, use_event);
    }
    if (st->which == VIS_VS_TVL1_GPU) {
        if (cand.kind == VIS_CAND_ACCEL) return run_tvl1_cpu_base(st, 1);
        if (cand.kind == VIS_CAND_GCD10) return run_tvl1_cpu_base(st, 0);
        return run_mpsg_steps_1cb(cand, use_event);
    }
    if (st->which == VIS_VS_SGM_GPU || st->which == VIS_VS_SGM_HETERO) {
        if (cand.kind == VIS_CAND_GCD10) return run_sgm_gcd10(st);
        return run_sgm_mpsg(st, cand, use_event);
    }
    int is_f = (st->which == VIS_VS_RANSAC_F_HETERO);
    if (cand.kind == VIS_CAND_ACCEL) return run_ransac_cpu_base(st, is_f, 1);
    if (cand.kind == VIS_CAND_GCD10) return run_ransac_cpu_base(st, is_f, 0);
    return run_ransac_mpsg(st, is_f, cand, use_event);
}

static bm_status trial_cand(vis_vs_state *st, BMVsVisCand *cand, int use_event,
                            double *med_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    do {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) return rc;
    } while (bm_cpu_now_ns() - w0 < VIS_VS_TRIAL_WARM_NS);

    double s[VIS_VS_TRIAL_SAMPLES];
    for (int i = 0; i < VIS_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        s[i] = (double)(t1 - t0);
    }
    *med_ns_out = median_double(s, VIS_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status vis_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    vis_vs_state *st = (vis_vs_state *)state;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rc =
                (side == VS_OURS)
                    ? run_ours_once(st, 0)
                    : run_cand_once(st, st->winner, st->winner.useEvent);
            if (rc != BM_OK) return rc;
        }
        *ns = bm_cpu_now_ns() - t0;
    }
    return BM_OK;
}

static void verify_side(vis_vs_state *st, const vis_vs_ref *ref, int side,
                        int corrupt, int *pass_out, char *msg, size_t msg_sz)
{
    id<MTLBuffer> ob0 = (side == VS_OURS) ? st->o_out0 : st->b_out0;
    id<MTLBuffer> ob1 = (side == VS_OURS) ? st->o_out1 : st->b_out1;
    id<MTLBuffer> ib0 = (side == VS_OURS) ? st->o_in0 : st->b_in0;
    id<MTLBuffer> ib1 = (side == VS_OURS) ? st->o_in1 : st->b_in1;

    float *f0 = (float *)ob0.contents;
    if (corrupt && f0 != NULL) f0[0] = NAN;

    if (st->which == VIS_VS_LK_HETERO) {
        const uint32_t n = st->lk_desc.n_pts;
        const uint32_t *got_st = (const uint32_t *)ob1.contents;
        int fin_ok = 1;
        uint32_t st_match = 0u, tr_cnt = 0u;
        double num = 0.0, den = 0.0, ma = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            float gx = f0[2u * i], gy = f0[2u * i + 1u];
            if (!isfinite(gx) || !isfinite(gy) || got_st[i] > 1u) {
                fin_ok = 0;
                break;
            }
            if (got_st[i] == ref->u32_0[i]) st_match++;
            if (got_st[i] == 1u && ref->u32_0[i] == 1u) {
                double dx = (double)gx - ref->out0[2u * i];
                double dy = (double)gy - ref->out0[2u * i + 1u];
                double e = hypot(dx, dy);
                if (e > ma) ma = e;
                num += dx * dx + dy * dy;
                den += ref->out0[2u * i] * ref->out0[2u * i] +
                       ref->out0[2u * i + 1u] * ref->out0[2u * i + 1u];
                tr_cnt++;
            }
        }
        double rl = sqrt(num) / (sqrt(den) + 1e-12);
        double sm = n > 0u ? (double)st_match / (double)n : 0.0;
        int ok = fin_ok && (tr_cnt > 0u) && (sm >= 0.999) && (rl < 1e-3) &&
                 (ma < 0.05);
        *pass_out = ok;
        snprintf(msg, msg_sz, "n=%u match=%.4f rel=%.2e max=%.2e", n, sm, rl,
                 ma);
    } else if (st->which == VIS_VS_TVL1_GPU) {
        const float *f1 = (const float *)ob1.contents;
        const size_t n = ref->n0;
        int fin_ok = 1;
        double nu = 0.0, du = 0.0, nv = 0.0, dv = 0.0, ma = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (!isfinite(f0[i]) || !isfinite(f1[i])) { fin_ok = 0; break; }
            double eu = (double)f0[i] - ref->out0[i];
            double ev = (double)f1[i] - ref->out1[i];
            double ae = fmax(fabs(eu), fabs(ev));
            if (ae > ma) ma = ae;
            nu += eu * eu; du += ref->out0[i] * ref->out0[i];
            nv += ev * ev; dv += ref->out1[i] * ref->out1[i];
        }
        double rlu = sqrt(nu) / (sqrt(du) + 1e-12);
        double rlv = sqrt(nv) / (sqrt(dv) + 1e-12);
        int ok = fin_ok && (rlu < 1e-3) && (rlv < 1e-3);
        *pass_out = ok;
        snprintf(msg, msg_sz, "pix=%zu rel_u=%.2e rel_v=%.2e max=%.2e", n, rlu,
                 rlv, ma);
    } else if (st->which == VIS_VS_SGM_GPU || st->which == VIS_VS_SGM_HETERO) {
        const size_t n = ref->n0;
        int fin_ok = 1;
        double num = 0.0, den = 0.0, ma = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (!isfinite(f0[i])) { fin_ok = 0; break; }
            double d = (double)f0[i] - ref->out0[i];
            double ad = fabs(d);
            if (ad > ma) ma = ad;
            num += d * d;
            den += ref->out0[i] * ref->out0[i];
        }
        double rl = sqrt(num) / (sqrt(den) + 1e-12);
        int ok = fin_ok && (rl < 1e-4) && (ma < 1e-3);
        *pass_out = ok;
        snprintf(msg, msg_sz, "pix=%zu rel=%.2e max=%.2e", n, rl, ma);
    } else {
        // Case 5 (Homography) or Case 6 (Fundamental): 100% of model[9] + mask[N]
        const int is_f = (st->which == VIS_VS_RANSAC_F_HETERO);
        const uint32_t n = st->ransac_desc.n_corr;
        const float *p0 = (const float *)ib0.contents;
        const float *p1 = (const float *)ib1.contents;
        const uint32_t *msk = (const uint32_t *)ob1.contents;
        int fin_ok = 1;
        double n2 = 0.0;
        for (int i = 0; i < 9; i++) {
            if (!isfinite(f0[i])) { fin_ok = 0; break; }
            n2 += (double)f0[i] * (double)f0[i];
        }
        double norm = sqrt(n2);
        int norm_ok = fin_ok && (norm > 0.99) && (norm < 1.01);
        int rank_ok = 1;
        double s3r = 0.0, detf = 0.0;
        if (is_f && norm_ok) {
            double sv[3];
            vs_svd3_svals_d(f0, sv);
            detf = (double)f0[0]*((double)f0[4]*f0[8] - (double)f0[5]*f0[7]) -
                   (double)f0[1]*((double)f0[3]*f0[8] - (double)f0[5]*f0[6]) +
                   (double)f0[2]*((double)f0[3]*f0[7] - (double)f0[4]*f0[6]);
            s3r = sv[0] > 0.0 ? (sv[2] / sv[0]) : 1.0;
            rank_ok = (s3r < 1e-5) && (fabs(detf) < 1e-6);
        }
        int mask_valid = 1;
        uint32_t tp = 0u, gt_cnt = 0u, fp = 0u;
        double max_geom = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (msk[i] > 1u) { mask_valid = 0; break; }
            if (ref->u32_0[i]) {
                gt_cnt++;
                if (msk[i]) tp++;
                if (norm_ok) {
                    double x = p0[2u*i], y = p0[2u*i+1u], xp = p1[2u*i], yp = p1[2u*i+1u];
                    double err = 0.0;
                    if (!is_f) {
                        double w = f0[6]*x + f0[7]*y + f0[8];
                        if (fabs(w) <= 1e-12) { norm_ok = 0; break; }
                        double xh = (f0[0]*x + f0[1]*y + f0[2]) / w;
                        double yh = (f0[3]*x + f0[4]*y + f0[5]) / w;
                        err = hypot(xh - xp, yh - yp);
                    } else {
                        double fx0 = f0[0]*x + f0[1]*y + f0[2];
                        double fx1 = f0[3]*x + f0[4]*y + f0[5];
                        double fx2 = f0[6]*x + f0[7]*y + f0[8];
                        double ftx0 = f0[0]*xp + f0[3]*yp + f0[6];
                        double ftx1 = f0[1]*xp + f0[4]*yp + f0[7];
                        double num = xp*fx0 + yp*fx1 + fx2;
                        double den = fx0*fx0 + fx1*fx1 + ftx0*ftx0 + ftx1*ftx1;
                        if (den <= 1e-24) { norm_ok = 0; break; }
                        err = fabs(num) / sqrt(den);
                    }
                    if (err > max_geom) max_geom = err;
                }
            } else {
                if (msk[i]) fp++;
            }
        }
        double recall = gt_cnt > 0u ? (double)tp / (double)gt_cnt : 0.0;
        int ok = norm_ok && rank_ok && mask_valid && (recall >= 0.995) &&
                 (fp == 0u) && (max_geom < 5e-2);
        *pass_out = ok;
        snprintf(msg, msg_sz, "n=%u rec=%.4f fp=%u err=%.2e s3=%.1e", n, recall,
                 fp, max_geom, s3r);
    }
}

bm_status vs_vision_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    vis_vs_case which;
    int is_hetero = 0;
    if (strcmp(request->name, "vision.hetero.lk_track.f32") == 0) {
        which = VIS_VS_LK_HETERO; is_hetero = 1;
    } else if (strcmp(request->name, "gpu.vision.flow_tvl1.f32") == 0) {
        which = VIS_VS_TVL1_GPU; is_hetero = 0;
    } else if (strcmp(request->name, "gpu.vision.stereo_sgm.f32") == 0) {
        which = VIS_VS_SGM_GPU; is_hetero = 0;
    } else if (strcmp(request->name, "vision.hetero.stereo_sgm.f32") == 0) {
        which = VIS_VS_SGM_HETERO; is_hetero = 1;
    } else if (strcmp(request->name, "vision.hetero.ransac_homography.f32") == 0) {
        which = VIS_VS_RANSAC_H_HETERO; is_hetero = 1;
    } else if (strcmp(request->name, "vision.hetero.ransac_fundamental.f32") == 0) {
        which = VIS_VS_RANSAC_F_HETERO; is_hetero = 1;
    } else {
        snprintf(message, message_size, "unknown vision case '%s'", request->name);
        return BM_ERR_ARG;
    }

    bm_status rc = open_vis_vs_metal(message, message_size);
    if (rc != BM_OK) return rc;

    vis_vs_state *st = (vis_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) return BM_ERR_MEMORY;
    st->which = which;
    st->is_hetero = is_hetero;

    vis_vs_ref ref;
    memset(&ref, 0, sizeof ref);
    double ideal_bytes = 0.0, ideal_flops = 0.0;

    @autoreleasepool {
        rc = bm_gpu_vision_create(
            (__bridge void *)g_vis_vs_dev, (__bridge void *)g_vis_vs_queue,
            is_hetero ? BM_VISION_HETERO : BM_VISION_GPU, &st->ctx, message,
            message_size);
        if (rc != BM_OK) { vis_vs_release(st); return rc; }

        uint64_t rng = 0x132F0001ull + (uint64_t)which * 7919ull;
        size_t est_mem = 0u;

        if (which == VIS_VS_LK_HETERO) {
            if (request->dim_count != 3) {
                snprintf(message, message_size, "%s expects WxHxN_pts (3 dims)", request->name);
                vis_vs_release(st); return BM_ERR_ARG;
            }
            uint64_t dW = request->dims[0], dH = request->dims[1], dN = request->dims[2];
            if (dW < 4u || dH < 4u || dW > BM_VISION_MAX_IMG_DIM ||
                dH > BM_VISION_MAX_IMG_DIM || dN == 0u || dN > BM_VISION_MAX_LK_POINTS) {
                snprintf(message, message_size, "%s: invalid WxHxN_pts", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t W = (uint32_t)dW, H = (uint32_t)dH, N = (uint32_t)dN;
            uint32_t lv = max_pyr_levels_for(W, H, 4u);
            size_t hw = (size_t)W * H, img_b = hw * 4u, pts_b = (size_t)N * 8u, st_b = (size_t)N * 4u;
            if (add_sz_ovf(img_b * 8u, pts_b * 4u + st_b * 2u, &est_mem) ||
                est_mem > VIS_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB RAM budget", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            st->lk_desc = (bm_vision_lk_desc){H, W, N, lv, 5u, 15u, 1e-3f, 1e-4f, 0.0f, 0u};
            st->o_in0 = new_shared_buf(img_b); st->o_in1 = new_shared_buf(img_b);
            st->o_in2 = new_shared_buf(pts_b); st->o_out0 = new_shared_buf(pts_b);
            st->o_out1 = new_shared_buf(st_b);
            st->b_in0 = new_shared_buf(img_b); st->b_in1 = new_shared_buf(img_b);
            st->b_in2 = new_shared_buf(pts_b); st->b_out0 = new_shared_buf(pts_b);
            st->b_out1 = new_shared_buf(st_b);
            st->sc0 = (float *)malloc(img_b);
            st->sc1 = (float *)malloc(img_b);
            st->sc2 = (float *)malloc(img_b);
            vImage_Buffer vb0 = {NULL, H, W, (size_t)W * 4u};
            vImage_Error verr = vImageConvolve_PlanarF(
                &vb0, &vb0, NULL, 0, 0, NULL, 5, 5, 0.0f,
                kvImageEdgeExtend | kvImageGetTempBufferSize);
            size_t vtb = (verr > 0) ? (size_t)verr : 64u;
            st->vimg_tmp = malloc(vtb);
            if (!st->o_in0 || !st->o_in1 || !st->o_in2 || !st->o_out0 ||
                !st->o_out1 || !st->b_in0 || !st->b_in1 || !st->b_in2 ||
                !st->b_out0 || !st->b_out1 || !st->sc0 || !st->sc1 ||
                !st->sc2 || !st->vimg_tmp) {
                vis_vs_release(st); return BM_ERR_MEMORY;
            }
            float *i0 = (float *)st->o_in0.contents, *i1 = (float *)st->o_in1.contents;
            const double dx_t = 1.85, dy_t = -1.35;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
              uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
              for (uint32_t y = y0; y < y1; y++)
                  for (uint32_t x = 0u; x < W; x++) {
                      i0[(size_t)y * W + x] = (float)synth_img_tex((double)x, (double)y);
                      i1[(size_t)y * W + x] = (float)synth_img_tex((double)x - dx_t, (double)y - dy_t);
                  }
            });
            float *pts0 = (float *)st->o_in2.contents;
            double mrg = (double)(W > 24u && H > 24u ? 8u : 1u);
            for (uint32_t k = 0u; k < N; k++) {
                pts0[2u * k] = (float)rand_f64(&rng, mrg, (double)(W - 1u) - mrg);
                pts0[2u * k + 1u] = (float)rand_f64(&rng, mrg, (double)(H - 1u) - mrg);
            }
            memcpy(st->b_in0.contents, i0, img_b);
            memcpy(st->b_in1.contents, i1, img_b);
            memcpy(st->b_in2.contents, pts0, pts_b);
            ideal_bytes = (double)(2u * img_b + 2u * pts_b + st_b);
            ideal_flops = (double)hw * 20.0 + (double)N * (double)lv * 121.0 * 60.0;
            rc = build_ref_lk(st, &ref);
        } else if (which == VIS_VS_TVL1_GPU) {
            if (request->dim_count != 2) {
                snprintf(message, message_size, "%s expects WxH (2 dims)", request->name);
                vis_vs_release(st); return BM_ERR_ARG;
            }
            uint64_t dW = request->dims[0], dH = request->dims[1];
            if (dW < 4u || dH < 4u || dW > BM_VISION_MAX_IMG_DIM || dH > BM_VISION_MAX_IMG_DIM) {
                snprintf(message, message_size, "%s: invalid WxH", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t W = (uint32_t)dW, H = (uint32_t)dH;
            uint32_t sc = max_pyr_levels_for(W, H, 4u);
            size_t hw = (size_t)W * H, img_b = hw * 4u;
            if (mul_sz_ovf(img_b, 62u, &est_mem) || est_mem > VIS_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB RAM budget", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            st->tvl1_desc = (bm_vision_flow_tvl1_desc){
                1u, H, W, sc, 3u, 16u, 0.25f, 0.15f, 0.3f, BM_VISION_FLOW_MEDIAN_FILTER};
            st->o_in0 = new_shared_buf(img_b); st->o_in1 = new_shared_buf(img_b);
            st->o_out0 = new_shared_buf(img_b); st->o_out1 = new_shared_buf(img_b);
            st->b_in0 = new_shared_buf(img_b); st->b_in1 = new_shared_buf(img_b);
            st->b_out0 = new_shared_buf(img_b); st->b_out1 = new_shared_buf(img_b);
            st->sc0 = (float *)malloc(img_b);
            st->sc1 = (float *)malloc(img_b);
            st->sc2 = (float *)malloc(img_b);
            st->sc3 = (float *)malloc(14u * img_b);
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->sc0 || !st->sc1 || !st->sc2 || !st->sc3) {
                vis_vs_release(st); return BM_ERR_MEMORY;
            }
            float *i0 = (float *)st->o_in0.contents, *i1 = (float *)st->o_in1.contents;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
              uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
              uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
              for (uint32_t y = y0; y < y1; y++)
                  for (uint32_t x = 0u; x < W; x++) {
                      i0[(size_t)y * W + x] = (float)synth_img_tex((double)x, (double)y);
                      i1[(size_t)y * W + x] = (float)synth_img_tex((double)x - 1.4, (double)y + 0.9);
                  }
            });
            memcpy(st->b_in0.contents, i0, img_b);
            memcpy(st->b_in1.contents, i1, img_b);
            ideal_bytes = 4.0 * (double)img_b;
            ideal_flops = (double)hw * 1.333 * 3.0 * (16.0 * 44.0 + 48.0);
            rc = build_ref_tvl1(st, &ref);
        } else if (which == VIS_VS_SGM_GPU || which == VIS_VS_SGM_HETERO) {
            uint64_t dB = 1u, dW = 0u, dH = 0u, dD = 0u;
            if (which == VIS_VS_SGM_GPU) {
                if (request->dim_count != 3) {
                    snprintf(message, message_size, "%s expects WxHxD (3 dims)", request->name);
                    vis_vs_release(st); return BM_ERR_ARG;
                }
                dW = request->dims[0]; dH = request->dims[1]; dD = request->dims[2];
            } else {
                if (request->dim_count != 4) {
                    snprintf(message, message_size, "%s expects BxWxHxD (4 dims)", request->name);
                    vis_vs_release(st); return BM_ERR_ARG;
                }
                dB = request->dims[0]; dW = request->dims[1]; dH = request->dims[2]; dD = request->dims[3];
            }
            if (dB == 0u || dB > BM_VISION_MAX_BATCH || dW < 4u || dH < 4u ||
                dW > BM_VISION_MAX_IMG_DIM || dH > BM_VISION_MAX_IMG_DIM ||
                dD == 0u || dD > BM_VISION_MAX_SGM_DISP) {
                snprintf(message, message_size, "%s: invalid SGM dimensions", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t B = (uint32_t)dB, W = (uint32_t)dW, H = (uint32_t)dH, D = (uint32_t)dD;
            size_t hw = (size_t)W * H, tot_b = (size_t)B * hw * 4u, svol_b = 0u;
            if (mul_sz_ovf(hw, (size_t)D * 2u, &svol_b) ||
                add_sz_ovf(tot_b * 6u, svol_b * 2u + hw * 20u, &est_mem) ||
                est_mem > VIS_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB RAM budget", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            st->sgm_desc = (bm_vision_stereo_sgm_desc){
                B, H, W, D, BM_VISION_CENSUS_5X5, 8u, 10u, 60u, 0.0625f, 1u,
                BM_VISION_SGM_LR_CHECK};
            st->o_in0 = new_shared_buf(tot_b); st->o_in1 = new_shared_buf(tot_b);
            st->o_out0 = new_shared_buf(tot_b);
            st->b_in0 = new_shared_buf(tot_b); st->b_in1 = new_shared_buf(tot_b);
            st->b_out0 = new_shared_buf(tot_b);
            st->u64_0 = (uint64_t *)malloc(hw * 8u);
            st->u64_1 = (uint64_t *)malloc(hw * 8u);
            st->u16_0 = (uint16_t *)malloc(svol_b);
            st->u16_1 = (uint16_t *)malloc((hw + (size_t)VIS_VS_GCD_PARTS * 2u * D) * 2u);
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->b_in0 ||
                !st->b_in1 || !st->b_out0 || !st->u64_0 || !st->u64_1 ||
                !st->u16_0 || !st->u16_1) {
                vis_vs_release(st); return BM_ERR_MEMORY;
            }
            float *il = (float *)st->o_in0.contents, *ir = (float *)st->o_in1.contents;
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
            for (uint32_t b = 0u; b < B; b++) {
                float *il_b = il + (size_t)b * hw, *ir_b = ir + (size_t)b * hw;
                double d_shift = 4.0 + (double)(b % 5u) * 1.5;
                if (d_shift > (double)D * 0.4) d_shift = (double)D * 0.3;
                dispatch_apply(VIS_VS_GCD_PARTS, q, ^(size_t t) {
                  uint32_t y0 = (uint32_t)(((uint64_t)H * t) / VIS_VS_GCD_PARTS);
                  uint32_t y1 = (uint32_t)(((uint64_t)H * (t + 1u)) / VIS_VS_GCD_PARTS);
                  for (uint32_t y = y0; y < y1; y++)
                      for (uint32_t x = 0u; x < W; x++) {
                          il_b[(size_t)y * W + x] = (float)synth_stereo_tex((double)x, (double)y + 3.0 * b);
                          double xs = ((double)x + d_shift + 0.02 * (double)y) / 0.97;
                          ir_b[(size_t)y * W + x] = (float)synth_stereo_tex(xs, (double)y + 3.0 * b);
                      }
                });
            }
            memcpy(st->b_in0.contents, il, tot_b);
            memcpy(st->b_in1.contents, ir, tot_b);
            ideal_bytes = 3.0 * (double)tot_b;
            ideal_flops = (double)B * (double)hw * (double)D * 8.0 * 9.0;
            rc = build_ref_sgm(st, &ref);
        } else {
            // Case 5 (Homography) or Case 6 (Fundamental): N_corr x N_hyp
            if (request->dim_count != 2) {
                snprintf(message, message_size, "%s expects N_corr x N_hyp (2 dims)", request->name);
                vis_vs_release(st); return BM_ERR_ARG;
            }
            int is_f = (which == VIS_VS_RANSAC_F_HETERO);
            uint64_t dN = request->dims[0], dH = request->dims[1];
            uint32_t min_n = is_f ? 8u : 4u;
            if (dN < min_n || dN > BM_VISION_MAX_RANSAC_CORR ||
                dH == 0u || dH > BM_VISION_MAX_RANSAC_HYP) {
                snprintf(message, message_size, "%s: invalid N_corr x N_hyp", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            uint32_t N = (uint32_t)dN, NH = (uint32_t)dH;
            size_t pts_b = (size_t)N * 8u, msk_b = (size_t)N * 4u;
            if (add_sz_ovf(pts_b * 4u + msk_b * 2u, (size_t)NH * 72u + (size_t)N * 4u, &est_mem) ||
                est_mem > VIS_VS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "%s: exceeds 6 GiB RAM budget", request->name);
                vis_vs_release(st); return BM_ERR_RANGE;
            }
            st->ransac_desc = (bm_vision_ransac_desc){
                N, NH, 2.0f, 10u, 1e-3f, is_f ? 0x132BB002ull : 0x132AA001ull, 0u};
            st->o_in0 = new_shared_buf(pts_b); st->o_in1 = new_shared_buf(pts_b);
            st->o_out0 = new_shared_buf(64u);  st->o_out1 = new_shared_buf(msk_b);
            st->b_in0 = new_shared_buf(pts_b); st->b_in1 = new_shared_buf(pts_b);
            st->b_out0 = new_shared_buf(64u);  st->b_out1 = new_shared_buf(msk_b);
            st->u8_0 = (uint8_t *)malloc(N);
            ref.u32_0 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            ref.nu0 = N;
            if (!st->o_in0 || !st->o_in1 || !st->o_out0 || !st->o_out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->u8_0 || !ref.u32_0) {
                ref_free(&ref);
                vis_vs_release(st); return BM_ERR_MEMORY;
            }
            float *p0 = (float *)st->o_in0.contents, *p1 = (float *)st->o_in1.contents;
            double out_frac = (NH >= 1024u) ? 0.40 : ((NH >= 256u) ? 0.25 : 0.15);
            uint32_t n_inl = (uint32_t)((double)N * (1.0 - out_frac));
            if (n_inl < min_n) n_inl = N;

            if (!is_f) {
                const double Ht[9] = {1.12, -0.18, 42.5, 0.14, 0.94, -27.3,
                                      0.00025, -0.00018, 1.0};
                for (uint32_t i = 0u; i < N; i++) {
                    double x = rand_f64(&rng, 50.0, 590.0);
                    double y = rand_f64(&rng, 40.0, 440.0);
                    p0[2u*i] = (float)x; p0[2u*i+1u] = (float)y;
                    double w = Ht[6]*x + Ht[7]*y + Ht[8];
                    double xt = (Ht[0]*x + Ht[1]*y + Ht[2]) / w;
                    double yt = (Ht[3]*x + Ht[4]*y + Ht[5]) / w;
                    if (i < n_inl) {
                        p1[2u*i] = (float)xt; p1[2u*i+1u] = (float)yt;
                        ref.u32_0[i] = 1u;
                    } else {
                        double xo = 0.0, yo = 0.0;
                        for (int tr = 0; tr < 16; tr++) {
                            xo = rand_f64(&rng, 20.0, 620.0);
                            yo = rand_f64(&rng, 20.0, 460.0);
                            if (hypot(xo - xt, yo - yt) > 15.0) break;
                        }
                        p1[2u*i] = (float)xo; p1[2u*i+1u] = (float)yo;
                        ref.u32_0[i] = 0u;
                    }
                }
            } else {
                const double fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0;
                const double a = 0.14, b = -0.09, c = 0.06;
                const double R[9] = {
                    cos(a)*cos(b), cos(a)*sin(b)*sin(c)-sin(a)*cos(c), cos(a)*sin(b)*cos(c)+sin(a)*sin(c),
                    sin(a)*cos(b), sin(a)*sin(b)*sin(c)+cos(a)*cos(c), sin(a)*sin(b)*cos(c)-cos(a)*sin(c),
                    -sin(b), cos(b)*sin(c), cos(b)*cos(c)};
                const double t[3] = {0.85, -0.22, 0.35};
                const double tx[9] = {0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0};
                double E[9] = {0}, tmpF[9] = {0}, Ft[9] = {0};
                const double Ki[9] = {1.0/fx, 0, -cx/fx, 0, 1.0/fy, -cy/fy, 0, 0, 1.0};
                for (int r = 0; r < 3; r++) for (int cc = 0; cc < 3; cc++) for (int k = 0; k < 3; k++) E[r*3+cc] += tx[r*3+k]*R[k*3+cc];
                for (int r = 0; r < 3; r++) for (int cc = 0; cc < 3; cc++) for (int k = 0; k < 3; k++) tmpF[r*3+cc] += E[r*3+k]*Ki[k*3+cc];
                for (int r = 0; r < 3; r++) for (int cc = 0; cc < 3; cc++) for (int k = 0; k < 3; k++) Ft[r*3+cc] += Ki[k*3+r]*tmpF[k*3+cc];
                for (uint32_t i = 0u; i < N; i++) {
                    double X = rand_f64(&rng, -2.2, 2.2), Y = rand_f64(&rng, -1.6, 1.6), Z = rand_f64(&rng, 4.5, 9.0);
                    double u0 = fx*(X/Z) + cx, v0 = fy*(Y/Z) + cy;
                    p0[2u*i] = (float)u0; p0[2u*i+1u] = (float)v0;
                    if (i < n_inl) {
                        double X1 = R[0]*X+R[1]*Y+R[2]*Z+t[0], Y1 = R[3]*X+R[4]*Y+R[5]*Z+t[1], Z1 = R[6]*X+R[7]*Y+R[8]*Z+t[2];
                        p1[2u*i] = (float)(fx*(X1/Z1) + cx);
                        p1[2u*i+1u] = (float)(fy*(Y1/Z1) + cy);
                        ref.u32_0[i] = 1u;
                    } else {
                        double u1 = 0.0, v1 = 0.0;
                        for (int tr = 0; tr < 16; tr++) {
                            u1 = rand_f64(&rng, 30.0, 610.0);
                            v1 = rand_f64(&rng, 30.0, 450.0);
                            double fx0 = Ft[0]*u0+Ft[1]*v0+Ft[2], fx1 = Ft[3]*u0+Ft[4]*v0+Ft[5], fx2 = Ft[6]*u0+Ft[7]*v0+Ft[8];
                            double ftx0 = Ft[0]*u1+Ft[3]*v1+Ft[6], ftx1 = Ft[1]*u1+Ft[4]*v1+Ft[7];
                            double num = u1*fx0+v1*fx1+fx2, den = fx0*fx0+fx1*fx1+ftx0*ftx0+ftx1*ftx1;
                            if (den > 1e-24 && (num*num)/den > 100.0) break;
                        }
                        p1[2u*i] = (float)u1; p1[2u*i+1u] = (float)v1;
                        ref.u32_0[i] = 0u;
                    }
                }
            }
            memcpy(st->b_in0.contents, p0, pts_b);
            memcpy(st->b_in1.contents, p1, pts_b);
            ideal_bytes = (double)(2u * pts_b + msk_b + 36u);
            ideal_flops = (double)N * (double)NH * (is_f ? 32.0 : 48.0);
            rc = BM_OK;
        }

        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size, "%s: reference build failed (%s)",
                     request->name, bm_status_str(rc));
            vis_vs_release(st);
            return rc;
        }

        // Assemble candidate baselines
        NSMutableArray<BMVsVisCand *> *cands = [NSMutableArray new];
        if (which == VIS_VS_LK_HETERO) {
            BMVsVisCand *ca = [BMVsVisCand new]; ca.name = @"vimage.gcd10"; ca.kind = VIS_CAND_ACCEL; [cands addObject:ca];
            BMVsVisCand *cg = [BMVsVisCand new]; cg.name = @"gcd.10c";      cg.kind = VIS_CAND_GCD10; [cands addObject:cg];
            build_lk_mpsg_cands(st, cands);
        } else if (which == VIS_VS_TVL1_GPU) {
            BMVsVisCand *ca = [BMVsVisCand new]; ca.name = @"vdsp.gcd10"; ca.kind = VIS_CAND_ACCEL; [cands addObject:ca];
            BMVsVisCand *cg = [BMVsVisCand new]; cg.name = @"gcd.10c";    cg.kind = VIS_CAND_GCD10; [cands addObject:cg];
            build_tvl1_mpsg_cands(st, cands);
        } else if (which == VIS_VS_SGM_GPU || which == VIS_VS_SGM_HETERO) {
            BMVsVisCand *cg = [BMVsVisCand new]; cg.name = @"gcd.10c"; cg.kind = VIS_CAND_GCD10; [cands addObject:cg];
            build_sgm_mpsg_cands(st, cands);
        } else {
            int is_f = (which == VIS_VS_RANSAC_F_HETERO);
            BMVsVisCand *ca = [BMVsVisCand new]; ca.name = @"lapack.gcd10"; ca.kind = VIS_CAND_ACCEL; [cands addObject:ca];
            BMVsVisCand *cg = [BMVsVisCand new]; cg.name = @"gcd.10c";      cg.kind = VIS_CAND_GCD10; [cands addObject:cg];
            build_ransac_mpsg_cands(st, is_f, cands);
        }

        // Verify & trial every baseline candidate
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        int trial_cnt = 0;
        BMVsVisCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsVisCand *cand in cands) {
            if (run_cand_once(st, cand, 0) != BM_OK) continue;
            int pass = 0;
            char tmp_chk[160] = {0};
            verify_side(st, &ref, VS_BASE, 0, &pass, tmp_chk, sizeof tmp_chk);
            if (!pass) continue;
            double wns = 0.0;
            if (trial_cand(st, cand, 0, &wns) != BM_OK) continue;
            double sh = shown_4g(wns);
            int idx = trial_cnt;
            if (trial_cnt < 31) {
                [trial_names addObject:cand.name];
                trial_walls[trial_cnt] = wns;
                trial_cnt++;
            } else {
                idx = -1;
            }
            if (sh < best_shown || (sh == best_shown && wns < best_wall)) {
                best_shown = sh; best_wall = wns;
                winner = cand; chosen_name = cand.name; chosen_idx = idx;
            }
        }
        if (winner == nil) {
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            vis_vs_release(st);
            return BM_ERR_METAL;
        }

        // Symmetric MTLSharedEvent spin-wait trial on winning GPU baseline
        if (winner.kind == VIS_CAND_MPSG) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
                NSString *ev_nm = [NSString stringWithFormat:@"%@.ev", winner.name];
                double ev_sh = shown_4g(ev_wall);
                int ev_idx = trial_cnt;
                if (trial_cnt < 32) {
                    [trial_names addObject:ev_nm];
                    trial_walls[trial_cnt] = ev_wall;
                    trial_cnt++;
                } else {
                    ev_idx = -1;
                }
                if (ev_sh < best_shown || (ev_sh == best_shown && ev_wall < best_wall)) {
                    winner.useEvent = 1;
                    chosen_name = ev_nm;
                    chosen_idx = ev_idx;
                    best_shown = ev_sh;
                    best_wall = ev_wall;
                }
            }
        }
        st->winner = winner;

        // Warm up our engine (calibrates adaptive split on HETERO)
        for (int w = 0; w < (st->is_hetero ? 6 : 2); w++) {
            rc = run_ours_once(st, 0);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                vis_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides + --corrupt injection
        rc = run_ours_once(st, 0);
        if (rc == BM_OK) rc = run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) {
            ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            vis_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                    &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                    sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns)
        pair->trials[0] = '\0';
        int order[32], oc = 0, rem[32], rc_cnt = 0;
        uint8_t used[32] = {0};
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        for (int i = 0; i < trial_cnt; i++) if (!used[i]) rem[rc_cnt++] = i;
        for (int a = 0; a < rc_cnt; a++)
            for (int b = a + 1; b < rc_cnt; b++)
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int tmp = rem[a]; rem[a] = rem[b]; rem[b] = tmp;
                }
        for (int k = 0; k < rc_cnt; k++) order[oc++] = rem[k];
        size_t pos = 0u;
        for (int k = 0; k < oc; k++) {
            int idx = order[k];
            char entry[96];
            int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                pos == 0u ? "" : " ",
                                trial_names[(NSUInteger)idx].UTF8String,
                                trial_walls[idx]);
            if (elen > 0 && pos + (size_t)elen < sizeof pair->trials) {
                memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                pos += (size_t)elen;
            }
        }

        pair->state = st;
        pair->sample = vis_vs_sample;
        pair->release = vis_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
