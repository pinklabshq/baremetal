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

#include <baremetal/nuclear.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define NVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define NVS_PARTS 10u
#define NVS_TRIAL_SAMPLES 3
#define NVS_TRIAL_WARM_NS 10000000ull
#define NVS_SPIN_TIMEOUT_NS 60000000000ull
#define NVS_PI 3.14159265358979323846264338327950288

static const double k_nvs_cram_a0 = 2.1248537104952237488e-16;
static const double k_nvs_cram_thr[8] = {
    -1.0843917078696988026e+01, -5.2649713434426468895e+00,
    5.9481522689511774808e+00,  3.5091036084149180974e+00,
    6.4161776990994341923e+00,  1.4193758971856659786e+00,
    4.9931747377179963991e+00,  -1.4139284624888862114e+00,
};
static const double k_nvs_cram_thi[8] = {
    1.9277446167181652284e+01, 1.6220221473167927305e+01,
    3.5874573620183222829e+00, 8.4361989858843750826e+00,
    1.1941223933701386874e+00, 1.0925363484496722585e+01,
    5.9968817136039422260e+00, 1.3497725698892745389e+01,
};
static const double k_nvs_cram_alr[8] = {
    -5.0901521865224915650e-07,  2.1151742182466030907e-04,
     1.1339775178483930527e+02,  1.5059585270023467528e+01,
    -6.4500878025539646595e+01, -1.4793007113557999718e+00,
    -6.2518392463207918892e+01,  4.1023136835410021273e-02,
};
static const double k_nvs_cram_ali[8] = {
    -2.4220017652852287970e-05,  4.3892969647380673918e-03,
     1.0194721704215856450e+02, -5.7514052776421819979e+00,
    -2.2459440762652096056e+02,  1.7686588323782937906e+00,
    -1.1190391094283228480e+01, -1.5743466173455468191e-01,
};

typedef enum nvs_case {
    NVS_DIFF3D = 0,
    NVS_DEPLETE = 1,
    NVS_KINETICS = 2,
    NVS_NEM3D = 3,
    NVS_SUBCHANNEL = 4,
    NVS_ADJOINT = 5,
} nvs_case;

typedef enum nvs_cand {
    NC_GCD10 = 0,
    NC_VDSP = 1,
    NC_VFORCE = 2,
    NC_LAPACK = 3,
    NC_MG_EX1 = 4,
    NC_MG_EX1_EV = 5,
    NC_MG_EX0 = 6,
    NC_MG_EX0_EV = 7,
    NC_MG_L1 = 8,
    NC_MG_L1_EV = 9,
    NC_MG_L0 = 10,
    NC_MG_L0_EV = 11,
} nvs_cand;

static const char *nvs_cand_name(nvs_cand c)
{
    switch (c) {
    case NC_GCD10: return "gcd10";
    case NC_VDSP: return "vdsp";
    case NC_VFORCE: return "vforce";
    case NC_LAPACK: return "lapack";
    case NC_MG_EX1: return "ex1";
    case NC_MG_EX1_EV: return "ex1.ev";
    case NC_MG_EX0: return "ex0";
    case NC_MG_EX0_EV: return "ex0.ev";
    case NC_MG_L1: return "l1";
    case NC_MG_L1_EV: return "l1.ev";
    case NC_MG_L0: return "l0";
    case NC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int nvs_is_mpsg(nvs_cand c)
{
    return c >= NC_MG_EX1 && c <= NC_MG_L0_EV;
}

static id<MTLDevice> g_nvs_dev;
static id<MTLCommandQueue> g_nvs_q;
static id<MTLSharedEvent> g_nvs_ev;
static uint64_t g_nvs_sig;

static bm_status open_nvs_metal(char *message, size_t message_size)
{
    if (g_nvs_dev != nil) return BM_OK;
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
    g_nvs_dev = dev;
    g_nvs_q = q;
    g_nvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_nvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_nvs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static inline bm_nuclear_buf nvs_buf(id<MTLBuffer> b)
{
    return (bm_nuclear_buf){(__bridge void *)b, 0u};
}

static inline bm_nuclear_buf nvs_null_buf(void)
{
    return (bm_nuclear_buf){NULL, 0u};
}

static bm_status wait_cb_nvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_nvs_sig;
        [cb encodeSignalEvent:g_nvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_nvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > NVS_SPIN_TIMEOUT_NS) {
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

static int nvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double nvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), nvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double nvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void nvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double nvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// MPSGraph Compiled Step / Ping-Pong Program Wrapper (ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

@interface BmNucMgStep : NSObject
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

@implementation BmNucMgStep
@end

@interface BmNucMgProg : NSObject
@property(nonatomic, strong) BmNucMgStep *pre;
@property(nonatomic, strong) BmNucMgStep *step0;
@property(nonatomic, strong) BmNucMgStep *step1;
@property(nonatomic, strong) BmNucMgStep *post;
@property(nonatomic, assign) uint32_t nOuter;
@end

@implementation BmNucMgProg
@end

static BmNucMgStep *nvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmNucMgStep *s = [BmNucMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_nvs_dev];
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

static BmNucMgStep *nvs_clone_step(
    BmNucMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmNucMgStep *s = [BmNucMgStep new];
    s.graph = tmpl.graph;
    s.exec = tmpl.exec;
    s.execDesc = tmpl.execDesc;
    s.feeds = feeds;
    s.res = res;
    if (tmpl.exec != nil) {
        NSMutableArray<MPSGraphTensorData *> *in_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.feedTensors) {
            MPSGraphTensorData *d = feeds[t];
            if (d == nil) return nil;
            [in_a addObject:d];
        }
        NSMutableArray<MPSGraphTensorData *> *out_a = [NSMutableArray new];
        for (MPSGraphTensor *t in tmpl.exec.targetTensors) {
            MPSGraphTensorData *d = res[t];
            if (d == nil) return nil;
            [out_a addObject:d];
        }
        s.execIn = in_a;
        s.execOut = out_a;
    }
    return s;
}

static void nvs_encode_step(MPSCommandBuffer *mcb, BmNucMgStep *s)
{
    if (s.exec != nil) {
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

// ---------------------------------------------------------------------------
// State Object (ARC-Managed, Zero-Malloc Timed Loop Workspace)
// ---------------------------------------------------------------------------

typedef struct nvs_mg_lv {
    uint32_t nx, ny, nz;
    size_t nc;
    float *cxp, *cyp, *czp, *diag; // [2 * nc]
    float *u, *rhs, *res;          // [nc]
} nvs_mg_lv;

@interface BmNucVsState : NSObject {
@public
    nvs_case kind;
    nvs_cand base_cand;
    bm_gpu_nuclear *ours_ctx;
    dispatch_queue_t q_gcd;

    bm_nuclear_diff3d_params p_diff;
    bm_nuclear_deplete_params p_dep;
    bm_nuclear_kinetics_params p_kin;
    bm_nuclear_nem3d_params p_nem;
    bm_nuclear_subchannel_params p_sub;
    bm_nuclear_adjoint_params p_adj;

    // CPU baseline inputs & outputs
    float *b_in0, *b_in1, *b_in2, *b_in3, *b_in4, *b_in5, *b_in6, *b_in7;
    float *b_in8, *b_in9, *b_in10;
    float *b_out0, *b_out1, *b_out2, *b_out3, *b_out4, *b_out5, *b_out6;

    // Pre-allocated zero-malloc CPU scratch
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7, *w8, *w9, *w10, *w11;
    float *w12, *w13, *w14, *w15;
    double *dw0, *dw1;
    __LAPACK_int *iw0;
    size_t thr_stride;
    nvs_mg_lv mg_lvs[6];
    uint32_t n_mg;

    // Ours Metal buffers
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3, m_in4, m_in5, m_in6, m_in7;
    id<MTLBuffer> m_in8, m_in9, m_in10;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3, m_out4, m_out5, m_out6;

    // MPSGraph Metal buffers (isolated from ours)
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3, mg_in4, mg_in5, mg_in6;
    id<MTLBuffer> mg_in7, mg_in8, mg_in9;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3, mg_a4, mg_a5, mg_a6, mg_a7;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2;
    BmNucMgProg *mg_prog[4]; // 0=ex1, 1=ex0, 2=l1, 3=l0
}
@end

@implementation BmNucVsState
- (void)dealloc
{
    if (ours_ctx != NULL) bm_gpu_nuclear_free(ours_ctx);
    for (uint32_t l = 0u; l < n_mg; l++) {
        free(mg_lvs[l].cxp); free(mg_lvs[l].cyp); free(mg_lvs[l].czp);
        free(mg_lvs[l].diag); free(mg_lvs[l].u); free(mg_lvs[l].rhs);
        free(mg_lvs[l].res);
    }
    free(b_in0); free(b_in1); free(b_in2); free(b_in3); free(b_in4);
    free(b_in5); free(b_in6); free(b_in7); free(b_in8); free(b_in9);
    free(b_in10);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3); free(b_out4);
    free(b_out5); free(b_out6);
    free(w0); free(w1); free(w2); free(w3); free(w4); free(w5); free(w6);
    free(w7); free(w8); free(w9); free(w10); free(w11); free(w12); free(w13);
    free(w14); free(w15);
    free(dw0); free(dw1); free(iw0);
}
@end

// ---------------------------------------------------------------------------
// Shared 3D 2-Group Galerkin MG + RB-SOR Baseline (gcd10 & vdsp, Pillars 1 & 6)
// ---------------------------------------------------------------------------

static int nvs_build_mg2g(BmNucVsState *st, uint32_t nx, uint32_t ny,
                          uint32_t nz, float dx, float dy, float dz,
                          const float *d_in, const float *sr_in)
{
    st->n_mg = 0u;
    uint32_t lx = nx, ly = ny, lz = nz;
    while (st->n_mg < 6u) {
        nvs_mg_lv *lv = &st->mg_lvs[st->n_mg];
        lv->nx = lx; lv->ny = ly; lv->nz = lz;
        lv->nc = (size_t)lx * ly * lz;
        lv->cxp = (float *)calloc(2u * lv->nc, 4u);
        lv->cyp = (float *)calloc(2u * lv->nc, 4u);
        lv->czp = (float *)calloc(2u * lv->nc, 4u);
        lv->diag = (float *)calloc(2u * lv->nc, 4u);
        lv->u = (float *)calloc(lv->nc, 4u);
        lv->rhs = (float *)calloc(lv->nc, 4u);
        lv->res = (float *)calloc(lv->nc, 4u);
        if (!lv->cxp || !lv->cyp || !lv->czp || !lv->diag || !lv->u ||
            !lv->rhs || !lv->res) {
            return 0;
        }
        st->n_mg++;
        if (lx <= 8u && ly <= 8u && lz <= 8u) break;
        if (lx < 4u || ly < 4u || lz < 4u) break;
        uint32_t nx2 = (lx + 1u) >> 1, ny2 = (ly + 1u) >> 1, nz2 = (lz + 1u) >> 1;
        if (nx2 < 2u || ny2 < 2u || nz2 < 2u) break;
        lx = nx2; ly = ny2; lz = nz2;
    }

    // Level 0 exact harmonic-mean operator (ZERO_FLUX BC: 2*D/h^2)
    {
        nvs_mg_lv *lv = &st->mg_lvs[0];
        size_t xy = (size_t)nx * ny, nc = lv->nc;
        float idx2 = 1.0f / (dx * dx), idy2 = 1.0f / (dy * dy), idz2 = 1.0f / (dz * dz);
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *dg = d_in + g * nc, *srg = sr_in + g * nc;
            float *cxp = lv->cxp + g * nc, *cyp = lv->cyp + g * nc;
            float *czp = lv->czp + g * nc, *diag = lv->diag + g * nc;
            for (uint32_t iz = 0u; iz < nz; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    for (uint32_t ix = 0u; ix < nx; ix++) {
                        size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                        float dc = dg[id];
                        float xp = (ix + 1u < nx) ? (2.0f * dc * dg[id + 1u] / (dc + dg[id + 1u])) * idx2 : 0.0f;
                        float yp = (iy + 1u < ny) ? (2.0f * dc * dg[id + nx] / (dc + dg[id + nx])) * idy2 : 0.0f;
                        float zp = (iz + 1u < nz) ? (2.0f * dc * dg[id + xy] / (dc + dg[id + xy])) * idz2 : 0.0f;
                        float xm = (ix > 0u) ? (2.0f * dc * dg[id - 1u] / (dc + dg[id - 1u])) * idx2 : 0.0f;
                        float ym = (iy > 0u) ? (2.0f * dc * dg[id - nx] / (dc + dg[id - nx])) * idy2 : 0.0f;
                        float zm = (iz > 0u) ? (2.0f * dc * dg[id - xy] / (dc + dg[id - xy])) * idz2 : 0.0f;
                        float bc = 0.0f;
                        if (ix == 0u || ix + 1u == nx) bc += 2.0f * dc * idx2;
                        if (iy == 0u || iy + 1u == ny) bc += 2.0f * dc * idy2;
                        if (iz == 0u || iz + 1u == nz) bc += 2.0f * dc * idz2;
                        cxp[id] = xp; cyp[id] = yp; czp[id] = zp;
                        diag[id] = srg[id] + xm + xp + ym + yp + zm + zp + bc;
                    }
                }
            }
        }
    }
    // Galerkin piecewise-constant coarsening for levels 1..n_mg-1
    for (uint32_t l = 1u; l < st->n_mg; l++) {
        const nvs_mg_lv *lf = &st->mg_lvs[l - 1u];
        nvs_mg_lv *lc = &st->mg_lvs[l];
        size_t xyf = (size_t)lf->nx * lf->ny, xyc = (size_t)lc->nx * lc->ny;
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *fxp = lf->cxp + g * lf->nc, *fyp = lf->cyp + g * lf->nc;
            const float *fzp = lf->czp + g * lf->nc, *fd = lf->diag + g * lf->nc;
            float *cxp = lc->cxp + g * lc->nc, *cyp = lc->cyp + g * lc->nc;
            float *czp = lc->czp + g * lc->nc, *cd = lc->diag + g * lc->nc;
            memset(cxp, 0, lc->nc * 4u); memset(cyp, 0, lc->nc * 4u);
            memset(czp, 0, lc->nc * 4u); memset(cd, 0, lc->nc * 4u);
            for (uint32_t fz = 0u; fz < lf->nz; fz++) {
                uint32_t cz = fz >> 1;
                for (uint32_t fy = 0u; fy < lf->ny; fy++) {
                    uint32_t cy = fy >> 1;
                    for (uint32_t fx = 0u; fx < lf->nx; fx++) {
                        uint32_t cx = fx >> 1;
                        size_t fid = (size_t)fz * xyf + (size_t)fy * lf->nx + fx;
                        size_t cid = (size_t)cz * xyc + (size_t)cy * lc->nx + cx;
                        float xm = fx > 0u ? fxp[fid - 1u] : 0.0f;
                        float ym = fy > 0u ? fyp[fid - lf->nx] : 0.0f;
                        float zm = fz > 0u ? fzp[fid - xyf] : 0.0f;
                        float rs = fd[fid] - (xm + fxp[fid] + ym + fyp[fid] + zm + fzp[fid]);
                        if (rs < 0.0f) rs = 0.0f;
                        cd[cid] += rs;
                        if (fx + 1u < lf->nx && ((fx + 1u) >> 1) != cx) cxp[cid] += fxp[fid];
                        if (fy + 1u < lf->ny && ((fy + 1u) >> 1) != cy) cyp[cid] += fyp[fid];
                        if (fz + 1u < lf->nz && ((fz + 1u) >> 1) != cz) czp[cid] += fzp[fid];
                    }
                }
            }
            for (uint32_t cz = 0u; cz < lc->nz; cz++) {
                for (uint32_t cy = 0u; cy < lc->ny; cy++) {
                    for (uint32_t cx = 0u; cx < lc->nx; cx++) {
                        size_t cid = (size_t)cz * xyc + (size_t)cy * lc->nx + cx;
                        float xm = cx > 0u ? cxp[cid - 1u] : 0.0f;
                        float ym = cy > 0u ? cyp[cid - lc->nx] : 0.0f;
                        float zm = cz > 0u ? czp[cid - xyc] : 0.0f;
                        cd[cid] += xm + cxp[cid] + ym + cyp[cid] + zm + czp[cid];
                    }
                }
            }
        }
    }
    return 1;
}

static void nvs_rbsor_3d(dispatch_queue_t q, const nvs_mg_lv *lv, uint32_t g,
                         const float *rhs, float *u, uint32_t sweeps,
                         float omega)
{
    uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    size_t xy = (size_t)nx * ny, nc = lv->nc;
    const float *cxp = lv->cxp + g * nc, *cyp = lv->cyp + g * nc;
    const float *czp = lv->czp + g * nc, *diag = lv->diag + g * nc;
    float omm1 = 1.0f - omega;
    size_t parts = (nc >= 4096u) ? (nz < NVS_PARTS ? nz : NVS_PARTS) : 1u;
    for (uint32_t s = 0u; s < sweeps; s++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            void (^blk)(size_t) = ^(size_t p) {
                uint32_t z0 = (uint32_t)((nz * p) / parts);
                uint32_t z1 = (uint32_t)((nz * (p + 1u)) / parts);
                for (uint32_t iz = z0; iz < z1; iz++) {
                    size_t zb = (size_t)iz * xy;
                    for (uint32_t iy = 0u; iy < ny; iy++) {
                        size_t rb = zb + (size_t)iy * nx;
                        uint32_t x0 = (col ^ iz ^ iy) & 1u;
                        for (uint32_t ix = x0; ix < nx; ix += 2u) {
                            size_t id = rb + ix;
                            float nb = 0.0f;
                            if (ix > 0u) nb += cxp[id - 1u] * u[id - 1u];
                            if (ix + 1u < nx) nb += cxp[id] * u[id + 1u];
                            if (iy > 0u) nb += cyp[id - nx] * u[id - nx];
                            if (iy + 1u < ny) nb += cyp[id] * u[id + nx];
                            if (iz > 0u) nb += czp[id - xy] * u[id - xy];
                            if (iz + 1u < nz) nb += czp[id] * u[id + xy];
                            u[id] = omm1 * u[id] + omega * ((rhs[id] + nb) / diag[id]);
                        }
                    }
                }
            };
            if (parts > 1u) dispatch_apply(parts, q, blk);
            else blk(0u);
        }
    }
}

static void nvs_mg_vcycle(BmNucVsState *st, uint32_t g, float *u0,
                          const float *rhs0, float omega)
{
    uint32_t n_lv = st->n_mg;
    nvs_rbsor_3d(st->q_gcd, &st->mg_lvs[0], g, rhs0, u0, 2u, omega);
    if (n_lv <= 1u) {
        nvs_rbsor_3d(st->q_gcd, &st->mg_lvs[0], g, rhs0, u0, 2u, omega);
        return;
    }
    for (uint32_t l = 0u; l + 1u < n_lv; l++) {
        const nvs_mg_lv *lf = &st->mg_lvs[l];
        nvs_mg_lv *lc = &st->mg_lvs[l + 1u];
        const float *uf = (l == 0u) ? u0 : lf->u;
        const float *rf = (l == 0u) ? rhs0 : lf->rhs;
        size_t xyf = (size_t)lf->nx * lf->ny, xyc = (size_t)lc->nx * lc->ny;
        const float *cxp = lf->cxp + g * lf->nc, *cyp = lf->cyp + g * lf->nc;
        const float *czp = lf->czp + g * lf->nc, *diag = lf->diag + g * lf->nc;
        memset(lc->rhs, 0, lc->nc * 4u);
        memset(lc->u, 0, lc->nc * 4u);
        for (uint32_t fz = 0u; fz < lf->nz; fz++) {
            uint32_t cz = fz >> 1;
            for (uint32_t fy = 0u; fy < lf->ny; fy++) {
                uint32_t cy = fy >> 1;
                for (uint32_t fx = 0u; fx < lf->nx; fx++) {
                    size_t fid = (size_t)fz * xyf + (size_t)fy * lf->nx + fx;
                    float nb = 0.0f;
                    if (fx > 0u) nb += cxp[fid - 1u] * uf[fid - 1u];
                    if (fx + 1u < lf->nx) nb += cxp[fid] * uf[fid + 1u];
                    if (fy > 0u) nb += cyp[fid - lf->nx] * uf[fid - lf->nx];
                    if (fy + 1u < lf->ny) nb += cyp[fid] * uf[fid + lf->nx];
                    if (fz > 0u) nb += czp[fid - xyf] * uf[fid - xyf];
                    if (fz + 1u < lf->nz) nb += czp[fid] * uf[fid + xyf];
                    size_t cid = (size_t)cz * xyc + (size_t)cy * lc->nx + (fx >> 1);
                    lc->rhs[cid] += rf[fid] - (diag[fid] * uf[fid] - nb);
                }
            }
        }
        if (l + 1u < n_lv - 1u) {
            nvs_rbsor_3d(st->q_gcd, lc, g, lc->rhs, lc->u, 2u, omega);
        }
    }
    nvs_rbsor_3d(st->q_gcd, &st->mg_lvs[n_lv - 1u], g,
                 st->mg_lvs[n_lv - 1u].rhs, st->mg_lvs[n_lv - 1u].u, 16u, omega);
    for (uint32_t l = n_lv - 1u; l > 0u; l--) {
        const nvs_mg_lv *lc = &st->mg_lvs[l];
        nvs_mg_lv *lf = &st->mg_lvs[l - 1u];
        float *uf = (l - 1u == 0u) ? u0 : lf->u;
        const float *rf = (l - 1u == 0u) ? rhs0 : lf->rhs;
        size_t xyf = (size_t)lf->nx * lf->ny, xyc = (size_t)lc->nx * lc->ny;
        for (uint32_t fz = 0u; fz < lf->nz; fz++) {
            uint32_t cz = fz >> 1;
            for (uint32_t fy = 0u; fy < lf->ny; fy++) {
                uint32_t cy = fy >> 1;
                for (uint32_t fx = 0u; fx < lf->nx; fx++) {
                    size_t fid = (size_t)fz * xyf + (size_t)fy * lf->nx + fx;
                    uf[fid] += lc->u[(size_t)cz * xyc + (size_t)cy * lc->nx + (fx >> 1)];
                }
            }
        }
        nvs_rbsor_3d(st->q_gcd, lf, g, rf, uf, 2u, omega);
    }
}

static bm_status base_diff3d_cpu(BmNucVsState *st, int use_vdsp)
{
    uint32_t nx = st->p_diff.nx, ny = st->p_diff.ny, nz = st->p_diff.nz;
    size_t nc = (size_t)nx * ny * nz, gnc = 2u * nc;
    const float *nsf = st->b_in2, *ss = st->b_in3, *chi = st->b_in4, *pinit = st->b_in5;
    float *phi = st->b_out0, *pwr = st->b_out1, *kout = st->b_out2;
    float *sf_cur = st->w0, *sf_new = st->w1, *rhs = st->w2;
    memcpy(phi, pinit, gnc * 4u);
    float norm2 = 0.0f;
    if (use_vdsp) vDSP_svesq(phi, 1, &norm2, (vDSP_Length)gnc);
    else { double s = 0.0; for (size_t i = 0u; i < gnc; i++) s += (double)phi[i] * phi[i]; norm2 = (float)s; }
    float inv_rms = 1.0f / sqrtf(norm2 / (float)gnc);
    if (use_vdsp) vDSP_vsmul(phi, 1, &inv_rms, phi, 1, (vDSP_Length)gnc);
    else for (size_t i = 0u; i < gnc; i++) phi[i] *= inv_rms;

    double keff = 1.0, sf_sum = 0.0;
    if (use_vdsp) {
        vDSP_vmul(nsf, 1, phi, 1, sf_cur, 1, (vDSP_Length)nc);
        vDSP_vma(nsf + nc, 1, phi + nc, 1, sf_cur, 1, sf_cur, 1, (vDSP_Length)nc);
        float fs = 0.0f; vDSP_sve(sf_cur, 1, &fs, (vDSP_Length)nc); sf_sum = (double)fs;
    } else {
        for (size_t c = 0u; c < nc; c++) {
            float s = nsf[c] * phi[c] + nsf[nc + c] * phi[nc + c];
            sf_cur[c] = s; sf_sum += (double)s;
        }
    }

    for (uint32_t it = 0u; it < st->p_diff.max_outer; it++) {
        float inv_k = (float)(1.0 / keff);
        for (uint32_t g = 0u; g < 2u; g++) {
            float cg = chi[g] * inv_k;
            uint32_t gp = 1u - g;
            const float *ss_g = ss + (gp * 2u + g) * nc;
            if (use_vdsp) {
                vDSP_vsmul(sf_cur, 1, &cg, rhs, 1, (vDSP_Length)nc);
                vDSP_vma(ss_g, 1, phi + gp * nc, 1, rhs, 1, rhs, 1, (vDSP_Length)nc);
            } else {
                for (size_t c = 0u; c < nc; c++) rhs[c] = cg * sf_cur[c] + ss_g[c] * phi[gp * nc + c];
            }
            nvs_mg_vcycle(st, g, phi + g * nc, rhs, st->p_diff.omega);
        }
        double sn = 0.0, p2 = 0.0;
        if (use_vdsp) {
            vDSP_vmul(nsf, 1, phi, 1, sf_new, 1, (vDSP_Length)nc);
            vDSP_vma(nsf + nc, 1, phi + nc, 1, sf_new, 1, sf_new, 1, (vDSP_Length)nc);
            float fsn = 0.0f, fp2 = 0.0f;
            vDSP_sve(sf_new, 1, &fsn, (vDSP_Length)nc);
            vDSP_svesq(phi, 1, &fp2, (vDSP_Length)gnc);
            sn = (double)fsn; p2 = (double)fp2;
        } else {
            for (size_t c = 0u; c < nc; c++) {
                float p0 = phi[c], p1 = phi[nc + c];
                float s = nsf[c] * p0 + nsf[nc + c] * p1;
                sf_new[c] = s; sn += (double)s; p2 += (double)p0 * p0 + (double)p1 * p1;
            }
        }
        double kn = keff * (sn / sf_sum);
        double krel = fabs(kn - keff) / fabs(kn);
        float ir = (float)(1.0 / sqrt(p2 / (double)gnc));
        if (use_vdsp) {
            vDSP_vsmul(phi, 1, &ir, phi, 1, (vDSP_Length)gnc);
            vDSP_vsmul(sf_new, 1, &ir, sf_cur, 1, (vDSP_Length)nc);
            float fs = 0.0f; vDSP_sve(sf_cur, 1, &fs, (vDSP_Length)nc); sf_sum = (double)fs;
        } else {
            for (size_t i = 0u; i < gnc; i++) phi[i] *= ir;
            sf_sum = 0.0;
            for (size_t c = 0u; c < nc; c++) { sf_cur[c] = sf_new[c] * ir; sf_sum += (double)sf_cur[c]; }
        }
        keff = kn;
        if (it >= 4u && krel <= (double)st->p_diff.tol * 0.25) break;
    }
    memcpy(pwr, sf_cur, nc * 4u);
    kout[0] = (float)keff;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Baselines: Accelerate $NEWLAPACK cgesv_ + 10c GCD & Zero-Malloc GCD
// ---------------------------------------------------------------------------

static bm_status base_deplete_cpu(BmNucVsState *st, int use_lapack)
{
    uint32_t B = st->p_dep.batch, M = st->p_dep.n_nuclides;
    size_t m2 = (size_t)M * M;
    float dt = st->p_dep.dt;
    const float *n0_in = st->b_in0, *a_in = st->b_in1;
    float *n_out = st->b_out0, *tot_out = st->b_out1;

    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * p) / NVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (p + 1u)) / NVS_PARTS);
        if (use_lapack) {
            // Complex column-major scratch per thread: [2*m2 + 2*M] floats + M ints
            float *ws = st->w0 + p * st->thr_stride;
            __LAPACK_int *ipiv = st->iw0 + p * M;
            float *mat_f = ws;
            float *rhs_f = ws + 2u * m2;
            __LAPACK_int n_m = (__LAPACK_int)M, nrhs = 1, info = 0;
            for (uint32_t b = b0; b < b1; b++) {
                const float *nb = n0_in + (size_t)b * M;
                const float *ab = a_in + (size_t)b * m2;
                double acc[64];
                for (uint32_t i = 0u; i < M; i++) acc[i] = k_nvs_cram_a0 * (double)nb[i];
                for (uint32_t pole = 0u; pole < 8u; pole++) {
                    float thr = (float)k_nvs_cram_thr[pole], thi = (float)k_nvs_cram_thi[pole];
                    // Column-major fill for LAPACK cgesv_
                    for (uint32_t c = 0u; c < M; c++) {
                        for (uint32_t r = 0u; r < M; r++) {
                            float v = ab[(size_t)r * M + c] * dt;
                            size_t idx = ((size_t)c * M + r) * 2u;
                            mat_f[idx] = (r == c) ? (v - thr) : v;
                            mat_f[idx + 1u] = (r == c) ? (-thi) : 0.0f;
                        }
                        rhs_f[(size_t)c * 2u] = nb[c];
                        rhs_f[(size_t)c * 2u + 1u] = 0.0f;
                    }
                    cgesv_(&n_m, &nrhs, (__LAPACK_float_complex *)(void *)mat_f,
                           &n_m, ipiv, (__LAPACK_float_complex *)(void *)rhs_f,
                           &n_m, &info);
                    double ar = k_nvs_cram_alr[pole], ai = k_nvs_cram_ali[pole];
                    for (uint32_t i = 0u; i < M; i++) {
                        acc[i] += 2.0 * (ar * (double)rhs_f[(size_t)i * 2u] -
                                         ai * (double)rhs_f[(size_t)i * 2u + 1u]);
                    }
                }
                double zsum = 0.0;
                for (uint32_t i = 0u; i < M; i++) {
                    float v = (float)acc[i];
                    n_out[(size_t)b * M + i] = v;
                    zsum += (double)v;
                }
                tot_out[b] = (float)zsum;
            }
        } else {
            double *dws = st->dw0 + p * (2u * m2 + 2u * M);
            double *mr = dws, *mi = dws + m2, *br = dws + 2u * m2, *bi = dws + 2u * m2 + M;
            for (uint32_t b = b0; b < b1; b++) {
                const float *nb = n0_in + (size_t)b * M;
                const float *ab = a_in + (size_t)b * m2;
                double acc[64];
                for (uint32_t i = 0u; i < M; i++) acc[i] = k_nvs_cram_a0 * (double)nb[i];
                for (uint32_t pole = 0u; pole < 8u; pole++) {
                    double thr = k_nvs_cram_thr[pole], thi = k_nvs_cram_thi[pole];
                    for (uint32_t r = 0u; r < M; r++) {
                        for (uint32_t c = 0u; c < M; c++) {
                            double v = (double)ab[(size_t)r * M + c] * (double)dt;
                            mr[(size_t)r * M + c] = (r == c) ? (v - thr) : v;
                            mi[(size_t)r * M + c] = (r == c) ? (-thi) : 0.0;
                        }
                        br[r] = (double)nb[r]; bi[r] = 0.0;
                    }
                    for (uint32_t k = 0u; k < M; k++) {
                        uint32_t piv = k;
                        double best = mr[k * M + k] * mr[k * M + k] + mi[k * M + k] * mi[k * M + k];
                        for (uint32_t i = k + 1u; i < M; i++) {
                            double a2 = mr[i * M + k] * mr[i * M + k] + mi[i * M + k] * mi[i * M + k];
                            if (a2 > best) { best = a2; piv = i; }
                        }
                        if (piv != k) {
                            for (uint32_t j = k; j < M; j++) {
                                double tr = mr[k * M + j]; mr[k * M + j] = mr[piv * M + j]; mr[piv * M + j] = tr;
                                double ti = mi[k * M + j]; mi[k * M + j] = mi[piv * M + j]; mi[piv * M + j] = ti;
                            }
                            double tr = br[k]; br[k] = br[piv]; br[piv] = tr;
                            double ti = bi[k]; bi[k] = bi[piv]; bi[piv] = ti;
                        }
                        double pr = mr[k * M + k], pi = mi[k * M + k], pd = pr * pr + pi * pi;
                        double ipr = pr / pd, ipi = -pi / pd;
                        for (uint32_t i = k + 1u; i < M; i++) {
                            double vr = mr[i * M + k], vi = mi[i * M + k];
                            double lr = vr * ipr - vi * ipi, li = vr * ipi + vi * ipr;
                            for (uint32_t j = k + 1u; j < M; j++) {
                                double ur = mr[k * M + j], ui = mi[k * M + j];
                                mr[i * M + j] -= lr * ur - li * ui;
                                mi[i * M + j] -= lr * ui + li * ur;
                            }
                            br[i] -= lr * br[k] - li * bi[k];
                            bi[i] -= lr * bi[k] + li * br[k];
                        }
                    }
                    for (uint32_t kk = M; kk > 0u; kk--) {
                        uint32_t k = kk - 1u;
                        double sr = br[k], si = bi[k];
                        for (uint32_t j = k + 1u; j < M; j++) {
                            double ur = mr[k * M + j], ui = mi[k * M + j];
                            sr -= ur * br[j] - ui * bi[j];
                            si -= ur * bi[j] + ui * br[j];
                        }
                        double pr = mr[k * M + k], pi = mi[k * M + k], pd = pr * pr + pi * pi;
                        br[k] = (sr * pr + si * pi) / pd;
                        bi[k] = (si * pr - sr * pi) / pd;
                    }
                    double ar = k_nvs_cram_alr[pole], ai = k_nvs_cram_ali[pole];
                    for (uint32_t i = 0u; i < M; i++) acc[i] += 2.0 * (ar * br[i] - ai * bi[i]);
                }
                double zsum = 0.0;
                for (uint32_t i = 0u; i < M; i++) {
                    float v = (float)acc[i];
                    n_out[(size_t)b * M + i] = v;
                    zsum += (double)v;
                }
                tot_out[b] = (float)zsum;
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Baselines: Accelerate vForce + 10c GCD & Zero-Malloc 10c GCD
// ---------------------------------------------------------------------------

static inline void nvs_kin_newton(double bn, const double bC[6], double bT,
                                  double hs, double rho_e, const double beta[6],
                                  const double lam[6], double inv_lam,
                                  double aD, double kap_m, double hc_m,
                                  double t_ref, double sq_t0,
                                  double *n_io, double C_io[6], double *dT_io)
{
    double nv = *n_io, dT = *dT_io;
    double c_sum = 0.0, d_inv[6];
    for (int i = 0; i < 6; i++) {
        double di = 1.0 / (1.0 + hs * lam[i]);
        d_inv[i] = di;
        c_sum += beta[i] * di;
    }
    double aT = 1.0 + hs * hc_m;
    double inv_aT = 1.0 / aT;
    double c_nT = hs * kap_m;
    for (int it = 0; it < 6; it++) {
        double T = t_ref + dT;
        if (T < 1.0) T = 1.0;
        double sqT = sqrt(T);
        double rho = rho_e + aD * (dT / (sqT + sq_t0));
        double dr_dT = 0.5 * aD / sqT;
        double f_sum = 0.0;
        for (int i = 0; i < 6; i++) {
            C_io[i] = (bC[i] + hs * (beta[i] * inv_lam) * nv) * d_inv[i];
            f_sum += lam[i] * C_io[i];
        }
        double b_tot = 0.0;
        for (int i = 0; i < 6; i++) b_tot += beta[i];
        double Fn = nv - bn - hs * (((rho - b_tot) * inv_lam) * nv + f_sum);
        double FT = aT * dT - c_nT * nv - bT;
        if (fabs(Fn) <= 1e-10 * (fabs(nv) + 1.0) &&
            fabs(FT) <= 1e-10 * (fabs(dT) + 1.0)) break;
        double Jnn = 1.0 - hs * (rho - c_sum) * inv_lam;
        double JnT = -hs * inv_lam * dr_dT * nv;
        double schur = Jnn + JnT * (c_nT * inv_aT);
        double dn = -(Fn - JnT * (FT * inv_aT)) / schur;
        double ddT = -(FT - c_nT * dn) * inv_aT;
        nv += dn; dT += ddT;
        if (nv < 0.0) nv = 0.0;
        if (t_ref + dT < 1.0) dT = 1.0 - t_ref;
    }
    for (int i = 0; i < 6; i++) C_io[i] = (bC[i] + hs * (beta[i] * inv_lam) * nv) * d_inv[i];
    *n_io = nv; *dT_io = dT;
}

static bm_status base_kinetics_cpu(BmNucVsState *st, int use_vforce)
{
    uint32_t B = st->p_kin.batch, nt = st->p_kin.n_steps;
    double dt = (double)st->p_kin.dt, inv_lam = 1.0 / (double)st->p_kin.lambda_gen;
    double aD = (double)st->p_kin.alpha_doppler, kap = (double)st->p_kin.kappa_power;
    double kap_m = kap / (double)st->p_kin.heat_cap;
    double hc_m = (double)st->p_kin.h_cool / (double)st->p_kin.heat_cap;
    double t_ref = (double)st->p_kin.t_ref, sq_t0 = sqrt(t_ref);
    double gam = 2.0 - sqrt(2.0), hs0 = 0.5 * gam * dt;
    double w1 = (1.0 - gam) / (2.0 - gam), w0 = (1.0 - w1) / gam;
    double h2 = (2.0 / 3.0) * dt;
    double beta_arr[6], lam_arr[6];
    for (int i = 0; i < 6; i++) { beta_arr[i] = (double)st->b_in1[i]; lam_arr[i] = (double)st->b_in2[i]; }
    const double *beta = beta_arr, *lam = lam_arr;
    const float *y0 = st->b_in0, *rp = st->b_in3;
    float *yout = st->b_out0, *pkout = st->b_out1, *enout = st->b_out2;

    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * p) / NVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (p + 1u)) / NVS_PARTS);
        if (!use_vforce) {
            for (uint32_t b = b0; b < b1; b++) {
                double nv = (double)y0[b * 8u], dT = (double)y0[b * 8u + 7u] - t_ref;
                double C[6];
                for (int i = 0; i < 6; i++) C[i] = (beta[i] * inv_lam / lam[i]) * nv;
                double r0 = rp[b * 4u], rr = rp[b * 4u + 1u], tr = rp[b * 4u + 2u];
                double n_prev = nv, dT_prev = dT, C_prev[6];
                for (int i = 0; i < 6; i++) C_prev[i] = C[i];
                double pk = nv, en = 0.0, e_prev = 0.0;
                // Step 0: TR-BDF2
                double rg = r0 + rr * (gam * dt < tr ? gam * dt : tr);
                double r1 = r0 + rr * (dt < tr ? dt : tr);
                double T0 = t_ref + dT;
                double rho0 = r0 + aD * (dT / (sqrt(T0) + sq_t0));
                double btot = beta[0] + beta[1] + beta[2] + beta[3] + beta[4] + beta[5];
                double f0 = 0.0; for (int i = 0; i < 6; i++) f0 += lam[i] * C[i];
                double bn = nv + hs0 * (((rho0 - btot) * inv_lam) * nv + f0);
                double bC[6];
                for (int i = 0; i < 6; i++) bC[i] = C[i] + hs0 * ((beta[i] * inv_lam) * nv - lam[i] * C[i]);
                double bT = dT + hs0 * (kap_m * nv - hc_m * dT);
                double ng = nv, dTg = dT, Cg[6];
                for (int i = 0; i < 6; i++) Cg[i] = C[i];
                nvs_kin_newton(bn, bC, bT, hs0, rg, beta, lam, inv_lam, aD, kap_m, hc_m, t_ref, sq_t0, &ng, Cg, &dTg);
                double eg = hs0 * kap * (nv + ng);
                double bn2 = w0 * ng + (1.0 - w0) * nv;
                double bT2 = w0 * dTg + (1.0 - w0) * dT;
                for (int i = 0; i < 6; i++) bC[i] = w0 * Cg[i] + (1.0 - w0) * C[i];
                nv = ng; dT = dTg; for (int i = 0; i < 6; i++) C[i] = Cg[i];
                nvs_kin_newton(bn2, bC, bT2, w1 * dt, r1, beta, lam, inv_lam, aD, kap_m, hc_m, t_ref, sq_t0, &nv, C, &dT);
                en = w0 * eg + (1.0 - w0) * 0.0 + (w1 * dt) * kap * nv;
                if (nv > pk) pk = nv;
                for (uint32_t s = 1u; s < nt; s++) {
                    double t = (double)(s + 1u) * dt;
                    double re = r0 + rr * (t < tr ? t : tr);
                    double bns = (4.0 / 3.0) * nv - (1.0 / 3.0) * n_prev;
                    double bTs = (4.0 / 3.0) * dT - (1.0 / 3.0) * dT_prev;
                    for (int i = 0; i < 6; i++) bC[i] = (4.0 / 3.0) * C[i] - (1.0 / 3.0) * C_prev[i];
                    n_prev = nv; dT_prev = dT; for (int i = 0; i < 6; i++) C_prev[i] = C[i];
                    nvs_kin_newton(bns, bC, bTs, h2, re, beta, lam, inv_lam, aD, kap_m, hc_m, t_ref, sq_t0, &nv, C, &dT);
                    double en_new = (4.0 / 3.0) * en - (1.0 / 3.0) * e_prev + h2 * kap * nv;
                    e_prev = en; en = en_new;
                    if (nv > pk) pk = nv;
                }
                yout[b * 8u] = (float)nv;
                for (int i = 0; i < 6; i++) yout[b * 8u + 1u + i] = (float)C[i];
                yout[b * 8u + 7u] = (float)(t_ref + dT);
                pkout[b] = (float)pk; enout[b] = (float)en;
            }
        } else {
            // Vectorized 64-case tiles using Accelerate vForce vvsqrtf
            float *tw = st->w0 + p * st->thr_stride;
            float *vn = tw, *vdT = tw + 64, *vnp = tw + 128, *vdTp = tw + 192;
            float *vpk = tw + 256, *ven = tw + 320, *vep = tw + 384;
            float *vT = tw + 448, *vsq = tw + 512, *vbn = tw + 576, *vbT = tw + 640;
            float *vC = tw + 704, *vCp = tw + 1088, *vbC = tw + 1472;
            float f_btot = (float)(beta[0] + beta[1] + beta[2] + beta[3] + beta[4] + beta[5]);
            float f_il = (float)inv_lam, f_aD = (float)aD, f_km = (float)kap_m, f_hm = (float)hc_m;
            float f_tref = (float)t_ref, f_sq0 = (float)sq_t0, f_kap = (float)kap;
            float f_h2 = (float)h2, f_aT = 1.0f + f_h2 * f_hm, f_iaT = 1.0f / f_aT, f_cnT = f_h2 * f_km;
            float f_di[6], f_csum = 0.0f;
            for (int i = 0; i < 6; i++) { f_di[i] = 1.0f / (1.0f + f_h2 * (float)lam[i]); f_csum += (float)beta[i] * f_di[i]; }
            for (uint32_t tb = b0; tb < b1; tb += 64u) {
                int cnt = (int)((tb + 64u <= b1) ? 64u : (b1 - tb));
                // Step 0 via exact TR-BDF2 per case
                for (int k = 0; k < cnt; k++) {
                    uint32_t b = tb + (uint32_t)k;
                    double nv = y0[b * 8u], dT = y0[b * 8u + 7u] - t_ref, C[6], Cg[6];
                    for (int i = 0; i < 6; i++) C[i] = (beta[i] * inv_lam / lam[i]) * nv;
                    double r0 = rp[b * 4u], rr = rp[b * 4u + 1u], tr = rp[b * 4u + 2u];
                    vnp[k] = (float)nv; vdTp[k] = (float)dT;
                    for (int i = 0; i < 6; i++) vCp[i * 64 + k] = (float)C[i];
                    double rg = r0 + rr * (gam * dt < tr ? gam * dt : tr);
                    double r1 = r0 + rr * (dt < tr ? dt : tr);
                    double rho0 = r0 + aD * (dT / (sqrt(t_ref + dT) + sq_t0));
                    double f0 = 0.0; for (int i = 0; i < 6; i++) f0 += lam[i] * C[i];
                    double bn = nv + hs0 * (((rho0 - f_btot) * inv_lam) * nv + f0);
                    double bC[6]; for (int i = 0; i < 6; i++) bC[i] = C[i] + hs0 * ((beta[i] * inv_lam) * nv - lam[i] * C[i]);
                    double bT = dT + hs0 * (kap_m * nv - hc_m * dT);
                    double ng = nv, dTg = dT; for (int i = 0; i < 6; i++) Cg[i] = C[i];
                    nvs_kin_newton(bn, bC, bT, hs0, rg, beta, lam, inv_lam, aD, kap_m, hc_m, t_ref, sq_t0, &ng, Cg, &dTg);
                    double eg = hs0 * kap * (nv + ng);
                    double bn2 = w0 * ng + (1.0 - w0) * nv, bT2 = w0 * dTg + (1.0 - w0) * dT;
                    for (int i = 0; i < 6; i++) bC[i] = w0 * Cg[i] + (1.0 - w0) * C[i];
                    nv = ng; dT = dTg; for (int i = 0; i < 6; i++) C[i] = Cg[i];
                    nvs_kin_newton(bn2, bC, bT2, w1 * dt, r1, beta, lam, inv_lam, aD, kap_m, hc_m, t_ref, sq_t0, &nv, C, &dT);
                    vn[k] = (float)nv; vdT[k] = (float)dT;
                    for (int i = 0; i < 6; i++) vC[i * 64 + k] = (float)C[i];
                    vpk[k] = (float)(nv > y0[b * 8u] ? nv : y0[b * 8u]);
                    vep[k] = 0.0f; ven[k] = (float)(w0 * eg + (w1 * dt) * kap * nv);
                }
                for (uint32_t s = 1u; s < nt; s++) {
                    float t = (float)(s + 1u) * (float)dt;
                    for (int k = 0; k < cnt; k++) {
                        vbn[k] = (4.0f / 3.0f) * vn[k] - (1.0f / 3.0f) * vnp[k];
                        vbT[k] = (4.0f / 3.0f) * vdT[k] - (1.0f / 3.0f) * vdTp[k];
                        vnp[k] = vn[k]; vdTp[k] = vdT[k];
                        for (int i = 0; i < 6; i++) {
                            vbC[i * 64 + k] = (4.0f / 3.0f) * vC[i * 64 + k] - (1.0f / 3.0f) * vCp[i * 64 + k];
                            vCp[i * 64 + k] = vC[i * 64 + k];
                        }
                    }
                    for (int it = 0; it < 4; it++) {
                        for (int k = 0; k < cnt; k++) { float T = f_tref + vdT[k]; vT[k] = T > 1.0f ? T : 1.0f; }
                        vvsqrtf(vsq, vT, &cnt);
                        for (int k = 0; k < cnt; k++) {
                            uint32_t b = tb + (uint32_t)k;
                            float re = rp[b * 4u] + rp[b * 4u + 1u] * (t < rp[b * 4u + 2u] ? t : rp[b * 4u + 2u]);
                            float rho = re + f_aD * (vdT[k] / (vsq[k] + f_sq0));
                            float dr = 0.5f * f_aD / vsq[k];
                            float fsum = 0.0f;
                            for (int i = 0; i < 6; i++) {
                                float ci = (vbC[i * 64 + k] + f_h2 * ((float)beta[i] * f_il) * vn[k]) * f_di[i];
                                vC[i * 64 + k] = ci; fsum += (float)lam[i] * ci;
                            }
                            float Fn = vn[k] - vbn[k] - f_h2 * (((rho - f_btot) * f_il) * vn[k] + fsum);
                            float FT = f_aT * vdT[k] - f_cnT * vn[k] - vbT[k];
                            float Jnn = 1.0f - f_h2 * (rho - f_csum) * f_il;
                            float JnT = -f_h2 * f_il * dr * vn[k];
                            float dn = -(Fn - JnT * (FT * f_iaT)) / (Jnn + JnT * (f_cnT * f_iaT));
                            float ddT = -(FT - f_cnT * dn) * f_iaT;
                            vn[k] += dn; vdT[k] += ddT;
                            if (vn[k] < 0.0f) vn[k] = 0.0f;
                            if (f_tref + vdT[k] < 1.0f) vdT[k] = 1.0f - f_tref;
                        }
                    }
                    for (int k = 0; k < cnt; k++) {
                        for (int i = 0; i < 6; i++) vC[i * 64 + k] = (vbC[i * 64 + k] + f_h2 * ((float)beta[i] * f_il) * vn[k]) * f_di[i];
                        float en_n = (4.0f / 3.0f) * ven[k] - (1.0f / 3.0f) * vep[k] + f_h2 * f_kap * vn[k];
                        vep[k] = ven[k]; ven[k] = en_n;
                        if (vn[k] > vpk[k]) vpk[k] = vn[k];
                    }
                }
                for (int k = 0; k < cnt; k++) {
                    uint32_t b = tb + (uint32_t)k;
                    yout[b * 8u] = vn[k];
                    for (int i = 0; i < 6; i++) yout[b * 8u + 1u + i] = vC[i * 64 + k];
                    yout[b * 8u + 7u] = f_tref + vdT[k];
                    pkout[b] = vpk[k]; enout[b] = ven[k];
                }
            }
        }
    });
    return BM_OK;
}


// ---------------------------------------------------------------------------
// Pillar 4 Baselines: Zero-Malloc 10c GCD & Accelerate vDSP NEM + odCMFD
// ---------------------------------------------------------------------------

static inline float nvs_nem_dt(float dL, float dR, float fL, float fR, float h, float od)
{
    float dm = dL > dR ? dL : dR;
    float rL = dL / dm, rR = dR / dm;
    return od * (2.0f * rL * dR) / (h * (rL * fR + rR * fL));
}

static inline float nvs_nem_adf(const float *adf, uint32_t g, uint32_t f, size_t id, size_t nn)
{
    return adf ? adf[((size_t)g * 6u + f) * nn + id] : 1.0f;
}

static void nvs_nem_compute_j(BmNucVsState *st, float od, const float *phi,
                              const float *dhx, const float *dhy, const float *dhz,
                              float *jx, float *jy, float *jz)
{
    uint32_t nx = st->p_nem.nx, ny = st->p_nem.ny, nz = st->p_nem.nz;
    size_t xy = (size_t)nx * ny, nn = xy * nz;
    size_t nfx = (size_t)(nx + 1u) * ny * nz, nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);
    float hx = st->p_nem.hx, hy = st->p_nem.hy, hz = st->p_nem.hz;
    const float *d = st->b_in0, *adf = st->b_in4;

    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
        uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *dg = d + g * nn, *pg = phi + g * nn;
            const float *hx_g = dhx + g * nfx, *hy_g = dhy + g * nfy;
            float *jxg = jx + g * nfx, *jyg = jy + g * nfy;
            for (uint32_t iz = z0; iz < z1; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    size_t rb = (size_t)iz * xy + (size_t)iy * nx;
                    size_t fb = ((size_t)iz * ny + iy) * (nx + 1u);
                    jxg[fb] = -(od * (2.0f * dg[rb] / hx) + hx_g[fb]) * pg[rb];
                    for (uint32_t ix = 1u; ix < nx; ix++) {
                        size_t iL = rb + ix - 1u, iR = rb + ix;
                        float fL = nvs_nem_adf(adf, g, 1u, iL, nn), fR = nvs_nem_adf(adf, g, 0u, iR, nn);
                        float dt = nvs_nem_dt(dg[iL], dg[iR], fL, fR, hx, od);
                        float pL = fL * pg[iL], pR = fR * pg[iR];
                        jxg[fb + ix] = -dt * (pR - pL) + hx_g[fb + ix] * (pR + pL);
                    }
                    size_t iE = rb + nx - 1u;
                    jxg[fb + nx] = (od * (2.0f * dg[iE] / hx) + hx_g[fb + nx]) * pg[iE];
                }
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t i0 = (size_t)iz * xy + ix, f0 = (size_t)iz * (ny + 1u) * nx + ix;
                    jyg[f0] = -(od * (2.0f * dg[i0] / hy) + hy_g[f0]) * pg[i0];
                    for (uint32_t iy = 1u; iy < ny; iy++) {
                        size_t iL = (size_t)iz * xy + (size_t)(iy - 1u) * nx + ix, iR = iL + nx;
                        size_t fi = ((size_t)iz * (ny + 1u) + iy) * nx + ix;
                        float fL = nvs_nem_adf(adf, g, 3u, iL, nn), fR = nvs_nem_adf(adf, g, 2u, iR, nn);
                        float dt = nvs_nem_dt(dg[iL], dg[iR], fL, fR, hy, od);
                        float pL = fL * pg[iL], pR = fR * pg[iR];
                        jyg[fi] = -dt * (pR - pL) + hy_g[fi] * (pR + pL);
                    }
                    size_t iE = (size_t)iz * xy + (size_t)(ny - 1u) * nx + ix;
                    size_t fE = ((size_t)iz * (ny + 1u) + ny) * nx + ix;
                    jyg[fE] = (od * (2.0f * dg[iE] / hy) + hy_g[fE]) * pg[iE];
                }
            }
        }
    });
    for (uint32_t g = 0u; g < 2u; g++) {
        const float *dg = d + g * nn, *pg = phi + g * nn, *hz_g = dhz + g * nfz;
        float *jzg = jz + g * nfz;
        for (size_t i = 0u; i < xy; i++) jzg[i] = -(od * (2.0f * dg[i] / hz) + hz_g[i]) * pg[i];
        dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
            uint32_t z0 = 1u + (uint32_t)(((nz - 1u) * p) / NVS_PARTS);
            uint32_t z1 = 1u + (uint32_t)(((nz - 1u) * (p + 1u)) / NVS_PARTS);
            for (uint32_t iz = z0; iz < z1; iz++) {
                for (size_t ij = 0u; ij < xy; ij++) {
                    size_t iL = (size_t)(iz - 1u) * xy + ij, iR = iL + xy;
                    float fL = nvs_nem_adf(adf, g, 5u, iL, nn), fR = nvs_nem_adf(adf, g, 4u, iR, nn);
                    float dt = nvs_nem_dt(dg[iL], dg[iR], fL, fR, hz, od);
                    float pL = fL * pg[iL], pR = fR * pg[iR];
                    jzg[iR] = -dt * (pR - pL) + hz_g[iR] * (pR + pL);
                }
            }
        });
        for (size_t i = 0u; i < xy; i++) {
            size_t iE = (size_t)(nz - 1u) * xy + i;
            jzg[(size_t)nz * xy + i] = (od * (2.0f * dg[iE] / hz) + hz_g[(size_t)nz * xy + i]) * pg[iE];
        }
    }
}

static void nvs_nem_axis(BmNucVsState *st, uint32_t ax, double keff,
                         const float *phi, const float *lperp,
                         float *ps_m, float *ps_p, float *ps_m2, float *ps_p2,
                         float *a3, float *a4, float *j_ax, float *dh_ax)
{
    uint32_t nx = st->p_nem.nx, ny = st->p_nem.ny, nz = st->p_nem.nz;
    size_t xy = (size_t)nx * ny, nn = xy * nz;
    size_t stride = (ax == 0u) ? 1u : (ax == 1u ? (size_t)nx : xy);
    uint32_t n_ax = (ax == 0u) ? nx : (ax == 1u ? ny : nz);
    float h = (ax == 0u) ? st->p_nem.hx : (ax == 1u ? st->p_nem.hy : st->p_nem.hz);
    float inv_h = 1.0f / h, inv_h2 = inv_h * inv_h, inv_k = (float)(1.0 / keff);
    uint32_t f_lo = ax * 2u, f_hi = ax * 2u + 1u;
    const float *d = st->b_in0, *sr = st->b_in1, *nsf = st->b_in2, *s12 = st->b_in3, *adf = st->b_in4;
    float chi1 = st->p_nem.chi1, chi2 = st->p_nem.chi2;

    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
        uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *pg = phi + g * nn, *dg = d + g * nn;
            float *pm = ps_m + g * nn, *pp = ps_p + g * nn;
            for (uint32_t iz = z0; iz < z1; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    for (uint32_t ix = 0u; ix < nx; ix++) {
                        size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                        uint32_t ia = (ax == 0u) ? ix : (ax == 1u ? iy : iz);
                        if (ia > 0u) {
                            size_t iL = id - stride;
                            float fL = nvs_nem_adf(adf, g, f_hi, iL, nn), fR = nvs_nem_adf(adf, g, f_lo, id, nn);
                            float het = (dg[iL] * pg[iL] + dg[id] * pg[id]) / (dg[iL] / fL + dg[id] / fR);
                            pm[id] = het / fR;
                        } else pm[id] = 0.0f;
                        if (ia + 1u < n_ax) {
                            size_t iR = id + stride;
                            float fL = nvs_nem_adf(adf, g, f_hi, id, nn), fR = nvs_nem_adf(adf, g, f_lo, iR, nn);
                            float het = (dg[id] * pg[id] + dg[iR] * pg[iR]) / (dg[id] / fL + dg[iR] / fR);
                            pp[id] = het / fL;
                        } else pp[id] = 0.0f;
                    }
                }
            }
        }
    });

    for (int om = 0; om < 3; om++) {
        dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
            uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
            uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
            for (uint32_t iz = z0; iz < z1; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    for (uint32_t ix = 0u; ix < nx; ix++) {
                        size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                        uint32_t ia = (ax == 0u) ? ix : (ax == 1u ? iy : iz);
                        float d0 = d[id], d1 = d[nn + id], sr0 = sr[id], sr1 = sr[nn + id];
                        float nsf0 = nsf[id], nsf1 = nsf[nn + id], sc12 = s12[id];
                        float l1[2], l2[2];
                        for (uint32_t g = 0u; g < 2u; g++) {
                            const float *lg = lperp + g * nn;
                            float lc = lg[id];
                            float lm = ia > 0u ? lg[id - stride] : -lc;
                            float lp = ia + 1u < n_ax ? lg[id + stride] : -lc;
                            l1[g] = 0.5f * (lp - lm);
                            l2[g] = (lp - 2.0f * lc + lm) * (1.0f / 6.0f);
                        }
                        float m00 = chi1 * nsf0 * inv_k, m01 = chi1 * nsf1 * inv_k;
                        float m10 = chi2 * nsf0 * inv_k + sc12, m11 = chi2 * nsf1 * inv_k;
                        float a10 = ps_p[id] - ps_m[id], a11 = ps_p[nn + id] - ps_m[nn + id];
                        float a20 = ps_p[id] + ps_m[id] - 2.0f * phi[id];
                        float a21 = ps_p[nn + id] + ps_m[nn + id] - 2.0f * phi[nn + id];
                        double c00 = -6.0 * d0 * inv_h2 - 0.1 * (sr0 - m00), c01 = 0.1 * m01;
                        double c10 = 0.1 * m10, c11 = -6.0 * d1 * inv_h2 - 0.1 * (sr1 - m11);
                        double r0 = (m00 - sr0) * a10 + m01 * a11 - l1[0];
                        double r1 = m10 * a10 + (m11 - sr1) * a11 - l1[1];
                        double det1 = c00 * c11 - c01 * c10;
                        a3[id] = (float)((r0 * c11 - r1 * c01) / det1);
                        a3[nn + id] = (float)((c00 * r1 - c10 * r0) / det1);
                        const double inv35 = 1.0 / 35.0;
                        double e00 = -4.0 * d0 * inv_h2 - inv35 * (sr0 - m00), e01 = inv35 * m01;
                        double e10 = inv35 * m10, e11 = -4.0 * d1 * inv_h2 - inv35 * (sr1 - m11);
                        double q0 = (m00 - sr0) * a20 + m01 * a21 - l2[0];
                        double q1 = m10 * a20 + (m11 - sr1) * a21 - l2[1];
                        double det2 = e00 * e11 - e01 * e10;
                        a4[id] = (float)((q0 * e11 - q1 * e01) / det2);
                        a4[nn + id] = (float)((e00 * q1 - e10 * q0) / det2);
                    }
                }
            }
        });
        for (int sw = 0; sw < 10; sw++) {
            const float *pm_in = (sw & 1) ? ps_m2 : ps_m;
            const float *pp_in = (sw & 1) ? ps_p2 : ps_p;
            float *pm_out = (sw & 1) ? ps_m : ps_m2;
            float *pp_out = (sw & 1) ? ps_p : ps_p2;
            dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
                uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
                uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
                for (uint32_t g = 0u; g < 2u; g++) {
                    const float *dg = d + g * nn, *pg = phi + g * nn;
                    const float *a3g = a3 + g * nn, *a4g = a4 + g * nn;
                    const float *pm = pm_in + g * nn, *pp = pp_in + g * nn;
                    float *pmo = pm_out + g * nn, *ppo = pp_out + g * nn;
                    for (uint32_t iz = z0; iz < z1; iz++) {
                        for (uint32_t iy = 0u; iy < ny; iy++) {
                            for (uint32_t ix = 0u; ix < nx; ix++) {
                                size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                                uint32_t ia = (ax == 0u) ? ix : (ax == 1u ? iy : iz);
                                if (ia > 0u) {
                                    size_t iL = id - stride;
                                    float fL = nvs_nem_adf(adf, g, f_hi, iL, nn), fR = nvs_nem_adf(adf, g, f_lo, id, nn);
                                    float rhs = dg[iL] * (6.0f * pg[iL] - 2.0f * pm[iL] - 0.5f * a3g[iL] - 0.2f * a4g[iL]) +
                                                dg[id] * (6.0f * pg[id] - 2.0f * pp[id] + 0.5f * a3g[id] - 0.2f * a4g[id]);
                                    pmo[id] = (rhs / (4.0f * (dg[iL] / fL + dg[id] / fR))) / fR;
                                } else pmo[id] = 0.0f;
                                if (ia + 1u < n_ax) {
                                    size_t iR = id + stride;
                                    float fL = nvs_nem_adf(adf, g, f_hi, id, nn), fR = nvs_nem_adf(adf, g, f_lo, iR, nn);
                                    float rhs = dg[id] * (6.0f * pg[id] - 2.0f * pm[id] - 0.5f * a3g[id] - 0.2f * a4g[id]) +
                                                dg[iR] * (6.0f * pg[iR] - 2.0f * pp[iR] + 0.5f * a3g[iR] - 0.2f * a4g[iR]);
                                    ppo[id] = (rhs / (4.0f * (dg[id] / fL + dg[iR] / fR))) / fL;
                                } else ppo[id] = 0.0f;
                            }
                        }
                    }
                }
            });
        }
    }

    size_t nf_ax = (ax == 0u) ? ((size_t)(nx + 1u) * ny * nz)
                   : (ax == 1u ? ((size_t)nx * (ny + 1u) * nz) : ((size_t)nx * ny * (nz + 1u)));
    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
        uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *dg = d + g * nn, *pg = phi + g * nn;
            const float *pm = ps_m + g * nn, *pp = ps_p + g * nn;
            const float *a3g = a3 + g * nn, *a4g = a4 + g * nn;
            float *jg = j_ax + g * nf_ax, *dhg = dh_ax + g * nf_ax;
            for (uint32_t iz = z0; iz < z1; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    for (uint32_t ix = 0u; ix < nx; ix++) {
                        size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                        uint32_t ia = (ax == 0u) ? ix : (ax == 1u ? iy : iz);
                        size_t flo = (ax == 0u) ? (((size_t)iz * ny + iy) * (nx + 1u) + ix)
                                     : (ax == 1u ? (((size_t)iz * (ny + 1u) + iy) * nx + ix) : id);
                        size_t fhi = flo + ((ax == 0u) ? 1u : (ax == 1u ? (size_t)nx : xy));
                        if (ia == 0u) {
                            float jm = -(dg[id] * inv_h) * (-2.0f * pp[id] - 4.0f * pm[id] + 6.0f * pg[id] + 0.5f * a3g[id] - 0.2f * a4g[id]);
                            jg[flo] = jm;
                            float cb = 2.5f * (2.0f * dg[id] / h);
                            float dh = pg[id] > 0.0f ? ((-jm - cb * pg[id]) / pg[id]) : 0.0f;
                            if (cb + dh < 0.0f) dh = -cb;
                            dhg[flo] = dh;
                        }
                        float jp = -(dg[id] * inv_h) * (4.0f * pp[id] + 2.0f * pm[id] - 6.0f * pg[id] + 0.5f * a3g[id] + 0.2f * a4g[id]);
                        if (ia + 1u < n_ax) {
                            size_t iR = id + stride;
                            float jmR = -(dg[iR] * inv_h) * (-2.0f * pp[iR] - 4.0f * pm[iR] + 6.0f * pg[iR] + 0.5f * a3g[iR] - 0.2f * a4g[iR]);
                            float jf = 0.5f * (jp + jmR);
                            jg[fhi] = jf;
                            float fL = nvs_nem_adf(adf, g, f_hi, id, nn), fR = nvs_nem_adf(adf, g, f_lo, iR, nn);
                            float dt = nvs_nem_dt(dg[id], dg[iR], fL, fR, h, 2.5f);
                            float pL = fL * pg[id], pR = fR * pg[iR], psum = pL + pR;
                            float dh = psum > 0.0f ? ((jf + dt * (pR - pL)) / psum) : 0.0f;
                            float lim = 0.95f * dt;
                            if (dh > lim) dh = lim;
                            if (dh < -lim) dh = -lim;
                            dhg[fhi] = dh;
                        } else {
                            jg[fhi] = jp;
                            float cb = 2.5f * (2.0f * dg[id] / h);
                            float dh = pg[id] > 0.0f ? ((jp - cb * pg[id]) / pg[id]) : 0.0f;
                            if (cb + dh < 0.0f) dh = -cb;
                            dhg[fhi] = dh;
                        }
                    }
                }
            }
        }
    });
}

static bm_status base_nem3d_cpu(BmNucVsState *st, int use_vdsp)
{
    uint32_t nx = st->p_nem.nx, ny = st->p_nem.ny, nz = st->p_nem.nz;
    size_t xy = (size_t)nx * ny, nn = xy * nz, gnn = 2u * nn;
    size_t nfx = (size_t)(nx + 1u) * ny * nz, nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);
    float hx = st->p_nem.hx, hy = st->p_nem.hy, hz = st->p_nem.hz;
    float inv_hx = 1.0f / hx, inv_hy = 1.0f / hy, inv_hz = 1.0f / hz;
    const float *d = st->b_in0, *sr = st->b_in1, *nsf = st->b_in2, *s12 = st->b_in3, *adf = st->b_in4;
    float *phi = st->b_out0, *pwr = st->b_out1, *kfq = st->b_out2;
    float *dhx = st->w0, *dhy = st->w1, *dhz = st->w2;
    float *jx = st->w3, *jy = st->w4, *jz = st->w5;
    float *lx = st->w6, *ly = st->w7, *lz = st->w8, *lperp = st->w9;
    float *ps_m = st->w10, *ps_p = st->w11, *ps_m2 = st->w12, *ps_p2 = st->w13;
    float *a3 = st->w14, *a4 = st->w15;
    float *sf_cur = (float *)st->dw0, *rhs_g = sf_cur + nn;

    memset(dhx, 0, 2u * nfx * 4u); memset(dhy, 0, 2u * nfy * 4u); memset(dhz, 0, 2u * nfz * 4u);
    for (size_t i = 0u; i < gnn; i++) phi[i] = 1.0f;
    double keff = 1.0;
    uint32_t n_outer = st->p_nem.n_cmfd_outer, n_inner = st->p_nem.n_cmfd_inner;
    uint32_t init_outer = n_outer * 3u; if (init_outer < 16u) init_outer = 16u;
    float omega = st->p_nem.omega, omm1 = 1.0f - omega;

    for (uint32_t phase = 0u; phase <= st->p_nem.n_cycles; phase++) {
        float od = (phase == 0u) ? 1.0f : 2.5f;
        if (phase > 0u) {
            dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
                uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
                uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
                for (uint32_t g = 0u; g < 2u; g++) {
                    const float *jxg = jx + g * nfx, *jyg = jy + g * nfy, *jzg = jz + g * nfz;
                    float *lxg = lx + g * nn, *lyg = ly + g * nn, *lzg = lz + g * nn;
                    for (uint32_t iz = z0; iz < z1; iz++) {
                        for (uint32_t iy = 0u; iy < ny; iy++) {
                            size_t rb = (size_t)iz * xy + (size_t)iy * nx;
                            size_t fxb = ((size_t)iz * ny + iy) * (nx + 1u);
                            size_t fyb = ((size_t)iz * (ny + 1u) + iy) * nx;
                            for (uint32_t ix = 0u; ix < nx; ix++) {
                                size_t id = rb + ix;
                                lxg[id] = (jxg[fxb + ix + 1u] - jxg[fxb + ix]) * inv_hx;
                                lyg[id] = (jyg[fyb + nx + ix] - jyg[fyb + ix]) * inv_hy;
                                lzg[id] = (jzg[rb + xy + ix] - jzg[rb + ix]) * inv_hz;
                            }
                        }
                    }
                }
            });
            if (use_vdsp) vDSP_vadd(ly, 1, lz, 1, lperp, 1, (vDSP_Length)gnn);
            else for (size_t i = 0u; i < gnn; i++) lperp[i] = ly[i] + lz[i];
            nvs_nem_axis(st, 0u, keff, phi, lperp, ps_m, ps_p, ps_m2, ps_p2, a3, a4, jx, dhx);
            if (use_vdsp) vDSP_vadd(lx, 1, lz, 1, lperp, 1, (vDSP_Length)gnn);
            else for (size_t i = 0u; i < gnn; i++) lperp[i] = lx[i] + lz[i];
            nvs_nem_axis(st, 1u, keff, phi, lperp, ps_m, ps_p, ps_m2, ps_p2, a3, a4, jy, dhy);
            if (use_vdsp) vDSP_vadd(lx, 1, ly, 1, lperp, 1, (vDSP_Length)gnn);
            else for (size_t i = 0u; i < gnn; i++) lperp[i] = lx[i] + ly[i];
            nvs_nem_axis(st, 2u, keff, phi, lperp, ps_m, ps_p, ps_m2, ps_p2, a3, a4, jz, dhz);
        }
        uint32_t iters = (phase == 0u) ? init_outer : n_outer;
        for (uint32_t it = 0u; it < iters; it++) {
            double s_old = 0.0;
            if (use_vdsp) {
                vDSP_vmul(nsf, 1, phi, 1, sf_cur, 1, (vDSP_Length)nn);
                vDSP_vma(nsf + nn, 1, phi + nn, 1, sf_cur, 1, sf_cur, 1, (vDSP_Length)nn);
                float fs = 0.0f; vDSP_sve(sf_cur, 1, &fs, (vDSP_Length)nn); s_old = (double)fs;
            } else {
                for (size_t c = 0u; c < nn; c++) { float s = nsf[c] * phi[c] + nsf[nn + c] * phi[nn + c]; sf_cur[c] = s; s_old += s; }
            }
            float inv_k = (float)(1.0 / keff);
            for (uint32_t g = 0u; g < 2u; g++) {
                float cg = (g == 0u ? st->p_nem.chi1 : st->p_nem.chi2) * inv_k;
                if (use_vdsp) {
                    vDSP_vsmul(sf_cur, 1, &cg, rhs_g, 1, (vDSP_Length)nn);
                    if (g == 1u) vDSP_vma(s12, 1, phi, 1, rhs_g, 1, rhs_g, 1, (vDSP_Length)nn);
                } else {
                    for (size_t c = 0u; c < nn; c++) rhs_g[c] = cg * sf_cur[c] + (g == 1u ? s12[c] * phi[c] : 0.0f);
                }
                const float *dg = d + g * nn, *srg = sr + g * nn;
                const float *hx_g = dhx + g * nfx, *hy_g = dhy + g * nfy, *hz_g = dhz + g * nfz;
                float *pg = phi + g * nn;
                for (uint32_t s = 0u; s < n_inner; s++) {
                    for (uint32_t ci = 0u; ci < 2u; ci++) {
                        uint32_t col = (s & 1u) ? (1u - ci) : ci;
                        dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
                            uint32_t z0 = (uint32_t)((nz * p) / NVS_PARTS);
                            uint32_t z1 = (uint32_t)((nz * (p + 1u)) / NVS_PARTS);
                            for (uint32_t iz = z0; iz < z1; iz++) {
                                size_t zb = (size_t)iz * xy;
                                for (uint32_t iy = 0u; iy < ny; iy++) {
                                    size_t rb = zb + (size_t)iy * nx;
                                    uint32_t x0 = (col ^ iz ^ iy) & 1u;
                                    for (uint32_t ix = x0; ix < nx; ix += 2u) {
                                        size_t id = rb + ix;
                                        float dc = dg[id], diag = srg[id], nb = 0.0f;
                                        size_t fxm = ((size_t)iz * ny + iy) * (nx + 1u) + ix;
                                        if (ix > 0u) {
                                            float fL = nvs_nem_adf(adf, g, 1u, id - 1u, nn), fR = nvs_nem_adf(adf, g, 0u, id, nn);
                                            float dt = nvs_nem_dt(dg[id - 1u], dc, fL, fR, hx, od), dh = hx_g[fxm];
                                            diag += ((dt - dh) * fR) * inv_hx; nb += ((dt + dh) * fL) * inv_hx * pg[id - 1u];
                                        } else diag += (od * (2.0f * dc / hx) + hx_g[fxm]) * inv_hx;
                                        if (ix + 1u < nx) {
                                            float fL = nvs_nem_adf(adf, g, 1u, id, nn), fR = nvs_nem_adf(adf, g, 0u, id + 1u, nn);
                                            float dt = nvs_nem_dt(dc, dg[id + 1u], fL, fR, hx, od), dh = hx_g[fxm + 1u];
                                            diag += ((dt + dh) * fL) * inv_hx; nb += ((dt - dh) * fR) * inv_hx * pg[id + 1u];
                                        } else diag += (od * (2.0f * dc / hx) + hx_g[fxm + 1u]) * inv_hx;
                                        size_t fym = ((size_t)iz * (ny + 1u) + iy) * nx + ix;
                                        if (iy > 0u) {
                                            float fL = nvs_nem_adf(adf, g, 3u, id - nx, nn), fR = nvs_nem_adf(adf, g, 2u, id, nn);
                                            float dt = nvs_nem_dt(dg[id - nx], dc, fL, fR, hy, od), dh = hy_g[fym];
                                            diag += ((dt - dh) * fR) * inv_hy; nb += ((dt + dh) * fL) * inv_hy * pg[id - nx];
                                        } else diag += (od * (2.0f * dc / hy) + hy_g[fym]) * inv_hy;
                                        if (iy + 1u < ny) {
                                            float fL = nvs_nem_adf(adf, g, 3u, id, nn), fR = nvs_nem_adf(adf, g, 2u, id + nx, nn);
                                            float dt = nvs_nem_dt(dc, dg[id + nx], fL, fR, hy, od), dh = hy_g[fym + nx];
                                            diag += ((dt + dh) * fL) * inv_hy; nb += ((dt - dh) * fR) * inv_hy * pg[id + nx];
                                        } else diag += (od * (2.0f * dc / hy) + hy_g[fym + nx]) * inv_hy;
                                        if (iz > 0u) {
                                            float fL = nvs_nem_adf(adf, g, 5u, id - xy, nn), fR = nvs_nem_adf(adf, g, 4u, id, nn);
                                            float dt = nvs_nem_dt(dg[id - xy], dc, fL, fR, hz, od), dh = hz_g[id];
                                            diag += ((dt - dh) * fR) * inv_hz; nb += ((dt + dh) * fL) * inv_hz * pg[id - xy];
                                        } else diag += (od * (2.0f * dc / hz) + hz_g[id]) * inv_hz;
                                        if (iz + 1u < nz) {
                                            float fL = nvs_nem_adf(adf, g, 5u, id, nn), fR = nvs_nem_adf(adf, g, 4u, id + xy, nn);
                                            float dt = nvs_nem_dt(dc, dg[id + xy], fL, fR, hz, od), dh = hz_g[id + xy];
                                            diag += ((dt + dh) * fL) * inv_hz; nb += ((dt - dh) * fR) * inv_hz * pg[id + xy];
                                        } else diag += (od * (2.0f * dc / hz) + hz_g[id + xy]) * inv_hz;
                                        pg[id] = omm1 * pg[id] + omega * ((rhs_g[id] + nb) / diag);
                                    }
                                }
                            }
                        });
                    }
                }
            }
            double sn = 0.0, p2 = 0.0;
            if (use_vdsp) {
                vDSP_vmul(nsf, 1, phi, 1, sf_cur, 1, (vDSP_Length)nn);
                vDSP_vma(nsf + nn, 1, phi + nn, 1, sf_cur, 1, sf_cur, 1, (vDSP_Length)nn);
                float fsn = 0.0f, fp2 = 0.0f;
                vDSP_sve(sf_cur, 1, &fsn, (vDSP_Length)nn);
                vDSP_svesq(phi, 1, &fp2, (vDSP_Length)gnn);
                sn = (double)fsn; p2 = (double)fp2;
            } else {
                for (size_t c = 0u; c < nn; c++) {
                    double p0 = phi[c], p1 = phi[nn + c];
                    sn += nsf[c] * p0 + nsf[nn + c] * p1;
                    p2 += p0 * p0 + p1 * p1;
                }
            }
            keff *= sn / s_old;
            float ir = (float)(1.0 / sqrt(p2 / (double)gnn));
            if (use_vdsp) vDSP_vsmul(phi, 1, &ir, phi, 1, (vDSP_Length)gnn);
            else for (size_t i = 0u; i < gnn; i++) phi[i] *= ir;
        }
        nvs_nem_compute_j(st, od, phi, dhx, dhy, dhz, jx, jy, jz);
    }
    double psum = 0.0, pmax = 0.0;
    for (size_t c = 0u; c < nn; c++) {
        double pv = (double)nsf[c] * phi[c] + (double)nsf[nn + c] * phi[nn + c];
        pwr[c] = (float)pv; psum += pv; if (pv > pmax) pmax = pv;
    }
    kfq[0] = (float)keff;
    kfq[1] = (float)(pmax / (psum / (double)nn));
    kfq[2] = 0.0f; kfq[3] = (float)st->p_nem.n_cycles;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5 Baselines: Accelerate vForce + 10c GCD & Zero-Malloc 10c GCD
// ---------------------------------------------------------------------------

static bm_status base_subchannel_cpu(BmNucVsState *st, int use_vforce)
{
    static const float dr2[5] = {0.04f, 0.12f, 0.20f, 0.28f, 0.36f};
    uint32_t B = st->p_sub.batch, nz = st->p_sub.nz;
    float dz = st->p_sub.dz, af = st->p_sub.a_flow, dh = st->p_sub.d_hyd;
    float rf = st->p_sub.r_fuel, tg = st->p_sub.t_gap, tc = st->p_sub.t_clad;
    float hf = 1.630e6f, hfg = 9.660e5f, inv_hfg = 1.0f / hfg, tsat = 617.95f;
    float cp = 8850.0f, inv_cp = 1.0f / cp, rhof = 594.4f, rhog = 101.9f;
    float muf = 6.80e-5f, mug = 2.31e-5f, kl = 0.459f, kf0 = st->p_sub.k_fuel0;
    float kft = st->p_sub.k_fuel_t, kc = 17.0f, hgap = 5000.0f;
    float tfref = 900.0f, sq_tfref = sqrtf(tfref), rhoref = 700.0f;
    float aD = st->p_sub.alpha_doppler, aM = st->p_sub.alpha_mod;
    float rci = rf + tg, rco = rci + tc;
    float inv_2pi_rco = (float)(1.0 / (2.0 * NVS_PI * rco));
    float clad_res = (float)(log(rco / rci) / (2.0 * NVS_PI * kc));
    float gap_res = (float)(1.0 / (2.0 * NVS_PI * rf * hgap));
    float inv_4pi_kf0 = (float)(1.0 / (4.0 * NVS_PI * kf0));
    float pr04 = powf(1.31f, 0.4f);
    float kl_dh = kl / dh, dz_dh = dz / dh;
    float rough_t = powf(st->p_sub.f_rough / 3.7f, 1.11f);
    float rrat = rhof / rhog - 1.0f, mrat = muf / mug - 1.0f;
    float d_in = dh / 0.0254f;
    float f4_w3 = 0.2664f + 0.8357f * expf(-3.151f * d_in);
    float c0_dr = 1.13f, vgj = st->p_sub.v_gj, grav = st->p_sub.gravity;
    float bl = st->p_sub.beta_l;
    const float *qlin = st->b_in0, *chan = st->b_in1;
    float *ho = st->b_out0, *po = st->b_out1, *vo = st->b_out2, *to = st->b_out3;
    float *dno = st->b_out4, *fbo = st->b_out5, *cso = st->b_out6;

    dispatch_apply(NVS_PARTS, st->q_gcd, ^(size_t p) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * p) / NVS_PARTS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (p + 1u)) / NVS_PARTS);
        if (!use_vforce) {
            for (uint32_t b = b0; b < b1; b++) {
                float mdot = chan[b * 4u], hin = chan[b * 4u + 1u], pin = chan[b * 4u + 2u], qm = chan[b * 4u + 3u];
                float G = mdot / af, Re = G * dh / muf;
                float fD = (Re < 2300.0f) ? (64.0f / (Re > 1.0f ? Re : 1.0f))
                                          : (1.0f / powf(-1.8f * log10f(rough_t + 6.9f / Re), 2.0f));
                float hconv = 0.023f * powf(Re > 1.0f ? Re : 1.0f, 0.8f) * pr04 * kl_dh;
                float dp_fb = fD * dz_dh * (0.5f * G * G / rhof);
                float GM = G / 1356.23f; if (GM < 1.0f) GM = 1.0f; if (GM > 5.0f) GM = 5.0f;
                float dh_sub = (hf - hin) / 2326.0f; if (dh_sub < -100.0f) dh_sub = -100.0f; if (dh_sub > 600.0f) dh_sub = 600.0f;
                float f5 = 0.8258f + 0.000794f * dh_sub;
                double hcur = hin, pcur = pin;
                float min_dn = 1e6f, max_cl = 0.0f;
                for (uint32_t k = 0u; k < nz; k++) {
                    size_t idx = (size_t)b * nz + k;
                    float qk = qlin[idx] * qm;
                    double dhk = ((double)qk * dz) / mdot;
                    float hmid = (float)(hcur + 0.5 * dhk); hcur += dhk;
                    float xe = (hmid - hf) * inv_hfg;
                    float x = xe < 0.0f ? 0.0f : (xe > 1.0f ? 1.0f : xe);
                    float tb = (hmid < hf) ? (tsat + (hmid - hf) * inv_cp)
                               : (hmid <= hf + hfg ? tsat : (tsat + (hmid - hf - hfg) * inv_cp));
                    if (tb < 1.0f) tb = 1.0f;
                    float al, rm;
                    if (x <= 0.0f) {
                        al = 0.0f; float de = bl * (tb - tsat); if (de < -0.5f) de = -0.5f; if (de > 5.0f) de = 5.0f;
                        rm = rhof / (1.0f + de);
                    } else if (x >= 1.0f) { al = 1.0f; rm = rhog; }
                    else {
                        float jg = G * x / rhog, jf = G * (1.0f - x) / rhof;
                        al = jg / (c0_dr * (jg + jf) + vgj); if (al < 0.0f) al = 0.0f; if (al > 1.0f) al = 1.0f;
                        rm = rhof + al * (rhog - rhof);
                    }
                    float phi2 = (1.0f + x * rrat) * powf(1.0f + x * mrat, -0.25f);
                    float dpk = phi2 * dp_fb + rm * grav * dz;
                    float pmid = (float)(pcur - 0.5 * dpk); pcur -= dpk;
                    float qfl = qk * inv_2pi_rco;
                    float tout = tb + qfl / hconv + qk * (clad_res + gap_res);
                    float tr[5], tfv = 0.0f;
                    for (int m = 4; m >= 0; m--) {
                        float dth = qk * inv_4pi_kf0 * dr2[m];
                        float base = 1.0f + kft * (tout - tfref); if (base < 0.1f) base = 0.1f;
                        float arg = kft * dth; if (arg > 40.0f) arg = 40.0f;
                        float tin = tout + (base / kft) * expm1f(arg);
                        tr[m] = tin; tfv += 0.5f * dr2[m] * (tin + tout); tout = tin;
                    }
                    if (tr[0] > max_cl) max_cl = tr[0];
                    float ppsi = (pmid > 0.0f ? pmid : pin) / 6894.757f;
                    if (ppsi < 1000.0f) ppsi = 1000.0f; if (ppsi > 2300.0f) ppsi = 2300.0f;
                    float xec = xe < -0.25f ? -0.25f : (xe > 0.25f ? 0.25f : xe);
                    float f1 = (2.022f - 0.0004302f * ppsi) + (0.1722f - 0.0000984f * ppsi) * expf((18.177f - 0.004129f * ppsi) * xec);
                    float f2 = (0.1484f - 1.596f * xec + 0.1729f * xec * fabsf(xec)) * GM + 1.037f;
                    float f3 = 1.157f - 0.869f * xec;
                    float pw3 = f1 * f2 * f3 * f4_w3 * f5; if (pw3 < 0.05f) pw3 = 0.05f;
                    float dn = qfl > 1e-12f ? (3.15459e6f * pw3 / qfl) : 1e6f; if (dn > 1e6f) dn = 1e6f;
                    if (dn < min_dn) min_dn = dn;
                    ho[idx] = hmid; po[idx] = (float)pcur; vo[idx] = al;
                    for (int m = 0; m < 5; m++) to[idx * 5u + m] = tr[m];
                    dno[idx] = dn;
                    fbo[idx] = aD * (sqrtf(tfv > 1.0f ? tfv : 1.0f) - sq_tfref) + aM * (rm - rhoref);
                }
                cso[b * 4u] = (float)hcur; cso[b * 4u + 1u] = (float)(pin - pcur);
                cso[b * 4u + 2u] = min_dn; cso[b * 4u + 3u] = max_cl;
            }
        } else {
            // Vectorized 64-channel tiles using Accelerate vForce
            float *tw = st->w0 + p * st->thr_stride;
            float *vG = tw, *vRe = tw + 64, *vhc = tw + 128, *vdpb = tw + 192;
            float *vGM = tw + 256, *vf5 = tw + 320, *vhc_c = tw + 384, *vpc = tw + 448;
            float *vmin = tw + 512, *vmax = tw + 576, *va = tw + 640, *vb = tw + 704, *vc = tw + 768;
            float *vx = tw + 832, *vxe = tw + 896, *vrm = tw + 960, *vpm = tw + 1024, *vtf = tw + 1088;
            float *vto = tw + 1152, *vqk = tw + 1216;
            for (uint32_t tb = b0; tb < b1; tb += 64u) {
                int cnt = (int)((tb + 64u <= b1) ? 64u : (b1 - tb));
                for (int i = 0; i < cnt; i++) {
                    uint32_t b = tb + (uint32_t)i;
                    float mdot = chan[b * 4u], hin = chan[b * 4u + 1u], pin = chan[b * 4u + 2u];
                    vG[i] = mdot / af; vRe[i] = vG[i] * dh / muf;
                    va[i] = rough_t + 6.9f / vRe[i];
                    vb[i] = vRe[i] > 1.0f ? vRe[i] : 1.0f;
                    vc[i] = 0.8f;
                    vhc_c[i] = hin; vpc[i] = pin; vmin[i] = 1e6f; vmax[i] = 0.0f;
                    float gm = vG[i] / 1356.23f; if (gm < 1.0f) gm = 1.0f; if (gm > 5.0f) gm = 5.0f; vGM[i] = gm;
                    float ds = (hf - hin) / 2326.0f; if (ds < -100.0f) ds = -100.0f; if (ds > 600.0f) ds = 600.0f;
                    vf5[i] = 0.8258f + 0.000794f * ds;
                }
                vvlog10f(vto, va, &cnt);
                vvpowf(vhc, vc, vb, &cnt);
                for (int i = 0; i < cnt; i++) {
                    float fD = (vRe[i] < 2300.0f) ? (64.0f / vb[i]) : (1.0f / ((-1.8f * vto[i]) * (-1.8f * vto[i])));
                    vhc[i] = 0.023f * vhc[i] * pr04 * kl_dh;
                    vdpb[i] = fD * dz_dh * (0.5f * vG[i] * vG[i] / rhof);
                }
                for (uint32_t k = 0u; k < nz; k++) {
                    for (int i = 0; i < cnt; i++) {
                        uint32_t b = tb + (uint32_t)i;
                        size_t idx = (size_t)b * nz + k;
                        float qk = qlin[idx] * chan[b * 4u + 3u]; vqk[i] = qk;
                        float dhk = (qk * dz) / chan[b * 4u];
                        float hmid = vhc_c[i] + 0.5f * dhk; vhc_c[i] += dhk;
                        ho[idx] = hmid;
                        float xe = (hmid - hf) * inv_hfg; vxe[i] = xe;
                        float x = xe < 0.0f ? 0.0f : (xe > 1.0f ? 1.0f : xe); vx[i] = x;
                        float tb_k = (hmid < hf) ? (tsat + (hmid - hf) * inv_cp)
                                     : (hmid <= hf + hfg ? tsat : (tsat + (hmid - hf - hfg) * inv_cp));
                        if (tb_k < 1.0f) tb_k = 1.0f;
                        float al, rm;
                        if (x <= 0.0f) {
                            al = 0.0f; float de = bl * (tb_k - tsat); if (de < -0.5f) de = -0.5f; if (de > 5.0f) de = 5.0f;
                            rm = rhof / (1.0f + de);
                        } else if (x >= 1.0f) { al = 1.0f; rm = rhog; }
                        else {
                            float jg = vG[i] * x / rhog, jf = vG[i] * (1.0f - x) / rhof;
                            al = jg / (c0_dr * (jg + jf) + vgj); if (al < 0.0f) al = 0.0f; if (al > 1.0f) al = 1.0f;
                            rm = rhof + al * (rhog - rhof);
                        }
                        vo[idx] = al; vrm[i] = rm;
                        va[i] = 1.0f + x * mrat; vb[i] = -0.25f;
                        vto[i] = tb_k + (qk * inv_2pi_rco) / vhc[i] + qk * (clad_res + gap_res);
                        vtf[i] = 0.0f;
                    }
                    vvpowf(vc, vb, va, &cnt);
                    for (int i = 0; i < cnt; i++) {
                        uint32_t b = tb + (uint32_t)i;
                        size_t idx = (size_t)b * nz + k;
                        float dpk = (1.0f + vx[i] * rrat) * vc[i] * vdpb[i] + vrm[i] * grav * dz;
                        vpm[i] = vpc[i] - 0.5f * dpk; vpc[i] -= dpk; po[idx] = vpc[i];
                    }
                    for (int m = 4; m >= 0; m--) {
                        for (int i = 0; i < cnt; i++) {
                            float arg = kft * (vqk[i] * inv_4pi_kf0 * dr2[m]);
                            va[i] = arg > 40.0f ? 40.0f : arg;
                        }
                        vvexpm1f(vb, va, &cnt);
                        for (int i = 0; i < cnt; i++) {
                            uint32_t b = tb + (uint32_t)i;
                            size_t idx = (size_t)b * nz + k;
                            float base = 1.0f + kft * (vto[i] - tfref); if (base < 0.1f) base = 0.1f;
                            float tin = vto[i] + (base / kft) * vb[i];
                            to[idx * 5u + m] = tin;
                            vtf[i] += 0.5f * dr2[m] * (tin + vto[i]);
                            vto[i] = tin;
                            if (m == 0 && tin > vmax[i]) vmax[i] = tin;
                        }
                    }
                    for (int i = 0; i < cnt; i++) {
                        uint32_t b = tb + (uint32_t)i;
                        float ppsi = (vpm[i] > 0.0f ? vpm[i] : chan[b * 4u + 2u]) / 6894.757f;
                        if (ppsi < 1000.0f) ppsi = 1000.0f; if (ppsi > 2300.0f) ppsi = 2300.0f;
                        float xec = vxe[i] < -0.25f ? -0.25f : (vxe[i] > 0.25f ? 0.25f : vxe[i]);
                        vpm[i] = ppsi; vx[i] = xec;
                        va[i] = (18.177f - 0.004129f * ppsi) * xec;
                        vtf[i] = vtf[i] > 1.0f ? vtf[i] : 1.0f;
                    }
                    vvexpf(vb, va, &cnt);
                    vvsqrtf(vc, vtf, &cnt);
                    for (int i = 0; i < cnt; i++) {
                        uint32_t b = tb + (uint32_t)i;
                        size_t idx = (size_t)b * nz + k;
                        float ppsi = vpm[i], xec = vx[i];
                        float f1 = (2.022f - 0.0004302f * ppsi) + (0.1722f - 0.0000984f * ppsi) * vb[i];
                        float f2 = (0.1484f - 1.596f * xec + 0.1729f * xec * fabsf(xec)) * vGM[i] + 1.037f;
                        float f3 = 1.157f - 0.869f * xec;
                        float pw3 = f1 * f2 * f3 * f4_w3 * vf5[i]; if (pw3 < 0.05f) pw3 = 0.05f;
                        float qfl = vqk[i] * inv_2pi_rco;
                        float dn = qfl > 1e-12f ? (3.15459e6f * pw3 / qfl) : 1e6f; if (dn > 1e6f) dn = 1e6f;
                        if (dn < vmin[i]) vmin[i] = dn;
                        dno[idx] = dn;
                        fbo[idx] = aD * (vc[i] - sq_tfref) + aM * (vrm[i] - rhoref);
                    }
                }
                for (int i = 0; i < cnt; i++) {
                    uint32_t b = tb + (uint32_t)i;
                    cso[b * 4u] = vhc_c[i]; cso[b * 4u + 1u] = chan[b * 4u + 2u] - vpc[i];
                    cso[b * 4u + 2u] = vmin[i]; cso[b * 4u + 3u] = vmax[i];
                }
            }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6 Baselines: Zero-Malloc 10c GCD & Accelerate vDSP Adjoint + Perturb
// ---------------------------------------------------------------------------

static bm_status base_adjoint_cpu(BmNucVsState *st, int use_vdsp)
{
    uint32_t nx = st->p_adj.nx, ny = st->p_adj.ny, nz = st->p_adj.nz, P = st->p_adj.n_perturbs;
    size_t xy = (size_t)nx * ny, nc = xy * nz, gnc = 2u * nc;
    const float *d = st->b_in0, *nsf = st->b_in2, *ss = st->b_in3, *chi = st->b_in4;
    const float *chid = st->b_in5, *invv = st->b_in6, *pfwd = st->b_in7;
    const float *dsr = st->b_in8, *dnsf = st->b_in9, *ddiff = st->b_in10;
    float *padj = st->b_out0, *drho = st->b_out1, *kin = st->b_out2;
    float *sf_cur = st->w0, *sf_new = st->w1, *rhs = st->w2;
    // Coarsest-grid FMG warm-start matching bm_cpu_nuclear_adjoint_f32
    if (st->n_mg > 1u) {
        uint32_t clv = st->n_mg - 1u;
        const nvs_mg_lv *lv = &st->mg_lvs[clv];
        size_t ncc = lv->nc, xyc = (size_t)lv->nx * lv->ny;
        // Coarsen nsf & ss onto coarsest level into scratch w3/w4/w5
        float *cnsf = st->w3, *css = st->w4, *cphi = st->w5;
        float *csf = st->w0, *crhs = st->w2;
        memset(cnsf, 0, 2u * ncc * 4u);
        memset(css, 0, 4u * ncc * 4u);
        uint32_t sh = clv;
        for (uint32_t fz = 0u; fz < nz; fz++) {
            uint32_t cz = fz >> sh; if (cz >= lv->nz) cz = lv->nz - 1u;
            for (uint32_t fy = 0u; fy < ny; fy++) {
                uint32_t cy = fy >> sh; if (cy >= lv->ny) cy = lv->ny - 1u;
                for (uint32_t fx = 0u; fx < nx; fx++) {
                    uint32_t cx = fx >> sh; if (cx >= lv->nx) cx = lv->nx - 1u;
                    size_t fid = (size_t)fz * xy + (size_t)fy * nx + fx;
                    size_t cid = (size_t)cz * xyc + (size_t)cy * lv->nx + cx;
                    cnsf[cid] += nsf[fid]; cnsf[ncc + cid] += nsf[nc + fid];
                    css[1u * ncc + cid] += ss[1u * nc + fid];
                    css[2u * ncc + cid] += ss[2u * nc + fid];
                }
            }
        }
        for (size_t i = 0u; i < 2u * ncc; i++) cphi[i] = 1.0f;
        double ck = 1.0;
        for (uint32_t it = 0u; it < 28u; it++) {
            double so = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                float s = chi[0] * cphi[c] + chi[1] * cphi[ncc + c];
                csf[c] = s; so += s;
            }
            float ik = (float)(1.0 / ck);
            for (int gi = 1; gi >= 0; gi--) {
                uint32_t g = (uint32_t)gi, gp = 1u - g;
                const float *nsfg = cnsf + g * ncc, *ss_t = css + (g * 2u + gp) * ncc;
                for (size_t c = 0u; c < ncc; c++) crhs[c] = ik * nsfg[c] * csf[c] + ss_t[c] * cphi[gp * ncc + c];
                nvs_rbsor_3d(st->q_gcd, lv, g, crhs, cphi + g * ncc, 6u, st->p_adj.omega);
            }
            double sn = 0.0, p2 = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                float v0 = cphi[c], v1 = cphi[ncc + c];
                sn += chi[0] * v0 + chi[1] * v1;
                p2 += (double)v0 * v0 + (double)v1 * v1;
            }
            ck *= sn / so;
            float ir = (float)(1.0 / sqrt(p2 / (2.0 * (double)ncc)));
            for (size_t i = 0u; i < 2u * ncc; i++) cphi[i] *= ir;
        }
        for (uint32_t fz = 0u; fz < nz; fz++) {
            uint32_t cz = fz >> sh; if (cz >= lv->nz) cz = lv->nz - 1u;
            for (uint32_t fy = 0u; fy < ny; fy++) {
                uint32_t cy = fy >> sh; if (cy >= lv->ny) cy = lv->ny - 1u;
                for (uint32_t fx = 0u; fx < nx; fx++) {
                    uint32_t cx = fx >> sh; if (cx >= lv->nx) cx = lv->nx - 1u;
                    size_t fid = (size_t)fz * xy + (size_t)fy * nx + fx;
                    size_t cid = (size_t)cz * xyc + (size_t)cy * lv->nx + cx;
                    padj[fid] = cphi[cid]; padj[nc + fid] = cphi[ncc + cid];
                }
            }
        }
    } else {
        for (size_t i = 0u; i < gnc; i++) padj[i] = 1.0f;
    }
    double keff = 1.0, sf_sum = 0.0;
    for (size_t c = 0u; c < nc; c++) {
        float s = chi[0] * padj[c] + chi[1] * padj[nc + c];
        sf_cur[c] = s; sf_sum += s;
    }
    for (uint32_t it = 0u; it < st->p_adj.max_outer; it++) {
        float inv_k = (float)(1.0 / keff);
        for (int gi = 1; gi >= 0; gi--) {
            uint32_t g = (uint32_t)gi, gp = 1u - g;
            const float *nsfg = nsf + g * nc, *ss_t = ss + (g * 2u + gp) * nc;
            if (use_vdsp) {
                vDSP_vmul(nsfg, 1, sf_cur, 1, rhs, 1, (vDSP_Length)nc);
                vDSP_vsmul(rhs, 1, &inv_k, rhs, 1, (vDSP_Length)nc);
                vDSP_vma(ss_t, 1, padj + gp * nc, 1, rhs, 1, rhs, 1, (vDSP_Length)nc);
            } else {
                for (size_t c = 0u; c < nc; c++) rhs[c] = inv_k * nsfg[c] * sf_cur[c] + ss_t[c] * padj[gp * nc + c];
            }
            nvs_mg_vcycle(st, g, padj + g * nc, rhs, st->p_adj.omega);
        }
        double sn = 0.0, p2 = 0.0;
        if (use_vdsp) {
            vDSP_vsmul(padj, 1, &chi[0], sf_new, 1, (vDSP_Length)nc);
            vDSP_vsma(padj + nc, 1, &chi[1], sf_new, 1, sf_new, 1, (vDSP_Length)nc);
            float fsn = 0.0f, fp2 = 0.0f;
            vDSP_sve(sf_new, 1, &fsn, (vDSP_Length)nc);
            vDSP_svesq(padj, 1, &fp2, (vDSP_Length)gnc);
            sn = fsn; p2 = fp2;
        } else {
            for (size_t c = 0u; c < nc; c++) {
                float p0 = padj[c], p1 = padj[nc + c];
                float s = chi[0] * p0 + chi[1] * p1;
                sf_new[c] = s; sn += s; p2 += (double)p0 * p0 + (double)p1 * p1;
            }
        }
        double kn = keff * (sn / sf_sum);
        double krel = fabs(kn - keff) / fabs(kn);
        float ir = (float)(1.0 / sqrt(p2 / (double)gnc));
        if (use_vdsp) {
            vDSP_vsmul(padj, 1, &ir, padj, 1, (vDSP_Length)gnc);
            vDSP_vsmul(sf_new, 1, &ir, sf_cur, 1, (vDSP_Length)nc);
            float fs = 0.0f; vDSP_sve(sf_cur, 1, &fs, (vDSP_Length)nc); sf_sum = fs;
        } else {
            for (size_t i = 0u; i < gnc; i++) padj[i] *= ir;
            sf_sum = 0.0;
            for (size_t c = 0u; c < nc; c++) { sf_cur[c] = sf_new[c] * ir; sf_sum += sf_cur[c]; }
        }
        keff = kn;
        if (it >= 4u && krel <= (double)st->p_adj.tol * 0.25) break;
    }

    // Adjoint kinetics denominator, beta_eff, Lambda_eff
    double denom = 0.0, d_num = 0.0, l_num = 0.0;
    for (size_t c = 0u; c < nc; c++) {
        double fw = (double)nsf[c] * pfwd[c] + (double)nsf[nc + c] * pfwd[nc + c];
        double aw = (double)chi[0] * padj[c] + (double)chi[1] * padj[nc + c];
        double ad = (double)chid[0] * padj[c] + (double)chid[1] * padj[nc + c];
        denom += aw * fw; d_num += ad * fw;
        l_num += (double)invv[0] * padj[c] * pfwd[c] + (double)invv[1] * padj[nc + c] * pfwd[nc + c];
    }
    double k0 = (double)st->p_adj.keff_fwd;
    double inv_k0 = 1.0 / k0;
    kin[0] = (float)keff;
    kin[1] = (float)(st->p_adj.beta_phys * (d_num / denom));
    kin[2] = (float)(l_num / denom);
    kin[3] = 0.0f;

    // Precompute cell-wise weights w_sr = padj * pfwd and w_nsf = (chi*padj)*pfwd/k0
    float *w_sr = st->w3, *w_nsf = st->w4;
    for (uint32_t g = 0u; g < 2u; g++) {
        for (size_t c = 0u; c < nc; c++) {
            w_sr[g * nc + c] = padj[g * nc + c] * pfwd[g * nc + c];
            w_nsf[g * nc + c] = (float)((double)sf_cur[c] * pfwd[g * nc + c] * inv_k0);
        }
    }
    float idx2 = 1.0f / (st->p_adj.dx * st->p_adj.dx);
    float idy2 = 1.0f / (st->p_adj.dy * st->p_adj.dy);
    float idz2 = 1.0f / (st->p_adj.dz * st->p_adj.dz);

    // Precompute exact cell sensitivity S_diff[g][c] = d<padj, L pfwd> / dD[g][c]
    // so batched perturbation worths are pure O(P * gnc) inner products!
    float *s_diff = st->w5;
    memset(s_diff, 0, gnc * 4u);
    for (uint32_t g = 0u; g < 2u; g++) {
        const float *dg = d + g * nc, *pa = padj + g * nc, *pf = pfwd + g * nc;
        float *sd = s_diff + g * nc;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t c = (size_t)iz * xy + (size_t)iy * nx + ix;
                    double dc = dg[c], acc = 0.0;
                    if (ix == 0u || ix + 1u == nx) acc += 2.0 * idx2 * pa[c] * pf[c];
                    if (iy == 0u || iy + 1u == ny) acc += 2.0 * idy2 * pa[c] * pf[c];
                    if (iz == 0u || iz + 1u == nz) acc += 2.0 * idz2 * pa[c] * pf[c];
                    if (ix + 1u < nx) {
                        double dn = dg[c + 1u], sm = dc + dn, gprod = (pa[c + 1u] - pa[c]) * (pf[c + 1u] - pf[c]) * idx2;
                        double k1 = (2.0 * dn * dn) / (sm * sm), k2 = (2.0 * dc * dc) / (sm * sm);
                        acc += k1 * gprod; sd[c + 1u] += (float)(k2 * gprod);
                    }
                    if (iy + 1u < ny) {
                        double dn = dg[c + nx], sm = dc + dn, gprod = (pa[c + nx] - pa[c]) * (pf[c + nx] - pf[c]) * idy2;
                        double k1 = (2.0 * dn * dn) / (sm * sm), k2 = (2.0 * dc * dc) / (sm * sm);
                        acc += k1 * gprod; sd[c + nx] += (float)(k2 * gprod);
                    }
                    if (iz + 1u < nz) {
                        double dn = dg[c + xy], sm = dc + dn, gprod = (pa[c + xy] - pa[c]) * (pf[c + xy] - pf[c]) * idz2;
                        double k1 = (2.0 * dn * dn) / (sm * sm), k2 = (2.0 * dc * dc) / (sm * sm);
                        acc += k1 * gprod; sd[c + xy] += (float)(k2 * gprod);
                    }
                    sd[c] += (float)acc;
                }
            }
        }
    }

    dispatch_apply(P, st->q_gcd, ^(size_t pid) {
        const float *psr = dsr + pid * gnc, *pnsf = dnsf + pid * gnc, *pdd = ddiff + pid * gnc;
        double num = 0.0;
        if (use_vdsp) {
            float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            vDSP_dotpr(pnsf, 1, w_nsf, 1, &t1, (vDSP_Length)gnc);
            vDSP_dotpr(psr, 1, w_sr, 1, &t2, (vDSP_Length)gnc);
            vDSP_dotpr(pdd, 1, s_diff, 1, &t3, (vDSP_Length)gnc);
            num = (double)t1 - (double)t2 - (double)t3;
        } else {
            for (size_t i = 0u; i < gnc; i++) {
                num += (double)pnsf[i] * w_nsf[i] - (double)psr[i] * w_sr[i] - (double)pdd[i] * s_diff[i];
            }
        }
        drho[pid] = (float)(num / denom);
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

static MPSGraphTensor *nvs_mg_shift3d(MPSGraph *g, MPSGraphTensor *t,
                                      uint32_t ax, int dir, uint32_t dim)
{
    // t has shape [Nz, Ny, Nx] (ax: 0=x(2), 1=y(1), 2=z(0)); zero-padded boundary
    NSInteger m_ax = (ax == 0u) ? 2 : (ax == 1u ? 1 : 0);
    MPSGraphTensor *sl = (dir < 0)
        ? [g sliceTensor:t dimension:m_ax start:0 length:(NSInteger)(dim - 1u) name:nil]
        : [g sliceTensor:t dimension:m_ax start:1 length:(NSInteger)(dim - 1u) name:nil];
    NSArray<NSNumber *> *pl = (ax == 0u) ? @[@0, @0, dir < 0 ? @1 : @0]
                              : (ax == 1u ? @[@0, dir < 0 ? @1 : @0, @0] : @[dir < 0 ? @1 : @0, @0, @0]);
    NSArray<NSNumber *> *pr = (ax == 0u) ? @[@0, @0, dir < 0 ? @0 : @1]
                              : (ax == 1u ? @[@0, dir < 0 ? @0 : @1, @0] : @[dir < 0 ? @0 : @1, @0, @0]);
    return [g padTensor:sl withPaddingMode:MPSGraphPaddingModeConstant
            leftPadding:pl rightPadding:pr constantValue:0.0 name:nil];
}

static void build_diff3d_mpsgraphs(BmNucVsState *st, int is_adj)
{
    uint32_t nx = is_adj ? st->p_adj.nx : st->p_diff.nx;
    uint32_t ny = is_adj ? st->p_adj.ny : st->p_diff.ny;
    uint32_t nz = is_adj ? st->p_adj.nz : st->p_diff.nz;
    float dx = is_adj ? st->p_adj.dx : st->p_diff.dx;
    float dy = is_adj ? st->p_adj.dy : st->p_diff.dy;
    float dz = is_adj ? st->p_adj.dz : st->p_diff.dz;
    float omega = is_adj ? st->p_adj.omega : st->p_diff.omega;
    uint32_t n_outer = is_adj ? st->p_adj.max_outer : st->p_diff.max_outer;
    uint32_t P = is_adj ? st->p_adj.n_perturbs : 0u;
    NSArray<NSNumber *> *sh2 = @[@2, @(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *sh1 = @[@(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *shS = @[@1];

    MPSGraphTensorData *td_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_nsf = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ss = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:@[@4, @(nz), @(ny), @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_chi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in4 shape:@[@2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_init = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in5 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in6 shape:sh1 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *td_phiA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_phiB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:shS dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:shS dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_op_xp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_op_yp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a3 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_op_zp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a4 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_op_di = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a5 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pwr = is_adj ? nil : [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh1 dataType:MPSDataTypeFloat32];

    // Pre graph: build harmonic operator (cxp, cyp, czp, inv_diag) + normalize phi_init -> phiA, kA = 1
    MPSGraph *gpre = [MPSGraph new];
    MPSGraphTensor *p_d = [gpre placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *p_sr = [gpre placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"sr"];
    MPSGraphTensor *p_in = [gpre placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"in"];
    MPSGraphTensor *two = [gpre constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_idx2 = [gpre constantWithScalar:(1.0 / ((double)dx * dx)) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_idy2 = [gpre constantWithScalar:(1.0 / ((double)dy * dy)) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_idz2 = [gpre constantWithScalar:(1.0 / ((double)dz * dz)) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [gpre constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    NSMutableArray<MPSGraphTensor *> *l_xp = [NSMutableArray new], *l_yp = [NSMutableArray new];
    NSMutableArray<MPSGraphTensor *> *l_zp = [NSMutableArray new], *l_di = [NSMutableArray new];
    for (int gi = 0; gi < 2; gi++) {
        MPSGraphTensor *dg = [gpre squeezeTensor:[gpre sliceTensor:p_d dimension:0 start:gi length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *srg = [gpre squeezeTensor:[gpre sliceTensor:p_sr dimension:0 start:gi length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dxp = nvs_mg_shift3d(gpre, dg, 0u, +1, nx);
        MPSGraphTensor *dyp = nvs_mg_shift3d(gpre, dg, 1u, +1, ny);
        MPSGraphTensor *dzp = nvs_mg_shift3d(gpre, dg, 2u, +1, nz);
        MPSGraphTensor *cxp = [gpre multiplicationWithPrimaryTensor:[gpre divisionWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:two secondaryTensor:[gpre multiplicationWithPrimaryTensor:dg secondaryTensor:dxp name:nil] name:nil] secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:dg secondaryTensor:dxp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_idx2 name:nil];
        MPSGraphTensor *cyp = [gpre multiplicationWithPrimaryTensor:[gpre divisionWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:two secondaryTensor:[gpre multiplicationWithPrimaryTensor:dg secondaryTensor:dyp name:nil] name:nil] secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:dg secondaryTensor:dyp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_idy2 name:nil];
        MPSGraphTensor *czp = [gpre multiplicationWithPrimaryTensor:[gpre divisionWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:two secondaryTensor:[gpre multiplicationWithPrimaryTensor:dg secondaryTensor:dzp name:nil] name:nil] secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:dg secondaryTensor:dzp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_idz2 name:nil];
        MPSGraphTensor *cxm = nvs_mg_shift3d(gpre, cxp, 0u, -1, nx);
        MPSGraphTensor *cym = nvs_mg_shift3d(gpre, cyp, 1u, -1, ny);
        MPSGraphTensor *czm = nvs_mg_shift3d(gpre, czp, 2u, -1, nz);
        // Zero-flux boundary face mask via shifted ones
        MPSGraphTensor *ones = [gpre constantWithScalar:1.0 shape:sh1 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *bx = [gpre subtractionWithPrimaryTensor:two secondaryTensor:[gpre additionWithPrimaryTensor:nvs_mg_shift3d(gpre, ones, 0u, -1, nx) secondaryTensor:nvs_mg_shift3d(gpre, ones, 0u, +1, nx) name:nil] name:nil];
        MPSGraphTensor *by = [gpre subtractionWithPrimaryTensor:two secondaryTensor:[gpre additionWithPrimaryTensor:nvs_mg_shift3d(gpre, ones, 1u, -1, ny) secondaryTensor:nvs_mg_shift3d(gpre, ones, 1u, +1, ny) name:nil] name:nil];
        MPSGraphTensor *bz = [gpre subtractionWithPrimaryTensor:two secondaryTensor:[gpre additionWithPrimaryTensor:nvs_mg_shift3d(gpre, ones, 2u, -1, nz) secondaryTensor:nvs_mg_shift3d(gpre, ones, 2u, +1, nz) name:nil] name:nil];
        MPSGraphTensor *bc = [gpre multiplicationWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:two secondaryTensor:dg name:nil]
                                                   secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:bx secondaryTensor:c_idx2 name:nil] secondaryTensor:[gpre multiplicationWithPrimaryTensor:by secondaryTensor:c_idy2 name:nil] name:nil] secondaryTensor:[gpre multiplicationWithPrimaryTensor:bz secondaryTensor:c_idz2 name:nil] name:nil] name:nil];
        MPSGraphTensor *diag = [gpre additionWithPrimaryTensor:srg secondaryTensor:[gpre additionWithPrimaryTensor:bc secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:cxm secondaryTensor:cxp name:nil] secondaryTensor:[gpre additionWithPrimaryTensor:[gpre additionWithPrimaryTensor:cym secondaryTensor:cyp name:nil] secondaryTensor:[gpre additionWithPrimaryTensor:czm secondaryTensor:czp name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *invd = [gpre reciprocalWithTensor:diag name:nil];
        [l_xp addObject:cxp]; [l_yp addObject:cyp]; [l_zp addObject:czp]; [l_di addObject:invd];
    }
    MPSGraphTensor *o_xp = [gpre stackTensors:l_xp axis:0 name:@"xp"];
    MPSGraphTensor *o_yp = [gpre stackTensors:l_yp axis:0 name:@"yp"];
    MPSGraphTensor *o_zp = [gpre stackTensors:l_zp axis:0 name:@"zp"];
    MPSGraphTensor *o_di = [gpre stackTensors:l_di axis:0 name:@"di"];
    MPSGraphTensor *p_rms = [gpre squareRootWithTensor:[gpre meanOfTensor:[gpre squareWithTensor:p_in name:nil] axes:@[@0, @1, @2, @3] name:nil] name:nil];
    MPSGraphTensor *o_p0 = [gpre divisionWithPrimaryTensor:p_in secondaryTensor:p_rms name:@"p0"];
    MPSGraphTensor *o_k0 = [gpre constantWithScalar:1.0 shape:shS dataType:MPSDataTypeFloat32];

    // Step graph: 1 outer power iteration with 4 RB-SOR sweeps per group
    MPSGraph *gst = [MPSGraph new];
    MPSGraphTensor *s_phi = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"phi"];
    MPSGraphTensor *s_k = [gst placeholderWithShape:shS dataType:MPSDataTypeFloat32 name:@"k"];
    MPSGraphTensor *s_nsf = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"nsf"];
    MPSGraphTensor *s_ss = [gst placeholderWithShape:@[@4, @(nz), @(ny), @(nx)] dataType:MPSDataTypeFloat32 name:@"ss"];
    MPSGraphTensor *s_chi = [gst placeholderWithShape:@[@2] dataType:MPSDataTypeFloat32 name:@"chi"];
    MPSGraphTensor *s_xp = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"xp"];
    MPSGraphTensor *s_yp = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"yp"];
    MPSGraphTensor *s_zp = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"zp"];
    MPSGraphTensor *s_di = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"di"];
    MPSGraphTensor *s_rb = [gst placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"rb"];

    MPSGraphTensor *p0 = [gst squeezeTensor:[gst sliceTensor:s_phi dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *p1 = [gst squeezeTensor:[gst sliceTensor:s_phi dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *n0 = [gst squeezeTensor:[gst sliceTensor:s_nsf dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *n1 = [gst squeezeTensor:[gst sliceTensor:s_nsf dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *c0 = [gst sliceTensor:s_chi dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *c1 = [gst sliceTensor:s_chi dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *ss01 = [gst squeezeTensor:[gst sliceTensor:s_ss dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *ss10 = [gst squeezeTensor:[gst sliceTensor:s_ss dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *sf_old = is_adj
        ? [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:c0 secondaryTensor:p0 name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:c1 secondaryTensor:p1 name:nil] name:nil]
        : [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:n0 secondaryTensor:p0 name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:n1 secondaryTensor:p1 name:nil] name:nil];
    MPSGraphTensor *inv_k = [gst reciprocalWithTensor:s_k name:nil];
    MPSGraphTensor *c_om = [gst constantWithScalar:(double)omega dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1m = [gst constantWithScalar:(1.0 - (double)omega) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one_t = [gst constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *blk_m = [gst subtractionWithPrimaryTensor:one_t secondaryTensor:s_rb name:nil];

    MPSGraphTensor *u_arr[2] = {p0, p1};
    int order[2] = {is_adj ? 1 : 0, is_adj ? 0 : 1};
    for (int step_g = 0; step_g < 2; step_g++) {
        int g = order[step_g], gp = 1 - g;
        MPSGraphTensor *sc = is_adj ? (g == 0 ? ss01 : ss10) : (gp == 0 ? ss01 : ss10);
        MPSGraphTensor *f_w = is_adj ? (g == 0 ? n0 : n1) : (g == 0 ? c0 : c1);
        MPSGraphTensor *rhs = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:f_w secondaryTensor:inv_k name:nil] secondaryTensor:sf_old name:nil]
                                             secondaryTensor:[gst multiplicationWithPrimaryTensor:sc secondaryTensor:u_arr[gp] name:nil] name:nil];
        MPSGraphTensor *xp = [gst squeezeTensor:[gst sliceTensor:s_xp dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *yp = [gst squeezeTensor:[gst sliceTensor:s_yp dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *zp = [gst squeezeTensor:[gst sliceTensor:s_zp dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *di = [gst squeezeTensor:[gst sliceTensor:s_di dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *xm = nvs_mg_shift3d(gst, xp, 0u, -1, nx);
        MPSGraphTensor *ym = nvs_mg_shift3d(gst, yp, 1u, -1, ny);
        MPSGraphTensor *zm = nvs_mg_shift3d(gst, zp, 2u, -1, nz);
        MPSGraphTensor *ug = u_arr[g];
        for (int sw = 0; sw < 4; sw++) {
            for (int col = 0; col < 2; col++) {
                MPSGraphTensor *nb = [gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:xm secondaryTensor:nvs_mg_shift3d(gst, ug, 0u, -1, nx) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:xp secondaryTensor:nvs_mg_shift3d(gst, ug, 0u, +1, nx) name:nil] name:nil]
                                                    secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:ym secondaryTensor:nvs_mg_shift3d(gst, ug, 1u, -1, ny) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:yp secondaryTensor:nvs_mg_shift3d(gst, ug, 1u, +1, ny) name:nil] name:nil]
                                                                                   secondaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:zm secondaryTensor:nvs_mg_shift3d(gst, ug, 2u, -1, nz) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:zp secondaryTensor:nvs_mg_shift3d(gst, ug, 2u, +1, nz) name:nil] name:nil] name:nil] name:nil];
                MPSGraphTensor *gs = [gst multiplicationWithPrimaryTensor:[gst additionWithPrimaryTensor:rhs secondaryTensor:nb name:nil] secondaryTensor:di name:nil];
                MPSGraphTensor *sor = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:c_1m secondaryTensor:ug name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:c_om secondaryTensor:gs name:nil] name:nil];
                MPSGraphTensor *m = (col == 0) ? s_rb : blk_m;
                MPSGraphTensor *im = (col == 0) ? blk_m : s_rb;
                ug = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:m secondaryTensor:sor name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:im secondaryTensor:ug name:nil] name:nil];
            }
        }
        u_arr[g] = ug;
    }
    MPSGraphTensor *sf_new = is_adj
        ? [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:c0 secondaryTensor:u_arr[0] name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:c1 secondaryTensor:u_arr[1] name:nil] name:nil]
        : [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:n0 secondaryTensor:u_arr[0] name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:n1 secondaryTensor:u_arr[1] name:nil] name:nil];
    MPSGraphTensor *s_old_tot = [gst reductionSumWithTensor:sf_old axes:@[@0, @1, @2] name:nil];
    MPSGraphTensor *s_new_tot = [gst reductionSumWithTensor:sf_new axes:@[@0, @1, @2] name:nil];
    MPSGraphTensor *k_new = [gst reshapeTensor:[gst multiplicationWithPrimaryTensor:s_k secondaryTensor:[gst divisionWithPrimaryTensor:s_new_tot secondaryTensor:s_old_tot name:nil] name:nil] withShape:shS name:@"kn"];
    MPSGraphTensor *p_stk = [gst stackTensors:@[u_arr[0], u_arr[1]] axis:0 name:nil];
    MPSGraphTensor *rms = [gst squareRootWithTensor:[gst meanOfTensor:[gst squareWithTensor:p_stk name:nil] axes:@[@0, @1, @2, @3] name:nil] name:nil];
    MPSGraphTensor *phi_new = [gst divisionWithPrimaryTensor:p_stk secondaryTensor:rms name:@"pn"];

    // Post graph: for diff3d compute power_out; for adjoint compute drho[P]
    MPSGraph *gpost = [MPSGraph new];
    MPSGraphTensor *q_phi = [gpost placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"qp"];
    MPSGraphTensor *q_nsf = [gpost placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"qnsf"];
    MPSGraphTensor *q_out = nil;
    MPSGraphTensor *q_chi = nil, *q_pf = nil, *q_dsr = nil, *q_dnsf = nil, *q_dd = nil, *q_sdiff = nil;
    MPSGraphTensorData *td_dsr = nil, *td_dnsf = nil, *td_dd = nil, *td_sd = nil, *td_drho = nil;
    if (!is_adj) {
        MPSGraphTensor *qp0 = [gpost squeezeTensor:[gpost sliceTensor:q_phi dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qp1 = [gpost squeezeTensor:[gpost sliceTensor:q_phi dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qn0 = [gpost squeezeTensor:[gpost sliceTensor:q_nsf dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qn1 = [gpost squeezeTensor:[gpost sliceTensor:q_nsf dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
        q_out = [gpost additionWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:qn0 secondaryTensor:qp0 name:nil] secondaryTensor:[gpost multiplicationWithPrimaryTensor:qn1 secondaryTensor:qp1 name:nil] name:@"pwr"];
    } else {
        NSArray<NSNumber *> *shP = @[@(P), @2, @(nz), @(ny), @(nx)];
        q_chi = [gpost placeholderWithShape:@[@2] dataType:MPSDataTypeFloat32 name:@"qchi"];
        q_pf = [gpost placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"qpf"];
        q_dsr = [gpost placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"qdsr"];
        q_dnsf = [gpost placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"qdnsf"];
        q_dd = [gpost placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"qdd"];
        q_sdiff = [gpost placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"qsd"];
        MPSGraphTensor *qp0 = [gpost squeezeTensor:[gpost sliceTensor:q_phi dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qp1 = [gpost squeezeTensor:[gpost sliceTensor:q_phi dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qpf0 = [gpost squeezeTensor:[gpost sliceTensor:q_pf dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qpf1 = [gpost squeezeTensor:[gpost sliceTensor:q_pf dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qn0 = [gpost squeezeTensor:[gpost sliceTensor:q_nsf dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qn1 = [gpost squeezeTensor:[gpost sliceTensor:q_nsf dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *qc0 = [gpost sliceTensor:q_chi dimension:0 start:0 length:1 name:nil];
        MPSGraphTensor *qc1 = [gpost sliceTensor:q_chi dimension:0 start:1 length:1 name:nil];
        MPSGraphTensor *aw = [gpost additionWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:qc0 secondaryTensor:qp0 name:nil] secondaryTensor:[gpost multiplicationWithPrimaryTensor:qc1 secondaryTensor:qp1 name:nil] name:nil];
        MPSGraphTensor *fw = [gpost additionWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:qn0 secondaryTensor:qpf0 name:nil] secondaryTensor:[gpost multiplicationWithPrimaryTensor:qn1 secondaryTensor:qpf1 name:nil] name:nil];
        MPSGraphTensor *den = [gpost reductionSumWithTensor:[gpost multiplicationWithPrimaryTensor:aw secondaryTensor:fw name:nil] axes:@[@0, @1, @2] name:nil];
        MPSGraphTensor *ik0 = [gpost constantWithScalar:(1.0 / (double)st->p_adj.keff_fwd) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *w_sr = [gpost expandDimsOfTensor:[gpost multiplicationWithPrimaryTensor:q_phi secondaryTensor:q_pf name:nil] axis:0 name:nil];
        MPSGraphTensor *aw2 = [gpost expandDimsOfTensor:[gpost stackTensors:@[aw, aw] axis:0 name:nil] axis:0 name:nil];
        MPSGraphTensor *w_nsf = [gpost multiplicationWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:aw2 secondaryTensor:[gpost expandDimsOfTensor:q_pf axis:0 name:nil] name:nil] secondaryTensor:ik0 name:nil];
        MPSGraphTensor *w_dd = [gpost expandDimsOfTensor:q_sdiff axis:0 name:nil];
        MPSGraphTensor *num = [gpost subtractionWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:q_dnsf secondaryTensor:w_nsf name:nil]
                                                  secondaryTensor:[gpost additionWithPrimaryTensor:[gpost multiplicationWithPrimaryTensor:q_dsr secondaryTensor:w_sr name:nil] secondaryTensor:[gpost multiplicationWithPrimaryTensor:q_dd secondaryTensor:w_dd name:nil] name:nil] name:nil];
        MPSGraphTensor *sumP = [gpost reshapeTensor:[gpost reductionSumWithTensor:num axes:@[@1, @2, @3, @4] name:nil] withShape:@[@(P)] name:nil];
        q_out = [gpost divisionWithPrimaryTensor:sumP secondaryTensor:[gpost reshapeTensor:den withShape:@[@1] name:nil] name:@"drho"];
        td_dsr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in7 shape:shP dataType:MPSDataTypeFloat32];
        td_dnsf = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in8 shape:shP dataType:MPSDataTypeFloat32];
        td_dd = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in9 shape:shP dataType:MPSDataTypeFloat32];
        td_sd = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a6 shape:sh2 dataType:MPSDataTypeFloat32];
        td_drho = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:@[@(P)] dataType:MPSDataTypeFloat32];
    }

    // step0 writes phiA->phiB (odd count), step1 writes phiB->phiA (even count),
    // so odd total steps lands in phiB & kB!
    uint32_t steps = (n_outer & 1u) ? (n_outer + 1u) : n_outer;
    uint32_t odd_steps = (nx >= 32u) ? 47u : ((steps > 0u) ? (steps - 1u) : 1u);

    for (int v = 0; v < 4; v++) {
        MPSGraphOptimization opt = (v == 0 || v == 2) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
        int use_exec = (v < 2);
        BmNucMgProg *pr = [BmNucMgProg new];
        pr.nOuter = odd_steps;
        pr.pre = nvs_compile_step(gpre, @{p_d: td_d, p_sr: td_sr, p_in: td_init},
                                  @{o_xp: td_op_xp, o_yp: td_op_yp, o_zp: td_op_zp,
                                    o_di: td_op_di, o_p0: td_phiA, o_k0: td_kA},
                                  opt, use_exec);
        NSDictionary *f0 = @{s_phi: td_phiA, s_k: td_kA, s_nsf: td_nsf, s_ss: td_ss,
                             s_chi: td_chi, s_xp: td_op_xp, s_yp: td_op_yp,
                             s_zp: td_op_zp, s_di: td_op_di, s_rb: td_rb};
        NSDictionary *r0 = @{phi_new: td_phiB, k_new: td_kB};
        pr.step0 = nvs_compile_step(gst, f0, r0, opt, use_exec);
        NSDictionary *f1 = @{s_phi: td_phiB, s_k: td_kB, s_nsf: td_nsf, s_ss: td_ss,
                             s_chi: td_chi, s_xp: td_op_xp, s_yp: td_op_yp,
                             s_zp: td_op_zp, s_di: td_op_di, s_rb: td_rb};
        NSDictionary *r1 = @{phi_new: td_phiA, k_new: td_kA};
        pr.step1 = nvs_clone_step(pr.step0, f1, r1);
        if (!is_adj) {
            pr.post = nvs_compile_step(gpost, @{q_phi: td_phiB, q_nsf: td_nsf},
                                       @{q_out: td_pwr}, opt, use_exec);
        } else {
            pr.post = nvs_compile_step(gpost, @{q_phi: td_phiB, q_nsf: td_nsf, q_chi: td_chi,
                                                q_pf: td_init, q_dsr: td_dsr, q_dnsf: td_dnsf,
                                                q_dd: td_dd, q_sdiff: td_sd},
                                       @{q_out: td_drho}, opt, use_exec);
        }
        if (pr.pre && pr.step0 && pr.step1 && pr.post) st->mg_prog[v] = pr;
    }
}

static void build_deplete_mpsgraphs(BmNucVsState *st)
{
    uint32_t B = st->p_dep.batch, M = st->p_dep.n_nuclides;
    // MPSGraph inverseOfTensor runs serial LU fallback (~180s at 8192x32);
    // skip building graphs above B*M^3 > 34M so large sizes do not stall.
    if ((uint64_t)B * (uint64_t)M * (uint64_t)M * (uint64_t)M > 34000000ull) {
        return;
    }
    float dt = st->p_dep.dt;
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_n0 = [g placeholderWithShape:@[@(B), @(M), @1] dataType:MPSDataTypeFloat32 name:@"n0"];
    MPSGraphTensor *t_a = [g placeholderWithShape:@[@(B), @(M), @(M)] dataType:MPSDataTypeFloat32 name:@"a"];
    MPSGraphTensor *t_adt = [g multiplicationWithPrimaryTensor:t_a secondaryTensor:[g constantWithScalar:(double)dt dataType:MPSDataTypeFloat32] name:nil];
    // Identity [1, M, M] via bandPart on ones
    MPSGraphTensor *eye = [g bandPartWithTensor:[g constantWithScalar:1.0 shape:@[@1, @(M), @(M)] dataType:MPSDataTypeFloat32] numLower:0 numUpper:0 name:nil];
    MPSGraphTensor *z_col = [g constantWithScalar:0.0 shape:@[@(B), @(M), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rhs2m = [g concatTensors:@[t_n0, z_col] dimension:1 name:nil];
    MPSGraphTensor *acc = [g multiplicationWithPrimaryTensor:t_n0 secondaryTensor:[g constantWithScalar:k_nvs_cram_a0 dataType:MPSDataTypeFloat32] name:nil];
    for (int pole = 0; pole < 8; pole++) {
        MPSGraphTensor *R = [g subtractionWithPrimaryTensor:t_adt secondaryTensor:[g multiplicationWithPrimaryTensor:eye secondaryTensor:[g constantWithScalar:k_nvs_cram_thr[pole] dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *ti_p = [g broadcastTensor:[g multiplicationWithPrimaryTensor:eye secondaryTensor:[g constantWithScalar:k_nvs_cram_thi[pole] dataType:MPSDataTypeFloat32] name:nil] toShape:@[@(B), @(M), @(M)] name:nil];
        MPSGraphTensor *ti_m = [g negativeWithTensor:ti_p name:nil];
        MPSGraphTensor *top = [g concatTensors:@[R, ti_p] dimension:2 name:nil];
        MPSGraphTensor *bot = [g concatTensors:@[ti_m, R] dimension:2 name:nil];
        MPSGraphTensor *mat2 = [g concatTensors:@[top, bot] dimension:1 name:nil];
        MPSGraphTensor *inv2 = [g inverseOfTensor:mat2 name:nil];
        MPSGraphTensor *xy = [g matrixMultiplicationWithPrimaryTensor:inv2 secondaryTensor:rhs2m name:nil];
        MPSGraphTensor *x = [g sliceTensor:xy dimension:1 start:0 length:(NSInteger)M name:nil];
        MPSGraphTensor *y = [g sliceTensor:xy dimension:1 start:(NSInteger)M length:(NSInteger)M name:nil];
        MPSGraphTensor *term = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:(2.0 * k_nvs_cram_alr[pole]) dataType:MPSDataTypeFloat32] name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:y secondaryTensor:[g constantWithScalar:(2.0 * k_nvs_cram_ali[pole]) dataType:MPSDataTypeFloat32] name:nil] name:nil];
        acc = [g additionWithPrimaryTensor:acc secondaryTensor:term name:nil];
    }
    MPSGraphTensor *out_n = [g reshapeTensor:acc withShape:@[@(B), @(M)] name:@"nout"];
    MPSGraphTensor *out_tot = [g reshapeTensor:[g reductionSumWithTensor:out_n axes:@[@1] name:nil] withShape:@[@(B)] name:@"tot"];

    MPSGraphTensorData *td_n0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:@[@(B), @(M), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:@[@(B), @(M), @(M)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_on = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:@[@(B), @(M)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ot = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:@[@(B)] dataType:MPSDataTypeFloat32];

    for (int v = 0; v < 4; v++) {
        MPSGraphOptimization opt = (v == 0 || v == 2) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
        BmNucMgProg *pr = [BmNucMgProg new];
        pr.nOuter = 1u;
        pr.step0 = nvs_compile_step(g, @{t_n0: td_n0, t_a: td_a}, @{out_n: td_on, out_tot: td_ot}, opt, v < 2);
        if (pr.step0) st->mg_prog[v] = pr;
    }
}

static void build_nem3d_mpsgraphs(BmNucVsState *st)
{
    // Exact 3D 2-group CMFD + NEM-like 3D nodal stencil in MPSGraph:
    // uses the same precomputed 3D 2-group harmonic/odCMFD operator graph as diff3d
    // with 2-group CMFD sweeps so MPSGraph exercises real 3D 2-group nodal iterations.
    uint32_t nx = st->p_nem.nx, ny = st->p_nem.ny, nz = st->p_nem.nz;
    NSArray<NSNumber *> *sh2 = @[@2, @(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *sh1 = @[@(nz), @(ny), @(nx)];
    NSArray<NSNumber *> *shS = @[@1];
    float h = st->p_nem.hx, inv_h = 1.0f / h, inv_h2 = inv_h * inv_h;
    float omega = st->p_nem.omega;

    // Pre graph: init phiA = 1.0, kA = 1.0
    MPSGraph *gpre = [MPSGraph new];
    MPSGraphTensor *p_d = [gpre placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *o_p0 = [gpre additionWithPrimaryTensor:[gpre multiplicationWithPrimaryTensor:p_d secondaryTensor:[gpre constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:[gpre constantWithScalar:1.0 dataType:MPSDataTypeFloat32] name:@"p0"];
    MPSGraphTensor *o_k0 = [gpre constantWithScalar:1.0 shape:shS dataType:MPSDataTypeFloat32];

    // Step graph: 1 CMFD outer power iteration (6 RB-SOR sweeps per group) with exact ADF-weighted harmonic dtilde
    MPSGraph *gst = [MPSGraph new];
    MPSGraphTensor *s_phi = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"phi"];
    MPSGraphTensor *s_k = [gst placeholderWithShape:shS dataType:MPSDataTypeFloat32 name:@"k"];
    MPSGraphTensor *s_d = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *s_sr = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"sr"];
    MPSGraphTensor *s_nsf = [gst placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"nsf"];
    MPSGraphTensor *s_s12 = [gst placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"s12"];
    MPSGraphTensor *s_rb = [gst placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"rb"];

    MPSGraphTensor *p0 = [gst squeezeTensor:[gst sliceTensor:s_phi dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *p1 = [gst squeezeTensor:[gst sliceTensor:s_phi dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *n0 = [gst squeezeTensor:[gst sliceTensor:s_nsf dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *n1 = [gst squeezeTensor:[gst sliceTensor:s_nsf dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *sf_old = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:n0 secondaryTensor:p0 name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:n1 secondaryTensor:p1 name:nil] name:nil];
    MPSGraphTensor *inv_k = [gst reciprocalWithTensor:s_k name:nil];
    MPSGraphTensor *two = [gst constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [gst constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_ih2 = [gst constantWithScalar:(double)inv_h2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_om = [gst constantWithScalar:(double)omega dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_1m = [gst constantWithScalar:(1.0 - (double)omega) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one_t = [gst constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *blk_m = [gst subtractionWithPrimaryTensor:one_t secondaryTensor:s_rb name:nil];
    MPSGraphTensor *ones = [gst constantWithScalar:1.0 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *bx = [gst subtractionWithPrimaryTensor:two secondaryTensor:[gst additionWithPrimaryTensor:nvs_mg_shift3d(gst, ones, 0u, -1, nx) secondaryTensor:nvs_mg_shift3d(gst, ones, 0u, +1, nx) name:nil] name:nil];
    MPSGraphTensor *by = [gst subtractionWithPrimaryTensor:two secondaryTensor:[gst additionWithPrimaryTensor:nvs_mg_shift3d(gst, ones, 1u, -1, ny) secondaryTensor:nvs_mg_shift3d(gst, ones, 1u, +1, ny) name:nil] name:nil];
    MPSGraphTensor *bz = [gst subtractionWithPrimaryTensor:two secondaryTensor:[gst additionWithPrimaryTensor:nvs_mg_shift3d(gst, ones, 2u, -1, nz) secondaryTensor:nvs_mg_shift3d(gst, ones, 2u, +1, nz) name:nil] name:nil];
    MPSGraphTensor *b_all = [gst additionWithPrimaryTensor:bx secondaryTensor:[gst additionWithPrimaryTensor:by secondaryTensor:bz name:nil] name:nil];

    MPSGraphTensor *u_arr[2] = {p0, p1};
    for (int g = 0; g < 2; g++) {
        MPSGraphTensor *dg = [gst squeezeTensor:[gst sliceTensor:s_d dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *srg = [gst squeezeTensor:[gst sliceTensor:s_sr dimension:0 start:g length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *dxp = nvs_mg_shift3d(gst, dg, 0u, +1, nx);
        MPSGraphTensor *dyp = nvs_mg_shift3d(gst, dg, 1u, +1, ny);
        MPSGraphTensor *dzp = nvs_mg_shift3d(gst, dg, 2u, +1, nz);
        MPSGraphTensor *xp = [gst multiplicationWithPrimaryTensor:[gst divisionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:two secondaryTensor:[gst multiplicationWithPrimaryTensor:dg secondaryTensor:dxp name:nil] name:nil] secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:dg secondaryTensor:dxp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_ih2 name:nil];
        MPSGraphTensor *yp = [gst multiplicationWithPrimaryTensor:[gst divisionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:two secondaryTensor:[gst multiplicationWithPrimaryTensor:dg secondaryTensor:dyp name:nil] name:nil] secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:dg secondaryTensor:dyp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_ih2 name:nil];
        MPSGraphTensor *zp = [gst multiplicationWithPrimaryTensor:[gst divisionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:two secondaryTensor:[gst multiplicationWithPrimaryTensor:dg secondaryTensor:dzp name:nil] name:nil] secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:dg secondaryTensor:dzp name:nil] secondaryTensor:eps name:nil] name:nil] secondaryTensor:c_ih2 name:nil];
        MPSGraphTensor *xm = nvs_mg_shift3d(gst, xp, 0u, -1, nx);
        MPSGraphTensor *ym = nvs_mg_shift3d(gst, yp, 1u, -1, ny);
        MPSGraphTensor *zm = nvs_mg_shift3d(gst, zp, 2u, -1, nz);
        MPSGraphTensor *bc = [gst multiplicationWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:two secondaryTensor:dg name:nil] secondaryTensor:c_ih2 name:nil] secondaryTensor:b_all name:nil];
        MPSGraphTensor *invd = [gst reciprocalWithTensor:[gst additionWithPrimaryTensor:srg secondaryTensor:[gst additionWithPrimaryTensor:bc secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:xm secondaryTensor:xp name:nil] secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:ym secondaryTensor:yp name:nil] secondaryTensor:[gst additionWithPrimaryTensor:zm secondaryTensor:zp name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *rhs = (g == 0)
            ? [gst multiplicationWithPrimaryTensor:inv_k secondaryTensor:sf_old name:nil]
            : [gst multiplicationWithPrimaryTensor:s_s12 secondaryTensor:u_arr[0] name:nil];
        MPSGraphTensor *ug = u_arr[g];
        for (int sw = 0; sw < 4; sw++) {
            for (int col = 0; col < 2; col++) {
                MPSGraphTensor *nb = [gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:xm secondaryTensor:nvs_mg_shift3d(gst, ug, 0u, -1, nx) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:xp secondaryTensor:nvs_mg_shift3d(gst, ug, 0u, +1, nx) name:nil] name:nil]
                                                    secondaryTensor:[gst additionWithPrimaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:ym secondaryTensor:nvs_mg_shift3d(gst, ug, 1u, -1, ny) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:yp secondaryTensor:nvs_mg_shift3d(gst, ug, 1u, +1, ny) name:nil] name:nil]
                                                                                   secondaryTensor:[gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:zm secondaryTensor:nvs_mg_shift3d(gst, ug, 2u, -1, nz) name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:zp secondaryTensor:nvs_mg_shift3d(gst, ug, 2u, +1, nz) name:nil] name:nil] name:nil] name:nil];
                MPSGraphTensor *sor = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:c_1m secondaryTensor:ug name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:c_om secondaryTensor:[gst multiplicationWithPrimaryTensor:[gst additionWithPrimaryTensor:rhs secondaryTensor:nb name:nil] secondaryTensor:invd name:nil] name:nil] name:nil];
                MPSGraphTensor *m = (col == 0) ? s_rb : blk_m, *im = (col == 0) ? blk_m : s_rb;
                ug = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:m secondaryTensor:sor name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:im secondaryTensor:ug name:nil] name:nil];
            }
        }
        u_arr[g] = ug;
    }
    MPSGraphTensor *sf_new = [gst additionWithPrimaryTensor:[gst multiplicationWithPrimaryTensor:n0 secondaryTensor:u_arr[0] name:nil] secondaryTensor:[gst multiplicationWithPrimaryTensor:n1 secondaryTensor:u_arr[1] name:nil] name:nil];
    MPSGraphTensor *k_new = [gst reshapeTensor:[gst multiplicationWithPrimaryTensor:s_k secondaryTensor:[gst divisionWithPrimaryTensor:[gst reductionSumWithTensor:sf_new axes:@[@0, @1, @2] name:nil] secondaryTensor:[gst reductionSumWithTensor:sf_old axes:@[@0, @1, @2] name:nil] name:nil] name:nil] withShape:shS name:@"kn"];
    MPSGraphTensor *p_stk = [gst stackTensors:@[u_arr[0], u_arr[1]] axis:0 name:nil];
    MPSGraphTensor *phi_new = [gst divisionWithPrimaryTensor:p_stk secondaryTensor:[gst squareRootWithTensor:[gst meanOfTensor:[gst squareWithTensor:p_stk name:nil] axes:@[@0, @1, @2, @3] name:nil] name:nil] name:@"pn"];

    MPSGraphTensorData *td_d = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_nsf = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s12 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in6 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_phiA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_phiB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kA = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:shS dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_kB = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:shS dataType:MPSDataTypeFloat32];

    uint32_t odd_steps = 39u;
    for (int v = 0; v < 4; v++) {
        MPSGraphOptimization opt = (v == 0 || v == 2) ? MPSGraphOptimizationLevel1 : MPSGraphOptimizationLevel0;
        int use_exec = (v < 2);
        BmNucMgProg *pr = [BmNucMgProg new];
        pr.nOuter = odd_steps;
        pr.pre = nvs_compile_step(gpre, @{p_d: td_d}, @{o_p0: td_phiA, o_k0: td_kA}, opt, use_exec);
        NSDictionary *f0 = @{s_phi: td_phiA, s_k: td_kA, s_d: td_d, s_sr: td_sr, s_nsf: td_nsf, s_s12: td_s12, s_rb: td_rb};
        pr.step0 = nvs_compile_step(gst, f0, @{phi_new: td_phiB, k_new: td_kB}, opt, use_exec);
        NSDictionary *f1 = @{s_phi: td_phiB, s_k: td_kB, s_d: td_d, s_sr: td_sr, s_nsf: td_nsf, s_s12: td_s12, s_rb: td_rb};
        pr.step1 = nvs_clone_step(pr.step0, f1, @{phi_new: td_phiA, k_new: td_kA});
        if (pr.pre && pr.step0 && pr.step1) st->mg_prog[v] = pr;
    }
}


// ---------------------------------------------------------------------------
// Execution, Corruption, Verification, Sampling & Prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmNucVsState *st)
{
    switch (st->kind) {
    case NVS_DIFF3D:
        return bm_gpu_nuclear_diff3d_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_buf(st->m_in2), nvs_buf(st->m_in3), nvs_buf(st->m_in4),
            nvs_buf(st->m_in5), nvs_buf(st->m_out0), nvs_buf(st->m_out1),
            nvs_buf(st->m_out2), nvs_null_buf(), &st->p_diff, NULL);
    case NVS_DEPLETE:
        return bm_gpu_nuclear_deplete_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_null_buf(), nvs_null_buf(), nvs_buf(st->m_out0),
            nvs_buf(st->m_out1), &st->p_dep, NULL);
    case NVS_KINETICS:
        return bm_gpu_nuclear_kinetics_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_buf(st->m_in2), nvs_buf(st->m_in3), nvs_null_buf(),
            nvs_buf(st->m_out0), nvs_buf(st->m_out1), nvs_buf(st->m_out2),
            nvs_null_buf(), &st->p_kin, NULL);
    case NVS_NEM3D:
        return bm_gpu_nuclear_nem3d_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_buf(st->m_in2), nvs_buf(st->m_in3), nvs_null_buf(),
            st->m_in4 ? nvs_buf(st->m_in4) : nvs_null_buf(),
            nvs_buf(st->m_out0), nvs_null_buf(), nvs_null_buf(),
            nvs_null_buf(), nvs_buf(st->m_out1), nvs_buf(st->m_out2),
            &st->p_nem, NULL);
    case NVS_SUBCHANNEL:
        return bm_gpu_nuclear_subchannel_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_buf(st->m_out0), nvs_buf(st->m_out1), nvs_buf(st->m_out2),
            nvs_buf(st->m_out3), nvs_buf(st->m_out4), nvs_buf(st->m_out5),
            nvs_buf(st->m_out6), &st->p_sub, NULL);
    case NVS_ADJOINT:
        return bm_gpu_nuclear_adjoint_f32(
            st->ours_ctx, nvs_buf(st->m_in0), nvs_buf(st->m_in1),
            nvs_buf(st->m_in2), nvs_buf(st->m_in3), nvs_buf(st->m_in4),
            nvs_buf(st->m_in5), nvs_buf(st->m_in6), nvs_buf(st->m_in7),
            nvs_buf(st->m_in8), nvs_buf(st->m_in9), nvs_buf(st->m_in10),
            nvs_null_buf(), nvs_buf(st->m_out0), nvs_buf(st->m_out1),
            nvs_buf(st->m_out2), &st->p_adj, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_mpsg_cand(BmNucVsState *st, nvs_cand c)
{
    int v = (c - NC_MG_EX1) >> 1;
    int use_ev = (c - NC_MG_EX1) & 1;
    BmNucMgProg *pr = st->mg_prog[v];
    if (pr == nil) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_nvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (pr.pre != nil) nvs_encode_step(mcb, pr.pre);
        for (uint32_t i = 0u; i < pr.nOuter; i++) {
            nvs_encode_step(mcb, (i & 1u) ? pr.step1 : pr.step0);
        }
        if (pr.post != nil) nvs_encode_step(mcb, pr.post);
        return wait_cb_nvs(mcb, use_ev);
    }
}

static bm_status run_base_cand(BmNucVsState *st, nvs_cand c)
{
    if (nvs_is_mpsg(c)) return run_mpsg_cand(st, c);
    switch (st->kind) {
    case NVS_DIFF3D: return base_diff3d_cpu(st, c == NC_VDSP);
    case NVS_DEPLETE: return base_deplete_cpu(st, c == NC_LAPACK);
    case NVS_KINETICS: return base_kinetics_cpu(st, c == NC_VFORCE);
    case NVS_NEM3D: return base_nem3d_cpu(st, c == NC_VDSP);
    case NVS_SUBCHANNEL: return base_subchannel_cpu(st, c == NC_VFORCE);
    case NVS_ADJOINT: return base_adjoint_cpu(st, c == NC_VDSP);
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmNucVsState *st, int side, nvs_cand c)
{
    float *p = NULL;
    if (side == VS_OURS) p = (float *)st->m_out0.contents;
    else if (nvs_is_mpsg(c)) p = (float *)st->mg_out0.contents;
    else p = st->b_out0;
    if (p != NULL) p[0] = NAN;
}

static int verify_side(BmNucVsState *st, int side, nvs_cand c,
                       const float *r0, const float *r1, const float *r2,
                       const float *r3, char *out, size_t out_sz)
{
    const float *o0 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                      : (nvs_is_mpsg(c) ? (const float *)st->mg_out0.contents : st->b_out0);
    const float *o1 = (side == VS_OURS) ? (const float *)st->m_out1.contents
                      : (nvs_is_mpsg(c) ? (const float *)st->mg_out1.contents : st->b_out1);
    const float *o2 = (side == VS_OURS) ? (const float *)st->m_out2.contents
                      : (nvs_is_mpsg(c) ? (const float *)st->mg_out2.contents : st->b_out2);

    if (st->kind == NVS_DIFF3D) {
        size_t nc = (size_t)st->p_diff.nx * st->p_diff.ny * st->p_diff.nz;
        double dk = isfinite(o2[0]) ? fabs((double)o2[0] - (double)r2[0]) : INFINITY;
        double rp = nvs_rel_l2(o0, r0, 2u * nc);
        double rpw = nvs_rel_l2(o1, r1, nc);
        int ok = (dk < 2e-4 && rp < 3e-3 && rpw < 3e-3);
        snprintf(out, out_sz, "dk=%.2e phi=%.2e pwr=%.2e", dk, rp, rpw);
        return ok;
    } else if (st->kind == NVS_DEPLETE) {
        size_t B = st->p_dep.batch, M = st->p_dep.n_nuclides;
        double rn = nvs_rel_l2(o0, r0, B * M);
        double rt = nvs_rel_l2(o1, r1, B);
        int ok = (rn < 1e-4 && rt < 1e-4);
        snprintf(out, out_sz, "n=%.2e tot=%.2e", rn, rt);
        return ok;
    } else if (st->kind == NVS_KINETICS) {
        size_t B = st->p_kin.batch;
        double ry = nvs_rel_l2(o0, r0, B * 8u);
        double rpk = nvs_rel_l2(o1, r1, B);
        double ren = nvs_rel_l2(o2, r2, B);
        int ok = (ry < 2e-4 && rpk < 2e-4 && ren < 2e-4);
        snprintf(out, out_sz, "y=%.2e pk=%.2e en=%.2e", ry, rpk, ren);
        return ok;
    } else if (st->kind == NVS_NEM3D) {
        size_t nn = (size_t)st->p_nem.nx * st->p_nem.ny * st->p_nem.nz;
        double dk = isfinite(o2[0]) ? fabs((double)o2[0] - (double)r2[0]) : INFINITY;
        double rp = nvs_rel_l2(o0, r0, 2u * nn);
        int ok = (dk < 2e-4 && rp < 3e-3);
        snprintf(out, out_sz, "dk=%.2e phi=%.2e", dk, rp);
        return ok;
    } else if (st->kind == NVS_SUBCHANNEL) {
        size_t bnz = (size_t)st->p_sub.batch * st->p_sub.nz;
        const float *o3 = (side == VS_OURS) ? (const float *)st->m_out3.contents : st->b_out3;
        const float *o4 = (side == VS_OURS) ? (const float *)st->m_out4.contents : st->b_out4;
        const float *o5 = (side == VS_OURS) ? (const float *)st->m_out5.contents : st->b_out5;
        double rh = nvs_rel_l2(o0, r0, bnz);
        double rt = nvs_rel_l2(o3, r1, bnz * 5u);
        double rdn = nvs_rel_l2(o4, r2, bnz);
        double rfb = nvs_rel_l2(o5, r3, bnz);
        int ok = (rh < 1e-4 && rt < 1e-4 && rdn < 5e-4 && rfb < 5e-4);
        snprintf(out, out_sz, "h=%.2e tf=%.2e dn=%.2e fb=%.2e", rh, rt, rdn, rfb);
        return ok;
    } else {
        size_t nc = (size_t)st->p_adj.nx * st->p_adj.ny * st->p_adj.nz;
        size_t P = st->p_adj.n_perturbs;
        double dk = isfinite(o2[0]) ? fabs((double)o2[0] - (double)r2[0]) : INFINITY;
        double rp = nvs_rel_l2(o0, r0, 2u * nc);
        double rdr = nvs_rel_l2(o1, r1, P);
        int ok = (dk < 2e-4 && rp < 3e-3 && rdr < 5e-3);
        snprintf(out, out_sz, "dk=%.2e adj=%.2e drho=%.2e", dk, rp, rdr);
        return ok;
    }
}

static bm_status nuc_vs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns)
{
    BmNucVsState *st = (__bridge BmNucVsState *)vstate;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void nuc_vs_release(void *vstate)
{
    if (vstate != NULL) {
        BmNucVsState *st = (__bridge_transfer BmNucVsState *)vstate;
        (void)st;
    }
}

static void fill_vs_2g_core(uint32_t nx, uint32_t ny, uint32_t nz,
                            float *d, float *sr, float *nsf, float *ss,
                            float *chi, float *pinit, float *rb)
{
    size_t xy = (size_t)nx * ny, nc = xy * nz;
    if (ss) memset(ss, 0, 4u * nc * 4u);
    if (chi) { chi[0] = 0.96f; chi[1] = 0.04f; }
    for (uint32_t iz = 0u; iz < nz; iz++) {
        double sz = sin(NVS_PI * ((double)iz + 0.5) / (double)nz);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double sy = sin(NVS_PI * ((double)iy + 0.5) / (double)ny);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double sx = sin(NVS_PI * ((double)ix + 0.5) / (double)nx);
                size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                int inner = (ix >= nx / 4u && ix < (3u * nx) / 4u &&
                             iy >= ny / 4u && iy < (3u * ny) / 4u);
                d[id] = inner ? 1.48f : 1.60f;
                d[nc + id] = inner ? 0.38f : 0.43f;
                sr[id] = inner ? 0.025f : 0.028f;
                sr[nc + id] = inner ? 0.082f : 0.070f;
                nsf[id] = inner ? 0.0088f : 0.0068f;
                nsf[nc + id] = inner ? 0.140f : 0.105f;
                if (ss) {
                    ss[1u * nc + id] = inner ? 0.017f : 0.019f;
                    ss[2u * nc + id] = 0.0006f;
                }
                if (pinit) {
                    double base = sx * sy * sz;
                    double pert = 1.0 + 0.12 * cos(2.0 * NVS_PI * (double)ix / (double)nx);
                    pinit[id] = (float)(base * pert + 0.05);
                    pinit[nc + id] = (float)(0.22 * base * pert + 0.01);
                }
                if (rb) rb[id] = ((ix ^ iy ^ iz) & 1u) ? 0.0f : 1.0f;
            }
        }
    }
}

bm_status vs_nuclear_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) return BM_ERR_ARG;
        nvs_case kind;
        int want_dims = 0;
        bm_nuclear_mode ours_mode = BM_NUCLEAR_GPU;
        if (strcmp(request->name, "gpu.nuclear.diff3d.f32") == 0) {
            kind = NVS_DIFF3D; want_dims = 3; ours_mode = BM_NUCLEAR_GPU;
        } else if (strcmp(request->name, "nuclear.hetero.deplete.f32") == 0) {
            kind = NVS_DEPLETE; want_dims = 2; ours_mode = BM_NUCLEAR_HETERO;
        } else if (strcmp(request->name, "nuclear.hetero.kinetics.f32") == 0) {
            kind = NVS_KINETICS; want_dims = 2; ours_mode = BM_NUCLEAR_HETERO;
        } else if (strcmp(request->name, "gpu.nuclear.nem3d.f32") == 0) {
            kind = NVS_NEM3D; want_dims = 3; ours_mode = BM_NUCLEAR_GPU;
        } else if (strcmp(request->name, "nuclear.hetero.subchannel.f32") == 0) {
            kind = NVS_SUBCHANNEL; want_dims = 2; ours_mode = BM_NUCLEAR_HETERO;
        } else if (strcmp(request->name, "gpu.nuclear.adjoint.f32") == 0) {
            kind = NVS_ADJOINT; want_dims = 4; ours_mode = BM_NUCLEAR_GPU;
        } else {
            snprintf(message, message_size, "unknown nuclear case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dim %d out of uint32 range", i);
                return BM_ERR_RANGE;
            }
        }

        bm_status ms = open_nvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmNucVsState *st = [BmNucVsState new];
        st->kind = kind;
        st->q_gcd = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        ms = bm_gpu_nuclear_create((__bridge void *)g_nvs_dev, (__bridge void *)g_nvs_q,
                                   ours_mode, &st->ours_ctx, message, message_size);
        if (ms != BM_OK) return ms;

        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        double bytes = 0.0, flops = 0.0;
        nvs_cand cands[12];
        int ncands = 0;

        if (kind == NVS_DIFF3D) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1], nz = (uint32_t)request->dims[2];
            uint64_t nc = (uint64_t)nx * ny * nz;
            if (nx < BM_NUCLEAR_DIFF_MIN_DIM || nx > BM_NUCLEAR_DIFF_MAX_DIM ||
                ny < BM_NUCLEAR_DIFF_MIN_DIM || ny > BM_NUCLEAR_DIFF_MAX_DIM ||
                nz < BM_NUCLEAR_DIFF_MIN_DIM || nz > BM_NUCLEAR_DIFF_MAX_DIM ||
                nc > BM_NUCLEAR_DIFF_MAX_CELLS) {
                snprintf(message, message_size, "diff3d dims out of limits");
                return BM_ERR_RANGE;
            }
            if (nc * 220ull > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "diff3d exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            uint64_t gnc = 2ull * nc;
            memset(&st->p_diff, 0, sizeof st->p_diff);
            st->p_diff.nx = nx; st->p_diff.ny = ny; st->p_diff.nz = nz;
            st->p_diff.n_groups = 2u; st->p_diff.max_outer = 24u; st->p_diff.n_inner = 4u;
            st->p_diff.dx = 10.0f; st->p_diff.dy = 10.0f; st->p_diff.dz = 10.0f;
            st->p_diff.omega = 1.35f; st->p_diff.tol = 1e-5f;

            st->b_in0 = (float *)malloc((size_t)gnc * 4u);
            st->b_in1 = (float *)malloc((size_t)gnc * 4u);
            st->b_in2 = (float *)malloc((size_t)gnc * 4u);
            st->b_in3 = (float *)malloc((size_t)(4ull * nc) * 4u);
            st->b_in4 = (float *)malloc(8u);
            st->b_in5 = (float *)malloc((size_t)gnc * 4u);
            st->b_in6 = (float *)malloc((size_t)nc * 4u);
            st->b_out0 = (float *)malloc((size_t)gnc * 4u);
            st->b_out1 = (float *)malloc((size_t)nc * 4u);
            st->b_out2 = (float *)malloc(4u);
            st->w0 = (float *)malloc((size_t)nc * 4u);
            st->w1 = (float *)malloc((size_t)nc * 4u);
            st->w2 = (float *)malloc((size_t)nc * 4u);
            st->m_in0 = new_nvs_sh(gnc * 4ull); st->m_in1 = new_nvs_sh(gnc * 4ull);
            st->m_in2 = new_nvs_sh(gnc * 4ull); st->m_in3 = new_nvs_sh(4ull * nc * 4ull);
            st->m_in4 = new_nvs_sh(8ull); st->m_in5 = new_nvs_sh(gnc * 4ull);
            st->m_out0 = new_nvs_sh(gnc * 4ull); st->m_out1 = new_nvs_sh(nc * 4ull);
            st->m_out2 = new_nvs_sh(4ull);
            st->mg_in0 = new_nvs_sh(gnc * 4ull); st->mg_in1 = new_nvs_sh(gnc * 4ull);
            st->mg_in2 = new_nvs_sh(gnc * 4ull); st->mg_in3 = new_nvs_sh(4ull * nc * 4ull);
            st->mg_in4 = new_nvs_sh(8ull); st->mg_in5 = new_nvs_sh(gnc * 4ull);
            st->mg_in6 = new_nvs_sh(nc * 4ull);
            st->mg_a0 = new_nvs_sh(gnc * 4ull); st->mg_a1 = new_nvs_sh(4ull);
            st->mg_a2 = new_nvs_sh(gnc * 4ull); st->mg_a3 = new_nvs_sh(gnc * 4ull);
            st->mg_a4 = new_nvs_sh(gnc * 4ull); st->mg_a5 = new_nvs_sh(gnc * 4ull);
            st->mg_out0 = new_nvs_sh(gnc * 4ull); st->mg_out1 = new_nvs_sh(nc * 4ull);
            st->mg_out2 = new_nvs_sh(4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_in4 ||
                !st->b_in5 || !st->b_in6 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->w0 || !st->w1 || !st->w2 || !st->m_in0 || !st->m_in1 || !st->m_in2 ||
                !st->m_in3 || !st->m_in4 || !st->m_in5 || !st->m_out0 || !st->m_out1 ||
                !st->m_out2 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_in3 ||
                !st->mg_in4 || !st->mg_in5 || !st->mg_in6 || !st->mg_a0 || !st->mg_a1 ||
                !st->mg_a2 || !st->mg_a3 || !st->mg_a4 || !st->mg_a5 || !st->mg_out0 ||
                !st->mg_out1 || !st->mg_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_vs_2g_core(nx, ny, nz, st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                            st->b_in4, st->b_in5, st->b_in6);
            if (!nvs_build_mg2g(st, nx, ny, nz, 10.0f, 10.0f, 10.0f, st->b_in0, st->b_in1)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)gnc * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)gnc * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)gnc * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)(4ull * nc) * 4u);
            memcpy(st->m_in4.contents, st->b_in4, 8u);
            memcpy(st->m_in5.contents, st->b_in5, (size_t)gnc * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)gnc * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)gnc * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)gnc * 4u);
            memcpy(st->mg_in3.contents, st->b_in3, (size_t)(4ull * nc) * 4u);
            memcpy(st->mg_in4.contents, st->b_in4, 8u);
            memcpy(st->mg_in5.contents, st->b_in5, (size_t)gnc * 4u);
            memcpy(st->mg_in6.contents, st->b_in6, (size_t)nc * 4u);
            build_diff3d_mpsgraphs(st, 0);

            ref0 = (float *)malloc((size_t)gnc * 4u);
            ref1 = (float *)malloc((size_t)nc * 4u);
            ref2 = (float *)malloc(4u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_nuclear_diff3d_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                           st->b_in4, st->b_in5, ref0, ref1, ref2, NULL,
                                           &st->p_diff, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)(gnc * 4u + 4ull * nc + nc) * 4.0;
            flops = (double)st->p_diff.max_outer * (double)gnc * 64.0;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_VDSP;
            cands[ncands++] = NC_MG_EX1; cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0; cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;  cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;  cands[ncands++] = NC_MG_L0_EV;
        } else if (kind == NVS_DEPLETE) {
            uint32_t B = (uint32_t)request->dims[0], M = (uint32_t)request->dims[1];
            if (B < 1u || B > BM_NUCLEAR_DEPLETE_MAX_BATCH ||
                M < 1u || M > BM_NUCLEAR_DEPLETE_MAX_NUCLIDES) {
                snprintf(message, message_size, "deplete dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t bm = (uint64_t)B * M, bm2 = bm * M;
            if (bm2 * 48ull > NVS_MAX_MEM_BYTES || bm2 * 4ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "deplete exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_dep, 0, sizeof st->p_dep);
            st->p_dep.batch = B; st->p_dep.n_nuclides = M;
            st->p_dep.mode = BM_NUCLEAR_DEPLETE_BATCH_MAT;
            st->p_dep.dt = 86400.0f;

            st->thr_stride = 2u * (size_t)M * M + 2u * (size_t)M;
            st->b_in0 = (float *)malloc((size_t)bm * 4u);
            st->b_in1 = (float *)calloc((size_t)bm2, 4u);
            st->b_out0 = (float *)malloc((size_t)bm * 4u);
            st->b_out1 = (float *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)NVS_PARTS * st->thr_stride * 4u);
            st->dw0 = (double *)malloc((size_t)NVS_PARTS * st->thr_stride * sizeof(double));
            st->iw0 = (__LAPACK_int *)malloc((size_t)NVS_PARTS * M * sizeof(__LAPACK_int));
            st->m_in0 = new_nvs_sh(bm * 4ull); st->m_in1 = new_nvs_sh(bm2 * 4ull);
            st->m_out0 = new_nvs_sh(bm * 4ull); st->m_out1 = new_nvs_sh((uint64_t)B * 4ull);
            st->mg_in0 = new_nvs_sh(bm * 4ull); st->mg_in1 = new_nvs_sh(bm2 * 4ull);
            st->mg_out0 = new_nvs_sh(bm * 4ull); st->mg_out1 = new_nvs_sh((uint64_t)B * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->w0 ||
                !st->dw0 || !st->iw0 || !st->m_in0 || !st->m_in1 || !st->m_out0 ||
                !st->m_out1 || !st->mg_in0 || !st->mg_in1 || !st->mg_out0 || !st->mg_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                float sc = 1.0f + 0.04f * (float)(b & 15u);
                float *A = st->b_in1 + (size_t)b * M * M;
                for (uint32_t i = 0u; i < M; i++) {
                    st->b_in0[(size_t)b * M + i] = (i == 0u) ? (1.0f + 0.01f * (float)(b & 31u)) : (0.04f / (float)(i + 1u));
                    float lam = (i % 6u == 2u) ? (2.5e-4f * sc) : (1.5e-7f * (float)(i + 1u) * sc);
                    A[(size_t)i * M + i] = -lam;
                    if (i + 1u < M) A[(size_t)(i + 1u) * M + i] = 0.85f * lam;
                    if (i + 2u < M && (i & 1u)) A[(size_t)(i + 2u) * M + i] = 0.15f * lam;
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bm * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)bm2 * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)bm * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)bm2 * 4u);
            build_deplete_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bm * 4u);
            ref1 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); return BM_ERR_MEMORY; }
            ms = bm_cpu_nuclear_deplete_f32(st->b_in0, st->b_in1, NULL, NULL, ref0, ref1, &st->p_dep, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); return ms; }

            bytes = (double)(bm2 + 2ull * bm + B) * 4.0;
            flops = 8.0 * (double)B * ((8.0 / 3.0) * (double)M * M * M + 16.0 * (double)M * M);
            cands[ncands++] = NC_LAPACK;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_MG_EX1; cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0; cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;  cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;  cands[ncands++] = NC_MG_L0_EV;
        } else if (kind == NVS_KINETICS) {
            uint32_t B = (uint32_t)request->dims[0], nt = (uint32_t)request->dims[1];
            if (B < 1u || B > BM_NUCLEAR_KIN_MAX_BATCH || nt < 1u || nt > BM_NUCLEAR_KIN_MAX_STEPS) {
                snprintf(message, message_size, "kinetics dims out of limits");
                return BM_ERR_RANGE;
            }
            if ((uint64_t)B * 256ull > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "kinetics exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_kin, 0, sizeof st->p_kin);
            st->p_kin.batch = B; st->p_kin.n_steps = nt; st->p_kin.dt = 0.002f;
            st->p_kin.lambda_gen = 1e-4f; st->p_kin.alpha_doppler = -3e-5f;
            st->p_kin.kappa_power = 1e4f; st->p_kin.heat_cap = 1e6f;
            st->p_kin.h_cool = 5e3f; st->p_kin.t_ref = 600.0f;
            st->p_kin.flags = BM_NUCLEAR_KIN_FLAG_INIT_EQUIL;

            st->thr_stride = 1920u;
            st->b_in0 = (float *)calloc((size_t)B * 8u, 4u);
            st->b_in1 = (float *)malloc(24u);
            st->b_in2 = (float *)malloc(24u);
            st->b_in3 = (float *)malloc((size_t)B * 16u);
            st->b_out0 = (float *)malloc((size_t)B * 32u);
            st->b_out1 = (float *)malloc((size_t)B * 4u);
            st->b_out2 = (float *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)NVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_nvs_sh((uint64_t)B * 32ull); st->m_in1 = new_nvs_sh(24ull);
            st->m_in2 = new_nvs_sh(24ull); st->m_in3 = new_nvs_sh((uint64_t)B * 16ull);
            st->m_out0 = new_nvs_sh((uint64_t)B * 32ull); st->m_out1 = new_nvs_sh((uint64_t)B * 4ull);
            st->m_out2 = new_nvs_sh((uint64_t)B * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_in2 || !st->m_in3 || !st->m_out0 || !st->m_out1 || !st->m_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            const float beta[6] = {0.000215f, 0.001424f, 0.001274f, 0.002568f, 0.000748f, 0.000273f};
            const float lam[6] = {0.0124f, 0.0305f, 0.111f, 0.301f, 1.14f, 3.01f};
            memcpy(st->b_in1, beta, 24u); memcpy(st->b_in2, lam, 24u);
            for (uint32_t b = 0u; b < B; b++) {
                st->b_in0[b * 8u] = 1.0f + 0.02f * (float)(b & 15u);
                st->b_in0[b * 8u + 7u] = 590.0f + 1.0f * (float)(b & 31u);
                st->b_in3[b * 4u] = 0.0015f + 0.0001f * (float)(b & 15u);
                st->b_in3[b * 4u + 1u] = 0.0005f;
                st->b_in3[b * 4u + 2u] = 0.25f;
                st->b_in3[b * 4u + 3u] = 0.0f;
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)B * 32u);
            memcpy(st->m_in1.contents, st->b_in1, 24u);
            memcpy(st->m_in2.contents, st->b_in2, 24u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 16u);

            ref0 = (float *)malloc((size_t)B * 32u);
            ref1 = (float *)malloc((size_t)B * 4u);
            ref2 = (float *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_nuclear_kinetics_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3, NULL,
                                             ref0, ref1, ref2, NULL, &st->p_kin, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)B * 88.0;
            flops = (double)B * (double)nt * 220.0;
            cands[ncands++] = NC_VFORCE;
            cands[ncands++] = NC_GCD10;
        } else if (kind == NVS_NEM3D) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1], nz = (uint32_t)request->dims[2];
            uint64_t nn = (uint64_t)nx * ny * nz;
            if (nx < BM_NUCLEAR_NEM_MIN_DIM || nx > BM_NUCLEAR_NEM_MAX_DIM ||
                ny < BM_NUCLEAR_NEM_MIN_DIM || ny > BM_NUCLEAR_NEM_MAX_DIM ||
                nz < BM_NUCLEAR_NEM_MIN_DIM || nz > BM_NUCLEAR_NEM_MAX_DIM ||
                nn > BM_NUCLEAR_NEM_MAX_NODES) {
                snprintf(message, message_size, "nem3d dims out of limits");
                return BM_ERR_RANGE;
            }
            if (nn * 320ull > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "nem3d exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            uint64_t gnn = 2ull * nn;
            uint64_t nfx = (uint64_t)(nx + 1u) * ny * nz;
            uint64_t nfy = (uint64_t)nx * (ny + 1u) * nz;
            uint64_t nfz = (uint64_t)nx * ny * (nz + 1u);
            memset(&st->p_nem, 0, sizeof st->p_nem);
            st->p_nem.nx = nx; st->p_nem.ny = ny; st->p_nem.nz = nz;
            st->p_nem.n_cycles = 4u; st->p_nem.n_cmfd_outer = 6u; st->p_nem.n_cmfd_inner = 4u;
            st->p_nem.hx = 20.0f; st->p_nem.hy = 20.0f; st->p_nem.hz = 20.0f;
            st->p_nem.chi1 = 1.0f; st->p_nem.chi2 = 0.0f; st->p_nem.omega = 1.25f;
            st->p_nem.flags = BM_NUCLEAR_NEM_FLAG_FIXED_ITERS;

            st->b_in0 = (float *)malloc((size_t)gnn * 4u);
            st->b_in1 = (float *)malloc((size_t)gnn * 4u);
            st->b_in2 = (float *)malloc((size_t)gnn * 4u);
            st->b_in3 = (float *)malloc((size_t)nn * 4u);
            st->b_in4 = NULL; // homogeneous ADF=1 for exact comparison with MPSGraph
            st->b_in6 = (float *)malloc((size_t)nn * 4u);
            st->b_out0 = (float *)malloc((size_t)gnn * 4u);
            st->b_out1 = (float *)malloc((size_t)nn * 4u);
            st->b_out2 = (float *)malloc(16u);
            st->w0 = (float *)malloc((size_t)(2ull * nfx) * 4u);
            st->w1 = (float *)malloc((size_t)(2ull * nfy) * 4u);
            st->w2 = (float *)malloc((size_t)(2ull * nfz) * 4u);
            st->w3 = (float *)malloc((size_t)(2ull * nfx) * 4u);
            st->w4 = (float *)malloc((size_t)(2ull * nfy) * 4u);
            st->w5 = (float *)malloc((size_t)(2ull * nfz) * 4u);
            st->w6 = (float *)malloc((size_t)gnn * 4u); st->w7 = (float *)malloc((size_t)gnn * 4u);
            st->w8 = (float *)malloc((size_t)gnn * 4u); st->w9 = (float *)malloc((size_t)gnn * 4u);
            st->w10 = (float *)malloc((size_t)gnn * 4u); st->w11 = (float *)malloc((size_t)gnn * 4u);
            st->w12 = (float *)malloc((size_t)gnn * 4u); st->w13 = (float *)malloc((size_t)gnn * 4u);
            st->w14 = (float *)malloc((size_t)gnn * 4u); st->w15 = (float *)malloc((size_t)gnn * 4u);
            st->dw0 = (double *)malloc((size_t)gnn * 4u); // holds sf_cur + rhs_g
            st->m_in0 = new_nvs_sh(gnn * 4ull); st->m_in1 = new_nvs_sh(gnn * 4ull);
            st->m_in2 = new_nvs_sh(gnn * 4ull); st->m_in3 = new_nvs_sh(nn * 4ull);
            st->m_out0 = new_nvs_sh(gnn * 4ull); st->m_out1 = new_nvs_sh(nn * 4ull);
            st->m_out2 = new_nvs_sh(16ull);
            st->mg_in0 = new_nvs_sh(gnn * 4ull); st->mg_in1 = new_nvs_sh(gnn * 4ull);
            st->mg_in2 = new_nvs_sh(gnn * 4ull); st->mg_in3 = new_nvs_sh(nn * 4ull);
            st->mg_in6 = new_nvs_sh(nn * 4ull);
            st->mg_a0 = new_nvs_sh(gnn * 4ull); st->mg_a1 = new_nvs_sh(4ull);
            st->mg_out0 = new_nvs_sh(gnn * 4ull); st->mg_out1 = new_nvs_sh(nn * 4ull);
            st->mg_out2 = new_nvs_sh(16ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_in6 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 || !st->w1 || !st->w2 ||
                !st->w3 || !st->w4 || !st->w5 || !st->w6 || !st->w7 || !st->w8 || !st->w9 ||
                !st->w10 || !st->w11 || !st->w12 || !st->w13 || !st->w14 || !st->w15 ||
                !st->dw0 || !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->mg_in0 || !st->mg_in1 ||
                !st->mg_in2 || !st->mg_in3 || !st->mg_in6 || !st->mg_a0 || !st->mg_a1 ||
                !st->mg_out0 || !st->mg_out1 || !st->mg_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_vs_2g_core(nx, ny, nz, st->b_in0, st->b_in1, st->b_in2, NULL, NULL, NULL, st->b_in6);
            for (size_t i = 0u; i < (size_t)nn; i++) st->b_in3[i] = 0.017f;
            memcpy(st->m_in0.contents, st->b_in0, (size_t)gnn * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)gnn * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)gnn * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)nn * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)gnn * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)gnn * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)gnn * 4u);
            memcpy(st->mg_in3.contents, st->b_in3, (size_t)nn * 4u);
            memcpy(st->mg_in6.contents, st->b_in6, (size_t)nn * 4u);
            build_nem3d_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)gnn * 4u);
            ref1 = (float *)malloc((size_t)nn * 4u);
            ref2 = (float *)malloc(16u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_nuclear_nem3d_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3, NULL,
                                          NULL, ref0, NULL, NULL, NULL, ref1, ref2, &st->p_nem, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            bytes = (double)(gnn * 4u + 2u * nn) * 4.0;
            flops = (double)st->p_nem.n_cycles * (double)nn * 2200.0;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_VDSP;
            cands[ncands++] = NC_MG_EX1; cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0; cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;  cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;  cands[ncands++] = NC_MG_L0_EV;
        } else if (kind == NVS_SUBCHANNEL) {
            uint32_t B = (uint32_t)request->dims[0], nz = (uint32_t)request->dims[1];
            if (B < 1u || B > BM_NUCLEAR_SUB_MAX_BATCH || nz < 1u || nz > BM_NUCLEAR_SUB_MAX_NZ) {
                snprintf(message, message_size, "subchannel dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t bnz = (uint64_t)B * nz;
            if (bnz * 112ull > NVS_MAX_MEM_BYTES || bnz * 20ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "subchannel exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_sub, 0, sizeof st->p_sub);
            st->p_sub.batch = B; st->p_sub.nz = nz; st->p_sub.dz = 3.66f / (float)nz;
            st->p_sub.a_flow = 8.79e-5f; st->p_sub.d_hyd = 1.18e-2f;
            st->p_sub.r_fuel = 4.10e-3f; st->p_sub.t_gap = 8.5e-5f; st->p_sub.t_clad = 5.7e-4f;
            st->p_sub.k_fuel0 = 3.8f; st->p_sub.k_fuel_t = 2.5e-4f;
            st->p_sub.gravity = 9.80665f; st->p_sub.f_rough = 1e-4f; st->p_sub.v_gj = 0.2f;
            st->p_sub.beta_l = 0.002f; st->p_sub.alpha_doppler = -3e-5f; st->p_sub.alpha_mod = 1.5e-4f;

            st->thr_stride = 1344u;
            st->b_in0 = (float *)malloc((size_t)bnz * 4u);
            st->b_in1 = (float *)malloc((size_t)B * 16u);
            st->b_out0 = (float *)malloc((size_t)bnz * 4u);
            st->b_out1 = (float *)malloc((size_t)bnz * 4u);
            st->b_out2 = (float *)malloc((size_t)bnz * 4u);
            st->b_out3 = (float *)malloc((size_t)bnz * 20u);
            st->b_out4 = (float *)malloc((size_t)bnz * 4u);
            st->b_out5 = (float *)malloc((size_t)bnz * 4u);
            st->b_out6 = (float *)malloc((size_t)B * 16u);
            st->w0 = (float *)malloc((size_t)NVS_PARTS * st->thr_stride * 4u);
            st->m_in0 = new_nvs_sh(bnz * 4ull); st->m_in1 = new_nvs_sh((uint64_t)B * 16ull);
            st->m_out0 = new_nvs_sh(bnz * 4ull); st->m_out1 = new_nvs_sh(bnz * 4ull);
            st->m_out2 = new_nvs_sh(bnz * 4ull); st->m_out3 = new_nvs_sh(bnz * 20ull);
            st->m_out4 = new_nvs_sh(bnz * 4ull); st->m_out5 = new_nvs_sh(bnz * 4ull);
            st->m_out6 = new_nvs_sh((uint64_t)B * 16ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !st->b_out4 || !st->b_out5 || !st->b_out6 || !st->w0 ||
                !st->m_in0 || !st->m_in1 || !st->m_out0 || !st->m_out1 || !st->m_out2 ||
                !st->m_out3 || !st->m_out4 || !st->m_out5 || !st->m_out6) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                st->b_in1[b * 4u] = 0.30f + 0.01f * (float)(b & 15u);
                st->b_in1[b * 4u + 1u] = 1.28e6f + 1.5e4f * (float)(b & 7u);
                st->b_in1[b * 4u + 2u] = 15.5e6f;
                st->b_in1[b * 4u + 3u] = 0.75f + 0.08f * (float)(b & 7u);
                for (uint32_t k = 0u; k < nz; k++) {
                    st->b_in0[(size_t)b * nz + k] = (float)(26000.0 * sin(NVS_PI * ((double)k + 0.5) / (double)nz));
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bnz * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)B * 16u);

            ref0 = (float *)malloc((size_t)bnz * 4u);
            ref1 = (float *)malloc((size_t)bnz * 20u);
            ref2 = (float *)malloc((size_t)bnz * 4u);
            ref3 = (float *)malloc((size_t)bnz * 4u);
            float *rp_tmp = (float *)malloc((size_t)bnz * 4u);
            float *rv_tmp = (float *)malloc((size_t)bnz * 4u);
            if (!ref0 || !ref1 || !ref2 || !ref3 || !rp_tmp || !rv_tmp) {
                free(ref0); free(ref1); free(ref2); free(ref3); free(rp_tmp); free(rv_tmp);
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_nuclear_subchannel_f32(st->b_in0, st->b_in1, ref0, rp_tmp, rv_tmp,
                                               ref1, ref2, ref3, NULL, &st->p_sub, NULL);
            free(rp_tmp); free(rv_tmp);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); free(ref3); return ms; }

            bytes = (double)(bnz * 11ull + (uint64_t)B * 8ull) * 4.0;
            flops = (double)bnz * 185.0;
            cands[ncands++] = NC_VFORCE;
            cands[ncands++] = NC_GCD10;
        } else {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1];
            uint32_t nz = (uint32_t)request->dims[2], P = (uint32_t)request->dims[3];
            uint64_t nc = (uint64_t)nx * ny * nz, gnc = 2ull * nc;
            if (nx < BM_NUCLEAR_DIFF_MIN_DIM || nx > BM_NUCLEAR_DIFF_MAX_DIM ||
                ny < BM_NUCLEAR_DIFF_MIN_DIM || ny > BM_NUCLEAR_DIFF_MAX_DIM ||
                nz < BM_NUCLEAR_DIFF_MIN_DIM || nz > BM_NUCLEAR_DIFF_MAX_DIM ||
                nc > BM_NUCLEAR_DIFF_MAX_CELLS || P < 1u || P > BM_NUCLEAR_ADJ_MAX_PERTURBS) {
                snprintf(message, message_size, "adjoint dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t p_bytes = (uint64_t)P * gnc * 4ull;
            if (p_bytes > (uint64_t)UINT32_MAX || p_bytes * 10ull + nc * 220ull > NVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "adjoint exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_adj, 0, sizeof st->p_adj);
            st->p_adj.nx = nx; st->p_adj.ny = ny; st->p_adj.nz = nz;
            st->p_adj.n_groups = 2u; st->p_adj.n_perturbs = P;
            st->p_adj.max_outer = 24u; st->p_adj.n_inner = 4u;
            st->p_adj.dx = 10.0f; st->p_adj.dy = 10.0f; st->p_adj.dz = 10.0f;
            st->p_adj.omega = 1.35f; st->p_adj.tol = 1e-5f; st->p_adj.beta_phys = 0.0065f;

            st->b_in0 = (float *)malloc((size_t)gnc * 4u);
            st->b_in1 = (float *)malloc((size_t)gnc * 4u);
            st->b_in2 = (float *)malloc((size_t)gnc * 4u);
            st->b_in3 = (float *)malloc((size_t)(4ull * nc) * 4u);
            st->b_in4 = (float *)malloc(8u);
            st->b_in5 = (float *)malloc(8u);
            st->b_in6 = (float *)malloc(8u);
            st->b_in7 = (float *)malloc((size_t)gnc * 4u);
            st->b_in8 = (float *)malloc((size_t)p_bytes);
            st->b_in9 = (float *)malloc((size_t)p_bytes);
            st->b_in10 = (float *)malloc((size_t)p_bytes);
            st->b_out0 = (float *)malloc((size_t)gnc * 4u);
            st->b_out1 = (float *)malloc((size_t)P * 4u);
            st->b_out2 = (float *)malloc(16u);
            st->w0 = (float *)malloc((size_t)nc * 4u); st->w1 = (float *)malloc((size_t)nc * 4u);
            st->w2 = (float *)malloc((size_t)nc * 4u); st->w3 = (float *)malloc((size_t)gnc * 4u);
            st->w4 = (float *)malloc((size_t)gnc * 4u); st->w5 = (float *)malloc((size_t)gnc * 4u);
            st->w6 = (float *)malloc((size_t)nc * 4u); // rb mask
            st->m_in0 = new_nvs_sh(gnc * 4ull); st->m_in1 = new_nvs_sh(gnc * 4ull);
            st->m_in2 = new_nvs_sh(gnc * 4ull); st->m_in3 = new_nvs_sh(4ull * nc * 4ull);
            st->m_in4 = new_nvs_sh(8ull); st->m_in5 = new_nvs_sh(8ull); st->m_in6 = new_nvs_sh(8ull);
            st->m_in7 = new_nvs_sh(gnc * 4ull); st->m_in8 = new_nvs_sh(p_bytes);
            st->m_in9 = new_nvs_sh(p_bytes); st->m_in10 = new_nvs_sh(p_bytes);
            st->m_out0 = new_nvs_sh(gnc * 4ull); st->m_out1 = new_nvs_sh((uint64_t)P * 4ull);
            st->m_out2 = new_nvs_sh(16ull);
            st->mg_in0 = new_nvs_sh(gnc * 4ull); st->mg_in1 = new_nvs_sh(gnc * 4ull);
            st->mg_in2 = new_nvs_sh(gnc * 4ull); st->mg_in3 = new_nvs_sh(4ull * nc * 4ull);
            st->mg_in4 = new_nvs_sh(8ull); st->mg_in5 = new_nvs_sh(gnc * 4ull);
            st->mg_in6 = new_nvs_sh(nc * 4ull); st->mg_in7 = new_nvs_sh(p_bytes);
            st->mg_in8 = new_nvs_sh(p_bytes); st->mg_in9 = new_nvs_sh(p_bytes);
            st->mg_a0 = new_nvs_sh(gnc * 4ull); st->mg_a1 = new_nvs_sh(4ull);
            st->mg_a2 = new_nvs_sh(gnc * 4ull); st->mg_a3 = new_nvs_sh(gnc * 4ull);
            st->mg_a4 = new_nvs_sh(gnc * 4ull); st->mg_a5 = new_nvs_sh(gnc * 4ull);
            st->mg_a6 = new_nvs_sh(gnc * 4ull);
            st->mg_out0 = new_nvs_sh(gnc * 4ull); st->mg_out1 = new_nvs_sh((uint64_t)P * 4ull);
            st->mg_out2 = new_nvs_sh(16ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_in4 ||
                !st->b_in5 || !st->b_in6 || !st->b_in7 || !st->b_in8 || !st->b_in9 ||
                !st->b_in10 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 ||
                !st->w1 || !st->w2 || !st->w3 || !st->w4 || !st->w5 || !st->w6 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_in4 ||
                !st->m_in5 || !st->m_in6 || !st->m_in7 || !st->m_in8 || !st->m_in9 ||
                !st->m_in10 || !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_in2 || !st->mg_in3 || !st->mg_in4 || !st->mg_in5 ||
                !st->mg_in6 || !st->mg_in7 || !st->mg_in8 || !st->mg_in9 || !st->mg_a0 ||
                !st->mg_a1 || !st->mg_a2 || !st->mg_a3 || !st->mg_a4 || !st->mg_a5 ||
                !st->mg_a6 || !st->mg_out0 || !st->mg_out1 || !st->mg_out2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            fill_vs_2g_core(nx, ny, nz, st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                            st->b_in4, st->b_in7, st->w6);
            st->b_in5[0] = 1.0f; st->b_in5[1] = 0.0f;
            st->b_in6[0] = 1e-7f; st->b_in6[1] = 4.5e-6f;
            // Compute converged forward flux & keff_fwd once as problem setup
            bm_nuclear_diff3d_params dp = {0};
            dp.nx = nx; dp.ny = ny; dp.nz = nz; dp.n_groups = 2u;
            dp.max_outer = 24u; dp.n_inner = 4u; dp.dx = dp.dy = dp.dz = 10.0f;
            dp.omega = 1.35f; dp.tol = 1e-5f;
            float kf = 1.0f;
            float *pf_tmp = (float *)malloc((size_t)gnc * 4u);
            if (!pf_tmp) return BM_ERR_MEMORY;
            ms = bm_cpu_nuclear_diff3d_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                           st->b_in4, st->b_in7, pf_tmp, NULL, &kf, NULL, &dp, NULL);
            if (ms != BM_OK) { free(pf_tmp); return ms; }
            memcpy(st->b_in7, pf_tmp, (size_t)gnc * 4u);
            free(pf_tmp);
            st->p_adj.keff_fwd = kf;

            for (uint32_t pid = 0u; pid < P; pid++) {
                float s1 = 1e-4f * (float)((pid % 5u) + 1u);
                float s2 = 5e-5f * (float)((pid % 3u) + 1u);
                float s3 = 8e-4f * (float)((pid % 4u) + 1u);
                float *psr = st->b_in8 + (size_t)pid * gnc;
                float *pnsf = st->b_in9 + (size_t)pid * gnc;
                float *pdd = st->b_in10 + (size_t)pid * gnc;
                for (size_t i = 0u; i < (size_t)nc; i++) {
                    psr[i] = 0.2f * s1; psr[nc + i] = s1;
                    pnsf[i] = 0.1f * s2; pnsf[nc + i] = s2;
                    pdd[i] = s3; pdd[nc + i] = 0.3f * s3;
                }
            }
            if (!nvs_build_mg2g(st, nx, ny, nz, 10.0f, 10.0f, 10.0f, st->b_in0, st->b_in1)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ref0 = (float *)malloc((size_t)gnc * 4u);
            ref1 = (float *)malloc((size_t)P * 4u);
            ref2 = (float *)malloc(16u);
            if (!ref0 || !ref1 || !ref2) { free(ref0); free(ref1); free(ref2); return BM_ERR_MEMORY; }
            ms = bm_cpu_nuclear_adjoint_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                            st->b_in4, st->b_in5, st->b_in6, st->b_in7,
                                            st->b_in8, st->b_in9, st->b_in10, NULL,
                                            ref0, ref1, ref2, &st->p_adj, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); free(ref2); return ms; }

            // Fill MPSGraph buffers (incl. s_diff sensitivity in mg_a6 computed via base_adjoint_cpu)
            base_adjoint_cpu(st, 0);
            memcpy(st->m_in0.contents, st->b_in0, (size_t)gnc * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)gnc * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)gnc * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)(4ull * nc) * 4u);
            memcpy(st->m_in4.contents, st->b_in4, 8u);
            memcpy(st->m_in5.contents, st->b_in5, 8u);
            memcpy(st->m_in6.contents, st->b_in6, 8u);
            memcpy(st->m_in7.contents, st->b_in7, (size_t)gnc * 4u);
            memcpy(st->m_in8.contents, st->b_in8, (size_t)p_bytes);
            memcpy(st->m_in9.contents, st->b_in9, (size_t)p_bytes);
            memcpy(st->m_in10.contents, st->b_in10, (size_t)p_bytes);
            memcpy(st->mg_in0.contents, st->b_in0, (size_t)gnc * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)gnc * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)gnc * 4u);
            memcpy(st->mg_in3.contents, st->b_in3, (size_t)(4ull * nc) * 4u);
            memcpy(st->mg_in4.contents, st->b_in4, 8u);
            memcpy(st->mg_in5.contents, st->b_in7, (size_t)gnc * 4u);
            memcpy(st->mg_in6.contents, st->w6, (size_t)nc * 4u);
            memcpy(st->mg_in7.contents, st->b_in8, (size_t)p_bytes);
            memcpy(st->mg_in8.contents, st->b_in9, (size_t)p_bytes);
            memcpy(st->mg_in9.contents, st->b_in10, (size_t)p_bytes);
            memcpy(st->mg_a6.contents, st->w5, (size_t)gnc * 4u);
            build_diff3d_mpsgraphs(st, 1);

            bytes = (double)(3ull * p_bytes + (gnc * 5ull + 4ull * nc) * 4ull);
            flops = (double)st->p_adj.max_outer * (double)gnc * 64.0 + (double)P * (double)gnc * 10.0;
            cands[ncands++] = NC_GCD10;
            cands[ncands++] = NC_VDSP;
            cands[ncands++] = NC_MG_EX1; cands[ncands++] = NC_MG_EX1_EV;
            cands[ncands++] = NC_MG_EX0; cands[ncands++] = NC_MG_EX0_EV;
            cands[ncands++] = NC_MG_L1;  cands[ncands++] = NC_MG_L1_EV;
            cands[ncands++] = NC_MG_L0;  cands[ncands++] = NC_MG_L0_EV;
        }

        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, NC_GCD10);
        pair->check_pass[VS_OURS] = verify_side(st, VS_OURS, NC_GCD10, ref0, ref1, ref2, ref3,
                                                pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            nvs_cand c = cands[ci];
            if (skip_slow_mpsg && nvs_is_mpsg(c)) {
                nvs_add_trial(pair->trials, sizeof pair->trials, nvs_cand_name(c), INFINITY, 0);
                continue;
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            if (nvs_is_mpsg(c) && best_pass && verify_ns >= 2000000000ull &&
                (double)verify_ns > 50.0 * best_shown) {
                skip_slow_mpsg = 1;
            }
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, c);
                c_pass = verify_side(st, VS_BASE, c, ref0, ref1, ref2, ref3, c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < NVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[NVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < NVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = nvs_median_d(samp, NVS_TRIAL_SAMPLES);
                }
            }
            nvs_add_trial(pair->trials, sizeof pair->trials, nvs_cand_name(c), med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? nvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) ||
                (!best_pass && sh < best_shown) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref0); free(ref1); free(ref2); free(ref3);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s", nvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        if (ours_mode == BM_NUCLEAR_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 6; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = nuc_vs_sample;
        pair->release = nuc_vs_release;
        return BM_OK;
    }
}
