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

#include <baremetal/porous.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define PVS_PARTS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 8000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_SETTLE_CALLS 8
#define PVS_MG_MAX_LV 12u
#define PVS_PI 3.14159265358979323846264338327950288

typedef enum pvs_case {
    PVS_DARCY3D = 0,
    PVS_IMPES = 1,
    PVS_BIOT = 2,
    PVS_DUAL_PORO = 3,
    PVS_TRANSPORT = 4,
    PVS_ESMDA = 5,
} pvs_case;

typedef enum pvs_cand {
    PC_GCD10 = 0,
    PC_VDSP = 1,
    PC_VFORCE = 2,
    PC_BLAS_LAP = 3,
    PC_MG_EX1 = 4,
    PC_MG_EX1_EV = 5,
    PC_MG_EX0 = 6,
    PC_MG_EX0_EV = 7,
    PC_MG_L1 = 8,
    PC_MG_L1_EV = 9,
    PC_MG_L0 = 10,
    PC_MG_L0_EV = 11,
} pvs_cand;

static const char *pvs_cand_name(pvs_cand c)
{
    switch (c) {
    case PC_GCD10: return "gcd10";
    case PC_VDSP: return "vdsp";
    case PC_VFORCE: return "vforce";
    case PC_BLAS_LAP: return "blas+lap";
    case PC_MG_EX1: return "ex1";
    case PC_MG_EX1_EV: return "ex1.ev";
    case PC_MG_EX0: return "ex0";
    case PC_MG_EX0_EV: return "ex0.ev";
    case PC_MG_L1: return "l1";
    case PC_MG_L1_EV: return "l1.ev";
    case PC_MG_L0: return "l0";
    case PC_MG_L0_EV: return "l0.ev";
    }
    return "unknown";
}

static int pvs_is_mpsg(pvs_cand c)
{
    return c >= PC_MG_EX1 && c <= PC_MG_L0_EV;
}

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_queue;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status open_pvs_metal(char *message, size_t message_size)
{
    if (g_pvs_dev != nil) return BM_OK;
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
    g_pvs_dev = dev;
    g_pvs_queue = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_pvs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 0u ? bytes : 64u;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_pvs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_pvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_pvs_sig;
        [cb encodeSignalEvent:g_pvs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_pvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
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

static int pvs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pvs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), pvs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double pvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void pvs_add_trial(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static uint64_t pvs_rng(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double pvs_u01(uint64_t *s)
{
    return (double)(pvs_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double pvs_rel_l2(const float *a, const float *b, size_t n)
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

static inline float pvs_harm(float a, float b)
{
    const float lo = a < b ? a : b;
    const float hi = a < b ? b : a;
    if (hi <= 0.0f) return 0.0f;
    return lo / (0.5f + 0.5f * (lo / hi));
}

// ---------------------------------------------------------------------------
// Bit-Identical Philox4x32-10 Normal Generator (matching engine contract)
// ---------------------------------------------------------------------------

#pragma STDC FP_CONTRACT OFF
static inline void pvs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32u), lo0 = (uint32_t)p0;
        const uint32_t hi1 = (uint32_t)(p1 >> 32u), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

static inline float pvs_exact_logf_u01(float x)
{
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof bits);
    int32_t e = (int32_t)((bits >> 23u) & 0xFFu) - 126;
    bits = (bits & 0x007FFFFFu) | 0x3F000000u;
    float m = 0.0f;
    memcpy(&m, &bits, sizeof m);
    if (m < 0.7071067811865475f) { m *= 2.0f; e -= 1; }
    const float f = m - 1.0f;
    const float f2 = f * f;
    float p = 7.0376836292e-2f;
    p = p * f + -1.1514610310e-1f;
    p = p * f + 1.1676998740e-1f;
    p = p * f + -1.2420140846e-1f;
    p = p * f + 1.4249322787e-1f;
    p = p * f + -1.6668057665e-1f;
    p = p * f + 2.0000714765e-1f;
    p = p * f + -2.4999993993e-1f;
    p = p * f + 3.3333331174e-1f;
    const float ef = (float)e;
    const float poly = ((p * (f2 * f)) - (0.5f * f2)) + f;
    return (poly + (ef * -2.12194440e-4f)) + (ef * 0.693359375f);
}

static inline void pvs_exact_sincos_turn(float u, float *s_out, float *c_out)
{
    const float x = u * 8.0f;
    const uint32_t oct = (uint32_t)x & 7u;
    const float frac = x - (float)((uint32_t)x);
    const float t = (((oct & 1u) != 0u) ? (1.0f - frac) : frac) * 0.7853981634f;
    const float t2 = t * t;
    const float sp =
        t * (1.0f + t2 * (-1.66666657e-1f +
                          t2 * (8.33330210e-3f + t2 * -1.98074187e-4f)));
    const float cp =
        1.0f + t2 * (-0.5f + t2 * (4.16666418e-2f + t2 * -1.38873163e-3f));
    const float a = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? sp : cp);
    const float b = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? cp : sp);
    *s_out = (oct >= 4u) ? -a : a;
    *c_out = (oct >= 2u && oct <= 5u) ? -b : b;
}

static inline void pvs_philox_normal4(uint32_t c0, uint32_t c1, uint32_t c2,
                                      uint32_t c3, uint32_t k0, uint32_t k1,
                                      float z[4])
{
    uint32_t r[4];
    pvs_philox4x32_10(c0, c1, c2, c3, k0, k1, r);
    const float inv24 = 1.0f / 16777216.0f;
    const float u0 = ((float)(r[0] >> 8u) + 0.5f) * inv24;
    const float u1 = ((float)(r[1] >> 8u) + 0.5f) * inv24;
    const float u2 = ((float)(r[2] >> 8u) + 0.5f) * inv24;
    const float u3 = ((float)(r[3] >> 8u) + 0.5f) * inv24;
    const float rad0 = sqrtf(-2.0f * pvs_exact_logf_u01(u0));
    const float rad1 = sqrtf(-2.0f * pvs_exact_logf_u01(u2));
    float s0 = 0.0f, c_0 = 0.0f, s1 = 0.0f, c_1 = 0.0f;
    pvs_exact_sincos_turn(u1, &s0, &c_0);
    pvs_exact_sincos_turn(u3, &s1, &c_1);
    z[0] = rad0 * c_0; z[1] = rad0 * s0;
    z[2] = rad1 * c_1; z[3] = rad1 * s1;
}
#pragma STDC FP_CONTRACT DEFAULT

// ---------------------------------------------------------------------------
// MPSGraph Single-Step / Ping-Pong Program Wrapper (ex1/ex0/l1/l0 + .ev)
// ---------------------------------------------------------------------------

@interface BmPorousMgStep : NSObject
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

@implementation BmPorousMgStep
@end

static BmPorousMgStep *pvs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmPorousMgStep *s = [BmPorousMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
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

static BmPorousMgStep *pvs_clone_step(
    BmPorousMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmPorousMgStep *s = [BmPorousMgStep new];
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

static void pvs_encode_step(MPSCommandBuffer *mcb, BmPorousMgStep *s)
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

@interface BmPorousMgProg : NSObject
@property(nonatomic, strong) BmPorousMgStep *pre;
@property(nonatomic, strong) BmPorousMgStep *step0;
@property(nonatomic, strong) BmPorousMgStep *step1;
@property(nonatomic, strong) BmPorousMgStep *post;
@property(nonatomic, strong) NSArray<BmPorousMgStep *> *steps;
@property(nonatomic) uint32_t nIters;
@end

@implementation BmPorousMgProg
@end

// ---------------------------------------------------------------------------
// Pre-Allocated Zero-Malloc CPU Multigrid Hierarchy (Darcy / IMPES / Biot)
// ---------------------------------------------------------------------------

typedef struct pvs_mg_lv {
    uint32_t nx, ny, nz;
    size_t n;
    float *tx, *ty, *tz, *dbc, *diag, *r, *z, *res;
} pvs_mg_lv;

typedef struct pvs_mg_hier {
    uint32_t n_levels;
    pvs_mg_lv lv[PVS_MG_MAX_LV];
    float *raw;
    float *cg_r, *cg_z, *cg_d, *cg_q, *b_rhs;
} pvs_mg_hier;

static int pvs_mg_alloc(pvs_mg_hier *h, uint32_t nx, uint32_t ny, uint32_t nz)
{
    memset(h, 0, sizeof *h);
    uint32_t cx = nx, cy = ny, cz = nz, l = 0u;
    size_t tot = 0u;
    while (l < PVS_MG_MAX_LV) {
        h->lv[l].nx = cx; h->lv[l].ny = cy; h->lv[l].nz = cz;
        h->lv[l].n = (size_t)cx * cy * cz;
        tot += h->lv[l].n;
        l++;
        if (l >= PVS_MG_MAX_LV || (cx <= 4u && cy <= 4u && cz <= 4u)) break;
        const uint32_t nx2 = cx > 1u ? (cx + 1u) >> 1u : 1u;
        const uint32_t ny2 = cy > 1u ? (cy + 1u) >> 1u : 1u;
        const uint32_t nz2 = cz > 1u ? (cz + 1u) >> 1u : 1u;
        if (nx2 == cx && ny2 == cy && nz2 == cz) break;
        cx = nx2; cy = ny2; cz = nz2;
    }
    h->n_levels = l;
    const size_t n0 = h->lv[0].n;
    h->raw = (float *)calloc(tot * 8u + n0 * 5u, sizeof(float));
    if (!h->raw) return 0;
    float *p = h->raw;
    for (uint32_t k = 0u; k < l; k++) {
        const size_t nk = h->lv[k].n;
        h->lv[k].tx = p; p += nk;
        h->lv[k].ty = p; p += nk;
        h->lv[k].tz = p; p += nk;
        h->lv[k].dbc = p; p += nk;
        h->lv[k].diag = p; p += nk;
        h->lv[k].r = p; p += nk;
        h->lv[k].z = p; p += nk;
        h->lv[k].res = p; p += nk;
    }
    h->cg_r = p; p += n0;
    h->cg_z = p; p += n0;
    h->cg_d = p; p += n0;
    h->cg_q = p; p += n0;
    h->b_rhs = p;
    return 1;
}

static void pvs_mg_free(pvs_mg_hier *h)
{
    free(h->raw);
    memset(h, 0, sizeof *h);
}

typedef struct pvs_biot_lv {
    uint32_t nx, ny;
    float dx, dy, vol_scale;
    size_t n;
    float *r, *z, *res, *tmp;
} pvs_biot_lv;

typedef struct pvs_biot_hier {
    uint32_t n_levels;
    float lam, mu, h_mod, eig_hi, eig_lo;
    pvs_biot_lv lv[PVS_MG_MAX_LV];
    float *raw;
    float *el_b, *el_r, *el_z, *el_d, *el_q, *p_old, *p_prev, *div_old, *div_cur;
} pvs_biot_hier;

static int pvs_biot_alloc(pvs_biot_hier *eh, const bm_porous_biot_desc *d)
{
    memset(eh, 0, sizeof *eh);
    eh->lam = d->lame_lambda;
    eh->mu = d->lame_mu;
    eh->h_mod = eh->lam + 2.0f * eh->mu;
    eh->eig_hi = 2.05f * (2.0f * eh->lam + 2.0f * eh->mu) / eh->h_mod;
    if (eh->eig_hi < 2.05f) eh->eig_hi = 2.05f;
    eh->eig_lo = 0.20f * eh->eig_hi;

    uint32_t cx = d->nx, cy = d->ny, l = 0u;
    float dx = d->dx, dy = d->dy;
    size_t tot = 0u;
    while (l < PVS_MG_MAX_LV) {
        eh->lv[l].nx = cx; eh->lv[l].ny = cy;
        eh->lv[l].dx = dx; eh->lv[l].dy = dy;
        eh->lv[l].vol_scale = (dx * dy) / (d->dx * d->dy);
        eh->lv[l].n = (size_t)cx * cy;
        tot += eh->lv[l].n;
        l++;
        const int can_x = (cx >= 4u);
        const int can_y = (cy >= 4u);
        if (l >= PVS_MG_MAX_LV || eh->lv[l - 1u].n <= 256u || (!can_x && !can_y)) break;
        if (can_x) {
            const uint32_t nx2 = (cx + 1u) >> 1u;
            dx *= (float)cx / (float)nx2;
            cx = nx2;
        }
        if (can_y) {
            const uint32_t ny2 = (cy + 1u) >> 1u;
            dy *= (float)cy / (float)ny2;
            cy = ny2;
        }
    }
    eh->n_levels = l;
    const size_t n0 = eh->lv[0].n;
    eh->raw = (float *)calloc(tot * 8u + n0 * 14u, sizeof(float));
    if (!eh->raw) return 0;
    float *p = eh->raw;
    for (uint32_t k = 0u; k < l; k++) {
        const size_t c = eh->lv[k].n * 2u;
        eh->lv[k].r = p; p += c;
        eh->lv[k].z = p; p += c;
        eh->lv[k].res = p; p += c;
        eh->lv[k].tmp = p; p += c;
    }
    eh->el_b = p; p += 2u * n0;
    eh->el_r = p; p += 2u * n0;
    eh->el_z = p; p += 2u * n0;
    eh->el_d = p; p += 2u * n0;
    eh->el_q = p; p += 2u * n0;
    eh->p_old = p; p += n0;
    eh->p_prev = p; p += n0;
    eh->div_old = p; p += n0;
    eh->div_cur = p;
    return 1;
}

static void pvs_biot_free(pvs_biot_hier *eh)
{
    free(eh->raw);
    memset(eh, 0, sizeof *eh);
}

// ---------------------------------------------------------------------------
// ObjC-Managed Benchmark State (ARC-Safe & OOM-Safe Teardown)
// ---------------------------------------------------------------------------

@interface BmPorousVsState : NSObject {
@public
    pvs_case kase;
    pvs_cand base_cand;
    bm_gpu_porous *ctx;

    bm_porous_darcy3d_desc d_darcy;
    bm_porous_impes_desc d_impes;
    bm_porous_biot_desc d_biot;
    bm_porous_dual_poro_desc d_dp;
    bm_porous_transport_desc d_trans;
    bm_porous_esmda_desc d_esmda;

    // Independent CPU base inputs, outputs, and zero-malloc scratch
    float *b_in0, *b_in1, *b_in2, *b_in3, *b_in4;
    uint32_t *b_u0;
    float *b_out0, *b_out1, *b_out2, *b_out3;
    float *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7;
    pvs_mg_hier mg;
    pvs_biot_hier biot_el;

    // Independent Metal buffers for ours
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3, m_in4, m_in5;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3;

    // Independent Metal buffers for MPSGraph baselines
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3, mg_in4, mg_in5;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3;
    id<MTLBuffer> mg_b0, mg_b1, mg_b2, mg_b3;
    id<MTLBuffer> mg_c0, mg_c1, mg_c2, mg_c3;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2, mg_out3;
    id<MTLBuffer> mg_eps;

    BmPorousMgProg *mg_progs[4]; // 0=ex1, 1=ex0, 2=l1, 3=l0
}
@end

@implementation BmPorousVsState
- (void)dealloc
{
    if (ctx != NULL) {
        bm_gpu_porous_free(ctx);
        ctx = NULL;
    }
    pvs_mg_free(&mg);
    pvs_biot_free(&biot_el);
    free(b_in0); free(b_in1); free(b_in2); free(b_in3); free(b_in4);
    free(b_u0);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3);
    free(w0); free(w1); free(w2); free(w3);
    free(w4); free(w5); free(w6); free(w7);
}
@end

// ---------------------------------------------------------------------------
// Shared Zero-Malloc 10-Core GCD / Accelerate vDSP MG-PCG Routines
// ---------------------------------------------------------------------------

static double pvs_dot(const float *a, const float *b, size_t n, int use_vdsp)
{
    if (use_vdsp && n <= (size_t)INT_MAX) {
        float s = 0.0f;
        vDSP_dotpr(a, 1, b, 1, &s, (vDSP_Length)n);
        return (double)s;
    }
    double partial_arr[PVS_PARTS] = {0};
    double *partial = partial_arr;
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const size_t lo = (n * tid) / PVS_PARTS;
                       const size_t hi = (n * (tid + 1u)) / PVS_PARTS;
                       double acc = 0.0;
                       for (size_t i = lo; i < hi; i++) {
                           acc += (double)a[i] * (double)b[i];
                       }
                       partial[tid] = acc;
                   });
    double s = 0.0;
    for (uint32_t t = 0u; t < PVS_PARTS; t++) s += partial_arr[t];
    return s;
}

static void pvs_axpy(float *y, float a, const float *x, size_t n, int use_vdsp)
{
    if (use_vdsp && n <= (size_t)INT_MAX) {
        vDSP_vsma(x, 1, &a, y, 1, y, 1, (vDSP_Length)n);
        return;
    }
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const size_t lo = (n * tid) / PVS_PARTS;
                       const size_t hi = (n * (tid + 1u)) / PVS_PARTS;
                       for (size_t i = lo; i < hi; i++) y[i] += a * x[i];
                   });
}

static void pvs_xpay(float *d, const float *z, float beta, size_t n,
                     int use_vdsp)
{
    if (use_vdsp && n <= (size_t)INT_MAX) {
        vDSP_vsma(d, 1, &beta, z, 1, d, 1, (vDSP_Length)n);
        return;
    }
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const size_t lo = (n * tid) / PVS_PARTS;
                       const size_t hi = (n * (tid + 1u)) / PVS_PARTS;
                       for (size_t i = lo; i < hi; i++) d[i] = z[i] + beta * d[i];
                   });
}

static void pvs_mg_build_diag(pvs_mg_lv *lv)
{
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = nz * ny;
    dispatch_apply(tot_rows >= 64u ? PVS_PARTS : 1u,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t parts = tot_rows >= 64u ? PVS_PARTS : 1u;
                       const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / parts);
                       const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / parts);
                       for (uint32_t gr = r0; gr < r1; gr++) {
                           const uint32_t k = gr / ny, j = gr - k * ny;
                           const size_t row = (size_t)gr * nx;
                           for (uint32_t i = 0u; i < nx; i++) {
                               const size_t id = row + i;
                               float dg = lv->dbc[id];
                               if (i > 0u) dg += lv->tx[id - 1u];
                               if (i + 1u < nx) dg += lv->tx[id];
                               if (j > 0u) dg += lv->ty[id - nx];
                               if (j + 1u < ny) dg += lv->ty[id];
                               if (k > 0u) dg += lv->tz[id - sxy];
                               if (k + 1u < nz) dg += lv->tz[id];
                               lv->diag[id] = dg;
                           }
                       }
                   });
}

static void pvs_mg_coarsen(pvs_mg_hier *h)
{
    pvs_mg_build_diag(&h->lv[0]);
    for (uint32_t l = 0u; l + 1u < h->n_levels; l++) {
        const pvs_mg_lv *f = &h->lv[l];
        pvs_mg_lv *c = &h->lv[l + 1u];
        const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz;
        const size_t fsxy = (size_t)fnx * fny;
        const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
        const uint32_t tot_rows = cnz * cny;
        dispatch_apply(tot_rows >= 32u ? PVS_PARTS : 1u,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const uint32_t parts = tot_rows >= 32u ? PVS_PARTS : 1u;
                           const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / parts);
                           const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / parts);
                           for (uint32_t gr = r0; gr < r1; gr++) {
                               const uint32_t ck = gr / cny, cj = gr - ck * cny;
                               const uint32_t fk0 = ck * 2u, fk1 = (fk0 + 1u < fnz) ? (fk0 + 1u) : fk0;
                               const uint32_t fj0 = cj * 2u, fj1 = (fj0 + 1u < fny) ? (fj0 + 1u) : fj0;
                               const size_t crow = (size_t)gr * cnx;
                               for (uint32_t ci = 0u; ci < cnx; ci++) {
                                   const uint32_t fi0 = ci * 2u, fi1 = (fi0 + 1u < fnx) ? (fi0 + 1u) : fi0;
                                   float s_dbc = 0.0f, s_tx = 0.0f, s_ty = 0.0f, s_tz = 0.0f;
                                   for (uint32_t fk = fk0; fk <= fk1; fk++) {
                                       for (uint32_t fj = fj0; fj <= fj1; fj++) {
                                           const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
                                           s_dbc += f->dbc[frow + fi0];
                                           if (fi1 != fi0) s_dbc += f->dbc[frow + fi1];
                                           if (ci + 1u < cnx) s_tx += f->tx[frow + fi1];
                                       }
                                       if (cj + 1u < cny) {
                                           const size_t frow = (size_t)fk * fsxy + (size_t)fj1 * fnx;
                                           s_ty += f->ty[frow + fi0];
                                           if (fi1 != fi0) s_ty += f->ty[frow + fi1];
                                       }
                                   }
                                   if (ck + 1u < cnz) {
                                       for (uint32_t fj = fj0; fj <= fj1; fj++) {
                                           const size_t frow = (size_t)fk1 * fsxy + (size_t)fj * fnx;
                                           s_tz += f->tz[frow + fi0];
                                           if (fi1 != fi0) s_tz += f->tz[frow + fi1];
                                       }
                                   }
                                   c->dbc[crow + ci] = s_dbc;
                                   c->tx[crow + ci] = s_tx;
                                   c->ty[crow + ci] = s_ty;
                                   c->tz[crow + ci] = s_tz;
                               }
                           }
                       });
        pvs_mg_build_diag(c);
    }
}

static void pvs_mg_apply_a(const pvs_mg_lv *lv, const float *x, float *y,
                           const float *rhs_opt)
{
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = nz * ny;
    const uint32_t parts = (lv->n >= 8192u && tot_rows >= PVS_PARTS) ? PVS_PARTS : 1u;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / parts);
                       const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / parts);
                       for (uint32_t gr = r0; gr < r1; gr++) {
                           const uint32_t k = gr / ny, j = gr - k * ny;
                           const size_t row = (size_t)gr * nx;
                           for (uint32_t i = 0u; i < nx; i++) {
                               const size_t id = row + i;
                               float ax = lv->diag[id] * x[id];
                               if (i > 0u) ax -= lv->tx[id - 1u] * x[id - 1u];
                               if (i + 1u < nx) ax -= lv->tx[id] * x[id + 1u];
                               if (j > 0u) ax -= lv->ty[id - nx] * x[id - nx];
                               if (j + 1u < ny) ax -= lv->ty[id] * x[id + nx];
                               if (k > 0u) ax -= lv->tz[id - sxy] * x[id - sxy];
                               if (k + 1u < nz) ax -= lv->tz[id] * x[id + sxy];
                               y[id] = rhs_opt ? (rhs_opt[id] - ax) : ax;
                           }
                       }
                   });
}

static void pvs_mg_rbgs(const pvs_mg_lv *lv, const float *r, float *z,
                        uint32_t color)
{
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = nz * ny;
    const uint32_t parts = (lv->n >= 8192u && tot_rows >= PVS_PARTS) ? PVS_PARTS : 1u;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / parts);
                       const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / parts);
                       for (uint32_t gr = r0; gr < r1; gr++) {
                           const uint32_t k = gr / ny, j = gr - k * ny;
                           const size_t row = (size_t)gr * nx;
                           const uint32_t i0 = (k + j + color) & 1u;
                           for (uint32_t i = i0; i < nx; i += 2u) {
                               const size_t id = row + i;
                               const float d = lv->diag[id];
                               if (d <= 0.0f) continue;
                               float s = r[id];
                               if (i > 0u) s += lv->tx[id - 1u] * z[id - 1u];
                               if (i + 1u < nx) s += lv->tx[id] * z[id + 1u];
                               if (j > 0u) s += lv->ty[id - nx] * z[id - nx];
                               if (j + 1u < ny) s += lv->ty[id] * z[id + nx];
                               if (k > 0u) s += lv->tz[id - sxy] * z[id - sxy];
                               if (k + 1u < nz) s += lv->tz[id] * z[id + sxy];
                               z[id] = s / d;
                           }
                       }
                   });
}

static void pvs_mg_vcycle(pvs_mg_hier *h, uint32_t l, const float *r, float *z)
{
    pvs_mg_lv *lv = &h->lv[l];
    memset(z, 0, lv->n * sizeof(float));
    if (l + 1u == h->n_levels) {
        for (int s = 0; s < 10; s++) {
            pvs_mg_rbgs(lv, r, z, 0u);
            pvs_mg_rbgs(lv, r, z, 1u);
        }
        for (int s = 0; s < 10; s++) {
            pvs_mg_rbgs(lv, r, z, 1u);
            pvs_mg_rbgs(lv, r, z, 0u);
        }
        return;
    }
    for (int s = 0; s < 2; s++) {
        pvs_mg_rbgs(lv, r, z, 0u);
        pvs_mg_rbgs(lv, r, z, 1u);
    }
    pvs_mg_apply_a(lv, z, lv->res, r);
    pvs_mg_lv *c = &h->lv[l + 1u];
    const uint32_t fnx = lv->nx, fny = lv->ny, fnz = lv->nz;
    const size_t fsxy = (size_t)fnx * fny;
    const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
    const size_t csxy = (size_t)cnx * cny;
    for (uint32_t ck = 0u; ck < cnz; ck++) {
        const uint32_t fk0 = ck * 2u, fk1 = (fk0 + 1u < fnz) ? (fk0 + 1u) : fk0;
        for (uint32_t cj = 0u; cj < cny; cj++) {
            const uint32_t fj0 = cj * 2u, fj1 = (fj0 + 1u < fny) ? (fj0 + 1u) : fj0;
            for (uint32_t ci = 0u; ci < cnx; ci++) {
                const uint32_t fi0 = ci * 2u;
                const int has_x1 = (fi0 + 1u < fnx);
                float sum = 0.0f;
                for (uint32_t fk = fk0; fk <= fk1; fk++) {
                    for (uint32_t fj = fj0; fj <= fj1; fj++) {
                        const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
                        sum += lv->res[frow + fi0];
                        if (has_x1) sum += lv->res[frow + fi0 + 1u];
                    }
                }
                c->r[(size_t)ck * csxy + (size_t)cj * cnx + ci] = sum;
            }
        }
    }
    pvs_mg_vcycle(h, l + 1u, c->r, c->z);
    for (uint32_t fk = 0u; fk < fnz; fk++) {
        const uint32_t ck = fk >> 1u;
        for (uint32_t fj = 0u; fj < fny; fj++) {
            const uint32_t cj = fj >> 1u;
            const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
            const size_t crow = (size_t)ck * csxy + (size_t)cj * cnx;
            for (uint32_t fi = 0u; fi < fnx; fi++) {
                z[frow + fi] += c->z[crow + (fi >> 1u)];
            }
        }
    }
    for (int s = 0; s < 2; s++) {
        pvs_mg_rbgs(lv, r, z, 1u);
        pvs_mg_rbgs(lv, r, z, 0u);
    }
}

static void pvs_mg_pcg(pvs_mg_hier *h, const float *b, float *x, int warm_start,
                       uint32_t max_iters, float tol, int use_vdsp)
{
    const size_t n = h->lv[0].n;
    float b_max = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        const float a = fabsf(b[i]);
        if (a > b_max) b_max = a;
    }
    if (b_max == 0.0f) {
        if (!warm_start) memset(x, 0, n * sizeof(float));
        return;
    }
    float *r = h->cg_r, *z = h->cg_z, *d = h->cg_d, *q = h->cg_q;
    for (size_t i = 0u; i < n; i++) r[i] = b[i] / b_max;
    const double b_norm = sqrt(pvs_dot(r, r, n, use_vdsp));
    if (warm_start) {
        for (size_t i = 0u; i < n; i++) x[i] /= b_max;
        pvs_mg_apply_a(&h->lv[0], x, q, NULL);
        for (size_t i = 0u; i < n; i++) r[i] -= q[i];
    } else {
        memset(x, 0, n * sizeof(float));
    }
    double r_norm = sqrt(pvs_dot(r, r, n, use_vdsp));
    if (r_norm > (double)tol * b_norm) {
        pvs_mg_vcycle(h, 0u, r, z);
        memcpy(d, z, n * sizeof(float));
        double rz = pvs_dot(r, z, n, use_vdsp);
        for (uint32_t it = 0u; it < max_iters; it++) {
            pvs_mg_apply_a(&h->lv[0], d, q, NULL);
            const double dq = pvs_dot(d, q, n, use_vdsp);
            if (!isfinite(dq) || dq <= 0.0) break;
            const float alpha = (float)(rz / dq);
            pvs_axpy(x, alpha, d, n, use_vdsp);
            pvs_axpy(r, -alpha, q, n, use_vdsp);
            r_norm = sqrt(pvs_dot(r, r, n, use_vdsp));
            if (r_norm <= (double)tol * b_norm) break;
            pvs_mg_vcycle(h, 0u, r, z);
            const double rz_new = pvs_dot(r, z, n, use_vdsp);
            if (!isfinite(rz_new) || rz_new <= 0.0 || rz <= 0.0) break;
            pvs_xpay(d, z, (float)(rz_new / rz), n, use_vdsp);
            rz = rz_new;
        }
    }
    for (size_t i = 0u; i < n; i++) x[i] *= b_max;
}

// ---------------------------------------------------------------------------
// 1. Darcy3D CPU Baselines (gcd10, vdsp)
// ---------------------------------------------------------------------------

static void base_darcy3d_cpu(BmPorousVsState *st, int use_vdsp)
{
    const bm_porous_darcy3d_desc *d = &st->d_darcy;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz, sxy = (size_t)nx * ny;
    const float *perm = st->b_in0, *rhs = st->b_in1;
    float *p_out = st->b_out0, *ux = st->b_out1, *uy = st->b_out2, *uz = st->b_out3;

    float k_max = 0.0f;
    for (size_t i = 0u; i < n; i++) if (perm[i] > k_max) k_max = perm[i];
    const float h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));
    const float rx = h_max / d->dx, ry = h_max / d->dy, rz = h_max / d->dz;
    const float ax = rx * rx, ay = ry * ry, az = rz * rz;
    const float sa = sqrtf(d->mu) / sqrtf(k_max);
    pvs_mg_lv *f = &st->mg.lv[0];
    float *b_buf = st->mg.b_rhs;
    const uint32_t tot_rows = nz * ny;

    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / PVS_PARTS);
                       const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / PVS_PARTS);
                       for (uint32_t gr = r0; gr < r1; gr++) {
                           const uint32_t k = gr / ny, j = gr - k * ny;
                           const size_t row = (size_t)gr * nx;
                           for (uint32_t i = 0u; i < nx; i++) {
                               const size_t id = row + i;
                               const float kh = perm[id] / k_max;
                               f->tx[id] = (i + 1u < nx) ? pvs_harm(kh, perm[id + 1u] / k_max) * ax : 0.0f;
                               f->ty[id] = (j + 1u < ny) ? pvs_harm(kh, perm[id + nx] / k_max) * ay : 0.0f;
                               f->tz[id] = (k + 1u < nz) ? pvs_harm(kh, perm[id + sxy] / k_max) * az : 0.0f;
                               float dbc = 0.0f;
                               float bi = (((rhs[id] * h_max) * sa) * sa) * h_max;
                               if (i == 0u) { const float t = 2.0f * kh * ax; dbc += t; bi += t * d->p_left; }
                               if (i + 1u == nx) { const float t = 2.0f * kh * ax; dbc += t; bi += t * d->p_right; }
                               f->dbc[id] = dbc;
                               b_buf[id] = bi;
                           }
                       }
                   });
    pvs_mg_coarsen(&st->mg);
    pvs_mg_pcg(&st->mg, b_buf, p_out, 0, d->max_iters, d->tol, use_vdsp);

    const float idx_x = 1.0f / d->dx, idx_y = 1.0f / d->dy, idx_z = 1.0f / d->dz;
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / PVS_PARTS);
                       const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / PVS_PARTS);
                       for (uint32_t gr = r0; gr < r1; gr++) {
                           const uint32_t k = gr / ny, j = gr - k * ny;
                           const size_t crow = (size_t)gr * nx;
                           const size_t xrow = (size_t)gr * (nx + 1u);
                           ux[xrow] = -2.0f * (perm[crow] / d->mu) * (p_out[crow] - d->p_left) * idx_x;
                           for (uint32_t i = 1u; i < nx; i++) {
                               ux[xrow + i] = -(pvs_harm(perm[crow + i - 1u], perm[crow + i]) / d->mu) *
                                              (p_out[crow + i] - p_out[crow + i - 1u]) * idx_x;
                           }
                           ux[xrow + nx] = -2.0f * (perm[crow + nx - 1u] / d->mu) *
                                           (d->p_right - p_out[crow + nx - 1u]) * idx_x;
                           const size_t yrow = (size_t)k * (ny + 1u) * nx + (size_t)j * nx;
                           if (j == 0u) {
                               memset(uy + yrow, 0, nx * sizeof(float));
                           } else {
                               for (uint32_t i = 0u; i < nx; i++) {
                                   uy[yrow + i] = -(pvs_harm(perm[crow - nx + i], perm[crow + i]) / d->mu) *
                                                  (p_out[crow + i] - p_out[crow - nx + i]) * idx_y;
                               }
                           }
                           if (j + 1u == ny) memset(uy + yrow + nx, 0, nx * sizeof(float));
                           const size_t zrow = (size_t)k * sxy + (size_t)j * nx;
                           if (k == 0u) {
                               memset(uz + zrow, 0, nx * sizeof(float));
                           } else {
                               for (uint32_t i = 0u; i < nx; i++) {
                                   uz[zrow + i] = -(pvs_harm(perm[crow - sxy + i], perm[crow + i]) / d->mu) *
                                                  (p_out[crow + i] - p_out[crow - sxy + i]) * idx_z;
                               }
                           }
                           if (k + 1u == nz) memset(uz + (size_t)nz * sxy + (size_t)j * nx, 0, nx * sizeof(float));
                       }
                   });
}

// ---------------------------------------------------------------------------
// 2. IMPES 2D CPU Baselines (gcd10, vforce)
// ---------------------------------------------------------------------------

static void pvs_corey_batch(const bm_porous_impes_desc *d, const float *sw,
                            float *lw, float *lo, float *lt, float *fw,
                            float *pc, size_t n, int use_vforce)
{
    const float span = 1.0f - d->swr - d->sor;
    const float inv_nc = -1.0f / d->nc;
    if (use_vforce) {
        dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const size_t lo_i = (n * tid) / PVS_PARTS;
                           const size_t hi_i = (n * (tid + 1u)) / PVS_PARTS;
                           const int cnt = (int)(hi_i - lo_i);
                           if (cnt <= 0) return;
                           for (size_t i = lo_i; i < hi_i; i++) {
                               float se = (sw[i] - d->swr) / span;
                               if (se < 0.0f) se = 0.0f;
                               if (se > 1.0f) se = 1.0f;
                               lw[i] = se;
                               lo[i] = 1.0f - se;
                               pc[i] = se < 0.02f ? 0.02f : se;
                           }
                           float enw = d->nw, eno = d->no, enc = inv_nc;
                           vvpowsf(lw + lo_i, &enw, lw + lo_i, &cnt);
                           vvpowsf(lo + lo_i, &eno, lo + lo_i, &cnt);
                           if (d->pc_entry > 0.0f) vvpowsf(pc + lo_i, &enc, pc + lo_i, &cnt);
                           for (size_t i = lo_i; i < hi_i; i++) {
                               const float lwi = (d->krw_max * lw[i]) / d->mu_w;
                               const float loi = (d->kro_max * lo[i]) / d->mu_o;
                               const float lti = lwi + loi;
                               lw[i] = lwi; lo[i] = loi; lt[i] = lti;
                               fw[i] = lti > 0.0f ? (lwi / lti) : 0.0f;
                               pc[i] = d->pc_entry > 0.0f ? (d->pc_entry * pc[i]) : 0.0f;
                           }
                       });
        return;
    }
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const size_t lo_i = (n * tid) / PVS_PARTS;
                       const size_t hi_i = (n * (tid + 1u)) / PVS_PARTS;
                       for (size_t i = lo_i; i < hi_i; i++) {
                           float se = (sw[i] - d->swr) / span;
                           if (se < 0.0f) se = 0.0f;
                           if (se > 1.0f) se = 1.0f;
                           const float krw = d->krw_max * powf(se, d->nw);
                           const float kro = d->kro_max * powf(1.0f - se, d->no);
                           const float lwi = krw / d->mu_w, loi = kro / d->mu_o;
                           const float lti = lwi + loi;
                           lw[i] = lwi; lo[i] = loi; lt[i] = lti;
                           fw[i] = lti > 0.0f ? (lwi / lti) : 0.0f;
                           if (d->pc_entry > 0.0f) {
                               const float sec = se < 0.02f ? 0.02f : se;
                               pc[i] = d->pc_entry * powf(sec, inv_nc);
                           } else {
                               pc[i] = 0.0f;
                           }
                       }
                   });
}

static void base_impes_cpu(BmPorousVsState *st, int use_vforce)
{
    const bm_porous_impes_desc *d = &st->d_impes;
    const uint32_t nx = d->nx, ny = d->ny;
    const size_t n = (size_t)nx * ny;
    const float *perm = st->b_in0, *phi = st->b_in1, *sw_in = st->b_in2;
    float *p_out = st->b_out0, *sw_out = st->b_out1;
    float *lw = st->w0, *lo = st->w1, *lt = st->w2, *fw = st->w3;
    float *pc = st->w4, *keff = st->w5, *utx = st->w6, *uty = st->w7;
    float *sw_tmp = st->mg.cg_q; // reuse safely between pressure solves? No, use b_out2
    sw_tmp = st->b_out2;

    memcpy(sw_out, sw_in, n * sizeof(float));
    memset(p_out, 0, n * sizeof(float));
    const float h_max = fmaxf(d->dx, d->dy);
    const float rx = h_max / d->dx, ry = h_max / d->dy;
    const float ax = rx * rx, ay = ry * ry;
    const float dt_sub = d->dt / (float)d->n_substeps;
    const float sw_lo = d->swr, sw_hi = 1.0f - d->sor;
    pvs_mg_lv *f = &st->mg.lv[0];
    float *b_buf = st->mg.b_rhs;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        pvs_corey_batch(d, sw_out, lw, lo, lt, fw, pc, n, use_vforce);
        float k_max = 0.0f;
        for (size_t i = 0u; i < n; i++) {
            const float ke = perm[i] * lt[i];
            keff[i] = ke;
            if (ke > k_max) k_max = ke;
        }
        const float inv_km = 1.0f / k_max;
        dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / PVS_PARTS);
                           const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_PARTS);
                           for (uint32_t j = j0; j < j1; j++) {
                               const size_t row = (size_t)j * nx;
                               for (uint32_t i = 0u; i < nx; i++) {
                                   const size_t id = row + i;
                                   const float kh = keff[id] * inv_km;
                                   f->tx[id] = (i + 1u < nx) ? pvs_harm(kh, keff[id + 1u] * inv_km) * ax : 0.0f;
                                   f->ty[id] = (j + 1u < ny) ? pvs_harm(kh, keff[id + nx] * inv_km) * ay : 0.0f;
                                   f->tz[id] = 0.0f;
                                   float dbc = 0.0f, bi = 0.0f;
                                   if (i == 0u) bi += (d->u_inj / d->dx) * (h_max * h_max * inv_km);
                                   if (i + 1u == nx) { const float tr = 2.0f * kh * ax; dbc += tr; bi += tr * d->p_out; }
                                   if (d->pc_entry > 0.0f) {
                                       float div_pc = 0.0f;
                                       if (i + 1u < nx) {
                                           const float kp = pvs_harm(perm[id], perm[id + 1u]);
                                           div_pc += kp * 0.5f * (lw[id] + lw[id + 1u]) * (pc[id + 1u] - pc[id]) / (d->dx * d->dx);
                                       }
                                       if (i > 0u) {
                                           const float kp = pvs_harm(perm[id - 1u], perm[id]);
                                           div_pc -= kp * 0.5f * (lw[id - 1u] + lw[id]) * (pc[id] - pc[id - 1u]) / (d->dx * d->dx);
                                       }
                                       if (j + 1u < ny) {
                                           const float kp = pvs_harm(perm[id], perm[id + nx]);
                                           div_pc += kp * 0.5f * (lw[id] + lw[id + nx]) * (pc[id + nx] - pc[id]) / (d->dy * d->dy);
                                       }
                                       if (j > 0u) {
                                           const float kp = pvs_harm(perm[id - nx], perm[id]);
                                           div_pc -= kp * 0.5f * (lw[id - nx] + lw[id]) * (pc[id] - pc[id - nx]) / (d->dy * d->dy);
                                       }
                                       bi -= div_pc * (h_max * h_max * inv_km);
                                   }
                                   f->dbc[id] = dbc;
                                   b_buf[id] = bi;
                               }
                           }
                       });
        pvs_mg_coarsen(&st->mg);
        pvs_mg_pcg(&st->mg, b_buf, p_out, step > 0u, d->p_iters, d->p_tol, use_vforce);

        dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / PVS_PARTS);
                           const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_PARTS);
                           for (uint32_t j = j0; j < j1; j++) {
                               const size_t row = (size_t)j * nx;
                               for (uint32_t i = 0u; i < nx; i++) {
                                   const size_t id = row + i;
                                   if (i + 1u < nx) {
                                       float ut = -pvs_harm(keff[id], keff[id + 1u]) * (p_out[id + 1u] - p_out[id]) / d->dx;
                                       if (d->pc_entry > 0.0f) {
                                           ut += pvs_harm(perm[id], perm[id + 1u]) * 0.5f * (lw[id] + lw[id + 1u]) *
                                                 (pc[id + 1u] - pc[id]) / d->dx;
                                       }
                                       utx[id] = ut;
                                   } else {
                                       utx[id] = -2.0f * keff[id] * (d->p_out - p_out[id]) / d->dx;
                                   }
                                   if (j + 1u < ny) {
                                       float ut = -pvs_harm(keff[id], keff[id + nx]) * (p_out[id + nx] - p_out[id]) / d->dy;
                                       if (d->pc_entry > 0.0f) {
                                           ut += pvs_harm(perm[id], perm[id + nx]) * 0.5f * (lw[id] + lw[id + nx]) *
                                                 (pc[id + nx] - pc[id]) / d->dy;
                                       }
                                       uty[id] = ut;
                                   } else {
                                       uty[id] = 0.0f;
                                   }
                               }
                           }
                       });

        for (uint32_t sub = 0u; sub < d->n_substeps; sub++) {
            if (sub > 0u) pvs_corey_batch(d, sw_out, lw, lo, lt, fw, pc, n, use_vforce);
            dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                               const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / PVS_PARTS);
                               const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_PARTS);
                               for (uint32_t j = j0; j < j1; j++) {
                                   const size_t row = (size_t)j * nx;
                                   for (uint32_t i = 0u; i < nx; i++) {
                                       const size_t id = row + i;
                                       float fx_l = (i == 0u) ? d->u_inj : 0.0f;
                                       if (i > 0u) {
                                           const float ut = utx[id - 1u];
                                           fx_l = ut * (ut >= 0.0f ? fw[id - 1u] : fw[id]);
                                           if (d->pc_entry > 0.0f) {
                                               const float mc = 0.5f * (lw[id - 1u] * lo[id - 1u] / lt[id - 1u] +
                                                                        lw[id] * lo[id] / lt[id]);
                                               fx_l += pvs_harm(perm[id - 1u], perm[id]) * mc * (pc[id] - pc[id - 1u]) / d->dx;
                                           }
                                       }
                                       float fx_r = 0.0f;
                                       if (i + 1u == nx) {
                                           const float ut = utx[id];
                                           fx_r = ut * (ut >= 0.0f ? fw[id] : 0.0f);
                                       } else {
                                           const float ut = utx[id];
                                           fx_r = ut * (ut >= 0.0f ? fw[id] : fw[id + 1u]);
                                           if (d->pc_entry > 0.0f) {
                                               const float mc = 0.5f * (lw[id] * lo[id] / lt[id] +
                                                                        lw[id + 1u] * lo[id + 1u] / lt[id + 1u]);
                                               fx_r += pvs_harm(perm[id], perm[id + 1u]) * mc * (pc[id + 1u] - pc[id]) / d->dx;
                                           }
                                       }
                                       float fy_l = 0.0f, fy_r = 0.0f;
                                       if (j > 0u) {
                                           const float ut = uty[id - nx];
                                           fy_l = ut * (ut >= 0.0f ? fw[id - nx] : fw[id]);
                                           if (d->pc_entry > 0.0f) {
                                               const float mc = 0.5f * (lw[id - nx] * lo[id - nx] / lt[id - nx] +
                                                                        lw[id] * lo[id] / lt[id]);
                                               fy_l += pvs_harm(perm[id - nx], perm[id]) * mc * (pc[id] - pc[id - nx]) / d->dy;
                                           }
                                       }
                                       if (j + 1u < ny) {
                                           const float ut = uty[id];
                                           fy_r = ut * (ut >= 0.0f ? fw[id] : fw[id + nx]);
                                           if (d->pc_entry > 0.0f) {
                                               const float mc = 0.5f * (lw[id] * lo[id] / lt[id] +
                                                                        lw[id + nx] * lo[id + nx] / lt[id + nx]);
                                               fy_r += pvs_harm(perm[id], perm[id + nx]) * mc * (pc[id + nx] - pc[id]) / d->dy;
                                           }
                                       }
                                       float swn = sw_out[id] - (dt_sub / phi[id]) *
                                                                    ((fx_r - fx_l) / d->dx + (fy_r - fy_l) / d->dy);
                                       if (swn < sw_lo) swn = sw_lo;
                                       if (swn > sw_hi) swn = sw_hi;
                                       sw_tmp[id] = swn;
                                   }
                               }
                           });
            memcpy(sw_out, sw_tmp, n * sizeof(float));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Biot 2D Consolidation CPU Baseline (gcd10)
// ---------------------------------------------------------------------------

static void pvs_biot_apply_a2d(const pvs_biot_hier *eh, const pvs_biot_lv *lv,
                               const float *u, float *au, const float *rhs_opt)
{
    const uint32_t nx = lv->nx, ny = lv->ny;
    const size_t n = lv->n;
    const float ix = 1.0f / lv->dx, iy = 1.0f / lv->dy;
    const float lam = eh->lam, mu = eh->mu, h = eh->h_mod, vs = lv->vol_scale;
    const float *ux = u, *uy = u + n;
    float *ax = au, *ay = au + n;
    const uint32_t parts = (n >= 4096u && ny >= PVS_PARTS) ? PVS_PARTS : 1u;

    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / parts);
                       const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / parts);
                       for (uint32_t j = j0; j < j1; j++) {
                           const size_t row = (size_t)j * nx;
                           for (uint32_t i = 0u; i < nx; i++) {
                               const size_t id = row + i;
                               float rx = 0.0f;
                               if (i + 1u < nx) {
                                   const float ex_l = (ux[id] - (i > 0u ? ux[id - 1u] : 0.0f)) * ix;
                                   const float ey_l = (uy[id] - (j > 0u ? uy[id - nx] : 0.0f)) * iy;
                                   const float ex_r = ((i + 2u < nx ? ux[id + 1u] : 0.0f) - ux[id]) * ix;
                                   const float ey_r = (uy[id + 1u] - (j > 0u ? uy[id + 1u - nx] : 0.0f)) * iy;
                                   const float sxx_l = h * ex_l + lam * ey_l;
                                   const float sxx_r = h * ex_r + lam * ey_r;
                                   const float sxy_b = (j > 0u) ? (mu * ((ux[id] - ux[id - nx]) * iy +
                                                                         (uy[id + 1u - nx] - uy[id - nx]) * ix)) : 0.0f;
                                   const float sxy_t = (j + 1u < ny) ? (mu * ((ux[id + nx] - ux[id]) * iy +
                                                                              (uy[id + 1u] - uy[id]) * ix)) : 0.0f;
                                   rx = -vs * ((sxx_r - sxx_l) * ix + (sxy_t - sxy_b) * iy);
                               }
                               ax[id] = rhs_opt ? (rhs_opt[id] - rx) : rx;

                               const float ex_b = ((i + 1u < nx ? ux[id] : 0.0f) - (i > 0u ? ux[id - 1u] : 0.0f)) * ix;
                               const float ey_b = (uy[id] - (j > 0u ? uy[id - nx] : 0.0f)) * iy;
                               const float syy_b = h * ey_b + lam * ex_b;
                               float syy_t = 0.0f;
                               if (j + 1u < ny) {
                                   const float ex_t = ((i + 1u < nx ? ux[id + nx] : 0.0f) -
                                                       (i > 0u ? ux[id + nx - 1u] : 0.0f)) * ix;
                                   const float ey_t = (uy[id + nx] - uy[id]) * iy;
                                   syy_t = h * ey_t + lam * ex_t;
                               }
                               float sxy_l = 0.0f, sxy_r = 0.0f;
                               if (j + 1u < ny) {
                                   if (i > 0u) sxy_l = mu * ((ux[id + nx - 1u] - ux[id - 1u]) * iy +
                                                             (uy[id] - uy[id - 1u]) * ix);
                                   if (i + 1u < nx) sxy_r = mu * ((ux[id + nx] - ux[id]) * iy +
                                                                  (uy[id + 1u] - uy[id]) * ix);
                               }
                               const float ry = -vs * ((syy_t - syy_b) * iy + (sxy_r - sxy_l) * ix);
                               ay[id] = rhs_opt ? (rhs_opt[n + id] - ry) : ry;
                           }
                       }
                   });
}

static void pvs_biot_cheb(const pvs_biot_hier *eh, const pvs_biot_lv *lv,
                          const float *r, float *z, int deg, int zero_init)
{
    const uint32_t nx = lv->nx, ny = lv->ny;
    const size_t n = lv->n;
    const float hm = eh->h_mod, mu = eh->mu, vs = lv->vol_scale;
    const float ixx = 1.0f / (lv->dx * lv->dx), iyy = 1.0f / (lv->dy * lv->dy);
    const float c_mid = 0.5f * (eh->eig_hi + eh->eig_lo);
    const float c_rad = 0.5f * (eh->eig_hi - eh->eig_lo);
    const uint32_t parts = (n >= 4096u && ny >= PVS_PARTS) ? PVS_PARTS : 1u;
    float *res = lv->res;
    for (int s = 0; s < deg; s++) {
        const float th = (float)M_PI * ((float)s + 0.5f) / (float)deg;
        const float w = 1.0f / (c_mid + c_rad * cosf(th));
        if (zero_init && s == 0) {
            dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                               const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / parts);
                               const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / parts);
                               for (uint32_t j = j0; j < j1; j++) {
                                   const size_t row = (size_t)j * nx;
                                   for (uint32_t i = 0u; i < nx; i++) {
                                       const size_t id = row + i;
                                       if (i + 1u < nx) {
                                           const float dg = 2.0f * hm * ixx +
                                               mu * iyy * ((j > 0u ? 1.0f : 0.0f) + (j + 1u < ny ? 1.0f : 0.0f));
                                           z[id] = (w * r[id]) / (dg * vs);
                                       } else {
                                           z[id] = 0.0f;
                                       }
                                       float dgy = hm * iyy * (1.0f + (j + 1u < ny ? 1.0f : 0.0f));
                                       if (j + 1u < ny) {
                                           dgy += mu * ixx * ((i > 0u ? 1.0f : 0.0f) + (i + 1u < nx ? 1.0f : 0.0f));
                                       }
                                       z[n + id] = (w * r[n + id]) / (dgy * vs);
                                   }
                               }
                           });
        } else {
            pvs_biot_apply_a2d(eh, lv, z, res, r);
            dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                               const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / parts);
                               const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / parts);
                               for (uint32_t j = j0; j < j1; j++) {
                                   const size_t row = (size_t)j * nx;
                                   for (uint32_t i = 0u; i < nx; i++) {
                                       const size_t id = row + i;
                                       if (i + 1u < nx) {
                                           const float dg = 2.0f * hm * ixx +
                                               mu * iyy * ((j > 0u ? 1.0f : 0.0f) + (j + 1u < ny ? 1.0f : 0.0f));
                                           z[id] += (w * res[id]) / (dg * vs);
                                       } else {
                                           z[id] = 0.0f;
                                       }
                                       float dgy = hm * iyy * (1.0f + (j + 1u < ny ? 1.0f : 0.0f));
                                       if (j + 1u < ny) {
                                           dgy += mu * ixx * ((i > 0u ? 1.0f : 0.0f) + (i + 1u < nx ? 1.0f : 0.0f));
                                       }
                                       z[n + id] += (w * res[n + id]) / (dgy * vs);
                                   }
                               }
                           });
        }
    }
}

static void pvs_biot_vcycle(pvs_biot_hier *eh, uint32_t l, const float *r,
                            float *z)
{
    pvs_biot_lv *lv = &eh->lv[l];
    if (l + 1u == eh->n_levels) {
        pvs_biot_cheb(eh, lv, r, z, 8, 1);
        pvs_biot_cheb(eh, lv, r, z, 8, 0);
        return;
    }
    pvs_biot_cheb(eh, lv, r, z, 3, 1);
    pvs_biot_apply_a2d(eh, lv, z, lv->res, r);
    pvs_biot_lv *c = &eh->lv[l + 1u];
    const uint32_t fnx = lv->nx, fny = lv->ny, cnx = c->nx, cny = c->ny;
    const int cxh = (fnx != cnx), cyh = (fny != cny);
    memset(c->r, 0, 2u * c->n * sizeof(float));
    const float *frx = lv->res, *fry = lv->res + lv->n;
    float *crx = c->r, *cry = c->r + c->n;
    for (uint32_t fj = 0u; fj < fny; fj++) {
        const uint32_t cj = cyh ? (fj >> 1u) : fj;
        for (uint32_t fi = 0u; fi < fnx; fi++) {
            const uint32_t ci = cxh ? (fi >> 1u) : fi;
            const size_t fid = (size_t)fj * fnx + fi;
            const size_t cid = (size_t)cj * cnx + ci;
            if (fi + 1u < fnx) {
                if (!cxh || (fi & 1u) != 0u) crx[cid] += frx[fid];
                else {
                    crx[cid] += 0.5f * frx[fid];
                    if (ci > 0u) crx[cid - 1u] += 0.5f * frx[fid];
                }
            }
            if (!cyh || (fj & 1u) != 0u || fj + 1u == fny) cry[cid] += fry[fid];
            else {
                cry[cid] += 0.5f * fry[fid];
                if (cj > 0u) cry[cid - cnx] += 0.5f * fry[fid];
            }
        }
    }
    pvs_biot_vcycle(eh, l + 1u, c->r, c->z);
    const float *czx = c->z, *czy = c->z + c->n;
    float *fzx = z, *fzy = z + lv->n;
    for (uint32_t fj = 0u; fj < fny; fj++) {
        const uint32_t cj = cyh ? (fj >> 1u) : fj;
        for (uint32_t fi = 0u; fi < fnx; fi++) {
            const uint32_t ci = cxh ? (fi >> 1u) : fi;
            const size_t fid = (size_t)fj * fnx + fi;
            const size_t cid = (size_t)cj * cnx + ci;
            if (fi + 1u < fnx) {
                fzx[fid] += (!cxh || (fi & 1u) != 0u) ? czx[cid]
                    : (0.5f * czx[cid] + (ci > 0u ? 0.5f * czx[cid - 1u] : 0.0f));
            }
            fzy[fid] += (!cyh || (fj & 1u) != 0u || fj + 1u == fny) ? czy[cid]
                : (0.5f * czy[cid] + (cj > 0u ? 0.5f * czy[cid - cnx] : 0.0f));
        }
    }
    pvs_biot_cheb(eh, lv, r, z, 3, 0);
}

static void base_biot_cpu(BmPorousVsState *st)
{
    const bm_porous_biot_desc *d = &st->d_biot;
    const uint32_t nx = d->nx, ny = d->ny;
    const size_t n = (size_t)nx * ny, nd = 2u * n;
    pvs_biot_hier *eh = &st->biot_el;
    float *u = st->b_out0, *p_cur = st->b_out1;
    float *tot_s = st->b_out2, *eff_s = st->b_out3;
    memcpy(p_cur, st->b_in0, n * sizeof(float));
    memset(u, 0, nd * sizeof(float));

    const float ix = 1.0f / d->dx, iy = 1.0f / d->dy;
    const float k_fs = eh->h_mod;
    const float stor_eff = 1.0f / d->biot_m + (d->alpha * d->alpha) / k_fs;
    const float h_max = fmaxf(d->dx, d->dy);
    const float rx = h_max / d->dx, ry = h_max / d->dy;
    const float ax = rx * rx, ay = ry * ry;
    const float dt_k = d->dt * d->kappa;
    const float sc_p = (dt_k > 0.0f) ? dt_k : (stor_eff * h_max * h_max);
    pvs_mg_lv *pf = &st->mg.lv[0];
    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t id = (size_t)j * nx + i;
            pf->tx[id] = (i + 1u < nx) ? (dt_k / sc_p) * ax : 0.0f;
            pf->ty[id] = (j + 1u < ny) ? (dt_k / sc_p) * ay : 0.0f;
            pf->tz[id] = 0.0f;
            float dbc = (stor_eff * h_max * h_max) / sc_p;
            if (j + 1u == ny) dbc += 2.0f * (dt_k / sc_p) * ay;
            pf->dbc[id] = dbc;
        }
    }
    pvs_mg_coarsen(&st->mg);
    memset(eh->div_old, 0, n * sizeof(float));

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        memcpy(eh->p_old, p_cur, n * sizeof(float));
        for (uint32_t fs = 0u; fs < d->n_fs_iters; fs++) {
            memcpy(eh->p_prev, p_cur, n * sizeof(float));
            // 1. Elasticity RHS & PCG
            float *eb = eh->el_b;
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = (size_t)j * nx + i;
                    eb[id] = (i + 1u < nx) ? (-d->alpha * (p_cur[id + 1u] - p_cur[id]) * ix) : 0.0f;
                    eb[n + id] = (j + 1u < ny) ? (-d->alpha * (p_cur[id + nx] - p_cur[id]) * iy)
                                               : ((-d->sigma_top + d->alpha * p_cur[id]) * iy);
                }
            }
            float bmax = 0.0f;
            for (size_t i = 0u; i < nd; i++) if (fabsf(eb[i]) > bmax) bmax = fabsf(eb[i]);
            if (bmax > 0.0f) {
                float *r = eh->el_r, *z = eh->el_z, *dv = eh->el_d, *q = eh->el_q;
                for (size_t i = 0u; i < nd; i++) { r[i] = eb[i] / bmax; u[i] /= bmax; }
                const double bnorm = sqrt(pvs_dot(r, r, nd, 0));
                pvs_biot_apply_a2d(eh, &eh->lv[0], u, q, NULL);
                for (size_t i = 0u; i < nd; i++) r[i] -= q[i];
                double rn = sqrt(pvs_dot(r, r, nd, 0));
                if (rn > (double)d->tol * bnorm) {
                    pvs_biot_vcycle(eh, 0u, r, z);
                    memcpy(dv, z, nd * sizeof(float));
                    double rz = pvs_dot(r, z, nd, 0);
                    for (uint32_t it = 0u; it < d->lin_iters; it++) {
                        pvs_biot_apply_a2d(eh, &eh->lv[0], dv, q, NULL);
                        const double dq = pvs_dot(dv, q, nd, 0);
                        if (!isfinite(dq) || dq <= 0.0) break;
                        const float al = (float)(rz / dq);
                        pvs_axpy(u, al, dv, nd, 0);
                        pvs_axpy(r, -al, q, nd, 0);
                        rn = sqrt(pvs_dot(r, r, nd, 0));
                        if (rn <= (double)d->tol * bnorm) break;
                        pvs_biot_vcycle(eh, 0u, r, z);
                        const double rzn = pvs_dot(r, z, nd, 0);
                        if (!isfinite(rzn) || rzn <= 0.0 || rz <= 0.0) break;
                        pvs_xpay(dv, z, (float)(rzn / rz), nd, 0);
                        rz = rzn;
                    }
                }
                for (size_t i = 0u; i < nd; i++) u[i] *= bmax;
            }
            // 2. Compute div(u) & Flow MG-PCG
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = (size_t)j * nx + i;
                    const float ex = ((i + 1u < nx ? u[id] : 0.0f) - (i > 0u ? u[id - 1u] : 0.0f)) * ix;
                    const float ey = (u[n + id] - (j > 0u ? u[n + id - nx] : 0.0f)) * iy;
                    eh->div_cur[id] = ex + ey;
                    const float rhs = eh->p_old[id] / d->biot_m +
                                      ((d->alpha * d->alpha) / k_fs) * eh->p_prev[id] -
                                      d->alpha * (eh->div_cur[id] - eh->div_old[id]);
                    float bi = rhs * (h_max * h_max / sc_p);
                    if (j + 1u == ny) bi += 2.0f * (dt_k / sc_p) * ay * d->p_top;
                    st->mg.b_rhs[id] = bi;
                }
            }
            pvs_mg_pcg(&st->mg, st->mg.b_rhs, p_cur, 1, d->lin_iters, d->tol, 0);
        }
        memcpy(eh->div_old, eh->div_cur, n * sizeof(float));
    }

    // Total & Effective Cauchy Stress
    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t j0 = (uint32_t)(((uint64_t)ny * tid) / PVS_PARTS);
                       const uint32_t j1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_PARTS);
                       for (uint32_t j = j0; j < j1; j++) {
                           for (uint32_t i = 0u; i < nx; i++) {
                               const size_t id = (size_t)j * nx + i;
                               const float ex = ((i + 1u < nx ? u[id] : 0.0f) - (i > 0u ? u[id - 1u] : 0.0f)) * ix;
                               const float ey = (u[n + id] - (j > 0u ? u[n + id - nx] : 0.0f)) * iy;
                               const float exx = eh->h_mod * ex + eh->lam * ey;
                               const float eyy = eh->h_mod * ey + eh->lam * ex;
                               float txy = 0.0f; int cnt = 0;
                               for (int dj = -1; dj <= 0; dj++) {
                                   const int cj = (int)j + dj;
                                   if (cj < 0 || cj + 1 >= (int)ny) continue;
                                   for (int di = -1; di <= 0; di++) {
                                       const int ci = (int)i + di;
                                       if (ci < 0 || ci + 1 >= (int)nx) continue;
                                       const size_t cid = (size_t)cj * nx + (size_t)ci;
                                       txy += eh->mu * ((u[cid + nx] - u[cid]) * iy +
                                                        (u[n + cid + 1u] - u[n + cid]) * ix);
                                       cnt++;
                                   }
                               }
                               if (cnt > 0) txy /= (float)cnt;
                               const float ap = d->alpha * p_cur[id];
                               eff_s[id] = exx; eff_s[n + id] = eyy; eff_s[2u * n + id] = txy;
                               tot_s[id] = exx - ap; tot_s[n + id] = eyy - ap; tot_s[2u * n + id] = txy;
                           }
                       }
                   });
}

// ---------------------------------------------------------------------------
// 4. Dual-Porosity 1D CPU Baseline (gcd10)
// ---------------------------------------------------------------------------

static void base_dual_poro_cpu(BmPorousVsState *st)
{
    const bm_porous_dual_poro_desc *d = &st->d_dp;
    const uint32_t B = d->batch, nx = d->nx, nsteps = d->n_steps;
    const float *pf_in = st->b_in0, *pm_in = st->b_in1;
    const float *kf = st->b_in2, *sf = st->b_in3, *sm = st->b_in4;
    float *pf_out = st->b_out0, *pm_out = st->b_out1;
    const float dt = d->dt, th = d->theta, om = 1.0f - th;
    const float gam = d->sigma * d->km / d->mu;
    const float ixx = 1.0f / (d->dx * d->dx);
    const size_t stride = (size_t)nx;
    float *ws_all = st->w0; // [PVS_PARTS * 6 * nx]

    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_PARTS);
                       const uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_PARTS);
                       float *ws = ws_all + tid * (6u * stride);
                       float *tx = ws, *cp = ws + stride, *dp = ws + 2u * stride;
                       float *rm = ws + 3u * stride, *pfc = ws + 4u * stride, *pmc = ws + 5u * stride;
                       for (uint32_t b = b0; b < b1; b++) {
                           const size_t off = (size_t)b * stride;
                           const float *kfb = kf + off, *sfb = sf + off, *smb = sm + off;
                           memcpy(pfc, pf_in + off, stride * sizeof(float));
                           memcpy(pmc, pm_in + off, stride * sizeof(float));
                           for (uint32_t i = 0u; i + 1u < nx; i++) {
                               tx[i] = (pvs_harm(kfb[i], kfb[i + 1u]) / d->mu) * ixx;
                           }
                           tx[nx - 1u] = 0.0f;
                           const float tl_bc = (2.0f * kfb[0] / d->mu) * ixx;
                           const float tr_bc = (2.0f * kfb[nx - 1u] / d->mu) * ixx;
                           for (uint32_t s = 0u; s < nsteps; s++) {
                               for (uint32_t i = 0u; i < nx; i++) {
                                   const float sfi = sfb[i] / dt, smi = smb[i] / dt;
                                   const float tl = i > 0u ? tx[i - 1u] : 0.0f;
                                   const float tr = i + 1u < nx ? tx[i] : 0.0f;
                                   const float lap =
                                       (i > 0u ? tl * (pfc[i - 1u] - pfc[i]) : (tl_bc * (d->p_bc - pfc[i]))) +
                                       (i + 1u < nx ? tr * (pfc[i + 1u] - pfc[i]) : (tr_bc * (d->p_bc - pfc[i])));
                                   const float ex_o = gam * (pfc[i] - pmc[i]);
                                   const float rhs_f = sfi * pfc[i] + om * (lap - ex_o) +
                                                       (i == 0u ? th * tl_bc * d->p_bc : 0.0f) +
                                                       (i + 1u == nx ? th * tr_bc * d->p_bc : 0.0f);
                                   const float rhs_m = smi * pmc[i] + om * ex_o;
                                   const float den_m = smi + th * gam;
                                   const float eta = (th * gam) / den_m;
                                   rm[i] = rhs_m / den_m;
                                   const float db = (i == 0u ? tl_bc : 0.0f) + (i + 1u == nx ? tr_bc : 0.0f);
                                   const float ai = i > 0u ? (-th * tl) : 0.0f;
                                   const float bi = sfi + th * (tl + tr + db) + th * gam * (1.0f - eta);
                                   const float ci = i + 1u < nx ? (-th * tr) : 0.0f;
                                   const float ri = rhs_f + th * gam * rm[i];
                                   if (i == 0u) {
                                       cp[0] = ci / bi;
                                       dp[0] = ri / bi;
                                   } else {
                                       const float denom = bi - ai * cp[i - 1u];
                                       cp[i] = ci / denom;
                                       dp[i] = (ri - ai * dp[i - 1u]) / denom;
                                   }
                               }
                               pfc[nx - 1u] = dp[nx - 1u];
                               for (int i = (int)nx - 2; i >= 0; i--) {
                                   pfc[i] = dp[i] - cp[i] * pfc[i + 1];
                               }
                               for (uint32_t i = 0u; i < nx; i++) {
                                   const float smi = smb[i] / dt;
                                   const float eta = (th * gam) / (smi + th * gam);
                                   pmc[i] = eta * pfc[i] + rm[i];
                               }
                           }
                           memcpy(pf_out + off, pfc, stride * sizeof(float));
                           memcpy(pm_out + off, pmc, stride * sizeof(float));
                       }
                   });
}

// ---------------------------------------------------------------------------
// 5. Transport 3D CPU Baselines (gcd10, vforce)
// ---------------------------------------------------------------------------

static inline float pvs_van_leer(float a, float b)
{
    if ((a > 0.0f && b > 0.0f) || (a < 0.0f && b < 0.0f)) {
        const float sgn = b >= 0.0f ? 1.0f : -1.0f;
        return sgn * pvs_harm(fabsf(a), fabsf(b));
    }
    return 0.0f;
}

static inline float pvs_tget(const float *c, int i, int j, int k,
                             uint32_t nx, uint32_t ny, uint32_t nz,
                             float cin)
{
    if (i < 0) return cin;
    const int ii = i >= (int)nx ? (int)nx - 1 : i;
    const int jj = j < 0 ? 0 : (j >= (int)ny ? (int)ny - 1 : j);
    const int kk = k < 0 ? 0 : (k >= (int)nz ? (int)nz - 1 : k);
    return c[((size_t)kk * ny + (size_t)jj) * nx + (size_t)ii];
}

static inline float pvs_tflux(float cm1, float c0, float c1, float c2,
                              float v, float df, float ih)
{
    const float cf = v >= 0.0f ? (c0 + 0.5f * pvs_van_leer(c0 - cm1, c1 - c0))
                               : (c1 - 0.5f * pvs_van_leer(c2 - c1, c1 - c0));
    return v * cf - df * (c1 - c0) * ih;
}

static void base_transport_cpu(BmPorousVsState *st, int use_vforce)
{
    const bm_porous_transport_desc *d = &st->d_trans;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz;
    float *cur = st->w0, *nxt = st->b_out0;
    float *disc_buf = st->w1, *mtot_buf = st->w2;
    memcpy(cur, st->b_in0, n * sizeof(float));

    const float spd = sqrtf(d->vx0 * d->vx0 + d->vy0 * d->vy0 + d->vz0 * d->vz0);
    const float rx = spd > 0.0f ? d->vx0 / spd : 0.0f;
    const float ry = spd > 0.0f ? d->vy0 / spd : 0.0f;
    const float rz = spd > 0.0f ? d->vz0 / spd : 0.0f;
    const float dxx = d->d_mol + spd * (d->alpha_l * rx * rx + d->alpha_t * (ry * ry + rz * rz));
    const float dyy = d->d_mol + spd * (d->alpha_l * ry * ry + d->alpha_t * (rx * rx + rz * rz));
    const float dzz = d->d_mol + spd * (d->alpha_l * rz * rz + d->alpha_t * (rx * rx + ry * ry));
    const float ix = 1.0f / d->dx, iy = 1.0f / d->dy, iz = 1.0f / d->dz;
    const float dt = d->dt, a = 1.0f + dt * d->decay_lambda;
    const float qm = d->q_max, kl = d->k_langmuir;
    const uint32_t tot_rows = nz * ny;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        float *src = (step & 1u) ? nxt : cur;
        float *dst = (step & 1u) ? cur : nxt;
        dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * tid) / PVS_PARTS);
                           const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (tid + 1u)) / PVS_PARTS);
                           for (uint32_t gr = r0; gr < r1; gr++) {
                               const uint32_t k = gr / ny, j = gr - k * ny;
                               const size_t row = (size_t)gr * nx;
                               const int ki = (int)k, ji = (int)j;
                               for (uint32_t i = 0u; i < nx; i++) {
                                   const size_t id = row + i;
                                   const int ii = (int)i;
                                   const float c0 = src[id];
                                   float fx_l = (i == 0u)
                                       ? (d->vx0 * d->c_inlet - 2.0f * dxx * (c0 - d->c_inlet) * ix)
                                       : pvs_tflux(pvs_tget(src, ii - 2, ji, ki, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii - 1, ji, ki, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii + 1, ji, ki, nx, ny, nz, d->c_inlet),
                                                   d->vx0, dxx, ix);
                                   float fx_r = (i + 1u == nx)
                                       ? (d->vx0 >= 0.0f ? d->vx0 * c0 : 0.0f)
                                       : pvs_tflux(pvs_tget(src, ii - 1, ji, ki, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii + 1, ji, ki, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii + 2, ji, ki, nx, ny, nz, d->c_inlet),
                                                   d->vx0, dxx, ix);
                                   float fy_l = (j > 0u)
                                       ? pvs_tflux(pvs_tget(src, ii, ji - 2, ki, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii, ji - 1, ki, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii, ji + 1, ki, nx, ny, nz, d->c_inlet),
                                                   d->vy0, dyy, iy) : 0.0f;
                                   float fy_r = (j + 1u < ny)
                                       ? pvs_tflux(pvs_tget(src, ii, ji - 1, ki, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii, ji + 1, ki, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii, ji + 2, ki, nx, ny, nz, d->c_inlet),
                                                   d->vy0, dyy, iy) : 0.0f;
                                   float fz_l = (k > 0u)
                                       ? pvs_tflux(pvs_tget(src, ii, ji, ki - 2, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii, ji, ki - 1, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii, ji, ki + 1, nx, ny, nz, d->c_inlet),
                                                   d->vz0, dzz, iz) : 0.0f;
                                   float fz_r = (k + 1u < nz)
                                       ? pvs_tflux(pvs_tget(src, ii, ji, ki - 1, nx, ny, nz, d->c_inlet),
                                                   c0, pvs_tget(src, ii, ji, ki + 1, nx, ny, nz, d->c_inlet),
                                                   pvs_tget(src, ii, ji, ki + 2, nx, ny, nz, d->c_inlet),
                                                   d->vz0, dzz, iz) : 0.0f;
                                   const float div_f = (fx_r - fx_l) * ix + (fy_r - fy_l) * iy + (fz_r - fz_l) * iz;
                                   const float m0 = c0 + (qm * kl * c0) / (1.0f + kl * c0);
                                   float mt = m0 - dt * div_f;
                                   if (mt < 0.0f) mt = 0.0f;
                                   if (use_vforce) {
                                       mtot_buf[id] = mt;
                                       const float b = a + qm * kl - kl * mt;
                                       disc_buf[id] = b * b + 4.0f * a * kl * mt;
                                   } else {
                                       const float b = a + qm * kl - kl * mt;
                                       const float disc = sqrtf(b * b + 4.0f * a * kl * mt);
                                       float cn = b >= 0.0f ? ((2.0f * mt) / (b + disc)) : ((-b + disc) / (2.0f * a * kl));
                                       dst[id] = cn > 0.0f ? cn : 0.0f;
                                   }
                               }
                           }
                           if (use_vforce) {
                               const size_t lo_i = (size_t)r0 * nx, hi_i = (size_t)r1 * nx;
                               const int cnt = (int)(hi_i - lo_i);
                               if (cnt > 0) {
                                   vvsqrtf(disc_buf + lo_i, disc_buf + lo_i, &cnt);
                                   for (size_t id = lo_i; id < hi_i; id++) {
                                       const float mt = mtot_buf[id];
                                       const float b = a + qm * kl - kl * mt;
                                       const float disc = disc_buf[id];
                                       float cn = b >= 0.0f ? ((2.0f * mt) / (b + disc)) : ((-b + disc) / (2.0f * a * kl));
                                       dst[id] = cn > 0.0f ? cn : 0.0f;
                                   }
                               }
                           }
                       });
    }
    if ((d->n_steps & 1u) == 0u) memcpy(st->b_out0, cur, n * sizeof(float));
}

// ---------------------------------------------------------------------------
// 6. ES-MDA Batched CPU Baselines (gcd10, blas+lap)
// ---------------------------------------------------------------------------

static void base_esmda_cpu(BmPorousVsState *st, int use_blas)
{
    const bm_porous_esmda_desc *d = &st->d_esmda;
    const uint32_t B = d->batch, M = d->n_params, Ne = d->n_ens, Nd = d->n_obs, Na = d->n_assim;
    const float *m_in = st->b_in0, *d_obs = st->b_in1, *obs_std = st->b_in2;
    const uint32_t *wcell = st->b_u0;
    const float *wgeom = st->b_in3;
    float *m_out = st->b_out0, *d_out = st->b_out1, *r0_out = st->b_out2, *mis_out = st->b_out3;
    const float inv_ne = 1.0f / (float)Ne, inv_nem1 = 1.0f / (float)(Ne - 1u);
    const float ak = (float)Na, sq_ak = sqrtf(ak);

    // Compute Peaceman r0 and productivity scale per well
    float w_scale_arr[BM_POROUS_MAX_ESMDA_OBS];
    const float *w_scale = w_scale_arr;
    for (uint32_t w = 0u; w < Nd; w++) {
        const float *g = wgeom + w * 7u;
        const float dx = g[0], dy = g[1], dz = g[2], ar = g[3], rw = g[4], sk = g[5], dp = g[6];
        const float s = sqrtf(ar), is = 1.0f / s;
        const float r0 = 0.28f * sqrtf(s * dx * dx + is * dy * dy) / (sqrtf(s) + sqrtf(is));
        r0_out[w] = r0;
        const float denom = d->mu * (logf(r0 / rw) + sk);
        w_scale_arr[w] = (2.0f * (float)PVS_PI * dz * d->k_ref * sqrtf(ar) * dp) / denom;
    }

    const size_t mn = (size_t)M * Ne, dn = (size_t)Nd * Ne;
    const size_t ws_stride = mn + 3u * dn + (size_t)Nd * Nd + (size_t)M * Nd + (size_t)M + (size_t)Nd;
    float *ws_all = st->w0;

    dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                       const uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / PVS_PARTS);
                       const uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / PVS_PARTS);
                       float *ws = ws_all + tid * ws_stride;
                       float *da_m = ws;
                       float *df = da_m + mn;
                       float *da_d = df + dn;
                       float *innov = da_d + dn;
                       float *s_mat = innov + dn;
                       float *cmd = s_mat + (size_t)Nd * Nd;
                       float *m_mean = cmd + (size_t)M * Nd;
                       float *d_mean = m_mean + M;

                       for (uint32_t b = b0; b < b1; b++) {
                           float *mc = m_out + (size_t)b * mn;
                           memcpy(mc, m_in + (size_t)b * mn, mn * sizeof(float));
                           const float *ob = d_obs + (size_t)b * Nd;
                           const float *sd = obs_std + (size_t)b * Nd;
                           float *ms = mis_out + (size_t)b * (Na + 1u);

                           for (uint32_t step = 0u; step < Na; step++) {
                               // Peaceman forward
                               for (uint32_t w = 0u; w < Nd; w++) {
                                   const float *mrow = mc + (size_t)wcell[w] * Ne;
                                   float *drow = df + (size_t)w * Ne;
                                   if (use_blas) {
                                       int cnt = (int)Ne;
                                       vvexpf(drow, mrow, &cnt);
                                       float sc = w_scale[w];
                                       vDSP_vsmul(drow, 1, &sc, drow, 1, (vDSP_Length)Ne);
                                   } else {
                                       for (uint32_t e = 0u; e < Ne; e++) drow[e] = w_scale[w] * expf(mrow[e]);
                                   }
                               }
                               // Generate exact bit-identical Philox4x32-10 perturbations
                               const size_t n_quads = (dn + 3u) >> 2u;
                               for (size_t q = 0u; q < n_quads; q++) {
                                   float z[4];
                                   pvs_philox_normal4(b, step, (uint32_t)q, 0u, d->seed_lo, d->seed_hi, z);
                                   const size_t base = q << 2u;
                                   for (size_t t = 0u; t < 4u && base + t < dn; t++) {
                                       innov[base + t] = z[t];
                                   }
                               }
                               // Misfit + anomalies + innovations
                               double msum = 0.0;
                               for (uint32_t w = 0u; w < Nd; w++) {
                                   const float *drow = df + (size_t)w * Ne;
                                   double s = 0.0;
                                   for (uint32_t e = 0u; e < Ne; e++) s += (double)drow[e];
                                   const float dm = (float)(s * (double)inv_ne);
                                   d_mean[w] = dm;
                                   const double z_mis = ((double)dm - (double)ob[w]) / (double)sd[w];
                                   msum += z_mis * z_mis;
                                   float *arow = da_d + (size_t)w * Ne;
                                   float *irow = innov + (size_t)w * Ne;
                                   for (uint32_t e = 0u; e < Ne; e++) {
                                       arow[e] = drow[e] - dm;
                                       irow[e] = ob[w] + sq_ak * sd[w] * irow[e] - drow[e];
                                   }
                               }
                               ms[step] = (float)(msum / (double)Nd);

                               for (uint32_t i = 0u; i < M; i++) {
                                   const float *mrow = mc + (size_t)i * Ne;
                                   double s = 0.0;
                                   for (uint32_t e = 0u; e < Ne; e++) s += (double)mrow[e];
                                   const float mm = (float)(s * (double)inv_ne);
                                   m_mean[i] = mm;
                                   float *arow = da_m + (size_t)i * Ne;
                                   for (uint32_t e = 0u; e < Ne; e++) arow[e] = mrow[e] - mm;
                               }

                               if (use_blas) {
                                   cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                               (int)Nd, (int)Nd, (int)Ne, inv_nem1,
                                               da_d, (int)Ne, da_d, (int)Ne, 0.0f, s_mat, (int)Nd);
                                   for (uint32_t w = 0u; w < Nd; w++) {
                                       s_mat[(size_t)w * Nd + w] += ak * sd[w] * sd[w];
                                   }
                                   // LAPACK column-major: row-major symmetric S is identical, and
                                   // row-major innov [Nd, Ne] is column-major [Ne, Nd] -> solve S * W = innov
                                   // via upper-Cholesky on S (transposed = same) + spotrs on transposed innov,
                                   // or simply transpose innov into cmd[0..Nd*Ne) -> wait: use cblas_strsm directly!
                                   char uplo = 'L';
                                   __LAPACK_int n_l = (__LAPACK_int)Nd, info_l = 0;
                                   spotrf_(&uplo, &n_l, s_mat, &n_l, &info_l);
                                   // Since s_mat is symmetric, column-major lower L^T = row-major upper U!
                                   // In row-major, s_mat now holds U in lower-col-major = upper-row-major!
                                   // Solve U^T * Y = innov, then U * W = Y in row-major via cblas_strsm:
                                   cblas_strsm(CblasRowMajor, CblasLeft, CblasUpper, CblasTrans,
                                               CblasNonUnit, (int)Nd, (int)Ne, 1.0f, s_mat, (int)Nd,
                                               innov, (int)Ne);
                                   cblas_strsm(CblasRowMajor, CblasLeft, CblasUpper, CblasNoTrans,
                                               CblasNonUnit, (int)Nd, (int)Ne, 1.0f, s_mat, (int)Nd,
                                               innov, (int)Ne);
                                   cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                               (int)M, (int)Nd, (int)Ne, inv_nem1,
                                               da_m, (int)Ne, da_d, (int)Ne, 0.0f, cmd, (int)Nd);
                                   cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                               (int)M, (int)Ne, (int)Nd, 1.0f,
                                               cmd, (int)Nd, innov, (int)Ne, 1.0f, mc, (int)Ne);
                               } else {
                                   // Pure C scalar/auto-vectorized GEMM + Cholesky
                                   for (uint32_t i = 0u; i < Nd; i++) {
                                       for (uint32_t j = 0u; j <= i; j++) {
                                           float s = 0.0f;
                                           const float *ai = da_d + (size_t)i * Ne;
                                           const float *aj = da_d + (size_t)j * Ne;
                                           for (uint32_t e = 0u; e < Ne; e++) s += ai[e] * aj[e];
                                           float v = s * inv_nem1 + (i == j ? ak * sd[i] * sd[i] : 0.0f);
                                           s_mat[(size_t)i * Nd + j] = v;
                                           s_mat[(size_t)j * Nd + i] = v;
                                       }
                                   }
                                   for (uint32_t i = 0u; i < Nd; i++) {
                                       for (uint32_t j = 0u; j <= i; j++) {
                                           float s = s_mat[(size_t)i * Nd + j];
                                           for (uint32_t k = 0u; k < j; k++) {
                                               s -= s_mat[(size_t)i * Nd + k] * s_mat[(size_t)j * Nd + k];
                                           }
                                           s_mat[(size_t)i * Nd + j] =
                                               (i == j) ? sqrtf(s) : (s / s_mat[(size_t)j * Nd + j]);
                                       }
                                   }
                                   for (uint32_t i = 0u; i < Nd; i++) {
                                       float *ri = innov + (size_t)i * Ne;
                                       for (uint32_t k = 0u; k < i; k++) {
                                           const float lik = s_mat[(size_t)i * Nd + k];
                                           const float *rk = innov + (size_t)k * Ne;
                                           for (uint32_t e = 0u; e < Ne; e++) ri[e] -= lik * rk[e];
                                       }
                                       const float invd = 1.0f / s_mat[(size_t)i * Nd + i];
                                       for (uint32_t e = 0u; e < Ne; e++) ri[e] *= invd;
                                   }
                                   for (int i = (int)Nd - 1; i >= 0; i--) {
                                       float *ri = innov + (size_t)i * Ne;
                                       for (uint32_t k = (uint32_t)i + 1u; k < Nd; k++) {
                                           const float lki = s_mat[(size_t)k * Nd + (size_t)i];
                                           const float *rk = innov + (size_t)k * Ne;
                                           for (uint32_t e = 0u; e < Ne; e++) ri[e] -= lki * rk[e];
                                       }
                                       const float invd = 1.0f / s_mat[(size_t)i * Nd + (size_t)i];
                                       for (uint32_t e = 0u; e < Ne; e++) ri[e] *= invd;
                                   }
                                   for (uint32_t i = 0u; i < M; i++) {
                                       const float *ami = da_m + (size_t)i * Ne;
                                       float *ci = cmd + (size_t)i * Nd;
                                       for (uint32_t j = 0u; j < Nd; j++) {
                                           const float *adj = da_d + (size_t)j * Ne;
                                           float s = 0.0f;
                                           for (uint32_t e = 0u; e < Ne; e++) s += ami[e] * adj[e];
                                           ci[j] = s * inv_nem1;
                                       }
                                       float *mci = mc + (size_t)i * Ne;
                                       for (uint32_t j = 0u; j < Nd; j++) {
                                           const float gij = ci[j];
                                           const float *wj = innov + (size_t)j * Ne;
                                           for (uint32_t e = 0u; e < Ne; e++) mci[e] += gij * wj[e];
                                       }
                                   }
                               }
                           }
                           // Final posterior forward & misfit
                           double msum = 0.0;
                           float *dob = d_out + (size_t)b * dn;
                           for (uint32_t w = 0u; w < Nd; w++) {
                               const float *mrow = mc + (size_t)wcell[w] * Ne;
                               float *drow = dob + (size_t)w * Ne;
                               for (uint32_t e = 0u; e < Ne; e++) {
                                   const float dv = w_scale[w] * expf(mrow[e]);
                                   drow[e] = dv;
                                   const double df_e = ((double)dv - (double)ob[w]) / (double)sd[w];
                                   msum += df_e * df_e;
                               }
                           }
                           ms[Na] = (float)(msum / (double)((size_t)Nd * Ne));
                       }
                   });
}

// ---------------------------------------------------------------------------
// MPSGraph Helpers & Builders (Darcy3D, IMPES, Transport, ES-MDA)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mg_shift3(MPSGraph *g, MPSGraphTensor *t, int axis,
                                 int delta, uint32_t dim_len,
                                 MPSGraphPaddingMode pmode, double cval)
{
    if (dim_len <= 1u) return t;
    NSMutableArray<NSNumber *> *lp = [@[@0, @0, @0] mutableCopy];
    NSMutableArray<NSNumber *> *rp = [@[@0, @0, @0] mutableCopy];
    if (delta > 0) {
        // shift toward lower index: take [delta..dim_len-1], pad right by delta
        MPSGraphTensor *sl = [g sliceTensor:t dimension:axis start:delta
                                     length:(NSInteger)dim_len - delta name:nil];
        rp[(NSUInteger)axis] = @(delta);
        return [g padTensor:sl withPaddingMode:pmode leftPadding:lp
               rightPadding:rp constantValue:cval name:nil];
    } else {
        const int ad = -delta;
        MPSGraphTensor *sl = [g sliceTensor:t dimension:axis start:0
                                     length:(NSInteger)dim_len - ad name:nil];
        lp[(NSUInteger)axis] = @(ad);
        return [g padTensor:sl withPaddingMode:pmode leftPadding:lp
               rightPadding:rp constantValue:cval name:nil];
    }
}

static MPSGraphTensor *mg_shift2(MPSGraph *g, MPSGraphTensor *t, int axis,
                                 int delta, uint32_t dim_len,
                                 MPSGraphPaddingMode pmode, double cval)
{
    if (dim_len <= 1u) return t;
    NSMutableArray<NSNumber *> *lp = [@[@0, @0] mutableCopy];
    NSMutableArray<NSNumber *> *rp = [@[@0, @0] mutableCopy];
    if (delta > 0) {
        MPSGraphTensor *sl = [g sliceTensor:t dimension:axis start:delta
                                     length:(NSInteger)dim_len - delta name:nil];
        rp[(NSUInteger)axis] = @(delta);
        return [g padTensor:sl withPaddingMode:pmode leftPadding:lp
               rightPadding:rp constantValue:cval name:nil];
    } else {
        const int ad = -delta;
        MPSGraphTensor *sl = [g sliceTensor:t dimension:axis start:0
                                     length:(NSInteger)dim_len - ad name:nil];
        lp[(NSUInteger)axis] = @(ad);
        return [g padTensor:sl withPaddingMode:pmode leftPadding:lp
               rightPadding:rp constantValue:cval name:nil];
    }
}

static MPSGraphTensor *mg_harm(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *num = [g multiplicationWithPrimaryTensor:two
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]
                                                        name:nil];
    MPSGraphTensor *den = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:a secondaryTensor:b name:nil]
                                       secondaryTensor:eps name:nil];
    return [g divisionWithPrimaryTensor:num secondaryTensor:den name:nil];
}

// 3D Galerkin V-Cycle in MPSGraph for even-divisible 3D grids
typedef struct mg_lv3 {
    uint32_t nx, ny, nz;
    MPSGraphTensor *tx, *ty, *tz, *diag, *inv_diag;
} mg_lv3;

static MPSGraphTensor *mg_apply3(MPSGraph *g, const mg_lv3 *lv, MPSGraphTensor *x)
{
    MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:lv->diag secondaryTensor:x name:nil];
    if (lv->nx > 1u) {
        MPSGraphTensor *xm = mg_shift3(g, x, 2, -1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *xp = mg_shift3(g, x, 2, +1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *txm = mg_shift3(g, lv->tx, 2, -1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:txm secondaryTensor:xm name:nil] name:nil];
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:lv->tx secondaryTensor:xp name:nil] name:nil];
    }
    if (lv->ny > 1u) {
        MPSGraphTensor *ym = mg_shift3(g, x, 1, -1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *yp = mg_shift3(g, x, 1, +1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *tym = mg_shift3(g, lv->ty, 1, -1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:tym secondaryTensor:ym name:nil] name:nil];
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:lv->ty secondaryTensor:yp name:nil] name:nil];
    }
    if (lv->nz > 1u) {
        MPSGraphTensor *zm = mg_shift3(g, x, 0, -1, lv->nz, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *zp = mg_shift3(g, x, 0, +1, lv->nz, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *tzm = mg_shift3(g, lv->tz, 0, -1, lv->nz, MPSGraphPaddingModeConstant, 0.0);
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:tzm secondaryTensor:zm name:nil] name:nil];
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:lv->tz secondaryTensor:zp name:nil] name:nil];
    }
    return y;
}

static MPSGraphTensor *mg_jacobi3(MPSGraph *g, const mg_lv3 *lv,
                                  MPSGraphTensor *r, MPSGraphTensor *z,
                                  int sweeps, double omega)
{
    MPSGraphTensor *om = [g constantWithScalar:omega dataType:MPSDataTypeFloat32];
    for (int s = 0; s < sweeps; s++) {
        MPSGraphTensor *res = [g subtractionWithPrimaryTensor:r secondaryTensor:mg_apply3(g, lv, z) name:nil];
        MPSGraphTensor *upd = [g multiplicationWithPrimaryTensor:om
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:lv->inv_diag secondaryTensor:res name:nil]
                                                            name:nil];
        z = [g additionWithPrimaryTensor:z secondaryTensor:upd name:nil];
    }
    return z;
}

static MPSGraphTensor *mg_vcycle3(MPSGraph *g, const mg_lv3 *lvs, uint32_t nl,
                                  uint32_t l, MPSGraphTensor *r)
{
    const mg_lv3 *lv = &lvs[l];
    MPSGraphTensor *om0 = [g constantWithScalar:0.75 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z = [g multiplicationWithPrimaryTensor:om0
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:lv->inv_diag secondaryTensor:r name:nil]
                                                      name:nil];
    if (l + 1u == nl) {
        return mg_jacobi3(g, lv, r, z, 11, 0.75);
    }
    z = mg_jacobi3(g, lv, r, z, 1, 0.75);
    MPSGraphTensor *res = [g subtractionWithPrimaryTensor:r secondaryTensor:mg_apply3(g, lv, z) name:nil];
    const mg_lv3 *co = &lvs[l + 1u];
    // 2x2x2 Galerkin restriction: reshape [cz,2,cy,2,cx,2] -> sum axes (1,3,5)
    MPSGraphTensor *r6 = [g reshapeTensor:res
                                withShape:@[@(co->nz), @2, @(co->ny), @2, @(co->nx), @2]
                                     name:nil];
    MPSGraphTensor *cr = [g reductionSumWithTensor:r6 axes:@[@1, @3, @5] name:nil];
    cr = [g reshapeTensor:cr withShape:@[@(co->nz), @(co->ny), @(co->nx)] name:nil];
    MPSGraphTensor *cz = mg_vcycle3(g, lvs, nl, l + 1u, cr);
    // 2x2x2 Prolongation: reshape [cz,1,cy,1,cx,1] -> broadcast [cz,2,cy,2,cx,2] -> reshape [fz,fy,fx]
    MPSGraphTensor *p6 = [g reshapeTensor:cz
                                withShape:@[@(co->nz), @1, @(co->ny), @1, @(co->nx), @1]
                                     name:nil];
    p6 = [g broadcastTensor:p6 toShape:@[@(co->nz), @2, @(co->ny), @2, @(co->nx), @2] name:nil];
    MPSGraphTensor *fz = [g reshapeTensor:p6 withShape:@[@(lv->nz), @(lv->ny), @(lv->nx)] name:nil];
    z = [g additionWithPrimaryTensor:z secondaryTensor:fz name:nil];
    return mg_jacobi3(g, lv, r, z, 2, 0.75);
}

static uint32_t mg_build_hier3(MPSGraph *g, MPSGraphTensor *tx0,
                               MPSGraphTensor *ty0, MPSGraphTensor *tz0,
                               MPSGraphTensor *dbc0, uint32_t nx, uint32_t ny,
                               uint32_t nz, mg_lv3 lvs[6])
{
    uint32_t nl = 0u;
    uint32_t cx = nx, cy = ny, cz = nz;
    MPSGraphTensor *tx = tx0, *ty = ty0, *tz = tz0, *dbc = dbc0;
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    for (;;) {
        lvs[nl].nx = cx; lvs[nl].ny = cy; lvs[nl].nz = cz;
        lvs[nl].tx = tx; lvs[nl].ty = ty; lvs[nl].tz = tz;
        MPSGraphTensor *dg = dbc;
        if (cx > 1u) {
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:tx name:nil];
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:mg_shift3(g, tx, 2, -1, cx, MPSGraphPaddingModeConstant, 0.0) name:nil];
        }
        if (cy > 1u) {
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:ty name:nil];
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:mg_shift3(g, ty, 1, -1, cy, MPSGraphPaddingModeConstant, 0.0) name:nil];
        }
        if (cz > 1u) {
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:tz name:nil];
            dg = [g additionWithPrimaryTensor:dg secondaryTensor:mg_shift3(g, tz, 0, -1, cz, MPSGraphPaddingModeConstant, 0.0) name:nil];
        }
        lvs[nl].diag = dg;
        lvs[nl].inv_diag = [g divisionWithPrimaryTensor:one secondaryTensor:[g additionWithPrimaryTensor:dg secondaryTensor:eps name:nil] name:nil];
        nl++;
        if (nl >= 4u || cx < 8u || cy < 8u || cz < 8u ||
            (cx & 1u) != 0u || (cy & 1u) != 0u || (cz & 1u) != 0u) {
            break;
        }
        const uint32_t nx2 = cx >> 1u, ny2 = cy >> 1u, nz2 = cz >> 1u;
        // Coarsen dbc: 2x2x2 sum
        MPSGraphTensor *d6 = [g reshapeTensor:dbc withShape:@[@(nz2), @2, @(ny2), @2, @(nx2), @2] name:nil];
        dbc = [g reshapeTensor:[g reductionSumWithTensor:d6 axes:@[@1, @3, @5] name:nil]
                     withShape:@[@(nz2), @(ny2), @(nx2)] name:nil];
        // Coarsen tx: slice odd x indices [1,3,...], sum over 2 in z and 2 in y
        MPSGraphTensor *tx6 = [g reshapeTensor:tx withShape:@[@(nz2), @2, @(ny2), @2, @(nx2), @2] name:nil];
        MPSGraphTensor *txo = [g sliceTensor:tx6 dimension:5 start:1 length:1 name:nil];
        tx = [g reshapeTensor:[g reductionSumWithTensor:txo axes:@[@1, @3, @5] name:nil]
                    withShape:@[@(nz2), @(ny2), @(nx2)] name:nil];
        // Coarsen ty: slice odd y indices, sum over 2 in z and 2 in x
        MPSGraphTensor *ty6 = [g reshapeTensor:ty withShape:@[@(nz2), @2, @(ny2), @2, @(nx2), @2] name:nil];
        MPSGraphTensor *tyo = [g sliceTensor:ty6 dimension:3 start:1 length:1 name:nil];
        ty = [g reshapeTensor:[g reductionSumWithTensor:tyo axes:@[@1, @3, @5] name:nil]
                    withShape:@[@(nz2), @(ny2), @(nx2)] name:nil];
        // Coarsen tz: slice odd z indices, sum over 2 in y and 2 in x
        MPSGraphTensor *tz6 = [g reshapeTensor:tz withShape:@[@(nz2), @2, @(ny2), @2, @(nx2), @2] name:nil];
        MPSGraphTensor *tzo = [g sliceTensor:tz6 dimension:1 start:1 length:1 name:nil];
        tz = [g reshapeTensor:[g reductionSumWithTensor:tzo axes:@[@1, @3, @5] name:nil]
                    withShape:@[@(nz2), @(ny2), @(nx2)] name:nil];
        cx = nx2; cy = ny2; cz = nz2;
    }
    return nl;
}

static void build_darcy_mpsgraphs(BmPorousVsState *st)
{
    const bm_porous_darcy3d_desc *d = &st->d_darcy;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    MPSShape *sh3 = @[@(nz), @(ny), @(nx)];
    MPSShape *shx = @[@(nz), @(ny), @(nx + 1u)];
    MPSShape *shy = @[@(nz), @(ny + 1u), @(nx)];
    MPSShape *shz = @[@(nz + 1u), @(ny), @(nx)];
    MPSShape *sh1 = @[@1];

    MPSGraphTensorData *td_perm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rhs = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rz0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a3 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_r1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_rz1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_b3 shape:sh1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tx = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_c0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ty = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_c1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tz = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_c2 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dbc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_c3 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pout = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ux = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:shx dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uy = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out2 shape:shy dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uz = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out3 shape:shz dataType:MPSDataTypeFloat32];

    const float h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));
    const double ax = (double)(h_max / d->dx) * (h_max / d->dx);
    const double ay = (double)(h_max / d->dy) * (h_max / d->dy);
    const double az = (double)(h_max / d->dz) * (h_max / d->dz);

    // Pre graph: assemble tx, ty, tz, dbc, r0 = b, p0 = 0, d0 = V(b), rz0 = <b, d0>
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *t_perm = [g_pre placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"perm"];
    MPSGraphTensor *t_rhs = [g_pre placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"rhs"];
    MPSGraphTensor *inv_mu = [g_pre constantWithScalar:(1.0 / d->mu) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kh = [g_pre multiplicationWithPrimaryTensor:t_perm secondaryTensor:inv_mu name:nil];
    MPSGraphTensor *kp_x = mg_shift3(g_pre, kh, 2, +1, nx, MPSGraphPaddingModeConstant, 0.0);
    MPSGraphTensor *kp_y = mg_shift3(g_pre, kh, 1, +1, ny, MPSGraphPaddingModeConstant, 0.0);
    MPSGraphTensor *kp_z = mg_shift3(g_pre, kh, 0, +1, nz, MPSGraphPaddingModeConstant, 0.0);
    MPSGraphTensor *o_tx = [g_pre multiplicationWithPrimaryTensor:mg_harm(g_pre, kh, kp_x)
                                                  secondaryTensor:[g_pre constantWithScalar:ax dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *o_ty = [g_pre multiplicationWithPrimaryTensor:mg_harm(g_pre, kh, kp_y)
                                                  secondaryTensor:[g_pre constantWithScalar:ay dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *o_tz = [g_pre multiplicationWithPrimaryTensor:mg_harm(g_pre, kh, kp_z)
                                                  secondaryTensor:[g_pre constantWithScalar:az dataType:MPSDataTypeFloat32] name:nil];
    // Left & right Dirichlet-X masks
    MPSGraphTensor *c1 = [g_pre constantWithScalar:1.0 shape:@[@1, @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ml = [g_pre padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant
                              leftPadding:@[@0, @0, @0] rightPadding:@[@0, @0, @(nx - 1u)]
                            constantValue:0.0 name:nil];
    MPSGraphTensor *mr = [g_pre padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant
                              leftPadding:@[@0, @0, @(nx - 1u)] rightPadding:@[@0, @0, @0]
                            constantValue:0.0 name:nil];
    MPSGraphTensor *t2ax = [g_pre constantWithScalar:(2.0 * ax) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tl = [g_pre multiplicationWithPrimaryTensor:[g_pre multiplicationWithPrimaryTensor:kh secondaryTensor:t2ax name:nil]
                                                secondaryTensor:ml name:nil];
    MPSGraphTensor *tr = [g_pre multiplicationWithPrimaryTensor:[g_pre multiplicationWithPrimaryTensor:kh secondaryTensor:t2ax name:nil]
                                                secondaryTensor:mr name:nil];
    MPSGraphTensor *o_dbc = [g_pre additionWithPrimaryTensor:tl secondaryTensor:tr name:nil];
    MPSGraphTensor *o_r0 = [g_pre multiplicationWithPrimaryTensor:t_rhs
                                                  secondaryTensor:[g_pre constantWithScalar:(double)h_max * h_max dataType:MPSDataTypeFloat32] name:nil];
    o_r0 = [g_pre additionWithPrimaryTensor:o_r0
                            secondaryTensor:[g_pre multiplicationWithPrimaryTensor:tl secondaryTensor:[g_pre constantWithScalar:d->p_left dataType:MPSDataTypeFloat32] name:nil] name:nil];
    o_r0 = [g_pre additionWithPrimaryTensor:o_r0
                            secondaryTensor:[g_pre multiplicationWithPrimaryTensor:tr secondaryTensor:[g_pre constantWithScalar:d->p_right dataType:MPSDataTypeFloat32] name:nil] name:nil];
    mg_lv3 pre_lvs[6];
    uint32_t nl = mg_build_hier3(g_pre, o_tx, o_ty, o_tz, o_dbc, nx, ny, nz, pre_lvs);
    MPSGraphTensor *o_d0 = mg_vcycle3(g_pre, pre_lvs, nl, 0u, o_r0);
    MPSGraphTensor *o_p0 = [g_pre constantWithScalar:0.0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o_rz0 = [g_pre reshapeTensor:[g_pre reductionSumWithTensor:[g_pre multiplicationWithPrimaryTensor:o_r0 secondaryTensor:o_d0 name:nil] axes:@[@0, @1, @2] name:nil]
                                       withShape:sh1 name:nil];

    // Step graph: 1 MG-PCG iteration
    MPSGraph *g_st = [MPSGraph new];
    MPSGraphTensor *s_tx = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"tx"];
    MPSGraphTensor *s_ty = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"ty"];
    MPSGraphTensor *s_tz = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"tz"];
    MPSGraphTensor *s_dbc = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"dbc"];
    MPSGraphTensor *s_p = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *s_r = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"r"];
    MPSGraphTensor *s_d = [g_st placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *s_rz = [g_st placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"rz"];
    mg_lv3 st_lvs[6];
    uint32_t st_nl = mg_build_hier3(g_st, s_tx, s_ty, s_tz, s_dbc, nx, ny, nz, st_lvs);
    MPSGraphTensor *q = mg_apply3(g_st, &st_lvs[0], s_d);
    MPSGraphTensor *dq = [g_st reshapeTensor:[g_st reductionSumWithTensor:[g_st multiplicationWithPrimaryTensor:s_d secondaryTensor:q name:nil] axes:@[@0, @1, @2] name:nil]
                                   withShape:sh1 name:nil];
    MPSGraphTensor *eps = [g_st constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *alpha = [g_st divisionWithPrimaryTensor:s_rz secondaryTensor:[g_st additionWithPrimaryTensor:dq secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *p_n = [g_st additionWithPrimaryTensor:s_p secondaryTensor:[g_st multiplicationWithPrimaryTensor:alpha secondaryTensor:s_d name:nil] name:nil];
    MPSGraphTensor *r_n = [g_st subtractionWithPrimaryTensor:s_r secondaryTensor:[g_st multiplicationWithPrimaryTensor:alpha secondaryTensor:q name:nil] name:nil];
    MPSGraphTensor *z_n = mg_vcycle3(g_st, st_lvs, st_nl, 0u, r_n);
    MPSGraphTensor *rz_n = [g_st reshapeTensor:[g_st reductionSumWithTensor:[g_st multiplicationWithPrimaryTensor:r_n secondaryTensor:z_n name:nil] axes:@[@0, @1, @2] name:nil]
                                     withShape:sh1 name:nil];
    MPSGraphTensor *beta = [g_st divisionWithPrimaryTensor:rz_n secondaryTensor:[g_st additionWithPrimaryTensor:s_rz secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *d_n = [g_st additionWithPrimaryTensor:z_n secondaryTensor:[g_st multiplicationWithPrimaryTensor:beta secondaryTensor:s_d name:nil] name:nil];

    // Post graph: copy p_out + compute conservative fluxes ux, uy, uz
    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *po_perm = [g_post placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"perm"];
    MPSGraphTensor *po_p = [g_post placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *po_kh = [g_post multiplicationWithPrimaryTensor:po_perm secondaryTensor:[g_post constantWithScalar:(1.0 / d->mu) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *pl_c = [g_post constantWithScalar:d->p_left dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pr_c = [g_post constantWithScalar:d->p_right dataType:MPSDataTypeFloat32];
    MPSGraphTensor *p_x0 = [g_post sliceTensor:po_p dimension:2 start:0 length:1 name:nil];
    MPSGraphTensor *k_x0 = [g_post sliceTensor:po_kh dimension:2 start:0 length:1 name:nil];
    MPSGraphTensor *ux_l = [g_post multiplicationWithPrimaryTensor:[g_post multiplicationWithPrimaryTensor:k_x0 secondaryTensor:[g_post constantWithScalar:(-2.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                                   secondaryTensor:[g_post subtractionWithPrimaryTensor:p_x0 secondaryTensor:pl_c name:nil] name:nil];
    MPSGraphTensor *p_xl = [g_post sliceTensor:po_p dimension:2 start:0 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *p_xr = [g_post sliceTensor:po_p dimension:2 start:1 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *k_xl = [g_post sliceTensor:po_kh dimension:2 start:0 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *k_xr = [g_post sliceTensor:po_kh dimension:2 start:1 length:(NSInteger)(nx - 1u) name:nil];
    MPSGraphTensor *ux_m = [g_post multiplicationWithPrimaryTensor:[g_post multiplicationWithPrimaryTensor:mg_harm(g_post, k_xl, k_xr) secondaryTensor:[g_post constantWithScalar:(-1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                                   secondaryTensor:[g_post subtractionWithPrimaryTensor:p_xr secondaryTensor:p_xl name:nil] name:nil];
    MPSGraphTensor *p_xn = [g_post sliceTensor:po_p dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil];
    MPSGraphTensor *k_xn = [g_post sliceTensor:po_kh dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil];
    MPSGraphTensor *ux_r = [g_post multiplicationWithPrimaryTensor:[g_post multiplicationWithPrimaryTensor:k_xn secondaryTensor:[g_post constantWithScalar:(-2.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                                   secondaryTensor:[g_post subtractionWithPrimaryTensor:pr_c secondaryTensor:p_xn name:nil] name:nil];
    MPSGraphTensor *o_ux = [g_post concatTensors:@[ux_l, ux_m, ux_r] dimension:2 name:nil];
    MPSGraphTensor *p_yl = [g_post sliceTensor:po_p dimension:1 start:0 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *p_yr = [g_post sliceTensor:po_p dimension:1 start:1 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *k_yl = [g_post sliceTensor:po_kh dimension:1 start:0 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *k_yr = [g_post sliceTensor:po_kh dimension:1 start:1 length:(NSInteger)(ny - 1u) name:nil];
    MPSGraphTensor *uy_m = [g_post multiplicationWithPrimaryTensor:[g_post multiplicationWithPrimaryTensor:mg_harm(g_post, k_yl, k_yr) secondaryTensor:[g_post constantWithScalar:(-1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil]
                                                   secondaryTensor:[g_post subtractionWithPrimaryTensor:p_yr secondaryTensor:p_yl name:nil] name:nil];
    MPSGraphTensor *o_uy = [g_post padTensor:uy_m withPaddingMode:MPSGraphPaddingModeConstant
                                 leftPadding:@[@0, @1, @0] rightPadding:@[@0, @1, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *p_zl = [g_post sliceTensor:po_p dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil];
    MPSGraphTensor *p_zr = [g_post sliceTensor:po_p dimension:0 start:1 length:(NSInteger)(nz - 1u) name:nil];
    MPSGraphTensor *k_zl = [g_post sliceTensor:po_kh dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil];
    MPSGraphTensor *k_zr = [g_post sliceTensor:po_kh dimension:0 start:1 length:(NSInteger)(nz - 1u) name:nil];
    MPSGraphTensor *uz_m = [g_post multiplicationWithPrimaryTensor:[g_post multiplicationWithPrimaryTensor:mg_harm(g_post, k_zl, k_zr) secondaryTensor:[g_post constantWithScalar:(-1.0 / d->dz) dataType:MPSDataTypeFloat32] name:nil]
                                                   secondaryTensor:[g_post subtractionWithPrimaryTensor:p_zr secondaryTensor:p_zl name:nil] name:nil];
    MPSGraphTensor *o_uz = [g_post padTensor:uz_m withPaddingMode:MPSGraphPaddingModeConstant
                                 leftPadding:@[@1, @0, @0] rightPadding:@[@1, @0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *o_po = [g_post identityWithTensor:po_p name:nil];

    const uint32_t nit = 12u; // even so final p sits in td_p0
    NSDictionary *pre_f = @{t_perm: td_perm, t_rhs: td_rhs};
    NSDictionary *pre_r = @{o_tx: td_tx, o_ty: td_ty, o_tz: td_tz, o_dbc: td_dbc,
                            o_p0: td_p0, o_r0: td_r0, o_d0: td_d0, o_rz0: td_rz0};
    NSDictionary *s0_f = @{s_tx: td_tx, s_ty: td_ty, s_tz: td_tz, s_dbc: td_dbc,
                           s_p: td_p0, s_r: td_r0, s_d: td_d0, s_rz: td_rz0};
    NSDictionary *s0_r = @{p_n: td_p1, r_n: td_r1, d_n: td_d1, rz_n: td_rz1};
    NSDictionary *s1_f = @{s_tx: td_tx, s_ty: td_ty, s_tz: td_tz, s_dbc: td_dbc,
                           s_p: td_p1, s_r: td_r1, s_d: td_d1, s_rz: td_rz1};
    NSDictionary *s1_r = @{p_n: td_p0, r_n: td_r0, d_n: td_d0, rz_n: td_rz0};
    NSDictionary *po_f = @{po_perm: td_perm, po_p: td_p0};
    NSDictionary *po_r = @{o_po: td_pout, o_ux: td_ux, o_uy: td_uy, o_uz: td_uz};

    for (int m = 0; m < 4; m++) {
        const MPSGraphOptimization opt = (m & 1) ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
        const int uex = (m < 2);
        BmPorousMgProg *pr = [BmPorousMgProg new];
        pr.pre = pvs_compile_step(g_pre, pre_f, pre_r, opt, uex);
        pr.step0 = pvs_compile_step(g_st, s0_f, s0_r, opt, uex);
        pr.step1 = pvs_clone_step(pr.step0, s1_f, s1_r);
        pr.post = pvs_compile_step(g_post, po_f, po_r, opt, uex);
        pr.nIters = nit;
        if (pr.pre && pr.step0 && pr.step1 && pr.post) st->mg_progs[m] = pr;
    }
}

// 2D IMPES MPSGraph (single timestep ping-ponged T times inside one CB)
typedef struct mg_lv2 {
    uint32_t nx, ny;
    MPSGraphTensor *tx, *ty, *diag, *inv_diag;
} mg_lv2;

static MPSGraphTensor *mg_apply2(MPSGraph *g, const mg_lv2 *lv, MPSGraphTensor *x)
{
    MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:lv->diag secondaryTensor:x name:nil];
    if (lv->nx > 1u) {
        MPSGraphTensor *xm = mg_shift2(g, x, 1, -1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *xp = mg_shift2(g, x, 1, +1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *txm = mg_shift2(g, lv->tx, 1, -1, lv->nx, MPSGraphPaddingModeConstant, 0.0);
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:txm secondaryTensor:xm name:nil] name:nil];
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:lv->tx secondaryTensor:xp name:nil] name:nil];
    }
    if (lv->ny > 1u) {
        MPSGraphTensor *ym = mg_shift2(g, x, 0, -1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *yp = mg_shift2(g, x, 0, +1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *tym = mg_shift2(g, lv->ty, 0, -1, lv->ny, MPSGraphPaddingModeConstant, 0.0);
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:tym secondaryTensor:ym name:nil] name:nil];
        y = [g subtractionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:lv->ty secondaryTensor:yp name:nil] name:nil];
    }
    return y;
}

static MPSGraphTensor *mg_jacobi2(MPSGraph *g, const mg_lv2 *lv,
                                  MPSGraphTensor *r, MPSGraphTensor *z,
                                  int sweeps, double omega)
{
    MPSGraphTensor *om = [g constantWithScalar:omega dataType:MPSDataTypeFloat32];
    for (int s = 0; s < sweeps; s++) {
        MPSGraphTensor *res = [g subtractionWithPrimaryTensor:r secondaryTensor:mg_apply2(g, lv, z) name:nil];
        z = [g additionWithPrimaryTensor:z
                         secondaryTensor:[g multiplicationWithPrimaryTensor:om
                                                            secondaryTensor:[g multiplicationWithPrimaryTensor:lv->inv_diag secondaryTensor:res name:nil] name:nil]
                                    name:nil];
    }
    return z;
}

static MPSGraphTensor *mg_vcycle2(MPSGraph *g, const mg_lv2 *lvs, uint32_t nl,
                                  uint32_t l, MPSGraphTensor *r)
{
    const mg_lv2 *lv = &lvs[l];
    MPSGraphTensor *om0 = [g constantWithScalar:0.75 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z = [g multiplicationWithPrimaryTensor:om0
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:lv->inv_diag secondaryTensor:r name:nil]
                                                      name:nil];
    if (l + 1u == nl) return mg_jacobi2(g, lv, r, z, 9, 0.75);
    z = mg_jacobi2(g, lv, r, z, 1, 0.75);
    MPSGraphTensor *res = [g subtractionWithPrimaryTensor:r secondaryTensor:mg_apply2(g, lv, z) name:nil];
    const mg_lv2 *co = &lvs[l + 1u];
    MPSGraphTensor *r4 = [g reshapeTensor:res withShape:@[@(co->ny), @2, @(co->nx), @2] name:nil];
    MPSGraphTensor *cr = [g reshapeTensor:[g reductionSumWithTensor:r4 axes:@[@1, @3] name:nil]
                                withShape:@[@(co->ny), @(co->nx)] name:nil];
    MPSGraphTensor *cz = mg_vcycle2(g, lvs, nl, l + 1u, cr);
    MPSGraphTensor *p4 = [g reshapeTensor:cz withShape:@[@(co->ny), @1, @(co->nx), @1] name:nil];
    p4 = [g broadcastTensor:p4 toShape:@[@(co->ny), @2, @(co->nx), @2] name:nil];
    MPSGraphTensor *fz = [g reshapeTensor:p4 withShape:@[@(lv->ny), @(lv->nx)] name:nil];
    z = [g additionWithPrimaryTensor:z secondaryTensor:fz name:nil];
    return mg_jacobi2(g, lv, r, z, 2, 0.75);
}

static void mg_corey2(MPSGraph *g, const bm_porous_impes_desc *d,
                      MPSGraphTensor *sw, MPSGraphTensor **lw_o,
                      MPSGraphTensor **lo_o, MPSGraphTensor **lt_o,
                      MPSGraphTensor **fw_o, MPSGraphTensor **pc_o)
{
    MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *swr = [g constantWithScalar:d->swr dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv_sp = [g constantWithScalar:(1.0 / (1.0 - d->swr - d->sor)) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *se = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:sw secondaryTensor:swr name:nil]
                                            secondaryTensor:inv_sp name:nil];
    se = [g clampWithTensor:se minValueTensor:z0 maxValueTensor:o1 name:nil];
    MPSGraphTensor *krw = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(d->krw_max / d->mu_w) dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g powerWithPrimaryTensor:se secondaryTensor:[g constantWithScalar:d->nw dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *kro = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(d->kro_max / d->mu_o) dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g powerWithPrimaryTensor:[g subtractionWithPrimaryTensor:o1 secondaryTensor:se name:nil]
                                                                       secondaryTensor:[g constantWithScalar:d->no dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *lt = [g additionWithPrimaryTensor:krw secondaryTensor:kro name:nil];
    MPSGraphTensor *eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fw = [g divisionWithPrimaryTensor:krw secondaryTensor:[g additionWithPrimaryTensor:lt secondaryTensor:eps name:nil] name:nil];
    MPSGraphTensor *pc = z0;
    if (d->pc_entry > 0.0f) {
        MPSGraphTensor *sec = [g maximumWithPrimaryTensor:se secondaryTensor:[g constantWithScalar:0.02 dataType:MPSDataTypeFloat32] name:nil];
        pc = [g multiplicationWithPrimaryTensor:[g constantWithScalar:d->pc_entry dataType:MPSDataTypeFloat32]
                                secondaryTensor:[g powerWithPrimaryTensor:sec secondaryTensor:[g constantWithScalar:(-1.0 / d->nc) dataType:MPSDataTypeFloat32] name:nil] name:nil];
    }
    *lw_o = krw; *lo_o = kro; *lt_o = lt; *fw_o = fw; *pc_o = pc;
}

static void build_impes_mpsgraphs(BmPorousVsState *st)
{
    const bm_porous_impes_desc *d = &st->d_impes;
    const uint32_t nx = d->nx, ny = d->ny;
    MPSShape *sh2 = @[@(ny), @(nx)];

    MPSGraphTensorData *td_perm = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_phi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_swi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_swa = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_swb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh2 dataType:MPSDataTypeFloat32];

    // Pre graph: zero p_a, copy sw_in -> sw_a
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_sw = [g_pre placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"swi"];
    MPSGraphTensor *pre_p0 = [g_pre constantWithScalar:0.0 shape:sh2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pre_s0 = [g_pre identityWithTensor:pre_sw name:nil];

    // Single IMPES timestep graph: (perm, phi, p_in, sw_in) -> (p_out, sw_out)
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_perm = [g placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"perm"];
    MPSGraphTensor *t_phi = [g placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"phi"];
    MPSGraphTensor *t_p = [g placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"p"];
    MPSGraphTensor *t_sw = [g placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"sw"];

    MPSGraphTensor *lw, *lo, *lt, *fw, *pc;
    mg_corey2(g, d, t_sw, &lw, &lo, &lt, &fw, &pc);
    MPSGraphTensor *keff = [g multiplicationWithPrimaryTensor:t_perm secondaryTensor:lt name:nil];

    const double h_max = fmax((double)d->dx, (double)d->dy);
    const double ax = (h_max / d->dx) * (h_max / d->dx);
    const double ay = (h_max / d->dy) * (h_max / d->dy);
    MPSGraphTensor *ke_xp = mg_shift2(g, keff, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0);
    MPSGraphTensor *ke_yp = mg_shift2(g, keff, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0);
    MPSGraphTensor *tx = [g multiplicationWithPrimaryTensor:mg_harm(g, keff, ke_xp)
                                            secondaryTensor:[g constantWithScalar:ax dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:mg_harm(g, keff, ke_yp)
                                            secondaryTensor:[g constantWithScalar:ay dataType:MPSDataTypeFloat32] name:nil];

    MPSGraphTensor *c1 = [g constantWithScalar:1.0 shape:@[@1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ml = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @0] rightPadding:@[@0, @(nx - 1u)] constantValue:0.0 name:nil];
    MPSGraphTensor *mr = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @(nx - 1u)] rightPadding:@[@0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *dbc = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:keff secondaryTensor:[g constantWithScalar:(2.0 * ax) dataType:MPSDataTypeFloat32] name:nil]
                                             secondaryTensor:mr name:nil];
    MPSGraphTensor *b_rhs = [g multiplicationWithPrimaryTensor:ml
                                               secondaryTensor:[g constantWithScalar:(d->u_inj / d->dx * h_max * h_max) dataType:MPSDataTypeFloat32] name:nil];
    b_rhs = [g additionWithPrimaryTensor:b_rhs
                         secondaryTensor:[g multiplicationWithPrimaryTensor:dbc secondaryTensor:[g constantWithScalar:d->p_out dataType:MPSDataTypeFloat32] name:nil] name:nil];
    if (d->pc_entry > 0.0f) {
        MPSGraphTensor *kp_x = mg_harm(g, t_perm, mg_shift2(g, t_perm, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0));
        MPSGraphTensor *kp_y = mg_harm(g, t_perm, mg_shift2(g, t_perm, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0));
        MPSGraphTensor *lwx = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                 secondaryTensor:[g additionWithPrimaryTensor:lw secondaryTensor:mg_shift2(g, lw, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
        MPSGraphTensor *lwy = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                 secondaryTensor:[g additionWithPrimaryTensor:lw secondaryTensor:mg_shift2(g, lw, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
        MPSGraphTensor *dpcx = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 1, +1, nx, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
        MPSGraphTensor *dpcy = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 0, +1, ny, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
        MPSGraphTensor *fxp = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_x secondaryTensor:lwx name:nil] secondaryTensor:dpcx name:nil];
        MPSGraphTensor *fyp = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_y secondaryTensor:lwy name:nil] secondaryTensor:dpcy name:nil];
        MPSGraphTensor *fxm = mg_shift2(g, fxp, 1, -1, nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *fym = mg_shift2(g, fyp, 0, -1, ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *divp = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fxp secondaryTensor:fxm name:nil] secondaryTensor:[g constantWithScalar:ax dataType:MPSDataTypeFloat32] name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fyp secondaryTensor:fym name:nil] secondaryTensor:[g constantWithScalar:ay dataType:MPSDataTypeFloat32] name:nil] name:nil];
        b_rhs = [g subtractionWithPrimaryTensor:b_rhs secondaryTensor:divp name:nil];
    }

    // Build 2D even MG hierarchy (up to 4 levels)
    mg_lv2 lvs[5];
    uint32_t nl = 0u, cx = nx, cy = ny;
    MPSGraphTensor *ctx_t = tx, *cty_t = ty, *cdbc_t = dbc;
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps = [g constantWithScalar:1e-30 dataType:MPSDataTypeFloat32];
    for (;;) {
        lvs[nl].nx = cx; lvs[nl].ny = cy; lvs[nl].tx = ctx_t; lvs[nl].ty = cty_t;
        MPSGraphTensor *dg = [g additionWithPrimaryTensor:cdbc_t secondaryTensor:ctx_t name:nil];
        dg = [g additionWithPrimaryTensor:dg secondaryTensor:mg_shift2(g, ctx_t, 1, -1, cx, MPSGraphPaddingModeConstant, 0.0) name:nil];
        dg = [g additionWithPrimaryTensor:dg secondaryTensor:cty_t name:nil];
        dg = [g additionWithPrimaryTensor:dg secondaryTensor:mg_shift2(g, cty_t, 0, -1, cy, MPSGraphPaddingModeConstant, 0.0) name:nil];
        lvs[nl].diag = dg;
        lvs[nl].inv_diag = [g divisionWithPrimaryTensor:one secondaryTensor:[g additionWithPrimaryTensor:dg secondaryTensor:eps name:nil] name:nil];
        nl++;
        if (nl >= 4u || cx < 8u || cy < 8u || (cx & 1u) != 0u || (cy & 1u) != 0u) break;
        const uint32_t nx2 = cx >> 1u, ny2 = cy >> 1u;
        cdbc_t = [g reshapeTensor:[g reductionSumWithTensor:[g reshapeTensor:cdbc_t withShape:@[@(ny2), @2, @(nx2), @2] name:nil] axes:@[@1, @3] name:nil]
                        withShape:@[@(ny2), @(nx2)] name:nil];
        MPSGraphTensor *tx4 = [g reshapeTensor:ctx_t withShape:@[@(ny2), @2, @(nx2), @2] name:nil];
        ctx_t = [g reshapeTensor:[g reductionSumWithTensor:[g sliceTensor:tx4 dimension:3 start:1 length:1 name:nil] axes:@[@1, @3] name:nil]
                       withShape:@[@(ny2), @(nx2)] name:nil];
        MPSGraphTensor *ty4 = [g reshapeTensor:cty_t withShape:@[@(ny2), @2, @(nx2), @2] name:nil];
        cty_t = [g reshapeTensor:[g reductionSumWithTensor:[g sliceTensor:ty4 dimension:1 start:1 length:1 name:nil] axes:@[@1, @3] name:nil]
                       withShape:@[@(ny2), @(nx2)] name:nil];
        cx = nx2; cy = ny2;
    }

    // 6 warm-started MG-PCG iterations inside step graph
    MPSGraphTensor *p_cur = t_p;
    MPSGraphTensor *r_cur = [g subtractionWithPrimaryTensor:b_rhs secondaryTensor:mg_apply2(g, &lvs[0], p_cur) name:nil];
    MPSGraphTensor *z_cur = mg_vcycle2(g, lvs, nl, 0u, r_cur);
    MPSGraphTensor *d_cur = z_cur;
    MPSGraphTensor *rz = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:r_cur secondaryTensor:z_cur name:nil] axes:@[@0, @1] name:nil];
    for (int it = 0; it < 6; it++) {
        MPSGraphTensor *q = mg_apply2(g, &lvs[0], d_cur);
        MPSGraphTensor *dq = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:d_cur secondaryTensor:q name:nil] axes:@[@0, @1] name:nil];
        MPSGraphTensor *al = [g divisionWithPrimaryTensor:rz secondaryTensor:[g additionWithPrimaryTensor:dq secondaryTensor:eps name:nil] name:nil];
        p_cur = [g additionWithPrimaryTensor:p_cur secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:d_cur name:nil] name:nil];
        r_cur = [g subtractionWithPrimaryTensor:r_cur secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:q name:nil] name:nil];
        if (it + 1 < 6) {
            z_cur = mg_vcycle2(g, lvs, nl, 0u, r_cur);
            MPSGraphTensor *rzn = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:r_cur secondaryTensor:z_cur name:nil] axes:@[@0, @1] name:nil];
            MPSGraphTensor *be = [g divisionWithPrimaryTensor:rzn secondaryTensor:[g additionWithPrimaryTensor:rz secondaryTensor:eps name:nil] name:nil];
            d_cur = [g additionWithPrimaryTensor:z_cur secondaryTensor:[g multiplicationWithPrimaryTensor:be secondaryTensor:d_cur name:nil] name:nil];
            rz = rzn;
        }
    }

    // Total face velocities utx, uty
    MPSGraphTensor *p_xp = mg_shift2(g, p_cur, 1, +1, nx, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *p_yp = mg_shift2(g, p_cur, 0, +1, ny, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *utx_int = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mg_harm(g, keff, ke_xp)
                                                                                    secondaryTensor:[g constantWithScalar:(-1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                                 secondaryTensor:[g subtractionWithPrimaryTensor:p_xp secondaryTensor:p_cur name:nil] name:nil];
    if (d->pc_entry > 0.0f) {
        MPSGraphTensor *kp_x = mg_harm(g, t_perm, mg_shift2(g, t_perm, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0));
        MPSGraphTensor *lwx = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                 secondaryTensor:[g additionWithPrimaryTensor:lw secondaryTensor:mg_shift2(g, lw, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
        MPSGraphTensor *dpcx = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 1, +1, nx, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
        utx_int = [g additionWithPrimaryTensor:utx_int
                               secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_x secondaryTensor:lwx name:nil]
                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:dpcx secondaryTensor:[g constantWithScalar:(1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    }
    MPSGraphTensor *utx_rb = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:keff secondaryTensor:[g constantWithScalar:(-2.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                                secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:d->p_out dataType:MPSDataTypeFloat32] secondaryTensor:p_cur name:nil] name:nil];
    MPSGraphTensor *utx = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:mr secondaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] name:nil]
                                   truePredicateTensor:utx_rb falsePredicateTensor:utx_int name:nil];
    MPSGraphTensor *uty = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mg_harm(g, keff, ke_yp)
                                                                                secondaryTensor:[g constantWithScalar:(-1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil]
                                             secondaryTensor:[g subtractionWithPrimaryTensor:p_yp secondaryTensor:p_cur name:nil] name:nil];
    if (d->pc_entry > 0.0f) {
        MPSGraphTensor *kp_y = mg_harm(g, t_perm, mg_shift2(g, t_perm, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0));
        MPSGraphTensor *lwy = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                 secondaryTensor:[g additionWithPrimaryTensor:lw secondaryTensor:mg_shift2(g, lw, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
        MPSGraphTensor *dpcy = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 0, +1, ny, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
        uty = [g additionWithPrimaryTensor:uty
                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_y secondaryTensor:lwy name:nil]
                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:dpcy secondaryTensor:[g constantWithScalar:(1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    }

    // Substepped upstream saturation transport
    MPSGraphTensor *sw_cur = t_sw;
    MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dt_sub = [g constantWithScalar:(d->dt / (float)d->n_substeps) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sw_lo = [g constantWithScalar:d->swr dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sw_hi = [g constantWithScalar:(1.0 - d->sor) dataType:MPSDataTypeFloat32];
    for (uint32_t sub = 0u; sub < d->n_substeps; sub++) {
        if (sub > 0u) mg_corey2(g, d, sw_cur, &lw, &lo, &lt, &fw, &pc);
        MPSGraphTensor *fw_xp = mg_shift2(g, fw, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *fw_yp = mg_shift2(g, fw, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *upx = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:utx secondaryTensor:z0 name:nil]
                                       truePredicateTensor:fw falsePredicateTensor:fw_xp name:nil];
        MPSGraphTensor *fx_r = [g multiplicationWithPrimaryTensor:utx secondaryTensor:upx name:nil];
        MPSGraphTensor *upy = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:uty secondaryTensor:z0 name:nil]
                                       truePredicateTensor:fw falsePredicateTensor:fw_yp name:nil];
        MPSGraphTensor *fy_r = [g multiplicationWithPrimaryTensor:uty secondaryTensor:upy name:nil];
        if (d->pc_entry > 0.0f) {
            MPSGraphTensor *mc = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:lw secondaryTensor:lo name:nil]
                                              secondaryTensor:[g additionWithPrimaryTensor:lt secondaryTensor:eps name:nil] name:nil];
            MPSGraphTensor *mcx = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g additionWithPrimaryTensor:mc secondaryTensor:mg_shift2(g, mc, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
            MPSGraphTensor *mcy = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                     secondaryTensor:[g additionWithPrimaryTensor:mc secondaryTensor:mg_shift2(g, mc, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0) name:nil] name:nil];
            MPSGraphTensor *kp_x = mg_harm(g, t_perm, mg_shift2(g, t_perm, 1, +1, nx, MPSGraphPaddingModeConstant, 0.0));
            MPSGraphTensor *kp_y = mg_harm(g, t_perm, mg_shift2(g, t_perm, 0, +1, ny, MPSGraphPaddingModeConstant, 0.0));
            MPSGraphTensor *dpcx = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 1, +1, nx, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
            MPSGraphTensor *dpcy = [g subtractionWithPrimaryTensor:mg_shift2(g, pc, 0, +1, ny, MPSGraphPaddingModeClampToEdge, 0.0) secondaryTensor:pc name:nil];
            fx_r = [g additionWithPrimaryTensor:fx_r secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_x secondaryTensor:mcx name:nil]
                                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dpcx secondaryTensor:[g constantWithScalar:(1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
            fy_r = [g additionWithPrimaryTensor:fy_r secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp_y secondaryTensor:mcy name:nil]
                                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dpcy secondaryTensor:[g constantWithScalar:(1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
        }
        MPSGraphTensor *fx_l = [g additionWithPrimaryTensor:mg_shift2(g, fx_r, 1, -1, nx, MPSGraphPaddingModeConstant, 0.0)
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:ml secondaryTensor:[g constantWithScalar:d->u_inj dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *fy_l = mg_shift2(g, fy_r, 0, -1, ny, MPSGraphPaddingModeConstant, 0.0);
        MPSGraphTensor *divf = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fx_r secondaryTensor:fx_l name:nil] secondaryTensor:[g constantWithScalar:(1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fy_r secondaryTensor:fy_l name:nil] secondaryTensor:[g constantWithScalar:(1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil] name:nil];
        sw_cur = [g subtractionWithPrimaryTensor:sw_cur
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:dt_sub secondaryTensor:t_phi name:nil] secondaryTensor:divf name:nil] name:nil];
        sw_cur = [g clampWithTensor:sw_cur minValueTensor:sw_lo maxValueTensor:sw_hi name:nil];
    }

    const int odd = (int)(d->n_steps & 1u);
    NSDictionary *pre_f = @{pre_sw: td_swi};
    NSDictionary *pre_r = odd ? @{pre_p0: td_pa, pre_s0: td_swa}
                              : @{pre_p0: td_pb, pre_s0: td_swb};
    NSDictionary *s0_f = odd ? @{t_perm: td_perm, t_phi: td_phi, t_p: td_pa, t_sw: td_swa}
                             : @{t_perm: td_perm, t_phi: td_phi, t_p: td_pb, t_sw: td_swb};
    NSDictionary *s0_r = odd ? @{p_cur: td_pb, sw_cur: td_swb}
                             : @{p_cur: td_pa, sw_cur: td_swa};
    NSDictionary *s1_f = odd ? @{t_perm: td_perm, t_phi: td_phi, t_p: td_pb, t_sw: td_swb}
                             : @{t_perm: td_perm, t_phi: td_phi, t_p: td_pa, t_sw: td_swa};
    NSDictionary *s1_r = odd ? @{p_cur: td_pa, sw_cur: td_swa}
                             : @{p_cur: td_pb, sw_cur: td_swb};

    for (int m = 0; m < 4; m++) {
        const MPSGraphOptimization opt = (m & 1) ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
        const int uex = (m < 2);
        BmPorousMgProg *pr = [BmPorousMgProg new];
        pr.pre = pvs_compile_step(g_pre, pre_f, pre_r, opt, uex);
        pr.step0 = pvs_compile_step(g, s0_f, s0_r, opt, uex);
        pr.step1 = pvs_clone_step(pr.step0, s1_f, s1_r);
        pr.nIters = d->n_steps;
        if (pr.pre && pr.step0 && pr.step1) st->mg_progs[m] = pr;
    }
}

// 3D TVD Van Leer + Langmuir Reactive Transport MPSGraph
static MPSGraphTensor *mg_van_leer(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    MPSGraphTensor *same = [g greaterThanWithPrimaryTensor:prod secondaryTensor:z0 name:nil];
    MPSGraphTensor *aa = [g absoluteWithTensor:a name:nil];
    MPSGraphTensor *ab = [g absoluteWithTensor:b name:nil];
    MPSGraphTensor *h = mg_harm(g, aa, ab);
    MPSGraphTensor *neg = [g lessThanWithPrimaryTensor:b secondaryTensor:z0 name:nil];
    MPSGraphTensor *sh = [g selectWithPredicateTensor:neg truePredicateTensor:[g negativeWithTensor:h name:nil] falsePredicateTensor:h name:nil];
    return [g selectWithPredicateTensor:same truePredicateTensor:sh falsePredicateTensor:z0 name:nil];
}

static void build_transport_mpsgraphs(BmPorousVsState *st)
{
    const bm_porous_transport_desc *d = &st->d_trans;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    MPSShape *sh3 = @[@(nz), @(ny), @(nx)];
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_b = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh3 dataType:MPSDataTypeFloat32];

    const double spd = sqrt((double)d->vx0 * d->vx0 + (double)d->vy0 * d->vy0 + (double)d->vz0 * d->vz0);
    const double rx = spd > 0.0 ? d->vx0 / spd : 0.0;
    const double ry = spd > 0.0 ? d->vy0 / spd : 0.0;
    const double rz = spd > 0.0 ? d->vz0 / spd : 0.0;
    const double dxx = d->d_mol + spd * (d->alpha_l * rx * rx + d->alpha_t * (ry * ry + rz * rz));
    const double dyy = d->d_mol + spd * (d->alpha_l * ry * ry + d->alpha_t * (rx * rx + rz * rz));
    const double dzz = d->d_mol + spd * (d->alpha_l * rz * rz + d->alpha_t * (rx * rx + ry * ry));

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *c = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];

    // X-direction (vx0 >= 0, INLET_X)
    MPSGraphTensor *cxm1 = mg_shift3(g, c, 2, -1, nx, MPSGraphPaddingModeConstant, d->c_inlet);
    MPSGraphTensor *cxp1 = mg_shift3(g, c, 2, +1, nx, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *cfx_r = [g additionWithPrimaryTensor:c
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                            secondaryTensor:mg_van_leer(g, [g subtractionWithPrimaryTensor:c secondaryTensor:cxm1 name:nil],
                                                                                                        [g subtractionWithPrimaryTensor:cxp1 secondaryTensor:c name:nil]) name:nil] name:nil];
    MPSGraphTensor *fx_r_int = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:d->vx0 dataType:MPSDataTypeFloat32] secondaryTensor:cfx_r name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(dxx / d->dx) dataType:MPSDataTypeFloat32]
                                                                                  secondaryTensor:[g subtractionWithPrimaryTensor:cxp1 secondaryTensor:c name:nil] name:nil] name:nil];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0 shape:@[@1, @1, @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ml = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @0, @0] rightPadding:@[@0, @0, @(nx - 1u)] constantValue:0.0 name:nil];
    MPSGraphTensor *mr = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @0, @(nx - 1u)] rightPadding:@[@0, @0, @0] constantValue:0.0 name:nil];
    MPSGraphTensor *fx_r = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:mr secondaryTensor:half name:nil]
                                    truePredicateTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:d->vx0 dataType:MPSDataTypeFloat32] secondaryTensor:c name:nil]
                                   falsePredicateTensor:fx_r_int name:nil];
    MPSGraphTensor *fx_lin = [g subtractionWithPrimaryTensor:[g constantWithScalar:(d->vx0 * d->c_inlet) dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(2.0 * dxx / d->dx) dataType:MPSDataTypeFloat32]
                                                                                secondaryTensor:[g subtractionWithPrimaryTensor:c secondaryTensor:[g constantWithScalar:d->c_inlet dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    MPSGraphTensor *fx_l = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:ml secondaryTensor:half name:nil]
                                    truePredicateTensor:fx_lin
                                   falsePredicateTensor:mg_shift3(g, fx_r, 2, -1, nx, MPSGraphPaddingModeConstant, 0.0) name:nil];

    // Y-direction (vy0 >= 0, zero-flux walls)
    MPSGraphTensor *cym1 = mg_shift3(g, c, 1, -1, ny, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *cyp1 = mg_shift3(g, c, 1, +1, ny, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *cfy_r = [g additionWithPrimaryTensor:c
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                            secondaryTensor:mg_van_leer(g, [g subtractionWithPrimaryTensor:c secondaryTensor:cym1 name:nil],
                                                                                                        [g subtractionWithPrimaryTensor:cyp1 secondaryTensor:c name:nil]) name:nil] name:nil];
    MPSGraphTensor *fy_r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:d->vy0 dataType:MPSDataTypeFloat32] secondaryTensor:cfy_r name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(dyy / d->dy) dataType:MPSDataTypeFloat32]
                                                                              secondaryTensor:[g subtractionWithPrimaryTensor:cyp1 secondaryTensor:c name:nil] name:nil] name:nil];
    MPSGraphTensor *my_top = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @(ny - 1u), @0] rightPadding:@[@0, @0, @0] constantValue:0.0 name:nil];
    fy_r = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:my_top secondaryTensor:half name:nil] truePredicateTensor:z0 falsePredicateTensor:fy_r name:nil];
    MPSGraphTensor *fy_l = mg_shift3(g, fy_r, 1, -1, ny, MPSGraphPaddingModeConstant, 0.0);

    // Z-direction (vz0 < 0, zero-flux walls)
    MPSGraphTensor *czp1 = mg_shift3(g, c, 0, +1, nz, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *czp2 = mg_shift3(g, czp1, 0, +1, nz, MPSGraphPaddingModeClampToEdge, 0.0);
    MPSGraphTensor *cfz_r = [g subtractionWithPrimaryTensor:czp1
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:half
                                                                               secondaryTensor:mg_van_leer(g, [g subtractionWithPrimaryTensor:czp2 secondaryTensor:czp1 name:nil],
                                                                                                           [g subtractionWithPrimaryTensor:czp1 secondaryTensor:c name:nil]) name:nil] name:nil];
    MPSGraphTensor *fz_r = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:d->vz0 dataType:MPSDataTypeFloat32] secondaryTensor:cfz_r name:nil]
                                           secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(dzz / d->dz) dataType:MPSDataTypeFloat32]
                                                                              secondaryTensor:[g subtractionWithPrimaryTensor:czp1 secondaryTensor:c name:nil] name:nil] name:nil];
    MPSGraphTensor *mz_top = [g padTensor:c1 withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@(nz - 1u), @0, @0] rightPadding:@[@0, @0, @0] constantValue:0.0 name:nil];
    fz_r = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:mz_top secondaryTensor:half name:nil] truePredicateTensor:z0 falsePredicateTensor:fz_r name:nil];
    MPSGraphTensor *fz_l = mg_shift3(g, fz_r, 0, -1, nz, MPSGraphPaddingModeConstant, 0.0);

    MPSGraphTensor *divf = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fx_r secondaryTensor:fx_l name:nil] secondaryTensor:[g constantWithScalar:(1.0 / d->dx) dataType:MPSDataTypeFloat32] name:nil]
                                        secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fy_r secondaryTensor:fy_l name:nil] secondaryTensor:[g constantWithScalar:(1.0 / d->dy) dataType:MPSDataTypeFloat32] name:nil]
                                                                     secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:fz_r secondaryTensor:fz_l name:nil] secondaryTensor:[g constantWithScalar:(1.0 / d->dz) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];

    // Conservative Langmuir inversion
    MPSGraphTensor *qmkl = [g constantWithScalar:((double)d->q_max * d->k_langmuir) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kl = [g constantWithScalar:d->k_langmuir dataType:MPSDataTypeFloat32];
    MPSGraphTensor *o1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *m0 = [g additionWithPrimaryTensor:c
                                      secondaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qmkl secondaryTensor:c name:nil]
                                                                   secondaryTensor:[g additionWithPrimaryTensor:o1 secondaryTensor:[g multiplicationWithPrimaryTensor:kl secondaryTensor:c name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *mt = [g maximumWithPrimaryTensor:z0
                                     secondaryTensor:[g subtractionWithPrimaryTensor:m0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:d->dt dataType:MPSDataTypeFloat32] secondaryTensor:divf name:nil] name:nil] name:nil];
    const double a_val = 1.0 + (double)d->dt * d->decay_lambda;
    MPSGraphTensor *b = [g subtractionWithPrimaryTensor:[g constantWithScalar:(a_val + (double)d->q_max * d->k_langmuir) dataType:MPSDataTypeFloat32]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:kl secondaryTensor:mt name:nil] name:nil];
    MPSGraphTensor *disc = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:b secondaryTensor:b name:nil]
                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(4.0 * a_val * d->k_langmuir) dataType:MPSDataTypeFloat32] secondaryTensor:mt name:nil] name:nil] name:nil];
    MPSGraphTensor *c_pos = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:mt name:nil]
                                         secondaryTensor:[g additionWithPrimaryTensor:b secondaryTensor:disc name:nil] name:nil];
    MPSGraphTensor *c_neg = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:disc secondaryTensor:b name:nil]
                                         secondaryTensor:[g constantWithScalar:(2.0 * a_val * d->k_langmuir) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *c_out = [g maximumWithPrimaryTensor:z0
                                        secondaryTensor:[g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:b secondaryTensor:z0 name:nil]
                                                                 truePredicateTensor:c_pos falsePredicateTensor:c_neg name:nil] name:nil];

    // Pre copy c_in -> starting ping-pong slot so final result always lands in td_b
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *p_in = [g_pre placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"ci"];
    MPSGraphTensor *p_out = [g_pre identityWithTensor:p_in name:nil];
    const int odd = (int)(d->n_steps & 1u);
    NSDictionary *pre_f = @{p_in: td_in};
    NSDictionary *pre_r = odd ? @{p_out: td_a} : @{p_out: td_b};
    NSDictionary *s0_f = odd ? @{c: td_a} : @{c: td_b};
    NSDictionary *s0_r = odd ? @{c_out: td_b} : @{c_out: td_a};
    NSDictionary *s1_f = odd ? @{c: td_b} : @{c: td_a};
    NSDictionary *s1_r = odd ? @{c_out: td_a} : @{c_out: td_b};

    for (int m = 0; m < 4; m++) {
        const MPSGraphOptimization opt = (m & 1) ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
        const int uex = (m < 2);
        BmPorousMgProg *pr = [BmPorousMgProg new];
        pr.pre = pvs_compile_step(g_pre, pre_f, pre_r, opt, uex);
        pr.step0 = pvs_compile_step(g, s0_f, s0_r, opt, uex);
        pr.step1 = pvs_clone_step(pr.step0, s1_f, s1_r);
        pr.nIters = d->n_steps;
        if (pr.pre && pr.step0 && pr.step1) st->mg_progs[m] = pr;
    }
}

// Batched Peaceman + ES-MDA MPSGraph (1-step ping-ponged Na=4 times in one CB)
static void build_esmda_mpsgraphs(BmPorousVsState *st)
{
    const bm_porous_esmda_desc *d = &st->d_esmda;
    const uint32_t B = d->batch, M = d->n_params, Ne = d->n_ens, Nd = d->n_obs, Na = d->n_assim;
    MPSShape *sh_m = @[@(B), @(M), @(Ne)];
    MPSShape *sh_d = @[@(B), @(Nd), @(Ne)];
    MPSShape *sh_ob = @[@(B), @(Nd), @1];
    MPSShape *sh_w = @[@(Nd)];
    MPSShape *sh_ws = @[@1, @(Nd), @1];

    MPSGraphTensorData *td_mi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:sh_m dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ob = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:sh_ob dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_sd = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:sh_ob dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_wc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:sh_w dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_wsc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in4 shape:sh_ws dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ma = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0 shape:sh_m dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out0 shape:sh_m dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_do = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:sh_d dataType:MPSDataTypeFloat32];

    // 1 assimilation step graph
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_m = [g placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:@"m"];
    MPSGraphTensor *t_ob = [g placeholderWithShape:sh_ob dataType:MPSDataTypeFloat32 name:@"ob"];
    MPSGraphTensor *t_sd = [g placeholderWithShape:sh_ob dataType:MPSDataTypeFloat32 name:@"sd"];
    MPSGraphTensor *t_wc = [g placeholderWithShape:sh_w dataType:MPSDataTypeInt32 name:@"wc"];
    MPSGraphTensor *t_wsc = [g placeholderWithShape:sh_ws dataType:MPSDataTypeFloat32 name:@"wsc"];
    MPSGraphTensor *t_eps = [g placeholderWithShape:sh_d dataType:MPSDataTypeFloat32 name:@"eps"];

    MPSGraphTensor *m_w = [g gatherWithUpdatesTensor:t_m indicesTensor:t_wc axis:1 batchDimensions:0 name:nil];
    MPSGraphTensor *df = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:m_w name:nil] secondaryTensor:t_wsc name:nil];
    MPSGraphTensor *dm = [g meanOfTensor:df axes:@[@2] name:nil];
    MPSGraphTensor *da_d = [g subtractionWithPrimaryTensor:df secondaryTensor:dm name:nil];
    MPSGraphTensor *mm = [g meanOfTensor:t_m axes:@[@2] name:nil];
    MPSGraphTensor *da_m = [g subtractionWithPrimaryTensor:t_m secondaryTensor:mm name:nil];
    MPSGraphTensor *inv_nem1 = [g constantWithScalar:(1.0 / (double)(Ne - 1u)) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *da_dt = [g transposeTensor:da_d dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *cdd = [g multiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:da_d secondaryTensor:da_dt name:nil]
                                             secondaryTensor:inv_nem1 name:nil];
    // Diagonal R = ak * sd^2 via eye [1, Nd, Nd]
    MPSGraphTensor *sd2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)Na dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:t_sd secondaryTensor:t_sd name:nil] name:nil];
    MPSGraphTensor *eye_b = [g placeholderWithShape:@[@1, @(Nd), @(Nd)] dataType:MPSDataTypeFloat32 name:@"eye"];
    MPSGraphTensor *r_diag = [g multiplicationWithPrimaryTensor:eye_b secondaryTensor:sd2 name:nil];
    MPSGraphTensor *s_mat = [g additionWithPrimaryTensor:cdd secondaryTensor:r_diag name:nil];
    MPSGraphTensor *s_inv = [g inverseOfTensor:s_mat name:nil];
    MPSGraphTensor *innov = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:t_ob
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:sqrt((double)Na) dataType:MPSDataTypeFloat32] secondaryTensor:t_sd name:nil]
                                                                                                            secondaryTensor:t_eps name:nil] name:nil]
                                            secondaryTensor:df name:nil];
    MPSGraphTensor *w_sol = [g matrixMultiplicationWithPrimaryTensor:s_inv secondaryTensor:innov name:nil];
    MPSGraphTensor *cmd = [g multiplicationWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:da_m secondaryTensor:da_dt name:nil]
                                             secondaryTensor:inv_nem1 name:nil];
    MPSGraphTensor *m_next = [g additionWithPrimaryTensor:t_m
                                          secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:cmd secondaryTensor:w_sol name:nil] name:nil];

    // Post graph: posterior Peaceman forward d_out
    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *pm_m = [g_post placeholderWithShape:sh_m dataType:MPSDataTypeFloat32 name:@"m"];
    MPSGraphTensor *pm_wc = [g_post placeholderWithShape:sh_w dataType:MPSDataTypeInt32 name:@"wc"];
    MPSGraphTensor *pm_wsc = [g_post placeholderWithShape:sh_ws dataType:MPSDataTypeFloat32 name:@"wsc"];
    MPSGraphTensor *pm_do = [g_post multiplicationWithPrimaryTensor:[g_post exponentWithTensor:[g_post gatherWithUpdatesTensor:pm_m indicesTensor:pm_wc axis:1 batchDimensions:0 name:nil] name:nil]
                                                    secondaryTensor:pm_wsc name:nil];

    MPSGraphTensorData *td_eye = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in5 shape:@[@1, @(Nd), @(Nd)] dataType:MPSDataTypeFloat32];

    for (int m = 0; m < 4; m++) {
        const MPSGraphOptimization opt = (m & 1) ? MPSGraphOptimizationLevel0 : MPSGraphOptimizationLevel1;
        const int uex = (m < 2);
        BmPorousMgProg *pr = [BmPorousMgProg new];
        NSMutableArray<BmPorousMgStep *> *steps = [NSMutableArray new];
        BmPorousMgStep *tmpl = nil;
        int ok = 1;
        id<MTLBuffer> ebufs[4] = {st->mg_c0, st->mg_c1, st->mg_c2, st->mg_c3};
        for (uint32_t s = 0u; s < Na && ok; s++) {
            MPSGraphTensorData *td_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:ebufs[s] shape:sh_d dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *src_m = (s == 0u) ? td_mi : ((s & 1u) ? td_ma : td_mb);
            MPSGraphTensorData *dst_m = ((s & 1u) == 0u) ? td_ma : td_mb;
            // Note: Na == 4 (even), so s=0: mi->ma, s=1: ma->mb, s=2: mb->ma, s=3: ma->mb (lands in td_mb!)
            NSDictionary *fd = @{t_m: src_m, t_ob: td_ob, t_sd: td_sd, t_wc: td_wc, t_wsc: td_wsc, t_eps: td_e, eye_b: td_eye};
            NSDictionary *rs = @{m_next: dst_m};
            BmPorousMgStep *st_step = (s == 0u) ? pvs_compile_step(g, fd, rs, opt, uex)
                                                : pvs_clone_step(tmpl, fd, rs);
            if (s == 0u) tmpl = st_step;
            if (!st_step) ok = 0;
            else [steps addObject:st_step];
        }
        pr.steps = steps;
        pr.post = pvs_compile_step(g_post, @{pm_m: td_mb, pm_wc: td_wc, pm_wsc: td_wsc}, @{pm_do: td_do}, opt, uex);
        if (ok && pr.post) st->mg_progs[m] = pr;
    }
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (Ours, Base, Corrupt, Verify, Sample, Release)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmPorousVsState *st)
{
    switch (st->kase) {
    case PVS_DARCY3D:
        return bm_gpu_porous_darcy3d_f32(
            st->ctx, &st->d_darcy, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, NULL, NULL, (__bridge void *)st->m_out0,
            (__bridge void *)st->m_out1, (__bridge void *)st->m_out2,
            (__bridge void *)st->m_out3, NULL, NULL);
    case PVS_IMPES:
        return bm_gpu_porous_impes_f32(
            st->ctx, &st->d_impes, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_in2, NULL,
            (__bridge void *)st->m_out0, (__bridge void *)st->m_out1, NULL, NULL);
    case PVS_BIOT:
        return bm_gpu_porous_biot_f32(
            st->ctx, &st->d_biot, (__bridge void *)st->m_in0, NULL, NULL, NULL,
            (__bridge void *)st->m_out0, (__bridge void *)st->m_out1,
            (__bridge void *)st->m_out2, (__bridge void *)st->m_out3, NULL, NULL);
    case PVS_DUAL_PORO:
        return bm_gpu_porous_dual_poro_f32(
            st->ctx, &st->d_dp, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_in2,
            (__bridge void *)st->m_in3, (__bridge void *)st->m_in4, NULL,
            (__bridge void *)st->m_out0, (__bridge void *)st->m_out1, NULL, NULL);
    case PVS_TRANSPORT:
        return bm_gpu_porous_transport_f32(
            st->ctx, &st->d_trans, (__bridge void *)st->m_in0, NULL, NULL, NULL,
            NULL, (__bridge void *)st->m_out0, NULL, NULL);
    case PVS_ESMDA:
        return bm_gpu_porous_esmda_f32(
            st->ctx, &st->d_esmda, (__bridge void *)st->m_in0,
            (__bridge void *)st->m_in1, (__bridge void *)st->m_in2, NULL,
            (__bridge void *)st->m_in3, (__bridge void *)st->m_in4, NULL,
            (__bridge void *)st->m_out0, (__bridge void *)st->m_out1,
            (__bridge void *)st->m_out2, (__bridge void *)st->m_out3, NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_mpsg(BmPorousVsState *st, pvs_cand c)
{
    const int idx = ((int)c - (int)PC_MG_EX1) / 2;
    const int use_ev = (((int)c - (int)PC_MG_EX1) & 1);
    BmPorousMgProg *pr = st->mg_progs[idx];
    if (pr == nil) return BM_ERR_UNSUPPORTED;

    if (st->kase == PVS_ESMDA) {
        // Generate exact Philox4x32-10 noise on every timed call (fair baseline)
        const bm_porous_esmda_desc *d = &st->d_esmda;
        const uint32_t B = d->batch, Nd = d->n_obs, Ne = d->n_ens, Na = d->n_assim;
        const size_t b_stride = (size_t)Nd * Ne;
        float *eptrs_arr[4] = {
            (float *)st->mg_c0.contents, (float *)st->mg_c1.contents,
            (float *)st->mg_c2.contents, (float *)st->mg_c3.contents};
        float *const *eptrs = eptrs_arr;
        dispatch_apply(PVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t tid) {
                           const uint32_t tot = Na * B;
                           const uint32_t s0 = (uint32_t)(((uint64_t)tot * tid) / PVS_PARTS);
                           const uint32_t s1 = (uint32_t)(((uint64_t)tot * (tid + 1u)) / PVS_PARTS);
                           for (uint32_t k = s0; k < s1; k++) {
                               const uint32_t s = k / B, b = k - s * B;
                               float *dst = eptrs[s] + (size_t)b * b_stride;
                               const size_t n_quads = (b_stride + 3u) >> 2u;
                               for (size_t q = 0u; q < n_quads; q++) {
                                   float z[4];
                                   pvs_philox_normal4(b, s, (uint32_t)q, 0u, d->seed_lo, d->seed_hi, z);
                                   const size_t base = q << 2u;
                                   for (size_t t = 0u; t < 4u && base + t < b_stride; t++) {
                                       dst[base + t] = z[t];
                                   }
                               }
                           }
                       });
    }

    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_queue];
        if (mcb == nil) return BM_ERR_METAL;
        if (pr.pre) pvs_encode_step(mcb, pr.pre);
        if (pr.steps) {
            for (BmPorousMgStep *s in pr.steps) pvs_encode_step(mcb, s);
        } else {
            for (uint32_t it = 0u; it < pr.nIters; it++) {
                pvs_encode_step(mcb, (it & 1u) ? pr.step1 : pr.step0);
            }
        }
        if (pr.post) pvs_encode_step(mcb, pr.post);
        return wait_cb_pvs(mcb.commandBuffer, use_ev);
    }
}

static bm_status run_base_cand(BmPorousVsState *st, pvs_cand c)
{
    if (pvs_is_mpsg(c)) return run_base_mpsg(st, c);
    switch (st->kase) {
    case PVS_DARCY3D:
        base_darcy3d_cpu(st, c == PC_VDSP);
        return BM_OK;
    case PVS_IMPES:
        base_impes_cpu(st, c == PC_VFORCE);
        return BM_OK;
    case PVS_BIOT:
        base_biot_cpu(st);
        return BM_OK;
    case PVS_DUAL_PORO:
        base_dual_poro_cpu(st);
        return BM_OK;
    case PVS_TRANSPORT:
        base_transport_cpu(st, c == PC_VFORCE);
        return BM_OK;
    case PVS_ESMDA:
        base_esmda_cpu(st, c == PC_BLAS_LAP);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void corrupt_side(BmPorousVsState *st, int side, pvs_cand cand)
{
    if (side == VS_OURS) {
        ((float *)st->m_out0.contents)[0] = NAN;
    } else if (pvs_is_mpsg(cand)) {
        ((float *)st->mg_out0.contents)[0] = NAN;
    } else {
        st->b_out0[0] = NAN;
    }
}

static int verify_side(BmPorousVsState *st, int side, pvs_cand cand,
                       const float *ref0, const float *ref1, const float *ref2,
                       char *msg, size_t msg_sz)
{
    const float *o0 = (side == VS_OURS) ? (const float *)st->m_out0.contents
                      : (pvs_is_mpsg(cand) ? (const float *)st->mg_out0.contents : st->b_out0);
    const float *o1 = (side == VS_OURS) ? (st->m_out1 ? (const float *)st->m_out1.contents : NULL)
                      : (pvs_is_mpsg(cand) ? (st->mg_out1 ? (const float *)st->mg_out1.contents : NULL) : st->b_out1);
    const float *o2 = (side == VS_OURS) ? (st->m_out2 ? (const float *)st->m_out2.contents : NULL)
                      : (pvs_is_mpsg(cand) ? (st->mg_out2 ? (const float *)st->mg_out2.contents : NULL) : st->b_out2);

    switch (st->kase) {
    case PVS_DARCY3D: {
        const size_t n = (size_t)st->d_darcy.nx * st->d_darcy.ny * st->d_darcy.nz;
        const size_t nfx = (size_t)st->d_darcy.nz * st->d_darcy.ny * (st->d_darcy.nx + 1u);
        const double ep = pvs_rel_l2(o0, ref0, n);
        const double eu = pvs_rel_l2(o1, ref1, nfx);
        const int ok = isfinite(ep) && isfinite(eu) && ep < 1e-3 && eu < 5e-3;
        snprintf(msg, msg_sz, "p_rel=%.2e ux_rel=%.2e", ep, eu);
        return ok;
    }
    case PVS_IMPES: {
        const size_t n = (size_t)st->d_impes.nx * st->d_impes.ny;
        const double ep = pvs_rel_l2(o0, ref0, n);
        const double es = pvs_rel_l2(o1, ref1, n);
        const int ok = isfinite(ep) && isfinite(es) && ep < 5e-3 && es < 2e-3;
        snprintf(msg, msg_sz, "p_rel=%.2e sw_rel=%.2e", ep, es);
        return ok;
    }
    case PVS_BIOT: {
        const size_t n = (size_t)st->d_biot.nx * st->d_biot.ny;
        const double eu = pvs_rel_l2(o0, ref0, 2u * n);
        const double ep = pvs_rel_l2(o1, ref1, n);
        const double es = pvs_rel_l2(o2, ref2, 3u * n);
        const int ok = isfinite(eu) && isfinite(ep) && isfinite(es) &&
                       eu < 1e-3 && ep < 1e-3 && es < 2e-3;
        snprintf(msg, msg_sz, "u_rel=%.2e p_rel=%.2e s_rel=%.2e", eu, ep, es);
        return ok;
    }
    case PVS_DUAL_PORO: {
        const size_t n = (size_t)st->d_dp.batch * st->d_dp.nx;
        const double ef = pvs_rel_l2(o0, ref0, n);
        const double em = pvs_rel_l2(o1, ref1, n);
        const int ok = isfinite(ef) && isfinite(em) && ef < 1e-4 && em < 1e-4;
        snprintf(msg, msg_sz, "pf_rel=%.2e pm_rel=%.2e", ef, em);
        return ok;
    }
    case PVS_TRANSPORT: {
        const size_t n = (size_t)st->d_trans.nx * st->d_trans.ny * st->d_trans.nz;
        const double ec = pvs_rel_l2(o0, ref0, n);
        const int ok = isfinite(ec) && ec < 2e-4;
        snprintf(msg, msg_sz, "c_rel=%.2e", ec);
        return ok;
    }
    case PVS_ESMDA: {
        const size_t mn = (size_t)st->d_esmda.batch * st->d_esmda.n_params * st->d_esmda.n_ens;
        const size_t dn = (size_t)st->d_esmda.batch * st->d_esmda.n_obs * st->d_esmda.n_ens;
        const double em = pvs_rel_l2(o0, ref0, mn);
        const double ed = pvs_rel_l2(o1, ref1, dn);
        const int ok = isfinite(em) && isfinite(ed) && em < 5e-3 && ed < 5e-3;
        snprintf(msg, msg_sz, "m_rel=%.2e d_rel=%.2e", em, ed);
        return ok;
    }
    }
    return 0;
}

static bm_status porous_vs_sample(void *raw, int side, uint32_t calls,
                                  uint64_t *ns)
{
    BmPorousVsState *st = (__bridge BmPorousVsState *)raw;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status s = (side == VS_OURS) ? run_ours_once(st)
                                        : run_base_cand(st, st->base_cand);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void porous_vs_release(void *raw)
{
    if (raw == NULL) return;
    @autoreleasepool {
        BmPorousVsState *st = (__bridge_transfer BmPorousVsState *)raw;
        (void)st;
    }
}

bm_status vs_porous_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (!request || !pair || !request->name) return BM_ERR_ARG;
    memset(pair, 0, sizeof *pair);
    @autoreleasepool {
        bm_status ms = open_pvs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        pvs_case kase;
        int want_dims = 3;
        bm_porous_mode mode = BM_POROUS_GPU;
        if (strcmp(request->name, "gpu.porous.darcy3d.f32") == 0) {
            kase = PVS_DARCY3D; want_dims = 3; mode = BM_POROUS_GPU;
        } else if (strcmp(request->name, "gpu.porous.impes.f32") == 0) {
            kase = PVS_IMPES; want_dims = 3; mode = BM_POROUS_GPU;
        } else if (strcmp(request->name, "gpu.porous.biot.f32") == 0) {
            kase = PVS_BIOT; want_dims = 3; mode = BM_POROUS_GPU;
        } else if (strcmp(request->name, "porous.hetero.dual_poro.f32") == 0) {
            kase = PVS_DUAL_PORO; want_dims = 3; mode = BM_POROUS_HETERO;
        } else if (strcmp(request->name, "gpu.porous.transport.f32") == 0) {
            kase = PVS_TRANSPORT; want_dims = 4; mode = BM_POROUS_GPU;
        } else if (strcmp(request->name, "porous.hetero.esmda.f32") == 0) {
            kase = PVS_ESMDA; want_dims = 4; mode = BM_POROUS_HETERO;
        } else {
            snprintf(message, message_size, "unknown porous case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim[%d] out of range", request->name, i);
                return BM_ERR_RANGE;
            }
        }

        BmPorousVsState *st = [BmPorousVsState new];
        st->kase = kase;
        ms = bm_gpu_porous_create((__bridge void *)g_pvs_dev,
                                  (__bridge void *)g_pvs_queue, mode, &st->ctx,
                                  message, message_size);
        if (ms != BM_OK) return ms;

        uint64_t seed = 177000ull + (uint64_t)kase;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL;
        double bytes = 0.0, flops = 0.0;
        pvs_cand cands[12];
        int ncands = 0;

        if (kase == PVS_DARCY3D) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            const uint64_t n64 = (uint64_t)nx * ny * nz;
            if (nx > BM_POROUS_MAX_DIM || ny > BM_POROUS_MAX_DIM ||
                nz > BM_POROUS_MAX_DIM || n64 > BM_POROUS_MAX_GRID_CELLS) {
                snprintf(message, message_size, "darcy3d dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t est = n64 * 140ull;
            if (est > PVS_MAX_MEM_BYTES || n64 * 4ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "darcy3d exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const size_t n = (size_t)n64;
            const size_t nfx = (size_t)nz * ny * (nx + 1u);
            const size_t nfy = (size_t)nz * (ny + 1u) * nx;
            const size_t nfz = (size_t)(nz + 1u) * ny * nx;
            st->d_darcy = bm_porous_darcy3d_desc_default(1u, nz, ny, nx, BM_POROUS_DARCY_DIRICHLET_X);
            st->d_darcy.p_left = 10.0f; st->d_darcy.p_right = 2.0f;
            st->d_darcy.max_iters = 48u; st->d_darcy.tol = 1e-5f;

            st->b_in0 = (float *)malloc(n * 4u);
            st->b_in1 = (float *)malloc(n * 4u);
            st->b_out0 = (float *)malloc(n * 4u);
            st->b_out1 = (float *)malloc(nfx * 4u);
            st->b_out2 = (float *)malloc(nfy * 4u);
            st->b_out3 = (float *)malloc(nfz * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->b_out2 || !st->b_out3 || !pvs_mg_alloc(&st->mg, nx, ny, nz)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t k = 0u; k < nz; k++) {
                for (uint32_t j = 0u; j < ny; j++) {
                    for (uint32_t i = 0u; i < nx; i++) {
                        const size_t id = ((size_t)k * ny + j) * nx + i;
                        const double f = 1.1 * sin(0.18 * (double)i + 0.13 * (double)j) +
                                         0.7 * cos(0.21 * (double)k - 0.09 * (double)i);
                        st->b_in0[id] = (float)exp(f);
                        st->b_in1[id] = (float)(0.02 * (pvs_u01(&seed) - 0.5));
                    }
                }
            }
            st->m_in0 = new_pvs_sh(n * 4ull); st->m_in1 = new_pvs_sh(n * 4ull);
            st->m_out0 = new_pvs_sh(n * 4ull); st->m_out1 = new_pvs_sh(nfx * 4ull);
            st->m_out2 = new_pvs_sh(nfy * 4ull); st->m_out3 = new_pvs_sh(nfz * 4ull);
            st->mg_in0 = new_pvs_sh(n * 4ull); st->mg_in1 = new_pvs_sh(n * 4ull);
            st->mg_a0 = new_pvs_sh(n * 4ull); st->mg_a1 = new_pvs_sh(n * 4ull);
            st->mg_a2 = new_pvs_sh(n * 4ull); st->mg_a3 = new_pvs_sh(64ull);
            st->mg_b0 = new_pvs_sh(n * 4ull); st->mg_b1 = new_pvs_sh(n * 4ull);
            st->mg_b2 = new_pvs_sh(n * 4ull); st->mg_b3 = new_pvs_sh(64ull);
            st->mg_c0 = new_pvs_sh(n * 4ull); st->mg_c1 = new_pvs_sh(n * 4ull);
            st->mg_c2 = new_pvs_sh(n * 4ull); st->mg_c3 = new_pvs_sh(n * 4ull);
            st->mg_out0 = new_pvs_sh(n * 4ull); st->mg_out1 = new_pvs_sh(nfx * 4ull);
            st->mg_out2 = new_pvs_sh(nfy * 4ull); st->mg_out3 = new_pvs_sh(nfz * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_out0 || !st->m_out1 ||
                !st->m_out2 || !st->m_out3 || !st->mg_in0 || !st->mg_in1 ||
                !st->mg_a0 || !st->mg_a1 || !st->mg_a2 || !st->mg_a3 ||
                !st->mg_b0 || !st->mg_b1 || !st->mg_b2 || !st->mg_b3 ||
                !st->mg_c0 || !st->mg_c1 || !st->mg_c2 || !st->mg_c3 ||
                !st->mg_out0 || !st->mg_out1 || !st->mg_out2 || !st->mg_out3) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, n * 4u);
            memcpy(st->m_in1.contents, st->b_in1, n * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, n * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, n * 4u);
            build_darcy_mpsgraphs(st);

            ref0 = (float *)malloc(n * 4u); ref1 = (float *)malloc(nfx * 4u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_porous_darcy3d_f32(&st->d_darcy, st->b_in0, st->b_in1, NULL, NULL,
                                           ref0, ref1, NULL, NULL, NULL, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "darcy ref failed"); return ms; }

            bytes = (double)(n * 3u + nfx + nfy + nfz) * 4.0;
            flops = (double)n * 240.0;
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_VDSP;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kase == PVS_IMPES) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nsteps = (uint32_t)request->dims[2];
            const uint64_t n64 = (uint64_t)nx * ny;
            if (nx > BM_POROUS_MAX_DIM || ny > BM_POROUS_MAX_DIM ||
                n64 > BM_POROUS_MAX_GRID_CELLS || nsteps > BM_POROUS_MAX_STEPS) {
                snprintf(message, message_size, "impes dims out of limits");
                return BM_ERR_RANGE;
            }
            if (n64 * 140ull > PVS_MAX_MEM_BYTES || n64 * 4ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "impes exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const size_t n = (size_t)n64;
            st->d_impes = bm_porous_impes_desc_default(1u, ny, nx, nsteps, BM_POROUS_IMPES_FLUX_X);
            st->d_impes.dt = 0.04f; st->d_impes.n_substeps = 2u;
            st->d_impes.p_iters = 16u; st->d_impes.p_tol = 1e-5f;
            st->d_impes.pc_entry = 0.02f; st->d_impes.u_inj = 0.25f;

            st->b_in0 = (float *)malloc(n * 4u); st->b_in1 = (float *)malloc(n * 4u);
            st->b_in2 = (float *)malloc(n * 4u);
            st->b_out0 = (float *)malloc(n * 4u); st->b_out1 = (float *)malloc(n * 4u);
            st->b_out2 = (float *)malloc(n * 4u);
            st->w0 = (float *)malloc(n * 4u); st->w1 = (float *)malloc(n * 4u);
            st->w2 = (float *)malloc(n * 4u); st->w3 = (float *)malloc(n * 4u);
            st->w4 = (float *)malloc(n * 4u); st->w5 = (float *)malloc(n * 4u);
            st->w6 = (float *)malloc(n * 4u); st->w7 = (float *)malloc(n * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->w0 || !st->w1 || !st->w2 ||
                !st->w3 || !st->w4 || !st->w5 || !st->w6 || !st->w7 ||
                !pvs_mg_alloc(&st->mg, nx, ny, 1u)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = (size_t)j * nx + i;
                    st->b_in0[id] = (float)exp(0.6 * sin(0.1 * (double)i + 0.15 * (double)j));
                    st->b_in1[id] = 0.25f;
                    st->b_in2[id] = 0.22f + 0.04f * (float)pvs_u01(&seed);
                }
            }
            st->m_in0 = new_pvs_sh(n * 4ull); st->m_in1 = new_pvs_sh(n * 4ull);
            st->m_in2 = new_pvs_sh(n * 4ull); st->m_out0 = new_pvs_sh(n * 4ull);
            st->m_out1 = new_pvs_sh(n * 4ull);
            st->mg_in0 = new_pvs_sh(n * 4ull); st->mg_in1 = new_pvs_sh(n * 4ull);
            st->mg_in2 = new_pvs_sh(n * 4ull); st->mg_a0 = new_pvs_sh(n * 4ull);
            st->mg_a1 = new_pvs_sh(n * 4ull); st->mg_out0 = new_pvs_sh(n * 4ull);
            st->mg_out1 = new_pvs_sh(n * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_out0 ||
                !st->m_out1 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_a0 || !st->mg_a1 || !st->mg_out0 || !st->mg_out1) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, n * 4u);
            memcpy(st->m_in1.contents, st->b_in1, n * 4u);
            memcpy(st->m_in2.contents, st->b_in2, n * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, n * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, n * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, n * 4u);
            build_impes_mpsgraphs(st);

            ref0 = (float *)malloc(n * 4u); ref1 = (float *)malloc(n * 4u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_porous_impes_f32(&st->d_impes, st->b_in0, st->b_in1, st->b_in2,
                                         NULL, ref0, ref1, NULL, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "impes ref failed"); return ms; }

            bytes = (double)n * 20.0 * (double)nsteps;
            flops = (double)n * 180.0 * (double)nsteps;
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_VFORCE;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else if (kase == PVS_BIOT) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nsteps = (uint32_t)request->dims[2];
            const uint64_t n64 = (uint64_t)nx * ny;
            if (nx > BM_POROUS_MAX_DIM || ny > BM_POROUS_MAX_DIM ||
                n64 > BM_POROUS_MAX_GRID_CELLS || nsteps > BM_POROUS_MAX_STEPS) {
                snprintf(message, message_size, "biot dims out of limits");
                return BM_ERR_RANGE;
            }
            if (n64 * 200ull > PVS_MAX_MEM_BYTES || n64 * 12ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "biot exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const size_t n = (size_t)n64;
            st->d_biot = bm_porous_biot_desc_default(1u, ny, nx, nsteps, BM_POROUS_BIOT_CONSOLIDATION);
            st->d_biot.dt = 0.05f; st->d_biot.n_fs_iters = 2u;
            st->d_biot.lin_iters = 16u; st->d_biot.tol = 1e-5f; st->d_biot.sigma_top = 5.0f;

            st->b_in0 = (float *)malloc(n * 4u);
            st->b_out0 = (float *)malloc(2u * n * 4u);
            st->b_out1 = (float *)malloc(n * 4u);
            st->b_out2 = (float *)malloc(3u * n * 4u);
            st->b_out3 = (float *)malloc(3u * n * 4u);
            if (!st->b_in0 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !pvs_mg_alloc(&st->mg, nx, ny, 1u) ||
                !pvs_biot_alloc(&st->biot_el, &st->d_biot)) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < n; i++) st->b_in0[i] = 0.5f * (float)pvs_u01(&seed);

            st->m_in0 = new_pvs_sh(n * 4ull);
            st->m_out0 = new_pvs_sh(2ull * n * 4ull);
            st->m_out1 = new_pvs_sh(n * 4ull);
            st->m_out2 = new_pvs_sh(3ull * n * 4ull);
            st->m_out3 = new_pvs_sh(3ull * n * 4ull);
            if (!st->m_in0 || !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->m_out3) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, n * 4u);

            ref0 = (float *)malloc(2u * n * 4u);
            ref1 = (float *)malloc(n * 4u);
            ref2 = (float *)malloc(3u * n * 4u);
            if (!ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_porous_biot_f32(&st->d_biot, st->b_in0, NULL, NULL, NULL,
                                        ref0, ref1, ref2, NULL, NULL, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "biot ref failed");
                return ms;
            }

            bytes = (double)n * 36.0 * (double)nsteps;
            flops = (double)n * 640.0 * (double)nsteps;
            cands[ncands++] = PC_GCD10;
        } else if (kase == PVS_DUAL_PORO) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t nx = (uint32_t)request->dims[1];
            const uint32_t nsteps = (uint32_t)request->dims[2];
            const uint64_t tot64 = (uint64_t)B * nx;
            if (B > BM_POROUS_MAX_BATCH || nx > BM_POROUS_MAX_DP_CELLS ||
                nsteps > BM_POROUS_MAX_STEPS ||
                tot64 * 64ull > PVS_MAX_MEM_BYTES || tot64 * 4ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "dual_poro dims out of limits");
                return BM_ERR_RANGE;
            }
            const size_t tot = (size_t)tot64;
            st->d_dp = bm_porous_dual_poro_desc_default(B, 1u, nx, nsteps, BM_POROUS_DP_DIRICHLET_BOTH);
            st->d_dp.dt = 0.02f; st->d_dp.theta = 0.5f; st->d_dp.p_bc = 1.0f;

            st->b_in0 = (float *)malloc(tot * 4u); st->b_in1 = (float *)malloc(tot * 4u);
            st->b_in2 = (float *)malloc(tot * 4u); st->b_in3 = (float *)malloc(tot * 4u);
            st->b_in4 = (float *)malloc(tot * 4u);
            st->b_out0 = (float *)malloc(tot * 4u); st->b_out1 = (float *)malloc(tot * 4u);
            st->w0 = (float *)malloc((size_t)PVS_PARTS * 6u * nx * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_in4 ||
                !st->b_out0 || !st->b_out1 || !st->w0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < tot; i++) {
                st->b_in0[i] = 5.0f + 2.0f * (float)pvs_u01(&seed);
                st->b_in1[i] = 2.0f + 1.0f * (float)pvs_u01(&seed);
                st->b_in2[i] = 0.8f + 1.5f * (float)pvs_u01(&seed);
                st->b_in3[i] = 0.1f + 0.1f * (float)pvs_u01(&seed);
                st->b_in4[i] = 0.6f + 0.3f * (float)pvs_u01(&seed);
            }
            st->m_in0 = new_pvs_sh(tot * 4ull); st->m_in1 = new_pvs_sh(tot * 4ull);
            st->m_in2 = new_pvs_sh(tot * 4ull); st->m_in3 = new_pvs_sh(tot * 4ull);
            st->m_in4 = new_pvs_sh(tot * 4ull);
            st->m_out0 = new_pvs_sh(tot * 4ull); st->m_out1 = new_pvs_sh(tot * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_in4 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, tot * 4u);
            memcpy(st->m_in1.contents, st->b_in1, tot * 4u);
            memcpy(st->m_in2.contents, st->b_in2, tot * 4u);
            memcpy(st->m_in3.contents, st->b_in3, tot * 4u);
            memcpy(st->m_in4.contents, st->b_in4, tot * 4u);

            ref0 = (float *)malloc(tot * 4u); ref1 = (float *)malloc(tot * 4u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_porous_dual_poro_f32(&st->d_dp, st->b_in0, st->b_in1, st->b_in2,
                                             st->b_in3, st->b_in4, NULL, ref0, ref1, NULL, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "dp ref failed"); return ms; }

            bytes = (double)tot * 28.0;
            flops = (double)tot * 38.0 * (double)nsteps;
            cands[ncands++] = PC_GCD10;
        } else if (kase == PVS_TRANSPORT) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            const uint32_t nsteps = (uint32_t)request->dims[3];
            const uint64_t n64 = (uint64_t)nx * ny * nz;
            if (nx > BM_POROUS_MAX_DIM || ny > BM_POROUS_MAX_DIM ||
                nz > BM_POROUS_MAX_DIM || n64 > BM_POROUS_MAX_GRID_CELLS ||
                nsteps > BM_POROUS_MAX_STEPS ||
                n64 * 64ull > PVS_MAX_MEM_BYTES || n64 * 4ull > (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "transport dims out of limits");
                return BM_ERR_RANGE;
            }
            const size_t n = (size_t)n64;
            st->d_trans = bm_porous_transport_desc_default(
                nz, ny, nx, nsteps, BM_POROUS_TVD_VAN_LEER, BM_POROUS_SORP_LANGMUIR,
                BM_POROUS_TRANS_INLET_X);
            st->d_trans.dt = 0.04f; st->d_trans.vx0 = 0.6f; st->d_trans.vy0 = 0.15f;
            st->d_trans.vz0 = -0.1f; st->d_trans.d_mol = 0.02f;
            st->d_trans.alpha_l = 0.05f; st->d_trans.alpha_t = 0.01f;
            st->d_trans.q_max = 1.5f; st->d_trans.k_langmuir = 1.2f;
            st->d_trans.decay_lambda = 0.02f; st->d_trans.c_inlet = 1.0f;

            st->b_in0 = (float *)malloc(n * 4u);
            st->b_out0 = (float *)malloc(n * 4u);
            st->w0 = (float *)malloc(n * 4u);
            st->w1 = (float *)malloc(n * 4u);
            st->w2 = (float *)malloc(n * 4u);
            if (!st->b_in0 || !st->b_out0 || !st->w0 || !st->w1 || !st->w2) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < n; i++) st->b_in0[i] = 0.5f * (float)pvs_u01(&seed);

            st->m_in0 = new_pvs_sh(n * 4ull); st->m_out0 = new_pvs_sh(n * 4ull);
            st->mg_in0 = new_pvs_sh(n * 4ull); st->mg_a0 = new_pvs_sh(n * 4ull);
            st->mg_out0 = new_pvs_sh(n * 4ull);
            if (!st->m_in0 || !st->m_out0 || !st->mg_in0 || !st->mg_a0 || !st->mg_out0) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, n * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, n * 4u);
            build_transport_mpsgraphs(st);

            ref0 = (float *)malloc(n * 4u);
            if (!ref0) { snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_porous_transport_f32(&st->d_trans, st->b_in0, NULL, NULL, NULL,
                                             NULL, ref0, NULL, NULL);
            if (ms != BM_OK) { free(ref0); snprintf(message, message_size, "transport ref failed"); return ms; }

            bytes = (double)n * 8.0 * (double)nsteps;
            flops = (double)n * 96.0 * (double)nsteps;
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_VFORCE;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        } else { // PVS_ESMDA
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t M = (uint32_t)request->dims[1];
            const uint32_t Ne = (uint32_t)request->dims[2];
            const uint32_t Nd = (uint32_t)request->dims[3];
            const uint32_t Na = 4u;
            if (B > BM_POROUS_MAX_BATCH || M > BM_POROUS_MAX_ESMDA_PARAMS ||
                Ne < 2u || Ne > BM_POROUS_MAX_ESMDA_ENS ||
                Nd > BM_POROUS_MAX_ESMDA_OBS || Nd > M) {
                snprintf(message, message_size, "esmda dims out of limits");
                return BM_ERR_RANGE;
            }
            const uint64_t mn64 = (uint64_t)B * M * Ne;
            const uint64_t dn64 = (uint64_t)B * Nd * Ne;
            const uint64_t ws_one = (uint64_t)M * Ne + 3ull * Nd * Ne + (uint64_t)Nd * Nd + (uint64_t)M * Nd + M + Nd;
            const uint64_t est = mn64 * 24ull + dn64 * 32ull + ws_one * PVS_PARTS * 4ull;
            if (mn64 * 4ull > (uint64_t)UINT32_MAX || est > PVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "esmda exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            const size_t mn = (size_t)mn64, dn = (size_t)dn64;
            st->d_esmda = bm_porous_esmda_desc_default(B, M, Ne, Nd, Na, BM_POROUS_ESMDA_PEACEMAN);

            st->b_in0 = (float *)malloc(mn * 4u);
            st->b_in1 = (float *)malloc((size_t)B * Nd * 4u);
            st->b_in2 = (float *)malloc((size_t)B * Nd * 4u);
            st->b_u0 = (uint32_t *)malloc((size_t)Nd * 4u);
            st->b_in3 = (float *)malloc((size_t)Nd * 7u * 4u);
            st->b_out0 = (float *)malloc(mn * 4u);
            st->b_out1 = (float *)malloc(dn * 4u);
            st->b_out2 = (float *)malloc((size_t)Nd * 4u);
            st->b_out3 = (float *)malloc((size_t)B * (Na + 1u) * 4u);
            st->w0 = (float *)malloc((size_t)PVS_PARTS * (size_t)ws_one * 4u);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_u0 ||
                !st->b_in3 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->b_out3 || !st->w0) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < mn; i++) st->b_in0[i] = 0.3f * (float)(pvs_u01(&seed) - 0.5);
            for (size_t i = 0u; i < (size_t)B * Nd; i++) {
                st->b_in1[i] = 28.0f + 4.0f * (float)pvs_u01(&seed);
                st->b_in2[i] = 2.0f;
            }
            float wsc_host[BM_POROUS_MAX_ESMDA_OBS];
            for (uint32_t w = 0u; w < Nd; w++) {
                st->b_u0[w] = (uint32_t)(((uint64_t)w * M) / Nd);
                float *g = st->b_in3 + w * 7u;
                g[0] = 20.0f; g[1] = 20.0f; g[2] = 10.0f;
                g[3] = 1.0f + 0.05f * (float)(w & 7u);
                g[4] = 0.1f; g[5] = 0.1f; g[6] = 3.0f;
                const float s = sqrtf(g[3]), is = 1.0f / s;
                const float r0 = 0.28f * sqrtf(s * g[0] * g[0] + is * g[1] * g[1]) / (sqrtf(s) + sqrtf(is));
                wsc_host[w] = (2.0f * (float)PVS_PI * g[2] * st->d_esmda.k_ref * sqrtf(g[3]) * g[6]) /
                              (st->d_esmda.mu * (logf(r0 / g[4]) + g[5]));
            }

            st->m_in0 = new_pvs_sh(mn * 4ull);
            st->m_in1 = new_pvs_sh((uint64_t)B * Nd * 4ull);
            st->m_in2 = new_pvs_sh((uint64_t)B * Nd * 4ull);
            st->m_in3 = new_pvs_sh((uint64_t)Nd * 4ull);
            st->m_in4 = new_pvs_sh((uint64_t)Nd * 7ull * 4ull);
            st->m_out0 = new_pvs_sh(mn * 4ull);
            st->m_out1 = new_pvs_sh(dn * 4ull);
            st->m_out2 = new_pvs_sh((uint64_t)Nd * 4ull);
            st->m_out3 = new_pvs_sh((uint64_t)B * (Na + 1u) * 4ull);

            st->mg_in0 = new_pvs_sh(mn * 4ull);
            st->mg_in1 = new_pvs_sh((uint64_t)B * Nd * 4ull);
            st->mg_in2 = new_pvs_sh((uint64_t)B * Nd * 4ull);
            st->mg_in3 = new_pvs_sh((uint64_t)Nd * 4ull);
            st->mg_in4 = new_pvs_sh((uint64_t)Nd * 4ull);
            st->mg_in5 = new_pvs_sh((uint64_t)Nd * Nd * 4ull);
            st->mg_a0 = new_pvs_sh(mn * 4ull);
            st->mg_c0 = new_pvs_sh(dn * 4ull); st->mg_c1 = new_pvs_sh(dn * 4ull);
            st->mg_c2 = new_pvs_sh(dn * 4ull); st->mg_c3 = new_pvs_sh(dn * 4ull);
            st->mg_out0 = new_pvs_sh(mn * 4ull);
            st->mg_out1 = new_pvs_sh(dn * 4ull);
            if (!st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_in4 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->m_out3 ||
                !st->mg_in0 || !st->mg_in1 || !st->mg_in2 || !st->mg_in3 || !st->mg_in4 ||
                !st->mg_in5 || !st->mg_a0 || !st->mg_c0 || !st->mg_c1 || !st->mg_c2 ||
                !st->mg_c3 || !st->mg_out0 || !st->mg_out1) {
                snprintf(message, message_size, "Metal buffer allocation failed");
                return BM_ERR_METAL;
            }
            memcpy(st->m_in0.contents, st->b_in0, mn * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)B * Nd * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)B * Nd * 4u);
            memcpy(st->m_in3.contents, st->b_u0, (size_t)Nd * 4u);
            memcpy(st->m_in4.contents, st->b_in3, (size_t)Nd * 7u * 4u);
            memcpy(st->mg_in0.contents, st->b_in0, mn * 4u);
            memcpy(st->mg_in1.contents, st->b_in1, (size_t)B * Nd * 4u);
            memcpy(st->mg_in2.contents, st->b_in2, (size_t)B * Nd * 4u);
            memcpy(st->mg_in3.contents, st->b_u0, (size_t)Nd * 4u);
            memcpy(st->mg_in4.contents, wsc_host, (size_t)Nd * 4u);
            float *eye_p = (float *)st->mg_in5.contents;
            memset(eye_p, 0, (size_t)Nd * Nd * 4u);
            for (uint32_t i = 0u; i < Nd; i++) eye_p[(size_t)i * Nd + i] = 1.0f;
            build_esmda_mpsgraphs(st);

            ref0 = (float *)malloc(mn * 4u); ref1 = (float *)malloc(dn * 4u);
            if (!ref0 || !ref1) { free(ref0); free(ref1); snprintf(message, message_size, "out of memory"); return BM_ERR_MEMORY; }
            ms = bm_cpu_porous_esmda_f32(&st->d_esmda, st->b_in0, st->b_in1, st->b_in2,
                                         NULL, st->b_u0, st->b_in3, NULL, ref0, ref1,
                                         NULL, NULL, NULL, NULL);
            if (ms != BM_OK) { free(ref0); free(ref1); snprintf(message, message_size, "esmda ref failed"); return ms; }

            bytes = (double)(mn * 2u + dn) * 4.0;
            flops = (double)Na * (double)B * (4.0 * (double)M * Ne * Nd + 2.0 * (double)Nd * Nd * Ne + (double)Nd * Nd * Nd / 3.0);
            cands[ncands++] = PC_GCD10;
            cands[ncands++] = PC_BLAS_LAP;
            cands[ncands++] = PC_MG_EX1; cands[ncands++] = PC_MG_EX1_EV;
            cands[ncands++] = PC_MG_EX0; cands[ncands++] = PC_MG_EX0_EV;
            cands[ncands++] = PC_MG_L1;  cands[ncands++] = PC_MG_L1_EV;
            cands[ncands++] = PC_MG_L0;  cands[ncands++] = PC_MG_L0_EV;
        }

        // Settle adaptive HETERO split and verify ours
        for (int i = 0; i < PVS_SETTLE_CALLS; i++) {
            ms = run_ours_once(st);
            if (ms != BM_OK) {
                snprintf(message, message_size, "ours failed with status %d", (int)ms);
                free(ref0); free(ref1); free(ref2);
                return ms;
            }
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, PC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, PC_GCD10, ref0, ref1, ref2,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every baseline candidate, verify outputs, pick fastest via shown_4g
        pvs_cand best_cand = cands[0];
        double best_ns = DBL_MAX;
        int any_ok = 0;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const pvs_cand c = cands[ci];
            bm_status cs = run_base_cand(st, c);
            char cmsg[160] = {0};
            int ok = (cs == BM_OK) &&
                     verify_side(st, VS_BASE, c, ref0, ref1, ref2, cmsg, sizeof cmsg);
            if (!ok) {
                pvs_add_trial(pair->trials, sizeof pair->trials,
                              pvs_cand_name(c), 0.0, 0);
                continue;
            }
            const uint64_t tw = bm_cpu_now_ns();
            while (bm_cpu_now_ns() - tw < PVS_TRIAL_WARM_NS) {
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
            }
            double ts[PVS_TRIAL_SAMPLES];
            for (int s = 0; s < PVS_TRIAL_SAMPLES && ok; s++) {
                const uint64_t t0 = bm_cpu_now_ns();
                if (run_base_cand(st, c) != BM_OK) { ok = 0; break; }
                ts[s] = (double)(bm_cpu_now_ns() - t0);
            }
            if (!ok) {
                pvs_add_trial(pair->trials, sizeof pair->trials,
                              pvs_cand_name(c), 0.0, 0);
                continue;
            }
            const double med = pvs_median_d(ts, PVS_TRIAL_SAMPLES);
            pvs_add_trial(pair->trials, sizeof pair->trials,
                          pvs_cand_name(c), med, 1);
            const double shown = pvs_shown_4g(med);
            if (shown < best_ns) {
                best_ns = shown;
                best_cand = c;
                any_ok = 1;
            }
        }

        st->base_cand = best_cand;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(best_cand));
        if (any_ok) {
            (void)run_base_cand(st, best_cand);
            if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, best_cand);
            pair->check_pass[VS_BASE] =
                verify_side(st, VS_BASE, best_cand, ref0, ref1, ref2,
                            pair->check[VS_BASE], sizeof pair->check[VS_BASE]);
        } else {
            pair->check_pass[VS_BASE] = 0;
            snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE],
                     "no passing base candidate");
        }

        free(ref0); free(ref1); free(ref2);

        pair->state = (__bridge_retained void *)st;
        pair->sample = porous_vs_sample;
        pair->release = porous_vs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        return BM_OK;
    }
}
