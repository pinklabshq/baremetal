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

#include <baremetal/biomed.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define BVS_CPU_THREADS 10u
#define BVS_TRIAL_SAMPLES 3
#define BVS_TRIAL_WARM_NS 15000000ull
#define BVS_SPIN_TIMEOUT_NS 60000000000ull
#define BVS_MAX_CANDS 8
#define BVS_MAX_RAM_BYTES (6ull << 30)
#define BVS_PI 3.14159265358979323846264338327950288
#define BVS_LN2 0.69314718055994530941723212145817657
#define BVS_LN4 1.38629436111989061883446424291635314
#define BVS_HEMO_MAX_MPS_STEPS 256u

typedef enum bvs_kind {
    BVS_CARDIAC = 0,
    BVS_HEMODYN = 1,
    BVS_HGO = 2,
    BVS_PBPK = 3,
    BVS_MUSCLE = 4,
    BVS_BIOHEAT = 5,
} bvs_kind;

typedef enum bvs_cand {
    BC_GCD_10C = 0,
    BC_VFORCE_10C = 1,
    BC_LAPACK_10C = 2,
    BC_MPSG_EXL1 = 3,
    BC_MPSG_EXL0 = 4,
    BC_MPSG_L1 = 5,
    BC_MPSG_L0 = 6,
} bvs_cand;

static id<MTLDevice> g_bvs_dev;
static id<MTLCommandQueue> g_bvs_q;
static id<MTLSharedEvent> g_bvs_ev;
static uint64_t g_bvs_sig;

static bm_status bvs_open_metal(char *message, size_t message_size)
{
    if (g_bvs_dev != nil) return BM_OK;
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
    g_bvs_dev = dev;
    g_bvs_q = q;
    g_bvs_ev = ev;
    return BM_OK;
}

static const char *bvs_cand_name(bvs_cand c)
{
    switch (c) {
    case BC_GCD_10C: return "gcd.10c";
    case BC_VFORCE_10C: return "vforce.10c";
    case BC_LAPACK_10C: return "lapack.10c";
    case BC_MPSG_EXL1: return "mpsg.exl1";
    case BC_MPSG_EXL0: return "mpsg.exl0";
    case BC_MPSG_L1: return "mpsg.l1.ev";
    case BC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t bvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double bvs_u01(uint64_t *st)
{
    return ((double)(bvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int bvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double bvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> bvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_bvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_biomed_buf bvs_buf(id<MTLBuffer> b)
{
    return (bm_biomed_buf){(__bridge void *)b, 0u};
}

static inline bm_biomed_buf bvs_null(void) { return (bm_biomed_buf){NULL, 0u}; }

static int bvs_all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double bvs_rel_l2(const float *a, const float *b, size_t n)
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

static bm_status bvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_bvs_sig;
    [mcb encodeSignalEvent:g_bvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_bvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > BVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (exL1 / exL0 / L1 / L0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct bvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} bvs_mps_bundle;

typedef struct bvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} bvs_mps_args;

static void bvs_mps_bundle_clear(bvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void bvs_mps_args_clear(bvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int bvs_bundle_compile(bvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    bvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_bvs_dev];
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
        bvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int bvs_args_build(const bvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          bvs_mps_args *a)
{
    bvs_mps_args_clear(a);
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
    if (b->ex_l1 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l1.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l1.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l1.targetTensors) [eo addObject:rd[t]];
        a->ex_l1_in = ei;
        a->ex_l1_out = eo;
    }
    if (b->ex_l0 != nil) {
        NSMutableArray<MPSGraphTensorData *> *ei =
            [NSMutableArray arrayWithCapacity:b->ex_l0.feedTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.feedTensors) [ei addObject:fd[t]];
        NSMutableArray<MPSGraphTensorData *> *eo =
            [NSMutableArray arrayWithCapacity:b->ex_l0.targetTensors.count];
        for (MPSGraphTensor *t in b->ex_l0.targetTensors) [eo addObject:rd[t]];
        a->ex_l0_in = ei;
        a->ex_l0_out = eo;
    }
    return 1;
}

static void bvs_encode_mps(MPSCommandBuffer *mcb, const bvs_mps_bundle *b,
                           const bvs_mps_args *a, bvs_cand c)
{
    if (c == BC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (c == BC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (c == BC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == BC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    }
}

typedef struct bvs_state {
    bvs_kind kind;
    bvs_cand best_cand;
    bm_gpu_biomed *ctx;
    int has_mps;

    bm_biomed_cardiac_params cardiac_p;
    bm_biomed_hemodyn_params hemo_p;
    bm_biomed_hgo_params hgo_p;
    bm_biomed_pbpk_params pbpk_p;
    bm_biomed_muscle_params muscle_p;
    bm_biomed_bioheat_params heat_p;

    // Shared input/output Metal buffers (separate base and ours outputs)
    id<MTLBuffer> in0, in1, in2, in3, in4;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;
    id<MTLBuffer> mtmp[8];

    // Pre-allocated zero-malloc CPU scratch for base candidates
    float *aux0, *aux1, *aux2, *aux3, *aux4, *aux5;
    void *ws_base;
    size_t ws_stride;

    // Independent pure-double verification references
    float *ref0, *ref1, *ref2;
    size_t ref0_n, ref1_n, ref2_n;

    // MPSGraph compiled bundles and argument sets
    bvs_mps_bundle mb0;
    bvs_mps_args ma0, ma1;
    bvs_mps_args *hemo_ma;
    uint32_t hemo_ma_n;
} bvs_state;

static void bvs_release(void *state)
{
    bvs_state *s = (bvs_state *)state;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_biomed_free(s->ctx);
    bvs_mps_bundle_clear(&s->mb0);
    bvs_mps_args_clear(&s->ma0);
    bvs_mps_args_clear(&s->ma1);
    if (s->hemo_ma != NULL) {
        for (uint32_t i = 0u; i < s->hemo_ma_n; i++) {
            bvs_mps_args_clear(&s->hemo_ma[i]);
        }
        free(s->hemo_ma);
    }
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil; s->in4 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil;
    for (int i = 0; i < 8; i++) s->mtmp[i] = nil;
    free(s->aux0); free(s->aux1); free(s->aux2);
    free(s->aux3); free(s->aux4); free(s->aux5);
    free(s->ws_base);
    free(s->ref0); free(s->ref1); free(s->ref2);
    free(s);
}

// ===========================================================================
// CASE 1: gpu.biomed.cardiac.f32 (2D/3D Anisotropic Monodomain PDE)
// ===========================================================================

static void bvs_cardiac_ref_d(const bvs_state *s, float *vo, float *wo)
{
    const bm_biomed_cardiac_params *p = &s->cardiac_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t nxy = (size_t)nx * ny, N = nxy * nz;
    double *vc = (double *)malloc(N * sizeof(double));
    double *wc = (double *)malloc(N * sizeof(double));
    double *vn = (double *)malloc(N * sizeof(double));
    double *wn = (double *)malloc(N * sizeof(double));
    const float *vi = (const float *)s->in0.contents;
    const float *wi = (const float *)s->in1.contents;
    const float *st = (const float *)s->in2.contents;
    for (size_t i = 0u; i < N; i++) {
        vc[i] = (double)vi[i];
        wc[i] = (double)wi[i];
    }
    const double dx = p->dx, dy = p->dy, dz = p->dz, dt = p->dt;
    const double cx = (double)p->d_par / (dx * dx);
    const double cy = (double)p->d_perp / (dy * dy);
    const double cz = nz > 1u ? (double)p->d_perp / (dz * dz) : 0.0;
    const double k = p->k_ap, a = p->a_ap, eps0 = p->eps0;
    const double mu1 = p->mu1, mu2 = p->mu2;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const double *vsrc = vc, *wsrc = wc;
        double *vdst = vn, *wdst = wn;
        dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = (N * t) / BVS_CPU_THREADS;
            size_t i1 = (N * (t + 1u)) / BVS_CPU_THREADS;
            for (size_t idx = i0; idx < i1; idx++) {
                uint32_t z = (uint32_t)(idx / nxy);
                size_t rem = idx - (size_t)z * nxy;
                uint32_t y = (uint32_t)(rem / nx);
                uint32_t x = (uint32_t)(rem - (size_t)y * nx);
                double v0 = vsrc[idx], w0 = wsrc[idx];
                double lap = 0.0;
                if (x + 1u < nx) lap += cx * (vsrc[idx + 1u] - v0);
                if (x > 0u) lap += cx * (vsrc[idx - 1u] - v0);
                if (y + 1u < ny) lap += cy * (vsrc[idx + nx] - v0);
                if (y > 0u) lap += cy * (vsrc[idx - nx] - v0);
                if (nz > 1u) {
                    if (z + 1u < nz) lap += cz * (vsrc[idx + nxy] - v0);
                    if (z > 0u) lap += cz * (vsrc[idx - nxy] - v0);
                }
                double ist = (double)st[idx];
                double f_ext = ist + lap;
                double eps_a = eps0 + (mu1 * w0) / (mu2 + v0);
                double fv1 = -k * v0 * (v0 - a) * (v0 - 1.0) - v0 * w0 + f_ext;
                double winf1 = -k * v0 * (v0 - a - 1.0);
                double vm = v0 + 0.5 * dt * fv1;
                double wm = w0 + (winf1 - w0) * (-expm1(-eps_a * 0.5 * dt));
                double eps_b = eps0 + (mu1 * w0) / (mu2 + vm);
                double fv2 = -k * vm * (vm - a) * (vm - 1.0) - vm * wm + f_ext;
                double winf2 = -k * vm * (vm - a - 1.0);
                vdst[idx] = v0 + dt * fv2;
                wdst[idx] = w0 + (winf2 - w0) * (-expm1(-eps_b * dt));
            }
        });
        double *tv = vc; vc = vn; vn = tv;
        double *tw = wc; wc = wn; wn = tw;
    }
    for (size_t i = 0u; i < N; i++) {
        vo[i] = (float)vc[i];
        wo[i] = (float)wc[i];
    }
    free(vc); free(wc); free(vn); free(wn);
}

static bm_status bvs_base_cardiac_gcd(bvs_state *s, int use_vforce)
{
    const bm_biomed_cardiac_params *p = &s->cardiac_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t nxy = (size_t)nx * ny, N = nxy * nz;
    const float *vi = (const float *)s->in0.contents;
    const float *wi = (const float *)s->in1.contents;
    const float *st = (const float *)s->in2.contents;
    float *vc = s->aux0, *wc = s->aux1, *vn = s->aux2, *wn = s->aux3;
    memcpy(vc, vi, N * sizeof(float));
    memcpy(wc, wi, N * sizeof(float));

    const float cx = p->d_par / (p->dx * p->dx);
    const float cy = p->d_perp / (p->dy * p->dy);
    const float cz = nz > 1u ? p->d_perp / (p->dz * p->dz) : 0.0f;
    const float dt = p->dt, hdt = 0.5f * p->dt;
    const float k = p->k_ap, a = p->a_ap, eps0 = p->eps0;
    const float mu1 = p->mu1, mu2 = p->mu2;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const float *vsrc = vc, *wsrc = wc;
        float *vdst = vn, *wdst = wn;
        dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
            size_t i0 = (N * t) / BVS_CPU_THREADS;
            size_t i1 = (N * (t + 1u)) / BVS_CPU_THREADS;
            if (!use_vforce) {
                for (size_t idx = i0; idx < i1; idx++) {
                    uint32_t z = (uint32_t)(idx / nxy);
                    size_t rem = idx - (size_t)z * nxy;
                    uint32_t y = (uint32_t)(rem / nx);
                    uint32_t x = (uint32_t)(rem - (size_t)y * nx);
                    float v0 = vsrc[idx], w0 = wsrc[idx];
                    float lap = 0.0f;
                    if (x + 1u < nx) lap += cx * (vsrc[idx + 1u] - v0);
                    if (x > 0u) lap += cx * (vsrc[idx - 1u] - v0);
                    if (y + 1u < ny) lap += cy * (vsrc[idx + nx] - v0);
                    if (y > 0u) lap += cy * (vsrc[idx - nx] - v0);
                    if (nz > 1u) {
                        if (z + 1u < nz) lap += cz * (vsrc[idx + nxy] - v0);
                        if (z > 0u) lap += cz * (vsrc[idx - nxy] - v0);
                    }
                    float ist = st[idx];
                    float f_ext = ist + lap;
                    float eps_a = eps0 + (mu1 * w0) / (mu2 + v0);
                    float fv1 = -k * v0 * (v0 - a) * (v0 - 1.0f) - v0 * w0 + f_ext;
                    float winf1 = -k * v0 * (v0 - a - 1.0f);
                    float vm = v0 + hdt * fv1;
                    float wm = w0 + (winf1 - w0) * (-expm1f(-eps_a * hdt));
                    float eps_b = eps0 + (mu1 * w0) / (mu2 + vm);
                    float fv2 = -k * vm * (vm - a) * (vm - 1.0f) - vm * wm + f_ext;
                    float winf2 = -k * vm * (vm - a - 1.0f);
                    vdst[idx] = v0 + dt * fv2;
                    wdst[idx] = w0 + (winf2 - w0) * (-expm1f(-eps_b * dt));
                }
            } else {
                // Accelerate vDSP row-vectorized stencil + ionic RK2
                uint8_t *ws = (uint8_t *)s->ws_base + t * s->ws_stride;
                float *lap_b = (float *)ws;
                float *tmp_b = lap_b + nx;
                size_t yz_tot = (size_t)ny * nz;
                size_t r0 = (yz_tot * t) / BVS_CPU_THREADS;
                size_t r1 = (yz_tot * (t + 1u)) / BVS_CPU_THREADS;
                float neg2cx = -2.0f * cx;
                for (size_t row = r0; row < r1; row++) {
                    uint32_t z = (uint32_t)(row / ny);
                    uint32_t y = (uint32_t)(row - (size_t)z * ny);
                    const float *vr = vsrc + row * nx;
                    const float *wr = wsrc + row * nx;
                    const float *sr = st + row * nx;
                    float *vo = vdst + row * nx;
                    float *wo = wdst + row * nx;
                    // X interior via vDSP_vsmul + vDSP_vsma
                    vDSP_vsmul(vr, 1, &neg2cx, lap_b, 1, nx);
                    lap_b[0] = -cx * vr[0];
                    lap_b[nx - 1u] = -cx * vr[nx - 1u];
                    vDSP_vsma(vr + 1u, 1, &cx, lap_b, 1, lap_b, 1, nx - 1u);
                    vDSP_vsma(vr, 1, &cx, lap_b + 1u, 1, lap_b + 1u, 1, nx - 1u);
                    if (y + 1u < ny) {
                        vDSP_vsub(vr, 1, vr + nx, 1, tmp_b, 1, nx);
                        vDSP_vsma(tmp_b, 1, &cy, lap_b, 1, lap_b, 1, nx);
                    }
                    if (y > 0u) {
                        vDSP_vsub(vr, 1, vr - nx, 1, tmp_b, 1, nx);
                        vDSP_vsma(tmp_b, 1, &cy, lap_b, 1, lap_b, 1, nx);
                    }
                    if (nz > 1u) {
                        if (z + 1u < nz) {
                            vDSP_vsub(vr, 1, vr + nxy, 1, tmp_b, 1, nx);
                            vDSP_vsma(tmp_b, 1, &cz, lap_b, 1, lap_b, 1, nx);
                        }
                        if (z > 0u) {
                            vDSP_vsub(vr, 1, vr - nxy, 1, tmp_b, 1, nx);
                            vDSP_vsma(tmp_b, 1, &cz, lap_b, 1, lap_b, 1, nx);
                        }
                    }
                    for (uint32_t x = 0u; x < nx; x++) {
                        float v0 = vr[x], w0 = wr[x], lap = lap_b[x], ist = sr[x];
                        float f_ext = ist + lap;
                        float eps_a = eps0 + (mu1 * w0) / (mu2 + v0);
                        float fv1 = -k * v0 * (v0 - a) * (v0 - 1.0f) - v0 * w0 + f_ext;
                        float winf1 = -k * v0 * (v0 - a - 1.0f);
                        float vm = v0 + hdt * fv1;
                        float wm = w0 + (winf1 - w0) * (-expm1f(-eps_a * hdt));
                        float eps_b = eps0 + (mu1 * w0) / (mu2 + vm);
                        float fv2 = -k * vm * (vm - a) * (vm - 1.0f) - vm * wm + f_ext;
                        float winf2 = -k * vm * (vm - a - 1.0f);
                        vo[x] = v0 + dt * fv2;
                        wo[x] = w0 + (winf2 - w0) * (-expm1f(-eps_b * dt));
                    }
                }
            }
        });
        float *tv = vc; vc = vn; vn = tv;
        float *tw = wc; wc = wn; wn = tw;
    }
    memcpy(s->b0.contents, vc, N * sizeof(float));
    memcpy(s->b1.contents, wc, N * sizeof(float));
    return BM_OK;
}

static MPSGraphTensor *bvs_mps_shift_neumann(MPSGraph *g, MPSGraphTensor *t,
                                             NSInteger axis, NSInteger len,
                                             int dir)
{
    if (len <= 1) return t;
    if (dir > 0) {
        MPSGraphTensor *mid = [g sliceTensor:t dimension:axis start:1 length:len - 1 name:nil];
        MPSGraphTensor *edge = [g sliceTensor:t dimension:axis start:len - 1 length:1 name:nil];
        return [g concatTensors:@[mid, edge] dimension:axis name:nil];
    } else {
        MPSGraphTensor *edge = [g sliceTensor:t dimension:axis start:0 length:1 name:nil];
        MPSGraphTensor *mid = [g sliceTensor:t dimension:axis start:0 length:len - 1 name:nil];
        return [g concatTensors:@[edge, mid] dimension:axis name:nil];
    }
}

static int bvs_build_mps_cardiac(bvs_state *s)
{
    const bm_biomed_cardiac_params *p = &s->cardiac_p;
    size_t N = (size_t)p->nx * p->ny * p->nz;
    NSArray<NSNumber *> *sh = @[@(p->nz), @(p->ny), @(p->nx)];
    for (int i = 0; i < 4; i++) {
        s->mtmp[i] = bvs_alloc_shared(N * 4u);
        if (!s->mtmp[i]) return 0;
    }
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *v0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *w0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *st = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"st"];

    #define SC(val) [g constantWithScalar:(val) dataType:MPSDataTypeFloat32]
    #define ADD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define SUB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define MUL(a, b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define DIV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]

    float cx = p->d_par / (p->dx * p->dx);
    float cy = p->d_perp / (p->dy * p->dy);
    float cz = p->nz > 1u ? p->d_perp / (p->dz * p->dz) : 0.0f;
    MPSGraphTensor *vxp = bvs_mps_shift_neumann(g, v0, 2, (NSInteger)p->nx, 1);
    MPSGraphTensor *vxm = bvs_mps_shift_neumann(g, v0, 2, (NSInteger)p->nx, -1);
    MPSGraphTensor *vyp = bvs_mps_shift_neumann(g, v0, 1, (NSInteger)p->ny, 1);
    MPSGraphTensor *vym = bvs_mps_shift_neumann(g, v0, 1, (NSInteger)p->ny, -1);
    MPSGraphTensor *two_v0 = MUL(SC(2.0), v0);
    MPSGraphTensor *lap = ADD(MUL(SC(cx), SUB(ADD(vxp, vxm), two_v0)),
                              MUL(SC(cy), SUB(ADD(vyp, vym), two_v0)));
    if (p->nz > 1u) {
        MPSGraphTensor *vzp = bvs_mps_shift_neumann(g, v0, 0, (NSInteger)p->nz, 1);
        MPSGraphTensor *vzm = bvs_mps_shift_neumann(g, v0, 0, (NSInteger)p->nz, -1);
        lap = ADD(lap, MUL(SC(cz), SUB(ADD(vzp, vzm), two_v0)));
    }
    MPSGraphTensor *src = ADD(st, lap);
    MPSGraphTensor *c_k = SC(p->k_ap), *c_a = SC(p->a_ap), *c_1 = SC(1.0);
    MPSGraphTensor *c_ap1 = SC(p->a_ap + 1.0f), *c_eps = SC(p->eps0);
    MPSGraphTensor *c_mu1 = SC(p->mu1), *c_mu2 = SC(p->mu2);
    MPSGraphTensor *c_zero = SC(0.0);

    MPSGraphTensor *eps_a = ADD(c_eps, DIV(MUL(c_mu1, w0), ADD(c_mu2, v0)));
    MPSGraphTensor *fv1 = ADD(SUB(MUL(MUL(SC(-p->k_ap), v0), MUL(SUB(v0, c_a), SUB(v0, c_1))),
                                  MUL(v0, w0)), src);
    MPSGraphTensor *winf1 = MUL(MUL(SC(-p->k_ap), v0), SUB(v0, c_ap1));
    MPSGraphTensor *vm = ADD(v0, MUL(SC(0.5 * p->dt), fv1));
    MPSGraphTensor *om1 = SUB(c_1, [g exponentWithTensor:MUL(SC(-0.5 * p->dt), eps_a) name:nil]);
    MPSGraphTensor *wm = ADD(w0, MUL(SUB(winf1, w0), om1));
    MPSGraphTensor *eps_b = ADD(c_eps, DIV(MUL(c_mu1, w0), ADD(c_mu2, vm)));
    MPSGraphTensor *fv2 = ADD(SUB(MUL(MUL(SC(-p->k_ap), vm), MUL(SUB(vm, c_a), SUB(vm, c_1))),
                                  MUL(vm, wm)), src);
    MPSGraphTensor *winf2 = MUL(MUL(SC(-p->k_ap), vm), SUB(vm, c_ap1));
    MPSGraphTensor *om2 = SUB(c_1, [g exponentWithTensor:MUL(SC(-p->dt), eps_b) name:nil]);
    MPSGraphTensor *v1 = ADD(v0, MUL(SC(p->dt), fv2));
    MPSGraphTensor *w1 = ADD(w0, MUL(SUB(winf2, w0), om2));
    (void)c_k; (void)c_zero;
    #undef SC
    #undef ADD
    #undef SUB
    #undef MUL
    #undef DIV

    MPSGraphShapedType *ts = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!bvs_bundle_compile(&s->mb0, g, @[v0, w0, st], @[ts, ts, ts], @[v1, w1])) return 0;

    MPSGraphTensorData *td_v0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[3] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_st = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh dataType:MPSDataTypeFloat32];
    bvs_args_build(&s->mb0, @[td_v0, td_w0, td_st], @[td_v1, td_w1], &s->ma0);
    bvs_args_build(&s->mb0, @[td_v1, td_w1, td_st], @[td_v0, td_w0], &s->ma1);
    return 1;
}

static bm_status bvs_base_cardiac_mps(bvs_state *s, bvs_cand c)
{
    const bm_biomed_cardiac_params *p = &s->cardiac_p;
    size_t nb = (size_t)p->nx * p->ny * p->nz * sizeof(float);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
    id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
    [bl0 copyFromBuffer:s->in0 sourceOffset:0u toBuffer:s->mtmp[0] destinationOffset:0u size:nb];
    [bl0 copyFromBuffer:s->in1 sourceOffset:0u toBuffer:s->mtmp[1] destinationOffset:0u size:nb];
    [bl0 endEncoding];
    for (uint32_t st = 0u; st < p->n_steps; st++) {
        bvs_encode_mps(mcb, &s->mb0, (st & 1u) ? &s->ma1 : &s->ma0, c);
    }
    id<MTLBuffer> fv = (p->n_steps & 1u) ? s->mtmp[2] : s->mtmp[0];
    id<MTLBuffer> fw = (p->n_steps & 1u) ? s->mtmp[3] : s->mtmp[1];
    id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
    [bl1 copyFromBuffer:fv sourceOffset:0u toBuffer:s->b0 destinationOffset:0u size:nb];
    [bl1 copyFromBuffer:fw sourceOffset:0u toBuffer:s->b1 destinationOffset:0u size:nb];
    [bl1 endEncoding];
    return bvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 2: gpu.biomed.hemodyn.f32 (1D Arterial Pulse-Wave & Windkessel)
// ===========================================================================

static inline double bvs_minmod_d(double a, double b)
{
    if (a * b <= 0.0) return 0.0;
    return fabs(a) < fabs(b) ? a : b;
}

static inline float bvs_minmod_f(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline double bvs_qin_d(double t, double qm, double qa, double per,
                               double tsys)
{
    double tp = fmod(t, per);
    if (tp < 0.0) tp += per;
    if (tp < tsys) {
        double s = sin((BVS_PI * tp) / tsys);
        return qm + qa * (s * s);
    }
    return qm;
}

static inline double bvs_hemo_fq_d(double a, double q, double a0, double sq_a0,
                                   double b3r)
{
    double sq_a = sqrt(a);
    double dp = ((a - a0) * (a + sq_a * sq_a0 + a0)) / (sq_a + sq_a0);
    return (q * q) / a + b3r * dp;
}

static inline float bvs_hemo_fq_f(float a, float q, float a0, float sq_a0,
                                  float b3r)
{
    float sq_a = sqrtf(a);
    float dp = ((a - a0) * (a + sq_a * sq_a0 + a0)) / (sq_a + sq_a0);
    return (q * q) / a + b3r * dp;
}

static void bvs_hemo_ref_d(const bvs_state *s, float *ao, float *qo, float *po)
{
    const bm_biomed_hemodyn_params *p = &s->hemo_p;
    const uint32_t nv = p->n_vessels, nc = p->n_cells, ns = p->n_steps;
    const float *ves = (const float *)s->in0.contents;
    const float *ain = (const float *)s->in1.contents;
    const float *qin = (const float *)s->in2.contents;
    const double dx = p->dx, dt = p->dt, dtdx = dt / dx;
    const double rho = p->rho, kr = (8.0 * BVS_PI * (double)p->mu) / rho;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t v0 = (uint32_t)(((uint64_t)nv * t) / BVS_CPU_THREADS);
        uint32_t v1 = (uint32_t)(((uint64_t)nv * (t + 1u)) / BVS_CPU_THREADS);
        double *ac = (double *)malloc((size_t)nc * 6u * sizeof(double));
        double *qc = ac + nc, *at = ac + 2u * nc, *qt = ac + 3u * nc;
        double *sa = ac + 4u * nc, *sq = ac + 5u * nc;
        for (uint32_t v = v0; v < v1; v++) {
            const float *vp = ves + (size_t)v * 8u;
            double a0 = vp[0], beta = vp[1], r1 = vp[2], r2 = vp[3];
            double cw = vp[4], pout = vp[5], qm = vp[6], qa = vp[7];
            double sq_a0 = sqrt(a0), b2r = beta / (2.0 * rho), b3r = beta / (3.0 * rho);
            double pw = pout;
            for (uint32_t i = 0u; i < nc; i++) {
                ac[i] = ain[(size_t)v * nc + i];
                qc[i] = qin[(size_t)v * nc + i];
            }
            for (uint32_t step = 0u; step < ns; step++) {
                double qbc = bvs_qin_d((double)step * dt, qm, qa, p->period, p->t_sys);
                double pw_stg = pw;
                for (int stg = 0; stg < 2; stg++) {
                    const double *a_s = stg == 0 ? ac : at;
                    const double *q_s = stg == 0 ? qc : qt;
                    double *a_d = stg == 0 ? at : ac;
                    double *q_d = stg == 0 ? qt : qc;
                    double pwc = stg == 0 ? pw : pw_stg;
                    // Inflow BC
                    double w2 = q_s[0] / a_s[0] - 4.0 * sqrt(b2r * sqrt(a_s[0]));
                    double a_in = a_s[0];
                    for (int it = 0; it < 6; it++) {
                        double c = sqrt(b2r * sqrt(a_in));
                        double f = a_in * (w2 + 4.0 * c) - qbc;
                        double df = w2 + 5.0 * c;
                        double step_a = f / df;
                        a_in -= step_a;
                        if (a_in < 0.05 * a0) a_in = 0.05 * a0;
                        if (fabs(step_a) <= 1e-12 * a_in) break;
                    }
                    // Windkessel outflow BC
                    double w1 = q_s[nc - 1u] / a_s[nc - 1u] +
                                4.0 * sqrt(b2r * sqrt(a_s[nc - 1u]));
                    double a_ot = a_s[nc - 1u];
                    for (int it = 0; it < 6; it++) {
                        double sqa = sqrt(a_ot), c = sqrt(b2r * sqa);
                        double u = w1 - 4.0 * c;
                        double pr = p->p_ext + beta * ((a_ot - a0) / (sqa + sq_a0));
                        double f = pr - pwc - r1 * a_ot * u;
                        double df = (0.5 * beta) / sqa + r1 * (c - u);
                        double step_a = f / df;
                        a_ot -= step_a;
                        if (a_ot < 0.05 * a0) a_ot = 0.05 * a0;
                        if (fabs(step_a) <= 1e-12 * a_ot) break;
                    }
                    double q_ot = a_ot * (w1 - 4.0 * sqrt(b2r * sqrt(a_ot)));
                    for (uint32_t i = 0u; i < nc; i++) {
                        double am = i == 0u ? a_in : a_s[i - 1u];
                        double ap = i + 1u == nc ? a_ot : a_s[i + 1u];
                        double qm_i = i == 0u ? qbc : q_s[i - 1u];
                        double qp_i = i + 1u == nc ? q_ot : q_s[i + 1u];
                        sa[i] = bvs_minmod_d(a_s[i] - am, ap - a_s[i]);
                        sq[i] = bvs_minmod_d(q_s[i] - qm_i, qp_i - q_s[i]);
                    }
                    double fal = qbc;
                    double fql = bvs_hemo_fq_d(a_in, qbc, a0, sq_a0, b3r);
                    for (uint32_t i = 0u; i < nc; i++) {
                        double far, fqr;
                        if (i + 1u < nc) {
                            double al = a_s[i] + 0.5 * sa[i], ql = q_s[i] + 0.5 * sq[i];
                            double ar = a_s[i + 1u] - 0.5 * sa[i + 1u], qr = q_s[i + 1u] - 0.5 * sq[i + 1u];
                            double sl = fabs(ql / al) + sqrt(b2r * sqrt(al));
                            double sr = fabs(qr / ar) + sqrt(b2r * sqrt(ar));
                            double sm = sl > sr ? sl : sr;
                            far = 0.5 * (ql + qr) - 0.5 * sm * (ar - al);
                            fqr = 0.5 * (bvs_hemo_fq_d(al, ql, a0, sq_a0, b3r) +
                                         bvs_hemo_fq_d(ar, qr, a0, sq_a0, b3r)) -
                                  0.5 * sm * (qr - ql);
                        } else {
                            far = q_ot;
                            fqr = bvs_hemo_fq_d(a_ot, q_ot, a0, sq_a0, b3r);
                        }
                        double da = -dtdx * (far - fal);
                        double dq_v = -dtdx * (fqr - fql) - dt * kr * (q_s[i] / a_s[i]);
                        if (stg == 0) {
                            a_d[i] = a_s[i] + da;
                            q_d[i] = q_s[i] + dq_v;
                        } else {
                            a_d[i] = 0.5 * (ac[i] + a_s[i] + da);
                            q_d[i] = 0.5 * (qc[i] + q_s[i] + dq_v);
                        }
                        fal = far; fql = fqr;
                    }
                    double dpw = dt * (q_ot - (pwc - pout) / r2) / cw;
                    if (stg == 0) pw_stg = pw + dpw;
                    else pw = 0.5 * (pw + pw_stg + dpw);
                }
            }
            for (uint32_t i = 0u; i < nc; i++) {
                size_t ix = (size_t)v * nc + i;
                ao[ix] = (float)ac[i];
                qo[ix] = (float)qc[i];
                po[ix] = (float)(p->p_ext + beta * ((ac[i] - a0) / (sqrt(ac[i]) + sq_a0)));
            }
        }
        free(ac);
    });
}

static bm_status bvs_base_hemo_gcd(bvs_state *s, int use_vforce)
{
    const bm_biomed_hemodyn_params *p = &s->hemo_p;
    const uint32_t nv = p->n_vessels, nc = p->n_cells, ns = p->n_steps;
    const float *ves = (const float *)s->in0.contents;
    const float *ain = (const float *)s->in1.contents;
    const float *qin = (const float *)s->in2.contents;
    float *ao = (float *)s->b0.contents;
    float *qo = (float *)s->b1.contents;
    float *po = (float *)s->b2.contents;
    const float dx = p->dx, dt = p->dt, dtdx = dt / dx;
    const float rho = p->rho, kr = (float)((8.0 * BVS_PI * (double)p->mu) / (double)rho);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t v0 = (uint32_t)(((uint64_t)nv * t) / BVS_CPU_THREADS);
        uint32_t v1 = (uint32_t)(((uint64_t)nv * (t + 1u)) / BVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        float *ac = ws, *qc = ws + nc, *at = ws + 2u * nc, *qt = ws + 3u * nc;
        float *sa = ws + 4u * nc, *sq = ws + 5u * nc;
        float *al_b = ws + 6u * nc, *ar_b = ws + 7u * nc;
        float *sql_b = ws + 8u * nc, *sqr_b = ws + 9u * nc;
        int n_int = (int)(nc > 1u ? nc - 1u : 1u);
        for (uint32_t v = v0; v < v1; v++) {
            const float *vp = ves + (size_t)v * 8u;
            float a0 = vp[0], beta = vp[1], r1 = vp[2], r2 = vp[3];
            float cw = vp[4], pout = vp[5], qm = vp[6], qa = vp[7];
            float sq_a0 = sqrtf(a0), b2r = beta / (2.0f * rho), b3r = beta / (3.0f * rho);
            float pw = pout;
            memcpy(ac, ain + (size_t)v * nc, nc * sizeof(float));
            memcpy(qc, qin + (size_t)v * nc, nc * sizeof(float));
            for (uint32_t step = 0u; step < ns; step++) {
                float qbc = (float)bvs_qin_d((double)step * (double)dt, qm, qa, p->period, p->t_sys);
                float pw_stg = pw;
                for (int stg = 0; stg < 2; stg++) {
                    const float *a_s = stg == 0 ? ac : at;
                    const float *q_s = stg == 0 ? qc : qt;
                    float *a_d = stg == 0 ? at : ac;
                    float *q_d = stg == 0 ? qt : qc;
                    float pwc = stg == 0 ? pw : pw_stg;
                    float w2 = q_s[0] / a_s[0] - 4.0f * sqrtf(b2r * sqrtf(a_s[0]));
                    float a_in = a_s[0];
                    for (int it = 0; it < 6; it++) {
                        float c = sqrtf(b2r * sqrtf(a_in));
                        float f = a_in * (w2 + 4.0f * c) - qbc;
                        float df = w2 + 5.0f * c;
                        a_in -= f / df;
                        if (a_in < 0.05f * a0) a_in = 0.05f * a0;
                    }
                    float w1 = q_s[nc - 1u] / a_s[nc - 1u] +
                               4.0f * sqrtf(b2r * sqrtf(a_s[nc - 1u]));
                    float a_ot = a_s[nc - 1u];
                    for (int it = 0; it < 6; it++) {
                        float sqa = sqrtf(a_ot), c = sqrtf(b2r * sqa);
                        float u = w1 - 4.0f * c;
                        float pr = p->p_ext + beta * ((a_ot - a0) / (sqa + sq_a0));
                        float f = pr - pwc - r1 * a_ot * u;
                        float df = (0.5f * beta) / sqa + r1 * (c - u);
                        a_ot -= f / df;
                        if (a_ot < 0.05f * a0) a_ot = 0.05f * a0;
                    }
                    float q_ot = a_ot * (w1 - 4.0f * sqrtf(b2r * sqrtf(a_ot)));
                    for (uint32_t i = 0u; i < nc; i++) {
                        float am = i == 0u ? a_in : a_s[i - 1u];
                        float ap = i + 1u == nc ? a_ot : a_s[i + 1u];
                        float qm_i = i == 0u ? qbc : q_s[i - 1u];
                        float qp_i = i + 1u == nc ? q_ot : q_s[i + 1u];
                        sa[i] = bvs_minmod_f(a_s[i] - am, ap - a_s[i]);
                        sq[i] = bvs_minmod_f(q_s[i] - qm_i, qp_i - q_s[i]);
                    }
                    if (use_vforce) {
                        for (uint32_t i = 0u; i + 1u < nc; i++) {
                            al_b[i] = a_s[i] + 0.5f * sa[i];
                            ar_b[i] = a_s[i + 1u] - 0.5f * sa[i + 1u];
                        }
                        vvsqrtf(sql_b, al_b, &n_int);
                        vvsqrtf(sqr_b, ar_b, &n_int);
                    }
                    float fal = qbc;
                    float fql = bvs_hemo_fq_f(a_in, qbc, a0, sq_a0, b3r);
                    for (uint32_t i = 0u; i < nc; i++) {
                        float far, fqr;
                        if (i + 1u < nc) {
                            float al = use_vforce ? al_b[i] : (a_s[i] + 0.5f * sa[i]);
                            float ar = use_vforce ? ar_b[i] : (a_s[i + 1u] - 0.5f * sa[i + 1u]);
                            float ql = q_s[i] + 0.5f * sq[i], qr = q_s[i + 1u] - 0.5f * sq[i + 1u];
                            float sqal = use_vforce ? sql_b[i] : sqrtf(al);
                            float sqar = use_vforce ? sqr_b[i] : sqrtf(ar);
                            float sl = fabsf(ql / al) + sqrtf(b2r * sqal);
                            float sr = fabsf(qr / ar) + sqrtf(b2r * sqar);
                            float sm = sl > sr ? sl : sr;
                            float fql_i = (ql * ql) / al + b3r * (((al - a0) * (al + sqal * sq_a0 + a0)) / (sqal + sq_a0));
                            float fqr_i = (qr * qr) / ar + b3r * (((ar - a0) * (ar + sqar * sq_a0 + a0)) / (sqar + sq_a0));
                            far = 0.5f * (ql + qr) - 0.5f * sm * (ar - al);
                            fqr = 0.5f * (fql_i + fqr_i) - 0.5f * sm * (qr - ql);
                        } else {
                            far = q_ot;
                            fqr = bvs_hemo_fq_f(a_ot, q_ot, a0, sq_a0, b3r);
                        }
                        float da = -dtdx * (far - fal);
                        float dq_v = -dtdx * (fqr - fql) - dt * kr * (q_s[i] / a_s[i]);
                        if (stg == 0) {
                            a_d[i] = a_s[i] + da;
                            q_d[i] = q_s[i] + dq_v;
                        } else {
                            a_d[i] = 0.5f * (ac[i] + a_s[i] + da);
                            q_d[i] = 0.5f * (qc[i] + q_s[i] + dq_v);
                        }
                        fal = far; fql = fqr;
                    }
                    float dpw = dt * (q_ot - (pwc - pout) / r2) / cw;
                    if (stg == 0) pw_stg = pw + dpw;
                    else pw = 0.5f * (pw + pw_stg + dpw);
                }
            }
            size_t base = (size_t)v * nc;
            memcpy(ao + base, ac, nc * sizeof(float));
            memcpy(qo + base, qc, nc * sizeof(float));
            if (use_vforce) {
                int nci = (int)nc;
                vvsqrtf(sql_b, ac, &nci);
                for (uint32_t i = 0u; i < nc; i++) {
                    po[base + i] = p->p_ext + beta * ((ac[i] - a0) / (sql_b[i] + sq_a0));
                }
            } else {
                for (uint32_t i = 0u; i < nc; i++) {
                    po[base + i] = p->p_ext + beta * ((ac[i] - a0) / (sqrtf(ac[i]) + sq_a0));
                }
            }
        }
    });
    return BM_OK;
}

static MPSGraphTensor *bvs_mps_minmod(MPSGraph *g, MPSGraphTensor *a,
                                      MPSGraphTensor *b)
{
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ab = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
    MPSGraphTensor *pos = [g greaterThanWithPrimaryTensor:ab secondaryTensor:zero name:nil];
    MPSGraphTensor *aa = [g absoluteWithTensor:a name:nil];
    MPSGraphTensor *bb = [g absoluteWithTensor:b name:nil];
    MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:aa secondaryTensor:bb name:nil];
    MPSGraphTensor *pick = [g selectWithPredicateTensor:lt truePredicateTensor:a falsePredicateTensor:b name:nil];
    return [g selectWithPredicateTensor:pos truePredicateTensor:pick falsePredicateTensor:zero name:nil];
}

static MPSGraphTensor *bvs_mps_hemo_fq(MPSGraph *g, MPSGraphTensor *a,
                                       MPSGraphTensor *q, MPSGraphTensor *a0,
                                       MPSGraphTensor *sqa0, MPSGraphTensor *b3r)
{
    MPSGraphTensor *sqa = [g squareRootWithTensor:a name:nil];
    MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:a secondaryTensor:a0 name:nil];
    MPSGraphTensor *mid = [g additionWithPrimaryTensor:a
                                       secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sqa secondaryTensor:sqa0 name:nil]
                                                                    secondaryTensor:a0 name:nil] name:nil];
    MPSGraphTensor *den = [g additionWithPrimaryTensor:sqa secondaryTensor:sqa0 name:nil];
    MPSGraphTensor *dp = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:diff secondaryTensor:mid name:nil] secondaryTensor:den name:nil];
    MPSGraphTensor *qq = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q secondaryTensor:q name:nil] secondaryTensor:a name:nil];
    return [g additionWithPrimaryTensor:qq secondaryTensor:[g multiplicationWithPrimaryTensor:b3r secondaryTensor:dp name:nil] name:nil];
}

static void bvs_mps_hemo_stage(MPSGraph *g, MPSGraphTensor *ac, MPSGraphTensor *qc,
                               MPSGraphTensor *pwc, MPSGraphTensor *qbc,
                               MPSGraphTensor *a0, MPSGraphTensor *sqa0,
                               MPSGraphTensor *beta, MPSGraphTensor *r1,
                               MPSGraphTensor *r2, MPSGraphTensor *cw,
                               MPSGraphTensor *pout, MPSGraphTensor *b2r,
                               MPSGraphTensor *b3r, const bm_biomed_hemodyn_params *p,
                               MPSGraphTensor **da_out, MPSGraphTensor **dq_out,
                               MPSGraphTensor **dpw_out)
{
    #define SC(val) [g constantWithScalar:(val) dataType:MPSDataTypeFloat32]
    #define ADD(x, y) [g additionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define SUB(x, y) [g subtractionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define MUL(x, y) [g multiplicationWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define DIV(x, y) [g divisionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define SQRT(x) [g squareRootWithTensor:(x) name:nil]

    NSInteger nc = (NSInteger)p->n_cells;
    MPSGraphTensor *a_l0 = [g sliceTensor:ac dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *q_l0 = [g sliceTensor:qc dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *a_r0 = [g sliceTensor:ac dimension:1 start:nc - 1 length:1 name:nil];
    MPSGraphTensor *q_r0 = [g sliceTensor:qc dimension:1 start:nc - 1 length:1 name:nil];

    // Inflow Newton (6 iters)
    MPSGraphTensor *w2 = SUB(DIV(q_l0, a_l0), MUL(SC(4.0), SQRT(MUL(b2r, SQRT(a_l0)))));
    MPSGraphTensor *a_in = a_l0;
    MPSGraphTensor *a_min = MUL(SC(0.05), a0);
    for (int it = 0; it < 6; it++) {
        MPSGraphTensor *c = SQRT(MUL(b2r, SQRT(a_in)));
        MPSGraphTensor *f = SUB(MUL(a_in, ADD(w2, MUL(SC(4.0), c))), qbc);
        MPSGraphTensor *df = ADD(w2, MUL(SC(5.0), c));
        a_in = [g maximumWithPrimaryTensor:SUB(a_in, DIV(f, df)) secondaryTensor:a_min name:nil];
    }

    // Windkessel Newton (6 iters)
    MPSGraphTensor *w1 = ADD(DIV(q_r0, a_r0), MUL(SC(4.0), SQRT(MUL(b2r, SQRT(a_r0)))));
    MPSGraphTensor *a_ot = a_r0;
    for (int it = 0; it < 6; it++) {
        MPSGraphTensor *sqa = SQRT(a_ot);
        MPSGraphTensor *c = SQRT(MUL(b2r, sqa));
        MPSGraphTensor *u = SUB(w1, MUL(SC(4.0), c));
        MPSGraphTensor *pr = ADD(SC(p->p_ext), MUL(beta, DIV(SUB(a_ot, a0), ADD(sqa, sqa0))));
        MPSGraphTensor *f = SUB(SUB(pr, pwc), MUL(r1, MUL(a_ot, u)));
        MPSGraphTensor *df = ADD(DIV(MUL(SC(0.5), beta), sqa), MUL(r1, SUB(c, u)));
        a_ot = [g maximumWithPrimaryTensor:SUB(a_ot, DIV(f, df)) secondaryTensor:a_min name:nil];
    }
    MPSGraphTensor *q_ot = MUL(a_ot, SUB(w1, MUL(SC(4.0), SQRT(MUL(b2r, SQRT(a_ot))))));

    // Padded A, Q with boundary states -> minmod slopes
    MPSGraphTensor *a_pad = [g concatTensors:@[a_in, ac, a_ot] dimension:1 name:nil];
    MPSGraphTensor *q_pad = [g concatTensors:@[qbc, qc, q_ot] dimension:1 name:nil];
    MPSGraphTensor *am = [g sliceTensor:a_pad dimension:1 start:0 length:nc name:nil];
    MPSGraphTensor *ap = [g sliceTensor:a_pad dimension:1 start:2 length:nc name:nil];
    MPSGraphTensor *qm_t = [g sliceTensor:q_pad dimension:1 start:0 length:nc name:nil];
    MPSGraphTensor *qp_t = [g sliceTensor:q_pad dimension:1 start:2 length:nc name:nil];
    MPSGraphTensor *sa = bvs_mps_minmod(g, SUB(ac, am), SUB(ap, ac));
    MPSGraphTensor *sq = bvs_mps_minmod(g, SUB(qc, qm_t), SUB(qp_t, qc));

    // Interior interface states [V, nc-1]
    MPSGraphTensor *al = ADD([g sliceTensor:ac dimension:1 start:0 length:nc - 1 name:nil],
                             MUL(SC(0.5), [g sliceTensor:sa dimension:1 start:0 length:nc - 1 name:nil]));
    MPSGraphTensor *ql = ADD([g sliceTensor:qc dimension:1 start:0 length:nc - 1 name:nil],
                             MUL(SC(0.5), [g sliceTensor:sq dimension:1 start:0 length:nc - 1 name:nil]));
    MPSGraphTensor *ar = SUB([g sliceTensor:ac dimension:1 start:1 length:nc - 1 name:nil],
                             MUL(SC(0.5), [g sliceTensor:sa dimension:1 start:1 length:nc - 1 name:nil]));
    MPSGraphTensor *qr = SUB([g sliceTensor:qc dimension:1 start:1 length:nc - 1 name:nil],
                             MUL(SC(0.5), [g sliceTensor:sq dimension:1 start:1 length:nc - 1 name:nil]));
    MPSGraphTensor *sl = ADD([g absoluteWithTensor:DIV(ql, al) name:nil], SQRT(MUL(b2r, SQRT(al))));
    MPSGraphTensor *sr = ADD([g absoluteWithTensor:DIV(qr, ar) name:nil], SQRT(MUL(b2r, SQRT(ar))));
    MPSGraphTensor *sm = [g maximumWithPrimaryTensor:sl secondaryTensor:sr name:nil];
    MPSGraphTensor *fa_int = SUB(MUL(SC(0.5), ADD(ql, qr)), MUL(MUL(SC(0.5), sm), SUB(ar, al)));
    MPSGraphTensor *fql_i = bvs_mps_hemo_fq(g, al, ql, a0, sqa0, b3r);
    MPSGraphTensor *fqr_i = bvs_mps_hemo_fq(g, ar, qr, a0, sqa0, b3r);
    MPSGraphTensor *fq_int = SUB(MUL(SC(0.5), ADD(fql_i, fqr_i)), MUL(MUL(SC(0.5), sm), SUB(qr, ql)));

    MPSGraphTensor *fq_in = bvs_mps_hemo_fq(g, a_in, qbc, a0, sqa0, b3r);
    MPSGraphTensor *fq_ot = bvs_mps_hemo_fq(g, a_ot, q_ot, a0, sqa0, b3r);
    MPSGraphTensor *fa_all = [g concatTensors:@[qbc, fa_int, q_ot] dimension:1 name:nil];
    MPSGraphTensor *fq_all = [g concatTensors:@[fq_in, fq_int, fq_ot] dimension:1 name:nil];

    MPSGraphTensor *fal = [g sliceTensor:fa_all dimension:1 start:0 length:nc name:nil];
    MPSGraphTensor *far = [g sliceTensor:fa_all dimension:1 start:1 length:nc name:nil];
    MPSGraphTensor *fql = [g sliceTensor:fq_all dimension:1 start:0 length:nc name:nil];
    MPSGraphTensor *fqr = [g sliceTensor:fq_all dimension:1 start:1 length:nc name:nil];

    float dtdx = p->dt / p->dx;
    float kr = (float)((8.0 * BVS_PI * (double)p->mu) / (double)p->rho);
    *da_out = MUL(SC(-dtdx), SUB(far, fal));
    *dq_out = SUB(MUL(SC(-dtdx), SUB(fqr, fql)), MUL(SC(p->dt * kr), DIV(qc, ac)));
    *dpw_out = DIV(MUL(SC(p->dt), SUB(q_ot, DIV(SUB(pwc, pout), r2))), cw);

    #undef SC
    #undef ADD
    #undef SUB
    #undef MUL
    #undef DIV
    #undef SQRT
}

static int bvs_build_mps_hemo(bvs_state *s)
{
    const bm_biomed_hemodyn_params *p = &s->hemo_p;
    if (p->n_steps > BVS_HEMO_MAX_MPS_STEPS) return 0;
    const uint32_t nv = p->n_vessels, nc = p->n_cells, ns = p->n_steps;
    NSArray<NSNumber *> *sh_vc = @[@(nv), @(nc)];
    NSArray<NSNumber *> *sh_v8 = @[@(nv), @(8)];
    NSArray<NSNumber *> *sh_v1 = @[@(nv), @(1)];
    for (int i = 0; i < 4; i++) {
        s->mtmp[i] = bvs_alloc_shared((size_t)nv * nc * 4u);
        if (!s->mtmp[i]) return 0;
    }
    s->mtmp[4] = bvs_alloc_shared((size_t)nv * 4u); // pw0
    s->mtmp[5] = bvs_alloc_shared((size_t)nv * 4u); // pw1
    s->mtmp[6] = bvs_alloc_shared((size_t)nv * 4u); // pw_init
    if (!s->mtmp[4] || !s->mtmp[5] || !s->mtmp[6]) return 0;
    const float *ves = (const float *)s->in0.contents;
    float *pwi = (float *)s->mtmp[6].contents;
    for (uint32_t v = 0u; v < nv; v++) pwi[v] = ves[(size_t)v * 8u + 5u];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *p_ves = [g placeholderWithShape:sh_v8 dataType:MPSDataTypeFloat32 name:@"ves"];
    MPSGraphTensor *p_a = [g placeholderWithShape:sh_vc dataType:MPSDataTypeFloat32 name:@"a"];
    MPSGraphTensor *p_q = [g placeholderWithShape:sh_vc dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *p_pw = [g placeholderWithShape:sh_v1 dataType:MPSDataTypeFloat32 name:@"pw"];
    MPSGraphTensor *p_s2 = [g placeholderWithShape:@[@(1), @(1)] dataType:MPSDataTypeFloat32 name:@"s2"];

    MPSGraphTensor *a0 = [g sliceTensor:p_ves dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *beta = [g sliceTensor:p_ves dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *r1 = [g sliceTensor:p_ves dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *r2 = [g sliceTensor:p_ves dimension:1 start:3 length:1 name:nil];
    MPSGraphTensor *cw = [g sliceTensor:p_ves dimension:1 start:4 length:1 name:nil];
    MPSGraphTensor *pout = [g sliceTensor:p_ves dimension:1 start:5 length:1 name:nil];
    MPSGraphTensor *qm = [g sliceTensor:p_ves dimension:1 start:6 length:1 name:nil];
    MPSGraphTensor *qa = [g sliceTensor:p_ves dimension:1 start:7 length:1 name:nil];
    MPSGraphTensor *sqa0 = [g squareRootWithTensor:a0 name:nil];
    MPSGraphTensor *b2r = [g divisionWithPrimaryTensor:beta secondaryTensor:[g constantWithScalar:2.0 * p->rho dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *b3r = [g divisionWithPrimaryTensor:beta secondaryTensor:[g constantWithScalar:3.0 * p->rho dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *qbc = [g additionWithPrimaryTensor:qm secondaryTensor:[g multiplicationWithPrimaryTensor:qa secondaryTensor:p_s2 name:nil] name:nil];

    MPSGraphTensor *da0 = nil, *dq0 = nil, *dpw0 = nil;
    bvs_mps_hemo_stage(g, p_a, p_q, p_pw, qbc, a0, sqa0, beta, r1, r2, cw, pout, b2r, b3r, p, &da0, &dq0, &dpw0);
    MPSGraphTensor *a1 = [g additionWithPrimaryTensor:p_a secondaryTensor:da0 name:nil];
    MPSGraphTensor *q1 = [g additionWithPrimaryTensor:p_q secondaryTensor:dq0 name:nil];
    MPSGraphTensor *pw1 = [g additionWithPrimaryTensor:p_pw secondaryTensor:dpw0 name:nil];

    MPSGraphTensor *da1 = nil, *dq1 = nil, *dpw1 = nil;
    bvs_mps_hemo_stage(g, a1, q1, pw1, qbc, a0, sqa0, beta, r1, r2, cw, pout, b2r, b3r, p, &da1, &dq1, &dpw1);
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *an = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:p_a secondaryTensor:[g additionWithPrimaryTensor:a1 secondaryTensor:da1 name:nil] name:nil] name:nil];
    MPSGraphTensor *qn = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:p_q secondaryTensor:[g additionWithPrimaryTensor:q1 secondaryTensor:dq1 name:nil] name:nil] name:nil];
    MPSGraphTensor *pwn = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:p_pw secondaryTensor:[g additionWithPrimaryTensor:pw1 secondaryTensor:dpw1 name:nil] name:nil] name:nil];
    MPSGraphTensor *sqan = [g squareRootWithTensor:an name:nil];
    MPSGraphTensor *prn = [g additionWithPrimaryTensor:[g constantWithScalar:p->p_ext dataType:MPSDataTypeFloat32]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:beta
                                                                          secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:an secondaryTensor:a0 name:nil]
                                                                                                       secondaryTensor:[g additionWithPrimaryTensor:sqan secondaryTensor:sqa0 name:nil] name:nil] name:nil] name:nil];

    MPSGraphShapedType *t_v8 = [[MPSGraphShapedType alloc] initWithShape:sh_v8 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *t_vc = [[MPSGraphShapedType alloc] initWithShape:sh_vc dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *t_v1 = [[MPSGraphShapedType alloc] initWithShape:sh_v1 dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *t_11 = [[MPSGraphShapedType alloc] initWithShape:@[@(1), @(1)] dataType:MPSDataTypeFloat32];
    if (!bvs_bundle_compile(&s->mb0, g, @[p_ves, p_a, p_q, p_pw, p_s2],
                            @[t_v8, t_vc, t_vc, t_v1, t_11], @[an, qn, pwn, prn])) {
        return 0;
    }

    s->hemo_ma = (bvs_mps_args *)calloc(ns, sizeof(bvs_mps_args));
    if (!s->hemo_ma) return 0;
    s->hemo_ma_n = ns;

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_bvs_dev];
    MPSGraphTensorData *td_ves = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_v8 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh_vc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh_vc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh_vc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[3] shape:sh_vc dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pw0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[4] shape:sh_v1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pw1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[5] shape:sh_v1 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pr = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh_vc dataType:MPSDataTypeFloat32];

    for (uint32_t step = 0u; step < ns; step++) {
        double tp = fmod((double)step * (double)p->dt, (double)p->period);
        if (tp < 0.0) tp += (double)p->period;
        float s2v = 0.0f;
        if (tp < (double)p->t_sys) {
            double sn = sin((BVS_PI * tp) / (double)p->t_sys);
            s2v = (float)(sn * sn);
        }
        MPSGraphTensorData *td_s2 = [[MPSGraphTensorData alloc] initWithDevice:mdev
                                                                          data:[NSData dataWithBytes:&s2v length:4u]
                                                                         shape:@[@(1), @(1)]
                                                                      dataType:MPSDataTypeFloat32];
        if ((step & 1u) == 0u) {
            bvs_args_build(&s->mb0, @[td_ves, td_a0, td_q0, td_pw0, td_s2],
                           @[td_a1, td_q1, td_pw1, td_pr], &s->hemo_ma[step]);
        } else {
            bvs_args_build(&s->mb0, @[td_ves, td_a1, td_q1, td_pw1, td_s2],
                           @[td_a0, td_q0, td_pw0, td_pr], &s->hemo_ma[step]);
        }
    }
    return 1;
}

static bm_status bvs_base_hemo_mps(bvs_state *s, bvs_cand c)
{
    const bm_biomed_hemodyn_params *p = &s->hemo_p;
    size_t nvc = (size_t)p->n_vessels * p->n_cells * sizeof(float);
    size_t nv = (size_t)p->n_vessels * sizeof(float);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
    id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
    [bl0 copyFromBuffer:s->in1 sourceOffset:0u toBuffer:s->mtmp[0] destinationOffset:0u size:nvc];
    [bl0 copyFromBuffer:s->in2 sourceOffset:0u toBuffer:s->mtmp[1] destinationOffset:0u size:nvc];
    [bl0 copyFromBuffer:s->mtmp[6] sourceOffset:0u toBuffer:s->mtmp[4] destinationOffset:0u size:nv];
    [bl0 endEncoding];
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        bvs_encode_mps(mcb, &s->mb0, &s->hemo_ma[step], c);
    }
    id<MTLBuffer> fa = (p->n_steps & 1u) ? s->mtmp[2] : s->mtmp[0];
    id<MTLBuffer> fq = (p->n_steps & 1u) ? s->mtmp[3] : s->mtmp[1];
    id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
    [bl1 copyFromBuffer:fa sourceOffset:0u toBuffer:s->b0 destinationOffset:0u size:nvc];
    [bl1 copyFromBuffer:fq sourceOffset:0u toBuffer:s->b1 destinationOffset:0u size:nvc];
    [bl1 endEncoding];
    return bvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 3: biomed.hetero.hgo.f32 (3D Compressible HGO Stress & 6x6 Tangent)
// ===========================================================================

static const uint32_t k_bvs_vi[6] = {0u, 1u, 2u, 0u, 0u, 1u};
static const uint32_t k_bvs_vj[6] = {0u, 1u, 2u, 1u, 2u, 2u};

static void bvs_hgo_one_d(const float *fp, const bm_biomed_hgo_params *p,
                          float *psi_o, float *cau_o, float *tan_o)
{
    double f[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) f[r][c] = (double)fp[r * 3 + c];
    }
    double adj[3][3];
    adj[0][0] = f[1][1] * f[2][2] - f[1][2] * f[2][1];
    adj[0][1] = f[0][2] * f[2][1] - f[0][1] * f[2][2];
    adj[0][2] = f[0][1] * f[1][2] - f[0][2] * f[1][1];
    adj[1][0] = f[1][2] * f[2][0] - f[1][0] * f[2][2];
    adj[1][1] = f[0][0] * f[2][2] - f[0][2] * f[2][0];
    adj[1][2] = f[0][2] * f[1][0] - f[0][0] * f[1][2];
    adj[2][0] = f[1][0] * f[2][1] - f[1][1] * f[2][0];
    adj[2][1] = f[0][1] * f[2][0] - f[0][0] * f[2][1];
    adj[2][2] = f[0][0] * f[1][1] - f[0][1] * f[1][0];
    double J = f[0][0] * adj[0][0] + f[0][1] * adj[1][0] + f[0][2] * adj[2][0];

    double fi[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) fi[r][c] = adj[r][c] / J;
    }
    double cc[3][3], ci[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            cc[i][j] = f[0][i] * f[0][j] + f[1][i] * f[1][j] + f[2][i] * f[2][j];
            ci[i][j] = fi[i][0] * fi[j][0] + fi[i][1] * fi[j][1] + fi[i][2] * fi[j][2];
        }
    }
    double j_m23 = pow(J, -2.0 / 3.0);
    double i1 = cc[0][0] + cc[1][1] + cc[2][2];
    double i1b = j_m23 * i1;

    double a4[3] = {p->a04[0], p->a04[1], p->a04[2]};
    double a6[3] = {p->a06[0], p->a06[1], p->a06[2]};
    double n4 = sqrt(a4[0] * a4[0] + a4[1] * a4[1] + a4[2] * a4[2]);
    double n6 = sqrt(a6[0] * a6[0] + a6[1] * a6[1] + a6[2] * a6[2]);
    for (int k = 0; k < 3; k++) { a4[k] /= n4; a6[k] /= n6; }

    double m4[3][3], m6[3][3], h4[3][3], h6[3][3];
    double i4 = 0.0, i6 = 0.0;
    const double kap = p->dispersion, om3k = 1.0 - 3.0 * kap;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            m4[i][j] = a4[i] * a4[j];
            m6[i][j] = a6[i] * a6[j];
            i4 += cc[i][j] * m4[i][j];
            i6 += cc[i][j] * m6[i][j];
            double id = (i == j) ? 1.0 : 0.0;
            h4[i][j] = kap * id + om3k * m4[i][j];
            h6[i][j] = kap * id + om3k * m6[i][j];
        }
    }
    double e4 = kap * i1 + om3k * i4 - 1.0;
    double e6 = kap * i1 + om3k * i6 - 1.0;
    double ep4 = e4 > 0.0 ? e4 : 0.0;
    double ep6 = e6 > 0.0 ? e6 : 0.0;

    const double mu = p->mu, kb = p->kappa_bulk, k1 = p->k1, k2 = p->k2;
    double psi = 0.5 * mu * (i1b - 3.0) + 0.5 * kb * (J - 1.0) * (J - 1.0);
    double w4 = 0.0, d4 = 0.0, w6 = 0.0, d6 = 0.0;
    if (ep4 > 0.0) {
        double arg = k2 * ep4 * ep4;
        double ex = exp(arg);
        psi += (0.5 * k1 / k2) * expm1(arg);
        w4 = 2.0 * k1 * ep4 * ex;
        d4 = 4.0 * k1 * (1.0 + 2.0 * arg) * ex;
    }
    if (ep6 > 0.0) {
        double arg = k2 * ep6 * ep6;
        double ex = exp(arg);
        psi += (0.5 * k1 / k2) * expm1(arg);
        w6 = 2.0 * k1 * ep6 * ex;
        d6 = 4.0 * k1 * (1.0 + 2.0 * arg) * ex;
    }
    *psi_o = (float)psi;

    double spk[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double id = (i == j) ? 1.0 : 0.0;
            spk[i][j] = mu * j_m23 * (id - (i1 / 3.0) * ci[i][j]) +
                        kb * J * (J - 1.0) * ci[i][j] +
                        w4 * h4[i][j] + w6 * h6[i][j];
        }
    }
    double fs[3][3], sig[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            fs[i][j] = f[i][0] * spk[0][j] + f[i][1] * spk[1][j] + f[i][2] * spk[2][j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            sig[i][j] = (fs[i][0] * f[j][0] + fs[i][1] * f[j][1] + fs[i][2] * f[j][2]) / J;
        }
    }
    for (int v = 0; v < 6; v++) {
        uint32_t i = k_bvs_vi[v], j = k_bvs_vj[v];
        cau_o[v] = (float)(0.5 * (sig[i][j] + sig[j][i]));
    }

    double c_vol_a = kb * J * (2.0 * J - 1.0);
    double c_vol_b = -2.0 * kb * J * (J - 1.0);
    double c_iso_a = (2.0 / 3.0) * mu * j_m23;
    double c_iso_b = (2.0 / 9.0) * mu * j_m23 * i1;
    double c_iso_c = (2.0 / 3.0) * mu * j_m23 * i1;
    for (uint32_t a = 0u; a < 6u; a++) {
        uint32_t i = k_bvs_vi[a], j = k_bvs_vj[a];
        double dij = (i == j) ? 1.0 : 0.0;
        for (uint32_t b = a; b < 6u; b++) {
            uint32_t k = k_bvs_vi[b], l = k_bvs_vj[b];
            double dkl = (k == l) ? 1.0 : 0.0;
            double isym = 0.5 * (ci[i][k] * ci[j][l] + ci[i][l] * ci[j][k]);
            double val = c_vol_a * ci[i][j] * ci[k][l] + c_vol_b * isym -
                         c_iso_a * (dij * ci[k][l] + ci[i][j] * dkl) +
                         c_iso_b * ci[i][j] * ci[k][l] + c_iso_c * isym +
                         d4 * h4[i][j] * h4[k][l] + d6 * h6[i][j] * h6[k][l];
            tan_o[a * 6u + b] = (float)val;
            tan_o[b * 6u + a] = (float)val;
        }
    }
}

static void bvs_hgo_ref_d(const bvs_state *s, float *psi_o, float *cau_o,
                          float *tan_o)
{
    const uint32_t N = s->hgo_p.n_points;
    const float *fin = (const float *)s->in0.contents;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / BVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / BVS_CPU_THREADS);
        for (uint32_t idx = i0; idx < i1; idx++) {
            bvs_hgo_one_d(fin + (size_t)idx * 9u, &s->hgo_p, psi_o + idx,
                          cau_o + (size_t)idx * 6u, tan_o + (size_t)idx * 36u);
        }
    });
}

static bm_status bvs_base_hgo_gcd(bvs_state *s, int use_vforce)
{
    const bm_biomed_hgo_params *p = &s->hgo_p;
    const uint32_t N = p->n_points;
    const float *fin = (const float *)s->in0.contents;
    float *psi_o = (float *)s->b0.contents;
    float *cau_o = (float *)s->b1.contents;
    float *tan_o = (float *)s->b2.contents;
    float a4[3] = {p->a04[0], p->a04[1], p->a04[2]};
    float a6[3] = {p->a06[0], p->a06[1], p->a06[2]};
    float n4 = sqrtf(a4[0]*a4[0] + a4[1]*a4[1] + a4[2]*a4[2]);
    float n6 = sqrtf(a6[0]*a6[0] + a6[1]*a6[1] + a6[2]*a6[2]);
    for (int k = 0; k < 3; k++) { a4[k] /= n4; a6[k] /= n6; }
    struct { float m4[3][3], m6[3][3], h4[3][3], h6[3][3]; } fm_s;
    const float kap = p->dispersion, om3k = 1.0f - 3.0f * kap;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            fm_s.m4[i][j] = a4[i] * a4[j]; fm_s.m6[i][j] = a6[i] * a6[j];
            float id = i == j ? 1.0f : 0.0f;
            fm_s.h4[i][j] = kap * id + om3k * fm_s.m4[i][j];
            fm_s.h6[i][j] = kap * id + om3k * fm_s.m6[i][j];
        }
    }
    const float (*m4)[3] = fm_s.m4, (*m6)[3] = fm_s.m6;
    const float (*h4)[3] = fm_s.h4, (*h6)[3] = fm_s.h6;
    const float mu = p->mu, kb = p->kappa_bulk, k1 = p->k1, k2 = p->k2;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / BVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / BVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t idx = i0; idx < i1; idx++) {
                const float *fp = fin + (size_t)idx * 9u;
                float f[3][3];
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) f[r][c] = fp[r * 3 + c];
                float adj[3][3];
                adj[0][0] = f[1][1]*f[2][2] - f[1][2]*f[2][1];
                adj[0][1] = f[0][2]*f[2][1] - f[0][1]*f[2][2];
                adj[0][2] = f[0][1]*f[1][2] - f[0][2]*f[1][1];
                adj[1][0] = f[1][2]*f[2][0] - f[1][0]*f[2][2];
                adj[1][1] = f[0][0]*f[2][2] - f[0][2]*f[2][0];
                adj[1][2] = f[0][2]*f[1][0] - f[0][0]*f[1][2];
                adj[2][0] = f[1][0]*f[2][1] - f[1][1]*f[2][0];
                adj[2][1] = f[0][1]*f[2][0] - f[0][0]*f[2][1];
                adj[2][2] = f[0][0]*f[1][1] - f[0][1]*f[1][0];
                float J = f[0][0]*adj[0][0] + f[0][1]*adj[1][0] + f[0][2]*adj[2][0];
                float fi[3][3], cc[3][3], ci[3][3];
                for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) fi[r][c] = adj[r][c] / J;
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    cc[i][j] = f[0][i]*f[0][j] + f[1][i]*f[1][j] + f[2][i]*f[2][j];
                    ci[i][j] = fi[i][0]*fi[j][0] + fi[i][1]*fi[j][1] + fi[i][2]*fi[j][2];
                }
                float j13 = cbrtf(J), j_m23 = 1.0f / (j13 * j13);
                float i1_v = cc[0][0] + cc[1][1] + cc[2][2];
                float i4 = 0.0f, i6 = 0.0f;
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    i4 += cc[i][j] * m4[i][j]; i6 += cc[i][j] * m6[i][j];
                }
                float e4 = kap * i1_v + om3k * i4 - 1.0f;
                float e6 = kap * i1_v + om3k * i6 - 1.0f;
                float ep4 = e4 > 0.0f ? e4 : 0.0f, ep6 = e6 > 0.0f ? e6 : 0.0f;
                float psi = 0.5f * mu * (j_m23 * i1_v - 3.0f) + 0.5f * kb * (J - 1.0f) * (J - 1.0f);
                float w4 = 0.0f, d4 = 0.0f, w6 = 0.0f, d6 = 0.0f;
                if (ep4 > 0.0f) {
                    float a = k2 * ep4 * ep4, ex = expf(a);
                    psi += (0.5f * k1 / k2) * expm1f(a);
                    w4 = 2.0f * k1 * ep4 * ex; d4 = 4.0f * k1 * (1.0f + 2.0f * a) * ex;
                }
                if (ep6 > 0.0f) {
                    float a = k2 * ep6 * ep6, ex = expf(a);
                    psi += (0.5f * k1 / k2) * expm1f(a);
                    w6 = 2.0f * k1 * ep6 * ex; d6 = 4.0f * k1 * (1.0f + 2.0f * a) * ex;
                }
                psi_o[idx] = psi;
                float spk[3][3], fs[3][3], sig[3][3];
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    float id = i == j ? 1.0f : 0.0f;
                    spk[i][j] = mu * j_m23 * (id - (i1_v / 3.0f) * ci[i][j]) +
                                kb * J * (J - 1.0f) * ci[i][j] + w4 * h4[i][j] + w6 * h6[i][j];
                }
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    fs[i][j] = f[i][0]*spk[0][j] + f[i][1]*spk[1][j] + f[i][2]*spk[2][j];
                }
                for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                    sig[i][j] = (fs[i][0]*f[j][0] + fs[i][1]*f[j][1] + fs[i][2]*f[j][2]) / J;
                }
                float *co = cau_o + (size_t)idx * 6u;
                for (int v = 0; v < 6; v++) {
                    co[v] = 0.5f * (sig[k_bvs_vi[v]][k_bvs_vj[v]] + sig[k_bvs_vj[v]][k_bvs_vi[v]]);
                }
                float cva = kb * J * (2.0f * J - 1.0f), cvb = -2.0f * kb * J * (J - 1.0f);
                float cia = (2.0f / 3.0f) * mu * j_m23;
                float cib = (2.0f / 9.0f) * mu * j_m23 * i1_v;
                float cic = (2.0f / 3.0f) * mu * j_m23 * i1_v;
                float *to = tan_o + (size_t)idx * 36u;
                for (uint32_t a = 0u; a < 6u; a++) {
                    uint32_t i = k_bvs_vi[a], j = k_bvs_vj[a];
                    float dij = i == j ? 1.0f : 0.0f;
                    for (uint32_t b = a; b < 6u; b++) {
                        uint32_t k = k_bvs_vi[b], l = k_bvs_vj[b];
                        float dkl = k == l ? 1.0f : 0.0f;
                        float isym = 0.5f * (ci[i][k]*ci[j][l] + ci[i][l]*ci[j][k]);
                        float v = cva * ci[i][j] * ci[k][l] + cvb * isym -
                                  cia * (dij * ci[k][l] + ci[i][j] * dkl) +
                                  cib * ci[i][j] * ci[k][l] + cic * isym +
                                  d4 * h4[i][j] * h4[k][l] + d6 * h6[i][j] * h6[k][l];
                        to[a * 6u + b] = v;
                        to[b * 6u + a] = v;
                    }
                }
            }
        } else {
            // Accelerate vForce chunked vvexpf + vvcbrtf
            enum { CH = 128 };
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *j_b = ws, *j13_b = ws + CH, *a4_b = ws + 2 * CH, *a6_b = ws + 3 * CH;
            float *ex4_b = ws + 4 * CH, *ex6_b = ws + 5 * CH;
            float *e4_b = ws + 6 * CH, *e6_b = ws + 7 * CH;
            for (uint32_t base = i0; base < i1; base += CH) {
                uint32_t cn = (i1 - base < CH) ? (i1 - base) : CH;
                int cni = (int)cn;
                for (uint32_t q = 0u; q < cn; q++) {
                    const float *fp = fin + (size_t)(base + q) * 9u;
                    float f00=fp[0],f01=fp[1],f02=fp[2],f10=fp[3],f11=fp[4],f12=fp[5],f20=fp[6],f21=fp[7],f22=fp[8];
                    j_b[q] = f00*(f11*f22-f12*f21) + f01*(f12*f20-f10*f22) + f02*(f10*f21-f11*f20);
                    float c00=f00*f00+f10*f10+f20*f20, c11=f01*f01+f11*f11+f21*f21, c22=f02*f02+f12*f12+f22*f22;
                    float c01=f00*f01+f10*f11+f20*f21, c02=f00*f02+f10*f12+f20*f22, c12=f01*f02+f11*f12+f21*f22;
                    float i1_v = c00 + c11 + c22;
                    float i4 = c00*m4[0][0]+c11*m4[1][1]+c22*m4[2][2]+2.0f*(c01*m4[0][1]+c02*m4[0][2]+c12*m4[1][2]);
                    float i6 = c00*m6[0][0]+c11*m6[1][1]+c22*m6[2][2]+2.0f*(c01*m6[0][1]+c02*m6[0][2]+c12*m6[1][2]);
                    float ep4 = kap * i1_v + om3k * i4 - 1.0f; if (ep4 < 0.0f) ep4 = 0.0f;
                    float ep6 = kap * i1_v + om3k * i6 - 1.0f; if (ep6 < 0.0f) ep6 = 0.0f;
                    e4_b[q] = ep4; e6_b[q] = ep6;
                    a4_b[q] = k2 * ep4 * ep4; a6_b[q] = k2 * ep6 * ep6;
                }
                vvcbrtf(j13_b, j_b, &cni);
                vvexpf(ex4_b, a4_b, &cni);
                vvexpf(ex6_b, a6_b, &cni);
                for (uint32_t q = 0u; q < cn; q++) {
                    uint32_t idx = base + q;
                    const float *fp = fin + (size_t)idx * 9u;
                    float f[3][3];
                    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) f[r][c] = fp[r * 3 + c];
                    float adj[3][3];
                    adj[0][0] = f[1][1]*f[2][2] - f[1][2]*f[2][1];
                    adj[0][1] = f[0][2]*f[2][1] - f[0][1]*f[2][2];
                    adj[0][2] = f[0][1]*f[1][2] - f[0][2]*f[1][1];
                    adj[1][0] = f[1][2]*f[2][0] - f[1][0]*f[2][2];
                    adj[1][1] = f[0][0]*f[2][2] - f[0][2]*f[2][0];
                    adj[1][2] = f[0][2]*f[1][0] - f[0][0]*f[1][2];
                    adj[2][0] = f[1][0]*f[2][1] - f[1][1]*f[2][0];
                    adj[2][1] = f[0][1]*f[2][0] - f[0][0]*f[2][1];
                    adj[2][2] = f[0][0]*f[1][1] - f[0][1]*f[1][0];
                    float J = j_b[q], j_m23 = 1.0f / (j13_b[q] * j13_b[q]);
                    float fi[3][3], ci[3][3];
                    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) fi[r][c] = adj[r][c] / J;
                    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                        ci[i][j] = fi[i][0]*fi[j][0] + fi[i][1]*fi[j][1] + fi[i][2]*fi[j][2];
                    }
                    float i1_v = (f[0][0]*f[0][0]+f[1][0]*f[1][0]+f[2][0]*f[2][0]) +
                                 (f[0][1]*f[0][1]+f[1][1]*f[1][1]+f[2][1]*f[2][1]) +
                                 (f[0][2]*f[0][2]+f[1][2]*f[1][2]+f[2][2]*f[2][2]);
                    float ep4 = e4_b[q], ep6 = e6_b[q];
                    float ex4 = ex4_b[q], ex6 = ex6_b[q];
                    float psi = 0.5f * mu * (j_m23 * i1_v - 3.0f) + 0.5f * kb * (J - 1.0f) * (J - 1.0f) +
                                (0.5f * k1 / k2) * ((ex4 - 1.0f) + (ex6 - 1.0f));
                    psi_o[idx] = psi;
                    float w4 = ep4 > 0.0f ? (2.0f * k1 * ep4 * ex4) : 0.0f;
                    float d4 = ep4 > 0.0f ? (4.0f * k1 * (1.0f + 2.0f * a4_b[q]) * ex4) : 0.0f;
                    float w6 = ep6 > 0.0f ? (2.0f * k1 * ep6 * ex6) : 0.0f;
                    float d6 = ep6 > 0.0f ? (4.0f * k1 * (1.0f + 2.0f * a6_b[q]) * ex6) : 0.0f;
                    float spk[3][3], fs[3][3], sig[3][3];
                    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                        float id = i == j ? 1.0f : 0.0f;
                        spk[i][j] = mu * j_m23 * (id - (i1_v / 3.0f) * ci[i][j]) +
                                    kb * J * (J - 1.0f) * ci[i][j] + w4 * h4[i][j] + w6 * h6[i][j];
                    }
                    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                        fs[i][j] = f[i][0]*spk[0][j] + f[i][1]*spk[1][j] + f[i][2]*spk[2][j];
                    }
                    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
                        sig[i][j] = (fs[i][0]*f[j][0] + fs[i][1]*f[j][1] + fs[i][2]*f[j][2]) / J;
                    }
                    float *co = cau_o + (size_t)idx * 6u;
                    for (int v = 0; v < 6; v++) {
                        co[v] = 0.5f * (sig[k_bvs_vi[v]][k_bvs_vj[v]] + sig[k_bvs_vj[v]][k_bvs_vi[v]]);
                    }
                    float cva = kb * J * (2.0f * J - 1.0f), cvb = -2.0f * kb * J * (J - 1.0f);
                    float cia = (2.0f / 3.0f) * mu * j_m23;
                    float cib = (2.0f / 9.0f) * mu * j_m23 * i1_v;
                    float cic = (2.0f / 3.0f) * mu * j_m23 * i1_v;
                    float *to = tan_o + (size_t)idx * 36u;
                    for (uint32_t a = 0u; a < 6u; a++) {
                        uint32_t i = k_bvs_vi[a], j = k_bvs_vj[a];
                        float dij = i == j ? 1.0f : 0.0f;
                        for (uint32_t b = a; b < 6u; b++) {
                            uint32_t k = k_bvs_vi[b], l = k_bvs_vj[b];
                            float dkl = k == l ? 1.0f : 0.0f;
                            float isym = 0.5f * (ci[i][k]*ci[j][l] + ci[i][l]*ci[j][k]);
                            float v = cva * ci[i][j] * ci[k][l] + cvb * isym -
                                      cia * (dij * ci[k][l] + ci[i][j] * dkl) +
                                      cib * ci[i][j] * ci[k][l] + cic * isym +
                                      d4 * h4[i][j] * h4[k][l] + d6 * h6[i][j] * h6[k][l];
                            to[a * 6u + b] = v;
                            to[b * 6u + a] = v;
                        }
                    }
                }
            }
        }
    });
    return BM_OK;
}

static int bvs_build_mps_hgo(bvs_state *s)
{
    const bm_biomed_hgo_params *p = &s->hgo_p;
    const uint32_t N = p->n_points;
    NSArray<NSNumber *> *sh_f = @[@(N), @(9)];
    NSArray<NSNumber *> *sh_p = @[@(N)];
    NSArray<NSNumber *> *sh_c = @[@(N), @(6)];
    NSArray<NSNumber *> *sh_t = @[@(N), @(36)];

    float a4[3] = {p->a04[0], p->a04[1], p->a04[2]};
    float a6[3] = {p->a06[0], p->a06[1], p->a06[2]};
    float n4 = sqrtf(a4[0]*a4[0]+a4[1]*a4[1]+a4[2]*a4[2]);
    float n6 = sqrtf(a6[0]*a6[0]+a6[1]*a6[1]+a6[2]*a6[2]);
    for (int k = 0; k < 3; k++) { a4[k] /= n4; a6[k] /= n6; }
    float m4[3][3], m6[3][3], h4[3][3], h6[3][3];
    float kap = p->dispersion, om3k = 1.0f - 3.0f * kap;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        m4[i][j] = a4[i]*a4[j]; m6[i][j] = a6[i]*a6[j];
        float id = i == j ? 1.0f : 0.0f;
        h4[i][j] = kap * id + om3k * m4[i][j];
        h6[i][j] = kap * id + om3k * m6[i][j];
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *p_f = [g placeholderWithShape:sh_f dataType:MPSDataTypeFloat32 name:@"F"];
    #define SC(val) [g constantWithScalar:(val) dataType:MPSDataTypeFloat32]
    #define ADD(x, y) [g additionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define SUB(x, y) [g subtractionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define MUL(x, y) [g multiplicationWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]
    #define DIV(x, y) [g divisionWithPrimaryTensor:(x) secondaryTensor:(y) name:nil]

    MPSGraphTensor *f[3][3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            f[r][c] = [g sliceTensor:p_f dimension:1 start:r * 3 + c length:1 name:nil];
        }
    }
    MPSGraphTensor *adj[3][3];
    adj[0][0] = SUB(MUL(f[1][1], f[2][2]), MUL(f[1][2], f[2][1]));
    adj[0][1] = SUB(MUL(f[0][2], f[2][1]), MUL(f[0][1], f[2][2]));
    adj[0][2] = SUB(MUL(f[0][1], f[1][2]), MUL(f[0][2], f[1][1]));
    adj[1][0] = SUB(MUL(f[1][2], f[2][0]), MUL(f[1][0], f[2][2]));
    adj[1][1] = SUB(MUL(f[0][0], f[2][2]), MUL(f[0][2], f[2][0]));
    adj[1][2] = SUB(MUL(f[0][2], f[1][0]), MUL(f[0][0], f[1][2]));
    adj[2][0] = SUB(MUL(f[1][0], f[2][1]), MUL(f[1][1], f[2][0]));
    adj[2][1] = SUB(MUL(f[0][1], f[2][0]), MUL(f[0][0], f[2][1]));
    adj[2][2] = SUB(MUL(f[0][0], f[1][1]), MUL(f[0][1], f[1][0]));
    MPSGraphTensor *J = ADD(ADD(MUL(f[0][0], adj[0][0]), MUL(f[0][1], adj[1][0])), MUL(f[0][2], adj[2][0]));

    MPSGraphTensor *fi[3][3], *cc[3][3], *ci[3][3];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) fi[r][c] = DIV(adj[r][c], J);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        cc[i][j] = ADD(ADD(MUL(f[0][i], f[0][j]), MUL(f[1][i], f[1][j])), MUL(f[2][i], f[2][j]));
        ci[i][j] = ADD(ADD(MUL(fi[i][0], fi[j][0]), MUL(fi[i][1], fi[j][1])), MUL(fi[i][2], fi[j][2]));
    }
    MPSGraphTensor *jm23 = [g powerWithPrimaryTensor:J secondaryTensor:SC(-2.0 / 3.0) name:nil];
    MPSGraphTensor *i1 = ADD(ADD(cc[0][0], cc[1][1]), cc[2][2]);
    MPSGraphTensor *i4 = SC(0.0), *i6 = SC(0.0);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        if (m4[i][j] != 0.0f) i4 = ADD(i4, MUL(SC(m4[i][j]), cc[i][j]));
        if (m6[i][j] != 0.0f) i6 = ADD(i6, MUL(SC(m6[i][j]), cc[i][j]));
    }
    MPSGraphTensor *zero = SC(0.0);
    MPSGraphTensor *e4 = [g maximumWithPrimaryTensor:SUB(ADD(MUL(SC(kap), i1), MUL(SC(om3k), i4)), SC(1.0)) secondaryTensor:zero name:nil];
    MPSGraphTensor *e6 = [g maximumWithPrimaryTensor:SUB(ADD(MUL(SC(kap), i1), MUL(SC(om3k), i6)), SC(1.0)) secondaryTensor:zero name:nil];
    MPSGraphTensor *a4t = MUL(SC(p->k2), MUL(e4, e4));
    MPSGraphTensor *a6t = MUL(SC(p->k2), MUL(e6, e6));
    MPSGraphTensor *ex4 = [g exponentWithTensor:a4t name:nil];
    MPSGraphTensor *ex6 = [g exponentWithTensor:a6t name:nil];
    MPSGraphTensor *jm1 = SUB(J, SC(1.0));
    MPSGraphTensor *psi_2d = ADD(ADD(MUL(SC(0.5 * p->mu), SUB(MUL(jm23, i1), SC(3.0))),
                                     MUL(SC(0.5 * p->kappa_bulk), MUL(jm1, jm1))),
                                 MUL(SC(0.5 * p->k1 / p->k2), ADD(SUB(ex4, SC(1.0)), SUB(ex6, SC(1.0)))));
    MPSGraphTensor *psi_out = [g reshapeTensor:psi_2d withShape:sh_p name:nil];

    MPSGraphTensor *p4 = [g greaterThanWithPrimaryTensor:e4 secondaryTensor:zero name:nil];
    MPSGraphTensor *p6 = [g greaterThanWithPrimaryTensor:e6 secondaryTensor:zero name:nil];
    MPSGraphTensor *w4 = [g selectWithPredicateTensor:p4 truePredicateTensor:MUL(SC(2.0 * p->k1), MUL(e4, ex4)) falsePredicateTensor:zero name:nil];
    MPSGraphTensor *w6 = [g selectWithPredicateTensor:p6 truePredicateTensor:MUL(SC(2.0 * p->k1), MUL(e6, ex6)) falsePredicateTensor:zero name:nil];
    MPSGraphTensor *d4 = [g selectWithPredicateTensor:p4 truePredicateTensor:MUL(SC(4.0 * p->k1), MUL(ADD(SC(1.0), MUL(SC(2.0), a4t)), ex4)) falsePredicateTensor:zero name:nil];
    MPSGraphTensor *d6 = [g selectWithPredicateTensor:p6 truePredicateTensor:MUL(SC(4.0 * p->k1), MUL(ADD(SC(1.0), MUL(SC(2.0), a6t)), ex6)) falsePredicateTensor:zero name:nil];

    MPSGraphTensor *mu_j = MUL(SC(p->mu), jm23);
    MPSGraphTensor *i1_3 = MUL(SC(1.0 / 3.0), i1);
    MPSGraphTensor *vol_s = MUL(SC(p->kappa_bulk), MUL(J, jm1));
    MPSGraphTensor *spk[3][3], *fs[3][3], *sig[3][3];
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        MPSGraphTensor *iso = (i == j) ? MUL(mu_j, SUB(SC(1.0), MUL(i1_3, ci[i][j])))
                                       : MUL(mu_j, MUL(SC(-1.0), MUL(i1_3, ci[i][j])));
        MPSGraphTensor *tv = ADD(iso, MUL(vol_s, ci[i][j]));
        if (h4[i][j] != 0.0f) tv = ADD(tv, MUL(SC(h4[i][j]), w4));
        if (h6[i][j] != 0.0f) tv = ADD(tv, MUL(SC(h6[i][j]), w6));
        spk[i][j] = tv;
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        fs[i][j] = ADD(ADD(MUL(f[i][0], spk[0][j]), MUL(f[i][1], spk[1][j])), MUL(f[i][2], spk[2][j]));
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        sig[i][j] = DIV(ADD(ADD(MUL(fs[i][0], f[j][0]), MUL(fs[i][1], f[j][1])), MUL(fs[i][2], f[j][2])), J);
    }
    NSMutableArray<MPSGraphTensor *> *c_list = [NSMutableArray arrayWithCapacity:6];
    for (int v = 0; v < 6; v++) {
        [c_list addObject:MUL(SC(0.5), ADD(sig[k_bvs_vi[v]][k_bvs_vj[v]], sig[k_bvs_vj[v]][k_bvs_vi[v]]))];
    }
    MPSGraphTensor *cau_out = [g concatTensors:c_list dimension:1 name:nil];

    MPSGraphTensor *cva = MUL(SC(p->kappa_bulk), MUL(J, SUB(MUL(SC(2.0), J), SC(1.0))));
    MPSGraphTensor *cvb = MUL(SC(-2.0 * p->kappa_bulk), MUL(J, jm1));
    MPSGraphTensor *cia = MUL(SC(2.0 / 3.0), mu_j);
    MPSGraphTensor *cib = MUL(SC(2.0 / 9.0), MUL(mu_j, i1));
    MPSGraphTensor *cic = MUL(SC(2.0 / 3.0), MUL(mu_j, i1));
    MPSGraphTensor *cab = ADD(cva, cib);
    MPSGraphTensor *cbs = ADD(cvb, cic);
    MPSGraphTensor *tmat[6][6];
    for (uint32_t a = 0u; a < 6u; a++) {
        uint32_t i = k_bvs_vi[a], j = k_bvs_vj[a];
        int dij = (i == j);
        for (uint32_t b = a; b < 6u; b++) {
            uint32_t k = k_bvs_vi[b], l = k_bvs_vj[b];
            int dkl = (k == l);
            MPSGraphTensor *isym = MUL(SC(0.5), ADD(MUL(ci[i][k], ci[j][l]), MUL(ci[i][l], ci[j][k])));
            MPSGraphTensor *val = ADD(MUL(cab, MUL(ci[i][j], ci[k][l])), MUL(cbs, isym));
            if (dij && dkl) val = SUB(val, MUL(cia, ADD(ci[k][l], ci[i][j])));
            else if (dij) val = SUB(val, MUL(cia, ci[k][l]));
            else if (dkl) val = SUB(val, MUL(cia, ci[i][j]));
            float ch4 = h4[i][j] * h4[k][l];
            float ch6 = h6[i][j] * h6[k][l];
            if (ch4 != 0.0f) val = ADD(val, MUL(SC(ch4), d4));
            if (ch6 != 0.0f) val = ADD(val, MUL(SC(ch6), d6));
            tmat[a][b] = val;
            tmat[b][a] = val;
        }
    }
    NSMutableArray<MPSGraphTensor *> *t_list = [NSMutableArray arrayWithCapacity:36];
    for (uint32_t a = 0u; a < 6u; a++) {
        for (uint32_t b = 0u; b < 6u; b++) [t_list addObject:tmat[a][b]];
    }
    MPSGraphTensor *tan_out = [g concatTensors:t_list dimension:1 name:nil];

    #undef SC
    #undef ADD
    #undef SUB
    #undef MUL
    #undef DIV

    MPSGraphShapedType *tf = [[MPSGraphShapedType alloc] initWithShape:sh_f dataType:MPSDataTypeFloat32];
    if (!bvs_bundle_compile(&s->mb0, g, @[p_f], @[tf], @[psi_out, cau_out, tan_out])) return 0;

    MPSGraphTensorData *td_f = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_f dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_p dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh_t dataType:MPSDataTypeFloat32];
    bvs_args_build(&s->mb0, @[td_f], @[td_p, td_c, td_t], &s->ma0);
    return 1;
}

static bm_status bvs_base_hgo_mps(bvs_state *s, bvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
    bvs_encode_mps(mcb, &s->mb0, &s->ma0, c);
    return bvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 4: biomed.hetero.pbpk.f32 (8-Compartment Virtual-Patient PBPK/PD)
// ===========================================================================

static inline void bvs_pbpk_solve_d(const double pt[24], double h, double cl_d,
                                    const double r[9], double k_out[9])
{
    double v_art = pt[0], v_ven = pt[1], v_liv = pt[2], v_kid = pt[3];
    double v_lun = pt[4], v_adi = pt[5], v_rob = pt[6];
    double q_liv = pt[7], q_kid = pt[8], q_adi = pt[9], q_rob = pt[10];
    double q_co = q_liv + q_kid + q_adi + q_rob;
    double vk_liv = v_liv * pt[11], vk_kid = v_kid * pt[12];
    double vk_lun = v_lun * pt[13], vk_adi = v_adi * pt[14], vk_rob = v_rob * pt[15];
    double ka = pt[16], cl_ren = pt[20];

    double k2 = r[2] / (1.0 + h * ka);
    double r3 = r[3] + h * ka * k2;
    double a33 = 1.0 + h * (q_liv + cl_d) / vk_liv;
    double a44 = 1.0 + h * (q_kid + cl_ren) / vk_kid;
    double a66 = 1.0 + h * q_adi / vk_adi;
    double a77 = 1.0 + h * q_rob / vk_rob;
    double a11 = 1.0 + h * q_co / v_ven;
    double a55 = 1.0 + h * q_co / vk_lun;
    double a00 = 1.0 + h * q_co / v_art;

    double b3 = (h * q_liv) / (v_art * a33), d3 = r3 / a33;
    double b4 = (h * q_kid) / (v_art * a44), d4 = r[4] / a44;
    double b6 = (h * q_adi) / (v_art * a66), d6 = r[6] / a66;
    double b7 = (h * q_rob) / (v_art * a77), d7 = r[7] / a77;

    double s1 = (h * q_liv) / vk_liv, s2 = (h * q_kid) / vk_kid;
    double s3 = (h * q_adi) / vk_adi, s4 = (h * q_rob) / vk_rob;
    double beta_v = (s1 * b3 + s2 * b4 + s3 * b6 + s4 * b7) / a11;
    double gamma_v = (r[1] + s1 * d3 + s2 * d4 + s3 * d6 + s4 * d7) / a11;

    double c_vl = (h * q_co) / v_ven;
    double beta_l = (c_vl * beta_v) / a55;
    double gamma_l = (r[5] + c_vl * gamma_v) / a55;

    double c_la = (h * q_co) / vk_lun;
    double denom = a00 - c_la * beta_l;
    double k0 = (r[0] + c_la * gamma_l) / denom;
    double k5 = beta_l * k0 + gamma_l;
    double k1 = beta_v * k0 + gamma_v;
    double k3 = b3 * k0 + d3;
    double k4 = b4 * k0 + d4;
    double k6 = b6 * k0 + d6;
    double k7 = b7 * k0 + d7;
    double k8 = r[8] + h * ((cl_d / vk_liv) * k3 + (cl_ren / vk_kid) * k4);

    k_out[0] = k0; k_out[1] = k1; k_out[2] = k2; k_out[3] = k3;
    k_out[4] = k4; k_out[5] = k5; k_out[6] = k6; k_out[7] = k7;
    k_out[8] = k8;
}

static inline void bvs_pbpk_rhs_d(const double y[9], const double pt[24],
                                  double iv_rate, double r_out[9])
{
    double v_art = pt[0], v_ven = pt[1];
    double q_liv = pt[7], q_kid = pt[8], q_adi = pt[9], q_rob = pt[10];
    double q_co = q_liv + q_kid + q_adi + q_rob;
    double vk_liv = pt[2] * pt[11], vk_kid = pt[3] * pt[12];
    double vk_lun = pt[4] * pt[13], vk_adi = pt[5] * pt[14], vk_rob = pt[6] * pt[15];
    double ka = pt[16], cl_lin = pt[17], vmax = pt[18], km = pt[19], cl_ren = pt[20];

    double c_art = y[0] / v_art, c_ven = y[1] / v_ven;
    double cu_liv = y[3] / vk_liv, cu_kid = y[4] / vk_kid;
    double cu_lun = y[5] / vk_lun, cu_adi = y[6] / vk_adi, cu_rob = y[7] / vk_rob;
    double cu_p = cu_liv > 0.0 ? cu_liv : 0.0;
    double cl_l = cl_lin * cu_liv + (vmax > 0.0 ? (vmax * cu_p) / (km + cu_p) : 0.0);
    double cl_r = cl_ren * cu_kid;
    double g_abs = ka * y[2];

    r_out[0] = q_co * (cu_lun - c_art);
    r_out[1] = q_liv * cu_liv + q_kid * cu_kid + q_adi * cu_adi + q_rob * cu_rob -
               q_co * c_ven + iv_rate;
    r_out[2] = -g_abs;
    r_out[3] = q_liv * (c_art - cu_liv) + g_abs - cl_l;
    r_out[4] = q_kid * (c_art - cu_kid) - cl_r;
    r_out[5] = q_co * (c_ven - cu_lun);
    r_out[6] = q_adi * (c_art - cu_adi);
    r_out[7] = q_rob * (c_art - cu_rob);
    r_out[8] = cl_l + cl_r;
}

static inline double bvs_hill_d(double ce, double e0, double emax, double ec50, double hg)
{
    if (!(ce > 0.0)) return e0;
    double r = ce / ec50;
    double rn = pow(r, hg);
    return e0 + (emax * rn) / (1.0 + rn);
}

static void bvs_pbpk_one_d(const float *pp, const float *dp,
                           const bm_biomed_pbpk_params *p,
                           float *so, float *mo)
{
    double pt[24];
    for (int i = 0; i < 24; i++) pt[i] = (double)pp[i];
    double iv_b = dp[0], or_d = dp[1], iv_r = dp[2], emax = dp[3];
    double dt = p->dt, intv = p->dose_interval, e0 = p->e0;
    double vk_liv = pt[2] * pt[11];
    double ke0 = pt[21], ec50 = pt[22], hg = pt[23];
    double y[9] = {0}, ce = 0.0;
    y[1] += iv_b; y[2] += or_d;
    double a_dosed = iv_b + or_d;
    uint32_t next_dose = 1u;
    double c_prev = y[0] / pt[0], c_max = c_prev, t_max = 0.0, auc = 0.0;
    double e_cur = bvs_hill_d(ce, e0, emax, ec50, hg), e_pk = e_cur;
    double gam = 1.0 - 0.5 * sqrt(2.0), gh = gam * dt;
    double exp_ke = exp(-ke0 * dt), om_exp_ke = -expm1(-ke0 * dt);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        double t_st = (double)step * dt;
        while (next_dose < p->n_doses &&
               (double)next_dose * intv <= t_st + 1e-9 * dt) {
            y[1] += iv_b; y[2] += or_d; a_dosed += iv_b + or_d;
            next_dose++;
        }
        double cu0 = y[3] / vk_liv, cup = cu0 > 0.0 ? cu0 : 0.0;
        double kmc = pt[19] + cup;
        double cl_d = pt[17] + (pt[18] * pt[19]) / (kmc * kmc);
        double f0[9], r1[9], k1[9], y1[9], f1[9], r2[9], k2[9], yt[9];
        bvs_pbpk_rhs_d(y, pt, iv_r, f0);
        for (int i = 0; i < 9; i++) r1[i] = dt * f0[i];
        bvs_pbpk_solve_d(pt, gh, cl_d, r1, k1);
        for (int i = 0; i < 9; i++) y1[i] = y[i] + k1[i];
        bvs_pbpk_rhs_d(y1, pt, iv_r, f1);
        for (int i = 0; i < 9; i++) r2[i] = dt * f1[i] - 2.0 * k1[i];
        bvs_pbpk_solve_d(pt, gh, cl_d, r2, k2);
        int need_be = 0;
        for (int i = 0; i < 9; i++) {
            yt[i] = y[i] + 1.5 * k1[i] + 0.5 * k2[i];
            if (yt[i] < -1e-12 * (a_dosed + 1.0)) need_be = 1;
        }
        if (!need_be) {
            for (int i = 0; i < 9; i++) y[i] = yt[i] > 0.0 ? yt[i] : 0.0;
        } else {
            double hs = 0.5 * dt;
            for (int sub = 0; sub < 2; sub++) {
                double clc = y[3] / vk_liv, clp = clc > 0.0 ? clc : 0.0;
                double cl_sec = pt[17] + pt[18] / (pt[19] + clp);
                double fs[9], rs[9], dys[9];
                bvs_pbpk_rhs_d(y, pt, iv_r, fs);
                for (int i = 0; i < 9; i++) rs[i] = hs * fs[i];
                bvs_pbpk_solve_d(pt, hs, cl_sec, rs, dys);
                for (int i = 0; i < 9; i++) {
                    y[i] += dys[i];
                    if (y[i] < 0.0) y[i] = 0.0;
                }
            }
        }
        a_dosed += iv_r * dt;
        double c_now = y[0] / pt[0];
        auc += 0.5 * dt * (c_prev + c_now);
        if (c_now > c_max) { c_max = c_now; t_max = (double)(step + 1u) * dt; }
        ce = ce * exp_ke + 0.5 * (c_prev + c_now) * om_exp_ke;
        if (ce < 0.0) ce = 0.0;
        e_cur = bvs_hill_d(ce, e0, emax, ec50, hg);
        if (e_cur > e_pk) e_pk = e_cur;
        c_prev = c_now;
    }
    double a_body = y[0] + y[1] + y[2] + y[3] + y[4] + y[5] + y[6] + y[7];
    so[0] = (float)(y[0] / pt[0]); so[1] = (float)(y[1] / pt[1]);
    so[2] = (float)y[2]; so[3] = (float)(y[3] / pt[2]);
    so[4] = (float)(y[4] / pt[3]); so[5] = (float)(y[5] / pt[4]);
    so[6] = (float)(y[6] / pt[5]); so[7] = (float)(y[7] / pt[6]);
    so[8] = (float)ce; so[9] = (float)y[8];
    mo[0] = (float)c_max; mo[1] = (float)t_max; mo[2] = (float)auc;
    mo[3] = (float)e_cur; mo[4] = (float)e_pk; mo[5] = (float)a_body;
    mo[6] = (float)y[8]; mo[7] = (float)a_dosed;
}

static void bvs_pbpk_ref_d(const bvs_state *s, float *so, float *mo)
{
    const uint32_t B = s->pbpk_p.n_patients;
    const float *pat = (const float *)s->in0.contents;
    const float *dos = (const float *)s->in1.contents;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)B * t) / BVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)B * (t + 1u)) / BVS_CPU_THREADS);
        for (uint32_t b = i0; b < i1; b++) {
            bvs_pbpk_one_d(pat + (size_t)b * 24u, dos + (size_t)b * 4u,
                           &s->pbpk_p, so + (size_t)b * 10u,
                           mo + (size_t)b * 8u);
        }
    });
}

static inline void bvs_pbpk_solve_f(const float pt[24], float h, float cl_d,
                                    const float r[9], float k_out[9])
{
    float v_art = pt[0], v_ven = pt[1], v_liv = pt[2], v_kid = pt[3];
    float v_lun = pt[4], v_adi = pt[5], v_rob = pt[6];
    float q_liv = pt[7], q_kid = pt[8], q_adi = pt[9], q_rob = pt[10];
    float q_co = q_liv + q_kid + q_adi + q_rob;
    float vk_liv = v_liv * pt[11], vk_kid = v_kid * pt[12];
    float vk_lun = v_lun * pt[13], vk_adi = v_adi * pt[14], vk_rob = v_rob * pt[15];
    float ka = pt[16], cl_ren = pt[20];

    float k2 = r[2] / (1.0f + h * ka);
    float r3 = r[3] + h * ka * k2;
    float a33 = 1.0f + h * (q_liv + cl_d) / vk_liv;
    float a44 = 1.0f + h * (q_kid + cl_ren) / vk_kid;
    float a66 = 1.0f + h * q_adi / vk_adi;
    float a77 = 1.0f + h * q_rob / vk_rob;
    float a11 = 1.0f + h * q_co / v_ven;
    float a55 = 1.0f + h * q_co / vk_lun;
    float a00 = 1.0f + h * q_co / v_art;

    float b3 = (h * q_liv) / (v_art * a33), d3 = r3 / a33;
    float b4 = (h * q_kid) / (v_art * a44), d4 = r[4] / a44;
    float b6 = (h * q_adi) / (v_art * a66), d6 = r[6] / a66;
    float b7 = (h * q_rob) / (v_art * a77), d7 = r[7] / a77;

    float s1 = (h * q_liv) / vk_liv, s2 = (h * q_kid) / vk_kid;
    float s3 = (h * q_adi) / vk_adi, s4 = (h * q_rob) / vk_rob;
    float beta_v = (s1 * b3 + s2 * b4 + s3 * b6 + s4 * b7) / a11;
    float gamma_v = (r[1] + s1 * d3 + s2 * d4 + s3 * d6 + s4 * d7) / a11;

    float c_vl = (h * q_co) / v_ven;
    float beta_l = (c_vl * beta_v) / a55;
    float gamma_l = (r[5] + c_vl * gamma_v) / a55;

    float c_la = (h * q_co) / vk_lun;
    float denom = a00 - c_la * beta_l;
    float k0 = (r[0] + c_la * gamma_l) / denom;
    k_out[0] = k0;
    k_out[1] = beta_v * k0 + gamma_v;
    k_out[2] = k2;
    k_out[3] = b3 * k0 + d3;
    k_out[4] = b4 * k0 + d4;
    k_out[5] = beta_l * k0 + gamma_l;
    k_out[6] = b6 * k0 + d6;
    k_out[7] = b7 * k0 + d7;
    k_out[8] = r[8] + h * ((cl_d / vk_liv) * k_out[3] + (cl_ren / vk_kid) * k_out[4]);
}

static inline void bvs_pbpk_rhs_f(const float y[9], const float pt[24],
                                  float iv_rate, float r_out[9])
{
    float v_art = pt[0], v_ven = pt[1];
    float q_liv = pt[7], q_kid = pt[8], q_adi = pt[9], q_rob = pt[10];
    float q_co = q_liv + q_kid + q_adi + q_rob;
    float vk_liv = pt[2] * pt[11], vk_kid = pt[3] * pt[12];
    float vk_lun = pt[4] * pt[13], vk_adi = pt[5] * pt[14], vk_rob = pt[6] * pt[15];
    float ka = pt[16], cl_lin = pt[17], vmax = pt[18], km = pt[19], cl_ren = pt[20];

    float c_art = y[0] / v_art, c_ven = y[1] / v_ven;
    float cu_liv = y[3] / vk_liv, cu_kid = y[4] / vk_kid;
    float cu_lun = y[5] / vk_lun, cu_adi = y[6] / vk_adi, cu_rob = y[7] / vk_rob;
    float cu_p = cu_liv > 0.0f ? cu_liv : 0.0f;
    float cl_l = cl_lin * cu_liv + (vmax > 0.0f ? (vmax * cu_p) / (km + cu_p) : 0.0f);
    float cl_r = cl_ren * cu_kid;
    float g_abs = ka * y[2];

    r_out[0] = q_co * (cu_lun - c_art);
    r_out[1] = q_liv * cu_liv + q_kid * cu_kid + q_adi * cu_adi + q_rob * cu_rob -
               q_co * c_ven + iv_rate;
    r_out[2] = -g_abs;
    r_out[3] = q_liv * (c_art - cu_liv) + g_abs - cl_l;
    r_out[4] = q_kid * (c_art - cu_kid) - cl_r;
    r_out[5] = q_co * (c_ven - cu_lun);
    r_out[6] = q_adi * (c_art - cu_adi);
    r_out[7] = q_rob * (c_art - cu_rob);
    r_out[8] = cl_l + cl_r;
}

static bm_status bvs_base_pbpk_gcd(bvs_state *s, int use_vforce)
{
    const bm_biomed_pbpk_params *p = &s->pbpk_p;
    const uint32_t B = p->n_patients, ns = p->n_steps, nd = p->n_doses;
    const float *pat = (const float *)s->in0.contents;
    const float *dos = (const float *)s->in1.contents;
    float *so_all = (float *)s->b0.contents;
    float *mo_all = (float *)s->b1.contents;
    const float dt = p->dt, intv = p->dose_interval, e0 = p->e0;
    const float gh = (float)(1.0 - 0.5 * sqrt(2.0)) * dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)B * t) / BVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)B * (t + 1u)) / BVS_CPU_THREADS);
        if (!use_vforce) {
            for (uint32_t b = i0; b < i1; b++) {
                const float *pp = pat + (size_t)b * 24u;
                const float *dp = dos + (size_t)b * 4u;
                float iv_b = dp[0], or_d = dp[1], iv_r = dp[2], emax = dp[3];
                float vk_liv = pp[2] * pp[11];
                float ke0 = pp[21], ec50 = pp[22], hg = pp[23];
                float y[9] = {0}, ce = 0.0f;
                y[1] += iv_b; y[2] += or_d;
                float a_dosed = iv_b + or_d;
                uint32_t next_dose = 1u;
                float c_prev = y[0] / pp[0], c_max = c_prev, t_max = 0.0f, auc = 0.0f;
                float e_cur = e0, e_pk = e0;
                float exp_ke = expf(-ke0 * dt), om_exp_ke = -expm1f(-ke0 * dt);

                for (uint32_t step = 0u; step < ns; step++) {
                    float t_st = (float)step * dt;
                    while (next_dose < nd && (float)next_dose * intv <= t_st + 1e-6f * dt) {
                        y[1] += iv_b; y[2] += or_d; a_dosed += iv_b + or_d;
                        next_dose++;
                    }
                    float cu0 = y[3] / vk_liv, cup = cu0 > 0.0f ? cu0 : 0.0f;
                    float kmc = pp[19] + cup;
                    float cl_d = pp[17] + (pp[18] * pp[19]) / (kmc * kmc);
                    float f0[9], r1[9], k1[9], y1[9], f1[9], r2[9], k2[9], yt[9];
                    bvs_pbpk_rhs_f(y, pp, iv_r, f0);
                    for (int i = 0; i < 9; i++) r1[i] = dt * f0[i];
                    bvs_pbpk_solve_f(pp, gh, cl_d, r1, k1);
                    for (int i = 0; i < 9; i++) y1[i] = y[i] + k1[i];
                    bvs_pbpk_rhs_f(y1, pp, iv_r, f1);
                    for (int i = 0; i < 9; i++) r2[i] = dt * f1[i] - 2.0f * k1[i];
                    bvs_pbpk_solve_f(pp, gh, cl_d, r2, k2);
                    int need_be = 0;
                    for (int i = 0; i < 9; i++) {
                        yt[i] = y[i] + 1.5f * k1[i] + 0.5f * k2[i];
                        if (yt[i] < -1e-6f * (a_dosed + 1.0f)) need_be = 1;
                    }
                    if (!need_be) {
                        for (int i = 0; i < 9; i++) y[i] = yt[i] > 0.0f ? yt[i] : 0.0f;
                    } else {
                        float hs = 0.5f * dt;
                        for (int sub = 0; sub < 2; sub++) {
                            float clc = y[3] / vk_liv, clp = clc > 0.0f ? clc : 0.0f;
                            float cl_sec = pp[17] + pp[18] / (pp[19] + clp);
                            float fs[9], rs[9], dys[9];
                            bvs_pbpk_rhs_f(y, pp, iv_r, fs);
                            for (int i = 0; i < 9; i++) rs[i] = hs * fs[i];
                            bvs_pbpk_solve_f(pp, hs, cl_sec, rs, dys);
                            for (int i = 0; i < 9; i++) {
                                y[i] += dys[i];
                                if (y[i] < 0.0f) y[i] = 0.0f;
                            }
                        }
                    }
                    a_dosed += iv_r * dt;
                    float c_now = y[0] / pp[0];
                    auc += 0.5f * dt * (c_prev + c_now);
                    if (c_now > c_max) { c_max = c_now; t_max = (float)(step + 1u) * dt; }
                    ce = ce * exp_ke + 0.5f * (c_prev + c_now) * om_exp_ke;
                    if (ce < 0.0f) ce = 0.0f;
                    if (ce > 0.0f) {
                        float rn = powf(ce / ec50, hg);
                        e_cur = e0 + (emax * rn) / (1.0f + rn);
                    } else {
                        e_cur = e0;
                    }
                    if (e_cur > e_pk) e_pk = e_cur;
                    c_prev = c_now;
                }
                float a_body = y[0] + y[1] + y[2] + y[3] + y[4] + y[5] + y[6] + y[7];
                float *so = so_all + (size_t)b * 10u;
                so[0] = y[0] / pp[0]; so[1] = y[1] / pp[1]; so[2] = y[2];
                so[3] = y[3] / pp[2]; so[4] = y[4] / pp[3]; so[5] = y[5] / pp[4];
                so[6] = y[6] / pp[5]; so[7] = y[7] / pp[6]; so[8] = ce; so[9] = y[8];
                float *mo = mo_all + (size_t)b * 8u;
                mo[0] = c_max; mo[1] = t_max; mo[2] = auc; mo[3] = e_cur;
                mo[4] = e_pk; mo[5] = a_body; mo[6] = y[8]; mo[7] = a_dosed;
            }
        } else {
            // Accelerate vForce batched Hill powf + expf across 64-patient tiles
            enum { CH = 64 };
            float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
            float *y_b = ws;                     // 9 * CH
            float *ce_b = y_b + 9 * CH;          // CH
            float *cp_b = ce_b + CH;             // CH
            float *cm_b = cp_b + CH;             // CH
            float *tm_b = cm_b + CH;             // CH
            float *auc_b = tm_b + CH;            // CH
            float *epk_b = auc_b + CH;           // CH
            float *ecur_b = epk_b + CH;          // CH
            float *ad_b = ecur_b + CH;           // CH
            float *expk_b = ad_b + CH;           // CH
            float *omex_b = expk_b + CH;         // CH
            float *rat_b = omex_b + CH;          // CH
            float *hg_b = rat_b + CH;            // CH
            float *rn_b = hg_b + CH;             // CH
            uint32_t nd_arr[CH];

            for (uint32_t base = i0; base < i1; base += CH) {
                uint32_t cn = (i1 - base < CH) ? (i1 - base) : CH;
                int cni = (int)cn;
                for (uint32_t q = 0u; q < cn; q++) {
                    const float *pp = pat + (size_t)(base + q) * 24u;
                    const float *dp = dos + (size_t)(base + q) * 4u;
                    for (int c = 0; c < 9; c++) y_b[q * 9u + (uint32_t)c] = 0.0f;
                    y_b[q * 9u + 1u] = dp[0];
                    y_b[q * 9u + 2u] = dp[1];
                    ad_b[q] = dp[0] + dp[1];
                    nd_arr[q] = 1u;
                    ce_b[q] = 0.0f;
                    cp_b[q] = 0.0f; cm_b[q] = 0.0f; tm_b[q] = 0.0f; auc_b[q] = 0.0f;
                    ecur_b[q] = e0; epk_b[q] = e0;
                    rat_b[q] = -pp[21] * dt;
                    hg_b[q] = pp[23];
                }
                vvexpf(expk_b, rat_b, &cni);
                vvexpm1f(omex_b, rat_b, &cni);
                for (uint32_t q = 0u; q < cn; q++) omex_b[q] = -omex_b[q];

                for (uint32_t step = 0u; step < ns; step++) {
                    float t_st = (float)step * dt;
                    float t_nx = (float)(step + 1u) * dt;
                    for (uint32_t q = 0u; q < cn; q++) {
                        const float *pp = pat + (size_t)(base + q) * 24u;
                        const float *dp = dos + (size_t)(base + q) * 4u;
                        float *y = y_b + q * 9u;
                        float iv_b = dp[0], or_d = dp[1], iv_r = dp[2];
                        while (nd_arr[q] < nd && (float)nd_arr[q] * intv <= t_st + 1e-6f * dt) {
                            y[1] += iv_b; y[2] += or_d; ad_b[q] += iv_b + or_d;
                            nd_arr[q]++;
                        }
                        float vk_liv = pp[2] * pp[11];
                        float cu0 = y[3] / vk_liv, cup = cu0 > 0.0f ? cu0 : 0.0f;
                        float kmc = pp[19] + cup;
                        float cl_d = pp[17] + (pp[18] * pp[19]) / (kmc * kmc);
                        float f0[9], r1[9], k1[9], y1[9], f1[9], r2[9], k2[9], yt[9];
                        bvs_pbpk_rhs_f(y, pp, iv_r, f0);
                        for (int i = 0; i < 9; i++) r1[i] = dt * f0[i];
                        bvs_pbpk_solve_f(pp, gh, cl_d, r1, k1);
                        for (int i = 0; i < 9; i++) y1[i] = y[i] + k1[i];
                        bvs_pbpk_rhs_f(y1, pp, iv_r, f1);
                        for (int i = 0; i < 9; i++) r2[i] = dt * f1[i] - 2.0f * k1[i];
                        bvs_pbpk_solve_f(pp, gh, cl_d, r2, k2);
                        int need_be = 0;
                        for (int i = 0; i < 9; i++) {
                            yt[i] = y[i] + 1.5f * k1[i] + 0.5f * k2[i];
                            if (yt[i] < -1e-6f * (ad_b[q] + 1.0f)) need_be = 1;
                        }
                        if (!need_be) {
                            for (int i = 0; i < 9; i++) y[i] = yt[i] > 0.0f ? yt[i] : 0.0f;
                        } else {
                            float hs = 0.5f * dt;
                            for (int sub = 0; sub < 2; sub++) {
                                float clc = y[3] / vk_liv, clp = clc > 0.0f ? clc : 0.0f;
                                float cl_sec = pp[17] + pp[18] / (pp[19] + clp);
                                float fs[9], rs[9], dys[9];
                                bvs_pbpk_rhs_f(y, pp, iv_r, fs);
                                for (int i = 0; i < 9; i++) rs[i] = hs * fs[i];
                                bvs_pbpk_solve_f(pp, hs, cl_sec, rs, dys);
                                for (int i = 0; i < 9; i++) {
                                    y[i] += dys[i];
                                    if (y[i] < 0.0f) y[i] = 0.0f;
                                }
                            }
                        }
                        ad_b[q] += iv_r * dt;
                        float c_now = y[0] / pp[0];
                        auc_b[q] += 0.5f * dt * (cp_b[q] + c_now);
                        if (c_now > cm_b[q]) { cm_b[q] = c_now; tm_b[q] = t_nx; }
                        float ce = ce_b[q] * expk_b[q] + 0.5f * (cp_b[q] + c_now) * omex_b[q];
                        if (ce < 0.0f) ce = 0.0f;
                        ce_b[q] = ce;
                        cp_b[q] = c_now;
                        rat_b[q] = ce > 0.0f ? (ce / pp[22]) : 1e-30f;
                    }
                    vvpowf(rn_b, hg_b, rat_b, &cni);
                    for (uint32_t q = 0u; q < cn; q++) {
                        const float *dp = dos + (size_t)(base + q) * 4u;
                        float ec = ce_b[q] > 0.0f ? (e0 + (dp[3] * rn_b[q]) / (1.0f + rn_b[q])) : e0;
                        ecur_b[q] = ec;
                        if (ec > epk_b[q]) epk_b[q] = ec;
                    }
                }
                for (uint32_t q = 0u; q < cn; q++) {
                    uint32_t b = base + q;
                    const float *pp = pat + (size_t)b * 24u;
                    const float *y = y_b + q * 9u;
                    float a_body = y[0] + y[1] + y[2] + y[3] + y[4] + y[5] + y[6] + y[7];
                    float *so = so_all + (size_t)b * 10u;
                    so[0] = y[0] / pp[0]; so[1] = y[1] / pp[1]; so[2] = y[2];
                    so[3] = y[3] / pp[2]; so[4] = y[4] / pp[3]; so[5] = y[5] / pp[4];
                    so[6] = y[6] / pp[5]; so[7] = y[7] / pp[6]; so[8] = ce_b[q]; so[9] = y[8];
                    float *mo = mo_all + (size_t)b * 8u;
                    mo[0] = cm_b[q]; mo[1] = tm_b[q]; mo[2] = auc_b[q]; mo[3] = ecur_b[q];
                    mo[4] = epk_b[q]; mo[5] = a_body; mo[6] = y[8]; mo[7] = ad_b[q];
                }
            }
        }
    });
    return BM_OK;
}

// ===========================================================================
// CASE 5: biomed.hetero.muscle.f32 (Hill Muscle-Tendon + Box Redundancy QP)
// ===========================================================================

static inline double bvs_hill_fv_d(double vt, double af, double fecc)
{
    if (vt <= -1.0) return 0.0;
    if (vt <= 0.0) return (1.0 + vt) / (1.0 - vt / af);
    double b = (fecc - 1.0) / (1.0 + 1.0 / af);
    return vt > 1.0 ? (1.0 + (fecc - 1.0) / (1.0 + b / vt))
                    : (1.0 + ((fecc - 1.0) * vt) / (vt + b));
}

static inline double bvs_hill_fpe_d(double lt, double kpe, double e0m)
{
    if (lt <= 1.0) return 0.0;
    double x = (kpe * (lt - 1.0)) / e0m;
    if (x > 40.0) x = 40.0;
    return expm1(x) / expm1(kpe);
}

static int bvs_chol_d(uint32_t d, const double h[16][16], double reg,
                      const double rhs[16], double x[16])
{
    double l[16][16];
    for (uint32_t r = 0u; r < d; r++) {
        for (uint32_t c = 0u; c <= r; c++) {
            double s = h[r][c] + (r == c ? reg : 0.0);
            for (uint32_t k = 0u; k < c; k++) s -= l[r][k] * l[c][k];
            if (r == c) {
                if (!(s > 1e-18) || !isfinite(s)) return 0;
                l[r][r] = sqrt(s);
            } else {
                l[r][c] = s / l[c][c];
            }
        }
    }
    double y[16];
    for (uint32_t r = 0u; r < d; r++) {
        double s = rhs[r];
        for (uint32_t k = 0u; k < r; k++) s -= l[r][k] * y[k];
        y[r] = s / l[r][r];
    }
    for (uint32_t rr = d; rr > 0u; rr--) {
        uint32_t r = rr - 1u;
        double s = y[r];
        for (uint32_t k = r + 1u; k < d; k++) s -= l[k][r] * x[k];
        x[r] = s / l[r][r];
    }
    return 1;
}

static void bvs_muscle_ref_d(const bvs_state *s, float *ao, float *fo)
{
    const bm_biomed_muscle_params *p = &s->muscle_p;
    const uint32_t B = p->n_frames, M = p->n_muscles, D = p->n_dofs;
    const float *mus = (const float *)s->in0.contents;
    const float *wts = (const float *)s->in1.contents;
    const float *kin = (const float *)s->in2.contents;
    const float *rma = (const float *)s->in3.contents;
    const float *tqs = (const float *)s->in4.contents;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t f0 = (uint32_t)(((uint64_t)B * t) / BVS_CPU_THREADS);
        uint32_t f1 = (uint32_t)(((uint64_t)B * (t + 1u)) / BVS_CPU_THREADS);
        double sw = 0.0, wt[64], sin_a0[64];
        for (uint32_t m = 0u; m < M; m++) {
            sin_a0[m] = sin((double)mus[m * 8u + 3u]);
            if ((double)wts[m] > sw) sw = (double)wts[m];
        }
        for (uint32_t m = 0u; m < M; m++) wt[m] = (double)wts[m] / sw;
        for (uint32_t f = f0; f < f1; f++) {
            const float *kf = kin + (size_t)f * M * 2u;
            const float *rf = rma + (size_t)f * D * M;
            const float *tf = tqs + (size_t)f * D;
            double fav[64], fp[64], amat[16][64], tnet[16], sa = 0.0;
            for (uint32_t m = 0u; m < M; m++) {
                const float *mp = mus + m * 8u;
                double lt = (double)kf[2u * m] / (double)mp[1];
                double vt = (double)kf[2u * m + 1u] / ((double)mp[2] * (double)mp[1]);
                double dl = (lt - 1.0) / (double)mp[4];
                double fl = exp(-(dl * dl));
                double fv = bvs_hill_fv_d(vt, p->hill_af, mp[5]);
                double fpe = bvs_hill_fpe_d(lt, mp[6], mp[7]);
                double sna = sin_a0[m] / lt; if (sna > 0.99) sna = 0.99;
                double ca = sqrt(1.0 - sna * sna);
                fav[m] = (double)mp[0] * fl * fv * ca;
                fp[m] = (double)mp[0] * fpe * ca;
            }
            for (uint32_t d = 0u; d < D; d++) {
                double tp = 0.0;
                for (uint32_t m = 0u; m < M; m++) {
                    double rdm = (double)rf[d * M + m];
                    tp += rdm * fp[m];
                    double adm = rdm * fav[m];
                    amat[d][m] = adm;
                    if (fabs(adm) > sa) sa = fabs(adm);
                }
                tnet[d] = (double)tf[d] - tp;
            }
            double act[64] = {0};
            if (sa > 0.0) {
                double at[16][64], th[16], tnrm = 0.0, traw2 = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    th[d] = tnet[d] / sa; tnrm += th[d] * th[d];
                    traw2 += (double)tf[d] * (double)tf[d];
                    for (uint32_t m = 0u; m < M; m++) at[d][m] = amat[d][m] / sa;
                }
                tnrm = sqrt(tnrm);
                double g_stop = (0.1 * (double)p->tol * (1.0 + sqrt(traw2))) / sa;
                double g_min = 1e-12 * (1.0 + tnrm);
                if (g_stop < g_min) g_stop = g_min;
                double eps_r = ((double)p->reserve_reg * sw) / (sa * sa);
                double lam[16] = {0};
                for (uint32_t it = 0u; it < p->max_iters; it++) {
                    double z[64], g[16];
                    for (uint32_t d = 0u; d < D; d++) g[d] = -th[d] + eps_r * lam[d];
                    for (uint32_t m = 0u; m < M; m++) {
                        double zm = 0.0;
                        for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                        z[m] = zm;
                        double am = zm / wt[m];
                        if (am < 0.0) am = 0.0;
                        if (am > 1.0) am = 1.0;
                        act[m] = am;
                        for (uint32_t d = 0u; d < D; d++) g[d] += at[d][m] * am;
                    }
                    double gn = 0.0;
                    for (uint32_t d = 0u; d < D; d++) gn += g[d] * g[d];
                    gn = sqrt(gn);
                    if (gn <= g_stop) break;
                    double h[16][16] = {{0}};
                    uint32_t nf = 0u;
                    for (uint32_t m = 0u; m < M; m++) {
                        if (it == 0u || (z[m] > 0.0 && z[m] < wt[m])) {
                            nf++;
                            double iw = 1.0 / wt[m];
                            for (uint32_t r = 0u; r < D; r++) {
                                double ar = at[r][m] * iw;
                                for (uint32_t c = 0u; c <= r; c++) h[r][c] += ar * at[c][m];
                            }
                        }
                    }
                    if (nf == 0u) {
                        for (uint32_t m = 0u; m < M; m++) {
                            double dir = 0.0;
                            for (uint32_t d = 0u; d < D; d++) dir -= at[d][m] * g[d];
                            if ((z[m] <= 0.0 && dir > 0.0) || (z[m] >= wt[m] && dir < 0.0)) {
                                nf++;
                                double iw = 1.0 / wt[m];
                                for (uint32_t r = 0u; r < D; r++) {
                                    double ar = at[r][m] * iw;
                                    for (uint32_t c = 0u; c <= r; c++) h[r][c] += ar * at[c][m];
                                }
                            }
                        }
                    }
                    double ng[16], step[16];
                    for (uint32_t d = 0u; d < D; d++) ng[d] = -g[d];
                    int ok = 0;
                    if (nf > 0u) {
                        double trh = 0.0;
                        for (uint32_t d = 0u; d < D; d++) { h[d][d] += eps_r; trh += h[d][d]; }
                        double reg = 1e-11 * (trh / (double)D + 1e-6);
                        for (int tr = 0; tr < 10 && !ok; tr++) {
                            ok = bvs_chol_d(D, h, reg, ng, step);
                            reg = reg > 1e-12 ? reg * 100.0 : 1e-8;
                        }
                    }
                    if (!ok) for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                    double gtd = 0.0;
                    for (uint32_t d = 0u; d < D; d++) gtd += g[d] * step[d];
                    if (!(gtd < 0.0)) {
                        for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                        gtd = -(gn * gn);
                    }
                    double phi0 = 0.0;
                    for (uint32_t m = 0u; m < M; m++) {
                        if (z[m] >= wt[m]) phi0 += z[m] - 0.5 * wt[m];
                        else if (z[m] > 0.0) phi0 += 0.5 * (z[m] * z[m]) / wt[m];
                    }
                    for (uint32_t d = 0u; d < D; d++) phi0 += -lam[d] * th[d] + 0.5 * eps_r * lam[d] * lam[d];
                    double al = 1.0;
                    for (int ls = 0; ls < 20; ls++) {
                        double phi1 = 0.0;
                        for (uint32_t m = 0u; m < M; m++) {
                            double zm = 0.0;
                            for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * (lam[d] + al * step[d]);
                            if (zm >= wt[m]) phi1 += zm - 0.5 * wt[m];
                            else if (zm > 0.0) phi1 += 0.5 * (zm * zm) / wt[m];
                        }
                        for (uint32_t d = 0u; d < D; d++) {
                            double lt = lam[d] + al * step[d];
                            phi1 += -lt * th[d] + 0.5 * eps_r * lt * lt;
                        }
                        if (phi1 <= phi0 + 1e-4 * al * gtd) break;
                        al *= 0.5;
                    }
                    for (uint32_t d = 0u; d < D; d++) lam[d] += al * step[d];
                }
                for (uint32_t m = 0u; m < M; m++) {
                    double zm = 0.0;
                    for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                    double am = zm / wt[m];
                    if (am < 0.0) am = 0.0;
                    if (am > 1.0) am = 1.0;
                    act[m] = am;
                }
            }
            for (uint32_t m = 0u; m < M; m++) {
                ao[(size_t)f * M + m] = (float)act[m];
                fo[(size_t)f * M + m] = (float)(fav[m] * act[m] + fp[m]);
            }
        }
    });
}

static bm_status bvs_base_muscle_gcd(bvs_state *s, int use_lapack)
{
    const bm_biomed_muscle_params *p = &s->muscle_p;
    const uint32_t B = p->n_frames, M = p->n_muscles, D = p->n_dofs;
    const float *mus = (const float *)s->in0.contents;
    const float *wts = (const float *)s->in1.contents;
    const float *kin = (const float *)s->in2.contents;
    const float *rma = (const float *)s->in3.contents;
    const float *tqs = (const float *)s->in4.contents;
    float *ao = (float *)s->b0.contents;
    float *fo = (float *)s->b1.contents;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
        uint32_t f0 = (uint32_t)(((uint64_t)B * t) / BVS_CPU_THREADS);
        uint32_t f1 = (uint32_t)(((uint64_t)B * (t + 1u)) / BVS_CPU_THREADS);
        float sw = 0.0f, wt[64], sin_a0[64];
        for (uint32_t m = 0u; m < M; m++) {
            sin_a0[m] = sinf(mus[m * 8u + 3u]);
            if (wts[m] > sw) sw = wts[m];
        }
        for (uint32_t m = 0u; m < M; m++) wt[m] = wts[m] / sw;
        float dl2[64], fl_v[64], ca_arg[64], ca_v[64];
        int mi = (int)M;

        for (uint32_t f = f0; f < f1; f++) {
            const float *kf = kin + (size_t)f * M * 2u;
            const float *rf = rma + (size_t)f * D * M;
            const float *tf = tqs + (size_t)f * D;
            float fav[64], fp[64], amat[16][64], tnet[16], sa = 0.0f;
            if (use_lapack) {
                for (uint32_t m = 0u; m < M; m++) {
                    const float *mp = mus + m * 8u;
                    float lt = kf[2u * m] / mp[1];
                    float dl = (lt - 1.0f) / mp[4];
                    dl2[m] = -(dl * dl);
                    float sna = sin_a0[m] / lt; if (sna > 0.99f) sna = 0.99f;
                    ca_arg[m] = 1.0f - sna * sna;
                }
                vvexpf(fl_v, dl2, &mi);
                vvsqrtf(ca_v, ca_arg, &mi);
                for (uint32_t m = 0u; m < M; m++) {
                    const float *mp = mus + m * 8u;
                    float lt = kf[2u * m] / mp[1];
                    float vt = kf[2u * m + 1u] / (mp[2] * mp[1]);
                    float fv = (float)bvs_hill_fv_d(vt, p->hill_af, mp[5]);
                    float fpe = (float)bvs_hill_fpe_d(lt, mp[6], mp[7]);
                    fav[m] = mp[0] * fl_v[m] * fv * ca_v[m];
                    fp[m] = mp[0] * fpe * ca_v[m];
                }
            } else {
                for (uint32_t m = 0u; m < M; m++) {
                    const float *mp = mus + m * 8u;
                    float lt = kf[2u * m] / mp[1];
                    float vt = kf[2u * m + 1u] / (mp[2] * mp[1]);
                    float dl = (lt - 1.0f) / mp[4];
                    float fl = expf(-(dl * dl));
                    float fv = (float)bvs_hill_fv_d(vt, p->hill_af, mp[5]);
                    float fpe = (float)bvs_hill_fpe_d(lt, mp[6], mp[7]);
                    float sna = sin_a0[m] / lt; if (sna > 0.99f) sna = 0.99f;
                    float ca = sqrtf(1.0f - sna * sna);
                    fav[m] = mp[0] * fl * fv * ca;
                    fp[m] = mp[0] * fpe * ca;
                }
            }
            for (uint32_t d = 0u; d < D; d++) {
                float tp = 0.0f;
                for (uint32_t m = 0u; m < M; m++) {
                    float rdm = rf[d * M + m];
                    tp += rdm * fp[m];
                    float adm = rdm * fav[m];
                    amat[d][m] = adm;
                    if (fabsf(adm) > sa) sa = fabsf(adm);
                }
                tnet[d] = tf[d] - tp;
            }
            float act[64] = {0};
            if (sa > 0.0f) {
                float at[16][64], th[16], tnrm = 0.0f, traw2 = 0.0f;
                for (uint32_t d = 0u; d < D; d++) {
                    th[d] = tnet[d] / sa; tnrm += th[d] * th[d];
                    traw2 += tf[d] * tf[d];
                    for (uint32_t m = 0u; m < M; m++) at[d][m] = amat[d][m] / sa;
                }
                tnrm = sqrtf(tnrm);
                float g_stop = (0.1f * p->tol * (1.0f + sqrtf(traw2))) / sa;
                float g_min = 1e-6f * (1.0f + tnrm);
                if (g_stop < g_min) g_stop = g_min;
                float eps_r = (p->reserve_reg * sw) / (sa * sa);
                float lam[16] = {0};
                for (uint32_t it = 0u; it < p->max_iters; it++) {
                    float z[64], g[16];
                    for (uint32_t d = 0u; d < D; d++) g[d] = -th[d] + eps_r * lam[d];
                    for (uint32_t m = 0u; m < M; m++) {
                        float zm = 0.0f;
                        for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                        z[m] = zm;
                        float am = zm / wt[m];
                        if (am < 0.0f) am = 0.0f;
                        if (am > 1.0f) am = 1.0f;
                        act[m] = am;
                        for (uint32_t d = 0u; d < D; d++) g[d] += at[d][m] * am;
                    }
                    float gn = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) gn += g[d] * g[d];
                    gn = sqrtf(gn);
                    if (gn <= g_stop) break;
                    double h[16][16] = {{0}};
                    uint32_t nf = 0u;
                    for (uint32_t m = 0u; m < M; m++) {
                        if (it == 0u || (z[m] > 0.0f && z[m] < wt[m])) {
                            nf++;
                            double iw = 1.0 / (double)wt[m];
                            for (uint32_t r = 0u; r < D; r++) {
                                double ar = (double)at[r][m] * iw;
                                for (uint32_t c = 0u; c <= r; c++) h[r][c] += ar * (double)at[c][m];
                            }
                        }
                    }
                    if (nf == 0u) {
                        for (uint32_t m = 0u; m < M; m++) {
                            float dir = 0.0f;
                            for (uint32_t d = 0u; d < D; d++) dir -= at[d][m] * g[d];
                            if ((z[m] <= 0.0f && dir > 0.0f) || (z[m] >= wt[m] && dir < 0.0f)) {
                                nf++;
                                double iw = 1.0 / (double)wt[m];
                                for (uint32_t r = 0u; r < D; r++) {
                                    double ar = (double)at[r][m] * iw;
                                    for (uint32_t c = 0u; c <= r; c++) h[r][c] += ar * (double)at[c][m];
                                }
                            }
                        }
                    }
                    float step[16];
                    int ok = 0;
                    if (nf > 0u) {
                        double trh = 0.0;
                        for (uint32_t d = 0u; d < D; d++) { h[d][d] += eps_r; trh += h[d][d]; }
                        double reg = 1e-10 * (trh / (double)D + 1e-6);
                        if (use_lapack) {
                            double hc[16 * 16], rhs_d[16];
                            __LAPACK_int dn = (__LAPACK_int)D, nrhs = 1, info = 0;
                            char uplo = 'L';
                            for (int tr = 0; tr < 10 && !ok; tr++) {
                                for (uint32_t c = 0u; c < D; c++) {
                                    rhs_d[c] = -(double)g[c];
                                    for (uint32_t r = c; r < D; r++) {
                                        hc[c * D + r] = h[r][c] + (r == c ? reg : 0.0);
                                    }
                                }
                                dposv_(&uplo, &dn, &nrhs, hc, &dn, rhs_d, &dn, &info);
                                if (info == 0) {
                                    for (uint32_t d = 0u; d < D; d++) step[d] = (float)rhs_d[d];
                                    ok = 1;
                                } else {
                                    reg = reg > 1e-12 ? reg * 100.0 : 1e-8;
                                }
                            }
                        } else {
                            double ng[16], sd[16];
                            for (uint32_t d = 0u; d < D; d++) ng[d] = -(double)g[d];
                            for (int tr = 0; tr < 10 && !ok; tr++) {
                                ok = bvs_chol_d(D, h, reg, ng, sd);
                                if (ok) for (uint32_t d = 0u; d < D; d++) step[d] = (float)sd[d];
                                reg = reg > 1e-12 ? reg * 100.0 : 1e-8;
                            }
                        }
                    }
                    if (!ok) for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                    double gtd = 0.0;
                    for (uint32_t d = 0u; d < D; d++) gtd += (double)g[d] * (double)step[d];
                    if (!(gtd < 0.0)) {
                        for (uint32_t d = 0u; d < D; d++) step[d] = -g[d];
                        gtd = -((double)gn * (double)gn);
                    }
                    double dz[64];
                    for (uint32_t m = 0u; m < M; m++) {
                        double s_dz = 0.0;
                        for (uint32_t d = 0u; d < D; d++) s_dz += (double)at[d][m] * (double)step[d];
                        dz[m] = s_dz;
                    }
                    double lin_d = 0.0, quad_d = 0.0;
                    for (uint32_t d = 0u; d < D; d++) {
                        lin_d += -(double)step[d] * (double)th[d] + (double)eps_r * (double)lam[d] * (double)step[d];
                        quad_d += 0.5 * (double)eps_r * (double)step[d] * (double)step[d];
                    }
                    double al = 1.0;
                    for (int ls = 0; ls < 20; ls++) {
                        double dphi = al * lin_d + al * al * quad_d;
                        for (uint32_t m = 0u; m < M; m++) {
                            double z0 = (double)z[m], adz = al * dz[m], z1 = z0 + adz, wm = (double)wt[m];
                            if (z0 > 0.0 && z0 < wm && z1 > 0.0 && z1 < wm) {
                                dphi += adz * (0.5 * (z0 + z1)) / wm;
                            } else if (z0 >= wm && z1 >= wm) {
                                dphi += adz;
                            } else if (!(z0 <= 0.0 && z1 <= 0.0)) {
                                double p0 = z0 >= wm ? (z0 - 0.5 * wm) : (z0 > 0.0 ? 0.5 * z0 * z0 / wm : 0.0);
                                double p1 = z1 >= wm ? (z1 - 0.5 * wm) : (z1 > 0.0 ? 0.5 * z1 * z1 / wm : 0.0);
                                dphi += (p1 - p0);
                            }
                        }
                        if (dphi <= 1e-4 * al * gtd) break;
                        al *= 0.5;
                    }
                    for (uint32_t d = 0u; d < D; d++) lam[d] += (float)(al * (double)step[d]);
                }
                for (uint32_t m = 0u; m < M; m++) {
                    float zm = 0.0f;
                    for (uint32_t d = 0u; d < D; d++) zm += at[d][m] * lam[d];
                    float am = zm / wt[m];
                    if (am < 0.0f) am = 0.0f;
                    if (am > 1.0f) am = 1.0f;
                    act[m] = am;
                }
            }
            for (uint32_t m = 0u; m < M; m++) {
                ao[(size_t)f * M + m] = act[m];
                fo[(size_t)f * M + m] = fav[m] * act[m] + fp[m];
            }
        }
    });
    return BM_OK;
}

// ===========================================================================
// CASE 6: gpu.biomed.bioheat.f32 (3D Pennes Bio-Heat, Stasis & Arrhenius)
// ===========================================================================

static inline double bvs_hk_d(double a, double b)
{
    return a * (b / (0.5 * a + 0.5 * b));
}

static inline float bvs_hk_f(float a, float b)
{
    return a * (b / (0.5f * a + 0.5f * b));
}

static inline double bvs_phi1_d(double x)
{
    if (x < 1e-5) return 1.0 - 0.5 * x + (x * x) / 6.0;
    return -expm1(-x) / x;
}

static void bvs_bioheat_ref_d(const bvs_state *s, float *to, float *dmgo,
                              float *cemo)
{
    const bm_biomed_bioheat_params *p = &s->heat_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t pl = (size_t)nx * ny, N = pl * nz;
    const float *ti = (const float *)s->in0.contents;
    const float *ki = (const float *)s->in1.contents;
    const float *oi = (const float *)s->in2.contents;
    const float *qi = (const float *)s->in3.contents;
    double *tc = (double *)malloc(N * sizeof(double));
    double *tn = (double *)malloc(N * sizeof(double));
    double *dm = (double *)calloc(N, sizeof(double));
    double *cm = (double *)calloc(N, sizeof(double));
    for (size_t i = 0u; i < N; i++) tc[i] = (double)ti[i];

    const double dx2 = (double)p->dx * p->dx, dy2 = (double)p->dy * p->dy;
    const double dz2 = (double)p->dz * p->dz, dt = p->dt;
    const double rc = p->rho_c, rbcb = p->rho_b_cb, ta = p->t_arterial;
    const double qm = p->q_met, bs = p->stasis_beta;
    const double log_a = log((double)p->arrh_a), ear = (double)p->arrh_ea / (double)p->gas_r;
    const double koff = p->temp_kelvin_offset;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const double *tsrc = tc;
        double *tdst = tn;
        dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t zb = (uint32_t)(((uint64_t)nz * t) / BVS_CPU_THREADS);
            uint32_t ze = (uint32_t)(((uint64_t)nz * (t + 1u)) / BVS_CPU_THREADS);
            for (uint32_t z = zb; z < ze; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t row = (size_t)z * pl + (size_t)y * nx;
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t idx = row + x;
                        double t0 = tsrc[idx], k0 = (double)ki[idx];
                        double fxp = x + 1u < nx ? bvs_hk_d(k0, ki[idx + 1u]) * (tsrc[idx + 1u] - t0) : 0.0;
                        double fxm = x > 0u ? bvs_hk_d(k0, ki[idx - 1u]) * (t0 - tsrc[idx - 1u]) : 0.0;
                        double fyp = y + 1u < ny ? bvs_hk_d(k0, ki[idx + nx]) * (tsrc[idx + nx] - t0) : 0.0;
                        double fym = y > 0u ? bvs_hk_d(k0, ki[idx - nx]) * (t0 - tsrc[idx - nx]) : 0.0;
                        double fzp = z + 1u < nz ? bvs_hk_d(k0, ki[idx + pl]) * (tsrc[idx + pl] - t0) : 0.0;
                        double fzm = z > 0u ? bvs_hk_d(k0, ki[idx - pl]) * (t0 - tsrc[idx - pl]) : 0.0;
                        double divk = (fxp - fxm) / dx2 + (fyp - fym) / dy2 + (fzp - fzm) / dz2;
                        double we = (double)oi[idx] * exp(-bs * dm[idx]);
                        double gam = (we * rbcb) / rc;
                        double sh = (divk + qm + (double)qi[idx]) / rc;
                        double ze_v = gam * dt;
                        double t1 = ze_v > 0.0 ? (ta + (t0 - ta) * exp(-ze_v) + sh * dt * bvs_phi1_d(ze_v))
                                               : (t0 + sh * dt);
                        double tk = 0.5 * (t0 + t1) + koff;
                        double ex = log_a - ear / tk;
                        if (ex > -88.0) dm[idx] += dt * exp(ex);
                        double tc_v = tk - 273.15;
                        double ce_e = (tc_v - 43.0) * (tc_v >= 43.0 ? BVS_LN2 : BVS_LN4);
                        if (ce_e > -88.0) cm[idx] += (dt / 60.0) * exp(ce_e);
                        tdst[idx] = t1;
                    }
                }
            }
        });
        double *tmp = tc; tc = tn; tn = tmp;
    }
    for (size_t i = 0u; i < N; i++) {
        to[i] = (float)tc[i];
        dmgo[i] = (float)dm[i];
        cemo[i] = (float)cm[i];
    }
    free(tc); free(tn); free(dm); free(cm);
}

static bm_status bvs_base_bioheat_gcd(bvs_state *s, int use_vforce)
{
    const bm_biomed_bioheat_params *p = &s->heat_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t pl = (size_t)nx * ny, N = pl * nz;
    const float *ti = (const float *)s->in0.contents;
    const float *ki = (const float *)s->in1.contents;
    const float *oi = (const float *)s->in2.contents;
    const float *qi = (const float *)s->in3.contents;
    float *tc = s->aux0, *tn = s->aux1, *dm = s->aux2, *cm = s->aux3;
    memcpy(tc, ti, N * sizeof(float));
    memset(dm, 0, N * sizeof(float));
    memset(cm, 0, N * sizeof(float));

    const float dx2 = p->dx * p->dx, dy2 = p->dy * p->dy, dz2 = p->dz * p->dz;
    const float dt = p->dt, rc = p->rho_c, rbcb = p->rho_b_cb, ta = p->t_arterial;
    const float qm = p->q_met, bs = p->stasis_beta;
    const float log_a = (float)log((double)p->arrh_a);
    const float ear = (float)((double)p->arrh_ea / (double)p->gas_r);
    const float koff = p->temp_kelvin_offset;
    const float dt60 = dt / 60.0f;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        const float *tsrc = tc;
        float *tdst = tn;
        dispatch_apply(BVS_CPU_THREADS, dq, ^(size_t t) {
            uint32_t zb = (uint32_t)(((uint64_t)nz * t) / BVS_CPU_THREADS);
            uint32_t ze = (uint32_t)(((uint64_t)nz * (t + 1u)) / BVS_CPU_THREADS);
            if (!use_vforce) {
                for (uint32_t z = zb; z < ze; z++) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        size_t row = (size_t)z * pl + (size_t)y * nx;
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t idx = row + x;
                            float t0 = tsrc[idx], k0 = ki[idx];
                            float fxp = x + 1u < nx ? bvs_hk_f(k0, ki[idx + 1u]) * (tsrc[idx + 1u] - t0) : 0.0f;
                            float fxm = x > 0u ? bvs_hk_f(k0, ki[idx - 1u]) * (t0 - tsrc[idx - 1u]) : 0.0f;
                            float fyp = y + 1u < ny ? bvs_hk_f(k0, ki[idx + nx]) * (tsrc[idx + nx] - t0) : 0.0f;
                            float fym = y > 0u ? bvs_hk_f(k0, ki[idx - nx]) * (t0 - tsrc[idx - nx]) : 0.0f;
                            float fzp = z + 1u < nz ? bvs_hk_f(k0, ki[idx + pl]) * (tsrc[idx + pl] - t0) : 0.0f;
                            float fzm = z > 0u ? bvs_hk_f(k0, ki[idx - pl]) * (t0 - tsrc[idx - pl]) : 0.0f;
                            float divk = (fxp - fxm) / dx2 + (fyp - fym) / dy2 + (fzp - fzm) / dz2;
                            float we = oi[idx] * expf(-bs * dm[idx]);
                            float gam = (we * rbcb) / rc;
                            float sh = (divk + qm + qi[idx]) / rc;
                            float ze_v = gam * dt;
                            float t1;
                            if (ze_v > 0.0f) {
                                float ez = expf(-ze_v);
                                float phi = ze_v < 1e-4f ? (1.0f - 0.5f * ze_v + (ze_v * ze_v) / 6.0f)
                                                         : (-expm1f(-ze_v) / ze_v);
                                t1 = ta + (t0 - ta) * ez + sh * dt * phi;
                            } else {
                                t1 = t0 + sh * dt;
                            }
                            float tk = 0.5f * (t0 + t1) + koff;
                            float ex = log_a - ear / tk;
                            if (ex > -88.0f) dm[idx] += dt * expf(ex);
                            float tc_v = tk - 273.15f;
                            float ce_e = (tc_v - 43.0f) * (tc_v >= 43.0f ? (float)BVS_LN2 : (float)BVS_LN4);
                            if (ce_e > -88.0f) cm[idx] += dt60 * expf(ce_e);
                            tdst[idx] = t1;
                        }
                    }
                }
            } else {
                // Accelerate vForce row-batched vvexpf + vvexpm1f
                float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
                float *arg0 = ws, *out0 = ws + nx;
                float *arg1 = ws + 2u * nx, *out1 = ws + 3u * nx;
                float *arg2 = ws + 4u * nx, *out2 = ws + 5u * nx;
                float *div_b = ws + 6u * nx, *ze_b = ws + 7u * nx;
                int nxi = (int)nx;
                for (uint32_t z = zb; z < ze; z++) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        size_t row = (size_t)z * pl + (size_t)y * nx;
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t idx = row + x;
                            float t0 = tsrc[idx], k0 = ki[idx];
                            float fxp = x + 1u < nx ? bvs_hk_f(k0, ki[idx + 1u]) * (tsrc[idx + 1u] - t0) : 0.0f;
                            float fxm = x > 0u ? bvs_hk_f(k0, ki[idx - 1u]) * (t0 - tsrc[idx - 1u]) : 0.0f;
                            float fyp = y + 1u < ny ? bvs_hk_f(k0, ki[idx + nx]) * (tsrc[idx + nx] - t0) : 0.0f;
                            float fym = y > 0u ? bvs_hk_f(k0, ki[idx - nx]) * (t0 - tsrc[idx - nx]) : 0.0f;
                            float fzp = z + 1u < nz ? bvs_hk_f(k0, ki[idx + pl]) * (tsrc[idx + pl] - t0) : 0.0f;
                            float fzm = z > 0u ? bvs_hk_f(k0, ki[idx - pl]) * (t0 - tsrc[idx - pl]) : 0.0f;
                            div_b[x] = (fxp - fxm) / dx2 + (fyp - fym) / dy2 + (fzp - fzm) / dz2;
                            arg0[x] = -bs * dm[idx];
                        }
                        vvexpf(out0, arg0, &nxi);
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t idx = row + x;
                            float ze_v = ((oi[idx] * out0[x] * rbcb) / rc) * dt;
                            ze_b[x] = ze_v;
                            arg1[x] = -ze_v;
                        }
                        vvexpm1f(out1, arg1, &nxi);
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t idx = row + x;
                            float t0 = tsrc[idx];
                            float ze_v = ze_b[x];
                            float sh = (div_b[x] + qm + qi[idx]) / rc;
                            float t1;
                            if (ze_v > 1e-4f) {
                                t1 = ta + (t0 - ta) * (1.0f + out1[x]) + sh * dt * (-out1[x] / ze_v);
                            } else {
                                float phi = 1.0f - 0.5f * ze_v + (ze_v * ze_v) / 6.0f;
                                t1 = ta + (t0 - ta) * (1.0f + out1[x]) + sh * dt * phi;
                            }
                            tdst[idx] = t1;
                            float tk = 0.5f * (t0 + t1) + koff;
                            float ex = log_a - ear / tk;
                            arg0[x] = ex > -88.0f ? ex : -88.0f;
                            float tc_v = tk - 273.15f;
                            float ce_e = (tc_v - 43.0f) * (tc_v >= 43.0f ? (float)BVS_LN2 : (float)BVS_LN4);
                            arg2[x] = ce_e > -88.0f ? ce_e : -88.0f;
                        }
                        vvexpf(out0, arg0, &nxi);
                        vvexpf(out2, arg2, &nxi);
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t idx = row + x;
                            if (arg0[x] > -87.5f) dm[idx] += dt * out0[x];
                            if (arg2[x] > -87.5f) cm[idx] += dt60 * out2[x];
                        }
                    }
                }
            }
        });
        float *tmp = tc; tc = tn; tn = tmp;
    }
    memcpy(s->b0.contents, tc, N * sizeof(float));
    memcpy(s->b1.contents, dm, N * sizeof(float));
    memcpy(s->b2.contents, cm, N * sizeof(float));
    return BM_OK;
}

static MPSGraphTensor *bvs_mps_bioheat_dir_flux(MPSGraph *g, MPSGraphTensor *t,
                                                MPSGraphTensor *k,
                                                NSInteger axis, NSInteger len,
                                                float inv_d2)
{
    MPSGraphTensor *tp = bvs_mps_shift_neumann(g, t, axis, len, 1);
    MPSGraphTensor *tm = bvs_mps_shift_neumann(g, t, axis, len, -1);
    MPSGraphTensor *kp = bvs_mps_shift_neumann(g, k, axis, len, 1);
    MPSGraphTensor *km = bvs_mps_shift_neumann(g, k, axis, len, -1);
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hkp = [g multiplicationWithPrimaryTensor:k
                                             secondaryTensor:[g divisionWithPrimaryTensor:kp
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:k secondaryTensor:kp name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *hkm = [g multiplicationWithPrimaryTensor:k
                                             secondaryTensor:[g divisionWithPrimaryTensor:km
                                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:k secondaryTensor:km name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fp = [g multiplicationWithPrimaryTensor:hkp secondaryTensor:[g subtractionWithPrimaryTensor:tp secondaryTensor:t name:nil] name:nil];
    MPSGraphTensor *fm = [g multiplicationWithPrimaryTensor:hkm secondaryTensor:[g subtractionWithPrimaryTensor:t secondaryTensor:tm name:nil] name:nil];
    return [g multiplicationWithPrimaryTensor:[g constantWithScalar:inv_d2 dataType:MPSDataTypeFloat32]
                              secondaryTensor:[g subtractionWithPrimaryTensor:fp secondaryTensor:fm name:nil] name:nil];
}

static int bvs_build_mps_bioheat(bvs_state *s)
{
    const bm_biomed_bioheat_params *p = &s->heat_p;
    size_t N = (size_t)p->nx * p->ny * p->nz;
    NSArray<NSNumber *> *sh = @[@(p->nz), @(p->ny), @(p->nx)];
    for (int i = 0; i < 6; i++) {
        s->mtmp[i] = bvs_alloc_shared(N * 4u);
        if (!s->mtmp[i]) return 0;
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *t0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"t"];
    MPSGraphTensor *d0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"d"];
    MPSGraphTensor *c0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *k = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"k"];
    MPSGraphTensor *o = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"o"];
    MPSGraphTensor *q = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"q"];

    #define SC(val) [g constantWithScalar:(val) dataType:MPSDataTypeFloat32]
    #define ADD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define SUB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define MUL(a, b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
    #define DIV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]

    MPSGraphTensor *dx = bvs_mps_bioheat_dir_flux(g, t0, k, 2, (NSInteger)p->nx, 1.0f / (p->dx * p->dx));
    MPSGraphTensor *dy = bvs_mps_bioheat_dir_flux(g, t0, k, 1, (NSInteger)p->ny, 1.0f / (p->dy * p->dy));
    MPSGraphTensor *dz = bvs_mps_bioheat_dir_flux(g, t0, k, 0, (NSInteger)p->nz, 1.0f / (p->dz * p->dz));
    MPSGraphTensor *divk = ADD(ADD(dx, dy), dz);
    MPSGraphTensor *we = MUL(o, [g exponentWithTensor:MUL(SC(-p->stasis_beta), d0) name:nil]);
    MPSGraphTensor *ze = MUL(we, SC((double)p->rho_b_cb * (double)p->dt / (double)p->rho_c));
    MPSGraphTensor *ez = [g exponentWithTensor:MUL(SC(-1.0), ze) name:nil];
    MPSGraphTensor *small = [g lessThanWithPrimaryTensor:ze secondaryTensor:SC(1e-4) name:nil];
    MPSGraphTensor *phi_sm = ADD(SUB(SC(1.0), MUL(SC(0.5), ze)), MUL(SC(1.0 / 6.0), MUL(ze, ze)));
    MPSGraphTensor *phi_lg = DIV(SUB(SC(1.0), ez), [g maximumWithPrimaryTensor:ze secondaryTensor:SC(1e-6) name:nil]);
    MPSGraphTensor *phi = [g selectWithPredicateTensor:small truePredicateTensor:phi_sm falsePredicateTensor:phi_lg name:nil];
    MPSGraphTensor *sh_v = MUL(ADD(ADD(divk, SC(p->q_met)), q), SC((double)p->dt / (double)p->rho_c));
    MPSGraphTensor *t1 = ADD(ADD(SC(p->t_arterial), MUL(SUB(t0, SC(p->t_arterial)), ez)), MUL(sh_v, phi));

    MPSGraphTensor *tk = ADD(MUL(SC(0.5), ADD(t0, t1)), SC(p->temp_kelvin_offset));
    double log_a = log((double)p->arrh_a), ear = (double)p->arrh_ea / (double)p->gas_r;
    MPSGraphTensor *ex_a = SUB(SC(log_a), DIV(SC(ear), tk));
    MPSGraphTensor *a_act = [g greaterThanWithPrimaryTensor:ex_a secondaryTensor:SC(-88.0) name:nil];
    MPSGraphTensor *ex_ac = [g maximumWithPrimaryTensor:ex_a secondaryTensor:SC(-88.0) name:nil];
    MPSGraphTensor *dd = [g selectWithPredicateTensor:a_act truePredicateTensor:MUL(SC(p->dt), [g exponentWithTensor:ex_ac name:nil]) falsePredicateTensor:SC(0.0) name:nil];
    MPSGraphTensor *d1 = ADD(d0, dd);

    MPSGraphTensor *tc_v = SUB(tk, SC(273.15));
    MPSGraphTensor *hi43 = [g greaterThanOrEqualToWithPrimaryTensor:tc_v secondaryTensor:SC(43.0) name:nil];
    MPSGraphTensor *lnr = [g selectWithPredicateTensor:hi43 truePredicateTensor:SC(BVS_LN2) falsePredicateTensor:SC(BVS_LN4) name:nil];
    MPSGraphTensor *ce_e = MUL(SUB(tc_v, SC(43.0)), lnr);
    MPSGraphTensor *c_act = [g greaterThanWithPrimaryTensor:ce_e secondaryTensor:SC(-88.0) name:nil];
    MPSGraphTensor *ce_ec = [g maximumWithPrimaryTensor:ce_e secondaryTensor:SC(-88.0) name:nil];
    MPSGraphTensor *dc = [g selectWithPredicateTensor:c_act truePredicateTensor:MUL(SC((double)p->dt / 60.0), [g exponentWithTensor:ce_ec name:nil]) falsePredicateTensor:SC(0.0) name:nil];
    MPSGraphTensor *c1 = ADD(c0, dc);

    #undef SC
    #undef ADD
    #undef SUB
    #undef MUL
    #undef DIV

    MPSGraphShapedType *ts = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!bvs_bundle_compile(&s->mb0, g, @[t0, d0, c0, k, o, q],
                            @[ts, ts, ts, ts, ts, ts], @[t1, d1, c1])) return 0;

    MPSGraphTensorData *td_t0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_d0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[3] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_d1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[4] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[5] shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_k = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_o = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_q = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in3 shape:sh dataType:MPSDataTypeFloat32];
    bvs_args_build(&s->mb0, @[td_t0, td_d0, td_c0, td_k, td_o, td_q], @[td_t1, td_d1, td_c1], &s->ma0);
    bvs_args_build(&s->mb0, @[td_t1, td_d1, td_c1, td_k, td_o, td_q], @[td_t0, td_d0, td_c0], &s->ma1);
    return 1;
}

static bm_status bvs_base_bioheat_mps(bvs_state *s, bvs_cand c)
{
    const bm_biomed_bioheat_params *p = &s->heat_p;
    size_t nb = (size_t)p->nx * p->ny * p->nz * sizeof(float);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_bvs_q];
    id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
    [bl0 copyFromBuffer:s->in0 sourceOffset:0u toBuffer:s->mtmp[0] destinationOffset:0u size:nb];
    [bl0 fillBuffer:s->mtmp[1] range:NSMakeRange(0u, nb) value:0u];
    [bl0 fillBuffer:s->mtmp[2] range:NSMakeRange(0u, nb) value:0u];
    [bl0 endEncoding];
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        bvs_encode_mps(mcb, &s->mb0, (step & 1u) ? &s->ma1 : &s->ma0, c);
    }
    id<MTLBuffer> ft = (p->n_steps & 1u) ? s->mtmp[3] : s->mtmp[0];
    id<MTLBuffer> fd = (p->n_steps & 1u) ? s->mtmp[4] : s->mtmp[1];
    id<MTLBuffer> fc = (p->n_steps & 1u) ? s->mtmp[5] : s->mtmp[2];
    id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
    [bl1 copyFromBuffer:ft sourceOffset:0u toBuffer:s->b0 destinationOffset:0u size:nb];
    [bl1 copyFromBuffer:fd sourceOffset:0u toBuffer:s->b1 destinationOffset:0u size:nb];
    [bl1 copyFromBuffer:fc sourceOffset:0u toBuffer:s->b2 destinationOffset:0u size:nb];
    [bl1 endEncoding];
    return bvs_wait_mps_cb(mcb);
}

// ===========================================================================
// Common Runner, Corruption, Verification, Sampling & Prepare
// ===========================================================================

static bm_status bvs_run_ours_once(bvs_state *s)
{
    switch (s->kind) {
    case BVS_CARDIAC:
        return bm_gpu_biomed_cardiac_f32(
            s->ctx, bvs_buf(s->in0), bvs_buf(s->in1), bvs_null(),
            bvs_buf(s->in2), bvs_buf(s->o0), bvs_buf(s->o1), bvs_null(),
            bvs_null(), &s->cardiac_p, NULL);
    case BVS_HEMODYN:
        return bm_gpu_biomed_hemodyn_f32(
            s->ctx, bvs_buf(s->in0), bvs_buf(s->in1), bvs_buf(s->in2),
            bvs_null(), bvs_null(), bvs_buf(s->o0), bvs_buf(s->o1),
            bvs_buf(s->o2), bvs_null(), bvs_null(), &s->hemo_p, NULL);
    case BVS_HGO:
        return bm_gpu_biomed_hgo_f32(
            s->ctx, bvs_buf(s->in0), bvs_null(), bvs_buf(s->o0), bvs_buf(s->o1),
            bvs_null(), bvs_null(), bvs_buf(s->o2), &s->hgo_p, NULL);
    case BVS_PBPK:
        return bm_gpu_biomed_pbpk_f32(
            s->ctx, bvs_buf(s->in0), bvs_buf(s->in1), bvs_null(),
            bvs_buf(s->o0), bvs_buf(s->o1), bvs_null(), bvs_null(),
            &s->pbpk_p, NULL);
    case BVS_MUSCLE:
        return bm_gpu_biomed_muscle_f32(
            s->ctx, bvs_buf(s->in0), bvs_buf(s->in1), bvs_buf(s->in2),
            bvs_buf(s->in3), bvs_buf(s->in4), bvs_buf(s->o0), bvs_buf(s->o1),
            bvs_null(), bvs_null(), &s->muscle_p, NULL);
    case BVS_BIOHEAT:
        return bm_gpu_biomed_bioheat_f32(
            s->ctx, bvs_buf(s->in0), bvs_buf(s->in1), bvs_buf(s->in2),
            bvs_buf(s->in3), bvs_null(), bvs_buf(s->o0), bvs_buf(s->o1),
            bvs_buf(s->o2), &s->heat_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status bvs_run_base_once(bvs_state *s, bvs_cand c)
{
    int is_mps = (c == BC_MPSG_EXL1 || c == BC_MPSG_EXL0 ||
                  c == BC_MPSG_L1 || c == BC_MPSG_L0);
    switch (s->kind) {
    case BVS_CARDIAC:
        return is_mps ? bvs_base_cardiac_mps(s, c)
                      : bvs_base_cardiac_gcd(s, c == BC_VFORCE_10C);
    case BVS_HEMODYN:
        return is_mps ? bvs_base_hemo_mps(s, c)
                      : bvs_base_hemo_gcd(s, c == BC_VFORCE_10C);
    case BVS_HGO:
        return is_mps ? bvs_base_hgo_mps(s, c)
                      : bvs_base_hgo_gcd(s, c == BC_VFORCE_10C);
    case BVS_PBPK:
        return bvs_base_pbpk_gcd(s, c == BC_VFORCE_10C);
    case BVS_MUSCLE:
        return bvs_base_muscle_gcd(s, c == BC_LAPACK_10C);
    case BVS_BIOHEAT:
        return is_mps ? bvs_base_bioheat_mps(s, c)
                      : bvs_base_bioheat_gcd(s, c == BC_VFORCE_10C);
    }
    return BM_ERR_ARG;
}

static void bvs_corrupt_side(bvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int bvs_verify_side(const bvs_state *s, int side, char *note,
                           size_t note_sz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents);
    const float *p2 = (s->o2 != nil)
                          ? (const float *)((side == VS_OURS) ? s->o2.contents : s->b2.contents)
                          : NULL;
    if (!bvs_all_finite(p0, s->ref0_n) || !bvs_all_finite(p1, s->ref1_n) ||
        (p2 != NULL && !bvs_all_finite(p2, s->ref2_n))) {
        snprintf(note, note_sz, "non-finite output");
        return 0;
    }
    double e0 = bvs_rel_l2(p0, s->ref0, s->ref0_n);
    double e1 = bvs_rel_l2(p1, s->ref1, s->ref1_n);
    double e2 = p2 != NULL ? bvs_rel_l2(p2, s->ref2, s->ref2_n) : 0.0;
    double tol = 1e-3;
    if (s->kind == BVS_CARDIAC || s->kind == BVS_BIOHEAT) tol = 5e-4;
    else if (s->kind == BVS_HGO) tol = 5e-4;
    else if (s->kind == BVS_HEMODYN) tol = 1e-3;
    else if (s->kind == BVS_PBPK) tol = 1e-3;
    else if (s->kind == BVS_MUSCLE) tol = 1e-3;

    int pass = isfinite(e0) && isfinite(e1) && isfinite(e2) &&
               e0 <= tol && e1 <= tol && e2 <= tol;
    if (p2 != NULL) {
        snprintf(note, note_sz, "relL2=%.2e/%.2e/%.2e (tol=%.0e)", e0, e1, e2, tol);
    } else {
        snprintf(note, note_sz, "relL2=%.2e/%.2e (tol=%.0e)", e0, e1, tol);
    }
    return pass;
}

static bm_status bvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    bvs_state *s = (bvs_state *)state;
    @autoreleasepool {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0u; i < calls; i++) {
            bm_status st = (side == VS_OURS) ? bvs_run_ours_once(s)
                                             : bvs_run_base_once(s, s->best_cand);
            if (st != BM_OK) return st;
        }
        *ns = bm_cpu_now_ns() - t0;
    }
    return BM_OK;
}

static int bvs_match_case(const char *name, bvs_kind *kind, int *exp_dims,
                          bm_biomed_mode *mode)
{
    if (strcmp(name, "gpu.biomed.cardiac.f32") == 0) {
        *kind = BVS_CARDIAC; *exp_dims = 4; *mode = BM_BIOMED_GPU; return 1;
    }
    if (strcmp(name, "gpu.biomed.hemodyn.f32") == 0) {
        *kind = BVS_HEMODYN; *exp_dims = 3; *mode = BM_BIOMED_GPU; return 1;
    }
    if (strcmp(name, "biomed.hetero.hgo.f32") == 0) {
        *kind = BVS_HGO; *exp_dims = 1; *mode = BM_BIOMED_HETERO; return 1;
    }
    if (strcmp(name, "biomed.hetero.pbpk.f32") == 0) {
        *kind = BVS_PBPK; *exp_dims = 2; *mode = BM_BIOMED_HETERO; return 1;
    }
    if (strcmp(name, "biomed.hetero.muscle.f32") == 0) {
        *kind = BVS_MUSCLE; *exp_dims = 3; *mode = BM_BIOMED_HETERO; return 1;
    }
    if (strcmp(name, "gpu.biomed.bioheat.f32") == 0) {
        *kind = BVS_BIOHEAT; *exp_dims = 4; *mode = BM_BIOMED_GPU; return 1;
    }
    return 0;
}

bm_status vs_biomed_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    bvs_kind kind;
    int exp_dims = 0;
    bm_biomed_mode mode = BM_BIOMED_GPU;
    if (!bvs_match_case(request->name, &kind, &exp_dims, &mode)) {
        snprintf(message, message_size, "unknown biomed case '%s'", request->name);
        return BM_ERR_ARG;
    }
    if (request->dim_count != exp_dims) {
        snprintf(message, message_size, "%s wants %d dimension(s)",
                 request->name, exp_dims);
        return BM_ERR_ARG;
    }
    for (int d = 0; d < exp_dims; d++) {
        if (request->dims[d] == 0ull || request->dims[d] >= (uint64_t)UINT32_MAX) {
            snprintf(message, message_size, "dimension out of uint32 range");
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        bm_status st = bvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        bvs_state *s = (bvs_state *)calloc(1u, sizeof(bvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_biomed_create((__bridge void *)g_bvs_dev,
                                  (__bridge void *)g_bvs_q, mode, &s->ctx,
                                  message, message_size);
        if (st != BM_OK) { bvs_release(s); return st; }

        bvs_cand cands[BVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;
        uint64_t seed = 185000ull + (uint64_t)kind * 997ull;

        if (kind == BVS_CARDIAC) {
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nz = (uint32_t)request->dims[2];
            uint32_t ns = (uint32_t)request->dims[3];
            s->cardiac_p = bm_biomed_cardiac_params_default(nx, ny, nz, ns, 0.125f, 0.01f);
            s->cardiac_p.d_par = 0.20f;
            s->cardiac_p.d_perp = 0.05f;
            s->cardiac_p.stim_start = 0.0f;
            s->cardiac_p.stim_end = 1e6f;
            st = bm_biomed_cardiac_params_check(&s->cardiac_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "cardiac dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t N = (uint64_t)nx * ny * nz;
            uint64_t nb = N * 4ull;
            if (17ull * nb > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "cardiac exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)nb);
            s->in1 = bvs_alloc_shared((size_t)nb);
            s->in2 = bvs_alloc_shared((size_t)nb);
            s->o0 = bvs_alloc_shared((size_t)nb);
            s->o1 = bvs_alloc_shared((size_t)nb);
            s->b0 = bvs_alloc_shared((size_t)nb);
            s->b1 = bvs_alloc_shared((size_t)nb);
            s->aux0 = (float *)malloc((size_t)nb);
            s->aux1 = (float *)malloc((size_t)nb);
            s->aux2 = (float *)malloc((size_t)nb);
            s->aux3 = (float *)malloc((size_t)nb);
            s->ws_stride = (size_t)2u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)nb);
            s->ref1 = (float *)malloc((size_t)nb);
            s->ref0_n = (size_t)N; s->ref1_n = (size_t)N;
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->aux0 || !s->aux1 || !s->aux2 || !s->aux3 || !s->ws_base || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *vi = (float *)s->in0.contents, *wi = (float *)s->in1.contents, *si = (float *)s->in2.contents;
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t idx = ((size_t)z * ny + y) * nx + x;
                        double r2 = (double)(x * x + y * y + z * z);
                        vi[idx] = (float)(0.85 * exp(-r2 / 36.0));
                        wi[idx] = (float)(0.05 * exp(-r2 / 64.0));
                        si[idx] = (x < 6u && y < 6u && z < 4u) ? 0.6f : 0.0f;
                    }
                }
            }
            bvs_cardiac_ref_d(s, s->ref0, s->ref1);
            if (bvs_build_mps_cardiac(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(5ull * nb) * (double)ns;
            flops = (double)N * (double)ns * 52.0;
        } else if (kind == BVS_HEMODYN) {
            uint32_t nv = (uint32_t)request->dims[0];
            uint32_t nc = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2];
            s->hemo_p = bm_biomed_hemodyn_params_default(nv, nc, ns, 0.01f, 5e-4f);
            st = bm_biomed_hemodyn_params_check(&s->hemo_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "hemodyn dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_ves = (uint64_t)nv * 8ull * 4ull;
            uint64_t b_vc = (uint64_t)nv * nc * 4ull;
            if (b_ves + 15ull * b_vc > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "hemodyn exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)b_ves);
            s->in1 = bvs_alloc_shared((size_t)b_vc);
            s->in2 = bvs_alloc_shared((size_t)b_vc);
            s->o0 = bvs_alloc_shared((size_t)b_vc);
            s->o1 = bvs_alloc_shared((size_t)b_vc);
            s->o2 = bvs_alloc_shared((size_t)b_vc);
            s->b0 = bvs_alloc_shared((size_t)b_vc);
            s->b1 = bvs_alloc_shared((size_t)b_vc);
            s->b2 = bvs_alloc_shared((size_t)b_vc);
            s->ws_stride = (size_t)10u * nc * sizeof(float) + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b_vc);
            s->ref1 = (float *)malloc((size_t)b_vc);
            s->ref2 = (float *)malloc((size_t)b_vc);
            s->ref0_n = (size_t)nv * nc; s->ref1_n = (size_t)nv * nc; s->ref2_n = (size_t)nv * nc;
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ws_base || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *ves = (float *)s->in0.contents, *ain = (float *)s->in1.contents, *qin = (float *)s->in2.contents;
            for (uint32_t v = 0u; v < nv; v++) {
                float a0 = (float)(2.5e-4 + 2.0e-4 * bvs_u01(&seed));
                float beta = (float)(1.2e6 + 1.0e6 * bvs_u01(&seed));
                ves[v * 8u + 0u] = a0;
                ves[v * 8u + 1u] = beta;
                ves[v * 8u + 2u] = (float)(0.8e7 + 0.6e7 * bvs_u01(&seed));
                ves[v * 8u + 3u] = (float)(6.0e7 + 4.0e7 * bvs_u01(&seed));
                ves[v * 8u + 4u] = (float)(1.0e-8 + 0.8e-8 * bvs_u01(&seed));
                ves[v * 8u + 5u] = 10000.0f;
                ves[v * 8u + 6u] = (float)(6.0e-5 + 4.0e-5 * bvs_u01(&seed));
                ves[v * 8u + 7u] = (float)(3.0e-5 + 2.0e-5 * bvs_u01(&seed));
                for (uint32_t i = 0u; i < nc; i++) {
                    double xi = (double)i / (double)nc;
                    ain[(size_t)v * nc + i] = a0 * (float)(1.0 + 0.02 * exp(-((xi - 0.3) * (xi - 0.3)) / 0.02));
                    qin[(size_t)v * nc + i] = ves[v * 8u + 6u];
                }
            }
            bvs_hemo_ref_d(s, s->ref0, s->ref1, s->ref2);
            if (bvs_build_mps_hemo(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(b_ves + 5ull * b_vc);
            flops = (double)nv * (double)nc * (double)ns * 160.0;
        } else if (kind == BVS_HGO) {
            uint32_t N = (uint32_t)request->dims[0];
            s->hgo_p = bm_biomed_hgo_params_default(N);
            st = bm_biomed_hgo_params_check(&s->hgo_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "hgo dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bf = (uint64_t)N * 9ull * 4ull, bp = (uint64_t)N * 4ull;
            uint64_t bc = (uint64_t)N * 6ull * 4ull, bt = (uint64_t)N * 36ull * 4ull;
            if (bf + 3ull * (bp + bc + bt) > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "hgo exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)bf);
            s->o0 = bvs_alloc_shared((size_t)bp);
            s->o1 = bvs_alloc_shared((size_t)bc);
            s->o2 = bvs_alloc_shared((size_t)bt);
            s->b0 = bvs_alloc_shared((size_t)bp);
            s->b1 = bvs_alloc_shared((size_t)bc);
            s->b2 = bvs_alloc_shared((size_t)bt);
            s->ws_stride = 8u * 128u * sizeof(float) + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)bp);
            s->ref1 = (float *)malloc((size_t)bc);
            s->ref2 = (float *)malloc((size_t)bt);
            s->ref0_n = N; s->ref1_n = (size_t)N * 6u; s->ref2_n = (size_t)N * 36u;
            if (!s->in0 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->ws_base || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *fin = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < N; i++) {
                float *fp = fin + (size_t)i * 9u;
                double l1 = 1.05 + 0.30 * bvs_u01(&seed);
                double l2 = 1.05 + 0.25 * bvs_u01(&seed);
                double l3 = 0.80 + 0.25 * bvs_u01(&seed);
                double sh = (bvs_u01(&seed) - 0.5) * 0.20;
                fp[0] = (float)l1; fp[1] = (float)sh; fp[2] = (float)(0.5 * sh);
                fp[3] = (float)(0.3 * sh); fp[4] = (float)l2; fp[5] = (float)(-0.4 * sh);
                fp[6] = 0.0f; fp[7] = (float)(0.2 * sh); fp[8] = (float)l3;
            }
            bvs_hgo_ref_d(s, s->ref0, s->ref1, s->ref2);
            if (bvs_build_mps_hgo(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(bf + bp + bc + bt);
            flops = (double)N * 480.0;
        } else if (kind == BVS_PBPK) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t ns = (uint32_t)request->dims[1];
            s->pbpk_p = bm_biomed_pbpk_params_default(B, ns, 0.05f);
            s->pbpk_p.n_doses = 2u;
            s->pbpk_p.dose_interval = 6.0f;
            st = bm_biomed_pbpk_params_check(&s->pbpk_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "pbpk dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_p = (uint64_t)B * 24ull * 4ull, b_d = (uint64_t)B * 4ull * 4ull;
            uint64_t b_s = (uint64_t)B * 10ull * 4ull, b_m = (uint64_t)B * 8ull * 4ull;
            if (b_p + b_d + 3ull * (b_s + b_m) > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "pbpk exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)b_p);
            s->in1 = bvs_alloc_shared((size_t)b_d);
            s->o0 = bvs_alloc_shared((size_t)b_s);
            s->o1 = bvs_alloc_shared((size_t)b_m);
            s->b0 = bvs_alloc_shared((size_t)b_s);
            s->b1 = bvs_alloc_shared((size_t)b_m);
            s->ws_stride = 22u * 64u * sizeof(float) + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)b_s);
            s->ref1 = (float *)malloc((size_t)b_m);
            s->ref0_n = (size_t)B * 10u; s->ref1_n = (size_t)B * 8u;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ws_base || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *pat = (float *)s->in0.contents, *dos = (float *)s->in1.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float *pp = pat + (size_t)b * 24u;
                double sc = 0.8 + 0.4 * bvs_u01(&seed);
                pp[0] = (float)(1.8 * sc); pp[1] = (float)(3.6 * sc);
                pp[2] = (float)(1.8 * sc); pp[3] = (float)(0.31 * sc);
                pp[4] = (float)(0.54 * sc); pp[5] = (float)(15.0 * sc);
                pp[6] = (float)(38.0 * sc);
                pp[7] = (float)(90.0 * sc); pp[8] = (float)(72.0 * sc);
                pp[9] = (float)(18.0 * sc); pp[10] = (float)(180.0 * sc);
                pp[11] = (float)(2.0 + 1.5 * bvs_u01(&seed));
                pp[12] = (float)(1.8 + 1.2 * bvs_u01(&seed));
                pp[13] = (float)(1.1 + 0.6 * bvs_u01(&seed));
                pp[14] = (float)(4.0 + 3.0 * bvs_u01(&seed));
                pp[15] = (float)(1.4 + 0.8 * bvs_u01(&seed));
                pp[16] = (float)(0.6 + 1.0 * bvs_u01(&seed));
                pp[17] = (float)(10.0 + 15.0 * bvs_u01(&seed));
                pp[18] = (float)(20.0 + 40.0 * bvs_u01(&seed));
                pp[19] = (float)(2.0 + 4.0 * bvs_u01(&seed));
                pp[20] = (float)(4.0 + 6.0 * bvs_u01(&seed));
                pp[21] = (float)(0.4 + 0.8 * bvs_u01(&seed));
                pp[22] = (float)(1.5 + 3.0 * bvs_u01(&seed));
                pp[23] = (float)(1.0 + 1.5 * bvs_u01(&seed));
                float *dp = dos + (size_t)b * 4u;
                dp[0] = (float)(50.0 + 50.0 * bvs_u01(&seed));
                dp[1] = (float)(100.0 + 100.0 * bvs_u01(&seed));
                dp[2] = (float)(5.0 * bvs_u01(&seed));
                dp[3] = 100.0f;
            }
            bvs_pbpk_ref_d(s, s->ref0, s->ref1);
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(b_p + b_d + b_s + b_m);
            flops = (double)B * (double)ns * 240.0;
        } else if (kind == BVS_MUSCLE) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t M = (uint32_t)request->dims[1];
            uint32_t D = (uint32_t)request->dims[2];
            s->muscle_p = bm_biomed_muscle_params_default(B, M, D);
            st = bm_biomed_muscle_params_check(&s->muscle_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "muscle dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_mu = (uint64_t)M * 8ull * 4ull, b_wt = (uint64_t)M * 4ull;
            uint64_t b_kn = (uint64_t)B * M * 2ull * 4ull;
            uint64_t b_rm = (uint64_t)B * D * M * 4ull, b_tq = (uint64_t)B * D * 4ull;
            uint64_t b_af = (uint64_t)B * M * 4ull;
            if (b_mu + b_wt + b_kn + b_rm + b_tq + 6ull * b_af > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "muscle exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)b_mu);
            s->in1 = bvs_alloc_shared((size_t)b_wt);
            s->in2 = bvs_alloc_shared((size_t)b_kn);
            s->in3 = bvs_alloc_shared((size_t)b_rm);
            s->in4 = bvs_alloc_shared((size_t)b_tq);
            s->o0 = bvs_alloc_shared((size_t)b_af);
            s->o1 = bvs_alloc_shared((size_t)b_af);
            s->b0 = bvs_alloc_shared((size_t)b_af);
            s->b1 = bvs_alloc_shared((size_t)b_af);
            s->ref0 = (float *)malloc((size_t)b_af);
            s->ref1 = (float *)malloc((size_t)b_af);
            s->ref0_n = (size_t)B * M; s->ref1_n = (size_t)B * M;
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 ||
                !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *mus = (float *)s->in0.contents, *wts = (float *)s->in1.contents;
            float *kin = (float *)s->in2.contents, *rma = (float *)s->in3.contents;
            float *tqs = (float *)s->in4.contents;
            for (uint32_t m = 0u; m < M; m++) {
                mus[m * 8u + 0u] = (float)(400.0 + 1200.0 * bvs_u01(&seed));
                mus[m * 8u + 1u] = (float)(0.06 + 0.14 * bvs_u01(&seed));
                mus[m * 8u + 2u] = (float)(6.0 + 8.0 * bvs_u01(&seed));
                mus[m * 8u + 3u] = (float)(0.05 + 0.30 * bvs_u01(&seed));
                mus[m * 8u + 4u] = (float)(0.35 + 0.30 * bvs_u01(&seed));
                mus[m * 8u + 5u] = (float)(1.3 + 0.5 * bvs_u01(&seed));
                mus[m * 8u + 6u] = (float)(3.0 + 3.0 * bvs_u01(&seed));
                mus[m * 8u + 7u] = (float)(0.45 + 0.30 * bvs_u01(&seed));
                wts[m] = (float)(0.5 + 1.5 * bvs_u01(&seed));
            }
            for (uint32_t f = 0u; f < B; f++) {
                double atrue[64];
                for (uint32_t m = 0u; m < M; m++) {
                    float lopt = mus[m * 8u + 1u];
                    kin[(size_t)(f * M + m) * 2u + 0u] = lopt * (float)(0.85 + 0.30 * bvs_u01(&seed));
                    kin[(size_t)(f * M + m) * 2u + 1u] = (float)((bvs_u01(&seed) - 0.5) * 0.4);
                    atrue[m] = 0.08 + 0.80 * bvs_u01(&seed);
                }
                for (uint32_t d = 0u; d < D; d++) {
                    double ts = 0.0;
                    for (uint32_t m = 0u; m < M; m++) {
                        double rv = (bvs_u01(&seed) - 0.5) * 0.10;
                        rma[((size_t)f * D + d) * M + m] = (float)rv;
                        ts += rv * (double)mus[m * 8u + 0u] * 0.6 * atrue[m];
                    }
                    tqs[(size_t)f * D + d] = (float)ts;
                }
            }
            bvs_muscle_ref_d(s, s->ref0, s->ref1);
            cands[n_cands++] = BC_LAPACK_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(b_mu + b_wt + b_kn + b_rm + b_tq + 2ull * b_af);
            flops = (double)B * ((double)M * 40.0 + 6.0 * (double)D * (double)D * (double)M);
        } else {
            // BVS_BIOHEAT: Nx x Ny x Nz x Steps
            uint32_t nx = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nz = (uint32_t)request->dims[2];
            uint32_t ns = (uint32_t)request->dims[3];
            s->heat_p = bm_biomed_bioheat_params_default(nx, ny, nz, ns, 0.002f, 0.2f);
            st = bm_biomed_bioheat_params_check(&s->heat_p);
            if (st != BM_OK) {
                snprintf(message, message_size, "bioheat dims out of range");
                bvs_release(s); return BM_ERR_ARG;
            }
            uint64_t N = (uint64_t)nx * ny * nz;
            uint64_t nb = N * 4ull;
            if (23ull * nb > BVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bioheat exceeds 6 GiB cap");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = bvs_alloc_shared((size_t)nb);
            s->in1 = bvs_alloc_shared((size_t)nb);
            s->in2 = bvs_alloc_shared((size_t)nb);
            s->in3 = bvs_alloc_shared((size_t)nb);
            s->o0 = bvs_alloc_shared((size_t)nb);
            s->o1 = bvs_alloc_shared((size_t)nb);
            s->o2 = bvs_alloc_shared((size_t)nb);
            s->b0 = bvs_alloc_shared((size_t)nb);
            s->b1 = bvs_alloc_shared((size_t)nb);
            s->b2 = bvs_alloc_shared((size_t)nb);
            s->aux0 = (float *)malloc((size_t)nb);
            s->aux1 = (float *)malloc((size_t)nb);
            s->aux2 = (float *)malloc((size_t)nb);
            s->aux3 = (float *)malloc((size_t)nb);
            s->ws_stride = (size_t)8u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(BVS_CPU_THREADS * s->ws_stride);
            s->ref0 = (float *)malloc((size_t)nb);
            s->ref1 = (float *)malloc((size_t)nb);
            s->ref2 = (float *)malloc((size_t)nb);
            s->ref0_n = (size_t)N; s->ref1_n = (size_t)N; s->ref2_n = (size_t)N;
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->aux0 || !s->aux1 || !s->aux2 || !s->aux3 ||
                !s->ws_base || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                bvs_release(s); return BM_ERR_MEMORY;
            }
            float *ti = (float *)s->in0.contents, *ki = (float *)s->in1.contents;
            float *oi = (float *)s->in2.contents, *qi = (float *)s->in3.contents;
            double cx = 0.5 * (nx - 1u), cy = 0.5 * (ny - 1u), cz = 0.5 * (nz - 1u);
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t idx = ((size_t)z * ny + y) * nx + x;
                        double r2 = (x - cx)*(x - cx) + (y - cy)*(y - cy) + (z - cz)*(z - cz);
                        ti[idx] = (float)(37.0 + 18.0 * exp(-r2 / 32.0));
                        ki[idx] = (float)(0.45 + 0.15 * sin(0.2 * x) * cos(0.2 * y));
                        oi[idx] = (float)(0.004 + 0.002 * (z > nz / 2u ? 1.0 : 0.0));
                        qi[idx] = (float)(2.0e6 * exp(-r2 / 18.0));
                    }
                }
            }
            bvs_bioheat_ref_d(s, s->ref0, s->ref1, s->ref2);
            if (bvs_build_mps_bioheat(s)) {
                s->has_mps = 1;
                cands[n_cands++] = BC_MPSG_EXL1;
                cands[n_cands++] = BC_MPSG_EXL0;
                cands[n_cands++] = BC_MPSG_L1;
                cands[n_cands++] = BC_MPSG_L0;
            }
            cands[n_cands++] = BC_VFORCE_10C;
            cands[n_cands++] = BC_GCD_10C;
            bytes = (double)(9ull * nb) * (double)ns;
            flops = (double)N * (double)ns * 76.0;
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = bvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            bvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) bvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = bvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            bvs_cand c = cands[ci];
            bm_status cs = bvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && bvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         bvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < BVS_TRIAL_WARM_NS) {
                    if (bvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[BVS_TRIAL_SAMPLES];
                for (int r = 0; r < BVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = bvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, BVS_TRIAL_SAMPLES, sizeof(double), bvs_cmp_double);
                    med = ts[BVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", bvs_cand_name(c), med);
                double sh = bvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", bvs_cand_name(c));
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
            bvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = bvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { bvs_release(s); return st; }
        if (request->corrupt == VS_BASE) bvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = bvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)bvs_run_ours_once(s);

        pair->state = s;
        pair->sample = bvs_sample;
        pair->release = bvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", bvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
