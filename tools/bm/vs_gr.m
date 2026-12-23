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

#include <baremetal/gr.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GVS_CPU_THREADS 10u
#define GVS_TRIAL_SAMPLES 3
#define GVS_TRIAL_WARM_NS 15000000ull
#define GVS_SPIN_TIMEOUT_NS 60000000000ull
#define GVS_MAX_CANDS 8
#define GVS_MAX_RAM_BYTES (6ull << 30)
#define GVS_PI 3.14159265358979323846264338327950288
#define GVS_TWO_PI 6.28318530717958647692528676655900577
#define GVS_FOUR_PI 12.56637061435917295385057353311801154
#define GVS_EULER_GAMMA 0.57721566490153286060651209008240243

typedef enum gvs_kind {
    GVS_KERR = 0,
    GVS_BSSN = 1,
    GVS_PN = 2,
    GVS_MF = 3,
    GVS_TOV = 4,
    GVS_HYDRO = 5,
} gvs_kind;

typedef enum gvs_cand {
    GC_GCD_10C = 0,
    GC_VDSP_10C = 1,
    GC_VFORCE_10C = 2,
    GC_MPSG_EXL1 = 3,
    GC_MPSG_EXL0 = 4,
    GC_MPSG_L1 = 5,
    GC_MPSG_L0 = 6,
} gvs_cand;

static id<MTLDevice> g_gvs_dev;
static id<MTLCommandQueue> g_gvs_q;
static id<MTLSharedEvent> g_gvs_ev;
static uint64_t g_gvs_sig;

static bm_status gvs_open_metal(char *message, size_t message_size)
{
    if (g_gvs_dev != nil) return BM_OK;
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
    g_gvs_dev = dev;
    g_gvs_q = q;
    g_gvs_ev = ev;
    return BM_OK;
}

static const char *gvs_cand_name(gvs_cand c)
{
    switch (c) {
    case GC_GCD_10C: return "gcd.10c";
    case GC_VDSP_10C: return "vdsp.10c";
    case GC_VFORCE_10C: return "vforce.10c";
    case GC_MPSG_EXL1: return "mpsg.exl1";
    case GC_MPSG_EXL0: return "mpsg.exl0";
    case GC_MPSG_L1: return "mpsg.l1.ev";
    case GC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t gvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double gvs_u01(uint64_t *st)
{
    return ((double)(gvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int gvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double gvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> gvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_gvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_gr_buf gvs_buf(id<MTLBuffer> b)
{
    return (bm_gr_buf){(__bridge void *)b, 0u};
}

static inline bm_gr_buf gvs_null(void) { return (bm_gr_buf){NULL, 0u}; }

static int gvs_all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double gvs_rel_l2(const float *a, const float *b, size_t n)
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

static double gvs_max_abs(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static uint32_t gvs_log2_u32(uint32_t n)
{
    uint32_t lg = 0u;
    while ((1u << lg) < n) lg++;
    return lg;
}

static bm_status gvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_gvs_sig;
    [mcb encodeSignalEvent:g_gvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_gvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > GVS_SPIN_TIMEOUT_NS) {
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

typedef struct gvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} gvs_mps_bundle;

typedef struct gvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} gvs_mps_args;

static void gvs_mps_bundle_clear(gvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void gvs_mps_args_clear(gvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int gvs_bundle_compile(gvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    gvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gvs_dev];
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
        gvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int gvs_args_build(const gvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data,
                          gvs_mps_args *a)
{
    gvs_mps_args_clear(a);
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

static void gvs_encode_mps(MPSCommandBuffer *mcb, const gvs_mps_bundle *b,
                           const gvs_mps_args *a, gvs_cand c)
{
    if (c == GC_MPSG_EXL1 && b->ex_l1 != nil) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (c == GC_MPSG_EXL0 && b->ex_l0 != nil) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (c == GC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == GC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    }
}

// ---------------------------------------------------------------------------
// Portable 1D Radix-2 C2C IFFT Plan for zero-malloc GCD Matched Filter
// ---------------------------------------------------------------------------

typedef struct gvs_fft_plan {
    uint32_t n;
    uint32_t *br;
    float *twr, *twi;
} gvs_fft_plan;

static int gvs_fft_plan_init(gvs_fft_plan *pl, uint32_t n)
{
    memset(pl, 0, sizeof *pl);
    pl->n = n;
    pl->br = (uint32_t *)malloc(n * sizeof(uint32_t));
    pl->twr = (float *)malloc(n * sizeof(float));
    pl->twi = (float *)malloc(n * sizeof(float));
    if (!pl->br || !pl->twr || !pl->twi) {
        free(pl->br);
        free(pl->twr);
        free(pl->twi);
        memset(pl, 0, sizeof *pl);
        return 0;
    }
    uint32_t lg = gvs_log2_u32(n);
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t r = 0u, v = i;
        for (uint32_t b = 0u; b < lg; b++) {
            r = (r << 1u) | (v & 1u);
            v >>= 1u;
        }
        pl->br[i] = r;
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t hn = len >> 1u;
        for (uint32_t k = 0u; k < hn; k++) {
            double a = GVS_TWO_PI * (double)k / (double)len;
            pl->twr[hn + k] = (float)cos(a);
            pl->twi[hn + k] = (float)sin(a);
        }
    }
    return 1;
}

static void gvs_fft_plan_free(gvs_fft_plan *pl)
{
    free(pl->br);
    free(pl->twr);
    free(pl->twi);
    memset(pl, 0, sizeof *pl);
}

static void gvs_ifft_unnorm(const gvs_fft_plan *pl, float *re, float *im)
{
    const uint32_t n = pl->n;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = pl->br[i];
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t hl = len >> 1u;
        const float *wr = pl->twr + hl;
        const float *wi = pl->twi + hl;
        for (uint32_t g = 0u; g < n; g += len) {
            for (uint32_t k = 0u; k < hl; k++) {
                uint32_t i0 = g + k, i1 = i0 + hl;
                float xr = re[i1], xi = im[i1];
                float vr = fmaf(xr, wr[k], -xi * wi[k]);
                float vi = fmaf(xr, wi[k], xi * wr[k]);
                float ur = re[i0], ui = im[i0];
                re[i0] = ur + vr; im[i0] = ui + vi;
                re[i1] = ur - vr; im[i1] = ui - vi;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// State Struct Shared by All 6 Numerical Relativity Cases
// ---------------------------------------------------------------------------

typedef struct gvs_state {
    gvs_kind kind;
    gvs_cand best_cand;
    bm_gpu_gr *ctx;

    bm_gr_kerr_ray_params kerr_p;
    bm_gr_bssn_params bssn_p;
    bm_gr_pn_waveform_params pn_p;
    bm_gr_matched_filter_params mf_p;
    bm_gr_tov_params tov_p;
    bm_gr_hydro_params hydro_p;

    // Shared inputs (separate base copies where needed) & outputs
    id<MTLBuffer> in0, in1, in2;
    id<MTLBuffer> o0, o1, o2;
    id<MTLBuffer> b0, b1, b2;

    // Preallocated zero-malloc CPU workspaces
    void *ws_base;
    size_t ws_stride;
    float *aux0, *aux1, *aux2;
    float *odd_re, *odd_im;
    gvs_fft_plan half_pl;
    FFTSetup vdsp_fft;
    uint32_t vdsp_log2;

    // Preallocated MPSGraph bundles & ping-pong buffers
    int has_mps;
    gvs_mps_bundle mb0, mb1, mb2;
    gvs_mps_args ma0, ma1, ma2, ma3, ma4;
    id<MTLBuffer> mtmp[8];
    uint32_t mps_chunk;

    // Full reference & pure-double verification samples
    float *ref_full;
    float *ref_full2;
    uint32_t *ref_u32;
    size_t ref_full_n;
    size_t ref_full2_n;
    uint32_t *chk_idx;
    double *ref_chk;
    size_t n_chk;
    size_t chk_stride;
    double hydro_mass0;
} gvs_state;

static void gvs_release(void *vp)
{
    gvs_state *s = (gvs_state *)vp;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_gr_free(s->ctx);
    if (s->vdsp_fft != NULL) vDSP_destroy_fftsetup(s->vdsp_fft);
    gvs_fft_plan_free(&s->half_pl);
    gvs_mps_bundle_clear(&s->mb0);
    gvs_mps_bundle_clear(&s->mb1);
    gvs_mps_bundle_clear(&s->mb2);
    gvs_mps_args_clear(&s->ma0);
    gvs_mps_args_clear(&s->ma1);
    gvs_mps_args_clear(&s->ma2);
    gvs_mps_args_clear(&s->ma3);
    gvs_mps_args_clear(&s->ma4);
    for (int i = 0; i < 8; i++) s->mtmp[i] = nil;
    s->in0 = nil; s->in1 = nil; s->in2 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil;
    free(s->ws_base);
    free(s->aux0);
    free(s->aux1);
    free(s->aux2);
    free(s->odd_re);
    free(s->odd_im);
    free(s->ref_full);
    free(s->ref_full2);
    free(s->ref_u32);
    free(s->chk_idx);
    free(s->ref_chk);
    free(s);
}

// ===========================================================================
// CASE 1: gr.hetero.kerr_ray.f32 (MPSGraph, vForce+10c GCD, 10c GCD)
// ===========================================================================

static inline float gvs_kerr_dphi(float u, float mu, float m, float a, float a2,
                                  float lz)
{
    float del_u = 1.0f + u * fmaf(a2, u, -2.0f * m);
    float d_safe = del_u > 1e-5f ? del_u : 1e-5f;
    float t1 = (a * u * fmaf(-a * lz, u, 2.0f * m)) / d_safe;
    float s2 = fmaf(-mu, mu, 1.0f);
    float t2 = lz == 0.0f ? 0.0f : (lz / (s2 > 1e-12f ? s2 : 1e-12f));
    return t1 + t2;
}

static inline float gvs_heval(float y0, float m0, float y1, float m1, float t)
{
    float t2 = t * t, t3 = t2 * t;
    return (2.0f * t3 - 3.0f * t2 + 1.0f) * y0 + (t3 - 2.0f * t2 + t) * m0 +
           (-2.0f * t3 + 3.0f * t2) * y1 + (t3 - t2) * m1;
}

static inline float gvs_hderiv(float y0, float m0, float y1, float m1, float t)
{
    float t2 = t * t;
    return (6.0f * t2 - 6.0f * t) * y0 + (3.0f * t2 - 4.0f * t + 1.0f) * m0 +
           (-6.0f * t2 + 6.0f * t) * y1 + (3.0f * t2 - 2.0f * t) * m1;
}

static inline float gvs_hroot(float y0, float m0, float y1, float m1,
                              float target)
{
    float den = y1 - y0;
    float t = fabsf(den) > 1e-30f ? (target - y0) / den : 0.5f;
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    for (int it = 0; it < 3; it++) {
        float f = gvs_heval(y0, m0, y1, m1, t) - target;
        float df = gvs_hderiv(y0, m0, y1, m1, t);
        if (fabsf(df) > 1e-20f) {
            float nt = t - f / df;
            if (nt >= 0.0f && nt <= 1.0f) t = nt;
        }
    }
    return t;
}

static void gvs_kerr_trace_scalar(float alpha, float beta,
                                  const bm_gr_kerr_ray_params *p, float sin_th,
                                  float cos_th, float r_cap, float r_isco,
                                  float r_din, float r_dout, float *out8,
                                  uint32_t *st_out)
{
    const float m = p->mass, a = p->spin, a2 = a * a, m2 = m * m;
    const float u0 = 1.0f / p->r_obs, u_esc = 1.0f / p->r_escape;
    const float u_cap = 1.0f / r_cap, ds = p->step_size;
    const float s_orb = p->retrograde != 0u ? -1.0f : 1.0f;
    const float sqrt_m = sqrtf(m);
    float lz = -alpha * sin_th;
    float q = fmaf(beta, beta, cos_th * cos_th * fmaf(alpha, alpha, -a2));
    float ap = alpha + a * sin_th;
    float K = fmaf(ap, ap, beta * beta);
    float Au = a * (a - lz);
    float p_u0 = fmaf(Au, u0 * u0, 1.0f);
    float del_u0 = 1.0f + u0 * fmaf(a2, u0, -2.0f * m);
    float U0 = fmaf(p_u0, p_u0, -K * u0 * u0 * del_u0);
    float u = u0, vu = sqrtf(U0 > 0.0f ? U0 : 0.0f);
    float mu = cos_th, vmu = beta * sin_th, phi = 0.0f;
    float c2 = a2 - q - lz * lz, a2_2 = 2.0f * a2;
    float h_base = ds / sqrtf(K + 4.0f * m2);
    uint32_t st = BM_GR_RAY_MAXSTEPS;
    float redshift = 0.0f, intensity = 0.0f;

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        float up = u, vup = vu, mup = mu, vmup = vmu, phip = phi;
        float h = h_base / (1.0f + m * u), hh = 0.5f * h;
        float ku1 = vu;
        float kvu1 = u * (2.0f * Au * fmaf(Au, u * u, 1.0f) - K +
                          u * fmaf(-a2_2 * K, u, 3.0f * m * K));
        float km1 = vmu, kvm1 = mu * fmaf(-a2_2, mu * mu, c2);
        float kp1 = gvs_kerr_dphi(u, mu, m, a, a2, lz);

        float u2 = fmaf(hh, ku1, u), vu2 = fmaf(hh, kvu1, vu);
        float mu2 = fmaf(hh, km1, mu), vmu2 = fmaf(hh, kvm1, vmu);
        float ku2 = vu2;
        float kvu2 = u2 * (2.0f * Au * fmaf(Au, u2 * u2, 1.0f) - K +
                           u2 * fmaf(-a2_2 * K, u2, 3.0f * m * K));
        float km2 = vmu2, kvm2 = mu2 * fmaf(-a2_2, mu2 * mu2, c2);
        float kp2 = gvs_kerr_dphi(u2, mu2, m, a, a2, lz);

        float u3 = fmaf(hh, ku2, u), vu3 = fmaf(hh, kvu2, vu);
        float mu3 = fmaf(hh, km2, mu), vmu3 = fmaf(hh, kvm2, vmu);
        float ku3 = vu3;
        float kvu3 = u3 * (2.0f * Au * fmaf(Au, u3 * u3, 1.0f) - K +
                           u3 * fmaf(-a2_2 * K, u3, 3.0f * m * K));
        float km3 = vmu3, kvm3 = mu3 * fmaf(-a2_2, mu3 * mu3, c2);
        float kp3 = gvs_kerr_dphi(u3, mu3, m, a, a2, lz);

        float u4 = fmaf(h, ku3, u), vu4 = fmaf(h, kvu3, vu);
        float mu4 = fmaf(h, km3, mu), vmu4 = fmaf(h, kvm3, vmu);
        float ku4 = vu4;
        float kvu4 = u4 * (2.0f * Au * fmaf(Au, u4 * u4, 1.0f) - K +
                           u4 * fmaf(-a2_2 * K, u4, 3.0f * m * K));
        float km4 = vmu4, kvm4 = mu4 * fmaf(-a2_2, mu4 * mu4, c2);
        float kp4 = gvs_kerr_dphi(u4, mu4, m, a, a2, lz);

        float h6 = h * (1.0f / 6.0f);
        u = fmaf(h6, ku1 + 2.0f * (ku2 + ku3) + ku4, u);
        vu = fmaf(h6, kvu1 + 2.0f * (kvu2 + kvu3) + kvu4, vu);
        mu = fmaf(h6, km1 + 2.0f * (km2 + km3) + km4, mu);
        vmu = fmaf(h6, kvm1 + 2.0f * (kvm2 + kvm3) + kvm4, vmu);
        phi = fmaf(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);

        if (r_dout > 0.0f &&
            ((mup > 0.0f && mu <= 0.0f) || (mup < 0.0f && mu >= 0.0f))) {
            float tc = gvs_hroot(mup, h * vmup, mu, h * vmu, 0.0f);
            float uc = gvs_heval(up, h * vup, u, h * vu, tc);
            if (uc > 1e-12f) {
                float rc = 1.0f / uc;
                if (rc >= r_din && rc <= r_dout) {
                    float vuc = gvs_hderiv(up, h * vup, u, h * vu, tc) / h;
                    float vmuc = gvs_hderiv(mup, h * vmup, mu, h * vmu, tc) / h;
                    float dpe = gvs_kerr_dphi(u, mu, m, a, a2, lz);
                    phi = gvs_heval(phip, h * kp1, phi, h * dpe, tc);
                    u = uc; vu = vuc; mu = 0.0f; vmu = vmuc;
                    float inv_r = m * uc, r32 = rc * sqrtf(rc);
                    float nsq =
                        1.0f - 3.0f * inv_r + (2.0f * s_orb * a * sqrt_m) / r32;
                    float den = 1.0f + (s_orb * sqrt_m * (a - lz)) / r32;
                    if (nsq > 0.0f && den > 1e-6f) {
                        redshift = sqrtf(nsq) / den;
                        float g2 = redshift * redshift;
                        intensity = g2 * g2 * (inv_r * inv_r * inv_r) *
                                    fmaxf(0.0f, 1.0f - sqrtf(r_isco * uc));
                    }
                    st = BM_GR_RAY_DISK;
                    break;
                }
            }
        }
        if (u >= u_cap || u2 >= u_cap || u3 >= u_cap) {
            st = BM_GR_RAY_CAPTURED;
            break;
        }
        if (u <= u_esc && vu < 0.0f) {
            float un = u, vun = vu, mun = mu, vmun = vmu, phin = phi;
            float tc = gvs_hroot(up, h * vup, un, h * vun, u_esc);
            float dpe = gvs_kerr_dphi(un, mun, m, a, a2, lz);
            u = u_esc;
            vu = gvs_hderiv(up, h * vup, un, h * vun, tc) / h;
            mu = gvs_heval(mup, h * vmup, mun, h * vmun, tc);
            vmu = gvs_hderiv(mup, h * vmup, mun, h * vmun, tc) / h;
            phi = gvs_heval(phip, h * kp1, phin, h * dpe, tc);
            st = BM_GR_RAY_ESCAPED;
            break;
        }
    }
    float p_ue = fmaf(Au, u * u, 1.0f);
    float del_ue = 1.0f + u * fmaf(a2, u, -2.0f * m);
    float U_end = fmaf(p_ue, p_ue, -K * u * u * del_ue);
    float mu2_e = mu * mu;
    float Th_e = q + mu2_e * fmaf(-a2, mu2_e, c2);
    float ham = fabsf(fmaf(vu, vu, -U_end)) / fmaxf(p_ue * p_ue, 1.0f) +
                fabsf(fmaf(vmu, vmu, -Th_e)) / fmaxf(K, m2);
    float om2 = fmaf(-mu, mu, 1.0f);
    float qe = om2 > 1e-6f ? ((vmu * vmu + mu2_e * lz * lz) / om2 - a2 * mu2_e)
                           : q;
    out8[0] = u > 1e-12f ? (1.0f / u) : p->r_escape;
    out8[1] = mu;
    out8[2] = phi;
    out8[3] = redshift;
    out8[4] = intensity;
    out8[5] = ham;
    out8[6] = qe;
    out8[7] = lz;
    if (st_out != NULL) *st_out = st;
}

static double gvs_kerr_isco(double mass, double spin, uint32_t retrograde)
{
    double chi = spin / mass;
    if (chi > 1.0) chi = 1.0;
    double omc2 = 1.0 - chi * chi;
    double z1 = 1.0 + cbrt(omc2) * (cbrt(1.0 + chi) + cbrt(1.0 - chi));
    double z2 = sqrt(3.0 * chi * chi + z1 * z1);
    double arg = (3.0 - z1) * (3.0 + z1 + 2.0 * z2);
    double root = arg > 0.0 ? sqrt(arg) : 0.0;
    return mass * (3.0 + z2 + (retrograde != 0u ? root : -root));
}

static void gvs_kerr_double_one(double alpha, double beta,
                                const bm_gr_kerr_ray_params *p, double out8[8])
{
    double m = (double)p->mass, a = (double)p->spin, a2 = a * a, m2 = m * m;
    double sin_th = sin((double)p->theta_obs), cos_th = cos((double)p->theta_obs);
    double rp = m + sqrt(fmax(0.0, m2 - a2));
    double isco = gvs_kerr_isco(m, a, p->retrograde);
    double rdin = p->r_disk_in > 0.0f ? (double)p->r_disk_in : isco;
    double rdout = (double)p->r_disk_out;
    double u0 = 1.0 / (double)p->r_obs, u_esc = 1.0 / (double)p->r_escape;
    double u_cap = 1.0 / (rp + 0.005 * m);
    double s_orb = p->retrograde != 0u ? -1.0 : 1.0, sqrt_m = sqrt(m);
    double lz = -alpha * sin_th;
    double q = beta * beta + cos_th * cos_th * (alpha * alpha - a2);
    double ap = alpha + a * sin_th;
    double K = ap * ap + beta * beta;
    double Au = a * (a - lz);
    double p_u0 = 1.0 + Au * u0 * u0;
    double del_u0 = 1.0 + u0 * (-2.0 * m + a2 * u0);
    double U0 = p_u0 * p_u0 - K * u0 * u0 * del_u0;
    double u = u0, vu = sqrt(fmax(0.0, U0)), mu = cos_th, vmu = beta * sin_th;
    double phi = 0.0, c2 = a2 - q - lz * lz, h_base = (double)p->step_size / sqrt(K + 4.0 * m2);
    double redshift = 0.0, intensity = 0.0;

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        double up = u, vup = vu, mup = mu, vmup = vmu, phip = phi;
        double h = h_base / (1.0 + m * u), hh = 0.5 * h;
        double d1 = 1.0 + u * (-2.0 * m + a2 * u);
        double s2_1 = 1.0 - mu * mu;
        double ku1 = vu;
        double kvu1 = u * (2.0 * Au * (1.0 + Au * u * u) - K + u * (3.0 * m * K - 2.0 * a2 * K * u));
        double km1 = vmu, kvm1 = mu * (c2 - 2.0 * a2 * mu * mu);
        double kp1 = (a * u * (2.0 * m - a * lz * u)) / fmax(d1, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(s2_1, 1e-12));

        double u2 = u + hh * ku1, vu2 = vu + hh * kvu1, mu2 = mu + hh * km1, vmu2 = vmu + hh * kvm1;
        double d2 = 1.0 + u2 * (-2.0 * m + a2 * u2), s2_2 = 1.0 - mu2 * mu2;
        double ku2 = vu2;
        double kvu2 = u2 * (2.0 * Au * (1.0 + Au * u2 * u2) - K + u2 * (3.0 * m * K - 2.0 * a2 * K * u2));
        double km2 = vmu2, kvm2 = mu2 * (c2 - 2.0 * a2 * mu2 * mu2);
        double kp2 = (a * u2 * (2.0 * m - a * lz * u2)) / fmax(d2, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(s2_2, 1e-12));

        double u3 = u + hh * ku2, vu3 = vu + hh * kvu2, mu3 = mu + hh * km2, vmu3 = vmu + hh * kvm2;
        double d3 = 1.0 + u3 * (-2.0 * m + a2 * u3), s2_3 = 1.0 - mu3 * mu3;
        double ku3 = vu3;
        double kvu3 = u3 * (2.0 * Au * (1.0 + Au * u3 * u3) - K + u3 * (3.0 * m * K - 2.0 * a2 * K * u3));
        double km3 = vmu3, kvm3 = mu3 * (c2 - 2.0 * a2 * mu3 * mu3);
        double kp3 = (a * u3 * (2.0 * m - a * lz * u3)) / fmax(d3, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(s2_3, 1e-12));

        double u4 = u + h * ku3, vu4 = vu + h * kvu3, mu4 = mu + h * km3, vmu4 = vmu + h * kvm3;
        double d4 = 1.0 + u4 * (-2.0 * m + a2 * u4), s2_4 = 1.0 - mu4 * mu4;
        double ku4 = vu4;
        double kvu4 = u4 * (2.0 * Au * (1.0 + Au * u4 * u4) - K + u4 * (3.0 * m * K - 2.0 * a2 * K * u4));
        double km4 = vmu4, kvm4 = mu4 * (c2 - 2.0 * a2 * mu4 * mu4);
        double kp4 = (a * u4 * (2.0 * m - a * lz * u4)) / fmax(d4, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(s2_4, 1e-12));

        double h6 = h / 6.0;
        u += h6 * (ku1 + 2.0 * (ku2 + ku3) + ku4);
        vu += h6 * (kvu1 + 2.0 * (kvu2 + kvu3) + kvu4);
        mu += h6 * (km1 + 2.0 * (km2 + km3) + km4);
        vmu += h6 * (kvm1 + 2.0 * (kvm2 + kvm3) + kvm4);
        phi += h6 * (kp1 + 2.0 * (kp2 + kp3) + kp4);

        if (rdout > 0.0 && ((mup > 0.0 && mu <= 0.0) || (mup < 0.0 && mu >= 0.0))) {
            double tc = (double)gvs_hroot((float)mup, (float)(h * vmup), (float)mu, (float)(h * vmu), 0.0f);
            double t2 = tc * tc, t3 = t2 * tc;
            double uc = (2*t3-3*t2+1)*up + (t3-2*t2+tc)*(h*vup) + (-2*t3+3*t2)*u + (t3-t2)*(h*vu);
            if (uc > 1e-12) {
                double rc = 1.0 / uc;
                if (rc >= rdin && rc <= rdout) {
                    double vuc = ((6*t2-6*tc)*up + (3*t2-4*tc+1)*(h*vup) + (-6*t2+6*tc)*u + (3*t2-2*tc)*(h*vu)) / h;
                    double vmuc = ((6*t2-6*tc)*mup + (3*t2-4*tc+1)*(h*vmup) + (-6*t2+6*tc)*mu + (3*t2-2*tc)*(h*vmu)) / h;
                    double de = 1.0 + u * (-2.0 * m + a2 * u), se = 1.0 - mu * mu;
                    double dpe = (a * u * (2.0 * m - a * lz * u)) / fmax(de, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(se, 1e-12));
                    phi = (2*t3-3*t2+1)*phip + (t3-2*t2+tc)*(h*kp1) + (-2*t3+3*t2)*phi + (t3-t2)*(h*dpe);
                    u = uc; vu = vuc; mu = 0.0; vmu = vmuc;
                    double inv_r = m * uc, r32 = rc * sqrt(rc);
                    double nsq = 1.0 - 3.0 * inv_r + (2.0 * s_orb * a * sqrt_m) / r32;
                    double den = 1.0 + (s_orb * sqrt_m * (a - lz)) / r32;
                    if (nsq > 0.0 && den > 1e-6) {
                        redshift = sqrt(nsq) / den;
                        double g2 = redshift * redshift;
                        intensity = g2 * g2 * inv_r * inv_r * inv_r * fmax(0.0, 1.0 - sqrt(isco * uc));
                    }
                    break;
                }
            }
        }
        if (u >= u_cap || u2 >= u_cap || u3 >= u_cap) break;
        if (u <= u_esc && vu < 0.0) {
            double tc = (double)gvs_hroot((float)up, (float)(h * vup), (float)u, (float)(h * vu), (float)u_esc);
            double t2 = tc * tc, t3 = t2 * tc;
            double de = 1.0 + u * (-2.0 * m + a2 * u), se = 1.0 - mu * mu;
            double dpe = (a * u * (2.0 * m - a * lz * u)) / fmax(de, 1e-5) + (lz == 0.0 ? 0.0 : lz / fmax(se, 1e-12));
            double vn = ((6*t2-6*tc)*up + (3*t2-4*tc+1)*(h*vup) + (-6*t2+6*tc)*u + (3*t2-2*tc)*(h*vu)) / h;
            double mn = (2*t3-3*t2+1)*mup + (t3-2*t2+tc)*(h*vmup) + (-2*t3+3*t2)*mu + (t3-t2)*(h*vmu);
            double vmn = ((6*t2-6*tc)*mup + (3*t2-4*tc+1)*(h*vmup) + (-6*t2+6*tc)*mu + (3*t2-2*tc)*(h*vmu)) / h;
            phi = (2*t3-3*t2+1)*phip + (t3-2*t2+tc)*(h*kp1) + (-2*t3+3*t2)*phi + (t3-t2)*(h*dpe);
            u = u_esc; vu = vn; mu = mn; vmu = vmn;
            break;
        }
    }
    double p_ue = 1.0 + Au * u * u;
    double del_ue = 1.0 + u * (-2.0 * m + a2 * u);
    double U_e = p_ue * p_ue - K * u * u * del_ue;
    double mu2_e = mu * mu, Th_e = q + mu2_e * (c2 - a2 * mu2_e);
    out8[0] = u > 1e-12 ? (1.0 / u) : (double)p->r_escape;
    out8[1] = mu;
    out8[2] = phi;
    out8[3] = redshift;
    out8[4] = intensity;
    out8[5] = fabs(vu * vu - U_e) / fmax(p_ue * p_ue, 1.0) +
              fabs(vmu * vmu - Th_e) / fmax(K, m2);
    double om2 = 1.0 - mu2_e;
    out8[6] = om2 > 1e-6 ? ((vmu * vmu + mu2_e * lz * lz) / om2 - a2 * mu2_e) : q;
    out8[7] = lz;
}

static void gvs_base_kerr_gcd(gvs_state *s)
{
    const bm_gr_kerr_ray_params *p = &s->kerr_p;
    const float *ri = (const float *)s->in0.contents;
    float *ro = (float *)s->b0.contents;
    uint32_t *st = (uint32_t *)s->b1.contents;
    double m = p->mass, a = p->spin;
    float sin_th = (float)sin((double)p->theta_obs);
    float cos_th = (float)cos((double)p->theta_obs);
    float r_cap = (float)(m + sqrt(fmax(0.0, m * m - a * a)) + 0.005 * m);
    float r_isco = (float)gvs_kerr_isco(m, a, p->retrograde);
    float r_din = p->r_disk_in > 0.0f ? p->r_disk_in : r_isco;
    float r_dout = p->r_disk_out;
    uint32_t nr = p->n_rays;
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)nr * t) / GVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)nr * (t + 1u)) / GVS_CPU_THREADS);
        for (uint32_t i = i0; i < i1; i++) {
            gvs_kerr_trace_scalar(ri[2u * i], ri[2u * i + 1u], p, sin_th,
                                  cos_th, r_cap, r_isco, r_din, r_dout,
                                  ro + 8u * (size_t)i, st + i);
        }
    });
}

static void gvs_base_kerr_vforce(gvs_state *s)
{
    const bm_gr_kerr_ray_params *p = &s->kerr_p;
    const float *ri = (const float *)s->in0.contents;
    float *ro = (float *)s->b0.contents;
    uint32_t *st = (uint32_t *)s->b1.contents;
    double md = p->mass, ad = p->spin;
    float m = p->mass, a = p->spin, a2 = a * a, m2 = m * m;
    float sin_th = (float)sin((double)p->theta_obs);
    float cos_th = (float)cos((double)p->theta_obs);
    float r_cap = (float)(md + sqrt(fmax(0.0, md * md - ad * ad)) + 0.005 * md);
    float r_isco = (float)gvs_kerr_isco(md, ad, p->retrograde);
    float r_din = p->r_disk_in > 0.0f ? p->r_disk_in : r_isco;
    float r_dout = p->r_disk_out;
    float u0 = 1.0f / p->r_obs, u_esc = 1.0f / p->r_escape, u_cap = 1.0f / r_cap;
    float ds = p->step_size, s_orb = p->retrograde ? -1.0f : 1.0f, sqrt_m = sqrtf(m);
    uint32_t nr = p->n_rays;
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)nr * t) / GVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)nr * (t + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + t * s->ws_stride);
        const uint32_t CH = 256u;
        float *lz_v = ws, *q_v = ws + CH, *K_v = ws + 2 * CH, *Au_v = ws + 3 * CH;
        float *U0_v = ws + 4 * CH, *vu0_v = ws + 5 * CH, *hb_v = ws + 6 * CH;
        for (uint32_t b0 = i0; b0 < i1; b0 += CH) {
            uint32_t cnt = (b0 + CH <= i1) ? CH : (i1 - b0);
            int icnt = (int)cnt;
            for (uint32_t j = 0u; j < cnt; j++) {
                float al = ri[2u * (b0 + j)], be = ri[2u * (b0 + j) + 1u];
                float lz = -al * sin_th;
                float q = fmaf(be, be, cos_th * cos_th * fmaf(al, al, -a2));
                float ap = al + a * sin_th;
                float K = fmaf(ap, ap, be * be);
                float Au = a * (a - lz);
                float pu = fmaf(Au, u0 * u0, 1.0f);
                float du = 1.0f + u0 * fmaf(a2, u0, -2.0f * m);
                float U0 = fmaf(pu, pu, -K * u0 * u0 * du);
                lz_v[j] = lz; q_v[j] = q; K_v[j] = K; Au_v[j] = Au;
                U0_v[j] = U0 > 0.0f ? U0 : 0.0f;
                hb_v[j] = K + 4.0f * m2;
            }
            vvsqrtf(vu0_v, U0_v, &icnt);
            vvsqrtf(hb_v, hb_v, &icnt);
            for (uint32_t j = 0u; j < cnt; j++) {
                uint32_t idx = b0 + j;
                float be = ri[2u * idx + 1u];
                float lz = lz_v[j], q = q_v[j], K = K_v[j], Au = Au_v[j];
                float u = u0, vu = vu0_v[j], mu = cos_th, vmu = be * sin_th;
                float phi = 0.0f, c2 = a2 - q - lz * lz, a2_2 = 2.0f * a2;
                float h_base = ds / hb_v[j];
                uint32_t rst = BM_GR_RAY_MAXSTEPS;
                float redshift = 0.0f, intensity = 0.0f;
                for (uint32_t step = 0u; step < p->n_steps; step++) {
                    float up = u, vup = vu, mup = mu, vmup = vmu, phip = phi;
                    float h = h_base / (1.0f + m * u), hh = 0.5f * h;
                    float ku1 = vu;
                    float kvu1 = u * (2.0f * Au * fmaf(Au, u * u, 1.0f) - K +
                                      u * fmaf(-a2_2 * K, u, 3.0f * m * K));
                    float km1 = vmu, kvm1 = mu * fmaf(-a2_2, mu * mu, c2);
                    float kp1 = gvs_kerr_dphi(u, mu, m, a, a2, lz);
                    float u2 = fmaf(hh, ku1, u), vu2 = fmaf(hh, kvu1, vu);
                    float mu2 = fmaf(hh, km1, mu), vmu2 = fmaf(hh, kvm1, vmu);
                    float ku2 = vu2;
                    float kvu2 = u2 * (2.0f * Au * fmaf(Au, u2 * u2, 1.0f) - K +
                                       u2 * fmaf(-a2_2 * K, u2, 3.0f * m * K));
                    float km2 = vmu2, kvm2 = mu2 * fmaf(-a2_2, mu2 * mu2, c2);
                    float kp2 = gvs_kerr_dphi(u2, mu2, m, a, a2, lz);
                    float u3 = fmaf(hh, ku2, u), vu3 = fmaf(hh, kvu2, vu);
                    float mu3 = fmaf(hh, km2, mu), vmu3 = fmaf(hh, kvm2, vmu);
                    float ku3 = vu3;
                    float kvu3 = u3 * (2.0f * Au * fmaf(Au, u3 * u3, 1.0f) - K +
                                       u3 * fmaf(-a2_2 * K, u3, 3.0f * m * K));
                    float km3 = vmu3, kvm3 = mu3 * fmaf(-a2_2, mu3 * mu3, c2);
                    float kp3 = gvs_kerr_dphi(u3, mu3, m, a, a2, lz);
                    float u4 = fmaf(h, ku3, u), vu4 = fmaf(h, kvu3, vu);
                    float mu4 = fmaf(h, km3, mu), vmu4 = fmaf(h, kvm3, vmu);
                    float ku4 = vu4;
                    float kvu4 = u4 * (2.0f * Au * fmaf(Au, u4 * u4, 1.0f) - K +
                                       u4 * fmaf(-a2_2 * K, u4, 3.0f * m * K));
                    float km4 = vmu4, kvm4 = mu4 * fmaf(-a2_2, mu4 * mu4, c2);
                    float kp4 = gvs_kerr_dphi(u4, mu4, m, a, a2, lz);
                    float h6 = h * (1.0f / 6.0f);
                    u = fmaf(h6, ku1 + 2.0f * (ku2 + ku3) + ku4, u);
                    vu = fmaf(h6, kvu1 + 2.0f * (kvu2 + kvu3) + kvu4, vu);
                    mu = fmaf(h6, km1 + 2.0f * (km2 + km3) + km4, mu);
                    vmu = fmaf(h6, kvm1 + 2.0f * (kvm2 + kvm3) + kvm4, vmu);
                    phi = fmaf(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);
                    if (r_dout > 0.0f &&
                        ((mup > 0.0f && mu <= 0.0f) || (mup < 0.0f && mu >= 0.0f))) {
                        float tc = gvs_hroot(mup, h * vmup, mu, h * vmu, 0.0f);
                        float uc = gvs_heval(up, h * vup, u, h * vu, tc);
                        if (uc > 1e-12f) {
                            float rc = 1.0f / uc;
                            if (rc >= r_din && rc <= r_dout) {
                                float vuc = gvs_hderiv(up, h * vup, u, h * vu, tc) / h;
                                float vmuc = gvs_hderiv(mup, h * vmup, mu, h * vmu, tc) / h;
                                float dpe = gvs_kerr_dphi(u, mu, m, a, a2, lz);
                                phi = gvs_heval(phip, h * kp1, phi, h * dpe, tc);
                                u = uc; vu = vuc; mu = 0.0f; vmu = vmuc;
                                float inv_r = m * uc, r32 = rc * sqrtf(rc);
                                float nsq = 1.0f - 3.0f * inv_r + (2.0f * s_orb * a * sqrt_m) / r32;
                                float den = 1.0f + (s_orb * sqrt_m * (a - lz)) / r32;
                                if (nsq > 0.0f && den > 1e-6f) {
                                    redshift = sqrtf(nsq) / den;
                                    float g2 = redshift * redshift;
                                    intensity = g2 * g2 * inv_r * inv_r * inv_r *
                                                fmaxf(0.0f, 1.0f - sqrtf(r_isco * uc));
                                }
                                rst = BM_GR_RAY_DISK;
                                break;
                            }
                        }
                    }
                    if (u >= u_cap || u2 >= u_cap || u3 >= u_cap) {
                        rst = BM_GR_RAY_CAPTURED;
                        break;
                    }
                    if (u <= u_esc && vu < 0.0f) {
                        float un = u, vun = vu, mun = mu, vmun = vmu, phin = phi;
                        float tc = gvs_hroot(up, h * vup, un, h * vun, u_esc);
                        float dpe = gvs_kerr_dphi(un, mun, m, a, a2, lz);
                        u = u_esc;
                        vu = gvs_hderiv(up, h * vup, un, h * vun, tc) / h;
                        mu = gvs_heval(mup, h * vmup, mun, h * vmun, tc);
                        vmu = gvs_hderiv(mup, h * vmup, mun, h * vmun, tc) / h;
                        phi = gvs_heval(phip, h * kp1, phin, h * dpe, tc);
                        rst = BM_GR_RAY_ESCAPED;
                        break;
                    }
                }
                float p_ue = fmaf(Au, u * u, 1.0f);
                float del_ue = 1.0f + u * fmaf(a2, u, -2.0f * m);
                float U_e = fmaf(p_ue, p_ue, -K * u * u * del_ue);
                float mu2_e = mu * mu, Th_e = q + mu2_e * fmaf(-a2, mu2_e, c2);
                float *o = ro + 8u * (size_t)idx;
                o[0] = u > 1e-12f ? (1.0f / u) : p->r_escape;
                o[1] = mu; o[2] = phi; o[3] = redshift; o[4] = intensity;
                o[5] = fabsf(fmaf(vu, vu, -U_e)) / fmaxf(p_ue * p_ue, 1.0f) +
                       fabsf(fmaf(vmu, vmu, -Th_e)) / fmaxf(K, m2);
                float om2 = fmaf(-mu, mu, 1.0f);
                o[6] = om2 > 1e-6f ? ((vmu * vmu + mu2_e * lz * lz) / om2 - a2 * mu2_e) : q;
                o[7] = lz;
                st[idx] = rst;
            }
        }
    });
}

// MPSGraph Kerr RK4 helper (8-step chunked graph + init + finalize)
static MPSGraphTensor *gvs_mps_dphi(MPSGraph *g, MPSGraphTensor *u,
                                    MPSGraphTensor *mu, MPSGraphTensor *lz,
                                    float m, float a, float a2)
{
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_m2 = [g constantWithScalar:-2.0 * m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a2 = [g constantWithScalar:a2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a = [g constantWithScalar:a dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2m = [g constantWithScalar:2.0 * m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_e5 = [g constantWithScalar:1e-5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_e12 = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *del = [g additionWithPrimaryTensor:one
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:u
                                                                          secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_a2 secondaryTensor:u name:nil]
                                                                                                       secondaryTensor:c_m2 name:nil] name:nil] name:nil];
    del = [g maximumWithPrimaryTensor:del secondaryTensor:c_e5 name:nil];
    MPSGraphTensor *num = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_a secondaryTensor:u name:nil]
                                             secondaryTensor:[g subtractionWithPrimaryTensor:c_2m
                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_a secondaryTensor:lz name:nil]
                                                                                                                secondaryTensor:u name:nil] name:nil] name:nil];
    MPSGraphTensor *t1 = [g divisionWithPrimaryTensor:num secondaryTensor:del name:nil];
    MPSGraphTensor *s2 = [g subtractionWithPrimaryTensor:one
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:mu secondaryTensor:mu name:nil] name:nil];
    s2 = [g maximumWithPrimaryTensor:s2 secondaryTensor:c_e12 name:nil];
    MPSGraphTensor *t2 = [g divisionWithPrimaryTensor:lz secondaryTensor:s2 name:nil];
    return [g additionWithPrimaryTensor:t1 secondaryTensor:t2 name:nil];
}

static int gvs_build_mps_kerr(gvs_state *s)
{
    const bm_gr_kerr_ray_params *p = &s->kerr_p;
    const uint32_t nr = p->n_rays;
    const float m = p->mass, a = p->spin, a2 = a * a, m2 = m * m;
    const float sin_th = (float)sin((double)p->theta_obs);
    const float cos_th = (float)cos((double)p->theta_obs);
    const float rp = (float)((double)m + sqrt(fmax(0.0, (double)m2 - (double)a2)));
    const float r_isco = (float)gvs_kerr_isco(m, a, p->retrograde);
    const float r_din = p->r_disk_in > 0.0f ? p->r_disk_in : r_isco;
    const float r_dout = p->r_disk_out;
    const float u0_v = 1.0f / p->r_obs, u_esc_v = 1.0f / p->r_escape;
    const float u_cap_v = 1.0f / (rp + 0.005f * m);
    const float s_orb = p->retrograde ? -1.0f : 1.0f, sqrt_m = sqrtf(m);

    // State tensor: [9, nr] = {u, vu, mu, vmu, phi, active(0/1), status, redshift, intensity}
    // Const tensor: [6, nr] = {lz, q, K, Au, c2, h_base}
    NSArray<NSNumber *> *sh_in = @[@(nr), @(2)];
    NSArray<NSNumber *> *sh_st = @[@(9), @(nr)];
    NSArray<NSNumber *> *sh_cs = @[@(6), @(nr)];
    NSArray<NSNumber *> *sh_out = @[@(nr), @(8)];
    s->mtmp[0] = gvs_alloc_shared((size_t)9u * nr * 4u);
    s->mtmp[1] = gvs_alloc_shared((size_t)9u * nr * 4u);
    s->mtmp[2] = gvs_alloc_shared((size_t)6u * nr * 4u);
    if (!s->mtmp[0] || !s->mtmp[1] || !s->mtmp[2]) return 0;

    // Graph 0: Init [nr, 2] -> state[9, nr] + const[6, nr]
    MPSGraph *g0 = [[MPSGraph alloc] init];
    MPSGraphTensor *p_in = [g0 placeholderWithShape:sh_in dataType:MPSDataTypeFloat32 name:@"in"];
    MPSGraphTensor *al = [g0 squeezeTensor:[g0 sliceTensor:p_in dimension:1 start:0 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *be = [g0 squeezeTensor:[g0 sliceTensor:p_in dimension:1 start:1 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *c_sth = [g0 constantWithScalar:sin_th dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_cth = [g0 constantWithScalar:cos_th dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_cth2 = [g0 constantWithScalar:cos_th * cos_th dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a = [g0 constantWithScalar:a dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_a2 = [g0 constantWithScalar:a2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_u0 = [g0 constantWithScalar:u0_v dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_one = [g0 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_zero = [g0 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *lz = [g0 negativeWithTensor:[g0 multiplicationWithPrimaryTensor:al secondaryTensor:c_sth name:nil] name:nil];
    MPSGraphTensor *q = [g0 additionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:be secondaryTensor:be name:nil]
                                      secondaryTensor:[g0 multiplicationWithPrimaryTensor:c_cth2
                                                                          secondaryTensor:[g0 subtractionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:al secondaryTensor:al name:nil]
                                                                                                           secondaryTensor:c_a2 name:nil] name:nil] name:nil];
    MPSGraphTensor *ap = [g0 additionWithPrimaryTensor:al secondaryTensor:[g0 constantWithScalar:a * sin_th dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *K = [g0 additionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:ap secondaryTensor:ap name:nil]
                                      secondaryTensor:[g0 multiplicationWithPrimaryTensor:be secondaryTensor:be name:nil] name:nil];
    MPSGraphTensor *Au = [g0 multiplicationWithPrimaryTensor:c_a secondaryTensor:[g0 subtractionWithPrimaryTensor:c_a secondaryTensor:lz name:nil] name:nil];
    MPSGraphTensor *c2 = [g0 subtractionWithPrimaryTensor:[g0 subtractionWithPrimaryTensor:c_a2 secondaryTensor:q name:nil]
                                          secondaryTensor:[g0 multiplicationWithPrimaryTensor:lz secondaryTensor:lz name:nil] name:nil];
    MPSGraphTensor *hb = [g0 divisionWithPrimaryTensor:[g0 constantWithScalar:p->step_size dataType:MPSDataTypeFloat32]
                                       secondaryTensor:[g0 squareRootWithTensor:[g0 additionWithPrimaryTensor:K secondaryTensor:[g0 constantWithScalar:4.0 * m2 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    MPSGraphTensor *pu0 = [g0 additionWithPrimaryTensor:c_one secondaryTensor:[g0 multiplicationWithPrimaryTensor:Au secondaryTensor:[g0 constantWithScalar:u0_v * u0_v dataType:MPSDataTypeFloat32] name:nil] name:nil];
    float del_u0 = 1.0f + u0_v * (a2 * u0_v - 2.0f * m);
    MPSGraphTensor *U0 = [g0 subtractionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:pu0 secondaryTensor:pu0 name:nil]
                                          secondaryTensor:[g0 multiplicationWithPrimaryTensor:K secondaryTensor:[g0 constantWithScalar:u0_v * u0_v * del_u0 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *vu0 = [g0 squareRootWithTensor:[g0 maximumWithPrimaryTensor:U0 secondaryTensor:c_zero name:nil] name:nil];
    MPSGraphTensor *vmu0 = [g0 multiplicationWithPrimaryTensor:be secondaryTensor:c_sth name:nil];
    MPSGraphTensor *u_vec = [g0 additionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:al secondaryTensor:c_zero name:nil] secondaryTensor:c_u0 name:nil];
    MPSGraphTensor *mu_vec = [g0 additionWithPrimaryTensor:[g0 multiplicationWithPrimaryTensor:al secondaryTensor:c_zero name:nil] secondaryTensor:c_cth name:nil];
    MPSGraphTensor *z_vec = [g0 multiplicationWithPrimaryTensor:al secondaryTensor:c_zero name:nil];
    MPSGraphTensor *act_vec = [g0 additionWithPrimaryTensor:z_vec secondaryTensor:c_one name:nil];
    MPSGraphTensor *st_vec = [g0 additionWithPrimaryTensor:z_vec secondaryTensor:[g0 constantWithScalar:3.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *st_out0 = [g0 stackTensors:@[u_vec, vu0, mu_vec, vmu0, z_vec, act_vec, st_vec, z_vec, z_vec] axis:0 name:nil];
    MPSGraphTensor *cs_out0 = [g0 stackTensors:@[lz, q, K, Au, c2, hb] axis:0 name:nil];
    MPSGraphShapedType *st_in = [[MPSGraphShapedType alloc] initWithShape:sh_in dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mb0, g0, @[p_in], @[st_in], @[st_out0, cs_out0])) return 0;

    // Graph 1: 4 RK4 steps per encode (exact u=1/r + Hermite disk/escape)
    s->mps_chunk = (p->n_steps >= 4u && (p->n_steps % 4u) == 0u) ? 4u : 1u;
    MPSGraph *g1 = [[MPSGraph alloc] init];
    MPSGraphTensor *p_st = [g1 placeholderWithShape:sh_st dataType:MPSDataTypeFloat32 name:@"st"];
    MPSGraphTensor *p_cs = [g1 placeholderWithShape:sh_cs dataType:MPSDataTypeFloat32 name:@"cs"];
    MPSGraphTensor *u = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *vu = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *mu = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *vmu = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *phi = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *act = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:5 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *rst = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:6 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *gsh = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:7 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *itn = [g1 squeezeTensor:[g1 sliceTensor:p_st dimension:0 start:8 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *g_lz = [g1 squeezeTensor:[g1 sliceTensor:p_cs dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *g_K = [g1 squeezeTensor:[g1 sliceTensor:p_cs dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *g_Au = [g1 squeezeTensor:[g1 sliceTensor:p_cs dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *g_c2 = [g1 squeezeTensor:[g1 sliceTensor:p_cs dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *g_hb = [g1 squeezeTensor:[g1 sliceTensor:p_cs dimension:0 start:5 length:1 name:nil] axis:0 name:nil];

    MPSGraphTensor *g1_one = [g1 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_zero = [g1 constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_half = [g1 constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_two = [g1 constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_h6c = [g1 constantWithScalar:1.0 / 6.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_m = [g1 constantWithScalar:m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_3m = [g1 constantWithScalar:3.0 * m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_na22 = [g1 constantWithScalar:-2.0 * a2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_ucap = [g1 constantWithScalar:u_cap_v dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_uesc = [g1 constantWithScalar:u_esc_v dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_udin = [g1 constantWithScalar:1.0 / r_din dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_udout = [g1 constantWithScalar:r_dout > 0.0f ? (1.0 / r_dout) : 1e30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_risco = [g1 constantWithScalar:r_isco dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_eps = [g1 constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_s1 = [g1 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_s2 = [g1 constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_2as = [g1 constantWithScalar:2.0 * s_orb * a * sqrt_m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_sm = [g1 constantWithScalar:s_orb * sqrt_m dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1_a = [g1 constantWithScalar:a dataType:MPSDataTypeFloat32];

    for (uint32_t cs = 0u; cs < s->mps_chunk; cs++) {
        MPSGraphTensor *up = u, *vup = vu, *mup = mu, *vmup = vmu, *phip = phi;
        MPSGraphTensor *h = [g1 divisionWithPrimaryTensor:g_hb secondaryTensor:[g1 additionWithPrimaryTensor:g1_one secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_m secondaryTensor:u name:nil] name:nil] name:nil];
        MPSGraphTensor *hh = [g1 multiplicationWithPrimaryTensor:g1_half secondaryTensor:h name:nil];

        #define GVS_KERR_RHS(U_, VU_, MU_, VMU_, KU_, KVU_, KM_, KVM_, KP_) do { \
            KU_ = VU_; \
            MPSGraphTensor *u2_ = [g1 multiplicationWithPrimaryTensor:U_ secondaryTensor:U_ name:nil]; \
            MPSGraphTensor *p1_ = [g1 multiplicationWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:g_Au name:nil] secondaryTensor:[g1 additionWithPrimaryTensor:g1_one secondaryTensor:[g1 multiplicationWithPrimaryTensor:g_Au secondaryTensor:u2_ name:nil] name:nil] name:nil]; \
            MPSGraphTensor *p2_ = [g1 multiplicationWithPrimaryTensor:U_ secondaryTensor:[g1 additionWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:g1_na22 secondaryTensor:g_K name:nil] secondaryTensor:U_ name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_3m secondaryTensor:g_K name:nil] name:nil] name:nil]; \
            KVU_ = [g1 multiplicationWithPrimaryTensor:U_ secondaryTensor:[g1 additionWithPrimaryTensor:[g1 subtractionWithPrimaryTensor:p1_ secondaryTensor:g_K name:nil] secondaryTensor:p2_ name:nil] name:nil]; \
            KM_ = VMU_; \
            KVM_ = [g1 multiplicationWithPrimaryTensor:MU_ secondaryTensor:[g1 additionWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:g1_na22 secondaryTensor:[g1 multiplicationWithPrimaryTensor:MU_ secondaryTensor:MU_ name:nil] name:nil] secondaryTensor:g_c2 name:nil] name:nil]; \
            KP_ = gvs_mps_dphi(g1, U_, MU_, g_lz, m, a, a2); \
        } while (0)

        MPSGraphTensor *ku1, *kvu1, *km1, *kvm1, *kp1;
        GVS_KERR_RHS(u, vu, mu, vmu, ku1, kvu1, km1, kvm1, kp1);
        MPSGraphTensor *u2 = [g1 additionWithPrimaryTensor:u secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:ku1 name:nil] name:nil];
        MPSGraphTensor *vu2 = [g1 additionWithPrimaryTensor:vu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:kvu1 name:nil] name:nil];
        MPSGraphTensor *mu2 = [g1 additionWithPrimaryTensor:mu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:km1 name:nil] name:nil];
        MPSGraphTensor *vmu2 = [g1 additionWithPrimaryTensor:vmu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:kvm1 name:nil] name:nil];
        MPSGraphTensor *ku2, *kvu2, *km2, *kvm2, *kp2;
        GVS_KERR_RHS(u2, vu2, mu2, vmu2, ku2, kvu2, km2, kvm2, kp2);
        MPSGraphTensor *u3 = [g1 additionWithPrimaryTensor:u secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:ku2 name:nil] name:nil];
        MPSGraphTensor *vu3 = [g1 additionWithPrimaryTensor:vu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:kvu2 name:nil] name:nil];
        MPSGraphTensor *mu3 = [g1 additionWithPrimaryTensor:mu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:km2 name:nil] name:nil];
        MPSGraphTensor *vmu3 = [g1 additionWithPrimaryTensor:vmu secondaryTensor:[g1 multiplicationWithPrimaryTensor:hh secondaryTensor:kvm2 name:nil] name:nil];
        MPSGraphTensor *ku3, *kvu3, *km3, *kvm3, *kp3;
        GVS_KERR_RHS(u3, vu3, mu3, vmu3, ku3, kvu3, km3, kvm3, kp3);
        MPSGraphTensor *u4 = [g1 additionWithPrimaryTensor:u secondaryTensor:[g1 multiplicationWithPrimaryTensor:h secondaryTensor:ku3 name:nil] name:nil];
        MPSGraphTensor *vu4 = [g1 additionWithPrimaryTensor:vu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h secondaryTensor:kvu3 name:nil] name:nil];
        MPSGraphTensor *mu4 = [g1 additionWithPrimaryTensor:mu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h secondaryTensor:km3 name:nil] name:nil];
        MPSGraphTensor *vmu4 = [g1 additionWithPrimaryTensor:vmu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h secondaryTensor:kvm3 name:nil] name:nil];
        MPSGraphTensor *ku4, *kvu4, *km4, *kvm4, *kp4;
        GVS_KERR_RHS(u4, vu4, mu4, vmu4, ku4, kvu4, km4, kvm4, kp4);
        #undef GVS_KERR_RHS

        MPSGraphTensor *h6 = [g1 multiplicationWithPrimaryTensor:h secondaryTensor:g1_h6c name:nil];
        MPSGraphTensor *un = [g1 additionWithPrimaryTensor:u secondaryTensor:[g1 multiplicationWithPrimaryTensor:h6 secondaryTensor:[g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:ku1 secondaryTensor:ku4 name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:[g1 additionWithPrimaryTensor:ku2 secondaryTensor:ku3 name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *vun = [g1 additionWithPrimaryTensor:vu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h6 secondaryTensor:[g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:kvu1 secondaryTensor:kvu4 name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:[g1 additionWithPrimaryTensor:kvu2 secondaryTensor:kvu3 name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *mun = [g1 additionWithPrimaryTensor:mu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h6 secondaryTensor:[g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:km1 secondaryTensor:km4 name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:[g1 additionWithPrimaryTensor:km2 secondaryTensor:km3 name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *vmun = [g1 additionWithPrimaryTensor:vmu secondaryTensor:[g1 multiplicationWithPrimaryTensor:h6 secondaryTensor:[g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:kvm1 secondaryTensor:kvm4 name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:[g1 additionWithPrimaryTensor:kvm2 secondaryTensor:kvm3 name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *phin = [g1 additionWithPrimaryTensor:phi secondaryTensor:[g1 multiplicationWithPrimaryTensor:h6 secondaryTensor:[g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:kp1 secondaryTensor:kp4 name:nil] secondaryTensor:[g1 multiplicationWithPrimaryTensor:g1_two secondaryTensor:[g1 additionWithPrimaryTensor:kp2 secondaryTensor:kp3 name:nil] name:nil] name:nil] name:nil] name:nil];

        MPSGraphTensor *is_act = [g1 greaterThanWithPrimaryTensor:act secondaryTensor:g1_half name:nil];
        // Disk crossing detection (linear root + cubic Hermite eval)
        MPSGraphTensor *cross = [g1 logicalORWithPrimaryTensor:[g1 logicalANDWithPrimaryTensor:[g1 greaterThanWithPrimaryTensor:mup secondaryTensor:g1_zero name:nil] secondaryTensor:[g1 lessThanOrEqualToWithPrimaryTensor:mun secondaryTensor:g1_zero name:nil] name:nil]
                                               secondaryTensor:[g1 logicalANDWithPrimaryTensor:[g1 lessThanWithPrimaryTensor:mup secondaryTensor:g1_zero name:nil] secondaryTensor:[g1 greaterThanOrEqualToWithPrimaryTensor:mun secondaryTensor:g1_zero name:nil] name:nil] name:nil];
        MPSGraphTensor *md = [g1 subtractionWithPrimaryTensor:mun secondaryTensor:mup name:nil];
        MPSGraphTensor *md_s = [g1 selectWithPredicateTensor:[g1 greaterThanWithPrimaryTensor:[g1 absoluteWithTensor:md name:nil] secondaryTensor:g1_eps name:nil] truePredicateTensor:md falsePredicateTensor:g1_one name:nil];
        MPSGraphTensor *tc_d = [g1 clampWithTensor:[g1 divisionWithPrimaryTensor:[g1 negativeWithTensor:mup name:nil] secondaryTensor:md_s name:nil] minValueTensor:g1_zero maxValueTensor:g1_one name:nil];
        MPSGraphTensor *uc_d = [g1 additionWithPrimaryTensor:up secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_d secondaryTensor:[g1 subtractionWithPrimaryTensor:un secondaryTensor:up name:nil] name:nil] name:nil];
        MPSGraphTensor *in_disk = [g1 logicalANDWithPrimaryTensor:[g1 logicalANDWithPrimaryTensor:is_act secondaryTensor:cross name:nil]
                                                  secondaryTensor:[g1 logicalANDWithPrimaryTensor:[g1 greaterThanOrEqualToWithPrimaryTensor:uc_d secondaryTensor:g1_udout name:nil] secondaryTensor:[g1 lessThanOrEqualToWithPrimaryTensor:uc_d secondaryTensor:g1_udin name:nil] name:nil] name:nil];
        MPSGraphTensor *uc_pos = [g1 maximumWithPrimaryTensor:uc_d secondaryTensor:g1_eps name:nil];
        MPSGraphTensor *rc_d = [g1 divisionWithPrimaryTensor:g1_one secondaryTensor:uc_pos name:nil];
        MPSGraphTensor *inv_r = [g1 multiplicationWithPrimaryTensor:g1_m secondaryTensor:uc_pos name:nil];
        MPSGraphTensor *r32 = [g1 multiplicationWithPrimaryTensor:rc_d secondaryTensor:[g1 squareRootWithTensor:rc_d name:nil] name:nil];
        MPSGraphTensor *nsq = [g1 additionWithPrimaryTensor:[g1 subtractionWithPrimaryTensor:g1_one secondaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:3.0 dataType:MPSDataTypeFloat32] secondaryTensor:inv_r name:nil] name:nil]
                                            secondaryTensor:[g1 divisionWithPrimaryTensor:g1_2as secondaryTensor:r32 name:nil] name:nil];
        MPSGraphTensor *den = [g1 additionWithPrimaryTensor:g1_one secondaryTensor:[g1 divisionWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:g1_sm secondaryTensor:[g1 subtractionWithPrimaryTensor:g1_a secondaryTensor:g_lz name:nil] name:nil] secondaryTensor:r32 name:nil] name:nil];
        MPSGraphTensor *gd = [g1 divisionWithPrimaryTensor:[g1 squareRootWithTensor:[g1 maximumWithPrimaryTensor:nsq secondaryTensor:g1_zero name:nil] name:nil] secondaryTensor:[g1 maximumWithPrimaryTensor:den secondaryTensor:[g1 constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *g2d = [g1 multiplicationWithPrimaryTensor:gd secondaryTensor:gd name:nil];
        MPSGraphTensor *fnt = [g1 multiplicationWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:inv_r secondaryTensor:[g1 multiplicationWithPrimaryTensor:inv_r secondaryTensor:inv_r name:nil] name:nil]
                                                  secondaryTensor:[g1 maximumWithPrimaryTensor:g1_zero secondaryTensor:[g1 subtractionWithPrimaryTensor:g1_one secondaryTensor:[g1 squareRootWithTensor:[g1 multiplicationWithPrimaryTensor:g1_risco secondaryTensor:uc_pos name:nil] name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *idisk = [g1 multiplicationWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:g2d secondaryTensor:g2d name:nil] secondaryTensor:fnt name:nil];
        MPSGraphTensor *phic_d = [g1 additionWithPrimaryTensor:phip secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_d secondaryTensor:[g1 subtractionWithPrimaryTensor:phin secondaryTensor:phip name:nil] name:nil] name:nil];
        MPSGraphTensor *vuc_d = [g1 additionWithPrimaryTensor:vup secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_d secondaryTensor:[g1 subtractionWithPrimaryTensor:vun secondaryTensor:vup name:nil] name:nil] name:nil];
        MPSGraphTensor *vmuc_d = [g1 additionWithPrimaryTensor:vmup secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_d secondaryTensor:[g1 subtractionWithPrimaryTensor:vmun secondaryTensor:vmup name:nil] name:nil] name:nil];

        MPSGraphTensor *act_after_d = [g1 logicalANDWithPrimaryTensor:is_act secondaryTensor:[g1 notWithTensor:in_disk name:nil] name:nil];
        MPSGraphTensor *cap = [g1 logicalANDWithPrimaryTensor:act_after_d
                                              secondaryTensor:[g1 logicalORWithPrimaryTensor:[g1 greaterThanOrEqualToWithPrimaryTensor:un secondaryTensor:g1_ucap name:nil]
                                                                             secondaryTensor:[g1 logicalORWithPrimaryTensor:[g1 greaterThanOrEqualToWithPrimaryTensor:u2 secondaryTensor:g1_ucap name:nil]
                                                                                                            secondaryTensor:[g1 greaterThanOrEqualToWithPrimaryTensor:u3 secondaryTensor:g1_ucap name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *act_after_c = [g1 logicalANDWithPrimaryTensor:act_after_d secondaryTensor:[g1 notWithTensor:cap name:nil] name:nil];
        MPSGraphTensor *esc = [g1 logicalANDWithPrimaryTensor:act_after_c
                                              secondaryTensor:[g1 logicalANDWithPrimaryTensor:[g1 lessThanOrEqualToWithPrimaryTensor:un secondaryTensor:g1_uesc name:nil]
                                                                              secondaryTensor:[g1 lessThanWithPrimaryTensor:vun secondaryTensor:g1_zero name:nil] name:nil] name:nil];
        MPSGraphTensor *ud_e = [g1 subtractionWithPrimaryTensor:un secondaryTensor:up name:nil];
        MPSGraphTensor *ud_es = [g1 selectWithPredicateTensor:[g1 greaterThanWithPrimaryTensor:[g1 absoluteWithTensor:ud_e name:nil] secondaryTensor:g1_eps name:nil] truePredicateTensor:ud_e falsePredicateTensor:g1_one name:nil];
        MPSGraphTensor *tc_e = [g1 clampWithTensor:[g1 divisionWithPrimaryTensor:[g1 subtractionWithPrimaryTensor:g1_uesc secondaryTensor:up name:nil] secondaryTensor:ud_es name:nil] minValueTensor:g1_zero maxValueTensor:g1_one name:nil];
        MPSGraphTensor *mue = [g1 additionWithPrimaryTensor:mup secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_e secondaryTensor:[g1 subtractionWithPrimaryTensor:mun secondaryTensor:mup name:nil] name:nil] name:nil];
        MPSGraphTensor *vmue = [g1 additionWithPrimaryTensor:vmup secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_e secondaryTensor:[g1 subtractionWithPrimaryTensor:vmun secondaryTensor:vmup name:nil] name:nil] name:nil];
        MPSGraphTensor *phie = [g1 additionWithPrimaryTensor:phip secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_e secondaryTensor:[g1 subtractionWithPrimaryTensor:phin secondaryTensor:phip name:nil] name:nil] name:nil];
        MPSGraphTensor *vue = [g1 additionWithPrimaryTensor:vup secondaryTensor:[g1 multiplicationWithPrimaryTensor:tc_e secondaryTensor:[g1 subtractionWithPrimaryTensor:vun secondaryTensor:vup name:nil] name:nil] name:nil];

        MPSGraphTensor *u_step = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:uc_d falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:g1_uesc falsePredicateTensor:un name:nil] name:nil];
        MPSGraphTensor *vu_step = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:vuc_d falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:vue falsePredicateTensor:vun name:nil] name:nil];
        MPSGraphTensor *mu_step = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:g1_zero falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:mue falsePredicateTensor:mun name:nil] name:nil];
        MPSGraphTensor *vmu_step = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:vmuc_d falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:vmue falsePredicateTensor:vmun name:nil] name:nil];
        MPSGraphTensor *phi_step = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:phic_d falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:phie falsePredicateTensor:phin name:nil] name:nil];

        u = [g1 selectWithPredicateTensor:is_act truePredicateTensor:u_step falsePredicateTensor:u name:nil];
        vu = [g1 selectWithPredicateTensor:is_act truePredicateTensor:vu_step falsePredicateTensor:vu name:nil];
        mu = [g1 selectWithPredicateTensor:is_act truePredicateTensor:mu_step falsePredicateTensor:mu name:nil];
        vmu = [g1 selectWithPredicateTensor:is_act truePredicateTensor:vmu_step falsePredicateTensor:vmu name:nil];
        phi = [g1 selectWithPredicateTensor:is_act truePredicateTensor:phi_step falsePredicateTensor:phi name:nil];
        gsh = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:gd falsePredicateTensor:gsh name:nil];
        itn = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:idisk falsePredicateTensor:itn name:nil];
        rst = [g1 selectWithPredicateTensor:in_disk truePredicateTensor:g1_s2 falsePredicateTensor:[g1 selectWithPredicateTensor:cap truePredicateTensor:g1_s1 falsePredicateTensor:[g1 selectWithPredicateTensor:esc truePredicateTensor:g1_zero falsePredicateTensor:rst name:nil] name:nil] name:nil];
        MPSGraphTensor *still = [g1 logicalANDWithPrimaryTensor:act_after_c secondaryTensor:[g1 notWithTensor:esc name:nil] name:nil];
        act = [g1 selectWithPredicateTensor:still truePredicateTensor:g1_one falsePredicateTensor:g1_zero name:nil];
    }
    MPSGraphTensor *st_out1 = [g1 stackTensors:@[u, vu, mu, vmu, phi, act, rst, gsh, itn] axis:0 name:nil];
    MPSGraphShapedType *st_s = [[MPSGraphShapedType alloc] initWithShape:sh_st dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_c = [[MPSGraphShapedType alloc] initWithShape:sh_cs dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mb1, g1, @[p_st, p_cs], @[st_s, st_c], @[st_out1])) return 0;

    // Graph 2: Finalize state[9, nr] + const[6, nr] -> out[nr, 8]
    MPSGraph *g2 = [[MPSGraph alloc] init];
    MPSGraphTensor *f_st = [g2 placeholderWithShape:sh_st dataType:MPSDataTypeFloat32 name:@"st"];
    MPSGraphTensor *f_cs = [g2 placeholderWithShape:sh_cs dataType:MPSDataTypeFloat32 name:@"cs"];
    MPSGraphTensor *fu = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fvu = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fmu = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fvmu = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fphi = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fgsh = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:7 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fitn = [g2 squeezeTensor:[g2 sliceTensor:f_st dimension:0 start:8 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *flz = [g2 squeezeTensor:[g2 sliceTensor:f_cs dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fq = [g2 squeezeTensor:[g2 sliceTensor:f_cs dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fK = [g2 squeezeTensor:[g2 sliceTensor:f_cs dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fAu = [g2 squeezeTensor:[g2 sliceTensor:f_cs dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *fc2 = [g2 squeezeTensor:[g2 sliceTensor:f_cs dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *f_one = [g2 constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *f_eps = [g2 constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *f_a2 = [g2 constantWithScalar:a2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *f_m2 = [g2 constantWithScalar:m2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *fu2 = [g2 multiplicationWithPrimaryTensor:fu secondaryTensor:fu name:nil];
    MPSGraphTensor *fpue = [g2 additionWithPrimaryTensor:f_one secondaryTensor:[g2 multiplicationWithPrimaryTensor:fAu secondaryTensor:fu2 name:nil] name:nil];
    MPSGraphTensor *fdel = [g2 additionWithPrimaryTensor:f_one secondaryTensor:[g2 multiplicationWithPrimaryTensor:fu secondaryTensor:[g2 additionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:f_a2 secondaryTensor:fu name:nil] secondaryTensor:[g2 constantWithScalar:-2.0 * m dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    MPSGraphTensor *fUe = [g2 subtractionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fpue secondaryTensor:fpue name:nil] secondaryTensor:[g2 multiplicationWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fK secondaryTensor:fu2 name:nil] secondaryTensor:fdel name:nil] name:nil];
    MPSGraphTensor *fmu2 = [g2 multiplicationWithPrimaryTensor:fmu secondaryTensor:fmu name:nil];
    MPSGraphTensor *fThe = [g2 additionWithPrimaryTensor:fq secondaryTensor:[g2 multiplicationWithPrimaryTensor:fmu2 secondaryTensor:[g2 subtractionWithPrimaryTensor:fc2 secondaryTensor:[g2 multiplicationWithPrimaryTensor:f_a2 secondaryTensor:fmu2 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *fham = [g2 additionWithPrimaryTensor:[g2 divisionWithPrimaryTensor:[g2 absoluteWithTensor:[g2 subtractionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fvu secondaryTensor:fvu name:nil] secondaryTensor:fUe name:nil] name:nil] secondaryTensor:[g2 maximumWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fpue secondaryTensor:fpue name:nil] secondaryTensor:f_one name:nil] name:nil]
                                         secondaryTensor:[g2 divisionWithPrimaryTensor:[g2 absoluteWithTensor:[g2 subtractionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fvmu secondaryTensor:fvmu name:nil] secondaryTensor:fThe name:nil] name:nil] secondaryTensor:[g2 maximumWithPrimaryTensor:fK secondaryTensor:f_m2 name:nil] name:nil] name:nil];
    MPSGraphTensor *fom2 = [g2 subtractionWithPrimaryTensor:f_one secondaryTensor:fmu2 name:nil];
    MPSGraphTensor *fqe = [g2 selectWithPredicateTensor:[g2 greaterThanWithPrimaryTensor:fom2 secondaryTensor:[g2 constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil]
                                             truePredicateTensor:[g2 subtractionWithPrimaryTensor:[g2 divisionWithPrimaryTensor:[g2 additionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:fvmu secondaryTensor:fvmu name:nil] secondaryTensor:[g2 multiplicationWithPrimaryTensor:fmu2 secondaryTensor:[g2 multiplicationWithPrimaryTensor:flz secondaryTensor:flz name:nil] name:nil] name:nil] secondaryTensor:[g2 maximumWithPrimaryTensor:fom2 secondaryTensor:[g2 constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil] secondaryTensor:[g2 multiplicationWithPrimaryTensor:f_a2 secondaryTensor:fmu2 name:nil] name:nil]
                                            falsePredicateTensor:fq name:nil];
    MPSGraphTensor *fre = [g2 selectWithPredicateTensor:[g2 greaterThanWithPrimaryTensor:fu secondaryTensor:f_eps name:nil]
                                             truePredicateTensor:[g2 divisionWithPrimaryTensor:f_one secondaryTensor:[g2 maximumWithPrimaryTensor:fu secondaryTensor:f_eps name:nil] name:nil]
                                            falsePredicateTensor:[g2 constantWithScalar:p->r_escape dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *f_out = [g2 stackTensors:@[fre, fmu, fphi, fgsh, fitn, fham, fqe, flz] axis:1 name:nil];
    if (!gvs_bundle_compile(&s->mb2, g2, @[f_st, f_cs], @[st_s, st_c], @[f_out])) return 0;

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_in dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh_st dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh_st dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_cs = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh_cs dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_out dataType:MPSDataTypeFloat32];
    gvs_args_build(&s->mb0, @[td_in], @[td_s0, td_cs], &s->ma0);
    gvs_args_build(&s->mb1, @[td_s0, td_cs], @[td_s1], &s->ma1);
    gvs_args_build(&s->mb1, @[td_s1, td_cs], @[td_s0], &s->ma2);
    uint32_t n_iters = p->n_steps / s->mps_chunk;
    gvs_args_build(&s->mb2, @[(n_iters & 1u) ? td_s1 : td_s0, td_cs], @[td_out], &s->ma3);
    return 1;
}

static bm_status gvs_base_kerr_mps(gvs_state *s, gvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    gvs_encode_mps(mcb, &s->mb0, &s->ma0, c);
    uint32_t n_iters = s->kerr_p.n_steps / s->mps_chunk;
    for (uint32_t it = 0u; it < n_iters; it++) {
        gvs_encode_mps(mcb, &s->mb1, (it & 1u) ? &s->ma2 : &s->ma1, c);
    }
    gvs_encode_mps(mcb, &s->mb2, &s->ma3, c);
    return gvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 2: gpu.gr.bssn.f32 (MPSGraph, vDSP+10c GCD, 10c GCD)
// ===========================================================================

static const int g_vs_sym[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};

static inline int gvs_bssn_wrap(int i, int n)
{
    int r = i % n;
    return r < 0 ? r + n : r;
}

static inline float gvs_bat(const float *f, int x, int y, int z, int nx, int ny, int nz)
{
    return f[((size_t)gvs_bssn_wrap(z, nz) * (size_t)ny + (size_t)gvs_bssn_wrap(y, ny)) * (size_t)nx +
             (size_t)gvs_bssn_wrap(x, nx)];
}

static void gvs_bssn_eval_pt(const float *u, size_t N, int x, int y, int z,
                             const bm_gr_bssn_params *p, float rhs[24],
                             float *Ho, float Mo[3], int want_rhs)
{
    int nx = (int)p->nx, ny = (int)p->ny, nz = (int)p->nz;
    size_t idx = ((size_t)z * (size_t)ny + (size_t)y) * (size_t)nx + (size_t)x;
    float i12x = 1.0f / (12.0f * p->dx), i12y = 1.0f / (12.0f * p->dy), i12z = 1.0f / (12.0f * p->dz);
    float i12x2 = 1.0f / (12.0f * p->dx * p->dx), i12y2 = 1.0f / (12.0f * p->dy * p->dy), i12z2 = 1.0f / (12.0f * p->dz * p->dz);
    float i144xy = 1.0f / (144.0f * p->dx * p->dy), i144xz = 1.0f / (144.0f * p->dx * p->dz), i144yz = 1.0f / (144.0f * p->dy * p->dz);

    #define D1X(F_) ((gvs_bat(F_,x-2,y,z,nx,ny,nz) - 8.0f*gvs_bat(F_,x-1,y,z,nx,ny,nz) + 8.0f*gvs_bat(F_,x+1,y,z,nx,ny,nz) - gvs_bat(F_,x+2,y,z,nx,ny,nz)) * i12x)
    #define D1Y(F_) ((gvs_bat(F_,x,y-2,z,nx,ny,nz) - 8.0f*gvs_bat(F_,x,y-1,z,nx,ny,nz) + 8.0f*gvs_bat(F_,x,y+1,z,nx,ny,nz) - gvs_bat(F_,x,y+2,z,nx,ny,nz)) * i12y)
    #define D1Z(F_) ((gvs_bat(F_,x,y,z-2,nx,ny,nz) - 8.0f*gvs_bat(F_,x,y,z-1,nx,ny,nz) + 8.0f*gvs_bat(F_,x,y,z+1,nx,ny,nz) - gvs_bat(F_,x,y,z+2,nx,ny,nz)) * i12z)
    #define D2X(F_) ((-gvs_bat(F_,x-2,y,z,nx,ny,nz) + 16.0f*gvs_bat(F_,x-1,y,z,nx,ny,nz) - 30.0f*F_[idx] + 16.0f*gvs_bat(F_,x+1,y,z,nx,ny,nz) - gvs_bat(F_,x+2,y,z,nx,ny,nz)) * i12x2)
    #define D2Y(F_) ((-gvs_bat(F_,x,y-2,z,nx,ny,nz) + 16.0f*gvs_bat(F_,x,y-1,z,nx,ny,nz) - 30.0f*F_[idx] + 16.0f*gvs_bat(F_,x,y+1,z,nx,ny,nz) - gvs_bat(F_,x,y+2,z,nx,ny,nz)) * i12y2)
    #define D2Z(F_) ((-gvs_bat(F_,x,y,z-2,nx,ny,nz) + 16.0f*gvs_bat(F_,x,y,z-1,nx,ny,nz) - 30.0f*F_[idx] + 16.0f*gvs_bat(F_,x,y,z+1,nx,ny,nz) - gvs_bat(F_,x,y,z+2,nx,ny,nz)) * i12z2)

    static const int off4[4] = {-2, -1, 1, 2};
    static const float wt4[4] = {1.0f, -8.0f, 8.0f, -1.0f};
    #define D2XY(F_, OUT_) do { float a_=0.0f; for(int j_=0;j_<4;j_++){ float r_=0.0f; for(int i_=0;i_<4;i_++) r_+=wt4[i_]*gvs_bat(F_,x+off4[i_],y+off4[j_],z,nx,ny,nz); a_+=wt4[j_]*r_; } OUT_=a_*i144xy; } while(0)
    #define D2XZ(F_, OUT_) do { float a_=0.0f; for(int k_=0;k_<4;k_++){ float r_=0.0f; for(int i_=0;i_<4;i_++) r_+=wt4[i_]*gvs_bat(F_,x+off4[i_],y,z+off4[k_],nx,ny,nz); a_+=wt4[k_]*r_; } OUT_=a_*i144xz; } while(0)
    #define D2YZ(F_, OUT_) do { float a_=0.0f; for(int k_=0;k_<4;k_++){ float r_=0.0f; for(int j_=0;j_<4;j_++) r_+=wt4[j_]*gvs_bat(F_,x,y+off4[j_],z+off4[k_],nx,ny,nz); a_+=wt4[k_]*r_; } OUT_=a_*i144yz; } while(0)

    float phi = u[idx], K = u[7u * N + idx], alpha = u[17u * N + idx];
    float gt[6], At[6], Gam[3], beta[3], Bv[3];
    for (int a = 0; a < 6; a++) { gt[a] = u[(size_t)(1 + a) * N + idx]; At[a] = u[(size_t)(8 + a) * N + idx]; }
    for (int i = 0; i < 3; i++) { Gam[i] = u[(size_t)(14 + i) * N + idx]; beta[i] = u[(size_t)(18 + i) * N + idx]; Bv[i] = u[(size_t)(21 + i) * N + idx]; }
    float c00 = gt[3]*gt[5]-gt[4]*gt[4], c01 = -(gt[1]*gt[5]-gt[4]*gt[2]), c02 = gt[1]*gt[4]-gt[3]*gt[2];
    float c11 = gt[0]*gt[5]-gt[2]*gt[2], c12 = -(gt[0]*gt[4]-gt[1]*gt[2]), c22 = gt[0]*gt[3]-gt[1]*gt[1];
    float det = gt[0]*c00 + gt[1]*c01 + gt[2]*c02;
    float gi[6] = {c00/det, c01/det, c02/det, c11/det, c12/det, c22/det};

    float dphi[3] = {D1X(u), D1Y(u), D1Z(u)};
    float d2phi[6];
    d2phi[0] = D2X(u); D2XY(u, d2phi[1]); D2XZ(u, d2phi[2]);
    d2phi[3] = D2Y(u); D2YZ(u, d2phi[4]); d2phi[5] = D2Z(u);

    float dgt[3][6], lap_gt[6];
    for (int a = 0; a < 6; a++) {
        const float *fg = u + (size_t)(1 + a) * N;
        dgt[0][a] = D1X(fg); dgt[1][a] = D1Y(fg); dgt[2][a] = D1Z(fg);
        float dxx = D2X(fg), dyy = D2Y(fg), dzz = D2Z(fg), dxy, dxz, dyz;
        D2XY(fg, dxy); D2XZ(fg, dxz); D2YZ(fg, dyz);
        lap_gt[a] = gi[0]*dxx + gi[3]*dyy + gi[5]*dzz + 2.0f*(gi[1]*dxy + gi[2]*dxz + gi[4]*dyz);
    }
    float Gl[3][3][3], Gu[3][3][3];
    for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        Gl[k][i][j] = 0.5f * (dgt[i][g_vs_sym[j][k]] + dgt[j][g_vs_sym[i][k]] - dgt[k][g_vs_sym[i][j]]);
    for (int m = 0; m < 3; m++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        float s = 0.0f; for (int k = 0; k < 3; k++) s += gi[g_vs_sym[m][k]] * Gl[k][i][j];
        Gu[m][i][j] = s;
    }
    float dGam[3][3];
    for (int c = 0; c < 3; c++) {
        const float *fG = u + (size_t)(14 + c) * N;
        dGam[0][c] = D1X(fG); dGam[1][c] = D1Y(fG); dGam[2][c] = D1Z(fG);
    }
    float Rt[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        float t1 = -0.5f * lap_gt[a], t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
        for (int k = 0; k < 3; k++) {
            t2 += 0.5f * (gt[g_vs_sym[k][i]]*dGam[j][k] + gt[g_vs_sym[k][j]]*dGam[i][k]);
            t3 += Gam[k] * 0.5f * (Gl[i][j][k] + Gl[j][i][k]);
        }
        for (int l = 0; l < 3; l++) for (int m = 0; m < 3; m++) {
            float inn = 0.0f;
            for (int k = 0; k < 3; k++)
                inn += Gu[k][l][i]*Gl[j][k][m] + Gu[k][l][j]*Gl[i][k][m] + Gu[k][i][m]*Gl[k][l][j];
            t4 += gi[g_vs_sym[l][m]] * inn;
        }
        Rt[a] = t1 + t2 + t3 + t4;
    }
    float D2phi[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        float gt_ = 0.0f; for (int k = 0; k < 3; k++) gt_ += Gu[k][i][j]*dphi[k];
        D2phi[a] = d2phi[a] - gt_;
    }
    float tr_D2p = gi[0]*D2phi[0] + gi[3]*D2phi[3] + gi[5]*D2phi[5] + 2.0f*(gi[1]*D2phi[1] + gi[2]*D2phi[2] + gi[4]*D2phi[4]);
    float dphi_sq = 0.0f;
    for (int l = 0; l < 3; l++) for (int m = 0; m < 3; m++) dphi_sq += gi[g_vs_sym[l][m]] * dphi[l] * dphi[m];
    float Rp[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        Rp[a] = Rt[a] - 2.0f*D2phi[a] - 2.0f*gt[a]*tr_D2p + 4.0f*dphi[i]*dphi[j] - 4.0f*gt[a]*dphi_sq;
    }
    float em4p = expf(-4.0f * phi);
    float R_sc = em4p * (gi[0]*Rp[0] + gi[3]*Rp[3] + gi[5]*Rp[5] + 2.0f*(gi[1]*Rp[1] + gi[2]*Rp[2] + gi[4]*Rp[4]));
    float Am[3][3], Au_m[3][3], Asq = 0.0f;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        float s = 0.0f; for (int k = 0; k < 3; k++) s += gi[g_vs_sym[i][k]] * At[g_vs_sym[k][j]];
        Am[i][j] = s;
    }
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        float s = 0.0f; for (int k = 0; k < 3; k++) s += Am[i][k] * gi[g_vs_sym[k][j]];
        Au_m[i][j] = s; Asq += Am[i][j] * Am[j][i];
    }
    const float *fK = u + 7u * N;
    float dK[3] = {D1X(fK), D1Y(fK), D1Z(fK)};
    if (Ho != NULL) *Ho = R_sc + (2.0f / 3.0f) * K * K - Asq;
    if (Mo != NULL) {
        float dAt[3][6];
        for (int a = 0; a < 6; a++) {
            const float *fA = u + (size_t)(8 + a) * N;
            dAt[0][a] = D1X(fA); dAt[1][a] = D1Y(fA); dAt[2][a] = D1Z(fA);
        }
        for (int i = 0; i < 3; i++) {
            float dA = 0.0f, pt = 0.0f;
            for (int j = 0; j < 3; j++) {
                pt += Am[j][i] * dphi[j];
                for (int k = 0; k < 3; k++) {
                    float cv = dAt[j][g_vs_sym[i][k]];
                    for (int l = 0; l < 3; l++) cv -= Gu[l][j][i]*At[g_vs_sym[l][k]] + Gu[l][j][k]*At[g_vs_sym[i][l]];
                    dA += gi[g_vs_sym[j][k]] * cv;
                }
            }
            Mo[i] = dA + 6.0f * pt - (2.0f / 3.0f) * dK[i];
        }
    }
    if (!want_rhs) return;

    const float *fa = u + 17u * N;
    float da[3] = {D1X(fa), D1Y(fa), D1Z(fa)}, d2a[6];
    d2a[0] = D2X(fa); D2XY(fa, d2a[1]); D2XZ(fa, d2a[2]);
    d2a[3] = D2Y(fa); D2YZ(fa, d2a[4]); d2a[5] = D2Z(fa);
    float dpa = 0.0f;
    for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) dpa += gi[g_vs_sym[k][l]] * dphi[k] * da[l];
    float D2a[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        float gt_ = 0.0f; for (int k = 0; k < 3; k++) gt_ += Gu[k][i][j]*da[k];
        D2a[a] = d2a[a] - gt_ - 2.0f*(dphi[i]*da[j] + dphi[j]*da[i] - gt[a]*dpa);
    }
    float lap_a = em4p * (gi[0]*D2a[0] + gi[3]*D2a[3] + gi[5]*D2a[5] + 2.0f*(gi[1]*D2a[1] + gi[2]*D2a[2] + gi[4]*D2a[4]));

    float db[3][3], d2b[3][6];
    for (int c = 0; c < 3; c++) {
        const float *fb = u + (size_t)(18 + c) * N;
        db[0][c] = D1X(fb); db[1][c] = D1Y(fb); db[2][c] = D1Z(fb);
        d2b[c][0] = D2X(fb); D2XY(fb, d2b[c][1]); D2XZ(fb, d2b[c][2]);
        d2b[c][3] = D2Y(fb); D2YZ(fb, d2b[c][4]); d2b[c][5] = D2Z(fb);
    }
    float div_b = db[0][0] + db[1][1] + db[2][2];
    rhs[0] = -(1.0f/6.0f)*alpha*K + beta[0]*dphi[0] + beta[1]*dphi[1] + beta[2]*dphi[2] + (1.0f/6.0f)*div_b;
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        float adv = beta[0]*dgt[0][a] + beta[1]*dgt[1][a] + beta[2]*dgt[2][a], lie = 0.0f;
        for (int k = 0; k < 3; k++) lie += gt[g_vs_sym[i][k]]*db[j][k] + gt[g_vs_sym[j][k]]*db[i][k];
        rhs[1 + a] = -2.0f*alpha*At[a] + adv + lie - (2.0f/3.0f)*gt[a]*div_b;
    }
    rhs[7] = -lap_a + alpha*(Asq + (1.0f/3.0f)*K*K) + beta[0]*dK[0] + beta[1]*dK[1] + beta[2]*dK[2];
    float Mtf[6];
    for (int a = 0; a < 6; a++) Mtf[a] = -D2a[a] + alpha*Rp[a];
    float trM3 = (gi[0]*Mtf[0]+gi[3]*Mtf[3]+gi[5]*Mtf[5]+2.0f*(gi[1]*Mtf[1]+gi[2]*Mtf[2]+gi[4]*Mtf[4]))*(1.0f/3.0f);
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        const float *fA = u + (size_t)(8 + a) * N;
        float adv = beta[0]*D1X(fA) + beta[1]*D1Y(fA) + beta[2]*D1Z(fA);
        float AA = 0.0f, lie = 0.0f;
        for (int l = 0; l < 3; l++) {
            AA += At[g_vs_sym[i][l]]*Am[l][j];
            lie += At[g_vs_sym[i][l]]*db[j][l] + At[g_vs_sym[j][l]]*db[i][l];
        }
        rhs[8 + a] = em4p*(Mtf[a] - trM3*gt[a]) + alpha*(K*At[a] - 2.0f*AA) + adv + lie - (2.0f/3.0f)*At[a]*div_b;
    }
    float ddb[3] = {d2b[0][0]+d2b[1][1]+d2b[2][2], d2b[0][1]+d2b[1][3]+d2b[2][4], d2b[0][2]+d2b[1][4]+d2b[2][5]};
    for (int i = 0; i < 3; i++) {
        float tda = 0.0f, tG = 0.0f, tdK = 0.0f, tdp = 0.0f, tGb = 0.0f, tdv = 0.0f, tlb = 0.0f;
        for (int j = 0; j < 3; j++) {
            tda += Au_m[i][j]*da[j]; tdK += gi[g_vs_sym[i][j]]*dK[j]; tdp += Au_m[i][j]*dphi[j];
            tGb += Gam[j]*db[j][i]; tdv += gi[g_vs_sym[i][j]]*ddb[j];
            for (int k = 0; k < 3; k++) { tG += Gu[i][j][k]*Au_m[j][k]; tlb += gi[g_vs_sym[j][k]]*d2b[i][g_vs_sym[j][k]]; }
        }
        rhs[14 + i] = -2.0f*tda + 2.0f*alpha*(tG - (2.0f/3.0f)*tdK + 6.0f*tdp) +
                      (beta[0]*dGam[0][i] + beta[1]*dGam[1][i] + beta[2]*dGam[2][i]) - tGb +
                      (2.0f/3.0f)*Gam[i]*div_b + (1.0f/3.0f)*tdv + tlb;
    }
    rhs[17] = -2.0f*alpha*K + beta[0]*da[0] + beta[1]*da[1] + beta[2]*da[2];
    for (int i = 0; i < 3; i++) {
        const float *fB = u + (size_t)(21 + i) * N;
        rhs[18 + i] = 0.75f*Bv[i] + beta[0]*db[0][i] + beta[1]*db[1][i] + beta[2]*db[2][i];
        rhs[21 + i] = rhs[14 + i] - p->eta*Bv[i] + beta[0]*D1X(fB) + beta[1]*D1Y(fB) + beta[2]*D1Z(fB);
    }
    if (p->ko_sigma > 0.0f) {
        float i16x = 1.0f/(16.0f*p->dx), i16y = 1.0f/(16.0f*p->dy), i16z = 1.0f/(16.0f*p->dz);
        for (int f = 0; f < 24; f++) {
            const float *fp = u + (size_t)f * N;
            float f0 = fp[idx];
            float kx = (gvs_bat(fp,x-2,y,z,nx,ny,nz)-4.0f*gvs_bat(fp,x-1,y,z,nx,ny,nz)+6.0f*f0-4.0f*gvs_bat(fp,x+1,y,z,nx,ny,nz)+gvs_bat(fp,x+2,y,z,nx,ny,nz))*i16x;
            float ky = (gvs_bat(fp,x,y-2,z,nx,ny,nz)-4.0f*gvs_bat(fp,x,y-1,z,nx,ny,nz)+6.0f*f0-4.0f*gvs_bat(fp,x,y+1,z,nx,ny,nz)+gvs_bat(fp,x,y+2,z,nx,ny,nz))*i16y;
            float kz = (gvs_bat(fp,x,y,z-2,nx,ny,nz)-4.0f*gvs_bat(fp,x,y,z-1,nx,ny,nz)+6.0f*f0-4.0f*gvs_bat(fp,x,y,z+1,nx,ny,nz)+gvs_bat(fp,x,y,z+2,nx,ny,nz))*i16z;
            rhs[f] -= p->ko_sigma * (kx + ky + kz);
        }
    }
    #undef D1X
    #undef D1Y
    #undef D1Z
    #undef D2X
    #undef D2Y
    #undef D2Z
    #undef D2XY
    #undef D2XZ
    #undef D2YZ
}

static inline void gvs_bssn_enf(float un[24])
{
    float g[6] = {un[1], un[2], un[3], un[4], un[5], un[6]};
    float c00 = g[3]*g[5]-g[4]*g[4], c01 = -(g[1]*g[5]-g[4]*g[2]), c02 = g[1]*g[4]-g[3]*g[2];
    float det = g[0]*c00 + g[1]*c01 + g[2]*c02;
    float sc = 1.0f / cbrtf(det);
    for (int a = 0; a < 6; a++) { g[a] *= sc; un[1 + a] = g[a]; }
    c00 = g[3]*g[5]-g[4]*g[4]; c01 = -(g[1]*g[5]-g[4]*g[2]); c02 = g[1]*g[4]-g[3]*g[2];
    float c11 = g[0]*g[5]-g[2]*g[2], c12 = -(g[0]*g[4]-g[1]*g[2]), c22 = g[0]*g[3]-g[1]*g[1];
    float d2 = g[0]*c00 + g[1]*c01 + g[2]*c02;
    float tr3 = ((c00*un[8]+c11*un[11]+c22*un[13]+2.0f*(c01*un[9]+c02*un[10]+c12*un[12])) / d2) * (1.0f/3.0f);
    for (int a = 0; a < 6; a++) un[8 + a] -= tr3 * g[a];
}

static void gvs_base_bssn_cpu(gvs_state *s, int use_vdsp)
{
    const bm_gr_bssn_params *p = &s->bssn_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t N = (size_t)nx * ny * nz;
    float *u_cur = s->aux0, *u_acc = s->aux1, *u_stg = s->aux2;
    memcpy(u_cur, s->in0.contents, 24u * N * sizeof(float));
    float *u_out = (float *)s->b0.contents;
    float *c_out = (float *)s->b1.contents;
    float dt = p->dt;

    for (uint32_t step = 0u; step < p->n_steps; step++) {
        for (uint32_t stg = 0u; stg < 4u; stg++) {
            const float *u_in = (stg == 0u) ? u_cur : u_stg;
            float *u_dst = (stg == 3u) ? ((step + 1u == p->n_steps) ? u_out : u_cur) : u_stg;
            float wa = (stg == 0u || stg == 3u) ? (dt / 6.0f) : (dt / 3.0f);
            float ws = (stg < 2u) ? (0.5f * dt) : dt;
            dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t t) {
                uint32_t z0 = (uint32_t)(((uint64_t)nz * t) / GVS_CPU_THREADS);
                uint32_t z1 = (uint32_t)(((uint64_t)nz * (t + 1u)) / GVS_CPU_THREADS);
                float *row_buf = use_vdsp ? (float *)((uint8_t *)s->ws_base + t * s->ws_stride) : NULL;
                for (uint32_t z = z0; z < z1; z++) {
                    for (uint32_t y = 0u; y < ny; y++) {
                        size_t row_off = ((size_t)z * ny + y) * nx;
                        if (use_vdsp) {
                            for (uint32_t x = 0u; x < nx; x++) {
                                float rhs[24];
                                gvs_bssn_eval_pt(u_in, N, (int)x, (int)y, (int)z, p, rhs, NULL, NULL, 1);
                                for (int f = 0; f < 24; f++) row_buf[(size_t)f * nx + x] = rhs[f];
                            }
                            for (int f = 0; f < 24; f++) {
                                const float *rb = row_buf + (size_t)f * nx;
                                const float *ub = u_cur + (size_t)f * N + row_off;
                                float *ua = u_acc + (size_t)f * N + row_off;
                                float *ud = u_dst + (size_t)f * N + row_off;
                                if (stg == 0u) {
                                    vDSP_vsma(rb, 1, &wa, ub, 1, ua, 1, nx);
                                    vDSP_vsma(rb, 1, &ws, ub, 1, ud, 1, nx);
                                } else if (stg < 3u) {
                                    vDSP_vsma(rb, 1, &wa, ua, 1, ua, 1, nx);
                                    vDSP_vsma(rb, 1, &ws, ub, 1, ud, 1, nx);
                                } else {
                                    vDSP_vsma(rb, 1, &wa, ua, 1, ud, 1, nx);
                                }
                            }
                            for (uint32_t x = 0u; x < nx; x++) {
                                size_t pos = row_off + x;
                                float un[24];
                                for (int f = 0; f < 24; f++) un[f] = u_dst[(size_t)f * N + pos];
                                gvs_bssn_enf(un);
                                for (int f = 0; f < 24; f++) u_dst[(size_t)f * N + pos] = un[f];
                            }
                        } else {
                            for (uint32_t x = 0u; x < nx; x++) {
                                size_t pos = row_off + x;
                                float rhs[24], un[24];
                                gvs_bssn_eval_pt(u_in, N, (int)x, (int)y, (int)z, p, rhs, NULL, NULL, 1);
                                for (int f = 0; f < 24; f++) {
                                    float bv = u_cur[(size_t)f * N + pos];
                                    if (stg == 0u) { u_acc[(size_t)f * N + pos] = bv + wa * rhs[f]; un[f] = bv + ws * rhs[f]; }
                                    else if (stg < 3u) { u_acc[(size_t)f * N + pos] += wa * rhs[f]; un[f] = bv + ws * rhs[f]; }
                                    else { un[f] = u_acc[(size_t)f * N + pos] + wa * rhs[f]; }
                                }
                                gvs_bssn_enf(un);
                                for (int f = 0; f < 24; f++) u_dst[(size_t)f * N + pos] = un[f];
                            }
                        }
                    }
                }
            });
        }
    }
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t t) {
        uint32_t z0 = (uint32_t)(((uint64_t)nz * t) / GVS_CPU_THREADS);
        uint32_t z1 = (uint32_t)(((uint64_t)nz * (t + 1u)) / GVS_CPU_THREADS);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t pos = ((size_t)z * ny + y) * nx + x;
                    float H = 0.0f, M[3] = {0.0f, 0.0f, 0.0f};
                    gvs_bssn_eval_pt(u_out, N, (int)x, (int)y, (int)z, p, NULL, &H, M, 0);
                    c_out[0u * N + pos] = H;
                    c_out[1u * N + pos] = M[0];
                    c_out[2u * N + pos] = M[1];
                    c_out[3u * N + pos] = M[2];
                }
            }
        }
    });
}

// MPSGraph periodic cyclic shift along axis (1=z, 2=y, 3=x) for [C, nz, ny, nx]
static MPSGraphTensor *gvs_mps_roll(MPSGraph *g, MPSGraphTensor *t,
                                    NSInteger axis, NSInteger shift,
                                    NSInteger dim)
{
    NSInteger s = ((shift % dim) + dim) % dim;
    if (s == 0) return t;
    MPSGraphTensor *a = [g sliceTensor:t dimension:axis start:s length:dim - s name:nil];
    MPSGraphTensor *b = [g sliceTensor:t dimension:axis start:0 length:s name:nil];
    return [g concatTensors:@[a, b] dimension:axis name:nil];
}

static MPSGraphTensor *gvs_mps_d1(MPSGraph *g, MPSGraphTensor *t, NSInteger ax,
                                  NSInteger dim, float inv12h)
{
    MPSGraphTensor *fm2 = gvs_mps_roll(g, t, ax, -2, dim);
    MPSGraphTensor *fm1 = gvs_mps_roll(g, t, ax, -1, dim);
    MPSGraphTensor *fp1 = gvs_mps_roll(g, t, ax, 1, dim);
    MPSGraphTensor *fp2 = gvs_mps_roll(g, t, ax, 2, dim);
    MPSGraphTensor *c8 = [g constantWithScalar:8.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *num = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:fm2 secondaryTensor:fp2 name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c8 secondaryTensor:[g subtractionWithPrimaryTensor:fp1 secondaryTensor:fm1 name:nil] name:nil] name:nil]
                                          secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
    return [g multiplicationWithPrimaryTensor:num secondaryTensor:[g constantWithScalar:inv12h dataType:MPSDataTypeFloat32] name:nil];
}

static MPSGraphTensor *gvs_mps_d2(MPSGraph *g, MPSGraphTensor *t, NSInteger ax,
                                  NSInteger dim, float inv12h2)
{
    MPSGraphTensor *fm2 = gvs_mps_roll(g, t, ax, -2, dim);
    MPSGraphTensor *fm1 = gvs_mps_roll(g, t, ax, -1, dim);
    MPSGraphTensor *fp1 = gvs_mps_roll(g, t, ax, 1, dim);
    MPSGraphTensor *fp2 = gvs_mps_roll(g, t, ax, 2, dim);
    MPSGraphTensor *c16 = [g constantWithScalar:16.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c30 = [g constantWithScalar:-30.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *s1 = [g additionWithPrimaryTensor:fm1 secondaryTensor:fp1 name:nil];
    MPSGraphTensor *s2 = [g additionWithPrimaryTensor:fm2 secondaryTensor:fp2 name:nil];
    MPSGraphTensor *num = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c16 secondaryTensor:s1 name:nil]
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:c30 secondaryTensor:t name:nil] name:nil]
                                          secondaryTensor:s2 name:nil];
    return [g multiplicationWithPrimaryTensor:num secondaryTensor:[g constantWithScalar:inv12h2 dataType:MPSDataTypeFloat32] name:nil];
}

static MPSGraphTensor *gvs_mps_ko1(MPSGraph *g, MPSGraphTensor *t, NSInteger ax,
                                   NSInteger dim, float inv16h)
{
    MPSGraphTensor *fm2 = gvs_mps_roll(g, t, ax, -2, dim);
    MPSGraphTensor *fm1 = gvs_mps_roll(g, t, ax, -1, dim);
    MPSGraphTensor *fp1 = gvs_mps_roll(g, t, ax, 1, dim);
    MPSGraphTensor *fp2 = gvs_mps_roll(g, t, ax, 2, dim);
    MPSGraphTensor *s2 = [g additionWithPrimaryTensor:fm2 secondaryTensor:fp2 name:nil];
    MPSGraphTensor *s1 = [g additionWithPrimaryTensor:fm1 secondaryTensor:fp1 name:nil];
    MPSGraphTensor *num = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:s2 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:4.0 dataType:MPSDataTypeFloat32] secondaryTensor:s1 name:nil] name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:6.0 dataType:MPSDataTypeFloat32] secondaryTensor:t name:nil] name:nil];
    return [g multiplicationWithPrimaryTensor:num secondaryTensor:[g constantWithScalar:inv16h dataType:MPSDataTypeFloat32] name:nil];
}

static void gvs_mps_bssn_geom(MPSGraph *g, MPSGraphTensor *u_in,
                              const bm_gr_bssn_params *p,
                              MPSGraphTensor * __strong *rhs_out,
                              MPSGraphTensor * __strong *cons_out)
{
    NSInteger nx = (NSInteger)p->nx, ny = (NSInteger)p->ny, nz = (NSInteger)p->nz;
    float i12x = 1.0f/(12.0f*p->dx), i12y = 1.0f/(12.0f*p->dy), i12z = 1.0f/(12.0f*p->dz);
    float i12x2 = 1.0f/(12.0f*p->dx*p->dx), i12y2 = 1.0f/(12.0f*p->dy*p->dy), i12z2 = 1.0f/(12.0f*p->dz*p->dz);

    // Compute batched 1st derivatives of ALL 24 fields at once!
    MPSGraphTensor *du_x = gvs_mps_d1(g, u_in, 3, nx, i12x);
    MPSGraphTensor *du_y = gvs_mps_d1(g, u_in, 2, ny, i12y);
    MPSGraphTensor *du_z = gvs_mps_d1(g, u_in, 1, nz, i12z);
    // Compute 2nd derivatives of needed fields: phi(0), gt(1..6), alpha(17), beta(18..20)
    MPSGraphTensor *d2u_xx = gvs_mps_d2(g, u_in, 3, nx, i12x2);
    MPSGraphTensor *d2u_yy = gvs_mps_d2(g, u_in, 2, ny, i12y2);
    MPSGraphTensor *d2u_zz = gvs_mps_d2(g, u_in, 1, nz, i12z2);
    MPSGraphTensor *d2u_xy = gvs_mps_d1(g, du_x, 2, ny, i12y);
    MPSGraphTensor *d2u_xz = gvs_mps_d1(g, du_x, 1, nz, i12z);
    MPSGraphTensor *d2u_yz = gvs_mps_d1(g, du_y, 1, nz, i12z);

    #define SL(T_, IDX_) [g sliceTensor:(T_) dimension:0 start:(IDX_) length:1 name:nil]
    #define AD(A_, B_) [g additionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SB(A_, B_) [g subtractionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define ML(A_, B_) [g multiplicationWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define DV(A_, B_) [g divisionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SC(V_) [g constantWithScalar:(V_) dataType:MPSDataTypeFloat32]

    MPSGraphTensor *phi = SL(u_in, 0), *K = SL(u_in, 7), *alpha = SL(u_in, 17);
    MPSGraphTensor *gt[6], *At[6], *Gam[3], *beta[3], *Bv[3];
    for (int a = 0; a < 6; a++) { gt[a] = SL(u_in, 1 + a); At[a] = SL(u_in, 8 + a); }
    for (int i = 0; i < 3; i++) { Gam[i] = SL(u_in, 14 + i); beta[i] = SL(u_in, 18 + i); Bv[i] = SL(u_in, 21 + i); }

    MPSGraphTensor *c00 = SB(ML(gt[3], gt[5]), ML(gt[4], gt[4]));
    MPSGraphTensor *c01 = SB(ML(gt[4], gt[2]), ML(gt[1], gt[5]));
    MPSGraphTensor *c02 = SB(ML(gt[1], gt[4]), ML(gt[3], gt[2]));
    MPSGraphTensor *c11 = SB(ML(gt[0], gt[5]), ML(gt[2], gt[2]));
    MPSGraphTensor *c12 = SB(ML(gt[1], gt[2]), ML(gt[0], gt[4]));
    MPSGraphTensor *c22 = SB(ML(gt[0], gt[3]), ML(gt[1], gt[1]));
    MPSGraphTensor *det = AD(AD(ML(gt[0], c00), ML(gt[1], c01)), ML(gt[2], c02));
    MPSGraphTensor *gi[6] = {DV(c00, det), DV(c01, det), DV(c02, det), DV(c11, det), DV(c12, det), DV(c22, det)};

    MPSGraphTensor *dphi[3] = {SL(du_x, 0), SL(du_y, 0), SL(du_z, 0)};
    MPSGraphTensor *d2phi[6] = {SL(d2u_xx, 0), SL(d2u_xy, 0), SL(d2u_xz, 0), SL(d2u_yy, 0), SL(d2u_yz, 0), SL(d2u_zz, 0)};
    MPSGraphTensor *dgt[3][6], *lap_gt[6];
    for (int a = 0; a < 6; a++) {
        dgt[0][a] = SL(du_x, 1 + a); dgt[1][a] = SL(du_y, 1 + a); dgt[2][a] = SL(du_z, 1 + a);
        lap_gt[a] = AD(AD(AD(ML(gi[0], SL(d2u_xx, 1+a)), ML(gi[3], SL(d2u_yy, 1+a))), ML(gi[5], SL(d2u_zz, 1+a))),
                       ML(SC(2.0), AD(AD(ML(gi[1], SL(d2u_xy, 1+a)), ML(gi[2], SL(d2u_xz, 1+a))), ML(gi[4], SL(d2u_yz, 1+a)))));
    }
    MPSGraphTensor *Gl[3][3][3], *Gu[3][3][3];
    for (int k = 0; k < 3; k++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        Gl[k][i][j] = ML(SC(0.5), SB(AD(dgt[i][g_vs_sym[j][k]], dgt[j][g_vs_sym[i][k]]), dgt[k][g_vs_sym[i][j]]));
    for (int m = 0; m < 3; m++) for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        Gu[m][i][j] = AD(AD(ML(gi[g_vs_sym[m][0]], Gl[0][i][j]), ML(gi[g_vs_sym[m][1]], Gl[1][i][j])), ML(gi[g_vs_sym[m][2]], Gl[2][i][j]));

    MPSGraphTensor *dGam[3][3];
    for (int c = 0; c < 3; c++) { dGam[0][c] = SL(du_x, 14+c); dGam[1][c] = SL(du_y, 14+c); dGam[2][c] = SL(du_z, 14+c); }
    MPSGraphTensor *Rt[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        MPSGraphTensor *acc = ML(SC(-0.5), lap_gt[a]);
        for (int k = 0; k < 3; k++) {
            acc = AD(acc, ML(SC(0.5), AD(ML(gt[g_vs_sym[k][i]], dGam[j][k]), ML(gt[g_vs_sym[k][j]], dGam[i][k]))));
            acc = AD(acc, ML(Gam[k], ML(SC(0.5), AD(Gl[i][j][k], Gl[j][i][k]))));
        }
        for (int l = 0; l < 3; l++) for (int m = 0; m < 3; m++) {
            MPSGraphTensor *inn = nil;
            for (int k = 0; k < 3; k++) {
                MPSGraphTensor *tk = AD(AD(ML(Gu[k][l][i], Gl[j][k][m]), ML(Gu[k][l][j], Gl[i][k][m])), ML(Gu[k][i][m], Gl[k][l][j]));
                inn = (inn == nil) ? tk : AD(inn, tk);
            }
            acc = AD(acc, ML(gi[g_vs_sym[l][m]], inn));
        }
        Rt[a] = acc;
    }
    MPSGraphTensor *D2phi[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        MPSGraphTensor *gt_ = AD(AD(ML(Gu[0][i][j], dphi[0]), ML(Gu[1][i][j], dphi[1])), ML(Gu[2][i][j], dphi[2]));
        D2phi[a] = SB(d2phi[a], gt_);
    }
    MPSGraphTensor *trD2p = AD(AD(AD(ML(gi[0], D2phi[0]), ML(gi[3], D2phi[3])), ML(gi[5], D2phi[5])),
                               ML(SC(2.0), AD(AD(ML(gi[1], D2phi[1]), ML(gi[2], D2phi[2])), ML(gi[4], D2phi[4]))));
    MPSGraphTensor *dp2 = nil;
    for (int l = 0; l < 3; l++) for (int m = 0; m < 3; m++) {
        MPSGraphTensor *t = ML(gi[g_vs_sym[l][m]], ML(dphi[l], dphi[m]));
        dp2 = (dp2 == nil) ? t : AD(dp2, t);
    }
    MPSGraphTensor *Rp[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        Rp[a] = SB(AD(SB(SB(Rt[a], ML(SC(2.0), D2phi[a])), ML(SC(2.0), ML(gt[a], trD2p))), ML(SC(4.0), ML(dphi[i], dphi[j]))), ML(SC(4.0), ML(gt[a], dp2)));
    }
    MPSGraphTensor *em4p = [g exponentWithTensor:ML(SC(-4.0), phi) name:nil];
    MPSGraphTensor *Rsc = ML(em4p, AD(AD(AD(ML(gi[0], Rp[0]), ML(gi[3], Rp[3])), ML(gi[5], Rp[5])),
                                      ML(SC(2.0), AD(AD(ML(gi[1], Rp[1]), ML(gi[2], Rp[2])), ML(gi[4], Rp[4])))));
    MPSGraphTensor *Am[3][3], *Aup[3][3], *Asq = nil;
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++)
        Am[i][j] = AD(AD(ML(gi[g_vs_sym[i][0]], At[g_vs_sym[0][j]]), ML(gi[g_vs_sym[i][1]], At[g_vs_sym[1][j]])), ML(gi[g_vs_sym[i][2]], At[g_vs_sym[2][j]]));
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
        Aup[i][j] = AD(AD(ML(Am[i][0], gi[g_vs_sym[0][j]]), ML(Am[i][1], gi[g_vs_sym[1][j]])), ML(Am[i][2], gi[g_vs_sym[2][j]]));
        MPSGraphTensor *sq = ML(Am[i][j], Am[j][i]);
        Asq = (Asq == nil) ? sq : AD(Asq, sq);
    }
    MPSGraphTensor *dK[3] = {SL(du_x, 7), SL(du_y, 7), SL(du_z, 7)};

    if (cons_out != NULL) {
        MPSGraphTensor *H = SB(AD(Rsc, ML(SC(2.0/3.0), ML(K, K))), Asq);
        MPSGraphTensor *dAt[3][6];
        for (int a = 0; a < 6; a++) { dAt[0][a] = SL(du_x, 8+a); dAt[1][a] = SL(du_y, 8+a); dAt[2][a] = SL(du_z, 8+a); }
        MPSGraphTensor *Mv[3];
        for (int i = 0; i < 3; i++) {
            MPSGraphTensor *dA = nil, *pt = nil;
            for (int j = 0; j < 3; j++) {
                MPSGraphTensor *ptj = ML(Am[j][i], dphi[j]);
                pt = (pt == nil) ? ptj : AD(pt, ptj);
                for (int k = 0; k < 3; k++) {
                    MPSGraphTensor *cv = dAt[j][g_vs_sym[i][k]];
                    for (int l = 0; l < 3; l++)
                        cv = SB(cv, AD(ML(Gu[l][j][i], At[g_vs_sym[l][k]]), ML(Gu[l][j][k], At[g_vs_sym[i][l]])));
                    MPSGraphTensor *tk = ML(gi[g_vs_sym[j][k]], cv);
                    dA = (dA == nil) ? tk : AD(dA, tk);
                }
            }
            Mv[i] = SB(AD(dA, ML(SC(6.0), pt)), ML(SC(2.0/3.0), dK[i]));
        }
        *cons_out = [g concatTensors:@[H, Mv[0], Mv[1], Mv[2]] dimension:0 name:nil];
    }
    if (rhs_out == NULL) return;

    MPSGraphTensor *da[3] = {SL(du_x, 17), SL(du_y, 17), SL(du_z, 17)};
    MPSGraphTensor *d2a[6] = {SL(d2u_xx, 17), SL(d2u_xy, 17), SL(d2u_xz, 17), SL(d2u_yy, 17), SL(d2u_yz, 17), SL(d2u_zz, 17)};
    MPSGraphTensor *dpa = nil;
    for (int k = 0; k < 3; k++) for (int l = 0; l < 3; l++) {
        MPSGraphTensor *t = ML(gi[g_vs_sym[k][l]], ML(dphi[k], da[l]));
        dpa = (dpa == nil) ? t : AD(dpa, t);
    }
    MPSGraphTensor *D2a[6];
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        MPSGraphTensor *gt_ = AD(AD(ML(Gu[0][i][j], da[0]), ML(Gu[1][i][j], da[1])), ML(Gu[2][i][j], da[2]));
        D2a[a] = SB(SB(d2a[a], gt_), ML(SC(2.0), SB(AD(ML(dphi[i], da[j]), ML(dphi[j], da[i])), ML(gt[a], dpa))));
    }
    MPSGraphTensor *lapa = ML(em4p, AD(AD(AD(ML(gi[0], D2a[0]), ML(gi[3], D2a[3])), ML(gi[5], D2a[5])),
                                       ML(SC(2.0), AD(AD(ML(gi[1], D2a[1]), ML(gi[2], D2a[2])), ML(gi[4], D2a[4])))));
    MPSGraphTensor *db[3][3], *d2b[3][6];
    for (int c = 0; c < 3; c++) {
        db[0][c] = SL(du_x, 18+c); db[1][c] = SL(du_y, 18+c); db[2][c] = SL(du_z, 18+c);
        d2b[c][0] = SL(d2u_xx, 18+c); d2b[c][1] = SL(d2u_xy, 18+c); d2b[c][2] = SL(d2u_xz, 18+c);
        d2b[c][3] = SL(d2u_yy, 18+c); d2b[c][4] = SL(d2u_yz, 18+c); d2b[c][5] = SL(d2u_zz, 18+c);
    }
    MPSGraphTensor *divb = AD(AD(db[0][0], db[1][1]), db[2][2]);
    NSMutableArray<MPSGraphTensor *> *rv = [NSMutableArray arrayWithCapacity:24];
    for (int i = 0; i < 24; i++) [rv addObject:SC(0.0)];

    rv[0] = AD(AD(ML(SC(-1.0/6.0), ML(alpha, K)), AD(AD(ML(beta[0], dphi[0]), ML(beta[1], dphi[1])), ML(beta[2], dphi[2]))), ML(SC(1.0/6.0), divb));
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        MPSGraphTensor *adv = AD(AD(ML(beta[0], dgt[0][a]), ML(beta[1], dgt[1][a])), ML(beta[2], dgt[2][a]));
        MPSGraphTensor *lie = nil;
        for (int k = 0; k < 3; k++) {
            MPSGraphTensor *lk = AD(ML(gt[g_vs_sym[i][k]], db[j][k]), ML(gt[g_vs_sym[j][k]], db[i][k]));
            lie = (lie == nil) ? lk : AD(lie, lk);
        }
        rv[1 + a] = SB(AD(AD(ML(SC(-2.0), ML(alpha, At[a])), adv), lie), ML(SC(2.0/3.0), ML(gt[a], divb)));
    }
    rv[7] = AD(AD([g negativeWithTensor:lapa name:nil], ML(alpha, AD(Asq, ML(SC(1.0/3.0), ML(K, K))))), AD(AD(ML(beta[0], dK[0]), ML(beta[1], dK[1])), ML(beta[2], dK[2])));
    MPSGraphTensor *Mtf[6];
    for (int a = 0; a < 6; a++) Mtf[a] = SB(ML(alpha, Rp[a]), D2a[a]);
    MPSGraphTensor *trM3 = ML(SC(1.0/3.0), AD(AD(AD(ML(gi[0], Mtf[0]), ML(gi[3], Mtf[3])), ML(gi[5], Mtf[5])),
                                              ML(SC(2.0), AD(AD(ML(gi[1], Mtf[1]), ML(gi[2], Mtf[2])), ML(gi[4], Mtf[4])))));
    for (int i = 0; i < 3; i++) for (int j = i; j < 3; j++) {
        int a = g_vs_sym[i][j];
        MPSGraphTensor *adv = AD(AD(ML(beta[0], SL(du_x, 8+a)), ML(beta[1], SL(du_y, 8+a))), ML(beta[2], SL(du_z, 8+a)));
        MPSGraphTensor *AA = nil, *lie = nil;
        for (int l = 0; l < 3; l++) {
            MPSGraphTensor *a1 = ML(At[g_vs_sym[i][l]], Am[l][j]);
            MPSGraphTensor *l1 = AD(ML(At[g_vs_sym[i][l]], db[j][l]), ML(At[g_vs_sym[j][l]], db[i][l]));
            AA = (AA == nil) ? a1 : AD(AA, a1);
            lie = (lie == nil) ? l1 : AD(lie, l1);
        }
        rv[8 + a] = SB(AD(AD(AD(ML(em4p, SB(Mtf[a], ML(trM3, gt[a]))), ML(alpha, SB(ML(K, At[a]), ML(SC(2.0), AA)))), adv), lie), ML(SC(2.0/3.0), ML(At[a], divb)));
    }
    MPSGraphTensor *ddb[3] = {AD(AD(d2b[0][0], d2b[1][1]), d2b[2][2]), AD(AD(d2b[0][1], d2b[1][3]), d2b[2][4]), AD(AD(d2b[0][2], d2b[1][4]), d2b[2][5])};
    for (int i = 0; i < 3; i++) {
        MPSGraphTensor *tda = nil, *tG = nil, *tdK = nil, *tdp = nil, *tGb = nil, *tdv = nil, *tlb = nil;
        for (int j = 0; j < 3; j++) {
            MPSGraphTensor *v1 = ML(Aup[i][j], da[j]), *v2 = ML(gi[g_vs_sym[i][j]], dK[j]), *v3 = ML(Aup[i][j], dphi[j]);
            MPSGraphTensor *v4 = ML(Gam[j], db[j][i]), *v5 = ML(gi[g_vs_sym[i][j]], ddb[j]);
            tda = tda ? AD(tda, v1) : v1; tdK = tdK ? AD(tdK, v2) : v2; tdp = tdp ? AD(tdp, v3) : v3;
            tGb = tGb ? AD(tGb, v4) : v4; tdv = tdv ? AD(tdv, v5) : v5;
            for (int k = 0; k < 3; k++) {
                MPSGraphTensor *g1_ = ML(Gu[i][j][k], Aup[j][k]);
                MPSGraphTensor *l1_ = ML(gi[g_vs_sym[j][k]], d2b[i][g_vs_sym[j][k]]);
                tG = tG ? AD(tG, g1_) : g1_;
                tlb = tlb ? AD(tlb, l1_) : l1_;
            }
        }
        MPSGraphTensor *adv = AD(AD(ML(beta[0], dGam[0][i]), ML(beta[1], dGam[1][i])), ML(beta[2], dGam[2][i]));
        rv[14 + i] = AD(AD(AD(SB(AD(AD(ML(SC(-2.0), tda), ML(SC(2.0), ML(alpha, AD(SB(tG, ML(SC(2.0/3.0), tdK)), ML(SC(6.0), tdp))))), adv), tGb), ML(SC(2.0/3.0), ML(Gam[i], divb))), ML(SC(1.0/3.0), tdv)), tlb);
    }
    rv[17] = AD(ML(SC(-2.0), ML(alpha, K)), AD(AD(ML(beta[0], da[0]), ML(beta[1], da[1])), ML(beta[2], da[2])));
    for (int i = 0; i < 3; i++) {
        rv[18 + i] = AD(ML(SC(0.75), Bv[i]), AD(AD(ML(beta[0], db[0][i]), ML(beta[1], db[1][i])), ML(beta[2], db[2][i])));
        MPSGraphTensor *advB = AD(AD(ML(beta[0], SL(du_x, 21+i)), ML(beta[1], SL(du_y, 21+i))), ML(beta[2], SL(du_z, 21+i)));
        rv[21 + i] = AD(SB(rv[14 + i], ML(SC(p->eta), Bv[i])), advB);
    }
    MPSGraphTensor *rhs = [g concatTensors:rv dimension:0 name:nil];
    if (p->ko_sigma > 0.0f) {
        MPSGraphTensor *ko = AD(AD(gvs_mps_ko1(g, u_in, 3, nx, 1.0f/(16.0f*p->dx)),
                                   gvs_mps_ko1(g, u_in, 2, ny, 1.0f/(16.0f*p->dy))),
                                gvs_mps_ko1(g, u_in, 1, nz, 1.0f/(16.0f*p->dz)));
        rhs = SB(rhs, ML(SC(p->ko_sigma), ko));
    }
    *rhs_out = rhs;
    #undef SL
    #undef AD
    #undef SB
    #undef ML
    #undef DV
    #undef SC
}

static MPSGraphTensor *gvs_mps_bssn_enforce(MPSGraph *g, MPSGraphTensor *u)
{
    MPSGraphTensor *g0 = [g sliceTensor:u dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *g1 = [g sliceTensor:u dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *g2 = [g sliceTensor:u dimension:0 start:3 length:1 name:nil];
    MPSGraphTensor *g3 = [g sliceTensor:u dimension:0 start:4 length:1 name:nil];
    MPSGraphTensor *g4 = [g sliceTensor:u dimension:0 start:5 length:1 name:nil];
    MPSGraphTensor *g5 = [g sliceTensor:u dimension:0 start:6 length:1 name:nil];
    MPSGraphTensor *c00 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g3 secondaryTensor:g5 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g4 secondaryTensor:g4 name:nil] name:nil];
    MPSGraphTensor *c01 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g4 secondaryTensor:g2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g5 name:nil] name:nil];
    MPSGraphTensor *c02 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g4 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g3 secondaryTensor:g2 name:nil] name:nil];
    MPSGraphTensor *det = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g0 secondaryTensor:c00 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:c01 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g2 secondaryTensor:c02 name:nil] name:nil];
    MPSGraphTensor *sc = [g powerWithPrimaryTensor:det secondaryTensor:[g constantWithScalar:-1.0/3.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *gt_s = [g multiplicationWithPrimaryTensor:[g sliceTensor:u dimension:0 start:1 length:6 name:nil] secondaryTensor:sc name:nil];
    g0 = [g sliceTensor:gt_s dimension:0 start:0 length:1 name:nil];
    g1 = [g sliceTensor:gt_s dimension:0 start:1 length:1 name:nil];
    g2 = [g sliceTensor:gt_s dimension:0 start:2 length:1 name:nil];
    g3 = [g sliceTensor:gt_s dimension:0 start:3 length:1 name:nil];
    g4 = [g sliceTensor:gt_s dimension:0 start:4 length:1 name:nil];
    g5 = [g sliceTensor:gt_s dimension:0 start:5 length:1 name:nil];
    c00 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g3 secondaryTensor:g5 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g4 secondaryTensor:g4 name:nil] name:nil];
    c01 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g4 secondaryTensor:g2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g5 name:nil] name:nil];
    c02 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g4 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g3 secondaryTensor:g2 name:nil] name:nil];
    MPSGraphTensor *c11 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g0 secondaryTensor:g5 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g2 secondaryTensor:g2 name:nil] name:nil];
    MPSGraphTensor *c12 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g0 secondaryTensor:g4 name:nil] name:nil];
    MPSGraphTensor *c22 = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g0 secondaryTensor:g3 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:g1 name:nil] name:nil];
    MPSGraphTensor *d2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g0 secondaryTensor:c00 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g1 secondaryTensor:c01 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g2 secondaryTensor:c02 name:nil] name:nil];
    MPSGraphTensor *At_s = [g sliceTensor:u dimension:0 start:8 length:6 name:nil];
    MPSGraphTensor *a0 = [g sliceTensor:At_s dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *a1 = [g sliceTensor:At_s dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *a2 = [g sliceTensor:At_s dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *a3 = [g sliceTensor:At_s dimension:0 start:3 length:1 name:nil];
    MPSGraphTensor *a4 = [g sliceTensor:At_s dimension:0 start:4 length:1 name:nil];
    MPSGraphTensor *a5 = [g sliceTensor:At_s dimension:0 start:5 length:1 name:nil];
    MPSGraphTensor *tr = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c00 secondaryTensor:a0 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c11 secondaryTensor:a3 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c22 secondaryTensor:a5 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c01 secondaryTensor:a1 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c02 secondaryTensor:a2 name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c12 secondaryTensor:a4 name:nil] name:nil] name:nil] name:nil] secondaryTensor:d2 name:nil];
    MPSGraphTensor *At_tf = [g subtractionWithPrimaryTensor:At_s secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tr secondaryTensor:[g constantWithScalar:1.0/3.0 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:gt_s name:nil] name:nil];
    return [g concatTensors:@[
        [g sliceTensor:u dimension:0 start:0 length:1 name:nil], gt_s,
        [g sliceTensor:u dimension:0 start:7 length:1 name:nil], At_tf,
        [g sliceTensor:u dimension:0 start:14 length:10 name:nil]
    ] dimension:0 name:nil];
}

static int gvs_build_mps_bssn(gvs_state *s)
{
    const bm_gr_bssn_params *p = &s->bssn_p;
    size_t N = (size_t)p->nx * p->ny * p->nz;
    NSArray<NSNumber *> *sh_u = @[@(24), @(p->nz), @(p->ny), @(p->nx)];
    NSArray<NSNumber *> *sh_c = @[@(4), @(p->nz), @(p->ny), @(p->nx)];
    NSArray<NSNumber *> *sh_w = @[@(2)];
    // 5 state buffers: ub(0), acc0(1), acc1(2), stg0(3), stg1(4) + 3 weight buffers(5,6,7)
    // Wait: we need 4 weight vectors (stg0..3) -> reuse 1 buffer? No, 4 small buffers in mtmp[5..7] + 1 local!
    // Even cleaner: pack all 4 weight pairs into mtmp[5] (64B) is offset-free if we use 4 NSData-backed MPSGraphTensorData!
    for (int i = 0; i < 5; i++) {
        s->mtmp[i] = gvs_alloc_shared(24u * N * 4u);
        if (!s->mtmp[i]) return 0;
    }

    MPSGraph *g0 = [[MPSGraph alloc] init];
    MPSGraphTensor *p_ub = [g0 placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"ub"];
    MPSGraphTensor *p_ui = [g0 placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"ui"];
    MPSGraphTensor *p_ua = [g0 placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"ua"];
    MPSGraphTensor *p_w = [g0 placeholderWithShape:sh_w dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *p_wa = [g0 sliceTensor:p_w dimension:0 start:0 length:1 name:nil];
    MPSGraphTensor *p_ws = [g0 sliceTensor:p_w dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *rhs = nil;
    gvs_mps_bssn_geom(g0, p_ui, p, &rhs, NULL);
    MPSGraphTensor *ua_next = [g0 additionWithPrimaryTensor:p_ua secondaryTensor:[g0 multiplicationWithPrimaryTensor:p_wa secondaryTensor:rhs name:nil] name:nil];
    MPSGraphTensor *un_raw = [g0 additionWithPrimaryTensor:p_ub secondaryTensor:[g0 multiplicationWithPrimaryTensor:p_ws secondaryTensor:rhs name:nil] name:nil];
    MPSGraphTensor *un_enf = gvs_mps_bssn_enforce(g0, un_raw);
    MPSGraphShapedType *tu = [[MPSGraphShapedType alloc] initWithShape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *tw = [[MPSGraphShapedType alloc] initWithShape:sh_w dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mb0, g0, @[p_ub, p_ui, p_ua, p_w], @[tu, tu, tu, tw], @[ua_next, un_enf])) return 0;

    MPSGraph *g1 = [[MPSGraph alloc] init];
    MPSGraphTensor *c_u = [g1 placeholderWithShape:sh_u dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *c_o = nil;
    gvs_mps_bssn_geom(g1, c_u, p, NULL, &c_o);
    if (!gvs_bundle_compile(&s->mb1, g1, @[c_u], @[tu], @[c_o])) return 0;

    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_gvs_dev];
    float w0[2] = {p->dt / 6.0f, 0.5f * p->dt};
    float w1[2] = {p->dt / 3.0f, 0.5f * p->dt};
    float w2[2] = {p->dt / 3.0f, p->dt};
    float w3[2] = {0.0f, p->dt / 6.0f};
    MPSGraphTensorData *td_w0 = [[MPSGraphTensorData alloc] initWithDevice:mdev data:[NSData dataWithBytes:w0 length:8u] shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w1 = [[MPSGraphTensorData alloc] initWithDevice:mdev data:[NSData dataWithBytes:w1 length:8u] shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w2 = [[MPSGraphTensorData alloc] initWithDevice:mdev data:[NSData dataWithBytes:w2 length:8u] shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w3 = [[MPSGraphTensorData alloc] initWithDevice:mdev data:[NSData dataWithBytes:w3 length:8u] shape:sh_w dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *td_ub = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[3] shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[4] shape:sh_u dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_co = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_c dataType:MPSDataTypeFloat32];

    gvs_args_build(&s->mb0, @[td_ub, td_ub, td_ub, td_w0], @[td_a0, td_s0], &s->ma0);
    gvs_args_build(&s->mb0, @[td_ub, td_s0, td_a0, td_w1], @[td_a1, td_s1], &s->ma1);
    gvs_args_build(&s->mb0, @[td_ub, td_s1, td_a1, td_w2], @[td_a0, td_s0], &s->ma2);
    gvs_args_build(&s->mb0, @[td_a0, td_s0, td_a0, td_w3], @[td_a1, td_ub], &s->ma3);
    gvs_args_build(&s->mb1, @[td_ub], @[td_co], &s->ma4);
    return 1;
}

static bm_status gvs_base_bssn_mps(gvs_state *s, gvs_cand c)
{
    const bm_gr_bssn_params *p = &s->bssn_p;
    size_t state_b = 24u * (size_t)p->nx * p->ny * p->nz * sizeof(float);
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
    [bl0 copyFromBuffer:s->in0 sourceOffset:0u toBuffer:s->mtmp[0] destinationOffset:0u size:state_b];
    [bl0 endEncoding];
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        gvs_encode_mps(mcb, &s->mb0, &s->ma0, c);
        gvs_encode_mps(mcb, &s->mb0, &s->ma1, c);
        gvs_encode_mps(mcb, &s->mb0, &s->ma2, c);
        gvs_encode_mps(mcb, &s->mb0, &s->ma3, c);
    }
    gvs_encode_mps(mcb, &s->mb1, &s->ma4, c);
    id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
    [bl1 copyFromBuffer:s->mtmp[0] sourceOffset:0u toBuffer:s->b0 destinationOffset:0u size:state_b];
    [bl1 endEncoding];
    return gvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 3: gr.hetero.pn_waveform.f32 (vForce+10c GCD, 10c GCD)
// ===========================================================================

typedef struct gvs_pn_coeffs {
    double M, nu, inv_M, amp_scale;
    double c2, c3, c4, c5, c6, c6l, c7;
    double h0p, h0c, h05p1, h05p3, h05c1, h05c3, h1p2, h1p4, h1c2, h1c4;
} gvs_pn_coeffs;

static void gvs_pn_build_c(const float *b, uint32_t ord, gvs_pn_coeffs *c)
{
    double m1 = b[0], m2 = b[1], chi1 = b[2], chi2 = b[3];
    double dist = b[4], incl = b[5];
    double M = m1 + m2, nu = (m1 * m2) / (M * M);
    double dm = (m1 - m2) / M;
    double chi_s = 0.5 * (chi1 + chi2), chi_a = 0.5 * (chi1 - chi2);
    double f1 = m1 / M, f2 = m2 / M;
    double a3_s = -(1.0 / 12.0) * ((113.0 - 76.0 * nu) * chi_s + 113.0 * dm * chi_a);
    double a4_s = (81.0 / 16.0) * (f1 * f1 * chi1 * chi1 + f2 * f2 * chi2 * chi2) +
                  (79.0 / 8.0) * nu * chi1 * chi2;
    c->M = M; c->nu = nu; c->inv_M = 1.0 / M;
    c->amp_scale = (4.0 * M * nu) / dist;
    c->c2 = (ord >= 2u) ? (-743.0/336.0 - 2.75*nu) : 0.0;
    c->c3 = (ord >= 3u) ? (4.0*GVS_PI + a3_s) : 0.0;
    c->c4 = (ord >= 4u) ? (34103.0/18144.0 + (13661.0/2016.0)*nu + (59.0/18.0)*nu*nu + a4_s) : 0.0;
    c->c5 = (ord >= 5u) ? (-(4159.0/672.0 + (189.0/8.0)*nu)*GVS_PI) : 0.0;
    c->c6 = (ord >= 6u) ? (16447322263.0/139708800.0 + (16.0/3.0)*GVS_PI*GVS_PI -
                           (1712.0/105.0)*GVS_EULER_GAMMA - (856.0/105.0)*log(16.0) +
                           (-56198689.0/217728.0 + (451.0/48.0)*GVS_PI*GVS_PI)*nu +
                           (541.0/896.0)*nu*nu - (5605.0/2592.0)*nu*nu*nu) : 0.0;
    c->c6l = (ord >= 6u) ? (-856.0/105.0) : 0.0;
    c->c7 = (ord >= 7u) ? ((-4415.0/4032.0 + (358675.0/6048.0)*nu + (91495.0/1512.0)*nu*nu)*GVS_PI) : 0.0;
    double ci = cos(incl), si = sin(incl), ci2 = ci * ci, ci4 = ci2 * ci2, si2 = si * si;
    c->h0p = -0.5 * (1.0 + ci2);
    c->h0c = -ci;
    if (ord >= 1u) {
        c->h05p1 = -(si * dm / 8.0) * (5.0 + ci2);
        c->h05p3 = +(si * dm / 8.0) * 9.0 * (1.0 + ci2);
        c->h05c1 = -(0.75 * si * ci * dm);
        c->h05c3 = +(2.25 * si * ci * dm);
    } else {
        c->h05p1 = c->h05p3 = c->h05c1 = c->h05c3 = 0.0;
    }
    if (ord >= 2u) {
        c->h1p2 = (19.0 + 9.0 * ci2 - 2.0 * ci4 - nu * (19.0 - 11.0 * ci2 - 6.0 * ci4)) / 12.0;
        c->h1p4 = -(4.0 / 3.0) * si2 * (1.0 + ci2) * (1.0 - 3.0 * nu);
        c->h1c2 = ci * (17.0 - 4.0 * ci2 - nu * (13.0 - 12.0 * ci2)) / 6.0;
        c->h1c4 = -(8.0 / 3.0) * ci * si2 * (1.0 - 3.0 * nu);
    } else {
        c->h1p2 = c->h1p4 = c->h1c2 = c->h1c4 = 0.0;
    }
}

static inline double gvs_pn_dxdt(double x, const gvs_pn_coeffs *c, uint32_t ord)
{
    double sx = sqrt(x), x2 = x * x, x3 = x2 * x, x5 = x3 * x2;
    double poly = 1.0 + x*(c->c2 + sx*(c->c3 + sx*(c->c4 + sx*(c->c5 + sx*(c->c6 + sx*c->c7)))));
    if (ord >= 6u) poly += c->c6l * x3 * log(x);
    return (64.0 / 5.0) * c->nu * c->inv_M * x5 * poly;
}

static void gvs_pn_double_one(const float *bin, const bm_gr_pn_waveform_params *p,
                              double *hp, double *hc)
{
    gvs_pn_coeffs c;
    gvs_pn_build_c(bin, p->pn_order, &c);
    double x = bin[6], phi = bin[7], h = (double)p->dt / (double)p->n_substeps;
    double x_isco = p->x_isco, k_ph = c.inv_M;
    int merged = 0;
    for (uint32_t t = 0u; t < p->n_samples; t++) {
        if (merged) { hp[t] = 0.0; hc[t] = 0.0; continue; }
        double A = c.amp_scale * x;
        double c1 = cos(phi), s1 = sin(phi);
        double c2 = c1 * c1 - s1 * s1, s2 = 2.0 * s1 * c1;
        double hpv = c.h0p * c2, hcv = c.h0c * s2;
        if (p->pn_order >= 1u) {
            double sx = sqrt(x);
            double c3 = c2 * c1 - s2 * s1, s3 = s2 * c1 + c2 * s1;
            hpv += sx * (c.h05p1 * c1 + c.h05p3 * c3);
            hcv += sx * (c.h05c1 * s1 + c.h05c3 * s3);
        }
        if (p->pn_order >= 2u) {
            double c4 = c2 * c2 - s2 * s2, s4 = 2.0 * s2 * c2;
            hpv += x * (c.h1p2 * c2 + c.h1p4 * c4);
            hcv += x * (c.h1c2 * s2 + c.h1c4 * s4);
        }
        hp[t] = A * hpv;
        hc[t] = A * hcv;
        if (t + 1u == p->n_samples) break;
        for (uint32_t s = 0u; s < p->n_substeps; s++) {
            double kx1 = gvs_pn_dxdt(x, &c, p->pn_order), kp1 = k_ph * x * sqrt(x);
            double x2 = x + 0.5*h*kx1;
            if (x2 >= x_isco || x2 <= 0.0) { merged = 1; break; }
            double kx2 = gvs_pn_dxdt(x2, &c, p->pn_order), kp2 = k_ph * x2 * sqrt(x2);
            double x3 = x + 0.5*h*kx2;
            if (x3 >= x_isco || x3 <= 0.0) { merged = 1; break; }
            double kx3 = gvs_pn_dxdt(x3, &c, p->pn_order), kp3 = k_ph * x3 * sqrt(x3);
            double x4 = x + h*kx3;
            if (x4 >= x_isco || x4 <= 0.0) { merged = 1; break; }
            double kx4 = gvs_pn_dxdt(x4, &c, p->pn_order), kp4 = k_ph * x4 * sqrt(x4);
            x += (h/6.0)*(kx1 + 2.0*(kx2+kx3) + kx4);
            phi += (h/6.0)*(kp1 + 2.0*(kp2+kp3) + kp4);
            if (x >= x_isco || x <= 0.0) { merged = 1; break; }
        }
    }
}

static void gvs_base_pn_cpu(gvs_state *s, int use_vforce)
{
    const bm_gr_pn_waveform_params *p = &s->pn_p;
    const float *bi = (const float *)s->in0.contents;
    float *hpo = (float *)s->b0.contents, *hco = (float *)s->b1.contents;
    const uint32_t B = p->n_templates, T = p->n_samples;
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / GVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = use_vforce ? (float *)((uint8_t *)s->ws_base + tid * s->ws_stride) : NULL;
        for (uint32_t b = b0; b < b1; b++) {
            gvs_pn_coeffs c;
            gvs_pn_build_c(bi + 8u * (size_t)b, p->pn_order, &c);
            float *hp = hpo + (size_t)b * T, *hc = hco + (size_t)b * T;
            double x = bi[8u * b + 6u], phi = bi[8u * b + 7u];
            double h = (double)p->dt / (double)p->n_substeps, x_isco = p->x_isco;
            float amp = (float)c.amp_scale, h0p = (float)c.h0p, h0c = (float)c.h0c;
            float h5p1 = (float)c.h05p1, h5p3 = (float)c.h05p3;
            float h5c1 = (float)c.h05c1, h5c3 = (float)c.h05c3;
            float h1p2 = (float)c.h1p2, h1p4 = (float)c.h1p4;
            float h1c2 = (float)c.h1c2, h1c4 = (float)c.h1c4;
            if (use_vforce) {
                float *xv = ws, *p1 = ws + T, *s1 = ws + 2*T, *c1 = ws + 3*T, *sx = ws + 4*T;
                uint32_t active = 0u;
                int merged = 0;
                for (uint32_t t = 0u; t < T; t++) {
                    if (merged) { hp[t] = 0.0f; hc[t] = 0.0f; continue; }
                    xv[t] = (float)x; p1[t] = (float)phi;
                    active = t + 1u;
                    if (t + 1u == T) break;
                    for (uint32_t ss = 0u; ss < p->n_substeps; ss++) {
                        double kx1 = gvs_pn_dxdt(x, &c, p->pn_order), kp1 = c.inv_M * x * sqrt(x);
                        double x2 = x + 0.5*h*kx1; if (x2 >= x_isco || x2 <= 0.0) { merged = 1; break; }
                        double kx2 = gvs_pn_dxdt(x2, &c, p->pn_order), kp2 = c.inv_M * x2 * sqrt(x2);
                        double x3 = x + 0.5*h*kx2; if (x3 >= x_isco || x3 <= 0.0) { merged = 1; break; }
                        double kx3 = gvs_pn_dxdt(x3, &c, p->pn_order), kp3 = c.inv_M * x3 * sqrt(x3);
                        double x4 = x + h*kx3; if (x4 >= x_isco || x4 <= 0.0) { merged = 1; break; }
                        double kx4 = gvs_pn_dxdt(x4, &c, p->pn_order), kp4 = c.inv_M * x4 * sqrt(x4);
                        x += (h/6.0)*(kx1 + 2.0*(kx2+kx3) + kx4);
                        phi += (h/6.0)*(kp1 + 2.0*(kp2+kp3) + kp4);
                        if (x >= x_isco || x <= 0.0) { merged = 1; break; }
                    }
                }
                int nact = (int)active;
                if (nact > 0) {
                    vvsqrtf(sx, xv, &nact);
                    vvsincosf(s1, c1, p1, &nact);
                    for (uint32_t t = 0u; t < active; t++) {
                        float x_t = xv[t], A = amp * x_t, v = sx[t];
                        float cv1 = c1[t], sv1 = s1[t];
                        float cv2 = fmaf(cv1, cv1, -sv1 * sv1), sv2 = 2.0f * sv1 * cv1;
                        float cv3 = fmaf(cv2, cv1, -sv2 * sv1), sv3 = fmaf(sv2, cv1, cv2 * sv1);
                        float cv4 = fmaf(cv2, cv2, -sv2 * sv2), sv4 = 2.0f * sv2 * cv2;
                        hp[t] = A * (h0p*cv2 + v*(h5p1*cv1 + h5p3*cv3) + x_t*(h1p2*cv2 + h1p4*cv4));
                        hc[t] = A * (h0c*sv2 + v*(h5c1*sv1 + h5c3*sv3) + x_t*(h1c2*sv2 + h1c4*sv4));
                    }
                }
            } else {
                int merged = 0;
                for (uint32_t t = 0u; t < T; t++) {
                    if (merged) { hp[t] = 0.0f; hc[t] = 0.0f; continue; }
                    float x_t = (float)x, A = amp * x_t, ph = (float)phi, v = sqrtf(x_t);
                    float cv1 = cosf(ph), sv1 = sinf(ph);
                    float cv2 = fmaf(cv1, cv1, -sv1 * sv1), sv2 = 2.0f * sv1 * cv1;
                    float cv3 = fmaf(cv2, cv1, -sv2 * sv1), sv3 = fmaf(sv2, cv1, cv2 * sv1);
                    float cv4 = fmaf(cv2, cv2, -sv2 * sv2), sv4 = 2.0f * sv2 * cv2;
                    hp[t] = A * (h0p*cv2 + v*(h5p1*cv1 + h5p3*cv3) + x_t*(h1p2*cv2 + h1p4*cv4));
                    hc[t] = A * (h0c*sv2 + v*(h5c1*sv1 + h5c3*sv3) + x_t*(h1c2*sv2 + h1c4*sv4));
                    if (t + 1u == T) break;
                    for (uint32_t ss = 0u; ss < p->n_substeps; ss++) {
                        double kx1 = gvs_pn_dxdt(x, &c, p->pn_order), kp1 = c.inv_M * x * sqrt(x);
                        double x2 = x + 0.5*h*kx1; if (x2 >= x_isco || x2 <= 0.0) { merged = 1; break; }
                        double kx2 = gvs_pn_dxdt(x2, &c, p->pn_order), kp2 = c.inv_M * x2 * sqrt(x2);
                        double x3 = x + 0.5*h*kx2; if (x3 >= x_isco || x3 <= 0.0) { merged = 1; break; }
                        double kx3 = gvs_pn_dxdt(x3, &c, p->pn_order), kp3 = c.inv_M * x3 * sqrt(x3);
                        double x4 = x + h*kx3; if (x4 >= x_isco || x4 <= 0.0) { merged = 1; break; }
                        double kx4 = gvs_pn_dxdt(x4, &c, p->pn_order), kp4 = c.inv_M * x4 * sqrt(x4);
                        x += (h/6.0)*(kx1 + 2.0*(kx2+kx3) + kx4);
                        phi += (h/6.0)*(kp1 + 2.0*(kp2+kp3) + kp4);
                        if (x >= x_isco || x <= 0.0) { merged = 1; break; }
                    }
                }
            }
        }
    });
}

// ===========================================================================
// CASE 4: gpu.gr.matched_filter.f32 (MPSGraph FFT, vDSP FFT+10c, 10c GCD)
// ===========================================================================

static void gvs_mf_double_one(const float *strain, const float *hk,
                              const float *psd,
                              const bm_gr_matched_filter_params *p,
                              double trig4[4], uint32_t *pidx_o)
{
    uint32_t nfft = p->n_fft, kmin = p->k_min, kmax = p->k_max, pb = p->n_chisq_bins;
    double four_df = 4.0 * (double)p->df, sig_sq = 0.0;
    for (uint32_t m = kmin; m <= kmax; m++) {
        double hr = hk[2u*m], hi = hk[2u*m+1u];
        sig_sq += four_df * (hr*hr + hi*hi) / (double)psd[m];
    }
    double sigma = sqrt(sig_sq), scale = four_df / sigma;
    double best_sq = -1.0, best_re = 0.0, best_im = 0.0;
    uint32_t best_j = 0u;
    double *qr = (double *)calloc(nfft, sizeof(double));
    double *qi = (double *)calloc(nfft, sizeof(double));
    for (uint32_t m = kmin; m <= kmax; m++) {
        double sr = strain[2u*m], si = strain[2u*m+1u], hr = hk[2u*m], hi = hk[2u*m+1u];
        double sc = scale / (double)psd[m];
        qr[m] = sc * (sr*hr + si*hi);
        qi[m] = sc * (si*hr - sr*hi);
    }
    // Exact double radix-2 IFFT
    uint32_t lg = gvs_log2_u32(nfft);
    for (uint32_t i = 0u; i < nfft; i++) {
        uint32_t r = 0u, v = i;
        for (uint32_t b = 0u; b < lg; b++) { r = (r << 1u) | (v & 1u); v >>= 1u; }
        if (i < r) {
            double tr = qr[i]; qr[i] = qr[r]; qr[r] = tr;
            double ti = qi[i]; qi[i] = qi[r]; qi[r] = ti;
        }
    }
    for (uint32_t len = 2u; len <= nfft; len <<= 1u) {
        uint32_t hl = len >> 1u;
        double ang = GVS_TWO_PI / (double)len;
        for (uint32_t g = 0u; g < nfft; g += len) {
            for (uint32_t k = 0u; k < hl; k++) {
                double wr = cos(ang * k), wi = sin(ang * k);
                uint32_t i0 = g + k, i1 = i0 + hl;
                double vr = qr[i1]*wr - qi[i1]*wi, vi = qr[i1]*wi + qi[i1]*wr;
                double ur = qr[i0], ui = qi[i0];
                qr[i0] = ur + vr; qi[i0] = ui + vi;
                qr[i1] = ur - vr; qi[i1] = ui - vi;
            }
        }
    }
    for (uint32_t j = 0u; j < nfft; j++) {
        double sq = qr[j]*qr[j] + qi[j]*qi[j];
        if (sq > best_sq) { best_sq = sq; best_j = j; best_re = qr[j]; best_im = qi[j]; }
    }
    free(qr); free(qi);
    double chisq_r = 0.0;
    if (pb >= 2u) {
        double bw[64] = {0}, bzr[64] = {0}, bzi[64] = {0}, cum = 0.0;
        double inv_ss = 1.0 / sig_sq, ast = GVS_TWO_PI / (double)nfft;
        uint32_t nm = nfft - 1u;
        for (uint32_t m = kmin; m <= kmax; m++) {
            double sr = strain[2u*m], si = strain[2u*m+1u], hr = hk[2u*m], hi = hk[2u*m+1u], sn = psd[m];
            double wm = four_df * (hr*hr + hi*hi) / sn;
            double bf = floor(((cum + 0.5*wm)*inv_ss) * (double)pb);
            cum += wm;
            uint32_t bi = bf <= 0.0 ? 0u : (bf >= (double)pb ? pb - 1u : (uint32_t)bf);
            bw[bi] += wm * inv_ss;
            double sc = scale / sn, r0 = sc*(sr*hr+si*hi), i0 = sc*(si*hr-sr*hi);
            double a = (double)(((uint64_t)m * best_j) & nm) * ast;
            double ca = cos(a), sa = sin(a);
            bzr[bi] += r0*ca - i0*sa; bzi[bi] += r0*sa + i0*ca;
        }
        double c2 = 0.0;
        for (uint32_t b = 0u; b < pb; b++) if (bw[b] > 1e-12) {
            double dr = bzr[b] - bw[b]*best_re, di = bzi[b] - bw[b]*best_im;
            c2 += (dr*dr + di*di) / bw[b];
        }
        chisq_r = c2 / (double)(2u * pb - 2u);
    }
    trig4[0] = sigma; trig4[1] = sqrt(best_sq > 0.0 ? best_sq : 0.0);
    trig4[2] = atan2(best_im, best_re); trig4[3] = chisq_r;
    *pidx_o = best_j;
}

static void gvs_base_mf_cpu(gvs_state *s, int use_vdsp)
{
    const bm_gr_matched_filter_params *p = &s->mf_p;
    const float *strain = (const float *)s->in0.contents;
    const float *hbank = (const float *)s->in1.contents;
    const float *psd = (const float *)s->in2.contents;
    float *trig = (float *)s->b0.contents;
    uint32_t *pidx = (uint32_t *)s->b1.contents;
    const uint32_t K = p->n_templates, nfft = p->n_fft, half = nfft >> 1u;
    const uint32_t stride_c = half + 1u, kmin = p->k_min, kmax = p->k_max, pb = p->n_chisq_bins;
    const double four_df = 4.0 * (double)p->df;

    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)K * tid) / GVS_CPU_THREADS);
        uint32_t k1 = (uint32_t)(((uint64_t)K * (tid + 1u)) / GVS_CPU_THREADS);
        float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
        float *buf_r = ws, *buf_i = ws + nfft, *buf_mag = ws + 2u * nfft;
        for (uint32_t k = k0; k < k1; k++) {
            const float *hk = hbank + (size_t)k * 2u * stride_c;
            double sig_sq = 0.0;
            for (uint32_t m = kmin; m <= kmax; m++) {
                double hr = hk[2u*m], hi = hk[2u*m+1u];
                sig_sq += four_df * (hr*hr + hi*hi) / (double)psd[m];
            }
            double sigma = sqrt(sig_sq), scale = four_df / sigma;
            float best_sq = -1.0f, best_re = 0.0f, best_im = 0.0f;
            uint32_t best_j = 0u;
            if (use_vdsp) {
                memset(buf_r, 0, nfft * sizeof(float));
                memset(buf_i, 0, nfft * sizeof(float));
                for (uint32_t m = kmin; m <= kmax; m++) {
                    float sr = strain[2u*m], si = strain[2u*m+1u], hr = hk[2u*m], hi = hk[2u*m+1u];
                    float sc = (float)(scale / (double)psd[m]);
                    buf_r[m] = sc * fmaf(sr, hr, si * hi);
                    buf_i[m] = sc * fmaf(si, hr, -sr * hi);
                }
                DSPSplitComplex scpx = {buf_r, buf_i};
                vDSP_fft_zip(s->vdsp_fft, &scpx, 1, s->vdsp_log2, kFFTDirection_Inverse);
                vDSP_zvmags(&scpx, 1, buf_mag, 1, nfft);
                vDSP_Length max_i = 0u;
                vDSP_maxvi(buf_mag, 1, &best_sq, &max_i, nfft);
                best_j = (uint32_t)max_i;
                best_re = buf_r[best_j]; best_im = buf_i[best_j];
            } else {
                float *er = buf_r, *ei = buf_r + half, *orv = buf_i, *oiv = buf_i + half;
                memset(er, 0, half * sizeof(float)); memset(ei, 0, half * sizeof(float));
                memset(orv, 0, half * sizeof(float)); memset(oiv, 0, half * sizeof(float));
                for (uint32_t m = kmin; m <= kmax; m++) {
                    float sr = strain[2u*m], si = strain[2u*m+1u], hr = hk[2u*m], hi = hk[2u*m+1u];
                    float sc = (float)(scale / (double)psd[m]);
                    float qr = sc * fmaf(sr, hr, si * hi), qi = sc * fmaf(si, hr, -sr * hi);
                    er[m] = qr; ei[m] = qi;
                    float wr = s->odd_re[m], wi = s->odd_im[m];
                    orv[m] = fmaf(qr, wr, -qi * wi); oiv[m] = fmaf(qr, wi, qi * wr);
                }
                gvs_ifft_unnorm(&s->half_pl, er, ei);
                gvs_ifft_unnorm(&s->half_pl, orv, oiv);
                for (uint32_t r = 0u; r < half; r++) {
                    float esq = fmaf(er[r], er[r], ei[r] * ei[r]);
                    if (esq > best_sq) { best_sq = esq; best_j = 2u*r; best_re = er[r]; best_im = ei[r]; }
                    float osq = fmaf(orv[r], orv[r], oiv[r] * oiv[r]);
                    if (osq > best_sq) { best_sq = osq; best_j = 2u*r + 1u; best_re = orv[r]; best_im = oiv[r]; }
                }
            }
            float chisq_r = 0.0f;
            if (pb >= 2u) {
                double bw[64] = {0}, bzr[64] = {0}, bzi[64] = {0}, cum = 0.0;
                double inv_ss = 1.0 / sig_sq, ast = GVS_TWO_PI / (double)nfft;
                uint32_t nm = nfft - 1u;
                for (uint32_t m = kmin; m <= kmax; m++) {
                    double sr = strain[2u*m], si = strain[2u*m+1u], hr = hk[2u*m], hi = hk[2u*m+1u], sn = psd[m];
                    double wm = four_df * (hr*hr + hi*hi) / sn;
                    double bf = floor(((cum + 0.5*wm)*inv_ss) * (double)pb);
                    cum += wm;
                    uint32_t bi = bf <= 0.0 ? 0u : (bf >= (double)pb ? pb - 1u : (uint32_t)bf);
                    bw[bi] += wm * inv_ss;
                    double sc = scale / sn, r0 = sc*(sr*hr+si*hi), i0 = sc*(si*hr-sr*hi);
                    double a = (double)(((uint64_t)m * best_j) & nm) * ast;
                    double ca = cos(a), sa = sin(a);
                    bzr[bi] += r0*ca - i0*sa; bzi[bi] += r0*sa + i0*ca;
                }
                double c2 = 0.0;
                for (uint32_t b = 0u; b < pb; b++) if (bw[b] > 1e-12) {
                    double dr = bzr[b] - bw[b]*(double)best_re, di = bzi[b] - bw[b]*(double)best_im;
                    c2 += (dr*dr + di*di) / bw[b];
                }
                chisq_r = (float)(c2 / (double)(2u * pb - 2u));
            }
            trig[4u*k + 0u] = (float)sigma;
            trig[4u*k + 1u] = sqrtf(best_sq > 0.0f ? best_sq : 0.0f);
            trig[4u*k + 2u] = atan2f(best_im, best_re);
            trig[4u*k + 3u] = chisq_r;
            pidx[k] = best_j;
        }
    });
}

static int gvs_build_mps_mf(gvs_state *s)
{
    const bm_gr_matched_filter_params *p = &s->mf_p;
    const uint32_t K = p->n_templates, nfft = p->n_fft, half = nfft >> 1u;
    const uint32_t stride_c = half + 1u, pb = p->n_chisq_bins;
    // Build full MPSGraph FFT + peak + Allen chi^2!
    NSArray<NSNumber *> *sh_s = @[@(1), @(stride_c), @(2)];
    NSArray<NSNumber *> *sh_h = @[@(K), @(stride_c), @(2)];
    NSArray<NSNumber *> *sh_p = @[@(1), @(stride_c)];
    NSArray<NSNumber *> *sh_tr = @[@(K), @(4)];
    NSArray<NSNumber *> *sh_pi = @[@(K)];

    // Precompute active band mask [1, half] and freq index [1, half]
    float *mask_h = (float *)calloc(half, sizeof(float));
    float *m_idx = (float *)malloc(half * sizeof(float));
    if (!mask_h || !m_idx) { free(mask_h); free(m_idx); return 0; }
    for (uint32_t m = 0u; m < half; m++) {
        m_idx[m] = (float)m;
        if (m >= p->k_min && m <= p->k_max) mask_h[m] = 1.0f;
    }

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *p_s = [g placeholderWithShape:sh_s dataType:MPSDataTypeFloat32 name:@"s"];
    MPSGraphTensor *p_h = [g placeholderWithShape:sh_h dataType:MPSDataTypeFloat32 name:@"h"];
    MPSGraphTensor *p_psd = [g placeholderWithShape:sh_p dataType:MPSDataTypeFloat32 name:@"psd"];
    MPSGraphTensor *t_mask = [g constantWithData:[NSData dataWithBytes:mask_h length:half * 4u] shape:@[@(1), @(half)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_midx = [g constantWithData:[NSData dataWithBytes:m_idx length:half * 4u] shape:@[@(1), @(half)] dataType:MPSDataTypeFloat32];
    free(mask_h); free(m_idx);

    MPSGraphTensor *s_h = [g sliceTensor:p_s dimension:1 start:0 length:half name:nil];
    MPSGraphTensor *h_h = [g sliceTensor:p_h dimension:1 start:0 length:half name:nil];
    MPSGraphTensor *psd_h = [g sliceTensor:p_psd dimension:1 start:0 length:half name:nil];
    MPSGraphTensor *sr = [g squeezeTensor:[g sliceTensor:s_h dimension:2 start:0 length:1 name:nil] axis:2 name:nil];
    MPSGraphTensor *si = [g squeezeTensor:[g sliceTensor:s_h dimension:2 start:1 length:1 name:nil] axis:2 name:nil];
    MPSGraphTensor *hr = [g squeezeTensor:[g sliceTensor:h_h dimension:2 start:0 length:1 name:nil] axis:2 name:nil];
    MPSGraphTensor *hi = [g squeezeTensor:[g sliceTensor:h_h dimension:2 start:1 length:1 name:nil] axis:2 name:nil];

    MPSGraphTensor *c4df = [g constantWithScalar:4.0 * p->df dataType:MPSDataTypeFloat32];
    MPSGraphTensor *h2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:hr secondaryTensor:hr name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:hi secondaryTensor:hi name:nil] name:nil];
    MPSGraphTensor *wm = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c4df secondaryTensor:h2 name:nil] secondaryTensor:psd_h name:nil]
                                            secondaryTensor:t_mask name:nil];
    MPSGraphTensor *sig_sq = [g reductionSumWithTensor:wm axis:1 name:nil]; // [K, 1]
    MPSGraphTensor *sigma = [g squareRootWithTensor:sig_sq name:nil];      // [K, 1]
    MPSGraphTensor *scale = [g divisionWithPrimaryTensor:c4df secondaryTensor:sigma name:nil];
    MPSGraphTensor *sc_m = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:scale secondaryTensor:psd_h name:nil] secondaryTensor:t_mask name:nil];
    MPSGraphTensor *qr = [g multiplicationWithPrimaryTensor:sc_m secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:sr secondaryTensor:hr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:si secondaryTensor:hi name:nil] name:nil] name:nil];
    MPSGraphTensor *qi = [g multiplicationWithPrimaryTensor:sc_m secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:si secondaryTensor:hr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:sr secondaryTensor:hi name:nil] name:nil] name:nil];

    // Zero-pad [K, half] -> [K, nfft] complex for Apple MPSGraph FFT
    MPSGraphTensor *z_pad = [g constantWithScalar:0.0 shape:@[@(K), @(half)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *qr_f = [g concatTensors:@[qr, z_pad] dimension:1 name:nil];
    MPSGraphTensor *qi_f = [g concatTensors:@[qi, z_pad] dimension:1 name:nil];
    MPSGraphTensor *qc = [g complexTensorWithRealTensor:qr_f imaginaryTensor:qi_f name:nil];
    MPSGraphFFTDescriptor *fdesc = [MPSGraphFFTDescriptor descriptor];
    fdesc.inverse = YES;
    fdesc.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *zc = [g fastFourierTransformWithTensor:qc axes:@[@(1)] descriptor:fdesc name:nil];
    MPSGraphTensor *zr = [g realPartOfTensor:zc name:nil];
    MPSGraphTensor *zi = [g imaginaryPartOfTensor:zc name:nil];
    MPSGraphTensor *zsq = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:zr secondaryTensor:zr name:nil]
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:zi secondaryTensor:zi name:nil] name:nil];
    MPSGraphTensor *best_sq = [g reductionMaximumWithTensor:zsq axis:1 name:nil]; // [K, 1]
    MPSGraphTensor *best_i32 = [g reductionArgMaximumWithTensor:zsq axis:1 name:nil]; // [K, 1] int32
    MPSGraphTensor *best_u32 = [g castTensor:[g squeezeTensor:best_i32 axis:1 name:nil] toType:MPSDataTypeUInt32 name:nil];
    MPSGraphTensor *best_re = [g gatherAlongAxis:1 withUpdatesTensor:zr indicesTensor:best_i32 name:nil]; // [K, 1]
    MPSGraphTensor *best_im = [g gatherAlongAxis:1 withUpdatesTensor:zi indicesTensor:best_i32 name:nil]; // [K, 1]
    MPSGraphTensor *pk_snr = [g squareRootWithTensor:[g maximumWithPrimaryTensor:best_sq secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *pk_ph = [g atan2WithPrimaryTensor:best_im secondaryTensor:best_re name:nil];

    // Exact p-bin Allen chi^2_r inside MPSGraph via cumulativeSum + matmul bin reduction!
    MPSGraphTensor *chisq = [g constantWithScalar:0.0 shape:@[@(K), @(1)] dataType:MPSDataTypeFloat32];
    if (pb >= 2u) {
        MPSGraphTensor *cum = [g cumulativeSumWithTensor:wm axis:1 exclusive:YES reverse:NO name:nil];
        MPSGraphTensor *frac = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:cum secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:wm name:nil] name:nil] secondaryTensor:sig_sq name:nil];
        MPSGraphTensor *bf = [g clampWithTensor:[g floorWithTensor:[g multiplicationWithPrimaryTensor:frac secondaryTensor:[g constantWithScalar:(double)pb dataType:MPSDataTypeFloat32] name:nil] name:nil]
                                 minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                                 maxValueTensor:[g constantWithScalar:(double)(pb - 1u) dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *bj_f = [g castTensor:best_i32 toType:MPSDataTypeFloat32 name:nil]; // [K, 1]
        MPSGraphTensor *ang = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_midx secondaryTensor:bj_f name:nil]
                                                 secondaryTensor:[g constantWithScalar:GVS_TWO_PI / (double)nfft dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *ca = [g cosWithTensor:ang name:nil];
        MPSGraphTensor *sa = [g sinWithTensor:ang name:nil];
        MPSGraphTensor *zrr = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qr secondaryTensor:ca name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:qi secondaryTensor:sa name:nil] name:nil];
        MPSGraphTensor *zri = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:qr secondaryTensor:sa name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:qi secondaryTensor:ca name:nil] name:nil];
        MPSGraphTensor *wn = [g divisionWithPrimaryTensor:wm secondaryTensor:sig_sq name:nil];
        // One-hot [K, half, pb] -> reduce sum over half -> [K, pb]
        MPSGraphTensor *bi32 = [g castTensor:bf toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *oh = [g oneHotWithIndicesTensor:bi32 depth:pb axis:2 dataType:MPSDataTypeFloat32 name:nil]; // [K, half, pb]
        MPSGraphTensor *bw = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g expandDimsOfTensor:wn axis:2 name:nil] secondaryTensor:oh name:nil] axis:1 name:nil]; // [K, 1, pb]
        MPSGraphTensor *bzr = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g expandDimsOfTensor:zrr axis:2 name:nil] secondaryTensor:oh name:nil] axis:1 name:nil];
        MPSGraphTensor *bzi = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:[g expandDimsOfTensor:zri axis:2 name:nil] secondaryTensor:oh name:nil] axis:1 name:nil];
        bw = [g squeezeTensor:bw axis:1 name:nil]; bzr = [g squeezeTensor:bzr axis:1 name:nil]; bzi = [g squeezeTensor:bzi axis:1 name:nil];
        MPSGraphTensor *dr = [g subtractionWithPrimaryTensor:bzr secondaryTensor:[g multiplicationWithPrimaryTensor:bw secondaryTensor:best_re name:nil] name:nil];
        MPSGraphTensor *di = [g subtractionWithPrimaryTensor:bzi secondaryTensor:[g multiplicationWithPrimaryTensor:bw secondaryTensor:best_im name:nil] name:nil];
        MPSGraphTensor *num = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dr secondaryTensor:dr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:di secondaryTensor:di name:nil] name:nil];
        MPSGraphTensor *term = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:bw secondaryTensor:[g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32] name:nil]
                                                 truePredicateTensor:[g divisionWithPrimaryTensor:num secondaryTensor:[g maximumWithPrimaryTensor:bw secondaryTensor:[g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32] name:nil] name:nil]
                                                falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
        chisq = [g divisionWithPrimaryTensor:[g reductionSumWithTensor:term axis:1 name:nil]
                             secondaryTensor:[g constantWithScalar:(double)(2u * pb - 2u) dataType:MPSDataTypeFloat32] name:nil];
    }
    MPSGraphTensor *trig_o = [g concatTensors:@[sigma, pk_snr, pk_ph, chisq] dimension:1 name:nil];
    MPSGraphShapedType *ts = [[MPSGraphShapedType alloc] initWithShape:sh_s dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *th = [[MPSGraphShapedType alloc] initWithShape:sh_h dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *tp = [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:MPSDataTypeFloat32];
    if (!gvs_bundle_compile(&s->mb0, g, @[p_s, p_h, p_psd], @[ts, th, tp], @[trig_o, best_u32])) return 0;

    MPSGraphTensorData *td_s = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_s dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_h = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh_h dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh_p dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tr = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_tr dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_pi dataType:MPSDataTypeUInt32];
    gvs_args_build(&s->mb0, @[td_s, td_h, td_p], @[td_tr, td_pi], &s->ma0);
    return 1;
}

static bm_status gvs_base_mf_mps(gvs_state *s, gvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    gvs_encode_mps(mcb, &s->mb0, &s->ma0, c);
    return gvs_wait_mps_cb(mcb);
}

// ===========================================================================
// CASE 5: gr.hetero.tov.f32 (vForce+10c GCD, 10c GCD)
// ===========================================================================

typedef struct gvs_tov_eos {
    uint32_t ns;
    double k[8], gam[8], igam[8], igm1[8], pdiv[8], aoff[8];
} gvs_tov_eos;

static void gvs_tov_eos_init(const bm_gr_tov_params *p, gvs_tov_eos *e)
{
    memset(e, 0, sizeof *e);
    e->ns = p->n_eos_segs;
    for (uint32_t i = 0u; i < e->ns; i++) {
        e->k[i] = p->eos_k[i]; e->gam[i] = p->eos_gamma[i];
        e->igam[i] = 1.0 / e->gam[i]; e->igm1[i] = 1.0 / (e->gam[i] - 1.0);
    }
    for (uint32_t i = 1u; i < e->ns; i++) {
        double rt = p->eos_rho_div[i];
        e->pdiv[i] = e->k[i - 1u] * pow(rt, e->gam[i - 1u]);
        e->aoff[i] = e->aoff[i - 1u] +
                     (e->k[i - 1u] / (e->gam[i - 1u] - 1.0)) * pow(rt, e->gam[i - 1u] - 1.0) -
                     (e->k[i] / (e->gam[i] - 1.0)) * pow(rt, e->gam[i] - 1.0);
    }
}

static inline int gvs_tov_rhs_d(const gvs_tov_eos *e, double r, double P,
                                double m, double y, double *dP, double *dm,
                                double *dnu, double *dy)
{
    if (!(P > 0.0) || !(r > 0.0)) return 0;
    double met = r - 2.0 * m;
    if (!(met > 1e-12 * r)) return 0;
    uint32_t sg = 0u;
    for (uint32_t i = 1u; i < e->ns; i++) if (P >= e->pdiv[i]) sg = i;
    double q = P / e->k[sg];
    double rho = (e->gam[sg] == 2.0) ? sqrt(q) : pow(q, e->igam[sg]);
    double eps = (1.0 + e->aoff[sg]) * rho + P * e->igm1[sg];
    double dep = (eps + P) / (e->gam[sg] * P);
    double r2 = r * r, fpir2 = GVS_FOUR_PI * r2, num = m + fpir2 * r * P;
    double irm = 1.0 / (r * met), dnv = 2.0 * num * irm;
    *dm = fpir2 * eps; *dP = -(eps + P) * num * irm; *dnu = dnv;
    double ivf = r / met, u = y - 2.0;
    *dy = ((-u*(5.0+u) + (2.0*m/r)*y*y + fpir2*y*(eps - P)) * ivf) / r -
          GVS_FOUR_PI*r*(5.0*eps + 9.0*P + (eps + P)*dep)*ivf + r*dnv*dnv;
    return isfinite(*dP) && isfinite(*dm) && isfinite(*dnu) && isfinite(*dy);
}

static inline int gvs_tov_rk4_d(const gvs_tov_eos *e, double r, double h,
                                double P, double m, double nu, double y,
                                double *Pn, double *mn, double *nun, double *yn)
{
    double kP1, km1, kn1, ky1, kP2, km2, kn2, ky2, kP3, km3, kn3, ky3, kP4, km4, kn4, ky4;
    if (!gvs_tov_rhs_d(e, r, P, m, y, &kP1, &km1, &kn1, &ky1)) return 0;
    double hh = 0.5 * h;
    if (!gvs_tov_rhs_d(e, r + hh, P + hh*kP1, m + hh*km1, y + hh*ky1, &kP2, &km2, &kn2, &ky2)) return 0;
    if (!gvs_tov_rhs_d(e, r + hh, P + hh*kP2, m + hh*km2, y + hh*ky2, &kP3, &km3, &kn3, &ky3)) return 0;
    if (!gvs_tov_rhs_d(e, r + h, P + h*kP3, m + h*km3, y + h*ky3, &kP4, &km4, &kn4, &ky4)) return 0;
    double h6 = h / 6.0;
    *Pn = P + h6*(kP1 + 2.0*(kP2 + kP3) + kP4);
    *mn = m + h6*(km1 + 2.0*(km2 + km3) + km4);
    *nun = nu + h6*(kn1 + 2.0*(kn2 + kn3) + kn4);
    *yn = y + h6*(ky1 + 2.0*(ky2 + ky3) + ky4);
    return isfinite(*Pn) && isfinite(*mn) && isfinite(*nun) && isfinite(*yn);
}

static void gvs_tov_k2_d(double C, double yR, double *k2o, double *lamo)
{
    double om = 1.0 - 2.0 * C;
    double num = 1.6 * om * om * (2.0 - yR + 2.0 * C * (yR - 1.0));
    double den_c5 = 0.0;
    if (C <= 0.08) {
        double A = 2.0 - yR, B = 2.0 * (yR - 1.0);
        double c0 = 3.0*A, c1 = 3.0*(B - 4.0*A), c2 = 12.0*(A - B), c3 = 12.0*B;
        double sum = 3.2*(3.0 + yR), pc = C, p2 = 64.0;
        for (int k = 6; k <= 16; k++) {
            double dk = c0*(-p2/k) + c1*(-0.5*p2/(k-1)) + c2*(-0.25*p2/(k-2)) + c3*(-0.125*p2/(k-3));
            sum += dk * pc; pc *= C; p2 *= 2.0;
        }
        den_c5 = sum;
    } else {
        double C2 = C*C, C3 = C2*C, C5 = C3*C2;
        double D = 2.0*C*(6.0 - 3.0*yR + 3.0*C*(5.0*yR - 8.0)) +
                   4.0*C3*(13.0 - 11.0*yR + C*(3.0*yR - 2.0) + 2.0*C2*(1.0 + yR)) +
                   3.0*om*om*(2.0 - yR + 2.0*C*(yR - 1.0))*log(om);
        den_c5 = D / C5;
    }
    double k2 = num / den_c5, C2 = C*C, C5 = C2*C2*C;
    *k2o = k2; *lamo = (2.0 / 3.0) * k2 / C5;
}

static void gvs_tov_one_d(double rho_c, const gvs_tov_eos *e,
                          const bm_gr_tov_params *p, double o8[8])
{
    uint32_t sg = 0u;
    for (uint32_t i = 1u; i < e->ns; i++) if (e->k[i]*pow(rho_c, e->gam[i]) >= e->pdiv[i]) sg = i;
    double Pc = e->k[sg] * pow(rho_c, e->gam[sg]);
    double ec = (1.0 + e->aoff[sg])*rho_c + Pc*e->igm1[sg];
    double dec = (ec + Pc) / (e->gam[sg] * Pc);
    double dr = p->dr, r0 = 0.02 * dr, r02 = r0 * r0;
    double P = Pc - (2.0*GVS_PI/3.0)*(ec+Pc)*(ec+3.0*Pc)*r02;
    double r = r0, m = (GVS_FOUR_PI/3.0)*ec*r02*r0;
    double nu = (GVS_FOUR_PI/3.0)*(ec+3.0*Pc)*r02;
    double y = 2.0 - (GVS_FOUR_PI/7.0)*(ec/3.0 + 11.0*Pc + (ec+Pc)*dec)*r02;
    double Ptol = 1e-10 * Pc;
    static const double rf[6] = {0.02, 0.04, 0.08, 0.16, 0.32, 0.36};
    for (int rs = 0; rs < 6; rs++) {
        double hr = rf[rs]*dr, Pn, mn, nun, yn;
        if (!gvs_tov_rk4_d(e, r, hr, P, m, nu, y, &Pn, &mn, &nun, &yn) || Pn <= Ptol) break;
        r += hr; P = Pn; m = mn; nu = nun; y = yn;
    }
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        double Pn, mn, nun, yn;
        int ok = gvs_tov_rk4_d(e, r, dr, P, m, nu, y, &Pn, &mn, &nun, &yn);
        if (!ok || Pn <= Ptol) {
            double lo = 0.0, hi = dr, Pb = P, mb = m, nub = nu, yb = y, rb = r;
            for (int bi = 0; bi < 16; bi++) {
                double mid = 0.5*(lo + hi), Pt, mt, nut, yt;
                if (gvs_tov_rk4_d(e, r, mid, P, m, nu, y, &Pt, &mt, &nut, &yt) && Pt > Ptol) {
                    lo = mid; rb = r + mid; Pb = Pt; mb = mt; nub = nut; yb = yt;
                } else hi = mid;
            }
            r = rb; P = Pb; m = mb; nu = nub; y = yb;
            double kP, km, kn, ky;
            if (gvs_tov_rhs_d(e, r, P, m, y, &kP, &km, &kn, &ky) && kP < -1e-30) {
                double dh = (e->gam[0] / (e->gam[0] - 1.0)) * (-P / kP);
                if (dh > 0.0 && dh < dr) { r += dh; m += dh*km; nu += dh*kn; y += dh*ky; }
            }
            break;
        }
        r += dr; P = Pn; m = mn; nu = nun; y = yn;
    }
    double C = m / r, k2 = 0.0, lam = 0.0;
    gvs_tov_k2_d(C, y, &k2, &lam);
    double nuR = log(1.0 - 2.0 * C);
    o8[0] = m; o8[1] = r; o8[2] = C; o8[3] = k2;
    o8[4] = lam; o8[5] = nuR; o8[6] = nuR - nu; o8[7] = y;
}

static void gvs_base_tov_cpu(gvs_state *s, int use_vforce)
{
    const bm_gr_tov_params *p = &s->tov_p;
    const float *ri = (const float *)s->in0.contents;
    float *to = (float *)s->b0.contents;
    gvs_tov_eos eos;
    gvs_tov_eos_init(p, &eos);
    uint32_t ns = p->n_stars;
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)ns * tid) / GVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)ns * (tid + 1u)) / GVS_CPU_THREADS);
        if (use_vforce) {
            float *ws = (float *)((uint8_t *)s->ws_base + tid * s->ws_stride);
            const uint32_t CH = 64u;
            float *om_v = ws, *ln_v = ws + CH;
            for (uint32_t b0 = i0; b0 < i1; b0 += CH) {
                uint32_t cnt = (b0 + CH <= i1) ? CH : (i1 - b0);
                int icnt = (int)cnt;
                for (uint32_t j = 0u; j < cnt; j++) {
                    double o8[8];
                    gvs_tov_one_d((double)ri[b0 + j], &eos, p, o8);
                    float *dst = to + 8u * (size_t)(b0 + j);
                    for (int f = 0; f < 8; f++) dst[f] = (float)o8[f];
                    om_v[j] = 1.0f - 2.0f * (float)o8[2];
                }
                vvlogf(ln_v, om_v, &icnt);
                for (uint32_t j = 0u; j < cnt; j++) {
                    float *dst = to + 8u * (size_t)(b0 + j);
                    float dnu = dst[5] - dst[6];
                    dst[5] = ln_v[j];
                    dst[6] = ln_v[j] - dnu;
                }
            }
        } else {
            for (uint32_t i = i0; i < i1; i++) {
                double o8[8];
                gvs_tov_one_d((double)ri[i], &eos, p, o8);
                float *dst = to + 8u * (size_t)i;
                for (int f = 0; f < 8; f++) dst[f] = (float)o8[f];
            }
        }
    });
}

// ===========================================================================
// CASE 6: gpu.gr.hydro.f32 (MPSGraph, vForce+10c GCD, 10c GCD)
// ===========================================================================

static inline float gvs_minmod(float a, float b)
{
    if (a * b <= 0.0f) return 0.0f;
    return fabsf(a) < fabsf(b) ? a : b;
}

static void gvs_hydro_c2p_d(double D, double Sx, double Sy, double tau,
                            double gam, double rfl, double pfl,
                            float *ro, float *vxo, float *vyo, float *po,
                            float *Wo)
{
    if (!(D > rfl)) D = rfl;
    double S2 = Sx * Sx + Sy * Sy, S = sqrt(S2), E = tau + D;
    double gm1 = gam - 1.0, gm1g = gm1 / gam;
    double p_lo = fmax(pfl, S - E), p_hi = fmax(gm1 * E, 2.0 * p_lo + pfl);
    for (int ex = 0; ex < 10; ex++) {
        double Z = E + p_hi, Z2S2 = (Z - S) * (Z + S);
        double iW = Z2S2 > 0.0 ? sqrt(Z2S2) / Z : 0.0;
        if (gm1g * (Z2S2 / Z - D * iW) - p_hi <= 0.0) break;
        p_hi *= 2.0;
    }
    double p = 0.5 * (p_lo + p_hi);
    for (int it = 0; it < 20; it++) {
        double Z = E + p, dZ = (E - S) + p;
        if (!(dZ > 0.0)) { p_lo = p; p = 0.5 * (p_lo + p_hi); continue; }
        double Z2S2 = dZ * (Z + S), iW = sqrt(Z2S2) / Z;
        double fv = gm1g * (Z2S2 / Z - D * iW) - p;
        if (fv > 0.0) p_lo = p; else p_hi = p;
        double tol = 1e-10 * (p + pfl);
        if (fabs(fv) <= tol || (p_hi - p_lo) <= tol) break;
        double v2 = S2 / (Z * Z), rho = D * iW, h = 1.0 + (gam / gm1) * (p / rho);
        double cs2 = (gam * p) / (rho * h), df = (v2 * cs2 - 1.0) / gam;
        double np = (df < -1e-12) ? (p - fv / df) : (0.5 * (p_lo + p_hi));
        if (!(np > p_lo && np < p_hi)) np = 0.5 * (p_lo + p_hi);
        p = np;
    }
    if (!(p > pfl)) p = pfl;
    double Z = E + p, vx = Sx / Z, vy = Sy / Z;
    double Z2S2 = ((E - S) + p) * (Z + S);
    double W = Z / sqrt(Z2S2 > 1e-30 ? Z2S2 : 1e-30);
    if (W < 1.0) W = 1.0;
    double rho = D / W;
    if (!(rho > rfl)) rho = rfl;
    *ro = (float)rho; *vxo = (float)vx; *vyo = (float)vy; *po = (float)p; *Wo = (float)W;
}

static inline void gvs_hydro_hlle(const float qm1[4], const float q0[4],
                                  const float q1[4], const float q2[4],
                                  float gam, float rfl, float pfl, int dir,
                                  float Fout[4])
{
    float qL[4], qR[4];
    for (int c = 0; c < 4; c++) {
        qL[c] = q0[c] + 0.5f * gvs_minmod(q1[c] - q0[c], q0[c] - qm1[c]);
        qR[c] = q1[c] - 0.5f * gvs_minmod(q2[c] - q1[c], q1[c] - q0[c]);
    }
    if (!(qL[0] > rfl) || !(qL[3] > pfl) || qL[1]*qL[1]+qL[2]*qL[2] >= 1.0f-1e-6f) memcpy(qL, q0, 16u);
    if (!(qR[0] > rfl) || !(qR[3] > pfl) || qR[1]*qR[1]+qR[2]*qR[2] >= 1.0f-1e-6f) memcpy(qR, q1, 16u);
    float UL[4], FL[4], UR[4], FR[4], lmL, lpL, lmR, lpR;
    for (int sd = 0; sd < 2; sd++) {
        const float *q = sd == 0 ? qL : qR;
        float *U = sd == 0 ? UL : UR, *F = sd == 0 ? FL : FR;
        float *lm = sd == 0 ? &lmL : &lmR, *lp = sd == 0 ? &lpL : &lpR;
        float rho = q[0], vx = q[1], vy = q[2], pr = q[3];
        float v2 = vx*vx + vy*vy;
        if (v2 > 1.0f - 1e-7f) v2 = 1.0f - 1e-7f;
        float om = 1.0f - v2, W = 1.0f / sqrtf(om);
        float h = 1.0f + (gam / (gam - 1.0f)) * (pr / rho), rhW2 = rho * h * W * W;
        U[0] = rho * W; U[1] = rhW2 * vx; U[2] = rhW2 * vy; U[3] = rhW2 - pr - U[0];
        float vn = dir == 0 ? vx : vy;
        F[0] = U[0] * vn; F[1] = U[1]*vn + (dir == 0 ? pr : 0.0f);
        F[2] = U[2]*vn + (dir == 1 ? pr : 0.0f); F[3] = (U[3] + pr) * vn;
        float cs2 = (gam * pr) / (rho * h);
        if (cs2 < 0.0f) cs2 = 0.0f;
        if (cs2 > 1.0f - 1e-7f) cs2 = 1.0f - 1e-7f;
        float disc = cs2 * om * ((1.0f - v2*cs2) - vn*vn*(1.0f - cs2));
        float sd_v = disc > 0.0f ? sqrtf(disc) : 0.0f;
        float invd = 1.0f / (1.0f - v2*cs2), mid = vn*(1.0f - cs2);
        *lm = (mid - sd_v) * invd; *lp = (mid + sd_v) * invd;
    }
    float am = fminf(0.0f, fminf(lmL, lmR)), ap = fmaxf(0.0f, fmaxf(lpL, lpR));
    float den = ap - am;
    if (den <= 1e-30f) { for (int c = 0; c < 4; c++) Fout[c] = 0.5f*(FL[c] + FR[c]); return; }
    for (int c = 0; c < 4; c++) Fout[c] = (ap*FL[c] - am*FR[c] + ap*am*(UR[c] - UL[c])) / den;
}

static void gvs_base_hydro_cpu(gvs_state *s, int use_vforce)
{
    const bm_gr_hydro_params *p = &s->hydro_p;
    const uint32_t nx = p->nx, ny = p->ny;
    const size_t N = (size_t)nx * ny;
    float *c_cur = s->aux0, *c_stg = s->aux1, *p_cur = s->aux2;
    float *c_out = (float *)s->b0.contents, *p_out = (float *)s->b1.contents;
    memcpy(c_cur, s->in0.contents, 4u * N * sizeof(float));

    // Initial C2P
    dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
        size_t i0 = (N * tid) / GVS_CPU_THREADS, i1 = (N * (tid + 1u)) / GVS_CPU_THREADS;
        for (size_t i = i0; i < i1; i++) {
            gvs_hydro_c2p_d(c_cur[i], c_cur[N+i], c_cur[2*N+i], c_cur[3*N+i],
                            p->gamma_eos, p->rho_floor, p->p_floor,
                            &p_cur[i], &p_cur[N+i], &p_cur[2*N+i], &p_cur[3*N+i], &p_cur[4*N+i]);
        }
    });
    for (uint32_t step = 0u; step < p->n_steps; step++) {
        for (uint32_t stg = 0u; stg < 2u; stg++) {
            const float *cin = (stg == 0u) ? c_cur : c_stg;
            const float *pin = (stg == 0u) ? p_cur : p_out;
            float *cnxt = (stg == 0u) ? c_stg : ((step + 1u == p->n_steps) ? c_out : c_cur);
            float *pnxt = (stg == 0u) ? p_out : ((step + 1u == p->n_steps) ? p_out : p_cur);
            dispatch_apply(GVS_CPU_THREADS, DISPATCH_APPLY_AUTO, ^(size_t tid) {
                uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / GVS_CPU_THREADS);
                uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / GVS_CPU_THREADS);
                float *ws = use_vforce ? (float *)((uint8_t *)s->ws_base + tid * s->ws_stride) : NULL;
                int inx = (int)nx;
                for (uint32_t y = y0; y < y1; y++) {
                    uint32_t ym2 = (y + ny - 2u) % ny, ym1 = (y + ny - 1u) % ny;
                    uint32_t yp1 = (y + 1u) % ny, yp2 = (y + 2u) % ny;
                    for (uint32_t x = 0u; x < nx; x++) {
                        uint32_t xm2 = (x + nx - 2u) % nx, xm1 = (x + nx - 1u) % nx;
                        uint32_t xp1 = (x + 1u) % nx, xp2 = (x + 2u) % nx;
                        float qm2[4], qm1[4], q0[4], qp1[4], qp2[4], Fm[4], Fp[4], L[4];
                        for (int c = 0; c < 4; c++) {
                            const float *pc = pin + (size_t)c * N;
                            qm2[c] = pc[(size_t)y*nx+xm2]; qm1[c] = pc[(size_t)y*nx+xm1];
                            q0[c] = pc[(size_t)y*nx+x]; qp1[c] = pc[(size_t)y*nx+xp1]; qp2[c] = pc[(size_t)y*nx+xp2];
                        }
                        gvs_hydro_hlle(qm2, qm1, q0, qp1, p->gamma_eos, p->rho_floor, p->p_floor, 0, Fm);
                        gvs_hydro_hlle(qm1, q0, qp1, qp2, p->gamma_eos, p->rho_floor, p->p_floor, 0, Fp);
                        for (int c = 0; c < 4; c++) L[c] = -(Fp[c] - Fm[c]) / p->dx;
                        if (ny > 1u) {
                            for (int c = 0; c < 4; c++) {
                                const float *pc = pin + (size_t)c * N;
                                qm2[c] = pc[(size_t)ym2*nx+x]; qm1[c] = pc[(size_t)ym1*nx+x];
                                qp1[c] = pc[(size_t)yp1*nx+x]; qp2[c] = pc[(size_t)yp2*nx+x];
                            }
                            gvs_hydro_hlle(qm2, qm1, q0, qp1, p->gamma_eos, p->rho_floor, p->p_floor, 1, Fm);
                            gvs_hydro_hlle(qm1, q0, qp1, qp2, p->gamma_eos, p->rho_floor, p->p_floor, 1, Fp);
                            for (int c = 0; c < 4; c++) L[c] -= (Fp[c] - Fm[c]) / p->dy;
                        }
                        size_t pos = (size_t)y * nx + x;
                        for (int c = 0; c < 4; c++) {
                            float u0 = c_cur[(size_t)c*N + pos], uc = cin[(size_t)c*N + pos];
                            cnxt[(size_t)c*N + pos] = (stg == 0u) ? (u0 + p->dt*L[c]) : (0.5f*(u0 + uc + p->dt*L[c]));
                        }
                    }
                    if (use_vforce) {
                        size_t roff = (size_t)y * nx;
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t pos = roff + x;
                            float sx = cnxt[N + pos], sy = cnxt[2*N + pos];
                            ws[x] = sx * sx + sy * sy;
                        }
                        vvsqrtf(ws + nx, ws, &inx);
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t pos = roff + x;
                            gvs_hydro_c2p_d(cnxt[pos], cnxt[N+pos], cnxt[2*N+pos], cnxt[3*N+pos],
                                            p->gamma_eos, p->rho_floor, p->p_floor,
                                            &pnxt[pos], &pnxt[N+pos], &pnxt[2*N+pos], &pnxt[3*N+pos], &pnxt[4*N+pos]);
                        }
                    } else {
                        for (uint32_t x = 0u; x < nx; x++) {
                            size_t pos = (size_t)y * nx + x;
                            gvs_hydro_c2p_d(cnxt[pos], cnxt[N+pos], cnxt[2*N+pos], cnxt[3*N+pos],
                                            p->gamma_eos, p->rho_floor, p->p_floor,
                                            &pnxt[pos], &pnxt[N+pos], &pnxt[2*N+pos], &pnxt[3*N+pos], &pnxt[4*N+pos]);
                        }
                    }
                }
            });
        }
    }
}

// MPSGraph 2D Valencia GRHD (MUSCL-minmod + HLLE + 8-iter safeguarded Newton C2P)
static MPSGraphTensor *gvs_mps_roll2d(MPSGraph *g, MPSGraphTensor *t,
                                      NSInteger ax, NSInteger shift, NSInteger dim)
{
    NSInteger s = ((shift % dim) + dim) % dim;
    if (s == 0) return t;
    return [g concatTensors:@[
        [g sliceTensor:t dimension:ax start:s length:dim - s name:nil],
        [g sliceTensor:t dimension:ax start:0 length:s name:nil]
    ] dimension:ax name:nil];
}

static MPSGraphTensor *gvs_mps_minmod(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *z = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *same = [g greaterThanWithPrimaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil] secondaryTensor:z name:nil];
    MPSGraphTensor *pick = [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:[g absoluteWithTensor:a name:nil] secondaryTensor:[g absoluteWithTensor:b name:nil] name:nil] truePredicateTensor:a falsePredicateTensor:b name:nil];
    return [g selectWithPredicateTensor:same truePredicateTensor:pick falsePredicateTensor:z name:nil];
}

static MPSGraphTensor *gvs_mps_hydro_c2p(MPSGraph *g, MPSGraphTensor *cons,
                                         float gam, float rfl, float pfl)
{
    #define AD(A_, B_) [g additionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SB(A_, B_) [g subtractionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define ML(A_, B_) [g multiplicationWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define DV(A_, B_) [g divisionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SC(V_) [g constantWithScalar:(V_) dataType:MPSDataTypeFloat32]
    MPSGraphTensor *D = [g maximumWithPrimaryTensor:[g sliceTensor:cons dimension:0 start:0 length:1 name:nil] secondaryTensor:SC(rfl) name:nil];
    MPSGraphTensor *Sx = [g sliceTensor:cons dimension:0 start:1 length:1 name:nil];
    MPSGraphTensor *Sy = [g sliceTensor:cons dimension:0 start:2 length:1 name:nil];
    MPSGraphTensor *tau = [g sliceTensor:cons dimension:0 start:3 length:1 name:nil];
    MPSGraphTensor *S2 = AD(ML(Sx, Sx), ML(Sy, Sy));
    MPSGraphTensor *S = [g squareRootWithTensor:S2 name:nil];
    MPSGraphTensor *E = AD(tau, D);
    float gm1 = gam - 1.0f, gm1g = gm1 / gam;
    MPSGraphTensor *p_lo = [g maximumWithPrimaryTensor:SB(S, E) secondaryTensor:SC(pfl) name:nil];
    MPSGraphTensor *p_hi = [g maximumWithPrimaryTensor:ML(SC(gm1), E) secondaryTensor:AD(ML(SC(2.0), p_lo), SC(pfl)) name:nil];
    MPSGraphTensor *p = ML(SC(0.5), AD(p_lo, p_hi));
    for (int it = 0; it < 10; it++) {
        MPSGraphTensor *Z = AD(E, p);
        MPSGraphTensor *Z2S2 = [g maximumWithPrimaryTensor:ML(SB(Z, S), AD(Z, S)) secondaryTensor:SC(1e-20) name:nil];
        MPSGraphTensor *iW = DV([g squareRootWithTensor:Z2S2 name:nil], Z);
        MPSGraphTensor *fv = SB(ML(SC(gm1g), SB(DV(Z2S2, Z), ML(D, iW))), p);
        MPSGraphTensor *gt0 = [g greaterThanWithPrimaryTensor:fv secondaryTensor:SC(0.0) name:nil];
        p_lo = [g selectWithPredicateTensor:gt0 truePredicateTensor:p falsePredicateTensor:p_lo name:nil];
        p_hi = [g selectWithPredicateTensor:gt0 truePredicateTensor:p_hi falsePredicateTensor:p name:nil];
        MPSGraphTensor *v2 = DV(S2, ML(Z, Z));
        MPSGraphTensor *rho = [g maximumWithPrimaryTensor:ML(D, iW) secondaryTensor:SC(rfl) name:nil];
        MPSGraphTensor *h = AD(SC(1.0), ML(SC(gam / gm1), DV(p, rho)));
        MPSGraphTensor *cs2 = DV(ML(SC(gam), p), ML(rho, h));
        MPSGraphTensor *df = DV(SB(ML(v2, cs2), SC(1.0)), SC(gam));
        MPSGraphTensor *np = SB(p, DV(fv, [g minimumWithPrimaryTensor:df secondaryTensor:SC(-1e-6) name:nil]));
        MPSGraphTensor *mid = ML(SC(0.5), AD(p_lo, p_hi));
        MPSGraphTensor *inb = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:np secondaryTensor:p_lo name:nil]
                                             secondaryTensor:[g lessThanWithPrimaryTensor:np secondaryTensor:p_hi name:nil] name:nil];
        p = [g selectWithPredicateTensor:inb truePredicateTensor:np falsePredicateTensor:mid name:nil];
    }
    p = [g maximumWithPrimaryTensor:p secondaryTensor:SC(pfl) name:nil];
    MPSGraphTensor *Z = AD(E, p);
    MPSGraphTensor *vx = DV(Sx, Z), *vy = DV(Sy, Z);
    MPSGraphTensor *Z2S2 = [g maximumWithPrimaryTensor:ML(SB(Z, S), AD(Z, S)) secondaryTensor:SC(1e-20) name:nil];
    MPSGraphTensor *W = [g maximumWithPrimaryTensor:DV(Z, [g squareRootWithTensor:Z2S2 name:nil]) secondaryTensor:SC(1.0) name:nil];
    MPSGraphTensor *rho = [g maximumWithPrimaryTensor:DV(D, W) secondaryTensor:SC(rfl) name:nil];
    #undef AD
    #undef SB
    #undef ML
    #undef DV
    #undef SC
    return [g concatTensors:@[rho, vx, vy, p, W] dimension:0 name:nil];
}

static MPSGraphTensor *gvs_mps_hlle_dir(MPSGraph *g, MPSGraphTensor *q4,
                                        NSInteger ax, NSInteger dim,
                                        float gam, int dir)
{
    #define AD(A_, B_) [g additionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SB(A_, B_) [g subtractionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define ML(A_, B_) [g multiplicationWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define DV(A_, B_) [g divisionWithPrimaryTensor:(A_) secondaryTensor:(B_) name:nil]
    #define SC(V_) [g constantWithScalar:(V_) dataType:MPSDataTypeFloat32]
    MPSGraphTensor *qm1 = gvs_mps_roll2d(g, q4, ax, -1, dim);
    MPSGraphTensor *qp1 = gvs_mps_roll2d(g, q4, ax, 1, dim);
    MPSGraphTensor *sl = gvs_mps_minmod(g, SB(qp1, q4), SB(q4, qm1));
    // Face i+1/2: qL = q[i] + 0.5*sl[i], qR = q[i+1] - 0.5*sl[i+1]
    MPSGraphTensor *qL = AD(q4, ML(SC(0.5), sl));
    MPSGraphTensor *qR = SB(qp1, ML(SC(0.5), gvs_mps_roll2d(g, sl, ax, 1, dim)));
    MPSGraphTensor *UL, *FL, *lmL, *lpL, *UR, *FR, *lmR, *lpR;
    for (int sd = 0; sd < 2; sd++) {
        MPSGraphTensor *q = sd == 0 ? qL : qR;
        MPSGraphTensor *rho = [g sliceTensor:q dimension:0 start:0 length:1 name:nil];
        MPSGraphTensor *vx = [g sliceTensor:q dimension:0 start:1 length:1 name:nil];
        MPSGraphTensor *vy = [g sliceTensor:q dimension:0 start:2 length:1 name:nil];
        MPSGraphTensor *pr = [g sliceTensor:q dimension:0 start:3 length:1 name:nil];
        MPSGraphTensor *v2 = [g minimumWithPrimaryTensor:AD(ML(vx, vx), ML(vy, vy)) secondaryTensor:SC(1.0 - 1e-6) name:nil];
        MPSGraphTensor *om = SB(SC(1.0), v2);
        MPSGraphTensor *W = DV(SC(1.0), [g squareRootWithTensor:om name:nil]);
        MPSGraphTensor *h = AD(SC(1.0), ML(SC(gam / (gam - 1.0)), DV(pr, rho)));
        MPSGraphTensor *rhW2 = ML(ML(rho, h), ML(W, W));
        MPSGraphTensor *D = ML(rho, W), *Sx = ML(rhW2, vx), *Sy = ML(rhW2, vy), *tau = SB(SB(rhW2, pr), D);
        MPSGraphTensor *vn = dir == 0 ? vx : vy;
        MPSGraphTensor *U = [g concatTensors:@[D, Sx, Sy, tau] dimension:0 name:nil];
        MPSGraphTensor *F = [g concatTensors:@[
            ML(D, vn),
            dir == 0 ? AD(ML(Sx, vn), pr) : ML(Sx, vn),
            dir == 1 ? AD(ML(Sy, vn), pr) : ML(Sy, vn),
            ML(AD(tau, pr), vn)
        ] dimension:0 name:nil];
        MPSGraphTensor *cs2 = [g clampWithTensor:DV(ML(SC(gam), pr), ML(rho, h)) minValueTensor:SC(0.0) maxValueTensor:SC(1.0 - 1e-6) name:nil];
        MPSGraphTensor *omv2c = SB(SC(1.0), ML(v2, cs2));
        MPSGraphTensor *disc = [g maximumWithPrimaryTensor:ML(ML(cs2, om), SB(omv2c, ML(ML(vn, vn), SB(SC(1.0), cs2)))) secondaryTensor:SC(0.0) name:nil];
        MPSGraphTensor *sdv = [g squareRootWithTensor:disc name:nil];
        MPSGraphTensor *mid = ML(vn, SB(SC(1.0), cs2));
        MPSGraphTensor *lm = DV(SB(mid, sdv), omv2c), *lp = DV(AD(mid, sdv), omv2c);
        if (sd == 0) { UL = U; FL = F; lmL = lm; lpL = lp; }
        else { UR = U; FR = F; lmR = lm; lpR = lp; }
    }
    MPSGraphTensor *am = [g minimumWithPrimaryTensor:SC(0.0) secondaryTensor:[g minimumWithPrimaryTensor:lmL secondaryTensor:lmR name:nil] name:nil];
    MPSGraphTensor *ap = [g maximumWithPrimaryTensor:SC(0.0) secondaryTensor:[g maximumWithPrimaryTensor:lpL secondaryTensor:lpR name:nil] name:nil];
    MPSGraphTensor *den = [g maximumWithPrimaryTensor:SB(ap, am) secondaryTensor:SC(1e-20) name:nil];
    MPSGraphTensor *Fp = DV(AD(SB(ML(ap, FL), ML(am, FR)), ML(ML(ap, am), SB(UR, UL))), den);
    MPSGraphTensor *Fm = gvs_mps_roll2d(g, Fp, ax, -1, dim);
    MPSGraphTensor *diff = SB(Fp, Fm);
    #undef AD
    #undef SB
    #undef ML
    #undef DV
    #undef SC
    return diff;
}

static int gvs_build_mps_hydro(gvs_state *s)
{
    const bm_gr_hydro_params *p = &s->hydro_p;
    size_t N = (size_t)p->nx * p->ny;
    NSArray<NSNumber *> *sh_c = @[@(4), @(p->ny), @(p->nx)];
    NSArray<NSNumber *> *sh_p = @[@(5), @(p->ny), @(p->nx)];
    s->mtmp[0] = gvs_alloc_shared(4u * N * 4u); // c_cur
    s->mtmp[1] = gvs_alloc_shared(4u * N * 4u); // c_stg
    s->mtmp[2] = gvs_alloc_shared(5u * N * 4u); // p_cur
    s->mtmp[3] = gvs_alloc_shared(5u * N * 4u); // p_stg
    if (!s->mtmp[0] || !s->mtmp[1] || !s->mtmp[2] || !s->mtmp[3]) return 0;

    MPSGraphShapedType *tc = [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *tp = [[MPSGraphShapedType alloc] initWithShape:sh_p dataType:MPSDataTypeFloat32];

    // Graph 0: init C2P
    MPSGraph *g0 = [[MPSGraph alloc] init];
    MPSGraphTensor *i_c = [g0 placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"c"];
    MPSGraphTensor *i_p = gvs_mps_hydro_c2p(g0, i_c, p->gamma_eos, p->rho_floor, p->p_floor);
    if (!gvs_bundle_compile(&s->mb0, g0, @[i_c], @[tc], @[i_p])) return 0;

    // Graph 1: SSP-RK2 full 1 step (stage 0 + stage 1 fused into one graph!)
    MPSGraph *g1 = [[MPSGraph alloc] init];
    MPSGraphTensor *s_c0 = [g1 placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"c0"];
    MPSGraphTensor *s_p0 = [g1 placeholderWithShape:sh_p dataType:MPSDataTypeFloat32 name:@"p0"];
    MPSGraphTensor *q0 = [g1 sliceTensor:s_p0 dimension:0 start:0 length:4 name:nil];
    MPSGraphTensor *dx0 = [g1 divisionWithPrimaryTensor:gvs_mps_hlle_dir(g1, q0, 2, p->nx, p->gamma_eos, 0) secondaryTensor:[g1 constantWithScalar:p->dx dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *dy0 = [g1 divisionWithPrimaryTensor:gvs_mps_hlle_dir(g1, q0, 1, p->ny, p->gamma_eos, 1) secondaryTensor:[g1 constantWithScalar:p->dy dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *c1 = [g1 subtractionWithPrimaryTensor:s_c0 secondaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:p->dt dataType:MPSDataTypeFloat32] secondaryTensor:[g1 additionWithPrimaryTensor:dx0 secondaryTensor:dy0 name:nil] name:nil] name:nil];
    MPSGraphTensor *p1 = gvs_mps_hydro_c2p(g1, c1, p->gamma_eos, p->rho_floor, p->p_floor);
    MPSGraphTensor *q1 = [g1 sliceTensor:p1 dimension:0 start:0 length:4 name:nil];
    MPSGraphTensor *dx1 = [g1 divisionWithPrimaryTensor:gvs_mps_hlle_dir(g1, q1, 2, p->nx, p->gamma_eos, 0) secondaryTensor:[g1 constantWithScalar:p->dx dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *dy1 = [g1 divisionWithPrimaryTensor:gvs_mps_hlle_dir(g1, q1, 1, p->ny, p->gamma_eos, 1) secondaryTensor:[g1 constantWithScalar:p->dy dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *c2 = [g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g1 subtractionWithPrimaryTensor:[g1 additionWithPrimaryTensor:s_c0 secondaryTensor:c1 name:nil]
                                                                              secondaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:p->dt dataType:MPSDataTypeFloat32] secondaryTensor:[g1 additionWithPrimaryTensor:dx1 secondaryTensor:dy1 name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *p2 = gvs_mps_hydro_c2p(g1, c2, p->gamma_eos, p->rho_floor, p->p_floor);
    if (!gvs_bundle_compile(&s->mb1, g1, @[s_c0, s_p0], @[tc, tp], @[c2, p2])) return 0;

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[0] shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_c1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[1] shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[2] shape:sh_p dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_p1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mtmp[3] shape:sh_p dataType:MPSDataTypeFloat32];
    gvs_args_build(&s->mb0, @[td_in], @[td_p0], &s->ma0);
    gvs_args_build(&s->mb1, @[td_c0, td_p0], @[td_c1, td_p1], &s->ma1);
    gvs_args_build(&s->mb1, @[td_c1, td_p1], @[td_c0, td_p0], &s->ma2);
    return 1;
}

static bm_status gvs_base_hydro_mps(gvs_state *s, gvs_cand c)
{
    const bm_gr_hydro_params *p = &s->hydro_p;
    size_t N = (size_t)p->nx * p->ny;
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_gvs_q];
    id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
    [bl0 copyFromBuffer:s->in0 sourceOffset:0u toBuffer:s->mtmp[0] destinationOffset:0u size:4u * N * 4u];
    [bl0 endEncoding];
    gvs_encode_mps(mcb, &s->mb0, &s->ma0, c);
    for (uint32_t st = 0u; st < p->n_steps; st++) {
        gvs_encode_mps(mcb, &s->mb1, (st & 1u) ? &s->ma2 : &s->ma1, c);
    }
    id<MTLBuffer> fc = (p->n_steps & 1u) ? s->mtmp[1] : s->mtmp[0];
    id<MTLBuffer> fp = (p->n_steps & 1u) ? s->mtmp[3] : s->mtmp[2];
    id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
    [bl1 copyFromBuffer:fc sourceOffset:0u toBuffer:s->b0 destinationOffset:0u size:4u * N * 4u];
    [bl1 copyFromBuffer:fp sourceOffset:0u toBuffer:s->b1 destinationOffset:0u size:5u * N * 4u];
    [bl1 endEncoding];
    return gvs_wait_mps_cb(mcb);
}

// ===========================================================================
// Common Runner, Corruption, Verification, Sampling & Prepare
// ===========================================================================

static bm_status gvs_run_ours_once(gvs_state *s)
{
    switch (s->kind) {
    case GVS_KERR:
        return bm_gpu_gr_kerr_ray_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->o0),
                                      gvs_buf(s->o1), &s->kerr_p, NULL);
    case GVS_BSSN:
        return bm_gpu_gr_bssn_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->o0),
                                  gvs_buf(s->o1), &s->bssn_p, NULL);
    case GVS_PN:
        return bm_gpu_gr_pn_waveform_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->o0),
                                         gvs_buf(s->o1), gvs_null(), gvs_null(),
                                         &s->pn_p, NULL);
    case GVS_MF:
        return bm_gpu_gr_matched_filter_f32(
            s->ctx, gvs_buf(s->in0), gvs_buf(s->in1), gvs_buf(s->in2),
            gvs_buf(s->o0), gvs_buf(s->o1), gvs_null(), &s->mf_p, NULL);
    case GVS_TOV:
        return bm_gpu_gr_tov_f32(s->ctx, gvs_buf(s->in0), gvs_buf(s->o0),
                                 &s->tov_p, NULL);
    case GVS_HYDRO:
        return bm_gpu_gr_hydro_f32(s->ctx, gvs_buf(s->in0), gvs_null(),
                                   gvs_buf(s->o0), gvs_buf(s->o1),
                                   &s->hydro_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status gvs_run_base_once(gvs_state *s, gvs_cand c)
{
    switch (s->kind) {
    case GVS_KERR:
        if (c >= GC_MPSG_EXL1) return gvs_base_kerr_mps(s, c);
        if (c == GC_VFORCE_10C) { gvs_base_kerr_vforce(s); return BM_OK; }
        gvs_base_kerr_gcd(s); return BM_OK;
    case GVS_BSSN:
        if (c >= GC_MPSG_EXL1) return gvs_base_bssn_mps(s, c);
        gvs_base_bssn_cpu(s, c == GC_VDSP_10C); return BM_OK;
    case GVS_PN:
        gvs_base_pn_cpu(s, c == GC_VFORCE_10C); return BM_OK;
    case GVS_MF:
        if (c >= GC_MPSG_EXL1) return gvs_base_mf_mps(s, c);
        gvs_base_mf_cpu(s, c == GC_VDSP_10C); return BM_OK;
    case GVS_TOV:
        gvs_base_tov_cpu(s, c == GC_VFORCE_10C); return BM_OK;
    case GVS_HYDRO:
        if (c >= GC_MPSG_EXL1) return gvs_base_hydro_mps(s, c);
        gvs_base_hydro_cpu(s, c == GC_VFORCE_10C); return BM_OK;
    }
    return BM_ERR_ARG;
}

static void gvs_corrupt_side(gvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int gvs_verify_side(const gvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)(side == VS_OURS ? s->o0 : s->b0).contents;
    const float *p1 = (side == VS_OURS ? s->o1 : s->b1) != nil
                          ? (const float *)(side == VS_OURS ? s->o1 : s->b1).contents
                          : NULL;
    if (!gvs_all_finite(p0, s->ref_full_n)) {
        snprintf(note, nsz, "non-finite primary output");
        return 0;
    }
    if (s->ref_full2 != NULL && p1 != NULL && !gvs_all_finite(p1, s->ref_full2_n)) {
        snprintf(note, nsz, "non-finite secondary output");
        return 0;
    }
    double r1 = gvs_rel_l2(p0, s->ref_full, s->ref_full_n);
    double r2 = (s->ref_full2 != NULL && p1 != NULL)
                    ? gvs_rel_l2(p1, s->ref_full2, s->ref_full2_n)
                    : 0.0;

    // Pure-double sampled parity check (always includes index 0)
    double d_num = 0.0, d_den = 0.0;
    for (size_t k = 0u; k < s->n_chk; k++) {
        uint32_t idx = s->chk_idx[k];
        for (size_t c = 0u; c < s->chk_stride; c++) {
            double v = (double)p0[(size_t)idx * s->chk_stride + c];
            double rf = s->ref_chk[k * s->chk_stride + c];
            double d = v - rf;
            d_num += d * d;
            d_den += rf * rf;
        }
    }
    double r_dbl = s->n_chk > 0u ? (sqrt(d_num) / (sqrt(d_den) + 1e-30)) : 0.0;

    if (s->kind == GVS_KERR) {
        // Strict check on index 0 + >=99.5% agreement outside chaotic photon-sphere rim
        uint32_t nr = s->kerr_p.n_rays, ok_cnt = 0u;
        double d0 = gvs_rel_l2(p0, s->ref_full, 8u);
        for (uint32_t i = 0u; i < nr; i++) {
            double ri_e = gvs_rel_l2(p0 + 8u * (size_t)i, s->ref_full + 8u * (size_t)i, 8u);
            if (ri_e < 5e-3) ok_cnt++;
        }
        double frac_ok = (double)ok_cnt / (double)nr;
        int ok = (d0 < 5e-3 && frac_ok >= 0.99 && r_dbl < 2e-2);
        snprintf(note, nsz, "r0=%.2e ok=%.4f dbl=%.2e", d0, frac_ok, r_dbl);
        return ok;
    } else if (s->kind == GVS_BSSN) {
        double c_abs = (s->ref_full2 != NULL && p1 != NULL)
                           ? gvs_max_abs(p1, s->ref_full2, s->ref_full2_n)
                           : 0.0;
        int ok = (r1 < 1e-4 && c_abs < 5e-4);
        snprintf(note, nsz, "state=%.2e cons_abs=%.2e", r1, c_abs);
        return ok;
    } else if (s->kind == GVS_PN) {
        int ok = (r1 < 2e-4 && r2 < 2e-4 && r_dbl < 2e-4);
        snprintf(note, nsz, "hp=%.2e hc=%.2e dbl=%.2e", r1, r2, r_dbl);
        return ok;
    } else if (s->kind == GVS_MF) {
        const uint32_t *pi = (const uint32_t *)(side == VS_OURS ? s->o1 : s->b1).contents;
        uint32_t K = s->mf_p.n_templates, match = 0u;
        for (uint32_t k = 0u; k < K; k++) if (pi[k] == s->ref_u32[k]) match++;
        int ok = (r1 < 5e-4 && r_dbl < 5e-4 && match * 100u >= K * 99u);
        snprintf(note, nsz, "trig=%.2e dbl=%.2e idx=%u/%u", r1, r_dbl, match, K);
        return ok;
    } else if (s->kind == GVS_TOV) {
        int ok = (r1 < 1e-4 && r_dbl < 1e-4);
        snprintf(note, nsz, "rel=%.2e dbl=%.2e", r1, r_dbl);
        return ok;
    } else {
        // Hydro: check rest-mass conservation too
        size_t N = (size_t)s->hydro_p.nx * s->hydro_p.ny;
        double dV = (double)s->hydro_p.dx * (double)s->hydro_p.dy;
        double mass = 0.0;
        for (size_t i = 0u; i < N; i++) mass += (double)p0[i] * dV;
        double dm = fabs(mass - s->hydro_mass0) / (s->hydro_mass0 + 1e-30);
        int ok = (r1 < 2e-4 && r2 < 2e-4 && dm < 1e-4);
        snprintf(note, nsz, "cons=%.2e prim=%.2e dM=%.2e", r1, r2, dm);
        return ok;
    }
}

static bm_status gvs_sample(void *vp, int side, uint32_t calls, uint64_t *ns)
{
    gvs_state *s = (gvs_state *)vp;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? gvs_run_ours_once(s)
                                         : gvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_gr_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL) return BM_ERR_ARG;
        gvs_kind kind;
        int need_dims = 2;
        bm_gr_mode mode = BM_GR_GPU;
        if (strcmp(request->name, "gr.hetero.kerr_ray.f32") == 0) {
            kind = GVS_KERR; need_dims = 2; mode = BM_GR_HETERO;
        } else if (strcmp(request->name, "gpu.gr.bssn.f32") == 0) {
            kind = GVS_BSSN; need_dims = 4; mode = BM_GR_GPU;
        } else if (strcmp(request->name, "gr.hetero.pn_waveform.f32") == 0) {
            kind = GVS_PN; need_dims = 2; mode = BM_GR_HETERO;
        } else if (strcmp(request->name, "gpu.gr.matched_filter.f32") == 0) {
            kind = GVS_MF; need_dims = 2; mode = BM_GR_GPU;
        } else if (strcmp(request->name, "gr.hetero.tov.f32") == 0) {
            kind = GVS_TOV; need_dims = 2; mode = BM_GR_HETERO;
        } else if (strcmp(request->name, "gpu.gr.hydro.f32") == 0) {
            kind = GVS_HYDRO; need_dims = 3; mode = BM_GR_GPU;
        } else {
            snprintf(message, message_size, "unknown gr case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != need_dims) {
            snprintf(message, message_size, "%s wants %d dimensions, got %d",
                     request->name, need_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int d = 0; d < need_dims; d++) {
            if (request->dims[d] == 0ull || request->dims[d] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim %d out of range", request->name, d);
                return BM_ERR_ARG;
            }
        }
        bm_status st = gvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        gvs_state *s = (gvs_state *)calloc(1u, sizeof(gvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_gr_create((__bridge void *)g_gvs_dev, (__bridge void *)g_gvs_q,
                              mode, &s->ctx, message, message_size);
        if (st != BM_OK) { gvs_release(s); return st; }

        uint64_t rng = 0x182BEEFCAFE00001ull + (uint64_t)kind * 997ull;
        gvs_cand cands[GVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == GVS_KERR) {
            uint32_t nr = (uint32_t)request->dims[0], ns = (uint32_t)request->dims[1];
            if (ns > BM_GR_MAX_KERR_STEPS) {
                snprintf(message, message_size, "kerr steps must be <= %u", BM_GR_MAX_KERR_STEPS);
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_in = (uint64_t)nr * 2ull * 4ull, b_out = (uint64_t)nr * 8ull * 4ull;
            uint64_t b_st = (uint64_t)nr * 4ull, b_mps = (uint64_t)nr * 24ull * 4ull;
            if (b_in + 3ull * b_out + 2ull * b_st + b_mps > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "kerr_ray exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->kerr_p = bm_gr_kerr_ray_params_default(nr, ns, 1.0f, 0.9f, 35.0f, 1.25f);
            s->kerr_p.r_disk_out = 20.0f;
            s->kerr_p.step_size = 0.05f;
            s->in0 = gvs_alloc_shared((size_t)b_in);
            s->o0 = gvs_alloc_shared((size_t)b_out);
            s->o1 = gvs_alloc_shared((size_t)b_st);
            s->b0 = gvs_alloc_shared((size_t)b_out);
            s->b1 = gvs_alloc_shared((size_t)b_st);
            s->ws_stride = 7u * 256u * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_out);
            s->ref_full_n = (size_t)nr * 8u;
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ws_base || !s->ref_full) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            float *ri = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < nr; i++) {
                ri[2u * i + 0u] = (i == 0u) ? 8.0f : (float)((gvs_u01(&rng) - 0.5) * 24.0);
                ri[2u * i + 1u] = (i == 0u) ? 3.0f : (float)((gvs_u01(&rng) - 0.5) * 24.0);
            }
            st = bm_cpu_gr_kerr_ray_f32(ri, s->ref_full, NULL, &s->kerr_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            s->n_chk = nr < 128u ? nr : 128u;
            s->chk_stride = 8u;
            s->chk_idx = (uint32_t *)malloc(s->n_chk * sizeof(uint32_t));
            s->ref_chk = (double *)malloc(s->n_chk * 8u * sizeof(double));
            if (!s->chk_idx || !s->ref_chk) { gvs_release(s); return BM_ERR_MEMORY; }
            for (size_t k = 0u; k < s->n_chk; k++) {
                uint32_t idx = (k == 0u) ? 0u : (uint32_t)((k * (uint64_t)nr) / s->n_chk);
                s->chk_idx[k] = idx;
                gvs_kerr_double_one((double)ri[2u*idx], (double)ri[2u*idx+1u], &s->kerr_p, &s->ref_chk[8u*k]);
            }
            if (gvs_build_mps_kerr(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(b_in + b_out + b_st);
            flops = (double)nr * (double)ns * 165.0;
        } else if (kind == GVS_BSSN) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1];
            uint32_t nz = (uint32_t)request->dims[2], ns = (uint32_t)request->dims[3];
            if (nx < 8u || nx > BM_GR_MAX_BSSN_DIM || ny < 8u || ny > BM_GR_MAX_BSSN_DIM ||
                nz < 8u || nz > BM_GR_MAX_BSSN_DIM || ns > 1000u) {
                snprintf(message, message_size, "bssn dims out of [8,256] or steps > 1000");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t N = (uint64_t)nx * ny * nz;
            uint64_t b_st = 24ull * N * 4ull, b_co = 4ull * N * 4ull;
            if (13ull * b_st + 3ull * b_co > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bssn exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            float dx = 8.0f / (float)nx;
            s->bssn_p = bm_gr_bssn_params_default(nx, ny, nz, ns, dx, 0.08f * dx);
            s->in0 = gvs_alloc_shared((size_t)b_st);
            s->o0 = gvs_alloc_shared((size_t)b_st);
            s->o1 = gvs_alloc_shared((size_t)b_co);
            s->b0 = gvs_alloc_shared((size_t)b_st);
            s->b1 = gvs_alloc_shared((size_t)b_co);
            s->aux0 = (float *)malloc((size_t)b_st);
            s->aux1 = (float *)malloc((size_t)b_st);
            s->aux2 = (float *)malloc((size_t)b_st);
            s->ws_stride = (size_t)24u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_st);
            s->ref_full2 = (float *)malloc((size_t)b_co);
            s->ref_full_n = (size_t)(24ull * N);
            s->ref_full2_n = (size_t)(4ull * N);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->aux0 || !s->aux1 || !s->aux2 ||
                !s->ws_base || !s->ref_full || !s->ref_full2) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            float *u0 = (float *)s->in0.contents;
            memset(u0, 0, (size_t)b_st);
            for (size_t i = 0u; i < (size_t)N; i++) {
                u0[1u * N + i] = 1.0f; u0[4u * N + i] = 1.0f; u0[6u * N + i] = 1.0f; u0[17u * N + i] = 1.0f;
            }
            for (uint32_t z = 0u; z < nz; z++) {
                double sz = sin(GVS_TWO_PI * (double)z / (double)nz);
                for (uint32_t y = 0u; y < ny; y++) {
                    double cy = cos(GVS_TWO_PI * (double)y / (double)ny);
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t idx = ((size_t)z * ny + y) * nx + x;
                        double h = 1.5e-3 * sz * cy;
                        u0[1u * N + idx] = (float)(1.0 + h);
                        u0[4u * N + idx] = (float)(1.0 / (1.0 + h));
                    }
                }
            }
            st = bm_cpu_gr_bssn_f32(u0, s->ref_full, s->ref_full2, &s->bssn_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            if (gvs_build_mps_bssn(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(2ull * b_st + b_co) * (double)ns;
            flops = (double)N * (double)ns * 4.0 * 1450.0;
        } else if (kind == GVS_PN) {
            uint32_t B = (uint32_t)request->dims[0], T = (uint32_t)request->dims[1];
            if (T < 2u) {
                snprintf(message, message_size, "pn_waveform requires samples >= 2");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_in = (uint64_t)B * 8ull * 4ull, b_wv = (uint64_t)B * T * 4ull;
            if (b_in + 6ull * b_wv > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "pn_waveform exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->pn_p = bm_gr_pn_waveform_params_default(B, T, 10.0f);
            s->in0 = gvs_alloc_shared((size_t)b_in);
            s->o0 = gvs_alloc_shared((size_t)b_wv);
            s->o1 = gvs_alloc_shared((size_t)b_wv);
            s->b0 = gvs_alloc_shared((size_t)b_wv);
            s->b1 = gvs_alloc_shared((size_t)b_wv);
            s->ws_stride = (size_t)11u * T * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_wv);
            s->ref_full2 = (float *)malloc((size_t)b_wv);
            s->ref_full_n = (size_t)B * T;
            s->ref_full2_n = (size_t)B * T;
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ws_base || !s->ref_full || !s->ref_full2) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            float *bi = (float *)s->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                bi[8u*b + 0u] = 8.0f + 30.0f * (float)gvs_u01(&rng);
                bi[8u*b + 1u] = 6.0f + 24.0f * (float)gvs_u01(&rng);
                bi[8u*b + 2u] = (float)((2.0 * gvs_u01(&rng) - 1.0) * 0.8);
                bi[8u*b + 3u] = (float)((2.0 * gvs_u01(&rng) - 1.0) * 0.8);
                bi[8u*b + 4u] = 200.0f;
                bi[8u*b + 5u] = (float)(gvs_u01(&rng) * GVS_PI);
                bi[8u*b + 6u] = 0.025f + 0.025f * (float)gvs_u01(&rng);
                bi[8u*b + 7u] = (float)(gvs_u01(&rng) * GVS_TWO_PI);
            }
            st = bm_cpu_gr_pn_waveform_f32(bi, s->ref_full, s->ref_full2, NULL, NULL, &s->pn_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            s->n_chk = B < 32u ? B : 32u;
            s->chk_stride = T;
            s->chk_idx = (uint32_t *)malloc(s->n_chk * sizeof(uint32_t));
            s->ref_chk = (double *)malloc(s->n_chk * T * sizeof(double));
            double *tmp_hc = (double *)malloc(T * sizeof(double));
            if (!s->chk_idx || !s->ref_chk || !tmp_hc) { free(tmp_hc); gvs_release(s); return BM_ERR_MEMORY; }
            for (size_t k = 0u; k < s->n_chk; k++) {
                uint32_t idx = (k == 0u) ? 0u : (uint32_t)((k * (uint64_t)B) / s->n_chk);
                s->chk_idx[k] = idx;
                gvs_pn_double_one(bi + 8u * idx, &s->pn_p, &s->ref_chk[k * T], tmp_hc);
            }
            free(tmp_hc);
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(b_in + 2ull * b_wv);
            flops = (double)B * (double)T * 185.0;
        } else if (kind == GVS_MF) {
            uint32_t K = (uint32_t)request->dims[0], nfft = (uint32_t)request->dims[1];
            if ((nfft & (nfft - 1u)) != 0u || nfft < 64u || nfft > BM_GR_MAX_MF_NFFT) {
                snprintf(message, message_size, "matched_filter requires power-of-2 fftlen in [64,65536]");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint32_t half = nfft >> 1u, stride_c = half + 1u;
            uint64_t b_s = 2ull * stride_c * 4ull, b_h = (uint64_t)K * 2ull * stride_c * 4ull;
            uint64_t b_p = (uint64_t)stride_c * 4ull, b_tr = (uint64_t)K * 4ull * 4ull;
            uint64_t b_pi = (uint64_t)K * 4ull;
            if (b_s + b_h + b_p + 3ull * b_tr + 3ull * b_pi > GVS_MAX_RAM_BYTES / 2u) {
                snprintf(message, message_size, "matched_filter exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            s->mf_p = bm_gr_matched_filter_params_default(K, nfft, 16u, half - 32u, 16u, 0.25f);
            s->in0 = gvs_alloc_shared((size_t)b_s);
            s->in1 = gvs_alloc_shared((size_t)b_h);
            s->in2 = gvs_alloc_shared((size_t)b_p);
            s->o0 = gvs_alloc_shared((size_t)b_tr);
            s->o1 = gvs_alloc_shared((size_t)b_pi);
            s->b0 = gvs_alloc_shared((size_t)b_tr);
            s->b1 = gvs_alloc_shared((size_t)b_pi);
            s->ws_stride = (size_t)3u * nfft * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->odd_re = (float *)malloc(half * sizeof(float));
            s->odd_im = (float *)malloc(half * sizeof(float));
            s->ref_full = (float *)malloc((size_t)b_tr);
            s->ref_u32 = (uint32_t *)malloc((size_t)b_pi);
            s->ref_full_n = (size_t)K * 4u;
            s->vdsp_log2 = gvs_log2_u32(nfft);
            s->vdsp_fft = vDSP_create_fftsetup(s->vdsp_log2, FFT_RADIX2);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ws_base || !s->odd_re || !s->odd_im || !s->ref_full || !s->ref_u32 ||
                !s->vdsp_fft || !gvs_fft_plan_init(&s->half_pl, half)) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            for (uint32_t m = 0u; m < half; m++) {
                double a = GVS_TWO_PI * (double)m / (double)nfft;
                s->odd_re[m] = (float)cos(a); s->odd_im[m] = (float)sin(a);
            }
            float *sf = (float *)s->in0.contents, *hf = (float *)s->in1.contents, *ps = (float *)s->in2.contents;
            memset(sf, 0, (size_t)b_s); memset(hf, 0, (size_t)b_h);
            for (uint32_t m = 0u; m < stride_c; m++) ps[m] = 1.0f + 0.05f * (float)m / (float)stride_c;
            for (uint32_t k = 0u; k < K; k++) {
                double chirp = 8.0 + 0.17 * (double)k;
                for (uint32_t m = s->mf_p.k_min; m <= s->mf_p.k_max; m++) {
                    double f = (double)m / (double)nfft;
                    double amp = pow(f + 0.015, -7.0 / 6.0);
                    double ph = chirp * pow(f + 0.01, -5.0 / 3.0) * 0.01;
                    hf[((size_t)k * stride_c + m) * 2u + 0u] = (float)(amp * cos(ph));
                    hf[((size_t)k * stride_c + m) * 2u + 1u] = (float)(amp * sin(ph));
                }
            }
            uint32_t j_inj = nfft / 3u + 17u;
            for (uint32_t m = s->mf_p.k_min; m <= s->mf_p.k_max; m++) {
                double hr = hf[m * 2u + 0u], hi = hf[m * 2u + 1u];
                double ang = 0.4 - GVS_TWO_PI * (double)(m * j_inj) / (double)nfft;
                sf[2u*m + 0u] = (float)(hr*cos(ang) - hi*sin(ang));
                sf[2u*m + 1u] = (float)(hr*sin(ang) + hi*cos(ang));
            }
            st = bm_cpu_gr_matched_filter_f32(sf, hf, ps, s->ref_full, s->ref_u32, NULL, &s->mf_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            s->n_chk = K < 16u ? K : 16u;
            s->chk_stride = 4u;
            s->chk_idx = (uint32_t *)malloc(s->n_chk * sizeof(uint32_t));
            s->ref_chk = (double *)malloc(s->n_chk * 4u * sizeof(double));
            if (!s->chk_idx || !s->ref_chk) { gvs_release(s); return BM_ERR_MEMORY; }
            for (size_t c = 0u; c < s->n_chk; c++) {
                uint32_t idx = (c == 0u) ? 0u : (uint32_t)((c * (uint64_t)K) / s->n_chk);
                s->chk_idx[c] = idx;
                uint32_t dummy_j = 0u;
                gvs_mf_double_one(sf, hf + (size_t)idx * 2u * stride_c, ps, &s->mf_p, &s->ref_chk[4u * c], &dummy_j);
            }
            // MPSGraph one-hot [K, half, 16] fits comfortably under 512 MiB for default shapes
            if ((uint64_t)K * half * 16ull * 4ull <= (1ull << 30) && gvs_build_mps_mf(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VDSP_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(b_s + b_h + b_p + b_tr + b_pi);
            flops = (double)K * (double)nfft * (5.0 * log2((double)nfft) + 32.0);
        } else if (kind == GVS_TOV) {
            uint32_t ns = (uint32_t)request->dims[0], nst = (uint32_t)request->dims[1];
            if (nst < 16u || nst > BM_GR_MAX_TOV_STEPS) {
                snprintf(message, message_size, "tov steps must be in [16,%u]", BM_GR_MAX_TOV_STEPS);
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t b_in = (uint64_t)ns * 4ull, b_out = (uint64_t)ns * 8ull * 4ull;
            if (b_in + 3ull * b_out > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "tov exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            float dr = 16.0f / (float)nst;
            s->tov_p = bm_gr_tov_params_default(ns, nst, dr, 100.0f, 2.0f);
            s->tov_p.n_eos_segs = 2u;
            s->tov_p.eos_rho_div[1] = 1.5e-3f;
            s->tov_p.eos_gamma[1] = 2.6f;
            s->tov_p.eos_k[1] = (float)(100.0 * pow(1.5e-3, 2.0 - 2.6));
            s->in0 = gvs_alloc_shared((size_t)b_in);
            s->o0 = gvs_alloc_shared((size_t)b_out);
            s->b0 = gvs_alloc_shared((size_t)b_out);
            s->ws_stride = 2u * 64u * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_out);
            s->ref_full_n = (size_t)ns * 8u;
            if (!s->in0 || !s->o0 || !s->b0 || !s->ws_base || !s->ref_full) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            float *rh = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < ns; i++) {
                rh[i] = 3e-4f + 2.7e-3f * (float)i / (float)(ns > 1u ? ns - 1u : 1u);
            }
            st = bm_cpu_gr_tov_f32(rh, s->ref_full, &s->tov_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            gvs_tov_eos eos;
            gvs_tov_eos_init(&s->tov_p, &eos);
            s->n_chk = ns < 128u ? ns : 128u;
            s->chk_stride = 8u;
            s->chk_idx = (uint32_t *)malloc(s->n_chk * sizeof(uint32_t));
            s->ref_chk = (double *)malloc(s->n_chk * 8u * sizeof(double));
            if (!s->chk_idx || !s->ref_chk) { gvs_release(s); return BM_ERR_MEMORY; }
            for (size_t k = 0u; k < s->n_chk; k++) {
                uint32_t idx = (k == 0u) ? 0u : (uint32_t)((k * (uint64_t)ns) / s->n_chk);
                s->chk_idx[k] = idx;
                gvs_tov_one_d((double)rh[idx], &eos, &s->tov_p, &s->ref_chk[8u * k]);
            }
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(b_in + b_out);
            flops = (double)ns * (double)nst * 150.0;
        } else {
            // GVS_HYDRO: Nx x Ny x Steps
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2];
            if (nx < 4u || nx > BM_GR_MAX_HYDRO_DIM || ny < 4u || ny > BM_GR_MAX_HYDRO_DIM ||
                ns == 0u || ns > 10000u) {
                snprintf(message, message_size, "hydro dims out of range");
                gvs_release(s); return BM_ERR_ARG;
            }
            uint64_t N = (uint64_t)nx * ny;
            uint64_t b_c = 4ull * N * 4ull, b_p = 5ull * N * 4ull;
            if (8ull * b_c + 7ull * b_p > GVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "hydro exceeds 6 GiB cap");
                gvs_release(s); return BM_ERR_MEMORY;
            }
            float dx = 1.0f / (float)nx;
            float gam = 5.0f / 3.0f;
            s->hydro_p = bm_gr_hydro_params_default(nx, ny, ns, dx, 0.2f * dx, gam);
            s->hydro_p.bc = BM_GR_HYDRO_BC_PERIODIC;
            s->in0 = gvs_alloc_shared((size_t)b_c);
            s->o0 = gvs_alloc_shared((size_t)b_c);
            s->o1 = gvs_alloc_shared((size_t)b_p);
            s->b0 = gvs_alloc_shared((size_t)b_c);
            s->b1 = gvs_alloc_shared((size_t)b_p);
            s->aux0 = (float *)malloc((size_t)b_c);
            s->aux1 = (float *)malloc((size_t)b_c);
            s->aux2 = (float *)malloc((size_t)b_p);
            s->ws_stride = (size_t)2u * nx * sizeof(float) + 64u;
            s->ws_base = malloc(GVS_CPU_THREADS * s->ws_stride);
            s->ref_full = (float *)malloc((size_t)b_c);
            s->ref_full2 = (float *)malloc((size_t)b_p);
            s->ref_full_n = (size_t)(4ull * N);
            s->ref_full2_n = (size_t)(5ull * N);
            if (!s->in0 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->aux0 || !s->aux1 || !s->aux2 ||
                !s->ws_base || !s->ref_full || !s->ref_full2) {
                snprintf(message, message_size, "out of memory"); gvs_release(s); return BM_ERR_MEMORY;
            }
            float *ci = (float *)s->in0.contents;
            double mass0 = 0.0, dV = (double)dx * (double)dx;
            for (uint32_t y = 0u; y < ny; y++) {
                double cy = cos(GVS_TWO_PI * (double)y / (double)ny);
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = (size_t)y * nx + x;
                    double sx = sin(GVS_TWO_PI * (double)x / (double)nx);
                    double rho = 1.5 + 0.4 * sx * cy;
                    double vx = 0.30 * cy, vy = -0.25 * sx;
                    double pr = 1.0 + 0.3 * sx;
                    double v2 = vx*vx + vy*vy, W = 1.0 / sqrt(1.0 - v2);
                    double h = 1.0 + ((double)gam / ((double)gam - 1.0)) * (pr / rho);
                    double rhW2 = rho * h * W * W;
                    ci[0u * N + idx] = (float)(rho * W);
                    ci[1u * N + idx] = (float)(rhW2 * vx);
                    ci[2u * N + idx] = (float)(rhW2 * vy);
                    ci[3u * N + idx] = (float)(rhW2 - pr - rho * W);
                    mass0 += (double)ci[0u * N + idx] * dV;
                }
            }
            s->hydro_mass0 = mass0;
            st = bm_cpu_gr_hydro_f32(ci, NULL, s->ref_full, s->ref_full2, &s->hydro_p, NULL);
            if (st != BM_OK) { gvs_release(s); return st; }
            if (gvs_build_mps_hydro(s)) {
                s->has_mps = 1;
                cands[n_cands++] = GC_MPSG_EXL1;
                cands[n_cands++] = GC_MPSG_EXL0;
                cands[n_cands++] = GC_MPSG_L1;
                cands[n_cands++] = GC_MPSG_L0;
            }
            cands[n_cands++] = GC_VFORCE_10C;
            cands[n_cands++] = GC_GCD_10C;
            bytes = (double)(2ull * b_c + b_p) * (double)ns;
            flops = (double)N * (double)ns * 2.0 * 480.0;
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = gvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            gvs_release(s);
            return st;
        }
        if (request->corrupt == VS_OURS) gvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = gvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every base candidate, pick fastest passing via shown_4g(med)
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            gvs_cand c = cands[ci];
            bm_status cs = gvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && gvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         gvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < GVS_TRIAL_WARM_NS) {
                    if (gvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[GVS_TRIAL_SAMPLES];
                for (int r = 0; r < GVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = gvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, GVS_TRIAL_SAMPLES, sizeof(double), gvs_cmp_double);
                    med = ts[GVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", gvs_cand_name(c), med);
                double sh = gvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", gvs_cand_name(c));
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
            gvs_release(s);
            return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = gvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) { gvs_release(s); return st; }
        if (request->corrupt == VS_BASE) gvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = gvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle HETERO EMA calibration before timed blocks begin
        for (int w = 0; w < 4; w++) (void)gvs_run_ours_once(s);

        pair->state = s;
        pair->sample = gvs_sample;
        pair->release = gvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s", gvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
