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

#include <baremetal/cosmo.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define KVS_CPU_THREADS 10u
#define KVS_TRIAL_SAMPLES 3
#define KVS_TRIAL_WARM_NS 15000000ull
#define KVS_SPIN_TIMEOUT_NS 60000000000ull
#define KVS_MAX_CANDS 8
#define KVS_MAX_RAM_BYTES (6ull << 30)
#define KVS_PI 3.14159265358979323846264338327950288
#define KVS_TWO_PI 6.28318530717958647692528676655900577
#define KVS_DH100 2997.92458
#define KVS_TH100 9.777922216807891
#define KVS_MCH0 5.836

typedef enum kvs_kind {
    KVS_FLRW = 0,
    KVS_TRANSIT = 1,
    KVS_PM3D = 2,
    KVS_LENSING = 3,
    KVS_PK_CL = 4,
    KVS_STELLAR = 5,
} kvs_kind;

typedef enum kvs_cand {
    KC_VFORCE_10C = 0,
    KC_VDSP_10C = 1,
    KC_GCD_10C = 2,
    KC_MPSG_EXL1 = 3,
    KC_MPSG_EXL0 = 4,
    KC_MPSG_L1 = 5,
    KC_MPSG_L0 = 6,
} kvs_cand;

static id<MTLDevice> g_kvs_dev;
static id<MTLCommandQueue> g_kvs_q;
static id<MTLSharedEvent> g_kvs_ev;
static uint64_t g_kvs_sig;

static bm_status kvs_open_metal(char *message, size_t message_size)
{
    if (g_kvs_dev != nil) return BM_OK;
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
    g_kvs_dev = dev;
    g_kvs_q = q;
    g_kvs_ev = ev;
    return BM_OK;
}

static const char *kvs_cand_name(kvs_cand c)
{
    switch (c) {
    case KC_VFORCE_10C: return "vforce.10c";
    case KC_VDSP_10C:   return "vdsp.10c";
    case KC_GCD_10C:    return "gcd.10c";
    case KC_MPSG_EXL1:  return "mpsg.exl1";
    case KC_MPSG_EXL0:  return "mpsg.exl0";
    case KC_MPSG_L1:    return "mpsg.l1.ev";
    case KC_MPSG_L0:    return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t kvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double kvs_u01(uint64_t *st)
{
    return ((double)(kvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int kvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double kvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> kvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_kvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_cosmo_buf kvs_buf(id<MTLBuffer> b)
{
    return (bm_cosmo_buf){(__bridge void *)b, 0u};
}

static inline bm_cosmo_buf kvs_null(void)
{
    return (bm_cosmo_buf){NULL, 0u};
}

static double kvs_max_abs(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double kvs_rel_l2(const float *a, const float *b, size_t n)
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

static bm_status kvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_kvs_sig;
    [mcb encodeSignalEvent:g_kvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_kvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > KVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph 4-Mode Bundle Helper (exl1, exl0, l1.ev, l0.ev)
// ---------------------------------------------------------------------------

typedef struct kvs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} kvs_mps_bundle;

typedef struct kvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} kvs_mps_args;

static void kvs_mps_bundle_clear(kvs_mps_bundle *b)
{
    b->g = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->feed_order = nil;
    b->target_order = nil;
}

static void kvs_mps_args_clear(kvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int kvs_bundle_compile(kvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    kvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_kvs_dev];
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
        kvs_mps_bundle_clear(b);
        return 0;
    }
    return (b->ex_l1 != nil && b->ex_l0 != nil);
}

static void kvs_args_bind(kvs_mps_args *a, const kvs_mps_bundle *b,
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

static void kvs_bundle_encode(MPSCommandBuffer *mcb, const kvs_mps_bundle *b,
                              const kvs_mps_args *a, kvs_cand cand)
{
    if (cand == KC_MPSG_EXL1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (cand == KC_MPSG_EXL0) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (cand == KC_MPSG_L1) {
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
// Benchmark State Structure
// ---------------------------------------------------------------------------

typedef struct kvs_state {
    kvs_kind kind;
    bm_gpu_cosmo *ctx;
    kvs_cand best_cand;

    bm_cosmo_flrw_params flrw_p;
    bm_cosmo_transit_params tr_p;
    bm_cosmo_pm3d_params pm_p;
    bm_cosmo_lensing_params ln_p;
    bm_cosmo_pk_cl_params pk_p;
    bm_cosmo_stellar_params st_p;

    id<MTLBuffer> in0, in1, in2, in3, in4, in5;
    id<MTLBuffer> o0, o1, o2, o3;
    id<MTLBuffer> b0, b1, b2, b3;

    float *ref0, *ref1, *ref2, *ref3;
    size_t ref0_n, ref1_n, ref2_n, ref3_n;

    // Precomputed helper tables (PM3D KDK schedule, vDSP FFTSetup, pk Bessel)
    float *pm_kick;
    float *pm_drift;
    float *pm_k1d;
    float *pm_green;
    float *pm_rho;
    float *pm_cre;
    float *pm_cim;
    float *pm_f4;
    FFTSetup vdsp_fft_x;
    FFTSetup vdsp_fft_yz;
    vDSP_Length log2n;
    id<MTLBuffer> mps_rho;
    id<MTLBuffer> mps_f4;
    id<MTLBuffer> mps_aux0;
    id<MTLBuffer> mps_aux1;
    id<MTLBuffer> mps_aux2;

    float *pk_m0;
    float *pk_m2;
    float *pk_lnk;
    float *pk_wlnk;
    float *pk_wth2;
    float *pk_wz;

    int has_mps;
    kvs_mps_bundle mb;
    kvs_mps_args ma;
} kvs_state;

static void kvs_release(void *raw)
{
    kvs_state *s = (kvs_state *)raw;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_cosmo_free(s->ctx);
    kvs_mps_args_clear(&s->ma);
    kvs_mps_bundle_clear(&s->mb);
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil; s->in4 = nil; s->in5 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil;
    s->mps_rho = nil; s->mps_f4 = nil;
    s->mps_aux0 = nil; s->mps_aux1 = nil; s->mps_aux2 = nil;
    free(s->ref0); free(s->ref1); free(s->ref2); free(s->ref3);
    free(s->pm_kick); free(s->pm_drift); free(s->pm_k1d); free(s->pm_green);
    free(s->pm_rho); free(s->pm_cre); free(s->pm_cim); free(s->pm_f4);
    if (s->vdsp_fft_x != NULL) vDSP_destroy_fftsetup(s->vdsp_fft_x);
    if (s->vdsp_fft_yz != NULL) vDSP_destroy_fftsetup(s->vdsp_fft_yz);
    free(s->pk_m0); free(s->pk_m2); free(s->pk_lnk);
    free(s->pk_wlnk); free(s->pk_wth2); free(s->pk_wz);
    free(s);
}

// ---------------------------------------------------------------------------
// Pillar 1 Baselines: FLRW (vforce.10c & gcd.10c — ZERO libbaremetal calls!)
// ---------------------------------------------------------------------------

static const double k_kvs_gl4_x[4] = {
    -0.86113631159405257522, -0.33998104358485626480,
     0.33998104358485626480,  0.86113631159405257522
};
static const double k_kvs_gl4_w[4] = {
     0.34785484513745385737,  0.65214515486254614263,
     0.65214515486254614263,  0.34785484513745385737
};

static inline double kvs_flrw_e2_d(double u, double om, double ode, double orad,
                                   double ok, double w0, double wa,
                                   double *dlnh, double *oma)
{
    double e1 = exp(u), a = 1.0 / e1;
    double e2 = e1 * e1, e3 = e2 * e1, e4 = e2 * e2;
    double de = 0.0;
    if (ode != 0.0) {
        double arg = 3.0 * (1.0 + w0 + wa) * u - 3.0 * wa * (1.0 - a);
        de = ode * exp(arg);
    }
    double rt = orad * e4, mt = om * e3, kt = ok * e2;
    double E2 = rt + mt + kt + de;
    if (dlnh != NULL) {
        double w_a = w0 + wa * (1.0 - a);
        double dE2 = -4.0 * rt - 3.0 * mt - 2.0 * kt - 3.0 * (1.0 + w_a) * de;
        *dlnh = 0.5 * (dE2 / E2);
        *oma = mt / E2;
    }
    return E2;
}

static void kvs_flrw_gcd_10c(const kvs_state *s, float *dist_out, float *gr_out)
{
    const uint32_t nm = s->flrw_p.n_models, nz = s->flrw_p.n_z;
    const float *mod = (const float *)s->in0.contents;
    const float *zg = (const float *)s->in1.contents;
    double ug[BM_COSMO_MAX_FLRW_Z];
    for (uint32_t j = 0u; j < nz; j++) ug[j] = log1p((double)zg[j]);
    const double *ug_p = ug;
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        double lnD_arr[BM_COSMO_MAX_FLRW_Z];
        for (uint32_t m = m0; m < m1; m++) {
            const float *mp = mod + (size_t)m * 6u;
            double om = mp[0], ode = mp[1], orad = mp[2], w0 = mp[3], wa = mp[4], h = mp[5];
            double ok = 1.0 - om - ode - orad;
            double h0 = 100.0 * h, dh = KVS_DH100 / h, th = KVS_TH100 / h;
            double chi = 0.0, tl = 0.0, u_prev = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                double uc = ug_p[j], du = uc - u_prev;
                if (du > 0.0) {
                    uint32_t nsub = (uint32_t)ceil(du * 4.0);
                    if (nsub < 1u) nsub = 1u;
                    if (nsub > 64u) nsub = 64u;
                    double hs = du / (double)nsub, sc = 0.0, st = 0.0;
                    for (uint32_t sb = 0u; sb < nsub; sb++) {
                        double um = u_prev + ((double)sb + 0.5) * hs;
                        for (int q = 0; q < 4; q++) {
                            double uq = um + 0.5 * hs * k_kvs_gl4_x[q];
                            double invE = 1.0 / sqrt(kvs_flrw_e2_d(uq, om, ode, orad, ok, w0, wa, NULL, NULL));
                            st += k_kvs_gl4_w[q] * invE;
                            sc += k_kvs_gl4_w[q] * exp(uq) * invE;
                        }
                    }
                    chi += 0.5 * hs * sc;
                    tl += 0.5 * hs * st;
                    u_prev = uc;
                }
                double opz = 1.0 + (double)zg[j];
                double E = sqrt(kvs_flrw_e2_d(uc, om, ode, orad, ok, w0, wa, NULL, NULL));
                double chi_m = dh * chi, xk = ok * chi * chi, dm;
                if (fabs(xk) < 1e-4) dm = chi_m * (1.0 + xk * (1.0 / 6.0 + xk / 120.0));
                else if (ok > 0.0) dm = (dh / sqrt(ok)) * sinh(sqrt(ok) * chi);
                else dm = (dh / sqrt(-ok)) * sin(sqrt(-ok) * chi);
                float *dst = dist_out + ((size_t)m * nz + j) * 8u;
                dst[0] = (float)(h0 * E);
                dst[1] = (float)chi_m;
                dst[2] = (float)dm;
                dst[3] = (float)(opz * dm);
                dst[4] = (float)(dm / opz);
                dst[5] = (float)(th * tl);
                dst[6] = (float)((dh * dm * dm) / E);
            }
            double a_init = 0.25 / (1.0 + (double)zg[nz - 1u]);
            if (a_init > 1e-3) a_init = 1e-3;
            if (a_init < 1e-5) a_init = 1e-5;
            double xc = log(a_init);
            double f = (om == 0.0) ? 0.0 : (1.0 / (1.0 + (2.0 * orad) / (3.0 * om * a_init)));
            double lnD = 0.0;
            for (int j = (int)nz - 1; j >= -1; j--) {
                double xt = (j >= 0) ? -ug_p[j] : 0.0;
                double dxt = xt - xc;
                if (dxt > 0.0) {
                    uint32_t ns = (uint32_t)ceil(dxt / 0.05);
                    if (ns < 1u) ns = 1u;
                    if (ns > 256u) ns = 256u;
                    double hs = dxt / (double)ns;
                    for (uint32_t st = 0u; st < ns; st++) {
                        double xs = xc + (double)st * hs;
                        double dl1, om1, dl2, om2, dl4, om4;
                        kvs_flrw_e2_d(-xs, om, ode, orad, ok, w0, wa, &dl1, &om1);
                        kvs_flrw_e2_d(-(xs + 0.5 * hs), om, ode, orad, ok, w0, wa, &dl2, &om2);
                        kvs_flrw_e2_d(-(xs + hs), om, ode, orad, ok, w0, wa, &dl4, &om4);
                        double k1 = 1.5 * om1 - f * f - (2.0 + dl1) * f;
                        double fm1 = f + 0.5 * hs * k1;
                        double k2 = 1.5 * om2 - fm1 * fm1 - (2.0 + dl2) * fm1;
                        double fm2 = f + 0.5 * hs * k2;
                        double k3 = 1.5 * om2 - fm2 * fm2 - (2.0 + dl2) * fm2;
                        double fm3 = f + hs * k3;
                        double k4 = 1.5 * om4 - fm3 * fm3 - (2.0 + dl4) * fm3;
                        double f0 = f;
                        f += (hs / 6.0) * (k1 + 2.0 * (k2 + k3) + k4);
                        lnD += (hs / 6.0) * (f0 + 2.0 * (fm1 + fm2) + fm3);
                    }
                    xc = xt;
                }
                if (j >= 0) {
                    lnD_arr[j] = lnD;
                    if (gr_out != NULL) gr_out[(size_t)m * nz + (uint32_t)j] = (float)f;
                }
            }
            for (uint32_t j = 0u; j < nz; j++) {
                dist_out[((size_t)m * nz + j) * 8u + 7u] = (float)exp(lnD_arr[j] - lnD);
            }
        }
    });
}

// Accelerate vForce + 10-core GCD FLRW baseline (vectorized 64-model chunks!)
static void kvs_flrw_vforce_10c(const kvs_state *s, float *dist_out, float *gr_out)
{
    const uint32_t nm = s->flrw_p.n_models, nz = s->flrw_p.n_z;
    const float *mod = (const float *)s->in0.contents;
    const float *zg = (const float *)s->in1.contents;
    float ug[BM_COSMO_MAX_FLRW_Z];
    for (uint32_t j = 0u; j < nz; j++) ug[j] = log1pf(zg[j]);
    const float *ug_p = ug;
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        enum { BK = 64 };
        float om[BK], ode[BK], orad[BK], ok[BK], w0[BK], wa[BK], cpl[BK], dh[BK], th[BK], h0[BK];
        float chi[BK], tl[BK], arg[BK], ex[BK], e2[BK], invE[BK], f[BK], lnD[BK];
        float dl1[BK], om1[BK], dl2[BK], om2[BK], dl4[BK], om4[BK];
        for (uint32_t mb = m0; mb < m1; mb += BK) {
            int bn = (int)((mb + BK <= m1) ? BK : (m1 - mb));
            for (int l = 0; l < bn; l++) {
                const float *mp = mod + (size_t)(mb + (uint32_t)l) * 6u;
                om[l] = mp[0]; ode[l] = mp[1]; orad[l] = mp[2];
                w0[l] = mp[3]; wa[l] = mp[4];
                ok[l] = (1.0f - mp[0]) - mp[1] - mp[2];
                cpl[l] = 3.0f * (1.0f + mp[3] + mp[4]);
                h0[l] = 100.0f * mp[5];
                dh[l] = (float)KVS_DH100 / mp[5];
                th[l] = (float)KVS_TH100 / mp[5];
                chi[l] = 0.0f; tl[l] = 0.0f;
            }
            float u_prev = 0.0f;
            for (uint32_t j = 0u; j < nz; j++) {
                float uc = ug_p[j], du = uc - u_prev;
                if (du > 0.0f) {
                    uint32_t nsub = (uint32_t)ceilf(du * 4.0f);
                    if (nsub < 1u) nsub = 1u;
                    if (nsub > 64u) nsub = 64u;
                    float hs = du / (float)nsub;
                    float sc[BK] = {0}, st[BK] = {0};
                    for (uint32_t sb = 0u; sb < nsub; sb++) {
                        float um = u_prev + ((float)sb + 0.5f) * hs;
                        for (int q = 0; q < 4; q++) {
                            float uq = um + 0.5f * hs * (float)k_kvs_gl4_x[q];
                            float e1 = expf(uq), a = 1.0f / e1;
                            float q2 = e1 * e1, q3 = q2 * e1, q4 = q2 * q2;
                            float oma_f = 1.0f - a;
                            for (int l = 0; l < bn; l++) arg[l] = cpl[l] * uq - 3.0f * wa[l] * oma_f;
                            vvexpf(ex, arg, &bn);
                            for (int l = 0; l < bn; l++) {
                                e2[l] = orad[l] * q4 + om[l] * q3 + ok[l] * q2 + ode[l] * ex[l];
                            }
                            vvrsqrtf(invE, e2, &bn);
                            float wq = (float)k_kvs_gl4_w[q], wqe = wq * e1;
                            for (int l = 0; l < bn; l++) {
                                st[l] += wq * invE[l];
                                sc[l] += wqe * invE[l];
                            }
                        }
                    }
                    for (int l = 0; l < bn; l++) {
                        chi[l] += 0.5f * hs * sc[l];
                        tl[l] += 0.5f * hs * st[l];
                    }
                    u_prev = uc;
                }
                float opz = 1.0f + zg[j], a = 1.0f / opz;
                float q2 = opz * opz, q3 = q2 * opz, q4 = q2 * q2, oma_f = 1.0f - a;
                for (int l = 0; l < bn; l++) arg[l] = cpl[l] * uc - 3.0f * wa[l] * oma_f;
                vvexpf(ex, arg, &bn);
                for (int l = 0; l < bn; l++) {
                    e2[l] = orad[l] * q4 + om[l] * q3 + ok[l] * q2 + ode[l] * ex[l];
                }
                vvsqrtf(invE, e2, &bn); // invE holds E here
                for (int l = 0; l < bn; l++) {
                    float E = invE[l], chi_m = dh[l] * chi[l];
                    float xk = ok[l] * chi[l] * chi[l], dm;
                    if (fabsf(xk) < 1e-4f) dm = chi_m * (1.0f + xk * (1.0f / 6.0f + xk / 120.0f));
                    else if (ok[l] > 0.0f) dm = (dh[l] / sqrtf(ok[l])) * sinhf(sqrtf(ok[l]) * chi[l]);
                    else dm = (dh[l] / sqrtf(-ok[l])) * sinf(sqrtf(-ok[l]) * chi[l]);
                    float *dst = dist_out + ((size_t)(mb + (uint32_t)l) * nz + j) * 8u;
                    dst[0] = h0[l] * E; dst[1] = chi_m; dst[2] = dm;
                    dst[3] = opz * dm; dst[4] = dm / opz;
                    dst[5] = th[l] * tl[l]; dst[6] = (dh[l] * dm * dm) / E;
                }
            }
            float a_init = 0.25f / (1.0f + zg[nz - 1u]);
            if (a_init > 1e-3f) a_init = 1e-3f;
            if (a_init < 1e-5f) a_init = 1e-5f;
            float xc = logf(a_init);
            for (int l = 0; l < bn; l++) {
                f[l] = (om[l] == 0.0f) ? 0.0f : (1.0f / (1.0f + (2.0f * orad[l]) / (3.0f * om[l] * a_init)));
                lnD[l] = 0.0f;
            }
            #define VF_FLRW_EVAL(XU, DL_O, OM_O) do { \
                float uu = -(XU), e1 = expf(uu), aa = 1.0f / e1; \
                float q2 = e1 * e1, q3 = q2 * e1, q4 = q2 * q2, oma_f = 1.0f - aa; \
                for (int l = 0; l < bn; l++) arg[l] = cpl[l] * uu - 3.0f * wa[l] * oma_f; \
                vvexpf(ex, arg, &bn); \
                for (int l = 0; l < bn; l++) { \
                    float rt = orad[l] * q4, mt = om[l] * q3, kt = ok[l] * q2, dt = ode[l] * ex[l]; \
                    float E2v = rt + mt + kt + dt; \
                    float w_a = w0[l] + wa[l] * oma_f; \
                    float dE2 = -4.0f * rt - 3.0f * mt - 2.0f * kt - 3.0f * (1.0f + w_a) * dt; \
                    (DL_O)[l] = 0.5f * (dE2 / E2v); \
                    (OM_O)[l] = mt / E2v; \
                } \
            } while (0)
            for (int j = (int)nz - 1; j >= -1; j--) {
                float xt = (j >= 0) ? -ug_p[j] : 0.0f;
                float dxt = xt - xc;
                if (dxt > 0.0f) {
                    uint32_t ns = (uint32_t)ceilf(dxt / 0.05f);
                    if (ns < 1u) ns = 1u;
                    if (ns > 256u) ns = 256u;
                    float hs = dxt / (float)ns;
                    for (uint32_t st = 0u; st < ns; st++) {
                        float xs = xc + (float)st * hs;
                        VF_FLRW_EVAL(xs, dl1, om1);
                        VF_FLRW_EVAL(xs + 0.5f * hs, dl2, om2);
                        VF_FLRW_EVAL(xs + hs, dl4, om4);
                        for (int l = 0; l < bn; l++) {
                            float f0 = f[l];
                            float k1 = 1.5f * om1[l] - f0 * f0 - (2.0f + dl1[l]) * f0;
                            float fm1 = f0 + 0.5f * hs * k1;
                            float k2 = 1.5f * om2[l] - fm1 * fm1 - (2.0f + dl2[l]) * fm1;
                            float fm2 = f0 + 0.5f * hs * k2;
                            float k3 = 1.5f * om2[l] - fm2 * fm2 - (2.0f + dl2[l]) * fm2;
                            float fm3 = f0 + hs * k3;
                            float k4 = 1.5f * om4[l] - fm3 * fm3 - (2.0f + dl4[l]) * fm3;
                            f[l] = f0 + (hs / 6.0f) * (k1 + 2.0f * (k2 + k3) + k4);
                            lnD[l] += (hs / 6.0f) * (f0 + 2.0f * (fm1 + fm2) + fm3);
                        }
                    }
                    xc = xt;
                }
                if (j >= 0) {
                    for (int l = 0; l < bn; l++) {
                        dist_out[((size_t)(mb + (uint32_t)l) * nz + (uint32_t)j) * 8u + 7u] = lnD[l];
                        if (gr_out != NULL) gr_out[(size_t)(mb + (uint32_t)l) * nz + (uint32_t)j] = f[l];
                    }
                }
            }
            #undef VF_FLRW_EVAL
            for (uint32_t j = 0u; j < nz; j++) {
                for (int l = 0; l < bn; l++) {
                    arg[l] = dist_out[((size_t)(mb + (uint32_t)l) * nz + j) * 8u + 7u] - lnD[l];
                }
                vvexpf(ex, arg, &bn);
                for (int l = 0; l < bn; l++) {
                    dist_out[((size_t)(mb + (uint32_t)l) * nz + j) * 8u + 7u] = ex[l];
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 2 Baselines: Mandel-Agol Transit & RV (vforce.10c & gcd.10c)
// ---------------------------------------------------------------------------

static inline double kvs_carlson_rf(double x, double y, double z)
{
    for (int it = 0; it < 12; it++) {
        double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        double lam = sx * (sy + sz) + sy * sz;
        x = 0.25 * (x + lam); y = 0.25 * (y + lam); z = 0.25 * (z + lam);
        double A = (x + y + z) / 3.0;
        if (fmax(fabs(x - A), fmax(fabs(y - A), fabs(z - A))) < 1e-5 * A) break;
    }
    double A = (x + y + z) / 3.0;
    double X = (A - x) / A, Y = (A - y) / A, Z = -(X + Y);
    double E2 = X * Y - Z * Z, E3 = X * Y * Z;
    return (1.0 - E2 / 10.0 + E3 / 14.0 + E2 * E2 / 24.0 - 3.0 * E2 * E3 / 44.0) / sqrt(A);
}

static inline double kvs_carlson_rd(double x, double y, double z)
{
    double sum = 0.0, fac = 1.0;
    for (int it = 0; it < 12; it++) {
        double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        double lam = sx * (sy + sz) + sy * sz;
        sum += 3.0 * fac / (sz * (z + lam));
        fac *= 0.25;
        x = 0.25 * (x + lam); y = 0.25 * (y + lam); z = 0.25 * (z + lam);
        double A = 0.2 * (x + y + 3.0 * z);
        if (fmax(fabs(x - A), fmax(fabs(y - A), fabs(z - A))) < 1e-5 * A) break;
    }
    double A = 0.2 * (x + y + 3.0 * z);
    double X = (A - x) / A, Y = (A - y) / A, Z = -(X + Y) / 3.0;
    double E2 = X * Y - 6.0 * Z * Z, E3 = (3.0 * X * Y - 8.0 * Z * Z) * Z;
    double E4 = 3.0 * (X * Y - Z * Z) * Z * Z, E5 = X * Y * Z * Z * Z;
    return sum + fac * (1.0 - 3.0 * E2 / 14.0 + E3 / 6.0 + 9.0 * E2 * E2 / 88.0 -
                        3.0 * E4 / 22.0 - 9.0 * E2 * E3 / 52.0 + 3.0 * E5 / 26.0) / (A * sqrt(A));
}

static inline double kvs_carlson_rj(double x, double y, double z, double p)
{
    double delta = (p - x) * (p - y) * (p - z);
    if (delta < 0.0) delta = 0.0;
    double sum = 0.0, fac = 1.0;
    for (int it = 0; it < 12; it++) {
        double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z), sp = sqrt(p);
        double lam = sx * (sy + sz) + sy * sz;
        double d = (sp + sx) * (sp + sy) * (sp + sz);
        double e = delta / (d * d);
        double rc = (e < 1e-4) ? (1.0 + e * (-1.0 / 3.0 + e * (0.2 - e / 7.0)))
                               : (atan(sqrt(e)) / sqrt(e));
        sum += 6.0 * fac * rc / d;
        fac *= 0.25;
        delta *= 0.015625;
        x = 0.25 * (x + lam); y = 0.25 * (y + lam); z = 0.25 * (z + lam); p = 0.25 * (p + lam);
        double A = 0.2 * (x + y + z + 2.0 * p);
        if (fmax(fmax(fabs(x - A), fabs(y - A)), fmax(fabs(z - A), fabs(p - A))) < 1e-5 * A) break;
    }
    double A = 0.2 * (x + y + z + 2.0 * p);
    double X = (A - x) / A, Y = (A - y) / A, Z = (A - z) / A, P = (A - p) / A;
    double E2 = X * Y + X * Z + Y * Z - 3.0 * P * P;
    double E3 = X * Y * Z + 2.0 * E2 * P + 4.0 * P * P * P;
    double E4 = (2.0 * X * Y * Z + E2 * P + 3.0 * P * P * P) * P;
    double E5 = X * Y * Z * P * P;
    return sum + fac * (1.0 - 3.0 * E2 / 14.0 + E3 / 6.0 + 9.0 * E2 * E2 / 88.0 -
                        3.0 * E4 / 22.0 - 9.0 * E2 * E3 / 52.0 + 3.0 * E5 / 26.0) / (A * sqrt(A));
}

static inline double kvs_mandel_agol(double z, double p, double c0, double c2,
                                     double c4, double inv_omega)
{
    if (z >= 1.0 + p) return 1.0;
    if (p >= 1.0 && z <= p - 1.0) return 0.0;
    double p2 = p * p, z2 = z * z, I0, I2;
    if (z <= 1.0 - p) {
        I0 = p2;
        I2 = p2 * (1.0 - z2 - 0.5 * p2);
    } else {
        double a = (z - p) * (z - p), b = (z + p) * (z + p);
        double ck0 = (p2 + z2 - 1.0) / (2.0 * p * z);
        double ck1 = (1.0 - p2 + z2) / (2.0 * z);
        if (ck0 < -1.0) ck0 = -1.0;
        if (ck0 > 1.0) ck0 = 1.0;
        if (ck1 < -1.0) ck1 = -1.0;
        if (ck1 > 1.0) ck1 = 1.0;
        double k0 = acos(ck0), k1 = acos(ck1);
        double sq = sqrt(fmax(0.0, (1.0 - a) * (b - 1.0)));
        I0 = (p2 * k0 + k1 - 0.5 * sq) / KVS_PI;
        double eta1 = (0.5 / KVS_PI) * (k1 + p2 * (p2 + 2.0 * z2) * k0 -
                                        0.25 * (1.0 + 5.0 * p2 + z2) * sq);
        I2 = I0 - eta1;
    }
    if (c2 == 0.0) {
        double f = 1.0 - (c0 * I0 + c4 * I2) * inv_omega;
        return f < 0.0 ? 0.0 : (f > 1.0 ? 1.0 : f);
    }
    double I1;
    if (z <= 1e-10) {
        double m = 1.0 - p2;
        I1 = (m > 0.0) ? ((2.0 / 3.0) * (1.0 - m * sqrt(m))) : (2.0 / 3.0);
    } else if (fabs(z - (1.0 - p)) <= 1e-9 && p < 1.0) {
        double arg = fmax(-1.0, fmin(1.0, 1.0 - 2.0 * p));
        I1 = (2.0 / (3.0 * KVS_PI)) * acos(arg) -
             (4.0 / (9.0 * KVS_PI)) * (3.0 + 2.0 * p - 8.0 * p2) * sqrt(fmax(0.0, p * (1.0 - p)));
    } else {
        double a = (z - p) * (z - p), b = (z + p) * (z + p), q = p2 - z2;
        if (b < 1.0) {
            double oma = 1.0 - a, k2 = (b - a) / oma, kp2 = (1.0 - b) / oma;
            double K = kvs_carlson_rf(0.0, kp2, 1.0);
            double E = K - (k2 / 3.0) * kvs_carlson_rd(0.0, kp2, 1.0);
            double rj_t = (fabs(q) > 1e-15) ? ((q / oma) * kvs_carlson_rj(0.0, kp2, 1.0, 1.0 / oma)) : 0.0;
            I1 = (1.0 / 3.0) + (2.0 / (9.0 * KVS_PI * sqrt(oma))) *
                 ((1.0 - 5.0 * z2 + p2 + q * q) * K + oma * (z2 + 7.0 * p2 - 4.0) * E - rj_t);
        } else {
            double bma = b - a, k1sq = (1.0 - a) / bma, k1psq = (b - 1.0) / bma;
            double K1 = kvs_carlson_rf(0.0, k1psq, 1.0);
            double E1 = K1 - (k1sq / 3.0) * kvs_carlson_rd(0.0, k1psq, 1.0);
            double rj_t = (fabs(q) > 1e-15) ? ((q / bma) * kvs_carlson_rj(0.0, k1psq, 1.0, b / bma)) : 0.0;
            I1 = (1.0 / 3.0) + (1.0 / (9.0 * KVS_PI * sqrt(p * z))) *
                 (((1.0 - b) * (2.0 * b + a - 3.0) - 3.0 * q * (b - 2.0)) * K1 +
                  bma * (z2 + 7.0 * p2 - 4.0) * E1 - rj_t);
        }
    }
    double flx = 1.0 - (c0 * I0 + c2 * I1 + c4 * I2) * inv_omega;
    return flx < 0.0 ? 0.0 : (flx > 1.0 ? 1.0 : flx);
}

static void kvs_transit_run_10c(const kvs_state *s, int use_vforce,
                                float *flux_out, float *rv_out, float *chi2_out)
{
    const uint32_t nm = s->tr_p.n_models, nt = s->tr_p.n_times;
    const float *mod = (const float *)s->in0.contents;
    const float *times = (const float *)s->in1.contents;
    const float *obs_f = (const float *)s->in2.contents;
    const float *obs_s = (const float *)s->in3.contents;
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        float Mv[256], Ev[256], sEv[256], cEv[256], resv[256];
        for (uint32_t m = m0; m < m1; m++) {
            const float *mp = mod + (size_t)m * 12u;
            double t0 = mp[0], P = mp[1], rp = mp[2], ars = mp[3], inc = mp[4];
            double ecc = mp[5], om = mp[6], u1 = mp[7], u2 = mp[8];
            double krv = mp[9], grv = mp[10], f0 = mp[11];
            double c0 = 1.0 - u1 - u2, c2 = u1 + 2.0 * u2, c4 = -u2;
            double inv_om = 1.0 / (1.0 - u1 / 3.0 - u2 / 6.0);
            double cw = cos(om), sw = sin(om), ci = cos(inc), si = sin(inc), ci2 = ci * ci;
            double sq1me2 = sqrt(1.0 - ecc * ecc);
            double hnu = 0.5 * (0.5 * KVS_PI - om);
            double E_tr = 2.0 * atan2(sqrt(1.0 - ecc) * sin(hnu), sqrt(1.0 + ecc) * cos(hnu));
            double M_tr = E_tr - ecc * sin(E_tr);
            double n_mean = KVS_TWO_PI / P;
            float *fo = flux_out + (size_t)m * nt;
            float *ro = rv_out + (size_t)m * nt;
            double c2_acc = 0.0;

            if (use_vforce) {
                for (uint32_t j0 = 0u; j0 < nt; j0 += 256u) {
                    int bn = (int)((j0 + 256u <= nt) ? 256u : (nt - j0));
                    for (int k = 0; k < bn; k++) {
                        double M = M_tr + n_mean * ((double)times[j0 + (uint32_t)k] - t0);
                        M -= KVS_TWO_PI * nearbyint(M / KVS_TWO_PI);
                        Mv[k] = (float)M;
                        Ev[k] = (float)M;
                    }
                    if (ecc > 0.0) {
                        vvsincosf(sEv, cEv, Mv, &bn);
                        for (int k = 0; k < bn; k++) {
                            Ev[k] = Mv[k] + (float)ecc * sEv[k] +
                                    (float)(ecc * ecc) * sEv[k] * cEv[k];
                        }
                        for (int it = 0; it < 4; it++) {
                            vvsincosf(sEv, cEv, Ev, &bn);
                            for (int k = 0; k < bn; k++) {
                                float f = Ev[k] - (float)ecc * sEv[k] - Mv[k];
                                float fp = 1.0f - (float)ecc * cEv[k];
                                float fpp = (float)ecc * sEv[k];
                                Ev[k] -= f / (fp - 0.5f * f * fpp / fp);
                            }
                        }
                    }
                    vvsincosf(sEv, cEv, Ev, &bn);
                    for (int k = 0; k < bn; k++) {
                        uint32_t j = j0 + (uint32_t)k;
                        double omec = 1.0 - ecc * (double)cEv[k];
                        double cnu = ((double)cEv[k] - ecc) / omec;
                        double snu = (sq1me2 * (double)sEv[k]) / omec;
                        double c_nw = cnu * cw - snu * sw;
                        double s_nw = snu * cw + cnu * sw;
                        ro[j] = (float)(grv + krv * (c_nw + ecc * cw));
                        double r_orb = ars * omec;
                        double Zlos = r_orb * s_nw * si;
                        double flx = f0;
                        if (Zlos > 0.0) {
                            double z = r_orb * sqrt(c_nw * c_nw + s_nw * s_nw * ci2);
                            if (z < 1.0 + rp) flx = f0 * kvs_mandel_agol(z, rp, c0, c2, c4, inv_om);
                        }
                        fo[j] = (float)flx;
                        resv[k] = ((float)flx - obs_f[j]) / obs_s[j];
                    }
                    float chunk_ss = 0.0f;
                    vDSP_svesq(resv, 1, &chunk_ss, (vDSP_Length)bn);
                    c2_acc += (double)chunk_ss;
                }
            } else {
                for (uint32_t j = 0u; j < nt; j++) {
                    double M = M_tr + n_mean * ((double)times[j] - t0);
                    M -= KVS_TWO_PI * nearbyint(M / KVS_TWO_PI);
                    double E = M;
                    if (ecc > 0.0) {
                        E = M + ecc * sin(M) + 0.5 * ecc * ecc * sin(2.0 * M);
                        for (int it = 0; it < 4; it++) {
                            double sE = sin(E), cE = cos(E);
                            double f = E - ecc * sE - M, fp = 1.0 - ecc * cE, fpp = ecc * sE;
                            double d = -f / (fp - 0.5 * f * fpp / fp);
                            E += d;
                            if (fabs(d) <= 1e-12) break;
                        }
                    }
                    double cE = cos(E), sE = sin(E), omec = 1.0 - ecc * cE;
                    double cnu = (cE - ecc) / omec, snu = (sq1me2 * sE) / omec;
                    double c_nw = cnu * cw - snu * sw, s_nw = snu * cw + cnu * sw;
                    ro[j] = (float)(grv + krv * (c_nw + ecc * cw));
                    double r_orb = ars * omec, Zlos = r_orb * s_nw * si, flx = f0;
                    if (Zlos > 0.0) {
                        double z = r_orb * sqrt(c_nw * c_nw + s_nw * s_nw * ci2);
                        if (z < 1.0 + rp) flx = f0 * kvs_mandel_agol(z, rp, c0, c2, c4, inv_om);
                    }
                    fo[j] = (float)flx;
                    double r = (flx - (double)obs_f[j]) / (double)obs_s[j];
                    c2_acc += r * r;
                }
            }
            chi2_out[m] = (float)c2_acc;
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 3 Baselines: 3D Particle-Mesh (MPSGraph FFT, vDSP 10C, GCD 10C)
// ---------------------------------------------------------------------------

static const double k_kvs_gl8_x[8] = {
    -0.96028985649753623168, -0.79666647741362673959,
    -0.52553240991632898582, -0.18343464249564980494,
     0.18343464249564980494,  0.52553240991632898582,
     0.79666647741362673959,  0.96028985649753623168
};
static const double k_kvs_gl8_w[8] = {
     0.10122853629037625915,  0.22238103445337447054,
     0.31370664587788728734,  0.36268378337836198297,
     0.36268378337836198297,  0.31370664587788728734,
     0.22238103445337447054,  0.10122853629037625915
};

static double kvs_pm_h(double a, double om, double ode, double h0)
{
    double ok = 1.0 - om - ode;
    double e2 = (om / (a * a * a)) + (ok / (a * a)) + ode;
    return h0 * sqrt(e2 > 1e-30 ? e2 : 1e-30);
}

static void kvs_pm_build_schedule(const bm_cosmo_pm3d_params *p,
                                  float *kick, float *drift)
{
    const uint32_t ns = p->n_steps;
    const double a0 = p->a_start, a1 = p->a_end, da = (a1 - a0) / (double)ns;
    const double om = p->omega_m, ode = p->omega_de, h0 = p->h0;
    for (uint32_t s = 0u; s < ns; s++) {
        double as = a0 + (double)s * da, an = (s + 1u == ns) ? a1 : (a0 + (double)(s + 1u) * da);
        double mid = 0.5 * (as + an), half = 0.5 * (an - as), acc = 0.0;
        for (int q = 0; q < 8; q++) {
            double a = mid + half * k_kvs_gl8_x[q];
            acc += k_kvs_gl8_w[q] / (a * a * a * kvs_pm_h(a, om, ode, h0));
        }
        drift[s] = (float)(half * acc);
    }
    for (uint32_t s = 0u; s <= ns; s++) {
        double t0 = (s == 0u) ? a0 : (a0 + ((double)s - 0.5) * da);
        double t1 = (s == ns) ? a1 : (a0 + ((double)s + 0.5) * da);
        double mid = 0.5 * (t0 + t1), half = 0.5 * (t1 - t0), acc = 0.0;
        for (int q = 0; q < 8; q++) {
            double a = mid + half * k_kvs_gl8_x[q];
            acc += k_kvs_gl8_w[q] / (a * a * kvs_pm_h(a, om, ode, h0));
        }
        kick[s] = (float)(1.5 * om * h0 * h0 * half * acc);
    }
}

static inline float kvs_wrap_box(float x, float L)
{
    float s = x - L * floorf(x / L);
    if (s < 0.0f) s += L;
    if (s >= L) s = 0.0f;
    return s;
}

static void kvs_fft1d_c2c(float *re, float *im, uint32_t n, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        while ((j & bit) != 0u) { j ^= bit; bit >>= 1u; }
        j ^= bit;
        if (i < j) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sgn * KVS_TWO_PI / (double)len;
        float wr_s = (float)cos(ang), wi_s = (float)sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t k = 0u; k < half; k++) {
                uint32_t u = i + k, v = u + half;
                float vr = re[v] * wr - im[v] * wi, vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr; im[v] = im[u] - vi;
                re[u] += vr; im[u] += vi;
                float nwr = wr * wr_s - wi * wi_s;
                wi = wr * wi_s + wi * wr_s;
                wr = nwr;
            }
        }
    }
}

static void kvs_pm_cic_deposit(const float *pm, uint32_t np, uint32_t n,
                               float inv_dx, float inv_cv, float *rho)
{
    const size_t n3 = (size_t)n * n * n, pl = (size_t)n * n;
    const uint32_t mask = n - 1u;
    memset(rho, 0, n3 * sizeof(float));
    for (uint32_t i = 0u; i < np; i++) {
        float gx = pm[4u * i + 0u] * inv_dx;
        float gy = pm[4u * i + 1u] * inv_dx;
        float gz = pm[4u * i + 2u] * inv_dx;
        float m = pm[4u * i + 3u] * inv_cv;
        int ix0 = (int)floorf(gx), iy0 = (int)floorf(gy), iz0 = (int)floorf(gz);
        float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
        float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
        uint32_t x0 = (uint32_t)ix0 & mask, x1 = (x0 + 1u) & mask;
        uint32_t y0 = (uint32_t)iy0 & mask, y1 = (y0 + 1u) & mask;
        uint32_t z0 = (uint32_t)iz0 & mask, z1 = (z0 + 1u) & mask;
        size_t z0p = (size_t)z0 * pl, z1p = (size_t)z1 * pl;
        size_t y0n = (size_t)y0 * n, y1n = (size_t)y1 * n;
        rho[z0p + y0n + x0] += m * wx0 * wy0 * wz0;
        rho[z0p + y0n + x1] += m * fx * wy0 * wz0;
        rho[z0p + y1n + x0] += m * wx0 * fy * wz0;
        rho[z0p + y1n + x1] += m * fx * fy * wz0;
        rho[z1p + y0n + x0] += m * wx0 * wy0 * fz;
        rho[z1p + y0n + x1] += m * fx * wy0 * fz;
        rho[z1p + y1n + x0] += m * wx0 * fy * fz;
        rho[z1p + y1n + x1] += m * fx * fy * fz;
    }
}

static void kvs_pm_push_10c(float *pm, float *vel, const float *f4,
                            uint32_t np, uint32_t n, float L, float inv_dx,
                            float kw, float dw, int do_drift)
{
    const uint32_t nthr = KVS_CPU_THREADS, mask = n - 1u;
    const size_t pl = (size_t)n * n;
    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t lo = (uint32_t)(((uint64_t)np * tid) / nthr);
        uint32_t hi = (uint32_t)(((uint64_t)np * (tid + 1u)) / nthr);
        for (uint32_t i = lo; i < hi; i++) {
            float px = pm[4u * i + 0u], py = pm[4u * i + 1u], pz = pm[4u * i + 2u];
            float gx = px * inv_dx, gy = py * inv_dx, gz = pz * inv_dx;
            int ix0 = (int)floorf(gx), iy0 = (int)floorf(gy), iz0 = (int)floorf(gz);
            float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
            float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
            uint32_t x0 = (uint32_t)ix0 & mask, x1 = (x0 + 1u) & mask;
            uint32_t y0 = (uint32_t)iy0 & mask, y1 = (y0 + 1u) & mask;
            uint32_t z0 = (uint32_t)iz0 & mask, z1 = (z0 + 1u) & mask;
            size_t idx[8] = {
                (size_t)z0 * pl + y0 * n + x0, (size_t)z0 * pl + y0 * n + x1,
                (size_t)z0 * pl + y1 * n + x0, (size_t)z0 * pl + y1 * n + x1,
                (size_t)z1 * pl + y0 * n + x0, (size_t)z1 * pl + y0 * n + x1,
                (size_t)z1 * pl + y1 * n + x0, (size_t)z1 * pl + y1 * n + x1,
            };
            float w[8] = {
                wx0 * wy0 * wz0, fx * wy0 * wz0, wx0 * fy * wz0, fx * fy * wz0,
                wx0 * wy0 * fz,  fx * wy0 * fz,  wx0 * fy * fz,  fx * fy * fz,
            };
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            for (int c = 0; c < 8; c++) {
                const float *fc = f4 + idx[c] * 4u;
                ax += w[c] * fc[0]; ay += w[c] * fc[1]; az += w[c] * fc[2];
            }
            float vx = vel[3u * i + 0u] + kw * ax;
            float vy = vel[3u * i + 1u] + kw * ay;
            float vz = vel[3u * i + 2u] + kw * az;
            vel[3u * i + 0u] = vx; vel[3u * i + 1u] = vy; vel[3u * i + 2u] = vz;
            if (do_drift) {
                pm[4u * i + 0u] = kvs_wrap_box(px + dw * vx, L);
                pm[4u * i + 1u] = kvs_wrap_box(py + dw * vy, L);
                pm[4u * i + 2u] = kvs_wrap_box(pz + dw * vz, L);
            }
        }
    });
}

static void kvs_pm_grad_10c(const float *phi, float *f4, uint32_t n,
                            uint32_t fd_order, float inv_dx)
{
    const uint32_t mask = n - 1u;
    const size_t pl = (size_t)n * n;
    dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t z) {
        size_t zb = z * pl;
        for (uint32_t y = 0u; y < n; y++) {
            size_t yb = zb + (size_t)y * n;
            uint32_t ym2 = (y - 2u) & mask, ym1 = (y - 1u) & mask;
            uint32_t yp1 = (y + 1u) & mask, yp2 = (y + 2u) & mask;
            uint32_t zm2 = ((uint32_t)z - 2u) & mask, zm1 = ((uint32_t)z - 1u) & mask;
            uint32_t zp1 = ((uint32_t)z + 1u) & mask, zp2 = ((uint32_t)z + 2u) & mask;
            if (fd_order == 2u) {
                float c1 = -0.5f * inv_dx;
                for (uint32_t x = 0u; x < n; x++) {
                    uint32_t xm = (x - 1u) & mask, xp = (x + 1u) & mask;
                    float *o = f4 + (yb + x) * 4u;
                    o[0] = c1 * (phi[yb + xp] - phi[yb + xm]);
                    o[1] = c1 * (phi[zb + (size_t)yp1 * n + x] - phi[zb + (size_t)ym1 * n + x]);
                    o[2] = c1 * (phi[(size_t)zp1 * pl + (size_t)y * n + x] - phi[(size_t)zm1 * pl + (size_t)y * n + x]);
                    o[3] = 0.0f;
                }
            } else {
                float c1 = -(1.0f / 12.0f) * inv_dx;
                for (uint32_t x = 0u; x < n; x++) {
                    uint32_t xm2 = (x - 2u) & mask, xm1 = (x - 1u) & mask;
                    uint32_t xp1 = (x + 1u) & mask, xp2 = (x + 2u) & mask;
                    float *o = f4 + (yb + x) * 4u;
                    o[0] = c1 * (-phi[yb + xp2] + 8.0f * phi[yb + xp1] - 8.0f * phi[yb + xm1] + phi[yb + xm2]);
                    o[1] = c1 * (-phi[zb + (size_t)yp2 * n + x] + 8.0f * phi[zb + (size_t)yp1 * n + x] -
                                  8.0f * phi[zb + (size_t)ym1 * n + x] + phi[zb + (size_t)ym2 * n + x]);
                    o[2] = c1 * (-phi[(size_t)zp2 * pl + (size_t)y * n + x] + 8.0f * phi[(size_t)zp1 * pl + (size_t)y * n + x] -
                                  8.0f * phi[(size_t)zm1 * pl + (size_t)y * n + x] + phi[(size_t)zm2 * pl + (size_t)y * n + x]);
                    o[3] = 0.0f;
                }
            }
        }
    });
}

static void kvs_pm_cpu_run_10c(const kvs_state *s, int use_vdsp,
                               float *pm_out, float *vel_out)
{
    const uint32_t n = s->pm_p.grid_n, nh = (n >> 1u) + 1u;
    const uint32_t np = s->pm_p.n_particles, ns = s->pm_p.n_steps;
    const size_t n3 = (size_t)n * n * n;
    const float L = s->pm_p.box_size;
    const double dx = (double)L / (double)n;
    const float inv_dx = (float)(1.0 / dx);
    const float inv_cv = (float)(1.0 / (dx * dx * dx));
    const float *pm_in = (const float *)s->in0.contents;
    const float *v_in = (const float *)s->in1.contents;

    double mt = 0.0;
    for (uint32_t i = 0u; i < np; i++) {
        pm_out[4u * i + 0u] = kvs_wrap_box(pm_in[4u * i + 0u], L);
        pm_out[4u * i + 1u] = kvs_wrap_box(pm_in[4u * i + 1u], L);
        pm_out[4u * i + 2u] = kvs_wrap_box(pm_in[4u * i + 2u], L);
        pm_out[4u * i + 3u] = pm_in[4u * i + 3u];
        mt += (double)pm_in[4u * i + 3u];
    }
    memcpy(vel_out, v_in, (size_t)np * 3u * sizeof(float));
    const float inv_rho_bar = (float)((double)L * L * L / mt);
    const float inv_n3 = 1.0f / (float)n3;
    float *rho = s->pm_rho, *cre = s->pm_cre, *cim = s->pm_cim, *f4 = s->pm_f4;
    const float *k1d = s->pm_k1d;
    const vDSP_Length l2n = s->log2n;
    const FFTSetup f_yz = s->vdsp_fft_yz;

    for (uint32_t step = 0u; step <= ns; step++) {
        kvs_pm_cic_deposit(pm_out, np, n, inv_dx, inv_cv, rho);
        // 3D FFT Poisson solve (vDSP_fft_zip or standalone C radix-2)
        dispatch_apply(n * n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t row) {
            float re[128], im[128];
            const float *src = rho + row * n;
            for (uint32_t x = 0u; x < n; x++) { re[x] = src[x] * inv_rho_bar - 1.0f; im[x] = 0.0f; }
            if (use_vdsp) {
                DSPSplitComplex sc = {re, im};
                vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Forward);
            } else {
                kvs_fft1d_c2c(re, im, n, 0);
            }
            memcpy(cre + row * nh, re, nh * sizeof(float));
            memcpy(cim + row * nh, im, nh * sizeof(float));
        });
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t z) {
            float re[128], im[128];
            size_t zoff = z * n * nh;
            for (uint32_t kx = 0u; kx < nh; kx++) {
                for (uint32_t y = 0u; y < n; y++) {
                    re[y] = cre[zoff + (size_t)y * nh + kx];
                    im[y] = cim[zoff + (size_t)y * nh + kx];
                }
                if (use_vdsp) {
                    DSPSplitComplex sc = {re, im};
                    vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Forward);
                } else {
                    kvs_fft1d_c2c(re, im, n, 0);
                }
                for (uint32_t y = 0u; y < n; y++) {
                    cre[zoff + (size_t)y * nh + kx] = re[y];
                    cim[zoff + (size_t)y * nh + kx] = im[y];
                }
            }
        });
        dispatch_apply(n * nh, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t pen) {
            float re[128], im[128];
            uint32_t ky = (uint32_t)(pen / nh), kx = (uint32_t)(pen - (size_t)ky * nh);
            size_t pl = (size_t)n * nh;
            for (uint32_t z = 0u; z < n; z++) {
                re[z] = cre[z * pl + pen]; im[z] = cim[z * pl + pen];
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {re, im};
                vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Forward);
            } else {
                kvs_fft1d_c2c(re, im, n, 0);
            }
            float kxy = k1d[kx] + k1d[ky];
            for (uint32_t kz = 0u; kz < n; kz++) {
                float g = (kx == 0u && ky == 0u && kz == 0u) ? 0.0f : (-1.0f / (kxy + k1d[kz]));
                re[kz] *= g; im[kz] *= g;
            }
            if (use_vdsp) {
                DSPSplitComplex sc = {re, im};
                vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Inverse);
            } else {
                kvs_fft1d_c2c(re, im, n, 1);
            }
            for (uint32_t z = 0u; z < n; z++) {
                cre[z * pl + pen] = re[z]; cim[z * pl + pen] = im[z];
            }
        });
        dispatch_apply(n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t z) {
            float re[128], im[128];
            size_t zoff = z * n * nh;
            for (uint32_t kx = 0u; kx < nh; kx++) {
                for (uint32_t y = 0u; y < n; y++) {
                    re[y] = cre[zoff + (size_t)y * nh + kx];
                    im[y] = cim[zoff + (size_t)y * nh + kx];
                }
                if (use_vdsp) {
                    DSPSplitComplex sc = {re, im};
                    vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Inverse);
                } else {
                    kvs_fft1d_c2c(re, im, n, 1);
                }
                for (uint32_t y = 0u; y < n; y++) {
                    cre[zoff + (size_t)y * nh + kx] = re[y];
                    cim[zoff + (size_t)y * nh + kx] = im[y];
                }
            }
        });
        dispatch_apply(n * n, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t row) {
            float re[128], im[128];
            for (uint32_t k = 0u; k < nh; k++) { re[k] = cre[row * nh + k]; im[k] = cim[row * nh + k]; }
            for (uint32_t k = 1u; k < n - nh + 1u; k++) { re[n - k] = re[k]; im[n - k] = -im[k]; }
            if (use_vdsp) {
                DSPSplitComplex sc = {re, im};
                vDSP_fft_zip(f_yz, &sc, 1, l2n, kFFTDirection_Inverse);
            } else {
                kvs_fft1d_c2c(re, im, n, 1);
            }
            float *dst = rho + row * n;
            for (uint32_t x = 0u; x < n; x++) dst[x] = re[x] * inv_n3;
        });

        kvs_pm_grad_10c(rho, f4, n, s->pm_p.fd_order, inv_dx);
        kvs_pm_push_10c(pm_out, vel_out, f4, np, n, L, inv_dx,
                        s->pm_kick[step], (step < ns) ? s->pm_drift[step] : 0.0f,
                        step < ns);
    }
}

static MPSGraphTensor *kvs_roll_axis(MPSGraph *g, MPSGraphTensor *t,
                                     NSInteger dim, NSInteger n, NSInteger shift)
{
    NSInteger s = ((shift % n) + n) % n;
    if (s == 0) return t;
    MPSGraphTensor *a = [g sliceTensor:t dimension:dim start:n - s length:s name:nil];
    MPSGraphTensor *b = [g sliceTensor:t dimension:dim start:0 length:n - s name:nil];
    return [g concatTensors:@[a, b] dimension:dim name:nil];
}

static int kvs_build_mps_pm3d(kvs_state *s)
{
    const uint32_t n = s->pm_p.grid_n, nh = (n >> 1u) + 1u;
    const size_t spec_n = (size_t)n * n * nh;
    NSArray<NSNumber *> *sh_r = @[@(n), @(n), @(n)];
    NSArray<NSNumber *> *sh_g = @[@(n), @(n), @(nh)];
    NSArray<NSNumber *> *sh_f = @[@(n), @(n), @(n), @4];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *delta = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"delta"];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    fd_f.roundToOddHermitean = NO;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;
    fd_i.roundToOddHermitean = NO;

    NSArray<NSNumber *> *axes = @[@0, @1, @2];
    MPSGraphTensor *F = [g realToHermiteanFFTWithTensor:delta axes:axes descriptor:fd_f name:nil];
    NSData *gd = [NSData dataWithBytes:s->pm_green length:spec_n * sizeof(float)];
    MPSGraphTensor *G = [g constantWithData:gd shape:sh_g dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Fr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:F name:nil] secondaryTensor:G name:nil];
    MPSGraphTensor *Fi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:F name:nil] secondaryTensor:G name:nil];
    MPSGraphTensor *Hc = [g complexTensorWithRealTensor:Fr imaginaryTensor:Fi name:nil];
    MPSGraphTensor *phi = [g HermiteanToRealFFTWithTensor:Hc axes:axes descriptor:fd_i name:nil];

    // 4th-order periodic central FD force -grad(phi)
    double dx = (double)s->pm_p.box_size / (double)n;
    double c1 = -(1.0 / 12.0) / dx;
    MPSGraphTensor *tc = [g constantWithScalar:c1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t8 = [g constantWithScalar:8.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zeros = [g constantWithScalar:0.0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensor *grads[3];
    for (int ax = 0; ax < 3; ax++) {
        NSInteger dim = 2 - ax; // x=dim2, y=dim1, z=dim0
        MPSGraphTensor *p1 = kvs_roll_axis(g, phi, dim, n, -1);
        MPSGraphTensor *m1 = kvs_roll_axis(g, phi, dim, n,  1);
        MPSGraphTensor *p2 = kvs_roll_axis(g, phi, dim, n, -2);
        MPSGraphTensor *m2 = kvs_roll_axis(g, phi, dim, n,  2);
        MPSGraphTensor *d1 = [g multiplicationWithPrimaryTensor:t8
                                                secondaryTensor:[g subtractionWithPrimaryTensor:p1 secondaryTensor:m1 name:nil] name:nil];
        MPSGraphTensor *d2 = [g subtractionWithPrimaryTensor:m2 secondaryTensor:p2 name:nil];
        grads[ax] = [g multiplicationWithPrimaryTensor:tc
                                       secondaryTensor:[g additionWithPrimaryTensor:d1 secondaryTensor:d2 name:nil] name:nil];
    }
    MPSGraphTensor *f4 = [g stackTensors:@[grads[0], grads[1], grads[2], zeros] axis:3 name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh_r dataType:MPSDataTypeFloat32];
    if (!kvs_bundle_compile(&s->mb, g, @[delta], @[st], @[f4])) return 0;
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_rho shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_f4 shape:sh_f dataType:MPSDataTypeFloat32];
    kvs_args_bind(&s->ma, &s->mb, @[td_in], @[td_out]);
    return 1;
}

static bm_status kvs_pm_mps_run(const kvs_state *s, kvs_cand cand,
                                float *pm_out, float *vel_out)
{
    const uint32_t n = s->pm_p.grid_n, np = s->pm_p.n_particles, ns = s->pm_p.n_steps;
    const size_t n3 = (size_t)n * n * n;
    const float L = s->pm_p.box_size;
    const double dx = (double)L / (double)n;
    const float inv_dx = (float)(1.0 / dx);
    const float inv_cv = (float)(1.0 / (dx * dx * dx));
    const float *pm_in = (const float *)s->in0.contents;
    const float *v_in = (const float *)s->in1.contents;

    double mt = 0.0;
    for (uint32_t i = 0u; i < np; i++) {
        pm_out[4u * i + 0u] = kvs_wrap_box(pm_in[4u * i + 0u], L);
        pm_out[4u * i + 1u] = kvs_wrap_box(pm_in[4u * i + 1u], L);
        pm_out[4u * i + 2u] = kvs_wrap_box(pm_in[4u * i + 2u], L);
        pm_out[4u * i + 3u] = pm_in[4u * i + 3u];
        mt += (double)pm_in[4u * i + 3u];
    }
    memcpy(vel_out, v_in, (size_t)np * 3u * sizeof(float));
    const float inv_rho_bar = (float)((double)L * L * L / mt);
    float *rho_buf = (float *)s->mps_rho.contents;
    const float *f4_buf = (const float *)s->mps_f4.contents;

    for (uint32_t step = 0u; step <= ns; step++) {
        kvs_pm_cic_deposit(pm_out, np, n, inv_dx, inv_cv, rho_buf);
        float neg1 = -1.0f;
        vDSP_vsmsa(rho_buf, 1, &inv_rho_bar, &neg1, rho_buf, 1, n3);
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_kvs_q];
        kvs_bundle_encode(mcb, &s->mb, &s->ma, cand);
        bm_status st = kvs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;
        kvs_pm_push_10c(pm_out, vel_out, f4_buf, np, n, L, inv_dx,
                        s->pm_kick[step], (step < ns) ? s->pm_drift[step] : 0.0f,
                        step < ns);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4 Baselines: Gravitational Lensing (MPSGraph, vForce 10C, GCD 10C)
// ---------------------------------------------------------------------------

static inline void kvs_nfw_d(double x, double ks, double *g_x2, double *kap)
{
    if (x < 1e-3) {
        double l2x = log(2.0 / fmax(x, 1e-30));
        double x2 = x * x;
        double g = 0.5 * (l2x - 0.5) + x2 * (0.375 * l2x - 7.0 / 32.0);
        *g_x2 = g;
        *kap = 2.0 * ks * (l2x + x2 * g - 1.0) / (1.0 - x2);
        return;
    }
    double t = x - 1.0;
    if (fabs(t) < 1e-3) {
        double F = 1.0 + t * (-2.0 / 3.0 + t * (7.0 / 15.0 + t * (-12.0 / 35.0 + t * (83.0 / 315.0))));
        double fk = (1.0 / 3.0) + t * (-0.4 + t * (13.0 / 35.0 - t * (22.0 / 63.0)));
        *g_x2 = (log(0.5 * x) + F) / (x * x);
        *kap = 2.0 * ks * fk;
        return;
    }
    double F = (x < 1.0) ? (log((1.0 + sqrt(1.0 - x * x)) / x) / sqrt(1.0 - x * x))
                         : (acos(1.0 / x) / sqrt(x * x - 1.0));
    *g_x2 = (log(0.5 * x) + F) / (x * x);
    *kap = 2.0 * ks * (1.0 - F) / (x * x - 1.0);
}

static void kvs_lensing_cpu_10c(const kvs_state *s, int use_vforce,
                                float *alpha_out, float *lens_out, float *det_out)
{
    const uint32_t np = s->ln_p.n_pixels, nl = s->ln_p.n_lenses;
    const float *th = (const float *)s->in0.contents;
    const float *ln = (const float *)s->in1.contents;
    const double gext1 = s->ln_p.gamma_ext1, gext2 = s->ln_p.gamma_ext2;
    const double kext = s->ln_p.kappa_ext, eps = s->ln_p.eps_reg;
    const double mfl = eps > 1e-12 ? eps : 1e-12;
    const uint32_t nthr = KVS_CPU_THREADS;

    double cph[BM_COSMO_MAX_LENSES], sph[BM_COSMO_MAX_LENSES];
    double c2p[BM_COSMO_MAX_LENSES], s2p[BM_COSMO_MAX_LENSES];
    double qp[BM_COSMO_MAX_LENSES], bsie[BM_COSMO_MAX_LENSES];
    for (uint32_t l = 0u; l < nl; l++) {
        double phi = ln[l * 8u + 5u], sc = ln[l * 8u + 4u];
        cph[l] = cos(phi); sph[l] = sin(phi);
        c2p[l] = cos(2.0 * phi); s2p[l] = sin(2.0 * phi);
        qp[l] = sqrt(fmax(0.0, 1.0 - sc * sc));
        bsie[l] = ln[l * 8u + 3u] * sqrt(fmax(0.0, sc));
    }
    const double *cph_p = cph, *sph_p = sph, *c2p_p = c2p, *s2p_p = s2p, *qp_p = qp, *bsie_p = bsie;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t p0 = (uint32_t)(((uint64_t)np * tid) / nthr);
        uint32_t p1 = (uint32_t)(((uint64_t)np * (tid + 1u)) / nthr);
        if (use_vforce) {
            enum { BK = 256 };
            float a1[BK], a2[BK], kap[BK], g1[BK], g2[BK];
            float t1[BK], t2[BK], v1[BK], v2[BK], v3[BK], v4[BK];
            for (uint32_t pb = p0; pb < p1; pb += BK) {
                int bn = (int)((pb + BK <= p1) ? BK : (p1 - pb));
                for (int i = 0; i < bn; i++) {
                    t1[i] = th[2u * (pb + (uint32_t)i) + 0u];
                    t2[i] = th[2u * (pb + (uint32_t)i) + 1u];
                    a1[i] = (float)kext * t1[i] + (float)gext1 * t1[i] + (float)gext2 * t2[i];
                    a2[i] = (float)kext * t2[i] + (float)gext2 * t1[i] - (float)gext1 * t2[i];
                    kap[i] = (float)kext; g1[i] = (float)gext1; g2[i] = (float)gext2;
                }
                for (uint32_t l = 0u; l < nl; l++) {
                    uint32_t tp = (uint32_t)ln[l * 8u + 0u];
                    float x0 = ln[l * 8u + 1u], y0 = ln[l * 8u + 2u];
                    float str = ln[l * 8u + 3u], sc = ln[l * 8u + 4u], cr = ln[l * 8u + 6u];
                    if (tp == 0u) {
                        float te2 = str * str, rc2 = sc * sc + (float)eps;
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            float R2 = dx * dx + dy * dy + rc2;
                            float fac = te2 / R2, f2 = fac / R2;
                            a1[i] += fac * dx; a2[i] += fac * dy;
                            kap[i] += f2 * rc2;
                            g1[i] -= f2 * (dx * dx - dy * dy);
                            g2[i] -= f2 * (2.0f * dx * dy);
                        }
                    } else if (tp == 1u) {
                        float cp = (float)cph_p[l], sp = (float)sph_p[l];
                        float c2 = (float)c2p_p[l], s2 = (float)s2p_p[l];
                        float q2 = sc * sc, b = (float)bsie_p[l], qpf = (float)qp_p[l];
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            float x = dx * cp + dy * sp, y = -dx * sp + dy * cp;
                            v1[i] = q2 * (x * x + cr * cr) + y * y + (float)eps;
                        }
                        vvsqrtf(v2, v1, &bn); // psi
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            float x = dx * cp + dy * sp, y = -dx * sp + dy * cp;
                            float psi = v2[i];
                            v1[i] = qpf * (x / (psi + cr));
                            float qv = qpf * (y / (psi + q2 * cr));
                            if (qv > 0.999999f) qv = 0.999999f;
                            if (qv < -0.999999f) qv = -0.999999f;
                            v3[i] = (1.0f + qv) / (1.0f - qv);
                        }
                        vvatanf(v4, v1, &bn);
                        vvlogf(v1, v3, &bn);
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            float x = dx * cp + dy * sp, y = -dx * sp + dy * cp;
                            float psi = v2[i];
                            float D = x * x + y * y + 2.0f * cr * psi + (1.0f + q2) * cr * cr + (float)eps;
                            float axp = (b / qpf) * v4[i], ayp = (0.5f * b / qpf) * v1[i];
                            float bpd = b / (psi * D);
                            float dxx = bpd * (y * y + q2 * cr * cr + cr * psi);
                            float dyy = bpd * (x * x + cr * cr + cr * psi);
                            float g1p = 0.5f * (dxx - dyy), g2p = -bpd * (x * y);
                            a1[i] += axp * cp - ayp * sp;
                            a2[i] += axp * sp + ayp * cp;
                            kap[i] += (0.5f * b) / psi;
                            g1[i] += g1p * c2 - g2p * s2;
                            g2[i] += g1p * s2 + g2p * c2;
                        }
                    } else {
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            v1[i] = dx * dx + dy * dy + (float)eps;
                        }
                        vvsqrtf(v2, v1, &bn);
                        for (int i = 0; i < bn; i++) {
                            float dx = t1[i] - x0, dy = t2[i] - y0;
                            double g_x2, kl;
                            kvs_nfw_d((double)v2[i] / (double)sc, (double)str, &g_x2, &kl);
                            float kbar = (float)(4.0 * (double)str * g_x2);
                            a1[i] += kbar * dx; a2[i] += kbar * dy;
                            kap[i] += (float)kl;
                            float gt = (kbar - (float)kl) / v1[i];
                            g1[i] -= gt * (dx * dx - dy * dy);
                            g2[i] -= gt * (2.0f * dx * dy);
                        }
                    }
                }
                for (int i = 0; i < bn; i++) {
                    uint32_t px = pb + (uint32_t)i;
                    float omk = 1.0f - kap[i];
                    float da = omk * omk - (g1[i] * g1[i] + g2[i] * g2[i]);
                    float ds = fabsf(da) >= (float)mfl ? da : (da < 0.0f ? -(float)mfl : (float)mfl);
                    alpha_out[2u * px + 0u] = a1[i];
                    alpha_out[2u * px + 1u] = a2[i];
                    lens_out[4u * px + 0u] = kap[i];
                    lens_out[4u * px + 1u] = g1[i];
                    lens_out[4u * px + 2u] = g2[i];
                    lens_out[4u * px + 3u] = 1.0f / ds;
                    det_out[px] = da;
                }
            }
        } else {
            for (uint32_t px = p0; px < p1; px++) {
                double t1 = th[2u * px], t2 = th[2u * px + 1u];
                double a1 = kext * t1 + gext1 * t1 + gext2 * t2;
                double a2 = kext * t2 + gext2 * t1 - gext1 * t2;
                double kap = kext, g1 = gext1, g2 = gext2;
                for (uint32_t l = 0u; l < nl; l++) {
                    uint32_t tp = (uint32_t)ln[l * 8u + 0u];
                    double dx = t1 - ln[l * 8u + 1u], dy = t2 - ln[l * 8u + 2u];
                    double str = ln[l * 8u + 3u], sc = ln[l * 8u + 4u], cr = ln[l * 8u + 6u];
                    if (tp == 0u) {
                        double R2 = dx * dx + dy * dy + sc * sc + eps;
                        double fac = (str * str) / R2, f2 = fac / R2;
                        a1 += fac * dx; a2 += fac * dy;
                        kap += f2 * (sc * sc + eps);
                        g1 -= f2 * (dx * dx - dy * dy);
                        g2 -= f2 * (2.0 * dx * dy);
                    } else if (tp == 1u) {
                        double cp = cph_p[l], sp = sph_p[l];
                        double x = dx * cp + dy * sp, y = -dx * sp + dy * cp;
                        double q2 = sc * sc, b = bsie_p[l], qpf = qp_p[l];
                        double psi = sqrt(q2 * (x * x + cr * cr) + y * y + eps);
                        double D = x * x + y * y + 2.0 * cr * psi + (1.0 + q2) * cr * cr + eps;
                        double u = x / (psi + cr), v = y / (psi + q2 * cr);
                        double axp, ayp;
                        if (1.0 - q2 < 1e-4) {
                            double omq = 1.0 - q2;
                            axp = b * u * (1.0 - omq * u * u / 3.0);
                            ayp = b * v * (1.0 + omq * v * v / 3.0);
                        } else {
                            axp = (b / qpf) * atan(qpf * u);
                            double qv = fmax(-0.999999999, fmin(0.999999999, qpf * v));
                            ayp = (b / qpf) * (0.5 * log((1.0 + qv) / (1.0 - qv)));
                        }
                        double bpd = b / (psi * D);
                        double dxx = bpd * (y * y + q2 * cr * cr + cr * psi);
                        double dyy = bpd * (x * x + cr * cr + cr * psi);
                        double g1p = 0.5 * (dxx - dyy), g2p = -bpd * (x * y);
                        a1 += axp * cp - ayp * sp; a2 += axp * sp + ayp * cp;
                        kap += 0.5 * b / psi;
                        g1 += g1p * c2p_p[l] - g2p * s2p_p[l];
                        g2 += g1p * s2p_p[l] + g2p * c2p_p[l];
                    } else {
                        double r2 = dx * dx + dy * dy + eps;
                        double g_x2, kl;
                        kvs_nfw_d(sqrt(r2) / sc, str, &g_x2, &kl);
                        double kbar = 4.0 * str * g_x2;
                        a1 += kbar * dx; a2 += kbar * dy;
                        kap += kl;
                        double gt = (kbar - kl) / r2;
                        g1 -= gt * (dx * dx - dy * dy);
                        g2 -= gt * (2.0 * dx * dy);
                    }
                }
                double omk = 1.0 - kap;
                double da = omk * omk - (g1 * g1 + g2 * g2);
                double ds = fabs(da) >= mfl ? da : (da < 0.0 ? -mfl : mfl);
                alpha_out[2u * px + 0u] = (float)a1; alpha_out[2u * px + 1u] = (float)a2;
                lens_out[4u * px + 0u] = (float)kap; lens_out[4u * px + 1u] = (float)g1;
                lens_out[4u * px + 2u] = (float)g2; lens_out[4u * px + 3u] = (float)(1.0 / ds);
                det_out[px] = (float)da;
            }
        }
    });
}

static int kvs_build_mps_lensing(kvs_state *s)
{
    const uint32_t np = s->ln_p.n_pixels, nl = s->ln_p.n_lenses;
    const float *ln = (const float *)s->in1.contents;
    NSArray<NSNumber *> *sh_th = @[@(np), @2];
    NSArray<NSNumber *> *sh_lo = @[@(np), @4];
    NSArray<NSNumber *> *sh_da = @[@(np)];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *th = [g placeholderWithShape:sh_th dataType:MPSDataTypeFloat32 name:@"th"];
    MPSGraphTensor *t1 = [g squeezeTensor:[g sliceTensor:th dimension:1 start:0 length:1 name:nil] axis:1 name:nil];
    MPSGraphTensor *t2 = [g squeezeTensor:[g sliceTensor:th dimension:1 start:1 length:1 name:nil] axis:1 name:nil];

    MPSGraphTensor *t_ke = [g constantWithScalar:s->ln_p.kappa_ext dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_g1 = [g constantWithScalar:s->ln_p.gamma_ext1 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_g2 = [g constantWithScalar:s->ln_p.gamma_ext2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_ep = [g constantWithScalar:s->ln_p.eps_reg dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_1  = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_2  = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_h  = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *a1 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:t_ke secondaryTensor:t_g1 name:nil] secondaryTensor:t1 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:t_g2 secondaryTensor:t2 name:nil] name:nil];
    MPSGraphTensor *a2 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_ke secondaryTensor:t_g1 name:nil] secondaryTensor:t2 name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:t_g2 secondaryTensor:t1 name:nil] name:nil];
    MPSGraphTensor *kap = [g constantWithScalar:s->ln_p.kappa_ext shape:sh_da dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g1  = [g constantWithScalar:s->ln_p.gamma_ext1 shape:sh_da dataType:MPSDataTypeFloat32];
    MPSGraphTensor *g2  = [g constantWithScalar:s->ln_p.gamma_ext2 shape:sh_da dataType:MPSDataTypeFloat32];

    for (uint32_t l = 0u; l < nl; l++) {
        uint32_t tp = (uint32_t)ln[l * 8u + 0u];
        double x0 = ln[l * 8u + 1u], y0 = ln[l * 8u + 2u];
        double str = ln[l * 8u + 3u], sc = ln[l * 8u + 4u], phi = ln[l * 8u + 5u], cr = ln[l * 8u + 6u];
        MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:t1 secondaryTensor:[g constantWithScalar:x0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:t2 secondaryTensor:[g constantWithScalar:y0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *dx2 = [g squareWithTensor:dx name:nil];
        MPSGraphTensor *dy2 = [g squareWithTensor:dy name:nil];
        if (tp == 0u) {
            MPSGraphTensor *rc2 = [g constantWithScalar:(sc * sc + s->ln_p.eps_reg) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *R2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dx2 secondaryTensor:dy2 name:nil] secondaryTensor:rc2 name:nil];
            MPSGraphTensor *fac = [g divisionWithPrimaryTensor:[g constantWithScalar:(str * str) dataType:MPSDataTypeFloat32] secondaryTensor:R2 name:nil];
            MPSGraphTensor *f2 = [g divisionWithPrimaryTensor:fac secondaryTensor:R2 name:nil];
            a1 = [g additionWithPrimaryTensor:a1 secondaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:dx name:nil] name:nil];
            a2 = [g additionWithPrimaryTensor:a2 secondaryTensor:[g multiplicationWithPrimaryTensor:fac secondaryTensor:dy name:nil] name:nil];
            kap = [g additionWithPrimaryTensor:kap secondaryTensor:[g multiplicationWithPrimaryTensor:f2 secondaryTensor:rc2 name:nil] name:nil];
            g1 = [g subtractionWithPrimaryTensor:g1 secondaryTensor:[g multiplicationWithPrimaryTensor:f2 secondaryTensor:[g subtractionWithPrimaryTensor:dx2 secondaryTensor:dy2 name:nil] name:nil] name:nil];
            g2 = [g subtractionWithPrimaryTensor:g2 secondaryTensor:[g multiplicationWithPrimaryTensor:f2 secondaryTensor:[g multiplicationWithPrimaryTensor:t_2 secondaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:dy name:nil] name:nil] name:nil] name:nil];
        } else if (tp == 1u) {
            double cp = cos(phi), sp = sin(phi), c2 = cos(2.0 * phi), s2 = sin(2.0 * phi);
            double q2 = sc * sc, b = str * sqrt(sc), qpf = sqrt(fmax(1e-8, 1.0 - q2));
            MPSGraphTensor *tcp = [g constantWithScalar:cp dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tsp = [g constantWithScalar:sp dataType:MPSDataTypeFloat32];
            MPSGraphTensor *x = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:tcp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:tsp name:nil] name:nil];
            MPSGraphTensor *y = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:tcp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:tsp name:nil] name:nil];
            MPSGraphTensor *x2 = [g squareWithTensor:x name:nil], *y2 = [g squareWithTensor:y name:nil];
            MPSGraphTensor *psi = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:q2 dataType:MPSDataTypeFloat32] secondaryTensor:x2 name:nil] secondaryTensor:y2 name:nil] secondaryTensor:[g constantWithScalar:(q2 * cr * cr + s->ln_p.eps_reg) dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *D = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:x2 secondaryTensor:y2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(2.0 * cr) dataType:MPSDataTypeFloat32] secondaryTensor:psi name:nil] name:nil] secondaryTensor:[g constantWithScalar:((1.0 + q2) * cr * cr + s->ln_p.eps_reg) dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *u = [g divisionWithPrimaryTensor:x secondaryTensor:[g additionWithPrimaryTensor:psi secondaryTensor:[g constantWithScalar:cr dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *v = [g divisionWithPrimaryTensor:y secondaryTensor:[g additionWithPrimaryTensor:psi secondaryTensor:[g constantWithScalar:(q2 * cr) dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *tqp = [g constantWithScalar:qpf dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tbq = [g constantWithScalar:(b / qpf) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *axp = [g multiplicationWithPrimaryTensor:tbq secondaryTensor:[g atanWithTensor:[g multiplicationWithPrimaryTensor:tqp secondaryTensor:u name:nil] name:nil] name:nil];
            MPSGraphTensor *qv = [g clampWithTensor:[g multiplicationWithPrimaryTensor:tqp secondaryTensor:v name:nil] minValueTensor:[g constantWithScalar:-0.999999 dataType:MPSDataTypeFloat32] maxValueTensor:[g constantWithScalar:0.999999 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *ayp = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(0.5 * b / qpf) dataType:MPSDataTypeFloat32] secondaryTensor:[g logarithmWithTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:t_1 secondaryTensor:qv name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:t_1 secondaryTensor:qv name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *bpd = [g divisionWithPrimaryTensor:[g constantWithScalar:b dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:psi secondaryTensor:D name:nil] name:nil];
            MPSGraphTensor *cr_psi = [g multiplicationWithPrimaryTensor:[g constantWithScalar:cr dataType:MPSDataTypeFloat32] secondaryTensor:psi name:nil];
            MPSGraphTensor *dxx = [g multiplicationWithPrimaryTensor:bpd secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:y2 secondaryTensor:cr_psi name:nil] secondaryTensor:[g constantWithScalar:(q2 * cr * cr) dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *dyy = [g multiplicationWithPrimaryTensor:bpd secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:x2 secondaryTensor:cr_psi name:nil] secondaryTensor:[g constantWithScalar:(cr * cr) dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *g1p = [g multiplicationWithPrimaryTensor:t_h secondaryTensor:[g subtractionWithPrimaryTensor:dxx secondaryTensor:dyy name:nil] name:nil];
            MPSGraphTensor *g2p = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:bpd secondaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:y name:nil] name:nil] name:nil];
            a1 = [g additionWithPrimaryTensor:a1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:axp secondaryTensor:tcp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ayp secondaryTensor:tsp name:nil] name:nil] name:nil];
            a2 = [g additionWithPrimaryTensor:a2 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:axp secondaryTensor:tsp name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:ayp secondaryTensor:tcp name:nil] name:nil] name:nil];
            kap = [g additionWithPrimaryTensor:kap secondaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:(0.5 * b) dataType:MPSDataTypeFloat32] secondaryTensor:psi name:nil] name:nil];
            MPSGraphTensor *tc2 = [g constantWithScalar:c2 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ts2 = [g constantWithScalar:s2 dataType:MPSDataTypeFloat32];
            g1 = [g additionWithPrimaryTensor:g1 secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1p secondaryTensor:tc2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g2p secondaryTensor:ts2 name:nil] name:nil] name:nil];
            g2 = [g additionWithPrimaryTensor:g2 secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:g1p secondaryTensor:ts2 name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:g2p secondaryTensor:tc2 name:nil] name:nil] name:nil];
        } else {
            // NFW analytical halo in MPSGraph using select across x < 1, |x-1| < 0.04, x > 1
            MPSGraphTensor *r2 = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dx2 secondaryTensor:dy2 name:nil] secondaryTensor:t_ep name:nil];
            MPSGraphTensor *x = [g divisionWithPrimaryTensor:[g squareRootWithTensor:r2 name:nil] secondaryTensor:[g constantWithScalar:sc dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *x2 = [g squareWithTensor:x name:nil];
            MPSGraphTensor *lt1 = [g lessThanWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:0.96 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *gt1 = [g greaterThanWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1.04 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *s_lt = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_1 secondaryTensor:x2 name:nil] secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *F_lt = [g divisionWithPrimaryTensor:[g logarithmWithTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:t_1 secondaryTensor:s_lt name:nil] secondaryTensor:[g maximumWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] secondaryTensor:s_lt name:nil];
            MPSGraphTensor *s_gt = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:x2 secondaryTensor:t_1 name:nil] secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *F_gt = [g divisionWithPrimaryTensor:[g acosWithTensor:[g clampWithTensor:[g divisionWithPrimaryTensor:t_1 secondaryTensor:[g maximumWithPrimaryTensor:x secondaryTensor:t_1 name:nil] name:nil] minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] maxValueTensor:t_1 name:nil] name:nil] secondaryTensor:s_gt name:nil];
            MPSGraphTensor *dt = [g subtractionWithPrimaryTensor:x secondaryTensor:t_1 name:nil];
            MPSGraphTensor *F_eq = [g additionWithPrimaryTensor:t_1 secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-2.0/3.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g constantWithScalar:7.0/15.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *F = [g selectWithPredicateTensor:lt1 truePredicateTensor:F_lt falsePredicateTensor:[g selectWithPredicateTensor:gt1 truePredicateTensor:F_gt falsePredicateTensor:F_eq name:nil] name:nil];
            MPSGraphTensor *gx2 = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g logarithmWithTensor:[g multiplicationWithPrimaryTensor:t_h secondaryTensor:[g maximumWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] secondaryTensor:F name:nil] secondaryTensor:[g maximumWithPrimaryTensor:x2 secondaryTensor:[g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32] name:nil] name:nil];
            MPSGraphTensor *k_eq = [g additionWithPrimaryTensor:[g constantWithScalar:1.0/3.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:-0.4 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:dt secondaryTensor:[g constantWithScalar:13.0/35.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *not_eq = [g logicalORWithPrimaryTensor:lt1 secondaryTensor:gt1 name:nil];
            MPSGraphTensor *k_gen = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:t_1 secondaryTensor:F name:nil] secondaryTensor:[g selectWithPredicateTensor:not_eq truePredicateTensor:[g subtractionWithPrimaryTensor:x2 secondaryTensor:t_1 name:nil] falsePredicateTensor:t_1 name:nil] name:nil];
            MPSGraphTensor *kl = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(2.0 * str) dataType:MPSDataTypeFloat32] secondaryTensor:[g selectWithPredicateTensor:not_eq truePredicateTensor:k_gen falsePredicateTensor:k_eq name:nil] name:nil];
            MPSGraphTensor *kbar = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(4.0 * str) dataType:MPSDataTypeFloat32] secondaryTensor:gx2 name:nil];
            a1 = [g additionWithPrimaryTensor:a1 secondaryTensor:[g multiplicationWithPrimaryTensor:kbar secondaryTensor:dx name:nil] name:nil];
            a2 = [g additionWithPrimaryTensor:a2 secondaryTensor:[g multiplicationWithPrimaryTensor:kbar secondaryTensor:dy name:nil] name:nil];
            kap = [g additionWithPrimaryTensor:kap secondaryTensor:kl name:nil];
            MPSGraphTensor *gt = [g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:kbar secondaryTensor:kl name:nil] secondaryTensor:r2 name:nil];
            g1 = [g subtractionWithPrimaryTensor:g1 secondaryTensor:[g multiplicationWithPrimaryTensor:gt secondaryTensor:[g subtractionWithPrimaryTensor:dx2 secondaryTensor:dy2 name:nil] name:nil] name:nil];
            g2 = [g subtractionWithPrimaryTensor:g2 secondaryTensor:[g multiplicationWithPrimaryTensor:gt secondaryTensor:[g multiplicationWithPrimaryTensor:t_2 secondaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:dy name:nil] name:nil] name:nil] name:nil];
        }
    }

    MPSGraphTensor *omk = [g subtractionWithPrimaryTensor:t_1 secondaryTensor:kap name:nil];
    MPSGraphTensor *det_a = [g subtractionWithPrimaryTensor:[g squareWithTensor:omk name:nil] secondaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:g1 name:nil] secondaryTensor:[g squareWithTensor:g2 name:nil] name:nil] name:nil];
    double mfl = s->ln_p.eps_reg > 1e-12 ? s->ln_p.eps_reg : 1e-12;
    MPSGraphTensor *tmf = [g constantWithScalar:mfl dataType:MPSDataTypeFloat32];
    MPSGraphTensor *neg_mf = [g constantWithScalar:-mfl dataType:MPSDataTypeFloat32];
    MPSGraphTensor *det_s = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:[g absoluteWithTensor:det_a name:nil] secondaryTensor:tmf name:nil]
                                     truePredicateTensor:det_a
                                    falsePredicateTensor:[g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:det_a secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil] truePredicateTensor:neg_mf falsePredicateTensor:tmf name:nil] name:nil];
    MPSGraphTensor *mu = [g divisionWithPrimaryTensor:t_1 secondaryTensor:det_s name:nil];
    MPSGraphTensor *a_out = [g stackTensors:@[a1, a2] axis:1 name:nil];
    MPSGraphTensor *l_out = [g stackTensors:@[kap, g1, g2, mu] axis:1 name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh_th dataType:MPSDataTypeFloat32];
    if (!kvs_bundle_compile(&s->mb, g, @[th], @[st], @[a_out, l_out, det_a])) return 0;
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh_th dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_th dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_l  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_lo dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_d  = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh_da dataType:MPSDataTypeFloat32];
    kvs_args_bind(&s->ma, &s->mb, @[td_in], @[td_a, td_l, td_d]);
    return 1;
}

// ---------------------------------------------------------------------------
// Pillar 5 Baselines: Eisenstein-Hu P(k), Limber C_ell & xi (MPSGraph, vForce, GCD)
// ---------------------------------------------------------------------------

static inline double kvs_j0_d(double x)
{
    if (fabs(x) < 0.1) { double x2 = x * x; return 1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0)); }
    return sin(x) / x;
}

static inline double kvs_j2_d(double x)
{
    if (fabs(x) < 0.1) { double x2 = x * x; return (x2 / 15.0) * (1.0 - x2 * (1.0 / 14.0 - x2 * (1.0 / 504.0 - x2 / 33264.0))); }
    double ix = 1.0 / x, ix2 = ix * ix;
    return (3.0 * ix2 - 1.0) * ix * sin(x) - 3.0 * ix2 * cos(x);
}

static inline double kvs_wth_d(double x)
{
    if (fabs(x) < 0.1) { double x2 = x * x; return 1.0 - x2 * (0.1 - x2 * (1.0 / 280.0 - x2 / 15120.0)); }
    return 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
}

static void kvs_pk_bg_d(double om, double ode, const float *za, uint32_t nz,
                        double *chi_h, double *Ea, double *Dp)
{
    double ok = 1.0 - om - ode;
    if (chi_h != NULL && Ea != NULL) {
        double cd = 0.0, up = 0.0;
        for (uint32_t j = 0u; j < nz; j++) {
            double uc = log1p((double)za[j]), du = uc - up;
            if (du > 0.0) {
                uint32_t nsub = (uint32_t)ceil(du * 4.0);
                if (nsub < 1u) nsub = 1u;
                if (nsub > 32u) nsub = 32u;
                double hs = du / (double)nsub, sc = 0.0;
                for (uint32_t sb = 0u; sb < nsub; sb++) {
                    double um = up + ((double)sb + 0.5) * hs;
                    for (int q = 0; q < 4; q++) {
                        double uq = um + 0.5 * hs * k_kvs_gl4_x[q];
                        double e1 = exp(uq), e2 = e1 * e1;
                        sc += k_kvs_gl4_w[q] * e1 / sqrt(om * e2 * e1 + ok * e2 + ode);
                    }
                }
                cd += 0.5 * hs * sc; up = uc;
            }
            double opz = 1.0 + (double)za[j];
            Ea[j] = sqrt(om * opz * opz * opz + ok * opz * opz + ode);
            chi_h[j] = KVS_DH100 * cd;
        }
    }
    double a_init = 0.25 / (1.0 + (double)za[nz - 1u]);
    if (a_init > 1e-3) a_init = 1e-3;
    if (a_init < 1e-5) a_init = 1e-5;
    double xc = log(a_init), f = 1.0, lnD = 0.0, tmp[BM_COSMO_MAX_PK_Z];
    for (int j = (int)nz - 1; j >= -1; j--) {
        double xt = (j >= 0) ? -log1p((double)za[j]) : 0.0;
        double dxt = xt - xc;
        if (dxt > 0.0) {
            uint32_t ns = (uint32_t)ceil(dxt / 0.05);
            if (ns < 1u) ns = 1u;
            if (ns > 256u) ns = 256u;
            double hs = dxt / (double)ns;
            for (uint32_t st = 0u; st < ns; st++) {
                double xs = xc + (double)st * hs;
                double dl1, om1, dl2, om2, dl4, om4;
                kvs_flrw_e2_d(-xs, om, ode, 0.0, ok, -1.0, 0.0, &dl1, &om1);
                kvs_flrw_e2_d(-(xs + 0.5 * hs), om, ode, 0.0, ok, -1.0, 0.0, &dl2, &om2);
                kvs_flrw_e2_d(-(xs + hs), om, ode, 0.0, ok, -1.0, 0.0, &dl4, &om4);
                double f0 = f;
                double k1 = 1.5 * om1 - f0 * f0 - (2.0 + dl1) * f0;
                double fm1 = f0 + 0.5 * hs * k1;
                double k2 = 1.5 * om2 - fm1 * fm1 - (2.0 + dl2) * fm1;
                double fm2 = f0 + 0.5 * hs * k2;
                double k3 = 1.5 * om2 - fm2 * fm2 - (2.0 + dl2) * fm2;
                double fm3 = f0 + hs * k3;
                double k4 = 1.5 * om4 - fm3 * fm3 - (2.0 + dl4) * fm3;
                f = f0 + (hs / 6.0) * (k1 + 2.0 * (k2 + k3) + k4);
                lnD += (hs / 6.0) * (f0 + 2.0 * (fm1 + fm2) + fm3);
            }
            xc = xt;
        }
        if (j >= 0) tmp[j] = lnD;
    }
    for (uint32_t j = 0u; j < nz; j++) Dp[j] = exp(tmp[j] - lnD);
}

static void kvs_pk_limber_10c(const kvs_state *s, const float *pk_z,
                              float *cl_out)
{
    const uint32_t nm = s->pk_p.n_models, nk = s->pk_p.n_k;
    const uint32_t nell = s->pk_p.n_ell, nb = s->pk_p.n_bins, nzl = s->pk_p.n_z_limber;
    const uint32_t npairs = nb * (nb + 1u) / 2u;
    const float *mod = (const float *)s->in0.contents;
    const float *ellg = (const float *)s->in2.contents;
    const float *zc = (const float *)s->in3.contents;
    const float *wk = (const float *)s->in4.contents;
    const float *lnk = s->pk_lnk, *wz = s->pk_wz;
    const double inv_dh = 1.0 / KVS_DH100;
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        float lpk[BM_COSMO_MAX_PK_K];
        double chi_z[BM_COSMO_MAX_PK_Z], E_z[BM_COSMO_MAX_PK_Z], Dp_z[BM_COSMO_MAX_PK_Z];
        for (uint32_t m = m0; m < m1; m++) {
            const float *mp = mod + (size_t)m * 8u;
            double om = mp[0], ze = mp[6], ode = mp[7];
            double dp_eval = 1.0;
            if (ze > 0.0) { float z1 = (float)ze; kvs_pk_bg_d(om, ode, &z1, 1u, NULL, NULL, &dp_eval); }
            double inv_dp2 = 1.0 / (dp_eval * dp_eval);
            const float *pr = pk_z + (size_t)m * nk;
            for (uint32_t j = 0u; j < nk; j++) {
                double p0 = (double)pr[j] * inv_dp2;
                lpk[j] = (p0 > 1e-38) ? (float)log(p0) : -88.0f;
            }
            kvs_pk_bg_d(om, ode, zc, nzl, chi_z, E_z, Dp_z);
            float *clb = cl_out + (size_t)m * npairs * nell;
            memset(clb, 0, (size_t)npairs * nell * sizeof(float));
            const float lnk0 = lnk[0], lnk1 = lnk[nk - 1u];
            for (uint32_t a = 0u; a < nzl; a++) {
                double ca = chi_z[a];
                if (!(ca > 1e-12)) continue;
                double pref = (double)wz[a] * (E_z[a] * inv_dh) * (Dp_z[a] * Dp_z[a]) / (ca * ca);
                double pw[36]; uint32_t pi = 0u;
                for (uint32_t b1 = 0u; b1 < nb; b1++) {
                    double wi = wk[(size_t)b1 * nzl + a];
                    for (uint32_t b2 = b1; b2 < nb; b2++) pw[pi++] = pref * wi * wk[(size_t)b2 * nzl + a];
                }
                for (uint32_t l = 0u; l < nell; l++) {
                    float lk = (float)log(((double)ellg[l] + 0.5) / ca);
                    double pv = 0.0;
                    if (lk >= lnk0 && lk <= lnk1) {
                        uint32_t lo = 0u, hi = nk - 1u;
                        while (lo + 1u < hi) {
                            uint32_t mid = (lo + hi) >> 1u;
                            if (lnk[mid] <= lk) lo = mid; else hi = mid;
                        }
                        float t = (lk - lnk[lo]) / (lnk[hi] - lnk[lo]);
                        pv = exp((double)(lpk[lo] + t * (lpk[hi] - lpk[lo])));
                    }
                    for (uint32_t p = 0u; p < npairs; p++) clb[(size_t)p * nell + l] += (float)(pw[p] * pv);
                }
            }
        }
    });
}

static void kvs_pk_cpu_10c(const kvs_state *s, int use_vforce,
                           float *pk_out, float *tk_out, float *cl_out, float *xi_out)
{
    const uint32_t nm = s->pk_p.n_models, nk = s->pk_p.n_k, nr = s->pk_p.n_r;
    const float *mod = (const float *)s->in0.contents;
    const float *kg = (const float *)s->in1.contents;
    const float *lnk = s->pk_lnk, *wlnk = s->pk_wlnk, *wth2 = s->pk_wth2;
    const double inv_2pi2 = 1.0 / (2.0 * KVS_PI * KVS_PI);
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        float tmp1[BM_COSMO_MAX_PK_K], tmp2[BM_COSMO_MAX_PK_K], tmp3[BM_COSMO_MAX_PK_K];
        for (uint32_t m = m0; m < m1; m++) {
            const float *mp = mod + (size_t)m * 8u;
            double om = mp[0], ob = mp[1], h = mp[2], ns = mp[3], s8 = mp[4], tc = mp[5], ze = mp[6], ode = mp[7];
            double w0 = om * h * h, wb = ob * h * h;
            double th27 = tc / 2.7, t2 = th27 * th27, t4 = t2 * t2;
            double zeq = 2.50e4 * w0 / t4, keq = 7.46e-2 * w0 / t2;
            double b1 = 0.313 * pow(w0, -0.419) * (1.0 + 0.607 * pow(w0, 0.674));
            double b2 = 0.238 * pow(w0, 0.223);
            double zd = 1291.0 * pow(w0, 0.251) / (1.0 + 0.659 * pow(w0, 0.828)) * (1.0 + b1 * pow(wb, b2));
            double rd = 31.5 * wb / t4 * (1000.0 / zd), req = 31.5 * wb / t4 * (1000.0 / zeq);
            double s_mpc = (2.0 / (3.0 * keq)) * sqrt(6.0 / req) * log((sqrt(1.0 + rd) + sqrt(rd + req)) / (1.0 + sqrt(req)));
            double ksilk = 1.6 * pow(wb, 0.52) * pow(w0, 0.73) * (1.0 + pow(10.4 * w0, -0.95));
            double fb = ob / om, fc = 1.0 - fb;
            double a1 = pow(46.9 * w0, 0.670) * (1.0 + pow(32.1 * w0, -0.532));
            double a2 = pow(12.0 * w0, 0.424) * (1.0 + pow(45.0 * w0, -0.582));
            double ac = pow(a1, -fb) * pow(a2, -fb * fb * fb);
            double b1c = 0.944 / (1.0 + pow(458.0 * w0, -0.708));
            double b2c = pow(0.395 * w0, -0.0266);
            double bc = 1.0 / (1.0 + b1c * (pow(fc, b2c) - 1.0));
            double y = (1.0 + zeq) / (1.0 + zd), sq1y = sqrt(1.0 + y);
            double Gy = (sq1y > 1.0 + 1e-12) ? (y * (-6.0 * sq1y + (2.0 + 3.0 * y) * log((sq1y + 1.0) / (sq1y - 1.0)))) : 0.0;
            double ab = 2.07 * keq * s_mpc * pow(1.0 + rd, -0.75) * Gy;
            double bn = 8.41 * pow(w0, 0.435);
            double bb = 0.5 + fb + (3.0 - 2.0 * fb) * sqrt((17.2 * w0) * (17.2 * w0) + 1.0);
            double bn3 = bn * bn * bn, bb3 = bb * bb * bb;
            double dp_eval = 1.0;
            if (ze > 0.0) { float z1 = (float)ze; kvs_pk_bg_d(om, ode, &z1, 1u, NULL, NULL, &dp_eval); }
            float *pkd = pk_out + (size_t)m * nk, *tkd = tk_out + (size_t)m * nk;
            double var8 = 0.0;
            if (use_vforce) {
                int nki = (int)nk;
                float qsc = (float)(h / (13.41 * keq)), ks_inv = (float)(h / ksilk);
                for (uint32_t j = 0u; j < nk; j++) {
                    tmp1[j] = kg[j] * qsc;
                    tmp2[j] = kg[j] * ks_inv;
                }
                float p108 = 1.08f, p14 = 1.4f;
                vvpowsf(tmp3, &p108, tmp1, &nki);
                vvpowsf(tmp2, &p14, tmp2, &nki);
                for (uint32_t j = 0u; j < nk; j++) tmp2[j] = -tmp2[j];
                vvexpf(tmp2, tmp2, &nki); // silk damping exp
                for (uint32_t j = 0u; j < nk; j++) {
                    float q = tmp1[j], kp = kg[j] * (float)h;
                    float x = kp * (float)s_mpc, x2 = x * x, x3 = x2 * x;
                    float q2 = q * q, denom_q = 386.0f / (1.0f + 69.9f * tmp3[j]);
                    float L1 = logf(2.71828183f + 1.8f * (float)bc * q);
                    float L0 = logf(2.71828183f + 1.8f * q);
                    float t0_1_bc = L1 / (L1 + (14.2f + denom_q) * q2);
                    float t0_ac_bc = L1 / (L1 + (14.2f / (float)ac + denom_q) * q2);
                    float t0_1_1 = L0 / (L0 + (14.2f + denom_q) * q2);
                    float x54 = x / 5.4f; float ff = 1.0f / (1.0f + x54 * x54 * x54 * x54);
                    float Tc = ff * t0_1_bc + (1.0f - ff) * t0_ac_bc;
                    float kst = (x * x) / cbrtf(x3 + (float)bn3);
                    float x52 = x / 5.2f;
                    float Tb = (t0_1_1 / (1.0f + x52 * x52) + ((float)ab * x3 / (x3 + (float)bb3)) * tmp2[j]) *
                               (float)kvs_j0_d((double)kst);
                    float Tk = (float)fb * Tb + (float)fc * Tc;
                    tkd[j] = Tk;
                    tmp1[j] = (float)ns * lnk[j];
                }
                vvexpf(tmp3, tmp1, &nki);
                for (uint32_t j = 0u; j < nk; j++) {
                    float p0 = tmp3[j] * tkd[j] * tkd[j];
                    pkd[j] = p0;
                    double kj = kg[j];
                    var8 += inv_2pi2 * kj * kj * kj * (double)wlnk[j] * (double)wth2[j] * (double)p0;
                }
            } else {
                for (uint32_t j = 0u; j < nk; j++) {
                    double kj = kg[j], kp = kj * h, q = kp / (13.41 * keq), x = kp * s_mpc;
                    double x2 = x * x, x3 = x2 * x, dq = 386.0 / (1.0 + 69.9 * pow(q, 1.08));
                    double L1 = log(2.718281828459045 + 1.8 * bc * q), L0 = log(2.718281828459045 + 1.8 * q);
                    double t0_1_bc = L1 / (L1 + (14.2 + dq) * q * q);
                    double t0_ac_bc = L1 / (L1 + (14.2 / ac + dq) * q * q);
                    double t0_1_1 = L0 / (L0 + (14.2 + dq) * q * q);
                    double x54 = x / 5.4, ff = 1.0 / (1.0 + x54 * x54 * x54 * x54);
                    double Tc = ff * t0_1_bc + (1.0 - ff) * t0_ac_bc;
                    double kst = (x * x) / cbrt(x3 + bn3);
                    double darg = pow(kp / ksilk, 1.4), damp = darg > 700.0 ? 0.0 : exp(-darg);
                    double x52 = x / 5.2;
                    double Tb = (t0_1_1 / (1.0 + x52 * x52) + (ab * x3 / (x3 + bb3)) * damp) * kvs_j0_d(kst);
                    double Tk = fb * Tb + fc * Tc;
                    double p0 = exp(ns * (double)lnk[j]) * Tk * Tk;
                    tkd[j] = (float)Tk; pkd[j] = (float)p0;
                    var8 += inv_2pi2 * kj * kj * kj * (double)wlnk[j] * (double)wth2[j] * p0;
                }
            }
            float normz = (float)((s8 * s8 * dp_eval * dp_eval) / var8);
            for (uint32_t j = 0u; j < nk; j++) pkd[j] *= normz;
        }
    });

    kvs_pk_limber_10c(s, pk_out, cl_out);

    // xi_0, xi_2: cblas_sgemm for vForce/Accelerate, 10-core scalar dot for GCD
    if (use_vforce) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nm, (int)nr, (int)nk,
                    1.0f, pk_out, (int)nk, s->pk_m0, (int)nk, 0.0f, xi_out, (int)(2u * nr));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)nm, (int)nr, (int)nk,
                    1.0f, pk_out, (int)nk, s->pk_m2, (int)nk, 0.0f, xi_out + nr, (int)(2u * nr));
    } else {
        const float *m0m = s->pk_m0, *m2m = s->pk_m2;
        dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t tid) {
            uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
            uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
            for (uint32_t m = m0; m < m1; m++) {
                const float *pr = pk_out + (size_t)m * nk;
                float *x0 = xi_out + ((size_t)m * 2u + 0u) * nr;
                float *x2 = xi_out + ((size_t)m * 2u + 1u) * nr;
                for (uint32_t r = 0u; r < nr; r++) {
                    const float *r0 = m0m + (size_t)r * nk, *r2 = m2m + (size_t)r * nk;
                    double s0 = 0.0, s2 = 0.0;
                    for (uint32_t j = 0u; j < nk; j++) { s0 += (double)pr[j] * r0[j]; s2 += (double)pr[j] * r2[j]; }
                    x0[r] = (float)s0; x2[r] = (float)s2;
                }
            }
        });
    }
}

static int kvs_build_mps_pk(kvs_state *s)
{
    const uint32_t nm = s->pk_p.n_models, nk = s->pk_p.n_k, nr = s->pk_p.n_r;
    const float *mod = (const float *)s->in0.contents;
    const float *kg = (const float *)s->in1.contents;
    // Precompute per-model Eisenstein-Hu scalars into mps_aux0 [nm, 15]
    float *eh_host = (float *)s->mps_aux0.contents;
    for (uint32_t m = 0u; m < nm; m++) {
        const float *mp = mod + (size_t)m * 8u;
        double om = mp[0], ob = mp[1], h = mp[2], ns = mp[3], s8 = mp[4], tc = mp[5], ze = mp[6], ode = mp[7];
        double w0 = om * h * h, wb = ob * h * h;
        double th27 = tc / 2.7, t2 = th27 * th27, t4 = t2 * t2;
        double zeq = 2.50e4 * w0 / t4, keq = 7.46e-2 * w0 / t2;
        double b1 = 0.313 * pow(w0, -0.419) * (1.0 + 0.607 * pow(w0, 0.674));
        double b2 = 0.238 * pow(w0, 0.223);
        double zd = 1291.0 * pow(w0, 0.251) / (1.0 + 0.659 * pow(w0, 0.828)) * (1.0 + b1 * pow(wb, b2));
        double rd = 31.5 * wb / t4 * (1000.0 / zd), req = 31.5 * wb / t4 * (1000.0 / zeq);
        double s_mpc = (2.0 / (3.0 * keq)) * sqrt(6.0 / req) * log((sqrt(1.0 + rd) + sqrt(rd + req)) / (1.0 + sqrt(req)));
        double ksilk = 1.6 * pow(wb, 0.52) * pow(w0, 0.73) * (1.0 + pow(10.4 * w0, -0.95));
        double fb = ob / om, fc = 1.0 - fb;
        double a1 = pow(46.9 * w0, 0.670) * (1.0 + pow(32.1 * w0, -0.532));
        double a2 = pow(12.0 * w0, 0.424) * (1.0 + pow(45.0 * w0, -0.582));
        double ac = pow(a1, -fb) * pow(a2, -fb * fb * fb);
        double b1c = 0.944 / (1.0 + pow(458.0 * w0, -0.708));
        double b2c = pow(0.395 * w0, -0.0266);
        double bc = 1.0 / (1.0 + b1c * (pow(fc, b2c) - 1.0));
        double y = (1.0 + zeq) / (1.0 + zd), sq1y = sqrt(1.0 + y);
        double Gy = (sq1y > 1.0 + 1e-12) ? (y * (-6.0 * sq1y + (2.0 + 3.0 * y) * log((sq1y + 1.0) / (sq1y - 1.0)))) : 0.0;
        double ab = 2.07 * keq * s_mpc * pow(1.0 + rd, -0.75) * Gy;
        double bn = 8.41 * pow(w0, 0.435);
        double bb = 0.5 + fb + (3.0 - 2.0 * fb) * sqrt((17.2 * w0) * (17.2 * w0) + 1.0);
        double dp_eval = 1.0;
        if (ze > 0.0) { float z1 = (float)ze; kvs_pk_bg_d(om, ode, &z1, 1u, NULL, NULL, &dp_eval); }
        float *o = eh_host + (size_t)m * 16u;
        o[0] = (float)h; o[1] = (float)ns; o[2] = (float)(s8 * s8 * dp_eval * dp_eval);
        o[3] = (float)fb; o[4] = (float)fc; o[5] = (float)(1.0 / (13.41 * keq));
        o[6] = (float)s_mpc; o[7] = (float)(1.0 / ksilk);
        o[8] = (float)(14.2 / ac); o[9] = (float)bc; o[10] = (float)ab;
        o[11] = (float)(bn * bn * bn); o[12] = (float)(bb * bb * bb);
        o[13] = 0.0f; o[14] = 0.0f; o[15] = 0.0f;
    }

    NSArray<NSNumber *> *sh_eh = @[@(nm), @16];
    NSArray<NSNumber *> *sh_k  = @[@1, @(nk)];
    NSArray<NSNumber *> *sh_pk = @[@(nm), @(nk)];
    NSArray<NSNumber *> *sh_xi = @[@(nm), @2, @(nr)];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *eh = [g placeholderWithShape:sh_eh dataType:MPSDataTypeFloat32 name:@"eh"];
    NSData *dk = [NSData dataWithBytes:kg length:nk * sizeof(float)];
    NSData *dlnk = [NSData dataWithBytes:s->pk_lnk length:nk * sizeof(float)];
    float kw[BM_COSMO_MAX_PK_K];
    const double inv_2pi2 = 1.0 / (2.0 * KVS_PI * KVS_PI);
    for (uint32_t j = 0u; j < nk; j++) {
        double kj = kg[j];
        kw[j] = (float)(inv_2pi2 * kj * kj * kj * (double)s->pk_wlnk[j] * (double)s->pk_wth2[j]);
    }
    NSData *dkw = [NSData dataWithBytes:kw length:nk * sizeof(float)];
    // Stack [m0^T, m2^T] as [nk, 2*nr]
    float *mt_cat = (float *)malloc((size_t)nk * 2u * nr * sizeof(float));
    if (!mt_cat) return 0;
    for (uint32_t j = 0u; j < nk; j++) {
        for (uint32_t r = 0u; r < nr; r++) {
            mt_cat[(size_t)j * (2u * nr) + r] = s->pk_m0[(size_t)r * nk + j];
            mt_cat[(size_t)j * (2u * nr) + nr + r] = s->pk_m2[(size_t)r * nk + j];
        }
    }
    NSData *dmt = [NSData dataWithBytes:mt_cat length:(size_t)nk * 2u * nr * sizeof(float)];
    free(mt_cat);

    MPSGraphTensor *tk_g = [g constantWithData:dk shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tlnk = [g constantWithData:dlnk shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tkw  = [g constantWithData:dkw shape:sh_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tmt  = [g constantWithData:dmt shape:@[@(nk), @(2u * nr)] dataType:MPSDataTypeFloat32];

    #define SL(idx) [g sliceTensor:eh dimension:1 start:(idx) length:1 name:nil]
    MPSGraphTensor *kp = [g multiplicationWithPrimaryTensor:SL(0) secondaryTensor:tk_g name:nil];
    MPSGraphTensor *q  = [g multiplicationWithPrimaryTensor:kp secondaryTensor:SL(5) name:nil];
    MPSGraphTensor *x  = [g multiplicationWithPrimaryTensor:kp secondaryTensor:SL(6) name:nil];
    MPSGraphTensor *q2 = [g squareWithTensor:q name:nil];
    MPSGraphTensor *x2 = [g squareWithTensor:x name:nil];
    MPSGraphTensor *x3 = [g multiplicationWithPrimaryTensor:x2 secondaryTensor:x name:nil];
    MPSGraphTensor *t1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *te = [g constantWithScalar:2.71828183 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dq = [g divisionWithPrimaryTensor:[g constantWithScalar:386.0 dataType:MPSDataTypeFloat32]
                                      secondaryTensor:[g additionWithPrimaryTensor:t1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:69.9 dataType:MPSDataTypeFloat32] secondaryTensor:[g powerWithPrimaryTensor:q secondaryTensor:[g constantWithScalar:1.08 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *L1 = [g logarithmWithTensor:[g additionWithPrimaryTensor:te secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.8 dataType:MPSDataTypeFloat32] secondaryTensor:SL(9) name:nil] secondaryTensor:q name:nil] name:nil] name:nil];
    MPSGraphTensor *L0 = [g logarithmWithTensor:[g additionWithPrimaryTensor:te secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:1.8 dataType:MPSDataTypeFloat32] secondaryTensor:q name:nil] name:nil] name:nil];
    MPSGraphTensor *t0_1_bc = [g divisionWithPrimaryTensor:L1 secondaryTensor:[g additionWithPrimaryTensor:L1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:14.2 dataType:MPSDataTypeFloat32] secondaryTensor:dq name:nil] secondaryTensor:q2 name:nil] name:nil] name:nil];
    MPSGraphTensor *t0_ac_bc = [g divisionWithPrimaryTensor:L1 secondaryTensor:[g additionWithPrimaryTensor:L1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:SL(8) secondaryTensor:dq name:nil] secondaryTensor:q2 name:nil] name:nil] name:nil];
    MPSGraphTensor *t0_1_1 = [g divisionWithPrimaryTensor:L0 secondaryTensor:[g additionWithPrimaryTensor:L0 secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:14.2 dataType:MPSDataTypeFloat32] secondaryTensor:dq name:nil] secondaryTensor:q2 name:nil] name:nil] name:nil];
    MPSGraphTensor *x54 = [g multiplicationWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:(1.0/5.4) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *x54_2 = [g squareWithTensor:x54 name:nil];
    MPSGraphTensor *ff = [g divisionWithPrimaryTensor:t1 secondaryTensor:[g additionWithPrimaryTensor:t1 secondaryTensor:[g squareWithTensor:x54_2 name:nil] name:nil] name:nil];
    MPSGraphTensor *Tc = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ff secondaryTensor:t0_1_bc name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:t1 secondaryTensor:ff name:nil] secondaryTensor:t0_ac_bc name:nil] name:nil];
    MPSGraphTensor *kst = [g divisionWithPrimaryTensor:x2 secondaryTensor:[g powerWithPrimaryTensor:[g additionWithPrimaryTensor:x3 secondaryTensor:SL(11) name:nil] secondaryTensor:[g constantWithScalar:(1.0/3.0) dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *j0k = [g divisionWithPrimaryTensor:[g sinWithTensor:kst name:nil] secondaryTensor:[g maximumWithPrimaryTensor:kst secondaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32] name:nil] name:nil];
    MPSGraphTensor *darg = [g powerWithPrimaryTensor:[g multiplicationWithPrimaryTensor:kp secondaryTensor:SL(7) name:nil] secondaryTensor:[g constantWithScalar:1.4 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *damp = [g exponentWithTensor:[g negativeWithTensor:[g minimumWithPrimaryTensor:darg secondaryTensor:[g constantWithScalar:80.0 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil];
    MPSGraphTensor *x52 = [g multiplicationWithPrimaryTensor:x secondaryTensor:[g constantWithScalar:(1.0/5.2) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *Tb = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:t0_1_1 secondaryTensor:[g additionWithPrimaryTensor:t1 secondaryTensor:[g squareWithTensor:x52 name:nil] name:nil] name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:SL(10) secondaryTensor:x3 name:nil] secondaryTensor:[g additionWithPrimaryTensor:x3 secondaryTensor:SL(12) name:nil] name:nil] secondaryTensor:damp name:nil] name:nil]
                                            secondaryTensor:j0k name:nil];
    MPSGraphTensor *Tk = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:SL(3) secondaryTensor:Tb name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:SL(4) secondaryTensor:Tc name:nil] name:nil];
    MPSGraphTensor *p_raw = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:SL(1) secondaryTensor:tlnk name:nil] name:nil]
                                               secondaryTensor:[g squareWithTensor:Tk name:nil] name:nil];
    MPSGraphTensor *var8 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:p_raw secondaryTensor:tkw name:nil] axis:1 name:nil];
    MPSGraphTensor *norm = [g divisionWithPrimaryTensor:SL(2) secondaryTensor:var8 name:nil];
    MPSGraphTensor *Pk = [g multiplicationWithPrimaryTensor:p_raw secondaryTensor:norm name:nil];
    MPSGraphTensor *xi2d = [g matrixMultiplicationWithPrimaryTensor:Pk secondaryTensor:tmt name:nil];
    MPSGraphTensor *xi3d = [g reshapeTensor:xi2d withShape:sh_xi name:nil];
    #undef SL

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh_eh dataType:MPSDataTypeFloat32];
    if (!kvs_bundle_compile(&s->mb, g, @[eh], @[st], @[Pk, Tk, xi3d])) return 0;
    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_aux0 shape:sh_eh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pk = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_pk dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_tk = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_pk dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_xi = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b3 shape:sh_xi dataType:MPSDataTypeFloat32];
    kvs_args_bind(&s->ma, &s->mb, @[td_in], @[td_pk, td_tk, td_xi]);
    return 1;
}

// ---------------------------------------------------------------------------
// Pillar 6 Baselines: Stellar Polytropes & Atmospheres (vForce 10C & GCD 10C)
// ---------------------------------------------------------------------------

static inline double kvs_poly_src(int mode, double y, double np, double iy2)
{
    if (mode == 0) {
        if (np == 0.0) return 1.0;
        if (y <= 0.0) return 0.0;
        if (np == 1.0) return y;
        if (np == 1.5) return y * sqrt(y);
        if (np == 2.0) return y * y;
        if (np == 3.0) return y * y * y;
        return pow(y, np);
    }
    double d = y * y - iy2;
    return d > 0.0 ? (d * sqrt(d)) : 0.0;
}

static inline void kvs_st_rk4(int mode, double xi, double h, double np,
                              double iy2, double *y1, double *y2, double *y3)
{
    double u0 = *y1, v0 = *y2, w0 = *y3;
    double r1 = kvs_poly_src(mode, u0, np, iy2);
    double k1u = v0, k1v = (xi > 0.0) ? (-2.0 * v0 / xi - r1) : (-r1 / 3.0), k1w = -xi * xi * xi * v0 * r1;
    double xm = xi + 0.5 * h, u1 = u0 + 0.5 * h * k1u, v1 = v0 + 0.5 * h * k1v;
    double r2 = kvs_poly_src(mode, u1, np, iy2);
    double k2u = v1, k2v = -2.0 * v1 / xm - r2, k2w = -xm * xm * xm * v1 * r2;
    double u2 = u0 + 0.5 * h * k2u, v2 = v0 + 0.5 * h * k2v;
    double r3 = kvs_poly_src(mode, u2, np, iy2);
    double k3u = v2, k3v = -2.0 * v2 / xm - r3, k3w = -xm * xm * xm * v2 * r3;
    double xe = xi + h, u3 = u0 + h * k3u, v3 = v0 + h * k3v;
    double r4 = kvs_poly_src(mode, u3, np, iy2);
    double k4u = v3, k4v = -2.0 * v3 / xe - r4, k4w = -xe * xe * xe * v3 * r4;
    *y1 = u0 + (h / 6.0) * (k1u + 2.0 * (k2u + k3u) + k4u);
    *y2 = v0 + (h / 6.0) * (k1v + 2.0 * (k2v + k3v) + k4v);
    *y3 = w0 + (h / 6.0) * (k1w + 2.0 * (k2w + k3w) + k4w);
}

static void kvs_stellar_atmo(double s0, double alb, double beta, uint32_t nt,
                             double tmax, const float *mug, uint32_t nmu,
                             int use_vforce, float *iout)
{
    if (alb == 0.0) {
        for (uint32_t j = 0u; j < nmu; j++) iout[j] = (float)(s0 * (1.0 + beta * (double)mug[j]));
        return;
    }
    double omw = 1.0 - alb, h = tmax / (double)(nt - 1u), inv3h2 = 1.0 / (3.0 * h * h);
    double dm[128], du[128], rhs[128], J[128], S[128];
    dm[0] = 2.0 * inv3h2 * (1.0 + 1.7320508075688773 * h) + omw;
    du[0] = -2.0 * inv3h2;
    rhs[0] = omw * s0;
    for (uint32_t i = 1u; i + 1u < nt; i++) {
        double m = (-inv3h2) / dm[i - 1u];
        dm[i] = (2.0 * inv3h2 + omw) - m * du[i - 1u];
        du[i] = -inv3h2;
        rhs[i] = omw * s0 * (1.0 + beta * (double)i * h) - m * rhs[i - 1u];
    }
    J[nt - 1u] = s0 * (1.0 + beta * tmax);
    for (int i = (int)nt - 2; i >= 0; i--) J[i] = (rhs[i] - du[i] * J[i + 1]) / dm[i];
    for (uint32_t i = 0u; i < nt; i++) S[i] = omw * s0 * (1.0 + beta * (double)i * h) + alb * J[i];

    float dtv[256], edtv[256];
    if (use_vforce) {
        int nmui = (int)nmu;
        for (uint32_t j = 0u; j < nmu; j++) dtv[j] = -(float)(h / (double)mug[j]);
        vvexpf(edtv, dtv, &nmui);
    }
    for (uint32_t j = 0u; j < nmu; j++) {
        double mu = mug[j], dt = h / mu;
        double e_dt = use_vforce ? (double)edtv[j] : exp(-dt);
        double w0, w1;
        if (dt < 1e-4) {
            w0 = dt * (0.5 - dt * (1.0 / 3.0 - 0.125 * dt));
            w1 = dt * (0.5 - dt * (1.0 / 6.0 - dt / 24.0));
        } else {
            double ome = 1.0 - e_dt;
            w1 = (ome - dt * e_dt) / dt; w0 = ome - w1;
        }
        double I0 = 0.0, att = 1.0;
        for (uint32_t i = 0u; i + 1u < nt; i++) {
            I0 += att * (w0 * S[i] + w1 * S[i + 1u]);
            att *= e_dt;
        }
        I0 += att * (S[nt - 1u] + s0 * beta * mu);
        iout[j] = (float)I0;
    }
}

static void kvs_stellar_cpu_10c(const kvs_state *s, int use_vforce,
                                float *sout, float *iout)
{
    const uint32_t nm = s->st_p.n_models, nst = s->st_p.n_steps;
    const uint32_t nmu = s->st_p.n_mu, nt = s->st_p.n_tau;
    const double tmax = s->st_p.tau_max;
    const float *mod = (const float *)s->in0.contents;
    const float *mug = (const float *)s->in1.contents;
    const uint32_t nthr = KVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t m0 = (uint32_t)(((uint64_t)nm * tid) / nthr);
        uint32_t m1 = (uint32_t)(((uint64_t)nm * (tid + 1u)) / nthr);
        for (uint32_t m = m0; m < m1; m++) {
            const float *mp = mod + (size_t)m * 8u;
            int mode = (int)mp[0];
            double np = mp[1], y0 = mp[2], mue = mp[3], xm = mp[4];
            double iy0 = (mode == 1) ? (1.0 / y0) : 0.0, iy2 = iy0 * iy0;
            double h = xm / (double)nst, ys = iy0;
            double y1, y2, y3;
            if (mode == 0) {
                double h2 = h * h, h4 = h2 * h2, h6 = h4 * h2, c6 = np * (8.0 * np - 5.0);
                y1 = 1.0 - h2 / 6.0 + (np / 120.0) * h4 - (c6 / 15120.0) * h6;
                y2 = -h / 3.0 + (np / 30.0) * h2 * h - (c6 / 2520.0) * h4 * h;
                y3 = (h4 * h) / 15.0;
            } else {
                double oms = 1.0 - iy2, sq = sqrt(oms), c0 = oms * sq, c1 = 3.0 * sq;
                double h2 = h * h, h4 = h2 * h2;
                y1 = 1.0 - (c0 / 6.0) * h2 + (c0 * c1 / 120.0) * h4;
                y2 = -(c0 / 3.0) * h + (c0 * c1 / 30.0) * h2 * h;
                y3 = (c0 * c0 * h4 * h) / 15.0;
            }
            double xi1 = xm, the = y1, dth = y2, wg = y3, mhr = 0.0;
            int found = (y1 <= ys);
            double py1 = 1.0, py2 = 0.0, py3 = 0.0, pxi = 0.0, p2y2 = 0.0;
            for (uint32_t k = 1u; k < nst && !found; k++) {
                double xi = (double)k * h;
                p2y2 = py2; pxi = xi; py1 = y1; py2 = y2; py3 = y3;
                kvs_st_rk4(mode, xi, h, np, iy2, &y1, &y2, &y3);
                if (k >= 2u && y1 > ys + 1e-4 && py1 > ys + 1e-4) {
                    double hr = fabs((y2 - p2y2) / (2.0 * h) + 2.0 * py2 / xi + kvs_poly_src(mode, py1, np, iy2));
                    if (hr > mhr) mhr = hr;
                }
                if (y1 <= ys) {
                    found = 1;
                    double sv = h * (py1 - ys) / fmax(py1 - y1, 1e-30);
                    sv = fmax(0.0, fmin(h, sv));
                    double ty1 = py1, ty2 = py2, ty3 = py3;
                    for (int it = 0; it < 4; it++) {
                        ty1 = py1; ty2 = py2; ty3 = py3;
                        if (sv > 0.0) kvs_st_rk4(mode, pxi, sv, np, iy2, &ty1, &ty2, &ty3);
                        double fv = ty1 - ys;
                        if (fabs(fv) <= 1e-12 || fabs(ty2) <= 1e-30) break;
                        sv = fmax(0.0, fmin(h, sv - fv / ty2));
                    }
                    xi1 = pxi + sv; the = ys; dth = ty2; wg = ty3;
                } else {
                    xi1 = xi + h; the = y1; dth = y2; wg = y3;
                }
            }
            double md = -xi1 * xi1 * dth;
            double rr = fabs(dth) > 1e-30 ? (-xi1 / (3.0 * dth)) : 0.0;
            double bc = md > 1e-30 ? ((wg * xi1) / (md * md)) : 0.0;
            double mp_ms = (mode == 1) ? ((KVS_MCH0 / (mue * mue)) * (md / 2.01823595)) : (md / (mue * mue));
            float *sd = sout + (size_t)m * 8u;
            sd[0] = (float)xi1; sd[1] = (float)the; sd[2] = (float)dth; sd[3] = (float)md;
            sd[4] = (float)rr;  sd[5] = (float)bc;  sd[6] = (float)mp_ms; sd[7] = (float)mhr;
            kvs_stellar_atmo((double)mp[5], (double)mp[6], (double)mp[7], nt, tmax, mug, nmu, use_vforce,
                             iout + (size_t)m * nmu);
        }
    });
}

// ---------------------------------------------------------------------------
// Dispatch, Verify, Corrupt & Sample
// ---------------------------------------------------------------------------

static bm_status kvs_run_ours_once(kvs_state *s)
{
    switch (s->kind) {
    case KVS_FLRW:
        return bm_gpu_cosmo_flrw_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                     kvs_buf(s->o0), kvs_buf(s->o1), &s->flrw_p, NULL);
    case KVS_TRANSIT:
        return bm_gpu_cosmo_transit_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                        kvs_buf(s->in2), kvs_buf(s->in3),
                                        kvs_buf(s->o0), kvs_buf(s->o1),
                                        kvs_buf(s->o2), &s->tr_p, NULL);
    case KVS_PM3D:
        return bm_gpu_cosmo_pm3d_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                     kvs_buf(s->o0), kvs_buf(s->o1),
                                     kvs_null(), kvs_null(), &s->pm_p, NULL);
    case KVS_LENSING:
        return bm_gpu_cosmo_lensing_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                        kvs_buf(s->o0), kvs_buf(s->o1),
                                        kvs_buf(s->o2), &s->ln_p, NULL);
    case KVS_PK_CL:
        return bm_gpu_cosmo_pk_cl_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                      kvs_buf(s->in2), kvs_buf(s->in3),
                                      kvs_buf(s->in4), kvs_buf(s->in5),
                                      kvs_buf(s->o0), kvs_buf(s->o1),
                                      kvs_buf(s->o2), kvs_buf(s->o3), &s->pk_p, NULL);
    case KVS_STELLAR:
        return bm_gpu_cosmo_stellar_f32(s->ctx, kvs_buf(s->in0), kvs_buf(s->in1),
                                        kvs_buf(s->o0), kvs_null(),
                                        kvs_buf(s->o1), &s->st_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status kvs_run_base_once(kvs_state *s, kvs_cand cand)
{
    @autoreleasepool {
        if (s->kind == KVS_FLRW) {
            if (cand == KC_VFORCE_10C) {
                kvs_flrw_vforce_10c(s, (float *)s->b0.contents, (float *)s->b1.contents);
            } else {
                kvs_flrw_gcd_10c(s, (float *)s->b0.contents, (float *)s->b1.contents);
            }
            return BM_OK;
        }
        if (s->kind == KVS_TRANSIT) {
            kvs_transit_run_10c(s, cand == KC_VFORCE_10C, (float *)s->b0.contents,
                                (float *)s->b1.contents, (float *)s->b2.contents);
            return BM_OK;
        }
        if (s->kind == KVS_PM3D) {
            if (cand >= KC_MPSG_EXL1) {
                return kvs_pm_mps_run(s, cand, (float *)s->b0.contents, (float *)s->b1.contents);
            }
            kvs_pm_cpu_run_10c(s, cand == KC_VDSP_10C, (float *)s->b0.contents,
                               (float *)s->b1.contents);
            return BM_OK;
        }
        if (s->kind == KVS_LENSING) {
            if (cand >= KC_MPSG_EXL1) {
                MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_kvs_q];
                kvs_bundle_encode(mcb, &s->mb, &s->ma, cand);
                return kvs_wait_mps_cb(mcb);
            }
            kvs_lensing_cpu_10c(s, cand == KC_VFORCE_10C, (float *)s->b0.contents,
                                (float *)s->b1.contents, (float *)s->b2.contents);
            return BM_OK;
        }
        if (s->kind == KVS_PK_CL) {
            if (cand >= KC_MPSG_EXL1) {
                MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_kvs_q];
                kvs_bundle_encode(mcb, &s->mb, &s->ma, cand);
                bm_status st = kvs_wait_mps_cb(mcb);
                if (st != BM_OK) return st;
                kvs_pk_limber_10c(s, (const float *)s->b0.contents, (float *)s->b2.contents);
                return BM_OK;
            }
            kvs_pk_cpu_10c(s, cand == KC_VFORCE_10C, (float *)s->b0.contents,
                           (float *)s->b1.contents, (float *)s->b2.contents,
                           (float *)s->b3.contents);
            return BM_OK;
        }
        kvs_stellar_cpu_10c(s, cand == KC_VFORCE_10C, (float *)s->b0.contents,
                            (float *)s->b1.contents);
        return BM_OK;
    }
}

static void kvs_corrupt_side(kvs_state *s, int side)
{
    id<MTLBuffer> b = (side == VS_OURS) ? s->o0 : s->b0;
    if (b != nil) ((float *)b.contents)[0] = NAN;
}

static int kvs_verify_side(const kvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (const float *)((side == VS_OURS) ? (s->o1 ? s->o1.contents : NULL)
                                                        : (s->b1 ? s->b1.contents : NULL));
    const float *p2 = (const float *)((side == VS_OURS) ? (s->o2 ? s->o2.contents : NULL)
                                                        : (s->b2 ? s->b2.contents : NULL));
    const float *p3 = (const float *)((side == VS_OURS) ? (s->o3 ? s->o3.contents : NULL)
                                                        : (s->b3 ? s->b3.contents : NULL));
    double e0 = kvs_rel_l2(p0, s->ref0, s->ref0_n);
    if (s->kind == KVS_LENSING) {
        // Verify finiteness of EVERY output element, exact L2 on alpha,
        // {kappa, gamma1, gamma2}, det_a, and magnification mu away from
        // critical-curve poles (|det_a| >= 1e-2) where 1-ULP in det_a spikes 1/det_a.
        const size_t np = s->ln_p.n_pixels;
        double e2_l = kvs_rel_l2(p2, s->ref2, s->ref2_n);
        double kg_num = 0.0, kg_den = 0.0, mu_num = 0.0, mu_den = 0.0;
        int all_fin = isfinite(e0) && isfinite(e2_l);
        for (size_t i = 0u; i < np && all_fin; i++) {
            for (int c = 0; c < 4; c++) {
                if (!isfinite(p1[4u * i + (size_t)c])) { all_fin = 0; break; }
            }
            if (!all_fin) break;
            for (int c = 0; c < 3; c++) {
                double d = (double)p1[4u * i + (size_t)c] - (double)s->ref1[4u * i + (size_t)c];
                kg_num += d * d;
                kg_den += (double)s->ref1[4u * i + (size_t)c] * (double)s->ref1[4u * i + (size_t)c];
            }
            if (fabs((double)s->ref2[i]) >= 1e-2) {
                double dm = (double)p1[4u * i + 3u] - (double)s->ref1[4u * i + 3u];
                mu_num += dm * dm;
                mu_den += (double)s->ref1[4u * i + 3u] * (double)s->ref1[4u * i + 3u];
            }
        }
        double e_kg = all_fin ? (sqrt(kg_num) / (sqrt(kg_den) + 1e-30)) : INFINITY;
        double e_mu = all_fin ? (sqrt(mu_num) / (sqrt(mu_den) + 1e-30)) : INFINITY;
        int ok = all_fin && (e0 < 5e-3) && (e_kg < 5e-3) && (e2_l < 5e-3) && (e_mu < 5e-3);
        snprintf(note, nsz, "a=%.3g kg=%.3g det=%.3g mu=%.3g", e0, e_kg, e2_l, e_mu);
        return ok;
    }
    double e1 = (p1 && s->ref1) ? kvs_rel_l2(p1, s->ref1, s->ref1_n) : 0.0;
    double e2 = (p2 && s->ref2) ? kvs_rel_l2(p2, s->ref2, s->ref2_n) : 0.0;
    double e3 = (p3 && s->ref3) ? kvs_rel_l2(p3, s->ref3, s->ref3_n) : 0.0;
    double ma0 = (s->kind == KVS_TRANSIT) ? kvs_max_abs(p0, s->ref0, s->ref0_n) : 0.0;

    int ok = isfinite(e0) && isfinite(e1) && isfinite(e2) && isfinite(e3) && isfinite(ma0);
    if (s->kind == KVS_TRANSIT) {
        ok = ok && (ma0 < 2e-3) && (e1 < 2e-3) && (e2 < 5e-3);
        snprintf(note, nsz, "flux_max=%.3g rv_l2=%.3g chi2_l2=%.3g", ma0, e1, e2);
    } else if (s->kind == KVS_PK_CL) {
        ok = ok && (e0 < 5e-3) && (e1 < 5e-3) && (e2 < 1e-2) && (e3 < 1e-2);
        snprintf(note, nsz, "pk=%.3g tk=%.3g cl=%.3g xi=%.3g", e0, e1, e2, e3);
    } else {
        ok = ok && (e0 < 5e-3) && (e1 < 5e-3) && (e2 < 5e-3);
        snprintf(note, nsz, "e0=%.3g e1=%.3g e2=%.3g", e0, e1, e2);
    }
    return ok;
}

static bm_status kvs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    kvs_state *s = (kvs_state *)raw;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status st = (side == VS_OURS) ? kvs_run_ours_once(s)
                                         : kvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) return st;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (All 6 Head-to-Head Cosmology Cases)
// ---------------------------------------------------------------------------

bm_status vs_cosmo_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid vs_cosmo request");
            return BM_ERR_ARG;
        }
        bm_status st = kvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        kvs_kind kind;
        int want_dims = 2;
        bm_cosmo_mode mode = BM_COSMO_HETERO;
        if (strcmp(request->name, "cosmo.hetero.flrw.f32") == 0) {
            kind = KVS_FLRW; want_dims = 2; mode = BM_COSMO_HETERO;
        } else if (strcmp(request->name, "cosmo.hetero.transit.f32") == 0) {
            kind = KVS_TRANSIT; want_dims = 2; mode = BM_COSMO_HETERO;
        } else if (strcmp(request->name, "gpu.cosmo.pm3d.f32") == 0) {
            kind = KVS_PM3D; want_dims = 3; mode = BM_COSMO_GPU;
        } else if (strcmp(request->name, "cosmo.hetero.lensing.f32") == 0) {
            kind = KVS_LENSING; want_dims = 2; mode = BM_COSMO_HETERO;
        } else if (strcmp(request->name, "cosmo.hetero.pk_cl.f32") == 0) {
            kind = KVS_PK_CL; want_dims = 3; mode = BM_COSMO_HETERO;
        } else if (strcmp(request->name, "cosmo.hetero.stellar.f32") == 0) {
            kind = KVS_STELLAR; want_dims = 2; mode = BM_COSMO_HETERO;
        } else {
            snprintf(message, message_size, "unknown cosmo case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims", request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int d = 0; d < want_dims; d++) {
            if (request->dims[d] == 0ull || request->dims[d] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim %d out of bounds", request->name, d);
                return BM_ERR_ARG;
            }
        }

        kvs_state *s = (kvs_state *)calloc(1u, sizeof(kvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_cosmo_create((__bridge void *)g_kvs_dev, (__bridge void *)g_kvs_q,
                                 mode, &s->ctx, message, message_size);
        if (st != BM_OK) { kvs_release(s); return st; }

        kvs_cand cands[KVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;
        uint64_t seed = 0xC05A019412345678ull;

        if (kind == KVS_FLRW) {
            uint32_t nm = (uint32_t)request->dims[0], nz = (uint32_t)request->dims[1];
            s->flrw_p = bm_cosmo_flrw_params_default(nm, nz);
            if (bm_cosmo_flrw_params_check(&s->flrw_p) != BM_OK) {
                snprintf(message, message_size, "flrw dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bm_b = (uint64_t)nm * 6ull * 4ull;
            uint64_t bz_b = (uint64_t)nz * 4ull;
            uint64_t bd_b = (uint64_t)nm * nz * 8ull * 4ull;
            uint64_t bg_b = (uint64_t)nm * nz * 4ull;
            if (bm_b + bz_b + 3ull * (bd_b + bg_b) > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "flrw exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bm_b);
            s->in1 = kvs_alloc_shared((size_t)bz_b);
            s->o0 = kvs_alloc_shared((size_t)bd_b); s->o1 = kvs_alloc_shared((size_t)bg_b);
            s->b0 = kvs_alloc_shared((size_t)bd_b); s->b1 = kvs_alloc_shared((size_t)bg_b);
            s->ref0 = (float *)malloc((size_t)bd_b); s->ref1 = (float *)malloc((size_t)bg_b);
            s->ref0_n = (size_t)nm * nz * 8u; s->ref1_n = (size_t)nm * nz;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *m = (float *)s->in0.contents, *z = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < nm; i++) {
                m[i * 6u + 0u] = (float)(0.20 + 0.25 * kvs_u01(&seed));
                m[i * 6u + 1u] = (float)(0.55 + 0.25 * kvs_u01(&seed));
                m[i * 6u + 2u] = (i % 3u == 0u) ? 9.0e-5f : 0.0f;
                m[i * 6u + 3u] = (float)(-1.25 + 0.50 * kvs_u01(&seed));
                m[i * 6u + 4u] = (float)(-0.35 + 0.70 * kvs_u01(&seed));
                m[i * 6u + 5u] = (float)(0.62 + 0.14 * kvs_u01(&seed));
            }
            for (uint32_t j = 0u; j < nz; j++) {
                z[j] = 3.0f * (float)j / (float)(nz > 1u ? nz - 1u : 1u);
            }
            kvs_flrw_gcd_10c(s, s->ref0, s->ref1);
            cands[n_cands++] = KC_VFORCE_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(bm_b + bz_b + bd_b + bg_b);
            flops = (double)nm * (double)nz * 420.0;
        } else if (kind == KVS_TRANSIT) {
            uint32_t nm = (uint32_t)request->dims[0], nt = (uint32_t)request->dims[1];
            s->tr_p = bm_cosmo_transit_params_default(nm, nt);
            if (bm_cosmo_transit_params_check(&s->tr_p) != BM_OK) {
                snprintf(message, message_size, "transit dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bm_b = (uint64_t)nm * 12ull * 4ull;
            uint64_t bt_b = (uint64_t)nt * 4ull;
            uint64_t bf_b = (uint64_t)nm * nt * 4ull;
            uint64_t bc_b = (uint64_t)nm * 4ull;
            if (bm_b + 3ull * bt_b + 3ull * (2ull * bf_b + bc_b) > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "transit exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bm_b); s->in1 = kvs_alloc_shared((size_t)bt_b);
            s->in2 = kvs_alloc_shared((size_t)bt_b); s->in3 = kvs_alloc_shared((size_t)bt_b);
            s->o0 = kvs_alloc_shared((size_t)bf_b); s->o1 = kvs_alloc_shared((size_t)bf_b);
            s->o2 = kvs_alloc_shared((size_t)bc_b);
            s->b0 = kvs_alloc_shared((size_t)bf_b); s->b1 = kvs_alloc_shared((size_t)bf_b);
            s->b2 = kvs_alloc_shared((size_t)bc_b);
            s->ref0 = (float *)malloc((size_t)bf_b); s->ref1 = (float *)malloc((size_t)bf_b);
            s->ref2 = (float *)malloc((size_t)bc_b);
            s->ref0_n = (size_t)nm * nt; s->ref1_n = (size_t)nm * nt; s->ref2_n = nm;
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *m = (float *)s->in0.contents, *tm = (float *)s->in1.contents;
            float *of = (float *)s->in2.contents, *os = (float *)s->in3.contents;
            for (uint32_t i = 0u; i < nm; i++) {
                m[i * 12u + 0u] = (float)(-0.05 + 0.10 * kvs_u01(&seed));
                m[i * 12u + 1u] = (float)(2.5 + 6.0 * kvs_u01(&seed));
                m[i * 12u + 2u] = (float)(0.06 + 0.14 * kvs_u01(&seed));
                m[i * 12u + 3u] = (float)(5.0 + 7.0 * kvs_u01(&seed));
                m[i * 12u + 4u] = (float)(0.5 * KVS_PI - 0.04 * kvs_u01(&seed));
                m[i * 12u + 5u] = (float)(0.35 * kvs_u01(&seed));
                m[i * 12u + 6u] = (float)(KVS_TWO_PI * kvs_u01(&seed));
                m[i * 12u + 7u] = (float)(0.20 + 0.30 * kvs_u01(&seed));
                m[i * 12u + 8u] = (float)(0.10 + 0.20 * kvs_u01(&seed));
                m[i * 12u + 9u] = (float)(30.0 + 50.0 * kvs_u01(&seed));
                m[i * 12u + 10u] = (float)(-20.0 + 40.0 * kvs_u01(&seed));
                m[i * 12u + 11u] = (float)(0.98 + 0.04 * kvs_u01(&seed));
            }
            for (uint32_t j = 0u; j < nt; j++) {
                tm[j] = -0.35f + 0.70f * (float)j / (float)(nt > 1u ? nt - 1u : 1u);
                of[j] = 0.996f; os[j] = 0.002f;
            }
            kvs_transit_run_10c(s, 0, s->ref0, s->ref1, s->ref2);
            cands[n_cands++] = KC_VFORCE_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(bm_b + 3ull * bt_b + 2ull * bf_b + bc_b);
            flops = (double)nm * (double)nt * 180.0;
        } else if (kind == KVS_PM3D) {
            uint32_t gn = (uint32_t)request->dims[0], np = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2];
            s->pm_p = bm_cosmo_pm3d_params_default(gn, np, ns, 64.0f, 0.2f, 0.7f);
            if (bm_cosmo_pm3d_params_check(&s->pm_p) != BM_OK) {
                snprintf(message, message_size, "pm3d dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint32_t nh = (gn >> 1u) + 1u;
            uint64_t n3 = (uint64_t)gn * gn * gn;
            uint64_t spec_n = (uint64_t)gn * gn * nh;
            uint64_t bp = (uint64_t)np * 4ull * 4ull;
            uint64_t bv = (uint64_t)np * 3ull * 4ull;
            uint64_t bg = n3 * 4ull, bf4 = n3 * 16ull;
            if (4ull * (bp + bv) + 3ull * bg + 2ull * bf4 + 3ull * spec_n * 4ull > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "pm3d exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bp); s->in1 = kvs_alloc_shared((size_t)bv);
            s->o0 = kvs_alloc_shared((size_t)bp);  s->o1 = kvs_alloc_shared((size_t)bv);
            s->b0 = kvs_alloc_shared((size_t)bp);  s->b1 = kvs_alloc_shared((size_t)bv);
            s->mps_rho = kvs_alloc_shared((size_t)bg);
            s->mps_f4  = kvs_alloc_shared((size_t)bf4);
            s->ref0 = (float *)malloc((size_t)bp); s->ref1 = (float *)malloc((size_t)bv);
            s->ref0_n = (size_t)np * 4u; s->ref1_n = (size_t)np * 3u;
            s->pm_kick = (float *)malloc((size_t)(ns + 1u) * 4u);
            s->pm_drift = (float *)malloc((size_t)ns * 4u);
            s->pm_k1d = (float *)malloc(gn * 4u);
            s->pm_green = (float *)malloc((size_t)spec_n * 4u);
            s->pm_rho = (float *)malloc((size_t)bg);
            s->pm_cre = (float *)malloc((size_t)spec_n * 4u);
            s->pm_cim = (float *)malloc((size_t)spec_n * 4u);
            s->pm_f4  = (float *)malloc((size_t)bf4);
            s->log2n = (vDSP_Length)__builtin_ctz(gn);
            s->vdsp_fft_yz = vDSP_create_fftsetup(s->log2n, kFFTRadix2);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->mps_rho || !s->mps_f4 || !s->ref0 || !s->ref1 || !s->pm_kick ||
                !s->pm_drift || !s->pm_k1d || !s->pm_green || !s->pm_rho ||
                !s->pm_cre || !s->pm_cim || !s->pm_f4 || !s->vdsp_fft_yz) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *pm = (float *)s->in0.contents, *vel = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < np; i++) {
                pm[4u * i + 0u] = (float)(64.0 * kvs_u01(&seed));
                pm[4u * i + 1u] = (float)(64.0 * kvs_u01(&seed));
                pm[4u * i + 2u] = (float)(64.0 * kvs_u01(&seed));
                pm[4u * i + 3u] = (float)(0.8 + 0.4 * kvs_u01(&seed));
                vel[3u * i + 0u] = (float)(0.1 * (kvs_u01(&seed) - 0.5));
                vel[3u * i + 1u] = (float)(0.1 * (kvs_u01(&seed) - 0.5));
                vel[3u * i + 2u] = (float)(0.1 * (kvs_u01(&seed) - 0.5));
            }
            kvs_pm_build_schedule(&s->pm_p, s->pm_kick, s->pm_drift);
            double dx = 64.0 / (double)gn, inv_dx2 = 1.0 / (dx * dx);
            for (uint32_t k = 0u; k < gn; k++) {
                uint32_t km = (k <= (gn >> 1u)) ? k : (gn - k);
                double sn = sin(KVS_PI * (double)km / (double)gn), s2 = sn * sn;
                s->pm_k1d[k] = (float)((4.0 * s2 + (4.0 / 3.0) * s2 * s2) * inv_dx2);
            }
            for (uint32_t kz = 0u; kz < gn; kz++) {
                for (uint32_t ky = 0u; ky < gn; ky++) {
                    for (uint32_t kx = 0u; kx < nh; kx++) {
                        size_t idx = ((size_t)kz * gn + ky) * nh + kx;
                        s->pm_green[idx] = (kx == 0u && ky == 0u && kz == 0u)
                                               ? 0.0f
                                               : (-1.0f / (s->pm_k1d[kx] + s->pm_k1d[ky] + s->pm_k1d[kz]));
                    }
                }
            }
            kvs_pm_cpu_run_10c(s, 0, s->ref0, s->ref1);
            if (kvs_build_mps_pm3d(s)) {
                s->has_mps = 1;
                cands[n_cands++] = KC_MPSG_EXL1;
                cands[n_cands++] = KC_MPSG_EXL0;
                cands[n_cands++] = KC_MPSG_L1;
                cands[n_cands++] = KC_MPSG_L0;
            }
            cands[n_cands++] = KC_VDSP_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(ns + 1u) * (double)(bp + bv + 2ull * bg + bf4);
            flops = (double)(ns + 1u) * (15.0 * (double)n3 * log2((double)gn) + 80.0 * (double)np);
        } else if (kind == KVS_LENSING) {
            uint32_t np = (uint32_t)request->dims[0], nl = (uint32_t)request->dims[1];
            s->ln_p = bm_cosmo_lensing_params_default(np, nl);
            s->ln_p.gamma_ext1 = 0.03f; s->ln_p.gamma_ext2 = -0.02f; s->ln_p.kappa_ext = 0.02f;
            if (bm_cosmo_lensing_params_check(&s->ln_p) != BM_OK) {
                snprintf(message, message_size, "lensing dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bth = (uint64_t)np * 2ull * 4ull, bln = (uint64_t)nl * 8ull * 4ull;
            uint64_t blo = (uint64_t)np * 4ull * 4ull, bda = (uint64_t)np * 4ull;
            if (bth + bln + 3ull * (bth + blo + bda) > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "lensing exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bth); s->in1 = kvs_alloc_shared((size_t)bln);
            s->o0 = kvs_alloc_shared((size_t)bth); s->o1 = kvs_alloc_shared((size_t)blo);
            s->o2 = kvs_alloc_shared((size_t)bda);
            s->b0 = kvs_alloc_shared((size_t)bth); s->b1 = kvs_alloc_shared((size_t)blo);
            s->b2 = kvs_alloc_shared((size_t)bda);
            s->ref0 = (float *)malloc((size_t)bth); s->ref1 = (float *)malloc((size_t)blo);
            s->ref2 = (float *)malloc((size_t)bda);
            s->ref0_n = (size_t)np * 2u; s->ref1_n = (size_t)np * 4u; s->ref2_n = np;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 ||
                !s->b2 || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *th = (float *)s->in0.contents, *ln = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < np; i++) {
                double ang = KVS_TWO_PI * kvs_u01(&seed);
                double rad = 0.35 + 2.8 * kvs_u01(&seed);
                th[2u * i + 0u] = (float)(rad * cos(ang));
                th[2u * i + 1u] = (float)(rad * sin(ang));
            }
            for (uint32_t l = 0u; l < nl; l++) {
                float *L = ln + l * 8u;
                uint32_t tp = l % 3u;
                L[0] = (float)tp;
                L[1] = (float)(-0.8 + 1.6 * kvs_u01(&seed));
                L[2] = (float)(-0.8 + 1.6 * kvs_u01(&seed));
                L[3] = (tp == 2u) ? (float)(0.18 + 0.15 * kvs_u01(&seed))
                                  : (float)(0.30 + 0.35 * kvs_u01(&seed));
                L[4] = (tp == 0u) ? 0.08f : ((tp == 1u) ? (float)(0.62 + 0.28 * kvs_u01(&seed)) : 0.75f);
                L[5] = (float)(KVS_PI * kvs_u01(&seed));
                L[6] = (tp == 1u) ? 0.06f : 0.0f;
                L[7] = 0.0f;
            }
            kvs_lensing_cpu_10c(s, 0, s->ref0, s->ref1, s->ref2);
            if (nl <= 32u && kvs_build_mps_lensing(s)) {
                s->has_mps = 1;
                cands[n_cands++] = KC_MPSG_EXL1;
                cands[n_cands++] = KC_MPSG_EXL0;
                cands[n_cands++] = KC_MPSG_L1;
                cands[n_cands++] = KC_MPSG_L0;
            }
            cands[n_cands++] = KC_VFORCE_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(2ull * bth + bln + blo + bda);
            flops = (double)np * (double)nl * 55.0;
        } else if (kind == KVS_PK_CL) {
            uint32_t nm = (uint32_t)request->dims[0], nk = (uint32_t)request->dims[1];
            uint32_t nell = (uint32_t)request->dims[2];
            uint32_t nb = 3u, nzl = 16u, nr = nell;
            uint32_t npairs = nb * (nb + 1u) / 2u;
            s->pk_p = bm_cosmo_pk_cl_params_default(nm, nk, nell, nb, nzl, nr);
            if (bm_cosmo_pk_cl_params_check(&s->pk_p) != BM_OK) {
                snprintf(message, message_size, "pk_cl dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bm_b = (uint64_t)nm * 8ull * 4ull, bk_b = (uint64_t)nk * 4ull;
            uint64_t bel_b = (uint64_t)nell * 4ull, bzc_b = (uint64_t)nzl * 4ull;
            uint64_t bwk_b = (uint64_t)nb * nzl * 4ull, brg_b = (uint64_t)nr * 4ull;
            uint64_t bpk_b = (uint64_t)nm * nk * 4ull;
            uint64_t bcl_b = (uint64_t)nm * npairs * nell * 4ull;
            uint64_t bxi_b = (uint64_t)nm * 2ull * nr * 4ull;
            if (bm_b + bk_b + bel_b + bzc_b + bwk_b + brg_b + 3ull * (2ull * bpk_b + bcl_b + bxi_b) > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "pk_cl exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bm_b); s->in1 = kvs_alloc_shared((size_t)bk_b);
            s->in2 = kvs_alloc_shared((size_t)bel_b); s->in3 = kvs_alloc_shared((size_t)bzc_b);
            s->in4 = kvs_alloc_shared((size_t)bwk_b); s->in5 = kvs_alloc_shared((size_t)brg_b);
            s->o0 = kvs_alloc_shared((size_t)bpk_b); s->o1 = kvs_alloc_shared((size_t)bpk_b);
            s->o2 = kvs_alloc_shared((size_t)bcl_b); s->o3 = kvs_alloc_shared((size_t)bxi_b);
            s->b0 = kvs_alloc_shared((size_t)bpk_b); s->b1 = kvs_alloc_shared((size_t)bpk_b);
            s->b2 = kvs_alloc_shared((size_t)bcl_b); s->b3 = kvs_alloc_shared((size_t)bxi_b);
            s->mps_aux0 = kvs_alloc_shared((size_t)nm * 16u * 4u);
            s->ref0 = (float *)malloc((size_t)bpk_b); s->ref1 = (float *)malloc((size_t)bpk_b);
            s->ref2 = (float *)malloc((size_t)bcl_b); s->ref3 = (float *)malloc((size_t)bxi_b);
            s->ref0_n = (size_t)nm * nk; s->ref1_n = (size_t)nm * nk;
            s->ref2_n = (size_t)nm * npairs * nell; s->ref3_n = (size_t)nm * 2u * nr;
            s->pk_m0 = (float *)malloc((size_t)nr * nk * 4u);
            s->pk_m2 = (float *)malloc((size_t)nr * nk * 4u);
            s->pk_lnk = (float *)malloc(nk * 4u); s->pk_wlnk = (float *)malloc(nk * 4u);
            s->pk_wth2 = (float *)malloc(nk * 4u); s->pk_wz = (float *)malloc(nzl * 4u);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->in5 ||
                !s->o0 || !s->o1 || !s->o2 || !s->o3 || !s->b0 || !s->b1 || !s->b2 || !s->b3 ||
                !s->mps_aux0 || !s->ref0 || !s->ref1 || !s->ref2 || !s->ref3 ||
                !s->pk_m0 || !s->pk_m2 || !s->pk_lnk || !s->pk_wlnk || !s->pk_wth2 || !s->pk_wz) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *m = (float *)s->in0.contents, *kg = (float *)s->in1.contents;
            float *el = (float *)s->in2.contents, *zc = (float *)s->in3.contents;
            float *wk = (float *)s->in4.contents, *rg = (float *)s->in5.contents;
            for (uint32_t i = 0u; i < nm; i++) {
                m[i * 8u + 0u] = (float)(0.24 + 0.14 * kvs_u01(&seed));
                m[i * 8u + 1u] = (float)(0.040 + 0.015 * kvs_u01(&seed));
                m[i * 8u + 2u] = (float)(0.64 + 0.10 * kvs_u01(&seed));
                m[i * 8u + 3u] = (float)(0.93 + 0.07 * kvs_u01(&seed));
                m[i * 8u + 4u] = (float)(0.75 + 0.12 * kvs_u01(&seed));
                m[i * 8u + 5u] = 2.7255f;
                m[i * 8u + 6u] = (float)(0.6 * kvs_u01(&seed));
                m[i * 8u + 7u] = 1.0f - m[i * 8u + 0u];
            }
            for (uint32_t j = 0u; j < nk; j++) {
                double lg = -3.0 + 4.0 * (double)j / (double)(nk - 1u);
                kg[j] = (float)pow(10.0, lg);
                s->pk_lnk[j] = logf(kg[j]);
                double wt = kvs_wth_d((double)kg[j] * 8.0);
                s->pk_wth2[j] = (float)(wt * wt);
            }
            for (uint32_t j = 0u; j < nk; j++) {
                if (j == 0u) s->pk_wlnk[j] = 0.5f * (s->pk_lnk[1] - s->pk_lnk[0]);
                else if (j + 1u == nk) s->pk_wlnk[j] = 0.5f * (s->pk_lnk[nk - 1u] - s->pk_lnk[nk - 2u]);
                else s->pk_wlnk[j] = 0.5f * (s->pk_lnk[j + 1u] - s->pk_lnk[j - 1u]);
            }
            for (uint32_t l = 0u; l < nell; l++) {
                el[l] = 20.0f * powf(50.0f, (float)l / (float)(nell > 1u ? nell - 1u : 1u));
            }
            for (uint32_t a = 0u; a < nzl; a++) {
                zc[a] = 0.1f + 1.4f * (float)a / (float)(nzl - 1u);
            }
            for (uint32_t a = 0u; a < nzl; a++) {
                if (a == 0u) s->pk_wz[a] = 0.5f * (zc[1] - zc[0]);
                else if (a + 1u == nzl) s->pk_wz[a] = 0.5f * (zc[nzl - 1u] - zc[nzl - 2u]);
                else s->pk_wz[a] = 0.5f * (zc[a + 1u] - zc[a - 1u]);
            }
            for (uint32_t b = 0u; b < nb; b++) {
                float cen = 0.35f + 0.35f * (float)b;
                for (uint32_t a = 0u; a < nzl; a++) {
                    float d = (zc[a] - cen) / 0.22f;
                    wk[b * nzl + a] = expf(-0.5f * d * d);
                }
            }
            for (uint32_t r = 0u; r < nr; r++) {
                rg[r] = 5.0f + 160.0f * (float)r / (float)(nr > 1u ? nr - 1u : 1u);
            }
            const double inv_2pi2 = 1.0 / (2.0 * KVS_PI * KVS_PI);
            for (uint32_t r = 0u; r < nr; r++) {
                double rv = rg[r];
                for (uint32_t j = 0u; j < nk; j++) {
                    double kj = kg[j], base = inv_2pi2 * kj * kj * kj * (double)s->pk_wlnk[j];
                    s->pk_m0[(size_t)r * nk + j] = (float)(base * kvs_j0_d(kj * rv));
                    s->pk_m2[(size_t)r * nk + j] = (float)(base * kvs_j2_d(kj * rv));
                }
            }
            kvs_pk_cpu_10c(s, 0, s->ref0, s->ref1, s->ref2, s->ref3);
            if (kvs_build_mps_pk(s)) {
                s->has_mps = 1;
                cands[n_cands++] = KC_MPSG_EXL1;
                cands[n_cands++] = KC_MPSG_EXL0;
                cands[n_cands++] = KC_MPSG_L1;
                cands[n_cands++] = KC_MPSG_L0;
            }
            cands[n_cands++] = KC_VFORCE_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(bm_b + bk_b + bel_b + bzc_b + bwk_b + brg_b + 2ull * bpk_b + bcl_b + bxi_b);
            flops = (double)nm * ((double)nk * 80.0 + (double)nzl * (double)nell * 25.0 + 4.0 * (double)nk * (double)nr);
        } else {
            // KVS_STELLAR: Models x Steps (with n_mu = 32, n_tau = 32)
            uint32_t nm = (uint32_t)request->dims[0], nst = (uint32_t)request->dims[1];
            uint32_t nmu = 32u;
            s->st_p = bm_cosmo_stellar_params_default(nm, nst, nmu);
            if (bm_cosmo_stellar_params_check(&s->st_p) != BM_OK) {
                snprintf(message, message_size, "stellar dims out of range");
                kvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bm_b = (uint64_t)nm * 8ull * 4ull, bmu_b = (uint64_t)nmu * 4ull;
            uint64_t bin_b = (uint64_t)nm * nmu * 4ull;
            if (bm_b + bmu_b + 3ull * (bm_b + bin_b) > KVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "stellar exceeds 6 GiB cap");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = kvs_alloc_shared((size_t)bm_b); s->in1 = kvs_alloc_shared((size_t)bmu_b);
            s->o0 = kvs_alloc_shared((size_t)bm_b);  s->o1 = kvs_alloc_shared((size_t)bin_b);
            s->b0 = kvs_alloc_shared((size_t)bm_b);  s->b1 = kvs_alloc_shared((size_t)bin_b);
            s->ref0 = (float *)malloc((size_t)bm_b); s->ref1 = (float *)malloc((size_t)bin_b);
            s->ref0_n = (size_t)nm * 8u; s->ref1_n = (size_t)nm * nmu;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory");
                kvs_release(s); return BM_ERR_MEMORY;
            }
            float *m = (float *)s->in0.contents, *mu = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < nm; i++) {
                uint32_t kind_m = i % 5u;
                float *M = m + i * 8u;
                M[0] = (kind_m >= 3u) ? 1.0f : 0.0f;
                M[1] = (kind_m == 0u) ? 1.5f : ((kind_m == 1u) ? 2.5f : 3.0f);
                M[2] = (kind_m == 3u) ? (float)(1.8 + 2.0 * kvs_u01(&seed))
                                      : (float)(4.0 + 8.0 * kvs_u01(&seed));
                M[3] = 2.0f;
                M[4] = (kind_m == 2u) ? 8.5f : 6.0f;
                M[5] = (float)(1.0 + 0.5 * kvs_u01(&seed));
                M[6] = (i % 2u == 0u) ? 0.0f : (float)(0.25 + 0.55 * kvs_u01(&seed));
                M[7] = (float)(1.2 + 0.6 * kvs_u01(&seed));
            }
            for (uint32_t j = 0u; j < nmu; j++) {
                mu[j] = 0.08f + 0.92f * (float)j / (float)(nmu - 1u);
            }
            kvs_stellar_cpu_10c(s, 0, s->ref0, s->ref1);
            cands[n_cands++] = KC_VFORCE_10C;
            cands[n_cands++] = KC_GCD_10C;
            bytes = (double)(2ull * bm_b + bmu_b + bin_b);
            flops = (double)nm * ((double)nst * 95.0 + (double)nmu * 130.0);
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = kvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            kvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) kvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = kvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate; pick fastest passing via shown_4g
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            kvs_cand c = cands[ci];
            bm_status cs = kvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && kvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         kvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < KVS_TRIAL_WARM_NS) {
                    if (kvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[KVS_TRIAL_SAMPLES];
                for (int r = 0; r < KVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = kvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, KVS_TRIAL_SAMPLES, sizeof(double), kvs_cmp_double);
                    med = ts[KVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", kvs_cand_name(c), med);
                double sh = kvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", kvs_cand_name(c));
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
            kvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = kvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base candidate failed: %s",
                     bm_status_str(st));
            kvs_release(s); return st;
        }
        if (request->corrupt == VS_BASE) kvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = kvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Honest 3-call settle after verify (4 total calls <= 4 cap for --cold)
        for (int w = 0; w < 3; w++) (void)kvs_run_ours_once(s);

        pair->state = s;
        pair->sample = kvs_sample;
        pair->release = kvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 kvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
