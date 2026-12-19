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

#include <baremetal/gfd.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define GFD_VS_TRIAL_SAMPLES 5
#define GFD_VS_TRIAL_WARM_NS 8000000ull
#define GFD_VS_SPIN_TIMEOUT_NS 60000000000ull
#define GFD_VS_GCD_PARTS 10u
#define GFD_VS_MAX_MEM_BYTES ((size_t)6u << 30)

typedef enum gfd_vs_case {
    GFD_VS_SHT_FWD = 0,
    GFD_VS_SHT_INV = 1,
    GFD_VS_SWE_STEP = 2,
    GFD_VS_SEMILAG = 3,
    GFD_VS_BAROCLINIC = 4,
    GFD_VS_LETKF = 5,
} gfd_vs_case;

typedef enum gfd_cand_kind {
    GFD_CAND_CPU10 = 0,
    GFD_CAND_CPU10_ALT = 1,
    GFD_CAND_CPU1T = 2,
    GFD_CAND_MPSG = 3,
} gfd_cand_kind;

static id<MTLDevice> g_gfd_dev;
static id<MTLCommandQueue> g_gfd_queue;
static id<MTLSharedEvent> g_gfd_ev;
static uint64_t g_gfd_sig;

static bm_status open_gfd_metal(char *message, size_t message_size)
{
    if (g_gfd_dev != nil) return BM_OK;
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
    g_gfd_dev = dev;
    g_gfd_queue = q;
    g_gfd_ev = ev;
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

static inline uint32_t next_pow2_u32(uint32_t v)
{
    uint32_t p = 1u;
    while (p < v && p < 0x80000000u) p <<= 1u;
    return p;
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

static id<MTLBuffer> new_gfd_shared(size_t bytes)
{
    return [g_gfd_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_gfd(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gfd_sig;
        [cb encodeSignalEvent:g_gfd_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gfd_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > GFD_VS_SPIN_TIMEOUT_NS) {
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

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rng_u(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static int check_f32_vs_f64(const float *got, const double *ref, size_t n,
                            double tol, char *txt, size_t txt_sz)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            snprintf(txt, txt_sz, "non-finite at idx %zu", i);
            return 0;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    double rl = sqrt(num) / (sqrt(den) + 1e-12);
    int ok = isfinite(rl) && (rl <= tol);
    snprintf(txt, txt_sz, "rel_l2=%.3e max_abs=%.3e (%zu elems)", rl, ma, n);
    return ok;
}

// ---------------------------------------------------------------------------
// MPSGraph Step & Candidate Wrappers (L1/L0/exL1/exL0 + .ev, ZERO forLoop)
// ---------------------------------------------------------------------------

@interface BMVsGfdStep : NSObject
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

@implementation BMVsGfdStep
@end

@interface BMVsGfdCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) gfd_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic) MPSGraphOptimization optLevel;
@property(nonatomic, strong) BMVsGfdStep *singleStep;
@property(nonatomic, strong) BMVsGfdStep *preStep;
@property(nonatomic, strong) BMVsGfdStep *stepFirst;
@property(nonatomic, strong) BMVsGfdStep *stepEven;
@property(nonatomic, strong) BMVsGfdStep *stepOdd;
@property(nonatomic, strong) BMVsGfdStep *stepLastEven;
@property(nonatomic, strong) BMVsGfdStep *stepLastOdd;
@property(nonatomic, strong) BMVsGfdStep *postEven;
@property(nonatomic, strong) BMVsGfdStep *postOdd;
@property(nonatomic) uint32_t nSteps;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@end

@implementation BMVsGfdCand
@end

static BMVsGfdStep *compile_gfd_step(
    MPSGraph *g, NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsGfdStep *s = [BMVsGfdStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_gfd_dev];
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

static BMVsGfdStep *clone_gfd_step(
    BMVsGfdStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BMVsGfdStep *s = [BMVsGfdStep new];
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

static void encode_gfd_step(MPSCommandBuffer *mcb, BMVsGfdStep *s)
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
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct gfd_vs_state {
    gfd_vs_case which;
    bm_gpu_gfd *ctx;
    bm_gfd_sht_desc sht_d;
    bm_gfd_swe_desc swe_d;
    bm_gfd_semilag_desc sl_d;
    bm_gfd_baroclinic_desc baro_d;
    bm_gfd_letkf_desc letkf_d;

    // Separate buffers for VS_BASE and VS_OURS (disjoint memory)
    id<MTLBuffer> in0[2];
    id<MTLBuffer> in1[2];
    id<MTLBuffer> in2[2];
    id<MTLBuffer> in3[2];
    id<MTLBuffer> in4[2];
    id<MTLBuffer> out0[2];
    id<MTLBuffer> out1[2];
    id<MTLBuffer> out2[2];
    id<MTLBuffer> out3[2];
    id<MTLBuffer> out4[2];

    // Precomputed zero-malloc Apple Accelerate / GCD / MPSGraph tables & scratch
    FFTSetup vdsp_setup;
    uint32_t vdsp_lg;
    double *gl_mu;
    double *gl_w;
    float *gl_mu_f;
    float *gl_w_f;
    float *gl_inv_s2_f;

    // SHT / SWE Legendre matrices (shared by Accelerate cblas_sgemm & MPSGraph!)
    // Packed rectangular [L+1, n_lh, n_half] for even & odd parities!
    id<MTLBuffer> b_p_even;
    id<MTLBuffer> b_p_odd;
    id<MTLBuffer> b_pw_even; // weighted P * w for fwd
    id<MTLBuffer> b_pw_odd;
    id<MTLBuffer> b_dp_even; // SWE sin(theta)*dP/dtheta
    id<MTLBuffer> b_dp_odd;
    id<MTLBuffer> b_dpw_even;
    id<MTLBuffer> b_dpw_odd;
    uint32_t n_half;
    uint32_t n_lh;

    // Baroclinic precomputed vertical inverse matrices [Nz, Nz] for MPSGraph
    id<MTLBuffer> b_inv_u;
    id<MTLBuffer> b_inv_t;
    id<MTLBuffer> b_cor_f; // Coriolis f(j) [Ny, 1]

    // Zero-malloc host workspaces for Accelerate / GCD baselines
    float *cpu_ws;
    size_t cpu_ws_stride;
    int32_t *iwork;
    size_t iwork_stride;
    float *aux0;
    float *aux1;
    float *aux2;
    float *aux3;
    float *aux4;
    float *aux5;

    NSMutableArray<BMVsGfdCand *> *cands;
    int base_idx;
    int corrupt;
    uint32_t calls;
    double tol;
} gfd_vs_state;

// ---------------------------------------------------------------------------
// Exponent-Rescaled Pure-Double Associated Legendre & Vector Basis
// ---------------------------------------------------------------------------

static void plm_row_scaled_d(uint32_t L, uint32_t m, double mu, double *p_out)
{
    double s = sqrt(fmax(1.0 - mu * mu, 1e-300));
    double lg = -0.5 * log2(4.0 * M_PI);
    for (uint32_t k = 1u; k <= m; k++) {
        lg += 0.5 * log2((2.0 * (double)k + 1.0) / (2.0 * (double)k));
    }
    if (m > 0u) lg += (double)m * log2(s);
    int e = (int)floor((lg + 256.0) / 512.0);
    double p0 = exp2(lg - 512.0 * (double)e);
    p_out[0] = (e == 0) ? p0 : ldexp(p0, 512 * e);
    if (m == L) return;
    double p1 = sqrt(2.0 * (double)m + 3.0) * mu * p0;
    p_out[1] = (e == 0) ? p1 : ldexp(p1, 512 * e);
    for (uint32_t l = m + 2u; l <= L; l++) {
        double ld = (double)l, md = (double)m;
        double a = sqrt((4.0 * ld * ld - 1.0) / (ld * ld - md * md));
        double b = sqrt(((2.0 * ld + 1.0) * ((ld - 1.0) * (ld - 1.0) - md * md)) /
                        ((2.0 * ld - 3.0) * (ld * ld - md * md)));
        double pn = a * mu * p1 - b * p0;
        p0 = p1;
        p1 = pn;
        if (e < 0 && fabs(p1) >= ldexp(1.0, 256)) {
            p0 = ldexp(p0, -512);
            p1 = ldexp(p1, -512);
            e++;
        }
        p_out[l - m] = (e == 0) ? p1 : ldexp(p1, 512 * e);
    }
}

static void build_sht_legendre_tables(gfd_vs_state *st, uint32_t L,
                                      uint32_t n_lat, uint32_t n_lon,
                                      int need_dp)
{
    const uint32_t n_half = (n_lat + 1u) / 2u;
    const uint32_t n_lh = (L + 2u) / 2u;
    st->n_half = n_half;
    st->n_lh = n_lh;
    const size_t t_el = (size_t)(L + 1u) * n_lh * n_half;
    const size_t t_bytes = t_el * sizeof(float);

    st->b_p_even = new_gfd_shared(t_bytes);
    st->b_p_odd = new_gfd_shared(t_bytes);
    st->b_pw_even = new_gfd_shared(t_bytes);
    st->b_pw_odd = new_gfd_shared(t_bytes);
    if (need_dp) {
        st->b_dp_even = new_gfd_shared(t_bytes);
        st->b_dp_odd = new_gfd_shared(t_bytes);
        st->b_dpw_even = new_gfd_shared(t_bytes);
        st->b_dpw_odd = new_gfd_shared(t_bytes);
    }
    if (!st->b_p_even || !st->b_p_odd || !st->b_pw_even || !st->b_pw_odd ||
        (need_dp && (!st->b_dp_even || !st->b_dp_odd || !st->b_dpw_even ||
                     !st->b_dpw_odd))) {
        return;
    }

    float *pe = (float *)st->b_p_even.contents;
    float *po = (float *)st->b_p_odd.contents;
    float *pwe = (float *)st->b_pw_even.contents;
    float *pwo = (float *)st->b_pw_odd.contents;
    float *dpe = need_dp ? (float *)st->b_dp_even.contents : NULL;
    float *dpo = need_dp ? (float *)st->b_dp_odd.contents : NULL;
    float *dpwe = need_dp ? (float *)st->b_dpw_even.contents : NULL;
    float *dpwo = need_dp ? (float *)st->b_dpw_odd.contents : NULL;
    memset(pe, 0, t_bytes);
    memset(po, 0, t_bytes);
    memset(pwe, 0, t_bytes);
    memset(pwo, 0, t_bytes);
    if (need_dp) {
        memset(dpe, 0, t_bytes);
        memset(dpo, 0, t_bytes);
        memset(dpwe, 0, t_bytes);
        memset(dpwo, 0, t_bytes);
    }

    const int is_odd_n = (int)(n_lat & 1u);
    const double dphi = 2.0 * M_PI / (double)n_lon;
    const double *mu = st->gl_mu;
    const double *w = st->gl_w;

    dispatch_apply(L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t m_sz) {
                     uint32_t m = (uint32_t)m_sz;
                     double row[BM_GFD_MAX_LMAX + 2u];
                     for (uint32_t j = 0u; j < n_half; j++) {
                         double mj = mu[j];
                         double wj = w[j] * dphi;
                         if (is_odd_n && j == n_half - 1u) wj *= 0.5;
                         plm_row_scaled_d(L + (need_dp ? 1u : 0u), m, mj, row);
                         for (uint32_t l = m; l <= L; l++) {
                             uint32_t d = l - m;
                             uint32_t k = d >> 1u;
                             double pv = row[d];
                             size_t idx = ((size_t)m * n_lh + k) * n_half + j;
                             if ((d & 1u) == 0u) {
                                 pe[idx] = (float)pv;
                                 pwe[idx] = (float)(pv * wj);
                             } else {
                                 po[idx] = (float)pv;
                                 pwo[idx] = (float)(pv * wj);
                             }
                             if (need_dp) {
                                 double ld = (double)l, md = (double)m;
                                 double dp = 0.0;
                                 if (l > m) {
                                     double c_dn =
                                         sqrt(((2.0 * ld + 1.0) * (ld * ld - md * md)) /
                                              (2.0 * ld - 1.0));
                                     dp = (ld * mj * pv - c_dn * row[d - 1u]);
                                 } else {
                                     dp = ld * mj * pv;
                                 }
                                 // sin(theta)*dP/dtheta = -(1-mu^2)dP/dmu = -dp!
                                 // Parity of sin(theta)*dP/dtheta is OPPOSITE to P_l^m!
                                 double sdp = -dp;
                                 if ((d & 1u) == 0u) {
                                     // l-m even -> sdp is ODD in mu!
                                     dpe[idx] = (float)sdp;
                                     dpwe[idx] = (float)(sdp * wj);
                                 } else {
                                     // l-m odd -> sdp is EVEN in mu!
                                     dpo[idx] = (float)sdp;
                                     dpwo[idx] = (float)(sdp * wj);
                                 }
                             }
                         }
                     }
                   });
}

// ---------------------------------------------------------------------------
// Independent Pure-Double References (Parallelized over 10 Cores)
// ---------------------------------------------------------------------------

static double *compute_ref_sht_fwd_d(const bm_gfd_sht_desc *d,
                                     const double *mu, const double *w,
                                     const float *grid)
{
    const uint32_t B = d->batch, L = d->l_max, Nlat = d->n_lat, Nlon = d->n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = (Nlat + 1u) / 2u;
    const int is_odd = (int)(Nlat & 1u);
    const double dphi = 2.0 * M_PI / (double)Nlon;
    const uint32_t lg = (uint32_t)__builtin_ctz(Nlon);

    double *alm = (double *)calloc((size_t)B * (size_t)ns * 2u, sizeof(double));
    double *fe_all = (double *)calloc((size_t)B * nh * (L + 1u) * 2u, sizeof(double));
    double *fo_all = (double *)calloc((size_t)B * nh * (L + 1u) * 2u, sizeof(double));
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (!alm || !fe_all || !fo_all || !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(alm); free(fe_all); free(fo_all);
        return NULL;
    }

    // 1. Longitude FFTs in double (North & South rows)
    dispatch_apply((size_t)B * nh,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t job) {
                     uint32_t b = (uint32_t)(job / nh);
                     uint32_t j = (uint32_t)(job % nh);
                     uint32_t j_s = Nlat - 1u - j;
                     const float *rn = grid + ((size_t)b * Nlat + j) * Nlon;
                     const float *rs = grid + ((size_t)b * Nlat + j_s) * Nlon;
                     double tr[BM_GFD_MAX_NLON], ti[BM_GFD_MAX_NLON];
                     double buf_r[BM_GFD_MAX_NLON], buf_i[BM_GFD_MAX_NLON];
                     for (uint32_t k = 0u; k < Nlon; k++) {
                         double fn = (double)rn[k];
                         double fs = (is_odd && j == j_s) ? 0.0 : (double)rs[k];
                         tr[k] = fn + fs; // f_even
                         ti[k] = fn - fs; // f_odd
                     }
                     DSPDoubleSplitComplex sc = {tr, ti};
                     DSPDoubleSplitComplex tmp = {buf_r, buf_i};
                     vDSP_fft_ziptD(setup, &sc, 1, &tmp, lg,
                                    kFFTDirection_Forward);
                     double *fe = fe_all + ((size_t)b * nh + j) * (L + 1u) * 2u;
                     double *fo = fo_all + ((size_t)b * nh + j) * (L + 1u) * 2u;
                     for (uint32_t m = 0u; m <= L; m++) {
                         uint32_t mc = (m == 0u) ? 0u : (Nlon - m);
                         double zmr = tr[m], zmi = ti[m];
                         double zcr = tr[mc], zci = ti[mc];
                         fe[2u * m + 0u] = 0.5 * (zmr + zcr);
                         fe[2u * m + 1u] = 0.5 * (zmi - zci);
                         fo[2u * m + 0u] = 0.5 * (zmi + zci);
                         fo[2u * m + 1u] = 0.5 * (zcr - zmr);
                     }
                   });
    vDSP_destroy_fftsetupD(setup);

    // 2. Legendre quadrature in double
    dispatch_apply(L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t m_sz) {
                     uint32_t m = (uint32_t)m_sz;
                     uint64_t m_base = bm_gfd_sht_idx(L, m, m);
                     double row[BM_GFD_MAX_LMAX + 1u];
                     for (uint32_t j = 0u; j < nh; j++) {
                         double wj = w[j] * dphi;
                         if (is_odd && j == nh - 1u) wj *= 0.5;
                         plm_row_scaled_d(L, m, mu[j], row);
                         for (uint32_t b = 0u; b < B; b++) {
                             const double *fe =
                                 fe_all + ((size_t)b * nh + j) * (L + 1u) * 2u + 2u * m;
                             const double *fo =
                                 fo_all + ((size_t)b * nh + j) * (L + 1u) * 2u + 2u * m;
                             double fer = fe[0] * wj, fei = fe[1] * wj;
                             double for_ = fo[0] * wj, foi = fo[1] * wj;
                             double *ao =
                                 alm + ((size_t)b * (size_t)ns + (size_t)m_base) * 2u;
                             for (uint32_t l = m; l <= L; l++) {
                                 uint32_t dd = l - m;
                                 double pv = row[dd];
                                 if ((dd & 1u) == 0u) {
                                     ao[2u * dd + 0u] += pv * fer;
                                     ao[2u * dd + 1u] += (m == 0u) ? 0.0 : pv * fei;
                                 } else {
                                     ao[2u * dd + 0u] += pv * for_;
                                     ao[2u * dd + 1u] += (m == 0u) ? 0.0 : pv * foi;
                                 }
                             }
                         }
                     }
                   });
    free(fe_all);
    free(fo_all);
    return alm;
}

static double *compute_ref_sht_inv_d(const bm_gfd_sht_desc *d,
                                     const double *mu, const float *alm)
{
    const uint32_t B = d->batch, L = d->l_max, Nlat = d->n_lat, Nlon = d->n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = (Nlat + 1u) / 2u;
    const int is_odd = (int)(Nlat & 1u);
    const uint32_t lg = (uint32_t)__builtin_ctz(Nlon);

    double *grid = (double *)calloc((size_t)B * Nlat * Nlon, sizeof(double));
    double *ge_all = (double *)calloc((size_t)B * nh * (L + 1u) * 2u, sizeof(double));
    double *go_all = (double *)calloc((size_t)B * nh * (L + 1u) * 2u, sizeof(double));
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (!grid || !ge_all || !go_all || !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(grid); free(ge_all); free(go_all);
        return NULL;
    }

    // 1. Legendre synthesis in double
    dispatch_apply(L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t m_sz) {
                     uint32_t m = (uint32_t)m_sz;
                     uint64_t m_base = bm_gfd_sht_idx(L, m, m);
                     double row[BM_GFD_MAX_LMAX + 1u];
                     for (uint32_t j = 0u; j < nh; j++) {
                         plm_row_scaled_d(L, m, mu[j], row);
                         for (uint32_t b = 0u; b < B; b++) {
                             const float *ai =
                                 alm + ((size_t)b * (size_t)ns + (size_t)m_base) * 2u;
                             double er = 0.0, ei = 0.0, or_ = 0.0, oi = 0.0;
                             for (uint32_t l = m; l <= L; l++) {
                                 uint32_t dd = l - m;
                                 double pv = row[dd];
                                 double ar = (double)ai[2u * dd];
                                 double am = (m == 0u) ? 0.0 : (double)ai[2u * dd + 1u];
                                 if ((dd & 1u) == 0u) {
                                     er += pv * ar;
                                     ei += pv * am;
                                 } else {
                                     or_ += pv * ar;
                                     oi += pv * am;
                                 }
                             }
                             double *ge =
                                 ge_all + ((size_t)b * nh + j) * (L + 1u) * 2u + 2u * m;
                             double *go =
                                 go_all + ((size_t)b * nh + j) * (L + 1u) * 2u + 2u * m;
                             ge[0] = er; ge[1] = ei;
                             go[0] = or_; go[1] = oi;
                         }
                     }
                   });

    // 2. Inverse longitude FFT in double
    dispatch_apply((size_t)B * nh,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t job) {
                     uint32_t b = (uint32_t)(job / nh);
                     uint32_t j = (uint32_t)(job % nh);
                     uint32_t j_s = Nlat - 1u - j;
                     const double *ge = ge_all + ((size_t)b * nh + j) * (L + 1u) * 2u;
                     const double *go = go_all + ((size_t)b * nh + j) * (L + 1u) * 2u;
                     double tr[BM_GFD_MAX_NLON], ti[BM_GFD_MAX_NLON];
                     double buf_r[BM_GFD_MAX_NLON], buf_i[BM_GFD_MAX_NLON];
                     memset(tr, 0, Nlon * sizeof(double));
                     memset(ti, 0, Nlon * sizeof(double));
                     tr[0] = ge[0];
                     ti[0] = go[0];
                     for (uint32_t m = 1u; m <= L; m++) {
                         double er = ge[2u * m], ei = ge[2u * m + 1u];
                         double or_ = go[2u * m], oi = go[2u * m + 1u];
                         tr[m] = er - oi;
                         ti[m] = ei + or_;
                         tr[Nlon - m] = er + oi;
                         ti[Nlon - m] = or_ - ei;
                     }
                     DSPDoubleSplitComplex sc = {tr, ti};
                     DSPDoubleSplitComplex tmp = {buf_r, buf_i};
                     vDSP_fft_ziptD(setup, &sc, 1, &tmp, lg,
                                    kFFTDirection_Inverse);
                     double *gn = grid + ((size_t)b * Nlat + j) * Nlon;
                     double *gs = grid + ((size_t)b * Nlat + j_s) * Nlon;
                     if (is_odd && j == j_s) {
                         for (uint32_t k = 0u; k < Nlon; k++) gn[k] = tr[k];
                     } else {
                         for (uint32_t k = 0u; k < Nlon; k++) {
                             gn[k] = tr[k] + ti[k];
                             gs[k] = tr[k] - ti[k];
                         }
                     }
                   });
    vDSP_destroy_fftsetupD(setup);
    free(ge_all);
    free(go_all);
    return grid;
}

static int compute_ref_swe_d(const bm_gfd_swe_desc *d, const double *mu,
                             const double *w, const float *zi, const float *di,
                             const float *pi, double **zo_out, double **do_out,
                             double **po_out)
{
    const uint32_t L = d->l_max, Nlat = d->n_lat, Nlon = d->n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = (Nlat + 1u) / 2u;
    const int is_odd = (int)(Nlat & 1u);
    const double R = (double)d->radius, Om = (double)d->omega;
    const double dt = (double)d->dt, dphi = 2.0 * M_PI / (double)Nlon;
    const uint32_t lg = (uint32_t)__builtin_ctz(Nlon);
    const size_t n_grid = (size_t)Nlat * Nlon;
    const size_t n_s2 = (size_t)ns * 2u;

    // Precompute Legendre P & sin*dP/dtheta in double for fast 10-core RK4 ref!
    const size_t p_sz = (size_t)ns * nh;
    double *P = (double *)malloc(p_sz * sizeof(double));
    double *dP = (double *)malloc(p_sz * sizeof(double));
    double *az = (double *)calloc(n_s2, sizeof(double));
    double *ad = (double *)calloc(n_s2, sizeof(double));
    double *ap = (double *)calloc(n_s2, sizeof(double));
    double *tz = (double *)malloc(n_s2 * sizeof(double));
    double *td = (double *)malloc(n_s2 * sizeof(double));
    double *tp = (double *)malloc(n_s2 * sizeof(double));
    double *kz[4], *kd[4], *kp[4];
    for (int s = 0; s < 4; s++) {
        kz[s] = (double *)malloc(n_s2 * sizeof(double));
        kd[s] = (double *)malloc(n_s2 * sizeof(double));
        kp[s] = (double *)malloc(n_s2 * sizeof(double));
    }
    double *gp = (double *)malloc(6u * n_grid * sizeof(double));
    double *ge = (double *)malloc(6u * nh * (L + 1u) * 2u * sizeof(double));
    double *go = (double *)malloc(6u * nh * (L + 1u) * 2u * sizeof(double));
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (!P || !dP || !az || !ad || !ap || !tz || !td || !tp || !gp || !ge ||
        !go || !setup || !kz[3] || !kd[3] || !kp[3]) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(P); free(dP); free(az); free(ad); free(ap); free(tz); free(td);
        free(tp); free(gp); free(ge); free(go);
        for (int s = 0; s < 4; s++) { free(kz[s]); free(kd[s]); free(kp[s]); }
        return 0;
    }

    dispatch_apply(L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t m_sz) {
                     uint32_t m = (uint32_t)m_sz;
                     uint64_t mb = bm_gfd_sht_idx(L, m, m);
                     double row[BM_GFD_MAX_LMAX + 2u];
                     for (uint32_t j = 0u; j < nh; j++) {
                         double mj = mu[j];
                         plm_row_scaled_d(L + 1u, m, mj, row);
                         for (uint32_t l = m; l <= L; l++) {
                             uint32_t dd = l - m;
                             double pv = row[dd];
                             double ld = (double)l, md = (double)m;
                             double dp = ld * mj * pv;
                             if (l > m) {
                                 double c_dn = sqrt(
                                     ((2.0 * ld + 1.0) * (ld * ld - md * md)) /
                                     (2.0 * ld - 1.0));
                                 dp -= c_dn * row[dd - 1u];
                             }
                             P[(mb + dd) * nh + j] = pv;
                             dP[(mb + dd) * nh + j] = -dp;
                         }
                     }
                   });

    // Helper block: forward scalar SHT of 3 grids (zi, di, pi) -> (az, ad, ap)
    {
        const float *ins[3] = {zi, di, pi};
        double *outs[3] = {az, ad, ap};
        for (int f = 0; f < 3; f++) {
            bm_gfd_sht_desc sd = {1u, L, Nlat, Nlon, 0u};
            double *tmp = compute_ref_sht_fwd_d(&sd, mu, w, ins[f]);
            if (!tmp) {
                vDSP_destroy_fftsetupD(setup);
                free(P); free(dP); free(az); free(ad); free(ap); free(tz);
                free(td); free(tp); free(gp); free(ge); free(go);
                for (int s = 0; s < 4; s++) { free(kz[s]); free(kd[s]); free(kp[s]); }
                return 0;
            }
            memcpy(outs[f], tmp, n_s2 * sizeof(double));
            free(tmp);
        }
    }

    // RK4 RHS helper block in pure double
    void (^eval_rhs)(const double *, const double *, const double *, double *,
                     double *, double *) =
        ^(const double *cz, const double *cd, const double *cp, double *rz,
          double *rd, double *rp) {
          // 1. Inverse synthesis of (z, d, phi, U=u*cos, V=v*cos) -> 5 fields
          dispatch_apply(
              L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
              ^(size_t m_sz) {
                uint32_t m = (uint32_t)m_sz;
                uint64_t mb = bm_gfd_sht_idx(L, m, m);
                for (uint32_t j = 0u; j < nh; j++) {
                    double e[5][2] = {{0}}, o[5][2] = {{0}};
                    for (uint32_t l = m; l <= L; l++) {
                        uint32_t dd = l - m;
                        double pv = P[(mb + dd) * nh + j];
                        double dpv = dP[(mb + dd) * nh + j];
                        size_t idx = (size_t)(mb + dd) * 2u;
                        double zr = cz[idx], zm = (m == 0u) ? 0.0 : cz[idx + 1u];
                        double dr = cd[idx], dm = (m == 0u) ? 0.0 : cd[idx + 1u];
                        double pr = cp[idx], pm = (m == 0u) ? 0.0 : cp[idx + 1u];
                        double inv_ll = (l > 0u) ? (-R * R / ((double)l * (l + 1u))) : 0.0;
                        double psr = inv_ll * zr, psm = inv_ll * zm;
                        double chr = inv_ll * dr, chm = inv_ll * dm;
                        double invR = 1.0 / R;
                        // U = u*cos = (im*chi)/R - (sin*dP/dtheta * psi)/R
                        // V = v*cos = (im*psi)/R + (sin*dP/dtheta * chi)/R
                        // Note: i * m * (a + ib) = (-m*b) + i*(m*a)
                        double ur_p = -((double)m * chm) * invR;
                        double um_p = ((double)m * chr) * invR;
                        double vr_p = -((double)m * psm) * invR;
                        double vm_p = ((double)m * psr) * invR;
                        double ur_d = -psr * invR;
                        double um_d = -psm * invR;
                        double vr_d = chr * invR;
                        double vm_d = chm * invR;
                        if ((dd & 1u) == 0u) {
                            e[0][0] += pv * zr; e[0][1] += pv * zm;
                            e[1][0] += pv * dr; e[1][1] += pv * dm;
                            e[2][0] += pv * pr; e[2][1] += pv * pm;
                            e[3][0] += pv * ur_p; e[3][1] += pv * um_p;
                            e[4][0] += pv * vr_p; e[4][1] += pv * vm_p;
                            o[3][0] += dpv * ur_d; o[3][1] += dpv * um_d;
                            o[4][0] += dpv * vr_d; o[4][1] += dpv * vm_d;
                        } else {
                            o[0][0] += pv * zr; o[0][1] += pv * zm;
                            o[1][0] += pv * dr; o[1][1] += pv * dm;
                            o[2][0] += pv * pr; o[2][1] += pv * pm;
                            o[3][0] += pv * ur_p; o[3][1] += pv * um_p;
                            o[4][0] += pv * vr_p; o[4][1] += pv * vm_p;
                            e[3][0] += dpv * ur_d; e[3][1] += dpv * um_d;
                            e[4][0] += dpv * vr_d; e[4][1] += dpv * vm_d;
                        }
                    }
                    for (int f = 0; f < 5; f++) {
                        size_t off = (((size_t)f * nh + j) * (L + 1u) + m) * 2u;
                        ge[off] = e[f][0]; ge[off + 1u] = e[f][1];
                        go[off] = o[f][0]; go[off + 1u] = o[f][1];
                    }
                }
              });

          // 2. Inverse longitude FFTs for 5 fields -> physical space
          dispatch_apply(
              5u * nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
              ^(size_t job) {
                uint32_t f = (uint32_t)(job / nh);
                uint32_t j = (uint32_t)(job % nh);
                uint32_t js = Nlat - 1u - j;
                const double *fe = ge + ((size_t)f * nh + j) * (L + 1u) * 2u;
                const double *fo = go + ((size_t)f * nh + j) * (L + 1u) * 2u;
                double tr[BM_GFD_MAX_NLON], ti[BM_GFD_MAX_NLON];
                double br[BM_GFD_MAX_NLON], bi[BM_GFD_MAX_NLON];
                memset(tr, 0, Nlon * sizeof(double));
                memset(ti, 0, Nlon * sizeof(double));
                tr[0] = fe[0]; ti[0] = fo[0];
                for (uint32_t m = 1u; m <= L; m++) {
                    double er = fe[2u * m], ei = fe[2u * m + 1u];
                    double or_ = fo[2u * m], oi = fo[2u * m + 1u];
                    tr[m] = er - oi; ti[m] = ei + or_;
                    tr[Nlon - m] = er + oi; ti[Nlon - m] = or_ - ei;
                }
                DSPDoubleSplitComplex sc = {tr, ti}, tmp = {br, bi};
                vDSP_fft_ziptD(setup, &sc, 1, &tmp, lg, kFFTDirection_Inverse);
                double *gn = gp + ((size_t)f * Nlat + j) * Nlon;
                double *gs = gp + ((size_t)f * Nlat + js) * Nlon;
                if (is_odd && j == js) {
                    for (uint32_t k = 0u; k < Nlon; k++) gn[k] = tr[k];
                } else {
                    for (uint32_t k = 0u; k < Nlon; k++) {
                        gn[k] = tr[k] + ti[k];
                        gs[k] = tr[k] - ti[k];
                    }
                }
              });

          // 3. Nonlinear physical products & forward longitude FFTs (5 fluxes:
          //    A = eta*U/c^2, B = eta*V/c^2, C = phi*U/c^2, D = phi*V/c^2, E = phi + 0.5*(U^2+V^2)/c^2)
          dispatch_apply(
              nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
              ^(size_t j_sz) {
                uint32_t j = (uint32_t)j_sz;
                uint32_t js = Nlat - 1u - j;
                double c2 = 1.0 - mu[j] * mu[j];
                double inv_c2 = 1.0 / c2;
                double fn_cor = 2.0 * Om * mu[j];
                double fs_cor = -fn_cor;
                double fl_n[5][BM_GFD_MAX_NLON], fl_s[5][BM_GFD_MAX_NLON];
                for (uint32_t k = 0u; k < Nlon; k++) {
                    size_t on = (size_t)j * Nlon + k;
                    size_t os = (size_t)js * Nlon + k;
                    double zn = gp[0u * n_grid + on], pn = gp[2u * n_grid + on];
                    double Un = gp[3u * n_grid + on], Vn = gp[4u * n_grid + on];
                    double en = zn + fn_cor;
                    fl_n[0][k] = en * Un * inv_c2;
                    fl_n[1][k] = en * Vn * inv_c2;
                    fl_n[2][k] = pn * Un * inv_c2;
                    fl_n[3][k] = pn * Vn * inv_c2;
                    fl_n[4][k] = pn + 0.5 * (Un * Un + Vn * Vn) * inv_c2;
                    if (!(is_odd && j == js)) {
                        double zs = gp[0u * n_grid + os], ps = gp[2u * n_grid + os];
                        double Us = gp[3u * n_grid + os], Vs = gp[4u * n_grid + os];
                        double es = zs + fs_cor;
                        fl_s[0][k] = es * Us * inv_c2;
                        fl_s[1][k] = es * Vs * inv_c2;
                        fl_s[2][k] = ps * Us * inv_c2;
                        fl_s[3][k] = ps * Vs * inv_c2;
                        fl_s[4][k] = ps + 0.5 * (Us * Us + Vs * Vs) * inv_c2;
                    } else {
                        for (int f = 0; f < 5; f++) fl_s[f][k] = 0.0;
                    }
                }
                double tr[BM_GFD_MAX_NLON], ti[BM_GFD_MAX_NLON];
                double br[BM_GFD_MAX_NLON], bi[BM_GFD_MAX_NLON];
                for (int f = 0; f < 5; f++) {
                    for (uint32_t k = 0u; k < Nlon; k++) {
                        tr[k] = fl_n[f][k] + fl_s[f][k];
                        ti[k] = fl_n[f][k] - fl_s[f][k];
                    }
                    DSPDoubleSplitComplex sc = {tr, ti}, tmp = {br, bi};
                    vDSP_fft_ziptD(setup, &sc, 1, &tmp, lg,
                                   kFFTDirection_Forward);
                    double *fe = ge + ((size_t)f * nh + j) * (L + 1u) * 2u;
                    double *fo = go + ((size_t)f * nh + j) * (L + 1u) * 2u;
                    for (uint32_t m = 0u; m <= L; m++) {
                        uint32_t mc = (m == 0u) ? 0u : (Nlon - m);
                        double zmr = tr[m], zmi = ti[m];
                        double zcr = tr[mc], zci = ti[mc];
                        fe[2u * m] = 0.5 * (zmr + zcr);
                        fe[2u * m + 1u] = 0.5 * (zmi - zci);
                        fo[2u * m] = 0.5 * (zmi + zci);
                        fo[2u * m + 1u] = 0.5 * (zcr - zmr);
                    }
                }
              });

          // 4. Forward divergence/curl/Laplacian spectral tendencies
          dispatch_apply(
              L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
              ^(size_t m_sz) {
                uint32_t m = (uint32_t)m_sz;
                uint64_t mb = bm_gfd_sht_idx(L, m, m);
                double invR = 1.0 / R;
                for (uint32_t l = m; l <= L; l++) {
                    uint32_t dd = l - m;
                    double A_r = 0.0, A_i = 0.0, B_r = 0.0, B_i = 0.0;
                    double C_r = 0.0, C_i = 0.0, D_r = 0.0, D_i = 0.0;
                    double E_r = 0.0, E_i = 0.0;
                    double Bd_r = 0.0, Bd_i = 0.0, Ad_r = 0.0, Ad_i = 0.0;
                    double Dd_r = 0.0, Dd_i = 0.0;
                    for (uint32_t j = 0u; j < nh; j++) {
                        double wj = w[j] * dphi;
                        if (is_odd && j == nh - 1u) wj *= 0.5;
                        double pv = P[(mb + dd) * nh + j] * wj;
                        double dpv = dP[(mb + dd) * nh + j] * wj;
                        const double *sp = ((dd & 1u) == 0u) ? ge : go;
                        const double *op = ((dd & 1u) == 0u) ? go : ge;
                        size_t o0 = (((size_t)0u * nh + j) * (L + 1u) + m) * 2u;
                        size_t o1 = (((size_t)1u * nh + j) * (L + 1u) + m) * 2u;
                        size_t o2 = (((size_t)2u * nh + j) * (L + 1u) + m) * 2u;
                        size_t o3 = (((size_t)3u * nh + j) * (L + 1u) + m) * 2u;
                        size_t o4 = (((size_t)4u * nh + j) * (L + 1u) + m) * 2u;
                        A_r += pv * sp[o0]; A_i += pv * sp[o0 + 1u];
                        B_r += pv * sp[o1]; B_i += pv * sp[o1 + 1u];
                        C_r += pv * sp[o2]; C_i += pv * sp[o2 + 1u];
                        E_r += pv * sp[o4]; E_i += pv * sp[o4 + 1u];
                        Ad_r += dpv * op[o0]; Ad_i += dpv * op[o0 + 1u];
                        Bd_r += dpv * op[o1]; Bd_i += dpv * op[o1 + 1u];
                        Dd_r += dpv * op[o3]; Dd_i += dpv * op[o3 + 1u];
                        (void)D_r; (void)D_i;
                    }
                    // dz/dt = -(im/R)*A + (1/R)*dP_int(B) -> note div(A,B):
                    // int (1/(R*c^2))(dA/dlam + c*dB/dphi) Y* = (im/R)*A_lm + (1/R)*int(B * sin*dP/dtheta)
                    // Wait: int d(B*cos)/dmu * P dmu = -int B * (1-mu^2) dP/dmu dmu = +int B * (sin*dP/dtheta) dmu!
                    // dz/dt = -div(A, B) = -((im/R)*A + (1/R)*Bd)
                    // dd/dt = curl(A, B) - nabla^2 E = ((im/R)*B - (1/R)*Ad) + (l(l+1)/R^2)*E
                    // dp/dt = -div(C, D) = -((im/R)*C + (1/R)*Dd)
                    double imA_r = -(double)m * A_i, imA_i = (double)m * A_r;
                    double imB_r = -(double)m * B_i, imB_i = (double)m * B_r;
                    double imC_r = -(double)m * C_i, imC_i = (double)m * C_r;
                    double ll = (double)l * (l + 1u) * invR * invR;
                    size_t idx = (size_t)(mb + dd) * 2u;
                    rz[idx] = (-imA_r + Bd_r) * invR;
                    rz[idx + 1u] = (m == 0u) ? 0.0 : (-imA_i + Bd_i) * invR;
                    rd[idx] = (imB_r + Ad_r) * invR + ll * E_r;
                    rd[idx + 1u] = (m == 0u) ? 0.0 : ((imB_i + Ad_i) * invR + ll * E_i);
                    rp[idx] = (-imC_r + Dd_r) * invR;
                    rp[idx + 1u] = (m == 0u) ? 0.0 : (-imC_i + Dd_i) * invR;
                }
              });
        };

    // Advance n_steps with classic RK4
    for (uint32_t stp = 0u; stp < d->n_steps; stp++) {
        eval_rhs(az, ad, ap, kz[0], kd[0], kp[0]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + 0.5 * dt * kz[0][i];
            td[i] = ad[i] + 0.5 * dt * kd[0][i];
            tp[i] = ap[i] + 0.5 * dt * kp[0][i];
        }
        eval_rhs(tz, td, tp, kz[1], kd[1], kp[1]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + 0.5 * dt * kz[1][i];
            td[i] = ad[i] + 0.5 * dt * kd[1][i];
            tp[i] = ap[i] + 0.5 * dt * kp[1][i];
        }
        eval_rhs(tz, td, tp, kz[2], kd[2], kp[2]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + dt * kz[2][i];
            td[i] = ad[i] + dt * kd[2][i];
            tp[i] = ap[i] + dt * kp[2][i];
        }
        eval_rhs(tz, td, tp, kz[3], kd[3], kp[3]);
        const double c6 = dt / 6.0;
        for (size_t i = 0u; i < n_s2; i++) {
            az[i] += c6 * (kz[0][i] + 2.0 * kz[1][i] + 2.0 * kz[2][i] + kz[3][i]);
            ad[i] += c6 * (kd[0][i] + 2.0 * kd[1][i] + 2.0 * kd[2][i] + kd[3][i]);
            ap[i] += c6 * (kp[0][i] + 2.0 * kp[1][i] + 2.0 * kp[2][i] + kp[3][i]);
        }
    }

    // Final inverse transform (az, ad, ap) -> (zo, do, po) directly in double using P!
    double *zo = (double *)calloc(n_grid, sizeof(double));
    double *doo = (double *)calloc(n_grid, sizeof(double));
    double *po = (double *)calloc(n_grid, sizeof(double));
    if (!zo || !doo || !po) {
        free(zo); free(doo); free(po);
        vDSP_destroy_fftsetupD(setup);
        free(P); free(dP); free(az); free(ad); free(ap); free(tz); free(td);
        free(tp); free(gp); free(ge); free(go);
        for (int s = 0; s < 4; s++) { free(kz[s]); free(kd[s]); free(kp[s]); }
        return 0;
    }
    const double *fins_arr[3] = {az, ad, ap};
    double *fouts_arr[3] = {zo, doo, po};
    const double *const *fins = fins_arr;
    double *const *fouts = fouts_arr;
    dispatch_apply(L + 1u, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t m_sz) {
                     uint32_t m = (uint32_t)m_sz;
                     uint64_t mb = bm_gfd_sht_idx(L, m, m);
                     for (uint32_t j = 0u; j < nh; j++) {
                         for (int f = 0; f < 3; f++) {
                             double er = 0.0, ei = 0.0, or_ = 0.0, oi = 0.0;
                             for (uint32_t l = m; l <= L; l++) {
                                 uint32_t dd = l - m;
                                 double pv = P[(mb + dd) * nh + j];
                                 size_t idx = (size_t)(mb + dd) * 2u;
                                 double ar = fins[f][idx];
                                 double am = (m == 0u) ? 0.0 : fins[f][idx + 1u];
                                 if ((dd & 1u) == 0u) { er += pv * ar; ei += pv * am; }
                                 else { or_ += pv * ar; oi += pv * am; }
                             }
                             size_t off = (((size_t)f * nh + j) * (L + 1u) + m) * 2u;
                             ge[off] = er; ge[off + 1u] = ei;
                             go[off] = or_; go[off + 1u] = oi;
                         }
                     }
                   });
    dispatch_apply(3u * nh, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t job) {
                     uint32_t f = (uint32_t)(job / nh);
                     uint32_t j = (uint32_t)(job % nh);
                     uint32_t js = Nlat - 1u - j;
                     const double *fe = ge + ((size_t)f * nh + j) * (L + 1u) * 2u;
                     const double *fo = go + ((size_t)f * nh + j) * (L + 1u) * 2u;
                     double tr[BM_GFD_MAX_NLON], ti[BM_GFD_MAX_NLON];
                     double br[BM_GFD_MAX_NLON], bi[BM_GFD_MAX_NLON];
                     memset(tr, 0, Nlon * sizeof(double));
                     memset(ti, 0, Nlon * sizeof(double));
                     tr[0] = fe[0]; ti[0] = fo[0];
                     for (uint32_t m = 1u; m <= L; m++) {
                         double er = fe[2u * m], ei = fe[2u * m + 1u];
                         double or_ = fo[2u * m], oi = fo[2u * m + 1u];
                         tr[m] = er - oi; ti[m] = ei + or_;
                         tr[Nlon - m] = er + oi; ti[Nlon - m] = or_ - ei;
                     }
                     DSPDoubleSplitComplex sc = {tr, ti}, tmp = {br, bi};
                     vDSP_fft_ziptD(setup, &sc, 1, &tmp, lg, kFFTDirection_Inverse);
                     double *gn = fouts[f] + (size_t)j * Nlon;
                     double *gs = fouts[f] + (size_t)js * Nlon;
                     if (is_odd && j == js) {
                         for (uint32_t k = 0u; k < Nlon; k++) gn[k] = tr[k];
                     } else {
                         for (uint32_t k = 0u; k < Nlon; k++) {
                             gn[k] = tr[k] + ti[k];
                             gs[k] = tr[k] - ti[k];
                         }
                     }
                   });

    vDSP_destroy_fftsetupD(setup);
    free(P); free(dP); free(az); free(ad); free(ap); free(tz); free(td);
    free(tp); free(gp); free(ge); free(go);
    for (int s = 0; s < 4; s++) { free(kz[s]); free(kd[s]); free(kp[s]); }
    *zo_out = zo; *do_out = doo; *po_out = po;
    return 1;
}

static inline int32_t bc_idx_d(int32_t i, uint32_t n, bm_gfd_bc bc)
{
    if (bc == BM_GFD_BC_PERIODIC) {
        int32_t r = i % (int32_t)n;
        return r < 0 ? r + (int32_t)n : r;
    }
    if (i < 0) return 0;
    if (i >= (int32_t)n) return (int32_t)n - 1;
    return i;
}

static inline double bc_coord_d(double x, uint32_t n, bm_gfd_bc bc)
{
    if (bc == BM_GFD_BC_PERIODIC) {
        double dn = (double)n;
        double r = x - floor(x / dn) * dn;
        return r >= dn ? 0.0 : r;
    }
    if (x < 0.0) return 0.0;
    if (x > (double)(n - 1u)) return (double)(n - 1u);
    return x;
}

static double trilin_f32_d(const float *f, uint32_t nz, uint32_t ny,
                           uint32_t nx, bm_gfd_bc bx, bm_gfd_bc by,
                           bm_gfd_bc bz, double x, double y, double z)
{
    x = bc_coord_d(x, nx, bx);
    y = bc_coord_d(y, ny, by);
    z = bc_coord_d(z, nz, bz);
    int32_t ix = (int32_t)floor(x), iy = (int32_t)floor(y), iz = (int32_t)floor(z);
    double fx = x - (double)ix, fy = y - (double)iy, fz = z - (double)iz;
    int32_t x0 = bc_idx_d(ix, nx, bx), x1 = bc_idx_d(ix + 1, nx, bx);
    int32_t y0 = bc_idx_d(iy, ny, by), y1 = bc_idx_d(iy + 1, ny, by);
    int32_t z0 = bc_idx_d(iz, nz, bz), z1 = bc_idx_d(iz + 1, nz, bz);
    double c00 = (1.0 - fx) * f[((size_t)z0 * ny + (size_t)y0) * nx + (size_t)x0] +
                 fx * f[((size_t)z0 * ny + (size_t)y0) * nx + (size_t)x1];
    double c10 = (1.0 - fx) * f[((size_t)z0 * ny + (size_t)y1) * nx + (size_t)x0] +
                 fx * f[((size_t)z0 * ny + (size_t)y1) * nx + (size_t)x1];
    double c01 = (1.0 - fx) * f[((size_t)z1 * ny + (size_t)y0) * nx + (size_t)x0] +
                 fx * f[((size_t)z1 * ny + (size_t)y0) * nx + (size_t)x1];
    double c11 = (1.0 - fx) * f[((size_t)z1 * ny + (size_t)y1) * nx + (size_t)x0] +
                 fx * f[((size_t)z1 * ny + (size_t)y1) * nx + (size_t)x1];
    return (1.0 - fz) * ((1.0 - fy) * c00 + fy * c10) +
           fz * ((1.0 - fy) * c01 + fy * c11);
}

static inline void cr_w_d(double t, double w[4])
{
    double t2 = t * t, t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] = 1.0 - 2.5 * t2 + 1.5 * t3;
    w[2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
}

static double *compute_ref_semilag_d(const bm_gfd_semilag_desc *d,
                                     const float *q_in, const float *u,
                                     const float *v, const float *w)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n = (size_t)nz * ny * nx;
    double *cur = (double *)malloc(n * sizeof(double));
    double *nxt = (double *)malloc(n * sizeof(double));
    if (!cur || !nxt) { free(cur); free(nxt); return NULL; }
    for (size_t i = 0u; i < n; i++) cur[i] = (double)q_in[i];
    const double sdx = (double)d->dt / (double)d->dx;
    const double sdy = (double)d->dt / (double)d->dy;
    const double sdz = (double)d->dt / (double)d->dz;
    const int qm = (d->flags & BM_GFD_FLAG_QUASIMONOTONE) != 0u;

    for (uint32_t stp = 0u; stp < d->n_steps; stp++) {
        const double *src = cur;
        double *dst = nxt;
        dispatch_apply(
            nz, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t k_sz) {
              uint32_t k = (uint32_t)k_sz;
              for (uint32_t j = 0u; j < ny; j++) {
                  for (uint32_t i = 0u; i < nx; i++) {
                      size_t idx = ((size_t)k * ny + j) * nx + i;
                      double xm = (double)i - 0.5 * sdx * (double)u[idx];
                      double ym = (double)j - 0.5 * sdy * (double)v[idx];
                      double zm = (double)k - 0.5 * sdz * (double)w[idx];
                      double um = trilin_f32_d(u, nz, ny, nx, d->bc_x, d->bc_y,
                                               d->bc_z, xm, ym, zm);
                      double vm = trilin_f32_d(v, nz, ny, nx, d->bc_x, d->bc_y,
                                               d->bc_z, xm, ym, zm);
                      double wm = trilin_f32_d(w, nz, ny, nx, d->bc_x, d->bc_y,
                                               d->bc_z, xm, ym, zm);
                      xm = (double)i - 0.5 * sdx * um;
                      ym = (double)j - 0.5 * sdy * vm;
                      zm = (double)k - 0.5 * sdz * wm;
                      um = trilin_f32_d(u, nz, ny, nx, d->bc_x, d->bc_y,
                                        d->bc_z, xm, ym, zm);
                      vm = trilin_f32_d(v, nz, ny, nx, d->bc_x, d->bc_y,
                                        d->bc_z, xm, ym, zm);
                      wm = trilin_f32_d(w, nz, ny, nx, d->bc_x, d->bc_y,
                                        d->bc_z, xm, ym, zm);
                      double xd = bc_coord_d((double)i - sdx * um, nx, d->bc_x);
                      double yd = bc_coord_d((double)j - sdy * vm, ny, d->bc_y);
                      double zd = bc_coord_d((double)k - sdz * wm, nz, d->bc_z);
                      int32_t ix = (int32_t)floor(xd), iy = (int32_t)floor(yd),
                              iz = (int32_t)floor(zd);
                      if (d->bc_x == BM_GFD_BC_CLAMP && ix > (int32_t)nx - 2) ix = (int32_t)nx - 2;
                      if (d->bc_y == BM_GFD_BC_CLAMP && iy > (int32_t)ny - 2) iy = (int32_t)ny - 2;
                      if (d->bc_z == BM_GFD_BC_CLAMP && iz > (int32_t)nz - 2) iz = (int32_t)nz - 2;
                      double wx[4], wy[4], wz[4];
                      cr_w_d(xd - (double)ix, wx);
                      cr_w_d(yd - (double)iy, wy);
                      cr_w_d(zd - (double)iz, wz);
                      int32_t xs[4], ys[4], zs[4];
                      for (int t = 0; t < 4; t++) {
                          xs[t] = bc_idx_d(ix - 1 + t, nx, d->bc_x);
                          ys[t] = bc_idx_d(iy - 1 + t, ny, d->bc_y);
                          zs[t] = bc_idx_d(iz - 1 + t, nz, d->bc_z);
                      }
                      double val = 0.0, qmin = DBL_MAX, qmax = -DBL_MAX;
                      for (int a = 0; a < 4; a++) {
                          double sy = 0.0;
                          for (int b = 0; b < 4; b++) {
                              const double *row =
                                  src + ((size_t)zs[a] * ny + (size_t)ys[b]) * nx;
                              double sx = wx[0] * row[xs[0]] + wx[1] * row[xs[1]] +
                                          wx[2] * row[xs[2]] + wx[3] * row[xs[3]];
                              sy += wy[b] * sx;
                              if (qm && (a == 1 || a == 2) && (b == 1 || b == 2)) {
                                  double v1 = row[xs[1]], v2 = row[xs[2]];
                                  if (v1 < qmin) qmin = v1;
                                  if (v1 > qmax) qmax = v1;
                                  if (v2 < qmin) qmin = v2;
                                  if (v2 > qmax) qmax = v2;
                              }
                          }
                          val += wz[a] * sy;
                      }
                      if (qm) val = fmin(fmax(val, qmin), qmax);
                      dst[idx] = val;
                  }
              }
            });
        double *sw = cur; cur = nxt; nxt = sw;
    }
    free(nxt);
    return cur;
}

static int compute_ref_baroclinic_d(const bm_gfd_baroclinic_desc *d,
                                    const float *ui, const float *vi,
                                    const float *ti, const float *ei,
                                    double **uo_out, double **vo_out,
                                    double **to_out, double **eo_out)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
    double *u0 = (double *)malloc(n3 * sizeof(double));
    double *v0 = (double *)malloc(n3 * sizeof(double));
    double *t0 = (double *)malloc(n3 * sizeof(double));
    double *e0 = (double *)malloc(n2 * sizeof(double));
    double *u1 = (double *)malloc(n3 * sizeof(double));
    double *v1 = (double *)malloc(n3 * sizeof(double));
    double *t1 = (double *)malloc(n3 * sizeof(double));
    double *e1 = (double *)malloc(n2 * sizeof(double));
    double *p = (double *)malloc(n3 * sizeof(double));
    double *w = (double *)malloc(n3 * sizeof(double));
    if (!u0 || !v0 || !t0 || !e0 || !u1 || !v1 || !t1 || !e1 || !p || !w) {
        free(u0); free(v0); free(t0); free(e0);
        free(u1); free(v1); free(t1); free(e1); free(p); free(w);
        return 0;
    }
    for (size_t i = 0u; i < n3; i++) {
        u0[i] = (double)ui[i]; v0[i] = (double)vi[i]; t0[i] = (double)ti[i];
    }
    for (size_t i = 0u; i < n2; i++) e0[i] = (double)ei[i];

    const double dt = (double)d->dt, dx = (double)d->dx, dy = (double)d->dy,
                 dz = (double)d->dz;
    const double inv_dx = 1.0 / dx, inv_dy = 1.0 / dy, inv_dz = 1.0 / dz;
    const double inv_dx2 = inv_dx * inv_dx, inv_dy2 = inv_dy * inv_dy;
    const double g = (double)d->gravity, f0 = (double)d->f0,
                 beta = (double)d->beta;
    const double ga = g * (double)d->alpha_t, nuh = (double)d->nu_h;
    const double au = dt * (double)d->nu_v / (dz * dz);
    const double at = dt * (double)d->kappa_v / (dz * dz);
    const int lin = (d->flags & BM_GFD_FLAG_BARO_LINEAR) != 0u;

    for (uint32_t stp = 0u; stp < d->n_steps; stp++) {
        // 1. Bottom-up continuity w, forward free-surface eta, downward hydrostatic phi
        dispatch_apply(
            ny, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t j_sz) {
              uint32_t j = (uint32_t)j_sz;
              uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
              for (uint32_t i = 0u; i < nx; i++) {
                  uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                  size_t c = (size_t)j * nx + i;
                  double wup = 0.0;
                  for (int kk = (int)nz - 1; kk >= 0; kk--) {
                      size_t zo = (size_t)kk * n2;
                      w[zo + c] = wup;
                      double divh = (u0[zo + c] - u0[zo + (size_t)j * nx + im]) * inv_dx +
                                    (v0[zo + c] - v0[zo + (size_t)jm * nx + i]) * inv_dy;
                      wup -= dz * divh;
                  }
                  e1[c] = e0[c] + dt * wup;
                  double pc = g * e1[c] - 0.5 * ga * dz * t0[c];
                  p[c] = pc;
                  for (uint32_t k = 1u; k < nz; k++) {
                      pc -= 0.5 * ga * dz * (t0[(size_t)(k - 1u) * n2 + c] + t0[(size_t)k * n2 + c]);
                      p[(size_t)k * n2 + c] = pc;
                  }
              }
            });

        // 2. Horizontal tendencies + conservative vertical tracer flux + Thomas solve
        dispatch_apply(
            ny, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t j_sz) {
              uint32_t j = (uint32_t)j_sz;
              uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
              uint32_t jp = (j + 1u == ny) ? 0u : (j + 1u);
              double fj = f0 + beta * ((double)j - 0.5 * (double)(ny - 1u)) * dy;
              double fj_v = f0 + beta * ((double)j + 0.5 - 0.5 * (double)(ny - 1u)) * dy;
              double cu[BM_GFD_MAX_BARO_NZ], du[BM_GFD_MAX_BARO_NZ];
              double cv[BM_GFD_MAX_BARO_NZ], dv[BM_GFD_MAX_BARO_NZ];
              double ct[BM_GFD_MAX_BARO_NZ], dtv[BM_GFD_MAX_BARO_NZ];
              for (uint32_t i = 0u; i < nx; i++) {
                  uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                  uint32_t ip = (i + 1u == nx) ? 0u : (i + 1u);
                  for (uint32_t k = 0u; k < nz; k++) {
                      size_t base = (size_t)k * n2;
                      size_t c = base + (size_t)j * nx + i;
                      size_t cl = base + (size_t)j * nx + im;
                      size_t cr = base + (size_t)j * nx + ip;
                      size_t cd = base + (size_t)jm * nx + i;
                      size_t cu_i = base + (size_t)jp * nx + i;
                      double uc = u0[c], vc = v0[c], tc = t0[c];
                      double v_at_u =
                          0.25 * (v0[c] + v0[cr] + v0[cd] + v0[base + (size_t)jm * nx + ip]);
                      double u_at_v =
                          0.25 * (u0[c] + u0[cl] + u0[cu_i] + u0[base + (size_t)jp * nx + im]);
                      double adv_u = 0.0, adv_v = 0.0, adv_t = 0.0;
                      if (!lin) {
                          adv_u = uc * (u0[cr] - u0[cl]) * (0.5 * inv_dx) +
                                  v_at_u * (u0[cu_i] - u0[cd]) * (0.5 * inv_dy);
                          adv_v = u_at_v * (v0[cr] - v0[cl]) * (0.5 * inv_dx) +
                                  vc * (v0[cu_i] - v0[cd]) * (0.5 * inv_dy);
                          double fx_r = uc * 0.5 * (tc + t0[cr]);
                          double fx_l = u0[cl] * 0.5 * (t0[cl] + tc);
                          double fy_u = vc * 0.5 * (tc + t0[cu_i]);
                          double fy_d = v0[cd] * 0.5 * (t0[cd] + tc);
                          double fzt = (k > 0u) ? (w[(size_t)(k - 1u) * n2 + (size_t)j * nx + i] *
                                                   0.5 * (t0[(size_t)(k - 1u) * n2 + (size_t)j * nx + i] + tc))
                                                : 0.0;
                          double fzb = (k + 1u < nz) ? (w[c] * 0.5 * (tc + t0[(size_t)(k + 1u) * n2 + (size_t)j * nx + i]))
                                                     : 0.0;
                          adv_t = (fx_r - fx_l) * inv_dx + (fy_u - fy_d) * inv_dy - (fzb - fzt) * inv_dz;
                      }
                      double lap_u = (u0[cr] - 2.0 * uc + u0[cl]) * inv_dx2 +
                                     (u0[cu_i] - 2.0 * uc + u0[cd]) * inv_dy2;
                      double lap_v = (v0[cr] - 2.0 * vc + v0[cl]) * inv_dx2 +
                                     (v0[cu_i] - 2.0 * vc + v0[cd]) * inv_dy2;
                      double lap_t = (t0[cr] - 2.0 * tc + t0[cl]) * inv_dx2 +
                                     (t0[cu_i] - 2.0 * tc + t0[cd]) * inv_dy2;
                      double ru = uc + dt * (-adv_u + fj * v_at_u - (p[cr] - p[c]) * inv_dx + nuh * lap_u);
                      double rv = vc + dt * (-adv_v - fj_v * u_at_v - (p[cu_i] - p[c]) * inv_dy + nuh * lap_v);
                      double rt = tc + dt * (-adv_t + nuh * lap_t);
                      double bu = 1.0 + ((k == 0u || k + 1u == nz) ? au : 2.0 * au);
                      double bt = 1.0 + ((k == 0u || k + 1u == nz) ? at : 2.0 * at);
                      if (k == 0u) {
                          cu[0] = -au / bu; du[0] = ru / bu;
                          cv[0] = -au / bu; dv[0] = rv / bu;
                          ct[0] = -at / bt; dtv[0] = rt / bt;
                      } else {
                          double dn_u = bu + au * cu[k - 1u];
                          cu[k] = (k + 1u < nz) ? (-au / dn_u) : 0.0;
                          du[k] = (ru + au * du[k - 1u]) / dn_u;
                          double dn_v = bu + au * cv[k - 1u];
                          cv[k] = (k + 1u < nz) ? (-au / dn_v) : 0.0;
                          dv[k] = (rv + au * dv[k - 1u]) / dn_v;
                          double dn_t = bt + at * ct[k - 1u];
                          ct[k] = (k + 1u < nz) ? (-at / dn_t) : 0.0;
                          dtv[k] = (rt + at * dtv[k - 1u]) / dn_t;
                      }
                  }
                  double xu = du[nz - 1u], xv = dv[nz - 1u], xt = dtv[nz - 1u];
                  u1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xu;
                  v1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xv;
                  t1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xt;
                  for (int k = (int)nz - 2; k >= 0; k--) {
                      xu = du[k] - cu[k] * xu;
                      xv = dv[k] - cv[k] * xv;
                      xt = dtv[k] - ct[k] * xt;
                      u1[(size_t)k * n2 + (size_t)j * nx + i] = xu;
                      v1[(size_t)k * n2 + (size_t)j * nx + i] = xv;
                      t1[(size_t)k * n2 + (size_t)j * nx + i] = xt;
                  }
              }
            });

        double *sw;
        sw = u0; u0 = u1; u1 = sw;
        sw = v0; v0 = v1; v1 = sw;
        sw = t0; t0 = t1; t1 = sw;
        sw = e0; e0 = e1; e1 = sw;
    }

    free(u1); free(v1); free(t1); free(e1); free(p); free(w);
    *uo_out = u0; *vo_out = v0; *to_out = t0; *eo_out = e0;
    return 1;
}

static int compute_ref_letkf_d(const bm_gfd_letkf_desc *d, const float *xb,
                               const float *yb, const float *yo,
                               const float *rv, const float *od,
                               double **xa_out, double **xam_out)
{
    const uint32_t G = d->n_grid, S = d->n_state, K = d->k_ens, O = d->n_obs;
    const size_t xsz = (size_t)G * S * K, msz = (size_t)G * S;
    double *xa = (double *)malloc(xsz * sizeof(double));
    double *xam = (double *)malloc(msz * sizeof(double));
    if (!xa || !xam) { free(xa); free(xam); return 0; }
    const double alpha = (double)(K - 1u) / (double)d->inflation;
    const double inv_k = 1.0 / (double)K;
    const double inv_c = (od != NULL && d->loc_radius > 0.0f)
                             ? (1.0 / (double)d->loc_radius)
                             : 0.0;

    __block _Atomic int lapack_failed = 0;
    dispatch_apply(
        GFD_VS_GCD_PARTS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t part) {
          uint32_t g0 = (uint32_t)(((uint64_t)part * G) / GFD_VS_GCD_PARTS);
          uint32_t g1 = (uint32_t)(((uint64_t)(part + 1u) * G) / GFD_VS_GCD_PARTS);
          double Yb[BM_GFD_MAX_LETKF_OBS * BM_GFD_MAX_LETKF_K];
          double C[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_OBS];
          double A[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];
          double w[BM_GFD_MAX_LETKF_K], rhs[BM_GFD_MAX_LETKF_K];
          double wbar[BM_GFD_MAX_LETKF_K];
          double Wa[BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];
          double work[1u + 6u * BM_GFD_MAX_LETKF_K +
                      2u * BM_GFD_MAX_LETKF_K * BM_GFD_MAX_LETKF_K];
          int32_t iwork[3u + 5u * BM_GFD_MAX_LETKF_K];
          int32_t lwork = (int32_t)(sizeof(work) / sizeof(work[0]));
          int32_t liwork = (int32_t)(sizeof(iwork) / sizeof(iwork[0]));
          for (uint32_t g = g0; g < g1; g++) {
              double dy[BM_GFD_MAX_LETKF_OBS];
              for (uint32_t o = 0u; o < O; o++) {
                  const float *yr = yb + ((size_t)g * O + o) * K;
                  double ym = 0.0;
                  for (uint32_t k = 0u; k < K; k++) ym += (double)yr[k];
                  ym *= inv_k;
                  dy[o] = (double)yo[(size_t)g * O + o] - ym;
                  double loc = (od != NULL)
                                   ? bm_gfd_gaspari_cohn_f64(
                                         fabs((double)od[(size_t)g * O + o]) * inv_c)
                                   : 1.0;
                  double inv_r = loc / (double)rv[(size_t)g * O + o];
                  for (uint32_t k = 0u; k < K; k++) {
                      double dv = (double)yr[k] - ym;
                      Yb[o * K + k] = dv;
                      C[k * O + o] = dv * inv_r;
                  }
              }
              // Column-major A for LAPACK dsyevd_ (symmetric, so col==row!)
              for (uint32_t i = 0u; i < K; i++) {
                  double r = 0.0;
                  for (uint32_t o = 0u; o < O; o++) r += C[i * O + o] * dy[o];
                  rhs[i] = r;
                  for (uint32_t j = 0u; j < K; j++) {
                      double s = (i == j) ? alpha : 0.0;
                      for (uint32_t o = 0u; o < O; o++) {
                          s += C[i * O + o] * Yb[o * K + j];
                      }
                      A[j * K + i] = s; // col j, row i
                  }
              }
              char jobz = 'V', uplo = 'U';
              int32_t kn = (int32_t)K, info = 0;
              dsyevd_(&jobz, &uplo, &kn, A, &kn, w, work, &lwork, iwork,
                      &liwork, &info);
              if (info != 0) {
                  __c11_atomic_store(&lapack_failed, 1, __ATOMIC_RELAXED);
                  return;
              }
              // Column j of A is eigenvector u_j (A[j*K + i] = U[i, j])
              double ur[BM_GFD_MAX_LETKF_K];
              for (uint32_t j = 0u; j < K; j++) {
                  double inv_lam = 1.0 / fmax(w[j], 1e-12);
                  double dot = 0.0;
                  for (uint32_t i = 0u; i < K; i++) dot += A[j * K + i] * rhs[i];
                  ur[j] = dot * inv_lam;
              }
              for (uint32_t i = 0u; i < K; i++) {
                  double wb = 0.0;
                  for (uint32_t j = 0u; j < K; j++) wb += A[j * K + i] * ur[j];
                  wbar[i] = wb;
              }
              for (uint32_t p = 0u; p < K; p++) {
                  for (uint32_t q = 0u; q < K; q++) {
                      double acc = 0.0;
                      for (uint32_t j = 0u; j < K; j++) {
                          double s = sqrt((double)(K - 1u) / fmax(w[j], 1e-12));
                          acc += A[j * K + p] * s * A[j * K + q];
                      }
                      Wa[p * K + q] = acc;
                  }
              }
              for (uint32_t s = 0u; s < S; s++) {
                  const float *xr = xb + ((size_t)g * S + s) * K;
                  double xm = 0.0;
                  for (uint32_t k = 0u; k < K; k++) xm += (double)xr[k];
                  xm *= inv_k;
                  double xp[BM_GFD_MAX_LETKF_K];
                  double xam_v = xm;
                  for (uint32_t k = 0u; k < K; k++) {
                      xp[k] = (double)xr[k] - xm;
                      xam_v += xp[k] * wbar[k];
                  }
                  xam[(size_t)g * S + s] = xam_v;
                  double *xo = xa + ((size_t)g * S + s) * K;
                  for (uint32_t q = 0u; q < K; q++) {
                      double acc = xam_v;
                      for (uint32_t p = 0u; p < K; p++) acc += xp[p] * Wa[p * K + q];
                      xo[q] = acc;
                  }
              }
          }
        });
    if (__c11_atomic_load(&lapack_failed, __ATOMIC_RELAXED) != 0) {
        free(xa);
        free(xam);
        return 0;
    }
    *xa_out = xa;
    *xam_out = xam;
    return 1;
}

// ---------------------------------------------------------------------------
// Zero-Malloc Apple Accelerate / 10-Core GCD CPU Baselines
// ---------------------------------------------------------------------------

static void run_cpu_sht_fwd(gfd_vs_state *st, int multi)
{
    const uint32_t B = st->sht_d.batch, L = st->sht_d.l_max;
    const uint32_t Nlat = st->sht_d.n_lat, Nlon = st->sht_d.n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const int is_odd = (int)(Nlat & 1u);
    const float *grid = (const float *)st->in0[VS_BASE].contents;
    float *alm_out = (float *)st->out0[VS_BASE].contents;
    const float *pwe = (const float *)st->b_pw_even.contents;
    const float *pwo = (const float *)st->b_pw_odd.contents;
    float *fe_t = st->aux0; // [L+1, nh, 2*B]
    float *fo_t = st->aux1; // [L+1, nh, 2*B]
    const uint32_t lg = st->vdsp_lg;
    const FFTSetup setup = st->vdsp_setup;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;

    // 1. Packed North/South longitude FFT via Accelerate vDSP_fft_zipt
    void (^fft_part)(size_t) = ^(size_t part) {
      size_t total = (size_t)B * nh;
      size_t t0 = (part * total) / parts;
      size_t t1 = ((part + 1u) * total) / parts;
      float *ws = st->cpu_ws + part * st->cpu_ws_stride;
      float *tr = ws;
      float *ti = ws + Nlon;
      float *br = ws + 2u * Nlon;
      float *bi = ws + 3u * Nlon;
      for (size_t job = t0; job < t1; job++) {
          uint32_t b = (uint32_t)(job / nh);
          uint32_t j = (uint32_t)(job % nh);
          uint32_t js = Nlat - 1u - j;
          const float *rn = grid + ((size_t)b * Nlat + j) * Nlon;
          const float *rs = grid + ((size_t)b * Nlat + js) * Nlon;
          if (is_odd && j == js) {
              memcpy(tr, rn, Nlon * sizeof(float));
              memset(ti, 0, Nlon * sizeof(float));
          } else {
              for (uint32_t k = 0u; k < Nlon; k++) {
                  float fn = rn[k], fs = rs[k];
                  tr[k] = fn + fs;
                  ti[k] = fn - fs;
              }
          }
          DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
          vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Forward);
          for (uint32_t m = 0u; m <= L; m++) {
              uint32_t mc = (m == 0u) ? 0u : (Nlon - m);
              float zmr = tr[m], zmi = ti[m], zcr = tr[mc], zci = ti[mc];
              size_t off = (((size_t)m * nh + j) * B + b) * 2u;
              fe_t[off + 0u] = 0.5f * (zmr + zcr);
              fe_t[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (zmi - zci);
              fo_t[off + 0u] = 0.5f * (zmi + zci);
              fo_t[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (zcr - zmr);
          }
      }
    };
    if (multi) {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       fft_part);
    } else {
        fft_part(0u);
    }

    // 2. Legendre transform via Accelerate cblas_sgemm per m
    void (^leg_part)(size_t) = ^(size_t part) {
      float *ws = st->cpu_ws + part * st->cpu_ws_stride;
      float *ce = ws;
      float *co = ws + (size_t)nlh * 2u * B;
      for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
          uint32_t n_l = L - m + 1u;
          uint32_t ne = (n_l + 1u) >> 1u;
          uint32_t no = n_l >> 1u;
          uint64_t mb = bm_gfd_sht_idx(L, m, m);
          const float *Ae = pwe + (size_t)m * nlh * nh;
          const float *Ao = pwo + (size_t)m * nlh * nh;
          const float *Be = fe_t + (size_t)m * nh * 2u * B;
          const float *Bo = fo_t + (size_t)m * nh * 2u * B;
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ne,
                      (int)(2u * B), (int)nh, 1.0f, Ae, (int)nh, Be,
                      (int)(2u * B), 0.0f, ce, (int)(2u * B));
          if (no > 0u) {
              cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)no,
                          (int)(2u * B), (int)nh, 1.0f, Ao, (int)nh, Bo,
                          (int)(2u * B), 0.0f, co, (int)(2u * B));
          }
          for (uint32_t b = 0u; b < B; b++) {
              float *dst = alm_out + ((size_t)b * (size_t)ns + (size_t)mb) * 2u;
              for (uint32_t k = 0u; k < ne; k++) {
                  dst[(2u * k) * 2u + 0u] = ce[(size_t)k * 2u * B + 2u * b];
                  dst[(2u * k) * 2u + 1u] =
                      (m == 0u) ? 0.0f : ce[(size_t)k * 2u * B + 2u * b + 1u];
              }
              for (uint32_t k = 0u; k < no; k++) {
                  dst[(2u * k + 1u) * 2u + 0u] = co[(size_t)k * 2u * B + 2u * b];
                  dst[(2u * k + 1u) * 2u + 1u] =
                      (m == 0u) ? 0.0f : co[(size_t)k * 2u * B + 2u * b + 1u];
              }
          }
      }
    };
    if (multi) {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       leg_part);
    } else {
        leg_part(0u);
    }
}

static void run_cpu_sht_inv(gfd_vs_state *st, int multi)
{
    const uint32_t B = st->sht_d.batch, L = st->sht_d.l_max;
    const uint32_t Nlat = st->sht_d.n_lat, Nlon = st->sht_d.n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const int is_odd = (int)(Nlat & 1u);
    const float *alm_in = (const float *)st->in0[VS_BASE].contents;
    float *grid_out = (float *)st->out0[VS_BASE].contents;
    const float *pe = (const float *)st->b_p_even.contents;
    const float *po = (const float *)st->b_p_odd.contents;
    float *ge_t = st->aux0; // [L+1, nh, 2*B]
    float *go_t = st->aux1; // [L+1, nh, 2*B]
    const uint32_t lg = st->vdsp_lg;
    const FFTSetup setup = st->vdsp_setup;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;

    // 1. Legendre synthesis via Accelerate cblas_sgemm per m
    void (^leg_part)(size_t) = ^(size_t part) {
      float *ws = st->cpu_ws + part * st->cpu_ws_stride;
      float *ae = ws;
      float *ao = ws + (size_t)nlh * 2u * B;
      for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
          uint32_t n_l = L - m + 1u;
          uint32_t ne = (n_l + 1u) >> 1u;
          uint32_t no = n_l >> 1u;
          uint64_t mb = bm_gfd_sht_idx(L, m, m);
          for (uint32_t b = 0u; b < B; b++) {
              const float *src =
                  alm_in + ((size_t)b * (size_t)ns + (size_t)mb) * 2u;
              for (uint32_t k = 0u; k < ne; k++) {
                  ae[(size_t)k * 2u * B + 2u * b] = src[(2u * k) * 2u];
                  ae[(size_t)k * 2u * B + 2u * b + 1u] =
                      (m == 0u) ? 0.0f : src[(2u * k) * 2u + 1u];
              }
              for (uint32_t k = 0u; k < no; k++) {
                  ao[(size_t)k * 2u * B + 2u * b] = src[(2u * k + 1u) * 2u];
                  ao[(size_t)k * 2u * B + 2u * b + 1u] =
                      (m == 0u) ? 0.0f : src[(2u * k + 1u) * 2u + 1u];
              }
          }
          const float *Pe = pe + (size_t)m * nlh * nh;
          const float *Po = po + (size_t)m * nlh * nh;
          float *Ge = ge_t + (size_t)m * nh * 2u * B;
          float *Go = go_t + (size_t)m * nh * 2u * B;
          cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                      (int)(2u * B), (int)ne, 1.0f, Pe, (int)nh, ae,
                      (int)(2u * B), 0.0f, Ge, (int)(2u * B));
          if (no > 0u) {
              cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                          (int)(2u * B), (int)no, 1.0f, Po, (int)nh, ao,
                          (int)(2u * B), 0.0f, Go, (int)(2u * B));
          } else {
              memset(Go, 0, (size_t)nh * 2u * B * sizeof(float));
          }
      }
    };
    if (multi) {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       leg_part);
    } else {
        leg_part(0u);
    }

    // 2. Inverse longitude FFT via Accelerate vDSP_fft_zipt
    void (^fft_part)(size_t) = ^(size_t part) {
      size_t total = (size_t)B * nh;
      size_t t0 = (part * total) / parts;
      size_t t1 = ((part + 1u) * total) / parts;
      float *ws = st->cpu_ws + part * st->cpu_ws_stride;
      float *tr = ws;
      float *ti = ws + Nlon;
      float *br = ws + 2u * Nlon;
      float *bi = ws + 3u * Nlon;
      for (size_t job = t0; job < t1; job++) {
          uint32_t b = (uint32_t)(job / nh);
          uint32_t j = (uint32_t)(job % nh);
          uint32_t js = Nlat - 1u - j;
          memset(tr, 0, Nlon * sizeof(float));
          memset(ti, 0, Nlon * sizeof(float));
          size_t o0 = ((size_t)j * B + b) * 2u;
          tr[0] = ge_t[o0];
          ti[0] = go_t[o0];
          for (uint32_t m = 1u; m <= L; m++) {
              size_t off = (((size_t)m * nh + j) * B + b) * 2u;
              float er = ge_t[off], ei = ge_t[off + 1u];
              float or_ = go_t[off], oi = go_t[off + 1u];
              tr[m] = er - oi;
              ti[m] = ei + or_;
              tr[Nlon - m] = er + oi;
              ti[Nlon - m] = or_ - ei;
          }
          DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
          vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Inverse);
          float *gn = grid_out + ((size_t)b * Nlat + j) * Nlon;
          float *gs = grid_out + ((size_t)b * Nlat + js) * Nlon;
          if (is_odd && j == js) {
              memcpy(gn, tr, Nlon * sizeof(float));
          } else {
              for (uint32_t k = 0u; k < Nlon; k++) {
                  gn[k] = tr[k] + ti[k];
                  gs[k] = tr[k] - ti[k];
              }
          }
      }
    };
    if (multi) {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       fft_part);
    } else {
        fft_part(0u);
    }
}

static void run_cpu_swe_step(gfd_vs_state *st, int multi)
{
    const uint32_t L = st->swe_d.l_max, Nlat = st->swe_d.n_lat,
                   Nlon = st->swe_d.n_lon;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const int is_odd = (int)(Nlat & 1u);
    const size_t n_grid = (size_t)Nlat * Nlon, n_s2 = (size_t)ns * 2u;
    const float R = st->swe_d.radius, invR = 1.0f / R, Om = st->swe_d.omega;
    const float dt = st->swe_d.dt;
    const uint32_t lg = st->vdsp_lg;
    const FFTSetup setup = st->vdsp_setup;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;

    const float *pe = (const float *)st->b_p_even.contents;
    const float *po = (const float *)st->b_p_odd.contents;
    const float *pwe = (const float *)st->b_pw_even.contents;
    const float *pwo = (const float *)st->b_pw_odd.contents;
    const float *dpe = (const float *)st->b_dp_even.contents;
    const float *dpo = (const float *)st->b_dp_odd.contents;
    const float *dpwe = (const float *)st->b_dpw_even.contents;
    const float *dpwo = (const float *)st->b_dpw_odd.contents;
    const float *mu = st->gl_mu_f;
    const float *inv_s2 = st->gl_inv_s2_f;

    // Pre-allocated scratch layout inside aux0..aux5:
    // aux0: ge [L+1, nh, 10] (5 fields x 2 re/im)
    // aux1: go [L+1, nh, 10]
    // aux2: gp [5 * n_grid]
    // aux3: spec state [3*n_s2 (cur) + 3*n_s2 (tmp) + 12*n_s2 (k0..k3)]
    float *ge = st->aux0;
    float *go = st->aux1;
    float *gp = st->aux2;
    float *az = st->aux3;
    float *ad = az + n_s2;
    float *ap = ad + n_s2;
    float *tz = ap + n_s2;
    float *td = tz + n_s2;
    float *tp = td + n_s2;
    float *rk_z[4], *rk_d[4], *rk_p[4];
    float *rk_base = tp + n_s2;
    for (int s = 0; s < 4; s++) {
        rk_z[s] = rk_base + (size_t)(3 * s + 0) * n_s2;
        rk_d[s] = rk_base + (size_t)(3 * s + 1) * n_s2;
        rk_p[s] = rk_base + (size_t)(3 * s + 2) * n_s2;
    }

    // 1. Forward SHT of initial (z, d, phi)
    {
        const float *ins_arr[3] = {(const float *)st->in0[VS_BASE].contents,
                                   (const float *)st->in1[VS_BASE].contents,
                                   (const float *)st->in2[VS_BASE].contents};
        const float *const *ins = ins_arr;
        void (^init_fft)(size_t) = ^(size_t part) {
          float *ws = st->cpu_ws + part * st->cpu_ws_stride;
          float *tr = ws, *ti = ws + Nlon, *br = ws + 2u * Nlon, *bi = ws + 3u * Nlon;
          for (uint32_t j = (uint32_t)part; j < nh; j += parts) {
              uint32_t js = Nlat - 1u - j;
              for (int f = 0; f < 3; f++) {
                  const float *rn = ins[f] + (size_t)j * Nlon;
                  const float *rs = ins[f] + (size_t)js * Nlon;
                  if (is_odd && j == js) {
                      memcpy(tr, rn, Nlon * sizeof(float));
                      memset(ti, 0, Nlon * sizeof(float));
                  } else {
                      for (uint32_t k = 0u; k < Nlon; k++) {
                          tr[k] = rn[k] + rs[k];
                          ti[k] = rn[k] - rs[k];
                      }
                  }
                  DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
                  vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Forward);
                  for (uint32_t m = 0u; m <= L; m++) {
                      uint32_t mc = (m == 0u) ? 0u : (Nlon - m);
                      size_t off = (((size_t)m * nh + j) * 3u + (size_t)f) * 2u;
                      ge[off] = 0.5f * (tr[m] + tr[mc]);
                      ge[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (ti[m] - ti[mc]);
                      go[off] = 0.5f * (ti[m] + ti[mc]);
                      go[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (tr[mc] - tr[m]);
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), init_fft);
        else init_fft(0u);

        void (^init_leg)(size_t) = ^(size_t part) {
          float *ws = st->cpu_ws + part * st->cpu_ws_stride;
          float *ce = ws, *co = ws + (size_t)nlh * 6u;
          float *outs[3] = {az, ad, ap};
          for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
              uint32_t nl = L - m + 1u, ne = (nl + 1u) >> 1u, no = nl >> 1u;
              uint64_t mb = bm_gfd_sht_idx(L, m, m);
              cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ne, 6,
                          (int)nh, 1.0f, pwe + (size_t)m * nlh * nh, (int)nh,
                          ge + (size_t)m * nh * 6u, 6, 0.0f, ce, 6);
              if (no > 0u) {
                  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)no,
                              6, (int)nh, 1.0f, pwo + (size_t)m * nlh * nh,
                              (int)nh, go + (size_t)m * nh * 6u, 6, 0.0f, co, 6);
              }
              for (int f = 0; f < 3; f++) {
                  float *dst = outs[f] + (size_t)mb * 2u;
                  for (uint32_t k = 0u; k < ne; k++) {
                      dst[(2u * k) * 2u] = ce[k * 6u + 2u * f];
                      dst[(2u * k) * 2u + 1u] = (m == 0u) ? 0.0f : ce[k * 6u + 2u * f + 1u];
                  }
                  for (uint32_t k = 0u; k < no; k++) {
                      dst[(2u * k + 1u) * 2u] = co[k * 6u + 2u * f];
                      dst[(2u * k + 1u) * 2u + 1u] = (m == 0u) ? 0.0f : co[k * 6u + 2u * f + 1u];
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), init_leg);
        else init_leg(0u);
    }

    // RK4 RHS using Accelerate cblas_sgemm + vDSP_fft_zipt
    void (^eval_rhs)(const float *, const float *, const float *, float *,
                     float *, float *) =
        ^(const float *cz, const float *cd, const float *cp, float *rz,
          float *rd, float *rp) {
          // 1. Inverse Legendre for (z, d, p, U, V) [5 fields -> 10 cols]
          void (^inv_leg)(size_t) = ^(size_t part) {
            float *ws = st->cpu_ws + part * st->cpu_ws_stride;
            float *ae = ws;
            float *ao = ae + (size_t)nlh * 10u;
            float *de = ao + (size_t)nlh * 10u;
            float *do_ = de + (size_t)nlh * 4u;
            for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
                uint32_t nl = L - m + 1u, ne = (nl + 1u) >> 1u, no = nl >> 1u;
                uint64_t mb = bm_gfd_sht_idx(L, m, m);
                for (uint32_t k = 0u; k < ne; k++) {
                    uint32_t l = m + 2u * k;
                    size_t idx = ((size_t)mb + 2u * k) * 2u;
                    float zr = cz[idx], zm = (m == 0u) ? 0.0f : cz[idx + 1u];
                    float dr = cd[idx], dm = (m == 0u) ? 0.0f : cd[idx + 1u];
                    float pr = cp[idx], pm = (m == 0u) ? 0.0f : cp[idx + 1u];
                    float inv_ll = (l > 0u) ? (-R * R / ((float)l * (float)(l + 1u))) : 0.0f;
                    float psr = inv_ll * zr, psm = inv_ll * zm;
                    float chr = inv_ll * dr, chm = inv_ll * dm;
                    float *r = ae + k * 10u;
                    r[0] = zr; r[1] = zm; r[2] = dr; r[3] = dm; r[4] = pr; r[5] = pm;
                    r[6] = -((float)m * chm) * invR; r[7] = ((float)m * chr) * invR;
                    r[8] = -((float)m * psm) * invR; r[9] = ((float)m * psr) * invR;
                    float *drw = de + k * 4u;
                    drw[0] = -psr * invR; drw[1] = -psm * invR;
                    drw[2] = chr * invR; drw[3] = chm * invR;
                }
                for (uint32_t k = 0u; k < no; k++) {
                    uint32_t l = m + 2u * k + 1u;
                    size_t idx = ((size_t)mb + 2u * k + 1u) * 2u;
                    float zr = cz[idx], zm = (m == 0u) ? 0.0f : cz[idx + 1u];
                    float dr = cd[idx], dm = (m == 0u) ? 0.0f : cd[idx + 1u];
                    float pr = cp[idx], pm = (m == 0u) ? 0.0f : cp[idx + 1u];
                    float inv_ll = (l > 0u) ? (-R * R / ((float)l * (float)(l + 1u))) : 0.0f;
                    float psr = inv_ll * zr, psm = inv_ll * zm;
                    float chr = inv_ll * dr, chm = inv_ll * dm;
                    float *r = ao + k * 10u;
                    r[0] = zr; r[1] = zm; r[2] = dr; r[3] = dm; r[4] = pr; r[5] = pm;
                    r[6] = -((float)m * chm) * invR; r[7] = ((float)m * chr) * invR;
                    r[8] = -((float)m * psm) * invR; r[9] = ((float)m * psr) * invR;
                    float *drw = do_ + k * 4u;
                    drw[0] = -psr * invR; drw[1] = -psm * invR;
                    drw[2] = chr * invR; drw[3] = chm * invR;
                }
                float *Ge = ge + (size_t)m * nh * 10u;
                float *Go = go + (size_t)m * nh * 10u;
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                            10, (int)ne, 1.0f, pe + (size_t)m * nlh * nh,
                            (int)nh, ae, 10, 0.0f, Ge, 10);
                if (no > 0u) {
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                                10, (int)no, 1.0f, po + (size_t)m * nlh * nh,
                                (int)nh, ao, 10, 0.0f, Go, 10);
                    // Add dP_odd (even parity!) into Ge cols 6..9
                    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                                4, (int)no, 1.0f, dpo + (size_t)m * nlh * nh,
                                (int)nh, do_, 4, 1.0f, Ge + 6, 10);
                } else {
                    memset(Go, 0, (size_t)nh * 10u * sizeof(float));
                }
                // Add dP_even (odd parity!) into Go cols 6..9
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                            4, (int)ne, 1.0f, dpe + (size_t)m * nlh * nh,
                            (int)nh, de, 4, 1.0f, Go + 6, 10);
            }
          };
          if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), inv_leg);
          else inv_leg(0u);

          // 2. Inverse FFT + physical nonlinear fluxes + forward FFT fused per lat-pair!
          void (^phys_fft)(size_t) = ^(size_t part) {
            float *ws = st->cpu_ws + part * st->cpu_ws_stride;
            float *tr = ws, *ti = ws + Nlon, *br = ws + 2u * Nlon, *bi = ws + 3u * Nlon;
            float *gn_p = ws + 4u * Nlon; // 5 * Nlon
            float *gs_p = gn_p + 5u * Nlon;
            for (uint32_t j = (uint32_t)part; j < nh; j += parts) {
                uint32_t js = Nlat - 1u - j;
                for (int f = 0; f < 5; f++) {
                    if (f == 1) continue; // div not needed in physical nonlinear flux!
                    memset(tr, 0, Nlon * sizeof(float));
                    memset(ti, 0, Nlon * sizeof(float));
                    size_t o0 = (size_t)j * 10u + 2u * f;
                    tr[0] = ge[o0]; ti[0] = go[o0];
                    for (uint32_t m = 1u; m <= L; m++) {
                        size_t off = ((size_t)m * nh + j) * 10u + 2u * f;
                        float er = ge[off], ei = ge[off + 1u];
                        float or_ = go[off], oi = go[off + 1u];
                        tr[m] = er - oi; ti[m] = ei + or_;
                        tr[Nlon - m] = er + oi; ti[Nlon - m] = or_ - ei;
                    }
                    DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
                    vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Inverse);
                    float *rn = gn_p + (size_t)f * Nlon;
                    float *rs = gs_p + (size_t)f * Nlon;
                    if (is_odd && j == js) {
                        memcpy(rn, tr, Nlon * sizeof(float));
                        memset(rs, 0, Nlon * sizeof(float));
                    } else {
                        for (uint32_t k = 0u; k < Nlon; k++) {
                            rn[k] = tr[k] + ti[k];
                            rs[k] = tr[k] - ti[k];
                        }
                    }
                }
                float ic2 = inv_s2[j];
                float fn_c = 2.0f * Om * mu[j], fs_c = -fn_c;
                float *zn = gn_p, *pn = gn_p + 2u * Nlon, *Un = gn_p + 3u * Nlon, *Vn = gn_p + 4u * Nlon;
                float *zs = gs_p, *ps = gs_p + 2u * Nlon, *Us = gs_p + 3u * Nlon, *Vs = gs_p + 4u * Nlon;
                for (int f = 0; f < 5; f++) {
                    for (uint32_t k = 0u; k < Nlon; k++) {
                        float vn_v = 0.0f, vs_v = 0.0f;
                        if (f == 0) {
                            vn_v = (zn[k] + fn_c) * Un[k] * ic2;
                            vs_v = (is_odd && j == js) ? 0.0f : (zs[k] + fs_c) * Us[k] * ic2;
                        } else if (f == 1) {
                            vn_v = (zn[k] + fn_c) * Vn[k] * ic2;
                            vs_v = (is_odd && j == js) ? 0.0f : (zs[k] + fs_c) * Vs[k] * ic2;
                        } else if (f == 2) {
                            vn_v = pn[k] * Un[k] * ic2;
                            vs_v = (is_odd && j == js) ? 0.0f : ps[k] * Us[k] * ic2;
                        } else if (f == 3) {
                            vn_v = pn[k] * Vn[k] * ic2;
                            vs_v = (is_odd && j == js) ? 0.0f : ps[k] * Vs[k] * ic2;
                        } else {
                            vn_v = pn[k] + 0.5f * (Un[k] * Un[k] + Vn[k] * Vn[k]) * ic2;
                            vs_v = (is_odd && j == js) ? 0.0f : ps[k] + 0.5f * (Us[k] * Us[k] + Vs[k] * Vs[k]) * ic2;
                        }
                        tr[k] = vn_v + vs_v;
                        ti[k] = vn_v - vs_v;
                    }
                    DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
                    vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Forward);
                    for (uint32_t m = 0u; m <= L; m++) {
                        uint32_t mc = (m == 0u) ? 0u : (Nlon - m);
                        size_t off = ((size_t)m * nh + j) * 10u + 2u * f;
                        ge[off] = 0.5f * (tr[m] + tr[mc]);
                        ge[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (ti[m] - ti[mc]);
                        go[off] = 0.5f * (ti[m] + ti[mc]);
                        go[off + 1u] = (m == 0u) ? 0.0f : 0.5f * (tr[mc] - tr[m]);
                    }
                }
            }
          };
          if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), phys_fft);
          else phys_fft(0u);

          // 3. Forward Legendre tendencies via Accelerate cblas_sgemm
          void (^fwd_leg)(size_t) = ^(size_t part) {
            float *ws = st->cpu_ws + part * st->cpu_ws_stride;
            float *ce = ws, *co = ce + (size_t)nlh * 10u;
            float *de = co + (size_t)nlh * 10u, *do_ = de + (size_t)nlh * 10u;
            for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
                uint32_t nl = L - m + 1u, ne = (nl + 1u) >> 1u, no = nl >> 1u;
                uint64_t mb = bm_gfd_sht_idx(L, m, m);
                const float *Ge = ge + (size_t)m * nh * 10u;
                const float *Go = go + (size_t)m * nh * 10u;
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ne,
                            10, (int)nh, 1.0f, pwe + (size_t)m * nlh * nh,
                            (int)nh, Ge, 10, 0.0f, ce, 10);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)ne,
                            10, (int)nh, 1.0f, dpwe + (size_t)m * nlh * nh,
                            (int)nh, Go, 10, 0.0f, de, 10);
                if (no > 0u) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)no, 10, (int)nh, 1.0f,
                                pwo + (size_t)m * nlh * nh, (int)nh, Go, 10,
                                0.0f, co, 10);
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)no, 10, (int)nh, 1.0f,
                                dpwo + (size_t)m * nlh * nh, (int)nh, Ge, 10,
                                0.0f, do_, 10);
                }
                for (uint32_t k = 0u; k < ne; k++) {
                    uint32_t l = m + 2u * k;
                    float ll = (float)l * (float)(l + 1u) * invR * invR;
                    const float *c = ce + k * 10u, *dv = de + k * 10u;
                    size_t idx = ((size_t)mb + 2u * k) * 2u;
                    rz[idx] = ((float)m * c[1] + dv[2]) * invR;
                    rz[idx + 1u] = (m == 0u) ? 0.0f : (-(float)m * c[0] + dv[3]) * invR;
                    rd[idx] = (-(float)m * c[3] + dv[0]) * invR + ll * c[8];
                    rd[idx + 1u] = (m == 0u) ? 0.0f : (((float)m * c[2] + dv[1]) * invR + ll * c[9]);
                    rp[idx] = ((float)m * c[5] + dv[6]) * invR;
                    rp[idx + 1u] = (m == 0u) ? 0.0f : (-(float)m * c[4] + dv[7]) * invR;
                }
                for (uint32_t k = 0u; k < no; k++) {
                    uint32_t l = m + 2u * k + 1u;
                    float ll = (float)l * (float)(l + 1u) * invR * invR;
                    const float *c = co + k * 10u, *dv = do_ + k * 10u;
                    size_t idx = ((size_t)mb + 2u * k + 1u) * 2u;
                    rz[idx] = ((float)m * c[1] + dv[2]) * invR;
                    rz[idx + 1u] = (m == 0u) ? 0.0f : (-(float)m * c[0] + dv[3]) * invR;
                    rd[idx] = (-(float)m * c[3] + dv[0]) * invR + ll * c[8];
                    rd[idx + 1u] = (m == 0u) ? 0.0f : (((float)m * c[2] + dv[1]) * invR + ll * c[9]);
                    rp[idx] = ((float)m * c[5] + dv[6]) * invR;
                    rp[idx + 1u] = (m == 0u) ? 0.0f : (-(float)m * c[4] + dv[7]) * invR;
                }
            }
          };
          if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), fwd_leg);
          else fwd_leg(0u);
        };

    // Advance n_steps RK4
    for (uint32_t stp = 0u; stp < st->swe_d.n_steps; stp++) {
        eval_rhs(az, ad, ap, rk_z[0], rk_d[0], rk_p[0]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + 0.5f * dt * rk_z[0][i];
            td[i] = ad[i] + 0.5f * dt * rk_d[0][i];
            tp[i] = ap[i] + 0.5f * dt * rk_p[0][i];
        }
        eval_rhs(tz, td, tp, rk_z[1], rk_d[1], rk_p[1]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + 0.5f * dt * rk_z[1][i];
            td[i] = ad[i] + 0.5f * dt * rk_d[1][i];
            tp[i] = ap[i] + 0.5f * dt * rk_p[1][i];
        }
        eval_rhs(tz, td, tp, rk_z[2], rk_d[2], rk_p[2]);
        for (size_t i = 0u; i < n_s2; i++) {
            tz[i] = az[i] + dt * rk_z[2][i];
            td[i] = ad[i] + dt * rk_d[2][i];
            tp[i] = ap[i] + dt * rk_p[2][i];
        }
        eval_rhs(tz, td, tp, rk_z[3], rk_d[3], rk_p[3]);
        const float c6 = dt / 6.0f;
        for (size_t i = 0u; i < n_s2; i++) {
            az[i] += c6 * (rk_z[0][i] + 2.0f * rk_z[1][i] + 2.0f * rk_z[2][i] + rk_z[3][i]);
            ad[i] += c6 * (rk_d[0][i] + 2.0f * rk_d[1][i] + 2.0f * rk_d[2][i] + rk_d[3][i]);
            ap[i] += c6 * (rk_p[0][i] + 2.0f * rk_p[1][i] + 2.0f * rk_p[2][i] + rk_p[3][i]);
        }
    }

    // Final inverse SHT of (az, ad, ap) -> (out0, out1, out2)
    {
        float *outs_arr[3] = {(float *)st->out0[VS_BASE].contents,
                              (float *)st->out1[VS_BASE].contents,
                              (float *)st->out2[VS_BASE].contents};
        const float *fins_arr[3] = {az, ad, ap};
        float *const *outs = outs_arr;
        const float *const *fins = fins_arr;
        void (^fin_leg)(size_t) = ^(size_t part) {
          float *ws = st->cpu_ws + part * st->cpu_ws_stride;
          float *ae = ws, *ao = ws + (size_t)nlh * 6u;
          for (uint32_t m = (uint32_t)part; m <= L; m += parts) {
              uint32_t nl = L - m + 1u, ne = (nl + 1u) >> 1u, no = nl >> 1u;
              uint64_t mb = bm_gfd_sht_idx(L, m, m);
              for (int f = 0; f < 3; f++) {
                  const float *src = fins[f] + (size_t)mb * 2u;
                  for (uint32_t k = 0u; k < ne; k++) {
                      ae[k * 6u + 2u * f] = src[(2u * k) * 2u];
                      ae[k * 6u + 2u * f + 1u] = (m == 0u) ? 0.0f : src[(2u * k) * 2u + 1u];
                  }
                  for (uint32_t k = 0u; k < no; k++) {
                      ao[k * 6u + 2u * f] = src[(2u * k + 1u) * 2u];
                      ao[k * 6u + 2u * f + 1u] = (m == 0u) ? 0.0f : src[(2u * k + 1u) * 2u + 1u];
                  }
              }
              cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh, 6,
                          (int)ne, 1.0f, pe + (size_t)m * nlh * nh, (int)nh,
                          ae, 6, 0.0f, ge + (size_t)m * nh * 6u, 6);
              if (no > 0u) {
                  cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)nh,
                              6, (int)no, 1.0f, po + (size_t)m * nlh * nh,
                              (int)nh, ao, 6, 0.0f, go + (size_t)m * nh * 6u, 6);
              } else {
                  memset(go + (size_t)m * nh * 6u, 0, (size_t)nh * 6u * sizeof(float));
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), fin_leg);
        else fin_leg(0u);

        void (^fin_fft)(size_t) = ^(size_t part) {
          float *ws = st->cpu_ws + part * st->cpu_ws_stride;
          float *tr = ws, *ti = ws + Nlon, *br = ws + 2u * Nlon, *bi = ws + 3u * Nlon;
          for (uint32_t j = (uint32_t)part; j < nh; j += parts) {
              uint32_t js = Nlat - 1u - j;
              for (int f = 0; f < 3; f++) {
                  memset(tr, 0, Nlon * sizeof(float));
                  memset(ti, 0, Nlon * sizeof(float));
                  size_t o0 = (size_t)j * 6u + 2u * f;
                  tr[0] = ge[o0]; ti[0] = go[o0];
                  for (uint32_t m = 1u; m <= L; m++) {
                      size_t off = ((size_t)m * nh + j) * 6u + 2u * f;
                      float er = ge[off], ei = ge[off + 1u];
                      float or_ = go[off], oi = go[off + 1u];
                      tr[m] = er - oi; ti[m] = ei + or_;
                      tr[Nlon - m] = er + oi; ti[Nlon - m] = or_ - ei;
                  }
                  DSPSplitComplex sc = {tr, ti}, tmp = {br, bi};
                  vDSP_fft_zipt(setup, &sc, 1, &tmp, lg, kFFTDirection_Inverse);
                  float *gn = outs[f] + (size_t)j * Nlon;
                  float *gs = outs[f] + (size_t)js * Nlon;
                  if (is_odd && j == js) {
                      memcpy(gn, tr, Nlon * sizeof(float));
                  } else {
                      for (uint32_t k = 0u; k < Nlon; k++) {
                          gn[k] = tr[k] + ti[k];
                          gs[k] = tr[k] - ti[k];
                      }
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), fin_fft);
        else fin_fft(0u);
    }
    (void)gp; (void)n_grid;
}

static inline float bc_coord_f(float x, uint32_t n, bm_gfd_bc bc)
{
    if (bc == BM_GFD_BC_PERIODIC) {
        float fn = (float)n;
        float r = x - floorf(x / fn) * fn;
        return r >= fn ? 0.0f : r;
    }
    if (x < 0.0f) return 0.0f;
    float mx = (float)(n - 1u);
    return x > mx ? mx : x;
}

static inline float trilin_f32(const float *f, uint32_t nz, uint32_t ny,
                               uint32_t nx, bm_gfd_bc bx, bm_gfd_bc by,
                               bm_gfd_bc bz, float x, float y, float z)
{
    x = bc_coord_f(x, nx, bx);
    y = bc_coord_f(y, ny, by);
    z = bc_coord_f(z, nz, bz);
    int32_t ix = (int32_t)floorf(x), iy = (int32_t)floorf(y), iz = (int32_t)floorf(z);
    float fx = x - (float)ix, fy = y - (float)iy, fz = z - (float)iz;
    int32_t x0 = bc_idx_d(ix, nx, bx), x1 = bc_idx_d(ix + 1, nx, bx);
    int32_t y0 = bc_idx_d(iy, ny, by), y1 = bc_idx_d(iy + 1, ny, by);
    int32_t z0 = bc_idx_d(iz, nz, bz), z1 = bc_idx_d(iz + 1, nz, bz);
    float c00 = (1.0f - fx) * f[((size_t)z0 * ny + (size_t)y0) * nx + (size_t)x0] +
                fx * f[((size_t)z0 * ny + (size_t)y0) * nx + (size_t)x1];
    float c10 = (1.0f - fx) * f[((size_t)z0 * ny + (size_t)y1) * nx + (size_t)x0] +
                fx * f[((size_t)z0 * ny + (size_t)y1) * nx + (size_t)x1];
    float c01 = (1.0f - fx) * f[((size_t)z1 * ny + (size_t)y0) * nx + (size_t)x0] +
                fx * f[((size_t)z1 * ny + (size_t)y0) * nx + (size_t)x1];
    float c11 = (1.0f - fx) * f[((size_t)z1 * ny + (size_t)y1) * nx + (size_t)x0] +
                fx * f[((size_t)z1 * ny + (size_t)y1) * nx + (size_t)x1];
    return (1.0f - fz) * ((1.0f - fy) * c00 + fy * c10) +
           fz * ((1.0f - fy) * c01 + fy * c11);
}

static void run_cpu_semilag(gfd_vs_state *st, int multi)
{
    const bm_gfd_semilag_desc *d = &st->sl_d;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const float *q_in = (const float *)st->in0[VS_BASE].contents;
    const float *u = (const float *)st->in1[VS_BASE].contents;
    const float *v = (const float *)st->in2[VS_BASE].contents;
    const float *w = (const float *)st->in3[VS_BASE].contents;
    float *q_out = (float *)st->out0[VS_BASE].contents;
    const float sdx = d->dt / d->dx, sdy = d->dt / d->dy, sdz = d->dt / d->dz;
    const int qm = (d->flags & BM_GFD_FLAG_QUASIMONOTONE) != 0u;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;

    for (uint32_t stp = 0u; stp < d->n_steps; stp++) {
        const float *src = (stp == 0u) ? q_in : ((stp & 1u) ? st->aux0 : st->aux1);
        float *dst = (stp + 1u == d->n_steps) ? q_out
                                              : ((stp & 1u) ? st->aux1 : st->aux0);
        void (^work)(size_t) = ^(size_t part) {
          uint32_t k0 = (uint32_t)(((uint64_t)part * nz) / parts);
          uint32_t k1 = (uint32_t)(((uint64_t)(part + 1u) * nz) / parts);
          for (uint32_t k = k0; k < k1; k++) {
              for (uint32_t j = 0u; j < ny; j++) {
                  for (uint32_t i = 0u; i < nx; i++) {
                      size_t idx = ((size_t)k * ny + j) * nx + i;
                      float xm = (float)i - 0.5f * sdx * u[idx];
                      float ym = (float)j - 0.5f * sdy * v[idx];
                      float zm = (float)k - 0.5f * sdz * w[idx];
                      float um = trilin_f32(u, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      float vm = trilin_f32(v, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      float wm = trilin_f32(w, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      xm = (float)i - 0.5f * sdx * um;
                      ym = (float)j - 0.5f * sdy * vm;
                      zm = (float)k - 0.5f * sdz * wm;
                      um = trilin_f32(u, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      vm = trilin_f32(v, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      wm = trilin_f32(w, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z, xm, ym, zm);
                      float xd = bc_coord_f((float)i - sdx * um, nx, d->bc_x);
                      float yd = bc_coord_f((float)j - sdy * vm, ny, d->bc_y);
                      float zd = bc_coord_f((float)k - sdz * wm, nz, d->bc_z);
                      int32_t ix = (int32_t)floorf(xd), iy = (int32_t)floorf(yd), iz = (int32_t)floorf(zd);
                      if (d->bc_x == BM_GFD_BC_CLAMP && ix > (int32_t)nx - 2) ix = (int32_t)nx - 2;
                      if (d->bc_y == BM_GFD_BC_CLAMP && iy > (int32_t)ny - 2) iy = (int32_t)ny - 2;
                      if (d->bc_z == BM_GFD_BC_CLAMP && iz > (int32_t)nz - 2) iz = (int32_t)nz - 2;
                      float fx = xd - (float)ix, fy = yd - (float)iy, fz = zd - (float)iz;
                      float wx[4] = {-0.5f*fx + fx*fx - 0.5f*fx*fx*fx,
                                     1.0f - 2.5f*fx*fx + 1.5f*fx*fx*fx,
                                     0.5f*fx + 2.0f*fx*fx - 1.5f*fx*fx*fx,
                                     -0.5f*fx*fx + 0.5f*fx*fx*fx};
                      float wy[4] = {-0.5f*fy + fy*fy - 0.5f*fy*fy*fy,
                                     1.0f - 2.5f*fy*fy + 1.5f*fy*fy*fy,
                                     0.5f*fy + 2.0f*fy*fy - 1.5f*fy*fy*fy,
                                     -0.5f*fy*fy + 0.5f*fy*fy*fy};
                      float wz[4] = {-0.5f*fz + fz*fz - 0.5f*fz*fz*fz,
                                     1.0f - 2.5f*fz*fz + 1.5f*fz*fz*fz,
                                     0.5f*fz + 2.0f*fz*fz - 1.5f*fz*fz*fz,
                                     -0.5f*fz*fz + 0.5f*fz*fz*fz};
                      int32_t xs[4], ys[4], zs[4];
                      for (int t = 0; t < 4; t++) {
                          xs[t] = bc_idx_d(ix - 1 + t, nx, d->bc_x);
                          ys[t] = bc_idx_d(iy - 1 + t, ny, d->bc_y);
                          zs[t] = bc_idx_d(iz - 1 + t, nz, d->bc_z);
                      }
                      float val = 0.0f, qmin = FLT_MAX, qmax = -FLT_MAX;
                      for (int a = 0; a < 4; a++) {
                          float sy = 0.0f;
                          for (int b = 0; b < 4; b++) {
                              const float *row = src + ((size_t)zs[a] * ny + (size_t)ys[b]) * nx;
                              float sx = wx[0]*row[xs[0]] + wx[1]*row[xs[1]] +
                                         wx[2]*row[xs[2]] + wx[3]*row[xs[3]];
                              sy += wy[b] * sx;
                              if (qm && (a == 1 || a == 2) && (b == 1 || b == 2)) {
                                  float v1 = row[xs[1]], v2 = row[xs[2]];
                                  qmin = fminf(qmin, fminf(v1, v2));
                                  qmax = fmaxf(qmax, fmaxf(v1, v2));
                              }
                          }
                          val += wz[a] * sy;
                      }
                      if (qm) val = fminf(fmaxf(val, qmin), qmax);
                      dst[idx] = val;
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), work);
        else work(0u);
    }
}

static void run_cpu_baroclinic(gfd_vs_state *st, int multi)
{
    const bm_gfd_baroclinic_desc *d = &st->baro_d;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
    const float *ui = (const float *)st->in0[VS_BASE].contents;
    const float *vi = (const float *)st->in1[VS_BASE].contents;
    const float *ti = (const float *)st->in2[VS_BASE].contents;
    const float *ei = (const float *)st->in3[VS_BASE].contents;
    float *uo = (float *)st->out0[VS_BASE].contents;
    float *vo = (float *)st->out1[VS_BASE].contents;
    float *to = (float *)st->out2[VS_BASE].contents;
    float *eo = (float *)st->out3[VS_BASE].contents;
    float *p = st->aux0;
    float *pu = st->aux1, *pv = st->aux2, *pt = st->aux3, *pe = st->aux4;
    float *w = st->aux5;

    const float dt = d->dt, dx = d->dx, dy = d->dy, dz = d->dz;
    const float inv_dx = 1.0f / dx, inv_dy = 1.0f / dy, inv_dz = 1.0f / dz;
    const float inv_dx2 = inv_dx * inv_dx, inv_dy2 = inv_dy * inv_dy;
    const float g = d->gravity, f0 = d->f0, beta = d->beta;
    const float ga = g * d->alpha_t, nuh = d->nu_h;
    const float au = dt * d->nu_v / (dz * dz), at = dt * d->kappa_v / (dz * dz);
    const int lin = (d->flags & BM_GFD_FLAG_BARO_LINEAR) != 0u;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;

    for (uint32_t stp = 0u; stp < d->n_steps; stp++) {
        const float *u0 = (stp == 0u) ? ui : ((stp & 1u) ? pu : uo);
        const float *v0 = (stp == 0u) ? vi : ((stp & 1u) ? pv : vo);
        const float *t0 = (stp == 0u) ? ti : ((stp & 1u) ? pt : to);
        const float *e0 = (stp == 0u) ? ei : ((stp & 1u) ? pe : eo);
        float *u1 = (stp + 1u == d->n_steps) ? uo : ((stp & 1u) ? uo : pu);
        float *v1 = (stp + 1u == d->n_steps) ? vo : ((stp & 1u) ? vo : pv);
        float *t1 = (stp + 1u == d->n_steps) ? to : ((stp & 1u) ? to : pt);
        float *e1 = (stp + 1u == d->n_steps) ? eo : ((stp & 1u) ? eo : pe);
        if (d->n_steps > 1u && (d->n_steps & 1u) == 0u && stp > 0u) {
            u0 = (stp & 1u) ? pu : uo; v0 = (stp & 1u) ? pv : vo;
            t0 = (stp & 1u) ? pt : to; e0 = (stp & 1u) ? pe : eo;
            u1 = (stp & 1u) ? uo : pu; v1 = (stp & 1u) ? vo : pv;
            t1 = (stp & 1u) ? to : pt; e1 = (stp & 1u) ? eo : pe;
        } else if (d->n_steps > 1u && (d->n_steps & 1u) == 1u) {
            u0 = (stp == 0u) ? ui : ((stp & 1u) ? uo : pu);
            v0 = (stp == 0u) ? vi : ((stp & 1u) ? vo : pv);
            t0 = (stp == 0u) ? ti : ((stp & 1u) ? to : pt);
            e0 = (stp == 0u) ? ei : ((stp & 1u) ? eo : pe);
            u1 = (stp & 1u) ? pu : uo; v1 = (stp & 1u) ? pv : vo;
            t1 = (stp & 1u) ? pt : to; e1 = (stp & 1u) ? pe : eo;
        }

        void (^hydro)(size_t) = ^(size_t part) {
          uint32_t j0 = (uint32_t)(((uint64_t)part * ny) / parts);
          uint32_t j1 = (uint32_t)(((uint64_t)(part + 1u) * ny) / parts);
          for (uint32_t j = j0; j < j1; j++) {
              uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
              for (uint32_t i = 0u; i < nx; i++) {
                  uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                  size_t c = (size_t)j * nx + i;
                  float wup = 0.0f;
                  for (int kk = (int)nz - 1; kk >= 0; kk--) {
                      size_t zo = (size_t)kk * n2;
                      w[zo + c] = wup;
                      float divh = (u0[zo + c] - u0[zo + (size_t)j * nx + im]) * inv_dx +
                                   (v0[zo + c] - v0[zo + (size_t)jm * nx + i]) * inv_dy;
                      wup -= dz * divh;
                  }
                  e1[c] = e0[c] + dt * wup;
                  float pc = g * e1[c] - 0.5f * ga * dz * t0[c];
                  p[c] = pc;
                  for (uint32_t k = 1u; k < nz; k++) {
                      pc -= 0.5f * ga * dz * (t0[(size_t)(k - 1u) * n2 + c] + t0[(size_t)k * n2 + c]);
                      p[(size_t)k * n2 + c] = pc;
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), hydro);
        else hydro(0u);

        void (^tend)(size_t) = ^(size_t part) {
          uint32_t j0 = (uint32_t)(((uint64_t)part * ny) / parts);
          uint32_t j1 = (uint32_t)(((uint64_t)(part + 1u) * ny) / parts);
          float cu[BM_GFD_MAX_BARO_NZ], du[BM_GFD_MAX_BARO_NZ];
          float cv[BM_GFD_MAX_BARO_NZ], dv[BM_GFD_MAX_BARO_NZ];
          float ct[BM_GFD_MAX_BARO_NZ], dtv[BM_GFD_MAX_BARO_NZ];
          for (uint32_t j = j0; j < j1; j++) {
              uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
              uint32_t jp = (j + 1u == ny) ? 0u : (j + 1u);
              float fj = f0 + beta * ((float)j - 0.5f * (float)(ny - 1u)) * dy;
              float fj_v = f0 + beta * ((float)j + 0.5f - 0.5f * (float)(ny - 1u)) * dy;
              for (uint32_t i = 0u; i < nx; i++) {
                  uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                  uint32_t ip = (i + 1u == nx) ? 0u : (i + 1u);
                  for (uint32_t k = 0u; k < nz; k++) {
                      size_t base = (size_t)k * n2;
                      size_t c = base + (size_t)j * nx + i;
                      size_t cl = base + (size_t)j * nx + im;
                      size_t cr = base + (size_t)j * nx + ip;
                      size_t cd = base + (size_t)jm * nx + i;
                      size_t cu_i = base + (size_t)jp * nx + i;
                      float uc = u0[c], vc = v0[c], tc = t0[c];
                      float v_at_u = 0.25f * (v0[c] + v0[cr] + v0[cd] + v0[base + (size_t)jm * nx + ip]);
                      float u_at_v = 0.25f * (u0[c] + u0[cl] + u0[cu_i] + u0[base + (size_t)jp * nx + im]);
                      float adv_u = 0.0f, adv_v = 0.0f, adv_t = 0.0f;
                      if (!lin) {
                          adv_u = uc * (u0[cr] - u0[cl]) * (0.5f * inv_dx) +
                                  v_at_u * (u0[cu_i] - u0[cd]) * (0.5f * inv_dy);
                          adv_v = u_at_v * (v0[cr] - v0[cl]) * (0.5f * inv_dx) +
                                  vc * (v0[cu_i] - v0[cd]) * (0.5f * inv_dy);
                          float fzt = (k > 0u) ? (w[(size_t)(k - 1u) * n2 + (size_t)j * nx + i] *
                                                  0.5f * (t0[(size_t)(k - 1u) * n2 + (size_t)j * nx + i] + tc))
                                               : 0.0f;
                          float fzb = (k + 1u < nz) ? (w[c] * 0.5f * (tc + t0[(size_t)(k + 1u) * n2 + (size_t)j * nx + i]))
                                                    : 0.0f;
                          adv_t = (uc * 0.5f * (tc + t0[cr]) - u0[cl] * 0.5f * (t0[cl] + tc)) * inv_dx +
                                  (vc * 0.5f * (tc + t0[cu_i]) - v0[cd] * 0.5f * (t0[cd] + tc)) * inv_dy -
                                  (fzb - fzt) * inv_dz;
                      }
                      float lap_u = (u0[cr] - 2.0f * uc + u0[cl]) * inv_dx2 + (u0[cu_i] - 2.0f * uc + u0[cd]) * inv_dy2;
                      float lap_v = (v0[cr] - 2.0f * vc + v0[cl]) * inv_dx2 + (v0[cu_i] - 2.0f * vc + v0[cd]) * inv_dy2;
                      float lap_t = (t0[cr] - 2.0f * tc + t0[cl]) * inv_dx2 + (t0[cu_i] - 2.0f * tc + t0[cd]) * inv_dy2;
                      float ru = uc + dt * (-adv_u + fj * v_at_u - (p[cr] - p[c]) * inv_dx + nuh * lap_u);
                      float rv = vc + dt * (-adv_v - fj_v * u_at_v - (p[cu_i] - p[c]) * inv_dy + nuh * lap_v);
                      float rt = tc + dt * (-adv_t + nuh * lap_t);
                      float bu = 1.0f + ((k == 0u || k + 1u == nz) ? au : 2.0f * au);
                      float bt = 1.0f + ((k == 0u || k + 1u == nz) ? at : 2.0f * at);
                      if (k == 0u) {
                          cu[0] = -au / bu; du[0] = ru / bu;
                          cv[0] = -au / bu; dv[0] = rv / bu;
                          ct[0] = -at / bt; dtv[0] = rt / bt;
                      } else {
                          float dnu = bu + au * cu[k - 1u];
                          cu[k] = (k + 1u < nz) ? (-au / dnu) : 0.0f;
                          du[k] = (ru + au * du[k - 1u]) / dnu;
                          float dnv = bu + au * cv[k - 1u];
                          cv[k] = (k + 1u < nz) ? (-au / dnv) : 0.0f;
                          dv[k] = (rv + au * dv[k - 1u]) / dnv;
                          float dnt = bt + at * ct[k - 1u];
                          ct[k] = (k + 1u < nz) ? (-at / dnt) : 0.0f;
                          dtv[k] = (rt + at * dtv[k - 1u]) / dnt;
                      }
                  }
                  float xu = du[nz - 1u], xv = dv[nz - 1u], xt = dtv[nz - 1u];
                  u1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xu;
                  v1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xv;
                  t1[(size_t)(nz - 1u) * n2 + (size_t)j * nx + i] = xt;
                  for (int k = (int)nz - 2; k >= 0; k--) {
                      xu = du[k] - cu[k] * xu;
                      xv = dv[k] - cv[k] * xv;
                      xt = dtv[k] - ct[k] * xt;
                      u1[(size_t)k * n2 + (size_t)j * nx + i] = xu;
                      v1[(size_t)k * n2 + (size_t)j * nx + i] = xv;
                      t1[(size_t)k * n2 + (size_t)j * nx + i] = xt;
                  }
              }
          }
        };
        if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), tend);
        else tend(0u);
    }
    (void)n3;
}

static bm_status run_cpu_letkf(gfd_vs_state *st, int multi, int use_syev)
{
    const bm_gfd_letkf_desc *d = &st->letkf_d;
    const uint32_t G = d->n_grid, S = d->n_state, K = d->k_ens, O = d->n_obs;
    const float *xb = (const float *)st->in0[VS_BASE].contents;
    const float *yb = (const float *)st->in1[VS_BASE].contents;
    const float *yo = (const float *)st->in2[VS_BASE].contents;
    const float *rv = (const float *)st->in3[VS_BASE].contents;
    const float *od = st->in4[VS_BASE] ? (const float *)st->in4[VS_BASE].contents : NULL;
    float *xa = (float *)st->out0[VS_BASE].contents;
    float *xam = (float *)st->out1[VS_BASE].contents;
    const float alpha = (float)(K - 1u) / d->inflation;
    const float inv_k = 1.0f / (float)K;
    const float inv_c = (od != NULL && d->loc_radius > 0.0f) ? (1.0f / d->loc_radius) : 0.0f;
    const uint32_t parts = multi ? GFD_VS_GCD_PARTS : 1u;
    __block _Atomic int lapack_failed = 0;

    void (^work)(size_t) = ^(size_t part) {
      uint32_t g0 = (uint32_t)(((uint64_t)part * G) / parts);
      uint32_t g1 = (uint32_t)(((uint64_t)(part + 1u) * G) / parts);
      float *ws = st->cpu_ws + part * st->cpu_ws_stride;
      float *Yb = ws;                         // O * K
      float *C = Yb + (size_t)O * K;          // K * O
      float *A = C + (size_t)K * O;           // K * K
      float *Wa = A + (size_t)K * K;          // K * K
      float *Xp = Wa + (size_t)K * K;         // S * K
      float *Usc = Xp + (size_t)S * K;        // K * K
      float *eig = Usc + (size_t)K * K;       // K
      float *rhs = eig + K;                   // K
      float *wbar = rhs + K;                  // K
      float *dy = wbar + K;                   // O
      float *lwork_buf = dy + O;
      int32_t lwork = (int32_t)(1u + 6u * K + 2u * K * K);
      int32_t *iwork_buf = st->iwork + part * st->iwork_stride;
      int32_t liwork = (int32_t)(3u + 5u * K);

      for (uint32_t g = g0; g < g1; g++) {
          for (uint32_t o = 0u; o < O; o++) {
              const float *yr = yb + ((size_t)g * O + o) * K;
              float ym = 0.0f;
              for (uint32_t k = 0u; k < K; k++) ym += yr[k];
              ym *= inv_k;
              dy[o] = yo[(size_t)g * O + o] - ym;
              float loc = (od != NULL)
                              ? bm_gfd_gaspari_cohn_f32(fabsf(od[(size_t)g * O + o]) * inv_c)
                              : 1.0f;
              float inv_r = loc / rv[(size_t)g * O + o];
              for (uint32_t k = 0u; k < K; k++) {
                  float dv = yr[k] - ym;
                  Yb[o * K + k] = dv;
                  C[k * O + o] = dv * inv_r;
              }
          }
          // A = alpha * I + C * Yb via Accelerate cblas_sgemm
          memset(A, 0, (size_t)K * K * sizeof(float));
          for (uint32_t k = 0u; k < K; k++) A[k * K + k] = alpha;
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)K, (int)K,
                      (int)O, 1.0f, C, (int)O, Yb, (int)K, 1.0f, A, (int)K);
          cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)K, (int)O, 1.0f, C,
                      (int)O, dy, 1, 0.0f, rhs, 1);

          char jobz = 'V', uplo = 'U';
          int32_t kn = (int32_t)K, info = 0;
          if (use_syev) {
              ssyev_(&jobz, &uplo, &kn, A, &kn, eig, lwork_buf, &lwork, &info);
          } else {
              ssyevd_(&jobz, &uplo, &kn, A, &kn, eig, lwork_buf, &lwork,
                      iwork_buf, &liwork, &info);
          }
          if (info != 0) {
              __c11_atomic_store(&lapack_failed, 1, __ATOMIC_RELAXED);
              return;
          }
          // Column j of A (col-major) is eigenvector j -> A[j*K + i] = U[i, j]
          float ur[BM_GFD_MAX_LETKF_K];
          for (uint32_t j = 0u; j < K; j++) {
              float inv_l = 1.0f / fmaxf(eig[j], 1e-12f);
              float s = sqrtf((float)(K - 1u) * inv_l);
              float dot = 0.0f;
              for (uint32_t i = 0u; i < K; i++) {
                  float uij = A[j * K + i];
                  dot += uij * rhs[i];
                  Usc[j * K + i] = uij * s; // Usc col j = sqrt(...) * u_j
              }
              ur[j] = dot * inv_l;
          }
          for (uint32_t i = 0u; i < K; i++) {
              float wb = 0.0f;
              for (uint32_t j = 0u; j < K; j++) wb += A[j * K + i] * ur[j];
              wbar[i] = wb;
          }
          // Wa = U * diag(s) * U^T = Usc^T * A (in row-major: Usc is [K, K] where row j = s_j * u_j, A is [K, K] where row j = u_j!)
          cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int)K, (int)K,
                      (int)K, 1.0f, Usc, (int)K, A, (int)K, 0.0f, Wa, (int)K);

          // Update state ensemble X_a = x_mean + Xp * Wa via Accelerate cblas_sgemm
          float xmean[BM_GFD_MAX_LETKF_STATE];
          for (uint32_t s = 0u; s < S; s++) {
              const float *xr = xb + ((size_t)g * S + s) * K;
              float xm = 0.0f;
              for (uint32_t k = 0u; k < K; k++) xm += xr[k];
              xm *= inv_k;
              float xam_v = xm;
              for (uint32_t k = 0u; k < K; k++) {
                  float dv = xr[k] - xm;
                  Xp[s * K + k] = dv;
                  xam_v += dv * wbar[k];
              }
              xmean[s] = xam_v;
              xam[(size_t)g * S + s] = xam_v;
          }
          float *xao = xa + ((size_t)g * S) * K;
          cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)S, (int)K,
                      (int)K, 1.0f, Xp, (int)K, Wa, (int)K, 0.0f, xao, (int)K);
          for (uint32_t s = 0u; s < S; s++) {
              float xm = xmean[s];
              float *r = xao + s * K;
              for (uint32_t k = 0u; k < K; k++) r[k] += xm;
          }
      }
    };
    if (multi) dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), work);
    else work(0u);
    return (__c11_atomic_load(&lapack_failed, __ATOMIC_RELAXED) != 0)
               ? BM_ERR_GPU
               : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1/L0/exL1/exL0 + symmetric .ev, ZERO forLoop)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mps_roll(MPSGraph *g, MPSGraphTensor *x, NSInteger axis,
                                NSInteger shift, NSInteger dim)
{
    NSInteger s = ((shift % dim) + dim) % dim;
    if (s == 0) return x;
    // roll right by s: [dim-s .. dim-1] followed by [0 .. dim-s-1]
    MPSGraphTensor *a = [g sliceTensor:x
                             dimension:axis
                                 start:dim - s
                                length:s
                                  name:nil];
    MPSGraphTensor *b = [g sliceTensor:x
                             dimension:axis
                                 start:0
                                length:dim - s
                                  name:nil];
    return [g concatTensors:@[ a, b ] dimension:axis name:nil];
}

static void add_mpsg_sht_fwd(gfd_vs_state *st)
{
    const uint32_t B = st->sht_d.batch, L = st->sht_d.l_max;
    const uint32_t Nlat = st->sht_d.n_lat, Nlon = st->sht_d.n_lon;
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const size_t t_bytes = (size_t)(L + 1u) * nlh * nh * sizeof(float);
    if (t_bytes * 2u > (size_t)2560u << 20) return;

    // Build pack index table: from [L+1, nlh, 2(even/odd)] -> [n_spec]
    id<MTLBuffer> b_idx = new_gfd_shared((size_t)ns * sizeof(int32_t));
    if (b_idx == nil) return;
    int32_t *idx_p = (int32_t *)b_idx.contents;
    for (uint32_t m = 0u; m <= L; m++) {
        uint64_t mb = bm_gfd_sht_idx(L, m, m);
        for (uint32_t l = m; l <= L; l++) {
            uint32_t d = l - m;
            uint32_t k = d >> 1u;
            uint32_t par = d & 1u;
            idx_p[mb + d] = (int32_t)((((size_t)m * nlh + k) * 2u) + par);
        }
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_grid =
        [g placeholderWithShape:@[ @(B), @(Nlat), @(Nlon) ]
                       dataType:MPSDataTypeFloat32
                           name:@"grid"];
    MPSGraphTensor *t_pwe =
        [g placeholderWithShape:@[ @(L + 1u), @(nlh), @(nh) ]
                       dataType:MPSDataTypeFloat32
                           name:@"pwe"];
    MPSGraphTensor *t_pwo =
        [g placeholderWithShape:@[ @(L + 1u), @(nlh), @(nh) ]
                       dataType:MPSDataTypeFloat32
                           name:@"pwo"];
    MPSGraphTensor *t_idx =
        [g placeholderWithShape:@[ @(ns) ]
                       dataType:MPSDataTypeInt32
                           name:@"idx"];

    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    fd.roundToOddHermitean = NO;
    MPSGraphTensor *fft_c = [g realToHermiteanFFTWithTensor:t_grid
                                                       axes:@[ @2 ]
                                                 descriptor:fd
                                                       name:nil];
    // Slice m = 0..L -> [B, Nlat, L+1]
    MPSGraphTensor *fft_m = [g sliceTensor:fft_c
                                 dimension:2
                                     start:0
                                    length:(NSInteger)(L + 1u)
                                      name:nil];
    MPSGraphTensor *re = [g realPartOfTensor:fft_m name:nil];
    MPSGraphTensor *im = [g imaginaryPartOfTensor:fft_m name:nil];
    // Stack re/im -> [B, Nlat, L+1, 2]
    MPSGraphTensor *ri = [g stackTensors:@[ re, im ] axis:3 name:nil];
    // North [0..nh-1] and reversed South [Nlat-1 .. Nlat-nh]
    MPSGraphTensor *north = [g sliceTensor:ri dimension:1 start:0 length:(NSInteger)nh name:nil];
    MPSGraphTensor *s_raw =
        [g sliceTensor:ri dimension:1 start:(NSInteger)(Nlat - nh) length:(NSInteger)nh name:nil];
    MPSGraphTensor *south = [g reverseTensor:s_raw axes:@[ @1 ] name:nil];
    MPSGraphTensor *fe = [g additionWithPrimaryTensor:north secondaryTensor:south name:nil];
    MPSGraphTensor *fo = [g subtractionWithPrimaryTensor:north secondaryTensor:south name:nil];
    // Transpose [B, nh, L+1, 2] -> [L+1, nh, B, 2] -> reshape [L+1, nh, 2*B]
    MPSGraphTensor *fe_t = [g transposeTensor:fe permutation:@[ @2, @1, @0, @3 ] name:nil];
    MPSGraphTensor *fo_t = [g transposeTensor:fo permutation:@[ @2, @1, @0, @3 ] name:nil];
    fe_t = [g reshapeTensor:fe_t withShape:@[ @(L + 1u), @(nh), @(2u * B) ] name:nil];
    fo_t = [g reshapeTensor:fo_t withShape:@[ @(L + 1u), @(nh), @(2u * B) ] name:nil];
    // Batched GEMM: [L+1, nlh, nh] x [L+1, nh, 2*B] -> [L+1, nlh, 2*B]
    MPSGraphTensor *oe = [g matrixMultiplicationWithPrimaryTensor:t_pwe secondaryTensor:fe_t name:nil];
    MPSGraphTensor *oo = [g matrixMultiplicationWithPrimaryTensor:t_pwo secondaryTensor:fo_t name:nil];
    // Stack even/odd -> [L+1, nlh, 2, 2*B] -> reshape [2*(L+1)*nlh, 2*B]
    MPSGraphTensor *ob = [g stackTensors:@[ oe, oo ] axis:2 name:nil];
    ob = [g reshapeTensor:ob withShape:@[ @(2u * (L + 1u) * nlh), @(2u * B) ] name:nil];
    // Gather packed triangular modes -> [n_spec, 2*B] -> [n_spec, B, 2] -> [B, n_spec, 2]
    MPSGraphTensor *pk = [g gatherWithUpdatesTensor:ob indicesTensor:t_idx axis:0 batchDimensions:0 name:nil];
    pk = [g reshapeTensor:pk withShape:@[ @(ns), @(B), @2 ] name:nil];
    MPSGraphTensor *out_t = [g transposeTensor:pk permutation:@[ @1, @0, @2 ] name:nil];

    MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in0[VS_BASE]
                    shape:@[ @(B), @(Nlat), @(Nlon) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pwe = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_pw_even
                    shape:@[ @(L + 1u), @(nlh), @(nh) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pwo = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_pw_odd
                    shape:@[ @(L + 1u), @(nlh), @(nh) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_idx = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_idx
                    shape:@[ @(ns) ]
                 dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out0[VS_BASE]
                    shape:@[ @(B), @(ns), @2 ]
                 dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{t_grid : td_g, t_pwe : td_pwe, t_pwo : td_pwo, t_idx : td_idx};
    NSDictionary *res = @{out_t : td_out};

    const struct {
        const char *name;
        MPSGraphOptimization opt;
        int ex;
    } cfgs[4] = {{"mps.exL1", MPSGraphOptimizationLevel1, 1},
                 {"mps.exL0", MPSGraphOptimizationLevel0, 1},
                 {"mps.l1", MPSGraphOptimizationLevel1, 0},
                 {"mps.l0", MPSGraphOptimizationLevel0, 0}};
    for (int i = 0; i < 4; i++) {
        BMVsGfdStep *step = compile_gfd_step(g, feeds, res, cfgs[i].opt, cfgs[i].ex);
        if (step == nil) continue;
        BMVsGfdCand *c = [BMVsGfdCand new];
        c.name = [NSString stringWithUTF8String:cfgs[i].name];
        c.kind = GFD_CAND_MPSG;
        c.useExec = cfgs[i].ex;
        c.optLevel = cfgs[i].opt;
        c.singleStep = step;
        c.ownedBufs = @[ b_idx ];
        [st->cands addObject:c];
    }
}

static void add_mpsg_sht_inv(gfd_vs_state *st)
{
    const uint32_t B = st->sht_d.batch, L = st->sht_d.l_max;
    const uint32_t Nlat = st->sht_d.n_lat, Nlon = st->sht_d.n_lon;
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const uint64_t ns = bm_gfd_sht_n_spec(L);
    const size_t t_bytes = (size_t)(L + 1u) * nlh * nh * sizeof(float);
    if (t_bytes * 2u > (size_t)2560u << 20) return;

    const size_t rect_n = (size_t)(L + 1u) * nlh;
    id<MTLBuffer> b_ie = new_gfd_shared(rect_n * sizeof(int32_t));
    id<MTLBuffer> b_io = new_gfd_shared(rect_n * sizeof(int32_t));
    if (!b_ie || !b_io) return;
    int32_t *ie = (int32_t *)b_ie.contents;
    int32_t *io = (int32_t *)b_io.contents;
    for (uint32_t m = 0u; m <= L; m++) {
        uint64_t mb = bm_gfd_sht_idx(L, m, m);
        uint32_t nl = L - m + 1u;
        for (uint32_t k = 0u; k < nlh; k++) {
            uint32_t de = 2u * k, d_o = 2u * k + 1u;
            ie[(size_t)m * nlh + k] = (de < nl) ? (int32_t)(mb + de) : (int32_t)ns;
            io[(size_t)m * nlh + k] = (d_o < nl) ? (int32_t)(mb + d_o) : (int32_t)ns;
        }
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_alm =
        [g placeholderWithShape:@[ @(B), @(ns), @2 ]
                       dataType:MPSDataTypeFloat32
                           name:@"alm"];
    MPSGraphTensor *t_pe =
        [g placeholderWithShape:@[ @(L + 1u), @(nlh), @(nh) ]
                       dataType:MPSDataTypeFloat32
                           name:@"pe"];
    MPSGraphTensor *t_po =
        [g placeholderWithShape:@[ @(L + 1u), @(nlh), @(nh) ]
                       dataType:MPSDataTypeFloat32
                           name:@"po"];
    MPSGraphTensor *t_ie =
        [g placeholderWithShape:@[ @(rect_n) ]
                       dataType:MPSDataTypeInt32
                           name:@"ie"];
    MPSGraphTensor *t_io =
        [g placeholderWithShape:@[ @(rect_n) ]
                       dataType:MPSDataTypeInt32
                           name:@"io"];

    // [B, ns, 2] -> [ns, B, 2] -> [ns, 2*B], pad 1 zero row at index ns
    MPSGraphTensor *at = [g transposeTensor:t_alm permutation:@[ @1, @0, @2 ] name:nil];
    at = [g reshapeTensor:at withShape:@[ @(ns), @(2u * B) ] name:nil];
    MPSGraphTensor *zrow = [g constantWithScalar:0.0 shape:@[ @1, @(2u * B) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ap = [g concatTensors:@[ at, zrow ] dimension:0 name:nil];
    MPSGraphTensor *ae = [g gatherWithUpdatesTensor:ap indicesTensor:t_ie axis:0 batchDimensions:0 name:nil];
    MPSGraphTensor *ao = [g gatherWithUpdatesTensor:ap indicesTensor:t_io axis:0 batchDimensions:0 name:nil];
    ae = [g reshapeTensor:ae withShape:@[ @(L + 1u), @(nlh), @(2u * B) ] name:nil];
    ao = [g reshapeTensor:ao withShape:@[ @(L + 1u), @(nlh), @(2u * B) ] name:nil];
    // Transpose P: [L+1, nh, nlh] x [L+1, nlh, 2*B] -> [L+1, nh, 2*B]
    MPSGraphTensor *pet = [g transposeTensor:t_pe dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *pot = [g transposeTensor:t_po dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *ge = [g matrixMultiplicationWithPrimaryTensor:pet secondaryTensor:ae name:nil];
    MPSGraphTensor *go = [g matrixMultiplicationWithPrimaryTensor:pot secondaryTensor:ao name:nil];
    // North = ge + go, South = ge - go (reversed along nh; drop equator duplicate if odd Nlat)
    MPSGraphTensor *gn = [g additionWithPrimaryTensor:ge secondaryTensor:go name:nil];
    MPSGraphTensor *gs = [g subtractionWithPrimaryTensor:ge secondaryTensor:go name:nil];
    if (Nlat & 1u) {
        gs = [g sliceTensor:gs dimension:1 start:0 length:(NSInteger)(nh - 1u) name:nil];
    }
    gs = [g reverseTensor:gs axes:@[ @1 ] name:nil];
    MPSGraphTensor *gall = [g concatTensors:@[ gn, gs ] dimension:1 name:nil]; // [L+1, Nlat, 2*B]
    gall = [g reshapeTensor:gall withShape:@[ @(L + 1u), @(Nlat), @(B), @2 ] name:nil];
    // -> [B, Nlat, L+1, 2]
    gall = [g transposeTensor:gall permutation:@[ @2, @1, @0, @3 ] name:nil];
    uint32_t n_h = Nlon / 2u + 1u;
    if (n_h > L + 1u) {
        MPSGraphTensor *zpad = [g constantWithScalar:0.0
                                               shape:@[ @(B), @(Nlat), @(n_h - (L + 1u)), @2 ]
                                            dataType:MPSDataTypeFloat32];
        gall = [g concatTensors:@[ gall, zpad ] dimension:2 name:nil];
    }
    MPSGraphTensor *re = [g sliceTensor:gall dimension:3 start:0 length:1 name:nil];
    MPSGraphTensor *im = [g sliceTensor:gall dimension:3 start:1 length:1 name:nil];
    re = [g reshapeTensor:re withShape:@[ @(B), @(Nlat), @(n_h) ] name:nil];
    im = [g reshapeTensor:im withShape:@[ @(B), @(Nlat), @(n_h) ] name:nil];
    // Zero imag part of m=0 for exact real Hermitian symmetry
    MPSGraphTensor *z0 = [g constantWithScalar:0.0 shape:@[ @(B), @(Nlat), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *im_hi = [g sliceTensor:im dimension:2 start:1 length:(NSInteger)(n_h - 1u) name:nil];
    im = [g concatTensors:@[ z0, im_hi ] dimension:2 name:nil];
    MPSGraphTensor *cpx = [g complexTensorWithRealTensor:re imaginaryTensor:im name:nil];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = YES;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    fd.roundToOddHermitean = NO;
    MPSGraphTensor *out_t = [g HermiteanToRealFFTWithTensor:cpx axes:@[ @2 ] descriptor:fd name:nil];

    MPSGraphTensorData *td_alm = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in0[VS_BASE]
                    shape:@[ @(B), @(ns), @2 ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pe = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_p_even
                    shape:@[ @(L + 1u), @(nlh), @(nh) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_po = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->b_p_odd
                    shape:@[ @(L + 1u), @(nlh), @(nh) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ie = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_ie
                    shape:@[ @(rect_n) ]
                 dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_io = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:b_io
                    shape:@[ @(rect_n) ]
                 dataType:MPSDataTypeInt32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out0[VS_BASE]
                    shape:@[ @(B), @(Nlat), @(Nlon) ]
                 dataType:MPSDataTypeFloat32];
    NSDictionary *feeds = @{t_alm : td_alm, t_pe : td_pe, t_po : td_po, t_ie : td_ie, t_io : td_io};
    NSDictionary *res = @{out_t : td_out};

    const struct {
        const char *name;
        MPSGraphOptimization opt;
        int ex;
    } cfgs[4] = {{"mps.exL1", MPSGraphOptimizationLevel1, 1},
                 {"mps.exL0", MPSGraphOptimizationLevel0, 1},
                 {"mps.l1", MPSGraphOptimizationLevel1, 0},
                 {"mps.l0", MPSGraphOptimizationLevel0, 0}};
    for (int i = 0; i < 4; i++) {
        BMVsGfdStep *step = compile_gfd_step(g, feeds, res, cfgs[i].opt, cfgs[i].ex);
        if (step == nil) continue;
        BMVsGfdCand *c = [BMVsGfdCand new];
        c.name = [NSString stringWithUTF8String:cfgs[i].name];
        c.kind = GFD_CAND_MPSG;
        c.useExec = cfgs[i].ex;
        c.optLevel = cfgs[i].opt;
        c.singleStep = step;
        c.ownedBufs = @[ b_ie, b_io ];
        [st->cands addObject:c];
    }
}

static MPSGraphTensor *mps_bc_coord(MPSGraph *g, MPSGraphTensor *x, uint32_t n,
                                    bm_gfd_bc bc)
{
    if (bc == BM_GFD_BC_PERIODIC) {
        MPSGraphTensor *fn = [g constantWithScalar:(double)n dataType:MPSDataTypeFloat32];
        MPSGraphTensor *q = [g floorWithTensor:[g divisionWithPrimaryTensor:x secondaryTensor:fn name:nil] name:nil];
        MPSGraphTensor *r = [g subtractionWithPrimaryTensor:x
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:q secondaryTensor:fn name:nil]
                                                       name:nil];
        MPSGraphTensor *z = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        return [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:r secondaryTensor:fn name:nil]
                        truePredicateTensor:z
                       falsePredicateTensor:r
                                       name:nil];
    }
    return [g clampWithTensor:x
               minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
               maxValueTensor:[g constantWithScalar:(double)(n - 1u) dataType:MPSDataTypeFloat32]
                         name:nil];
}

static MPSGraphTensor *mps_bc_idx(MPSGraph *g, MPSGraphTensor *ix, uint32_t n,
                                  bm_gfd_bc bc)
{
    if (bc == BM_GFD_BC_PERIODIC) {
        MPSGraphTensor *ni = [g constantWithScalar:(double)n dataType:MPSDataTypeInt32];
        MPSGraphTensor *r = [g moduloWithPrimaryTensor:ix secondaryTensor:ni name:nil];
        MPSGraphTensor *z = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
        return [g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:r secondaryTensor:z name:nil]
                        truePredicateTensor:[g additionWithPrimaryTensor:r secondaryTensor:ni name:nil]
                       falsePredicateTensor:r
                                       name:nil];
    }
    return [g clampWithTensor:ix
               minValueTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32]
               maxValueTensor:[g constantWithScalar:(double)(n - 1u) dataType:MPSDataTypeInt32]
                         name:nil];
}

static MPSGraphTensor *mps_trilin(MPSGraph *g, MPSGraphTensor *f_flat,
                                  MPSGraphTensor *x, MPSGraphTensor *y,
                                  MPSGraphTensor *z, uint32_t nz, uint32_t ny,
                                  uint32_t nx, bm_gfd_bc bx, bm_gfd_bc by,
                                  bm_gfd_bc bz)
{
    x = mps_bc_coord(g, x, nx, bx);
    y = mps_bc_coord(g, y, ny, by);
    z = mps_bc_coord(g, z, nz, bz);
    MPSGraphTensor *ixf = [g floorWithTensor:x name:nil];
    MPSGraphTensor *iyf = [g floorWithTensor:y name:nil];
    MPSGraphTensor *izf = [g floorWithTensor:z name:nil];
    MPSGraphTensor *fx = [g subtractionWithPrimaryTensor:x secondaryTensor:ixf name:nil];
    MPSGraphTensor *fy = [g subtractionWithPrimaryTensor:y secondaryTensor:iyf name:nil];
    MPSGraphTensor *fz = [g subtractionWithPrimaryTensor:z secondaryTensor:izf name:nil];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *omx = [g subtractionWithPrimaryTensor:one secondaryTensor:fx name:nil];
    MPSGraphTensor *omy = [g subtractionWithPrimaryTensor:one secondaryTensor:fy name:nil];
    MPSGraphTensor *omz = [g subtractionWithPrimaryTensor:one secondaryTensor:fz name:nil];
    MPSGraphTensor *ix = [g castTensor:ixf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *iy = [g castTensor:iyf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *iz = [g castTensor:izf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *i1 = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
    MPSGraphTensor *x0 = mps_bc_idx(g, ix, nx, bx);
    MPSGraphTensor *x1 = mps_bc_idx(g, [g additionWithPrimaryTensor:ix secondaryTensor:i1 name:nil], nx, bx);
    MPSGraphTensor *y0 = mps_bc_idx(g, iy, ny, by);
    MPSGraphTensor *y1 = mps_bc_idx(g, [g additionWithPrimaryTensor:iy secondaryTensor:i1 name:nil], ny, by);
    MPSGraphTensor *z0 = mps_bc_idx(g, iz, nz, bz);
    MPSGraphTensor *z1 = mps_bc_idx(g, [g additionWithPrimaryTensor:iz secondaryTensor:i1 name:nil], nz, bz);
    MPSGraphTensor *s_y = [g constantWithScalar:(double)nx dataType:MPSDataTypeInt32];
    MPSGraphTensor *s_z = [g constantWithScalar:(double)(ny * nx) dataType:MPSDataTypeInt32];
    MPSGraphTensor *zs[2] = {[g multiplicationWithPrimaryTensor:z0 secondaryTensor:s_z name:nil],
                             [g multiplicationWithPrimaryTensor:z1 secondaryTensor:s_z name:nil]};
    MPSGraphTensor *ys[2] = {[g multiplicationWithPrimaryTensor:y0 secondaryTensor:s_y name:nil],
                             [g multiplicationWithPrimaryTensor:y1 secondaryTensor:s_y name:nil]};
    MPSGraphTensor *xs[2] = {x0, x1};
    MPSGraphTensor *wx[2] = {omx, fx}, *wy[2] = {omy, fy}, *wz[2] = {omz, fz};
    MPSGraphTensor *acc = nil;
    for (int a = 0; a < 2; a++) {
        MPSGraphTensor *sy = nil;
        for (int b = 0; b < 2; b++) {
            MPSGraphTensor *byz = [g additionWithPrimaryTensor:zs[a] secondaryTensor:ys[b] name:nil];
            MPSGraphTensor *sx = nil;
            for (int c = 0; c < 2; c++) {
                MPSGraphTensor *id_ = [g additionWithPrimaryTensor:byz secondaryTensor:xs[c] name:nil];
                MPSGraphTensor *v = [g gatherWithUpdatesTensor:f_flat indicesTensor:id_ axis:0 batchDimensions:0 name:nil];
                MPSGraphTensor *term = [g multiplicationWithPrimaryTensor:v secondaryTensor:wx[c] name:nil];
                sx = sx ? [g additionWithPrimaryTensor:sx secondaryTensor:term name:nil] : term;
            }
            MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:sx secondaryTensor:wy[b] name:nil];
            sy = sy ? [g additionWithPrimaryTensor:sy secondaryTensor:ty name:nil] : ty;
        }
        MPSGraphTensor *tz = [g multiplicationWithPrimaryTensor:sy secondaryTensor:wz[a] name:nil];
        acc = acc ? [g additionWithPrimaryTensor:acc secondaryTensor:tz name:nil] : tz;
    }
    return acc;
}

static void add_mpsg_semilag(gfd_vs_state *st)
{
    const bm_gfd_semilag_desc *d = &st->sl_d;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n = (size_t)nz * ny * nx;
    const size_t bytes = n * sizeof(float);
    const int qm = (d->flags & BM_GFD_FLAG_QUASIMONOTONE) != 0u;

    id<MTLBuffer> b_ping = new_gfd_shared(bytes);
    id<MTLBuffer> b_pong = new_gfd_shared(bytes);
    if (!b_ping || !b_pong) return;

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *t_q = [g placeholderWithShape:@[ @(n) ] dataType:MPSDataTypeFloat32 name:@"q"];
    MPSGraphTensor *t_u = [g placeholderWithShape:@[ @(n) ] dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *t_v = [g placeholderWithShape:@[ @(n) ] dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *t_w = [g placeholderWithShape:@[ @(n) ] dataType:MPSDataTypeFloat32 name:@"w"];

    // Coordinates [nz, ny, nx] -> flat [n]
    MPSGraphTensor *ci = [g coordinateAlongAxis:2 withShape:@[ @(nz), @(ny), @(nx) ] name:nil];
    MPSGraphTensor *cj = [g coordinateAlongAxis:1 withShape:@[ @(nz), @(ny), @(nx) ] name:nil];
    MPSGraphTensor *ck = [g coordinateAlongAxis:0 withShape:@[ @(nz), @(ny), @(nx) ] name:nil];
    ci = [g reshapeTensor:[g castTensor:ci toType:MPSDataTypeFloat32 name:nil] withShape:@[ @(n) ] name:nil];
    cj = [g reshapeTensor:[g castTensor:cj toType:MPSDataTypeFloat32 name:nil] withShape:@[ @(n) ] name:nil];
    ck = [g reshapeTensor:[g castTensor:ck toType:MPSDataTypeFloat32 name:nil] withShape:@[ @(n) ] name:nil];

    MPSGraphTensor *sdx = [g constantWithScalar:(double)d->dt / (double)d->dx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sdy = [g constantWithScalar:(double)d->dt / (double)d->dy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *sdz = [g constantWithScalar:(double)d->dt / (double)d->dz dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hsdx = [g constantWithScalar:0.5 * (double)d->dt / (double)d->dx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hsdy = [g constantWithScalar:0.5 * (double)d->dt / (double)d->dy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hsdz = [g constantWithScalar:0.5 * (double)d->dt / (double)d->dz dataType:MPSDataTypeFloat32];

    // 2-iteration midpoint departure-point finding
    MPSGraphTensor *xm = [g subtractionWithPrimaryTensor:ci secondaryTensor:[g multiplicationWithPrimaryTensor:hsdx secondaryTensor:t_u name:nil] name:nil];
    MPSGraphTensor *ym = [g subtractionWithPrimaryTensor:cj secondaryTensor:[g multiplicationWithPrimaryTensor:hsdy secondaryTensor:t_v name:nil] name:nil];
    MPSGraphTensor *zm = [g subtractionWithPrimaryTensor:ck secondaryTensor:[g multiplicationWithPrimaryTensor:hsdz secondaryTensor:t_w name:nil] name:nil];
    MPSGraphTensor *um = mps_trilin(g, t_u, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);
    MPSGraphTensor *vm = mps_trilin(g, t_v, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);
    MPSGraphTensor *wm = mps_trilin(g, t_w, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);
    xm = [g subtractionWithPrimaryTensor:ci secondaryTensor:[g multiplicationWithPrimaryTensor:hsdx secondaryTensor:um name:nil] name:nil];
    ym = [g subtractionWithPrimaryTensor:cj secondaryTensor:[g multiplicationWithPrimaryTensor:hsdy secondaryTensor:vm name:nil] name:nil];
    zm = [g subtractionWithPrimaryTensor:ck secondaryTensor:[g multiplicationWithPrimaryTensor:hsdz secondaryTensor:wm name:nil] name:nil];
    um = mps_trilin(g, t_u, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);
    vm = mps_trilin(g, t_v, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);
    wm = mps_trilin(g, t_w, xm, ym, zm, nz, ny, nx, d->bc_x, d->bc_y, d->bc_z);

    MPSGraphTensor *xd = mps_bc_coord(g, [g subtractionWithPrimaryTensor:ci secondaryTensor:[g multiplicationWithPrimaryTensor:sdx secondaryTensor:um name:nil] name:nil], nx, d->bc_x);
    MPSGraphTensor *yd = mps_bc_coord(g, [g subtractionWithPrimaryTensor:cj secondaryTensor:[g multiplicationWithPrimaryTensor:sdy secondaryTensor:vm name:nil] name:nil], ny, d->bc_y);
    MPSGraphTensor *zd = mps_bc_coord(g, [g subtractionWithPrimaryTensor:ck secondaryTensor:[g multiplicationWithPrimaryTensor:sdz secondaryTensor:wm name:nil] name:nil], nz, d->bc_z);

    MPSGraphTensor *ixf = [g floorWithTensor:xd name:nil];
    MPSGraphTensor *iyf = [g floorWithTensor:yd name:nil];
    MPSGraphTensor *izf = [g floorWithTensor:zd name:nil];
    if (d->bc_x == BM_GFD_BC_CLAMP) {
        ixf = [g clampWithTensor:ixf minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                  maxValueTensor:[g constantWithScalar:(double)(nx - 2u) dataType:MPSDataTypeFloat32] name:nil];
    }
    if (d->bc_y == BM_GFD_BC_CLAMP) {
        iyf = [g clampWithTensor:iyf minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                  maxValueTensor:[g constantWithScalar:(double)(ny - 2u) dataType:MPSDataTypeFloat32] name:nil];
    }
    if (d->bc_z == BM_GFD_BC_CLAMP) {
        izf = [g clampWithTensor:izf minValueTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                  maxValueTensor:[g constantWithScalar:(double)(nz - 2u) dataType:MPSDataTypeFloat32] name:nil];
    }
    MPSGraphTensor *fx = [g subtractionWithPrimaryTensor:xd secondaryTensor:ixf name:nil];
    MPSGraphTensor *fy = [g subtractionWithPrimaryTensor:yd secondaryTensor:iyf name:nil];
    MPSGraphTensor *fz = [g subtractionWithPrimaryTensor:zd secondaryTensor:izf name:nil];

    // Catmull-Rom cubic weights
    MPSGraphTensor *(^cr_w)(MPSGraphTensor *, int) = ^(MPSGraphTensor *t, int which) {
      MPSGraphTensor *t2 = [g multiplicationWithPrimaryTensor:t secondaryTensor:t name:nil];
      MPSGraphTensor *t3 = [g multiplicationWithPrimaryTensor:t2 secondaryTensor:t name:nil];
      MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
      MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
      MPSGraphTensor *c15 = [g constantWithScalar:1.5 dataType:MPSDataTypeFloat32];
      MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
      MPSGraphTensor *c25 = [g constantWithScalar:2.5 dataType:MPSDataTypeFloat32];
      if (which == 0) {
          return [g subtractionWithPrimaryTensor:t2
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c05 secondaryTensor:[g additionWithPrimaryTensor:t secondaryTensor:t3 name:nil] name:nil]
                                            name:nil];
      } else if (which == 1) {
          return [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:c25 secondaryTensor:t2 name:nil] name:nil]
                              secondaryTensor:[g multiplicationWithPrimaryTensor:c15 secondaryTensor:t3 name:nil]
                                         name:nil];
      } else if (which == 2) {
          return [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c05 secondaryTensor:t name:nil]
                                                              secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:t2 name:nil]
                                                                         name:nil]
                                 secondaryTensor:[g multiplicationWithPrimaryTensor:c15 secondaryTensor:t3 name:nil]
                                            name:nil];
      }
      return [g multiplicationWithPrimaryTensor:c05 secondaryTensor:[g subtractionWithPrimaryTensor:t3 secondaryTensor:t2 name:nil] name:nil];
    };
    MPSGraphTensor *wx[4], *wy[4], *wz[4];
    for (int k = 0; k < 4; k++) {
        wx[k] = cr_w(fx, k); wy[k] = cr_w(fy, k); wz[k] = cr_w(fz, k);
    }
    MPSGraphTensor *wx4 = [g stackTensors:@[ wx[0], wx[1], wx[2], wx[3] ] axis:1 name:nil]; // [n, 4]
    MPSGraphTensor *ix = [g castTensor:ixf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *iy = [g castTensor:iyf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *iz = [g castTensor:izf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *s_y = [g constantWithScalar:(double)nx dataType:MPSDataTypeInt32];
    MPSGraphTensor *s_z = [g constantWithScalar:(double)(ny * nx) dataType:MPSDataTypeInt32];
    MPSGraphTensor *xs[4], *ys[4], *zs[4];
    for (int k = 0; k < 4; k++) {
        MPSGraphTensor *off = [g constantWithScalar:(double)(k - 1) dataType:MPSDataTypeInt32];
        xs[k] = mps_bc_idx(g, [g additionWithPrimaryTensor:ix secondaryTensor:off name:nil], nx, d->bc_x);
        ys[k] = [g multiplicationWithPrimaryTensor:mps_bc_idx(g, [g additionWithPrimaryTensor:iy secondaryTensor:off name:nil], ny, d->bc_y) secondaryTensor:s_y name:nil];
        zs[k] = [g multiplicationWithPrimaryTensor:mps_bc_idx(g, [g additionWithPrimaryTensor:iz secondaryTensor:off name:nil], nz, d->bc_z) secondaryTensor:s_z name:nil];
    }
    MPSGraphTensor *xs4 = [g stackTensors:@[ xs[0], xs[1], xs[2], xs[3] ] axis:1 name:nil]; // [n, 4]

    MPSGraphTensor *val = nil, *qmin = nil, *qmax = nil;
    for (int a = 0; a < 4; a++) {
        MPSGraphTensor *sy = nil;
        for (int b = 0; b < 4; b++) {
            MPSGraphTensor *byz = [g reshapeTensor:[g additionWithPrimaryTensor:zs[a] secondaryTensor:ys[b] name:nil]
                                         withShape:@[ @(n), @1 ]
                                              name:nil];
            MPSGraphTensor *idx4 = [g additionWithPrimaryTensor:byz secondaryTensor:xs4 name:nil];
            MPSGraphTensor *q4 = [g gatherWithUpdatesTensor:t_q indicesTensor:idx4 axis:0 batchDimensions:0 name:nil];
            MPSGraphTensor *sx = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:q4 secondaryTensor:wx4 name:nil]
                                                      axis:1
                                                      name:nil];
            sx = [g reshapeTensor:sx withShape:@[ @(n) ] name:nil];
            MPSGraphTensor *ty = [g multiplicationWithPrimaryTensor:sx secondaryTensor:wy[b] name:nil];
            sy = sy ? [g additionWithPrimaryTensor:sy secondaryTensor:ty name:nil] : ty;
            if (qm && (a == 1 || a == 2) && (b == 1 || b == 2)) {
                MPSGraphTensor *q12 = [g sliceTensor:q4 dimension:1 start:1 length:2 name:nil];
                MPSGraphTensor *mn = [g reshapeTensor:[g reductionMinimumWithTensor:q12 axis:1 name:nil] withShape:@[ @(n) ] name:nil];
                MPSGraphTensor *mx = [g reshapeTensor:[g reductionMaximumWithTensor:q12 axis:1 name:nil] withShape:@[ @(n) ] name:nil];
                qmin = qmin ? [g minimumWithPrimaryTensor:qmin secondaryTensor:mn name:nil] : mn;
                qmax = qmax ? [g maximumWithPrimaryTensor:qmax secondaryTensor:mx name:nil] : mx;
            }
        }
        MPSGraphTensor *tz = [g multiplicationWithPrimaryTensor:sy secondaryTensor:wz[a] name:nil];
        val = val ? [g additionWithPrimaryTensor:val secondaryTensor:tz name:nil] : tz;
    }
    if (qm) {
        val = [g clampWithTensor:val minValueTensor:qmin maxValueTensor:qmax name:nil];
    }

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE] shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in1[VS_BASE] shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in2[VS_BASE] shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_w = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in3[VS_BASE] shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE] shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ping = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ping shape:@[ @(n) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pong = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_pong shape:@[ @(n) ] dataType:MPSDataTypeFloat32];

    const struct {
        const char *name;
        MPSGraphOptimization opt;
        int ex;
    } cfgs[4] = {{"mps.exL1", MPSGraphOptimizationLevel1, 1},
                 {"mps.exL0", MPSGraphOptimizationLevel0, 1},
                 {"mps.l1", MPSGraphOptimizationLevel1, 0},
                 {"mps.l0", MPSGraphOptimizationLevel0, 0}};
    for (int i = 0; i < 4; i++) {
        BMVsGfdStep *tmpl = compile_gfd_step(
            g, @{t_q : td_in, t_u : td_u, t_v : td_v, t_w : td_w},
            @{val : (d->n_steps == 1u ? td_out : td_ping)}, cfgs[i].opt, cfgs[i].ex);
        if (tmpl == nil) continue;
        BMVsGfdCand *c = [BMVsGfdCand new];
        c.name = [NSString stringWithUTF8String:cfgs[i].name];
        c.kind = GFD_CAND_MPSG;
        c.useExec = cfgs[i].ex;
        c.optLevel = cfgs[i].opt;
        c.nSteps = d->n_steps;
        if (d->n_steps == 1u) {
            c.singleStep = tmpl;
        } else {
            c.stepFirst = tmpl;
            c.stepEven = clone_gfd_step(tmpl, @{t_q : td_pong, t_u : td_u, t_v : td_v, t_w : td_w}, @{val : td_ping});
            c.stepOdd = clone_gfd_step(tmpl, @{t_q : td_ping, t_u : td_u, t_v : td_v, t_w : td_w}, @{val : td_pong});
            c.stepLastEven = clone_gfd_step(tmpl, @{t_q : td_pong, t_u : td_u, t_v : td_v, t_w : td_w}, @{val : td_out});
            c.stepLastOdd = clone_gfd_step(tmpl, @{t_q : td_ping, t_u : td_u, t_v : td_v, t_w : td_w}, @{val : td_out});
        }
        c.ownedBufs = @[ b_ping, b_pong ];
        [st->cands addObject:c];
    }
}

static void add_mpsg_baroclinic(gfd_vs_state *st)
{
    const bm_gfd_baroclinic_desc *d = &st->baro_d;
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
    const int lin = (d->flags & BM_GFD_FLAG_BARO_LINEAR) != 0u;

    id<MTLBuffer> pu0 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pv0 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pt0 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pe0 = new_gfd_shared(n2 * sizeof(float));
    id<MTLBuffer> pu1 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pv1 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pt1 = new_gfd_shared(n3 * sizeof(float));
    id<MTLBuffer> pe1 = new_gfd_shared(n2 * sizeof(float));
    if (!pu0 || !pv0 || !pt0 || !pe0 || !pu1 || !pv1 || !pt1 || !pe1) return;

    MPSGraph *g = [MPSGraph new];
    NSArray<NSNumber *> *sh3 = @[ @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *sh2 = @[ @(ny), @(nx) ];
    MPSGraphTensor *t_u = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"u"];
    MPSGraphTensor *t_v = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *t_t = [g placeholderWithShape:sh3 dataType:MPSDataTypeFloat32 name:@"t"];
    MPSGraphTensor *t_e = [g placeholderWithShape:sh2 dataType:MPSDataTypeFloat32 name:@"e"];
    MPSGraphTensor *t_inv_u = [g placeholderWithShape:@[ @(nz), @(nz) ] dataType:MPSDataTypeFloat32 name:@"iu"];
    MPSGraphTensor *t_inv_t = [g placeholderWithShape:@[ @(nz), @(nz) ] dataType:MPSDataTypeFloat32 name:@"it"];
    MPSGraphTensor *t_fj = [g placeholderWithShape:@[ @1, @(ny), @1 ] dataType:MPSDataTypeFloat32 name:@"fj"];
    MPSGraphTensor *t_fjv = [g placeholderWithShape:@[ @1, @(ny), @1 ] dataType:MPSDataTypeFloat32 name:@"fjv"];

    // Periodic neighbor rolls
    MPSGraphTensor *u_l = mps_roll(g, t_u, 2, 1, (NSInteger)nx);
    MPSGraphTensor *u_r = mps_roll(g, t_u, 2, -1, (NSInteger)nx);
    MPSGraphTensor *u_d = mps_roll(g, t_u, 1, 1, (NSInteger)ny);
    MPSGraphTensor *u_u = mps_roll(g, t_u, 1, -1, (NSInteger)ny);
    MPSGraphTensor *u_ul = mps_roll(g, u_u, 2, 1, (NSInteger)nx);

    MPSGraphTensor *v_l = mps_roll(g, t_v, 2, 1, (NSInteger)nx);
    MPSGraphTensor *v_r = mps_roll(g, t_v, 2, -1, (NSInteger)nx);
    MPSGraphTensor *v_d = mps_roll(g, t_v, 1, 1, (NSInteger)ny);
    MPSGraphTensor *v_u = mps_roll(g, t_v, 1, -1, (NSInteger)ny);
    MPSGraphTensor *v_dr = mps_roll(g, v_d, 2, -1, (NSInteger)nx);

    MPSGraphTensor *t_l = mps_roll(g, t_t, 2, 1, (NSInteger)nx);
    MPSGraphTensor *t_r = mps_roll(g, t_t, 2, -1, (NSInteger)nx);
    MPSGraphTensor *t_d = mps_roll(g, t_t, 1, 1, (NSInteger)ny);
    MPSGraphTensor *t_u_ = mps_roll(g, t_t, 1, -1, (NSInteger)ny);

    double inv_dx = 1.0 / (double)d->dx, inv_dy = 1.0 / (double)d->dy;
    MPSGraphTensor *c_idx = [g constantWithScalar:inv_dx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_idy = [g constantWithScalar:inv_dy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hidx = [g constantWithScalar:0.5 * inv_dx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hidy = [g constantWithScalar:0.5 * inv_dy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hidz = [g constantWithScalar:0.5 / (double)d->dz dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_nuh_x = [g constantWithScalar:(double)d->nu_h * inv_dx * inv_dx dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_nuh_y = [g constantWithScalar:(double)d->nu_h * inv_dy * inv_dy dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt = [g constantWithScalar:(double)d->dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_g = [g constantWithScalar:(double)d->gravity dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dzb = [g constantWithScalar:(double)d->gravity * (double)d->alpha_t * (double)d->dz dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_025 = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_ndz = [g constantWithScalar:-(double)d->dz dataType:MPSDataTypeFloat32];

    // 1. Bottom-up continuity w, forward free-surface eta, downward hydrostatic phi
    MPSGraphTensor *divh = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_idx secondaryTensor:[g subtractionWithPrimaryTensor:t_u secondaryTensor:u_l name:nil] name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:c_idy secondaryTensor:[g subtractionWithPrimaryTensor:t_v secondaryTensor:v_d name:nil] name:nil]
                                                   name:nil];
    MPSGraphTensor *w_vel = [g multiplicationWithPrimaryTensor:c_ndz
                                               secondaryTensor:[g cumulativeSumWithTensor:divh axis:0 exclusive:YES reverse:YES name:nil]
                                                          name:nil];
    MPSGraphTensor *w_top = [g reshapeTensor:[g multiplicationWithPrimaryTensor:c_ndz secondaryTensor:[g reductionSumWithTensor:divh axis:0 name:nil] name:nil] withShape:sh2 name:nil];
    MPSGraphTensor *e_new = [g additionWithPrimaryTensor:t_e secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:w_top name:nil] name:nil];

    MPSGraphTensor *b_dz = [g multiplicationWithPrimaryTensor:t_t secondaryTensor:c_dzb name:nil];
    MPSGraphTensor *cs = [g cumulativeSumWithTensor:b_dz axis:0 exclusive:NO reverse:NO name:nil];
    MPSGraphTensor *ge = [g reshapeTensor:[g multiplicationWithPrimaryTensor:e_new secondaryTensor:c_g name:nil]
                                withShape:@[ @1, @(ny), @(nx) ]
                                     name:nil];
    MPSGraphTensor *p = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:ge secondaryTensor:cs name:nil]
                                     secondaryTensor:[g multiplicationWithPrimaryTensor:c_05 secondaryTensor:b_dz name:nil]
                                                name:nil];
    MPSGraphTensor *p_r = mps_roll(g, p, 2, -1, (NSInteger)nx);
    MPSGraphTensor *p_u = mps_roll(g, p, 1, -1, (NSInteger)ny);

    MPSGraphTensor *v_at_u = [g multiplicationWithPrimaryTensor:c_025
                                                secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:t_v secondaryTensor:v_r name:nil]
                                                                             secondaryTensor:[g additionWithPrimaryTensor:v_d secondaryTensor:v_dr name:nil]
                                                                                        name:nil]
                                                           name:nil];
    MPSGraphTensor *u_at_v = [g multiplicationWithPrimaryTensor:c_025
                                                secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:t_u secondaryTensor:u_l name:nil]
                                                                             secondaryTensor:[g additionWithPrimaryTensor:u_u secondaryTensor:u_ul name:nil]
                                                                                        name:nil]
                                                           name:nil];

    MPSGraphTensor *lap_u = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_x secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:u_r secondaryTensor:u_l name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_u name:nil] name:nil] name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_y secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:u_u secondaryTensor:u_d name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_u name:nil] name:nil] name:nil]
                                                    name:nil];
    MPSGraphTensor *lap_v = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_x secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:v_r secondaryTensor:v_l name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_v name:nil] name:nil] name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_y secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:v_u secondaryTensor:v_d name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_v name:nil] name:nil] name:nil]
                                                    name:nil];
    MPSGraphTensor *lap_t = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_x secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:t_r secondaryTensor:t_l name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_t name:nil] name:nil] name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c_nuh_y secondaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:t_u_ secondaryTensor:t_d name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:c_2 secondaryTensor:t_t name:nil] name:nil] name:nil]
                                                    name:nil];

    MPSGraphTensor *du_dt = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_fj secondaryTensor:v_at_u name:nil] secondaryTensor:lap_u name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:c_idx secondaryTensor:[g subtractionWithPrimaryTensor:p_r secondaryTensor:p name:nil] name:nil]
                                                       name:nil];
    MPSGraphTensor *dv_dt = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:lap_v secondaryTensor:[g multiplicationWithPrimaryTensor:t_fjv secondaryTensor:u_at_v name:nil] name:nil]
                                            secondaryTensor:[g multiplicationWithPrimaryTensor:c_idy secondaryTensor:[g subtractionWithPrimaryTensor:p_u secondaryTensor:p name:nil] name:nil]
                                                       name:nil];
    MPSGraphTensor *dt_dt = lap_t;

    if (!lin) {
        MPSGraphTensor *adv_u = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_u secondaryTensor:c_hidx name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:u_r secondaryTensor:u_l name:nil] name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:v_at_u secondaryTensor:c_hidy name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:u_u secondaryTensor:u_d name:nil] name:nil]
                                                        name:nil];
        MPSGraphTensor *adv_v = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:u_at_v secondaryTensor:c_hidx name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:v_r secondaryTensor:v_l name:nil] name:nil]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:t_v secondaryTensor:c_hidy name:nil] secondaryTensor:[g subtractionWithPrimaryTensor:v_u secondaryTensor:v_d name:nil] name:nil]
                                                        name:nil];
        MPSGraphTensor *fx_r = [g multiplicationWithPrimaryTensor:t_u secondaryTensor:[g additionWithPrimaryTensor:t_t secondaryTensor:t_r name:nil] name:nil];
        MPSGraphTensor *fx_l = [g multiplicationWithPrimaryTensor:u_l secondaryTensor:[g additionWithPrimaryTensor:t_l secondaryTensor:t_t name:nil] name:nil];
        MPSGraphTensor *fy_u = [g multiplicationWithPrimaryTensor:t_v secondaryTensor:[g additionWithPrimaryTensor:t_t secondaryTensor:t_u_ name:nil] name:nil];
        MPSGraphTensor *fy_d = [g multiplicationWithPrimaryTensor:v_d secondaryTensor:[g additionWithPrimaryTensor:t_d secondaryTensor:t_t name:nil] name:nil];
        // Vertical conservative flux fzb[k] = w[k] * 0.5 * (t[k] + t[k+1]) for k < nz-1, 0 at bottom
        MPSGraphTensor *z_sl = [g constantWithScalar:0.0 shape:@[ @1, @(ny), @(nx) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_dn = [g concatTensors:@[ [g sliceTensor:t_t dimension:0 start:1 length:(NSInteger)(nz - 1u) name:nil], z_sl ] dimension:0 name:nil];
        MPSGraphTensor *fzb_int = [g multiplicationWithPrimaryTensor:[g sliceTensor:w_vel dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil]
                                                     secondaryTensor:[g additionWithPrimaryTensor:[g sliceTensor:t_t dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil]
                                                                                  secondaryTensor:[g sliceTensor:t_dn dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil]
                                                                                             name:nil]
                                                                name:nil];
        MPSGraphTensor *fzb = [g concatTensors:@[ fzb_int, z_sl ] dimension:0 name:nil];
        MPSGraphTensor *fzt = [g concatTensors:@[ z_sl, fzb_int ] dimension:0 name:nil];
        MPSGraphTensor *adv_t = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_hidx secondaryTensor:[g subtractionWithPrimaryTensor:fx_r secondaryTensor:fx_l name:nil] name:nil]
                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:c_hidy secondaryTensor:[g subtractionWithPrimaryTensor:fy_u secondaryTensor:fy_d name:nil] name:nil]
                                                                                        name:nil]
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:c_hidz secondaryTensor:[g subtractionWithPrimaryTensor:fzb secondaryTensor:fzt name:nil] name:nil]
                                                           name:nil];
        du_dt = [g subtractionWithPrimaryTensor:du_dt secondaryTensor:adv_u name:nil];
        dv_dt = [g subtractionWithPrimaryTensor:dv_dt secondaryTensor:adv_v name:nil];
        dt_dt = [g subtractionWithPrimaryTensor:dt_dt secondaryTensor:adv_t name:nil];
    }

    MPSGraphTensor *ru = [g reshapeTensor:[g additionWithPrimaryTensor:t_u secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:du_dt name:nil] name:nil] withShape:@[ @(nz), @(n2) ] name:nil];
    MPSGraphTensor *rv = [g reshapeTensor:[g additionWithPrimaryTensor:t_v secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:dv_dt name:nil] name:nil] withShape:@[ @(nz), @(n2) ] name:nil];
    MPSGraphTensor *rt = [g reshapeTensor:[g additionWithPrimaryTensor:t_t secondaryTensor:[g multiplicationWithPrimaryTensor:c_dt secondaryTensor:dt_dt name:nil] name:nil] withShape:@[ @(nz), @(n2) ] name:nil];

    // Exact batched vertical implicit tridiagonal solve via GEMM!
    MPSGraphTensor *u_new = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_inv_u secondaryTensor:ru name:nil] withShape:sh3 name:nil];
    MPSGraphTensor *v_new = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_inv_u secondaryTensor:rv name:nil] withShape:sh3 name:nil];
    MPSGraphTensor *t_new = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:t_inv_t secondaryTensor:rt name:nil] withShape:sh3 name:nil];

    id<MTLBuffer> b_fjv = new_gfd_shared((size_t)ny * sizeof(float));
    if (!b_fjv) return;
    for (uint32_t j = 0u; j < ny; j++) {
        ((float *)b_fjv.contents)[j] =
            d->f0 + d->beta * ((float)j + 0.5f - 0.5f * (float)(ny - 1u)) * d->dy;
    }

    MPSGraphTensorData *td_iu = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_inv_u shape:@[ @(nz), @(nz) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_it = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_inv_t shape:@[ @(nz), @(nz) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fj = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_cor_f shape:@[ @1, @(ny), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fjv = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_fjv shape:@[ @1, @(ny), @1 ] dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *in_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *in_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in1[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *in_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in2[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *in_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in3[VS_BASE] shape:sh2 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *out_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *out_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out1[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *out_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out2[VS_BASE] shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *out_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out3[VS_BASE] shape:sh2 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *p0_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:pu0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p0_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:pv0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p0_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:pt0 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p0_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:pe0 shape:sh2 dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *p1_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:pu1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p1_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:pv1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p1_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:pt1 shape:sh3 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *p1_e = [[MPSGraphTensorData alloc] initWithMTLBuffer:pe1 shape:sh2 dataType:MPSDataTypeFloat32];

    NSDictionary *f_in = @{t_u : in_u, t_v : in_v, t_t : in_t, t_e : in_e, t_inv_u : td_iu, t_inv_t : td_it, t_fj : td_fj, t_fjv : td_fjv};
    NSDictionary *f_p0 = @{t_u : p0_u, t_v : p0_v, t_t : p0_t, t_e : p0_e, t_inv_u : td_iu, t_inv_t : td_it, t_fj : td_fj, t_fjv : td_fjv};
    NSDictionary *f_p1 = @{t_u : p1_u, t_v : p1_v, t_t : p1_t, t_e : p1_e, t_inv_u : td_iu, t_inv_t : td_it, t_fj : td_fj, t_fjv : td_fjv};
    NSDictionary *r_out = @{u_new : out_u, v_new : out_v, t_new : out_t, e_new : out_e};
    NSDictionary *r_p0 = @{u_new : p0_u, v_new : p0_v, t_new : p0_t, e_new : p0_e};
    NSDictionary *r_p1 = @{u_new : p1_u, v_new : p1_v, t_new : p1_t, e_new : p1_e};

    const struct {
        const char *name;
        MPSGraphOptimization opt;
        int ex;
    } cfgs[4] = {{"mps.exL1", MPSGraphOptimizationLevel1, 1},
                 {"mps.exL0", MPSGraphOptimizationLevel0, 1},
                 {"mps.l1", MPSGraphOptimizationLevel1, 0},
                 {"mps.l0", MPSGraphOptimizationLevel0, 0}};
    for (int i = 0; i < 4; i++) {
        BMVsGfdStep *tmpl = compile_gfd_step(g, f_in, (d->n_steps == 1u ? r_out : r_p0), cfgs[i].opt, cfgs[i].ex);
        if (tmpl == nil) continue;
        BMVsGfdCand *c = [BMVsGfdCand new];
        c.name = [NSString stringWithUTF8String:cfgs[i].name];
        c.kind = GFD_CAND_MPSG;
        c.useExec = cfgs[i].ex;
        c.optLevel = cfgs[i].opt;
        c.nSteps = d->n_steps;
        if (d->n_steps == 1u) {
            c.singleStep = tmpl;
        } else {
            c.stepFirst = tmpl;
            c.stepEven = clone_gfd_step(tmpl, f_p1, r_p0);
            c.stepOdd = clone_gfd_step(tmpl, f_p0, r_p1);
            c.stepLastEven = clone_gfd_step(tmpl, f_p1, r_out);
            c.stepLastOdd = clone_gfd_step(tmpl, f_p0, r_out);
        }
        c.ownedBufs = @[ pu0, pv0, pt0, pe0, pu1, pv1, pt1, pe1, b_fjv ];
        [st->cands addObject:c];
    }
}

static void add_mpsg_swe(gfd_vs_state *st)
{
    const bm_gfd_swe_desc *d = &st->swe_d;
    const uint32_t L = d->l_max, Nlat = d->n_lat, Nlon = d->n_lon;
    const uint32_t nh = st->n_half, nlh = st->n_lh;
    const uint32_t n_h = Nlon / 2u + 1u;
    const uint32_t M1 = L + 1u;
    const float R = d->radius, invR = 1.0f / R, Om = d->omega, pb = d->phi_bar;

    // Precompute spectral tables in rectangular [M1, nlh, 2(even/odd)] layout:
    // inv_lap [M1, nlh, 2], lap [M1, nlh, 2], m_val [M1, 1, 1], valid_mask [M1, nlh, 2]
    const size_t sp_el = (size_t)M1 * nlh * 2u;
    id<MTLBuffer> b_ilap = new_gfd_shared(sp_el * sizeof(float));
    id<MTLBuffer> b_lap = new_gfd_shared(sp_el * sizeof(float));
    id<MTLBuffer> b_mval = new_gfd_shared((size_t)M1 * sizeof(float));
    id<MTLBuffer> b_mask = new_gfd_shared(sp_el * sizeof(float));
    id<MTLBuffer> b_m0mask = new_gfd_shared((size_t)M1 * 2u * sizeof(float));
    id<MTLBuffer> b_fcor = new_gfd_shared((size_t)Nlat * sizeof(float));
    id<MTLBuffer> b_is2 = new_gfd_shared((size_t)Nlat * sizeof(float));
    // Ping-pong spectral state buffers: [3, M1, nlh, 2(par), 2(re/im)]
    const size_t st_bytes = 3u * sp_el * 2u * sizeof(float);
    id<MTLBuffer> b_s0 = new_gfd_shared(st_bytes);
    id<MTLBuffer> b_s1 = new_gfd_shared(st_bytes);
    if (!b_ilap || !b_lap || !b_mval || !b_mask || !b_m0mask || !b_fcor ||
        !b_is2 || !b_s0 || !b_s1) {
        return;
    }
    float *ilap = (float *)b_ilap.contents, *lap = (float *)b_lap.contents;
    float *mval = (float *)b_mval.contents, *msk = (float *)b_mask.contents;
    float *m0m = (float *)b_m0mask.contents;
    for (uint32_t m = 0u; m <= L; m++) {
        mval[m] = (float)m;
        m0m[2u * m + 0u] = 1.0f;
        m0m[2u * m + 1u] = (m == 0u) ? 0.0f : 1.0f;
        for (uint32_t k = 0u; k < nlh; k++) {
            for (uint32_t p = 0u; p < 2u; p++) {
                uint32_t l = m + 2u * k + p;
                size_t o = ((size_t)m * nlh + k) * 2u + p;
                if (l <= L) {
                    msk[o] = 1.0f;
                    double ll = (double)l * (double)(l + 1u);
                    lap[o] = (float)(ll / ((double)R * (double)R));
                    ilap[o] = (l > 0u) ? (float)(-(double)R * (double)R / ll) : 0.0f;
                } else {
                    msk[o] = 0.0f; lap[o] = 0.0f; ilap[o] = 0.0f;
                }
            }
        }
    }
    for (uint32_t j = 0u; j < Nlat; j++) {
        ((float *)b_fcor.contents)[j] = (float)(2.0 * (double)Om * st->gl_mu[j]);
        double s2 = 1.0 - st->gl_mu[j] * st->gl_mu[j];
        ((float *)b_is2.contents)[j] = (float)(1.0 / (s2 > 1e-30 ? s2 : 1e-30));
    }

    // Helper block to build Forward SHT [F, Nlat, Nlon] -> [F, M1, nlh, 2(par), 2(re/im)]
    MPSGraphTensor *(^build_fwd)(MPSGraph *, MPSGraphTensor *, uint32_t,
                                 MPSGraphTensor *, MPSGraphTensor *) =
        ^(MPSGraph *g, MPSGraphTensor *grid, uint32_t F, MPSGraphTensor *pwe,
          MPSGraphTensor *pwo) {
          MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
          fd.inverse = NO;
          fd.scalingMode = MPSGraphFFTScalingModeNone;
          fd.roundToOddHermitean = NO;
          MPSGraphTensor *fc = [g realToHermiteanFFTWithTensor:grid axes:@[ @2 ] descriptor:fd name:nil];
          fc = [g sliceTensor:fc dimension:2 start:0 length:(NSInteger)M1 name:nil];
          MPSGraphTensor *ri = [g stackTensors:@[ [g realPartOfTensor:fc name:nil],
                                                  [g imaginaryPartOfTensor:fc name:nil] ]
                                          axis:3
                                          name:nil]; // [F, Nlat, M1, 2]
          MPSGraphTensor *no = [g sliceTensor:ri dimension:1 start:0 length:(NSInteger)nh name:nil];
          MPSGraphTensor *so = [g reverseTensor:[g sliceTensor:ri dimension:1 start:(NSInteger)(Nlat - nh) length:(NSInteger)nh name:nil]
                                           axes:@[ @1 ]
                                           name:nil];
          MPSGraphTensor *fe = [g reshapeTensor:[g transposeTensor:[g additionWithPrimaryTensor:no secondaryTensor:so name:nil]
                                                       permutation:@[ @2, @1, @0, @3 ]
                                                              name:nil]
                                      withShape:@[ @(M1), @(nh), @(2u * F) ]
                                           name:nil];
          MPSGraphTensor *fo = [g reshapeTensor:[g transposeTensor:[g subtractionWithPrimaryTensor:no secondaryTensor:so name:nil]
                                                       permutation:@[ @2, @1, @0, @3 ]
                                                              name:nil]
                                      withShape:@[ @(M1), @(nh), @(2u * F) ]
                                           name:nil];
          MPSGraphTensor *oe = [g matrixMultiplicationWithPrimaryTensor:pwe secondaryTensor:fe name:nil];
          MPSGraphTensor *oo = [g matrixMultiplicationWithPrimaryTensor:pwo secondaryTensor:fo name:nil];
          // [M1, nlh, 2, F, 2] -> [F, M1, nlh, 2, 2]
          MPSGraphTensor *st_t = [g reshapeTensor:[g stackTensors:@[ oe, oo ] axis:2 name:nil]
                                        withShape:@[ @(M1), @(nlh), @2, @(F), @2 ]
                                             name:nil];
          return [g transposeTensor:st_t permutation:@[ @3, @0, @1, @2, @4 ] name:nil];
        };

    // Helper block to build Inverse SHT [F, M1, nlh, 2, 2] -> [F, Nlat, Nlon]
    MPSGraphTensor *(^build_inv)(MPSGraph *, MPSGraphTensor *, uint32_t,
                                 MPSGraphTensor *, MPSGraphTensor *) =
        ^(MPSGraph *g, MPSGraphTensor *sp, uint32_t F, MPSGraphTensor *pe,
          MPSGraphTensor *po) {
          // sp: [F, M1, nlh, 2(par), 2(re/im)] -> split par 0/1 -> [M1, nlh, 2*F]
          MPSGraphTensor *se = [g reshapeTensor:[g transposeTensor:[g sliceTensor:sp dimension:3 start:0 length:1 name:nil]
                                                       permutation:@[ @1, @2, @0, @4, @3 ]
                                                              name:nil]
                                      withShape:@[ @(M1), @(nlh), @(2u * F) ]
                                           name:nil];
          MPSGraphTensor *so = [g reshapeTensor:[g transposeTensor:[g sliceTensor:sp dimension:3 start:1 length:1 name:nil]
                                                       permutation:@[ @1, @2, @0, @4, @3 ]
                                                              name:nil]
                                      withShape:@[ @(M1), @(nlh), @(2u * F) ]
                                           name:nil];
          MPSGraphTensor *pet = [g transposeTensor:pe dimension:1 withDimension:2 name:nil];
          MPSGraphTensor *pot = [g transposeTensor:po dimension:1 withDimension:2 name:nil];
          MPSGraphTensor *ge = [g matrixMultiplicationWithPrimaryTensor:pet secondaryTensor:se name:nil];
          MPSGraphTensor *go = [g matrixMultiplicationWithPrimaryTensor:pot secondaryTensor:so name:nil];
          MPSGraphTensor *gn = [g additionWithPrimaryTensor:ge secondaryTensor:go name:nil];
          MPSGraphTensor *gs = [g subtractionWithPrimaryTensor:ge secondaryTensor:go name:nil];
          if (Nlat & 1u) gs = [g sliceTensor:gs dimension:1 start:0 length:(NSInteger)(nh - 1u) name:nil];
          gs = [g reverseTensor:gs axes:@[ @1 ] name:nil];
          MPSGraphTensor *ga = [g reshapeTensor:[g concatTensors:@[ gn, gs ] dimension:1 name:nil]
                                      withShape:@[ @(M1), @(Nlat), @(F), @2 ]
                                           name:nil];
          ga = [g transposeTensor:ga permutation:@[ @2, @1, @0, @3 ] name:nil]; // [F, Nlat, M1, 2]
          if (n_h > M1) {
              MPSGraphTensor *zp = [g constantWithScalar:0.0 shape:@[ @(F), @(Nlat), @(n_h - M1), @2 ] dataType:MPSDataTypeFloat32];
              ga = [g concatTensors:@[ ga, zp ] dimension:2 name:nil];
          }
          MPSGraphTensor *re = [g reshapeTensor:[g sliceTensor:ga dimension:3 start:0 length:1 name:nil] withShape:@[ @(F), @(Nlat), @(n_h) ] name:nil];
          MPSGraphTensor *im = [g reshapeTensor:[g sliceTensor:ga dimension:3 start:1 length:1 name:nil] withShape:@[ @(F), @(Nlat), @(n_h) ] name:nil];
          MPSGraphTensor *z0 = [g constantWithScalar:0.0 shape:@[ @(F), @(Nlat), @1 ] dataType:MPSDataTypeFloat32];
          im = [g concatTensors:@[ z0, [g sliceTensor:im dimension:2 start:1 length:(NSInteger)(n_h - 1u) name:nil] ] dimension:2 name:nil];
          MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
          fd.inverse = YES;
          fd.scalingMode = MPSGraphFFTScalingModeNone;
          fd.roundToOddHermitean = NO;
          return [g HermiteanToRealFFTWithTensor:[g complexTensorWithRealTensor:re imaginaryTensor:im name:nil]
                                            axes:@[ @2 ]
                                      descriptor:fd
                                            name:nil];
        };

    // 1. Pre-step graph: (zi, di, pi) -> spec0 [3, M1, nlh, 2, 2] (with phi' = phi - phi_bar)
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_zi = [g_pre placeholderWithShape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32 name:@"zi"];
    MPSGraphTensor *pre_di = [g_pre placeholderWithShape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32 name:@"di"];
    MPSGraphTensor *pre_pi = [g_pre placeholderWithShape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32 name:@"pi"];
    MPSGraphTensor *pre_pwe = [g_pre placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pwe"];
    MPSGraphTensor *pre_pwo = [g_pre placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pwo"];
    MPSGraphTensor *pre_msk = [g_pre placeholderWithShape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32 name:@"msk"];
    MPSGraphTensor *pre_m0 = [g_pre placeholderWithShape:@[ @1, @(M1), @1, @1, @2 ] dataType:MPSDataTypeFloat32 name:@"m0"];
    MPSGraphTensor *pre_pp = [g_pre subtractionWithPrimaryTensor:pre_pi
                                                 secondaryTensor:[g_pre constantWithScalar:(double)pb dataType:MPSDataTypeFloat32]
                                                            name:nil];
    MPSGraphTensor *pre_g3 = [g_pre stackTensors:@[ pre_zi, pre_di, pre_pp ] axis:0 name:nil];
    MPSGraphTensor *pre_sp = build_fwd(g_pre, pre_g3, 3u, pre_pwe, pre_pwo);
    pre_sp = [g_pre multiplicationWithPrimaryTensor:[g_pre multiplicationWithPrimaryTensor:pre_sp secondaryTensor:pre_msk name:nil]
                                    secondaryTensor:pre_m0
                                               name:nil];

    // 2. Post-step graph: spec [3, M1, nlh, 2, 2] -> (zo, do, po)
    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *post_sp = [g_post placeholderWithShape:@[ @3, @(M1), @(nlh), @2, @2 ] dataType:MPSDataTypeFloat32 name:@"sp"];
    MPSGraphTensor *post_pe = [g_post placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pe"];
    MPSGraphTensor *post_po = [g_post placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"po"];
    MPSGraphTensor *post_g3 = build_inv(g_post, post_sp, 3u, post_pe, post_po);
    MPSGraphTensor *post_zo = [g_post reshapeTensor:[g_post sliceTensor:post_g3 dimension:0 start:0 length:1 name:nil] withShape:@[ @(Nlat), @(Nlon) ] name:nil];
    MPSGraphTensor *post_do = [g_post reshapeTensor:[g_post sliceTensor:post_g3 dimension:0 start:1 length:1 name:nil] withShape:@[ @(Nlat), @(Nlon) ] name:nil];
    MPSGraphTensor *post_po_ = [g_post additionWithPrimaryTensor:[g_post reshapeTensor:[g_post sliceTensor:post_g3 dimension:0 start:2 length:1 name:nil] withShape:@[ @(Nlat), @(Nlon) ] name:nil]
                                                 secondaryTensor:[g_post constantWithScalar:(double)pb dataType:MPSDataTypeFloat32]
                                                            name:nil];

    // 3. Single RK4 step graph: spec_in [3, M1, nlh, 2, 2] -> spec_out [3, M1, nlh, 2, 2]
    MPSGraph *g_rk = [MPSGraph new];
    MPSGraphTensor *rk_in = [g_rk placeholderWithShape:@[ @3, @(M1), @(nlh), @2, @2 ] dataType:MPSDataTypeFloat32 name:@"s"];
    MPSGraphTensor *rk_pe = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pe"];
    MPSGraphTensor *rk_po = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"po"];
    MPSGraphTensor *rk_pwe = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pwe"];
    MPSGraphTensor *rk_pwo = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"pwo"];
    MPSGraphTensor *rk_dpe = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"dpe"];
    MPSGraphTensor *rk_dpo = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"dpo"];
    MPSGraphTensor *rk_dpwe = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"dpwe"];
    MPSGraphTensor *rk_dpwo = [g_rk placeholderWithShape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32 name:@"dpwo"];
    MPSGraphTensor *rk_ilap = [g_rk placeholderWithShape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32 name:@"ilap"];
    MPSGraphTensor *rk_lap = [g_rk placeholderWithShape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32 name:@"lap"];
    MPSGraphTensor *rk_mv = [g_rk placeholderWithShape:@[ @1, @(M1), @1, @1, @1 ] dataType:MPSDataTypeFloat32 name:@"mv"];
    MPSGraphTensor *rk_msk = [g_rk placeholderWithShape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32 name:@"msk"];
    MPSGraphTensor *rk_m0 = [g_rk placeholderWithShape:@[ @1, @(M1), @1, @1, @2 ] dataType:MPSDataTypeFloat32 name:@"m0"];
    MPSGraphTensor *rk_fcor = [g_rk placeholderWithShape:@[ @1, @(Nlat), @1 ] dataType:MPSDataTypeFloat32 name:@"fcor"];
    MPSGraphTensor *rk_is2 = [g_rk placeholderWithShape:@[ @1, @(Nlat), @1 ] dataType:MPSDataTypeFloat32 name:@"is2"];

    MPSGraphTensor *rk_pet = [g_rk transposeTensor:rk_pe dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *rk_pot = [g_rk transposeTensor:rk_po dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *rk_dpet = [g_rk transposeTensor:rk_dpe dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *rk_dpot = [g_rk transposeTensor:rk_dpo dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *c_invR = [g_rk constantWithScalar:(double)invR dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_ninvR = [g_rk constantWithScalar:-(double)invR dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_pb = [g_rk constantWithScalar:(double)pb dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_05 = [g_rk constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt = [g_rk constantWithScalar:(double)d->dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_hdt = [g_rk constantWithScalar:0.5 * (double)d->dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_dt6 = [g_rk constantWithScalar:(double)d->dt / 6.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_2 = [g_rk constantWithScalar:2.0 dataType:MPSDataTypeFloat32];

    // Helper: multiply complex [..., 2] by i*m: (re, im) -> (-m*im, m*re)
    MPSGraphTensor *(^mul_im)(MPSGraphTensor *) = ^(MPSGraphTensor *x) {
      MPSGraphTensor *xr = [g_rk sliceTensor:x dimension:4 start:0 length:1 name:nil];
      MPSGraphTensor *xi = [g_rk sliceTensor:x dimension:4 start:1 length:1 name:nil];
      MPSGraphTensor *nr = [g_rk negativeWithTensor:[g_rk multiplicationWithPrimaryTensor:rk_mv secondaryTensor:xi name:nil] name:nil];
      MPSGraphTensor *ni = [g_rk multiplicationWithPrimaryTensor:rk_mv secondaryTensor:xr name:nil];
      return [g_rk concatTensors:@[ nr, ni ] dimension:4 name:nil];
    };

    MPSGraphTensor *(^rk_rhs)(MPSGraphTensor *) = ^(MPSGraphTensor *s3) {
      MPSGraphTensor *cz = [g_rk sliceTensor:s3 dimension:0 start:0 length:1 name:nil];
      MPSGraphTensor *cd = [g_rk sliceTensor:s3 dimension:0 start:1 length:1 name:nil];
      MPSGraphTensor *cp = [g_rk sliceTensor:s3 dimension:0 start:2 length:1 name:nil];
      MPSGraphTensor *psi = [g_rk multiplicationWithPrimaryTensor:cz secondaryTensor:rk_ilap name:nil];
      MPSGraphTensor *chi = [g_rk multiplicationWithPrimaryTensor:cd secondaryTensor:rk_ilap name:nil];
      // P-part of (z, p', U, V): [4, M1, nlh, 2, 2]
      MPSGraphTensor *up = [g_rk multiplicationWithPrimaryTensor:mul_im(chi) secondaryTensor:c_invR name:nil];
      MPSGraphTensor *vp = [g_rk multiplicationWithPrimaryTensor:mul_im(psi) secondaryTensor:c_invR name:nil];
      MPSGraphTensor *sp4 = [g_rk concatTensors:@[ cz, cp, up, vp ] dimension:0 name:nil];
      // dP-part of (U, V): [2, M1, nlh, 2, 2] (NOTE parity flips: dP_even is odd, dP_odd is even!)
      MPSGraphTensor *ud = [g_rk multiplicationWithPrimaryTensor:psi secondaryTensor:c_ninvR name:nil];
      MPSGraphTensor *vd = [g_rk multiplicationWithPrimaryTensor:chi secondaryTensor:c_invR name:nil];
      MPSGraphTensor *sd2 = [g_rk concatTensors:@[ ud, vd ] dimension:0 name:nil];

      MPSGraphTensor *se4 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk sliceTensor:sp4 dimension:3 start:0 length:1 name:nil] permutation:@[ @1, @2, @0, @4, @3 ] name:nil] withShape:@[ @(M1), @(nlh), @8 ] name:nil];
      MPSGraphTensor *so4 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk sliceTensor:sp4 dimension:3 start:1 length:1 name:nil] permutation:@[ @1, @2, @0, @4, @3 ] name:nil] withShape:@[ @(M1), @(nlh), @8 ] name:nil];
      MPSGraphTensor *de2 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk sliceTensor:sd2 dimension:3 start:0 length:1 name:nil] permutation:@[ @1, @2, @0, @4, @3 ] name:nil] withShape:@[ @(M1), @(nlh), @4 ] name:nil];
      MPSGraphTensor *do2 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk sliceTensor:sd2 dimension:3 start:1 length:1 name:nil] permutation:@[ @1, @2, @0, @4, @3 ] name:nil] withShape:@[ @(M1), @(nlh), @4 ] name:nil];

      MPSGraphTensor *ge4 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_pet secondaryTensor:se4 name:nil];
      MPSGraphTensor *go4 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_pot secondaryTensor:so4 name:nil];
      MPSGraphTensor *gde_odd = [g_rk matrixMultiplicationWithPrimaryTensor:rk_dpet secondaryTensor:de2 name:nil]; // adds to go4 cols 4..7!
      MPSGraphTensor *gdo_evn = [g_rk matrixMultiplicationWithPrimaryTensor:rk_dpot secondaryTensor:do2 name:nil]; // adds to ge4 cols 4..7!
      MPSGraphTensor *z4 = [g_rk constantWithScalar:0.0 shape:@[ @(M1), @(nh), @4 ] dataType:MPSDataTypeFloat32];
      ge4 = [g_rk additionWithPrimaryTensor:ge4 secondaryTensor:[g_rk concatTensors:@[ z4, gdo_evn ] dimension:2 name:nil] name:nil];
      go4 = [g_rk additionWithPrimaryTensor:go4 secondaryTensor:[g_rk concatTensors:@[ z4, gde_odd ] dimension:2 name:nil] name:nil];

      MPSGraphTensor *gn = [g_rk additionWithPrimaryTensor:ge4 secondaryTensor:go4 name:nil];
      MPSGraphTensor *gs = [g_rk subtractionWithPrimaryTensor:ge4 secondaryTensor:go4 name:nil];
      if (Nlat & 1u) gs = [g_rk sliceTensor:gs dimension:1 start:0 length:(NSInteger)(nh - 1u) name:nil];
      gs = [g_rk reverseTensor:gs axes:@[ @1 ] name:nil];
      MPSGraphTensor *ga = [g_rk transposeTensor:[g_rk reshapeTensor:[g_rk concatTensors:@[ gn, gs ] dimension:1 name:nil] withShape:@[ @(M1), @(Nlat), @4, @2 ] name:nil] permutation:@[ @2, @1, @0, @3 ] name:nil];
      if (n_h > M1) {
          ga = [g_rk concatTensors:@[ ga, [g_rk constantWithScalar:0.0 shape:@[ @4, @(Nlat), @(n_h - M1), @2 ] dataType:MPSDataTypeFloat32] ] dimension:2 name:nil];
      }
      MPSGraphTensor *re = [g_rk reshapeTensor:[g_rk sliceTensor:ga dimension:3 start:0 length:1 name:nil] withShape:@[ @4, @(Nlat), @(n_h) ] name:nil];
      MPSGraphTensor *im = [g_rk reshapeTensor:[g_rk sliceTensor:ga dimension:3 start:1 length:1 name:nil] withShape:@[ @4, @(Nlat), @(n_h) ] name:nil];
      im = [g_rk concatTensors:@[ [g_rk constantWithScalar:0.0 shape:@[ @4, @(Nlat), @1 ] dataType:MPSDataTypeFloat32],
                                  [g_rk sliceTensor:im dimension:2 start:1 length:(NSInteger)(n_h - 1u) name:nil] ]
                     dimension:2 name:nil];
      MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
      fd_i.inverse = YES; fd_i.scalingMode = MPSGraphFFTScalingModeNone; fd_i.roundToOddHermitean = NO;
      MPSGraphTensor *phys = [g_rk HermiteanToRealFFTWithTensor:[g_rk complexTensorWithRealTensor:re imaginaryTensor:im name:nil] axes:@[ @2 ] descriptor:fd_i name:nil];
      MPSGraphTensor *pz = [g_rk sliceTensor:phys dimension:0 start:0 length:1 name:nil];
      MPSGraphTensor *pp = [g_rk sliceTensor:phys dimension:0 start:1 length:1 name:nil];
      MPSGraphTensor *pU = [g_rk sliceTensor:phys dimension:0 start:2 length:1 name:nil];
      MPSGraphTensor *pV = [g_rk sliceTensor:phys dimension:0 start:3 length:1 name:nil];
      MPSGraphTensor *eta = [g_rk additionWithPrimaryTensor:pz secondaryTensor:rk_fcor name:nil];
      MPSGraphTensor *f0 = [g_rk multiplicationWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:eta secondaryTensor:pU name:nil] secondaryTensor:rk_is2 name:nil];
      MPSGraphTensor *f1 = [g_rk multiplicationWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:eta secondaryTensor:pV name:nil] secondaryTensor:rk_is2 name:nil];
      MPSGraphTensor *f2 = [g_rk multiplicationWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:pp secondaryTensor:pU name:nil] secondaryTensor:rk_is2 name:nil];
      MPSGraphTensor *f3 = [g_rk multiplicationWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:pp secondaryTensor:pV name:nil] secondaryTensor:rk_is2 name:nil];
      MPSGraphTensor *f4 = [g_rk multiplicationWithPrimaryTensor:c_05
                                                 secondaryTensor:[g_rk multiplicationWithPrimaryTensor:[g_rk additionWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:pU secondaryTensor:pU name:nil]
                                                                                                                       secondaryTensor:[g_rk multiplicationWithPrimaryTensor:pV secondaryTensor:pV name:nil]
                                                                                                                                  name:nil]
                                                                                       secondaryTensor:rk_is2
                                                                                                  name:nil]
                                                            name:nil];
      MPSGraphTensor *fl5 = [g_rk concatTensors:@[ f0, f1, f2, f3, f4 ] dimension:0 name:nil];

      MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
      fd_f.inverse = NO; fd_f.scalingMode = MPSGraphFFTScalingModeNone; fd_f.roundToOddHermitean = NO;
      MPSGraphTensor *fc = [g_rk sliceTensor:[g_rk realToHermiteanFFTWithTensor:fl5 axes:@[ @2 ] descriptor:fd_f name:nil] dimension:2 start:0 length:(NSInteger)M1 name:nil];
      MPSGraphTensor *ri = [g_rk stackTensors:@[ [g_rk realPartOfTensor:fc name:nil], [g_rk imaginaryPartOfTensor:fc name:nil] ] axis:3 name:nil];
      MPSGraphTensor *no = [g_rk sliceTensor:ri dimension:1 start:0 length:(NSInteger)nh name:nil];
      MPSGraphTensor *so = [g_rk reverseTensor:[g_rk sliceTensor:ri dimension:1 start:(NSInteger)(Nlat - nh) length:(NSInteger)nh name:nil] axes:@[ @1 ] name:nil];
      MPSGraphTensor *fe5 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk additionWithPrimaryTensor:no secondaryTensor:so name:nil] permutation:@[ @2, @1, @0, @3 ] name:nil] withShape:@[ @(M1), @(nh), @10 ] name:nil];
      MPSGraphTensor *fo5 = [g_rk reshapeTensor:[g_rk transposeTensor:[g_rk subtractionWithPrimaryTensor:no secondaryTensor:so name:nil] permutation:@[ @2, @1, @0, @3 ] name:nil] withShape:@[ @(M1), @(nh), @10 ] name:nil];

      // P projections & dP projections (opposite parity!)
      MPSGraphTensor *pe5 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_pwe secondaryTensor:fe5 name:nil];
      MPSGraphTensor *po5 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_pwo secondaryTensor:fo5 name:nil];
      MPSGraphTensor *de5 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_dpwe secondaryTensor:fo5 name:nil];
      MPSGraphTensor *do5 = [g_rk matrixMultiplicationWithPrimaryTensor:rk_dpwo secondaryTensor:fe5 name:nil];
      MPSGraphTensor *P5 = [g_rk transposeTensor:[g_rk reshapeTensor:[g_rk stackTensors:@[ pe5, po5 ] axis:2 name:nil] withShape:@[ @(M1), @(nlh), @2, @5, @2 ] name:nil] permutation:@[ @3, @0, @1, @2, @4 ] name:nil];
      MPSGraphTensor *D5 = [g_rk transposeTensor:[g_rk reshapeTensor:[g_rk stackTensors:@[ de5, do5 ] axis:2 name:nil] withShape:@[ @(M1), @(nlh), @2, @5, @2 ] name:nil] permutation:@[ @3, @0, @1, @2, @4 ] name:nil];

      MPSGraphTensor *PA = [g_rk sliceTensor:P5 dimension:0 start:0 length:1 name:nil];
      MPSGraphTensor *PB = [g_rk sliceTensor:P5 dimension:0 start:1 length:1 name:nil];
      MPSGraphTensor *PC = [g_rk sliceTensor:P5 dimension:0 start:2 length:1 name:nil];
      MPSGraphTensor *PE = [g_rk sliceTensor:P5 dimension:0 start:4 length:1 name:nil];
      MPSGraphTensor *DA = [g_rk sliceTensor:D5 dimension:0 start:0 length:1 name:nil];
      MPSGraphTensor *DB = [g_rk sliceTensor:D5 dimension:0 start:1 length:1 name:nil];
      MPSGraphTensor *DD = [g_rk sliceTensor:D5 dimension:0 start:3 length:1 name:nil];

      MPSGraphTensor *dz = [g_rk multiplicationWithPrimaryTensor:c_invR secondaryTensor:[g_rk subtractionWithPrimaryTensor:DB secondaryTensor:mul_im(PA) name:nil] name:nil];
      MPSGraphTensor *dd = [g_rk additionWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:c_invR secondaryTensor:[g_rk additionWithPrimaryTensor:mul_im(PB) secondaryTensor:DA name:nil] name:nil]
                                           secondaryTensor:[g_rk multiplicationWithPrimaryTensor:rk_lap secondaryTensor:[g_rk additionWithPrimaryTensor:cp secondaryTensor:PE name:nil] name:nil]
                                                      name:nil];
      MPSGraphTensor *dp = [g_rk subtractionWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:c_invR secondaryTensor:[g_rk subtractionWithPrimaryTensor:DD secondaryTensor:mul_im(PC) name:nil] name:nil]
                                              secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_pb secondaryTensor:cd name:nil]
                                                         name:nil];
      MPSGraphTensor *out3 = [g_rk concatTensors:@[ dz, dd, dp ] dimension:0 name:nil];
      return [g_rk multiplicationWithPrimaryTensor:[g_rk multiplicationWithPrimaryTensor:out3 secondaryTensor:rk_msk name:nil]
                                   secondaryTensor:rk_m0
                                              name:nil];
    };

    MPSGraphTensor *k1 = rk_rhs(rk_in);
    MPSGraphTensor *k2 = rk_rhs([g_rk additionWithPrimaryTensor:rk_in secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k1 name:nil] name:nil]);
    MPSGraphTensor *k3 = rk_rhs([g_rk additionWithPrimaryTensor:rk_in secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_hdt secondaryTensor:k2 name:nil] name:nil]);
    MPSGraphTensor *k4 = rk_rhs([g_rk additionWithPrimaryTensor:rk_in secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_dt secondaryTensor:k3 name:nil] name:nil]);
    MPSGraphTensor *ksum = [g_rk additionWithPrimaryTensor:[g_rk additionWithPrimaryTensor:k1 secondaryTensor:k4 name:nil]
                                           secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_2 secondaryTensor:[g_rk additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil] name:nil]
                                                      name:nil];
    MPSGraphTensor *rk_out = [g_rk additionWithPrimaryTensor:rk_in secondaryTensor:[g_rk multiplicationWithPrimaryTensor:c_dt6 secondaryTensor:ksum name:nil] name:nil];

    // TensorData bindings
    MPSGraphTensorData *td_zi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_di = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in1[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in2[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_zo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_do = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out1[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_po = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out2[VS_BASE] shape:@[ @(Nlat), @(Nlon) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_s0 shape:@[ @3, @(M1), @(nlh), @2, @2 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_s1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_s1 shape:@[ @3, @(M1), @(nlh), @2, @2 ] dataType:MPSDataTypeFloat32];

    MPSGraphTensorData *td_pe = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_p_even shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_po_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_p_odd shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pwe = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_pw_even shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_pwo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_pw_odd shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpe = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dp_even shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dp_odd shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpwe = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dpw_even shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_dpwo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dpw_odd shape:@[ @(M1), @(nlh), @(nh) ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ilap = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_ilap shape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_lap = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_lap shape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mv = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_mval shape:@[ @1, @(M1), @1, @1, @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_msk = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_mask shape:@[ @1, @(M1), @(nlh), @2, @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_m0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_m0mask shape:@[ @1, @(M1), @1, @1, @2 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_fcor = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_fcor shape:@[ @1, @(Nlat), @1 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_is2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:b_is2 shape:@[ @1, @(Nlat), @1 ] dataType:MPSDataTypeFloat32];

    NSDictionary *f_pre = @{pre_zi : td_zi, pre_di : td_di, pre_pi : td_pi, pre_pwe : td_pwe, pre_pwo : td_pwo, pre_msk : td_msk, pre_m0 : td_m0};
    NSDictionary *f_rk0 = @{rk_in : td_s0, rk_pe : td_pe, rk_po : td_po_t, rk_pwe : td_pwe, rk_pwo : td_pwo, rk_dpe : td_dpe, rk_dpo : td_dpo, rk_dpwe : td_dpwe, rk_dpwo : td_dpwo, rk_ilap : td_ilap, rk_lap : td_lap, rk_mv : td_mv, rk_msk : td_msk, rk_m0 : td_m0, rk_fcor : td_fcor, rk_is2 : td_is2};
    NSDictionary *f_rk1 = @{rk_in : td_s1, rk_pe : td_pe, rk_po : td_po_t, rk_pwe : td_pwe, rk_pwo : td_pwo, rk_dpe : td_dpe, rk_dpo : td_dpo, rk_dpwe : td_dpwe, rk_dpwo : td_dpwo, rk_ilap : td_ilap, rk_lap : td_lap, rk_mv : td_mv, rk_msk : td_msk, rk_m0 : td_m0, rk_fcor : td_fcor, rk_is2 : td_is2};

    const struct {
        const char *name;
        MPSGraphOptimization opt;
        int ex;
    } cfgs[2] = {{"mps.exL1", MPSGraphOptimizationLevel1, 1},
                 {"mps.exL0", MPSGraphOptimizationLevel0, 1}};
    for (int i = 0; i < 2; i++) {
        BMVsGfdStep *s_pre = compile_gfd_step(g_pre, f_pre, @{pre_sp : td_s0}, cfgs[i].opt, cfgs[i].ex);
        BMVsGfdStep *s_rk_ev = compile_gfd_step(g_rk, f_rk0, @{rk_out : td_s1}, cfgs[i].opt, cfgs[i].ex);
        BMVsGfdStep *s_post_ev = compile_gfd_step(g_post, @{post_sp : td_s0, post_pe : td_pe, post_po : td_po_t},
                                                  @{post_zo : td_zo, post_do : td_do, post_po_ : td_po}, cfgs[i].opt, cfgs[i].ex);
        if (!s_pre || !s_rk_ev || !s_post_ev) continue;
        BMVsGfdCand *c = [BMVsGfdCand new];
        c.name = [NSString stringWithUTF8String:cfgs[i].name];
        c.kind = GFD_CAND_MPSG;
        c.useExec = cfgs[i].ex;
        c.optLevel = cfgs[i].opt;
        c.nSteps = d->n_steps;
        c.preStep = s_pre;
        c.stepEven = s_rk_ev;
        c.stepOdd = clone_gfd_step(s_rk_ev, f_rk1, @{rk_out : td_s0});
        c.postEven = s_post_ev;
        c.postOdd = clone_gfd_step(s_post_ev, @{post_sp : td_s1, post_pe : td_pe, post_po : td_po_t},
                                   @{post_zo : td_zo, post_do : td_do, post_po_ : td_po});
        c.ownedBufs = @[ b_ilap, b_lap, b_mval, b_mask, b_m0mask, b_fcor, b_is2, b_s0, b_s1 ];
        [st->cands addObject:c];
    }
}

// ---------------------------------------------------------------------------
// Runners, Verifiers, Trial Harness & Prepare Entrypoint
// ---------------------------------------------------------------------------

static bm_status run_ours_once(gfd_vs_state *st)
{
    switch (st->which) {
    case GFD_VS_SHT_FWD:
        return bm_gpu_gfd_sht_fwd_f32(st->ctx, &st->sht_d,
                                      (__bridge void *)st->in0[VS_OURS],
                                      (__bridge void *)st->out0[VS_OURS], NULL,
                                      NULL);
    case GFD_VS_SHT_INV:
        return bm_gpu_gfd_sht_inv_f32(st->ctx, &st->sht_d,
                                      (__bridge void *)st->in0[VS_OURS],
                                      (__bridge void *)st->out0[VS_OURS], NULL,
                                      NULL);
    case GFD_VS_SWE_STEP:
        return bm_gpu_gfd_swe_step_f32(
            st->ctx, &st->swe_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS], NULL, NULL, NULL, NULL);
    case GFD_VS_SEMILAG:
        return bm_gpu_gfd_semilag_f32(
            st->ctx, &st->sl_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->in3[VS_OURS],
            (__bridge void *)st->out0[VS_OURS], NULL, NULL);
    case GFD_VS_BAROCLINIC:
        return bm_gpu_gfd_baroclinic_step_f32(
            st->ctx, &st->baro_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->in3[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS],
            (__bridge void *)st->out2[VS_OURS],
            (__bridge void *)st->out3[VS_OURS], NULL, NULL);
    case GFD_VS_LETKF:
        return bm_gpu_gfd_letkf_f32(
            st->ctx, &st->letkf_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS], (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->in3[VS_OURS], (__bridge void *)st->in4[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(gfd_vs_state *st, BMVsGfdCand *cnd, int use_ev)
{
    if (cnd.kind == GFD_CAND_MPSG) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_gfd_queue];
            if (mcb == nil) return BM_ERR_METAL;
            @try {
                if (cnd.singleStep != nil) {
                    encode_gfd_step(mcb, cnd.singleStep);
                } else if (cnd.preStep != nil) {
                    encode_gfd_step(mcb, cnd.preStep);
                    for (uint32_t s = 0u; s < cnd.nSteps; s++) {
                        encode_gfd_step(mcb, (s & 1u) ? cnd.stepOdd : cnd.stepEven);
                    }
                    encode_gfd_step(mcb, (cnd.nSteps & 1u) ? cnd.postOdd : cnd.postEven);
                } else {
                    encode_gfd_step(mcb, cnd.stepFirst);
                    for (uint32_t s = 1u; s + 1u < cnd.nSteps; s++) {
                        encode_gfd_step(mcb, (s & 1u) ? cnd.stepOdd : cnd.stepEven);
                    }
                    encode_gfd_step(mcb, ((cnd.nSteps - 1u) & 1u) ? cnd.stepLastOdd
                                                                  : cnd.stepLastEven);
                }
            } @catch (NSException *ex) {
                (void)ex;
                return BM_ERR_GPU;
            }
            return wait_cb_gfd(mcb, use_ev);
        }
    }
    const int multi = (cnd.kind != GFD_CAND_CPU1T);
    switch (st->which) {
    case GFD_VS_SHT_FWD: run_cpu_sht_fwd(st, multi); break;
    case GFD_VS_SHT_INV: run_cpu_sht_inv(st, multi); break;
    case GFD_VS_SWE_STEP: run_cpu_swe_step(st, multi); break;
    case GFD_VS_SEMILAG: run_cpu_semilag(st, multi); break;
    case GFD_VS_BAROCLINIC: run_cpu_baroclinic(st, multi); break;
    case GFD_VS_LETKF:
        return run_cpu_letkf(st, multi, cnd.kind == GFD_CAND_CPU10_ALT);
    }
    return BM_OK;
}

static void zero_side_outputs(gfd_vs_state *st, int side)
{
    if (st->out0[side]) memset(st->out0[side].contents, 0, st->out0[side].length);
    if (st->out1[side]) memset(st->out1[side].contents, 0, st->out1[side].length);
    if (st->out2[side]) memset(st->out2[side].contents, 0, st->out2[side].length);
    if (st->out3[side]) memset(st->out3[side].contents, 0, st->out3[side].length);
}

static int verify_side(gfd_vs_state *st, int side, const double *r0,
                       const double *r1, const double *r2, const double *r3,
                       char *txt, size_t txt_sz)
{
    if (st->which == GFD_VS_SHT_FWD) {
        size_t n = (size_t)st->sht_d.batch *
                   (size_t)bm_gfd_sht_n_spec(st->sht_d.l_max) * 2u;
        return check_f32_vs_f64((const float *)st->out0[side].contents, r0, n,
                                st->tol, txt, txt_sz);
    }
    if (st->which == GFD_VS_SHT_INV) {
        size_t n = (size_t)st->sht_d.batch * st->sht_d.n_lat * st->sht_d.n_lon;
        return check_f32_vs_f64((const float *)st->out0[side].contents, r0, n,
                                st->tol, txt, txt_sz);
    }
    if (st->which == GFD_VS_SWE_STEP) {
        size_t n = (size_t)st->swe_d.n_lat * st->swe_d.n_lon;
        char t0[80], t1[80], t2[80];
        int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, r0, n, st->tol, t0, sizeof t0);
        int ok1 = check_f32_vs_f64((const float *)st->out1[side].contents, r1, n, st->tol * 5.0, t1, sizeof t1);
        int ok2 = check_f32_vs_f64((const float *)st->out2[side].contents, r2, n, st->tol, t2, sizeof t2);
        snprintf(txt, txt_sz, "z:(%s) d:(%s) p:(%s)", t0, t1, t2);
        return ok0 && ok1 && ok2;
    }
    if (st->which == GFD_VS_SEMILAG) {
        size_t n = (size_t)st->sl_d.nz * st->sl_d.ny * st->sl_d.nx;
        return check_f32_vs_f64((const float *)st->out0[side].contents, r0, n,
                                st->tol, txt, txt_sz);
    }
    if (st->which == GFD_VS_BAROCLINIC) {
        size_t n2 = (size_t)st->baro_d.ny * st->baro_d.nx;
        size_t n3 = (size_t)st->baro_d.nz * n2;
        char t0[64], t1[64], t2[64], t3[64];
        int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, r0, n3, st->tol, t0, sizeof t0);
        int ok1 = check_f32_vs_f64((const float *)st->out1[side].contents, r1, n3, st->tol, t1, sizeof t1);
        int ok2 = check_f32_vs_f64((const float *)st->out2[side].contents, r2, n3, st->tol, t2, sizeof t2);
        int ok3 = check_f32_vs_f64((const float *)st->out3[side].contents, r3, n2, st->tol, t3, sizeof t3);
        snprintf(txt, txt_sz, "u:(%s) e:(%s)", t0, t3);
        (void)t1; (void)t2;
        return ok0 && ok1 && ok2 && ok3;
    }
    // LETKF
    size_t nx = (size_t)st->letkf_d.n_grid * st->letkf_d.n_state * st->letkf_d.k_ens;
    size_t nm = (size_t)st->letkf_d.n_grid * st->letkf_d.n_state;
    char t0[80], t1[80];
    int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, r0, nx, st->tol, t0, sizeof t0);
    int ok1 = check_f32_vs_f64((const float *)st->out1[side].contents, r1, nm, st->tol, t1, sizeof t1);
    snprintf(txt, txt_sz, "xa:(%s) mean:(%s)", t0, t1);
    return ok0 && ok1;
}

static bm_status trial_cand(gfd_vs_state *st, BMVsGfdCand *cnd, int use_ev,
                            double *med_ns)
{
    uint64_t t_warm0 = bm_cpu_now_ns();
    do {
        bm_status s = run_base_cand(st, cnd, use_ev);
        if (s != BM_OK) return s;
    } while (bm_cpu_now_ns() - t_warm0 < GFD_VS_TRIAL_WARM_NS);

    double samples[GFD_VS_TRIAL_SAMPLES];
    for (int i = 0; i < GFD_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_cand(st, cnd, use_ev);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        samples[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(samples, GFD_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status gfd_vs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns)
{
    gfd_vs_state *st = (gfd_vs_state *)vstate;
    BMVsGfdCand *base = st->cands[(NSUInteger)st->base_idx];
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st)
                          : run_base_cand(st, base, base.useEvent);
        if (s != BM_OK) return s;
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

static void gfd_vs_release(void *vstate)
{
    gfd_vs_state *st = (gfd_vs_state *)vstate;
    if (!st) return;
    bm_gpu_gfd_free(st->ctx);
    if (st->vdsp_setup) vDSP_destroy_fftsetup(st->vdsp_setup);
    free(st->gl_mu); free(st->gl_w);
    free(st->gl_mu_f); free(st->gl_w_f); free(st->gl_inv_s2_f);
    free(st->cpu_ws); free(st->iwork);
    free(st->aux0); free(st->aux1); free(st->aux2);
    free(st->aux3); free(st->aux4); free(st->aux5);
    // ARC-safe nil of all ObjC references before free(st)!
    for (int s = 0; s < 2; s++) {
        st->in0[s] = nil; st->in1[s] = nil; st->in2[s] = nil;
        st->in3[s] = nil; st->in4[s] = nil;
        st->out0[s] = nil; st->out1[s] = nil; st->out2[s] = nil;
        st->out3[s] = nil; st->out4[s] = nil;
    }
    st->b_p_even = nil; st->b_p_odd = nil;
    st->b_pw_even = nil; st->b_pw_odd = nil;
    st->b_dp_even = nil; st->b_dp_odd = nil;
    st->b_dpw_even = nil; st->b_dpw_odd = nil;
    st->b_inv_u = nil; st->b_inv_t = nil; st->b_cor_f = nil;
    st->cands = nil;
    free(st);
}

static void build_tridiag_inv(uint32_t nz, float a, float *inv_out)
{
    // Solve (I + a * L_neumann) * X = I via exact double Thomas per column!
    double c[BM_GFD_MAX_BARO_NZ], d[BM_GFD_MAX_BARO_NZ];
    double ad = (double)a;
    for (uint32_t col = 0u; col < nz; col++) {
        for (uint32_t k = 0u; k < nz; k++) {
            double rhs = (k == col) ? 1.0 : 0.0;
            double b = 1.0 + ((k == 0u || k + 1u == nz) ? ad : 2.0 * ad);
            if (k == 0u) {
                c[0] = -ad / b;
                d[0] = rhs / b;
            } else {
                double dn = b + ad * c[k - 1u];
                c[k] = (k + 1u < nz) ? (-ad / dn) : 0.0;
                d[k] = (rhs + ad * d[k - 1u]) / dn;
            }
        }
        double x = d[nz - 1u];
        inv_out[(size_t)(nz - 1u) * nz + col] = (float)x;
        for (int k = (int)nz - 2; k >= 0; k--) {
            x = d[k] - c[k] * x;
            inv_out[(size_t)k * nz + col] = (float)x;
        }
    }
}

bm_status vs_gfd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        if (!request || !pair || !request->name) return BM_ERR_ARG;
        memset(pair, 0, sizeof *pair);

        bm_status status = open_gfd_metal(message, message_size);
        if (status != BM_OK) return status;

        gfd_vs_case which;
        bm_gfd_mode mode;
        int want_dims = 0;
        if (strcmp(request->name, "gfd.hetero.sht_fwd.f32") == 0) {
            which = GFD_VS_SHT_FWD; mode = BM_GFD_HETERO; want_dims = 2;
        } else if (strcmp(request->name, "gfd.hetero.sht_inv.f32") == 0) {
            which = GFD_VS_SHT_INV; mode = BM_GFD_HETERO; want_dims = 2;
        } else if (strcmp(request->name, "gpu.gfd.swe_step.f32") == 0) {
            which = GFD_VS_SWE_STEP; mode = BM_GFD_GPU; want_dims = 2;
        } else if (strcmp(request->name, "gfd.hetero.semilag.f32") == 0) {
            which = GFD_VS_SEMILAG; mode = BM_GFD_HETERO; want_dims = 4;
        } else if (strcmp(request->name, "gpu.gfd.baroclinic_step.f32") == 0) {
            which = GFD_VS_BAROCLINIC; mode = BM_GFD_GPU; want_dims = 4;
        } else if (strcmp(request->name, "gfd.hetero.letkf.f32") == 0) {
            which = GFD_VS_LETKF; mode = BM_GFD_HETERO; want_dims = 3;
        } else {
            snprintf(message, message_size, "unknown gfd vs case: %s", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_RANGE;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "%s: dim[%d] out of range",
                         request->name, i);
                return BM_ERR_RANGE;
            }
        }

        gfd_vs_state *st = (gfd_vs_state *)calloc(1u, sizeof(gfd_vs_state));
        if (!st) return BM_ERR_MEMORY;
        st->which = which;
        st->corrupt = request->corrupt;
        st->cands = [NSMutableArray new];
        st->calls = 1u;
        st->tol = 2e-4;

        uint64_t rng = 148001ull + (uint64_t)which * 977ull;
        double ideal_bytes = 0.0, ideal_flops = 0.0;
        size_t est_mem = 0u;

        if (which == GFD_VS_SHT_FWD || which == GFD_VS_SHT_INV) {
            uint32_t n_lat = (uint32_t)request->dims[0];
            uint32_t batch = (uint32_t)request->dims[1];
            if (n_lat < BM_GFD_MIN_LMAX + 1u || n_lat > BM_GFD_MAX_NLAT ||
                batch > BM_GFD_MAX_BATCH) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid N_lat x N_fields (%ux%u)",
                         request->name, n_lat, batch);
                return BM_ERR_RANGE;
            }
            uint32_t l_max = n_lat - 1u;
            uint32_t n_lon = next_pow2_u32(2u * l_max + 1u);
            if (n_lon < BM_GFD_MIN_NLON) n_lon = BM_GFD_MIN_NLON;
            if (n_lon > BM_GFD_MAX_NLON) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: n_lon exceeds limit", request->name);
                return BM_ERR_RANGE;
            }
            st->sht_d = (bm_gfd_sht_desc){batch, l_max, n_lat, n_lon, 0u};
            if (bm_gfd_sht_desc_check(&st->sht_d) != BM_OK) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid SHT desc", request->name);
                return BM_ERR_RANGE;
            }
            uint64_t ns = bm_gfd_sht_n_spec(l_max);
            uint32_t nh = (n_lat + 1u) / 2u, nlh = (l_max + 2u) / 2u;
            size_t gbytes = 0u, sbytes = 0u, tbytes = 0u, fbytes = 0u, tmp0 = 0u;
            if (mul_sz_ovf((size_t)batch * n_lat, (size_t)n_lon * 4u, &gbytes) ||
                mul_sz_ovf((size_t)batch, (size_t)ns * 8u, &sbytes) ||
                mul_sz_ovf((size_t)(l_max + 1u) * nlh, (size_t)nh * 4u, &tbytes) ||
                mul_sz_ovf((size_t)(l_max + 1u) * nh, (size_t)batch * 8u, &fbytes) ||
                add_sz_ovf(gbytes * 3u, sbytes * 3u, &tmp0) ||
                add_sz_ovf(tmp0, tbytes * 4u + fbytes * 2u, &est_mem) ||
                est_mem > GFD_VS_MAX_MEM_BYTES) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            st->gl_mu = (double *)malloc(n_lat * sizeof(double));
            st->gl_w = (double *)malloc(n_lat * sizeof(double));
            if (!st->gl_mu || !st->gl_w ||
                bm_gfd_gauss_legendre_f64(n_lat, st->gl_mu, st->gl_w) != BM_OK) {
                gfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            build_sht_legendre_tables(st, l_max, n_lat, n_lon, 0);
            st->vdsp_lg = (uint32_t)__builtin_ctz(n_lon);
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg, kFFTRadix2);
            st->aux0 = (float *)malloc(fbytes);
            st->aux1 = (float *)malloc(fbytes);
            size_t ws_a = 4u * n_lon + 16u;
            size_t ws_b = 2u * (size_t)nlh * 2u * batch + 16u;
            st->cpu_ws_stride = ws_a > ws_b ? ws_a : ws_b;
            st->cpu_ws = (float *)malloc(GFD_VS_GCD_PARTS * st->cpu_ws_stride * sizeof(float));
            if (!st->b_p_even || !st->vdsp_setup || !st->aux0 || !st->aux1 || !st->cpu_ws) {
                gfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_gfd_shared(which == GFD_VS_SHT_FWD ? gbytes : sbytes);
                st->out0[s] = new_gfd_shared(which == GFD_VS_SHT_FWD ? sbytes : gbytes);
                if (!st->in0[s] || !st->out0[s]) { gfd_vs_release(st); return BM_ERR_MEMORY; }
            }
            if (which == GFD_VS_SHT_FWD) {
                float *g = (float *)st->in0[VS_OURS].contents;
                for (size_t i = 0u; i < gbytes / 4u; i++) g[i] = (float)rng_u(&rng);
                memcpy(st->in0[VS_BASE].contents, g, gbytes);
            } else {
                float *a = (float *)st->in0[VS_OURS].contents;
                memset(a, 0, sbytes);
                for (uint32_t b = 0u; b < batch; b++) {
                    for (uint32_t m = 0u; m <= l_max; m++) {
                        uint64_t mb = bm_gfd_sht_idx(l_max, m, m);
                        for (uint32_t l = m; l <= l_max; l++) {
                            size_t idx = ((size_t)b * (size_t)ns + (size_t)(mb + l - m)) * 2u;
                            double dec = 1.0 / (1.0 + 0.002 * (double)l * (double)l);
                            a[idx] = (float)(rng_u(&rng) * dec);
                            a[idx + 1u] = (m == 0u) ? 0.0f : (float)(rng_u(&rng) * dec);
                        }
                    }
                }
                memcpy(st->in0[VS_BASE].contents, a, sbytes);
            }
            ideal_bytes = (double)(gbytes + sbytes);
            ideal_flops = (double)batch * ((double)n_lat * (double)n_lon * 2.5 * log2((double)n_lon) +
                                           2.0 * (double)ns * (double)nh * 2.0);
            st->tol = 2e-4;
        } else if (which == GFD_VS_SWE_STEP) {
            uint32_t n_lat = (uint32_t)request->dims[0];
            uint32_t n_steps = (uint32_t)request->dims[1];
            if (n_lat < 16u || n_lat > BM_GFD_MAX_NLAT || n_steps > BM_GFD_MAX_STEPS) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid N_lat x n_steps (%ux%u)",
                         request->name, n_lat, n_steps);
                return BM_ERR_RANGE;
            }
            uint32_t l_max = (2u * n_lat - 1u) / 3u;
            if (l_max < BM_GFD_MIN_LMAX) l_max = BM_GFD_MIN_LMAX;
            uint32_t n_lon = next_pow2_u32(2u * n_lat);
            if (n_lon < BM_GFD_MIN_NLON) n_lon = BM_GFD_MIN_NLON;
            if (n_lon > BM_GFD_MAX_NLON) n_lon = BM_GFD_MAX_NLON;
            st->swe_d = (bm_gfd_swe_desc){l_max, n_lat, n_lon, n_steps,
                                          BM_GFD_SWE_RK4, 60.0f, 6.37122e6f,
                                          7.292e-5f, 2.94e4f, 0.0f, 0u};
            if (bm_gfd_swe_desc_check(&st->swe_d) != BM_OK) {
                gfd_vs_release(st);
                return BM_ERR_RANGE;
            }
            uint64_t ns = bm_gfd_sht_n_spec(l_max);
            uint32_t nh = (n_lat + 1u) / 2u, nlh = (l_max + 2u) / 2u;
            size_t gbytes = (size_t)n_lat * n_lon * sizeof(float);
            size_t tbytes = (size_t)(l_max + 1u) * nlh * nh * sizeof(float);
            size_t fbytes = (size_t)(l_max + 1u) * nh * 10u * sizeof(float);
            size_t s_tot = 18u * (size_t)ns * 2u * sizeof(float);
            est_mem = 14u * gbytes + 8u * tbytes + 2u * fbytes + s_tot;
            if (est_mem > GFD_VS_MAX_MEM_BYTES) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            st->gl_mu = (double *)malloc(n_lat * sizeof(double));
            st->gl_w = (double *)malloc(n_lat * sizeof(double));
            st->gl_mu_f = (float *)malloc(n_lat * sizeof(float));
            st->gl_inv_s2_f = (float *)malloc(n_lat * sizeof(float));
            if (!st->gl_mu || !st->gl_w || !st->gl_mu_f || !st->gl_inv_s2_f ||
                bm_gfd_gauss_legendre_f64(n_lat, st->gl_mu, st->gl_w) != BM_OK) {
                gfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t j = 0u; j < n_lat; j++) {
                st->gl_mu_f[j] = (float)st->gl_mu[j];
                st->gl_inv_s2_f[j] = (float)(1.0 / (1.0 - st->gl_mu[j] * st->gl_mu[j]));
            }
            build_sht_legendre_tables(st, l_max, n_lat, n_lon, 1);
            st->vdsp_lg = (uint32_t)__builtin_ctz(n_lon);
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg, kFFTRadix2);
            st->aux0 = (float *)malloc(fbytes);
            st->aux1 = (float *)malloc(fbytes);
            st->aux2 = (float *)malloc(5u * gbytes);
            st->aux3 = (float *)malloc(s_tot);
            size_t ws_a = 14u * n_lon + 16u;
            size_t ws_b = 40u * (size_t)nlh + 16u;
            st->cpu_ws_stride = ws_a > ws_b ? ws_a : ws_b;
            st->cpu_ws = (float *)malloc(GFD_VS_GCD_PARTS * st->cpu_ws_stride * sizeof(float));
            if (!st->b_dpw_odd || !st->vdsp_setup || !st->aux0 || !st->aux1 ||
                !st->aux2 || !st->aux3 || !st->cpu_ws) {
                gfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_gfd_shared(gbytes);
                st->in1[s] = new_gfd_shared(gbytes);
                st->in2[s] = new_gfd_shared(gbytes);
                st->out0[s] = new_gfd_shared(gbytes);
                st->out1[s] = new_gfd_shared(gbytes);
                st->out2[s] = new_gfd_shared(gbytes);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] ||
                    !st->out0[s] || !st->out1[s] || !st->out2[s]) {
                    gfd_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            const double R = 6.37122e6, Om = 7.292e-5, phi0 = 2.94e4;
            const double u0 = 2.0 * M_PI * R / (12.0 * 86400.0);
            float *zi = (float *)st->in0[VS_OURS].contents;
            float *di = (float *)st->in1[VS_OURS].contents;
            float *pi = (float *)st->in2[VS_OURS].contents;
            for (uint32_t j = 0u; j < n_lat; j++) {
                double s = st->gl_mu[j], c2 = 1.0 - s * s;
                for (uint32_t k = 0u; k < n_lon; k++) {
                    double lam = 2.0 * M_PI * (double)k / (double)n_lon;
                    zi[j * n_lon + k] = (float)(2.0 * u0 * s / R + 2e-6 * c2 * s * cos(4.0 * lam));
                    di[j * n_lon + k] = (float)(1e-6 * c2 * sin(2.0 * lam));
                    pi[j * n_lon + k] = (float)(phi0 - (R * Om * u0 + 0.5 * u0 * u0) * s * s +
                                                180.0 * c2 * cos(2.0 * lam));
                }
            }
            memcpy(st->in0[VS_BASE].contents, zi, gbytes);
            memcpy(st->in1[VS_BASE].contents, di, gbytes);
            memcpy(st->in2[VS_BASE].contents, pi, gbytes);
            ideal_bytes = 6.0 * (double)gbytes;
            ideal_flops = (double)n_steps * 4.0 *
                          (9.0 * (double)n_lat * (double)n_lon * 2.5 * log2((double)n_lon) +
                           20.0 * (double)ns * (double)nh * 2.0);
            st->tol = 2e-4;
        } else if (which == GFD_VS_SEMILAG) {
            uint32_t nz = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t n_steps = (uint32_t)request->dims[3];
            st->sl_d = (bm_gfd_semilag_desc){
                nz, ny, nx, n_steps, 0.5f, 1.0f, 1.0f, 1.0f,
                BM_GFD_BC_PERIODIC, BM_GFD_BC_PERIODIC, BM_GFD_BC_CLAMP,
                BM_GFD_FLAG_QUASIMONOTONE};
            if (bm_gfd_semilag_desc_check(&st->sl_d) != BM_OK) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid Nz x Ny x Nx x steps", request->name);
                return BM_ERR_RANGE;
            }
            size_t n = (size_t)nz * ny * nx, bytes = 0u;
            if (mul_sz_ovf(n, sizeof(float), &bytes) ||
                mul_sz_ovf(bytes, 16u, &est_mem) ||
                est_mem > GFD_VS_MAX_MEM_BYTES) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_gfd_shared(bytes);
                st->in1[s] = new_gfd_shared(bytes);
                st->in2[s] = new_gfd_shared(bytes);
                st->in3[s] = new_gfd_shared(bytes);
                st->out0[s] = new_gfd_shared(bytes);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->in3[s] || !st->out0[s]) {
                    gfd_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            st->aux0 = (float *)malloc(bytes);
            st->aux1 = (float *)malloc(bytes);
            if (!st->aux0 || !st->aux1) { gfd_vs_release(st); return BM_ERR_MEMORY; }
            float *q = (float *)st->in0[VS_OURS].contents;
            float *u = (float *)st->in1[VS_OURS].contents;
            float *v = (float *)st->in2[VS_OURS].contents;
            float *w = (float *)st->in3[VS_OURS].contents;
            for (uint32_t k = 0u; k < nz; k++) {
                double zk = 2.0 * M_PI * (double)k / (double)nz;
                for (uint32_t j = 0u; j < ny; j++) {
                    double yj = 2.0 * M_PI * (double)j / (double)ny;
                    for (uint32_t i = 0u; i < nx; i++) {
                        double xi = 2.0 * M_PI * (double)i / (double)nx;
                        size_t o = ((size_t)k * ny + j) * nx + i;
                        q[o] = (float)(1.0 + 0.5 * cos(xi) * sin(yj) + 0.25 * cos(zk));
                        u[o] = (float)(2.37 + 1.43 * sin(yj) * cos(zk));
                        v[o] = (float)(-1.83 + 1.27 * cos(xi) * sin(zk));
                        w[o] = (float)(0.41 * sin(xi + yj) * sin(0.5 * zk));
                    }
                }
            }
            memcpy(st->in0[VS_BASE].contents, q, bytes);
            memcpy(st->in1[VS_BASE].contents, u, bytes);
            memcpy(st->in2[VS_BASE].contents, v, bytes);
            memcpy(st->in3[VS_BASE].contents, w, bytes);
            ideal_bytes = 5.0 * (double)bytes;
            ideal_flops = (double)n * (double)n_steps * 260.0;
            st->tol = 1e-4;
        } else if (which == GFD_VS_BAROCLINIC) {
            uint32_t nz = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t n_steps = (uint32_t)request->dims[3];
            st->baro_d = (bm_gfd_baroclinic_desc){
                nz, ny, nx, n_steps, 2.0f, 1000.0f, 1000.0f, 50.0f, 9.81f,
                1e-4f, 1e-11f, 2e-4f, 5.0f, 0.05f, 0.02f, 0u};
            if (bm_gfd_baroclinic_desc_check(&st->baro_d) != BM_OK) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid Nz x Ny x Nx x steps", request->name);
                return BM_ERR_RANGE;
            }
            size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
            size_t b2 = n2 * sizeof(float), b3 = n3 * sizeof(float);
            if (mul_sz_ovf(b3, 24u, &est_mem) || est_mem > GFD_VS_MAX_MEM_BYTES) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_gfd_shared(b3);
                st->in1[s] = new_gfd_shared(b3);
                st->in2[s] = new_gfd_shared(b3);
                st->in3[s] = new_gfd_shared(b2);
                st->out0[s] = new_gfd_shared(b3);
                st->out1[s] = new_gfd_shared(b3);
                st->out2[s] = new_gfd_shared(b3);
                st->out3[s] = new_gfd_shared(b2);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->in3[s] ||
                    !st->out0[s] || !st->out1[s] || !st->out2[s] || !st->out3[s]) {
                    gfd_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            st->aux0 = (float *)malloc(b3);
            st->aux1 = (float *)malloc(b3);
            st->aux2 = (float *)malloc(b3);
            st->aux3 = (float *)malloc(b3);
            st->aux4 = (float *)malloc(b2);
            st->aux5 = (float *)malloc(b3);
            st->b_inv_u = new_gfd_shared((size_t)nz * nz * sizeof(float));
            st->b_inv_t = new_gfd_shared((size_t)nz * nz * sizeof(float));
            st->b_cor_f = new_gfd_shared((size_t)ny * sizeof(float));
            if (!st->aux0 || !st->aux1 || !st->aux2 || !st->aux3 || !st->aux4 ||
                !st->aux5 || !st->b_inv_u || !st->b_inv_t || !st->b_cor_f) {
                gfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float au = st->baro_d.dt * st->baro_d.nu_v / (st->baro_d.dz * st->baro_d.dz);
            float at = st->baro_d.dt * st->baro_d.kappa_v / (st->baro_d.dz * st->baro_d.dz);
            build_tridiag_inv(nz, au, (float *)st->b_inv_u.contents);
            build_tridiag_inv(nz, at, (float *)st->b_inv_t.contents);
            for (uint32_t j = 0u; j < ny; j++) {
                ((float *)st->b_cor_f.contents)[j] =
                    st->baro_d.f0 + st->baro_d.beta * ((float)j - 0.5f * (float)(ny - 1u)) * st->baro_d.dy;
            }
            float *u = (float *)st->in0[VS_OURS].contents;
            float *v = (float *)st->in1[VS_OURS].contents;
            float *t = (float *)st->in2[VS_OURS].contents;
            float *e = (float *)st->in3[VS_OURS].contents;
            for (size_t i = 0u; i < n3; i++) {
                u[i] = (float)(0.25 * rng_u(&rng));
                v[i] = (float)(0.25 * rng_u(&rng));
                t[i] = (float)(12.0 + 2.5 * rng_u(&rng));
            }
            for (size_t i = 0u; i < n2; i++) e[i] = (float)(0.1 * rng_u(&rng));
            memcpy(st->in0[VS_BASE].contents, u, b3);
            memcpy(st->in1[VS_BASE].contents, v, b3);
            memcpy(st->in2[VS_BASE].contents, t, b3);
            memcpy(st->in3[VS_BASE].contents, e, b2);
            ideal_bytes = (double)(6u * b3 + 2u * b2);
            ideal_flops = (double)n3 * (double)n_steps * 88.0;
            st->tol = 1e-4;
        } else { // GFD_VS_LETKF
            uint32_t G = (uint32_t)request->dims[0];
            uint32_t K = (uint32_t)request->dims[1];
            uint32_t O = (uint32_t)request->dims[2];
            uint32_t S = 8u;
            st->letkf_d = (bm_gfd_letkf_desc){G, S, K, O, 1.05f, 6.0f, 0u};
            if (bm_gfd_letkf_desc_check(&st->letkf_d) != BM_OK) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: invalid N_grid x K_ens x N_obs (%ux%ux%u)",
                         request->name, G, K, O);
                return BM_ERR_RANGE;
            }
            size_t xb_b = 0u, yb_b = 0u, o_b = 0u, m_b = 0u;
            if (mul_sz_ovf((size_t)G * S, (size_t)K * 4u, &xb_b) ||
                mul_sz_ovf((size_t)G * O, (size_t)K * 4u, &yb_b) ||
                mul_sz_ovf((size_t)G, (size_t)O * 4u, &o_b) ||
                mul_sz_ovf((size_t)G, (size_t)S * 4u, &m_b) ||
                (xb_b * 4u + yb_b * 2u + o_b * 6u + m_b * 2u) > GFD_VS_MAX_MEM_BYTES) {
                gfd_vs_release(st);
                snprintf(message, message_size, "%s: exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_gfd_shared(xb_b);
                st->in1[s] = new_gfd_shared(yb_b);
                st->in2[s] = new_gfd_shared(o_b);
                st->in3[s] = new_gfd_shared(o_b);
                st->in4[s] = new_gfd_shared(o_b);
                st->out0[s] = new_gfd_shared(xb_b);
                st->out1[s] = new_gfd_shared(m_b);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->in3[s] ||
                    !st->in4[s] || !st->out0[s] || !st->out1[s]) {
                    gfd_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            size_t lwork = 1u + 6u * (size_t)K + 2u * (size_t)K * K;
            st->cpu_ws_stride = 2u * (size_t)O * K + 3u * (size_t)K * K +
                                (size_t)S * K + 3u * K + O + lwork + 32u;
            st->iwork_stride = 3u + 5u * (size_t)K + 16u;
            st->cpu_ws = (float *)malloc(GFD_VS_GCD_PARTS * st->cpu_ws_stride * sizeof(float));
            st->iwork = (int32_t *)malloc(GFD_VS_GCD_PARTS * st->iwork_stride * sizeof(int32_t));
            if (!st->cpu_ws || !st->iwork) { gfd_vs_release(st); return BM_ERR_MEMORY; }
            float *xb = (float *)st->in0[VS_OURS].contents;
            float *yb = (float *)st->in1[VS_OURS].contents;
            float *yo = (float *)st->in2[VS_OURS].contents;
            float *rv = (float *)st->in3[VS_OURS].contents;
            float *od = (float *)st->in4[VS_OURS].contents;
            for (size_t i = 0u; i < xb_b / 4u; i++) xb[i] = (float)rng_u(&rng);
            for (size_t i = 0u; i < yb_b / 4u; i++) yb[i] = (float)rng_u(&rng);
            for (size_t i = 0u; i < o_b / 4u; i++) {
                yo[i] = (float)rng_u(&rng);
                rv[i] = (float)(0.3 + fabs(rng_u(&rng)));
                od[i] = (float)(fabs(rng_u(&rng)) * 9.0);
            }
            memcpy(st->in0[VS_BASE].contents, xb, xb_b);
            memcpy(st->in1[VS_BASE].contents, yb, yb_b);
            memcpy(st->in2[VS_BASE].contents, yo, o_b);
            memcpy(st->in3[VS_BASE].contents, rv, o_b);
            memcpy(st->in4[VS_BASE].contents, od, o_b);
            ideal_bytes = (double)(2u * xb_b + yb_b + 3u * o_b + m_b);
            ideal_flops = (double)G * (2.0 * (double)K * K * O + 9.0 * (double)K * K * K +
                                       2.0 * (double)S * K * K);
            st->tol = 3e-4;
        }

        status = bm_gpu_gfd_create((__bridge void *)g_gfd_dev,
                                   (__bridge void *)g_gfd_queue, mode, &st->ctx,
                                   message, message_size);
        if (status != BM_OK) {
            gfd_vs_release(st);
            return status;
        }

        // Register honest Apple CPU (10-core + 1T Accelerate/GCD) + MPSGraph candidates
        if (which == GFD_VS_LETKF) {
            BMVsGfdCand *c10 = [BMVsGfdCand new];
            c10.name = @"accel.ssyevd.10T"; c10.kind = GFD_CAND_CPU10;
            [st->cands addObject:c10];
            BMVsGfdCand *c10b = [BMVsGfdCand new];
            c10b.name = @"accel.ssyev.10T"; c10b.kind = GFD_CAND_CPU10_ALT;
            [st->cands addObject:c10b];
            BMVsGfdCand *c1 = [BMVsGfdCand new];
            c1.name = @"accel.ssyevd.1T"; c1.kind = GFD_CAND_CPU1T;
            [st->cands addObject:c1];
        } else {
            BMVsGfdCand *c10 = [BMVsGfdCand new];
            c10.name = (which == GFD_VS_SEMILAG || which == GFD_VS_BAROCLINIC)
                           ? @"gcd.10T" : @"accel.10T";
            c10.kind = GFD_CAND_CPU10;
            [st->cands addObject:c10];
            BMVsGfdCand *c1 = [BMVsGfdCand new];
            c1.name = (which == GFD_VS_SEMILAG || which == GFD_VS_BAROCLINIC)
                          ? @"gcd.1T" : @"accel.1T";
            c1.kind = GFD_CAND_CPU1T;
            [st->cands addObject:c1];
            switch (which) {
            case GFD_VS_SHT_FWD: add_mpsg_sht_fwd(st); break;
            case GFD_VS_SHT_INV: add_mpsg_sht_inv(st); break;
            case GFD_VS_SWE_STEP: add_mpsg_swe(st); break;
            case GFD_VS_SEMILAG: add_mpsg_semilag(st); break;
            case GFD_VS_BAROCLINIC: add_mpsg_baroclinic(st); break;
            default: break;
            }
        }

        // Compute independent pure-double reference ONCE before timing
        double *r0 = NULL, *r1 = NULL, *r2 = NULL, *r3 = NULL;
        int ref_ok = 0;
        switch (which) {
        case GFD_VS_SHT_FWD:
            r0 = compute_ref_sht_fwd_d(&st->sht_d, st->gl_mu, st->gl_w,
                                       (const float *)st->in0[VS_OURS].contents);
            ref_ok = (r0 != NULL);
            break;
        case GFD_VS_SHT_INV:
            r0 = compute_ref_sht_inv_d(&st->sht_d, st->gl_mu,
                                       (const float *)st->in0[VS_OURS].contents);
            ref_ok = (r0 != NULL);
            break;
        case GFD_VS_SWE_STEP:
            ref_ok = compute_ref_swe_d(
                &st->swe_d, st->gl_mu, st->gl_w,
                (const float *)st->in0[VS_OURS].contents,
                (const float *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents, &r0, &r1, &r2);
            break;
        case GFD_VS_SEMILAG:
            r0 = compute_ref_semilag_d(
                &st->sl_d, (const float *)st->in0[VS_OURS].contents,
                (const float *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents,
                (const float *)st->in3[VS_OURS].contents);
            ref_ok = (r0 != NULL);
            break;
        case GFD_VS_BAROCLINIC:
            ref_ok = compute_ref_baroclinic_d(
                &st->baro_d, (const float *)st->in0[VS_OURS].contents,
                (const float *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents,
                (const float *)st->in3[VS_OURS].contents, &r0, &r1, &r2, &r3);
            break;
        case GFD_VS_LETKF:
            ref_ok = compute_ref_letkf_d(
                &st->letkf_d, (const float *)st->in0[VS_OURS].contents,
                (const float *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents,
                (const float *)st->in3[VS_OURS].contents,
                (const float *)st->in4[VS_OURS].contents, &r0, &r1);
            break;
        }
        if (!ref_ok) {
            free(r0); free(r1); free(r2); free(r3);
            gfd_vs_release(st);
            snprintf(message, message_size, "pure-double reference OOM");
            return BM_ERR_MEMORY;
        }

        // Run & verify OURS (100% of elements vs pure-double ref)
        zero_side_outputs(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            free(r0); free(r1); free(r2); free(r3);
            gfd_vs_release(st);
            snprintf(message, message_size, "%s: ours failed (%s)",
                     request->name, bm_status_str(status));
            return status;
        }
        if (st->corrupt == VS_OURS) {
            ((float *)st->out0[VS_OURS].contents)[0] = NAN;
        }
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, r0, r1, r2, r3, pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);

        // Verify & trial ALL Apple base candidates (verified BEFORE trials!)
        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsGfdCand *cnd = st->cands[ci];
            zero_side_outputs(st, VS_BASE);
            bm_status rs = run_base_cand(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) {
                cpass = verify_side(st, VS_BASE, r0, r1, r2, r3, ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                bm_status ts = trial_cand(st, cnd, 0, &ns);
                if (ts != BM_OK) ns = INFINITY;
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                int nw = snprintf(pair->trials + used,
                                  sizeof pair->trials - used, "%s%s=%.4g",
                                  ci == 0u ? "" : " ", cnd.name.UTF8String, ns);
                if (nw > 0) {
                    size_t add = (size_t)nw;
                    size_t rem = sizeof pair->trials - used;
                    used += (add < rem) ? add : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = (int)ci;
            }
            if (cnd.kind == GFD_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }

        if (best_ci < 0) {
            free(r0); free(r1); free(r2); free(r3);
            gfd_vs_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline passed verification (%s)",
                     request->name, pair->trials);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev trial on winning Apple GPU candidate
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsGfdCand *gc = st->cands[(NSUInteger)best_gpu_ci];
            double ev_ns = INFINITY;
            if (trial_cand(st, gc, 1, &ev_ns) == BM_OK && isfinite(ev_ns)) {
                double ev_sh = shown_4g(ev_ns);
                if (used < sizeof pair->trials) {
                    snprintf(pair->trials + used, sizeof pair->trials - used,
                             " %s.ev=%.4g", gc.name.UTF8String, ev_ns);
                }
                if (ev_sh < best_shown) {
                    best_shown = ev_sh;
                    best_ci = best_gpu_ci;
                    gc.useEvent = 1;
                }
            }
        }

        st->base_idx = best_ci;
        BMVsGfdCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        // Final verification of winning base candidate (with --corrupt base!)
        zero_side_outputs(st, VS_BASE);
        status = run_base_cand(st, win, win.useEvent);
        if (status != BM_OK) {
            free(r0); free(r1); free(r2); free(r3);
            gfd_vs_release(st);
            snprintf(message, message_size, "%s: winning base failed", request->name);
            return status;
        }
        if (st->corrupt == VS_BASE) {
            ((float *)st->out0[VS_BASE].contents)[0] = NAN;
        }
        pair->check_pass[VS_BASE] =
            verify_side(st, VS_BASE, r0, r1, r2, r3, pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

        // Warm up HETERO adaptive split calibration ONCE outside timed blocks
        if (mode == BM_GFD_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 6; w++) (void)run_ours_once(st);
        }

        free(r0); free(r1); free(r2); free(r3);
        pair->state = st;
        pair->sample = gfd_vs_sample;
        pair->release = gfd_vs_release;
        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
