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

#include <baremetal/spectral.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define SP_VS_TRIAL_SAMPLES 5
#define SP_VS_TRIAL_WARM_NS 8000000ull
#define SP_VS_SPIN_TIMEOUT_NS 60000000000ull
#define SP_VS_GCD_PARTS 10u
#define SP_VS_MAX_MEM_BYTES ((size_t)6u << 30)

typedef enum sp_vs_case {
    SP_VS_CHEB1D_HETERO = 0,
    SP_VS_POISSON2D_HETERO = 1,
    SP_VS_NS2D_GPU = 2,
    SP_VS_NLS2D_GPU = 3,
    SP_VS_KS1D_HETERO = 4,
    SP_VS_CHEB_POISSON2D_GPU = 5,
} sp_vs_case;

typedef enum sp_cand_kind {
    SP_CAND_VDSP10 = 0,
    SP_CAND_VDSP1T = 1,
    SP_CAND_MPSG = 2,
} sp_cand_kind;

static id<MTLDevice> g_sp_dev;
static id<MTLCommandQueue> g_sp_queue;
static id<MTLSharedEvent> g_sp_ev;
static uint64_t g_sp_sig;

static bm_status open_sp_metal(char *message, size_t message_size)
{
    if (g_sp_dev != nil) return BM_OK;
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
    g_sp_dev = dev;
    g_sp_queue = q;
    g_sp_ev = ev;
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
    return [g_sp_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                 options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_sp(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_sp_sig;
        [cb encodeSignalEvent:g_sp_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_sp_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SP_VS_SPIN_TIMEOUT_NS) {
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

static int check_f32_vs_f64_100pct(const float *got, const double *ref,
                                   size_t n, double tol, char *txt,
                                   size_t txt_sz)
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
// MPSGraph Step / Candidate Wrappers (L1/L0/exL1/exL0 + .ev, NO forLoop)
// ---------------------------------------------------------------------------

@interface BMVsSpStep : NSObject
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

@implementation BMVsSpStep
@end

@interface BMVsSpCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) sp_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic) MPSGraphOptimization optLevel;
// Single-graph step OR multi-step sequence [pre, step_even, step_odd, post]
@property(nonatomic, strong) BMVsSpStep *singleStep;
@property(nonatomic, strong) BMVsSpStep *preStep;
@property(nonatomic, strong) BMVsSpStep *iterEven;
@property(nonatomic, strong) BMVsSpStep *iterOdd;
@property(nonatomic, strong) BMVsSpStep *postEven;
@property(nonatomic, strong) BMVsSpStep *postOdd;
@property(nonatomic) uint32_t nIterSteps;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@end

@implementation BMVsSpCand
@end

static BMVsSpStep *compile_sp_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsSpStep *s = [BMVsSpStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_sp_dev];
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

static BMVsSpStep *clone_step_with_io(
    BMVsSpStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BMVsSpStep *s = [BMVsSpStep new];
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

static void encode_sp_step(MPSCommandBuffer *mcb, BMVsSpStep *s)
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
// Accelerate vDSP Helpers (Double Reference & Zero-Malloc Float32 Baselines)
// ---------------------------------------------------------------------------

// Forward real-to-half-complex FFT of length N (power of two) via vDSP_fft_zripD:
// vDSP_fft_zripD scales forward by 2, so multiply by 0.5 to get standard DFT.
static void vdsp_r2c_1d_d(FFTSetupD setup, uint32_t lg, uint32_t n,
                          const double *in, double *or_, double *oi,
                          double *tr, double *ti)
{
    uint32_t mh = n >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        tr[j] = in[2u * j];
        ti[j] = in[2u * j + 1u];
    }
    DSPDoubleSplitComplex sc = {tr, ti};
    vDSP_fft_zripD(setup, &sc, 1, lg, kFFTDirection_Forward);
    or_[0] = 0.5 * tr[0];
    oi[0] = 0.0;
    or_[mh] = 0.5 * ti[0];
    oi[mh] = 0.0;
    for (uint32_t k = 1u; k < mh; k++) {
        or_[k] = 0.5 * tr[k];
        oi[k] = 0.5 * ti[k];
    }
}

static void vdsp_c2r_1d_d(FFTSetupD setup, uint32_t lg, uint32_t n,
                          const double *ir, const double *ii, double *out,
                          double *tr, double *ti)
{
    uint32_t mh = n >> 1u;
    tr[0] = ir[0];
    ti[0] = ir[mh];
    for (uint32_t k = 1u; k < mh; k++) {
        tr[k] = ir[k];
        ti[k] = ii[k];
    }
    DSPDoubleSplitComplex sc = {tr, ti};
    vDSP_fft_zripD(setup, &sc, 1, lg, kFFTDirection_Inverse);
    double inv_n = 1.0 / (double)n;
    for (uint32_t j = 0u; j < mh; j++) {
        out[2u * j] = tr[j] * inv_n;
        out[2u * j + 1u] = ti[j] * inv_n;
    }
}

static void vdsp_r2c_1d_f(FFTSetup setup, uint32_t lg, uint32_t n,
                          const float *in, float *or_, float *oi,
                          float *tr, float *ti)
{
    uint32_t mh = n >> 1u;
    DSPSplitComplex sc = {tr, ti};
    vDSP_ctoz((const DSPComplex *)in, 2, &sc, 1, mh);
    vDSP_fft_zrip(setup, &sc, 1, lg, kFFTDirection_Forward);
    float half = 0.5f;
    vDSP_vsmul(tr, 1, &half, or_, 1, mh);
    vDSP_vsmul(ti, 1, &half, oi, 1, mh);
    or_[mh] = oi[0];
    oi[0] = 0.0f;
    oi[mh] = 0.0f;
}

static void vdsp_c2r_1d_f(FFTSetup setup, uint32_t lg, uint32_t n,
                          const float *ir, const float *ii, float *out,
                          float *tr, float *ti)
{
    uint32_t mh = n >> 1u;
    memcpy(tr, ir, mh * sizeof(float));
    memcpy(ti, ii, mh * sizeof(float));
    ti[0] = ir[mh];
    DSPSplitComplex sc = {tr, ti};
    vDSP_fft_zrip(setup, &sc, 1, lg, kFFTDirection_Inverse);
    float inv_n = 1.0f / (float)n;
    vDSP_vsmul(tr, 1, &inv_n, tr, 1, mh);
    vDSP_vsmul(ti, 1, &inv_n, ti, 1, mh);
    vDSP_ztoc(&sc, 1, (DSPComplex *)out, 2, mh);
}

// Even-extended length-2M DCT-I via vDSP_fft_zripD (double) & vDSP_fft_zrip (float)
static void vdsp_dct1_raw_d(FFTSetupD setup, uint32_t lg2m, uint32_t m,
                            const double *u, double *out, double *tr,
                            double *ti)
{
    for (uint32_t j = 0u; j < m; j++) {
        uint32_t i0 = 2u * j, i1 = i0 + 1u;
        if (i0 > m) i0 = 2u * m - i0;
        if (i1 > m) i1 = 2u * m - i1;
        tr[j] = u[i0];
        ti[j] = u[i1];
    }
    DSPDoubleSplitComplex sc = {tr, ti};
    vDSP_fft_zripD(setup, &sc, 1, lg2m, kFFTDirection_Forward);
    out[0] = 0.5 * tr[0];
    out[m] = 0.5 * ti[0];
    for (uint32_t k = 1u; k < m; k++) out[k] = 0.5 * tr[k];
}

static void vdsp_dct1_raw_f(FFTSetup setup, uint32_t lg2m, uint32_t m,
                            const float *u, float *out, float *tr, float *ti)
{
    const uint32_t mh = m >> 1u;
    for (uint32_t j = 0u; j < mh; j++) {
        tr[j] = u[2u * j];
        ti[j] = u[2u * j + 1u];
    }
    tr[mh] = u[m];
    ti[mh] = u[m - 1u];
    for (uint32_t j = mh + 1u; j < m; j++) {
        uint32_t i0 = 2u * m - 2u * j;
        uint32_t i1 = 2u * m - (2u * j + 1u);
        tr[j] = u[i0];
        ti[j] = u[i1];
    }
    DSPSplitComplex sc = {tr, ti};
    vDSP_fft_zrip(setup, &sc, 1, lg2m, kFFTDirection_Forward);
    float half = 0.5f;
    vDSP_vsmul(tr, 1, &half, out, 1, m);
    out[m] = 0.5f * ti[0];
}

// Exact decoupled quasi-tridiagonal Chebyshev-Tau elimination in double
static void cheb_tau_solve_d(const double *b, double *a, uint32_t m, double lam,
                             double *beta, double *gamma)
{
    for (uint32_t par = 0u; par < 2u; par++) {
        uint32_t cnt = (par == 0u) ? (m / 2u + 1u) : (m / 2u);
        double nb = 0.0, ng = 0.0, P = 1.0, Q = 0.0;
        for (int r = (int)cnt - 1; r >= 1; r--) {
            uint32_t k = par + 2u * (uint32_t)r;
            double fk = (double)k;
            double ck2 = (k == 2u) ? 2.0 : 1.0;
            double ek = (k <= m - 2u) ? 1.0 : 0.0;
            double ek2 = (k + 2u <= m - 2u) ? 1.0 : 0.0;
            double s_lo = ck2 / (4.0 * fk * (fk - 1.0));
            double s_md = ek / (2.0 * (fk * fk - 1.0));
            double s_hi = ek2 / (4.0 * fk * (fk + 1.0));
            double l_r = -lam * s_lo;
            double d_r = 1.0 + lam * s_md;
            double u_r = -lam * s_hi;
            double rhs = -s_lo * b[k - 2u];
            if (ek > 0.0) rhs += s_md * b[k];
            if (ek2 > 0.0) rhs -= s_hi * b[k + 2u];
            double den = d_r - u_r * nb;
            double br = l_r / den;
            double gr = (rhs - u_r * ng) / den;
            beta[r - 1] = br;
            gamma[r - 1] = gr;
            Q += P * gr;
            P = 1.0 - P * br;
            nb = br;
            ng = gr;
        }
        double ac = (cnt > 1u) ? (-Q / P) : 0.0;
        a[par] = ac;
        for (uint32_t r = 1u; r < cnt; r++) {
            ac = gamma[r - 1u] - beta[r - 1u] * ac;
            a[par + 2u * r] = ac;
        }
    }
}

static void cheb_tau_solve_f(const float *b, float *a, uint32_t m, float lam,
                             float *beta, float *gamma)
{
    for (uint32_t par = 0u; par < 2u; par++) {
        uint32_t cnt = (par == 0u) ? (m / 2u + 1u) : (m / 2u);
        double nb = 0.0, ng = 0.0, P = 1.0, Q = 0.0;
        double dlam = (double)lam;
        for (int r = (int)cnt - 1; r >= 1; r--) {
            uint32_t k = par + 2u * (uint32_t)r;
            double fk = (double)k;
            double ck2 = (k == 2u) ? 2.0 : 1.0;
            double ek = (k <= m - 2u) ? 1.0 : 0.0;
            double ek2 = (k + 2u <= m - 2u) ? 1.0 : 0.0;
            double s_lo = ck2 / (4.0 * fk * (fk - 1.0));
            double s_md = ek / (2.0 * (fk * fk - 1.0));
            double s_hi = ek2 / (4.0 * fk * (fk + 1.0));
            double l_r = -dlam * s_lo;
            double d_r = 1.0 + dlam * s_md;
            double u_r = -dlam * s_hi;
            double rhs = -s_lo * (double)b[k - 2u];
            if (ek > 0.0) rhs += s_md * (double)b[k];
            if (ek2 > 0.0) rhs -= s_hi * (double)b[k + 2u];
            double den = d_r - u_r * nb;
            double br = l_r / den;
            double gr = (rhs - u_r * ng) / den;
            beta[r - 1] = (float)br;
            gamma[r - 1] = (float)gr;
            Q += P * gr;
            P = 1.0 - P * br;
            nb = br;
            ng = gr;
        }
        double ac = (cnt > 1u) ? (-Q / P) : 0.0;
        a[par] = (float)ac;
        for (uint32_t r = 1u; r < cnt; r++) {
            ac = (double)gamma[r - 1u] - (double)beta[r - 1u] * ac;
            a[par + 2u * r] = (float)ac;
        }
    }
}

typedef struct ks_w_d {
    double E, E2, Q, f1, f2, f3, neg_half_k, dealias;
} ks_w_d;

static void compute_ks_weights_d(uint32_t n, double dt, double lx, ks_w_d *w)
{
    const uint32_t nh = n / 2u + 1u;
    const uint32_t cut = n / 3u;
    const double dk = 2.0 * M_PI / lx;
    const uint32_t M_C = 32u;
    for (uint32_t k = 0u; k < nh; k++) {
        double kv = (k == n / 2u) ? 0.0 : ((double)k * dk);
        double L = kv * kv - kv * kv * kv * kv;
        double z0 = L * dt;
        w[k].E = exp(z0);
        w[k].E2 = exp(0.5 * z0);
        double sq = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (uint32_t r = 0u; r < M_C; r++) {
            double th = M_PI * ((double)r + 0.5) / (double)M_C;
            double zr = z0 + cos(th), zi = sin(th);
            double ez = exp(zr), eh = exp(0.5 * zr);
            double er = ez * cos(zi), ei = ez * sin(zi);
            double hr = eh * cos(0.5 * zi), hi = eh * sin(0.5 * zi);
            double z2r = zr * zr - zi * zi, z2i = 2.0 * zr * zi;
            double z3r = z2r * zr - z2i * zi, z3i = z2r * zi + z2i * zr;
            double den1 = zr * zr + zi * zi;
            double den3 = z3r * z3r + z3i * z3i;
            sq += ((hr - 1.0) * zr + hi * zi) / den1;
            double p1r = 4.0 - 3.0 * zr + z2r, p1i = -3.0 * zi + z2i;
            double n1r = -4.0 - zr + (er * p1r - ei * p1i);
            double n1i = -zi + (er * p1i + ei * p1r);
            s1 += (n1r * z3r + n1i * z3i) / den3;
            double p2r = -2.0 + zr, p2i = zi;
            double n2r = 2.0 + zr + (er * p2r - ei * p2i);
            double n2i = zi + (er * p2i + ei * p2r);
            s2 += (n2r * z3r + n2i * z3i) / den3;
            double p3r = 4.0 - zr, p3i = -zi;
            double n3r = -4.0 - 3.0 * zr - z2r + (er * p3r - ei * p3i);
            double n3i = -3.0 * zi - z2i + (er * p3i + ei * p3r);
            s3 += (n3r * z3r + n3i * z3i) / den3;
        }
        double inv_m = dt / (double)M_C;
        w[k].Q = sq * inv_m;
        w[k].f1 = s1 * inv_m;
        w[k].f2 = s2 * inv_m;
        w[k].f3 = s3 * inv_m;
        w[k].neg_half_k = -0.5 * kv;
        w[k].dealias = (k * 3u < n && k != n / 2u) ? 1.0 : 0.0;
        (void)cut;
    }
}

// ---------------------------------------------------------------------------
// State Struct
// ---------------------------------------------------------------------------

typedef struct sp_vs_state {
    sp_vs_case which;
    int corrupt;
    uint32_t calls;
    size_t out_elems;
    double tol;

    bm_spectral_cheb_diff_desc cheb_d;
    bm_spectral_poisson2d_desc pois_d;
    bm_spectral_ns2d_desc ns_d;
    bm_spectral_nls2d_desc nls_d;
    bm_spectral_ks1d_desc ks_d;

    bm_gpu_spectral *ctx;
    id<MTLBuffer> in_buf[2];
    id<MTLBuffer> pot_buf[2];
    id<MTLBuffer> out_buf[2];

    // Pre-allocated zero-malloc vDSP baseline resources
    FFTSetup vdsp_setup;
    uint32_t vdsp_lg_max;
    float *vdsp_ws; // per-worker scratch or shared 2D scratch
    size_t vdsp_ws_stride;
    float *vdsp_tbl0; // Green's function / E1 / kin_re / ks_weights
    float *vdsp_tbl1; // E2 / kin_im
    float *vdsp_2d_a; // persistent 2D scratch (NS2D / NLS2D / CF-Poisson)
    float *vdsp_2d_b;

    NSMutableArray<BMVsSpCand *> *cands;
    int base_idx;
} sp_vs_state;

static void sp_vs_release(void *ptr)
{
    sp_vs_state *st = (sp_vs_state *)ptr;
    if (st == NULL) return;
    bm_gpu_spectral_free(st->ctx);
    st->in_buf[0] = nil;
    st->in_buf[1] = nil;
    st->pot_buf[0] = nil;
    st->pot_buf[1] = nil;
    st->out_buf[0] = nil;
    st->out_buf[1] = nil;
    if (st->vdsp_setup != NULL) vDSP_destroy_fftsetup(st->vdsp_setup);
    free(st->vdsp_ws);
    free(st->vdsp_tbl0);
    free(st->vdsp_tbl1);
    free(st->vdsp_2d_a);
    free(st->vdsp_2d_b);
    st->cands = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Parallel Pure-Double Reference Implementations (Atomic OOM Propagation)
// ---------------------------------------------------------------------------

static double *compute_ref_cheb1d_d(const bm_spectral_cheb_diff_desc *d,
                                    const float *in)
{
    uint32_t B = d->batch, nx = d->nx, m = nx - 1u;
    size_t tot = (size_t)B * nx;
    double *ref = (double *)malloc(tot * sizeof(double));
    if (ref == NULL) return NULL;
    uint32_t lg2m = (uint32_t)__builtin_ctz(2u * m);
    FFTSetupD setup = vDSP_create_fftsetupD(lg2m, kFFTRadix2);
    if (setup == NULL) {
        free(ref);
        return NULL;
    }
    double scale = 2.0 / (double)d->lx;
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     double *u = (double *)malloc((m + 1u) * sizeof(double));
                     double *c = (double *)malloc((m + 1u) * sizeof(double));
                     double *dc = (double *)malloc((m + 1u) * sizeof(double));
                     double *tr = (double *)malloc(m * sizeof(double));
                     double *ti = (double *)malloc(m * sizeof(double));
                     if (!u || !c || !dc || !tr || !ti) {
                         atomic_store_explicit(oom_p, 1, memory_order_relaxed);
                         free(u); free(c); free(dc); free(tr); free(ti);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     double inv_m = 1.0 / (double)m;
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = in + (size_t)b * nx;
                         double *dst = ref + (size_t)b * nx;
                         for (uint32_t j = 0u; j <= m; j++) u[j] = (double)src[j];
                         vdsp_dct1_raw_d(setup, lg2m, m, u, c, tr, ti);
                         c[0] *= 0.5 * inv_m;
                         for (uint32_t k = 1u; k < m; k++) c[k] *= inv_m;
                         c[m] *= 0.5 * inv_m;
                         dc[m] = 0.0;
                         double odd_a = 0.0, even_a = 0.0;
                         for (int k = (int)m - 1; k >= 1; k--) {
                             double term = 2.0 * (double)(k + 1) * c[k + 1];
                             if (k & 1) { odd_a += term; dc[k] = odd_a; }
                             else { even_a += term; dc[k] = even_a; }
                         }
                         even_a += 2.0 * c[1];
                         dc[0] = 0.5 * even_a;
                         dc[0] *= 2.0;
                         dc[m] *= 2.0;
                         vdsp_dct1_raw_d(setup, lg2m, m, dc, dst, tr, ti);
                         double out_sc = 0.5 * scale;
                         for (uint32_t j = 0u; j <= m; j++) dst[j] *= out_sc;
                     }
                     free(u); free(c); free(dc); free(tr); free(ti);
                   });
    vDSP_destroy_fftsetupD(setup);
    if (atomic_load_explicit(&oom, memory_order_relaxed) != 0) {
        free(ref);
        return NULL;
    }
    return ref;
}

static double *compute_ref_poisson2d_d(const bm_spectral_poisson2d_desc *d,
                                       const float *rhs)
{
    uint32_t B = d->batch, ny = d->ny, nx = d->nx;
    size_t plane = (size_t)ny * nx, tot = (size_t)B * plane;
    double *ref = (double *)malloc(tot * sizeof(double));
    if (ref == NULL) return NULL;
    uint32_t nxh = nx / 2u + 1u;
    uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    if (setup == NULL) {
        free(ref);
        return NULL;
    }
    double dkx = 2.0 * M_PI / (double)d->lx;
    double dky = 2.0 * M_PI / (double)d->ly;
    double alpha = (double)d->alpha;
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     size_t sp = (size_t)ny * nxh;
                     double *fr = (double *)malloc(sp * sizeof(double));
                     double *fi = (double *)malloc(sp * sizeof(double));
                     double *row = (double *)malloc(nx * sizeof(double));
                     double *cr = (double *)malloc(ny * sizeof(double));
                     double *ci = (double *)malloc(ny * sizeof(double));
                     double *tr = (double *)malloc((nx > ny ? nx : ny) * sizeof(double));
                     double *ti = (double *)malloc((nx > ny ? nx : ny) * sizeof(double));
                     if (!fr || !fi || !row || !cr || !ci || !tr || !ti) {
                         atomic_store_explicit(oom_p, 1, memory_order_relaxed);
                         free(fr); free(fi); free(row); free(cr); free(ci);
                         free(tr); free(ti);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     double inv_ny = 1.0 / (double)ny;
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = rhs + (size_t)b * plane;
                         double *dst = ref + (size_t)b * plane;
                         for (uint32_t y = 0u; y < ny; y++) {
                             for (uint32_t x = 0u; x < nx; x++)
                                 row[x] = (double)src[(size_t)y * nx + x];
                             vdsp_r2c_1d_d(setup, lgx, nx, row,
                                           fr + (size_t)y * nxh,
                                           fi + (size_t)y * nxh, tr, ti);
                         }
                         for (uint32_t p = 0u; p < nxh; p++) {
                             for (uint32_t y = 0u; y < ny; y++) {
                                 cr[y] = fr[(size_t)y * nxh + p];
                                 ci[y] = fi[(size_t)y * nxh + p];
                             }
                             DSPDoubleSplitComplex sc = {cr, ci};
                             vDSP_fft_zipD(setup, &sc, 1, lgy,
                                           kFFTDirection_Forward);
                             double kx = dkx * (double)p;
                             double kx2 = kx * kx;
                             for (uint32_t q = 0u; q < ny; q++) {
                                 int32_t qi = (q <= ny / 2u)
                                                  ? (int32_t)q
                                                  : (int32_t)q - (int32_t)ny;
                                 double ky = dky * (double)qi;
                                 double den = alpha + kx2 + ky * ky;
                                 double gv = (den == 0.0) ? 0.0 : (inv_ny / den);
                                 cr[q] *= gv;
                                 ci[q] *= gv;
                             }
                             vDSP_fft_zipD(setup, &sc, 1, lgy,
                                           kFFTDirection_Inverse);
                             for (uint32_t y = 0u; y < ny; y++) {
                                 fr[(size_t)y * nxh + p] = cr[y];
                                 fi[(size_t)y * nxh + p] = ci[y];
                             }
                         }
                         for (uint32_t y = 0u; y < ny; y++) {
                             vdsp_c2r_1d_d(setup, lgx, nx,
                                           fr + (size_t)y * nxh,
                                           fi + (size_t)y * nxh,
                                           dst + (size_t)y * nx, tr, ti);
                         }
                     }
                     free(fr); free(fi); free(row); free(cr); free(ci);
                     free(tr); free(ti);
                   });
    vDSP_destroy_fftsetupD(setup);
    if (atomic_load_explicit(&oom, memory_order_relaxed) != 0) {
        free(ref);
        return NULL;
    }
    return ref;
}

static void vdsp_r2c_2d_d(FFTSetupD setup, uint32_t lgy, uint32_t lgx,
                          uint32_t ny, uint32_t nx, const double *in,
                          double *fr, double *fi, _Atomic int *oom)
{
    uint32_t nxh = nx / 2u + 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      double *tr = (double *)malloc((nx >> 1u) * sizeof(double));
      double *ti = (double *)malloc((nx >> 1u) * sizeof(double));
      if (!tr || !ti) {
          atomic_store_explicit(oom, 1, memory_order_relaxed);
          free(tr); free(ti); return;
      }
      uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          vdsp_r2c_1d_d(setup, lgx, nx, in + (size_t)y * nx,
                        fr + (size_t)y * nxh, fi + (size_t)y * nxh, tr, ti);
      }
      free(tr); free(ti);
    });
    if (atomic_load_explicit(oom, memory_order_relaxed)) return;
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      double *cr = (double *)malloc(ny * sizeof(double));
      double *ci = (double *)malloc(ny * sizeof(double));
      if (!cr || !ci) {
          atomic_store_explicit(oom, 1, memory_order_relaxed);
          free(cr); free(ci); return;
      }
      uint32_t p0 = (uint32_t)((uint64_t)nxh * tid / SP_VS_GCD_PARTS);
      uint32_t p1 = (uint32_t)((uint64_t)nxh * (tid + 1u) / SP_VS_GCD_PARTS);
      DSPDoubleSplitComplex sc = {cr, ci};
      for (uint32_t p = p0; p < p1; p++) {
          for (uint32_t y = 0u; y < ny; y++) {
              cr[y] = fr[(size_t)y * nxh + p];
              ci[y] = fi[(size_t)y * nxh + p];
          }
          vDSP_fft_zipD(setup, &sc, 1, lgy, kFFTDirection_Forward);
          for (uint32_t y = 0u; y < ny; y++) {
              fr[(size_t)y * nxh + p] = cr[y];
              fi[(size_t)y * nxh + p] = ci[y];
          }
      }
      free(cr); free(ci);
    });
}

static void vdsp_c2r_2d_d(FFTSetupD setup, uint32_t lgy, uint32_t lgx,
                          uint32_t ny, uint32_t nx, const double *fr,
                          const double *fi, double *tmp_r, double *tmp_i,
                          double *out, _Atomic int *oom)
{
    uint32_t nxh = nx / 2u + 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    double inv_ny = 1.0 / (double)ny;
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      double *cr = (double *)malloc(ny * sizeof(double));
      double *ci = (double *)malloc(ny * sizeof(double));
      if (!cr || !ci) {
          atomic_store_explicit(oom, 1, memory_order_relaxed);
          free(cr); free(ci); return;
      }
      uint32_t p0 = (uint32_t)((uint64_t)nxh * tid / SP_VS_GCD_PARTS);
      uint32_t p1 = (uint32_t)((uint64_t)nxh * (tid + 1u) / SP_VS_GCD_PARTS);
      DSPDoubleSplitComplex sc = {cr, ci};
      for (uint32_t p = p0; p < p1; p++) {
          for (uint32_t y = 0u; y < ny; y++) {
              cr[y] = fr[(size_t)y * nxh + p];
              ci[y] = fi[(size_t)y * nxh + p];
          }
          vDSP_fft_zipD(setup, &sc, 1, lgy, kFFTDirection_Inverse);
          for (uint32_t y = 0u; y < ny; y++) {
              tmp_r[(size_t)y * nxh + p] = cr[y] * inv_ny;
              tmp_i[(size_t)y * nxh + p] = ci[y] * inv_ny;
          }
      }
      free(cr); free(ci);
    });
    if (atomic_load_explicit(oom, memory_order_relaxed)) return;
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      double *tr = (double *)malloc((nx >> 1u) * sizeof(double));
      double *ti = (double *)malloc((nx >> 1u) * sizeof(double));
      if (!tr || !ti) {
          atomic_store_explicit(oom, 1, memory_order_relaxed);
          free(tr); free(ti); return;
      }
      uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          vdsp_c2r_1d_d(setup, lgx, nx, tmp_r + (size_t)y * nxh,
                        tmp_i + (size_t)y * nxh, out + (size_t)y * nx, tr, ti);
      }
      free(tr); free(ti);
    });
}

static double *compute_ref_ns2d_d(const bm_spectral_ns2d_desc *d,
                                  const float *w_in)
{
    uint32_t ny = d->ny, nx = d->nx, nxh = nx / 2u + 1u;
    size_t hw = (size_t)ny * nx, sp = (size_t)ny * nxh;
    double *ref = (double *)malloc(hw * sizeof(double));
    double *wr = (double *)malloc(sp * sizeof(double));
    double *wi = (double *)malloc(sp * sizeof(double));
    double *sr = (double *)malloc(sp * sizeof(double));
    double *si = (double *)malloc(sp * sizeof(double));
    double *ar = (double *)malloc(sp * sizeof(double));
    double *ai = (double *)malloc(sp * sizeof(double));
    double *nr = (double *)malloc(sp * sizeof(double));
    double *ni = (double *)malloc(sp * sizeof(double));
    double *tr = (double *)malloc(sp * sizeof(double));
    double *ti = (double *)malloc(sp * sizeof(double));
    double *tmp_r = (double *)malloc(sp * sizeof(double));
    double *tmp_i = (double *)malloc(sp * sizeof(double));
    double *pux = (double *)malloc(hw * sizeof(double));
    double *puy = (double *)malloc(hw * sizeof(double));
    double *pwx = (double *)malloc(hw * sizeof(double));
    double *pwy = (double *)malloc(hw * sizeof(double));
    double *pnl = (double *)malloc(hw * sizeof(double));
    uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    if (!ref || !wr || !wi || !sr || !si || !ar || !ai || !nr || !ni || !tr ||
        !ti || !tmp_r || !tmp_i || !pux || !puy || !pwx || !pwy || !pnl ||
        !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ref); free(wr); free(wi); free(sr); free(si); free(ar); free(ai);
        free(nr); free(ni); free(tr); free(ti); free(tmp_r); free(tmp_i);
        free(pux); free(puy); free(pwx); free(pwy); free(pnl);
        return NULL;
    }
    for (size_t i = 0u; i < hw; i++) ref[i] = (double)w_in[i];
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    vdsp_r2c_2d_d(setup, lgy, lgx, ny, nx, ref, wr, wi, oom_p);
    double dkx = 2.0 * M_PI / (double)d->lx, dky = 2.0 * M_PI / (double)d->ly;
    double dt = (double)d->dt, nu = (double)d->nu;

    #define NS_EVAL_D(IN_R, IN_I)                                              \
        do {                                                                   \
            for (int ch_ = 0; ch_ < 4; ch_++) {                                \
                for (uint32_t q = 0u; q < ny; q++) {                           \
                    int32_t qi = (q <= ny / 2u) ? (int32_t)q                   \
                                                : (int32_t)q - (int32_t)ny;    \
                    double ky = (q == ny / 2u) ? 0.0 : (dky * (double)qi);     \
                    int yok = ((uint32_t)abs(qi) * 3u < ny);                   \
                    for (uint32_t p = 0u; p < nxh; p++) {                      \
                        size_t id = (size_t)q * nxh + p;                       \
                        if (!yok || p * 3u >= nx || (p == 0u && q == 0u)) {    \
                            tr[id] = 0.0; ti[id] = 0.0; continue;              \
                        }                                                      \
                        double kx = (p == nx / 2u) ? 0.0 : (dkx * (double)p);  \
                        double rv = (IN_R)[id], iv = (IN_I)[id];               \
                        if (ch_ < 2) {                                         \
                            double invk = 1.0 / (kx * kx + ky * ky);           \
                            double pr = rv * invk, pi = iv * invk;             \
                            if (ch_ == 0) { tr[id] = -ky * pi; ti[id] = ky * pr; } \
                            else { tr[id] = kx * pi; ti[id] = -kx * pr; }      \
                        } else if (ch_ == 2) {                                 \
                            tr[id] = -kx * iv; ti[id] = kx * rv;               \
                        } else {                                               \
                            tr[id] = -ky * iv; ti[id] = ky * rv;               \
                        }                                                      \
                    }                                                          \
                }                                                              \
                double *dst_ = (ch_ == 0) ? pux : (ch_ == 1) ? puy             \
                               : (ch_ == 2) ? pwx : pwy;                       \
                vdsp_c2r_2d_d(setup, lgy, lgx, ny, nx, tr, ti, tmp_r, tmp_i,   \
                              dst_, &oom);                                     \
            }                                                                  \
            for (size_t i_ = 0u; i_ < hw; i_++)                                \
                pnl[i_] = -(pux[i_] * pwx[i_] + puy[i_] * pwy[i_]);            \
            vdsp_r2c_2d_d(setup, lgy, lgx, ny, nx, pnl, nr, ni, &oom);         \
        } while (0)

    for (uint32_t s = 0u; s < d->n_steps && !atomic_load(&oom); s++) {
        NS_EVAL_D(wr, wi);
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky * (double)qi;
            int yok = ((uint32_t)abs(qi) * 3u < ny);
            for (uint32_t p = 0u; p < nxh; p++) {
                size_t id = (size_t)q * nxh + p;
                double kx = dkx * (double)p;
                double k2 = kx * kx + ky * ky;
                double e1 = exp(-0.5 * nu * k2 * dt), e2 = exp(-nu * k2 * dt);
                double dm = (yok && p * 3u < nx) ? dt : 0.0;
                double kr = nr[id] * dm, ki = ni[id] * dm;
                ar[id] = e2 * (wr[id] + kr / 6.0);
                ai[id] = e2 * (wi[id] + ki / 6.0);
                sr[id] = e1 * (wr[id] + 0.5 * kr);
                si[id] = e1 * (wi[id] + 0.5 * ki);
            }
        }
        NS_EVAL_D(sr, si);
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky * (double)qi;
            int yok = ((uint32_t)abs(qi) * 3u < ny);
            for (uint32_t p = 0u; p < nxh; p++) {
                size_t id = (size_t)q * nxh + p;
                double kx = dkx * (double)p;
                double k2 = kx * kx + ky * ky;
                double e1 = exp(-0.5 * nu * k2 * dt);
                double dm = (yok && p * 3u < nx) ? dt : 0.0;
                double kr = nr[id] * dm, ki = ni[id] * dm;
                ar[id] += (e1 / 3.0) * kr;
                ai[id] += (e1 / 3.0) * ki;
                sr[id] = e1 * wr[id] + 0.5 * kr;
                si[id] = e1 * wi[id] + 0.5 * ki;
            }
        }
        NS_EVAL_D(sr, si);
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            double ky = dky * (double)qi;
            int yok = ((uint32_t)abs(qi) * 3u < ny);
            for (uint32_t p = 0u; p < nxh; p++) {
                size_t id = (size_t)q * nxh + p;
                double kx = dkx * (double)p;
                double k2 = kx * kx + ky * ky;
                double e1 = exp(-0.5 * nu * k2 * dt), e2 = exp(-nu * k2 * dt);
                double dm = (yok && p * 3u < nx) ? dt : 0.0;
                double kr = nr[id] * dm, ki = ni[id] * dm;
                ar[id] += (e1 / 3.0) * kr;
                ai[id] += (e1 / 3.0) * ki;
                sr[id] = e2 * wr[id] + e1 * kr;
                si[id] = e2 * wi[id] + e1 * ki;
            }
        }
        NS_EVAL_D(sr, si);
        for (uint32_t q = 0u; q < ny; q++) {
            int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
            int yok = ((uint32_t)abs(qi) * 3u < ny);
            for (uint32_t p = 0u; p < nxh; p++) {
                size_t id = (size_t)q * nxh + p;
                double dm = (yok && p * 3u < nx) ? dt : 0.0;
                wr[id] = ar[id] + (nr[id] * dm) / 6.0;
                wi[id] = ai[id] + (ni[id] * dm) / 6.0;
            }
        }
    }
    #undef NS_EVAL_D
    if (!atomic_load(&oom)) {
        vdsp_c2r_2d_d(setup, lgy, lgx, ny, nx, wr, wi, tmp_r, tmp_i, ref, &oom);
    }
    vDSP_destroy_fftsetupD(setup);
    free(wr); free(wi); free(sr); free(si); free(ar); free(ai);
    free(nr); free(ni); free(tr); free(ti); free(tmp_r); free(tmp_i);
    free(pux); free(puy); free(pwx); free(pwy); free(pnl);
    if (atomic_load(&oom)) { free(ref); return NULL; }
    return ref;
}

static double *compute_ref_nls2d_d(const bm_spectral_nls2d_desc *d,
                                   const float *psi_in, const float *pot)
{
    uint32_t ny = d->ny, nx = d->nx;
    size_t hw = (size_t)ny * nx;
    double *ref = (double *)malloc(2u * hw * sizeof(double));
    double *re = (double *)malloc(hw * sizeof(double));
    double *im = (double *)malloc(hw * sizeof(double));
    uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    if (!ref || !re || !im || !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ref); free(re); free(im);
        return NULL;
    }
    for (size_t i = 0u; i < hw; i++) {
        re[i] = (double)psi_in[2u * i];
        im[i] = (double)psi_in[2u * i + 1u];
    }
    double dkx = 2.0 * M_PI / (double)d->lx, dky = 2.0 * M_PI / (double)d->ly;
    double dt = (double)d->dt, g = (double)d->g;
    double inv_hw = 1.0 / (double)hw;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;

    for (uint32_t s = 0u; s < d->n_steps && !atomic_load(&oom); s++) {
        double nl_dt = (s == 0u) ? (-0.5 * dt) : (-dt);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              size_t base = (size_t)y * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  size_t id = base + x;
                  double v = pot ? (double)pot[id] : 0.0;
                  double ph = nl_dt * (v + g * (re[id] * re[id] + im[id] * im[id]));
                  double c = cos(ph), sn = sin(ph);
                  double nr = re[id] * c - im[id] * sn;
                  double ni = re[id] * sn + im[id] * c;
                  re[id] = nr; im[id] = ni;
              }
              DSPDoubleSplitComplex sc = {re + base, im + base};
              vDSP_fft_zipD(setup, &sc, 1, lgx, kFFTDirection_Forward);
          }
        });
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          double *cr = (double *)malloc(ny * sizeof(double));
          double *ci = (double *)malloc(ny * sizeof(double));
          if (!cr || !ci) {
              atomic_store_explicit(oom_p, 1, memory_order_relaxed);
              free(cr); free(ci); return;
          }
          uint32_t x0 = (uint32_t)((uint64_t)nx * tid / SP_VS_GCD_PARTS);
          uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / SP_VS_GCD_PARTS);
          DSPDoubleSplitComplex sc = {cr, ci};
          for (uint32_t x = x0; x < x1; x++) {
              int32_t xi = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
              double kx2 = (dkx * (double)xi) * (dkx * (double)xi);
              for (uint32_t y = 0u; y < ny; y++) {
                  cr[y] = re[(size_t)y * nx + x];
                  ci[y] = im[(size_t)y * nx + x];
              }
              vDSP_fft_zipD(setup, &sc, 1, lgy, kFFTDirection_Forward);
              for (uint32_t y = 0u; y < ny; y++) {
                  int32_t yi = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
                  double ky = dky * (double)yi;
                  double ph = -0.5 * (kx2 + ky * ky) * dt;
                  double c = cos(ph), sn = sin(ph);
                  double nr = cr[y] * c - ci[y] * sn;
                  double ni = cr[y] * sn + ci[y] * c;
                  cr[y] = nr; ci[y] = ni;
              }
              vDSP_fft_zipD(setup, &sc, 1, lgy, kFFTDirection_Inverse);
              for (uint32_t y = 0u; y < ny; y++) {
                  re[(size_t)y * nx + x] = cr[y];
                  im[(size_t)y * nx + x] = ci[y];
              }
          }
          free(cr); free(ci);
        });
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              size_t base = (size_t)y * nx;
              DSPDoubleSplitComplex sc = {re + base, im + base};
              vDSP_fft_zipD(setup, &sc, 1, lgx, kFFTDirection_Inverse);
              for (uint32_t x = 0u; x < nx; x++) {
                  re[base + x] *= inv_hw;
                  im[base + x] *= inv_hw;
              }
          }
        });
    }
    if (!atomic_load(&oom)) {
        double half_nl = -0.5 * dt;
        for (size_t i = 0u; i < hw; i++) {
            double v = pot ? (double)pot[i] : 0.0;
            double ph = half_nl * (v + g * (re[i] * re[i] + im[i] * im[i]));
            double c = cos(ph), sn = sin(ph);
            ref[2u * i] = re[i] * c - im[i] * sn;
            ref[2u * i + 1u] = re[i] * sn + im[i] * c;
        }
    }
    vDSP_destroy_fftsetupD(setup);
    free(re); free(im);
    if (atomic_load(&oom)) { free(ref); return NULL; }
    return ref;
}

static double *compute_ref_ks1d_d(const bm_spectral_ks1d_desc *d,
                                  const float *u_in)
{
    uint32_t B = d->batch, n = d->n, nh = n / 2u + 1u;
    size_t tot = (size_t)B * n;
    double *ref = (double *)malloc(tot * sizeof(double));
    ks_w_d *W = (ks_w_d *)malloc(nh * sizeof(ks_w_d));
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    FFTSetupD setup = vDSP_create_fftsetupD(lg, kFFTRadix2);
    if (!ref || !W || !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ref); free(W);
        return NULL;
    }
    compute_ks_weights_d(n, (double)d->dt, (double)d->lx, W);
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     double *vr = (double *)malloc(nh * sizeof(double));
                     double *vi = (double *)malloc(nh * sizeof(double));
                     double *ar = (double *)malloc(nh * sizeof(double));
                     double *ai = (double *)malloc(nh * sizeof(double));
                     double *br = (double *)malloc(nh * sizeof(double));
                     double *bi = (double *)malloc(nh * sizeof(double));
                     double *cr = (double *)malloc(nh * sizeof(double));
                     double *ci = (double *)malloc(nh * sizeof(double));
                     double *n0r = (double *)malloc(nh * sizeof(double));
                     double *n0i = (double *)malloc(nh * sizeof(double));
                     double *nar = (double *)malloc(nh * sizeof(double));
                     double *nai = (double *)malloc(nh * sizeof(double));
                     double *nbr = (double *)malloc(nh * sizeof(double));
                     double *nbi = (double *)malloc(nh * sizeof(double));
                     double *phys = (double *)malloc(n * sizeof(double));
                     double *tr = (double *)malloc((n >> 1u) * sizeof(double));
                     double *ti = (double *)malloc((n >> 1u) * sizeof(double));
                     if (!vr || !vi || !ar || !ai || !br || !bi || !cr || !ci ||
                         !n0r || !n0i || !nar || !nai || !nbr || !nbi ||
                         !phys || !tr || !ti) {
                         atomic_store_explicit(oom_p, 1, memory_order_relaxed);
                         free(vr); free(vi); free(ar); free(ai); free(br);
                         free(bi); free(cr); free(ci); free(n0r); free(n0i);
                         free(nar); free(nai); free(nbr); free(nbi);
                         free(phys); free(tr); free(ti);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     #define KS_NL_D(IR, II, OR, OI)                           \
                         do {                                                  \
                             vdsp_c2r_1d_d(setup, lg, n, (IR), (II), phys, tr, ti); \
                             for (uint32_t j_ = 0u; j_ < n; j_++)              \
                                 phys[j_] *= phys[j_];                         \
                             vdsp_r2c_1d_d(setup, lg, n, phys, (OR), (OI), tr, ti); \
                             for (uint32_t k_ = 0u; k_ < nh; k_++) {           \
                                 double f_ = W[k_].neg_half_k * W[k_].dealias; \
                                 double rr_ = (OR)[k_], ii_ = (OI)[k_];        \
                                 (OR)[k_] = -f_ * ii_;                         \
                                 (OI)[k_] = f_ * rr_;                          \
                             }                                                 \
                         } while (0)
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = u_in + (size_t)b * n;
                         for (uint32_t j = 0u; j < n; j++) phys[j] = (double)src[j];
                         vdsp_r2c_1d_d(setup, lg, n, phys, vr, vi, tr, ti);
                         for (uint32_t s = 0u; s < d->n_steps; s++) {
                             KS_NL_D(vr, vi, n0r, n0i);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 ar[k] = W[k].E2 * vr[k] + W[k].Q * n0r[k];
                                 ai[k] = W[k].E2 * vi[k] + W[k].Q * n0i[k];
                             }
                             KS_NL_D(ar, ai, nar, nai);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 br[k] = W[k].E2 * vr[k] + W[k].Q * nar[k];
                                 bi[k] = W[k].E2 * vi[k] + W[k].Q * nai[k];
                             }
                             KS_NL_D(br, bi, nbr, nbi);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 cr[k] = W[k].E2 * ar[k] +
                                         W[k].Q * (2.0 * nbr[k] - n0r[k]);
                                 ci[k] = W[k].E2 * ai[k] +
                                         W[k].Q * (2.0 * nbi[k] - n0i[k]);
                             }
                             KS_NL_D(cr, ci, br, bi);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 vr[k] = W[k].E * vr[k] + W[k].f1 * n0r[k] +
                                         2.0 * W[k].f2 * (nar[k] + nbr[k]) +
                                         W[k].f3 * br[k];
                                 vi[k] = W[k].E * vi[k] + W[k].f1 * n0i[k] +
                                         2.0 * W[k].f2 * (nai[k] + nbi[k]) +
                                         W[k].f3 * bi[k];
                             }
                         }
                         vdsp_c2r_1d_d(setup, lg, n, vr, vi,
                                       ref + (size_t)b * n, tr, ti);
                     }
                     #undef KS_NL_D
                     free(vr); free(vi); free(ar); free(ai); free(br);
                     free(bi); free(cr); free(ci); free(n0r); free(n0i);
                     free(nar); free(nai); free(nbr); free(nbi);
                     free(phys); free(tr); free(ti);
                   });
    vDSP_destroy_fftsetupD(setup);
    free(W);
    if (atomic_load(&oom)) { free(ref); return NULL; }
    return ref;
}

static double *compute_ref_cf_poisson2d_d(const bm_spectral_poisson2d_desc *d,
                                          const float *rhs)
{
    uint32_t ny = d->ny, nx = d->nx, m = nx - 1u, nyh = ny / 2u + 1u;
    size_t plane = (size_t)ny * nx, sp = (size_t)nyh * nx;
    double *ref = (double *)malloc(plane * sizeof(double));
    double *fr = (double *)malloc(sp * sizeof(double));
    double *fi = (double *)malloc(sp * sizeof(double));
    uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    uint32_t lg2m = (uint32_t)__builtin_ctz(2u * m);
    FFTSetupD setup =
        vDSP_create_fftsetupD(lgy > lg2m ? lgy : lg2m, kFFTRadix2);
    if (!ref || !fr || !fi || !setup) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ref); free(fr); free(fi);
        return NULL;
    }
    double dky = 2.0 * M_PI / (double)d->ly;
    double alpha = (double)d->alpha;
    double hx = 0.5 * (double)d->lx, hx2 = hx * hx;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;

    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      double *col = (double *)malloc(ny * sizeof(double));
      double *cr = (double *)malloc(nyh * sizeof(double));
      double *ci = (double *)malloc(nyh * sizeof(double));
      double *tr = (double *)malloc((ny >> 1u) * sizeof(double));
      double *ti = (double *)malloc((ny >> 1u) * sizeof(double));
      if (!col || !cr || !ci || !tr || !ti) {
          atomic_store_explicit(oom_p, 1, memory_order_relaxed);
          free(col); free(cr); free(ci); free(tr); free(ti); return;
      }
      uint32_t x0 = (uint32_t)((uint64_t)nx * tid / SP_VS_GCD_PARTS);
      uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t x = x0; x < x1; x++) {
          for (uint32_t y = 0u; y < ny; y++)
              col[y] = (double)rhs[(size_t)y * nx + x];
          vdsp_r2c_1d_d(setup, lgy, ny, col, cr, ci, tr, ti);
          for (uint32_t q = 0u; q < nyh; q++) {
              fr[(size_t)q * nx + x] = cr[q];
              fi[(size_t)q * nx + x] = ci[q];
          }
      }
      free(col); free(cr); free(ci); free(tr); free(ti);
    });
    if (!atomic_load(&oom)) {
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          double *b = (double *)malloc(nx * sizeof(double));
          double *a = (double *)malloc(nx * sizeof(double));
          double *tr = (double *)malloc(m * sizeof(double));
          double *ti = (double *)malloc(m * sizeof(double));
          double *be = (double *)malloc((m / 2u + 2u) * sizeof(double));
          double *ga = (double *)malloc((m / 2u + 2u) * sizeof(double));
          if (!b || !a || !tr || !ti || !be || !ga) {
              atomic_store_explicit(oom_p, 1, memory_order_relaxed);
              free(b); free(a); free(tr); free(ti); free(be); free(ga); return;
          }
          uint32_t q0 = (uint32_t)((uint64_t)nyh * tid / SP_VS_GCD_PARTS);
          uint32_t q1 = (uint32_t)((uint64_t)nyh * (tid + 1u) / SP_VS_GCD_PARTS);
          double sc_b = hx2 / (double)m;
          for (uint32_t q = q0; q < q1; q++) {
              double ky = dky * (double)q;
              double lam = (alpha + ky * ky) * hx2;
              for (int comp = 0; comp < 2; comp++) {
                  double *row = (comp == 0 ? fr : fi) + (size_t)q * nx;
                  if (comp == 1 && (q == 0u || q == ny / 2u)) {
                      memset(row, 0, nx * sizeof(double));
                      continue;
                  }
                  vdsp_dct1_raw_d(setup, lg2m, m, row, b, tr, ti);
                  b[0] *= 0.5 * sc_b;
                  for (uint32_t k = 1u; k < m; k++) b[k] *= sc_b;
                  b[m] *= 0.5 * sc_b;
                  cheb_tau_solve_d(b, a, m, lam, be, ga);
                  a[0] *= 2.0; a[m] *= 2.0;
                  vdsp_dct1_raw_d(setup, lg2m, m, a, row, tr, ti);
                  for (uint32_t j = 0u; j <= m; j++) row[j] *= 0.5;
              }
          }
          free(b); free(a); free(tr); free(ti); free(be); free(ga);
        });
    }
    if (!atomic_load(&oom)) {
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          double *col = (double *)malloc(ny * sizeof(double));
          double *cr = (double *)malloc(nyh * sizeof(double));
          double *ci = (double *)malloc(nyh * sizeof(double));
          double *tr = (double *)malloc((ny >> 1u) * sizeof(double));
          double *ti = (double *)malloc((ny >> 1u) * sizeof(double));
          if (!col || !cr || !ci || !tr || !ti) {
              atomic_store_explicit(oom_p, 1, memory_order_relaxed);
              free(col); free(cr); free(ci); free(tr); free(ti); return;
          }
          uint32_t x0 = (uint32_t)((uint64_t)nx * tid / SP_VS_GCD_PARTS);
          uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t x = x0; x < x1; x++) {
              for (uint32_t q = 0u; q < nyh; q++) {
                  cr[q] = fr[(size_t)q * nx + x];
                  ci[q] = fi[(size_t)q * nx + x];
              }
              vdsp_c2r_1d_d(setup, lgy, ny, cr, ci, col, tr, ti);
              for (uint32_t y = 0u; y < ny; y++)
                  ref[(size_t)y * nx + x] = col[y];
          }
          free(col); free(cr); free(ci); free(tr); free(ti);
        });
    }
    vDSP_destroy_fftsetupD(setup);
    free(fr); free(fi);
    if (atomic_load(&oom)) { free(ref); return NULL; }
    return ref;
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core Accelerate vDSP + GCD Baselines (All 6 Cases)
// ---------------------------------------------------------------------------

static bm_status run_vdsp_cheb1d(const sp_vs_state *st)
{
    uint32_t B = st->cheb_d.batch, nx = st->cheb_d.nx, m = nx - 1u;
    uint32_t lg2m = (uint32_t)__builtin_ctz(2u * m);
    const float *in = (const float *)st->in_buf[VS_BASE].contents;
    float *out = (float *)st->out_buf[VS_BASE].contents;
    float scale = 2.0f / st->cheb_d.lx;
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     float *ws = ws_base + tid * ws_stride;
                     float *c = ws;
                     float *dc = c + nx;
                     float *tr = dc + nx;
                     float *ti = tr + m;
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     float inv_m = 1.0f / (float)m;
                     float out_sc = 0.5f * scale;
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = in + (size_t)b * nx;
                         float *dst = out + (size_t)b * nx;
                         vdsp_dct1_raw_f(setup, lg2m, m, src, c, tr, ti);
                         vDSP_vsmul(c, 1, &inv_m, c, 1, nx);
                         c[0] *= 0.5f;
                         c[m] *= 0.5f;
                         dc[m] = 0.0f;
                         double odd_a = 0.0, even_a = 0.0;
                         for (int k = (int)m - 1; k >= 1; k--) {
                             double term = 2.0 * (double)(k + 1) * (double)c[k + 1];
                             if (k & 1) { odd_a += term; dc[k] = (float)odd_a; }
                             else { even_a += term; dc[k] = (float)even_a; }
                         }
                         even_a += 2.0 * (double)c[1];
                         dc[0] = (float)(0.5 * even_a);
                         dc[0] *= 2.0f;
                         dc[m] *= 2.0f;
                         vdsp_dct1_raw_f(setup, lg2m, m, dc, dst, tr, ti);
                         vDSP_vsmul(dst, 1, &out_sc, dst, 1, nx);
                     }
                   });
    return BM_OK;
}

static bm_status run_vdsp_poisson2d(const sp_vs_state *st)
{
    uint32_t B = st->pois_d.batch, ny = st->pois_d.ny, nx = st->pois_d.nx;
    uint32_t nxh = nx / 2u + 1u;
    uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
    const float *rhs = (const float *)st->in_buf[VS_BASE].contents;
    float *u_out = (float *)st->out_buf[VS_BASE].contents;
    const float *green = st->vdsp_tbl0;
    size_t plane = (size_t)ny * nx, sp = (size_t)ny * nxh;
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     float *ws = ws_base + tid * ws_stride;
                     float *fr = ws;
                     float *fi = fr + sp;
                     float *cr = fi + sp;
                     float *ci = cr + ny;
                     float *tr = ci + ny;
                     float *ti = tr + (nx >> 1u);
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     DSPSplitComplex sc = {cr, ci};
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = rhs + (size_t)b * plane;
                         float *dst = u_out + (size_t)b * plane;
                         for (uint32_t y = 0u; y < ny; y++) {
                             vdsp_r2c_1d_f(setup, lgx, nx, src + (size_t)y * nx,
                                           fr + (size_t)y * nxh,
                                           fi + (size_t)y * nxh, tr, ti);
                         }
                         for (uint32_t p = 0u; p < nxh; p++) {
                             for (uint32_t y = 0u; y < ny; y++) {
                                 cr[y] = fr[(size_t)y * nxh + p];
                                 ci[y] = fi[(size_t)y * nxh + p];
                             }
                             vDSP_fft_zip(setup, &sc, 1, lgy,
                                          kFFTDirection_Forward);
                             const float *gp = green + (size_t)p * ny;
                             vDSP_vmul(cr, 1, gp, 1, cr, 1, ny);
                             vDSP_vmul(ci, 1, gp, 1, ci, 1, ny);
                             vDSP_fft_zip(setup, &sc, 1, lgy,
                                          kFFTDirection_Inverse);
                             for (uint32_t y = 0u; y < ny; y++) {
                                 fr[(size_t)y * nxh + p] = cr[y];
                                 fi[(size_t)y * nxh + p] = ci[y];
                             }
                         }
                         for (uint32_t y = 0u; y < ny; y++) {
                             vdsp_c2r_1d_f(setup, lgx, nx, fr + (size_t)y * nxh,
                                           fi + (size_t)y * nxh,
                                           dst + (size_t)y * nx, tr, ti);
                         }
                     }
                   });
    return BM_OK;
}

static void vdsp_r2c_2d_f_par(FFTSetup setup, uint32_t lgy, uint32_t lgx,
                              uint32_t ny, uint32_t nx, const float *in,
                              float *fr, float *fi, float *ws_base,
                              size_t ws_stride)
{
    uint32_t nxh = nx / 2u + 1u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      float *tr = ws_base + tid * ws_stride;
      float *ti = tr + (nx > ny ? nx : ny);
      uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          vdsp_r2c_1d_f(setup, lgx, nx, in + (size_t)y * nx,
                        fr + (size_t)y * nxh, fi + (size_t)y * nxh, tr, ti);
      }
    });
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      float *cr = ws_base + tid * ws_stride;
      float *ci = cr + (nx > ny ? nx : ny);
      DSPSplitComplex sc = {cr, ci};
      uint32_t p0 = (uint32_t)((uint64_t)nxh * tid / SP_VS_GCD_PARTS);
      uint32_t p1 = (uint32_t)((uint64_t)nxh * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t p = p0; p < p1; p++) {
          for (uint32_t y = 0u; y < ny; y++) {
              cr[y] = fr[(size_t)y * nxh + p];
              ci[y] = fi[(size_t)y * nxh + p];
          }
          vDSP_fft_zip(setup, &sc, 1, lgy, kFFTDirection_Forward);
          for (uint32_t y = 0u; y < ny; y++) {
              fr[(size_t)y * nxh + p] = cr[y];
              fi[(size_t)y * nxh + p] = ci[y];
          }
      }
    });
}

static void vdsp_c2r_2d_f_par(FFTSetup setup, uint32_t lgy, uint32_t lgx,
                              uint32_t ny, uint32_t nx, const float *fr,
                              const float *fi, float *tmp_r, float *tmp_i,
                              float *out, float *ws_base, size_t ws_stride)
{
    uint32_t nxh = nx / 2u + 1u;
    float inv_ny = 1.0f / (float)ny;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      float *cr = ws_base + tid * ws_stride;
      float *ci = cr + (nx > ny ? nx : ny);
      DSPSplitComplex sc = {cr, ci};
      uint32_t p0 = (uint32_t)((uint64_t)nxh * tid / SP_VS_GCD_PARTS);
      uint32_t p1 = (uint32_t)((uint64_t)nxh * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t p = p0; p < p1; p++) {
          for (uint32_t y = 0u; y < ny; y++) {
              cr[y] = fr[(size_t)y * nxh + p];
              ci[y] = fi[(size_t)y * nxh + p];
          }
          vDSP_fft_zip(setup, &sc, 1, lgy, kFFTDirection_Inverse);
          vDSP_vsmul(cr, 1, &inv_ny, cr, 1, ny);
          vDSP_vsmul(ci, 1, &inv_ny, ci, 1, ny);
          for (uint32_t y = 0u; y < ny; y++) {
              tmp_r[(size_t)y * nxh + p] = cr[y];
              tmp_i[(size_t)y * nxh + p] = ci[y];
          }
      }
    });
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      float *tr = ws_base + tid * ws_stride;
      float *ti = tr + (nx > ny ? nx : ny);
      uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          vdsp_c2r_1d_f(setup, lgx, nx, tmp_r + (size_t)y * nxh,
                        tmp_i + (size_t)y * nxh, out + (size_t)y * nx, tr, ti);
      }
    });
}

static bm_status run_vdsp_ns2d(const sp_vs_state *st)
{
    uint32_t ny = st->ns_d.ny, nx = st->ns_d.nx, nxh = nx / 2u + 1u;
    size_t hw = (size_t)ny * nx, sp = (size_t)ny * nxh;
    uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
    const float *w_in = (const float *)st->in_buf[VS_BASE].contents;
    float *w_out = (float *)st->out_buf[VS_BASE].contents;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    const float *e1 = st->vdsp_tbl0, *e2 = st->vdsp_tbl1;

    float *cur = st->vdsp_2d_a;
    float *wr = cur; cur += sp;
    float *wi = cur; cur += sp;
    float *sr = cur; cur += sp;
    float *si = cur; cur += sp;
    float *ar = cur; cur += sp;
    float *ai = cur; cur += sp;
    float *nr = cur; cur += sp;
    float *ni = cur; cur += sp;
    float *tr = cur; cur += sp;
    float *ti = cur; cur += sp;
    float *tmp_r = cur; cur += sp;
    float *tmp_i = cur; cur += sp;
    float *pux = st->vdsp_2d_b;
    float *puy = pux + hw;
    float *pwx = puy + hw;
    float *pwy = pwx + hw;
    float *pnl = pwy + hw;

    float dkx = (float)(2.0 * M_PI / (double)st->ns_d.lx);
    float dky = (float)(2.0 * M_PI / (double)st->ns_d.ly);
    float dt = st->ns_d.dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    vdsp_r2c_2d_f_par(setup, lgy, lgx, ny, nx, w_in, wr, wi, ws_base, ws_stride);

    #define NS_EVAL_F(IN_R, IN_I)                                              \
        do {                                                                   \
            for (int ch_ = 0; ch_ < 4; ch_++) {                                \
                dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {            \
                  uint32_t q0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS); \
                  uint32_t q1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS); \
                  for (uint32_t q = q0; q < q1; q++) {                         \
                      int32_t qi = (q <= ny / 2u) ? (int32_t)q                 \
                                                  : (int32_t)q - (int32_t)ny;  \
                      float ky = (q == ny / 2u) ? 0.0f : (dky * (float)qi);    \
                      int yok = ((uint32_t)abs(qi) * 3u < ny);                 \
                      for (uint32_t p = 0u; p < nxh; p++) {                    \
                          size_t id = (size_t)q * nxh + p;                     \
                          if (!yok || p * 3u >= nx || (p == 0u && q == 0u)) {  \
                              tr[id] = 0.0f; ti[id] = 0.0f; continue;          \
                          }                                                    \
                          float kx = (p == nx / 2u) ? 0.0f : (dkx * (float)p); \
                          float rv = (IN_R)[id], iv = (IN_I)[id];              \
                          if (ch_ < 2) {                                       \
                              float invk = 1.0f / (kx * kx + ky * ky);         \
                              float pr = rv * invk, pi = iv * invk;            \
                              if (ch_ == 0) { tr[id] = -ky * pi; ti[id] = ky * pr; } \
                              else { tr[id] = kx * pi; ti[id] = -kx * pr; }    \
                          } else if (ch_ == 2) {                               \
                              tr[id] = -kx * iv; ti[id] = kx * rv;             \
                          } else {                                             \
                              tr[id] = -ky * iv; ti[id] = ky * rv;             \
                          }                                                    \
                      }                                                        \
                  }                                                            \
                });                                                            \
                float *dst_ = (ch_ == 0) ? pux : (ch_ == 1) ? puy              \
                              : (ch_ == 2) ? pwx : pwy;                        \
                vdsp_c2r_2d_f_par(setup, lgy, lgx, ny, nx, tr, ti, tmp_r,      \
                                  tmp_i, dst_, ws_base, ws_stride);            \
            }                                                                  \
            dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {                \
              size_t i0 = hw * tid / SP_VS_GCD_PARTS;                          \
              size_t i1 = hw * (tid + 1u) / SP_VS_GCD_PARTS;                   \
              vDSP_vmul(pux + i0, 1, pwx + i0, 1, pnl + i0, 1, i1 - i0);       \
              vDSP_vma(puy + i0, 1, pwy + i0, 1, pnl + i0, 1, pnl + i0, 1,     \
                       i1 - i0);                                               \
              vDSP_vneg(pnl + i0, 1, pnl + i0, 1, i1 - i0);                    \
            });                                                                \
            vdsp_r2c_2d_f_par(setup, lgy, lgx, ny, nx, pnl, nr, ni, ws_base,   \
                              ws_stride);                                      \
        } while (0)

    for (uint32_t s = 0u; s < st->ns_d.n_steps; s++) {
        NS_EVAL_F(wr, wi);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t q0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t q1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t q = q0; q < q1; q++) {
              int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
              int yok = ((uint32_t)abs(qi) * 3u < ny);
              for (uint32_t p = 0u; p < nxh; p++) {
                  size_t id = (size_t)q * nxh + p;
                  float dm = (yok && p * 3u < nx) ? dt : 0.0f;
                  float kr = nr[id] * dm, ki = ni[id] * dm;
                  ar[id] = e2[id] * (wr[id] + kr * (1.0f / 6.0f));
                  ai[id] = e2[id] * (wi[id] + ki * (1.0f / 6.0f));
                  sr[id] = e1[id] * (wr[id] + 0.5f * kr);
                  si[id] = e1[id] * (wi[id] + 0.5f * ki);
              }
          }
        });
        NS_EVAL_F(sr, si);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t q0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t q1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t q = q0; q < q1; q++) {
              int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
              int yok = ((uint32_t)abs(qi) * 3u < ny);
              for (uint32_t p = 0u; p < nxh; p++) {
                  size_t id = (size_t)q * nxh + p;
                  float dm = (yok && p * 3u < nx) ? dt : 0.0f;
                  float kr = nr[id] * dm, ki = ni[id] * dm;
                  ar[id] += e1[id] * (1.0f / 3.0f) * kr;
                  ai[id] += e1[id] * (1.0f / 3.0f) * ki;
                  sr[id] = e1[id] * wr[id] + 0.5f * kr;
                  si[id] = e1[id] * wi[id] + 0.5f * ki;
              }
          }
        });
        NS_EVAL_F(sr, si);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t q0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t q1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t q = q0; q < q1; q++) {
              int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
              int yok = ((uint32_t)abs(qi) * 3u < ny);
              for (uint32_t p = 0u; p < nxh; p++) {
                  size_t id = (size_t)q * nxh + p;
                  float dm = (yok && p * 3u < nx) ? dt : 0.0f;
                  float kr = nr[id] * dm, ki = ni[id] * dm;
                  ar[id] += e1[id] * (1.0f / 3.0f) * kr;
                  ai[id] += e1[id] * (1.0f / 3.0f) * ki;
                  sr[id] = e2[id] * wr[id] + e1[id] * kr;
                  si[id] = e2[id] * wi[id] + e1[id] * ki;
              }
          }
        });
        NS_EVAL_F(sr, si);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t q0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t q1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t q = q0; q < q1; q++) {
              int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
              int yok = ((uint32_t)abs(qi) * 3u < ny);
              for (uint32_t p = 0u; p < nxh; p++) {
                  size_t id = (size_t)q * nxh + p;
                  float dm = (yok && p * 3u < nx) ? dt : 0.0f;
                  wr[id] = ar[id] + nr[id] * dm * (1.0f / 6.0f);
                  wi[id] = ai[id] + ni[id] * dm * (1.0f / 6.0f);
              }
          }
        });
    }
    #undef NS_EVAL_F
    vdsp_c2r_2d_f_par(setup, lgy, lgx, ny, nx, wr, wi, tmp_r, tmp_i, w_out,
                      ws_base, ws_stride);
    return BM_OK;
}

static bm_status run_vdsp_nls2d(const sp_vs_state *st)
{
    uint32_t ny = st->nls_d.ny, nx = st->nls_d.nx;
    size_t hw = (size_t)ny * nx;
    uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
    const float *psi_in = (const float *)st->in_buf[VS_BASE].contents;
    const float *pot = st->pot_buf[VS_BASE] != nil
                           ? (const float *)st->pot_buf[VS_BASE].contents
                           : NULL;
    float *psi_out = (float *)st->out_buf[VS_BASE].contents;
    float *re = st->vdsp_2d_a, *im = re + hw;
    const float *kr = st->vdsp_tbl0, *ki = st->vdsp_tbl1;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    float dt = st->nls_d.dt, g = st->nls_d.g;
    float inv_hw = 1.0f / (float)hw;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // Unpack interleaved psi_in -> split (re, im)
    DSPSplitComplex dst_sc = {re, im};
    vDSP_ctoz((const DSPComplex *)psi_in, 2, &dst_sc, 1, hw);

    for (uint32_t s = 0u; s < st->nls_d.n_steps; s++) {
        float nl_dt = (s == 0u) ? (-0.5f * dt) : (-dt);
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          float *ph = ws_base + tid * ws_stride;
          float *sn = ph + nx, *cs = sn + nx;
          int cnt = (int)nx;
          uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              size_t base = (size_t)y * nx;
              for (uint32_t x = 0u; x < nx; x++) {
                  float r = re[base + x], imv = im[base + x];
                  float v = pot ? pot[base + x] : 0.0f;
                  ph[x] = nl_dt * (v + g * (r * r + imv * imv));
              }
              vvsincosf(sn, cs, ph, &cnt);
              for (uint32_t x = 0u; x < nx; x++) {
                  float r = re[base + x], imv = im[base + x];
                  re[base + x] = r * cs[x] - imv * sn[x];
                  im[base + x] = r * sn[x] + imv * cs[x];
              }
              DSPSplitComplex sc = {re + base, im + base};
              vDSP_fft_zip(setup, &sc, 1, lgx, kFFTDirection_Forward);
          }
        });
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          float *cr = ws_base + tid * ws_stride;
          float *ci = cr + ny;
          DSPSplitComplex sc = {cr, ci};
          uint32_t x0 = (uint32_t)((uint64_t)nx * tid / SP_VS_GCD_PARTS);
          uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t x = x0; x < x1; x++) {
              for (uint32_t y = 0u; y < ny; y++) {
                  cr[y] = re[(size_t)y * nx + x];
                  ci[y] = im[(size_t)y * nx + x];
              }
              vDSP_fft_zip(setup, &sc, 1, lgy, kFFTDirection_Forward);
              const float *krc = kr + (size_t)x * ny;
              const float *kic = ki + (size_t)x * ny;
              for (uint32_t y = 0u; y < ny; y++) {
                  float r = cr[y], iv = ci[y];
                  cr[y] = r * krc[y] - iv * kic[y];
                  ci[y] = r * kic[y] + iv * krc[y];
              }
              vDSP_fft_zip(setup, &sc, 1, lgy, kFFTDirection_Inverse);
              for (uint32_t y = 0u; y < ny; y++) {
                  re[(size_t)y * nx + x] = cr[y];
                  im[(size_t)y * nx + x] = ci[y];
              }
          }
        });
        dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
          uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
          uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
          for (uint32_t y = y0; y < y1; y++) {
              size_t base = (size_t)y * nx;
              DSPSplitComplex sc = {re + base, im + base};
              vDSP_fft_zip(setup, &sc, 1, lgx, kFFTDirection_Inverse);
              vDSP_vsmul(re + base, 1, &inv_hw, re + base, 1, nx);
              vDSP_vsmul(im + base, 1, &inv_hw, im + base, 1, nx);
          }
        });
    }
    float half_nl = -0.5f * dt;
    dispatch_apply(SP_VS_GCD_PARTS, dq, ^(size_t tid) {
      float *ph = ws_base + tid * ws_stride;
      float *sn = ph + nx, *cs = sn + nx;
      int cnt = (int)nx;
      uint32_t y0 = (uint32_t)((uint64_t)ny * tid / SP_VS_GCD_PARTS);
      uint32_t y1 = (uint32_t)((uint64_t)ny * (tid + 1u) / SP_VS_GCD_PARTS);
      for (uint32_t y = y0; y < y1; y++) {
          size_t base = (size_t)y * nx;
          for (uint32_t x = 0u; x < nx; x++) {
              float r = re[base + x], imv = im[base + x];
              float v = pot ? pot[base + x] : 0.0f;
              ph[x] = half_nl * (v + g * (r * r + imv * imv));
          }
          vvsincosf(sn, cs, ph, &cnt);
          for (uint32_t x = 0u; x < nx; x++) {
              float r = re[base + x], imv = im[base + x];
              psi_out[2u * (base + x)] = r * cs[x] - imv * sn[x];
              psi_out[2u * (base + x) + 1u] = r * sn[x] + imv * cs[x];
          }
      }
    });
    return BM_OK;
}

static bm_status run_vdsp_ks1d(const sp_vs_state *st)
{
    uint32_t B = st->ks_d.batch, n = st->ks_d.n, nh = n / 2u + 1u;
    uint32_t lg = (uint32_t)__builtin_ctz(n);
    const float *u_in = (const float *)st->in_buf[VS_BASE].contents;
    float *u_out = (float *)st->out_buf[VS_BASE].contents;
    const float *wt = st->vdsp_tbl0; // 8 floats per mode: E,E2,Q,f1,f2,f3,nhk,dl
    uint32_t parts = (B < SP_VS_GCD_PARTS) ? B : SP_VS_GCD_PARTS;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    uint32_t n_steps = st->ks_d.n_steps;

    dispatch_apply((size_t)parts,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     float *ws = ws_base + tid * ws_stride;
                     float *vr = ws; ws += nh;
                     float *vi = ws; ws += nh;
                     float *ar = ws; ws += nh;
                     float *ai = ws; ws += nh;
                     float *br = ws; ws += nh;
                     float *bi = ws; ws += nh;
                     float *cr = ws; ws += nh;
                     float *ci = ws; ws += nh;
                     float *n0r = ws; ws += nh;
                     float *n0i = ws; ws += nh;
                     float *nar = ws; ws += nh;
                     float *nai = ws; ws += nh;
                     float *nbr = ws; ws += nh;
                     float *nbi = ws; ws += nh;
                     float *phys = ws; ws += n;
                     float *tr = ws; ws += (n >> 1u);
                     float *ti = ws;
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     #define KS_NL_F(IR, II, OR, OI)                           \
                         do {                                                  \
                             vdsp_c2r_1d_f(setup, lg, n, (IR), (II), phys, tr, ti); \
                             vDSP_vsq(phys, 1, phys, 1, n);                    \
                             vdsp_r2c_1d_f(setup, lg, n, phys, (OR), (OI), tr, ti); \
                             for (uint32_t k_ = 0u; k_ < nh; k_++) {           \
                                 float f_ = wt[8u * k_ + 6u] * wt[8u * k_ + 7u]; \
                                 float rr_ = (OR)[k_], ii_ = (OI)[k_];         \
                                 (OR)[k_] = -f_ * ii_;                         \
                                 (OI)[k_] = f_ * rr_;                          \
                             }                                                 \
                         } while (0)
                     for (uint32_t b = b0; b < b1; b++) {
                         vdsp_r2c_1d_f(setup, lg, n, u_in + (size_t)b * n, vr,
                                       vi, tr, ti);
                         for (uint32_t s = 0u; s < n_steps; s++) {
                             KS_NL_F(vr, vi, n0r, n0i);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 float e2 = wt[8u * k + 1u], q = wt[8u * k + 2u];
                                 ar[k] = e2 * vr[k] + q * n0r[k];
                                 ai[k] = e2 * vi[k] + q * n0i[k];
                             }
                             KS_NL_F(ar, ai, nar, nai);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 float e2 = wt[8u * k + 1u], q = wt[8u * k + 2u];
                                 br[k] = e2 * vr[k] + q * nar[k];
                                 bi[k] = e2 * vi[k] + q * nai[k];
                             }
                             KS_NL_F(br, bi, nbr, nbi);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 float e2 = wt[8u * k + 1u], q = wt[8u * k + 2u];
                                 cr[k] = e2 * ar[k] + q * (2.0f * nbr[k] - n0r[k]);
                                 ci[k] = e2 * ai[k] + q * (2.0f * nbi[k] - n0i[k]);
                             }
                             KS_NL_F(cr, ci, br, bi);
                             for (uint32_t k = 0u; k < nh; k++) {
                                 float E = wt[8u * k + 0u], f1 = wt[8u * k + 3u];
                                 float f22 = 2.0f * wt[8u * k + 4u], f3 = wt[8u * k + 5u];
                                 vr[k] = E * vr[k] + f1 * n0r[k] +
                                         f22 * (nar[k] + nbr[k]) + f3 * br[k];
                                 vi[k] = E * vi[k] + f1 * n0i[k] +
                                         f22 * (nai[k] + nbi[k]) + f3 * bi[k];
                             }
                         }
                         vdsp_c2r_1d_f(setup, lg, n, vr, vi,
                                       u_out + (size_t)b * n, tr, ti);
                     }
                     #undef KS_NL_F
                   });
    return BM_OK;
}

static bm_status run_vdsp_cf_poisson2d(const sp_vs_state *st, int single_thread)
{
    uint32_t ny = st->pois_d.ny, nx = st->pois_d.nx, m = nx - 1u;
    uint32_t nyh = ny / 2u + 1u;
    uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    uint32_t lg2m = (uint32_t)__builtin_ctz(2u * m);
    const float *rhs = (const float *)st->in_buf[VS_BASE].contents;
    float *u_out = (float *)st->out_buf[VS_BASE].contents;
    size_t sp = (size_t)nyh * nx;
    float *fr = st->vdsp_2d_a, *fi = fr + sp;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->vdsp_ws;
    size_t ws_stride = st->vdsp_ws_stride;
    float dky = (float)(2.0 * M_PI / (double)st->pois_d.ly);
    float alpha = st->pois_d.alpha;
    float hx = 0.5f * st->pois_d.lx, hx2 = hx * hx;
    float sc_b = hx2 / (float)m;
    uint32_t parts = single_thread ? 1u : SP_VS_GCD_PARTS;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    void (^pass1)(size_t) = ^(size_t tid) {
      float *ws = ws_base + tid * ws_stride;
      float *col = ws;
      float *cr = col + ny;
      float *ci = cr + nyh;
      float *tr = ci + nyh;
      float *ti = tr + (ny >> 1u);
      uint32_t x0 = (uint32_t)((uint64_t)nx * tid / parts);
      uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / parts);
      for (uint32_t x = x0; x < x1; x++) {
          for (uint32_t y = 0u; y < ny; y++) col[y] = rhs[(size_t)y * nx + x];
          vdsp_r2c_1d_f(setup, lgy, ny, col, cr, ci, tr, ti);
          for (uint32_t q = 0u; q < nyh; q++) {
              fr[(size_t)q * nx + x] = cr[q];
              fi[(size_t)q * nx + x] = ci[q];
          }
      }
    };
    void (^pass2)(size_t) = ^(size_t tid) {
      float *ws = ws_base + tid * ws_stride;
      float *b = ws;
      float *a = b + nx;
      float *tr = a + nx;
      float *ti = tr + m;
      float *be = ti + m;
      float *ga = be + (m / 2u + 2u);
      uint32_t q0 = (uint32_t)((uint64_t)nyh * tid / parts);
      uint32_t q1 = (uint32_t)((uint64_t)nyh * (tid + 1u) / parts);
      float half = 0.5f;
      for (uint32_t q = q0; q < q1; q++) {
          float ky = dky * (float)q;
          float lam = (alpha + ky * ky) * hx2;
          for (int comp = 0; comp < 2; comp++) {
              float *row = (comp == 0 ? fr : fi) + (size_t)q * nx;
              if (comp == 1 && (q == 0u || q == ny / 2u)) {
                  memset(row, 0, nx * sizeof(float));
                  continue;
              }
              vdsp_dct1_raw_f(setup, lg2m, m, row, b, tr, ti);
              vDSP_vsmul(b, 1, &sc_b, b, 1, nx);
              b[0] *= 0.5f; b[m] *= 0.5f;
              cheb_tau_solve_f(b, a, m, lam, be, ga);
              a[0] *= 2.0f; a[m] *= 2.0f;
              vdsp_dct1_raw_f(setup, lg2m, m, a, row, tr, ti);
              vDSP_vsmul(row, 1, &half, row, 1, nx);
          }
      }
    };
    void (^pass3)(size_t) = ^(size_t tid) {
      float *ws = ws_base + tid * ws_stride;
      float *col = ws;
      float *cr = col + ny;
      float *ci = cr + nyh;
      float *tr = ci + nyh;
      float *ti = tr + (ny >> 1u);
      uint32_t x0 = (uint32_t)((uint64_t)nx * tid / parts);
      uint32_t x1 = (uint32_t)((uint64_t)nx * (tid + 1u) / parts);
      for (uint32_t x = x0; x < x1; x++) {
          for (uint32_t q = 0u; q < nyh; q++) {
              cr[q] = fr[(size_t)q * nx + x];
              ci[q] = fi[(size_t)q * nx + x];
          }
          vdsp_c2r_1d_f(setup, lgy, ny, cr, ci, col, tr, ti);
          for (uint32_t y = 0u; y < ny; y++) u_out[(size_t)y * nx + x] = col[y];
      }
    };
    if (parts == 1u) { pass1(0); pass2(0); pass3(0); }
    else {
        dispatch_apply(parts, dq, pass1);
        dispatch_apply(parts, dq, pass2);
        dispatch_apply(parts, dq, pass3);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Candidate Builders (L1/L0/exL1/exL0 + .ev, ZERO forLoop)
// ---------------------------------------------------------------------------

static void add_mpsg_cheb1d(sp_vs_state *st)
{
    uint32_t B = st->cheb_d.batch, nx = st->cheb_d.nx, m = nx - 1u;
    uint32_t mh = m / 2u;
    NSArray<NSNumber *> *sh_in = @[@(B), @(nx)];
    float inv_m = 1.0f / (float)m;
    float out_sc = 0.5f * (2.0f / st->cheb_d.lx);

    // Constant vectors for scaling & 2*k derivative weights
    float *sc_fwd = (float *)malloc(nx * sizeof(float));
    float *w_odd = (float *)malloc(mh * sizeof(float));
    float *w_even = (float *)malloc(mh * sizeof(float));
    float *half0 = (float *)malloc(mh * sizeof(float));
    float *end2 = (float *)malloc(nx * sizeof(float));
    if (!sc_fwd || !w_odd || !w_even || !half0 || !end2) {
        free(sc_fwd); free(w_odd); free(w_even); free(half0); free(end2);
        return;
    }
    for (uint32_t k = 0u; k <= m; k++) {
        sc_fwd[k] = (k == 0u || k == m) ? (0.5f * inv_m) : inv_m;
        end2[k] = (k == 0u || k == m) ? 2.0f : 1.0f;
    }
    for (uint32_t j = 0u; j < mh; j++) {
        w_odd[j] = 2.0f * (float)(2u * j + 1u);
        w_even[j] = 2.0f * (float)(2u * j + 2u);
        half0[j] = (j == 0u) ? 0.5f : 1.0f;
    }
    NSData *d_sc_fwd = [NSData dataWithBytes:sc_fwd length:nx * sizeof(float)];
    NSData *d_w_odd = [NSData dataWithBytes:w_odd length:mh * sizeof(float)];
    NSData *d_w_even = [NSData dataWithBytes:w_even length:mh * sizeof(float)];
    NSData *d_half0 = [NSData dataWithBytes:half0 length:mh * sizeof(float)];
    NSData *d_end2 = [NSData dataWithBytes:end2 length:nx * sizeof(float)];
    free(sc_fwd); free(w_odd); free(w_even); free(half0); free(end2);

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *x = [g placeholderWithShape:sh_in
                                       dataType:MPSDataTypeFloat32
                                           name:@"x"];
    // Even-extend [B, M+1] -> [B, 2M]: concat(x, reverse(x[:, 1:M]))
    MPSGraphTensor *mid = [g sliceTensor:x dimension:1 start:1 length:(NSInteger)(m - 1u) name:nil];
    MPSGraphTensor *rev = [g reverseTensor:mid axes:@[@1] name:nil];
    MPSGraphTensor *ext = [g concatTensors:@[x, rev] dimension:1 name:nil];
    MPSGraphFFTDescriptor *fd = [MPSGraphFFTDescriptor descriptor];
    fd.inverse = NO;
    fd.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *fft1 = [g realToHermiteanFFTWithTensor:ext axes:@[@1] descriptor:fd name:nil];
    MPSGraphTensor *c_raw = [g realPartOfTensor:fft1 name:nil];
    MPSGraphTensor *t_sc = [g constantWithData:d_sc_fwd shape:@[@1, @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c = [g multiplicationWithPrimaryTensor:c_raw secondaryTensor:t_sc name:nil];

    // Exact O(M) 3-term backward recurrence via reverse cumulativeSum:
    //   c_odd  = c[:, 1:M:2] -> c'[0, 2, ..., M-2]
    //   c_even = c[:, 2:M+1:2] -> c'[1, 3, ..., M-1]
    MPSGraphTensor *c_body = [g sliceTensor:c dimension:1 start:1 length:(NSInteger)m name:nil];
    MPSGraphTensor *c_pair = [g reshapeTensor:c_body withShape:@[@(B), @(mh), @2] name:nil];
    MPSGraphTensor *c_odd = [g reshapeTensor:[g sliceTensor:c_pair dimension:2 start:0 length:1 name:nil]
                                   withShape:@[@(B), @(mh)] name:nil];
    MPSGraphTensor *c_even = [g reshapeTensor:[g sliceTensor:c_pair dimension:2 start:1 length:1 name:nil]
                                    withShape:@[@(B), @(mh)] name:nil];
    MPSGraphTensor *t_wo = [g constantWithData:d_w_odd shape:@[@1, @(mh)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_we = [g constantWithData:d_w_even shape:@[@1, @(mh)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_h0 = [g constantWithData:d_half0 shape:@[@1, @(mh)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *de = [g cumulativeSumWithTensor:[g multiplicationWithPrimaryTensor:c_odd secondaryTensor:t_wo name:nil]
                                               axis:1 exclusive:NO reverse:YES name:nil];
    de = [g multiplicationWithPrimaryTensor:de secondaryTensor:t_h0 name:nil];
    MPSGraphTensor *do_ = [g cumulativeSumWithTensor:[g multiplicationWithPrimaryTensor:c_even secondaryTensor:t_we name:nil]
                                                axis:1 exclusive:NO reverse:YES name:nil];
    MPSGraphTensor *cp_pair = [g stackTensors:@[de, do_] axis:2 name:nil];
    MPSGraphTensor *cp_m = [g reshapeTensor:cp_pair withShape:@[@(B), @(m)] name:nil];
    MPSGraphTensor *zcol = [g constantWithScalar:0.0 shape:@[@(B), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cp = [g concatTensors:@[cp_m, zcol] dimension:1 name:nil];

    // Inverse DCT-I via even-extended 2M R2C FFT
    MPSGraphTensor *t_e2 = [g constantWithData:d_end2 shape:@[@1, @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cp2 = [g multiplicationWithPrimaryTensor:cp secondaryTensor:t_e2 name:nil];
    MPSGraphTensor *mid2 = [g sliceTensor:cp2 dimension:1 start:1 length:(NSInteger)(m - 1u) name:nil];
    MPSGraphTensor *rev2 = [g reverseTensor:mid2 axes:@[@1] name:nil];
    MPSGraphTensor *ext2 = [g concatTensors:@[cp2, rev2] dimension:1 name:nil];
    MPSGraphTensor *fft2 = [g realToHermiteanFFTWithTensor:ext2 axes:@[@1] descriptor:fd name:nil];
    MPSGraphTensor *out_raw = [g realPartOfTensor:fft2 name:nil];
    MPSGraphTensor *y = [g multiplicationWithPrimaryTensor:out_raw
                                           secondaryTensor:[g constantWithScalar:(double)out_sc dataType:MPSDataTypeFloat32]
                                                      name:nil];

    MPSGraphTensorData *td_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE]
                                                shape:sh_in
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE]
                                                shape:sh_in
                                             dataType:MPSDataTypeFloat32];
    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int execs[4] = {0, 0, 1, 1};
    NSString *names[4] = {@"mpsg.L1", @"mpsg.L0", @"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 4; i++) {
        BMVsSpStep *step = compile_sp_step(g, @{x : td_in}, @{y : td_out},
                                           opts[i], execs[i]);
        if (step == nil) continue;
        BMVsSpCand *cnd = [BMVsSpCand new];
        cnd.name = names[i];
        cnd.kind = SP_CAND_MPSG;
        cnd.useExec = execs[i];
        cnd.optLevel = opts[i];
        cnd.singleStep = step;
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_poisson2d(sp_vs_state *st)
{
    uint32_t B = st->pois_d.batch, ny = st->pois_d.ny, nx = st->pois_d.nx;
    uint32_t nxh = nx / 2u + 1u;
    NSArray<NSNumber *> *sh = @[@(B), @(ny), @(nx)];
    float *gv = (float *)malloc((size_t)ny * nxh * sizeof(float));
    if (!gv) return;
    double dkx = 2.0 * M_PI / (double)st->pois_d.lx;
    double dky = 2.0 * M_PI / (double)st->pois_d.ly;
    double alpha = (double)st->pois_d.alpha;
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        double ky = dky * (double)qi;
        for (uint32_t p = 0u; p < nxh; p++) {
            double kx = dkx * (double)p;
            double den = alpha + kx * kx + ky * ky;
            gv[(size_t)q * nxh + p] = (den == 0.0) ? 0.0f : (float)(1.0 / den);
        }
    }
    NSData *d_gv = [NSData dataWithBytes:gv length:(size_t)ny * nxh * sizeof(float)];
    free(gv);

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *x = [g placeholderWithShape:sh
                                       dataType:MPSDataTypeFloat32
                                           name:@"rhs"];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *F = [g realToHermiteanFFTWithTensor:x axes:@[@1, @2] descriptor:fd_f name:nil];
    MPSGraphTensor *tG = [g constantWithData:d_gv shape:@[@1, @(ny), @(nxh)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Fr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:F name:nil] secondaryTensor:tG name:nil];
    MPSGraphTensor *Fi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:F name:nil] secondaryTensor:tG name:nil];
    MPSGraphTensor *Fc = [g complexTensorWithRealTensor:Fr imaginaryTensor:Fi name:nil];
    MPSGraphTensor *y = [g HermiteanToRealFFTWithTensor:Fc axes:@[@1, @2] descriptor:fd_i name:nil];

    MPSGraphTensorData *td_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeFloat32];
    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int execs[4] = {0, 0, 1, 1};
    NSString *names[4] = {@"mpsg.L1", @"mpsg.L0", @"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 4; i++) {
        BMVsSpStep *step = compile_sp_step(g, @{x : td_in}, @{y : td_out},
                                           opts[i], execs[i]);
        if (step == nil) continue;
        BMVsSpCand *cnd = [BMVsSpCand new];
        cnd.name = names[i];
        cnd.kind = SP_CAND_MPSG;
        cnd.useExec = execs[i];
        cnd.optLevel = opts[i];
        cnd.singleStep = step;
        [st->cands addObject:cnd];
    }
}

static MPSGraphTensor *mpsg_cmul_i_scale(MPSGraph *g, MPSGraphTensor *z,
                                         MPSGraphTensor *scale_r)
{
    // (i * scale_r) * (a + i b) = (-scale_r * b) + i (scale_r * a)
    MPSGraphTensor *zr = [g realPartOfTensor:z name:nil];
    MPSGraphTensor *zi = [g imaginaryPartOfTensor:z name:nil];
    MPSGraphTensor *or_ = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:zi secondaryTensor:scale_r name:nil] name:nil];
    MPSGraphTensor *oi = [g multiplicationWithPrimaryTensor:zr secondaryTensor:scale_r name:nil];
    return [g complexTensorWithRealTensor:or_ imaginaryTensor:oi name:nil];
}

static MPSGraphTensor *mpsg_cmul_real(MPSGraph *g, MPSGraphTensor *z,
                                      MPSGraphTensor *r)
{
    MPSGraphTensor *zr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:z name:nil] secondaryTensor:r name:nil];
    MPSGraphTensor *zi = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:z name:nil] secondaryTensor:r name:nil];
    return [g complexTensorWithRealTensor:zr imaginaryTensor:zi name:nil];
}

static void add_mpsg_ns2d(sp_vs_state *st)
{
    uint32_t ny = st->ns_d.ny, nx = st->ns_d.nx, nxh = nx / 2u + 1u;
    size_t sp = (size_t)ny * nxh;
    id<MTLBuffer> ping = new_shared_buf(sp * 8u);
    id<MTLBuffer> pong = new_shared_buf(sp * 8u);
    if (ping == nil || pong == nil) return;

    float *f_ux = (float *)malloc(sp * sizeof(float));
    float *f_uy = (float *)malloc(sp * sizeof(float));
    float *f_wx = (float *)malloc(sp * sizeof(float));
    float *f_wy = (float *)malloc(sp * sizeof(float));
    float *f_e1 = (float *)malloc(sp * sizeof(float));
    float *f_e2 = (float *)malloc(sp * sizeof(float));
    float *f_dm = (float *)malloc(sp * sizeof(float));
    if (!f_ux || !f_uy || !f_wx || !f_wy || !f_e1 || !f_e2 || !f_dm) {
        free(f_ux); free(f_uy); free(f_wx); free(f_wy);
        free(f_e1); free(f_e2); free(f_dm);
        return;
    }
    double dkx = 2.0 * M_PI / (double)st->ns_d.lx;
    double dky = 2.0 * M_PI / (double)st->ns_d.ly;
    double dt = (double)st->ns_d.dt, nu = (double)st->ns_d.nu;
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        double ky_f = dky * (double)qi;
        double ky = (q == ny / 2u) ? 0.0 : ky_f;
        int yok = ((uint32_t)abs(qi) * 3u < ny);
        for (uint32_t p = 0u; p < nxh; p++) {
            size_t id = (size_t)q * nxh + p;
            double kx_f = dkx * (double)p;
            double kx = (p == nx / 2u) ? 0.0 : kx_f;
            double k2_f = kx_f * kx_f + ky_f * ky_f;
            f_e1[id] = (float)exp(-0.5 * nu * k2_f * dt);
            f_e2[id] = (float)exp(-nu * k2_f * dt);
            int ok = (yok && p * 3u < nx);
            f_dm[id] = ok ? (float)dt : 0.0f;
            if (ok && !(p == 0u && q == 0u)) {
                double k2 = kx * kx + ky * ky;
                f_ux[id] = (float)(ky / k2);
                f_uy[id] = (float)(-kx / k2);
                f_wx[id] = (float)kx;
                f_wy[id] = (float)ky;
            } else {
                f_ux[id] = 0.0f; f_uy[id] = 0.0f;
                f_wx[id] = 0.0f; f_wy[id] = 0.0f;
            }
        }
    }
    NSArray<NSNumber *> *sh_r = @[@(ny), @(nx)];
    NSArray<NSNumber *> *sh_c = @[@(ny), @(nxh)];
    NSData *d_ux = [NSData dataWithBytes:f_ux length:sp * sizeof(float)];
    NSData *d_uy = [NSData dataWithBytes:f_uy length:sp * sizeof(float)];
    NSData *d_wx = [NSData dataWithBytes:f_wx length:sp * sizeof(float)];
    NSData *d_wy = [NSData dataWithBytes:f_wy length:sp * sizeof(float)];
    NSData *d_e1 = [NSData dataWithBytes:f_e1 length:sp * sizeof(float)];
    NSData *d_e2 = [NSData dataWithBytes:f_e2 length:sp * sizeof(float)];
    NSData *d_dm = [NSData dataWithBytes:f_dm length:sp * sizeof(float)];
    free(f_ux); free(f_uy); free(f_wx); free(f_wy);
    free(f_e1); free(f_e2); free(f_dm);

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    // Pre graph: real -> half-complex
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_x = [g_pre placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"w0"];
    MPSGraphTensor *pre_y = [g_pre realToHermiteanFFTWithTensor:pre_x axes:@[@0, @1] descriptor:fd_f name:nil];

    // Step graph: 1 full 4-stage IFRK4 step in complex spectral space
    MPSGraph *g_st = [MPSGraph new];
    MPSGraphTensor *w_in = [g_st placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"w"];
    MPSGraphTensor *t_ux = [g_st constantWithData:d_ux shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_uy = [g_st constantWithData:d_uy shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_wx = [g_st constantWithData:d_wx shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_wy = [g_st constantWithData:d_wy shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_e1 = [g_st constantWithData:d_e1 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_e2 = [g_st constantWithData:d_e2 shape:sh_c dataType:MPSDataTypeFloat32];
    MPSGraphTensor *t_dm = [g_st constantWithData:d_dm shape:sh_c dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^eval_k)(MPSGraphTensor *) = ^(MPSGraphTensor *wc) {
      MPSGraphTensor *ux = [g_st HermiteanToRealFFTWithTensor:mpsg_cmul_i_scale(g_st, wc, t_ux) axes:@[@0, @1] descriptor:fd_i name:nil];
      MPSGraphTensor *uy = [g_st HermiteanToRealFFTWithTensor:mpsg_cmul_i_scale(g_st, wc, t_uy) axes:@[@0, @1] descriptor:fd_i name:nil];
      MPSGraphTensor *wx = [g_st HermiteanToRealFFTWithTensor:mpsg_cmul_i_scale(g_st, wc, t_wx) axes:@[@0, @1] descriptor:fd_i name:nil];
      MPSGraphTensor *wy = [g_st HermiteanToRealFFTWithTensor:mpsg_cmul_i_scale(g_st, wc, t_wy) axes:@[@0, @1] descriptor:fd_i name:nil];
      MPSGraphTensor *adv = [g_st negativeWithTensor:[g_st additionWithPrimaryTensor:[g_st multiplicationWithPrimaryTensor:ux secondaryTensor:wx name:nil]
                                                                     secondaryTensor:[g_st multiplicationWithPrimaryTensor:uy secondaryTensor:wy name:nil]
                                                                                name:nil] name:nil];
      MPSGraphTensor *nl = [g_st realToHermiteanFFTWithTensor:adv axes:@[@0, @1] descriptor:fd_f name:nil];
      return mpsg_cmul_real(g_st, nl, t_dm);
    };
    MPSGraphTensor *c_half = [g_st constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_sixth = [g_st constantWithScalar:(1.0 / 6.0) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_third = [g_st constantWithScalar:(1.0 / 3.0) dataType:MPSDataTypeFloat32];

    MPSGraphTensor *k1 = eval_k(w_in);
    MPSGraphTensor *s2 = mpsg_cmul_real(g_st, [g_st additionWithPrimaryTensor:w_in secondaryTensor:mpsg_cmul_real(g_st, k1, c_half) name:nil], t_e1);
    MPSGraphTensor *k2 = eval_k(s2);
    MPSGraphTensor *s3 = [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, w_in, t_e1) secondaryTensor:mpsg_cmul_real(g_st, k2, c_half) name:nil];
    MPSGraphTensor *k3 = eval_k(s3);
    MPSGraphTensor *s4 = [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, w_in, t_e2) secondaryTensor:mpsg_cmul_real(g_st, k3, t_e1) name:nil];
    MPSGraphTensor *k4 = eval_k(s4);
    MPSGraphTensor *t0 = mpsg_cmul_real(g_st, [g_st additionWithPrimaryTensor:w_in secondaryTensor:mpsg_cmul_real(g_st, k1, c_sixth) name:nil], t_e2);
    MPSGraphTensor *t1 = mpsg_cmul_real(g_st, mpsg_cmul_real(g_st, [g_st additionWithPrimaryTensor:k2 secondaryTensor:k3 name:nil], c_third), t_e1);
    MPSGraphTensor *w_out = [g_st additionWithPrimaryTensor:[g_st additionWithPrimaryTensor:t0 secondaryTensor:t1 name:nil]
                                            secondaryTensor:mpsg_cmul_real(g_st, k4, c_sixth) name:nil];

    // Post graph: half-complex -> real
    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *post_x = [g_post placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"wf"];
    MPSGraphTensor *post_y = [g_post HermiteanToRealFFTWithTensor:post_x axes:@[@0, @1] descriptor:fd_i name:nil];

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE] shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE] shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ping = [[MPSGraphTensorData alloc] initWithMTLBuffer:ping shape:sh_c dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_pong = [[MPSGraphTensorData alloc] initWithMTLBuffer:pong shape:sh_c dataType:MPSDataTypeComplexFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        BMVsSpStep *s_pre = compile_sp_step(g_pre, @{pre_x : td_in}, @{pre_y : td_ping}, opts[i], 1);
        BMVsSpStep *s_ev = compile_sp_step(g_st, @{w_in : td_ping}, @{w_out : td_pong}, opts[i], 1);
        BMVsSpStep *s_od = clone_step_with_io(s_ev, @{w_in : td_pong}, @{w_out : td_ping});
        BMVsSpStep *s_pe = compile_sp_step(g_post, @{post_x : td_ping}, @{post_y : td_out}, opts[i], 1);
        BMVsSpStep *s_po = clone_step_with_io(s_pe, @{post_x : td_pong}, @{post_y : td_out});
        if (!s_pre || !s_ev || !s_od || !s_pe || !s_po) continue;
        BMVsSpCand *cnd = [BMVsSpCand new];
        cnd.name = names[i];
        cnd.kind = SP_CAND_MPSG;
        cnd.useExec = 1;
        cnd.optLevel = opts[i];
        cnd.preStep = s_pre;
        cnd.iterEven = s_ev;
        cnd.iterOdd = s_od;
        cnd.postEven = s_pe;
        cnd.postOdd = s_po;
        cnd.nIterSteps = st->ns_d.n_steps;
        cnd.ownedBufs = @[ping, pong];
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_nls2d(sp_vs_state *st)
{
    uint32_t ny = st->nls_d.ny, nx = st->nls_d.nx;
    size_t hw = (size_t)ny * nx;
    id<MTLBuffer> ping = new_shared_buf(hw * 8u);
    id<MTLBuffer> pong = new_shared_buf(hw * 8u);
    if (ping == nil || pong == nil) return;

    float *kr = (float *)malloc(hw * sizeof(float));
    float *ki = (float *)malloc(hw * sizeof(float));
    if (!kr || !ki) { free(kr); free(ki); return; }
    double dkx = 2.0 * M_PI / (double)st->nls_d.lx;
    double dky = 2.0 * M_PI / (double)st->nls_d.ly;
    double dt = (double)st->nls_d.dt;
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
        double ky = dky * (double)qi;
        for (uint32_t p = 0u; p < nx; p++) {
            int32_t pi = (p <= nx / 2u) ? (int32_t)p : (int32_t)p - (int32_t)nx;
            double kx = dkx * (double)pi;
            double ph = -0.5 * (kx * kx + ky * ky) * dt;
            kr[(size_t)q * nx + p] = (float)cos(ph);
            ki[(size_t)q * nx + p] = (float)sin(ph);
        }
    }
    NSArray<NSNumber *> *sh = @[@(ny), @(nx)];
    NSData *d_kr = [NSData dataWithBytes:kr length:hw * sizeof(float)];
    NSData *d_ki = [NSData dataWithBytes:ki length:hw * sizeof(float)];
    free(kr); free(ki);

    NSData *d_pot = nil;
    if (st->pot_buf[VS_BASE] != nil) {
        d_pot = [NSData dataWithBytes:st->pot_buf[VS_BASE].contents
                               length:hw * sizeof(float)];
    }

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *(^apply_nl)(MPSGraph *, MPSGraphTensor *, double) =
        ^(MPSGraph *gg, MPSGraphTensor *psi, double nl_dt) {
          MPSGraphTensor *pr = [gg realPartOfTensor:psi name:nil];
          MPSGraphTensor *pi = [gg imaginaryPartOfTensor:psi name:nil];
          MPSGraphTensor *mag2 = [gg additionWithPrimaryTensor:[gg squareWithTensor:pr name:nil]
                                               secondaryTensor:[gg squareWithTensor:pi name:nil] name:nil];
          MPSGraphTensor *ene = [gg multiplicationWithPrimaryTensor:mag2
                                                    secondaryTensor:[gg constantWithScalar:(double)st->nls_d.g dataType:MPSDataTypeFloat32] name:nil];
          if (d_pot != nil) {
              MPSGraphTensor *vp = [gg constantWithData:d_pot shape:sh dataType:MPSDataTypeFloat32];
              ene = [gg additionWithPrimaryTensor:ene secondaryTensor:vp name:nil];
          }
          MPSGraphTensor *th = [gg multiplicationWithPrimaryTensor:ene
                                                   secondaryTensor:[gg constantWithScalar:nl_dt dataType:MPSDataTypeFloat32] name:nil];
          MPSGraphTensor *cs = [gg cosWithTensor:th name:nil];
          MPSGraphTensor *sn = [gg sinWithTensor:th name:nil];
          MPSGraphTensor *nr = [gg subtractionWithPrimaryTensor:[gg multiplicationWithPrimaryTensor:pr secondaryTensor:cs name:nil]
                                                secondaryTensor:[gg multiplicationWithPrimaryTensor:pi secondaryTensor:sn name:nil] name:nil];
          MPSGraphTensor *ni = [gg additionWithPrimaryTensor:[gg multiplicationWithPrimaryTensor:pr secondaryTensor:sn name:nil]
                                             secondaryTensor:[gg multiplicationWithPrimaryTensor:pi secondaryTensor:cs name:nil] name:nil];
          return [gg complexTensorWithRealTensor:nr imaginaryTensor:ni name:nil];
        };

    // Pre: half nonlinear step (psi_in -> ping)
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_x = [g_pre placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"p0"];
    MPSGraphTensor *pre_y = apply_nl(g_pre, pre_x, -0.5 * dt);

    // Interior step (used n_steps - 1 times): kinetic + full nonlinear
    MPSGraph *g_st = [MPSGraph new];
    MPSGraphTensor *st_x = [g_st placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"ps"];
    MPSGraphTensor *F = [g_st fastFourierTransformWithTensor:st_x axes:@[@0, @1] descriptor:fd_f name:nil];
    MPSGraphTensor *tK = [g_st complexTensorWithRealTensor:[g_st constantWithData:d_kr shape:sh dataType:MPSDataTypeFloat32]
                                           imaginaryTensor:[g_st constantWithData:d_ki shape:sh dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *Fk = [g_st multiplicationWithPrimaryTensor:F secondaryTensor:tK name:nil];
    MPSGraphTensor *kin = [g_st fastFourierTransformWithTensor:Fk axes:@[@0, @1] descriptor:fd_i name:nil];
    MPSGraphTensor *st_y = apply_nl(g_st, kin, -dt);

    // Final step: kinetic + half nonlinear (-> psi_out)
    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *po_x = [g_post placeholderWithShape:sh dataType:MPSDataTypeComplexFloat32 name:@"pf"];
    MPSGraphTensor *Fp = [g_post fastFourierTransformWithTensor:po_x axes:@[@0, @1] descriptor:fd_f name:nil];
    MPSGraphTensor *tKp = [g_post complexTensorWithRealTensor:[g_post constantWithData:d_kr shape:sh dataType:MPSDataTypeFloat32]
                                              imaginaryTensor:[g_post constantWithData:d_ki shape:sh dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *Fkp = [g_post multiplicationWithPrimaryTensor:Fp secondaryTensor:tKp name:nil];
    MPSGraphTensor *kinp = [g_post fastFourierTransformWithTensor:Fkp axes:@[@0, @1] descriptor:fd_i name:nil];
    MPSGraphTensor *po_y = apply_nl(g_post, kinp, -0.5 * dt);

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE] shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE] shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_ping = [[MPSGraphTensorData alloc] initWithMTLBuffer:ping shape:sh dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_pong = [[MPSGraphTensorData alloc] initWithMTLBuffer:pong shape:sh dataType:MPSDataTypeComplexFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        BMVsSpStep *s_pre = compile_sp_step(g_pre, @{pre_x : td_in}, @{pre_y : td_ping}, opts[i], 1);
        BMVsSpStep *s_ev = compile_sp_step(g_st, @{st_x : td_ping}, @{st_y : td_pong}, opts[i], 1);
        BMVsSpStep *s_od = clone_step_with_io(s_ev, @{st_x : td_pong}, @{st_y : td_ping});
        BMVsSpStep *s_pe = compile_sp_step(g_post, @{po_x : td_ping}, @{po_y : td_out}, opts[i], 1);
        BMVsSpStep *s_po = clone_step_with_io(s_pe, @{po_x : td_pong}, @{po_y : td_out});
        if (!s_pre || !s_ev || !s_od || !s_pe || !s_po) continue;
        BMVsSpCand *cnd = [BMVsSpCand new];
        cnd.name = names[i];
        cnd.kind = SP_CAND_MPSG;
        cnd.useExec = 1;
        cnd.optLevel = opts[i];
        cnd.preStep = s_pre;
        cnd.iterEven = s_ev;
        cnd.iterOdd = s_od;
        cnd.postEven = s_pe;
        cnd.postOdd = s_po;
        cnd.nIterSteps = (st->nls_d.n_steps > 0u) ? (st->nls_d.n_steps - 1u) : 0u;
        cnd.ownedBufs = @[ping, pong];
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_ks1d(sp_vs_state *st)
{
    uint32_t B = st->ks_d.batch, n = st->ks_d.n, nh = n / 2u + 1u;
    id<MTLBuffer> ping = new_shared_buf((size_t)B * nh * 8u);
    id<MTLBuffer> pong = new_shared_buf((size_t)B * nh * 8u);
    if (ping == nil || pong == nil) return;

    float *fE = (float *)malloc(nh * sizeof(float));
    float *fE2 = (float *)malloc(nh * sizeof(float));
    float *fQ = (float *)malloc(nh * sizeof(float));
    float *ff1 = (float *)malloc(nh * sizeof(float));
    float *ff22 = (float *)malloc(nh * sizeof(float));
    float *ff3 = (float *)malloc(nh * sizeof(float));
    float *fgn = (float *)malloc(nh * sizeof(float));
    if (!fE || !fE2 || !fQ || !ff1 || !ff22 || !ff3 || !fgn) {
        free(fE); free(fE2); free(fQ); free(ff1); free(ff22); free(ff3); free(fgn);
        return;
    }
    const float *wt = st->vdsp_tbl0;
    for (uint32_t k = 0u; k < nh; k++) {
        fE[k] = wt[8u * k + 0u];
        fE2[k] = wt[8u * k + 1u];
        fQ[k] = wt[8u * k + 2u];
        ff1[k] = wt[8u * k + 3u];
        ff22[k] = 2.0f * wt[8u * k + 4u];
        ff3[k] = wt[8u * k + 5u];
        fgn[k] = wt[8u * k + 6u] * wt[8u * k + 7u];
    }
    NSArray<NSNumber *> *sh_r = @[@(B), @(n)];
    NSArray<NSNumber *> *sh_c = @[@(B), @(nh)];
    NSArray<NSNumber *> *sh_w = @[@1, @(nh)];
    NSData *dE = [NSData dataWithBytes:fE length:nh * sizeof(float)];
    NSData *dE2 = [NSData dataWithBytes:fE2 length:nh * sizeof(float)];
    NSData *dQ = [NSData dataWithBytes:fQ length:nh * sizeof(float)];
    NSData *df1 = [NSData dataWithBytes:ff1 length:nh * sizeof(float)];
    NSData *df22 = [NSData dataWithBytes:ff22 length:nh * sizeof(float)];
    NSData *df3 = [NSData dataWithBytes:ff3 length:nh * sizeof(float)];
    NSData *dgn = [NSData dataWithBytes:fgn length:nh * sizeof(float)];
    free(fE); free(fE2); free(fQ); free(ff1); free(ff22); free(ff3); free(fgn);

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_x = [g_pre placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"u0"];
    MPSGraphTensor *pre_y = [g_pre realToHermiteanFFTWithTensor:pre_x axes:@[@1] descriptor:fd_f name:nil];

    MPSGraph *g_st = [MPSGraph new];
    MPSGraphTensor *v = [g_st placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"v"];
    MPSGraphTensor *tE = [g_st constantWithData:dE shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tE2 = [g_st constantWithData:dE2 shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tQ = [g_st constantWithData:dQ shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tf1 = [g_st constantWithData:df1 shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tf22 = [g_st constantWithData:df22 shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tf3 = [g_st constantWithData:df3 shape:sh_w dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tgn = [g_st constantWithData:dgn shape:sh_w dataType:MPSDataTypeFloat32];

    MPSGraphTensor *(^ks_nl)(MPSGraphTensor *) = ^(MPSGraphTensor *vc) {
      MPSGraphTensor *u = [g_st HermiteanToRealFFTWithTensor:vc axes:@[@1] descriptor:fd_i name:nil];
      MPSGraphTensor *u2 = [g_st squareWithTensor:u name:nil];
      MPSGraphTensor *U2 = [g_st realToHermiteanFFTWithTensor:u2 axes:@[@1] descriptor:fd_f name:nil];
      return mpsg_cmul_i_scale(g_st, U2, tgn);
    };
    MPSGraphTensor *c_two = [g_st constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *Nv = ks_nl(v);
    MPSGraphTensor *a = [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, v, tE2)
                                        secondaryTensor:mpsg_cmul_real(g_st, Nv, tQ) name:nil];
    MPSGraphTensor *Na = ks_nl(a);
    MPSGraphTensor *b = [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, v, tE2)
                                        secondaryTensor:mpsg_cmul_real(g_st, Na, tQ) name:nil];
    MPSGraphTensor *Nb = ks_nl(b);
    MPSGraphTensor *diff_nb = [g_st subtractionWithPrimaryTensor:mpsg_cmul_real(g_st, Nb, c_two)
                                                 secondaryTensor:Nv name:nil];
    MPSGraphTensor *c = [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, a, tE2)
                                        secondaryTensor:mpsg_cmul_real(g_st, diff_nb, tQ) name:nil];
    MPSGraphTensor *Nc = ks_nl(c);
    MPSGraphTensor *v_out = [g_st additionWithPrimaryTensor:
                                      [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, v, tE)
                                                      secondaryTensor:mpsg_cmul_real(g_st, Nv, tf1) name:nil]
                                            secondaryTensor:
                                      [g_st additionWithPrimaryTensor:mpsg_cmul_real(g_st, [g_st additionWithPrimaryTensor:Na secondaryTensor:Nb name:nil], tf22)
                                                      secondaryTensor:mpsg_cmul_real(g_st, Nc, tf3) name:nil]
                                                       name:nil];

    MPSGraph *g_post = [MPSGraph new];
    MPSGraphTensor *po_x = [g_post placeholderWithShape:sh_c dataType:MPSDataTypeComplexFloat32 name:@"vf"];
    MPSGraphTensor *po_y = [g_post HermiteanToRealFFTWithTensor:po_x axes:@[@1] descriptor:fd_i name:nil];

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE] shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE] shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ping = [[MPSGraphTensorData alloc] initWithMTLBuffer:ping shape:sh_c dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_pong = [[MPSGraphTensorData alloc] initWithMTLBuffer:pong shape:sh_c dataType:MPSDataTypeComplexFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        BMVsSpStep *s_pre = compile_sp_step(g_pre, @{pre_x : td_in}, @{pre_y : td_ping}, opts[i], 1);
        BMVsSpStep *s_ev = compile_sp_step(g_st, @{v : td_ping}, @{v_out : td_pong}, opts[i], 1);
        BMVsSpStep *s_od = clone_step_with_io(s_ev, @{v : td_pong}, @{v_out : td_ping});
        BMVsSpStep *s_pe = compile_sp_step(g_post, @{po_x : td_ping}, @{po_y : td_out}, opts[i], 1);
        BMVsSpStep *s_po = clone_step_with_io(s_pe, @{po_x : td_pong}, @{po_y : td_out});
        if (!s_pre || !s_ev || !s_od || !s_pe || !s_po) continue;
        BMVsSpCand *cnd = [BMVsSpCand new];
        cnd.name = names[i];
        cnd.kind = SP_CAND_MPSG;
        cnd.useExec = 1;
        cnd.optLevel = opts[i];
        cnd.preStep = s_pre;
        cnd.iterEven = s_ev;
        cnd.iterOdd = s_od;
        cnd.postEven = s_pe;
        cnd.postOdd = s_po;
        cnd.nIterSteps = st->ks_d.n_steps;
        cnd.ownedBufs = @[ping, pong];
        [st->cands addObject:cnd];
    }
}

// ---------------------------------------------------------------------------
// Candidate Execution & Timing Loop (info == NULL in ALL timed calls!)
// ---------------------------------------------------------------------------

static bm_status run_base_cand(const sp_vs_state *st, BMVsSpCand *cnd,
                               int use_event)
{
    if (cnd.kind == SP_CAND_VDSP10 || cnd.kind == SP_CAND_VDSP1T) {
        switch (st->which) {
        case SP_VS_CHEB1D_HETERO: return run_vdsp_cheb1d(st);
        case SP_VS_POISSON2D_HETERO: return run_vdsp_poisson2d(st);
        case SP_VS_NS2D_GPU: return run_vdsp_ns2d(st);
        case SP_VS_NLS2D_GPU: return run_vdsp_nls2d(st);
        case SP_VS_KS1D_HETERO: return run_vdsp_ks1d(st);
        case SP_VS_CHEB_POISSON2D_GPU:
            return run_vdsp_cf_poisson2d(st, cnd.kind == SP_CAND_VDSP1T);
        }
    }
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_sp_queue commandBuffer];
        if (raw == nil) return BM_ERR_METAL;
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (cnd.singleStep != nil) {
            encode_sp_step(mcb, cnd.singleStep);
        } else {
            encode_sp_step(mcb, cnd.preStep);
            for (uint32_t s = 0u; s < cnd.nIterSteps; s++) {
                encode_sp_step(mcb, (s & 1u) ? cnd.iterOdd : cnd.iterEven);
            }
            encode_sp_step(mcb,
                           (cnd.nIterSteps & 1u) ? cnd.postOdd : cnd.postEven);
        }
        return wait_cb_sp(mcb, use_event);
    }
}

static bm_status run_ours_once(const sp_vs_state *st)
{
    // info == NULL strictly enforced in ALL timed calls (zero extra sync!)
    switch (st->which) {
    case SP_VS_CHEB1D_HETERO:
        return bm_gpu_spectral_cheb_diff_f32(
            st->ctx, &st->cheb_d, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->out_buf[VS_OURS], NULL, NULL);
    case SP_VS_POISSON2D_HETERO:
    case SP_VS_CHEB_POISSON2D_GPU:
        return bm_gpu_spectral_poisson2d_f32(
            st->ctx, &st->pois_d, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->out_buf[VS_OURS], NULL, NULL);
    case SP_VS_NS2D_GPU:
        return bm_gpu_spectral_ns2d_f32(
            st->ctx, &st->ns_d, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->out_buf[VS_OURS], NULL, NULL, NULL, NULL);
    case SP_VS_NLS2D_GPU:
        return bm_gpu_spectral_nls2d_f32(
            st->ctx, &st->nls_d, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->pot_buf[VS_OURS],
            (__bridge void *)st->out_buf[VS_OURS], NULL, NULL);
    case SP_VS_KS1D_HETERO:
        return bm_gpu_spectral_ks1d_f32(
            st->ctx, &st->ks_d, (__bridge void *)st->in_buf[VS_OURS],
            (__bridge void *)st->out_buf[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status sp_vs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    const sp_vs_state *st = (const sp_vs_state *)ptr;
    BMVsSpCand *base = st->cands[(NSUInteger)st->base_idx];
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st)
                          : run_base_cand(st, base, base.useEvent);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static bm_status trial_cand(const sp_vs_state *st, BMVsSpCand *cnd,
                            int use_event, double *ns_out)
{
    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 16; w++) {
        bm_status s = run_base_cand(st, cnd, use_event);
        if (s != BM_OK) return s;
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= SP_VS_TRIAL_WARM_NS) break;
    }
    double samples[SP_VS_TRIAL_SAMPLES];
    for (int r = 0; r < SP_VS_TRIAL_SAMPLES; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_cand(st, cnd, use_event);
        if (s != BM_OK) return s;
        samples[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samples, SP_VS_TRIAL_SAMPLES);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// vs_spectral_prepare
// ---------------------------------------------------------------------------

bm_status vs_spectral_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    bm_status status = open_sp_metal(message, message_size);
    if (status != BM_OK) return status;

    sp_vs_state *st = (sp_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->corrupt = request->corrupt;
    st->calls = 1u;
    st->cands = [NSMutableArray new];

    for (int di = 0; di < request->dim_count; di++) {
        if (request->dims[di] == 0u ||
            request->dims[di] > (uint64_t)UINT32_MAX - 1u) {
            sp_vs_release(st);
            snprintf(message, message_size,
                     "%s: dimension %d (%llu) out of valid range",
                     request->name, di,
                     (unsigned long long)request->dims[di]);
            return BM_ERR_ARG;
        }
    }

    size_t in_bytes = 0u, out_bytes = 0u, pot_bytes = 0u, extra_bytes = 0u;
    bm_spectral_mode mode = BM_SPECTRAL_GPU;
    double ideal_bytes = 0.0, ideal_flops = 0.0;

    if (strcmp(request->name, "spectral.hetero.cheb_diff1d.f32") == 0) {
        if (request->dim_count != 2) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects BxM", request->name);
            return BM_ERR_ARG;
        }
        uint32_t B = (uint32_t)request->dims[0];
        uint32_t M = (uint32_t)request->dims[1];
        st->which = SP_VS_CHEB1D_HETERO;
        st->cheb_d = (bm_spectral_cheb_diff_desc){
            B, 1u, M + 1u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        if (bm_spectral_cheb_diff_desc_check(&st->cheb_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid cheb_diff1d dims %ux%u", B,
                     M);
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_HETERO;
        st->out_elems = (size_t)B * (M + 1u);
        st->tol = 2e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes;
        // 2x length-2M real DCT-I (~5*M*log2(M) each) + O(M) 3-term recurrence
        ideal_flops = (double)B * (10.0 * (double)M * log2((double)M) + 6.0 * (double)M);
    } else if (strcmp(request->name, "spectral.hetero.poisson2d.f32") == 0) {
        if (request->dim_count != 2 && request->dim_count != 3) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects BxN or BxNyxNx",
                     request->name);
            return BM_ERR_ARG;
        }
        uint32_t B = (uint32_t)request->dims[0];
        uint32_t ny = (uint32_t)request->dims[1];
        uint32_t nx =
            (request->dim_count == 3) ? (uint32_t)request->dims[2] : ny;
        st->which = SP_VS_POISSON2D_HETERO;
        st->pois_d = (bm_spectral_poisson2d_desc){
            B, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f,
            (float)(2.0 * M_PI), (float)(2.0 * M_PI), 0u};
        if (bm_spectral_poisson2d_desc_check(&st->pois_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid poisson2d dims");
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_HETERO;
        st->out_elems = (size_t)B * ny * nx;
        st->tol = 1e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes;
        ideal_flops = (double)B * (double)ny * (double)nx *
                      (5.0 * log2((double)ny * (double)nx) + 2.0);
    } else if (strcmp(request->name, "gpu.spectral.ns2d.f32") == 0) {
        if (request->dim_count != 2 && request->dim_count != 3) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects NxSteps or NyxNxxSteps",
                     request->name);
            return BM_ERR_ARG;
        }
        uint32_t ny = (uint32_t)request->dims[0];
        uint32_t nx =
            (request->dim_count == 3) ? (uint32_t)request->dims[1] : ny;
        uint32_t steps = (uint32_t)request->dims[request->dim_count - 1];
        st->which = SP_VS_NS2D_GPU;
        st->ns_d = (bm_spectral_ns2d_desc){1u, ny, nx, steps, 0.005f, 0.01f,
                                           (float)(2.0 * M_PI),
                                           (float)(2.0 * M_PI), 0u};
        if (bm_spectral_ns2d_desc_check(&st->ns_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid ns2d dims");
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_GPU;
        st->out_elems = (size_t)ny * nx;
        st->tol = 2e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes;
        // 1 initial R2C + 1 final C2R + steps * 4 stages * 5 real 2D FFTs
        double fft_f = 2.5 * (double)ny * (double)nx * log2((double)ny * (double)nx);
        ideal_flops = (2.0 + 20.0 * (double)steps) * fft_f;
    } else if (strcmp(request->name, "gpu.spectral.nls2d.f32") == 0) {
        if (request->dim_count != 2 && request->dim_count != 3) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects NxSteps or NyxNxxSteps",
                     request->name);
            return BM_ERR_ARG;
        }
        uint32_t ny = (uint32_t)request->dims[0];
        uint32_t nx =
            (request->dim_count == 3) ? (uint32_t)request->dims[1] : ny;
        uint32_t steps = (uint32_t)request->dims[request->dim_count - 1];
        st->which = SP_VS_NLS2D_GPU;
        st->nls_d = (bm_spectral_nls2d_desc){1u, ny, nx, steps, 0.01f, -1.0f,
                                             (float)(2.0 * M_PI),
                                             (float)(2.0 * M_PI), 0u};
        if (bm_spectral_nls2d_desc_check(&st->nls_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid nls2d dims");
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_GPU;
        st->out_elems = (size_t)ny * nx * 2u;
        st->tol = 2e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        pot_bytes = (size_t)ny * nx * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes + (double)pot_bytes;
        // 2 complex 2D FFTs per step + nonlinear phase rotations
        ideal_flops = (double)steps * (double)ny * (double)nx *
                      (10.0 * log2((double)ny * (double)nx) + 24.0);
    } else if (strcmp(request->name, "spectral.hetero.ks1d.f32") == 0) {
        if (request->dim_count != 3) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects BxNxSteps",
                     request->name);
            return BM_ERR_ARG;
        }
        uint32_t B = (uint32_t)request->dims[0];
        uint32_t n = (uint32_t)request->dims[1];
        uint32_t steps = (uint32_t)request->dims[2];
        st->which = SP_VS_KS1D_HETERO;
        st->ks_d = (bm_spectral_ks1d_desc){B, n, steps, 0.1f,
                                           (float)(32.0 * M_PI), 0u};
        if (bm_spectral_ks1d_desc_check(&st->ks_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid ks1d dims");
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_HETERO;
        st->out_elems = (size_t)B * n;
        st->tol = 5e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes;
        // 2 + 8*steps real 1D FFTs per batch item
        ideal_flops = (double)B * (2.0 + 8.0 * (double)steps) *
                      (2.5 * (double)n * log2((double)n));
    } else if (strcmp(request->name, "gpu.spectral.cheb_poisson2d.f32") == 0) {
        if (request->dim_count != 1 && request->dim_count != 2) {
            sp_vs_release(st);
            snprintf(message, message_size, "%s expects M or NyxMx",
                     request->name);
            return BM_ERR_ARG;
        }
        uint32_t ny = (uint32_t)request->dims[0];
        uint32_t mx =
            (request->dim_count == 2) ? (uint32_t)request->dims[1] : ny;
        st->which = SP_VS_CHEB_POISSON2D_GPU;
        st->pois_d = (bm_spectral_poisson2d_desc){
            1u, ny, mx + 1u, BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D, 1.0f, 2.0f,
            (float)(2.0 * M_PI), 0u};
        if (bm_spectral_poisson2d_desc_check(&st->pois_d) != BM_OK) {
            sp_vs_release(st);
            snprintf(message, message_size, "invalid cheb_poisson2d dims");
            return BM_ERR_ARG;
        }
        mode = BM_SPECTRAL_GPU;
        st->out_elems = (size_t)ny * (mx + 1u);
        st->tol = 2e-4;
        in_bytes = out_bytes = st->out_elems * sizeof(float);
        ideal_bytes = 2.0 * (double)in_bytes;
        ideal_flops = (double)ny * (double)mx *
                      (5.0 * log2((double)ny) + 10.0 * log2((double)mx) + 16.0);
    } else {
        sp_vs_release(st);
        snprintf(message, message_size, "unknown spectral case %s",
                 request->name);
        return BM_ERR_ARG;
    }

    // Account for peak working set (GPU buffers + pure-double ref + vDSP/MPSG)
    // and enforce <= 6 GiB total cap before allocating!
    size_t est_mem = 0u, tmp_m = 0u, ref_bytes = 0u, pot_tot = 0u;
    if (st->which == SP_VS_NS2D_GPU) {
        // 12*sp + 5*hw vDSP + 2*sp*8 MPSG + 13*sp*8 + 6*hw*8 double ref
        if (mul_sz_ovf(in_bytes, 36u, &extra_bytes)) {
            sp_vs_release(st);
            snprintf(message, message_size,
                     "%s: requested working set exceeds 6 GiB cap",
                     request->name);
            return BM_ERR_MEMORY;
        }
    } else if (st->which == SP_VS_NLS2D_GPU ||
               st->which == SP_VS_CHEB_POISSON2D_GPU) {
        if (mul_sz_ovf(in_bytes, 10u, &extra_bytes)) {
            sp_vs_release(st);
            snprintf(message, message_size,
                     "%s: requested working set exceeds 6 GiB cap",
                     request->name);
            return BM_ERR_MEMORY;
        }
    }
    if (mul_sz_ovf(in_bytes, 6u, &tmp_m) ||
        mul_sz_ovf(st->out_elems, sizeof(double), &ref_bytes) ||
        mul_sz_ovf(pot_bytes, 3u, &pot_tot) ||
        add_sz_ovf(tmp_m, ref_bytes, &est_mem) ||
        add_sz_ovf(est_mem, pot_tot, &est_mem) ||
        add_sz_ovf(est_mem, extra_bytes, &est_mem) ||
        est_mem > SP_VS_MAX_MEM_BYTES) {
        sp_vs_release(st);
        snprintf(message, message_size,
                 "%s: requested working set exceeds 6 GiB cap", request->name);
        return BM_ERR_MEMORY;
    }

    @autoreleasepool {
        // Allocate Metal shared buffers for both sides (check nil!)
        for (int s = 0; s < 2; s++) {
            st->in_buf[s] = new_shared_buf(in_bytes);
            st->out_buf[s] = new_shared_buf(out_bytes);
            if (pot_bytes > 0u) st->pot_buf[s] = new_shared_buf(pot_bytes);
            if (st->in_buf[s] == nil || st->out_buf[s] == nil ||
                (pot_bytes > 0u && st->pot_buf[s] == nil)) {
                sp_vs_release(st);
                snprintf(message, message_size,
                         "Metal buffer allocation failed");
                return BM_ERR_MEMORY;
            }
        }

        // Fill deterministic physically meaningful inputs
        float *in_ours = (float *)st->in_buf[VS_OURS].contents;
        if (st->which == SP_VS_CHEB1D_HETERO) {
            uint32_t B = st->cheb_d.batch, nx = st->cheb_d.nx, m = nx - 1u;
            double *xs = (double *)malloc(nx * sizeof(double));
            if (!xs) { sp_vs_release(st); return BM_ERR_MEMORY; }
            bm_spectral_cheb_nodes_f64(nx, -1.0, 1.0, xs);
            uint32_t km_base = (m >= 16u) ? (m / 4u) : (m / 2u);
            for (uint32_t b = 0u; b < B; b++) {
                double f1 = 1.0 + 0.03 * (double)(b % 37u);
                uint32_t km = km_base - (b % 7u);
                if (km < 2u) km = 2u;
                double ph = 0.13 * (double)(b % 29u);
                float *row = in_ours + (size_t)b * nx;
                for (uint32_t j = 0u; j < nx; j++) {
                    double th = M_PI * (double)j / (double)m;
                    row[j] = (float)(exp(-0.4 * xs[j] * xs[j]) *
                                         cos(f1 * xs[j] + ph) +
                                     0.25 * cos((double)km * th));
                }
            }
            free(xs);
        } else if (st->which == SP_VS_POISSON2D_HETERO) {
            uint32_t B = st->pois_d.batch, ny = st->pois_d.ny, nx = st->pois_d.nx;
            for (uint32_t b = 0u; b < B; b++) {
                double ph = 0.21 * (double)b;
                for (uint32_t y = 0u; y < ny; y++) {
                    double yy = 2.0 * M_PI * (double)y / (double)ny;
                    for (uint32_t x = 0u; x < nx; x++) {
                        double xx = 2.0 * M_PI * (double)x / (double)nx;
                        in_ours[((size_t)b * ny + y) * nx + x] =
                            (float)(sin(2.0 * xx + yy + ph) +
                                    0.5 * cos(3.0 * xx - 2.0 * yy) +
                                    0.25 * sin(5.0 * xx + 4.0 * yy));
                    }
                }
            }
        } else if (st->which == SP_VS_NS2D_GPU) {
            uint32_t ny = st->ns_d.ny, nx = st->ns_d.nx;
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = 2.0 * M_PI * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = 2.0 * M_PI * (double)x / (double)nx;
                    in_ours[(size_t)y * nx + x] =
                        (float)(1.2 * sin(2.0 * xx + yy) +
                                0.8 * cos(xx - 3.0 * yy) +
                                0.4 * sin(3.0 * xx + 2.0 * yy));
                }
            }
        } else if (st->which == SP_VS_NLS2D_GPU) {
            uint32_t ny = st->nls_d.ny, nx = st->nls_d.nx;
            float *pot = (float *)st->pot_buf[VS_OURS].contents;
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = 2.0 * M_PI * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = 2.0 * M_PI * (double)x / (double)nx;
                    size_t id = (size_t)y * nx + x;
                    pot[id] = (float)(0.3 * (cos(xx) + cos(yy)));
                    double env = 0.6 + 0.3 * cos(xx) * cos(yy);
                    double ph = sin(xx) - 0.5 * cos(yy);
                    in_ours[2u * id] = (float)(env * cos(ph));
                    in_ours[2u * id + 1u] = (float)(env * sin(ph));
                }
            }
            memcpy(st->pot_buf[VS_BASE].contents, pot, pot_bytes);
        } else if (st->which == SP_VS_KS1D_HETERO) {
            uint32_t B = st->ks_d.batch, n = st->ks_d.n;
            double lx = (double)st->ks_d.lx;
            for (uint32_t b = 0u; b < B; b++) {
                double ph = 0.17 * (double)(b % 31u);
                float *row = in_ours + (size_t)b * n;
                for (uint32_t j = 0u; j < n; j++) {
                    double x = lx * (double)j / (double)n;
                    row[j] = (float)(cos(x / 16.0 + ph) * (1.0 + sin(x / 16.0)));
                }
            }
        } else { // SP_VS_CHEB_POISSON2D_GPU
            uint32_t ny = st->pois_d.ny, nx = st->pois_d.nx;
            double *xs = (double *)malloc(nx * sizeof(double));
            if (!xs) { sp_vs_release(st); return BM_ERR_MEMORY; }
            bm_spectral_cheb_nodes_f64(nx, -1.0, 1.0, xs);
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = 2.0 * M_PI * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    in_ours[(size_t)y * nx + x] =
                        (float)((1.0 - xs[x] * xs[x]) *
                                (1.0 + 0.6 * cos(yy) + 0.3 * sin(2.0 * yy) +
                                 0.2 * cos(3.0 * yy)));
                }
            }
            free(xs);
        }
        memcpy(st->in_buf[VS_BASE].contents, in_ours, in_bytes);

        // Create our spectral context
        status = bm_gpu_spectral_create((__bridge void *)g_sp_dev,
                                        (__bridge void *)g_sp_queue, mode,
                                        &st->ctx, message, message_size);
        if (status != BM_OK) {
            sp_vs_release(st);
            return status;
        }

        // Pre-allocate zero-malloc vDSP setup + scratch + tables
        if (st->which == SP_VS_CHEB1D_HETERO) {
            uint32_t m = st->cheb_d.nx - 1u;
            st->vdsp_lg_max = (uint32_t)__builtin_ctz(2u * m);
            st->vdsp_ws_stride = (size_t)2u * st->cheb_d.nx + 2u * m + 16u;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
        } else if (st->which == SP_VS_POISSON2D_HETERO) {
            uint32_t ny = st->pois_d.ny, nx = st->pois_d.nx, nxh = nx / 2u + 1u;
            uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            size_t sp = (size_t)ny * nxh;
            st->vdsp_ws_stride = 2u * sp + 2u * ny + nx + 16u;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
            st->vdsp_tbl0 = (float *)malloc(sp * sizeof(float));
            if (st->vdsp_tbl0) {
                double dkx = 2.0 * M_PI / (double)st->pois_d.lx;
                double dky = 2.0 * M_PI / (double)st->pois_d.ly;
                double inv_ny = 1.0 / (double)ny;
                for (uint32_t p = 0u; p < nxh; p++) {
                    double kx = dkx * (double)p;
                    for (uint32_t q = 0u; q < ny; q++) {
                        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                        double ky = dky * (double)qi;
                        double den = (double)st->pois_d.alpha + kx * kx + ky * ky;
                        st->vdsp_tbl0[(size_t)p * ny + q] =
                            (den == 0.0) ? 0.0f : (float)(inv_ny / den);
                    }
                }
            }
        } else if (st->which == SP_VS_NS2D_GPU) {
            uint32_t ny = st->ns_d.ny, nx = st->ns_d.nx, nxh = nx / 2u + 1u;
            size_t hw = (size_t)ny * nx, sp = (size_t)ny * nxh;
            uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_ws_stride = 2u * (nx > ny ? nx : ny) + 16u;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
            st->vdsp_2d_a = (float *)malloc(12u * sp * sizeof(float));
            st->vdsp_2d_b = (float *)malloc(5u * hw * sizeof(float));
            st->vdsp_tbl0 = (float *)malloc(sp * sizeof(float));
            st->vdsp_tbl1 = (float *)malloc(sp * sizeof(float));
            if (st->vdsp_tbl0 && st->vdsp_tbl1) {
                double dkx = 2.0 * M_PI / (double)st->ns_d.lx;
                double dky = 2.0 * M_PI / (double)st->ns_d.ly;
                double nudt = (double)st->ns_d.nu * (double)st->ns_d.dt;
                for (uint32_t q = 0u; q < ny; q++) {
                    int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                    double ky = dky * (double)qi;
                    for (uint32_t p = 0u; p < nxh; p++) {
                        double kx = dkx * (double)p;
                        double k2 = kx * kx + ky * ky;
                        st->vdsp_tbl0[(size_t)q * nxh + p] = (float)exp(-0.5 * nudt * k2);
                        st->vdsp_tbl1[(size_t)q * nxh + p] = (float)exp(-nudt * k2);
                    }
                }
            }
        } else if (st->which == SP_VS_NLS2D_GPU) {
            uint32_t ny = st->nls_d.ny, nx = st->nls_d.nx;
            size_t hw = (size_t)ny * nx;
            uint32_t lgx = (uint32_t)__builtin_ctz(nx), lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_ws_stride = 3u * (nx > ny ? nx : ny) + 16u;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
            st->vdsp_2d_a = (float *)malloc(2u * hw * sizeof(float));
            st->vdsp_tbl0 = (float *)malloc(hw * sizeof(float));
            st->vdsp_tbl1 = (float *)malloc(hw * sizeof(float));
            if (st->vdsp_tbl0 && st->vdsp_tbl1) {
                double dkx = 2.0 * M_PI / (double)st->nls_d.lx;
                double dky = 2.0 * M_PI / (double)st->nls_d.ly;
                double dt = (double)st->nls_d.dt;
                for (uint32_t p = 0u; p < nx; p++) {
                    int32_t pi = (p <= nx / 2u) ? (int32_t)p : (int32_t)p - (int32_t)nx;
                    double kx = dkx * (double)pi;
                    for (uint32_t q = 0u; q < ny; q++) {
                        int32_t qi = (q <= ny / 2u) ? (int32_t)q : (int32_t)q - (int32_t)ny;
                        double ky = dky * (double)qi;
                        double ph = -0.5 * (kx * kx + ky * ky) * dt;
                        st->vdsp_tbl0[(size_t)p * ny + q] = (float)cos(ph);
                        st->vdsp_tbl1[(size_t)p * ny + q] = (float)sin(ph);
                    }
                }
            }
        } else if (st->which == SP_VS_KS1D_HETERO) {
            uint32_t n = st->ks_d.n, nh = n / 2u + 1u;
            st->vdsp_lg_max = (uint32_t)__builtin_ctz(n);
            st->vdsp_ws_stride = 14u * nh + 2u * n + 16u;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
            st->vdsp_tbl0 = (float *)malloc(8u * nh * sizeof(float));
            ks_w_d *wd = (ks_w_d *)malloc(nh * sizeof(ks_w_d));
            if (st->vdsp_tbl0 && wd) {
                compute_ks_weights_d(n, (double)st->ks_d.dt, (double)st->ks_d.lx, wd);
                for (uint32_t k = 0u; k < nh; k++) {
                    st->vdsp_tbl0[8u * k + 0u] = (float)wd[k].E;
                    st->vdsp_tbl0[8u * k + 1u] = (float)wd[k].E2;
                    st->vdsp_tbl0[8u * k + 2u] = (float)wd[k].Q;
                    st->vdsp_tbl0[8u * k + 3u] = (float)wd[k].f1;
                    st->vdsp_tbl0[8u * k + 4u] = (float)wd[k].f2;
                    st->vdsp_tbl0[8u * k + 5u] = (float)wd[k].f3;
                    st->vdsp_tbl0[8u * k + 6u] = (float)wd[k].neg_half_k;
                    st->vdsp_tbl0[8u * k + 7u] = (float)wd[k].dealias;
                }
            } else {
                free(st->vdsp_tbl0);
                st->vdsp_tbl0 = NULL;
            }
            free(wd);
        } else { // SP_VS_CHEB_POISSON2D_GPU
            uint32_t ny = st->pois_d.ny, nx = st->pois_d.nx, m = nx - 1u;
            uint32_t nyh = ny / 2u + 1u;
            uint32_t lgy = (uint32_t)__builtin_ctz(ny);
            uint32_t lg2m = (uint32_t)__builtin_ctz(2u * m);
            st->vdsp_lg_max = lgy > lg2m ? lgy : lg2m;
            size_t s1 = ny + 2u * nyh + ny + 16u;
            size_t s2 = 2u * nx + 2u * m + m + 16u;
            st->vdsp_ws_stride = (s1 > s2) ? s1 : s2;
            st->vdsp_ws = (float *)malloc(SP_VS_GCD_PARTS * st->vdsp_ws_stride * sizeof(float));
            st->vdsp_2d_a = (float *)malloc(2u * (size_t)nyh * nx * sizeof(float));
        }
        st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg_max, kFFTRadix2);
        if (st->vdsp_setup == NULL || st->vdsp_ws == NULL ||
            ((st->which == SP_VS_POISSON2D_HETERO || st->which == SP_VS_KS1D_HETERO) &&
             st->vdsp_tbl0 == NULL) ||
            ((st->which == SP_VS_NS2D_GPU || st->which == SP_VS_NLS2D_GPU) &&
             (st->vdsp_tbl0 == NULL || st->vdsp_tbl1 == NULL || st->vdsp_2d_a == NULL)) ||
            (st->which == SP_VS_NS2D_GPU && st->vdsp_2d_b == NULL) ||
            (st->which == SP_VS_CHEB_POISSON2D_GPU && st->vdsp_2d_a == NULL)) {
            sp_vs_release(st);
            snprintf(message, message_size, "vDSP baseline allocation failed");
            return BM_ERR_MEMORY;
        }

        // Register vDSP + MPSGraph candidates
        {
            BMVsSpCand *v10 = [BMVsSpCand new];
            v10.name = @"vDSP10";
            v10.kind = SP_CAND_VDSP10;
            [st->cands addObject:v10];
            if (st->which == SP_VS_CHEB_POISSON2D_GPU) {
                BMVsSpCand *v1 = [BMVsSpCand new];
                v1.name = @"vDSP1T";
                v1.kind = SP_CAND_VDSP1T;
                [st->cands addObject:v1];
            }
        }
        switch (st->which) {
        case SP_VS_CHEB1D_HETERO: add_mpsg_cheb1d(st); break;
        case SP_VS_POISSON2D_HETERO: add_mpsg_poisson2d(st); break;
        case SP_VS_NS2D_GPU: add_mpsg_ns2d(st); break;
        case SP_VS_NLS2D_GPU: add_mpsg_nls2d(st); break;
        case SP_VS_KS1D_HETERO: add_mpsg_ks1d(st); break;
        case SP_VS_CHEB_POISSON2D_GPU: break;
        }

        // Compute independent pure-double reference ONCE before timing
        double *ref = NULL;
        switch (st->which) {
        case SP_VS_CHEB1D_HETERO:
            ref = compute_ref_cheb1d_d(&st->cheb_d, in_ours); break;
        case SP_VS_POISSON2D_HETERO:
            ref = compute_ref_poisson2d_d(&st->pois_d, in_ours); break;
        case SP_VS_NS2D_GPU:
            ref = compute_ref_ns2d_d(&st->ns_d, in_ours); break;
        case SP_VS_NLS2D_GPU:
            ref = compute_ref_nls2d_d(
                &st->nls_d, in_ours,
                (const float *)st->pot_buf[VS_OURS].contents);
            break;
        case SP_VS_KS1D_HETERO:
            ref = compute_ref_ks1d_d(&st->ks_d, in_ours); break;
        case SP_VS_CHEB_POISSON2D_GPU:
            ref = compute_ref_cf_poisson2d_d(&st->pois_d, in_ours); break;
        }
        if (ref == NULL) {
            sp_vs_release(st);
            snprintf(message, message_size, "pure-double reference OOM");
            return BM_ERR_MEMORY;
        }

        // Run & verify OURS (100% of elements vs pure-double ref)
        memset(st->out_buf[VS_OURS].contents, 0, out_bytes);
        status = run_ours_once(st);
        if (status != BM_OK) {
            free(ref);
            sp_vs_release(st);
            snprintf(message, message_size, "%s: ours failed (%s)",
                     request->name, bm_status_str(status));
            return status;
        }
        if (st->corrupt == VS_OURS) {
            ((float *)st->out_buf[VS_OURS].contents)[0] = NAN;
        }
        pair->check_pass[VS_OURS] = check_f32_vs_f64_100pct(
            (const float *)st->out_buf[VS_OURS].contents, ref, st->out_elems,
            st->tol, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Verify & trial ALL Apple base candidates (output verified BEFORE trial!)
        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsSpCand *cnd = st->cands[ci];
            memset(st->out_buf[VS_BASE].contents, 0, out_bytes);
            bm_status rs = run_base_cand(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) {
                cpass = check_f32_vs_f64_100pct(
                    (const float *)st->out_buf[VS_BASE].contents, ref,
                    st->out_elems, st->tol, ctxt, sizeof ctxt);
            }
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                bm_status ts = trial_cand(st, cnd, 0, &ns);
                if (ts != BM_OK) ns = INFINITY;
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                int nw = snprintf(pair->trials + used,
                                  sizeof pair->trials - used,
                                  "%s%s=%.4g", ci == 0u ? "" : " ",
                                  cnd.name.UTF8String, ns);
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
            if (cnd.kind == SP_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }

        if (best_ci < 0) {
            free(ref);
            sp_vs_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline passed verification (%s)",
                     request->name, pair->trials);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsSpCand *gc = st->cands[(NSUInteger)best_gpu_ci];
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
        BMVsSpCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        // Final verification of winning base candidate (with --corrupt base!)
        memset(st->out_buf[VS_BASE].contents, 0, out_bytes);
        status = run_base_cand(st, win, win.useEvent);
        if (status != BM_OK) {
            free(ref);
            sp_vs_release(st);
            snprintf(message, message_size, "%s: winning base failed",
                     request->name);
            return status;
        }
        if (st->corrupt == VS_BASE) {
            ((float *)st->out_buf[VS_BASE].contents)[0] = NAN;
        }
        pair->check_pass[VS_BASE] = check_f32_vs_f64_100pct(
            (const float *)st->out_buf[VS_BASE].contents, ref, st->out_elems,
            st->tol, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Warm up HETERO adaptive split calibration ONCE outside timed blocks
        if (mode == BM_SPECTRAL_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 3; w++) {
                (void)run_ours_once(st);
            }
        }

        free(ref);
        pair->state = st;
        pair->sample = sp_vs_sample;
        pair->release = sp_vs_release;
        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
