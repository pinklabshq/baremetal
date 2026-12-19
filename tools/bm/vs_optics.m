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

#include <baremetal/optics.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define OPT_VS_TRIAL_SAMPLES 5
#define OPT_VS_TRIAL_WARM_NS 8000000ull
#define OPT_VS_SPIN_TIMEOUT_NS 60000000000ull
#define OPT_VS_GCD_PARTS 10u
#define OPT_VS_MAX_MEM_BYTES ((size_t)6u << 30)
#define OPT_VS_AMP_FLOOR 1e-30f

typedef enum opt_vs_case {
    OPT_VS_PROP_HETERO = 0,
    OPT_VS_PR_GPU = 1,
    OPT_VS_EPIE_GPU = 2,
    OPT_VS_RT_HETERO = 3,
    OPT_VS_ZERN_HETERO = 4,
    OPT_VS_PROP_GPU = 5,
} opt_vs_case;

typedef enum opt_cand_kind {
    OPT_CAND_CPU10 = 0,
    OPT_CAND_CPU1T = 1,
    OPT_CAND_MPSG = 2,
} opt_cand_kind;

static id<MTLDevice> g_opt_dev;
static id<MTLCommandQueue> g_opt_queue;
static id<MTLSharedEvent> g_opt_ev;
static uint64_t g_opt_sig;

static bm_status open_opt_metal(char *message, size_t message_size)
{
    if (g_opt_dev != nil) return BM_OK;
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
    g_opt_dev = dev;
    g_opt_queue = q;
    g_opt_ev = ev;
    return BM_OK;
}

static inline int is_pow2_u32(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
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

static id<MTLBuffer> new_opt_shared(size_t bytes)
{
    return [g_opt_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_opt(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_opt_sig;
        [cb encodeSignalEvent:g_opt_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_opt_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > OPT_VS_SPIN_TIMEOUT_NS) {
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

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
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

@interface BMVsOpticsStep : NSObject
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

@implementation BMVsOpticsStep
@end

@interface BMVsOpticsCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) opt_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
@property(nonatomic) MPSGraphOptimization optLevel;
@property(nonatomic, strong) BMVsOpticsStep *singleStep;
@property(nonatomic, strong) BMVsOpticsStep *preStep;
@property(nonatomic, strong) BMVsOpticsStep *iterEven;
@property(nonatomic, strong) BMVsOpticsStep *iterOdd;
@property(nonatomic, strong) BMVsOpticsStep *postEven;
@property(nonatomic, strong) BMVsOpticsStep *postOdd;
@property(nonatomic) uint32_t nIterSteps;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *ownedBufs;
@end

@implementation BMVsOpticsCand
@end

static BMVsOpticsStep *compile_opt_step(
    MPSGraph *g, NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsOpticsStep *s = [BMVsOpticsStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_opt_dev];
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

static BMVsOpticsStep *clone_opt_step(
    BMVsOpticsStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BMVsOpticsStep *s = [BMVsOpticsStep new];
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

static void encode_opt_step(MPSCommandBuffer *mcb, BMVsOpticsStep *s)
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

typedef struct opt_vs_state {
    opt_vs_case which;
    bm_gpu_optics *ctx;
    bm_optics_propagate_desc prop_d;
    bm_optics_phase_retrieve_desc pr_d;
    bm_optics_epie_desc epie_d;
    bm_optics_raytrace_desc rt_d;
    bm_optics_zernike_desc zern_d;

    // Separate buffers for VS_BASE and VS_OURS (disjoint memory)
    id<MTLBuffer> in0[2];  // u_in / u_init / diff_int / rays_in / coeffs_in
    id<MTLBuffer> in1[2];  // target_amp / pos_xy / surfaces
    id<MTLBuffer> in2[2];  // obj_con / obj_init
    id<MTLBuffer> in3[2];  // probe_init
    id<MTLBuffer> out0[2]; // u_out / obj_out / rays_out / psf_out
    id<MTLBuffer> out1[2]; // probe_out / status_out / mtf_out

    // Zero-malloc Accelerate vDSP / cblas / GCD scratch
    FFTSetup vdsp_setup;
    uint32_t vdsp_lg_max;
    float *cpu_ws;
    size_t cpu_ws_stride;
    float *tbl0; // ASM H_re / Zernike Z_mat [J x HW] / ePIE scratch
    float *tbl1; // ASM H_im / Zernike pupil mask
    float *aux0; // ePIE/Zernike shared host work buffers
    float *aux1;

    NSMutableArray<BMVsOpticsCand *> *cands;
    int base_idx;
    int corrupt;
    uint32_t calls;
    double tol;
} opt_vs_state;

// ---------------------------------------------------------------------------
// Independent Pure-Double References (100% Elementwise Verification)
// ---------------------------------------------------------------------------

static void compute_asm_h_d(const bm_optics_propagate_desc *d, double *hr,
                            double *hi)
{
    const uint32_t ny = d->ny, nx = d->nx;
    const double lam = (double)d->lambda;
    const double z = (double)d->z;
    const double dfx = 1.0 / ((double)nx * (double)d->dx);
    const double dfy = 1.0 / ((double)ny * (double)d->dy);
    const double inv_lam2 = 1.0 / (lam * lam);
    const int use_bl = (d->flags & BM_OPTICS_PROP_NO_BANDLIMIT) == 0u;
    const double fx_lim2 =
        use_bl ? (inv_lam2 / (1.0 + 4.0 * dfx * dfx * z * z)) : inv_lam2;
    const double fy_lim2 =
        use_bl ? (inv_lam2 / (1.0 + 4.0 * dfy * dfy * z * z)) : inv_lam2;
    double cyc0 = z / lam;
    cyc0 -= rint(cyc0);
    const double phi0 = 2.0 * M_PI * cyc0;
    for (uint32_t q = 0u; q < ny; q++) {
        int32_t qs = (q < ny / 2u) ? (int32_t)q : ((int32_t)q - (int32_t)ny);
        double fy = (double)qs * dfy;
        double fy2 = fy * fy;
        for (uint32_t p = 0u; p < nx; p++) {
            int32_t ps =
                (p < nx / 2u) ? (int32_t)p : ((int32_t)p - (int32_t)nx);
            double fx = (double)ps * dfx;
            double fx2 = fx * fx;
            double f2 = fx2 + fy2;
            size_t idx = (size_t)q * nx + p;
            if (fx2 > fx_lim2 || fy2 > fy_lim2 || f2 > inv_lam2) {
                hr[idx] = 0.0;
                hi[idx] = 0.0;
            } else {
                double u = lam * lam * f2;
                double s = sqrt(u < 1.0 ? (1.0 - u) : 0.0);
                double cyc = -lam * z * (f2 / (1.0 + s));
                cyc -= rint(cyc);
                double ang = phi0 + 2.0 * M_PI * cyc;
                hr[idx] = cos(ang);
                hi[idx] = sin(ang);
            }
        }
    }
}

static double *compute_ref_prop_d(const bm_optics_propagate_desc *d,
                                  const float *u_in)
{
    const uint32_t B = d->batch, ny = d->ny, nx = d->nx;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    double *hr = (double *)malloc(hw * sizeof(double));
    double *hi = (double *)malloc(hw * sizeof(double));
    double *ref = (double *)malloc((size_t)B * hw * 2u * sizeof(double));
    if (!setup || !hr || !hi || !ref) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(hr);
        free(hi);
        free(ref);
        return NULL;
    }
    compute_asm_h_d(d, hr, hi);
    const double inv_hw = 1.0 / (double)hw;
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = B < OPT_VS_GCD_PARTS ? B : OPT_VS_GCD_PARTS;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     double *re = (double *)malloc(hw * sizeof(double));
                     double *im = (double *)malloc(hw * sizeof(double));
                     if (!re || !im) {
                         atomic_store(oom_p, 1);
                         free(re);
                         free(im);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     DSPDoubleSplitComplex sc = {re, im};
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *src = u_in + (size_t)b * hw * 2u;
                         double *dst = ref + (size_t)b * hw * 2u;
                         for (size_t i = 0u; i < hw; i++) {
                             re[i] = (double)src[2u * i];
                             im[i] = (double)src[2u * i + 1u];
                         }
                         vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                         kFFTDirection_Forward);
                         for (size_t i = 0u; i < hw; i++) {
                             double vr = re[i], vi = im[i];
                             re[i] = vr * hr[i] - vi * hi[i];
                             im[i] = vr * hi[i] + vi * hr[i];
                         }
                         vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                         kFFTDirection_Inverse);
                         for (size_t i = 0u; i < hw; i++) {
                             dst[2u * i] = re[i] * inv_hw;
                             dst[2u * i + 1u] = im[i] * inv_hw;
                         }
                     }
                     free(re);
                     free(im);
                   });
    vDSP_destroy_fftsetupD(setup);
    free(hr);
    free(hi);
    if (atomic_load(&oom)) {
        free(ref);
        return NULL;
    }
    return ref;
}

static double *compute_ref_pr_d(const bm_optics_phase_retrieve_desc *d,
                                const float *u_init, const float *t_amp,
                                const float *o_con)
{
    const uint32_t B = d->batch, ny = d->ny, nx = d->nx;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    double *ref = (double *)malloc((size_t)B * hw * 2u * sizeof(double));
    if (!setup || !ref) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ref);
        return NULL;
    }
    const double inv_s = 1.0 / sqrt((double)hw);
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = B < OPT_VS_GCD_PARTS ? B : OPT_VS_GCD_PARTS;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     double *re = (double *)malloc(hw * sizeof(double));
                     double *im = (double *)malloc(hw * sizeof(double));
                     if (!re || !im) {
                         atomic_store(oom_p, 1);
                         free(re);
                         free(im);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     DSPDoubleSplitComplex sc = {re, im};
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *ui = u_init + (size_t)b * hw * 2u;
                         const float *ta = t_amp + (size_t)b * hw;
                         const float *oc = o_con + (size_t)b * hw;
                         double *dst = ref + (size_t)b * hw * 2u;
                         for (size_t i = 0u; i < hw; i++) {
                             double vr = (double)ui[2u * i];
                             double vi = (double)ui[2u * i + 1u];
                             double a = (double)oc[i];
                             double amp = hypot(vr, vi);
                             if (amp > 1e-30) {
                                 re[i] = vr * (a / amp);
                                 im[i] = vi * (a / amp);
                             } else {
                                 re[i] = a;
                                 im[i] = 0.0;
                             }
                         }
                         for (uint32_t k = 0u; k < d->n_iters; k++) {
                             vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                             kFFTDirection_Forward);
                             for (size_t i = 0u; i < hw; i++) {
                                 double vr = re[i] * inv_s, vi = im[i] * inv_s;
                                 double amp = hypot(vr, vi);
                                 double m = (double)ta[i];
                                 if (amp > 1e-30) {
                                     double s = m / amp;
                                     re[i] = vr * s;
                                     im[i] = vi * s;
                                 } else {
                                     re[i] = m;
                                     im[i] = 0.0;
                                 }
                             }
                             vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                             kFFTDirection_Inverse);
                             for (size_t i = 0u; i < hw; i++) {
                                 double vr = re[i] * inv_s, vi = im[i] * inv_s;
                                 double a = (double)oc[i];
                                 double amp = hypot(vr, vi);
                                 if (amp > 1e-30) {
                                     double s = a / amp;
                                     re[i] = vr * s;
                                     im[i] = vi * s;
                                 } else {
                                     re[i] = a;
                                     im[i] = 0.0;
                                 }
                             }
                         }
                         for (size_t i = 0u; i < hw; i++) {
                             dst[2u * i] = re[i];
                             dst[2u * i + 1u] = im[i];
                         }
                     }
                     free(re);
                     free(im);
                   });
    vDSP_destroy_fftsetupD(setup);
    if (atomic_load(&oom)) {
        free(ref);
        return NULL;
    }
    return ref;
}

static int compute_ref_epie_d(const bm_optics_epie_desc *d,
                              const float *diff_int, const uint32_t *pos_xy,
                              const float *obj_in, const float *prb_in,
                              double **obj_ref_out, double **prb_ref_out)
{
    const uint32_t oy = d->obj_ny, ox = d->obj_nx;
    const uint32_t py = d->probe_ny, px = d->probe_nx;
    const size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;
    const uint32_t lgx = (uint32_t)__builtin_ctz(px);
    const uint32_t lgy = (uint32_t)__builtin_ctz(py);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    double *ore = (double *)malloc(ohw * sizeof(double));
    double *oim = (double *)malloc(ohw * sizeof(double));
    double *pre = (double *)malloc(phw * sizeof(double));
    double *pim = (double *)malloc(phw * sizeof(double));
    double *dre = (double *)malloc((size_t)d->n_pos * phw * sizeof(double));
    double *dim = (double *)malloc((size_t)d->n_pos * phw * sizeof(double));
    double *onr = (double *)malloc(ohw * sizeof(double));
    double *oni = (double *)malloc(ohw * sizeof(double));
    double *od = (double *)malloc(ohw * sizeof(double));
    double *pnr = (double *)malloc(phw * sizeof(double));
    double *pni = (double *)malloc(phw * sizeof(double));
    double *pd = (double *)malloc(phw * sizeof(double));
    double *oref = (double *)malloc(ohw * 2u * sizeof(double));
    double *pref = (double *)malloc(phw * 2u * sizeof(double));
    if (!setup || !ore || !oim || !pre || !pim || !dre || !dim || !onr ||
        !oni || !od || !pnr || !pni || !pd || !oref || !pref) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(ore); free(oim); free(pre); free(pim); free(dre); free(dim);
        free(onr); free(oni); free(od); free(pnr); free(pni); free(pd);
        free(oref); free(pref);
        return 0;
    }
    for (size_t i = 0u; i < ohw; i++) {
        ore[i] = (double)obj_in[2u * i];
        oim[i] = (double)obj_in[2u * i + 1u];
    }
    for (size_t i = 0u; i < phw; i++) {
        pre[i] = (double)prb_in[2u * i];
        pim[i] = (double)prb_in[2u * i + 1u];
    }
    const double inv_s = 1.0 / sqrt((double)phw);
    const double alpha = (double)d->alpha, beta = (double)d->beta;
    const double ro = (double)d->reg_obj, rp = (double)d->reg_probe;
    const double eps = (double)d->eps;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    uint32_t parts = d->n_pos < OPT_VS_GCD_PARTS ? d->n_pos : OPT_VS_GCD_PARTS;

    for (uint32_t ep = 0u; ep < d->n_epochs; ep++) {
        dispatch_apply(parts, dq, ^(size_t tid) {
          uint32_t k0 = (uint32_t)((uint64_t)d->n_pos * tid / parts);
          uint32_t k1 = (uint32_t)((uint64_t)d->n_pos * (tid + 1u) / parts);
          for (uint32_t k = k0; k < k1; k++) {
              uint32_t xk = pos_xy[2u * k], yk = pos_xy[2u * k + 1u];
              double *dr = dre + (size_t)k * phw;
              double *di = dim + (size_t)k * phw;
              for (uint32_t ry = 0u; ry < py; ry++) {
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      size_t oi = (size_t)(yk + ry) * ox + xk + rx;
                      size_t pi = (size_t)ry * px + rx;
                      dr[pi] = pre[pi] * ore[oi] - pim[pi] * oim[oi];
                      di[pi] = pre[pi] * oim[oi] + pim[pi] * ore[oi];
                  }
              }
              DSPDoubleSplitComplex sc = {dr, di};
              vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                              kFFTDirection_Forward);
              const float *ik = diff_int + (size_t)k * phw;
              for (size_t i = 0u; i < phw; i++) {
                  double vr = dr[i] * inv_s, vi = di[i] * inv_s;
                  double amp = hypot(vr, vi);
                  double tgt = sqrt((double)ik[i]);
                  if (amp > 1e-30) {
                      double s = tgt / amp;
                      dr[i] = vr * s;
                      di[i] = vi * s;
                  } else {
                      dr[i] = tgt;
                      di[i] = 0.0;
                  }
              }
              vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                              kFFTDirection_Inverse);
              for (uint32_t ry = 0u; ry < py; ry++) {
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      size_t oi = (size_t)(yk + ry) * ox + xk + rx;
                      size_t pi = (size_t)ry * px + rx;
                      double psr = pre[pi] * ore[oi] - pim[pi] * oim[oi];
                      double psi = pre[pi] * oim[oi] + pim[pi] * ore[oi];
                      dr[pi] = dr[pi] * inv_s - psr;
                      di[pi] = di[pi] * inv_s - psi;
                  }
              }
          }
        });
        memset(onr, 0, ohw * sizeof(double));
        memset(oni, 0, ohw * sizeof(double));
        memset(od, 0, ohw * sizeof(double));
        memset(pnr, 0, phw * sizeof(double));
        memset(pni, 0, phw * sizeof(double));
        memset(pd, 0, phw * sizeof(double));
        for (uint32_t k = 0u; k < d->n_pos; k++) {
            uint32_t xk = pos_xy[2u * k], yk = pos_xy[2u * k + 1u];
            const double *dr = dre + (size_t)k * phw;
            const double *di = dim + (size_t)k * phw;
            for (uint32_t ry = 0u; ry < py; ry++) {
                for (uint32_t rx = 0u; rx < px; rx++) {
                    size_t oi = (size_t)(yk + ry) * ox + xk + rx;
                    size_t pi = (size_t)ry * px + rx;
                    onr[oi] += pre[pi] * dr[pi] + pim[pi] * di[pi];
                    oni[oi] += pre[pi] * di[pi] - pim[pi] * dr[pi];
                    od[oi] += pre[pi] * pre[pi] + pim[pi] * pim[pi];
                    pnr[pi] += ore[oi] * dr[pi] + oim[oi] * di[pi];
                    pni[pi] += ore[oi] * di[pi] - oim[oi] * dr[pi];
                    pd[pi] += ore[oi] * ore[oi] + oim[oi] * oim[oi];
                }
            }
        }
        double do_max = 0.0, dp_max = 0.0;
        for (size_t i = 0u; i < ohw; i++) if (od[i] > do_max) do_max = od[i];
        for (size_t i = 0u; i < phw; i++) if (pd[i] > dp_max) dp_max = pd[i];
        for (size_t i = 0u; i < ohw; i++) {
            if (od[i] > 0.0) {
                double s = alpha / ((1.0 - ro) * od[i] + ro * do_max + eps);
                ore[i] += onr[i] * s;
                oim[i] += oni[i] * s;
            }
        }
        for (size_t i = 0u; i < phw; i++) {
            if (pd[i] > 0.0) {
                double s = beta / ((1.0 - rp) * pd[i] + rp * dp_max + eps);
                pre[i] += pnr[i] * s;
                pim[i] += pni[i] * s;
            }
        }
    }
    for (size_t i = 0u; i < ohw; i++) {
        oref[2u * i] = ore[i];
        oref[2u * i + 1u] = oim[i];
    }
    for (size_t i = 0u; i < phw; i++) {
        pref[2u * i] = pre[i];
        pref[2u * i + 1u] = pim[i];
    }
    vDSP_destroy_fftsetupD(setup);
    free(ore); free(oim); free(pre); free(pim); free(dre); free(dim);
    free(onr); free(oni); free(od); free(pnr); free(pni); free(pd);
    *obj_ref_out = oref;
    *prb_ref_out = pref;
    return 1;
}

static void trace_one_d(const bm_optics_surface *surfs, uint32_t ns,
                        double n_init, const float *rin, double *o7,
                        uint32_t *st_out)
{
    double x = rin[0], y = rin[1], z = rin[2];
    double dx = rin[3], dy = rin[4], dz = rin[5];
    double dl = sqrt(dx * dx + dy * dy + dz * dz);
    dx /= dl; dy /= dl; dz /= dl;
    double n_cur = n_init, opl = 0.0;
    uint32_t st = BM_OPTICS_RAY_VALID;
    for (uint32_t j = 0u; j < ns; j++) {
        const bm_optics_surface *s = &surfs[j];
        double c = s->curvature, k = s->conic;
        double a4 = s->a4, a6 = s->a6, a8 = s->a8, a10 = s->a10;
        int ha = (a4 != 0.0 || a6 != 0.0 || a8 != 0.0 || a10 != 0.0);
        double kp1 = 1.0 + k, t = 0.0;
        if (c == 0.0 && !ha) {
            if (fabs(dz) <= 1e-12) { st = BM_OPTICS_RAY_MISSED; break; }
            t = -z / dz;
        } else {
            double Aq = c * (dx * dx + dy * dy + kp1 * dz * dz);
            double Bq = dz - c * (x * dx + y * dy + kp1 * z * dz);
            double Cq = c * (x * x + y * y + kp1 * z * z) - 2.0 * z;
            double disc = Bq * Bq - Aq * Cq;
            if (disc < 0.0) {
                if (!ha || fabs(dz) <= 1e-12) { st = BM_OPTICS_RAY_MISSED; break; }
                t = -z / dz;
            } else {
                double sd = sqrt(disc);
                double den = Bq + (Bq >= 0.0 ? sd : -sd);
                t = (fabs(den) > 1e-12) ? (Cq / den) : (-z / dz);
            }
        }
        if (ha) {
            for (int it = 0; it < 16; it++) {
                double px = x + t * dx, py = y + t * dy, pz = z + t * dz;
                double r2 = px * px + py * py;
                double g = 1.0 - kp1 * c * c * r2;
                if (g <= 1e-12) { st = BM_OPTICS_RAY_MISSED; break; }
                double sg = sqrt(g), r4 = r2 * r2;
                double zs = (c * r2) / (1.0 + sg) +
                            r4 * (a4 + r2 * (a6 + r2 * (a8 + r2 * a10)));
                double f = pz - zs;
                double dzs = 0.5 * c / sg +
                             r2 * (2.0 * a4 + r2 * (3.0 * a6 +
                                   r2 * (4.0 * a8 + r2 * 5.0 * a10)));
                double fp = dz - 2.0 * dzs * (px * dx + py * dy);
                if (fabs(fp) <= 1e-12) { st = BM_OPTICS_RAY_MISSED; break; }
                double dt = -f / fp;
                t += dt;
                if (fabs(f) <= 1e-12 && fabs(dt) <= 1e-12) break;
            }
            if (st != BM_OPTICS_RAY_VALID) break;
        }
        x += t * dx; y += t * dy; z += t * dz;
        opl += n_cur * t;
        double r2 = x * x + y * y;
        double g = 1.0 - kp1 * c * c * r2;
        if (g <= 1e-12) { st = BM_OPTICS_RAY_MISSED; break; }
        if (s->semi_ap > 0.0 && r2 > (double)s->semi_ap * s->semi_ap) {
            st = BM_OPTICS_RAY_VIGNETTED;
            break;
        }
        if (s->type != BM_OPTICS_SURF_STOP) {
            double sg = sqrt(g);
            double dzs = 0.5 * c / sg +
                         (ha ? r2 * (2.0 * a4 + r2 * (3.0 * a6 +
                                     r2 * (4.0 * a8 + r2 * 5.0 * a10)))
                             : 0.0);
            double nxs = -2.0 * x * dzs, nys = -2.0 * y * dzs, nzs = 1.0;
            double nl = sqrt(nxs * nxs + nys * nys + nzs * nzs);
            nxs /= nl; nys /= nl; nzs /= nl;
            double c1 = -(dx * nxs + dy * nys + dz * nzs);
            if (c1 < 0.0) { nxs = -nxs; nys = -nys; nzs = -nzs; c1 = -c1; }
            if (s->type == BM_OPTICS_SURF_REFLECT) {
                dx += 2.0 * c1 * nxs;
                dy += 2.0 * c1 * nys;
                dz += 2.0 * c1 * nzs;
            } else {
                double eta = n_cur / (double)s->n_after;
                double cx = dy * nzs - dz * nys;
                double cy = dz * nxs - dx * nzs;
                double cz = dx * nys - dy * nxs;
                double s2 = eta * eta * (cx * cx + cy * cy + cz * cz);
                if (s2 > 1.0) { st = BM_OPTICS_RAY_TIR; break; }
                double c2 = sqrt(s2 < 1.0 ? (1.0 - s2) : 0.0);
                double coef = eta * c1 - c2;
                dx = eta * dx + coef * nxs;
                dy = eta * dy + coef * nys;
                dz = eta * dz + coef * nzs;
            }
            double idl = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
            dx *= idl; dy *= idl; dz *= idl;
        }
        n_cur = (double)s->n_after;
        if (j + 1u < ns) z -= (double)s->thickness;
    }
    o7[0] = x; o7[1] = y; o7[2] = z;
    o7[3] = dx; o7[4] = dy; o7[5] = dz; o7[6] = opl;
    *st_out = st;
}

static int compute_ref_rt_d(const bm_optics_raytrace_desc *d,
                            const bm_optics_surface *surfs, const float *rin,
                            double **ref_out, uint32_t **st_ref_out)
{
    double *ref = (double *)malloc((size_t)d->n_rays * 8u * sizeof(double));
    uint32_t *st_ref = (uint32_t *)malloc(d->n_rays * sizeof(uint32_t));
    if (!ref || !st_ref) { free(ref); free(st_ref); return 0; }
    double c7[7];
    uint32_t cst = 0u;
    trace_one_d(surfs, d->n_surfaces, (double)d->n_init,
                rin + (size_t)d->chief_ray_idx * 6u, c7, &cst);
    const double chief_opl = c7[6];
    const double inv_lam = (d->lambda > 0.0f) ? (1.0 / (double)d->lambda) : 1.0;
    dispatch_apply(OPT_VS_GCD_PARTS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     uint32_t r0 =
                         (uint32_t)((uint64_t)d->n_rays * tid / OPT_VS_GCD_PARTS);
                     uint32_t r1 = (uint32_t)((uint64_t)d->n_rays * (tid + 1u) /
                                              OPT_VS_GCD_PARTS);
                     for (uint32_t r = r0; r < r1; r++) {
                         double o7[7];
                         uint32_t st = 0u;
                         trace_one_d(surfs, d->n_surfaces, (double)d->n_init,
                                     rin + (size_t)r * 6u, o7, &st);
                         double *dst = ref + (size_t)r * 8u;
                         for (int c = 0; c < 7; c++) dst[c] = o7[c];
                         dst[7] = (st == BM_OPTICS_RAY_VALID &&
                                   cst == BM_OPTICS_RAY_VALID)
                                      ? ((o7[6] - chief_opl) * inv_lam)
                                      : 0.0;
                         st_ref[r] = st;
                     }
                   });
    *ref_out = ref;
    *st_ref_out = st_ref;
    return 1;
}

static int compute_ref_zern_d(const bm_optics_zernike_desc *d,
                              const float *coeffs, const float *z_mat,
                              const float *mask, double **psf_ref_out,
                              double **mtf_ref_out)
{
    const uint32_t B = d->batch, ny = d->ny, nx = d->nx, J = d->n_modes;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    FFTSetupD setup = vDSP_create_fftsetupD(lgx > lgy ? lgx : lgy, kFFTRadix2);
    double *pref = (double *)malloc((size_t)B * hw * sizeof(double));
    double *mref = (double *)malloc((size_t)B * hw * sizeof(double));
    if (!setup || !pref || !mref) {
        if (setup) vDSP_destroy_fftsetupD(setup);
        free(pref); free(mref);
        return 0;
    }
    double sum_a = 0.0, sum_a2 = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        double a = (double)mask[i];
        sum_a += a;
        sum_a2 += a * a;
    }
    const double inv_s2 = 1.0 / (sum_a * sum_a);
    const double inv_dc = 1.0 / ((double)hw * sum_a2 * inv_s2);
    _Atomic int oom = 0;
    _Atomic int *oom_p = &oom;
    uint32_t parts = B < OPT_VS_GCD_PARTS ? B : OPT_VS_GCD_PARTS;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
                     double *re = (double *)malloc(hw * sizeof(double));
                     double *im = (double *)malloc(hw * sizeof(double));
                     if (!re || !im) {
                         atomic_store(oom_p, 1);
                         free(re); free(im);
                         return;
                     }
                     uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
                     uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
                     DSPDoubleSplitComplex sc = {re, im};
                     for (uint32_t b = b0; b < b1; b++) {
                         const float *cb = coeffs + (size_t)b * J;
                         for (size_t i = 0u; i < hw; i++) {
                             double a = (double)mask[i];
                             if (a == 0.0) {
                                 re[i] = 0.0;
                                 im[i] = 0.0;
                                 continue;
                             }
                             double w = 0.0;
                             for (uint32_t j = 0u; j < J; j++) {
                                 w += (double)cb[j] *
                                      (double)z_mat[(size_t)j * hw + i];
                             }
                             double ph = 2.0 * M_PI * w;
                             re[i] = a * cos(ph);
                             im[i] = a * sin(ph);
                         }
                         vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                         kFFTDirection_Forward);
                         double *po = pref + (size_t)b * hw;
                         double *mo = mref + (size_t)b * hw;
                         for (uint32_t y = 0u; y < ny; y++) {
                             uint32_t dy = (y + (ny >> 1u)) & (ny - 1u);
                             for (uint32_t x = 0u; x < nx; x++) {
                                 uint32_t dx = (x + (nx >> 1u)) & (nx - 1u);
                                 size_t si = (size_t)y * nx + x;
                                 double psf_v =
                                     (re[si] * re[si] + im[si] * im[si]) *
                                     inv_s2;
                                 po[(size_t)dy * nx + dx] = psf_v;
                                 re[si] = psf_v;
                                 im[si] = 0.0;
                             }
                         }
                         vDSP_fft2d_zipD(setup, &sc, 1, 0, lgx, lgy,
                                         kFFTDirection_Forward);
                         for (size_t i = 0u; i < hw; i++) {
                             mo[i] = hypot(re[i], im[i]) * inv_dc;
                         }
                     }
                     free(re);
                     free(im);
                   });
    vDSP_destroy_fftsetupD(setup);
    if (atomic_load(&oom)) { free(pref); free(mref); return 0; }
    *psf_ref_out = pref;
    *mtf_ref_out = mref;
    return 1;
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD Accelerate vDSP / cblas / vForce Baselines
// ---------------------------------------------------------------------------

static bm_status run_cpu_prop(opt_vs_state *st, uint32_t parts)
{
    const uint32_t B = st->prop_d.batch, ny = st->prop_d.ny, nx = st->prop_d.nx;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    const float *u_in = (const float *)st->in0[VS_BASE].contents;
    float *u_out = (float *)st->out0[VS_BASE].contents;
    const float *hr = st->tbl0, *hi = st->tbl1;
    const float inv_hw = 1.0f / (float)hw;
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->cpu_ws;
    size_t stride = st->cpu_ws_stride;
    if (parts > B) parts = B;

    void (^body)(size_t) = ^(size_t tid) {
      float *re = ws_base + tid * stride;
      float *im = re + hw;
      DSPSplitComplex sc = {re, im};
      DSPSplitComplex hc = {(float *)hr, (float *)hi};
      uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
      uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
      for (uint32_t b = b0; b < b1; b++) {
          const float *src = u_in + (size_t)b * hw * 2u;
          float *dst = u_out + (size_t)b * hw * 2u;
          vDSP_ctoz((const DSPComplex *)src, 2, &sc, 1, hw);
          vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Forward);
          vDSP_zvmul(&sc, 1, &hc, 1, &sc, 1, hw, 1);
          vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Inverse);
          vDSP_vsmul(re, 1, &inv_hw, re, 1, hw);
          vDSP_vsmul(im, 1, &inv_hw, im, 1, hw);
          vDSP_ztoc(&sc, 1, (DSPComplex *)dst, 2, hw);
      }
    };
    if (parts == 1u) {
        body(0);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       body);
    }
    return BM_OK;
}

static bm_status run_cpu_pr(opt_vs_state *st, uint32_t parts)
{
    const uint32_t B = st->pr_d.batch, ny = st->pr_d.ny, nx = st->pr_d.nx;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    const float *u_init = (const float *)st->in0[VS_BASE].contents;
    const float *t_amp = (const float *)st->in1[VS_BASE].contents;
    const float *o_con = (const float *)st->in2[VS_BASE].contents;
    float *u_out = (float *)st->out0[VS_BASE].contents;
    const float inv_s = 1.0f / sqrtf((float)hw);
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->cpu_ws;
    size_t stride = st->cpu_ws_stride;
    if (parts > B) parts = B;

    void (^body)(size_t) = ^(size_t tid) {
      float *re = ws_base + tid * stride;
      float *im = re + hw;
      DSPSplitComplex sc = {re, im};
      uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
      uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
      for (uint32_t b = b0; b < b1; b++) {
          const float *ui = u_init + (size_t)b * hw * 2u;
          const float *ta = t_amp + (size_t)b * hw;
          const float *oc = o_con + (size_t)b * hw;
          float *dst = u_out + (size_t)b * hw * 2u;
          vDSP_ctoz((const DSPComplex *)ui, 2, &sc, 1, hw);
          for (size_t i = 0u; i < hw; i++) {
              float a = oc[i];
              float amp = hypotf(re[i], im[i]);
              if (amp > OPT_VS_AMP_FLOOR) {
                  float s = a / amp;
                  re[i] *= s;
                  im[i] *= s;
              } else {
                  re[i] = a;
                  im[i] = 0.0f;
              }
          }
          for (uint32_t k = 0u; k < st->pr_d.n_iters; k++) {
              vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Forward);
              for (size_t i = 0u; i < hw; i++) {
                  float vr = re[i] * inv_s, vi = im[i] * inv_s;
                  float amp = hypotf(vr, vi);
                  float m = ta[i];
                  if (amp > OPT_VS_AMP_FLOOR) {
                      float s = m / amp;
                      re[i] = vr * s;
                      im[i] = vi * s;
                  } else {
                      re[i] = m;
                      im[i] = 0.0f;
                  }
              }
              vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Inverse);
              for (size_t i = 0u; i < hw; i++) {
                  float vr = re[i] * inv_s, vi = im[i] * inv_s;
                  float a = oc[i];
                  float amp = hypotf(vr, vi);
                  if (amp > OPT_VS_AMP_FLOOR) {
                      float s = a / amp;
                      re[i] = vr * s;
                      im[i] = vi * s;
                  } else {
                      re[i] = a;
                      im[i] = 0.0f;
                  }
              }
          }
          vDSP_ztoc(&sc, 1, (DSPComplex *)dst, 2, hw);
      }
    };
    if (parts == 1u) {
        body(0);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       body);
    }
    return BM_OK;
}

static bm_status run_cpu_epie(opt_vs_state *st, uint32_t parts)
{
    const uint32_t oy = st->epie_d.obj_ny, ox = st->epie_d.obj_nx;
    const uint32_t py = st->epie_d.probe_ny, px = st->epie_d.probe_nx;
    const uint32_t npos = st->epie_d.n_pos;
    const size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;
    const uint32_t lgx = (uint32_t)__builtin_ctz(px);
    const uint32_t lgy = (uint32_t)__builtin_ctz(py);
    const float *diff = (const float *)st->in0[VS_BASE].contents;
    const uint32_t *pos = (const uint32_t *)st->in1[VS_BASE].contents;
    const float *oi = (const float *)st->in2[VS_BASE].contents;
    const float *pi = (const float *)st->in3[VS_BASE].contents;
    float *oo = (float *)st->out0[VS_BASE].contents;
    float *po = (float *)st->out1[VS_BASE].contents;
    const float inv_s = 1.0f / sqrtf((float)phw);
    const float alpha = st->epie_d.alpha, beta = st->epie_d.beta;
    const float ro = st->epie_d.reg_obj, rp = st->epie_d.reg_probe;
    const float eps = st->epie_d.eps;
    FFTSetup setup = st->vdsp_setup;

    float *ore = st->aux0;
    float *oim = ore + ohw;
    float *pre = oim + ohw;
    float *pim = pre + phw;
    float *onr = pim + phw;
    float *oni = onr + ohw;
    float *od = oni + ohw;
    float *pnr = od + ohw;
    float *pni = pnr + phw;
    float *pd = pni + phw;
    float *dre_all = st->aux1;
    float *dim_all = dre_all + (size_t)npos * phw;

    DSPSplitComplex osc = {ore, oim}, psc = {pre, pim};
    vDSP_ctoz((const DSPComplex *)oi, 2, &osc, 1, ohw);
    vDSP_ctoz((const DSPComplex *)pi, 2, &psc, 1, phw);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    uint32_t p_pos = parts > npos ? npos : parts;
    uint32_t p_oy = parts > oy ? oy : parts;
    uint32_t p_py = parts > py ? py : parts;

    for (uint32_t ep = 0u; ep < st->epie_d.n_epochs; ep++) {
        void (^patch_blk)(size_t) = ^(size_t tid) {
          uint32_t k0 = (uint32_t)((uint64_t)npos * tid / p_pos);
          uint32_t k1 = (uint32_t)((uint64_t)npos * (tid + 1u) / p_pos);
          for (uint32_t k = k0; k < k1; k++) {
              uint32_t xk = pos[2u * k], yk = pos[2u * k + 1u];
              float *dr = dre_all + (size_t)k * phw;
              float *di = dim_all + (size_t)k * phw;
              for (uint32_t ry = 0u; ry < py; ry++) {
                  const float *or_ = ore + (size_t)(yk + ry) * ox + xk;
                  const float *oi_ = oim + (size_t)(yk + ry) * ox + xk;
                  const float *pr_ = pre + (size_t)ry * px;
                  const float *pi_ = pim + (size_t)ry * px;
                  float *dro = dr + (size_t)ry * px;
                  float *dio = di + (size_t)ry * px;
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      dro[rx] = fmaf(pr_[rx], or_[rx], -pi_[rx] * oi_[rx]);
                      dio[rx] = fmaf(pr_[rx], oi_[rx], pi_[rx] * or_[rx]);
                  }
              }
              DSPSplitComplex sc = {dr, di};
              vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Forward);
              const float *ik = diff + (size_t)k * phw;
              for (size_t i = 0u; i < phw; i++) {
                  float vr = dr[i] * inv_s, vi = di[i] * inv_s;
                  float amp = hypotf(vr, vi);
                  float tgt = sqrtf(ik[i]);
                  if (amp > OPT_VS_AMP_FLOOR) {
                      float s = tgt / amp;
                      dr[i] = vr * s;
                      di[i] = vi * s;
                  } else {
                      dr[i] = tgt;
                      di[i] = 0.0f;
                  }
              }
              vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Inverse);
              for (uint32_t ry = 0u; ry < py; ry++) {
                  const float *or_ = ore + (size_t)(yk + ry) * ox + xk;
                  const float *oi_ = oim + (size_t)(yk + ry) * ox + xk;
                  const float *pr_ = pre + (size_t)ry * px;
                  const float *pi_ = pim + (size_t)ry * px;
                  float *dro = dr + (size_t)ry * px;
                  float *dio = di + (size_t)ry * px;
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      float psr = fmaf(pr_[rx], or_[rx], -pi_[rx] * oi_[rx]);
                      float psi = fmaf(pr_[rx], oi_[rx], pi_[rx] * or_[rx]);
                      dro[rx] = fmaf(dro[rx], inv_s, -psr);
                      dio[rx] = fmaf(dio[rx], inv_s, -psi);
                  }
              }
          }
        };
        if (p_pos == 1u) patch_blk(0);
        else dispatch_apply(p_pos, dq, patch_blk);

        void (^obj_blk)(size_t) = ^(size_t tid) {
          uint32_t y0 = (uint32_t)((uint64_t)oy * tid / p_oy);
          uint32_t y1 = (uint32_t)((uint64_t)oy * (tid + 1u) / p_oy);
          for (uint32_t y = y0; y < y1; y++) {
              float *nr = onr + (size_t)y * ox;
              float *ni = oni + (size_t)y * ox;
              float *dn = od + (size_t)y * ox;
              memset(nr, 0, ox * sizeof(float));
              memset(ni, 0, ox * sizeof(float));
              memset(dn, 0, ox * sizeof(float));
              for (uint32_t k = 0u; k < npos; k++) {
                  uint32_t yk = pos[2u * k + 1u];
                  if (y < yk || y >= yk + py) continue;
                  uint32_t xk = pos[2u * k], ry = y - yk;
                  const float *pr_ = pre + (size_t)ry * px;
                  const float *pi_ = pim + (size_t)ry * px;
                  const float *dr = dre_all + (size_t)k * phw + (size_t)ry * px;
                  const float *di = dim_all + (size_t)k * phw + (size_t)ry * px;
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      nr[xk + rx] += fmaf(pr_[rx], dr[rx], pi_[rx] * di[rx]);
                      ni[xk + rx] += fmaf(pr_[rx], di[rx], -pi_[rx] * dr[rx]);
                      dn[xk + rx] += fmaf(pr_[rx], pr_[rx], pi_[rx] * pi_[rx]);
                  }
              }
          }
        };
        void (^prb_blk)(size_t) = ^(size_t tid) {
          uint32_t y0 = (uint32_t)((uint64_t)py * tid / p_py);
          uint32_t y1 = (uint32_t)((uint64_t)py * (tid + 1u) / p_py);
          for (uint32_t ry = y0; ry < y1; ry++) {
              float *nr = pnr + (size_t)ry * px;
              float *ni = pni + (size_t)ry * px;
              float *dn = pd + (size_t)ry * px;
              memset(nr, 0, px * sizeof(float));
              memset(ni, 0, px * sizeof(float));
              memset(dn, 0, px * sizeof(float));
              for (uint32_t k = 0u; k < npos; k++) {
                  uint32_t xk = pos[2u * k], yk = pos[2u * k + 1u];
                  const float *or_ = ore + (size_t)(yk + ry) * ox + xk;
                  const float *oi_ = oim + (size_t)(yk + ry) * ox + xk;
                  const float *dr = dre_all + (size_t)k * phw + (size_t)ry * px;
                  const float *di = dim_all + (size_t)k * phw + (size_t)ry * px;
                  for (uint32_t rx = 0u; rx < px; rx++) {
                      nr[rx] += fmaf(or_[rx], dr[rx], oi_[rx] * di[rx]);
                      ni[rx] += fmaf(or_[rx], di[rx], -oi_[rx] * dr[rx]);
                      dn[rx] += fmaf(or_[rx], or_[rx], oi_[rx] * oi_[rx]);
                  }
              }
          }
        };
        if (p_oy == 1u) obj_blk(0); else dispatch_apply(p_oy, dq, obj_blk);
        if (p_py == 1u) prb_blk(0); else dispatch_apply(p_py, dq, prb_blk);

        float do_max = 0.0f, dp_max = 0.0f;
        vDSP_maxv(od, 1, &do_max, ohw);
        vDSP_maxv(pd, 1, &dp_max, phw);
        float ob = fmaf(ro, do_max, eps), ow = 1.0f - ro;
        for (size_t i = 0u; i < ohw; i++) {
            if (od[i] > 0.0f) {
                float s = alpha / fmaf(ow, od[i], ob);
                ore[i] = fmaf(onr[i], s, ore[i]);
                oim[i] = fmaf(oni[i], s, oim[i]);
            }
        }
        float pb = fmaf(rp, dp_max, eps), pw = 1.0f - rp;
        for (size_t i = 0u; i < phw; i++) {
            if (pd[i] > 0.0f) {
                float s = beta / fmaf(pw, pd[i], pb);
                pre[i] = fmaf(pnr[i], s, pre[i]);
                pim[i] = fmaf(pni[i], s, pim[i]);
            }
        }
    }
    vDSP_ztoc(&osc, 1, (DSPComplex *)oo, 2, ohw);
    vDSP_ztoc(&psc, 1, (DSPComplex *)po, 2, phw);
    return BM_OK;
}

static inline void trace_one_f_base(const bm_optics_surface *surfs, uint32_t ns,
                                    float n_init, const float *rin, float *o7,
                                    double *opl_d_out, uint32_t *st_out)
{
    float x = rin[0], y = rin[1], z = rin[2];
    float dx = rin[3], dy = rin[4], dz = rin[5];
    float inv_d = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
    dx *= inv_d; dy *= inv_d; dz *= inv_d;
    float n_cur = n_init;
    double opl = 0.0;
    uint32_t st = BM_OPTICS_RAY_VALID;
    for (uint32_t j = 0u; j < ns; j++) {
        const bm_optics_surface *s = &surfs[j];
        float c = s->curvature, k = s->conic;
        float a4 = s->a4, a6 = s->a6, a8 = s->a8, a10 = s->a10;
        int ha = (a4 != 0.0f || a6 != 0.0f || a8 != 0.0f || a10 != 0.0f);
        float kp1 = 1.0f + k, t = 0.0f;
        if (c == 0.0f && !ha) {
            if (fabsf(dz) <= 1e-12f) { st = BM_OPTICS_RAY_MISSED; break; }
            t = -z / dz;
        } else {
            float Aq = c * (dx * dx + dy * dy + kp1 * dz * dz);
            float Bq = dz - c * (x * dx + y * dy + kp1 * z * dz);
            float Cq = c * (x * x + y * y + kp1 * z * z) - 2.0f * z;
            float disc = fmaf(Bq, Bq, -Aq * Cq);
            if (disc < 0.0f) {
                if (!ha || fabsf(dz) <= 1e-12f) { st = BM_OPTICS_RAY_MISSED; break; }
                t = -z / dz;
            } else {
                float sd = sqrtf(disc);
                float den = Bq + (Bq >= 0.0f ? sd : -sd);
                t = (fabsf(den) > 1e-12f) ? (Cq / den) : (-z / dz);
            }
        }
        if (ha) {
            for (int it = 0; it < 16; it++) {
                float px = fmaf(t, dx, x), py = fmaf(t, dy, y), pz = fmaf(t, dz, z);
                float r2 = fmaf(px, px, py * py);
                float g = 1.0f - kp1 * c * c * r2;
                if (g <= 1e-12f) { st = BM_OPTICS_RAY_MISSED; break; }
                float sg = sqrtf(g), r4 = r2 * r2;
                float zs = (c * r2) / (1.0f + sg) +
                           r4 * fmaf(r2, fmaf(r2, fmaf(r2, a10, a8), a6), a4);
                float f = pz - zs;
                float dzs = (0.5f * c) / sg +
                            r2 * fmaf(r2, fmaf(r2, fmaf(r2, 5.0f * a10, 4.0f * a8),
                                               3.0f * a6), 2.0f * a4);
                float fp = dz - 2.0f * dzs * fmaf(px, dx, py * dy);
                if (fabsf(fp) <= 1e-12f) { st = BM_OPTICS_RAY_MISSED; break; }
                float dt = -f / fp;
                t += dt;
                if (fabsf(f) <= 1e-6f && fabsf(dt) <= 1e-6f * fmaxf(1.0f, fabsf(t))) break;
            }
            if (st != BM_OPTICS_RAY_VALID) break;
        }
        x = fmaf(t, dx, x); y = fmaf(t, dy, y); z = fmaf(t, dz, z);
        opl += (double)n_cur * (double)t;
        float r2 = fmaf(x, x, y * y);
        float g = 1.0f - kp1 * c * c * r2;
        if (g <= 1e-12f) { st = BM_OPTICS_RAY_MISSED; break; }
        if (s->semi_ap > 0.0f && r2 > s->semi_ap * s->semi_ap) {
            st = BM_OPTICS_RAY_VIGNETTED;
            break;
        }
        if (s->type != BM_OPTICS_SURF_STOP) {
            float sg = sqrtf(g);
            float dzs = (0.5f * c) / sg +
                        (ha ? r2 * fmaf(r2, fmaf(r2, fmaf(r2, 5.0f * a10, 4.0f * a8),
                                                 3.0f * a6), 2.0f * a4) : 0.0f);
            float nxs = -2.0f * x * dzs, nys = -2.0f * y * dzs, nzs = 1.0f;
            float inv_n = 1.0f / sqrtf(nxs * nxs + nys * nys + nzs * nzs);
            nxs *= inv_n; nys *= inv_n; nzs *= inv_n;
            float c1 = -(dx * nxs + dy * nys + dz * nzs);
            if (c1 < 0.0f) { nxs = -nxs; nys = -nys; nzs = -nzs; c1 = -c1; }
            if (s->type == BM_OPTICS_SURF_REFLECT) {
                dx = fmaf(2.0f * c1, nxs, dx);
                dy = fmaf(2.0f * c1, nys, dy);
                dz = fmaf(2.0f * c1, nzs, dz);
            } else {
                float eta = n_cur / s->n_after;
                float cx = dy * nzs - dz * nys;
                float cy = dz * nxs - dx * nzs;
                float cz = dx * nys - dy * nxs;
                float s2 = eta * eta * (cx * cx + cy * cy + cz * cz);
                if (s2 > 1.0f) { st = BM_OPTICS_RAY_TIR; break; }
                float c2 = sqrtf(s2 < 1.0f ? (1.0f - s2) : 0.0f);
                float coef = fmaf(eta, c1, -c2);
                dx = fmaf(eta, dx, coef * nxs);
                dy = fmaf(eta, dy, coef * nys);
                dz = fmaf(eta, dz, coef * nzs);
            }
            float idl = 1.0f / sqrtf(dx * dx + dy * dy + dz * dz);
            dx *= idl; dy *= idl; dz *= idl;
        }
        n_cur = s->n_after;
        if (j + 1u < ns) z -= s->thickness;
    }
    o7[0] = x; o7[1] = y; o7[2] = z;
    o7[3] = dx; o7[4] = dy; o7[5] = dz; o7[6] = (float)opl;
    *opl_d_out = opl;
    *st_out = st;
}

static bm_status run_cpu_rt(opt_vs_state *st, uint32_t parts)
{
    const bm_optics_surface *surfs =
        (const bm_optics_surface *)st->in1[VS_BASE].contents;
    const float *rin = (const float *)st->in0[VS_BASE].contents;
    float *rout = (float *)st->out0[VS_BASE].contents;
    uint32_t *sout = (uint32_t *)st->out1[VS_BASE].contents;
    const uint32_t nr = st->rt_d.n_rays, ns = st->rt_d.n_surfaces;
    const float n_init = st->rt_d.n_init;
    const double inv_lam =
        (st->rt_d.lambda > 0.0f) ? (1.0 / (double)st->rt_d.lambda) : 1.0;

    float c7[7];
    double copl = 0.0;
    uint32_t cst = 0u;
    trace_one_f_base(surfs, ns, n_init,
                     rin + (size_t)st->rt_d.chief_ray_idx * 6u, c7, &copl, &cst);

    void (^body)(size_t) = ^(size_t tid) {
      uint32_t r0 = (uint32_t)((uint64_t)nr * tid / parts);
      uint32_t r1 = (uint32_t)((uint64_t)nr * (tid + 1u) / parts);
      for (uint32_t r = r0; r < r1; r++) {
          float o7[7];
          double opl = 0.0;
          uint32_t rst = 0u;
          trace_one_f_base(surfs, ns, n_init, rin + (size_t)r * 6u, o7, &opl,
                           &rst);
          float *dst = rout + (size_t)r * 8u;
          for (int c = 0; c < 7; c++) dst[c] = o7[c];
          dst[7] = (rst == BM_OPTICS_RAY_VALID && cst == BM_OPTICS_RAY_VALID)
                       ? (float)((opl - copl) * inv_lam)
                       : 0.0f;
          sout[r] = rst;
      }
    };
    if (parts == 1u) {
        body(0);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       body);
    }
    return BM_OK;
}

static bm_status run_cpu_zern(opt_vs_state *st, uint32_t parts)
{
    const uint32_t B = st->zern_d.batch, ny = st->zern_d.ny, nx = st->zern_d.nx;
    const uint32_t J = st->zern_d.n_modes;
    const size_t hw = (size_t)ny * nx;
    const uint32_t lgx = (uint32_t)__builtin_ctz(nx);
    const uint32_t lgy = (uint32_t)__builtin_ctz(ny);
    const float *coeffs = (const float *)st->in0[VS_BASE].contents;
    float *psf_out = (float *)st->out0[VS_BASE].contents;
    float *mtf_out = (float *)st->out1[VS_BASE].contents;
    const float *z_mat = st->tbl0; // [J x hw]
    const float *mask = st->tbl1;  // [hw]
    float *wf_all = st->aux0;      // [B x hw]
    FFTSetup setup = st->vdsp_setup;
    float *ws_base = st->cpu_ws;
    size_t stride = st->cpu_ws_stride;

    // 1. Batched Zernike wavefront synthesis via Apple Accelerate cblas_sgemm:
    //    wf_all [B x hw] = coeffs [B x J] * z_mat [J x hw]
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)B, (int)hw,
                (int)J, 2.0f * (float)M_PI, coeffs, (int)J, z_mat, (int)hw,
                0.0f, wf_all, (int)hw);

    float sum_a = 0.0f, sum_a2 = 0.0f;
    vDSP_sve(mask, 1, &sum_a, hw);
    vDSP_svesq(mask, 1, &sum_a2, hw);
    const float inv_s2 = 1.0f / (sum_a * sum_a);
    const float inv_dc = 1.0f / ((float)hw * sum_a2 * inv_s2);

    if (parts > B) parts = B;
    void (^body)(size_t) = ^(size_t tid) {
      float *re = ws_base + tid * stride;
      float *im = re + hw;
      DSPSplitComplex sc = {re, im};
      uint32_t b0 = (uint32_t)((uint64_t)B * tid / parts);
      uint32_t b1 = (uint32_t)((uint64_t)B * (tid + 1u) / parts);
      int hw_i = (int)hw;
      for (uint32_t b = b0; b < b1; b++) {
          const float *ph = wf_all + (size_t)b * hw;
          vvsincosf(im, re, ph, &hw_i);
          vDSP_vmul(re, 1, mask, 1, re, 1, hw);
          vDSP_vmul(im, 1, mask, 1, im, 1, hw);
          vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Forward);
          float *po = psf_out + (size_t)b * hw;
          float *mo = mtf_out + (size_t)b * hw;
          for (uint32_t y = 0u; y < ny; y++) {
              uint32_t dy = (y + (ny >> 1u)) & (ny - 1u);
              for (uint32_t x = 0u; x < nx; x++) {
                  uint32_t dx = (x + (nx >> 1u)) & (nx - 1u);
                  size_t si = (size_t)y * nx + x;
                  float pv = fmaf(re[si], re[si], im[si] * im[si]) * inv_s2;
                  po[(size_t)dy * nx + dx] = pv;
                  re[si] = pv;
                  im[si] = 0.0f;
              }
          }
          vDSP_fft2d_zip(setup, &sc, 1, 0, lgx, lgy, kFFTDirection_Forward);
          vDSP_zvabs(&sc, 1, mo, 1, hw);
          vDSP_vsmul(mo, 1, &inv_dc, mo, 1, hw);
      }
    };
    if (parts == 1u) {
        body(0);
    } else {
        dispatch_apply(parts,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       body);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (L1/L0/exL1/exL0 + .ev, ZERO forLoopWithLowerBound)
// ---------------------------------------------------------------------------

static void add_mpsg_prop(opt_vs_state *st)
{
    uint32_t B = st->prop_d.batch, ny = st->prop_d.ny, nx = st->prop_d.nx;
    size_t hw = (size_t)ny * nx;
    NSArray<NSNumber *> *sh = @[@(B), @(ny), @(nx)];
    NSData *d_hr = [NSData dataWithBytes:st->tbl0 length:hw * sizeof(float)];
    NSData *d_hi = [NSData dataWithBytes:st->tbl1 length:hw * sizeof(float)];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *x = [g placeholderWithShape:sh
                                       dataType:MPSDataTypeComplexFloat32
                                           name:@"u_in"];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeSize;

    MPSGraphTensor *F = [g fastFourierTransformWithTensor:x
                                                     axes:@[@1, @2]
                                               descriptor:fd_f
                                                     name:nil];
    MPSGraphTensor *tH = [g
        complexTensorWithRealTensor:[g constantWithData:d_hr
                                                  shape:@[@1, @(ny), @(nx)]
                                               dataType:MPSDataTypeFloat32]
                    imaginaryTensor:[g constantWithData:d_hi
                                                  shape:@[@1, @(ny), @(nx)]
                                               dataType:MPSDataTypeFloat32]
                               name:nil];
    MPSGraphTensor *FH = [g multiplicationWithPrimaryTensor:F
                                            secondaryTensor:tH
                                                       name:nil];
    MPSGraphTensor *y = [g fastFourierTransformWithTensor:FH
                                                     axes:@[@1, @2]
                                               descriptor:fd_i
                                                     name:nil];

    MPSGraphTensorData *td_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_out =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];
    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int execs[4] = {0, 0, 1, 1};
    NSString *names[4] = {@"mpsg.L1", @"mpsg.L0", @"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 4; i++) {
        BMVsOpticsStep *step =
            compile_opt_step(g, @{x : td_in}, @{y : td_out}, opts[i], execs[i]);
        if (step == nil) continue;
        BMVsOpticsCand *cnd = [BMVsOpticsCand new];
        cnd.name = names[i];
        cnd.kind = OPT_CAND_MPSG;
        cnd.useExec = execs[i];
        cnd.optLevel = opts[i];
        cnd.singleStep = step;
        [st->cands addObject:cnd];
    }
}

static MPSGraphTensor *mpsg_proj_amp(MPSGraph *g, MPSGraphTensor *z,
                                     MPSGraphTensor *amp_t)
{
    MPSGraphTensor *zr = [g realPartOfTensor:z name:nil];
    MPSGraphTensor *zi = [g imaginaryPartOfTensor:z name:nil];
    MPSGraphTensor *mag2 = [g
        additionWithPrimaryTensor:[g squareWithTensor:zr name:nil]
                  secondaryTensor:[g squareWithTensor:zi name:nil]
                             name:nil];
    MPSGraphTensor *amp = [g squareRootWithTensor:mag2 name:nil];
    MPSGraphTensor *flr = [g constantWithScalar:(double)OPT_VS_AMP_FLOOR
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ok = [g greaterThanWithPrimaryTensor:amp
                                         secondaryTensor:flr
                                                    name:nil];
    MPSGraphTensor *safe_a = [g maximumWithPrimaryTensor:amp
                                         secondaryTensor:flr
                                                    name:nil];
    MPSGraphTensor *sc = [g divisionWithPrimaryTensor:amp_t
                                      secondaryTensor:safe_a
                                                 name:nil];
    MPSGraphTensor *nr = [g
        selectWithPredicateTensor:ok
              truePredicateTensor:[g multiplicationWithPrimaryTensor:zr
                                                     secondaryTensor:sc
                                                                name:nil]
             falsePredicateTensor:amp_t
                             name:nil];
    MPSGraphTensor *zero = [g constantWithScalar:0.0
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ni = [g
        selectWithPredicateTensor:ok
              truePredicateTensor:[g multiplicationWithPrimaryTensor:zi
                                                     secondaryTensor:sc
                                                                name:nil]
             falsePredicateTensor:zero
                             name:nil];
    return [g complexTensorWithRealTensor:nr imaginaryTensor:ni name:nil];
}

static void add_mpsg_pr(opt_vs_state *st)
{
    uint32_t B = st->pr_d.batch, ny = st->pr_d.ny, nx = st->pr_d.nx;
    size_t cbytes = (size_t)B * ny * nx * 8u;
    id<MTLBuffer> ping = new_opt_shared(cbytes);
    id<MTLBuffer> pong = new_opt_shared(cbytes);
    if (ping == nil || pong == nil) return;

    NSArray<NSNumber *> *sh = @[@(B), @(ny), @(nx)];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeUnitary;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeUnitary;

    // Pre-step: initial object amplitude projection u_init -> ping
    MPSGraph *g_pre = [MPSGraph new];
    MPSGraphTensor *pre_u = [g_pre placeholderWithShape:sh
                                               dataType:MPSDataTypeComplexFloat32
                                                   name:@"u0"];
    MPSGraphTensor *pre_o = [g_pre placeholderWithShape:sh
                                               dataType:MPSDataTypeFloat32
                                                   name:@"oc"];
    MPSGraphTensor *pre_y = mpsg_proj_amp(g_pre, pre_u, pre_o);

    // One GS iteration step: FFT -> Fourier amp proj -> IFFT -> object amp proj
    MPSGraph *g_st = [MPSGraph new];
    MPSGraphTensor *st_u = [g_st placeholderWithShape:sh
                                             dataType:MPSDataTypeComplexFloat32
                                                 name:@"uk"];
    MPSGraphTensor *st_t = [g_st placeholderWithShape:sh
                                             dataType:MPSDataTypeFloat32
                                                 name:@"ta"];
    MPSGraphTensor *st_o = [g_st placeholderWithShape:sh
                                             dataType:MPSDataTypeFloat32
                                                 name:@"oc"];
    MPSGraphTensor *F = [g_st fastFourierTransformWithTensor:st_u
                                                        axes:@[@1, @2]
                                                  descriptor:fd_f
                                                        name:nil];
    MPSGraphTensor *Fp = mpsg_proj_amp(g_st, F, st_t);
    MPSGraphTensor *g_obj = [g_st fastFourierTransformWithTensor:Fp
                                                            axes:@[@1, @2]
                                                      descriptor:fd_i
                                                            name:nil];
    MPSGraphTensor *st_y = mpsg_proj_amp(g_st, g_obj, st_o);

    MPSGraphTensorData *td_u0 = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in0[VS_BASE]
                    shape:sh
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_ta =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in1[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_oc =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in2[VS_BASE]
                                                shape:sh
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out0[VS_BASE]
                    shape:sh
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_ping =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:ping
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_pong =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:pong
                                                shape:sh
                                             dataType:MPSDataTypeComplexFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        BMVsOpticsStep *s_pre = compile_opt_step(
            g_pre, @{pre_u : td_u0, pre_o : td_oc}, @{pre_y : td_ping}, opts[i],
            1);
        BMVsOpticsStep *s_ev = compile_opt_step(
            g_st, @{st_u : td_ping, st_t : td_ta, st_o : td_oc},
            @{st_y : td_pong}, opts[i], 1);
        BMVsOpticsStep *s_od = clone_opt_step(
            s_ev, @{st_u : td_pong, st_t : td_ta, st_o : td_oc},
            @{st_y : td_ping});
        BMVsOpticsStep *s_pe = clone_opt_step(
            s_ev, @{st_u : td_ping, st_t : td_ta, st_o : td_oc},
            @{st_y : td_out});
        BMVsOpticsStep *s_po = clone_opt_step(
            s_ev, @{st_u : td_pong, st_t : td_ta, st_o : td_oc},
            @{st_y : td_out});
        if (!s_pre || !s_ev || !s_od || !s_pe || !s_po) continue;
        BMVsOpticsCand *cnd = [BMVsOpticsCand new];
        cnd.name = names[i];
        cnd.kind = OPT_CAND_MPSG;
        cnd.useExec = 1;
        cnd.optLevel = opts[i];
        cnd.preStep = s_pre;
        cnd.iterEven = s_ev;
        cnd.iterOdd = s_od;
        cnd.postEven = s_pe;
        cnd.postOdd = s_po;
        cnd.nIterSteps =
            (st->pr_d.n_iters > 0u) ? (st->pr_d.n_iters - 1u) : 0u;
        cnd.ownedBufs = @[ping, pong];
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_epie(opt_vs_state *st)
{
    const uint32_t oy = st->epie_d.obj_ny, ox = st->epie_d.obj_nx;
    const uint32_t py = st->epie_d.probe_ny, px = st->epie_d.probe_nx;
    const uint32_t npos = st->epie_d.n_pos;
    const size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;
    const size_t n_flat = (size_t)npos * phw;
    if (n_flat > (size_t)INT32_MAX || ohw > (size_t)INT32_MAX) return;

    int32_t *gidx = (int32_t *)malloc(n_flat * sizeof(int32_t));
    if (!gidx) return;
    const uint32_t *pos = (const uint32_t *)st->in1[VS_BASE].contents;
    for (uint32_t k = 0u; k < npos; k++) {
        uint32_t xk = pos[2u * k], yk = pos[2u * k + 1u];
        for (uint32_t ry = 0u; ry < py; ry++) {
            for (uint32_t rx = 0u; rx < px; rx++) {
                gidx[(size_t)k * phw + (size_t)ry * px + rx] =
                    (int32_t)((yk + ry) * ox + xk + rx);
            }
        }
    }
    NSData *d_gidx = [NSData dataWithBytes:gidx length:n_flat * sizeof(int32_t)];
    free(gidx);

    id<MTLBuffer> oping = new_opt_shared(ohw * 8u);
    id<MTLBuffer> opong = new_opt_shared(ohw * 8u);
    id<MTLBuffer> pping = new_opt_shared(phw * 8u);
    id<MTLBuffer> ppong = new_opt_shared(phw * 8u);
    if (!oping || !opong || !pping || !ppong) return;

    NSArray<NSNumber *> *sh_o = @[@(ohw)];
    NSArray<NSNumber *> *sh_p = @[@(phw)];
    NSArray<NSNumber *> *sh_d = @[@(npos), @(py), @(px)];

    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeUnitary;
    MPSGraphFFTDescriptor *fd_i = [MPSGraphFFTDescriptor descriptor];
    fd_i.inverse = YES;
    fd_i.scalingMode = MPSGraphFFTScalingModeUnitary;

    // One full parallel ePIE epoch: (O_in, P_in, diff_int) -> (O_out, P_out)
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tO = [g placeholderWithShape:sh_o
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"O"];
    MPSGraphTensor *tP = [g placeholderWithShape:sh_p
                                        dataType:MPSDataTypeComplexFloat32
                                            name:@"P"];
    MPSGraphTensor *tI = [g placeholderWithShape:sh_d
                                        dataType:MPSDataTypeFloat32
                                            name:@"I"];
    MPSGraphTensor *tIdx = [g constantWithData:d_gidx
                                         shape:@[@(n_flat)]
                                      dataType:MPSDataTypeInt32];
    MPSGraphTensor *Or = [g realPartOfTensor:tO name:nil];
    MPSGraphTensor *Oi = [g imaginaryPartOfTensor:tO name:nil];
    MPSGraphTensor *Pr_1 = [g realPartOfTensor:tP name:nil];
    MPSGraphTensor *Pi_1 = [g imaginaryPartOfTensor:tP name:nil];

    // Gather O patches [npos, py, px]
    MPSGraphTensor *Okr = [g
        reshapeTensor:[g gatherWithUpdatesTensor:Or
                                   indicesTensor:tIdx
                                            axis:0
                                 batchDimensions:0
                                            name:nil]
            withShape:sh_d
                 name:nil];
    MPSGraphTensor *Oki = [g
        reshapeTensor:[g gatherWithUpdatesTensor:Oi
                                   indicesTensor:tIdx
                                            axis:0
                                 batchDimensions:0
                                            name:nil]
            withShape:sh_d
                 name:nil];
    MPSGraphTensor *Pr = [g reshapeTensor:Pr_1
                                withShape:@[@1, @(py), @(px)]
                                     name:nil];
    MPSGraphTensor *Pi = [g reshapeTensor:Pi_1
                                withShape:@[@1, @(py), @(px)]
                                     name:nil];

    MPSGraphTensor *psir = [g
        subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Pr
                                                        secondaryTensor:Okr
                                                                   name:nil]
                     secondaryTensor:[g multiplicationWithPrimaryTensor:Pi
                                                        secondaryTensor:Oki
                                                                   name:nil]
                                name:nil];
    MPSGraphTensor *psii = [g
        additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:Pr
                                                     secondaryTensor:Oki
                                                                name:nil]
                  secondaryTensor:[g multiplicationWithPrimaryTensor:Pi
                                                     secondaryTensor:Okr
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *psi = [g complexTensorWithRealTensor:psir
                                         imaginaryTensor:psii
                                                    name:nil];
    MPSGraphTensor *F = [g fastFourierTransformWithTensor:psi
                                                     axes:@[@1, @2]
                                               descriptor:fd_f
                                                     name:nil];
    MPSGraphTensor *tgt = [g squareRootWithTensor:tI name:nil];
    MPSGraphTensor *Fp = mpsg_proj_amp(g, F, tgt);
    MPSGraphTensor *psip = [g fastFourierTransformWithTensor:Fp
                                                        axes:@[@1, @2]
                                                  descriptor:fd_i
                                                        name:nil];
    MPSGraphTensor *dr =
        [g subtractionWithPrimaryTensor:[g realPartOfTensor:psip name:nil]
                        secondaryTensor:psir
                                   name:nil];
    MPSGraphTensor *di =
        [g subtractionWithPrimaryTensor:[g imaginaryPartOfTensor:psip name:nil]
                        secondaryTensor:psii
                                   name:nil];

    // Object numerator & denominator via scatter-add into [ohw]
    MPSGraphTensor *onr_p = [g
        reshapeTensor:[g additionWithPrimaryTensor:
                             [g multiplicationWithPrimaryTensor:Pr
                                                secondaryTensor:dr
                                                           name:nil]
                                   secondaryTensor:
                             [g multiplicationWithPrimaryTensor:Pi
                                                secondaryTensor:di
                                                           name:nil]
                                              name:nil]
            withShape:@[@(n_flat)]
                 name:nil];
    MPSGraphTensor *oni_p = [g
        reshapeTensor:[g subtractionWithPrimaryTensor:
                             [g multiplicationWithPrimaryTensor:Pr
                                                secondaryTensor:di
                                                           name:nil]
                                      secondaryTensor:
                             [g multiplicationWithPrimaryTensor:Pi
                                                secondaryTensor:dr
                                                           name:nil]
                                                 name:nil]
            withShape:@[@(n_flat)]
                 name:nil];
    MPSGraphTensor *p2 =
        [g additionWithPrimaryTensor:[g squareWithTensor:Pr name:nil]
                     secondaryTensor:[g squareWithTensor:Pi name:nil]
                                name:nil];
    MPSGraphTensor *p2_bc = [g
        reshapeTensor:[g broadcastTensor:p2 toShape:sh_d name:nil]
            withShape:@[@(n_flat)]
                 name:nil];

    MPSGraphTensor *onr = [g scatterWithUpdatesTensor:onr_p
                                        indicesTensor:tIdx
                                                shape:sh_o
                                                 axis:0
                                                 mode:MPSGraphScatterModeAdd
                                                 name:nil];
    MPSGraphTensor *oni = [g scatterWithUpdatesTensor:oni_p
                                        indicesTensor:tIdx
                                                shape:sh_o
                                                 axis:0
                                                 mode:MPSGraphScatterModeAdd
                                                 name:nil];
    MPSGraphTensor *od = [g scatterWithUpdatesTensor:p2_bc
                                       indicesTensor:tIdx
                                               shape:sh_o
                                                axis:0
                                                mode:MPSGraphScatterModeAdd
                                                name:nil];
    MPSGraphTensor *do_max = [g reductionMaximumWithTensor:od
                                                      axes:@[@0]
                                                      name:nil];
    MPSGraphTensor *oden = [g
        additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:od
                               secondaryTensor:
                                   [g constantWithScalar:(1.0 - (double)st->epie_d.reg_obj)
                                                dataType:MPSDataTypeFloat32]
                                          name:nil]
                  secondaryTensor:
            [g additionWithPrimaryTensor:
                   [g multiplicationWithPrimaryTensor:do_max
                                      secondaryTensor:
                                          [g constantWithScalar:(double)st->epie_d.reg_obj
                                                       dataType:MPSDataTypeFloat32]
                                                 name:nil]
                         secondaryTensor:
                   [g constantWithScalar:(double)st->epie_d.eps
                                dataType:MPSDataTypeFloat32]
                                    name:nil]
                             name:nil];
    MPSGraphTensor *osc = [g
        divisionWithPrimaryTensor:[g constantWithScalar:(double)st->epie_d.alpha
                                               dataType:MPSDataTypeFloat32]
                  secondaryTensor:oden
                             name:nil];
    MPSGraphTensor *od_pos = [g
        greaterThanWithPrimaryTensor:od
                     secondaryTensor:[g constantWithScalar:0.0
                                                  dataType:MPSDataTypeFloat32]
                                name:nil];
    MPSGraphTensor *zero = [g constantWithScalar:0.0
                                        dataType:MPSDataTypeFloat32];
    osc = [g selectWithPredicateTensor:od_pos
                   truePredicateTensor:osc
                  falsePredicateTensor:zero
                                  name:nil];
    MPSGraphTensor *nOr = [g
        additionWithPrimaryTensor:Or
                  secondaryTensor:[g multiplicationWithPrimaryTensor:onr
                                                     secondaryTensor:osc
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *nOi = [g
        additionWithPrimaryTensor:Oi
                  secondaryTensor:[g multiplicationWithPrimaryTensor:oni
                                                     secondaryTensor:osc
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *yO = [g complexTensorWithRealTensor:nOr
                                        imaginaryTensor:nOi
                                                   name:nil];

    // Probe numerator & denominator via reductionSum over axis 0
    MPSGraphTensor *pnr = [g
        reshapeTensor:[g reductionSumWithTensor:
                             [g additionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:Okr
                                                       secondaryTensor:dr
                                                                  name:nil]
                                          secondaryTensor:
                                    [g multiplicationWithPrimaryTensor:Oki
                                                       secondaryTensor:di
                                                                  name:nil]
                                                     name:nil]
                                           axes:@[@0]
                                           name:nil]
            withShape:sh_p
                 name:nil];
    MPSGraphTensor *pni = [g
        reshapeTensor:[g reductionSumWithTensor:
                             [g subtractionWithPrimaryTensor:
                                    [g multiplicationWithPrimaryTensor:Okr
                                                       secondaryTensor:di
                                                                  name:nil]
                                             secondaryTensor:
                                    [g multiplicationWithPrimaryTensor:Oki
                                                       secondaryTensor:dr
                                                                  name:nil]
                                                        name:nil]
                                           axes:@[@0]
                                           name:nil]
            withShape:sh_p
                 name:nil];
    MPSGraphTensor *pd = [g
        reshapeTensor:[g reductionSumWithTensor:
                             [g additionWithPrimaryTensor:[g squareWithTensor:Okr name:nil]
                                          secondaryTensor:[g squareWithTensor:Oki name:nil]
                                                     name:nil]
                                           axes:@[@0]
                                           name:nil]
            withShape:sh_p
                 name:nil];
    MPSGraphTensor *dp_max = [g reductionMaximumWithTensor:pd
                                                      axes:@[@0]
                                                      name:nil];
    MPSGraphTensor *pden = [g
        additionWithPrimaryTensor:
            [g multiplicationWithPrimaryTensor:pd
                               secondaryTensor:
                                   [g constantWithScalar:(1.0 - (double)st->epie_d.reg_probe)
                                                dataType:MPSDataTypeFloat32]
                                          name:nil]
                  secondaryTensor:
            [g additionWithPrimaryTensor:
                   [g multiplicationWithPrimaryTensor:dp_max
                                      secondaryTensor:
                                          [g constantWithScalar:(double)st->epie_d.reg_probe
                                                       dataType:MPSDataTypeFloat32]
                                                 name:nil]
                         secondaryTensor:
                   [g constantWithScalar:(double)st->epie_d.eps
                                dataType:MPSDataTypeFloat32]
                                    name:nil]
                             name:nil];
    MPSGraphTensor *psc = [g
        divisionWithPrimaryTensor:[g constantWithScalar:(double)st->epie_d.beta
                                               dataType:MPSDataTypeFloat32]
                  secondaryTensor:pden
                             name:nil];
    MPSGraphTensor *pd_pos = [g greaterThanWithPrimaryTensor:pd
                                             secondaryTensor:zero
                                                        name:nil];
    psc = [g selectWithPredicateTensor:pd_pos
                   truePredicateTensor:psc
                  falsePredicateTensor:zero
                                  name:nil];
    MPSGraphTensor *nPr = [g
        additionWithPrimaryTensor:Pr_1
                  secondaryTensor:[g multiplicationWithPrimaryTensor:pnr
                                                     secondaryTensor:psc
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *nPi = [g
        additionWithPrimaryTensor:Pi_1
                  secondaryTensor:[g multiplicationWithPrimaryTensor:pni
                                                     secondaryTensor:psc
                                                                name:nil]
                             name:nil];
    MPSGraphTensor *yP = [g complexTensorWithRealTensor:nPr
                                        imaginaryTensor:nPi
                                                   name:nil];

    MPSGraphTensorData *td_I =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE]
                                                shape:sh_d
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_Oi = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in2[VS_BASE]
                    shape:sh_o
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Pi = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in3[VS_BASE]
                    shape:sh_p
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Oo = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out0[VS_BASE]
                    shape:sh_o
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Po = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out1[VS_BASE]
                    shape:sh_p
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Oping = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:oping
                    shape:sh_o
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Opong = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:opong
                    shape:sh_o
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Pping = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:pping
                    shape:sh_p
                 dataType:MPSDataTypeComplexFloat32];
    MPSGraphTensorData *td_Ppong = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:ppong
                    shape:sh_p
                 dataType:MPSDataTypeComplexFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        if (st->epie_d.n_epochs == 1u) {
            BMVsOpticsStep *s0 = compile_opt_step(
                g, @{tO : td_Oi, tP : td_Pi, tI : td_I},
                @{yO : td_Oo, yP : td_Po}, opts[i], 1);
            if (!s0) continue;
            BMVsOpticsCand *cnd = [BMVsOpticsCand new];
            cnd.name = names[i];
            cnd.kind = OPT_CAND_MPSG;
            cnd.useExec = 1;
            cnd.optLevel = opts[i];
            cnd.singleStep = s0;
            cnd.ownedBufs = @[oping, opong, pping, ppong];
            [st->cands addObject:cnd];
        } else {
            BMVsOpticsStep *s_pre = compile_opt_step(
                g, @{tO : td_Oi, tP : td_Pi, tI : td_I},
                @{yO : td_Oping, yP : td_Pping}, opts[i], 1);
            BMVsOpticsStep *s_ev = clone_opt_step(
                s_pre, @{tO : td_Oping, tP : td_Pping, tI : td_I},
                @{yO : td_Opong, yP : td_Ppong});
            BMVsOpticsStep *s_od = clone_opt_step(
                s_pre, @{tO : td_Opong, tP : td_Ppong, tI : td_I},
                @{yO : td_Oping, yP : td_Pping});
            BMVsOpticsStep *s_pe = clone_opt_step(
                s_pre, @{tO : td_Oping, tP : td_Pping, tI : td_I},
                @{yO : td_Oo, yP : td_Po});
            BMVsOpticsStep *s_po = clone_opt_step(
                s_pre, @{tO : td_Opong, tP : td_Ppong, tI : td_I},
                @{yO : td_Oo, yP : td_Po});
            if (!s_pre || !s_ev || !s_od || !s_pe || !s_po) continue;
            BMVsOpticsCand *cnd = [BMVsOpticsCand new];
            cnd.name = names[i];
            cnd.kind = OPT_CAND_MPSG;
            cnd.useExec = 1;
            cnd.optLevel = opts[i];
            cnd.preStep = s_pre;
            cnd.iterEven = s_ev;
            cnd.iterOdd = s_od;
            cnd.postEven = s_pe;
            cnd.postOdd = s_po;
            cnd.nIterSteps = st->epie_d.n_epochs - 2u;
            cnd.ownedBufs = @[oping, opong, pping, ppong];
            [st->cands addObject:cnd];
        }
    }
}

static void add_mpsg_rt(opt_vs_state *st)
{
    const uint32_t nr = st->rt_d.n_rays, ns = st->rt_d.n_surfaces;
    // Unrolled MPSGraph allocates several [N] temporaries per surface; keep <= 2M rays
    if (nr > 2097152u) return;
    const bm_optics_surface *surfs =
        (const bm_optics_surface *)st->in1[VS_BASE].contents;

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *rin = [g placeholderWithShape:@[@(nr), @6]
                                         dataType:MPSDataTypeFloat32
                                             name:@"rays"];
    MPSGraphTensor *(^col)(NSInteger) = ^(NSInteger c) {
      return [g reshapeTensor:[g sliceTensor:rin dimension:1 start:c length:1 name:nil]
                    withShape:@[@(nr)]
                         name:nil];
    };
    MPSGraphTensor *x = col(0), *y = col(1), *z = col(2);
    MPSGraphTensor *dx = col(3), *dy = col(4), *dz = col(5);
    MPSGraphTensor *dl = [g
        squareRootWithTensor:
            [g additionWithPrimaryTensor:
                   [g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                                secondaryTensor:[g squareWithTensor:dy name:nil]
                                           name:nil]
                         secondaryTensor:[g squareWithTensor:dz name:nil]
                                    name:nil]
                        name:nil];
    dx = [g divisionWithPrimaryTensor:dx secondaryTensor:dl name:nil];
    dy = [g divisionWithPrimaryTensor:dy secondaryTensor:dl name:nil];
    dz = [g divisionWithPrimaryTensor:dz secondaryTensor:dl name:nil];

    MPSGraphTensor *opl = [g constantWithScalar:0.0
                                          shape:@[@(nr)]
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *st_u = [g constantWithScalar:0.0
                                           shape:@[@(nr)]
                                        dataType:MPSDataTypeUInt32];
    MPSGraphTensor *zero_f = [g constantWithScalar:0.0
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one_f = [g constantWithScalar:1.0
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor *two_f = [g constantWithScalar:2.0
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor *eps_f = [g constantWithScalar:1e-12
                                         dataType:MPSDataTypeFloat32];
    MPSGraphTensor *zero_u = [g constantWithScalar:0.0
                                          dataType:MPSDataTypeUInt32];
    MPSGraphTensor *one_u = [g constantWithScalar:1.0
                                         dataType:MPSDataTypeUInt32];
    MPSGraphTensor *two_u = [g constantWithScalar:2.0
                                         dataType:MPSDataTypeUInt32];
    MPSGraphTensor *three_u = [g constantWithScalar:3.0
                                           dataType:MPSDataTypeUInt32];

    float n_cur_s = st->rt_d.n_init;
    for (uint32_t j = 0u; j < ns; j++) {
        const bm_optics_surface *s = &surfs[j];
        float c = s->curvature, k = s->conic, kp1 = 1.0f + k;
        float a4 = s->a4, a6 = s->a6, a8 = s->a8, a10 = s->a10;
        int ha = (a4 != 0.0f || a6 != 0.0f || a8 != 0.0f || a10 != 0.0f);
        MPSGraphTensor *alive = [g equalWithPrimaryTensor:st_u
                                          secondaryTensor:zero_u
                                                     name:nil];
        MPSGraphTensor *t = nil;
        if (c == 0.0f && !ha) {
            MPSGraphTensor *safe_dz = [g
                selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:dz name:nil]
                                                          secondaryTensor:eps_f name:nil]
                      truePredicateTensor:dz
                     falsePredicateTensor:one_f
                                     name:nil];
            t = [g divisionWithPrimaryTensor:[g negativeWithTensor:z name:nil]
                             secondaryTensor:safe_dz
                                        name:nil];
        } else {
            MPSGraphTensor *tc = [g constantWithScalar:(double)c dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tkp1 = [g constantWithScalar:(double)kp1 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *Aq = [g multiplicationWithPrimaryTensor:tc
                secondaryTensor:[g additionWithPrimaryTensor:
                    [g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                                 secondaryTensor:[g squareWithTensor:dy name:nil] name:nil]
                    secondaryTensor:[g multiplicationWithPrimaryTensor:tkp1
                                                       secondaryTensor:[g squareWithTensor:dz name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *Bq = [g subtractionWithPrimaryTensor:dz
                secondaryTensor:[g multiplicationWithPrimaryTensor:tc
                    secondaryTensor:[g additionWithPrimaryTensor:
                        [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:dx name:nil]
                                     secondaryTensor:[g multiplicationWithPrimaryTensor:y secondaryTensor:dy name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:tkp1
                                                           secondaryTensor:[g multiplicationWithPrimaryTensor:z secondaryTensor:dz name:nil] name:nil] name:nil] name:nil] name:nil];
            MPSGraphTensor *Cq = [g subtractionWithPrimaryTensor:
                [g multiplicationWithPrimaryTensor:tc
                    secondaryTensor:[g additionWithPrimaryTensor:
                        [g additionWithPrimaryTensor:[g squareWithTensor:x name:nil]
                                     secondaryTensor:[g squareWithTensor:y name:nil] name:nil]
                        secondaryTensor:[g multiplicationWithPrimaryTensor:tkp1
                                                           secondaryTensor:[g squareWithTensor:z name:nil] name:nil] name:nil] name:nil]
                secondaryTensor:[g multiplicationWithPrimaryTensor:two_f secondaryTensor:z name:nil] name:nil];
            MPSGraphTensor *disc = [g subtractionWithPrimaryTensor:[g squareWithTensor:Bq name:nil]
                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:Aq secondaryTensor:Cq name:nil] name:nil];
            MPSGraphTensor *sd = [g squareRootWithTensor:[g maximumWithPrimaryTensor:disc secondaryTensor:zero_f name:nil] name:nil];
            MPSGraphTensor *s_sd = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:Bq secondaryTensor:zero_f name:nil]
                                            truePredicateTensor:sd
                                           falsePredicateTensor:[g negativeWithTensor:sd name:nil] name:nil];
            MPSGraphTensor *den = [g additionWithPrimaryTensor:Bq secondaryTensor:s_sd name:nil];
            MPSGraphTensor *safe_den = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:den name:nil] secondaryTensor:eps_f name:nil]
                                                truePredicateTensor:den
                                               falsePredicateTensor:one_f name:nil];
            t = [g divisionWithPrimaryTensor:Cq secondaryTensor:safe_den name:nil];
        }
        if (ha) {
            MPSGraphTensor *tc = [g constantWithScalar:(double)c dataType:MPSDataTypeFloat32];
            MPSGraphTensor *tkc2 = [g constantWithScalar:(double)(kp1 * c * c) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *thc = [g constantWithScalar:(double)(0.5f * c) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ta4 = [g constantWithScalar:(double)a4 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ta6 = [g constantWithScalar:(double)a6 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ta8 = [g constantWithScalar:(double)a8 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ta10 = [g constantWithScalar:(double)a10 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t2a4 = [g constantWithScalar:(double)(2.0f * a4) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t3a6 = [g constantWithScalar:(double)(3.0f * a6) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t4a8 = [g constantWithScalar:(double)(4.0f * a8) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *t5a10 = [g constantWithScalar:(double)(5.0f * a10) dataType:MPSDataTypeFloat32];
            for (int it = 0; it < 5; it++) {
                MPSGraphTensor *px = [g additionWithPrimaryTensor:x secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dx name:nil] name:nil];
                MPSGraphTensor *py = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dy name:nil] name:nil];
                MPSGraphTensor *pz = [g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dz name:nil] name:nil];
                MPSGraphTensor *r2 = [g additionWithPrimaryTensor:[g squareWithTensor:px name:nil] secondaryTensor:[g squareWithTensor:py name:nil] name:nil];
                MPSGraphTensor *gg = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:one_f secondaryTensor:[g multiplicationWithPrimaryTensor:tkc2 secondaryTensor:r2 name:nil] name:nil]
                                                 secondaryTensor:eps_f name:nil];
                MPSGraphTensor *sg = [g squareRootWithTensor:gg name:nil];
                MPSGraphTensor *r4 = [g squareWithTensor:r2 name:nil];
                MPSGraphTensor *poly = [g additionWithPrimaryTensor:ta4 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                    [g additionWithPrimaryTensor:ta6 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                        [g additionWithPrimaryTensor:ta8 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:ta10 name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
                MPSGraphTensor *zs = [g additionWithPrimaryTensor:
                    [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:tc secondaryTensor:r2 name:nil]
                                 secondaryTensor:[g additionWithPrimaryTensor:one_f secondaryTensor:sg name:nil] name:nil]
                    secondaryTensor:[g multiplicationWithPrimaryTensor:r4 secondaryTensor:poly name:nil] name:nil];
                MPSGraphTensor *f = [g subtractionWithPrimaryTensor:pz secondaryTensor:zs name:nil];
                MPSGraphTensor *dpoly = [g additionWithPrimaryTensor:t2a4 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                    [g additionWithPrimaryTensor:t3a6 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                        [g additionWithPrimaryTensor:t4a8 secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:t5a10 name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
                MPSGraphTensor *dzs = [g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:thc secondaryTensor:sg name:nil]
                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:dpoly name:nil] name:nil];
                MPSGraphTensor *dot = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:px secondaryTensor:dx name:nil]
                                                   secondaryTensor:[g multiplicationWithPrimaryTensor:py secondaryTensor:dy name:nil] name:nil];
                MPSGraphTensor *fp = [g subtractionWithPrimaryTensor:dz secondaryTensor:[g multiplicationWithPrimaryTensor:two_f secondaryTensor:[g multiplicationWithPrimaryTensor:dzs secondaryTensor:dot name:nil] name:nil] name:nil];
                MPSGraphTensor *sfp = [g selectWithPredicateTensor:[g greaterThanWithPrimaryTensor:[g absoluteWithTensor:fp name:nil] secondaryTensor:eps_f name:nil]
                                               truePredicateTensor:fp falsePredicateTensor:one_f name:nil];
                t = [g subtractionWithPrimaryTensor:t secondaryTensor:[g divisionWithPrimaryTensor:f secondaryTensor:sfp name:nil] name:nil];
            }
        }
        MPSGraphTensor *nx_ = [g additionWithPrimaryTensor:x secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dx name:nil] name:nil];
        MPSGraphTensor *ny_ = [g additionWithPrimaryTensor:y secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dy name:nil] name:nil];
        MPSGraphTensor *nz_ = [g additionWithPrimaryTensor:z secondaryTensor:[g multiplicationWithPrimaryTensor:t secondaryTensor:dz name:nil] name:nil];
        MPSGraphTensor *nopl = [g additionWithPrimaryTensor:opl secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)n_cur_s dataType:MPSDataTypeFloat32] secondaryTensor:t name:nil] name:nil];
        MPSGraphTensor *r2 = [g additionWithPrimaryTensor:[g squareWithTensor:nx_ name:nil] secondaryTensor:[g squareWithTensor:ny_ name:nil] name:nil];
        MPSGraphTensor *gg = [g subtractionWithPrimaryTensor:one_f secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)(kp1 * c * c) dataType:MPSDataTypeFloat32] secondaryTensor:r2 name:nil] name:nil];
        MPSGraphTensor *miss = [g lessThanOrEqualToWithPrimaryTensor:gg secondaryTensor:eps_f name:nil];
        MPSGraphTensor *adv = [g logicalANDWithPrimaryTensor:alive secondaryTensor:[g notWithTensor:miss name:nil] name:nil];
        x = [g selectWithPredicateTensor:adv truePredicateTensor:nx_ falsePredicateTensor:x name:nil];
        y = [g selectWithPredicateTensor:adv truePredicateTensor:ny_ falsePredicateTensor:y name:nil];
        z = [g selectWithPredicateTensor:adv truePredicateTensor:nz_ falsePredicateTensor:z name:nil];
        opl = [g selectWithPredicateTensor:adv truePredicateTensor:nopl falsePredicateTensor:opl name:nil];
        st_u = [g selectWithPredicateTensor:[g logicalANDWithPrimaryTensor:alive secondaryTensor:miss name:nil]
                        truePredicateTensor:three_u falsePredicateTensor:st_u name:nil];
        if (s->semi_ap > 0.0f) {
            MPSGraphTensor *vig = [g logicalANDWithPrimaryTensor:adv
                secondaryTensor:[g greaterThanWithPrimaryTensor:r2 secondaryTensor:[g constantWithScalar:(double)(s->semi_ap * s->semi_ap) dataType:MPSDataTypeFloat32] name:nil] name:nil];
            st_u = [g selectWithPredicateTensor:vig truePredicateTensor:one_u falsePredicateTensor:st_u name:nil];
        }
        MPSGraphTensor *still = [g equalWithPrimaryTensor:st_u secondaryTensor:zero_u name:nil];
        if (s->type != BM_OPTICS_SURF_STOP) {
            MPSGraphTensor *sg = [g squareRootWithTensor:[g maximumWithPrimaryTensor:gg secondaryTensor:eps_f name:nil] name:nil];
            MPSGraphTensor *dzs = [g divisionWithPrimaryTensor:[g constantWithScalar:(double)(0.5f * c) dataType:MPSDataTypeFloat32] secondaryTensor:sg name:nil];
            if (ha) {
                MPSGraphTensor *dpoly = [g additionWithPrimaryTensor:[g constantWithScalar:(double)(2.0f * a4) dataType:MPSDataTypeFloat32]
                    secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                        [g additionWithPrimaryTensor:[g constantWithScalar:(double)(3.0f * a6) dataType:MPSDataTypeFloat32]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:
                                [g additionWithPrimaryTensor:[g constantWithScalar:(double)(4.0f * a8) dataType:MPSDataTypeFloat32]
                                    secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:[g constantWithScalar:(double)(5.0f * a10) dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil] name:nil] name:nil];
                dzs = [g additionWithPrimaryTensor:dzs secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:dpoly name:nil] name:nil];
            }
            MPSGraphTensor *nxs = [g multiplicationWithPrimaryTensor:[g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:dzs name:nil] name:nil];
            MPSGraphTensor *nys = [g multiplicationWithPrimaryTensor:[g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:y secondaryTensor:dzs name:nil] name:nil];
            MPSGraphTensor *nzs = one_f;
            MPSGraphTensor *nl = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:nxs name:nil] secondaryTensor:[g squareWithTensor:nys name:nil] name:nil] secondaryTensor:one_f name:nil] name:nil];
            nxs = [g divisionWithPrimaryTensor:nxs secondaryTensor:nl name:nil];
            nys = [g divisionWithPrimaryTensor:nys secondaryTensor:nl name:nil];
            nzs = [g divisionWithPrimaryTensor:nzs secondaryTensor:nl name:nil];
            MPSGraphTensor *c1 = [g negativeWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:nxs name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:nys name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:nzs name:nil] name:nil] name:nil];
            MPSGraphTensor *flp = [g lessThanWithPrimaryTensor:c1 secondaryTensor:zero_f name:nil];
            nxs = [g selectWithPredicateTensor:flp truePredicateTensor:[g negativeWithTensor:nxs name:nil] falsePredicateTensor:nxs name:nil];
            nys = [g selectWithPredicateTensor:flp truePredicateTensor:[g negativeWithTensor:nys name:nil] falsePredicateTensor:nys name:nil];
            nzs = [g selectWithPredicateTensor:flp truePredicateTensor:[g negativeWithTensor:nzs name:nil] falsePredicateTensor:nzs name:nil];
            c1 = [g selectWithPredicateTensor:flp truePredicateTensor:[g negativeWithTensor:c1 name:nil] falsePredicateTensor:c1 name:nil];

            float eta_s = n_cur_s / s->n_after;
            MPSGraphTensor *eta = [g constantWithScalar:(double)eta_s dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cx = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:nzs name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:nys name:nil] name:nil];
            MPSGraphTensor *cy = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dz secondaryTensor:nxs name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:nzs name:nil] name:nil];
            MPSGraphTensor *cz = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:nys name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dy secondaryTensor:nxs name:nil] name:nil];
            MPSGraphTensor *s2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(double)(eta_s * eta_s) dataType:MPSDataTypeFloat32]
                secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:cx name:nil] secondaryTensor:[g squareWithTensor:cy name:nil] name:nil] secondaryTensor:[g squareWithTensor:cz name:nil] name:nil] name:nil];
            MPSGraphTensor *tir = [g logicalANDWithPrimaryTensor:still secondaryTensor:[g greaterThanWithPrimaryTensor:s2 secondaryTensor:one_f name:nil] name:nil];
            st_u = [g selectWithPredicateTensor:tir truePredicateTensor:two_u falsePredicateTensor:st_u name:nil];
            MPSGraphTensor *ok_r = [g equalWithPrimaryTensor:st_u secondaryTensor:zero_u name:nil];
            MPSGraphTensor *c2 = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:one_f secondaryTensor:s2 name:nil] secondaryTensor:zero_f name:nil] name:nil];
            MPSGraphTensor *coef = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eta secondaryTensor:c1 name:nil] secondaryTensor:c2 name:nil];
            MPSGraphTensor *ndx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eta secondaryTensor:dx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:coef secondaryTensor:nxs name:nil] name:nil];
            MPSGraphTensor *ndy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eta secondaryTensor:dy name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:coef secondaryTensor:nys name:nil] name:nil];
            MPSGraphTensor *ndz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eta secondaryTensor:dz name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:coef secondaryTensor:nzs name:nil] name:nil];
            MPSGraphTensor *ndl = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g squareWithTensor:ndx name:nil] secondaryTensor:[g squareWithTensor:ndy name:nil] name:nil] secondaryTensor:[g squareWithTensor:ndz name:nil] name:nil] name:nil];
            dx = [g selectWithPredicateTensor:ok_r truePredicateTensor:[g divisionWithPrimaryTensor:ndx secondaryTensor:ndl name:nil] falsePredicateTensor:dx name:nil];
            dy = [g selectWithPredicateTensor:ok_r truePredicateTensor:[g divisionWithPrimaryTensor:ndy secondaryTensor:ndl name:nil] falsePredicateTensor:dy name:nil];
            dz = [g selectWithPredicateTensor:ok_r truePredicateTensor:[g divisionWithPrimaryTensor:ndz secondaryTensor:ndl name:nil] falsePredicateTensor:dz name:nil];
        }
        n_cur_s = s->n_after;
        if (j + 1u < ns) {
            MPSGraphTensor *ok_z = [g equalWithPrimaryTensor:st_u secondaryTensor:zero_u name:nil];
            z = [g selectWithPredicateTensor:ok_z
                         truePredicateTensor:[g subtractionWithPrimaryTensor:z secondaryTensor:[g constantWithScalar:(double)s->thickness dataType:MPSDataTypeFloat32] name:nil]
                        falsePredicateTensor:z name:nil];
        }
    }
    MPSGraphTensor *copl = [g sliceTensor:opl dimension:0 start:(NSInteger)st->rt_d.chief_ray_idx length:1 name:nil];
    MPSGraphTensor *opd_raw = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:opl secondaryTensor:copl name:nil]
                                                 secondaryTensor:[g constantWithScalar:(st->rt_d.lambda > 0.0f ? 1.0 / (double)st->rt_d.lambda : 1.0) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *opd = [g selectWithPredicateTensor:[g equalWithPrimaryTensor:st_u secondaryTensor:zero_u name:nil]
                                   truePredicateTensor:opd_raw
                                  falsePredicateTensor:zero_f name:nil];
    MPSGraphTensor *rout = [g stackTensors:@[x, y, z, dx, dy, dz, opl, opd] axis:1 name:nil];

    MPSGraphTensorData *td_in = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE] shape:@[@(nr), @6] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_out = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE] shape:@[@(nr), @8] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_st = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out1[VS_BASE] shape:@[@(nr)] dataType:MPSDataTypeUInt32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    NSString *names[2] = {@"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 2; i++) {
        BMVsOpticsStep *step = compile_opt_step(g, @{rin : td_in}, @{rout : td_out, st_u : td_st}, opts[i], 1);
        if (step == nil) continue;
        BMVsOpticsCand *cnd = [BMVsOpticsCand new];
        cnd.name = names[i];
        cnd.kind = OPT_CAND_MPSG;
        cnd.useExec = 1;
        cnd.optLevel = opts[i];
        cnd.singleStep = step;
        [st->cands addObject:cnd];
    }
}

static void add_mpsg_zern(opt_vs_state *st)
{
    uint32_t B = st->zern_d.batch, ny = st->zern_d.ny, nx = st->zern_d.nx;
    uint32_t J = st->zern_d.n_modes;
    size_t hw = (size_t)ny * nx;
    double sum_a = 0.0, sum_a2 = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        double a = (double)st->tbl1[i];
        sum_a += a;
        sum_a2 += a * a;
    }
    double inv_s2 = 1.0 / (sum_a * sum_a);
    double inv_dc = 1.0 / ((double)hw * sum_a2 * inv_s2);

    NSData *d_zmat = [NSData dataWithBytes:st->tbl0 length:(size_t)J * hw * sizeof(float)];
    NSData *d_mask = [NSData dataWithBytes:st->tbl1 length:hw * sizeof(float)];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tc = [g placeholderWithShape:@[@(B), @(J)]
                                        dataType:MPSDataTypeFloat32
                                            name:@"coeffs"];
    MPSGraphTensor *tZ = [g constantWithData:d_zmat
                                       shape:@[@(J), @(hw)]
                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tM = [g constantWithData:d_mask
                                       shape:@[@1, @(ny), @(nx)]
                                    dataType:MPSDataTypeFloat32];
    MPSGraphTensor *w_flat = [g matrixMultiplicationWithPrimaryTensor:tc
                                                      secondaryTensor:tZ
                                                                 name:nil];
    MPSGraphTensor *ph = [g
        multiplicationWithPrimaryTensor:[g reshapeTensor:w_flat
                                               withShape:@[@(B), @(ny), @(nx)]
                                                    name:nil]
                        secondaryTensor:[g constantWithScalar:(2.0 * M_PI)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    MPSGraphTensor *re = [g multiplicationWithPrimaryTensor:[g cosWithTensor:ph name:nil]
                                            secondaryTensor:tM
                                                       name:nil];
    MPSGraphTensor *im = [g multiplicationWithPrimaryTensor:[g sinWithTensor:ph name:nil]
                                            secondaryTensor:tM
                                                       name:nil];
    MPSGraphTensor *pupil = [g complexTensorWithRealTensor:re
                                           imaginaryTensor:im
                                                      name:nil];
    MPSGraphFFTDescriptor *fd_f = [MPSGraphFFTDescriptor descriptor];
    fd_f.inverse = NO;
    fd_f.scalingMode = MPSGraphFFTScalingModeNone;
    MPSGraphTensor *F = [g fastFourierTransformWithTensor:pupil
                                                     axes:@[@1, @2]
                                               descriptor:fd_f
                                                     name:nil];
    MPSGraphTensor *Fr = [g realPartOfTensor:F name:nil];
    MPSGraphTensor *Fi = [g imaginaryPartOfTensor:F name:nil];
    MPSGraphTensor *psf_u = [g
        multiplicationWithPrimaryTensor:
            [g additionWithPrimaryTensor:[g squareWithTensor:Fr name:nil]
                         secondaryTensor:[g squareWithTensor:Fi name:nil]
                                    name:nil]
                        secondaryTensor:[g constantWithScalar:inv_s2
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    // Centered fftshift along axes 1 and 2
    NSInteger hy = (NSInteger)(ny >> 1u), hx = (NSInteger)(nx >> 1u);
    MPSGraphTensor *y0 = [g sliceTensor:psf_u dimension:1 start:0 length:hy name:nil];
    MPSGraphTensor *y1 = [g sliceTensor:psf_u dimension:1 start:hy length:hy name:nil];
    MPSGraphTensor *sy = [g concatTensors:@[y1, y0] dimension:1 name:nil];
    MPSGraphTensor *x0 = [g sliceTensor:sy dimension:2 start:0 length:hx name:nil];
    MPSGraphTensor *x1 = [g sliceTensor:sy dimension:2 start:hx length:hx name:nil];
    MPSGraphTensor *psf_c = [g concatTensors:@[x1, x0] dimension:2 name:nil];

    // MTF = |FFT(psf_u)| * inv_dc
    MPSGraphTensor *z0 = [g constantWithScalar:0.0
                                         shape:@[@(B), @(ny), @(nx)]
                                      dataType:MPSDataTypeFloat32];
    MPSGraphTensor *otf = [g
        fastFourierTransformWithTensor:[g complexTensorWithRealTensor:psf_u
                                                      imaginaryTensor:z0
                                                                 name:nil]
                                  axes:@[@1, @2]
                            descriptor:fd_f
                                  name:nil];
    MPSGraphTensor *or_ = [g realPartOfTensor:otf name:nil];
    MPSGraphTensor *oi_ = [g imaginaryPartOfTensor:otf name:nil];
    MPSGraphTensor *mtf = [g
        multiplicationWithPrimaryTensor:
            [g squareRootWithTensor:
                   [g additionWithPrimaryTensor:[g squareWithTensor:or_ name:nil]
                                secondaryTensor:[g squareWithTensor:oi_ name:nil]
                                           name:nil]
                               name:nil]
                        secondaryTensor:[g constantWithScalar:inv_dc
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];

    MPSGraphTensorData *td_in =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in0[VS_BASE]
                                                shape:@[@(B), @(J)]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_psf =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out0[VS_BASE]
                                                shape:@[@(B), @(ny), @(nx)]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mtf =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out1[VS_BASE]
                                                shape:@[@(B), @(ny), @(nx)]
                                             dataType:MPSDataTypeFloat32];
    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const int execs[4] = {0, 0, 1, 1};
    NSString *names[4] = {@"mpsg.L1", @"mpsg.L0", @"mpsg.exL1", @"mpsg.exL0"};
    for (int i = 0; i < 4; i++) {
        BMVsOpticsStep *step = compile_opt_step(
            g, @{tc : td_in}, @{psf_c : td_psf, mtf : td_mtf}, opts[i],
            execs[i]);
        if (step == nil) continue;
        BMVsOpticsCand *cnd = [BMVsOpticsCand new];
        cnd.name = names[i];
        cnd.kind = OPT_CAND_MPSG;
        cnd.useExec = execs[i];
        cnd.optLevel = opts[i];
        cnd.singleStep = step;
        [st->cands addObject:cnd];
    }
}

// ---------------------------------------------------------------------------
// Candidate Execution, Trials, Sampling & Verification
// ---------------------------------------------------------------------------

static bm_status run_ours_once(opt_vs_state *st)
{
    switch (st->which) {
    case OPT_VS_PROP_HETERO:
    case OPT_VS_PROP_GPU:
        return bm_gpu_optics_propagate_f32(
            st->ctx, &st->prop_d, (__bridge void *)st->in0[VS_OURS], NULL,
            (__bridge void *)st->out0[VS_OURS], NULL, NULL);
    case OPT_VS_PR_GPU:
        return bm_gpu_optics_phase_retrieve_f32(
            st->ctx, &st->pr_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS],
            (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->out0[VS_OURS], NULL, NULL, NULL);
    case OPT_VS_EPIE_GPU:
        return bm_gpu_optics_epie_f32(
            st->ctx, &st->epie_d, (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->in1[VS_OURS],
            (__bridge void *)st->in2[VS_OURS],
            (__bridge void *)st->in3[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL, NULL);
    case OPT_VS_RT_HETERO:
        return bm_gpu_optics_raytrace_f32(
            st->ctx, &st->rt_d, (__bridge void *)st->in1[VS_OURS],
            (__bridge void *)st->in0[VS_OURS],
            (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL);
    case OPT_VS_ZERN_HETERO:
        return bm_gpu_optics_zernike_psf_f32(
            st->ctx, &st->zern_d, (__bridge void *)st->in0[VS_OURS], NULL, NULL,
            NULL, NULL, (__bridge void *)st->out0[VS_OURS],
            (__bridge void *)st->out1[VS_OURS], NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(opt_vs_state *st, BMVsOpticsCand *cnd,
                               int use_event)
{
    if (cnd.kind == OPT_CAND_CPU10 || cnd.kind == OPT_CAND_CPU1T) {
        uint32_t parts = (cnd.kind == OPT_CAND_CPU10) ? OPT_VS_GCD_PARTS : 1u;
        switch (st->which) {
        case OPT_VS_PROP_HETERO:
        case OPT_VS_PROP_GPU:
            return run_cpu_prop(st, parts);
        case OPT_VS_PR_GPU:
            return run_cpu_pr(st, parts);
        case OPT_VS_EPIE_GPU:
            return run_cpu_epie(st, parts);
        case OPT_VS_RT_HETERO:
            return run_cpu_rt(st, parts);
        case OPT_VS_ZERN_HETERO:
            return run_cpu_zern(st, parts);
        }
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_opt_queue];
        if (mcb == nil) return BM_ERR_METAL;
        @try {
            if (cnd.singleStep != nil) {
                encode_opt_step(mcb, cnd.singleStep);
            } else {
                encode_opt_step(mcb, cnd.preStep);
                for (uint32_t s = 0u; s < cnd.nIterSteps; s++) {
                    encode_opt_step(mcb, (s & 1u) == 0u ? cnd.iterEven
                                                        : cnd.iterOdd);
                }
                encode_opt_step(mcb, (cnd.nIterSteps & 1u) == 0u
                                         ? cnd.postEven
                                         : cnd.postOdd);
            }
        } @catch (NSException *ex) {
            (void)ex;
            return BM_ERR_GPU;
        }
        return wait_cb_opt(mcb, use_event);
    }
}

static bm_status trial_cand(opt_vs_state *st, BMVsOpticsCand *cnd, int use_event,
                            double *med_ns)
{
    uint64_t t_start = bm_cpu_now_ns();
    for (int w = 0; w < 16; w++) {
        bm_status rs = run_base_cand(st, cnd, use_event);
        if (rs != BM_OK) return rs;
        if (w >= 1 && bm_cpu_now_ns() - t_start >= OPT_VS_TRIAL_WARM_NS) break;
    }
    double samples[OPT_VS_TRIAL_SAMPLES];
    for (int s = 0; s < OPT_VS_TRIAL_SAMPLES; s++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rs = run_base_cand(st, cnd, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rs != BM_OK) return rs;
        samples[s] = (double)(t1 - t0);
    }
    *med_ns = median_double(samples, OPT_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status opt_vs_sample(void *vstate, int side, uint32_t calls,
                               uint64_t *ns)
{
    opt_vs_state *st = (opt_vs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    if (side == VS_OURS) {
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rs = run_ours_once(st);
            if (rs != BM_OK) return rs;
        }
    } else {
        BMVsOpticsCand *win = st->cands[(NSUInteger)st->base_idx];
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status rs = run_base_cand(st, win, win.useEvent);
            if (rs != BM_OK) return rs;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void opt_vs_release(void *vstate)
{
    opt_vs_state *st = (opt_vs_state *)vstate;
    if (!st) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_optics_free(st->ctx);
        if (st->vdsp_setup != NULL) vDSP_destroy_fftsetup(st->vdsp_setup);
        free(st->cpu_ws);
        free(st->tbl0);
        free(st->tbl1);
        free(st->aux0);
        free(st->aux1);
        for (int i = 0; i < 2; i++) {
            st->in0[i] = nil;
            st->in1[i] = nil;
            st->in2[i] = nil;
            st->in3[i] = nil;
            st->out0[i] = nil;
            st->out1[i] = nil;
        }
        st->cands = nil;
    }
    free(st);
}

static int verify_side(opt_vs_state *st, int side, const double *ref0,
                       const double *ref1, const uint32_t *st_ref, char *txt,
                       size_t txt_sz)
{
    switch (st->which) {
    case OPT_VS_PROP_HETERO:
    case OPT_VS_PROP_GPU: {
        size_t n = (size_t)st->prop_d.batch * st->prop_d.ny * st->prop_d.nx * 2u;
        return check_f32_vs_f64((const float *)st->out0[side].contents, ref0, n,
                                st->tol, txt, txt_sz);
    }
    case OPT_VS_PR_GPU: {
        size_t n = (size_t)st->pr_d.batch * st->pr_d.ny * st->pr_d.nx * 2u;
        return check_f32_vs_f64((const float *)st->out0[side].contents, ref0, n,
                                st->tol, txt, txt_sz);
    }
    case OPT_VS_EPIE_GPU: {
        size_t no = (size_t)st->epie_d.obj_ny * st->epie_d.obj_nx * 2u;
        size_t np = (size_t)st->epie_d.probe_ny * st->epie_d.probe_nx * 2u;
        char t0[80] = "", t1[80] = "";
        int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, ref0,
                                   no, st->tol, t0, sizeof t0);
        int ok1 = check_f32_vs_f64((const float *)st->out1[side].contents, ref1,
                                   np, st->tol, t1, sizeof t1);
        snprintf(txt, txt_sz, "obj[%s] prb[%s]", t0, t1);
        return ok0 && ok1;
    }
    case OPT_VS_RT_HETERO: {
        size_t nr = st->rt_d.n_rays;
        const uint32_t *got_st = (const uint32_t *)st->out1[side].contents;
        size_t st_bad = 0u;
        for (size_t i = 0u; i < nr; i++) {
            if (got_st[i] != st_ref[i]) st_bad++;
        }
        char t0[120] = "";
        int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, ref0,
                                   nr * 8u, st->tol, t0, sizeof t0);
        if (st_bad > 0u) {
            snprintf(txt, txt_sz, "status mismatch %zu/%zu (%s)", st_bad, nr, t0);
            return 0;
        }
        snprintf(txt, txt_sz, "%s status=exact(%zu)", t0, nr);
        return ok0;
    }
    case OPT_VS_ZERN_HETERO: {
        size_t n = (size_t)st->zern_d.batch * st->zern_d.ny * st->zern_d.nx;
        char t0[80] = "", t1[80] = "";
        int ok0 = check_f32_vs_f64((const float *)st->out0[side].contents, ref0,
                                   n, st->tol, t0, sizeof t0);
        int ok1 = check_f32_vs_f64((const float *)st->out1[side].contents, ref1,
                                   n, st->tol, t1, sizeof t1);
        snprintf(txt, txt_sz, "psf[%s] mtf[%s]", t0, t1);
        return ok0 && ok1;
    }
    }
    return 0;
}

static void zero_side_outputs(opt_vs_state *st, int side)
{
    if (st->out0[side] != nil)
        memset(st->out0[side].contents, 0, st->out0[side].length);
    if (st->out1[side] != nil)
        memset(st->out1[side].contents, 0, st->out1[side].length);
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (6 Head-to-Head Cases)
// ---------------------------------------------------------------------------

bm_status vs_optics_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size)
{
    if (!request || !pair || !request->name) return BM_ERR_ARG;

    opt_vs_case which;
    int want_dims = 0;
    bm_optics_mode mode = BM_OPTICS_GPU;
    if (strcmp(request->name, "optics.hetero.propagate.f32") == 0) {
        which = OPT_VS_PROP_HETERO;
        want_dims = 3;
        mode = BM_OPTICS_HETERO;
    } else if (strcmp(request->name, "gpu.optics.propagate.f32") == 0) {
        which = OPT_VS_PROP_GPU;
        want_dims = 3;
        mode = BM_OPTICS_GPU;
    } else if (strcmp(request->name, "gpu.optics.phase_retrieve.f32") == 0) {
        which = OPT_VS_PR_GPU;
        want_dims = 4;
        mode = BM_OPTICS_GPU;
    } else if (strcmp(request->name, "gpu.optics.epie.f32") == 0) {
        which = OPT_VS_EPIE_GPU;
        want_dims = 4;
        mode = BM_OPTICS_GPU;
    } else if (strcmp(request->name, "optics.hetero.raytrace.f32") == 0) {
        which = OPT_VS_RT_HETERO;
        want_dims = 2;
        mode = BM_OPTICS_HETERO;
    } else if (strcmp(request->name, "optics.hetero.zernike_psf.f32") == 0) {
        which = OPT_VS_ZERN_HETERO;
        want_dims = 4;
        mode = BM_OPTICS_HETERO;
    } else {
        snprintf(message, message_size, "unknown optics case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != want_dims) {
        snprintf(message, message_size, "%s expects %d dimensions, got %d",
                 request->name, want_dims, request->dim_count);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < want_dims; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size,
                     "%s dimension %d out of uint32 range", request->name, i);
            return BM_ERR_RANGE;
        }
    }

    @autoreleasepool {
        bm_status status = open_opt_metal(message, message_size);
        if (status != BM_OK) return status;

        opt_vs_state *st = (opt_vs_state *)calloc(1u, sizeof(opt_vs_state));
        if (!st) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        st->which = which;
        st->corrupt = request->corrupt;
        st->calls = 1u;
        st->tol = 1e-4;
        st->cands = [NSMutableArray new];

        double ideal_bytes = 0.0, ideal_flops = 0.0;
        size_t est_mem = 0u;
        uint64_t rng = 0x51460B71C5A1D3E7ull;

        if (which == OPT_VS_PROP_HETERO || which == OPT_VS_PROP_GPU) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            st->prop_d = (bm_optics_propagate_desc){
                .batch = B,
                .ny = ny,
                .nx = nx,
                .method = BM_OPTICS_PROP_ASM,
                .dx = 8e-6f,
                .dy = 8e-6f,
                .lambda = 532e-9f,
                .z = 0.025f,
                .flags = 0u};
            status = bm_optics_propagate_desc_check(&st->prop_d);
            if (status != BM_OK) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: invalid B x H x W (%ux%ux%u)", request->name, B,
                         ny, nx);
                return BM_ERR_RANGE;
            }
            size_t elems = 0u, fbytes = 0u, hw = (size_t)ny * nx;
            if (mul_sz_ovf(B, hw, &elems) || mul_sz_ovf(elems, 8u, &fbytes) ||
                mul_sz_ovf(fbytes, 8u, &est_mem) ||
                est_mem > OPT_VS_MAX_MEM_BYTES) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: size exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_opt_shared(fbytes);
                st->out0[s] = new_opt_shared(fbytes);
                if (!st->in0[s] || !st->out0[s]) {
                    opt_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *ui = (float *)st->in0[VS_OURS].contents;
            for (uint32_t b = 0u; b < B; b++) {
                double cx = 0.5 * nx + 2.0 * ((double)b - 0.5 * B);
                double cy = 0.5 * ny;
                for (uint32_t y = 0u; y < ny; y++) {
                    double dy = ((double)y - cy) / (0.18 * ny);
                    for (uint32_t x = 0u; x < nx; x++) {
                        double dx = ((double)x - cx) / (0.18 * nx);
                        double amp = exp(-(dx * dx + dy * dy)) *
                                     (0.8 + 0.2 * rng_u01(&rng));
                        double ph = 1.5 * dx * dy + 0.4 * (rng_u01(&rng) - 0.5);
                        size_t i = (size_t)b * hw + (size_t)y * nx + x;
                        ui[2u * i] = (float)(amp * cos(ph));
                        ui[2u * i + 1u] = (float)(amp * sin(ph));
                    }
                }
            }
            memcpy(st->in0[VS_BASE].contents, ui, fbytes);

            double *hr_d = (double *)malloc(hw * sizeof(double));
            double *hi_d = (double *)malloc(hw * sizeof(double));
            st->tbl0 = (float *)malloc(hw * sizeof(float));
            st->tbl1 = (float *)malloc(hw * sizeof(float));
            if (!hr_d || !hi_d || !st->tbl0 || !st->tbl1) {
                free(hr_d); free(hi_d); opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            compute_asm_h_d(&st->prop_d, hr_d, hi_d);
            for (size_t i = 0u; i < hw; i++) {
                st->tbl0[i] = (float)hr_d[i];
                st->tbl1[i] = (float)hi_d[i];
            }
            free(hr_d); free(hi_d);

            uint32_t lgx = (uint32_t)__builtin_ctz(nx);
            uint32_t lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg_max, kFFTRadix2);
            st->cpu_ws_stride = 2u * hw + 16u;
            st->cpu_ws = (float *)malloc(OPT_VS_GCD_PARTS * st->cpu_ws_stride *
                                         sizeof(float));
            if (!st->vdsp_setup || !st->cpu_ws) {
                opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            ideal_bytes = 2.0 * (double)fbytes;
            ideal_flops = (double)B * (double)hw *
                          (10.0 * log2((double)hw) + 12.0);
        } else if (which == OPT_VS_PR_GPU) {
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t iters = (uint32_t)request->dims[3];
            st->pr_d = (bm_optics_phase_retrieve_desc){
                .batch = B,
                .ny = ny,
                .nx = nx,
                .n_iters = iters,
                .method = BM_OPTICS_PR_GS,
                .beta = 0.0f,
                .flags = 0u};
            status = bm_optics_phase_retrieve_desc_check(&st->pr_d);
            if (status != BM_OK) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: invalid B x H x W x Iters (%ux%ux%ux%u)",
                         request->name, B, ny, nx, iters);
                return BM_ERR_RANGE;
            }
            size_t hw = (size_t)ny * nx, elems = 0u, cbytes = 0u, rbytes = 0u;
            if (mul_sz_ovf(B, hw, &elems) || mul_sz_ovf(elems, 8u, &cbytes) ||
                mul_sz_ovf(elems, 4u, &rbytes) ||
                mul_sz_ovf(cbytes, 10u, &est_mem) ||
                est_mem > OPT_VS_MAX_MEM_BYTES) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: size exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_opt_shared(cbytes);
                st->in1[s] = new_opt_shared(rbytes);
                st->in2[s] = new_opt_shared(rbytes);
                st->out0[s] = new_opt_shared(cbytes);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->out0[s]) {
                    opt_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            // Synthesize physically consistent holographic targets
            uint32_t lgx = (uint32_t)__builtin_ctz(nx);
            uint32_t lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg_max, kFFTRadix2);
            st->cpu_ws_stride = 2u * hw + 16u;
            st->cpu_ws = (float *)malloc(OPT_VS_GCD_PARTS * st->cpu_ws_stride *
                                         sizeof(float));
            FFTSetupD setup_d = vDSP_create_fftsetupD(st->vdsp_lg_max, kFFTRadix2);
            double *tr = (double *)malloc(hw * sizeof(double));
            double *ti = (double *)malloc(hw * sizeof(double));
            if (!st->vdsp_setup || !st->cpu_ws || !setup_d || !tr || !ti) {
                if (setup_d) vDSP_destroy_fftsetupD(setup_d);
                free(tr); free(ti); opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            float *u0 = (float *)st->in0[VS_OURS].contents;
            float *ta = (float *)st->in1[VS_OURS].contents;
            float *oc = (float *)st->in2[VS_OURS].contents;
            double inv_s = 1.0 / sqrt((double)hw);
            DSPDoubleSplitComplex scd = {tr, ti};
            for (uint32_t b = 0u; b < B; b++) {
                double f1 = 1.0 + 0.2 * (double)(b % 5u);
                for (uint32_t y = 0u; y < ny; y++) {
                    double yy = ((double)y - 0.5 * ny) / (0.3 * ny);
                    for (uint32_t x = 0u; x < nx; x++) {
                        double xx = ((double)x - 0.5 * nx) / (0.3 * nx);
                        double r2 = xx * xx + yy * yy;
                        size_t i = (size_t)y * nx + x;
                        size_t gi = (size_t)b * hw + i;
                        double a = (r2 <= 1.0) ? (0.6 + 0.4 * exp(-r2)) : 0.05;
                        double ph = f1 * (xx * xx - yy * yy) + 0.7 * xx * yy;
                        oc[gi] = (float)a;
                        tr[i] = a * cos(ph);
                        ti[i] = a * sin(ph);
                        double ph0 = ph + 0.35 * (rng_u01(&rng) - 0.5);
                        u0[2u * gi] = (float)(a * cos(ph0));
                        u0[2u * gi + 1u] = (float)(a * sin(ph0));
                    }
                }
                vDSP_fft2d_zipD(setup_d, &scd, 1, 0, lgx, lgy,
                                kFFTDirection_Forward);
                for (size_t i = 0u; i < hw; i++) {
                    ta[(size_t)b * hw + i] =
                        (float)(hypot(tr[i], ti[i]) * inv_s);
                }
            }
            vDSP_destroy_fftsetupD(setup_d);
            free(tr); free(ti);
            memcpy(st->in0[VS_BASE].contents, u0, cbytes);
            memcpy(st->in1[VS_BASE].contents, ta, rbytes);
            memcpy(st->in2[VS_BASE].contents, oc, rbytes);

            ideal_bytes = (double)(2u * cbytes + 2u * rbytes);
            ideal_flops = (double)B * (double)iters * (double)hw *
                          (10.0 * log2((double)hw) + 18.0);
        } else if (which == OPT_VS_EPIE_GPU) {
            uint32_t npos = (uint32_t)request->dims[0];
            uint32_t py = (uint32_t)request->dims[1];
            uint32_t px = (uint32_t)request->dims[2];
            uint32_t epochs = (uint32_t)request->dims[3];
            if (!is_pow2_u32(py) || !is_pow2_u32(px) ||
                py < BM_OPTICS_MIN_FFT || px < BM_OPTICS_MIN_FFT ||
                py > BM_OPTICS_MAX_EPIE_PROBE || px > BM_OPTICS_MAX_EPIE_PROBE ||
                npos == 0u || npos > BM_OPTICS_MAX_POSITIONS ||
                epochs == 0u || epochs > BM_OPTICS_MAX_EPOCHS) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: invalid N_pos x H_p x W_p x Epochs",
                         request->name);
                return BM_ERR_RANGE;
            }
            uint32_t gx = (uint32_t)ceil(sqrt((double)npos));
            if (gx == 0u) gx = 1u;
            uint32_t gy = (npos + gx - 1u) / gx;
            uint32_t step_x = px / 4u;
            if (step_x == 0u) step_x = 1u;
            uint32_t step_y = py / 4u;
            if (step_y == 0u) step_y = 1u;
            while (gx > 1u && px + (gx - 1u) * step_x > BM_OPTICS_MAX_EPIE_OBJ &&
                   step_x > 1u) {
                step_x >>= 1u;
            }
            while (gy > 1u && py + (gy - 1u) * step_y > BM_OPTICS_MAX_EPIE_OBJ &&
                   step_y > 1u) {
                step_y >>= 1u;
            }
            uint32_t ox = px + (gx - 1u) * step_x;
            uint32_t oy = py + (gy - 1u) * step_y;
            st->epie_d = (bm_optics_epie_desc){.obj_ny = oy,
                                               .obj_nx = ox,
                                               .probe_ny = py,
                                               .probe_nx = px,
                                               .n_pos = npos,
                                               .n_epochs = epochs,
                                               .mini_batch = 0u,
                                               .alpha = 1.0f,
                                               .beta = 0.8f,
                                               .reg_obj = 0.15f,
                                               .reg_probe = 0.15f,
                                               .eps = 1e-6f,
                                               .flags = 0u};
            status = bm_optics_epie_desc_check(&st->epie_d);
            if (status != BM_OK) {
                opt_vs_release(st);
                snprintf(message, message_size, "%s: invalid ePIE dimensions",
                         request->name);
                return BM_ERR_RANGE;
            }
            size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;
            size_t dbytes = 0u, obytes = 0u, pbytes = 0u, posbytes = 0u;
            if (mul_sz_ovf(npos, phw * 4u, &dbytes) ||
                mul_sz_ovf(ohw, 8u, &obytes) || mul_sz_ovf(phw, 8u, &pbytes) ||
                mul_sz_ovf(npos, 8u, &posbytes) ||
                mul_sz_ovf(dbytes, 10u, &est_mem) ||
                est_mem > OPT_VS_MAX_MEM_BYTES) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: size exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_opt_shared(dbytes);
                st->in1[s] = new_opt_shared(posbytes);
                st->in2[s] = new_opt_shared(obytes);
                st->in3[s] = new_opt_shared(pbytes);
                st->out0[s] = new_opt_shared(obytes);
                st->out1[s] = new_opt_shared(pbytes);
                if (!st->in0[s] || !st->in1[s] || !st->in2[s] || !st->in3[s] ||
                    !st->out0[s] || !st->out1[s]) {
                    opt_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            uint32_t *pos = (uint32_t *)st->in1[VS_OURS].contents;
            for (uint32_t k = 0u; k < npos; k++) {
                pos[2u * k] = (k % gx) * step_x;
                pos[2u * k + 1u] = (k / gx) * step_y;
            }
            float *oi = (float *)st->in2[VS_OURS].contents;
            float *pi = (float *)st->in3[VS_OURS].contents;
            double *ot_r = (double *)malloc(ohw * sizeof(double));
            double *ot_i = (double *)malloc(ohw * sizeof(double));
            double *pt_r = (double *)malloc(phw * sizeof(double));
            double *pt_i = (double *)malloc(phw * sizeof(double));
            uint32_t lgx = (uint32_t)__builtin_ctz(px);
            uint32_t lgy = (uint32_t)__builtin_ctz(py);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg_max, kFFTRadix2);
            FFTSetupD setup_d = vDSP_create_fftsetupD(st->vdsp_lg_max, kFFTRadix2);
            st->aux0 = (float *)malloc((5u * ohw + 5u * phw) * sizeof(float));
            st->aux1 = (float *)malloc(2u * (size_t)npos * phw * sizeof(float));
            if (!ot_r || !ot_i || !pt_r || !pt_i || !st->vdsp_setup ||
                !setup_d || !st->aux0 || !st->aux1) {
                if (setup_d) vDSP_destroy_fftsetupD(setup_d);
                free(ot_r); free(ot_i); free(pt_r); free(pt_i);
                opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t y = 0u; y < oy; y++) {
                double yy = ((double)y - 0.5 * oy) / (0.25 * oy);
                for (uint32_t x = 0u; x < ox; x++) {
                    double xx = ((double)x - 0.5 * ox) / (0.25 * ox);
                    size_t i = (size_t)y * ox + x;
                    double a = 0.65 + 0.3 * cos(1.6 * xx) * sin(1.4 * yy);
                    double ph = 0.7 * sin(2.0 * xx + 1.2 * yy);
                    ot_r[i] = a * cos(ph);
                    ot_i[i] = a * sin(ph);
                    oi[2u * i] = 0.9f;
                    oi[2u * i + 1u] = 0.0f;
                }
            }
            for (uint32_t y = 0u; y < py; y++) {
                double yy = ((double)y - 0.5 * py) / (0.25 * py);
                for (uint32_t x = 0u; x < px; x++) {
                    double xx = ((double)x - 0.5 * px) / (0.25 * px);
                    double r2 = xx * xx + yy * yy;
                    size_t i = (size_t)y * px + x;
                    double a = exp(-0.5 * r2);
                    pt_r[i] = a * cos(0.2 * r2);
                    pt_i[i] = a * sin(0.2 * r2);
                    pi[2u * i] = (float)exp(-0.45 * r2);
                    pi[2u * i + 1u] = 0.0f;
                }
            }
            float *di_buf = (float *)st->in0[VS_OURS].contents;
            double inv_s = 1.0 / sqrt((double)phw);
            _Atomic int syn_oom = 0;
            _Atomic int *syn_oom_p = &syn_oom;
            uint32_t p_syn = npos < OPT_VS_GCD_PARTS ? npos : OPT_VS_GCD_PARTS;
            dispatch_apply(p_syn,
                           dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                           ^(size_t tid) {
                             double *dr = (double *)malloc(phw * sizeof(double));
                             double *di = (double *)malloc(phw * sizeof(double));
                             if (!dr || !di) {
                                 atomic_store(syn_oom_p, 1);
                                 free(dr);
                                 free(di);
                                 return;
                             }
                             DSPDoubleSplitComplex sc = {dr, di};
                             uint32_t k0 = (uint32_t)((uint64_t)npos * tid / p_syn);
                             uint32_t k1 = (uint32_t)((uint64_t)npos * (tid + 1u) / p_syn);
                             for (uint32_t k = k0; k < k1; k++) {
                                 uint32_t xk = pos[2u * k], yk = pos[2u * k + 1u];
                                 for (uint32_t ry = 0u; ry < py; ry++) {
                                     for (uint32_t rx = 0u; rx < px; rx++) {
                                         size_t o_i = (size_t)(yk + ry) * ox + xk + rx;
                                         size_t p_i = (size_t)ry * px + rx;
                                         dr[p_i] = pt_r[p_i] * ot_r[o_i] -
                                                   pt_i[p_i] * ot_i[o_i];
                                         di[p_i] = pt_r[p_i] * ot_i[o_i] +
                                                   pt_i[p_i] * ot_r[o_i];
                                     }
                                 }
                                 vDSP_fft2d_zipD(setup_d, &sc, 1, 0, lgx, lgy,
                                                 kFFTDirection_Forward);
                                 float *outk = di_buf + (size_t)k * phw;
                                 for (size_t i = 0u; i < phw; i++) {
                                     double vr = dr[i] * inv_s, vi = di[i] * inv_s;
                                     outk[i] = (float)(vr * vr + vi * vi);
                                 }
                             }
                             free(dr); free(di);
                           });
            vDSP_destroy_fftsetupD(setup_d);
            free(ot_r); free(ot_i); free(pt_r); free(pt_i);
            if (atomic_load(&syn_oom)) {
                opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            memcpy(st->in0[VS_BASE].contents, di_buf, dbytes);
            memcpy(st->in1[VS_BASE].contents, pos, posbytes);
            memcpy(st->in2[VS_BASE].contents, oi, obytes);
            memcpy(st->in3[VS_BASE].contents, pi, pbytes);

            ideal_bytes = (double)(dbytes + 2u * obytes + 2u * pbytes);
            ideal_flops = (double)epochs * (double)npos * (double)phw *
                          (10.0 * log2((double)phw) + 36.0);
        } else if (which == OPT_VS_RT_HETERO) {
            uint32_t nr = (uint32_t)request->dims[0];
            uint32_t ns = (uint32_t)request->dims[1];
            st->rt_d = (bm_optics_raytrace_desc){.n_rays = nr,
                                                 .n_surfaces = ns,
                                                 .chief_ray_idx = 0u,
                                                 .n_init = 1.0f,
                                                 .lambda = 5e-4f,
                                                 .flags = 0u};
            status = bm_optics_raytrace_desc_check(&st->rt_d);
            if (status != BM_OK) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: invalid N_rays x N_surfaces (%ux%u)",
                         request->name, nr, ns);
                return BM_ERR_RANGE;
            }
            size_t inb = 0u, outb = 0u, stb = 0u, sb = 0u;
            if (mul_sz_ovf(nr, 24u, &inb) || mul_sz_ovf(nr, 32u, &outb) ||
                mul_sz_ovf(nr, 4u, &stb) ||
                mul_sz_ovf(ns, sizeof(bm_optics_surface), &sb) ||
                mul_sz_ovf(outb, 6u, &est_mem) ||
                est_mem > OPT_VS_MAX_MEM_BYTES) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: size exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_opt_shared(inb);
                st->in1[s] = new_opt_shared(sb);
                st->out0[s] = new_opt_shared(outb);
                st->out1[s] = new_opt_shared(stb);
                if (!st->in0[s] || !st->in1[s] || !st->out0[s] || !st->out1[s]) {
                    opt_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            // Build multi-element even-asphere lens prescription (alternating glass/air)
            bm_optics_surface *sf =
                (bm_optics_surface *)st->in1[VS_OURS].contents;
            for (uint32_t j = 0u; j < ns; j++) {
                memset(&sf[j], 0, sizeof(bm_optics_surface));
                if (j + 1u == ns) {
                    sf[j].curvature = 0.0f;
                    sf[j].thickness = 0.0f;
                    sf[j].n_after = 1.0f;
                    sf[j].semi_ap = 0.0f;
                    sf[j].type = BM_OPTICS_SURF_STOP;
                } else {
                    int entering = ((j & 1u) == 0u);
                    sf[j].curvature = entering ? 0.012f : -0.010f;
                    sf[j].conic = entering ? -0.45f : 0.15f;
                    sf[j].a4 = entering ? 8.0e-7f : -5.0e-7f;
                    sf[j].a6 = entering ? -1.5e-10f : 1.0e-10f;
                    sf[j].a8 = 1.0e-14f;
                    sf[j].a10 = -1.0e-18f;
                    sf[j].thickness = entering ? 6.0f : 4.0f;
                    sf[j].n_after = entering ? (1.52f + 0.03f * (float)(j % 4u))
                                             : 1.0f;
                    sf[j].semi_ap = 16.0f;
                    sf[j].type = BM_OPTICS_SURF_REFRACT;
                }
            }
            float *rin = (float *)st->in0[VS_OURS].contents;
            // Chief ray 0: on-axis
            rin[0] = 0.0f; rin[1] = 0.0f; rin[2] = -5.0f;
            rin[3] = 0.0f; rin[4] = 0.0f; rin[5] = 1.0f;
            for (uint32_t r = 1u; r < nr; r++) {
                double rx = (rng_u01(&rng) - 0.5) * 18.0;
                double ry = (rng_u01(&rng) - 0.5) * 18.0;
                double dx = (rng_u01(&rng) - 0.5) * 0.12;
                double dy = (rng_u01(&rng) - 0.5) * 0.12;
                rin[(size_t)r * 6u + 0u] = (float)rx;
                rin[(size_t)r * 6u + 1u] = (float)ry;
                rin[(size_t)r * 6u + 2u] = -5.0f;
                rin[(size_t)r * 6u + 3u] = (float)dx;
                rin[(size_t)r * 6u + 4u] = (float)dy;
                rin[(size_t)r * 6u + 5u] = 1.0f;
            }
            memcpy(st->in0[VS_BASE].contents, rin, inb);
            memcpy(st->in1[VS_BASE].contents, sf, sb);
            ideal_bytes = (double)(inb + outb + stb);
            ideal_flops = (double)nr * (double)ns * 120.0;
        } else { // OPT_VS_ZERN_HETERO
            uint32_t B = (uint32_t)request->dims[0];
            uint32_t ny = (uint32_t)request->dims[1];
            uint32_t nx = (uint32_t)request->dims[2];
            uint32_t J = (uint32_t)request->dims[3];
            st->zern_d = (bm_optics_zernike_desc){
                .batch = B,
                .ny = ny,
                .nx = nx,
                .n_modes = J,
                .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                .pupil_radius = 0.5f,
                .flags = 0u};
            status = bm_optics_zernike_desc_check(&st->zern_d);
            if (status != BM_OK) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: invalid B x H x W x J (%ux%ux%ux%u)",
                         request->name, B, ny, nx, J);
                return BM_ERR_RANGE;
            }
            size_t hw = (size_t)ny * nx, cbytes = 0u, fbytes = 0u, zbytes = 0u;
            size_t fb6 = 0u, zb2 = 0u;
            if (mul_sz_ovf(B, (size_t)J * 4u, &cbytes) ||
                mul_sz_ovf(B, hw * 4u, &fbytes) ||
                mul_sz_ovf(J, hw * 4u, &zbytes) ||
                mul_sz_ovf(fbytes, 6u, &fb6) ||
                mul_sz_ovf(zbytes, 2u, &zb2) ||
                add_sz_ovf(fb6, zb2, &est_mem) ||
                est_mem > OPT_VS_MAX_MEM_BYTES) {
                opt_vs_release(st);
                snprintf(message, message_size,
                         "%s: size exceeds 6 GiB memory cap", request->name);
                return BM_ERR_RANGE;
            }
            for (int s = 0; s < 2; s++) {
                st->in0[s] = new_opt_shared(cbytes);
                st->out0[s] = new_opt_shared(fbytes);
                st->out1[s] = new_opt_shared(fbytes);
                if (!st->in0[s] || !st->out0[s] || !st->out1[s]) {
                    opt_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            float *ci = (float *)st->in0[VS_OURS].contents;
            for (size_t i = 0u; i < (size_t)B * J; i++) {
                ci[i] = (float)((rng_u01(&rng) - 0.5) * 0.12);
            }
            memcpy(st->in0[VS_BASE].contents, ci, cbytes);

            // Precompute exact Noll Zernike basis matrix Z [J x hw] & pupil mask
            // for Apple Accelerate cblas_sgemm and MPSGraph GEMM baselines.
            st->tbl0 = (float *)malloc(zbytes);
            st->tbl1 = (float *)malloc(hw * sizeof(float));
            st->aux0 = (float *)malloc(fbytes);
            uint32_t lgx = (uint32_t)__builtin_ctz(nx);
            uint32_t lgy = (uint32_t)__builtin_ctz(ny);
            st->vdsp_lg_max = lgx > lgy ? lgx : lgy;
            st->vdsp_setup = vDSP_create_fftsetup(st->vdsp_lg_max, kFFTRadix2);
            st->cpu_ws_stride = 2u * hw + 16u;
            st->cpu_ws = (float *)malloc(OPT_VS_GCD_PARTS * st->cpu_ws_stride *
                                         sizeof(float));
            if (!st->tbl0 || !st->tbl1 || !st->aux0 || !st->vdsp_setup ||
                !st->cpu_ws) {
                opt_vs_release(st);
                return BM_ERR_MEMORY;
            }
            const double hx = 0.5 * (double)nx - 0.5;
            const double hy = 0.5 * (double)ny - 0.5;
            const double R = (double)st->zern_d.pupil_radius *
                             (double)(nx < ny ? nx : ny) * 0.5;
            const double inv_r = 1.0 / R;
            for (uint32_t y = 0u; y < ny; y++) {
                float yc = ((float)y - (float)hy) * (float)inv_r;
                for (uint32_t x = 0u; x < nx; x++) {
                    float xc = ((float)x - (float)hx) * (float)inv_r;
                    size_t i = (size_t)y * nx + x;
                    int in_p = (fmaf(xc, xc, yc * yc) <= 1.0f);
                    st->tbl1[i] = in_p ? 1.0f : 0.0f;
                    for (uint32_t j = 0u; j < J; j++) {
                        st->tbl0[(size_t)j * hw + i] =
                            in_p ? bm_optics_zernike_eval_f32(j + 1u, xc, yc)
                                 : 0.0f;
                    }
                }
            }
            ideal_bytes = (double)(cbytes + 2u * fbytes);
            ideal_flops = (double)B * (double)hw *
                          (2.0 * (double)J + 10.0 * log2((double)hw) + 16.0);
        }

        // Create baremetal optics context
        status = bm_gpu_optics_create((__bridge void *)g_opt_dev,
                                      (__bridge void *)g_opt_queue, mode,
                                      &st->ctx, message, message_size);
        if (status != BM_OK) {
            opt_vs_release(st);
            return status;
        }

        // Register Apple CPU (10-core GCD Accelerate/scalar) + MPSGraph candidates
        {
            BMVsOpticsCand *c10 = [BMVsOpticsCand new];
            c10.name = (which == OPT_VS_RT_HETERO)
                           ? @"gcd.10T"
                           : (which == OPT_VS_ZERN_HETERO ? @"accel.10T"
                                                          : @"vdsp.10T");
            c10.kind = OPT_CAND_CPU10;
            [st->cands addObject:c10];
        }
        switch (which) {
        case OPT_VS_PROP_HETERO:
        case OPT_VS_PROP_GPU:
            add_mpsg_prop(st);
            break;
        case OPT_VS_PR_GPU:
            add_mpsg_pr(st);
            break;
        case OPT_VS_EPIE_GPU:
            add_mpsg_epie(st);
            break;
        case OPT_VS_RT_HETERO:
            add_mpsg_rt(st);
            break;
        case OPT_VS_ZERN_HETERO:
            add_mpsg_zern(st);
            break;
        }

        // Compute independent pure-double reference ONCE before timing
        double *ref0 = NULL, *ref1 = NULL;
        uint32_t *st_ref = NULL;
        int ref_ok = 0;
        switch (which) {
        case OPT_VS_PROP_HETERO:
        case OPT_VS_PROP_GPU:
            ref0 = compute_ref_prop_d(
                &st->prop_d, (const float *)st->in0[VS_OURS].contents);
            ref_ok = (ref0 != NULL);
            break;
        case OPT_VS_PR_GPU:
            ref0 = compute_ref_pr_d(
                &st->pr_d, (const float *)st->in0[VS_OURS].contents,
                (const float *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents);
            ref_ok = (ref0 != NULL);
            break;
        case OPT_VS_EPIE_GPU:
            ref_ok = compute_ref_epie_d(
                &st->epie_d, (const float *)st->in0[VS_OURS].contents,
                (const uint32_t *)st->in1[VS_OURS].contents,
                (const float *)st->in2[VS_OURS].contents,
                (const float *)st->in3[VS_OURS].contents, &ref0, &ref1);
            break;
        case OPT_VS_RT_HETERO:
            ref_ok = compute_ref_rt_d(
                &st->rt_d, (const bm_optics_surface *)st->in1[VS_OURS].contents,
                (const float *)st->in0[VS_OURS].contents, &ref0, &st_ref);
            break;
        case OPT_VS_ZERN_HETERO:
            ref_ok = compute_ref_zern_d(
                &st->zern_d, (const float *)st->in0[VS_OURS].contents, st->tbl0,
                st->tbl1, &ref0, &ref1);
            break;
        }
        if (!ref_ok) {
            free(ref0); free(ref1); free(st_ref);
            opt_vs_release(st);
            snprintf(message, message_size, "pure-double reference OOM");
            return BM_ERR_MEMORY;
        }

        // Run & verify OURS (100% of elements vs pure-double ref)
        zero_side_outputs(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            free(ref0); free(ref1); free(st_ref);
            opt_vs_release(st);
            snprintf(message, message_size, "%s: ours failed (%s)",
                     request->name, bm_status_str(status));
            return status;
        }
        if (st->corrupt == VS_OURS) {
            ((float *)st->out0[VS_OURS].contents)[0] = NAN;
        }
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, ref0, ref1, st_ref, pair->check[VS_OURS],
                        sizeof pair->check[VS_OURS]);

        // Verify & trial ALL Apple base candidates (verified BEFORE trials!)
        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsOpticsCand *cnd = st->cands[ci];
            zero_side_outputs(st, VS_BASE);
            bm_status rs = run_base_cand(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) {
                cpass = verify_side(st, VS_BASE, ref0, ref1, st_ref, ctxt,
                                    sizeof ctxt);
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
            if (cnd.kind == OPT_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }

        if (best_ci < 0) {
            free(ref0); free(ref1); free(st_ref);
            opt_vs_release(st);
            snprintf(message, message_size,
                     "%s: no Apple baseline passed verification (%s)",
                     request->name, pair->trials);
            return BM_ERR_GPU;
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsOpticsCand *gc = st->cands[(NSUInteger)best_gpu_ci];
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
        BMVsOpticsCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        // Final verification of winning base candidate (with --corrupt base!)
        zero_side_outputs(st, VS_BASE);
        status = run_base_cand(st, win, win.useEvent);
        if (status != BM_OK) {
            free(ref0); free(ref1); free(st_ref);
            opt_vs_release(st);
            snprintf(message, message_size, "%s: winning base failed",
                     request->name);
            return status;
        }
        if (st->corrupt == VS_BASE) {
            ((float *)st->out0[VS_BASE].contents)[0] = NAN;
        }
        pair->check_pass[VS_BASE] =
            verify_side(st, VS_BASE, ref0, ref1, st_ref, pair->check[VS_BASE],
                        sizeof pair->check[VS_BASE]);

        // Warm up HETERO adaptive split calibration ONCE outside timed blocks
        if (mode == BM_OPTICS_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 6; w++) {
                (void)run_ours_once(st);
            }
        }

        free(ref0);
        free(ref1);
        free(st_ref);
        pair->state = st;
        pair->sample = opt_vs_sample;
        pair->release = opt_vs_release;
        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
