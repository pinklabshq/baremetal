// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/cfd.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CFD_VS_TRIAL_SAMPLES 5
#define CFD_VS_TRIAL_WARM_NS 10000000ull
#define CFD_VS_SPIN_TIMEOUT_NS 20000000000ull
#define CFD_VS_GCD_PARTS 10u

typedef enum cfd_vs_case {
    CFD_VS_LBM_GPU_4STEP = 0,
    CFD_VS_LBM_HETERO_1STEP = 1,
    CFD_VS_ADVECT_HETERO = 2,
    CFD_VS_POISSON_MG_GPU = 3,
    CFD_VS_DIV_PROJ_HETERO = 4,
    CFD_VS_NS_STEP_GPU = 5,
} cfd_vs_case;

typedef enum cfd_cand_kind {
    CFD_CAND_CPU_1T = 0,
    CFD_CAND_GCD_10C = 1,
    CFD_CAND_MPSGRAPH = 2,
} cfd_cand_kind;

static id<MTLDevice> g_cfd_vs_dev;
static id<MTLCommandQueue> g_cfd_vs_queue;
static id<MTLSharedEvent> g_cfd_vs_ev;
static uint64_t g_cfd_vs_sig;

static bm_status open_cfd_vs_metal(char *message, size_t message_size)
{
    if (g_cfd_vs_dev != nil) {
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
    g_cfd_vs_dev = dev;
    g_cfd_vs_queue = q;
    g_cfd_vs_ev = ev;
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

static id<MTLBuffer> new_shared_buf(size_t bytes)
{
    return [g_cfd_vs_dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                     options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_vs(id<MTLCommandBuffer> cb, int use_event,
                            double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t sig = ++g_cfd_vs_sig;
        [cb encodeSignalEvent:g_cfd_vs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_cfd_vs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > CFD_VS_SPIN_TIMEOUT_NS) {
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

static inline float vs_mg_dir_ghost_f32(bm_cfd_bc bc, uint32_t level)
{
    if (bc != BM_CFD_BC_DIRICHLET || level == 0u) {
        return 0.0f;
    }
    float s = (float)(1u << level);
    return (s - 1.0f) / (s + 1.0f);
}

static inline double vs_mg_dir_ghost_f64(bm_cfd_bc bc, uint32_t level)
{
    if (bc != BM_CFD_BC_DIRICHLET || level == 0u) {
        return 0.0;
    }
    double s = (double)(1u << level);
    return (s - 1.0) / (s + 1.0);
}

// ---------------------------------------------------------------------------
// Candidate Object (1T C, 10-Core GCD, MPSGraph L1/L0/exL1/exL0 + .ev)
// ---------------------------------------------------------------------------

@interface BMVsCfdCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) cfd_cand_kind kind;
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

@implementation BMVsCfdCand
@end

static BMVsCfdCand *make_mpsg_cand(
    NSString *name, MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;
    BMVsCfdCand *cand = [BMVsCfdCand new];
    cand.name = name;
    cand.kind = CFD_CAND_MPSGRAPH;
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
        MPSGraphDevice *gdev =
            [MPSGraphDevice deviceWithMTLDevice:g_cfd_vs_dev];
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
    NSMutableArray<BMVsCfdCand *> *list, NSString *prefix, MPSGraph *g,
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
            BMVsCfdCand *c =
                make_mpsg_cand(nm, g, feeds, results, opts[oi], ex);
            if (c != nil) {
                [list addObject:c];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Preallocated Multigrid Scratch Layout for Honest Zero-Malloc Baselines
// ---------------------------------------------------------------------------

typedef struct base_mg_scratch {
    uint32_t nl;
    uint32_t nx[BM_CFD_MG_MAX_LEVELS];
    uint32_t ny[BM_CFD_MG_MAX_LEVELS];
    uint32_t nz[BM_CFD_MG_MAX_LEVELS];
    float h[BM_CFD_MG_MAX_LEVELS];
    size_t n[BM_CFD_MG_MAX_LEVELS];
    float *slab;
    float *r_tmp;
    float *lp[BM_CFD_MG_MAX_LEVELS];
    float *lrhs[BM_CFD_MG_MAX_LEVELS];
} base_mg_scratch;

static int base_mg_scratch_init(base_mg_scratch *ms, uint32_t nx, uint32_t ny,
                                uint32_t nz, float h)
{
    memset(ms, 0, sizeof *ms);
    ms->nl = bm_cfd_mg_level_count(nx, ny, nz);
    ms->nx[0] = nx;
    ms->ny[0] = ny;
    ms->nz[0] = nz;
    ms->h[0] = h;
    ms->n[0] = (size_t)nx * ny * nz;
    if (ms->nl <= 1u) {
        return 1;
    }
    size_t total = ms->n[0];
    for (uint32_t l = 1u; l < ms->nl; l++) {
        ms->nx[l] = ms->nx[l - 1u] >> 1;
        ms->ny[l] = ms->ny[l - 1u] >> 1;
        ms->nz[l] = ms->nz[l - 1u] >> 1;
        ms->h[l] = ms->h[l - 1u] * 2.0f;
        ms->n[l] = (size_t)ms->nx[l] * ms->ny[l] * ms->nz[l];
        total += 2u * ms->n[l];
    }
    ms->slab = (float *)malloc(total * sizeof(float));
    if (ms->slab == NULL) {
        return 0;
    }
    ms->r_tmp = ms->slab;
    float *cur = ms->slab + ms->n[0];
    for (uint32_t l = 1u; l < ms->nl; l++) {
        ms->lp[l] = cur;
        cur += ms->n[l];
        ms->lrhs[l] = cur;
        cur += ms->n[l];
    }
    return 1;
}

static void base_mg_scratch_free(base_mg_scratch *ms)
{
    free(ms->slab);
    memset(ms, 0, sizeof *ms);
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct cfd_vs_state {
    cfd_vs_case which;
    uint32_t nx, ny, nz;
    size_t vol;

    bm_cfd_lbm_desc lbm_desc;
    bm_cfd_advect_desc adv_desc;
    bm_cfd_poisson_desc poi_desc;
    bm_cfd_proj_desc div_desc;
    bm_cfd_proj_desc proj_desc;
    bm_cfd_ns_desc ns_desc;

    bm_gpu_cfd *eng;
    int is_hetero;

    // Ours Metal buffers
    id<MTLBuffer> o_in0;  // f_a / phi_in / rhs / u_in
    id<MTLBuffer> o_in1;  // f_b / u / p_in
    id<MTLBuffer> o_out0; // phi_out / p_io / div_out / u_out
    id<MTLBuffer> o_out1; // u_out (div+proj) / p_io (ns_step)

    // Base Metal buffers (same contents, separate memory so neither side
    // warms the other's cachelines)
    id<MTLBuffer> b_in0;
    id<MTLBuffer> b_in1;
    id<MTLBuffer> b_out0;
    id<MTLBuffer> b_out1;

    // Preallocated base scratch strictly outside timing!
    float *b_hat;         // MacCormack phi_hat (3*vol)
    float *b_ns_ustar;    // NS u_star (3*vol)
    float *b_ns_rhs;      // NS rhs (vol)
    base_mg_scratch b_mg; // MG scratch levels

    BMVsCfdCand *winner;
} cfd_vs_state;

typedef struct cfd_vs_ref {
    double *out0;
    double *out1;
    size_t n0;
    size_t n1;
} cfd_vs_ref;

static void ref_free(cfd_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    memset(r, 0, sizeof *r);
}

static void cfd_vs_release(void *ptr)
{
    cfd_vs_state *st = (cfd_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        bm_gpu_cfd_free(st->eng);
        free(st->b_hat);
        free(st->b_ns_ustar);
        free(st->b_ns_rhs);
        base_mg_scratch_free(&st->b_mg);
        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_out0 = nil;
        st->o_out1 = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_out0 = nil;
        st->b_out1 = nil;
        st->winner = nil;
    }
    free(st);
}

// ---------------------------------------------------------------------------
// Clean, Zero-Malloc 1T & 10-Core GCD Baseline Implementations (FP32)
// ---------------------------------------------------------------------------

static inline uint32_t wdec_u(uint32_t i, uint32_t n)
{
    return i == 0u ? (n - 1u) : (i - 1u);
}
static inline uint32_t winc_u(uint32_t i, uint32_t n)
{
    return (i + 1u == n) ? 0u : (i + 1u);
}

static void base_lbm_step_zrange(const bm_cfd_lbm_desc *d, const float *f_src,
                                 float *f_dst, uint32_t z0, uint32_t z1)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t n = plane * nz;
    const float om = d->omega, om1 = 1.0f - om;
    const float fx = d->fx, fy = d->fy, fz = d->fz;
    const float cf = 1.0f / 6.0f, ce = 1.0f / 12.0f;

    for (uint32_t z = z0; z < z1; z++) {
        const size_t zb = (size_t)z * plane;
        const size_t zmb = (size_t)wdec_u(z, nz) * plane;
        const size_t zpb = (size_t)winc_u(z, nz) * plane;
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t yb = (size_t)y * nx;
            const size_t ymb = (size_t)wdec_u(y, ny) * nx;
            const size_t ypb = (size_t)winc_u(y, ny) * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const uint32_t xm = wdec_u(x, nx);
                const uint32_t xp = winc_u(x, nx);
                const size_t idx = zb + yb + x;
                const float f0 = f_src[idx];
                const float f1 = f_src[1u * n + zb + yb + xm];
                const float f2 = f_src[2u * n + zb + yb + xp];
                const float f3 = f_src[3u * n + zb + ymb + x];
                const float f4 = f_src[4u * n + zb + ypb + x];
                const float f5 = f_src[5u * n + zmb + yb + x];
                const float f6 = f_src[6u * n + zpb + yb + x];
                const float f7 = f_src[7u * n + zb + ymb + xm];
                const float f8 = f_src[8u * n + zb + ypb + xp];
                const float f9 = f_src[9u * n + zb + ypb + xm];
                const float f10 = f_src[10u * n + zb + ymb + xp];
                const float f11 = f_src[11u * n + zmb + yb + xm];
                const float f12 = f_src[12u * n + zpb + yb + xp];
                const float f13 = f_src[13u * n + zpb + yb + xm];
                const float f14 = f_src[14u * n + zmb + yb + xp];
                const float f15 = f_src[15u * n + zmb + ymb + x];
                const float f16 = f_src[16u * n + zpb + ypb + x];
                const float f17 = f_src[17u * n + zpb + ymb + x];
                const float f18 = f_src[18u * n + zmb + ypb + x];

                const float rho =
                    ((f0 + f1 + f2) + (f3 + f4 + f5 + f6)) +
                    ((f7 + f8 + f9 + f10) + (f11 + f12 + f13 + f14)) +
                    (f15 + f16 + f17 + f18);
                const float mx = (f1 - f2) + (f7 - f8) + (f9 - f10) +
                                 (f11 - f12) + (f13 - f14);
                const float my = (f3 - f4) + (f7 - f8) - (f9 - f10) +
                                 (f15 - f16) + (f17 - f18);
                const float mz = (f5 - f6) + (f11 - f12) - (f13 - f14) +
                                 (f15 - f16) - (f17 - f18);
                const float invr = rho > 0.0f ? (1.0f / rho) : 0.0f;
                const float ux = mx * invr, uy = my * invr, uz = mz * invr;
                const float u2 = 1.0f - 1.5f * (ux * ux + uy * uy + uz * uz);
                f_dst[idx] = om1 * f0 + om * ((1.0f / 3.0f) * rho * u2);
                const float wf = (1.0f / 18.0f) * rho;
                const float we = (1.0f / 36.0f) * rho;
                float cu, ev, od;
#define BASE_LBM_PAIR(qp, qm, fp, fm, w, c_u, frc)                             \
    do {                                                                       \
        cu = (c_u);                                                            \
        ev = (w) * (u2 + 4.5f * cu * cu);                                      \
        od = (w) * (3.0f * cu);                                                \
        f_dst[(size_t)(qp) * n + idx] = om1 * (fp) + om * (ev + od) + (frc);   \
        f_dst[(size_t)(qm) * n + idx] = om1 * (fm) + om * (ev - od) - (frc);   \
    } while (0)
                BASE_LBM_PAIR(1, 2, f1, f2, wf, ux, cf * fx);
                BASE_LBM_PAIR(3, 4, f3, f4, wf, uy, cf * fy);
                BASE_LBM_PAIR(5, 6, f5, f6, wf, uz, cf * fz);
                BASE_LBM_PAIR(7, 8, f7, f8, we, ux + uy, ce * (fx + fy));
                BASE_LBM_PAIR(9, 10, f9, f10, we, ux - uy, ce * (fx - fy));
                BASE_LBM_PAIR(11, 12, f11, f12, we, ux + uz, ce * (fx + fz));
                BASE_LBM_PAIR(13, 14, f13, f14, we, ux - uz, ce * (fx - fz));
                BASE_LBM_PAIR(15, 16, f15, f16, we, uy + uz, ce * (fy + fz));
                BASE_LBM_PAIR(17, 18, f17, f18, we, uy - uz, ce * (fy - fz));
#undef BASE_LBM_PAIR
            }
        }
    }
}

static void base_lbm_run(const bm_cfd_lbm_desc *d, float *fa, float *fb,
                         int multi)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint32_t nz = d->nz;
    const size_t parts = multi ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS)
                               : 1u;
    for (uint32_t s = 0u; s < d->n_steps; s++) {
        const float *src = (s & 1u) == 0u ? fa : fb;
        float *dst = (s & 1u) == 0u ? fb : fa;
        if (parts <= 1u) {
            base_lbm_step_zrange(d, src, dst, 0u, nz);
        } else {
            dispatch_apply(parts, q, ^(size_t p) {
                uint32_t z0 = (uint32_t)((nz * p) / parts);
                uint32_t z1 = (uint32_t)((nz * (p + 1u)) / parts);
                base_lbm_step_zrange(d, src, dst, z0, z1);
            });
        }
    }
}

static inline uint32_t base_exact_large_f32_mod(float p, uint32_t dim)
{
    uint32_t bits = 0u;
    memcpy(&bits, &p, sizeof bits);
    const uint32_t sign = bits >> 31;
    uint32_t s = ((bits >> 23) & 0xffu) - 150u;
    uint32_t r = ((bits & 0x7fffffu) | 0x800000u) % dim;
    uint32_t base = 2u % dim;
    while (s > 0u) {
        if ((s & 1u) != 0u) r = (r * base) % dim;
        base = (base * base) % dim;
        s >>= 1;
    }
    if (sign != 0u && r != 0u) r = dim - r;
    return r;
}

static inline void base_sample_axis(float p, uint32_t dim, bm_cfd_bc bc,
                                    int *i0, int *i1, float *fr)
{
    if (!isfinite(p)) {
        int oob = (bc == BM_CFD_BC_DIRICHLET) ? -1 : 0;
        *i0 = oob;
        *i1 = oob;
        *fr = 0.0f;
        return;
    }
    if (bc == BM_CFD_BC_PERIODIC) {
        if (!(p >= -8388608.0f && p <= 8388608.0f)) {
            uint32_t r = base_exact_large_f32_mod(p, dim);
            *i0 = (int)r;
            *i1 = (r + 1u < dim) ? (int)(r + 1u) : 0;
            *fr = 0.0f;
            return;
        }
        float fd = (float)dim;
        float w = p - floorf(p / fd) * fd;
        if (w < 0.0f) w += fd;
        if (!(w >= 0.0f && w < fd)) w = 0.0f;
        int k0 = (int)floorf(w);
        if (k0 < 0) k0 = 0;
        if (k0 >= (int)dim) k0 = (int)dim - 1;
        *i0 = k0;
        *i1 = (k0 + 1 < (int)dim) ? (k0 + 1) : 0;
        *fr = w - (float)k0;
    } else if (bc == BM_CFD_BC_NEUMANN) {
        float hi = (float)(dim - 1u);
        float w = p < 0.0f ? 0.0f : (p > hi ? hi : p);
        int k0 = (int)floorf(w);
        if (k0 >= (int)dim - 1) {
            *i0 = (int)dim - 1;
            *i1 = *i0;
            *fr = 0.0f;
        } else {
            *i0 = k0;
            *i1 = k0 + 1;
            *fr = w - (float)k0;
        }
    } else {
        if (!(p >= -1.0f && p < (float)dim)) {
            *i0 = -1;
            *i1 = -1;
            *fr = 0.0f;
            return;
        }
        int k0 = (int)floorf(p);
        *fr = p - (float)k0;
        *i0 = (k0 >= 0 && k0 < (int)dim) ? k0 : -1;
        *i1 = (k0 + 1 >= 0 && k0 + 1 < (int)dim) ? (k0 + 1) : -1;
    }
}

static inline float base_trilin(const float *a, size_t plane, uint32_t nx,
                                int ix0, int ix1, int iy0, int iy1, int iz0,
                                int iz1, float fx, float fy, float fz,
                                bm_cfd_bc bc, float *lo_o, float *hi_o)
{
    float v000, v100, v010, v110, v001, v101, v011, v111;
    if (bc == BM_CFD_BC_DIRICHLET &&
        (ix0 < 0 || ix1 < 0 || iy0 < 0 || iy1 < 0 || iz0 < 0 || iz1 < 0)) {
#define LD_D(ix, iy, iz)                                                       \
    (((ix) < 0 || (iy) < 0 || (iz) < 0)                                        \
         ? 0.0f                                                                \
         : a[(size_t)(iz) * plane + (size_t)(iy) * nx + (size_t)(ix)])
        v000 = LD_D(ix0, iy0, iz0); v100 = LD_D(ix1, iy0, iz0);
        v010 = LD_D(ix0, iy1, iz0); v110 = LD_D(ix1, iy1, iz0);
        v001 = LD_D(ix0, iy0, iz1); v101 = LD_D(ix1, iy0, iz1);
        v011 = LD_D(ix0, iy1, iz1); v111 = LD_D(ix1, iy1, iz1);
#undef LD_D
    } else {
        size_t z0 = (size_t)iz0 * plane, z1 = (size_t)iz1 * plane;
        size_t y0 = (size_t)iy0 * nx, y1 = (size_t)iy1 * nx;
        v000 = a[z0 + y0 + (size_t)ix0]; v100 = a[z0 + y0 + (size_t)ix1];
        v010 = a[z0 + y1 + (size_t)ix0]; v110 = a[z0 + y1 + (size_t)ix1];
        v001 = a[z1 + y0 + (size_t)ix0]; v101 = a[z1 + y0 + (size_t)ix1];
        v011 = a[z1 + y1 + (size_t)ix0]; v111 = a[z1 + y1 + (size_t)ix1];
    }
    if (lo_o != NULL) {
        *lo_o = fminf(fminf(fminf(v000, v100), fminf(v010, v110)),
                      fminf(fminf(v001, v101), fminf(v011, v111)));
        *hi_o = fmaxf(fmaxf(fmaxf(v000, v100), fmaxf(v010, v110)),
                      fmaxf(fmaxf(v001, v101), fmaxf(v011, v111)));
        return 0.0f;
    }
    float c00 = fmaf(fx, v100 - v000, v000);
    float c10 = fmaf(fx, v110 - v010, v010);
    float c01 = fmaf(fx, v101 - v001, v001);
    float c11 = fmaf(fx, v111 - v011, v011);
    float c0 = fmaf(fy, c10 - c00, c00);
    float c1 = fmaf(fy, c11 - c01, c01);
    return fmaf(fz, c1 - c0, c0);
}

static void base_advect_mc_run(const bm_cfd_advect_desc *d, const float *phi_in,
                               const float *u, float *phi_hat, float *phi_out,
                               int multi)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz, ch = d->channels;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const float s = d->dt / d->h;
    const bm_cfd_bc bc = d->bc;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = multi ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS)
                               : 1u;

    void (^pass1)(size_t) = ^(size_t p) {
        uint32_t z0 = (uint32_t)((nz * p) / parts);
        uint32_t z1 = (uint32_t)((nz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = row + x;
                    int ix0, ix1, iy0, iy1, iz0, iz1;
                    float fx, fy, fz;
                    base_sample_axis((float)x - s * u[idx], nx, bc, &ix0, &ix1, &fx);
                    base_sample_axis((float)y - s * u[n + idx], ny, bc, &iy0, &iy1, &fy);
                    base_sample_axis((float)z - s * u[2u * n + idx], nz, bc, &iz0, &iz1, &fz);
                    for (uint32_t c = 0u; c < ch; c++) {
                        phi_hat[(size_t)c * n + idx] = base_trilin(
                            phi_in + (size_t)c * n, plane, nx, ix0, ix1, iy0,
                            iy1, iz0, iz1, fx, fy, fz, bc, NULL, NULL);
                    }
                }
            }
        }
    };
    void (^pass2)(size_t) = ^(size_t p) {
        uint32_t z0 = (uint32_t)((nz * p) / parts);
        uint32_t z1 = (uint32_t)((nz * (p + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = row + x;
                    float dux = s * u[idx], duy = s * u[n + idx],
                          duz = s * u[2u * n + idx];
                    int rx0, rx1, ry0, ry1, rz0, rz1;
                    float rfx, rfy, rfz;
                    base_sample_axis((float)x + dux, nx, bc, &rx0, &rx1, &rfx);
                    base_sample_axis((float)y + duy, ny, bc, &ry0, &ry1, &rfy);
                    base_sample_axis((float)z + duz, nz, bc, &rz0, &rz1, &rfz);
                    int fx0, fx1, fy0, fy1, fz0, fz1;
                    float ffx, ffy, ffz;
                    base_sample_axis((float)x - dux, nx, bc, &fx0, &fx1, &ffx);
                    base_sample_axis((float)y - duy, ny, bc, &fy0, &fy1, &ffy);
                    base_sample_axis((float)z - duz, nz, bc, &fz0, &fz1, &ffz);
                    for (uint32_t c = 0u; c < ch; c++) {
                        size_t co = (size_t)c * n;
                        float rev = base_trilin(phi_hat + co, plane, nx, rx0,
                                                rx1, ry0, ry1, rz0, rz1, rfx,
                                                rfy, rfz, bc, NULL, NULL);
                        float lo = 0.0f, hi = 0.0f;
                        (void)base_trilin(phi_in + co, plane, nx, fx0, fx1, fy0,
                                          fy1, fz0, fz1, ffx, ffy, ffz, bc, &lo,
                                          &hi);
                        float corr =
                            fmaf(0.5f, phi_in[co + idx] - rev, phi_hat[co + idx]);
                        if (corr < lo) corr = lo;
                        if (corr > hi) corr = hi;
                        phi_out[co + idx] = corr;
                    }
                }
            }
        }
    };
    if (parts <= 1u) {
        pass1(0u);
        pass2(0u);
    } else {
        dispatch_apply(parts, q, pass1);
        dispatch_apply(parts, q, pass2);
    }
}

static inline float base_mg_ld(const float *p, size_t plane, uint32_t nx,
                               uint32_t ny, uint32_t nz, int x, int y, int z,
                               bm_cfd_bc bc, float dg)
{
    float scale = 1.0f;
    if (bc == BM_CFD_BC_DIRICHLET) {
        if (dg == 0.0f) {
            if (x < 0 || x >= (int)nx || y < 0 || y >= (int)ny || z < 0 ||
                z >= (int)nz)
                return 0.0f;
        } else {
            if (x < 0) { x = 0; scale *= -dg; } else if (x >= (int)nx) { x = (int)nx - 1; scale *= -dg; }
            if (y < 0) { y = 0; scale *= -dg; } else if (y >= (int)ny) { y = (int)ny - 1; scale *= -dg; }
            if (z < 0) { z = 0; scale *= -dg; } else if (z >= (int)nz) { z = (int)nz - 1; scale *= -dg; }
        }
    } else if (bc == BM_CFD_BC_NEUMANN) {
        if (x < 0) x = 0; else if (x >= (int)nx) x = (int)nx - 1;
        if (y < 0) y = 0; else if (y >= (int)ny) y = (int)ny - 1;
        if (z < 0) z = 0; else if (z >= (int)nz) z = (int)nz - 1;
    } else {
        if (x < 0) x += (int)nx; else if (x >= (int)nx) x -= (int)nx;
        if (y < 0) y += (int)ny; else if (y >= (int)ny) y -= (int)ny;
        if (z < 0) z += (int)nz; else if (z >= (int)nz) z -= (int)nz;
    }
    return scale * p[(size_t)z * plane + (size_t)y * nx + (size_t)x];
}

static void base_mg_rbgs(float *p, const float *rhs, uint32_t nx, uint32_t ny,
                         uint32_t nz, float h, bm_cfd_bc bc, float dg,
                         uint32_t iters, int multi)
{
    const size_t plane = (size_t)nx * ny;
    const float h2 = h * h;
    const size_t n = plane * nz;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts =
        (multi && n >= 4096u) ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS)
                              : 1u;
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            void (^sweep)(size_t) = ^(size_t pt) {
                uint32_t z0 = (uint32_t)((nz * pt) / parts);
                uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
                for (uint32_t z = z0; z < z1; z++) {
                    const int zint = (z > 0u && z + 1u < nz);
                    for (uint32_t y = 0u; y < ny; y++) {
                        const int yint = (y > 0u && y + 1u < ny);
                        const size_t row = (size_t)z * plane + (size_t)y * nx;
                        for (uint32_t x = (y + z + col) & 1u; x < nx; x += 2u) {
                            const size_t idx = row + x;
                            if (zint && yint && x > 0u && x + 1u < nx) {
                                float sum = (p[idx - 1u] + p[idx + 1u]) +
                                            (p[idx - nx] + p[idx + nx]) +
                                            (p[idx - plane] + p[idx + plane]);
                                p[idx] = fmaf(h2, rhs[idx], sum) * (1.0f / 6.0f);
                            } else if (bc == BM_CFD_BC_DIRICHLET && dg > 0.0f) {
                                float sum = 0.0f;
                                int oob = 0;
                                if (x > 0u) sum += p[idx - 1u]; else oob++;
                                if (x + 1u < nx) sum += p[idx + 1u]; else oob++;
                                if (y > 0u) sum += p[idx - nx]; else oob++;
                                if (y + 1u < ny) sum += p[idx + nx]; else oob++;
                                if (z > 0u) sum += p[idx - plane]; else oob++;
                                if (z + 1u < nz) sum += p[idx + plane]; else oob++;
                                p[idx] = fmaf(h2, rhs[idx], sum) /
                                         (6.0f + dg * (float)oob);
                            } else {
                                float sum =
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0f) +
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0f) +
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0f) +
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0f) +
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0f) +
                                    base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0f);
                                p[idx] = fmaf(h2, rhs[idx], sum) * (1.0f / 6.0f);
                            }
                        }
                    }
                }
            };
            if (parts <= 1u) {
                sweep(0u);
            } else {
                dispatch_apply(parts, q, sweep);
            }
        }
    }
}

static void base_poisson_mg_run(const bm_cfd_poisson_desc *desc,
                                const float *rhs0, float *p0,
                                base_mg_scratch *ms, int multi)
{
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint32_t nl = ms->nl;
    const bm_cfd_bc bc = desc->bc;

    for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
        if (nl == 1u) {
            base_mg_rbgs(p0, rhs0, ms->nx[0], ms->ny[0], ms->nz[0], ms->h[0],
                         bc, 0.0f, desc->coarse_iters, multi);
            continue;
        }
        for (uint32_t l = 0u; l + 1u < nl; l++) {
            const float dg = vs_mg_dir_ghost_f32(bc, l);
            float *pl = (l == 0u) ? p0 : ms->lp[l];
            const float *rl = (l == 0u) ? rhs0 : ms->lrhs[l];
            const uint32_t fnx = ms->nx[l], fny = ms->ny[l], fnz = ms->nz[l];
            const uint32_t cnx = ms->nx[l + 1u], cny = ms->ny[l + 1u],
                           cnz = ms->nz[l + 1u];
            const size_t fplane = (size_t)fnx * fny;
            const size_t cplane = (size_t)cnx * cny;
            const float ih2 = 1.0f / (ms->h[l] * ms->h[l]);

            base_mg_rbgs(pl, rl, fnx, fny, fnz, ms->h[l], bc, dg, desc->nu_pre,
                         multi);

            // Residual
            const size_t rparts =
                (multi && ms->n[l] >= 4096u)
                    ? (fnz < CFD_VS_GCD_PARTS ? fnz : CFD_VS_GCD_PARTS)
                    : 1u;
            void (^res_blk)(size_t) = ^(size_t pt) {
                uint32_t z0 = (uint32_t)((fnz * pt) / rparts);
                uint32_t z1 = (uint32_t)((fnz * (pt + 1u)) / rparts);
                for (uint32_t z = z0; z < z1; z++) {
                    const int zint = (z > 0u && z + 1u < fnz);
                    for (uint32_t y = 0u; y < fny; y++) {
                        const int yint = (y > 0u && y + 1u < fny);
                        const size_t row = (size_t)z * fplane + (size_t)y * fnx;
                        for (uint32_t x = 0u; x < fnx; x++) {
                            const size_t idx = row + x;
                            float s;
                            if (zint && yint && x > 0u && x + 1u < fnx) {
                                s = (pl[idx - 1u] + pl[idx + 1u]) +
                                    (pl[idx - fnx] + pl[idx + fnx]) +
                                    (pl[idx - fplane] + pl[idx + fplane]);
                            } else {
                                s = base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x - 1, (int)y, (int)z, bc, dg) +
                                    base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x + 1, (int)y, (int)z, bc, dg) +
                                    base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x, (int)y - 1, (int)z, bc, dg) +
                                    base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x, (int)y + 1, (int)z, bc, dg) +
                                    base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x, (int)y, (int)z - 1, bc, dg) +
                                    base_mg_ld(pl, fplane, fnx, fny, fnz, (int)x, (int)y, (int)z + 1, bc, dg);
                            }
                            ms->r_tmp[idx] = rl[idx] - (6.0f * pl[idx] - s) * ih2;
                        }
                    }
                }
            };
            if (rparts <= 1u) res_blk(0u);
            else dispatch_apply(rparts, q, res_blk);

            // 2x2x2 Restriction
            float *rc_dst = ms->lrhs[l + 1u];
            const size_t cparts =
                (multi && ms->n[l + 1u] >= 2048u)
                    ? (cnz < CFD_VS_GCD_PARTS ? cnz : CFD_VS_GCD_PARTS)
                    : 1u;
            void (^rst_blk)(size_t) = ^(size_t pt) {
                uint32_t cz0 = (uint32_t)((cnz * pt) / cparts);
                uint32_t cz1 = (uint32_t)((cnz * (pt + 1u)) / cparts);
                for (uint32_t cz = cz0; cz < cz1; cz++) {
                    for (uint32_t cy = 0u; cy < cny; cy++) {
                        for (uint32_t cx = 0u; cx < cnx; cx++) {
                            size_t b0 = (size_t)(2u * cz) * fplane +
                                        (size_t)(2u * cy) * fnx + (2u * cx);
                            size_t b1 = b0 + fplane;
                            float s0 = ms->r_tmp[b0] + ms->r_tmp[b0 + 1u] +
                                       ms->r_tmp[b0 + fnx] +
                                       ms->r_tmp[b0 + fnx + 1u];
                            float s1 = ms->r_tmp[b1] + ms->r_tmp[b1 + 1u] +
                                       ms->r_tmp[b1 + fnx] +
                                       ms->r_tmp[b1 + fnx + 1u];
                            rc_dst[(size_t)cz * cplane + (size_t)cy * cnx + cx] =
                                0.125f * (s0 + s1);
                        }
                    }
                }
            };
            if (cparts <= 1u) rst_blk(0u);
            else dispatch_apply(cparts, q, rst_blk);
            memset(ms->lp[l + 1u], 0, ms->n[l + 1u] * sizeof(float));
        }

        const uint32_t bot = nl - 1u;
        base_mg_rbgs(ms->lp[bot], ms->lrhs[bot], ms->nx[bot], ms->ny[bot],
                     ms->nz[bot], ms->h[bot], bc, vs_mg_dir_ghost_f32(bc, bot),
                     desc->coarse_iters, multi);

        for (uint32_t l = nl - 1u; l > 0u; l--) {
            const uint32_t f = l - 1u;
            const float l_dg = vs_mg_dir_ghost_f32(bc, l);
            const float f_dg = vs_mg_dir_ghost_f32(bc, f);
            float *pf = (f == 0u) ? p0 : ms->lp[f];
            const float *rf = (f == 0u) ? rhs0 : ms->lrhs[f];
            const float *ec = ms->lp[l];
            const uint32_t fnx = ms->nx[f], fny = ms->ny[f], fnz = ms->nz[f];
            const uint32_t cnx = ms->nx[l], cny = ms->ny[l], cnz = ms->nz[l];
            const size_t fplane = (size_t)fnx * fny;
            const size_t cplane = (size_t)cnx * cny;
            const size_t pparts =
                (multi && ms->n[f] >= 4096u)
                    ? (fnz < CFD_VS_GCD_PARTS ? fnz : CFD_VS_GCD_PARTS)
                    : 1u;
            void (^prl_blk)(size_t) = ^(size_t pt) {
                uint32_t fz0 = (uint32_t)((fnz * pt) / pparts);
                uint32_t fz1 = (uint32_t)((fnz * (pt + 1u)) / pparts);
                for (uint32_t fz = fz0; fz < fz1; fz++) {
                    int cz0 = (int)(fz >> 1), cz1 = cz0 + ((fz & 1u) ? 1 : -1);
                    for (uint32_t fy = 0u; fy < fny; fy++) {
                        int cy0 = (int)(fy >> 1), cy1 = cy0 + ((fy & 1u) ? 1 : -1);
                        float *row = pf + (size_t)fz * fplane + (size_t)fy * fnx;
                        for (uint32_t fx = 0u; fx < fnx; fx++) {
                            int cx0 = (int)(fx >> 1), cx1 = cx0 + ((fx & 1u) ? 1 : -1);
                            float v000 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx0, cy0, cz0, bc, l_dg);
                            float v100 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx1, cy0, cz0, bc, l_dg);
                            float v010 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx0, cy1, cz0, bc, l_dg);
                            float v110 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx1, cy1, cz0, bc, l_dg);
                            float v001 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx0, cy0, cz1, bc, l_dg);
                            float v101 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx1, cy0, cz1, bc, l_dg);
                            float v011 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx0, cy1, cz1, bc, l_dg);
                            float v111 = base_mg_ld(ec, cplane, cnx, cny, cnz, cx1, cy1, cz1, bc, l_dg);
                            float c00 = 0.75f * v000 + 0.25f * v100;
                            float c10 = 0.75f * v010 + 0.25f * v110;
                            float c01 = 0.75f * v001 + 0.25f * v101;
                            float c11 = 0.75f * v011 + 0.25f * v111;
                            float c0 = 0.75f * c00 + 0.25f * c10;
                            float c1 = 0.75f * c01 + 0.25f * c11;
                            row[fx] += 0.75f * c0 + 0.25f * c1;
                        }
                    }
                }
            };
            if (pparts <= 1u) prl_blk(0u);
            else dispatch_apply(pparts, q, prl_blk);
            base_mg_rbgs(pf, rf, fnx, fny, fnz, ms->h[f], bc, f_dg,
                         desc->nu_post, multi);
        }
    }
}

static void base_div_run(const bm_cfd_proj_desc *d, const float *u,
                         float *div_out, int multi)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const float coef = d->scale / (2.0f * d->h);
    const bm_cfd_bc bc = d->bc;
    const float *ux = u, *uy = u + n, *uz = u + 2u * n;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = multi ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS)
                               : 1u;
    void (^blk)(size_t) = ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            const int zint = (z > 0u && z + 1u < nz);
            for (uint32_t y = 0u; y < ny; y++) {
                const int yint = (y > 0u && y + 1u < ny);
                const size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    const size_t idx = row + x;
                    float dx, dy, dz;
                    if (zint && yint && x > 0u && x + 1u < nx) {
                        dx = ux[idx + 1u] - ux[idx - 1u];
                        dy = uy[idx + nx] - uy[idx - nx];
                        dz = uz[idx + plane] - uz[idx - plane];
                    } else {
                        dx = base_mg_ld(ux, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0f) -
                             base_mg_ld(ux, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0f);
                        dy = base_mg_ld(uy, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0f) -
                             base_mg_ld(uy, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0f);
                        dz = base_mg_ld(uz, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0f) -
                             base_mg_ld(uz, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0f);
                    }
                    div_out[idx] = coef * (dx + dy + dz);
                }
            }
        }
    };
    if (parts <= 1u) blk(0u);
    else dispatch_apply(parts, q, blk);
}

static void base_project_run(const bm_cfd_proj_desc *d, const float *u_in,
                             const float *p, float *u_out, int multi)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const float coef = d->scale / (2.0f * d->h);
    const bm_cfd_bc bc = d->bc;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = multi ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS)
                               : 1u;
    void (^blk)(size_t) = ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            const int zint = (z > 0u && z + 1u < nz);
            for (uint32_t y = 0u; y < ny; y++) {
                const int yint = (y > 0u && y + 1u < ny);
                const size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    const size_t idx = row + x;
                    float gx, gy, gz;
                    if (zint && yint && x > 0u && x + 1u < nx) {
                        gx = p[idx + 1u] - p[idx - 1u];
                        gy = p[idx + nx] - p[idx - nx];
                        gz = p[idx + plane] - p[idx - plane];
                    } else {
                        gx = base_mg_ld(p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0f) -
                             base_mg_ld(p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0f);
                        gy = base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0f) -
                             base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0f);
                        gz = base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0f) -
                             base_mg_ld(p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0f);
                    }
                    u_out[idx] = fmaf(-coef, gx, u_in[idx]);
                    u_out[n + idx] = fmaf(-coef, gy, u_in[n + idx]);
                    u_out[2u * n + idx] = fmaf(-coef, gz, u_in[2u * n + idx]);
                }
            }
        }
    };
    if (parts <= 1u) blk(0u);
    else dispatch_apply(parts, q, blk);
}

static void base_ns_step_run(cfd_vs_state *st, const float *u_in, float *u_out,
                             float *p_io, int multi)
{
    const bm_cfd_ns_desc *d = &st->ns_desc;
    bm_cfd_advect_desc ad = {d->nx, d->ny, d->nz, 3u, d->dt, d->h,
                             d->advect_method, d->bc};
    base_advect_mc_run(&ad, u_in, u_in, st->b_hat, st->b_ns_ustar, multi);
    bm_cfd_proj_desc dd = {d->nx, d->ny, d->nz, d->h, -1.0f / d->dt, d->bc};
    base_div_run(&dd, st->b_ns_ustar, st->b_ns_rhs, multi);
    if (d->warm_start == 0u) {
        memset(p_io, 0, st->vol * sizeof(float));
    }
    bm_cfd_poisson_desc pd = {d->nx, d->ny, d->nz, d->h, d->bc, d->n_vcycles,
                              d->nu_pre, d->nu_post, d->coarse_iters};
    base_poisson_mg_run(&pd, st->b_ns_rhs, p_io, &st->b_mg, multi);
    bm_cfd_proj_desc prd = {d->nx, d->ny, d->nz, d->h, d->dt, d->bc};
    base_project_run(&prd, st->b_ns_ustar, p_io, u_out, multi);
}

// ---------------------------------------------------------------------------
// Independent 10-Core Pure-Double References (100% Element Verification)
// ---------------------------------------------------------------------------

static void ref_lbm_step_f64(const bm_cfd_lbm_desc *d, const double *f_src,
                             double *f_dst)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double om = (double)d->omega, om1 = 1.0 - om;
    const double fx = (double)d->fx, fy = (double)d->fy, fz = (double)d->fz;
    const double cf = 1.0 / 6.0, ce = 1.0 / 12.0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS;
    dispatch_apply(parts, q, ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            size_t zb = (size_t)z * plane;
            size_t zmb = (size_t)wdec_u(z, nz) * plane;
            size_t zpb = (size_t)winc_u(z, nz) * plane;
            for (uint32_t y = 0u; y < ny; y++) {
                size_t yb = (size_t)y * nx;
                size_t ymb = (size_t)wdec_u(y, ny) * nx;
                size_t ypb = (size_t)winc_u(y, ny) * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    uint32_t xm = wdec_u(x, nx), xp = winc_u(x, nx);
                    size_t idx = zb + yb + x;
                    double f0 = f_src[idx];
                    double f1 = f_src[1u * n + zb + yb + xm];
                    double f2 = f_src[2u * n + zb + yb + xp];
                    double f3 = f_src[3u * n + zb + ymb + x];
                    double f4 = f_src[4u * n + zb + ypb + x];
                    double f5 = f_src[5u * n + zmb + yb + x];
                    double f6 = f_src[6u * n + zpb + yb + x];
                    double f7 = f_src[7u * n + zb + ymb + xm];
                    double f8 = f_src[8u * n + zb + ypb + xp];
                    double f9 = f_src[9u * n + zb + ypb + xm];
                    double f10 = f_src[10u * n + zb + ymb + xp];
                    double f11 = f_src[11u * n + zmb + yb + xm];
                    double f12 = f_src[12u * n + zpb + yb + xp];
                    double f13 = f_src[13u * n + zpb + yb + xm];
                    double f14 = f_src[14u * n + zmb + yb + xp];
                    double f15 = f_src[15u * n + zmb + ymb + x];
                    double f16 = f_src[16u * n + zpb + ypb + x];
                    double f17 = f_src[17u * n + zpb + ymb + x];
                    double f18 = f_src[18u * n + zmb + ypb + x];
                    double rho = f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7 + f8 +
                                 f9 + f10 + f11 + f12 + f13 + f14 + f15 + f16 +
                                 f17 + f18;
                    double mx = (f1 - f2) + (f7 - f8) + (f9 - f10) +
                                (f11 - f12) + (f13 - f14);
                    double my = (f3 - f4) + (f7 - f8) - (f9 - f10) +
                                (f15 - f16) + (f17 - f18);
                    double mz = (f5 - f6) + (f11 - f12) - (f13 - f14) +
                                (f15 - f16) - (f17 - f18);
                    double invr = rho > 0.0 ? (1.0 / rho) : 0.0;
                    double ux = mx * invr, uy = my * invr, uz = mz * invr;
                    double u2 = 1.0 - 1.5 * (ux * ux + uy * uy + uz * uz);
                    f_dst[idx] = om1 * f0 + om * ((1.0 / 3.0) * rho * u2);
                    double wf = (1.0 / 18.0) * rho, we = (1.0 / 36.0) * rho;
                    double cu, ev, od;
#define REF_LBM_PAIR(qp, qm, fp, fm, w, c_u, frc)                              \
    do {                                                                       \
        cu = (c_u);                                                            \
        ev = (w) * (u2 + 4.5 * cu * cu);                                       \
        od = (w) * (3.0 * cu);                                                 \
        f_dst[(size_t)(qp) * n + idx] = om1 * (fp) + om * (ev + od) + (frc);   \
        f_dst[(size_t)(qm) * n + idx] = om1 * (fm) + om * (ev - od) - (frc);   \
    } while (0)
                    REF_LBM_PAIR(1, 2, f1, f2, wf, ux, cf * fx);
                    REF_LBM_PAIR(3, 4, f3, f4, wf, uy, cf * fy);
                    REF_LBM_PAIR(5, 6, f5, f6, wf, uz, cf * fz);
                    REF_LBM_PAIR(7, 8, f7, f8, we, ux + uy, ce * (fx + fy));
                    REF_LBM_PAIR(9, 10, f9, f10, we, ux - uy, ce * (fx - fy));
                    REF_LBM_PAIR(11, 12, f11, f12, we, ux + uz, ce * (fx + fz));
                    REF_LBM_PAIR(13, 14, f13, f14, we, ux - uz, ce * (fx - fz));
                    REF_LBM_PAIR(15, 16, f15, f16, we, uy + uz, ce * (fy + fz));
                    REF_LBM_PAIR(17, 18, f17, f18, we, uy - uz, ce * (fy - fz));
#undef REF_LBM_PAIR
                }
            }
        }
    });
}

static inline void ref_sample_axis_f64(double p, uint32_t dim, bm_cfd_bc bc,
                                       int *i0, int *i1, double *fr)
{
    if (!isfinite(p)) {
        int oob = (bc == BM_CFD_BC_DIRICHLET) ? -1 : 0;
        *i0 = oob;
        *i1 = oob;
        *fr = 0.0;
        return;
    }
    if (bc == BM_CFD_BC_PERIODIC) {
        double fd = (double)dim;
        double w = (p >= -1e15 && p <= 1e15) ? (p - floor(p / fd) * fd)
                                             : fmod(p, fd);
        if (w < 0.0) w += fd;
        if (!(w >= 0.0 && w < fd)) w = 0.0;
        int k0 = (int)floor(w);
        if (k0 < 0) k0 = 0;
        if (k0 >= (int)dim) k0 = (int)dim - 1;
        *i0 = k0;
        *i1 = (k0 + 1 < (int)dim) ? (k0 + 1) : 0;
        *fr = w - (double)k0;
    } else if (bc == BM_CFD_BC_NEUMANN) {
        double hi = (double)(dim - 1u);
        double w = p < 0.0 ? 0.0 : (p > hi ? hi : p);
        int k0 = (int)floor(w);
        if (k0 >= (int)dim - 1) {
            *i0 = (int)dim - 1;
            *i1 = *i0;
            *fr = 0.0;
        } else {
            *i0 = k0;
            *i1 = k0 + 1;
            *fr = w - (double)k0;
        }
    } else {
        if (!(p >= -1.0 && p < (double)dim)) {
            *i0 = -1;
            *i1 = -1;
            *fr = 0.0;
            return;
        }
        int k0 = (int)floor(p);
        *fr = p - (double)k0;
        *i0 = (k0 >= 0 && k0 < (int)dim) ? k0 : -1;
        *i1 = (k0 + 1 >= 0 && k0 + 1 < (int)dim) ? (k0 + 1) : -1;
    }
}

static inline double ref_trilin_f64(const double *a, size_t plane, uint32_t nx,
                                    int ix0, int ix1, int iy0, int iy1, int iz0,
                                    int iz1, double fx, double fy, double fz,
                                    bm_cfd_bc bc, double *lo_o, double *hi_o)
{
    double v000, v100, v010, v110, v001, v101, v011, v111;
    if (bc == BM_CFD_BC_DIRICHLET &&
        (ix0 < 0 || ix1 < 0 || iy0 < 0 || iy1 < 0 || iz0 < 0 || iz1 < 0)) {
#define LD_D64(ix, iy, iz)                                                     \
    (((ix) < 0 || (iy) < 0 || (iz) < 0)                                        \
         ? 0.0                                                                 \
         : a[(size_t)(iz) * plane + (size_t)(iy) * nx + (size_t)(ix)])
        v000 = LD_D64(ix0, iy0, iz0); v100 = LD_D64(ix1, iy0, iz0);
        v010 = LD_D64(ix0, iy1, iz0); v110 = LD_D64(ix1, iy1, iz0);
        v001 = LD_D64(ix0, iy0, iz1); v101 = LD_D64(ix1, iy0, iz1);
        v011 = LD_D64(ix0, iy1, iz1); v111 = LD_D64(ix1, iy1, iz1);
#undef LD_D64
    } else {
        size_t z0 = (size_t)iz0 * plane, z1 = (size_t)iz1 * plane;
        size_t y0 = (size_t)iy0 * nx, y1 = (size_t)iy1 * nx;
        v000 = a[z0 + y0 + (size_t)ix0]; v100 = a[z0 + y0 + (size_t)ix1];
        v010 = a[z0 + y1 + (size_t)ix0]; v110 = a[z0 + y1 + (size_t)ix1];
        v001 = a[z1 + y0 + (size_t)ix0]; v101 = a[z1 + y0 + (size_t)ix1];
        v011 = a[z1 + y1 + (size_t)ix0]; v111 = a[z1 + y1 + (size_t)ix1];
    }
    if (lo_o != NULL) {
        double lo = fmin(fmin(fmin(v000, v100), fmin(v010, v110)),
                         fmin(fmin(v001, v101), fmin(v011, v111)));
        double hi = fmax(fmax(fmax(v000, v100), fmax(v010, v110)),
                         fmax(fmax(v001, v101), fmax(v011, v111)));
        *lo_o = lo;
        *hi_o = hi;
        return 0.0;
    }
    double c00 = v000 + fx * (v100 - v000);
    double c10 = v010 + fx * (v110 - v010);
    double c01 = v001 + fx * (v101 - v001);
    double c11 = v011 + fx * (v111 - v011);
    double c0 = c00 + fy * (c10 - c00);
    double c1 = c01 + fy * (c11 - c01);
    return c0 + fz * (c1 - c0);
}

static bm_status ref_advect_mc_f64(const bm_cfd_advect_desc *d,
                                   const double *phi_in, const double *u,
                                   double *phi_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz, ch = d->channels;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double s = (double)d->dt / (double)d->h;
    const bm_cfd_bc bc = d->bc;
    double *hat = (double *)malloc(n * ch * sizeof(double));
    if (hat == NULL) {
        return BM_ERR_MEMORY;
    }
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS;
    dispatch_apply(parts, q, ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = row + x;
                    int ix0, ix1, iy0, iy1, iz0, iz1;
                    double fx, fy, fz;
                    ref_sample_axis_f64((double)x - s * u[idx], nx, bc, &ix0, &ix1, &fx);
                    ref_sample_axis_f64((double)y - s * u[n + idx], ny, bc, &iy0, &iy1, &fy);
                    ref_sample_axis_f64((double)z - s * u[2u * n + idx], nz, bc, &iz0, &iz1, &fz);
                    for (uint32_t c = 0u; c < ch; c++) {
                        hat[(size_t)c * n + idx] = ref_trilin_f64(
                            phi_in + (size_t)c * n, plane, nx, ix0, ix1, iy0,
                            iy1, iz0, iz1, fx, fy, fz, bc, NULL, NULL);
                    }
                }
            }
        }
    });
    dispatch_apply(parts, q, ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = row + x;
                    double dux = s * u[idx], duy = s * u[n + idx],
                           duz = s * u[2u * n + idx];
                    int rx0, rx1, ry0, ry1, rz0, rz1;
                    double rfx, rfy, rfz;
                    ref_sample_axis_f64((double)x + dux, nx, bc, &rx0, &rx1, &rfx);
                    ref_sample_axis_f64((double)y + duy, ny, bc, &ry0, &ry1, &rfy);
                    ref_sample_axis_f64((double)z + duz, nz, bc, &rz0, &rz1, &rfz);
                    int fx0, fx1, fy0, fy1, fz0, fz1;
                    double ffx, ffy, ffz;
                    ref_sample_axis_f64((double)x - dux, nx, bc, &fx0, &fx1, &ffx);
                    ref_sample_axis_f64((double)y - duy, ny, bc, &fy0, &fy1, &ffy);
                    ref_sample_axis_f64((double)z - duz, nz, bc, &fz0, &fz1, &ffz);
                    for (uint32_t c = 0u; c < ch; c++) {
                        size_t co = (size_t)c * n;
                        double rev = ref_trilin_f64(hat + co, plane, nx, rx0,
                                                    rx1, ry0, ry1, rz0, rz1,
                                                    rfx, rfy, rfz, bc, NULL,
                                                    NULL);
                        double lo = 0.0, hi = 0.0;
                        (void)ref_trilin_f64(phi_in + co, plane, nx, fx0, fx1,
                                             fy0, fy1, fz0, fz1, ffx, ffy, ffz,
                                             bc, &lo, &hi);
                        double corr =
                            hat[co + idx] + 0.5 * (phi_in[co + idx] - rev);
                        if (corr < lo) corr = lo;
                        if (corr > hi) corr = hi;
                        phi_out[co + idx] = corr;
                    }
                }
            }
        }
    });
    free(hat);
    return BM_OK;
}

static inline double ref_mg_ld_f64(const double *p, size_t plane, uint32_t nx,
                                   uint32_t ny, uint32_t nz, int x, int y,
                                   int z, bm_cfd_bc bc, double dg)
{
    double scale = 1.0;
    if (bc == BM_CFD_BC_DIRICHLET) {
        if (dg == 0.0) {
            if (x < 0 || x >= (int)nx || y < 0 || y >= (int)ny || z < 0 ||
                z >= (int)nz)
                return 0.0;
        } else {
            if (x < 0) { x = 0; scale *= -dg; } else if (x >= (int)nx) { x = (int)nx - 1; scale *= -dg; }
            if (y < 0) { y = 0; scale *= -dg; } else if (y >= (int)ny) { y = (int)ny - 1; scale *= -dg; }
            if (z < 0) { z = 0; scale *= -dg; } else if (z >= (int)nz) { z = (int)nz - 1; scale *= -dg; }
        }
    } else if (bc == BM_CFD_BC_NEUMANN) {
        if (x < 0) x = 0; else if (x >= (int)nx) x = (int)nx - 1;
        if (y < 0) y = 0; else if (y >= (int)ny) y = (int)ny - 1;
        if (z < 0) z = 0; else if (z >= (int)nz) z = (int)nz - 1;
    } else {
        if (x < 0) x += (int)nx; else if (x >= (int)nx) x -= (int)nx;
        if (y < 0) y += (int)ny; else if (y >= (int)ny) y -= (int)ny;
        if (z < 0) z += (int)nz; else if (z >= (int)nz) z -= (int)nz;
    }
    return scale * p[(size_t)z * plane + (size_t)y * nx + (size_t)x];
}

static void ref_mg_rbgs_f64(double *p, const double *rhs, uint32_t nx,
                            uint32_t ny, uint32_t nz, double h, bm_cfd_bc bc,
                            double dg, uint32_t iters)
{
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double h2 = h * h;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts =
        n >= 4096u ? (nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS) : 1u;
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            void (^blk)(size_t) = ^(size_t pt) {
                uint32_t z0 = (uint32_t)((nz * pt) / parts);
                uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
                for (uint32_t z = z0; z < z1; z++) {
                    int zint = (z > 0u && z + 1u < nz);
                    for (uint32_t y = 0u; y < ny; y++) {
                        int yint = (y > 0u && y + 1u < ny);
                        size_t row = (size_t)z * plane + (size_t)y * nx;
                        for (uint32_t x = (y + z + col) & 1u; x < nx; x += 2u) {
                            size_t idx = row + x;
                            if (zint && yint && x > 0u && x + 1u < nx) {
                                double s = (p[idx - 1u] + p[idx + 1u]) +
                                           (p[idx - nx] + p[idx + nx]) +
                                           (p[idx - plane] + p[idx + plane]);
                                p[idx] = (s + h2 * rhs[idx]) / 6.0;
                            } else if (bc == BM_CFD_BC_DIRICHLET && dg > 0.0) {
                                double s = 0.0;
                                int oob = 0;
                                if (x > 0u) s += p[idx - 1u]; else oob++;
                                if (x + 1u < nx) s += p[idx + 1u]; else oob++;
                                if (y > 0u) s += p[idx - nx]; else oob++;
                                if (y + 1u < ny) s += p[idx + nx]; else oob++;
                                if (z > 0u) s += p[idx - plane]; else oob++;
                                if (z + 1u < nz) s += p[idx + plane]; else oob++;
                                p[idx] = (s + h2 * rhs[idx]) / (6.0 + dg * (double)oob);
                            } else {
                                double s =
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0) +
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0) +
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0) +
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0) +
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0) +
                                    ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0);
                                p[idx] = (s + h2 * rhs[idx]) / 6.0;
                            }
                        }
                    }
                }
            };
            if (parts <= 1u) blk(0u);
            else dispatch_apply(parts, q, blk);
        }
    }
}

static bm_status ref_poisson_mg_f64(const bm_cfd_poisson_desc *desc,
                                    const double *rhs0, double *p0)
{
    uint32_t nl = bm_cfd_mg_level_count(desc->nx, desc->ny, desc->nz);
    uint32_t nx[BM_CFD_MG_MAX_LEVELS], ny[BM_CFD_MG_MAX_LEVELS],
        nz[BM_CFD_MG_MAX_LEVELS];
    double h[BM_CFD_MG_MAX_LEVELS];
    double *lp[BM_CFD_MG_MAX_LEVELS] = {0};
    double *lrhs[BM_CFD_MG_MAX_LEVELS] = {0};
    nx[0] = desc->nx; ny[0] = desc->ny; nz[0] = desc->nz; h[0] = (double)desc->h;
    lp[0] = p0; lrhs[0] = (double *)rhs0;
    size_t n0 = (size_t)nx[0] * ny[0] * nz[0];
    double *rtmp = (double *)malloc(n0 * sizeof(double));
    if (rtmp == NULL) {
        return BM_ERR_MEMORY;
    }
    for (uint32_t l = 1u; l < nl; l++) {
        nx[l] = nx[l - 1u] >> 1; ny[l] = ny[l - 1u] >> 1; nz[l] = nz[l - 1u] >> 1;
        h[l] = h[l - 1u] * 2.0;
        size_t sz = (size_t)nx[l] * ny[l] * nz[l];
        lp[l] = (double *)calloc(sz, sizeof(double));
        lrhs[l] = (double *)calloc(sz, sizeof(double));
        if (lp[l] == NULL || lrhs[l] == NULL) {
            free(rtmp);
            for (uint32_t k = 1u; k <= l; k++) { free(lp[k]); free(lrhs[k]); }
            return BM_ERR_MEMORY;
        }
    }
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const bm_cfd_bc bc = desc->bc;

    for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
        if (nl == 1u) {
            ref_mg_rbgs_f64(p0, rhs0, nx[0], ny[0], nz[0], h[0], bc, 0.0,
                            desc->coarse_iters);
            continue;
        }
        for (uint32_t l = 0u; l + 1u < nl; l++) {
            double dg = vs_mg_dir_ghost_f64(bc, l);
            ref_mg_rbgs_f64(lp[l], lrhs[l], nx[l], ny[l], nz[l], h[l], bc, dg,
                            desc->nu_pre);
            uint32_t fnx = nx[l], fny = ny[l], fnz = nz[l];
            uint32_t cnx = nx[l + 1u], cny = ny[l + 1u], cnz = nz[l + 1u];
            size_t fp = (size_t)fnx * fny, cp = (size_t)cnx * cny;
            double ih2 = 1.0 / (h[l] * h[l]);
            double *pl = lp[l], *rl = lrhs[l], *rc = lrhs[l + 1u];
            size_t parts = fnz < CFD_VS_GCD_PARTS ? fnz : CFD_VS_GCD_PARTS;
            dispatch_apply(parts, q, ^(size_t pt) {
                uint32_t z0 = (uint32_t)((fnz * pt) / parts);
                uint32_t z1 = (uint32_t)((fnz * (pt + 1u)) / parts);
                for (uint32_t z = z0; z < z1; z++) {
                    for (uint32_t y = 0u; y < fny; y++) {
                        for (uint32_t x = 0u; x < fnx; x++) {
                            size_t idx = (size_t)z * fp + (size_t)y * fnx + x;
                            double s =
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x - 1, (int)y, (int)z, bc, dg) +
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x + 1, (int)y, (int)z, bc, dg) +
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x, (int)y - 1, (int)z, bc, dg) +
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x, (int)y + 1, (int)z, bc, dg) +
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x, (int)y, (int)z - 1, bc, dg) +
                                ref_mg_ld_f64(pl, fp, fnx, fny, fnz, (int)x, (int)y, (int)z + 1, bc, dg);
                            rtmp[idx] = rl[idx] - (6.0 * pl[idx] - s) * ih2;
                        }
                    }
                }
            });
            for (uint32_t cz = 0u; cz < cnz; cz++) {
                for (uint32_t cy = 0u; cy < cny; cy++) {
                    for (uint32_t cx = 0u; cx < cnx; cx++) {
                        size_t b0 = (size_t)(2u * cz) * fp +
                                    (size_t)(2u * cy) * fnx + (2u * cx);
                        size_t b1 = b0 + fp;
                        rc[(size_t)cz * cp + (size_t)cy * cnx + cx] =
                            0.125 * (rtmp[b0] + rtmp[b0 + 1u] + rtmp[b0 + fnx] +
                                     rtmp[b0 + fnx + 1u] + rtmp[b1] +
                                     rtmp[b1 + 1u] + rtmp[b1 + fnx] +
                                     rtmp[b1 + fnx + 1u]);
                    }
                }
            }
            memset(lp[l + 1u], 0, (size_t)cnx * cny * cnz * sizeof(double));
        }
        uint32_t bot = nl - 1u;
        ref_mg_rbgs_f64(lp[bot], lrhs[bot], nx[bot], ny[bot], nz[bot], h[bot],
                        bc, vs_mg_dir_ghost_f64(bc, bot), desc->coarse_iters);
        for (uint32_t l = nl - 1u; l > 0u; l--) {
            uint32_t f = l - 1u;
            double l_dg = vs_mg_dir_ghost_f64(bc, l);
            double f_dg = vs_mg_dir_ghost_f64(bc, f);
            uint32_t fnx = nx[f], fny = ny[f], fnz = nz[f];
            uint32_t cnx = nx[l], cny = ny[l], cnz = nz[l];
            size_t fp = (size_t)fnx * fny, cp = (size_t)cnx * cny;
            double *pf = lp[f], *ec = lp[l];
            size_t parts = fnz < CFD_VS_GCD_PARTS ? fnz : CFD_VS_GCD_PARTS;
            dispatch_apply(parts, q, ^(size_t pt) {
                uint32_t fz0 = (uint32_t)((fnz * pt) / parts);
                uint32_t fz1 = (uint32_t)((fnz * (pt + 1u)) / parts);
                for (uint32_t fz = fz0; fz < fz1; fz++) {
                    int cz0 = (int)(fz >> 1), cz1 = cz0 + ((fz & 1u) ? 1 : -1);
                    for (uint32_t fy = 0u; fy < fny; fy++) {
                        int cy0 = (int)(fy >> 1), cy1 = cy0 + ((fy & 1u) ? 1 : -1);
                        for (uint32_t fx = 0u; fx < fnx; fx++) {
                            int cx0 = (int)(fx >> 1), cx1 = cx0 + ((fx & 1u) ? 1 : -1);
                            double v000 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx0, cy0, cz0, bc, l_dg);
                            double v100 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx1, cy0, cz0, bc, l_dg);
                            double v010 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx0, cy1, cz0, bc, l_dg);
                            double v110 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx1, cy1, cz0, bc, l_dg);
                            double v001 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx0, cy0, cz1, bc, l_dg);
                            double v101 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx1, cy0, cz1, bc, l_dg);
                            double v011 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx0, cy1, cz1, bc, l_dg);
                            double v111 = ref_mg_ld_f64(ec, cp, cnx, cny, cnz, cx1, cy1, cz1, bc, l_dg);
                            double c00 = 0.75 * v000 + 0.25 * v100;
                            double c10 = 0.75 * v010 + 0.25 * v110;
                            double c01 = 0.75 * v001 + 0.25 * v101;
                            double c11 = 0.75 * v011 + 0.25 * v111;
                            double c0 = 0.75 * c00 + 0.25 * c10;
                            double c1 = 0.75 * c01 + 0.25 * c11;
                            pf[(size_t)fz * fp + (size_t)fy * fnx + fx] +=
                                0.75 * c0 + 0.25 * c1;
                        }
                    }
                }
            });
            ref_mg_rbgs_f64(lp[f], lrhs[f], fnx, fny, fnz, h[f], bc, f_dg,
                            desc->nu_post);
        }
    }
    free(rtmp);
    for (uint32_t l = 1u; l < nl; l++) {
        free(lp[l]);
        free(lrhs[l]);
    }
    return BM_OK;
}

static void ref_div_f64(const bm_cfd_proj_desc *d, const double *u,
                        double *div_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double coef = (double)d->scale / (2.0 * (double)d->h);
    const bm_cfd_bc bc = d->bc;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS;
    dispatch_apply(parts, q, ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    double dx = ref_mg_ld_f64(u, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0) -
                                ref_mg_ld_f64(u, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0);
                    double dy = ref_mg_ld_f64(u + n, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0) -
                                ref_mg_ld_f64(u + n, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0);
                    double dz = ref_mg_ld_f64(u + 2u * n, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0) -
                                ref_mg_ld_f64(u + 2u * n, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0);
                    div_out[(size_t)z * plane + (size_t)y * nx + x] =
                        coef * (dx + dy + dz);
                }
            }
        }
    });
}

static void ref_project_f64(const bm_cfd_proj_desc *d, const double *u_in,
                            const double *p, double *u_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t plane = (size_t)nx * ny, n = plane * nz;
    const double coef = (double)d->scale / (2.0 * (double)d->h);
    const bm_cfd_bc bc = d->bc;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const size_t parts = nz < CFD_VS_GCD_PARTS ? nz : CFD_VS_GCD_PARTS;
    dispatch_apply(parts, q, ^(size_t pt) {
        uint32_t z0 = (uint32_t)((nz * pt) / parts);
        uint32_t z1 = (uint32_t)((nz * (pt + 1u)) / parts);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = (size_t)z * plane + (size_t)y * nx + x;
                    double gx = ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x + 1, (int)y, (int)z, bc, 0.0) -
                                ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x - 1, (int)y, (int)z, bc, 0.0);
                    double gy = ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y + 1, (int)z, bc, 0.0) -
                                ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y - 1, (int)z, bc, 0.0);
                    double gz = ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y, (int)z + 1, bc, 0.0) -
                                ref_mg_ld_f64(p, plane, nx, ny, nz, (int)x, (int)y, (int)z - 1, bc, 0.0);
                    u_out[idx] = u_in[idx] - coef * gx;
                    u_out[n + idx] = u_in[n + idx] - coef * gy;
                    u_out[2u * n + idx] = u_in[2u * n + idx] - coef * gz;
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// MPSGraph Baseline Builders (Div+Project & 2-V-Cycle Geometric Multigrid)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mpsg_sum6_zero_pad(MPSGraph *g, MPSGraphTensor *t,
                                          uint32_t nz, uint32_t ny, uint32_t nx)
{
    MPSGraphTensor *pad = [g padTensor:t
                       withPaddingMode:MPSGraphPaddingModeConstant
                           leftPadding:@[@1, @1, @1]
                          rightPadding:@[@1, @1, @1]
                         constantValue:0.0
                                  name:nil];
    NSArray<NSNumber *> *st = @[@1, @1, @1];
    MPSGraphTensor *xm = [g sliceTensor:pad starts:@[@1, @1, @0] ends:@[@(nz + 1u), @(ny + 1u), @(nx)] strides:st name:nil];
    MPSGraphTensor *xp = [g sliceTensor:pad starts:@[@1, @1, @2] ends:@[@(nz + 1u), @(ny + 1u), @(nx + 2u)] strides:st name:nil];
    MPSGraphTensor *ym = [g sliceTensor:pad starts:@[@1, @0, @1] ends:@[@(nz + 1u), @(ny), @(nx + 1u)] strides:st name:nil];
    MPSGraphTensor *yp = [g sliceTensor:pad starts:@[@1, @2, @1] ends:@[@(nz + 1u), @(ny + 2u), @(nx + 1u)] strides:st name:nil];
    MPSGraphTensor *zm = [g sliceTensor:pad starts:@[@0, @1, @1] ends:@[@(nz), @(ny + 1u), @(nx + 1u)] strides:st name:nil];
    MPSGraphTensor *zp = [g sliceTensor:pad starts:@[@2, @1, @1] ends:@[@(nz + 2u), @(ny + 1u), @(nx + 1u)] strides:st name:nil];
    MPSGraphTensor *s = [g additionWithPrimaryTensor:xm secondaryTensor:xp name:nil];
    s = [g additionWithPrimaryTensor:s secondaryTensor:ym name:nil];
    s = [g additionWithPrimaryTensor:s secondaryTensor:yp name:nil];
    s = [g additionWithPrimaryTensor:s secondaryTensor:zm name:nil];
    s = [g additionWithPrimaryTensor:s secondaryTensor:zp name:nil];
    return s;
}

static MPSGraphTensor *mpsg_prolong_axis(MPSGraph *g, MPSGraphTensor *e,
                                         uint32_t d0, uint32_t d1, uint32_t d2,
                                         int axis, float dg)
{
    uint32_t dims[3] = {d0, d1, d2};
    uint32_t nc = dims[axis];
    MPSGraphTensor *t_mdg = [g constantWithScalar:(double)(-dg) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c75 = [g constantWithScalar:0.75 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c25 = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *left_b = [g sliceTensor:e dimension:axis start:0 length:1 name:nil];
    MPSGraphTensor *right_b = [g sliceTensor:e dimension:axis start:(NSInteger)(nc - 1u) length:1 name:nil];
    MPSGraphTensor *g_left = [g multiplicationWithPrimaryTensor:left_b secondaryTensor:t_mdg name:nil];
    MPSGraphTensor *g_right = [g multiplicationWithPrimaryTensor:right_b secondaryTensor:t_mdg name:nil];

    MPSGraphTensor *em_body = [g sliceTensor:e dimension:axis start:0 length:(NSInteger)(nc - 1u) name:nil];
    MPSGraphTensor *ep_body = [g sliceTensor:e dimension:axis start:1 length:(NSInteger)(nc - 1u) name:nil];
    MPSGraphTensor *e_prev = [g concatTensors:@[g_left, em_body] dimension:axis name:nil];
    MPSGraphTensor *e_next = [g concatTensors:@[ep_body, g_right] dimension:axis name:nil];

    MPSGraphTensor *e75 = [g multiplicationWithPrimaryTensor:e secondaryTensor:c75 name:nil];
    MPSGraphTensor *even = [g additionWithPrimaryTensor:e75
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:e_prev secondaryTensor:c25 name:nil]
                                                   name:nil];
    MPSGraphTensor *odd = [g additionWithPrimaryTensor:e75
                                       secondaryTensor:[g multiplicationWithPrimaryTensor:e_next secondaryTensor:c25 name:nil]
                                                  name:nil];
    MPSGraphTensor *stk = [g stackTensors:@[even, odd] axis:(axis + 1) name:nil];
    dims[axis] = nc * 2u;
    return [g reshapeTensor:stk withShape:@[@(dims[0]), @(dims[1]), @(dims[2])] name:nil];
}

static void build_poisson_mpsg_cands(cfd_vs_state *st,
                                     NSMutableArray<BMVsCfdCand *> *cands)
{
    const bm_cfd_poisson_desc *desc = &st->poi_desc;
    const uint32_t nl = st->b_mg.nl;
    @try {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *sh0 = @[@(st->nz), @(st->ny), @(st->nx)];
        MPSGraphTensor *t_rhs0 = [g placeholderWithShape:sh0
                                                dataType:MPSDataTypeFloat32
                                                    name:@"rhs0"];
        MPSGraphTensor *t_p0 = [g placeholderWithShape:sh0
                                              dataType:MPSDataTypeFloat32
                                                  name:@"p0"];

        // Precompute boolean red masks and Dirichlet degree/inv_deg constants per level
        NSMutableArray<MPSGraphTensor *> *red_masks = [NSMutableArray new];
        NSMutableArray<MPSGraphTensor *> *deg_tensors = [NSMutableArray new];
        NSMutableArray<MPSGraphTensor *> *inv_deg_tensors = [NSMutableArray new];
        for (uint32_t l = 0u; l < nl; l++) {
            uint32_t lx = st->b_mg.nx[l], ly = st->b_mg.ny[l], lz = st->b_mg.nz[l];
            size_t ln = (size_t)lx * ly * lz;
            float dg = vs_mg_dir_ghost_f32(desc->bc, l);
            NSMutableData *mdata = [NSMutableData dataWithLength:ln];
            NSMutableData *ddata = [NSMutableData dataWithLength:ln * sizeof(float)];
            NSMutableData *idata = [NSMutableData dataWithLength:ln * sizeof(float)];
            uint8_t *mb = (uint8_t *)mdata.mutableBytes;
            float *db = (float *)ddata.mutableBytes;
            float *ib = (float *)idata.mutableBytes;
            for (uint32_t z = 0u; z < lz; z++) {
                for (uint32_t y = 0u; y < ly; y++) {
                    for (uint32_t x = 0u; x < lx; x++) {
                        size_t idx = ((size_t)z * ly + y) * lx + x;
                        mb[idx] = (uint8_t)(((x + y + z) & 1u) == 0u ? 1u : 0u);
                        int oob = (x == 0u) + (x + 1u == lx) + (y == 0u) +
                                  (y + 1u == ly) + (z == 0u) + (z + 1u == lz);
                        float d = 6.0f + dg * (float)oob;
                        db[idx] = d;
                        ib[idx] = 1.0f / d;
                    }
                }
            }
            NSArray<NSNumber *> *lsh = @[@(lz), @(ly), @(lx)];
            [red_masks addObject:[g constantWithData:mdata shape:lsh dataType:MPSDataTypeBool]];
            [deg_tensors addObject:[g constantWithData:ddata shape:lsh dataType:MPSDataTypeFloat32]];
            [inv_deg_tensors addObject:[g constantWithData:idata shape:lsh dataType:MPSDataTypeFloat32]];
        }

        MPSGraphTensor *(^rbgs_sweeps)(MPSGraphTensor *, MPSGraphTensor *, uint32_t, uint32_t) =
            ^MPSGraphTensor *(MPSGraphTensor *p, MPSGraphTensor *rhs, uint32_t l, uint32_t iters) {
            uint32_t lx = st->b_mg.nx[l], ly = st->b_mg.ny[l], lz = st->b_mg.nz[l];
            float h = st->b_mg.h[l];
            MPSGraphTensor *t_h2 = [g constantWithScalar:(double)(h * h) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *h2_rhs = [g multiplicationWithPrimaryTensor:rhs secondaryTensor:t_h2 name:nil];
            MPSGraphTensor *rmask = red_masks[l];
            MPSGraphTensor *invd = inv_deg_tensors[l];
            MPSGraphTensor *cur = p;
            for (uint32_t it = 0u; it < iters; it++) {
                // Red
                MPSGraphTensor *s0 = mpsg_sum6_zero_pad(g, cur, lz, ly, lx);
                MPSGraphTensor *u0 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:s0 secondaryTensor:h2_rhs name:nil]
                                                        secondaryTensor:invd name:nil];
                cur = [g selectWithPredicateTensor:rmask truePredicateTensor:u0 falsePredicateTensor:cur name:nil];
                // Black
                MPSGraphTensor *s1 = mpsg_sum6_zero_pad(g, cur, lz, ly, lx);
                MPSGraphTensor *u1 = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:s1 secondaryTensor:h2_rhs name:nil]
                                                        secondaryTensor:invd name:nil];
                cur = [g selectWithPredicateTensor:rmask truePredicateTensor:cur falsePredicateTensor:u1 name:nil];
            }
            return cur;
        };

        NSMutableArray<MPSGraphTensor *> *lp = [NSMutableArray arrayWithCapacity:nl];
        NSMutableArray<MPSGraphTensor *> *lr = [NSMutableArray arrayWithCapacity:nl];
        for (uint32_t l = 0u; l < nl; l++) {
            [lp addObject:t_p0];
            [lr addObject:t_rhs0];
        }
        lp[0] = t_p0;
        lr[0] = t_rhs0;

        for (uint32_t v = 0u; v < desc->n_vcycles; v++) {
            if (nl == 1u) {
                lp[0] = rbgs_sweeps(lp[0], lr[0], 0u, desc->coarse_iters);
                continue;
            }
            for (uint32_t l = 0u; l + 1u < nl; l++) {
                lp[l] = rbgs_sweeps(lp[l], lr[l], l, desc->nu_pre);
                uint32_t lx = st->b_mg.nx[l], ly = st->b_mg.ny[l], lz = st->b_mg.nz[l];
                uint32_t cx = st->b_mg.nx[l + 1u], cy = st->b_mg.ny[l + 1u], cz = st->b_mg.nz[l + 1u];
                MPSGraphTensor *s = mpsg_sum6_zero_pad(g, lp[l], lz, ly, lx);
                MPSGraphTensor *dp = [g multiplicationWithPrimaryTensor:deg_tensors[l] secondaryTensor:lp[l] name:nil];
                MPSGraphTensor *ih2 = [g constantWithScalar:(double)(1.0f / (st->b_mg.h[l] * st->b_mg.h[l]))
                                                   dataType:MPSDataTypeFloat32];
                MPSGraphTensor *ap = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:dp secondaryTensor:s name:nil]
                                                        secondaryTensor:ih2 name:nil];
                MPSGraphTensor *res = [g subtractionWithPrimaryTensor:lr[l] secondaryTensor:ap name:nil];
                // 2x2x2 mean restriction
                MPSGraphTensor *r6 = [g reshapeTensor:res
                                            withShape:@[@(cz), @2, @(cy), @2, @(cx), @2]
                                                 name:nil];
                MPSGraphTensor *rc = [g meanOfTensor:r6 axes:@[@1, @3, @5] name:nil];
                lr[l + 1u] = [g reshapeTensor:rc withShape:@[@(cz), @(cy), @(cx)] name:nil];
                lp[l + 1u] = [g constantWithScalar:0.0 shape:@[@(cz), @(cy), @(cx)] dataType:MPSDataTypeFloat32];
            }
            uint32_t bot = nl - 1u;
            lp[bot] = rbgs_sweeps(lp[bot], lr[bot], bot, desc->coarse_iters);
            for (uint32_t l = nl - 1u; l > 0u; l--) {
                uint32_t f = l - 1u;
                float l_dg = vs_mg_dir_ghost_f32(desc->bc, l);
                uint32_t cx = st->b_mg.nx[l], cy = st->b_mg.ny[l], cz = st->b_mg.nz[l];
                MPSGraphTensor *ec = lp[l];
                ec = mpsg_prolong_axis(g, ec, cz, cy, cx, 2, l_dg);
                ec = mpsg_prolong_axis(g, ec, cz, cy, cx * 2u, 1, l_dg);
                ec = mpsg_prolong_axis(g, ec, cz, cy * 2u, cx * 2u, 0, l_dg);
                lp[f] = [g additionWithPrimaryTensor:lp[f] secondaryTensor:ec name:nil];
                lp[f] = rbgs_sweeps(lp[f], lr[f], f, desc->nu_post);
            }
        }

        MPSGraphTensorData *td_rhs = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in0
                        shape:sh0
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_pin = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_in1
                        shape:sh0
                     dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_pout = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->b_out0
                        shape:sh0
                     dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.mg", g,
                          @{t_rhs0 : td_rhs, t_p0 : td_pin}, @{lp[0] : td_pout});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

static void build_div_proj_mpsg_cands(cfd_vs_state *st,
                                      NSMutableArray<BMVsCfdCand *> *cands)
{
    const uint32_t nx = st->nx, ny = st->ny, nz = st->nz;
    @try {
        MPSGraph *g = [MPSGraph new];
        NSArray<NSNumber *> *ush = @[@3, @(nz), @(ny), @(nx)];
        NSArray<NSNumber *> *psh = @[@(nz), @(ny), @(nx)];
        MPSGraphTensor *tu = [g placeholderWithShape:ush
                                            dataType:MPSDataTypeFloat32
                                                name:@"u_in"];
        MPSGraphTensor *tp = [g placeholderWithShape:psh
                                            dataType:MPSDataTypeFloat32
                                                name:@"p_in"];

        MPSGraphTensor *ux = [g reshapeTensor:[g sliceTensor:tu dimension:0 start:0 length:1 name:nil] withShape:psh name:nil];
        MPSGraphTensor *uy = [g reshapeTensor:[g sliceTensor:tu dimension:0 start:1 length:1 name:nil] withShape:psh name:nil];
        MPSGraphTensor *uz = [g reshapeTensor:[g sliceTensor:tu dimension:0 start:2 length:1 name:nil] withShape:psh name:nil];

        NSArray<NSNumber *> *st3 = @[@1, @1, @1];
        MPSGraphTensor *ux_p = [g padTensor:ux withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @0, @1] rightPadding:@[@0, @0, @1] constantValue:0.0 name:nil];
        MPSGraphTensor *uy_p = [g padTensor:uy withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@0, @1, @0] rightPadding:@[@0, @1, @0] constantValue:0.0 name:nil];
        MPSGraphTensor *uz_p = [g padTensor:uz withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@1, @0, @0] rightPadding:@[@1, @0, @0] constantValue:0.0 name:nil];

        MPSGraphTensor *dx = [g subtractionWithPrimaryTensor:[g sliceTensor:ux_p starts:@[@0, @0, @2] ends:@[@(nz), @(ny), @(nx + 2u)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:ux_p starts:@[@0, @0, @0] ends:@[@(nz), @(ny), @(nx)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *dy = [g subtractionWithPrimaryTensor:[g sliceTensor:uy_p starts:@[@0, @2, @0] ends:@[@(nz), @(ny + 2u), @(nx)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:uy_p starts:@[@0, @0, @0] ends:@[@(nz), @(ny), @(nx)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *dz = [g subtractionWithPrimaryTensor:[g sliceTensor:uz_p starts:@[@2, @0, @0] ends:@[@(nz + 2u), @(ny), @(nx)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:uz_p starts:@[@0, @0, @0] ends:@[@(nz), @(ny), @(nx)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *dcoef = [g constantWithScalar:(double)(st->div_desc.scale / (2.0f * st->div_desc.h))
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_div = [g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dx secondaryTensor:dy name:nil]
                                                                                secondaryTensor:dz name:nil]
                                                   secondaryTensor:dcoef name:@"div_out"];

        MPSGraphTensor *pp = [g padTensor:tp withPaddingMode:MPSGraphPaddingModeConstant leftPadding:@[@1, @1, @1] rightPadding:@[@1, @1, @1] constantValue:0.0 name:nil];
        MPSGraphTensor *gx = [g subtractionWithPrimaryTensor:[g sliceTensor:pp starts:@[@1, @1, @2] ends:@[@(nz + 1u), @(ny + 1u), @(nx + 2u)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:pp starts:@[@1, @1, @0] ends:@[@(nz + 1u), @(ny + 1u), @(nx)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *gy = [g subtractionWithPrimaryTensor:[g sliceTensor:pp starts:@[@1, @2, @1] ends:@[@(nz + 1u), @(ny + 2u), @(nx + 1u)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:pp starts:@[@1, @0, @1] ends:@[@(nz + 1u), @(ny), @(nx + 1u)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *gz = [g subtractionWithPrimaryTensor:[g sliceTensor:pp starts:@[@2, @1, @1] ends:@[@(nz + 2u), @(ny + 1u), @(nx + 1u)] strides:st3 name:nil]
                                             secondaryTensor:[g sliceTensor:pp starts:@[@0, @1, @1] ends:@[@(nz), @(ny + 1u), @(nx + 1u)] strides:st3 name:nil]
                                                        name:nil];
        MPSGraphTensor *grad_p = [g stackTensors:@[gx, gy, gz] axis:0 name:nil];
        MPSGraphTensor *pcoef = [g constantWithScalar:(double)(st->proj_desc.scale / (2.0f * st->proj_desc.h))
                                           dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_uout = [g subtractionWithPrimaryTensor:tu
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:grad_p secondaryTensor:pcoef name:nil]
                                                            name:@"u_out"];

        MPSGraphTensorData *td_u = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:ush dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:psh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_div = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:psh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_uo = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:ush dataType:MPSDataTypeFloat32];
        add_mpsg_variants(cands, @"mpsg.divproj", g,
                          @{tu : td_u, tp : td_p},
                          @{t_div : td_div, t_uout : td_uo});
    } @catch (NSException *ex) {
        (void)ex;
    }
}

// ---------------------------------------------------------------------------
// Execution, Trialing, Verification, and Sampling
// ---------------------------------------------------------------------------

static bm_status run_ours_once(cfd_vs_state *st)
{
    switch (st->which) {
    case CFD_VS_LBM_GPU_4STEP:
    case CFD_VS_LBM_HETERO_1STEP:
        return bm_gpu_cfd_lbm_d3q19_step_f32(
            st->eng, &st->lbm_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, NULL, NULL, NULL);
    case CFD_VS_ADVECT_HETERO:
        return bm_gpu_cfd_advect_f32(
            st->eng, &st->adv_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out0, NULL,
            NULL);
    case CFD_VS_POISSON_MG_GPU:
        return bm_gpu_cfd_poisson_mg_f32(
            st->eng, &st->poi_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, NULL, NULL);
    case CFD_VS_DIV_PROJ_HETERO: {
        bm_status rc = bm_gpu_cfd_divergence_f32(
            st->eng, &st->div_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, NULL, NULL);
        if (rc != BM_OK) {
            return rc;
        }
        return bm_gpu_cfd_project_f32(
            st->eng, &st->proj_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_in1, (__bridge void *)st->o_out1, NULL,
            NULL);
    }
    case CFD_VS_NS_STEP_GPU:
        return bm_gpu_cfd_ns_step_f32(
            st->eng, &st->ns_desc, (__bridge void *)st->o_in0,
            (__bridge void *)st->o_out0, (__bridge void *)st->o_out1, NULL,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(cfd_vs_state *st, BMVsCfdCand *cand,
                               int use_event)
{
    if (cand.kind == CFD_CAND_MPSGRAPH) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_cfd_vs_queue];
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
            return wait_cb_vs(mcb, use_event, NULL);
        }
    }
    const int multi = (cand.kind == CFD_CAND_GCD_10C) ? 1 : 0;
    switch (st->which) {
    case CFD_VS_LBM_GPU_4STEP:
    case CFD_VS_LBM_HETERO_1STEP:
        base_lbm_run(&st->lbm_desc, (float *)st->b_in0.contents,
                     (float *)st->b_in1.contents, multi);
        return BM_OK;
    case CFD_VS_ADVECT_HETERO:
        base_advect_mc_run(&st->adv_desc, (const float *)st->b_in0.contents,
                           (const float *)st->b_in1.contents, st->b_hat,
                           (float *)st->b_out0.contents, multi);
        return BM_OK;
    case CFD_VS_POISSON_MG_GPU:
        base_poisson_mg_run(&st->poi_desc, (const float *)st->b_in0.contents,
                            (float *)st->b_out0.contents, &st->b_mg, multi);
        return BM_OK;
    case CFD_VS_DIV_PROJ_HETERO:
        base_div_run(&st->div_desc, (const float *)st->b_in0.contents,
                     (float *)st->b_out0.contents, multi);
        base_project_run(&st->proj_desc, (const float *)st->b_in0.contents,
                         (const float *)st->b_in1.contents,
                         (float *)st->b_out1.contents, multi);
        return BM_OK;
    case CFD_VS_NS_STEP_GPU:
        base_ns_step_run(st, (const float *)st->b_in0.contents,
                         (float *)st->b_out0.contents,
                         (float *)st->b_out1.contents, multi);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void verify_array_f32_f64(const float *got, const double *ref, size_t n,
                                 double *max_abs_o, double *rel_l2_o,
                                 double *max_ref_o, int *nonfinite_o)
{
    double ma = 0.0, mr = 0.0, num = 0.0, den = 0.0;
    int nf = 0;
    for (size_t i = 0u; i < n; i++) {
        float fv = got[i];
        if (!isfinite(fv)) {
            nf = 1;
            continue;
        }
        double ar = fabs(ref[i]);
        if (ar > mr) mr = ar;
        double d = (double)fv - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    *max_abs_o = ma;
    *rel_l2_o = den > 0.0 ? sqrt(num / den) : sqrt(num);
    *max_ref_o = mr;
    *nonfinite_o = nf;
}

static void verify_side(cfd_vs_state *st, const cfd_vs_ref *ref, int side,
                        int corrupt, int *pass_out, char *text,
                        size_t text_size)
{
    float *p0 = NULL, *p1 = NULL;
    if (side == VS_OURS) {
        if (st->which == CFD_VS_LBM_GPU_4STEP) {
            p0 = (float *)st->o_in0.contents;
        } else if (st->which == CFD_VS_LBM_HETERO_1STEP) {
            p0 = (float *)st->o_in1.contents;
        } else {
            p0 = (float *)st->o_out0.contents;
            p1 = st->o_out1 != nil ? (float *)st->o_out1.contents : NULL;
        }
    } else {
        if (st->which == CFD_VS_LBM_GPU_4STEP) {
            p0 = (float *)st->b_in0.contents;
        } else if (st->which == CFD_VS_LBM_HETERO_1STEP) {
            p0 = (float *)st->b_in1.contents;
        } else {
            p0 = (float *)st->b_out0.contents;
            p1 = st->b_out1 != nil ? (float *)st->b_out1.contents : NULL;
        }
    }
    float saved = p0[0];
    if (corrupt) {
        p0[0] = NAN;
    }

    double ma0 = 0.0, rl0 = 0.0, mr0 = 0.0;
    double ma1 = 0.0, rl1 = 0.0, mr1 = 0.0;
    int nf0 = 0, nf1 = 0;
    verify_array_f32_f64(p0, ref->out0, ref->n0, &ma0, &rl0, &mr0, &nf0);
    if (ref->n1 > 0u && p1 != NULL && ref->out1 != NULL) {
        verify_array_f32_f64(p1, ref->out1, ref->n1, &ma1, &rl1, &mr1, &nf1);
    }
    if (corrupt) {
        p0[0] = saved;
    }

    const double ma = ma0 > ma1 ? ma0 : ma1;
    const double rl = rl0 > rl1 ? rl0 : rl1;
    const double tol_rel = 1e-3;
    const double tol_abs = (st->which == CFD_VS_NS_STEP_GPU) ? 1e-2 : 5e-4;
    const int ok0 = (!nf0 && rl0 < tol_rel && ma0 < tol_abs + tol_rel * mr0);
    const int ok1 =
        (ref->n1 == 0u || p1 == NULL || ref->out1 == NULL)
            ? 1
            : (!nf1 && rl1 < tol_rel && ma1 < tol_abs + tol_rel * mr1);
    const int nf = nf0 || nf1;
    const int ok = ok0 && ok1;
    *pass_out = ok;
    if (nf) {
        snprintf(text, text_size, "FAIL non-finite output (checked %zu elems)",
                 ref->n0 + ref->n1);
    } else {
        snprintf(text, text_size, "max_abs=%.3g rel_l2=%.3g (%zu elems)", ma,
                 rl, ref->n0 + ref->n1);
    }
}

static bm_status trial_cand(cfd_vs_state *st, BMVsCfdCand *cand, int use_event,
                            double *median_ns_out)
{
    uint64_t t_warm0 = bm_cpu_now_ns();
    do {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) {
            return rc;
        }
    } while (bm_cpu_now_ns() - t_warm0 < CFD_VS_TRIAL_WARM_NS);

    double samples[CFD_VS_TRIAL_SAMPLES];
    for (int i = 0; i < CFD_VS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) {
            return rc;
        }
        samples[i] = (double)(t1 - t0);
    }
    *median_ns_out = median_double(samples, CFD_VS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status cfd_vs_sample(void *state, int side, uint32_t calls,
                               uint64_t *ns)
{
    cfd_vs_state *st = (cfd_vs_state *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_cand_once(st, st->winner, st->winner.useEvent);
        if (rc != BM_OK) {
            return rc;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

bm_status vs_cfd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "vs_cfd_prepare: invalid null request");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    cfd_vs_case which;
    if (strcmp(request->name, "gpu.cfd.lbm.d3q19.f32") == 0) {
        which = CFD_VS_LBM_GPU_4STEP;
    } else if (strcmp(request->name, "cfd.hetero.lbm.d3q19.f32") == 0) {
        which = CFD_VS_LBM_HETERO_1STEP;
    } else if (strcmp(request->name, "cfd.hetero.advect.f32") == 0) {
        which = CFD_VS_ADVECT_HETERO;
    } else if (strcmp(request->name, "gpu.cfd.poisson_mg.f32") == 0) {
        which = CFD_VS_POISSON_MG_GPU;
    } else if (strcmp(request->name, "cfd.hetero.divergence.f32") == 0) {
        which = CFD_VS_DIV_PROJ_HETERO;
    } else if (strcmp(request->name, "gpu.cfd.ns_step.f32") == 0) {
        which = CFD_VS_NS_STEP_GPU;
    } else {
        snprintf(message, message_size, "vs_cfd_prepare: unknown case '%s'",
                 request->name);
        return BM_ERR_ARG;
    }

    if (request->dim_count != 3 || request->dims[0] < 4ull ||
        request->dims[1] < 4ull || request->dims[2] < 4ull ||
        request->dims[0] > 4096ull || request->dims[1] > 4096ull ||
        request->dims[2] > 4096ull) {
        snprintf(message, message_size,
                 "%s: expected 3D size Nx x Ny x Nz with dims in [4, 4096]",
                 request->name);
        return BM_ERR_RANGE;
    }
    const uint32_t nx = (uint32_t)request->dims[0];
    const uint32_t ny = (uint32_t)request->dims[1];
    const uint32_t nz = (uint32_t)request->dims[2];
    const uint64_t vol64 = (uint64_t)nx * ny * nz;
    const uint64_t max_vol =
        (which == CFD_VS_LBM_GPU_4STEP || which == CFD_VS_LBM_HETERO_1STEP)
            ? 16777216ull
            : 67108864ull;
    if (vol64 > max_vol) {
        snprintf(message, message_size,
                 "%s: grid %ux%ux%u (%llu cells) exceeds benchmark memory cap",
                 request->name, nx, ny, nz, (unsigned long long)vol64);
        return BM_ERR_RANGE;
    }
    const size_t vol = (size_t)vol64;

    bm_status rc = open_cfd_vs_metal(message, message_size);
    if (rc != BM_OK) {
        return rc;
    }

    cfd_vs_state *st = (cfd_vs_state *)calloc(1u, sizeof(cfd_vs_state));
    if (st == NULL) {
        snprintf(message, message_size,
                 "%s: out of memory allocating benchmark state", request->name);
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->nx = nx;
    st->ny = ny;
    st->nz = nz;
    st->vol = vol;
    st->is_hetero = (which == CFD_VS_LBM_HETERO_1STEP ||
                     which == CFD_VS_ADVECT_HETERO ||
                     which == CFD_VS_DIV_PROJ_HETERO);

    bm_cfd_mode mode = st->is_hetero ? BM_CFD_HETERO : BM_CFD_GPU;
    rc = bm_gpu_cfd_create((__bridge void *)g_cfd_vs_dev,
                           (__bridge void *)g_cfd_vs_queue, mode, &st->eng,
                           message, message_size);
    if (rc != BM_OK || st->eng == NULL) {
        if (message[0] == '\0') {
            snprintf(message, message_size, "%s: failed to create bm_gpu_cfd",
                     request->name);
        }
        cfd_vs_release(st);
        return rc != BM_OK ? rc : BM_ERR_METAL;
    }

    cfd_vs_ref ref = {0};
    float *init_lbm_f = NULL;

    @autoreleasepool {
        double ideal_bytes = 0.0, ideal_flops = 0.0;

        if (which == CFD_VS_LBM_GPU_4STEP || which == CFD_VS_LBM_HETERO_1STEP) {
            const uint32_t steps = (which == CFD_VS_LBM_GPU_4STEP) ? 4u : 1u;
            st->lbm_desc = (bm_cfd_lbm_desc){nx, ny, nz, steps, 1.15f,
                                             0.0f, 0.0f, 0.0f};
            rc = bm_cfd_lbm_desc_check(&st->lbm_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid LBM descriptor (%s)", request->name,
                         bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
            const size_t f_bytes = vol * BM_CFD_LBM_Q * sizeof(float);
            st->o_in0 = new_shared_buf(f_bytes);
            st->o_in1 = new_shared_buf(f_bytes);
            st->b_in0 = new_shared_buf(f_bytes);
            st->b_in1 = new_shared_buf(f_bytes);
            float *rho0 = (float *)malloc(vol * sizeof(float));
            float *u0 = (float *)malloc(vol * 3u * sizeof(float));
            init_lbm_f = (float *)malloc(f_bytes);
            if (st->o_in0 == nil || st->o_in1 == nil || st->b_in0 == nil ||
                st->b_in1 == nil || rho0 == NULL || u0 == NULL ||
                init_lbm_f == NULL) {
                free(rho0);
                free(u0);
                free(init_lbm_f);
                snprintf(message, message_size,
                         "%s: out of memory allocating LBM buffers (%zu MiB)",
                         request->name, (4u * f_bytes) >> 20);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0x113101ull ^ vol64;
            for (size_t i = 0u; i < vol; i++) {
                rho0[i] =
                    (float)(1.0 + 0.04 * (((double)(splitmix64(&rng) & 1023u) /
                                           512.0) -
                                          1.0));
                u0[i] = (float)(0.03 * (((double)(splitmix64(&rng) & 1023u) /
                                         512.0) -
                                        1.0));
                u0[vol + i] =
                    (float)(0.03 * (((double)(splitmix64(&rng) & 1023u) /
                                     512.0) -
                                    1.0));
                u0[2u * vol + i] =
                    (float)(0.03 * (((double)(splitmix64(&rng) & 1023u) /
                                     512.0) -
                                    1.0));
            }
            rc = bm_cpu_cfd_lbm_d3q19_init_f32(&st->lbm_desc, rho0, u0, NULL,
                                               init_lbm_f, NULL);
            free(rho0);
            free(u0);
            if (rc != BM_OK) {
                free(init_lbm_f);
                snprintf(message, message_size, "%s: LBM init failed (%s)",
                         request->name, bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
            memcpy(st->o_in0.contents, init_lbm_f, f_bytes);
            memcpy(st->b_in0.contents, init_lbm_f, f_bytes);

            // Pure-double reference for all 19 * vol elements
            double *ra = (double *)malloc(vol * BM_CFD_LBM_Q * sizeof(double));
            double *rb = (double *)malloc(vol * BM_CFD_LBM_Q * sizeof(double));
            if (ra == NULL || rb == NULL) {
                free(ra);
                free(rb);
                free(init_lbm_f);
                snprintf(message, message_size,
                         "%s: out of memory allocating pure-double LBM ref",
                         request->name);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            for (size_t i = 0u; i < vol * BM_CFD_LBM_Q; i++) {
                ra[i] = (double)init_lbm_f[i];
            }
            for (uint32_t s = 0u; s < steps; s++) {
                if ((s & 1u) == 0u) ref_lbm_step_f64(&st->lbm_desc, ra, rb);
                else ref_lbm_step_f64(&st->lbm_desc, rb, ra);
            }
            if ((steps & 1u) == 1u) {
                ref.out0 = rb;
                free(ra);
            } else {
                ref.out0 = ra;
                free(rb);
            }
            ref.n0 = vol * BM_CFD_LBM_Q;
            ideal_bytes = (double)steps * (double)vol * 19.0 * 2.0 * 4.0;
            ideal_flops = (double)steps * (double)vol * 220.0;
        } else if (which == CFD_VS_ADVECT_HETERO) {
            st->adv_desc = (bm_cfd_advect_desc){
                nx, ny, nz, 3u, 0.4f, 1.0f, BM_CFD_ADVECT_MACCORMACK,
                BM_CFD_BC_PERIODIC};
            rc = bm_cfd_advect_desc_check(&st->adv_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid advect descriptor (%s)", request->name,
                         bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
            const size_t u_bytes = vol * 3u * sizeof(float);
            st->o_in0 = new_shared_buf(u_bytes);
            st->o_in1 = new_shared_buf(u_bytes);
            st->o_out0 = new_shared_buf(u_bytes);
            st->b_in0 = new_shared_buf(u_bytes);
            st->b_in1 = new_shared_buf(u_bytes);
            st->b_out0 = new_shared_buf(u_bytes);
            st->b_hat = (float *)malloc(u_bytes);
            double *phi_d = (double *)malloc(vol * 3u * sizeof(double));
            double *u_d = (double *)malloc(vol * 3u * sizeof(double));
            ref.out0 = (double *)malloc(vol * 3u * sizeof(double));
            if (st->o_in0 == nil || st->o_in1 == nil || st->o_out0 == nil ||
                st->b_in0 == nil || st->b_in1 == nil || st->b_out0 == nil ||
                st->b_hat == NULL || phi_d == NULL || u_d == NULL ||
                ref.out0 == NULL) {
                free(phi_d);
                free(u_d);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating advection buffers",
                         request->name);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0x113202ull ^ vol64;
            float *op = (float *)st->o_in0.contents;
            float *ou = (float *)st->o_in1.contents;
            for (size_t i = 0u; i < vol * 3u; i++) {
                op[i] = (float)(((double)(splitmix64(&rng) & 2047u) / 1024.0) -
                                1.0);
                ou[i] = (float)(0.8 * (((double)(splitmix64(&rng) & 2047u) /
                                        1024.0) -
                                       1.0));
                phi_d[i] = (double)op[i];
                u_d[i] = (double)ou[i];
            }
            memcpy(st->b_in0.contents, op, u_bytes);
            memcpy(st->b_in1.contents, ou, u_bytes);
            rc = ref_advect_mc_f64(&st->adv_desc, phi_d, u_d, ref.out0);
            free(phi_d);
            free(u_d);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory in pure-double advect ref",
                         request->name);
                cfd_vs_release(st);
                return rc;
            }
            ref.n0 = vol * 3u;
            ideal_bytes = (double)vol * 3.0 * 3.0 * 4.0;
            ideal_flops = (double)vol * 3.0 * 70.0;
        } else if (which == CFD_VS_POISSON_MG_GPU) {
            const float h = 1.0f / (float)(nx + 1u);
            st->poi_desc = (bm_cfd_poisson_desc){
                nx, ny, nz, h, BM_CFD_BC_DIRICHLET, 2u, 2u, 2u, 16u};
            rc = bm_cfd_poisson_desc_check(&st->poi_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid Poisson MG descriptor (%s)",
                         request->name, bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
            const size_t p_bytes = vol * sizeof(float);
            st->o_in0 = new_shared_buf(p_bytes);
            st->o_out0 = new_shared_buf(p_bytes);
            st->b_in0 = new_shared_buf(p_bytes);
            st->b_in1 = new_shared_buf(p_bytes); // zero initial p for MPSGraph
            st->b_out0 = new_shared_buf(p_bytes);
            double *rhs_d = (double *)malloc(vol * sizeof(double));
            ref.out0 = (double *)calloc(vol, sizeof(double));
            if (st->o_in0 == nil || st->o_out0 == nil || st->b_in0 == nil ||
                st->b_in1 == nil || st->b_out0 == nil || rhs_d == NULL ||
                ref.out0 == NULL ||
                !base_mg_scratch_init(&st->b_mg, nx, ny, nz, h)) {
                free(rhs_d);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating Poisson MG buffers",
                         request->name);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            const double pi = 3.14159265358979323846;
            float *rhs_f = (float *)st->o_in0.contents;
            for (uint32_t z = 0u; z < nz; z++) {
                double sz = sin(pi * (double)(z + 1u) / (double)(nz + 1u));
                for (uint32_t y = 0u; y < ny; y++) {
                    double sy = sin(pi * (double)(y + 1u) / (double)(ny + 1u));
                    for (uint32_t x = 0u; x < nx; x++) {
                        double sx =
                            sin(pi * (double)(x + 1u) / (double)(nx + 1u));
                        size_t idx = ((size_t)z * ny + y) * nx + x;
                        rhs_f[idx] = (float)(30.0 * sx * sy * sz);
                        rhs_d[idx] = (double)rhs_f[idx];
                    }
                }
            }
            memcpy(st->b_in0.contents, rhs_f, p_bytes);
            memset(st->b_in1.contents, 0, p_bytes);
            memset(st->o_out0.contents, 0, p_bytes);
            memset(st->b_out0.contents, 0, p_bytes);
            rc = ref_poisson_mg_f64(&st->poi_desc, rhs_d, ref.out0);
            free(rhs_d);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory in pure-double Poisson MG ref",
                         request->name);
                cfd_vs_release(st);
                return rc;
            }
            ref.n0 = vol;
            ideal_bytes = (double)vol * 2.0 * 4.0 * 2.0 * 4.0;
            ideal_flops = (double)vol * 2.0 * 72.0;
        } else if (which == CFD_VS_DIV_PROJ_HETERO) {
            const float h = 1.0f / (float)(nx + 1u);
            st->div_desc = (bm_cfd_proj_desc){nx, ny, nz, h, 1.0f,
                                              BM_CFD_BC_DIRICHLET};
            st->proj_desc = (bm_cfd_proj_desc){nx, ny, nz, h, 0.1f,
                                               BM_CFD_BC_DIRICHLET};
            const size_t p_bytes = vol * sizeof(float);
            const size_t u_bytes = vol * 3u * sizeof(float);
            st->o_in0 = new_shared_buf(u_bytes);
            st->o_in1 = new_shared_buf(p_bytes);
            st->o_out0 = new_shared_buf(p_bytes);
            st->o_out1 = new_shared_buf(u_bytes);
            st->b_in0 = new_shared_buf(u_bytes);
            st->b_in1 = new_shared_buf(p_bytes);
            st->b_out0 = new_shared_buf(p_bytes);
            st->b_out1 = new_shared_buf(u_bytes);
            double *u_d = (double *)malloc(vol * 3u * sizeof(double));
            double *p_d = (double *)malloc(vol * sizeof(double));
            ref.out0 = (double *)malloc(vol * sizeof(double));
            ref.out1 = (double *)malloc(vol * 3u * sizeof(double));
            if (st->o_in0 == nil || st->o_in1 == nil || st->o_out0 == nil ||
                st->o_out1 == nil || st->b_in0 == nil || st->b_in1 == nil ||
                st->b_out0 == nil || st->b_out1 == nil || u_d == NULL ||
                p_d == NULL || ref.out0 == NULL || ref.out1 == NULL) {
                free(u_d);
                free(p_d);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating div+project buffers",
                         request->name);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            uint64_t rng = 0x113404ull ^ vol64;
            float *uf = (float *)st->o_in0.contents;
            float *pf = (float *)st->o_in1.contents;
            for (size_t i = 0u; i < vol * 3u; i++) {
                uf[i] = (float)(((double)(splitmix64(&rng) & 2047u) / 1024.0) -
                                1.0);
                u_d[i] = (double)uf[i];
            }
            for (size_t i = 0u; i < vol; i++) {
                pf[i] = (float)(((double)(splitmix64(&rng) & 2047u) / 1024.0) -
                                1.0);
                p_d[i] = (double)pf[i];
            }
            memcpy(st->b_in0.contents, uf, u_bytes);
            memcpy(st->b_in1.contents, pf, p_bytes);
            ref_div_f64(&st->div_desc, u_d, ref.out0);
            ref_project_f64(&st->proj_desc, u_d, p_d, ref.out1);
            free(u_d);
            free(p_d);
            ref.n0 = vol;
            ref.n1 = vol * 3u;
            ideal_bytes = (double)vol * 8.0 * 4.0;
            ideal_flops = (double)vol * 15.0;
        } else {
            // CFD_VS_NS_STEP_GPU
            const float h = 1.0f / (float)(nx + 1u);
            st->ns_desc = (bm_cfd_ns_desc){
                nx, ny, nz, 0.05f, h, 0.0f, 0u, BM_CFD_ADVECT_MACCORMACK,
                BM_CFD_BC_DIRICHLET, 2u, 2u, 2u, 16u, 0u};
            rc = bm_cfd_ns_desc_check(&st->ns_desc);
            if (rc != BM_OK) {
                snprintf(message, message_size,
                         "%s: invalid NS step descriptor (%s)", request->name,
                         bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
            const size_t p_bytes = vol * sizeof(float);
            const size_t u_bytes = vol * 3u * sizeof(float);
            st->o_in0 = new_shared_buf(u_bytes);
            st->o_out0 = new_shared_buf(u_bytes);
            st->o_out1 = new_shared_buf(p_bytes);
            st->b_in0 = new_shared_buf(u_bytes);
            st->b_out0 = new_shared_buf(u_bytes);
            st->b_out1 = new_shared_buf(p_bytes);
            st->b_hat = (float *)malloc(u_bytes);
            st->b_ns_ustar = (float *)malloc(u_bytes);
            st->b_ns_rhs = (float *)malloc(p_bytes);
            double *u_d = (double *)malloc(vol * 3u * sizeof(double));
            double *us_d = (double *)malloc(vol * 3u * sizeof(double));
            double *rhs_d = (double *)malloc(vol * sizeof(double));
            ref.out0 = (double *)malloc(vol * 3u * sizeof(double));
            ref.out1 = (double *)calloc(vol, sizeof(double));
            if (st->o_in0 == nil || st->o_out0 == nil || st->o_out1 == nil ||
                st->b_in0 == nil || st->b_out0 == nil || st->b_out1 == nil ||
                st->b_hat == NULL || st->b_ns_ustar == NULL ||
                st->b_ns_rhs == NULL || u_d == NULL || us_d == NULL ||
                rhs_d == NULL || ref.out0 == NULL || ref.out1 == NULL ||
                !base_mg_scratch_init(&st->b_mg, nx, ny, nz, h)) {
                free(u_d);
                free(us_d);
                free(rhs_d);
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory allocating NS step buffers",
                         request->name);
                cfd_vs_release(st);
                return BM_ERR_MEMORY;
            }
            const double pi = 3.14159265358979323846;
            float *uf = (float *)st->o_in0.contents;
            for (uint32_t z = 0u; z < nz; z++) {
                double pz = pi * (double)(z + 1u) / (double)(nz + 1u);
                for (uint32_t y = 0u; y < ny; y++) {
                    double py = pi * (double)(y + 1u) / (double)(ny + 1u);
                    for (uint32_t x = 0u; x < nx; x++) {
                        double px = pi * (double)(x + 1u) / (double)(nx + 1u);
                        size_t idx = ((size_t)z * ny + y) * nx + x;
                        uf[idx] = (float)(0.25 * sin(px) * cos(py) * sin(pz));
                        uf[vol + idx] =
                            (float)(-0.20 * cos(px) * sin(py) * sin(pz));
                        uf[2u * vol + idx] =
                            (float)(0.15 * sin(px) * sin(py) * cos(pz));
                        u_d[idx] = (double)uf[idx];
                        u_d[vol + idx] = (double)uf[vol + idx];
                        u_d[2u * vol + idx] = (double)uf[2u * vol + idx];
                    }
                }
            }
            memcpy(st->b_in0.contents, uf, u_bytes);
            bm_cfd_advect_desc ad = {nx, ny, nz, 3u, st->ns_desc.dt, h,
                                     st->ns_desc.advect_method,
                                     st->ns_desc.bc};
            rc = ref_advect_mc_f64(&ad, u_d, u_d, us_d);
            if (rc == BM_OK) {
                bm_cfd_proj_desc dd = {nx, ny, nz, h, -1.0f / st->ns_desc.dt,
                                       st->ns_desc.bc};
                ref_div_f64(&dd, us_d, rhs_d);
                bm_cfd_poisson_desc pd = {nx,
                                          ny,
                                          nz,
                                          h,
                                          st->ns_desc.bc,
                                          st->ns_desc.n_vcycles,
                                          st->ns_desc.nu_pre,
                                          st->ns_desc.nu_post,
                                          st->ns_desc.coarse_iters};
                rc = ref_poisson_mg_f64(&pd, rhs_d, ref.out1);
            }
            if (rc == BM_OK) {
                bm_cfd_proj_desc prd = {nx, ny, nz, h, st->ns_desc.dt,
                                        st->ns_desc.bc};
                ref_project_f64(&prd, us_d, ref.out1, ref.out0);
            }
            free(u_d);
            free(us_d);
            free(rhs_d);
            if (rc != BM_OK) {
                ref_free(&ref);
                snprintf(message, message_size,
                         "%s: out of memory in pure-double NS step ref",
                         request->name);
                cfd_vs_release(st);
                return rc;
            }
            ref.n0 = vol * 3u;
            ref.n1 = vol;
            ideal_bytes = (double)vol * 7.0 * 4.0;
            ideal_flops = (double)vol * (210.0 + 144.0 + 15.0);
        }

        // Build candidate baselines
        NSMutableArray<BMVsCfdCand *> *cands = [NSMutableArray new];
        {
            BMVsCfdCand *c10 = [BMVsCfdCand new];
            c10.name = @"gcd.10c";
            c10.kind = CFD_CAND_GCD_10C;
            [cands addObject:c10];

            BMVsCfdCand *c1 = [BMVsCfdCand new];
            c1.name = @"cpu.1t";
            c1.kind = CFD_CAND_CPU_1T;
            [cands addObject:c1];
        }
        if (which == CFD_VS_DIV_PROJ_HETERO) {
            build_div_proj_mpsg_cands(st, cands);
        } else if (which == CFD_VS_POISSON_MG_GPU) {
            build_poisson_mpsg_cands(st, cands);
        }

        // Verify & trial each candidate baseline
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32] = {0};
        double trial_shown[32] = {0};
        int trial_cnt = 0;

        BMVsCfdCand *winner = nil;
        NSString *chosen_name = nil;
        int chosen_idx = -1;
        double best_shown = INFINITY, best_wall = INFINITY;

        for (BMVsCfdCand *cand in cands) {
            // Reset candidate inputs for clean verification
            if (which == CFD_VS_LBM_GPU_4STEP && init_lbm_f != NULL) {
                memcpy(st->b_in0.contents, init_lbm_f,
                       vol * BM_CFD_LBM_Q * sizeof(float));
            } else if (which == CFD_VS_POISSON_MG_GPU) {
                memset(st->b_out0.contents, 0, vol * sizeof(float));
            }
            if (run_cand_once(st, cand, 0) != BM_OK) {
                continue;
            }
            int pass = 0;
            char tmp_chk[160] = {0};
            verify_side(st, &ref, VS_BASE, 0, &pass, tmp_chk, sizeof tmp_chk);
            if (!pass) {
                continue;
            }
            double wns = 0.0;
            if (trial_cand(st, cand, 0, &wns) != BM_OK) {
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
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            free(init_lbm_f);
            ref_free(&ref);
            snprintf(message, message_size,
                     "%s: no baseline candidate passed verification",
                     request->name);
            cfd_vs_release(st);
            return BM_ERR_METAL;
        }

        // Trial MTLSharedEvent spin-wait on winning MPSGraph baseline
        if (winner.kind == CFD_CAND_MPSGRAPH) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, &ev_wall) == BM_OK) {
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

        // Warm our side once (calibrates hetero split before verification)
        for (int w = 0; w < (st->is_hetero ? 5 : 2); w++) {
            rc = run_ours_once(st);
            if (rc != BM_OK) {
                free(init_lbm_f);
                ref_free(&ref);
                snprintf(message, message_size, "%s: ours warmup failed (%s)",
                         request->name, bm_status_str(rc));
                cfd_vs_release(st);
                return rc;
            }
        }

        // Clean final verification run on BOTH sides (+ --corrupt injection)
        if (which == CFD_VS_LBM_GPU_4STEP && init_lbm_f != NULL) {
            const size_t f_bytes = vol * BM_CFD_LBM_Q * sizeof(float);
            memcpy(st->o_in0.contents, init_lbm_f, f_bytes);
            memcpy(st->b_in0.contents, init_lbm_f, f_bytes);
        } else if (which == CFD_VS_POISSON_MG_GPU) {
            memset(st->o_out0.contents, 0, vol * sizeof(float));
            memset(st->b_out0.contents, 0, vol * sizeof(float));
        } else {
            if (st->o_out0 != nil) memset(st->o_out0.contents, 0, st->o_out0.length);
            if (st->o_out1 != nil) memset(st->o_out1.contents, 0, st->o_out1.length);
            if (st->b_out0 != nil) memset(st->b_out0.contents, 0, st->b_out0.length);
            if (st->b_out1 != nil) memset(st->b_out1.contents, 0, st->b_out1.length);
        }

        rc = run_ours_once(st);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent);
        }
        if (rc != BM_OK) {
            free(init_lbm_f);
            ref_free(&ref);
            snprintf(message, message_size, "%s: final check run failed (%s)",
                     request->name, bm_status_str(rc));
            cfd_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, request->corrupt == VS_BASE,
                    &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                    sizeof pair->check[VS_BASE]);

        // Restore pristine initial state for 4-step LBM before timed samples
        if (which == CFD_VS_LBM_GPU_4STEP && init_lbm_f != NULL) {
            const size_t f_bytes = vol * BM_CFD_LBM_Q * sizeof(float);
            memcpy(st->o_in0.contents, init_lbm_f, f_bytes);
            memcpy(st->b_in0.contents, init_lbm_f, f_bytes);
        }

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);

        // Format trials string (winner first, then ascending wall ns)
        pair->trials[0] = '\0';
        int order[32];
        uint8_t used[32] = {0};
        int oc = 0;
        if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
            order[oc++] = chosen_idx;
            used[chosen_idx] = 1u;
        }
        int rem[32], rc_cnt = 0;
        for (int i = 0; i < trial_cnt; i++) {
            if (!used[i]) rem[rc_cnt++] = i;
        }
        for (int a = 0; a < rc_cnt; a++) {
            for (int b = a + 1; b < rc_cnt; b++) {
                if (trial_walls[rem[b]] < trial_walls[rem[a]]) {
                    int t = rem[a]; rem[a] = rem[b]; rem[b] = t;
                }
            }
        }
        for (int k = 0; k < rc_cnt; k++) {
            order[oc++] = rem[k];
        }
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
        pair->sample = cfd_vs_sample;
        pair->release = cfd_vs_release;
    }

    free(init_lbm_f);
    ref_free(&ref);
    return BM_OK;
}
