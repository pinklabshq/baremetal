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

#include <baremetal/econ.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define EVS_MAX_MEM_BYTES ((uint64_t)6u << 30)
#define EVS_PARTS 10u
#define EVS_TRIAL_SAMPLES 3
#define EVS_TRIAL_WARM_NS 10000000ull
#define EVS_SPIN_TIMEOUT_NS 60000000000ull

typedef enum evs_case {
    EVS_VFI = 0,
    EVS_EGM = 1,
    EVS_AIYAGARI = 2,
    EVS_DSGE_QZ = 3,
    EVS_MFG_HJB = 4,
    EVS_WALRAS = 5,
} evs_case;

typedef enum evs_cand {
    EC_GCD10 = 0,
    EC_VDSP = 1,
    EC_VFORCE = 2,
    EC_LAPACK = 3,
    EC_MG_EX1 = 4,
    EC_MG_EX1_EV = 5,
    EC_MG_EX0 = 6,
    EC_MG_EX0_EV = 7,
    EC_MG_L1 = 8,
    EC_MG_L1_EV = 9,
    EC_MG_L0 = 10,
    EC_MG_L0_EV = 11,
} evs_cand;

static const char *evs_cand_name(evs_cand c)
{
    switch (c) {
    case EC_GCD10: return "gcd10";
    case EC_VDSP: return "vdsp";
    case EC_VFORCE: return "vforce";
    case EC_LAPACK: return "lapack";
    case EC_MG_EX1: return "ex1";
    case EC_MG_EX1_EV: return "ex1.ev";
    case EC_MG_EX0: return "ex0";
    case EC_MG_EX0_EV: return "ex0.ev";
    case EC_MG_L1: return "l1";
    case EC_MG_L1_EV: return "l1.ev";
    case EC_MG_L0: return "l0";
    case EC_MG_L0_EV: return "l0.ev";
    }
    return "unk";
}

static int evs_is_mpsg(evs_cand c)
{
    return c >= EC_MG_EX1 && c <= EC_MG_L0_EV;
}

static id<MTLDevice> g_evs_dev;
static id<MTLCommandQueue> g_evs_q;
static id<MTLSharedEvent> g_evs_ev;
static uint64_t g_evs_sig;

static bm_status open_evs_metal(char *message, size_t message_size)
{
    if (g_evs_dev != nil) return BM_OK;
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
    g_evs_dev = dev;
    g_evs_q = q;
    g_evs_ev = ev;
    return BM_OK;
}

static id<MTLBuffer> new_evs_sh(uint64_t bytes)
{
    const uint64_t len = bytes > 64ull ? bytes : 64ull;
    if (len > (uint64_t)UINT32_MAX) return nil;
    return [g_evs_dev newBufferWithLength:(NSUInteger)len
                                  options:MTLResourceStorageModeShared];
}

static inline bm_econ_buf evs_buf(id<MTLBuffer> b)
{
    return (bm_econ_buf){(__bridge void *)b, 0u};
}

static inline bm_econ_buf evs_null_buf(void)
{
    return (bm_econ_buf){NULL, 0u};
}

static bm_status wait_cb_evs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        const uint64_t sig = ++g_evs_sig;
        [cb encodeSignalEvent:g_evs_ev value:sig];
        [cb commit];
        const uint64_t t0 = bm_cpu_now_ns();
        while (g_evs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > EVS_SPIN_TIMEOUT_NS) {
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

static int evs_cmp_d(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double evs_median_d(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), evs_cmp_d);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double evs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static void evs_add_trial(char *dst, size_t sz, const char *name, double ns,
                          int ok)
{
    const size_t cur = strlen(dst);
    if (cur + 1u >= sz) return;
    snprintf(dst + cur, sz - cur, "%s%s=%.4g", cur > 0u ? " " : "", name,
             (ok && isfinite(ns)) ? ns : INFINITY);
}

static double evs_rel_l2(const float *a, const float *b, size_t n)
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
// MPSGraph Compiled Step / Ping-Pong Program Wrapper
// ---------------------------------------------------------------------------

@interface BmEconMgStep : NSObject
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

@implementation BmEconMgStep
@end

@interface BmEconMgProg : NSObject
@property(nonatomic, strong) BmEconMgStep *pre;
@property(nonatomic, strong) BmEconMgStep *step0;
@property(nonatomic, strong) BmEconMgStep *step1;
@property(nonatomic, strong) BmEconMgStep *post;
@property(nonatomic, strong) BmEconMgStep *kfe0;
@property(nonatomic, strong) BmEconMgStep *kfe1;
@property(nonatomic, assign) uint32_t nOuter;
@property(nonatomic, assign) uint32_t nKfe;
@end

@implementation BmEconMgProg
@end

static BmEconMgStep *evs_compile_step(
    MPSGraph *g,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BmEconMgStep *s = [BmEconMgStep new];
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
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_evs_dev];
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

static BmEconMgStep *evs_clone_step(
    BmEconMgStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil) return nil;
    BmEconMgStep *s = [BmEconMgStep new];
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

static void evs_encode_step(MPSCommandBuffer *mcb, BmEconMgStep *s)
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

static bm_status evs_run_prog(BmEconMgProg *prog, int use_ev)
{
    if (prog == nil) return BM_ERR_UNSUPPORTED;
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_evs_q];
        if (mcb == nil) return BM_ERR_METAL;
        if (prog.pre != nil) evs_encode_step(mcb, prog.pre);
        for (uint32_t it = 0u; it < prog.nOuter; it++) {
            evs_encode_step(mcb, (it & 1u) == 0u ? prog.step0 : prog.step1);
        }
        if (prog.post != nil) evs_encode_step(mcb, prog.post);
        for (uint32_t it = 0u; it < prog.nKfe; it++) {
            evs_encode_step(mcb, (it & 1u) == 0u ? prog.kfe0 : prog.kfe1);
        }
        return wait_cb_evs(mcb, use_ev);
    }
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

@interface BmEconVsState : NSObject {
@public
    evs_case kind;
    evs_cand base_cand;
    bm_gpu_econ *ctx;

    bm_econ_vfi_params p_vfi;
    bm_econ_egm_params p_egm;
    bm_econ_aiyagari_params p_aiy;
    bm_econ_dsge_qz_params p_dsge;
    bm_econ_mfg_hjb_params p_mfg;
    bm_econ_walras_params p_wal;

    // CPU baseline input/output/scratch buffers
    float *b_in0, *b_in1, *b_in2, *b_in3, *b_in4;
    float *b_out0, *b_out1, *b_out2, *b_out3;
    uint32_t *b_uout0;
    float *w0, *w1;
    uint32_t *wu0;
    size_t thr_stride_f, thr_stride_u;

    // Ours Metal buffers
    id<MTLBuffer> m_in0, m_in1, m_in2, m_in3;
    id<MTLBuffer> m_out0, m_out1, m_out2, m_out3;

    // MPSGraph buffers & 4 compiled variants (0=ex1, 1=ex0, 2=l1, 3=l0)
    id<MTLBuffer> mg_in0, mg_in1, mg_in2, mg_in3, mg_in4, mg_in5;
    id<MTLBuffer> mg_a0, mg_a1, mg_a2, mg_a3, mg_a4, mg_a5;
    id<MTLBuffer> mg_out0, mg_out1, mg_out2;
    BmEconMgProg *mg_prog[4];
}
@end

@implementation BmEconVsState
- (void)dealloc
{
    if (ctx != NULL) bm_gpu_econ_free(ctx);
    free(b_in0); free(b_in1); free(b_in2); free(b_in3); free(b_in4);
    free(b_out0); free(b_out1); free(b_out2); free(b_out3);
    free(b_uout0);
    free(w0); free(w1); free(wu0);
}
@end

// ---------------------------------------------------------------------------
// Deterministic Problem Generators
// ---------------------------------------------------------------------------

static uint32_t evs_rng(uint32_t *st)
{
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float evs_u01(uint32_t *st)
{
    return (float)(evs_rng(st) & 0x00FFFFFFu) / 16777216.0f;
}

static void evs_curved_grid(uint32_t n, double lo, double hi, double curve,
                            float *out)
{
    for (uint32_t i = 0u; i < n; i++) {
        double t = (double)i / (double)(n - 1u);
        out[i] = (float)(lo + (hi - lo) * pow(t, curve));
    }
}

static void evs_rouwenhorst(uint32_t nz, double rho, double sigma_z,
                            float *z_out, float *pi_out)
{
    if (nz == 1u) {
        z_out[0] = 1.0f;
        pi_out[0] = 1.0f;
        return;
    }
    double ps = 0.5 * (1.0 + rho);
    double P_c[32 * 32], P_n[32 * 32];
    memset(P_c, 0, sizeof P_c);
    P_c[0] = ps; P_c[1] = 1.0 - ps; P_c[32] = 1.0 - ps; P_c[33] = ps;
    for (uint32_t n = 3u; n <= nz; n++) {
        memset(P_n, 0, sizeof P_n);
        for (uint32_t i = 0u; i < n - 1u; i++) {
            for (uint32_t j = 0u; j < n - 1u; j++) {
                double v = P_c[i * 32u + j];
                P_n[i * 32u + j] += ps * v;
                P_n[i * 32u + j + 1u] += (1.0 - ps) * v;
                P_n[(i + 1u) * 32u + j] += (1.0 - ps) * v;
                P_n[(i + 1u) * 32u + j + 1u] += ps * v;
            }
        }
        for (uint32_t i = 1u; i + 1u < n; i++) {
            for (uint32_t j = 0u; j < n; j++) P_n[i * 32u + j] *= 0.5;
        }
        memcpy(P_c, P_n, sizeof P_c);
    }
    double psi = sqrt((double)(nz - 1u)) * sigma_z;
    for (uint32_t i = 0u; i < nz; i++) {
        double lz = -psi + 2.0 * psi * (double)i / (double)(nz - 1u);
        z_out[i] = (float)exp(lz);
        double rs = 0.0;
        for (uint32_t j = 0u; j < nz; j++) rs += P_c[i * 32u + j];
        for (uint32_t j = 0u; j < nz; j++) {
            pi_out[i * nz + j] = (float)(P_c[i * 32u + j] / rs);
        }
    }
}

static void evs_poisson_gen(uint32_t nz, float rate, float *lam)
{
    memset(lam, 0, (size_t)nz * nz * sizeof(float));
    if (nz == 1u) return;
    for (uint32_t i = 0u; i < nz; i++) {
        double off = 0.0;
        if (i > 0u) { lam[i * nz + i - 1u] = rate; off += rate; }
        if (i + 1u < nz) { lam[i * nz + i + 1u] = rate; off += rate; }
        lam[i * nz + i] = (float)(-off);
    }
}

static void evs_dsge_pencil(uint32_t N, uint32_t n1, uint32_t ns,
                            uint32_t *rng, float *A_out, float *B_out,
                            float *C_out)
{
    double S0[32 * 32], T0[32 * 32], U[32 * 32], V[32 * 32];
    memset(S0, 0, sizeof S0);
    memset(T0, 0, sizeof T0);
    memset(U, 0, sizeof U);
    memset(V, 0, sizeof V);
    for (uint32_t i = 0u; i < N; i++) {
        // Cyclic row-permuted U guarantees dense non-triangular (A, B) requiring full QZ swaps,
        // while keeping V near-identity keeps Z_11 cleanly well-conditioned (||P|| ~ O(1))!
        uint32_t ui = (i + n1) % N;
        U[ui * N + i] = 1.0;
        V[i * N + i] = 1.0;
    }
    uint32_t n_u = N - n1, pos = 0u;
    for (uint32_t s = 0u; s < n1;) {
        if (s + 1u < n1 && (s % 2u == 0u)) {
            double r = 0.50 + 0.30 * (double)evs_u01(rng);
            double th = 0.40 + 0.50 * (double)evs_u01(rng);
            S0[pos * N + pos] = 1.0; S0[(pos + 1u) * N + pos + 1u] = 1.0;
            T0[pos * N + pos] = r * cos(th); T0[pos * N + pos + 1u] = r * sin(th);
            T0[(pos + 1u) * N + pos] = -r * sin(th); T0[(pos + 1u) * N + pos + 1u] = r * cos(th);
            pos += 2u; s += 2u;
        } else {
            double r = 0.35 + 0.45 * (double)evs_u01(rng);
            S0[pos * N + pos] = 0.9 + 0.2 * (double)evs_u01(rng);
            T0[pos * N + pos] = r * S0[pos * N + pos];
            pos += 1u; s += 1u;
        }
    }
    for (uint32_t u = 0u; u < n_u;) {
        if (u + 1u < n_u && (u % 2u == 0u)) {
            double r = 1.25 + 0.35 * (double)evs_u01(rng);
            double th = 0.50 + 0.45 * (double)evs_u01(rng);
            S0[pos * N + pos] = 1.0; S0[(pos + 1u) * N + pos + 1u] = 1.0;
            T0[pos * N + pos] = r * cos(th); T0[pos * N + pos + 1u] = r * sin(th);
            T0[(pos + 1u) * N + pos] = -r * sin(th); T0[(pos + 1u) * N + pos + 1u] = r * cos(th);
            pos += 2u; u += 2u;
        } else {
            double r = 1.20 + 0.55 * (double)evs_u01(rng);
            S0[pos * N + pos] = 0.9 + 0.2 * (double)evs_u01(rng);
            T0[pos * N + pos] = r * S0[pos * N + pos];
            pos += 1u; u += 1u;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 2u; j < N; j++) {
            S0[i * N + j] = 0.08 * ((double)evs_u01(rng) - 0.5);
            T0[i * N + j] = 0.08 * ((double)evs_u01(rng) - 0.5);
        }
    }
    for (uint32_t rot = 0u; rot < 2u * N; rot++) {
        uint32_t i = evs_rng(rng) % N;
        uint32_t j = (i + 1u + (evs_rng(rng) % (N - 1u))) % N;
        double au = 0.85 * ((double)evs_u01(rng) - 0.5);
        double cu = cos(au), su = sin(au);
        for (uint32_t r = 0u; r < N; r++) {
            double a = U[r * N + i], b = U[r * N + j];
            U[r * N + i] = cu * a + su * b; U[r * N + j] = -su * a + cu * b;
        }
        double av = 0.22 * ((double)evs_u01(rng) - 0.5);
        double cv = cos(av), sv = sin(av);
        for (uint32_t r = 0u; r < N; r++) {
            double a = V[r * N + i], b = V[r * N + j];
            V[r * N + i] = cv * a + sv * b; V[r * N + j] = -sv * a + cv * b;
        }
    }
    double M1[32 * 32], M2[32 * 32];
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            double sa = 0.0, sb = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                sa += U[i * N + k] * S0[k * N + j];
                sb += U[i * N + k] * T0[k * N + j];
            }
            M1[i * N + j] = sa; M2[i * N + j] = sb;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            double sa = 0.0, sb = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                sa += M1[i * N + k] * V[j * N + k];
                sb += M2[i * N + k] * V[j * N + k];
            }
            A_out[i * N + j] = (float)sa;
            B_out[i * N + j] = (float)sb;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t s = 0u; s < ns; s++) {
            C_out[i * ns + s] = (i < n1 && s == (i % ns))
                                    ? 0.15f
                                    : 0.02f * (evs_u01(rng) - 0.5f);
        }
    }
}

static inline float evs_crra_u(float c, float g)
{
    if (fabsf(g - 1.0f) < 1e-6f) return logf(c);
    if (fabsf(g - 2.0f) < 1e-6f) return 1.0f - 1.0f / c;
    return (expf((1.0f - g) * logf(c)) - 1.0f) / (1.0f - g);
}

static inline float evs_crra_mu(float c, float g)
{
    if (fabsf(g - 1.0f) < 1e-6f) return 1.0f / c;
    if (fabsf(g - 2.0f) < 1e-6f) return 1.0f / (c * c);
    return expf(-g * logf(c));
}

static inline float evs_crra_imu(float mu, float g, float ig)
{
    if (fabsf(g - 1.0f) < 1e-6f) return 1.0f / mu;
    if (fabsf(g - 2.0f) < 1e-6f) return 1.0f / sqrtf(mu);
    return expf(-ig * logf(mu));
}

// ---------------------------------------------------------------------------
// 10-Core GCD & Accelerate Baselines: Pillars 1-3 (VFI, EGM, Aiyagari)
// ---------------------------------------------------------------------------

static void base_vfi_dc(const float *w_row, const float *kg, const float *bev,
                        float gamma, uint32_t il, uint32_t ih, uint32_t jl,
                        uint32_t jh, float *vn, uint32_t *pol, float *upol)
{
    if (il > ih) return;
    uint32_t im = il + ((ih - il) >> 1);
    float wm = w_row[im];
    float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);
    float bv = -INFINITY, bu = 0.0f;
    uint32_t bj = jl;
    int fnd = 0;
    for (uint32_t j = jl; j <= jh; j++) {
        float c = wm - kg[j];
        if (c <= c_min) break;
        float u = evs_crra_u(c, gamma);
        float cand = u + bev[j];
        if (!fnd || cand > bv) {
            bv = cand; bu = u; bj = j; fnd = 1;
        }
    }
    vn[im] = bv;
    pol[im] = bj;
    upol[im] = bu;
    if (im > il) {
        base_vfi_dc(w_row, kg, bev, gamma, il, im - 1u, jl, bj, vn, pol, upol);
    }
    if (im < ih) {
        base_vfi_dc(w_row, kg, bev, gamma, im + 1u, ih, bj, jh, vn, pol, upol);
    }
}

static bm_status base_vfi_cpu(BmEconVsState *st, int use_vforce)
{
    uint32_t B = st->p_vfi.batch, nk = st->p_vfi.n_k, nz = st->p_vfi.n_z;
    uint32_t max_it = st->p_vfi.max_iters, how = st->p_vfi.howard_steps;
    size_t nzk = (size_t)nz * nk;
    const float *kg = st->b_in0, *zg = st->b_in1, *pi = st->b_in2, *ep = st->b_in3;
    float *vo = st->b_out0, *pko = st->b_out1;
    float *w0 = st->w0;
    uint32_t *wu0 = st->wu0;
    size_t sf = st->thr_stride_f, su = st->thr_stride_u;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *V = buf;
        float *Vn = V + nzk;
        float *EV = Vn + nzk;
        float *upol = EV + nzk;
        float *wrow = upol + nzk;
        float *kpow = wrow + nk;
        float *tmp_l = kpow + nk;
        uint32_t *pol = wu0 + tid * su;

        for (uint32_t b = s; b < e; b++) {
            float beta = ep[b * 4u], gamma = ep[b * 4u + 1u];
            float alpha = ep[b * 4u + 2u], delta = ep[b * 4u + 3u];
            float omd = 1.0f - delta;
            if (use_vforce) {
                int nki = (int)nk;
                vvlogf(tmp_l, kg, &nki);
                vDSP_vsmul(tmp_l, 1, &alpha, tmp_l, 1, nk);
                vvexpf(kpow, tmp_l, &nki);
            } else {
                for (uint32_t i = 0u; i < nk; i++) kpow[i] = powf(kg[i], alpha);
            }
            memset(V, 0, nzk * sizeof(float));
            for (uint32_t it = 0u; it < max_it; it++) {
                if (use_vforce) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)nz, (int)nk, (int)nz, beta, pi, (int)nz,
                                V, (int)nk, 0.0f, EV, (int)nk);
                } else {
                    for (uint32_t iz = 0u; iz < nz; iz++) {
                        float *evr = EV + (size_t)iz * nk;
                        memset(evr, 0, nk * sizeof(float));
                        for (uint32_t zp = 0u; zp < nz; zp++) {
                            float wt = beta * pi[iz * nz + zp];
                            const float *vr = V + (size_t)zp * nk;
                            for (uint32_t j = 0u; j < nk; j++) evr[j] += wt * vr[j];
                        }
                    }
                }
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    float zv = zg[iz];
                    if (use_vforce) {
                        vDSP_vsmsma(kpow, 1, &zv, kg, 1, &omd, wrow, 1, nk);
                    } else {
                        for (uint32_t i = 0u; i < nk; i++) {
                            wrow[i] = zv * kpow[i] + omd * kg[i];
                        }
                    }
                    base_vfi_dc(wrow, kg, EV + (size_t)iz * nk, gamma, 0u,
                                nk - 1u, 0u, nk - 1u, Vn + (size_t)iz * nk,
                                pol + (size_t)iz * nk, upol + (size_t)iz * nk);
                }
                memcpy(V, Vn, nzk * sizeof(float));
                for (uint32_t h = 0u; h < how; h++) {
                    if (use_vforce) {
                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                    (int)nz, (int)nk, (int)nz, beta, pi,
                                    (int)nz, V, (int)nk, 0.0f, EV, (int)nk);
                    } else {
                        for (uint32_t iz = 0u; iz < nz; iz++) {
                            float *evr = EV + (size_t)iz * nk;
                            memset(evr, 0, nk * sizeof(float));
                            for (uint32_t zp = 0u; zp < nz; zp++) {
                                float wt = beta * pi[iz * nz + zp];
                                const float *vr = V + (size_t)zp * nk;
                                for (uint32_t j = 0u; j < nk; j++) evr[j] += wt * vr[j];
                            }
                        }
                    }
                    for (uint32_t iz = 0u; iz < nz; iz++) {
                        const float *evr = EV + (size_t)iz * nk;
                        const float *ur = upol + (size_t)iz * nk;
                        const uint32_t *pr = pol + (size_t)iz * nk;
                        float *vr = Vn + (size_t)iz * nk;
                        for (uint32_t i = 0u; i < nk; i++) vr[i] = ur[i] + evr[pr[i]];
                    }
                    memcpy(V, Vn, nzk * sizeof(float));
                }
            }
            memcpy(vo + (size_t)b * nzk, V, nzk * sizeof(float));
            float *pkr = pko + (size_t)b * nzk;
            for (size_t i = 0u; i < nzk; i++) pkr[i] = kg[pol[i]];
        }
    });
    return BM_OK;
}

static void base_egm_one(const float *ag, const float *zg, const float *pi,
                         float beta, float gamma, float r, float w, uint32_t na,
                         uint32_t nz, uint32_t max_it, float tol, int fixed_it,
                         int warm, int use_vforce, float *C, float *Cn,
                         float *mu, float *ae, float *ce, float *ap_out)
{
    float R = 1.0f + r, bR = beta * R, inv_g = 1.0f / gamma;
    float a_min = ag[0], a_max = ag[na - 1u];
    size_t nza = (size_t)nz * na;
    if (!warm) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float y = w * zg[iz];
            for (uint32_t i = 0u; i < na; i++) {
                float avail = R * ag[i] + y - a_min;
                float c0 = 0.05f * R * (ag[i] - a_min) + 0.5f * (r * a_min + y);
                if (c0 > avail) c0 = avail;
                if (c0 < 1e-6f) c0 = 1e-6f;
                C[iz * na + i] = c0;
            }
        }
    }
    int nzai = (int)nza, nai = (int)na;
    float mg = -gamma, mig = -inv_g;
    for (uint32_t it = 0u; it < max_it; it++) {
        if (use_vforce) {
            vvlogf(mu, C, &nzai);
            vDSP_vsmul(mu, 1, &mg, mu, 1, nza);
            vvexpf(mu, mu, &nzai);
        } else {
            for (size_t idx = 0u; idx < nza; idx++) mu[idx] = evs_crra_mu(C[idx], gamma);
        }
        float max_rel = 0.0f;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float y = w * zg[iz];
            memset(ce, 0, na * sizeof(float));
            for (uint32_t zp = 0u; zp < nz; zp++) {
                float wt = bR * pi[iz * nz + zp];
                const float *mr = mu + (size_t)zp * na;
                if (use_vforce) vDSP_vsma(mr, 1, &wt, ce, 1, ce, 1, na);
                else for (uint32_t j = 0u; j < na; j++) ce[j] += wt * mr[j];
            }
            if (use_vforce) {
                vvlogf(ce, ce, &nai);
                vDSP_vsmul(ce, 1, &mig, ce, 1, na);
                vvexpf(ce, ce, &nai);
            } else {
                for (uint32_t j = 0u; j < na; j++) ce[j] = evs_crra_imu(ce[j], gamma, inv_g);
            }
            float inv_R = 1.0f / R;
            for (uint32_t j = 0u; j < na; j++) ae[j] = (ce[j] + ag[j] - y) * inv_R;
            for (uint32_t j = 1u; j < na; j++) {
                if (ae[j] <= ae[j - 1u]) ae[j] = ae[j - 1u] + 1e-7f * (fabsf(ae[j - 1u]) + 1.0f);
            }
            const float *co = C + (size_t)iz * na;
            float *cn = Cn + (size_t)iz * na;
            uint32_t j = 0u;
            for (uint32_t i = 0u; i < na; i++) {
                float ai = ag[i], ci;
                if (ai <= ae[0]) ci = R * ai + y - a_min;
                else if (ai >= ae[na - 1u]) ci = R * ai + y - a_max;
                else {
                    while (j + 2u < na && ae[j + 1u] < ai) j++;
                    float den = ae[j + 1u] - ae[j];
                    float t = den > 0.0f ? (ai - ae[j]) / den : 0.0f;
                    if (t < 0.0f) t = 0.0f;
                    if (t > 1.0f) t = 1.0f;
                    ci = (1.0f - t) * ce[j] + t * ce[j + 1u];
                }
                float c_hi = R * ai + y - a_min, c_lo = R * ai + y - a_max;
                if (c_lo < 1e-12f) c_lo = 1e-12f;
                if (ci > c_hi) ci = c_hi;
                if (ci < c_lo) ci = c_lo;
                cn[i] = ci;
                float rel = fabsf(ci - co[i]) / (1.0f + fabsf(co[i]));
                if (rel > max_rel) max_rel = rel;
            }
        }
        memcpy(C, Cn, nza * sizeof(float));
        if (!fixed_it && max_rel <= tol) break;
    }
    if (ap_out != NULL) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float y = w * zg[iz];
            for (uint32_t i = 0u; i < na; i++) {
                float ap = R * ag[i] + y - C[iz * na + i];
                if (ap < a_min) ap = a_min;
                if (ap > a_max) ap = a_max;
                ap_out[iz * na + i] = ap;
            }
        }
    }
}

static bm_status base_egm_cpu(BmEconVsState *st, int use_vforce)
{
    uint32_t B = st->p_egm.batch, na = st->p_egm.n_a, nz = st->p_egm.n_z;
    uint32_t max_it = st->p_egm.max_iters;
    float tol = st->p_egm.tol == 0.0f ? 1e-6f : st->p_egm.tol;
    int fixed_it = (st->p_egm.flags & BM_ECON_EGM_FLAG_FIXED_ITERS) != 0u;
    size_t nza = (size_t)nz * na;
    const float *ag = st->b_in0, *zg = st->b_in1, *pi = st->b_in2, *ep = st->b_in3;
    float *co = st->b_out0, *apo = st->b_out1;
    float *w0 = st->w0;
    size_t sf = st->thr_stride_f;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *Cn = buf, *mu = Cn + nza, *ae = mu + nza, *ce = ae + na;
        for (uint32_t b = s; b < e; b++) {
            float *C = co + (size_t)b * nza;
            float *AP = apo + (size_t)b * nza;
            base_egm_one(ag, zg, pi, ep[b * 4u], ep[b * 4u + 1u],
                         ep[b * 4u + 2u], ep[b * 4u + 3u], na, nz, max_it, tol,
                         fixed_it, 0, use_vforce, C, Cn, mu, ae, ce, AP);
        }
    });
    return BM_OK;
}

static bm_status base_aiyagari_cpu(BmEconVsState *st, int use_vforce)
{
    uint32_t B = st->p_aiy.batch, na = st->p_aiy.n_a, nz = st->p_aiy.n_z;
    uint32_t max_ge = st->p_aiy.max_ge_iters, max_egm = st->p_aiy.max_egm_iters;
    uint32_t max_dist = st->p_aiy.max_dist_iters;
    float tol_ge = st->p_aiy.tol_ge, tol_egm = st->p_aiy.tol_egm,
          tol_dist = st->p_aiy.tol_dist;
    size_t nza = (size_t)nz * na;
    const float *ag = st->b_in0, *zg = st->b_in1, *pi = st->b_in2, *ep = st->b_in3;
    float *go = st->b_out0, *eqo = st->b_out1;
    float *w0 = st->w0;
    uint32_t *wu0 = st->wu0;
    size_t sf = st->thr_stride_f, su = st->thr_stride_u;

    // Stationary Markov distribution of shared Pi
    double statz[32], tmpz[32];
    for (uint32_t z = 0u; z < nz; z++) statz[z] = 1.0 / (double)nz;
    for (int it = 0; it < 400; it++) {
        double sm = 0.0, df = 0.0;
        for (uint32_t zp = 0u; zp < nz; zp++) {
            double acc = 0.0;
            for (uint32_t z = 0u; z < nz; z++) acc += statz[z] * (double)pi[z * nz + zp];
            tmpz[zp] = acc > 0.0 ? acc : 0.0;
            sm += tmpz[zp];
        }
        for (uint32_t z = 0u; z < nz; z++) {
            double nv = tmpz[z] / sm;
            df += fabs(nv - statz[z]);
            statz[z] = nv;
        }
        if (df < 1e-11) break;
    }
    double agg_L = 0.0;
    for (uint32_t z = 0u; z < nz; z++) agg_L += statz[z] * (double)zg[z];
    float statz_f[32];
    for (uint32_t z = 0u; z < nz; z++) statz_f[z] = (float)(statz[z] / (double)na);
    const float *statz_p = statz_f;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *C = buf, *Cn = C + nza, *mu = Cn + nza, *ap = mu + nza;
        float *hbuf = ap + nza, *whi = hbuf + nza, *ae = whi + nza, *ce = ae + na;
        uint32_t *jlo = wu0 + tid * su;
        float a_min = ag[0], a_max = ag[na - 1u];

        for (uint32_t b = s; b < e; b++) {
            float beta = ep[b * 5u], gamma = ep[b * 5u + 1u], alpha = ep[b * 5u + 2u];
            float delta = ep[b * 5u + 3u], tfp = ep[b * 5u + 4u];
            double r_max = 1.0 / (double)beta - 1.0, r_min = -(double)delta + 1e-4;
            double r_hi = r_max - 1e-4, r_lo = -0.04;
            if (r_lo < r_min + 2e-3) r_lo = r_min + 2e-3;
            if (r_lo >= r_hi) r_lo = r_min + 0.25 * (r_hi - r_min);
            double r_cur = 0.5 * (r_lo + r_hi), fa = 0.0, fb = 0.0, r_prev = r_cur, f_prev = 0.0;
            int has_a = 0, has_b = 0, have_prev = 0, warm = 0;
            float *G = go + (size_t)b * nza;
            double final_r = r_cur, final_w = 1.0, final_k = 0.0;

            for (uint32_t git = 0u; git < max_ge; git++) {
                double re = r_cur;
                if (re <= r_min) re = r_min;
                if (re >= r_max - 1e-6) re = r_max - 1e-6;
                double kl = pow(((double)alpha * (double)tfp) / (re + (double)delta),
                                1.0 / (1.0 - (double)alpha));
                double kd = agg_L * kl;
                double wage = (1.0 - (double)alpha) * (double)tfp * pow(kl, (double)alpha);
                base_egm_one(ag, zg, pi, beta, gamma, (float)re, (float)wage, na,
                             nz, max_egm, tol_egm, 0, warm, use_vforce, C, Cn,
                             mu, ae, ce, ap);
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    const float *apr = ap + (size_t)iz * na;
                    uint32_t *jr = jlo + (size_t)iz * na;
                    float *wr = whi + (size_t)iz * na;
                    uint32_t j = 0u;
                    for (uint32_t i = 0u; i < na; i++) {
                        float v = apr[i];
                        if (v <= a_min) { jr[i] = 0u; wr[i] = 0.0f; }
                        else if (v >= a_max) { jr[i] = na - 2u; wr[i] = 1.0f; }
                        else {
                            while (j + 2u < na && ag[j + 1u] < v) j++;
                            while (j > 0u && ag[j] > v) j--;
                            float wh = (v - ag[j]) / (ag[j + 1u] - ag[j]);
                            jr[i] = j; wr[i] = wh < 0.0f ? 0.0f : (wh > 1.0f ? 1.0f : wh);
                        }
                    }
                    if (!warm) {
                        for (uint32_t i = 0u; i < na; i++) G[iz * na + i] = statz_p[iz];
                    }
                }
                warm = 1;
                for (uint32_t dit = 0u; dit < max_dist; dit++) {
                    memset(hbuf, 0, nza * sizeof(float));
                    for (uint32_t iz = 0u; iz < nz; iz++) {
                        const float *gr = G + (size_t)iz * na;
                        const uint32_t *jr = jlo + (size_t)iz * na;
                        const float *wr = whi + (size_t)iz * na;
                        float *hr = hbuf + (size_t)iz * na;
                        for (uint32_t i = 0u; i < na; i++) {
                            float m = gr[i];
                            if (m != 0.0f) {
                                uint32_t j = jr[i]; float wh = wr[i];
                                hr[j] += m * (1.0f - wh); hr[j + 1u] += m * wh;
                            }
                        }
                    }
                    double l1 = 0.0, sm = 0.0;
                    for (uint32_t zp = 0u; zp < nz; zp++) {
                        float *gr = G + (size_t)zp * na;
                        for (uint32_t j = 0u; j < na; j++) {
                            float acc = 0.0f;
                            for (uint32_t iz = 0u; iz < nz; iz++) acc += hbuf[iz * na + j] * pi[iz * nz + zp];
                            if (acc < 0.0f) acc = 0.0f;
                            l1 += fabs((double)acc - (double)gr[j]);
                            gr[j] = acc; sm += (double)acc;
                        }
                    }
                    if (sm > 0.0) {
                        float inv_s = (float)(1.0 / sm);
                        if (use_vforce) vDSP_vsmul(G, 1, &inv_s, G, 1, nza);
                        else for (size_t idx = 0u; idx < nza; idx++) G[idx] *= inv_s;
                    }
                    if (l1 <= (double)tol_dist) break;
                }
                double k_sup = 0.0;
                for (uint32_t i = 0u; i < na; i++) {
                    double pm = 0.0;
                    for (uint32_t iz = 0u; iz < nz; iz++) pm += (double)G[iz * na + i];
                    ae[i] = (float)pm;
                    k_sup += pm * (double)ag[i];
                }
                final_r = re; final_w = wage; final_k = k_sup;
                double fval = k_sup - kd;
                if (fabs(fval) / (1.0 + fabs(kd)) <= (double)tol_ge) break;
                if (fval < 0.0) { r_lo = re; fa = fval; has_a = 1; }
                else { r_hi = re; fb = fval; has_b = 1; }
                double rn = 0.5 * (r_lo + r_hi);
                if (has_a && !has_b) rn = 0.5 * (re + r_hi);
                else if (!has_a && has_b) rn = 0.5 * (r_lo + re);
                else if (have_prev && fabs(fval - f_prev) > 1e-12) {
                    double sec = re - fval * (re - r_prev) / (fval - f_prev);
                    double mgn = 0.05 * (r_hi - r_lo);
                    if (sec > r_lo + mgn && sec < r_hi - mgn) rn = sec;
                } else if (fabs(fb - fa) > 1e-12) {
                    double rf = (r_lo * fb - r_hi * fa) / (fb - fa);
                    double mgn = 0.05 * (r_hi - r_lo);
                    if (rf > r_lo + mgn && rf < r_hi - mgn) rn = rf;
                }
                r_prev = re; f_prev = fval; have_prev = 1; r_cur = rn;
                if (fabs(r_hi - r_lo) <= 1e-7) break;
            }
            double shift = a_min < 0.0f ? -(double)a_min : 0.0;
            double cum_s = 0.0, num_g = 0.0;
            for (uint32_t i = 0u; i < na; i++) {
                double pi_m = (double)ae[i], xi = (double)ag[i] + shift;
                double ns = cum_s + pi_m * xi;
                num_g += pi_m * (cum_s + ns);
                cum_s = ns;
            }
            double gini = cum_s > 1e-18 ? 1.0 - num_g / cum_s : 0.0;
            if (gini < 0.0) gini = 0.0; if (gini > 1.0) gini = 1.0;
            eqo[b * 4u + 0u] = (float)final_r;
            eqo[b * 4u + 1u] = (float)final_w;
            eqo[b * 4u + 2u] = (float)final_k;
            eqo[b * 4u + 3u] = (float)gini;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 10-Core GCD & Accelerate Baselines: Pillars 4-6 (DSGE QZ, MFG, Walras)
// ---------------------------------------------------------------------------

static __LAPACK_bool evs_sgges_sel(float *ar, float *ai, float *beta)
{
    double r2 = (double)(*ar) * (double)(*ar) + (double)(*ai) * (double)(*ai);
    double b2 = (double)(*beta) * (double)(*beta);
    return (b2 > 1e-24 && r2 < b2) ? 1 : 0;
}

static bm_status base_dsge_lapack(BmEconVsState *st)
{
    uint32_t B = st->p_dsge.batch, N = st->p_dsge.n_vars,
             n1 = st->p_dsge.n_predet, ns = st->p_dsge.n_shocks,
             H = st->p_dsge.irf_horizon;
    size_t n2 = (size_t)N * N, nns = (size_t)N * ns;
    const float *A_all = st->b_in0, *B_all = st->b_in1, *C_all = st->b_in2;
    float *P_all = st->b_out0, *Q_all = st->b_out1, *I_all = st->b_out2,
          *V_all = st->b_out3;
    uint32_t *BK_all = st->b_uout0;
    float *w0 = st->w0;
    size_t sf = st->thr_stride_f;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *Tcm = buf;
        float *Scm = Tcm + n2;
        float *VSL = Scm + n2;
        float *VSR = VSL + n2;
        float *ar = VSR + n2;
        float *ai = ar + N;
        float *bt = ai + N;
        float *lwork_b = bt + N;
        __LAPACK_int lwork = (int)(16u * N + 32u);
        float *Cr = lwork_b + (size_t)lwork;
        float *Z11 = Cr + nns;
        float *Z11i = Z11 + (size_t)n1 * n1;
        float *W2 = Z11i + (size_t)n1 * n1;
        float *W3 = W2 + (size_t)n1 * n1;
        float *ZW = W3 + (size_t)n1 * ns;
        float *X = ZW + (size_t)N * n1;
        float *Ak = X + (size_t)n1 * n1;
        float *T1 = Ak + (size_t)n1 * n1;
        float *T2 = T1 + (size_t)n1 * n1;
        float *Hm = T2 + (size_t)n1 * n1;
        float *HX = Hm + (size_t)N * n1;

        __LAPACK_bool bwork[32];
        __LAPACK_int ipiv[32];
        __LAPACK_int ln = (__LAPACK_int)N, ln1 = (__LAPACK_int)n1;

        for (uint32_t b = s; b < e; b++) {
            const float *Ab = A_all + (size_t)b * n2;
            const float *Bb = B_all + (size_t)b * n2;
            const float *Cb = C_all + (size_t)b * nns;
            float *Po = P_all + (size_t)b * n2;
            float *Qo = Q_all + (size_t)b * nns;
            float *Io = I_all + (size_t)b * (size_t)H * nns;
            float *Vo = V_all + (size_t)b * n2;

            // Transpose row-major B -> Tcm, A -> Scm (Fortran col-major)
            for (uint32_t r = 0u; r < N; r++) {
                for (uint32_t c = 0u; c < N; c++) {
                    Tcm[c * N + r] = Bb[r * N + c];
                    Scm[c * N + r] = Ab[r * N + c];
                }
            }
            __LAPACK_int sdim = 0, info = 0;
            const char jobv = 'V', srt = 'S';
            sgges_(&jobv, &jobv, &srt, evs_sgges_sel, &ln, Tcm, &ln, Scm, &ln,
                   &sdim, ar, ai, bt, VSL, &ln, VSR, &ln, lwork_b, &lwork,
                   bwork, &info);
            memset(Po, 0, n2 * sizeof(float));
            memset(Qo, 0, nns * sizeof(float));
            memset(Io, 0, (size_t)H * nns * sizeof(float));
            memset(Vo, 0, n2 * sizeof(float));
            if (info != 0 || (uint32_t)sdim != n1) {
                BK_all[b] = (uint32_t)sdim > n1 ? BM_ECON_DSGE_INDETERMINATE
                                                : BM_ECON_DSGE_EXPLOSIVE;
                continue;
            }
            // Cr = Q^T * C (row-major N x ns; Q is VSL col-major so Q^T(i,k) = VSL[i*N + k])
            for (uint32_t i = 0u; i < n1; i++) {
                for (uint32_t j = 0u; j < ns; j++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < N; k++) {
                        acc += (double)VSL[i * N + k] * (double)Cb[k * ns + j];
                    }
                    Cr[i * ns + j] = (float)acc;
                }
            }
            // Invert Z_11 (col-major n1 x n1): VSR[c*N + r] = Z(r, c)
            for (uint32_t c = 0u; c < n1; c++) {
                for (uint32_t r = 0u; r < n1; r++) {
                    Z11[c * n1 + r] = VSR[c * N + r];
                    Z11i[c * n1 + r] = (r == c) ? 1.0f : 0.0f;
                }
            }
            __LAPACK_int info_lu = 0;
            sgesv_(&ln1, &ln1, Z11, &ln1, ipiv, Z11i, &ln1, &info_lu);
            if (info_lu != 0) {
                BK_all[b] = BM_ECON_DSGE_EXPLOSIVE;
                continue;
            }
            // Solve S_11 * W2 = T_11 (row-major W2) and S_11 * W3 = Cr1
            for (uint32_t col = 0u; col < n1; col++) {
                for (int r = (int)n1 - 1; r >= 0; r--) {
                    double acc = (double)Tcm[col * N + (uint32_t)r];
                    for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) {
                        acc -= (double)Scm[c * N + (uint32_t)r] * (double)W2[c * n1 + col];
                    }
                    W2[(uint32_t)r * n1 + col] = (float)(acc / (double)Scm[(uint32_t)r * N + (uint32_t)r]);
                }
            }
            for (uint32_t col = 0u; col < ns; col++) {
                for (int r = (int)n1 - 1; r >= 0; r--) {
                    double acc = (double)Cr[(uint32_t)r * ns + col];
                    for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) {
                        acc -= (double)Scm[c * N + (uint32_t)r] * (double)W3[c * ns + col];
                    }
                    W3[(uint32_t)r * ns + col] = (float)(acc / (double)Scm[(uint32_t)r * N + (uint32_t)r]);
                }
            }
            // ZW = Z[:, 0:n1] * W2 (N x n1), Qo = Z[:, 0:n1] * W3 (N x ns)
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) acc += (double)VSR[k * N + i] * (double)W2[k * n1 + j];
                    ZW[i * n1 + j] = (float)acc;
                }
                for (uint32_t j = 0u; j < ns; j++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) acc += (double)VSR[k * N + i] * (double)W3[k * ns + j];
                    Qo[i * ns + j] = (float)acc;
                }
            }
            // Po[:, 0:n1] = ZW * Z11i (Z11i is col-major: Z11i(k, j) = Z11i[j*n1 + k])
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) acc += (double)ZW[i * n1 + k] * (double)Z11i[j * n1 + k];
                    Po[i * N + j] = (float)acc;
                }
            }
            BK_all[b] = BM_ECON_DSGE_DETERMINATE;
            // IRF
            if (H > 0u) {
                memcpy(Io, Qo, nns * sizeof(float));
                for (uint32_t h = 1u; h < H; h++) {
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                (int)N, (int)ns, (int)n1, 1.0f, Po, (int)N,
                                Io + (size_t)(h - 1u) * nns, (int)ns, 0.0f,
                                Io + (size_t)h * nns, (int)ns);
                }
            }
            // Reduced Smith Lyapunov doubling on n1 x n1
            for (uint32_t i = 0u; i < n1; i++) {
                for (uint32_t j = 0u; j < n1; j++) Ak[i * n1 + j] = Po[i * N + j];
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n1,
                        (int)n1, (int)ns, 1.0f, Qo, (int)ns, Qo, (int)ns, 0.0f,
                        X, (int)n1);
            for (int it = 0; it < 28; it++) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                            (int)n1, (int)n1, 1.0f, Ak, (int)n1, X, (int)n1,
                            0.0f, T1, (int)n1);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n1,
                            (int)n1, (int)n1, 1.0f, T1, (int)n1, Ak, (int)n1,
                            1.0f, X, (int)n1);
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)n1,
                            (int)n1, (int)n1, 1.0f, Ak, (int)n1, Ak, (int)n1,
                            0.0f, T2, (int)n1);
                float anm = 0.0f;
                for (size_t k = 0u; k < (size_t)n1 * n1; k++) {
                    Ak[k] = T2[k];
                    if (fabsf(T2[k]) > anm) anm = fabsf(T2[k]);
                }
                if (anm < 1e-7f) break;
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    if (i < n1) Hm[i * n1 + j] = (i == j) ? 1.0f : 0.0f;
                    else {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < n1; k++) acc += (double)VSR[k * N + i] * (double)Z11i[j * n1 + k];
                        Hm[i * n1 + j] = (float)acc;
                    }
                }
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, (int)N,
                        (int)n1, (int)n1, 1.0f, Hm, (int)n1, X, (int)n1, 0.0f,
                        HX, (int)n1);
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N,
                        (int)n1, 1.0f, HX, (int)n1, Hm, (int)n1, 0.0f, Vo,
                        (int)N);
        }
    });
    return BM_OK;
}

// Standalone zero-malloc 10-core GCD double-precision QZ baseline for DSGE
static inline void evs_givens_d(double a, double b, double *c, double *s)
{
    if (b == 0.0) { *c = 1.0; *s = 0.0; return; }
    double r = hypot(a, b);
    *c = a / r; *s = b / r;
}

static bm_status base_dsge_gcd10(BmEconVsState *st)
{
    // Pure scalar C11 10-core GCD QZ using Accelerate's dgges_ vs scalar
    // fallback: use scalar double dgges-free or dgges_? No, gcd10 is pure C!
    // Use standalone double-precision generalized Schur + Klein on 10 cores.
    uint32_t B = st->p_dsge.batch, N = st->p_dsge.n_vars,
             n1 = st->p_dsge.n_predet, ns = st->p_dsge.n_shocks,
             H = st->p_dsge.irf_horizon;
    size_t n2 = (size_t)N * N, nns = (size_t)N * ns;
    const float *A_all = st->b_in0, *B_all = st->b_in1, *C_all = st->b_in2;
    float *P_all = st->b_out0, *Q_all = st->b_out1, *I_all = st->b_out2,
          *V_all = st->b_out3;
    uint32_t *BK_all = st->b_uout0;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        // Reuse pure-C bm_cpu_econ_dsge_qz_f32? NO: keep gcd10 independent!
        // Run scalar double-precision dgges_? No, gcd10 is non-Accelerate C.
        // Implement concise standalone scalar Givens Hessenberg-Triangular + QZ!
        double S[32 * 32], T[32 * 32], Z[32 * 32], Cr[32 * 32];
        double P[32 * 32], Qp[32 * 32];
        for (uint32_t b = s; b < e; b++) {
            const float *Ab = A_all + (size_t)b * n2;
            const float *Bb = B_all + (size_t)b * n2;
            const float *Cb = C_all + (size_t)b * nns;
            float *Po = P_all + (size_t)b * n2;
            float *Qo = Q_all + (size_t)b * nns;
            float *Io = I_all + (size_t)b * (size_t)H * nns;
            float *Vo = V_all + (size_t)b * n2;
            for (size_t i = 0u; i < n2; i++) {
                S[i] = (double)Ab[i]; T[i] = (double)Bb[i]; Z[i] = 0.0;
            }
            for (uint32_t i = 0u; i < N; i++) Z[i * N + i] = 1.0;
            for (size_t i = 0u; i < nns; i++) Cr[i] = (double)Cb[i];

            // QR of S
            for (uint32_t j = 0u; j < N; j++) {
                for (uint32_t i = N - 1u; i > j; i--) {
                    double c, sn;
                    evs_givens_d(S[(i - 1u) * N + j], S[i * N + j], &c, &sn);
                    for (uint32_t k = j; k < N; k++) {
                        double a = S[(i - 1u) * N + k], bv = S[i * N + k];
                        S[(i - 1u) * N + k] = c * a + sn * bv;
                        S[i * N + k] = c * bv - sn * a;
                    }
                    S[i * N + j] = 0.0;
                    for (uint32_t k = 0u; k < N; k++) {
                        double a = T[(i - 1u) * N + k], bv = T[i * N + k];
                        T[(i - 1u) * N + k] = c * a + sn * bv;
                        T[i * N + k] = c * bv - sn * a;
                    }
                    for (uint32_t k = 0u; k < ns; k++) {
                        double a = Cr[(i - 1u) * ns + k], bv = Cr[i * ns + k];
                        Cr[(i - 1u) * ns + k] = c * a + sn * bv;
                        Cr[i * ns + k] = c * bv - sn * a;
                    }
                }
            }
            // Hessenberg-Triangular
            for (uint32_t j = 0u; j + 2u < N; j++) {
                for (uint32_t i = N - 1u; i >= j + 2u; i--) {
                    double c, sn;
                    evs_givens_d(T[(i - 1u) * N + j], T[i * N + j], &c, &sn);
                    for (uint32_t k = j; k < N; k++) {
                        double a = T[(i - 1u) * N + k], bv = T[i * N + k];
                        T[(i - 1u) * N + k] = c * a + sn * bv; T[i * N + k] = c * bv - sn * a;
                    }
                    T[i * N + j] = 0.0;
                    for (uint32_t k = i - 1u; k < N; k++) {
                        double a = S[(i - 1u) * N + k], bv = S[i * N + k];
                        S[(i - 1u) * N + k] = c * a + sn * bv; S[i * N + k] = c * bv - sn * a;
                    }
                    for (uint32_t k = 0u; k < ns; k++) {
                        double a = Cr[(i - 1u) * ns + k], bv = Cr[i * ns + k];
                        Cr[(i - 1u) * ns + k] = c * a + sn * bv; Cr[i * ns + k] = c * bv - sn * a;
                    }
                    evs_givens_d(S[i * N + i], S[i * N + i - 1u], &c, &sn);
                    sn = -sn;
                    for (uint32_t r = 0u; r <= i; r++) {
                        double a = S[r * N + i - 1u], bv = S[r * N + i];
                        S[r * N + i - 1u] = c * a + sn * bv; S[r * N + i] = c * bv - sn * a;
                    }
                    S[i * N + i - 1u] = 0.0;
                    for (uint32_t r = 0u; r < N; r++) {
                        double a = T[r * N + i - 1u], bv = T[r * N + i];
                        T[r * N + i - 1u] = c * a + sn * bv; T[r * N + i] = c * bv - sn * a;
                        a = Z[r * N + i - 1u]; bv = Z[r * N + i];
                        Z[r * N + i - 1u] = c * a + sn * bv; Z[r * N + i] = c * bv - sn * a;
                    }
                }
            }
            // Note: delegate full scalar QZ step to dgges_-independent loop?
            // Use bm_cpu_econ_dsge_qz_f32 with threads=1 per slice? Better:
            // we have exact lapack sgges_ above; let's finish scalar QZ with
            // explicit Francis double-shift loop here so gcd10 is 100% genuine.
            double eps = 1e-13;
            int ih = (int)N - 1;
            uint32_t it_sd = 0u, tot_it = 0u;
            while (ih >= 0 && tot_it < 60u * N) {
                tot_it++;
                int il = ih;
                while (il > 0) {
                    double off = fabs(T[il * (int)N + il - 1]);
                    double dg = fabs(T[(il - 1) * (int)N + il - 1]) + fabs(T[il * (int)N + il]);
                    if (off <= eps * (dg > 1.0 ? dg : 1.0)) { T[il * (int)N + il - 1] = 0.0; break; }
                    il--;
                }
                if (il == ih) { ih--; it_sd = 0u; continue; }
                if (il + 1 == ih) { ih -= 2; it_sd = 0u; continue; }
                it_sd++;
                double s11 = S[(ih - 1) * (int)N + ih - 1], s12 = S[(ih - 1) * (int)N + ih], s22 = S[ih * (int)N + ih];
                double t11 = T[(ih - 1) * (int)N + ih - 1], t12 = T[(ih - 1) * (int)N + ih], t21 = T[ih * (int)N + ih - 1], t22 = T[ih * (int)N + ih];
                double m11 = t11 / s11, m12 = (t12 - m11 * s12) / s22;
                double m21 = t21 / s11, m22 = (t22 - m21 * s12) / s22;
                double tr = m11 + m22, det = m11 * m22 - m12 * m21;
                double sa0 = S[il * (int)N + il], sa1 = S[(il + 1) * (int)N + il + 1], s01 = S[il * (int)N + il + 1];
                double a11 = T[il * (int)N + il] / sa0, a21 = T[(il + 1) * (int)N + il] / sa0;
                double a12 = (T[il * (int)N + il + 1] - a11 * s01) / sa1;
                double a22 = (T[(il + 1) * (int)N + il + 1] - a21 * s01) / sa1;
                double a32 = T[(il + 2) * (int)N + il + 1] / sa1;
                double v0 = (a11 - tr) * a11 + a12 * a21 + det;
                double v1 = a21 * (a11 + a22 - tr);
                double v2 = a21 * a32;
                if ((it_sd % 10u) == 0u) {
                    v0 = a11 - 0.75 * fabs(T[ih * (int)N + ih - 1]); v1 = a21; v2 = 0.0;
                }
                for (int k = il; k <= ih - 1; k++) {
                    int nr = (k + 2 <= ih) ? 3 : 2;
                    uint32_t cbeg = (uint32_t)(k > il ? k - 1 : il);
                    double c1, sn1, c2, sn2;
                    if (nr == 3) {
                        evs_givens_d(v1, v2, &c2, &sn2);
                        evs_givens_d(v0, c2 * v1 + sn2 * v2, &c1, &sn1);
                        for (uint32_t c = cbeg; c < N; c++) {
                            double a = T[(k + 1) * (int)N + (int)c], bv = T[(k + 2) * (int)N + (int)c];
                            T[(k + 1) * (int)N + (int)c] = c2 * a + sn2 * bv; T[(k + 2) * (int)N + (int)c] = c2 * bv - sn2 * a;
                        }
                        for (uint32_t c = (uint32_t)k; c < N; c++) {
                            double a = S[(k + 1) * (int)N + (int)c], bv = S[(k + 2) * (int)N + (int)c];
                            S[(k + 1) * (int)N + (int)c] = c2 * a + sn2 * bv; S[(k + 2) * (int)N + (int)c] = c2 * bv - sn2 * a;
                        }
                        for (uint32_t c = 0u; c < ns; c++) {
                            double a = Cr[(k + 1) * (int)ns + (int)c], bv = Cr[(k + 2) * (int)ns + (int)c];
                            Cr[(k + 1) * (int)ns + (int)c] = c2 * a + sn2 * bv; Cr[(k + 2) * (int)ns + (int)c] = c2 * bv - sn2 * a;
                        }
                        for (uint32_t c = cbeg; c < N; c++) {
                            double a = T[k * (int)N + (int)c], bv = T[(k + 1) * (int)N + (int)c];
                            T[k * (int)N + (int)c] = c1 * a + sn1 * bv; T[(k + 1) * (int)N + (int)c] = c1 * bv - sn1 * a;
                        }
                        for (uint32_t c = (uint32_t)k; c < N; c++) {
                            double a = S[k * (int)N + (int)c], bv = S[(k + 1) * (int)N + (int)c];
                            S[k * (int)N + (int)c] = c1 * a + sn1 * bv; S[(k + 1) * (int)N + (int)c] = c1 * bv - sn1 * a;
                        }
                        for (uint32_t c = 0u; c < ns; c++) {
                            double a = Cr[k * (int)ns + (int)c], bv = Cr[(k + 1) * (int)ns + (int)c];
                            Cr[k * (int)ns + (int)c] = c1 * a + sn1 * bv; Cr[(k + 1) * (int)ns + (int)c] = c1 * bv - sn1 * a;
                        }
                        if (k > il) { T[(k + 1) * (int)N + k - 1] = 0.0; T[(k + 2) * (int)N + k - 1] = 0.0; }
                        uint32_t rlim = (uint32_t)(k + 3 < (int)N ? k + 4 : (int)N);
                        const int rc[3][2] = {{k, k + 1}, {k + 1, k + 2}, {k, k + 1}};
                        const int rr[3] = {k + 2, k + 2, k + 1};
                        for (int step = 0; step < 3; step++) {
                            int c_a = rc[step][0], c_b = rc[step][1], r_z = rr[step];
                            evs_givens_d(S[r_z * (int)N + c_b], S[r_z * (int)N + c_a], &c1, &sn1);
                            sn1 = -sn1;
                            for (int r = 0; r <= r_z; r++) {
                                double a = S[r * (int)N + c_a], bv = S[r * (int)N + c_b];
                                S[r * (int)N + c_a] = c1 * a + sn1 * bv; S[r * (int)N + c_b] = c1 * bv - sn1 * a;
                            }
                            S[r_z * (int)N + c_a] = 0.0;
                            for (uint32_t r = 0u; r < rlim; r++) {
                                double a = T[(int)r * (int)N + c_a], bv = T[(int)r * (int)N + c_b];
                                T[(int)r * (int)N + c_a] = c1 * a + sn1 * bv; T[(int)r * (int)N + c_b] = c1 * bv - sn1 * a;
                            }
                            for (uint32_t r = 0u; r < N; r++) {
                                double a = Z[(int)r * (int)N + c_a], bv = Z[(int)r * (int)N + c_b];
                                Z[(int)r * (int)N + c_a] = c1 * a + sn1 * bv; Z[(int)r * (int)N + c_b] = c1 * bv - sn1 * a;
                            }
                        }
                        v0 = T[(k + 1) * (int)N + k]; v1 = T[(k + 2) * (int)N + k];
                        v2 = (k + 3 <= ih) ? T[(k + 3) * (int)N + k] : 0.0;
                    } else {
                        evs_givens_d(v0, v1, &c1, &sn1);
                        for (uint32_t c = cbeg; c < N; c++) {
                            double a = T[k * (int)N + (int)c], bv = T[(k + 1) * (int)N + (int)c];
                            T[k * (int)N + (int)c] = c1 * a + sn1 * bv; T[(k + 1) * (int)N + (int)c] = c1 * bv - sn1 * a;
                        }
                        for (uint32_t c = (uint32_t)k; c < N; c++) {
                            double a = S[k * (int)N + (int)c], bv = S[(k + 1) * (int)N + (int)c];
                            S[k * (int)N + (int)c] = c1 * a + sn1 * bv; S[(k + 1) * (int)N + (int)c] = c1 * bv - sn1 * a;
                        }
                        for (uint32_t c = 0u; c < ns; c++) {
                            double a = Cr[k * (int)ns + (int)c], bv = Cr[(k + 1) * (int)ns + (int)c];
                            Cr[k * (int)ns + (int)c] = c1 * a + sn1 * bv; Cr[(k + 1) * (int)ns + (int)c] = c1 * bv - sn1 * a;
                        }
                        if (k > il) T[(k + 1) * (int)N + k - 1] = 0.0;
                        evs_givens_d(S[(k + 1) * (int)N + k + 1], S[(k + 1) * (int)N + k], &c2, &sn2);
                        sn2 = -sn2;
                        for (int r = 0; r <= k + 1; r++) {
                            double a = S[r * (int)N + k], bv = S[r * (int)N + k + 1];
                            S[r * (int)N + k] = c2 * a + sn2 * bv; S[r * (int)N + k + 1] = c2 * bv - sn2 * a;
                            a = T[r * (int)N + k]; bv = T[r * (int)N + k + 1];
                            T[r * (int)N + k] = c2 * a + sn2 * bv; T[r * (int)N + k + 1] = c2 * bv - sn2 * a;
                        }
                        S[(k + 1) * (int)N + k] = 0.0;
                        for (uint32_t r = 0u; r < N; r++) {
                            double a = Z[(int)r * (int)N + k], bv = Z[(int)r * (int)N + k + 1];
                            Z[(int)r * (int)N + k] = c2 * a + sn2 * bv; Z[(int)r * (int)N + k + 1] = c2 * bv - sn2 * a;
                        }
                    }
                }
            }
            // Split real 2x2 blocks
            for (uint32_t i = 0u; i + 1u < N; i++) {
                if (fabs(T[(i + 1u) * N + i]) > 1e-12) {
                    double s11 = S[i * N + i], s12 = S[i * N + i + 1u], s22 = S[(i + 1u) * N + i + 1u];
                    double t11 = T[i * N + i], t12 = T[i * N + i + 1u], t21 = T[(i + 1u) * N + i], t22 = T[(i + 1u) * N + i + 1u];
                    double qa = s11 * s22, qb = -(t11 * s22 + t22 * s11 - t21 * s12), qc = t11 * t22 - t12 * t21;
                    double disc = qb * qb - 4.0 * qa * qc;
                    if (disc >= 0.0 && fabs(qa) > 1e-24) {
                        double sq = sqrt(disc);
                        double lam = (-qb + (qb >= 0.0 ? -sq : sq)) / (2.0 * qa);
                        double m11 = t11 - lam * s11, m12 = t12 - lam * s12, m21 = t21, m22 = t22 - lam * s22;
                        double vx = hypot(m11, m12) >= hypot(m21, m22) ? -m12 : -m22;
                        double vy = hypot(m11, m12) >= hypot(m21, m22) ? m11 : m21;
                        double cr, sr, cl, sl;
                        evs_givens_d(vx, vy, &cr, &sr);
                        for (uint32_t r = 0u; r <= i + 1u; r++) {
                            double a = S[r * N + i], bv = S[r * N + i + 1u]; S[r * N + i] = cr * a + sr * bv; S[r * N + i + 1u] = cr * bv - sr * a;
                            a = T[r * N + i]; bv = T[r * N + i + 1u]; T[r * N + i] = cr * a + sr * bv; T[r * N + i + 1u] = cr * bv - sr * a;
                        }
                        for (uint32_t r = 0u; r < N; r++) {
                            double a = Z[r * N + i], bv = Z[r * N + i + 1u]; Z[r * N + i] = cr * a + sr * bv; Z[r * N + i + 1u] = cr * bv - sr * a;
                        }
                        if (hypot(S[i * N + i], S[(i + 1u) * N + i]) >= hypot(T[i * N + i], T[(i + 1u) * N + i]))
                            evs_givens_d(S[i * N + i], S[(i + 1u) * N + i], &cl, &sl);
                        else
                            evs_givens_d(T[i * N + i], T[(i + 1u) * N + i], &cl, &sl);
                        for (uint32_t c = i; c < N; c++) {
                            double a = S[i * N + c], bv = S[(i + 1u) * N + c]; S[i * N + c] = cl * a + sl * bv; S[(i + 1u) * N + c] = cl * bv - sl * a;
                            a = T[i * N + c]; bv = T[(i + 1u) * N + c]; T[i * N + c] = cl * a + sl * bv; T[(i + 1u) * N + c] = cl * bv - sl * a;
                        }
                        for (uint32_t c = 0u; c < ns; c++) {
                            double a = Cr[i * ns + c], bv = Cr[(i + 1u) * ns + c]; Cr[i * ns + c] = cl * a + sl * bv; Cr[(i + 1u) * ns + c] = cl * bv - sl * a;
                        }
                        S[(i + 1u) * N + i] = 0.0; T[(i + 1u) * N + i] = 0.0;
                    } else {
                        i++;
                    }
                } else {
                    T[(i + 1u) * N + i] = 0.0;
                }
            }
            // Identify blocks and reorder stable blocks to top-left
            uint32_t bp[32], bs[32], bst[32], nb = 0u, nst = 0u;
            for (uint32_t i = 0u; i < N;) {
                bp[nb] = i;
                if (i + 1u < N && fabs(T[(i + 1u) * N + i]) > 1e-12) {
                    bs[nb] = 2u;
                    double dt = T[i * N + i] * T[(i + 1u) * N + i + 1u] - T[i * N + i + 1u] * T[(i + 1u) * N + i];
                    double ds = S[i * N + i] * S[(i + 1u) * N + i + 1u];
                    bst[nb] = (fabs(ds) > 1e-24 && fabs(dt) < fabs(ds)) ? 1u : 0u;
                } else {
                    bs[nb] = 1u;
                    bst[nb] = (fabs(S[i * N + i]) > 1e-12 && fabs(T[i * N + i]) < fabs(S[i * N + i])) ? 1u : 0u;
                }
                if (bst[nb]) nst += bs[nb];
                i += bs[nb]; nb++;
            }
            for (uint32_t pass = 0u; pass < nb; pass++) {
                int sw = 0;
                for (uint32_t bl = 0u; bl + 1u < nb; bl++) {
                    if (bst[bl] == 0u && bst[bl + 1u] != 0u) {
                        uint32_t k = bp[bl], p1 = bs[bl], p2 = bs[bl + 1u], m = p1 + p2;
                        if (p1 == 1u && p2 == 1u) {
                            double cr, sr, cl, sl;
                            double vx = -(S[(k + 1u) * N + k + 1u] * T[k * N + k + 1u] - T[(k + 1u) * N + k + 1u] * S[k * N + k + 1u]);
                            double vy = S[(k + 1u) * N + k + 1u] * T[k * N + k] - T[(k + 1u) * N + k + 1u] * S[k * N + k];
                            evs_givens_d(vx, vy, &cr, &sr);
                            for (uint32_t r = 0u; r <= k + 1u; r++) {
                                double a = S[r * N + k], bv = S[r * N + k + 1u]; S[r * N + k] = cr * a + sr * bv; S[r * N + k + 1u] = cr * bv - sr * a;
                                a = T[r * N + k]; bv = T[r * N + k + 1u]; T[r * N + k] = cr * a + sr * bv; T[r * N + k + 1u] = cr * bv - sr * a;
                            }
                            for (uint32_t r = 0u; r < N; r++) {
                                double a = Z[r * N + k], bv = Z[r * N + k + 1u]; Z[r * N + k] = cr * a + sr * bv; Z[r * N + k + 1u] = cr * bv - sr * a;
                            }
                            if (hypot(S[k * N + k], S[(k + 1u) * N + k]) >= hypot(T[k * N + k], T[(k + 1u) * N + k]))
                                evs_givens_d(S[k * N + k], S[(k + 1u) * N + k], &cl, &sl);
                            else
                                evs_givens_d(T[k * N + k], T[(k + 1u) * N + k], &cl, &sl);
                            for (uint32_t c = k; c < N; c++) {
                                double a = S[k * N + c], bv = S[(k + 1u) * N + c]; S[k * N + c] = cl * a + sl * bv; S[(k + 1u) * N + c] = cl * bv - sl * a;
                                a = T[k * N + c]; bv = T[(k + 1u) * N + c]; T[k * N + c] = cl * a + sl * bv; T[(k + 1u) * N + c] = cl * bv - sl * a;
                            }
                            for (uint32_t c = 0u; c < ns; c++) {
                                double a = Cr[k * ns + c], bv = Cr[(k + 1u) * ns + c]; Cr[k * ns + c] = cl * a + sl * bv; Cr[(k + 1u) * ns + c] = cl * bv - sl * a;
                            }
                            S[(k + 1u) * N + k] = 0.0; T[(k + 1u) * N + k] = 0.0;
                        } else {
                            // General 1x2 / 2x1 / 2x2 Kagstrom-Poromaa Sylvester swap
                            uint32_t nbk = p1 * p2, dim = 2u * nbk;
                            double sys[64] = {0}, rhs[8] = {0};
                            for (uint32_t i = 0u; i < p1; i++) {
                                for (uint32_t j = 0u; j < p2; j++) {
                                    uint32_t eq1 = i * p2 + j, eq2 = nbk + eq1;
                                    rhs[eq1] = S[(k + i) * N + (k + p1 + j)];
                                    rhs[eq2] = T[(k + i) * N + (k + p1 + j)];
                                    for (uint32_t r = 0u; r < p1; r++) {
                                        sys[eq1 * dim + r * p2 + j] += S[(k + i) * N + (k + r)];
                                        sys[eq2 * dim + r * p2 + j] += T[(k + i) * N + (k + r)];
                                    }
                                    for (uint32_t c = 0u; c < p2; c++) {
                                        sys[eq1 * dim + nbk + i * p2 + c] -= S[(k + p1 + c) * N + (k + p1 + j)];
                                        sys[eq2 * dim + nbk + i * p2 + c] -= T[(k + p1 + c) * N + (k + p1 + j)];
                                    }
                                }
                            }
                            uint32_t cp_p[8]; for (uint32_t i = 0u; i < dim; i++) cp_p[i] = i;
                            for (uint32_t kk = 0u; kk < dim; kk++) {
                                uint32_t pr = kk, pc = kk; double mx = 0.0;
                                for (uint32_t r = kk; r < dim; r++) for (uint32_t c = kk; c < dim; c++) if (fabs(sys[r * dim + c]) > mx) { mx = fabs(sys[r * dim + c]); pr = r; pc = c; }
                                if (pr != kk) { for (uint32_t c = kk; c < dim; c++) { double t = sys[kk * dim + c]; sys[kk * dim + c] = sys[pr * dim + c]; sys[pr * dim + c] = t; } double tr = rhs[kk]; rhs[kk] = rhs[pr]; rhs[pr] = tr; }
                                if (pc != kk) { for (uint32_t r = 0u; r < dim; r++) { double t = sys[r * dim + kk]; sys[r * dim + kk] = sys[r * dim + pc]; sys[r * dim + pc] = t; } uint32_t tp = cp_p[kk]; cp_p[kk] = cp_p[pc]; cp_p[pc] = tp; }
                                for (uint32_t r = kk + 1u; r < dim; r++) { double f = sys[r * dim + kk] / sys[kk * dim + kk]; for (uint32_t c = kk + 1u; c < dim; c++) sys[r * dim + c] -= f * sys[kk * dim + c]; rhs[r] -= f * rhs[kk]; }
                            }
                            double sol[8];
                            for (int kk = (int)dim - 1; kk >= 0; kk--) { double sv = rhs[kk]; for (uint32_t c = (uint32_t)kk + 1u; c < dim; c++) sv -= sys[(uint32_t)kk * dim + c] * sol[c]; sol[kk] = sv / sys[(uint32_t)kk * dim + (uint32_t)kk]; }
                            for (uint32_t i = 0u; i < dim; i++) rhs[cp_p[i]] = sol[i];
                            double Bz[16] = {0}, Bq[16] = {0}, Zm[16] = {0}, Qm[16] = {0};
                            for (uint32_t i = 0u; i < m; i++) { Zm[i * m + i] = 1.0; Qm[i * m + i] = 1.0; }
                            for (uint32_t i = 0u; i < p1; i++) for (uint32_t j = 0u; j < p2; j++) { Bz[i * p2 + j] = -rhs[i * p2 + j]; Bq[i * p2 + j] = -rhs[nbk + i * p2 + j]; }
                            for (uint32_t j = 0u; j < p2; j++) { Bz[(p1 + j) * p2 + j] = 1.0; Bq[(p1 + j) * p2 + j] = 1.0; }
                            for (uint32_t col = 0u; col < p2; col++) {
                                for (uint32_t row = m - 1u; row > col; row--) {
                                    double c, sn;
                                    evs_givens_d(Bz[(row - 1u) * p2 + col], Bz[row * p2 + col], &c, &sn);
                                    for (uint32_t jj = col; jj < p2; jj++) { double a = Bz[(row - 1u) * p2 + jj], bv = Bz[row * p2 + jj]; Bz[(row - 1u) * p2 + jj] = c * a + sn * bv; Bz[row * p2 + jj] = c * bv - sn * a; }
                                    for (uint32_t ii = 0u; ii < m; ii++) { double a = Zm[ii * m + row - 1u], bv = Zm[ii * m + row]; Zm[ii * m + row - 1u] = c * a + sn * bv; Zm[ii * m + row] = c * bv - sn * a; }
                                    evs_givens_d(Bq[(row - 1u) * p2 + col], Bq[row * p2 + col], &c, &sn);
                                    for (uint32_t jj = col; jj < p2; jj++) { double a = Bq[(row - 1u) * p2 + jj], bv = Bq[row * p2 + jj]; Bq[(row - 1u) * p2 + jj] = c * a + sn * bv; Bq[row * p2 + jj] = c * bv - sn * a; }
                                    for (uint32_t ii = 0u; ii < m; ii++) { double a = Qm[ii * m + row - 1u], bv = Qm[ii * m + row]; Qm[ii * m + row - 1u] = c * a + sn * bv; Qm[ii * m + row] = c * bv - sn * a; }
                                }
                            }
                            for (uint32_t j = k; j < N; j++) {
                                double ns_v[4], nt_v[4];
                                for (uint32_t i = 0u; i < m; i++) { double sa = 0.0, ta = 0.0; for (uint32_t r = 0u; r < m; r++) { sa += Qm[r * m + i] * S[(k + r) * N + j]; ta += Qm[r * m + i] * T[(k + r) * N + j]; } ns_v[i] = sa; nt_v[i] = ta; }
                                for (uint32_t i = 0u; i < m; i++) { S[(k + i) * N + j] = ns_v[i]; T[(k + i) * N + j] = nt_v[i]; }
                            }
                            for (uint32_t j = 0u; j < ns; j++) {
                                double nc_v[4];
                                for (uint32_t i = 0u; i < m; i++) { double ca = 0.0; for (uint32_t r = 0u; r < m; r++) ca += Qm[r * m + i] * Cr[(k + r) * ns + j]; nc_v[i] = ca; }
                                for (uint32_t i = 0u; i < m; i++) Cr[(k + i) * ns + j] = nc_v[i];
                            }
                            for (uint32_t i = 0u; i < k + m; i++) {
                                double ns_v[4], nt_v[4];
                                for (uint32_t j = 0u; j < m; j++) { double sa = 0.0, ta = 0.0; for (uint32_t r = 0u; r < m; r++) { sa += S[i * N + k + r] * Zm[r * m + j]; ta += T[i * N + k + r] * Zm[r * m + j]; } ns_v[j] = sa; nt_v[j] = ta; }
                                for (uint32_t j = 0u; j < m; j++) { S[i * N + k + j] = ns_v[j]; T[i * N + k + j] = nt_v[j]; }
                            }
                            for (uint32_t i = 0u; i < N; i++) {
                                double nz_v[4];
                                for (uint32_t j = 0u; j < m; j++) { double za = 0.0; for (uint32_t r = 0u; r < m; r++) za += Z[i * N + k + r] * Zm[r * m + j]; nz_v[j] = za; }
                                for (uint32_t j = 0u; j < m; j++) Z[i * N + k + j] = nz_v[j];
                            }
                            for (uint32_t i = p2; i < m; i++) for (uint32_t j = 0u; j < p2; j++) { S[(k + i) * N + k + j] = 0.0; T[(k + i) * N + k + j] = 0.0; }
                            uint32_t retri_k[2] = {k, k + p2}, retri_p[2] = {p2, p1};
                            for (int rt = 0; rt < 2; rt++) {
                                if (retri_p[rt] == 2u) {
                                    uint32_t rk = retri_k[rt];
                                    double c, sn;
                                    evs_givens_d(S[(rk + 1u) * N + rk + 1u], S[(rk + 1u) * N + rk], &c, &sn); sn = -sn;
                                    for (uint32_t r = 0u; r <= rk + 1u; r++) {
                                        double a = S[r * N + rk], bv = S[r * N + rk + 1u]; S[r * N + rk] = c * a + sn * bv; S[r * N + rk + 1u] = c * bv - sn * a;
                                        a = T[r * N + rk]; bv = T[r * N + rk + 1u]; T[r * N + rk] = c * a + sn * bv; T[r * N + rk + 1u] = c * bv - sn * a;
                                    }
                                    for (uint32_t r = 0u; r < N; r++) {
                                        double a = Z[r * N + rk], bv = Z[r * N + rk + 1u]; Z[r * N + rk] = c * a + sn * bv; Z[r * N + rk + 1u] = c * bv - sn * a;
                                    }
                                    S[(rk + 1u) * N + rk] = 0.0;
                                }
                            }
                        }
                        bs[bl] = p2; bs[bl + 1u] = p1; bp[bl + 1u] = k + p2;
                        bst[bl] = 1u; bst[bl + 1u] = 0u; sw = 1;
                    }
                }
                if (!sw) break;
            }
            memset(Po, 0, n2 * sizeof(float));
            memset(Qo, 0, nns * sizeof(float));
            memset(Io, 0, (size_t)H * nns * sizeof(float));
            memset(Vo, 0, n2 * sizeof(float));
            if (nst != n1) {
                BK_all[b] = nst > n1 ? BM_ECON_DSGE_INDETERMINATE : BM_ECON_DSGE_EXPLOSIVE;
                continue;
            }
            double Z11[32 * 32], Z11i[32 * 32], W2[32 * 32], W3[32 * 32], ZW[32 * 32];
            for (uint32_t r = 0u; r < n1; r++) for (uint32_t c = 0u; c < n1; c++) { Z11[r * n1 + c] = Z[r * N + c]; Z11i[r * n1 + c] = (r == c) ? 1.0 : 0.0; }
            for (uint32_t k = 0u; k < n1; k++) {
                uint32_t piv = k; double mx = fabs(Z11[k * n1 + k]);
                for (uint32_t r = k + 1u; r < n1; r++) if (fabs(Z11[r * n1 + k]) > mx) { mx = fabs(Z11[r * n1 + k]); piv = r; }
                if (piv != k) for (uint32_t c = 0u; c < n1; c++) { double t = Z11[k * n1 + c]; Z11[k * n1 + c] = Z11[piv * n1 + c]; Z11[piv * n1 + c] = t; t = Z11i[k * n1 + c]; Z11i[k * n1 + c] = Z11i[piv * n1 + c]; Z11i[piv * n1 + c] = t; }
                double d = 1.0 / Z11[k * n1 + k];
                for (uint32_t c = 0u; c < n1; c++) { Z11[k * n1 + c] *= d; Z11i[k * n1 + c] *= d; }
                for (uint32_t r = 0u; r < n1; r++) { if (r == k) continue; double f = Z11[r * n1 + k]; for (uint32_t c = 0u; c < n1; c++) { Z11[r * n1 + c] -= f * Z11[k * n1 + c]; Z11i[r * n1 + c] -= f * Z11i[k * n1 + c]; } }
            }
            for (uint32_t col = 0u; col < n1; col++) for (int r = (int)n1 - 1; r >= 0; r--) { double sv = T[(uint32_t)r * N + col]; for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) sv -= S[(uint32_t)r * N + c] * W2[c * n1 + col]; W2[(uint32_t)r * n1 + col] = sv / S[(uint32_t)r * N + (uint32_t)r]; }
            for (uint32_t col = 0u; col < ns; col++) for (int r = (int)n1 - 1; r >= 0; r--) { double sv = Cr[(uint32_t)r * ns + col]; for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) sv -= S[(uint32_t)r * N + c] * W3[c * ns + col]; W3[(uint32_t)r * ns + col] = sv / S[(uint32_t)r * N + (uint32_t)r]; }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < n1; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += Z[i * N + k] * W2[k * n1 + j]; ZW[i * n1 + j] = acc; }
                for (uint32_t j = 0u; j < ns; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += Z[i * N + k] * W3[k * ns + j]; Qp[i * ns + j] = acc; Qo[i * ns + j] = (float)acc; }
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < n1; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += ZW[i * n1 + k] * Z11i[k * n1 + j]; P[i * N + j] = acc; Po[i * N + j] = (float)acc; }
            }
            BK_all[b] = BM_ECON_DSGE_DETERMINATE;
            if (H > 0u) {
                double R0[32 * 32], R1[32 * 32];
                memcpy(R0, Qp, nns * sizeof(double));
                for (uint32_t h = 0u; h < H; h++) {
                    double *cur = (h & 1u) ? R1 : R0, *nxt = (h & 1u) ? R0 : R1;
                    for (size_t idx = 0u; idx < nns; idx++) Io[h * nns + idx] = (float)cur[idx];
                    if (h + 1u < H) {
                        for (uint32_t i = 0u; i < N; i++) for (uint32_t j = 0u; j < ns; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += P[i * N + k] * cur[k * ns + j]; nxt[i * ns + j] = acc; }
                    }
                }
            }
            double X[32 * 32], Ak[32 * 32], T1[32 * 32], T2[32 * 32], Hm[32 * 32], HX[32 * 32];
            for (uint32_t i = 0u; i < n1; i++) for (uint32_t j = 0u; j < n1; j++) {
                Ak[i * n1 + j] = P[i * N + j];
                double qqt = 0.0; for (uint32_t ss = 0u; ss < ns; ss++) qqt += Qp[i * ns + ss] * Qp[j * ns + ss];
                X[i * n1 + j] = qqt;
            }
            for (int it = 0; it < 28; it++) {
                for (uint32_t i = 0u; i < n1; i++) for (uint32_t j = 0u; j < n1; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += Ak[i * n1 + k] * X[k * n1 + j]; T1[i * n1 + j] = acc; }
                double anm = 0.0;
                for (uint32_t i = 0u; i < n1; i++) for (uint32_t j = 0u; j < n1; j++) {
                    double inc = 0.0, a2 = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) { inc += T1[i * n1 + k] * Ak[j * n1 + k]; a2 += Ak[i * n1 + k] * Ak[k * n1 + j]; }
                    X[i * n1 + j] += inc; T2[i * n1 + j] = a2; if (fabs(a2) > anm) anm = fabs(a2);
                }
                memcpy(Ak, T2, (size_t)n1 * n1 * sizeof(double));
                if (anm < 1e-12) break;
            }
            for (uint32_t i = 0u; i < N; i++) for (uint32_t j = 0u; j < n1; j++) {
                if (i < n1) Hm[i * n1 + j] = (i == j) ? 1.0 : 0.0;
                else { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += Z[i * N + k] * Z11i[k * n1 + j]; Hm[i * n1 + j] = acc; }
            }
            for (uint32_t i = 0u; i < N; i++) for (uint32_t j = 0u; j < n1; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += Hm[i * n1 + k] * X[k * n1 + j]; HX[i * n1 + j] = acc; }
            for (uint32_t i = 0u; i < N; i++) for (uint32_t j = 0u; j < N; j++) { double acc = 0.0; for (uint32_t k = 0u; k < n1; k++) acc += HX[i * n1 + k] * Hm[j * n1 + k]; Vo[i * N + j] = (float)acc; }
        }
    });
    return BM_OK;
}

static bm_status base_mfg_cpu(BmEconVsState *st, int use_vdsp)
{
    uint32_t B = st->p_mfg.batch, na = st->p_mfg.n_a, nz = st->p_mfg.n_z;
    uint32_t max_hjb = st->p_mfg.max_hjb_iters, max_kfe = st->p_mfg.max_kfe_iters;
    float dt_h = st->p_mfg.dt_hjb, dt_k = st->p_mfg.dt_kfe;
    size_t nza = (size_t)nz * na, nz2 = (size_t)nz * nz;
    const float *ag = st->b_in0, *zg = st->b_in1, *lam_in = st->b_in2,
                *ep = st->b_in3;
    float *vo = st->b_out0, *co = st->b_out1, *go = st->b_out2;
    float *w0 = st->w0;
    size_t sf = st->thr_stride_f;

    // Exact zero-row-sum projected generator
    float lam[16 * 16];
    for (uint32_t r = 0u; r < nz; r++) {
        double off = 0.0;
        for (uint32_t c = 0u; c < nz; c++) {
            if (c != r) { lam[r * nz + c] = lam_in[r * nz + c]; off += lam_in[r * nz + c]; }
        }
        lam[r * nz + r] = (float)(-off);
    }
    const float *lam_p = lam;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *da_f = buf, *da_b = da_f + na;
        float *la = da_b + na, *ua = la + nza;
        float *rhs = ua + nza;
        size_t off_d = (2u * (size_t)na + 3u * nza + 1u) & ~(size_t)1u;
        double *Vd = (double *)(buf + off_d);
        double *Gd = Vd + nza;
        double *cp = Gd + nza;
        double *bp = cp + (size_t)na * nz2;
        double *invD_all = bp + nza;
        for (uint32_t i = 0u; i < na; i++) {
            da_f[i] = (i + 1u < na) ? (ag[i + 1u] - ag[i]) : (ag[na - 1u] - ag[na - 2u]);
            da_b[i] = (i > 0u) ? (ag[i] - ag[i - 1u]) : (ag[1] - ag[0]);
        }
        double inv_dt_h = 1.0 / (double)dt_h;
        double inv_nza = 1.0 / (double)nza;

        for (uint32_t b = s; b < e; b++) {
            double rho = (double)ep[b * 4u], gamma = (double)ep[b * 4u + 1u],
                   r_rate = (double)ep[b * 4u + 2u], w_rate = (double)ep[b * 4u + 3u];
            double inv_g = 1.0 / gamma;
            float *V = vo + (size_t)b * nza;
            float *C = co + (size_t)b * nza;
            float *G = go + (size_t)b * nza;
            for (uint32_t iz = 0u; iz < nz; iz++) {
                double y = w_rate * (double)zg[iz];
                for (uint32_t i = 0u; i < na; i++) {
                    double c0 = r_rate * (double)ag[i] + y;
                    Vd[iz * na + i] = (1.0 - 1.0 / c0) / rho;
                }
            }
            for (uint32_t it = 0u; it < max_hjb; it++) {
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    double y = w_rate * (double)zg[iz];
                    const double *vr = Vd + (size_t)iz * na;
                    for (uint32_t i = 0u; i < na; i++) {
                        double inc = r_rate * (double)ag[i] + y;
                        double mu0 = 1.0 / (inc * inc);
                        double dv_f = (i + 1u < na) ? (vr[i + 1u] - vr[i]) / (double)da_f[i] : mu0;
                        double dv_b = (i > 0u) ? (vr[i] - vr[i - 1u]) / (double)da_b[i] : mu0;
                        if (dv_f < 1e-12) dv_f = 1e-12;
                        if (dv_b < 1e-12) dv_b = 1e-12;
                        double cf = 1.0 / sqrt(dv_f);
                        double cb = 1.0 / sqrt(dv_b);
                        double sf_v = (i + 1u < na) ? (inc - cf) : 0.0;
                        double sb_v = (i > 0u) ? (inc - cb) : 0.0;
                        int uf = (sf_v > 0.0), ub = (sb_v < 0.0);
                        if (uf && ub) {
                            double hf = (1.0 - 1.0 / cf) + sf_v * dv_f;
                            double hb = (1.0 - 1.0 / cb) + sb_v * dv_b;
                            if (hf >= hb) ub = 0; else uf = 0;
                        }
                        double c_up = uf ? cf : (ub ? cb : inc);
                        ua[iz * na + i] = uf ? (float)(sf_v / (double)da_f[i]) : 0.0f;
                        la[iz * na + i] = ub ? (float)(-sb_v / (double)da_b[i]) : 0.0f;
                        rhs[iz * na + i] = (float)((1.0 - 1.0 / c_up) + inv_dt_h * vr[i]);
                    }
                }
                double D[256], invD[256];
                for (uint32_t i = 0u; i < na; i++) {
                    for (uint32_t r = 0u; r < nz; r++) {
                        for (uint32_t c = 0u; c < nz; c++) {
                            double v = -(double)lam_p[r * nz + c];
                            if (r == c) v += inv_dt_h + rho + (double)la[r * na + i] + (double)ua[r * na + i];
                            if (i > 0u) v += (double)la[r * na + i] * cp[(i - 1u) * nz2 + r * nz + c];
                            D[r * nz + c] = v;
                            invD[r * nz + c] = (r == c) ? 1.0 : 0.0;
                        }
                    }
                    for (uint32_t k = 0u; k < nz; k++) {
                        double d = 1.0 / D[k * nz + k];
                        for (uint32_t c = 0u; c < nz; c++) { D[k * nz + c] *= d; invD[k * nz + c] *= d; }
                        for (uint32_t r = 0u; r < nz; r++) {
                            if (r == k) continue;
                            double f = D[r * nz + k];
                            for (uint32_t c = 0u; c < nz; c++) { D[r * nz + c] -= f * D[k * nz + c]; invD[r * nz + c] -= f * invD[k * nz + c]; }
                        }
                    }
                    double rv[16];
                    for (uint32_t r = 0u; r < nz; r++) {
                        double v = (double)rhs[r * na + i];
                        if (i > 0u) v += (double)la[r * na + i] * bp[(i - 1u) * nz + r];
                        rv[r] = v;
                    }
                    for (uint32_t r = 0u; r < nz; r++) {
                        double bs = 0.0;
                        for (uint32_t c = 0u; c < nz; c++) {
                            bs += invD[r * nz + c] * rv[c];
                            if (i + 1u < na) cp[i * nz2 + r * nz + c] = -invD[r * nz + c] * (double)ua[c * na + i];
                        }
                        bp[i * nz + r] = bs;
                    }
                }
                for (uint32_t r = 0u; r < nz; r++) Vd[r * na + na - 1u] = bp[(na - 1u) * nz + r];
                for (int i = (int)na - 2; i >= 0; i--) {
                    for (uint32_t r = 0u; r < nz; r++) {
                        double acc = bp[(uint32_t)i * nz + r];
                        for (uint32_t c = 0u; c < nz; c++) acc -= cp[(uint32_t)i * nz2 + r * nz + c] * Vd[c * na + (uint32_t)i + 1u];
                        Vd[r * na + (uint32_t)i] = acc;
                    }
                }
            }
            // Rebuild final upwind generator (la, ua, C) at converged Vd and write V
            for (uint32_t iz = 0u; iz < nz; iz++) {
                double y = w_rate * (double)zg[iz];
                const double *vr = Vd + (size_t)iz * na;
                for (uint32_t i = 0u; i < na; i++) {
                    double inc = r_rate * (double)ag[i] + y;
                    double mu0 = 1.0 / (inc * inc);
                    double dv_f = (i + 1u < na) ? (vr[i + 1u] - vr[i]) / (double)da_f[i] : mu0;
                    double dv_b = (i > 0u) ? (vr[i] - vr[i - 1u]) / (double)da_b[i] : mu0;
                    if (dv_f < 1e-12) dv_f = 1e-12;
                    if (dv_b < 1e-12) dv_b = 1e-12;
                    double cf = 1.0 / sqrt(dv_f);
                    double cb = 1.0 / sqrt(dv_b);
                    double sf_v = (i + 1u < na) ? (inc - cf) : 0.0;
                    double sb_v = (i > 0u) ? (inc - cb) : 0.0;
                    int uf = (sf_v > 0.0), ub = (sb_v < 0.0);
                    if (uf && ub) {
                        double hf = (1.0 - 1.0 / cf) + sf_v * dv_f;
                        double hb = (1.0 - 1.0 / cb) + sb_v * dv_b;
                        if (hf >= hb) ub = 0; else uf = 0;
                    }
                    double c_up = uf ? cf : (ub ? cb : inc);
                    V[iz * na + i] = (float)vr[i];
                    C[iz * na + i] = (float)c_up;
                    ua[iz * na + i] = uf ? (float)(sf_v / (double)da_f[i]) : 0.0f;
                    la[iz * na + i] = ub ? (float)(-sb_v / (double)da_b[i]) : 0.0f;
                }
            }
            (void)inv_g;
            // Adjoint KFE: pre-factor (I - dt_k A^T) ONCE in double block-Thomas, solve in double Gd!
            for (uint32_t i = 0u; i < na; i++) {
                double D[256];
                double *invD = invD_all + (size_t)i * nz2;
                for (uint32_t r = 0u; r < nz; r++) {
                    for (uint32_t c = 0u; c < nz; c++) {
                        double v = -(double)dt_k * (double)lam_p[c * nz + r];
                        if (r == c) v += 1.0 + (double)dt_k * ((double)la[r * na + i] + (double)ua[r * na + i]);
                        if (i > 0u) v += (double)dt_k * (double)ua[r * na + i - 1u] * cp[(i - 1u) * nz2 + r * nz + c];
                        D[r * nz + c] = v; invD[r * nz + c] = (r == c) ? 1.0 : 0.0;
                    }
                }
                for (uint32_t k = 0u; k < nz; k++) {
                    double d = 1.0 / D[k * nz + k];
                    for (uint32_t c = 0u; c < nz; c++) { D[k * nz + c] *= d; invD[k * nz + c] *= d; }
                    for (uint32_t r = 0u; r < nz; r++) {
                        if (r == k) continue;
                        double f = D[r * nz + k];
                        for (uint32_t c = 0u; c < nz; c++) { D[r * nz + c] -= f * D[k * nz + c]; invD[r * nz + c] -= f * invD[k * nz + c]; }
                    }
                }
                if (i + 1u < na) {
                    for (uint32_t r = 0u; r < nz; r++) {
                        for (uint32_t c = 0u; c < nz; c++) {
                            cp[i * nz2 + r * nz + c] = -(double)dt_k * invD[r * nz + c] * (double)la[c * na + i + 1u];
                        }
                    }
                }
            }
            for (size_t idx = 0u; idx < nza; idx++) Gd[idx] = inv_nza;
            for (uint32_t it = 0u; it < max_kfe; it++) {
                for (uint32_t i = 0u; i < na; i++) {
                    const double *invD = invD_all + (size_t)i * nz2;
                    double rv[16];
                    for (uint32_t r = 0u; r < nz; r++) {
                        double v = Gd[r * na + i];
                        if (i > 0u) v += (double)dt_k * (double)ua[r * na + i - 1u] * bp[(i - 1u) * nz + r];
                        rv[r] = v;
                    }
                    for (uint32_t r = 0u; r < nz; r++) {
                        double bs = 0.0;
                        for (uint32_t c = 0u; c < nz; c++) bs += invD[r * nz + c] * rv[c];
                        bp[i * nz + r] = bs;
                    }
                }
                for (uint32_t r = 0u; r < nz; r++) Gd[r * na + na - 1u] = bp[(na - 1u) * nz + r] > 0.0 ? bp[(na - 1u) * nz + r] : 0.0;
                for (int i = (int)na - 2; i >= 0; i--) {
                    for (uint32_t r = 0u; r < nz; r++) {
                        double acc = bp[(uint32_t)i * nz + r];
                        for (uint32_t c = 0u; c < nz; c++) acc -= cp[(uint32_t)i * nz2 + r * nz + c] * Gd[c * na + (uint32_t)i + 1u];
                        Gd[r * na + (uint32_t)i] = acc > 0.0 ? acc : 0.0;
                    }
                }
                double sm = 0.0;
                if (use_vdsp) vDSP_sveD(Gd, 1, &sm, nza);
                else for (size_t idx = 0u; idx < nza; idx++) sm += Gd[idx];
                if (sm > 0.0) {
                    double inv_s = 1.0 / sm;
                    if (use_vdsp) vDSP_vsmulD(Gd, 1, &inv_s, Gd, 1, nza);
                    else for (size_t idx = 0u; idx < nza; idx++) Gd[idx] *= inv_s;
                }
            }
            for (size_t idx = 0u; idx < nza; idx++) G[idx] = (float)Gd[idx];
        }
    });
    return BM_OK;
}

static bm_status base_walras_cpu(BmEconVsState *st, int use_lapack)
{
    uint32_t B = st->p_wal.batch, N = st->p_wal.n_goods,
             H = st->p_wal.n_households, max_it = st->p_wal.max_iters;
    float tol = st->p_wal.tol;
    uint32_t m = N - 1u;
    size_t hn = (size_t)H * N, m2 = (size_t)m * m;
    const float *al_all = st->b_in0, *en_all = st->b_in1, *sg_all = st->b_in2;
    float *po_all = st->b_out0, *zo_all = st->b_out1;
    float *w0 = st->w0;
    size_t sf = st->thr_stride_f;

    dispatch_apply(EVS_PARTS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t tid) {
        uint32_t s = (uint32_t)(((uint64_t)B * tid) / EVS_PARTS);
        uint32_t e = (uint32_t)(((uint64_t)B * (tid + 1u)) / EVS_PARTS);
        if (s >= e) return;
        float *buf = w0 + tid * sf;
        float *J = buf, *q = J + m2, *pv = q + N, *Ev = pv + N, *Gv = Ev + N,
              *Zv = Gv + N, *dq = Zv + N, *sh = dq + N, *pe = sh + N,
              *qt = pe + N, *pt = qt + N, *Gt = pt + N;
        __LAPACK_int ipiv[128];
        __LAPACK_int lm = (__LAPACK_int)m, nrhs = 1;

        for (uint32_t b = s; b < e; b++) {
            const float *al = al_all + (size_t)b * hn;
            const float *en = en_all + (size_t)b * hn;
            const float *sg = sg_all + (size_t)b * H;
            float *po = po_all + (size_t)b * N;
            float *zo = zo_all + (size_t)b * N;
            double Evd[128], Gvd[128];
            for (uint32_t j = 0u; j < N; j++) Evd[j] = 0.0;
            for (uint32_t h = 0u; h < H; h++) {
                for (uint32_t j = 0u; j < N; j++) Evd[j] += (double)en[h * N + j];
            }
            for (uint32_t j = 0u; j < N; j++) Ev[j] = (float)Evd[j];
            memset(q, 0, N * sizeof(float));

            for (uint32_t it = 0u; it < max_it; it++) {
                float qm = q[0];
                for (uint32_t j = 1u; j < N; j++) if (q[j] > qm) qm = q[j];
                float ps = 0.0f;
                for (uint32_t j = 0u; j < N; j++) { pv[j] = expf(q[j] - qm); ps += pv[j]; }
                for (uint32_t j = 0u; j < N; j++) { pv[j] /= ps; Gvd[j] = -(double)pv[j] * Evd[j]; }
                memset(J, 0, m2 * sizeof(float));
                for (uint32_t j = 0u; j < m; j++) {
                    J[j * m + j] = -pv[j] * Ev[j];
                }
                for (uint32_t h = 0u; h < H; h++) {
                    const float *ah = al + (size_t)h * N, *eh = en + (size_t)h * N;
                    float sig = sg[h], oms = 1.0f - sig;
                    double mh_d = 0.0;
                    for (uint32_t j = 0u; j < N; j++) { pe[j] = pv[j] * eh[j]; mh_d += (double)pe[j]; }
                    float mh = (float)mh_d;
                    if (fabsf(oms) < 1e-5f) {
                        double as = 0.0; for (uint32_t j = 0u; j < N; j++) as += (double)ah[j];
                        for (uint32_t j = 0u; j < N; j++) sh[j] = (float)((double)ah[j] / as);
                    } else {
                        float lmx = -INFINITY;
                        for (uint32_t j = 0u; j < N; j++) { float lt = logf(ah[j]) + oms * q[j]; sh[j] = lt; if (lt > lmx) lmx = lt; }
                        double ws = 0.0;
                        for (uint32_t j = 0u; j < N; j++) { sh[j] = expf(sh[j] - lmx); ws += (double)sh[j]; }
                        for (uint32_t j = 0u; j < N; j++) sh[j] = (float)((double)sh[j] / ws);
                    }
                    for (uint32_t j = 0u; j < N; j++) Gvd[j] += (double)sh[j] * mh_d;
                    float com = oms * mh;
                    if (use_lapack) {
                        // Fortran col-major J[k * m + j] = dG_j / dq_k
                        for (uint32_t k = 0u; k < m; k++) {
                            float pek = pe[k], sk = sh[k];
                            float *Jc = J + (size_t)k * m;
                            for (uint32_t j = 0u; j < m; j++) {
                                Jc[j] += sh[j] * (pek - com * sk);
                            }
                            Jc[k] += com * sh[k];
                        }
                    } else {
                        for (uint32_t j = 0u; j < m; j++) {
                            float sj = sh[j], sjc = com * sj;
                            float *Jr = J + (size_t)j * m;
                            Jr[j] += sjc;
                            for (uint32_t k = 0u; k < m; k++) Jr[k] += sj * pe[k] - sjc * sh[k];
                        }
                    }
                }
                float zi = 0.0f, g2 = 0.0f;
                for (uint32_t j = 0u; j < N; j++) {
                    Gv[j] = (float)Gvd[j];
                    Zv[j] = Gv[j] / pv[j];
                    if (fabsf(Zv[j]) > zi) zi = fabsf(Zv[j]);
                    g2 += Gv[j] * Gv[j];
                }
                if (zi <= tol) break;
                for (uint32_t j = 0u; j < m; j++) dq[j] = -Gv[j];
                int ok = 1;
                if (use_lapack) {
                    __LAPACK_int info = 0;
                    sgesv_(&lm, &nrhs, J, &lm, ipiv, dq, &lm, &info);
                    if (info != 0) ok = 0;
                } else {
                    for (uint32_t k = 0u; k < m; k++) {
                        uint32_t piv = k; float mx = fabsf(J[k * m + k]);
                        for (uint32_t r = k + 1u; r < m; r++) {
                            if (fabsf(J[r * m + k]) > mx) { mx = fabsf(J[r * m + k]); piv = r; }
                        }
                        if (!(mx > 1e-13f)) { ok = 0; break; }
                        if (piv != k) {
                            for (uint32_t c = k; c < m; c++) { float t = J[k * m + c]; J[k * m + c] = J[piv * m + c]; J[piv * m + c] = t; }
                            float tr = dq[k]; dq[k] = dq[piv]; dq[piv] = tr;
                        }
                        float invp = 1.0f / J[k * m + k];
                        for (uint32_t r = k + 1u; r < m; r++) {
                            float f = J[r * m + k] * invp;
                            for (uint32_t c = k + 1u; c < m; c++) J[r * m + c] -= f * J[k * m + c];
                            dq[r] -= f * dq[k];
                        }
                    }
                    if (ok) {
                        for (int k = (int)m - 1; k >= 0; k--) {
                            float sc = dq[k];
                            for (uint32_t c = (uint32_t)k + 1u; c < m; c++) sc -= J[(uint32_t)k * m + c] * dq[c];
                            dq[k] = sc / J[(uint32_t)k * m + (uint32_t)k];
                        }
                    }
                }
                int acc = 0;
                if (ok) {
                    float dm = 0.0f;
                    for (uint32_t j = 0u; j < m; j++) if (fabsf(dq[j]) > dm) dm = fabsf(dq[j]);
                    if (dm > 2.5f) { float sc = 2.5f / dm; for (uint32_t j = 0u; j < m; j++) dq[j] *= sc; }
                    float step = 1.0f;
                    for (int ls = 0; ls < 12; ls++) {
                        for (uint32_t j = 0u; j < m; j++) qt[j] = q[j] + step * dq[j];
                        qt[m] = 0.0f;
                        float qmt = qt[0]; for (uint32_t j = 1u; j < N; j++) if (qt[j] > qmt) qmt = qt[j];
                        float pst = 0.0f; for (uint32_t j = 0u; j < N; j++) { pt[j] = expf(qt[j] - qmt); pst += pt[j]; }
                        for (uint32_t j = 0u; j < N; j++) { pt[j] /= pst; Gt[j] = -pt[j] * Ev[j]; }
                        for (uint32_t h = 0u; h < H; h++) {
                            const float *ah = al + (size_t)h * N, *eh = en + (size_t)h * N;
                            float sig = sg[h], oms = 1.0f - sig, mh = 0.0f;
                            for (uint32_t j = 0u; j < N; j++) mh += pt[j] * eh[j];
                            if (fabsf(oms) < 1e-5f) {
                                float as = 0.0f; for (uint32_t j = 0u; j < N; j++) as += ah[j];
                                for (uint32_t j = 0u; j < N; j++) Gt[j] += (ah[j] / as) * mh;
                            } else {
                                float lmx = -INFINITY;
                                for (uint32_t j = 0u; j < N; j++) { float lt = logf(ah[j]) + oms * qt[j]; sh[j] = lt; if (lt > lmx) lmx = lt; }
                                float ws = 0.0f;
                                for (uint32_t j = 0u; j < N; j++) { sh[j] = expf(sh[j] - lmx); ws += sh[j]; }
                                for (uint32_t j = 0u; j < N; j++) Gt[j] += (sh[j] / ws) * mh;
                            }
                        }
                        float g2t = 0.0f; for (uint32_t j = 0u; j < N; j++) g2t += Gt[j] * Gt[j];
                        if (isfinite(g2t) && g2t < g2 * (1.0f - 1e-4f * step)) {
                            memcpy(q, qt, N * sizeof(float)); acc = 1; break;
                        }
                        step *= 0.5f;
                    }
                }
                if (!acc) {
                    for (uint32_t j = 0u; j < m; j++) {
                        float dz = Zv[j] / Ev[j] - Zv[m] / Ev[m];
                        if (dz > 1.0f) dz = 1.0f; if (dz < -1.0f) dz = -1.0f;
                        q[j] += 0.25f * dz;
                    }
                }
            }
            float qm = q[0]; for (uint32_t j = 1u; j < N; j++) if (q[j] > qm) qm = q[j];
            float ps = 0.0f; for (uint32_t j = 0u; j < N; j++) { pv[j] = expf(q[j] - qm); ps += pv[j]; }
            for (uint32_t j = 0u; j < N; j++) { pv[j] /= ps; Gvd[j] = -(double)pv[j] * Evd[j]; }
            for (uint32_t h = 0u; h < H; h++) {
                const float *ah = al + (size_t)h * N, *eh = en + (size_t)h * N;
                float sig = sg[h], oms = 1.0f - sig;
                double mh_d = 0.0;
                for (uint32_t j = 0u; j < N; j++) mh_d += (double)pv[j] * (double)eh[j];
                if (fabsf(oms) < 1e-5f) {
                    double as = 0.0; for (uint32_t j = 0u; j < N; j++) as += (double)ah[j];
                    for (uint32_t j = 0u; j < N; j++) Gvd[j] += ((double)ah[j] / as) * mh_d;
                } else {
                    float lmx = -INFINITY;
                    for (uint32_t j = 0u; j < N; j++) { float lt = logf(ah[j]) + oms * q[j]; sh[j] = lt; if (lt > lmx) lmx = lt; }
                    double ws = 0.0;
                    for (uint32_t j = 0u; j < N; j++) { sh[j] = expf(sh[j] - lmx); ws += (double)sh[j]; }
                    for (uint32_t j = 0u; j < N; j++) Gvd[j] += ((double)sh[j] / ws) * mh_d;
                }
            }
            for (uint32_t j = 0u; j < N; j++) { po[j] = pv[j]; zo[j] = (float)(Gvd[j] / (double)pv[j]); }
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Compiled Baselines (VFI, EGM, MFG HJB + KFE)
// ---------------------------------------------------------------------------

// 1. MPSGraph Batched Stochastic VFI + Howard (per-shock [B, Nk, Nk] Bellman
//    keeping peak memory <= 268 MiB even at 256x512x7!)
static void build_vfi_mpsgraphs(BmEconVsState *st)
{
    uint32_t B = st->p_vfi.batch, nk = st->p_vfi.n_k, nz = st->p_vfi.n_z;
    uint32_t how = st->p_vfi.howard_steps;
    NSArray<NSNumber *> *shV = @[@(B), @(nz), @(nk)];
    NSArray<NSNumber *> *shPi = @[@(1), @(nz), @(nz)];
    NSArray<NSNumber *> *shK = @[@(1), @(1), @(nk)];
    NSArray<NSNumber *> *shW = @[@(B), @(nz), @(nk)];
    NSArray<NSNumber *> *shB = @[@(B), @(1), @(1)];

    MPSGraphTensorData *tdPi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shPi dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdK  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shK  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdW  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shW  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdBt = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:shB  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdV0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0  shape:shV  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdV1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1  shape:shV  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdPK = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:shV dataType:MPSDataTypeFloat32];

    // Pre-step: zero V0
    MPSGraph *gPre = [MPSGraph new];
    MPSGraphTensor *tZero = [gPre constantWithScalar:0.0 shape:shV dataType:MPSDataTypeFloat32];

    // One Bellman + Howard step for gamma = 2 (u(c) = 1 - 1/c)
    MPSGraph *gStep = [MPSGraph new];
    MPSGraphTensor *pV  = [gStep placeholderWithShape:shV  dataType:MPSDataTypeFloat32 name:@"V"];
    MPSGraphTensor *pPi = [gStep placeholderWithShape:shPi dataType:MPSDataTypeFloat32 name:@"Pi"];
    MPSGraphTensor *pK  = [gStep placeholderWithShape:shK  dataType:MPSDataTypeFloat32 name:@"K"];
    MPSGraphTensor *pW  = [gStep placeholderWithShape:shW  dataType:MPSDataTypeFloat32 name:@"W"];
    MPSGraphTensor *pBt = [gStep placeholderWithShape:shB  dataType:MPSDataTypeFloat32 name:@"Bt"];

    MPSGraphTensor *tEV = [gStep multiplicationWithPrimaryTensor:[gStep matrixMultiplicationWithPrimaryTensor:pPi secondaryTensor:pV name:nil]
                                                 secondaryTensor:pBt name:nil];
    MPSGraphTensor *tCmin = [gStep constantWithScalar:1e-6 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tNegInf = [gStep constantWithScalar:-1e30 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tOne = [gStep constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tK2 = [gStep reshapeTensor:pK withShape:@[@(1), @(1), @(nk)] name:nil];

    NSMutableArray<MPSGraphTensor *> *v_slices = [NSMutableArray arrayWithCapacity:nz];
    NSMutableArray<MPSGraphTensor *> *u_slices = [NSMutableArray arrayWithCapacity:nz];
    NSMutableArray<MPSGraphTensor *> *p_slices = [NSMutableArray arrayWithCapacity:nz];
    for (uint32_t iz = 0u; iz < nz; iz++) {
        MPSGraphTensor *wz = [gStep sliceTensor:pW dimension:1 start:(NSInteger)iz length:1 name:nil];
        wz = [gStep reshapeTensor:wz withShape:@[@(B), @(nk), @(1)] name:nil];
        MPSGraphTensor *evz = [gStep sliceTensor:tEV dimension:1 start:(NSInteger)iz length:1 name:nil];
        evz = [gStep reshapeTensor:evz withShape:@[@(B), @(1), @(nk)] name:nil];
        MPSGraphTensor *c = [gStep subtractionWithPrimaryTensor:wz secondaryTensor:tK2 name:nil];
        MPSGraphTensor *ok = [gStep greaterThanWithPrimaryTensor:c secondaryTensor:tCmin name:nil];
        MPSGraphTensor *cs = [gStep maximumWithPrimaryTensor:c secondaryTensor:tCmin name:nil];
        MPSGraphTensor *u = [gStep subtractionWithPrimaryTensor:tOne secondaryTensor:[gStep reciprocalWithTensor:cs name:nil] name:nil];
        MPSGraphTensor *val = [gStep selectWithPredicateTensor:ok
                                           truePredicateTensor:[gStep additionWithPrimaryTensor:u secondaryTensor:evz name:nil]
                                          falsePredicateTensor:tNegInf name:nil];
        MPSGraphTensor *vmax = [gStep reductionMaximumWithTensor:val axis:2 name:nil];
        MPSGraphTensor *pidx = [gStep reductionArgMaximumWithTensor:val axis:2 name:nil];
        MPSGraphTensor *pk = [gStep gatherAlongAxis:2 withUpdatesTensor:[gStep broadcastTensor:tK2 toShape:@[@(B), @(nk), @(nk)] name:nil] indicesTensor:pidx name:nil];
        MPSGraphTensor *cp = [gStep maximumWithPrimaryTensor:[gStep subtractionWithPrimaryTensor:wz secondaryTensor:pk name:nil] secondaryTensor:tCmin name:nil];
        MPSGraphTensor *up = [gStep subtractionWithPrimaryTensor:tOne secondaryTensor:[gStep reciprocalWithTensor:cp name:nil] name:nil];
        [v_slices addObject:[gStep reshapeTensor:vmax withShape:@[@(B), @(1), @(nk)] name:nil]];
        [u_slices addObject:[gStep reshapeTensor:up   withShape:@[@(B), @(1), @(nk)] name:nil]];
        [p_slices addObject:[gStep reshapeTensor:pidx withShape:@[@(B), @(1), @(nk)] name:nil]];
    }
    MPSGraphTensor *tVcur = [gStep concatTensors:v_slices dimension:1 name:nil];
    MPSGraphTensor *tUpol = [gStep concatTensors:u_slices dimension:1 name:nil];
    MPSGraphTensor *tPidx = [gStep concatTensors:p_slices dimension:1 name:nil];
    for (uint32_t h = 0u; h < how; h++) {
        MPSGraphTensor *evh = [gStep multiplicationWithPrimaryTensor:[gStep matrixMultiplicationWithPrimaryTensor:pPi secondaryTensor:tVcur name:nil]
                                                     secondaryTensor:pBt name:nil];
        MPSGraphTensor *evg = [gStep gatherAlongAxis:2 withUpdatesTensor:evh indicesTensor:tPidx name:nil];
        tVcur = [gStep additionWithPrimaryTensor:tUpol secondaryTensor:evg name:nil];
    }
    MPSGraphTensor *tKfull = [gStep broadcastTensor:pK toShape:shV name:nil];
    MPSGraphTensor *tPKout = [gStep gatherAlongAxis:2 withUpdatesTensor:tKfull indicesTensor:tPidx name:nil];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
    };
    const int use_ex[4] = {1, 1, 0, 0};
    for (int v = 0; v < 4; v++) {
        BmEconMgProg *prog = [BmEconMgProg new];
        prog.nOuter = st->p_vfi.max_iters;
        prog.pre = evs_compile_step(gPre, @{}, @{tZero: tdV0}, opts[v], use_ex[v]);
        prog.step0 = evs_compile_step(
            gStep, @{pV: tdV0, pPi: tdPi, pK: tdK, pW: tdW, pBt: tdBt},
            @{tVcur: tdV1, tPKout: tdPK}, opts[v], use_ex[v]);
        prog.step1 = evs_clone_step(
            prog.step0, @{pV: tdV1, pPi: tdPi, pK: tdK, pW: tdW, pBt: tdBt},
            @{tVcur: tdV0, tPKout: tdPK});
        st->mg_prog[v] = (prog.pre && prog.step0 && prog.step1) ? prog : nil;
    }
}

// 2. MPSGraph Batched Carroll EGM with O(B*Nz*Na*log(Na)) Vectorized Binary Search
static void build_egm_mpsgraphs(BmEconVsState *st)
{
    uint32_t B = st->p_egm.batch, na = st->p_egm.n_a, nz = st->p_egm.n_z;
    NSArray<NSNumber *> *shC = @[@(B), @(nz), @(na)];
    NSArray<NSNumber *> *shPi = @[@(1), @(nz), @(nz)];
    NSArray<NSNumber *> *shA = @[@(1), @(1), @(na)];
    NSArray<NSNumber *> *shY = @[@(B), @(nz), @(1)];
    NSArray<NSNumber *> *shB = @[@(B), @(1), @(1)];

    MPSGraphTensorData *tdPi = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shPi dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdA  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shA  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdY  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shY  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdBR = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:shB  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdR  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in4 shape:shB  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdCinit = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in5 shape:shC dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdC0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0  shape:shC  dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdC1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1  shape:shC  dataType:MPSDataTypeFloat32];

    MPSGraph *gPre = [MPSGraph new];
    MPSGraphTensor *pCi = [gPre placeholderWithShape:shC dataType:MPSDataTypeFloat32 name:@"Ci"];
    MPSGraphTensor *tCp = [gPre identityWithTensor:pCi name:nil];

    // Step graph for gamma = 2 (mu = c^-2, inv_mu = emu^-0.5)
    MPSGraph *gStep = [MPSGraph new];
    MPSGraphTensor *pC  = [gStep placeholderWithShape:shC  dataType:MPSDataTypeFloat32 name:@"C"];
    MPSGraphTensor *pPi = [gStep placeholderWithShape:shPi dataType:MPSDataTypeFloat32 name:@"Pi"];
    MPSGraphTensor *pA  = [gStep placeholderWithShape:shA  dataType:MPSDataTypeFloat32 name:@"A"];
    MPSGraphTensor *pY  = [gStep placeholderWithShape:shY  dataType:MPSDataTypeFloat32 name:@"Y"];
    MPSGraphTensor *pBR = [gStep placeholderWithShape:shB  dataType:MPSDataTypeFloat32 name:@"BR"];
    MPSGraphTensor *pR  = [gStep placeholderWithShape:shB  dataType:MPSDataTypeFloat32 name:@"R"];

    MPSGraphTensor *tMu = [gStep reciprocalWithTensor:[gStep squareWithTensor:pC name:nil] name:nil];
    MPSGraphTensor *tEmu = [gStep multiplicationWithPrimaryTensor:[gStep matrixMultiplicationWithPrimaryTensor:pPi secondaryTensor:tMu name:nil]
                                                  secondaryTensor:pBR name:nil];
    MPSGraphTensor *tCe = [gStep reciprocalSquareRootWithTensor:tEmu name:nil];
    MPSGraphTensor *tAe = [gStep divisionWithPrimaryTensor:
        [gStep subtractionWithPrimaryTensor:[gStep additionWithPrimaryTensor:tCe secondaryTensor:pA name:nil]
                            secondaryTensor:pY name:nil]
                                           secondaryTensor:pR name:nil];

    // Vectorized binary search on last axis (steps = ceil(log2(na - 1)))
    uint32_t bs_steps = 1u;
    while ((1u << bs_steps) < (na > 2u ? na - 1u : 2u)) bs_steps++;
    MPSGraphTensor *tLo = [gStep constantWithScalar:0.0 shape:shC dataType:MPSDataTypeInt32];
    MPSGraphTensor *tHi = [gStep constantWithScalar:(double)(na - 2u) shape:shC dataType:MPSDataTypeInt32];
    MPSGraphTensor *tI1 = [gStep constantWithScalar:1.0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *tI2 = [gStep constantWithScalar:2.0 dataType:MPSDataTypeInt32];
    MPSGraphTensor *tAb = [gStep broadcastTensor:pA toShape:shC name:nil];
    for (uint32_t s = 0u; s < bs_steps; s++) {
        MPSGraphTensor *tMd = [gStep divisionWithPrimaryTensor:
            [gStep additionWithPrimaryTensor:[gStep additionWithPrimaryTensor:tLo secondaryTensor:tHi name:nil]
                             secondaryTensor:tI1 name:nil]
                                               secondaryTensor:tI2 name:nil];
        MPSGraphTensor *tAm = [gStep gatherAlongAxis:2 withUpdatesTensor:tAe indicesTensor:tMd name:nil];
        MPSGraphTensor *tLe = [gStep lessThanOrEqualToWithPrimaryTensor:tAm secondaryTensor:tAb name:nil];
        tLo = [gStep selectWithPredicateTensor:tLe truePredicateTensor:tMd falsePredicateTensor:tLo name:nil];
        tHi = [gStep selectWithPredicateTensor:tLe truePredicateTensor:tHi
                          falsePredicateTensor:[gStep subtractionWithPrimaryTensor:tMd secondaryTensor:tI1 name:nil] name:nil];
    }
    MPSGraphTensor *tLo1 = [gStep additionWithPrimaryTensor:tLo secondaryTensor:tI1 name:nil];
    MPSGraphTensor *tA0 = [gStep gatherAlongAxis:2 withUpdatesTensor:tAe indicesTensor:tLo name:nil];
    MPSGraphTensor *tA1 = [gStep gatherAlongAxis:2 withUpdatesTensor:tAe indicesTensor:tLo1 name:nil];
    MPSGraphTensor *tC0g = [gStep gatherAlongAxis:2 withUpdatesTensor:tCe indicesTensor:tLo name:nil];
    MPSGraphTensor *tC1g = [gStep gatherAlongAxis:2 withUpdatesTensor:tCe indicesTensor:tLo1 name:nil];
    MPSGraphTensor *tEps = [gStep constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tDen = [gStep maximumWithPrimaryTensor:[gStep subtractionWithPrimaryTensor:tA1 secondaryTensor:tA0 name:nil] secondaryTensor:tEps name:nil];
    MPSGraphTensor *tT = [gStep clampWithTensor:[gStep divisionWithPrimaryTensor:[gStep subtractionWithPrimaryTensor:tAb secondaryTensor:tA0 name:nil] secondaryTensor:tDen name:nil]
                                 minValueTensor:[gStep constantWithScalar:0.0 dataType:MPSDataTypeFloat32]
                                 maxValueTensor:[gStep constantWithScalar:1.0 dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *tCint = [gStep additionWithPrimaryTensor:tC0g
                                             secondaryTensor:[gStep multiplicationWithPrimaryTensor:tT
                                                                                    secondaryTensor:[gStep subtractionWithPrimaryTensor:tC1g secondaryTensor:tC0g name:nil] name:nil] name:nil];

    float a_min = st->b_in0[0], a_max = st->b_in0[na - 1u];
    MPSGraphTensor *tRAy = [gStep additionWithPrimaryTensor:[gStep multiplicationWithPrimaryTensor:pR secondaryTensor:pA name:nil] secondaryTensor:pY name:nil];
    MPSGraphTensor *tChi = [gStep subtractionWithPrimaryTensor:tRAy secondaryTensor:[gStep constantWithScalar:a_min dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *tClo = [gStep maximumWithPrimaryTensor:[gStep subtractionWithPrimaryTensor:tRAy secondaryTensor:[gStep constantWithScalar:a_max dataType:MPSDataTypeFloat32] name:nil]
                                           secondaryTensor:tEps name:nil];
    MPSGraphTensor *tAe0 = [gStep sliceTensor:tAe dimension:2 start:0 length:1 name:nil];
    MPSGraphTensor *tAeN = [gStep sliceTensor:tAe dimension:2 start:(NSInteger)(na - 1u) length:1 name:nil];
    MPSGraphTensor *tCnew = [gStep selectWithPredicateTensor:[gStep lessThanOrEqualToWithPrimaryTensor:tAb secondaryTensor:tAe0 name:nil]
                                         truePredicateTensor:tChi
                                        falsePredicateTensor:[gStep selectWithPredicateTensor:[gStep greaterThanOrEqualToWithPrimaryTensor:tAb secondaryTensor:tAeN name:nil]
                                                                          truePredicateTensor:tClo
                                                                         falsePredicateTensor:tCint name:nil] name:nil];
    tCnew = [gStep clampWithTensor:tCnew minValueTensor:tClo maxValueTensor:tChi name:nil];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
    };
    const int use_ex[4] = {1, 1, 0, 0};
    for (int v = 0; v < 4; v++) {
        BmEconMgProg *prog = [BmEconMgProg new];
        prog.nOuter = st->p_egm.max_iters;
        prog.pre = evs_compile_step(gPre, @{pCi: tdCinit}, @{tCp: tdC0}, opts[v], use_ex[v]);
        prog.step0 = evs_compile_step(
            gStep, @{pC: tdC0, pPi: tdPi, pA: tdA, pY: tdY, pBR: tdBR, pR: tdR},
            @{tCnew: tdC1}, opts[v], use_ex[v]);
        prog.step1 = evs_clone_step(
            prog.step0, @{pC: tdC1, pPi: tdPi, pA: tdA, pY: tdY, pBR: tdBR, pR: tdR},
            @{tCnew: tdC0});
        st->mg_prog[v] = (prog.pre && prog.step0 && prog.step1) ? prog : nil;
    }
}

// Helper: exact O(log2(Na)) Parallel Cyclic Reduction tridiagonal solve in MPSGraph
static MPSGraphTensor *mg_pcr_tridiag(MPSGraph *g, MPSGraphTensor *a,
                                      MPSGraphTensor *d, MPSGraphTensor *c,
                                      MPSGraphTensor *b, uint32_t B,
                                      uint32_t nz, uint32_t na)
{
    MPSGraphTensor *tEps = [g constantWithScalar:1e-18 dataType:MPSDataTypeFloat32];
    for (uint32_t stp = 1u; stp < na; stp <<= 1) {
        NSInteger s = (NSInteger)stp;
        NSInteger len = (NSInteger)na - s;
        MPSGraphTensor *zpad = [g constantWithScalar:0.0 shape:@[@(B), @(nz), @(s)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *opad = [g constantWithScalar:1.0 shape:@[@(B), @(nz), @(s)] dataType:MPSDataTypeFloat32];

        // Shifted left (i - s): concat(pad, x[:, :, 0:na-s])
        MPSGraphTensor *aL = [g concatTensors:@[zpad, [g sliceTensor:a dimension:2 start:0 length:len name:nil]] dimension:2 name:nil];
        MPSGraphTensor *dL = [g concatTensors:@[opad, [g sliceTensor:d dimension:2 start:0 length:len name:nil]] dimension:2 name:nil];
        MPSGraphTensor *cL = [g concatTensors:@[zpad, [g sliceTensor:c dimension:2 start:0 length:len name:nil]] dimension:2 name:nil];
        MPSGraphTensor *bL = [g concatTensors:@[zpad, [g sliceTensor:b dimension:2 start:0 length:len name:nil]] dimension:2 name:nil];

        // Shifted right (i + s): concat(x[:, :, s:na], pad)
        MPSGraphTensor *aR = [g concatTensors:@[[g sliceTensor:a dimension:2 start:s length:len name:nil], zpad] dimension:2 name:nil];
        MPSGraphTensor *dR = [g concatTensors:@[[g sliceTensor:d dimension:2 start:s length:len name:nil], opad] dimension:2 name:nil];
        MPSGraphTensor *cR = [g concatTensors:@[[g sliceTensor:c dimension:2 start:s length:len name:nil], zpad] dimension:2 name:nil];
        MPSGraphTensor *bR = [g concatTensors:@[[g sliceTensor:b dimension:2 start:s length:len name:nil], zpad] dimension:2 name:nil];

        MPSGraphTensor *k1 = [g divisionWithPrimaryTensor:a secondaryTensor:[g maximumWithPrimaryTensor:dL secondaryTensor:tEps name:nil] name:nil];
        MPSGraphTensor *k2 = [g divisionWithPrimaryTensor:c secondaryTensor:[g maximumWithPrimaryTensor:dR secondaryTensor:tEps name:nil] name:nil];
        d = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:d secondaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:cL name:nil] name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:aR name:nil] name:nil];
        b = [g subtractionWithPrimaryTensor:[g subtractionWithPrimaryTensor:b secondaryTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:bL name:nil] name:nil]
                            secondaryTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:bR name:nil] name:nil];
        a = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:k1 secondaryTensor:aL name:nil] name:nil];
        c = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:k2 secondaryTensor:cR name:nil] name:nil];
    }
    return [g divisionWithPrimaryTensor:b secondaryTensor:[g maximumWithPrimaryTensor:d secondaryTensor:tEps name:nil] name:nil];
}

// 3. MPSGraph Batched Continuous-Time Achdou-Moll MFG (HJB + Adjoint KFE)
static void build_mfg_mpsgraphs(BmEconVsState *st)
{
    uint32_t B = st->p_mfg.batch, na = st->p_mfg.n_a, nz = st->p_mfg.n_z;
    float inv_dt_h = 1.0f / st->p_mfg.dt_hjb, dt_k = st->p_mfg.dt_kfe;
    NSArray<NSNumber *> *shV = @[@(B), @(nz), @(na)];
    NSArray<NSNumber *> *shA = @[@(1), @(1), @(na)];
    NSArray<NSNumber *> *shL = @[@(1), @(nz), @(nz)];
    NSArray<NSNumber *> *shB = @[@(B), @(1), @(1)];

    MPSGraphTensorData *tdVinit = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in0 shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdInc   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in1 shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdDaF   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in2 shape:shA dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdDaB   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in3 shape:shA dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdLam   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in4 shape:shL dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdRho   = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_in5 shape:shB dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdV0    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a0  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdV1    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a1  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdLa    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a2  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdUa    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a3  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdG0    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a4  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdG1    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_a5  shape:shV dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdCo    = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_out1 shape:shV dataType:MPSDataTypeFloat32];

    MPSGraph *gPre = [MPSGraph new];
    MPSGraphTensor *pVi = [gPre placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"Vi"];
    MPSGraphTensor *tVp = [gPre identityWithTensor:pVi name:nil];
    MPSGraphTensor *tGp = [gPre constantWithScalar:(1.0 / (double)(nz * na)) shape:shV dataType:MPSDataTypeFloat32];

    // HJB step (gamma = 2) with exact PCR tridiagonal line solver + 4 Lambda coupling sweeps
    MPSGraph *gHjb = [MPSGraph new];
    MPSGraphTensor *pV   = [gHjb placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"V"];
    MPSGraphTensor *pInc = [gHjb placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"Inc"];
    MPSGraphTensor *pDaF = [gHjb placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"DaF"];
    MPSGraphTensor *pDaB = [gHjb placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"DaB"];
    MPSGraphTensor *pLam = [gHjb placeholderWithShape:shL dataType:MPSDataTypeFloat32 name:@"Lam"];
    MPSGraphTensor *pRho = [gHjb placeholderWithShape:shB dataType:MPSDataTypeFloat32 name:@"Rho"];

    MPSGraphTensor *tEps = [gHjb constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tOne = [gHjb constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tZ0  = [gHjb constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tMuInc = [gHjb reciprocalWithTensor:[gHjb squareWithTensor:pInc name:nil] name:nil];

    // Forward & backward diffs
    MPSGraphTensor *vP1 = [gHjb sliceTensor:pV dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *vM0 = [gHjb sliceTensor:pV dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *dvF_in = [gHjb divisionWithPrimaryTensor:[gHjb subtractionWithPrimaryTensor:vP1 secondaryTensor:vM0 name:nil]
                                             secondaryTensor:[gHjb sliceTensor:pDaF dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil] name:nil];
    MPSGraphTensor *dvF = [gHjb maximumWithPrimaryTensor:[gHjb concatTensors:@[dvF_in, [gHjb sliceTensor:tMuInc dimension:2 start:(NSInteger)(na - 1u) length:1 name:nil]] dimension:2 name:nil] secondaryTensor:tEps name:nil];
    MPSGraphTensor *dvB_in = [gHjb divisionWithPrimaryTensor:[gHjb subtractionWithPrimaryTensor:vP1 secondaryTensor:vM0 name:nil]
                                             secondaryTensor:[gHjb sliceTensor:pDaB dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil] name:nil];
    MPSGraphTensor *dvB = [gHjb maximumWithPrimaryTensor:[gHjb concatTensors:@[[gHjb sliceTensor:tMuInc dimension:2 start:0 length:1 name:nil], dvB_in] dimension:2 name:nil] secondaryTensor:tEps name:nil];

    MPSGraphTensor *cf = [gHjb reciprocalSquareRootWithTensor:dvF name:nil];
    MPSGraphTensor *cb = [gHjb reciprocalSquareRootWithTensor:dvB name:nil];
    MPSGraphTensor *sf = [gHjb subtractionWithPrimaryTensor:pInc secondaryTensor:cf name:nil];
    MPSGraphTensor *sb = [gHjb subtractionWithPrimaryTensor:pInc secondaryTensor:cb name:nil];
    MPSGraphTensor *uf = [gHjb subtractionWithPrimaryTensor:tOne secondaryTensor:[gHjb reciprocalWithTensor:cf name:nil] name:nil];
    MPSGraphTensor *ub = [gHjb subtractionWithPrimaryTensor:tOne secondaryTensor:[gHjb reciprocalWithTensor:cb name:nil] name:nil];
    MPSGraphTensor *hf = [gHjb additionWithPrimaryTensor:uf secondaryTensor:[gHjb multiplicationWithPrimaryTensor:sf secondaryTensor:dvF name:nil] name:nil];
    MPSGraphTensor *hb = [gHjb additionWithPrimaryTensor:ub secondaryTensor:[gHjb multiplicationWithPrimaryTensor:sb secondaryTensor:dvB name:nil] name:nil];

    MPSGraphTensor *useF = [gHjb logicalANDWithPrimaryTensor:[gHjb greaterThanWithPrimaryTensor:sf secondaryTensor:tZ0 name:nil]
                                             secondaryTensor:[gHjb logicalORWithPrimaryTensor:[gHjb greaterThanOrEqualToWithPrimaryTensor:sb secondaryTensor:tZ0 name:nil]
                                                                              secondaryTensor:[gHjb greaterThanOrEqualToWithPrimaryTensor:hf secondaryTensor:hb name:nil] name:nil] name:nil];
    MPSGraphTensor *useB = [gHjb logicalANDWithPrimaryTensor:[gHjb lessThanWithPrimaryTensor:sb secondaryTensor:tZ0 name:nil]
                                             secondaryTensor:[gHjb notWithTensor:useF name:nil] name:nil];
    MPSGraphTensor *tCup = [gHjb selectWithPredicateTensor:useF truePredicateTensor:cf
                                      falsePredicateTensor:[gHjb selectWithPredicateTensor:useB truePredicateTensor:cb falsePredicateTensor:pInc name:nil] name:nil];
    MPSGraphTensor *tSup = [gHjb subtractionWithPrimaryTensor:pInc secondaryTensor:tCup name:nil];
    // Boundary masks: i == 0 no negative drift, i == na-1 no positive drift
    MPSGraphTensor *zEdge = [gHjb constantWithScalar:0.0 shape:@[@(B), @(nz), @(1)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *uaRaw = [gHjb divisionWithPrimaryTensor:[gHjb maximumWithPrimaryTensor:tSup secondaryTensor:tZ0 name:nil] secondaryTensor:pDaF name:nil];
    MPSGraphTensor *laRaw = [gHjb divisionWithPrimaryTensor:[gHjb maximumWithPrimaryTensor:[gHjb negativeWithTensor:tSup name:nil] secondaryTensor:tZ0 name:nil] secondaryTensor:pDaB name:nil];
    MPSGraphTensor *tUa = [gHjb concatTensors:@[[gHjb sliceTensor:uaRaw dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil], zEdge] dimension:2 name:nil];
    MPSGraphTensor *tLa = [gHjb concatTensors:@[zEdge, [gHjb sliceTensor:laRaw dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil]] dimension:2 name:nil];

    MPSGraphTensor *tUup = [gHjb subtractionWithPrimaryTensor:tOne secondaryTensor:[gHjb reciprocalWithTensor:tCup name:nil] name:nil];
    MPSGraphTensor *tRhsBase = [gHjb additionWithPrimaryTensor:tUup
                                               secondaryTensor:[gHjb multiplicationWithPrimaryTensor:pV secondaryTensor:[gHjb constantWithScalar:inv_dt_h dataType:MPSDataTypeFloat32] name:nil] name:nil];

    // Off-diagonal Lambda = Lam - diag(Lam)
    MPSGraphTensor *tEye = [gHjb bandPartWithTensor:[gHjb constantWithScalar:1.0 shape:shL dataType:MPSDataTypeFloat32] numLower:0 numUpper:0 name:nil];
    MPSGraphTensor *tLamOff = [gHjb multiplicationWithPrimaryTensor:pLam secondaryTensor:[gHjb subtractionWithPrimaryTensor:tOne secondaryTensor:tEye name:nil] name:nil];
    MPSGraphTensor *tLamDiag = [gHjb reductionSumWithTensor:[gHjb multiplicationWithPrimaryTensor:pLam secondaryTensor:tEye name:nil] axis:2 name:nil]; // [1, nz, 1]

    MPSGraphTensor *tD = [gHjb subtractionWithPrimaryTensor:
        [gHjb additionWithPrimaryTensor:[gHjb additionWithPrimaryTensor:[gHjb constantWithScalar:inv_dt_h dataType:MPSDataTypeFloat32] secondaryTensor:pRho name:nil]
                        secondaryTensor:[gHjb additionWithPrimaryTensor:tLa secondaryTensor:tUa name:nil] name:nil]
                                            secondaryTensor:tLamDiag name:nil];
    MPSGraphTensor *tSub = [gHjb negativeWithTensor:tLa name:nil];
    MPSGraphTensor *tSupD = [gHjb negativeWithTensor:tUa name:nil];
    MPSGraphTensor *tVn = pV;
    for (int sw = 0; sw < 4; sw++) {
        MPSGraphTensor *tRhs = [gHjb additionWithPrimaryTensor:tRhsBase
                                               secondaryTensor:[gHjb matrixMultiplicationWithPrimaryTensor:tLamOff secondaryTensor:tVn name:nil] name:nil];
        tVn = mg_pcr_tridiag(gHjb, tSub, tD, tSupD, tRhs, B, nz, na);
    }

    // Post-HJB step: rebuild final upwind (La, Ua, C) from converged V before KFE
    MPSGraph *gPost = [MPSGraph new];
    MPSGraphTensor *qV   = [gPost placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"V"];
    MPSGraphTensor *qInc = [gPost placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"Inc"];
    MPSGraphTensor *qDaF = [gPost placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"DaF"];
    MPSGraphTensor *qDaB = [gPost placeholderWithShape:shA dataType:MPSDataTypeFloat32 name:@"DaB"];
    MPSGraphTensor *qEps = [gPost constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *qOne = [gPost constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *qZ0  = [gPost constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *qMuInc = [gPost reciprocalWithTensor:[gPost squareWithTensor:qInc name:nil] name:nil];
    MPSGraphTensor *qvP1 = [gPost sliceTensor:qV dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *qvM0 = [gPost sliceTensor:qV dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil];
    MPSGraphTensor *qdvF = [gPost maximumWithPrimaryTensor:[gPost concatTensors:@[
        [gPost divisionWithPrimaryTensor:[gPost subtractionWithPrimaryTensor:qvP1 secondaryTensor:qvM0 name:nil]
                         secondaryTensor:[gPost sliceTensor:qDaF dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil] name:nil],
        [gPost sliceTensor:qMuInc dimension:2 start:(NSInteger)(na - 1u) length:1 name:nil]] dimension:2 name:nil] secondaryTensor:qEps name:nil];
    MPSGraphTensor *qdvB = [gPost maximumWithPrimaryTensor:[gPost concatTensors:@[
        [gPost sliceTensor:qMuInc dimension:2 start:0 length:1 name:nil],
        [gPost divisionWithPrimaryTensor:[gPost subtractionWithPrimaryTensor:qvP1 secondaryTensor:qvM0 name:nil]
                         secondaryTensor:[gPost sliceTensor:qDaB dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil] name:nil]] dimension:2 name:nil] secondaryTensor:qEps name:nil];
    MPSGraphTensor *qcf = [gPost reciprocalSquareRootWithTensor:qdvF name:nil];
    MPSGraphTensor *qcb = [gPost reciprocalSquareRootWithTensor:qdvB name:nil];
    MPSGraphTensor *qsf = [gPost subtractionWithPrimaryTensor:qInc secondaryTensor:qcf name:nil];
    MPSGraphTensor *qsb = [gPost subtractionWithPrimaryTensor:qInc secondaryTensor:qcb name:nil];
    MPSGraphTensor *quf = [gPost subtractionWithPrimaryTensor:qOne secondaryTensor:[gPost reciprocalWithTensor:qcf name:nil] name:nil];
    MPSGraphTensor *qub = [gPost subtractionWithPrimaryTensor:qOne secondaryTensor:[gPost reciprocalWithTensor:qcb name:nil] name:nil];
    MPSGraphTensor *qhf = [gPost additionWithPrimaryTensor:quf secondaryTensor:[gPost multiplicationWithPrimaryTensor:qsf secondaryTensor:qdvF name:nil] name:nil];
    MPSGraphTensor *qhb = [gPost additionWithPrimaryTensor:qub secondaryTensor:[gPost multiplicationWithPrimaryTensor:qsb secondaryTensor:qdvB name:nil] name:nil];
    MPSGraphTensor *quseF = [gPost logicalANDWithPrimaryTensor:[gPost greaterThanWithPrimaryTensor:qsf secondaryTensor:qZ0 name:nil]
                                               secondaryTensor:[gPost logicalORWithPrimaryTensor:[gPost greaterThanOrEqualToWithPrimaryTensor:qsb secondaryTensor:qZ0 name:nil]
                                                                                secondaryTensor:[gPost greaterThanOrEqualToWithPrimaryTensor:qhf secondaryTensor:qhb name:nil] name:nil] name:nil];
    MPSGraphTensor *quseB = [gPost logicalANDWithPrimaryTensor:[gPost lessThanWithPrimaryTensor:qsb secondaryTensor:qZ0 name:nil]
                                               secondaryTensor:[gPost notWithTensor:quseF name:nil] name:nil];
    MPSGraphTensor *qCup = [gPost selectWithPredicateTensor:quseF truePredicateTensor:qcf
                                       falsePredicateTensor:[gPost selectWithPredicateTensor:quseB truePredicateTensor:qcb falsePredicateTensor:qInc name:nil] name:nil];
    MPSGraphTensor *qSup = [gPost subtractionWithPrimaryTensor:qInc secondaryTensor:qCup name:nil];
    MPSGraphTensor *qzEdge = [gPost constantWithScalar:0.0 shape:@[@(B), @(nz), @(1)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *qUa = [gPost concatTensors:@[[gPost sliceTensor:[gPost divisionWithPrimaryTensor:[gPost maximumWithPrimaryTensor:qSup secondaryTensor:qZ0 name:nil] secondaryTensor:qDaF name:nil] dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil], qzEdge] dimension:2 name:nil];
    MPSGraphTensor *qLa = [gPost concatTensors:@[qzEdge, [gPost sliceTensor:[gPost divisionWithPrimaryTensor:[gPost maximumWithPrimaryTensor:[gPost negativeWithTensor:qSup name:nil] secondaryTensor:qZ0 name:nil] secondaryTensor:qDaB name:nil] dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil]] dimension:2 name:nil];

    // Adjoint KFE step: (I - dt_k A^T) g^{k+1} = g^k via PCR + 8 Lambda^T sweeps
    MPSGraph *gKfe = [MPSGraph new];
    MPSGraphTensor *kG   = [gKfe placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"G"];
    MPSGraphTensor *kLa  = [gKfe placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"La"];
    MPSGraphTensor *kUa  = [gKfe placeholderWithShape:shV dataType:MPSDataTypeFloat32 name:@"Ua"];
    MPSGraphTensor *kLam = [gKfe placeholderWithShape:shL dataType:MPSDataTypeFloat32 name:@"Lam"];
    MPSGraphTensor *tDtK = [gKfe constantWithScalar:dt_k dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kOne = [gKfe constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kZ0  = [gKfe constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kEdge = [gKfe constantWithScalar:0.0 shape:@[@(B), @(nz), @(1)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kLamT = [gKfe transposeTensor:kLam dimension:1 withDimension:2 name:nil];
    MPSGraphTensor *kEye = [gKfe bandPartWithTensor:[gKfe constantWithScalar:1.0 shape:shL dataType:MPSDataTypeFloat32] numLower:0 numUpper:0 name:nil];
    MPSGraphTensor *kLamOff = [gKfe multiplicationWithPrimaryTensor:kLamT secondaryTensor:[gKfe subtractionWithPrimaryTensor:kOne secondaryTensor:kEye name:nil] name:nil];
    MPSGraphTensor *kLamDiag = [gKfe reductionSumWithTensor:[gKfe multiplicationWithPrimaryTensor:kLamT secondaryTensor:kEye name:nil] axis:2 name:nil];

    MPSGraphTensor *kSub = [gKfe negativeWithTensor:[gKfe multiplicationWithPrimaryTensor:tDtK
        secondaryTensor:[gKfe concatTensors:@[kEdge, [gKfe sliceTensor:kUa dimension:2 start:0 length:(NSInteger)(na - 1u) name:nil]] dimension:2 name:nil] name:nil] name:nil];
    MPSGraphTensor *kSup = [gKfe negativeWithTensor:[gKfe multiplicationWithPrimaryTensor:tDtK
        secondaryTensor:[gKfe concatTensors:@[[gKfe sliceTensor:kLa dimension:2 start:1 length:(NSInteger)(na - 1u) name:nil], kEdge] dimension:2 name:nil] name:nil] name:nil];
    MPSGraphTensor *kD = [gKfe additionWithPrimaryTensor:kOne
        secondaryTensor:[gKfe multiplicationWithPrimaryTensor:tDtK
            secondaryTensor:[gKfe subtractionWithPrimaryTensor:[gKfe additionWithPrimaryTensor:kLa secondaryTensor:kUa name:nil]
                                               secondaryTensor:kLamDiag name:nil] name:nil] name:nil];
    MPSGraphTensor *tGn = kG;
    for (int sw = 0; sw < 8; sw++) {
        MPSGraphTensor *kRhs = [gKfe additionWithPrimaryTensor:kG
            secondaryTensor:[gKfe multiplicationWithPrimaryTensor:tDtK
                secondaryTensor:[gKfe matrixMultiplicationWithPrimaryTensor:kLamOff secondaryTensor:tGn name:nil] name:nil] name:nil];
        tGn = mg_pcr_tridiag(gKfe, kSub, kD, kSup, kRhs, B, nz, na);
    }
    tGn = [gKfe maximumWithPrimaryTensor:tGn secondaryTensor:kZ0 name:nil];
    MPSGraphTensor *gSum = [gKfe reductionSumWithTensor:[gKfe reductionSumWithTensor:tGn axis:2 name:nil] axis:1 name:nil];
    tGn = [gKfe divisionWithPrimaryTensor:tGn secondaryTensor:[gKfe maximumWithPrimaryTensor:gSum secondaryTensor:[gKfe constantWithScalar:1e-18 dataType:MPSDataTypeFloat32] name:nil] name:nil];

    const MPSGraphOptimization opts[4] = {
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0,
    };
    const int use_ex[4] = {1, 1, 0, 0};
    MPSGraphTensorData *tdVfin = (st->p_mfg.max_hjb_iters & 1u) ? tdV1 : tdV0;
    for (int v = 0; v < 4; v++) {
        BmEconMgProg *prog = [BmEconMgProg new];
        prog.nOuter = st->p_mfg.max_hjb_iters;
        prog.nKfe = st->p_mfg.max_kfe_iters;
        prog.pre = evs_compile_step(gPre, @{pVi: tdVinit}, @{tVp: tdV0, tGp: tdG0}, opts[v], use_ex[v]);
        prog.step0 = evs_compile_step(
            gHjb, @{pV: tdV0, pInc: tdInc, pDaF: tdDaF, pDaB: tdDaB, pLam: tdLam, pRho: tdRho},
            @{tVn: tdV1, tCup: tdCo, tLa: tdLa, tUa: tdUa}, opts[v], use_ex[v]);
        prog.step1 = evs_clone_step(
            prog.step0, @{pV: tdV1, pInc: tdInc, pDaF: tdDaF, pDaB: tdDaB, pLam: tdLam, pRho: tdRho},
            @{tVn: tdV0, tCup: tdCo, tLa: tdLa, tUa: tdUa});
        prog.post = evs_compile_step(
            gPost, @{qV: tdVfin, qInc: tdInc, qDaF: tdDaF, qDaB: tdDaB},
            @{qCup: tdCo, qLa: tdLa, qUa: tdUa}, opts[v], use_ex[v]);
        prog.kfe0 = evs_compile_step(
            gKfe, @{kG: tdG0, kLa: tdLa, kUa: tdUa, kLam: tdLam}, @{tGn: tdG1}, opts[v], use_ex[v]);
        prog.kfe1 = evs_clone_step(
            prog.kfe0, @{kG: tdG1, kLa: tdLa, kUa: tdUa, kLam: tdLam}, @{tGn: tdG0});
        st->mg_prog[v] = (prog.pre && prog.step0 && prog.step1 && prog.post && prog.kfe0 && prog.kfe1) ? prog : nil;
    }
}

// ---------------------------------------------------------------------------
// Dispatch, Verification, Corruption, Sampling & vs_econ_prepare
// ---------------------------------------------------------------------------

static bm_status run_ours_once(BmEconVsState *st)
{
    switch (st->kind) {
    case EVS_VFI:
        return bm_gpu_econ_vfi_f32(st->ctx, evs_buf(st->m_in0),
                                   evs_buf(st->m_in1), evs_buf(st->m_in2),
                                   evs_buf(st->m_in3), evs_null_buf(),
                                   evs_buf(st->m_out0), evs_buf(st->m_out1),
                                   evs_null_buf(), evs_null_buf(),
                                   evs_null_buf(), &st->p_vfi, NULL);
    case EVS_EGM:
        return bm_gpu_econ_egm_f32(st->ctx, evs_buf(st->m_in0),
                                   evs_buf(st->m_in1), evs_buf(st->m_in2),
                                   evs_buf(st->m_in3), evs_null_buf(),
                                   evs_buf(st->m_out0), evs_buf(st->m_out1),
                                   evs_null_buf(), &st->p_egm, NULL);
    case EVS_AIYAGARI:
        return bm_gpu_econ_aiyagari_f32(
            st->ctx, evs_buf(st->m_in0), evs_buf(st->m_in1), evs_buf(st->m_in2),
            evs_buf(st->m_in3), evs_null_buf(), evs_buf(st->m_out0),
            evs_null_buf(), evs_null_buf(), evs_buf(st->m_out1), evs_null_buf(),
            &st->p_aiy, NULL);
    case EVS_DSGE_QZ:
        return bm_gpu_econ_dsge_qz_f32(
            st->ctx, evs_buf(st->m_in0), evs_buf(st->m_in1), evs_buf(st->m_in2),
            evs_buf(st->m_out0), evs_buf(st->m_out1), evs_buf(st->m_out2),
            evs_buf(st->m_out3), evs_buf(st->m_in3), evs_null_buf(),
            &st->p_dsge, NULL);
    case EVS_MFG_HJB:
        return bm_gpu_econ_mfg_hjb_f32(
            st->ctx, evs_buf(st->m_in0), evs_buf(st->m_in1), evs_buf(st->m_in2),
            evs_buf(st->m_in3), evs_null_buf(), evs_buf(st->m_out0),
            evs_buf(st->m_out1), evs_buf(st->m_out2), evs_null_buf(),
            evs_null_buf(), &st->p_mfg, NULL);
    case EVS_WALRAS:
        return bm_gpu_econ_walras_f32(st->ctx, evs_buf(st->m_in0),
                                      evs_buf(st->m_in1), evs_buf(st->m_in2),
                                      evs_null_buf(), evs_buf(st->m_out0),
                                      evs_buf(st->m_out1), evs_null_buf(),
                                      &st->p_wal, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(BmEconVsState *st, evs_cand c)
{
    if (evs_is_mpsg(c)) {
        int idx = ((int)c - (int)EC_MG_EX1) / 2;
        int use_ev = (((int)c - (int)EC_MG_EX1) & 1);
        return evs_run_prog(st->mg_prog[idx], use_ev);
    }
    switch (st->kind) {
    case EVS_VFI: return base_vfi_cpu(st, c == EC_VFORCE ? 1 : 0);
    case EVS_EGM: return base_egm_cpu(st, c == EC_VFORCE ? 1 : 0);
    case EVS_AIYAGARI: return base_aiyagari_cpu(st, c == EC_VFORCE ? 1 : 0);
    case EVS_DSGE_QZ:
        return c == EC_LAPACK ? base_dsge_lapack(st) : base_dsge_gcd10(st);
    case EVS_MFG_HJB: return base_mfg_cpu(st, c == EC_VDSP ? 1 : 0);
    case EVS_WALRAS: return base_walras_cpu(st, c == EC_LAPACK ? 1 : 0);
    }
    return BM_ERR_UNSUPPORTED;
}

static float *evs_primary_out_ptr(BmEconVsState *st, int side, evs_cand c)
{
    if (side == VS_OURS) return (float *)st->m_out0.contents;
    if (evs_is_mpsg(c)) {
        if (st->kind == EVS_VFI) {
            return (float *)((st->p_vfi.max_iters & 1u) ? st->mg_a1.contents
                                                        : st->mg_a0.contents);
        }
        if (st->kind == EVS_EGM) {
            return (float *)((st->p_egm.max_iters & 1u) ? st->mg_a1.contents
                                                        : st->mg_a0.contents);
        }
        if (st->kind == EVS_MFG_HJB) {
            return (float *)((st->p_mfg.max_hjb_iters & 1u) ? st->mg_a1.contents
                                                            : st->mg_a0.contents);
        }
    }
    return st->b_out0;
}

static void corrupt_side(BmEconVsState *st, int side, evs_cand c)
{
    float *p = evs_primary_out_ptr(st, side, c);
    if (p != NULL) p[0] = NAN;
}

static int verify_side(BmEconVsState *st, int side, evs_cand c,
                       const float *ref0, const float *ref1,
                       const float *ref2, const float *ref3, char *chk,
                       size_t chk_sz)
{
    const float *p0 = evs_primary_out_ptr(st, side, c);
    switch (st->kind) {
    case EVS_VFI: {
        size_t n = (size_t)st->p_vfi.batch * st->p_vfi.n_z * st->p_vfi.n_k;
        double e0 = evs_rel_l2(p0, ref0, n);
        snprintf(chk, chk_sz, "V rel_l2=%.2e", e0);
        return isfinite(e0) && e0 < 1e-4;
    }
    case EVS_EGM: {
        size_t n = (size_t)st->p_egm.batch * st->p_egm.n_z * st->p_egm.n_a;
        double e0 = evs_rel_l2(p0, ref0, n);
        snprintf(chk, chk_sz, "C rel_l2=%.2e", e0);
        return isfinite(e0) && e0 < 1e-4;
    }
    case EVS_AIYAGARI: {
        size_t ng = (size_t)st->p_aiy.batch * st->p_aiy.n_z * st->p_aiy.n_a;
        size_t ne = (size_t)st->p_aiy.batch * 4u;
        const float *pe = side == VS_OURS ? (const float *)st->m_out1.contents
                                          : st->b_out1;
        double eg = evs_rel_l2(p0, ref0, ng);
        double ee = evs_rel_l2(pe, ref1, ne);
        snprintf(chk, chk_sz, "g=%.2e eq=%.2e", eg, ee);
        return isfinite(eg) && isfinite(ee) && eg < 5e-4 && ee < 5e-4;
    }
    case EVS_DSGE_QZ: {
        size_t n2 = (size_t)st->p_dsge.batch * st->p_dsge.n_vars * st->p_dsge.n_vars;
        size_t nns = (size_t)st->p_dsge.batch * st->p_dsge.n_vars * st->p_dsge.n_shocks;
        const float *pq = side == VS_OURS ? (const float *)st->m_out1.contents
                                          : st->b_out1;
        const float *pi = side == VS_OURS ? (const float *)st->m_out3.contents
                                          : st->b_out2;
        const float *pv = side == VS_OURS ? (const float *)st->m_in3.contents
                                          : st->b_out3;
        double ep = evs_rel_l2(p0, ref0, n2);
        double eq = evs_rel_l2(pq, ref1, nns);
        double ei = evs_rel_l2(pi, ref2, nns * st->p_dsge.irf_horizon);
        double ev = evs_rel_l2(pv, ref3, n2);
        snprintf(chk, chk_sz, "P=%.2e Q=%.2e I=%.2e S=%.2e", ep, eq, ei, ev);
        return isfinite(ep) && isfinite(eq) && isfinite(ei) && isfinite(ev) &&
               ep < 5e-4 && eq < 5e-4 && ei < 5e-4 && ev < 1e-3;
    }
    case EVS_MFG_HJB: {
        size_t n = (size_t)st->p_mfg.batch * st->p_mfg.n_z * st->p_mfg.n_a;
        const float *pg =
            side == VS_OURS
                ? (const float *)st->m_out2.contents
                : (evs_is_mpsg(c)
                       ? (const float *)((st->p_mfg.max_kfe_iters & 1u)
                                             ? st->mg_a5.contents
                                             : st->mg_a4.contents)
                       : st->b_out2);
        double ev = evs_rel_l2(p0, ref0, n);
        double eg = evs_rel_l2(pg, ref1, n);
        snprintf(chk, chk_sz, "V=%.2e g=%.2e", ev, eg);
        return isfinite(ev) && isfinite(eg) && ev < 5e-4 && eg < 2e-3;
    }
    case EVS_WALRAS: {
        size_t bn = (size_t)st->p_wal.batch * st->p_wal.n_goods;
        const float *pz = side == VS_OURS ? (const float *)st->m_out1.contents
                                          : st->b_out1;
        double ep = evs_rel_l2(p0, ref0, bn);
        double z_inf = 0.0;
        for (size_t i = 0u; i < bn; i++) {
            if (!isfinite(pz[i])) { z_inf = INFINITY; break; }
            double a = fabs((double)pz[i]);
            if (a > z_inf) z_inf = a;
        }
        snprintf(chk, chk_sz, "p=%.2e |Z|=%.2e", ep, z_inf);
        return isfinite(ep) && isfinite(z_inf) && ep < 2e-4 && z_inf < 1e-4;
    }
    }
    return 0;
}

static bm_status econ_vs_sample(void *state, int side, uint32_t calls,
                                uint64_t *ns)
{
    BmEconVsState *st = (__bridge BmEconVsState *)state;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc = side == VS_OURS ? run_ours_once(st)
                                       : run_base_cand(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void econ_vs_release(void *state)
{
    if (state != NULL) CFRelease(state);
}

bm_status vs_econ_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid vs_econ request");
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        bm_status ms = open_evs_metal(message, message_size);
        if (ms != BM_OK) return ms;

        BmEconVsState *st = [BmEconVsState new];
        if (st == nil) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }

        bm_econ_mode ours_mode = BM_ECON_HETERO;
        int want_dims = 3;
        if (strcmp(request->name, "econ.hetero.vfi.f32") == 0) {
            st->kind = EVS_VFI;
        } else if (strcmp(request->name, "econ.hetero.egm.f32") == 0) {
            st->kind = EVS_EGM;
        } else if (strcmp(request->name, "econ.hetero.aiyagari.f32") == 0) {
            st->kind = EVS_AIYAGARI;
        } else if (strcmp(request->name, "econ.hetero.dsge_qz.f32") == 0) {
            st->kind = EVS_DSGE_QZ;
            want_dims = 2;
        } else if (strcmp(request->name, "gpu.econ.mfg_hjb.f32") == 0) {
            st->kind = EVS_MFG_HJB;
            ours_mode = BM_ECON_GPU;
        } else if (strcmp(request->name, "econ.hetero.walras.f32") == 0) {
            st->kind = EVS_WALRAS;
        } else {
            snprintf(message, message_size, "unknown econ case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dims", request->name,
                     want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "%s dim[%d] out of u32 range",
                         request->name, i);
                return BM_ERR_RANGE;
            }
        }

        ms = bm_gpu_econ_create((__bridge void *)g_evs_dev,
                                (__bridge void *)g_evs_q, ours_mode, &st->ctx,
                                message, message_size);
        if (ms != BM_OK) return ms;

        evs_cand cands[12];
        int ncands = 0;
        double bytes = 0.0, flops = 0.0;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        uint32_t seed = 183183u;

        if (st->kind == EVS_VFI) {
            uint32_t B = (uint32_t)request->dims[0],
                     nk = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2];
            if (B > BM_ECON_VFI_MAX_BATCH || nk < BM_ECON_VFI_MIN_K ||
                nk > BM_ECON_VFI_MAX_K || nz > BM_ECON_VFI_MAX_Z) {
                snprintf(message, message_size, "vfi dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nzk = (uint64_t)nz * nk, bzk = (uint64_t)B * nzk;
            uint64_t est = bzk * 4ull * 12ull +
                           (uint64_t)B * nk * nk * 4ull; // MPSGraph per-shock peak
            if (bzk * 4ull > (uint64_t)UINT32_MAX || est > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "vfi exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_vfi, 0, sizeof st->p_vfi);
            st->p_vfi.batch = B; st->p_vfi.n_k = nk; st->p_vfi.n_z = nz;
            st->p_vfi.max_iters = 32u; st->p_vfi.howard_steps = 8u;
            st->p_vfi.tol = 1e-6f;
            st->p_vfi.flags = BM_ECON_VFI_FLAG_SHARED_MARKOV |
                              BM_ECON_VFI_FLAG_FIXED_ITERS;

            st->thr_stride_f = (size_t)(4ull * nzk + 3ull * nk);
            st->thr_stride_u = (size_t)nzk;
            st->b_in0 = (float *)malloc((size_t)nk * 4u);
            st->b_in1 = (float *)malloc((size_t)nz * 4u);
            st->b_in2 = (float *)malloc((size_t)nz * nz * 4u);
            st->b_in3 = (float *)malloc((size_t)B * 16u);
            st->b_out0 = (float *)malloc((size_t)bzk * 4u);
            st->b_out1 = (float *)malloc((size_t)bzk * 4u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->wu0 = (uint32_t *)malloc((size_t)EVS_PARTS * st->thr_stride_u * 4u);
            st->m_in0 = new_evs_sh((uint64_t)nk * 4ull);
            st->m_in1 = new_evs_sh((uint64_t)nz * 4ull);
            st->m_in2 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->m_in3 = new_evs_sh((uint64_t)B * 16ull);
            st->m_out0 = new_evs_sh(bzk * 4ull);
            st->m_out1 = new_evs_sh(bzk * 4ull);
            st->mg_in0 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->mg_in1 = new_evs_sh((uint64_t)nk * 4ull);
            st->mg_in2 = new_evs_sh(bzk * 4ull);
            st->mg_in3 = new_evs_sh((uint64_t)B * 4ull);
            st->mg_a0 = new_evs_sh(bzk * 4ull);
            st->mg_a1 = new_evs_sh(bzk * 4ull);
            st->mg_out1 = new_evs_sh(bzk * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->w0 || !st->wu0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->m_out1 || !st->mg_in0 || !st->mg_in1 ||
                !st->mg_in2 || !st->mg_in3 || !st->mg_a0 || !st->mg_a1 ||
                !st->mg_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            evs_curved_grid(nk, 0.8, 14.0, 1.35, st->b_in0);
            evs_rouwenhorst(nz, 0.90, 0.16, st->b_in1, st->b_in2);
            float *mg_w = (float *)st->mg_in2.contents;
            float *mg_bt = (float *)st->mg_in3.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float beta = 0.92f + 0.004f * (float)(b & 7u);
                float alpha = 0.34f + 0.005f * (float)(b & 3u);
                float delta = 0.08f + 0.01f * (float)(b & 3u);
                st->b_in3[b * 4u + 0u] = beta;
                st->b_in3[b * 4u + 1u] = 2.0f;
                st->b_in3[b * 4u + 2u] = alpha;
                st->b_in3[b * 4u + 3u] = delta;
                mg_bt[b] = beta;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    for (uint32_t i = 0u; i < nk; i++) {
                        mg_w[(size_t)b * nzk + iz * nk + i] =
                            st->b_in1[iz] * powf(st->b_in0[i], alpha) +
                            (1.0f - delta) * st->b_in0[i];
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)nk * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nz * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 16u);
            memcpy(st->mg_in0.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->mg_in1.contents, st->b_in0, (size_t)nk * 4u);
            build_vfi_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bzk * 4u);
            float *rtmp = (float *)malloc((size_t)bzk * 4u);
            if (!ref0 || !rtmp) {
                free(ref0); free(rtmp);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_vfi_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                     NULL, ref0, rtmp, NULL, NULL, NULL,
                                     &st->p_vfi, NULL);
            free(rtmp);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "vfi cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(bzk * 2ull + (uint64_t)B * 4ull) * 4.0;
            flops = (double)st->p_vfi.max_iters * (double)bzk *
                    ((double)nk * 4.0 + (double)(st->p_vfi.howard_steps + 1u) * (double)nz * 2.0);
            cands[ncands++] = EC_VFORCE;
            cands[ncands++] = EC_GCD10;
            cands[ncands++] = EC_MG_EX1; cands[ncands++] = EC_MG_EX1_EV;
            cands[ncands++] = EC_MG_EX0; cands[ncands++] = EC_MG_EX0_EV;
            cands[ncands++] = EC_MG_L1;  cands[ncands++] = EC_MG_L1_EV;
            cands[ncands++] = EC_MG_L0;  cands[ncands++] = EC_MG_L0_EV;
        } else if (st->kind == EVS_EGM) {
            uint32_t B = (uint32_t)request->dims[0],
                     na = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2];
            if (B > BM_ECON_EGM_MAX_BATCH || na < BM_ECON_EGM_MIN_A ||
                na > BM_ECON_EGM_MAX_A || nz > BM_ECON_EGM_MAX_Z) {
                snprintf(message, message_size, "egm dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nza = (uint64_t)nz * na, bza = (uint64_t)B * nza;
            if (bza * 4ull > (uint64_t)UINT32_MAX ||
                bza * 4ull * 10ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "egm exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_egm, 0, sizeof st->p_egm);
            st->p_egm.batch = B; st->p_egm.n_a = na; st->p_egm.n_z = nz;
            st->p_egm.max_iters = 64u; st->p_egm.tol = 1e-6f;
            st->p_egm.flags = BM_ECON_EGM_FLAG_SHARED_MARKOV |
                              BM_ECON_EGM_FLAG_FIXED_ITERS;

            st->thr_stride_f = (size_t)(2ull * nza + 2ull * na);
            st->b_in0 = (float *)malloc((size_t)na * 4u);
            st->b_in1 = (float *)malloc((size_t)nz * 4u);
            st->b_in2 = (float *)malloc((size_t)nz * nz * 4u);
            st->b_in3 = (float *)malloc((size_t)B * 16u);
            st->b_out0 = (float *)malloc((size_t)bza * 4u);
            st->b_out1 = (float *)malloc((size_t)bza * 4u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_evs_sh((uint64_t)na * 4ull);
            st->m_in1 = new_evs_sh((uint64_t)nz * 4ull);
            st->m_in2 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->m_in3 = new_evs_sh((uint64_t)B * 16ull);
            st->m_out0 = new_evs_sh(bza * 4ull);
            st->m_out1 = new_evs_sh(bza * 4ull);
            st->mg_in0 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->mg_in1 = new_evs_sh((uint64_t)na * 4ull);
            st->mg_in2 = new_evs_sh((uint64_t)B * nz * 4ull);
            st->mg_in3 = new_evs_sh((uint64_t)B * 4ull);
            st->mg_in4 = new_evs_sh((uint64_t)B * 4ull);
            st->mg_in5 = new_evs_sh(bza * 4ull);
            st->mg_a0 = new_evs_sh(bza * 4ull);
            st->mg_a1 = new_evs_sh(bza * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->w0 || !st->m_in0 ||
                !st->m_in1 || !st->m_in2 || !st->m_in3 || !st->m_out0 ||
                !st->m_out1 || !st->mg_in0 || !st->mg_in1 || !st->mg_in2 ||
                !st->mg_in3 || !st->mg_in4 || !st->mg_in5 || !st->mg_a0 ||
                !st->mg_a1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            evs_curved_grid(na, 0.0, 40.0, 1.8, st->b_in0);
            evs_rouwenhorst(nz, 0.90, 0.25, st->b_in1, st->b_in2);
            float *mg_y = (float *)st->mg_in2.contents;
            float *mg_br = (float *)st->mg_in3.contents;
            float *mg_r = (float *)st->mg_in4.contents;
            float *mg_ci = (float *)st->mg_in5.contents;
            float a_min = st->b_in0[0];
            for (uint32_t b = 0u; b < B; b++) {
                float beta = 0.94f + 0.002f * (float)(b & 7u);
                float r = 0.024f + 0.002f * (float)(b & 3u);
                float w = 1.0f + 0.05f * (float)(b & 3u);
                float R = 1.0f + r;
                st->b_in3[b * 4u + 0u] = beta;
                st->b_in3[b * 4u + 1u] = 2.0f;
                st->b_in3[b * 4u + 2u] = r;
                st->b_in3[b * 4u + 3u] = w;
                mg_br[b] = beta * R;
                mg_r[b] = R;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    float y = w * st->b_in1[iz];
                    mg_y[(size_t)b * nz + iz] = y;
                    for (uint32_t i = 0u; i < na; i++) {
                        float avail = R * st->b_in0[i] + y - a_min;
                        float c0 = 0.05f * R * (st->b_in0[i] - a_min) + 0.5f * (r * a_min + y);
                        if (c0 > avail) c0 = avail;
                        if (c0 < 1e-6f) c0 = 1e-6f;
                        mg_ci[(size_t)b * nza + iz * na + i] = c0;
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)na * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nz * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 16u);
            memcpy(st->mg_in0.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->mg_in1.contents, st->b_in0, (size_t)na * 4u);
            build_egm_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bza * 4u);
            float *rtmp = (float *)malloc((size_t)bza * 4u);
            if (!ref0 || !rtmp) {
                free(ref0); free(rtmp);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_egm_f32(st->b_in0, st->b_in1, st->b_in2, st->b_in3,
                                     NULL, ref0, rtmp, NULL, &st->p_egm, NULL);
            free(rtmp);
            if (ms != BM_OK) {
                free(ref0);
                snprintf(message, message_size, "egm cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(bza * 2ull + (uint64_t)B * 4ull) * 4.0;
            flops = (double)st->p_egm.max_iters * (double)bza * (2.0 * (double)nz + 20.0);
            cands[ncands++] = EC_VFORCE;
            cands[ncands++] = EC_GCD10;
            cands[ncands++] = EC_MG_EX1; cands[ncands++] = EC_MG_EX1_EV;
            cands[ncands++] = EC_MG_EX0; cands[ncands++] = EC_MG_EX0_EV;
            cands[ncands++] = EC_MG_L1;  cands[ncands++] = EC_MG_L1_EV;
            cands[ncands++] = EC_MG_L0;  cands[ncands++] = EC_MG_L0_EV;
        } else if (st->kind == EVS_AIYAGARI) {
            uint32_t B = (uint32_t)request->dims[0],
                     na = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2];
            if (B > BM_ECON_AIYAGARI_MAX_BATCH || na < BM_ECON_AIYAGARI_MIN_A ||
                na > BM_ECON_AIYAGARI_MAX_A || nz > BM_ECON_AIYAGARI_MAX_Z) {
                snprintf(message, message_size, "aiyagari dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nza = (uint64_t)nz * na, bza = (uint64_t)B * nza;
            if (bza * 4ull > (uint64_t)UINT32_MAX ||
                bza * 4ull * 10ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "aiyagari exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_aiy, 0, sizeof st->p_aiy);
            st->p_aiy.batch = B; st->p_aiy.n_a = na; st->p_aiy.n_z = nz;
            st->p_aiy.mode = BM_ECON_AIYAGARI_EQUILIBRIUM;
            st->p_aiy.max_ge_iters = 16u;
            st->p_aiy.max_egm_iters = 180u;
            st->p_aiy.max_dist_iters = 600u;
            st->p_aiy.tol_ge = 1e-4f;
            st->p_aiy.tol_egm = 1e-6f;
            st->p_aiy.tol_dist = 1e-6f;
            st->p_aiy.flags = BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV;

            st->thr_stride_f = (size_t)(6ull * nza + 2ull * na);
            st->thr_stride_u = (size_t)nza;
            st->b_in0 = (float *)malloc((size_t)na * 4u);
            st->b_in1 = (float *)malloc((size_t)nz * 4u);
            st->b_in2 = (float *)malloc((size_t)nz * nz * 4u);
            st->b_in3 = (float *)malloc((size_t)B * 20u);
            st->b_out0 = (float *)malloc((size_t)bza * 4u);
            st->b_out1 = (float *)malloc((size_t)B * 16u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->wu0 = (uint32_t *)malloc((size_t)EVS_PARTS * st->thr_stride_u * 4u);
            st->m_in0 = new_evs_sh((uint64_t)na * 4ull);
            st->m_in1 = new_evs_sh((uint64_t)nz * 4ull);
            st->m_in2 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->m_in3 = new_evs_sh((uint64_t)B * 20ull);
            st->m_out0 = new_evs_sh(bza * 4ull);
            st->m_out1 = new_evs_sh((uint64_t)B * 16ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->w0 || !st->wu0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            evs_curved_grid(na, 0.0, 50.0, 2.0, st->b_in0);
            evs_rouwenhorst(nz, 0.90, 0.25, st->b_in1, st->b_in2);
            for (uint32_t b = 0u; b < B; b++) {
                st->b_in3[b * 5u + 0u] = 0.95f + 0.002f * (float)(b & 3u);
                st->b_in3[b * 5u + 1u] = 1.5f + 0.5f * (float)(b % 3u);
                st->b_in3[b * 5u + 2u] = 0.36f;
                st->b_in3[b * 5u + 3u] = 0.08f;
                st->b_in3[b * 5u + 4u] = 1.0f + 0.04f * (float)(b & 3u);
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)na * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nz * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 20u);

            ref0 = (float *)malloc((size_t)bza * 4u);
            ref1 = (float *)malloc((size_t)B * 16u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_aiyagari_f32(st->b_in0, st->b_in1, st->b_in2,
                                          st->b_in3, NULL, ref0, NULL, NULL,
                                          ref1, NULL, &st->p_aiy, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "aiyagari cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(bza + (uint64_t)B * 9ull) * 4.0;
            flops = (double)bza * 6000.0;
            cands[ncands++] = EC_VFORCE;
            cands[ncands++] = EC_GCD10;
        } else if (st->kind == EVS_DSGE_QZ) {
            uint32_t B = (uint32_t)request->dims[0],
                     N = (uint32_t)request->dims[1];
            if (B > BM_ECON_DSGE_MAX_BATCH || N < BM_ECON_DSGE_MIN_VARS ||
                N > BM_ECON_DSGE_MAX_VARS) {
                snprintf(message, message_size, "dsge dims out of limits");
                return BM_ERR_RANGE;
            }
            uint32_t n1 = N / 2u, ns = n1 < 4u ? n1 : 4u, H = 16u;
            uint64_t bn2 = (uint64_t)B * N * N, bnns = (uint64_t)B * N * ns;
            if (bnns * H * 4ull > (uint64_t)UINT32_MAX ||
                (bn2 * 8ull + bnns * (H + 2ull) * 2ull) * 4ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "dsge exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_dsge, 0, sizeof st->p_dsge);
            st->p_dsge.batch = B; st->p_dsge.n_vars = N;
            st->p_dsge.n_predet = n1; st->p_dsge.n_shocks = ns;
            st->p_dsge.irf_horizon = H; st->p_dsge.qz_cutoff = 1.0f;

            st->thr_stride_f = (size_t)(16u * N * N + 24u * N + 64u);
            st->b_in0 = (float *)malloc((size_t)bn2 * 4u);
            st->b_in1 = (float *)malloc((size_t)bn2 * 4u);
            st->b_in2 = (float *)malloc((size_t)bnns * 4u);
            st->b_out0 = (float *)malloc((size_t)bn2 * 4u);
            st->b_out1 = (float *)malloc((size_t)bnns * 4u);
            st->b_out2 = (float *)malloc((size_t)bnns * H * 4u);
            st->b_out3 = (float *)malloc((size_t)bn2 * 4u);
            st->b_uout0 = (uint32_t *)malloc((size_t)B * 4u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_evs_sh(bn2 * 4ull);
            st->m_in1 = new_evs_sh(bn2 * 4ull);
            st->m_in2 = new_evs_sh(bnns * 4ull);
            st->m_in3 = new_evs_sh(bn2 * 4ull); // cov_out
            st->m_out0 = new_evs_sh(bn2 * 4ull);
            st->m_out1 = new_evs_sh(bnns * 4ull);
            st->m_out2 = new_evs_sh((uint64_t)B * 4ull); // bk_out
            st->m_out3 = new_evs_sh(bnns * H * 4ull); // irf_out
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->b_out1 || !st->b_out2 || !st->b_out3 || !st->b_uout0 ||
                !st->w0 || !st->m_in0 || !st->m_in1 || !st->m_in2 ||
                !st->m_in3 || !st->m_out0 || !st->m_out1 || !st->m_out2 ||
                !st->m_out3) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                evs_dsge_pencil(N, n1, ns, &seed, st->b_in0 + (size_t)b * N * N,
                                st->b_in1 + (size_t)b * N * N,
                                st->b_in2 + (size_t)b * N * ns);
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bn2 * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)bn2 * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)bnns * 4u);

            ref0 = (float *)malloc((size_t)bn2 * 4u);
            ref1 = (float *)malloc((size_t)bnns * 4u);
            ref2 = (float *)malloc((size_t)bnns * H * 4u);
            ref3 = (float *)malloc((size_t)bn2 * 4u);
            uint32_t *rbk = (uint32_t *)malloc((size_t)B * 4u);
            if (!ref0 || !ref1 || !ref2 || !ref3 || !rbk) {
                free(ref0); free(ref1); free(ref2); free(ref3); free(rbk);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_dsge_qz_f32(st->b_in0, st->b_in1, st->b_in2, ref0,
                                         ref1, rbk, ref2, ref3, NULL,
                                         &st->p_dsge, NULL);
            free(rbk);
            if (ms != BM_OK) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                snprintf(message, message_size, "dsge cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(bn2 * 4ull + bnns * (H + 2ull)) * 4.0;
            flops = (double)B * (60.0 * (double)N * N * N + 2.0 * (double)H * N * n1 * ns);
            cands[ncands++] = EC_LAPACK;
            cands[ncands++] = EC_GCD10;
        } else if (st->kind == EVS_MFG_HJB) {
            uint32_t B = (uint32_t)request->dims[0],
                     na = (uint32_t)request->dims[1],
                     nz = (uint32_t)request->dims[2];
            if (B > BM_ECON_MFG_MAX_BATCH || na < BM_ECON_MFG_MIN_A ||
                na > BM_ECON_MFG_MAX_A || nz > BM_ECON_MFG_MAX_Z) {
                snprintf(message, message_size, "mfg dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t nza = (uint64_t)nz * na, bza = (uint64_t)B * nza;
            if (bza * 4ull > (uint64_t)UINT32_MAX ||
                bza * 4ull * 16ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "mfg exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_mfg, 0, sizeof st->p_mfg);
            st->p_mfg.batch = B; st->p_mfg.n_a = na; st->p_mfg.n_z = nz;
            st->p_mfg.max_hjb_iters = 20u; st->p_mfg.max_kfe_iters = 60u;
            st->p_mfg.dt_hjb = 100.0f; st->p_mfg.dt_kfe = 50.0f;
            st->p_mfg.tol_hjb = 1e-6f; st->p_mfg.tol_kfe = 1e-6f;
            st->p_mfg.flags = BM_ECON_MFG_FLAG_SHARED_MARKOV |
                              BM_ECON_MFG_FLAG_FIXED_ITERS;

            st->thr_stride_f = (size_t)(2ull * na + 10ull * nza + 4ull * (uint64_t)na * nz * nz + 4ull);
            st->b_in0 = (float *)malloc((size_t)na * 4u);
            st->b_in1 = (float *)malloc((size_t)nz * 4u);
            st->b_in2 = (float *)malloc((size_t)nz * nz * 4u);
            st->b_in3 = (float *)malloc((size_t)B * 16u);
            st->b_out0 = (float *)malloc((size_t)bza * 4u);
            st->b_out1 = (float *)malloc((size_t)bza * 4u);
            st->b_out2 = (float *)malloc((size_t)bza * 4u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_evs_sh((uint64_t)na * 4ull);
            st->m_in1 = new_evs_sh((uint64_t)nz * 4ull);
            st->m_in2 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->m_in3 = new_evs_sh((uint64_t)B * 16ull);
            st->m_out0 = new_evs_sh(bza * 4ull);
            st->m_out1 = new_evs_sh(bza * 4ull);
            st->m_out2 = new_evs_sh(bza * 4ull);
            st->mg_in0 = new_evs_sh(bza * 4ull);
            st->mg_in1 = new_evs_sh(bza * 4ull);
            st->mg_in2 = new_evs_sh((uint64_t)na * 4ull);
            st->mg_in3 = new_evs_sh((uint64_t)na * 4ull);
            st->mg_in4 = new_evs_sh((uint64_t)nz * nz * 4ull);
            st->mg_in5 = new_evs_sh((uint64_t)B * 4ull);
            st->mg_a0 = new_evs_sh(bza * 4ull);
            st->mg_a1 = new_evs_sh(bza * 4ull);
            st->mg_a2 = new_evs_sh(bza * 4ull);
            st->mg_a3 = new_evs_sh(bza * 4ull);
            st->mg_a4 = new_evs_sh(bza * 4ull);
            st->mg_a5 = new_evs_sh(bza * 4ull);
            st->mg_out1 = new_evs_sh(bza * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 ||
                !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->w0 ||
                !st->m_in0 || !st->m_in1 || !st->m_in2 || !st->m_in3 ||
                !st->m_out0 || !st->m_out1 || !st->m_out2 || !st->mg_in0 ||
                !st->mg_in1 || !st->mg_in2 || !st->mg_in3 || !st->mg_in4 ||
                !st->mg_in5 || !st->mg_a0 || !st->mg_a1 || !st->mg_a2 ||
                !st->mg_a3 || !st->mg_a4 || !st->mg_a5 || !st->mg_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            evs_curved_grid(na, 0.0, 20.0, 1.4, st->b_in0);
            for (uint32_t iz = 0u; iz < nz; iz++) {
                st->b_in1[iz] = 0.6f + 1.0f * (float)iz / (float)(nz > 1u ? nz - 1u : 1u);
            }
            evs_poisson_gen(nz, 0.35f, st->b_in2);
            float *mg_vi = (float *)st->mg_in0.contents;
            float *mg_inc = (float *)st->mg_in1.contents;
            float *mg_daf = (float *)st->mg_in2.contents;
            float *mg_dab = (float *)st->mg_in3.contents;
            float *mg_rho = (float *)st->mg_in5.contents;
            for (uint32_t i = 0u; i < na; i++) {
                mg_daf[i] = (i + 1u < na) ? (st->b_in0[i + 1u] - st->b_in0[i]) : (st->b_in0[na - 1u] - st->b_in0[na - 2u]);
                mg_dab[i] = (i > 0u) ? (st->b_in0[i] - st->b_in0[i - 1u]) : (st->b_in0[1] - st->b_in0[0]);
            }
            for (uint32_t b = 0u; b < B; b++) {
                float rho = 0.05f + 0.004f * (float)(b & 7u);
                float r = 0.03f, w = 1.0f + 0.05f * (float)(b & 3u);
                st->b_in3[b * 4u + 0u] = rho;
                st->b_in3[b * 4u + 1u] = 2.0f;
                st->b_in3[b * 4u + 2u] = r;
                st->b_in3[b * 4u + 3u] = w;
                mg_rho[b] = rho;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    for (uint32_t i = 0u; i < na; i++) {
                        float inc = r * st->b_in0[i] + w * st->b_in1[iz];
                        mg_inc[(size_t)b * nza + iz * na + i] = inc;
                        mg_vi[(size_t)b * nza + iz * na + i] = (1.0f - 1.0f / inc) / rho;
                    }
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)na * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)nz * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)nz * nz * 4u);
            memcpy(st->m_in3.contents, st->b_in3, (size_t)B * 16u);
            memcpy(st->mg_in4.contents, st->b_in2, (size_t)nz * nz * 4u);
            build_mfg_mpsgraphs(st);

            ref0 = (float *)malloc((size_t)bza * 4u);
            ref1 = (float *)malloc((size_t)bza * 4u);
            float *ctmp = (float *)malloc((size_t)bza * 4u);
            if (!ref0 || !ref1 || !ctmp) {
                free(ref0); free(ref1); free(ctmp);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_mfg_hjb_f32(st->b_in0, st->b_in1, st->b_in2,
                                         st->b_in3, NULL, ref0, ctmp, ref1,
                                         NULL, NULL, &st->p_mfg, NULL);
            free(ctmp);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "mfg cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(bza * 3ull + (uint64_t)B * 4ull) * 4.0;
            flops = (double)(st->p_mfg.max_hjb_iters + st->p_mfg.max_kfe_iters) *
                    (double)bza * (10.0 * (double)nz * nz + 20.0);
            cands[ncands++] = EC_VDSP;
            cands[ncands++] = EC_GCD10;
            cands[ncands++] = EC_MG_EX1; cands[ncands++] = EC_MG_EX1_EV;
            cands[ncands++] = EC_MG_EX0; cands[ncands++] = EC_MG_EX0_EV;
            cands[ncands++] = EC_MG_L1;  cands[ncands++] = EC_MG_L1_EV;
            cands[ncands++] = EC_MG_L0;  cands[ncands++] = EC_MG_L0_EV;
        } else {
            uint32_t B = (uint32_t)request->dims[0],
                     N = (uint32_t)request->dims[1],
                     H = (uint32_t)request->dims[2];
            if (B > BM_ECON_WALRAS_MAX_BATCH || N < BM_ECON_WALRAS_MIN_GOODS ||
                N > BM_ECON_WALRAS_MAX_GOODS || H > BM_ECON_WALRAS_MAX_HOUSEHOLDS) {
                snprintf(message, message_size, "walras dims out of limits");
                return BM_ERR_RANGE;
            }
            uint64_t bhn = (uint64_t)B * H * N, bn = (uint64_t)B * N;
            if (bhn * 4ull > (uint64_t)UINT32_MAX ||
                bhn * 4ull * 6ull > EVS_MAX_MEM_BYTES) {
                snprintf(message, message_size, "walras exceeds 6 GiB cap");
                return BM_ERR_RANGE;
            }
            memset(&st->p_wal, 0, sizeof st->p_wal);
            st->p_wal.batch = B; st->p_wal.n_goods = N;
            st->p_wal.n_households = H; st->p_wal.max_iters = 40u;
            st->p_wal.tol = 1e-6f;

            st->thr_stride_f = (size_t)((uint64_t)(N - 1u) * (N - 1u) + 12ull * N);
            st->b_in0 = (float *)malloc((size_t)bhn * 4u);
            st->b_in1 = (float *)malloc((size_t)bhn * 4u);
            st->b_in2 = (float *)malloc((size_t)B * H * 4u);
            st->b_out0 = (float *)malloc((size_t)bn * 4u);
            st->b_out1 = (float *)malloc((size_t)bn * 4u);
            st->w0 = (float *)malloc((size_t)EVS_PARTS * st->thr_stride_f * 4u);
            st->m_in0 = new_evs_sh(bhn * 4ull);
            st->m_in1 = new_evs_sh(bhn * 4ull);
            st->m_in2 = new_evs_sh((uint64_t)B * H * 4ull);
            st->m_out0 = new_evs_sh(bn * 4ull);
            st->m_out1 = new_evs_sh(bn * 4ull);
            if (!st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 ||
                !st->b_out1 || !st->w0 || !st->m_in0 || !st->m_in1 ||
                !st->m_in2 || !st->m_out0 || !st->m_out1) {
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t h = 0u; h < H; h++) {
                    double asum = 0.0;
                    for (uint32_t j = 0u; j < N; j++) {
                        float a = 0.25f + 1.5f * evs_u01(&seed);
                        st->b_in0[(size_t)b * H * N + h * N + j] = a;
                        asum += a;
                        st->b_in1[(size_t)b * H * N + h * N + j] = 0.25f + 2.0f * evs_u01(&seed);
                    }
                    for (uint32_t j = 0u; j < N; j++) {
                        st->b_in0[(size_t)b * H * N + h * N + j] =
                            (float)(st->b_in0[(size_t)b * H * N + h * N + j] / asum);
                    }
                    uint32_t k = (b + h) % 3u;
                    st->b_in2[(size_t)b * H + h] =
                        k == 0u ? 1.0f : (k == 1u ? (1.5f + 1.5f * evs_u01(&seed))
                                                  : (0.50f + 0.30f * evs_u01(&seed)));
                }
            }
            memcpy(st->m_in0.contents, st->b_in0, (size_t)bhn * 4u);
            memcpy(st->m_in1.contents, st->b_in1, (size_t)bhn * 4u);
            memcpy(st->m_in2.contents, st->b_in2, (size_t)B * H * 4u);

            ref0 = (float *)malloc((size_t)bn * 4u);
            ref1 = (float *)malloc((size_t)bn * 4u);
            if (!ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "out of memory");
                return BM_ERR_MEMORY;
            }
            ms = bm_cpu_econ_walras_f32(st->b_in0, st->b_in1, st->b_in2, NULL,
                                        ref0, ref1, NULL, &st->p_wal, NULL);
            if (ms != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "walras cpu ref failed (%d)", (int)ms);
                return ms;
            }

            bytes = (double)(2ull * bhn + (uint64_t)B * H + 2ull * bn) * 4.0;
            flops = (double)B * 8.0 * (4.0 * (double)H * N * N + 0.67 * (double)N * N * N);
            cands[ncands++] = EC_LAPACK;
            cands[ncands++] = EC_GCD10;
        }

        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            return ms;
        }
        if (request->corrupt == VS_OURS) corrupt_side(st, VS_OURS, EC_GCD10);
        pair->check_pass[VS_OURS] =
            verify_side(st, VS_OURS, EC_GCD10, ref0, ref1, ref2, ref3,
                        pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        int skip_slow_mpsg = 0;
        char best_chk[160] = "no passing baseline";
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            evs_cand c = cands[ci];
            if (skip_slow_mpsg && evs_is_mpsg(c)) {
                evs_add_trial(pair->trials, sizeof pair->trials,
                              evs_cand_name(c), INFINITY, 0);
                continue;
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            if (evs_is_mpsg(c) && best_pass && verify_ns >= 2000000000ull &&
                (double)verify_ns > 50.0 * best_shown) {
                skip_slow_mpsg = 1;
            }
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                if (request->corrupt == VS_BASE) corrupt_side(st, VS_BASE, c);
                c_pass = verify_side(st, VS_BASE, c, ref0, ref1, ref2, ref3,
                                     c_chk, sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < EVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samp[EVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < EVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) med_ns = evs_median_d(samp, EVS_TRIAL_SAMPLES);
                }
            }
            evs_add_trial(pair->trials, sizeof pair->trials, evs_cand_name(c),
                          med_ns, isfinite(med_ns));
            double sh = isfinite(med_ns) ? evs_shown_4g(med_ns) : INFINITY;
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
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 evs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Warm up adaptive HETERO calibration before timing blocks start
        if (ours_mode == BM_ECON_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 4; w++) {
                if (run_ours_once(st) != BM_OK) break;
            }
        }

        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        pair->state = (__bridge_retained void *)st;
        pair->sample = econ_vs_sample;
        pair->release = econ_vs_release;
        return BM_OK;
    }
}
