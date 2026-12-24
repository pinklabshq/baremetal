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

#include <baremetal/polymer.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define PVS_CPU_THREADS 10u
#define PVS_TRIAL_SAMPLES 3
#define PVS_TRIAL_WARM_NS 15000000ull
#define PVS_SPIN_TIMEOUT_NS 60000000000ull
#define PVS_MAX_CANDS 8
#define PVS_MAX_RAM_BYTES (6ull << 30)
#define PVS_PI 3.14159265358979323846264338327950288
#define PVS_TWO_PI 6.28318530717958647692528676655900577
#define PVS_WCA_RC 1.12246204830937298143

typedef enum pvs_kind {
    PVS_BEADSPRING = 0,
    PVS_SCFT = 1,
    PVS_FLORY = 2,
    PVS_RHEOLOGY = 3,
    PVS_WLC = 4,
    PVS_CONSTITUTIVE = 5,
} pvs_kind;

typedef enum pvs_cand {
    PC_VFORCE_10C = 0,
    PC_VDSP_10C = 1,
    PC_VFORCE_LAPACK_10C = 2,
    PC_VFORCE_CBLAS_10C = 3,
    PC_GCD_10C = 4,
    PC_MPSG_EXL1 = 5,
    PC_MPSG_EXL0 = 6,
    PC_MPSG_L1 = 7,
    PC_MPSG_L0 = 8,
} pvs_cand;

static id<MTLDevice> g_pvs_dev;
static id<MTLCommandQueue> g_pvs_q;
static id<MTLSharedEvent> g_pvs_ev;
static uint64_t g_pvs_sig;

static bm_status pvs_open_metal(char *message, size_t message_size)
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
    g_pvs_q = q;
    g_pvs_ev = ev;
    return BM_OK;
}

static const char *pvs_cand_name(pvs_cand c)
{
    switch (c) {
    case PC_VFORCE_10C:        return "vforce.10c";
    case PC_VDSP_10C:          return "vdsp.10c";
    case PC_VFORCE_LAPACK_10C: return "vforce.lapack.10c";
    case PC_VFORCE_CBLAS_10C:  return "vforce.cblas.10c";
    case PC_GCD_10C:           return "gcd.10c";
    case PC_MPSG_EXL1:         return "mpsg.exl1";
    case PC_MPSG_EXL0:         return "mpsg.exl0";
    case PC_MPSG_L1:           return "mpsg.l1.ev";
    case PC_MPSG_L0:           return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t pvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double pvs_u01(uint64_t *st)
{
    return ((double)(pvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int pvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double pvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> pvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_pvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_polymer_buf pvs_buf(id<MTLBuffer> b)
{
    return (bm_polymer_buf){(__bridge void *)b, 0u};
}

static inline bm_polymer_buf pvs_null(void)
{
    return (bm_polymer_buf){NULL, 0u};
}

static double pvs_rel_l2(const float *a, const float *b, size_t n)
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

static bm_status pvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_pvs_sig;
    [mcb encodeSignalEvent:g_pvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_pvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > PVS_SPIN_TIMEOUT_NS) {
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

typedef struct pvs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} pvs_mps_bundle;

typedef struct pvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} pvs_mps_args;

static void pvs_mps_bundle_clear(pvs_mps_bundle *b)
{
    b->g = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->feed_order = nil;
    b->target_order = nil;
}

static void pvs_mps_args_clear(pvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int pvs_bundle_compile(pvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    pvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_pvs_dev];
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
        pvs_mps_bundle_clear(b);
        return 0;
    }
    return (b->ex_l1 != nil && b->ex_l0 != nil);
}

static void pvs_args_bind(pvs_mps_args *a, const pvs_mps_bundle *b,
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

static void pvs_bundle_encode(MPSCommandBuffer *mcb, const pvs_mps_bundle *b,
                              const pvs_mps_args *a, pvs_cand cand)
{
    if (cand == PC_MPSG_EXL1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else if (cand == PC_MPSG_EXL0) {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    } else if (cand == PC_MPSG_L1) {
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

typedef struct pvs_state {
    pvs_kind kind;
    bm_gpu_polymer *ctx;
    pvs_cand best_cand;

    bm_polymer_beadspring_params bs_p;
    bm_polymer_scft_params sc_p;
    bm_polymer_flory_params fl_p;
    bm_polymer_rheology_params rh_p;
    bm_polymer_wlc_params wl_p;
    bm_polymer_constitutive_params co_p;

    id<MTLBuffer> in0, in1, in2;
    id<MTLBuffer> o0, o1, o2, o3, o4;
    id<MTLBuffer> b0, b1, b2, b3, b4;

    float *ref0, *ref1, *ref2, *ref3, *ref4;
    size_t ref0_n, ref1_n, ref2_n, ref3_n, ref4_n;

    // Preallocated zero-malloc baseline scratch
    float *bs_scratch;        // [PVS_CPU_THREADS, nb * 3] forces
    int *bs_cell_head;        // [PVS_CPU_THREADS, 512]
    int *bs_cell_next;        // [PVS_CPU_THREADS, nb]
    id<MTLBuffer> bs_noise;   // [n_steps, nc, nb, 3] for MPSGraph
    id<MTLBuffer> bs_p_tmp;   // ping-pong pos for MPSGraph
    id<MTLBuffer> bs_v_tmp;   // ping-pong vel for MPSGraph

    uint32_t sc_na, sc_nb;
    float *sc_qtraj, *sc_qd0, *sc_qd1, *sc_exp_a, *sc_exp_b;
    float *sc_kern_a, *sc_kern_b, *sc_wp, *sc_wm, *sc_dp, *sc_dm, *sc_hist;
    float *sc_fft_re, *sc_fft_im;
    float *sc_tw_x_re, *sc_tw_x_im, *sc_tw_y_re, *sc_tw_y_im;
    FFTSetup sc_vdsp_setup;
    vDSP_Length sc_log2x, sc_log2y;
    id<MTLBuffer> sc_m_q0, sc_m_q1, sc_m_expa, sc_m_expb;
    id<MTLBuffer> sc_m_ka, sc_m_kb;

    id<MTLBuffer> rh_m_g, rh_m_t, rh_m_it; // [S, M] for MPSGraph & cblas
    float *rh_tmp_buf; // [PVS_CPU_THREADS, nf * 4]

    int has_mps;
    pvs_mps_bundle mb0;
    pvs_mps_bundle mb1;
    pvs_mps_args ma0;
    pvs_mps_args ma1;
} pvs_state;

static void pvs_release(void *raw)
{
    pvs_state *s = (pvs_state *)raw;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_polymer_free(s->ctx);
    pvs_mps_args_clear(&s->ma0);
    pvs_mps_args_clear(&s->ma1);
    pvs_mps_bundle_clear(&s->mb0);
    pvs_mps_bundle_clear(&s->mb1);
    s->in0 = nil; s->in1 = nil; s->in2 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil; s->o3 = nil; s->o4 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil; s->b3 = nil; s->b4 = nil;
    s->bs_noise = nil; s->bs_p_tmp = nil; s->bs_v_tmp = nil;
    s->sc_m_q0 = nil; s->sc_m_q1 = nil; s->sc_m_expa = nil; s->sc_m_expb = nil;
    s->sc_m_ka = nil; s->sc_m_kb = nil;
    s->rh_m_g = nil; s->rh_m_t = nil; s->rh_m_it = nil;
    free(s->ref0); free(s->ref1); free(s->ref2); free(s->ref3); free(s->ref4);
    free(s->bs_scratch); free(s->bs_cell_head); free(s->bs_cell_next);
    free(s->sc_qtraj); free(s->sc_qd0); free(s->sc_qd1);
    free(s->sc_exp_a); free(s->sc_exp_b);
    free(s->sc_kern_a); free(s->sc_kern_b);
    free(s->sc_wp); free(s->sc_wm); free(s->sc_dp); free(s->sc_dm);
    free(s->sc_hist); free(s->sc_fft_re); free(s->sc_fft_im);
    free(s->sc_tw_x_re); free(s->sc_tw_x_im);
    free(s->sc_tw_y_re); free(s->sc_tw_y_im);
    if (s->sc_vdsp_setup != NULL) vDSP_destroy_fftsetup(s->sc_vdsp_setup);
    free(s->rh_tmp_buf);
    free(s);
}

// ---------------------------------------------------------------------------
// Pillar 1 Independent Baselines: Kremer-Grest Bead-Spring MD
// (ZERO calls to libbaremetal!)
// ---------------------------------------------------------------------------

static inline void pvs_philox_gauss3(uint32_t ch, uint32_t bd, uint32_t st,
                                     uint64_t seed, float g[3])
{
    uint32_t c0 = ch, c1 = bd, c2 = st, c3 = 0u;
    uint32_t k0 = (uint32_t)seed, k1 = (uint32_t)(seed >> 32);
    for (int it = 0; it < 10; it++) {
        uint64_t a0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t a1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t nc0 = (uint32_t)(a1 >> 32) ^ c1 ^ k0;
        uint32_t nc1 = (uint32_t)a1;
        uint32_t nc2 = (uint32_t)(a0 >> 32) ^ c3 ^ k1;
        uint32_t nc3 = (uint32_t)a0;
        c0 = nc0; c1 = nc1; c2 = nc2; c3 = nc3;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    const float sc = 5.9604644775390625e-8f;
    float u0 = ((float)(c0 >> 8) + 0.5f) * sc;
    float u1 = ((float)(c1 >> 8) + 0.5f) * sc;
    float u2 = ((float)(c2 >> 8) + 0.5f) * sc;
    float u3 = ((float)(c3 >> 8) + 0.5f) * sc;
    float r0 = sqrtf(-2.0f * logf(u0)), a0 = (float)PVS_TWO_PI * u1;
    float r1 = sqrtf(-2.0f * logf(u2)), a1 = (float)PVS_TWO_PI * u3;
    g[0] = r0 * cosf(a0);
    g[1] = r0 * sinf(a0);
    g[2] = r1 * cosf(a1);
}

static void pvs_bs_eval_forces(const float *pos, float *frc, uint32_t nb,
                               const bm_polymer_beadspring_params *par,
                               int *head, int *next, int use_vforce,
                               float *u_pot_out, float *u_bond_out,
                               float vir_out[6])
{
    memset(frc, 0, (size_t)nb * 3u * sizeof(float));
    double u_bond = 0.0, u_wca = 0.0;
    double vir[6] = {0};

    // Bonded FENE
    const float kf = par->k_fene, r02 = par->r0_fene * par->r0_fene;
    if (kf > 0.0f) {
        if (use_vforce && nb <= 512u) {
            float den[512], ln_den[512], dxv[512], dyv[512], dzv[512];
            int n_bonds = (int)(nb - 1u);
            for (int i = 0; i < n_bonds; i++) {
                float dx = pos[i * 3 + 0] - pos[(i + 1) * 3 + 0];
                float dy = pos[i * 3 + 1] - pos[(i + 1) * 3 + 1];
                float dz = pos[i * 3 + 2] - pos[(i + 1) * 3 + 2];
                dxv[i] = dx; dyv[i] = dy; dzv[i] = dz;
                den[i] = 1.0f - (dx * dx + dy * dy + dz * dz) / r02;
            }
            vvlogf(ln_den, den, &n_bonds);
            for (int i = 0; i < n_bonds; i++) {
                u_bond += -0.5 * (double)kf * (double)r02 * (double)ln_den[i];
                float fsc = -kf / den[i];
                float fx = fsc * dxv[i], fy = fsc * dyv[i], fz = fsc * dzv[i];
                frc[i * 3 + 0] += fx; frc[i * 3 + 1] += fy; frc[i * 3 + 2] += fz;
                frc[(i + 1) * 3 + 0] -= fx; frc[(i + 1) * 3 + 1] -= fy; frc[(i + 1) * 3 + 2] -= fz;
                vir[0] += dxv[i] * fx; vir[1] += dyv[i] * fy; vir[2] += dzv[i] * fz;
                vir[3] += dxv[i] * fy; vir[4] += dxv[i] * fz; vir[5] += dyv[i] * fz;
            }
        } else {
            for (uint32_t i = 0u; i + 1u < nb; i++) {
                float dx = pos[i * 3u + 0u] - pos[(i + 1u) * 3u + 0u];
                float dy = pos[i * 3u + 1u] - pos[(i + 1u) * 3u + 1u];
                float dz = pos[i * 3u + 2u] - pos[(i + 1u) * 3u + 2u];
                float r2 = dx * dx + dy * dy + dz * dz;
                float denom = 1.0f - r2 / r02;
                u_bond += -0.5 * (double)kf * (double)r02 * (double)logf(denom);
                float fsc = -kf / denom;
                float fx = fsc * dx, fy = fsc * dy, fz = fsc * dz;
                frc[i * 3u + 0u] += fx; frc[i * 3u + 1u] += fy; frc[i * 3u + 2u] += fz;
                frc[(i + 1u) * 3u + 0u] -= fx; frc[(i + 1u) * 3u + 1u] -= fy; frc[(i + 1u) * 3u + 2u] -= fz;
                vir[0] += dx * fx; vir[1] += dy * fy; vir[2] += dz * fz;
                vir[3] += dx * fy; vir[4] += dx * fz; vir[5] += dy * fz;
            }
        }
    }

    // Kratky-Porod bending
    if (par->kappa_bend > 0.0f && nb >= 3u) {
        const float kap = par->kappa_bend;
        for (uint32_t i = 1u; i + 1u < nb; i++) {
            float ux = pos[i * 3u + 0u] - pos[(i - 1u) * 3u + 0u];
            float uy = pos[i * 3u + 1u] - pos[(i - 1u) * 3u + 1u];
            float uz = pos[i * 3u + 2u] - pos[(i - 1u) * 3u + 2u];
            float vx = pos[(i + 1u) * 3u + 0u] - pos[i * 3u + 0u];
            float vy = pos[(i + 1u) * 3u + 1u] - pos[i * 3u + 1u];
            float vz = pos[(i + 1u) * 3u + 2u] - pos[i * 3u + 2u];
            float a = sqrtf(ux * ux + uy * uy + uz * uz);
            float b = sqrtf(vx * vx + vy * vy + vz * vz);
            float uhx = ux / a, uhy = uy / a, uhz = uz / a;
            float vhx = vx / b, vhy = vy / b, vhz = vz / b;
            float ct = uhx * vhx + uhy * vhy + uhz * vhz;
            if (ct > 1.0f) ct = 1.0f;
            if (ct < -1.0f) ct = -1.0f;
            u_bond += (double)kap * (double)(1.0f - ct);
            float ka = kap / a, kb = kap / b;
            float gux = ka * (vhx - ct * uhx), guy = ka * (vhy - ct * uhy), guz = ka * (vhz - ct * uhz);
            float gvx = kb * (uhx - ct * vhx), gvy = kb * (uhy - ct * vhy), gvz = kb * (uhz - ct * vhz);
            frc[(i - 1u) * 3u + 0u] -= gux; frc[(i - 1u) * 3u + 1u] -= guy; frc[(i - 1u) * 3u + 2u] -= guz;
            frc[i * 3u + 0u] += gux - gvx; frc[i * 3u + 1u] += guy - gvy; frc[i * 3u + 2u] += guz - gvz;
            frc[(i + 1u) * 3u + 0u] += gvx; frc[(i + 1u) * 3u + 1u] += gvy; frc[(i + 1u) * 3u + 2u] += gvz;
            vir[0] += ux * gux + vx * gvx; vir[1] += uy * guy + vy * gvy; vir[2] += uz * guz + vz * gvz;
            vir[3] += ux * guy + vx * gvy; vir[4] += ux * guz + vx * gvz; vir[5] += uy * guz + vy * gvz;
        }
    }

    // Periodic cell-list WCA
    if (par->eps_wca > 0.0f) {
        const float eps = par->eps_wca, sig2 = par->sigma_wca * par->sigma_wca;
        const float rc = (float)PVS_WCA_RC * par->sigma_wca, rc2 = rc * rc;
        const float box = par->box_len, inv_box = box > 0.0f ? (1.0f / box) : 0.0f;
        uint32_t mc = box > 0.0f ? (uint32_t)floorf(box / rc) : 1u;
        if (mc < 1u) mc = 1u;
        if (mc > 8u) mc = 8u;
        const uint32_t ncells = mc * mc * mc;
        const float cs = (float)mc * inv_box;
        if (box > 0.0f) {
            for (uint32_t c = 0u; c < ncells; c++) head[c] = -1;
            for (uint32_t i = 0u; i < nb; i++) {
                float wx = pos[i * 3u + 0u] - box * floorf(pos[i * 3u + 0u] * inv_box);
                float wy = pos[i * 3u + 1u] - box * floorf(pos[i * 3u + 1u] * inv_box);
                float wz = pos[i * 3u + 2u] - box * floorf(pos[i * 3u + 2u] * inv_box);
                int cx = (int)floorf(wx * cs), cy = (int)floorf(wy * cs), cz = (int)floorf(wz * cs);
                if (cx < 0) cx = 0;
                if (cx >= (int)mc) cx = (int)mc - 1;
                if (cy < 0) cy = 0;
                if (cy >= (int)mc) cy = (int)mc - 1;
                if (cz < 0) cz = 0;
                if (cz >= (int)mc) cz = (int)mc - 1;
                uint32_t cid = ((uint32_t)cz * mc + (uint32_t)cy) * mc + (uint32_t)cx;
                next[i] = head[cid]; head[cid] = (int)i;
            }
            const int dlo = (mc >= 3u) ? -1 : 0, dhi = (mc == 1u) ? 0 : 1;
            for (uint32_t i = 0u; i < nb; i++) {
                float px = pos[i * 3u + 0u], py = pos[i * 3u + 1u], pz = pos[i * 3u + 2u];
                float wx = px - box * floorf(px * inv_box);
                float wy = py - box * floorf(py * inv_box);
                float wz = pz - box * floorf(pz * inv_box);
                int cx = (int)floorf(wx * cs), cy = (int)floorf(wy * cs), cz = (int)floorf(wz * cs);
                if (cx < 0) cx = 0;
                if (cx >= (int)mc) cx = (int)mc - 1;
                if (cy < 0) cy = 0;
                if (cy >= (int)mc) cy = (int)mc - 1;
                if (cz < 0) cz = 0;
                if (cz >= (int)mc) cz = (int)mc - 1;
                float fxi = 0.0f, fyi = 0.0f, fzi = 0.0f;
                for (int dz = dlo; dz <= dhi; dz++) {
                    int nz = cz + dz; if (nz < 0) nz += (int)mc; else if (nz >= (int)mc) nz -= (int)mc;
                    for (int dy = dlo; dy <= dhi; dy++) {
                        int ny = cy + dy; if (ny < 0) ny += (int)mc; else if (ny >= (int)mc) ny -= (int)mc;
                        for (int dx = dlo; dx <= dhi; dx++) {
                            int nx = cx + dx; if (nx < 0) nx += (int)mc; else if (nx >= (int)mc) nx -= (int)mc;
                            uint32_t cid = ((uint32_t)nz * mc + (uint32_t)ny) * mc + (uint32_t)nx;
                            for (int j = head[cid]; j >= 0; j = next[j]) {
                                if ((uint32_t)j == i) continue;
                                float rx = px - pos[(uint32_t)j * 3u + 0u]; rx -= box * rintf(rx * inv_box);
                                float ry = py - pos[(uint32_t)j * 3u + 1u]; ry -= box * rintf(ry * inv_box);
                                float rz = pz - pos[(uint32_t)j * 3u + 2u]; rz -= box * rintf(rz * inv_box);
                                float r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 < rc2) {
                                    float sr2 = sig2 / r2, sr6 = sr2 * sr2 * sr2, sr12 = sr6 * sr6;
                                    float fsc = (24.0f * eps * (2.0f * sr12 - sr6)) / r2;
                                    float fx = fsc * rx, fy = fsc * ry, fz = fsc * rz;
                                    fxi += fx; fyi += fy; fzi += fz;
                                    u_wca += 0.5 * (double)(4.0f * eps * (sr12 - sr6 + 0.25f));
                                    vir[0] += 0.5 * rx * fx; vir[1] += 0.5 * ry * fy; vir[2] += 0.5 * rz * fz;
                                    vir[3] += 0.5 * rx * fy; vir[4] += 0.5 * rx * fz; vir[5] += 0.5 * ry * fz;
                                }
                            }
                        }
                    }
                }
                frc[i * 3u + 0u] += fxi; frc[i * 3u + 1u] += fyi; frc[i * 3u + 2u] += fzi;
            }
        }
    }
    *u_bond_out = (float)u_bond;
    *u_pot_out = (float)(u_bond + u_wca);
    for (int k = 0; k < 6; k++) vir_out[k] = (float)vir[k];
}

static void pvs_bs_cpu_run(const pvs_state *s, int use_vforce, float *po_all,
                           float *vo_all, float *ob_all)
{
    const bm_polymer_beadspring_params par = s->bs_p;
    const uint32_t nc = par.n_chains, nb = par.n_beads, nst = par.n_steps;
    const float *pi_all = (const float *)s->in0.contents;
    const float *vi_all = (const float *)s->in1.contents;
    const float half_dt = 0.5f * par.dt, half_dt_m = half_dt / par.mass;
    const float c1 = expf(-par.gamma_lang * par.dt);
    const float c2 = sqrtf(fmaxf(0.0f, 1.0f - c1 * c1) * (par.temp_kbt / par.mass));
    const float inv_vol = par.box_len > 0.0f ? (1.0f / (par.box_len * par.box_len * par.box_len)) : 1.0f;
    float *frc_base = s->bs_scratch;
    int *head_base = s->bs_cell_head;
    int *next_base = s->bs_cell_next;

    dispatch_apply(PVS_CPU_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / PVS_CPU_THREADS);
        uint32_t c1_i = (uint32_t)(((uint64_t)nc * (tid + 1u)) / PVS_CPU_THREADS);
        float *frc = frc_base + tid * nb * 3u;
        int *head = head_base + tid * 512u;
        int *next = next_base + tid * nb;
        for (uint32_t ch = c0; ch < c1_i; ch++) {
            float *po = po_all + (size_t)ch * nb * 3u;
            float *vo = vo_all + (size_t)ch * nb * 3u;
            memcpy(po, pi_all + (size_t)ch * nb * 3u, (size_t)nb * 3u * sizeof(float));
            memcpy(vo, vi_all + (size_t)ch * nb * 3u, (size_t)nb * 3u * sizeof(float));
            float up = 0.0f, ub = 0.0f, vir[6] = {0};
            pvs_bs_eval_forces(po, frc, nb, &par, head, next, use_vforce, &up, &ub, vir);
            for (uint32_t st = 0u; st < nst; st++) {
                for (uint32_t i = 0u; i < nb; i++) {
                    float vx = vo[i * 3u + 0u] + half_dt_m * frc[i * 3u + 0u];
                    float vy = vo[i * 3u + 1u] + half_dt_m * frc[i * 3u + 1u];
                    float vz = vo[i * 3u + 2u] + half_dt_m * frc[i * 3u + 2u];
                    float px = po[i * 3u + 0u] + half_dt * vx;
                    float py = po[i * 3u + 1u] + half_dt * vy;
                    float pz = po[i * 3u + 2u] + half_dt * vz;
                    float g[3];
                    pvs_philox_gauss3(ch, i, st, par.seed, g);
                    vx = c1 * vx + c2 * g[0];
                    vy = c1 * vy + c2 * g[1];
                    vz = c1 * vz + c2 * g[2];
                    po[i * 3u + 0u] = px + half_dt * vx;
                    po[i * 3u + 1u] = py + half_dt * vy;
                    po[i * 3u + 2u] = pz + half_dt * vz;
                    vo[i * 3u + 0u] = vx; vo[i * 3u + 1u] = vy; vo[i * 3u + 2u] = vz;
                }
                pvs_bs_eval_forces(po, frc, nb, &par, head, next, use_vforce, &up, &ub, vir);
                for (uint32_t j = 0u; j < nb * 3u; j++) vo[j] += half_dt_m * frc[j];
            }
            double cmx = 0.0, cmy = 0.0, cmz = 0.0, kin = 0.0, kv[6] = {0};
            for (uint32_t i = 0u; i < nb; i++) {
                cmx += po[i * 3u + 0u]; cmy += po[i * 3u + 1u]; cmz += po[i * 3u + 2u];
                double vx = vo[i * 3u + 0u], vy = vo[i * 3u + 1u], vz = vo[i * 3u + 2u];
                kin += 0.5 * par.mass * (vx * vx + vy * vy + vz * vz);
                kv[0] += par.mass * vx * vx; kv[1] += par.mass * vy * vy; kv[2] += par.mass * vz * vz;
                kv[3] += par.mass * vx * vy;
            }
            cmx /= nb; cmy /= nb; cmz /= nb;
            double rg2 = 0.0;
            for (uint32_t i = 0u; i < nb; i++) {
                double dx = po[i * 3u + 0u] - cmx, dy = po[i * 3u + 1u] - cmy, dz = po[i * 3u + 2u] - cmz;
                rg2 += dx * dx + dy * dy + dz * dz;
            }
            rg2 /= nb;
            double ex = po[(nb - 1u) * 3u + 0u] - po[0];
            double ey = po[(nb - 1u) * 3u + 1u] - po[1];
            double ez = po[(nb - 1u) * 3u + 2u] - po[2];
            double re2 = ex * ex + ey * ey + ez * ez;
            float *oo = ob_all + (size_t)ch * 8u;
            oo[0] = (float)re2; oo[1] = (float)rg2;
            oo[2] = (float)(2.0 * kin / (3.0 * nb)); oo[3] = up;
            oo[4] = (float)(kin + up);
            oo[5] = (float)(((kv[0] + vir[0] + kv[1] + vir[1] + kv[2] + vir[2]) * inv_vol) / 3.0);
            oo[6] = (float)((kv[3] + vir[3]) * inv_vol);
            oo[7] = ub;
        }
    });
}

// Single-step MPSGraph FENE + WCA + Bending + BAOAB (ping-ponged in 1 CB)
static MPSGraphTensor *pvs_bs_mps_forces(MPSGraph *g, MPSGraphTensor *pos,
                                         const bm_polymer_beadspring_params *par)
{
    const uint32_t nc = par->n_chains, nb = par->n_beads;
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *neg_one = [g constantWithScalar:-1.0 dataType:MPSDataTypeFloat32];

    // 1. FENE bonds: d = pos[:, 0:nb-1, :] - pos[:, 1:nb, :]
    MPSGraphTensor *p_lo = [g sliceTensor:pos dimension:1 start:0 length:(NSInteger)(nb - 1u) name:nil];
    MPSGraphTensor *p_hi = [g sliceTensor:pos dimension:1 start:1 length:(NSInteger)(nb - 1u) name:nil];
    MPSGraphTensor *d_b = [g subtractionWithPrimaryTensor:p_lo secondaryTensor:p_hi name:nil];
    MPSGraphTensor *r2_b = [g reductionSumWithTensor:[g squareWithTensor:d_b name:nil] axis:2 name:nil];
    MPSGraphTensor *inv_r02 = [g constantWithScalar:(1.0 / ((double)par->r0_fene * par->r0_fene))
                                           dataType:MPSDataTypeFloat32];
    MPSGraphTensor *denom = [g maximumWithPrimaryTensor:[g constantWithScalar:1e-6 dataType:MPSDataTypeFloat32]
                                        secondaryTensor:[g subtractionWithPrimaryTensor:one
                                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:r2_b secondaryTensor:inv_r02 name:nil]
                                                                                   name:nil]
                                                   name:nil];
    MPSGraphTensor *fsc_b = [g divisionWithPrimaryTensor:[g constantWithScalar:-(double)par->k_fene dataType:MPSDataTypeFloat32]
                                         secondaryTensor:denom name:nil];
    MPSGraphTensor *fb = [g multiplicationWithPrimaryTensor:d_b secondaryTensor:fsc_b name:nil];
    MPSGraphTensor *fb_l = [g padTensor:fb withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@0, @0, @0] rightPadding:@[@0, @1, @0]
                          constantValue:0.0 name:nil];
    MPSGraphTensor *fb_r = [g padTensor:[g negativeWithTensor:fb name:nil]
                        withPaddingMode:MPSGraphPaddingModeZero
                            leftPadding:@[@0, @1, @0] rightPadding:@[@0, @0, @0]
                          constantValue:0.0 name:nil];
    MPSGraphTensor *frc = [g additionWithPrimaryTensor:fb_l secondaryTensor:fb_r name:nil];

    // 2. Kratky-Porod 3-bead bending
    if (par->kappa_bend > 0.0f && nb >= 3u) {
        MPSGraphTensor *u = [g negativeWithTensor:[g sliceTensor:d_b dimension:1 start:0 length:(NSInteger)(nb - 2u) name:nil] name:nil];
        MPSGraphTensor *v = [g negativeWithTensor:[g sliceTensor:d_b dimension:1 start:1 length:(NSInteger)(nb - 2u) name:nil] name:nil];
        MPSGraphTensor *na = [g squareRootWithTensor:[g reductionSumWithTensor:[g squareWithTensor:u name:nil] axis:2 name:nil] name:nil];
        MPSGraphTensor *nb_v = [g squareRootWithTensor:[g reductionSumWithTensor:[g squareWithTensor:v name:nil] axis:2 name:nil] name:nil];
        MPSGraphTensor *uh = [g divisionWithPrimaryTensor:u secondaryTensor:na name:nil];
        MPSGraphTensor *vh = [g divisionWithPrimaryTensor:v secondaryTensor:nb_v name:nil];
        MPSGraphTensor *ct = [g clampWithTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:uh secondaryTensor:vh name:nil] axis:2 name:nil]
                                 minValueTensor:neg_one maxValueTensor:one name:nil];
        MPSGraphTensor *kap = [g constantWithScalar:(double)par->kappa_bend dataType:MPSDataTypeFloat32];
        MPSGraphTensor *gu = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:kap secondaryTensor:na name:nil]
                                                secondaryTensor:[g subtractionWithPrimaryTensor:vh
                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:uh name:nil]
                                                                                           name:nil]
                                                           name:nil];
        MPSGraphTensor *gv = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:kap secondaryTensor:nb_v name:nil]
                                                secondaryTensor:[g subtractionWithPrimaryTensor:uh
                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:ct secondaryTensor:vh name:nil]
                                                                                           name:nil]
                                                           name:nil];
        MPSGraphTensor *b0 = [g padTensor:[g negativeWithTensor:gu name:nil] withPaddingMode:MPSGraphPaddingModeZero
                              leftPadding:@[@0, @0, @0] rightPadding:@[@0, @2, @0] constantValue:0.0 name:nil];
        MPSGraphTensor *b1 = [g padTensor:[g subtractionWithPrimaryTensor:gu secondaryTensor:gv name:nil]
                          withPaddingMode:MPSGraphPaddingModeZero
                              leftPadding:@[@0, @1, @0] rightPadding:@[@0, @1, @0] constantValue:0.0 name:nil];
        MPSGraphTensor *b2 = [g padTensor:gv withPaddingMode:MPSGraphPaddingModeZero
                              leftPadding:@[@0, @2, @0] rightPadding:@[@0, @0, @0] constantValue:0.0 name:nil];
        frc = [g additionWithPrimaryTensor:frc secondaryTensor:[g additionWithPrimaryTensor:b0 secondaryTensor:[g additionWithPrimaryTensor:b1 secondaryTensor:b2 name:nil] name:nil] name:nil];
    }

    // 3. Periodic WCA pairwise [B, N, N, 3]
    if (par->eps_wca > 0.0f) {
        MPSGraphTensor *pi = [g reshapeTensor:pos withShape:@[@(nc), @(nb), @1, @3] name:nil];
        MPSGraphTensor *pj = [g reshapeTensor:pos withShape:@[@(nc), @1, @(nb), @3] name:nil];
        MPSGraphTensor *dr = [g subtractionWithPrimaryTensor:pi secondaryTensor:pj name:nil];
        if (par->box_len > 0.0f) {
            MPSGraphTensor *bx = [g constantWithScalar:(double)par->box_len dataType:MPSDataTypeFloat32];
            MPSGraphTensor *ibx = [g constantWithScalar:(1.0 / (double)par->box_len) dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sh = [g rintWithTensor:[g multiplicationWithPrimaryTensor:dr secondaryTensor:ibx name:nil] name:nil];
            dr = [g subtractionWithPrimaryTensor:dr secondaryTensor:[g multiplicationWithPrimaryTensor:sh secondaryTensor:bx name:nil] name:nil];
        }
        MPSGraphTensor *r2 = [g reductionSumWithTensor:[g squareWithTensor:dr name:nil] axis:3 name:nil];
        double rc2 = (PVS_WCA_RC * par->sigma_wca) * (PVS_WCA_RC * par->sigma_wca);
        MPSGraphTensor *m_hi = [g lessThanWithPrimaryTensor:r2
                                            secondaryTensor:[g constantWithScalar:rc2 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *m_lo = [g greaterThanWithPrimaryTensor:r2
                                               secondaryTensor:[g constantWithScalar:1e-8 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *mask = [g logicalANDWithPrimaryTensor:m_hi secondaryTensor:m_lo name:nil];
        MPSGraphTensor *r2s = [g selectWithPredicateTensor:mask truePredicateTensor:r2 falsePredicateTensor:one name:nil];
        MPSGraphTensor *sr2 = [g divisionWithPrimaryTensor:[g constantWithScalar:((double)par->sigma_wca * par->sigma_wca) dataType:MPSDataTypeFloat32]
                                           secondaryTensor:r2s name:nil];
        MPSGraphTensor *sr6 = [g multiplicationWithPrimaryTensor:[g squareWithTensor:sr2 name:nil] secondaryTensor:sr2 name:nil];
        MPSGraphTensor *sr12 = [g squareWithTensor:sr6 name:nil];
        MPSGraphTensor *two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c24 = [g constantWithScalar:(24.0 * (double)par->eps_wca) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *fsc = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c24
                                                                              secondaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two secondaryTensor:sr12 name:nil]
                                                                                                              secondaryTensor:sr6 name:nil]
                                                                                         name:nil]
                                           secondaryTensor:r2s name:nil];
        fsc = [g selectWithPredicateTensor:mask truePredicateTensor:fsc falsePredicateTensor:zero name:nil];
        MPSGraphTensor *fw = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:dr secondaryTensor:fsc name:nil] axis:2 name:nil];
        fw = [g reshapeTensor:fw withShape:@[@(nc), @(nb), @3] name:nil];
        frc = [g additionWithPrimaryTensor:frc secondaryTensor:fw name:nil];
    }
    return frc;
}

static int pvs_build_mps_bs(pvs_state *s)
{
    const bm_polymer_beadspring_params *par = &s->bs_p;
    const uint32_t nc = par->n_chains, nb = par->n_beads;
    if ((uint64_t)nc * nb * nb * 12ull > (1ull << 30)) return 0; // keep pairwise < 1 GiB
    NSArray<NSNumber *> *sh = @[@(nc), @(nb), @3];
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *pos = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"pos"];
    MPSGraphTensor *vel = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"vel"];
    MPSGraphTensor *noi = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"noi"];

    MPSGraphTensor *hdt = [g constantWithScalar:(0.5 * (double)par->dt) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hdtm = [g constantWithScalar:(0.5 * (double)par->dt / (double)par->mass) dataType:MPSDataTypeFloat32];
    double c1v = exp(-(double)par->gamma_lang * (double)par->dt);
    double c2v = sqrt(fmax(0.0, 1.0 - c1v * c1v) * ((double)par->temp_kbt / (double)par->mass));
    MPSGraphTensor *c1 = [g constantWithScalar:c1v dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2 = [g constantWithScalar:c2v dataType:MPSDataTypeFloat32];

    MPSGraphTensor *f0 = pvs_bs_mps_forces(g, pos, par);
    MPSGraphTensor *vh = [g additionWithPrimaryTensor:vel secondaryTensor:[g multiplicationWithPrimaryTensor:hdtm secondaryTensor:f0 name:nil] name:nil];
    MPSGraphTensor *ph = [g additionWithPrimaryTensor:pos secondaryTensor:[g multiplicationWithPrimaryTensor:hdt secondaryTensor:vh name:nil] name:nil];
    MPSGraphTensor *vo_t = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c1 secondaryTensor:vh name:nil]
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:noi name:nil] name:nil];
    MPSGraphTensor *pn = [g additionWithPrimaryTensor:ph secondaryTensor:[g multiplicationWithPrimaryTensor:hdt secondaryTensor:vo_t name:nil] name:nil];
    MPSGraphTensor *f1 = pvs_bs_mps_forces(g, pn, par);
    MPSGraphTensor *vn = [g additionWithPrimaryTensor:vo_t secondaryTensor:[g multiplicationWithPrimaryTensor:hdtm secondaryTensor:f1 name:nil] name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    return pvs_bundle_compile(&s->mb0, g, @[pos, vel, noi], @[st, st, st], @[pn, vn]);
}

static bm_status pvs_bs_mps_run(pvs_state *s, pvs_cand cand)
{
    const bm_polymer_beadspring_params *par = &s->bs_p;
    const uint32_t nc = par->n_chains, nb = par->n_beads, nst = par->n_steps;
    NSArray<NSNumber *> *sh = @[@(nc), @(nb), @3];
    const size_t stride_step = (size_t)nc * nb * 3u * sizeof(float);

    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
    if (mcb == nil) return BM_ERR_METAL;

    id<MTLBuffer> p_cur = s->in0, v_cur = s->in1;
    for (uint32_t st = 0u; st < nst; st++) {
        int is_last = (st + 1u == nst);
        id<MTLBuffer> p_dst = is_last ? s->b0 : ((st & 1u) ? s->b0 : s->bs_p_tmp);
        id<MTLBuffer> v_dst = is_last ? s->b1 : ((st & 1u) ? s->b1 : s->bs_v_tmp);
        MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:p_cur shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_v = [[MPSGraphTensorData alloc] initWithMTLBuffer:v_cur shape:sh dataType:MPSDataTypeFloat32];
        // Slice noise for this step via buffer offset
        NSData *nd = [NSData dataWithBytesNoCopy:(uint8_t *)s->bs_noise.contents + (size_t)st * stride_step
                                          length:stride_step freeWhenDone:NO];
        MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithDevice:[MPSGraphDevice deviceWithMTLDevice:g_pvs_dev]
                                                                         data:nd shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_po = [[MPSGraphTensorData alloc] initWithMTLBuffer:p_dst shape:sh dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_vo = [[MPSGraphTensorData alloc] initWithMTLBuffer:v_dst shape:sh dataType:MPSDataTypeFloat32];
        pvs_mps_args a = {0};
        pvs_args_bind(&a, &s->mb0, @[td_p, td_v, td_n], @[td_po, td_vo]);
        pvs_bundle_encode(mcb, &s->mb0, &a, cand);
        p_cur = p_dst; v_cur = v_dst;
    }
    bm_status res = pvs_wait_mps_cb(mcb);
    if (res != BM_OK) return res;
    // Compute per-chain observables on 10c GCD from final b0/b1
    float *po_all = (float *)s->b0.contents, *vo_all = (float *)s->b1.contents;
    float *ob_all = (float *)s->b2.contents;
    float *frc_base = s->bs_scratch;
    int *head_base = s->bs_cell_head, *next_base = s->bs_cell_next;
    const float inv_vol = par->box_len > 0.0f ? (1.0f / (par->box_len * par->box_len * par->box_len)) : 1.0f;
    bm_polymer_beadspring_params par_c = *par;
    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t c0 = (uint32_t)(((uint64_t)nc * tid) / PVS_CPU_THREADS);
        uint32_t c1_i = (uint32_t)(((uint64_t)nc * (tid + 1u)) / PVS_CPU_THREADS);
        for (uint32_t ch = c0; ch < c1_i; ch++) {
            const float *po = po_all + (size_t)ch * nb * 3u;
            const float *vo = vo_all + (size_t)ch * nb * 3u;
            float up = 0.0f, ub = 0.0f, vir[6] = {0};
            pvs_bs_eval_forces(po, frc_base + tid * nb * 3u, nb, &par_c,
                               head_base + tid * 512u, next_base + tid * nb, 0, &up, &ub, vir);
            double cmx = 0.0, cmy = 0.0, cmz = 0.0, kin = 0.0, kv[4] = {0};
            for (uint32_t i = 0u; i < nb; i++) {
                cmx += po[i * 3u + 0u]; cmy += po[i * 3u + 1u]; cmz += po[i * 3u + 2u];
                double vx = vo[i * 3u + 0u], vy = vo[i * 3u + 1u], vz = vo[i * 3u + 2u];
                kin += 0.5 * par_c.mass * (vx * vx + vy * vy + vz * vz);
                kv[0] += par_c.mass * vx * vx; kv[1] += par_c.mass * vy * vy;
                kv[2] += par_c.mass * vz * vz; kv[3] += par_c.mass * vx * vy;
            }
            cmx /= nb; cmy /= nb; cmz /= nb;
            double rg2 = 0.0;
            for (uint32_t i = 0u; i < nb; i++) {
                double dx = po[i * 3u + 0u] - cmx, dy = po[i * 3u + 1u] - cmy, dz = po[i * 3u + 2u] - cmz;
                rg2 += dx * dx + dy * dy + dz * dz;
            }
            rg2 /= nb;
            double ex = po[(nb - 1u) * 3u + 0u] - po[0], ey = po[(nb - 1u) * 3u + 1u] - po[1], ez = po[(nb - 1u) * 3u + 2u] - po[2];
            float *oo = ob_all + (size_t)ch * 8u;
            oo[0] = (float)(ex * ex + ey * ey + ez * ez); oo[1] = (float)rg2;
            oo[2] = (float)(2.0 * kin / (3.0 * nb)); oo[3] = up;
            oo[4] = (float)(kin + up);
            oo[5] = (float)(((kv[0] + vir[0] + kv[1] + vir[1] + kv[2] + vir[2]) * inv_vol) / 3.0);
            oo[6] = (float)((kv[3] + vir[3]) * inv_vol); oo[7] = ub;
        }
    });
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2 Independent Baselines: 2D Pseudo-Spectral SCFT (MPSGraph FFT / vDSP / GCD)
// ---------------------------------------------------------------------------

static void pvs_fft1d_c2c(float *re, float *im, uint32_t n, int inv,
                          const float *tw_re, const float *tw_im)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    float sgn = inv ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t h = len >> 1, stp = n / len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < h; k++) {
                float wr = tw_re[k * stp], wi = sgn * tw_im[k * stp];
                uint32_t u = i + k, v = u + h;
                float tr = re[v] * wr - im[v] * wi;
                float ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr; im[v] = im[u] - ti;
                re[u] += tr; im[u] += ti;
            }
        }
    }
    if (inv) {
        float sc = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static int pvs_scft_solve_and(int m, const double *A_in, const double *b_in, double *x_out)
{
    double A[64], b[8], tr = 0.0;
    for (int i = 0; i < m; i++) {
        b[i] = b_in[i]; tr += fabs(A_in[i * m + i]);
        for (int j = 0; j < m; j++) A[i * m + j] = A_in[i * m + j];
    }
    double reg = 1e-6 * fmax(tr / m, 1e-12);
    for (int i = 0; i < m; i++) A[i * m + i] += reg;
    for (int k = 0; k < m; k++) {
        int piv = k; double mx = fabs(A[k * m + k]);
        for (int i = k + 1; i < m; i++) if (fabs(A[i * m + k]) > mx) { mx = fabs(A[i * m + k]); piv = i; }
        if (!(mx > 1e-30)) return 0;
        if (piv != k) {
            for (int j = k; j < m; j++) { double t = A[k * m + j]; A[k * m + j] = A[piv * m + j]; A[piv * m + j] = t; }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double inv = 1.0 / A[k * m + k];
        for (int i = k + 1; i < m; i++) {
            double f = A[i * m + k] * inv;
            for (int j = k + 1; j < m; j++) A[i * m + j] -= f * A[k * m + j];
            b[i] -= f * b[k];
        }
    }
    double sx = 0.0;
    for (int i = m - 1; i >= 0; i--) {
        double sm = b[i];
        for (int j = i + 1; j < m; j++) sm -= A[i * m + j] * x_out[j];
        x_out[i] = sm / A[i * m + i];
        if (!isfinite(x_out[i]) || fabs(x_out[i]) > 200.0) return 0;
        sx += x_out[i];
    }
    return sx <= 0.95;
}

static void pvs_scft_step_cpu(pvs_state *s, const float *q_in, float *q_out,
                              const float *exp_w, const float *kern, int use_vdsp)
{
    const uint32_t nx = s->sc_p.nx, ny = s->sc_p.ny;
    const size_t nv = (size_t)nx * ny;
    float *fre = s->sc_fft_re, *fim = s->sc_fft_im;
    if (use_vdsp) {
        vDSP_vmul(q_in, 1, exp_w, 1, fre, 1, nv);
        vDSP_vclr(fim, 1, nv);
        DSPSplitComplex sc = {fre, fim};
        vDSP_fft2d_zip(s->sc_vdsp_setup, &sc, 1, 0, s->sc_log2x, s->sc_log2y, kFFTDirection_Forward);
        vDSP_vmul(fre, 1, kern, 1, fre, 1, nv);
        vDSP_vmul(fim, 1, kern, 1, fim, 1, nv);
        vDSP_fft2d_zip(s->sc_vdsp_setup, &sc, 1, 0, s->sc_log2x, s->sc_log2y, kFFTDirection_Inverse);
        float inv_n = 1.0f / (float)nv;
        vDSP_vsmul(fre, 1, &inv_n, fre, 1, nv);
        vDSP_vmul(fre, 1, exp_w, 1, q_out, 1, nv);
    } else {
        for (size_t i = 0u; i < nv; i++) { fre[i] = q_in[i] * exp_w[i]; fim[i] = 0.0f; }
        const float *txr = s->sc_tw_x_re, *txi = s->sc_tw_x_im;
        const float *tyr = s->sc_tw_y_re, *tyi = s->sc_tw_y_im;
        dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / PVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) pvs_fft1d_c2c(fre + y * nx, fim + y * nx, nx, 0, txr, txi);
        });
        dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
            uint32_t x0 = (uint32_t)(((uint64_t)nx * tid) / PVS_CPU_THREADS);
            uint32_t x1 = (uint32_t)(((uint64_t)nx * (tid + 1u)) / PVS_CPU_THREADS);
            float cr[512], ci[512];
            for (uint32_t x = x0; x < x1; x++) {
                for (uint32_t y = 0u; y < ny; y++) { cr[y] = fre[y * nx + x]; ci[y] = fim[y * nx + x]; }
                pvs_fft1d_c2c(cr, ci, ny, 0, tyr, tyi);
                for (uint32_t y = 0u; y < ny; y++) { cr[y] *= kern[y * nx + x]; ci[y] *= kern[y * nx + x]; }
                pvs_fft1d_c2c(cr, ci, ny, 1, tyr, tyi);
                for (uint32_t y = 0u; y < ny; y++) { fre[y * nx + x] = cr[y]; fim[y * nx + x] = ci[y]; }
            }
        });
        dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
            uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / PVS_CPU_THREADS);
            uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / PVS_CPU_THREADS);
            for (uint32_t y = y0; y < y1; y++) {
                pvs_fft1d_c2c(fre + y * nx, fim + y * nx, nx, 1, txr, txi);
                for (uint32_t x = 0u; x < nx; x++) q_out[y * nx + x] = fre[y * nx + x] * exp_w[y * nx + x];
            }
        });
    }
}

static void pvs_scft_cpu_run(pvs_state *s, int use_vdsp, float *wao, float *wbo,
                             float *pao, float *pbo)
{
    const uint32_t nx = s->sc_p.nx, ny = s->sc_p.ny, ns = s->sc_p.n_s;
    const uint32_t na = s->sc_na, nb = s->sc_nb, am = s->sc_p.anderson_m;
    const size_t nv = (size_t)nx * ny;
    const float dsa = s->sc_p.f_a / (float)na, dsb = (1.0f - s->sc_p.f_a) / (float)nb;
    const float *wai = (const float *)s->in0.contents, *wbi = (const float *)s->in1.contents;
    float *wp = s->sc_wp, *wm = s->sc_wm, *dp = s->sc_dp, *dm = s->sc_dm;
    float *exp_a = s->sc_exp_a, *exp_b = s->sc_exp_b;
    float *qt = s->sc_qtraj, *qd0 = s->sc_qd0, *qd1 = s->sc_qd1, *hist = s->sc_hist;

    for (size_t i = 0u; i < nv; i++) {
        wp[i] = 0.5f * (wai[i] + wbi[i]);
        wm[i] = 0.5f * (wbi[i] - wai[i]);
    }
    uint32_t hc = 0u;
    double prev_rms = INFINITY;
    for (uint32_t it = 0u; it < s->sc_p.n_iters; it++) {
        double mwp = 0.0;
        for (size_t i = 0u; i < nv; i++) mwp += wp[i];
        mwp /= (double)nv;
        for (size_t i = 0u; i < nv; i++) {
            float wae = (wp[i] - (float)mwp) - wm[i];
            float wbe = (wp[i] - (float)mwp) + wm[i];
            exp_a[i] = -0.5f * dsa * wae;
            exp_b[i] = -0.5f * dsb * wbe;
            qt[i] = 1.0f;
        }
        if (use_vdsp) {
            int nvi = (int)nv;
            vvexpf(exp_a, exp_a, &nvi);
            vvexpf(exp_b, exp_b, &nvi);
        } else {
            for (size_t i = 0u; i < nv; i++) { exp_a[i] = expf(exp_a[i]); exp_b[i] = expf(exp_b[i]); }
        }
        for (uint32_t k = 0u; k < na; k++)
            pvs_scft_step_cpu(s, qt + (size_t)k * nv, qt + (size_t)(k + 1u) * nv, exp_a, s->sc_kern_a, use_vdsp);
        for (uint32_t k = na; k < ns; k++)
            pvs_scft_step_cpu(s, qt + (size_t)k * nv, qt + (size_t)(k + 1u) * nv, exp_b, s->sc_kern_b, use_vdsp);
        double qsum = 0.0;
        const float *qend = qt + (size_t)ns * nv;
        for (size_t i = 0u; i < nv; i++) { qsum += qend[i]; qd0[i] = 1.0f; pao[i] = 0.0f; pbo[i] = 0.0f; }
        double Qeff = qsum / (double)nv;
        float *qc = qd0, *qn = qd1;
        for (uint32_t kp = 0u; kp <= ns; kp++) {
            uint32_t k = ns - kp;
            const float *qk = qt + (size_t)k * nv;
            float wa_w = 0.0f, wb_w = 0.0f;
            if (k <= na) wa_w = (dsa / 3.0f) * ((k == 0u || k == na) ? 1.0f : ((k & 1u) ? 4.0f : 2.0f));
            if (k >= na) { uint32_t kb = k - na; wb_w = (dsb / 3.0f) * ((kb == 0u || kb == nb) ? 1.0f : ((kb & 1u) ? 4.0f : 2.0f)); }
            for (size_t i = 0u; i < nv; i++) {
                float pr = qk[i] * qc[i];
                if (wa_w > 0.0f) pao[i] += wa_w * pr;
                if (wb_w > 0.0f) pbo[i] += wb_w * pr;
            }
            if (kp < ns) {
                pvs_scft_step_cpu(s, qc, qn, kp < nb ? exp_b : exp_a, kp < nb ? s->sc_kern_b : s->sc_kern_a, use_vdsp);
                float *t = qc; qc = qn; qn = t;
            }
        }
        float invQ = (float)(1.0 / Qeff);
        double sr2 = 0.0;
        const float hchi = 0.5f * s->sc_p.chi_n;
        for (size_t i = 0u; i < nv; i++) {
            pao[i] *= invQ; pbo[i] *= invQ;
            dp[i] = pao[i] + pbo[i] - 1.0f;
            dm[i] = hchi * (pao[i] - pbo[i]) - wm[i];
            sr2 += (double)dp[i] * dp[i] + (double)dm[i] * dm[i];
        }
        double cur_rms = sqrt(sr2 / (2.0 * (double)nv));
        if (am > 0u && it > 0u && cur_rms > prev_rms) hc = 0u;
        prev_rms = cur_rms;
        double coeff[8] = {0};
        uint32_t m = 0u;
        if (am > 0u && hc > 0u) {
            m = hc < am ? hc : am;
            double U[64] = {0}, rhs[8] = {0};
            for (uint32_t a = 0u; a < m; a++) {
                uint32_t sa = (hc - 1u - a) % am;
                const float *hap = hist + ((size_t)sa * 4u + 2u) * nv, *ham = hist + ((size_t)sa * 4u + 3u) * nv;
                double rv = 0.0;
                for (size_t i = 0u; i < nv; i++) rv += (dp[i] - hap[i]) * dp[i] + (dm[i] - ham[i]) * dm[i];
                rhs[a] = rv;
                for (uint32_t b = a; b < m; b++) {
                    uint32_t sb = (hc - 1u - b) % am;
                    const float *hbp = hist + ((size_t)sb * 4u + 2u) * nv, *hbm = hist + ((size_t)sb * 4u + 3u) * nv;
                    double uv = 0.0;
                    for (size_t i = 0u; i < nv; i++) uv += (dp[i] - hap[i]) * (dp[i] - hbp[i]) + (dm[i] - ham[i]) * (dm[i] - hbm[i]);
                    U[a * m + b] = U[b * m + a] = uv;
                }
            }
            if (!pvs_scft_solve_and((int)m, U, rhs, coeff)) memset(coeff, 0, sizeof coeff);
        }
        uint32_t slot = am > 0u ? (hc % am) : 0u;
        float *hs = hist + (size_t)slot * 4u * nv;
        double n_mwp = 0.0;
        for (size_t i = 0u; i < nv; i++) {
            double wpc = wp[i] - mwp, wmc = wm[i];
            double wpb = wpc, wmb = wmc, dpb = dp[i], dmb = dm[i];
            for (uint32_t a = 0u; a < m; a++) {
                uint32_t sa = (hc - 1u - a) % am;
                const float *h = hist + (size_t)sa * 4u * nv;
                wpb += coeff[a] * (h[0u * nv + i] - wpc);
                wmb += coeff[a] * (h[1u * nv + i] - wmc);
                dpb += coeff[a] * (h[2u * nv + i] - dp[i]);
                dmb += coeff[a] * (h[3u * nv + i] - dm[i]);
            }
            if (am > 0u) {
                hs[0u * nv + i] = (float)wpc; hs[1u * nv + i] = (float)wmc;
                hs[2u * nv + i] = dp[i]; hs[3u * nv + i] = dm[i];
            }
            wp[i] = (float)(wpb + s->sc_p.mix_plus * dpb);
            wm[i] = (float)(wmb + s->sc_p.mix_minus * dmb);
            n_mwp += wp[i];
        }
        if (am > 0u) hc++;
        float sh = (float)(n_mwp / (double)nv);
        for (size_t i = 0u; i < nv; i++) wp[i] -= sh;
    }
    for (size_t i = 0u; i < nv; i++) { wao[i] = wp[i] - wm[i]; wbo[i] = wp[i] + wm[i]; }
}

// MPSGraph 2D FFT SCFT: 1-iteration full BCH forward + backward + Simpson densities in 1 graph!
static int pvs_build_mps_scft(pvs_state *s)
{
    const uint32_t nx = s->sc_p.nx, ny = s->sc_p.ny, nh = (nx >> 1u) + 1u;
    const uint32_t na = s->sc_na, nb = s->sc_nb, ns = s->sc_p.n_s;
    const float dsa = s->sc_p.f_a / (float)na, dsb = (1.0f - s->sc_p.f_a) / (float)nb;
    NSArray<NSNumber *> *sh_r = @[@(ny), @(nx)];
    NSArray<NSNumber *> *sh_h = @[@(ny), @(nh)];

    // Build half-spectrum diffusion kernels
    float *ka_h = (float *)malloc((size_t)ny * nh * sizeof(float));
    float *kb_h = (float *)malloc((size_t)ny * nh * sizeof(float));
    if (!ka_h || !kb_h) { free(ka_h); free(kb_h); return 0; }
    const double dkx = PVS_TWO_PI / (double)s->sc_p.lx, dky = PVS_TWO_PI / (double)s->sc_p.ly;
    for (uint32_t ky = 0u; ky < ny; ky++) {
        int iy = (ky <= (ny >> 1u)) ? (int)ky : (int)ky - (int)ny;
        for (uint32_t kx = 0u; kx < nh; kx++) {
            double k2 = ((double)kx * dkx) * ((double)kx * dkx) + ((double)iy * dky) * ((double)iy * dky);
            ka_h[(size_t)ky * nh + kx] = (float)exp(-(double)dsa * s->sc_p.rg2 * k2);
            kb_h[(size_t)ky * nh + kx] = (float)exp(-(double)dsb * s->sc_p.rg2 * k2);
        }
    }
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *exp_a = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"ea"];
    MPSGraphTensor *exp_b = [g placeholderWithShape:sh_r dataType:MPSDataTypeFloat32 name:@"eb"];
    MPSGraphTensor *KA = [g constantWithData:[NSData dataWithBytes:ka_h length:(size_t)ny * nh * 4u] shape:sh_h dataType:MPSDataTypeFloat32];
    MPSGraphTensor *KB = [g constantWithData:[NSData dataWithBytes:kb_h length:(size_t)ny * nh * 4u] shape:sh_h dataType:MPSDataTypeFloat32];
    free(ka_h); free(kb_h);

    MPSGraphFFTDescriptor *fdf = [MPSGraphFFTDescriptor descriptor];
    fdf.inverse = NO; fdf.scalingMode = MPSGraphFFTScalingModeNone; fdf.roundToOddHermitean = NO;
    MPSGraphFFTDescriptor *fdi = [MPSGraphFFTDescriptor descriptor];
    fdi.inverse = YES; fdi.scalingMode = MPSGraphFFTScalingModeSize; fdi.roundToOddHermitean = NO;
    NSArray<NSNumber *> *axes = @[@0, @1];

    NSMutableArray<MPSGraphTensor *> *qt = [NSMutableArray arrayWithCapacity:ns + 1u];
    MPSGraphTensor *q = [g constantWithScalar:1.0 shape:sh_r dataType:MPSDataTypeFloat32];
    [qt addObject:q];
    for (uint32_t k = 0u; k < ns; k++) {
        MPSGraphTensor *ew = (k < na) ? exp_a : exp_b;
        MPSGraphTensor *kk = (k < na) ? KA : KB;
        MPSGraphTensor *t = [g multiplicationWithPrimaryTensor:q secondaryTensor:ew name:nil];
        MPSGraphTensor *sp = [g realToHermiteanFFTWithTensor:t axes:axes descriptor:fdf name:nil];
        MPSGraphTensor *sr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:sp name:nil] secondaryTensor:kk name:nil];
        MPSGraphTensor *si = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:sp name:nil] secondaryTensor:kk name:nil];
        MPSGraphTensor *hc = [g complexTensorWithRealTensor:sr imaginaryTensor:si name:nil];
        q = [g multiplicationWithPrimaryTensor:[g HermiteanToRealFFTWithTensor:hc axes:axes descriptor:fdi name:nil]
                               secondaryTensor:ew name:nil];
        [qt addObject:q];
    }
    MPSGraphTensor *qeff = [g meanOfTensor:qt[ns] axes:axes name:nil];
    MPSGraphTensor *qd = [g constantWithScalar:1.0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pa = [g constantWithScalar:0.0 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pb = [g constantWithScalar:0.0 shape:sh_r dataType:MPSDataTypeFloat32];
    for (uint32_t kp = 0u; kp <= ns; kp++) {
        uint32_t k = ns - kp;
        MPSGraphTensor *pr = [g multiplicationWithPrimaryTensor:qt[k] secondaryTensor:qd name:nil];
        if (k <= na) {
            double wa_w = ((double)dsa / 3.0) * ((k == 0u || k == na) ? 1.0 : ((k & 1u) ? 4.0 : 2.0));
            pa = [g additionWithPrimaryTensor:pa secondaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:[g constantWithScalar:wa_w dataType:MPSDataTypeFloat32] name:nil] name:nil];
        }
        if (k >= na) {
            uint32_t kb = k - na;
            double wb_w = ((double)dsb / 3.0) * ((kb == 0u || kb == nb) ? 1.0 : ((kb & 1u) ? 4.0 : 2.0));
            pb = [g additionWithPrimaryTensor:pb secondaryTensor:[g multiplicationWithPrimaryTensor:pr secondaryTensor:[g constantWithScalar:wb_w dataType:MPSDataTypeFloat32] name:nil] name:nil];
        }
        if (kp < ns) {
            MPSGraphTensor *ew = (kp < nb) ? exp_b : exp_a;
            MPSGraphTensor *kk = (kp < nb) ? KB : KA;
            MPSGraphTensor *t = [g multiplicationWithPrimaryTensor:qd secondaryTensor:ew name:nil];
            MPSGraphTensor *sp = [g realToHermiteanFFTWithTensor:t axes:axes descriptor:fdf name:nil];
            MPSGraphTensor *sr = [g multiplicationWithPrimaryTensor:[g realPartOfTensor:sp name:nil] secondaryTensor:kk name:nil];
            MPSGraphTensor *si = [g multiplicationWithPrimaryTensor:[g imaginaryPartOfTensor:sp name:nil] secondaryTensor:kk name:nil];
            MPSGraphTensor *hc = [g complexTensorWithRealTensor:sr imaginaryTensor:si name:nil];
            qd = [g multiplicationWithPrimaryTensor:[g HermiteanToRealFFTWithTensor:hc axes:axes descriptor:fdi name:nil]
                                    secondaryTensor:ew name:nil];
        }
    }
    pa = [g divisionWithPrimaryTensor:pa secondaryTensor:qeff name:nil];
    pb = [g divisionWithPrimaryTensor:pb secondaryTensor:qeff name:nil];

    MPSGraphShapedType *st_r = [[MPSGraphShapedType alloc] initWithShape:sh_r dataType:MPSDataTypeFloat32];
    if (!pvs_bundle_compile(&s->mb0, g, @[exp_a, exp_b], @[st_r, st_r], @[pa, pb])) return 0;
    MPSGraphTensorData *t_ea = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->sc_m_expa shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_eb = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->sc_m_expb shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_pa = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh_r dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_pb = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b3 shape:sh_r dataType:MPSDataTypeFloat32];
    pvs_args_bind(&s->ma0, &s->mb0, @[t_ea, t_eb], @[t_pa, t_pb]);
    return 1;
}

static bm_status pvs_scft_mps_run(pvs_state *s, pvs_cand cand)
{
    const uint32_t nx = s->sc_p.nx, ny = s->sc_p.ny, am = s->sc_p.anderson_m;
    const size_t nv = (size_t)nx * ny;
    const float dsa = s->sc_p.f_a / (float)s->sc_na, dsb = (1.0f - s->sc_p.f_a) / (float)s->sc_nb;
    const float *wai = (const float *)s->in0.contents, *wbi = (const float *)s->in1.contents;
    float *wp = s->sc_wp, *wm = s->sc_wm, *dp = s->sc_dp, *dm = s->sc_dm, *hist = s->sc_hist;
    float *ea = (float *)s->sc_m_expa.contents, *eb = (float *)s->sc_m_expb.contents;
    float *pao = (float *)s->b2.contents, *pbo = (float *)s->b3.contents;
    float *wao = (float *)s->b0.contents, *wbo = (float *)s->b1.contents;
    for (size_t i = 0u; i < nv; i++) {
        wp[i] = 0.5f * (wai[i] + wbi[i]);
        wm[i] = 0.5f * (wbi[i] - wai[i]);
    }
    uint32_t hc = 0u;
    double prev_rms = INFINITY;
    for (uint32_t it = 0u; it < s->sc_p.n_iters; it++) {
        double mwp = 0.0;
        for (size_t i = 0u; i < nv; i++) mwp += wp[i];
        mwp /= (double)nv;
        for (size_t i = 0u; i < nv; i++) {
            float wae = (wp[i] - (float)mwp) - wm[i], wbe = (wp[i] - (float)mwp) + wm[i];
            ea[i] = -0.5f * dsa * wae; eb[i] = -0.5f * dsb * wbe;
        }
        int nvi = (int)nv;
        vvexpf(ea, ea, &nvi); vvexpf(eb, eb, &nvi);
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        pvs_bundle_encode(mcb, &s->mb0, &s->ma0, cand);
        bm_status st = pvs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;

        double sr2 = 0.0;
        const float hchi = 0.5f * s->sc_p.chi_n;
        for (size_t i = 0u; i < nv; i++) {
            dp[i] = pao[i] + pbo[i] - 1.0f;
            dm[i] = hchi * (pao[i] - pbo[i]) - wm[i];
            sr2 += (double)dp[i] * dp[i] + (double)dm[i] * dm[i];
        }
        double cur_rms = sqrt(sr2 / (2.0 * (double)nv));
        if (am > 0u && it > 0u && cur_rms > prev_rms) hc = 0u;
        prev_rms = cur_rms;
        double coeff[8] = {0};
        uint32_t m = 0u;
        if (am > 0u && hc > 0u) {
            m = hc < am ? hc : am;
            double U[64] = {0}, rhs[8] = {0};
            for (uint32_t a = 0u; a < m; a++) {
                uint32_t sa = (hc - 1u - a) % am;
                const float *hap = hist + ((size_t)sa * 4u + 2u) * nv, *ham = hist + ((size_t)sa * 4u + 3u) * nv;
                double rv = 0.0;
                for (size_t i = 0u; i < nv; i++) rv += (dp[i] - hap[i]) * dp[i] + (dm[i] - ham[i]) * dm[i];
                rhs[a] = rv;
                for (uint32_t b = a; b < m; b++) {
                    uint32_t sb = (hc - 1u - b) % am;
                    const float *hbp = hist + ((size_t)sb * 4u + 2u) * nv, *hbm = hist + ((size_t)sb * 4u + 3u) * nv;
                    double uv = 0.0;
                    for (size_t i = 0u; i < nv; i++) uv += (dp[i] - hap[i]) * (dp[i] - hbp[i]) + (dm[i] - ham[i]) * (dm[i] - hbm[i]);
                    U[a * m + b] = U[b * m + a] = uv;
                }
            }
            if (!pvs_scft_solve_and((int)m, U, rhs, coeff)) memset(coeff, 0, sizeof coeff);
        }
        uint32_t slot = am > 0u ? (hc % am) : 0u;
        float *hs = hist + (size_t)slot * 4u * nv;
        double n_mwp = 0.0;
        for (size_t i = 0u; i < nv; i++) {
            double wpc = wp[i] - mwp, wmc = wm[i];
            double wpb = wpc, wmb = wmc, dpb = dp[i], dmb = dm[i];
            for (uint32_t a = 0u; a < m; a++) {
                uint32_t sa = (hc - 1u - a) % am;
                const float *h = hist + (size_t)sa * 4u * nv;
                wpb += coeff[a] * (h[0u * nv + i] - wpc); wmb += coeff[a] * (h[1u * nv + i] - wmc);
                dpb += coeff[a] * (h[2u * nv + i] - dp[i]); dmb += coeff[a] * (h[3u * nv + i] - dm[i]);
            }
            if (am > 0u) {
                hs[0u * nv + i] = (float)wpc; hs[1u * nv + i] = (float)wmc;
                hs[2u * nv + i] = dp[i]; hs[3u * nv + i] = dm[i];
            }
            wp[i] = (float)(wpb + s->sc_p.mix_plus * dpb);
            wm[i] = (float)(wmb + s->sc_p.mix_minus * dmb);
            n_mwp += wp[i];
        }
        if (am > 0u) hc++;
        float sh = (float)(n_mwp / (double)nv);
        for (size_t i = 0u; i < nv; i++) wp[i] -= sh;
    }
    for (size_t i = 0u; i < nv; i++) { wao[i] = wp[i] - wm[i]; wbo[i] = wp[i] + wm[i]; }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3 Independent Baselines: Flory-Huggins (vForce+$NEWLAPACK / GCD)
// ---------------------------------------------------------------------------

static void pvs_fh_eval_f(uint32_t m, const float *phi, const float *nch,
                          const float *chi, int use_vforce, float *f_out,
                          float *mu_out, float *pi_osm_out)
{
    float lp[16];
    if (use_vforce) { int mi = (int)m; vvlogf(lp, phi, &mi); }
    else { for (uint32_t i = 0u; i < m; i++) lp[i] = logf(phi[i]); }
    double f_ent = 0.0, f_int = 0.0, pi_lat = 0.0;
    double g[16];
    for (uint32_t i = 0u; i < m; i++) {
        double inv_n = 1.0 / (double)nch[i];
        f_ent += (double)phi[i] * inv_n * (double)lp[i];
        double cp = 0.0;
        for (uint32_t j = 0u; j < m; j++) cp += (double)chi[i * m + j] * (double)phi[j];
        f_int += 0.5 * (double)phi[i] * cp;
        g[i] = (1.0 + (double)lp[i]) * inv_n + cp;
        pi_lat += (double)phi[i] * inv_n;
    }
    pi_lat += f_int;
    *f_out = (float)(f_ent + f_int);
    for (uint32_t i = 0u; i < m; i++) mu_out[i] = (float)(g[i] - pi_lat);
    *pi_osm_out = -mu_out[m - 1u];
}

static void pvs_flory_cpu_run(const pvs_state *s, int use_lapack,
                              float *th_out, float *mu_out)
{
    const uint32_t nb = s->fl_p.n_batches, m = s->fl_p.n_comp, d = m - 1u;
    const uint32_t max_it = s->fl_p.max_iters;
    const float tol = s->fl_p.tol;
    const float *phi_all = (const float *)s->in0.contents;
    const float *nch_all = (const float *)s->in1.contents;
    const float *chi_all = (const float *)s->in2.contents;

    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)nb * tid) / PVS_CPU_THREADS);
        uint32_t b1 = (uint32_t)(((uint64_t)nb * (tid + 1u)) / PVS_CPU_THREADS);
        for (uint32_t b = b0; b < b1; b++) {
            const float *p0 = phi_all + (size_t)b * m;
            const float *nc = nch_all + (size_t)b * m;
            const float *cm = chi_all + (size_t)b * m * m;
            float f1 = 0.0f, pi1 = 0.0f, mu1[16];
            pvs_fh_eval_f(m, p0, nc, cm, use_lapack, &f1, mu1, &pi1);
            memcpy(mu_out + (size_t)b * m, mu1, m * sizeof(float));

            // Reduced (m-1)x(m-1) Hessian & minimum eigenvalue
            float Hred[15 * 15], vmin[15];
            double inv_nm = 1.0 / ((double)nc[d] * (double)p0[d]);
            for (uint32_t i = 0u; i < d; i++) {
                for (uint32_t j = 0u; j < d; j++) {
                    double v = ((i == j) ? (1.0 / ((double)nc[i] * (double)p0[i])) : 0.0) + inv_nm +
                               (double)cm[i * m + j] - (double)cm[i * m + d] - (double)cm[d * m + j];
                    Hred[i * d + j] = (float)v;
                }
            }
            float lmin = 0.0f;
            if (use_lapack && d > 1u) {
                char jobz = 'V', uplo = 'U';
                __LAPACK_int dn = (__LAPACK_int)d, lda = dn, lwork = 512, liwork = 128, info = 0;
                float evals[15], work[512];
                __LAPACK_int iwork[128];
                ssyevd_(&jobz, &uplo, &dn, Hred, &lda, evals, work, &lwork, iwork, &liwork, &info);
                lmin = evals[0];
                for (uint32_t i = 0u; i < d; i++) vmin[i] = Hred[i];
            } else {
                // Jacobi eigensolver
                double A[15 * 15], V[15 * 15];
                for (uint32_t i = 0u; i < d; i++)
                    for (uint32_t j = 0u; j < d; j++) { A[i * d + j] = Hred[i * d + j]; V[i * d + j] = (i == j) ? 1.0 : 0.0; }
                for (int sw = 0; sw < 14 && d > 1u; sw++) {
                    double off = 0.0;
                    for (uint32_t p = 0u; p < d; p++) for (uint32_t q = p + 1u; q < d; q++) off += fabs(A[p * d + q]);
                    if (off < 1e-12) break;
                    for (uint32_t p = 0u; p < d; p++) for (uint32_t q = p + 1u; q < d; q++) {
                        double apq = A[p * d + q]; if (fabs(apq) < 1e-14) continue;
                        double tau = 0.5 * (A[q * d + q] - A[p * d + p]) / apq;
                        double t = tau >= 0.0 ? 1.0 / (tau + sqrt(1.0 + tau * tau)) : -1.0 / (-tau + sqrt(1.0 + tau * tau));
                        double c = 1.0 / sqrt(1.0 + t * t), sn = t * c;
                        A[p * d + p] -= t * apq; A[q * d + q] += t * apq; A[p * d + q] = A[q * d + p] = 0.0;
                        for (uint32_t k = 0u; k < d; k++) if (k != p && k != q) {
                            double akp = A[k * d + p], akq = A[k * d + q];
                            A[k * d + p] = A[p * d + k] = c * akp - sn * akq;
                            A[k * d + q] = A[q * d + k] = sn * akp + c * akq;
                        }
                        for (uint32_t k = 0u; k < d; k++) {
                            double vkp = V[k * d + p], vkq = V[k * d + q];
                            V[k * d + p] = c * vkp - sn * vkq; V[k * d + q] = sn * vkp + c * vkq;
                        }
                    }
                }
                uint32_t bi = 0u; double lm = A[0];
                for (uint32_t i = 1u; i < d; i++) if (A[i * d + i] < lm) { lm = A[i * d + i]; bi = i; }
                lmin = (float)lm;
                for (uint32_t i = 0u; i < d; i++) vmin[i] = (float)V[i * d + bi];
            }

            // Two-phase spinodal/binodal Newton search
            float vfull[16], vs = 0.0f, vmx = 0.0f;
            for (uint32_t i = 0u; i < d; i++) { vfull[i] = vmin[i]; vs += vmin[i]; }
            vfull[d] = -vs;
            for (uint32_t i = 0u; i < m; i++) vmx = fmaxf(vmx, fabsf(vfull[i]));
            if (vmx > 0.0f) for (uint32_t i = 0u; i < m; i++) vfull[i] /= vmx;
            float best_x[16], best_f2 = f1;
            int have = 0;
            float dmax = 1e30f;
            for (uint32_t i = 0u; i < m; i++) {
                float av = fabsf(vfull[i]);
                if (av > 1e-8f) { float r = p0[i] / av; if (r < dmax) dmax = r; }
            }
            const float fracs[2] = {0.45f, 0.90f};
            for (int ai = 0; ai < 2; ai++) {
                float del = fracs[ai] * dmax, th = 0.0f, pa[16], pb[16], xn[16];
                int okc = 1;
                for (uint32_t i = 0u; i < m; i++) {
                    float v = 0.5f * (p0[i] + del * vfull[i]);
                    if (!(v > 1e-6f * p0[i] && (p0[i] - v) > 1e-6f * p0[i])) { okc = 0; break; }
                    xn[i] = v; th += v;
                }
                if (okc && th > 1e-5f && th < 1.0f - 1e-5f) {
                    for (uint32_t i = 0u; i < m; i++) { pa[i] = xn[i] / th; pb[i] = (p0[i] - xn[i]) / (1.0f - th); }
                    float fa, fb, pia, pib, mua[16], mub[16];
                    pvs_fh_eval_f(m, pa, nc, cm, use_lapack, &fa, mua, &pia);
                    pvs_fh_eval_f(m, pb, nc, cm, use_lapack, &fb, mub, &pib);
                    float f2 = th * fa + (1.0f - th) * fb;
                    if (isfinite(f2) && (!have || f2 < best_f2)) { best_f2 = f2; memcpy(best_x, xn, m * 4u); have = 1; }
                }
            }
            for (uint32_t sp = 0u; sp < m; sp++) {
                float xn[16], pa[16], pb[16], th = 0.0f;
                for (uint32_t i = 0u; i < m; i++) { xn[i] = p0[i] * (i == sp ? 0.90f : 0.10f); th += xn[i]; }
                if (th > 1e-5f && th < 1.0f - 1e-5f) {
                    for (uint32_t i = 0u; i < m; i++) { pa[i] = xn[i] / th; pb[i] = (p0[i] - xn[i]) / (1.0f - th); }
                    float fa, fb, pia, pib, mua[16], mub[16];
                    pvs_fh_eval_f(m, pa, nc, cm, use_lapack, &fa, mua, &pia);
                    pvs_fh_eval_f(m, pb, nc, cm, use_lapack, &fb, mub, &pib);
                    float f2 = th * fa + (1.0f - th) * fb;
                    if (isfinite(f2) && f2 < best_f2) { best_f2 = f2; memcpy(best_x, xn, m * 4u); have = 1; }
                }
            }
            float res_f2 = f1, res_th = 0.5f, is_2ph = 0.0f;
            if (have && (lmin < 1e-5f || best_f2 < f1 - 1e-7f)) {
                float x[16]; memcpy(x, best_x, m * 4u);
                float cur_f2 = best_f2;
                for (uint32_t it = 0u; it < max_it; it++) {
                    float th = 0.0f, pa[16], pb[16], mua[16], mub[16], g[16], fa, fb, pia, pib;
                    for (uint32_t i = 0u; i < m; i++) th += x[i];
                    if (!(th > 1e-5f && th < 1.0f - 1e-5f)) break;
                    for (uint32_t i = 0u; i < m; i++) { pa[i] = x[i] / th; pb[i] = (p0[i] - x[i]) / (1.0f - th); }
                    pvs_fh_eval_f(m, pa, nc, cm, use_lapack, &fa, mua, &pia);
                    pvs_fh_eval_f(m, pb, nc, cm, use_lapack, &fb, mub, &pib);
                    cur_f2 = th * fa + (1.0f - th) * fb;
                    float gmx = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) { g[i] = mua[i] - mub[i]; gmx = fmaxf(gmx, fabsf(g[i])); }
                    if (gmx <= tol && fabsf(pia - pib) <= tol) break;

                    float H[16 * 16] = {0};
                    float Fpa[16], Fpb[16], pFa = 0.0f, pFb = 0.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        float sa = 1.0f / nc[i], sb = 1.0f / nc[i];
                        for (uint32_t j = 0u; j < m; j++) { sa += cm[i * m + j] * pa[j]; sb += cm[i * m + j] * pb[j]; }
                        Fpa[i] = sa; Fpb[i] = sb; pFa += pa[i] * sa; pFb += pb[i] * sb;
                    }
                    float it1 = 1.0f / th, it2 = 1.0f / (1.0f - th);
                    for (uint32_t i = 0u; i < m; i++) for (uint32_t j = 0u; j < m; j++) {
                        float fa_ij = ((i == j) ? 1.0f / (nc[i] * pa[i]) : 0.0f) + cm[i * m + j] - Fpa[i] - Fpa[j] + pFa;
                        float fb_ij = ((i == j) ? 1.0f / (nc[i] * pb[i]) : 0.0f) + cm[i * m + j] - Fpb[i] - Fpb[j] + pFb;
                        H[i * m + j] = it1 * fa_ij + it2 * fb_ij;
                    }
                    float step[16], D[16];
                    for (uint32_t i = 0u; i < m; i++) D[i] = 1.0f / sqrtf(fmaxf(fabsf(H[i * m + i]), 1e-12f));
                    float shift = 0.0f; int ok = 0;
                    for (int att = 0; att < 16; att++) {
                        if (use_lapack) {
                            float Hs[16 * 16];
                            for (uint32_t i = 0u; i < m; i++) {
                                step[i] = -g[i] * D[i];
                                for (uint32_t j = 0u; j < m; j++)
                                    Hs[i * m + j] = H[i * m + j] * D[i] * D[j] + (i == j ? shift : 0.0f);
                            }
                            char uplo = 'U'; __LAPACK_int mn = (__LAPACK_int)m, nrhs = 1, info = 0;
                            sposv_(&uplo, &mn, &nrhs, Hs, &mn, step, &mn, &info);
                            if (info == 0) {
                                for (uint32_t i = 0u; i < m; i++) step[i] *= D[i];
                                ok = 1; break;
                            }
                        } else {
                            double L[16 * 16]; ok = 1;
                            for (uint32_t i = 0u; i < m && ok; i++) for (uint32_t j = 0u; j <= i; j++) {
                                double sm = (double)H[i * m + j] * D[i] * D[j] + (i == j ? (double)shift : 0.0);
                                for (uint32_t k = 0u; k < j; k++) sm -= L[i * m + k] * L[j * m + k];
                                if (i == j) { if (!(sm > 1e-12)) { ok = 0; break; } L[i * m + i] = sqrt(sm); }
                                else L[i * m + j] = sm / L[j * m + j];
                            }
                            if (ok) {
                                double y[16];
                                for (uint32_t i = 0u; i < m; i++) { double sm = -(double)g[i] * D[i]; for (uint32_t k = 0u; k < i; k++) sm -= L[i * m + k] * y[k]; y[i] = sm / L[i * m + i]; }
                                for (int i = (int)m - 1; i >= 0; i--) { double sm = y[i]; for (uint32_t k = (uint32_t)i + 1u; k < m; k++) sm -= L[k * m + i] * step[k]; step[i] = (float)(sm / L[i * m + i]); }
                                for (uint32_t i = 0u; i < m; i++) step[i] *= D[i];
                                break;
                            }
                        }
                        shift = (shift == 0.0f) ? 1e-6f : shift * 8.0f;
                    }
                    if (!ok) {
                        for (uint32_t i = 0u; i < m; i++) step[i] = -g[i] / fmaxf(fabsf(H[i * m + i]), 1.0f);
                    }
                    float dd = 0.0f, amax = 1.0f;
                    for (uint32_t i = 0u; i < m; i++) {
                        dd += g[i] * step[i];
                        if (step[i] < 0.0f) amax = fminf(amax, -0.95f * x[i] / step[i]);
                        else if (step[i] > 0.0f) amax = fminf(amax, 0.95f * (p0[i] - x[i]) / step[i]);
                    }
                    if (!(dd < 0.0f)) break;
                    float alpha = amax; int acc = 0;
                    for (int ls = 0; ls < 24; ls++) {
                        float xn[16], thn = 0.0f; int okx = 1;
                        for (uint32_t i = 0u; i < m; i++) {
                            xn[i] = x[i] + alpha * step[i];
                            if (!(xn[i] > 1e-12f * p0[i] && (p0[i] - xn[i]) > 1e-12f * p0[i])) { okx = 0; break; }
                            thn += xn[i];
                        }
                        if (okx && thn > 1e-6f && thn < 1.0f - 1e-6f) {
                            for (uint32_t i = 0u; i < m; i++) { pa[i] = xn[i] / thn; pb[i] = (p0[i] - xn[i]) / (1.0f - thn); }
                            pvs_fh_eval_f(m, pa, nc, cm, use_lapack, &fa, mua, &pia);
                            pvs_fh_eval_f(m, pb, nc, cm, use_lapack, &fb, mub, &pib);
                            float fn = thn * fa + (1.0f - thn) * fb;
                            if (isfinite(fn) && fn <= cur_f2 + 1e-4f * alpha * dd + 1e-7f * fabsf(cur_f2)) {
                                memcpy(x, xn, m * 4u); cur_f2 = fn; acc = 1; break;
                            }
                        }
                        alpha *= 0.5f;
                    }
                    if (!acc) break;
                }
                float th = 0.0f, sep = 0.0f, pa[16], pb[16];
                for (uint32_t i = 0u; i < m; i++) th += x[i];
                if (th > 1e-5f && th < 1.0f - 1e-5f && cur_f2 < f1 - 1e-7f) {
                    for (uint32_t i = 0u; i < m; i++) { pa[i] = x[i] / th; pb[i] = (p0[i] - x[i]) / (1.0f - th); sep = fmaxf(sep, fabsf(pa[i] - pb[i])); }
                    if (sep > 1e-4f) {
                        if (pa[0] > pb[0]) th = 1.0f - th;
                        is_2ph = 1.0f; res_f2 = cur_f2; res_th = th;
                    }
                }
            }
            float *to = th_out + (size_t)b * 6u;
            to[0] = f1; to[1] = pi1; to[2] = lmin;
            to[3] = res_f2; to[4] = res_th; to[5] = is_2ph;
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 4 Independent Baselines: Rouse / Zimm / Tube Rheology
// ---------------------------------------------------------------------------

static void pvs_rheo_expand_sample(const float *sp, uint32_t nm, float *gm,
                                   float *tm, float *itm)
{
    int model = (int)rintf(sp[0]);
    float g0 = sp[1], tau1 = sp[2], pa = sp[3], pb = sp[4];
    if (model == BM_POLYMER_RHEO_ROUSE) {
        for (uint32_t k = 1u; k <= nm; k++) {
            float tp = (0.5f * tau1) / ((float)k * (float)k);
            gm[k - 1u] = g0; tm[k - 1u] = tp; itm[k - 1u] = 1.0f / tp;
        }
    } else if (model == BM_POLYMER_RHEO_ZIMM) {
        double h_sc = 4.0 * pa, exp_h = 2.0 - 3.0 * pb;
        double h1 = 1.0 + h_sc * pow((double)nm, exp_h);
        for (uint32_t k = 1u; k <= nm; k++) {
            double hp = 1.0 + h_sc * pow((double)nm / (double)k, exp_h);
            float tp = (float)((0.5 * tau1) / ((double)k * (double)k * (hp / h1)));
            gm[k - 1u] = g0; tm[k - 1u] = tp; itm[k - 1u] = 1.0f / tp;
        }
    } else {
        double f_clf = 1.0;
        if (pa >= 4.0f) {
            double rz = sqrt((double)pa);
            f_clf = 1.0 - 3.38 / rz + 4.17 / pa - 1.55 / (pa * rz);
            if (f_clf < 0.05) f_clf = 0.05;
            if (f_clf > 1.0) f_clf = 1.0;
        } else if (pa > 0.0f) {
            f_clf = 0.05 + 0.10875 * (pa * 0.25);
        }
        double tde = tau1 * f_clf;
        const double c8pi2 = 8.0 / (PVS_PI * PVS_PI);
        double w_acc = 0.0, e_acc = 0.0, e_inf = PVS_PI * PVS_PI / 12.0;
        for (uint32_t k = 1u; k <= nm; k++) {
            double wp, tp;
            if (k < nm) {
                double mo = 2.0 * k - 1.0, m2 = mo * mo;
                wp = c8pi2 / m2; tp = tde / m2;
                w_acc += wp; e_acc += wp / m2;
            } else {
                wp = fmax(1e-12, 1.0 - w_acc);
                tp = tde * (fmax(1e-18, e_inf - e_acc) / wp);
            }
            gm[k - 1u] = (float)(g0 * wp);
            tm[k - 1u] = (float)tp;
            itm[k - 1u] = (float)(1.0 / tp);
        }
    }
}

static void pvs_rheo_cpu_run(const pvs_state *s, int use_vforce, float *gp_o,
                             float *gpp_o, float *gt_o)
{
    const uint32_t ns = s->rh_p.n_samples, nf = s->rh_p.n_freqs, nm = s->rh_p.n_modes;
    const float *sm = (const float *)s->in0.contents;
    const float *om = (const float *)s->in1.contents;
    const float *tm = (const float *)s->in2.contents;
    float *tmp_all = s->rh_tmp_buf;

    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * tid) / PVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (tid + 1u)) / PVS_CPU_THREADS);
        float gm[1024], ta[1024], ita[1024];
        float *t_arg = tmp_all + tid * nf * 4u;
        float *t_exp = t_arg + nf;
        float *t_x = t_exp + nf;
        float *t_d = t_x + nf;
        for (uint32_t si = s0; si < s1; si++) {
            pvs_rheo_expand_sample(sm + (size_t)si * 8u, nm, gm, ta, ita);
            float *gp = gp_o + (size_t)si * nf;
            float *gpp = gpp_o + (size_t)si * nf;
            float *gt = gt_o + (size_t)si * nf;
            if (use_vforce) {
                vDSP_vclr(gp, 1, nf); vDSP_vclr(gpp, 1, nf); vDSP_vclr(gt, 1, nf);
                int nfi = (int)nf;
                float one = 1.0f;
                for (uint32_t k = 0u; k < nm; k++) {
                    float gmk = gm[k], tk = ta[k], neg_itk = -ita[k];
                    vDSP_vsmul(om, 1, &tk, t_x, 1, nf);
                    vDSP_vsq(t_x, 1, t_d, 1, nf);
                    vDSP_vsadd(t_d, 1, &one, t_d, 1, nf);
                    vvrecf(t_d, t_d, &nfi);
                    vDSP_vmul(t_x, 1, t_d, 1, t_arg, 1, nf); // x / (1+x^2)
                    vDSP_vsma(t_arg, 1, &gmk, gpp, 1, gpp, 1, nf);
                    vDSP_vmul(t_x, 1, t_arg, 1, t_arg, 1, nf); // x^2 / (1+x^2)
                    vDSP_vsma(t_arg, 1, &gmk, gp, 1, gp, 1, nf);
                    vDSP_vsmul(tm, 1, &neg_itk, t_arg, 1, nf);
                    vvexpf(t_exp, t_arg, &nfi);
                    vDSP_vsma(t_exp, 1, &gmk, gt, 1, gt, 1, nf);
                }
            } else {
                for (uint32_t f = 0u; f < nf; f++) {
                    float wf = om[f], tf = tm[f];
                    float s1_v = 0.0f, s2_v = 0.0f, s3_v = 0.0f;
                    for (uint32_t k = 0u; k < nm; k++) {
                        float x = wf * ta[k], x2 = x * x, inv = 1.0f / (1.0f + x2);
                        s1_v += gm[k] * x2 * inv;
                        s2_v += gm[k] * x * inv;
                        float arg = tf * ita[k];
                        if (arg <= 88.0f) s3_v += gm[k] * expf(-arg);
                    }
                    gp[f] = s1_v; gpp[f] = s2_v; gt[f] = s3_v;
                }
            }
        }
    });
}

static int pvs_build_mps_rheo(pvs_state *s)
{
    const uint32_t ns = s->rh_p.n_samples, nf = s->rh_p.n_freqs, nm = s->rh_p.n_modes;
    if ((uint64_t)ns * nm * nf * 16ull > (2ull << 30)) return 0;
    NSArray<NSNumber *> *sh_sm = @[@(ns), @(nm), @1];
    NSArray<NSNumber *> *sh_f = @[@1, @1, @(nf)];
    NSArray<NSNumber *> *sh_o = @[@(ns), @(nf)];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *gm = [g placeholderWithShape:sh_sm dataType:MPSDataTypeFloat32 name:@"gm"];
    MPSGraphTensor *ta = [g placeholderWithShape:sh_sm dataType:MPSDataTypeFloat32 name:@"ta"];
    MPSGraphTensor *ita = [g placeholderWithShape:sh_sm dataType:MPSDataTypeFloat32 name:@"ita"];
    MPSGraphTensor *om = [g placeholderWithShape:sh_f dataType:MPSDataTypeFloat32 name:@"om"];
    MPSGraphTensor *tm = [g placeholderWithShape:sh_f dataType:MPSDataTypeFloat32 name:@"tm"];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *x = [g multiplicationWithPrimaryTensor:ta secondaryTensor:om name:nil];
    MPSGraphTensor *x2 = [g squareWithTensor:x name:nil];
    MPSGraphTensor *inv = [g reciprocalWithTensor:[g additionWithPrimaryTensor:one secondaryTensor:x2 name:nil] name:nil];
    MPSGraphTensor *gp = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:gm secondaryTensor:[g multiplicationWithPrimaryTensor:x2 secondaryTensor:inv name:nil] name:nil] axis:1 name:nil] withShape:sh_o name:nil];
    MPSGraphTensor *gpp = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:gm secondaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:inv name:nil] name:nil] axis:1 name:nil] withShape:sh_o name:nil];
    MPSGraphTensor *arg = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:ita secondaryTensor:tm name:nil] name:nil];
    MPSGraphTensor *gt = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:gm secondaryTensor:[g exponentWithTensor:arg name:nil] name:nil] axis:1 name:nil] withShape:sh_o name:nil];

    MPSGraphShapedType *st_sm = [[MPSGraphShapedType alloc] initWithShape:sh_sm dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st_f = [[MPSGraphShapedType alloc] initWithShape:sh_f dataType:MPSDataTypeFloat32];
    if (!pvs_bundle_compile(&s->mb0, g, @[gm, ta, ita, om, tm], @[st_sm, st_sm, st_sm, st_f, st_f], @[gp, gpp, gt])) return 0;

    MPSGraphTensorData *t_g = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->rh_m_g shape:sh_sm dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->rh_m_t shape:sh_sm dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_it = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->rh_m_it shape:sh_sm dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh_f dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_tm = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in2 shape:sh_f dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_gp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_gpp = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh_o dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_gt = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh_o dataType:MPSDataTypeFloat32];
    pvs_args_bind(&s->ma0, &s->mb0, @[t_g, t_t, t_it, t_o, t_tm], @[t_gp, t_gpp, t_gt]);
    return 1;
}

static bm_status pvs_rheo_mps_run(pvs_state *s, pvs_cand cand)
{
    const uint32_t ns = s->rh_p.n_samples, nm = s->rh_p.n_modes;
    const float *sm = (const float *)s->in0.contents;
    float *gm = (float *)s->rh_m_g.contents, *ta = (float *)s->rh_m_t.contents, *ita = (float *)s->rh_m_it.contents;
    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * tid) / PVS_CPU_THREADS);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (tid + 1u)) / PVS_CPU_THREADS);
        for (uint32_t si = s0; si < s1; si++) {
            pvs_rheo_expand_sample(sm + (size_t)si * 8u, nm,
                                   gm + (size_t)si * nm, ta + (size_t)si * nm, ita + (size_t)si * nm);
        }
    });
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    pvs_bundle_encode(mcb, &s->mb0, &s->ma0, cand);
    return pvs_wait_mps_cb(mcb);
}

// ---------------------------------------------------------------------------
// Pillar 5 Independent Baselines: Extensible Bouchiat eWLC + OSF/Manning
// ---------------------------------------------------------------------------

static inline double pvs_bouch_ft(double x, double *df_o, double *wk_o)
{
    double inv = 1.0 / (1.0 - x), inv2 = inv * inv, x2 = x * x;
    double f = 0.25 * x * (2.0 - x) * inv2 + x +
               x2 * (-0.5164228 + x * (-2.737418 + x * (16.07497 + x * (-38.87607 + x * (39.49944 - 14.17718 * x)))));
    if (df_o) *df_o = 0.5 * inv2 * inv + 1.0 +
                      x * (-1.0328456 + x * (-8.212254 + x * (64.29988 + x * (-194.38035 + x * (236.99664 - 99.24026 * x)))));
    if (wk_o) *wk_o = 0.25 * x2 * inv + 0.5 * x2 +
                      x2 * x * (-0.17214093 + x * (-0.6843545 + x * (3.214994 + x * (-6.479345 + x * (5.6427771 - 1.7721475 * x)))));
    return f;
}

static void pvs_wlc_cpu_run(const pvs_state *s, int use_vforce, float *fo,
                            float *eo, float *co, float *wo, float *lo)
{
    const bm_polymer_wlc_params par = s->wl_p;
    const uint32_t n = par.n_points;
    const float *qx = (const float *)s->in0.contents, *qf = (const float *)s->in1.contents;
    double beff = par.charge_spacing > par.l_bjerrum ? par.charge_spacing : par.l_bjerrum;
    double kb = par.kappa_debye * beff;
    double lp = par.l_p0 + (par.l_bjerrum > 0.0f ? (0.25 * par.l_bjerrum / (kb * kb)) : 0.0);
    double f0 = par.kbt / lp, c_ext = f0 / par.k_stretch, L = par.contour_len, kst = par.k_stretch;

    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / PVS_CPU_THREADS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / PVS_CPU_THREADS);
        if (use_vforce) {
            // Chunked Accelerate vForce + vDSP Newton
            float x[256], lo_b[256], hi_b[256], omx[256], inv[256];
            for (uint32_t base = i0; base < i1; base += 256u) {
                uint32_t cnt = (i1 - base < 256u) ? (i1 - base) : 256u;
                int ci = (int)cnt;
                for (uint32_t k = 0u; k < cnt; k++) {
                    float y = qx[base + k];
                    lo_b[k] = 0.0f; hi_b[k] = 1.0f - 1e-6f;
                    x[k] = (y < 0.85f) ? y : (1.0f - 0.5f / sqrtf(fmaxf(1.0f, (y - 0.85f) / (float)c_ext)));
                    if (x[k] > 0.995f) x[k] = 0.995f;
                }
                for (int it = 0; it < 12; it++) {
                    for (uint32_t k = 0u; k < cnt; k++) omx[k] = 1.0f - x[k];
                    vvrecf(inv, omx, &ci);
                    for (uint32_t k = 0u; k < cnt; k++) {
                        float xk = x[k], iv = inv[k], iv2 = iv * iv, x2 = xk * xk;
                        float ft = 0.25f * xk * (2.0f - xk) * iv2 + xk +
                                   x2 * (-0.5164228f + xk * (-2.737418f + xk * (16.07497f + xk * (-38.87607f + xk * (39.49944f - 14.17718f * xk)))));
                        float df = 0.5f * iv2 * iv + 1.0f +
                                   xk * (-1.0328456f + xk * (-8.212254f + xk * (64.29988f + xk * (-194.38035f + xk * (236.99664f - 99.24026f * xk)))));
                        float res = xk + (float)c_ext * ft - qx[base + k];
                        if (fabsf(res) <= 2e-7f * qx[base + k]) continue;
                        if (res < 0.0f) lo_b[k] = xk; else hi_b[k] = xk;
                        float xn = xk - res / (1.0f + (float)c_ext * df);
                        x[k] = (xn >= lo_b[k] && xn <= hi_b[k]) ? xn : 0.5f * (lo_b[k] + hi_b[k]);
                    }
                }
                for (uint32_t k = 0u; k < cnt; k++) {
                    double df = 0.0, wk = 0.0;
                    double ft = pvs_bouch_ft(x[k], &df, &wk);
                    double fv = f0 * ft;
                    fo[base + k] = (float)fv;
                    co[base + k] = (float)(L * (1.0 / (f0 * df) + 1.0 / kst));
                    wo[base + k] = (float)(L * (f0 * wk + 0.5 * fv * fv / kst));
                    lo[base + k] = (float)lp;
                    // Inverse
                    double ftq = qf[base + k] / f0;
                    double xi = (ftq < 1.0) ? ((2.0 / 3.0) * ftq / (1.0 + (2.0 / 3.0) * ftq)) : (1.0 - 0.5 / sqrt(ftq + 0.75));
                    double lbi = 0.0, hbi = 1.0 - 1e-7;
                    for (int it = 0; it < 10; it++) {
                        double idf = 0.0, ir = pvs_bouch_ft(xi, &idf, NULL) - ftq;
                        if (fabs(ir) <= 2e-7 * ftq) break;
                        if (ir < 0.0) lbi = xi; else hbi = xi;
                        double xn = xi - ir / idf;
                        xi = (xn >= lbi && xn <= hbi) ? xn : 0.5 * (lbi + hbi);
                    }
                    eo[base + k] = (float)(xi + qf[base + k] / kst);
                }
            }
        } else {
            for (uint32_t i = i0; i < i1; i++) {
                double y = qx[i], lbi = 0.0, hbi = 1.0 - 1e-7;
                double x = (y < 0.85) ? y : (1.0 - 0.5 / sqrt(fmax(1.0, (y - 0.85) / c_ext)));
                if (x > 0.995) x = 0.995;
                for (int it = 0; it < 14; it++) {
                    double df = 0.0, res = x + c_ext * pvs_bouch_ft(x, &df, NULL) - y;
                    if (fabs(res) <= 1e-10 * (1.0 + y)) break;
                    if (res < 0.0) lbi = x; else hbi = x;
                    double xn = x - res / (1.0 + c_ext * df);
                    x = (xn >= lbi && xn <= hbi) ? xn : 0.5 * (lbi + hbi);
                }
                double df = 0.0, wk = 0.0, ft = pvs_bouch_ft(x, &df, &wk), fv = f0 * ft;
                fo[i] = (float)fv;
                co[i] = (float)(L * (1.0 / (f0 * df) + 1.0 / kst));
                wo[i] = (float)(L * (f0 * wk + 0.5 * fv * fv / kst));
                lo[i] = (float)lp;
                double ftq = qf[i] / f0;
                double xi = (ftq < 1.0) ? ((2.0 / 3.0) * ftq / (1.0 + (2.0 / 3.0) * ftq)) : (1.0 - 0.5 / sqrt(ftq + 0.75));
                lbi = 0.0; hbi = 1.0 - 1e-7;
                for (int it = 0; it < 12; it++) {
                    double idf = 0.0, ir = pvs_bouch_ft(xi, &idf, NULL) - ftq;
                    if (fabs(ir) <= 1e-10 * (1.0 + ftq)) break;
                    if (ir < 0.0) lbi = xi; else hbi = xi;
                    double xn = xi - ir / idf;
                    xi = (xn >= lbi && xn <= hbi) ? xn : 0.5 * (lbi + hbi);
                }
                eo[i] = (float)(xi + qf[i] / kst);
            }
        }
    });
}

static void pvs_mps_bouch(MPSGraph *g, MPSGraphTensor *x,
                          MPSGraphTensor **ft_o, MPSGraphTensor **df_o,
                          MPSGraphTensor **wk_o)
{
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *two = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *q25 = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *q50 = [g constantWithScalar:0.50 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *inv = [g reciprocalWithTensor:[g subtractionWithPrimaryTensor:one secondaryTensor:x name:nil] name:nil];
    MPSGraphTensor *inv2 = [g squareWithTensor:inv name:nil];
    MPSGraphTensor *x2 = [g squareWithTensor:x name:nil];

    MPSGraphTensor *p = [g constantWithScalar:-14.17718 dataType:MPSDataTypeFloat32];
    const double ac[5] = {39.49944, -38.87607, 16.07497, -2.737418, -0.5164228};
    for (int i = 0; i < 5; i++)
        p = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:p secondaryTensor:x name:nil]
                         secondaryTensor:[g constantWithScalar:ac[i] dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *ft = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q25 secondaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:[g subtractionWithPrimaryTensor:two secondaryTensor:x name:nil] name:nil] name:nil] secondaryTensor:inv2 name:nil] secondaryTensor:x name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:x2 secondaryTensor:p name:nil] name:nil];
    *ft_o = ft;
    if (df_o) {
        MPSGraphTensor *dp = [g constantWithScalar:-99.24026 dataType:MPSDataTypeFloat32];
        const double dc[5] = {236.99664, -194.38035, 64.29988, -8.212254, -1.0328456};
        for (int i = 0; i < 5; i++)
            dp = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dp secondaryTensor:x name:nil]
                              secondaryTensor:[g constantWithScalar:dc[i] dataType:MPSDataTypeFloat32] name:nil];
        *df_o = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q50 secondaryTensor:[g multiplicationWithPrimaryTensor:inv2 secondaryTensor:inv name:nil] name:nil] secondaryTensor:one name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:x secondaryTensor:dp name:nil] name:nil];
    }
    if (wk_o) {
        MPSGraphTensor *ip = [g constantWithScalar:-1.7721475 dataType:MPSDataTypeFloat32];
        const double ic[5] = {5.6427771, -6.479345, 3.214994, -0.6843545, -0.17214093};
        for (int i = 0; i < 5; i++)
            ip = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ip secondaryTensor:x name:nil]
                              secondaryTensor:[g constantWithScalar:ic[i] dataType:MPSDataTypeFloat32] name:nil];
        *wk_o = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:q25 secondaryTensor:x2 name:nil] secondaryTensor:inv name:nil]
                                                          secondaryTensor:[g multiplicationWithPrimaryTensor:q50 secondaryTensor:x2 name:nil] name:nil]
                             secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:x2 secondaryTensor:x name:nil] secondaryTensor:ip name:nil] name:nil];
    }
}

static int pvs_build_mps_wlc(pvs_state *s)
{
    const bm_polymer_wlc_params *par = &s->wl_p;
    const uint32_t n = par->n_points;
    NSArray<NSNumber *> *sh = @[@(n)];
    double beff = par->charge_spacing > par->l_bjerrum ? par->charge_spacing : par->l_bjerrum;
    double kb = par->kappa_debye * beff;
    double lp = par->l_p0 + (par->l_bjerrum > 0.0f ? (0.25 * par->l_bjerrum / (kb * kb)) : 0.0);
    double f0 = par->kbt / lp, c_ext = f0 / par->k_stretch, L = par->contour_len, kst = par->k_stretch;

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *vy = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"qx"];
    MPSGraphTensor *vqf = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"qf"];
    MPSGraphTensor *zero = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *one = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cext = [g constantWithScalar:c_ext dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vf0 = [g constantWithScalar:f0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vL = [g constantWithScalar:L dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vikst = [g constantWithScalar:(1.0 / kst) dataType:MPSDataTypeFloat32];

    MPSGraphTensor *lo = [g constantWithScalar:0.0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hi = [g constantWithScalar:(1.0 - 1e-6) shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *xhi = [g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g reciprocalSquareRootWithTensor:[g maximumWithPrimaryTensor:one secondaryTensor:[g divisionWithPrimaryTensor:[g subtractionWithPrimaryTensor:vy secondaryTensor:[g constantWithScalar:0.85 dataType:MPSDataTypeFloat32] name:nil] secondaryTensor:cext name:nil] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *x = [g clampWithTensor:[g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:vy secondaryTensor:[g constantWithScalar:0.85 dataType:MPSDataTypeFloat32] name:nil] truePredicateTensor:vy falsePredicateTensor:xhi name:nil]
                            minValueTensor:zero maxValueTensor:[g constantWithScalar:0.995 dataType:MPSDataTypeFloat32] name:nil];
    for (int it = 0; it < 10; it++) {
        MPSGraphTensor *ft = nil, *df = nil;
        pvs_mps_bouch(g, x, &ft, &df, NULL);
        MPSGraphTensor *res = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:x secondaryTensor:[g multiplicationWithPrimaryTensor:cext secondaryTensor:ft name:nil] name:nil] secondaryTensor:vy name:nil];
        MPSGraphTensor *lt0 = [g lessThanWithPrimaryTensor:res secondaryTensor:zero name:nil];
        lo = [g selectWithPredicateTensor:lt0 truePredicateTensor:x falsePredicateTensor:lo name:nil];
        hi = [g selectWithPredicateTensor:lt0 truePredicateTensor:hi falsePredicateTensor:x name:nil];
        MPSGraphTensor *xn = [g subtractionWithPrimaryTensor:x secondaryTensor:[g divisionWithPrimaryTensor:res secondaryTensor:[g additionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:cext secondaryTensor:df name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *inb = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:xn secondaryTensor:lo name:nil]
                                             secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:xn secondaryTensor:hi name:nil] name:nil];
        x = [g selectWithPredicateTensor:inb truePredicateTensor:xn falsePredicateTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:lo secondaryTensor:hi name:nil] name:nil] name:nil];
    }
    MPSGraphTensor *ft_f = nil, *df_f = nil, *wk_f = nil;
    pvs_mps_bouch(g, x, &ft_f, &df_f, &wk_f);
    MPSGraphTensor *f_out = [g multiplicationWithPrimaryTensor:vf0 secondaryTensor:ft_f name:nil];
    MPSGraphTensor *c_out = [g multiplicationWithPrimaryTensor:vL secondaryTensor:[g additionWithPrimaryTensor:[g reciprocalWithTensor:[g multiplicationWithPrimaryTensor:vf0 secondaryTensor:df_f name:nil] name:nil] secondaryTensor:vikst name:nil] name:nil];
    MPSGraphTensor *w_out = [g multiplicationWithPrimaryTensor:vL secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:vf0 secondaryTensor:wk_f name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:vikst name:nil] secondaryTensor:[g squareWithTensor:f_out name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *lp_out = [g constantWithScalar:lp shape:sh dataType:MPSDataTypeFloat32];

    // Inverse z(f)/L
    MPSGraphTensor *vft = [g multiplicationWithPrimaryTensor:vqf secondaryTensor:[g constantWithScalar:(1.0 / f0) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *va = [g multiplicationWithPrimaryTensor:[g constantWithScalar:(2.0 / 3.0) dataType:MPSDataTypeFloat32] secondaryTensor:vft name:nil];
    MPSGraphTensor *xgl = [g divisionWithPrimaryTensor:va secondaryTensor:[g additionWithPrimaryTensor:one secondaryTensor:va name:nil] name:nil];
    MPSGraphTensor *xgh = [g subtractionWithPrimaryTensor:one secondaryTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g reciprocalSquareRootWithTensor:[g additionWithPrimaryTensor:vft secondaryTensor:[g constantWithScalar:0.75 dataType:MPSDataTypeFloat32] name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *xi = [g clampWithTensor:[g selectWithPredicateTensor:[g lessThanWithPrimaryTensor:vft secondaryTensor:one name:nil] truePredicateTensor:xgl falsePredicateTensor:xgh name:nil]
                             minValueTensor:zero maxValueTensor:[g constantWithScalar:(1.0 - 1e-6) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *ilo = [g constantWithScalar:0.0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ihi = [g constantWithScalar:(1.0 - 1e-6) shape:sh dataType:MPSDataTypeFloat32];
    for (int it = 0; it < 9; it++) {
        MPSGraphTensor *ift = nil, *idf = nil;
        pvs_mps_bouch(g, xi, &ift, &idf, NULL);
        MPSGraphTensor *ir = [g subtractionWithPrimaryTensor:ift secondaryTensor:vft name:nil];
        MPSGraphTensor *lt0 = [g lessThanWithPrimaryTensor:ir secondaryTensor:zero name:nil];
        ilo = [g selectWithPredicateTensor:lt0 truePredicateTensor:xi falsePredicateTensor:ilo name:nil];
        ihi = [g selectWithPredicateTensor:lt0 truePredicateTensor:ihi falsePredicateTensor:xi name:nil];
        MPSGraphTensor *xn = [g subtractionWithPrimaryTensor:xi secondaryTensor:[g divisionWithPrimaryTensor:ir secondaryTensor:idf name:nil] name:nil];
        MPSGraphTensor *inb = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:xn secondaryTensor:ilo name:nil]
                                             secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:xn secondaryTensor:ihi name:nil] name:nil];
        xi = [g selectWithPredicateTensor:inb truePredicateTensor:xn falsePredicateTensor:[g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:ilo secondaryTensor:ihi name:nil] name:nil] name:nil];
    }
    MPSGraphTensor *e_out = [g additionWithPrimaryTensor:xi secondaryTensor:[g multiplicationWithPrimaryTensor:vqf secondaryTensor:vikst name:nil] name:nil];

    MPSGraphShapedType *st = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
    if (!pvs_bundle_compile(&s->mb0, g, @[vy, vqf], @[st, st], @[f_out, e_out, c_out, w_out, lp_out])) return 0;
    MPSGraphTensorData *t_x = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_f = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->in1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b0 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b1 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o2 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b2 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b3 shape:sh dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *t_o4 = [[MPSGraphTensorData alloc] initWithMTLBuffer:s->b4 shape:sh dataType:MPSDataTypeFloat32];
    pvs_args_bind(&s->ma0, &s->mb0, @[t_x, t_f], @[t_o0, t_o1, t_o2, t_o3, t_o4]);
    return 1;
}

// ---------------------------------------------------------------------------
// Pillar 6 Independent Baselines: Log-Conformation SPD Constitutive ODE
// ---------------------------------------------------------------------------

static void pvs_sym3_jac(const double a[6], double e[3], double Q[9])
{
    double amx = 0.0;
    for (int i = 0; i < 6; i++) if (fabs(a[i]) > amx) amx = fabs(a[i]);
    Q[0] = 1; Q[1] = 0; Q[2] = 0; Q[3] = 0; Q[4] = 1; Q[5] = 0; Q[6] = 0; Q[7] = 0; Q[8] = 1;
    if (amx == 0.0) { e[0] = e[1] = e[2] = 0.0; return; }
    double is = 1.0 / amx;
    double m00 = a[0] * is, m11 = a[1] * is, m22 = a[2] * is;
    double m01 = a[3] * is, m02 = a[4] * is, m12 = a[5] * is;
    for (int sw = 0; sw < 7; sw++) {
        if (fabs(m01) + fabs(m02) + fabs(m12) < 1e-13) break;
        if (fabs(m01) > 1e-15) {
            double tau = 0.5 * (m11 - m00) / m01;
            double t = tau >= 0 ? 1.0 / (tau + sqrt(1 + tau * tau)) : -1.0 / (-tau + sqrt(1 + tau * tau));
            double c = 1.0 / sqrt(1 + t * t), s = t * c;
            m00 -= t * m01; m11 += t * m01; m01 = 0;
            double n02 = c * m02 - s * m12, n12 = s * m02 + c * m12; m02 = n02; m12 = n12;
            for (int r = 0; r < 3; r++) { double q0 = Q[r * 3], q1 = Q[r * 3 + 1]; Q[r * 3] = c * q0 - s * q1; Q[r * 3 + 1] = s * q0 + c * q1; }
        }
        if (fabs(m02) > 1e-15) {
            double tau = 0.5 * (m22 - m00) / m02;
            double t = tau >= 0 ? 1.0 / (tau + sqrt(1 + tau * tau)) : -1.0 / (-tau + sqrt(1 + tau * tau));
            double c = 1.0 / sqrt(1 + t * t), s = t * c;
            m00 -= t * m02; m22 += t * m02; m02 = 0;
            double n01 = c * m01 - s * m12, n12 = s * m01 + c * m12; m01 = n01; m12 = n12;
            for (int r = 0; r < 3; r++) { double q0 = Q[r * 3], q2 = Q[r * 3 + 2]; Q[r * 3] = c * q0 - s * q2; Q[r * 3 + 2] = s * q0 + c * q2; }
        }
        if (fabs(m12) > 1e-15) {
            double tau = 0.5 * (m22 - m11) / m12;
            double t = tau >= 0 ? 1.0 / (tau + sqrt(1 + tau * tau)) : -1.0 / (-tau + sqrt(1 + tau * tau));
            double c = 1.0 / sqrt(1 + t * t), s = t * c;
            m11 -= t * m12; m22 += t * m12; m12 = 0;
            double n01 = c * m01 - s * m02, n02 = s * m01 + c * m02; m01 = n01; m02 = n02;
            for (int r = 0; r < 3; r++) { double q1 = Q[r * 3 + 1], q2 = Q[r * 3 + 2]; Q[r * 3 + 1] = c * q1 - s * q2; Q[r * 3 + 2] = s * q1 + c * q2; }
        }
    }
    e[0] = m00 * amx; e[1] = m11 * amx; e[2] = m22 * amx;
}

static inline void pvs_sym3_rec(const double Q[9], const double d[3], double o[6])
{
    o[0] = Q[0] * Q[0] * d[0] + Q[1] * Q[1] * d[1] + Q[2] * Q[2] * d[2];
    o[1] = Q[3] * Q[3] * d[0] + Q[4] * Q[4] * d[1] + Q[5] * Q[5] * d[2];
    o[2] = Q[6] * Q[6] * d[0] + Q[7] * Q[7] * d[1] + Q[8] * Q[8] * d[2];
    o[3] = Q[0] * Q[3] * d[0] + Q[1] * Q[4] * d[1] + Q[2] * Q[5] * d[2];
    o[4] = Q[0] * Q[6] * d[0] + Q[1] * Q[7] * d[1] + Q[2] * Q[8] * d[2];
    o[5] = Q[3] * Q[6] * d[0] + Q[4] * Q[7] * d[1] + Q[5] * Q[8] * d[2];
}

static inline double pvs_fk_w(double Lij, double Lji, double pi, double pj)
{
    double del = pj - pi;
    if (fabs(del) < 1e-4) {
        double d2 = del * del, c = 1.0 - d2 / 24.0;
        return (Lij * (1.0 + 0.5 * del + d2 / 8.0) + Lji * (1.0 - 0.5 * del + d2 / 8.0)) * c;
    }
    if (del > 0.0) { double em = del > 700.0 ? 0.0 : exp(-del), f = del / (1.0 - em); return Lij * f + Lji * f * em; }
    double ad = -del, em = ad > 700.0 ? 0.0 : exp(-ad), f = ad / (1.0 - em);
    return Lij * f * em + Lji * f;
}

static void pvs_logconf_rhs(const double psi[6], const double L[9], int mod,
                            double ilam, double ag, double lm2, double ilr,
                            double bccr, double dccr, double dp[6])
{
    double ev[3], Q[9], LQ[9], Lt[9];
    pvs_sym3_jac(psi, ev, Q);
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++)
        LQ[r * 3 + c] = L[r * 3] * Q[c] + L[r * 3 + 1] * Q[3 + c] + L[r * 3 + 2] * Q[6 + c];
    for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++)
        Lt[r * 3 + c] = Q[r] * LQ[c] + Q[3 + r] * LQ[3 + c] + Q[6 + r] * LQ[6 + c];
    double rel[3] = {0};
    double a[3] = {exp(ev[0]), exp(ev[1]), exp(ev[2])};
    if (mod == 0) {
        for (int k = 0; k < 3; k++) rel[k] = -ilam * (1.0 - 1.0 / a[k]);
    } else if (mod == 1) {
        for (int k = 0; k < 3; k++) { double em = 1.0 / a[k]; rel[k] = -ilam * ((1.0 - em) + ag * (a[k] - 2.0 + em)); }
    } else if (mod == 2) {
        double tr = a[0] + a[1] + a[2], fp = (lm2 - 3.0) / fmax(lm2 - tr, 1e-12 * lm2);
        for (int k = 0; k < 3; k++) rel[k] = -ilam * (fp - 1.0 / a[k]);
    } else {
        double tr = a[0] + a[1] + a[2], ls = sqrt(fmax(tr / 3.0, 1e-30));
        double sf = 2.0 * ilr * (1.0 - 1.0 / ls), cf = bccr * pow(ls, 2.0 * dccr);
        for (int k = 0; k < 3; k++) { double em = 1.0 / a[k]; rel[k] = -ilam * (1.0 - em) - sf * (1.0 + cf * (1.0 - em)); }
    }
    double M[6] = {2.0 * Lt[0] + rel[0], 2.0 * Lt[4] + rel[1], 2.0 * Lt[8] + rel[2],
                   pvs_fk_w(Lt[1], Lt[3], ev[0], ev[1]), pvs_fk_w(Lt[2], Lt[6], ev[0], ev[2]),
                   pvs_fk_w(Lt[5], Lt[7], ev[1], ev[2])};
    double T[9];
    for (int r = 0; r < 3; r++) {
        double q0 = Q[r * 3], q1 = Q[r * 3 + 1], q2 = Q[r * 3 + 2];
        T[r * 3 + 0] = q0 * M[0] + q1 * M[3] + q2 * M[4];
        T[r * 3 + 1] = q0 * M[3] + q1 * M[1] + q2 * M[5];
        T[r * 3 + 2] = q0 * M[4] + q1 * M[5] + q2 * M[2];
    }
    dp[0] = T[0] * Q[0] + T[1] * Q[1] + T[2] * Q[2];
    dp[1] = T[3] * Q[3] + T[4] * Q[4] + T[5] * Q[5];
    dp[2] = T[6] * Q[6] + T[7] * Q[7] + T[8] * Q[8];
    dp[3] = T[0] * Q[3] + T[1] * Q[4] + T[2] * Q[5];
    dp[4] = T[0] * Q[6] + T[1] * Q[7] + T[2] * Q[8];
    dp[5] = T[3] * Q[6] + T[4] * Q[7] + T[5] * Q[8];
}

static void pvs_const_cpu_run(const pvs_state *s, int use_vforce, float *ao,
                              float *so, float *oo)
{
    const uint32_t nt = s->co_p.n_traj, nst = s->co_p.n_steps;
    const double dt = (double)s->co_p.dt;
    const float *a0_all = (const float *)s->in0.contents;
    const float *fl_all = (const float *)s->in1.contents;
    const float *mt_all = (const float *)s->in2.contents;

    dispatch_apply(PVS_CPU_THREADS, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        uint32_t t0 = (uint32_t)(((uint64_t)nt * tid) / PVS_CPU_THREADS);
        uint32_t t1 = (uint32_t)(((uint64_t)nt * (tid + 1u)) / PVS_CPU_THREADS);
        float cos_t[512], cos_m[512], cos_n[512];
        for (uint32_t tr = t0; tr < t1; tr++) {
            const float *ai = a0_all + (size_t)tr * 6u;
            const float *fl = fl_all + (size_t)tr * 12u;
            const float *mt = mt_all + (size_t)tr * 8u;
            int mod = (int)rintf(mt[0]);
            double etap = mt[1], lam = mt[2], ag = mt[3], lm2 = mt[4], lr = mt[5], bc = mt[6], dc = mt[7];
            double ilam = 1.0 / lam, ilr = (mod == 3) ? 1.0 / lr : 0.0, gp = etap / lam;
            double om = fl[9];
            double A0[6], ev0[3], Q0[9], psi[6];
            for (int k = 0; k < 6; k++) A0[k] = ai[k];
            pvs_sym3_jac(A0, ev0, Q0);
            double lev[3] = {log(ev0[0]), log(ev0[1]), log(ev0[2])};
            pvs_sym3_rec(Q0, lev, psi);
            double Lb[9]; for (int k = 0; k < 9; k++) Lb[k] = fl[k];

            if (use_vforce && om > 0.0 && nst <= 512u) {
                int nsi = (int)nst;
                for (uint32_t st = 0u; st < nst; st++) {
                    cos_t[st] = (float)(om * st * dt);
                    cos_m[st] = (float)(om * (st + 0.5) * dt);
                    cos_n[st] = (float)(om * (st + 1.0) * dt);
                }
                vvcosf(cos_t, cos_t, &nsi); vvcosf(cos_m, cos_m, &nsi); vvcosf(cos_n, cos_n, &nsi);
            }
            for (uint32_t st = 0u; st < nst; st++) {
                double s0 = 1.0, sm = 1.0, s1 = 1.0;
                if (om > 0.0) {
                    if (use_vforce && nst <= 512u) { s0 = cos_t[st]; sm = cos_m[st]; s1 = cos_n[st]; }
                    else { s0 = cos(om * st * dt); sm = cos(om * (st + 0.5) * dt); s1 = cos(om * (st + 1.0) * dt); }
                }
                double L0[9], Lm[9], L1[9];
                for (int k = 0; k < 9; k++) { L0[k] = Lb[k] * s0; Lm[k] = Lb[k] * sm; L1[k] = Lb[k] * s1; }
                double k1[6], k2[6], k3[6], k4[6], pt[6];
                pvs_logconf_rhs(psi, L0, mod, ilam, ag, lm2, ilr, bc, dc, k1);
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt * k1[i];
                pvs_logconf_rhs(pt, Lm, mod, ilam, ag, lm2, ilr, bc, dc, k2);
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + 0.5 * dt * k2[i];
                pvs_logconf_rhs(pt, Lm, mod, ilam, ag, lm2, ilr, bc, dc, k3);
                for (int i = 0; i < 6; i++) pt[i] = psi[i] + dt * k3[i];
                pvs_logconf_rhs(pt, L1, mod, ilam, ag, lm2, ilr, bc, dc, k4);
                for (int i = 0; i < 6; i++) psi[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            double evf[3], Qf[9], Af[6];
            pvs_sym3_jac(psi, evf, Qf);
            double eaf[3] = {exp(evf[0]), exp(evf[1]), exp(evf[2])};
            pvs_sym3_rec(Qf, eaf, Af);
            double trA = eaf[0] + eaf[1] + eaf[2];
            double fp = (mod == 2) ? ((lm2 - 3.0) / fmax(lm2 - trA, 1e-12 * lm2)) : 1.0;
            double tau[6] = {gp * (fp * Af[0] - 1.0), gp * (fp * Af[1] - 1.0), gp * (fp * Af[2] - 1.0),
                             gp * fp * Af[3], gp * fp * Af[4], gp * fp * Af[5]};
            for (int k = 0; k < 6; k++) { ao[tr * 6u + k] = (float)Af[k]; so[tr * 6u + k] = (float)tau[k]; }
            double n1 = tau[0] - tau[1], n2 = tau[1] - tau[2];
            double gd = fl[10] != 0.0f ? fl[10] : fl[1], ed = fl[11] != 0.0f ? fl[11] : fl[0];
            float *ob = oo + (size_t)tr * 6u;
            ob[0] = (float)n1; ob[1] = (float)n2;
            ob[2] = (fabs(gd) >= FLT_MIN) ? (float)(tau[3] / gd) : 0.0f;
            ob[3] = (fabs(ed) >= FLT_MIN) ? (float)(n1 / ed) : 0.0f;
            ob[4] = (float)fmin(eaf[0], fmin(eaf[1], eaf[2]));
            ob[5] = (float)trA;
        }
    });
}

// ---------------------------------------------------------------------------
// Unified Side Execution, Corruption, Verification & Sampling
// ---------------------------------------------------------------------------

static bm_status pvs_run_ours_once(pvs_state *s)
{
    switch (s->kind) {
    case PVS_BEADSPRING:
        return bm_gpu_polymer_beadspring_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->o0),
            pvs_buf(s->o1), pvs_buf(s->o2), pvs_null(), &s->bs_p, NULL);
    case PVS_SCFT:
        return bm_gpu_polymer_scft_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->o0),
            pvs_buf(s->o1), pvs_buf(s->o2), pvs_buf(s->o3), pvs_null(),
            &s->sc_p, NULL);
    case PVS_FLORY:
        return bm_gpu_polymer_flory_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->o0), pvs_buf(s->o1), pvs_null(), pvs_null(), pvs_null(),
            &s->fl_p, NULL);
    case PVS_RHEOLOGY:
        return bm_gpu_polymer_rheology_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->o0), pvs_buf(s->o1), pvs_buf(s->o2), pvs_null(),
            pvs_null(), &s->rh_p, NULL);
    case PVS_WLC:
        return bm_gpu_polymer_wlc_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_null(),
            pvs_buf(s->o0), pvs_buf(s->o1), pvs_buf(s->o2), pvs_buf(s->o3),
            pvs_buf(s->o4), &s->wl_p, NULL);
    case PVS_CONSTITUTIVE:
        return bm_gpu_polymer_constitutive_f32(
            s->ctx, pvs_buf(s->in0), pvs_buf(s->in1), pvs_buf(s->in2),
            pvs_buf(s->o0), pvs_buf(s->o1), pvs_buf(s->o2), pvs_null(),
            &s->co_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status pvs_run_base_once(pvs_state *s, pvs_cand cand)
{
    switch (s->kind) {
    case PVS_BEADSPRING:
        if (cand >= PC_MPSG_EXL1) return pvs_bs_mps_run(s, cand);
        pvs_bs_cpu_run(s, cand == PC_VFORCE_10C, (float *)s->b0.contents,
                       (float *)s->b1.contents, (float *)s->b2.contents);
        return BM_OK;
    case PVS_SCFT:
        if (cand >= PC_MPSG_EXL1) return pvs_scft_mps_run(s, cand);
        pvs_scft_cpu_run(s, cand == PC_VDSP_10C, (float *)s->b0.contents,
                         (float *)s->b1.contents, (float *)s->b2.contents,
                         (float *)s->b3.contents);
        return BM_OK;
    case PVS_FLORY:
        pvs_flory_cpu_run(s, cand == PC_VFORCE_LAPACK_10C,
                          (float *)s->b0.contents, (float *)s->b1.contents);
        return BM_OK;
    case PVS_RHEOLOGY:
        if (cand >= PC_MPSG_EXL1) return pvs_rheo_mps_run(s, cand);
        pvs_rheo_cpu_run(s, cand == PC_VFORCE_CBLAS_10C, (float *)s->b0.contents,
                         (float *)s->b1.contents, (float *)s->b2.contents);
        return BM_OK;
    case PVS_WLC:
        if (cand >= PC_MPSG_EXL1) {
            MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_pvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            pvs_bundle_encode(mcb, &s->mb0, &s->ma0, cand);
            return pvs_wait_mps_cb(mcb);
        }
        pvs_wlc_cpu_run(s, cand == PC_VFORCE_10C, (float *)s->b0.contents,
                        (float *)s->b1.contents, (float *)s->b2.contents,
                        (float *)s->b3.contents, (float *)s->b4.contents);
        return BM_OK;
    case PVS_CONSTITUTIVE:
        pvs_const_cpu_run(s, cand == PC_VFORCE_10C, (float *)s->b0.contents,
                          (float *)s->b1.contents, (float *)s->b2.contents);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void pvs_corrupt_side(pvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int pvs_verify_side(const pvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = ((side == VS_OURS ? s->o1 : s->b1) != nil)
                          ? (const float *)((side == VS_OURS) ? s->o1.contents : s->b1.contents) : NULL;
    const float *p2 = ((side == VS_OURS ? s->o2 : s->b2) != nil)
                          ? (const float *)((side == VS_OURS) ? s->o2.contents : s->b2.contents) : NULL;
    const float *p3 = ((side == VS_OURS ? s->o3 : s->b3) != nil)
                          ? (const float *)((side == VS_OURS) ? s->o3.contents : s->b3.contents) : NULL;
    const float *p4 = ((side == VS_OURS ? s->o4 : s->b4) != nil)
                          ? (const float *)((side == VS_OURS) ? s->o4.contents : s->b4.contents) : NULL;

    double e0 = pvs_rel_l2(p0, s->ref0, s->ref0_n);
    double e1 = (p1 && s->ref1) ? pvs_rel_l2(p1, s->ref1, s->ref1_n) : 0.0;
    double e2 = (p2 && s->ref2) ? pvs_rel_l2(p2, s->ref2, s->ref2_n) : 0.0;
    double e3 = (p3 && s->ref3) ? pvs_rel_l2(p3, s->ref3, s->ref3_n) : 0.0;
    double e4 = (p4 && s->ref4) ? pvs_rel_l2(p4, s->ref4, s->ref4_n) : 0.0;
    double emax = fmax(fmax(e0, e1), fmax(fmax(e2, e3), e4));
    double lim = (s->kind == PVS_FLORY) ? 2.0e-2 : 5.0e-3;
    int pass = isfinite(emax) && emax <= lim;
    snprintf(note, nsz, "rel_l2=%.2e (lim %.1e)", emax, lim);
    return pass;
}

static bm_status pvs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    @autoreleasepool {
        pvs_state *s = (pvs_state *)raw;
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status st = (side == VS_OURS)
                               ? pvs_run_ours_once(s)
                               : pvs_run_base_once(s, s->best_cand);
            if (st != BM_OK) return st;
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_polymer_prepare
// ---------------------------------------------------------------------------

bm_status vs_polymer_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "null request or pair");
            return BM_ERR_ARG;
        }
        pvs_kind kind;
        int need_dims = 0;
        bm_polymer_mode ctx_mode = BM_POLYMER_HETERO;
        if (strcmp(request->name, "polymer.hetero.beadspring.f32") == 0) {
            kind = PVS_BEADSPRING; need_dims = 3;
        } else if (strcmp(request->name, "gpu.polymer.scft.f32") == 0) {
            kind = PVS_SCFT; need_dims = 4; ctx_mode = BM_POLYMER_GPU;
        } else if (strcmp(request->name, "polymer.hetero.flory.f32") == 0) {
            kind = PVS_FLORY; need_dims = 2;
        } else if (strcmp(request->name, "polymer.hetero.rheology.f32") == 0) {
            kind = PVS_RHEOLOGY; need_dims = 3;
        } else if (strcmp(request->name, "polymer.hetero.wlc.f32") == 0) {
            kind = PVS_WLC; need_dims = 1;
        } else if (strcmp(request->name, "polymer.hetero.constitutive.f32") == 0) {
            kind = PVS_CONSTITUTIVE; need_dims = 2;
        } else {
            snprintf(message, message_size, "unknown polymer case '%s'", request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != need_dims) {
            snprintf(message, message_size, "%s expects %d dimensions, got %d",
                     request->name, need_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < need_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] > (uint64_t)(UINT32_MAX - 1u)) {
                snprintf(message, message_size, "dimension %d out of uint32 bounds", i);
                return BM_ERR_ARG;
            }
        }
        bm_status st = pvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        pvs_state *s = (pvs_state *)calloc(1u, sizeof(pvs_state));
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        st = bm_gpu_polymer_create((__bridge void *)g_pvs_dev,
                                   (__bridge void *)g_pvs_q, ctx_mode, &s->ctx,
                                   message, message_size);
        if (st != BM_OK) { pvs_release(s); return st; }

        uint64_t seed = 0x504F4C594D455201ull ^ ((uint64_t)kind << 48);
        pvs_cand cands[PVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == PVS_BEADSPRING) {
            uint32_t nc = (uint32_t)request->dims[0], nb = (uint32_t)request->dims[1], nst = (uint32_t)request->dims[2];
            s->bs_p = bm_polymer_beadspring_params_default(nc, nb, nst, 0.005f);
            float box_l = fmaxf(24.0f, 0.55f * (float)nb + 4.0f);
            s->bs_p.box_len = box_l; s->bs_p.kappa_bend = 1.5f; s->bs_p.seed = 197001ull;
            if (bm_polymer_beadspring_params_check(&s->bs_p) != BM_OK) {
                snprintf(message, message_size, "beadspring dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bpv = (uint64_t)nc * nb * 3ull * 4ull;
            uint64_t bob = (uint64_t)nc * 8ull * 4ull;
            uint64_t bnoi = (uint64_t)nst * bpv;
            if (8ull * bpv + 3ull * bob + bnoi > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "beadspring exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)bpv); s->in1 = pvs_alloc_shared((size_t)bpv);
            s->o0 = pvs_alloc_shared((size_t)bpv);  s->o1 = pvs_alloc_shared((size_t)bpv);
            s->o2 = pvs_alloc_shared((size_t)bob);
            s->b0 = pvs_alloc_shared((size_t)bpv);  s->b1 = pvs_alloc_shared((size_t)bpv);
            s->b2 = pvs_alloc_shared((size_t)bob);
            s->bs_p_tmp = pvs_alloc_shared((size_t)bpv); s->bs_v_tmp = pvs_alloc_shared((size_t)bpv);
            s->bs_noise = pvs_alloc_shared((size_t)bnoi);
            s->ref0 = (float *)malloc((size_t)bpv); s->ref1 = (float *)malloc((size_t)bpv);
            s->ref2 = (float *)malloc((size_t)bob);
            s->bs_scratch = (float *)malloc((size_t)PVS_CPU_THREADS * nb * 3u * sizeof(float));
            s->bs_cell_head = (int *)malloc((size_t)PVS_CPU_THREADS * 512u * sizeof(int));
            s->bs_cell_next = (int *)malloc((size_t)PVS_CPU_THREADS * nb * sizeof(int));
            s->ref0_n = (size_t)nc * nb * 3u; s->ref1_n = (size_t)nc * nb * 3u; s->ref2_n = (size_t)nc * 8u;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->bs_p_tmp || !s->bs_v_tmp || !s->bs_noise || !s->ref0 || !s->ref1 || !s->ref2 ||
                !s->bs_scratch || !s->bs_cell_head || !s->bs_cell_next) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            // Compact helical self-avoiding initial chains (safe bond length ~ 0.96, no WCA overlap!)
            float *pi = (float *)s->in0.contents, *vi = (float *)s->in1.contents;
            for (uint32_t c = 0u; c < nc; c++) {
                double cx = (double)box_l * pvs_u01(&seed), cy = (double)box_l * pvs_u01(&seed), cz = (double)box_l * pvs_u01(&seed);
                for (uint32_t i = 0u; i < nb; i++) {
                    size_t k = ((size_t)c * nb + i) * 3u;
                    double th = 0.55 * (double)i + 0.1 * (double)c;
                    pi[k + 0u] = (float)(cx + 1.55 * cos(th));
                    pi[k + 1u] = (float)(cy + 1.55 * sin(th));
                    pi[k + 2u] = (float)(cz + 0.44 * (double)i);
                    vi[k + 0u] = (float)(0.25 * (pvs_u01(&seed) - 0.5));
                    vi[k + 1u] = (float)(0.25 * (pvs_u01(&seed) - 0.5));
                    vi[k + 2u] = (float)(0.25 * (pvs_u01(&seed) - 0.5));
                }
            }
            float *noi = (float *)s->bs_noise.contents;
            for (uint32_t st_i = 0u; st_i < nst; st_i++) {
                for (uint32_t c = 0u; c < nc; c++) {
                    for (uint32_t i = 0u; i < nb; i++) {
                        float g3[3];
                        pvs_philox_gauss3(c, i, st_i, s->bs_p.seed, g3);
                        size_t idx = (((size_t)st_i * nc + c) * nb + i) * 3u;
                        noi[idx + 0u] = g3[0]; noi[idx + 1u] = g3[1]; noi[idx + 2u] = g3[2];
                    }
                }
            }
            pvs_bs_cpu_run(s, 0, s->ref0, s->ref1, s->ref2);
            if (pvs_build_mps_bs(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1; cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;   cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(4ull * bpv + bob);
            flops = (double)nc * (double)nb * (double)(nst + 1u) * 260.0;
        } else if (kind == PVS_SCFT) {
            uint32_t nx = (uint32_t)request->dims[0], ny = (uint32_t)request->dims[1];
            uint32_t ns = (uint32_t)request->dims[2], nit = (uint32_t)request->dims[3];
            s->sc_p = bm_polymer_scft_params_default(nx, ny, ns, nit, 0.5f, 14.0f);
            s->sc_p.anderson_m = 4u; s->sc_p.tol = 0.0f;
            if (bm_polymer_scft_params_check(&s->sc_p) != BM_OK) {
                snprintf(message, message_size, "scft dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint32_t na = (uint32_t)(lround((double)ns * 0.5));
            if (na & 1u) na++;
            if (na < 2u) na = 2u;
            if (na > ns - 2u) na = ns - 2u;
            s->sc_na = na; s->sc_nb = ns - na;
            uint64_t nv = (uint64_t)nx * ny, bg = nv * 4ull;
            uint64_t btraj = (uint64_t)(ns + 1u) * bg;
            if (28ull * bg + btraj + 16ull * bg > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "scft exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)bg); s->in1 = pvs_alloc_shared((size_t)bg);
            s->o0 = pvs_alloc_shared((size_t)bg);  s->o1 = pvs_alloc_shared((size_t)bg);
            s->o2 = pvs_alloc_shared((size_t)bg);  s->o3 = pvs_alloc_shared((size_t)bg);
            s->b0 = pvs_alloc_shared((size_t)bg);  s->b1 = pvs_alloc_shared((size_t)bg);
            s->b2 = pvs_alloc_shared((size_t)bg);  s->b3 = pvs_alloc_shared((size_t)bg);
            s->sc_m_expa = pvs_alloc_shared((size_t)bg); s->sc_m_expb = pvs_alloc_shared((size_t)bg);
            s->ref0 = (float *)malloc((size_t)bg); s->ref1 = (float *)malloc((size_t)bg);
            s->ref2 = (float *)malloc((size_t)bg); s->ref3 = (float *)malloc((size_t)bg);
            s->sc_qtraj = (float *)malloc((size_t)btraj);
            s->sc_qd0 = (float *)malloc((size_t)bg); s->sc_qd1 = (float *)malloc((size_t)bg);
            s->sc_exp_a = (float *)malloc((size_t)bg); s->sc_exp_b = (float *)malloc((size_t)bg);
            s->sc_kern_a = (float *)malloc((size_t)bg); s->sc_kern_b = (float *)malloc((size_t)bg);
            s->sc_wp = (float *)malloc((size_t)bg); s->sc_wm = (float *)malloc((size_t)bg);
            s->sc_dp = (float *)malloc((size_t)bg); s->sc_dm = (float *)malloc((size_t)bg);
            s->sc_hist = (float *)malloc((size_t)(4u * 4u * bg));
            s->sc_fft_re = (float *)malloc((size_t)bg); s->sc_fft_im = (float *)malloc((size_t)bg);
            s->sc_tw_x_re = (float *)malloc(nx * 4u); s->sc_tw_x_im = (float *)malloc(nx * 4u);
            s->sc_tw_y_re = (float *)malloc(ny * 4u); s->sc_tw_y_im = (float *)malloc(ny * 4u);
            s->sc_log2x = (vDSP_Length)__builtin_ctz(nx);
            s->sc_log2y = (vDSP_Length)__builtin_ctz(ny);
            s->sc_vdsp_setup = vDSP_create_fftsetup(s->sc_log2x > s->sc_log2y ? s->sc_log2x : s->sc_log2y, kFFTRadix2);
            s->ref0_n = s->ref1_n = s->ref2_n = s->ref3_n = (size_t)nv;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 || !s->o3 || !s->b0 || !s->b1 || !s->b2 || !s->b3 ||
                !s->sc_m_expa || !s->sc_m_expb || !s->ref0 || !s->ref1 || !s->ref2 || !s->ref3 ||
                !s->sc_qtraj || !s->sc_qd0 || !s->sc_qd1 || !s->sc_exp_a || !s->sc_exp_b ||
                !s->sc_kern_a || !s->sc_kern_b || !s->sc_wp || !s->sc_wm || !s->sc_dp || !s->sc_dm ||
                !s->sc_hist || !s->sc_fft_re || !s->sc_fft_im || !s->sc_tw_x_re || !s->sc_tw_x_im ||
                !s->sc_tw_y_re || !s->sc_tw_y_im || !s->sc_vdsp_setup) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            float *wai = (float *)s->in0.contents, *wbi = (float *)s->in1.contents;
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    double v = 0.8 * cos(PVS_TWO_PI * (double)x / nx) + 0.2 * cos(PVS_TWO_PI * (double)y / ny);
                    wai[(size_t)y * nx + x] = (float)v;
                    wbi[(size_t)y * nx + x] = (float)(-v);
                }
            }
            for (uint32_t k = 0u; k < nx; k++) { s->sc_tw_x_re[k] = (float)cos(PVS_TWO_PI * k / nx); s->sc_tw_x_im[k] = (float)sin(PVS_TWO_PI * k / nx); }
            for (uint32_t k = 0u; k < ny; k++) { s->sc_tw_y_re[k] = (float)cos(PVS_TWO_PI * k / ny); s->sc_tw_y_im[k] = (float)sin(PVS_TWO_PI * k / ny); }
            const float dsa = 0.5f / (float)na, dsb = 0.5f / (float)s->sc_nb;
            const double dkx = PVS_TWO_PI / s->sc_p.lx, dky = PVS_TWO_PI / s->sc_p.ly;
            for (uint32_t ky = 0u; ky < ny; ky++) {
                int iy = (ky <= (ny >> 1u)) ? (int)ky : (int)ky - (int)ny;
                for (uint32_t kx = 0u; kx < nx; kx++) {
                    int ix = (kx <= (nx >> 1u)) ? (int)kx : (int)kx - (int)nx;
                    double k2 = ((double)ix * dkx) * ((double)ix * dkx) + ((double)iy * dky) * ((double)iy * dky);
                    s->sc_kern_a[(size_t)ky * nx + kx] = (float)exp(-(double)dsa * s->sc_p.rg2 * k2);
                    s->sc_kern_b[(size_t)ky * nx + kx] = (float)exp(-(double)dsb * s->sc_p.rg2 * k2);
                }
            }
            pvs_scft_cpu_run(s, 1, s->ref0, s->ref1, s->ref2, s->ref3);
            if (pvs_build_mps_scft(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1; cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;   cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VDSP_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(nit * 2u * ns) * (double)(2ull * bg);
            flops = (double)nit * (double)(2u * ns) * 10.0 * (double)nv * log2((double)nv);
        } else if (kind == PVS_FLORY) {
            uint32_t nb = (uint32_t)request->dims[0], mc = (uint32_t)request->dims[1];
            s->fl_p = bm_polymer_flory_params_default(nb, mc);
            s->fl_p.max_iters = 32u; s->fl_p.tol = 1e-5f;
            if (bm_polymer_flory_params_check(&s->fl_p) != BM_OK) {
                snprintf(message, message_size, "flory dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bp = (uint64_t)nb * mc * 4ull, bc = (uint64_t)nb * mc * mc * 4ull, bt = (uint64_t)nb * 6ull * 4ull;
            if (5ull * bp + bc + 3ull * bt > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "flory exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)bp); s->in1 = pvs_alloc_shared((size_t)bp);
            s->in2 = pvs_alloc_shared((size_t)bc);
            s->o0 = pvs_alloc_shared((size_t)bt);  s->o1 = pvs_alloc_shared((size_t)bp);
            s->b0 = pvs_alloc_shared((size_t)bt);  s->b1 = pvs_alloc_shared((size_t)bp);
            s->ref0 = (float *)malloc((size_t)bt); s->ref1 = (float *)malloc((size_t)bp);
            s->ref0_n = (size_t)nb * 6u; s->ref1_n = (size_t)nb * mc;
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            float *p0 = (float *)s->in0.contents, *nl = (float *)s->in1.contents, *ch = (float *)s->in2.contents;
            for (uint32_t b = 0u; b < nb; b++) {
                double sm = 0.0;
                for (uint32_t i = 0u; i < mc; i++) {
                    double v = 0.25 + 0.75 * pvs_u01(&seed);
                    p0[(size_t)b * mc + i] = (float)v; sm += v;
                    nl[(size_t)b * mc + i] = (i + 1u == mc) ? 1.0f : (float)(4.0 + 6.0 * pvs_u01(&seed));
                }
                for (uint32_t i = 0u; i < mc; i++) p0[(size_t)b * mc + i] /= (float)sm;
                float *cm = ch + (size_t)b * mc * mc;
                for (uint32_t i = 0u; i < mc; i++) {
                    cm[(size_t)i * mc + i] = 0.0f;
                    for (uint32_t j = i + 1u; j < mc; j++) {
                        float cij = (float)(0.25 + 0.95 * pvs_u01(&seed));
                        cm[(size_t)i * mc + j] = cm[(size_t)j * mc + i] = cij;
                    }
                }
            }
            pvs_flory_cpu_run(s, 0, s->ref0, s->ref1);
            cands[n_cands++] = PC_VFORCE_LAPACK_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(3ull * bp + bc + bt);
            flops = (double)nb * ((double)mc * mc * mc * 40.0 + 400.0);
        } else if (kind == PVS_RHEOLOGY) {
            uint32_t ns = (uint32_t)request->dims[0], nf = (uint32_t)request->dims[1], nm = (uint32_t)request->dims[2];
            s->rh_p = bm_polymer_rheology_params_default(ns, nf, nm);
            if (bm_polymer_rheology_params_check(&s->rh_p) != BM_OK) {
                snprintf(message, message_size, "rheology dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bsm = (uint64_t)ns * 8ull * 4ull, bf = (uint64_t)nf * 4ull;
            uint64_t bo = (uint64_t)ns * nf * 4ull, bmod = (uint64_t)ns * nm * 4ull;
            if (bsm + 2ull * bf + 9ull * bo + 3ull * bmod > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "rheology exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)bsm); s->in1 = pvs_alloc_shared((size_t)bf);
            s->in2 = pvs_alloc_shared((size_t)bf);
            s->o0 = pvs_alloc_shared((size_t)bo); s->o1 = pvs_alloc_shared((size_t)bo); s->o2 = pvs_alloc_shared((size_t)bo);
            s->b0 = pvs_alloc_shared((size_t)bo); s->b1 = pvs_alloc_shared((size_t)bo); s->b2 = pvs_alloc_shared((size_t)bo);
            s->rh_m_g = pvs_alloc_shared((size_t)bmod); s->rh_m_t = pvs_alloc_shared((size_t)bmod);
            s->rh_m_it = pvs_alloc_shared((size_t)bmod);
            s->ref0 = (float *)malloc((size_t)bo); s->ref1 = (float *)malloc((size_t)bo); s->ref2 = (float *)malloc((size_t)bo);
            s->rh_tmp_buf = (float *)malloc((size_t)PVS_CPU_THREADS * nf * 4u * sizeof(float));
            s->ref0_n = s->ref1_n = s->ref2_n = (size_t)ns * nf;
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 || !s->b0 || !s->b1 || !s->b2 ||
                !s->rh_m_g || !s->rh_m_t || !s->rh_m_it || !s->ref0 || !s->ref1 || !s->ref2 || !s->rh_tmp_buf) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            float *sm = (float *)s->in0.contents, *om = (float *)s->in1.contents, *tm = (float *)s->in2.contents;
            for (uint32_t i = 0u; i < ns; i++) {
                float *r = sm + (size_t)i * 8u;
                uint32_t k = i % 3u;
                r[0] = (float)k; r[1] = (float)(80.0 + 120.0 * pvs_u01(&seed));
                r[2] = (float)(0.2 + 2.0 * pvs_u01(&seed));
                r[3] = (k == 1u) ? 0.20f : ((k == 2u) ? (float)(10.0 + 20.0 * pvs_u01(&seed)) : 0.0f);
                r[4] = (k == 1u) ? 0.55f : 0.0f;
                r[5] = 0.0f; r[6] = 0.0f; r[7] = 0.0f;
            }
            for (uint32_t j = 0u; j < nf; j++) {
                double f = (double)j / (double)(nf > 1u ? nf - 1u : 1u);
                om[j] = (float)(1e-2 * pow(10.0, 5.0 * f));
                tm[j] = (float)(1e-4 * pow(10.0, 5.0 * f));
            }
            pvs_rheo_cpu_run(s, 0, s->ref0, s->ref1, s->ref2);
            if (pvs_build_mps_rheo(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1; cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;   cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VFORCE_CBLAS_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(bsm + 2ull * bf + 3ull * bo);
            flops = (double)ns * (double)nf * (double)nm * 16.0;
        } else if (kind == PVS_WLC) {
            uint32_t n = (uint32_t)request->dims[0];
            s->wl_p = bm_polymer_wlc_params_default(n, BM_POLYMER_WLC_BOUCHIAT_EWLC);
            if (bm_polymer_wlc_params_check(&s->wl_p) != BM_OK) {
                snprintf(message, message_size, "wlc dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bn = (uint64_t)n * 4ull;
            if (17ull * bn > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "wlc exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)bn); s->in1 = pvs_alloc_shared((size_t)bn);
            s->o0 = pvs_alloc_shared((size_t)bn); s->o1 = pvs_alloc_shared((size_t)bn);
            s->o2 = pvs_alloc_shared((size_t)bn); s->o3 = pvs_alloc_shared((size_t)bn); s->o4 = pvs_alloc_shared((size_t)bn);
            s->b0 = pvs_alloc_shared((size_t)bn); s->b1 = pvs_alloc_shared((size_t)bn);
            s->b2 = pvs_alloc_shared((size_t)bn); s->b3 = pvs_alloc_shared((size_t)bn); s->b4 = pvs_alloc_shared((size_t)bn);
            s->ref0 = (float *)malloc((size_t)bn); s->ref1 = (float *)malloc((size_t)bn);
            s->ref2 = (float *)malloc((size_t)bn); s->ref3 = (float *)malloc((size_t)bn); s->ref4 = (float *)malloc((size_t)bn);
            s->ref0_n = s->ref1_n = s->ref2_n = s->ref3_n = s->ref4_n = n;
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 || !s->o3 || !s->o4 ||
                !s->b0 || !s->b1 || !s->b2 || !s->b3 || !s->b4 ||
                !s->ref0 || !s->ref1 || !s->ref2 || !s->ref3 || !s->ref4) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            float *qx = (float *)s->in0.contents, *qf = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < n; i++) {
                qx[i] = (float)(0.05 + 0.99 * pvs_u01(&seed));
                qf[i] = (float)(0.05 + 50.0 * pvs_u01(&seed));
            }
            pvs_wlc_cpu_run(s, 0, s->ref0, s->ref1, s->ref2, s->ref3, s->ref4);
            if (pvs_build_mps_wlc(s)) {
                s->has_mps = 1;
                cands[n_cands++] = PC_MPSG_EXL1; cands[n_cands++] = PC_MPSG_EXL0;
                cands[n_cands++] = PC_MPSG_L1;   cands[n_cands++] = PC_MPSG_L0;
            }
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(7ull * bn);
            flops = (double)n * 380.0;
        } else {
            // PVS_CONSTITUTIVE: Trajectories x Steps
            uint32_t nt = (uint32_t)request->dims[0], nst = (uint32_t)request->dims[1];
            s->co_p = bm_polymer_constitutive_params_default(nt, nst, 0.01f);
            if (bm_polymer_constitutive_params_check(&s->co_p) != BM_OK) {
                snprintf(message, message_size, "constitutive dims out of range");
                pvs_release(s); return BM_ERR_ARG;
            }
            uint64_t ba = (uint64_t)nt * 6ull * 4ull, bf = (uint64_t)nt * 12ull * 4ull, bm = (uint64_t)nt * 8ull * 4ull;
            if (10ull * ba + bf + bm > PVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "constitutive exceeds 6 GiB cap");
                pvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = pvs_alloc_shared((size_t)ba); s->in1 = pvs_alloc_shared((size_t)bf); s->in2 = pvs_alloc_shared((size_t)bm);
            s->o0 = pvs_alloc_shared((size_t)ba); s->o1 = pvs_alloc_shared((size_t)ba); s->o2 = pvs_alloc_shared((size_t)ba);
            s->b0 = pvs_alloc_shared((size_t)ba); s->b1 = pvs_alloc_shared((size_t)ba); s->b2 = pvs_alloc_shared((size_t)ba);
            s->ref0 = (float *)malloc((size_t)ba); s->ref1 = (float *)malloc((size_t)ba); s->ref2 = (float *)malloc((size_t)ba);
            s->ref0_n = s->ref1_n = s->ref2_n = (size_t)nt * 6u;
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->o2 ||
                !s->b0 || !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ref2) {
                snprintf(message, message_size, "out of memory"); pvs_release(s); return BM_ERR_MEMORY;
            }
            float *a0 = (float *)s->in0.contents, *fl = (float *)s->in1.contents, *mt = (float *)s->in2.contents;
            memset(fl, 0, (size_t)bf);
            for (uint32_t t = 0u; t < nt; t++) {
                float *a = a0 + (size_t)t * 6u;
                a[0] = 1.0f; a[1] = 1.0f; a[2] = 1.0f; a[3] = a[4] = a[5] = 0.0f;
                float *f = fl + (size_t)t * 12u;
                uint32_t fk = t % 3u;
                if (fk == 0u) { f[1] = (float)(1.5 + 3.0 * pvs_u01(&seed)); f[10] = f[1]; }
                else if (fk == 1u) { float e = (float)(0.20 + 0.20 * pvs_u01(&seed)); f[0] = e; f[4] = f[8] = -0.5f * e; f[11] = e; }
                else { f[1] = (float)(2.0 + 3.0 * pvs_u01(&seed)); f[9] = 1.5f; f[10] = f[1]; }
                float *m = mt + (size_t)t * 8u;
                uint32_t mk = t % 4u;
                m[0] = (float)mk; m[1] = (float)(1.5 + 2.0 * pvs_u01(&seed));
                m[2] = (float)(0.8 + 1.0 * pvs_u01(&seed));
                m[3] = (mk == 1u) ? 0.2f : 0.0f; m[4] = (mk == 2u) ? 100.0f : 0.0f;
                m[5] = (mk == 3u) ? 0.2f : 0.5f; m[6] = (mk == 3u) ? 0.5f : 0.0f; m[7] = -0.5f;
            }
            pvs_const_cpu_run(s, 0, s->ref0, s->ref1, s->ref2);
            cands[n_cands++] = PC_VFORCE_10C;
            cands[n_cands++] = PC_GCD_10C;
            bytes = (double)(4ull * ba + bf + bm);
            flops = (double)nt * (double)nst * 950.0;
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = pvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            pvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) pvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = pvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate; pick fastest passing via shown_4g
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            pvs_cand c = cands[ci];
            bm_status cs = pvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && pvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         pvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < PVS_TRIAL_WARM_NS) {
                    if (pvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[PVS_TRIAL_SAMPLES];
                for (int r = 0; r < PVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = pvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, PVS_TRIAL_SAMPLES, sizeof(double), pvs_cmp_double);
                    med = ts[PVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", pvs_cand_name(c), med);
                double sh = pvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", pvs_cand_name(c));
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
            pvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = pvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base candidate failed: %s",
                     bm_status_str(st));
            pvs_release(s); return st;
        }
        if (request->corrupt == VS_BASE) pvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = pvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Honest 3-call settle after verify (4 total calls <= 4 cap for --cold)
        for (int w = 0; w < 3; w++) (void)pvs_run_ours_once(s);

        pair->state = s;
        pair->sample = pvs_sample;
        pair->release = pvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 pvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
