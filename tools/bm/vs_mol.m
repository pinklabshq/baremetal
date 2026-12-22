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

#include <baremetal/mol.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MVS_CPU_THREADS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 15000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull
#define MVS_MAX_CANDS 8
#define MVS_MAX_RAM_BYTES (6ull << 30)
#define MVS_PI 3.14159265358979323846264338327950288

typedef enum mvs_kind {
    MVS_HETERO_SASA = 0,
    MVS_HETERO_GBSA = 1,
    MVS_GPU_PB = 2,
    MVS_GPU_DOCK = 3,
    MVS_HETERO_KABSCH = 4,
    MVS_HETERO_CONTACT = 5,
} mvs_kind;

typedef enum mvs_cand {
    MC_GCD_10C = 0,
    MC_GCD_1T = 1,
    MC_VFORCE_10C = 2,
    MC_VDSP_10C = 3,
    MC_LAPACK_10C = 4,
    MC_MPSG_L1 = 5,
    MC_MPSG_L0 = 6,
    MC_MPSG_EX_L1 = 7,
    MC_MPSG_EX_L0 = 8,
} mvs_cand;

static id<MTLDevice> g_mvs_dev;
static id<MTLCommandQueue> g_mvs_q;
static id<MTLSharedEvent> g_mvs_ev;
static uint64_t g_mvs_sig;

static bm_status mvs_open_metal(char *message, size_t message_size)
{
    if (g_mvs_dev != nil) return BM_OK;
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
    g_mvs_dev = dev;
    g_mvs_q = q;
    g_mvs_ev = ev;
    return BM_OK;
}

static inline int mvs_is_mpsg(mvs_cand c)
{
    return c >= MC_MPSG_L1 && c <= MC_MPSG_EX_L0;
}

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD_10C: return "gcd.10c";
    case MC_GCD_1T: return "gcd.1t";
    case MC_VFORCE_10C: return "vforce.10c";
    case MC_VDSP_10C: return "vdsp.10c";
    case MC_LAPACK_10C: return "lapack.10c";
    case MC_MPSG_L1: return "mpsg.l1.ev";
    case MC_MPSG_L0: return "mpsg.l0.ev";
    case MC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case MC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static inline uint64_t mvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double mvs_u01(uint64_t *st)
{
    return (double)(mvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int mvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> mvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_mvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_mol_buf mvs_buf(id<MTLBuffer> b)
{
    return (bm_mol_buf){(__bridge void *)b, 0u};
}

static bm_status mvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_mvs_sig;
    [mcb encodeSignalEvent:g_mvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_mvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > MVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers (L1 / L0 / exL1 / exL0 + shared-event spin-wait)
// ---------------------------------------------------------------------------

typedef struct mvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} mvs_mps_bundle;

typedef struct mvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} mvs_mps_args;

static void mvs_mps_bundle_clear(mvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void mvs_mps_args_clear(mvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int mvs_bundle_compile(mvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    mvs_mps_bundle_clear(b);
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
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
        mvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        mvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int mvs_args_bind(mvs_mps_args *a, const mvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    mvs_mps_args_clear(a);
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = feed_td[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = target_td[i];
    }
    a->feeds = fd;
    a->results = rd;
    NSMutableArray<MPSGraphTensorData *> *i1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o1 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *i0 = [NSMutableArray new];
    NSMutableArray<MPSGraphTensorData *> *o0 = [NSMutableArray new];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o1 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) {
        MPSGraphTensorData *td = fd[t];
        if (td == nil) return 0;
        [i0 addObject:td];
    }
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) {
        MPSGraphTensorData *td = rd[t];
        if (td == nil) return 0;
        [o0 addObject:td];
    }
    a->ex_l1_in = i1; a->ex_l1_out = o1;
    a->ex_l0_in = i0; a->ex_l0_out = o0;
    return 1;
}

static void mvs_encode_bundle(MPSCommandBuffer *mcb, const mvs_mps_bundle *b,
                              const mvs_mps_args *a, mvs_cand c)
{
    if (c == MC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == MC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == MC_MPSG_EX_L1) {
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
    } else {
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out
                    executionDescriptor:nil];
    }
}

static bm_status mvs_run_bundle(const mvs_mps_bundle *b, const mvs_mps_args *a,
                                mvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        mvs_encode_bundle(mcb, b, a, c);
        return mvs_wait_mps_cb(mcb);
    }
}

// ---------------------------------------------------------------------------
// Benchmark State Container & Clean Teardown
// ---------------------------------------------------------------------------

typedef struct mvs_state {
    mvs_kind kind;
    mvs_cand base_cand;
    bm_gpu_mol *ctx;

    // Dimensions & params
    bm_mol_sasa_params sasa_p;
    bm_mol_gbsa_params gbsa_p;
    bm_mol_pb_params pb_p;
    bm_mol_fft_dock_params dock_p;
    bm_mol_kabsch_params kabsch_p;
    bm_mol_contact_params contact_p;

    // Ours buffers
    id<MTLBuffer> in0, in1, in2, in3;
    id<MTLBuffer> out0, out1, out2, out3, out4;

    // Base buffers (separate copies so ours & base never alias cache/memory!)
    id<MTLBuffer> b_in0, b_in1, b_in2, b_in3;
    id<MTLBuffer> b_out0, b_out1, b_out2, b_out3, b_out4;
    id<MTLBuffer> b_tmp0, b_tmp1, b_tmp2, b_tmp3;

    // Pre-allocated zero-malloc CPU scratch for GCD/vForce/vDSP/LAPACK baselines
    void *base_ws;
    size_t base_ws_bytes;
    FFTSetup vdsp_fft_setup;
    vDSP_Length vdsp_log2n;

    // MPSGraph bundles
    int has_mps;
    mvs_mps_bundle mps_b;
    mvs_mps_args mps_a;
    uint32_t mps_chunk; // for chunked MPSGraph (contact map / FFT dock)
} mvs_state;

static void mvs_state_free(void *v)
{
    mvs_state *st = (mvs_state *)v;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->ctx != NULL) bm_gpu_mol_free(st->ctx);
        if (st->vdsp_fft_setup != NULL) vDSP_destroy_fftsetup(st->vdsp_fft_setup);
        free(st->base_ws);
        mvs_mps_args_clear(&st->mps_a);
        mvs_mps_bundle_clear(&st->mps_b);
        st->in0 = nil; st->in1 = nil; st->in2 = nil; st->in3 = nil;
        st->out0 = nil; st->out1 = nil; st->out2 = nil; st->out3 = nil; st->out4 = nil;
        st->b_in0 = nil; st->b_in1 = nil; st->b_in2 = nil; st->b_in3 = nil;
        st->b_out0 = nil; st->b_out1 = nil; st->b_out2 = nil; st->b_out3 = nil; st->b_out4 = nil;
        st->b_tmp0 = nil; st->b_tmp1 = nil; st->b_tmp2 = nil; st->b_tmp3 = nil;
        free(st);
    }
}

static inline void mvs_make_rot(double w, double x, double y, double z,
                                float R[9])
{
    double n = sqrt(w * w + x * x + y * y + z * z);
    w /= n; x /= n; y /= n; z /= n;
    R[0] = (float)(w * w + x * x - y * y - z * z);
    R[1] = (float)(2.0 * (x * y - w * z));
    R[2] = (float)(2.0 * (x * z + w * y));
    R[3] = (float)(2.0 * (x * y + w * z));
    R[4] = (float)(w * w - x * x + y * y - z * z);
    R[5] = (float)(2.0 * (y * z - w * x));
    R[6] = (float)(2.0 * (x * z - w * y));
    R[7] = (float)(2.0 * (y * z + w * x));
    R[8] = (float)(w * w - x * x - y * y + z * z);
}

// ---------------------------------------------------------------------------
// Case 1 Baseline: Zero-Malloc 10-Core GCD Shrake-Rupley SASA
// ---------------------------------------------------------------------------

static void base_sasa_gcd(const mvs_state *st, int threads)
{
    const uint32_t N = st->sasa_p.n;
    const uint32_t M = st->sasa_p.n_sphere_pts;
    const float probe = st->sasa_p.probe_radius;
    const float *pr = (const float *)st->b_in0.contents;
    float *area_out = (float *)st->b_out0.contents;
    uint32_t *exp_out = (uint32_t *)st->b_out1.contents;

    // Workspace layout: [pts 4*M f32][cell_off 262145 u32][cell_cur 262144 u32]
    //                   [atom_cid N u32][cell_atoms N u32][sorted_pr 4*N f32]
    const uint32_t MAX_C = 64u * 64u * 64u;
    uint8_t *ws = (uint8_t *)st->base_ws;
    const float *pts = (const float *)ws;
    uint32_t *cell_off = (uint32_t *)(ws + (size_t)M * 16u);
    uint32_t *cell_cur = cell_off + (MAX_C + 1u);
    uint32_t *atom_cid = cell_cur + MAX_C;
    uint32_t *cell_atoms = atom_cid + N;
    float *spr = (float *)(cell_atoms + N);

    float mnx = FLT_MAX, mny = FLT_MAX, mnz = FLT_MAX;
    float mxx = -FLT_MAX, mxy = -FLT_MAX, mxz = -FLT_MAX, rmax = 0.0f;
    for (uint32_t i = 0u; i < N; i++) {
        float x = pr[i * 4u + 0u], y = pr[i * 4u + 1u], z = pr[i * 4u + 2u];
        float r = pr[i * 4u + 3u] + probe;
        if (x < mnx) mnx = x; if (x > mxx) mxx = x;
        if (y < mny) mny = y; if (y > mxy) mxy = y;
        if (z < mnz) mnz = z; if (z > mxz) mxz = z;
        if (r > rmax) rmax = r;
    }
    float sx = mxx - mnx, sy = mxy - mny, sz = mxz - mnz;
    float ms = fmaxf(sx, fmaxf(sy, sz));
    float cs = fmaxf(2.0f * rmax * 1.0001f, ms / 63.0f);
    if (cs <= 0.0f) cs = 1.0f;
    uint32_t nx = (uint32_t)floorf(sx / cs) + 1u;
    uint32_t ny = (uint32_t)floorf(sy / cs) + 1u;
    uint32_t nz = (uint32_t)floorf(sz / cs) + 1u;
    if (nx > 64u) nx = 64u; if (ny > 64u) ny = 64u; if (nz > 64u) nz = 64u;
    uint32_t nc = nx * ny * nz;

    memset(cell_off, 0, (size_t)(nc + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < N; i++) {
        int ix = (int)floorf((pr[i * 4u + 0u] - mnx) / cs);
        int iy = (int)floorf((pr[i * 4u + 1u] - mny) / cs);
        int iz = (int)floorf((pr[i * 4u + 2u] - mnz) / cs);
        if (ix < 0) ix = 0; if (ix >= (int)nx) ix = (int)nx - 1;
        if (iy < 0) iy = 0; if (iy >= (int)ny) iy = (int)ny - 1;
        if (iz < 0) iz = 0; if (iz >= (int)nz) iz = (int)nz - 1;
        uint32_t cid = ((uint32_t)iz * ny + (uint32_t)iy) * nx + (uint32_t)ix;
        atom_cid[i] = cid;
        cell_off[cid + 1u]++;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < nc; c++) {
        acc += cell_off[c + 1u];
        cell_off[c + 1u] = acc;
        cell_cur[c] = cell_off[c];
    }
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t dst = cell_cur[atom_cid[i]]++;
        cell_atoms[dst] = i;
        spr[dst * 4u + 0u] = pr[i * 4u + 0u];
        spr[dst * 4u + 1u] = pr[i * 4u + 1u];
        spr[dst * 4u + 2u] = pr[i * 4u + 2u];
        spr[dst * 4u + 3u] = pr[i * 4u + 3u] + probe;
    }

    const float four_pi_inv_m = (float)((4.0 * MVS_PI) / (double)M);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    uint32_t nblk = threads > 1 ? (uint32_t)threads * 4u : 1u;
    void (^work)(size_t) = ^(size_t blk) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * blk) / nblk);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (blk + 1u)) / nblk);
        float nbx[128], nby[128], nbz[128], nbt[128];
        for (uint32_t i = i0; i < i1; i++) {
            float xi = pr[i * 4u + 0u], yi = pr[i * 4u + 1u], zi = pr[i * 4u + 2u];
            float ri = pr[i * 4u + 3u] + probe;
            int cx = (int)floorf((xi - mnx) / cs);
            int cy = (int)floorf((yi - mny) / cs);
            int cz = (int)floorf((zi - mnz) / cs);
            if (cx < 0) cx = 0; if (cx >= (int)nx) cx = (int)nx - 1;
            if (cy < 0) cy = 0; if (cy >= (int)ny) cy = (int)ny - 1;
            if (cz < 0) cz = 0; if (cz >= (int)nz) cz = (int)nz - 1;
            int xlo = cx > 0 ? cx - 1 : 0, xhi = cx + 1 < (int)nx ? cx + 1 : (int)nx - 1;
            int ylo = cy > 0 ? cy - 1 : 0, yhi = cy + 1 < (int)ny ? cy + 1 : (int)ny - 1;
            int zlo = cz > 0 ? cz - 1 : 0, zhi = cz + 1 < (int)nz ? cz + 1 : (int)nz - 1;
            uint32_t nbc = 0u;
            int buried = 0;
            for (int zz = zlo; zz <= zhi && !buried; zz++) {
                for (int yy = ylo; yy <= yhi && !buried; yy++) {
                    uint32_t bc = ((uint32_t)zz * ny + (uint32_t)yy) * nx;
                    for (int xx = xlo; xx <= xhi && !buried; xx++) {
                        uint32_t s = cell_off[bc + (uint32_t)xx];
                        uint32_t e = cell_off[bc + (uint32_t)xx + 1u];
                        for (uint32_t p = s; p < e; p++) {
                            if (cell_atoms[p] == i) continue;
                            float dx = spr[p * 4u + 0u] - xi;
                            float dy = spr[p * 4u + 1u] - yi;
                            float dz = spr[p * 4u + 2u] - zi;
                            float rj = spr[p * 4u + 3u];
                            float d2 = dx * dx + dy * dy + dz * dz;
                            float rsum = ri + rj;
                            if (d2 >= rsum * rsum) continue;
                            float d = sqrtf(d2);
                            if (rj > d + ri) { buried = 1; break; }
                            if (ri >= d + rj || d == 0.0f) continue;
                            if (nbc < 128u) {
                                nbx[nbc] = dx / d; nby[nbc] = dy / d; nbz[nbc] = dz / d;
                                nbt[nbc] = (d * d + ri * ri - rj * rj) / (2.0f * ri * d);
                                nbc++;
                            }
                        }
                    }
                }
            }
            uint32_t exp_c = 0u;
            if (!buried) {
                for (uint32_t k = 0u; k < M; k++) {
                    float ux = pts[k * 4u + 0u], uy = pts[k * 4u + 1u], uz = pts[k * 4u + 2u];
                    int b_pt = 0;
                    for (uint32_t q = 0u; q < nbc; q++) {
                        if (ux * nbx[q] + uy * nby[q] + uz * nbz[q] > nbt[q]) {
                            b_pt = 1; break;
                        }
                    }
                    if (!b_pt) exp_c++;
                }
            }
            exp_out[i] = exp_c;
            area_out[i] = four_pi_inv_m * ri * ri * (float)exp_c;
        }
    };
    if (threads > 1) dispatch_apply(nblk, dq, work);
    else work(0u);
}

// ---------------------------------------------------------------------------
// Case 2 Baselines: 10-Core GCD + vForce AND Apple MPSGraph OBC-II GBSA
// ---------------------------------------------------------------------------

static inline float base_hct_f32(float r, float a, float b)
{
    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;
    float U = r + b;
    float L = fmaxf(a, fabsf(r - b));
    float invL = 1.0f / L, invU = 1.0f / U;
    float h = 0.5f * ((invL - invU) +
                      0.25f * (r - (b * b) / r) * (invU * invU - invL * invL) +
                      (0.5f / r) * logf(L / U));
    if (a < b - r) h += (1.0f / a - invL);
    return h;
}

static inline float base_hct_d_f32(float r, float a, float b)
{
    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;
    float U = r + b;
    float L = fmaxf(a, fabsf(r - b));
    float invL = 1.0f / L, invU = 1.0f / U;
    return 0.125f * (1.0f + (b * b) / (r * r)) * (invU * invU - invL * invL) -
           (0.25f / (r * r)) * logf(L / U);
}

static void base_gbsa_vforce_gcd(const mvs_state *st, int use_vforce)
{
    const uint32_t N = st->gbsa_p.n;
    const float *pr = (const float *)st->b_in0.contents;
    const float *q = (const float *)st->b_in1.contents;
    const float *sc = (const float *)st->b_in2.contents;
    float *R = (float *)st->b_out0.contents;
    float *F = (float *)st->b_out1.contents;
    const float offset = st->gbsa_p.radius_offset;
    const float alpha = st->gbsa_p.obc_alpha, beta = st->gbsa_p.obc_beta,
                gamma = st->gbsa_p.obc_gamma;
    const float tau = (float)((double)st->gbsa_p.coulomb_const *
                              (1.0 / (double)st->gbsa_p.eps_in -
                               1.0 / (double)st->gbsa_p.eps_out));

    // Pre-allocated workspace: dR[N], B[N], plus per-thread [10][3*N] vForce buffers
    float *ws = (float *)st->base_ws;
    float *dR = ws;
    float *B = ws + N;
    float *vbufs = ws + 2u * N;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const uint32_t T = MVS_CPU_THREADS;

    // Pass 1: Born radii
    dispatch_apply(T, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / T);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / T);
        for (uint32_t i = i0; i < i1; i++) {
            float xi = pr[i * 4u + 0u], yi = pr[i * 4u + 1u], zi = pr[i * 4u + 2u];
            float rraw = pr[i * 4u + 3u], ai = rraw - offset;
            double I_acc = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                if (j == i) continue;
                float dx = xi - pr[j * 4u + 0u], dy = yi - pr[j * 4u + 1u],
                      dz = zi - pr[j * 4u + 2u];
                float r = sqrtf(dx * dx + dy * dy + dz * dz);
                float bj = sc[j] * (pr[j * 4u + 3u] - offset);
                I_acc += (double)base_hct_f32(r, ai, bj);
            }
            float psi = ai * (float)I_acc;
            float u = alpha * psi - beta * psi * psi + gamma * psi * psi * psi;
            float th = tanhf(u);
            float sech2 = 1.0f - th * th;
            float Ri = 1.0f / (1.0f / ai - th / rraw);
            R[i] = Ri;
            dR[i] = Ri * Ri * (ai / rraw) * sech2 *
                    (alpha - 2.0f * beta * psi + 3.0f * gamma * psi * psi);
        }
    });

    // Pass 2: Still energy + direct forces + B[i] (using vForce vvexpf when enabled)
    dispatch_apply(T, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / T);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / T);
        float *d2_arr = vbufs + t * 3u * N;
        float *arg_arr = d2_arr + N;
        float *exp_arr = arg_arr + N;
        int n_int = (int)N;
        for (uint32_t i = i0; i < i1; i++) {
            float xi = pr[i * 4u + 0u], yi = pr[i * 4u + 1u], zi = pr[i * 4u + 2u];
            float qi = q[i], Ri = R[i];
            if (use_vforce) {
                for (uint32_t j = 0u; j < N; j++) {
                    float dx = xi - pr[j * 4u + 0u], dy = yi - pr[j * 4u + 1u],
                          dz = zi - pr[j * 4u + 2u];
                    float d2 = dx * dx + dy * dy + dz * dz;
                    d2_arr[j] = d2;
                    arg_arr[j] = -d2 / (4.0f * Ri * R[j]);
                }
                vvexpf(exp_arr, arg_arr, &n_int);
            }
            double fx = 0.0, fy = 0.0, fz = 0.0;
            double bsum = 0.5 * (double)tau * ((double)qi * qi) / ((double)Ri * Ri);
            for (uint32_t j = 0u; j < N; j++) {
                if (j == i) continue;
                float dx = xi - pr[j * 4u + 0u], dy = yi - pr[j * 4u + 1u],
                      dz = zi - pr[j * 4u + 2u];
                float d2 = use_vforce ? d2_arr[j] : (dx * dx + dy * dy + dz * dz);
                float RR = Ri * R[j];
                float D = d2 / (4.0f * RR);
                float eD = use_vforce ? exp_arr[j] : expf(-D);
                float f2 = d2 + RR * eD;
                float f = sqrtf(f2);
                float qf3 = (qi * q[j]) / (f * f2);
                float dc = -tau * qf3 * (1.0f - 0.25f * eD);
                fx += (double)dc * dx; fy += (double)dc * dy; fz += (double)dc * dz;
                bsum += 0.5 * (double)tau * (double)qf3 * R[j] * eD * (1.0 + D);
            }
            B[i] = dR[i] * (float)bsum;
            F[i * 4u + 0u] = (float)fx;
            F[i * 4u + 1u] = (float)fy;
            F[i * 4u + 2u] = (float)fz;
            F[i * 4u + 3u] = 0.0f;
        }
    });

    // Pass 3: Born-radius chain-rule forces
    dispatch_apply(T, dq, ^(size_t t) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * t) / T);
        uint32_t i1 = (uint32_t)(((uint64_t)N * (t + 1u)) / T);
        for (uint32_t i = i0; i < i1; i++) {
            float xi = pr[i * 4u + 0u], yi = pr[i * 4u + 1u], zi = pr[i * 4u + 2u];
            float ai = pr[i * 4u + 3u] - offset, bi = sc[i] * ai, Bi = B[i];
            double fx = F[i * 4u + 0u], fy = F[i * 4u + 1u], fz = F[i * 4u + 2u];
            for (uint32_t j = 0u; j < N; j++) {
                if (j == i) continue;
                float dx = xi - pr[j * 4u + 0u], dy = yi - pr[j * 4u + 1u],
                      dz = zi - pr[j * 4u + 2u];
                float r = sqrtf(dx * dx + dy * dy + dz * dz);
                if (r <= 0.0f) continue;
                float aj = pr[j * 4u + 3u] - offset, bj = sc[j] * aj;
                float dh_ij = base_hct_d_f32(r, ai, bj);
                float dh_ji = base_hct_d_f32(r, aj, bi);
                float coef = -(Bi * dh_ij + B[j] * dh_ji) / r;
                fx += (double)coef * dx; fy += (double)coef * dy; fz += (double)coef * dz;
            }
            F[i * 4u + 0u] = (float)fx;
            F[i * 4u + 1u] = (float)fy;
            F[i * 4u + 2u] = (float)fz;
        }
    });
}

// Exact Apple MPSGraph OBC-II GBSA (for N <= 2048 so N x N intermediates fit in RAM)
static int mvs_build_gbsa_mps(mvs_state *st)
{
    const uint32_t N = st->gbsa_p.n;
    if (N > 2048u) return 0;
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_pr = @[@(N), @4];
        NSArray<NSNumber *> *sh_n = @[@(N)];
        MPSGraphTensor *t_pr = [g placeholderWithShape:sh_pr
                                              dataType:MPSDataTypeFloat32
                                                  name:@"pr"];
        MPSGraphTensor *t_q = [g placeholderWithShape:sh_n
                                             dataType:MPSDataTypeFloat32
                                                 name:@"q"];
        MPSGraphTensor *t_sc = [g placeholderWithShape:sh_n
                                              dataType:MPSDataTypeFloat32
                                                  name:@"sc"];
        MPSGraphTensor *xyz = [g sliceTensor:t_pr dimension:1 start:0 length:3 name:nil];
        MPSGraphTensor *r_raw = [g squeezeTensor:[g sliceTensor:t_pr dimension:1 start:3 length:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *off_c = [g constantWithScalar:st->gbsa_p.radius_offset dataType:MPSDataTypeFloat32];
        MPSGraphTensor *rho = [g subtractionWithPrimaryTensor:r_raw secondaryTensor:off_c name:nil];
        MPSGraphTensor *srho = [g multiplicationWithPrimaryTensor:t_sc secondaryTensor:rho name:nil];

        // Pairwise distance r_ij [N, N] via ||x_i||^2 + ||x_j||^2 - 2 x_i . x_j
        MPSGraphTensor *x2 = [g reductionSumWithTensor:[g squareWithTensor:xyz name:nil] axis:1 name:nil];
        MPSGraphTensor *gram = [g matrixMultiplicationWithPrimaryTensor:xyz
                                                        secondaryTensor:[g transposeTensor:xyz dimension:0 withDimension:1 name:nil]
                                                                   name:nil];
        MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *d2 = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:x2 secondaryTensor:[g transposeTensor:x2 dimension:0 withDimension:1 name:nil] name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:gram name:nil] name:nil]
                                         secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *eps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *r = [g squareRootWithTensor:[g additionWithPrimaryTensor:d2 secondaryTensor:eps name:nil] name:nil];
        MPSGraphTensor *a_col = [g reshapeTensor:rho withShape:@[@(N), @1] name:nil];
        MPSGraphTensor *b_row = [g reshapeTensor:srho withShape:@[@1, @(N)] name:nil];

        // Mask non-self & r + b > a
        MPSGraphTensor *U = [g additionWithPrimaryTensor:r secondaryTensor:b_row name:nil];
        MPSGraphTensor *L = [g maximumWithPrimaryTensor:a_col secondaryTensor:[g absoluteWithTensor:[g subtractionWithPrimaryTensor:r secondaryTensor:b_row name:nil] name:nil] name:nil];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *invL = [g divisionWithPrimaryTensor:c1 secondaryTensor:L name:nil];
        MPSGraphTensor *invU = [g divisionWithPrimaryTensor:c1 secondaryTensor:U name:nil];
        MPSGraphTensor *b2_r = [g divisionWithPrimaryTensor:[g squareWithTensor:b_row name:nil] secondaryTensor:r name:nil];
        MPSGraphTensor *t1 = [g subtractionWithPrimaryTensor:invL secondaryTensor:invU name:nil];
        MPSGraphTensor *t2 = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.25 dataType:MPSDataTypeFloat32]
                                                secondaryTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:r secondaryTensor:b2_r name:nil]
                                                                                   secondaryTensor:[g subtractionWithPrimaryTensor:[g squareWithTensor:invU name:nil] secondaryTensor:[g squareWithTensor:invL name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *t3 = [g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32] secondaryTensor:r name:nil]
                                                secondaryTensor:[g logarithmWithTensor:[g divisionWithPrimaryTensor:L secondaryTensor:U name:nil] name:nil] name:nil];
        MPSGraphTensor *h_raw = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                                   secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:t1 secondaryTensor:t2 name:nil] secondaryTensor:t3 name:nil] name:nil];
        MPSGraphTensor *in_mask = [g lessThanWithPrimaryTensor:a_col secondaryTensor:[g subtractionWithPrimaryTensor:b_row secondaryTensor:r name:nil] name:nil];
        MPSGraphTensor *h_ext = [g selectWithPredicateTensor:in_mask
                                         truePredicateTensor:[g additionWithPrimaryTensor:h_raw secondaryTensor:[g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:c1 secondaryTensor:a_col name:nil] secondaryTensor:invL name:nil] name:nil]
                                        falsePredicateTensor:h_raw name:nil];
        MPSGraphTensor *valid = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:U secondaryTensor:a_col name:nil]
                                               secondaryTensor:[g greaterThanWithPrimaryTensor:d2 secondaryTensor:[g constantWithScalar:1e-10 dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *H = [g selectWithPredicateTensor:valid truePredicateTensor:h_ext falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *I_vec = [g squeezeTensor:[g reductionSumWithTensor:H axis:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *psi = [g multiplicationWithPrimaryTensor:rho secondaryTensor:I_vec name:nil];
        MPSGraphTensor *psi2 = [g squareWithTensor:psi name:nil];
        MPSGraphTensor *u_t = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:st->gbsa_p.obc_alpha dataType:MPSDataTypeFloat32] secondaryTensor:psi name:nil]
                                           secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-st->gbsa_p.obc_beta dataType:MPSDataTypeFloat32] secondaryTensor:psi2 name:nil]
                                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:st->gbsa_p.obc_gamma dataType:MPSDataTypeFloat32] secondaryTensor:[g multiplicationWithPrimaryTensor:psi2 secondaryTensor:psi name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *th = [g tanhWithTensor:u_t name:nil];
        MPSGraphTensor *sech2 = [g subtractionWithPrimaryTensor:c1 secondaryTensor:[g squareWithTensor:th name:nil] name:nil];
        MPSGraphTensor *invR = [g subtractionWithPrimaryTensor:[g divisionWithPrimaryTensor:c1 secondaryTensor:rho name:nil]
                                               secondaryTensor:[g divisionWithPrimaryTensor:th secondaryTensor:r_raw name:nil] name:nil];
        MPSGraphTensor *R_out = [g divisionWithPrimaryTensor:c1 secondaryTensor:invR name:nil];
        MPSGraphTensor *dpsi = [g additionWithPrimaryTensor:[g constantWithScalar:st->gbsa_p.obc_alpha dataType:MPSDataTypeFloat32]
                                            secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:-2.0 * st->gbsa_p.obc_beta dataType:MPSDataTypeFloat32] secondaryTensor:psi name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:3.0 * st->gbsa_p.obc_gamma dataType:MPSDataTypeFloat32] secondaryTensor:psi2 name:nil] name:nil] name:nil];
        MPSGraphTensor *dR = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g squareWithTensor:R_out name:nil]
                                                                                 secondaryTensor:[g divisionWithPrimaryTensor:rho secondaryTensor:r_raw name:nil] name:nil]
                                              secondaryTensor:[g multiplicationWithPrimaryTensor:sech2 secondaryTensor:dpsi name:nil] name:nil];

        // Pass 2: Still direct forces + B_i
        MPSGraphTensor *R_col = [g reshapeTensor:R_out withShape:@[@(N), @1] name:nil];
        MPSGraphTensor *R_row = [g reshapeTensor:R_out withShape:@[@1, @(N)] name:nil];
        MPSGraphTensor *RR = [g multiplicationWithPrimaryTensor:R_col secondaryTensor:R_row name:nil];
        MPSGraphTensor *D = [g divisionWithPrimaryTensor:d2 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:4.0 dataType:MPSDataTypeFloat32] secondaryTensor:RR name:nil] name:nil];
        MPSGraphTensor *eD = [g exponentWithTensor:[g negativeWithTensor:D name:nil] name:nil];
        MPSGraphTensor *f2 = [g additionWithPrimaryTensor:d2 secondaryTensor:[g multiplicationWithPrimaryTensor:RR secondaryTensor:eD name:nil] name:nil];
        MPSGraphTensor *f = [g squareRootWithTensor:f2 name:nil];
        MPSGraphTensor *qq = [g multiplicationWithPrimaryTensor:[g reshapeTensor:t_q withShape:@[@(N), @1] name:nil]
                                                secondaryTensor:[g reshapeTensor:t_q withShape:@[@1, @(N)] name:nil] name:nil];
        MPSGraphTensor *qf3 = [g divisionWithPrimaryTensor:qq secondaryTensor:[g multiplicationWithPrimaryTensor:f secondaryTensor:f2 name:nil] name:nil];
        double tau = (double)st->gbsa_p.coulomb_const *
                     (1.0 / (double)st->gbsa_p.eps_in - 1.0 / (double)st->gbsa_p.eps_out);
        MPSGraphTensor *c_tau = [g constantWithScalar:tau dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_ntau = [g constantWithScalar:-tau dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ci = [g coordinateAlongAxis:0 withShape:@[@(N), @(N)] name:nil];
        MPSGraphTensor *cj = [g coordinateAlongAxis:1 withShape:@[@(N), @(N)] name:nil];
        MPSGraphTensor *off_d = [g notEqualWithPrimaryTensor:ci secondaryTensor:cj name:nil];
        MPSGraphTensor *z0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *dc_raw = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_ntau secondaryTensor:qf3 name:nil]
                                                    secondaryTensor:[g subtractionWithPrimaryTensor:c1 secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.25 dataType:MPSDataTypeFloat32] secondaryTensor:eD name:nil] name:nil] name:nil];
        MPSGraphTensor *dc = [g selectWithPredicateTensor:off_d truePredicateTensor:dc_raw falsePredicateTensor:z0 name:nil];

        // B_i = dR_i * (0.5 * tau * q_i^2 / R_i^2 + sum_{j!=i} 0.5 * tau * qf3 * R_j * eD * (1 + D))
        MPSGraphTensor *b_pair_raw = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * tau dataType:MPSDataTypeFloat32] secondaryTensor:qf3 name:nil]
                                                        secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:R_row secondaryTensor:eD name:nil]
                                                                                           secondaryTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:D name:nil] name:nil] name:nil];
        MPSGraphTensor *b_pair = [g selectWithPredicateTensor:off_d truePredicateTensor:b_pair_raw falsePredicateTensor:z0 name:nil];
        MPSGraphTensor *b_self = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 * tau dataType:MPSDataTypeFloat32]
                                                  secondaryTensor:[g divisionWithPrimaryTensor:[g squareWithTensor:t_q name:nil]
                                                                               secondaryTensor:[g squareWithTensor:R_out name:nil] name:nil] name:nil];
        MPSGraphTensor *B_vec = [g multiplicationWithPrimaryTensor:dR
                                                   secondaryTensor:[g additionWithPrimaryTensor:b_self secondaryTensor:[g squeezeTensor:[g reductionSumWithTensor:b_pair axis:1 name:nil] axis:1 name:nil] name:nil] name:nil];

        // Pass 3: Born-radius chain-rule derivative dh_ij/dr
        MPSGraphTensor *r2_safe = [g squareWithTensor:r name:nil];
        MPSGraphTensor *dh_raw = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:0.125 dataType:MPSDataTypeFloat32]
                                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:c1 secondaryTensor:[g divisionWithPrimaryTensor:[g squareWithTensor:b_row name:nil] secondaryTensor:r2_safe name:nil] name:nil]
                                                                                                                       secondaryTensor:[g subtractionWithPrimaryTensor:[g squareWithTensor:invU name:nil] secondaryTensor:[g squareWithTensor:invL name:nil] name:nil] name:nil] name:nil]
                                                 secondaryTensor:[g multiplicationWithPrimaryTensor:[g divisionWithPrimaryTensor:[g constantWithScalar:0.25 dataType:MPSDataTypeFloat32] secondaryTensor:r2_safe name:nil]
                                                                                    secondaryTensor:[g logarithmWithTensor:[g divisionWithPrimaryTensor:L secondaryTensor:U name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *dh_ij = [g selectWithPredicateTensor:valid truePredicateTensor:dh_raw falsePredicateTensor:z0 name:nil];
        MPSGraphTensor *dh_ji = [g transposeTensor:dh_ij dimension:0 withDimension:1 name:nil];
        MPSGraphTensor *B_col = [g reshapeTensor:B_vec withShape:@[@(N), @1] name:nil];
        MPSGraphTensor *B_row = [g reshapeTensor:B_vec withShape:@[@1, @(N)] name:nil];
        MPSGraphTensor *chain_c = [g selectWithPredicateTensor:off_d
                                           truePredicateTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:B_col secondaryTensor:dh_ij name:nil]
                                                                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:B_row secondaryTensor:dh_ji name:nil] name:nil]
                                                                                                  secondaryTensor:r name:nil] name:nil]
                                          falsePredicateTensor:z0 name:nil];
        // Total pairwise scalar coefficient C_ij = dc_ij + chain_c_ij
        // F_i = sum_j C_ij (x_i - x_j) = (sum_j C_ij) * x_i - (C * xyz)_i
        MPSGraphTensor *C_mat = [g additionWithPrimaryTensor:dc secondaryTensor:chain_c name:nil];
        MPSGraphTensor *C_sum = [g reductionSumWithTensor:C_mat axis:1 name:nil]; // [N, 1]
        MPSGraphTensor *F_xyz = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:C_sum secondaryTensor:xyz name:nil]
                                                secondaryTensor:[g matrixMultiplicationWithPrimaryTensor:C_mat secondaryTensor:xyz name:nil] name:nil];
        (void)c_tau;
        MPSGraphTensor *F_out = [g concatTensor:F_xyz withTensor:[g constantWithScalar:0.0 shape:@[@(N), @1] dataType:MPSDataTypeFloat32] dimension:1 name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[t_pr, t_q, t_sc];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:sh_pr dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_n dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_n dataType:MPSDataTypeFloat32],
        ];
        if (!mvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[R_out, F_out])) {
            return 0;
        }
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh_pr dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh_n dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:sh_n dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:sh_n dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:sh_pr dataType:MPSDataTypeFloat32],
        ];
        if (!mvs_args_bind(&st->mps_a, &st->mps_b, ftd, ttd)) {
            mvs_mps_bundle_clear(&st->mps_b);
            return 0;
        }
        st->has_mps = 1;
        return 1;
    }
}


// ---------------------------------------------------------------------------
// Case 3 Baselines: Zero-Malloc 10-Core GCD & Apple MPSGraph 3D NPBE Multigrid
// ---------------------------------------------------------------------------

typedef struct mvs_pb_lvl {
    uint32_t nx, ny, nz;
    float h;
    float *phi, *eps, *k2, *rhs, *res;
} mvs_pb_lvl;

static inline float mvs_pb_harm(float a, float b)
{
    float s = a + b;
    return s > 0.0f ? (2.0f * a * b) / s : 0.0f;
}

static inline float mvs_pb_mirror(const float *arr, int x, int y, int z,
                                  uint32_t nx, uint32_t ny, uint32_t nz)
{
    float s = 1.0f;
    if (x < 0) { x = 0; s = -s; } else if (x >= (int)nx) { x = (int)nx - 1; s = -s; }
    if (y < 0) { y = 0; s = -s; } else if (y >= (int)ny) { y = (int)ny - 1; s = -s; }
    if (z < 0) { z = 0; s = -s; } else if (z >= (int)nz) { z = (int)nz - 1; s = -s; }
    return s * arr[((size_t)z * ny + (size_t)y) * nx + (size_t)x];
}

static uint32_t mvs_pb_plan_levels(uint32_t nx, uint32_t ny, uint32_t nz,
                                   float h, mvs_pb_lvl lvls[10],
                                   size_t *total_floats_out)
{
    uint32_t nl = 0u;
    size_t tot = 0u;
    uint32_t cx = nx, cy = ny, cz = nz;
    float ch = h;
    while (nl < 10u) {
        lvls[nl].nx = cx; lvls[nl].ny = cy; lvls[nl].nz = cz; lvls[nl].h = ch;
        lvls[nl].phi = lvls[nl].eps = lvls[nl].k2 = lvls[nl].rhs = lvls[nl].res = NULL;
        size_t V = (size_t)cx * cy * cz;
        // Level 0 reuses b_in0..b_in2 & b_out0, only needs res[V]
        tot += (nl == 0u) ? V : (5u * V);
        nl++;
        if ((cx & 1u) != 0u || (cy & 1u) != 0u || (cz & 1u) != 0u) break;
        if (cx / 2u < 4u || cy / 2u < 4u || cz / 2u < 4u) break;
        cx /= 2u; cy /= 2u; cz /= 2u; ch *= 2.0f;
    }
    if (total_floats_out) *total_floats_out = tot;
    return nl;
}

static void mvs_pb_rb_sweep_gcd(const mvs_pb_lvl *L, int fixed_bc, int nonlin,
                                int color, int threads)
{
    const uint32_t nx = L->nx, ny = L->ny, nz = L->nz;
    const uint32_t xy = nx * ny;
    const float h2 = L->h * L->h;
    float *phi = L->phi;
    const float *eps = L->eps, *k2 = L->k2, *rhs = L->rhs;
    const uint32_t z0 = fixed_bc ? 1u : 0u;
    const uint32_t z1 = fixed_bc ? (nz - 1u) : nz;
    const uint32_t y0 = fixed_bc ? 1u : 0u;
    const uint32_t y1 = fixed_bc ? (ny - 1u) : ny;
    const uint32_t x0 = fixed_bc ? 1u : 0u;
    const uint32_t x1 = fixed_bc ? (nx - 1u) : nx;
    const uint32_t nz_run = z1 > z0 ? (z1 - z0) : 0u;
    if (nz_run == 0u) return;

    void (^slice_work)(size_t) = ^(size_t zi) {
        uint32_t z = z0 + (uint32_t)zi;
        for (uint32_t y = y0; y < y1; y++) {
            uint32_t x = x0 + (((z + y + x0) ^ (uint32_t)color) & 1u);
            for (; x < x1; x += 2u) {
                size_t idx = (size_t)z * xy + (size_t)y * nx + x;
                float ec = eps[idx];
                float exm = x > 0u ? mvs_pb_harm(ec, eps[idx - 1u]) : 2.0f * ec;
                float exp_ = x + 1u < nx ? mvs_pb_harm(ec, eps[idx + 1u]) : 2.0f * ec;
                float eym = y > 0u ? mvs_pb_harm(ec, eps[idx - nx]) : 2.0f * ec;
                float eyp = y + 1u < ny ? mvs_pb_harm(ec, eps[idx + nx]) : 2.0f * ec;
                float ezm = z > 0u ? mvs_pb_harm(ec, eps[idx - xy]) : 2.0f * ec;
                float ezp = z + 1u < nz ? mvs_pb_harm(ec, eps[idx + xy]) : 2.0f * ec;
                float pxm = x > 0u ? phi[idx - 1u] : 0.0f;
                float pxp = x + 1u < nx ? phi[idx + 1u] : 0.0f;
                float pym = y > 0u ? phi[idx - nx] : 0.0f;
                float pyp = y + 1u < ny ? phi[idx + nx] : 0.0f;
                float pzm = z > 0u ? phi[idx - xy] : 0.0f;
                float pzp = z + 1u < nz ? phi[idx + xy] : 0.0f;
                float nsum = exm * pxm + exp_ * pxp + eym * pym + eyp * pyp +
                             ezm * pzm + ezp * pzp;
                float diag = exm + exp_ + eym + eyp + ezm + ezp;
                float kh2 = h2 * k2[idx];
                float r_i = rhs[idx] * h2;
                float p_new;
                if (!nonlin || kh2 == 0.0f) {
                    p_new = (r_i + nsum) / (diag + kh2);
                } else {
                    float pc = phi[idx];
                    float ps = fminf(fmaxf(pc, -20.0f), 20.0f);
                    float sh = sinhf(ps), ch = coshf(ps);
                    float F = diag * pc - nsum + kh2 * sh - r_i;
                    float dF = diag + kh2 * ch;
                    float step = fminf(fmaxf(-F / dF, -2.0f), 2.0f);
                    p_new = pc + step;
                }
                phi[idx] = p_new;
            }
        }
    };
    if (threads > 1 && nz_run >= 8u) {
        dispatch_apply(nz_run,
                       dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       slice_work);
    } else {
        for (size_t zi = 0u; zi < nz_run; zi++) slice_work(zi);
    }
}

static void base_pb_gcd(const mvs_state *st, int threads)
{
    const bm_mol_pb_params *p = &st->pb_p;
    mvs_pb_lvl lvls[10];
    uint32_t nl = mvs_pb_plan_levels(p->nx, p->ny, p->nz, p->h, lvls, NULL);
    float *ws = (float *)st->base_ws;
    const size_t V0 = (size_t)p->nx * p->ny * p->nz;
    lvls[0].eps = (float *)st->b_in0.contents;
    lvls[0].k2 = (float *)st->b_in1.contents;
    lvls[0].rhs = (float *)st->b_in2.contents;
    lvls[0].phi = (float *)st->b_out0.contents;
    lvls[0].res = ws;
    float *ptr = ws + V0;
    for (uint32_t l = 1u; l < nl; l++) {
        size_t V = (size_t)lvls[l].nx * lvls[l].ny * lvls[l].nz;
        lvls[l].phi = ptr; ptr += V;
        lvls[l].eps = ptr; ptr += V;
        lvls[l].k2 = ptr; ptr += V;
        lvls[l].rhs = ptr; ptr += V;
        lvls[l].res = ptr; ptr += V;
    }

    memcpy(lvls[0].phi, st->b_in3.contents, V0 * sizeof(float));
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // Coarsen eps and k2 once
    for (uint32_t l = 0u; l + 1u < nl; l++) {
        const mvs_pb_lvl *F = &lvls[l];
        const mvs_pb_lvl *C = &lvls[l + 1u];
        void (^coarsen)(size_t) = ^(size_t cz) {
            uint32_t fxy = F->nx * F->ny, cxy = C->nx * C->ny;
            for (uint32_t cy = 0u; cy < C->ny; cy++) {
                for (uint32_t cx = 0u; cx < C->nx; cx++) {
                    float se = 0.0f, sk = 0.0f;
                    for (uint32_t dz = 0u; dz < 2u; dz++)
                        for (uint32_t dy = 0u; dy < 2u; dy++)
                            for (uint32_t dx = 0u; dx < 2u; dx++) {
                                size_t fi = (size_t)(2u * cz + dz) * fxy +
                                            (size_t)(2u * cy + dy) * F->nx +
                                            (2u * cx + dx);
                                se += F->eps[fi];
                                sk += F->k2[fi];
                            }
                    size_t ci = (size_t)cz * cxy + (size_t)cy * C->nx + cx;
                    C->eps[ci] = 0.125f * se;
                    C->k2[ci] = 0.125f * sk;
                }
            }
        };
        if (threads > 1 && C->nz >= 8u) dispatch_apply(C->nz, dq, coarsen);
        else for (size_t cz = 0u; cz < C->nz; cz++) coarsen(cz);
    }

    const uint32_t nu1 = p->nu1 > 0u ? p->nu1 : 2u;
    const uint32_t nu2 = p->nu2 > 0u ? p->nu2 : 2u;
    const uint32_t cit = p->coarse_iters > 0u ? p->coarse_iters : 32u;
    const int nonlin = (p->eq_type == BM_MOL_PB_NONLINEAR);

    for (uint32_t vc = 0u; vc < p->n_vcycles; vc++) {
        // Downstroke
        for (uint32_t l = 0u; l + 1u < nl; l++) {
            const mvs_pb_lvl *F = &lvls[l];
            const mvs_pb_lvl *C = &lvls[l + 1u];
            int fbc = (l == 0u);
            int nl_l = (l == 0u) ? nonlin : 0;
            for (uint32_t s = 0u; s < nu1; s++) {
                mvs_pb_rb_sweep_gcd(F, fbc, nl_l, 0, threads);
                mvs_pb_rb_sweep_gcd(F, fbc, nl_l, 1, threads);
            }
            // Residual on F
            const float inv_h2 = 1.0f / (F->h * F->h);
            void (^comp_res)(size_t) = ^(size_t z) {
                uint32_t xy = F->nx * F->ny;
                for (uint32_t y = 0u; y < F->ny; y++) {
                    for (uint32_t x = 0u; x < F->nx; x++) {
                        size_t idx = (size_t)z * xy + (size_t)y * F->nx + x;
                        if (fbc && (x == 0u || x + 1u == F->nx || y == 0u ||
                                    y + 1u == F->ny || z == 0u || z + 1u == F->nz)) {
                            F->res[idx] = 0.0f;
                            continue;
                        }
                        float ec = F->eps[idx], pc = F->phi[idx];
                        float exm = x > 0u ? mvs_pb_harm(ec, F->eps[idx - 1u]) : 2.0f * ec;
                        float exp_ = x + 1u < F->nx ? mvs_pb_harm(ec, F->eps[idx + 1u]) : 2.0f * ec;
                        float eym = y > 0u ? mvs_pb_harm(ec, F->eps[idx - F->nx]) : 2.0f * ec;
                        float eyp = y + 1u < F->ny ? mvs_pb_harm(ec, F->eps[idx + F->nx]) : 2.0f * ec;
                        float ezm = z > 0u ? mvs_pb_harm(ec, F->eps[idx - xy]) : 2.0f * ec;
                        float ezp = z + 1u < F->nz ? mvs_pb_harm(ec, F->eps[idx + xy]) : 2.0f * ec;
                        float pxm = x > 0u ? F->phi[idx - 1u] : 0.0f;
                        float pxp = x + 1u < F->nx ? F->phi[idx + 1u] : 0.0f;
                        float pym = y > 0u ? F->phi[idx - F->nx] : 0.0f;
                        float pyp = y + 1u < F->ny ? F->phi[idx + F->nx] : 0.0f;
                        float pzm = z > 0u ? F->phi[idx - xy] : 0.0f;
                        float pzp = z + 1u < F->nz ? F->phi[idx + xy] : 0.0f;
                        float lap = ((exm + exp_ + eym + eyp + ezm + ezp) * pc -
                                     (exm * pxm + exp_ * pxp + eym * pym +
                                      eyp * pyp + ezm * pzm + ezp * pzp)) * inv_h2;
                        float kterm = F->k2[idx] * (nl_l ? sinhf(fminf(fmaxf(pc, -20.0f), 20.0f)) : pc);
                        F->res[idx] = F->rhs[idx] - (lap + kterm);
                    }
                }
            };
            if (threads > 1 && F->nz >= 8u) dispatch_apply(F->nz, dq, comp_res);
            else for (size_t z = 0u; z < F->nz; z++) comp_res(z);

            // Restrict residual + linearized k2 on level 0 -> 1
            void (^restrict_fn)(size_t) = ^(size_t cz) {
                uint32_t fxy = F->nx * F->ny, cxy = C->nx * C->ny;
                for (uint32_t cy = 0u; cy < C->ny; cy++) {
                    for (uint32_t cx = 0u; cx < C->nx; cx++) {
                        float sr = 0.0f, sk = 0.0f;
                        for (uint32_t dz = 0u; dz < 2u; dz++)
                            for (uint32_t dy = 0u; dy < 2u; dy++)
                                for (uint32_t dx = 0u; dx < 2u; dx++) {
                                    size_t fi = (size_t)(2u * cz + dz) * fxy +
                                                (size_t)(2u * cy + dy) * F->nx +
                                                (2u * cx + dx);
                                    sr += F->res[fi];
                                    if (l == 0u && nonlin) {
                                        float pc = fminf(fmaxf(F->phi[fi], -20.0f), 20.0f);
                                        sk += F->k2[fi] * coshf(pc);
                                    }
                                }
                        size_t ci = (size_t)cz * cxy + (size_t)cy * C->nx + cx;
                        C->rhs[ci] = 0.125f * sr;
                        C->phi[ci] = 0.0f;
                        if (l == 0u && nonlin) C->k2[ci] = 0.125f * sk;
                    }
                }
            };
            if (threads > 1 && C->nz >= 8u) dispatch_apply(C->nz, dq, restrict_fn);
            else for (size_t cz = 0u; cz < C->nz; cz++) restrict_fn(cz);
        }

        // Coarsest solve
        const mvs_pb_lvl *Co = &lvls[nl - 1u];
        for (uint32_t s = 0u; s < cit; s++) {
            mvs_pb_rb_sweep_gcd(Co, nl == 1u ? 1 : 0, nl == 1u ? nonlin : 0, 0, 1);
            mvs_pb_rb_sweep_gcd(Co, nl == 1u ? 1 : 0, nl == 1u ? nonlin : 0, 1, 1);
        }

        // Upstroke
        for (int li = (int)nl - 2; li >= 0; li--) {
            uint32_t l = (uint32_t)li;
            const mvs_pb_lvl *F = &lvls[l];
            const mvs_pb_lvl *C = &lvls[l + 1u];
            int fbc = (l == 0u);
            int nl_l = (l == 0u) ? nonlin : 0;
            void (^prolong_fn)(size_t) = ^(size_t fz) {
                uint32_t fxy = F->nx * F->ny;
                int cz0 = (int)(fz / 2u), dz_s = (fz & 1u) ? 1 : -1;
                int cz1 = cz0 + dz_s;
                for (uint32_t fy = 0u; fy < F->ny; fy++) {
                    int cy0 = (int)(fy / 2u), dy_s = (fy & 1u) ? 1 : -1;
                    int cy1 = cy0 + dy_s;
                    for (uint32_t fx = 0u; fx < F->nx; fx++) {
                        if (fbc && (fx == 0u || fx + 1u == F->nx || fy == 0u ||
                                    fy + 1u == F->ny || fz == 0u || fz + 1u == F->nz))
                            continue;
                        int cx0 = (int)(fx / 2u), dx_s = (fx & 1u) ? 1 : -1;
                        int cx1 = cx0 + dx_s;
                        float e000 = mvs_pb_mirror(C->phi, cx0, cy0, cz0, C->nx, C->ny, C->nz);
                        float e100 = mvs_pb_mirror(C->phi, cx1, cy0, cz0, C->nx, C->ny, C->nz);
                        float e010 = mvs_pb_mirror(C->phi, cx0, cy1, cz0, C->nx, C->ny, C->nz);
                        float e110 = mvs_pb_mirror(C->phi, cx1, cy1, cz0, C->nx, C->ny, C->nz);
                        float e001 = mvs_pb_mirror(C->phi, cx0, cy0, cz1, C->nx, C->ny, C->nz);
                        float e101 = mvs_pb_mirror(C->phi, cx1, cy0, cz1, C->nx, C->ny, C->nz);
                        float e011 = mvs_pb_mirror(C->phi, cx0, cy1, cz1, C->nx, C->ny, C->nz);
                        float e111 = mvs_pb_mirror(C->phi, cx1, cy1, cz1, C->nx, C->ny, C->nz);
                        float corr = (27.0f * e000 +
                                      9.0f * (e100 + e010 + e001) +
                                      3.0f * (e110 + e101 + e011) +
                                      e111) * (1.0f / 64.0f);
                        F->phi[(size_t)fz * fxy + (size_t)fy * F->nx + fx] += corr;
                    }
                }
            };
            if (threads > 1 && F->nz >= 8u) dispatch_apply(F->nz, dq, prolong_fn);
            else for (size_t fz = 0u; fz < F->nz; fz++) prolong_fn(fz);

            for (uint32_t s = 0u; s < nu2; s++) {
                mvs_pb_rb_sweep_gcd(F, fbc, nl_l, 0, threads);
                mvs_pb_rb_sweep_gcd(F, fbc, nl_l, 1, threads);
            }
        }
    }
}

// Apple MPSGraph 3D NPBE Full-Multigrid V-Cycle Solver (forLoop over V-cycles)
static MPSGraphTensor *mvs_mps_harm(MPSGraph *g, MPSGraphTensor *a, MPSGraphTensor *b)
{
    MPSGraphTensor *num = [g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32]
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil] name:nil];
    MPSGraphTensor *den = [g additionWithPrimaryTensor:a secondaryTensor:b name:nil];
    MPSGraphTensor *pos = [g greaterThanWithPrimaryTensor:den secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
    return [g selectWithPredicateTensor:pos
                    truePredicateTensor:[g divisionWithPrimaryTensor:num secondaryTensor:den name:nil]
                   falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
}

static MPSGraphTensor *mvs_mps_pb_prolong_axis(MPSGraph *g, MPSGraphTensor *x,
                                               NSUInteger axis, NSUInteger L,
                                               NSArray<NSNumber *> *out_shape)
{
    MPSGraphTensor *neg_first = [g negativeWithTensor:[g sliceTensor:x dimension:axis start:0 length:1 name:nil] name:nil];
    MPSGraphTensor *neg_last = [g negativeWithTensor:[g sliceTensor:x dimension:axis start:(NSInteger)(L - 1u) length:1 name:nil] name:nil];
    MPSGraphTensor *left = [g concatTensor:neg_first
                                withTensor:[g sliceTensor:x dimension:axis start:0 length:(NSInteger)(L - 1u) name:nil]
                                 dimension:axis name:nil];
    MPSGraphTensor *right = [g concatTensor:[g sliceTensor:x dimension:axis start:1 length:(NSInteger)(L - 1u) name:nil]
                                 withTensor:neg_last
                                  dimension:axis name:nil];
    MPSGraphTensor *c75 = [g constantWithScalar:0.75 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c25 = [g constantWithScalar:0.25 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ev = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c75 secondaryTensor:x name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c25 secondaryTensor:left name:nil] name:nil];
    MPSGraphTensor *od = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c75 secondaryTensor:x name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:c25 secondaryTensor:right name:nil] name:nil];
    MPSGraphTensor *st = [g stackTensors:@[ev, od] axis:(NSInteger)(axis + 1u) name:nil];
    return [g reshapeTensor:st withShape:out_shape name:nil];
}

static void mvs_mps_pb_faces(MPSGraph *g, MPSGraphTensor *eps, uint32_t nz,
                             uint32_t ny, uint32_t nx,
                             MPSGraphTensor *__strong *exm_o,
                             MPSGraphTensor *__strong *exp_o,
                             MPSGraphTensor *__strong *eym_o,
                             MPSGraphTensor *__strong *eyp_o,
                             MPSGraphTensor *__strong *ezm_o,
                             MPSGraphTensor *__strong *ezp_o)
{
    MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    // X faces
    MPSGraphTensor *x_int = mvs_mps_harm(g, [g sliceTensor:eps dimension:2 start:0 length:(NSInteger)(nx - 1u) name:nil],
                                            [g sliceTensor:eps dimension:2 start:1 length:(NSInteger)(nx - 1u) name:nil]);
    *exm_o = [g concatTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:2 start:0 length:1 name:nil] name:nil]
                  withTensor:x_int dimension:2 name:nil];
    *exp_o = [g concatTensor:x_int
                  withTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:2 start:(NSInteger)(nx - 1u) length:1 name:nil] name:nil]
                   dimension:2 name:nil];
    // Y faces
    MPSGraphTensor *y_int = mvs_mps_harm(g, [g sliceTensor:eps dimension:1 start:0 length:(NSInteger)(ny - 1u) name:nil],
                                            [g sliceTensor:eps dimension:1 start:1 length:(NSInteger)(ny - 1u) name:nil]);
    *eym_o = [g concatTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:1 start:0 length:1 name:nil] name:nil]
                  withTensor:y_int dimension:1 name:nil];
    *eyp_o = [g concatTensor:y_int
                  withTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:1 start:(NSInteger)(ny - 1u) length:1 name:nil] name:nil]
                   dimension:1 name:nil];
    // Z faces
    MPSGraphTensor *z_int = mvs_mps_harm(g, [g sliceTensor:eps dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil],
                                            [g sliceTensor:eps dimension:0 start:1 length:(NSInteger)(nz - 1u) name:nil]);
    *ezm_o = [g concatTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:0 start:0 length:1 name:nil] name:nil]
                  withTensor:z_int dimension:0 name:nil];
    *ezp_o = [g concatTensor:z_int
                  withTensor:[g multiplicationWithPrimaryTensor:c2 secondaryTensor:[g sliceTensor:eps dimension:0 start:(NSInteger)(nz - 1u) length:1 name:nil] name:nil]
                   dimension:0 name:nil];
}

static MPSGraphTensor *mvs_mps_pb_nsum(MPSGraph *g, MPSGraphTensor *phi,
                                       MPSGraphTensor *exm, MPSGraphTensor *exp_,
                                       MPSGraphTensor *eym, MPSGraphTensor *eyp,
                                       MPSGraphTensor *ezm, MPSGraphTensor *ezp,
                                       uint32_t nz, uint32_t ny, uint32_t nx)
{
    MPSGraphTensor *z_x = [g constantWithScalar:0.0 shape:@[@(nz), @(ny), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z_y = [g constantWithScalar:0.0 shape:@[@(nz), @1, @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *z_z = [g constantWithScalar:0.0 shape:@[@1, @(ny), @(nx)] dataType:MPSDataTypeFloat32];
    MPSGraphTensor *pxm = [g concatTensor:z_x withTensor:[g sliceTensor:phi dimension:2 start:0 length:(NSInteger)(nx - 1u) name:nil] dimension:2 name:nil];
    MPSGraphTensor *pxp = [g concatTensor:[g sliceTensor:phi dimension:2 start:1 length:(NSInteger)(nx - 1u) name:nil] withTensor:z_x dimension:2 name:nil];
    MPSGraphTensor *pym = [g concatTensor:z_y withTensor:[g sliceTensor:phi dimension:1 start:0 length:(NSInteger)(ny - 1u) name:nil] dimension:1 name:nil];
    MPSGraphTensor *pyp = [g concatTensor:[g sliceTensor:phi dimension:1 start:1 length:(NSInteger)(ny - 1u) name:nil] withTensor:z_y dimension:1 name:nil];
    MPSGraphTensor *pzm = [g concatTensor:z_z withTensor:[g sliceTensor:phi dimension:0 start:0 length:(NSInteger)(nz - 1u) name:nil] dimension:0 name:nil];
    MPSGraphTensor *pzp = [g concatTensor:[g sliceTensor:phi dimension:0 start:1 length:(NSInteger)(nz - 1u) name:nil] withTensor:z_z dimension:0 name:nil];
    MPSGraphTensor *sx = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:exm secondaryTensor:pxm name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:exp_ secondaryTensor:pxp name:nil] name:nil];
    MPSGraphTensor *sy = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:eym secondaryTensor:pym name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:eyp secondaryTensor:pyp name:nil] name:nil];
    MPSGraphTensor *sz = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ezm secondaryTensor:pzm name:nil]
                                      secondaryTensor:[g multiplicationWithPrimaryTensor:ezp secondaryTensor:pzp name:nil] name:nil];
    return [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:sx secondaryTensor:sy name:nil] secondaryTensor:sz name:nil];
}

static MPSGraphTensor *mvs_mps_pb_rb_sweep(
    MPSGraph *g, MPSGraphTensor *phi, MPSGraphTensor *exm, MPSGraphTensor *exp_,
    MPSGraphTensor *eym, MPSGraphTensor *eyp, MPSGraphTensor *ezm, MPSGraphTensor *ezp,
    MPSGraphTensor *diag, MPSGraphTensor *k2, MPSGraphTensor *rhs,
    MPSGraphTensor *red_mask, MPSGraphTensor *blk_mask,
    uint32_t nz, uint32_t ny, uint32_t nx, float h, int nonlin)
{
    MPSGraphTensor *h2 = [g constantWithScalar:(double)h * (double)h dataType:MPSDataTypeFloat32];
    MPSGraphTensor *kh2 = [g multiplicationWithPrimaryTensor:h2 secondaryTensor:k2 name:nil];
    MPSGraphTensor *rh2 = [g multiplicationWithPrimaryTensor:h2 secondaryTensor:rhs name:nil];
    MPSGraphTensor *masks[2] = {red_mask, blk_mask};
    for (int c = 0; c < 2; c++) {
        MPSGraphTensor *nsum = mvs_mps_pb_nsum(g, phi, exm, exp_, eym, eyp, ezm, ezp, nz, ny, nx);
        MPSGraphTensor *upd;
        if (!nonlin) {
            upd = [g divisionWithPrimaryTensor:[g additionWithPrimaryTensor:rh2 secondaryTensor:nsum name:nil]
                               secondaryTensor:[g additionWithPrimaryTensor:diag secondaryTensor:kh2 name:nil] name:nil];
        } else {
            MPSGraphTensor *ps = [g clampWithTensor:phi
                                     minValueTensor:[g constantWithScalar:-20.0 dataType:MPSDataTypeFloat32]
                                     maxValueTensor:[g constantWithScalar:20.0 dataType:MPSDataTypeFloat32] name:nil];
            MPSGraphTensor *ep = [g exponentWithTensor:ps name:nil];
            MPSGraphTensor *em = [g exponentWithTensor:[g negativeWithTensor:ps name:nil] name:nil];
            MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sh = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g subtractionWithPrimaryTensor:ep secondaryTensor:em name:nil] name:nil];
            MPSGraphTensor *ch = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:ep secondaryTensor:em name:nil] name:nil];
            MPSGraphTensor *F = [g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:diag secondaryTensor:phi name:nil] secondaryTensor:nsum name:nil]
                                                                             secondaryTensor:[g multiplicationWithPrimaryTensor:kh2 secondaryTensor:sh name:nil] name:nil]
                                                secondaryTensor:rh2 name:nil];
            MPSGraphTensor *dF = [g additionWithPrimaryTensor:diag secondaryTensor:[g multiplicationWithPrimaryTensor:kh2 secondaryTensor:ch name:nil] name:nil];
            MPSGraphTensor *step = [g clampWithTensor:[g negativeWithTensor:[g divisionWithPrimaryTensor:F secondaryTensor:dF name:nil] name:nil]
                                       minValueTensor:[g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32]
                                       maxValueTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] name:nil];
            upd = [g additionWithPrimaryTensor:phi secondaryTensor:step name:nil];
        }
        phi = [g selectWithPredicateTensor:masks[c] truePredicateTensor:upd falsePredicateTensor:phi name:nil];
    }
    return phi;
}

static void mvs_mps_pb_masks(MPSGraph *g, uint32_t nz, uint32_t ny, uint32_t nx,
                             int fixed_bc, MPSGraphTensor *__strong *red_o,
                             MPSGraphTensor *__strong *blk_o,
                             MPSGraphTensor *__strong *int_o)
{
    MPSGraphTensor *cz = [g coordinateAlongAxis:0 withShape:@[@(nz), @(ny), @(nx)] name:nil];
    MPSGraphTensor *cy = [g coordinateAlongAxis:1 withShape:@[@(nz), @(ny), @(nx)] name:nil];
    MPSGraphTensor *cx = [g coordinateAlongAxis:2 withShape:@[@(nz), @(ny), @(nx)] name:nil];
    MPSGraphTensor *sum = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:cz secondaryTensor:cy name:nil] secondaryTensor:cx name:nil];
    MPSGraphTensor *mod2 = [g moduloWithPrimaryTensor:sum secondaryTensor:[g constantWithScalar:2 dataType:MPSDataTypeInt32] name:nil];
    MPSGraphTensor *is_r = [g equalWithPrimaryTensor:mod2 secondaryTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32] name:nil];
    MPSGraphTensor *is_b = [g equalWithPrimaryTensor:mod2 secondaryTensor:[g constantWithScalar:1 dataType:MPSDataTypeInt32] name:nil];
    if (fixed_bc) {
        MPSGraphTensor *iz = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cz secondaryTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32] name:nil]
                                            secondaryTensor:[g lessThanWithPrimaryTensor:cz secondaryTensor:[g constantWithScalar:(double)(nz - 1u) dataType:MPSDataTypeInt32] name:nil] name:nil];
        MPSGraphTensor *iy = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cy secondaryTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32] name:nil]
                                            secondaryTensor:[g lessThanWithPrimaryTensor:cy secondaryTensor:[g constantWithScalar:(double)(ny - 1u) dataType:MPSDataTypeInt32] name:nil] name:nil];
        MPSGraphTensor *ix = [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:cx secondaryTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32] name:nil]
                                            secondaryTensor:[g lessThanWithPrimaryTensor:cx secondaryTensor:[g constantWithScalar:(double)(nx - 1u) dataType:MPSDataTypeInt32] name:nil] name:nil];
        MPSGraphTensor *im = [g logicalANDWithPrimaryTensor:[g logicalANDWithPrimaryTensor:iz secondaryTensor:iy name:nil] secondaryTensor:ix name:nil];
        *red_o = [g logicalANDWithPrimaryTensor:is_r secondaryTensor:im name:nil];
        *blk_o = [g logicalANDWithPrimaryTensor:is_b secondaryTensor:im name:nil];
        if (int_o) *int_o = im;
    } else {
        *red_o = is_r;
        *blk_o = is_b;
        if (int_o) *int_o = nil;
    }
}

static MPSGraphTensor *mvs_mps_pb_vcycle_rec(
    MPSGraph *g, MPSGraphTensor *phi, MPSGraphTensor *eps, MPSGraphTensor *k2,
    MPSGraphTensor *rhs, uint32_t nz, uint32_t ny, uint32_t nx, float h,
    uint32_t lvl, uint32_t nl, int nonlin, uint32_t nu1, uint32_t nu2,
    uint32_t coarse_iters)
{
    MPSGraphTensor *exm, *exp_, *eym, *eyp, *ezm, *ezp;
    mvs_mps_pb_faces(g, eps, nz, ny, nx, &exm, &exp_, &eym, &eyp, &ezm, &ezp);
    MPSGraphTensor *diag = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:exm secondaryTensor:exp_ name:nil]
                                                                     secondaryTensor:[g additionWithPrimaryTensor:eym secondaryTensor:eyp name:nil] name:nil]
                                        secondaryTensor:[g additionWithPrimaryTensor:ezm secondaryTensor:ezp name:nil] name:nil];
    MPSGraphTensor *rm, *bm, *im = nil;
    mvs_mps_pb_masks(g, nz, ny, nx, lvl == 0u ? 1 : 0, &rm, &bm, &im);
    int nl_l = (lvl == 0u) ? nonlin : 0;

    if (lvl + 1u == nl) {
        MPSGraphTensor *lb = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *ub = [g constantWithScalar:(double)coarse_iters dataType:MPSDataTypeInt32];
        MPSGraphTensor *stp = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
        NSArray<MPSGraphTensor *> *out = [g forLoopWithLowerBound:lb upperBound:ub step:stp
            initialBodyArguments:@[phi]
            body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *args) {
                (void)idx;
                return @[mvs_mps_pb_rb_sweep(g, args[0], exm, exp_, eym, eyp, ezm, ezp,
                                             diag, k2, rhs, rm, bm, nz, ny, nx, h, nl_l)];
            } name:nil];
        return out[0];
    }

    for (uint32_t s = 0u; s < nu1; s++) {
        phi = mvs_mps_pb_rb_sweep(g, phi, exm, exp_, eym, eyp, ezm, ezp,
                                  diag, k2, rhs, rm, bm, nz, ny, nx, h, nl_l);
    }

    // Fine residual
    MPSGraphTensor *nsum = mvs_mps_pb_nsum(g, phi, exm, exp_, eym, eyp, ezm, ezp, nz, ny, nx);
    MPSGraphTensor *inv_h2 = [g constantWithScalar:1.0 / ((double)h * (double)h) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *lap = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:diag secondaryTensor:phi name:nil] secondaryTensor:nsum name:nil]
                                             secondaryTensor:inv_h2 name:nil];
    MPSGraphTensor *kterm;
    MPSGraphTensor *k2_lin = k2;
    if (nl_l) {
        MPSGraphTensor *ps = [g clampWithTensor:phi
                                 minValueTensor:[g constantWithScalar:-20.0 dataType:MPSDataTypeFloat32]
                                 maxValueTensor:[g constantWithScalar:20.0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *ep = [g exponentWithTensor:ps name:nil];
        MPSGraphTensor *em = [g exponentWithTensor:[g negativeWithTensor:ps name:nil] name:nil];
        MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *sh = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g subtractionWithPrimaryTensor:ep secondaryTensor:em name:nil] name:nil];
        MPSGraphTensor *ch = [g multiplicationWithPrimaryTensor:half secondaryTensor:[g additionWithPrimaryTensor:ep secondaryTensor:em name:nil] name:nil];
        kterm = [g multiplicationWithPrimaryTensor:k2 secondaryTensor:sh name:nil];
        k2_lin = [g multiplicationWithPrimaryTensor:k2 secondaryTensor:ch name:nil];
    } else {
        kterm = [g multiplicationWithPrimaryTensor:k2 secondaryTensor:phi name:nil];
    }
    MPSGraphTensor *res = [g subtractionWithPrimaryTensor:rhs secondaryTensor:[g additionWithPrimaryTensor:lap secondaryTensor:kterm name:nil] name:nil];
    if (lvl == 0u) {
        res = [g selectWithPredicateTensor:im truePredicateTensor:res
                      falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
    }

    // Restrict 2x2x2
    uint32_t cz = nz / 2u, cy = ny / 2u, cx = nx / 2u;
    NSArray<NSNumber *> *sh6 = @[@(cz), @2, @(cy), @2, @(cx), @2];
    NSArray<NSNumber *> *sh3 = @[@(cz), @(cy), @(cx)];
    MPSGraphTensor *c18 = [g constantWithScalar:0.125 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c_rhs = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g reductionSumWithTensor:[g reshapeTensor:res withShape:sh6 name:nil] axes:@[@1, @3, @5] name:nil] secondaryTensor:c18 name:nil] withShape:sh3 name:nil];
    MPSGraphTensor *c_eps = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g reductionSumWithTensor:[g reshapeTensor:eps withShape:sh6 name:nil] axes:@[@1, @3, @5] name:nil] secondaryTensor:c18 name:nil] withShape:sh3 name:nil];
    MPSGraphTensor *c_k2 = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g reductionSumWithTensor:[g reshapeTensor:k2_lin withShape:sh6 name:nil] axes:@[@1, @3, @5] name:nil] secondaryTensor:c18 name:nil] withShape:sh3 name:nil];
    MPSGraphTensor *c_phi0 = [g constantWithScalar:0.0 shape:sh3 dataType:MPSDataTypeFloat32];

    MPSGraphTensor *c_phi = mvs_mps_pb_vcycle_rec(
        g, c_phi0, c_eps, c_k2, c_rhs, cz, cy, cx, h * 2.0f, lvl + 1u, nl,
        nonlin, nu1, nu2, coarse_iters);

    // Prolongate with mirror sign-flip
    MPSGraphTensor *p1 = mvs_mps_pb_prolong_axis(g, c_phi, 0u, cz, @[@(nz), @(cy), @(cx)]);
    MPSGraphTensor *p2 = mvs_mps_pb_prolong_axis(g, p1, 1u, cy, @[@(nz), @(ny), @(cx)]);
    MPSGraphTensor *corr = mvs_mps_pb_prolong_axis(g, p2, 2u, cx, @[@(nz), @(ny), @(nx)]);
    if (lvl == 0u) {
        corr = [g selectWithPredicateTensor:im truePredicateTensor:corr
                       falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
    }
    phi = [g additionWithPrimaryTensor:phi secondaryTensor:corr name:nil];

    for (uint32_t s = 0u; s < nu2; s++) {
        phi = mvs_mps_pb_rb_sweep(g, phi, exm, exp_, eym, eyp, ezm, ezp,
                                  diag, k2, rhs, rm, bm, nz, ny, nx, h, nl_l);
    }
    return phi;
}

static int mvs_build_pb_mps(mvs_state *st)
{
    const bm_mol_pb_params *p = &st->pb_p;
    mvs_pb_lvl lvls[10];
    uint32_t nl = mvs_pb_plan_levels(p->nx, p->ny, p->nz, p->h, lvls, NULL);
    const uint32_t nu1 = p->nu1 > 0u ? p->nu1 : 2u;
    const uint32_t nu2 = p->nu2 > 0u ? p->nu2 : 2u;
    const uint32_t cit = p->coarse_iters > 0u ? p->coarse_iters : 32u;
    const int nonlin = (p->eq_type == BM_MOL_PB_NONLINEAR);

    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh = @[@(p->nz), @(p->ny), @(p->nx)];
        MPSGraphTensor *t_eps = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"eps"];
        MPSGraphTensor *t_k2 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"k2"];
        MPSGraphTensor *t_rho = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"rho"];
        MPSGraphTensor *t_phi0 = [g placeholderWithShape:sh dataType:MPSDataTypeFloat32 name:@"phi0"];

        MPSGraphTensor *lb = [g constantWithScalar:0 dataType:MPSDataTypeInt32];
        MPSGraphTensor *ub = [g constantWithScalar:(double)p->n_vcycles dataType:MPSDataTypeInt32];
        MPSGraphTensor *stp = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
        NSArray<MPSGraphTensor *> *res = [g forLoopWithLowerBound:lb upperBound:ub step:stp
            initialBodyArguments:@[t_phi0]
            body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *idx, NSArray<MPSGraphTensor *> *args) {
                (void)idx;
                return @[mvs_mps_pb_vcycle_rec(g, args[0], t_eps, t_k2, t_rho,
                                               p->nz, p->ny, p->nx, p->h, 0u, nl,
                                               nonlin, nu1, nu2, cit)];
            } name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[t_eps, t_k2, t_rho, t_phi0];
        MPSGraphShapedType *st_f = [[MPSGraphShapedType alloc] initWithShape:sh dataType:MPSDataTypeFloat32];
        if (!mvs_bundle_compile(&st->mps_b, g, feeds, @[st_f, st_f, st_f, st_f], @[res[0]])) {
            return 0;
        }
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:sh dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3 shape:sh dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:sh dataType:MPSDataTypeFloat32],
        ];
        if (!mvs_args_bind(&st->mps_a, &st->mps_b, ftd, ttd)) {
            mvs_mps_bundle_clear(&st->mps_b);
            return 0;
        }
        st->has_mps = 1;
        return 1;
    }
}

// ---------------------------------------------------------------------------
// Case 4 Baselines: 10-Core Accelerate vDSP 3D FFT & Apple MPSGraph 3D FFT
// ---------------------------------------------------------------------------

static inline uint32_t mvs_log2_u32(uint32_t n)
{
    uint32_t k = 0u;
    while ((1u << k) < n) k++;
    return k;
}

static inline int mvs_pose_better(uint32_t ia, float sa, uint32_t ib, float sb)
{
    return (sa > sb) || (sa == sb && ia < ib);
}

static void mvs_vdsp_fft3d(FFTSetup setup, DSPSplitComplex *buf,
                           DSPSplitComplex *tmp, uint32_t nx, uint32_t ny,
                           uint32_t nz, FFTDirection dir)
{
    const vDSP_Length lnx = mvs_log2_u32(nx);
    const vDSP_Length lny = mvs_log2_u32(ny);
    const vDSP_Length lnz = mvs_log2_u32(nz);
    const size_t xy = (size_t)nx * ny;
    for (uint32_t z = 0u; z < nz; z++) {
        DSPSplitComplex sl = {buf->realp + (size_t)z * xy,
                              buf->imagp + (size_t)z * xy};
        vDSP_fft2d_zipt(setup, &sl, 1, 0, tmp, lnx, lny, dir);
    }
    vDSP_fftm_zipt(setup, buf, (vDSP_Stride)xy, 1, tmp, lnz, (vDSP_Length)xy, dir);
}

static void base_dock_vdsp(const mvs_state *st, int threads)
{
    const bm_mol_fft_dock_params *p = &st->dock_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const size_t V = (size_t)nx * ny * nz;
    const size_t xy = (size_t)nx * ny;
    const uint32_t B = p->n_orientations, M = p->n_lig_atoms, K = p->top_k;
    const float inv_h = 1.0f / p->h, inv_V = 1.0f / (float)V;
    const float ox = p->origin_x, oy = p->origin_y, oz = p->origin_z;

    const float *rec = (const float *)st->b_in0.contents;
    const float *lpos = (const float *)st->b_in1.contents;
    const float *lval = (const float *)st->b_in2.contents;
    const float *rots = (const float *)st->b_in3.contents;
    bm_mol_dock_pose *poses = (bm_mol_dock_pose *)st->b_out0.contents;

    // Workspace layout:
    //   R_hat: [2*V] floats (split re, im)
    //   per thread t in 0..T-1: L_buf[2*V] + tmp[2*xy]
    float *ws = (float *)st->base_ws;
    DSPSplitComplex R_hat = {ws, ws + V};
    for (size_t i = 0u; i < V; i++) {
        R_hat.realp[i] = rec[2u * i + 0u];
        R_hat.imagp[i] = rec[2u * i + 1u];
    }
    const size_t thr_stride = 2u * V + 2u * xy;
    float *tbase = ws + 2u * V;
    DSPSplitComplex tmp0 = {tbase + 2u * V, tbase + 2u * V + xy};
    mvs_vdsp_fft3d(st->vdsp_fft_setup, &R_hat, &tmp0, nx, ny, nz, FFT_FORWARD);

    const uint32_t T = threads > 1 ? (B < MVS_CPU_THREADS ? B : MVS_CPU_THREADS) : 1u;
    void (^work)(size_t) = ^(size_t tid) {
        float *tb = tbase + tid * thr_stride;
        DSPSplitComplex L = {tb, tb + V};
        DSPSplitComplex tmp = {tb + 2u * V, tb + 2u * V + xy};
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / T);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / T);
        uint32_t tk_idx[BM_MOL_DOCK_MAX_TOPK];
        float tk_val[BM_MOL_DOCK_MAX_TOPK];
        for (uint32_t b = b0; b < b1; b++) {
            memset(L.realp, 0, V * sizeof(float));
            memset(L.imagp, 0, V * sizeof(float));
            const float *R = rots + (size_t)b * 9u;
            for (uint32_t a = 0u; a < M; a++) {
                float px = lpos[a * 4u + 0u], py = lpos[a * 4u + 1u], pz = lpos[a * 4u + 2u];
                float rx = R[0] * px + R[1] * py + R[2] * pz;
                float ry = R[3] * px + R[4] * py + R[5] * pz;
                float rz = R[6] * px + R[7] * py + R[8] * pz;
                float gx = (rx - ox) * inv_h;
                float gy = (ry - oy) * inv_h;
                float gz = (rz - oz) * inv_h;
                int ix0 = (int)floorf(gx), iy0 = (int)floorf(gy), iz0 = (int)floorf(gz);
                float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
                uint32_t x0 = (uint32_t)ix0 & (nx - 1u), x1 = (x0 + 1u) & (nx - 1u);
                uint32_t y0 = (uint32_t)iy0 & (ny - 1u), y1 = (y0 + 1u) & (ny - 1u);
                uint32_t z0 = (uint32_t)iz0 & (nz - 1u), z1 = (z0 + 1u) & (nz - 1u);
                float vr = lval[a * 2u + 0u], vi = lval[a * 2u + 1u];
                float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
                uint32_t xs[2] = {x0, x1}, ys[2] = {y0, y1}, zs[2] = {z0, z1};
                float wxs[2] = {wx0, fx}, wys[2] = {wy0, fy}, wzs[2] = {wz0, fz};
                for (int dz = 0; dz < 2; dz++)
                    for (int dy = 0; dy < 2; dy++) {
                        float wyz = wys[dy] * wzs[dz];
                        size_t base = (size_t)zs[dz] * xy + (size_t)ys[dy] * nx;
                        L.realp[base + xs[0]] += vr * wyz * wxs[0];
                        L.imagp[base + xs[0]] += vi * wyz * wxs[0];
                        L.realp[base + xs[1]] += vr * wyz * wxs[1];
                        L.imagp[base + xs[1]] += vi * wyz * wxs[1];
                    }
            }
            mvs_vdsp_fft3d(st->vdsp_fft_setup, &L, &tmp, nx, ny, nz, FFT_FORWARD);
            // conj(R_hat) * L_hat
            vDSP_zvmul(&R_hat, 1, &L, 1, &L, 1, (vDSP_Length)V, -1);
            mvs_vdsp_fft3d(st->vdsp_fft_setup, &L, &tmp, nx, ny, nz, FFT_INVERSE);
            vDSP_vsmul(L.realp, 1, &inv_V, L.realp, 1, (vDSP_Length)V);

            uint32_t cnt = 0u;
            for (size_t idx = 0u; idx < V; idx++) {
                float sc = L.realp[idx];
                uint32_t ii = (uint32_t)idx;
                if (cnt < K) {
                    uint32_t pos = cnt++;
                    while (pos > 0u && mvs_pose_better(ii, sc, tk_idx[pos - 1u], tk_val[pos - 1u])) {
                        tk_idx[pos] = tk_idx[pos - 1u];
                        tk_val[pos] = tk_val[pos - 1u];
                        pos--;
                    }
                    tk_idx[pos] = ii; tk_val[pos] = sc;
                } else if (mvs_pose_better(ii, sc, tk_idx[K - 1u], tk_val[K - 1u])) {
                    uint32_t pos = K - 1u;
                    while (pos > 0u && mvs_pose_better(ii, sc, tk_idx[pos - 1u], tk_val[pos - 1u])) {
                        tk_idx[pos] = tk_idx[pos - 1u];
                        tk_val[pos] = tk_val[pos - 1u];
                        pos--;
                    }
                    tk_idx[pos] = ii; tk_val[pos] = sc;
                }
            }
            bm_mol_dock_pose *po = poses + (size_t)b * K;
            for (uint32_t k = 0u; k < K; k++) {
                uint32_t ii = tk_idx[k];
                po[k].tx = ii % nx;
                po[k].ty = (ii / nx) % ny;
                po[k].tz = ii / (nx * ny);
                po[k].score = tk_val[k];
            }
        }
    };
    if (T > 1u) {
        dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    } else {
        work(0u);
    }
}

// Apple MPSGraph 3D FFT Rigid-Body Docking (trilinear scatter + 3D FFT + conj* + 3D IFFT + TopK)
static int mvs_build_dock_mps(mvs_state *st)
{
    const bm_mol_fft_dock_params *p = &st->dock_p;
    const uint32_t nx = p->nx, ny = p->ny, nz = p->nz;
    const uint32_t B = p->n_orientations, M = p->n_lig_atoms, K = p->top_k;
    const uint32_t V = nx * ny * nz;
    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_rec = @[@(nz), @(ny), @(nx), @2];
        NSArray<NSNumber *> *sh_lp = @[@(M), @4];
        NSArray<NSNumber *> *sh_lv = @[@(M), @2];
        NSArray<NSNumber *> *sh_rot = @[@(B), @3, @3];
        MPSGraphTensor *t_rec = [g placeholderWithShape:sh_rec dataType:MPSDataTypeFloat32 name:@"rec"];
        MPSGraphTensor *t_lp = [g placeholderWithShape:sh_lp dataType:MPSDataTypeFloat32 name:@"lp"];
        MPSGraphTensor *t_lv = [g placeholderWithShape:sh_lv dataType:MPSDataTypeFloat32 name:@"lv"];
        MPSGraphTensor *t_rot = [g placeholderWithShape:sh_rot dataType:MPSDataTypeFloat32 name:@"rot"];

        // Rotate ligand atoms: [M, 3] x [B, 3, 3]^T -> [B, M, 3]
        MPSGraphTensor *lxyz = [g sliceTensor:t_lp dimension:1 start:0 length:3 name:nil];
        MPSGraphTensor *lxyz_b = [g broadcastTensor:[g reshapeTensor:lxyz withShape:@[@1, @(M), @3] name:nil]
                                            toShape:@[@(B), @(M), @3] name:nil];
        MPSGraphTensor *rot_t = [g transposeTensor:t_rot dimension:1 withDimension:2 name:nil];
        MPSGraphTensor *rxyz = [g matrixMultiplicationWithPrimaryTensor:lxyz_b secondaryTensor:rot_t name:nil];

        // Grid coordinates (rx - ox) / h
        float orig_f[3] = {p->origin_x, p->origin_y, p->origin_z};
        NSData *orig_d = [NSData dataWithBytes:orig_f length:sizeof orig_f];
        MPSGraphTensor *t_orig = [g constantWithData:orig_d shape:@[@1, @1, @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *gxyz = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:rxyz secondaryTensor:t_orig name:nil]
                                                  secondaryTensor:[g constantWithScalar:(1.0 / (double)p->h) dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *fl = [g floorWithTensor:gxyz name:nil];
        MPSGraphTensor *fr = [g subtractionWithPrimaryTensor:gxyz secondaryTensor:fl name:nil];
        MPSGraphTensor *i0 = [g castTensor:fl toType:MPSDataTypeInt32 name:nil];
        MPSGraphTensor *gx = [g sliceTensor:i0 dimension:2 start:0 length:1 name:nil];
        MPSGraphTensor *gy = [g sliceTensor:i0 dimension:2 start:1 length:1 name:nil];
        MPSGraphTensor *gz = [g sliceTensor:i0 dimension:2 start:2 length:1 name:nil];
        MPSGraphTensor *fx = [g sliceTensor:fr dimension:2 start:0 length:1 name:nil];
        MPSGraphTensor *fy = [g sliceTensor:fr dimension:2 start:1 length:1 name:nil];
        MPSGraphTensor *fz = [g sliceTensor:fr dimension:2 start:2 length:1 name:nil];
        MPSGraphTensor *c1f = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *wx[2] = {[g subtractionWithPrimaryTensor:c1f secondaryTensor:fx name:nil], fx};
        MPSGraphTensor *wy[2] = {[g subtractionWithPrimaryTensor:c1f secondaryTensor:fy name:nil], fy};
        MPSGraphTensor *wz[2] = {[g subtractionWithPrimaryTensor:c1f secondaryTensor:fz name:nil], fz};

        MPSGraphTensor *c1i = [g constantWithScalar:1 dataType:MPSDataTypeInt32];
        MPSGraphTensor *mnx = [g constantWithScalar:(double)(nx - 1u) dataType:MPSDataTypeInt32];
        MPSGraphTensor *mny = [g constantWithScalar:(double)(ny - 1u) dataType:MPSDataTypeInt32];
        MPSGraphTensor *mnz = [g constantWithScalar:(double)(nz - 1u) dataType:MPSDataTypeInt32];
        MPSGraphTensor *ix[2] = {
            [g bitwiseANDWithPrimaryTensor:gx secondaryTensor:mnx name:nil],
            [g bitwiseANDWithPrimaryTensor:[g additionWithPrimaryTensor:gx secondaryTensor:c1i name:nil] secondaryTensor:mnx name:nil],
        };
        MPSGraphTensor *iy[2] = {
            [g bitwiseANDWithPrimaryTensor:gy secondaryTensor:mny name:nil],
            [g bitwiseANDWithPrimaryTensor:[g additionWithPrimaryTensor:gy secondaryTensor:c1i name:nil] secondaryTensor:mny name:nil],
        };
        MPSGraphTensor *iz[2] = {
            [g bitwiseANDWithPrimaryTensor:gz secondaryTensor:mnz name:nil],
            [g bitwiseANDWithPrimaryTensor:[g additionWithPrimaryTensor:gz secondaryTensor:c1i name:nil] secondaryTensor:mnz name:nil],
        };

        MPSGraphTensor *lv_b = [g broadcastTensor:[g reshapeTensor:t_lv withShape:@[@1, @(M), @2] name:nil]
                                          toShape:@[@(B), @(M), @2] name:nil];
        MPSGraphTensor *L_grid = [g constantWithScalar:0.0 shape:@[@(B), @(nz), @(ny), @(nx), @2] dataType:MPSDataTypeFloat32];
        for (int dz = 0; dz < 2; dz++)
            for (int dy = 0; dy < 2; dy++)
                for (int dx = 0; dx < 2; dx++) {
                    MPSGraphTensor *w = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:wx[dx] secondaryTensor:wy[dy] name:nil]
                                                           secondaryTensor:wz[dz] name:nil];
                    MPSGraphTensor *upd = [g multiplicationWithPrimaryTensor:lv_b secondaryTensor:w name:nil];
                    MPSGraphTensor *ind = [g concatTensors:@[iz[dz], iy[dy], ix[dx]] dimension:2 name:nil];
                    L_grid = [g scatterNDWithDataTensor:L_grid updatesTensor:upd indicesTensor:ind
                                        batchDimensions:1 mode:MPSGraphScatterModeAdd name:nil];
                }

        // Convert to ComplexFloat32 and run 3D FFT cross-correlation
        MPSGraphTensor *R_re = [g squeezeTensor:[g sliceTensor:t_rec dimension:3 start:0 length:1 name:nil] axis:3 name:nil];
        MPSGraphTensor *R_im = [g squeezeTensor:[g sliceTensor:t_rec dimension:3 start:1 length:1 name:nil] axis:3 name:nil];
        MPSGraphTensor *R_c = [g complexTensorWithRealTensor:R_re imaginaryTensor:R_im name:nil];

        MPSGraphTensor *L_re = [g squeezeTensor:[g sliceTensor:L_grid dimension:4 start:0 length:1 name:nil] axis:4 name:nil];
        MPSGraphTensor *L_im = [g squeezeTensor:[g sliceTensor:L_grid dimension:4 start:1 length:1 name:nil] axis:4 name:nil];
        MPSGraphTensor *L_c = [g complexTensorWithRealTensor:L_re imaginaryTensor:L_im name:nil];

        MPSGraphFFTDescriptor *dfwd = [MPSGraphFFTDescriptor descriptor];
        dfwd.inverse = NO;
        dfwd.scalingMode = MPSGraphFFTScalingModeNone;
        MPSGraphFFTDescriptor *dinv = [MPSGraphFFTDescriptor descriptor];
        dinv.inverse = YES;
        dinv.scalingMode = MPSGraphFFTScalingModeSize;

        MPSGraphTensor *R_hat = [g fastFourierTransformWithTensor:R_c axes:@[@0, @1, @2] descriptor:dfwd name:nil];
        MPSGraphTensor *R_conj = [g reshapeTensor:[g conjugateWithTensor:R_hat name:nil]
                                        withShape:@[@1, @(nz), @(ny), @(nx)] name:nil];
        MPSGraphTensor *L_hat = [g fastFourierTransformWithTensor:L_c axes:@[@1, @2, @3] descriptor:dfwd name:nil];
        MPSGraphTensor *prod = [g multiplicationWithPrimaryTensor:R_conj secondaryTensor:L_hat name:nil];
        MPSGraphTensor *corr_c = [g fastFourierTransformWithTensor:prod axes:@[@1, @2, @3] descriptor:dinv name:nil];
        MPSGraphTensor *corr = [g reshapeTensor:[g realPartOfTensor:corr_c name:nil] withShape:@[@(B), @(V)] name:nil];

        NSArray<MPSGraphTensor *> *tk = [g topKWithSourceTensor:corr k:K name:nil];
        MPSGraphTensor *tk_val = tk[0]; // [B, K] float32
        MPSGraphTensor *tk_idx = tk[1]; // [B, K] int32

        NSArray<MPSGraphTensor *> *feeds = @[t_rec, t_lp, t_lv, t_rot];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:sh_rec dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_lp dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_lv dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_rot dataType:MPSDataTypeFloat32],
        ];
        if (!mvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[tk_val, tk_idx])) {
            return 0;
        }
        st->b_tmp0 = mvs_alloc_shared((size_t)B * K * sizeof(float));
        st->b_tmp1 = mvs_alloc_shared((size_t)B * K * sizeof(int32_t));
        if (st->b_tmp0 == nil || st->b_tmp1 == nil) {
            mvs_mps_bundle_clear(&st->mps_b);
            return 0;
        }
        NSArray<MPSGraphTensorData *> *ftd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh_rec dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh_lp dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in2 shape:sh_lv dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in3 shape:sh_rot dataType:MPSDataTypeFloat32],
        ];
        NSArray<MPSGraphTensorData *> *ttd = @[
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tmp0 shape:@[@(B), @(K)] dataType:MPSDataTypeFloat32],
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tmp1 shape:@[@(B), @(K)] dataType:MPSDataTypeInt32],
        ];
        if (!mvs_args_bind(&st->mps_a, &st->mps_b, ftd, ttd)) {
            mvs_mps_bundle_clear(&st->mps_b);
            return 0;
        }
        st->has_mps = 1;
        return 1;
    }
}

static bm_status base_dock_mps_run(const mvs_state *st, mvs_cand c)
{
    bm_status rc = mvs_run_bundle(&st->mps_b, &st->mps_a, c);
    if (rc != BM_OK) return rc;
    const bm_mol_fft_dock_params *p = &st->dock_p;
    const uint32_t nx = p->nx, ny = p->ny, B = p->n_orientations, K = p->top_k;
    const float *vals = (const float *)st->b_tmp0.contents;
    const int32_t *idxs = (const int32_t *)st->b_tmp1.contents;
    bm_mol_dock_pose *poses = (bm_mol_dock_pose *)st->b_out0.contents;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t ii = (uint32_t)idxs[(size_t)b * K + k];
            poses[(size_t)b * K + k].tx = ii % nx;
            poses[(size_t)b * K + k].ty = (ii / nx) % ny;
            poses[(size_t)b * K + k].tz = ii / (nx * ny);
            poses[(size_t)b * K + k].score = vals[(size_t)b * K + k];
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Case 5 Baselines: 10-Core Accelerate $NEWLAPACK sgesvd_ + cblas & GCD Horn
// ---------------------------------------------------------------------------

static void base_kabsch_lapack(const mvs_state *st, int threads)
{
    const uint32_t B = st->kabsch_p.batch, N = st->kabsch_p.n_atoms;
    const float *mob = (const float *)st->b_in0.contents;
    const float *ref = (const float *)st->b_in1.contents;
    const float *w = (const float *)st->b_in2.contents;
    float *rot_out = (float *)st->b_out0.contents;
    float *trans_out = (float *)st->b_out1.contents;
    float *rmsd_out = (float *)st->b_out2.contents;

    // Pre-centered weighted ref in ws[0..3*N), per-thread Xc[3*N] in ws + 3*N
    float *ws = (float *)st->base_ws;
    float *Yc = ws;
    double sw = 0.0, cyx = 0.0, cyy = 0.0, cyz = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w ? (double)w[i] : 1.0;
        sw += wi;
        cyx += wi * ref[i * 4u + 0u];
        cyy += wi * ref[i * 4u + 1u];
        cyz += wi * ref[i * 4u + 2u];
    }
    double my0 = cyx / sw, my1 = cyy / sw, my2 = cyz / sw;
    double y_e = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w ? (double)w[i] : 1.0;
        double sqw = sqrt(wi);
        double dx = ref[i * 4u + 0u] - my0;
        double dy = ref[i * 4u + 1u] - my1;
        double dz = ref[i * 4u + 2u] - my2;
        Yc[i * 3u + 0u] = (float)(sqw * dx);
        Yc[i * 3u + 1u] = (float)(sqw * dy);
        Yc[i * 3u + 2u] = (float)(sqw * dz);
        y_e += wi * (dx * dx + dy * dy + dz * dz);
    }

    const uint32_t T = threads > 1 ? (B < MVS_CPU_THREADS ? B : MVS_CPU_THREADS) : 1u;
    void (^work)(size_t) = ^(size_t tid) {
        float *Xc = ws + (size_t)(1u + tid) * 3u * N;
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / T);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / T);
        for (uint32_t b = b0; b < b1; b++) {
            const float *mb = mob + (size_t)b * N * 4u;
            double cxx = 0.0, cxy = 0.0, cxz = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w ? (double)w[i] : 1.0;
                cxx += wi * mb[i * 4u + 0u];
                cxy += wi * mb[i * 4u + 1u];
                cxz += wi * mb[i * 4u + 2u];
            }
            double mx0 = cxx / sw, mx1 = cxy / sw, mx2 = cxz / sw;
            double x_e = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w ? (double)w[i] : 1.0;
                double sqw = sqrt(wi);
                double dx = mb[i * 4u + 0u] - mx0;
                double dy = mb[i * 4u + 1u] - mx1;
                double dz = mb[i * 4u + 2u] - mx2;
                Xc[i * 3u + 0u] = (float)(sqw * dx);
                Xc[i * 3u + 1u] = (float)(sqw * dy);
                Xc[i * 3u + 2u] = (float)(sqw * dz);
                x_e += wi * (dx * dx + dy * dy + dz * dz);
            }
            // H = Xc^T * Yc [3 x 3] row-major via cblas_sgemm
            float H[9];
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 3, 3, (int)N,
                        1.0f, Xc, 3, Yc, 3, 0.0f, H, 3);
            // In Fortran col-major, memory H is H^T = Uf * S * VTf => H = VTf^T * S * Uf^T
            // So V_kabsch = Uf (col-major 3x3), U_kabsch^T = VTf (col-major 3x3)
            char jobu = 'A', jobvt = 'A';
            __LAPACK_int m3 = 3, n3 = 3, lda = 3, ldu = 3, ldvt = 3, lwork = 64, info = 0;
            float S[3], Uf[9], VTf[9], lwk[64];
            sgesvd_(&jobu, &jobvt, &m3, &n3, H, &lda, S, Uf, &ldu, VTf, &ldvt,
                    lwk, &lwork, &info);
            // R_raw = Uf * VTf (col-major: R_col[r + 3*c] = sum_k Uf[r + 3*k] * VTf[k + 3*c])
            // Wait: H = U * S * V^T => H^T = V * S * U^T, so Uf = V and VTf = U^T!
            // Therefore R_kabsch = V * U^T = Uf * VTf!
            // Check det(Uf * VTf)
            double R_c[9];
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++)
                    R_c[r * 3 + c] = (double)Uf[r + 0] * VTf[0 + 3 * c] +
                                     (double)Uf[r + 3] * VTf[1 + 3 * c] +
                                     (double)Uf[r + 6] * VTf[2 + 3 * c];
            double det = R_c[0] * (R_c[4] * R_c[8] - R_c[5] * R_c[7]) -
                         R_c[1] * (R_c[3] * R_c[8] - R_c[5] * R_c[6]) +
                         R_c[2] * (R_c[3] * R_c[7] - R_c[4] * R_c[6]);
            double sgn = det < 0.0 ? -1.0 : 1.0;
            float *Ro = rot_out + (size_t)b * 9u;
            for (int r = 0; r < 3; r++)
                for (int c = 0; c < 3; c++) {
                    double v = (double)Uf[r + 0] * VTf[0 + 3 * c] +
                               (double)Uf[r + 3] * VTf[1 + 3 * c] +
                               sgn * (double)Uf[r + 6] * VTf[2 + 3 * c];
                    Ro[r * 3 + c] = (float)v;
                }
            float *to = trans_out + (size_t)b * 4u;
            to[0] = (float)(my0 - (Ro[0] * mx0 + Ro[1] * mx1 + Ro[2] * mx2));
            to[1] = (float)(my1 - (Ro[3] * mx0 + Ro[4] * mx1 + Ro[5] * mx2));
            to[2] = (float)(my2 - (Ro[6] * mx0 + Ro[7] * mx1 + Ro[8] * mx2));
            to[3] = 0.0f;
            double ssd = x_e + y_e - 2.0 * ((double)S[0] + (double)S[1] + sgn * (double)S[2]);
            if (ssd <= 5e-3 * (x_e + y_e)) {
                double dssd = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    double wi = w ? (double)w[i] : 1.0;
                    double px = mb[i * 4u + 0u] - mx0, py = mb[i * 4u + 1u] - mx1, pz = mb[i * 4u + 2u] - mx2;
                    double qx = ref[i * 4u + 0u] - my0, qy = ref[i * 4u + 1u] - my1, qz = ref[i * 4u + 2u] - my2;
                    double dx = (Ro[0] * px + Ro[1] * py + Ro[2] * pz) - qx;
                    double dy = (Ro[3] * px + Ro[4] * py + Ro[5] * pz) - qy;
                    double dz = (Ro[6] * px + Ro[7] * py + Ro[8] * pz) - qz;
                    dssd += wi * (dx * dx + dy * dy + dz * dz);
                }
                ssd = dssd;
            }
            rmsd_out[b] = (float)sqrt(ssd > 0.0 ? ssd / sw : 0.0);
        }
    };
    if (T > 1u) {
        dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    } else {
        work(0u);
    }
}

static void base_kabsch_horn_gcd(const mvs_state *st, int threads)
{
    const uint32_t B = st->kabsch_p.batch, N = st->kabsch_p.n_atoms;
    const float *mob = (const float *)st->b_in0.contents;
    const float *ref = (const float *)st->b_in1.contents;
    const float *w = (const float *)st->b_in2.contents;
    float *rot_out = (float *)st->b_out0.contents;
    float *trans_out = (float *)st->b_out1.contents;
    float *rmsd_out = (float *)st->b_out2.contents;

    double sw = 0.0, cyx = 0.0, cyy = 0.0, cyz = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w ? (double)w[i] : 1.0;
        sw += wi;
        cyx += wi * ref[i * 4u + 0u];
        cyy += wi * ref[i * 4u + 1u];
        cyz += wi * ref[i * 4u + 2u];
    }
    double my0 = cyx / sw, my1 = cyy / sw, my2 = cyz / sw;
    double y_e = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w ? (double)w[i] : 1.0;
        double dx = ref[i * 4u + 0u] - my0, dy = ref[i * 4u + 1u] - my1, dz = ref[i * 4u + 2u] - my2;
        y_e += wi * (dx * dx + dy * dy + dz * dz);
    }

    const uint32_t T = threads > 1 ? (B < MVS_CPU_THREADS ? B : MVS_CPU_THREADS) : 1u;
    void (^work)(size_t) = ^(size_t tid) {
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / T);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / T);
        for (uint32_t b = b0; b < b1; b++) {
            const float *mb = mob + (size_t)b * N * 4u;
            double cxx = 0.0, cxy = 0.0, cxz = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w ? (double)w[i] : 1.0;
                cxx += wi * mb[i * 4u + 0u];
                cxy += wi * mb[i * 4u + 1u];
                cxz += wi * mb[i * 4u + 2u];
            }
            double mx0 = cxx / sw, mx1 = cxy / sw, mx2 = cxz / sw;
            double sxx = 0, sxy = 0, sxz = 0, syx = 0, syy = 0, syz = 0, szx = 0, szy = 0, szz = 0, x_e = 0;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w ? (double)w[i] : 1.0;
                double px = mb[i * 4u + 0u] - mx0, py = mb[i * 4u + 1u] - mx1, pz = mb[i * 4u + 2u] - mx2;
                double qx = ref[i * 4u + 0u] - my0, qy = ref[i * 4u + 1u] - my1, qz = ref[i * 4u + 2u] - my2;
                x_e += wi * (px * px + py * py + pz * pz);
                sxx += wi * px * qx; sxy += wi * px * qy; sxz += wi * px * qz;
                syx += wi * py * qx; syy += wi * py * qy; syz += wi * py * qz;
                szx += wi * pz * qx; szy += wi * pz * qy; szz += wi * pz * qz;
            }
            double K[16] = {
                sxx + syy + szz, syz - szy, szx - sxz, sxy - syx,
                syz - szy, sxx - syy - szz, sxy + syx, szx + sxz,
                szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy,
                sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz
            };
            double V[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
            for (int swp = 0; swp < 12; swp++) {
                for (int p = 0; p < 3; p++)
                    for (int q = p + 1; q < 4; q++) {
                        double apq = K[p * 4 + q];
                        if (fabs(apq) <= 1e-15) continue;
                        double tau = (K[q * 4 + q] - K[p * 4 + p]) / (2.0 * apq);
                        double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                        for (int r = 0; r < 4; r++) {
                            if (r != p && r != q) {
                                double arp = K[r * 4 + p], arq = K[r * 4 + q];
                                K[r * 4 + p] = K[p * 4 + r] = c * arp - s * arq;
                                K[r * 4 + q] = K[q * 4 + r] = s * arp + c * arq;
                            }
                            double vrp = V[r * 4 + p], vrq = V[r * 4 + q];
                            V[r * 4 + p] = c * vrp - s * vrq;
                            V[r * 4 + q] = s * vrp + c * vrq;
                        }
                        double app = K[p * 4 + p], aqq = K[q * 4 + q];
                        K[p * 4 + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                        K[q * 4 + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                        K[p * 4 + q] = K[q * 4 + p] = 0.0;
                    }
            }
            int best = 0;
            for (int k = 1; k < 4; k++) if (K[k * 4 + k] > K[best * 4 + best]) best = k;
            double qw = V[0 * 4 + best], qx = V[1 * 4 + best], qy = V[2 * 4 + best], qz = V[3 * 4 + best];
            float *Ro = rot_out + (size_t)b * 9u;
            mvs_make_rot(qw, qx, qy, qz, Ro);
            float *to = trans_out + (size_t)b * 4u;
            to[0] = (float)(my0 - (Ro[0] * mx0 + Ro[1] * mx1 + Ro[2] * mx2));
            to[1] = (float)(my1 - (Ro[3] * mx0 + Ro[4] * mx1 + Ro[5] * mx2));
            to[2] = (float)(my2 - (Ro[6] * mx0 + Ro[7] * mx1 + Ro[8] * mx2));
            to[3] = 0.0f;
            double ssd = x_e + y_e - 2.0 * K[best * 4 + best];
            rmsd_out[b] = (float)sqrt(ssd > 0.0 ? ssd / sw : 0.0);
        }
    };
    if (T > 1u) {
        dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), work);
    } else {
        work(0u);
    }
}

// ---------------------------------------------------------------------------
// Case 6 Baselines: 10-Core Accelerate cblas+vForce, GCD, & Apple MPSGraph
// ---------------------------------------------------------------------------

static void mvs_rdf_norm_base(const uint32_t *counts, float *gr, uint32_t nb,
                              float rmax, uint32_t B, uint32_t N)
{
    double dr = (double)rmax / (double)nb;
    double n_pairs = (double)B * (double)N * (double)N;
    double v_tot = (4.0 / 3.0) * MVS_PI * (double)rmax * (double)rmax * (double)rmax;
    for (uint32_t k = 0u; k < nb; k++) {
        double r0 = k * dr, r1 = (k + 1u) * dr;
        double dv = (4.0 / 3.0) * MVS_PI * (r1 * r1 * r1 - r0 * r0 * r0);
        double ideal = n_pairs * (dv / v_tot);
        gr[k] = ideal > 0.0 ? (float)((double)counts[k] / ideal) : 0.0f;
    }
}

static void base_contact_vforce_gcd(const mvs_state *st, int use_vforce)
{
    const bm_mol_contact_params *p = &st->contact_p;
    const uint32_t B = p->batch, N = p->n_atoms, nb = p->n_bins;
    const float r0 = p->r0, beta = p->beta, inv_dr = (float)nb / p->rdf_r_max;
    const float *coords = (const float *)st->b_in0.contents;
    const float *nmask = (const float *)st->b_in1.contents;
    float *cm_out = (float *)st->b_out0.contents;
    float *q_out = (float *)st->b_out1.contents;
    uint32_t *rdf_c = (uint32_t *)st->b_out2.contents;
    float *rdf_g = (float *)st->b_out3.contents;

    double nat_den = 0.0;
    for (uint32_t i = 0u; i < N; i++)
        for (uint32_t j = i + 1u; j < N; j++)
            nat_den += (double)nmask[(size_t)i * N + j];

    // Workspace: per thread: [N*3] xyz + [N] x2 + [N*N] d_tmp + [nb] hist_u32
    const size_t t_floats = (size_t)N * 3u + N + (size_t)N * N + nb;
    float *ws = (float *)st->base_ws;
    const uint32_t T = B < MVS_CPU_THREADS ? B : MVS_CPU_THREADS;
    dispatch_apply(T, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t tid) {
        float *tb = ws + tid * t_floats;
        float *xyz = tb;
        float *x2 = xyz + (size_t)N * 3u;
        float *dtmp = x2 + N;
        uint32_t *lhist = (uint32_t *)(dtmp + (size_t)N * N);
        memset(lhist, 0, nb * sizeof(uint32_t));
        uint32_t b0 = (uint32_t)(((uint64_t)B * tid) / T);
        uint32_t b1 = (uint32_t)(((uint64_t)B * (tid + 1u)) / T);
        int nn_int = (int)(N * N);
        for (uint32_t b = b0; b < b1; b++) {
            const float *cb = coords + (size_t)b * N * 4u;
            float *co = cm_out + (size_t)b * N * N;
            if (use_vforce) {
                for (uint32_t i = 0u; i < N; i++) {
                    float x = cb[i * 4u + 0u], y = cb[i * 4u + 1u], z = cb[i * 4u + 2u];
                    xyz[i * 3u + 0u] = x; xyz[i * 3u + 1u] = y; xyz[i * 3u + 2u] = z;
                    x2[i] = x * x + y * y + z * z;
                }
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)N, (int)N, 3,
                            -2.0f, xyz, 3, xyz, 3, 0.0f, dtmp, (int)N);
                for (uint32_t i = 0u; i < N; i++) {
                    float xi2 = x2[i];
                    float *row = dtmp + (size_t)i * N;
                    for (uint32_t j = 0u; j < N; j++) {
                        float v = xi2 + x2[j] + row[j];
                        row[j] = v > 0.0f ? v : 0.0f;
                    }
                    row[i] = 0.0f;
                }
                vvsqrtf(dtmp, dtmp, &nn_int);
                for (size_t k = 0u; k < (size_t)N * N; k++) {
                    co[k] = -beta * (r0 - dtmp[k]);
                }
                vvexpf(co, co, &nn_int);
                double qnum = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    co[(size_t)i * N + i] = 0.0f;
                    for (uint32_t j = i + 1u; j < N; j++) {
                        size_t ij = (size_t)i * N + j, ji = (size_t)j * N + i;
                        float cv = 1.0f / (1.0f + co[ij]);
                        co[ij] = cv; co[ji] = cv;
                        qnum += (double)cv * (double)nmask[ij];
                        float d = dtmp[ij];
                        if (d < p->rdf_r_max) {
                            uint32_t bin = (uint32_t)(d * inv_dr);
                            if (bin < nb) lhist[bin] += 2u;
                        }
                    }
                }
                q_out[b] = nat_den > 0.0 ? (float)(qnum / nat_den) : 0.0f;
            } else {
                double qnum = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    co[(size_t)i * N + i] = 0.0f;
                    float xi = cb[i * 4u + 0u], yi = cb[i * 4u + 1u], zi = cb[i * 4u + 2u];
                    for (uint32_t j = i + 1u; j < N; j++) {
                        float dx = xi - cb[j * 4u + 0u];
                        float dy = yi - cb[j * 4u + 1u];
                        float dz = zi - cb[j * 4u + 2u];
                        float d = sqrtf(dx * dx + dy * dy + dz * dz);
                        float cv = 1.0f / (1.0f + expf(-beta * (r0 - d)));
                        size_t ij = (size_t)i * N + j, ji = (size_t)j * N + i;
                        co[ij] = cv; co[ji] = cv;
                        qnum += (double)cv * (double)nmask[ij];
                        if (d < p->rdf_r_max) {
                            uint32_t bin = (uint32_t)(d * inv_dr);
                            if (bin < nb) lhist[bin] += 2u;
                        }
                    }
                }
                q_out[b] = nat_den > 0.0 ? (float)(qnum / nat_den) : 0.0f;
            }
        }
    });
    memset(rdf_c, 0, nb * sizeof(uint32_t));
    for (uint32_t t = 0u; t < T; t++) {
        uint32_t *lh = (uint32_t *)(ws + t * t_floats + (size_t)N * 3u + N + (size_t)N * N);
        for (uint32_t k = 0u; k < nb; k++) rdf_c[k] += lh[k];
    }
    mvs_rdf_norm_base(rdf_c, rdf_g, nb, p->rdf_r_max, B, N);
}

// Apple MPSGraph Batched Contact Map + Q(b) + RDF (chunked single-CB for <= 6 GiB RAM)
static int mvs_build_contact_mps(mvs_state *st)
{
    const bm_mol_contact_params *p = &st->contact_p;
    const uint32_t B = p->batch, N = p->n_atoms, nb = p->n_bins;
    uint32_t chunk = (16u << 20) / (N * N);
    if (chunk < 1u) chunk = 1u;
    if (chunk > B) chunk = B;
    while (chunk > 1u && (B % chunk) != 0u) chunk--;
    st->mps_chunk = chunk;

    @autoreleasepool {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSArray<NSNumber *> *sh_c = @[@(chunk), @(N), @4];
        NSArray<NSNumber *> *sh_nm = @[@(N), @(N)];
        MPSGraphTensor *t_c = [g placeholderWithShape:sh_c dataType:MPSDataTypeFloat32 name:@"coords"];
        MPSGraphTensor *t_nm = [g placeholderWithShape:sh_nm dataType:MPSDataTypeFloat32 name:@"nmask"];
        MPSGraphTensor *xyz = [g sliceTensor:t_c dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *x2 = [g reductionSumWithTensor:[g squareWithTensor:xyz name:nil] axis:2 name:nil]; // [C, N, 1]
        MPSGraphTensor *gram = [g matrixMultiplicationWithPrimaryTensor:xyz
                                                        secondaryTensor:[g transposeTensor:xyz dimension:1 withDimension:2 name:nil] name:nil];
        MPSGraphTensor *d2 = [g maximumWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g additionWithPrimaryTensor:x2 secondaryTensor:[g transposeTensor:x2 dimension:1 withDimension:2 name:nil] name:nil]
                                                                         secondaryTensor:[g multiplicationWithPrimaryTensor:[g constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:gram name:nil] name:nil]
                                         secondaryTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];
        MPSGraphTensor *d = [g squareRootWithTensor:d2 name:nil];
        MPSGraphTensor *arg = [g multiplicationWithPrimaryTensor:[g constantWithScalar:p->beta dataType:MPSDataTypeFloat32]
                                                 secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:p->r0 dataType:MPSDataTypeFloat32] secondaryTensor:d name:nil] name:nil];
        MPSGraphTensor *sig = [g sigmoidWithTensor:arg name:nil];
        // Zero diagonal
        MPSGraphTensor *ci = [g coordinateAlongAxis:0 withShape:@[@(N), @(N)] name:nil];
        MPSGraphTensor *cj = [g coordinateAlongAxis:1 withShape:@[@(N), @(N)] name:nil];
        MPSGraphTensor *off_diag = [g notEqualWithPrimaryTensor:ci secondaryTensor:cj name:nil];
        MPSGraphTensor *off_3 = [g reshapeTensor:off_diag withShape:@[@1, @(N), @(N)] name:nil];
        MPSGraphTensor *cm = [g selectWithPredicateTensor:off_3 truePredicateTensor:sig
                                     falsePredicateTensor:[g constantWithScalar:0.0 dataType:MPSDataTypeFloat32] name:nil];

        // Q(b) = sum_{i,j} (cm * nmask) / sum_{i,j} nmask (symmetric mask, both halves cancel factor 2)
        MPSGraphTensor *nm_3 = [g reshapeTensor:t_nm withShape:@[@1, @(N), @(N)] name:nil];
        MPSGraphTensor *qnum = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:cm secondaryTensor:nm_3 name:nil] axes:@[@1, @2] name:nil];
        MPSGraphTensor *qden = [g reductionSumWithTensor:t_nm axes:@[@0, @1] name:nil];
        MPSGraphTensor *qb = [g reshapeTensor:[g divisionWithPrimaryTensor:qnum secondaryTensor:qden name:nil] withShape:@[@(chunk)] name:nil];

        // Privatized per-row RDF histogram via scatterND batchDimensions:2 ([chunk, N, nb+1] -> sum)
        MPSGraphTensor *in_rng = [g logicalANDWithPrimaryTensor:off_3
                                                secondaryTensor:[g lessThanWithPrimaryTensor:d secondaryTensor:[g constantWithScalar:p->rdf_r_max dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *bf = [g floorWithTensor:[g multiplicationWithPrimaryTensor:d secondaryTensor:[g constantWithScalar:((double)nb / (double)p->rdf_r_max) dataType:MPSDataTypeFloat32] name:nil] name:nil];
        MPSGraphTensor *bi = [g clampWithTensor:[g castTensor:bf toType:MPSDataTypeInt32 name:nil]
                                 minValueTensor:[g constantWithScalar:0 dataType:MPSDataTypeInt32]
                                 maxValueTensor:[g constantWithScalar:(double)(nb - 1u) dataType:MPSDataTypeInt32] name:nil];
        MPSGraphTensor *ovf = [g constantWithScalar:(double)nb dataType:MPSDataTypeInt32];
        MPSGraphTensor *bins = [g reshapeTensor:[g selectWithPredicateTensor:in_rng truePredicateTensor:bi falsePredicateTensor:ovf name:nil]
                                      withShape:@[@(chunk), @(N), @(N), @1] name:nil];
        MPSGraphTensor *ones = [g constantWithScalar:1 shape:@[@(chunk), @(N), @(N)] dataType:MPSDataTypeInt32];
        MPSGraphTensor *h_priv = [g scatterNDWithDataTensor:[g constantWithScalar:0 shape:@[@(chunk), @(N), @(nb + 1u)] dataType:MPSDataTypeInt32]
                                              updatesTensor:ones indicesTensor:bins batchDimensions:2
                                                       mode:MPSGraphScatterModeAdd name:nil];
        MPSGraphTensor *h_ext = [g reshapeTensor:[g reductionSumWithTensor:h_priv axes:@[@0, @1] name:nil]
                                       withShape:@[@(nb + 1u)] name:nil];
        MPSGraphTensor *hist = [g sliceTensor:h_ext dimension:0 start:0 length:(NSInteger)nb name:nil];

        NSArray<MPSGraphTensor *> *feeds = @[t_c, t_nm];
        NSArray<MPSGraphShapedType *> *ftypes = @[
            [[MPSGraphShapedType alloc] initWithShape:sh_c dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:sh_nm dataType:MPSDataTypeFloat32],
        ];
        if (!mvs_bundle_compile(&st->mps_b, g, feeds, ftypes, @[cm, qb, hist])) {
            return 0;
        }
        if (chunk == B) {
            NSArray<MPSGraphTensorData *> *ftd = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in0 shape:sh_c dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh_nm dataType:MPSDataTypeFloat32],
            ];
            NSArray<MPSGraphTensorData *> *ttd = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out0 shape:@[@(B), @(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out1 shape:@[@(B)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out2 shape:@[@(nb)] dataType:MPSDataTypeInt32],
            ];
            if (!mvs_args_bind(&st->mps_a, &st->mps_b, ftd, ttd)) {
                mvs_mps_bundle_clear(&st->mps_b);
                return 0;
            }
        } else {
            st->b_tmp0 = mvs_alloc_shared((size_t)chunk * N * 16u);
            st->b_tmp1 = mvs_alloc_shared((size_t)chunk * N * N * sizeof(float));
            st->b_tmp2 = mvs_alloc_shared((size_t)chunk * sizeof(float));
            st->b_tmp3 = mvs_alloc_shared((size_t)(B / chunk) * nb * sizeof(int32_t));
            if (st->b_tmp0 == nil || st->b_tmp1 == nil || st->b_tmp2 == nil || st->b_tmp3 == nil) {
                mvs_mps_bundle_clear(&st->mps_b);
                return 0;
            }
            NSArray<MPSGraphTensorData *> *ftd = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tmp0 shape:sh_c dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_in1 shape:sh_nm dataType:MPSDataTypeFloat32],
            ];
            NSArray<MPSGraphTensorData *> *ttd = @[
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tmp1 shape:@[@(chunk), @(N), @(N)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tmp2 shape:@[@(chunk)] dataType:MPSDataTypeFloat32],
                [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_out2 shape:@[@(nb)] dataType:MPSDataTypeInt32],
            ];
            if (!mvs_args_bind(&st->mps_a, &st->mps_b, ftd, ttd)) {
                mvs_mps_bundle_clear(&st->mps_b);
                return 0;
            }
        }
        st->has_mps = 1;
        return 1;
    }
}

static bm_status base_contact_mps_run(const mvs_state *st, mvs_cand c)
{
    const bm_mol_contact_params *p = &st->contact_p;
    const uint32_t B = p->batch, N = p->n_atoms, nb = p->n_bins;
    const uint32_t chunk = st->mps_chunk;
    if (chunk == B) {
        bm_status rc = mvs_run_bundle(&st->mps_b, &st->mps_a, c);
        if (rc != BM_OK) return rc;
        mvs_rdf_norm_base((const uint32_t *)st->b_out2.contents,
                          (float *)st->b_out3.contents, nb, p->rdf_r_max, B, N);
        return BM_OK;
    }
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        const uint32_t nchunks = B / chunk;
        for (uint32_t ci = 0u; ci < nchunks; ci++) {
            uint32_t f0 = ci * chunk;
            id<MTLBlitCommandEncoder> bl0 = [mcb blitCommandEncoder];
            [bl0 copyFromBuffer:st->b_in0
                   sourceOffset:(NSUInteger)f0 * N * 16u
                       toBuffer:st->b_tmp0
              destinationOffset:0u
                           size:(NSUInteger)chunk * N * 16u];
            [bl0 endEncoding];
            mvs_encode_bundle(mcb, &st->mps_b, &st->mps_a, c);
            id<MTLBlitCommandEncoder> bl1 = [mcb blitCommandEncoder];
            [bl1 copyFromBuffer:st->b_tmp1
                   sourceOffset:0u
                       toBuffer:st->b_out0
              destinationOffset:(NSUInteger)f0 * N * N * sizeof(float)
                           size:(NSUInteger)chunk * N * N * sizeof(float)];
            [bl1 copyFromBuffer:st->b_tmp2
                   sourceOffset:0u
                       toBuffer:st->b_out1
              destinationOffset:(NSUInteger)f0 * sizeof(float)
                           size:(NSUInteger)chunk * sizeof(float)];
            [bl1 copyFromBuffer:st->b_out2
                   sourceOffset:0u
                       toBuffer:st->b_tmp3
              destinationOffset:(NSUInteger)ci * nb * sizeof(uint32_t)
                           size:(NSUInteger)nb * sizeof(uint32_t)];
            [bl1 endEncoding];
        }
        bm_status rc = mvs_wait_mps_cb(mcb);
        if (rc != BM_OK) return rc;
        uint32_t *tot_c = (uint32_t *)st->b_out2.contents;
        const uint32_t *part_c = (const uint32_t *)st->b_tmp3.contents;
        memset(tot_c, 0, nb * sizeof(uint32_t));
        for (uint32_t ci = 0u; ci < nchunks; ci++)
            for (uint32_t k = 0u; k < nb; k++)
                tot_c[k] += part_c[(size_t)ci * nb + k];
        mvs_rdf_norm_base(tot_c, (float *)st->b_out3.contents, nb, p->rdf_r_max, B, N);
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Unified Runner & Timed Sampler (info == NULL inside timed loops!)
// ---------------------------------------------------------------------------

static bm_status mvs_run_ours(const mvs_state *st)
{
    bm_mol_buf z = {NULL, 0u};
    switch (st->kind) {
    case MVS_HETERO_SASA:
        return bm_gpu_mol_sasa_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                   mvs_buf(st->out0), mvs_buf(st->out1),
                                   NULL, NULL, &st->sasa_p, NULL);
    case MVS_HETERO_GBSA:
        return bm_gpu_mol_gbsa_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                   mvs_buf(st->in2), mvs_buf(st->out0),
                                   mvs_buf(st->out1), NULL, &st->gbsa_p, NULL);
    case MVS_GPU_PB:
        return bm_gpu_mol_pb_solve_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                       mvs_buf(st->in2), mvs_buf(st->in3),
                                       mvs_buf(st->out0), NULL, &st->pb_p, NULL);
    case MVS_GPU_DOCK:
        return bm_gpu_mol_fft_dock_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                       mvs_buf(st->in2), mvs_buf(st->in3),
                                       mvs_buf(st->out0), z, &st->dock_p, NULL);
    case MVS_HETERO_KABSCH:
        return bm_gpu_mol_kabsch_rmsd_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                          mvs_buf(st->in2), mvs_buf(st->out0),
                                          mvs_buf(st->out1), mvs_buf(st->out2),
                                          z, &st->kabsch_p, NULL);
    case MVS_HETERO_CONTACT:
        return bm_gpu_mol_contact_map_f32(st->ctx, mvs_buf(st->in0), mvs_buf(st->in1),
                                          z, mvs_buf(st->out0), mvs_buf(st->out1),
                                          mvs_buf(st->out2), mvs_buf(st->out3),
                                          &st->contact_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status mvs_run_base_cand(const mvs_state *st, mvs_cand c)
{
    switch (st->kind) {
    case MVS_HETERO_SASA:
        base_sasa_gcd(st, c == MC_GCD_1T ? 1 : (int)MVS_CPU_THREADS);
        return BM_OK;
    case MVS_HETERO_GBSA:
        if (mvs_is_mpsg(c)) return mvs_run_bundle(&st->mps_b, &st->mps_a, c);
        base_gbsa_vforce_gcd(st, c == MC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    case MVS_GPU_PB:
        if (mvs_is_mpsg(c)) return mvs_run_bundle(&st->mps_b, &st->mps_a, c);
        base_pb_gcd(st, c == MC_GCD_1T ? 1 : (int)MVS_CPU_THREADS);
        return BM_OK;
    case MVS_GPU_DOCK:
        if (mvs_is_mpsg(c)) return base_dock_mps_run(st, c);
        base_dock_vdsp(st, c == MC_GCD_1T ? 1 : (int)MVS_CPU_THREADS);
        return BM_OK;
    case MVS_HETERO_KABSCH:
        if (c == MC_LAPACK_10C) base_kabsch_lapack(st, (int)MVS_CPU_THREADS);
        else base_kabsch_horn_gcd(st, c == MC_GCD_1T ? 1 : (int)MVS_CPU_THREADS);
        return BM_OK;
    case MVS_HETERO_CONTACT:
        if (mvs_is_mpsg(c)) return base_contact_mps_run(st, c);
        base_contact_vforce_gcd(st, c == MC_VFORCE_10C ? 1 : 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status mvs_sample(void *v, int side, uint32_t calls, uint64_t *ns)
{
    mvs_state *st = (mvs_state *)v;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS) ? mvs_run_ours(st)
                                         : mvs_run_base_cand(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Independent Verification Helpers (strict finiteness + accuracy checks)
// ---------------------------------------------------------------------------

static void mvs_check_f32_arr(const float *got, const float *ref, size_t n,
                              double rel_tol, int *pass_out, double *rel_out)
{
    double e2 = 0.0, r2 = 0.0;
    int ok = 1;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            ok = 0;
            break;
        }
        double d = (double)got[i] - (double)ref[i];
        e2 += d * d;
        r2 += (double)ref[i] * (double)ref[i];
    }
    double rel = r2 > 0.0 ? sqrt(e2 / r2) : sqrt(e2);
    if (!isfinite(rel) || rel > rel_tol) ok = 0;
    *pass_out = ok;
    *rel_out = rel;
}

static double mvs_pb_discrete_rel_resid(const float *eps, const float *k2,
                                        const float *rho, const float *phi,
                                        uint32_t nx, uint32_t ny, uint32_t nz,
                                        float h, int nonlin, int *finite_out)
{
    const uint32_t xy = nx * ny;
    const double inv_h2 = 1.0 / ((double)h * (double)h);
    double r2 = 0.0, b2 = 0.0;
    *finite_out = 1;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = (size_t)z * xy + (size_t)y * nx + x;
                float pc = phi[idx];
                if (!isfinite(pc)) { *finite_out = 0; return INFINITY; }
                if (x == 0u || x + 1u == nx || y == 0u || y + 1u == ny ||
                    z == 0u || z + 1u == nz)
                    continue;
                double ec = eps[idx];
                double exm = 2.0 * ec * eps[idx - 1u] / (ec + eps[idx - 1u]);
                double exp_ = 2.0 * ec * eps[idx + 1u] / (ec + eps[idx + 1u]);
                double eym = 2.0 * ec * eps[idx - nx] / (ec + eps[idx - nx]);
                double eyp = 2.0 * ec * eps[idx + nx] / (ec + eps[idx + nx]);
                double ezm = 2.0 * ec * eps[idx - xy] / (ec + eps[idx - xy]);
                double ezp = 2.0 * ec * eps[idx + xy] / (ec + eps[idx + xy]);
                double lap = ((exm + exp_ + eym + eyp + ezm + ezp) * pc -
                              (exm * phi[idx - 1u] + exp_ * phi[idx + 1u] +
                               eym * phi[idx - nx] + eyp * phi[idx + nx] +
                               ezm * phi[idx - xy] + ezp * phi[idx + xy])) * inv_h2;
                double kt = (double)k2[idx] * (nonlin ? sinh((double)pc) : (double)pc);
                double res = (double)rho[idx] - (lap + kt);
                r2 += res * res;
                b2 += (double)rho[idx] * (double)rho[idx];
            }
        }
    }
    return b2 > 0.0 ? sqrt(r2 / b2) : sqrt(r2);
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_mol_prepare
// ---------------------------------------------------------------------------

bm_status vs_mol_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        snprintf(message, message_size, "invalid vs_mol_prepare request");
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);
    for (int i = 0; i < request->dim_count; i++) {
        if (request->dims[i] == 0ull ||
            request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size,
                     "dimension %d (%llu) out of valid range", i,
                     (unsigned long long)request->dims[i]);
            return BM_ERR_RANGE;
        }
    }

    mvs_kind kind;
    bm_mol_mode ctx_mode;
    if (strcmp(request->name, "mol.hetero.sasa.f32") == 0) {
        kind = MVS_HETERO_SASA; ctx_mode = BM_MOL_HETERO;
        if (request->dim_count != 2) {
            snprintf(message, message_size, "expected NxM (n_atoms x n_sphere_pts)");
            return BM_ERR_ARG;
        }
    } else if (strcmp(request->name, "mol.hetero.gbsa.f32") == 0) {
        kind = MVS_HETERO_GBSA; ctx_mode = BM_MOL_HETERO;
        if (request->dim_count != 1) {
            snprintf(message, message_size, "expected N (n_atoms)");
            return BM_ERR_ARG;
        }
    } else if (strcmp(request->name, "gpu.mol.pb_solve.f32") == 0) {
        kind = MVS_GPU_PB; ctx_mode = BM_MOL_GPU;
        if (request->dim_count != 3) {
            snprintf(message, message_size, "expected nx x ny x nz");
            return BM_ERR_ARG;
        }
    } else if (strcmp(request->name, "gpu.mol.fft_dock.f32") == 0) {
        kind = MVS_GPU_DOCK; ctx_mode = BM_MOL_GPU;
        if (request->dim_count != 2) {
            snprintf(message, message_size, "expected grid_n x n_orientations");
            return BM_ERR_ARG;
        }
    } else if (strcmp(request->name, "mol.hetero.kabsch_rmsd.f32") == 0) {
        kind = MVS_HETERO_KABSCH; ctx_mode = BM_MOL_HETERO;
        if (request->dim_count != 2) {
            snprintf(message, message_size, "expected batch x n_atoms");
            return BM_ERR_ARG;
        }
    } else if (strcmp(request->name, "mol.hetero.contact_map.f32") == 0) {
        kind = MVS_HETERO_CONTACT; ctx_mode = BM_MOL_HETERO;
        if (request->dim_count != 2) {
            snprintf(message, message_size, "expected batch x n_atoms");
            return BM_ERR_ARG;
        }
    } else {
        snprintf(message, message_size, "unknown mol case '%s'", request->name);
        return BM_ERR_ARG;
    }

    @autoreleasepool {
        bm_status ms = mvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        mvs_state *st = (mvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "out of memory for mvs_state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;

        ms = bm_gpu_mol_create((__bridge void *)g_mvs_dev,
                               (__bridge void *)g_mvs_q, ctx_mode, &st->ctx,
                               message, message_size);
        if (ms != BM_OK) {
            mvs_state_free(st);
            return ms;
        }

        uint64_t rng = 0x5162A7C93B1D8F41ull ^ ((uint64_t)kind << 48);
        size_t est_ram = 0u;
        float *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        uint32_t *ref_u0 = NULL;
        bm_mol_dock_pose *ref_poses = NULL;

        // -------------------------------------------------------------------
        // Per-Case Parameter Setup, RAM Cap Guard, Data Init & Reference Eval
        // -------------------------------------------------------------------
        if (kind == MVS_HETERO_SASA) {
            const uint32_t N = (uint32_t)request->dims[0];
            const uint32_t M = (uint32_t)request->dims[1];
            st->sasa_p = (bm_mol_sasa_params){N, M, 1.4f, 0u, 0u};
            if (bm_mol_sasa_params_check(&st->sasa_p) != BM_OK) {
                snprintf(message, message_size, "invalid SASA params %ux%u", N, M);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t MAX_C = 64u * 64u * 64u;
            size_t ws_b = (size_t)M * 16u + (2u * MAX_C + 1u + 2u * N) * 4u + (size_t)N * 16u;
            est_ram = 2u * ((size_t)N * 16u + (size_t)N * 12u) + ws_b;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "SASA RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = mvs_alloc_shared((size_t)N * 16u);
            st->in1 = mvs_alloc_shared((size_t)N * 4u);
            st->out0 = mvs_alloc_shared((size_t)N * 4u);
            st->out1 = mvs_alloc_shared((size_t)N * 4u);
            st->b_in0 = mvs_alloc_shared((size_t)N * 16u);
            st->b_in1 = mvs_alloc_shared((size_t)N * 4u);
            st->b_out0 = mvs_alloc_shared((size_t)N * 4u);
            st->b_out1 = mvs_alloc_shared((size_t)N * 4u);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc((size_t)N * sizeof(float));
            ref_u0 = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
            if (!st->in0 || !st->in1 || !st->out0 || !st->out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 ||
                !st->base_ws || !ref0 || !ref_u0) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "OOM allocating SASA buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            // Generate globular protein at realistic heavy-atom density (~0.1 atoms/A^3)
            float *pr = (float *)st->in0.contents;
            float *gm = (float *)st->in1.contents;
            double box = cbrt((double)N * 12.0);
            for (uint32_t i = 0u; i < N; i++) {
                pr[i * 4u + 0u] = (float)(mvs_u01(&rng) * box);
                pr[i * 4u + 1u] = (float)(mvs_u01(&rng) * box);
                pr[i * 4u + 2u] = (float)(mvs_u01(&rng) * box);
                pr[i * 4u + 3u] = (float)(1.4 + 0.6 * mvs_u01(&rng));
                gm[i] = 0.00542f;
            }
            memcpy(st->b_in0.contents, st->in0.contents, (size_t)N * 16u);
            memcpy(st->b_in1.contents, st->in1.contents, (size_t)N * 4u);
            bm_mol_fibonacci_sphere(M, (float *)st->base_ws);
            if (bm_cpu_mol_sasa_f32(pr, gm, ref0, ref_u0, NULL, NULL,
                                    &st->sasa_p, NULL) != BM_OK) {
                free(ref0); free(ref_u0);
                snprintf(message, message_size, "SASA reference failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else if (kind == MVS_HETERO_GBSA) {
            const uint32_t N = (uint32_t)request->dims[0];
            st->gbsa_p = bm_mol_gbsa_params_default(N);
            if (bm_mol_gbsa_params_check(&st->gbsa_p) != BM_OK) {
                snprintf(message, message_size, "invalid GBSA params %u", N);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            size_t ws_b = ((size_t)2u * N + (size_t)MVS_CPU_THREADS * 3u * N) * sizeof(float);
            est_ram = 2u * ((size_t)N * 44u) + ws_b;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "GBSA RAM exceeds 6 GiB cap");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = mvs_alloc_shared((size_t)N * 16u);
            st->in1 = mvs_alloc_shared((size_t)N * 4u);
            st->in2 = mvs_alloc_shared((size_t)N * 4u);
            st->out0 = mvs_alloc_shared((size_t)N * 4u);
            st->out1 = mvs_alloc_shared((size_t)N * 16u);
            st->b_in0 = mvs_alloc_shared((size_t)N * 16u);
            st->b_in1 = mvs_alloc_shared((size_t)N * 4u);
            st->b_in2 = mvs_alloc_shared((size_t)N * 4u);
            st->b_out0 = mvs_alloc_shared((size_t)N * 4u);
            st->b_out1 = mvs_alloc_shared((size_t)N * 16u);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc((size_t)N * sizeof(float));
            ref1 = (float *)malloc((size_t)N * 4u * sizeof(float));
            if (!st->in0 || !st->in1 || !st->in2 || !st->out0 || !st->out1 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 || !st->b_out1 ||
                !st->base_ws || !ref0 || !ref1) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "OOM allocating GBSA buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *pr = (float *)st->in0.contents;
            float *q = (float *)st->in1.contents;
            float *sc = (float *)st->in2.contents;
            double box = cbrt((double)N * 15.0);
            for (uint32_t i = 0u; i < N; i++) {
                // Keep atoms separated on jittered lattice to prevent exact r=0 collisions
                uint32_t side = (uint32_t)ceil(cbrt((double)N));
                double sp = box / (double)side;
                uint32_t ix = i % side, iy = (i / side) % side, iz = i / (side * side);
                pr[i * 4u + 0u] = (float)(((double)ix + 0.25 + 0.5 * mvs_u01(&rng)) * sp);
                pr[i * 4u + 1u] = (float)(((double)iy + 0.25 + 0.5 * mvs_u01(&rng)) * sp);
                pr[i * 4u + 2u] = (float)(((double)iz + 0.25 + 0.5 * mvs_u01(&rng)) * sp);
                pr[i * 4u + 3u] = (float)(1.35 + 0.55 * mvs_u01(&rng));
                q[i] = (float)(mvs_u01(&rng) - 0.5);
                sc[i] = (float)(0.72 + 0.16 * mvs_u01(&rng));
            }
            memcpy(st->b_in0.contents, st->in0.contents, (size_t)N * 16u);
            memcpy(st->b_in1.contents, st->in1.contents, (size_t)N * 4u);
            memcpy(st->b_in2.contents, st->in2.contents, (size_t)N * 4u);
            if (bm_cpu_mol_gbsa_f32(pr, q, sc, ref0, ref1, NULL,
                                    &st->gbsa_p, NULL) != BM_OK) {
                free(ref0); free(ref1);
                snprintf(message, message_size, "GBSA reference failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            mvs_build_gbsa_mps(st);
        } else if (kind == MVS_GPU_PB) {
            const uint32_t nx = (uint32_t)request->dims[0];
            const uint32_t ny = (uint32_t)request->dims[1];
            const uint32_t nz = (uint32_t)request->dims[2];
            st->pb_p = (bm_mol_pb_params){
                nx, ny, nz, 0.5f, BM_MOL_PB_NONLINEAR, 8u, 2u, 2u, 32u, 0.0f, 0u, 0u
            };
            if (bm_mol_pb_params_check(&st->pb_p) != BM_OK) {
                snprintf(message, message_size, "invalid PB params %ux%ux%u", nx, ny, nz);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t V = (size_t)nx * ny * nz;
            mvs_pb_lvl lvls[10];
            size_t ws_f = 0u;
            mvs_pb_plan_levels(nx, ny, nz, st->pb_p.h, lvls, &ws_f);
            size_t ws_b = ws_f * sizeof(float);
            est_ram = 10u * V * sizeof(float) + ws_b;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "PB RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = mvs_alloc_shared(V * sizeof(float));
            st->in1 = mvs_alloc_shared(V * sizeof(float));
            st->in2 = mvs_alloc_shared(V * sizeof(float));
            st->in3 = mvs_alloc_shared(V * sizeof(float));
            st->out0 = mvs_alloc_shared(V * sizeof(float));
            st->b_in0 = mvs_alloc_shared(V * sizeof(float));
            st->b_in1 = mvs_alloc_shared(V * sizeof(float));
            st->b_in2 = mvs_alloc_shared(V * sizeof(float));
            st->b_in3 = mvs_alloc_shared(V * sizeof(float));
            st->b_out0 = mvs_alloc_shared(V * sizeof(float));
            st->base_ws = malloc(ws_b);
            if (!st->in0 || !st->in1 || !st->in2 || !st->in3 || !st->out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_out0 ||
                !st->base_ws) {
                snprintf(message, message_size, "OOM allocating PB buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            // Build 48-atom biomolecular charge cluster inside central box
            const uint32_t na = 48u;
            float ap[48u * 4u], aq[48u];
            double Lx = (double)(nx - 1u) * st->pb_p.h;
            double Ly = (double)(ny - 1u) * st->pb_p.h;
            double Lz = (double)(nz - 1u) * st->pb_p.h;
            for (uint32_t a = 0u; a < na; a++) {
                ap[a * 4u + 0u] = (float)((0.35 + 0.30 * mvs_u01(&rng)) * Lx);
                ap[a * 4u + 1u] = (float)((0.35 + 0.30 * mvs_u01(&rng)) * Ly);
                ap[a * 4u + 2u] = (float)((0.35 + 0.30 * mvs_u01(&rng)) * Lz);
                ap[a * 4u + 3u] = (float)(1.4 + 0.5 * mvs_u01(&rng));
                aq[a] = (float)((a & 1u ? 1.0 : -1.0) * (0.25 + 0.5 * mvs_u01(&rng)));
            }
            if (bm_mol_pb_setup_atoms_f32(
                    ap, aq, na, nx, ny, nz, st->pb_p.h, 0.0f, 0.0f, 0.0f,
                    2.0f, 78.5f, 0.125f, 1.5f, (float *)st->in0.contents,
                    (float *)st->in1.contents, (float *)st->in2.contents,
                    (float *)st->in3.contents) != BM_OK) {
                snprintf(message, message_size, "PB atom setup failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            memcpy(st->b_in0.contents, st->in0.contents, V * sizeof(float));
            memcpy(st->b_in1.contents, st->in1.contents, V * sizeof(float));
            memcpy(st->b_in2.contents, st->in2.contents, V * sizeof(float));
            memcpy(st->b_in3.contents, st->in3.contents, V * sizeof(float));
            mvs_build_pb_mps(st);
        } else if (kind == MVS_GPU_DOCK) {
            const uint32_t gn = (uint32_t)request->dims[0];
            const uint32_t B = (uint32_t)request->dims[1];
            const uint32_t M = gn >= 64u ? 1024u : 256u;
            const uint32_t K = 16u;
            st->dock_p = (bm_mol_fft_dock_params){
                gn, gn, gn, M, B, K, 1.0f,
                -0.5f * (float)gn, -0.5f * (float)gn, -0.5f * (float)gn, 0u, 0u
            };
            if (bm_mol_fft_dock_params_check(&st->dock_p) != BM_OK) {
                snprintf(message, message_size, "invalid FFT dock params %ux%u", gn, B);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t V = (size_t)gn * gn * gn;
            const size_t xy = (size_t)gn * gn;
            const uint32_t T = B < MVS_CPU_THREADS ? B : MVS_CPU_THREADS;
            size_t ws_b = (2u * V + (size_t)T * (2u * V + 2u * xy)) * sizeof(float);
            est_ram = 2u * (V * 8u + (size_t)M * 24u + (size_t)B * (36u + (size_t)K * 16u)) +
                      ws_b + (size_t)B * V * 8u;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "FFT dock RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->vdsp_log2n = mvs_log2_u32(gn);
            st->vdsp_fft_setup = vDSP_create_fftsetup(st->vdsp_log2n, FFT_RADIX2);
            st->in0 = mvs_alloc_shared(V * 8u);
            st->in1 = mvs_alloc_shared((size_t)M * 16u);
            st->in2 = mvs_alloc_shared((size_t)M * 8u);
            st->in3 = mvs_alloc_shared((size_t)B * 36u);
            st->out0 = mvs_alloc_shared((size_t)B * K * sizeof(bm_mol_dock_pose));
            st->b_in0 = mvs_alloc_shared(V * 8u);
            st->b_in1 = mvs_alloc_shared((size_t)M * 16u);
            st->b_in2 = mvs_alloc_shared((size_t)M * 8u);
            st->b_in3 = mvs_alloc_shared((size_t)B * 36u);
            st->b_out0 = mvs_alloc_shared((size_t)B * K * sizeof(bm_mol_dock_pose));
            st->base_ws = malloc(ws_b);
            ref_poses = (bm_mol_dock_pose *)malloc((size_t)B * K * sizeof(bm_mol_dock_pose));
            if (!st->vdsp_fft_setup || !st->in0 || !st->in1 || !st->in2 || !st->in3 || !st->out0 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_in3 || !st->b_out0 ||
                !st->base_ws || !ref_poses) {
                free(ref_poses);
                snprintf(message, message_size, "OOM allocating FFT dock buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *lp = (float *)st->in1.contents;
            float *lv = (float *)st->in2.contents;
            float *rots = (float *)st->in3.contents;
            double rad = 0.28 * (double)gn;
            for (uint32_t a = 0u; a < M; a++) {
                lp[a * 4u + 0u] = (float)((mvs_u01(&rng) - 0.5) * 2.0 * rad);
                lp[a * 4u + 1u] = (float)((mvs_u01(&rng) - 0.5) * 2.0 * rad);
                lp[a * 4u + 2u] = (float)((mvs_u01(&rng) - 0.5) * 2.0 * rad);
                lp[a * 4u + 3u] = 1.5f;
                lv[a * 2u + 0u] = (float)(0.6 + 0.8 * mvs_u01(&rng));
                lv[a * 2u + 1u] = (float)((mvs_u01(&rng) - 0.5) * 1.2);
            }
            // Receptor is asymmetric shifted + noise copy so Top-K scores are distinct
            float *rpos = (float *)malloc((size_t)M * 16u);
            float *rval = (float *)malloc((size_t)M * 8u);
            if (!rpos || !rval) {
                free(rpos); free(rval); free(ref_poses);
                snprintf(message, message_size, "OOM allocating receptor temp");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            for (uint32_t a = 0u; a < M; a++) {
                rpos[a * 4u + 0u] = lp[a * 4u + 0u] + 5.0f + (float)(0.2 * (mvs_u01(&rng) - 0.5));
                rpos[a * 4u + 1u] = lp[a * 4u + 1u] - 3.0f + (float)(0.2 * (mvs_u01(&rng) - 0.5));
                rpos[a * 4u + 2u] = lp[a * 4u + 2u] + 4.0f + (float)(0.2 * (mvs_u01(&rng) - 0.5));
                rpos[a * 4u + 3u] = 1.5f;
                rval[a * 2u + 0u] = lv[a * 2u + 0u] * (float)(0.8 + 0.4 * mvs_u01(&rng));
                rval[a * 2u + 1u] = lv[a * 2u + 1u] * (float)(0.8 + 0.4 * mvs_u01(&rng));
            }
            bm_mol_dock_voxelize_grid_f32(rpos, rval, M, gn, gn, gn, 1.0f,
                                          st->dock_p.origin_x, st->dock_p.origin_y,
                                          st->dock_p.origin_z, (float *)st->in0.contents);
            free(rpos); free(rval);
            for (uint32_t b = 0u; b < B; b++) {
                mvs_make_rot(mvs_u01(&rng) - 0.5, mvs_u01(&rng) - 0.5,
                             mvs_u01(&rng) - 0.5, mvs_u01(&rng) - 0.5,
                             rots + (size_t)b * 9u);
            }
            memcpy(st->b_in0.contents, st->in0.contents, V * 8u);
            memcpy(st->b_in1.contents, st->in1.contents, (size_t)M * 16u);
            memcpy(st->b_in2.contents, st->in2.contents, (size_t)M * 8u);
            memcpy(st->b_in3.contents, st->in3.contents, (size_t)B * 36u);
            if (bm_cpu_mol_fft_dock_f32((const float *)st->in0.contents, lp, lv, rots,
                                        ref_poses, NULL, &st->dock_p, NULL) != BM_OK) {
                free(ref_poses);
                snprintf(message, message_size, "FFT dock reference failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            mvs_build_dock_mps(st);
        } else if (kind == MVS_HETERO_KABSCH) {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            st->kabsch_p = (bm_mol_kabsch_params){B, N, 0u, 0u};
            if (bm_mol_kabsch_params_check(&st->kabsch_p) != BM_OK) {
                snprintf(message, message_size, "invalid Kabsch params %ux%u", B, N);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            size_t mob_b = (size_t)B * N * 16u;
            size_t ws_b = (size_t)(1u + MVS_CPU_THREADS) * 3u * N * sizeof(float);
            est_ram = 2u * (mob_b + (size_t)N * 20u + (size_t)B * 56u) + ws_b;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "Kabsch RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = mvs_alloc_shared(mob_b);
            st->in1 = mvs_alloc_shared((size_t)N * 16u);
            st->in2 = mvs_alloc_shared((size_t)N * 4u);
            st->out0 = mvs_alloc_shared((size_t)B * 36u);
            st->out1 = mvs_alloc_shared((size_t)B * 16u);
            st->out2 = mvs_alloc_shared((size_t)B * 4u);
            st->b_in0 = mvs_alloc_shared(mob_b);
            st->b_in1 = mvs_alloc_shared((size_t)N * 16u);
            st->b_in2 = mvs_alloc_shared((size_t)N * 4u);
            st->b_out0 = mvs_alloc_shared((size_t)B * 36u);
            st->b_out1 = mvs_alloc_shared((size_t)B * 16u);
            st->b_out2 = mvs_alloc_shared((size_t)B * 4u);
            st->base_ws = malloc(ws_b);
            ref0 = (float *)malloc((size_t)B * 9u * sizeof(float));
            ref1 = (float *)malloc((size_t)B * 4u * sizeof(float));
            ref2 = (float *)malloc((size_t)B * sizeof(float));
            if (!st->in0 || !st->in1 || !st->in2 || !st->out0 || !st->out1 || !st->out2 ||
                !st->b_in0 || !st->b_in1 || !st->b_in2 || !st->b_out0 || !st->b_out1 || !st->b_out2 ||
                !st->base_ws || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "OOM allocating Kabsch buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *ref = (float *)st->in1.contents;
            float *w = (float *)st->in2.contents;
            for (uint32_t i = 0u; i < N; i++) {
                double th = 0.35 * (double)i;
                ref[i * 4u + 0u] = (float)(12.0 * cos(th) + 4.0 * (mvs_u01(&rng) - 0.5));
                ref[i * 4u + 1u] = (float)(12.0 * sin(th) + 4.0 * (mvs_u01(&rng) - 0.5));
                ref[i * 4u + 2u] = (float)(0.15 * (double)i + 4.0 * (mvs_u01(&rng) - 0.5));
                ref[i * 4u + 3u] = 0.0f;
                w[i] = (float)(0.5 + 1.5 * mvs_u01(&rng));
            }
            float *mob = (float *)st->in0.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float R[9];
                mvs_make_rot(mvs_u01(&rng) - 0.5, mvs_u01(&rng) - 0.5,
                             mvs_u01(&rng) - 0.5, mvs_u01(&rng) - 0.5, R);
                float tx = (float)(20.0 * (mvs_u01(&rng) - 0.5));
                float ty = (float)(20.0 * (mvs_u01(&rng) - 0.5));
                float tz = (float)(20.0 * (mvs_u01(&rng) - 0.5));
                float *mb = mob + (size_t)b * N * 4u;
                for (uint32_t i = 0u; i < N; i++) {
                    float rx = ref[i * 4u + 0u], ry = ref[i * 4u + 1u], rz = ref[i * 4u + 2u];
                    mb[i * 4u + 0u] = R[0] * rx + R[1] * ry + R[2] * rz + tx + (float)(0.6 * (mvs_u01(&rng) - 0.5));
                    mb[i * 4u + 1u] = R[3] * rx + R[4] * ry + R[5] * rz + ty + (float)(0.6 * (mvs_u01(&rng) - 0.5));
                    mb[i * 4u + 2u] = R[6] * rx + R[7] * ry + R[8] * rz + tz + (float)(0.6 * (mvs_u01(&rng) - 0.5));
                    mb[i * 4u + 3u] = 0.0f;
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, mob_b);
            memcpy(st->b_in1.contents, st->in1.contents, (size_t)N * 16u);
            memcpy(st->b_in2.contents, st->in2.contents, (size_t)N * 4u);
            if (bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w, ref0, ref1, ref2, NULL,
                                           &st->kabsch_p, NULL) != BM_OK) {
                free(ref0); free(ref1); free(ref2);
                snprintf(message, message_size, "Kabsch reference failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
        } else {
            const uint32_t B = (uint32_t)request->dims[0];
            const uint32_t N = (uint32_t)request->dims[1];
            const uint32_t nb = 64u;
            st->contact_p = (bm_mol_contact_params){
                B, N, 8.0f, 5.0f, 20.0f, nb, 0.0f, 0.0f, 0.0f, 0u, 0u
            };
            if (bm_mol_contact_params_check(&st->contact_p) != BM_OK) {
                snprintf(message, message_size, "invalid Contact params %ux%u", B, N);
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            const size_t cm_b = (size_t)B * N * N * sizeof(float);
            const size_t t_floats = (size_t)N * 3u + N + (size_t)N * N + nb;
            const size_t ws_b = (size_t)MVS_CPU_THREADS * t_floats * sizeof(float);
            est_ram = 2u * ((size_t)B * N * 16u + (size_t)N * N * 4u + cm_b + (size_t)B * 4u) + ws_b;
            if (est_ram > MVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "Contact Map RAM %.2f GiB exceeds 6 GiB cap",
                         (double)est_ram / (double)(1ull << 30));
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            st->in0 = mvs_alloc_shared((size_t)B * N * 16u);
            st->in1 = mvs_alloc_shared((size_t)N * N * 4u);
            st->out0 = mvs_alloc_shared(cm_b);
            st->out1 = mvs_alloc_shared((size_t)B * 4u);
            st->out2 = mvs_alloc_shared((size_t)nb * 4u);
            st->out3 = mvs_alloc_shared((size_t)nb * 4u);
            st->b_in0 = mvs_alloc_shared((size_t)B * N * 16u);
            st->b_in1 = mvs_alloc_shared((size_t)N * N * 4u);
            st->b_out0 = mvs_alloc_shared(cm_b);
            st->b_out1 = mvs_alloc_shared((size_t)B * 4u);
            st->b_out2 = mvs_alloc_shared((size_t)nb * 4u);
            st->b_out3 = mvs_alloc_shared((size_t)nb * 4u);
            st->base_ws = malloc(ws_b);
            // Reference checks exact Q(b), RDF counts/g(r), plus sampled frames of contact_out
            ref1 = (float *)malloc((size_t)B * sizeof(float));
            ref_u0 = (uint32_t *)malloc((size_t)nb * sizeof(uint32_t));
            ref3 = (float *)malloc((size_t)nb * sizeof(float));
            if (!st->in0 || !st->in1 || !st->out0 || !st->out1 || !st->out2 || !st->out3 ||
                !st->b_in0 || !st->b_in1 || !st->b_out0 || !st->b_out1 || !st->b_out2 || !st->b_out3 ||
                !st->base_ws || !ref1 || !ref_u0 || !ref3) {
                free(ref1); free(ref_u0); free(ref3);
                snprintf(message, message_size, "OOM allocating Contact buffers");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            float *coords = (float *)st->in0.contents;
            float *nmask = (float *)st->in1.contents;
            // Native polymer chain in frame 0 + MD fluctuations across B frames
            for (uint32_t i = 0u; i < N; i++) {
                double th = 0.25 * (double)i;
                coords[i * 4u + 0u] = (float)(10.0 * cos(th) + 3.0 * sin(0.07 * i));
                coords[i * 4u + 1u] = (float)(10.0 * sin(th) + 3.0 * cos(0.05 * i));
                coords[i * 4u + 2u] = (float)(0.25 * (double)i);
                coords[i * 4u + 3u] = 0.0f;
            }
            for (uint32_t i = 0u; i < N; i++) {
                nmask[(size_t)i * N + i] = 0.0f;
                for (uint32_t j = i + 1u; j < N; j++) {
                    float dx = coords[i * 4u + 0u] - coords[j * 4u + 0u];
                    float dy = coords[i * 4u + 1u] - coords[j * 4u + 1u];
                    float dz = coords[i * 4u + 2u] - coords[j * 4u + 2u];
                    float d = sqrtf(dx * dx + dy * dy + dz * dz);
                    float m = (j > i + 2u && d < 9.5f) ? 1.0f : 0.0f;
                    nmask[(size_t)i * N + j] = m;
                    nmask[(size_t)j * N + i] = m;
                }
            }
            for (uint32_t b = 1u; b < B; b++) {
                float *cb = coords + (size_t)b * N * 4u;
                for (uint32_t i = 0u; i < N; i++) {
                    cb[i * 4u + 0u] = coords[i * 4u + 0u] + (float)(2.0 * (mvs_u01(&rng) - 0.5));
                    cb[i * 4u + 1u] = coords[i * 4u + 1u] + (float)(2.0 * (mvs_u01(&rng) - 0.5));
                    cb[i * 4u + 2u] = coords[i * 4u + 2u] + (float)(2.0 * (mvs_u01(&rng) - 0.5));
                    cb[i * 4u + 3u] = 0.0f;
                }
            }
            memcpy(st->b_in0.contents, st->in0.contents, (size_t)B * N * 16u);
            memcpy(st->b_in1.contents, st->in1.contents, (size_t)N * N * 4u);
            // Reference Q(b), RDF counts/g(r) computed via CPU without duplicating 2 GiB cm_out
            if (bm_cpu_mol_contact_map_f32(coords, nmask, NULL, NULL, ref1,
                                           ref_u0, ref3, &st->contact_p, NULL) != BM_OK) {
                free(ref1); free(ref_u0); free(ref3);
                snprintf(message, message_size, "Contact reference failed");
                mvs_state_free(st);
                return BM_ERR_RANGE;
            }
            // Also compute exact frame 0 contact map for matrix verification
            ref0 = (float *)malloc((size_t)N * N * sizeof(float));
            if (ref0 == NULL) {
                free(ref1); free(ref_u0); free(ref3);
                snprintf(message, message_size, "OOM for contact frame0 ref");
                mvs_state_free(st);
                return BM_ERR_MEMORY;
            }
            bm_mol_contact_params p0 = st->contact_p;
            p0.batch = 1u; p0.n_bins = 0u;
            bm_cpu_mol_contact_map_f32(coords, nmask, NULL, ref0, NULL, NULL, NULL, &p0, NULL);
            mvs_build_contact_mps(st);
        }

        // -------------------------------------------------------------------
        // Independent Verifier Block (corrupts first output when requested)
        // -------------------------------------------------------------------
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == MVS_HETERO_SASA) {
                    const uint32_t N = st->sasa_p.n;
                    float *ar = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    uint32_t *ex = (uint32_t *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) ar[0] = NAN;
                    int p0 = 0; double r0 = 0.0;
                    mvs_check_f32_arr(ar, ref0, N, 1e-4, &p0, &r0);
                    uint32_t diff_cnt = 0u;
                    for (uint32_t i = 0u; i < N; i++) {
                        uint32_t d = ex[i] > ref_u0[i] ? ex[i] - ref_u0[i] : ref_u0[i] - ex[i];
                        if (d > 1u) diff_cnt += 1000u;
                        else diff_cnt += d;
                    }
                    int ok = p0 && (diff_cnt <= N / 500u + 4u);
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "area rel=%.2e exp_diff=%u", r0, diff_cnt);
                } else if (kind == MVS_HETERO_GBSA) {
                    const uint32_t N = st->gbsa_p.n;
                    float *R = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *F = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    if (do_corrupt) R[0] = NAN;
                    int p0 = 0, p1 = 0; double r0 = 0.0, r1 = 0.0;
                    mvs_check_f32_arr(R, ref0, N, 5e-4, &p0, &r0);
                    mvs_check_f32_arr(F, ref1, (size_t)N * 4u, 2e-3, &p1, &r1);
                    *pass_out = p0 && p1;
                    snprintf(chk, chk_sz, "R rel=%.2e F rel=%.2e", r0, r1);
                } else if (kind == MVS_GPU_PB) {
                    const bm_mol_pb_params *p = &st->pb_p;
                    const float *eps = (const float *)(is_ours ? st->in0.contents : st->b_in0.contents);
                    const float *k2 = (const float *)(is_ours ? st->in1.contents : st->b_in1.contents);
                    const float *rho = (const float *)(is_ours ? st->in2.contents : st->b_in2.contents);
                    float *phi = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    if (do_corrupt) phi[0] = NAN;
                    int fin = 0;
                    double rel = mvs_pb_discrete_rel_resid(
                        eps, k2, rho, phi, p->nx, p->ny, p->nz, p->h,
                        p->eq_type == BM_MOL_PB_NONLINEAR, &fin);
                    *pass_out = fin && rel < 1e-4;
                    snprintf(chk, chk_sz, "NPBE res=%.2e fin=%d", rel, fin);
                } else if (kind == MVS_GPU_DOCK) {
                    const uint32_t B = st->dock_p.n_orientations, K = st->dock_p.top_k;
                    bm_mol_dock_pose *po = (bm_mol_dock_pose *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    if (do_corrupt) po[0].score = NAN;
                    int ok = 1;
                    double max_rel = 0.0;
                    uint32_t top1_ok = 0u;
                    for (uint32_t b = 0u; b < B; b++) {
                        for (uint32_t k = 0u; k < K; k++) {
                            bm_mol_dock_pose g_p = po[(size_t)b * K + k];
                            bm_mol_dock_pose r_p = ref_poses[(size_t)b * K + k];
                            if (!isfinite(g_p.score)) { ok = 0; break; }
                            double denom = fabs((double)r_p.score) > 1e-5 ? fabs((double)r_p.score) : 1.0;
                            double rel = fabs((double)g_p.score - (double)r_p.score) / denom;
                            if (rel > max_rel) max_rel = rel;
                            if (rel > 5e-4) ok = 0;
                            if (k == 0u && g_p.tx == r_p.tx && g_p.ty == r_p.ty && g_p.tz == r_p.tz)
                                top1_ok++;
                        }
                    }
                    if (top1_ok != B) ok = 0;
                    *pass_out = ok;
                    snprintf(chk, chk_sz, "top1=%u/%u score_rel=%.2e", top1_ok, B, max_rel);
                } else if (kind == MVS_HETERO_KABSCH) {
                    const uint32_t B = st->kabsch_p.batch;
                    float *Ro = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *to = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *rm = (float *)(is_ours ? st->out2.contents : st->b_out2.contents);
                    if (do_corrupt) rm[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, det_ok = 1;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    mvs_check_f32_arr(Ro, ref0, (size_t)B * 9u, 5e-4, &p0, &r0);
                    mvs_check_f32_arr(to, ref1, (size_t)B * 4u, 5e-4, &p1, &r1);
                    mvs_check_f32_arr(rm, ref2, B, 5e-4, &p2, &r2);
                    for (uint32_t b = 0u; b < B; b++) {
                        const float *R = Ro + (size_t)b * 9u;
                        double det = (double)R[0] * ((double)R[4] * R[8] - (double)R[5] * R[7]) -
                                     (double)R[1] * ((double)R[3] * R[8] - (double)R[5] * R[6]) +
                                     (double)R[2] * ((double)R[3] * R[7] - (double)R[4] * R[6]);
                        if (!isfinite(det) || fabs(det - 1.0) > 1e-3) { det_ok = 0; break; }
                    }
                    *pass_out = p0 && p1 && p2 && det_ok;
                    snprintf(chk, chk_sz, "R=%.2e t=%.2e rmsd=%.2e det=%d", r0, r1, r2, det_ok);
                } else {
                    const uint32_t B = st->contact_p.batch, N = st->contact_p.n_atoms, nb = st->contact_p.n_bins;
                    float *cm = (float *)(is_ours ? st->out0.contents : st->b_out0.contents);
                    float *qb = (float *)(is_ours ? st->out1.contents : st->b_out1.contents);
                    float *gr = (float *)(is_ours ? st->out3.contents : st->b_out3.contents);
                    if (do_corrupt) cm[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, fin_all = 1;
                    double r0 = 0.0, r1 = 0.0, r2 = 0.0;
                    mvs_check_f32_arr(cm, ref0, (size_t)N * N, 5e-4, &p0, &r0);
                    mvs_check_f32_arr(qb, ref1, B, 5e-4, &p1, &r1);
                    mvs_check_f32_arr(gr, ref3, nb, 2e-3, &p2, &r2);
                    // Spot check last frame finiteness too
                    const float *last = cm + (size_t)(B - 1u) * N * N;
                    for (uint32_t i = 0u; i < N; i++) {
                        if (!isfinite(last[(size_t)i * N + i]) ||
                            !isfinite(last[(size_t)i * N + (N - 1u - i)])) {
                            fin_all = 0; break;
                        }
                    }
                    *pass_out = p0 && p1 && p2 && fin_all;
                    snprintf(chk, chk_sz, "C0=%.2e Q=%.2e gr=%.2e", r0, r1, r2);
                }
            };

        ms = mvs_run_ours(st);
        if (ms != BM_OK) {
            free(ref0); free(ref1); free(ref2); free(ref3);
            free(ref_u0); free(ref_poses);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            mvs_state_free(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify & trial every baseline candidate
        mvs_cand cands[MVS_MAX_CANDS];
        int ncands = 0;
        if (kind == MVS_HETERO_SASA) {
            cands[ncands++] = MC_GCD_10C;
            if (st->sasa_p.n <= 4096u) cands[ncands++] = MC_GCD_1T;
        } else if (kind == MVS_HETERO_GBSA) {
            cands[ncands++] = MC_VFORCE_10C;
            cands[ncands++] = MC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = MC_MPSG_L1;
                cands[ncands++] = MC_MPSG_L0;
                cands[ncands++] = MC_MPSG_EX_L1;
                cands[ncands++] = MC_MPSG_EX_L0;
            }
        } else if (kind == MVS_GPU_PB) {
            cands[ncands++] = MC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = MC_MPSG_L1;
                cands[ncands++] = MC_MPSG_L0;
                cands[ncands++] = MC_MPSG_EX_L1;
                cands[ncands++] = MC_MPSG_EX_L0;
            }
        } else if (kind == MVS_GPU_DOCK) {
            cands[ncands++] = MC_VDSP_10C;
            if (st->has_mps) {
                cands[ncands++] = MC_MPSG_L1;
                cands[ncands++] = MC_MPSG_L0;
                cands[ncands++] = MC_MPSG_EX_L1;
                cands[ncands++] = MC_MPSG_EX_L0;
            }
        } else if (kind == MVS_HETERO_KABSCH) {
            cands[ncands++] = MC_LAPACK_10C;
            cands[ncands++] = MC_GCD_10C;
        } else {
            cands[ncands++] = MC_VFORCE_10C;
            cands[ncands++] = MC_GCD_10C;
            if (st->has_mps) {
                cands[ncands++] = MC_MPSG_L1;
                cands[ncands++] = MC_MPSG_L0;
                cands[ncands++] = MC_MPSG_EX_L1;
                cands[ncands++] = MC_MPSG_EX_L0;
            }
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            mvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = mvs_run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) verify_side(0, &c_pass, c_chk, sizeof c_chk);
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 || (bm_cpu_now_ns() - w0 < MVS_TRIAL_WARM_NS && wr < 3)) {
                        if (mvs_run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[MVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < MVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (mvs_run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, MVS_TRIAL_SAMPLES, sizeof(double), mvs_cmp_double);
                        med_ns = samples[MVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = mvs_cand_name(c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem_sz = sizeof pair->trials - tpos;
                int nwr = snprintf(pair->trials + tpos, rem_sz, "%s%s=%.4g",
                                   tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) {
                    tpos = ((size_t)nwr < rem_sz)
                               ? (tpos + (size_t)nwr)
                               : (sizeof pair->trials - 1u);
                }
            }
            double sh = isfinite(med_ns) ? mvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh; best_idx = ci; best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            if (c == MC_MPSG_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.1) {
                break;
            }
        }

        free(ref0); free(ref1); free(ref2); free(ref3);
        free(ref_u0); free(ref_poses);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            mvs_state_free(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 mvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal single-pass bytes and arithmetic FLOPs
        if (kind == MVS_HETERO_SASA) {
            double n = (double)st->sasa_p.n, m = (double)st->sasa_p.n_sphere_pts;
            pair->bytes = n * 28.0 + m * 16.0;
            pair->flops = n * m * 80.0;
        } else if (kind == MVS_HETERO_GBSA) {
            double n = (double)st->gbsa_p.n;
            pair->bytes = n * 44.0;
            pair->flops = n * n * 140.0;
        } else if (kind == MVS_GPU_PB) {
            double v = (double)st->pb_p.nx * st->pb_p.ny * st->pb_p.nz;
            pair->bytes = v * 20.0;
            pair->flops = v * (double)st->pb_p.n_vcycles * 180.0;
        } else if (kind == MVS_GPU_DOCK) {
            double v = (double)st->dock_p.nx * st->dock_p.ny * st->dock_p.nz;
            double b = (double)st->dock_p.n_orientations;
            double lv = log2(v);
            pair->bytes = v * 8.0 + b * (double)st->dock_p.n_lig_atoms * 24.0;
            pair->flops = (2.0 * b + 1.0) * 5.0 * v * lv;
        } else if (kind == MVS_HETERO_KABSCH) {
            double b = (double)st->kabsch_p.batch, n = (double)st->kabsch_p.n_atoms;
            pair->bytes = b * n * 16.0 + n * 20.0 + b * 56.0;
            pair->flops = b * (n * 38.0 + 400.0);
        } else {
            double b = (double)st->contact_p.batch, n = (double)st->contact_p.n_atoms;
            pair->bytes = b * (n * 16.0 + n * n * 4.0) + n * n * 4.0;
            pair->flops = b * n * n * 16.0;
        }

        pair->calls = 1u;
        pair->state = st;
        pair->sample = mvs_sample;
        pair->release = mvs_state_free;
        return BM_OK;
    }
}
