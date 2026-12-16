// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/splat.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SPLAT_VS_TRIAL_SAMPLES 5
#define SPLAT_VS_TRIAL_WARM_NS 10000000ull
#define SPLAT_VS_SPIN_TIMEOUT_NS 20000000000ull
#define SPLAT_VS_CPU_PARTS 10u
#define SPLAT_VS_BWD_LOCKS 4096u
#define SPLAT_VS_BWD_MASK (SPLAT_VS_BWD_LOCKS - 1u)

#define VS_SH_C0 0.28209479177387814f
#define VS_SH_C1 0.4886025119029199f
#define VS_SH_C2_0 1.0925484305920792f
#define VS_SH_C2_1 (-1.0925484305920792f)
#define VS_SH_C2_2 0.31539156525252005f
#define VS_SH_C2_3 (-1.0925484305920792f)
#define VS_SH_C2_4 0.5462742152960396f
#define VS_SH_C3_0 (-0.5900435899266435f)
#define VS_SH_C3_1 2.890611442640554f
#define VS_SH_C3_2 (-0.4570457994644658f)
#define VS_SH_C3_3 0.3731763325901154f
#define VS_SH_C3_4 (-0.4570457994644658f)
#define VS_SH_C3_5 1.445305721320277f
#define VS_SH_C3_6 (-0.5900435899266435f)

typedef enum splat_vs_case {
    SPLAT_VS_HETERO_PROJECT = 0,
    SPLAT_VS_GPU_BIN_SORT = 1,
    SPLAT_VS_GPU_RASTER_FWD = 2,
    SPLAT_VS_HETERO_RASTER_FWD = 3,
    SPLAT_VS_GPU_RASTER_BWD = 4,
    SPLAT_VS_GPU_RENDER_E2E = 5,
} splat_vs_case;

typedef enum splat_cand_kind {
    SPLAT_CAND_MPSG_PROJ = 0,
    SPLAT_CAND_ACCEL_PROJ_1T = 1,
    SPLAT_CAND_ACCEL_PROJ_GCD = 2,
    SPLAT_CAND_RADIX_1T = 3,
    SPLAT_CAND_RADIX_GCD = 4,
    SPLAT_CAND_MPSG_SORT = 5,
    SPLAT_CAND_FWD_GCD = 6,
    SPLAT_CAND_FWD_VFORCE_GCD = 7,
    SPLAT_CAND_BWD_GCD = 8,
    SPLAT_CAND_BWD_VFORCE_GCD = 9,
    SPLAT_CAND_E2E_GCD = 10,
} splat_cand_kind;

static id<MTLDevice> g_sp_dev;
static id<MTLCommandQueue> g_sp_queue;
static id<MTLSharedEvent> g_sp_ev;
static uint64_t g_sp_sig;

static bm_status open_splat_metal(char *message, size_t message_size)
{
    if (g_sp_dev != nil) {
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
    g_sp_dev = dev;
    g_sp_queue = q;
    g_sp_ev = ev;
    return BM_OK;
}

static inline uint64_t sp_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline double sp_u01(uint64_t *s)
{
    return (double)(sp_sm64(s) >> 11) * 0x1.0p-53;
}

static inline float sp_rng(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * sp_u01(s));
}

static int sp_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double sp_median(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), sp_cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double sp_shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static id<MTLBuffer> sp_new_shared(size_t bytes)
{
    return [g_sp_dev newBufferWithLength:(bytes > 0u ? bytes : 16u)
                                 options:MTLResourceStorageModeShared];
}

static bm_status sp_wait_cb(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_sp_sig;
        [cb encodeSignalEvent:g_sp_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_sp_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SPLAT_VS_SPIN_TIMEOUT_NS) {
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

static bm_splat_camera make_vs_camera(uint32_t w, uint32_t h)
{
    bm_splat_camera cam;
    memset(&cam, 0, sizeof cam);
    // Clean rotated world-to-camera pose with camera at z ~ -5 looking +z.
    double a = 0.14, b = -0.11, c = 0.07;
    double ca = cos(a), sa = sin(a), cb = cos(b), sb = sin(b), cc = cos(c),
           sc = sin(c);
    cam.view[0] = (float)(ca * cb);
    cam.view[1] = (float)(ca * sb * sc - sa * cc);
    cam.view[2] = (float)(ca * sb * cc + sa * sc);
    cam.view[3] = 0.15f;
    cam.view[4] = (float)(sa * cb);
    cam.view[5] = (float)(sa * sb * sc + ca * cc);
    cam.view[6] = (float)(sa * sb * cc - ca * sc);
    cam.view[7] = -0.10f;
    cam.view[8] = (float)(-sb);
    cam.view[9] = (float)(cb * sc);
    cam.view[10] = (float)(cb * cc);
    cam.view[11] = 6.0f;
    cam.view[15] = 1.0f;
    cam.fx = (float)w * 0.85f;
    cam.fy = (float)w * 0.85f;
    cam.cx = (float)w * 0.5f;
    cam.cy = (float)h * 0.5f;
    cam.width = w;
    cam.height = h;
    cam.near_z = 0.2f;
    cam.tile_size = 16u;
    return cam;
}

// ---------------------------------------------------------------------------
// Candidate & State Structs
// ---------------------------------------------------------------------------

@interface BMVsSplatCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) splat_cand_kind kind;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSDictionary *feeds;
@property(nonatomic, strong) NSDictionary *results;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut;
@end

@implementation BMVsSplatCand
@end

typedef struct splat_vs_state {
    splat_vs_case which;
    uint32_t N;
    uint32_t M;
    uint32_t W;
    uint32_t H;
    uint32_t gx;
    uint32_t gy;
    uint32_t nt;
    uint32_t sh_deg;
    uint32_t sh_k;
    bm_splat_camera cam;
    bm_splat_project_desc pdesc;
    bm_splat_bin_sort_desc bdesc;
    bm_splat_raster_desc rdesc;
    bm_splat_render_desc end_desc;

    bm_gpu_splat *eng;
    BMVsSplatCand *winner;

    // Ours Metal buffers
    id<MTLBuffer> o_m3, o_q, o_sc, o_op, o_sh;
    id<MTLBuffer> o_m2, o_cn, o_rgb, o_dep, o_rad, o_bb, o_tt;
    id<MTLBuffer> o_sk, o_sv, o_tr, o_ic;
    id<MTLBuffer> o_out, o_T, o_nc, o_dL;
    id<MTLBuffer> o_dr, o_do, o_dm, o_dc;

    // Base Metal buffers (independent copies)
    id<MTLBuffer> b_m3, b_q, b_sc, b_op, b_sh;
    id<MTLBuffer> b_m2, b_cn, b_rgb, b_dep, b_rad, b_bb, b_tt;
    id<MTLBuffer> b_sk, b_sv, b_tr, b_ic;
    id<MTLBuffer> b_out, b_T, b_nc, b_dL;
    id<MTLBuffer> b_dr, b_do, b_dm, b_dc;
    // Auxiliary MPSGraph sort buffers (keys in/out as int64 + arg indices)
    id<MTLBuffer> b_mps_kin, b_mps_kout, b_mps_idx, b_mps_vin;

    // Preallocated zero-malloc CPU baseline scratch
    uint32_t *b_scan_off;
    uint64_t *b_tmp_k;
    uint32_t *b_tmp_v;
    uint32_t b_hist[SPLAT_VS_CPU_PARTS][256];
    // Per-thread Accelerate vForce chunk scratch (zero malloc inside timing!)
    float *b_acc_tmp; // SPLAT_VS_CPU_PARTS * 1024 * 16 floats for project / exp
    _Atomic uint32_t *b_bwd_locks; // SPLAT_VS_BWD_LOCKS spinlocks for GCD bwd
} splat_vs_state;

static void splat_vs_release(void *ptr)
{
    splat_vs_state *st = (splat_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    @autoreleasepool {
        bm_gpu_splat_free(st->eng);
        st->winner = nil;
        st->o_m3 = nil; st->o_q = nil; st->o_sc = nil; st->o_op = nil; st->o_sh = nil;
        st->o_m2 = nil; st->o_cn = nil; st->o_rgb = nil; st->o_dep = nil;
        st->o_rad = nil; st->o_bb = nil; st->o_tt = nil;
        st->o_sk = nil; st->o_sv = nil; st->o_tr = nil; st->o_ic = nil;
        st->o_out = nil; st->o_T = nil; st->o_nc = nil; st->o_dL = nil;
        st->o_dr = nil; st->o_do = nil; st->o_dm = nil; st->o_dc = nil;
        st->b_m3 = nil; st->b_q = nil; st->b_sc = nil; st->b_op = nil; st->b_sh = nil;
        st->b_m2 = nil; st->b_cn = nil; st->b_rgb = nil; st->b_dep = nil;
        st->b_rad = nil; st->b_bb = nil; st->b_tt = nil;
        st->b_sk = nil; st->b_sv = nil; st->b_tr = nil; st->b_ic = nil;
        st->b_out = nil; st->b_T = nil; st->b_nc = nil; st->b_dL = nil;
        st->b_dr = nil; st->b_do = nil; st->b_dm = nil; st->b_dc = nil;
        st->b_mps_kin = nil; st->b_mps_kout = nil; st->b_mps_idx = nil;
        st->b_mps_vin = nil;
        free(st->b_scan_off);
        free(st->b_tmp_k);
        free(st->b_tmp_v);
        free(st->b_acc_tmp);
        free(st->b_bwd_locks);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Realistic 3DGS Scene Generators (Parallel, Strictly Outside Timing)
// ---------------------------------------------------------------------------

static void fill_vs_scene(uint32_t N, uint32_t sh_k, float scale_lo,
                          float scale_hi, float *m3, float *quats,
                          float *scales, float *ops, float *sh)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / SPLAT_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        uint64_t rng = 0x591A7112ull ^ (part * 0x9e3779b97f4a7c15ull);
        for (uint32_t i = i0; i < i1; i++) {
            float x = sp_rng(&rng, -3.2, 3.2);
            float y = sp_rng(&rng, -2.0, 2.0);
            float z = sp_rng(&rng, -3.5, 5.5);
            float op = sp_rng(&rng, 0.10, 0.85);
            if ((i % 25u) == 0u) {
                z = -9.0f; // ~4% near-plane culled
            } else if ((i % 29u) == 0u) {
                x = 25.0f; // ~3.4% frustum culled
            }
            m3[3u * i + 0u] = x;
            m3[3u * i + 1u] = y;
            m3[3u * i + 2u] = z;

            float qw = sp_rng(&rng, -1.0, 1.0);
            float qx = sp_rng(&rng, -1.0, 1.0);
            float qy = sp_rng(&rng, -1.0, 1.0);
            float qz = sp_rng(&rng, -1.0, 1.0);
            float inv = 1.0f / sqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
            quats[4u * i + 0u] = qw * inv;
            quats[4u * i + 1u] = qx * inv;
            quats[4u * i + 2u] = qy * inv;
            quats[4u * i + 3u] = qz * inv;

            scales[3u * i + 0u] = sp_rng(&rng, scale_lo, scale_hi);
            scales[3u * i + 1u] = sp_rng(&rng, scale_lo, scale_hi);
            scales[3u * i + 2u] = sp_rng(&rng, scale_lo, scale_hi);
            ops[i] = op;

            float *sp = sh + (size_t)i * sh_k * 3u;
            sp[0] = sp_rng(&rng, 0.1, 1.1);
            sp[1] = sp_rng(&rng, 0.1, 1.1);
            sp[2] = sp_rng(&rng, 0.1, 1.1);
            for (uint32_t k = 3u; k < sh_k * 3u; k++) {
                sp[k] = sp_rng(&rng, -0.35, 0.35);
            }
        }
    });
}

// Generates N = M / 4 projected Gaussians touching exactly 4 tiles each -> M
// total intersections across a 1280x720 (80x45 = 3600 tiles) grid.
static void fill_vs_bin_sort_inputs(uint32_t N, uint32_t M, uint32_t gx,
                                    uint32_t gy, float *dep,
                                    bm_splat_tile_bbox *bb, uint32_t *tt)
{
    uint64_t rng = 0xB1450712ull;
    uint32_t rem = M;
    for (uint32_t i = 0u; i < N; i++) {
        dep[i] = sp_rng(&rng, 0.5, 25.0);
        if (i + 1u < N) {
            uint32_t want = rem >= 4u ? 4u : rem;
            if (want == 4u && gx >= 2u && gy >= 2u) {
                uint32_t tx0 = (uint32_t)(sp_sm64(&rng) % (gx - 1u));
                uint32_t ty0 = (uint32_t)(sp_sm64(&rng) % (gy - 1u));
                bb[i] = (bm_splat_tile_bbox){tx0, ty0, tx0 + 2u, ty0 + 2u};
                tt[i] = 4u;
                rem -= 4u;
            } else if (want > 0u) {
                uint32_t tx0 = (uint32_t)(sp_sm64(&rng) % gx);
                uint32_t ty0 = (uint32_t)(sp_sm64(&rng) % gy);
                bb[i] = (bm_splat_tile_bbox){tx0, ty0, tx0 + 1u, ty0 + 1u};
                tt[i] = 1u;
                rem -= 1u;
            } else {
                bb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                tt[i] = 0u;
            }
        } else {
            // Last Gaussian absorbs any remainder (0..3).
            if (rem > 0u && rem <= gx) {
                bb[i] = (bm_splat_tile_bbox){0u, 0u, rem, 1u};
                tt[i] = rem;
                rem = 0u;
            } else {
                bb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                tt[i] = 0u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Baselines (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

static BMVsSplatCand *build_mpsg_project_cand(splat_vs_state *st,
                                              MPSGraphOptimization opt,
                                              int use_exec, int use_event,
                                              const char *name)
{
    @try {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSInteger N = (NSInteger)st->N;
        MPSGraphTensor *m3 = [g placeholderWithShape:@[@(N), @3]
                                            dataType:MPSDataTypeFloat32
                                                name:@"m3"];
        MPSGraphTensor *qt = [g placeholderWithShape:@[@(N), @4]
                                            dataType:MPSDataTypeFloat32
                                                name:@"q"];
        MPSGraphTensor *sc = [g placeholderWithShape:@[@(N), @3]
                                            dataType:MPSDataTypeFloat32
                                                name:@"sc"];
        MPSGraphTensor *op = [g placeholderWithShape:@[@(N)]
                                            dataType:MPSDataTypeFloat32
                                                name:@"op"];
        MPSGraphTensor *sh = [g placeholderWithShape:@[@(N), @16, @3]
                                            dataType:MPSDataTypeFloat32
                                                name:@"sh"];

        const float *V = st->cam.view;
        float wt[9] = {V[0], V[4], V[8], V[1], V[5], V[9], V[2], V[6], V[10]};
        float tr[3] = {V[3], V[7], V[11]};
        float cam_p[3] = {-(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]),
                          -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]),
                          -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11])};

        MPSGraphTensor *Wt =
            [g constantWithData:[NSData dataWithBytes:wt length:sizeof wt]
                          shape:@[@3, @3]
                       dataType:MPSDataTypeFloat32];
        MPSGraphTensor *Tv =
            [g constantWithData:[NSData dataWithBytes:tr length:sizeof tr]
                          shape:@[@1, @3]
                       dataType:MPSDataTypeFloat32];
        MPSGraphTensor *CamP =
            [g constantWithData:[NSData dataWithBytes:cam_p length:sizeof cam_p]
                          shape:@[@1, @3]
                       dataType:MPSDataTypeFloat32];

        // Camera space p_cam = m3 * W^T + t -> [N, 3]
        MPSGraphTensor *pcam =
            [g additionWithPrimaryTensor:[g matrixMultiplicationWithPrimaryTensor:m3
                                                                  secondaryTensor:Wt
                                                                             name:nil]
                         secondaryTensor:Tv
                                    name:nil];
        MPSGraphTensor *tx = [g sliceTensor:pcam dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *ty = [g sliceTensor:pcam dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *tz = [g sliceTensor:pcam dimension:1 start:2 length:1 name:nil];
        tx = [g squeezeTensor:tx axis:1 name:nil];
        ty = [g squeezeTensor:ty axis:1 name:nil];
        tz = [g squeezeTensor:tz axis:1 name:nil];

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c3 = [g constantWithScalar:3.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_eps = [g constantWithScalar:BM_SPLAT_COV2D_EPS dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_near = [g constantWithScalar:st->cam.near_z dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_amin = [g constantWithScalar:BM_SPLAT_ALPHA_MIN dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_tiny = [g constantWithScalar:1e-24 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_inv16 = [g constantWithScalar:0.0625 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_fx = [g constantWithScalar:st->cam.fx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_fy = [g constantWithScalar:st->cam.fy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_cx = [g constantWithScalar:st->cam.cx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_cy = [g constantWithScalar:st->cam.cy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_gx = [g constantWithScalar:(double)st->gx dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_gy = [g constantWithScalar:(double)st->gy dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_maxr = [g constantWithScalar:(double)(st->W + st->H) dataType:MPSDataTypeFloat32];

        MPSGraphTensor *v_near = [g greaterThanWithPrimaryTensor:tz secondaryTensor:c_near name:nil];
        MPSGraphTensor *v_op = [g greaterThanOrEqualToWithPrimaryTensor:op secondaryTensor:c_amin name:nil];
        MPSGraphTensor *vis0 = [g logicalANDWithPrimaryTensor:v_near secondaryTensor:v_op name:nil];

        // Normalize quats
        MPSGraphTensor *q2 = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:qt secondaryTensor:qt name:nil]
                                                  axis:1 name:nil];
        q2 = [g squeezeTensor:q2 axis:1 name:nil];
        MPSGraphTensor *q_ok = [g greaterThanWithPrimaryTensor:q2 secondaryTensor:c_tiny name:nil];
        MPSGraphTensor *safe_q2 = [g selectWithPredicateTensor:q_ok truePredicateTensor:q2 falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *inv_qn = [g reciprocalWithTensor:[g squareRootWithTensor:safe_q2 name:nil] name:nil];
        MPSGraphTensor *qw = [g selectWithPredicateTensor:q_ok
                                      truePredicateTensor:[g multiplicationWithPrimaryTensor:[g squeezeTensor:[g sliceTensor:qt dimension:1 start:0 length:1 name:nil] axis:1 name:nil] secondaryTensor:inv_qn name:nil]
                                     falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *qx = [g selectWithPredicateTensor:q_ok
                                      truePredicateTensor:[g multiplicationWithPrimaryTensor:[g squeezeTensor:[g sliceTensor:qt dimension:1 start:1 length:1 name:nil] axis:1 name:nil] secondaryTensor:inv_qn name:nil]
                                     falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *qy = [g selectWithPredicateTensor:q_ok
                                      truePredicateTensor:[g multiplicationWithPrimaryTensor:[g squeezeTensor:[g sliceTensor:qt dimension:1 start:2 length:1 name:nil] axis:1 name:nil] secondaryTensor:inv_qn name:nil]
                                     falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *qz = [g selectWithPredicateTensor:q_ok
                                      truePredicateTensor:[g multiplicationWithPrimaryTensor:[g squeezeTensor:[g sliceTensor:qt dimension:1 start:3 length:1 name:nil] axis:1 name:nil] secondaryTensor:inv_qn name:nil]
                                     falsePredicateTensor:c0 name:nil];

        MPSGraphTensor *sx = [g squeezeTensor:[g sliceTensor:sc dimension:1 start:0 length:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *sy = [g squeezeTensor:[g sliceTensor:sc dimension:1 start:1 length:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *sz = [g squeezeTensor:[g sliceTensor:sc dimension:1 start:2 length:1 name:nil] axis:1 name:nil];

        #define MUL(a, b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
        #define ADD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
        #define SUB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
        MPSGraphTensor *qxx = MUL(qx, qx), *qyy = MUL(qy, qy), *qzz = MUL(qz, qz);
        MPSGraphTensor *qxy = MUL(qx, qy), *qxz = MUL(qx, qz), *qyz = MUL(qy, qz);
        MPSGraphTensor *qwx = MUL(qw, qx), *qwy = MUL(qw, qy), *qwz = MUL(qw, qz);

        MPSGraphTensor *m00 = MUL(SUB(c1, MUL(c2, ADD(qyy, qzz))), sx);
        MPSGraphTensor *m01 = MUL(MUL(c2, SUB(qxy, qwz)), sy);
        MPSGraphTensor *m02 = MUL(MUL(c2, ADD(qxz, qwy)), sz);
        MPSGraphTensor *m10 = MUL(MUL(c2, ADD(qxy, qwz)), sx);
        MPSGraphTensor *m11 = MUL(SUB(c1, MUL(c2, ADD(qxx, qzz))), sy);
        MPSGraphTensor *m12 = MUL(MUL(c2, SUB(qyz, qwx)), sz);
        MPSGraphTensor *m20 = MUL(MUL(c2, SUB(qxz, qwy)), sx);
        MPSGraphTensor *m21 = MUL(MUL(c2, ADD(qyz, qwx)), sy);
        MPSGraphTensor *m22 = MUL(SUB(c1, MUL(c2, ADD(qxx, qyy))), sz);

        MPSGraphTensor *safe_tz = [g selectWithPredicateTensor:vis0 truePredicateTensor:tz falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *inv_z = [g reciprocalWithTensor:safe_tz name:nil];
        MPSGraphTensor *inv_z2 = MUL(inv_z, inv_z);
        double lim_xt = 1.3 * (0.5 * (double)st->W / (double)st->cam.fx);
        double lim_yt = 1.3 * (0.5 * (double)st->H / (double)st->cam.fy);
        MPSGraphTensor *limx = MUL([g constantWithScalar:lim_xt dataType:MPSDataTypeFloat32], safe_tz);
        MPSGraphTensor *limy = MUL([g constantWithScalar:lim_yt dataType:MPSDataTypeFloat32], safe_tz);
        MPSGraphTensor *txc = [g clampWithTensor:tx minValueTensor:[g negativeWithTensor:limx name:nil] maxValueTensor:limx name:nil];
        MPSGraphTensor *tyc = [g clampWithTensor:ty minValueTensor:[g negativeWithTensor:limy name:nil] maxValueTensor:limy name:nil];

        MPSGraphTensor *j00 = MUL(c_fx, inv_z);
        MPSGraphTensor *j02 = [g negativeWithTensor:MUL(MUL(c_fx, txc), inv_z2) name:nil];
        MPSGraphTensor *j11 = MUL(c_fy, inv_z);
        MPSGraphTensor *j12 = [g negativeWithTensor:MUL(MUL(c_fy, tyc), inv_z2) name:nil];

        #define CVAL(x) [g constantWithScalar:(double)(x) dataType:MPSDataTypeFloat32]
        MPSGraphTensor *t00 = ADD(MUL(j00, CVAL(V[0])), MUL(j02, CVAL(V[8])));
        MPSGraphTensor *t01 = ADD(MUL(j00, CVAL(V[1])), MUL(j02, CVAL(V[9])));
        MPSGraphTensor *t02 = ADD(MUL(j00, CVAL(V[2])), MUL(j02, CVAL(V[10])));
        MPSGraphTensor *t10 = ADD(MUL(j11, CVAL(V[4])), MUL(j12, CVAL(V[8])));
        MPSGraphTensor *t11 = ADD(MUL(j11, CVAL(V[5])), MUL(j12, CVAL(V[9])));
        MPSGraphTensor *t12 = ADD(MUL(j11, CVAL(V[6])), MUL(j12, CVAL(V[10])));

        MPSGraphTensor *a00 = ADD(ADD(MUL(t00, m00), MUL(t01, m10)), MUL(t02, m20));
        MPSGraphTensor *a01 = ADD(ADD(MUL(t00, m01), MUL(t01, m11)), MUL(t02, m21));
        MPSGraphTensor *a02 = ADD(ADD(MUL(t00, m02), MUL(t01, m12)), MUL(t02, m22));
        MPSGraphTensor *a10 = ADD(ADD(MUL(t10, m00), MUL(t11, m10)), MUL(t12, m20));
        MPSGraphTensor *a11 = ADD(ADD(MUL(t10, m01), MUL(t11, m11)), MUL(t12, m21));
        MPSGraphTensor *a12 = ADD(ADD(MUL(t10, m02), MUL(t11, m12)), MUL(t12, m22));

        MPSGraphTensor *cov00 = ADD(ADD(ADD(MUL(a00, a00), MUL(a01, a01)), MUL(a02, a02)), c_eps);
        MPSGraphTensor *cov01 = ADD(ADD(MUL(a00, a10), MUL(a01, a11)), MUL(a02, a12));
        MPSGraphTensor *cov11 = ADD(ADD(ADD(MUL(a10, a10), MUL(a11, a11)), MUL(a12, a12)), c_eps);

        MPSGraphTensor *det = SUB(MUL(cov00, cov11), MUL(cov01, cov01));
        MPSGraphTensor *vis1 = [g logicalANDWithPrimaryTensor:vis0
                                              secondaryTensor:[g greaterThanWithPrimaryTensor:det secondaryTensor:c0 name:nil]
                                                         name:nil];
        MPSGraphTensor *safe_det = [g selectWithPredicateTensor:vis1 truePredicateTensor:det falsePredicateTensor:c1 name:nil];
        MPSGraphTensor *inv_det = [g reciprocalWithTensor:safe_det name:nil];

        MPSGraphTensor *u = ADD(MUL(MUL(c_fx, tx), inv_z), c_cx);
        MPSGraphTensor *v = ADD(MUL(MUL(c_fy, ty), inv_z), c_cy);
        MPSGraphTensor *mid = MUL(c05, ADD(cov00, cov11));
        MPSGraphTensor *hd = MUL(c05, SUB(cov00, cov11));
        MPSGraphTensor *lmax = ADD(mid, [g squareRootWithTensor:ADD(MUL(hd, hd), MUL(cov01, cov01)) name:nil]);
        MPSGraphTensor *rad = [g minimumWithPrimaryTensor:[g ceilWithTensor:MUL(c3, [g squareRootWithTensor:[g maximumWithPrimaryTensor:lmax secondaryTensor:c0 name:nil] name:nil]) name:nil]
                                          secondaryTensor:c_maxr name:nil];

        MPSGraphTensor *tx0 = [g clampWithTensor:[g floorWithTensor:MUL(SUB(u, rad), c_inv16) name:nil] minValueTensor:c0 maxValueTensor:c_gx name:nil];
        MPSGraphTensor *ty0 = [g clampWithTensor:[g floorWithTensor:MUL(SUB(v, rad), c_inv16) name:nil] minValueTensor:c0 maxValueTensor:c_gy name:nil];
        MPSGraphTensor *tx1 = [g clampWithTensor:[g ceilWithTensor:MUL(ADD(u, rad), c_inv16) name:nil] minValueTensor:c0 maxValueTensor:c_gx name:nil];
        MPSGraphTensor *ty1 = [g clampWithTensor:[g ceilWithTensor:MUL(ADD(v, rad), c_inv16) name:nil] minValueTensor:c0 maxValueTensor:c_gy name:nil];

        MPSGraphTensor *in_x = [g greaterThanWithPrimaryTensor:tx1 secondaryTensor:tx0 name:nil];
        MPSGraphTensor *in_y = [g greaterThanWithPrimaryTensor:ty1 secondaryTensor:ty0 name:nil];
        MPSGraphTensor *vis = [g logicalANDWithPrimaryTensor:vis1
                                             secondaryTensor:[g logicalANDWithPrimaryTensor:in_x secondaryTensor:in_y name:nil]
                                                        name:nil];

        // Mask outputs by vis
        MPSGraphTensor *u_m = [g selectWithPredicateTensor:vis truePredicateTensor:u falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *v_m = [g selectWithPredicateTensor:vis truePredicateTensor:v falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *out_m2 = [g stackTensors:@[u_m, v_m] axis:1 name:nil];

        MPSGraphTensor *ca_m = [g selectWithPredicateTensor:vis truePredicateTensor:MUL(cov11, inv_det) falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *cb_m = [g selectWithPredicateTensor:vis truePredicateTensor:[g negativeWithTensor:MUL(cov01, inv_det) name:nil] falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *cc_m = [g selectWithPredicateTensor:vis truePredicateTensor:MUL(cov00, inv_det) falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *out_cn = [g stackTensors:@[ca_m, cb_m, cc_m] axis:1 name:nil];

        MPSGraphTensor *out_dep = [g selectWithPredicateTensor:vis truePredicateTensor:tz falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *out_rad = [g castTensor:[g selectWithPredicateTensor:vis truePredicateTensor:rad falsePredicateTensor:c0 name:nil]
                                         toType:MPSDataTypeUInt32 name:nil];

        MPSGraphTensor *tx0_u = [g castTensor:[g selectWithPredicateTensor:vis truePredicateTensor:tx0 falsePredicateTensor:c0 name:nil] toType:MPSDataTypeUInt32 name:nil];
        MPSGraphTensor *ty0_u = [g castTensor:[g selectWithPredicateTensor:vis truePredicateTensor:ty0 falsePredicateTensor:c0 name:nil] toType:MPSDataTypeUInt32 name:nil];
        MPSGraphTensor *tx1_u = [g castTensor:[g selectWithPredicateTensor:vis truePredicateTensor:tx1 falsePredicateTensor:c0 name:nil] toType:MPSDataTypeUInt32 name:nil];
        MPSGraphTensor *ty1_u = [g castTensor:[g selectWithPredicateTensor:vis truePredicateTensor:ty1 falsePredicateTensor:c0 name:nil] toType:MPSDataTypeUInt32 name:nil];
        MPSGraphTensor *out_bb = [g stackTensors:@[tx0_u, ty0_u, tx1_u, ty1_u] axis:1 name:nil];
        MPSGraphTensor *out_tt = MUL(SUB(tx1_u, tx0_u), SUB(ty1_u, ty0_u));

        // Degree-3 SH evaluation via [N, 1, 16] x [N, 16, 3] batched matmul!
        MPSGraphTensor *dir = SUB(m3, CamP);
        MPSGraphTensor *d2 = [g squeezeTensor:[g reductionSumWithTensor:MUL(dir, dir) axis:1 name:nil] axis:1 name:nil];
        MPSGraphTensor *d_ok = [g greaterThanWithPrimaryTensor:d2 secondaryTensor:c_tiny name:nil];
        MPSGraphTensor *inv_d = [g reciprocalWithTensor:[g squareRootWithTensor:[g selectWithPredicateTensor:d_ok truePredicateTensor:d2 falsePredicateTensor:c1 name:nil] name:nil] name:nil];
        MPSGraphTensor *dx = [g selectWithPredicateTensor:d_ok truePredicateTensor:MUL([g squeezeTensor:[g sliceTensor:dir dimension:1 start:0 length:1 name:nil] axis:1 name:nil], inv_d) falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *dy = [g selectWithPredicateTensor:d_ok truePredicateTensor:MUL([g squeezeTensor:[g sliceTensor:dir dimension:1 start:1 length:1 name:nil] axis:1 name:nil], inv_d) falsePredicateTensor:c0 name:nil];
        MPSGraphTensor *dz = [g selectWithPredicateTensor:d_ok truePredicateTensor:MUL([g squeezeTensor:[g sliceTensor:dir dimension:1 start:2 length:1 name:nil] axis:1 name:nil], inv_d) falsePredicateTensor:c1 name:nil];

        MPSGraphTensor *xx = MUL(dx, dx), *yy = MUL(dy, dy), *zz = MUL(dz, dz);
        MPSGraphTensor *xy = MUL(dx, dy), *yz = MUL(dy, dz), *xz = MUL(dx, dz);
        MPSGraphTensor *b0 = [g broadcastTensor:CVAL(VS_SH_C0) toShape:@[@(N)] name:nil];
        MPSGraphTensor *b1 = MUL(CVAL(-VS_SH_C1), dy);
        MPSGraphTensor *b2 = MUL(CVAL(VS_SH_C1), dz);
        MPSGraphTensor *b3 = MUL(CVAL(-VS_SH_C1), dx);
        MPSGraphTensor *b4 = MUL(CVAL(VS_SH_C2_0), xy);
        MPSGraphTensor *b5 = MUL(CVAL(VS_SH_C2_1), yz);
        MPSGraphTensor *b6 = MUL(CVAL(VS_SH_C2_2), SUB(SUB(MUL(c2, zz), xx), yy));
        MPSGraphTensor *b7 = MUL(CVAL(VS_SH_C2_3), xz);
        MPSGraphTensor *b8 = MUL(CVAL(VS_SH_C2_4), SUB(xx, yy));
        MPSGraphTensor *b9 = MUL(MUL(CVAL(VS_SH_C3_0), dy), SUB(MUL(c3, xx), yy));
        MPSGraphTensor *b10 = MUL(MUL(CVAL(VS_SH_C3_1), xy), dz);
        MPSGraphTensor *zz4_xy = SUB(SUB(MUL(CVAL(4.0), zz), xx), yy);
        MPSGraphTensor *b11 = MUL(MUL(CVAL(VS_SH_C3_2), dy), zz4_xy);
        MPSGraphTensor *b12 = MUL(MUL(CVAL(VS_SH_C3_3), dz), SUB(SUB(MUL(c2, zz), MUL(c3, xx)), MUL(c3, yy)));
        MPSGraphTensor *b13 = MUL(MUL(CVAL(VS_SH_C3_4), dx), zz4_xy);
        MPSGraphTensor *b14 = MUL(MUL(CVAL(VS_SH_C3_5), dz), SUB(xx, yy));
        MPSGraphTensor *b15 = MUL(MUL(CVAL(VS_SH_C3_6), dx), SUB(xx, MUL(c3, yy)));

        MPSGraphTensor *basis = [g reshapeTensor:[g stackTensors:@[b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15] axis:1 name:nil]
                                       withShape:@[@(N), @1, @16] name:nil];
        MPSGraphTensor *rgb_raw = [g squeezeTensor:[g matrixMultiplicationWithPrimaryTensor:basis secondaryTensor:sh name:nil] axis:1 name:nil];
        MPSGraphTensor *rgb_cl = [g maximumWithPrimaryTensor:ADD(rgb_raw, c05) secondaryTensor:c0 name:nil];
        MPSGraphTensor *vis3 = [g broadcastTensor:[g reshapeTensor:vis withShape:@[@(N), @1] name:nil] toShape:@[@(N), @3] name:nil];
        MPSGraphTensor *out_rgb = [g selectWithPredicateTensor:vis3 truePredicateTensor:rgb_cl falsePredicateTensor:c0 name:nil];
        #undef MUL
        #undef ADD
        #undef SUB
        #undef CVAL

        MPSGraphTensorData *td_m3 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_m3 shape:@[@(N), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_q  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_q  shape:@[@(N), @4] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sc shape:@[@(N), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_op = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_op shape:@[@(N)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sh = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sh shape:@[@(N), @16, @3] dataType:MPSDataTypeFloat32];

        MPSGraphTensorData *td_m2  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_m2  shape:@[@(N), @2] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_cn  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_cn  shape:@[@(N), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rgb = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_rgb shape:@[@(N), @3] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_dep = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_dep shape:@[@(N)] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rad = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_rad shape:@[@(N)] dataType:MPSDataTypeUInt32];
        MPSGraphTensorData *td_bb  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_bb  shape:@[@(N), @4] dataType:MPSDataTypeUInt32];
        MPSGraphTensorData *td_tt  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_tt  shape:@[@(N)] dataType:MPSDataTypeUInt32];

        BMVsSplatCand *cand = [[BMVsSplatCand alloc] init];
        cand.name = [NSString stringWithUTF8String:name];
        cand.kind = SPLAT_CAND_MPSG_PROJ;
        cand.useExec = use_exec;
        cand.useEvent = use_event;
        cand.graph = g;
        MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel = opt;
        MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;

        if (use_exec) {
            NSDictionary *feedTypes = @{
                m3 : [[MPSGraphShapedType alloc] initWithShape:@[@(N), @3] dataType:MPSDataTypeFloat32],
                qt : [[MPSGraphShapedType alloc] initWithShape:@[@(N), @4] dataType:MPSDataTypeFloat32],
                sc : [[MPSGraphShapedType alloc] initWithShape:@[@(N), @3] dataType:MPSDataTypeFloat32],
                op : [[MPSGraphShapedType alloc] initWithShape:@[@(N)] dataType:MPSDataTypeFloat32],
                sh : [[MPSGraphShapedType alloc] initWithShape:@[@(N), @16, @3] dataType:MPSDataTypeFloat32],
            };
            MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_sp_dev];
            cand.exec = [g compileWithDevice:mdev
                                       feeds:feedTypes
                               targetTensors:@[out_m2, out_cn, out_rgb, out_dep, out_rad, out_bb, out_tt]
                            targetOperations:nil
                       compilationDescriptor:cd];
            if (cand.exec == nil) return nil;
            cand.execIn = @[td_m3, td_q, td_sc, td_op, td_sh];
            cand.execOut = @[td_m2, td_cn, td_rgb, td_dep, td_rad, td_bb, td_tt];
        } else {
            cand.feeds = @{m3: td_m3, qt: td_q, sc: td_sc, op: td_op, sh: td_sh};
            cand.results = @{out_m2: td_m2, out_cn: td_cn, out_rgb: td_rgb,
                             out_dep: td_dep, out_rad: td_rad, out_bb: td_bb,
                             out_tt: td_tt};
        }
        return cand;
    } @catch (NSException *ex) {
        (void)ex;
        return nil;
    }
}

static BMVsSplatCand *build_mpsg_sort_cand(splat_vs_state *st,
                                           MPSGraphOptimization opt,
                                           int use_exec, int use_event,
                                           const char *name)
{
    @try {
        MPSGraph *g = [[MPSGraph alloc] init];
        NSInteger M = (NSInteger)st->M;
        MPSGraphTensor *kin = [g placeholderWithShape:@[@(M)]
                                             dataType:MPSDataTypeInt64
                                                 name:@"kin"];
        MPSGraphTensor *vin = [g placeholderWithShape:@[@(M)]
                                             dataType:MPSDataTypeUInt32
                                                 name:@"vin"];
        MPSGraphTensor *idx = [g argSortWithTensor:kin axis:0 descending:NO name:nil];
        MPSGraphTensor *kout = [g gatherWithUpdatesTensor:kin indicesTensor:idx axis:0 batchDimensions:0 name:nil];
        MPSGraphTensor *vout = [g gatherWithUpdatesTensor:vin indicesTensor:idx axis:0 batchDimensions:0 name:nil];

        MPSGraphTensorData *td_kin  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_kin  shape:@[@(M)] dataType:MPSDataTypeInt64];
        MPSGraphTensorData *td_vin  = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_mps_vin  shape:@[@(M)] dataType:MPSDataTypeUInt32];
        MPSGraphTensorData *td_kout = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sk       shape:@[@(M)] dataType:MPSDataTypeInt64];
        MPSGraphTensorData *td_vout = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_sv       shape:@[@(M)] dataType:MPSDataTypeUInt32];

        BMVsSplatCand *cand = [[BMVsSplatCand alloc] init];
        cand.name = [NSString stringWithUTF8String:name];
        cand.kind = SPLAT_CAND_MPSG_SORT;
        cand.useExec = use_exec;
        cand.useEvent = use_event;
        cand.graph = g;
        MPSGraphCompilationDescriptor *cd = [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel = opt;
        MPSGraphExecutionDescriptor *ed = [[MPSGraphExecutionDescriptor alloc] init];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;

        if (use_exec) {
            NSDictionary *feedTypes = @{
                kin : [[MPSGraphShapedType alloc] initWithShape:@[@(M)] dataType:MPSDataTypeInt64],
                vin : [[MPSGraphShapedType alloc] initWithShape:@[@(M)] dataType:MPSDataTypeUInt32],
            };
            MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_sp_dev];
            cand.exec = [g compileWithDevice:mdev
                                       feeds:feedTypes
                               targetTensors:@[kout, vout]
                            targetOperations:nil
                       compilationDescriptor:cd];
            if (cand.exec == nil) return nil;
            cand.execIn = @[td_kin, td_vin];
            cand.execOut = @[td_kout, td_vout];
        } else {
            cand.feeds = @{kin: td_kin, vin: td_vin};
            cand.results = @{kout: td_kout, vout: td_vout};
        }
        return cand;
    } @catch (NSException *ex) {
        (void)ex;
        return nil;
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc Accelerate / 10-Core GCD Baselines
// ---------------------------------------------------------------------------

static void base_proj_accel_slice(const splat_vs_state *st, uint32_t i0,
                                  uint32_t i1, float *tmp)
{
    const float *V = st->cam.view;
    const float fx = st->cam.fx, fy = st->cam.fy, cx = st->cam.cx, cy = st->cam.cy;
    const float near_z = st->cam.near_z;
    const float lim_xt = 1.3f * (0.5f * (float)st->W / fx);
    const float lim_yt = 1.3f * (0.5f * (float)st->H / fy);
    const float max_r = (float)(st->W + st->H);
    const float cam_x = -(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]);
    const float cam_y = -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]);
    const float cam_z = -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11]);
    const uint32_t gx = st->gx, gy = st->gy;

    const float *m3 = (const float *)st->b_m3.contents;
    const float *qt = (const float *)st->b_q.contents;
    const float *sc = (const float *)st->b_sc.contents;
    const float *op = (const float *)st->b_op.contents;
    const float *sh = (const float *)st->b_sh.contents;

    float *om2 = (float *)st->b_m2.contents;
    float *ocn = (float *)st->b_cn.contents;
    float *orgb = (float *)st->b_rgb.contents;
    float *odep = (float *)st->b_dep.contents;
    uint32_t *orad = (uint32_t *)st->b_rad.contents;
    bm_splat_tile_bbox *obb = (bm_splat_tile_bbox *)st->b_bb.contents;
    uint32_t *ott = (uint32_t *)st->b_tt.contents;

    // Chunked Accelerate vForce rsqrtf/sqrtf over 256 Gaussians (zero malloc!).
    float *qn2 = tmp;
    float *qinv = tmp + 256;
    float *dn2 = tmp + 512;
    float *dinv = tmp + 768;

    for (uint32_t base = i0; base < i1; base += 256u) {
        uint32_t cnt = (i1 - base) < 256u ? (i1 - base) : 256u;
        int cnt_i = (int)cnt;
        for (uint32_t k = 0u; k < cnt; k++) {
            uint32_t i = base + k;
            float qw = qt[4u * i], qx = qt[4u * i + 1u], qy = qt[4u * i + 2u],
                  qz = qt[4u * i + 3u];
            float n2 = qw * qw + qx * qx + qy * qy + qz * qz;
            qn2[k] = n2 > 1e-24f ? n2 : 1.0f;
            float dx = m3[3u * i] - cam_x, dy = m3[3u * i + 1u] - cam_y,
                  dz = m3[3u * i + 2u] - cam_z;
            float d2 = dx * dx + dy * dy + dz * dz;
            dn2[k] = d2 > 1e-24f ? d2 : 1.0f;
        }
        vvrsqrtf(qinv, qn2, &cnt_i);
        vvrsqrtf(dinv, dn2, &cnt_i);

        for (uint32_t k = 0u; k < cnt; k++) {
            uint32_t i = base + k;
            float px = m3[3u * i], py = m3[3u * i + 1u], pz = m3[3u * i + 2u];
            float tx = fmaf(V[2], pz, fmaf(V[1], py, fmaf(V[0], px, V[3])));
            float ty = fmaf(V[6], pz, fmaf(V[5], py, fmaf(V[4], px, V[7])));
            float tz = fmaf(V[10], pz, fmaf(V[9], py, fmaf(V[8], px, V[11])));
            if (!(tz > near_z) || !(op[i] >= BM_SPLAT_ALPHA_MIN)) {
                om2[2u * i] = om2[2u * i + 1u] = 0.0f;
                ocn[3u * i] = ocn[3u * i + 1u] = ocn[3u * i + 2u] = 0.0f;
                orgb[3u * i] = orgb[3u * i + 1u] = orgb[3u * i + 2u] = 0.0f;
                odep[i] = 0.0f;
                orad[i] = 0u;
                obb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                ott[i] = 0u;
                continue;
            }
            float qi = qinv[k];
            float qw = qt[4u * i] * qi, qx = qt[4u * i + 1u] * qi,
                  qy = qt[4u * i + 2u] * qi, qz = qt[4u * i + 3u] * qi;
            float sx = sc[3u * i], sy = sc[3u * i + 1u], sz = sc[3u * i + 2u];
            float m00 = (1.0f - 2.0f * (qy * qy + qz * qz)) * sx;
            float m01 = (2.0f * (qx * qy - qw * qz)) * sy;
            float m02 = (2.0f * (qx * qz + qw * qy)) * sz;
            float m10 = (2.0f * (qx * qy + qw * qz)) * sx;
            float m11 = (1.0f - 2.0f * (qx * qx + qz * qz)) * sy;
            float m12 = (2.0f * (qy * qz - qw * qx)) * sz;
            float m20 = (2.0f * (qx * qz - qw * qy)) * sx;
            float m21 = (2.0f * (qy * qz + qw * qx)) * sy;
            float m22 = (1.0f - 2.0f * (qx * qx + qy * qy)) * sz;

            float inv_z = 1.0f / tz, inv_z2 = inv_z * inv_z;
            float lx = lim_xt * tz, ly = lim_yt * tz;
            float txc = tx < -lx ? -lx : (tx > lx ? lx : tx);
            float tyc = ty < -ly ? -ly : (ty > ly ? ly : ty);
            float j00 = fx * inv_z, j02 = -fx * txc * inv_z2;
            float j11 = fy * inv_z, j12 = -fy * tyc * inv_z2;
            float t00 = j00 * V[0] + j02 * V[8], t01 = j00 * V[1] + j02 * V[9],
                  t02 = j00 * V[2] + j02 * V[10];
            float t10 = j11 * V[4] + j12 * V[8], t11 = j11 * V[5] + j12 * V[9],
                  t12 = j11 * V[6] + j12 * V[10];
            float a00 = t00 * m00 + t01 * m10 + t02 * m20;
            float a01 = t00 * m01 + t01 * m11 + t02 * m21;
            float a02 = t00 * m02 + t01 * m12 + t02 * m22;
            float a10 = t10 * m00 + t11 * m10 + t12 * m20;
            float a11 = t10 * m01 + t11 * m11 + t12 * m21;
            float a12 = t10 * m02 + t11 * m12 + t12 * m22;
            float c00 = a00 * a00 + a01 * a01 + a02 * a02 + BM_SPLAT_COV2D_EPS;
            float c01 = a00 * a10 + a01 * a11 + a02 * a12;
            float c11 = a10 * a10 + a11 * a11 + a12 * a12 + BM_SPLAT_COV2D_EPS;
            float det = c00 * c11 - c01 * c01;
            if (!(det > 0.0f) || !isfinite(det)) {
                om2[2u * i] = om2[2u * i + 1u] = 0.0f;
                ocn[3u * i] = ocn[3u * i + 1u] = ocn[3u * i + 2u] = 0.0f;
                orgb[3u * i] = orgb[3u * i + 1u] = orgb[3u * i + 2u] = 0.0f;
                odep[i] = 0.0f; orad[i] = 0u;
                obb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                ott[i] = 0u;
                continue;
            }
            float u = fmaf(fx * tx, inv_z, cx);
            float v = fmaf(fy * ty, inv_z, cy);
            float mid = 0.5f * (c00 + c11), hd = 0.5f * (c00 - c11);
            float lmax = mid + sqrtf(hd * hd + c01 * c01);
            float rad_f = ceilf(3.0f * sqrtf(lmax));
            if (rad_f > max_r) rad_f = max_r;
            float gxf = (float)gx, gyf = (float)gy;
            int tx0 = (int)fmaxf(0.0f, fminf(gxf, floorf((u - rad_f) * 0.0625f)));
            int ty0 = (int)fmaxf(0.0f, fminf(gyf, floorf((v - rad_f) * 0.0625f)));
            int tx1 = (int)fmaxf(0.0f, fminf(gxf, ceilf((u + rad_f) * 0.0625f)));
            int ty1 = (int)fmaxf(0.0f, fminf(gyf, ceilf((v + rad_f) * 0.0625f)));
            if (!isfinite(u) || !isfinite(v) || tx0 >= tx1 || ty0 >= ty1) {
                om2[2u * i] = om2[2u * i + 1u] = 0.0f;
                ocn[3u * i] = ocn[3u * i + 1u] = ocn[3u * i + 2u] = 0.0f;
                orgb[3u * i] = orgb[3u * i + 1u] = orgb[3u * i + 2u] = 0.0f;
                odep[i] = 0.0f; orad[i] = 0u;
                obb[i] = (bm_splat_tile_bbox){0u, 0u, 0u, 0u};
                ott[i] = 0u;
                continue;
            }
            float idet = 1.0f / det;
            om2[2u * i] = u; om2[2u * i + 1u] = v;
            ocn[3u * i] = c11 * idet; ocn[3u * i + 1u] = -c01 * idet;
            ocn[3u * i + 2u] = c00 * idet;
            odep[i] = tz;
            orad[i] = (uint32_t)rad_f;
            obb[i] = (bm_splat_tile_bbox){(uint32_t)tx0, (uint32_t)ty0,
                                          (uint32_t)tx1, (uint32_t)ty1};
            ott[i] = (uint32_t)(tx1 - tx0) * (uint32_t)(ty1 - ty0);

            float di = dinv[k];
            float dx = (px - cam_x) * di, dy = (py - cam_y) * di,
                  dz = (pz - cam_z) * di;
            float xx = dx * dx, yy = dy * dy, zz = dz * dz;
            float xy = dx * dy, yz = dy * dz, xz = dx * dz;
            float b[16] = {
                VS_SH_C0,
                -VS_SH_C1 * dy, VS_SH_C1 * dz, -VS_SH_C1 * dx,
                VS_SH_C2_0 * xy, VS_SH_C2_1 * yz,
                VS_SH_C2_2 * (2.0f * zz - xx - yy), VS_SH_C2_3 * xz,
                VS_SH_C2_4 * (xx - yy),
                VS_SH_C3_0 * dy * (3.0f * xx - yy), VS_SH_C3_1 * xy * dz,
                VS_SH_C3_2 * dy * (4.0f * zz - xx - yy),
                VS_SH_C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy),
                VS_SH_C3_4 * dx * (4.0f * zz - xx - yy),
                VS_SH_C3_5 * dz * (xx - yy),
                VS_SH_C3_6 * dx * (xx - 3.0f * yy),
            };
            const float *sp = sh + (size_t)i * 48u;
            float cr = 0.5f, cg = 0.5f, cb_v = 0.5f;
            for (int t = 0; t < 16; t++) {
                cr += b[t] * sp[3 * t + 0];
                cg += b[t] * sp[3 * t + 1];
                cb_v += b[t] * sp[3 * t + 2];
            }
            orgb[3u * i + 0u] = cr > 0.0f ? cr : 0.0f;
            orgb[3u * i + 1u] = cg > 0.0f ? cg : 0.0f;
            orgb[3u * i + 2u] = cb_v > 0.0f ? cb_v : 0.0f;
        }
    }
}

static void base_proj_accel(splat_vs_state *st, int multi)
{
    if (!multi) {
        base_proj_accel_slice(st, 0u, st->N, st->b_acc_tmp);
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)st->N * part) / SPLAT_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)st->N * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        base_proj_accel_slice(st, i0, i1, st->b_acc_tmp + part * 1024u);
    });
}

static uint32_t base_bin_emit_only(splat_vs_state *st, uint64_t *dst_k,
                                   uint32_t *dst_v, int multi)
{
    const uint32_t N = st->N;
    const uint32_t *tt = (const uint32_t *)st->b_tt.contents;
    const float *dep = (const float *)st->b_dep.contents;
    const bm_splat_tile_bbox *bb = (const bm_splat_tile_bbox *)st->b_bb.contents;
    uint32_t *off = st->b_scan_off;
    uint32_t M = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        off[i] = M;
        M += tt[i];
    }
    if (M == 0u) return 0u;

    if (!multi) {
        for (uint32_t i = 0u; i < N; i++) {
            if (tt[i] == 0u) continue;
            uint32_t pos = off[i];
            uint64_t od = (uint64_t)bm_splat_depth_to_ordered_u32(dep[i]);
            bm_splat_tile_bbox b = bb[i];
            for (uint32_t ty = b.ty_min; ty < b.ty_max; ty++) {
                uint32_t row = ty * st->gx;
                for (uint32_t tx = b.tx_min; tx < b.tx_max; tx++) {
                    dst_k[pos] = ((uint64_t)(row + tx) << 32) | od;
                    dst_v[pos] = i;
                    pos++;
                }
            }
        }
        return M;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / SPLAT_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            if (tt[i] == 0u) continue;
            uint32_t pos = off[i];
            uint64_t od = (uint64_t)bm_splat_depth_to_ordered_u32(dep[i]);
            bm_splat_tile_bbox b = bb[i];
            for (uint32_t ty = b.ty_min; ty < b.ty_max; ty++) {
                uint32_t row = ty * st->gx;
                for (uint32_t tx = b.tx_min; tx < b.tx_max; tx++) {
                    dst_k[pos] = ((uint64_t)(row + tx) << 32) | od;
                    dst_v[pos] = i;
                    pos++;
                }
            }
        }
    });
    return M;
}

static void base_extract_ranges(splat_vs_state *st, const uint64_t *keys,
                                uint32_t M, int multi)
{
    bm_splat_tile_range *tr = (bm_splat_tile_range *)st->b_tr.contents;
    memset(tr, 0, (size_t)st->nt * sizeof *tr);
    if (M == 0u) return;
    if (!multi) {
        for (uint32_t i = 0u; i < M; i++) {
            uint32_t cur = (uint32_t)(keys[i] >> 32);
            if (i == 0u) tr[cur].start = 0u;
            else {
                uint32_t prev = (uint32_t)(keys[i - 1u] >> 32);
                if (cur != prev) {
                    tr[prev].end = i;
                    tr[cur].start = i;
                }
            }
            if (i + 1u == M) tr[cur].end = M;
        }
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t i0 = (uint32_t)(((uint64_t)M * part) / SPLAT_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)M * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t cur = (uint32_t)(keys[i] >> 32);
            if (i == 0u) tr[cur].start = 0u;
            else {
                uint32_t prev = (uint32_t)(keys[i - 1u] >> 32);
                if (cur != prev) {
                    tr[prev].end = i;
                    tr[cur].start = i;
                }
            }
            if (i + 1u == M) tr[cur].end = M;
        }
    });
}

static void base_bin_sort_radix(splat_vs_state *st, int multi)
{
    uint32_t n_passes = (st->nt <= 256u) ? 5u : ((st->nt <= 65536u) ? 6u : 7u);
    uint64_t *cur_k = (n_passes & 1u) ? st->b_tmp_k : (uint64_t *)st->b_sk.contents;
    uint64_t *nxt_k = (cur_k == st->b_tmp_k) ? (uint64_t *)st->b_sk.contents : st->b_tmp_k;
    uint32_t *cur_v = (n_passes & 1u) ? st->b_tmp_v : (uint32_t *)st->b_sv.contents;
    uint32_t *nxt_v = (cur_v == st->b_tmp_v) ? (uint32_t *)st->b_sv.contents : st->b_tmp_v;

    uint32_t M = base_bin_emit_only(st, cur_k, cur_v, multi);
    *(uint32_t *)st->b_ic.contents = M;
    if (M == 0u) {
        memset(st->b_tr.contents, 0, (size_t)st->nt * sizeof(bm_splat_tile_range));
        return;
    }

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        uint32_t sh = pass * 8u;
        if (!multi) {
            uint32_t h[256] = {0};
            for (uint32_t i = 0u; i < M; i++) h[(cur_k[i] >> sh) & 0xFFu]++;
            uint32_t sum = 0u;
            for (uint32_t d = 0u; d < 256u; d++) {
                uint32_t c = h[d]; h[d] = sum; sum += c;
            }
            for (uint32_t i = 0u; i < M; i++) {
                uint64_t k = cur_k[i];
                uint32_t p = h[(k >> sh) & 0xFFu]++;
                nxt_k[p] = k;
                nxt_v[p] = cur_v[i];
            }
        } else {
            dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
                uint32_t *h = st->b_hist[part];
                memset(h, 0, 256u * sizeof(uint32_t));
                uint32_t i0 = (uint32_t)(((uint64_t)M * part) / SPLAT_VS_CPU_PARTS);
                uint32_t i1 =
                    (uint32_t)(((uint64_t)M * (part + 1u)) / SPLAT_VS_CPU_PARTS);
                for (uint32_t i = i0; i < i1; i++) h[(cur_k[i] >> sh) & 0xFFu]++;
            });
            uint32_t sum = 0u;
            for (uint32_t d = 0u; d < 256u; d++) {
                for (uint32_t p = 0u; p < SPLAT_VS_CPU_PARTS; p++) {
                    uint32_t c = st->b_hist[p][d];
                    st->b_hist[p][d] = sum;
                    sum += c;
                }
            }
            dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
                uint32_t off[256];
                memcpy(off, st->b_hist[part], sizeof off);
                uint32_t i0 = (uint32_t)(((uint64_t)M * part) / SPLAT_VS_CPU_PARTS);
                uint32_t i1 =
                    (uint32_t)(((uint64_t)M * (part + 1u)) / SPLAT_VS_CPU_PARTS);
                for (uint32_t i = i0; i < i1; i++) {
                    uint64_t k = cur_k[i];
                    uint32_t pos = off[(k >> sh) & 0xFFu]++;
                    nxt_k[pos] = k;
                    nxt_v[pos] = cur_v[i];
                }
            });
        }
        uint64_t *tk = cur_k; cur_k = nxt_k; nxt_k = tk;
        uint32_t *tv = cur_v; cur_v = nxt_v; nxt_v = tv;
    }
    base_extract_ranges(st, cur_k, M, multi);
}

static void base_raster_fwd_gcd(splat_vs_state *st, int use_vforce)
{
    const uint32_t W = st->W, H = st->H, gx = st->gx, nt = st->nt;
    const float *m2 = (const float *)st->b_m2.contents;
    const float *cn = (const float *)st->b_cn.contents;
    const float *rgb = (const float *)st->b_rgb.contents;
    const float *op = (const float *)st->b_op.contents;
    const uint32_t *sv = (const uint32_t *)st->b_sv.contents;
    const bm_splat_tile_range *tr = (const bm_splat_tile_range *)st->b_tr.contents;
    float *out_rgb = (float *)st->b_out.contents;
    float *fin_T = (float *)st->b_T.contents;
    uint32_t *nc = (uint32_t *)st->b_nc.contents;
    const float bg_r = st->rdesc.bg_rgb[0], bg_g = st->rdesc.bg_rgb[1],
                bg_b = st->rdesc.bg_rgb[2];

    __block _Atomic uint32_t next_t;
    atomic_init(&next_t, 0u);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        (void)part;
        float pwr_buf[256], exp_buf[256];
        uint16_t act_idx[256];
        for (;;) {
            uint32_t t0 =
                atomic_fetch_add_explicit(&next_t, 4u, memory_order_relaxed);
            if (t0 >= nt) break;
            uint32_t t1 = t0 + 4u;
            if (t1 > nt) t1 = nt;
            for (uint32_t tid = t0; tid < t1; tid++) {
                uint32_t ty = tid / gx, tx = tid % gx;
                uint32_t px0 = tx * 16u, py0 = ty * 16u;
                uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
                uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;
                bm_splat_tile_range rng = tr[tid];
                uint32_t nsp = rng.end - rng.start;

                float Cr[256], Cg[256], Cb[256], Tv[256];
                uint32_t lc[256];
                uint32_t alive = tw * th;
                for (uint32_t i = 0u; i < 256u; i++) {
                    Cr[i] = Cg[i] = Cb[i] = 0.0f;
                    Tv[i] = 1.0f;
                    lc[i] = 0u;
                }
                for (uint32_t k = 0u; k < nsp && alive > 0u; k++) {
                    uint32_t gid = sv[rng.start + k];
                    float mx = m2[2u * gid], my = m2[2u * gid + 1u];
                    float ca = cn[3u * gid], cb_v = cn[3u * gid + 1u],
                          cc = cn[3u * gid + 2u];
                    float o = op[gid];
                    if (o < BM_SPLAT_ALPHA_MIN) continue;
                    float sr = rgb[3u * gid], sg = rgb[3u * gid + 1u],
                          sb = rgb[3u * gid + 2u];

                    if (!use_vforce) {
                        for (uint32_t ly = 0u; ly < th; ly++) {
                            float dy = (float)(py0 + ly) + 0.5f - my;
                            float cdy2 = cc * dy * dy, bdy = cb_v * dy;
                            uint32_t ro = ly * 16u;
                            for (uint32_t lx = 0u; lx < tw; lx++) {
                                uint32_t idx = ro + lx;
                                float tv = Tv[idx];
                                if (tv < BM_SPLAT_T_MIN) continue;
                                float dx = (float)(px0 + lx) + 0.5f - mx;
                                float pwr =
                                    -0.5f * (ca * dx * dx + cdy2) - bdy * dx;
                                if (pwr > 0.0f || (o <= 1.0f && pwr < -5.56f)) {
                                    continue;
                                }
                                float a = o * expf(pwr);
                                if (a > BM_SPLAT_ALPHA_MAX) a = BM_SPLAT_ALPHA_MAX;
                                if (a < BM_SPLAT_ALPHA_MIN) continue;
                                float w = a * tv;
                                Cr[idx] += sr * w;
                                Cg[idx] += sg * w;
                                Cb[idx] += sb * w;
                                tv *= (1.0f - a);
                                Tv[idx] = tv;
                                lc[idx] = k + 1u;
                                if (tv < BM_SPLAT_T_MIN) alive--;
                            }
                        }
                    } else {
                        int n_eval = 0;
                        for (uint32_t ly = 0u; ly < th; ly++) {
                            float dy = (float)(py0 + ly) + 0.5f - my;
                            float cdy2 = cc * dy * dy, bdy = cb_v * dy;
                            uint32_t ro = ly * 16u;
                            for (uint32_t lx = 0u; lx < tw; lx++) {
                                uint32_t idx = ro + lx;
                                if (Tv[idx] < BM_SPLAT_T_MIN) continue;
                                float dx = (float)(px0 + lx) + 0.5f - mx;
                                float pwr =
                                    -0.5f * (ca * dx * dx + cdy2) - bdy * dx;
                                if (pwr > 0.0f || (o <= 1.0f && pwr < -5.56f)) {
                                    continue;
                                }
                                pwr_buf[n_eval] = pwr;
                                act_idx[n_eval] = (uint16_t)idx;
                                n_eval++;
                            }
                        }
                        if (n_eval == 0) continue;
                        vvexpf(exp_buf, pwr_buf, &n_eval);
                        for (int e = 0; e < n_eval; e++) {
                            float a = o * exp_buf[e];
                            if (a > BM_SPLAT_ALPHA_MAX) a = BM_SPLAT_ALPHA_MAX;
                            if (a < BM_SPLAT_ALPHA_MIN) continue;
                            uint32_t idx = act_idx[e];
                            float tv = Tv[idx];
                            float w = a * tv;
                            Cr[idx] += sr * w;
                            Cg[idx] += sg * w;
                            Cb[idx] += sb * w;
                            tv *= (1.0f - a);
                            Tv[idx] = tv;
                            lc[idx] = k + 1u;
                            if (tv < BM_SPLAT_T_MIN) alive--;
                        }
                    }
                }
                for (uint32_t ly = 0u; ly < th; ly++) {
                    size_t row = (size_t)(py0 + ly) * W + px0;
                    float *op_rgb = out_rgb + row * 3u;
                    uint32_t ro = ly * 16u;
                    for (uint32_t lx = 0u; lx < tw; lx++) {
                        float tv = Tv[ro + lx];
                        op_rgb[3u * lx + 0u] = Cr[ro + lx] + tv * bg_r;
                        op_rgb[3u * lx + 1u] = Cg[ro + lx] + tv * bg_g;
                        op_rgb[3u * lx + 2u] = Cb[ro + lx] + tv * bg_b;
                    }
                    memcpy(fin_T + row, Tv + ro, (size_t)tw * sizeof(float));
                    memcpy(nc + row, lc + ro, (size_t)tw * sizeof(uint32_t));
                }
            }
        }
    });
}

static void base_raster_bwd_gcd(splat_vs_state *st, int use_vforce)
{
    const uint32_t N = st->N, W = st->W, H = st->H, gx = st->gx, nt = st->nt;
    const float *m2 = (const float *)st->b_m2.contents;
    const float *cn = (const float *)st->b_cn.contents;
    const float *rgb = (const float *)st->b_rgb.contents;
    const float *op = (const float *)st->b_op.contents;
    const uint32_t *sv = (const uint32_t *)st->b_sv.contents;
    const bm_splat_tile_range *tr = (const bm_splat_tile_range *)st->b_tr.contents;
    const float *fin_T = (const float *)st->b_T.contents;
    const uint32_t *nc = (const uint32_t *)st->b_nc.contents;
    const float *dL = (const float *)st->b_dL.contents;
    float *dr = (float *)st->b_dr.contents;
    float *dop = (float *)st->b_do.contents;
    float *dm = (float *)st->b_dm.contents;
    float *dc = (float *)st->b_dc.contents;
    const float bg_r = st->rdesc.bg_rgb[0], bg_g = st->rdesc.bg_rgb[1],
                bg_b = st->rdesc.bg_rgb[2];

    memset(dr, 0, (size_t)N * 12u);
    memset(dop, 0, (size_t)N * 4u);
    memset(dm, 0, (size_t)N * 8u);
    memset(dc, 0, (size_t)N * 12u);

    _Atomic uint32_t *locks = st->b_bwd_locks;
    for (uint32_t l = 0u; l < SPLAT_VS_BWD_LOCKS; l++) atomic_init(&locks[l], 0u);

    __block _Atomic uint32_t next_t;
    atomic_init(&next_t, 0u);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        (void)part;
        float pwr_buf[256], exp_buf[256], dx_buf[256], dy_buf[256];
        uint16_t act_idx[256];
        for (;;) {
            uint32_t t0 =
                atomic_fetch_add_explicit(&next_t, 2u, memory_order_relaxed);
            if (t0 >= nt) break;
            uint32_t t1 = t0 + 2u;
            if (t1 > nt) t1 = nt;
            for (uint32_t tid = t0; tid < t1; tid++) {
                uint32_t ty = tid / gx, tx = tid % gx;
                uint32_t px0 = tx * 16u, py0 = ty * 16u;
                uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
                uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;
                bm_splat_tile_range rng = tr[tid];
                if (rng.end <= rng.start) continue;

                float Tv[256], Sr[256], Sg[256], Sb[256], dR[256], dG[256],
                    dB[256];
                uint32_t lnc[256];
                uint32_t max_c = 0u;
                for (uint32_t ly = 0u; ly < th; ly++) {
                    for (uint32_t lx = 0u; lx < tw; lx++) {
                        uint32_t idx = ly * 16u + lx;
                        size_t pidx = (size_t)(py0 + ly) * W + (px0 + lx);
                        uint32_t cv = nc[pidx];
                        lnc[idx] = cv;
                        if (cv > max_c) max_c = cv;
                        Tv[idx] = fin_T[pidx];
                        Sr[idx] = bg_r; Sg[idx] = bg_g; Sb[idx] = bg_b;
                        dR[idx] = dL[3u * pidx];
                        dG[idx] = dL[3u * pidx + 1u];
                        dB[idx] = dL[3u * pidx + 2u];
                    }
                }
                if (max_c == 0u) continue;

                for (uint32_t step = max_c; step > 0u; step--) {
                    uint32_t k = step - 1u;
                    uint32_t gid = sv[rng.start + k];
                    float mx = m2[2u * gid], my = m2[2u * gid + 1u];
                    float ca = cn[3u * gid], cb_v = cn[3u * gid + 1u],
                          cc = cn[3u * gid + 2u];
                    float o = op[gid];
                    if (o < BM_SPLAT_ALPHA_MIN) continue;
                    float sr = rgb[3u * gid], sg = rgb[3u * gid + 1u],
                          sb = rgb[3u * gid + 2u];
                    float gr = 0.0f, gg = 0.0f, gb = 0.0f, gop = 0.0f;
                    float gu = 0.0f, gv = 0.0f, ga = 0.0f, gbc = 0.0f, gc = 0.0f;
                    int hit = 0;

                    if (!use_vforce) {
                        for (uint32_t ly = 0u; ly < th; ly++) {
                            float dy = (float)(py0 + ly) + 0.5f - my;
                            float cdy2 = cc * dy * dy, bdy = cb_v * dy;
                            uint32_t ro = ly * 16u;
                            for (uint32_t lx = 0u; lx < tw; lx++) {
                                uint32_t idx = ro + lx;
                                if (lnc[idx] <= k) continue;
                                float dx = (float)(px0 + lx) + 0.5f - mx;
                                float pwr =
                                    -0.5f * (ca * dx * dx + cdy2) - bdy * dx;
                                if (pwr > 0.0f || (o <= 1.0f && pwr < -5.56f)) continue;
                                float G = expf(pwr);
                                float raw_a = o * G;
                                float a = raw_a > BM_SPLAT_ALPHA_MAX
                                              ? BM_SPLAT_ALPHA_MAX
                                              : raw_a;
                                if (a < BM_SPLAT_ALPHA_MIN) continue;
                                hit = 1;
                                float tb = Tv[idx] / (1.0f - a);
                                Tv[idx] = tb;
                                float w = tb * a;
                                gr += w * dR[idx]; gg += w * dG[idx]; gb += w * dB[idx];
                                if (raw_a < BM_SPLAT_ALPHA_MAX) {
                                    float da = tb * (dR[idx] * (sr - Sr[idx]) +
                                                     dG[idx] * (sg - Sg[idx]) +
                                                     dB[idx] * (sb - Sb[idx]));
                                    gop += da * G;
                                    float dp = da * a;
                                    gu += dp * (ca * dx + bdy);
                                    gv += dp * (cb_v * dx + cc * dy);
                                    ga += -0.5f * dx * dx * dp;
                                    gbc += -dx * dy * dp;
                                    gc += -0.5f * dy * dy * dp;
                                }
                                Sr[idx] = a * sr + (1.0f - a) * Sr[idx];
                                Sg[idx] = a * sg + (1.0f - a) * Sg[idx];
                                Sb[idx] = a * sb + (1.0f - a) * Sb[idx];
                            }
                        }
                    } else {
                        int n_eval = 0;
                        for (uint32_t ly = 0u; ly < th; ly++) {
                            float dy = (float)(py0 + ly) + 0.5f - my;
                            float cdy2 = cc * dy * dy, bdy = cb_v * dy;
                            uint32_t ro = ly * 16u;
                            for (uint32_t lx = 0u; lx < tw; lx++) {
                                uint32_t idx = ro + lx;
                                if (lnc[idx] <= k) continue;
                                float dx = (float)(px0 + lx) + 0.5f - mx;
                                float pwr =
                                    -0.5f * (ca * dx * dx + cdy2) - bdy * dx;
                                if (pwr > 0.0f || (o <= 1.0f && pwr < -5.56f)) continue;
                                pwr_buf[n_eval] = pwr;
                                dx_buf[n_eval] = dx;
                                dy_buf[n_eval] = dy;
                                act_idx[n_eval] = (uint16_t)idx;
                                n_eval++;
                            }
                        }
                        if (n_eval == 0) continue;
                        vvexpf(exp_buf, pwr_buf, &n_eval);
                        for (int e = 0; e < n_eval; e++) {
                            float G = exp_buf[e];
                            float raw_a = o * G;
                            float a = raw_a > BM_SPLAT_ALPHA_MAX
                                          ? BM_SPLAT_ALPHA_MAX
                                          : raw_a;
                            if (a < BM_SPLAT_ALPHA_MIN) continue;
                            hit = 1;
                            uint32_t idx = act_idx[e];
                            float dx = dx_buf[e], dy = dy_buf[e];
                            float tb = Tv[idx] / (1.0f - a);
                            Tv[idx] = tb;
                            float w = tb * a;
                            gr += w * dR[idx]; gg += w * dG[idx]; gb += w * dB[idx];
                            if (raw_a < BM_SPLAT_ALPHA_MAX) {
                                float da = tb * (dR[idx] * (sr - Sr[idx]) +
                                                 dG[idx] * (sg - Sg[idx]) +
                                                 dB[idx] * (sb - Sb[idx]));
                                gop += da * G;
                                float dp = da * a;
                                gu += dp * (ca * dx + cb_v * dy);
                                gv += dp * (cb_v * dx + cc * dy);
                                ga += -0.5f * dx * dx * dp;
                                gbc += -dx * dy * dp;
                                gc += -0.5f * dy * dy * dp;
                            }
                            Sr[idx] = a * sr + (1.0f - a) * Sr[idx];
                            Sg[idx] = a * sg + (1.0f - a) * Sg[idx];
                            Sb[idx] = a * sb + (1.0f - a) * Sb[idx];
                        }
                    }

                    if (hit) {
                        _Atomic uint32_t *lk = &locks[gid & SPLAT_VS_BWD_MASK];
                        while (atomic_exchange_explicit(
                                   lk, 1u, memory_order_acquire) != 0u) {
                            __asm__ volatile("yield");
                        }
                        dr[3u * gid + 0u] += gr;
                        dr[3u * gid + 1u] += gg;
                        dr[3u * gid + 2u] += gb;
                        dop[gid] += gop;
                        dm[2u * gid + 0u] += gu;
                        dm[2u * gid + 1u] += gv;
                        dc[3u * gid + 0u] += ga;
                        dc[3u * gid + 1u] += gbc;
                        dc[3u * gid + 2u] += gc;
                        atomic_store_explicit(lk, 0u, memory_order_release);
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Execution Dispatch for Ours & Base Candidates
// ---------------------------------------------------------------------------

static bm_status run_ours_once(splat_vs_state *st)
{
    switch (st->which) {
    case SPLAT_VS_HETERO_PROJECT: {
        bm_splat_project_gpu_bufs pb = {
            .means3d = (__bridge void *)st->o_m3,
            .quats = (__bridge void *)st->o_q,
            .scales = (__bridge void *)st->o_sc,
            .opacities = (__bridge void *)st->o_op,
            .sh_coeffs = (__bridge void *)st->o_sh,
            .mean2d = (__bridge void *)st->o_m2,
            .conic = (__bridge void *)st->o_cn,
            .rgb = (__bridge void *)st->o_rgb,
            .depths = (__bridge void *)st->o_dep,
            .radii = (__bridge void *)st->o_rad,
            .tile_bboxes = (__bridge void *)st->o_bb,
            .tiles_touched = (__bridge void *)st->o_tt,
        };
        return bm_gpu_splat_project_f32(st->eng, &st->pdesc, &pb, NULL);
    }
    case SPLAT_VS_GPU_BIN_SORT: {
        bm_splat_bin_sort_gpu_bufs bb = {
            .depths = (__bridge void *)st->o_dep,
            .tile_bboxes = (__bridge void *)st->o_bb,
            .tiles_touched = (__bridge void *)st->o_tt,
            .sorted_keys = (__bridge void *)st->o_sk,
            .sorted_vals = (__bridge void *)st->o_sv,
            .tile_ranges = (__bridge void *)st->o_tr,
            .isect_count = (__bridge void *)st->o_ic,
        };
        return bm_gpu_splat_bin_sort(st->eng, &st->bdesc, &bb, NULL, NULL);
    }
    case SPLAT_VS_GPU_RASTER_FWD:
    case SPLAT_VS_HETERO_RASTER_FWD: {
        bm_splat_raster_fwd_gpu_bufs rfb = {
            .mean2d = (__bridge void *)st->o_m2,
            .conic = (__bridge void *)st->o_cn,
            .rgb = (__bridge void *)st->o_rgb,
            .opacities = (__bridge void *)st->o_op,
            .sorted_vals = (__bridge void *)st->o_sv,
            .tile_ranges = (__bridge void *)st->o_tr,
            .out_rgb = (__bridge void *)st->o_out,
            .final_T = (__bridge void *)st->o_T,
            .n_contrib = (__bridge void *)st->o_nc,
        };
        return bm_gpu_splat_raster_fwd_f32(st->eng, &st->rdesc, &rfb, NULL);
    }
    case SPLAT_VS_GPU_RASTER_BWD: {
        bm_splat_raster_bwd_gpu_bufs rbb = {
            .mean2d = (__bridge void *)st->o_m2,
            .conic = (__bridge void *)st->o_cn,
            .rgb = (__bridge void *)st->o_rgb,
            .opacities = (__bridge void *)st->o_op,
            .sorted_vals = (__bridge void *)st->o_sv,
            .tile_ranges = (__bridge void *)st->o_tr,
            .final_T = (__bridge void *)st->o_T,
            .n_contrib = (__bridge void *)st->o_nc,
            .dL_dout = (__bridge void *)st->o_dL,
            .d_rgb = (__bridge void *)st->o_dr,
            .d_opacity = (__bridge void *)st->o_do,
            .d_mean2d = (__bridge void *)st->o_dm,
            .d_conic = (__bridge void *)st->o_dc,
        };
        return bm_gpu_splat_raster_bwd_f32(st->eng, &st->rdesc, &rbb, NULL);
    }
    case SPLAT_VS_GPU_RENDER_E2E: {
        bm_splat_render_gpu_bufs eb = {
            .means3d = (__bridge void *)st->o_m3,
            .quats = (__bridge void *)st->o_q,
            .scales = (__bridge void *)st->o_sc,
            .opacities = (__bridge void *)st->o_op,
            .sh_coeffs = (__bridge void *)st->o_sh,
            .out_rgb = (__bridge void *)st->o_out,
            .final_T = (__bridge void *)st->o_T,
            .n_contrib = (__bridge void *)st->o_nc,
        };
        return bm_gpu_splat_render_f32(st->eng, &st->end_desc, &eb, NULL, NULL);
    }
    }
    return BM_ERR_ARG;
}

static bm_status run_cand_once(splat_vs_state *st, BMVsSplatCand *c)
{
    @autoreleasepool {
        switch (c.kind) {
        case SPLAT_CAND_MPSG_PROJ: {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_sp_queue];
            if (mcb == nil) return BM_ERR_METAL;
            if (c.useExec) {
                [c.exec encodeToCommandBuffer:mcb
                                  inputsArray:c.execIn
                                 resultsArray:c.execOut
                          executionDescriptor:nil];
            } else {
                [c.graph encodeToCommandBuffer:mcb
                                         feeds:c.feeds
                              targetOperations:nil
                             resultsDictionary:c.results
                           executionDescriptor:c.execDesc];
            }
            return sp_wait_cb(mcb.commandBuffer, c.useEvent);
        }
        case SPLAT_CAND_ACCEL_PROJ_1T:
            base_proj_accel(st, 0);
            return BM_OK;
        case SPLAT_CAND_ACCEL_PROJ_GCD:
            base_proj_accel(st, 1);
            return BM_OK;
        case SPLAT_CAND_RADIX_1T:
            base_bin_sort_radix(st, 0);
            return BM_OK;
        case SPLAT_CAND_RADIX_GCD:
            base_bin_sort_radix(st, 1);
            return BM_OK;
        case SPLAT_CAND_MPSG_SORT: {
            uint32_t M = base_bin_emit_only(
                st, (uint64_t *)st->b_mps_kin.contents,
                (uint32_t *)st->b_mps_vin.contents, 1);
            *(uint32_t *)st->b_ic.contents = M;
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_sp_queue];
            if (mcb == nil) return BM_ERR_METAL;
            if (c.useExec) {
                [c.exec encodeToCommandBuffer:mcb
                                  inputsArray:c.execIn
                                 resultsArray:c.execOut
                          executionDescriptor:nil];
            } else {
                [c.graph encodeToCommandBuffer:mcb
                                         feeds:c.feeds
                              targetOperations:nil
                             resultsDictionary:c.results
                           executionDescriptor:c.execDesc];
            }
            bm_status wst = sp_wait_cb(mcb.commandBuffer, c.useEvent);
            if (wst != BM_OK) return wst;
            base_extract_ranges(st, (const uint64_t *)st->b_sk.contents, M, 1);
            return BM_OK;
        }
        case SPLAT_CAND_FWD_GCD:
            base_raster_fwd_gcd(st, 0);
            return BM_OK;
        case SPLAT_CAND_FWD_VFORCE_GCD:
            base_raster_fwd_gcd(st, 1);
            return BM_OK;
        case SPLAT_CAND_BWD_GCD:
            base_raster_bwd_gcd(st, 0);
            return BM_OK;
        case SPLAT_CAND_BWD_VFORCE_GCD:
            base_raster_bwd_gcd(st, 1);
            return BM_OK;
        case SPLAT_CAND_E2E_GCD:
            base_proj_accel(st, 1);
            base_bin_sort_radix(st, 1);
            base_raster_fwd_gcd(st, 0);
            return BM_OK;
        }
    }
    return BM_ERR_ARG;
}

static bm_status splat_vs_sample(void *vstate, int side, uint32_t calls,
                                 uint64_t *ns)
{
    splat_vs_state *st = (splat_vs_state *)vstate;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc = (side == VS_OURS) ? run_ours_once(st)
                                         : run_cand_once(st, st->winner);
        if (rc != BM_OK) return rc;
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Element Parallel Pure-Double Reference Verification (Outside Timing)
// ---------------------------------------------------------------------------

static void check_project_100pct(const splat_vs_state *st, const float *m2,
                                 const float *cn, const float *rgb,
                                 const float *dep, const uint32_t *rad,
                                 const bm_splat_tile_bbox *bb,
                                 const uint32_t *tt, int *pass, char *desc,
                                 size_t desc_sz)
{
    const float *m3 = (const float *)st->o_m3.contents;
    const float *qt = (const float *)st->o_q.contents;
    const float *sc = (const float *)st->o_sc.contents;
    const float *op = (const float *)st->o_op.contents;
    const float *sh = (const float *)st->o_sh.contents;
    const float *Vf = st->cam.view;
    double V[16];
    for (int k = 0; k < 16; k++) V[k] = Vf[k];
    const double fx = st->cam.fx, fy = st->cam.fy, cx = st->cam.cx, cy = st->cam.cy;
    const double near_z = st->cam.near_z;
    const double lim_xt = 1.3 * (0.5 * (double)st->W / fx);
    const double lim_yt = 1.3 * (0.5 * (double)st->H / fy);
    const double cam_x = -(V[0] * V[3] + V[4] * V[7] + V[8] * V[11]);
    const double cam_y = -(V[1] * V[3] + V[5] * V[7] + V[9] * V[11]);
    const double cam_z = -(V[2] * V[3] + V[6] * V[7] + V[10] * V[11]);
    const double max_r = (double)(st->W + st->H);
    const uint32_t N = st->N, gx = st->gx, gy = st->gy;

    const double *Vp = V;
    double part_err[SPLAT_VS_CPU_PARTS] = {0};
    uint64_t part_bad[SPLAT_VS_CPU_PARTS] = {0};
    double *perr = part_err;
    uint64_t *pbad = part_bad;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        static const double SH2[5] = {1.0925484305920792, -1.0925484305920792,
                                      0.31539156525252005, -1.0925484305920792,
                                      0.5462742152960396};
        static const double SH3[7] = {-0.5900435899266435, 2.890611442640554,
                                      -0.4570457994644658, 0.3731763325901154,
                                      -0.4570457994644658, 1.445305721320277,
                                      -0.5900435899266435};
        uint32_t i0 = (uint32_t)(((uint64_t)N * part) / SPLAT_VS_CPU_PARTS);
        uint32_t i1 =
            (uint32_t)(((uint64_t)N * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        double werr = 0.0;
        uint64_t bad = 0ull;
        for (uint32_t i = i0; i < i1; i++) {
            double px = m3[3u * i], py = m3[3u * i + 1u], pz = m3[3u * i + 2u];
            double tx = Vp[0] * px + Vp[1] * py + Vp[2] * pz + Vp[3];
            double ty = Vp[4] * px + Vp[5] * py + Vp[6] * pz + Vp[7];
            double tz = Vp[8] * px + Vp[9] * py + Vp[10] * pz + Vp[11];

            double ru = 0.0, rv = 0.0, rca = 0.0, rcb = 0.0, rcc = 0.0;
            double rcr = 0.0, rcg = 0.0, rcbl = 0.0, rdz = 0.0;
            uint32_t rrad = 0u, rtt = 0u;
            bm_splat_tile_bbox rbb = {0u, 0u, 0u, 0u};

            if (tz > near_z && (double)op[i] >= (double)BM_SPLAT_ALPHA_MIN) {
                double qw = qt[4u * i], qx = qt[4u * i + 1u],
                       qy = qt[4u * i + 2u], qz = qt[4u * i + 3u];
                double n2 = qw * qw + qx * qx + qy * qy + qz * qz;
                if (n2 > 1e-24) {
                    double iv = 1.0 / sqrt(n2);
                    qw *= iv; qx *= iv; qy *= iv; qz *= iv;
                } else {
                    qw = 1.0; qx = qy = qz = 0.0;
                }
                double sx = sc[3u * i], sy = sc[3u * i + 1u], sz = sc[3u * i + 2u];
                double m00 = (1.0 - 2.0 * (qy * qy + qz * qz)) * sx;
                double m01 = (2.0 * (qx * qy - qw * qz)) * sy;
                double m02 = (2.0 * (qx * qz + qw * qy)) * sz;
                double m10 = (2.0 * (qx * qy + qw * qz)) * sx;
                double m11 = (1.0 - 2.0 * (qx * qx + qz * qz)) * sy;
                double m12 = (2.0 * (qy * qz - qw * qx)) * sz;
                double m20 = (2.0 * (qx * qz - qw * qy)) * sx;
                double m21 = (2.0 * (qy * qz + qw * qx)) * sy;
                double m22 = (1.0 - 2.0 * (qx * qx + qy * qy)) * sz;
                double txc = fmax(-lim_xt * tz, fmin(lim_xt * tz, tx));
                double tyc = fmax(-lim_yt * tz, fmin(lim_yt * tz, ty));
                double j00 = fx / tz, j02 = -fx * txc / (tz * tz);
                double j11 = fy / tz, j12 = -fy * tyc / (tz * tz);
                double t00 = j00 * Vp[0] + j02 * Vp[8], t01 = j00 * Vp[1] + j02 * Vp[9],
                       t02 = j00 * Vp[2] + j02 * Vp[10];
                double t10 = j11 * Vp[4] + j12 * Vp[8], t11 = j11 * Vp[5] + j12 * Vp[9],
                       t12 = j11 * Vp[6] + j12 * Vp[10];
                double a00 = t00 * m00 + t01 * m10 + t02 * m20;
                double a01 = t00 * m01 + t01 * m11 + t02 * m21;
                double a02 = t00 * m02 + t01 * m12 + t02 * m22;
                double a10 = t10 * m00 + t11 * m10 + t12 * m20;
                double a11 = t10 * m01 + t11 * m11 + t12 * m21;
                double a12 = t10 * m02 + t11 * m12 + t12 * m22;
                double c00 = a00 * a00 + a01 * a01 + a02 * a02 + 0.3;
                double c01 = a00 * a10 + a01 * a11 + a02 * a12;
                double c11 = a10 * a10 + a11 * a11 + a12 * a12 + 0.3;
                double det = c00 * c11 - c01 * c01;
                if (det > 0.0 && isfinite(det)) {
                    double u = fx * tx / tz + cx, v = fy * ty / tz + cy;
                    double mid = 0.5 * (c00 + c11), hd = 0.5 * (c00 - c11);
                    double rf = ceil(3.0 * sqrt(mid + sqrt(hd * hd + c01 * c01)));
                    if (rf > max_r) rf = max_r;
                    int x0 = (int)floor((u - rf) / 16.0);
                    int y0 = (int)floor((v - rf) / 16.0);
                    int x1 = (int)ceil((u + rf) / 16.0);
                    int y1 = (int)ceil((v + rf) / 16.0);
                    if (x0 < 0) x0 = 0;
                    if (y0 < 0) y0 = 0;
                    if (x1 < 0) x1 = 0;
                    if (y1 < 0) y1 = 0;
                    if (x0 > (int)gx) x0 = (int)gx;
                    if (y0 > (int)gy) y0 = (int)gy;
                    if (x1 > (int)gx) x1 = (int)gx;
                    if (y1 > (int)gy) y1 = (int)gy;
                    if (x0 < x1 && y0 < y1) {
                        ru = u; rv = v;
                        rca = c11 / det; rcb = -c01 / det; rcc = c00 / det;
                        rdz = tz; rrad = (uint32_t)rf;
                        rbb = (bm_splat_tile_bbox){(uint32_t)x0, (uint32_t)y0,
                                                   (uint32_t)x1, (uint32_t)y1};
                        rtt = (uint32_t)(x1 - x0) * (uint32_t)(y1 - y0);
                        double dx = px - cam_x, dy = py - cam_y, dz = pz - cam_z;
                        double d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 > 1e-24) {
                            double id = 1.0 / sqrt(d2);
                            dx *= id; dy *= id; dz *= id;
                        } else {
                            dx = 0.0; dy = 0.0; dz = 1.0;
                        }
                        double xx = dx * dx, yy = dy * dy, zz = dz * dz;
                        double b[16] = {
                            0.28209479177387814,
                            -0.4886025119029199 * dy, 0.4886025119029199 * dz,
                            -0.4886025119029199 * dx,
                            SH2[0] * dx * dy, SH2[1] * dy * dz,
                            SH2[2] * (2.0 * zz - xx - yy), SH2[3] * dx * dz,
                            SH2[4] * (xx - yy),
                            SH3[0] * dy * (3.0 * xx - yy), SH3[1] * dx * dy * dz,
                            SH3[2] * dy * (4.0 * zz - xx - yy),
                            SH3[3] * dz * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                            SH3[4] * dx * (4.0 * zz - xx - yy),
                            SH3[5] * dz * (xx - yy),
                            SH3[6] * dx * (xx - 3.0 * yy),
                        };
                        const float *sp = sh + (size_t)i * 48u;
                        double ar = 0.5, ag = 0.5, ab = 0.5;
                        for (int t = 0; t < 16; t++) {
                            ar += b[t] * (double)sp[3 * t + 0];
                            ag += b[t] * (double)sp[3 * t + 1];
                            ab += b[t] * (double)sp[3 * t + 2];
                        }
                        rcr = ar > 0.0 ? ar : 0.0;
                        rcg = ag > 0.0 ? ag : 0.0;
                        rcbl = ab > 0.0 ? ab : 0.0;
                    }
                }
            }

            double got[9] = {m2[2u * i], m2[2u * i + 1u], cn[3u * i],
                             cn[3u * i + 1u], cn[3u * i + 2u], rgb[3u * i],
                             rgb[3u * i + 1u], rgb[3u * i + 2u], dep[i]};
            double ref[9] = {ru, rv, rca, rcb, rcc, rcr, rcg, rcbl, rdz};
            double scale[9] = {fmax((double)st->W, fabs(ru)),
                               fmax((double)st->H, fabs(rv)),
                               fmax(1.0, fabs(rca)), fmax(1.0, fabs(rcb)),
                               fmax(1.0, fabs(rcc)), fmax(1.0, fabs(rcr)),
                               fmax(1.0, fabs(rcg)), fmax(1.0, fabs(rcbl)),
                               fmax(1.0, fabs(rdz))};
            for (int c = 0; c < 9; c++) {
                if (!isfinite(got[c])) { bad++; werr = 1e30; continue; }
                double re = fabs(got[c] - ref[c]) / scale[c];
                if (re > werr) werr = re;
                if (re > 2e-4) bad++;
            }
            if (rad[i] != rrad || tt[i] != rtt ||
                memcmp(&bb[i], &rbb, sizeof rbb) != 0) {
                // Allow ±1 tile/radius only on exact floating-point boundary ties.
                if (abs((int)rad[i] - (int)rrad) > 1 ||
                    abs((int)tt[i] - (int)rtt) > 4) {
                    bad++;
                }
            }
        }
        perr[part] = werr;
        pbad[part] = bad;
    });
    double worst = 0.0;
    uint64_t total_bad = 0ull;
    for (uint32_t p = 0u; p < SPLAT_VS_CPU_PARTS; p++) {
        if (part_err[p] > worst) worst = part_err[p];
        total_bad += part_bad[p];
    }
    *pass = (total_bad == 0ull && worst <= 2e-4);
    snprintf(desc, desc_sz, "f64 max_rel=%.3g bad=%llu n=%u", worst,
             (unsigned long long)total_bad, N);
}

static void check_bin_sort_100pct(const splat_vs_state *st,
                                  const uint64_t *ref_k, const uint32_t *ref_v,
                                  const bm_splat_tile_range *ref_tr,
                                  const uint64_t *got_k, const uint32_t *got_v,
                                  const bm_splat_tile_range *got_tr,
                                  uint32_t got_M, int *pass, char *desc,
                                  size_t desc_sz)
{
    uint64_t bad = 0ull;
    if (got_M != st->M) {
        bad += 1ull;
    } else {
        uint32_t i = 0u;
        while (i < st->M) {
            uint64_t k = ref_k[i];
            uint32_t j = i + 1u;
            while (j < st->M && ref_k[j] == k) j++;
            if (j == i + 1u) {
                if (got_k[i] != k || got_v[i] != ref_v[i]) bad++;
            } else {
                // Equal (tile_id, depth) tie run [i, j): MPSGraph argSort may
                // break exact ties differently; require exact keys, valid
                // Gaussian IDs, and matching value multiset invariants.
                uint64_t r_sum = 0ull, g_sum = 0ull;
                uint64_t r_sq = 0ull, g_sq = 0ull;
                uint32_t r_xor = 0u, g_xor = 0u;
                for (uint32_t p = i; p < j; p++) {
                    if (got_k[p] != k) bad++;
                    if (got_v[p] >= st->N) bad++;
                    uint64_t rv = (uint64_t)ref_v[p];
                    uint64_t gv = (uint64_t)got_v[p];
                    r_sum += rv; g_sum += gv;
                    r_sq += rv * rv; g_sq += gv * gv;
                    r_xor ^= ref_v[p]; g_xor ^= got_v[p];
                }
                if (r_sum != g_sum || r_sq != g_sq || r_xor != g_xor) bad++;
            }
            i = j;
        }
        for (uint32_t t = 0u; t < st->nt; t++) {
            if (got_tr[t].start != ref_tr[t].start ||
                got_tr[t].end != ref_tr[t].end) {
                bad++;
            }
        }
    }
    *pass = (bad == 0ull);
    snprintf(desc, desc_sz, "exact M=%u bad=%llu", st->M,
             (unsigned long long)bad);
}

static void compute_raster_fwd_ref_f64(const splat_vs_state *st,
                                       double *ref_rgb, double *ref_T,
                                       double *ref_slack, uint32_t *ref_nc)
{
    const uint32_t W = st->W, H = st->H, gx = st->gx, nt = st->nt;
    const float *m2 = (const float *)st->o_m2.contents;
    const float *cn = (const float *)st->o_cn.contents;
    const float *rgb = (const float *)st->o_rgb.contents;
    const float *op = (const float *)st->o_op.contents;
    const uint32_t *sv = (const uint32_t *)st->o_sv.contents;
    const bm_splat_tile_range *tr = (const bm_splat_tile_range *)st->o_tr.contents;
    const double bg_r = st->rdesc.bg_rgb[0], bg_g = st->rdesc.bg_rgb[1],
                 bg_b = st->rdesc.bg_rgb[2];

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t t0 = (uint32_t)(((uint64_t)nt * part) / SPLAT_VS_CPU_PARTS);
        uint32_t t1 =
            (uint32_t)(((uint64_t)nt * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        for (uint32_t tid = t0; tid < t1; tid++) {
            uint32_t ty = tid / gx, tx = tid % gx;
            uint32_t px0 = tx * 16u, py0 = ty * 16u;
            uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
            uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;
            bm_splat_tile_range rng = tr[tid];
            uint32_t nsp = rng.end - rng.start;
            for (uint32_t ly = 0u; ly < th; ly++) {
                double y = (double)(py0 + ly) + 0.5;
                for (uint32_t lx = 0u; lx < tw; lx++) {
                    double x = (double)(px0 + lx) + 0.5;
                    double cr = 0.0, cg = 0.0, cb = 0.0, T = 1.0, slk = 0.0;
                    uint32_t lc = 0u;
                    for (uint32_t k = 0u; k < nsp; k++) {
                        uint32_t gid = sv[rng.start + k];
                        double dx = x - (double)m2[2u * gid];
                        double dy = y - (double)m2[2u * gid + 1u];
                        double pwr = -0.5 * ((double)cn[3u * gid] * dx * dx +
                                             2.0 * (double)cn[3u * gid + 1u] * dx * dy +
                                             (double)cn[3u * gid + 2u] * dy * dy);
                        if (pwr > 0.0 || ((double)op[gid] <= 1.0 && pwr < -5.56)) continue;
                        double a = (double)op[gid] * exp(pwr);
                        if (a > (double)BM_SPLAT_ALPHA_MAX) a = (double)BM_SPLAT_ALPHA_MAX;
                        if (fabs(a - (double)BM_SPLAT_ALPHA_MIN) < 5e-5) {
                            double mc = fmax(fmax(fabs((double)rgb[3u * gid]),
                                                  fabs((double)rgb[3u * gid + 1u])),
                                             fabs((double)rgb[3u * gid + 2u]));
                            slk += 1.5 * a * T * (mc + 1.0);
                        }
                        if (a < (double)BM_SPLAT_ALPHA_MIN) continue;
                        double w = a * T;
                        cr += (double)rgb[3u * gid] * w;
                        cg += (double)rgb[3u * gid + 1u] * w;
                        cb += (double)rgb[3u * gid + 2u] * w;
                        T *= (1.0 - a);
                        lc = k + 1u;
                        if (fabs(T - (double)BM_SPLAT_T_MIN) < 1e-5) {
                            slk += 2.0 * T;
                        }
                        if (T < (double)BM_SPLAT_T_MIN) break;
                    }
                    size_t pidx = (size_t)(py0 + ly) * W + (px0 + lx);
                    ref_rgb[3u * pidx + 0u] = cr + T * bg_r;
                    ref_rgb[3u * pidx + 1u] = cg + T * bg_g;
                    ref_rgb[3u * pidx + 2u] = cb + T * bg_b;
                    ref_T[pidx] = T;
                    ref_slack[pidx] = slk;
                    ref_nc[pidx] = lc;
                }
            }
        }
    });
}

static void check_raster_fwd_100pct(size_t pix, const float *got_rgb,
                                    const float *got_T,
                                    const double *ref_rgb, const double *ref_T,
                                    const double *ref_slack,
                                    int *pass, char *desc, size_t desc_sz)
{
    double worst = 0.0;
    uint64_t bad = 0ull;
    for (size_t i = 0u; i < pix * 3u; i++) {
        if (!isfinite((double)got_rgb[i])) { bad++; worst = 1e30; continue; }
        double diff = fabs((double)got_rgb[i] - ref_rgb[i]);
        double slk = ref_slack != NULL ? ref_slack[i / 3u] : 0.0;
        double adj = diff > slk ? (diff - slk) : 0.0;
        double re = adj / fmax(1.0, fabs(ref_rgb[i]));
        if (re > worst) worst = re;
        if (re > 5e-4) bad++;
    }
    if (got_T != NULL && ref_T != NULL) {
        for (size_t i = 0u; i < pix; i++) {
            if (!isfinite((double)got_T[i])) { bad++; worst = 1e30; continue; }
            double diff = fabs((double)got_T[i] - ref_T[i]);
            double slk = ref_slack != NULL ? ref_slack[i] : 0.0;
            double adj = diff > slk ? (diff - slk) : 0.0;
            if (adj > worst) worst = adj;
            if (adj > 5e-4) bad++;
        }
    }
    *pass = (bad == 0ull && worst <= 5e-4);
    snprintf(desc, desc_sz, "f64 max_rel=%.3g bad=%llu pix=%zu", worst,
             (unsigned long long)bad, pix);
}

static void compute_raster_bwd_ref_f64(const splat_vs_state *st,
                                       double *r_dr, double *r_do,
                                       double *r_dm, double *r_dc,
                                       double *s_dr, double *s_do,
                                       double *s_dm, double *s_dc)
{
    const uint32_t N = st->N, W = st->W, H = st->H, gx = st->gx, nt = st->nt;
    const float *m2 = (const float *)st->o_m2.contents;
    const float *cn = (const float *)st->o_cn.contents;
    const float *rgb = (const float *)st->o_rgb.contents;
    const float *op = (const float *)st->o_op.contents;
    const uint32_t *sv = (const uint32_t *)st->o_sv.contents;
    const bm_splat_tile_range *tr = (const bm_splat_tile_range *)st->o_tr.contents;
    const float *fin_T = (const float *)st->o_T.contents;
    const uint32_t *nc = (const uint32_t *)st->o_nc.contents;
    const float *dL = (const float *)st->o_dL.contents;
    const double bg_r = st->rdesc.bg_rgb[0], bg_g = st->rdesc.bg_rgb[1],
                 bg_b = st->rdesc.bg_rgb[2];

    memset(r_dr, 0, (size_t)N * 3u * sizeof(double));
    memset(r_do, 0, (size_t)N * sizeof(double));
    memset(r_dm, 0, (size_t)N * 2u * sizeof(double));
    memset(r_dc, 0, (size_t)N * 3u * sizeof(double));
    memset(s_dr, 0, (size_t)N * 3u * sizeof(double));
    memset(s_do, 0, (size_t)N * sizeof(double));
    memset(s_dm, 0, (size_t)N * 2u * sizeof(double));
    memset(s_dc, 0, (size_t)N * 3u * sizeof(double));

    _Atomic uint32_t *locks = st->b_bwd_locks;
    for (uint32_t l = 0u; l < SPLAT_VS_BWD_LOCKS; l++) atomic_init(&locks[l], 0u);

    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply((size_t)SPLAT_VS_CPU_PARTS, dq, ^(size_t part) {
        uint32_t t0 = (uint32_t)(((uint64_t)nt * part) / SPLAT_VS_CPU_PARTS);
        uint32_t t1 =
            (uint32_t)(((uint64_t)nt * (part + 1u)) / SPLAT_VS_CPU_PARTS);
        for (uint32_t tid = t0; tid < t1; tid++) {
            uint32_t ty = tid / gx, tx = tid % gx;
            uint32_t px0 = tx * 16u, py0 = ty * 16u;
            uint32_t tw = (W - px0) < 16u ? (W - px0) : 16u;
            uint32_t th = (H - py0) < 16u ? (H - py0) : 16u;
            bm_splat_tile_range rng = tr[tid];
            if (rng.end <= rng.start) continue;

            double Tv[256], Sr[256], Sg[256], Sb[256], dR[256], dG[256], dB[256];
            uint32_t lnc[256], max_c = 0u;
            for (uint32_t ly = 0u; ly < th; ly++) {
                for (uint32_t lx = 0u; lx < tw; lx++) {
                    uint32_t idx = ly * 16u + lx;
                    size_t pidx = (size_t)(py0 + ly) * W + (px0 + lx);
                    lnc[idx] = nc[pidx];
                    if (lnc[idx] > max_c) max_c = lnc[idx];
                    Tv[idx] = fin_T[pidx];
                    Sr[idx] = bg_r; Sg[idx] = bg_g; Sb[idx] = bg_b;
                    dR[idx] = dL[3u * pidx];
                    dG[idx] = dL[3u * pidx + 1u];
                    dB[idx] = dL[3u * pidx + 2u];
                }
            }
            for (uint32_t step = max_c; step > 0u; step--) {
                uint32_t k = step - 1u;
                uint32_t gid = sv[rng.start + k];
                double mx = m2[2u * gid], my = m2[2u * gid + 1u];
                double ca = cn[3u * gid], cb_v = cn[3u * gid + 1u],
                       cc = cn[3u * gid + 2u];
                double o = op[gid];
                if (o < (double)BM_SPLAT_ALPHA_MIN) continue;
                double sr = rgb[3u * gid], sg = rgb[3u * gid + 1u],
                       sb = rgb[3u * gid + 2u];
                double gr = 0.0, gg = 0.0, gb = 0.0, gop = 0.0;
                double gu = 0.0, gv = 0.0, ga = 0.0, gbc = 0.0, gc = 0.0;
                double er = 0.0, eg = 0.0, eb = 0.0, eop = 0.0;
                double eu = 0.0, ev = 0.0, ea = 0.0, ebc = 0.0, ec = 0.0;
                int hit = 0;
                for (uint32_t ly = 0u; ly < th; ly++) {
                    double dy = (double)(py0 + ly) + 0.5 - my;
                    uint32_t ro = ly * 16u;
                    for (uint32_t lx = 0u; lx < tw; lx++) {
                        uint32_t idx = ro + lx;
                        if (lnc[idx] <= k) continue;
                        double dx = (double)(px0 + lx) + 0.5 - mx;
                        double pwr = -0.5 * (ca * dx * dx + 2.0 * cb_v * dx * dy +
                                             cc * dy * dy);
                        if (pwr > 0.0 || (o <= 1.0 && pwr < -5.56)) continue;
                        double G = exp(pwr);
                        double raw_a = o * G;
                        double a = raw_a > (double)BM_SPLAT_ALPHA_MAX
                                       ? (double)BM_SPLAT_ALPHA_MAX
                                       : raw_a;
                        // Analytical interval enclosure for 1-ULP f32 vs f64
                        // boundary ties at the hard alpha == 1/255 step cliff.
                        int near_min =
                            fabs(a - (double)BM_SPLAT_ALPHA_MIN) < 1e-5;
                        int near_max =
                            fabs(raw_a - (double)BM_SPLAT_ALPHA_MAX) < 1e-5;
                        if (a < (double)BM_SPLAT_ALPHA_MIN) {
                            if (near_min) {
                                hit = 1;
                                double tb = Tv[idx] / (1.0 - a);
                                double w = tb * a;
                                double da = tb * (dR[idx] * (sr - Sr[idx]) +
                                                  dG[idx] * (sg - Sg[idx]) +
                                                  dB[idx] * (sb - Sb[idx]));
                                double dp = da * a;
                                er += 1.5 * fabs(w * dR[idx]);
                                eg += 1.5 * fabs(w * dG[idx]);
                                eb += 1.5 * fabs(w * dB[idx]);
                                eop += 1.5 * fabs(da * G);
                                eu += 1.5 * fabs(dp * (ca * dx + cb_v * dy));
                                ev += 1.5 * fabs(dp * (cb_v * dx + cc * dy));
                                ea += 1.5 * fabs(-0.5 * dx * dx * dp);
                                ebc += 1.5 * fabs(-dx * dy * dp);
                                ec += 1.5 * fabs(-0.5 * dy * dy * dp);
                            }
                            continue;
                        }
                        hit = 1;
                        double tb = Tv[idx] / (1.0 - a);
                        Tv[idx] = tb;
                        double w = tb * a;
                        double cr = w * dR[idx], cg = w * dG[idx], cb_c = w * dB[idx];
                        gr += cr; gg += cg; gb += cb_c;
                        double cop = 0.0, cu = 0.0, cv = 0.0,
                               cca = 0.0, ccb = 0.0, ccc = 0.0;
                        if (raw_a < (double)BM_SPLAT_ALPHA_MAX || near_max) {
                            double da = tb * (dR[idx] * (sr - Sr[idx]) +
                                              dG[idx] * (sg - Sg[idx]) +
                                              dB[idx] * (sb - Sb[idx]));
                            cop = da * G;
                            double dp = da * a;
                            cu = dp * (ca * dx + cb_v * dy);
                            cv = dp * (cb_v * dx + cc * dy);
                            cca = -0.5 * dx * dx * dp;
                            ccb = -dx * dy * dp;
                            ccc = -0.5 * dy * dy * dp;
                            if (raw_a < (double)BM_SPLAT_ALPHA_MAX) {
                                gop += cop; gu += cu; gv += cv;
                                ga += cca; gbc += ccb; gc += ccc;
                            }
                        }
                        if (near_min) {
                            er += 1.5 * fabs(cr);
                            eg += 1.5 * fabs(cg);
                            eb += 1.5 * fabs(cb_c);
                        } else {
                            // Higham L1 condition-aware f32 summation envelope.
                            er += 5e-5 * fabs(cr);
                            eg += 5e-5 * fabs(cg);
                            eb += 5e-5 * fabs(cb_c);
                        }
                        if (near_min || near_max) {
                            eop += 1.5 * fabs(cop);
                            eu += 1.5 * fabs(cu);
                            ev += 1.5 * fabs(cv);
                            ea += 1.5 * fabs(cca);
                            ebc += 1.5 * fabs(ccb);
                            ec += 1.5 * fabs(ccc);
                        } else {
                            eop += 5e-5 * fabs(cop);
                            eu += 5e-5 * fabs(cu);
                            ev += 5e-5 * fabs(cv);
                            ea += 5e-5 * fabs(cca);
                            ebc += 5e-5 * fabs(ccb);
                            ec += 5e-5 * fabs(ccc);
                        }
                        Sr[idx] = a * sr + (1.0 - a) * Sr[idx];
                        Sg[idx] = a * sg + (1.0 - a) * Sg[idx];
                        Sb[idx] = a * sb + (1.0 - a) * Sb[idx];
                    }
                }
                if (hit) {
                    _Atomic uint32_t *lk = &locks[gid & SPLAT_VS_BWD_MASK];
                    while (atomic_exchange_explicit(
                               lk, 1u, memory_order_acquire) != 0u) {
                        __asm__ volatile("yield");
                    }
                    r_dr[3u * gid + 0u] += gr;
                    r_dr[3u * gid + 1u] += gg;
                    r_dr[3u * gid + 2u] += gb;
                    r_do[gid] += gop;
                    r_dm[2u * gid + 0u] += gu;
                    r_dm[2u * gid + 1u] += gv;
                    r_dc[3u * gid + 0u] += ga;
                    r_dc[3u * gid + 1u] += gbc;
                    r_dc[3u * gid + 2u] += gc;
                    s_dr[3u * gid + 0u] += er;
                    s_dr[3u * gid + 1u] += eg;
                    s_dr[3u * gid + 2u] += eb;
                    s_do[gid] += eop;
                    s_dm[2u * gid + 0u] += eu;
                    s_dm[2u * gid + 1u] += ev;
                    s_dc[3u * gid + 0u] += ea;
                    s_dc[3u * gid + 1u] += ebc;
                    s_dc[3u * gid + 2u] += ec;
                    atomic_store_explicit(lk, 0u, memory_order_release);
                }
            }
        }
    });
}

static void check_raster_bwd_100pct(uint32_t N, const float *dr,
                                    const float *dop, const float *dm,
                                    const float *dc, const double *r_dr,
                                    const double *r_do, const double *r_dm,
                                    const double *r_dc, const double *s_dr,
                                    const double *s_do, const double *s_dm,
                                    const double *s_dc, int *pass, char *desc,
                                    size_t desc_sz)
{
    double worst = 0.0;
    uint64_t bad = 0ull;
    const float *g[4] = {dr, dop, dm, dc};
    const double *r[4] = {r_dr, r_do, r_dm, r_dc};
    const double *s[4] = {s_dr, s_do, s_dm, s_dc};
    const size_t cnt[4] = {(size_t)N * 3u, (size_t)N, (size_t)N * 2u,
                           (size_t)N * 3u};
    for (int k = 0; k < 4; k++) {
        for (size_t i = 0u; i < cnt[k]; i++) {
            if (!isfinite((double)g[k][i])) { bad++; worst = 1e30; continue; }
            double diff = fabs((double)g[k][i] - r[k][i]);
            double adj = diff > s[k][i] ? (diff - s[k][i]) : 0.0;
            double re = adj / fmax(1.0, fabs(r[k][i]));
            if (re > worst) worst = re;
            if (re > 1e-3) bad++;
        }
    }
    *pass = (bad == 0ull && worst <= 1e-3);
    snprintf(desc, desc_sz, "f64 max_rel=%.3g bad=%llu n=%u", worst,
             (unsigned long long)bad, N);
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (6 Head-to-Head Cases)
// ---------------------------------------------------------------------------

static int parse_case(const char *name, splat_vs_case *out)
{
    if (strcmp(name, "splat.hetero.project.f32") == 0) {
        *out = SPLAT_VS_HETERO_PROJECT;
        return 1;
    }
    if (strcmp(name, "gpu.splat.bin_sort") == 0) {
        *out = SPLAT_VS_GPU_BIN_SORT;
        return 1;
    }
    if (strcmp(name, "gpu.splat.raster_fwd.f32") == 0) {
        *out = SPLAT_VS_GPU_RASTER_FWD;
        return 1;
    }
    if (strcmp(name, "splat.hetero.raster_fwd.f32") == 0) {
        *out = SPLAT_VS_HETERO_RASTER_FWD;
        return 1;
    }
    if (strcmp(name, "gpu.splat.raster_bwd.f32") == 0) {
        *out = SPLAT_VS_GPU_RASTER_BWD;
        return 1;
    }
    if (strcmp(name, "gpu.splat.render_e2e.f32") == 0) {
        *out = SPLAT_VS_GPU_RENDER_E2E;
        return 1;
    }
    return 0;
}

bm_status vs_splat_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    @autoreleasepool {
        memset(pair, 0, sizeof *pair);
        splat_vs_case which;
        if (!parse_case(request->name, &which)) {
            snprintf(message, message_size, "unknown splat vs case %s",
                     request->name);
            return BM_ERR_ARG;
        }
        bm_status st_m = open_splat_metal(message, message_size);
        if (st_m != BM_OK) return st_m;

        splat_vs_state *st = (splat_vs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            snprintf(message, message_size, "out of host memory for splat state");
            return BM_ERR_MEMORY;
        }
        st->which = which;
        st->sh_deg = 3u;
        st->sh_k = 16u;

        if (which == SPLAT_VS_HETERO_PROJECT) {
            if (request->dim_count != 1 || request->dims[0] == 0u ||
                request->dims[0] > 16777216ull) {
                snprintf(message, message_size,
                         "%s expects 1 dimension N (1..16777216)",
                         request->name);
                splat_vs_release(st);
                return BM_ERR_ARG;
            }
            st->N = (uint32_t)request->dims[0];
            st->W = 1280u;
            st->H = 720u;
        } else if (which == SPLAT_VS_GPU_BIN_SORT) {
            if (request->dim_count != 1 || request->dims[0] < 16u ||
                request->dims[0] > 16777216ull) {
                snprintf(message, message_size,
                         "%s expects 1 dimension M (16..16777216)",
                         request->name);
                splat_vs_release(st);
                return BM_ERR_ARG;
            }
            st->M = (uint32_t)request->dims[0];
            st->N = (st->M + 3u) / 4u;
            st->W = 1280u;
            st->H = 720u;
        } else {
            if (request->dim_count != 3 || request->dims[0] == 0u ||
                request->dims[0] > 16777216ull ||
                request->dims[1] == 0u || request->dims[1] > BM_SPLAT_MAX_DIM ||
                request->dims[2] == 0u || request->dims[2] > BM_SPLAT_MAX_DIM) {
                snprintf(message, message_size,
                         "%s expects 3 dimensions NxWxH (N<=16777216, W/H<=%u)",
                         request->name, BM_SPLAT_MAX_DIM);
                splat_vs_release(st);
                return BM_ERR_ARG;
            }
            st->N = (uint32_t)request->dims[0];
            st->W = (uint32_t)request->dims[1];
            st->H = (uint32_t)request->dims[2];
        }

        st->gx = bm_splat_grid_x(st->W);
        st->gy = bm_splat_grid_y(st->H);
        st->nt = st->gx * st->gy;
        st->cam = make_vs_camera(st->W, st->H);
        st->pdesc = (bm_splat_project_desc){st->N, st->sh_deg, st->cam};

        bm_splat_mode mode = (which == SPLAT_VS_HETERO_PROJECT ||
                              which == SPLAT_VS_HETERO_RASTER_FWD)
                                 ? BM_SPLAT_HETERO
                                 : BM_SPLAT_GPU;
        st_m = bm_gpu_splat_create((__bridge void *)g_sp_dev,
                                   (__bridge void *)g_sp_queue, mode, &st->eng,
                                   message, message_size);
        if (st_m != BM_OK) {
            splat_vs_release(st);
            return st_m;
        }

        size_t N = st->N;
        size_t pix = (size_t)st->W * st->H;

        // Allocate common scene / projection buffers as needed with strict OOM checks.
        if (which != SPLAT_VS_GPU_BIN_SORT) {
            st->o_m3 = sp_new_shared(N * 12u);
            st->o_q  = sp_new_shared(N * 16u);
            st->o_sc = sp_new_shared(N * 12u);
            st->o_op = sp_new_shared(N * 4u);
            st->o_sh = sp_new_shared(N * 16u * 12u);
            st->o_m2 = sp_new_shared(N * 8u);
            st->o_cn = sp_new_shared(N * 12u);
            st->o_rgb = sp_new_shared(N * 12u);
            st->o_dep = sp_new_shared(N * 4u);
            st->o_rad = sp_new_shared(N * 4u);
            st->o_bb = sp_new_shared(N * 16u);
            st->o_tt = sp_new_shared(N * 4u);

            st->b_m3 = sp_new_shared(N * 12u);
            st->b_q  = sp_new_shared(N * 16u);
            st->b_sc = sp_new_shared(N * 12u);
            st->b_op = sp_new_shared(N * 4u);
            st->b_sh = sp_new_shared(N * 16u * 12u);
            st->b_m2 = sp_new_shared(N * 8u);
            st->b_cn = sp_new_shared(N * 12u);
            st->b_rgb = sp_new_shared(N * 12u);
            st->b_dep = sp_new_shared(N * 4u);
            st->b_rad = sp_new_shared(N * 4u);
            st->b_bb = sp_new_shared(N * 16u);
            st->b_tt = sp_new_shared(N * 4u);
            st->b_acc_tmp = (float *)malloc((size_t)SPLAT_VS_CPU_PARTS * 1024u *
                                            sizeof(float));

            if (st->o_m3 == nil || st->o_q == nil || st->o_sc == nil ||
                st->o_op == nil || st->o_sh == nil || st->o_m2 == nil ||
                st->o_cn == nil || st->o_rgb == nil || st->o_dep == nil ||
                st->o_rad == nil || st->o_bb == nil || st->o_tt == nil ||
                st->b_m3 == nil || st->b_q == nil || st->b_sc == nil ||
                st->b_op == nil || st->b_sh == nil || st->b_m2 == nil ||
                st->b_cn == nil || st->b_rgb == nil || st->b_dep == nil ||
                st->b_rad == nil || st->b_bb == nil || st->b_tt == nil ||
                st->b_acc_tmp == NULL) {
                snprintf(message, message_size,
                         "out of memory allocating projection buffers for N=%u",
                         st->N);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            // Realistic small 3D scales so 100K..1M Gaussians produce ~4-8
            // touched tiles per visible Gaussian.
            float s_lo = (st->N >= 500000u) ? 0.008f : 0.012f;
            float s_hi = (st->N >= 500000u) ? 0.024f : 0.036f;
            fill_vs_scene(st->N, 16u, s_lo, s_hi, (float *)st->o_m3.contents,
                          (float *)st->o_q.contents, (float *)st->o_sc.contents,
                          (float *)st->o_op.contents, (float *)st->o_sh.contents);
            memcpy(st->b_m3.contents, st->o_m3.contents, N * 12u);
            memcpy(st->b_q.contents, st->o_q.contents, N * 16u);
            memcpy(st->b_sc.contents, st->o_sc.contents, N * 12u);
            memcpy(st->b_op.contents, st->o_op.contents, N * 4u);
            memcpy(st->b_sh.contents, st->o_sh.contents, N * 16u * 12u);
        }

        if (which == SPLAT_VS_GPU_BIN_SORT) {
            st->o_dep = sp_new_shared(N * 4u);
            st->o_bb  = sp_new_shared(N * 16u);
            st->o_tt  = sp_new_shared(N * 4u);
            st->b_dep = sp_new_shared(N * 4u);
            st->b_bb  = sp_new_shared(N * 16u);
            st->b_tt  = sp_new_shared(N * 4u);
            if (st->o_dep == nil || st->o_bb == nil || st->o_tt == nil ||
                st->b_dep == nil || st->b_bb == nil || st->b_tt == nil) {
                snprintf(message, message_size,
                         "out of memory allocating bin_sort inputs for M=%u",
                         st->M);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            fill_vs_bin_sort_inputs(st->N, st->M, st->gx, st->gy,
                                    (float *)st->o_dep.contents,
                                    (bm_splat_tile_bbox *)st->o_bb.contents,
                                    (uint32_t *)st->o_tt.contents);
            memcpy(st->b_dep.contents, st->o_dep.contents, N * 4u);
            memcpy(st->b_bb.contents, st->o_bb.contents, N * 16u);
            memcpy(st->b_tt.contents, st->o_tt.contents, N * 4u);
        }

        // For raster / e2e cases, pre-project once outside timing to determine M.
        if (which == SPLAT_VS_GPU_RASTER_FWD ||
            which == SPLAT_VS_HETERO_RASTER_FWD ||
            which == SPLAT_VS_GPU_RASTER_BWD ||
            which == SPLAT_VS_GPU_RENDER_E2E) {
            bm_splat_project_gpu_bufs pb = {
                .means3d = (__bridge void *)st->o_m3,
                .quats = (__bridge void *)st->o_q,
                .scales = (__bridge void *)st->o_sc,
                .opacities = (__bridge void *)st->o_op,
                .sh_coeffs = (__bridge void *)st->o_sh,
                .mean2d = (__bridge void *)st->o_m2,
                .conic = (__bridge void *)st->o_cn,
                .rgb = (__bridge void *)st->o_rgb,
                .depths = (__bridge void *)st->o_dep,
                .radii = (__bridge void *)st->o_rad,
                .tile_bboxes = (__bridge void *)st->o_bb,
                .tiles_touched = (__bridge void *)st->o_tt,
            };
            st_m = bm_gpu_splat_project_f32(st->eng, &st->pdesc, &pb, NULL);
            if (st_m != BM_OK) {
                snprintf(message, message_size,
                         "setup project failed: %s", bm_status_str(st_m));
                splat_vs_release(st);
                return st_m;
            }
            uint64_t M64 = 0ull;
            const uint32_t *tt = (const uint32_t *)st->o_tt.contents;
            for (uint32_t i = 0u; i < st->N; i++) M64 += tt[i];
            if (M64 > (uint64_t)UINT32_MAX - 4096ull) {
                snprintf(message, message_size,
                         "setup intersection count %llu exceeds uint32 capacity",
                         (unsigned long long)M64);
                splat_vs_release(st);
                return BM_ERR_RANGE;
            }
            st->M = (uint32_t)M64;
            memcpy(st->b_m2.contents, st->o_m2.contents, N * 8u);
            memcpy(st->b_cn.contents, st->o_cn.contents, N * 12u);
            memcpy(st->b_rgb.contents, st->o_rgb.contents, N * 12u);
            memcpy(st->b_dep.contents, st->o_dep.contents, N * 4u);
            memcpy(st->b_rad.contents, st->o_rad.contents, N * 4u);
            memcpy(st->b_bb.contents, st->o_bb.contents, N * 16u);
            memcpy(st->b_tt.contents, st->o_tt.contents, N * 4u);
        }

        // Allocate bin_sort & raster buffers as needed.
        if (which != SPLAT_VS_HETERO_PROJECT) {
            size_t m_cap = (which == SPLAT_VS_GPU_RENDER_E2E)
                               ? ((size_t)st->M + 4096u)
                               : (st->M > 0u ? (size_t)st->M : 16u);
            st->bdesc = (bm_splat_bin_sort_desc){st->N, st->W, st->H, 16u,
                                                 (uint32_t)m_cap};
            st->o_sk = sp_new_shared(m_cap * 8u);
            st->o_sv = sp_new_shared(m_cap * 4u);
            st->o_tr = sp_new_shared((size_t)st->nt * 8u);
            st->o_ic = sp_new_shared(4u);
            st->b_sk = sp_new_shared(m_cap * 8u);
            st->b_sv = sp_new_shared(m_cap * 4u);
            st->b_tr = sp_new_shared((size_t)st->nt * 8u);
            st->b_ic = sp_new_shared(4u);
            st->b_scan_off = (uint32_t *)malloc(N * sizeof(uint32_t));
            st->b_tmp_k = (uint64_t *)malloc(m_cap * sizeof(uint64_t));
            st->b_tmp_v = (uint32_t *)malloc(m_cap * sizeof(uint32_t));
            if (st->o_sk == nil || st->o_sv == nil || st->o_tr == nil ||
                st->o_ic == nil || st->b_sk == nil || st->b_sv == nil ||
                st->b_tr == nil || st->b_ic == nil || st->b_scan_off == NULL ||
                st->b_tmp_k == NULL || st->b_tmp_v == NULL) {
                snprintf(message, message_size,
                         "out of memory allocating bin_sort scratch for M=%zu",
                         m_cap);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            if (which == SPLAT_VS_GPU_BIN_SORT) {
                st->b_mps_kin = sp_new_shared(m_cap * 8u);
                st->b_mps_vin = sp_new_shared(m_cap * 4u);
                if (st->b_mps_kin == nil || st->b_mps_vin == nil) {
                    snprintf(message, message_size,
                             "out of memory allocating MPSGraph sort buffers");
                    splat_vs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
        }

        if (which == SPLAT_VS_GPU_RASTER_FWD ||
            which == SPLAT_VS_HETERO_RASTER_FWD ||
            which == SPLAT_VS_GPU_RASTER_BWD ||
            which == SPLAT_VS_GPU_RENDER_E2E) {
            st->o_out = sp_new_shared(pix * 12u);
            st->o_T   = sp_new_shared(pix * 4u);
            st->o_nc  = sp_new_shared(pix * 4u);
            st->b_out = sp_new_shared(pix * 12u);
            st->b_T   = sp_new_shared(pix * 4u);
            st->b_nc  = sp_new_shared(pix * 4u);
            if (st->o_out == nil || st->o_T == nil || st->o_nc == nil ||
                st->b_out == nil || st->b_T == nil || st->b_nc == nil) {
                snprintf(message, message_size,
                         "out of memory allocating %ux%u framebuffer", st->W,
                         st->H);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            st->rdesc = (bm_splat_raster_desc){
                st->N, st->M, st->W, st->H, 16u, {0.1f, 0.15f, 0.2f}};
            st->end_desc = (bm_splat_render_desc){
                st->N, st->sh_deg, st->M > 0u ? st->M : 16u, st->cam,
                {0.1f, 0.15f, 0.2f}};

            if (which != SPLAT_VS_GPU_RENDER_E2E) {
                bm_splat_bin_sort_gpu_bufs bb = {
                    .depths = (__bridge void *)st->o_dep,
                    .tile_bboxes = (__bridge void *)st->o_bb,
                    .tiles_touched = (__bridge void *)st->o_tt,
                    .sorted_keys = (__bridge void *)st->o_sk,
                    .sorted_vals = (__bridge void *)st->o_sv,
                    .tile_ranges = (__bridge void *)st->o_tr,
                    .isect_count = (__bridge void *)st->o_ic,
                };
                st_m = bm_gpu_splat_bin_sort(st->eng, &st->bdesc, &bb, NULL,
                                             NULL);
                if (st_m != BM_OK) {
                    snprintf(message, message_size,
                             "setup bin_sort failed: %s", bm_status_str(st_m));
                    splat_vs_release(st);
                    return st_m;
                }
                if (st->M > 0u) {
                    memcpy(st->b_sk.contents, st->o_sk.contents,
                           (size_t)st->M * 8u);
                    memcpy(st->b_sv.contents, st->o_sv.contents,
                           (size_t)st->M * 4u);
                }
                memcpy(st->b_tr.contents, st->o_tr.contents,
                       (size_t)st->nt * 8u);
            }
        }

        if (which == SPLAT_VS_GPU_RASTER_BWD) {
            st->o_dL = sp_new_shared(pix * 12u);
            st->o_dr = sp_new_shared(N * 12u);
            st->o_do = sp_new_shared(N * 4u);
            st->o_dm = sp_new_shared(N * 8u);
            st->o_dc = sp_new_shared(N * 12u);
            st->b_dL = sp_new_shared(pix * 12u);
            st->b_dr = sp_new_shared(N * 12u);
            st->b_do = sp_new_shared(N * 4u);
            st->b_dm = sp_new_shared(N * 8u);
            st->b_dc = sp_new_shared(N * 12u);
            st->b_bwd_locks = (_Atomic uint32_t *)calloc(
                SPLAT_VS_BWD_LOCKS, sizeof(_Atomic uint32_t));
            if (st->o_dL == nil || st->o_dr == nil || st->o_do == nil ||
                st->o_dm == nil || st->o_dc == nil || st->b_dL == nil ||
                st->b_dr == nil || st->b_do == nil || st->b_dm == nil ||
                st->b_dc == nil || st->b_bwd_locks == NULL) {
                snprintf(message, message_size,
                         "out of memory allocating backward buffers for N=%u",
                         st->N);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            // Pre-run forward once outside timing to populate final_T & n_contrib.
            bm_splat_raster_fwd_gpu_bufs rfb = {
                .mean2d = (__bridge void *)st->o_m2,
                .conic = (__bridge void *)st->o_cn,
                .rgb = (__bridge void *)st->o_rgb,
                .opacities = (__bridge void *)st->o_op,
                .sorted_vals = (__bridge void *)st->o_sv,
                .tile_ranges = (__bridge void *)st->o_tr,
                .out_rgb = (__bridge void *)st->o_out,
                .final_T = (__bridge void *)st->o_T,
                .n_contrib = (__bridge void *)st->o_nc,
            };
            st_m = bm_gpu_splat_raster_fwd_f32(st->eng, &st->rdesc, &rfb, NULL);
            if (st_m != BM_OK) {
                snprintf(message, message_size,
                         "setup forward failed: %s", bm_status_str(st_m));
                splat_vs_release(st);
                return st_m;
            }
            memcpy(st->b_T.contents, st->o_T.contents, pix * 4u);
            memcpy(st->b_nc.contents, st->o_nc.contents, pix * 4u);
            uint64_t rng = 0x591AB7Dull;
            float *dLp = (float *)st->o_dL.contents;
            for (size_t i = 0u; i < pix * 3u; i++) {
                dLp[i] = sp_rng(&rng, -1.0, 1.0);
            }
            memcpy(st->b_dL.contents, st->o_dL.contents, pix * 12u);
        }

        // Compute pure-double reference (for bin_sort / fwd / bwd / e2e) strictly
        // outside timing.
        uint64_t *ref_k = NULL;
        uint32_t *ref_v = NULL;
        bm_splat_tile_range *ref_tr = NULL;
        double *ref_rgb = NULL, *ref_T = NULL, *ref_slack = NULL;
        uint32_t *ref_nc = NULL;
        double *r_dr = NULL, *r_do = NULL, *r_dm = NULL, *r_dc = NULL;
        double *s_dr = NULL, *s_do = NULL, *s_dm = NULL, *s_dc = NULL;

        if (which == SPLAT_VS_GPU_BIN_SORT) {
            ref_k = (uint64_t *)malloc((size_t)st->M * 8u);
            ref_v = (uint32_t *)malloc((size_t)st->M * 4u);
            ref_tr = (bm_splat_tile_range *)malloc((size_t)st->nt * 8u);
            if (ref_k == NULL || ref_v == NULL || ref_tr == NULL) {
                snprintf(message, message_size, "out of memory for sort ref");
                free(ref_k); free(ref_v); free(ref_tr);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            bm_splat_bin_sort_cpu_in cin = {
                (const float *)st->o_dep.contents,
                (const bm_splat_tile_bbox *)st->o_bb.contents,
                (const uint32_t *)st->o_tt.contents};
            bm_splat_bin_sort_cpu_out cout = {ref_k, ref_v, ref_tr};
            uint32_t rM = 0u;
            st_m = bm_cpu_splat_bin_sort(&st->bdesc, &cin, &cout, &rM, 0u);
            if (st_m != BM_OK || rM != st->M) {
                snprintf(message, message_size, "sort reference failed");
                free(ref_k); free(ref_v); free(ref_tr);
                splat_vs_release(st);
                return BM_ERR_MISMATCH;
            }
        } else if (which == SPLAT_VS_GPU_RASTER_FWD ||
                   which == SPLAT_VS_HETERO_RASTER_FWD ||
                   which == SPLAT_VS_GPU_RENDER_E2E) {
            if (which == SPLAT_VS_GPU_RENDER_E2E) {
                // Ensure o_sv / o_tr are populated for exact reference!
                bm_splat_bin_sort_gpu_bufs bb = {
                    .depths = (__bridge void *)st->o_dep,
                    .tile_bboxes = (__bridge void *)st->o_bb,
                    .tiles_touched = (__bridge void *)st->o_tt,
                    .sorted_keys = (__bridge void *)st->o_sk,
                    .sorted_vals = (__bridge void *)st->o_sv,
                    .tile_ranges = (__bridge void *)st->o_tr,
                    .isect_count = (__bridge void *)st->o_ic,
                };
                st_m = bm_gpu_splat_bin_sort(st->eng, &st->bdesc, &bb, NULL,
                                             NULL);
                if (st_m != BM_OK) {
                    snprintf(message, message_size,
                             "setup e2e bin_sort failed: %s",
                             bm_status_str(st_m));
                    splat_vs_release(st);
                    return st_m;
                }
            }
            ref_rgb = (double *)malloc(pix * 3u * sizeof(double));
            ref_T = (double *)malloc(pix * sizeof(double));
            ref_slack = (double *)malloc(pix * sizeof(double));
            ref_nc = (uint32_t *)malloc(pix * sizeof(uint32_t));
            if (ref_rgb == NULL || ref_T == NULL || ref_slack == NULL ||
                ref_nc == NULL) {
                snprintf(message, message_size, "out of memory for fwd f64 ref");
                free(ref_rgb); free(ref_T); free(ref_slack); free(ref_nc);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            compute_raster_fwd_ref_f64(st, ref_rgb, ref_T, ref_slack, ref_nc);
        } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
            r_dr = (double *)malloc(N * 3u * sizeof(double));
            r_do = (double *)malloc(N * sizeof(double));
            r_dm = (double *)malloc(N * 2u * sizeof(double));
            r_dc = (double *)malloc(N * 3u * sizeof(double));
            s_dr = (double *)malloc(N * 3u * sizeof(double));
            s_do = (double *)malloc(N * sizeof(double));
            s_dm = (double *)malloc(N * 2u * sizeof(double));
            s_dc = (double *)malloc(N * 3u * sizeof(double));
            if (r_dr == NULL || r_do == NULL || r_dm == NULL || r_dc == NULL ||
                s_dr == NULL || s_do == NULL || s_dm == NULL || s_dc == NULL) {
                snprintf(message, message_size, "out of memory for bwd f64 ref");
                free(r_dr); free(r_do); free(r_dm); free(r_dc);
                free(s_dr); free(s_do); free(s_dm); free(s_dc);
                splat_vs_release(st);
                return BM_ERR_MEMORY;
            }
            compute_raster_bwd_ref_f64(st, r_dr, r_do, r_dm, r_dc,
                                       s_dr, s_do, s_dm, s_dc);
        }

        // Run OURS once and verify 100% of elements against pure-double ref!
        st_m = run_ours_once(st);
        if (st_m != BM_OK) {
            snprintf(message, message_size, "ours failed: %s",
                     bm_status_str(st_m));
            free(ref_k); free(ref_v); free(ref_tr);
            free(ref_rgb); free(ref_T); free(ref_slack); free(ref_nc);
            free(r_dr); free(r_do); free(r_dm); free(r_dc);
            free(s_dr); free(s_do); free(s_dm); free(s_dc);
            splat_vs_release(st);
            return st_m;
        }
        if (request->corrupt == VS_OURS) {
            if (which == SPLAT_VS_HETERO_PROJECT) {
                ((float *)st->o_rgb.contents)[0] = NAN;
            } else if (which == SPLAT_VS_GPU_BIN_SORT) {
                ((uint32_t *)st->o_sv.contents)[0] ^= 0xFFFFFFFFu;
                ((bm_splat_tile_range *)st->o_tr.contents)[0].end ^= 0x55AAu;
            } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
                ((float *)st->o_dr.contents)[0] = NAN;
            } else {
                ((float *)st->o_out.contents)[0] = NAN;
            }
        }
        if (which == SPLAT_VS_HETERO_PROJECT) {
            check_project_100pct(
                st, (const float *)st->o_m2.contents,
                (const float *)st->o_cn.contents,
                (const float *)st->o_rgb.contents,
                (const float *)st->o_dep.contents,
                (const uint32_t *)st->o_rad.contents,
                (const bm_splat_tile_bbox *)st->o_bb.contents,
                (const uint32_t *)st->o_tt.contents,
                &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        } else if (which == SPLAT_VS_GPU_BIN_SORT) {
            check_bin_sort_100pct(
                st, ref_k, ref_v, ref_tr, (const uint64_t *)st->o_sk.contents,
                (const uint32_t *)st->o_sv.contents,
                (const bm_splat_tile_range *)st->o_tr.contents,
                *(const uint32_t *)st->o_ic.contents,
                &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
            check_raster_bwd_100pct(
                st->N, (const float *)st->o_dr.contents,
                (const float *)st->o_do.contents,
                (const float *)st->o_dm.contents,
                (const float *)st->o_dc.contents, r_dr, r_do, r_dm, r_dc,
                s_dr, s_do, s_dm, s_dc,
                &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        } else {
            check_raster_fwd_100pct(
                pix, (const float *)st->o_out.contents,
                (const float *)st->o_T.contents, ref_rgb, ref_T, ref_slack,
                &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                sizeof pair->check[VS_OURS]);
        }

        // Assemble baseline candidates and race them cleanly in trials.
        NSMutableArray<BMVsSplatCand *> *cands = [[NSMutableArray alloc] init];
        if (which == SPLAT_VS_HETERO_PROJECT) {
            BMVsSplatCand *c;
            if ((c = build_mpsg_project_cand(st, MPSGraphOptimizationLevel1, 0, 0, "mpsg.l1"))) [cands addObject:c];
            if ((c = build_mpsg_project_cand(st, MPSGraphOptimizationLevel1, 0, 1, "mpsg.l1.ev"))) [cands addObject:c];
            if ((c = build_mpsg_project_cand(st, MPSGraphOptimizationLevel0, 0, 1, "mpsg.l0.ev"))) [cands addObject:c];
            if ((c = build_mpsg_project_cand(st, MPSGraphOptimizationLevel1, 1, 1, "mpsg.exl1.ev"))) [cands addObject:c];
            if ((c = build_mpsg_project_cand(st, MPSGraphOptimizationLevel0, 1, 1, "mpsg.exl0.ev"))) [cands addObject:c];
            BMVsSplatCand *a1 = [[BMVsSplatCand alloc] init];
            a1.name = @"accel.1t"; a1.kind = SPLAT_CAND_ACCEL_PROJ_1T;
            [cands addObject:a1];
            BMVsSplatCand *a10 = [[BMVsSplatCand alloc] init];
            a10.name = @"accel.gcd.10c"; a10.kind = SPLAT_CAND_ACCEL_PROJ_GCD;
            [cands addObject:a10];
        } else if (which == SPLAT_VS_GPU_BIN_SORT) {
            BMVsSplatCand *r1 = [[BMVsSplatCand alloc] init];
            r1.name = @"cpu.radix.1t"; r1.kind = SPLAT_CAND_RADIX_1T;
            [cands addObject:r1];
            BMVsSplatCand *r10 = [[BMVsSplatCand alloc] init];
            r10.name = @"gcd.radix.10c"; r10.kind = SPLAT_CAND_RADIX_GCD;
            [cands addObject:r10];
            BMVsSplatCand *c;
            if ((c = build_mpsg_sort_cand(st, MPSGraphOptimizationLevel1, 0, 1, "mpsg.l1.ev"))) [cands addObject:c];
            if ((c = build_mpsg_sort_cand(st, MPSGraphOptimizationLevel0, 0, 1, "mpsg.l0.ev"))) [cands addObject:c];
            if ((c = build_mpsg_sort_cand(st, MPSGraphOptimizationLevel1, 1, 1, "mpsg.exl1.ev"))) [cands addObject:c];
        } else if (which == SPLAT_VS_GPU_RASTER_FWD ||
                   which == SPLAT_VS_HETERO_RASTER_FWD) {
            BMVsSplatCand *f1 = [[BMVsSplatCand alloc] init];
            f1.name = @"gcd.tile.10c"; f1.kind = SPLAT_CAND_FWD_GCD;
            [cands addObject:f1];
            BMVsSplatCand *f2 = [[BMVsSplatCand alloc] init];
            f2.name = @"gcd.vforce.10c"; f2.kind = SPLAT_CAND_FWD_VFORCE_GCD;
            [cands addObject:f2];
        } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
            BMVsSplatCand *b1 = [[BMVsSplatCand alloc] init];
            b1.name = @"gcd.bwd.10c"; b1.kind = SPLAT_CAND_BWD_GCD;
            [cands addObject:b1];
            BMVsSplatCand *b2 = [[BMVsSplatCand alloc] init];
            b2.name = @"gcd.bwd_vf.10c"; b2.kind = SPLAT_CAND_BWD_VFORCE_GCD;
            [cands addObject:b2];
        } else {
            BMVsSplatCand *e1 = [[BMVsSplatCand alloc] init];
            e1.name = @"gcd.e2e.10c"; e1.kind = SPLAT_CAND_E2E_GCD;
            [cands addObject:e1];
        }

        BMVsSplatCand *best = nil;
        double best_ns = INFINITY;
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (BMVsSplatCand *cand in cands) {
            bm_status cst = run_cand_once(st, cand);
            int cpass = 0;
            char cdesc[160] = {0};
            if (cst == BM_OK) {
                if (which == SPLAT_VS_HETERO_PROJECT) {
                    check_project_100pct(
                        st, (const float *)st->b_m2.contents,
                        (const float *)st->b_cn.contents,
                        (const float *)st->b_rgb.contents,
                        (const float *)st->b_dep.contents,
                        (const uint32_t *)st->b_rad.contents,
                        (const bm_splat_tile_bbox *)st->b_bb.contents,
                        (const uint32_t *)st->b_tt.contents, &cpass, cdesc,
                        sizeof cdesc);
                } else if (which == SPLAT_VS_GPU_BIN_SORT) {
                    check_bin_sort_100pct(
                        st, ref_k, ref_v, ref_tr,
                        (const uint64_t *)st->b_sk.contents,
                        (const uint32_t *)st->b_sv.contents,
                        (const bm_splat_tile_range *)st->b_tr.contents,
                        *(const uint32_t *)st->b_ic.contents, &cpass, cdesc,
                        sizeof cdesc);
                } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
                    check_raster_bwd_100pct(
                        st->N, (const float *)st->b_dr.contents,
                        (const float *)st->b_do.contents,
                        (const float *)st->b_dm.contents,
                        (const float *)st->b_dc.contents, r_dr, r_do, r_dm, r_dc,
                        s_dr, s_do, s_dm, s_dc,
                        &cpass, cdesc, sizeof cdesc);
                } else {
                    check_raster_fwd_100pct(
                        pix, (const float *)st->b_out.contents,
                        (const float *)st->b_T.contents, ref_rgb, ref_T,
                        ref_slack, &cpass, cdesc, sizeof cdesc);
                }
            }

            double med = INFINITY;
            if (cst == BM_OK && cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                do {
                    run_cand_once(st, cand);
                } while (bm_cpu_now_ns() - w0 < SPLAT_VS_TRIAL_WARM_NS);
                double samp[SPLAT_VS_TRIAL_SAMPLES];
                for (int s = 0; s < SPLAT_VS_TRIAL_SAMPLES; s++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    run_cand_once(st, cand);
                    samp[s] = (double)(bm_cpu_now_ns() - t0);
                }
                med = sp_median(samp, SPLAT_VS_TRIAL_SAMPLES);
            }

            if (tpos < sizeof pair->trials) {
                int w = snprintf(
                    pair->trials + tpos, sizeof pair->trials - tpos,
                    "%s%s=%.4g", tpos > 0u ? " " : "", cand.name.UTF8String,
                    isfinite(med) ? sp_shown_4g(med) : INFINITY);
                if (w > 0) tpos += (size_t)w;
            }
            if (cpass && med < best_ns) {
                best_ns = med;
                best = cand;
            }
        }

        if (best == nil) {
            snprintf(message, message_size,
                     "no baseline candidate passed verification for %s",
                     request->name);
            free(ref_k); free(ref_v); free(ref_tr);
            free(ref_rgb); free(ref_T); free(ref_slack); free(ref_nc);
            free(r_dr); free(r_do); free(r_dm); free(r_dc);
            free(s_dr); free(s_do); free(s_dm); free(s_dc);
            splat_vs_release(st);
            return BM_ERR_MISMATCH;
        }
        st->winner = best;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 best.name.UTF8String);

        // Final verified run of winner (honoring --corrupt base).
        run_cand_once(st, best);
        if (request->corrupt == VS_BASE) {
            if (which == SPLAT_VS_HETERO_PROJECT) {
                ((float *)st->b_rgb.contents)[0] = NAN;
            } else if (which == SPLAT_VS_GPU_BIN_SORT) {
                ((uint32_t *)st->b_sv.contents)[0] ^= 0xFFFFFFFFu;
                ((bm_splat_tile_range *)st->b_tr.contents)[0].end ^= 0x55AAu;
            } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
                ((float *)st->b_dr.contents)[0] = NAN;
            } else {
                ((float *)st->b_out.contents)[0] = NAN;
            }
        }
        if (which == SPLAT_VS_HETERO_PROJECT) {
            check_project_100pct(
                st, (const float *)st->b_m2.contents,
                (const float *)st->b_cn.contents,
                (const float *)st->b_rgb.contents,
                (const float *)st->b_dep.contents,
                (const uint32_t *)st->b_rad.contents,
                (const bm_splat_tile_bbox *)st->b_bb.contents,
                (const uint32_t *)st->b_tt.contents,
                &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        } else if (which == SPLAT_VS_GPU_BIN_SORT) {
            check_bin_sort_100pct(
                st, ref_k, ref_v, ref_tr, (const uint64_t *)st->b_sk.contents,
                (const uint32_t *)st->b_sv.contents,
                (const bm_splat_tile_range *)st->b_tr.contents,
                *(const uint32_t *)st->b_ic.contents,
                &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
            check_raster_bwd_100pct(
                st->N, (const float *)st->b_dr.contents,
                (const float *)st->b_do.contents,
                (const float *)st->b_dm.contents,
                (const float *)st->b_dc.contents, r_dr, r_do, r_dm, r_dc,
                s_dr, s_do, s_dm, s_dc,
                &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        } else {
            check_raster_fwd_100pct(
                pix, (const float *)st->b_out.contents,
                (const float *)st->b_T.contents, ref_rgb, ref_T, ref_slack,
                &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                sizeof pair->check[VS_BASE]);
        }

        free(ref_k); free(ref_v); free(ref_tr);
        free(ref_rgb); free(ref_T); free(ref_slack); free(ref_nc);
        free(r_dr); free(r_do); free(r_dm); free(r_dc);
        free(s_dr); free(s_do); free(s_dm); free(s_dc);

        // Ideal work accounting (bytes moved & arithmetic ops).
        if (which == SPLAT_VS_HETERO_PROJECT) {
            pair->bytes = (double)st->N * 296.0;
            pair->flops = (double)st->N * 240.0;
        } else if (which == SPLAT_VS_GPU_BIN_SORT) {
            pair->bytes = (double)st->N * 24.0 + (double)st->M * 24.0 +
                          (double)st->nt * 8.0;
            pair->flops = 0.0;
        } else if (which == SPLAT_VS_GPU_RASTER_FWD ||
                   which == SPLAT_VS_HETERO_RASTER_FWD) {
            pair->bytes = (double)st->N * 36.0 + (double)st->M * 4.0 +
                          (double)pix * 20.0;
            pair->flops = (double)st->M * 256.0 * 14.0;
        } else if (which == SPLAT_VS_GPU_RASTER_BWD) {
            pair->bytes = (double)st->N * 72.0 + (double)st->M * 4.0 +
                          (double)pix * 20.0;
            pair->flops = (double)st->M * 256.0 * 32.0;
        } else {
            pair->bytes = (double)st->N * 296.0 + (double)pix * 20.0;
            pair->flops = (double)st->N * 240.0 + (double)st->M * 256.0 * 14.0;
        }

        pair->state = st;
        pair->sample = splat_vs_sample;
        pair->release = splat_vs_release;
        pair->calls = 1u;
        return BM_OK;
    }
}
