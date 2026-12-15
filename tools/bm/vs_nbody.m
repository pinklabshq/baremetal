// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/nbody.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define NB_VS_PI 3.14159265358979323846264338327950288
#define NB_VS_TRIAL_SAMPLES 5
#define NB_VS_TRIAL_WARM_NS 10000000ull
#define NB_VS_SPIN_TIMEOUT_NS 20000000000ull
#define NB_VS_CPU_PARTS 10u

typedef enum nb_vs_case {
    NB_VS_GPU_DIRECT_F32 = 0,
    NB_VS_HETERO_DIRECT_F32 = 1,
    NB_VS_CPU_DIRECT_F64 = 2,
    NB_VS_GPU_VERLET_F32 = 3,
    NB_VS_GPU_LJ_F32 = 4,
    NB_VS_HETERO_LJ_F32 = 5,
} nb_vs_case;

typedef enum nb_cand_kind {
    NB_CAND_MPSG_DIRECT = 0,
    NB_CAND_MPSG_VERLET = 1,
    NB_CAND_MPSG_LJ = 2,
    NB_CAND_VFORCE_F32 = 3,
    NB_CAND_VFORCE_F64 = 4,
    NB_CAND_VFORCE_VERLET = 5,
    NB_CAND_ACCEL_LJ = 6,
} nb_cand_kind;

static id<MTLDevice> g_nb_dev;
static id<MTLCommandQueue> g_nb_queue;
static id<MTLSharedEvent> g_nb_ev;
static uint64_t g_nb_sig;

static bm_status open_nb_metal(char *message, size_t message_size)
{
    if (g_nb_dev != nil) {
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
    g_nb_dev = dev;
    g_nb_queue = q;
    g_nb_ev = ev;
    return BM_OK;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * 0x1.0p-53;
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

static id<MTLBuffer> new_shared(size_t bytes)
{
    return [g_nb_dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                 options:MTLResourceStorageModeShared];
}

static bm_status wait_cb(id<MTLCommandBuffer> cb, int use_event,
                         double *gpu_ns_out)
{
    if (use_event && gpu_ns_out == NULL) {
        uint64_t sig = ++g_nb_sig;
        [cb encodeSignalEvent:g_nb_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_nb_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > NB_VS_SPIN_TIMEOUT_NS) {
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

static void fill_plummer_f32(bm_nbody_vec4f *p, uint32_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double u = 0.05 + 0.90 * rng_u01(&s);
        double r = 1.0 / sqrt(pow(u, -2.0 / 3.0) - 1.0);
        if (r > 5.0) r = 5.0 * rng_u01(&s);
        double z = 2.0 * rng_u01(&s) - 1.0;
        double phi = 2.0 * NB_VS_PI * rng_u01(&s);
        double sq = sqrt(fmax(0.0, 1.0 - z * z));
        double m = (0.5 + rng_u01(&s)) / (double)n;
        p[i] = (bm_nbody_vec4f){(float)(r * sq * cos(phi)),
                                (float)(r * sq * sin(phi)), (float)(r * z),
                                (float)m};
    }
}

static void fill_plummer_f64(bm_nbody_vec4d *p, uint32_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double u = 0.05 + 0.90 * rng_u01(&s);
        double r = 1.0 / sqrt(pow(u, -2.0 / 3.0) - 1.0);
        if (r > 5.0) r = 5.0 * rng_u01(&s);
        double z = 2.0 * rng_u01(&s) - 1.0;
        double phi = 2.0 * NB_VS_PI * rng_u01(&s);
        double sq = sqrt(fmax(0.0, 1.0 - z * z));
        double m = (0.5 + rng_u01(&s)) / (double)n;
        p[i] = (bm_nbody_vec4d){r * sq * cos(phi), r * sq * sin(phi), r * z, m};
    }
}

static void fill_lj_liquid_f32(bm_nbody_vec4f *p, uint32_t n, float L,
                               uint64_t seed)
{
    uint64_t s = seed;
    uint32_t side = 1u;
    while (side * side * side < n) {
        side++;
    }
    double step = (double)L / (double)side;
    double jit = fmin(0.11, 0.12 * step);
    uint32_t idx = 0u;
    for (uint32_t gz = 0u; gz < side && idx < n; gz++) {
        for (uint32_t gy = 0u; gy < side && idx < n; gy++) {
            for (uint32_t gx = 0u; gx < side && idx < n; gx++) {
                double x = ((double)gx + 0.5) * step +
                           (2.0 * rng_u01(&s) - 1.0) * jit;
                double y = ((double)gy + 0.5) * step +
                           (2.0 * rng_u01(&s) - 1.0) * jit;
                double z = ((double)gz + 0.5) * step +
                           (2.0 * rng_u01(&s) - 1.0) * jit;
                p[idx++] = (bm_nbody_vec4f){(float)x, (float)y, (float)z, 1.0f};
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate Object & Benchmark State
// ---------------------------------------------------------------------------

@interface BMVsNbodyCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic, assign) nb_cand_kind kind;
@property(nonatomic, assign) int isCpu;
@property(nonatomic, assign) int useExec;
@property(nonatomic, assign) int useEvent;
@property(nonatomic, assign) uint32_t tileB;

// Primary (full-chunk) MPSGraph
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSArray<NSDictionary *> *chunkFeeds;
@property(nonatomic, strong) NSArray<NSDictionary *> *chunkResults;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execIn;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execOut;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *chunkOutFBufs;
@property(nonatomic, strong) NSArray<id<MTLBuffer>> *chunkOutUBufs;

// Optional tail chunk graph (when N % B != 0)
@property(nonatomic, strong) MPSGraph *tailGraph;
@property(nonatomic, strong) MPSGraphExecutable *tailExec;
@property(nonatomic, strong) NSDictionary *tailFeeds;
@property(nonatomic, strong) NSDictionary *tailResults;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *tailExecIn;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *tailExecOut;
@property(nonatomic, strong) id<MTLBuffer> tailOutFBuf;
@property(nonatomic, strong) id<MTLBuffer> tailOutUBuf;

// Verlet auxiliary graphs (kick_drift and kick2) & prebuilt per-step bindings
@property(nonatomic, strong) MPSGraph *kdGraph;
@property(nonatomic, strong) MPSGraphExecutable *kdExec;
@property(nonatomic, strong) MPSGraph *k2Graph;
@property(nonatomic, strong) MPSGraphExecutable *k2Exec;
@property(nonatomic, strong) NSArray *verletKdIn;
@property(nonatomic, strong) NSArray *verletKdOut;
@property(nonatomic, strong) NSArray *verletFIn;
@property(nonatomic, strong) NSArray *verletFOut;
@property(nonatomic, strong) NSArray *verletK2In;
@property(nonatomic, strong) NSArray *verletK2Out;
@end

@implementation BMVsNbodyCand
@end

typedef struct nb_vs_state {
    nb_vs_case which;
    uint32_t n;
    uint32_t n_steps;
    float G;
    float eps;
    float dt;
    float box_L;

    bm_nbody_direct_desc direct_desc;
    bm_nbody_verlet_desc verlet_desc;
    bm_nbody_lj_desc lj_desc;

    bm_gpu_nbody *eng;
    int ours_use_event;
    int is_hetero;
    int is_cpu_case;

    // Ours Metal buffers
    id<MTLBuffer> o_pos;
    id<MTLBuffer> o_vel;
    id<MTLBuffer> o_acc_in;
    id<MTLBuffer> o_pos_out;
    id<MTLBuffer> o_vel_out;
    id<MTLBuffer> o_out;
    id<MTLBuffer> o_thermo;
    bm_nbody_lj_thermo o_thermo_host;

    // Base Metal buffers (MPSGraph [N, 3] + [N])
    id<MTLBuffer> b_x;
    id<MTLBuffer> b_m;
    id<MTLBuffer> b_v;
    id<MTLBuffer> b_a0;
    id<MTLBuffer> b_x_pp[2];
    id<MTLBuffer> b_v_pp[2];
    id<MTLBuffer> b_a_cur;
    id<MTLBuffer> b_out;
    id<MTLBuffer> b_lj_cell_x;
    id<MTLBuffer> b_lj_cell_mask;
    id<MTLBuffer> b_lj_cell_f;
    id<MTLBuffer> b_lj_cell_u;

    // CPU FP64 buffers
    bm_nbody_vec4d *o_pos64;
    bm_nbody_vec4d *o_out64;
    double *b_sx64, *b_sy64, *b_sz64, *b_sm64;
    bm_nbody_vec4d *b_out64;
    double *b_scratch64; // Per-thread scratch for 10-core vForce FP64

    // CPU FP32 Accelerate buffers (preallocated outside timing!)
    float *b_sx32, *b_sy32, *b_sz32, *b_sm32;
    bm_nbody_vec4f *b_pos32;
    bm_nbody_vec4f *b_vel32;
    bm_nbody_vec4f *b_a032;
    bm_nbody_vec4f *b_pout32;
    bm_nbody_vec4f *b_vout32;
    bm_nbody_vec4f *b_out32;
    float *b_scratch32;
    bm_nbody_lj_thermo b_thermo_host;

    // Preallocated CPU LJ cell-list scratch for Accelerate baseline
    uint32_t lj_nx, lj_ny, lj_nz, lj_ncells;
    uint32_t lj_max_per_cell;
    uint32_t *b_lj_pcell;
    uint32_t *b_lj_hist;
    uint32_t *b_lj_cstart;
    uint32_t *b_lj_sorig;
    bm_nbody_vec4f *b_lj_spos;
    uint32_t *b_lj_cidx_map; // [ncells * M_c] orig index for MPSGraph LJ
    float *b_lj_th_scratch;  // 10 * 4096 scratch floats per thread

    BMVsNbodyCand *winner;
    double base_gpu_ns;
    double ours_gpu_ns;
} nb_vs_state;

typedef struct nb_vs_ref {
    bm_nbody_vec4d *out0;
    bm_nbody_vec4d *out1;
    double *cond0;
    double *cond1;
    bm_nbody_lj_thermo thermo;
} nb_vs_ref;

static void ref_free(nb_vs_ref *r)
{
    free(r->out0);
    free(r->out1);
    free(r->cond0);
    free(r->cond1);
    memset(r, 0, sizeof *r);
}

static void nb_vs_release(void *ptr)
{
    nb_vs_state *st = (nb_vs_state *)ptr;
    if (!st) {
        return;
    }
    @autoreleasepool {
        bm_gpu_nbody_free(st->eng);
        st->o_pos = nil;
        st->o_vel = nil;
        st->o_acc_in = nil;
        st->o_pos_out = nil;
        st->o_vel_out = nil;
        st->o_out = nil;
        st->o_thermo = nil;
        st->b_x = nil;
        st->b_m = nil;
        st->b_v = nil;
        st->b_a0 = nil;
        st->b_x_pp[0] = nil;
        st->b_x_pp[1] = nil;
        st->b_v_pp[0] = nil;
        st->b_v_pp[1] = nil;
        st->b_a_cur = nil;
        st->b_out = nil;
        st->b_lj_cell_x = nil;
        st->b_lj_cell_mask = nil;
        st->b_lj_cell_f = nil;
        st->b_lj_cell_u = nil;
        st->winner = nil;
    }
    free(st->o_pos64);
    free(st->o_out64);
    free(st->b_sx64);
    free(st->b_sy64);
    free(st->b_sz64);
    free(st->b_sm64);
    free(st->b_out64);
    free(st->b_scratch64);
    free(st->b_sx32);
    free(st->b_sy32);
    free(st->b_sz32);
    free(st->b_sm32);
    free(st->b_pos32);
    free(st->b_vel32);
    free(st->b_a032);
    free(st->b_pout32);
    free(st->b_vout32);
    free(st->b_out32);
    free(st->b_scratch32);
    free(st->b_lj_pcell);
    free(st->b_lj_hist);
    free(st->b_lj_cstart);
    free(st->b_lj_sorig);
    free(st->b_lj_spos);
    free(st->b_lj_cidx_map);
    free(st->b_lj_th_scratch);
    free(st);
}

// ---------------------------------------------------------------------------
// Independent 10-Core Pure-Double References (100% Particle Verification)
// ---------------------------------------------------------------------------

static bm_status build_direct_f32_ref(const nb_vs_state *st, nb_vs_ref *ref)
{
    uint32_t n = st->n;
    ref->out0 = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    ref->cond0 = malloc((size_t)n * sizeof(double));
    if (!ref->out0 || !ref->cond0) {
        return BM_ERR_MEMORY;
    }
    const bm_nbody_vec4f *pos = (const bm_nbody_vec4f *)st->o_pos.contents;
    double *sx = malloc((size_t)n * sizeof(double));
    double *sy = malloc((size_t)n * sizeof(double));
    double *sz = malloc((size_t)n * sizeof(double));
    double *sm = malloc((size_t)n * sizeof(double));
    if (!sx || !sy || !sz || !sm) {
        free(sx); free(sy); free(sz); free(sm);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) {
        sx[i] = pos[i].x; sy[i] = pos[i].y; sz[i] = pos[i].z; sm[i] = pos[i].w;
    }
    double G = (double)st->G;
    double eps2 = (double)st->eps * (double)st->eps;
    bm_nbody_vec4d *out = ref->out0;
    double *cond = ref->cond0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            double xi = sx[i], yi = sy[i], zi = sz[i];
            double ax = 0.0, ay = 0.0, az = 0.0, ca = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double dx = sx[j] - xi;
                double dy = sy[j] - yi;
                double dz = sz[j] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + eps2;
                double inv = 1.0 / sqrt(r2);
                double s = sm[j] * inv * inv * inv;
                ax += dx * s;
                ay += dy * s;
                az += dz * s;
                ca += fabs(G) * (fabs(dx) + fabs(dy) + fabs(dz)) * fabs(s);
            }
            out[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az, 0.0};
            cond[i] = ca;
        }
    });
    free(sx); free(sy); free(sz); free(sm);
    return BM_OK;
}

static bm_status build_direct_f64_ref(const nb_vs_state *st, nb_vs_ref *ref)
{
    uint32_t n = st->n;
    ref->out0 = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    ref->cond0 = malloc((size_t)n * sizeof(double));
    if (!ref->out0 || !ref->cond0) {
        return BM_ERR_MEMORY;
    }
    const double *sx = st->b_sx64, *sy = st->b_sy64, *sz = st->b_sz64,
                 *sm = st->b_sm64;
    double G = st->direct_desc.G;
    double eps2 = st->direct_desc.eps * st->direct_desc.eps;
    bm_nbody_vec4d *out = ref->out0;
    double *cond = ref->cond0;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            double xi = sx[i], yi = sy[i], zi = sz[i];
            double ax = 0.0, ay = 0.0, az = 0.0, ca = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double dx = sx[j] - xi;
                double dy = sy[j] - yi;
                double dz = sz[j] - zi;
                double r2 = dx * dx + dy * dy + dz * dz + eps2;
                double inv = 1.0 / sqrt(r2);
                double s = sm[j] * inv * inv * inv;
                ax += dx * s;
                ay += dy * s;
                az += dz * s;
                ca += fabs(G) * (fabs(dx) + fabs(dy) + fabs(dz)) * fabs(s);
            }
            out[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az, 0.0};
            cond[i] = ca;
        }
    });
    return BM_OK;
}

static bm_status build_verlet_f32_ref(const nb_vs_state *st, nb_vs_ref *ref)
{
    uint32_t n = st->n;
    ref->out0 = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    ref->out1 = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *acc = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    if (!ref->out0 || !ref->out1 || !acc) {
        free(acc);
        return BM_ERR_MEMORY;
    }
    const bm_nbody_vec4f *pi = (const bm_nbody_vec4f *)st->o_pos.contents;
    const bm_nbody_vec4f *vi = (const bm_nbody_vec4f *)st->o_vel.contents;
    const bm_nbody_vec4f *ai = (const bm_nbody_vec4f *)st->o_acc_in.contents;
    for (uint32_t i = 0u; i < n; i++) {
        ref->out0[i] = (bm_nbody_vec4d){pi[i].x, pi[i].y, pi[i].z, pi[i].w};
        ref->out1[i] = (bm_nbody_vec4d){vi[i].x, vi[i].y, vi[i].z, 0.0};
        acc[i] = (bm_nbody_vec4d){ai[i].x, ai[i].y, ai[i].z, 0.0};
    }

    double G = (double)st->G;
    double eps2 = (double)st->eps * (double)st->eps;
    double dt = (double)st->dt;
    double hdt = 0.5 * dt;
    bm_nbody_vec4d *pos = ref->out0;
    bm_nbody_vec4d *vel = ref->out1;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t step = 0u; step < st->n_steps; step++) {
        for (uint32_t i = 0u; i < n; i++) {
            vel[i].x += hdt * acc[i].x;
            vel[i].y += hdt * acc[i].y;
            vel[i].z += hdt * acc[i].z;
            pos[i].x += dt * vel[i].x;
            pos[i].y += dt * vel[i].y;
            pos[i].z += dt * vel[i].z;
        }
        dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
            uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
            uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
            for (uint32_t i = i0; i < i1; i++) {
                double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
                double ax = 0.0, ay = 0.0, az = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    double dx = pos[j].x - xi;
                    double dy = pos[j].y - yi;
                    double dz = pos[j].z - zi;
                    double r2 = dx * dx + dy * dy + dz * dz + eps2;
                    double inv = 1.0 / sqrt(r2);
                    double s = pos[j].w * inv * inv * inv;
                    ax += dx * s;
                    ay += dy * s;
                    az += dz * s;
                }
                acc[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az, 0.0};
            }
        });
        for (uint32_t i = 0u; i < n; i++) {
            vel[i].x += hdt * acc[i].x;
            vel[i].y += hdt * acc[i].y;
            vel[i].z += hdt * acc[i].z;
        }
    }
    free(acc);
    return BM_OK;
}

static inline double vs_wrap_d(double x, double L)
{
    double w = x - L * floor(x / L);
    if (w >= L || w < 0.0) w = 0.0;
    return w;
}

static inline double vs_min_img_d(double d, double L)
{
    double h = 0.5 * L;
    if (d > h) d -= L;
    else if (d < -h) d += L;
    return d;
}

// Independent pure-double 27-neighbor periodic cell-list LJ 12-6 reference
static bm_status build_lj_f32_ref(const nb_vs_state *st, nb_vs_ref *ref)
{
    uint32_t n = st->n;
    ref->out0 = malloc((size_t)n * sizeof(bm_nbody_vec4d));
    ref->cond0 = malloc((size_t)n * sizeof(double));
    ref->cond1 = malloc((size_t)n * sizeof(double));
    if (!ref->out0 || !ref->cond0 || !ref->cond1) {
        return BM_ERR_MEMORY;
    }
    const bm_nbody_vec4f *pos = (const bm_nbody_vec4f *)st->o_pos.contents;
    double L = (double)st->box_L;
    double rc = 2.5;
    double rc2 = rc * rc;
    uint32_t nc = (uint32_t)floor(L / rc);
    if (nc < 1u) nc = 1u;
    uint32_t ncells = nc * nc * nc;
    uint32_t *cstart = calloc((size_t)ncells + 1u, sizeof(uint32_t));
    uint32_t *ccur = calloc((size_t)ncells, sizeof(uint32_t));
    uint32_t *pcell = malloc((size_t)n * sizeof(uint32_t));
    uint32_t *sorig = malloc((size_t)n * sizeof(uint32_t));
    double *wx = malloc((size_t)n * sizeof(double));
    double *wy = malloc((size_t)n * sizeof(double));
    double *wz = malloc((size_t)n * sizeof(double));
    if (!cstart || !ccur || !pcell || !sorig || !wx || !wy || !wz) {
        free(cstart); free(ccur); free(pcell); free(sorig);
        free(wx); free(wy); free(wz);
        return BM_ERR_MEMORY;
    }
    for (uint32_t i = 0u; i < n; i++) {
        double x = vs_wrap_d(pos[i].x, L);
        double y = vs_wrap_d(pos[i].y, L);
        double z = vs_wrap_d(pos[i].z, L);
        uint32_t cx = (uint32_t)fmin((double)(nc - 1u), floor(x / L * nc));
        uint32_t cy = (uint32_t)fmin((double)(nc - 1u), floor(y / L * nc));
        uint32_t cz = (uint32_t)fmin((double)(nc - 1u), floor(z / L * nc));
        uint32_t cid = (cz * nc + cy) * nc + cx;
        pcell[i] = cid;
        ccur[cid]++;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        cstart[c] = acc;
        uint32_t cnt = ccur[c];
        ccur[c] = acc;
        acc += cnt;
    }
    cstart[ncells] = acc;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t dst = ccur[pcell[i]]++;
        wx[dst] = vs_wrap_d(pos[i].x, L);
        wy[dst] = vs_wrap_d(pos[i].y, L);
        wz[dst] = vs_wrap_d(pos[i].z, L);
        sorig[dst] = i;
    }

    double sr_c = 1.0 / rc;
    double sr6_c = pow(sr_c, 6.0);
    double sr12_c = sr6_c * sr6_c;
    double vc = 4.0 * (sr12_c - sr6_c);
    double fc = 24.0 * (2.0 * sr12_c - sr6_c) / rc;

    bm_nbody_lj_thermo pth[NB_VS_CPU_PARTS];
    memset(pth, 0, sizeof pth);
    bm_nbody_lj_thermo *pth_ptr = pth;
    bm_nbody_vec4d *out = ref->out0;
    double *cond_f = ref->cond0;
    double *cond_u = ref->cond1;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t c0 = (uint32_t)(((uint64_t)ncells * p) / NB_VS_CPU_PARTS);
        uint32_t c1 = (uint32_t)(((uint64_t)ncells * (p + 1u)) / NB_VS_CPU_PARTS);
        int lo = (nc >= 3u) ? -1 : 0;
        int hi = (nc >= 3u) ? 1 : (int)nc - 1;
        double u_t = 0.0, w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0,
               w5 = 0.0;
        for (uint32_t cid = c0; cid < c1; cid++) {
            uint32_t s0 = cstart[cid], s1 = cstart[cid + 1u];
            if (s0 >= s1) continue;
            uint32_t cz = cid / (nc * nc);
            uint32_t rem = cid - cz * nc * nc;
            uint32_t cy = rem / nc;
            uint32_t cx = rem - cy * nc;
            for (uint32_t s = s0; s < s1; s++) {
                double xi = wx[s], yi = wy[s], zi = wz[s];
                double fx = 0.0, fy = 0.0, fz = 0.0, up = 0.0;
                double cf = 0.0, cu = 0.0;
                for (int dz = lo; dz <= hi; dz++) {
                    uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nc) % (int)nc);
                    for (int dy = lo; dy <= hi; dy++) {
                        uint32_t ncy =
                            (uint32_t)(((int)cy + dy + (int)nc) % (int)nc);
                        for (int dx = lo; dx <= hi; dx++) {
                            uint32_t ncx =
                                (uint32_t)(((int)cx + dx + (int)nc) % (int)nc);
                            uint32_t ncid = (ncz * nc + ncy) * nc + ncx;
                            for (uint32_t j = cstart[ncid];
                                 j < cstart[ncid + 1u]; j++) {
                                if (j == s) continue;
                                double rx = vs_min_img_d(xi - wx[j], L);
                                double ry = vs_min_img_d(yi - wy[j], L);
                                double rz = vs_min_img_d(zi - wz[j], L);
                                double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 > 0.0 && r2 < rc2) {
                                    double r = sqrt(r2);
                                    double ir2 = 1.0 / r2;
                                    double sr6 = ir2 * ir2 * ir2;
                                    double fs =
                                        24.0 * sr6 * (2.0 * sr6 - 1.0) * ir2 -
                                        fc / r;
                                    double v = 4.0 * sr6 * (sr6 - 1.0) - vc +
                                               fc * (r - rc);
                                    double lfx = fs * rx, lfy = fs * ry,
                                           lfz = fs * rz;
                                    fx += lfx; fy += lfy; fz += lfz; up += v;
                                    cf += fabs(lfx) + fabs(lfy) + fabs(lfz);
                                    cu += 0.5 * fabs(v);
                                    w0 += 0.5 * rx * lfx;
                                    w1 += 0.5 * ry * lfy;
                                    w2 += 0.5 * rz * lfz;
                                    w3 += 0.5 * rx * lfy;
                                    w4 += 0.5 * rx * lfz;
                                    w5 += 0.5 * ry * lfz;
                                }
                            }
                        }
                    }
                }
                uint32_t oi = sorig[s];
                out[oi] = (bm_nbody_vec4d){fx, fy, fz, 0.5 * up};
                cond_f[oi] = cf;
                cond_u[oi] = cu;
                u_t += 0.5 * up;
            }
        }
        pth_ptr[p].potential_energy = u_t;
        pth_ptr[p].virial[0] = w0; pth_ptr[p].virial[1] = w1; pth_ptr[p].virial[2] = w2;
        pth_ptr[p].virial[3] = w3; pth_ptr[p].virial[4] = w4; pth_ptr[p].virial[5] = w5;
    });

    memset(&ref->thermo, 0, sizeof ref->thermo);
    for (uint32_t p = 0u; p < NB_VS_CPU_PARTS; p++) {
        ref->thermo.potential_energy += pth[p].potential_energy;
        for (int k = 0; k < 6; k++) {
            ref->thermo.virial[k] += pth[p].virial[k];
        }
    }
    free(cstart); free(ccur); free(pcell); free(sorig);
    free(wx); free(wy); free(wz);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 100%-Particle Pure-Double Verifiers (bound=acc_f32 / bound=acc_f64)
// ---------------------------------------------------------------------------

static void verify_side(nb_vs_state *st, const nb_vs_ref *ref, int side,
                        const BMVsNbodyCand *cand, int do_corrupt,
                        int *pass_out, char *txt, size_t txt_sz)
{
    uint32_t n = st->n;
    switch (st->which) {
    case NB_VS_GPU_DIRECT_F32:
    case NB_VS_HETERO_DIRECT_F32: {
        int is_vec3 = (side == VS_BASE && cand != nil && !cand.isCpu);
        bm_nbody_vec4f *v4 = NULL;
        NSUInteger nfull = is_vec3 ? cand.chunkOutFBufs.count : 0u;
        uint32_t B = is_vec3 ? cand.tileB : 1u;
        if (side == VS_OURS) {
            v4 = (bm_nbody_vec4f *)st->o_out.contents;
        } else if (!is_vec3) {
            v4 = st->b_out32;
        }
        if (do_corrupt) {
            if (is_vec3) {
                id<MTLBuffer> cb0 =
                    (nfull > 0u) ? cand.chunkOutFBufs[0] : cand.tailOutFBuf;
                ((float *)cb0.contents)[0] = NAN;
            } else {
                v4[0].x = NAN;
            }
        }
        double u = ldexp(1.0, -24);
        double cm = 64.0 * sqrt((double)n + 1.0);
        double max_rel = 0.0, num2 = 0.0, den2 = 0.0;
        size_t bad = 0u, nf = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            double gx, gy, gz;
            if (is_vec3) {
                uint32_t ci = i / B;
                uint32_t li = i - ci * B;
                const float *fp =
                    (ci < nfull)
                        ? (const float *)cand.chunkOutFBufs[ci].contents
                        : (const float *)cand.tailOutFBuf.contents;
                gx = (double)fp[3u * li + 0u];
                gy = (double)fp[3u * li + 1u];
                gz = (double)fp[3u * li + 2u];
            } else {
                gx = (double)v4[i].x;
                gy = (double)v4[i].y;
                gz = (double)v4[i].z;
            }
            if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) {
                nf++;
                continue;
            }
            double ex = fabs(gx - ref->out0[i].x);
            double ey = fabs(gy - ref->out0[i].y);
            double ez = fabs(gz - ref->out0[i].z);
            double me = fmax(ex, fmax(ey, ez));
            double tol = cm * u * (ref->cond0[i] + 1.0) + 1e-5;
            if (me > tol) bad++;
            double r = me / (ref->cond0[i] + 1.0);
            if (r > max_rel) max_rel = r;
            num2 += ex * ex + ey * ey + ez * ez;
            den2 += ref->out0[i].x * ref->out0[i].x +
                    ref->out0[i].y * ref->out0[i].y +
                    ref->out0[i].z * ref->out0[i].z;
        }
        double rel_l2 = sqrt(num2 / fmax(den2, 1e-30));
        *pass_out = (bad == 0u && nf == 0u && rel_l2 <= 5e-5) ? 1 : 0;
        snprintf(txt, txt_sz, "rel_l2=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(rel_l2), bad, nf);
        break;
    }
    case NB_VS_CPU_DIRECT_F64: {
        bm_nbody_vec4d *got = (side == VS_OURS) ? st->o_out64 : st->b_out64;
        if (do_corrupt) {
            got[0].x = NAN;
        }
        double u = ldexp(1.0, -53);
        double cm = 64.0 * sqrt((double)n + 1.0);
        double num2 = 0.0, den2 = 0.0;
        size_t bad = 0u, nf = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            double gx = got[i].x, gy = got[i].y, gz = got[i].z;
            if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) {
                nf++;
                continue;
            }
            double ex = fabs(gx - ref->out0[i].x);
            double ey = fabs(gy - ref->out0[i].y);
            double ez = fabs(gz - ref->out0[i].z);
            double me = fmax(ex, fmax(ey, ez));
            double tol = cm * u * (ref->cond0[i] + 1.0) + 1e-13;
            if (me > tol) bad++;
            num2 += ex * ex + ey * ey + ez * ez;
            den2 += ref->out0[i].x * ref->out0[i].x +
                    ref->out0[i].y * ref->out0[i].y +
                    ref->out0[i].z * ref->out0[i].z;
        }
        double rel_l2 = sqrt(num2 / fmax(den2, 1e-30));
        *pass_out = (bad == 0u && nf == 0u && rel_l2 <= 1e-12) ? 1 : 0;
        snprintf(txt, txt_sz, "rel_l2=%.3g bad=%zu nf=%zu bound=acc_f64",
                 shown_4g(rel_l2), bad, nf);
        break;
    }
    case NB_VS_GPU_VERLET_F32: {
        int is_vec3 = (side == VS_BASE && cand != nil && !cand.isCpu);
        bm_nbody_vec4f *p4 = NULL, *v4 = NULL;
        float *p3 = NULL, *v3 = NULL;
        if (side == VS_OURS) {
            p4 = (bm_nbody_vec4f *)st->o_pos_out.contents;
            v4 = (bm_nbody_vec4f *)st->o_vel_out.contents;
        } else if (is_vec3) {
            uint32_t fin_slot = st->n_steps & 1u;
            p3 = (float *)st->b_x_pp[fin_slot].contents;
            v3 = (float *)st->b_v_pp[fin_slot].contents;
        } else {
            p4 = st->b_pout32;
            v4 = st->b_vout32;
        }
        if (do_corrupt) {
            if (is_vec3) p3[0] = NAN;
            else p4[0].x = NAN;
        }
        double num2 = 0.0, den2 = 0.0;
        size_t bad = 0u, nf = 0u;
        double tol_scale = 2e-4 * (double)st->n_steps;
        for (uint32_t i = 0u; i < n; i++) {
            double px = is_vec3 ? (double)p3[3u * i + 0u] : (double)p4[i].x;
            double py = is_vec3 ? (double)p3[3u * i + 1u] : (double)p4[i].y;
            double pz = is_vec3 ? (double)p3[3u * i + 2u] : (double)p4[i].z;
            double vx = is_vec3 ? (double)v3[3u * i + 0u] : (double)v4[i].x;
            double vy = is_vec3 ? (double)v3[3u * i + 1u] : (double)v4[i].y;
            double vz = is_vec3 ? (double)v3[3u * i + 2u] : (double)v4[i].z;
            if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
                !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
                nf++;
                continue;
            }
            double epx = fabs(px - ref->out0[i].x);
            double epy = fabs(py - ref->out0[i].y);
            double epz = fabs(pz - ref->out0[i].z);
            double evx = fabs(vx - ref->out1[i].x);
            double evy = fabs(vy - ref->out1[i].y);
            double evz = fabs(vz - ref->out1[i].z);
            double pmag = fabs(ref->out0[i].x) + fabs(ref->out0[i].y) +
                          fabs(ref->out0[i].z) + 1.0;
            double vmag = fabs(ref->out1[i].x) + fabs(ref->out1[i].y) +
                          fabs(ref->out1[i].z) + 1.0;
            if (fmax(epx, fmax(epy, epz)) > tol_scale * pmag + 1e-4 ||
                fmax(evx, fmax(evy, evz)) > tol_scale * vmag + 1e-4) {
                bad++;
            }
            num2 += epx * epx + epy * epy + epz * epz + evx * evx + evy * evy +
                    evz * evz;
            den2 += ref->out0[i].x * ref->out0[i].x +
                    ref->out0[i].y * ref->out0[i].y +
                    ref->out0[i].z * ref->out0[i].z +
                    ref->out1[i].x * ref->out1[i].x +
                    ref->out1[i].y * ref->out1[i].y +
                    ref->out1[i].z * ref->out1[i].z;
        }
        double rel_l2 = sqrt(num2 / fmax(den2, 1e-30));
        *pass_out = (bad == 0u && nf == 0u && rel_l2 <= 5e-4) ? 1 : 0;
        snprintf(txt, txt_sz, "rel_l2=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(rel_l2), bad, nf);
        break;
    }
    case NB_VS_GPU_LJ_F32:
    case NB_VS_HETERO_LJ_F32: {
        bm_nbody_vec4f *got = (side == VS_OURS)
                                  ? (bm_nbody_vec4f *)st->o_out.contents
                                  : st->b_out32;
        if (do_corrupt) {
            got[0].x = NAN;
        }
        double u = ldexp(1.0, -24);
        double pbc_scale = 64.0 * u * ((double)st->box_L + 1.0);
        double num2 = 0.0, den2 = 0.0;
        size_t bad = 0u, nf = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            double gx = got[i].x, gy = got[i].y, gz = got[i].z, gw = got[i].w;
            if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz) ||
                !isfinite(gw)) {
                nf++;
                continue;
            }
            double ex = fabs(gx - ref->out0[i].x);
            double ey = fabs(gy - ref->out0[i].y);
            double ez = fabs(gz - ref->out0[i].z);
            double ew = fabs(gw - ref->out0[i].w);
            double tolf = pbc_scale * (ref->cond0[i] + 1.0) + 2e-4;
            double tolu = pbc_scale * (ref->cond1[i] + 1.0) + 2e-4;
            if (fmax(ex, fmax(ey, ez)) > tolf || ew > tolu) {
                bad++;
            }
            num2 += ex * ex + ey * ey + ez * ez;
            den2 += ref->out0[i].x * ref->out0[i].x +
                    ref->out0[i].y * ref->out0[i].y +
                    ref->out0[i].z * ref->out0[i].z;
        }
        const bm_nbody_lj_thermo *th = (side == VS_OURS) ? &st->o_thermo_host
                                                         : &st->b_thermo_host;
        if (!isfinite(th->potential_energy) ||
            fabs(th->potential_energy - ref->thermo.potential_energy) >
                5e-4 * (fabs(ref->thermo.potential_energy) + 1.0) + 1e-1) {
            bad++;
        }
        double rel_l2 = sqrt(num2 / fmax(den2, 1e-30));
        *pass_out = (bad == 0u && nf == 0u && rel_l2 <= 5e-5) ? 1 : 0;
        snprintf(txt, txt_sz, "rel_l2=%.3g bad=%zu nf=%zu bound=acc_f32",
                 shown_4g(rel_l2), bad, nf);
        break;
    }
    }
}

// ---------------------------------------------------------------------------
// 10-Core Accelerate vForce + vDSP Baselines (Zero Allocation Inside Timing!)
// ---------------------------------------------------------------------------

static void run_vforce_direct_f32(const nb_vs_state *st, uint32_t tile_b)
{
    uint32_t n = st->n;
    const float *sx = st->b_sx32, *sy = st->b_sy32, *sz = st->b_sz32,
                *sm = st->b_sm32;
    bm_nbody_vec4f *out = st->b_out32;
    float G = st->G, eps2 = st->eps * st->eps;
    float *scratch = st->b_scratch32;
    size_t per_thr = (size_t)6u * 1024u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        float *dx = scratch + p * per_thr;
        float *dy = dx + 1024u;
        float *dz = dy + 1024u;
        float *r2 = dz + 1024u;
        float *inv = r2 + 1024u;
        float *w = inv + 1024u;
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            float nxi = -sx[i], nyi = -sy[i], nzi = -sz[i];
            float ax = 0.0f, ay = 0.0f, az = 0.0f;
            for (uint32_t j = 0u; j < n; j += tile_b) {
                uint32_t len = (j + tile_b <= n) ? tile_b : (n - j);
                int ilen = (int)len;
                vDSP_vsadd(sx + j, 1, &nxi, dx, 1, len);
                vDSP_vsadd(sy + j, 1, &nyi, dy, 1, len);
                vDSP_vsadd(sz + j, 1, &nzi, dz, 1, len);
                vDSP_vsq(dx, 1, r2, 1, len);
                vDSP_vma(dy, 1, dy, 1, r2, 1, r2, 1, len);
                vDSP_vma(dz, 1, dz, 1, r2, 1, r2, 1, len);
                vDSP_vsadd(r2, 1, &eps2, r2, 1, len);
                vvrsqrtf(inv, r2, &ilen);
                vDSP_vmul(inv, 1, inv, 1, w, 1, len);
                vDSP_vmul(w, 1, inv, 1, w, 1, len);
                vDSP_vmul(w, 1, sm + j, 1, w, 1, len);
                float px = 0.0f, py = 0.0f, pz = 0.0f;
                vDSP_dotpr(dx, 1, w, 1, &px, len);
                vDSP_dotpr(dy, 1, w, 1, &py, len);
                vDSP_dotpr(dz, 1, w, 1, &pz, len);
                ax += px; ay += py; az += pz;
            }
            out[i] = (bm_nbody_vec4f){G * ax, G * ay, G * az, 0.0f};
        }
    });
}

static void run_vforce_direct_f64(const nb_vs_state *st, uint32_t tile_b)
{
    uint32_t n = st->n;
    const double *sx = st->b_sx64, *sy = st->b_sy64, *sz = st->b_sz64,
                 *sm = st->b_sm64;
    bm_nbody_vec4d *out = st->b_out64;
    double G = st->direct_desc.G;
    double eps2 = st->direct_desc.eps * st->direct_desc.eps;
    double *scratch = st->b_scratch64;
    size_t per_thr = (size_t)6u * 1024u;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        double *dx = scratch + p * per_thr;
        double *dy = dx + 1024u;
        double *dz = dy + 1024u;
        double *r2 = dz + 1024u;
        double *inv = r2 + 1024u;
        double *w = inv + 1024u;
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            double nxi = -sx[i], nyi = -sy[i], nzi = -sz[i];
            double ax = 0.0, ay = 0.0, az = 0.0;
            for (uint32_t j = 0u; j < n; j += tile_b) {
                uint32_t len = (j + tile_b <= n) ? tile_b : (n - j);
                int ilen = (int)len;
                vDSP_vsaddD(sx + j, 1, &nxi, dx, 1, len);
                vDSP_vsaddD(sy + j, 1, &nyi, dy, 1, len);
                vDSP_vsaddD(sz + j, 1, &nzi, dz, 1, len);
                vDSP_vsqD(dx, 1, r2, 1, len);
                vDSP_vmaD(dy, 1, dy, 1, r2, 1, r2, 1, len);
                vDSP_vmaD(dz, 1, dz, 1, r2, 1, r2, 1, len);
                vDSP_vsaddD(r2, 1, &eps2, r2, 1, len);
                vvrsqrt(inv, r2, &ilen);
                vDSP_vmulD(inv, 1, inv, 1, w, 1, len);
                vDSP_vmulD(w, 1, inv, 1, w, 1, len);
                vDSP_vmulD(w, 1, sm + j, 1, w, 1, len);
                double px = 0.0, py = 0.0, pz = 0.0;
                vDSP_dotprD(dx, 1, w, 1, &px, len);
                vDSP_dotprD(dy, 1, w, 1, &py, len);
                vDSP_dotprD(dz, 1, w, 1, &pz, len);
                ax += px; ay += py; az += pz;
            }
            out[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az, 0.0};
        }
    });
}

static void run_vforce_verlet_f32(nb_vs_state *st)
{
    uint32_t n = st->n;
    memcpy(st->b_pout32, st->b_pos32, (size_t)n * sizeof(bm_nbody_vec4f));
    memcpy(st->b_vout32, st->b_vel32, (size_t)n * sizeof(bm_nbody_vec4f));
    memcpy(st->b_out32, st->b_a032, (size_t)n * sizeof(bm_nbody_vec4f));
    float dt = st->dt, hdt = 0.5f * dt;
    for (uint32_t step = 0u; step < st->n_steps; step++) {
        for (uint32_t i = 0u; i < n; i++) {
            float vx = fmaf(hdt, st->b_out32[i].x, st->b_vout32[i].x);
            float vy = fmaf(hdt, st->b_out32[i].y, st->b_vout32[i].y);
            float vz = fmaf(hdt, st->b_out32[i].z, st->b_vout32[i].z);
            st->b_vout32[i] = (bm_nbody_vec4f){vx, vy, vz, 0.0f};
            float px = fmaf(dt, vx, st->b_pout32[i].x);
            float py = fmaf(dt, vy, st->b_pout32[i].y);
            float pz = fmaf(dt, vz, st->b_pout32[i].z);
            st->b_pout32[i].x = px;
            st->b_pout32[i].y = py;
            st->b_pout32[i].z = pz;
            st->b_sx32[i] = px;
            st->b_sy32[i] = py;
            st->b_sz32[i] = pz;
        }
        run_vforce_direct_f32(st, 512u);
        for (uint32_t i = 0u; i < n; i++) {
            st->b_vout32[i].x = fmaf(hdt, st->b_out32[i].x, st->b_vout32[i].x);
            st->b_vout32[i].y = fmaf(hdt, st->b_out32[i].y, st->b_vout32[i].y);
            st->b_vout32[i].z = fmaf(hdt, st->b_out32[i].z, st->b_vout32[i].z);
        }
    }
}

static inline float vs_wrap_f32(float x, float L)
{
    float w = x - L * floorf(x / L);
    return (w >= L || w < 0.0f) ? 0.0f : w;
}

static inline float vs_min_img_f32(float d, float L, float hL)
{
    if (d > hL) d -= L;
    else if (d < -hL) d += L;
    return d;
}

// 10-core GCD Accelerate (vDSP + vvrsqrtf) periodic cell-list LJ 12-6 baseline
static void run_accel_lj_10c(nb_vs_state *st)
{
    uint32_t n = st->n;
    uint32_t nx = st->lj_nx, ny = st->lj_ny, nz = st->lj_nz;
    uint32_t nxy = nx * ny, ncells = st->lj_ncells;
    float L = st->box_L, hL = 0.5f * L, inv_L = 1.0f / L;
    const bm_nbody_vec4f *pos = st->b_pos32;
    uint32_t *pcell = st->b_lj_pcell;
    uint32_t *hist = st->b_lj_hist;
    uint32_t *cstart = st->b_lj_cstart;
    uint32_t *sorig = st->b_lj_sorig;
    bm_nbody_vec4f *spos = st->b_lj_spos;
    bm_nbody_vec4f *out = st->b_out32;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // 1. Parallel 10-core cell histogram
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t *h = hist + p * ncells;
        memset(h, 0, (size_t)ncells * sizeof(uint32_t));
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            float wx = vs_wrap_f32(pos[i].x, L);
            float wy = vs_wrap_f32(pos[i].y, L);
            float wz = vs_wrap_f32(pos[i].z, L);
            int cx = (int)floorf(wx * inv_L * (float)nx);
            int cy = (int)floorf(wy * inv_L * (float)ny);
            int cz = (int)floorf(wz * inv_L * (float)nz);
            if (cx < 0) cx = 0; else if ((uint32_t)cx >= nx) cx = (int)nx - 1;
            if (cy < 0) cy = 0; else if ((uint32_t)cy >= ny) cy = (int)ny - 1;
            if (cz < 0) cz = 0; else if ((uint32_t)cz >= nz) cz = (int)nz - 1;
            uint32_t cid = (uint32_t)cz * nxy + (uint32_t)cy * nx + (uint32_t)cx;
            pcell[i] = cid;
            h[cid]++;
        }
    });

    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        cstart[c] = acc;
        for (uint32_t p = 0u; p < NB_VS_CPU_PARTS; p++) {
            uint32_t cnt = hist[(size_t)p * ncells + c];
            hist[(size_t)p * ncells + c] = acc;
            acc += cnt;
        }
    }
    cstart[ncells] = acc;

    // 2. Parallel 10-core scatter
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t *off = hist + p * ncells;
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t dst = off[pcell[i]]++;
            spos[dst] = (bm_nbody_vec4f){vs_wrap_f32(pos[i].x, L),
                                         vs_wrap_f32(pos[i].y, L),
                                         vs_wrap_f32(pos[i].z, L), pos[i].w};
            sorig[dst] = i;
        }
    });

    // 3. Parallel 10-core Accelerate vForce + vDSP 27-neighbor LJ 12-6 eval
    float rc = 2.5f, rc2 = 6.25f;
    double sr_c = 1.0 / 2.5;
    double sr6_c = pow(sr_c, 6.0);
    double sr12_c = sr6_c * sr6_c;
    float vc = (float)(4.0 * (sr12_c - sr6_c));
    float fc = (float)(24.0 * (2.0 * sr12_c - sr6_c) / 2.5);
    float *th_sc = st->b_lj_th_scratch;
    bm_nbody_lj_thermo pth[NB_VS_CPU_PARTS];
    memset(pth, 0, sizeof pth);
    bm_nbody_lj_thermo *pth_ptr = pth;

    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        float *dx_b = th_sc + p * 4096u;
        float *dy_b = dx_b + 512u;
        float *dz_b = dy_b + 512u;
        float *r2_b = dz_b + 512u;
        float *ir_b = r2_b + 512u;
        uint32_t c0 = (uint32_t)(((uint64_t)ncells * p) / NB_VS_CPU_PARTS);
        uint32_t c1 = (uint32_t)(((uint64_t)ncells * (p + 1u)) / NB_VS_CPU_PARTS);
        int dz_lo = (nz >= 3u) ? -1 : 0, dz_hi = (nz >= 3u) ? 1 : (int)nz - 1;
        int dy_lo = (ny >= 3u) ? -1 : 0, dy_hi = (ny >= 3u) ? 1 : (int)ny - 1;
        int dx_lo = (nx >= 3u) ? -1 : 0, dx_hi = (nx >= 3u) ? 1 : (int)nx - 1;
        double u_t = 0.0, w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0,
               w5 = 0.0;
        for (uint32_t cid = c0; cid < c1; cid++) {
            uint32_t s0 = cstart[cid], s1 = cstart[cid + 1u];
            if (s0 >= s1) continue;
            uint32_t cz = cid / nxy;
            uint32_t rem = cid - cz * nxy;
            uint32_t cy = rem / nx;
            uint32_t cx = rem - cy * nx;
            for (uint32_t s = s0; s < s1; s++) {
                float px = spos[s].x, py = spos[s].y, pz = spos[s].z;
                uint32_t k = 0u;
                float fx = 0.0f, fy = 0.0f, fz = 0.0f, up = 0.0f;
                for (int dz = dz_lo; dz <= dz_hi; dz++) {
                    uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nz) % (int)nz);
                    for (int dy = dy_lo; dy <= dy_hi; dy++) {
                        uint32_t ncy =
                            (uint32_t)(((int)cy + dy + (int)ny) % (int)ny);
                        for (int dx = dx_lo; dx <= dx_hi; dx++) {
                            uint32_t ncx =
                                (uint32_t)(((int)cx + dx + (int)nx) % (int)nx);
                            uint32_t ncid = ncz * nxy + ncy * nx + ncx;
                            for (uint32_t j = cstart[ncid];
                                 j < cstart[ncid + 1u]; j++) {
                                if (j == s) continue;
                                float rx = vs_min_img_f32(px - spos[j].x, L, hL);
                                float ry = vs_min_img_f32(py - spos[j].y, L, hL);
                                float rz = vs_min_img_f32(pz - spos[j].z, L, hL);
                                float r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 > 0.0f && r2 < rc2) {
                                    dx_b[k] = rx;
                                    dy_b[k] = ry;
                                    dz_b[k] = rz;
                                    r2_b[k] = r2;
                                    k++;
                                    if (k == 512u) {
                                        int ik = 512;
                                        vvrsqrtf(ir_b, r2_b, &ik);
                                        for (uint32_t t = 0u; t < 512u; t++) {
                                            float ir = ir_b[t], ir2 = ir * ir;
                                            float sr6 = ir2 * ir2 * ir2;
                                            float fs = 24.0f * sr6 *
                                                           (2.0f * sr6 - 1.0f) *
                                                           ir2 -
                                                       fc * ir;
                                            float pt = 4.0f * sr6 * (sr6 - 1.0f) -
                                                       vc +
                                                       fc * (r2_b[t] * ir - rc);
                                            float lfx = fs * dx_b[t];
                                            float lfy = fs * dy_b[t];
                                            float lfz = fs * dz_b[t];
                                            fx += lfx;
                                            fy += lfy;
                                            fz += lfz;
                                            up += pt;
                                            w0 += 0.5 * (double)(dx_b[t] * lfx);
                                            w1 += 0.5 * (double)(dy_b[t] * lfy);
                                            w2 += 0.5 * (double)(dz_b[t] * lfz);
                                            w3 += 0.5 * (double)(dx_b[t] * lfy);
                                            w4 += 0.5 * (double)(dx_b[t] * lfz);
                                            w5 += 0.5 * (double)(dy_b[t] * lfz);
                                        }
                                        k = 0u;
                                    }
                                }
                            }
                        }
                    }
                }
                if (k > 0u) {
                    int ik = (int)k;
                    vvrsqrtf(ir_b, r2_b, &ik);
                    for (uint32_t t = 0u; t < k; t++) {
                        float ir = ir_b[t], ir2 = ir * ir;
                        float sr6 = ir2 * ir2 * ir2;
                        float fs = 24.0f * sr6 * (2.0f * sr6 - 1.0f) * ir2 -
                                   fc * ir;
                        float pt = 4.0f * sr6 * (sr6 - 1.0f) - vc +
                                   fc * (r2_b[t] * ir - rc);
                        float lfx = fs * dx_b[t], lfy = fs * dy_b[t],
                              lfz = fs * dz_b[t];
                        fx += lfx;
                        fy += lfy;
                        fz += lfz;
                        up += pt;
                        w0 += 0.5 * (double)(dx_b[t] * lfx);
                        w1 += 0.5 * (double)(dy_b[t] * lfy);
                        w2 += 0.5 * (double)(dz_b[t] * lfz);
                        w3 += 0.5 * (double)(dx_b[t] * lfy);
                        w4 += 0.5 * (double)(dx_b[t] * lfz);
                        w5 += 0.5 * (double)(dy_b[t] * lfz);
                    }
                }
                out[sorig[s]] = (bm_nbody_vec4f){fx, fy, fz, 0.5f * up};
                u_t += 0.5 * (double)up;
            }
        }
        pth_ptr[p].potential_energy = u_t;
        pth_ptr[p].virial[0] = w0; pth_ptr[p].virial[1] = w1; pth_ptr[p].virial[2] = w2;
        pth_ptr[p].virial[3] = w3; pth_ptr[p].virial[4] = w4; pth_ptr[p].virial[5] = w5;
    });

    memset(&st->b_thermo_host, 0, sizeof st->b_thermo_host);
    for (uint32_t p = 0u; p < NB_VS_CPU_PARTS; p++) {
        st->b_thermo_host.potential_energy += pth[p].potential_energy;
        for (int k = 0; k < 6; k++) {
            st->b_thermo_host.virial[k] += pth[p].virial[k];
        }
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Baseline Builders (Direct, Velocity-Verlet, & Periodic Cell-List LJ)
// ---------------------------------------------------------------------------

static BMVsNbodyCand *compile_chunk_cand(
    NSString *name, nb_cand_kind kind, uint32_t tile_b, MPSGraph *g,
    NSArray<NSDictionary *> *chunk_feeds,
    NSArray<NSDictionary *> *chunk_results, MPSGraph *tail_g,
    NSDictionary *tail_feeds, NSDictionary *tail_results,
    MPSGraphOptimization opt_level, int use_exec)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt_level;

    BMVsNbodyCand *cand = [BMVsNbodyCand new];
    cand.name = name;
    cand.kind = kind;
    cand.isCpu = 0;
    cand.useExec = use_exec;
    cand.useEvent = 0;
    cand.tileB = tile_b;
    cand.graph = g;
    cand.chunkFeeds = chunk_feeds;
    cand.chunkResults = chunk_results;
    cand.tailGraph = tail_g;
    cand.tailFeeds = tail_feeds;
    cand.tailResults = tail_results;

    if (use_exec) {
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_nb_dev];
        if (chunk_feeds.count > 0u) {
            NSDictionary *f0 = chunk_feeds[0];
            NSDictionary *r0 = chunk_results[0];
            NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
                [NSMutableDictionary new];
            for (MPSGraphTensor *k in f0) {
                MPSGraphTensorData *td = f0[k];
                ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                         dataType:td.dataType];
            }
            MPSGraphExecutable *exec = nil;
            @try {
                exec = [g compileWithDevice:gdev
                                      feeds:ft
                              targetTensors:r0.allKeys
                           targetOperations:nil
                      compilationDescriptor:cd];
            } @catch (NSException *ex) {
                (void)ex;
                return nil;
            }
            if (exec == nil) {
                return nil;
            }
            NSMutableArray *all_in = [NSMutableArray new];
            NSMutableArray *all_out = [NSMutableArray new];
            for (NSUInteger ci = 0u; ci < chunk_feeds.count; ci++) {
                NSDictionary *fc = chunk_feeds[ci];
                NSDictionary *rc = chunk_results[ci];
                NSMutableArray *oi = [NSMutableArray new];
                for (MPSGraphTensor *t in exec.feedTensors) {
                    MPSGraphTensorData *td = fc[t];
                    if (td == nil) return nil;
                    [oi addObject:td];
                }
                NSMutableArray *oo = [NSMutableArray new];
                for (MPSGraphTensor *t in exec.targetTensors) {
                    MPSGraphTensorData *td = rc[t];
                    if (td == nil) return nil;
                    [oo addObject:td];
                }
                [all_in addObject:oi];
                [all_out addObject:oo];
            }
            cand.exec = exec;
            cand.execIn = all_in;
            cand.execOut = all_out;
        }
        if (tail_g != nil && tail_feeds != nil && tail_results != nil) {
            NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
                [NSMutableDictionary new];
            for (MPSGraphTensor *k in tail_feeds) {
                MPSGraphTensorData *td = tail_feeds[k];
                ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                         dataType:td.dataType];
            }
            MPSGraphExecutable *texec = nil;
            @try {
                texec = [tail_g compileWithDevice:gdev
                                            feeds:ft
                                    targetTensors:tail_results.allKeys
                                 targetOperations:nil
                            compilationDescriptor:cd];
            } @catch (NSException *ex) {
                (void)ex;
                return nil;
            }
            if (texec == nil) {
                return nil;
            }
            NSMutableArray *oi = [NSMutableArray new];
            for (MPSGraphTensor *t in texec.feedTensors) {
                MPSGraphTensorData *td = tail_feeds[t];
                if (td == nil) return nil;
                [oi addObject:td];
            }
            NSMutableArray *oo = [NSMutableArray new];
            for (MPSGraphTensor *t in texec.targetTensors) {
                MPSGraphTensorData *td = tail_results[t];
                if (td == nil) return nil;
                [oo addObject:td];
            }
            cand.tailExec = texec;
            cand.tailExecIn = oi;
            cand.tailExecOut = oo;
        }
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

// Builds [B, 3] x [N, 3] x [1, N] -> [B, 3] MPSGraph Plummer direct N-Body.
// use_matmul=1: a = (w @ X_j) - (sum_j w) * X_i; use_matmul=0: sum_j w * (X_j - X_i).
static MPSGraph *make_direct_chunk_graph(
    uint32_t B, uint32_t N, float G, float eps, int use_matmul,
    MPSGraphTensor **txi_out, MPSGraphTensor **txj_out, MPSGraphTensor **tm_out,
    MPSGraphTensor **tacc_out)
{
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *txi = [g placeholderWithShape:@[ @(B), @3 ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"xi"];
    MPSGraphTensor *txj = [g placeholderWithShape:@[ @(N), @3 ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"xj"];
    MPSGraphTensor *tm = [g placeholderWithShape:@[ @1, @(N) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"m"];

    MPSGraphTensor *ix =
        [g sliceTensor:txi dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *iy =
        [g sliceTensor:txi dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *iz =
        [g sliceTensor:txi dimension:1 start:2 length:1 name:nil];

    MPSGraphTensor *jx = [g reshapeTensor:[g sliceTensor:txj
                                               dimension:1
                                                   start:0
                                                  length:1
                                                    name:nil]
                                withShape:@[ @1, @(N) ]
                                     name:nil];
    MPSGraphTensor *jy = [g reshapeTensor:[g sliceTensor:txj
                                               dimension:1
                                                   start:1
                                                  length:1
                                                    name:nil]
                                withShape:@[ @1, @(N) ]
                                     name:nil];
    MPSGraphTensor *jz = [g reshapeTensor:[g sliceTensor:txj
                                               dimension:1
                                                   start:2
                                                  length:1
                                                    name:nil]
                                withShape:@[ @1, @(N) ]
                                     name:nil];

    MPSGraphTensor *dx =
        [g subtractionWithPrimaryTensor:jx secondaryTensor:ix name:nil];
    MPSGraphTensor *dy =
        [g subtractionWithPrimaryTensor:jy secondaryTensor:iy name:nil];
    MPSGraphTensor *dz =
        [g subtractionWithPrimaryTensor:jz secondaryTensor:iz name:nil];

    MPSGraphTensor *r2 =
        [g additionWithPrimaryTensor:[g squareWithTensor:dx name:nil]
                     secondaryTensor:[g squareWithTensor:dy name:nil]
                                name:nil];
    r2 = [g additionWithPrimaryTensor:r2
                      secondaryTensor:[g squareWithTensor:dz name:nil]
                                 name:nil];
    MPSGraphTensor *ce2 = [g constantWithScalar:(double)(eps * eps)
                                       dataType:MPSDataTypeFloat32];
    r2 = [g additionWithPrimaryTensor:r2 secondaryTensor:ce2 name:nil];

    MPSGraphTensor *inv = [g reciprocalSquareRootWithTensor:r2 name:nil];
    MPSGraphTensor *inv2 = [g squareWithTensor:inv name:nil];
    MPSGraphTensor *inv3 =
        [g multiplicationWithPrimaryTensor:inv secondaryTensor:inv2 name:nil];
    MPSGraphTensor *cG =
        [g constantWithScalar:(double)G dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm =
        [g multiplicationWithPrimaryTensor:tm secondaryTensor:cG name:nil];
    MPSGraphTensor *w =
        [g multiplicationWithPrimaryTensor:inv3 secondaryTensor:gm name:nil];

    MPSGraphTensor *acc = nil;
    if (use_matmul) {
        MPSGraphTensor *wx = [g matrixMultiplicationWithPrimaryTensor:w
                                                      secondaryTensor:txj
                                                                 name:nil];
        MPSGraphTensor *sw = [g reductionSumWithTensor:w axis:1 name:nil];
        MPSGraphTensor *sxi = [g multiplicationWithPrimaryTensor:sw
                                                 secondaryTensor:txi
                                                            name:nil];
        acc = [g subtractionWithPrimaryTensor:wx secondaryTensor:sxi name:nil];
    } else {
        MPSGraphTensor *ax =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:w
                                                         secondaryTensor:dx
                                                                    name:nil]
                                 axis:1
                                 name:nil];
        MPSGraphTensor *ay =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:w
                                                         secondaryTensor:dy
                                                                    name:nil]
                                 axis:1
                                 name:nil];
        MPSGraphTensor *az =
            [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:w
                                                         secondaryTensor:dz
                                                                    name:nil]
                                 axis:1
                                 name:nil];
        acc = [g concatTensors:@[ ax, ay, az ] dimension:1 name:nil];
    }

    *txi_out = txi;
    *txj_out = txj;
    *tm_out = tm;
    *tacc_out = acc;
    return g;
}

static void add_direct_mpsg_family(nb_vs_state *st,
                                   NSMutableArray<BMVsNbodyCand *> *cands,
                                   NSString *prefix, int use_matmul, uint32_t B)
{
    uint32_t n = st->n;
    if (B > n) B = n;
    uint32_t nfull = n / B;
    uint32_t rem = n % B;

    MPSGraphTensor *txi = nil, *txj = nil, *tm = nil, *tacc = nil;
    MPSGraph *g = make_direct_chunk_graph(B, n, st->G, st->eps, use_matmul,
                                          &txi, &txj, &tm, &tacc);

    MPSGraphTensorData *td_xj =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x
                                                shape:@[ @(n), @3 ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_m =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_m
                                                shape:@[ @1, @(n) ]
                                             dataType:MPSDataTypeFloat32];

    const float *xall = (const float *)st->b_x.contents;
    NSMutableArray *feeds = [NSMutableArray new];
    NSMutableArray *results = [NSMutableArray new];
    NSMutableArray<id<MTLBuffer>> *out_fbufs = [NSMutableArray new];
    for (uint32_t c = 0u; c < nfull; c++) {
        MPSGraphTensorData *td_xi;
        MPSGraphTensorData *td_o;
        id<MTLBuffer> ob;
        if (nfull == 1u && rem == 0u) {
            td_xi = td_xj;
            ob = st->b_out;
            td_o = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:ob
                            shape:@[ @(B), @3 ]
                         dataType:MPSDataTypeFloat32];
        } else {
            size_t cb = (size_t)B * 3u * sizeof(float);
            id<MTLBuffer> xib = new_shared(cb);
            ob = new_shared(cb);
            memcpy(xib.contents, xall + (size_t)c * B * 3u, cb);
            td_xi = [[MPSGraphTensorData alloc] initWithMTLBuffer:xib
                                                            shape:@[ @(B), @3 ]
                                                         dataType:MPSDataTypeFloat32];
            td_o = [[MPSGraphTensorData alloc] initWithMTLBuffer:ob
                                                           shape:@[ @(B), @3 ]
                                                        dataType:MPSDataTypeFloat32];
        }
        [out_fbufs addObject:ob];
        [feeds addObject:@{txi : td_xi, txj : td_xj, tm : td_m}];
        [results addObject:@{tacc : td_o}];
    }

    MPSGraph *tg = nil;
    NSDictionary *tfeeds = nil;
    NSDictionary *tresults = nil;
    id<MTLBuffer> tail_ob = nil;
    if (rem > 0u) {
        MPSGraphTensor *ttxi = nil, *ttxj = nil, *ttm = nil, *ttacc = nil;
        tg = make_direct_chunk_graph(rem, n, st->G, st->eps, use_matmul, &ttxi,
                                     &ttxj, &ttm, &ttacc);
        size_t rb = (size_t)rem * 3u * sizeof(float);
        id<MTLBuffer> xib = new_shared(rb);
        tail_ob = new_shared(rb);
        memcpy(xib.contents, xall + (size_t)nfull * B * 3u, rb);
        MPSGraphTensorData *td_xi =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:xib
                                                    shape:@[ @(rem), @3 ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_o =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:tail_ob
                                                    shape:@[ @(rem), @3 ]
                                                 dataType:MPSDataTypeFloat32];
        tfeeds = @{ttxi : td_xi, ttxj : td_xj, ttm : td_m};
        tresults = @{ttacc : td_o};
    }

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString
                stringWithFormat:@"%@.%s%s", prefix, ex ? "ex" : "", olbl[oi]];
            BMVsNbodyCand *cand = compile_chunk_cand(
                nm, NB_CAND_MPSG_DIRECT, B, g, feeds, results, tg, tfeeds,
                tresults, opts[oi], ex);
            if (cand != nil) {
                cand.chunkOutFBufs = out_fbufs;
                cand.tailOutFBuf = tail_ob;
                [cands addObject:cand];
            }
        }
    }
}

static void build_direct_f32_cands(nb_vs_state *st,
                                   NSMutableArray<BMVsNbodyCand *> *cands)
{
    uint32_t B = (st->n <= 4096u) ? st->n
                 : (st->n <= 16384u) ? 1024u
                 : (st->n <= 32768u) ? 512u
                                     : 256u;
    add_direct_mpsg_family(st, cands, @"mpsg.mm", 1, B);
    if (st->n <= 16384u) {
        add_direct_mpsg_family(st, cands, @"mpsg.dir", 0,
                               st->n <= 2048u ? st->n : 512u);
    }

    BMVsNbodyCand *vf = [BMVsNbodyCand new];
    vf.name = @"vforce.10c";
    vf.kind = NB_CAND_VFORCE_F32;
    vf.isCpu = 1;
    vf.tileB = 512u;
    [cands addObject:vf];
}

static void build_direct_f64_cands(nb_vs_state *st,
                                   NSMutableArray<BMVsNbodyCand *> *cands)
{
    (void)st;
    static const uint32_t k_bs[3] = {256u, 512u, 1024u};
    for (int i = 0; i < 3; i++) {
        BMVsNbodyCand *vf = [BMVsNbodyCand new];
        vf.name = [NSString stringWithFormat:@"vforce.b%u", k_bs[i]];
        vf.kind = NB_CAND_VFORCE_F64;
        vf.isCpu = 1;
        vf.tileB = k_bs[i];
        [cands addObject:vf];
    }
}

static void build_verlet_f32_cands(nb_vs_state *st,
                                   NSMutableArray<BMVsNbodyCand *> *cands)
{
    uint32_t n = st->n;
    uint32_t B = (n <= 4096u) ? n : 1024u;
    // Build single-step kick-drift, chunk force (matmul), and kick2 graphs
    MPSGraph *kdg = [MPSGraph new];
    MPSGraphTensor *kdx = [kdg placeholderWithShape:@[ @(n), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"x"];
    MPSGraphTensor *kdv = [kdg placeholderWithShape:@[ @(n), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"v"];
    MPSGraphTensor *kda = [kdg placeholderWithShape:@[ @(n), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"a"];
    MPSGraphTensor *chdt =
        [kdg constantWithScalar:(double)(0.5f * st->dt)
                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cdt =
        [kdg constantWithScalar:(double)st->dt dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vh = [kdg additionWithPrimaryTensor:kdv
                                        secondaryTensor:[kdg multiplicationWithPrimaryTensor:chdt
                                                                             secondaryTensor:kda
                                                                                        name:nil]
                                                   name:nil];
    MPSGraphTensor *xn = [kdg additionWithPrimaryTensor:kdx
                                        secondaryTensor:[kdg multiplicationWithPrimaryTensor:cdt
                                                                             secondaryTensor:vh
                                                                                        name:nil]
                                                   name:nil];

    MPSGraph *k2g = [MPSGraph new];
    MPSGraphTensor *k2v = [k2g placeholderWithShape:@[ @(n), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"vh"];
    MPSGraphTensor *k2a = [k2g placeholderWithShape:@[ @(n), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"a"];
    MPSGraphTensor *chdt2 =
        [k2g constantWithScalar:(double)(0.5f * st->dt)
                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *vn = [k2g additionWithPrimaryTensor:k2v
                                        secondaryTensor:[k2g multiplicationWithPrimaryTensor:chdt2
                                                                             secondaryTensor:k2a
                                                                                        name:nil]
                                                   name:nil];

    // Force graph taking full X [N, 3] and M [1, N] -> A [N, 3] via chunk slices
    uint32_t nchunks = (n + B - 1u) / B;
    MPSGraph *fg = [MPSGraph new];
    MPSGraphTensor *fx = [fg placeholderWithShape:@[ @(n), @3 ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"x"];
    MPSGraphTensor *fm = [fg placeholderWithShape:@[ @1, @(n) ]
                                         dataType:MPSDataTypeFloat32
                                             name:@"m"];
    MPSGraphTensor *jx = [fg reshapeTensor:[fg sliceTensor:fx
                                                 dimension:1
                                                     start:0
                                                    length:1
                                                      name:nil]
                                 withShape:@[ @1, @(n) ]
                                      name:nil];
    MPSGraphTensor *jy = [fg reshapeTensor:[fg sliceTensor:fx
                                                 dimension:1
                                                     start:1
                                                    length:1
                                                      name:nil]
                                 withShape:@[ @1, @(n) ]
                                      name:nil];
    MPSGraphTensor *jz = [fg reshapeTensor:[fg sliceTensor:fx
                                                 dimension:1
                                                     start:2
                                                    length:1
                                                      name:nil]
                                 withShape:@[ @1, @(n) ]
                                      name:nil];
    MPSGraphTensor *ce2 = [fg constantWithScalar:(double)(st->eps * st->eps)
                                        dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cG =
        [fg constantWithScalar:(double)st->G dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm =
        [fg multiplicationWithPrimaryTensor:fm secondaryTensor:cG name:nil];

    NSMutableArray<MPSGraphTensor *> *parts = [NSMutableArray new];
    for (uint32_t c = 0u; c < nchunks; c++) {
        uint32_t s = c * B;
        uint32_t len = (s + B <= n) ? B : (n - s);
        MPSGraphTensor *xi =
            (nchunks == 1u)
                ? fx
                : [fg sliceTensor:fx dimension:0 start:s length:len name:nil];
        MPSGraphTensor *ix =
            [fg sliceTensor:xi dimension:1 start:0 length:1 name:nil];
        MPSGraphTensor *iy =
            [fg sliceTensor:xi dimension:1 start:1 length:1 name:nil];
        MPSGraphTensor *iz =
            [fg sliceTensor:xi dimension:1 start:2 length:1 name:nil];
        MPSGraphTensor *dx =
            [fg subtractionWithPrimaryTensor:jx secondaryTensor:ix name:nil];
        MPSGraphTensor *dy =
            [fg subtractionWithPrimaryTensor:jy secondaryTensor:iy name:nil];
        MPSGraphTensor *dz =
            [fg subtractionWithPrimaryTensor:jz secondaryTensor:iz name:nil];
        MPSGraphTensor *r2 =
            [fg additionWithPrimaryTensor:[fg squareWithTensor:dx name:nil]
                          secondaryTensor:[fg squareWithTensor:dy name:nil]
                                     name:nil];
        r2 = [fg additionWithPrimaryTensor:r2
                           secondaryTensor:[fg squareWithTensor:dz name:nil]
                                      name:nil];
        r2 = [fg additionWithPrimaryTensor:r2 secondaryTensor:ce2 name:nil];
        MPSGraphTensor *inv = [fg reciprocalSquareRootWithTensor:r2 name:nil];
        MPSGraphTensor *inv2 = [fg squareWithTensor:inv name:nil];
        MPSGraphTensor *inv3 =
            [fg multiplicationWithPrimaryTensor:inv secondaryTensor:inv2 name:nil];
        MPSGraphTensor *w =
            [fg multiplicationWithPrimaryTensor:inv3 secondaryTensor:gm name:nil];
        MPSGraphTensor *wx = [fg matrixMultiplicationWithPrimaryTensor:w
                                                       secondaryTensor:fx
                                                                  name:nil];
        MPSGraphTensor *sw = [fg reductionSumWithTensor:w axis:1 name:nil];
        MPSGraphTensor *sxi = [fg multiplicationWithPrimaryTensor:sw
                                                  secondaryTensor:xi
                                                             name:nil];
        [parts addObject:[fg subtractionWithPrimaryTensor:wx
                                          secondaryTensor:sxi
                                                     name:nil]];
    }
    MPSGraphTensor *fa =
        (parts.count == 1u)
            ? parts[0]
            : [fg concatTensors:parts dimension:0 name:nil];

    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_nb_dev];
    MPSGraphShapedType *stN3 =
        [[MPSGraphShapedType alloc] initWithShape:@[ @(n), @3 ]
                                         dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *st1N =
        [[MPSGraphShapedType alloc] initWithShape:@[ @1, @(n) ]
                                         dataType:MPSDataTypeFloat32];

    NSArray *shN3 = @[ @(n), @3 ];
    NSArray *sh1N = @[ @1, @(n) ];
    MPSGraphTensorData *td_x0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_v
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_a0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_a0
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_m =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_m
                                                shape:sh1N
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_xpp[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x_pp[0]
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_x_pp[1]
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32]};
    MPSGraphTensorData *td_vpp[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_v_pp[0]
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_v_pp[1]
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32]};
    MPSGraphTensorData *td_ac =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->b_a_cur
                                                shape:shN3
                                             dataType:MPSDataTypeFloat32];

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1,
                                          MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            MPSGraphCompilationDescriptor *cd =
                [MPSGraphCompilationDescriptor new];
            cd.optimizationLevel = opts[oi];
            BMVsNbodyCand *cand = [BMVsNbodyCand new];
            cand.name = [NSString
                stringWithFormat:@"mpsg.verlet.%s%s", ex ? "ex" : "", olbl[oi]];
            cand.kind = NB_CAND_MPSG_VERLET;
            cand.isCpu = 0;
            cand.useExec = ex;
            cand.tileB = B;
            cand.graph = fg;
            cand.kdGraph = kdg;
            cand.k2Graph = k2g;

            if (ex) {
                @try {
                    cand.exec = [fg compileWithDevice:gdev
                                                feeds:@{fx : stN3, fm : st1N}
                                        targetTensors:@[ fa ]
                                     targetOperations:nil
                                compilationDescriptor:cd];
                    cand.kdExec = [kdg compileWithDevice:gdev
                                                   feeds:@{kdx : stN3, kdv : stN3, kda : stN3}
                                           targetTensors:@[ xn, vh ]
                                        targetOperations:nil
                                   compilationDescriptor:cd];
                    cand.k2Exec = [k2g compileWithDevice:gdev
                                                   feeds:@{k2v : stN3, k2a : stN3}
                                           targetTensors:@[ vn ]
                                        targetOperations:nil
                                   compilationDescriptor:cd];
                } @catch (NSException *exc) {
                    (void)exc;
                    cand = nil;
                }
                if (cand && (!cand.exec || !cand.kdExec || !cand.k2Exec)) {
                    cand = nil;
                }
            } else {
                MPSGraphExecutionDescriptor *ed =
                    [MPSGraphExecutionDescriptor new];
                ed.compilationDescriptor = cd;
                cand.execDesc = ed;
            }
            if (cand != nil) {
                NSMutableArray *vkdi = [NSMutableArray new];
                NSMutableArray *vkdo = [NSMutableArray new];
                NSMutableArray *vfi = [NSMutableArray new];
                NSMutableArray *vfo = [NSMutableArray new];
                NSMutableArray *vk2i = [NSMutableArray new];
                NSMutableArray *vk2o = [NSMutableArray new];
                for (uint32_t step = 0u; step < st->n_steps; step++) {
                    uint32_t dst = (step + 1u) & 1u;
                    uint32_t src = step & 1u;
                    MPSGraphTensorData *inX = (step == 0u) ? td_x0 : td_xpp[src];
                    MPSGraphTensorData *inV = (step == 0u) ? td_v0 : td_vpp[src];
                    MPSGraphTensorData *inA = (step == 0u) ? td_a0 : td_ac;
                    MPSGraphTensorData *vhSlot = td_vpp[src];

                    NSDictionary *kd_f = @{kdx : inX, kdv : inV, kda : inA};
                    NSDictionary *kd_r = @{xn : td_xpp[dst], vh : vhSlot};
                    NSDictionary *f_f = @{fx : td_xpp[dst], fm : td_m};
                    NSDictionary *f_r = @{fa : td_ac};
                    NSDictionary *k2_f = @{k2v : vhSlot, k2a : td_ac};
                    NSDictionary *k2_r = @{vn : td_vpp[dst]};

                    if (ex) {
                        NSMutableArray *ki = [NSMutableArray new],
                                       *ko = [NSMutableArray new];
                        for (MPSGraphTensor *t in cand.kdExec.feedTensors)
                            [ki addObject:kd_f[t]];
                        for (MPSGraphTensor *t in cand.kdExec.targetTensors)
                            [ko addObject:kd_r[t]];
                        [vkdi addObject:ki];
                        [vkdo addObject:ko];

                        NSMutableArray *fi = [NSMutableArray new],
                                       *fo = [NSMutableArray new];
                        for (MPSGraphTensor *t in cand.exec.feedTensors)
                            [fi addObject:f_f[t]];
                        for (MPSGraphTensor *t in cand.exec.targetTensors)
                            [fo addObject:f_r[t]];
                        [vfi addObject:fi];
                        [vfo addObject:fo];

                        NSMutableArray *k2i = [NSMutableArray new],
                                       *k2o = [NSMutableArray new];
                        for (MPSGraphTensor *t in cand.k2Exec.feedTensors)
                            [k2i addObject:k2_f[t]];
                        for (MPSGraphTensor *t in cand.k2Exec.targetTensors)
                            [k2o addObject:k2_r[t]];
                        [vk2i addObject:k2i];
                        [vk2o addObject:k2o];
                    } else {
                        [vkdi addObject:kd_f];
                        [vkdo addObject:kd_r];
                        [vfi addObject:f_f];
                        [vfo addObject:f_r];
                        [vk2i addObject:k2_f];
                        [vk2o addObject:k2_r];
                    }
                }
                cand.verletKdIn = vkdi;
                cand.verletKdOut = vkdo;
                cand.verletFIn = vfi;
                cand.verletFOut = vfo;
                cand.verletK2In = vk2i;
                cand.verletK2Out = vk2o;
                [cands addObject:cand];
            }
        }
    }

    BMVsNbodyCand *vf = [BMVsNbodyCand new];
    vf.name = @"vforce.10c";
    vf.kind = NB_CAND_VFORCE_VERLET;
    vf.isCpu = 1;
    vf.tileB = 512u;
    [cands addObject:vf];
}

static MPSGraph *make_lj_chunk_graph(
    uint32_t C_blk, uint32_t ncells, uint32_t mc, float L, float rc, float vc,
    float fc, MPSGraphTensor **tall_x_out, MPSGraphTensor **tall_m_out,
    MPSGraphTensor **ttgt_out, MPSGraphTensor **tnbr_out,
    MPSGraphTensor **tf_out, MPSGraphTensor **tu_out)
{
    uint32_t n27 = 27u * mc;
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *all_x = [g placeholderWithShape:@[ @(ncells), @(mc), @3 ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"all_x"];
    MPSGraphTensor *all_m = [g placeholderWithShape:@[ @(ncells), @(mc) ]
                                           dataType:MPSDataTypeFloat32
                                               name:@"all_m"];
    MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(C_blk) ]
                                         dataType:MPSDataTypeInt32
                                             name:@"tgt"];
    MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(C_blk * 27u) ]
                                         dataType:MPSDataTypeInt32
                                             name:@"nbr"];

    MPSGraphTensor *tx = [g gatherWithUpdatesTensor:all_x
                                      indicesTensor:tgt
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    tx = [g reshapeTensor:tx withShape:@[ @(C_blk), @(mc), @1, @3 ] name:nil];
    MPSGraphTensor *tm = [g gatherWithUpdatesTensor:all_m
                                      indicesTensor:tgt
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    tm = [g reshapeTensor:tm withShape:@[ @(C_blk), @(mc), @1 ] name:nil];

    MPSGraphTensor *nx = [g gatherWithUpdatesTensor:all_x
                                      indicesTensor:nbr
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    nx = [g reshapeTensor:nx withShape:@[ @(C_blk), @1, @(n27), @3 ] name:nil];
    MPSGraphTensor *nm = [g gatherWithUpdatesTensor:all_m
                                      indicesTensor:nbr
                                               axis:0
                                    batchDimensions:0
                                               name:nil];
    nm = [g reshapeTensor:nm withShape:@[ @(C_blk), @1, @(n27) ] name:nil];

    MPSGraphTensor *d =
        [g subtractionWithPrimaryTensor:tx secondaryTensor:nx name:nil];
    MPSGraphTensor *cL =
        [g constantWithScalar:(double)L dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cinvL =
        [g constantWithScalar:(double)(1.0f / L) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *dr =
        [g roundWithTensor:[g multiplicationWithPrimaryTensor:d
                                              secondaryTensor:cinvL
                                                         name:nil]
                      name:nil];
    d = [g subtractionWithPrimaryTensor:d
                        secondaryTensor:[g multiplicationWithPrimaryTensor:cL
                                                           secondaryTensor:dr
                                                                      name:nil]
                                   name:nil];

    MPSGraphTensor *r2 =
        [g reductionSumWithTensor:[g squareWithTensor:d name:nil]
                             axis:3
                             name:nil];
    r2 = [g reshapeTensor:r2 withShape:@[ @(C_blk), @(mc), @(n27) ] name:nil];

    MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c2 = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c4 = [g constantWithScalar:4.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *c24 =
        [g constantWithScalar:24.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *chalf =
        [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *crc =
        [g constantWithScalar:(double)rc dataType:MPSDataTypeFloat32];
    MPSGraphTensor *crc2 =
        [g constantWithScalar:(double)(rc * rc) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cvc =
        [g constantWithScalar:(double)vc dataType:MPSDataTypeFloat32];
    MPSGraphTensor *cfc =
        [g constantWithScalar:(double)fc dataType:MPSDataTypeFloat32];

    MPSGraphTensor *pmask =
        [g multiplicationWithPrimaryTensor:tm secondaryTensor:nm name:nil];
    MPSGraphTensor *gt0 =
        [g greaterThanWithPrimaryTensor:r2 secondaryTensor:c0 name:nil];
    MPSGraphTensor *ltc =
        [g lessThanWithPrimaryTensor:r2 secondaryTensor:crc2 name:nil];
    MPSGraphTensor *mgt =
        [g greaterThanWithPrimaryTensor:pmask secondaryTensor:c0 name:nil];
    MPSGraphTensor *valid = [g logicalANDWithPrimaryTensor:gt0
                                           secondaryTensor:ltc
                                                      name:nil];
    valid = [g logicalANDWithPrimaryTensor:valid secondaryTensor:mgt name:nil];
    MPSGraphTensor *r2s = [g selectWithPredicateTensor:valid
                                   truePredicateTensor:r2
                                  falsePredicateTensor:c1
                                                  name:nil];
    MPSGraphTensor *vf = [g selectWithPredicateTensor:valid
                                  truePredicateTensor:c1
                                 falsePredicateTensor:c0
                                                 name:nil];

    MPSGraphTensor *ir = [g reciprocalSquareRootWithTensor:r2s name:nil];
    MPSGraphTensor *ir2 = [g squareWithTensor:ir name:nil];
    MPSGraphTensor *sr6 =
        [g multiplicationWithPrimaryTensor:[g squareWithTensor:ir2 name:nil]
                           secondaryTensor:ir2
                                      name:nil];
    MPSGraphTensor *t2s =
        [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c2
                                                           secondaryTensor:sr6
                                                                      name:nil]
                        secondaryTensor:c1
                                   name:nil];
    MPSGraphTensor *fs =
        [g multiplicationWithPrimaryTensor:
               [g multiplicationWithPrimaryTensor:c24
                                  secondaryTensor:[g multiplicationWithPrimaryTensor:sr6
                                                                     secondaryTensor:t2s
                                                                                name:nil]
                                             name:nil]
                           secondaryTensor:ir2
                                      name:nil];
    fs = [g subtractionWithPrimaryTensor:fs
                         secondaryTensor:[g multiplicationWithPrimaryTensor:cfc
                                                            secondaryTensor:ir
                                                                       name:nil]
                                    name:nil];
    fs = [g multiplicationWithPrimaryTensor:fs secondaryTensor:vf name:nil];

    MPSGraphTensor *pot =
        [g multiplicationWithPrimaryTensor:c4
                           secondaryTensor:[g multiplicationWithPrimaryTensor:sr6
                                                              secondaryTensor:[g subtractionWithPrimaryTensor:sr6
                                                                                              secondaryTensor:c1
                                                                                                         name:nil]
                                                                         name:nil]
                                      name:nil];
    pot = [g subtractionWithPrimaryTensor:pot secondaryTensor:cvc name:nil];
    MPSGraphTensor *dist =
        [g multiplicationWithPrimaryTensor:r2s secondaryTensor:ir name:nil];
    pot = [g additionWithPrimaryTensor:pot
                       secondaryTensor:[g multiplicationWithPrimaryTensor:cfc
                                                          secondaryTensor:[g subtractionWithPrimaryTensor:dist
                                                                                          secondaryTensor:crc
                                                                                                     name:nil]
                                                                     name:nil]
                                  name:nil];
    pot = [g multiplicationWithPrimaryTensor:pot secondaryTensor:vf name:nil];

    MPSGraphTensor *fs4 =
        [g reshapeTensor:fs withShape:@[ @(C_blk), @(mc), @(n27), @1 ] name:nil];
    MPSGraphTensor *fout =
        [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:d
                                                     secondaryTensor:fs4
                                                                name:nil]
                             axis:2
                             name:nil];
    fout = [g reshapeTensor:fout withShape:@[ @(C_blk), @(mc), @3 ] name:nil];
    MPSGraphTensor *uout =
        [g multiplicationWithPrimaryTensor:chalf
                           secondaryTensor:[g reductionSumWithTensor:pot
                                                                axis:2
                                                                name:nil]
                                      name:nil];
    uout = [g reshapeTensor:uout withShape:@[ @(C_blk), @(mc) ] name:nil];

    *tall_x_out = all_x;
    *tall_m_out = all_m;
    *ttgt_out = tgt;
    *tnbr_out = nbr;
    *tf_out = fout;
    *tu_out = uout;
    return g;
}

static void pack_mpsg_lj_cells(nb_vs_state *st)
{
    uint32_t n = st->n;
    uint32_t nc = st->lj_nx, nxy = nc * nc, ncells = st->lj_ncells;
    uint32_t mc = st->lj_max_per_cell;
    float L = st->box_L, inv_L = 1.0f / L;
    const bm_nbody_vec4f *pos = st->b_pos32;
    uint32_t *pcell = st->b_lj_pcell;
    uint32_t *hist = st->b_lj_hist;
    uint32_t *cstart = st->b_lj_cstart;
    float *cx_buf = (float *)st->b_lj_cell_x.contents;
    float *cm_buf = (float *)st->b_lj_cell_mask.contents;
    uint32_t *cmap = st->b_lj_cidx_map;
    dispatch_queue_t q =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    memset(cm_buf, 0, (size_t)ncells * mc * sizeof(float));
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t *h = hist + p * ncells;
        memset(h, 0, (size_t)ncells * sizeof(uint32_t));
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            float wx = vs_wrap_f32(pos[i].x, L);
            float wy = vs_wrap_f32(pos[i].y, L);
            float wz = vs_wrap_f32(pos[i].z, L);
            uint32_t cx = (uint32_t)fmin((double)(nc - 1u), floor(wx * inv_L * nc));
            uint32_t cy = (uint32_t)fmin((double)(nc - 1u), floor(wy * inv_L * nc));
            uint32_t cz = (uint32_t)fmin((double)(nc - 1u), floor(wz * inv_L * nc));
            uint32_t cid = cz * nxy + cy * nc + cx;
            pcell[i] = cid;
            h[cid]++;
        }
    });
    for (uint32_t c = 0u; c < ncells; c++) {
        uint32_t off = 0u;
        for (uint32_t p = 0u; p < NB_VS_CPU_PARTS; p++) {
            uint32_t cnt = hist[(size_t)p * ncells + c];
            hist[(size_t)p * ncells + c] = off;
            off += cnt;
        }
        cstart[c] = off; // stores cell count
    }
    dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
        uint32_t *off = hist + p * ncells;
        uint32_t i0 = (uint32_t)(((uint64_t)n * p) / NB_VS_CPU_PARTS);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (p + 1u)) / NB_VS_CPU_PARTS);
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t cid = pcell[i];
            uint32_t slot = off[cid]++;
            if (slot < mc) {
                size_t flat = (size_t)cid * mc + slot;
                cx_buf[3u * flat + 0u] = vs_wrap_f32(pos[i].x, L);
                cx_buf[3u * flat + 1u] = vs_wrap_f32(pos[i].y, L);
                cx_buf[3u * flat + 2u] = vs_wrap_f32(pos[i].z, L);
                cm_buf[flat] = 1.0f;
                cmap[flat] = i;
            }
        }
    });
}

static void build_lj_f32_cands(nb_vs_state *st,
                               NSMutableArray<BMVsNbodyCand *> *cands)
{
    BMVsNbodyCand *ac = [BMVsNbodyCand new];
    ac.name = @"accel.lj.10c";
    ac.kind = NB_CAND_ACCEL_LJ;
    ac.isCpu = 1;
    [cands addObject:ac];

    // Also build GPU MPSGraph cell-list LJ 12-6 candidate (L1/L0/exL1/exL0)
    // when nc >= 3 and cell occupancy fits cleanly (<= 32/cell).
    uint32_t nc = st->lj_nx, ncells = st->lj_ncells;
    if (nc >= 3u && ncells <= 65536u) {
        // Measure max occupancy once in prepare
        uint32_t *cnts = calloc(ncells, sizeof(uint32_t));
        if (cnts != NULL) {
            float L = st->box_L, inv_L = 1.0f / L;
            uint32_t nxy = nc * nc;
            for (uint32_t i = 0u; i < st->n; i++) {
                float wx = vs_wrap_f32(st->b_pos32[i].x, L);
                float wy = vs_wrap_f32(st->b_pos32[i].y, L);
                float wz = vs_wrap_f32(st->b_pos32[i].z, L);
                uint32_t cx = (uint32_t)fmin((double)(nc - 1u), floor(wx * inv_L * nc));
                uint32_t cy = (uint32_t)fmin((double)(nc - 1u), floor(wy * inv_L * nc));
                uint32_t cz = (uint32_t)fmin((double)(nc - 1u), floor(wz * inv_L * nc));
                cnts[cz * nxy + cy * nc + cx]++;
            }
            uint32_t mc = 1u;
            for (uint32_t c = 0u; c < ncells; c++) {
                if (cnts[c] > mc) mc = cnts[c];
            }
            free(cnts);
            if (mc <= 32u) {
                st->lj_max_per_cell = mc;
                st->b_lj_cell_x =
                    new_shared((size_t)ncells * mc * 3u * sizeof(float));
                st->b_lj_cell_mask =
                    new_shared((size_t)ncells * mc * sizeof(float));
                st->b_lj_cidx_map =
                    malloc((size_t)ncells * mc * sizeof(uint32_t));
                if (st->b_lj_cell_x && st->b_lj_cell_mask &&
                    st->b_lj_cidx_map) {
                    uint32_t C_blk = (ncells <= 256u) ? ncells : 256u;
                    uint32_t nfull = ncells / C_blk;
                    uint32_t rem = ncells % C_blk;
                    double sr_c = 1.0 / 2.5;
                    double sr6_c = pow(sr_c, 6.0);
                    double sr12_c = sr6_c * sr6_c;
                    float vc = (float)(4.0 * (sr12_c - sr6_c));
                    float fc = (float)(24.0 * (2.0 * sr12_c - sr6_c) / 2.5);

                    MPSGraphTensor *ax = nil, *am = nil, *tt = nil, *tn = nil,
                                   *tf = nil, *tu = nil;
                    MPSGraph *g = make_lj_chunk_graph(
                        C_blk, ncells, mc, st->box_L, 2.5f, vc, fc, &ax, &am,
                        &tt, &tn, &tf, &tu);

                    MPSGraphTensorData *td_ax = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->b_lj_cell_x
                                    shape:@[ @(ncells), @(mc), @3 ]
                                 dataType:MPSDataTypeFloat32];
                    MPSGraphTensorData *td_am = [[MPSGraphTensorData alloc]
                        initWithMTLBuffer:st->b_lj_cell_mask
                                    shape:@[ @(ncells), @(mc) ]
                                 dataType:MPSDataTypeFloat32];

                    NSMutableArray *feeds = [NSMutableArray new];
                    NSMutableArray *results = [NSMutableArray new];
                    NSMutableArray<id<MTLBuffer>> *out_fbufs = [NSMutableArray new];
                    NSMutableArray<id<MTLBuffer>> *out_ubufs = [NSMutableArray new];
                    for (uint32_t b = 0u; b < nfull; b++) {
                        id<MTLBuffer> tb =
                            new_shared((size_t)C_blk * sizeof(int32_t));
                        id<MTLBuffer> nb =
                            new_shared((size_t)C_blk * 27u * sizeof(int32_t));
                        id<MTLBuffer> fb = new_shared(
                            (size_t)C_blk * mc * 3u * sizeof(float));
                        id<MTLBuffer> ub =
                            new_shared((size_t)C_blk * mc * sizeof(float));
                        int32_t *tp = (int32_t *)tb.contents;
                        int32_t *np = (int32_t *)nb.contents;
                        for (uint32_t k = 0u; k < C_blk; k++) {
                            uint32_t cid = b * C_blk + k;
                            tp[k] = (int32_t)cid;
                            uint32_t cz = cid / (nc * nc);
                            uint32_t r = cid - cz * nc * nc;
                            uint32_t cy = r / nc, cx = r - cy * nc;
                            uint32_t o = 0u;
                            for (int dz = -1; dz <= 1; dz++) {
                                uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nc) % (int)nc);
                                for (int dy = -1; dy <= 1; dy++) {
                                    uint32_t ncy = (uint32_t)(((int)cy + dy + (int)nc) % (int)nc);
                                    for (int dx = -1; dx <= 1; dx++) {
                                        uint32_t ncx = (uint32_t)(((int)cx + dx + (int)nc) % (int)nc);
                                        np[k * 27u + o++] =
                                            (int32_t)(ncz * nc * nc + ncy * nc + ncx);
                                    }
                                }
                            }
                        }
                        MPSGraphTensorData *tdt = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:tb
                                        shape:@[ @(C_blk) ]
                                     dataType:MPSDataTypeInt32];
                        MPSGraphTensorData *tdn = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:nb
                                        shape:@[ @(C_blk * 27u) ]
                                     dataType:MPSDataTypeInt32];
                        MPSGraphTensorData *tdf = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:fb
                                        shape:@[ @(C_blk), @(mc), @3 ]
                                     dataType:MPSDataTypeFloat32];
                        MPSGraphTensorData *tdu = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:ub
                                        shape:@[ @(C_blk), @(mc) ]
                                     dataType:MPSDataTypeFloat32];
                        [out_fbufs addObject:fb];
                        [out_ubufs addObject:ub];
                        [feeds addObject:@{ax : td_ax, am : td_am, tt : tdt, tn : tdn}];
                        [results addObject:@{tf : tdf, tu : tdu}];
                    }

                    MPSGraph *tg = nil;
                    NSDictionary *tfeeds = nil, *tresults = nil;
                    id<MTLBuffer> tail_fb = nil, tail_ub = nil;
                    if (rem > 0u) {
                        MPSGraphTensor *tax = nil, *tam = nil, *ttt = nil,
                                       *ttn = nil, *ttf = nil, *ttu = nil;
                        tg = make_lj_chunk_graph(rem, ncells, mc, st->box_L,
                                                 2.5f, vc, fc, &tax, &tam, &ttt,
                                                 &ttn, &ttf, &ttu);
                        id<MTLBuffer> tb =
                            new_shared((size_t)rem * sizeof(int32_t));
                        id<MTLBuffer> nb =
                            new_shared((size_t)rem * 27u * sizeof(int32_t));
                        tail_fb =
                            new_shared((size_t)rem * mc * 3u * sizeof(float));
                        tail_ub =
                            new_shared((size_t)rem * mc * sizeof(float));
                        int32_t *tp = (int32_t *)tb.contents;
                        int32_t *np = (int32_t *)nb.contents;
                        for (uint32_t k = 0u; k < rem; k++) {
                            uint32_t cid = nfull * C_blk + k;
                            tp[k] = (int32_t)cid;
                            uint32_t cz = cid / (nc * nc);
                            uint32_t r = cid - cz * nc * nc;
                            uint32_t cy = r / nc, cx = r - cy * nc;
                            uint32_t o = 0u;
                            for (int dz = -1; dz <= 1; dz++) {
                                uint32_t ncz = (uint32_t)(((int)cz + dz + (int)nc) % (int)nc);
                                for (int dy = -1; dy <= 1; dy++) {
                                    uint32_t ncy = (uint32_t)(((int)cy + dy + (int)nc) % (int)nc);
                                    for (int dx = -1; dx <= 1; dx++) {
                                        uint32_t ncx = (uint32_t)(((int)cx + dx + (int)nc) % (int)nc);
                                        np[k * 27u + o++] =
                                            (int32_t)(ncz * nc * nc + ncy * nc + ncx);
                                    }
                                }
                            }
                        }
                        MPSGraphTensorData *tdt = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:tb
                                        shape:@[ @(rem) ]
                                     dataType:MPSDataTypeInt32];
                        MPSGraphTensorData *tdn = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:nb
                                        shape:@[ @(rem * 27u) ]
                                     dataType:MPSDataTypeInt32];
                        MPSGraphTensorData *tdf = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:tail_fb
                                        shape:@[ @(rem), @(mc), @3 ]
                                     dataType:MPSDataTypeFloat32];
                        MPSGraphTensorData *tdu = [[MPSGraphTensorData alloc]
                            initWithMTLBuffer:tail_ub
                                        shape:@[ @(rem), @(mc) ]
                                     dataType:MPSDataTypeFloat32];
                        tfeeds = @{tax : td_ax, tam : td_am, ttt : tdt, ttn : tdn};
                        tresults = @{ttf : tdf, ttu : tdu};
                    }

                    const MPSGraphOptimization opts[2] = {
                        MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
                    const char *olbl[2] = {"L1", "L0"};
                    int max_oi = (ncells <= 16384u) ? 2 : 1;
                    int min_ex = (ncells <= 16384u) ? 0 : 1;
                    for (int oi = 0; oi < max_oi; oi++) {
                        for (int ex = min_ex; ex < 2; ex++) {
                            NSString *nm = [NSString
                                stringWithFormat:@"mpsg.lj.%s%s",
                                                 ex ? "ex" : "", olbl[oi]];
                            BMVsNbodyCand *cand = compile_chunk_cand(
                                nm, NB_CAND_MPSG_LJ, C_blk, g, feeds, results,
                                tg, tfeeds, tresults, opts[oi], ex);
                            if (cand != nil) {
                                cand.chunkOutFBufs = out_fbufs;
                                cand.chunkOutUBufs = out_ubufs;
                                cand.tailOutFBuf = tail_fb;
                                cand.tailOutUBuf = tail_ub;
                                [cands addObject:cand];
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Candidate & Ours Execution Runners
// ---------------------------------------------------------------------------

static bm_status run_cand_once(nb_vs_state *st, BMVsNbodyCand *cand,
                               int use_event, double *gpu_ns_out)
{
    if (gpu_ns_out) *gpu_ns_out = 0.0;
    if (cand.isCpu) {
        switch (cand.kind) {
        case NB_CAND_VFORCE_F32:
            run_vforce_direct_f32(st, cand.tileB);
            return BM_OK;
        case NB_CAND_VFORCE_F64:
            run_vforce_direct_f64(st, cand.tileB);
            return BM_OK;
        case NB_CAND_VFORCE_VERLET:
            run_vforce_verlet_f32(st);
            return BM_OK;
        case NB_CAND_ACCEL_LJ:
            run_accel_lj_10c(st);
            return BM_OK;
        default:
            return BM_ERR_ARG;
        }
    }

    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_nb_queue];
        if (mcb == nil) {
            return BM_ERR_METAL;
        }

        if (cand.kind == NB_CAND_MPSG_DIRECT) {
            NSUInteger nfull = cand.chunkFeeds.count;
            if (cand.useExec) {
                for (NSUInteger ci = 0u; ci < nfull; ci++) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.execIn[ci]
                                        resultsArray:cand.execOut[ci]
                                 executionDescriptor:nil];
                }
                if (cand.tailExec != nil) {
                    [cand.tailExec encodeToCommandBuffer:mcb
                                             inputsArray:cand.tailExecIn
                                            resultsArray:cand.tailExecOut
                                     executionDescriptor:nil];
                }
            } else {
                for (NSUInteger ci = 0u; ci < nfull; ci++) {
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.chunkFeeds[ci]
                                     targetOperations:nil
                                    resultsDictionary:cand.chunkResults[ci]
                                  executionDescriptor:cand.execDesc];
                }
                if (cand.tailGraph != nil) {
                    [cand.tailGraph encodeToCommandBuffer:mcb
                                                    feeds:cand.tailFeeds
                                         targetOperations:nil
                                        resultsDictionary:cand.tailResults
                                      executionDescriptor:cand.execDesc];
                }
            }
            return wait_cb(mcb, use_event, gpu_ns_out);
        }

        if (cand.kind == NB_CAND_MPSG_LJ) {
            pack_mpsg_lj_cells(st);
            NSUInteger nfull = cand.chunkFeeds.count;
            if (cand.useExec) {
                for (NSUInteger ci = 0u; ci < nfull; ci++) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.execIn[ci]
                                        resultsArray:cand.execOut[ci]
                                 executionDescriptor:nil];
                }
                if (cand.tailExec != nil) {
                    [cand.tailExec encodeToCommandBuffer:mcb
                                             inputsArray:cand.tailExecIn
                                            resultsArray:cand.tailExecOut
                                     executionDescriptor:nil];
                }
            } else {
                for (NSUInteger ci = 0u; ci < nfull; ci++) {
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.chunkFeeds[ci]
                                     targetOperations:nil
                                    resultsDictionary:cand.chunkResults[ci]
                                  executionDescriptor:cand.execDesc];
                }
                if (cand.tailGraph != nil) {
                    [cand.tailGraph encodeToCommandBuffer:mcb
                                                    feeds:cand.tailFeeds
                                         targetOperations:nil
                                        resultsDictionary:cand.tailResults
                                      executionDescriptor:cand.execDesc];
                }
            }
            bm_status rc = wait_cb(mcb, use_event, gpu_ns_out);
            if (rc == BM_OK) {
                uint32_t mc = st->lj_max_per_cell;
                uint32_t C_blk = cand.tileB;
                uint32_t ncells = st->lj_ncells;
                const uint32_t *cstart = st->b_lj_cstart;
                const uint32_t *cmap = st->b_lj_cidx_map;
                bm_nbody_vec4f *out = st->b_out32;
                NSArray<id<MTLBuffer>> *fbufs = cand.chunkOutFBufs;
                NSArray<id<MTLBuffer>> *ubufs = cand.chunkOutUBufs;
                id<MTLBuffer> tfbuf = cand.tailOutFBuf;
                id<MTLBuffer> tubuf = cand.tailOutUBuf;
                double ut_part[NB_VS_CPU_PARTS];
                memset(ut_part, 0, sizeof ut_part);
                double *ut_ptr = ut_part;
                dispatch_queue_t q =
                    dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
                dispatch_apply(NB_VS_CPU_PARTS, q, ^(size_t p) {
                    uint32_t c0 =
                        (uint32_t)(((uint64_t)ncells * p) / NB_VS_CPU_PARTS);
                    uint32_t c1 = (uint32_t)(((uint64_t)ncells * (p + 1u)) /
                                             NB_VS_CPU_PARTS);
                    double u_loc = 0.0;
                    for (uint32_t cid = c0; cid < c1; cid++) {
                        uint32_t ci = cid / C_blk;
                        uint32_t k = cid - ci * C_blk;
                        const float *fp =
                            (ci < nfull) ? (const float *)fbufs[ci].contents
                                         : (const float *)tfbuf.contents;
                        const float *up =
                            (ci < nfull) ? (const float *)ubufs[ci].contents
                                         : (const float *)tubuf.contents;
                        uint32_t cnt = cstart[cid];
                        if (cnt > mc) cnt = mc;
                        for (uint32_t s = 0u; s < cnt; s++) {
                            size_t lf = (size_t)k * mc + s;
                            uint32_t oi = cmap[(size_t)cid * mc + s];
                            float uv = up[lf];
                            out[oi] = (bm_nbody_vec4f){fp[3u * lf + 0u],
                                                       fp[3u * lf + 1u],
                                                       fp[3u * lf + 2u], uv};
                            u_loc += (double)uv;
                        }
                    }
                    ut_ptr[p] = u_loc;
                });
                double utot = 0.0;
                for (uint32_t p = 0u; p < NB_VS_CPU_PARTS; p++) {
                    utot += ut_part[p];
                }
                memset(&st->b_thermo_host, 0, sizeof st->b_thermo_host);
                st->b_thermo_host.potential_energy = utot;
            }
            return rc;
        }

        if (cand.kind == NB_CAND_MPSG_VERLET) {
            for (uint32_t step = 0u; step < st->n_steps; step++) {
                if (cand.useExec) {
                    [cand.kdExec encodeToCommandBuffer:mcb
                                           inputsArray:cand.verletKdIn[step]
                                          resultsArray:cand.verletKdOut[step]
                                   executionDescriptor:nil];
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.verletFIn[step]
                                        resultsArray:cand.verletFOut[step]
                                 executionDescriptor:nil];
                    [cand.k2Exec encodeToCommandBuffer:mcb
                                           inputsArray:cand.verletK2In[step]
                                          resultsArray:cand.verletK2Out[step]
                                   executionDescriptor:nil];
                } else {
                    [cand.kdGraph encodeToCommandBuffer:mcb
                                                  feeds:cand.verletKdIn[step]
                                       targetOperations:nil
                                      resultsDictionary:cand.verletKdOut[step]
                                    executionDescriptor:cand.execDesc];
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.verletFIn[step]
                                     targetOperations:nil
                                    resultsDictionary:cand.verletFOut[step]
                                  executionDescriptor:cand.execDesc];
                    [cand.k2Graph encodeToCommandBuffer:mcb
                                                  feeds:cand.verletK2In[step]
                                       targetOperations:nil
                                      resultsDictionary:cand.verletK2Out[step]
                                    executionDescriptor:cand.execDesc];
                }
            }
            return wait_cb(mcb, use_event, gpu_ns_out);
        }
        return BM_ERR_ARG;
    }
}

static bm_status run_ours_once(nb_vs_state *st, int use_event,
                               double *gpu_ns_out)
{
    if (gpu_ns_out) *gpu_ns_out = 0.0;
    if (st->is_cpu_case) {
        return bm_cpu_nbody_direct_f64(&st->direct_desc, st->o_pos64,
                                       st->o_out64, 0u);
    }
    if (st->is_hetero) {
        if (st->which == NB_VS_HETERO_DIRECT_F32) {
            return bm_gpu_nbody_direct(st->eng, &st->direct_desc,
                                       (__bridge void *)st->o_pos,
                                       (__bridge void *)st->o_out, gpu_ns_out);
        }
        return bm_gpu_nbody_lj_forces(
            st->eng, &st->lj_desc, (__bridge void *)st->o_pos,
            (__bridge void *)st->o_out, &st->o_thermo_host, gpu_ns_out);
    }

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [g_nb_queue commandBuffer];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status rc = BM_OK;
        switch (st->which) {
        case NB_VS_GPU_DIRECT_F32:
            rc = bm_gpu_nbody_direct_encode(
                st->eng, (__bridge void *)cb, &st->direct_desc,
                (__bridge void *)st->o_pos, 0u, (__bridge void *)st->o_out, 0u);
            break;
        case NB_VS_GPU_VERLET_F32:
            rc = bm_gpu_nbody_verlet_steps_encode(
                st->eng, (__bridge void *)cb, &st->verlet_desc,
                (__bridge void *)st->o_pos, 0u, (__bridge void *)st->o_vel, 0u,
                (__bridge void *)st->o_acc_in, 0u,
                (__bridge void *)st->o_pos_out, 0u,
                (__bridge void *)st->o_vel_out, 0u, NULL, 0u);
            break;
        case NB_VS_GPU_LJ_F32:
            rc = bm_gpu_nbody_lj_forces_encode(
                st->eng, (__bridge void *)cb, &st->lj_desc,
                (__bridge void *)st->o_pos, 0u, (__bridge void *)st->o_out, 0u,
                (__bridge void *)st->o_thermo, 0u);
            break;
        default:
            return BM_ERR_ARG;
        }
        if (rc != BM_OK) {
            return rc;
        }
        rc = wait_cb(cb, use_event, gpu_ns_out);
        if (rc == BM_OK && st->which == NB_VS_GPU_LJ_F32) {
            const float *tp = (const float *)st->o_thermo.contents;
            st->o_thermo_host.potential_energy = (double)tp[0];
            for (int k = 0; k < 6; k++) {
                st->o_thermo_host.virial[k] = (double)tp[1 + k];
            }
        }
        return rc;
    }
}

static bm_status trial_cand(nb_vs_state *st, BMVsNbodyCand *cand, int use_event,
                            double first_ns, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    int warms = 0;
    while (warms < 2 ||
           (bm_cpu_now_ns() - w0 < NB_VS_TRIAL_WARM_NS && warms < 64 &&
            first_ns < 5e7)) {
        bm_status rc = run_cand_once(st, cand, use_event, NULL);
        if (rc != BM_OK) return rc;
        warms++;
    }
    double walls[NB_VS_TRIAL_SAMPLES];
    double gpus[NB_VS_TRIAL_SAMPLES];
    for (int i = 0; i < NB_VS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_cand_once(st, cand, use_event, gpu_ns_out ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, NB_VS_TRIAL_SAMPLES);
    if (gpu_ns_out) {
        *gpu_ns_out = median_double(gpus, NB_VS_TRIAL_SAMPLES);
    }
    return BM_OK;
}

static bm_status trial_ours(nb_vs_state *st, int use_event, double *wall_ns_out,
                            double *gpu_ns_out)
{
    uint64_t w0 = bm_cpu_now_ns();
    int min_warms = st->is_hetero ? 5 : 2;
    int warms = 0;
    while (warms < min_warms ||
           (bm_cpu_now_ns() - w0 < NB_VS_TRIAL_WARM_NS && warms < 64)) {
        bm_status rc = run_ours_once(st, use_event, NULL);
        if (rc != BM_OK) return rc;
        warms++;
    }
    double walls[NB_VS_TRIAL_SAMPLES];
    double gpus[NB_VS_TRIAL_SAMPLES];
    for (int i = 0; i < NB_VS_TRIAL_SAMPLES; i++) {
        double gns = 0.0;
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc =
            run_ours_once(st, use_event, gpu_ns_out ? &gns : NULL);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        walls[i] = (double)(t1 - t0);
        gpus[i] = gns;
    }
    *wall_ns_out = median_double(walls, NB_VS_TRIAL_SAMPLES);
    if (gpu_ns_out) {
        *gpu_ns_out = median_double(gpus, NB_VS_TRIAL_SAMPLES);
    }
    return BM_OK;
}

static bm_status nb_vs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    nb_vs_state *st = (nb_vs_state *)ptr;
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st, st->ours_use_event, NULL)
                           : run_cand_once(st, st->winner, st->winner.useEvent,
                                           NULL);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Prepare Entry Point (6 Cases)
// ---------------------------------------------------------------------------

bm_status vs_nbody_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size)
{
    if (!request || !pair || !request->name) {
        return BM_ERR_ARG;
    }
    memset(pair, 0, sizeof *pair);

    nb_vs_case which;
    if (strcmp(request->name, "gpu.nbody.direct.f32") == 0) {
        which = NB_VS_GPU_DIRECT_F32;
    } else if (strcmp(request->name, "nbody.hetero.direct.f32") == 0) {
        which = NB_VS_HETERO_DIRECT_F32;
    } else if (strcmp(request->name, "cpu.nbody.direct.f64") == 0) {
        which = NB_VS_CPU_DIRECT_F64;
    } else if (strcmp(request->name, "gpu.nbody.verlet.f32") == 0) {
        which = NB_VS_GPU_VERLET_F32;
    } else if (strcmp(request->name, "gpu.nbody.lj.f32") == 0) {
        which = NB_VS_GPU_LJ_F32;
    } else if (strcmp(request->name, "nbody.hetero.lj.f32") == 0) {
        which = NB_VS_HETERO_LJ_F32;
    } else {
        snprintf(message, message_size, "unknown nbody case: %s",
                 request->name);
        return BM_ERR_ARG;
    }

    nb_vs_state *st = calloc(1u, sizeof *st);
    if (!st) {
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->is_hetero =
        (which == NB_VS_HETERO_DIRECT_F32 || which == NB_VS_HETERO_LJ_F32);
    st->is_cpu_case = (which == NB_VS_CPU_DIRECT_F64);
    st->G = 1.0f;
    st->eps = 0.05f;
    st->dt = 0.001f;

    if (which == NB_VS_GPU_VERLET_F32) {
        if (request->dim_count != 2 || request->dims[0] < 16u ||
            request->dims[0] > 65536u || request->dims[1] < 1u ||
            request->dims[1] > 100u) {
            snprintf(message, message_size, "%s requires N x n_steps",
                     request->name);
            nb_vs_release(st);
            return BM_ERR_ARG;
        }
        st->n = (uint32_t)request->dims[0];
        st->n_steps = (uint32_t)request->dims[1];
    } else {
        if (request->dim_count != 1 || request->dims[0] < 16u ||
            request->dims[0] > 1048576u) {
            snprintf(message, message_size, "%s requires N", request->name);
            nb_vs_release(st);
            return BM_ERR_ARG;
        }
        st->n = (uint32_t)request->dims[0];
        st->n_steps = 1u;
    }

    if (!st->is_cpu_case) {
        bm_status rc = open_nb_metal(message, message_size);
        if (rc != BM_OK) {
            nb_vs_release(st);
            return rc;
        }
        bm_nbody_mode mode = st->is_hetero ? BM_NBODY_HETERO : BM_NBODY_GPU;
        rc = bm_gpu_nbody_create((__bridge void *)g_nb_dev,
                                 (__bridge void *)g_nb_queue, mode, &st->eng,
                                 message, message_size);
        if (rc != BM_OK) {
            nb_vs_release(st);
            return rc;
        }
    }

    nb_vs_ref ref = {0};
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    bm_status rc = BM_OK;

    @autoreleasepool {
        uint32_t n = st->n;
        switch (which) {
        case NB_VS_GPU_DIRECT_F32:
        case NB_VS_HETERO_DIRECT_F32: {
            st->direct_desc = (bm_nbody_direct_desc){
                .n = n, .G = st->G, .eps = st->eps, .compute_potential = 0u};
            size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
            st->o_pos = new_shared(v4b);
            st->o_out = new_shared(v4b);
            st->b_x = new_shared((size_t)n * 3u * sizeof(float));
            st->b_m = new_shared((size_t)n * sizeof(float));
            st->b_out = new_shared((size_t)n * 3u * sizeof(float));
            st->b_sx32 = malloc((size_t)n * sizeof(float));
            st->b_sy32 = malloc((size_t)n * sizeof(float));
            st->b_sz32 = malloc((size_t)n * sizeof(float));
            st->b_sm32 = malloc((size_t)n * sizeof(float));
            st->b_out32 = malloc(v4b);
            st->b_scratch32 =
                malloc((size_t)NB_VS_CPU_PARTS * 6u * 1024u * sizeof(float));
            if (!st->o_pos || !st->o_out || !st->b_x || !st->b_m || !st->b_out ||
                !st->b_sx32 || !st->b_sy32 || !st->b_sz32 || !st->b_sm32 ||
                !st->b_out32 || !st->b_scratch32) {
                rc = BM_ERR_MEMORY;
                break;
            }
            bm_nbody_vec4f *pp = (bm_nbody_vec4f *)st->o_pos.contents;
            fill_plummer_f32(pp, n, 0x10301ull ^ n);
            float *xp = (float *)st->b_x.contents;
            float *mp = (float *)st->b_m.contents;
            for (uint32_t i = 0u; i < n; i++) {
                xp[3u * i + 0u] = pp[i].x;
                xp[3u * i + 1u] = pp[i].y;
                xp[3u * i + 2u] = pp[i].z;
                mp[i] = pp[i].w;
                st->b_sx32[i] = pp[i].x;
                st->b_sy32[i] = pp[i].y;
                st->b_sz32[i] = pp[i].z;
                st->b_sm32[i] = pp[i].w;
            }
            rc = build_direct_f32_ref(st, &ref);
            ideal_bytes = 2.0 * (double)v4b;
            ideal_flops = 20.0 * (double)n * (double)n;
            break;
        }
        case NB_VS_CPU_DIRECT_F64: {
            st->direct_desc = (bm_nbody_direct_desc){
                .n = n, .G = 1.0, .eps = 0.05, .compute_potential = 0u};
            size_t v4b = (size_t)n * sizeof(bm_nbody_vec4d);
            st->o_pos64 = malloc(v4b);
            st->o_out64 = malloc(v4b);
            st->b_out64 = malloc(v4b);
            st->b_sx64 = malloc((size_t)n * sizeof(double));
            st->b_sy64 = malloc((size_t)n * sizeof(double));
            st->b_sz64 = malloc((size_t)n * sizeof(double));
            st->b_sm64 = malloc((size_t)n * sizeof(double));
            st->b_scratch64 =
                malloc((size_t)NB_VS_CPU_PARTS * 6u * 1024u * sizeof(double));
            if (!st->o_pos64 || !st->o_out64 || !st->b_out64 || !st->b_sx64 ||
                !st->b_sy64 || !st->b_sz64 || !st->b_sm64 || !st->b_scratch64) {
                rc = BM_ERR_MEMORY;
                break;
            }
            fill_plummer_f64(st->o_pos64, n, 0x10364ull ^ n);
            for (uint32_t i = 0u; i < n; i++) {
                st->b_sx64[i] = st->o_pos64[i].x;
                st->b_sy64[i] = st->o_pos64[i].y;
                st->b_sz64[i] = st->o_pos64[i].z;
                st->b_sm64[i] = st->o_pos64[i].w;
            }
            rc = build_direct_f64_ref(st, &ref);
            ideal_bytes = 2.0 * (double)v4b;
            ideal_flops = 20.0 * (double)n * (double)n;
            break;
        }
        case NB_VS_GPU_VERLET_F32: {
            st->verlet_desc = (bm_nbody_verlet_desc){.n = n,
                                                     .n_steps = st->n_steps,
                                                     .G = st->G,
                                                     .eps = st->eps,
                                                     .dt = st->dt,
                                                     .compute_potential = 0u};
            st->direct_desc = (bm_nbody_direct_desc){
                .n = n, .G = st->G, .eps = st->eps, .compute_potential = 0u};
            size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
            size_t v3b = (size_t)n * 3u * sizeof(float);
            st->o_pos = new_shared(v4b);
            st->o_vel = new_shared(v4b);
            st->o_acc_in = new_shared(v4b);
            st->o_pos_out = new_shared(v4b);
            st->o_vel_out = new_shared(v4b);
            st->b_x = new_shared(v3b);
            st->b_v = new_shared(v3b);
            st->b_a0 = new_shared(v3b);
            st->b_m = new_shared((size_t)n * sizeof(float));
            st->b_x_pp[0] = new_shared(v3b);
            st->b_x_pp[1] = new_shared(v3b);
            st->b_v_pp[0] = new_shared(v3b);
            st->b_v_pp[1] = new_shared(v3b);
            st->b_a_cur = new_shared(v3b);
            st->b_pos32 = malloc(v4b);
            st->b_vel32 = malloc(v4b);
            st->b_a032 = malloc(v4b);
            st->b_pout32 = malloc(v4b);
            st->b_vout32 = malloc(v4b);
            st->b_out32 = malloc(v4b);
            st->b_sx32 = malloc((size_t)n * sizeof(float));
            st->b_sy32 = malloc((size_t)n * sizeof(float));
            st->b_sz32 = malloc((size_t)n * sizeof(float));
            st->b_sm32 = malloc((size_t)n * sizeof(float));
            st->b_scratch32 =
                malloc((size_t)NB_VS_CPU_PARTS * 6u * 1024u * sizeof(float));
            if (!st->o_pos || !st->o_vel || !st->o_acc_in || !st->o_pos_out ||
                !st->o_vel_out || !st->b_x || !st->b_v || !st->b_a0 || !st->b_m ||
                !st->b_x_pp[0] || !st->b_x_pp[1] || !st->b_v_pp[0] ||
                !st->b_v_pp[1] || !st->b_a_cur || !st->b_pos32 || !st->b_vel32 ||
                !st->b_a032 || !st->b_pout32 || !st->b_vout32 || !st->b_out32 ||
                !st->b_sx32 || !st->b_sy32 || !st->b_sz32 || !st->b_sm32 ||
                !st->b_scratch32) {
                rc = BM_ERR_MEMORY;
                break;
            }
            bm_nbody_vec4f *pp = (bm_nbody_vec4f *)st->o_pos.contents;
            bm_nbody_vec4f *vp = (bm_nbody_vec4f *)st->o_vel.contents;
            bm_nbody_vec4f *ap = (bm_nbody_vec4f *)st->o_acc_in.contents;
            fill_plummer_f32(pp, n, 0x10304ull ^ n);
            uint64_t vrng = 0x10305ull ^ n;
            for (uint32_t i = 0u; i < n; i++) {
                vp[i] = (bm_nbody_vec4f){(float)(0.2 * (rng_u01(&vrng) - 0.5)),
                                         (float)(0.2 * (rng_u01(&vrng) - 0.5)),
                                         (float)(0.2 * (rng_u01(&vrng) - 0.5)),
                                         0.0f};
            }
            // Precompute exact initial acceleration a0 once outside timing
            rc = bm_cpu_nbody_direct(&st->direct_desc, pp, ap, 0u);
            if (rc != BM_OK) break;

            memcpy(st->b_pos32, pp, v4b);
            memcpy(st->b_vel32, vp, v4b);
            memcpy(st->b_a032, ap, v4b);
            float *bx = (float *)st->b_x.contents;
            float *bv = (float *)st->b_v.contents;
            float *ba = (float *)st->b_a0.contents;
            float *bm = (float *)st->b_m.contents;
            for (uint32_t i = 0u; i < n; i++) {
                bx[3u * i + 0u] = pp[i].x; bx[3u * i + 1u] = pp[i].y; bx[3u * i + 2u] = pp[i].z;
                bv[3u * i + 0u] = vp[i].x; bv[3u * i + 1u] = vp[i].y; bv[3u * i + 2u] = vp[i].z;
                ba[3u * i + 0u] = ap[i].x; ba[3u * i + 1u] = ap[i].y; ba[3u * i + 2u] = ap[i].z;
                bm[i] = pp[i].w;
                st->b_sm32[i] = pp[i].w;
            }
            rc = build_verlet_f32_ref(st, &ref);
            ideal_bytes = 4.0 * (double)v4b;
            ideal_flops = 20.0 * (double)n * (double)n * (double)st->n_steps;
            break;
        }
        case NB_VS_GPU_LJ_F32:
        case NB_VS_HETERO_LJ_F32: {
            float L = (float)cbrt((double)n / 0.80);
            if (L < 6.0f) L = 6.0f;
            st->box_L = L;
            st->lj_desc = (bm_nbody_lj_desc){.n = n,
                                             .lx = L,
                                             .ly = L,
                                             .lz = L,
                                             .sigma = 1.0f,
                                             .eps = 1.0f,
                                             .r_cut = 2.5f,
                                             .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
            uint32_t nc = (uint32_t)floor((double)L / 2.5);
            if (nc < 1u) nc = 1u;
            st->lj_nx = st->lj_ny = st->lj_nz = nc;
            st->lj_ncells = nc * nc * nc;

            size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
            st->o_pos = new_shared(v4b);
            st->o_out = new_shared(v4b);
            st->o_thermo = new_shared(BM_NBODY_LJ_THERMO_FLOATS * sizeof(float));
            st->b_pos32 = malloc(v4b);
            st->b_out32 = malloc(v4b);
            st->b_lj_pcell = malloc((size_t)n * sizeof(uint32_t));
            st->b_lj_hist = malloc((size_t)NB_VS_CPU_PARTS * st->lj_ncells *
                                   sizeof(uint32_t));
            st->b_lj_cstart =
                malloc(((size_t)st->lj_ncells + 1u) * sizeof(uint32_t));
            st->b_lj_sorig = malloc((size_t)n * sizeof(uint32_t));
            st->b_lj_spos = malloc(v4b);
            st->b_lj_th_scratch =
                malloc((size_t)NB_VS_CPU_PARTS * 4096u * sizeof(float));
            if (!st->o_pos || !st->o_out || !st->o_thermo || !st->b_pos32 ||
                !st->b_out32 || !st->b_lj_pcell || !st->b_lj_hist ||
                !st->b_lj_cstart || !st->b_lj_sorig || !st->b_lj_spos ||
                !st->b_lj_th_scratch) {
                rc = BM_ERR_MEMORY;
                break;
            }
            bm_nbody_vec4f *pp = (bm_nbody_vec4f *)st->o_pos.contents;
            fill_lj_liquid_f32(pp, n, L, 0x10306ull ^ n);
            memcpy(st->b_pos32, pp, v4b);
            rc = build_lj_f32_ref(st, &ref);
            ideal_bytes = 2.0 * (double)v4b;
            // ~52 interacting neighbors/particle * 30 FLOPs + ~285 distance checks * 9 FLOPs
            ideal_flops = (double)n * 4100.0;
            break;
        }
        }

        if (rc != BM_OK) {
            snprintf(message, message_size, "%s setup failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            nb_vs_release(st);
            return rc;
        }

        // 2. Build all Apple baseline candidates
        NSMutableArray<BMVsNbodyCand *> *cands = [NSMutableArray new];
        switch (which) {
        case NB_VS_GPU_DIRECT_F32:
        case NB_VS_HETERO_DIRECT_F32:
            build_direct_f32_cands(st, cands);
            break;
        case NB_VS_CPU_DIRECT_F64:
            build_direct_f64_cands(st, cands);
            break;
        case NB_VS_GPU_VERLET_F32:
            build_verlet_f32_cands(st, cands);
            break;
        case NB_VS_GPU_LJ_F32:
        case NB_VS_HETERO_LJ_F32:
            build_lj_f32_cands(st, cands);
            break;
        }

        if (cands.count == 0u) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidates built", request->name);
            ref_free(&ref);
            nb_vs_release(st);
            return BM_ERR_METAL;
        }

        // 3. Verify and trial every Apple candidate
        NSMutableArray<NSString *> *trial_names = [NSMutableArray new];
        double trial_walls[32];
        double trial_shown[32];
        int trial_cnt = 0;
        int chosen_idx = -1;
        BMVsNbodyCand *winner = nil;
        double best_shown = INFINITY, best_wall = INFINITY, winner_gpu = 0.0;
        NSString *chosen_name = nil;

        for (BMVsNbodyCand *cand in cands) {
            if (st->b_out) memset(st->b_out.contents, 0, st->b_out.length);
            for (id<MTLBuffer> cb in cand.chunkOutFBufs) {
                memset(cb.contents, 0, cb.length);
            }
            if (cand.tailOutFBuf) {
                memset(cand.tailOutFBuf.contents, 0, cand.tailOutFBuf.length);
            }
            if (st->b_out32) memset(st->b_out32, 0, (size_t)n * sizeof(bm_nbody_vec4f));
            if (st->b_out64) memset(st->b_out64, 0, (size_t)n * sizeof(bm_nbody_vec4d));
            uint64_t t0 = bm_cpu_now_ns();
            bm_status s = run_cand_once(st, cand, 0, NULL);
            double first_ns = (double)(bm_cpu_now_ns() - t0);
            if (s != BM_OK) continue;

            int pass = 0;
            char chk[160] = {0};
            verify_side(st, &ref, VS_BASE, cand, 0, &pass, chk, sizeof chk);
            if (!pass) continue;

            double wns = 0.0, gns = 0.0;
            s = trial_cand(st, cand, 0, first_ns, &wns, &gns);
            if (s != BM_OK) continue;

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
                winner_gpu = gns;
                chosen_name = cand.name;
                chosen_idx = idx;
            }
        }

        if (winner == nil) {
            snprintf(message, message_size,
                     "%s: no Apple baseline candidate passed verification",
                     request->name);
            ref_free(&ref);
            nb_vs_release(st);
            return BM_ERR_METAL;
        }

        // 4. Symmetric MTLSharedEvent spin-wait trial on winning GPU baseline
        if (!winner.isCpu) {
            double ev_wall = INFINITY;
            if (trial_cand(st, winner, 1, best_wall, &ev_wall, NULL) == BM_OK) {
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
        st->base_gpu_ns = winner_gpu;

        // 5. Trial our side
        double ours_w = INFINITY, ours_ev = INFINITY, ours_gpu = 0.0;
        rc = trial_ours(st, 0, &ours_w, &ours_gpu);
        if (rc == BM_OK && !st->is_hetero && !st->is_cpu_case) {
            rc = trial_ours(st, 1, &ours_ev, NULL);
            st->ours_use_event = (ours_ev < ours_w) ? 1 : 0;
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: ours trial failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            nb_vs_release(st);
            return rc;
        }
        st->ours_gpu_ns = ours_gpu;

        // 6. Clean verification run on BOTH sides (+ --corrupt check!)
        if (st->o_out) memset(st->o_out.contents, 0, st->o_out.length);
        if (st->o_pos_out) memset(st->o_pos_out.contents, 0, st->o_pos_out.length);
        if (st->o_vel_out) memset(st->o_vel_out.contents, 0, st->o_vel_out.length);
        if (st->o_out64) memset(st->o_out64, 0, (size_t)n * sizeof(bm_nbody_vec4d));
        if (st->b_out) memset(st->b_out.contents, 0, st->b_out.length);
        for (id<MTLBuffer> cb in st->winner.chunkOutFBufs) {
            memset(cb.contents, 0, cb.length);
        }
        if (st->winner.tailOutFBuf) {
            memset(st->winner.tailOutFBuf.contents, 0,
                   st->winner.tailOutFBuf.length);
        }
        if (st->b_out32) memset(st->b_out32, 0, (size_t)n * sizeof(bm_nbody_vec4f));
        if (st->b_out64) memset(st->b_out64, 0, (size_t)n * sizeof(bm_nbody_vec4d));

        rc = run_ours_once(st, st->ours_use_event, NULL);
        if (rc == BM_OK) {
            rc = run_cand_once(st, st->winner, st->winner.useEvent, NULL);
        }
        if (rc != BM_OK) {
            snprintf(message, message_size, "%s: final check run failed: %s",
                     request->name, bm_status_str(rc));
            ref_free(&ref);
            nb_vs_release(st);
            return rc;
        }

        verify_side(st, &ref, VS_OURS, nil, request->corrupt == VS_OURS,
                    &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);
        verify_side(st, &ref, VS_BASE, st->winner, request->corrupt == VS_BASE,
                    &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                    sizeof pair->check[VS_BASE]);

        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 chosen_name.UTF8String);
        pair->trials[0] = '\0';
        {
            int order[32];
            uint8_t used_idx[32] = {0};
            int ord_cnt = 0;
            if (chosen_idx >= 0 && chosen_idx < trial_cnt) {
                order[ord_cnt++] = chosen_idx;
                used_idx[chosen_idx] = 1u;
            }
            int rem[32], rem_cnt = 0;
            for (int i = 0; i < trial_cnt; i++) {
                if (!used_idx[i]) rem[rem_cnt++] = i;
            }
            for (int a = 0; a < rem_cnt; a++) {
                for (int b = a + 1; b < rem_cnt; b++) {
                    int ia = rem[a], ib = rem[b];
                    if (trial_shown[ib] < trial_shown[ia] ||
                        (trial_shown[ib] == trial_shown[ia] &&
                         trial_walls[ib] < trial_walls[ia])) {
                        rem[a] = ib;
                        rem[b] = ia;
                    }
                }
            }
            for (int k = 0; k < rem_cnt; k++) {
                order[ord_cnt++] = rem[k];
            }
            size_t pos = 0u;
            for (int k = 0; k < ord_cnt; k++) {
                int idx = order[k];
                char entry[96];
                int elen = snprintf(entry, sizeof entry, "%s%s=%.4g",
                                    pos == 0u ? "" : " ",
                                    trial_names[(NSUInteger)idx].UTF8String,
                                    trial_walls[idx]);
                if (elen <= 0 || (size_t)elen >= sizeof entry) continue;
                if (pos + (size_t)elen < sizeof pair->trials) {
                    memcpy(pair->trials + pos, entry, (size_t)elen + 1u);
                    pos += (size_t)elen;
                }
            }
        }

        pair->state = st;
        pair->sample = nb_vs_sample;
        pair->release = nb_vs_release;
    }

    ref_free(&ref);
    return BM_OK;
}
