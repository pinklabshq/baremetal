// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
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

#include <baremetal/dem.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define DVS_CPU_THREADS 10u
#define DVS_TRIAL_SAMPLES 3
#define DVS_TRIAL_WARM_NS 15000000ull
#define DVS_SPIN_TIMEOUT_NS 60000000000ull
#define DVS_MAX_CANDS 8
#define DVS_MAX_RAM_BYTES (6ull << 30)
#define DVS_PI 3.14159265358979323846264338327950288
#define DVS_SQRT_5_6 0.91287092917527685576

typedef enum dvs_kind {
    DVS_GPU_BROADPHASE = 0,
    DVS_HETERO_FORCES = 1,
    DVS_GPU_STEP = 2,
    DVS_HETERO_STEP_BATCH = 3,
    DVS_HETERO_CLUMP_STEP = 4,
    DVS_HETERO_DIAGNOSTICS = 5,
} dvs_kind;

typedef enum dvs_cand {
    DC_GCD_10C = 0,
    DC_GCD_1T = 1,
    DC_VDSP_10C = 2,
    DC_MPSG_L1 = 3,
    DC_MPSG_L0 = 4,
    DC_MPSG_EX_L1 = 5,
    DC_MPSG_EX_L0 = 6,
} dvs_cand;

static id<MTLDevice> g_dvs_dev;
static id<MTLCommandQueue> g_dvs_q;
static id<MTLSharedEvent> g_dvs_ev;
static uint64_t g_dvs_sig;

static bm_status dvs_open_metal(char *message, size_t message_size)
{
    if (g_dvs_dev != nil) return BM_OK;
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
    g_dvs_dev = dev;
    g_dvs_q = q;
    g_dvs_ev = ev;
    return BM_OK;
}

static inline int dvs_is_mpsg(dvs_cand c)
{
    return c >= DC_MPSG_L1 && c <= DC_MPSG_EX_L0;
}

static const char *dvs_cand_name(dvs_cand c)
{
    switch (c) {
    case DC_GCD_10C: return "gcd.10c";
    case DC_GCD_1T: return "gcd.1t";
    case DC_VDSP_10C: return "vdsp.10c";
    case DC_MPSG_L1: return "mpsg.l1.ev";
    case DC_MPSG_L0: return "mpsg.l0.ev";
    case DC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case DC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static inline uint64_t dvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double dvs_u01(uint64_t *st)
{
    return (double)(dvs_sm64(st) >> 11) * 0x1.0p-53;
}

static int dvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double dvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> dvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_dvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_dem_buf dvs_buf(id<MTLBuffer> b)
{
    return (bm_dem_buf){(__bridge void *)b, 0u};
}

static bm_status dvs_wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_dvs_sig;
    [mcb encodeSignalEvent:g_dvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_dvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > DVS_SPIN_TIMEOUT_NS) {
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

typedef struct dvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} dvs_mps_bundle;

typedef struct dvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} dvs_mps_args;

static void dvs_mps_bundle_clear(dvs_mps_bundle *b)
{
    b->g = nil;
    b->feed_order = nil;
    b->target_order = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
}

static void dvs_mps_args_clear(dvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int dvs_bundle_compile(dvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    dvs_mps_bundle_clear(b);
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
    for (NSUInteger i = 0u; i < feeds.count; i++) {
        fdict[feeds[i]] = feed_types[i];
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_dvs_dev];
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
        dvs_mps_bundle_clear(b);
        return 0;
    }
    if (b->ex_l1 == nil || b->ex_l0 == nil) {
        dvs_mps_bundle_clear(b);
        return 0;
    }
    return 1;
}

static int dvs_args_bind(dvs_mps_args *a, const dvs_mps_bundle *b,
                         NSArray<MPSGraphTensorData *> *feed_td,
                         NSArray<MPSGraphTensorData *> *target_td)
{
    dvs_mps_args_clear(a);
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
    a->ex_l1_in = i1;
    a->ex_l1_out = o1;
    a->ex_l0_in = i0;
    a->ex_l0_out = o0;
    return 1;
}

static void dvs_encode_bundle(MPSCommandBuffer *mcb, const dvs_mps_bundle *b,
                              const dvs_mps_args *a, dvs_cand c)
{
    if (c == DC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
    } else if (c == DC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
    } else if (c == DC_MPSG_EX_L1) {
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

// ---------------------------------------------------------------------------
// Deterministic Granular Bed & Multi-Sphere Clump Problem Generators
// ---------------------------------------------------------------------------

typedef struct dvs_pair_mat_d {
    double e_star, g_star, beta, damp_coeff, mu_s, mu_r, coh;
    uint32_t rolling_model, cohesion_model;
} dvs_pair_mat_d;

static void dvs_build_pair_mat_d(const bm_dem_material *mats, uint32_t nm,
                                 dvs_pair_mat_d *tab)
{
    for (uint32_t a = 0u; a < nm; a++) {
        for (uint32_t b = 0u; b < nm; b++) {
            const bm_dem_material *ma = &mats[a], *mb = &mats[b];
            double ea = (double)ma->youngs_modulus,
                   eb = (double)mb->youngs_modulus;
            double na = (double)ma->poisson_ratio,
                   nb = (double)mb->poisson_ratio;
            double ga = ea / (2.0 * (1.0 + na)), gb = eb / (2.0 * (1.0 + nb));
            double e_star =
                1.0 / ((1.0 - na * na) / ea + (1.0 - nb * nb) / eb);
            double g_star =
                1.0 / ((2.0 - na) / ga + (2.0 - nb) / gb);
            double rest = sqrt((double)ma->restitution *
                               (double)mb->restitution);
            double beta = 0.0;
            if (rest < 1.0) {
                double ln_e = log(rest > 1e-6 ? rest : 1e-6);
                beta = ln_e / sqrt(ln_e * ln_e + DVS_PI * DVS_PI);
            }
            uint32_t rm = (ma->rolling_model == BM_DEM_ROLL_NONE ||
                           mb->rolling_model == BM_DEM_ROLL_NONE)
                              ? BM_DEM_ROLL_NONE
                              : (ma->rolling_model > mb->rolling_model
                                     ? ma->rolling_model
                                     : mb->rolling_model);
            uint32_t cm = (ma->cohesion_model == BM_DEM_COH_NONE ||
                           mb->cohesion_model == BM_DEM_COH_NONE)
                              ? BM_DEM_COH_NONE
                              : (ma->cohesion_model > mb->cohesion_model
                                     ? ma->cohesion_model
                                     : mb->cohesion_model);
            tab[a * nm + b] = (dvs_pair_mat_d){
                e_star,
                g_star,
                beta,
                -2.0 * DVS_SQRT_5_6 * beta,
                sqrt((double)ma->friction_s * (double)mb->friction_s),
                sqrt((double)ma->friction_r * (double)mb->friction_r),
                sqrt((double)ma->cohesion * (double)mb->cohesion),
                rm,
                cm};
        }
    }
}

static void dvs_make_sphere_bed(uint32_t n, uint32_t batch, uint32_t periodic,
                                float r_min, float r_max, uint64_t seed,
                                bm_dem_grid_desc *grid, float *pos_rad,
                                float *vel_mass, float *omega,
                                uint32_t *mat_ids, uint32_t n_mats)
{
    // Place ~4 spheres per cell on a jittered cubic lattice so every sphere has
    // genuine Hertz-Mindlin overlaps (Z ~ 5-8) while cell occupancy stays <= 8.
    const float cs = 2.0f * r_max + 0.004f;
    const double dx = (double)cs * 0.62;
    uint32_t side = (uint32_t)ceil(cbrt((double)n));
    if (side < 4u) side = 4u;
    const double box_l = (double)side * dx;
    uint32_t gdim = (uint32_t)ceil(box_l / (double)cs);
    if (gdim < 4u) gdim = 4u;
    grid->origin_x = 0.0f;
    grid->origin_y = 0.0f;
    grid->origin_z = 0.0f;
    grid->cell_size = cs;
    grid->nx = gdim;
    grid->ny = gdim;
    grid->nz = gdim;
    grid->periodic = periodic;

    const double lx = (double)gdim * (double)cs;
    const double jit = 0.14 * dx;
    const uint32_t s2 = side * side;
    const double rho = 2500.0;

    for (uint32_t b = 0u; b < batch; b++) {
        float *pb = pos_rad + (size_t)b * n * 4u;
        float *vb = vel_mass + (size_t)b * n * 4u;
        float *wb = omega ? (omega + (size_t)b * n * 4u) : NULL;
        uint32_t *mb = mat_ids ? (mat_ids + (size_t)b * n) : NULL;
        dispatch_apply(
            DVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
                uint64_t rng = seed ^ ((uint64_t)b * 0x9E3779B97F4A7C15ull) ^
                               ((uint64_t)tid * 0xBF58476D1CE4E5B9ull) ^
                               ((uint64_t)n * 0x94D049BB133111EBull);
                for (uint32_t i = lo; i < hi; i++) {
                    uint32_t iz = i / s2;
                    uint32_t rem = i - iz * s2;
                    uint32_t iy = rem / side;
                    uint32_t ix = rem - iy * side;
                    double px =
                        ((double)ix + 0.5) * dx + (2.0 * dvs_u01(&rng) - 1.0) * jit;
                    double py =
                        ((double)iy + 0.5) * dx + (2.0 * dvs_u01(&rng) - 1.0) * jit;
                    double pz =
                        ((double)iz + 0.5) * dx + (2.0 * dvs_u01(&rng) - 1.0) * jit;
                    double margin = (double)r_max * 1.1;
                    if (px < margin) px = margin;
                    if (py < margin) py = margin;
                    if (pz < margin) pz = margin;
                    if (px > lx - margin) px = lx - margin;
                    if (py > lx - margin) py = lx - margin;
                    if (pz > lx - margin) pz = lx - margin;
                    double r =
                        (double)r_min + ((double)r_max - (double)r_min) * dvs_u01(&rng);
                    double m = (4.0 / 3.0) * DVS_PI * r * r * r * rho;
                    pb[4u * i + 0u] = (float)px;
                    pb[4u * i + 1u] = (float)py;
                    pb[4u * i + 2u] = (float)pz;
                    pb[4u * i + 3u] = (float)r;
                    vb[4u * i + 0u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.25);
                    vb[4u * i + 1u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.25);
                    vb[4u * i + 2u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.25);
                    vb[4u * i + 3u] = (float)m;
                    if (wb != NULL) {
                        wb[4u * i + 0u] =
                            (float)((2.0 * dvs_u01(&rng) - 1.0) * 2.0);
                        wb[4u * i + 1u] =
                            (float)((2.0 * dvs_u01(&rng) - 1.0) * 2.0);
                        wb[4u * i + 2u] =
                            (float)((2.0 * dvs_u01(&rng) - 1.0) * 2.0);
                        wb[4u * i + 3u] = 0.0f;
                    }
                    if (mb != NULL) {
                        mb[i] = (uint32_t)(dvs_sm64(&rng) % (uint64_t)n_mats);
                    }
                }
            });
    }
}

static void dvs_make_clump_bed(uint32_t nc, uint32_t sc, uint64_t seed,
                               bm_dem_grid_desc *grid, float *c_pos,
                               float *c_quat, float *c_vel, float *c_omg,
                               float *c_inertia, float *local_spheres)
{
    const float r_sub = 0.020f;
    const float cs = 2.0f * r_sub + 0.004f;
    const double dx = 0.068;
    uint32_t side = (uint32_t)ceil(cbrt((double)nc));
    if (side < 4u) side = 4u;
    const double box_l = (double)side * dx + 0.08;
    uint32_t gdim = (uint32_t)ceil(box_l / (double)cs);
    if (gdim < 4u) gdim = 4u;
    grid->origin_x = 0.0f;
    grid->origin_y = 0.0f;
    grid->origin_z = 0.0f;
    grid->cell_size = cs;
    grid->nx = gdim;
    grid->ny = gdim;
    grid->nz = gdim;
    grid->periodic = BM_DEM_PERIODIC_X | BM_DEM_PERIODIC_Y;

    const uint32_t s2 = side * side;
    const double rho = 2500.0;
    const double m_sub = (4.0 / 3.0) * DVS_PI * r_sub * r_sub * r_sub * rho;
    const double m_tot = m_sub * (double)sc;

    dispatch_apply(
        DVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo =
                (uint32_t)(((uint64_t)nc * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nc * (tid + 1u)) / DVS_CPU_THREADS);
            uint64_t rng = seed ^ ((uint64_t)tid * 0xBF58476D1CE4E5B9ull) ^
                           ((uint64_t)nc * 0x9E3779B97F4A7C15ull);
            for (uint32_t c = lo; c < hi; c++) {
                uint32_t iz = c / s2;
                uint32_t rem = c - iz * s2;
                uint32_t iy = rem / side;
                uint32_t ix = rem - iy * side;
                c_pos[4u * c + 0u] =
                    (float)(0.04 + ((double)ix + 0.5) * dx +
                            (2.0 * dvs_u01(&rng) - 1.0) * 0.008);
                c_pos[4u * c + 1u] =
                    (float)(0.04 + ((double)iy + 0.5) * dx +
                            (2.0 * dvs_u01(&rng) - 1.0) * 0.008);
                c_pos[4u * c + 2u] =
                    (float)(0.04 + ((double)iz + 0.5) * dx +
                            (2.0 * dvs_u01(&rng) - 1.0) * 0.008);
                c_pos[4u * c + 3u] = (float)m_tot;

                double qw = 0.7 + 0.6 * dvs_u01(&rng);
                double qx = 2.0 * dvs_u01(&rng) - 1.0;
                double qy = 2.0 * dvs_u01(&rng) - 1.0;
                double qz = 2.0 * dvs_u01(&rng) - 1.0;
                double invq = 1.0 / sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                c_quat[4u * c + 0u] = (float)(qw * invq);
                c_quat[4u * c + 1u] = (float)(qx * invq);
                c_quat[4u * c + 2u] = (float)(qy * invq);
                c_quat[4u * c + 3u] = (float)(qz * invq);

                c_vel[4u * c + 0u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.2);
                c_vel[4u * c + 1u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.2);
                c_vel[4u * c + 2u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 0.2);
                c_vel[4u * c + 3u] = 0.0f;

                c_omg[4u * c + 0u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 1.5);
                c_omg[4u * c + 1u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 1.5);
                c_omg[4u * c + 2u] = (float)((2.0 * dvs_u01(&rng) - 1.0) * 1.5);
                c_omg[4u * c + 3u] = 0.0f;

                // Asymmetric principal inertia tensor I1 < I2 < I3
                double i0 = 0.45 * m_tot * r_sub * r_sub;
                c_inertia[4u * c + 0u] = (float)(i0 * 0.85);
                c_inertia[4u * c + 1u] = (float)(i0 * 1.15);
                c_inertia[4u * c + 2u] = (float)(i0 * 1.45);
                c_inertia[4u * c + 3u] = 0.0f;

                // Non-spherical tetrahedral / ring constituent offsets
                for (uint32_t s = 0u; s < sc; s++) {
                    float *ls = local_spheres + ((size_t)c * sc + s) * 4u;
                    if (sc == 4u) {
                        static const float tet[4][3] = {
                            {0.012f, 0.010f, 0.008f},
                            {-0.012f, -0.010f, 0.008f},
                            {-0.012f, 0.010f, -0.008f},
                            {0.012f, -0.010f, -0.008f},
                        };
                        ls[0] = tet[s][0];
                        ls[1] = tet[s][1];
                        ls[2] = tet[s][2];
                    } else {
                        double ang = (2.0 * DVS_PI * (double)s) / (double)sc;
                        ls[0] = (float)(0.014 * cos(ang));
                        ls[1] = (float)(0.011 * sin(ang));
                        ls[2] = (s & 1u) ? 0.006f : -0.006f;
                    }
                    ls[3] = r_sub;
                }
            }
        });
}

static inline uint32_t dvs_cell_1d(double x, double o, double cs, uint32_t n,
                                   int per)
{
    double u = (x - o) / cs;
    if (per) {
        double f = floor(u);
        int64_t k = (int64_t)f % (int64_t)n;
        if (k < 0) k += (int64_t)n;
        return (uint32_t)k;
    }
    int64_t k = (int64_t)floor(u);
    if (k < 0) return 0u;
    if ((uint64_t)k >= (uint64_t)n) return n - 1u;
    return (uint32_t)k;
}

static inline uint32_t dvs_cell_1d_f(float x, float o, float cs, uint32_t n,
                                     int per)
{
    if (per) {
        float len = (float)n * cs;
        float rel = x - o;
        float w = rel - floorf(rel / len) * len;
        if (w < 0.0f) w += len;
        if (w >= len) w = 0.0f;
        int32_t ic = (int32_t)floorf(w / cs);
        if (ic < 0) ic = 0;
        else if ((uint32_t)ic >= n) ic = (int32_t)(n - 1u);
        return (uint32_t)ic;
    }
    float fc = floorf((x - o) / cs);
    if (fc < 0.0f) return 0u;
    if (fc >= (float)n) return n - 1u;
    return (uint32_t)fc;
}

static inline double dvs_wrap_d(double d, double L, int per)
{
    if (!per) return d;
    return d - L * floor(d / L + 0.5);
}

static inline float dvs_wrap_f(float d, float L, int per)
{
    if (!per) return d;
    if (fabsf(d) > L) d -= floorf(d / L + 0.5f) * L;
    float hl = 0.5f * L;
    if (d > hl) d -= L;
    else if (d < -hl) d += L;
    return d;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Kernels (Outside Timed Loops)
// ---------------------------------------------------------------------------

static inline void ref_hist_lookup_d(const bm_dem_contact_slot *h, uint32_t hs,
                                     uint32_t pid, double out[3])
{
    out[0] = out[1] = out[2] = 0.0;
    if (!h || hs == 0u) return;
    for (uint32_t s = 0u; s < hs; s++) {
        if (h[s].partner_id == BM_DEM_HIST_EMPTY) break;
        if (h[s].partner_id == pid) {
            out[0] = (double)h[s].dt_x;
            out[1] = (double)h[s].dt_y;
            out[2] = (double)h[s].dt_z;
            return;
        }
    }
}

static inline void ref_hmt_d(double nx, double ny, double nz, double dn,
                             double ell_i, double ell_j, double r_star,
                             double m_star, const double vi[3],
                             const double wi[3], const double vj[3],
                             const double wj[3], const dvs_pair_mat_d *pm,
                             double dt, const double dt_old[3], double f_o[3],
                             double t_o[3], double dt_n[3])
{
    double ax = ell_i * wi[0] + ell_j * wj[0];
    double ay = ell_i * wi[1] + ell_j * wj[1];
    double az = ell_i * wi[2] + ell_j * wj[2];
    double vrx = (vi[0] - vj[0]) + (ay * nz - az * ny);
    double vry = (vi[1] - vj[1]) + (az * nx - ax * nz);
    double vrz = (vi[2] - vj[2]) + (ax * ny - ay * nx);
    double vn = vrx * nx + vry * ny + vrz * nz;
    double vtx = vrx - vn * nx, vty = vry - vn * ny, vtz = vrz - vn * nz;

    double sq_rd = sqrt(r_star * dn);
    double sn = 2.0 * pm->e_star * sq_rd;
    double fn_el = (4.0 / 3.0) * pm->e_star * sq_rd * dn;
    double fn_hmt = fn_el + pm->damp_coeff * sqrt(sn * m_star) * vn;
    double fn = 0.0, fn_fric = 0.0;
    if (pm->cohesion_model == BM_DEM_COH_NONE) {
        fn = fn_hmt > 0.0 ? fn_hmt : 0.0;
        fn_fric = fn;
    } else if (pm->cohesion_model == BM_DEM_COH_LINEAR) {
        fn = fn_hmt - DVS_PI * pm->coh * r_star * dn;
        fn_fric = fn_hmt > 0.0 ? fn_hmt : 0.0;
    } else {
        double fcoh = sqrt(8.0 * DVS_PI * pm->coh * pm->e_star * sq_rd * sq_rd *
                           sq_rd);
        fn = fn_hmt - fcoh;
        fn_fric = fn_hmt > 0.0 ? fn_hmt : 0.0;
    }

    double st = 8.0 * pm->g_star * sq_rd;
    double gt = pm->damp_coeff * sqrt(st * m_star);
    double dot_dn = dt_old[0] * nx + dt_old[1] * ny + dt_old[2] * nz;
    double dtx = (dt_old[0] - dot_dn * nx) + vtx * dt;
    double dty = (dt_old[1] - dot_dn * ny) + vty * dt;
    double dtz = (dt_old[2] - dot_dn * nz) + vtz * dt;
    double ftx = -st * dtx - gt * vtx;
    double fty = -st * dty - gt * vty;
    double ftz = -st * dtz - gt * vtz;
    double ft_lim = pm->mu_s * fn_fric;
    double ft_mag = sqrt(ftx * ftx + fty * fty + ftz * ftz);
    if (ft_mag > ft_lim) {
        if (ft_lim > 0.0 && ft_mag > 0.0) {
            double sc = ft_lim / ft_mag;
            ftx *= sc; fty *= sc; ftz *= sc;
            dtx *= sc; dty *= sc; dtz *= sc;
        } else {
            ftx = fty = ftz = 0.0;
            dtx = dty = dtz = 0.0;
        }
    }
    dt_n[0] = dtx; dt_n[1] = dty; dt_n[2] = dtz;
    f_o[0] = -fn * nx + ftx;
    f_o[1] = -fn * ny + fty;
    f_o[2] = -fn * nz + ftz;
    double tx = ell_i * (ny * ftz - nz * fty);
    double ty = ell_i * (nz * ftx - nx * ftz);
    double tz = ell_i * (nx * fty - ny * ftx);

    if (pm->rolling_model != BM_DEM_ROLL_NONE && pm->mu_r > 0.0 &&
        fn_fric > 0.0) {
        double wrx = wi[0] - wj[0], wry = wi[1] - wj[1], wrz = wi[2] - wj[2];
        double tr_lim = pm->mu_r * r_star * fn_fric;
        if (pm->rolling_model == BM_DEM_ROLL_CDT) {
            double wm = sqrt(wrx * wrx + wry * wry + wrz * wrz);
            if (wm > 0.0) {
                tx -= (wrx / wm) * tr_lim;
                ty -= (wry / wm) * tr_lim;
                tz -= (wrz / wm) * tr_lim;
            }
        } else {
            double kr = st * r_star * r_star;
            double is = 0.4 * m_star * r_star * r_star;
            double coeff = pm->damp_coeff * sqrt(kr * is) + kr * dt;
            double rtx = -coeff * wrx, rty = -coeff * wry, rtz = -coeff * wrz;
            double tm = sqrt(rtx * rtx + rty * rty + rtz * rtz);
            if (tm > tr_lim && tm > 0.0) {
                double sc = tr_lim / tm;
                rtx *= sc; rty *= sc; rtz *= sc;
            }
            tx += rtx; ty += rty; tz += rtz;
        }
    }
    t_o[0] = tx; t_o[1] = ty; t_o[2] = tz;
}

static inline int ref_wall_geom_d(const bm_dem_wall *w, double px, double py,
                                  double pz, double ri, double t_el,
                                  uint32_t flags, double *nx_o, double *ny_o,
                                  double *nz_o, double *dn_o, double *ell_o,
                                  double vw[3], double ww[3])
{
    if (w->type == BM_DEM_WALL_PLANE) {
        double bx = w->b[0], by = w->b[1], bz = w->b[2];
        double p0x = w->a[0], p0y = w->a[1], p0z = w->a[2];
        if (t_el != 0.0 && (flags & BM_DEM_FLAG_NO_WALL_MOVE) == 0u) {
            double vnw = w->c[0] * bx + w->c[1] * by + w->c[2] * bz;
            p0x += vnw * t_el * bx;
            p0y += vnw * t_el * by;
            p0z += vnw * t_el * bz;
        }
        double dist = (px - p0x) * bx + (py - p0y) * by + (pz - p0z) * bz;
        double dn = ri - dist;
        if (dn <= 0.0) return 0;
        *nx_o = -bx; *ny_o = -by; *nz_o = -bz;
        *dn_o = dn;
        *ell_o = dist > 0.0 ? dist : 0.0;
        double rcx = (px - dist * bx) - p0x;
        double rcy = (py - dist * by) - p0y;
        double rcz = (pz - dist * bz) - p0z;
        ww[0] = w->d[0]; ww[1] = w->d[1]; ww[2] = w->d[2];
        vw[0] = w->c[0] + (ww[1] * rcz - ww[2] * rcy);
        vw[1] = w->c[1] + (ww[2] * rcx - ww[0] * rcz);
        vw[2] = w->c[2] + (ww[0] * rcy - ww[1] * rcx);
        return 1;
    }
    if (w->type == BM_DEM_WALL_CYLINDER) {
        double ax = w->b[0], ay = w->b[1], az = w->b[2];
        double rx = px - w->a[0], ry = py - w->a[1], rz = pz - w->a[2];
        double s = rx * ax + ry * ay + rz * az;
        double hlen = w->d[1];
        if (hlen > 0.0 && fabs(s) > hlen) return 0;
        double rvx = rx - s * ax, rvy = ry - s * ay, rvz = rz - s * az;
        double rho = sqrt(rvx * rvx + rvy * rvy + rvz * rvz);
        double R = w->d[0];
        double dn = rho + ri - R;
        if (dn <= 0.0) return 0;
        double nx = rho > 0.0 ? rvx / rho : 1.0;
        double ny = rho > 0.0 ? rvy / rho : 0.0;
        double nz = rho > 0.0 ? rvz / rho : 0.0;
        *nx_o = nx; *ny_o = ny; *nz_o = nz;
        *dn_o = dn;
        *ell_o = (R - rho) > 0.0 ? (R - rho) : 0.0;
        double wa = w->d[2];
        ww[0] = wa * ax; ww[1] = wa * ay; ww[2] = wa * az;
        double rcx = R * nx, rcy = R * ny, rcz = R * nz;
        vw[0] = w->c[0] + (ww[1] * rcz - ww[2] * rcy);
        vw[1] = w->c[1] + (ww[2] * rcx - ww[0] * rcz);
        vw[2] = w->c[2] + (ww[0] * rcy - ww[1] * rcx);
        return 1;
    }
    if (w->type == BM_DEM_WALL_CONE) {
        double ax = w->b[0], ay = w->b[1], az = w->b[2];
        double rx = px - w->a[0], ry = py - w->a[1], rz = pz - w->a[2];
        double s = rx * ax + ry * ay + rz * az;
        double r0 = w->d[0], r1 = w->d[1], zmin = w->d[2], zmax = w->e[0];
        if (s < zmin - ri || s > zmax + ri) return 0;
        double rvx = rx - s * ax, rvy = ry - s * ay, rvz = rz - s * az;
        double rho = sqrt(rvx * rvx + rvy * rvy + rvz * rvz);
        double rhx = rho > 0.0 ? rvx / rho : 1.0;
        double rhy = rho > 0.0 ? rvy / rho : 0.0;
        double rhz = rho > 0.0 ? rvz / rho : 0.0;
        double dz = zmax - zmin, dr = r1 - r0;
        double slen2 = dz * dz + dr * dr;
        double t = ((s - zmin) * dz + (rho - r0) * dr) / slen2;
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        double sc = zmin + t * dz, rc = r0 + t * dr;
        double slen = sqrt(slen2);
        double nx_r = dz / slen, nx_s = -dr / slen;
        double sd = (rho - rc) * nx_r + (s - sc) * nx_s;
        double dn = sd + ri;
        if (dn <= 0.0) return 0;
        *nx_o = nx_r * rhx + nx_s * ax;
        *ny_o = nx_r * rhy + nx_s * ay;
        *nz_o = nx_r * rhz + nx_s * az;
        *dn_o = dn;
        *ell_o = (-sd) > 0.0 ? (-sd) : 0.0;
        double wa = w->e[1];
        ww[0] = wa * ax; ww[1] = wa * ay; ww[2] = wa * az;
        double rcx = rc * rhx, rcy = rc * rhy, rcz = rc * rhz;
        vw[0] = w->c[0] + (ww[1] * rcz - ww[2] * rcy);
        vw[1] = w->c[1] + (ww[2] * rcx - ww[0] * rcz);
        vw[2] = w->c[2] + (ww[0] * rcy - ww[1] * rcx);
        return 1;
    }
    return 0;
}

static inline void ref_axis_nbrs(uint32_t c, uint32_t n, int per,
                                 uint32_t out[3], uint32_t *cnt)
{
    uint32_t k = 0u;
    if (per) {
        if (n == 1u) { out[0] = 0u; k = 1u; }
        else if (n == 2u) { out[0] = 0u; out[1] = 1u; k = 2u; }
        else {
            out[0] = (c == 0u) ? (n - 1u) : (c - 1u);
            out[1] = c;
            out[2] = (c + 1u == n) ? 0u : (c + 1u);
            k = 3u;
        }
    } else {
        if (c > 0u) out[k++] = c - 1u;
        out[k++] = c;
        if (c + 1u < n) out[k++] = c + 1u;
    }
    *cnt = k;
}

static void ref_build_cells(const float *pos_rad, uint32_t n,
                            const bm_dem_grid_desc *g, uint32_t *cell_offsets,
                            uint32_t *cell_particles)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const uint32_t nc = nx * ny * nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    memset(cell_offsets, 0, (size_t)(nc + 1u) * sizeof(uint32_t));
    uint32_t *pcid = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cx = dvs_cell_1d(pos_rad[4u * i + 0u], g->origin_x,
                                  g->cell_size, nx, px);
        uint32_t cy = dvs_cell_1d(pos_rad[4u * i + 1u], g->origin_y,
                                  g->cell_size, ny, py);
        uint32_t cz = dvs_cell_1d(pos_rad[4u * i + 2u], g->origin_z,
                                  g->cell_size, nz, pz);
        uint32_t cid = (cz * ny + cy) * nx + cx;
        pcid[i] = cid;
        cell_offsets[cid + 1u]++;
    }
    for (uint32_t c = 0u; c < nc; c++) cell_offsets[c + 1u] += cell_offsets[c];
    uint32_t *cur = (uint32_t *)malloc((size_t)nc * sizeof(uint32_t));
    memcpy(cur, cell_offsets, (size_t)nc * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        cell_particles[cur[pcid[i]]++] = i;
    }
    free(cur);
    free(pcid);
}

static void dvs_sort_u32(uint32_t *a, uint32_t n)
{
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t v = a[i], j = i;
        while (j > 0u && a[j - 1u] > v) {
            a[j] = a[j - 1u];
            j--;
        }
        a[j] = v;
    }
}

static void ref_build_cells_f32(const float *pos_rad, uint32_t n,
                                const bm_dem_grid_desc *g,
                                uint32_t *cell_offsets,
                                uint32_t *cell_particles)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const uint32_t nc = nx * ny * nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    memset(cell_offsets, 0, (size_t)(nc + 1u) * sizeof(uint32_t));
    uint32_t *pcid = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cx = dvs_cell_1d_f(pos_rad[4u * i + 0u], g->origin_x,
                                    g->cell_size, nx, px);
        uint32_t cy = dvs_cell_1d_f(pos_rad[4u * i + 1u], g->origin_y,
                                    g->cell_size, ny, py);
        uint32_t cz = dvs_cell_1d_f(pos_rad[4u * i + 2u], g->origin_z,
                                    g->cell_size, nz, pz);
        uint32_t cid = (cz * ny + cy) * nx + cx;
        pcid[i] = cid;
        cell_offsets[cid + 1u]++;
    }
    for (uint32_t c = 0u; c < nc; c++) cell_offsets[c + 1u] += cell_offsets[c];
    uint32_t *cur = (uint32_t *)malloc((size_t)nc * sizeof(uint32_t));
    memcpy(cur, cell_offsets, (size_t)nc * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        cell_particles[cur[pcid[i]]++] = i;
    }
    free(cur);
    free(pcid);
}

static void ref_broadphase(const float *pos_rad, const bm_dem_broadphase_params *bp,
                           uint32_t *co, uint32_t *cp, uint32_t *pairs,
                           uint32_t *pair_count_out)
{
    const uint32_t n = bp->n;
    const bm_dem_grid_desc *g = &bp->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float lx = (float)nx * g->cell_size;
    const float ly = (float)ny * g->cell_size;
    const float lz = (float)nz * g->cell_size;
    const float skin = bp->skin;

    ref_build_cells_f32(pos_rad, n, g, co, cp);
    uint32_t *deg = (uint32_t *)calloc((size_t)(n + 1u), sizeof(uint32_t));
    dispatch_apply(
        DVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                float xi = pos_rad[4u * i + 0u], yi = pos_rad[4u * i + 1u],
                      zi = pos_rad[4u * i + 2u], ri_s = pos_rad[4u * i + 3u] + skin;
                uint32_t cx = dvs_cell_1d_f(xi, g->origin_x, g->cell_size, nx, px);
                uint32_t cy = dvs_cell_1d_f(yi, g->origin_y, g->cell_size, ny, py);
                uint32_t cz = dvs_cell_1d_f(zi, g->origin_z, g->cell_size, nz, pz);
                uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                ref_axis_nbrs(cx, nx, px, xn, &nxc);
                ref_axis_nbrs(cy, ny, py, yn, &nyc);
                ref_axis_nbrs(cz, nz, pz, zn, &nzc);
                uint32_t cnt = 0u;
                for (uint32_t iz = 0u; iz < nzc; iz++)
                    for (uint32_t iy = 0u; iy < nyc; iy++)
                        for (uint32_t ix = 0u; ix < nxc; ix++) {
                            uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                            for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                uint32_t j = cp[k];
                                if (j <= i) continue;
                                float dx = dvs_wrap_f(pos_rad[4u * j + 0u] - xi, lx, px);
                                float dy = dvs_wrap_f(pos_rad[4u * j + 1u] - yi, ly, py);
                                float dz = dvs_wrap_f(pos_rad[4u * j + 2u] - zi, lz, pz);
                                float cut = ri_s + pos_rad[4u * j + 3u];
                                if (dx * dx + dy * dy + dz * dz <= cut * cut) cnt++;
                            }
                        }
                deg[i] = cnt;
            }
        });
    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t d = deg[i];
        deg[i] = tot;
        tot += d;
    }
    deg[n] = tot;
    *pair_count_out = tot;
    dispatch_apply(
        DVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            uint32_t tmp[64];
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t base = deg[i], exp = deg[i + 1u] - base;
                if (exp == 0u) continue;
                uint32_t *js = exp <= 64u ? tmp : (uint32_t *)malloc((size_t)exp * 4u);
                float xi = pos_rad[4u * i + 0u], yi = pos_rad[4u * i + 1u],
                      zi = pos_rad[4u * i + 2u], ri_s = pos_rad[4u * i + 3u] + skin;
                uint32_t cx = dvs_cell_1d_f(xi, g->origin_x, g->cell_size, nx, px);
                uint32_t cy = dvs_cell_1d_f(yi, g->origin_y, g->cell_size, ny, py);
                uint32_t cz = dvs_cell_1d_f(zi, g->origin_z, g->cell_size, nz, pz);
                uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                ref_axis_nbrs(cx, nx, px, xn, &nxc);
                ref_axis_nbrs(cy, ny, py, yn, &nyc);
                ref_axis_nbrs(cz, nz, pz, zn, &nzc);
                uint32_t cnt = 0u;
                for (uint32_t iz = 0u; iz < nzc; iz++)
                    for (uint32_t iy = 0u; iy < nyc; iy++)
                        for (uint32_t ix = 0u; ix < nxc; ix++) {
                            uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                            for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                uint32_t j = cp[k];
                                if (j <= i) continue;
                                float dx = dvs_wrap_f(pos_rad[4u * j + 0u] - xi, lx, px);
                                float dy = dvs_wrap_f(pos_rad[4u * j + 1u] - yi, ly, py);
                                float dz = dvs_wrap_f(pos_rad[4u * j + 2u] - zi, lz, pz);
                                float cut = ri_s + pos_rad[4u * j + 3u];
                                if (dx * dx + dy * dy + dz * dz <= cut * cut && cnt < exp) {
                                    js[cnt++] = j;
                                }
                            }
                        }
                dvs_sort_u32(js, cnt);
                for (uint32_t t = 0u; t < cnt; t++) {
                    pairs[(size_t)(base + t) * 2u + 0u] = i;
                    pairs[(size_t)(base + t) * 2u + 1u] = js[t];
                }
                if (js != tmp) free(js);
            }
        });
    free(deg);
}

static void ref_forces_f64(const float *pos, const float *vel, const float *omg,
                           const uint32_t *mids, const uint32_t *co,
                           const uint32_t *cp, const bm_dem_contact_slot *h_in,
                           const bm_dem_forces_params *fp, double *f_out,
                           double *t_out, bm_dem_contact_slot *h_out)
{
    const uint32_t n = fp->n, nm = fp->n_materials, hs = fp->hist_slots;
    const bm_dem_grid_desc *g = &fp->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const double lx = (double)nx * (double)g->cell_size;
    const double ly = (double)ny * (double)g->cell_size;
    const double lz = (double)nz * (double)g->cell_size;
    dvs_pair_mat_d pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    dvs_build_pair_mat_d(fp->materials, nm, pm_tab);
    const dvs_pair_mat_d *pmp = pm_tab;

    dispatch_apply(
        DVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                double xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                       zi = pos[4u * i + 2u], ri = pos[4u * i + 3u];
                double vi[3] = {vel[4u * i + 0u], vel[4u * i + 1u],
                                vel[4u * i + 2u]};
                double mi = vel[4u * i + 3u];
                double wi[3] = {omg[4u * i + 0u], omg[4u * i + 1u],
                                omg[4u * i + 2u]};
                uint32_t mi_id = mids ? mids[i] : 0u;
                const bm_dem_contact_slot *hi_r =
                    (h_in && hs > 0u) ? &h_in[(size_t)i * hs] : NULL;
                bm_dem_contact_slot *ho_r =
                    (h_out && hs > 0u) ? &h_out[(size_t)i * hs] : NULL;
                double fx = mi * (double)fp->gx, fy = mi * (double)fp->gy,
                       fz = mi * (double)fp->gz;
                double tx = 0.0, ty = 0.0, tz = 0.0;
                uint32_t h_cnt = 0u;

                uint32_t cx = dvs_cell_1d(xi, g->origin_x, g->cell_size, nx, px);
                uint32_t cy = dvs_cell_1d(yi, g->origin_y, g->cell_size, ny, py);
                uint32_t cz = dvs_cell_1d(zi, g->origin_z, g->cell_size, nz, pz);
                uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                ref_axis_nbrs(cx, nx, px, xn, &nxc);
                ref_axis_nbrs(cy, ny, py, yn, &nyc);
                ref_axis_nbrs(cz, nz, pz, zn, &nzc);
                for (uint32_t iz = 0u; iz < nzc; iz++)
                    for (uint32_t iy = 0u; iy < nyc; iy++)
                        for (uint32_t ix = 0u; ix < nxc; ix++) {
                            uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                            for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                uint32_t j = cp[k];
                                if (j == i) continue;
                                double dx = dvs_wrap_d((double)pos[4u * j + 0u] - xi, lx, px);
                                double dy = dvs_wrap_d((double)pos[4u * j + 1u] - yi, ly, py);
                                double dz = dvs_wrap_d((double)pos[4u * j + 2u] - zi, lz, pz);
                                double rj = pos[4u * j + 3u];
                                double d = sqrt(dx * dx + dy * dy + dz * dz);
                                double dn = (ri + rj) - d;
                                if (dn <= 0.0) continue;
                                double nx_c = d > 0.0 ? dx / d : 0.0;
                                double ny_c = d > 0.0 ? dy / d : 0.0;
                                double nz_c = d > 0.0 ? dz / d : (i < j ? 1.0 : -1.0);
                                double vj[3] = {vel[4u * j + 0u], vel[4u * j + 1u],
                                                vel[4u * j + 2u]};
                                double mj = vel[4u * j + 3u];
                                double wj[3] = {omg[4u * j + 0u], omg[4u * j + 1u],
                                                omg[4u * j + 2u]};
                                uint32_t mj_id = mids ? mids[j] : 0u;
                                double r_star = (ri * rj) / (ri + rj);
                                double m_star = (mi * mj) / (mi + mj);
                                double ell_i = d * (ri / (ri + rj));
                                double ell_j = d * (rj / (ri + rj));
                                double dt_o[3], dt_n[3], fc[3], tc[3];
                                ref_hist_lookup_d(hi_r, hs, j, dt_o);
                                ref_hmt_d(nx_c, ny_c, nz_c, dn, ell_i, ell_j,
                                          r_star, m_star, vi, wi, vj, wj,
                                          &pmp[mi_id * nm + mj_id], (double)fp->dt,
                                          dt_o, fc, tc, dt_n);
                                fx += fc[0]; fy += fc[1]; fz += fc[2];
                                tx += tc[0]; ty += tc[1]; tz += tc[2];
                                if (ho_r && h_cnt < hs) {
                                    ho_r[h_cnt].partner_id = j;
                                    ho_r[h_cnt].dt_x = (float)dt_n[0];
                                    ho_r[h_cnt].dt_y = (float)dt_n[1];
                                    ho_r[h_cnt].dt_z = (float)dt_n[2];
                                    h_cnt++;
                                }
                            }
                        }
                for (uint32_t w = 0u; w < fp->n_walls; w++) {
                    double nxw, nyw, nzw, dnw, ellw, vw[3], ww[3];
                    if (!ref_wall_geom_d(&fp->walls[w], xi, yi, zi, ri, 0.0, 0u,
                                         &nxw, &nyw, &nzw, &dnw, &ellw, vw, ww))
                        continue;
                    uint32_t mw = fp->walls[w].mat_id;
                    double dt_o[3], dt_n[3], fc[3], tc[3];
                    ref_hist_lookup_d(hi_r, hs, BM_DEM_HIST_WALL_BASE | w, dt_o);
                    ref_hmt_d(nxw, nyw, nzw, dnw, ellw, 0.0, ri, mi, vi, wi, vw,
                              ww, &pmp[mi_id * nm + mw], (double)fp->dt, dt_o,
                              fc, tc, dt_n);
                    fx += fc[0]; fy += fc[1]; fz += fc[2];
                    tx += tc[0]; ty += tc[1]; tz += tc[2];
                    if (ho_r && h_cnt < hs) {
                        ho_r[h_cnt].partner_id = BM_DEM_HIST_WALL_BASE | w;
                        ho_r[h_cnt].dt_x = (float)dt_n[0];
                        ho_r[h_cnt].dt_y = (float)dt_n[1];
                        ho_r[h_cnt].dt_z = (float)dt_n[2];
                        h_cnt++;
                    }
                }
                if (ho_r) {
                    for (uint32_t s = h_cnt; s < hs; s++) {
                        ho_r[s].partner_id = BM_DEM_HIST_EMPTY;
                        ho_r[s].dt_x = ho_r[s].dt_y = ho_r[s].dt_z = 0.0f;
                    }
                }
                f_out[4u * i + 0u] = fx; f_out[4u * i + 1u] = fy;
                f_out[4u * i + 2u] = fz; f_out[4u * i + 3u] = 0.0;
                t_out[4u * i + 0u] = tx; t_out[4u * i + 1u] = ty;
                t_out[4u * i + 2u] = tz; t_out[4u * i + 3u] = 0.0;
            }
        });
}

static void ref_step_f64(const float *pos_in, const float *vel_in,
                         const float *omg_in, const uint32_t *mids,
                         const bm_dem_contact_slot *h_in,
                         const bm_dem_step_params *sp, double *pos_out,
                         double *vel_out, double *omg_out)
{
    const uint32_t n = sp->n, B = sp->batch ? sp->batch : 1u;
    const uint32_t hs = sp->hist_slots, nc = sp->grid.nx * sp->grid.ny * sp->grid.nz;
    const double dt = (double)sp->dt, hdt = 0.5 * dt;
    const double lx = (double)sp->grid.nx * (double)sp->grid.cell_size;
    const double ly = (double)sp->grid.ny * (double)sp->grid.cell_size;
    const double lz = (double)sp->grid.nz * (double)sp->grid.cell_size;
    const int px = (sp->grid.periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (sp->grid.periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (sp->grid.periodic & BM_DEM_PERIODIC_Z) != 0u;
    const double ld = 1.0 / (1.0 + (double)sp->linear_damp * hdt);
    const double ad = 1.0 / (1.0 + (double)sp->angular_damp * hdt);

    float *cp = (float *)malloc((size_t)n * 16u);
    float *cv = (float *)malloc((size_t)n * 16u);
    float *cw = (float *)malloc((size_t)n * 16u);
    double *fd = (double *)malloc((size_t)n * 4u * sizeof(double));
    double *td = (double *)malloc((size_t)n * 4u * sizeof(double));
    uint32_t *co = (uint32_t *)malloc((size_t)(nc + 1u) * 4u);
    uint32_t *cpa = (uint32_t *)malloc((size_t)n * 4u);
    bm_dem_contact_slot *ha =
        hs > 0u ? (bm_dem_contact_slot *)malloc((size_t)n * hs * 16u) : NULL;
    bm_dem_contact_slot *hb =
        hs > 0u ? (bm_dem_contact_slot *)malloc((size_t)n * hs * 16u) : NULL;

    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n; fp.grid = sp->grid;
    memcpy(fp.materials, sp->materials, sizeof fp.materials);
    fp.n_materials = sp->n_materials;
    fp.walls = sp->walls; fp.n_walls = sp->n_walls;
    fp.dt = sp->dt; fp.gx = sp->gx; fp.gy = sp->gy; fp.gz = sp->gz;
    fp.skin = sp->skin; fp.hist_slots = hs;

    for (uint32_t b = 0u; b < B; b++) {
        const size_t bo = (size_t)b * n * 4u;
        const uint32_t *mb = mids ? (mids + (size_t)b * n) : NULL;
        memcpy(cp, pos_in + bo, (size_t)n * 16u);
        memcpy(cv, vel_in + bo, (size_t)n * 16u);
        memcpy(cw, omg_in + bo, (size_t)n * 16u);
        if (hs > 0u) {
            if (h_in) memcpy(ha, h_in + (size_t)b * n * hs, (size_t)n * hs * 16u);
            else {
                for (size_t k = 0u; k < (size_t)n * hs; k++) {
                    ha[k].partner_id = BM_DEM_HIST_EMPTY;
                    ha[k].dt_x = ha[k].dt_y = ha[k].dt_z = 0.0f;
                }
            }
        }
        // Initial force evaluation at t = 0
        ref_build_cells(cp, n, &sp->grid, co, cpa);
        fp.dt = 0.0f;
        ref_forces_f64(cp, cv, cw, mb, co, cpa, ha, &fp, fd, td, NULL);
        fp.dt = sp->dt;
        for (uint32_t sub = 0u; sub < sp->n_substeps; sub++) {
            for (uint32_t i = 0u; i < n; i++) {
                double m = cv[4u * i + 3u], r = cp[4u * i + 3u];
                double inv_m = 1.0 / m, inv_i = 2.5 / (m * r * r);
                for (int c = 0; c < 3; c++) {
                    double v = (cv[4u * i + c] + hdt * fd[4u * i + c] * inv_m) * ld;
                    double w = (cw[4u * i + c] + hdt * td[4u * i + c] * inv_i) * ad;
                    double x = cp[4u * i + c] + dt * v;
                    if (c == 0 && px) {
                        x = sp->grid.origin_x + fmod(x - sp->grid.origin_x, lx);
                        if (x < sp->grid.origin_x) x += lx;
                    } else if (c == 1 && py) {
                        x = sp->grid.origin_y + fmod(x - sp->grid.origin_y, ly);
                        if (x < sp->grid.origin_y) x += ly;
                    } else if (c == 2 && pz) {
                        x = sp->grid.origin_z + fmod(x - sp->grid.origin_z, lz);
                        if (x < sp->grid.origin_z) x += lz;
                    }
                    cp[4u * i + c] = (float)x;
                    cv[4u * i + c] = (float)v;
                    cw[4u * i + c] = (float)w;
                }
            }
            ref_build_cells(cp, n, &sp->grid, co, cpa);
            ref_forces_f64(cp, cv, cw, mb, co, cpa, ha, &fp, fd, td, hb);
            for (uint32_t i = 0u; i < n; i++) {
                double m = cv[4u * i + 3u], r = cp[4u * i + 3u];
                double inv_m = 1.0 / m, inv_i = 2.5 / (m * r * r);
                for (int c = 0; c < 3; c++) {
                    cv[4u * i + c] =
                        (float)((cv[4u * i + c] + hdt * fd[4u * i + c] * inv_m) * ld);
                    cw[4u * i + c] =
                        (float)((cw[4u * i + c] + hdt * td[4u * i + c] * inv_i) * ad);
                }
            }
            bm_dem_contact_slot *ht = ha; ha = hb; hb = ht;
        }
        for (size_t i = 0u; i < (size_t)n * 4u; i++) {
            pos_out[bo + i] = (double)cp[i];
            vel_out[bo + i] = (double)cv[i];
            omg_out[bo + i] = (double)cw[i];
        }
    }
    free(cp); free(cv); free(cw); free(fd); free(td);
    free(co); free(cpa); free(ha); free(hb);
}

static inline void ref_qrot_d(const double q[4], const double v[3], double o[3])
{
    double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    double tx = 2.0 * (qy * v[2] - qz * v[1]);
    double ty = 2.0 * (qz * v[0] - qx * v[2]);
    double tz = 2.0 * (qx * v[1] - qy * v[0]);
    o[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    o[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    o[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

static inline void ref_qrot_inv_d(const double q[4], const double v[3], double o[3])
{
    double qi[4] = {q[0], -q[1], -q[2], -q[3]};
    ref_qrot_d(qi, v, o);
}

static inline void ref_dlm_axis_d(double q[4], double L[3], const double iner[3],
                                  int ax, double dt)
{
    double om = L[ax] / iner[ax];
    double ha = 0.5 * dt * om;
    double c = cos(ha), s = sin(ha);
    double r[4] = {c, ax == 0 ? s : 0.0, ax == 1 ? s : 0.0, ax == 2 ? s : 0.0};
    double nq[4] = {
        q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3],
        q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
        q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1],
        q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0],
    };
    double invn = 1.0 / sqrt(nq[0]*nq[0] + nq[1]*nq[1] + nq[2]*nq[2] + nq[3]*nq[3]);
    for (int k = 0; k < 4; k++) q[k] = nq[k] * invn;
    double a = dt * om, ca = cos(a), sa = sin(a);
    double nL[3] = {L[0], L[1], L[2]};
    if (ax == 0) { nL[1] = ca * L[1] + sa * L[2]; nL[2] = -sa * L[1] + ca * L[2]; }
    else if (ax == 1) { nL[0] = ca * L[0] - sa * L[2]; nL[2] = sa * L[0] + ca * L[2]; }
    else { nL[0] = ca * L[0] + sa * L[1]; nL[1] = -sa * L[0] + ca * L[1]; }
    L[0] = nL[0]; L[1] = nL[1]; L[2] = nL[2];
}

static void ref_clump_step_f64(const float *cp_i, const float *cq_i,
                               const float *cv_i, const float *cw_i,
                               const float *ci_i, const float *ls_i,
                               const bm_dem_clump_step_params *clp,
                               double *cp_o, double *cq_o, double *cv_o,
                               double *cw_o)
{
    const uint32_t nc = clp->n_clumps, sc = clp->spheres_per_clump;
    const uint32_t ns = nc * sc, hs = clp->hist_slots;
    const uint32_t ncells = clp->grid.nx * clp->grid.ny * clp->grid.nz;
    const double dt = (double)clp->dt, hdt = 0.5 * dt;
    const double lx = (double)clp->grid.nx * (double)clp->grid.cell_size;
    const double ly = (double)clp->grid.ny * (double)clp->grid.cell_size;
    const double lz = (double)clp->grid.nz * (double)clp->grid.cell_size;
    const int px = (clp->grid.periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (clp->grid.periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (clp->grid.periodic & BM_DEM_PERIODIC_Z) != 0u;

    dvs_pair_mat_d pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    dvs_build_pair_mat_d(clp->materials, clp->n_materials, pm_tab);
    const dvs_pair_mat_d *pmp = pm_tab;

    double *p = (double *)malloc((size_t)nc * 4u * sizeof(double));
    double *q = (double *)malloc((size_t)nc * 4u * sizeof(double));
    double *v = (double *)malloc((size_t)nc * 4u * sizeof(double));
    double *w = (double *)malloc((size_t)nc * 4u * sizeof(double));
    for (size_t i = 0u; i < (size_t)nc * 4u; i++) {
        p[i] = cp_i[i]; q[i] = cq_i[i]; v[i] = cv_i[i]; w[i] = cw_i[i];
    }
    float *sp = (float *)malloc((size_t)ns * 16u);
    float *sv = (float *)malloc((size_t)ns * 16u);
    float *sw = (float *)malloc((size_t)ns * 16u);
    uint32_t *co = (uint32_t *)malloc((size_t)(ncells + 1u) * 4u);
    uint32_t *cpa = (uint32_t *)malloc((size_t)ns * 4u);
    bm_dem_contact_slot *ha =
        hs > 0u ? (bm_dem_contact_slot *)malloc((size_t)ns * hs * 16u) : NULL;
    bm_dem_contact_slot *hb =
        hs > 0u ? (bm_dem_contact_slot *)malloc((size_t)ns * hs * 16u) : NULL;
    if (hs > 0u) {
        for (size_t k = 0u; k < (size_t)ns * hs; k++) {
            ha[k].partner_id = BM_DEM_HIST_EMPTY;
            ha[k].dt_x = ha[k].dt_y = ha[k].dt_z = 0.0f;
        }
    }

    void (^expand_and_bin)(void) = ^{
        dispatch_apply(
            DVS_CPU_THREADS,
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
            ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nc * tid) / DVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)nc * (tid + 1u)) / DVS_CPU_THREADS);
                for (uint32_t c = lo; c < hi; c++) {
                    double ww[3];
                    ref_qrot_d(&q[4u * c], &w[4u * c], ww);
                    double m_sub = p[4u * c + 3u];
                    for (uint32_t s = 0u; s < sc; s++) {
                        uint32_t idx = c * sc + s;
                        double rl[3] = {ls_i[4u * idx + 0u], ls_i[4u * idx + 1u],
                                        ls_i[4u * idx + 2u]};
                        double rw[3];
                        ref_qrot_d(&q[4u * c], rl, rw);
                        double x = p[4u * c + 0u] + rw[0];
                        double y = p[4u * c + 1u] + rw[1];
                        double z = p[4u * c + 2u] + rw[2];
                        if (px) { x = clp->grid.origin_x + fmod(x - clp->grid.origin_x, lx); if (x < clp->grid.origin_x) x += lx; }
                        if (py) { y = clp->grid.origin_y + fmod(y - clp->grid.origin_y, ly); if (y < clp->grid.origin_y) y += ly; }
                        if (pz) { z = clp->grid.origin_z + fmod(z - clp->grid.origin_z, lz); if (z < clp->grid.origin_z) z += lz; }
                        sp[4u * idx + 0u] = (float)x; sp[4u * idx + 1u] = (float)y;
                        sp[4u * idx + 2u] = (float)z; sp[4u * idx + 3u] = ls_i[4u * idx + 3u];
                        sv[4u * idx + 0u] = (float)(v[4u * c + 0u] + (ww[1] * rw[2] - ww[2] * rw[1]));
                        sv[4u * idx + 1u] = (float)(v[4u * c + 1u] + (ww[2] * rw[0] - ww[0] * rw[2]));
                        sv[4u * idx + 2u] = (float)(v[4u * c + 2u] + (ww[0] * rw[1] - ww[1] * rw[0]));
                        sv[4u * idx + 3u] = (float)m_sub;
                        sw[4u * idx + 0u] = (float)ww[0]; sw[4u * idx + 1u] = (float)ww[1];
                        sw[4u * idx + 2u] = (float)ww[2]; sw[4u * idx + 3u] = 0.0f;
                    }
                }
            });
        ref_build_cells(sp, ns, &clp->grid, co, cpa);
    };

    const bm_dem_grid_desc *g = &clp->grid;
    const uint32_t gnx = g->nx, gny = g->ny, gnz = g->nz;
    void (^eval_and_kick)(int stage, double step_dt,
                               const bm_dem_contact_slot *hin,
                               bm_dem_contact_slot *hout) =
        ^(int stage, double step_dt, const bm_dem_contact_slot *hin,
          bm_dem_contact_slot *hout) {
            dispatch_apply(
                DVS_CPU_THREADS,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                ^(size_t tid) {
                    const uint32_t lo = (uint32_t)(((uint64_t)nc * tid) / DVS_CPU_THREADS);
                    const uint32_t hi =
                        (uint32_t)(((uint64_t)nc * (tid + 1u)) / DVS_CPU_THREADS);
                    for (uint32_t c = lo; c < hi; c++) {
                        double M = p[4u * c + 3u];
                        double F[3] = {M * clp->gx, M * clp->gy, M * clp->gz};
                        double Tw[3] = {0.0, 0.0, 0.0};
                        for (uint32_t s = 0u; s < sc; s++) {
                            uint32_t i = c * sc + s;
                            double xi = sp[4u * i + 0u], yi = sp[4u * i + 1u],
                                   zi = sp[4u * i + 2u], ri = sp[4u * i + 3u];
                            double vi[3] = {sv[4u * i + 0u], sv[4u * i + 1u],
                                            sv[4u * i + 2u]};
                            double mi = sv[4u * i + 3u];
                            double wi[3] = {sw[4u * i + 0u], sw[4u * i + 1u],
                                            sw[4u * i + 2u]};
                            double rl[3] = {ls_i[4u * i + 0u], ls_i[4u * i + 1u],
                                            ls_i[4u * i + 2u]};
                            double rw[3];
                            ref_qrot_d(&q[4u * c], rl, rw);
                            const bm_dem_contact_slot *hi_r =
                                (hin && hs > 0u) ? &hin[(size_t)i * hs] : NULL;
                            bm_dem_contact_slot *ho_r =
                                (hout && hs > 0u) ? &hout[(size_t)i * hs] : NULL;
                            uint32_t h_cnt = 0u;
                            double fsi[3] = {0, 0, 0}, tsi[3] = {0, 0, 0};
                            uint32_t cx = dvs_cell_1d(xi, g->origin_x, g->cell_size, gnx, px);
                            uint32_t cy = dvs_cell_1d(yi, g->origin_y, g->cell_size, gny, py);
                            uint32_t cz = dvs_cell_1d(zi, g->origin_z, g->cell_size, gnz, pz);
                            uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                            ref_axis_nbrs(cx, gnx, px, xn, &nxc);
                            ref_axis_nbrs(cy, gny, py, yn, &nyc);
                            ref_axis_nbrs(cz, gnz, pz, zn, &nzc);
                            for (uint32_t iz = 0u; iz < nzc; iz++)
                                for (uint32_t iy = 0u; iy < nyc; iy++)
                                    for (uint32_t ix = 0u; ix < nxc; ix++) {
                                        uint32_t cid = (zn[iz] * gny + yn[iy]) * gnx + xn[ix];
                                        for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                            uint32_t j = cpa[k];
                                            if ((j / sc) == c) continue;
                                            double dx = dvs_wrap_d((double)sp[4u * j + 0u] - xi, lx, px);
                                            double dy = dvs_wrap_d((double)sp[4u * j + 1u] - yi, ly, py);
                                            double dz = dvs_wrap_d((double)sp[4u * j + 2u] - zi, lz, pz);
                                            double rj = sp[4u * j + 3u];
                                            double d = sqrt(dx * dx + dy * dy + dz * dz);
                                            double dn = (ri + rj) - d;
                                            if (dn <= 0.0) continue;
                                            double nx_c = d > 0.0 ? dx / d : 0.0;
                                            double ny_c = d > 0.0 ? dy / d : 0.0;
                                            double nz_c = d > 0.0 ? dz / d : (i < j ? 1.0 : -1.0);
                                            double vj[3] = {sv[4u * j + 0u], sv[4u * j + 1u], sv[4u * j + 2u]};
                                            double mj = sv[4u * j + 3u];
                                            double wj[3] = {sw[4u * j + 0u], sw[4u * j + 1u], sw[4u * j + 2u]};
                                            double dt_o[3], dt_n[3], fc[3], tc[3];
                                            ref_hist_lookup_d(hi_r, hs, j, dt_o);
                                            ref_hmt_d(nx_c, ny_c, nz_c, dn, d * (ri / (ri + rj)),
                                                      d * (rj / (ri + rj)), (ri * rj) / (ri + rj),
                                                      (mi * mj) / (mi + mj), vi, wi, vj, wj, &pmp[0],
                                                      step_dt, dt_o, fc, tc, dt_n);
                                            fsi[0] += fc[0]; fsi[1] += fc[1]; fsi[2] += fc[2];
                                            tsi[0] += tc[0]; tsi[1] += tc[1]; tsi[2] += tc[2];
                                            if (ho_r && h_cnt < hs) {
                                                ho_r[h_cnt].partner_id = j;
                                                ho_r[h_cnt].dt_x = (float)dt_n[0];
                                                ho_r[h_cnt].dt_y = (float)dt_n[1];
                                                ho_r[h_cnt].dt_z = (float)dt_n[2];
                                                h_cnt++;
                                            }
                                        }
                                    }
                            for (uint32_t wl = 0u; wl < clp->n_walls; wl++) {
                                double nxw, nyw, nzw, dnw, ellw, vw[3], ww[3];
                                if (!ref_wall_geom_d(&clp->walls[wl], xi, yi, zi, ri, 0.0, 0u,
                                                     &nxw, &nyw, &nzw, &dnw, &ellw, vw, ww))
                                    continue;
                                double dt_o[3], dt_n[3], fc[3], tc[3];
                                ref_hist_lookup_d(hi_r, hs, BM_DEM_HIST_WALL_BASE | wl, dt_o);
                                ref_hmt_d(nxw, nyw, nzw, dnw, ellw, 0.0, ri, mi, vi, wi, vw, ww,
                                          &pmp[0], step_dt, dt_o, fc, tc, dt_n);
                                fsi[0] += fc[0]; fsi[1] += fc[1]; fsi[2] += fc[2];
                                tsi[0] += tc[0]; tsi[1] += tc[1]; tsi[2] += tc[2];
                                if (ho_r && h_cnt < hs) {
                                    ho_r[h_cnt].partner_id = BM_DEM_HIST_WALL_BASE | wl;
                                    ho_r[h_cnt].dt_x = (float)dt_n[0];
                                    ho_r[h_cnt].dt_y = (float)dt_n[1];
                                    ho_r[h_cnt].dt_z = (float)dt_n[2];
                                    h_cnt++;
                                }
                            }
                            if (ho_r) {
                                for (uint32_t ss = h_cnt; ss < hs; ss++) {
                                    ho_r[ss].partner_id = BM_DEM_HIST_EMPTY;
                                    ho_r[ss].dt_x = ho_r[ss].dt_y = ho_r[ss].dt_z = 0.0f;
                                }
                            }
                            F[0] += fsi[0]; F[1] += fsi[1]; F[2] += fsi[2];
                            Tw[0] += tsi[0] + (rw[1] * fsi[2] - rw[2] * fsi[1]);
                            Tw[1] += tsi[1] + (rw[2] * fsi[0] - rw[0] * fsi[2]);
                            Tw[2] += tsi[2] + (rw[0] * fsi[1] - rw[1] * fsi[0]);
                        }
                        double Tb[3];
                        ref_qrot_inv_d(&q[4u * c], Tw, Tb);
                        double iner[3] = {ci_i[4u * c + 0u], ci_i[4u * c + 1u], ci_i[4u * c + 2u]};
                        double invM = 1.0 / M;
                        // Half-kick
                        for (int k = 0; k < 3; k++) {
                            v[4u * c + k] += hdt * F[k] * invM;
                            w[4u * c + k] += hdt * Tb[k] / iner[k];
                        }
                        if (stage == 0 || stage == 1) {
                            // Full-step drift + DLM Strang rotation
                            if (stage == 1) {
                                // Already did 2nd half-kick above; now do 1st half-kick of next step
                                for (int k = 0; k < 3; k++) {
                                    v[4u * c + k] += hdt * F[k] * invM;
                                    w[4u * c + k] += hdt * Tb[k] / iner[k];
                                }
                            }
                            for (int k = 0; k < 3; k++) {
                                double x = p[4u * c + k] + dt * v[4u * c + k];
                                if (k == 0 && px) { x = g->origin_x + fmod(x - g->origin_x, lx); if (x < g->origin_x) x += lx; }
                                if (k == 1 && py) { x = g->origin_y + fmod(x - g->origin_y, ly); if (x < g->origin_y) x += ly; }
                                if (k == 2 && pz) { x = g->origin_z + fmod(x - g->origin_z, lz); if (x < g->origin_z) x += lz; }
                                p[4u * c + k] = x;
                            }
                            double L[3] = {iner[0] * w[4u * c + 0u], iner[1] * w[4u * c + 1u], iner[2] * w[4u * c + 2u]};
                            ref_dlm_axis_d(&q[4u * c], L, iner, 0, hdt);
                            ref_dlm_axis_d(&q[4u * c], L, iner, 1, hdt);
                            ref_dlm_axis_d(&q[4u * c], L, iner, 2, dt);
                            ref_dlm_axis_d(&q[4u * c], L, iner, 1, hdt);
                            ref_dlm_axis_d(&q[4u * c], L, iner, 0, hdt);
                            for (int k = 0; k < 3; k++) w[4u * c + k] = L[k] / iner[k];
                        }
                    }
                });
        };

    expand_and_bin();
    eval_and_kick(0, 0.0, ha, NULL);
    for (uint32_t sub = 0u; sub < clp->n_substeps; sub++) {
        expand_and_bin();
        int stg = (sub + 1u < clp->n_substeps) ? 1 : 2;
        eval_and_kick(stg, dt, ha, hb);
        bm_dem_contact_slot *ht = ha; ha = hb; hb = ht;
    }

    for (size_t i = 0u; i < (size_t)nc * 4u; i++) {
        cp_o[i] = p[i]; cq_o[i] = q[i]; cv_o[i] = v[i]; cw_o[i] = w[i];
    }
    free(p); free(q); free(v); free(w);
    free(sp); free(sv); free(sw); free(co); free(cpa); free(ha); free(hb);
}

static void ref_diagnostics_f64(const float *pos, const float *vel,
                                const float *omg, const uint32_t *mids,
                                const uint32_t *co, const uint32_t *cp,
                                const bm_dem_contact_slot *h_in,
                                const bm_dem_diagnostics_params *dp,
                                double *pstress_out, uint32_t *pcoord_out,
                                bm_dem_diagnostics_out *diag_out)
{
    const uint32_t n = dp->n, nm = dp->n_materials, hs = dp->hist_slots;
    const bm_dem_grid_desc *g = &dp->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const double lx = (double)nx * (double)g->cell_size;
    const double ly = (double)ny * (double)g->cell_size;
    const double lz = (double)nz * (double)g->cell_size;
    const double vol = dp->volume > 0.0f ? (double)dp->volume : (lx * ly * lz);

    double tm = 0.0, mv[3] = {0, 0, 0};
    for (uint32_t i = 0u; i < n; i++) {
        double m = vel[4u * i + 3u];
        tm += m;
        mv[0] += m * vel[4u * i + 0u];
        mv[1] += m * vel[4u * i + 1u];
        mv[2] += m * vel[4u * i + 2u];
    }
    double mean_v[3] = {tm > 0.0 ? mv[0] / tm : 0.0, tm > 0.0 ? mv[1] / tm : 0.0,
                        tm > 0.0 ? mv[2] / tm : 0.0};
    const double mv0 = mean_v[0], mv1 = mean_v[1], mv2 = mean_v[2];

    dvs_pair_mat_d pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
    dvs_build_pair_mat_d(dp->materials, nm, pm_tab);
    const dvs_pair_mat_d *pmp = pm_tab;

    double t_vir[DVS_CPU_THREADS][9];
    double t_fab[DVS_CPU_THREADS][9];
    double t_vol[DVS_CPU_THREADS];
    double t_ke[DVS_CPU_THREADS];
    double t_ktr[DVS_CPU_THREADS];
    uint64_t t_cc[DVS_CPU_THREADS];
    memset(t_vir, 0, sizeof t_vir);
    memset(t_fab, 0, sizeof t_fab);
    memset(t_vol, 0, sizeof t_vol);
    memset(t_ke, 0, sizeof t_ke);
    memset(t_ktr, 0, sizeof t_ktr);
    memset(t_cc, 0, sizeof t_cc);
    double (*t_vir_p)[9] = t_vir;
    double (*t_fab_p)[9] = t_fab;
    double *t_vol_p = t_vol, *t_ke_p = t_ke, *t_ktr_p = t_ktr;
    uint64_t *t_cc_p = t_cc;

    dispatch_apply(
        DVS_CPU_THREADS,
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            double lvir[9] = {0}, lfab[9] = {0}, lvol = 0.0, lke = 0.0,
                   lktr = 0.0;
            uint64_t lcc = 0ull;
            for (uint32_t i = lo; i < hi; i++) {
                double xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                       zi = pos[4u * i + 2u], ri = pos[4u * i + 3u];
                double vi[3] = {vel[4u * i + 0u], vel[4u * i + 1u],
                                vel[4u * i + 2u]};
                double mi = vel[4u * i + 3u];
                double wi[3] = {omg[4u * i + 0u], omg[4u * i + 1u],
                                omg[4u * i + 2u]};
                uint32_t mi_id = mids ? mids[i] : 0u;
                const bm_dem_contact_slot *hi_r =
                    (h_in && hs > 0u) ? &h_in[(size_t)i * hs] : NULL;
                double vp[3] = {vi[0] - mv0, vi[1] - mv1, vi[2] - mv2};
                double pstr[9];
                for (int a = 0; a < 3; a++)
                    for (int b = 0; b < 3; b++) {
                        double kv = mi * vp[a] * vp[b];
                        pstr[a * 3 + b] = kv;
                        lvir[a * 3 + b] += kv;
                    }
                lvol += (4.0 / 3.0) * DVS_PI * ri * ri * ri;
                double v2 = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                double w2 = wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2];
                lke += 0.5 * mi * (v2 + 0.4 * ri * ri * w2);
                lktr += mi * (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]);

                uint32_t cx = dvs_cell_1d(xi, g->origin_x, g->cell_size, nx, px);
                uint32_t cy = dvs_cell_1d(yi, g->origin_y, g->cell_size, ny, py);
                uint32_t cz = dvs_cell_1d(zi, g->origin_z, g->cell_size, nz, pz);
                uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                ref_axis_nbrs(cx, nx, px, xn, &nxc);
                ref_axis_nbrs(cy, ny, py, yn, &nyc);
                ref_axis_nbrs(cz, nz, pz, zn, &nzc);
                uint32_t deg_i = 0u;
                for (uint32_t iz = 0u; iz < nzc; iz++)
                    for (uint32_t iy = 0u; iy < nyc; iy++)
                        for (uint32_t ix = 0u; ix < nxc; ix++) {
                            uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                            for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                uint32_t j = cp[k];
                                if (j == i) continue;
                                double dx = dvs_wrap_d((double)pos[4u * j + 0u] - xi, lx, px);
                                double dy = dvs_wrap_d((double)pos[4u * j + 1u] - yi, ly, py);
                                double dz = dvs_wrap_d((double)pos[4u * j + 2u] - zi, lz, pz);
                                double rj = pos[4u * j + 3u];
                                double d = sqrt(dx * dx + dy * dy + dz * dz);
                                double dn = (ri + rj) - d;
                                if (dn <= 0.0) continue;
                                double nvec[3] = {
                                    d > 0.0 ? dx / d : 0.0,
                                    d > 0.0 ? dy / d : 0.0,
                                    d > 0.0 ? dz / d : (i < j ? 1.0 : -1.0)};
                                double vj[3] = {vel[4u * j + 0u], vel[4u * j + 1u], vel[4u * j + 2u]};
                                double mj = vel[4u * j + 3u];
                                double wj[3] = {omg[4u * j + 0u], omg[4u * j + 1u], omg[4u * j + 2u]};
                                uint32_t mj_id = mids ? mids[j] : 0u;
                                double dt_o[3], dt_n[3], fc[3], tc[3];
                                ref_hist_lookup_d(hi_r, hs, j, dt_o);
                                double ell_i = d * (ri / (ri + rj));
                                ref_hmt_d(nvec[0], nvec[1], nvec[2], dn, ell_i,
                                          d * (rj / (ri + rj)), (ri * rj) / (ri + rj),
                                          (mi * mj) / (mi + mj), vi, wi, vj, wj,
                                          &pmp[mi_id * nm + mj_id], (double)dp->dt,
                                          dt_o, fc, tc, dt_n);
                                double lvec[3] = {0.5 * dx, 0.5 * dy, 0.5 * dz};
                                for (int a = 0; a < 3; a++)
                                    for (int b = 0; b < 3; b++) {
                                        double cvv = lvec[a] * (-fc[b]);
                                        pstr[a * 3 + b] += cvv;
                                        lvir[a * 3 + b] += cvv;
                                        lfab[a * 3 + b] += 0.5 * nvec[a] * nvec[b];
                                    }
                                deg_i++;
                                lcc++;
                            }
                        }
                if (pstress_out) {
                    for (int q = 0; q < 9; q++) pstress_out[(size_t)i * 9u + q] = pstr[q];
                }
                if (pcoord_out) pcoord_out[i] = deg_i;
            }
            for (int q = 0; q < 9; q++) { t_vir_p[tid][q] = lvir[q]; t_fab_p[tid][q] = lfab[q]; }
            t_vol_p[tid] = lvol; t_ke_p[tid] = lke; t_ktr_p[tid] = lktr; t_cc_p[tid] = lcc;
        });

    double vir[9] = {0}, fab[9] = {0}, vs = 0.0, ke = 0.0, ktr = 0.0;
    uint64_t cc = 0ull;
    for (uint32_t t = 0u; t < DVS_CPU_THREADS; t++) {
        for (int q = 0; q < 9; q++) { vir[q] += t_vir[t][q]; fab[q] += t_fab[t][q]; }
        vs += t_vol[t]; ke += t_ke[t]; ktr += t_ktr[t]; cc += t_cc[t];
    }
    memset(diag_out, 0, sizeof *diag_out);
    uint64_t nc_tot = cc / 2ull;
    diag_out->contact_count = nc_tot;
    for (int q = 0; q < 9; q++) {
        diag_out->stress[q] = vir[q] / vol;
        diag_out->fabric[q] = nc_tot > 0ull ? (fab[q] / (double)nc_tot) : 0.0;
    }
    diag_out->pressure =
        (diag_out->stress[0] + diag_out->stress[4] + diag_out->stress[8]) / 3.0;
    diag_out->coordination_number = (double)cc / (double)n;
    diag_out->packing_fraction = vs / vol;
    diag_out->kinetic_energy = ke;
    diag_out->granular_temp = tm > 0.0 ? (ktr / (3.0 * tm)) : 0.0;
    diag_out->total_mass = tm;
    diag_out->mean_vel[0] = mean_v[0];
    diag_out->mean_vel[1] = mean_v[1];
    diag_out->mean_vel[2] = mean_v[2];
}

// ---------------------------------------------------------------------------
// Strict 100%-Element Verifiers
// ---------------------------------------------------------------------------

static void dvs_check_f32_strict(const float *got, const double *ref, size_t n,
                                 double tol_rel, double tol_abs_scale,
                                 int *pass, double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, max_r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        double d = fabs(g - r);
        e2 += d * d;
        r2 += r * r;
        if (d > ma) ma = d;
        if (fabs(r) > max_r) max_r = fabs(r);
    }
    double rel = r2 > 0.0 ? sqrt(e2 / r2) : sqrt(e2);
    double lim_abs = tol_abs_scale * (max_r > 1.0 ? max_r : 1.0);
    *rel_out = rel;
    *max_out = ma;
    *pass = (rel <= tol_rel && ma <= lim_abs) ? 1 : 0;
}

static void dvs_check_bp_exact(const uint32_t *co, const uint32_t *cp,
                               const uint32_t *pairs, uint32_t pc,
                               const uint32_t *r_co, const uint32_t *r_cp,
                               const uint32_t *r_pairs, uint32_t r_pc,
                               uint32_t n, uint32_t ncells, int *pass,
                               char *msg, size_t msg_sz)
{
    if (pc != r_pc) {
        *pass = 0;
        snprintf(msg, msg_sz, "pair_count %u != ref %u", pc, r_pc);
        return;
    }
    if (memcmp(co, r_co, (size_t)(ncells + 1u) * 4u) != 0) {
        *pass = 0;
        snprintf(msg, msg_sz, "cell_offsets mismatch");
        return;
    }
    if (memcmp(cp, r_cp, (size_t)n * 4u) != 0) {
        *pass = 0;
        snprintf(msg, msg_sz, "cell_particles mismatch");
        return;
    }
    if (pc > 0u && memcmp(pairs, r_pairs, (size_t)pc * 8u) != 0) {
        *pass = 0;
        snprintf(msg, msg_sz, "pairs mismatch");
        return;
    }
    *pass = 1;
    snprintf(msg, msg_sz, "exact %u pairs + CSR cells", pc);
}

// ---------------------------------------------------------------------------
// Benchmark State & Clean Release
// ---------------------------------------------------------------------------

typedef struct dvs_pair_mat_f {
    float e_star, g_star, damp_coeff, mu_s, mu_r, coh;
    uint32_t rolling_model, cohesion_model;
} dvs_pair_mat_f;

typedef struct dem_vs_state {
    dvs_kind kind;
    dvs_cand base_cand;
    uint32_t n;
    uint32_t batch;
    uint32_t n_substeps;
    uint32_t sc; // spheres per clump
    uint32_t ncells;
    uint32_t max_pairs;
    uint32_t hist_slots;
    bm_dem_grid_desc grid;
    bm_dem_wall walls[4];
    uint32_t n_walls;
    bm_dem_broadphase_params bp;
    bm_dem_forces_params fp;
    bm_dem_step_params sp;
    bm_dem_clump_step_params clp;
    bm_dem_diagnostics_params dp;
    dvs_pair_mat_f pm_tab[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];

    // Ours (Metal GPU / HETERO)
    bm_gpu_dem *eng;
    id<MTLBuffer> o_pos_in, o_vel_in, o_omg_in, o_mat_in, o_hist_in;
    id<MTLBuffer> o_co_in, o_cp_in;
    id<MTLBuffer> o_quat_in, o_inert_in, o_ls_in;
    id<MTLBuffer> o_co_out, o_cp_out, o_pairs_out, o_pcount_out;
    id<MTLBuffer> o_frc_out, o_trq_out, o_hist_out;
    id<MTLBuffer> o_pos_out, o_vel_out, o_omg_out, o_quat_out;
    id<MTLBuffer> o_pstr_out, o_pcrd_out, o_diag_buf;
    bm_dem_diagnostics_out o_diag_out;

    // Base inputs & outputs (own separate copies)
    float *b_pos_in, *b_vel_in, *b_omg_in;
    uint32_t *b_mat_in;
    bm_dem_contact_slot *b_hist_in;
    uint32_t *b_co_in, *b_cp_in;
    float *b_quat_in, *b_inert_in, *b_ls_in;

    uint32_t *b_co_out, *b_cp_out, *b_pairs_out;
    uint32_t b_pcount_out;
    float *b_frc_out, *b_trq_out;
    bm_dem_contact_slot *b_hist_out;
    float *b_pos_out, *b_vel_out, *b_omg_out, *b_quat_out;
    float *b_pstr_out;
    uint32_t *b_pcrd_out;
    bm_dem_diagnostics_out b_diag_out;

    // Preallocated zero-malloc scratch for CPU / vDSP baselines
    uint32_t *sc_pcid, *sc_ccur, *sc_deg, *sc_co, *sc_cp, *sc_th_hist;
    uint32_t sc_hist_stride;
    uint32_t *sc_tmp_js;
    uint32_t sc_tmp_js_cap;
    float *sc_p0, *sc_v0, *sc_w0, *sc_q0;
    float *sc_frc, *sc_trq;
    float *sc_sp, *sc_sv, *sc_sw;
    bm_dem_contact_slot *sc_ha, *sc_hb;
    // vDSP SoA scratch for diagnostics
    float *sc_vd_m, *sc_vd_vx, *sc_vd_vy, *sc_vd_vz;
    float *sc_vd_vol, *sc_vd_ke, *sc_vd_ktr;
    float *sc_vd_vir, *sc_vd_fab; // 9 * N each

    // Cell-packed MPSGraph baseline for diagnostics (L1/L0/exL1/exL0 + .ev)
    int has_mpsg;
    uint32_t cp_mc, cp_ne, cp_cblk, cp_nfull, cp_rem;
    uint32_t *cp_ne_cid;
    id<MTLBuffer> cp_all_pos, cp_all_vel, cp_all_omg, cp_mv_buf;
    id<MTLBuffer> cp_tgt_tail, cp_nbr_tail;
    id<MTLBuffer> cp_pstr_tail, cp_pcrd_tail, cp_gsum_tail;
    NSArray<id<MTLBuffer>> *cp_ch_pstr;
    NSArray<id<MTLBuffer>> *cp_ch_pcrd;
    NSArray<id<MTLBuffer>> *cp_ch_gsum;
    dvs_mps_bundle cp_bun_full, cp_bun_tail;
    dvs_mps_args *cp_args_full;
    dvs_mps_args cp_args_tail;
} dem_vs_state;

static void dvs_release(void *ptr)
{
    dem_vs_state *st = (dem_vs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        bm_gpu_dem_free(st->eng);
        st->o_pos_in = nil; st->o_vel_in = nil; st->o_omg_in = nil;
        st->o_mat_in = nil; st->o_hist_in = nil; st->o_co_in = nil;
        st->o_cp_in = nil; st->o_quat_in = nil; st->o_inert_in = nil;
        st->o_ls_in = nil; st->o_co_out = nil; st->o_cp_out = nil;
        st->o_pairs_out = nil; st->o_pcount_out = nil; st->o_frc_out = nil;
        st->o_trq_out = nil; st->o_hist_out = nil; st->o_pos_out = nil;
        st->o_vel_out = nil; st->o_omg_out = nil; st->o_quat_out = nil;
        st->o_pstr_out = nil; st->o_pcrd_out = nil; st->o_diag_buf = nil;

        free(st->b_pos_in); free(st->b_vel_in); free(st->b_omg_in);
        free(st->b_mat_in); free(st->b_hist_in); free(st->b_co_in);
        free(st->b_cp_in); free(st->b_quat_in); free(st->b_inert_in);
        free(st->b_ls_in); free(st->b_co_out); free(st->b_cp_out);
        free(st->b_pairs_out); free(st->b_frc_out); free(st->b_trq_out);
        free(st->b_hist_out); free(st->b_pos_out); free(st->b_vel_out);
        free(st->b_omg_out); free(st->b_quat_out); free(st->b_pstr_out);
        free(st->b_pcrd_out);

        free(st->sc_pcid); free(st->sc_ccur); free(st->sc_deg);
        free(st->sc_co); free(st->sc_cp); free(st->sc_th_hist);
        free(st->sc_tmp_js);
        free(st->sc_p0); free(st->sc_v0); free(st->sc_w0); free(st->sc_q0);
        free(st->sc_frc); free(st->sc_trq);
        free(st->sc_sp); free(st->sc_sv); free(st->sc_sw);
        free(st->sc_ha); free(st->sc_hb);
        free(st->sc_vd_m); free(st->sc_vd_vx); free(st->sc_vd_vy);
        free(st->sc_vd_vz); free(st->sc_vd_vol); free(st->sc_vd_ke);
        free(st->sc_vd_ktr); free(st->sc_vd_vir); free(st->sc_vd_fab);

        free(st->cp_ne_cid);
        st->cp_all_pos = nil; st->cp_all_vel = nil; st->cp_all_omg = nil;
        st->cp_mv_buf = nil; st->cp_tgt_tail = nil; st->cp_nbr_tail = nil;
        st->cp_pstr_tail = nil; st->cp_pcrd_tail = nil; st->cp_gsum_tail = nil;
        st->cp_ch_pstr = nil; st->cp_ch_pcrd = nil; st->cp_ch_gsum = nil;
        dvs_mps_bundle_clear(&st->cp_bun_full);
        dvs_mps_bundle_clear(&st->cp_bun_tail);
        if (st->cp_args_full) {
            for (uint32_t c = 0u; c < st->cp_nfull; c++) {
                dvs_mps_args_clear(&st->cp_args_full[c]);
            }
            free(st->cp_args_full);
        }
        dvs_mps_args_clear(&st->cp_args_tail);
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc GCD & Accelerate vDSP CPU Baselines
// ---------------------------------------------------------------------------

static inline void base_hmt_f32(float nx, float ny, float nz, float dn,
                                float ell_i, float ell_j, float r_star,
                                float m_star, const float vi[3],
                                const float wi[3], const float vj[3],
                                const float wj[3], const dvs_pair_mat_f *pm,
                                float dt, const float dt_old[3], float f_o[3],
                                float t_o[3], float dt_n[3])
{
    float ax = ell_i * wi[0] + ell_j * wj[0];
    float ay = ell_i * wi[1] + ell_j * wj[1];
    float az = ell_i * wi[2] + ell_j * wj[2];
    float vrx = (vi[0] - vj[0]) + (ay * nz - az * ny);
    float vry = (vi[1] - vj[1]) + (az * nx - ax * nz);
    float vrz = (vi[2] - vj[2]) + (ax * ny - ay * nx);
    float vn = vrx * nx + vry * ny + vrz * nz;
    float vtx = vrx - vn * nx, vty = vry - vn * ny, vtz = vrz - vn * nz;
    float sq_rd = sqrtf(r_star * dn);
    float sn = 2.0f * pm->e_star * sq_rd;
    float fn_hmt = (4.0f / 3.0f) * pm->e_star * sq_rd * dn +
                   pm->damp_coeff * sqrtf(sn * m_star) * vn;
    float fn = fn_hmt > 0.0f ? fn_hmt : 0.0f;
    float fn_fric = fn;
    if (pm->cohesion_model == BM_DEM_COH_LINEAR) {
        fn = fn_hmt - (float)DVS_PI * pm->coh * r_star * dn;
    } else if (pm->cohesion_model == BM_DEM_COH_JKR) {
        fn = fn_hmt -
             sqrtf(8.0f * (float)DVS_PI * pm->coh * pm->e_star * sq_rd * sq_rd *
                   sq_rd);
    }

    float st = 8.0f * pm->g_star * sq_rd;
    float gt = pm->damp_coeff * sqrtf(st * m_star);
    float dot_dn = dt_old[0] * nx + dt_old[1] * ny + dt_old[2] * nz;
    float dtx = (dt_old[0] - dot_dn * nx) + vtx * dt;
    float dty = (dt_old[1] - dot_dn * ny) + vty * dt;
    float dtz = (dt_old[2] - dot_dn * nz) + vtz * dt;
    float ftx = -st * dtx - gt * vtx;
    float fty = -st * dty - gt * vty;
    float ftz = -st * dtz - gt * vtz;
    float ft_lim = pm->mu_s * fn_fric;
    float ft_mag = sqrtf(ftx * ftx + fty * fty + ftz * ftz);
    if (ft_mag > ft_lim) {
        if (ft_lim > 0.0f && ft_mag > 0.0f) {
            float sc = ft_lim / ft_mag;
            ftx *= sc; fty *= sc; ftz *= sc;
            dtx *= sc; dty *= sc; dtz *= sc;
        } else {
            ftx = fty = ftz = 0.0f;
            dtx = dty = dtz = 0.0f;
        }
    }
    dt_n[0] = dtx; dt_n[1] = dty; dt_n[2] = dtz;
    f_o[0] = -fn * nx + ftx;
    f_o[1] = -fn * ny + fty;
    f_o[2] = -fn * nz + ftz;
    float tx = ell_i * (ny * ftz - nz * fty);
    float ty = ell_i * (nz * ftx - nx * ftz);
    float tz = ell_i * (nx * fty - ny * ftx);
    if (pm->rolling_model != BM_DEM_ROLL_NONE && pm->mu_r > 0.0f &&
        fn_fric > 0.0f) {
        float wrx = wi[0] - wj[0], wry = wi[1] - wj[1], wrz = wi[2] - wj[2];
        float tr_lim = pm->mu_r * r_star * fn_fric;
        if (pm->rolling_model == BM_DEM_ROLL_CDT) {
            float wm = sqrtf(wrx * wrx + wry * wry + wrz * wrz);
            if (wm > 0.0f) {
                tx -= (wrx / wm) * tr_lim;
                ty -= (wry / wm) * tr_lim;
                tz -= (wrz / wm) * tr_lim;
            }
        } else {
            float kr = st * r_star * r_star;
            float is = 0.4f * m_star * r_star * r_star;
            float coeff = pm->damp_coeff * sqrtf(kr * is) + kr * dt;
            float rtx = -coeff * wrx, rty = -coeff * wry, rtz = -coeff * wrz;
            float tm = sqrtf(rtx * rtx + rty * rty + rtz * rtz);
            if (tm > tr_lim && tm > 0.0f) {
                float sc = tr_lim / tm;
                rtx *= sc; rty *= sc; rtz *= sc;
            }
            tx += rtx; ty += rty; tz += rtz;
        }
    }
    t_o[0] = tx; t_o[1] = ty; t_o[2] = tz;
}

static inline void base_hist_lookup_f(const bm_dem_contact_slot *h, uint32_t hs,
                                      uint32_t pid, float out[3])
{
    out[0] = out[1] = out[2] = 0.0f;
    if (!h || hs == 0u) return;
    for (uint32_t s = 0u; s < hs; s++) {
        if (h[s].partner_id == BM_DEM_HIST_EMPTY) break;
        if (h[s].partner_id == pid) {
            out[0] = h[s].dt_x; out[1] = h[s].dt_y; out[2] = h[s].dt_z;
            return;
        }
    }
}

static void base_build_cells_zero_malloc(const float *pos, uint32_t n,
                                         const bm_dem_grid_desc *g,
                                         uint32_t *pcid, uint32_t *co,
                                         uint32_t *cp, uint32_t *ccur,
                                         uint32_t *th_hist, uint32_t np)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz, nc = nx * ny * nz;
    const float ox = g->origin_x, oy = g->origin_y, oz = g->origin_z;
    const float cs = g->cell_size;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    if (np > 1u && th_hist != NULL) {
        dispatch_apply(np, dq, ^(size_t tid) {
            uint32_t *lh = th_hist + tid * nc;
            memset(lh, 0, (size_t)nc * sizeof(uint32_t));
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) {
                uint32_t cx = dvs_cell_1d_f(pos[4u * i + 0u], ox, cs, nx, px);
                uint32_t cy = dvs_cell_1d_f(pos[4u * i + 1u], oy, cs, ny, py);
                uint32_t cz = dvs_cell_1d_f(pos[4u * i + 2u], oz, cs, nz, pz);
                uint32_t cid = (cz * ny + cy) * nx + cx;
                pcid[i] = cid;
                lh[cid]++;
            }
        });
        uint32_t acc = 0u;
        for (uint32_t c = 0u; c < nc; c++) {
            co[c] = acc;
            for (uint32_t t = 0u; t < np; t++) {
                uint32_t v = th_hist[(size_t)t * nc + c];
                th_hist[(size_t)t * nc + c] = acc;
                acc += v;
            }
        }
        co[nc] = acc;
        dispatch_apply(np, dq, ^(size_t tid) {
            uint32_t *lh = th_hist + tid * nc;
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
            for (uint32_t i = lo; i < hi; i++) cp[lh[pcid[i]]++] = i;
        });
    } else {
        if (np > 1u) {
            dispatch_apply(np, dq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
                const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
                for (uint32_t i = lo; i < hi; i++) {
                    uint32_t cx = dvs_cell_1d_f(pos[4u * i + 0u], ox, cs, nx, px);
                    uint32_t cy = dvs_cell_1d_f(pos[4u * i + 1u], oy, cs, ny, py);
                    uint32_t cz = dvs_cell_1d_f(pos[4u * i + 2u], oz, cs, nz, pz);
                    pcid[i] = (cz * ny + cy) * nx + cx;
                }
            });
        } else {
            for (uint32_t i = 0u; i < n; i++) {
                uint32_t cx = dvs_cell_1d_f(pos[4u * i + 0u], ox, cs, nx, px);
                uint32_t cy = dvs_cell_1d_f(pos[4u * i + 1u], oy, cs, ny, py);
                uint32_t cz = dvs_cell_1d_f(pos[4u * i + 2u], oz, cs, nz, pz);
                pcid[i] = (cz * ny + cy) * nx + cx;
            }
        }
        memset(co, 0, (size_t)(nc + 1u) * sizeof(uint32_t));
        for (uint32_t i = 0u; i < n; i++) co[pcid[i] + 1u]++;
        for (uint32_t c = 0u; c < nc; c++) co[c + 1u] += co[c];
        memcpy(ccur, co, (size_t)nc * sizeof(uint32_t));
        for (uint32_t i = 0u; i < n; i++) cp[ccur[pcid[i]]++] = i;
    }
}

static bm_status base_broadphase_cpu(dem_vs_state *st, uint32_t np)
{
    const uint32_t n = st->n;
    const bm_dem_grid_desc *g = &st->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float lx = (float)nx * g->cell_size;
    const float ly = (float)ny * g->cell_size;
    const float lz = (float)nz * g->cell_size;
    const float skin = st->bp.skin;
    const float *pos = st->b_pos_in;
    uint32_t *co = st->b_co_out, *cp = st->b_cp_out;
    uint32_t *pcid = st->sc_pcid, *deg = st->sc_deg;
    uint32_t *pairs = st->b_pairs_out;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    base_build_cells_zero_malloc(pos, n, g, pcid, co, cp, st->sc_ccur,
                                 st->sc_th_hist, np);

    void (^cnt_fn)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t cid_i = pcid[i];
            uint32_t cz = cid_i / (nx * ny);
            uint32_t rxy = cid_i - cz * (nx * ny);
            uint32_t cy = rxy / nx, cx = rxy - cy * nx;
            uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
            ref_axis_nbrs(cx, nx, px, xn, &nxc);
            ref_axis_nbrs(cy, ny, py, yn, &nyc);
            ref_axis_nbrs(cz, nz, pz, zn, &nzc);
            float xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                  zi = pos[4u * i + 2u], ri = pos[4u * i + 3u] + skin;
            uint32_t cnt = 0u;
            for (uint32_t iz = 0u; iz < nzc; iz++)
                for (uint32_t iy = 0u; iy < nyc; iy++)
                    for (uint32_t ix = 0u; ix < nxc; ix++) {
                        uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                        for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                            uint32_t j = cp[k];
                            if (j <= i) continue;
                            float dx = dvs_wrap_f(pos[4u * j + 0u] - xi, lx, px);
                            float dy = dvs_wrap_f(pos[4u * j + 1u] - yi, ly, py);
                            float dz = dvs_wrap_f(pos[4u * j + 2u] - zi, lz, pz);
                            float cut = ri + pos[4u * j + 3u];
                            if (dx * dx + dy * dy + dz * dz <= cut * cut) cnt++;
                        }
                    }
            deg[i] = cnt;
        }
    };
    if (np == 1u) cnt_fn(0u);
    else dispatch_apply(np, dq, cnt_fn);

    uint32_t tot = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t d = deg[i];
        deg[i] = tot;
        tot += d;
    }
    deg[n] = tot;
    st->b_pcount_out = tot;
    if (tot > st->max_pairs) return BM_ERR_RANGE;

    uint32_t *tmp_js = st->sc_tmp_js;
    const uint32_t js_cap = st->sc_tmp_js_cap;
    void (^emit_fn)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
        uint32_t *js = tmp_js + tid * js_cap;
        for (uint32_t i = lo; i < hi; i++) {
            uint32_t base = deg[i], exp = deg[i + 1u] - base;
            if (exp == 0u) continue;
            uint32_t cid_i = pcid[i];
            uint32_t cz = cid_i / (nx * ny);
            uint32_t rxy = cid_i - cz * (nx * ny);
            uint32_t cy = rxy / nx, cx = rxy - cy * nx;
            uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
            ref_axis_nbrs(cx, nx, px, xn, &nxc);
            ref_axis_nbrs(cy, ny, py, yn, &nyc);
            ref_axis_nbrs(cz, nz, pz, zn, &nzc);
            float xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                  zi = pos[4u * i + 2u], ri = pos[4u * i + 3u] + skin;
            uint32_t cnt = 0u;
            for (uint32_t iz = 0u; iz < nzc; iz++)
                for (uint32_t iy = 0u; iy < nyc; iy++)
                    for (uint32_t ix = 0u; ix < nxc; ix++) {
                        uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                        for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                            uint32_t j = cp[k];
                            if (j <= i) continue;
                            float dx = dvs_wrap_f(pos[4u * j + 0u] - xi, lx, px);
                            float dy = dvs_wrap_f(pos[4u * j + 1u] - yi, ly, py);
                            float dz = dvs_wrap_f(pos[4u * j + 2u] - zi, lz, pz);
                            float cut = ri + pos[4u * j + 3u];
                            if (dx * dx + dy * dy + dz * dz <= cut * cut &&
                                cnt < exp && cnt < js_cap) {
                                js[cnt++] = j;
                            }
                        }
                    }
            dvs_sort_u32(js, cnt);
            for (uint32_t t = 0u; t < cnt; t++) {
                pairs[(size_t)(base + t) * 2u + 0u] = i;
                pairs[(size_t)(base + t) * 2u + 1u] = js[t];
            }
        }
    };
    if (np == 1u) emit_fn(0u);
    else dispatch_apply(np, dq, emit_fn);
    return BM_OK;
}

static void base_forces_eval(const float *pos, const float *vel,
                             const float *omg, const uint32_t *mids,
                             const uint32_t *co, const uint32_t *cp,
                             const bm_dem_contact_slot *h_in, float *f_out,
                             float *t_out, bm_dem_contact_slot *h_out,
                             uint32_t n, const bm_dem_grid_desc *g,
                             const dvs_pair_mat_f *pmp, uint32_t nm,
                             const bm_dem_wall *walls, uint32_t nw, float dt,
                             float gx, float gy, float gz, uint32_t hs,
                             uint32_t np)
{
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const float ox = g->origin_x, oy = g->origin_y, oz = g->origin_z;
    const float cs = g->cell_size;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float lx = (float)nx * g->cell_size;
    const float ly = (float)ny * g->cell_size;
    const float lz = (float)nz * g->cell_size;

    void (^fn)(size_t) = ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / np);
        const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / np);
        for (uint32_t i = lo; i < hi; i++) {
            float xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                  zi = pos[4u * i + 2u], ri = pos[4u * i + 3u];
            const float *vi = &vel[4u * i], *wi = &omg[4u * i];
            float mi = vi[3];
            uint32_t mi_id = mids ? mids[i] : 0u;
            const bm_dem_contact_slot *hi_r =
                (h_in && hs > 0u) ? &h_in[(size_t)i * hs] : NULL;
            bm_dem_contact_slot *ho_r =
                (h_out && hs > 0u) ? &h_out[(size_t)i * hs] : NULL;
            float fx = mi * gx, fy = mi * gy, fz = mi * gz;
            float tx = 0.0f, ty = 0.0f, tz = 0.0f;
            uint32_t h_cnt = 0u;
            uint32_t cx = dvs_cell_1d_f(xi, ox, cs, nx, px);
            uint32_t cy = dvs_cell_1d_f(yi, oy, cs, ny, py);
            uint32_t cz = dvs_cell_1d_f(zi, oz, cs, nz, pz);
            uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
            ref_axis_nbrs(cx, nx, px, xn, &nxc);
            ref_axis_nbrs(cy, ny, py, yn, &nyc);
            ref_axis_nbrs(cz, nz, pz, zn, &nzc);
            for (uint32_t iz = 0u; iz < nzc; iz++)
                for (uint32_t iy = 0u; iy < nyc; iy++)
                    for (uint32_t ix = 0u; ix < nxc; ix++) {
                        uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                        for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                            uint32_t j = cp[k];
                            if (j == i) continue;
                            float dx = dvs_wrap_f(pos[4u * j + 0u] - xi, lx, px);
                            float dy = dvs_wrap_f(pos[4u * j + 1u] - yi, ly, py);
                            float dz = dvs_wrap_f(pos[4u * j + 2u] - zi, lz, pz);
                            float rj = pos[4u * j + 3u];
                            float cut = ri + rj;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 >= cut * cut) continue;
                            float d = sqrtf(d2);
                            float dn = cut - d;
                            if (dn <= 0.0f) continue;
                            float nxc_f = d > 0.0f ? dx / d : 0.0f;
                            float nyc_f = d > 0.0f ? dy / d : 0.0f;
                            float nzc_f = d > 0.0f ? dz / d : (i < j ? 1.0f : -1.0f);
                            const float *vj = &vel[4u * j], *wj = &omg[4u * j];
                            float mj = vj[3];
                            uint32_t mj_id = mids ? mids[j] : 0u;
                            float r_sum = ri + rj;
                            float dt_o[3], dt_n[3], fc[3], tc[3];
                            base_hist_lookup_f(hi_r, hs, j, dt_o);
                            base_hmt_f32(nxc_f, nyc_f, nzc_f, dn,
                                         d * (ri / r_sum), d * (rj / r_sum),
                                         ri * (rj / r_sum),
                                         mi * (mj / (mi + mj)), vi, wi, vj, wj,
                                         &pmp[mi_id * nm + mj_id], dt, dt_o, fc,
                                         tc, dt_n);
                            fx += fc[0]; fy += fc[1]; fz += fc[2];
                            tx += tc[0]; ty += tc[1]; tz += tc[2];
                            if (ho_r && h_cnt < hs) {
                                ho_r[h_cnt].partner_id = j;
                                ho_r[h_cnt].dt_x = dt_n[0];
                                ho_r[h_cnt].dt_y = dt_n[1];
                                ho_r[h_cnt].dt_z = dt_n[2];
                                h_cnt++;
                            }
                        }
                    }
            for (uint32_t w = 0u; w < nw; w++) {
                double nxw, nyw, nzw, dnw, ellw, vw_d[3], ww_d[3];
                if (!ref_wall_geom_d(&walls[w], xi, yi, zi, ri, 0.0, 0u, &nxw,
                                     &nyw, &nzw, &dnw, &ellw, vw_d, ww_d))
                    continue;
                float vw[3] = {(float)vw_d[0], (float)vw_d[1], (float)vw_d[2]};
                float ww[3] = {(float)ww_d[0], (float)ww_d[1], (float)ww_d[2]};
                uint32_t mw = walls[w].mat_id;
                float dt_o[3], dt_n[3], fc[3], tc[3];
                base_hist_lookup_f(hi_r, hs, BM_DEM_HIST_WALL_BASE | w, dt_o);
                base_hmt_f32((float)nxw, (float)nyw, (float)nzw, (float)dnw,
                             (float)ellw, 0.0f, ri, mi, vi, wi, vw, ww,
                             &pmp[mi_id * nm + mw], dt, dt_o, fc, tc, dt_n);
                fx += fc[0]; fy += fc[1]; fz += fc[2];
                tx += tc[0]; ty += tc[1]; tz += tc[2];
                if (ho_r && h_cnt < hs) {
                    ho_r[h_cnt].partner_id = BM_DEM_HIST_WALL_BASE | w;
                    ho_r[h_cnt].dt_x = dt_n[0];
                    ho_r[h_cnt].dt_y = dt_n[1];
                    ho_r[h_cnt].dt_z = dt_n[2];
                    h_cnt++;
                }
            }
            if (ho_r) {
                for (uint32_t s = h_cnt; s < hs; s++) {
                    ho_r[s].partner_id = BM_DEM_HIST_EMPTY;
                    ho_r[s].dt_x = ho_r[s].dt_y = ho_r[s].dt_z = 0.0f;
                }
            }
            f_out[4u * i + 0u] = fx; f_out[4u * i + 1u] = fy;
            f_out[4u * i + 2u] = fz; f_out[4u * i + 3u] = 0.0f;
            t_out[4u * i + 0u] = tx; t_out[4u * i + 1u] = ty;
            t_out[4u * i + 2u] = tz; t_out[4u * i + 3u] = 0.0f;
        }
    };
    if (np == 1u) fn(0u);
    else dispatch_apply(np,
                        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                        fn);
}

static bm_status base_step_cpu(dem_vs_state *st)
{
    const uint32_t n = st->n, B = st->batch, K = st->n_substeps;
    const uint32_t hs = st->hist_slots;
    const bm_dem_grid_desc *g = &st->grid;
    const float dt = st->sp.dt, hdt = 0.5f * dt;
    const float lx = (float)g->nx * g->cell_size;
    const float ly = (float)g->ny * g->cell_size;
    const float lz = (float)g->nz * g->cell_size;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float ld = 1.0f / (1.0f + st->sp.linear_damp * hdt);
    const float ad = 1.0f / (1.0f + st->sp.angular_damp * hdt);
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    for (uint32_t b = 0u; b < B; b++) {
        const size_t bo = (size_t)b * n * 4u;
        const uint32_t *mb = st->b_mat_in ? (st->b_mat_in + (size_t)b * n) : NULL;
        float *cp = st->b_pos_out + bo, *cv = st->b_vel_out + bo,
              *cw = st->b_omg_out + bo;
        memcpy(cp, st->b_pos_in + bo, (size_t)n * 16u);
        memcpy(cv, st->b_vel_in + bo, (size_t)n * 16u);
        memcpy(cw, st->b_omg_in + bo, (size_t)n * 16u);
        bm_dem_contact_slot *ha = st->sc_ha, *hb = st->sc_hb;
        if (hs > 0u) {
            if (st->b_hist_in) {
                memcpy(ha, st->b_hist_in + (size_t)b * n * hs,
                       (size_t)n * hs * 16u);
            } else {
                memset(ha, 0xFF, (size_t)n * hs * 16u);
            }
        }
        base_build_cells_zero_malloc(cp, n, g, st->sc_pcid, st->sc_co,
                                     st->sc_cp, st->sc_ccur, st->sc_th_hist,
                                     DVS_CPU_THREADS);
        base_forces_eval(cp, cv, cw, mb, st->sc_co, st->sc_cp, ha, st->sc_frc,
                         st->sc_trq, NULL, n, g, st->pm_tab, st->sp.n_materials,
                         st->walls, st->n_walls, 0.0f, st->sp.gx, st->sp.gy,
                         st->sp.gz, hs, DVS_CPU_THREADS);
        for (uint32_t sub = 0u; sub < K; sub++) {
            float *frc = st->sc_frc, *trq = st->sc_trq;
            dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    float m = cv[4u * i + 3u], r = cp[4u * i + 3u];
                    float inv_m = 1.0f / m, inv_i = 2.5f / (m * r * r);
                    for (int c = 0; c < 3; c++) {
                        float v = (cv[4u * i + c] + hdt * frc[4u * i + c] * inv_m) * ld;
                        float w = (cw[4u * i + c] + hdt * trq[4u * i + c] * inv_i) * ad;
                        float x = cp[4u * i + c] + dt * v;
                        if (c == 0 && px) { x = g->origin_x + fmodf(x - g->origin_x, lx); if (x < g->origin_x) x += lx; }
                        else if (c == 1 && py) { x = g->origin_y + fmodf(x - g->origin_y, ly); if (x < g->origin_y) x += ly; }
                        else if (c == 2 && pz) { x = g->origin_z + fmodf(x - g->origin_z, lz); if (x < g->origin_z) x += lz; }
                        cp[4u * i + c] = x; cv[4u * i + c] = v; cw[4u * i + c] = w;
                    }
                }
            });
            base_build_cells_zero_malloc(cp, n, g, st->sc_pcid, st->sc_co,
                                         st->sc_cp, st->sc_ccur, st->sc_th_hist,
                                         DVS_CPU_THREADS);
            base_forces_eval(cp, cv, cw, mb, st->sc_co, st->sc_cp, ha,
                             st->sc_frc, st->sc_trq, hb, n, g, st->pm_tab,
                             st->sp.n_materials, st->walls, st->n_walls, dt,
                             st->sp.gx, st->sp.gy, st->sp.gz, hs,
                             DVS_CPU_THREADS);
            dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
                const uint32_t lo =
                    (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
                for (uint32_t i = lo; i < hi; i++) {
                    float m = cv[4u * i + 3u], r = cp[4u * i + 3u];
                    float inv_m = 1.0f / m, inv_i = 2.5f / (m * r * r);
                    for (int c = 0; c < 3; c++) {
                        cv[4u * i + c] =
                            (cv[4u * i + c] + hdt * frc[4u * i + c] * inv_m) * ld;
                        cw[4u * i + c] =
                            (cw[4u * i + c] + hdt * trq[4u * i + c] * inv_i) * ad;
                    }
                }
            });
            bm_dem_contact_slot *ht = ha; ha = hb; hb = ht;
        }
    }
    return BM_OK;
}

static inline void base_qrot_f(const float q[4], const float v[3], float o[3])
{
    float qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    float tx = 2.0f * (qy * v[2] - qz * v[1]);
    float ty = 2.0f * (qz * v[0] - qx * v[2]);
    float tz = 2.0f * (qx * v[1] - qy * v[0]);
    o[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    o[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    o[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

static inline void base_dlm_axis_f(float q[4], float L[3], const float iner[3],
                                   int ax, float dt)
{
    float om = L[ax] / iner[ax];
    float ha = 0.5f * dt * om;
    float c = cosf(ha), s = sinf(ha);
    float r[4] = {c, ax == 0 ? s : 0.0f, ax == 1 ? s : 0.0f, ax == 2 ? s : 0.0f};
    float nq[4] = {
        q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3],
        q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
        q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1],
        q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0],
    };
    float invn = 1.0f / sqrtf(nq[0]*nq[0] + nq[1]*nq[1] + nq[2]*nq[2] + nq[3]*nq[3]);
    for (int k = 0; k < 4; k++) q[k] = nq[k] * invn;
    float a = dt * om, ca = cosf(a), sa = sinf(a);
    float nL[3] = {L[0], L[1], L[2]};
    if (ax == 0) { nL[1] = ca * L[1] + sa * L[2]; nL[2] = -sa * L[1] + ca * L[2]; }
    else if (ax == 1) { nL[0] = ca * L[0] - sa * L[2]; nL[2] = sa * L[0] + ca * L[2]; }
    else { nL[0] = ca * L[0] + sa * L[1]; nL[1] = -sa * L[0] + ca * L[1]; }
    L[0] = nL[0]; L[1] = nL[1]; L[2] = nL[2];
}

static bm_status base_clump_step_cpu(dem_vs_state *st)
{
    const uint32_t nc = st->n, sc = st->sc, ns = nc * sc, hs = st->hist_slots;
    const bm_dem_grid_desc *g = &st->grid;
    const uint32_t gnx = g->nx, gny = g->ny, gnz = g->nz;
    const float ox = g->origin_x, oy = g->origin_y, oz = g->origin_z;
    const float cs = g->cell_size;
    const float lx = (float)gnx * g->cell_size, ly = (float)gny * g->cell_size,
                lz = (float)gnz * g->cell_size;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float dt = st->clp.dt, hdt = 0.5f * dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    float *p = st->b_pos_out, *q = st->b_quat_out, *v = st->b_vel_out,
          *w = st->b_omg_out;
    memcpy(p, st->b_pos_in, (size_t)nc * 16u);
    memcpy(q, st->b_quat_in, (size_t)nc * 16u);
    memcpy(v, st->b_vel_in, (size_t)nc * 16u);
    memcpy(w, st->b_omg_in, (size_t)nc * 16u);
    bm_dem_contact_slot *ha = st->sc_ha, *hb = st->sc_hb;
    if (hs > 0u) memset(ha, 0xFF, (size_t)ns * hs * 16u);

    const float *ci = st->b_inert_in, *ls = st->b_ls_in;
    float *sp = st->sc_sp, *sv = st->sc_sv, *sw = st->sc_sw;
    const dvs_pair_mat_f *pmp = st->pm_tab;
    const bm_dem_wall *walls = st->walls;
    const uint32_t nw = st->n_walls;

    void (^expand_bin)(void) = ^{
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)nc * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)nc * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t c = lo; c < hi; c++) {
                float ww[3];
                base_qrot_f(&q[4u * c], &w[4u * c], ww);
                float m_sub = p[4u * c + 3u];
                for (uint32_t s = 0u; s < sc; s++) {
                    uint32_t idx = c * sc + s;
                    float rw[3];
                    base_qrot_f(&q[4u * c], &ls[4u * idx], rw);
                    float x = p[4u * c + 0u] + rw[0];
                    float y = p[4u * c + 1u] + rw[1];
                    float z = p[4u * c + 2u] + rw[2];
                    if (px) { x = ox + fmodf(x - ox, lx); if (x < ox) x += lx; }
                    if (py) { y = oy + fmodf(y - oy, ly); if (y < oy) y += ly; }
                    if (pz) { z = oz + fmodf(z - oz, lz); if (z < oz) z += lz; }
                    sp[4u * idx + 0u] = x; sp[4u * idx + 1u] = y;
                    sp[4u * idx + 2u] = z; sp[4u * idx + 3u] = ls[4u * idx + 3u];
                    sv[4u * idx + 0u] = v[4u * c + 0u] + (ww[1] * rw[2] - ww[2] * rw[1]);
                    sv[4u * idx + 1u] = v[4u * c + 1u] + (ww[2] * rw[0] - ww[0] * rw[2]);
                    sv[4u * idx + 2u] = v[4u * c + 2u] + (ww[0] * rw[1] - ww[1] * rw[0]);
                    sv[4u * idx + 3u] = m_sub;
                    sw[4u * idx + 0u] = ww[0]; sw[4u * idx + 1u] = ww[1];
                    sw[4u * idx + 2u] = ww[2]; sw[4u * idx + 3u] = 0.0f;
                }
            }
        });
        base_build_cells_zero_malloc(sp, ns, g, st->sc_pcid, st->sc_co,
                                     st->sc_cp, st->sc_ccur, st->sc_th_hist,
                                     DVS_CPU_THREADS);
    };

    uint32_t *co = st->sc_co, *cpa = st->sc_cp;
    void (^eval_kick)(int, float, const bm_dem_contact_slot *,
                      bm_dem_contact_slot *) =
        ^(int stage, float sdt, const bm_dem_contact_slot *hin,
          bm_dem_contact_slot *hout) {
            dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
                const uint32_t lo = (uint32_t)(((uint64_t)nc * tid) / DVS_CPU_THREADS);
                const uint32_t hi =
                    (uint32_t)(((uint64_t)nc * (tid + 1u)) / DVS_CPU_THREADS);
                for (uint32_t c = lo; c < hi; c++) {
                    float M = p[4u * c + 3u];
                    float F[3] = {M * st->clp.gx, M * st->clp.gy, M * st->clp.gz};
                    float Tw[3] = {0.0f, 0.0f, 0.0f};
                    for (uint32_t s = 0u; s < sc; s++) {
                        uint32_t i = c * sc + s;
                        float xi = sp[4u * i + 0u], yi = sp[4u * i + 1u],
                              zi = sp[4u * i + 2u], ri = sp[4u * i + 3u];
                        const float *vi = &sv[4u * i], *wi = &sw[4u * i];
                        float mi = vi[3];
                        float rw[3];
                        base_qrot_f(&q[4u * c], &ls[4u * i], rw);
                        const bm_dem_contact_slot *hi_r =
                            (hin && hs > 0u) ? &hin[(size_t)i * hs] : NULL;
                        bm_dem_contact_slot *ho_r =
                            (hout && hs > 0u) ? &hout[(size_t)i * hs] : NULL;
                        uint32_t h_cnt = 0u;
                        float fsi[3] = {0, 0, 0}, tsi[3] = {0, 0, 0};
                        uint32_t cx = dvs_cell_1d_f(xi, ox, cs, gnx, px);
                        uint32_t cy = dvs_cell_1d_f(yi, oy, cs, gny, py);
                        uint32_t cz = dvs_cell_1d_f(zi, oz, cs, gnz, pz);
                        uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
                        ref_axis_nbrs(cx, gnx, px, xn, &nxc);
                        ref_axis_nbrs(cy, gny, py, yn, &nyc);
                        ref_axis_nbrs(cz, gnz, pz, zn, &nzc);
                        for (uint32_t iz = 0u; iz < nzc; iz++)
                            for (uint32_t iy = 0u; iy < nyc; iy++)
                                for (uint32_t ix = 0u; ix < nxc; ix++) {
                                    uint32_t cid = (zn[iz] * gny + yn[iy]) * gnx + xn[ix];
                                    for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                                        uint32_t j = cpa[k];
                                        if ((j / sc) == c) continue;
                                        float dx = dvs_wrap_f(sp[4u * j + 0u] - xi, lx, px);
                                        float dy = dvs_wrap_f(sp[4u * j + 1u] - yi, ly, py);
                                        float dz = dvs_wrap_f(sp[4u * j + 2u] - zi, lz, pz);
                                        float rj = sp[4u * j + 3u];
                                        float cut = ri + rj;
                                        float d2 = dx * dx + dy * dy + dz * dz;
                                        if (d2 >= cut * cut) continue;
                                        float d = sqrtf(d2);
                                        float dn = cut - d;
                                        if (dn <= 0.0f) continue;
                                        float nxc_f = d > 0.0f ? dx / d : 0.0f;
                                        float nyc_f = d > 0.0f ? dy / d : 0.0f;
                                        float nzc_f = d > 0.0f ? dz / d : (i < j ? 1.0f : -1.0f);
                                        const float *vj = &sv[4u * j], *wj = &sw[4u * j];
                                        float mj = vj[3];
                                        float dt_o[3], dt_n[3], fc[3], tc[3];
                                        base_hist_lookup_f(hi_r, hs, j, dt_o);
                                        base_hmt_f32(nxc_f, nyc_f, nzc_f, dn,
                                                     d * (ri / cut), d * (rj / cut),
                                                     ri * (rj / cut),
                                                     mi * (mj / (mi + mj)), vi, wi, vj, wj,
                                                     &pmp[0], sdt, dt_o, fc, tc, dt_n);
                                        fsi[0] += fc[0]; fsi[1] += fc[1]; fsi[2] += fc[2];
                                        tsi[0] += tc[0]; tsi[1] += tc[1]; tsi[2] += tc[2];
                                        if (ho_r && h_cnt < hs) {
                                            ho_r[h_cnt].partner_id = j;
                                            ho_r[h_cnt].dt_x = dt_n[0];
                                            ho_r[h_cnt].dt_y = dt_n[1];
                                            ho_r[h_cnt].dt_z = dt_n[2];
                                            h_cnt++;
                                        }
                                    }
                                }
                        for (uint32_t wl = 0u; wl < nw; wl++) {
                            double nxw, nyw, nzw, dnw, ellw, vwd[3], wwd[3];
                            if (!ref_wall_geom_d(&walls[wl], xi, yi, zi, ri, 0.0, 0u,
                                                 &nxw, &nyw, &nzw, &dnw, &ellw, vwd, wwd))
                                continue;
                            float vwf[3] = {(float)vwd[0], (float)vwd[1], (float)vwd[2]};
                            float wwf[3] = {(float)wwd[0], (float)wwd[1], (float)wwd[2]};
                            float dt_o[3], dt_n[3], fc[3], tc[3];
                            base_hist_lookup_f(hi_r, hs, BM_DEM_HIST_WALL_BASE | wl, dt_o);
                            base_hmt_f32((float)nxw, (float)nyw, (float)nzw, (float)dnw,
                                         (float)ellw, 0.0f, ri, mi, vi, wi, vwf, wwf,
                                         &pmp[0], sdt, dt_o, fc, tc, dt_n);
                            fsi[0] += fc[0]; fsi[1] += fc[1]; fsi[2] += fc[2];
                            tsi[0] += tc[0]; tsi[1] += tc[1]; tsi[2] += tc[2];
                            if (ho_r && h_cnt < hs) {
                                ho_r[h_cnt].partner_id = BM_DEM_HIST_WALL_BASE | wl;
                                ho_r[h_cnt].dt_x = dt_n[0];
                                ho_r[h_cnt].dt_y = dt_n[1];
                                ho_r[h_cnt].dt_z = dt_n[2];
                                h_cnt++;
                            }
                        }
                        if (ho_r) {
                            for (uint32_t ss = h_cnt; ss < hs; ss++) {
                                ho_r[ss].partner_id = BM_DEM_HIST_EMPTY;
                                ho_r[ss].dt_x = ho_r[ss].dt_y = ho_r[ss].dt_z = 0.0f;
                            }
                        }
                        F[0] += fsi[0]; F[1] += fsi[1]; F[2] += fsi[2];
                        Tw[0] += tsi[0] + (rw[1] * fsi[2] - rw[2] * fsi[1]);
                        Tw[1] += tsi[1] + (rw[2] * fsi[0] - rw[0] * fsi[2]);
                        Tw[2] += tsi[2] + (rw[0] * fsi[1] - rw[1] * fsi[0]);
                    }
                    float qi[4] = {q[4u * c + 0u], -q[4u * c + 1u],
                                   -q[4u * c + 2u], -q[4u * c + 3u]};
                    float Tb[3];
                    base_qrot_f(qi, Tw, Tb);
                    const float *iner = &ci[4u * c];
                    float invM = 1.0f / M;
                    for (int k = 0; k < 3; k++) {
                        v[4u * c + k] += hdt * F[k] * invM;
                        w[4u * c + k] += hdt * Tb[k] / iner[k];
                    }
                    if (stage == 0 || stage == 1) {
                        if (stage == 1) {
                            for (int k = 0; k < 3; k++) {
                                v[4u * c + k] += hdt * F[k] * invM;
                                w[4u * c + k] += hdt * Tb[k] / iner[k];
                            }
                        }
                        for (int k = 0; k < 3; k++) {
                            float x = p[4u * c + k] + dt * v[4u * c + k];
                            if (k == 0 && px) { x = ox + fmodf(x - ox, lx); if (x < ox) x += lx; }
                            if (k == 1 && py) { x = oy + fmodf(x - oy, ly); if (x < oy) x += ly; }
                            if (k == 2 && pz) { x = oz + fmodf(x - oz, lz); if (x < oz) x += lz; }
                            p[4u * c + k] = x;
                        }
                        float L[3] = {iner[0] * w[4u * c + 0u], iner[1] * w[4u * c + 1u],
                                      iner[2] * w[4u * c + 2u]};
                        base_dlm_axis_f(&q[4u * c], L, iner, 0, hdt);
                        base_dlm_axis_f(&q[4u * c], L, iner, 1, hdt);
                        base_dlm_axis_f(&q[4u * c], L, iner, 2, dt);
                        base_dlm_axis_f(&q[4u * c], L, iner, 1, hdt);
                        base_dlm_axis_f(&q[4u * c], L, iner, 0, hdt);
                        for (int k = 0; k < 3; k++) w[4u * c + k] = L[k] / iner[k];
                    }
                }
            });
        };

    expand_bin();
    eval_kick(0, 0.0f, ha, NULL);
    for (uint32_t sub = 0u; sub < st->n_substeps; sub++) {
        expand_bin();
        int stg = (sub + 1u < st->n_substeps) ? 1 : 2;
        eval_kick(stg, dt, ha, hb);
        bm_dem_contact_slot *ht = ha; ha = hb; hb = ht;
    }
    return BM_OK;
}

static bm_status base_diagnostics_cpu(dem_vs_state *st, int use_vdsp)
{
    const uint32_t n = st->n;
    const bm_dem_grid_desc *g = &st->grid;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz;
    const float ox = g->origin_x, oy = g->origin_y, oz = g->origin_z;
    const float cs = g->cell_size;
    const int px = (g->periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (g->periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (g->periodic & BM_DEM_PERIODIC_Z) != 0u;
    const float lx = (float)nx * g->cell_size, ly = (float)ny * g->cell_size,
                lz = (float)nz * g->cell_size;
    const double vol = st->dp.volume > 0.0f
                           ? (double)st->dp.volume
                           : ((double)lx * (double)ly * (double)lz);
    const float *pos = st->b_pos_in, *vel = st->b_vel_in, *omg = st->b_omg_in;
    const uint32_t *co = st->b_co_in, *cp = st->b_cp_in;
    float *pstr_o = st->b_pstr_out;
    uint32_t *pcrd_o = st->b_pcrd_out;
    const dvs_pair_mat_f *pm0 = &st->pm_tab[0];
    const float dt = st->dp.dt;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    double tm = 0.0, mv[3] = {0, 0, 0};
    if (use_vdsp) {
        float *vm = st->sc_vd_m, *vx = st->sc_vd_vx, *vy = st->sc_vd_vy,
              *vz = st->sc_vd_vz;
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t i = lo; i < hi; i++) {
                vx[i] = vel[4u * i + 0u]; vy[i] = vel[4u * i + 1u];
                vz[i] = vel[4u * i + 2u]; vm[i] = vel[4u * i + 3u];
            }
        });
        float f_tm = 0.0f, f_mx = 0.0f, f_my = 0.0f, f_mz = 0.0f;
        vDSP_sve(vm, 1, &f_tm, n);
        vDSP_dotpr(vm, 1, vx, 1, &f_mx, n);
        vDSP_dotpr(vm, 1, vy, 1, &f_my, n);
        vDSP_dotpr(vm, 1, vz, 1, &f_mz, n);
        tm = f_tm; mv[0] = f_mx; mv[1] = f_my; mv[2] = f_mz;
    } else {
        double th_m[DVS_CPU_THREADS], th_mv[DVS_CPU_THREADS][3];
        double *th_m_p = th_m;
        double (*th_mv_p)[3] = th_mv;
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi =
                (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            double lm = 0.0, l0 = 0.0, l1 = 0.0, l2 = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                double m = vel[4u * i + 3u];
                lm += m;
                l0 += m * vel[4u * i + 0u];
                l1 += m * vel[4u * i + 1u];
                l2 += m * vel[4u * i + 2u];
            }
            th_m_p[tid] = lm; th_mv_p[tid][0] = l0; th_mv_p[tid][1] = l1; th_mv_p[tid][2] = l2;
        });
        for (uint32_t t = 0u; t < DVS_CPU_THREADS; t++) {
            tm += th_m[t]; mv[0] += th_mv[t][0]; mv[1] += th_mv[t][1]; mv[2] += th_mv[t][2];
        }
    }
    double mean_v[3] = {tm > 0.0 ? mv[0] / tm : 0.0, tm > 0.0 ? mv[1] / tm : 0.0,
                        tm > 0.0 ? mv[2] / tm : 0.0};
    const float mv_f0 = (float)mean_v[0], mv_f1 = (float)mean_v[1],
                mv_f2 = (float)mean_v[2];

    double t_vir[DVS_CPU_THREADS][9], t_fab[DVS_CPU_THREADS][9];
    double t_vol[DVS_CPU_THREADS], t_ke[DVS_CPU_THREADS], t_ktr[DVS_CPU_THREADS];
    uint64_t t_cc[DVS_CPU_THREADS];
    double (*t_vir_p)[9] = t_vir, (*t_fab_p)[9] = t_fab;
    double *t_vol_p = t_vol, *t_ke_p = t_ke, *t_ktr_p = t_ktr;
    uint64_t *t_cc_p = t_cc;
    float *vd_vir = st->sc_vd_vir, *vd_fab = st->sc_vd_fab;
    float *vd_vol = st->sc_vd_vol, *vd_ke = st->sc_vd_ke, *vd_ktr = st->sc_vd_ktr;

    dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
        const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
        const uint32_t hi =
            (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
        double lvir[9] = {0}, lfab[9] = {0}, lvol = 0.0, lke = 0.0, lktr = 0.0;
        uint64_t lcc = 0ull;
        for (uint32_t i = lo; i < hi; i++) {
            float xi = pos[4u * i + 0u], yi = pos[4u * i + 1u],
                  zi = pos[4u * i + 2u], ri = pos[4u * i + 3u];
            const float *vi = &vel[4u * i], *wi = &omg[4u * i];
            float mi = vi[3];
            float vp[3] = {vi[0] - mv_f0, vi[1] - mv_f1, vi[2] - mv_f2};
            float pstr[9], pfab[9] = {0};
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++) pstr[a * 3 + b] = mi * vp[a] * vp[b];
            float voli = (float)((4.0 / 3.0) * DVS_PI) * ri * ri * ri;
            float v2 = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
            float w2 = wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2];
            float kei = 0.5f * mi * (v2 + 0.4f * ri * ri * w2);
            float ktri = mi * (vp[0] * vp[0] + vp[1] * vp[1] + vp[2] * vp[2]);

            uint32_t cx = dvs_cell_1d_f(xi, ox, cs, nx, px);
            uint32_t cy = dvs_cell_1d_f(yi, oy, cs, ny, py);
            uint32_t cz = dvs_cell_1d_f(zi, oz, cs, nz, pz);
            uint32_t xn[3], yn[3], zn[3], nxc, nyc, nzc;
            ref_axis_nbrs(cx, nx, px, xn, &nxc);
            ref_axis_nbrs(cy, ny, py, yn, &nyc);
            ref_axis_nbrs(cz, nz, pz, zn, &nzc);
            uint32_t deg_i = 0u;
            for (uint32_t iz = 0u; iz < nzc; iz++)
                for (uint32_t iy = 0u; iy < nyc; iy++)
                    for (uint32_t ix = 0u; ix < nxc; ix++) {
                        uint32_t cid = (zn[iz] * ny + yn[iy]) * nx + xn[ix];
                        for (uint32_t k = co[cid]; k < co[cid + 1u]; k++) {
                            uint32_t j = cp[k];
                            if (j == i) continue;
                            float dx = dvs_wrap_f(pos[4u * j + 0u] - xi, lx, px);
                            float dy = dvs_wrap_f(pos[4u * j + 1u] - yi, ly, py);
                            float dz = dvs_wrap_f(pos[4u * j + 2u] - zi, lz, pz);
                            float rj = pos[4u * j + 3u];
                            float cut = ri + rj;
                            float d2 = dx * dx + dy * dy + dz * dz;
                            if (d2 >= cut * cut) continue;
                            float d = sqrtf(d2);
                            float dn = cut - d;
                            if (dn <= 0.0f) continue;
                            float nv[3] = {d > 0.0f ? dx / d : 0.0f,
                                           d > 0.0f ? dy / d : 0.0f,
                                           d > 0.0f ? dz / d : (i < j ? 1.0f : -1.0f)};
                            const float *vj = &vel[4u * j], *wj = &omg[4u * j];
                            float mj = vj[3];
                            float dt_o[3] = {0, 0, 0}, dt_n[3], fc[3], tc[3];
                            float ell_i = d * (ri / cut);
                            base_hmt_f32(nv[0], nv[1], nv[2], dn, ell_i,
                                         d * (rj / cut), ri * (rj / cut),
                                         mi * (mj / (mi + mj)), vi, wi, vj, wj,
                                         pm0, dt, dt_o, fc, tc, dt_n);
                            float lv[3] = {0.5f * dx, 0.5f * dy, 0.5f * dz};
                            for (int a = 0; a < 3; a++)
                                for (int b = 0; b < 3; b++) {
                                    pstr[a * 3 + b] += lv[a] * (-fc[b]);
                                    pfab[a * 3 + b] += 0.5f * nv[a] * nv[b];
                                }
                            deg_i++;
                        }
                    }
            memcpy(&pstr_o[(size_t)i * 9u], pstr, 36u);
            pcrd_o[i] = deg_i;
            lcc += deg_i;
            if (use_vdsp) {
                for (int q = 0; q < 9; q++) {
                    vd_vir[(size_t)q * n + i] = pstr[q];
                    vd_fab[(size_t)q * n + i] = pfab[q];
                }
                vd_vol[i] = voli; vd_ke[i] = kei; vd_ktr[i] = ktri;
            } else {
                for (int q = 0; q < 9; q++) { lvir[q] += pstr[q]; lfab[q] += pfab[q]; }
                lvol += voli; lke += kei; lktr += ktri;
            }
        }
        if (!use_vdsp) {
            for (int q = 0; q < 9; q++) { t_vir_p[tid][q] = lvir[q]; t_fab_p[tid][q] = lfab[q]; }
            t_vol_p[tid] = lvol; t_ke_p[tid] = lke; t_ktr_p[tid] = lktr;
        }
        t_cc_p[tid] = lcc;
    });

    double vir[9] = {0}, fab[9] = {0}, vs = 0.0, ke = 0.0, ktr = 0.0;
    uint64_t cc = 0ull;
    for (uint32_t t = 0u; t < DVS_CPU_THREADS; t++) cc += t_cc[t];
    if (use_vdsp) {
        for (int q = 0; q < 9; q++) {
            float sv_v = 0.0f, sv_f = 0.0f;
            vDSP_sve(vd_vir + (size_t)q * n, 1, &sv_v, n);
            vDSP_sve(vd_fab + (size_t)q * n, 1, &sv_f, n);
            vir[q] = sv_v; fab[q] = sv_f;
        }
        float f_vs = 0.0f, f_ke = 0.0f, f_kt = 0.0f;
        vDSP_sve(vd_vol, 1, &f_vs, n);
        vDSP_sve(vd_ke, 1, &f_ke, n);
        vDSP_sve(vd_ktr, 1, &f_kt, n);
        vs = f_vs; ke = f_ke; ktr = f_kt;
    } else {
        for (uint32_t t = 0u; t < DVS_CPU_THREADS; t++) {
            for (int q = 0; q < 9; q++) { vir[q] += t_vir[t][q]; fab[q] += t_fab[t][q]; }
            vs += t_vol[t]; ke += t_ke[t]; ktr += t_ktr[t];
        }
    }
    bm_dem_diagnostics_out *o = &st->b_diag_out;
    memset(o, 0, sizeof *o);
    uint64_t nc_tot = cc / 2ull;
    o->contact_count = nc_tot;
    for (int q = 0; q < 9; q++) {
        o->stress[q] = vir[q] / vol;
        o->fabric[q] = nc_tot > 0ull ? (fab[q] / (double)nc_tot) : 0.0;
    }
    o->pressure = (o->stress[0] + o->stress[4] + o->stress[8]) / 3.0;
    o->coordination_number = (double)cc / (double)n;
    o->packing_fraction = vs / vol;
    o->kinetic_energy = ke;
    o->granular_temp = tm > 0.0 ? (ktr / (3.0 * tm)) : 0.0;
    o->total_mass = tm;
    o->mean_vel[0] = mean_v[0]; o->mean_vel[1] = mean_v[1]; o->mean_vel[2] = mean_v[2];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Cell-Packed MPSGraph Diagnostics Baseline (L1/L0/exL1/exL0 + .ev)
// ---------------------------------------------------------------------------

static int make_cp_diag_graph(dvs_mps_bundle *bun, uint32_t cblk,
                              uint32_t ncells_p1, uint32_t mc,
                              const bm_dem_grid_desc *gd,
                              const dvs_pair_mat_f *pm0, float dt)
{
    @try {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *all_pos =
            [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ]
                           dataType:MPSDataTypeFloat32
                               name:@"all_pos"];
        MPSGraphTensor *all_vel =
            [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ]
                           dataType:MPSDataTypeFloat32
                               name:@"all_vel"];
        MPSGraphTensor *all_omg =
            [g placeholderWithShape:@[ @(ncells_p1), @(mc), @4 ]
                           dataType:MPSDataTypeFloat32
                               name:@"all_omg"];
        MPSGraphTensor *mean_v =
            [g placeholderWithShape:@[ @1, @1, @3 ]
                           dataType:MPSDataTypeFloat32
                               name:@"mean_v"];
        MPSGraphTensor *tgt = [g placeholderWithShape:@[ @(cblk) ]
                                             dataType:MPSDataTypeInt32
                                                 name:@"tgt"];
        MPSGraphTensor *nbr = [g placeholderWithShape:@[ @(cblk * 27u) ]
                                             dataType:MPSDataTypeInt32
                                                 name:@"nbr"];

        const NSInteger K27 = (NSInteger)(27u * mc);
        MPSGraphTensor *tp = [g gatherWithUpdatesTensor:all_pos
                                          indicesTensor:tgt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil]; // [C, mc, 4]
        MPSGraphTensor *tv = [g gatherWithUpdatesTensor:all_vel
                                          indicesTensor:tgt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];
        MPSGraphTensor *tw = [g gatherWithUpdatesTensor:all_omg
                                          indicesTensor:tgt
                                                   axis:0
                                        batchDimensions:0
                                                   name:nil];

        MPSGraphTensor *np = [g reshapeTensor:[g gatherWithUpdatesTensor:all_pos
                                                           indicesTensor:nbr
                                                                    axis:0
                                                         batchDimensions:0
                                                                    name:nil]
                                    withShape:@[ @(cblk), @(K27), @4 ]
                                         name:nil];
        MPSGraphTensor *nv = [g reshapeTensor:[g gatherWithUpdatesTensor:all_vel
                                                           indicesTensor:nbr
                                                                    axis:0
                                                         batchDimensions:0
                                                                    name:nil]
                                    withShape:@[ @(cblk), @(K27), @4 ]
                                         name:nil];
        MPSGraphTensor *nw = [g reshapeTensor:[g gatherWithUpdatesTensor:all_omg
                                                           indicesTensor:nbr
                                                                    axis:0
                                                         batchDimensions:0
                                                                    name:nil]
                                    withShape:@[ @(cblk), @(K27), @4 ]
                                         name:nil];

        // Broadcast target [C, mc, 1, 3] vs neighbor [C, 1, K27, 3]
        MPSGraphTensor *px = [g sliceTensor:tp dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *pr = [g sliceTensor:tp dimension:2 start:3 length:1 name:nil]; // [C, mc, 1]
        MPSGraphTensor *vx = [g sliceTensor:tv dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *vm = [g sliceTensor:tv dimension:2 start:3 length:1 name:nil];
        MPSGraphTensor *wx = [g sliceTensor:tw dimension:2 start:0 length:3 name:nil];

        MPSGraphTensor *qx = [g sliceTensor:np dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *qr = [g sliceTensor:np dimension:2 start:3 length:1 name:nil];
        MPSGraphTensor *qv = [g sliceTensor:nv dimension:2 start:0 length:3 name:nil];
        MPSGraphTensor *qm = [g sliceTensor:nv dimension:2 start:3 length:1 name:nil];
        MPSGraphTensor *qw = [g sliceTensor:nw dimension:2 start:0 length:3 name:nil];

        MPSGraphTensor *pi4 = [g expandDimsOfTensor:px axis:2 name:nil];
        MPSGraphTensor *ri4 = [g expandDimsOfTensor:pr axis:2 name:nil];
        MPSGraphTensor *vi4 = [g expandDimsOfTensor:vx axis:2 name:nil];
        MPSGraphTensor *mi4 = [g expandDimsOfTensor:vm axis:2 name:nil];
        MPSGraphTensor *wi4 = [g expandDimsOfTensor:wx axis:2 name:nil];

        MPSGraphTensor *pj4 = [g expandDimsOfTensor:qx axis:1 name:nil];
        MPSGraphTensor *rj4 = [g expandDimsOfTensor:qr axis:1 name:nil];
        MPSGraphTensor *vj4 = [g expandDimsOfTensor:qv axis:1 name:nil];
        MPSGraphTensor *mj4 = [g expandDimsOfTensor:qm axis:1 name:nil];
        MPSGraphTensor *wj4 = [g expandDimsOfTensor:qw axis:1 name:nil];

        MPSGraphTensor *d = [g subtractionWithPrimaryTensor:pj4 secondaryTensor:pi4 name:nil];
        if (gd->periodic != 0u) {
            float L[3] = {(float)gd->nx * gd->cell_size,
                          (float)gd->ny * gd->cell_size,
                          (float)gd->nz * gd->cell_size};
            float mask_p[3] = {(gd->periodic & BM_DEM_PERIODIC_X) ? 1.0f : 0.0f,
                               (gd->periodic & BM_DEM_PERIODIC_Y) ? 1.0f : 0.0f,
                               (gd->periodic & BM_DEM_PERIODIC_Z) ? 1.0f : 0.0f};
            MPSGraphTensor *cL =
                [g constantWithData:[NSData dataWithBytes:L length:sizeof L]
                              shape:@[ @1, @1, @1, @3 ]
                           dataType:MPSDataTypeFloat32];
            MPSGraphTensor *cMp =
                [g constantWithData:[NSData dataWithBytes:mask_p length:sizeof mask_p]
                              shape:@[ @1, @1, @1, @3 ]
                           dataType:MPSDataTypeFloat32];
            MPSGraphTensor *chalf = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *sh = [g floorWithTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:d secondaryTensor:cL name:nil]
                                                                 secondaryTensor:chalf
                                                                            name:nil]
                                               name:nil];
            d = [g subtractionWithPrimaryTensor:d
                                secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cL secondaryTensor:sh name:nil]
                                                                   secondaryTensor:cMp
                                                                              name:nil]
                                           name:nil];
        }

        MPSGraphTensor *c0 = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ceps = [g constantWithScalar:1e-12 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ceps2 = [g constantWithScalar:1e-24 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *d2 = [g reductionSumWithTensor:[g squareWithTensor:d name:nil] axis:3 name:nil];
        MPSGraphTensor *dist = [g squareRootWithTensor:[g maximumWithPrimaryTensor:d2 secondaryTensor:ceps2 name:nil] name:nil];
        MPSGraphTensor *r_sum = [g additionWithPrimaryTensor:ri4 secondaryTensor:rj4 name:nil];
        MPSGraphTensor *dn_raw = [g subtractionWithPrimaryTensor:r_sum secondaryTensor:dist name:nil];

        MPSGraphTensor *m_ok = [g logicalANDWithPrimaryTensor:
            [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:ri4 secondaryTensor:c0 name:nil]
                           secondaryTensor:[g greaterThanWithPrimaryTensor:rj4 secondaryTensor:c0 name:nil]
                                      name:nil]
            secondaryTensor:
            [g logicalANDWithPrimaryTensor:[g greaterThanWithPrimaryTensor:d2 secondaryTensor:c0 name:nil]
                           secondaryTensor:[g greaterThanWithPrimaryTensor:dn_raw secondaryTensor:c0 name:nil]
                                      name:nil]
            name:nil];
        MPSGraphTensor *mask = [g castTensor:m_ok toType:MPSDataTypeFloat32 name:nil]; // [C, mc, K27, 1]
        MPSGraphTensor *dn = [g maximumWithPrimaryTensor:dn_raw secondaryTensor:c0 name:nil];

        MPSGraphTensor *nvec = [g divisionWithPrimaryTensor:d secondaryTensor:dist name:nil];
        MPSGraphTensor *r_sum_s = [g maximumWithPrimaryTensor:r_sum secondaryTensor:ceps name:nil];
        MPSGraphTensor *m_sum_s = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:mi4 secondaryTensor:mj4 name:nil]
                                              secondaryTensor:ceps name:nil];
        MPSGraphTensor *r_star = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ri4 secondaryTensor:rj4 name:nil]
                                              secondaryTensor:r_sum_s name:nil];
        MPSGraphTensor *m_star = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:mi4 secondaryTensor:mj4 name:nil]
                                              secondaryTensor:m_sum_s name:nil];
        MPSGraphTensor *ell_i = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dist secondaryTensor:ri4 name:nil]
                                             secondaryTensor:r_sum_s name:nil];
        MPSGraphTensor *ell_j = [g divisionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dist secondaryTensor:rj4 name:nil]
                                             secondaryTensor:r_sum_s name:nil];

        // Relative contact velocity vr = (vi - vj) + (ell_i*wi + ell_j*wj) x n
        MPSGraphTensor *av = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ell_i secondaryTensor:wi4 name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:ell_j secondaryTensor:wj4 name:nil]
                                                     name:nil];
        MPSGraphTensor *ax = [g sliceTensor:av dimension:3 start:0 length:1 name:nil];
        MPSGraphTensor *ay = [g sliceTensor:av dimension:3 start:1 length:1 name:nil];
        MPSGraphTensor *az = [g sliceTensor:av dimension:3 start:2 length:1 name:nil];
        MPSGraphTensor *nx_t = [g sliceTensor:nvec dimension:3 start:0 length:1 name:nil];
        MPSGraphTensor *ny_t = [g sliceTensor:nvec dimension:3 start:1 length:1 name:nil];
        MPSGraphTensor *nz_t = [g sliceTensor:nvec dimension:3 start:2 length:1 name:nil];
        MPSGraphTensor *cx_t = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ay secondaryTensor:nz_t name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:az secondaryTensor:ny_t name:nil]
                                                          name:nil];
        MPSGraphTensor *cy_t = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:az secondaryTensor:nx_t name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:nz_t name:nil]
                                                          name:nil];
        MPSGraphTensor *cz_t = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:ax secondaryTensor:ny_t name:nil]
                                               secondaryTensor:[g multiplicationWithPrimaryTensor:ay secondaryTensor:nx_t name:nil]
                                                          name:nil];
        MPSGraphTensor *cross_an = [g concatTensors:@[ cx_t, cy_t, cz_t ] dimension:3 name:nil];
        MPSGraphTensor *vr = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:vi4 secondaryTensor:vj4 name:nil]
                                          secondaryTensor:cross_an name:nil];
        MPSGraphTensor *vn = [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:vr secondaryTensor:nvec name:nil] axis:3 name:nil];
        MPSGraphTensor *vt = [g subtractionWithPrimaryTensor:vr
                                             secondaryTensor:[g multiplicationWithPrimaryTensor:vn secondaryTensor:nvec name:nil]
                                                        name:nil];

        // Hertz-Mindlin-Tsuji normal + Mindlin tangential (hist_in == NULL -> dt_old = 0)
        MPSGraphTensor *sq_rd = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g multiplicationWithPrimaryTensor:r_star secondaryTensor:dn name:nil]
                                                                    secondaryTensor:c0 name:nil]
                                                   name:nil];
        MPSGraphTensor *c_43e = [g constantWithScalar:(4.0 / 3.0) * (double)pm0->e_star dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_2e = [g constantWithScalar:2.0 * (double)pm0->e_star dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_8g = [g constantWithScalar:8.0 * (double)pm0->g_star dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_dc = [g constantWithScalar:(double)pm0->damp_coeff dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_mu = [g constantWithScalar:(double)pm0->mu_s dataType:MPSDataTypeFloat32];
        MPSGraphTensor *c_dt = [g constantWithScalar:(double)dt dataType:MPSDataTypeFloat32];

        MPSGraphTensor *sn = [g multiplicationWithPrimaryTensor:c_2e secondaryTensor:sq_rd name:nil];
        MPSGraphTensor *fn_el = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_43e secondaryTensor:sq_rd name:nil]
                                                   secondaryTensor:dn name:nil];
        MPSGraphTensor *fn_dp = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c_dc
                                                                                      secondaryTensor:[g squareRootWithTensor:[g multiplicationWithPrimaryTensor:sn secondaryTensor:m_star name:nil] name:nil]
                                                                                                 name:nil]
                                                   secondaryTensor:vn name:nil];
        MPSGraphTensor *fn = [g maximumWithPrimaryTensor:[g additionWithPrimaryTensor:fn_el secondaryTensor:fn_dp name:nil]
                                         secondaryTensor:c0 name:nil];

        MPSGraphTensor *st_k = [g multiplicationWithPrimaryTensor:c_8g secondaryTensor:sq_rd name:nil];
        MPSGraphTensor *gt_k = [g multiplicationWithPrimaryTensor:c_dc
                                                  secondaryTensor:[g squareRootWithTensor:[g multiplicationWithPrimaryTensor:st_k secondaryTensor:m_star name:nil] name:nil]
                                                             name:nil];
        MPSGraphTensor *t_coeff = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:st_k secondaryTensor:c_dt name:nil]
                                               secondaryTensor:gt_k name:nil];
        MPSGraphTensor *ft_raw = [g negativeWithTensor:[g multiplicationWithPrimaryTensor:t_coeff secondaryTensor:vt name:nil] name:nil];
        MPSGraphTensor *ft_mag = [g squareRootWithTensor:[g maximumWithPrimaryTensor:[g reductionSumWithTensor:[g squareWithTensor:ft_raw name:nil] axis:3 name:nil]
                                                                     secondaryTensor:ceps2 name:nil]
                                                    name:nil];
        MPSGraphTensor *ft_lim = [g multiplicationWithPrimaryTensor:c_mu secondaryTensor:fn name:nil];
        MPSGraphTensor *c1 = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ft_sc = [g minimumWithPrimaryTensor:c1
                                            secondaryTensor:[g divisionWithPrimaryTensor:ft_lim secondaryTensor:ft_mag name:nil]
                                                       name:nil];
        MPSGraphTensor *ft = [g multiplicationWithPrimaryTensor:ft_raw secondaryTensor:ft_sc name:nil];

        // -fc = +fn * n - ft, half-branch lvec = 0.5 * d -> contact virial lvec_a * (-fc_b)
        MPSGraphTensor *c05_lv = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *neg_fc = [g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:fn secondaryTensor:nvec name:nil]
                                                 secondaryTensor:ft name:nil];
        MPSGraphTensor *lvec = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c05_lv secondaryTensor:d name:nil]
                                                  secondaryTensor:mask name:nil];
        MPSGraphTensor *lv_a = [g expandDimsOfTensor:lvec axis:4 name:nil];   // [C, mc, K27, 3, 1]
        MPSGraphTensor *nf_b = [g expandDimsOfTensor:neg_fc axis:3 name:nil]; // [C, mc, K27, 1, 3]
        MPSGraphTensor *cv_pair = [g reshapeTensor:[g multiplicationWithPrimaryTensor:lv_a secondaryTensor:nf_b name:nil]
                                         withShape:@[ @(cblk), @(mc), @(K27), @9 ]
                                              name:nil];
        MPSGraphTensor *c_vir = [g squeezeTensor:[g reductionSumWithTensor:cv_pair axis:2 name:nil] axis:2 name:nil]; // [C, mc, 9]

        // Kinetic stress m_i * vp_a * vp_b
        MPSGraphTensor *vp = [g subtractionWithPrimaryTensor:vx secondaryTensor:mean_v name:nil]; // [C, mc, 3]
        MPSGraphTensor *mvp = [g multiplicationWithPrimaryTensor:vm secondaryTensor:vp name:nil];
        MPSGraphTensor *kv = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g expandDimsOfTensor:mvp axis:3 name:nil]
                                                                 secondaryTensor:[g expandDimsOfTensor:vp axis:2 name:nil]
                                                                            name:nil]
                                    withShape:@[ @(cblk), @(mc), @9 ]
                                         name:nil];
        MPSGraphTensor *pstr = [g additionWithPrimaryTensor:c_vir secondaryTensor:kv name:nil]; // [C, mc, 9]

        // Contact fabric 0.5 * mask * n_a * n_b
        MPSGraphTensor *mn = [g multiplicationWithPrimaryTensor:nvec secondaryTensor:mask name:nil];
        MPSGraphTensor *cf_pair = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g expandDimsOfTensor:mn axis:4 name:nil]
                                                                      secondaryTensor:[g expandDimsOfTensor:nvec axis:3 name:nil]
                                                                                 name:nil]
                                         withShape:@[ @(cblk), @(mc), @(K27), @9 ]
                                              name:nil];
        MPSGraphTensor *c05 = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *fab_sum = [g multiplicationWithPrimaryTensor:c05
                                                     secondaryTensor:[g reshapeTensor:[g reductionSumWithTensor:cf_pair axes:@[ @0, @1, @2 ] name:nil]
                                                                            withShape:@[ @9 ] name:nil]
                                                                name:nil];
        MPSGraphTensor *vir_sum = [g reshapeTensor:[g reductionSumWithTensor:pstr axes:@[ @0, @1 ] name:nil]
                                         withShape:@[ @9 ] name:nil];
        MPSGraphTensor *pcrd_f = [g reshapeTensor:[g reductionSumWithTensor:mask axis:2 name:nil]
                                        withShape:@[ @(cblk), @(mc) ] name:nil];
        MPSGraphTensor *pcrd_u = [g castTensor:pcrd_f toType:MPSDataTypeUInt32 name:nil];
        MPSGraphTensor *cc_sum = [g reshapeTensor:[g reductionSumWithTensor:pcrd_f axes:@[ @0, @1 ] name:nil]
                                        withShape:@[ @1 ] name:nil];

        // Volume, KE, kin_tr sums across target slots (pad slots have r = 0, m = 0)
        MPSGraphTensor *c_vol = [g constantWithScalar:(4.0 / 3.0) * DVS_PI dataType:MPSDataTypeFloat32];
        MPSGraphTensor *r2 = [g squareWithTensor:pr name:nil];
        MPSGraphTensor *vol_sum = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:c_vol
                                                                                                secondaryTensor:[g multiplicationWithPrimaryTensor:r2 secondaryTensor:pr name:nil]
                                                                                                           name:nil]
                                                                        axes:@[ @0, @1, @2 ] name:nil]
                                         withShape:@[ @1 ] name:nil];
        MPSGraphTensor *v2 = [g reductionSumWithTensor:[g squareWithTensor:vx name:nil] axis:2 name:nil];
        MPSGraphTensor *w2 = [g reductionSumWithTensor:[g squareWithTensor:wx name:nil] axis:2 name:nil];
        MPSGraphTensor *c04 = [g constantWithScalar:0.4 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *ke_t = [g multiplicationWithPrimaryTensor:c05
                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:vm
                                                                                     secondaryTensor:[g additionWithPrimaryTensor:v2
                                                                                                                  secondaryTensor:[g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:c04 secondaryTensor:r2 name:nil]
                                                                                                                                                     secondaryTensor:w2 name:nil]
                                                                                                                             name:nil]
                                                                                                name:nil]
                                                             name:nil];
        MPSGraphTensor *ke_sum = [g reshapeTensor:[g reductionSumWithTensor:ke_t axes:@[ @0, @1, @2 ] name:nil]
                                        withShape:@[ @1 ] name:nil];
        MPSGraphTensor *vp2 = [g reductionSumWithTensor:[g squareWithTensor:vp name:nil] axis:2 name:nil];
        MPSGraphTensor *ktr_sum = [g reshapeTensor:[g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:vm secondaryTensor:vp2 name:nil]
                                                                        axes:@[ @0, @1, @2 ] name:nil]
                                         withShape:@[ @1 ] name:nil];

        MPSGraphTensor *gsum = [g concatTensors:@[ vir_sum, fab_sum, cc_sum, vol_sum, ke_sum, ktr_sum ]
                                      dimension:0 name:nil]; // [22]

        NSArray<MPSGraphTensor *> *f_ord = @[ all_pos, all_vel, all_omg, mean_v, tgt, nbr ];
        NSArray<MPSGraphShapedType *> *f_typ = @[
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(ncells_p1), @(mc), @4 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @1, @1, @3 ] dataType:MPSDataTypeFloat32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(cblk) ] dataType:MPSDataTypeInt32],
            [[MPSGraphShapedType alloc] initWithShape:@[ @(cblk * 27u) ] dataType:MPSDataTypeInt32],
        ];
        return dvs_bundle_compile(bun, g, f_ord, f_typ, @[ pstr, pcrd_u, gsum ]);
    } @catch (NSException *ex) {
        (void)ex;
        return 0;
    }
}

static int build_cp_mpsg_diag(dem_vs_state *st)
{
    const uint32_t nx = st->grid.nx, ny = st->grid.ny, nz = st->grid.nz;
    const uint32_t ncells = st->ncells;
    const uint32_t *co = st->b_co_in;
    const int px = (st->grid.periodic & BM_DEM_PERIODIC_X) != 0u;
    const int py = (st->grid.periodic & BM_DEM_PERIODIC_Y) != 0u;
    const int pz = (st->grid.periodic & BM_DEM_PERIODIC_Z) != 0u;

    uint32_t mc = 0u, ne = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        uint32_t cnt = co[c + 1u] - co[c];
        if (cnt > 0u) {
            ne++;
            if (cnt > mc) mc = cnt;
        }
    }
    if (ne == 0u || mc == 0u || mc > 24u) return 0;

    // Keep [cblk, mc, 27*mc, 9] <= 48 MiB and chunks <= 512
    const size_t pair_bytes = (size_t)mc * 27u * mc * 36u;
    uint32_t cblk = (uint32_t)((48u * 1024u * 1024u) / (pair_bytes > 0u ? pair_bytes : 1u));
    if (cblk > 512u) cblk = 512u;
    if (cblk < 16u) cblk = 16u;
    if (cblk > ne) cblk = ne;
    const uint32_t nfull = ne / cblk, rem = ne % cblk;
    if (nfull + (rem ? 1u : 0u) > 512u) return 0;

    const uint32_t ncp1 = ncells + 1u;
    size_t est = (size_t)ncp1 * mc * 48u + (size_t)ne * mc * 40u + (size_t)ne * 28u * 4u;
    if (est > (768ull << 20)) return 0;

    st->cp_mc = mc; st->cp_ne = ne; st->cp_cblk = cblk;
    st->cp_nfull = nfull; st->cp_rem = rem;
    st->cp_ne_cid = (uint32_t *)malloc((size_t)ne * sizeof(uint32_t));
    if (!st->cp_ne_cid) return 0;
    uint32_t pos = 0u;
    for (uint32_t c = 0u; c < ncells; c++) {
        if (co[c + 1u] > co[c]) st->cp_ne_cid[pos++] = c;
    }

    st->cp_all_pos = dvs_alloc_shared((size_t)ncp1 * mc * 16u);
    st->cp_all_vel = dvs_alloc_shared((size_t)ncp1 * mc * 16u);
    st->cp_all_omg = dvs_alloc_shared((size_t)ncp1 * mc * 16u);
    st->cp_mv_buf = dvs_alloc_shared(64u);
    if (rem > 0u) {
        st->cp_tgt_tail = dvs_alloc_shared((size_t)rem * 4u);
        st->cp_nbr_tail = dvs_alloc_shared((size_t)rem * 27u * 4u);
        st->cp_pstr_tail = dvs_alloc_shared((size_t)rem * mc * 36u);
        st->cp_pcrd_tail = dvs_alloc_shared((size_t)rem * mc * 4u);
        st->cp_gsum_tail = dvs_alloc_shared(22u * 4u);
    }
    if (!st->cp_all_pos || !st->cp_all_vel || !st->cp_all_omg || !st->cp_mv_buf ||
        (rem > 0u && (!st->cp_tgt_tail || !st->cp_nbr_tail ||
                      !st->cp_pstr_tail || !st->cp_pcrd_tail || !st->cp_gsum_tail))) {
        return 0;
    }

    int32_t *tf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 4u) : NULL;
    int32_t *nf = nfull ? (int32_t *)malloc((size_t)nfull * cblk * 27u * 4u) : NULL;
    if (nfull > 0u && (!tf || !nf)) { free(tf); free(nf); return 0; }
    int32_t *tt = rem ? (int32_t *)st->cp_tgt_tail.contents : NULL;
    int32_t *nt = rem ? (int32_t *)st->cp_nbr_tail.contents : NULL;

    for (uint32_t u = 0u; u < ne; u++) {
        uint32_t cid = st->cp_ne_cid[u];
        uint32_t cz = cid / (nx * ny);
        uint32_t rxy = cid - cz * (nx * ny);
        uint32_t cy = rxy / nx, cx = rxy - cy * nx;
        int32_t *tdst = (u < nfull * cblk) ? (tf + u) : (tt + (u - nfull * cblk));
        int32_t *ndst = (u < nfull * cblk) ? (nf + (size_t)u * 27u)
                                           : (nt + (size_t)(u - nfull * cblk) * 27u);
        *tdst = (int32_t)cid;
        uint32_t k = 0u;
        for (int dz = -1; dz <= 1; dz++) {
            int zz = (int)cz + dz;
            if (pz) { if (zz < 0) zz += (int)nz; else if (zz >= (int)nz) zz -= (int)nz; }
            for (int dy = -1; dy <= 1; dy++) {
                int yy = (int)cy + dy;
                if (py) { if (yy < 0) yy += (int)ny; else if (yy >= (int)ny) yy -= (int)ny; }
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = (int)cx + dx;
                    if (px) { if (xx < 0) xx += (int)nx; else if (xx >= (int)nx) xx -= (int)nx; }
                    if (xx >= 0 && xx < (int)nx && yy >= 0 && yy < (int)ny &&
                        zz >= 0 && zz < (int)nz) {
                        ndst[k++] = (int32_t)(((uint32_t)zz * ny + (uint32_t)yy) * nx +
                                              (uint32_t)xx);
                    } else {
                        ndst[k++] = (int32_t)ncells;
                    }
                }
            }
        }
    }

    MPSGraphTensorData *td_pos = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_pos shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_vel = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_vel shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_omg = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_all_omg shape:@[ @(ncp1), @(mc), @4 ] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_mv = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_mv_buf shape:@[ @1, @1, @3 ] dataType:MPSDataTypeFloat32];

    if (nfull > 0u) {
        if (!make_cp_diag_graph(&st->cp_bun_full, cblk, ncp1, mc, &st->grid,
                                &st->pm_tab[0], st->dp.dt)) {
            free(tf); free(nf); return 0;
        }
        st->cp_args_full = (dvs_mps_args *)calloc(nfull, sizeof(dvs_mps_args));
        if (!st->cp_args_full) { free(tf); free(nf); return 0; }
        NSMutableArray<id<MTLBuffer>> *ap = [NSMutableArray arrayWithCapacity:nfull];
        NSMutableArray<id<MTLBuffer>> *ac = [NSMutableArray arrayWithCapacity:nfull];
        NSMutableArray<id<MTLBuffer>> *ag = [NSMutableArray arrayWithCapacity:nfull];
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            id<MTLBuffer> bt = dvs_alloc_shared((size_t)cblk * 4u);
            id<MTLBuffer> bn = dvs_alloc_shared((size_t)cblk * 27u * 4u);
            id<MTLBuffer> bp = dvs_alloc_shared((size_t)cblk * mc * 36u);
            id<MTLBuffer> bc = dvs_alloc_shared((size_t)cblk * mc * 4u);
            id<MTLBuffer> bg = dvs_alloc_shared(22u * 4u);
            if (!bt || !bn || !bp || !bc || !bg) { free(tf); free(nf); return 0; }
            memcpy(bt.contents, tf + (size_t)ch * cblk, (size_t)cblk * 4u);
            memcpy(bn.contents, nf + (size_t)ch * cblk * 27u, (size_t)cblk * 27u * 4u);
            [ap addObject:bp]; [ac addObject:bc]; [ag addObject:bg];
            MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:bt shape:@[ @(cblk) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:bn shape:@[ @(cblk * 27u) ] dataType:MPSDataTypeInt32];
            MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:bp shape:@[ @(cblk), @(mc), @9 ] dataType:MPSDataTypeFloat32];
            MPSGraphTensorData *td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:bc shape:@[ @(cblk), @(mc) ] dataType:MPSDataTypeUInt32];
            MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc] initWithMTLBuffer:bg shape:@[ @22 ] dataType:MPSDataTypeFloat32];
            if (!dvs_args_bind(&st->cp_args_full[ch], &st->cp_bun_full,
                               @[ td_pos, td_vel, td_omg, td_mv, td_t, td_n ],
                               @[ td_p, td_c, td_g ])) {
                free(tf); free(nf); return 0;
            }
        }
        st->cp_ch_pstr = ap; st->cp_ch_pcrd = ac; st->cp_ch_gsum = ag;
    }
    free(tf); free(nf);

    if (rem > 0u) {
        if (!make_cp_diag_graph(&st->cp_bun_tail, rem, ncp1, mc, &st->grid,
                                &st->pm_tab[0], st->dp.dt)) return 0;
        MPSGraphTensorData *td_t = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_tgt_tail shape:@[ @(rem) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_n = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_nbr_tail shape:@[ @(rem * 27u) ] dataType:MPSDataTypeInt32];
        MPSGraphTensorData *td_p = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_pstr_tail shape:@[ @(rem), @(mc), @9 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_c = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_pcrd_tail shape:@[ @(rem), @(mc) ] dataType:MPSDataTypeUInt32];
        MPSGraphTensorData *td_g = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->cp_gsum_tail shape:@[ @22 ] dataType:MPSDataTypeFloat32];
        if (!dvs_args_bind(&st->cp_args_tail, &st->cp_bun_tail,
                           @[ td_pos, td_vel, td_omg, td_mv, td_t, td_n ],
                           @[ td_p, td_c, td_g ])) return 0;
    }
    return 1;
}

static bm_status run_cp_mpsg_diag(dem_vs_state *st, dvs_cand c)
{
    @autoreleasepool {
        const uint32_t n = st->n, mc = st->cp_mc, ne = st->cp_ne;
        const uint32_t cblk = st->cp_cblk, nfull = st->cp_nfull, rem = st->cp_rem;
        const float *pos = st->b_pos_in, *vel = st->b_vel_in, *omg = st->b_omg_in;
        const uint32_t *co = st->b_co_in, *cp = st->b_cp_in, *ne_cid = st->cp_ne_cid;
        float *ap = (float *)st->cp_all_pos.contents;
        float *av = (float *)st->cp_all_vel.contents;
        float *aw = (float *)st->cp_all_omg.contents;
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // Compute global mass & mean velocity
        double th_m[DVS_CPU_THREADS], th_mv[DVS_CPU_THREADS][3];
        double *th_m_p = th_m;
        double (*th_mv_p)[3] = th_mv;
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)n * tid) / DVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)n * (tid + 1u)) / DVS_CPU_THREADS);
            double lm = 0.0, l0 = 0.0, l1 = 0.0, l2 = 0.0;
            for (uint32_t i = lo; i < hi; i++) {
                double m = vel[4u * i + 3u];
                lm += m; l0 += m * vel[4u * i + 0u];
                l1 += m * vel[4u * i + 1u]; l2 += m * vel[4u * i + 2u];
            }
            th_m_p[tid] = lm; th_mv_p[tid][0] = l0; th_mv_p[tid][1] = l1; th_mv_p[tid][2] = l2;
        });
        double tm = 0.0, mv[3] = {0, 0, 0};
        for (uint32_t t = 0u; t < DVS_CPU_THREADS; t++) {
            tm += th_m[t]; mv[0] += th_mv[t][0]; mv[1] += th_mv[t][1]; mv[2] += th_mv[t][2];
        }
        double mean_v[3] = {tm > 0.0 ? mv[0] / tm : 0.0, tm > 0.0 ? mv[1] / tm : 0.0,
                            tm > 0.0 ? mv[2] / tm : 0.0};
        float *mvb = (float *)st->cp_mv_buf.contents;
        mvb[0] = (float)mean_v[0]; mvb[1] = (float)mean_v[1]; mvb[2] = (float)mean_v[2];

        // Zero sentinel cell at index ncells and pack non-empty cells in parallel
        memset(ap + (size_t)st->ncells * mc * 4u, 0, (size_t)mc * 16u);
        memset(av + (size_t)st->ncells * mc * 4u, 0, (size_t)mc * 16u);
        memset(aw + (size_t)st->ncells * mc * 4u, 0, (size_t)mc * 16u);
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ne * tid) / DVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)ne * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t u = lo; u < hi; u++) {
                uint32_t cid = ne_cid[u], beg = co[cid], end = co[cid + 1u];
                uint32_t cnt = end - beg;
                float *dp = ap + (size_t)cid * mc * 4u;
                float *dv = av + (size_t)cid * mc * 4u;
                float *dw = aw + (size_t)cid * mc * 4u;
                for (uint32_t s = 0u; s < cnt; s++) {
                    uint32_t p = cp[beg + s];
                    memcpy(&dp[4u * s], &pos[4u * p], 16u);
                    memcpy(&dv[4u * s], &vel[4u * p], 16u);
                    memcpy(&dw[4u * s], &omg[4u * p], 16u);
                }
                if (cnt < mc) {
                    size_t rem_b = (size_t)(mc - cnt) * 16u;
                    memset(&dp[4u * cnt], 0, rem_b);
                    memset(&dv[4u * cnt], 0, rem_b);
                    memset(&dw[4u * cnt], 0, rem_b);
                }
            }
        });

        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_dvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            dvs_encode_bundle(mcb, &st->cp_bun_full, &st->cp_args_full[ch], c);
        }
        if (rem > 0u) {
            dvs_encode_bundle(mcb, &st->cp_bun_tail, &st->cp_args_tail, c);
        }
        bm_status ws = dvs_wait_mps_cb(mcb);
        if (ws != BM_OK) return ws;

        // Unpack per-particle outputs & sum chunk global reductions
        float *pstr_o = st->b_pstr_out;
        uint32_t *pcrd_o = st->b_pcrd_out;
        double gsum[22] = {0};
        for (uint32_t ch = 0u; ch < nfull; ch++) {
            const float *gs = (const float *)st->cp_ch_gsum[ch].contents;
            for (int q = 0; q < 22; q++) gsum[q] += (double)gs[q];
        }
        if (rem > 0u) {
            const float *gs = (const float *)st->cp_gsum_tail.contents;
            for (int q = 0; q < 22; q++) gsum[q] += (double)gs[q];
        }
        NSArray<id<MTLBuffer>> *ch_p = st->cp_ch_pstr;
        NSArray<id<MTLBuffer>> *ch_c = st->cp_ch_pcrd;
        id<MTLBuffer> tp_tail = st->cp_pstr_tail, tc_tail = st->cp_pcrd_tail;
        dispatch_apply(DVS_CPU_THREADS, dq, ^(size_t tid) {
            const uint32_t lo = (uint32_t)(((uint64_t)ne * tid) / DVS_CPU_THREADS);
            const uint32_t hi = (uint32_t)(((uint64_t)ne * (tid + 1u)) / DVS_CPU_THREADS);
            for (uint32_t u = lo; u < hi; u++) {
                uint32_t cid = ne_cid[u], beg = co[cid], end = co[cid + 1u];
                const float *sp_src;
                const uint32_t *sc_src;
                if (u < nfull * cblk) {
                    uint32_t ch = u / cblk, loc = u - ch * cblk;
                    sp_src = (const float *)ch_p[ch].contents + (size_t)loc * mc * 9u;
                    sc_src = (const uint32_t *)ch_c[ch].contents + (size_t)loc * mc;
                } else {
                    uint32_t loc = u - nfull * cblk;
                    sp_src = (const float *)tp_tail.contents + (size_t)loc * mc * 9u;
                    sc_src = (const uint32_t *)tc_tail.contents + (size_t)loc * mc;
                }
                for (uint32_t s = 0u; s < end - beg; s++) {
                    uint32_t p = cp[beg + s];
                    memcpy(&pstr_o[(size_t)p * 9u], &sp_src[s * 9u], 36u);
                    pcrd_o[p] = sc_src[s];
                }
            }
        });

        const double vol = st->dp.volume > 0.0f
                               ? (double)st->dp.volume
                               : ((double)st->grid.nx * st->grid.ny * st->grid.nz *
                                  (double)st->grid.cell_size * st->grid.cell_size *
                                  st->grid.cell_size);
        bm_dem_diagnostics_out *o = &st->b_diag_out;
        memset(o, 0, sizeof *o);
        uint64_t cc = (uint64_t)(gsum[18] + 0.5);
        uint64_t nc_tot = cc / 2ull;
        o->contact_count = nc_tot;
        for (int q = 0; q < 9; q++) {
            o->stress[q] = gsum[q] / vol;
            o->fabric[q] = nc_tot > 0ull ? (gsum[9 + q] / (double)nc_tot) : 0.0;
        }
        o->pressure = (o->stress[0] + o->stress[4] + o->stress[8]) / 3.0;
        o->coordination_number = (double)cc / (double)n;
        o->packing_fraction = gsum[19] / vol;
        o->kinetic_energy = gsum[20];
        o->granular_temp = tm > 0.0 ? (gsum[21] / (3.0 * tm)) : 0.0;
        o->total_mass = tm;
        o->mean_vel[0] = mean_v[0]; o->mean_vel[1] = mean_v[1]; o->mean_vel[2] = mean_v[2];
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Dispatch Helpers (info == NULL inside EVERY timed call!)
// ---------------------------------------------------------------------------

static bm_status run_ours_once(dem_vs_state *st)
{
    bm_dem_buf none = {NULL, 0u};
    switch (st->kind) {
    case DVS_GPU_BROADPHASE:
        return bm_gpu_dem_broadphase_f32(
            st->eng, dvs_buf(st->o_pos_in), dvs_buf(st->o_co_out),
            dvs_buf(st->o_cp_out), dvs_buf(st->o_pairs_out),
            dvs_buf(st->o_pcount_out), &st->bp, NULL);
    case DVS_HETERO_FORCES:
        return bm_gpu_dem_forces_f32(
            st->eng, dvs_buf(st->o_pos_in), dvs_buf(st->o_vel_in),
            dvs_buf(st->o_omg_in), dvs_buf(st->o_mat_in),
            dvs_buf(st->o_co_in), dvs_buf(st->o_cp_in),
            dvs_buf(st->o_hist_in), dvs_buf(st->o_frc_out),
            dvs_buf(st->o_trq_out), dvs_buf(st->o_hist_out), &st->fp, NULL);
    case DVS_GPU_STEP:
    case DVS_HETERO_STEP_BATCH:
        return bm_gpu_dem_step_f32(
            st->eng, dvs_buf(st->o_pos_in), dvs_buf(st->o_vel_in),
            dvs_buf(st->o_omg_in), dvs_buf(st->o_mat_in),
            dvs_buf(st->o_hist_in), dvs_buf(st->o_pos_out),
            dvs_buf(st->o_vel_out), dvs_buf(st->o_omg_out), none, &st->sp,
            NULL);
    case DVS_HETERO_CLUMP_STEP:
        return bm_gpu_dem_clump_step_f32(
            st->eng, dvs_buf(st->o_pos_in), dvs_buf(st->o_quat_in),
            dvs_buf(st->o_vel_in), dvs_buf(st->o_omg_in),
            dvs_buf(st->o_inert_in), dvs_buf(st->o_ls_in), none, none,
            dvs_buf(st->o_pos_out), dvs_buf(st->o_quat_out),
            dvs_buf(st->o_vel_out), dvs_buf(st->o_omg_out), none, &st->clp,
            NULL);
    case DVS_HETERO_DIAGNOSTICS:
        return bm_gpu_dem_diagnostics_f32(
            st->eng, dvs_buf(st->o_pos_in), dvs_buf(st->o_vel_in),
            dvs_buf(st->o_omg_in), none, dvs_buf(st->o_co_in),
            dvs_buf(st->o_cp_in), none, dvs_buf(st->o_pstr_out),
            dvs_buf(st->o_pcrd_out), dvs_buf(st->o_diag_buf), &st->o_diag_out,
            &st->dp, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(dem_vs_state *st, dvs_cand c)
{
    switch (st->kind) {
    case DVS_GPU_BROADPHASE:
        return base_broadphase_cpu(st, c == DC_GCD_1T ? 1u : DVS_CPU_THREADS);
    case DVS_HETERO_FORCES:
        base_forces_eval(st->b_pos_in, st->b_vel_in, st->b_omg_in, st->b_mat_in,
                         st->b_co_in, st->b_cp_in, st->b_hist_in, st->b_frc_out,
                         st->b_trq_out, st->b_hist_out, st->n, &st->grid,
                         st->pm_tab, st->fp.n_materials, st->walls, st->n_walls,
                         st->fp.dt, st->fp.gx, st->fp.gy, st->fp.gz,
                         st->hist_slots, c == DC_GCD_1T ? 1u : DVS_CPU_THREADS);
        return BM_OK;
    case DVS_GPU_STEP:
    case DVS_HETERO_STEP_BATCH:
        return base_step_cpu(st);
    case DVS_HETERO_CLUMP_STEP:
        return base_clump_step_cpu(st);
    case DVS_HETERO_DIAGNOSTICS:
        if (dvs_is_mpsg(c)) return run_cp_mpsg_diag(st, c);
        return base_diagnostics_cpu(st, c == DC_VDSP_10C);
    }
    return BM_ERR_ARG;
}

static bm_status dvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    dem_vs_state *st = (dem_vs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t k = 0u; k < calls; k++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Entry Point: vs_dem_prepare
// ---------------------------------------------------------------------------

bm_status vs_dem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        dvs_kind kind;
        int want_dims = 1;
        if (strcmp(request->name, "gpu.dem.broadphase.f32") == 0) {
            kind = DVS_GPU_BROADPHASE; want_dims = 1;
        } else if (strcmp(request->name, "dem.hetero.forces.f32") == 0) {
            kind = DVS_HETERO_FORCES; want_dims = 1;
        } else if (strcmp(request->name, "gpu.dem.step.f32") == 0) {
            kind = DVS_GPU_STEP; want_dims = 2;
        } else if (strcmp(request->name, "dem.hetero.step_batch.f32") == 0) {
            kind = DVS_HETERO_STEP_BATCH; want_dims = 3;
        } else if (strcmp(request->name, "dem.hetero.clump_step.f32") == 0) {
            kind = DVS_HETERO_CLUMP_STEP; want_dims = 3;
        } else if (strcmp(request->name, "dem.hetero.diagnostics.f32") == 0) {
            kind = DVS_HETERO_DIAGNOSTICS; want_dims = 1;
        } else {
            snprintf(message, message_size, "unknown dem case %s", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "%s dim[%d] out of range",
                         request->name, i);
                return BM_ERR_RANGE;
            }
        }

        bm_status ms = dvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        uint32_t N = (uint32_t)request->dims[0];
        uint32_t B = 1u, K = 1u, SC = 1u;
        if (kind == DVS_GPU_STEP) {
            K = (uint32_t)request->dims[1];
        } else if (kind == DVS_HETERO_STEP_BATCH) {
            B = (uint32_t)request->dims[1];
            K = (uint32_t)request->dims[2];
        } else if (kind == DVS_HETERO_CLUMP_STEP) {
            SC = (uint32_t)request->dims[1];
            K = (uint32_t)request->dims[2];
            if (SC > BM_DEM_MAX_CLUMP_SPHERES) {
                snprintf(message, message_size, "spheres_per_clump > %u",
                         BM_DEM_MAX_CLUMP_SPHERES);
                return BM_ERR_RANGE;
            }
        }
        if ((kind == DVS_GPU_STEP || kind == DVS_HETERO_STEP_BATCH ||
             kind == DVS_HETERO_CLUMP_STEP) &&
            K > BM_DEM_MAX_SUBSTEPS) {
            snprintf(message, message_size, "substeps > %u", BM_DEM_MAX_SUBSTEPS);
            return BM_ERR_RANGE;
        }
        if ((uint64_t)N * (uint64_t)B * (uint64_t)SC > (16ull << 20)) {
            snprintf(message, message_size, "problem exceeds 6 GiB RAM cap");
            return BM_ERR_MEMORY;
        }

        const uint64_t total_items = (uint64_t)N * (uint64_t)B;
        const uint32_t hs =
            (kind == DVS_HETERO_FORCES || kind == DVS_GPU_STEP ||
             kind == DVS_HETERO_STEP_BATCH)
                ? 8u
                : (kind == DVS_HETERO_CLUMP_STEP ? 4u : 0u);
        uint64_t est_bytes = total_items * 160ull +
                             total_items * (uint64_t)SC * (uint64_t)hs * 48ull;
        if (kind == DVS_GPU_BROADPHASE) est_bytes += (uint64_t)N * 16ull * 24ull;
        if (kind == DVS_HETERO_DIAGNOSTICS) est_bytes += (uint64_t)N * 280ull;
        if (est_bytes > DVS_MAX_RAM_BYTES) {
            snprintf(message, message_size, "estimated RAM exceeds 6 GiB cap");
            return BM_ERR_MEMORY;
        }

        dem_vs_state *st = (dem_vs_state *)calloc(1u, sizeof *st);
        if (!st) return BM_ERR_MEMORY;
        st->kind = kind;
        st->n = N; st->batch = B; st->n_substeps = K; st->sc = SC;
        st->hist_slots = hs;

        bm_dem_mode eng_mode =
            (kind == DVS_GPU_BROADPHASE || kind == DVS_GPU_STEP)
                ? BM_DEM_GPU
                : BM_DEM_HETERO;
        ms = bm_gpu_dem_create((__bridge void *)g_dvs_dev,
                               (__bridge void *)g_dvs_q, eng_mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) { dvs_release(st); return ms; }

        // Allocate inputs & populate realistic polydisperse granular problems
        const uint32_t n_mats =
            (kind == DVS_HETERO_FORCES || kind == DVS_GPU_STEP ||
             kind == DVS_HETERO_STEP_BATCH)
                ? 2u
                : 1u;
        bm_dem_material mats[2];
        mats[0] = bm_dem_material_default(5e6f, 0.25f, 0.7f, 0.45f, 0.12f);
        mats[1] = bm_dem_material_default(8e6f, 0.30f, 0.8f, 0.35f, 0.08f);
        mats[0].rolling_model = BM_DEM_ROLL_CDT;
        mats[1].rolling_model = BM_DEM_ROLL_CDT;
        dvs_pair_mat_d pm_d[BM_DEM_MAX_MATERIALS * BM_DEM_MAX_MATERIALS];
        dvs_build_pair_mat_d(mats, n_mats, pm_d);
        for (uint32_t q = 0u; q < n_mats * n_mats; q++) {
            st->pm_tab[q] = (dvs_pair_mat_f){
                (float)pm_d[q].e_star, (float)pm_d[q].g_star,
                (float)pm_d[q].damp_coeff, (float)pm_d[q].mu_s,
                (float)pm_d[q].mu_r, (float)pm_d[q].coh,
                pm_d[q].rolling_model, pm_d[q].cohesion_model};
        }

        const size_t ti_f4 = (size_t)total_items * 16u;
        st->b_pos_in = (float *)malloc(ti_f4);
        st->o_pos_in = dvs_alloc_shared(ti_f4);
        if (!st->b_pos_in || !st->o_pos_in) { dvs_release(st); return BM_ERR_MEMORY; }

        if (kind == DVS_HETERO_CLUMP_STEP) {
            const size_t ls_b = (size_t)N * SC * 16u;
            st->b_quat_in = (float *)malloc(ti_f4);
            st->b_vel_in = (float *)malloc(ti_f4);
            st->b_omg_in = (float *)malloc(ti_f4);
            st->b_inert_in = (float *)malloc(ti_f4);
            st->b_ls_in = (float *)malloc(ls_b);
            st->o_quat_in = dvs_alloc_shared(ti_f4);
            st->o_vel_in = dvs_alloc_shared(ti_f4);
            st->o_omg_in = dvs_alloc_shared(ti_f4);
            st->o_inert_in = dvs_alloc_shared(ti_f4);
            st->o_ls_in = dvs_alloc_shared(ls_b);
            if (!st->b_quat_in || !st->b_vel_in || !st->b_omg_in ||
                !st->b_inert_in || !st->b_ls_in || !st->o_quat_in ||
                !st->o_vel_in || !st->o_omg_in || !st->o_inert_in ||
                !st->o_ls_in) {
                dvs_release(st); return BM_ERR_MEMORY;
            }
            dvs_make_clump_bed(N, SC, 0x159C1001ull, &st->grid, st->b_pos_in,
                               st->b_quat_in, st->b_vel_in, st->b_omg_in,
                               st->b_inert_in, st->b_ls_in);
            memcpy(st->o_pos_in.contents, st->b_pos_in, ti_f4);
            memcpy(st->o_quat_in.contents, st->b_quat_in, ti_f4);
            memcpy(st->o_vel_in.contents, st->b_vel_in, ti_f4);
            memcpy(st->o_omg_in.contents, st->b_omg_in, ti_f4);
            memcpy(st->o_inert_in.contents, st->b_inert_in, ti_f4);
            memcpy(st->o_ls_in.contents, st->b_ls_in, ls_b);
        } else {
            uint32_t per =
                (kind == DVS_GPU_BROADPHASE || kind == DVS_HETERO_DIAGNOSTICS)
                    ? BM_DEM_PERIODIC_ALL
                    : (BM_DEM_PERIODIC_X | BM_DEM_PERIODIC_Y);
            st->b_vel_in = (float *)malloc(ti_f4);
            st->b_omg_in = (float *)malloc(ti_f4);
            if (!st->b_vel_in || !st->b_omg_in) { dvs_release(st); return BM_ERR_MEMORY; }
            if (n_mats > 1u) {
                st->b_mat_in = (uint32_t *)malloc((size_t)total_items * 4u);
                st->o_mat_in = dvs_alloc_shared((size_t)total_items * 4u);
                if (!st->b_mat_in || !st->o_mat_in) { dvs_release(st); return BM_ERR_MEMORY; }
            }
            dvs_make_sphere_bed(N, B, per, 0.015f, 0.032f, 0x159B0001ull + (uint64_t)kind,
                                &st->grid, st->b_pos_in, st->b_vel_in,
                                st->b_omg_in, st->b_mat_in, n_mats);
            memcpy(st->o_pos_in.contents, st->b_pos_in, ti_f4);
            if (kind != DVS_GPU_BROADPHASE) {
                st->o_vel_in = dvs_alloc_shared(ti_f4);
                st->o_omg_in = dvs_alloc_shared(ti_f4);
                if (!st->o_vel_in || !st->o_omg_in) { dvs_release(st); return BM_ERR_MEMORY; }
                memcpy(st->o_vel_in.contents, st->b_vel_in, ti_f4);
                memcpy(st->o_omg_in.contents, st->b_omg_in, ti_f4);
            }
            if (st->b_mat_in) {
                memcpy(st->o_mat_in.contents, st->b_mat_in, (size_t)total_items * 4u);
            }
        }

        st->ncells = st->grid.nx * st->grid.ny * st->grid.nz;
        if (st->ncells > BM_DEM_MAX_CELLS) {
            dvs_release(st);
            snprintf(message, message_size, "grid exceeds max cells");
            return BM_ERR_RANGE;
        }

        // Walls for forces / step / step_batch / clump_step (floor + drum/hopper)
        const float box_l = (float)st->grid.nx * st->grid.cell_size;
        if (kind == DVS_HETERO_FORCES || kind == DVS_GPU_STEP ||
            kind == DVS_HETERO_STEP_BATCH) {
            st->walls[0] = bm_dem_wall_plane(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                             0.0f, 0.0f, 0.0f, 0u);
            st->walls[1] = bm_dem_wall_cylinder(
                0.5f * box_l, 0.5f * box_l, 0.5f * box_l, 0.0f, 1.0f, 0.0f,
                0.52f * box_l, 0.0f, 0.25f, 0u);
            st->n_walls = 2u;
        } else if (kind == DVS_HETERO_CLUMP_STEP) {
            st->walls[0] = bm_dem_wall_plane(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                             0.0f, 0.0f, 0.0f, 0u);
            st->n_walls = 1u;
        }

        // Allocate per-case outputs, pre-built cell inputs, & zero-malloc scratch
        const uint32_t ns_tot = (kind == DVS_HETERO_CLUMP_STEP) ? (N * SC) : N;
        const size_t co_b = (size_t)(st->ncells + 1u) * 4u;
        const size_t cp_b = (size_t)ns_tot * 4u;

        // Histogram scratch for fast parallel cell build (use if <= 64 MiB)
        if ((uint64_t)DVS_CPU_THREADS * st->ncells * 4ull <= (64ull << 20)) {
            st->sc_th_hist = (uint32_t *)malloc((size_t)DVS_CPU_THREADS * st->ncells * 4u);
        }

        // Independent reference storage (freed at end of prepare)
        uint32_t *ref_co = NULL, *ref_cp = NULL, *ref_pairs = NULL;
        uint32_t ref_pc = 0u;
        double *ref0 = NULL, *ref1 = NULL, *ref2 = NULL, *ref3 = NULL;
        bm_dem_contact_slot *ref_hist = NULL;
        uint32_t *ref_pcrd = NULL;
        bm_dem_diagnostics_out ref_diag;
        memset(&ref_diag, 0, sizeof ref_diag);

        if (kind == DVS_GPU_BROADPHASE) {
            st->max_pairs = N * 12u;
            if ((uint64_t)st->max_pairs * 8ull > (uint64_t)UINT32_MAX - 64ull) {
                st->max_pairs = (uint32_t)((UINT32_MAX - 64u) / 8u);
            }
            st->bp = (bm_dem_broadphase_params){N, st->grid, 0.002f, st->max_pairs, 0u, 0u};
            const size_t pr_b = (size_t)st->max_pairs * 8u;
            st->o_co_out = dvs_alloc_shared(co_b);
            st->o_cp_out = dvs_alloc_shared(cp_b);
            st->o_pairs_out = dvs_alloc_shared(pr_b);
            st->o_pcount_out = dvs_alloc_shared(64u);
            st->b_co_out = (uint32_t *)malloc(co_b);
            st->b_cp_out = (uint32_t *)malloc(cp_b);
            st->b_pairs_out = (uint32_t *)malloc(pr_b);
            st->sc_pcid = (uint32_t *)malloc(cp_b);
            st->sc_ccur = (uint32_t *)malloc((size_t)st->ncells * 4u);
            st->sc_deg = (uint32_t *)malloc((size_t)(N + 1u) * 4u);
            st->sc_tmp_js_cap = 256u;
            st->sc_tmp_js = (uint32_t *)malloc((size_t)DVS_CPU_THREADS * st->sc_tmp_js_cap * 4u);
            ref_co = (uint32_t *)malloc(co_b);
            ref_cp = (uint32_t *)malloc(cp_b);
            ref_pairs = (uint32_t *)malloc(pr_b);
            if (!st->o_co_out || !st->o_cp_out || !st->o_pairs_out ||
                !st->o_pcount_out || !st->b_co_out || !st->b_cp_out ||
                !st->b_pairs_out || !st->sc_pcid || !st->sc_ccur ||
                !st->sc_deg || !st->sc_tmp_js || !ref_co || !ref_cp || !ref_pairs) {
                free(ref_co); free(ref_cp); free(ref_pairs);
                dvs_release(st); return BM_ERR_MEMORY;
            }
            ref_broadphase(st->b_pos_in, &st->bp, ref_co, ref_cp, ref_pairs, &ref_pc);
        } else if (kind == DVS_HETERO_FORCES) {
            const size_t h_b = (size_t)N * hs * 16u;
            st->b_co_in = (uint32_t *)malloc(co_b);
            st->b_cp_in = (uint32_t *)malloc(cp_b);
            st->o_co_in = dvs_alloc_shared(co_b);
            st->o_cp_in = dvs_alloc_shared(cp_b);
            st->b_hist_in = (bm_dem_contact_slot *)malloc(h_b);
            st->o_hist_in = dvs_alloc_shared(h_b);
            st->o_frc_out = dvs_alloc_shared(ti_f4);
            st->o_trq_out = dvs_alloc_shared(ti_f4);
            st->o_hist_out = dvs_alloc_shared(h_b);
            st->b_frc_out = (float *)malloc(ti_f4);
            st->b_trq_out = (float *)malloc(ti_f4);
            st->b_hist_out = (bm_dem_contact_slot *)malloc(h_b);
            ref0 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref1 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref_hist = (bm_dem_contact_slot *)malloc(h_b);
            if (!st->b_co_in || !st->b_cp_in || !st->o_co_in || !st->o_cp_in ||
                !st->b_hist_in || !st->o_hist_in || !st->o_frc_out ||
                !st->o_trq_out || !st->o_hist_out || !st->b_frc_out ||
                !st->b_trq_out || !st->b_hist_out || !ref0 || !ref1 || !ref_hist) {
                free(ref0); free(ref1); free(ref_hist);
                dvs_release(st); return BM_ERR_MEMORY;
            }
            ref_build_cells(st->b_pos_in, N, &st->grid, st->b_co_in, st->b_cp_in);
            memcpy(st->o_co_in.contents, st->b_co_in, co_b);
            memcpy(st->o_cp_in.contents, st->b_cp_in, cp_b);
            memset(st->b_hist_in, 0xFF, h_b);
            st->fp.n = N; st->fp.grid = st->grid;
            memcpy(st->fp.materials, mats, sizeof mats);
            st->fp.n_materials = n_mats;
            st->fp.walls = st->walls; st->fp.n_walls = st->n_walls;
            st->fp.dt = 1e-5f; st->fp.gz = -9.81f; st->fp.hist_slots = hs;
            // Warm history once so persistent shear displacement is genuinely non-zero
            ref_forces_f64(st->b_pos_in, st->b_vel_in, st->b_omg_in, st->b_mat_in,
                           st->b_co_in, st->b_cp_in, NULL, &st->fp, ref0, ref1,
                           st->b_hist_in);
            memcpy(st->o_hist_in.contents, st->b_hist_in, h_b);
            ref_forces_f64(st->b_pos_in, st->b_vel_in, st->b_omg_in, st->b_mat_in,
                           st->b_co_in, st->b_cp_in, st->b_hist_in, &st->fp,
                           ref0, ref1, ref_hist);
        } else if (kind == DVS_GPU_STEP || kind == DVS_HETERO_STEP_BATCH) {
            const size_t h_tot = (size_t)total_items * hs * 16u;
            const size_t h_one = (size_t)N * hs * 16u;
            st->b_hist_in = (bm_dem_contact_slot *)malloc(h_tot);
            st->o_hist_in = dvs_alloc_shared(h_tot);
            st->o_pos_out = dvs_alloc_shared(ti_f4);
            st->o_vel_out = dvs_alloc_shared(ti_f4);
            st->o_omg_out = dvs_alloc_shared(ti_f4);
            st->b_pos_out = (float *)malloc(ti_f4);
            st->b_vel_out = (float *)malloc(ti_f4);
            st->b_omg_out = (float *)malloc(ti_f4);
            st->sc_pcid = (uint32_t *)malloc(cp_b);
            st->sc_ccur = (uint32_t *)malloc((size_t)st->ncells * 4u);
            st->sc_co = (uint32_t *)malloc(co_b);
            st->sc_cp = (uint32_t *)malloc(cp_b);
            st->sc_frc = (float *)malloc((size_t)N * 16u);
            st->sc_trq = (float *)malloc((size_t)N * 16u);
            st->sc_ha = (bm_dem_contact_slot *)malloc(h_one);
            st->sc_hb = (bm_dem_contact_slot *)malloc(h_one);
            ref0 = (double *)malloc((size_t)total_items * 4u * sizeof(double));
            ref1 = (double *)malloc((size_t)total_items * 4u * sizeof(double));
            ref2 = (double *)malloc((size_t)total_items * 4u * sizeof(double));
            if (!st->b_hist_in || !st->o_hist_in || !st->o_pos_out ||
                !st->o_vel_out || !st->o_omg_out || !st->b_pos_out ||
                !st->b_vel_out || !st->b_omg_out || !st->sc_pcid ||
                !st->sc_ccur || !st->sc_co || !st->sc_cp || !st->sc_frc ||
                !st->sc_trq || !st->sc_ha || !st->sc_hb || !ref0 || !ref1 || !ref2) {
                free(ref0); free(ref1); free(ref2);
                dvs_release(st); return BM_ERR_MEMORY;
            }
            memset(st->b_hist_in, 0xFF, h_tot);
            memcpy(st->o_hist_in.contents, st->b_hist_in, h_tot);
            st->sp.n = N; st->sp.batch = B; st->sp.n_substeps = K;
            st->sp.grid = st->grid;
            memcpy(st->sp.materials, mats, sizeof mats);
            st->sp.n_materials = n_mats;
            st->sp.walls = st->walls; st->sp.n_walls = st->n_walls;
            st->sp.dt = 1e-5f; st->sp.gz = -9.81f; st->sp.hist_slots = hs;
            ref_step_f64(st->b_pos_in, st->b_vel_in, st->b_omg_in, st->b_mat_in,
                         st->b_hist_in, &st->sp, ref0, ref1, ref2);
        } else if (kind == DVS_HETERO_CLUMP_STEP) {
            const size_t ns_f4 = (size_t)ns_tot * 16u;
            const size_t h_one = (size_t)ns_tot * hs * 16u;
            st->o_pos_out = dvs_alloc_shared(ti_f4);
            st->o_quat_out = dvs_alloc_shared(ti_f4);
            st->o_vel_out = dvs_alloc_shared(ti_f4);
            st->o_omg_out = dvs_alloc_shared(ti_f4);
            st->b_pos_out = (float *)malloc(ti_f4);
            st->b_quat_out = (float *)malloc(ti_f4);
            st->b_vel_out = (float *)malloc(ti_f4);
            st->b_omg_out = (float *)malloc(ti_f4);
            st->sc_sp = (float *)malloc(ns_f4);
            st->sc_sv = (float *)malloc(ns_f4);
            st->sc_sw = (float *)malloc(ns_f4);
            st->sc_pcid = (uint32_t *)malloc(cp_b);
            st->sc_ccur = (uint32_t *)malloc((size_t)st->ncells * 4u);
            st->sc_co = (uint32_t *)malloc(co_b);
            st->sc_cp = (uint32_t *)malloc(cp_b);
            st->sc_ha = (bm_dem_contact_slot *)malloc(h_one);
            st->sc_hb = (bm_dem_contact_slot *)malloc(h_one);
            ref0 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref1 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref2 = (double *)malloc((size_t)N * 4u * sizeof(double));
            ref3 = (double *)malloc((size_t)N * 4u * sizeof(double));
            if (!st->o_pos_out || !st->o_quat_out || !st->o_vel_out ||
                !st->o_omg_out || !st->b_pos_out || !st->b_quat_out ||
                !st->b_vel_out || !st->b_omg_out || !st->sc_sp || !st->sc_sv ||
                !st->sc_sw || !st->sc_pcid || !st->sc_ccur || !st->sc_co ||
                !st->sc_cp || !st->sc_ha || !st->sc_hb || !ref0 || !ref1 ||
                !ref2 || !ref3) {
                free(ref0); free(ref1); free(ref2); free(ref3);
                dvs_release(st); return BM_ERR_MEMORY;
            }
            st->clp.n_clumps = N; st->clp.spheres_per_clump = SC;
            st->clp.batch = 1u; st->clp.n_substeps = K;
            st->clp.grid = st->grid;
            st->clp.materials[0] = mats[0]; st->clp.n_materials = 1u;
            st->clp.walls = st->walls; st->clp.n_walls = st->n_walls;
            st->clp.dt = 1e-5f; st->clp.gz = -9.81f; st->clp.hist_slots = hs;
            ref_clump_step_f64(st->b_pos_in, st->b_quat_in, st->b_vel_in,
                               st->b_omg_in, st->b_inert_in, st->b_ls_in,
                               &st->clp, ref0, ref1, ref2, ref3);
        } else {
            // DVS_HETERO_DIAGNOSTICS
            const size_t ps_b = (size_t)N * 36u;
            st->b_co_in = (uint32_t *)malloc(co_b);
            st->b_cp_in = (uint32_t *)malloc(cp_b);
            st->o_co_in = dvs_alloc_shared(co_b);
            st->o_cp_in = dvs_alloc_shared(cp_b);
            st->o_pstr_out = dvs_alloc_shared(ps_b);
            st->o_pcrd_out = dvs_alloc_shared(cp_b);
            st->o_diag_buf = dvs_alloc_shared(128u);
            st->b_pstr_out = (float *)malloc(ps_b);
            st->b_pcrd_out = (uint32_t *)malloc(cp_b);
            st->sc_vd_m = (float *)malloc(cp_b);
            st->sc_vd_vx = (float *)malloc(cp_b);
            st->sc_vd_vy = (float *)malloc(cp_b);
            st->sc_vd_vz = (float *)malloc(cp_b);
            st->sc_vd_vol = (float *)malloc(cp_b);
            st->sc_vd_ke = (float *)malloc(cp_b);
            st->sc_vd_ktr = (float *)malloc(cp_b);
            st->sc_vd_vir = (float *)malloc(ps_b);
            st->sc_vd_fab = (float *)malloc(ps_b);
            ref0 = (double *)malloc((size_t)N * 9u * sizeof(double));
            ref_pcrd = (uint32_t *)malloc(cp_b);
            if (!st->b_co_in || !st->b_cp_in || !st->o_co_in || !st->o_cp_in ||
                !st->o_pstr_out || !st->o_pcrd_out || !st->o_diag_buf ||
                !st->b_pstr_out || !st->b_pcrd_out || !st->sc_vd_m ||
                !st->sc_vd_vx || !st->sc_vd_vy || !st->sc_vd_vz ||
                !st->sc_vd_vol || !st->sc_vd_ke || !st->sc_vd_ktr ||
                !st->sc_vd_vir || !st->sc_vd_fab || !ref0 || !ref_pcrd) {
                free(ref0); free(ref_pcrd);
                dvs_release(st); return BM_ERR_MEMORY;
            }
            ref_build_cells(st->b_pos_in, N, &st->grid, st->b_co_in, st->b_cp_in);
            memcpy(st->o_co_in.contents, st->b_co_in, co_b);
            memcpy(st->o_cp_in.contents, st->b_cp_in, cp_b);
            st->dp.n = N; st->dp.grid = st->grid;
            st->dp.materials[0] = mats[0]; st->dp.n_materials = 1u;
            st->dp.dt = 1e-5f;
            ref_diagnostics_f64(st->b_pos_in, st->b_vel_in, st->b_omg_in, NULL,
                                st->b_co_in, st->b_cp_in, NULL, &st->dp, ref0,
                                ref_pcrd, &ref_diag);
            st->has_mpsg = build_cp_mpsg_diag(st);
        }

        // Verification block across 100% of outputs (including --corrupt probes)
        void (^verify_side)(int, int *, char *, size_t) =
            ^(int is_ours, int *pass_out, char *chk, size_t chk_sz) {
                const int do_corrupt =
                    (is_ours && request->corrupt == VS_OURS) ||
                    (!is_ours && request->corrupt == VS_BASE);
                if (kind == DVS_GPU_BROADPHASE) {
                    uint32_t *co = is_ours ? (uint32_t *)st->o_co_out.contents : st->b_co_out;
                    uint32_t *cp = is_ours ? (uint32_t *)st->o_cp_out.contents : st->b_cp_out;
                    uint32_t *pr = is_ours ? (uint32_t *)st->o_pairs_out.contents : st->b_pairs_out;
                    uint32_t pc = is_ours ? *(uint32_t *)st->o_pcount_out.contents : st->b_pcount_out;
                    if (do_corrupt) { pc ^= 1u; pr[0] ^= 1u; }
                    dvs_check_bp_exact(co, cp, pr, pc, ref_co, ref_cp, ref_pairs,
                                       ref_pc, N, st->ncells, pass_out, chk, chk_sz);
                } else if (kind == DVS_HETERO_FORCES) {
                    float *fo = is_ours ? (float *)st->o_frc_out.contents : st->b_frc_out;
                    float *to = is_ours ? (float *)st->o_trq_out.contents : st->b_trq_out;
                    const bm_dem_contact_slot *ho =
                        is_ours ? (const bm_dem_contact_slot *)st->o_hist_out.contents
                                : st->b_hist_out;
                    if (do_corrupt) fo[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 1;
                    double r0 = 0, m0 = 0, r1 = 0, m1 = 0;
                    dvs_check_f32_strict(fo, ref0, (size_t)N * 4u, 1e-4, 5e-4, &p0, &r0, &m0);
                    dvs_check_f32_strict(to, ref1, (size_t)N * 4u, 1e-4, 5e-4, &p1, &r1, &m1);
                    if (ho && ref_hist && hs > 0u) {
                        uint64_t graze_diff = 0ull;
                        for (uint32_t i = 0u; i < N && p2; i++) {
                            const bm_dem_contact_slot *gr = &ho[(size_t)i * hs];
                            const bm_dem_contact_slot *rr = &ref_hist[(size_t)i * hs];
                            uint32_t gc = 0u, rc = 0u;
                            int seen_empty = 0;
                            for (uint32_t s = 0u; s < hs; s++) {
                                if (gr[s].partner_id == BM_DEM_HIST_EMPTY) {
                                    seen_empty = 1;
                                    continue;
                                }
                                if (seen_empty || !isfinite(gr[s].dt_x) ||
                                    !isfinite(gr[s].dt_y) || !isfinite(gr[s].dt_z)) {
                                    p2 = 0; break;
                                }
                                for (uint32_t q = 0u; q < gc; q++) {
                                    if (gr[q].partner_id == gr[s].partner_id) {
                                        p2 = 0; break;
                                    }
                                }
                                if (!p2) break;
                                gc++;
                            }
                            if (!p2) break;
                            while (rc < hs && rr[rc].partner_id != BM_DEM_HIST_EMPTY) rc++;
                            const int row_full = (gc == hs || rc == hs);
                            for (uint32_t s = 0u; s < gc && p2; s++) {
                                uint32_t t = 0u;
                                while (t < rc && rr[t].partner_id != gr[s].partner_id) t++;
                                if (t < rc) {
                                    double ex = fabs((double)gr[s].dt_x - (double)rr[t].dt_x);
                                    double ey = fabs((double)gr[s].dt_y - (double)rr[t].dt_y);
                                    double ez = fabs((double)gr[s].dt_z - (double)rr[t].dt_z);
                                    if (ex > 5e-4 || ey > 5e-4 || ez > 5e-4) p2 = 0;
                                } else if (!row_full) {
                                    double dm = fabs((double)gr[s].dt_x) +
                                                fabs((double)gr[s].dt_y) +
                                                fabs((double)gr[s].dt_z);
                                    if (dm > 1e-5 || ++graze_diff > 16ull) p2 = 0;
                                }
                            }
                            if (!row_full) {
                                for (uint32_t t = 0u; t < rc && p2; t++) {
                                    uint32_t s = 0u;
                                    while (s < gc && gr[s].partner_id != rr[t].partner_id) s++;
                                    if (s == gc) {
                                        double dm = fabs((double)rr[t].dt_x) +
                                                    fabs((double)rr[t].dt_y) +
                                                    fabs((double)rr[t].dt_z);
                                        if (dm > 1e-5 || ++graze_diff > 16ull) p2 = 0;
                                    }
                                }
                            }
                        }
                    }
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "F rel=%.2e T rel=%.2e H=%d", r0, r1, p2);
                } else if (kind == DVS_GPU_STEP || kind == DVS_HETERO_STEP_BATCH) {
                    float *po = is_ours ? (float *)st->o_pos_out.contents : st->b_pos_out;
                    float *vo = is_ours ? (float *)st->o_vel_out.contents : st->b_vel_out;
                    float *wo = is_ours ? (float *)st->o_omg_out.contents : st->b_omg_out;
                    if (do_corrupt) po[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0;
                    double r0 = 0, m0 = 0, r1 = 0, m1 = 0, r2 = 0, m2 = 0;
                    dvs_check_f32_strict(po, ref0, (size_t)total_items * 4u, 5e-4, 2e-3, &p0, &r0, &m0);
                    dvs_check_f32_strict(vo, ref1, (size_t)total_items * 4u, 5e-4, 2e-3, &p1, &r1, &m1);
                    dvs_check_f32_strict(wo, ref2, (size_t)total_items * 4u, 5e-4, 2e-3, &p2, &r2, &m2);
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "pos=%.2e vel=%.2e omg=%.2e", r0, r1, r2);
                } else if (kind == DVS_HETERO_CLUMP_STEP) {
                    float *po = is_ours ? (float *)st->o_pos_out.contents : st->b_pos_out;
                    float *qo = is_ours ? (float *)st->o_quat_out.contents : st->b_quat_out;
                    float *vo = is_ours ? (float *)st->o_vel_out.contents : st->b_vel_out;
                    float *wo = is_ours ? (float *)st->o_omg_out.contents : st->b_omg_out;
                    if (do_corrupt) po[0] = NAN;
                    int p0 = 0, p1 = 0, p2 = 0, p3 = 0;
                    double r0 = 0, m0 = 0, r1 = 0, m1 = 0, r2 = 0, m2 = 0, r3 = 0, m3 = 0;
                    dvs_check_f32_strict(po, ref0, (size_t)N * 4u, 5e-4, 2e-3, &p0, &r0, &m0);
                    dvs_check_f32_strict(qo, ref1, (size_t)N * 4u, 5e-4, 2e-3, &p1, &r1, &m1);
                    dvs_check_f32_strict(vo, ref2, (size_t)N * 4u, 5e-4, 2e-3, &p2, &r2, &m2);
                    dvs_check_f32_strict(wo, ref3, (size_t)N * 4u, 5e-4, 2e-3, &p3, &r3, &m3);
                    *pass_out = p0 && p1 && p2 && p3;
                    snprintf(chk, chk_sz, "p=%.2e q=%.2e v=%.2e w=%.2e", r0, r1, r2, r3);
                } else {
                    float *ps = is_ours ? (float *)st->o_pstr_out.contents : st->b_pstr_out;
                    uint32_t *pc = is_ours ? (uint32_t *)st->o_pcrd_out.contents : st->b_pcrd_out;
                    bm_dem_diagnostics_out d = is_ours ? st->o_diag_out : st->b_diag_out;
                    if (do_corrupt) { ps[0] = NAN; pc[0] ^= 1u; d.stress[0] = NAN; }
                    int p0 = 0, p1 = 1, p2 = 1;
                    uint64_t crd_sum = 0ull, crd_diff_cnt = 0ull;
                    for (uint32_t i = 0u; i < N; i++) {
                        crd_sum += (uint64_t)pc[i];
                        if (pc[i] != ref_pcrd[i]) {
                            uint32_t df = pc[i] > ref_pcrd[i] ? (pc[i] - ref_pcrd[i])
                                                              : (ref_pcrd[i] - pc[i]);
                            if (df > 1u || ++crd_diff_cnt > 8ull) p2 = 0;
                        }
                    }
                    uint64_t cc_diff = d.contact_count > ref_diag.contact_count
                                           ? (d.contact_count - ref_diag.contact_count)
                                           : (ref_diag.contact_count - d.contact_count);
                    if (crd_sum != 2ull * d.contact_count || cc_diff > 4ull) p2 = 0;
                    double r0 = 0, m0 = 0;
                    dvs_check_f32_strict(ps, ref0, (size_t)N * 9u, 5e-4, 2e-3, &p0, &r0, &m0);
                    double se2 = 0.0, sr2 = 0.0, fe2 = 0.0, fr2 = 0.0;
                    for (int q = 0; q < 9; q++) {
                        if (!isfinite(d.stress[q]) || !isfinite(d.fabric[q])) p1 = 0;
                        double ds = d.stress[q] - ref_diag.stress[q];
                        double df = d.fabric[q] - ref_diag.fabric[q];
                        se2 += ds * ds; sr2 += ref_diag.stress[q] * ref_diag.stress[q];
                        fe2 += df * df; fr2 += ref_diag.fabric[q] * ref_diag.fabric[q];
                    }
                    double s_rel = sr2 > 0.0 ? sqrt(se2 / sr2) : sqrt(se2);
                    double f_rel = fr2 > 0.0 ? sqrt(fe2 / fr2) : sqrt(fe2);
                    double (^rel_s)(double, double) = ^(double g, double r) {
                        double denom = fabs(r) > 1e-12 ? fabs(r) : 1.0;
                        return fabs(g - r) / denom;
                    };
                    if (!isfinite(d.pressure) || !isfinite(d.kinetic_energy) ||
                        !isfinite(d.granular_temp) || !isfinite(d.packing_fraction) ||
                        !isfinite(d.total_mass) ||
                        s_rel > 5e-4 || f_rel > 5e-4 ||
                        rel_s(d.pressure, ref_diag.pressure) > 5e-4 ||
                        rel_s(d.packing_fraction, ref_diag.packing_fraction) > 5e-4 ||
                        rel_s(d.kinetic_energy, ref_diag.kinetic_energy) > 5e-4 ||
                        rel_s(d.granular_temp, ref_diag.granular_temp) > 5e-4 ||
                        rel_s(d.total_mass, ref_diag.total_mass) > 5e-4) {
                        p1 = 0;
                    }
                    *pass_out = p0 && p1 && p2;
                    snprintf(chk, chk_sz, "sig=%.2e fab=%.2e pstr=%.2e crd=%d",
                             s_rel, f_rel, r0, p2);
                }
            };

        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref_co); free(ref_cp); free(ref_pairs);
            free(ref0); free(ref1); free(ref2); free(ref3);
            free(ref_hist); free(ref_pcrd);
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            dvs_release(st);
            return ms;
        }
        verify_side(1, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                    sizeof pair->check[VS_OURS]);

        // Enumerate, verify, and trial all baseline candidates
        dvs_cand cands[DVS_MAX_CANDS];
        int ncands = 0;
        if (kind == DVS_HETERO_DIAGNOSTICS) {
            cands[ncands++] = DC_VDSP_10C;
            cands[ncands++] = DC_GCD_10C;
            if (st->has_mpsg) {
                cands[ncands++] = DC_MPSG_L1;
                cands[ncands++] = DC_MPSG_L0;
                cands[ncands++] = DC_MPSG_EX_L1;
                cands[ncands++] = DC_MPSG_EX_L0;
            }
        } else {
            cands[ncands++] = DC_GCD_10C;
            if ((kind == DVS_GPU_BROADPHASE || kind == DVS_HETERO_FORCES) &&
                N <= 65536u) {
                cands[ncands++] = DC_GCD_1T;
            }
        }

        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            dvs_cand c = cands[ci];
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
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
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0 < DVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        wr++;
                    }
                    double samples[DVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < DVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, DVS_TRIAL_SAMPLES, sizeof(double),
                              dvs_cmp_double);
                        med_ns = samples[DVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = dvs_cand_name(c);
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
            double sh = isfinite(med_ns) ? dvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh; best_idx = ci; best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
            if (c == DC_MPSG_L1 && request->corrupt != VS_BASE &&
                verify_ns >= 1500000000ull && best_pass &&
                best_shown < (double)verify_ns * 0.05) {
                break;
            }
        }

        free(ref_co); free(ref_cp); free(ref_pairs);
        free(ref0); free(ref1); free(ref2); free(ref3);
        free(ref_hist); free(ref_pcrd);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            dvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 dvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Honest problem-minimum bytes & arithmetic FLOPs
        const double nd = (double)N, bd = (double)B, kd = (double)K;
        const double scd = (double)SC, ncd = (double)st->ncells;
        if (kind == DVS_GPU_BROADPHASE) {
            pair->bytes = nd * 20.0 + ncd * 4.0 + (double)ref_pc * 8.0;
            pair->flops = nd * 120.0;
        } else if (kind == DVS_HETERO_FORCES) {
            pair->bytes = nd * (48.0 + 32.0 + (double)hs * 32.0) + ncd * 4.0;
            pair->flops = nd * 2400.0;
        } else if (kind == DVS_GPU_STEP || kind == DVS_HETERO_STEP_BATCH) {
            pair->bytes = bd * kd * (nd * 96.0 + ncd * 4.0);
            pair->flops = bd * kd * nd * 2600.0;
        } else if (kind == DVS_HETERO_CLUMP_STEP) {
            pair->bytes = kd * (nd * 128.0 + nd * scd * 64.0 + ncd * 4.0);
            pair->flops = kd * nd * (scd * 2400.0 + 400.0);
        } else {
            pair->bytes = nd * (48.0 + 40.0) + ncd * 4.0;
            pair->flops = nd * 2600.0;
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = dvs_sample;
        pair->release = dvs_release;
        return BM_OK;
    }
}
