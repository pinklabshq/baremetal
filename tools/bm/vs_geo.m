// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/geo.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define GV_TRIAL_SAMPLES 5
#define GV_TRIAL_WARM_NS 8000000ull
#define GV_SPIN_TIMEOUT_NS 60000000000ull
#define GV_GCD_PARTS 10u
#define GV_MAX_MEM_BYTES ((size_t)6u << 30)
#define GV_PI 3.14159265358979323846264338327950288
#define GV_EIK_INF 1.0e30f
#define GV_EIK_INF_D 1.0e30

// 8th-order central 2nd-derivative weights and 4th-order staggered 1st-deriv.
#define GV_FD8_C0 (-205.0 / 72.0)
#define GV_FD8_C1 (8.0 / 5.0)
#define GV_FD8_C2 (-1.0 / 5.0)
#define GV_FD8_C3 (8.0 / 315.0)
#define GV_FD8_C4 (-1.0 / 560.0)
#define GV_STAG4_D1 (9.0 / 8.0)
#define GV_STAG4_D2 (-1.0 / 24.0)

typedef enum gv_case {
    GV_ACOUSTIC_GPU = 0,
    GV_ELASTIC_GPU = 1,
    GV_RTM_GPU = 2,
    GV_EIKONAL_GPU = 3,
    GV_KIRCHHOFF_HETERO = 4,
    GV_ACOUSTIC_SHOTS_HETERO = 5,
} gv_case;

typedef enum gv_cand_kind {
    GV_CAND_GCD10 = 0,
    GV_CAND_VDSP_GCD10 = 1,
    GV_CAND_VFORCE_GCD10 = 2,
    GV_CAND_SEQ_SWEEP = 3,
    GV_CAND_MPSG = 4,
} gv_cand_kind;

static id<MTLDevice> g_gv_dev;
static id<MTLCommandQueue> g_gv_queue;
static id<MTLSharedEvent> g_gv_ev;
static uint64_t g_gv_sig;

static bm_status open_gv_metal(char *message, size_t message_size)
{
    if (g_gv_dev != nil) return BM_OK;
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
    g_gv_dev = dev;
    g_gv_queue = q;
    g_gv_ev = ev;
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

static inline size_t align128_floats(size_t n)
{
    return (n + 31u) & ~(size_t)31u;
}

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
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
    return [g_gv_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                 options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_gv(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_gv_sig;
        [cb encodeSignalEvent:g_gv_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_gv_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > GV_SPIN_TIMEOUT_NS) {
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

// Local CPML 1D coefficient tables matching bm_geo_cpml_build_1d.
typedef struct gv_cpml_1d {
    uint32_t px, py, pz;
    float *cx, *cy, *cz;
    float *storage;
} gv_cpml_1d;

typedef struct gv_cpml_layout {
    size_t x_off, y_off, z_off;
    size_t x_plane, y_plane, z_plane;
    size_t shot_floats;
} gv_cpml_layout;

static void gv_cpml_layout_init(uint32_t nx, uint32_t ny, uint32_t nz,
                                uint32_t px, uint32_t py, uint32_t pz,
                                uint32_t planes, gv_cpml_layout *L)
{
    memset(L, 0, sizeof *L);
    L->x_plane = (size_t)2u * px * ny * nz;
    L->y_plane = (size_t)nx * 2u * py * nz;
    L->z_plane = (size_t)nx * ny * 2u * pz;
    size_t cur = 0u;
    L->x_off = cur;
    if (L->x_plane > 0u) cur += align128_floats(L->x_plane * planes);
    L->y_off = cur;
    if (L->y_plane > 0u) cur += align128_floats(L->y_plane * planes);
    L->z_off = cur;
    if (L->z_plane > 0u) cur += align128_floats(L->z_plane * planes);
    L->shot_floats = align128_floats(cur);
}

static void gv_fill_cpml_axis(uint32_t pml, float da, float dt, float vp_ref,
                              float r0, float alpha_max, float poly_m,
                              int acoustic_zero_edge, float *out)
{
    if (pml == 0u) return;
    double eff_r0 = r0 == 0.0f ? 1.0e-6 : (double)r0;
    double eff_m = poly_m == 0.0f ? 2.0 : (double)poly_m;
    double dmax = -(eff_m + 1.0) * (double)vp_ref * log(eff_r0) /
                  (2.0 * (double)pml * (double)da);
    const size_t n2 = (size_t)2u * pml;
    float *bh = out, *ch = out + n2, *be = out + 2u * n2, *ce = out + 3u * n2;
    for (uint32_t k = 0u; k < pml; k++) {
        double xi_e_lo = ((double)pml - 0.5 - (double)k) / (double)pml;
        double xi_e_hi = ((double)k + 0.5) / (double)pml;
        double xi_h_lo = acoustic_zero_edge
                             ? ((double)(pml - 1u - k) / (double)pml)
                             : ((double)pml - 1.0 - (double)k + 0.25) /
                                   (double)pml;
        double xi_h_hi = acoustic_zero_edge
                             ? ((double)k / (double)pml)
                             : ((double)k + 0.25) / (double)pml;
        if (xi_h_lo < 0.0) xi_h_lo = 0.0;
        if (xi_h_lo > 1.0) xi_h_lo = 1.0;
        if (xi_h_hi < 0.0) xi_h_hi = 0.0;
        if (xi_h_hi > 1.0) xi_h_hi = 1.0;
        const double xis[4] = {xi_h_lo, xi_h_hi, xi_e_lo, xi_e_hi};
        float *bs[4] = {&bh[k], &bh[pml + k], &be[k], &be[pml + k]};
        float *cs[4] = {&ch[k], &ch[pml + k], &ce[k], &ce[pml + k]};
        for (int t = 0; t < 4; t++) {
            double xi = xis[t];
            double d = xi > 0.0 ? dmax * pow(xi, eff_m) : 0.0;
            double a = (double)alpha_max * (1.0 - xi);
            double b = exp(-(d + a) * (double)dt);
            double c = (d > 0.0 && (d + a) > 0.0)
                           ? (d / (d + a)) * (b - 1.0)
                           : 0.0;
            *bs[t] = (float)b;
            *cs[t] = (float)c;
        }
    }
}

static int gv_cpml_build(uint32_t px, uint32_t py, uint32_t pz, float dx,
                         float dy, float dz, float dt, float vp_ref, float r0,
                         float alpha_max, float poly_m, int ac_zero_edge,
                         gv_cpml_1d *C)
{
    memset(C, 0, sizeof *C);
    C->px = px;
    C->py = py;
    C->pz = pz;
    size_t fx = (size_t)8u * px, fy = (size_t)8u * py, fz = (size_t)8u * pz;
    size_t tot = fx + fy + fz;
    if (tot == 0u) return 1;
    C->storage = (float *)calloc(tot, sizeof(float));
    if (C->storage == NULL) return 0;
    C->cx = fx > 0u ? C->storage : NULL;
    C->cy = fy > 0u ? C->storage + fx : NULL;
    C->cz = fz > 0u ? C->storage + fx + fy : NULL;
    gv_fill_cpml_axis(px, dx, dt, vp_ref, r0, alpha_max, poly_m, ac_zero_edge,
                      C->cx);
    gv_fill_cpml_axis(py, dy, dt, vp_ref, r0, alpha_max, poly_m, ac_zero_edge,
                      C->cy);
    gv_fill_cpml_axis(pz, dz, dt, vp_ref, r0, alpha_max, poly_m, ac_zero_edge,
                      C->cz);
    return 1;
}

@interface BMVsGeoCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) gv_cand_kind kind;
@property(nonatomic) int useExec;
@property(nonatomic) int useEvent;
// Single-graph or primary executable (acoustic/elastic/kirchhoff/rtm fwd).
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphExecutable *exec;
@property(nonatomic, strong) MPSGraphExecutionDescriptor *execDesc;
@property(nonatomic, strong) NSArray<NSDictionary *> *stepFeeds;
@property(nonatomic, strong) NSArray<NSDictionary *> *stepRes;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execIns;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execOuts;
// Secondary executable for RTM backward + correlation & final normalize.
@property(nonatomic, strong) MPSGraph *graph2;
@property(nonatomic, strong) MPSGraphExecutable *exec2;
@property(nonatomic, strong) NSArray<NSDictionary *> *stepFeeds2;
@property(nonatomic, strong) NSArray<NSDictionary *> *stepRes2;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execIns2;
@property(nonatomic, strong) NSArray<NSArray<MPSGraphTensorData *> *> *execOuts2;
@property(nonatomic, strong) MPSGraph *graph3;
@property(nonatomic, strong) MPSGraphExecutable *exec3;
@property(nonatomic, strong) NSDictionary *feeds3;
@property(nonatomic, strong) NSDictionary *res3;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execIn3;
@property(nonatomic, strong) NSArray<MPSGraphTensorData *> *execOut3;
@end

@implementation BMVsGeoCand
@end

typedef struct gv_eik_blk {
    uint32_t bx, by, bz;
} gv_eik_blk;

typedef struct gv_state {
    gv_case which;
    bm_geo_mode mode;
    bm_gpu_geo *ctx;
    int corrupt;
    uint32_t calls;
    size_t ncells;

    // Descriptors (only the active one is populated).
    bm_geo_acoustic_desc ac_desc;
    bm_geo_elastic_desc el_desc;
    bm_geo_rtm_desc rtm_desc;
    bm_geo_eikonal_desc eik_desc;
    bm_geo_kirchhoff_desc kir_desc;

    gv_cpml_1d cpml_1d;
    gv_cpml_layout cpml_L;

    // Per-side buffers (0 = VS_BASE, 1 = VS_OURS).
    // Acoustic / Shots: in[0]=vp, in[1]=src_xyz, in[2]=src_wav,
    //                   out[0]=u_prev, out[1]=u_curr, out[2]=cpml.
    // Elastic:          in[0]=media, in[1]=src_wav,
    //                   out[0]=vel, out[1]=stress, out[2]=cpml.
    // RTM:              in[0]=vp, in[1]=src_wav, in[2]=rec_xyz, in[3]=rec_data,
    //                   out[0]=image, out[1]=illum.
    // Eikonal:          in[0]=slowness, in[1]=src_xyz, in[2]=src_t0,
    //                   out[0]=time.
    // Kirchhoff:        in[0]=traces, in[1]=src_pos, in[2]=rec_pos, in[3]=v_rms,
    //                   out[0]=image.
    int n_in, n_out;
    size_t in_bytes[4], out_bytes[3];
    id<MTLBuffer> in_buf[2][4];
    id<MTLBuffer> out_buf[2][3];

    // Saved initial wavefields for FDTD verification reset.
    float *init_out0;
    float *init_out1;

    // MPSGraph scratch buffers (allocated only when MPSGraph baselines exist).
    id<MTLBuffer> mg_alt0, mg_alt1, mg_alt2;
    id<MTLBuffer> mg_cpx0, mg_cpy0, mg_cpz0;
    id<MTLBuffer> mg_cpx1, mg_cpy1, mg_cpz1;
    NSMutableArray<id<MTLBuffer>> *mg_step_bufs;
    id<MTLBuffer> mg_rtm_fwd_stack;
    id<MTLBuffer> mg_rtm_r0, mg_rtm_r1, mg_rtm_r2;
    id<MTLBuffer> mg_rtm_img_alt, mg_rtm_ill_alt;
    id<MTLBuffer> mg_kir_img_alt;
    id<MTLBuffer> mg_ac_end0, mg_ac_end1;
    uint32_t kir_chunk;

    // Preallocated zero-malloc CPU baseline scratch.
    float *cpu_scratch;
    size_t cpu_scratch_floats;
    uint8_t *eik_pinned;
    gv_eik_blk *eik_blks;
    size_t eik_nblks;

    // Pure-double reference outputs (checked on 100% of elements).
    double *ref0;
    double *ref1;
    size_t ref0_n;
    size_t ref1_n;

    NSMutableArray<BMVsGeoCand *> *cands;
    int base_idx;
} gv_state;

// ---------------------------------------------------------------------------
// Independent Pure-Double References (100% element-wise verification)
// ---------------------------------------------------------------------------

static inline double fd8_d(const double *base, ptrdiff_t stride, int32_t idx,
                           int32_t n)
{
    double v0 = base[(ptrdiff_t)idx * stride];
    double xm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0;
    double xp1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0;
    double xm2 = idx >= 2 ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0;
    double xp2 = idx + 2 < n ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0;
    double xm3 = idx >= 3 ? base[(ptrdiff_t)(idx - 3) * stride] : 0.0;
    double xp3 = idx + 3 < n ? base[(ptrdiff_t)(idx + 3) * stride] : 0.0;
    double xm4 = idx >= 4 ? base[(ptrdiff_t)(idx - 4) * stride] : 0.0;
    double xp4 = idx + 4 < n ? base[(ptrdiff_t)(idx + 4) * stride] : 0.0;
    return GV_FD8_C0 * v0 + GV_FD8_C1 * (xm1 + xp1) + GV_FD8_C2 * (xm2 + xp2) +
           GV_FD8_C3 * (xm3 + xp3) + GV_FD8_C4 * (xm4 + xp4);
}

static inline double stag4_fwd_d(const double *base, ptrdiff_t stride,
                                 int32_t idx, int32_t n)
{
    double f0 = base[(ptrdiff_t)idx * stride];
    double f1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0;
    double f2 = idx + 2 < n ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0;
    double fm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0;
    return GV_STAG4_D1 * (f1 - f0) + GV_STAG4_D2 * (f2 - fm1);
}

static inline double stag4_bwd_d(const double *base, ptrdiff_t stride,
                                 int32_t idx, int32_t n)
{
    double f0 = base[(ptrdiff_t)idx * stride];
    double fm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0;
    double f1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0;
    double fm2 = idx >= 2 ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0;
    return GV_STAG4_D1 * (f0 - fm1) + GV_STAG4_D2 * (f1 - fm2);
}

static inline double harmonic4_d(double a, double b, double c, double d)
{
    double mn = a;
    if (b < mn) mn = b;
    if (c < mn) mn = c;
    if (d < mn) mn = d;
    if (mn <= 0.0) return 0.0;
    return (4.0 * mn) / ((mn / a) + (mn / b) + (mn / c) + (mn / d));
}

static int ref_acoustic_f64(const gv_state *st, double *u_prev_out,
                            double *u_curr_out)
{
    const bm_geo_acoustic_desc *d = &st->ac_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const double idx = 1.0 / (double)d->dx, idy = 1.0 / (double)d->dy,
                 idz = 1.0 / (double)d->dz;
    const double idx2 = idx * idx, idy2 = idy * idy, idz2 = idz * idz;
    const double dt2 = (double)d->dt * (double)d->dt;
    const double src_sc = dt2 / ((double)d->dx * (double)d->dy * (double)d->dz);
    const float *vp = (const float *)st->in_buf[VS_BASE][0].contents;
    const uint32_t *sxyz = (const uint32_t *)st->in_buf[VS_BASE][1].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][2].contents;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;

    double *cpml = L->shot_floats > 0u
                       ? (double *)calloc(L->shot_floats, sizeof(double))
                       : NULL;
    if (L->shot_floats > 0u && cpml == NULL) return 0;

    for (uint32_t sh = 0u; sh < d->n_shots; sh++) {
        double *up = u_prev_out + (size_t)sh * nc;
        double *uc = u_curr_out + (size_t)sh * nc;
        for (size_t i = 0u; i < nc; i++) {
            up[i] = (double)st->init_out0[(size_t)sh * nc + i];
            uc[i] = (double)st->init_out1[(size_t)sh * nc + i];
        }
        if (cpml != NULL) memset(cpml, 0, L->shot_floats * sizeof(double));
        const size_t sid = (size_t)sxyz[3u * sh + 2u] * sz +
                           (size_t)sxyz[3u * sh + 1u] * sy + sxyz[3u * sh];
        for (uint32_t step = 0u; step < d->n_steps; step++) {
            if (cpml != NULL) {
                if (px > 0u) {
                    const size_t w = (size_t)2u * px;
                    const float *bh = C->cx, *ch = C->cx + w;
                    for (uint32_t z = 0u; z < nz; z++) {
                        for (uint32_t y = 0u; y < ny; y++) {
                            const double *ur = uc + z * sz + y * sy;
                            double *pr = cpml + L->x_off + ((size_t)z * ny + y) * w;
                            for (uint32_t k = 0u; k < px; k++) {
                                pr[k] = (double)bh[k] * pr[k] +
                                        (double)ch[k] * ((ur[k + 1u] - ur[k]) * idx);
                            }
                            uint32_t hb = nx - px;
                            for (uint32_t k = 0u; k < px; k++) {
                                uint32_t i = hb + k;
                                pr[px + k] = (double)bh[px + k] * pr[px + k] +
                                             (double)ch[px + k] *
                                                 ((ur[i] - ur[i - 1u]) * idx);
                            }
                        }
                    }
                }
                if (py > 0u) {
                    const size_t h2 = (size_t)2u * py;
                    const float *bh = C->cy, *ch = C->cy + h2;
                    for (uint32_t z = 0u; z < nz; z++) {
                        const double *uz = uc + z * sz;
                        double *pz_p = cpml + L->y_off + (size_t)z * h2 * sy;
                        for (uint32_t k = 0u; k < py; k++) {
                            for (uint32_t x = 0u; x < nx; x++) {
                                double du = (uz[(k + 1u) * sy + x] - uz[k * sy + x]) * idy;
                                pz_p[k * sy + x] =
                                    (double)bh[k] * pz_p[k * sy + x] + (double)ch[k] * du;
                            }
                        }
                        uint32_t hb = ny - py;
                        for (uint32_t k = 0u; k < py; k++) {
                            uint32_t y = hb + k;
                            for (uint32_t x = 0u; x < nx; x++) {
                                double du = (uz[y * sy + x] - uz[(y - 1u) * sy + x]) * idy;
                                pz_p[(py + k) * sy + x] =
                                    (double)bh[py + k] * pz_p[(py + k) * sy + x] +
                                    (double)ch[py + k] * du;
                            }
                        }
                    }
                }
                if (pz > 0u) {
                    const size_t d2 = (size_t)2u * pz;
                    const float *bh = C->cz, *ch = C->cz + d2;
                    double *psiz = cpml + L->z_off;
                    for (uint32_t k = 0u; k < pz; k++) {
                        for (size_t xy = 0u; xy < sz; xy++) {
                            double du = (uc[(k + 1u) * sz + xy] - uc[k * sz + xy]) * idz;
                            psiz[k * sz + xy] =
                                (double)bh[k] * psiz[k * sz + xy] + (double)ch[k] * du;
                        }
                    }
                    uint32_t hb = nz - pz;
                    for (uint32_t k = 0u; k < pz; k++) {
                        uint32_t z = hb + k;
                        for (size_t xy = 0u; xy < sz; xy++) {
                            double du = (uc[z * sz + xy] - uc[(z - 1u) * sz + xy]) * idz;
                            psiz[(pz + k) * sz + xy] =
                                (double)bh[pz + k] * psiz[(pz + k) * sz + xy] +
                                (double)ch[pz + k] * du;
                        }
                    }
                }
            }
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (uint32_t x = 0u; x < nx; x++) {
                        double dxx = fd8_d(uc + row, 1, (int32_t)x, (int32_t)nx) * idx2;
                        double dyy =
                            fd8_d(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)ny) *
                            idy2;
                        double dzz =
                            fd8_d(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)nz) *
                            idz2;
                        if (cpml != NULL) {
                            if (px > 0u && (x < px || x >= nx - px)) {
                                size_t w = (size_t)2u * px;
                                double *psix = cpml + L->x_off + ((size_t)z * ny + y) * w;
                                double *zetax = psix + L->x_plane;
                                const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                                uint32_t sl = 0u;
                                double dpsi = 0.0;
                                if (x < px) {
                                    sl = x;
                                    dpsi = (psix[x] - (x > 0u ? psix[x - 1u] : 0.0)) * idx;
                                } else {
                                    uint32_t k = x - (nx - px);
                                    sl = px + k;
                                    dpsi = ((k + 1u < px ? psix[sl + 1u] : 0.0) - psix[sl]) *
                                           idx;
                                }
                                double wx = dxx + dpsi;
                                double zt = (double)be[sl] * zetax[sl] + (double)ce[sl] * wx;
                                zetax[sl] = zt;
                                dxx = wx + zt;
                            }
                            if (py > 0u && (y < py || y >= ny - py)) {
                                size_t h2 = (size_t)2u * py;
                                double *psiy = cpml + L->y_off + (size_t)z * h2 * sy;
                                double *zetay = psiy + L->y_plane;
                                const float *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                                uint32_t sl = 0u;
                                double dpsi = 0.0;
                                if (y < py) {
                                    sl = y;
                                    dpsi = (psiy[y * sy + x] -
                                            (y > 0u ? psiy[(y - 1u) * sy + x] : 0.0)) *
                                           idy;
                                } else {
                                    uint32_t k = y - (ny - py);
                                    sl = py + k;
                                    dpsi = ((k + 1u < py ? psiy[(sl + 1u) * sy + x] : 0.0) -
                                            psiy[sl * sy + x]) *
                                           idy;
                                }
                                double wy = dyy + dpsi;
                                double zt = (double)be[sl] * zetay[sl * sy + x] +
                                            (double)ce[sl] * wy;
                                zetay[sl * sy + x] = zt;
                                dyy = wy + zt;
                            }
                            if (pz > 0u && (z < pz || z >= nz - pz)) {
                                size_t d2 = (size_t)2u * pz;
                                double *psiz = cpml + L->z_off;
                                double *zetaz = psiz + L->z_plane;
                                const float *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                                size_t xy = (size_t)y * sy + x;
                                uint32_t sl = 0u;
                                double dpsi = 0.0;
                                if (z < pz) {
                                    sl = z;
                                    dpsi = (psiz[z * sz + xy] -
                                            (z > 0u ? psiz[(z - 1u) * sz + xy] : 0.0)) *
                                           idz;
                                } else {
                                    uint32_t k = z - (nz - pz);
                                    sl = pz + k;
                                    dpsi = ((k + 1u < pz ? psiz[(sl + 1u) * sz + xy] : 0.0) -
                                            psiz[sl * sz + xy]) *
                                           idz;
                                }
                                double wz = dzz + dpsi;
                                double zt = (double)be[sl] * zetaz[sl * sz + xy] +
                                            (double)ce[sl] * wz;
                                zetaz[sl * sz + xy] = zt;
                                dzz = wz + zt;
                            }
                        }
                        double v = (double)vp[row + x];
                        up[row + x] = 2.0 * uc[row + x] - up[row + x] +
                                      (dt2 * v * v) * (dxx + dyy + dzz);
                    }
                }
            }
            up[sid] += src_sc * (double)swav[(size_t)sh * d->n_steps + step];
            double *tmp = up;
            up = uc;
            uc = tmp;
        }
        // If n_steps is odd, swap back so u_prev_out and u_curr_out hold final banks.
        if ((d->n_steps & 1u) != 0u) {
            double *dst_p = u_prev_out + (size_t)sh * nc;
            double *dst_c = u_curr_out + (size_t)sh * nc;
            for (size_t i = 0u; i < nc; i++) {
                double t = dst_p[i];
                dst_p[i] = dst_c[i];
                dst_c[i] = t;
            }
        }
    }
    free(cpml);
    return 1;
}

static int ref_elastic_f64(const gv_state *st, double *vel_out,
                           double *stress_out)
{
    const bm_geo_elastic_desc *d = &st->el_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const double idx = 1.0 / (double)d->dx, idy = 1.0 / (double)d->dy,
                 idz = 1.0 / (double)d->dz;
    const double dt = (double)d->dt;
    const double src_sc = dt / ((double)d->dx * (double)d->dy * (double)d->dz);
    const float *media = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    const float *lam = media, *mu = media + nc, *buoy = media + 2u * nc;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;

    for (size_t i = 0u; i < 3u * nc; i++) vel_out[i] = (double)st->init_out0[i];
    for (size_t i = 0u; i < 6u * nc; i++) stress_out[i] = (double)st->init_out1[i];
    double *cpml = L->shot_floats > 0u
                       ? (double *)calloc(L->shot_floats, sizeof(double))
                       : NULL;
    if (L->shot_floats > 0u && cpml == NULL) return 0;

    double *vx = vel_out, *vy = vel_out + nc, *vz = vel_out + 2u * nc;
    double *sxx = stress_out, *syy = stress_out + nc, *szz = stress_out + 2u * nc;
    double *sxy = stress_out + 3u * nc, *sxz = stress_out + 4u * nc,
           *syz = stress_out + 5u * nc;
    const size_t s_id = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        // Velocity update.
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * sz + (size_t)y * sy;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t id = row + x;
                    double dsxx_dx = stag4_fwd_d(sxx + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dsxy_dx = stag4_bwd_d(sxy + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dsxz_dx = stag4_bwd_d(sxz + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dsxy_dy = stag4_bwd_d(sxy + z * sz + x, (ptrdiff_t)sy,
                                                 (int32_t)y, (int32_t)ny) * idy;
                    double dsyy_dy = stag4_fwd_d(syy + z * sz + x, (ptrdiff_t)sy,
                                                 (int32_t)y, (int32_t)ny) * idy;
                    double dsyz_dy = stag4_bwd_d(syz + z * sz + x, (ptrdiff_t)sy,
                                                 (int32_t)y, (int32_t)ny) * idy;
                    double dsxz_dz = stag4_bwd_d(sxz + y * sy + x, (ptrdiff_t)sz,
                                                 (int32_t)z, (int32_t)nz) * idz;
                    double dsyz_dz = stag4_bwd_d(syz + y * sy + x, (ptrdiff_t)sz,
                                                 (int32_t)z, (int32_t)nz) * idz;
                    double dszz_dz = stag4_fwd_d(szz + y * sy + x, (ptrdiff_t)sz,
                                                 (int32_t)z, (int32_t)nz) * idz;
                    if (cpml != NULL) {
                        if (px > 0u && (x < px || x >= nx - px)) {
                            size_t w = (size_t)2u * px;
                            uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                            size_t off = ((size_t)z * ny + y) * w + sl;
                            double *p0 = cpml + L->x_off + off;
                            double *p1 = p0 + L->x_plane, *p2 = p1 + L->x_plane;
                            const float *bh = C->cx, *ch = C->cx + w,
                                        *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                            *p0 = (double)bh[sl] * (*p0) + (double)ch[sl] * dsxx_dx;
                            *p1 = (double)be[sl] * (*p1) + (double)ce[sl] * dsxy_dx;
                            *p2 = (double)be[sl] * (*p2) + (double)ce[sl] * dsxz_dx;
                            dsxx_dx += *p0; dsxy_dx += *p1; dsxz_dx += *p2;
                        }
                        if (py > 0u && (y < py || y >= ny - py)) {
                            size_t h2 = (size_t)2u * py;
                            uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                            size_t off = ((size_t)z * h2 + sl) * sy + x;
                            double *p0 = cpml + L->y_off + off;
                            double *p1 = p0 + L->y_plane, *p2 = p1 + L->y_plane;
                            const float *bh = C->cy, *ch = C->cy + h2,
                                        *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                            *p0 = (double)be[sl] * (*p0) + (double)ce[sl] * dsxy_dy;
                            *p1 = (double)bh[sl] * (*p1) + (double)ch[sl] * dsyy_dy;
                            *p2 = (double)be[sl] * (*p2) + (double)ce[sl] * dsyz_dy;
                            dsxy_dy += *p0; dsyy_dy += *p1; dsyz_dy += *p2;
                        }
                        if (pz > 0u && (z < pz || z >= nz - pz)) {
                            size_t d2 = (size_t)2u * pz;
                            uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                            size_t off = (size_t)sl * sz + (size_t)y * sy + x;
                            double *p0 = cpml + L->z_off + off;
                            double *p1 = p0 + L->z_plane, *p2 = p1 + L->z_plane;
                            const float *bh = C->cz, *ch = C->cz + d2,
                                        *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                            *p0 = (double)be[sl] * (*p0) + (double)ce[sl] * dsxz_dz;
                            *p1 = (double)be[sl] * (*p1) + (double)ce[sl] * dsyz_dz;
                            *p2 = (double)bh[sl] * (*p2) + (double)ch[sl] * dszz_dz;
                            dsxz_dz += *p0; dsyz_dz += *p1; dszz_dz += *p2;
                        }
                    }
                    double b0 = (double)buoy[id];
                    double bx = 0.5 * (b0 + (double)(x + 1u < nx ? buoy[id + 1u] : buoy[id]));
                    double by = 0.5 * (b0 + (double)(y + 1u < ny ? buoy[id + sy] : buoy[id]));
                    double bz = 0.5 * (b0 + (double)(z + 1u < nz ? buoy[id + sz] : buoy[id]));
                    vx[id] += dt * bx * (dsxx_dx + dsxy_dy + dsxz_dz);
                    vy[id] += dt * by * (dsxy_dx + dsyy_dy + dsyz_dz);
                    vz[id] += dt * bz * (dsxz_dx + dsyz_dy + dszz_dz);
                }
            }
        }
        // Stress update.
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t row = (size_t)z * sz + (size_t)y * sy;
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t id = row + x;
                    double dvx_dx = stag4_bwd_d(vx + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dvy_dx = stag4_fwd_d(vy + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dvz_dx = stag4_fwd_d(vz + row, 1, (int32_t)x, (int32_t)nx) * idx;
                    double dvx_dy = stag4_fwd_d(vx + z * sz + x, (ptrdiff_t)sy,
                                                (int32_t)y, (int32_t)ny) * idy;
                    double dvy_dy = stag4_bwd_d(vy + z * sz + x, (ptrdiff_t)sy,
                                                (int32_t)y, (int32_t)ny) * idy;
                    double dvz_dy = stag4_fwd_d(vz + z * sz + x, (ptrdiff_t)sy,
                                                (int32_t)y, (int32_t)ny) * idy;
                    double dvx_dz = stag4_fwd_d(vx + y * sy + x, (ptrdiff_t)sz,
                                                (int32_t)z, (int32_t)nz) * idz;
                    double dvy_dz = stag4_fwd_d(vy + y * sy + x, (ptrdiff_t)sz,
                                                (int32_t)z, (int32_t)nz) * idz;
                    double dvz_dz = stag4_bwd_d(vz + y * sy + x, (ptrdiff_t)sz,
                                                (int32_t)z, (int32_t)nz) * idz;
                    if (cpml != NULL) {
                        if (px > 0u && (x < px || x >= nx - px)) {
                            size_t w = (size_t)2u * px;
                            uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                            size_t off = ((size_t)z * ny + y) * w + sl;
                            double *p3 = cpml + L->x_off + 3u * L->x_plane + off;
                            double *p4 = p3 + L->x_plane, *p5 = p4 + L->x_plane;
                            const float *bh = C->cx, *ch = C->cx + w,
                                        *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                            *p3 = (double)be[sl] * (*p3) + (double)ce[sl] * dvx_dx;
                            *p4 = (double)bh[sl] * (*p4) + (double)ch[sl] * dvy_dx;
                            *p5 = (double)bh[sl] * (*p5) + (double)ch[sl] * dvz_dx;
                            dvx_dx += *p3; dvy_dx += *p4; dvz_dx += *p5;
                        }
                        if (py > 0u && (y < py || y >= ny - py)) {
                            size_t h2 = (size_t)2u * py;
                            uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                            size_t off = ((size_t)z * h2 + sl) * sy + x;
                            double *p3 = cpml + L->y_off + 3u * L->y_plane + off;
                            double *p4 = p3 + L->y_plane, *p5 = p4 + L->y_plane;
                            const float *bh = C->cy, *ch = C->cy + h2,
                                        *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                            *p3 = (double)bh[sl] * (*p3) + (double)ch[sl] * dvx_dy;
                            *p4 = (double)be[sl] * (*p4) + (double)ce[sl] * dvy_dy;
                            *p5 = (double)bh[sl] * (*p5) + (double)ch[sl] * dvz_dy;
                            dvx_dy += *p3; dvy_dy += *p4; dvz_dy += *p5;
                        }
                        if (pz > 0u && (z < pz || z >= nz - pz)) {
                            size_t d2 = (size_t)2u * pz;
                            uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                            size_t off = (size_t)sl * sz + (size_t)y * sy + x;
                            double *p3 = cpml + L->z_off + 3u * L->z_plane + off;
                            double *p4 = p3 + L->z_plane, *p5 = p4 + L->z_plane;
                            const float *bh = C->cz, *ch = C->cz + d2,
                                        *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                            *p3 = (double)bh[sl] * (*p3) + (double)ch[sl] * dvx_dz;
                            *p4 = (double)bh[sl] * (*p4) + (double)ch[sl] * dvy_dz;
                            *p5 = (double)be[sl] * (*p5) + (double)ce[sl] * dvz_dz;
                            dvx_dz += *p3; dvy_dz += *p4; dvz_dz += *p5;
                        }
                    }
                    double l0 = (double)lam[id], m0 = (double)mu[id],
                           l2m = l0 + 2.0 * m0;
                    sxx[id] += dt * (l2m * dvx_dx + l0 * (dvy_dy + dvz_dz));
                    syy[id] += dt * (l2m * dvy_dy + l0 * (dvx_dx + dvz_dz));
                    szz[id] += dt * (l2m * dvz_dz + l0 * (dvx_dx + dvy_dy));
                    uint32_t xp = x + 1u < nx ? x + 1u : x;
                    uint32_t yp = y + 1u < ny ? y + 1u : y;
                    uint32_t zp = z + 1u < nz ? z + 1u : z;
                    double m_x = (double)mu[z * sz + y * sy + xp];
                    double m_y = (double)mu[z * sz + yp * sy + x];
                    double m_xy = (double)mu[z * sz + yp * sy + xp];
                    double m_z = (double)mu[zp * sz + y * sy + x];
                    double m_xz = (double)mu[zp * sz + y * sy + xp];
                    double m_yz = (double)mu[zp * sz + yp * sy + x];
                    sxy[id] += dt * harmonic4_d(m0, m_x, m_y, m_xy) * (dvx_dy + dvy_dx);
                    sxz[id] += dt * harmonic4_d(m0, m_x, m_z, m_xz) * (dvx_dz + dvz_dx);
                    syz[id] += dt * harmonic4_d(m0, m_y, m_z, m_yz) * (dvy_dz + dvz_dy);
                }
            }
        }
        double m = src_sc * (double)swav[step];
        sxx[s_id] += m;
        syy[s_id] += m;
        szz[s_id] += m;
    }
    free(cpml);
    return 1;
}

static void rtm_ac_step_d(uint32_t nx, uint32_t ny, uint32_t nz, uint32_t px,
                          uint32_t py, uint32_t pz, double idx, double idy,
                          double idz, double dt2, const float *vp,
                          const double *uc, double *up, const gv_cpml_layout *L,
                          const gv_cpml_1d *C, double *cpml)
{
    const size_t sy = nx, sz = (size_t)nx * ny;
    const double idx2 = idx * idx, idy2 = idy * idy, idz2 = idz * idz;
    if (cpml != NULL) {
        if (px > 0u) {
            size_t w = (size_t)2u * px;
            const float *bh = C->cx, *ch = C->cx + w;
            for (uint32_t z = 0u; z < nz; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    const double *ur = uc + z * sz + y * sy;
                    double *pr = cpml + L->x_off + ((size_t)z * ny + y) * w;
                    for (uint32_t k = 0u; k < px; k++) {
                        pr[k] = (double)bh[k] * pr[k] +
                                (double)ch[k] * ((ur[k + 1u] - ur[k]) * idx);
                    }
                    uint32_t hb = nx - px;
                    for (uint32_t k = 0u; k < px; k++) {
                        uint32_t i = hb + k;
                        pr[px + k] = (double)bh[px + k] * pr[px + k] +
                                     (double)ch[px + k] * ((ur[i] - ur[i - 1u]) * idx);
                    }
                }
            }
        }
        if (py > 0u) {
            size_t h2 = (size_t)2u * py;
            const float *bh = C->cy, *ch = C->cy + h2;
            for (uint32_t z = 0u; z < nz; z++) {
                const double *uz = uc + z * sz;
                double *pz_p = cpml + L->y_off + (size_t)z * h2 * sy;
                for (uint32_t k = 0u; k < py; k++) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        pz_p[k * sy + x] = (double)bh[k] * pz_p[k * sy + x] +
                                           (double)ch[k] * ((uz[(k + 1u) * sy + x] -
                                                             uz[k * sy + x]) * idy);
                    }
                }
                uint32_t hb = ny - py;
                for (uint32_t k = 0u; k < py; k++) {
                    uint32_t y = hb + k;
                    for (uint32_t x = 0u; x < nx; x++) {
                        pz_p[(py + k) * sy + x] =
                            (double)bh[py + k] * pz_p[(py + k) * sy + x] +
                            (double)ch[py + k] * ((uz[y * sy + x] -
                                                   uz[(y - 1u) * sy + x]) * idy);
                    }
                }
            }
        }
        if (pz > 0u) {
            size_t d2 = (size_t)2u * pz;
            const float *bh = C->cz, *ch = C->cz + d2;
            double *psiz = cpml + L->z_off;
            for (uint32_t k = 0u; k < pz; k++) {
                for (size_t xy = 0u; xy < sz; xy++) {
                    psiz[k * sz + xy] = (double)bh[k] * psiz[k * sz + xy] +
                                        (double)ch[k] * ((uc[(k + 1u) * sz + xy] -
                                                          uc[k * sz + xy]) * idz);
                }
            }
            uint32_t hb = nz - pz;
            for (uint32_t k = 0u; k < pz; k++) {
                uint32_t z = hb + k;
                for (size_t xy = 0u; xy < sz; xy++) {
                    psiz[(pz + k) * sz + xy] =
                        (double)bh[pz + k] * psiz[(pz + k) * sz + xy] +
                        (double)ch[pz + k] * ((uc[z * sz + xy] -
                                               uc[(z - 1u) * sz + xy]) * idz);
                }
            }
        }
    }
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t row = (size_t)z * sz + (size_t)y * sy;
            for (uint32_t x = 0u; x < nx; x++) {
                double dxx = fd8_d(uc + row, 1, (int32_t)x, (int32_t)nx) * idx2;
                double dyy = fd8_d(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y,
                                   (int32_t)ny) * idy2;
                double dzz = fd8_d(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z,
                                   (int32_t)nz) * idz2;
                if (cpml != NULL) {
                    if (px > 0u && (x < px || x >= nx - px)) {
                        size_t w = (size_t)2u * px;
                        double *psix = cpml + L->x_off + ((size_t)z * ny + y) * w;
                        double *zetax = psix + L->x_plane;
                        const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                        uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                        double dpsi = x < px
                            ? (psix[x] - (x > 0u ? psix[x - 1u] : 0.0)) * idx
                            : (((x - (nx - px) + 1u < px) ? psix[sl + 1u] : 0.0) -
                               psix[sl]) * idx;
                        double wx = dxx + dpsi;
                        double zt = (double)be[sl] * zetax[sl] + (double)ce[sl] * wx;
                        zetax[sl] = zt;
                        dxx = wx + zt;
                    }
                    if (py > 0u && (y < py || y >= ny - py)) {
                        size_t h2 = (size_t)2u * py;
                        double *psiy = cpml + L->y_off + (size_t)z * h2 * sy;
                        double *zetay = psiy + L->y_plane;
                        const float *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                        uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                        double dpsi = y < py
                            ? (psiy[y * sy + x] - (y > 0u ? psiy[(y - 1u) * sy + x] : 0.0)) * idy
                            : (((y - (ny - py) + 1u < py) ? psiy[(sl + 1u) * sy + x] : 0.0) -
                               psiy[sl * sy + x]) * idy;
                        double wy = dyy + dpsi;
                        double zt = (double)be[sl] * zetay[sl * sy + x] + (double)ce[sl] * wy;
                        zetay[sl * sy + x] = zt;
                        dyy = wy + zt;
                    }
                    if (pz > 0u && (z < pz || z >= nz - pz)) {
                        size_t d2 = (size_t)2u * pz;
                        double *psiz = cpml + L->z_off;
                        double *zetaz = psiz + L->z_plane;
                        const float *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                        size_t xy = (size_t)y * sy + x;
                        uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                        double dpsi = z < pz
                            ? (psiz[z * sz + xy] - (z > 0u ? psiz[(z - 1u) * sz + xy] : 0.0)) * idz
                            : (((z - (nz - pz) + 1u < pz) ? psiz[(sl + 1u) * sz + xy] : 0.0) -
                               psiz[sl * sz + xy]) * idz;
                        double wz = dzz + dpsi;
                        double zt = (double)be[sl] * zetaz[sl * sz + xy] + (double)ce[sl] * wz;
                        zetaz[sl * sz + xy] = zt;
                        dzz = wz + zt;
                    }
                }
                double v = (double)vp[row + x];
                up[row + x] = 2.0 * uc[row + x] - up[row + x] +
                              (dt2 * v * v) * (dxx + dyy + dzz);
            }
        }
    }
}

static int ref_rtm_f64(const gv_state *st, double *img_out, double *ill_out)
{
    const bm_geo_rtm_desc *d = &st->rtm_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const double idx = 1.0 / (double)d->dx, idy = 1.0 / (double)d->dy,
                 idz = 1.0 / (double)d->dz;
    const double dt2 = (double)d->dt * (double)d->dt;
    const double src_sc = dt2 / ((double)d->dx * (double)d->dy * (double)d->dz);
    const float *vp = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    const uint32_t *rxyz = (const uint32_t *)st->in_buf[VS_BASE][2].contents;
    const float *rdata = (const float *)st->in_buf[VS_BASE][3].contents;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;

    // Independent full-volume double reference stores all n_steps forward fields.
    double *hist = (double *)calloc((size_t)d->n_steps * nc, sizeof(double));
    double *fp = (double *)calloc(nc, sizeof(double));
    double *fc = (double *)calloc(nc, sizeof(double));
    double *rp = (double *)calloc(nc, sizeof(double));
    double *rc = (double *)calloc(nc, sizeof(double));
    double *cpml = L->shot_floats > 0u
                       ? (double *)calloc(L->shot_floats, sizeof(double))
                       : NULL;
    if (!hist || !fp || !fc || !rp || !rc ||
        (L->shot_floats > 0u && cpml == NULL)) {
        free(hist); free(fp); free(fc); free(rp); free(rc); free(cpml);
        return 0;
    }

    const size_t sid = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        rtm_ac_step_d(nx, ny, nz, px, py, pz, idx, idy, idz, dt2, vp, fc, fp, L,
                      C, cpml);
        fp[sid] += src_sc * (double)swav[t];
        double *tmp = fp; fp = fc; fc = tmp;
        memcpy(hist + (size_t)t * nc, fc, nc * sizeof(double));
    }

    memset(img_out, 0, nc * sizeof(double));
    memset(ill_out, 0, nc * sizeof(double));
    if (cpml != NULL) memset(cpml, 0, L->shot_floats * sizeof(double));

    for (uint32_t k = d->n_steps; k-- > 0u;) {
        rtm_ac_step_d(nx, ny, nz, px, py, pz, idx, idy, idz, dt2, vp, rc, rp, L,
                      C, cpml);
        for (uint32_t r = 0u; r < d->n_rec; r++) {
            size_t ri = (size_t)rxyz[3u * r + 2u] * sz +
                        (size_t)rxyz[3u * r + 1u] * sy + rxyz[3u * r];
            double v = (double)vp[ri];
            rp[ri] += (dt2 * v * v) * (double)rdata[(size_t)r * d->n_steps + k];
        }
        double *tmp = rp; rp = rc; rc = tmp;
        const double *sh = hist + (size_t)k * nc;
        for (uint32_t z = pz; z < nz - pz; z++) {
            for (uint32_t y = py; y < ny - py; y++) {
                size_t row = (size_t)z * sz + (size_t)y * sy;
                for (uint32_t x = px; x < nx - px; x++) {
                    size_t id = row + x;
                    img_out[id] += sh[id] * rc[id];
                    ill_out[id] += sh[id] * sh[id];
                }
            }
        }
    }
    for (uint32_t z = pz; z < nz - pz; z++) {
        for (uint32_t y = py; y < ny - py; y++) {
            size_t row = (size_t)z * sz + (size_t)y * sy;
            for (uint32_t x = px; x < nx - px; x++) {
                size_t id = row + x;
                img_out[id] /= (ill_out[id] + (double)d->illum_eps);
            }
        }
    }

    free(hist); free(fp); free(fc); free(rp); free(rc); free(cpml);
    return 1;
}

static inline double eik_solve_d(double tx, double ty, double tz, double wx,
                                 double wy, double wz, double s2)
{
    double a0 = tx, w0 = wx, a1 = ty, w1 = wy, a2 = tz, w2 = wz;
    if (a0 > a1) { double t = a0; a0 = a1; a1 = t; t = w0; w0 = w1; w1 = t; }
    if (a1 > a2) { double t = a1; a1 = a2; a2 = t; t = w1; w1 = w2; w2 = t; }
    if (a0 > a1) { double t = a0; a0 = a1; a1 = t; t = w0; w0 = w1; w1 = t; }
    if (a0 >= GV_EIK_INF_D * 0.5) return GV_EIK_INF_D;
    double cand = a0 + sqrt(s2 / w0);
    if (cand <= a1 || a1 >= GV_EIK_INF_D * 0.5) return cand;
    double d1 = a1 - a0;
    double disc = w0 * w1 * d1 * d1;
    double B = w0 + w1;
    double rad = B * s2 - disc;
    if (rad >= 0.0) {
        double c2 = a0 + (w1 * d1 + sqrt(rad)) / B;
        if (c2 >= a1) cand = c2;
    }
    if (cand <= a2 || a2 >= GV_EIK_INF_D * 0.5) return cand;
    double d2 = a2 - a0;
    double A = w0 + w1 + w2;
    double b = w1 * d1 + w2 * d2;
    double c = w1 * d1 * d1 + w2 * d2 * d2 - s2;
    double disc3 = b * b - A * c;
    if (disc3 >= 0.0) {
        double c3 = a0 + (b + sqrt(disc3)) / A;
        if (c3 >= a2) cand = c3;
    }
    return cand;
}

static int ref_eikonal_f64(const gv_state *st, double *time_out)
{
    const bm_geo_eikonal_desc *d = &st->eik_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float *slw = (const float *)st->in_buf[VS_BASE][0].contents;
    const uint32_t *sxyz = (const uint32_t *)st->in_buf[VS_BASE][1].contents;
    const float *st0 = (const float *)st->in_buf[VS_BASE][2].contents;
    uint8_t *pin = (uint8_t *)calloc(nc, sizeof(uint8_t));
    if (pin == NULL) return 0;
    for (size_t i = 0u; i < nc; i++) time_out[i] = GV_EIK_INF_D;

    for (uint32_t s = 0u; s < d->n_src; s++) {
        uint32_t sx = sxyz[3u * s], sy_c = sxyz[3u * s + 1u],
                 sz_c = sxyz[3u * s + 2u];
        double t0 = (double)st0[s];
        size_t sid = (size_t)sz_c * sz + (size_t)sy_c * sy + sx;
        if (t0 < time_out[sid]) time_out[sid] = t0;
        pin[sid] = 1u;
        if ((d->flags & BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u) {
            double ss = (double)slw[sid];
            int32_t z0 = sz_c > 0u ? (int32_t)sz_c - 1 : 0;
            int32_t z1 = sz_c + 1u < nz ? (int32_t)sz_c + 1 : (int32_t)sz_c;
            int32_t y0 = sy_c > 0u ? (int32_t)sy_c - 1 : 0;
            int32_t y1 = sy_c + 1u < ny ? (int32_t)sy_c + 1 : (int32_t)sy_c;
            int32_t x0 = sx > 0u ? (int32_t)sx - 1 : 0;
            int32_t x1 = sx + 1u < nx ? (int32_t)sx + 1 : (int32_t)sx;
            for (int32_t z = z0; z <= z1; z++) {
                double dzv = (double)(z - (int32_t)sz_c) * (double)d->dz;
                for (int32_t y = y0; y <= y1; y++) {
                    double dyv = (double)(y - (int32_t)sy_c) * (double)d->dy;
                    for (int32_t x = x0; x <= x1; x++) {
                        if (x == (int32_t)sx && y == (int32_t)sy_c &&
                            z == (int32_t)sz_c) continue;
                        double dxv = (double)(x - (int32_t)sx) * (double)d->dx;
                        size_t nid = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                        double r = sqrt(dxv * dxv + dyv * dyv + dzv * dzv);
                        double tn = t0 + r * 0.5 * (ss + (double)slw[nid]);
                        if (tn < time_out[nid]) time_out[nid] = tn;
                        pin[nid] = 1u;
                    }
                }
            }
        }
    }

    const double wx = 1.0 / ((double)d->dx * (double)d->dx);
    const double wy = 1.0 / ((double)d->dy * (double)d->dy);
    const double wz = 1.0 / ((double)d->dz * (double)d->dz);
    static const int octs[8][3] = {
        {1, 1, 1},  {-1, 1, 1},  {1, -1, 1},  {-1, -1, 1},
        {1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, -1},
    };
    for (uint32_t it = 0u; it < 32u; it++) {
        double md = 0.0;
        for (int o = 0; o < 8; o++) {
            int sx = octs[o][0], sy_d = octs[o][1], sz_d = octs[o][2];
            int32_t zs = sz_d > 0 ? 0 : (int32_t)nz - 1;
            int32_t ze = sz_d > 0 ? (int32_t)nz : -1;
            int32_t ys = sy_d > 0 ? 0 : (int32_t)ny - 1;
            int32_t ye = sy_d > 0 ? (int32_t)ny : -1;
            int32_t xs = sx > 0 ? 0 : (int32_t)nx - 1;
            int32_t xe = sx > 0 ? (int32_t)nx : -1;
            for (int32_t z = zs; z != ze; z += sz_d) {
                for (int32_t y = ys; y != ye; y += sy_d) {
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (int32_t x = xs; x != xe; x += sx) {
                        size_t id = row + (size_t)x;
                        if (pin[id]) continue;
                        double tx = GV_EIK_INF_D, ty = GV_EIK_INF_D,
                               tz = GV_EIK_INF_D;
                        if (x > 0 && time_out[id - 1u] < tx) tx = time_out[id - 1u];
                        if (x + 1 < (int32_t)nx && time_out[id + 1u] < tx) tx = time_out[id + 1u];
                        if (y > 0 && time_out[id - sy] < ty) ty = time_out[id - sy];
                        if (y + 1 < (int32_t)ny && time_out[id + sy] < ty) ty = time_out[id + sy];
                        if (z > 0 && time_out[id - sz] < tz) tz = time_out[id - sz];
                        if (z + 1 < (int32_t)nz && time_out[id + sz] < tz) tz = time_out[id + sz];
                        double sl = (double)slw[id];
                        double cand = eik_solve_d(tx, ty, tz, wx, wy, wz, sl * sl);
                        if (cand < time_out[id]) {
                            double diff = time_out[id] - cand;
                            if (diff > md) md = diff;
                            time_out[id] = cand;
                        }
                    }
                }
            }
        }
        if (md <= 1.0e-12) break;
    }
    free(pin);
    return 1;
}

static int ref_kirchhoff_f64(const gv_state *st, double *img_out)
{
    const bm_geo_kirchhoff_desc *d = &st->kir_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t nt = d->n_traces, ns = d->n_samples;
    const size_t sy = nx, sz = (size_t)nx * ny;
    const float *tr = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *spos = (const float *)st->in_buf[VS_BASE][1].contents;
    const float *rpos = (const float *)st->in_buf[VS_BASE][2].contents;
    const float *vrms = (const float *)st->in_buf[VS_BASE][3].contents;
    const double inv_dt = 1.0 / (double)d->dt;
    const double u_max = (double)(ns - 1u);
    const double ap_max = (double)d->aperture_max;
    const double ap_tap = (double)d->aperture_taper;
    const double ap_max2 = ap_max * ap_max, ap_tap2 = ap_tap * ap_tap;
    const double inv_ap = ap_max > ap_tap ? (GV_PI / (ap_max - ap_tap)) : 0.0;
    const double r_min = (double)d->r_min;

    for (uint32_t z = 0u; z < nz; z++) {
        double pz = (double)d->oz + (double)z * (double)d->dz;
        for (uint32_t y = 0u; y < ny; y++) {
            double py = (double)d->oy + (double)y * (double)d->dy;
            size_t row = (size_t)z * sz + (size_t)y * sy;
            for (uint32_t x = 0u; x < nx; x++) {
                size_t id = row + x;
                double px = (double)d->ox + (double)x * (double)d->dx;
                double inv_v = 1.0 / (double)vrms[id];
                double acc = 0.0;
                for (uint32_t m = 0u; m < nt; m++) {
                    double sx = (double)spos[3u * m], sy_p = (double)spos[3u * m + 1u],
                           sz_p = (double)spos[3u * m + 2u];
                    double rx = (double)rpos[3u * m], ry = (double)rpos[3u * m + 1u],
                           rz = (double)rpos[3u * m + 2u];
                    double taper = 1.0;
                    if (ap_max > 0.0) {
                        double dmx = px - 0.5 * (sx + rx);
                        double dmy = py - 0.5 * (sy_p + ry);
                        double h2 = dmx * dmx + dmy * dmy;
                        if (h2 >= ap_max2) continue;
                        if (h2 > ap_tap2) {
                            taper = 0.5 * (1.0 + cos((sqrt(h2) - ap_tap) * inv_ap));
                        }
                    }
                    double dxs = px - sx, dys = py - sy_p, dzs = pz - sz_p;
                    double dxr = px - rx, dyr = py - ry, dzr = pz - rz;
                    double rs = sqrt(dxs * dxs + dys * dys + dzs * dzs);
                    double rr = sqrt(dxr * dxr + dyr * dyr + dzr * dzr);
                    double u = ((rs + rr) * inv_v - (double)d->t0) * inv_dt;
                    if (u < 0.0 || u > u_max) continue;
                    uint32_t k0 = (uint32_t)u;
                    double val;
                    if (k0 + 1u >= ns) {
                        val = (double)tr[(size_t)m * ns + (ns - 1u)];
                    } else {
                        double f = u - (double)k0;
                        val = (1.0 - f) * (double)tr[(size_t)m * ns + k0] +
                              f * (double)tr[(size_t)m * ns + k0 + 1u];
                    }
                    double rsc = rs > r_min ? rs : r_min;
                    double rrc = rr > r_min ? rr : r_min;
                    double ob = 0.5 * ((dzs > 0.0 ? dzs : 0.0) / rsc +
                                       (dzr > 0.0 ? dzr : 0.0) / rrc);
                    double w = taper * ob / (rsc * rrc);
                    acc += w * val;
                }
                img_out[id] = acc;
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD, Accelerate (vDSP / vForce), and Seq CPU Baselines
// ---------------------------------------------------------------------------

static inline float fd8_f(const float *base, ptrdiff_t stride, int32_t idx,
                          int32_t n)
{
    float v0 = base[(ptrdiff_t)idx * stride];
    float xm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    float xp1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float xm2 = idx >= 2 ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0f;
    float xp2 = idx + 2 < n ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0f;
    float xm3 = idx >= 3 ? base[(ptrdiff_t)(idx - 3) * stride] : 0.0f;
    float xp3 = idx + 3 < n ? base[(ptrdiff_t)(idx + 3) * stride] : 0.0f;
    float xm4 = idx >= 4 ? base[(ptrdiff_t)(idx - 4) * stride] : 0.0f;
    float xp4 = idx + 4 < n ? base[(ptrdiff_t)(idx + 4) * stride] : 0.0f;
    return (float)GV_FD8_C0 * v0 + (float)GV_FD8_C1 * (xm1 + xp1) +
           (float)GV_FD8_C2 * (xm2 + xp2) + (float)GV_FD8_C3 * (xm3 + xp3) +
           (float)GV_FD8_C4 * (xm4 + xp4);
}

static inline float stag4_fwd_f(const float *base, ptrdiff_t stride,
                                int32_t idx, int32_t n)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float f1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float f2 = idx + 2 < n ? base[(ptrdiff_t)(idx + 2) * stride] : 0.0f;
    float fm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    return (float)GV_STAG4_D1 * (f1 - f0) + (float)GV_STAG4_D2 * (f2 - fm1);
}

static inline float stag4_bwd_f(const float *base, ptrdiff_t stride,
                                int32_t idx, int32_t n)
{
    float f0 = base[(ptrdiff_t)idx * stride];
    float fm1 = idx >= 1 ? base[(ptrdiff_t)(idx - 1) * stride] : 0.0f;
    float f1 = idx + 1 < n ? base[(ptrdiff_t)(idx + 1) * stride] : 0.0f;
    float fm2 = idx >= 2 ? base[(ptrdiff_t)(idx - 2) * stride] : 0.0f;
    return (float)GV_STAG4_D1 * (f0 - fm1) + (float)GV_STAG4_D2 * (f1 - fm2);
}

static inline float harmonic4_f(float a, float b, float c, float d)
{
    float mn = a;
    if (b < mn) mn = b;
    if (c < mn) mn = c;
    if (d < mn) mn = d;
    if (mn <= 0.0f) return 0.0f;
    return (4.0f * mn) / ((mn / a) + (mn / b) + (mn / c) + (mn / d));
}

static void ac_psi_zrange_f(uint32_t nx, uint32_t ny, uint32_t nz,
                            float idx, float idy, float idz, const float *uc,
                            const gv_cpml_layout *L, const gv_cpml_1d *C,
                            float *cpml, uint32_t z0, uint32_t z1)
{
    const size_t sy = nx, sz = (size_t)nx * ny;
    if (C->px > 0u) {
        const uint32_t px = C->px;
        const size_t w = (size_t)2u * px;
        const float *bh = C->cx, *ch = C->cx + w;
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                const float *ur = uc + z * sz + y * sy;
                float *pr = cpml + L->x_off + ((size_t)z * ny + y) * w;
                for (uint32_t k = 0u; k < px; k++) {
                    pr[k] = bh[k] * pr[k] + ch[k] * ((ur[k + 1u] - ur[k]) * idx);
                }
                uint32_t hb = nx - px;
                for (uint32_t k = 0u; k < px; k++) {
                    uint32_t i = hb + k;
                    pr[px + k] = bh[px + k] * pr[px + k] +
                                 ch[px + k] * ((ur[i] - ur[i - 1u]) * idx);
                }
            }
        }
    }
    if (C->py > 0u) {
        const uint32_t py = C->py;
        const size_t h2 = (size_t)2u * py;
        const float *bh = C->cy, *ch = C->cy + h2;
        for (uint32_t z = z0; z < z1; z++) {
            const float *uz = uc + z * sz;
            float *pz_p = cpml + L->y_off + (size_t)z * h2 * sy;
            for (uint32_t k = 0u; k < py; k++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    pz_p[k * sy + x] = bh[k] * pz_p[k * sy + x] +
                                       ch[k] * ((uz[(k + 1u) * sy + x] - uz[k * sy + x]) * idy);
                }
            }
            uint32_t hb = ny - py;
            for (uint32_t k = 0u; k < py; k++) {
                uint32_t y = hb + k;
                for (uint32_t x = 0u; x < nx; x++) {
                    pz_p[(py + k) * sy + x] =
                        bh[py + k] * pz_p[(py + k) * sy + x] +
                        ch[py + k] * ((uz[y * sy + x] - uz[(y - 1u) * sy + x]) * idy);
                }
            }
        }
    }
    if (C->pz > 0u) {
        const uint32_t pz = C->pz;
        const size_t d2 = (size_t)2u * pz;
        const float *bh = C->cz, *ch = C->cz + d2;
        float *psiz = cpml + L->z_off;
        uint32_t hb = nz - pz;
        for (uint32_t z = z0; z < z1; z++) {
            if (z < pz) {
                for (size_t xy = 0u; xy < sz; xy++) {
                    psiz[z * sz + xy] = bh[z] * psiz[z * sz + xy] +
                                        ch[z] * ((uc[(z + 1u) * sz + xy] - uc[z * sz + xy]) * idz);
                }
            } else if (z >= hb) {
                uint32_t sl = pz + (z - hb);
                for (size_t xy = 0u; xy < sz; xy++) {
                    psiz[sl * sz + xy] = bh[sl] * psiz[sl * sz + xy] +
                                         ch[sl] * ((uc[z * sz + xy] - uc[(z - 1u) * sz + xy]) * idz);
                }
            }
        }
    }
}

static void ac_step_zrange_f(uint32_t nx, uint32_t ny, uint32_t nz,
                             float idx, float idy, float idz, float dt2,
                             const float *vp, const float *uc, float *up,
                             const gv_cpml_layout *L, const gv_cpml_1d *C,
                             float *cpml, uint32_t z0, uint32_t z1,
                             int use_vdsp, float *row_tmp)
{
    const size_t sy = nx, sz = (size_t)nx * ny;
    const float idx2 = idx * idx, idy2 = idy * idy, idz2 = idz * idz;
    const uint32_t px = C->px, py = C->py, pz = C->pz;
    const float c0 = (float)GV_FD8_C0, c1 = (float)GV_FD8_C1,
                c2 = (float)GV_FD8_C2, c3 = (float)GV_FD8_C3,
                c4 = (float)GV_FD8_C4;
    const uint32_t xf0 = px > 4u ? px : 4u;
    const uint32_t xf1 = nx > 4u + px ? (nx - (px > 4u ? px : 4u)) : xf0;

    for (uint32_t z = z0; z < z1; z++) {
        int z_fast = (z >= 4u && z + 4u < nz && !(pz > 0u && (z < pz || z >= nz - pz)));
        for (uint32_t y = 0u; y < ny; y++) {
            int y_fast = (y >= 4u && y + 4u < ny && !(py > 0u && (y < py || y >= ny - py)));
            size_t row = (size_t)z * sz + (size_t)y * sy;
            const float *ucr = uc + row;
            float *upr = up + row;
            const float *vpr = vp + row;
            int do_vdsp = (use_vdsp && z_fast && y_fast && xf0 < xf1 && row_tmp != NULL);
            uint32_t x_pre = do_vdsp ? xf0 : nx;

            for (uint32_t x = 0u; x < x_pre; x++) {
                float dxx = fd8_f(ucr, 1, (int32_t)x, (int32_t)nx) * idx2;
                float dyy = fd8_f(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)ny) * idy2;
                float dzz = fd8_f(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)nz) * idz2;
                if (cpml != NULL) {
                    if (px > 0u && (x < px || x >= nx - px)) {
                        size_t w = (size_t)2u * px;
                        float *psix = cpml + L->x_off + ((size_t)z * ny + y) * w;
                        float *zetax = psix + L->x_plane;
                        const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                        uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                        float dpsi = x < px
                            ? (psix[x] - (x > 0u ? psix[x - 1u] : 0.0f)) * idx
                            : (((x - (nx - px) + 1u < px) ? psix[sl + 1u] : 0.0f) - psix[sl]) * idx;
                        float wx = dxx + dpsi;
                        float zt = be[sl] * zetax[sl] + ce[sl] * wx;
                        zetax[sl] = zt;
                        dxx = wx + zt;
                    }
                    if (py > 0u && (y < py || y >= ny - py)) {
                        size_t h2 = (size_t)2u * py;
                        float *psiy = cpml + L->y_off + (size_t)z * h2 * sy;
                        float *zetay = psiy + L->y_plane;
                        const float *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                        uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                        float dpsi = y < py
                            ? (psiy[y * sy + x] - (y > 0u ? psiy[(y - 1u) * sy + x] : 0.0f)) * idy
                            : (((y - (ny - py) + 1u < py) ? psiy[(sl + 1u) * sy + x] : 0.0f) -
                               psiy[sl * sy + x]) * idy;
                        float wy = dyy + dpsi;
                        float zt = be[sl] * zetay[sl * sy + x] + ce[sl] * wy;
                        zetay[sl * sy + x] = zt;
                        dyy = wy + zt;
                    }
                    if (pz > 0u && (z < pz || z >= nz - pz)) {
                        size_t d2 = (size_t)2u * pz;
                        float *psiz = cpml + L->z_off;
                        float *zetaz = psiz + L->z_plane;
                        const float *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                        size_t xy = (size_t)y * sy + x;
                        uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                        float dpsi = z < pz
                            ? (psiz[z * sz + xy] - (z > 0u ? psiz[(z - 1u) * sz + xy] : 0.0f)) * idz
                            : (((z - (nz - pz) + 1u < pz) ? psiz[(sl + 1u) * sz + xy] : 0.0f) -
                               psiz[sl * sz + xy]) * idz;
                        float wz = dzz + dpsi;
                        float zt = be[sl] * zetaz[sl * sz + xy] + ce[sl] * wz;
                        zetaz[sl * sz + xy] = zt;
                        dzz = wz + zt;
                    }
                }
                float v = vpr[x];
                upr[x] = 2.0f * ucr[x] - upr[x] + (dt2 * v * v) * (dxx + dyy + dzz);
            }
            if (!do_vdsp) continue;

            // Interior row accelerated with Accelerate vDSP vector kernels.
            const vDSP_Length len = (vDSP_Length)(xf1 - xf0);
            float *lap = row_tmp;
            float *tbuf = row_tmp + nx;
            const float *cbase = ucr + xf0;
            float s0 = c0 * (idx2 + idy2 + idz2);
            vDSP_vsmul(cbase, 1, &s0, lap, 1, len);
            const float sx[4] = {c1 * idx2, c2 * idx2, c3 * idx2, c4 * idx2};
            const float syc[4] = {c1 * idy2, c2 * idy2, c3 * idy2, c4 * idy2};
            const float szc[4] = {c1 * idz2, c2 * idz2, c3 * idz2, c4 * idz2};
            for (int k = 1; k <= 4; k++) {
                vDSP_vadd(cbase - k, 1, cbase + k, 1, tbuf, 1, len);
                vDSP_vsma(tbuf, 1, &sx[k - 1], lap, 1, lap, 1, len);
                vDSP_vadd(cbase - (ptrdiff_t)k * (ptrdiff_t)sy, 1,
                          cbase + (ptrdiff_t)k * (ptrdiff_t)sy, 1, tbuf, 1, len);
                vDSP_vsma(tbuf, 1, &syc[k - 1], lap, 1, lap, 1, len);
                vDSP_vadd(cbase - (ptrdiff_t)k * (ptrdiff_t)sz, 1,
                          cbase + (ptrdiff_t)k * (ptrdiff_t)sz, 1, tbuf, 1, len);
                vDSP_vsma(tbuf, 1, &szc[k - 1], lap, 1, lap, 1, len);
            }
            vDSP_vmul(vpr + xf0, 1, vpr + xf0, 1, tbuf, 1, len);
            vDSP_vsmul(tbuf, 1, &dt2, tbuf, 1, len);
            vDSP_vmul(tbuf, 1, lap, 1, lap, 1, len);
            const float two = 2.0f;
            // u_next = 2*uc - up + dt2*vp^2*lap
            vDSP_vsub(upr + xf0, 1, lap, 1, tbuf, 1, len); // lap - up
            vDSP_vsma(cbase, 1, &two, tbuf, 1, upr + xf0, 1, len);

            for (uint32_t x = xf1; x < nx; x++) {
                float dxx = fd8_f(ucr, 1, (int32_t)x, (int32_t)nx) * idx2;
                float dyy = fd8_f(uc + z * sz + x, (ptrdiff_t)sy, (int32_t)y, (int32_t)ny) * idy2;
                float dzz = fd8_f(uc + y * sy + x, (ptrdiff_t)sz, (int32_t)z, (int32_t)nz) * idz2;
                if (cpml != NULL && px > 0u && x >= nx - px) {
                    size_t w = (size_t)2u * px;
                    float *psix = cpml + L->x_off + ((size_t)z * ny + y) * w;
                    float *zetax = psix + L->x_plane;
                    const float *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                    uint32_t k = x - (nx - px);
                    uint32_t sl = px + k;
                    float dpsi = ((k + 1u < px ? psix[sl + 1u] : 0.0f) - psix[sl]) * idx;
                    float wx = dxx + dpsi;
                    float zt = be[sl] * zetax[sl] + ce[sl] * wx;
                    zetax[sl] = zt;
                    dxx = wx + zt;
                }
                float v = vpr[x];
                upr[x] = 2.0f * ucr[x] - upr[x] + (dt2 * v * v) * (dxx + dyy + dzz);
            }
        }
    }
}

static void base_acoustic_gcd(gv_state *st, int use_vdsp)
{
    const bm_geo_acoustic_desc *d = &st->ac_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt2 = d->dt * d->dt;
    const float src_sc = dt2 / (d->dx * d->dy * d->dz);
    const float *vp = (const float *)st->in_buf[VS_BASE][0].contents;
    const uint32_t *sxyz = (const uint32_t *)st->in_buf[VS_BASE][1].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][2].contents;
    float *up_all = (float *)st->out_buf[VS_BASE][0].contents;
    float *uc_all = (float *)st->out_buf[VS_BASE][1].contents;
    float *cpml_all = st->cpml_L.shot_floats > 0u
                          ? (float *)st->out_buf[VS_BASE][2].contents
                          : NULL;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    float *scratch = st->cpu_scratch;

    for (uint32_t sh = 0u; sh < d->n_shots; sh++) {
        float *up = up_all + (size_t)sh * nc;
        float *uc = uc_all + (size_t)sh * nc;
        float *cpml = cpml_all ? (cpml_all + (size_t)sh * L->shot_floats) : NULL;
        const size_t sid = (size_t)sxyz[3u * sh + 2u] * sz +
                           (size_t)sxyz[3u * sh + 1u] * sy + sxyz[3u * sh];
        for (uint32_t step = 0u; step < d->n_steps; step++) {
            if (cpml != NULL) {
                dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
                    uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
                    uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
                    if (z0 < z1) {
                        ac_psi_zrange_f(nx, ny, nz, idx, idy, idz, uc, L, C,
                                        cpml, z0, z1);
                    }
                });
            }
            dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
                uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
                uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
                if (z0 < z1) {
                    float *rt = use_vdsp ? (scratch + p * (size_t)2u * nx) : NULL;
                    ac_step_zrange_f(nx, ny, nz, idx, idy, idz, dt2, vp, uc, up,
                                     L, C, cpml, z0, z1, use_vdsp, rt);
                }
            });
            up[sid] += src_sc * swav[(size_t)sh * d->n_steps + step];
            float *tmp = up; up = uc; uc = tmp;
        }
        if ((d->n_steps & 1u) != 0u) {
            float *dp = up_all + (size_t)sh * nc;
            float *dc = uc_all + (size_t)sh * nc;
            for (size_t i = 0u; i < nc; i++) {
                float t = dp[i]; dp[i] = dc[i]; dc[i] = t;
            }
        }
    }
}

static void base_elastic_gcd(gv_state *st)
{
    const bm_geo_elastic_desc *d = &st->el_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt = d->dt;
    const float src_sc = dt / (d->dx * d->dy * d->dz);
    const float *media = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    const float *lam = media, *mu = media + nc, *buoy = media + 2u * nc;
    float *vel = (float *)st->out_buf[VS_BASE][0].contents;
    float *str = (float *)st->out_buf[VS_BASE][1].contents;
    float *cpml = st->cpml_L.shot_floats > 0u
                      ? (float *)st->out_buf[VS_BASE][2].contents
                      : NULL;
    float *vx = vel, *vy = vel + nc, *vz = vel + 2u * nc;
    float *sxx = str, *syy = str + nc, *szz = str + 2u * nc;
    float *sxy = str + 3u * nc, *sxz = str + 4u * nc, *syz = str + 5u * nc;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;
    const size_t s_id = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
            uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
            uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
            for (uint32_t z = z0; z < z1; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t id = row + x;
                        float dsxx_dx = stag4_fwd_f(sxx + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dsxy_dx = stag4_bwd_f(sxy + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dsxz_dx = stag4_bwd_f(sxz + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dsxy_dy = stag4_bwd_f(sxy + z * sz + x, (ptrdiff_t)sy,
                                                    (int32_t)y, (int32_t)ny) * idy;
                        float dsyy_dy = stag4_fwd_f(syy + z * sz + x, (ptrdiff_t)sy,
                                                    (int32_t)y, (int32_t)ny) * idy;
                        float dsyz_dy = stag4_bwd_f(syz + z * sz + x, (ptrdiff_t)sy,
                                                    (int32_t)y, (int32_t)ny) * idy;
                        float dsxz_dz = stag4_bwd_f(sxz + y * sy + x, (ptrdiff_t)sz,
                                                    (int32_t)z, (int32_t)nz) * idz;
                        float dsyz_dz = stag4_bwd_f(syz + y * sy + x, (ptrdiff_t)sz,
                                                    (int32_t)z, (int32_t)nz) * idz;
                        float dszz_dz = stag4_fwd_f(szz + y * sy + x, (ptrdiff_t)sz,
                                                    (int32_t)z, (int32_t)nz) * idz;
                        if (cpml != NULL) {
                            if (px > 0u && (x < px || x >= nx - px)) {
                                size_t w = (size_t)2u * px;
                                uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                                size_t off = ((size_t)z * ny + y) * w + sl;
                                float *p0 = cpml + L->x_off + off;
                                float *p1 = p0 + L->x_plane, *p2 = p1 + L->x_plane;
                                const float *bh = C->cx, *ch = C->cx + w,
                                            *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                                *p0 = bh[sl] * (*p0) + ch[sl] * dsxx_dx;
                                *p1 = be[sl] * (*p1) + ce[sl] * dsxy_dx;
                                *p2 = be[sl] * (*p2) + ce[sl] * dsxz_dx;
                                dsxx_dx += *p0; dsxy_dx += *p1; dsxz_dx += *p2;
                            }
                            if (py > 0u && (y < py || y >= ny - py)) {
                                size_t h2 = (size_t)2u * py;
                                uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                                size_t off = ((size_t)z * h2 + sl) * sy + x;
                                float *p0 = cpml + L->y_off + off;
                                float *p1 = p0 + L->y_plane, *p2 = p1 + L->y_plane;
                                const float *bh = C->cy, *ch = C->cy + h2,
                                            *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                                *p0 = be[sl] * (*p0) + ce[sl] * dsxy_dy;
                                *p1 = bh[sl] * (*p1) + ch[sl] * dsyy_dy;
                                *p2 = be[sl] * (*p2) + ce[sl] * dsyz_dy;
                                dsxy_dy += *p0; dsyy_dy += *p1; dsyz_dy += *p2;
                            }
                            if (pz > 0u && (z < pz || z >= nz - pz)) {
                                size_t d2 = (size_t)2u * pz;
                                uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                                size_t off = (size_t)sl * sz + (size_t)y * sy + x;
                                float *p0 = cpml + L->z_off + off;
                                float *p1 = p0 + L->z_plane, *p2 = p1 + L->z_plane;
                                const float *bh = C->cz, *ch = C->cz + d2,
                                            *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                                *p0 = be[sl] * (*p0) + ce[sl] * dsxz_dz;
                                *p1 = be[sl] * (*p1) + ce[sl] * dsyz_dz;
                                *p2 = bh[sl] * (*p2) + ch[sl] * dszz_dz;
                                dsxz_dz += *p0; dsyz_dz += *p1; dszz_dz += *p2;
                            }
                        }
                        float b0 = buoy[id];
                        float bx = 0.5f * (b0 + (x + 1u < nx ? buoy[id + 1u] : b0));
                        float by = 0.5f * (b0 + (y + 1u < ny ? buoy[id + sy] : b0));
                        float bz = 0.5f * (b0 + (z + 1u < nz ? buoy[id + sz] : b0));
                        vx[id] += dt * bx * (dsxx_dx + dsxy_dy + dsxz_dz);
                        vy[id] += dt * by * (dsxy_dx + dsyy_dy + dsyz_dz);
                        vz[id] += dt * bz * (dsxz_dx + dsyz_dy + dszz_dz);
                    }
                }
            }
        });
        dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
            uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
            uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
            for (uint32_t z = z0; z < z1; z++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t id = row + x;
                        float dvx_dx = stag4_bwd_f(vx + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dvy_dx = stag4_fwd_f(vy + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dvz_dx = stag4_fwd_f(vz + row, 1, (int32_t)x, (int32_t)nx) * idx;
                        float dvx_dy = stag4_fwd_f(vx + z * sz + x, (ptrdiff_t)sy,
                                                   (int32_t)y, (int32_t)ny) * idy;
                        float dvy_dy = stag4_bwd_f(vy + z * sz + x, (ptrdiff_t)sy,
                                                   (int32_t)y, (int32_t)ny) * idy;
                        float dvz_dy = stag4_fwd_f(vz + z * sz + x, (ptrdiff_t)sy,
                                                   (int32_t)y, (int32_t)ny) * idy;
                        float dvx_dz = stag4_fwd_f(vx + y * sy + x, (ptrdiff_t)sz,
                                                   (int32_t)z, (int32_t)nz) * idz;
                        float dvy_dz = stag4_fwd_f(vy + y * sy + x, (ptrdiff_t)sz,
                                                   (int32_t)z, (int32_t)nz) * idz;
                        float dvz_dz = stag4_bwd_f(vz + y * sy + x, (ptrdiff_t)sz,
                                                   (int32_t)z, (int32_t)nz) * idz;
                        if (cpml != NULL) {
                            if (px > 0u && (x < px || x >= nx - px)) {
                                size_t w = (size_t)2u * px;
                                uint32_t sl = x < px ? x : (px + (x - (nx - px)));
                                size_t off = ((size_t)z * ny + y) * w + sl;
                                float *p3 = cpml + L->x_off + 3u * L->x_plane + off;
                                float *p4 = p3 + L->x_plane, *p5 = p4 + L->x_plane;
                                const float *bh = C->cx, *ch = C->cx + w,
                                            *be = C->cx + 2u * w, *ce = C->cx + 3u * w;
                                *p3 = be[sl] * (*p3) + ce[sl] * dvx_dx;
                                *p4 = bh[sl] * (*p4) + ch[sl] * dvy_dx;
                                *p5 = bh[sl] * (*p5) + ch[sl] * dvz_dx;
                                dvx_dx += *p3; dvy_dx += *p4; dvz_dx += *p5;
                            }
                            if (py > 0u && (y < py || y >= ny - py)) {
                                size_t h2 = (size_t)2u * py;
                                uint32_t sl = y < py ? y : (py + (y - (ny - py)));
                                size_t off = ((size_t)z * h2 + sl) * sy + x;
                                float *p3 = cpml + L->y_off + 3u * L->y_plane + off;
                                float *p4 = p3 + L->y_plane, *p5 = p4 + L->y_plane;
                                const float *bh = C->cy, *ch = C->cy + h2,
                                            *be = C->cy + 2u * h2, *ce = C->cy + 3u * h2;
                                *p3 = bh[sl] * (*p3) + ch[sl] * dvx_dy;
                                *p4 = be[sl] * (*p4) + ce[sl] * dvy_dy;
                                *p5 = bh[sl] * (*p5) + ch[sl] * dvz_dy;
                                dvx_dy += *p3; dvy_dy += *p4; dvz_dy += *p5;
                            }
                            if (pz > 0u && (z < pz || z >= nz - pz)) {
                                size_t d2 = (size_t)2u * pz;
                                uint32_t sl = z < pz ? z : (pz + (z - (nz - pz)));
                                size_t off = (size_t)sl * sz + (size_t)y * sy + x;
                                float *p3 = cpml + L->z_off + 3u * L->z_plane + off;
                                float *p4 = p3 + L->z_plane, *p5 = p4 + L->z_plane;
                                const float *bh = C->cz, *ch = C->cz + d2,
                                            *be = C->cz + 2u * d2, *ce = C->cz + 3u * d2;
                                *p3 = bh[sl] * (*p3) + ch[sl] * dvx_dz;
                                *p4 = bh[sl] * (*p4) + ch[sl] * dvy_dz;
                                *p5 = be[sl] * (*p5) + ce[sl] * dvz_dz;
                                dvx_dz += *p3; dvy_dz += *p4; dvz_dz += *p5;
                            }
                        }
                        float l0 = lam[id], m0 = mu[id], l2m = l0 + 2.0f * m0;
                        sxx[id] += dt * (l2m * dvx_dx + l0 * (dvy_dy + dvz_dz));
                        syy[id] += dt * (l2m * dvy_dy + l0 * (dvx_dx + dvz_dz));
                        szz[id] += dt * (l2m * dvz_dz + l0 * (dvx_dx + dvy_dy));
                        uint32_t xp = x + 1u < nx ? x + 1u : x;
                        uint32_t yp = y + 1u < ny ? y + 1u : y;
                        uint32_t zp = z + 1u < nz ? z + 1u : z;
                        float m_x = mu[z * sz + y * sy + xp];
                        float m_y = mu[z * sz + yp * sy + x];
                        float m_xy = mu[z * sz + yp * sy + xp];
                        float m_z = mu[zp * sz + y * sy + x];
                        float m_xz = mu[zp * sz + y * sy + xp];
                        float m_yz = mu[zp * sz + yp * sy + x];
                        sxy[id] += dt * harmonic4_f(m0, m_x, m_y, m_xy) * (dvx_dy + dvy_dx);
                        sxz[id] += dt * harmonic4_f(m0, m_x, m_z, m_xz) * (dvx_dz + dvz_dx);
                        syz[id] += dt * harmonic4_f(m0, m_y, m_z, m_yz) * (dvy_dz + dvz_dy);
                    }
                }
            }
        });
        float m = src_sc * swav[step];
        sxx[s_id] += m;
        syy[s_id] += m;
        szz[s_id] += m;
    }
}

static void base_rtm_gcd(gv_state *st)
{
    const bm_geo_rtm_desc *d = &st->rtm_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt2 = d->dt * d->dt;
    const float src_sc = dt2 / (d->dx * d->dy * d->dz);
    const float *vp = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    const uint32_t *rxyz = (const uint32_t *)st->in_buf[VS_BASE][2].contents;
    const float *rdata = (const float *)st->in_buf[VS_BASE][3].contents;
    float *img = (float *)st->out_buf[VS_BASE][0].contents;
    float *ill = (float *)st->out_buf[VS_BASE][1].contents;
    const gv_cpml_layout *L = &st->cpml_L;
    const gv_cpml_1d *C = &st->cpml_1d;

    // Preallocated scratch layout: [hist: n_steps*nc][fp: nc][fc: nc][rp: nc][rc: nc][cpml]
    float *hist = st->cpu_scratch;
    float *fp = hist + (size_t)d->n_steps * nc;
    float *fc = fp + nc;
    float *rp = fc + nc;
    float *rc = rp + nc;
    float *cpml = L->shot_floats > 0u ? (rc + nc) : NULL;
    memset(fp, 0, nc * sizeof(float));
    memset(fc, 0, nc * sizeof(float));
    memset(rp, 0, nc * sizeof(float));
    memset(rc, 0, nc * sizeof(float));
    if (cpml != NULL) memset(cpml, 0, L->shot_floats * sizeof(float));

    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    const size_t sid = (size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x;
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        if (cpml != NULL) {
            dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
                uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
                uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
                if (z0 < z1) ac_psi_zrange_f(nx, ny, nz, idx, idy, idz, fc, L, C, cpml, z0, z1);
            });
        }
        dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
            uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
            uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
            if (z0 < z1) ac_step_zrange_f(nx, ny, nz, idx, idy, idz, dt2, vp, fc, fp, L, C, cpml, z0, z1, 0, NULL);
        });
        fp[sid] += src_sc * swav[t];
        float *tmp = fp; fp = fc; fc = tmp;
        memcpy(hist + (size_t)t * nc, fc, nc * sizeof(float));
    }

    memset(img, 0, nc * sizeof(float));
    memset(ill, 0, nc * sizeof(float));
    if (cpml != NULL) memset(cpml, 0, L->shot_floats * sizeof(float));

    for (uint32_t k = d->n_steps; k-- > 0u;) {
        if (cpml != NULL) {
            dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
                uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
                uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
                if (z0 < z1) ac_psi_zrange_f(nx, ny, nz, idx, idy, idz, rc, L, C, cpml, z0, z1);
            });
        }
        dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
            uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
            uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
            if (z0 < z1) ac_step_zrange_f(nx, ny, nz, idx, idy, idz, dt2, vp, rc, rp, L, C, cpml, z0, z1, 0, NULL);
        });
        for (uint32_t r = 0u; r < d->n_rec; r++) {
            size_t ri = (size_t)rxyz[3u * r + 2u] * sz +
                        (size_t)rxyz[3u * r + 1u] * sy + rxyz[3u * r];
            float v = vp[ri];
            rp[ri] += (dt2 * v * v) * rdata[(size_t)r * d->n_steps + k];
        }
        float *tmp = rp; rp = rc; rc = tmp;
        const float *sh = hist + (size_t)k * nc;
        const uint32_t zspan = nz - 2u * pz;
        dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
            uint32_t z0 = pz + (uint32_t)((uint64_t)zspan * p / GV_GCD_PARTS);
            uint32_t z1 = pz + (uint32_t)((uint64_t)zspan * (p + 1u) / GV_GCD_PARTS);
            for (uint32_t z = z0; z < z1; z++) {
                for (uint32_t y = py; y < ny - py; y++) {
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (uint32_t x = px; x < nx - px; x++) {
                        size_t id = row + x;
                        float s = sh[id];
                        img[id] += s * rc[id];
                        ill[id] += s * s;
                    }
                }
            }
        });
    }
    const float eps = d->illum_eps;
    const uint32_t zspan = nz - 2u * pz;
    dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
        uint32_t z0 = pz + (uint32_t)((uint64_t)zspan * p / GV_GCD_PARTS);
        uint32_t z1 = pz + (uint32_t)((uint64_t)zspan * (p + 1u) / GV_GCD_PARTS);
        for (uint32_t z = z0; z < z1; z++) {
            for (uint32_t y = py; y < ny - py; y++) {
                size_t row = (size_t)z * sz + (size_t)y * sy;
                for (uint32_t x = px; x < nx - px; x++) {
                    size_t id = row + x;
                    img[id] /= (ill[id] + eps);
                }
            }
        }
    });
}

static inline float eik_solve_f(float tx, float ty, float tz, float wx,
                                float wy, float wz, float s2)
{
    float a0 = tx, w0 = wx, a1 = ty, w1 = wy, a2 = tz, w2 = wz;
    if (a0 > a1) { float t = a0; a0 = a1; a1 = t; t = w0; w0 = w1; w1 = t; }
    if (a1 > a2) { float t = a1; a1 = a2; a2 = t; t = w1; w1 = w2; w2 = t; }
    if (a0 > a1) { float t = a0; a0 = a1; a1 = t; t = w0; w0 = w1; w1 = t; }
    if (a0 >= GV_EIK_INF * 0.5f) return GV_EIK_INF;
    float cand = a0 + sqrtf(s2 / w0);
    if (cand <= a1 || a1 >= GV_EIK_INF * 0.5f) return cand;
    float d1 = a1 - a0;
    float B = w0 + w1;
    float rad = B * s2 - w0 * w1 * d1 * d1;
    if (rad >= 0.0f) {
        float c2 = a0 + (w1 * d1 + sqrtf(rad)) / B;
        if (c2 >= a1) cand = c2;
    }
    if (cand <= a2 || a2 >= GV_EIK_INF * 0.5f) return cand;
    float d2 = a2 - a0;
    float A = w0 + w1 + w2;
    float b = w1 * d1 + w2 * d2;
    float c = w1 * d1 * d1 + w2 * d2 * d2 - s2;
    float disc = b * b - A * c;
    if (disc >= 0.0f) {
        float c3 = a0 + (b + sqrtf(disc)) / A;
        if (c3 >= a2) cand = c3;
    }
    return cand;
}

static float eik_sweep_blk_f(const bm_geo_eikonal_desc *d, const float *slw,
                             const uint8_t *pin, float *T, uint32_t bx0,
                             uint32_t by0, uint32_t bz0, uint32_t bsz, int sx,
                             int sy_d, int sz_d, float wx, float wy, float wz)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sy = nx, sz = (size_t)nx * ny;
    uint32_t x1 = bx0 + bsz < nx ? bx0 + bsz : nx;
    uint32_t y1 = by0 + bsz < ny ? by0 + bsz : ny;
    uint32_t z1 = bz0 + bsz < nz ? bz0 + bsz : nz;
    int32_t zs = sz_d > 0 ? (int32_t)bz0 : (int32_t)z1 - 1;
    int32_t ze = sz_d > 0 ? (int32_t)z1 : (int32_t)bz0 - 1;
    int32_t ys = sy_d > 0 ? (int32_t)by0 : (int32_t)y1 - 1;
    int32_t ye = sy_d > 0 ? (int32_t)y1 : (int32_t)by0 - 1;
    int32_t xs = sx > 0 ? (int32_t)bx0 : (int32_t)x1 - 1;
    int32_t xe = sx > 0 ? (int32_t)x1 : (int32_t)bx0 - 1;
    float md = 0.0f;
    for (int32_t z = zs; z != ze; z += sz_d) {
        for (int32_t y = ys; y != ye; y += sy_d) {
            size_t row = (size_t)z * sz + (size_t)y * sy;
            for (int32_t x = xs; x != xe; x += sx) {
                size_t id = row + (size_t)x;
                if (pin[id]) continue;
                float tx = GV_EIK_INF, ty = GV_EIK_INF, tz = GV_EIK_INF;
                if (x > 0 && T[id - 1u] < tx) tx = T[id - 1u];
                if (x + 1 < (int32_t)nx && T[id + 1u] < tx) tx = T[id + 1u];
                if (y > 0 && T[id - sy] < ty) ty = T[id - sy];
                if (y + 1 < (int32_t)ny && T[id + sy] < ty) ty = T[id + sy];
                if (z > 0 && T[id - sz] < tz) tz = T[id - sz];
                if (z + 1 < (int32_t)nz && T[id + sz] < tz) tz = T[id + sz];
                float sl = slw[id];
                float cand = eik_solve_f(tx, ty, tz, wx, wy, wz, sl * sl);
                if (cand < T[id]) {
                    float diff = T[id] - cand;
                    if (diff > md) md = diff;
                    T[id] = cand;
                }
            }
        }
    }
    return md;
}

static void base_eikonal_cpu(gv_state *st, int parallel)
{
    const bm_geo_eikonal_desc *d = &st->eik_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float *slw = (const float *)st->in_buf[VS_BASE][0].contents;
    const uint32_t *sxyz = (const uint32_t *)st->in_buf[VS_BASE][1].contents;
    const float *st0 = (const float *)st->in_buf[VS_BASE][2].contents;
    float *T = (float *)st->out_buf[VS_BASE][0].contents;
    uint8_t *pin = st->eik_pinned;
    memset(pin, 0, nc);
    for (size_t i = 0u; i < nc; i++) T[i] = GV_EIK_INF;

    for (uint32_t s = 0u; s < d->n_src; s++) {
        uint32_t sx = sxyz[3u * s], sy_c = sxyz[3u * s + 1u],
                 sz_c = sxyz[3u * s + 2u];
        float t0 = st0[s];
        size_t sid = (size_t)sz_c * sz + (size_t)sy_c * sy + sx;
        if (t0 < T[sid]) T[sid] = t0;
        pin[sid] = 1u;
        if ((d->flags & BM_GEO_EIKONAL_INIT_NEIGHBORHOOD) != 0u) {
            float ss = slw[sid];
            int32_t z0 = sz_c > 0u ? (int32_t)sz_c - 1 : 0;
            int32_t z1 = sz_c + 1u < nz ? (int32_t)sz_c + 1 : (int32_t)sz_c;
            int32_t y0 = sy_c > 0u ? (int32_t)sy_c - 1 : 0;
            int32_t y1 = sy_c + 1u < ny ? (int32_t)sy_c + 1 : (int32_t)sy_c;
            int32_t x0 = sx > 0u ? (int32_t)sx - 1 : 0;
            int32_t x1 = sx + 1u < nx ? (int32_t)sx + 1 : (int32_t)sx;
            for (int32_t z = z0; z <= z1; z++) {
                float dzv = (float)(z - (int32_t)sz_c) * d->dz;
                for (int32_t y = y0; y <= y1; y++) {
                    float dyv = (float)(y - (int32_t)sy_c) * d->dy;
                    for (int32_t x = x0; x <= x1; x++) {
                        if (x == (int32_t)sx && y == (int32_t)sy_c &&
                            z == (int32_t)sz_c) continue;
                        float dxv = (float)(x - (int32_t)sx) * d->dx;
                        size_t nid = (size_t)z * sz + (size_t)y * sy + (size_t)x;
                        float r = sqrtf(dxv * dxv + dyv * dyv + dzv * dzv);
                        float tn = t0 + r * 0.5f * (ss + slw[nid]);
                        if (tn < T[nid]) T[nid] = tn;
                        pin[nid] = 1u;
                    }
                }
            }
        }
    }
    const float wx = 1.0f / (d->dx * d->dx), wy = 1.0f / (d->dy * d->dy),
                wz = 1.0f / (d->dz * d->dz);
    static const int octs[8][3] = {
        {1, 1, 1},  {-1, 1, 1},  {1, -1, 1},  {-1, -1, 1},
        {1, 1, -1}, {-1, 1, -1}, {1, -1, -1}, {-1, -1, -1},
    };
    const uint32_t bsz = 16u;
    const uint32_t nbx = (nx + bsz - 1u) / bsz, nby = (ny + bsz - 1u) / bsz,
                   nbz = (nz + bsz - 1u) / bsz;
    uint32_t big = nx > ny ? nx : ny;
    if (nz > big) big = nz;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    gv_eik_blk *blks = st->eik_blks;

    for (uint32_t it = 0u; it < d->max_iters; it++) {
        float iter_md = 0.0f;
        for (int o = 0; o < 8; o++) {
            int sx = octs[o][0], sy_d = octs[o][1], sz_d = octs[o][2];
            if (!parallel) {
                float md = eik_sweep_blk_f(d, slw, pin, T, 0u, 0u, 0u, big, sx,
                                           sy_d, sz_d, wx, wy, wz);
                if (md > iter_md) iter_md = md;
            } else {
                uint32_t max_p = nbx + nby + nbz - 3u;
                for (uint32_t pl = 0u; pl <= max_p; pl++) {
                    uint32_t cnt = 0u;
                    for (uint32_t bz_i = 0u; bz_i < nbz && bz_i <= pl; bz_i++) {
                        uint32_t rem = pl - bz_i;
                        uint32_t by_lo = rem >= nbx ? (rem - (nbx - 1u)) : 0u;
                        uint32_t by_hi = rem < nby ? rem : (nby - 1u);
                        for (uint32_t by_i = by_lo; by_i <= by_hi; by_i++) {
                            uint32_t bx_i = rem - by_i;
                            uint32_t bx = sx > 0 ? bx_i : (nbx - 1u - bx_i);
                            uint32_t by = sy_d > 0 ? by_i : (nby - 1u - by_i);
                            uint32_t bz = sz_d > 0 ? bz_i : (nbz - 1u - bz_i);
                            blks[cnt++] = (gv_eik_blk){bx, by, bz};
                        }
                    }
                    if (cnt == 0u) continue;
                    float part_md[GV_GCD_PARTS];
                    uint32_t parts = cnt < GV_GCD_PARTS ? cnt : GV_GCD_PARTS;
                    for (uint32_t p = 0u; p < parts; p++) part_md[p] = 0.0f;
                    float *pmd = part_md;
                    dispatch_apply(parts, q, ^(size_t p) {
                        uint32_t b0 = (uint32_t)((uint64_t)cnt * p / parts);
                        uint32_t b1 = (uint32_t)((uint64_t)cnt * (p + 1u) / parts);
                        float lm = 0.0f;
                        for (uint32_t k = b0; k < b1; k++) {
                            float m = eik_sweep_blk_f(
                                d, slw, pin, T, blks[k].bx * bsz,
                                blks[k].by * bsz, blks[k].bz * bsz, bsz, sx,
                                sy_d, sz_d, wx, wy, wz);
                            if (m > lm) lm = m;
                        }
                        pmd[p] = lm;
                    });
                    for (uint32_t p = 0u; p < parts; p++) {
                        if (part_md[p] > iter_md) iter_md = part_md[p];
                    }
                }
            }
        }
        if (iter_md <= d->tol) break;
    }
}

static void base_kirchhoff_gcd(gv_state *st, int use_vforce)
{
    const bm_geo_kirchhoff_desc *d = &st->kir_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t nt = d->n_traces, ns = d->n_samples;
    const size_t sy = nx, sz = (size_t)nx * ny;
    const float *tr = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *spos = (const float *)st->in_buf[VS_BASE][1].contents;
    const float *rpos = (const float *)st->in_buf[VS_BASE][2].contents;
    const float *vrms = (const float *)st->in_buf[VS_BASE][3].contents;
    float *img = (float *)st->out_buf[VS_BASE][0].contents;
    const float inv_dt = 1.0f / d->dt;
    const float u_max = (float)(ns - 1u);
    const float ap_max = d->aperture_max, ap_tap = d->aperture_taper;
    const float ap_max2 = ap_max * ap_max, ap_tap2 = ap_tap * ap_tap;
    const float inv_ap = ap_max > ap_tap ? ((float)GV_PI / (ap_max - ap_tap)) : 0.0f;
    const float r_min = d->r_min;
    float *scratch = st->cpu_scratch;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    dispatch_apply(GV_GCD_PARTS, q, ^(size_t p) {
        uint32_t z0 = (uint32_t)((uint64_t)nz * p / GV_GCD_PARTS);
        uint32_t z1 = (uint32_t)((uint64_t)nz * (p + 1u) / GV_GCD_PARTS);
        if (z0 >= z1) return;
        if (!use_vforce) {
            for (uint32_t z = z0; z < z1; z++) {
                float pz = d->oz + (float)z * d->dz;
                for (uint32_t y = 0u; y < ny; y++) {
                    float py = d->oy + (float)y * d->dy;
                    size_t row = (size_t)z * sz + (size_t)y * sy;
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t id = row + x;
                        float px = d->ox + (float)x * d->dx;
                        float inv_v = 1.0f / vrms[id];
                        float acc = 0.0f;
                        for (uint32_t m = 0u; m < nt; m++) {
                            float sx = spos[3u * m], sy_p = spos[3u * m + 1u],
                                  sz_p = spos[3u * m + 2u];
                            float rx = rpos[3u * m], ry = rpos[3u * m + 1u],
                                  rz = rpos[3u * m + 2u];
                            float taper = 1.0f;
                            if (ap_max > 0.0f) {
                                float dmx = px - 0.5f * (sx + rx);
                                float dmy = py - 0.5f * (sy_p + ry);
                                float h2 = dmx * dmx + dmy * dmy;
                                if (h2 >= ap_max2) continue;
                                if (h2 > ap_tap2) {
                                    taper = 0.5f * (1.0f + cosf((sqrtf(h2) - ap_tap) * inv_ap));
                                }
                            }
                            float dxs = px - sx, dys = py - sy_p, dzs = pz - sz_p;
                            float dxr = px - rx, dyr = py - ry, dzr = pz - rz;
                            float rs = sqrtf(dxs * dxs + dys * dys + dzs * dzs);
                            float rr = sqrtf(dxr * dxr + dyr * dyr + dzr * dzr);
                            float u = ((rs + rr) * inv_v - d->t0) * inv_dt;
                            if (u < 0.0f || u > u_max) continue;
                            uint32_t k0 = (uint32_t)u;
                            float val = (k0 + 1u >= ns)
                                ? tr[(size_t)m * ns + (ns - 1u)]
                                : ((1.0f - (u - (float)k0)) * tr[(size_t)m * ns + k0] +
                                   (u - (float)k0) * tr[(size_t)m * ns + k0 + 1u]);
                            float rsc = rs > r_min ? rs : r_min;
                            float rrc = rr > r_min ? rr : r_min;
                            float ob = 0.5f * ((dzs > 0.0f ? dzs : 0.0f) / rsc +
                                               (dzr > 0.0f ? dzr : 0.0f) / rrc);
                            acc += (taper * ob / (rsc * rrc)) * val;
                        }
                        img[id] = acc;
                    }
                }
            }
            return;
        }
        // Accelerate vForce + vDSP row-vectorized Kirchhoff baseline (zero malloc).
        float *buf = scratch + p * (size_t)5u * nx;
        float *rs_b = buf, *rr_b = buf + nx, *h_b = buf + 2u * nx,
              *inv_v_b = buf + 3u * nx, *acc_b = buf + 4u * nx;
        const int nxi = (int)nx;
        for (uint32_t z = z0; z < z1; z++) {
            float pz = d->oz + (float)z * d->dz;
            for (uint32_t y = 0u; y < ny; y++) {
                float py = d->oy + (float)y * d->dy;
                size_t row = (size_t)z * sz + (size_t)y * sy;
                const float one = 1.0f;
                vDSP_svdiv(&one, vrms + row, 1, inv_v_b, 1, nx);
                memset(acc_b, 0, nx * sizeof(float));
                for (uint32_t m = 0u; m < nt; m++) {
                    float sx = spos[3u * m], sy_p = spos[3u * m + 1u],
                          sz_p = spos[3u * m + 2u];
                    float rx = rpos[3u * m], ry = rpos[3u * m + 1u],
                          rz = rpos[3u * m + 2u];
                    float dys = py - sy_p, dzs = pz - sz_p;
                    float dyr = py - ry, dzr = pz - rz;
                    float ds2 = dys * dys + dzs * dzs;
                    float dr2 = dyr * dyr + dzr * dzr;
                    float mx = 0.5f * (sx + rx), dmy2 = (py - 0.5f * (sy_p + ry));
                    dmy2 *= dmy2;
                    for (uint32_t x = 0u; x < nx; x++) {
                        float px = d->ox + (float)x * d->dx;
                        float dxs = px - sx, dxr = px - rx, dmx = px - mx;
                        rs_b[x] = dxs * dxs + ds2;
                        rr_b[x] = dxr * dxr + dr2;
                        h_b[x] = dmx * dmx + dmy2;
                    }
                    vvsqrtf(rs_b, rs_b, &nxi);
                    vvsqrtf(rr_b, rr_b, &nxi);
                    if (ap_max > 0.0f) vvsqrtf(h_b, h_b, &nxi);
                    const float dzsp = dzs > 0.0f ? dzs : 0.0f;
                    const float dzrp = dzr > 0.0f ? dzr : 0.0f;
                    const float *tm = tr + (size_t)m * ns;
                    for (uint32_t x = 0u; x < nx; x++) {
                        float taper = 1.0f;
                        if (ap_max > 0.0f) {
                            float hm = h_b[x];
                            if (hm >= ap_max) continue;
                            if (hm > ap_tap) {
                                taper = 0.5f * (1.0f + cosf((hm - ap_tap) * inv_ap));
                            }
                        }
                        float rs = rs_b[x], rr = rr_b[x];
                        float u = ((rs + rr) * inv_v_b[x] - d->t0) * inv_dt;
                        if (u < 0.0f || u > u_max) continue;
                        uint32_t k0 = (uint32_t)u;
                        float val = (k0 + 1u >= ns)
                            ? tm[ns - 1u]
                            : ((1.0f - (u - (float)k0)) * tm[k0] +
                               (u - (float)k0) * tm[k0 + 1u]);
                        float rsc = rs > r_min ? rs : r_min;
                        float rrc = rr > r_min ? rr : r_min;
                        float ob = 0.5f * (dzsp / rsc + dzrp / rrc);
                        acc_b[x] += (taper * ob / (rsc * rrc)) * val;
                    }
                }
                memcpy(img + row, acc_b, nx * sizeof(float));
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Apple MPSGraph Baselines (exL1/exL0/L1/L0 + .ev, single MPSCommandBuffer)
// ---------------------------------------------------------------------------

static MPSGraphTensor *mg_const_f32(MPSGraph *g, const float *vals,
                                    size_t count, NSArray<NSNumber *> *shape)
{
    NSData *data = [NSData dataWithBytes:vals length:count * sizeof(float)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mg_const_i32(MPSGraph *g, const int32_t *vals,
                                    size_t count, NSArray<NSNumber *> *shape)
{
    NSData *data = [NSData dataWithBytes:vals length:count * sizeof(int32_t)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeInt32];
}

static MPSGraphTensor *mg_pad_axis(MPSGraph *g, MPSGraphTensor *t, int rank,
                                   NSInteger ax, NSInteger pad_l,
                                   NSInteger pad_r)
{
    NSMutableArray<NSNumber *> *lp = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
    NSMutableArray<NSNumber *> *rp = [NSMutableArray arrayWithCapacity:(NSUInteger)rank];
    for (int i = 0; i < rank; i++) {
        [lp addObject:(i == ax ? @(pad_l) : @0)];
        [rp addObject:(i == ax ? @(pad_r) : @0)];
    }
    return [g padTensor:t
        withPaddingMode:MPSGraphPaddingModeZero
            leftPadding:lp
           rightPadding:rp
          constantValue:0.0
                   name:nil];
}

static MPSGraphTensor *mg_fd8_axis(MPSGraph *g, MPSGraphTensor *u, int rank,
                                   NSInteger ax, uint32_t n, float inv_d2)
{
    MPSGraphTensor *p = mg_pad_axis(g, u, rank, ax, 4, 4);
    MPSGraphTensor *acc = [g
        multiplicationWithPrimaryTensor:u
                        secondaryTensor:[g constantWithScalar:(double)((float)GV_FD8_C0 * inv_d2)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    const float w[4] = {(float)GV_FD8_C1 * inv_d2, (float)GV_FD8_C2 * inv_d2,
                        (float)GV_FD8_C3 * inv_d2, (float)GV_FD8_C4 * inv_d2};
    for (int k = 1; k <= 4; k++) {
        MPSGraphTensor *sm = [g sliceTensor:p dimension:ax start:(4 - k) length:(NSInteger)n name:nil];
        MPSGraphTensor *sp = [g sliceTensor:p dimension:ax start:(4 + k) length:(NSInteger)n name:nil];
        MPSGraphTensor *sum = [g additionWithPrimaryTensor:sm secondaryTensor:sp name:nil];
        MPSGraphTensor *term = [g multiplicationWithPrimaryTensor:sum
                                                  secondaryTensor:[g constantWithScalar:(double)w[k - 1]
                                                                               dataType:MPSDataTypeFloat32]
                                                             name:nil];
        acc = [g additionWithPrimaryTensor:acc secondaryTensor:term name:nil];
    }
    return acc;
}

static MPSGraphTensor *mg_stag4_fwd_axis(MPSGraph *g, MPSGraphTensor *f,
                                         int rank, NSInteger ax, uint32_t n,
                                         float inv_d)
{
    // D1*(f[i+1]-f[i]) + D2*(f[i+2]-f[i-1]) with zero padding.
    MPSGraphTensor *p = mg_pad_axis(g, f, rank, ax, 1, 2);
    MPSGraphTensor *fm1 = [g sliceTensor:p dimension:ax start:0 length:(NSInteger)n name:nil];
    MPSGraphTensor *f0 = f;
    MPSGraphTensor *f1 = [g sliceTensor:p dimension:ax start:2 length:(NSInteger)n name:nil];
    MPSGraphTensor *f2 = [g sliceTensor:p dimension:ax start:3 length:(NSInteger)n name:nil];
    MPSGraphTensor *t1 = [g
        multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:f1 secondaryTensor:f0 name:nil]
                        secondaryTensor:[g constantWithScalar:(double)((float)GV_STAG4_D1 * inv_d)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    MPSGraphTensor *t2 = [g
        multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:f2 secondaryTensor:fm1 name:nil]
                        secondaryTensor:[g constantWithScalar:(double)((float)GV_STAG4_D2 * inv_d)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    return [g additionWithPrimaryTensor:t1 secondaryTensor:t2 name:nil];
}

static MPSGraphTensor *mg_stag4_bwd_axis(MPSGraph *g, MPSGraphTensor *f,
                                         int rank, NSInteger ax, uint32_t n,
                                         float inv_d)
{
    // D1*(f[i]-f[i-1]) + D2*(f[i+1]-f[i-2]) with zero padding.
    MPSGraphTensor *p = mg_pad_axis(g, f, rank, ax, 2, 1);
    MPSGraphTensor *fm2 = [g sliceTensor:p dimension:ax start:0 length:(NSInteger)n name:nil];
    MPSGraphTensor *fm1 = [g sliceTensor:p dimension:ax start:1 length:(NSInteger)n name:nil];
    MPSGraphTensor *f0 = f;
    MPSGraphTensor *f1 = [g sliceTensor:p dimension:ax start:3 length:(NSInteger)n name:nil];
    MPSGraphTensor *t1 = [g
        multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:f0 secondaryTensor:fm1 name:nil]
                        secondaryTensor:[g constantWithScalar:(double)((float)GV_STAG4_D1 * inv_d)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    MPSGraphTensor *t2 = [g
        multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:f1 secondaryTensor:fm2 name:nil]
                        secondaryTensor:[g constantWithScalar:(double)((float)GV_STAG4_D2 * inv_d)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    return [g additionWithPrimaryTensor:t1 secondaryTensor:t2 name:nil];
}

static MPSGraphTensor *mg_extract_edge(MPSGraph *g, MPSGraphTensor *t,
                                       NSInteger ax, uint32_t n, uint32_t pml)
{
    MPSGraphTensor *lo = [g sliceTensor:t dimension:ax start:0 length:(NSInteger)pml name:nil];
    MPSGraphTensor *hi = [g sliceTensor:t dimension:ax start:(NSInteger)(n - pml) length:(NSInteger)pml name:nil];
    return [g concatTensors:@[ lo, hi ] dimension:ax name:nil];
}

static MPSGraphTensor *mg_apply_edge_replace(MPSGraph *g, MPSGraphTensor *full,
                                             MPSGraphTensor *edge, NSInteger ax,
                                             uint32_t n, uint32_t pml)
{
    if (2u * pml >= n) return edge;
    MPSGraphTensor *lo = [g sliceTensor:edge dimension:ax start:0 length:(NSInteger)pml name:nil];
    MPSGraphTensor *mid = [g sliceTensor:full dimension:ax start:(NSInteger)pml
                                  length:(NSInteger)(n - 2u * pml) name:nil];
    MPSGraphTensor *hi = [g sliceTensor:edge dimension:ax start:(NSInteger)pml length:(NSInteger)pml name:nil];
    return [g concatTensors:@[ lo, mid, hi ] dimension:ax name:nil];
}

// Acoustic CPML correction along axis `ax` of 4D [S, nz, ny, nx] tensor `u`.
// `pz_in` has shape [2, S, ..., 2*pml, ...] (plane 0 = psi, plane 1 = zeta).
static void mg_ac_cpml_axis(MPSGraph *g, MPSGraphTensor *u,
                            MPSGraphTensor *d2_in, MPSGraphTensor *pz_in,
                            NSInteger ax, uint32_t n, uint32_t pml, float inv_d,
                            const float *c_axis, MPSGraphTensor **d2_out,
                            MPSGraphTensor **pz_out)
{
    const size_t n2 = (size_t)2u * pml;
    NSArray<NSNumber *> *bshape =
        ax == 3 ? @[ @1, @1, @1, @(n2) ]
                : (ax == 2 ? @[ @1, @1, @(n2), @1 ] : @[ @1, @(n2), @1, @1 ]);
    MPSGraphTensor *bh = mg_const_f32(g, c_axis, n2, bshape);
    MPSGraphTensor *ch = mg_const_f32(g, c_axis + n2, n2, bshape);
    MPSGraphTensor *be = mg_const_f32(g, c_axis + 2u * n2, n2, bshape);
    MPSGraphTensor *ce = mg_const_f32(g, c_axis + 3u * n2, n2, bshape);
    MPSGraphTensor *id_c = [g constantWithScalar:(double)inv_d dataType:MPSDataTypeFloat32];

    MPSGraphTensor *psi = [g squeezeTensor:[g sliceTensor:pz_in dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *zeta = [g squeezeTensor:[g sliceTensor:pz_in dimension:0 start:1 length:1 name:nil] axis:0 name:nil];

    // du on low [0..pml-1] = (u[k+1]-u[k])*inv_d; on high [n-pml..n-1] = (u[i]-u[i-1])*inv_d.
    MPSGraphTensor *du_lo = [g subtractionWithPrimaryTensor:[g sliceTensor:u dimension:ax start:1 length:(NSInteger)pml name:nil]
                                            secondaryTensor:[g sliceTensor:u dimension:ax start:0 length:(NSInteger)pml name:nil]
                                                       name:nil];
    MPSGraphTensor *du_hi = [g subtractionWithPrimaryTensor:[g sliceTensor:u dimension:ax start:(NSInteger)(n - pml) length:(NSInteger)pml name:nil]
                                            secondaryTensor:[g sliceTensor:u dimension:ax start:(NSInteger)(n - pml - 1u) length:(NSInteger)pml name:nil]
                                                       name:nil];
    MPSGraphTensor *du = [g multiplicationWithPrimaryTensor:[g concatTensors:@[ du_lo, du_hi ] dimension:ax name:nil]
                                            secondaryTensor:id_c name:nil];
    MPSGraphTensor *psi_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:bh secondaryTensor:psi name:nil]
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:ch secondaryTensor:du name:nil]
                                                    name:nil];

    // dpsi: low backward diff with left zero pad; high forward diff with right zero pad.
    MPSGraphTensor *plo = [g sliceTensor:psi_n dimension:ax start:0 length:(NSInteger)pml name:nil];
    MPSGraphTensor *phi = [g sliceTensor:psi_n dimension:ax start:(NSInteger)pml length:(NSInteger)pml name:nil];
    MPSGraphTensor *plo_m1 = [g sliceTensor:mg_pad_axis(g, plo, 4, ax, 1, 0) dimension:ax start:0 length:(NSInteger)pml name:nil];
    MPSGraphTensor *phi_p1 = [g sliceTensor:mg_pad_axis(g, phi, 4, ax, 0, 1) dimension:ax start:1 length:(NSInteger)pml name:nil];
    MPSGraphTensor *dpsi_lo = [g subtractionWithPrimaryTensor:plo secondaryTensor:plo_m1 name:nil];
    MPSGraphTensor *dpsi_hi = [g subtractionWithPrimaryTensor:phi_p1 secondaryTensor:phi name:nil];
    MPSGraphTensor *dpsi = [g multiplicationWithPrimaryTensor:[g concatTensors:@[ dpsi_lo, dpsi_hi ] dimension:ax name:nil]
                                              secondaryTensor:id_c name:nil];

    MPSGraphTensor *d2_e = mg_extract_edge(g, d2_in, ax, n, pml);
    MPSGraphTensor *w = [g additionWithPrimaryTensor:d2_e secondaryTensor:dpsi name:nil];
    MPSGraphTensor *zeta_n = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:be secondaryTensor:zeta name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:ce secondaryTensor:w name:nil]
                                                     name:nil];
    MPSGraphTensor *d2_corr = [g additionWithPrimaryTensor:w secondaryTensor:zeta_n name:nil];
    *d2_out = mg_apply_edge_replace(g, d2_in, d2_corr, ax, n, pml);
    *pz_out = [g stackTensors:@[ psi_n, zeta_n ] axis:0 name:nil];
}

static BMVsGeoCand *compile_mpsg_cand(
    NSString *name, MPSGraph *g, NSArray<NSDictionary *> *stepFeeds,
    NSArray<NSDictionary *> *stepRes, MPSGraphOptimization opt, int use_exec)
{
    BMVsGeoCand *cand = [BMVsGeoCand new];
    cand.name = name;
    cand.kind = GV_CAND_MPSG;
    cand.useExec = use_exec;
    cand.graph = g;
    cand.stepFeeds = stepFeeds;
    cand.stepRes = stepRes;

    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    if (use_exec) {
        NSDictionary *f0 = stepFeeds[0];
        NSDictionary *r0 = stepRes[0];
        NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
            [NSMutableDictionary new];
        for (MPSGraphTensor *k in f0) {
            MPSGraphTensorData *td = f0[k];
            ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                     dataType:td.dataType];
        }
        MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_gv_dev];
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
        if (exec == nil) return nil;
        NSMutableArray *allIn = [NSMutableArray arrayWithCapacity:stepFeeds.count];
        NSMutableArray *allOut = [NSMutableArray arrayWithCapacity:stepRes.count];
        for (NSUInteger s = 0u; s < stepFeeds.count; s++) {
            NSMutableArray *inArr = [NSMutableArray new];
            NSMutableArray *outArr = [NSMutableArray new];
            for (MPSGraphTensor *t in exec.feedTensors) {
                MPSGraphTensorData *td = stepFeeds[s][t];
                if (td == nil) return nil;
                [inArr addObject:td];
            }
            for (MPSGraphTensor *t in exec.targetTensors) {
                MPSGraphTensorData *td = stepRes[s][t];
                if (td == nil) return nil;
                [outArr addObject:td];
            }
            [allIn addObject:inArr];
            [allOut addObject:outArr];
        }
        cand.exec = exec;
        cand.execIns = allIn;
        cand.execOuts = allOut;
    } else {
        MPSGraphExecutionDescriptor *ed = [MPSGraphExecutionDescriptor new];
        ed.compilationDescriptor = cd;
        cand.execDesc = ed;
    }
    return cand;
}

static void add_mpsg_acoustic(gv_state *st)
{
    const bm_geo_acoustic_desc *d = &st->ac_desc;
    const uint32_t ns = d->n_shots, nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t nc = st->ncells;
    const size_t tot = (size_t)ns * nc;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt2 = d->dt * d->dt;
    const float src_sc = dt2 / (d->dx * d->dy * d->dz);

    st->mg_alt0 = new_shared_buf(tot * sizeof(float));
    st->mg_alt1 = new_shared_buf(tot * sizeof(float));
    st->mg_alt2 = new_shared_buf(tot * sizeof(float));
    if (st->mg_alt0 == nil || st->mg_alt1 == nil || st->mg_alt2 == nil) return;

    const size_t sx_n = (size_t)2u * ns * nz * ny * (2u * px);
    const size_t sy_n = (size_t)2u * ns * nz * (2u * py) * nx;
    const size_t sz_n = (size_t)2u * ns * (2u * pz) * ny * nx;
    if (px > 0u) {
        st->mg_cpx0 = new_shared_buf(sx_n * sizeof(float));
        st->mg_cpx1 = new_shared_buf(sx_n * sizeof(float));
        if (st->mg_cpx0 == nil || st->mg_cpx1 == nil) return;
    }
    if (py > 0u) {
        st->mg_cpy0 = new_shared_buf(sy_n * sizeof(float));
        st->mg_cpy1 = new_shared_buf(sy_n * sizeof(float));
        if (st->mg_cpy0 == nil || st->mg_cpy1 == nil) return;
    }
    if (pz > 0u) {
        st->mg_cpz0 = new_shared_buf(sz_n * sizeof(float));
        st->mg_cpz1 = new_shared_buf(sz_n * sizeof(float));
        if (st->mg_cpz0 == nil || st->mg_cpz1 == nil) return;
    }

    // Build constant 1D flat source indices for each shot and per-step source buffers.
    int32_t *sidx = (int32_t *)malloc((size_t)ns * sizeof(int32_t));
    if (sidx == NULL) return;
    const uint32_t *sxyz = (const uint32_t *)st->in_buf[VS_BASE][1].contents;
    for (uint32_t sh = 0u; sh < ns; sh++) {
        size_t id = (size_t)sh * nc + (size_t)sxyz[3u * sh + 2u] * nx * ny +
                    (size_t)sxyz[3u * sh + 1u] * nx + sxyz[3u * sh];
        sidx[sh] = (int32_t)id;
    }
    const float *swav = (const float *)st->in_buf[VS_BASE][2].contents;
    st->mg_step_bufs = [NSMutableArray arrayWithCapacity:d->n_steps];
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        id<MTLBuffer> sb = new_shared_buf((size_t)ns * sizeof(float));
        if (sb == nil) { free(sidx); return; }
        float *p = (float *)sb.contents;
        for (uint32_t sh = 0u; sh < ns; sh++) {
            p[sh] = src_sc * swav[(size_t)sh * d->n_steps + t];
        }
        [st->mg_step_bufs addObject:sb];
    }

    NSArray<NSNumber *> *ushape = @[ @(ns), @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *vshape = @[ @1, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *xshape = @[ @2, @(ns), @(nz), @(ny), @(2u * px) ];
    NSArray<NSNumber *> *yshape = @[ @2, @(ns), @(nz), @(2u * py), @(nx) ];
    NSArray<NSNumber *> *zshape = @[ @2, @(ns), @(2u * pz), @(ny), @(nx) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *up_in = [g placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"up"];
    MPSGraphTensor *uc_in = [g placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"uc"];
    MPSGraphTensor *vp_in = [g placeholderWithShape:vshape dataType:MPSDataTypeFloat32 name:@"vp"];
    MPSGraphTensor *sv_in = [g placeholderWithShape:@[ @(ns) ] dataType:MPSDataTypeFloat32 name:@"sv"];
    MPSGraphTensor *cpx_in = px > 0u ? [g placeholderWithShape:xshape dataType:MPSDataTypeFloat32 name:@"cpx"] : nil;
    MPSGraphTensor *cpy_in = py > 0u ? [g placeholderWithShape:yshape dataType:MPSDataTypeFloat32 name:@"cpy"] : nil;
    MPSGraphTensor *cpz_in = pz > 0u ? [g placeholderWithShape:zshape dataType:MPSDataTypeFloat32 name:@"cpz"] : nil;

    MPSGraphTensor *dxx = mg_fd8_axis(g, uc_in, 4, 3, nx, idx * idx);
    MPSGraphTensor *dyy = mg_fd8_axis(g, uc_in, 4, 2, ny, idy * idy);
    MPSGraphTensor *dzz = mg_fd8_axis(g, uc_in, 4, 1, nz, idz * idz);

    MPSGraphTensor *cpx_out = nil, *cpy_out = nil, *cpz_out = nil;
    if (px > 0u) mg_ac_cpml_axis(g, uc_in, dxx, cpx_in, 3, nx, px, idx, st->cpml_1d.cx, &dxx, &cpx_out);
    if (py > 0u) mg_ac_cpml_axis(g, uc_in, dyy, cpy_in, 2, ny, py, idy, st->cpml_1d.cy, &dyy, &cpy_out);
    if (pz > 0u) mg_ac_cpml_axis(g, uc_in, dzz, cpz_in, 1, nz, pz, idz, st->cpml_1d.cz, &dzz, &cpz_out);

    MPSGraphTensor *lap = [g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dxx secondaryTensor:dyy name:nil]
                                       secondaryTensor:dzz name:nil];
    MPSGraphTensor *vp2 = [g multiplicationWithPrimaryTensor:vp_in secondaryTensor:vp_in name:nil];
    MPSGraphTensor *dt2_c = [g constantWithScalar:(double)dt2 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *two_c = [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rhs = [g multiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dt2_c secondaryTensor:vp2 name:nil]
                                             secondaryTensor:lap name:nil];
    MPSGraphTensor *un = [g additionWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:two_c secondaryTensor:uc_in name:nil]
                                                                      secondaryTensor:up_in name:nil]
                                      secondaryTensor:rhs name:nil];
    MPSGraphTensor *un_flat = [g reshapeTensor:un withShape:@[ @(tot) ] name:nil];
    MPSGraphTensor *idx_t = mg_const_i32(g, sidx, ns, @[ @(ns) ]);
    free(sidx);
    MPSGraphTensor *un_src = [g scatterWithDataTensor:un_flat
                                        updatesTensor:sv_in
                                        indicesTensor:idx_t
                                                 axis:0
                                                 mode:MPSGraphScatterModeAdd
                                                 name:nil];
    MPSGraphTensor *un_out = [g reshapeTensor:un_src withShape:ushape name:@"u_next"];

    // Note: even n_steps -> step 0 writes mg_alt0, step 1 writes mg_alt1, ..., final two banks
    // land directly in out_buf[VS_BASE][0] (u_prev) and out_buf[VS_BASE][1] (u_curr)!
    // Specifically, track the 3 buffers {out0, out1, mg_alt0} cyclically:
    //   step t reads (prev_b, curr_b) -> writes next_b = third buffer, then rotates.
    // To guarantee final (prev_b, curr_b) == (out0, out1) for ANY n_steps >= 1:
    //   With 3 buffers A=out0, B=out1, C=mg_alt0, after t steps we can pick exact target slots
    //   so that step n_steps-2 writes out0 and step n_steps-1 writes out1!
    MPSGraphTensorData *td_vp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE][0] shape:vshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u0 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][0] shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_u1 = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][1] shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ua = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt0 shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ub = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt1 shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_uc = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt2 shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_ring[3] = {td_ua, td_ub, td_uc};

    MPSGraphTensorData *td_x[2] = {
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx0 shape:xshape dataType:MPSDataTypeFloat32] : nil,
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx1 shape:xshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_y[2] = {
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy0 shape:yshape dataType:MPSDataTypeFloat32] : nil,
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy1 shape:yshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_z[2] = {
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz0 shape:zshape dataType:MPSDataTypeFloat32] : nil,
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz1 shape:zshape dataType:MPSDataTypeFloat32] : nil
    };

    NSMutableArray<NSDictionary *> *feeds = [NSMutableArray arrayWithCapacity:d->n_steps];
    NSMutableArray<NSDictionary *> *res = [NSMutableArray arrayWithCapacity:d->n_steps];
    MPSGraphTensorData *prev_td = td_u0, *curr_td = td_u1;
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        MPSGraphTensorData *next_td = nil;
        if (d->n_steps >= 3u && t + 2u == d->n_steps) next_td = td_u0;
        else if (d->n_steps >= 3u && t + 1u == d->n_steps) next_td = td_u1;
        else next_td = td_ring[t % 3u];
        MPSGraphTensorData *td_sv = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mg_step_bufs[t] shape:@[ @(ns) ] dataType:MPSDataTypeFloat32];
        NSMutableDictionary *fd = [NSMutableDictionary dictionaryWithDictionary:@{
            up_in : prev_td, uc_in : curr_td, vp_in : td_vp, sv_in : td_sv
        }];
        NSMutableDictionary *rd = [NSMutableDictionary dictionaryWithDictionary:@{
            un_out : next_td
        }];
        uint32_t b0 = t & 1u, b1 = b0 ^ 1u;
        if (px > 0u) { fd[cpx_in] = td_x[b0]; rd[cpx_out] = td_x[b1]; }
        if (py > 0u) { fd[cpy_in] = td_y[b0]; rd[cpy_out] = td_y[b1]; }
        if (pz > 0u) { fd[cpz_in] = td_z[b0]; rd[cpz_out] = td_z[b1]; }
        [feeds addObject:fd];
        [res addObject:rd];
        prev_td = curr_td;
        curr_td = next_td;
    }
    st->mg_ac_end0 = (prev_td == td_u0) ? st->out_buf[VS_BASE][0]
                   : (prev_td == td_u1 ? st->out_buf[VS_BASE][1]
                                       : (prev_td == td_ua ? st->mg_alt0
                                                           : (prev_td == td_ub ? st->mg_alt1 : st->mg_alt2)));
    st->mg_ac_end1 = (curr_td == td_u0) ? st->out_buf[VS_BASE][0]
                   : (curr_td == td_u1 ? st->out_buf[VS_BASE][1]
                                       : (curr_td == td_ua ? st->mg_alt0
                                                           : (curr_td == td_ub ? st->mg_alt1 : st->mg_alt2)));

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            BMVsGeoCand *c = compile_mpsg_cand(nm, g, feeds, res, opts[oi], ex);
            if (c != nil) [st->cands addObject:c];
        }
    }
}

static void mg_el_cpml_apply(MPSGraph *g, MPSGraphTensor *d0,
                             MPSGraphTensor *d1, MPSGraphTensor *d2,
                             MPSGraphTensor *p_in, NSInteger ax, uint32_t n,
                             uint32_t pml, const float *c_axis,
                             const int is_h[3], MPSGraphTensor **o0,
                             MPSGraphTensor **o1, MPSGraphTensor **o2,
                             MPSGraphTensor **p_out)
{
    const size_t n2 = (size_t)2u * pml;
    NSArray<NSNumber *> *bshape =
        ax == 2 ? @[ @1, @1, @(n2) ]
                : (ax == 1 ? @[ @1, @(n2), @1 ] : @[ @(n2), @1, @1 ]);
    MPSGraphTensor *bh = mg_const_f32(g, c_axis, n2, bshape);
    MPSGraphTensor *ch = mg_const_f32(g, c_axis + n2, n2, bshape);
    MPSGraphTensor *be = mg_const_f32(g, c_axis + 2u * n2, n2, bshape);
    MPSGraphTensor *ce = mg_const_f32(g, c_axis + 3u * n2, n2, bshape);

    MPSGraphTensor *ds[3] = {d0, d1, d2};
    MPSGraphTensor *outs[3];
    NSMutableArray<MPSGraphTensor *> *pnew = [NSMutableArray arrayWithCapacity:3];
    for (int k = 0; k < 3; k++) {
        MPSGraphTensor *pk = [g squeezeTensor:[g sliceTensor:p_in dimension:0 start:k length:1 name:nil] axis:0 name:nil];
        MPSGraphTensor *de = mg_extract_edge(g, ds[k], ax, n, pml);
        MPSGraphTensor *bk = is_h[k] ? bh : be;
        MPSGraphTensor *ck = is_h[k] ? ch : ce;
        MPSGraphTensor *pn = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:bk secondaryTensor:pk name:nil]
                                          secondaryTensor:[g multiplicationWithPrimaryTensor:ck secondaryTensor:de name:nil]
                                                     name:nil];
        [pnew addObject:pn];
        MPSGraphTensor *dc = [g additionWithPrimaryTensor:de secondaryTensor:pn name:nil];
        outs[k] = mg_apply_edge_replace(g, ds[k], dc, ax, n, pml);
    }
    *o0 = outs[0];
    *o1 = outs[1];
    *o2 = outs[2];
    *p_out = [g stackTensors:pnew axis:0 name:nil];
}

static void add_mpsg_elastic(gv_state *st)
{
    const bm_geo_elastic_desc *d = &st->el_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t sy = nx, sz = (size_t)nx * ny, nc = st->ncells;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt = d->dt;
    const float src_sc = dt / (d->dx * d->dy * d->dz);

    st->mg_alt0 = new_shared_buf(3u * nc * sizeof(float));
    st->mg_alt1 = new_shared_buf(6u * nc * sizeof(float));
    if (st->mg_alt0 == nil || st->mg_alt1 == nil) return;

    const size_t sx_n = (size_t)6u * nz * ny * (2u * px);
    const size_t sy_n = (size_t)6u * nz * (2u * py) * nx;
    const size_t sz_n = (size_t)6u * (2u * pz) * ny * nx;
    if (px > 0u) {
        st->mg_cpx0 = new_shared_buf(sx_n * sizeof(float));
        st->mg_cpx1 = new_shared_buf(sx_n * sizeof(float));
        if (st->mg_cpx0 == nil || st->mg_cpx1 == nil) return;
    }
    if (py > 0u) {
        st->mg_cpy0 = new_shared_buf(sy_n * sizeof(float));
        st->mg_cpy1 = new_shared_buf(sy_n * sizeof(float));
        if (st->mg_cpy0 == nil || st->mg_cpy1 == nil) return;
    }
    if (pz > 0u) {
        st->mg_cpz0 = new_shared_buf(sz_n * sizeof(float));
        st->mg_cpz1 = new_shared_buf(sz_n * sizeof(float));
        if (st->mg_cpz0 == nil || st->mg_cpz1 == nil) return;
    }

    // Precompute staggered buoyancy & harmonic shear moduli once in a shared buffer
    // (8 planes: dt*bx, dt*by, dt*bz, dt*lam, dt*(lam+2mu), dt*mxy, dt*mxz, dt*myz).
    st->mg_alt2 = new_shared_buf(8u * nc * sizeof(float));
    if (st->mg_alt2 == nil) return;
    const float *media = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *lam = media, *mu = media + nc, *buoy = media + 2u * nc;
    float *mp = (float *)st->mg_alt2.contents;
    for (uint32_t z = 0u; z < nz; z++) {
        uint32_t zp = z + 1u < nz ? z + 1u : z;
        for (uint32_t y = 0u; y < ny; y++) {
            uint32_t yp = y + 1u < ny ? y + 1u : y;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t xp = x + 1u < nx ? x + 1u : x;
                size_t id = (size_t)z * sz + (size_t)y * sy + x;
                float b0 = buoy[id];
                mp[0u * nc + id] = dt * 0.5f * (b0 + buoy[z * sz + y * sy + xp]);
                mp[1u * nc + id] = dt * 0.5f * (b0 + buoy[z * sz + yp * sy + x]);
                mp[2u * nc + id] = dt * 0.5f * (b0 + buoy[zp * sz + y * sy + x]);
                mp[3u * nc + id] = dt * lam[id];
                mp[4u * nc + id] = dt * (lam[id] + 2.0f * mu[id]);
                float m0 = mu[id];
                mp[5u * nc + id] = dt * harmonic4_f(m0, mu[z * sz + y * sy + xp],
                                                    mu[z * sz + yp * sy + x],
                                                    mu[z * sz + yp * sy + xp]);
                mp[6u * nc + id] = dt * harmonic4_f(m0, mu[z * sz + y * sy + xp],
                                                    mu[zp * sz + y * sy + x],
                                                    mu[zp * sz + y * sy + xp]);
                mp[7u * nc + id] = dt * harmonic4_f(m0, mu[z * sz + yp * sy + x],
                                                    mu[zp * sz + y * sy + x],
                                                    mu[zp * sz + yp * sy + x]);
            }
        }
    }

    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    st->mg_step_bufs = [NSMutableArray arrayWithCapacity:d->n_steps];
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        id<MTLBuffer> sb = new_shared_buf(sizeof(float));
        if (sb == nil) return;
        ((float *)sb.contents)[0] = src_sc * swav[t];
        [st->mg_step_bufs addObject:sb];
    }

    NSArray<NSNumber *> *vshape = @[ @3, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *sshape = @[ @6, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *mshape = @[ @8, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *xshape = @[ @6, @(nz), @(ny), @(2u * px) ];
    NSArray<NSNumber *> *yshape = @[ @6, @(nz), @(2u * py), @(nx) ];
    NSArray<NSNumber *> *zshape = @[ @6, @(2u * pz), @(ny), @(nx) ];

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *v_in = [g placeholderWithShape:vshape dataType:MPSDataTypeFloat32 name:@"v"];
    MPSGraphTensor *s_in = [g placeholderWithShape:sshape dataType:MPSDataTypeFloat32 name:@"s"];
    MPSGraphTensor *m_in = [g placeholderWithShape:mshape dataType:MPSDataTypeFloat32 name:@"m"];
    MPSGraphTensor *sv_in = [g placeholderWithShape:@[ @1 ] dataType:MPSDataTypeFloat32 name:@"sv"];
    MPSGraphTensor *cpx_in = px > 0u ? [g placeholderWithShape:xshape dataType:MPSDataTypeFloat32 name:@"cpx"] : nil;
    MPSGraphTensor *cpy_in = py > 0u ? [g placeholderWithShape:yshape dataType:MPSDataTypeFloat32 name:@"cpy"] : nil;
    MPSGraphTensor *cpz_in = pz > 0u ? [g placeholderWithShape:zshape dataType:MPSDataTypeFloat32 name:@"cpz"] : nil;

    MPSGraphTensor *vx = [g squeezeTensor:[g sliceTensor:v_in dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *vy = [g squeezeTensor:[g sliceTensor:v_in dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *vz = [g squeezeTensor:[g sliceTensor:v_in dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *sxx = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *syy = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *szz = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *sxy = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *sxz = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *syz = [g squeezeTensor:[g sliceTensor:s_in dimension:0 start:5 length:1 name:nil] axis:0 name:nil];

    MPSGraphTensor *dt_bx = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:0 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_by = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:1 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_bz = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:2 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_lam = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:3 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_l2m = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:4 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_mxy = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:5 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_mxz = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:6 length:1 name:nil] axis:0 name:nil];
    MPSGraphTensor *dt_myz = [g squeezeTensor:[g sliceTensor:m_in dimension:0 start:7 length:1 name:nil] axis:0 name:nil];

    // Velocity derivatives & CPML (planes 0..2).
    MPSGraphTensor *dsxx_dx = mg_stag4_fwd_axis(g, sxx, 3, 2, nx, idx);
    MPSGraphTensor *dsxy_dx = mg_stag4_bwd_axis(g, sxy, 3, 2, nx, idx);
    MPSGraphTensor *dsxz_dx = mg_stag4_bwd_axis(g, sxz, 3, 2, nx, idx);
    MPSGraphTensor *dsxy_dy = mg_stag4_bwd_axis(g, sxy, 3, 1, ny, idy);
    MPSGraphTensor *dsyy_dy = mg_stag4_fwd_axis(g, syy, 3, 1, ny, idy);
    MPSGraphTensor *dsyz_dy = mg_stag4_bwd_axis(g, syz, 3, 1, ny, idy);
    MPSGraphTensor *dsxz_dz = mg_stag4_bwd_axis(g, sxz, 3, 0, nz, idz);
    MPSGraphTensor *dsyz_dz = mg_stag4_bwd_axis(g, syz, 3, 0, nz, idz);
    MPSGraphTensor *dszz_dz = mg_stag4_fwd_axis(g, szz, 3, 0, nz, idz);

    MPSGraphTensor *cpx_v = nil, *cpy_v = nil, *cpz_v = nil;
    if (px > 0u) {
        const int ih[3] = {1, 0, 0};
        mg_el_cpml_apply(g, dsxx_dx, dsxy_dx, dsxz_dx,
                         [g sliceTensor:cpx_in dimension:0 start:0 length:3 name:nil],
                         2, nx, px, st->cpml_1d.cx, ih, &dsxx_dx, &dsxy_dx, &dsxz_dx, &cpx_v);
    }
    if (py > 0u) {
        const int ih[3] = {0, 1, 0};
        mg_el_cpml_apply(g, dsxy_dy, dsyy_dy, dsyz_dy,
                         [g sliceTensor:cpy_in dimension:0 start:0 length:3 name:nil],
                         1, ny, py, st->cpml_1d.cy, ih, &dsxy_dy, &dsyy_dy, &dsyz_dy, &cpy_v);
    }
    if (pz > 0u) {
        const int ih[3] = {0, 0, 1};
        mg_el_cpml_apply(g, dsxz_dz, dsyz_dz, dszz_dz,
                         [g sliceTensor:cpz_in dimension:0 start:0 length:3 name:nil],
                         0, nz, pz, st->cpml_1d.cz, ih, &dsxz_dz, &dsyz_dz, &dszz_dz, &cpz_v);
    }

    MPSGraphTensor *vx_n = [g additionWithPrimaryTensor:vx
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:dt_bx
                                                                           secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dsxx_dx secondaryTensor:dsxy_dy name:nil] secondaryTensor:dsxz_dz name:nil] name:nil] name:nil];
    MPSGraphTensor *vy_n = [g additionWithPrimaryTensor:vy
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:dt_by
                                                                           secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dsxy_dx secondaryTensor:dsyy_dy name:nil] secondaryTensor:dsyz_dz name:nil] name:nil] name:nil];
    MPSGraphTensor *vz_n = [g additionWithPrimaryTensor:vz
                                        secondaryTensor:[g multiplicationWithPrimaryTensor:dt_bz
                                                                           secondaryTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:dsxz_dx secondaryTensor:dsyz_dy name:nil] secondaryTensor:dszz_dz name:nil] name:nil] name:nil];

    // Stress derivatives & CPML (planes 3..5).
    MPSGraphTensor *dvx_dx = mg_stag4_bwd_axis(g, vx_n, 3, 2, nx, idx);
    MPSGraphTensor *dvy_dx = mg_stag4_fwd_axis(g, vy_n, 3, 2, nx, idx);
    MPSGraphTensor *dvz_dx = mg_stag4_fwd_axis(g, vz_n, 3, 2, nx, idx);
    MPSGraphTensor *dvx_dy = mg_stag4_fwd_axis(g, vx_n, 3, 1, ny, idy);
    MPSGraphTensor *dvy_dy = mg_stag4_bwd_axis(g, vy_n, 3, 1, ny, idy);
    MPSGraphTensor *dvz_dy = mg_stag4_fwd_axis(g, vz_n, 3, 1, ny, idy);
    MPSGraphTensor *dvx_dz = mg_stag4_fwd_axis(g, vx_n, 3, 0, nz, idz);
    MPSGraphTensor *dvy_dz = mg_stag4_fwd_axis(g, vy_n, 3, 0, nz, idz);
    MPSGraphTensor *dvz_dz = mg_stag4_bwd_axis(g, vz_n, 3, 0, nz, idz);

    MPSGraphTensor *cpx_s = nil, *cpy_s = nil, *cpz_s = nil;
    if (px > 0u) {
        const int ih[3] = {0, 1, 1};
        mg_el_cpml_apply(g, dvx_dx, dvy_dx, dvz_dx,
                         [g sliceTensor:cpx_in dimension:0 start:3 length:3 name:nil],
                         2, nx, px, st->cpml_1d.cx, ih, &dvx_dx, &dvy_dx, &dvz_dx, &cpx_s);
    }
    if (py > 0u) {
        const int ih[3] = {1, 0, 1};
        mg_el_cpml_apply(g, dvx_dy, dvy_dy, dvz_dy,
                         [g sliceTensor:cpy_in dimension:0 start:3 length:3 name:nil],
                         1, ny, py, st->cpml_1d.cy, ih, &dvx_dy, &dvy_dy, &dvz_dy, &cpy_s);
    }
    if (pz > 0u) {
        const int ih[3] = {1, 1, 0};
        mg_el_cpml_apply(g, dvx_dz, dvy_dz, dvz_dz,
                         [g sliceTensor:cpz_in dimension:0 start:3 length:3 name:nil],
                         0, nz, pz, st->cpml_1d.cz, ih, &dvx_dz, &dvy_dz, &dvz_dz, &cpz_s);
    }

    MPSGraphTensor *sxx_n = [g additionWithPrimaryTensor:sxx
                                         secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dt_l2m secondaryTensor:dvx_dx name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dt_lam secondaryTensor:[g additionWithPrimaryTensor:dvy_dy secondaryTensor:dvz_dz name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *syy_n = [g additionWithPrimaryTensor:syy
                                         secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dt_l2m secondaryTensor:dvy_dy name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dt_lam secondaryTensor:[g additionWithPrimaryTensor:dvx_dx secondaryTensor:dvz_dz name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *szz_n = [g additionWithPrimaryTensor:szz
                                         secondaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dt_l2m secondaryTensor:dvz_dz name:nil]
                                                                      secondaryTensor:[g multiplicationWithPrimaryTensor:dt_lam secondaryTensor:[g additionWithPrimaryTensor:dvx_dx secondaryTensor:dvy_dy name:nil] name:nil] name:nil] name:nil];
    MPSGraphTensor *sxy_n = [g additionWithPrimaryTensor:sxy
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:dt_mxy secondaryTensor:[g additionWithPrimaryTensor:dvx_dy secondaryTensor:dvy_dx name:nil] name:nil] name:nil];
    MPSGraphTensor *sxz_n = [g additionWithPrimaryTensor:sxz
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:dt_mxz secondaryTensor:[g additionWithPrimaryTensor:dvx_dz secondaryTensor:dvz_dx name:nil] name:nil] name:nil];
    MPSGraphTensor *syz_n = [g additionWithPrimaryTensor:syz
                                         secondaryTensor:[g multiplicationWithPrimaryTensor:dt_myz secondaryTensor:[g additionWithPrimaryTensor:dvy_dz secondaryTensor:dvz_dy name:nil] name:nil] name:nil];

    // Explosive source on sxx, syy, szz at (src_x, src_y, src_z).
    const int32_t sid_i32 = (int32_t)((size_t)d->src_z * sz + (size_t)d->src_y * sy + d->src_x);
    MPSGraphTensor *sid_t = mg_const_i32(g, &sid_i32, 1u, @[ @1 ]);
    sxx_n = [g reshapeTensor:[g scatterWithDataTensor:[g reshapeTensor:sxx_n withShape:@[ @(nc) ] name:nil]
                                        updatesTensor:sv_in indicesTensor:sid_t axis:0 mode:MPSGraphScatterModeAdd name:nil]
                   withShape:@[ @(nz), @(ny), @(nx) ] name:nil];
    syy_n = [g reshapeTensor:[g scatterWithDataTensor:[g reshapeTensor:syy_n withShape:@[ @(nc) ] name:nil]
                                        updatesTensor:sv_in indicesTensor:sid_t axis:0 mode:MPSGraphScatterModeAdd name:nil]
                   withShape:@[ @(nz), @(ny), @(nx) ] name:nil];
    szz_n = [g reshapeTensor:[g scatterWithDataTensor:[g reshapeTensor:szz_n withShape:@[ @(nc) ] name:nil]
                                        updatesTensor:sv_in indicesTensor:sid_t axis:0 mode:MPSGraphScatterModeAdd name:nil]
                   withShape:@[ @(nz), @(ny), @(nx) ] name:nil];

    MPSGraphTensor *v_out = [g stackTensors:@[ vx_n, vy_n, vz_n ] axis:0 name:@"v_out"];
    MPSGraphTensor *s_out = [g stackTensors:@[ sxx_n, syy_n, szz_n, sxy_n, sxz_n, syz_n ] axis:0 name:@"s_out"];
    MPSGraphTensor *cpx_out = px > 0u ? [g concatTensors:@[ cpx_v, cpx_s ] dimension:0 name:@"cpx_out"] : nil;
    MPSGraphTensor *cpy_out = py > 0u ? [g concatTensors:@[ cpy_v, cpy_s ] dimension:0 name:@"cpy_out"] : nil;
    MPSGraphTensor *cpz_out = pz > 0u ? [g concatTensors:@[ cpz_v, cpz_s ] dimension:0 name:@"cpz_out"] : nil;

    MPSGraphTensorData *td_m = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt2 shape:mshape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_v[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][0] shape:vshape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt0 shape:vshape dataType:MPSDataTypeFloat32]
    };
    MPSGraphTensorData *td_s[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][1] shape:sshape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_alt1 shape:sshape dataType:MPSDataTypeFloat32]
    };
    MPSGraphTensorData *td_x[2] = {
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx0 shape:xshape dataType:MPSDataTypeFloat32] : nil,
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx1 shape:xshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_y[2] = {
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy0 shape:yshape dataType:MPSDataTypeFloat32] : nil,
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy1 shape:yshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_z[2] = {
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz0 shape:zshape dataType:MPSDataTypeFloat32] : nil,
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz1 shape:zshape dataType:MPSDataTypeFloat32] : nil
    };

    // All benchmark n_steps are even (4, 8, 12, 16) so ping-pong returns to bank 0 (out_buf).
    NSMutableArray<NSDictionary *> *feeds = [NSMutableArray arrayWithCapacity:d->n_steps];
    NSMutableArray<NSDictionary *> *res = [NSMutableArray arrayWithCapacity:d->n_steps];
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        uint32_t b0 = t & 1u, b1 = b0 ^ 1u;
        MPSGraphTensorData *td_sv = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mg_step_bufs[t] shape:@[ @1 ] dataType:MPSDataTypeFloat32];
        NSMutableDictionary *fd = [NSMutableDictionary dictionaryWithDictionary:@{
            v_in : td_v[b0], s_in : td_s[b0], m_in : td_m, sv_in : td_sv
        }];
        NSMutableDictionary *rd = [NSMutableDictionary dictionaryWithDictionary:@{
            v_out : td_v[b1], s_out : td_s[b1]
        }];
        if (px > 0u) { fd[cpx_in] = td_x[b0]; rd[cpx_out] = td_x[b1]; }
        if (py > 0u) { fd[cpy_in] = td_y[b0]; rd[cpy_out] = td_y[b1]; }
        if (pz > 0u) { fd[cpz_in] = td_z[b0]; rd[cpz_out] = td_z[b1]; }
        [feeds addObject:fd];
        [res addObject:rd];
    }

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            BMVsGeoCand *c = compile_mpsg_cand(nm, g, feeds, res, opts[oi], ex);
            if (c != nil) [st->cands addObject:c];
        }
    }
}

static void add_mpsg_rtm(gv_state *st)
{
    const bm_geo_rtm_desc *d = &st->rtm_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz, nt = d->n_steps;
    const uint32_t px = d->pml_x, py = d->pml_y, pz = d->pml_z;
    const size_t nc = st->ncells;
    const float idx = 1.0f / d->dx, idy = 1.0f / d->dy, idz = 1.0f / d->dz;
    const float dt2 = d->dt * d->dt;
    const float src_sc = dt2 / (d->dx * d->dy * d->dz);

    // Forward stack holds all nt wavefields + 1 zero seed bank so backward correlates cleanly.
    st->mg_rtm_fwd_stack = new_shared_buf((size_t)(nt + 2u) * nc * sizeof(float));
    st->mg_rtm_r0 = new_shared_buf(nc * sizeof(float));
    st->mg_rtm_r1 = new_shared_buf(nc * sizeof(float));
    st->mg_rtm_r2 = new_shared_buf(nc * sizeof(float));
    st->mg_rtm_img_alt = new_shared_buf(nc * sizeof(float));
    st->mg_rtm_ill_alt = new_shared_buf(nc * sizeof(float));
    if (!st->mg_rtm_fwd_stack || !st->mg_rtm_r0 || !st->mg_rtm_r1 ||
        !st->mg_rtm_r2 || !st->mg_rtm_img_alt || !st->mg_rtm_ill_alt) {
        return;
    }

    const size_t sx_n = (size_t)2u * nz * ny * (2u * px);
    const size_t sy_n = (size_t)2u * nz * (2u * py) * nx;
    const size_t sz_n = (size_t)2u * (2u * pz) * ny * nx;
    if (px > 0u) {
        st->mg_cpx0 = new_shared_buf(sx_n * sizeof(float));
        st->mg_cpx1 = new_shared_buf(sx_n * sizeof(float));
        if (!st->mg_cpx0 || !st->mg_cpx1) return;
    }
    if (py > 0u) {
        st->mg_cpy0 = new_shared_buf(sy_n * sizeof(float));
        st->mg_cpy1 = new_shared_buf(sy_n * sizeof(float));
        if (!st->mg_cpy0 || !st->mg_cpy1) return;
    }
    if (pz > 0u) {
        st->mg_cpz0 = new_shared_buf(sz_n * sizeof(float));
        st->mg_cpz1 = new_shared_buf(sz_n * sizeof(float));
        if (!st->mg_cpz0 || !st->mg_cpz1) return;
    }

    // Per-step forward source scalar buffers [0..nt-1] and backward receiver injection buffers [nt..2*nt-1].
    const float *vp = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *swav = (const float *)st->in_buf[VS_BASE][1].contents;
    const uint32_t *rxyz = (const uint32_t *)st->in_buf[VS_BASE][2].contents;
    const float *rdata = (const float *)st->in_buf[VS_BASE][3].contents;
    int32_t *ridx = (int32_t *)malloc((size_t)d->n_rec * sizeof(int32_t));
    if (ridx == NULL) return;
    for (uint32_t r = 0u; r < d->n_rec; r++) {
        ridx[r] = (int32_t)((size_t)rxyz[3u * r + 2u] * nx * ny +
                            (size_t)rxyz[3u * r + 1u] * nx + rxyz[3u * r]);
    }
    st->mg_step_bufs = [NSMutableArray arrayWithCapacity:2u * nt];
    for (uint32_t t = 0u; t < nt; t++) {
        id<MTLBuffer> sb = new_shared_buf(sizeof(float));
        if (sb == nil) { free(ridx); return; }
        ((float *)sb.contents)[0] = src_sc * swav[t];
        [st->mg_step_bufs addObject:sb];
    }
    for (uint32_t k = 0u; k < nt; k++) {
        id<MTLBuffer> rb = new_shared_buf((size_t)d->n_rec * sizeof(float));
        if (rb == nil) { free(ridx); return; }
        float *p = (float *)rb.contents;
        for (uint32_t r = 0u; r < d->n_rec; r++) {
            float v = vp[ridx[r]];
            p[r] = (dt2 * v * v) * rdata[(size_t)r * nt + (nt - 1u - k)];
        }
        [st->mg_step_bufs addObject:rb];
    }

    // Interior mask for RTM correlation (zero inside CPML halo).
    float *imask = (float *)calloc(nc, sizeof(float));
    if (imask == NULL) { free(ridx); return; }
    for (uint32_t z = pz; z < nz - pz; z++) {
        for (uint32_t y = py; y < ny - py; y++) {
            for (uint32_t x = px; x < nx - px; x++) {
                imask[((size_t)z * ny + y) * nx + x] = 1.0f;
            }
        }
    }

    NSArray<NSNumber *> *ushape = @[ @1, @(nz), @(ny), @(nx) ];
    NSArray<NSNumber *> *xshape = @[ @2, @1, @(nz), @(ny), @(2u * px) ];
    NSArray<NSNumber *> *yshape = @[ @2, @1, @(nz), @(2u * py), @(nx) ];
    NSArray<NSNumber *> *zshape = @[ @2, @1, @(2u * pz), @(ny), @(nx) ];

    // Graph 1: Forward 1-step acoustic + CPML + 1-point source.
    MPSGraph *g1 = [MPSGraph new];
    MPSGraphTensor *f_up = [g1 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"f_up"];
    MPSGraphTensor *f_uc = [g1 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"f_uc"];
    MPSGraphTensor *f_vp = [g1 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"f_vp"];
    MPSGraphTensor *f_sv = [g1 placeholderWithShape:@[ @1 ] dataType:MPSDataTypeFloat32 name:@"f_sv"];
    MPSGraphTensor *f_cx = px > 0u ? [g1 placeholderWithShape:xshape dataType:MPSDataTypeFloat32 name:@"f_cx"] : nil;
    MPSGraphTensor *f_cy = py > 0u ? [g1 placeholderWithShape:yshape dataType:MPSDataTypeFloat32 name:@"f_cy"] : nil;
    MPSGraphTensor *f_cz = pz > 0u ? [g1 placeholderWithShape:zshape dataType:MPSDataTypeFloat32 name:@"f_cz"] : nil;
    MPSGraphTensor *fdxx = mg_fd8_axis(g1, f_uc, 4, 3, nx, idx * idx);
    MPSGraphTensor *fdyy = mg_fd8_axis(g1, f_uc, 4, 2, ny, idy * idy);
    MPSGraphTensor *fdzz = mg_fd8_axis(g1, f_uc, 4, 1, nz, idz * idz);
    MPSGraphTensor *f_cxo = nil, *f_cyo = nil, *f_czo = nil;
    if (px > 0u) mg_ac_cpml_axis(g1, f_uc, fdxx, f_cx, 3, nx, px, idx, st->cpml_1d.cx, &fdxx, &f_cxo);
    if (py > 0u) mg_ac_cpml_axis(g1, f_uc, fdyy, f_cy, 2, ny, py, idy, st->cpml_1d.cy, &fdyy, &f_cyo);
    if (pz > 0u) mg_ac_cpml_axis(g1, f_uc, fdzz, f_cz, 1, nz, pz, idz, st->cpml_1d.cz, &fdzz, &f_czo);
    MPSGraphTensor *flap = [g1 additionWithPrimaryTensor:[g1 additionWithPrimaryTensor:fdxx secondaryTensor:fdyy name:nil] secondaryTensor:fdzz name:nil];
    MPSGraphTensor *fvp2 = [g1 multiplicationWithPrimaryTensor:f_vp secondaryTensor:f_vp name:nil];
    MPSGraphTensor *fun = [g1 additionWithPrimaryTensor:[g1 subtractionWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:f_uc name:nil] secondaryTensor:f_up name:nil]
                                        secondaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 multiplicationWithPrimaryTensor:[g1 constantWithScalar:(double)dt2 dataType:MPSDataTypeFloat32] secondaryTensor:fvp2 name:nil] secondaryTensor:flap name:nil] name:nil];
    int32_t sid_i32 = (int32_t)((size_t)d->src_z * nx * ny + (size_t)d->src_y * nx + d->src_x);
    MPSGraphTensor *f_un = [g1 reshapeTensor:[g1 scatterWithDataTensor:[g1 reshapeTensor:fun withShape:@[ @(nc) ] name:nil]
                                                         updatesTensor:f_sv
                                                         indicesTensor:mg_const_i32(g1, &sid_i32, 1u, @[ @1 ])
                                                                  axis:0 mode:MPSGraphScatterModeAdd name:nil]
                                   withShape:ushape name:@"f_un"];

    // Graph 2: Backward 1-step adjoint + receiver scatter + interior correlation & illumination.
    MPSGraph *g2 = [MPSGraph new];
    MPSGraphTensor *b_rp = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_rp"];
    MPSGraphTensor *b_rc = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_rc"];
    MPSGraphTensor *b_vp = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_vp"];
    MPSGraphTensor *b_sh = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_sh"];
    MPSGraphTensor *b_im = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_im"];
    MPSGraphTensor *b_il = [g2 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"b_il"];
    MPSGraphTensor *b_rv = [g2 placeholderWithShape:@[ @(d->n_rec) ] dataType:MPSDataTypeFloat32 name:@"b_rv"];
    MPSGraphTensor *b_cx = px > 0u ? [g2 placeholderWithShape:xshape dataType:MPSDataTypeFloat32 name:@"b_cx"] : nil;
    MPSGraphTensor *b_cy = py > 0u ? [g2 placeholderWithShape:yshape dataType:MPSDataTypeFloat32 name:@"b_cy"] : nil;
    MPSGraphTensor *b_cz = pz > 0u ? [g2 placeholderWithShape:zshape dataType:MPSDataTypeFloat32 name:@"b_cz"] : nil;
    MPSGraphTensor *bdxx = mg_fd8_axis(g2, b_rc, 4, 3, nx, idx * idx);
    MPSGraphTensor *bdyy = mg_fd8_axis(g2, b_rc, 4, 2, ny, idy * idy);
    MPSGraphTensor *bdzz = mg_fd8_axis(g2, b_rc, 4, 1, nz, idz * idz);
    MPSGraphTensor *b_cxo = nil, *b_cyo = nil, *b_czo = nil;
    if (px > 0u) mg_ac_cpml_axis(g2, b_rc, bdxx, b_cx, 3, nx, px, idx, st->cpml_1d.cx, &bdxx, &b_cxo);
    if (py > 0u) mg_ac_cpml_axis(g2, b_rc, bdyy, b_cy, 2, ny, py, idy, st->cpml_1d.cy, &bdyy, &b_cyo);
    if (pz > 0u) mg_ac_cpml_axis(g2, b_rc, bdzz, b_cz, 1, nz, pz, idz, st->cpml_1d.cz, &bdzz, &b_czo);
    MPSGraphTensor *blap = [g2 additionWithPrimaryTensor:[g2 additionWithPrimaryTensor:bdxx secondaryTensor:bdyy name:nil] secondaryTensor:bdzz name:nil];
    MPSGraphTensor *bvp2 = [g2 multiplicationWithPrimaryTensor:b_vp secondaryTensor:b_vp name:nil];
    MPSGraphTensor *brn = [g2 additionWithPrimaryTensor:[g2 subtractionWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:[g2 constantWithScalar:2.0 dataType:MPSDataTypeFloat32] secondaryTensor:b_rc name:nil] secondaryTensor:b_rp name:nil]
                                        secondaryTensor:[g2 multiplicationWithPrimaryTensor:[g2 multiplicationWithPrimaryTensor:[g2 constantWithScalar:(double)dt2 dataType:MPSDataTypeFloat32] secondaryTensor:bvp2 name:nil] secondaryTensor:blap name:nil] name:nil];
    MPSGraphTensor *b_rn = [g2 reshapeTensor:[g2 scatterWithDataTensor:[g2 reshapeTensor:brn withShape:@[ @(nc) ] name:nil]
                                                         updatesTensor:b_rv
                                                         indicesTensor:mg_const_i32(g2, ridx, d->n_rec, @[ @(d->n_rec) ])
                                                                  axis:0 mode:MPSGraphScatterModeAdd name:nil]
                                   withShape:ushape name:@"b_rn"];
    free(ridx);
    MPSGraphTensor *msk_t = mg_const_f32(g2, imask, nc, ushape);
    MPSGraphTensor *sh_m = [g2 multiplicationWithPrimaryTensor:b_sh secondaryTensor:msk_t name:nil];
    MPSGraphTensor *b_imo = [g2 additionWithPrimaryTensor:b_im secondaryTensor:[g2 multiplicationWithPrimaryTensor:sh_m secondaryTensor:b_rn name:nil] name:@"b_imo"];
    MPSGraphTensor *b_ilo = [g2 additionWithPrimaryTensor:b_il secondaryTensor:[g2 multiplicationWithPrimaryTensor:sh_m secondaryTensor:sh_m name:nil] name:@"b_ilo"];

    // Graph 3: Normalize image / (illum + eps) inside interior mask.
    MPSGraph *g3 = [MPSGraph new];
    MPSGraphTensor *n_im = [g3 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"n_im"];
    MPSGraphTensor *n_il = [g3 placeholderWithShape:ushape dataType:MPSDataTypeFloat32 name:@"n_il"];
    MPSGraphTensor *n_msk = mg_const_f32(g3, imask, nc, ushape);
    free(imask);
    MPSGraphTensor *n_den = [g3 additionWithPrimaryTensor:n_il secondaryTensor:[g3 constantWithScalar:(double)d->illum_eps dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *n_out = [g3 multiplicationWithPrimaryTensor:[g3 divisionWithPrimaryTensor:n_im secondaryTensor:n_den name:nil]
                                                secondaryTensor:n_msk name:@"n_out"];

    MPSGraphTensorData *td_vp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->in_buf[VS_BASE][0] shape:ushape dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_x[2] = {
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx0 shape:xshape dataType:MPSDataTypeFloat32] : nil,
        px > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpx1 shape:xshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_y[2] = {
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy0 shape:yshape dataType:MPSDataTypeFloat32] : nil,
        py > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpy1 shape:yshape dataType:MPSDataTypeFloat32] : nil
    };
    MPSGraphTensorData *td_z[2] = {
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz0 shape:zshape dataType:MPSDataTypeFloat32] : nil,
        pz > 0u ? [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_cpz1 shape:zshape dataType:MPSDataTypeFloat32] : nil
    };

    // Note: MPSGraphTensorData initWithMTLBuffer always starts at offset 0 on macOS;
    // instead allocate nt separate buffers in mg_step_bufs (lightweight, total <= 42 MB).
    NSMutableArray<MPSGraphTensorData *> *fwd_tds = [NSMutableArray arrayWithCapacity:nt + 2u];
    for (uint32_t t = 0u; t < nt + 2u; t++) {
        id<MTLBuffer> fb = new_shared_buf(nc * sizeof(float));
        if (fb == nil) return;
        memset(fb.contents, 0, nc * sizeof(float));
        [st->mg_step_bufs addObject:fb];
        [fwd_tds addObject:[[MPSGraphTensorData alloc] initWithMTLBuffer:fb shape:ushape dataType:MPSDataTypeFloat32]];
    }

    NSMutableArray<NSDictionary *> *f1 = [NSMutableArray arrayWithCapacity:nt];
    NSMutableArray<NSDictionary *> *r1 = [NSMutableArray arrayWithCapacity:nt];
    for (uint32_t t = 0u; t < nt; t++) {
        uint32_t b0 = t & 1u, b1 = b0 ^ 1u;
        MPSGraphTensorData *td_sv = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mg_step_bufs[t] shape:@[ @1 ] dataType:MPSDataTypeFloat32];
        NSMutableDictionary *fd = [NSMutableDictionary dictionaryWithDictionary:@{
            f_up : fwd_tds[t], f_uc : fwd_tds[t + 1u], f_vp : td_vp, f_sv : td_sv
        }];
        NSMutableDictionary *rd = [NSMutableDictionary dictionaryWithDictionary:@{
            f_un : fwd_tds[t + 2u]
        }];
        if (px > 0u) { fd[f_cx] = td_x[b0]; rd[f_cxo] = td_x[b1]; }
        if (py > 0u) { fd[f_cy] = td_y[b0]; rd[f_cyo] = td_y[b1]; }
        if (pz > 0u) { fd[f_cz] = td_z[b0]; rd[f_czo] = td_z[b1]; }
        [f1 addObject:fd];
        [r1 addObject:rd];
    }

    MPSGraphTensorData *td_r[3] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_rtm_r0 shape:ushape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_rtm_r1 shape:ushape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_rtm_r2 shape:ushape dataType:MPSDataTypeFloat32]
    };
    MPSGraphTensorData *td_im[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_rtm_img_alt shape:ushape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][0] shape:ushape dataType:MPSDataTypeFloat32]
    };
    MPSGraphTensorData *td_il[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][1] shape:ushape dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_rtm_ill_alt shape:ushape dataType:MPSDataTypeFloat32]
    };

    NSMutableArray<NSDictionary *> *f2 = [NSMutableArray arrayWithCapacity:nt];
    NSMutableArray<NSDictionary *> *r2 = [NSMutableArray arrayWithCapacity:nt];
    for (uint32_t k = 0u; k < nt; k++) {
        uint32_t b0 = k & 1u, b1 = b0 ^ 1u;
        MPSGraphTensorData *td_rv = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->mg_step_bufs[nt + k] shape:@[ @(d->n_rec) ] dataType:MPSDataTypeFloat32];
        NSMutableDictionary *fd = [NSMutableDictionary dictionaryWithDictionary:@{
            b_rp : td_r[k % 3u], b_rc : td_r[(k + 1u) % 3u], b_vp : td_vp,
            b_sh : fwd_tds[nt + 1u - k], b_im : td_im[b0], b_il : td_il[b0], b_rv : td_rv
        }];
        NSMutableDictionary *rd = [NSMutableDictionary dictionaryWithDictionary:@{
            b_rn : td_r[(k + 2u) % 3u], b_imo : td_im[b1], b_ilo : td_il[b1]
        }];
        if (px > 0u) { fd[b_cx] = td_x[b0]; rd[b_cxo] = td_x[b1]; }
        if (py > 0u) { fd[b_cy] = td_y[b0]; rd[b_cyo] = td_y[b1]; }
        if (pz > 0u) { fd[b_cz] = td_z[b0]; rd[b_czo] = td_z[b1]; }
        [f2 addObject:fd];
        [r2 addObject:rd];
    }
    // After even nt steps, accumulated unnormalized image is in td_im[0] (mg_rtm_img_alt),
    // illum is in td_il[0] (out_buf[1]). Graph 3 writes normalized image into td_im[1] (out_buf[0]).
    NSDictionary *f3 = @{ n_im : td_im[nt & 1u], n_il : td_il[nt & 1u] };
    NSDictionary *r3 = @{ n_out : td_im[1] };

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            BMVsGeoCand *c = compile_mpsg_cand(nm, g1, f1, r1, opts[oi], ex);
            BMVsGeoCand *c2 = compile_mpsg_cand(nm, g2, f2, r2, opts[oi], ex);
            BMVsGeoCand *c3 = compile_mpsg_cand(nm, g3, @[ f3 ], @[ r3 ], opts[oi], ex);
            if (c != nil && c2 != nil && c3 != nil) {
                c.graph2 = c2.graph; c.exec2 = c2.exec;
                c.stepFeeds2 = c2.stepFeeds; c.stepRes2 = c2.stepRes;
                c.execIns2 = c2.execIns; c.execOuts2 = c2.execOuts;
                c.graph3 = c3.graph; c.exec3 = c3.exec;
                c.feeds3 = f3; c.res3 = r3;
                if (ex) { c.execIn3 = c3.execIns[0]; c.execOut3 = c3.execOuts[0]; }
                [st->cands addObject:c];
            }
        }
    }
}

static void add_mpsg_kirchhoff(gv_state *st)
{
    const bm_geo_kirchhoff_desc *d = &st->kir_desc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t nt = d->n_traces, ns = d->n_samples;
    const size_t nc = st->ncells;
    const uint32_t chunk = (nt >= 32u && (nt % 32u) == 0u) ? 32u
                         : ((nt >= 16u && (nt % 16u) == 0u) ? 16u : nt);
    const uint32_t nchunks = nt / chunk;
    st->kir_chunk = chunk;

    st->mg_kir_img_alt = new_shared_buf(nc * sizeof(float));
    if (st->mg_kir_img_alt == nil) return;

    // Precompute image grid coordinates [nc] (px, py, pz) and inv_v [nc].
    float *pxa = (float *)malloc(nc * sizeof(float));
    float *pya = (float *)malloc(nc * sizeof(float));
    float *pza = (float *)malloc(nc * sizeof(float));
    float *iva = (float *)malloc(nc * sizeof(float));
    if (!pxa || !pya || !pza || !iva) {
        free(pxa); free(pya); free(pza); free(iva);
        return;
    }
    const float *vrms = (const float *)st->in_buf[VS_BASE][3].contents;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t id = ((size_t)z * ny + y) * nx + x;
                pxa[id] = d->ox + (float)x * d->dx;
                pya[id] = d->oy + (float)y * d->dy;
                pza[id] = d->oz + (float)z * d->dz;
                iva[id] = 1.0f / vrms[id];
            }
        }
    }

    // Per-chunk buffers for traces [chunk, ns], src [chunk, 3], rec [chunk, 3].
    const float *tr_all = (const float *)st->in_buf[VS_BASE][0].contents;
    const float *sp_all = (const float *)st->in_buf[VS_BASE][1].contents;
    const float *rp_all = (const float *)st->in_buf[VS_BASE][2].contents;
    st->mg_step_bufs = [NSMutableArray arrayWithCapacity:3u * nchunks];
    for (uint32_t c = 0u; c < nchunks; c++) {
        id<MTLBuffer> tb = new_shared_buf((size_t)chunk * ns * sizeof(float));
        id<MTLBuffer> sb = new_shared_buf((size_t)chunk * 3u * sizeof(float));
        id<MTLBuffer> rb = new_shared_buf((size_t)chunk * 3u * sizeof(float));
        if (!tb || !sb || !rb) { free(pxa); free(pya); free(pza); free(iva); return; }
        memcpy(tb.contents, tr_all + (size_t)c * chunk * ns, (size_t)chunk * ns * sizeof(float));
        memcpy(sb.contents, sp_all + (size_t)c * chunk * 3u, (size_t)chunk * 3u * sizeof(float));
        memcpy(rb.contents, rp_all + (size_t)c * chunk * 3u, (size_t)chunk * 3u * sizeof(float));
        [st->mg_step_bufs addObject:tb];
        [st->mg_step_bufs addObject:sb];
        [st->mg_step_bufs addObject:rb];
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *acc_in = [g placeholderWithShape:@[ @(nc) ] dataType:MPSDataTypeFloat32 name:@"acc"];
    MPSGraphTensor *tr_in = [g placeholderWithShape:@[ @(chunk * ns) ] dataType:MPSDataTypeFloat32 name:@"tr"];
    MPSGraphTensor *sp_in = [g placeholderWithShape:@[ @(chunk), @3 ] dataType:MPSDataTypeFloat32 name:@"sp"];
    MPSGraphTensor *rp_in = [g placeholderWithShape:@[ @(chunk), @3 ] dataType:MPSDataTypeFloat32 name:@"rp"];

    MPSGraphTensor *px_t = mg_const_f32(g, pxa, nc, @[ @1, @(nc) ]);
    MPSGraphTensor *py_t = mg_const_f32(g, pya, nc, @[ @1, @(nc) ]);
    MPSGraphTensor *pz_t = mg_const_f32(g, pza, nc, @[ @1, @(nc) ]);
    MPSGraphTensor *iv_t = mg_const_f32(g, iva, nc, @[ @1, @(nc) ]);
    free(pxa); free(pya); free(pza); free(iva);

    MPSGraphTensor *sx = [g sliceTensor:sp_in dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *sy = [g sliceTensor:sp_in dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *sz = [g sliceTensor:sp_in dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *rx = [g sliceTensor:rp_in dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *ry = [g sliceTensor:rp_in dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *rz = [g sliceTensor:rp_in dimension:1 start:2 length:1 name:nil];

    MPSGraphTensor *dxs = [g subtractionWithPrimaryTensor:px_t secondaryTensor:sx name:nil];
    MPSGraphTensor *dys = [g subtractionWithPrimaryTensor:py_t secondaryTensor:sy name:nil];
    MPSGraphTensor *dzs = [g subtractionWithPrimaryTensor:pz_t secondaryTensor:sz name:nil];
    MPSGraphTensor *dxr = [g subtractionWithPrimaryTensor:px_t secondaryTensor:rx name:nil];
    MPSGraphTensor *dyr = [g subtractionWithPrimaryTensor:py_t secondaryTensor:ry name:nil];
    MPSGraphTensor *dzr = [g subtractionWithPrimaryTensor:pz_t secondaryTensor:rz name:nil];

    MPSGraphTensor *rs = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dxs secondaryTensor:dxs name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dys secondaryTensor:dys name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dzs secondaryTensor:dzs name:nil] name:nil] name:nil];
    MPSGraphTensor *rr = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dxr secondaryTensor:dxr name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dyr secondaryTensor:dyr name:nil] name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dzr secondaryTensor:dzr name:nil] name:nil] name:nil];

    MPSGraphTensor *u = [g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:[g additionWithPrimaryTensor:rs secondaryTensor:rr name:nil] secondaryTensor:iv_t name:nil] secondaryTensor:[g constantWithScalar:(double)d->t0 dataType:MPSDataTypeFloat32] name:nil]
                                           secondaryTensor:[g constantWithScalar:(double)(1.0f / d->dt) dataType:MPSDataTypeFloat32] name:nil];
    MPSGraphTensor *z_c = [g constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *umax_c = [g constantWithScalar:(double)(float)(ns - 1u) dataType:MPSDataTypeFloat32];
    MPSGraphTensor *in_t = [g logicalANDWithPrimaryTensor:[g greaterThanOrEqualToWithPrimaryTensor:u secondaryTensor:z_c name:nil]
                                          secondaryTensor:[g lessThanOrEqualToWithPrimaryTensor:u secondaryTensor:umax_c name:nil] name:nil];
    MPSGraphTensor *uc = [g minimumWithPrimaryTensor:[g maximumWithPrimaryTensor:u secondaryTensor:z_c name:nil] secondaryTensor:umax_c name:nil];
    MPSGraphTensor *uf = [g floorWithTensor:uc name:nil];
    MPSGraphTensor *frac = [g subtractionWithPrimaryTensor:uc secondaryTensor:uf name:nil];
    MPSGraphTensor *k0 = [g castTensor:uf toType:MPSDataTypeInt32 name:nil];
    MPSGraphTensor *k1 = [g minimumWithPrimaryTensor:[g additionWithPrimaryTensor:k0 secondaryTensor:[g constantWithScalar:1 dataType:MPSDataTypeInt32] name:nil]
                                     secondaryTensor:[g constantWithScalar:(double)(ns - 1u) dataType:MPSDataTypeInt32] name:nil];

    int32_t *base_off = (int32_t *)malloc((size_t)chunk * sizeof(int32_t));
    if (base_off == NULL) return;
    for (uint32_t m = 0u; m < chunk; m++) base_off[m] = (int32_t)(m * ns);
    MPSGraphTensor *bo_t = mg_const_i32(g, base_off, chunk, @[ @(chunk), @1 ]);
    free(base_off);
    MPSGraphTensor *i0 = [g reshapeTensor:[g additionWithPrimaryTensor:bo_t secondaryTensor:k0 name:nil] withShape:@[ @(chunk * nc) ] name:nil];
    MPSGraphTensor *i1 = [g reshapeTensor:[g additionWithPrimaryTensor:bo_t secondaryTensor:k1 name:nil] withShape:@[ @(chunk * nc) ] name:nil];
    MPSGraphTensor *v0 = [g reshapeTensor:[g gatherAlongAxis:0 withUpdatesTensor:tr_in indicesTensor:i0 name:nil] withShape:@[ @(chunk), @(nc) ] name:nil];
    MPSGraphTensor *v1 = [g reshapeTensor:[g gatherAlongAxis:0 withUpdatesTensor:tr_in indicesTensor:i1 name:nil] withShape:@[ @(chunk), @(nc) ] name:nil];
    MPSGraphTensor *val = [g additionWithPrimaryTensor:v0 secondaryTensor:[g multiplicationWithPrimaryTensor:frac secondaryTensor:[g subtractionWithPrimaryTensor:v1 secondaryTensor:v0 name:nil] name:nil] name:nil];

    // Obliquity, 3D spreading, and cosine aperture taper.
    MPSGraphTensor *rmin_c = [g constantWithScalar:(double)d->r_min dataType:MPSDataTypeFloat32];
    MPSGraphTensor *rsc = [g maximumWithPrimaryTensor:rs secondaryTensor:rmin_c name:nil];
    MPSGraphTensor *rrc = [g maximumWithPrimaryTensor:rr secondaryTensor:rmin_c name:nil];
    MPSGraphTensor *ob = [g multiplicationWithPrimaryTensor:[g constantWithScalar:0.5 dataType:MPSDataTypeFloat32]
                                            secondaryTensor:[g additionWithPrimaryTensor:[g divisionWithPrimaryTensor:[g maximumWithPrimaryTensor:dzs secondaryTensor:z_c name:nil] secondaryTensor:rsc name:nil]
                                                                         secondaryTensor:[g divisionWithPrimaryTensor:[g maximumWithPrimaryTensor:dzr secondaryTensor:z_c name:nil] secondaryTensor:rrc name:nil] name:nil] name:nil];
    MPSGraphTensor *wt = [g divisionWithPrimaryTensor:ob secondaryTensor:[g multiplicationWithPrimaryTensor:rsc secondaryTensor:rrc name:nil] name:nil];
    if (d->aperture_max > 0.0f) {
        MPSGraphTensor *half_c = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *mx = [g multiplicationWithPrimaryTensor:half_c secondaryTensor:[g additionWithPrimaryTensor:sx secondaryTensor:rx name:nil] name:nil];
        MPSGraphTensor *my = [g multiplicationWithPrimaryTensor:half_c secondaryTensor:[g additionWithPrimaryTensor:sy secondaryTensor:ry name:nil] name:nil];
        MPSGraphTensor *dmx = [g subtractionWithPrimaryTensor:px_t secondaryTensor:mx name:nil];
        MPSGraphTensor *dmy = [g subtractionWithPrimaryTensor:py_t secondaryTensor:my name:nil];
        MPSGraphTensor *hm = [g squareRootWithTensor:[g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dmx secondaryTensor:dmx name:nil] secondaryTensor:[g multiplicationWithPrimaryTensor:dmy secondaryTensor:dmy name:nil] name:nil] name:nil];
        MPSGraphTensor *am_c = [g constantWithScalar:(double)d->aperture_max dataType:MPSDataTypeFloat32];
        MPSGraphTensor *at_c = [g constantWithScalar:(double)d->aperture_taper dataType:MPSDataTypeFloat32];
        MPSGraphTensor *inv_ap_c = [g constantWithScalar:(double)(d->aperture_max > d->aperture_taper ? ((float)GV_PI / (d->aperture_max - d->aperture_taper)) : 0.0f) dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t_cos = [g multiplicationWithPrimaryTensor:half_c secondaryTensor:[g additionWithPrimaryTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32] secondaryTensor:[g cosWithTensor:[g multiplicationWithPrimaryTensor:[g subtractionWithPrimaryTensor:hm secondaryTensor:at_c name:nil] secondaryTensor:inv_ap_c name:nil] name:nil] name:nil] name:nil];
        MPSGraphTensor *taper = [g selectWithPredicateTensor:[g greaterThanOrEqualToWithPrimaryTensor:hm secondaryTensor:am_c name:nil]
                                         truePredicateTensor:z_c
                                        falsePredicateTensor:[g selectWithPredicateTensor:[g lessThanOrEqualToWithPrimaryTensor:hm secondaryTensor:at_c name:nil]
                                                                      truePredicateTensor:[g constantWithScalar:1.0 dataType:MPSDataTypeFloat32]
                                                                     falsePredicateTensor:t_cos name:nil] name:nil];
        wt = [g multiplicationWithPrimaryTensor:wt secondaryTensor:taper name:nil];
    }
    MPSGraphTensor *contrib = [g selectWithPredicateTensor:in_t
                                       truePredicateTensor:[g multiplicationWithPrimaryTensor:wt secondaryTensor:val name:nil]
                                      falsePredicateTensor:z_c name:nil];
    MPSGraphTensor *sum_c = [g squeezeTensor:[g reductionSumWithTensor:contrib axis:0 name:nil] axis:0 name:nil];
    MPSGraphTensor *acc_out = [g additionWithPrimaryTensor:acc_in secondaryTensor:sum_c name:@"acc_out"];

    // Ping-pong so final write lands in out_buf[VS_BASE][0]!
    MPSGraphTensorData *td_a[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->out_buf[VS_BASE][0] shape:@[ @(nc) ] dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_kir_img_alt shape:@[ @(nc) ] dataType:MPSDataTypeFloat32]
    };
    uint32_t start_bank = (nchunks & 1u) ? 1u : 0u;
    NSMutableArray<NSDictionary *> *feeds = [NSMutableArray arrayWithCapacity:nchunks];
    NSMutableArray<NSDictionary *> *res = [NSMutableArray arrayWithCapacity:nchunks];
    for (uint32_t c = 0u; c < nchunks; c++) {
        uint32_t b0 = (start_bank + c) & 1u, b1 = b0 ^ 1u;
        MPSGraphTensorData *td_tr = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_step_bufs[3u * c] shape:@[ @(chunk * ns) ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_sp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_step_bufs[3u * c + 1u] shape:@[ @(chunk), @3 ] dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *td_rp = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->mg_step_bufs[3u * c + 2u] shape:@[ @(chunk), @3 ] dataType:MPSDataTypeFloat32];
        [feeds addObject:@{ acc_in : td_a[b0], tr_in : td_tr, sp_in : td_sp, rp_in : td_rp }];
        [res addObject:@{ acc_out : td_a[b1] }];
    }

    const MPSGraphOptimization opts[2] = {MPSGraphOptimizationLevel1, MPSGraphOptimizationLevel0};
    const char *olbl[2] = {"L1", "L0"};
    for (int oi = 0; oi < 2; oi++) {
        for (int ex = 0; ex < 2; ex++) {
            NSString *nm = [NSString stringWithFormat:@"mpsg.%s%s", ex ? "ex" : "", olbl[oi]];
            BMVsGeoCand *c = compile_mpsg_cand(nm, g, feeds, res, opts[oi], ex);
            if (c != nil) [st->cands addObject:c];
        }
    }
}

// ---------------------------------------------------------------------------
// Execution, Verification, Corrupt Testing, Timing, and Preparation
// ---------------------------------------------------------------------------

static void reset_side_inputs(gv_state *st, int side)
{
    if (st->which == GV_ACOUSTIC_GPU || st->which == GV_ACOUSTIC_SHOTS_HETERO) {
        memcpy(st->out_buf[side][0].contents, st->init_out0, st->out_bytes[0]);
        memcpy(st->out_buf[side][1].contents, st->init_out1, st->out_bytes[1]);
        if (st->n_out > 2) memset(st->out_buf[side][2].contents, 0, st->out_bytes[2]);
        if (side == VS_BASE) {
            if (st->mg_cpx0 != nil) memset(st->mg_cpx0.contents, 0, st->mg_cpx0.length);
            if (st->mg_cpy0 != nil) memset(st->mg_cpy0.contents, 0, st->mg_cpy0.length);
            if (st->mg_cpz0 != nil) memset(st->mg_cpz0.contents, 0, st->mg_cpz0.length);
        }
    } else if (st->which == GV_ELASTIC_GPU) {
        memcpy(st->out_buf[side][0].contents, st->init_out0, st->out_bytes[0]);
        memcpy(st->out_buf[side][1].contents, st->init_out1, st->out_bytes[1]);
        if (st->n_out > 2) memset(st->out_buf[side][2].contents, 0, st->out_bytes[2]);
        if (side == VS_BASE) {
            if (st->mg_cpx0 != nil) memset(st->mg_cpx0.contents, 0, st->mg_cpx0.length);
            if (st->mg_cpy0 != nil) memset(st->mg_cpy0.contents, 0, st->mg_cpy0.length);
            if (st->mg_cpz0 != nil) memset(st->mg_cpz0.contents, 0, st->mg_cpz0.length);
        }
    } else {
        for (int i = 0; i < st->n_out; i++) {
            memset(st->out_buf[side][i].contents, 0, st->out_bytes[i]);
        }
    }
}

static bm_status run_ours_once(gv_state *st)
{
    // Always pass info == NULL in hot execution loops (per hardening rules).
    switch (st->which) {
    case GV_ACOUSTIC_GPU:
    case GV_ACOUSTIC_SHOTS_HETERO:
        return bm_gpu_geo_acoustic_fdtd_f32(
            st->ctx, &st->ac_desc,
            (__bridge void *)st->in_buf[VS_OURS][0],
            (__bridge void *)st->out_buf[VS_OURS][0],
            (__bridge void *)st->out_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][2],
            NULL, NULL,
            st->n_out > 2 ? (__bridge void *)st->out_buf[VS_OURS][2] : NULL,
            NULL, NULL);
    case GV_ELASTIC_GPU:
        return bm_gpu_geo_elastic_fdtd_f32(
            st->ctx, &st->el_desc,
            (__bridge void *)st->in_buf[VS_OURS][0],
            (__bridge void *)st->out_buf[VS_OURS][0],
            (__bridge void *)st->out_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][1],
            NULL, NULL,
            st->n_out > 2 ? (__bridge void *)st->out_buf[VS_OURS][2] : NULL,
            NULL, NULL);
    case GV_RTM_GPU:
        return bm_gpu_geo_rtm_f32(
            st->ctx, &st->rtm_desc,
            (__bridge void *)st->in_buf[VS_OURS][0],
            (__bridge void *)st->in_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][2],
            (__bridge void *)st->in_buf[VS_OURS][3],
            (__bridge void *)st->out_buf[VS_OURS][0],
            (__bridge void *)st->out_buf[VS_OURS][1],
            NULL, NULL);
    case GV_EIKONAL_GPU:
        return bm_gpu_geo_eikonal3d_f32(
            st->ctx, &st->eik_desc,
            (__bridge void *)st->in_buf[VS_OURS][0],
            (__bridge void *)st->in_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][2],
            (__bridge void *)st->out_buf[VS_OURS][0],
            NULL, NULL);
    case GV_KIRCHHOFF_HETERO:
        return bm_gpu_geo_kirchhoff_f32(
            st->ctx, &st->kir_desc,
            (__bridge void *)st->in_buf[VS_OURS][0],
            (__bridge void *)st->in_buf[VS_OURS][1],
            (__bridge void *)st->in_buf[VS_OURS][2],
            (__bridge void *)st->in_buf[VS_OURS][3],
            NULL, NULL,
            (__bridge void *)st->out_buf[VS_OURS][0],
            NULL, NULL);
    }
    return BM_ERR_ARG;
}

static void encode_blit_zero(MPSCommandBuffer *mcb, id<MTLBuffer> buf)
{
    if (buf == nil) return;
    id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
    if (bl != nil) {
        [bl fillBuffer:buf range:NSMakeRange(0u, buf.length) value:0];
        [bl endEncoding];
    }
}

static bm_status run_mpsg_once(gv_state *st, BMVsGeoCand *cand, int use_event)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_gv_queue];
        if (mcb == nil) return BM_ERR_METAL;

        if (st->which == GV_RTM_GPU) {
            encode_blit_zero(mcb, st->mg_rtm_r0);
            encode_blit_zero(mcb, st->mg_rtm_r1);
            encode_blit_zero(mcb, st->mg_rtm_img_alt);
            encode_blit_zero(mcb, st->out_buf[VS_BASE][1]);
            encode_blit_zero(mcb, st->mg_cpx0);
            encode_blit_zero(mcb, st->mg_cpy0);
            encode_blit_zero(mcb, st->mg_cpz0);

            NSUInteger nf = cand.stepFeeds.count;
            for (NSUInteger s = 0u; s < nf; s++) {
                if (cand.useExec) {
                    [cand.exec encodeToCommandBuffer:mcb
                                         inputsArray:cand.execIns[s]
                                        resultsArray:cand.execOuts[s]
                                 executionDescriptor:nil];
                } else {
                    [cand.graph encodeToCommandBuffer:mcb
                                                feeds:cand.stepFeeds[s]
                                     targetOperations:nil
                                    resultsDictionary:cand.stepRes[s]
                                  executionDescriptor:cand.execDesc];
                }
            }
            // Reset CPML state before backward adjoint propagation.
            encode_blit_zero(mcb, st->mg_cpx0);
            encode_blit_zero(mcb, st->mg_cpy0);
            encode_blit_zero(mcb, st->mg_cpz0);

            NSUInteger nb = cand.stepFeeds2.count;
            for (NSUInteger s = 0u; s < nb; s++) {
                if (cand.useExec) {
                    [cand.exec2 encodeToCommandBuffer:mcb
                                          inputsArray:cand.execIns2[s]
                                         resultsArray:cand.execOuts2[s]
                                  executionDescriptor:nil];
                } else {
                    [cand.graph2 encodeToCommandBuffer:mcb
                                                 feeds:cand.stepFeeds2[s]
                                      targetOperations:nil
                                     resultsDictionary:cand.stepRes2[s]
                                   executionDescriptor:cand.execDesc];
                }
            }
            if (cand.useExec) {
                [cand.exec3 encodeToCommandBuffer:mcb
                                      inputsArray:cand.execIn3
                                     resultsArray:cand.execOut3
                              executionDescriptor:nil];
            } else {
                [cand.graph3 encodeToCommandBuffer:mcb
                                             feeds:cand.feeds3
                                  targetOperations:nil
                                 resultsDictionary:cand.res3
                               executionDescriptor:cand.execDesc];
            }
            if ((nb & 1u) != 0u) {
                id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
                if (bl != nil) {
                    [bl copyFromBuffer:st->mg_rtm_ill_alt sourceOffset:0u
                              toBuffer:st->out_buf[VS_BASE][1] destinationOffset:0u
                                  size:st->out_bytes[1]];
                    [bl endEncoding];
                }
            }
            return wait_cb_gv(mcb, use_event);
        }

        if (st->which == GV_KIRCHHOFF_HETERO) {
            NSUInteger nc_chunks = cand.stepFeeds.count;
            encode_blit_zero(mcb, (nc_chunks & 1u) ? st->mg_kir_img_alt
                                                   : st->out_buf[VS_BASE][0]);
        }

        NSUInteger nsteps = cand.stepFeeds.count;
        for (NSUInteger s = 0u; s < nsteps; s++) {
            if (cand.useExec) {
                [cand.exec encodeToCommandBuffer:mcb
                                     inputsArray:cand.execIns[s]
                                    resultsArray:cand.execOuts[s]
                             executionDescriptor:nil];
            } else {
                [cand.graph encodeToCommandBuffer:mcb
                                            feeds:cand.stepFeeds[s]
                                 targetOperations:nil
                                resultsDictionary:cand.stepRes[s]
                              executionDescriptor:cand.execDesc];
            }
        }
        if ((st->which == GV_ACOUSTIC_GPU || st->which == GV_ACOUSTIC_SHOTS_HETERO) &&
            (st->mg_ac_end0 != st->out_buf[VS_BASE][0] ||
             st->mg_ac_end1 != st->out_buf[VS_BASE][1] || (nsteps & 1u) != 0u)) {
            id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
            if (bl != nil) {
                if (st->mg_ac_end0 != st->out_buf[VS_BASE][0]) {
                    [bl copyFromBuffer:st->mg_ac_end0 sourceOffset:0u
                              toBuffer:st->out_buf[VS_BASE][0] destinationOffset:0u
                                  size:st->out_bytes[0]];
                }
                if (st->mg_ac_end1 != st->out_buf[VS_BASE][1]) {
                    [bl copyFromBuffer:st->mg_ac_end1 sourceOffset:0u
                              toBuffer:st->out_buf[VS_BASE][1] destinationOffset:0u
                                  size:st->out_bytes[1]];
                }
                if ((nsteps & 1u) != 0u) {
                    if (st->mg_cpx1 != nil) {
                        [bl copyFromBuffer:st->mg_cpx1 sourceOffset:0u
                                  toBuffer:st->mg_cpx0 destinationOffset:0u
                                      size:st->mg_cpx0.length];
                    }
                    if (st->mg_cpy1 != nil) {
                        [bl copyFromBuffer:st->mg_cpy1 sourceOffset:0u
                                  toBuffer:st->mg_cpy0 destinationOffset:0u
                                      size:st->mg_cpy0.length];
                    }
                    if (st->mg_cpz1 != nil) {
                        [bl copyFromBuffer:st->mg_cpz1 sourceOffset:0u
                                  toBuffer:st->mg_cpz0 destinationOffset:0u
                                      size:st->mg_cpz0.length];
                    }
                }
                [bl endEncoding];
            }
        }
        if (st->which == GV_ELASTIC_GPU && (nsteps & 1u) != 0u) {
            id<MTLBlitCommandEncoder> bl = [mcb blitCommandEncoder];
            if (bl != nil) {
                [bl copyFromBuffer:st->mg_alt0 sourceOffset:0u
                          toBuffer:st->out_buf[VS_BASE][0] destinationOffset:0u
                              size:st->out_bytes[0]];
                [bl copyFromBuffer:st->mg_alt1 sourceOffset:0u
                          toBuffer:st->out_buf[VS_BASE][1] destinationOffset:0u
                              size:st->out_bytes[1]];
                if (st->mg_cpx1 != nil) {
                    [bl copyFromBuffer:st->mg_cpx1 sourceOffset:0u
                              toBuffer:st->mg_cpx0 destinationOffset:0u
                                  size:st->mg_cpx0.length];
                }
                if (st->mg_cpy1 != nil) {
                    [bl copyFromBuffer:st->mg_cpy1 sourceOffset:0u
                              toBuffer:st->mg_cpy0 destinationOffset:0u
                                  size:st->mg_cpy0.length];
                }
                if (st->mg_cpz1 != nil) {
                    [bl copyFromBuffer:st->mg_cpz1 sourceOffset:0u
                              toBuffer:st->mg_cpz0 destinationOffset:0u
                                  size:st->mg_cpz0.length];
                }
                [bl endEncoding];
            }
        }
        return wait_cb_gv(mcb, use_event);
    }
}

static bm_status run_cand_once(gv_state *st, BMVsGeoCand *cand, int use_event)
{
    if (cand.kind == GV_CAND_MPSG) {
        return run_mpsg_once(st, cand, use_event);
    }
    switch (st->which) {
    case GV_ACOUSTIC_GPU:
    case GV_ACOUSTIC_SHOTS_HETERO:
        base_acoustic_gcd(st, cand.kind == GV_CAND_VDSP_GCD10 ? 1 : 0);
        return BM_OK;
    case GV_ELASTIC_GPU:
        base_elastic_gcd(st);
        return BM_OK;
    case GV_RTM_GPU:
        base_rtm_gcd(st);
        return BM_OK;
    case GV_EIKONAL_GPU:
        base_eikonal_cpu(st, cand.kind == GV_CAND_GCD10 ? 1 : 0);
        return BM_OK;
    case GV_KIRCHHOFF_HETERO:
        base_kirchhoff_gcd(st, cand.kind == GV_CAND_VFORCE_GCD10 ? 1 : 0);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status trial_cand(gv_state *st, BMVsGeoCand *cand, int use_event,
                            double *wall_ns_out)
{
    uint64_t t_warm = bm_cpu_now_ns();
    do {
        bm_status rc = run_cand_once(st, cand, use_event);
        if (rc != BM_OK) return rc;
    } while (bm_cpu_now_ns() - t_warm < GV_TRIAL_WARM_NS);

    double samples[GV_TRIAL_SAMPLES];
    for (int i = 0; i < GV_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status rc = run_cand_once(st, cand, use_event);
        uint64_t t1 = bm_cpu_now_ns();
        if (rc != BM_OK) return rc;
        samples[i] = (double)(t1 - t0);
    }
    *wall_ns_out = median_double(samples, GV_TRIAL_SAMPLES);
    return BM_OK;
}

static void corrupt_side(gv_state *st, int side)
{
    float *p = (float *)st->out_buf[side][0].contents;
    if (p != NULL && st->ref0_n > 0u) p[0] = NAN;
}

static int check_slice_100pct(const float *got, const double *ref, size_t n,
                              double tol_rel, double tol_abs, size_t *nf_out,
                              double *rl_out, double *ma_out)
{
    size_t nf = 0u;
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            nf++;
            continue;
        }
        double e = fabs(g - r);
        e2 += e * e;
        r2 += r * r;
        if (e > ma) ma = e;
        double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    double rl = r2 > 0.0 ? sqrt(e2 / r2) : sqrt(e2);
    *nf_out = nf;
    *rl_out = rl;
    *ma_out = ma;
    return (nf == 0u) && (rl < tol_rel) && (ma < tol_abs + tol_rel * mr);
}

static int check_side(gv_state *st, int side, char *txt, size_t txt_sz)
{
    // Strict && tolerances on 100% of every output element.
    const double tol_rel = (st->which == GV_EIKONAL_GPU) ? 2.0e-4 : 2.0e-4;
    const double tol_abs = (st->which == GV_ELASTIC_GPU) ? 1.0e-3 : 1.0e-4;
    size_t nf0 = 0u, nf1 = 0u;
    double rl0 = 0.0, ma0 = 0.0, rl1 = 0.0, ma1 = 0.0;
    int ok0 = check_slice_100pct((const float *)st->out_buf[side][0].contents,
                                 st->ref0, st->ref0_n, tol_rel, tol_abs, &nf0,
                                 &rl0, &ma0);
    int ok1 = 1;
    if (st->ref1 != NULL && st->ref1_n > 0u) {
        ok1 = check_slice_100pct((const float *)st->out_buf[side][1].contents,
                                 st->ref1, st->ref1_n, tol_rel, tol_abs, &nf1,
                                 &rl1, &ma1);
    }
    snprintf(txt, txt_sz, "rel_l2=%.3e max_abs=%.3e nf=%zu (r0=%.2e r1=%.2e)",
             fmax(rl0, rl1), fmax(ma0, ma1), nf0 + nf1, rl0, rl1);
    return (ok0 && ok1) ? 1 : 0;
}

static bm_status gv_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    gv_state *st = (gv_state *)state;
    BMVsGeoCand *win = st->cands[(NSUInteger)st->base_idx];
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status rc = (side == VS_OURS)
                           ? run_ours_once(st)
                           : run_cand_once(st, win, win.useEvent);
        if (rc != BM_OK) return rc;
    }
    uint64_t t1 = bm_cpu_now_ns();
    *ns = t1 - t0;
    return BM_OK;
}

static void gv_release(void *state)
{
    gv_state *st = (gv_state *)state;
    if (st == NULL) return;
    if (st->ctx != NULL) {
        bm_gpu_geo_free(st->ctx);
        st->ctx = NULL;
    }
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 4; i++) st->in_buf[s][i] = nil;
        for (int i = 0; i < 3; i++) st->out_buf[s][i] = nil;
    }
    st->mg_alt0 = nil; st->mg_alt1 = nil; st->mg_alt2 = nil;
    st->mg_cpx0 = nil; st->mg_cpy0 = nil; st->mg_cpz0 = nil;
    st->mg_cpx1 = nil; st->mg_cpy1 = nil; st->mg_cpz1 = nil;
    st->mg_step_bufs = nil;
    st->mg_rtm_fwd_stack = nil;
    st->mg_rtm_r0 = nil; st->mg_rtm_r1 = nil; st->mg_rtm_r2 = nil;
    st->mg_rtm_img_alt = nil; st->mg_rtm_ill_alt = nil;
    st->mg_kir_img_alt = nil;
    st->mg_ac_end0 = nil;
    st->mg_ac_end1 = nil;
    st->cands = nil;
    free(st->cpml_1d.storage);
    free(st->init_out0);
    free(st->init_out1);
    free(st->cpu_scratch);
    free(st->eik_pinned);
    free(st->eik_blks);
    free(st->ref0);
    free(st->ref1);
    free(st);
}

static bm_status prep_fail(gv_state *st, bm_status rc, char *msg, size_t msz,
                           const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, msz, fmt, ap);
    va_end(ap);
    gv_release(st);
    return rc;
}

static int parse_dims_u32(const vs_request *req, uint32_t expected,
                          uint32_t *out)
{
    if (req->dim_count != (int)expected) return 0;
    for (uint32_t i = 0u; i < expected; i++) {
        if (req->dims[i] == 0u ||
            req->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            return 0;
        }
        out[i] = (uint32_t)req->dims[i];
    }
    return 1;
}

bm_status vs_geo_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL || request->name == NULL) {
        return BM_ERR_ARG;
    }
    bm_status status = open_gv_metal(message, message_size);
    if (status != BM_OK) return status;

    gv_state *st = (gv_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "vs_geo: state OOM");
        return BM_ERR_MEMORY;
    }
    st->corrupt = request->corrupt;
    st->calls = 1u;
    st->base_idx = -1;
    st->cands = [NSMutableArray new];

    const char *name = request->name;
    double ideal_bytes = 0.0, ideal_flops = 0.0;
    size_t extra_bytes = 0u;

    if (strcmp(name, "gpu.geo.acoustic_fdtd.f32") == 0 ||
        strcmp(name, "geo.hetero.acoustic_shots.f32") == 0) {
        const int is_shots = (strcmp(name, "geo.hetero.acoustic_shots.f32") == 0);
        uint32_t dm[5] = {0};
        if (!parse_dims_u32(request, is_shots ? 5u : 4u, dm)) {
            return prep_fail(st, BM_ERR_RANGE, message, message_size,
                             "%s: invalid dimensions (expected %s)", name,
                             is_shots ? "N_shotsxNxxNyxNzxN_steps"
                                      : "NxxNyxNzxN_steps");
        }
        uint32_t n_shots = is_shots ? dm[0] : 1u;
        uint32_t nx = is_shots ? dm[1] : dm[0];
        uint32_t ny = is_shots ? dm[2] : dm[1];
        uint32_t nz = is_shots ? dm[3] : dm[2];
        uint32_t n_steps = is_shots ? dm[4] : dm[3];
        st->which = is_shots ? GV_ACOUSTIC_SHOTS_HETERO : GV_ACOUSTIC_GPU;
        st->mode = is_shots ? BM_GEO_HETERO : BM_GEO_GPU;

        uint32_t min_d = nx < ny ? nx : ny;
        if (nz < min_d) min_d = nz;
        uint32_t pml = min_d >= 32u ? 6u : (min_d >= 16u ? 4u : 0u);
        bm_geo_acoustic_desc d = {0};
        d.nx = nx; d.ny = ny; d.nz = nz;
        d.n_steps = n_steps; d.n_shots = n_shots; d.n_rec = 0u;
        d.pml_x = pml; d.pml_y = pml; d.pml_z = pml;
        d.dx = 10.0f; d.dy = 10.0f; d.dz = 10.0f;
        d.dt = 0.7f * bm_geo_acoustic_cfl_dt(10.0f, 10.0f, 10.0f, 3000.0f);
        d.vp_ref = 2600.0f;
        d.pml_r0 = 1.0e-5f;
        d.pml_alpha_max = (float)(GV_PI * 15.0);
        d.pml_poly_m = 2.0f;
        status = bm_geo_acoustic_desc_check(&d);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: descriptor rejected (%s)", name,
                             bm_status_str(status));
        }
        st->ac_desc = d;
        st->ncells = (size_t)nx * ny * nz;
        gv_cpml_layout_init(nx, ny, nz, pml, pml, pml, 2u, &st->cpml_L);
        if (!gv_cpml_build(pml, pml, pml, d.dx, d.dy, d.dz, d.dt, d.vp_ref,
                           d.pml_r0, d.pml_alpha_max, d.pml_poly_m, 1,
                           &st->cpml_1d)) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: CPML coeff OOM", name);
        }
        size_t tot = (size_t)n_shots * st->ncells;
        st->n_in = 3;
        st->in_bytes[0] = st->ncells * sizeof(float);
        st->in_bytes[1] = (size_t)n_shots * 3u * sizeof(uint32_t);
        st->in_bytes[2] = (size_t)n_shots * n_steps * sizeof(float);
        st->n_out = pml > 0u ? 3 : 2;
        st->out_bytes[0] = tot * sizeof(float);
        st->out_bytes[1] = tot * sizeof(float);
        st->out_bytes[2] = bm_geo_acoustic_cpml_bytes(&d);
        st->ref0_n = tot;
        st->ref1_n = tot;
        // Account for MPSGraph ping-pong + CPML + pure-double ref + init copies.
        extra_bytes = 5u * tot * sizeof(float) + 2u * st->out_bytes[2] +
                      2u * tot * sizeof(double);
        ideal_bytes = (double)n_shots * (double)n_steps * (double)st->ncells *
                      4.0 * 4.0;
        ideal_flops = (double)n_shots * (double)n_steps * (double)st->ncells *
                      42.0;
    } else if (strcmp(name, "gpu.geo.elastic_fdtd.f32") == 0) {
        uint32_t dm[4] = {0};
        if (!parse_dims_u32(request, 4u, dm)) {
            return prep_fail(st, BM_ERR_RANGE, message, message_size,
                             "%s: invalid dimensions (expected NxxNyxNzxN_steps)",
                             name);
        }
        st->which = GV_ELASTIC_GPU;
        st->mode = BM_GEO_GPU;
        uint32_t nx = dm[0], ny = dm[1], nz = dm[2], n_steps = dm[3];
        uint32_t min_d = nx < ny ? nx : ny;
        if (nz < min_d) min_d = nz;
        uint32_t pml = min_d >= 20u ? 4u : 0u;
        bm_geo_elastic_desc d = {0};
        d.nx = nx; d.ny = ny; d.nz = nz;
        d.n_steps = n_steps; d.n_rec = 0u;
        d.pml_x = pml; d.pml_y = pml; d.pml_z = pml;
        d.src_kind = BM_GEO_SRC_EXPLOSIVE;
        d.src_x = nx / 2u; d.src_y = ny / 2u; d.src_z = nz / 2u;
        d.dx = 10.0f; d.dy = 10.0f; d.dz = 10.0f;
        d.dt = 0.65f * bm_geo_elastic_cfl_dt(10.0f, 10.0f, 10.0f, 3600.0f);
        d.vp_ref = 3200.0f;
        d.pml_r0 = 1.0e-5f;
        d.pml_alpha_max = (float)(GV_PI * 15.0);
        d.pml_poly_m = 2.0f;
        status = bm_geo_elastic_desc_check(&d);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: descriptor rejected (%s)", name,
                             bm_status_str(status));
        }
        st->el_desc = d;
        st->ncells = (size_t)nx * ny * nz;
        gv_cpml_layout_init(nx, ny, nz, pml, pml, pml, 6u, &st->cpml_L);
        if (!gv_cpml_build(pml, pml, pml, d.dx, d.dy, d.dz, d.dt, d.vp_ref,
                           d.pml_r0, d.pml_alpha_max, d.pml_poly_m, 0,
                           &st->cpml_1d)) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: CPML coeff OOM", name);
        }
        st->n_in = 2;
        st->in_bytes[0] = 3u * st->ncells * sizeof(float);
        st->in_bytes[1] = (size_t)n_steps * sizeof(float);
        st->n_out = pml > 0u ? 3 : 2;
        st->out_bytes[0] = 3u * st->ncells * sizeof(float);
        st->out_bytes[1] = 6u * st->ncells * sizeof(float);
        st->out_bytes[2] = bm_geo_elastic_cpml_bytes(&d);
        st->ref0_n = 3u * st->ncells;
        st->ref1_n = 6u * st->ncells;
        extra_bytes = (9u + 8u + 9u) * st->ncells * sizeof(float) +
                      2u * st->out_bytes[2] + 9u * st->ncells * sizeof(double);
        ideal_bytes = (double)n_steps * (double)st->ncells * 24.0 * 4.0;
        ideal_flops = (double)n_steps * (double)st->ncells * 145.0;
    } else if (strcmp(name, "gpu.geo.rtm.f32") == 0) {
        uint32_t dm[4] = {0};
        if (!parse_dims_u32(request, 4u, dm)) {
            return prep_fail(st, BM_ERR_RANGE, message, message_size,
                             "%s: invalid dimensions (expected NxxNyxNzxN_steps)",
                             name);
        }
        st->which = GV_RTM_GPU;
        st->mode = BM_GEO_GPU;
        uint32_t nx = dm[0], ny = dm[1], nz = dm[2], n_steps = dm[3];
        uint32_t min_d = nx < ny ? nx : ny;
        if (nz < min_d) min_d = nz;
        uint32_t pml = min_d >= 24u ? 4u : 0u;
        bm_geo_rtm_desc d = {0};
        d.nx = nx; d.ny = ny; d.nz = nz;
        d.n_steps = n_steps; d.n_rec = 16u;
        d.src_x = nx / 2u; d.src_y = ny / 2u; d.src_z = pml + 2u;
        d.pml_x = pml; d.pml_y = pml; d.pml_z = pml;
        d.dx = 10.0f; d.dy = 10.0f; d.dz = 10.0f;
        d.dt = 0.7f * bm_geo_acoustic_cfl_dt(10.0f, 10.0f, 10.0f, 3000.0f);
        d.illum_eps = 1.0e-3f;
        d.vp_ref = 2600.0f;
        d.pml_r0 = 1.0e-5f;
        d.pml_alpha_max = (float)(GV_PI * 15.0);
        d.pml_poly_m = 2.0f;
        status = bm_geo_rtm_desc_check(&d);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: descriptor rejected (%s)", name,
                             bm_status_str(status));
        }
        st->rtm_desc = d;
        st->ncells = (size_t)nx * ny * nz;
        gv_cpml_layout_init(nx, ny, nz, pml, pml, pml, 2u, &st->cpml_L);
        if (!gv_cpml_build(pml, pml, pml, d.dx, d.dy, d.dz, d.dt, d.vp_ref,
                           d.pml_r0, d.pml_alpha_max, d.pml_poly_m, 1,
                           &st->cpml_1d)) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: CPML coeff OOM", name);
        }
        st->n_in = 4;
        st->in_bytes[0] = st->ncells * sizeof(float);
        st->in_bytes[1] = (size_t)n_steps * sizeof(float);
        st->in_bytes[2] = (size_t)d.n_rec * 3u * sizeof(uint32_t);
        st->in_bytes[3] = (size_t)d.n_rec * n_steps * sizeof(float);
        st->n_out = 2;
        st->out_bytes[0] = st->ncells * sizeof(float);
        st->out_bytes[1] = st->ncells * sizeof(float);
        st->ref0_n = st->ncells;
        st->ref1_n = st->ncells;
        size_t hist_f = 0u, hist_d = 0u;
        if (mul_sz_ovf((size_t)(n_steps + 6u), st->ncells, &hist_f) ||
            mul_sz_ovf(hist_f, 3u * sizeof(float), &hist_f) ||
            mul_sz_ovf((size_t)(n_steps + 4u), st->ncells, &hist_d) ||
            mul_sz_ovf(hist_d, sizeof(double), &hist_d) ||
            add_sz_ovf(hist_f, hist_d, &extra_bytes)) {
            extra_bytes = SIZE_MAX;
        }
        ideal_bytes = (double)n_steps * (double)st->ncells * 14.0 * 4.0;
        ideal_flops = (double)n_steps * (double)st->ncells * 130.0;
    } else if (strcmp(name, "gpu.geo.eikonal3d.f32") == 0) {
        uint32_t dm[3] = {0};
        if (!parse_dims_u32(request, 3u, dm)) {
            return prep_fail(st, BM_ERR_RANGE, message, message_size,
                             "%s: invalid dimensions (expected NxxNyxNz)", name);
        }
        st->which = GV_EIKONAL_GPU;
        st->mode = BM_GEO_GPU;
        bm_geo_eikonal_desc d = {0};
        d.nx = dm[0]; d.ny = dm[1]; d.nz = dm[2];
        d.n_src = 1u;
        d.max_iters = 64u;
        d.flags = BM_GEO_EIKONAL_INIT_NEIGHBORHOOD;
        d.dx = 10.0f; d.dy = 10.0f; d.dz = 10.0f;
        d.tol = 1.0e-4f;
        status = bm_geo_eikonal_desc_check(&d);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: descriptor rejected (%s)", name,
                             bm_status_str(status));
        }
        st->eik_desc = d;
        st->ncells = (size_t)d.nx * d.ny * d.nz;
        st->n_in = 3;
        st->in_bytes[0] = st->ncells * sizeof(float);
        st->in_bytes[1] = 3u * sizeof(uint32_t);
        st->in_bytes[2] = sizeof(float);
        st->n_out = 1;
        st->out_bytes[0] = st->ncells * sizeof(float);
        st->ref0_n = st->ncells;
        st->ref1_n = 0u;
        extra_bytes = st->ncells * (sizeof(double) + 4u);
        ideal_bytes = (double)st->ncells * 8.0 * 4.0;
        ideal_flops = (double)st->ncells * 64.0;
    } else if (strcmp(name, "geo.hetero.kirchhoff.f32") == 0) {
        uint32_t dm[4] = {0};
        if (!parse_dims_u32(request, 4u, dm)) {
            return prep_fail(st, BM_ERR_RANGE, message, message_size,
                             "%s: invalid dimensions (expected NxxNyxNzxN_traces)",
                             name);
        }
        st->which = GV_KIRCHHOFF_HETERO;
        st->mode = BM_GEO_HETERO;
        bm_geo_kirchhoff_desc d = {0};
        d.nx = dm[0]; d.ny = dm[1]; d.nz = dm[2];
        d.n_traces = dm[3];
        d.n_samples = 256u;
        d.tt_mode = BM_GEO_TT_STRAIGHT_RAY;
        d.interp = BM_GEO_INTERP_LINEAR;
        d.ox = 0.0f; d.oy = 0.0f; d.oz = 40.0f;
        d.dx = 10.0f; d.dy = 10.0f; d.dz = 10.0f;
        d.t0 = 0.0f; d.dt = 0.004f;
        d.v_const = 2500.0f;
        d.r_min = 20.0f;
        d.aperture_max = (float)(d.nx > d.ny ? d.nx : d.ny) * 10.0f * 0.85f;
        d.aperture_taper = d.aperture_max * 0.75f;
        status = bm_geo_kirchhoff_desc_check(&d);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: descriptor rejected (%s)", name,
                             bm_status_str(status));
        }
        st->kir_desc = d;
        st->ncells = (size_t)d.nx * d.ny * d.nz;
        st->n_in = 4;
        st->in_bytes[0] = (size_t)d.n_traces * d.n_samples * sizeof(float);
        st->in_bytes[1] = (size_t)d.n_traces * 3u * sizeof(float);
        st->in_bytes[2] = (size_t)d.n_traces * 3u * sizeof(float);
        st->in_bytes[3] = st->ncells * sizeof(float);
        st->n_out = 1;
        st->out_bytes[0] = st->ncells * sizeof(float);
        st->ref0_n = st->ncells;
        st->ref1_n = 0u;
        extra_bytes = st->ncells * (sizeof(double) + 6u * sizeof(float)) +
                      st->in_bytes[0];
        ideal_bytes = (double)st->ncells * 8.0 +
                      (double)d.n_traces * ((double)d.n_samples * 4.0 + 24.0);
        ideal_flops = (double)st->ncells * (double)d.n_traces * 46.0;
    } else {
        return prep_fail(st, BM_ERR_ARG, message, message_size,
                         "unknown geo case %s", name);
    }

    // Overflow-safe <= 6 GiB total working-set RAM cap.
    size_t est = 0u;
    for (int i = 0; i < st->n_in; i++) {
        size_t t = 0u;
        if (mul_sz_ovf(st->in_bytes[i], 2u, &t) || add_sz_ovf(est, t, &est)) {
            est = SIZE_MAX;
            break;
        }
    }
    for (int i = 0; i < st->n_out && est != SIZE_MAX; i++) {
        size_t t = 0u;
        if (mul_sz_ovf(st->out_bytes[i], 2u, &t) || add_sz_ovf(est, t, &est)) {
            est = SIZE_MAX;
            break;
        }
    }
    if (est == SIZE_MAX || extra_bytes == SIZE_MAX ||
        add_sz_ovf(est, extra_bytes, &est) || est > GV_MAX_MEM_BYTES) {
        return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                         "%s: requested working set exceeds 6 GiB cap", name);
    }

    @autoreleasepool {
        for (int s = 0; s < 2; s++) {
            for (int i = 0; i < st->n_in; i++) {
                st->in_buf[s][i] = new_shared_buf(st->in_bytes[i]);
                if (st->in_buf[s][i] == nil) {
                    return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                     "%s: Metal input buffer OOM", name);
                }
            }
            for (int i = 0; i < st->n_out; i++) {
                st->out_buf[s][i] = new_shared_buf(st->out_bytes[i]);
                if (st->out_buf[s][i] == nil) {
                    return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                     "%s: Metal output buffer OOM", name);
                }
            }
        }

        char cmsg[256] = {0};
        status = bm_gpu_geo_create((__bridge void *)g_gv_dev,
                                   (__bridge void *)g_gv_queue, st->mode,
                                   &st->ctx, cmsg, sizeof cmsg);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: context failed (%s)", name, cmsg);
        }

        // Populate deterministic seeded inputs on VS_BASE, then mirror to VS_OURS.
        uint64_t rng = 0x5140c0ffee123456ull ^ (uint64_t)st->which;
        if (st->which == GV_ACOUSTIC_GPU ||
            st->which == GV_ACOUSTIC_SHOTS_HETERO) {
            const bm_geo_acoustic_desc *d = &st->ac_desc;
            float *vp = (float *)st->in_buf[VS_BASE][0].contents;
            uint32_t *sxyz = (uint32_t *)st->in_buf[VS_BASE][1].contents;
            float *swav = (float *)st->in_buf[VS_BASE][2].contents;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        vp[id] = 2400.0f + 350.0f * sinf(0.11f * (float)z) +
                                 180.0f * cosf(0.09f * (float)(x + y));
                    }
                }
            }
            for (uint32_t sh = 0u; sh < d->n_shots; sh++) {
                uint32_t xlo = d->pml_x + 2u, xhi = d->nx - d->pml_x - 3u;
                if (xlo > xhi) { xlo = d->nx / 2u; xhi = xlo; }
                sxyz[3u * sh] =
                    xlo + (uint32_t)((uint64_t)(xhi - xlo + 1u) * (sh + 1u) /
                                     (d->n_shots + 1u));
                sxyz[3u * sh + 1u] = d->ny / 2u;
                sxyz[3u * sh + 2u] = d->nz / 2u;
                for (uint32_t t = 0u; t < d->n_steps; t++) {
                    float tt = (float)t * d->dt;
                    swav[(size_t)sh * d->n_steps + t] =
                        5.0e4f * (bm_geo_ricker_sample(tt, 20.0f, 0.01f) +
                                  0.25f * cosf(60.0f * tt + (float)sh));
                }
            }
            size_t tot = (size_t)d->n_shots * st->ncells;
            st->init_out0 = (float *)malloc(tot * sizeof(float));
            st->init_out1 = (float *)malloc(tot * sizeof(float));
            st->cpu_scratch_floats = (size_t)GV_GCD_PARTS * 2u * d->nx;
            st->cpu_scratch = (float *)calloc(st->cpu_scratch_floats, sizeof(float));
            if (!st->init_out0 || !st->init_out1 || !st->cpu_scratch) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: init scratch OOM", name);
            }
            for (uint32_t sh = 0u; sh < d->n_shots; sh++) {
                for (uint32_t z = 0u; z < d->nz; z++) {
                    for (uint32_t y = 0u; y < d->ny; y++) {
                        for (uint32_t x = 0u; x < d->nx; x++) {
                            size_t id = (size_t)sh * st->ncells +
                                        ((size_t)z * d->ny + y) * d->nx + x;
                            float fx = (float)x / (float)d->nx - 0.5f;
                            float fy = (float)y / (float)d->ny - 0.5f;
                            float fz = (float)z / (float)d->nz - 0.5f;
                            float env = expf(-12.0f * (fx * fx + fy * fy + fz * fz));
                            st->init_out0[id] = env * sinf(10.0f * fx + (float)sh);
                            st->init_out1[id] = env * cosf(10.0f * fy - (float)sh);
                        }
                    }
                }
            }
        } else if (st->which == GV_ELASTIC_GPU) {
            const bm_geo_elastic_desc *d = &st->el_desc;
            float *media = (float *)st->in_buf[VS_BASE][0].contents;
            float *swav = (float *)st->in_buf[VS_BASE][1].contents;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        float rho = 2200.0f + 180.0f * sinf(0.1f * (float)z);
                        float vp = 3000.0f + 300.0f * cosf(0.08f * (float)y);
                        float vs = 1650.0f + 140.0f * sinf(0.09f * (float)x);
                        float mu = rho * vs * vs;
                        float lam = rho * vp * vp - 2.0f * mu;
                        media[id] = lam;
                        media[st->ncells + id] = mu;
                        media[2u * st->ncells + id] = 1.0f / rho;
                    }
                }
            }
            for (uint32_t t = 0u; t < d->n_steps; t++) {
                float tt = (float)t * d->dt;
                swav[t] = 1.0e9f * (bm_geo_ricker_sample(tt, 18.0f, 0.008f) +
                                    0.3f * cosf(50.0f * tt));
            }
            st->init_out0 = (float *)calloc(3u * st->ncells, sizeof(float));
            st->init_out1 = (float *)calloc(6u * st->ncells, sizeof(float));
            if (!st->init_out0 || !st->init_out1) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: elastic init OOM", name);
            }
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        float fx = (float)x / (float)d->nx - 0.5f;
                        float fy = (float)y / (float)d->ny - 0.5f;
                        float fz = (float)z / (float)d->nz - 0.5f;
                        float env = expf(-14.0f * (fx * fx + fy * fy + fz * fz));
                        st->init_out1[id] = 1.0e5f * env;
                        st->init_out1[st->ncells + id] = 1.0e5f * env;
                        st->init_out1[2u * st->ncells + id] = 1.0e5f * env;
                    }
                }
            }
        } else if (st->which == GV_RTM_GPU) {
            const bm_geo_rtm_desc *d = &st->rtm_desc;
            float *vp = (float *)st->in_buf[VS_BASE][0].contents;
            float *swav = (float *)st->in_buf[VS_BASE][1].contents;
            uint32_t *rxyz = (uint32_t *)st->in_buf[VS_BASE][2].contents;
            float *rdata = (float *)st->in_buf[VS_BASE][3].contents;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        vp[id] = 2400.0f + 400.0f * ((float)z / (float)d->nz);
                    }
                }
            }
            for (uint32_t t = 0u; t < d->n_steps; t++) {
                swav[t] = 1.0e5f * bm_geo_ricker_sample((float)t * d->dt, 25.0f, 0.008f);
            }
            uint32_t xlo = d->pml_x + 2u, xhi = d->nx - d->pml_x - 3u;
            if (xlo > xhi) { xlo = d->nx / 2u; xhi = xlo; }
            for (uint32_t r = 0u; r < d->n_rec; r++) {
                rxyz[3u * r] = xlo + (uint32_t)((uint64_t)(xhi - xlo) * r /
                                                (d->n_rec > 1u ? d->n_rec - 1u : 1u));
                rxyz[3u * r + 1u] = d->ny / 2u;
                rxyz[3u * r + 2u] = d->pml_z + 2u;
                for (uint32_t t = 0u; t < d->n_steps; t++) {
                    rdata[(size_t)r * d->n_steps + t] =
                        rand_f32(&rng, -1.0f, 1.0f) *
                        expf(-0.02f * (float)t);
                }
            }
            st->cpu_scratch_floats =
                (size_t)(d->n_steps + 4u) * st->ncells + st->cpml_L.shot_floats;
            st->cpu_scratch = (float *)calloc(st->cpu_scratch_floats, sizeof(float));
            if (st->cpu_scratch == NULL) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: RTM CPU scratch OOM", name);
            }
        } else if (st->which == GV_EIKONAL_GPU) {
            const bm_geo_eikonal_desc *d = &st->eik_desc;
            float *slw = (float *)st->in_buf[VS_BASE][0].contents;
            uint32_t *sxyz = (uint32_t *)st->in_buf[VS_BASE][1].contents;
            float *st0 = (float *)st->in_buf[VS_BASE][2].contents;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        float vel = 2000.0f + 1200.0f * ((float)z / (float)d->nz) +
                                    180.0f * sinf(0.12f * (float)x) *
                                        cosf(0.11f * (float)y);
                        slw[id] = 1.0f / vel;
                    }
                }
            }
            sxyz[0] = d->nx / 3u; sxyz[1] = d->ny / 3u; sxyz[2] = d->nz / 3u;
            st0[0] = 0.0f;
            st->eik_pinned = (uint8_t *)calloc(st->ncells, sizeof(uint8_t));
            uint32_t nbx = (d->nx + 15u) / 16u, nby = (d->ny + 15u) / 16u,
                     nbz = (d->nz + 15u) / 16u;
            st->eik_nblks = (size_t)nbx * nby * nbz;
            st->eik_blks = (gv_eik_blk *)malloc(st->eik_nblks * sizeof(gv_eik_blk));
            if (!st->eik_pinned || !st->eik_blks) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: Eikonal CPU scratch OOM", name);
            }
        } else if (st->which == GV_KIRCHHOFF_HETERO) {
            const bm_geo_kirchhoff_desc *d = &st->kir_desc;
            float *tr = (float *)st->in_buf[VS_BASE][0].contents;
            float *spos = (float *)st->in_buf[VS_BASE][1].contents;
            float *rpos = (float *)st->in_buf[VS_BASE][2].contents;
            float *vrms = (float *)st->in_buf[VS_BASE][3].contents;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t id = ((size_t)z * d->ny + y) * d->nx + x;
                        vrms[id] = 2200.0f + 500.0f * ((float)z / (float)d->nz);
                    }
                }
            }
            const float lx = (float)(d->nx - 1u) * d->dx;
            const float ly = (float)(d->ny - 1u) * d->dy;
            for (uint32_t m = 0u; m < d->n_traces; m++) {
                spos[3u * m] = rand_f32(&rng, 0.0f, lx);
                spos[3u * m + 1u] = rand_f32(&rng, 0.0f, ly);
                spos[3u * m + 2u] = 0.0f;
                rpos[3u * m] = rand_f32(&rng, 0.0f, lx);
                rpos[3u * m + 1u] = rand_f32(&rng, 0.0f, ly);
                rpos[3u * m + 2u] = 0.0f;
                float t_pk = rand_f32(&rng, 0.12f, 0.55f);
                float amp = rand_f32(&rng, 0.5f, 1.5f);
                for (uint32_t k = 0u; k < d->n_samples; k++) {
                    tr[(size_t)m * d->n_samples + k] =
                        amp * bm_geo_ricker_sample((float)k * d->dt, 22.0f, t_pk);
                }
            }
            st->cpu_scratch_floats = (size_t)GV_GCD_PARTS * 5u * d->nx;
            st->cpu_scratch = (float *)calloc(st->cpu_scratch_floats, sizeof(float));
            if (st->cpu_scratch == NULL) {
                return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                                 "%s: Kirchhoff vForce scratch OOM", name);
            }
        }

        for (int i = 0; i < st->n_in; i++) {
            memcpy(st->in_buf[VS_OURS][i].contents,
                   st->in_buf[VS_BASE][i].contents, st->in_bytes[i]);
        }

        // Independent pure-double reference computed once before timing.
        st->ref0 = (double *)malloc(st->ref0_n * sizeof(double));
        if (st->ref1_n > 0u) st->ref1 = (double *)malloc(st->ref1_n * sizeof(double));
        if (st->ref0 == NULL || (st->ref1_n > 0u && st->ref1 == NULL)) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: pure-double reference OOM", name);
        }
        int ref_ok = 0;
        switch (st->which) {
        case GV_ACOUSTIC_GPU:
        case GV_ACOUSTIC_SHOTS_HETERO:
            ref_ok = ref_acoustic_f64(st, st->ref0, st->ref1);
            break;
        case GV_ELASTIC_GPU:
            ref_ok = ref_elastic_f64(st, st->ref0, st->ref1);
            break;
        case GV_RTM_GPU:
            ref_ok = ref_rtm_f64(st, st->ref0, st->ref1);
            break;
        case GV_EIKONAL_GPU:
            ref_ok = ref_eikonal_f64(st, st->ref0);
            break;
        case GV_KIRCHHOFF_HETERO:
            ref_ok = ref_kirchhoff_f64(st, st->ref0);
            break;
        }
        if (!ref_ok) {
            return prep_fail(st, BM_ERR_MEMORY, message, message_size,
                             "%s: reference computation OOM", name);
        }

        // Verify ours on 100% of output elements.
        reset_side_inputs(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: ours failed (%s)", name, bm_status_str(status));
        }
        if (st->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
        pair->check_pass[VS_OURS] = check_side(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Populate baseline candidates per case.
        if (st->which == GV_EIKONAL_GPU) {
            BMVsGeoCand *seq = [BMVsGeoCand new];
            seq.name = @"seq.sweep";
            seq.kind = GV_CAND_SEQ_SWEEP;
            [st->cands addObject:seq];
            BMVsGeoCand *par = [BMVsGeoCand new];
            par.name = @"gcd10.blk";
            par.kind = GV_CAND_GCD10;
            [st->cands addObject:par];
        } else {
            BMVsGeoCand *gcd = [BMVsGeoCand new];
            gcd.name = @"gcd10";
            gcd.kind = GV_CAND_GCD10;
            [st->cands addObject:gcd];
            if (st->which == GV_ACOUSTIC_GPU ||
                st->which == GV_ACOUSTIC_SHOTS_HETERO) {
                BMVsGeoCand *vd = [BMVsGeoCand new];
                vd.name = @"vdsp.gcd10";
                vd.kind = GV_CAND_VDSP_GCD10;
                [st->cands addObject:vd];
                add_mpsg_acoustic(st);
            } else if (st->which == GV_ELASTIC_GPU) {
                add_mpsg_elastic(st);
            } else if (st->which == GV_RTM_GPU) {
                add_mpsg_rtm(st);
            } else if (st->which == GV_KIRCHHOFF_HETERO) {
                BMVsGeoCand *vf = [BMVsGeoCand new];
                vf.name = @"vforce.gcd10";
                vf.kind = GV_CAND_VFORCE_GCD10;
                [st->cands addObject:vf];
                add_mpsg_kirchhoff(st);
            }
        }

        // Verify & trial every baseline candidate; pick the fastest passing one.
        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsGeoCand *cnd = st->cands[ci];
            reset_side_inputs(st, VS_BASE);
            bm_status rs = run_cand_once(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) cpass = check_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                if (trial_cand(st, cnd, 0, &ns) != BM_OK) ns = INFINITY;
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                char val[32];
                if (rs != BM_OK) snprintf(val, sizeof val, "error");
                else if (!cpass) snprintf(val, sizeof val, "check-fail");
                else snprintf(val, sizeof val, "%.4g", ns);
                int nw = snprintf(pair->trials + used, sizeof pair->trials - used,
                                  "%s%s=%s", ci == 0u ? "" : " ",
                                  cnd.name.UTF8String, val);
                if (nw > 0) {
                    size_t add = (size_t)nw, rem = sizeof pair->trials - used;
                    used += add < rem ? add : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = (int)ci;
            }
            if (cnd.kind == GV_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }
        if (best_ci < 0) {
            return prep_fail(st, BM_ERR_GPU, message, message_size,
                             "%s: no baseline passed verification (%s)", name,
                             pair->trials);
        }
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsGeoCand *gc = st->cands[(NSUInteger)best_gpu_ci];
            double ev_ns = INFINITY;
            if (trial_cand(st, gc, 1, &ev_ns) == BM_OK && isfinite(ev_ns)) {
                if (used < sizeof pair->trials) {
                    int nw = snprintf(pair->trials + used,
                                      sizeof pair->trials - used, " %s.ev=%.4g",
                                      gc.name.UTF8String, ev_ns);
                    if (nw > 0) {
                        size_t add = (size_t)nw, rem = sizeof pair->trials - used;
                        used += add < rem ? add : rem;
                    }
                }
                if (shown_4g(ev_ns) < best_shown) {
                    best_shown = shown_4g(ev_ns);
                    best_ci = best_gpu_ci;
                    gc.useEvent = 1;
                }
            }
        }
        st->base_idx = best_ci;
        BMVsGeoCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        reset_side_inputs(st, VS_BASE);
        status = run_cand_once(st, win, win.useEvent);
        if (status != BM_OK) {
            return prep_fail(st, status, message, message_size,
                             "%s: winning baseline failed", name);
        }
        if (st->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] = check_side(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Warm up adaptive HETERO split before timed measurements begin.
        if (st->mode == BM_GEO_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 12; w++) (void)run_ours_once(st);
        }
        // Reset FDTD fields so both timed sides start from identical O(1) state.
        reset_side_inputs(st, VS_OURS);
        reset_side_inputs(st, VS_BASE);

        pair->state = st;
        pair->sample = gv_sample;
        pair->release = gv_release;
        pair->bytes = ideal_bytes;
        pair->flops = ideal_flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
