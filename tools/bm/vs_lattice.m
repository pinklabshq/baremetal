// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/lattice.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define LVS_TRIAL_SAMPLES 5
#define LVS_TRIAL_WARM_NS 8000000ull
#define LVS_SPIN_TIMEOUT_NS 60000000000ull
#define LVS_GCD_PARTS 40u
#define LVS_MAX_MEM_BYTES ((size_t)6u << 30)
#define LVS_TSTRIDE 16u
#define LVS_ROW_BLOCK 64u
#define LVS_VF_BLOCK 256u
#define LVS_ALWAYS 0xFFFFFFFFu
#define LVS_M0 0xD2511F53u
#define LVS_M1 0xCD9E8D57u
#define LVS_W0 0x9E3779B9u
#define LVS_W1 0xBB67AE85u
#define LVS_KP_ALPHA 2.0f
#define LVS_ISING_SWEEPS 16u
#define LVS_HEIS_SWEEPS 8u
#define LVS_BATCH_SWEEPS 2u
#define LVS_LOOP_MAX 4u
#define LVS_SMEAR_STEPS 2u
#define LVS_SMEAR_RHO 0.1f
#define LVS_UNIT_TOL 1.0e-5
#define LVS_PARITY_TOL 1.0e-5
#define LVS_LOOP_TOL 1.0e-4

typedef enum lvs_case {
    LVS_ISING = 0,
    LVS_HEIS = 1,
    LVS_SU2 = 2,
    LVS_SU3 = 3,
    LVS_SU2B = 4,
    LVS_WILSON = 5,
} lvs_case;

typedef enum lvs_cand_kind {
    LVS_CAND_GCD = 0,
    LVS_CAND_VFORCE = 1,
    LVS_CAND_MPSG = 2,
} lvs_cand_kind;

static id<MTLDevice> g_lvs_dev;
static id<MTLCommandQueue> g_lvs_queue;
static id<MTLSharedEvent> g_lvs_ev;
static uint64_t g_lvs_sig;

static bm_status open_lvs_metal(char *message, size_t message_size)
{
    if (g_lvs_dev != nil) return BM_OK;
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
    g_lvs_dev = dev;
    g_lvs_queue = q;
    g_lvs_ev = ev;
    return BM_OK;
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

static id<MTLBuffer> new_lvs_shared(size_t bytes)
{
    return [g_lvs_dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_cb_lvs(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_lvs_sig;
        [cb encodeSignalEvent:g_lvs_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_lvs_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > LVS_SPIN_TIMEOUT_NS) {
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
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static double rng_u(uint64_t *s)
{
    return ((double)(rng_next(s) >> 11) + 0.5) * 0x1p-53;
}

static double rng_n(uint64_t *s)
{
    const double u1 = rng_u(s), u2 = rng_u(s);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

// ---------------------------------------------------------------------------
// Zero-malloc GCD fan-out: parts over [0, units), each a contiguous range.
// ---------------------------------------------------------------------------

typedef void (*lvs_part_fn)(void *ctx, uint32_t part, uint64_t lo,
                            uint64_t hi);

typedef struct lvs_par_ctx {
    lvs_part_fn fn;
    void *ctx;
    uint64_t units;
    uint32_t parts;
} lvs_par_ctx;

static uint32_t lvs_parts(uint64_t units)
{
    if (units == 0u) return 1u;
    return units < LVS_GCD_PARTS ? (uint32_t)units : LVS_GCD_PARTS;
}

static void lvs_par_tramp(void *vctx, size_t i)
{
    const lvs_par_ctx *p = (const lvs_par_ctx *)vctx;
    const uint64_t lo = p->units * (uint64_t)i / p->parts;
    const uint64_t hi = p->units * (uint64_t)(i + 1u) / p->parts;
    if (hi > lo) p->fn(p->ctx, (uint32_t)i, lo, hi);
}

static void lvs_par(uint64_t units, lvs_part_fn fn, void *ctx)
{
    if (units == 0u) return;
    lvs_par_ctx p = {fn, ctx, units, lvs_parts(units)};
    dispatch_apply_f(p.parts,
                     dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                     &p, lvs_par_tramp);
}

typedef struct lvs_copy {
    const uint8_t *src;
    uint8_t *dst;
} lvs_copy;

static void copy_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const lvs_copy *c = (const lvs_copy *)vctx;
    memcpy(c->dst + lo, c->src + lo, (size_t)(hi - lo));
}

static void lvs_copy_bytes(const void *src, void *dst, uint64_t bytes)
{
    if (bytes < (1u << 20)) {
        memcpy(dst, src, (size_t)bytes);
        return;
    }
    lvs_copy c = {(const uint8_t *)src, (uint8_t *)dst};
    lvs_par(bytes, copy_part, &c);
}

// ---------------------------------------------------------------------------
// Math: the library's deterministic fma-only kernels (the reference) or libm
// and Accelerate (the baselines), switched per run.
// ---------------------------------------------------------------------------

static int g_lvs_libm;

static inline float uni_f(uint32_t w)
{
    return (float)((w >> 8) | 1u) * 0x1p-24f;
}

static inline float bits_f(uint32_t b)
{
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

static inline uint32_t f_bits(float f)
{
    uint32_t b;
    memcpy(&b, &f, sizeof b);
    return b;
}

static inline void det_sincos_turn(float u, float *sn, float *cs)
{
    const float x = 4.0f * u;
    const float q = rintf(x);
    const float f = x - q;
    const float f2 = f * f;
    float p = 1.604411848e-04f;
    p = fmaf(p, f2, -4.681754135e-03f);
    p = fmaf(p, f2, 7.969262625e-02f);
    p = fmaf(p, f2, -6.459640975e-01f);
    p = fmaf(p, f2, 1.570796327e+00f);
    const float sp = f * p;
    float c = -2.520204237e-05f;
    c = fmaf(c, f2, 9.192602748e-04f);
    c = fmaf(c, f2, -2.086348076e-02f);
    c = fmaf(c, f2, 2.536695079e-01f);
    c = fmaf(c, f2, -1.233700550e+00f);
    c = fmaf(c, f2, 1.0f);
    switch ((int)q & 3) {
    case 0: *sn = sp; *cs = c; break;
    case 1: *sn = c; *cs = -sp; break;
    case 2: *sn = -sp; *cs = -c; break;
    default: *sn = -c; *cs = sp; break;
    }
}

static inline float det_logf(float x)
{
    if (!(x >= FLT_MIN)) return x == 0.0f || x > 0.0f ? -INFINITY : NAN;
    if (x > FLT_MAX) return x;
    const uint32_t b = f_bits(x);
    int e = (int)(b >> 23) - 127;
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;
    if (mb > 0x3FB504F3u) {
        mb -= 0x00800000u;
        e += 1;
    }
    const float m = bits_f(mb);
    const float s = (m - 1.0f) / (m + 1.0f);
    const float s2 = s * s;
    float p = 9.090909091e-02f;
    p = fmaf(p, s2, 1.111111111e-01f);
    p = fmaf(p, s2, 1.428571429e-01f);
    p = fmaf(p, s2, 2.000000000e-01f);
    p = fmaf(p, s2, 3.333333333e-01f);
    const float t = 2.0f * s;
    const float lm = fmaf(t * s2, p, t);
    const float fe = (float)e;
    return fmaf(fe, 6.93145751953125e-01f, fmaf(fe, 1.428606820e-06f, lm));
}

static inline float det_expf(float x)
{
    if (x != x) return x;
    if (x < -86.0f) return 0.0f;
    if (x > 88.0f) return INFINITY;
    const float k = rintf(x * 1.442695041e+00f);
    const float r =
        fmaf(-k, 1.428606820e-06f, fmaf(-k, 6.93145751953125e-01f, x));
    float p = 2.480158730e-05f;
    p = fmaf(p, r, 1.984126984e-04f);
    p = fmaf(p, r, 1.388888889e-03f);
    p = fmaf(p, r, 8.333333333e-03f);
    p = fmaf(p, r, 4.166666667e-02f);
    p = fmaf(p, r, 1.666666667e-01f);
    p = fmaf(p, r, 5.000000000e-01f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return p * bits_f((uint32_t)((int)k + 127) << 23);
}

static inline float det_expm1f(float x)
{
    const float u = det_expf(x);
    if (u == 1.0f) return x;
    const float um1 = u - 1.0f;
    if (um1 == -1.0f) return -1.0f;
    return um1 * (x / det_logf(u));
}

static inline float det_log1pf(float x)
{
    const float u = 1.0f + x;
    if (u == 1.0f) return x;
    return det_logf(u) * (x / (u - 1.0f));
}

static inline void m_sincos_turn(float u, float *sn, float *cs)
{
    if (g_lvs_libm) {
        __sincospif(2.0f * u, sn, cs);
        return;
    }
    det_sincos_turn(u, sn, cs);
}

static inline float m_logf(float x)
{
    return g_lvs_libm ? logf(x) : det_logf(x);
}

static inline float m_expm1f(float x)
{
    return g_lvs_libm ? expm1f(x) : det_expm1f(x);
}

static inline float m_log1pf(float x)
{
    return g_lvs_libm ? log1pf(x) : det_log1pf(x);
}

// ---------------------------------------------------------------------------
// Philox-4x32-10 (Salmon et al., SC11)
// ---------------------------------------------------------------------------

static inline void philox10(uint32_t c0, uint32_t c1, uint32_t c2,
                            uint32_t c3, uint32_t k0, uint32_t k1,
                            uint32_t out[4])
{
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = (uint64_t)LVS_M0 * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)LVS_M1 * (uint64_t)c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += LVS_W0;
        k1 += LVS_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline void philox10_x4(uint32_t g0, uint32_t c1, uint32_t c2,
                               uint32_t k0, uint32_t k1, uint32_t *out)
{
    const uint32_t base[4] = {g0, g0 + 1u, g0 + 2u, g0 + 3u};
    uint32x4_t x0 = vld1q_u32(base);
    uint32x4_t x1 = vdupq_n_u32(c1);
    uint32x4_t x2 = vdupq_n_u32(c2);
    uint32x4_t x3 = vdupq_n_u32(0u);
    for (int i = 0; i < 10; i++) {
        const uint64x2_t a_lo = vmull_n_u32(vget_low_u32(x0), LVS_M0);
        const uint64x2_t a_hi = vmull_high_n_u32(x0, LVS_M0);
        const uint64x2_t b_lo = vmull_n_u32(vget_low_u32(x2), LVS_M1);
        const uint64x2_t b_hi = vmull_high_n_u32(x2, LVS_M1);
        const uint32x4_t lo0 = vuzp1q_u32(vreinterpretq_u32_u64(a_lo),
                                          vreinterpretq_u32_u64(a_hi));
        const uint32x4_t hi0 = vuzp2q_u32(vreinterpretq_u32_u64(a_lo),
                                          vreinterpretq_u32_u64(a_hi));
        const uint32x4_t lo1 = vuzp1q_u32(vreinterpretq_u32_u64(b_lo),
                                          vreinterpretq_u32_u64(b_hi));
        const uint32x4_t hi1 = vuzp2q_u32(vreinterpretq_u32_u64(b_lo),
                                          vreinterpretq_u32_u64(b_hi));
        const uint32x4_t n0 = veorq_u32(veorq_u32(hi1, x1), vdupq_n_u32(k0));
        const uint32x4_t n2 = veorq_u32(veorq_u32(hi0, x3), vdupq_n_u32(k1));
        x0 = n0;
        x1 = lo1;
        x2 = n2;
        x3 = lo0;
        k0 += LVS_W0;
        k1 += LVS_W1;
    }
    uint32x4x4_t t = {{x0, x1, x2, x3}};
    vst4q_u32(out, t);
}

static void fill_words(uint64_t g_lo, uint64_t n_groups, uint32_t c1,
                       uint32_t c2, uint32_t k0, uint32_t k1, uint32_t *out)
{
    uint64_t g = 0u;
    for (; g + 4u <= n_groups; g += 4u) {
        philox10_x4((uint32_t)(g_lo + g), c1, c2, k0, k1, out + 4u * g);
    }
    for (; g < n_groups; g++) {
        philox10((uint32_t)(g_lo + g), c1, c2, 0u, k0, k1, out + 4u * g);
    }
}

static uint32_t prob_thr(double p)
{
    if (!(p > 0.0)) return 0u;
    if (p >= 1.0 - 0x1p-32) return LVS_ALWAYS;
    return (uint32_t)floor(p * 4294967296.0);
}

static inline int thr_accept(uint32_t w, uint32_t t)
{
    return t == LVS_ALWAYS || w < t;
}

// ---------------------------------------------------------------------------
// Benchmark state
// ---------------------------------------------------------------------------

@interface BMVsLatStep : NSObject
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

@implementation BMVsLatStep
@end

@interface BMVsLatGraph : NSObject
@property(nonatomic, strong) MPSGraph *graph;
@property(nonatomic, strong) MPSGraphTensor *sIn;
@property(nonatomic, strong) MPSGraphTensor *words;
@property(nonatomic, strong) MPSGraphTensor *table;
@property(nonatomic, strong) MPSGraphTensor *sOut;
@end

@implementation BMVsLatGraph
@end

@interface BMVsLatCand : NSObject
@property(nonatomic, copy) NSString *name;
@property(nonatomic) lvs_cand_kind kind;
@property(nonatomic) int useEvent;
@property(nonatomic, strong) NSArray<BMVsLatStep *> *steps;
@end

@implementation BMVsLatCand
@end

typedef struct lvs_state {
    lvs_case which;
    bm_gpu_lattice *ctx;
    bm_lattice_ising_desc idesc;
    bm_lattice_heisenberg_desc hdesc;
    bm_lattice_gauge_desc gdesc;
    bm_lattice_measure_desc mdesc;
    uint32_t replicas;
    uint32_t L[4];
    uint64_t sites; // per replica
    uint64_t in_bytes;
    uint64_t out_bytes;
    float *beta;
    float *field;
    uint32_t *tbl;  // Ising thresholds [R][LVS_TSTRIDE]
    float *cpl;     // O(3) couplings [R][4]
    void *ref;      // reference configuration (sweeps)
    double *ref_obs; // reference observables (measure)
    double ref_mean; // reference mean energy or plaquette
    double *partial; // Wilson partial sums [LVS_GCD_PARTS][obs_count]
    float *smear[2]; // smeared-link ping-pong, one configuration each
    uint32_t obs_count;

    id<MTLBuffer> in[2];
    id<MTLBuffer> out[2];
    id<MTLBuffer> fbuf[2];
    id<MTLBuffer> tbl_buf;
    NSMutableArray<id<MTLBuffer>> *words;

    NSMutableArray<BMVsLatCand *> *cands;
    int base_idx;
    int corrupt;
    uint32_t calls;
} lvs_state;

// ---------------------------------------------------------------------------
// 1. Ising checkerboard Metropolis (10-core GCD)
// ---------------------------------------------------------------------------

typedef struct ising_run {
    uint32_t nx, ny, nz, dim;
    uint64_t n, rows;
    int8_t *spins;
    const uint32_t *tbl;
    uint32_t color, c2, k0, k1;
} ising_run;

static uint32_t spin_dim(uint32_t ny, uint32_t nz)
{
    return nz > 1u ? 3u : (ny > 1u ? 2u : 1u);
}

static void ising_table(uint32_t dim, double J, float beta, float field,
                        uint32_t *tbl)
{
    const int d = (int)dim;
    const double b = (double)beta, h = (double)field;
    memset(tbl, 0, LVS_TSTRIDE * sizeof(uint32_t));
    for (int n = -2 * d; n <= 2 * d; n += 2) {
        const int idx = (n + 2 * d) / 2;
        for (int si = 0; si < 2; si++) {
            const double s = si == 0 ? -1.0 : 1.0;
            const double de = 2.0 * s * (J * (double)n + h);
            tbl[si * (2 * d + 1) + idx] = prob_thr(exp(-b * de));
        }
    }
}

static void ising_row_vs(const ising_run *jb, uint32_t r, uint64_t rr)
{
    const uint32_t nx = jb->nx, ny = jb->ny, nz = jb->nz, dim = jb->dim;
    const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
    int8_t *rep = jb->spins + (uint64_t)r * jb->n;
    int8_t *cur = rep + rr * nx;
    const int8_t *ym = cur, *yp = cur, *zm = cur, *zp = cur;
    if (dim >= 2u) {
        ym = rep + ((uint64_t)z * ny + (y == 0u ? ny - 1u : y - 1u)) * nx;
        yp = rep + ((uint64_t)z * ny + (y + 1u == ny ? 0u : y + 1u)) * nx;
    }
    if (dim == 3u) {
        zm = rep + ((uint64_t)(z == 0u ? nz - 1u : z - 1u) * ny + y) * nx;
        zp = rep + ((uint64_t)(z + 1u == nz ? 0u : z + 1u) * ny + y) * nx;
    }
    const uint32_t K = nx / 2u;
    const uint32_t off = (jb->color + y + z) & 1u;
    const uint64_t j0 = (uint64_t)K * rr;
    const uint32_t *tb = jb->tbl + (size_t)r * LVS_TSTRIDE;
    const int two_d = 2 * (int)dim;
    uint32_t wbuf[LVS_ROW_BLOCK + 8u];
    for (uint32_t kb = 0u; kb < K; kb += LVS_ROW_BLOCK) {
        const uint32_t cnt =
            (K - kb) < LVS_ROW_BLOCK ? (K - kb) : LVS_ROW_BLOCK;
        const uint64_t m_lo = j0 + kb, m_hi = j0 + kb + cnt;
        const uint64_t g_lo = m_lo >> 2, g_hi = (m_hi - 1u) >> 2;
        fill_words(g_lo, g_hi - g_lo + 1u, r, jb->c2, jb->k0, jb->k1, wbuf);
        for (uint32_t k = 0u; k < cnt; k++) {
            const uint32_t x = 2u * (kb + k) + off;
            const uint32_t xl = x == 0u ? nx - 1u : x - 1u;
            const uint32_t xr = x + 1u == nx ? 0u : x + 1u;
            const uint32_t w0 = wbuf[(j0 + kb + k) - 4u * g_lo];
            const int s = cur[x];
            int n = cur[xl] + cur[xr];
            if (dim >= 2u) n += ym[x] + yp[x];
            if (dim == 3u) n += zm[x] + zp[x];
            const uint32_t t = tb[(s > 0 ? two_d + 1 : 0) + (n + two_d) / 2];
            if (thr_accept(w0, t)) cur[x] = (int8_t)-s;
        }
    }
}

static void ising_part_vs(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const ising_run *jb = (const ising_run *)vctx;
    for (uint64_t row = lo; row < hi; row++) {
        ising_row_vs(jb, (uint32_t)(row / jb->rows), row % jb->rows);
    }
}

static void run_ising_cpu(const lvs_state *st, const int8_t *in, int8_t *out)
{
    const bm_lattice_ising_desc *d = &st->idesc;
    lvs_copy_bytes(in, out, st->in_bytes);
    ising_run jb;
    memset(&jb, 0, sizeof jb);
    jb.nx = d->nx;
    jb.ny = d->ny;
    jb.nz = d->nz;
    jb.dim = spin_dim(d->ny, d->nz);
    jb.rows = (uint64_t)d->ny * d->nz;
    jb.n = jb.rows * d->nx;
    jb.spins = out;
    jb.tbl = st->tbl;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        for (uint32_t c = 0u; c < 2u; c++) {
            jb.color = c;
            jb.c2 = 2u * (d->sweep_offset + s) + c;
            lvs_par((uint64_t)d->replicas * jb.rows, ising_part_vs, &jb);
        }
    }
}

// Philox words of every sweep in site order, sign-flipped to compare as int32
// in MPSGraph: words[s][r][site].
typedef struct ising_words_job {
    const lvs_state *st;
    int32_t *dst;
    uint32_t sweep;
} ising_words_job;

static void ising_words_part(void *vctx, uint32_t part, uint64_t lo,
                             uint64_t hi)
{
    (void)part;
    const ising_words_job *jb = (const ising_words_job *)vctx;
    const bm_lattice_ising_desc *d = &jb->st->idesc;
    const uint32_t nx = d->nx, ny = d->ny, K = nx / 2u;
    const uint64_t rows = (uint64_t)d->ny * d->nz, n = rows * nx;
    const uint32_t k0 = (uint32_t)d->seed, k1 = (uint32_t)(d->seed >> 32);
    uint32_t wbuf[LVS_ROW_BLOCK + 8u];
    for (uint64_t row = lo; row < hi; row++) {
        const uint32_t r = (uint32_t)(row / rows);
        const uint64_t rr = row % rows;
        const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
        int32_t *dst = jb->dst + (uint64_t)r * n + rr * nx;
        const uint64_t j0 = (uint64_t)K * rr;
        for (uint32_t c = 0u; c < 2u; c++) {
            const uint32_t off = (c + y + z) & 1u;
            const uint32_t c2 = 2u * (d->sweep_offset + jb->sweep) + c;
            for (uint32_t kb = 0u; kb < K; kb += LVS_ROW_BLOCK) {
                const uint32_t cnt =
                    (K - kb) < LVS_ROW_BLOCK ? (K - kb) : LVS_ROW_BLOCK;
                const uint64_t g_lo = (j0 + kb) >> 2;
                const uint64_t g_hi = (j0 + kb + cnt - 1u) >> 2;
                fill_words(g_lo, g_hi - g_lo + 1u, r, c2, k0, k1, wbuf);
                for (uint32_t k = 0u; k < cnt; k++) {
                    const uint32_t w = wbuf[(j0 + kb + k) - 4u * g_lo];
                    dst[2u * (kb + k) + off] = (int32_t)(w ^ 0x80000000u);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. O(3) overrelaxation + heatbath (10-core GCD, libm or vForce)
// ---------------------------------------------------------------------------

typedef struct vec_run {
    uint32_t nx, ny, nz, dim;
    uint64_t n, rows;
    float *spins;
    const float *cpl;
    uint32_t color, c2, k0, k1;
    int pass; // 0 overrelaxation, 1 heatbath
    int vforce;
} vec_run;

// Sums run in the library's order: clang contracts a loop's running sum and
// a written-out expression into different fma chains.
static inline void vec_normalize3(float *s)
{
    float n2 = 0.0f;
    for (uint32_t c = 0u; c < 3u; c++) n2 += s[c] * s[c];
    if (n2 > 0.0f) {
        const float inv = 1.0f / sqrtf(n2);
        for (uint32_t c = 0u; c < 3u; c++) s[c] *= inv;
    }
}

// s from the cosine offset omc to n and the uniform direction (gz, sn, cs).
static inline void o3_place(float *s, const float *n, float hh, float omc,
                            float gz, float sn, float cs)
{
    const float gr = sqrtf(fmaxf(0.0f, (1.0f - gz) * (1.0f + gz)));
    const float gv[3] = {gr * cs, gr * sn, gz};
    if (!(hh > 0.0f)) {
        s[0] = gv[0];
        s[1] = gv[1];
        s[2] = gv[2];
        vec_normalize3(s);
        return;
    }
    const float gn = gv[0] * n[0] + gv[1] * n[1] + gv[2] * n[2];
    float t[3] = {gv[0] - gn * n[0], gv[1] - gn * n[1], gv[2] - gn * n[2]};
    float tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
    if (!(tn2 > 0.0f)) {
        const float e[3] = {fabsf(n[0]) < 0.5f ? 1.0f : 0.0f,
                            fabsf(n[0]) < 0.5f ? 0.0f : 1.0f, 0.0f};
        t[0] = e[1] * n[2] - e[2] * n[1];
        t[1] = e[2] * n[0] - e[0] * n[2];
        t[2] = e[0] * n[1] - e[1] * n[0];
        tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
    }
    const float ti = 1.0f / sqrtf(tn2);
    const float c0 = 1.0f - omc;
    const float c1 = sqrtf(fmaxf(0.0f, omc * (2.0f - omc)));
    for (int c = 0; c < 3; c++) s[c] = c0 * n[c] + c1 * t[c] * ti;
    vec_normalize3(s);
}

static inline void vec_field(const vec_run *jb, const float *cur,
                             const float *ym, const float *yp,
                             const float *zm, const float *zp, uint32_t x,
                             const float *cp, float *h)
{
    const uint32_t nx = jb->nx;
    const uint32_t xl = x == 0u ? nx - 1u : x - 1u;
    const uint32_t xr = x + 1u == nx ? 0u : x + 1u;
    for (uint32_t c = 0u; c < 3u; c++) {
        float t = cur[xl * 3u + c] + cur[xr * 3u + c];
        if (jb->dim >= 2u) t += ym[x * 3u + c] + yp[x * 3u + c];
        if (jb->dim == 3u) t += zm[x * 3u + c] + zp[x * 3u + c];
        h[c] = cp[0] * t;
    }
    h[0] += cp[1];
}

static void vec_site_vs(const vec_run *jb, uint32_t r, uint64_t v, float *s,
                        const float *h, float bk)
{
    float hh2 = 0.0f;
    for (uint32_t c = 0u; c < 3u; c++) hh2 += h[c] * h[c];
    if (jb->pass == 0) {
        if (!(hh2 > 0.0f)) return;
        float sh = 0.0f;
        for (uint32_t c = 0u; c < 3u; c++) sh += s[c] * h[c];
        const float f = 2.0f * sh / hh2;
        for (uint32_t c = 0u; c < 3u; c++) s[c] = f * h[c] - s[c];
        vec_normalize3(s);
        return;
    }
    const float hh = sqrtf(hh2);
    const float a = bk * hh;
    float n[3] = {0.0f, 0.0f, 0.0f};
    if (hh > 0.0f) {
        for (uint32_t c = 0u; c < 3u; c++) n[c] = h[c] / hh;
    }
    uint32_t wd[4];
    philox10((uint32_t)v, r, jb->c2, 0u, jb->k0, jb->k1, wd);
    const float u1 = uni_f(wd[0]);
    float omc;
    if (a > 0.0f) {
        const float em = -m_expm1f(-2.0f * a);
        omc = -m_log1pf(-(1.0f - u1) * em) / a;
    } else {
        omc = 2.0f * (1.0f - u1);
    }
    if (omc > 2.0f) omc = 2.0f;
    const float gz = 2.0f * uni_f(wd[1]) - 1.0f;
    float sn, cs;
    m_sincos_turn(uni_f(wd[2]), &sn, &cs);
    o3_place(s, n, hh, omc, gz, sn, cs);
}

static void vec_row_vs(const vec_run *jb, uint32_t r, uint64_t rr)
{
    const uint32_t nx = jb->nx, ny = jb->ny, nz = jb->nz;
    const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
    float *rep = jb->spins + (uint64_t)r * jb->n * 3u;
    float *cur = rep + rr * nx * 3u;
    const float *ym = cur, *yp = cur, *zm = cur, *zp = cur;
    if (jb->dim >= 2u) {
        ym = rep + ((uint64_t)z * ny + (y == 0u ? ny - 1u : y - 1u)) * nx * 3u;
        yp = rep + ((uint64_t)z * ny + (y + 1u == ny ? 0u : y + 1u)) * nx * 3u;
    }
    if (jb->dim == 3u) {
        zm = rep + ((uint64_t)(z == 0u ? nz - 1u : z - 1u) * ny + y) * nx * 3u;
        zp = rep + ((uint64_t)(z + 1u == nz ? 0u : z + 1u) * ny + y) * nx * 3u;
    }
    const float *cp = jb->cpl + (size_t)r * 4u;
    const uint32_t off = (jb->color + y + z) & 1u;
    if (jb->pass == 1 && jb->vforce) {
        // Same heatbath with the transcendentals batched through vForce.
        float nb[3][LVS_VF_BLOCK], hb[LVS_VF_BLOCK], ab[LVS_VF_BLOCK];
        float ub[LVS_VF_BLOCK], gzb[LVS_VF_BLOCK], ph[LVS_VF_BLOCK];
        float eb[LVS_VF_BLOCK], sb[LVS_VF_BLOCK], cb[LVS_VF_BLOCK];
        const uint32_t K = nx / 2u;
        for (uint32_t kb = 0u; kb < K; kb += LVS_VF_BLOCK) {
            const uint32_t cnt =
                (K - kb) < LVS_VF_BLOCK ? (K - kb) : LVS_VF_BLOCK;
            for (uint32_t k = 0u; k < cnt; k++) {
                const uint32_t x = 2u * (kb + k) + off;
                float h[3];
                vec_field(jb, cur, ym, yp, zm, zp, x, cp, h);
                const float hh = sqrtf(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
                hb[k] = hh;
                ab[k] = cp[2] * hh;
                for (int c = 0; c < 3; c++) nb[c][k] = hh > 0.0f ? h[c] / hh : 0.0f;
                uint32_t wd[4];
                philox10((uint32_t)(rr * nx + x), r, jb->c2, 0u, jb->k0, jb->k1,
                         wd);
                ub[k] = uni_f(wd[0]);
                gzb[k] = 2.0f * uni_f(wd[1]) - 1.0f;
                ph[k] = 2.0f * uni_f(wd[2]);
                eb[k] = ab[k] > 0.0f ? -2.0f * ab[k] : 0.0f;
            }
            const int ni = (int)cnt;
            vvexpm1f(eb, eb, &ni);
            for (uint32_t k = 0u; k < cnt; k++) eb[k] *= 1.0f - ub[k];
            vvlog1pf(eb, eb, &ni);
            vvsinpif(sb, ph, &ni);
            vvcospif(cb, ph, &ni);
            for (uint32_t k = 0u; k < cnt; k++) {
                const uint32_t x = 2u * (kb + k) + off;
                float omc = ab[k] > 0.0f ? -eb[k] / ab[k] : 2.0f * (1.0f - ub[k]);
                if (omc > 2.0f) omc = 2.0f;
                const float n[3] = {nb[0][k], nb[1][k], nb[2][k]};
                o3_place(cur + x * 3u, n, hb[k], omc, gzb[k], sb[k], cb[k]);
            }
        }
        return;
    }
    for (uint32_t x = off; x < nx; x += 2u) {
        float h[3];
        vec_field(jb, cur, ym, yp, zm, zp, x, cp, h);
        vec_site_vs(jb, r, rr * nx + x, cur + x * 3u, h, cp[2]);
    }
}

static void vec_part_vs(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const vec_run *jb = (const vec_run *)vctx;
    for (uint64_t row = lo; row < hi; row++) {
        vec_row_vs(jb, (uint32_t)(row / jb->rows), row % jb->rows);
    }
}

static void run_vec_cpu(const lvs_state *st, const float *in, float *out,
                        int vforce)
{
    const bm_lattice_heisenberg_desc *d = &st->hdesc;
    lvs_copy_bytes(in, out, st->in_bytes);
    vec_run jb;
    memset(&jb, 0, sizeof jb);
    jb.nx = d->nx;
    jb.ny = d->ny;
    jb.nz = d->nz;
    jb.dim = spin_dim(d->ny, d->nz);
    jb.rows = (uint64_t)d->ny * d->nz;
    jb.n = jb.rows * d->nx;
    jb.spins = out;
    jb.cpl = st->cpl;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    jb.vforce = vforce;
    const uint64_t units = (uint64_t)d->replicas * jb.rows;
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        jb.c2 = d->sweep_offset + s;
        for (uint32_t o = 0u; o < d->n_overrelax; o++) {
            jb.pass = 0;
            for (uint32_t c = 0u; c < 2u; c++) {
                jb.color = c;
                lvs_par(units, vec_part_vs, &jb);
            }
        }
        jb.pass = 1;
        for (uint32_t c = 0u; c < 2u; c++) {
            jb.color = c;
            lvs_par(units, vec_part_vs, &jb);
        }
    }
}

// ---------------------------------------------------------------------------
// 3/4. SU(2) Kennedy-Pendleton and SU(3) Cabibbo-Marinari heatbath with
// overrelaxation (10-core GCD)
// ---------------------------------------------------------------------------

typedef struct gauge_geo {
    uint32_t L[4];
    uint64_t st[4];
    uint64_t V;
} gauge_geo;

static gauge_geo make_gauge_geo(const uint32_t L[4])
{
    gauge_geo g;
    for (int i = 0; i < 4; i++) g.L[i] = L[i];
    g.st[0] = 1u;
    g.st[1] = L[0];
    g.st[2] = (uint64_t)L[0] * L[1];
    g.st[3] = (uint64_t)L[0] * L[1] * L[2];
    g.V = g.st[3] * L[3];
    return g;
}

static inline void site_coords(const gauge_geo *g, uint64_t v, uint32_t c[4])
{
    c[0] = (uint32_t)(v % g->L[0]);
    c[1] = (uint32_t)((v / g->st[1]) % g->L[1]);
    c[2] = (uint32_t)((v / g->st[2]) % g->L[2]);
    c[3] = (uint32_t)(v / g->st[3]);
}

static inline uint64_t shift_up(const gauge_geo *g, uint64_t v, uint32_t cm,
                                int mu)
{
    return cm + 1u == g->L[mu] ? v - (uint64_t)(g->L[mu] - 1u) * g->st[mu]
                               : v + g->st[mu];
}

static inline uint64_t shift_dn(const gauge_geo *g, uint64_t v, uint32_t cm,
                                int mu)
{
    return cm == 0u ? v + (uint64_t)(g->L[mu] - 1u) * g->st[mu]
                    : v - g->st[mu];
}

static inline uint64_t shift_k(const gauge_geo *g, uint64_t v, uint32_t cm,
                               int mu, uint32_t k)
{
    const uint32_t L = g->L[mu];
    const uint32_t kk = k % L;
    if (cm + kk >= L) {
        return v + (uint64_t)kk * g->st[mu] - (uint64_t)L * g->st[mu];
    }
    return v + (uint64_t)kk * g->st[mu];
}

static inline void q_mul(const float *a, const float *b, float *c)
{
    const float r0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    const float r1 = a[0] * b[1] + b[0] * a[1] - (a[2] * b[3] - a[3] * b[2]);
    const float r2 = a[0] * b[2] + b[0] * a[2] - (a[3] * b[1] - a[1] * b[3]);
    const float r3 = a[0] * b[3] + b[0] * a[3] - (a[1] * b[2] - a[2] * b[1]);
    c[0] = r0;
    c[1] = r1;
    c[2] = r2;
    c[3] = r3;
}

static inline void q_conj(const float *a, float *c)
{
    c[0] = a[0];
    c[1] = -a[1];
    c[2] = -a[2];
    c[3] = -a[3];
}

static inline void q_normalize(float *q)
{
    const float n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (n2 > 0.0f) {
        const float inv = 1.0f / sqrtf(n2);
        for (int i = 0; i < 4; i++) q[i] *= inv;
    }
}

static inline void m3_mul_nn(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];
                const float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

static inline void m3_mul_nd(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];
                const float br = b[2 * (3 * j + k)], bi = -b[2 * (3 * j + k) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

static inline void m3_mul_dn(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * k + i)], ai = -a[2 * (3 * k + i) + 1];
                const float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

static inline float m3_retr_nd(const float *a, const float *b)
{
    float s = 0.0f;
    for (int i = 0; i < 18; i++) s += a[i] * b[i];
    return s;
}

static inline void m3_identity(float *u)
{
    memset(u, 0, 18u * sizeof(float));
    u[0] = 1.0f;
    u[8] = 1.0f;
    u[16] = 1.0f;
}

static void m3_reunit(float *u)
{
    float *a = u, *b = u + 6, *c = u + 12;
    float n = 0.0f;
    for (int k = 0; k < 6; k++) n += a[k] * a[k];
    float inv = 1.0f / sqrtf(n);
    for (int k = 0; k < 6; k++) a[k] *= inv;
    float dr = 0.0f, di = 0.0f;
    for (int k = 0; k < 3; k++) {
        dr += a[2 * k] * b[2 * k] + a[2 * k + 1] * b[2 * k + 1];
        di += a[2 * k] * b[2 * k + 1] - a[2 * k + 1] * b[2 * k];
    }
    for (int k = 0; k < 3; k++) {
        b[2 * k] -= dr * a[2 * k] - di * a[2 * k + 1];
        b[2 * k + 1] -= dr * a[2 * k + 1] + di * a[2 * k];
    }
    n = 0.0f;
    for (int k = 0; k < 6; k++) n += b[k] * b[k];
    inv = 1.0f / sqrtf(n);
    for (int k = 0; k < 6; k++) b[k] *= inv;
    for (int k = 0; k < 3; k++) {
        const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        const float xr = a[2 * k1] * b[2 * k2] - a[2 * k1 + 1] * b[2 * k2 + 1] -
                         (a[2 * k2] * b[2 * k1] - a[2 * k2 + 1] * b[2 * k1 + 1]);
        const float xi = a[2 * k1] * b[2 * k2 + 1] + a[2 * k1 + 1] * b[2 * k2] -
                         (a[2 * k2] * b[2 * k1 + 1] + a[2 * k2 + 1] * b[2 * k1]);
        c[2 * k] = xr;
        c[2 * k + 1] = -xi;
    }
}

static int su2_sample(float alpha, uint32_t v, uint32_t r, uint32_t c2,
                      uint32_t k0, uint32_t k1, float *x)
{
    float omc = -1.0f;
    for (uint32_t t = 0u; t < BM_LATTICE_MAX_TRIALS; t++) {
        uint32_t wd[4];
        philox10(v, r, c2, t, k0, k1, wd);
        if (alpha >= LVS_KP_ALPHA) {
            const float r1 = uni_f(wd[0]), r2 = uni_f(wd[1]);
            const float r3 = uni_f(wd[2]), r4 = uni_f(wd[3]);
            float sn, cc;
            m_sincos_turn(r2, &sn, &cc);
            const float dl = -(m_logf(r1) + cc * cc * m_logf(r3)) / alpha;
            if (r4 * r4 <= 1.0f - 0.5f * dl) {
                omc = dl;
                break;
            }
        } else {
            const float u = uni_f(wd[0]), ra = uni_f(wd[1]);
            float o;
            if (alpha > 0.0f) {
                const float em = -m_expm1f(-2.0f * alpha);
                o = -m_log1pf(-(1.0f - u) * em) / alpha;
            } else {
                o = 2.0f * (1.0f - u);
            }
            if (o > 2.0f) o = 2.0f;
            if (ra * ra <= o * (2.0f - o)) {
                omc = o;
                break;
            }
        }
    }
    if (omc < 0.0f) return 0;
    uint32_t wd[4];
    philox10(v, r, c2, BM_LATTICE_MAX_TRIALS, k0, k1, wd);
    const float z = 2.0f * uni_f(wd[0]) - 1.0f;
    float sn, cs;
    m_sincos_turn(uni_f(wd[1]), &sn, &cs);
    const float rz = sqrtf(fmaxf(0.0f, (1.0f - z) * (1.0f + z)));
    const float sx = sqrtf(fmaxf(0.0f, omc * (2.0f - omc)));
    x[0] = 1.0f - omc;
    x[1] = sx * rz * cs;
    x[2] = sx * rz * sn;
    x[3] = sx * z;
    return 1;
}

typedef struct gauge_run {
    int su3;
    gauge_geo g;
    float *links;
    const float *beta;
    uint32_t mu, parity;
    int pass; // 0 overrelaxation, 1 heatbath
    uint32_t c2base;
    uint32_t k0, k1;
    uint64_t rows;
} gauge_run;

static inline const float *lnk(const gauge_run *jb, uint32_t r, int mu,
                               uint64_t v)
{
    const uint32_t nf = jb->su3 ? 18u : 4u;
    return jb->links + ((((uint64_t)r * 4u + (uint64_t)mu) * jb->g.V) + v) * nf;
}

static void su2_staple(const gauge_run *jb, uint32_t r, int mu, uint64_t v,
                       const uint32_t c[4], float *A)
{
    const gauge_geo *g = &jb->g;
    A[0] = A[1] = A[2] = A[3] = 0.0f;
    const uint64_t vpm = shift_up(g, v, c[mu], mu);
    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        const uint64_t vpn = shift_up(g, v, c[nu], nu);
        const uint64_t vmn = shift_dn(g, v, c[nu], nu);
        const uint64_t vpmmn = shift_dn(g, vpm, c[nu], nu);
        float t[4], u[4], w[4];
        q_conj(lnk(jb, r, mu, vpn), u);
        q_mul(lnk(jb, r, nu, vpm), u, t);
        q_conj(lnk(jb, r, nu, v), u);
        q_mul(t, u, w);
        for (int i = 0; i < 4; i++) A[i] += w[i];
        q_mul(lnk(jb, r, mu, vmn), lnk(jb, r, nu, vpmmn), t);
        q_conj(t, u);
        q_mul(u, lnk(jb, r, nu, vmn), w);
        for (int i = 0; i < 4; i++) A[i] += w[i];
    }
}

static void su3_staple(const gauge_run *jb, uint32_t r, int mu, uint64_t v,
                       const uint32_t c[4], float *A, int spatial_only)
{
    const gauge_geo *g = &jb->g;
    memset(A, 0, 18u * sizeof(float));
    const uint64_t vpm = shift_up(g, v, c[mu], mu);
    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu || (spatial_only && nu == 3)) continue;
        const uint64_t vpn = shift_up(g, v, c[nu], nu);
        const uint64_t vmn = shift_dn(g, v, c[nu], nu);
        const uint64_t vpmmn = shift_dn(g, vpm, c[nu], nu);
        float t[18], w[18];
        m3_mul_nd(lnk(jb, r, nu, vpm), lnk(jb, r, mu, vpn), t);
        m3_mul_nd(t, lnk(jb, r, nu, v), w);
        for (int i = 0; i < 18; i++) A[i] += w[i];
        m3_mul_nn(lnk(jb, r, mu, vmn), lnk(jb, r, nu, vpmmn), t);
        m3_mul_dn(t, lnk(jb, r, nu, vmn), w);
        for (int i = 0; i < 18; i++) A[i] += w[i];
    }
}

static void su2_update_link(const gauge_run *jb, uint32_t r, uint64_t v,
                            const uint32_t c[4])
{
    const int mu = (int)jb->mu;
    float A[4];
    su2_staple(jb, r, mu, v, c, A);
    float *U = (float *)lnk(jb, r, mu, v);
    const float k = sqrtf(A[0] * A[0] + A[1] * A[1] + A[2] * A[2] + A[3] * A[3]);
    float Vd[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (k > 0.0f) {
        Vd[0] = A[0] / k;
        Vd[1] = -A[1] / k;
        Vd[2] = -A[2] / k;
        Vd[3] = -A[3] / k;
    }
    float out[4];
    if (jb->pass == 0) {
        if (!(k > 0.0f)) return;
        float uc[4], t[4];
        q_conj(U, uc);
        q_mul(Vd, uc, t);
        q_mul(t, Vd, out);
    } else {
        float x[4];
        const float alpha = jb->beta[r] * k;
        if (!su2_sample(alpha, (uint32_t)v, r, jb->c2base + 4u * jb->mu,
                        jb->k0, jb->k1, x)) {
            return;
        }
        q_mul(x, Vd, out);
    }
    q_normalize(out);
    memcpy(U, out, sizeof out);
}

static const int k_sub[3][2] = {{0, 1}, {1, 2}, {0, 2}};

static inline void apply_sub(float *m, int i, int j, const float *r)
{
    for (int k = 0; k < 3; k++) {
        const float ar = m[2 * (3 * i + k)], ai = m[2 * (3 * i + k) + 1];
        const float br = m[2 * (3 * j + k)], bi = m[2 * (3 * j + k) + 1];
        m[2 * (3 * i + k)] = r[0] * ar - r[3] * ai + r[2] * br - r[1] * bi;
        m[2 * (3 * i + k) + 1] = r[0] * ai + r[3] * ar + r[2] * bi + r[1] * br;
        m[2 * (3 * j + k)] = -r[2] * ar - r[1] * ai + r[0] * br + r[3] * bi;
        m[2 * (3 * j + k) + 1] = -r[2] * ai + r[1] * ar + r[0] * bi - r[3] * br;
    }
}

static void su3_update_link(const gauge_run *jb, uint32_t r, uint64_t v,
                            const uint32_t c[4])
{
    const int mu = (int)jb->mu;
    float A[18], W[18];
    su3_staple(jb, r, mu, v, c, A, 0);
    float *U = (float *)lnk(jb, r, mu, v);
    float Ul[18];
    memcpy(Ul, U, sizeof Ul);
    m3_mul_nn(Ul, A, W);
    for (int gi = 0; gi < 3; gi++) {
        const int i = k_sub[gi][0], j = k_sub[gi][1];
        const float ar = W[2 * (3 * i + i)], ai = W[2 * (3 * i + i) + 1];
        const float br = W[2 * (3 * i + j)], bi = W[2 * (3 * i + j) + 1];
        const float cr = W[2 * (3 * j + i)], ci = W[2 * (3 * j + i) + 1];
        const float dr = W[2 * (3 * j + j)], di = W[2 * (3 * j + j) + 1];
        const float q[4] = {0.5f * (ar + dr), 0.5f * (bi + ci),
                            0.5f * (br - cr), 0.5f * (ai - di)};
        const float k =
            sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        float Vd[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        if (k > 0.0f) {
            Vd[0] = q[0] / k;
            Vd[1] = -q[1] / k;
            Vd[2] = -q[2] / k;
            Vd[3] = -q[3] / k;
        }
        float rr[4];
        if (jb->pass == 0) {
            if (!(k > 0.0f)) continue;
            q_mul(Vd, Vd, rr);
        } else {
            float x[4];
            const float alpha = 2.0f * jb->beta[r] * k / 3.0f;
            if (!su2_sample(alpha, (uint32_t)v, r,
                            jb->c2base + 4u * jb->mu + (uint32_t)gi, jb->k0,
                            jb->k1, x)) {
                continue;
            }
            q_mul(x, Vd, rr);
        }
        apply_sub(Ul, i, j, rr);
        apply_sub(W, i, j, rr);
    }
    m3_reunit(Ul);
    memcpy(U, Ul, sizeof Ul);
}

static void gauge_part_vs(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const gauge_run *jb = (const gauge_run *)vctx;
    const uint32_t nx = jb->g.L[0];
    for (uint64_t row = lo; row < hi; row++) {
        const uint32_t r = (uint32_t)(row / jb->rows);
        const uint64_t v0 = (row % jb->rows) * nx;
        uint32_t c[4];
        site_coords(&jb->g, v0, c);
        const uint32_t off = (jb->parity + c[1] + c[2] + c[3]) & 1u;
        for (uint32_t x = off; x < nx; x += 2u) {
            c[0] = x;
            if (jb->su3) su3_update_link(jb, r, v0 + x, c);
            else su2_update_link(jb, r, v0 + x, c);
        }
    }
}

static void run_gauge_cpu(const lvs_state *st, const float *in, float *out)
{
    const bm_lattice_gauge_desc *d = &st->gdesc;
    lvs_copy_bytes(in, out, st->in_bytes);
    gauge_run jb;
    memset(&jb, 0, sizeof jb);
    jb.su3 = st->which == LVS_SU3;
    jb.g = make_gauge_geo(st->L);
    jb.links = out;
    jb.beta = st->beta;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    jb.rows = jb.g.V / jb.g.L[0];
    const uint64_t units = (uint64_t)d->replicas * jb.rows;
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        jb.c2base = 16u * (d->sweep_offset + s);
        const uint32_t passes = d->n_overrelax + 1u;
        for (uint32_t p = 0u; p < passes; p++) {
            jb.pass = p == 0u ? 1 : 0;
            for (uint32_t mu = 0u; mu < 4u; mu++) {
                for (uint32_t par = 0u; par < 2u; par++) {
                    jb.mu = mu;
                    jb.parity = par;
                    lvs_par(units, gauge_part_vs, &jb);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. SU(3) plaquette, rectangle, Polyakov loop, mean link and planar Wilson
// loops (10-core GCD in float with double sums)
// ---------------------------------------------------------------------------

enum {
    GA_P = 0,
    GA_PS = 1,
    GA_PT = 2,
    GA_RECT = 3,
    GA_LRE = 4,
    GA_LIM = 5,
    GA_P0 = 6,
    GA_LINK = 7,
    GA_HEAD = 8
};

typedef struct wilson_run {
    gauge_geo g;
    const float *links;
    uint32_t r_max, t_max, n_acc;
    int plaq_only; // unsmeared plaquette pass: channel GA_P0 only
    double *partial; // [LVS_GCD_PARTS][n_acc]
} wilson_run;

static inline const float *wlnk(const wilson_run *jb, int mu, uint64_t v)
{
    return jb->links + ((uint64_t)mu * jb->g.V + v) * 18u;
}

static void wilson_site(const wilson_run *jb, uint64_t v, double *acc)
{
    const gauge_geo *g = &jb->g;
    uint32_t c[4];
    site_coords(g, v, c);
    float a[18], b[18], t[18];
    for (int mu = 0; mu < 4; mu++) {
        const uint64_t vpm = shift_up(g, v, c[mu], mu);
        if (!jb->plaq_only) {
            const float *u = wlnk(jb, mu, v);
            acc[GA_LINK] += (double)(u[0] + u[8] + u[16]) / 3.0;
        }
        for (int nu = mu + 1; nu < 4; nu++) {
            const uint64_t vpn = shift_up(g, v, c[nu], nu);
            m3_mul_nn(wlnk(jb, mu, v), wlnk(jb, nu, vpm), a);
            m3_mul_nn(wlnk(jb, nu, v), wlnk(jb, mu, vpn), b);
            const double p = (double)m3_retr_nd(a, b) / 3.0;
            if (jb->plaq_only) {
                acc[GA_P0] += p;
                continue;
            }
            acc[GA_P] += p;
            acc[nu == 3 ? GA_PT : GA_PS] += p;
            const uint64_t vp2m = shift_up(g, vpm, (c[mu] + 1u) % g->L[mu], mu);
            const uint64_t vpmn = shift_up(g, vpm, c[nu], nu);
            m3_mul_nn(wlnk(jb, mu, v), wlnk(jb, mu, vpm), a);
            m3_mul_nn(a, wlnk(jb, nu, vp2m), t);
            m3_mul_nn(wlnk(jb, nu, v), wlnk(jb, mu, vpn), a);
            m3_mul_nn(a, wlnk(jb, mu, vpmn), b);
            acc[GA_RECT] += (double)m3_retr_nd(t, b) / 3.0;
            const uint64_t vp2n = shift_up(g, vpn, (c[nu] + 1u) % g->L[nu], nu);
            m3_mul_nn(wlnk(jb, mu, v), wlnk(jb, nu, vpm), a);
            m3_mul_nn(a, wlnk(jb, nu, vpmn), t);
            m3_mul_nn(wlnk(jb, nu, v), wlnk(jb, nu, vpn), a);
            m3_mul_nn(a, wlnk(jb, mu, vp2n), b);
            acc[GA_RECT] += (double)m3_retr_nd(t, b) / 3.0;
        }
    }
    if (jb->plaq_only) return;
    if (c[3] == 0u) {
        float p[18];
        m3_identity(p);
        uint64_t w = v;
        for (uint32_t tt = 0u; tt < g->L[3]; tt++) {
            m3_mul_nn(p, wlnk(jb, 3, w), t);
            memcpy(p, t, sizeof p);
            w += g->st[3];
        }
        acc[GA_LRE] += (double)(p[0] + p[8] + p[16]) / 3.0;
        acc[GA_LIM] += (double)(p[1] + p[9] + p[17]) / 3.0;
    }
    if (jb->r_max == 0u) return;
    float s0[18], tl[18], tr[18], stp[18], m1[18], m2[18];
    for (int i = 0; i < 3; i++) {
        for (uint32_t R = 1u; R <= jb->r_max; R++) {
            m3_identity(s0);
            for (uint32_t k = 0u; k < R; k++) {
                m3_mul_nn(s0, wlnk(jb, i, shift_k(g, v, c[i], i, k)), t);
                memcpy(s0, t, sizeof s0);
            }
            const uint64_t vR = shift_k(g, v, c[i], i, R);
            uint32_t cR[4] = {c[0], c[1], c[2], c[3]};
            cR[i] = (c[i] + R) % g->L[i];
            m3_identity(tl);
            m3_identity(tr);
            for (uint32_t T = 1u; T <= jb->t_max; T++) {
                m3_mul_nn(tl, wlnk(jb, 3, shift_k(g, v, c[3], 3, T - 1u)), t);
                memcpy(tl, t, sizeof tl);
                m3_mul_nn(tr, wlnk(jb, 3, shift_k(g, vR, cR[3], 3, T - 1u)), t);
                memcpy(tr, t, sizeof tr);
                const uint64_t vT = shift_k(g, v, c[3], 3, T);
                const uint32_t cT[4] = {c[0], c[1], c[2], (c[3] + T) % g->L[3]};
                m3_identity(stp);
                for (uint32_t k = 0u; k < R; k++) {
                    m3_mul_nn(stp, wlnk(jb, i, shift_k(g, vT, cT[i], i, k)), t);
                    memcpy(stp, t, sizeof stp);
                }
                m3_mul_nn(s0, tr, m1);
                m3_mul_nn(tl, stp, m2);
                acc[GA_HEAD + (R - 1u) * jb->t_max + (T - 1u)] +=
                    (double)m3_retr_nd(m1, m2) / 3.0;
            }
        }
    }
}

static void wilson_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    const wilson_run *jb = (const wilson_run *)vctx;
    double *acc = jb->partial + (size_t)part * jb->n_acc;
    memset(acc, 0, jb->n_acc * sizeof(double));
    for (uint64_t v = lo; v < hi; v++) wilson_site(jb, v, acc);
}

static void wilson_finish(const gauge_geo *g, const double *acc,
                          uint32_t n_loops, double *head)
{
    const double V = (double)g->V, Vs = V / (double)g->L[3];
    head[GA_P] = acc[GA_P] / (6.0 * V);
    head[GA_PS] = acc[GA_PS] / (3.0 * V);
    head[GA_PT] = acc[GA_PT] / (3.0 * V);
    head[GA_RECT] = acc[GA_RECT] / (12.0 * V);
    head[GA_LRE] = acc[GA_LRE] / Vs;
    head[GA_LIM] = acc[GA_LIM] / Vs;
    head[GA_P0] = acc[GA_P0] / (6.0 * V);
    head[GA_LINK] = acc[GA_LINK] / (4.0 * V);
    for (uint32_t k = 0u; k < n_loops; k++) {
        head[GA_HEAD + k] = acc[GA_HEAD + k] / (3.0 * V);
    }
}

// Stout smearing (Morningstar-Peardon): U' = exp(rho TA(W^+)) U with
// W = U A, A the staple sum; spatial smearing keeps temporal links and uses
// spatial staples only.
static void m3_expm_ah(const float *X, float *E)
{
    float n2 = 0.0f;
    for (int i = 0; i < 18; i++) n2 += X[i] * X[i];
    float nrm = sqrtf(n2);
    int s = 0;
    while (nrm > 0.5f && s < 40) {
        nrm *= 0.5f;
        s++;
    }
    const float sc = ldexpf(1.0f, -s);
    float Y[18], T[18];
    for (int i = 0; i < 18; i++) Y[i] = X[i] * sc;
    m3_identity(E);
    for (int k = 10; k >= 1; k--) {
        m3_mul_nn(Y, E, T);
        const float inv = 1.0f / (float)k;
        m3_identity(E);
        for (int i = 0; i < 18; i++) E[i] += T[i] * inv;
    }
    for (int i = 0; i < s; i++) {
        m3_mul_nn(E, E, T);
        memcpy(E, T, sizeof T);
    }
}

typedef struct smear_run {
    gauge_run jb;
    float *dst;
    float rho;
    int spatial;
} smear_run;

static void smear_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const smear_run *sj = (const smear_run *)vctx;
    const uint64_t V = sj->jb.g.V;
    for (uint64_t v = lo; v < hi; v++) {
        uint32_t c[4];
        site_coords(&sj->jb.g, v, c);
        for (int mu = 0; mu < 4; mu++) {
            const float *u = lnk(&sj->jb, 0u, mu, v);
            float *o = sj->dst + ((uint64_t)mu * V + v) * 18u;
            if (sj->spatial && mu == 3) {
                memcpy(o, u, 18u * sizeof(float));
                continue;
            }
            float A[18], W[18], X[18], E[18];
            su3_staple(&sj->jb, 0u, mu, v, c, A, sj->spatial);
            m3_mul_nn(u, A, W);
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    const float wr = W[2 * (3 * j + i)];
                    const float wi = -W[2 * (3 * j + i) + 1];
                    const float vr = W[2 * (3 * i + j)];
                    const float vi = W[2 * (3 * i + j) + 1];
                    X[2 * (3 * i + j)] = 0.5f * sj->rho * (wr - vr);
                    X[2 * (3 * i + j) + 1] = 0.5f * sj->rho * (wi - vi);
                }
            }
            const float tr = (X[1] + X[9] + X[17]) / 3.0f;
            X[1] -= tr;
            X[9] -= tr;
            X[17] -= tr;
            m3_expm_ah(X, E);
            m3_mul_nn(E, u, o);
            m3_reunit(o);
        }
    }
}

static void wilson_sum(wilson_run *jb, double *acc)
{
    const uint32_t parts = lvs_parts(jb->g.V);
    lvs_par(jb->g.V, wilson_part, jb);
    for (uint32_t p = 0u; p < parts; p++) {
        for (uint32_t k = 0u; k < jb->n_acc; k++) {
            if (jb->plaq_only && k != GA_P0) continue;
            if (!jb->plaq_only && k == GA_P0) continue;
            acc[k] += jb->partial[(size_t)p * jb->n_acc + k];
        }
    }
}

static void run_wilson_cpu(const lvs_state *st, const float *links, float *obs)
{
    const bm_lattice_measure_desc *d = &st->mdesc;
    wilson_run jb;
    memset(&jb, 0, sizeof jb);
    jb.g = make_gauge_geo(st->L);
    jb.r_max = d->r_max;
    jb.t_max = d->t_max;
    jb.n_acc = st->obs_count;
    jb.partial = st->partial;
    double acc[GA_HEAD + LVS_LOOP_MAX * LVS_LOOP_MAX];
    double head[GA_HEAD + LVS_LOOP_MAX * LVS_LOOP_MAX];
    memset(acc, 0, sizeof acc);
    const float *meas = links;
    if (d->n_smear > 0u) {
        jb.links = links;
        jb.plaq_only = 1;
        wilson_sum(&jb, acc);
        const float *src = links;
        for (uint32_t s = 0u; s < d->n_smear; s++) {
            smear_run sj;
            memset(&sj, 0, sizeof sj);
            sj.jb.su3 = 1;
            sj.jb.g = jb.g;
            sj.jb.links = (float *)src;
            sj.dst = st->smear[s & 1u];
            sj.rho = d->smear_rho;
            sj.spatial = (d->flags & BM_LATTICE_SMEAR_SPATIAL) != 0u;
            lvs_par(jb.g.V, smear_part, &sj);
            src = sj.dst;
        }
        meas = src;
    }
    jb.links = meas;
    jb.plaq_only = 0;
    wilson_sum(&jb, acc);
    if (d->n_smear == 0u) acc[GA_P0] = acc[GA_P];
    wilson_finish(&jb.g, acc, jb.n_acc - GA_HEAD, head);
    for (uint32_t k = 0u; k < jb.n_acc; k++) obs[k] = (float)head[k];
}

// ---------------------------------------------------------------------------
// Double-precision reference observables (an independent coordinate walk)
// ---------------------------------------------------------------------------

typedef struct dref_run {
    gauge_geo g;
    const float *links; // [R][4][V][nf]
    int su3;
    uint32_t r_max, t_max, n_acc;
    double *partial; // [LVS_GCD_PARTS][n_acc]
    int plaq_only;
} dref_run;

// Link as a 3x3 complex double matrix; SU(2) sits in the upper-left 2x2 block
// with a 1 below.
static void dlink(const dref_run *jb, uint64_t rep, int mu, const uint32_t x[4],
                  double *U)
{
    const gauge_geo *g = &jb->g;
    const uint64_t v = (uint64_t)x[0] + (uint64_t)x[1] * g->st[1] +
                       (uint64_t)x[2] * g->st[2] + (uint64_t)x[3] * g->st[3];
    const uint32_t nf = jb->su3 ? 18u : 4u;
    const float *u = jb->links + ((rep * 4u + (uint64_t)mu) * g->V + v) * nf;
    if (jb->su3) {
        for (int k = 0; k < 18; k++) U[k] = (double)u[k];
        return;
    }
    memset(U, 0, 18u * sizeof(double));
    U[0] = u[0];
    U[1] = u[3];
    U[2] = u[2];
    U[3] = u[1];
    U[6] = -(double)u[2];
    U[7] = u[1];
    U[8] = u[0];
    U[9] = -(double)u[3];
    U[16] = 1.0;
}

static void dmul(const double *a, const double *b, double *c)
{
    double t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double re = 0.0, im = 0.0;
            for (int k = 0; k < 3; k++) {
                const double ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];
                const double br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

static double dretr(const dref_run *jb, const double *a, const double *b)
{
    double s = 0.0;
    for (int k = 0; k < 18; k++) s += a[k] * b[k];
    return jb->su3 ? s / 3.0 : (s - 1.0) / 2.0;
}

static void did(double *u)
{
    memset(u, 0, 18u * sizeof(double));
    u[0] = u[8] = u[16] = 1.0;
}

// M <- M * U_mu(x) U_mu(x + mu) ... (n links), x advanced past the last one.
static void dwalk(const dref_run *jb, uint64_t rep, int mu, uint32_t n,
                  uint32_t x[4], double *M)
{
    double U[18];
    for (uint32_t k = 0u; k < n; k++) {
        dlink(jb, rep, mu, x, U);
        dmul(M, U, M);
        x[mu] = (x[mu] + 1u) % jb->g.L[mu];
    }
}

static void dref_site(const dref_run *jb, uint64_t rep, uint64_t v,
                      double *acc)
{
    uint32_t c[4];
    site_coords(&jb->g, v, c);
    double A[18], B[18], U[18];
    for (int mu = 0; mu < 4; mu++) {
        if (!jb->plaq_only) {
            dlink(jb, rep, mu, c, U);
            acc[GA_LINK] += jb->su3 ? (U[0] + U[8] + U[16]) / 3.0 : U[0];
        }
        for (int nu = mu + 1; nu < 4; nu++) {
            uint32_t x[4];
            // plaquette: (mu, nu) vs (nu, mu)
            memcpy(x, c, sizeof x);
            did(A);
            dwalk(jb, rep, mu, 1u, x, A);
            dwalk(jb, rep, nu, 1u, x, A);
            memcpy(x, c, sizeof x);
            did(B);
            dwalk(jb, rep, nu, 1u, x, B);
            dwalk(jb, rep, mu, 1u, x, B);
            const double p = dretr(jb, A, B);
            acc[GA_P] += p;
            if (jb->plaq_only) continue;
            acc[nu == 3 ? GA_PT : GA_PS] += p;
            // rectangles: (mu mu nu) vs (nu mu mu), (mu nu nu) vs (nu nu mu)
            memcpy(x, c, sizeof x);
            did(A);
            dwalk(jb, rep, mu, 2u, x, A);
            dwalk(jb, rep, nu, 1u, x, A);
            memcpy(x, c, sizeof x);
            did(B);
            dwalk(jb, rep, nu, 1u, x, B);
            dwalk(jb, rep, mu, 2u, x, B);
            acc[GA_RECT] += dretr(jb, A, B);
            memcpy(x, c, sizeof x);
            did(A);
            dwalk(jb, rep, mu, 1u, x, A);
            dwalk(jb, rep, nu, 2u, x, A);
            memcpy(x, c, sizeof x);
            did(B);
            dwalk(jb, rep, nu, 2u, x, B);
            dwalk(jb, rep, mu, 1u, x, B);
            acc[GA_RECT] += dretr(jb, A, B);
        }
    }
    if (jb->plaq_only) return;
    if (c[3] == 0u) {
        uint32_t x[4];
        memcpy(x, c, sizeof x);
        did(A);
        dwalk(jb, rep, 3, jb->g.L[3], x, A);
        acc[GA_LRE] += (A[0] + A[8] + A[16]) / 3.0;
        acc[GA_LIM] += (A[1] + A[9] + A[17]) / 3.0;
    }
    for (int i = 0; i < 3; i++) {
        for (uint32_t R = 1u; R <= jb->r_max; R++) {
            for (uint32_t T = 1u; T <= jb->t_max; T++) {
                uint32_t x[4];
                memcpy(x, c, sizeof x);
                did(A);
                dwalk(jb, rep, i, R, x, A);
                dwalk(jb, rep, 3, T, x, A);
                memcpy(x, c, sizeof x);
                did(B);
                dwalk(jb, rep, 3, T, x, B);
                dwalk(jb, rep, i, R, x, B);
                acc[GA_HEAD + (R - 1u) * jb->t_max + (T - 1u)] +=
                    dretr(jb, A, B);
            }
        }
    }
}

static void dref_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    const dref_run *jb = (const dref_run *)vctx;
    double *acc = jb->partial + (size_t)part * jb->n_acc;
    memset(acc, 0, jb->n_acc * sizeof(double));
    for (uint64_t u = lo; u < hi; u++) {
        dref_site(jb, u / jb->g.V, u % jb->g.V, acc);
    }
}

// Sums acc[0..n_acc) over every replica's sites.
static int dref_sum(dref_run *jb, uint32_t replicas, double *acc)
{
    jb->partial =
        (double *)calloc((size_t)LVS_GCD_PARTS * jb->n_acc, sizeof(double));
    if (jb->partial == NULL) return -1;
    const uint64_t units = (uint64_t)replicas * jb->g.V;
    lvs_par(units, dref_part, jb);
    memset(acc, 0, jb->n_acc * sizeof(double));
    for (uint32_t p = 0u; p < lvs_parts(units); p++) {
        for (uint32_t k = 0u; k < jb->n_acc; k++) {
            acc[k] += jb->partial[(size_t)p * jb->n_acc + k];
        }
    }
    free(jb->partial);
    jb->partial = NULL;
    return 0;
}

static void dadj_mul(const double *a, int adj_a, const double *b, int adj_b,
                     double *c)
{
    double A[18], B[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            const int s = adj_a ? 3 * j + i : 3 * i + j;
            const int t = adj_b ? 3 * j + i : 3 * i + j;
            A[2 * (3 * i + j)] = a[2 * s];
            A[2 * (3 * i + j) + 1] = adj_a ? -a[2 * s + 1] : a[2 * s + 1];
            B[2 * (3 * i + j)] = b[2 * t];
            B[2 * (3 * i + j) + 1] = adj_b ? -b[2 * t + 1] : b[2 * t + 1];
        }
    }
    dmul(A, B, c);
}

// exp(X) by scaling to norm <= 1/4, a 20-term Taylor series, and squaring.
static void dexpm(const double *X, double *E)
{
    double n2 = 0.0;
    for (int k = 0; k < 18; k++) n2 += X[k] * X[k];
    int s = 0;
    double nrm = sqrt(n2);
    while (nrm > 0.25 && s < 60) {
        nrm *= 0.5;
        s++;
    }
    double Y[18], term[18];
    for (int k = 0; k < 18; k++) Y[k] = ldexp(X[k], -s);
    did(E);
    did(term);
    for (int n = 1; n <= 20; n++) {
        dmul(term, Y, term);
        for (int k = 0; k < 18; k++) {
            term[k] /= (double)n;
            E[k] += term[k];
        }
    }
    for (int i = 0; i < s; i++) dmul(E, E, E);
}

// Gram-Schmidt on rows 0 and 1, row 2 = conj(row0 x row1).
static void dreunit(double *u)
{
    double *a = u, *b = u + 6, *c = u + 12;
    double n = 0.0;
    for (int k = 0; k < 6; k++) n += a[k] * a[k];
    for (int k = 0; k < 6; k++) a[k] /= sqrt(n);
    double dr = 0.0, di = 0.0;
    for (int k = 0; k < 3; k++) {
        dr += a[2 * k] * b[2 * k] + a[2 * k + 1] * b[2 * k + 1];
        di += a[2 * k] * b[2 * k + 1] - a[2 * k + 1] * b[2 * k];
    }
    for (int k = 0; k < 3; k++) {
        b[2 * k] -= dr * a[2 * k] - di * a[2 * k + 1];
        b[2 * k + 1] -= dr * a[2 * k + 1] + di * a[2 * k];
    }
    n = 0.0;
    for (int k = 0; k < 6; k++) n += b[k] * b[k];
    for (int k = 0; k < 6; k++) b[k] /= sqrt(n);
    for (int k = 0; k < 3; k++) {
        const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        const double xr = a[2 * k1] * b[2 * k2] - a[2 * k1 + 1] * b[2 * k2 + 1] -
                          (a[2 * k2] * b[2 * k1] - a[2 * k2 + 1] * b[2 * k1 + 1]);
        const double xi = a[2 * k1] * b[2 * k2 + 1] + a[2 * k1 + 1] * b[2 * k2] -
                          (a[2 * k2] * b[2 * k1 + 1] + a[2 * k2 + 1] * b[2 * k1]);
        c[2 * k] = xr;
        c[2 * k + 1] = -xi;
    }
}

typedef struct dsmear_run {
    dref_run d; // links: the source configuration
    float *dst;
    double rho;
    int spatial;
} dsmear_run;

static void xstep(const gauge_geo *g, const uint32_t x[4], int mu, int dir,
                  uint32_t y[4])
{
    memcpy(y, x, 4u * sizeof(uint32_t));
    y[mu] = dir > 0 ? (x[mu] + 1u) % g->L[mu] : (x[mu] + g->L[mu] - 1u) % g->L[mu];
}

static void dsmear_part(void *vctx, uint32_t part, uint64_t lo, uint64_t hi)
{
    (void)part;
    const dsmear_run *sj = (const dsmear_run *)vctx;
    const dref_run *jb = &sj->d;
    const gauge_geo *g = &jb->g;
    for (uint64_t v = lo; v < hi; v++) {
        uint32_t c[4];
        site_coords(g, v, c);
        for (int mu = 0; mu < 4; mu++) {
            float *o = sj->dst + ((uint64_t)mu * g->V + v) * 18u;
            if (sj->spatial && mu == 3) {
                memcpy(o, jb->links + ((uint64_t)mu * g->V + v) * 18u,
                       18u * sizeof(float));
                continue;
            }
            double U[18], A[18], T[18], P[18], Q[18], R3[18];
            dlink(jb, 0u, mu, c, U);
            memset(A, 0, sizeof A);
            uint32_t xm[4], xn[4], xmn[4], xdn[4];
            xstep(g, c, mu, 1, xm);
            for (int nu = 0; nu < 4; nu++) {
                if (nu == mu || (sj->spatial && nu == 3)) continue;
                xstep(g, c, nu, 1, xn);
                xstep(g, c, nu, -1, xdn);
                xstep(g, xm, nu, -1, xmn);
                // U_nu(x + mu) U_mu(x + nu)^+ U_nu(x)^+
                dlink(jb, 0u, nu, xm, P);
                dlink(jb, 0u, mu, xn, Q);
                dlink(jb, 0u, nu, c, R3);
                dadj_mul(P, 0, Q, 1, T);
                dadj_mul(T, 0, R3, 1, T);
                for (int k = 0; k < 18; k++) A[k] += T[k];
                // U_nu(x + mu - nu)^+ U_mu(x - nu)^+ U_nu(x - nu)
                dlink(jb, 0u, nu, xmn, P);
                dlink(jb, 0u, mu, xdn, Q);
                dlink(jb, 0u, nu, xdn, R3);
                dadj_mul(P, 1, Q, 1, T);
                dadj_mul(T, 0, R3, 0, T);
                for (int k = 0; k < 18; k++) A[k] += T[k];
            }
            double W[18], X[18], E[18];
            dmul(U, A, W);
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    X[2 * (3 * i + j)] =
                        0.5 * sj->rho * (W[2 * (3 * j + i)] - W[2 * (3 * i + j)]);
                    X[2 * (3 * i + j) + 1] =
                        0.5 * sj->rho *
                        (-W[2 * (3 * j + i) + 1] - W[2 * (3 * i + j) + 1]);
                }
            }
            const double tr = (X[1] + X[9] + X[17]) / 3.0;
            X[1] -= tr;
            X[9] -= tr;
            X[17] -= tr;
            dexpm(X, E);
            dmul(E, U, W);
            dreunit(W);
            for (int k = 0; k < 18; k++) o[k] = (float)W[k];
        }
    }
}

// Reference observables of one SU(3) configuration: the unsmeared plaquette,
// stout steps in double (links stored in float between steps), then every
// observable of the smeared field.
static int wilson_reference(lvs_state *st, const float *links, double *out)
{
    const bm_lattice_measure_desc *md = &st->mdesc;
    dref_run jb;
    memset(&jb, 0, sizeof jb);
    jb.g = make_gauge_geo(st->L);
    jb.su3 = 1;
    jb.r_max = md->r_max;
    jb.t_max = md->t_max;
    jb.n_acc = st->obs_count;
    double acc0[GA_HEAD + LVS_LOOP_MAX * LVS_LOOP_MAX];
    double acc[GA_HEAD + LVS_LOOP_MAX * LVS_LOOP_MAX];
    jb.links = links;
    jb.plaq_only = 1;
    if (dref_sum(&jb, 1u, acc0) != 0) return -1;
    const float *src = links;
    for (uint32_t s = 0u; s < md->n_smear; s++) {
        dsmear_run sj;
        memset(&sj, 0, sizeof sj);
        sj.d = jb;
        sj.d.links = src;
        sj.dst = st->smear[s & 1u];
        sj.rho = (double)md->smear_rho;
        sj.spatial = (md->flags & BM_LATTICE_SMEAR_SPATIAL) != 0u;
        lvs_par(jb.g.V, dsmear_part, &sj);
        src = sj.dst;
    }
    jb.links = src;
    jb.plaq_only = 0;
    if (dref_sum(&jb, 1u, acc) != 0) return -1;
    acc[GA_P0] = acc0[GA_P];
    wilson_finish(&jb.g, acc, st->obs_count - GA_HEAD, out);
    return 0;
}

// Mean plaquette over replicas, in double.
static double gauge_plaquette_d(const lvs_state *st, const float *links)
{
    dref_run jb;
    memset(&jb, 0, sizeof jb);
    jb.g = make_gauge_geo(st->L);
    jb.links = links;
    jb.su3 = st->which == LVS_SU3 || st->which == LVS_WILSON;
    jb.n_acc = GA_HEAD;
    jb.plaq_only = 1;
    double acc[GA_HEAD];
    if (dref_sum(&jb, st->replicas, acc) != 0) return NAN;
    return acc[GA_P] / (6.0 * (double)jb.g.V * (double)st->replicas);
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------

typedef struct vec_energy_run {
    const lvs_state *st;
    const float *spins;
    double partial[LVS_GCD_PARTS];
} vec_energy_run;

static void vec_energy_part(void *vctx, uint32_t part, uint64_t lo,
                            uint64_t hi)
{
    vec_energy_run *jb = (vec_energy_run *)vctx;
    const bm_lattice_heisenberg_desc *d = &jb->st->hdesc;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint64_t rows = (uint64_t)ny * nz, n = rows * nx;
    const uint32_t dim = spin_dim(ny, nz);
    double e = 0.0;
    for (uint64_t row = lo; row < hi; row++) {
        const uint64_t r = row / rows, rr = row % rows;
        const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
        const float *rep = jb->spins + r * n * 3u;
        for (uint32_t x = 0u; x < nx; x++) {
            const float *s = rep + (rr * nx + x) * 3u;
            const float *nb[3];
            nb[0] = rep + (rr * nx + (x + 1u) % nx) * 3u;
            nb[1] = rep + (((uint64_t)z * ny + (y + 1u) % ny) * nx + x) * 3u;
            nb[2] = rep + ((((uint64_t)(z + 1u) % nz) * ny + y) * nx + x) * 3u;
            for (uint32_t a = 0u; a < dim; a++) {
                e -= (double)s[0] * nb[a][0] + (double)s[1] * nb[a][1] +
                     (double)s[2] * nb[a][2];
            }
        }
    }
    jb->partial[part] = e;
}

static double vec_energy(const lvs_state *st, const float *spins)
{
    vec_energy_run jb;
    memset(&jb, 0, sizeof jb);
    jb.st = st;
    jb.spins = spins;
    const uint64_t units = (uint64_t)st->replicas * st->sites / st->hdesc.nx;
    lvs_par(units, vec_energy_part, &jb);
    double e = 0.0;
    for (uint32_t p = 0u; p < lvs_parts(units); p++) e += jb.partial[p];
    return (double)st->hdesc.coupling * e /
           ((double)st->sites * (double)st->replicas);
}

static double rel_l2_f(const float *a, const float *b, size_t n,
                       size_t *nonfinite)
{
    double num = 0.0, den = 0.0;
    size_t nf = 0u;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) {
            nf++;
            continue;
        }
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    *nonfinite = nf;
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// Largest norm defect: | |s|^2 - 1 | (O(3)), | |q|^2 - 1 | (SU(2)), or max of
// ||U^+ U - I||_F and |det U - 1| (SU(3)).
static double unit_defect(const float *u, size_t count, uint32_t kind)
{
    double worst = 0.0;
    for (size_t i = 0u; i < count; i++) {
        double d;
        if (kind == 3u) {
            const float *s = u + i * 3u;
            d = fabs((double)s[0] * s[0] + (double)s[1] * s[1] +
                     (double)s[2] * s[2] - 1.0);
        } else if (kind == 4u) {
            const float *q = u + i * 4u;
            d = fabs((double)q[0] * q[0] + (double)q[1] * q[1] +
                     (double)q[2] * q[2] + (double)q[3] * q[3] - 1.0);
        } else {
            const float *m = u + i * 18u;
            double f = 0.0;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    double re = 0.0, im = 0.0;
                    for (int k = 0; k < 3; k++) {
                        const double xr = m[2 * (3 * k + a)];
                        const double xi = -(double)m[2 * (3 * k + a) + 1];
                        const double yr = m[2 * (3 * k + b)];
                        const double yi = m[2 * (3 * k + b) + 1];
                        re += xr * yr - xi * yi;
                        im += xr * yi + xi * yr;
                    }
                    if (a == b) re -= 1.0;
                    f += re * re + im * im;
                }
            }
            double c[6];
            for (int k = 0; k < 3; k++) {
                const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
                const double ar = m[6 + 2 * k1], ai = m[6 + 2 * k1 + 1];
                const double br = m[12 + 2 * k2], bi = m[12 + 2 * k2 + 1];
                const double cr = m[6 + 2 * k2], ci = m[6 + 2 * k2 + 1];
                const double dr = m[12 + 2 * k1], di = m[12 + 2 * k1 + 1];
                c[2 * k] = ar * br - ai * bi - (cr * dr - ci * di);
                c[2 * k + 1] = ar * bi + ai * br - (cr * di + ci * dr);
            }
            double dre = 0.0, dim = 0.0;
            for (int k = 0; k < 3; k++) {
                dre += (double)m[2 * k] * c[2 * k] - (double)m[2 * k + 1] * c[2 * k + 1];
                dim += (double)m[2 * k] * c[2 * k + 1] + (double)m[2 * k + 1] * c[2 * k];
            }
            const double dd = hypot(dre - 1.0, dim);
            d = sqrt(f) > dd ? sqrt(f) : dd;
        }
        if (d > worst || d != d) worst = d;
    }
    return worst;
}

static const void *side_out(const lvs_state *st, int side)
{
    return st->out[side].contents;
}

static int verify_side(lvs_state *st, int side, char *txt, size_t txt_sz)
{
    const uint64_t R = st->replicas;
    if (st->which == LVS_ISING) {
        const int8_t *o = (const int8_t *)side_out(st, side);
        const int8_t *rf = (const int8_t *)st->ref;
        const uint64_t n = R * st->sites;
        uint64_t bad = 0u, diff = 0u;
        for (uint64_t i = 0u; i < n; i++) {
            bad += o[i] != 1 && o[i] != -1;
            diff += o[i] != rf[i];
        }
        snprintf(txt, txt_sz,
                 "spins=%llu mismatched=%llu invalid=%llu vs det reference",
                 (unsigned long long)n, (unsigned long long)diff,
                 (unsigned long long)bad);
        return bad == 0u && diff == 0u;
    }
    if (st->which == LVS_WILSON) {
        const float *o = (const float *)side_out(st, side);
        double worst = 0.0;
        for (uint32_t k = 0u; k < st->obs_count; k++) {
            const double d = fabs((double)o[k] - st->ref_obs[k]);
            if (d > worst || d != d) worst = d;
        }
        snprintf(txt, txt_sz,
                 "P=%.6f W(%u,%u)=%.3e max|d| vs double=%.2e (tol %.0e)",
                 (double)o[GA_P], st->mdesc.r_max, st->mdesc.t_max,
                 (double)o[st->obs_count - 1u], worst, LVS_LOOP_TOL);
        return worst <= LVS_LOOP_TOL;
    }
    const float *o = (const float *)side_out(st, side);
    const float *rf = (const float *)st->ref;
    const size_t nfl = (size_t)(st->out_bytes / sizeof(float));
    size_t nonfinite = 0u;
    const double rel = rel_l2_f(o, rf, nfl, &nonfinite);
    const uint32_t kind = st->which == LVS_HEIS ? 3u
                          : st->which == LVS_SU3 ? 18u
                                                 : 4u;
    const double defect = nonfinite ? INFINITY : unit_defect(o, nfl / kind, kind);
    const double mean = nonfinite ? NAN
                        : st->which == LVS_HEIS ? vec_energy(st, o)
                                                : gauge_plaquette_d(st, o);
    const double units = st->which == LVS_HEIS
                             ? (double)R * (double)st->sites
                             : 6.0 * (double)R * (double)st->sites;
    const double tol = 2.0e-3 + 10.0 / sqrt(units);
    const double dm = fabs(mean - st->ref_mean);
    const char *what = st->which == LVS_HEIS ? "E/N" : "P";
    snprintf(txt, txt_sz,
             "%s=%.6f |d|=%.1e (tol %.1e) rel_l2=%.1e norm=%.1e nonfinite=%zu",
             what, mean, dm, tol, rel, defect, nonfinite);
    if (nonfinite != 0u || !(defect <= LVS_UNIT_TOL) || !(dm <= tol)) return 0;
    // Ours runs the library's deterministic math, which the reference copies:
    // its chain must match the reference to rounding.
    if (side == VS_OURS && !(rel <= LVS_PARITY_TOL)) return 0;
    return 1;
}

// ---------------------------------------------------------------------------
// MPSGraph Ising (Apple GPU): one graph per sweep with both colors, the
// sweep's Philox words fed as int32, thresholds gathered from the per-replica
// table, and spins carried in float32 between sweeps.
// ---------------------------------------------------------------------------

static BMVsLatStep *compile_lat_step(
    MPSGraph *g, NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res,
    MPSGraphOptimization opt)
{
    MPSGraphCompilationDescriptor *cd = [MPSGraphCompilationDescriptor new];
    cd.optimizationLevel = opt;
    BMVsLatStep *s = [BMVsLatStep new];
    s.graph = g;
    s.feeds = feeds;
    s.res = res;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *ft =
        [NSMutableDictionary new];
    for (MPSGraphTensor *k in feeds) {
        MPSGraphTensorData *td = feeds[k];
        ft[k] = [[MPSGraphShapedType alloc] initWithShape:td.shape
                                                 dataType:td.dataType];
    }
    MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:g_lvs_dev];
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
    return s;
}

static BMVsLatStep *clone_lat_step(
    BMVsLatStep *tmpl,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds,
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res)
{
    if (tmpl == nil || tmpl.exec == nil) return nil;
    BMVsLatStep *s = [BMVsLatStep new];
    s.graph = tmpl.graph;
    s.exec = tmpl.exec;
    s.feeds = feeds;
    s.res = res;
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
    return s;
}

static MPSGraphTensor *lvs_roll(MPSGraph *g, MPSGraphTensor *x, NSInteger axis,
                                NSInteger shift, NSInteger dim)
{
    NSInteger s = ((shift % dim) + dim) % dim;
    if (s == 0) return x;
    MPSGraphTensor *a = [g sliceTensor:x
                             dimension:axis
                                 start:dim - s
                                length:s
                                  name:nil];
    MPSGraphTensor *b = [g sliceTensor:x
                             dimension:axis
                                 start:0
                                length:dim - s
                                  name:nil];
    return [g concatTensors:@[ a, b ] dimension:axis name:nil];
}

static MPSGraphTensor *ising_mpsg_pass(MPSGraph *g, const lvs_state *st,
                                       MPSGraphTensor *s, MPSGraphTensor *w,
                                       MPSGraphTensor *tbl,
                                       MPSGraphTensor *mask)
{
    const bm_lattice_ising_desc *d = &st->idesc;
    const NSInteger nx = d->nx, ny = d->ny, nz = d->nz, R = d->replicas;
    const NSInteger N = nx * ny * nz;
    const uint32_t dim = spin_dim(d->ny, d->nz);
    MPSGraphTensor *n = [g additionWithPrimaryTensor:lvs_roll(g, s, 3, 1, nx)
                                     secondaryTensor:lvs_roll(g, s, 3, -1, nx)
                                                name:nil];
    if (dim >= 2u) {
        n = [g additionWithPrimaryTensor:n
                         secondaryTensor:lvs_roll(g, s, 2, 1, ny)
                                    name:nil];
        n = [g additionWithPrimaryTensor:n
                         secondaryTensor:lvs_roll(g, s, 2, -1, ny)
                                    name:nil];
    }
    if (dim == 3u) {
        n = [g additionWithPrimaryTensor:n
                         secondaryTensor:lvs_roll(g, s, 1, 1, nz)
                                    name:nil];
        n = [g additionWithPrimaryTensor:n
                         secondaryTensor:lvs_roll(g, s, 1, -1, nz)
                                    name:nil];
    }
    const double two_d = 2.0 * (double)dim;
    // idx = (s + 1) (2d + 1) / 2 + (n + 2d) / 2, exact in float32.
    MPSGraphTensor *sp1 = [g
        additionWithPrimaryTensor:s
                  secondaryTensor:[g constantWithScalar:1.0
                                               dataType:MPSDataTypeFloat32]
                             name:nil];
    MPSGraphTensor *i0 = [g
        multiplicationWithPrimaryTensor:sp1
                        secondaryTensor:[g constantWithScalar:0.5 * (two_d + 1.0)
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    MPSGraphTensor *np = [g
        additionWithPrimaryTensor:n
                  secondaryTensor:[g constantWithScalar:two_d
                                               dataType:MPSDataTypeFloat32]
                             name:nil];
    MPSGraphTensor *i1 = [g
        multiplicationWithPrimaryTensor:np
                        secondaryTensor:[g constantWithScalar:0.5
                                                     dataType:MPSDataTypeFloat32]
                                   name:nil];
    MPSGraphTensor *idxf = [g additionWithPrimaryTensor:i0
                                        secondaryTensor:i1
                                                   name:nil];
    MPSGraphTensor *idx = [g castTensor:idxf
                                 toType:MPSDataTypeInt32
                                   name:nil];
    idx = [g reshapeTensor:idx withShape:@[ @(R), @(N) ] name:nil];
    MPSGraphTensor *thr = [g gatherAlongAxis:1
                           withUpdatesTensor:tbl
                               indicesTensor:idx
                                        name:nil];
    thr = [g reshapeTensor:thr withShape:@[ @(R), @(nz), @(ny), @(nx) ] name:nil];
    MPSGraphTensor *always = [g
        equalWithPrimaryTensor:thr
               secondaryTensor:[g constantWithScalar:(double)INT32_MAX
                                            dataType:MPSDataTypeInt32]
                          name:nil];
    MPSGraphTensor *lt = [g lessThanWithPrimaryTensor:w
                                      secondaryTensor:thr
                                                 name:nil];
    MPSGraphTensor *acc = [g logicalORWithPrimaryTensor:always
                                        secondaryTensor:lt
                                                   name:nil];
    MPSGraphTensor *flip = [g logicalANDWithPrimaryTensor:acc
                                          secondaryTensor:mask
                                                     name:nil];
    return [g selectWithPredicateTensor:flip
                    truePredicateTensor:[g negativeWithTensor:s name:nil]
                   falsePredicateTensor:s
                                   name:nil];
}

static BMVsLatGraph *build_ising_graph(const lvs_state *st, int in_i8,
                                       int out_i8, NSData *mask0,
                                       NSData *mask1)
{
    const bm_lattice_ising_desc *d = &st->idesc;
    NSArray<NSNumber *> *shape =
        @[ @(d->replicas), @(d->nz), @(d->ny), @(d->nx) ];
    NSArray<NSNumber *> *mshape = @[ @1, @(d->nz), @(d->ny), @(d->nx) ];
    const uint32_t dim = spin_dim(d->ny, d->nz);
    MPSGraph *g = [MPSGraph new];
    BMVsLatGraph *gr = [BMVsLatGraph new];
    gr.graph = g;
    gr.sIn = [g placeholderWithShape:shape
                            dataType:in_i8 ? MPSDataTypeInt8 : MPSDataTypeFloat32
                                name:nil];
    gr.words = [g placeholderWithShape:shape dataType:MPSDataTypeInt32 name:nil];
    gr.table = [g placeholderWithShape:@[ @(d->replicas), @(2u * (2u * dim + 1u)) ]
                              dataType:MPSDataTypeInt32
                                  name:nil];
    MPSGraphTensor *m0 = [g constantWithData:mask0
                                       shape:mshape
                                    dataType:MPSDataTypeBool];
    MPSGraphTensor *m1 = [g constantWithData:mask1
                                       shape:mshape
                                    dataType:MPSDataTypeBool];
    MPSGraphTensor *s = gr.sIn;
    if (in_i8) s = [g castTensor:s toType:MPSDataTypeFloat32 name:nil];
    s = ising_mpsg_pass(g, st, s, gr.words, gr.table, m0);
    s = ising_mpsg_pass(g, st, s, gr.words, gr.table, m1);
    if (out_i8) s = [g castTensor:s toType:MPSDataTypeInt8 name:nil];
    gr.sOut = s;
    return gr;
}

static BMVsLatCand *make_ising_mpsg(lvs_state *st, MPSGraphOptimization opt,
                                    NSString *name)
{
    const bm_lattice_ising_desc *d = &st->idesc;
    const uint32_t S = d->n_sweeps, dim = spin_dim(d->ny, d->nz);
    const uint64_t N = st->sites;
    NSArray<NSNumber *> *shape =
        @[ @(d->replicas), @(d->nz), @(d->ny), @(d->nx) ];
    NSMutableData *mk0 = [NSMutableData dataWithLength:(NSUInteger)N];
    NSMutableData *mk1 = [NSMutableData dataWithLength:(NSUInteger)N];
    uint8_t *p0 = (uint8_t *)mk0.mutableBytes, *p1 = (uint8_t *)mk1.mutableBytes;
    for (uint64_t i = 0u; i < N; i++) {
        const uint32_t x = (uint32_t)(i % d->nx);
        const uint32_t y = (uint32_t)((i / d->nx) % d->ny);
        const uint32_t z = (uint32_t)(i / ((uint64_t)d->nx * d->ny));
        const uint32_t par = (x + y + z) & 1u;
        p0[i] = par == 0u;
        p1[i] = par == 1u;
    }
    MPSGraphTensorData *tdIn = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->in[VS_BASE]
                    shape:shape
                 dataType:MPSDataTypeInt8];
    MPSGraphTensorData *tdOut = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->out[VS_BASE]
                    shape:shape
                 dataType:MPSDataTypeInt8];
    MPSGraphTensorData *tdF[2];
    for (int i = 0; i < 2; i++) {
        tdF[i] = [[MPSGraphTensorData alloc] initWithMTLBuffer:st->fbuf[i]
                                                         shape:shape
                                                      dataType:MPSDataTypeFloat32];
    }
    MPSGraphTensorData *tdTbl = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:st->tbl_buf
                    shape:@[ @(d->replicas), @(2u * (2u * dim + 1u)) ]
                 dataType:MPSDataTypeInt32];
    BMVsLatGraph *gr[4] = {nil, nil, nil, nil};
    BMVsLatStep *tmpl[4] = {nil, nil, nil, nil};
    NSMutableArray<BMVsLatStep *> *steps = [NSMutableArray new];
    for (uint32_t s = 0u; s < S; s++) {
        const int in_i8 = s == 0u, out_i8 = s + 1u == S;
        const int v = in_i8 * 2 + out_i8;
        if (gr[v] == nil) gr[v] = build_ising_graph(st, in_i8, out_i8, mk0, mk1);
        MPSGraphTensorData *tdW = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:st->words[s]
                        shape:shape
                     dataType:MPSDataTypeInt32];
        MPSGraphTensorData *din = in_i8 ? tdIn : tdF[(s - 1u) & 1u];
        MPSGraphTensorData *dout = out_i8 ? tdOut : tdF[s & 1u];
        NSDictionary *feeds =
            @{gr[v].sIn : din, gr[v].words : tdW, gr[v].table : tdTbl};
        NSDictionary *res = @{gr[v].sOut : dout};
        BMVsLatStep *step = tmpl[v] == nil
                                ? compile_lat_step(gr[v].graph, feeds, res, opt)
                                : clone_lat_step(tmpl[v], feeds, res);
        if (step == nil) return nil;
        if (tmpl[v] == nil) tmpl[v] = step;
        [steps addObject:step];
    }
    BMVsLatCand *c = [BMVsLatCand new];
    c.name = name;
    c.kind = LVS_CAND_MPSG;
    c.steps = steps;
    return c;
}

// ---------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------

static bm_status run_ours_once(lvs_state *st)
{
    void *in = (__bridge void *)st->in[VS_OURS];
    void *out = (__bridge void *)st->out[VS_OURS];
    switch (st->which) {
    case LVS_ISING:
        return bm_gpu_lattice_ising_sweep_f32(st->ctx, &st->idesc, in, out,
                                              st->beta, st->field, NULL, NULL,
                                              NULL);
    case LVS_HEIS:
        return bm_gpu_lattice_heisenberg_sweep_f32(st->ctx, &st->hdesc, in, out,
                                                   st->beta, NULL, NULL, NULL,
                                                   NULL);
    case LVS_SU2:
    case LVS_SU2B:
        return bm_gpu_lattice_su2_sweep_f32(st->ctx, &st->gdesc, in, out,
                                            st->beta, NULL, NULL, NULL);
    case LVS_SU3:
        return bm_gpu_lattice_su3_sweep_f32(st->ctx, &st->gdesc, in, out,
                                            st->beta, NULL, NULL, NULL);
    case LVS_WILSON:
        return bm_gpu_lattice_measure_f32(st->ctx, &st->mdesc, in, NULL, out,
                                          NULL, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_cpu_case(lvs_state *st, const void *in, void *out,
                              int vforce)
{
    switch (st->which) {
    case LVS_ISING:
        run_ising_cpu(st, (const int8_t *)in, (int8_t *)out);
        return BM_OK;
    case LVS_HEIS:
        run_vec_cpu(st, (const float *)in, (float *)out, vforce);
        return BM_OK;
    case LVS_SU2:
    case LVS_SU3:
    case LVS_SU2B:
        run_gauge_cpu(st, (const float *)in, (float *)out);
        return BM_OK;
    case LVS_WILSON:
        if (st->partial == NULL) return BM_ERR_MEMORY;
        run_wilson_cpu(st, (const float *)in, (float *)out);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status run_base_cand(lvs_state *st, BMVsLatCand *cnd, int use_ev)
{
    if (cnd.kind == LVS_CAND_MPSG) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_lvs_queue];
            if (mcb == nil) return BM_ERR_METAL;
            @try {
                for (BMVsLatStep *s in cnd.steps) {
                    [s.exec encodeToCommandBuffer:mcb
                                      inputsArray:s.execIn
                                     resultsArray:s.execOut
                              executionDescriptor:nil];
                }
            } @catch (NSException *ex) {
                (void)ex;
                return BM_ERR_GPU;
            }
            return wait_cb_lvs(mcb, use_ev);
        }
    }
    g_lvs_libm = 1;
    return run_cpu_case(st, st->in[VS_BASE].contents, st->out[VS_BASE].contents,
                        cnd.kind == LVS_CAND_VFORCE);
}

static bm_status trial_cand(lvs_state *st, BMVsLatCand *cnd, int use_ev,
                            double *med_ns)
{
    uint64_t t_warm0 = bm_cpu_now_ns();
    do {
        bm_status s = run_base_cand(st, cnd, use_ev);
        if (s != BM_OK) return s;
    } while (bm_cpu_now_ns() - t_warm0 < LVS_TRIAL_WARM_NS);
    double samples[LVS_TRIAL_SAMPLES];
    for (int i = 0; i < LVS_TRIAL_SAMPLES; i++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_base_cand(st, cnd, use_ev);
        uint64_t t1 = bm_cpu_now_ns();
        if (s != BM_OK) return s;
        samples[i] = (double)(t1 - t0);
    }
    *med_ns = median_double(samples, LVS_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status lvs_sample(void *vstate, int side, uint32_t calls,
                            uint64_t *ns)
{
    lvs_state *st = (lvs_state *)vstate;
    BMVsLatCand *base = st->cands[(NSUInteger)st->base_idx];
    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = side == VS_OURS ? run_ours_once(st)
                                      : run_base_cand(st, base, base.useEvent);
        if (s != BM_OK) return s;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void lvs_release(void *vstate)
{
    lvs_state *st = (lvs_state *)vstate;
    if (st == NULL) return;
    bm_gpu_lattice_free(st->ctx);
    free(st->beta);
    free(st->field);
    free(st->tbl);
    free(st->cpl);
    free(st->ref);
    free(st->ref_obs);
    free(st->partial);
    free(st->smear[0]);
    free(st->smear[1]);
    for (int s = 0; s < 2; s++) {
        st->in[s] = nil;
        st->out[s] = nil;
        st->fbuf[s] = nil;
    }
    st->tbl_buf = nil;
    st->words = nil;
    st->cands = nil;
    free(st);
}

static void zero_side_output(lvs_state *st, int side)
{
    memset(st->out[side].contents, 0, st->out[side].length);
}

static void corrupt_side(lvs_state *st, int side)
{
    if (st->which == LVS_ISING) {
        ((int8_t *)st->out[side].contents)[0] = 0;
    } else {
        ((float *)st->out[side].contents)[0] = NAN;
    }
}

// ---------------------------------------------------------------------------
// Initial configurations
// ---------------------------------------------------------------------------

static void init_su3(float *u, uint64_t *rng, double eps)
{
    for (int k = 0; k < 18; k++) u[k] = (float)(eps * rng_n(rng));
    if (eps < 1.0) {
        u[0] += 1.0f;
        u[8] += 1.0f;
        u[16] += 1.0f;
    }
    m3_reunit(u);
}

static void init_inputs(lvs_state *st, uint64_t seed)
{
    uint64_t rng = seed;
    float *f = (float *)st->in[VS_OURS].contents;
    const uint64_t R = st->replicas;
    switch (st->which) {
    case LVS_ISING: {
        int8_t *s = (int8_t *)st->in[VS_OURS].contents;
        for (uint64_t i = 0u; i < R * st->sites; i++) {
            s[i] = (rng_next(&rng) >> 63) ? 1 : -1;
        }
        break;
    }
    case LVS_HEIS:
        for (uint64_t i = 0u; i < R * st->sites; i++) {
            float v[3];
            double n2 = 0.0;
            do {
                n2 = 0.0;
                for (int c = 0; c < 3; c++) {
                    v[c] = (float)rng_n(&rng);
                    n2 += (double)v[c] * v[c];
                }
            } while (n2 < 1e-6);
            for (int c = 0; c < 3; c++) f[i * 3u + c] = (float)(v[c] / sqrt(n2));
        }
        break;
    case LVS_SU2:
    case LVS_SU2B:
        for (uint64_t i = 0u; i < R * 4u * st->sites; i++) {
            float *q = f + i * 4u;
            double n2 = 0.0;
            for (int c = 0; c < 4; c++) {
                q[c] = (float)rng_n(&rng);
                n2 += (double)q[c] * q[c];
            }
            for (int c = 0; c < 4; c++) q[c] = (float)(q[c] / sqrt(n2));
        }
        break;
    case LVS_SU3:
        for (uint64_t i = 0u; i < R * 4u * st->sites; i++) {
            init_su3(f + i * 18u, &rng, 1.0);
        }
        break;
    case LVS_WILSON:
        for (uint64_t i = 0u; i < R * 4u * st->sites; i++) {
            init_su3(f + i * 18u, &rng, 0.3);
        }
        break;
    }
    memcpy(st->in[VS_BASE].contents, st->in[VS_OURS].contents, st->in_bytes);
}

// ---------------------------------------------------------------------------
// Prepare
// ---------------------------------------------------------------------------

static bm_status lvs_fail(lvs_state *st, bm_status status, char *message,
                          size_t message_size, const char *fmt,
                          const char *name, const char *detail)
{
    lvs_release(st);
    snprintf(message, message_size, fmt, name, detail);
    return status;
}

bm_status vs_lattice_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        lvs_case which;
        bm_lattice_mode mode;
        int want_dims;
        const char *nm = request->name;
        if (strcmp(nm, "lattice.hetero.ising3d.f32") == 0) {
            which = LVS_ISING; mode = BM_LATTICE_HETERO; want_dims = 4;
        } else if (strcmp(nm, "lattice.hetero.heisenberg3d.f32") == 0) {
            which = LVS_HEIS; mode = BM_LATTICE_HETERO; want_dims = 4;
        } else if (strcmp(nm, "gpu.lattice.su2_4d.f32") == 0) {
            which = LVS_SU2; mode = BM_LATTICE_GPU; want_dims = 5;
        } else if (strcmp(nm, "gpu.lattice.su3_4d.f32") == 0) {
            which = LVS_SU3; mode = BM_LATTICE_GPU; want_dims = 5;
        } else if (strcmp(nm, "lattice.hetero.su2_batch.f32") == 0) {
            which = LVS_SU2B; mode = BM_LATTICE_HETERO; want_dims = 5;
        } else if (strcmp(nm, "gpu.lattice.wilson_loops.f32") == 0) {
            which = LVS_WILSON; mode = BM_LATTICE_GPU; want_dims = 4;
        } else {
            snprintf(message, message_size, "unknown lattice vs case: %s", nm);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dims, got %d", nm,
                     want_dims, request->dim_count);
            return BM_ERR_RANGE;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size, "%s: dim[%d] out of range", nm,
                         i);
                return BM_ERR_RANGE;
            }
        }
        bm_status status = open_lvs_metal(message, message_size);
        if (status != BM_OK) return status;

        lvs_state *st = (lvs_state *)calloc(1u, sizeof(lvs_state));
        if (st == NULL) return BM_ERR_MEMORY;
        st->which = which;
        st->corrupt = request->corrupt;
        st->cands = [NSMutableArray new];
        st->calls = 1u;
        const uint32_t d0 = (uint32_t)request->dims[0];
        const uint32_t d1 = (uint32_t)request->dims[1];
        const uint32_t d2 = (uint32_t)request->dims[2];
        const uint32_t d3 = (uint32_t)request->dims[3];
        const uint32_t d4 = want_dims == 5 ? (uint32_t)request->dims[4] : 1u;
        bm_status dst = BM_OK;
        double flops = 0.0;
        switch (which) {
        case LVS_ISING: {
            bm_lattice_ising_desc *d = &st->idesc;
            *d = (bm_lattice_ising_desc){
                .replicas = d3, .nx = d0, .ny = d1, .nz = d2,
                .n_sweeps = LVS_ISING_SWEEPS, .model = BM_LATTICE_ISING,
                .q = 2u, .update = BM_LATTICE_METROPOLIS, .coupling = 1.0f,
                .sweep_offset = 0u, .seed = 0x5151ABCD0151ull, .flags = 0u};
            dst = bm_lattice_ising_desc_check(d);
            st->replicas = d3;
            st->L[0] = d0; st->L[1] = d1; st->L[2] = d2; st->L[3] = 1u;
            st->sites = (uint64_t)d0 * d1 * d2;
            st->in_bytes = st->out_bytes = (uint64_t)d3 * st->sites;
            // Neighbour sum, threshold lookup and compare per site update,
            // plus a quarter of a Philox-4x32-10 block (about 80 ops).
            flops = 28.0 * (double)st->in_bytes * LVS_ISING_SWEEPS;
            break;
        }
        case LVS_HEIS: {
            bm_lattice_heisenberg_desc *d = &st->hdesc;
            *d = (bm_lattice_heisenberg_desc){
                .replicas = d3, .nx = d0, .ny = d1, .nz = d2, .n_comp = 3u,
                .n_sweeps = LVS_HEIS_SWEEPS, .n_overrelax = 1u,
                .update = BM_LATTICE_HEATBATH, .coupling = 1.0f,
                .metro_step = 0.0f, .sweep_offset = 0u,
                .seed = 0x5151ABCD0152ull, .flags = 0u};
            dst = bm_lattice_heisenberg_desc_check(d);
            st->replicas = d3;
            st->L[0] = d0; st->L[1] = d1; st->L[2] = d2; st->L[3] = 1u;
            st->sites = (uint64_t)d0 * d1 * d2;
            st->in_bytes = st->out_bytes =
                (uint64_t)d3 * st->sites * 3u * sizeof(float);
            // Overrelaxation (~30 flops) and heatbath (~70 flops plus a
            // Philox block and three transcendentals) per site and sweep.
            flops = 140.0 * (double)d3 * (double)st->sites * LVS_HEIS_SWEEPS;
            break;
        }
        case LVS_SU2:
        case LVS_SU3:
        case LVS_SU2B: {
            const int su3 = which == LVS_SU3;
            const uint32_t reps = which == LVS_SU2B ? d4 : 1u;
            const uint32_t sweeps = which == LVS_SU2B ? LVS_BATCH_SWEEPS : d4;
            bm_lattice_gauge_desc *d = &st->gdesc;
            *d = (bm_lattice_gauge_desc){
                .replicas = reps, .nx = d0, .ny = d1, .nz = d2, .nt = d3,
                .n_sweeps = sweeps, .n_overrelax = 1u,
                .update = BM_LATTICE_HEATBATH, .sweep_offset = 0u,
                .seed = 0x5151ABCD0153ull + (uint64_t)which, .flags = 0u};
            dst = bm_lattice_gauge_desc_check(d);
            const uint32_t nf = su3 ? 18u : 4u;
            st->replicas = reps;
            st->L[0] = d0; st->L[1] = d1; st->L[2] = d2; st->L[3] = d3;
            st->sites = (uint64_t)d0 * d1 * d2 * d3;
            st->in_bytes = st->out_bytes =
                (uint64_t)reps * 4u * st->sites * nf * sizeof(float);
            // Six staples and one heatbath (SU(2): ~600 flops; SU(3): three
            // subgroups, ~5400) plus one overrelaxation per link and sweep.
            flops = (su3 ? 10800.0 : 1160.0) * 4.0 * (double)reps *
                    (double)st->sites * (double)sweeps;
            break;
        }
        case LVS_WILSON: {
            const uint32_t rm = d0 < d1 ? d0 : d1;
            uint32_t rmax = rm < d2 ? rm : d2;
            if (rmax > LVS_LOOP_MAX) rmax = LVS_LOOP_MAX;
            const uint32_t tmax = d3 < LVS_LOOP_MAX ? d3 : LVS_LOOP_MAX;
            bm_lattice_measure_desc *d = &st->mdesc;
            *d = (bm_lattice_measure_desc){
                .field = BM_LATTICE_FIELD_SU3, .replicas = 1u, .nx = d0,
                .ny = d1, .nz = d2, .nt = d3, .q = 0u, .coupling = 0.0f,
                .r_max = rmax, .t_max = tmax, .n_smear = LVS_SMEAR_STEPS,
                .smear_rho = LVS_SMEAR_RHO, .flags = BM_LATTICE_SMEAR_SPATIAL};
            dst = bm_lattice_measure_desc_check(d);
            st->replicas = 1u;
            st->L[0] = d0; st->L[1] = d1; st->L[2] = d2; st->L[3] = d3;
            st->sites = (uint64_t)d0 * d1 * d2 * d3;
            st->obs_count = dst == BM_OK ? bm_lattice_measure_count(d) : 0u;
            st->in_bytes = 4u * st->sites * 18u * sizeof(float);
            st->out_bytes = (uint64_t)st->obs_count * sizeof(float);
            // SU(3) products per site: 12 plaquette, 48 rectangle, one
            // Polyakov, and sum_R [R + t_max (R + 4)] per spatial direction.
            // Each stout step: four spatial staples, W, about twelve
            // products in the exponential and the update, on three links.
            double mm = 73.0 + 66.0 * LVS_SMEAR_STEPS;
            for (uint32_t R = 1u; R <= rmax; R++) {
                mm += 3.0 * ((double)R + (double)tmax * ((double)R + 4.0));
            }
            flops = mm * 216.0 * (double)st->sites;
            break;
        }
        }
        if (dst != BM_OK) {
            return lvs_fail(st, BM_ERR_RANGE, message, message_size,
                            "%s: invalid lattice shape (%s)", nm,
                            bm_status_str(dst));
        }
        // Both sides' inputs and outputs, the reference, and for Ising the
        // MPSGraph float ping-pong pair and every sweep's words.
        const double base_mem = 2.0 * (double)(st->in_bytes + st->out_bytes) +
                                (double)st->out_bytes +
                                (which == LVS_WILSON ? 2.0 * (double)st->in_bytes
                                                     : 0.0);
        const double words_mem =
            which == LVS_ISING
                ? (double)st->in_bytes * 4.0 * (LVS_ISING_SWEEPS + 2.0)
                : 0.0;
        if (base_mem > (double)LVS_MAX_MEM_BYTES) {
            return lvs_fail(st, BM_ERR_RANGE, message, message_size,
                            "%s: %s above the 6 GiB cap", nm, "working set");
        }
        const int with_mpsg = which == LVS_ISING &&
                              base_mem + words_mem <= (double)LVS_MAX_MEM_BYTES;

        for (int s = 0; s < 2; s++) {
            st->in[s] = new_lvs_shared((size_t)st->in_bytes);
            st->out[s] = new_lvs_shared((size_t)st->out_bytes);
            if (st->in[s] == nil || st->out[s] == nil) {
                return lvs_fail(st, BM_ERR_METAL, message, message_size,
                                "%s: %s", nm, "Metal refused a buffer");
            }
        }
        st->beta = (float *)calloc(st->replicas, sizeof(float));
        if (st->beta == NULL) {
            return lvs_fail(st, BM_ERR_MEMORY, message, message_size, "%s: %s",
                            nm, "out of memory");
        }
        for (uint32_t r = 0u; r < st->replicas; r++) {
            const double t =
                st->replicas > 1u ? (double)r / (double)(st->replicas - 1u) : 0.5;
            switch (which) {
            case LVS_ISING: st->beta[r] = (float)(0.18 + 0.08 * t); break;
            case LVS_HEIS: st->beta[r] = (float)(0.55 + 0.30 * t); break;
            case LVS_SU2: st->beta[r] = 2.3f; break;
            case LVS_SU2B: st->beta[r] = (float)(2.0 + 0.6 * t); break;
            case LVS_SU3: st->beta[r] = 6.0f; break;
            case LVS_WILSON: st->beta[r] = 0.0f; break;
            }
        }
        if (which == LVS_ISING) {
            const uint32_t dim = spin_dim(st->idesc.ny, st->idesc.nz);
            st->field = (float *)calloc(st->replicas, sizeof(float));
            st->tbl = (uint32_t *)calloc((size_t)st->replicas * LVS_TSTRIDE,
                                         sizeof(uint32_t));
            if (st->field == NULL || st->tbl == NULL) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
            for (uint32_t r = 0u; r < st->replicas; r++) {
                st->field[r] = (r & 1u) ? 0.01f : 0.0f;
                ising_table(dim, (double)st->idesc.coupling, st->beta[r],
                            st->field[r], st->tbl + (size_t)r * LVS_TSTRIDE);
            }
        }
        if (which == LVS_HEIS) {
            st->cpl = (float *)calloc((size_t)st->replicas * 4u, sizeof(float));
            if (st->cpl == NULL) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
            // {J / c, h / c, beta c} with c = max(|J|, |h|) and h = 0.
            const double J = (double)st->hdesc.coupling;
            for (uint32_t r = 0u; r < st->replicas; r++) {
                float *cp = st->cpl + (size_t)r * 4u;
                const double c = fabs(J);
                cp[0] = c > 0.0 ? (float)(J / c) : 0.0f;
                cp[1] = 0.0f;
                cp[2] = c > 0.0 ? (float)((double)st->beta[r] * c) : 0.0f;
            }
        }
        if (which == LVS_WILSON) {
            st->partial = (double *)calloc(
                (size_t)LVS_GCD_PARTS * st->obs_count, sizeof(double));
            st->smear[0] = (float *)malloc((size_t)st->in_bytes);
            st->smear[1] = (float *)malloc((size_t)st->in_bytes);
            if (st->partial == NULL || st->smear[0] == NULL ||
                st->smear[1] == NULL) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
        }
        init_inputs(st, 151001ull + (uint64_t)which * 7919ull);

        status = bm_gpu_lattice_create((__bridge void *)g_lvs_dev,
                                       (__bridge void *)g_lvs_queue, mode,
                                       &st->ctx, message, message_size);
        if (status != BM_OK) {
            lvs_release(st);
            return status;
        }

        // Reference: the library's deterministic math (sweeps) or an
        // independent double-precision walk (measure).
        if (which == LVS_WILSON) {
            st->ref_obs = (double *)calloc(st->obs_count, sizeof(double));
            if (st->ref_obs == NULL) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
            if (wilson_reference(st, (const float *)st->in[VS_OURS].contents,
                                 st->ref_obs) != 0) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
        } else {
            st->ref = malloc((size_t)st->out_bytes);
            if (st->ref == NULL) {
                return lvs_fail(st, BM_ERR_MEMORY, message, message_size,
                                "%s: %s", nm, "out of memory");
            }
            g_lvs_libm = 0;
            run_cpu_case(st, st->in[VS_OURS].contents, st->ref, 0);
            if (which == LVS_HEIS) {
                st->ref_mean = vec_energy(st, (const float *)st->ref);
            } else if (which != LVS_ISING) {
                st->ref_mean = gauge_plaquette_d(st, (const float *)st->ref);
            }
        }

        // Ours once on fresh outputs, then its check.
        zero_side_output(st, VS_OURS);
        status = run_ours_once(st);
        if (status != BM_OK) {
            char why[64];
            snprintf(why, sizeof why, "ours failed (%s)", bm_status_str(status));
            return lvs_fail(st, status, message, message_size, "%s: %s", nm,
                            why);
        }
        if (st->corrupt == VS_OURS) corrupt_side(st, VS_OURS);
        pair->check_pass[VS_OURS] = verify_side(
            st, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Base candidates.
        if (which == LVS_ISING) {
            BMVsLatCand *c = [BMVsLatCand new];
            c.name = @"gcd.10T";
            c.kind = LVS_CAND_GCD;
            [st->cands addObject:c];
            if (with_mpsg) {
                const uint32_t dim = spin_dim(st->idesc.ny, st->idesc.nz);
                const uint32_t T = 2u * (2u * dim + 1u);
                st->tbl_buf = new_lvs_shared((size_t)st->replicas * T * 4u);
                st->fbuf[0] = new_lvs_shared((size_t)st->in_bytes * 4u);
                st->fbuf[1] = new_lvs_shared((size_t)st->in_bytes * 4u);
                st->words = [NSMutableArray new];
                int ok = st->tbl_buf != nil && st->fbuf[0] != nil &&
                         st->fbuf[1] != nil;
                for (uint32_t s = 0u; ok && s < st->idesc.n_sweeps; s++) {
                    id<MTLBuffer> wb = new_lvs_shared((size_t)st->in_bytes * 4u);
                    if (wb == nil) {
                        ok = 0;
                        break;
                    }
                    ising_words_job wj = {st, (int32_t *)wb.contents, s};
                    lvs_par((uint64_t)st->replicas * st->idesc.ny * st->idesc.nz,
                            ising_words_part, &wj);
                    [st->words addObject:wb];
                }
                if (ok) {
                    int32_t *tb = (int32_t *)st->tbl_buf.contents;
                    for (uint32_t r = 0u; r < st->replicas; r++) {
                        for (uint32_t k = 0u; k < T; k++) {
                            tb[(size_t)r * T + k] = (int32_t)(
                                st->tbl[(size_t)r * LVS_TSTRIDE + k] ^ 0x80000000u);
                        }
                    }
                    BMVsLatCand *c1 = make_ising_mpsg(
                        st, MPSGraphOptimizationLevel1, @"mpsg.exL1");
                    BMVsLatCand *c0 = make_ising_mpsg(
                        st, MPSGraphOptimizationLevel0, @"mpsg.exL0");
                    if (c1 != nil) [st->cands addObject:c1];
                    if (c0 != nil) [st->cands addObject:c0];
                }
            }
        } else {
            BMVsLatCand *c = [BMVsLatCand new];
            c.name = @"gcd.10T";
            c.kind = LVS_CAND_GCD;
            [st->cands addObject:c];
            if (which == LVS_HEIS) {
                BMVsLatCand *v = [BMVsLatCand new];
                v.name = @"vforce.10T";
                v.kind = LVS_CAND_VFORCE;
                [st->cands addObject:v];
            }
        }

        int best_ci = -1, best_gpu_ci = -1;
        double best_shown = INFINITY, best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';
        for (NSUInteger ci = 0u; ci < st->cands.count; ci++) {
            BMVsLatCand *cnd = st->cands[ci];
            zero_side_output(st, VS_BASE);
            bm_status rs = run_base_cand(st, cnd, 0);
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            if (rs == BM_OK) cpass = verify_side(st, VS_BASE, ctxt, sizeof ctxt);
            double ns = INFINITY;
            if (rs == BM_OK && cpass) {
                if (trial_cand(st, cnd, 0, &ns) != BM_OK) ns = INFINITY;
            }
            const double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                int nw = snprintf(pair->trials + used,
                                  sizeof pair->trials - used, "%s%s=%.4g",
                                  ci == 0u ? "" : " ", cnd.name.UTF8String, ns);
                if (nw > 0) {
                    const size_t add = (size_t)nw;
                    const size_t rem = sizeof pair->trials - used;
                    used += add < rem ? add : rem;
                }
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = (int)ci;
            }
            if (cnd.kind == LVS_CAND_MPSG && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = (int)ci;
            }
        }
        if (best_ci < 0) {
            char why[sizeof pair->trials + 8];
            snprintf(why, sizeof why, "%s", pair->trials);
            return lvs_fail(st, BM_ERR_GPU, message, message_size,
                            "%s: no baseline passed its check (%s)", nm, why);
        }
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            BMVsLatCand *gc = st->cands[(NSUInteger)best_gpu_ci];
            double ev_ns = INFINITY;
            if (trial_cand(st, gc, 1, &ev_ns) == BM_OK && isfinite(ev_ns)) {
                const double ev_sh = shown_4g(ev_ns);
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
        BMVsLatCand *win = st->cands[(NSUInteger)best_ci];
        snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
                 win.name.UTF8String, win.useEvent ? ".ev" : "");

        // The winner once more on fresh outputs, then its check.
        zero_side_output(st, VS_BASE);
        status = run_base_cand(st, win, win.useEvent);
        if (status != BM_OK) {
            return lvs_fail(st, status, message, message_size, "%s: %s", nm,
                            "winning base failed");
        }
        if (st->corrupt == VS_BASE) corrupt_side(st, VS_BASE);
        pair->check_pass[VS_BASE] = verify_side(
            st, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Settle the replica split's calibration outside the timed blocks.
        if (mode == BM_LATTICE_HETERO && pair->check_pass[VS_OURS]) {
            for (int w = 0; w < 6; w++) (void)run_ours_once(st);
        }
        free(st->ref);
        st->ref = NULL;

        pair->state = st;
        pair->sample = lvs_sample;
        pair->release = lvs_release;
        pair->bytes = (double)(st->in_bytes + st->out_bytes);
        pair->flops = flops;
        pair->calls = st->calls;
        return BM_OK;
    }
}
