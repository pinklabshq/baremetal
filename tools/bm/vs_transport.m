// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/status.h>
#include <baremetal/timing.h>
#include <baremetal/transport.h>

// Six radiation and neutron transport cases on seeded media: the
// whole-machine ray optical depth with Woodcock and ratio tracking, the
// whole-machine Monte Carlo photon transport with Henyey-Greenstein
// scattering and next-event estimation, the GPU 4-group k-eigenvalue power
// iteration, the GPU and whole-machine S_N source iteration sweeps, and the
// GPU flux-limited diffusion steps. Every case checks both sides on 100% of
// the outputs against a pure-double reference: the deterministic outputs
// element by element, and the Monte Carlo outputs against a double replay of
// the same Philox streams plus the statistical and exact invariants that hold
// for any correct implementation. Ours races the fastest passing baseline
// among a 10-thread GCD implementation whose timed calls never allocate, the
// same with vForce transcendentals or vDSP vector kernels, Accelerate's
// sparse conjugate gradients, and MPSGraph (L1, L0, executable L1/L0, all
// waited on a shared event).

#define TVS_THREADS 10u
#define TVS_TRIAL_SAMPLES 3
#define TVS_TRIAL_WARM_NS 15000000ull
#define TVS_SPIN_TIMEOUT_NS 60000000000ull
#define TVS_MAX_CANDS 8
#define TVS_MAX_RAM (6ull << 30)
#define TVS_OVERHEAD (256ull << 20)
#define TVS_SEED 143ull
#define TVS_IO 4
#define TVS_VF_BATCH 512u
#define TVS_PI 3.14159265358979323846
#define TVS_TENTATIVE_CAP (1u << 20)
#define TVS_TAG_RAY 0x52415931u
#define TVS_TAG_PHOTON 0x50484f31u
#define TVS_TAG_KEFF 0x4b454631u
#define TVS_TAG_COMB 0x434f4d31u
#define TVS_KEFF_G 4u
#define TVS_KEFF_N 20u
#define TVS_KEFF_ROW (3u * TVS_KEFF_G + TVS_KEFF_G * TVS_KEFF_G)
#define TVS_FLD_G 2u
#define TVS_FLD_TOL 1.0e-6f
#define TVS_FLD_ITERS 1000u
#define TVS_SN_ITERS 4u

typedef enum tvs_kind {
    TK_RAY = 0,
    TK_MC = 1,
    TK_KEFF = 2,
    TK_SN_GPU = 3,
    TK_SN_HET = 4,
    TK_FLD = 5,
} tvs_kind;

typedef enum tvs_cand {
    TC_GCD = 0,
    TC_VFORCE = 1,
    TC_VDSP = 2,
    TC_SPARSE = 3,
    TC_MPSG_L1 = 4,
    TC_MPSG_L0 = 5,
    TC_MPSG_EX_L1 = 6,
    TC_MPSG_EX_L0 = 7,
} tvs_cand;

static id<MTLDevice> g_tvs_dev;
static id<MTLCommandQueue> g_tvs_q;
static id<MTLSharedEvent> g_tvs_ev;
static uint64_t g_tvs_sig;

static bm_status tvs_open_metal(char *message, size_t message_size)
{
    if (g_tvs_dev != nil) return BM_OK;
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
    g_tvs_dev = dev;
    g_tvs_q = q;
    g_tvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg(tvs_cand c)
{
    return c >= TC_MPSG_L1 && c <= TC_MPSG_EX_L0;
}

static inline int is_sn(tvs_kind k) { return k == TK_SN_GPU || k == TK_SN_HET; }

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_tvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_tvs_sig;
    [mcb encodeSignalEvent:g_tvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_tvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > TVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

#define TVS_PAR(...)                                                           \
    dispatch_apply(TVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                   ^(size_t tid_) __VA_ARGS__)

static inline size_t part_lo(size_t n, size_t t)
{
    return n * t / TVS_THREADS;
}

// Element-by-element comparison: finite, rel_l2 and the largest |error|.
static void cmp_f32(const float *got, const double *ref, size_t n, double *rel,
                    double *mx, double *mref, int *finite)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    *finite = 1;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *finite = 0;
            *rel = INFINITY;
            *mx = INFINITY;
            *mref = 0.0;
            return;
        }
        const double d = fabs(g - r);
        e2 += d * d;
        r2 += r * r;
        if (d > ma) ma = d;
        if (fabs(r) > mr) mr = fabs(r);
    }
    *rel = sqrt(e2) / (sqrt(r2) + 1e-300);
    *mx = ma;
    *mref = mr;
}

// ---------------------------------------------------------------------------
// Philox-4x32-10 streams in the documented draw order
// ---------------------------------------------------------------------------

static inline void px_philox(uint32_t c0, uint32_t c1, uint32_t c2,
                             uint32_t c3, uint32_t k0, uint32_t k1,
                             uint32_t *out)
{
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

typedef struct px_rng {
    uint32_t k0, k1, c0, c2, c3, ctr, used;
    uint32_t buf[4];
} px_rng;

static inline void px_init(px_rng *r, uint64_t seed, uint32_t index,
                           uint32_t aux, uint32_t tag)
{
    r->k0 = (uint32_t)seed;
    r->k1 = (uint32_t)(seed >> 32);
    r->c0 = index;
    r->c2 = aux;
    r->c3 = tag;
    r->ctr = 0u;
    r->used = 4u;
}

static inline uint32_t px_u32(px_rng *r)
{
    if (r->used >= 4u) {
        px_philox(r->c0, r->ctr, r->c2, r->c3, r->k0, r->k1, r->buf);
        r->ctr++;
        r->used = 0u;
    }
    return r->buf[r->used++];
}

static inline float fu_open(px_rng *r)
{
    return (float)((px_u32(r) >> 8) + 1u) * 5.9604644775390625e-8f;
}

static inline float fu_half(px_rng *r)
{
    return (float)(px_u32(r) >> 8) * 5.9604644775390625e-8f;
}

static inline double du_open(px_rng *r)
{
    return (double)((px_u32(r) >> 8) + 1u) * 0x1.0p-24;
}

static inline double du_half(px_rng *r)
{
    return (double)(px_u32(r) >> 8) * 0x1.0p-24;
}

// floor(x24 * step / 2^24) and the systematic comb, in exact integers.
static inline uint64_t comb_off(uint32_t x24, uint64_t step)
{
    return (uint64_t)x24 * (step >> 24) +
           (((uint64_t)x24 * (step & 0xFFFFFFull)) >> 24);
}

static inline uint64_t comb_at(uint64_t j, uint64_t step, uint64_t rem,
                               uint64_t n, uint64_t off)
{
    return j * step + (j * rem) / n + off;
}

static inline uint32_t prefix_find(const uint64_t *pre, uint32_t cnt,
                                   uint64_t t)
{
    uint32_t lo = 0u, hi = cnt;
    while (hi - lo > 1u) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (pre[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// Float voxel geometry for the GCD baselines
// ---------------------------------------------------------------------------

typedef struct fgeo {
    int32_t n[3];
    float h[3], invh[3], len[3];
    size_t nx, nxy, cells;
    float inv_vol, hmin;
} fgeo;

static void fgeo_init(fgeo *g, const bm_transport_grid *grid)
{
    const uint32_t n[3] = {grid->nx, grid->ny, grid->nz};
    const float h[3] = {grid->dx, grid->dy, grid->dz};
    for (int a = 0; a < 3; a++) {
        g->n[a] = (int32_t)n[a];
        g->h[a] = h[a];
        g->invh[a] = (float)(1.0 / (double)h[a]);
        g->len[a] = (float)((double)n[a] * h[a]);
    }
    g->nx = grid->nx;
    g->nxy = (size_t)grid->nx * grid->ny;
    g->cells = g->nxy * grid->nz;
    g->inv_vol = (float)(1.0 / ((double)h[0] * h[1] * h[2]));
    g->hmin = fminf(h[0], fminf(h[1], h[2]));
}

static inline int32_t f_axis(const fgeo *g, int a, float p)
{
    float f = floorf(p * g->invh[a]);
    f = fmaxf(f, 0.0f);
    f = fminf(f, (float)(g->n[a] - 1));
    return (int32_t)f;
}

static inline size_t f_cell(const fgeo *g, const float *x)
{
    return (size_t)f_axis(g, 2, x[2]) * g->nxy +
           (size_t)f_axis(g, 1, x[1]) * g->nx + (size_t)f_axis(g, 0, x[0]);
}

typedef struct fdda {
    int32_t i[3], st[3], up[3];
    float inv[3], org[3];
} fdda;

static inline void fdda_init(fdda *w, const fgeo *g, const float *org,
                             const float *d, const float *p)
{
    for (int a = 0; a < 3; a++) {
        w->i[a] = f_axis(g, a, p[a]);
        w->org[a] = org[a];
        w->st[a] = d[a] > 0.0f ? 1 : (d[a] < 0.0f ? -1 : 0);
        w->up[a] = d[a] > 0.0f ? 1 : 0;
        w->inv[a] = w->st[a] != 0 ? 1.0f / d[a] : 0.0f;
    }
}

static inline float fdda_next(const fdda *w, const fgeo *g, float lim,
                              int *ax)
{
    float tn = lim;
    *ax = -1;
    for (int a = 0; a < 3; a++) {
        if (w->st[a] == 0) continue;
        const float tb =
            fmaf((float)(w->i[a] + w->up[a]), g->h[a], -w->org[a]) *
            w->inv[a];
        if (tb < tn) {
            tn = tb;
            *ax = a;
        }
    }
    return tn;
}

static inline size_t fdda_cell(const fdda *w, const fgeo *g)
{
    return (size_t)w->i[2] * g->nxy + (size_t)w->i[1] * g->nx +
           (size_t)w->i[0];
}

static inline int fdda_step(fdda *w, const fgeo *g, int ax)
{
    w->i[ax] += w->st[ax];
    return w->i[ax] >= 0 && w->i[ax] < g->n[ax];
}

static int f_clip(const fgeo *g, const float *o, const float *d, float *t0,
                  float *t1)
{
    float a = *t0, b = *t1;
    for (int ax = 0; ax < 3; ax++) {
        if (d[ax] != 0.0f) {
            const float inv = 1.0f / d[ax];
            float ta = (0.0f - o[ax]) * inv, tb = (g->len[ax] - o[ax]) * inv;
            if (ta > tb) {
                const float s = ta;
                ta = tb;
                tb = s;
            }
            a = fmaxf(a, ta);
            b = fminf(b, tb);
        } else if (o[ax] < 0.0f || o[ax] > g->len[ax]) {
            return 0;
        }
    }
    *t0 = a;
    *t1 = b;
    return a < b;
}

// Integral of sig[stride * cell] (+ the next float when two) along o + t d.
static float f_tau(const fgeo *g, const float *sig, size_t stride, int two,
                   const float *o, const float *d, float t0, float t1)
{
    if (!f_clip(g, o, d, &t0, &t1)) return 0.0f;
    float p[3];
    for (int a = 0; a < 3; a++) p[a] = fmaf(t0, d[a], o[a]);
    fdda w;
    fdda_init(&w, g, o, d, p);
    float acc = 0.0f, t = t0;
    for (;;) {
        int ax;
        const float tn = fdda_next(&w, g, t1, &ax);
        const size_t c = fdda_cell(&w, g) * stride;
        const float s = two ? sig[c] + sig[c + 1u] : sig[c];
        if (tn > t) acc = fmaf(s, tn - t, acc);
        if (ax < 0 || !fdda_step(&w, g, ax)) break;
        t = fmaxf(t, tn);
    }
    return acc;
}

static inline void f_norm3(const float *v, float *d)
{
    const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
    const float x = v[0] / m, y = v[1] / m, z = v[2] / m;
    const float inv = 1.0f / sqrtf(x * x + y * y + z * z);
    d[0] = x * inv;
    d[1] = y * inv;
    d[2] = z * inv;
}

static inline void f_iso(px_rng *R, float *d)
{
    const float mu = 1.0f - 2.0f * fu_half(R);
    const float ph = 6.28318530717958647692f * fu_half(R);
    const float s = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
    d[0] = s * cosf(ph);
    d[1] = s * sinf(ph);
    d[2] = mu;
}

// ---------------------------------------------------------------------------
// Double voxel geometry for the references
// ---------------------------------------------------------------------------

typedef struct dgeo {
    int n[3];
    double h[3], len[3];
    size_t nx, nxy, cells;
    double vol, hmin;
} dgeo;

static void dgeo_init(dgeo *g, const bm_transport_grid *grid)
{
    const uint32_t n[3] = {grid->nx, grid->ny, grid->nz};
    const double h[3] = {grid->dx, grid->dy, grid->dz};
    for (int a = 0; a < 3; a++) {
        g->n[a] = (int)n[a];
        g->h[a] = h[a];
        g->len[a] = (double)n[a] * h[a];
    }
    g->nx = grid->nx;
    g->nxy = (size_t)grid->nx * grid->ny;
    g->cells = g->nxy * grid->nz;
    g->vol = h[0] * h[1] * h[2];
    g->hmin = fmin(h[0], fmin(h[1], h[2]));
}

static int d_clip(const double *len, const double *o, const double *d,
                  double *t0, double *t1)
{
    for (int a = 0; a < 3; a++) {
        if (d[a] == 0.0) {
            if (o[a] < 0.0 || o[a] > len[a]) return 0;
            continue;
        }
        double ta = -o[a] / d[a], tb = (len[a] - o[a]) / d[a];
        if (ta > tb) {
            const double t = ta;
            ta = tb;
            tb = t;
        }
        *t0 = fmax(*t0, ta);
        *t1 = fmin(*t1, tb);
    }
    return *t1 > *t0;
}

static size_t d_cell(const dgeo *g, const double *x)
{
    size_t i[3];
    for (int a = 0; a < 3; a++) {
        double f = floor(x[a] / g->h[a]);
        if (f < 0.0) f = 0.0;
        if (f > g->n[a] - 1.0) f = g->n[a] - 1.0;
        i[a] = (size_t)f;
    }
    return i[2] * g->nxy + i[1] * g->nx + i[0];
}

static double d_exit(const dgeo *g, const double *x, const double *d)
{
    double t = INFINITY;
    for (int a = 0; a < 3; a++) {
        if (d[a] > 0.0) t = fmin(t, (g->len[a] - x[a]) / d[a]);
        if (d[a] < 0.0) t = fmin(t, -x[a] / d[a]);
    }
    return t;
}

// Walks o + t d (|d| = 1), t in [t0, t1] clipped to the box, piece by piece
// between consecutive plane crossings, each piece in the cell of its
// midpoint. Returns the integral of field (when given) and adds wv times
// each piece's length into grid (when given); *segs counts the pieces.
static double d_walk(const dgeo *g, const double *o, const double *d,
                     double t0, double t1, const double *field, double *grid,
                     double wv, uint64_t *segs)
{
    if (!d_clip(g->len, o, d, &t0, &t1)) return 0.0;
    double next[3];
    long idx[3];
    int st[3];
    for (int a = 0; a < 3; a++) {
        const double p = o[a] + t0 * d[a];
        if (d[a] > 0.0) {
            st[a] = 1;
            idx[a] = (long)floor(p / g->h[a]) + 1;
        } else if (d[a] < 0.0) {
            st[a] = -1;
            idx[a] = (long)ceil(p / g->h[a]) - 1;
        } else {
            st[a] = 0;
            idx[a] = 0;
        }
        next[a] = st[a] != 0 ? ((double)idx[a] * g->h[a] - o[a]) / d[a]
                             : INFINITY;
    }
    double t = t0, acc = 0.0;
    uint64_t k = 0u;
    for (;;) {
        double tn = fmin(next[0], fmin(next[1], next[2]));
        if (tn > t1) tn = t1;
        if (tn > t) {
            const double m = 0.5 * (t + tn);
            const double x[3] = {o[0] + m * d[0], o[1] + m * d[1],
                                 o[2] + m * d[2]};
            const size_t c = d_cell(g, x);
            if (field != NULL) acc += field[c] * (tn - t);
            if (grid != NULL) grid[c] += wv * (tn - t);
            k++;
        }
        if (tn >= t1) break;
        for (int a = 0; a < 3; a++) {
            if (st[a] != 0 && next[a] <= tn) {
                idx[a] += st[a];
                next[a] = ((double)idx[a] * g->h[a] - o[a]) / d[a];
            }
        }
        t = tn;
    }
    if (segs != NULL) *segs += k;
    return acc;
}

// ---------------------------------------------------------------------------
// Smooth seeded fields: a sum of Gaussian blobs at cell centers, in [0, 1]
// ---------------------------------------------------------------------------

#define TVS_BLOBS 5

typedef struct blobs {
    double c[TVS_BLOBS][3], w[TVS_BLOBS], a[TVS_BLOBS];
} blobs;

static void blobs_make(uint64_t *s, const double *len, blobs *b)
{
    const double lm = fmax(len[0], fmax(len[1], len[2]));
    for (int k = 0; k < TVS_BLOBS; k++) {
        for (int a = 0; a < 3; a++) b->c[k][a] = len[a] * rng_u01(s);
        b->w[k] = lm * (0.08 + 0.17 * rng_u01(s));
        b->a[k] = 0.4 + 0.6 * rng_u01(s);
    }
}

static void blobs_fill(const blobs *b, const bm_transport_grid *g, float lo,
                       float span, float *out, size_t stride)
{
    const size_t nx = g->nx, ny = g->ny, nz = g->nz;
    const double h[3] = {g->dx, g->dy, g->dz};
    for (size_t k = 0u; k < nz; k++)
        for (size_t j = 0u; j < ny; j++)
            for (size_t i = 0u; i < nx; i++) {
                const double x[3] = {(i + 0.5) * h[0], (j + 0.5) * h[1],
                                     (k + 0.5) * h[2]};
                double v = 0.0;
                for (int q = 0; q < TVS_BLOBS; q++) {
                    double r2 = 0.0;
                    for (int a = 0; a < 3; a++) {
                        const double dd = x[a] - b->c[q][a];
                        r2 += dd * dd;
                    }
                    v += b->a[q] * exp(-0.5 * r2 / (b->w[q] * b->w[q]));
                }
                const size_t c = (k * ny + j) * nx + i;
                out[c * stride] = lo + span * (float)fmin(1.0, v);
            }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

typedef struct tvs_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
} tvs_bundle;

typedef struct tvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in, *l1_out, *l0_in, *l0_out;
} tvs_args;

typedef struct tvs_acc {
    double t[8];
    double kc, kt;
    uint32_t leaks;
    uint64_t qsum;
    double d[TVS_FLD_G][2];
    float mx[TVS_FLD_G];
    char pad[64];
} tvs_acc;

typedef struct tvs_state {
    tvs_kind kind;
    tvs_cand base_cand;
    uint32_t n, n_gen, A, steps;
    bm_transport_grid grid;
    size_t cells;
    fgeo fg;
    bm_transport_ray_params rp;
    bm_transport_mc_params mp;
    bm_transport_keff_params kp;
    bm_transport_sn_params sp;
    bm_transport_fld_params lp;
    bm_gpu_transport *eng;
    uint32_t n_slots;
    size_t len[TVS_IO];
    int role[TVS_IO]; // 0 input, 1 output, 2 state (input and output)
    // Ours: shared buffers; a state slot changes in place.
    id<MTLBuffer> o[TVS_IO];
    // The CPU baselines' own copies, a state slot's initial value, and the
    // copy a state slot's check reads.
    float *b[TVS_IO];
    float *init[TVS_IO];
    float *chk[TVS_IO];
    tvs_acc acc[TVS_THREADS];
    // Ray and photon majorants, and the photon walk constants.
    float maj, inv_maj, w0, w_rr;
    // Per-thread grids (photon flux, S_N scalar flux) and vForce batches.
    float *priv;
    float *vf;
    // k-eigenvalue: majorants per group, generation scratch.
    float kmaj[TVS_KEFF_G], kinv[TVS_KEFF_G];
    float *k_sites, *k_next;
    uint32_t *k_q;
    uint64_t *k_pre;
    uint32_t k_bins[512];
    // S_N: quadrature, previous iterate, per-thread face buffers.
    float *dirs;
    float *phi_prev;
    float *face;
    // Diffusion: face coefficients, diagonal and PCG vectors.
    float *f_kap, *f_dia, *f_x, *f_r, *f_z, *f_p, *f_ap;
    float f_scal[TVS_FLD_G];
    double f_alpha[TVS_FLD_G], f_beta[TVS_FLD_G];
    int f_active[TVS_FLD_G];
    float c_dt_h2[3];
    // Accelerate sparse CG: lower-triangle CSC pattern and values.
    long *sp_cs;
    int *sp_ri;
    float *sp_val;
    float *sp_b;
    size_t sp_nnz;
    // MPSGraph diffusion step: e ping-pongs between m_e[0] and m_e[1].
    int has_mpsg;
    uint32_t par;
    id<MTLBuffer> m_e[2];
    id<MTLBuffer> m_in[3];
    tvs_bundle bun;
    tvs_args args[2];
} tvs_state;

// ---------------------------------------------------------------------------
// 1. Ray optical depth: 10-thread GCD (float)
// ---------------------------------------------------------------------------

static void f_track(const tvs_state *st, const float *sig, const float *r,
                    const float *d, uint32_t index, float *out)
{
    float t0 = r[3], t1 = r[7];
    float ratio = 1.0f, hit = -1.0f;
    if (f_clip(&st->fg, r, d, &t0, &t1)) {
        px_rng R;
        px_init(&R, st->rp.seed, index, 0u, TVS_TAG_RAY);
        float t = t0;
        for (uint32_t ev = 0u; ev < TVS_TENTATIVE_CAP; ev++) {
            t += -logf(fu_open(&R)) * st->inv_maj;
            const float v = fu_half(&R);
            if (!(t < t1)) break;
            float p[3];
            for (int a = 0; a < 3; a++) p[a] = fmaf(t, d[a], r[a]);
            const float s = sig[f_cell(&st->fg, p)];
            if (hit < 0.0f && v * st->maj < s) hit = t;
            ratio *= (st->maj - s) * st->inv_maj;
            if (ratio < 1.0e-30f) {
                ratio = 0.0f;
                if (hit >= 0.0f) break;
            }
        }
    }
    out[2] = ratio;
    out[3] = hit;
}

static void gcd_ray(tvs_state *st, int vforce)
{
    const float *rays = st->b[0], *sig = st->b[1];
    float *out = st->b[2];
    const size_t n = st->n;
    TVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        if (!vforce) {
            for (size_t i = lo; i < hi; i++) {
                const float *r = rays + 8u * i;
                float d[3];
                f_norm3(r + 4, d);
                const float tau =
                    f_tau(&st->fg, sig, 1u, 0, r, d, r[3], r[7]);
                out[4u * i] = tau;
                out[4u * i + 1u] = expf(-tau);
                f_track(st, sig, r, d, (uint32_t)i, out + 4u * i);
            }
        } else {
            float *nt = st->vf + tid_ * 2u * TVS_VF_BATCH;
            float *ex = nt + TVS_VF_BATCH;
            for (size_t b0 = lo; b0 < hi; b0 += TVS_VF_BATCH) {
                const size_t b1 =
                    b0 + TVS_VF_BATCH < hi ? b0 + TVS_VF_BATCH : hi;
                for (size_t i = b0; i < b1; i++) {
                    const float *r = rays + 8u * i;
                    float d[3];
                    f_norm3(r + 4, d);
                    const float tau =
                        f_tau(&st->fg, sig, 1u, 0, r, d, r[3], r[7]);
                    out[4u * i] = tau;
                    nt[i - b0] = -tau;
                }
                const int cnt = (int)(b1 - b0);
                vvexpf(ex, nt, &cnt);
                for (size_t i = b0; i < b1; i++) {
                    const float *r = rays + 8u * i;
                    float d[3];
                    f_norm3(r + 4, d);
                    out[4u * i + 1u] = ex[i - b0];
                    f_track(st, sig, r, d, (uint32_t)i, out + 4u * i);
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// 2. Monte Carlo photon transport: 10-thread GCD (float)
// ---------------------------------------------------------------------------

static inline float f_hg_cos(float g, float xi)
{
    if (fabsf(g) < 1.0e-3f) return 1.0f - 2.0f * xi;
    const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi);
    const float c = (1.0f + g * g - s * s) / (2.0f * g);
    return fminf(1.0f, fmaxf(-1.0f, c));
}

static inline float f_hg_pdf(float g, float mu)
{
    const float den = 1.0f + g * g - 2.0f * g * mu;
    return 0.0795774715459476679f * (1.0f - g * g) / (den * sqrtf(den));
}

static inline void f_rotate(float *d, float ct, float ph)
{
    const float st = sqrtf(fmaxf(0.0f, 1.0f - ct * ct));
    const float cp = cosf(ph), sp = sinf(ph);
    float n[3];
    if (fabsf(d[2]) > 0.99999f) {
        n[0] = st * cp;
        n[1] = st * sp;
        n[2] = d[2] > 0.0f ? ct : -ct;
    } else {
        const float t = sqrtf(1.0f - d[2] * d[2]);
        n[0] = st * (d[0] * d[2] * cp - d[1] * sp) / t + d[0] * ct;
        n[1] = st * (d[1] * d[2] * cp + d[0] * sp) / t + d[1] * ct;
        n[2] = -st * cp * t + d[2] * ct;
    }
    const float inv = 1.0f / sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    d[0] = n[0] * inv;
    d[1] = n[1] * inv;
    d[2] = n[2] * inv;
}

// Adds wv * length to the cells along x + t d, t < s; 1 when it leaves.
static int f_walk_tally(const fgeo *g, const float *x, const float *d, float s,
                        float wv, float *flux)
{
    fdda w;
    fdda_init(&w, g, x, d, x);
    float t = 0.0f;
    for (;;) {
        int ax;
        const float tn = fdda_next(&w, g, s, &ax);
        if (tn > t) flux[fdda_cell(&w, g)] += wv * (tn - t);
        if (ax < 0) return 0;
        if (!fdda_step(&w, g, ax)) return 1;
        t = fmaxf(t, tn);
    }
}

static float f_nee(const tvs_state *st, const float *med, const float *x,
                   float w, float pv)
{
    const fgeo *g = &st->fg;
    float v[3];
    for (int a = 0; a < 3; a++) v[a] = st->mp.detector[a] - x[a];
    const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
    if (!(m > 0.0f)) return w * pv * 4.0f / (g->hmin * g->hmin);
    float d[3];
    f_norm3(v, d);
    const float r = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const float tau = f_tau(g, med, 4u, 1, x, d, 0.0f, r);
    const float re = fmaxf(r, 0.5f * g->hmin);
    return w * pv * expf(-tau) / (re * re);
}

static void f_photon(const tvs_state *st, const float *med, uint32_t i,
                     float *flux, double *t)
{
    const fgeo *g = &st->fg;
    px_rng R;
    px_init(&R, st->mp.seed, i, 0u, TVS_TAG_PHOTON);
    float x[3] = {st->mp.source[0], st->mp.source[1], st->mp.source[2]};
    float d[3];
    f_iso(&R, d);
    float w = st->w0;
    t[0] += w;
    t[5] += f_nee(st, med, x, w, 0.0795774715459476679f);
    uint32_t real = 0u;
    for (uint32_t ev = 0u;; ev++) {
        if (ev >= TVS_TENTATIVE_CAP) {
            t[3] += w;
            return;
        }
        const float s = -logf(fu_open(&R)) * st->inv_maj;
        const float v = fu_half(&R);
        if (f_walk_tally(g, x, d, s, w * g->inv_vol, flux)) {
            t[2] += w;
            return;
        }
        for (int a = 0; a < 3; a++) x[a] = fmaf(s, d[a], x[a]);
        const float *m = med + f_cell(g, x) * 4u;
        const float sa = m[0], ss = m[1], gg = m[2];
        const float sg = sa + ss;
        if (!(v * st->maj < sg)) continue;
        real++;
        const float wn = w * (ss / sg);
        t[1] += (double)w - (double)wn;
        w = wn;
        if (!(w > 0.0f)) return;
        float dv[3], dd[3];
        for (int a = 0; a < 3; a++) dv[a] = st->mp.detector[a] - x[a];
        const float mm = fmaxf(fabsf(dv[0]), fmaxf(fabsf(dv[1]), fabsf(dv[2])));
        if (mm > 0.0f) {
            f_norm3(dv, dd);
        } else {
            dd[0] = 0.0f;
            dd[1] = 0.0f;
            dd[2] = 1.0f;
        }
        const float mu = d[0] * dd[0] + d[1] * dd[1] + d[2] * dd[2];
        t[5] += f_nee(st, med, x, w, f_hg_pdf(gg, mu));
        const float ct = f_hg_cos(gg, fu_half(&R));
        const float ph = 6.28318530717958647692f * fu_half(&R);
        f_rotate(d, ct, ph);
        t[6] += ct;
        t[7] += 1.0;
        if (w < st->w_rr) {
            const float u = fu_half(&R);
            if (u * st->w_rr < w) {
                t[4] += (double)st->w_rr - (double)w;
                w = st->w_rr;
            } else {
                t[4] -= (double)w;
                return;
            }
        }
        if (real >= st->mp.max_events) {
            t[3] += w;
            return;
        }
    }
}

static void tally_store(float *tally, const double *t)
{
    for (int q = 0; q < 8; q++) {
        const float hi = (float)t[q];
        tally[2 * q] = hi;
        tally[2 * q + 1] = (float)(t[q] - (double)hi);
    }
}

static void gcd_mc(tvs_state *st)
{
    const float *med = st->b[0];
    float *flux = st->b[1];
    const size_t cells = st->cells, n = st->n;
    TVS_PAR({
        float *grid = st->priv + tid_ * cells;
        memset(grid, 0, cells * sizeof(float));
        double t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (size_t i = lo; i < hi; i++) {
            f_photon(st, med, (uint32_t)i, grid, t);
        }
        memcpy(st->acc[tid_].t, t, sizeof t);
    });
    TVS_PAR({
        const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
        for (size_t c = lo; c < hi; c++) {
            float s = 0.0f;
            for (size_t k = 0u; k < TVS_THREADS; k++) s += st->priv[k * cells + c];
            flux[c] = s;
        }
    });
    double t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t k = 0u; k < TVS_THREADS; k++)
        for (int q = 0; q < 8; q++) t[q] += st->acc[k].t[q];
    tally_store(st->b[2], t);
}

// ---------------------------------------------------------------------------
// 3. k-eigenvalue power iteration: 10-thread GCD (float)
// ---------------------------------------------------------------------------

static inline const float *k_row(const float *xs, const uint32_t *mat,
                                 size_t c)
{
    return xs + (size_t)mat[c] * TVS_KEFF_ROW;
}

static uint32_t f_pick(const float *p, float tot, float xi, uint32_t dflt)
{
    const float target = xi * tot;
    float cum = 0.0f;
    uint32_t last = dflt;
    for (uint32_t h = 0u; h < TVS_KEFF_G; h++) {
        if (p[h] > 0.0f) last = h;
        cum += p[h];
        if (target < cum) return h;
    }
    return last;
}

// Flight of s along d through the vacuum-walled box, adding nu_sigma_f times
// path into *kt; 1 when the history leaks.
static int f_keff_fly(const tvs_state *st, const uint32_t *mat,
                      const float *xs, float *x, const float *d, float s,
                      uint32_t g, double *kt)
{
    const fgeo *G = &st->fg;
    fdda w;
    fdda_init(&w, G, x, d, x);
    float t = 0.0f, acc = 0.0f;
    int left = 0;
    for (;;) {
        int ax;
        const float tn = fdda_next(&w, G, s, &ax);
        if (tn > t) {
            const float *row = k_row(xs, mat, fdda_cell(&w, G));
            acc = fmaf(row[TVS_KEFF_G + g], tn - t, acc);
        }
        if (ax < 0) break;
        if (!fdda_step(&w, G, ax)) {
            left = 1;
            break;
        }
        t = fmaxf(t, tn);
    }
    *kt += acc;
    if (left) return 1;
    for (int a = 0; a < 3; a++) {
        x[a] = fminf(fmaxf(fmaf(s, d[a], x[a]), 0.0f), G->len[a]);
    }
    return 0;
}

static void f_history(const tvs_state *st, const uint32_t *mat,
                      const float *xs, uint32_t i, uint32_t gen,
                      const float *x0, float *site, uint32_t *q,
                      tvs_acc *acc)
{
    px_rng R;
    px_init(&R, st->kp.seed, i, gen, TVS_TAG_KEFF);
    float x[3] = {x0[0], x0[1], x0[2]}, d[3];
    const float *row = k_row(xs, mat, f_cell(&st->fg, x));
    float ctot = 0.0f;
    for (uint32_t h = 0u; h < TVS_KEFF_G; h++) ctot += row[2u * TVS_KEFF_G + h];
    const float u0 = fu_half(&R);
    uint32_t g =
        ctot > 0.0f ? f_pick(row + 2u * TVS_KEFF_G, ctot, u0, 0u) : 0u;
    f_iso(&R, d);
    float W = 0.0f;
    memcpy(site, x, sizeof x);
    double kt = 0.0;
    uint32_t real = 0u, ev = 0u;
    for (;;) {
        if (ev++ >= TVS_TENTATIVE_CAP) break;
        const float s = -logf(fu_open(&R)) * st->kinv[g];
        const float v = fu_half(&R);
        if (f_keff_fly(st, mat, xs, x, d, s, g, &kt)) {
            acc->leaks++;
            break;
        }
        row = k_row(xs, mat, f_cell(&st->fg, x));
        const float sg = row[g];
        if (!(v * st->kmaj[g] < sg)) continue;
        const float f = row[TVS_KEFF_G + g] / sg;
        if (f > 0.0f) {
            W += f;
            if (fu_half(&R) * W < f) memcpy(site, x, sizeof x);
        }
        const float *ss = row + 3u * TVS_KEFF_G + (size_t)g * TVS_KEFF_G;
        float sst = 0.0f;
        for (uint32_t h = 0u; h < TVS_KEFF_G; h++) sst += ss[h];
        if (!(fu_half(&R) * sg < sst)) break;
        g = f_pick(ss, sst, fu_half(&R), g);
        f_iso(&R, d);
        if (++real >= BM_TRANSPORT_MAX_EVENTS) break;
    }
    acc->kc += W;
    acc->kt += kt;
    const float qf =
        fminf(floorf(W * 1024.0f + fu_half(&R)), 2147483648.0f);
    *q = (uint32_t)qf;
}

static float f_entropy(const fgeo *g, const float *s, uint32_t n,
                       uint32_t *bins)
{
    uint32_t nb[3];
    for (int a = 0; a < 3; a++) {
        nb[a] = (uint32_t)g->n[a] < BM_TRANSPORT_ENTROPY_BINS
                    ? (uint32_t)g->n[a]
                    : BM_TRANSPORT_ENTROPY_BINS;
    }
    const uint32_t tot = nb[0] * nb[1] * nb[2];
    memset(bins, 0, tot * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t b[3];
        for (int a = 0; a < 3; a++) {
            float f = floorf(s[3u * i + a] / g->len[a] * (float)nb[a]);
            f = fminf(fmaxf(f, 0.0f), (float)(nb[a] - 1u));
            b[a] = (uint32_t)f;
        }
        bins[(b[2] * nb[1] + b[1]) * nb[0] + b[0]]++;
    }
    double h = 0.0;
    for (uint32_t q = 0u; q < tot; q++) {
        if (bins[q] == 0u) continue;
        const double pr = (double)bins[q] / (double)n;
        h -= pr * log2(pr);
    }
    return (float)h;
}

static void gcd_keff(tvs_state *st)
{
    const uint32_t *mat = (const uint32_t *)st->b[0];
    const float *xs = st->b[1];
    float *src = st->b[2], *gen_out = st->b[3];
    const uint32_t n = st->n;
    float *cur = src, *nxt = st->k_next;
    for (uint32_t gen = 0u; gen < st->n_gen; gen++) {
        const float H = f_entropy(&st->fg, cur, n, st->k_bins);
        const float *cs = cur;
        TVS_PAR({
            tvs_acc *a = &st->acc[tid_];
            a->kc = 0.0;
            a->kt = 0.0;
            a->leaks = 0u;
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            uint64_t qs = 0u;
            for (size_t i = lo; i < hi; i++) {
                f_history(st, mat, xs, (uint32_t)i, gen, cs + 3u * i,
                          st->k_sites + 3u * i, st->k_q + i, a);
                qs += st->k_q[i];
            }
            a->qsum = qs;
        });
        double kc = 0.0, kt = 0.0;
        uint32_t leaks = 0u;
        uint64_t total = 0u;
        for (size_t t = 0u; t < TVS_THREADS; t++) {
            kc += st->acc[t].kc;
            kt += st->acc[t].kt;
            leaks += st->acc[t].leaks;
            const uint64_t c = st->acc[t].qsum;
            st->acc[t].qsum = total;
            total += c;
        }
        float *row = gen_out + 4u * (size_t)gen;
        row[0] = (float)(kc / n);
        row[1] = (float)(kt / n);
        row[2] = H;
        row[3] = (float)((double)leaks / n);
        if (total == 0u) break;
        TVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            uint64_t s = st->acc[tid_].qsum;
            for (size_t i = lo; i < hi; i++) {
                st->k_pre[i] = s;
                s += st->k_q[i];
            }
        });
        uint32_t r[4];
        px_philox(0xFFFFFFFFu, 0u, gen, TVS_TAG_COMB, (uint32_t)st->kp.seed,
                  (uint32_t)(st->kp.seed >> 32), r);
        const uint64_t step = total / n, rem = total % n;
        const uint64_t off = comb_off(r[0] >> 8, step);
        float *dst = nxt;
        TVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            for (size_t i = lo; i < hi; i++) {
                const uint64_t tt = comb_at(i, step, rem, n, off);
                const uint32_t h = prefix_find(st->k_pre, n, tt);
                memcpy(dst + 3u * i, st->k_sites + 3u * (size_t)h,
                       3u * sizeof(float));
            }
        });
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (cur != src) memcpy(src, cur, (size_t)n * 12u);
}

// ---------------------------------------------------------------------------
// 4/5. Discrete ordinates: 10-thread GCD (float), directions over threads
// ---------------------------------------------------------------------------

static void f_sweep(const tvs_state *st, uint32_t m, const float *phi,
                    float *acc, float *fy, float *fz)
{
    const float *sigt = st->b[0], *sigs = st->b[1], *q = st->b[2];
    const float mu = st->dirs[4u * m], eta = st->dirs[4u * m + 1u];
    const float xi = st->dirs[4u * m + 2u], w = st->dirs[4u * m + 3u];
    const int nx = (int)st->grid.nx, ny = (int)st->grid.ny;
    const int nz = (int)st->grid.nz;
    const float cx = 2.0f * fabsf(mu) / st->grid.dx;
    const float cy = 2.0f * fabsf(eta) / st->grid.dy;
    const float cz = 2.0f * fabsf(xi) / st->grid.dz;
    const float cs = cx + cy + cz;
    memset(fz, 0, (size_t)nx * ny * sizeof(float));
    for (int kk = 0; kk < nz; kk++) {
        const int k = xi > 0.0f ? kk : nz - 1 - kk;
        memset(fy, 0, (size_t)nx * sizeof(float));
        for (int jj = 0; jj < ny; jj++) {
            const int j = eta > 0.0f ? jj : ny - 1 - jj;
            float fx = 0.0f;
            const size_t row = ((size_t)k * ny + j) * nx;
            float *pz = fz + (size_t)j * nx;
            for (int ii = 0; ii < nx; ii++) {
                const int i = mu > 0.0f ? ii : nx - 1 - ii;
                const size_t c = row + (size_t)i;
                const float src = fmaf(sigs[c], phi[c], q[c]);
                const float ps =
                    (src + cx * fx + cy * fy[i] + cz * pz[i]) / (sigt[c] + cs);
                fx = 2.0f * ps - fx;
                fy[i] = 2.0f * ps - fy[i];
                pz[i] = 2.0f * ps - pz[i];
                acc[c] = fmaf(w, ps, acc[c]);
            }
        }
    }
}

static void gcd_sn(tvs_state *st)
{
    float *phi = st->b[3];
    const size_t cells = st->cells;
    const size_t fsz = st->grid.nx + (size_t)st->grid.nx * st->grid.ny;
    for (uint32_t it = 0u; it < st->sp.n_iters; it++) {
        memcpy(st->phi_prev, phi, cells * sizeof(float));
        TVS_PAR({
            float *acc = st->priv + tid_ * cells;
            memset(acc, 0, cells * sizeof(float));
            float *fy = st->face + tid_ * fsz;
            for (uint32_t m = (uint32_t)tid_; m < st->A; m += TVS_THREADS) {
                f_sweep(st, m, st->phi_prev, acc, fy, fy + st->grid.nx);
            }
        });
        TVS_PAR({
            const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
            for (size_t c = lo; c < hi; c++) {
                float s = 0.0f;
                for (size_t k = 0u; k < TVS_THREADS; k++) s += st->priv[k * cells + c];
                phi[c] = s;
            }
        });
    }
}

// ---------------------------------------------------------------------------
// 6. Flux-limited diffusion: 10-thread GCD Jacobi-PCG (float), the same with
// vDSP vector kernels, and Accelerate sparse CG
// ---------------------------------------------------------------------------

static inline float f_lam_over_sigma(float s0, float s1, float e0, float e1,
                                     float h)
{
    const float sf = 0.5f * (s0 + s1);
    const float ef = 0.5f * (e0 + e1);
    const float de = fabsf(e1 - e0);
    const float gr = (de > 0.0f && ef > 0.0f) ? de / (h * ef) : 0.0f;
    const float r = gr / sf;
    float lam;
    if (r < 0.5f) {
        const float r2 = r * r;
        lam = 1.0f / 3.0f +
              r2 * (-1.0f / 45.0f +
                    r2 * (2.0f / 945.0f +
                          r2 * (-1.0f / 4725.0f + r2 * (2.0f / 93555.0f))));
    } else if (r > 20.0f) {
        lam = (1.0f - 1.0f / r) / r;
    } else {
        const float ct = 1.0f + 2.0f / expm1f(2.0f * r);
        lam = (ct - 1.0f / r) / r;
    }
    return lam / sf;
}

static inline void f_ijk(const tvs_state *st, size_t c, int *ijk)
{
    ijk[0] = (int)(c % st->grid.nx);
    ijk[1] = (int)((c / st->grid.nx) % st->grid.ny);
    ijk[2] = (int)(c / ((size_t)st->grid.nx * st->grid.ny));
}

// Face coefficients (kappa on each cell's +x, +y, +z face, 0 at the walls),
// the diagonal, and the right-hand side maximum per group.
static void fld_coef(tvs_state *st)
{
    const size_t cells = st->cells;
    const size_t strd_a[3] = {1u, st->grid.nx,
                              (size_t)st->grid.nx * st->grid.ny};
    const uint32_t nn_a[3] = {st->grid.nx, st->grid.ny, st->grid.nz};
    const float hh_a[3] = {st->grid.dx, st->grid.dy, st->grid.dz};
    const size_t *strd = strd_a;
    const uint32_t *nn = nn_a;
    const float *hh = hh_a;
    const float dtc = st->lp.dt * st->lp.c;
    const float *e = st->b[0], *sa = st->b[1], *sg = st->b[2], *q = st->b[3];
    TVS_PAR({
        const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            const size_t o = (size_t)g * cells;
            float mx = 0.0f;
            for (size_t c = lo; c < hi; c++) {
                int ijk[3];
                f_ijk(st, c, ijk);
                for (int a = 0; a < 3; a++) {
                    float kv = 0.0f;
                    if ((uint32_t)ijk[a] + 1u < nn[a]) {
                        const size_t u = c + strd[a];
                        kv = st->c_dt_h2[a] *
                             f_lam_over_sigma(sg[o + c], sg[o + u], e[o + c],
                                              e[o + u], hh[a]);
                    }
                    st->f_kap[3u * o + (size_t)a * cells + c] = kv;
                }
                mx = fmaxf(mx, fmaf(st->lp.dt, q[o + c], e[o + c]));
            }
            st->acc[tid_].mx[g] = mx;
        }
    });
    TVS_PAR({
        const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            const size_t o = (size_t)g * cells;
            const float *kap = st->f_kap + 3u * o;
            for (size_t c = lo; c < hi; c++) {
                int ijk[3];
                f_ijk(st, c, ijk);
                float dg = 1.0f + dtc * sa[o + c];
                for (int a = 0; a < 3; a++) {
                    dg += kap[(size_t)a * cells + c];
                    if (ijk[a] > 0) dg += kap[(size_t)a * cells + c - strd[a]];
                }
                st->f_dia[o + c] = dg;
            }
        }
    });
}

// A v for group g at cell c: diag v_c - sum_f kappa_f v_nb.
static inline float fld_av(const tvs_state *st, const float *kap,
                           const float *dia, const float *v, size_t c,
                           const int *ijk)
{
    const size_t cells = st->cells;
    const size_t strd[3] = {1u, st->grid.nx, (size_t)st->grid.nx * st->grid.ny};
    const uint32_t nn[3] = {st->grid.nx, st->grid.ny, st->grid.nz};
    float s = dia[c] * v[c];
    for (int a = 0; a < 3; a++) {
        if ((uint32_t)ijk[a] + 1u < nn[a]) {
            s = fmaf(-kap[(size_t)a * cells + c], v[c + strd[a]], s);
        }
        if (ijk[a] > 0) {
            s = fmaf(-kap[(size_t)a * cells + c - strd[a]], v[c - strd[a]], s);
        }
    }
    return s;
}

static void gcd_fld(tvs_state *st, int vdsp)
{
    const size_t cells = st->cells;
    float *e = st->b[0];
    const float *q = st->b[3];
    const double tol2 = (double)st->lp.tol * st->lp.tol;
    for (uint32_t step = 0u; step < st->lp.n_steps; step++) {
        fld_coef(st);
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            float m = 0.0f;
            for (size_t t = 0u; t < TVS_THREADS; t++) m = fmaxf(m, st->acc[t].mx[g]);
            st->f_scal[g] = m;
        }
        // r = b / s - A x0 with x0 = e / s; z = r / diag; p = z.
        TVS_PAR({
            const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                const size_t o = (size_t)g * cells;
                const float s = st->f_scal[g];
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                float *x = st->f_x + o;
                for (size_t c = lo; c < hi; c++) x[c] = e[o + c] * inv;
            }
        });
        TVS_PAR({
            const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                const size_t o = (size_t)g * cells;
                const float s = st->f_scal[g];
                const float inv = s > 0.0f ? 1.0f / s : 0.0f;
                const float *kap = st->f_kap + 3u * o, *dia = st->f_dia + o;
                float *x = st->f_x + o, *r = st->f_r + o, *z = st->f_z + o;
                float *p = st->f_p + o;
                double d0 = 0.0, d1 = 0.0;
                for (size_t c = lo; c < hi; c++) {
                    int ijk[3];
                    f_ijk(st, c, ijk);
                    const float bb = fmaf(st->lp.dt, q[o + c], e[o + c]) * inv;
                    const float rv = bb - fld_av(st, kap, dia, x, c, ijk);
                    r[c] = rv;
                    z[c] = rv / dia[c];
                    p[c] = z[c];
                    d0 += (double)rv * z[c];
                    d1 += (double)bb * bb / dia[c];
                }
                st->acc[tid_].d[g][0] = d0;
                st->acc[tid_].d[g][1] = d1;
            }
        });
        double rz[TVS_FLD_G], bn[TVS_FLD_G];
        int any = 0;
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            rz[g] = 0.0;
            bn[g] = 0.0;
            for (size_t t = 0u; t < TVS_THREADS; t++) {
                rz[g] += st->acc[t].d[g][0];
                bn[g] += st->acc[t].d[g][1];
            }
            st->f_active[g] = st->f_scal[g] > 0.0f && rz[g] > tol2 * bn[g];
            any |= st->f_active[g];
        }
        uint32_t it = 0u;
        while (any && it < st->lp.max_iters) {
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                    if (!st->f_active[g]) continue;
                    const size_t o = (size_t)g * cells;
                    const float *kap = st->f_kap + 3u * o;
                    const float *dia = st->f_dia + o, *p = st->f_p + o;
                    float *ap = st->f_ap + o;
                    for (size_t c = lo; c < hi; c++) {
                        int ijk[3];
                        f_ijk(st, c, ijk);
                        ap[c] = fld_av(st, kap, dia, p, c, ijk);
                    }
                    double d0 = 0.0;
                    if (vdsp) {
                        float dp = 0.0f;
                        vDSP_dotpr(p + lo, 1, ap + lo, 1, &dp, hi - lo);
                        d0 = dp;
                    } else {
                        for (size_t c = lo; c < hi; c++) d0 += (double)p[c] * ap[c];
                    }
                    st->acc[tid_].d[g][0] = d0;
                }
            });
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                if (!st->f_active[g]) continue;
                double pap = 0.0;
                for (size_t t = 0u; t < TVS_THREADS; t++) pap += st->acc[t].d[g][0];
                st->f_alpha[g] = pap > 0.0 ? rz[g] / pap : 0.0;
            }
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                    if (!st->f_active[g]) continue;
                    const size_t o = (size_t)g * cells;
                    const float al = (float)st->f_alpha[g];
                    float *x = st->f_x + o, *r = st->f_r + o, *z = st->f_z + o;
                    const float *p = st->f_p + o, *ap = st->f_ap + o;
                    const float *dia = st->f_dia + o;
                    double d0 = 0.0;
                    if (vdsp) {
                        const vDSP_Length cnt = hi - lo;
                        const float nal = -al;
                        vDSP_vsma(p + lo, 1, &al, x + lo, 1, x + lo, 1, cnt);
                        vDSP_vsma(ap + lo, 1, &nal, r + lo, 1, r + lo, 1, cnt);
                        vDSP_vdiv(dia + lo, 1, r + lo, 1, z + lo, 1, cnt);
                        float dp = 0.0f;
                        vDSP_dotpr(r + lo, 1, z + lo, 1, &dp, cnt);
                        d0 = dp;
                    } else {
                        for (size_t c = lo; c < hi; c++) {
                            x[c] = fmaf(al, p[c], x[c]);
                            r[c] = fmaf(-al, ap[c], r[c]);
                            z[c] = r[c] / dia[c];
                            d0 += (double)r[c] * z[c];
                        }
                    }
                    st->acc[tid_].d[g][0] = d0;
                }
            });
            any = 0;
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                if (!st->f_active[g]) continue;
                double rzn = 0.0;
                for (size_t t = 0u; t < TVS_THREADS; t++) rzn += st->acc[t].d[g][0];
                st->f_beta[g] = rz[g] > 0.0 ? rzn / rz[g] : 0.0;
                rz[g] = rzn;
                if (!(rzn > tol2 * bn[g]) || !(st->f_alpha[g] > 0.0)) {
                    st->f_active[g] = 0;
                } else {
                    any = 1;
                }
            }
            it++;
            if (!any) break;
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                    if (!st->f_active[g]) continue;
                    const size_t o = (size_t)g * cells;
                    const float be = (float)st->f_beta[g];
                    float *p = st->f_p + o;
                    const float *z = st->f_z + o;
                    if (vdsp) {
                        vDSP_vsma(p + lo, 1, &be, z + lo, 1, p + lo, 1, hi - lo);
                    } else {
                        for (size_t c = lo; c < hi; c++) p[c] = fmaf(be, p[c], z[c]);
                    }
                }
            });
        }
        TVS_PAR({
            const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                const size_t o = (size_t)g * cells;
                const float s = st->f_scal[g];
                for (size_t c = lo; c < hi; c++) {
                    e[o + c] = fmaxf(s * st->f_x[o + c], 0.0f);
                }
            }
        });
    }
}

// Lower-triangle CSC pattern of the 7-point matrix: column c holds the
// diagonal and the +x, +y, +z neighbors inside the box.
static size_t sparse_pattern(tvs_state *st, long *cs, int *ri)
{
    const size_t cells = st->cells;
    const size_t strd[3] = {1u, st->grid.nx, (size_t)st->grid.nx * st->grid.ny};
    const uint32_t nn[3] = {st->grid.nx, st->grid.ny, st->grid.nz};
    size_t k = 0u;
    for (size_t c = 0u; c < cells; c++) {
        int ijk[3];
        f_ijk(st, c, ijk);
        if (cs != NULL) cs[c] = (long)k;
        if (ri != NULL) ri[k] = (int)c;
        k++;
        for (int a = 0; a < 3; a++) {
            if ((uint32_t)ijk[a] + 1u < nn[a]) {
                if (ri != NULL) ri[k] = (int)(c + strd[a]);
                k++;
            }
        }
    }
    if (cs != NULL) cs[cells] = (long)k;
    return k;
}

static bm_status sparse_fld(tvs_state *st)
{
    const size_t cells = st->cells;
    const uint32_t nn_a[3] = {st->grid.nx, st->grid.ny, st->grid.nz};
    const uint32_t *nn = nn_a;
    float *e = st->b[0];
    const float *q = st->b[3];
    for (uint32_t step = 0u; step < st->lp.n_steps; step++) {
        fld_coef(st);
        const size_t nnz = st->sp_nnz;
        TVS_PAR({
            const size_t lo = part_lo(cells, tid_), hi = part_lo(cells, tid_ + 1u);
            for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
                const size_t o = (size_t)g * cells;
                const float *kap = st->f_kap + 3u * o;
                float *val = st->sp_val + (size_t)g * nnz;
                for (size_t c = lo; c < hi; c++) {
                    int ijk[3];
                    f_ijk(st, c, ijk);
                    size_t k = (size_t)st->sp_cs[c];
                    val[k++] = st->f_dia[o + c];
                    for (int a = 0; a < 3; a++) {
                        if ((uint32_t)ijk[a] + 1u < nn[a]) {
                            val[k++] = -kap[(size_t)a * cells + c];
                        }
                    }
                    st->sp_b[o + c] = fmaf(st->lp.dt, q[o + c], e[o + c]);
                }
            }
        });
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            const size_t o = (size_t)g * cells;
            SparseMatrix_Float A;
            memset(&A, 0, sizeof A);
            A.structure.rowCount = (int)cells;
            A.structure.columnCount = (int)cells;
            A.structure.columnStarts = st->sp_cs;
            A.structure.rowIndices = st->sp_ri;
            A.structure.attributes.kind = SparseSymmetric;
            A.structure.attributes.triangle = SparseLowerTriangle;
            A.structure.blockSize = 1;
            A.data = st->sp_val + (size_t)g * nnz;
            DenseVector_Float bv = {(int)cells, st->sp_b + o};
            DenseVector_Float xv = {(int)cells, e + o};
            SparseCGOptions opt;
            memset(&opt, 0, sizeof opt);
            opt.maxIterations = (int)st->lp.max_iters;
            opt.rtol = st->lp.tol;
            opt.atol = 0.0;
            const SparseIterativeStatus_t ss = SparseSolve(
                SparseConjugateGradient(opt), A, bv, xv,
                SparsePreconditionerDiagonal);
            if (ss != SparseIterativeConverged &&
                ss != SparseIterativeMaxIterations) {
                return BM_ERR_UNSUPPORTED;
            }
        }
        TVS_PAR({
            const size_t lo = part_lo(TVS_FLD_G * cells, tid_);
            const size_t hi = part_lo(TVS_FLD_G * cells, tid_ + 1u);
            for (size_t c = lo; c < hi; c++) e[c] = fmaxf(e[c], 0.0f);
        });
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph diffusion step
// ---------------------------------------------------------------------------

static void bundle_compile(tvs_bundle *b, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *types,
                           NSArray<MPSGraphTensor *> *targets)
{
    b->g = g;
    b->feeds = feeds;
    b->targets = targets;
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
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fd[feeds[i]] = types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_tvs_dev];
    b->ex_l1 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd1];
    b->ex_l0 = [g compileWithDevice:mdev
                              feeds:fd
                      targetTensors:targets
                   targetOperations:nil
              compilationDescriptor:cd0];
}

static NSArray<MPSGraphTensorData *> *map_order(
    NSArray<MPSGraphTensor *> *want, NSArray<MPSGraphTensor *> *src,
    NSArray<MPSGraphTensorData *> *vals)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want.count];
    for (MPSGraphTensor *w in want) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src.count; i++) {
            if (src[i] == w) {
                found = vals[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void bundle_args(const tvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, tvs_args *a)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feeds.count];
    for (NSUInteger i = 0u; i < b->feeds.count; i++) fd[b->feeds[i]] = in[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->targets.count];
    for (NSUInteger i = 0u; i < b->targets.count; i++) {
        rd[b->targets[i]] = out[i];
    }
    a->feeds = fd;
    a->results = rd;
    a->l1_in = b->ex_l1 ? map_order(b->ex_l1.feedTensors, b->feeds, in) : nil;
    a->l1_out =
        b->ex_l1 ? map_order(b->ex_l1.targetTensors, b->targets, out) : nil;
    a->l0_in = b->ex_l0 ? map_order(b->ex_l0.feedTensors, b->feeds, in) : nil;
    a->l0_out =
        b->ex_l0 ? map_order(b->ex_l0.targetTensors, b->targets, out) : nil;
}

static bm_status bundle_encode(MPSCommandBuffer *mcb, const tvs_bundle *b,
                               const tvs_args *a, tvs_cand c)
{
    switch (c) {
    case TC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    case TC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    case TC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case TC_MPSG_EX_L0:
        if (b->ex_l0 == nil || a->l0_in == nil || a->l0_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l0 encodeToCommandBuffer:mcb
                            inputsArray:a->l0_in
                           resultsArray:a->l0_out
                    executionDescriptor:nil];
        return BM_OK;
    default: return BM_ERR_ARG;
    }
}

#define F32 MPSDataTypeFloat32

typedef MPSGraphTensor *mt;

static MPSGraphTensorData *td(id<MTLBuffer> b, MPSShape *shape)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                   shape:shape
                                                dataType:F32];
}

static mt ph(MPSGraph *g, NSMutableArray *feeds, NSMutableArray *types,
             MPSShape *shape)
{
    mt t = [g placeholderWithShape:shape dataType:F32 name:nil];
    [feeds addObject:t];
    [types addObject:[[MPSGraphShapedType alloc] initWithShape:shape
                                                      dataType:F32]];
    return t;
}

// Graph-building shorthands; each expects a local MPSGraph *g.
#define K(v) [g constantWithScalar:(double)(v) dataType:F32]
#define AD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SB(a, b)                                                               \
    [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define ML(a, b)                                                               \
    [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define DV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MXT(a, b) [g maximumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GT(a, b)                                                               \
    [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define AND(a, b)                                                              \
    [g logicalANDWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SEL(c, a, b)                                                           \
    [g selectWithPredicateTensor:(c)                                           \
             truePredicateTensor:(a)                                           \
            falsePredicateTensor:(b)                                           \
                            name:nil]
#define ABSV(a) [g absoluteWithTensor:(a) name:nil]
#define SQRTV(a) [g squareRootWithTensor:(a) name:nil]

// Tensors are [G, nz, ny, nx]; axis a of the grid is tensor dimension 3 - a.
static mt g_slice(MPSGraph *g, mt t, int dim, NSInteger start, NSInteger len)
{
    return [g sliceTensor:t dimension:dim start:start length:len name:nil];
}

static mt g_cat(MPSGraph *g, mt a, mt b, int dim)
{
    return [g concatTensor:a withTensor:b dimension:dim name:nil];
}

// v shifted so element i holds v[i + 1] (dir > 0) or v[i - 1], the missing
// end filled with zeros; n > 1.
static mt g_shift(MPSGraph *g, mt v, int dim, int n, int dir)
{
    mt z = [g multiplicationWithPrimaryTensor:g_slice(g, v, dim, 0, 1)
                              secondaryTensor:K(0.0)
                                         name:nil];
    if (dir > 0) return g_cat(g, g_slice(g, v, dim, 1, n - 1), z, dim);
    return g_cat(g, z, g_slice(g, v, dim, 0, n - 1), dim);
}

static mt g_sum3(MPSGraph *g, mt v)
{
    return [g reductionSumWithTensor:v axes:@[ @1, @2, @3 ] name:nil];
}

typedef struct fld_ops {
    MPSGraph *g;
    mt dia;
    mt kap[3], kdn[3];
    int nn[3];
} fld_ops;

// A v: diag v minus kappa times each neighbor.
static mt fld_apply(const fld_ops *o, mt v)
{
    MPSGraph *g = o->g;
    mt s = ML(o->dia, v);
    for (int a = 0; a < 3; a++) {
        if (o->nn[a] < 2) continue;
        const int dim = 3 - a;
        s = SB(s, ML(o->kap[a], g_shift(g, v, dim, o->nn[a], 1)));
        s = SB(s, ML(o->kdn[a], g_shift(g, v, dim, o->nn[a], -1)));
    }
    return s;
}

// One backward-Euler step: face coefficients from E, then Jacobi-PCG in a
// while loop until every group meets the residual test or max_iters.
// Feeds E, sigma_a, sigma_t, q [G, nz, ny, nx]. Target E'.
static void build_fld(tvs_bundle *bu, const tvs_state *st)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    fld_ops ops;
    ops.g = g;
    ops.nn[0] = (int)st->grid.nx;
    ops.nn[1] = (int)st->grid.ny;
    ops.nn[2] = (int)st->grid.nz;
    const int *nn = ops.nn;
    const double hh[3] = {st->grid.dx, st->grid.dy, st->grid.dz};
    MPSShape *shp = @[ @(TVS_FLD_G), @(nn[2]), @(nn[1]), @(nn[0]) ];
    mt E = ph(g, fe, ty, shp);
    mt SA = ph(g, fe, ty, shp);
    mt ST = ph(g, fe, ty, shp);
    mt Q = ph(g, fe, ty, shp);
    const double dtc = (double)st->lp.dt * st->lp.c;
    for (int a = 0; a < 3; a++) {
        const int dim = 3 - a;
        if (nn[a] < 2) {
            ops.kap[a] = ML(E, K(0.0));
            ops.kdn[a] = ops.kap[a];
            continue;
        }
        mt su = g_shift(g, ST, dim, nn[a], 1);
        mt eu = g_shift(g, E, dim, nn[a], 1);
        mt sf = ML(AD(ST, su), K(0.5));
        mt ef = ML(AD(E, eu), K(0.5));
        mt de = ABSV(SB(eu, E));
        mt pos = AND(GT(de, K(0.0)), GT(ef, K(0.0)));
        mt gr = SEL(pos, DV(de, ML(ef, K(hh[a]))), K(0.0));
        mt r = DV(gr, sf);
        mt r2 = ML(r, r);
        mt ser = AD(K(1.0 / 3.0),
                    ML(r2, AD(K(-1.0 / 45.0),
                              ML(r2, AD(K(2.0 / 945.0),
                                        ML(r2, AD(K(-1.0 / 4725.0),
                                                  ML(r2, K(2.0 / 93555.0)))))))));
        mt rs = MXT(r, K(0.5));
        mt ex = [g exponentWithTensor:ML(rs, K(2.0)) name:nil];
        mt ct = AD(K(1.0), DV(K(2.0), SB(ex, K(1.0))));
        mt mid = DV(SB(ct, DV(K(1.0), rs)), rs);
        mt big = DV(SB(K(1.0), DV(K(1.0), rs)), rs);
        mt lam = SEL(LT(r, K(0.5)), ser, SEL(GT(r, K(20.0)), big, mid));
        mt kv = ML(DV(lam, sf), K(dtc / (hh[a] * hh[a])));
        // Zero on the last face of the axis (the wall).
        ops.kap[a] = g_cat(g, g_slice(g, kv, dim, 0, nn[a] - 1),
                           ML(g_slice(g, kv, dim, nn[a] - 1, 1), K(0.0)), dim);
        ops.kdn[a] = g_shift(g, ops.kap[a], dim, nn[a], -1);
    }
    mt dia = AD(K(1.0), ML(SA, K(dtc)));
    for (int a = 0; a < 3; a++) {
        dia = AD(dia, ops.kap[a]);
        if (nn[a] > 1) dia = AD(dia, ops.kdn[a]);
    }
    ops.dia = dia;
    mt b = AD(E, ML(Q, K(st->lp.dt)));
    mt r0 = SB(b, fld_apply(&ops, E));
    mt z0 = DV(r0, dia);
    mt rz0 = g_sum3(g, ML(r0, z0));
    mt bn = g_sum3(g, DV(ML(b, b), dia));
    const double tol2 = (double)st->lp.tol * st->lp.tol;
    mt lim = ML(bn, K(tol2));
    NSArray<mt> *init = @[ E, r0, z0, rz0, K(0.0) ];
    const double max_it = (double)st->lp.max_iters;
    NSArray<mt> *res = [g
        whileWithInitialInputs:init
        before:^mt(NSArray<mt> *in, NSMutableArray<mt> *out) {
            mt act = [g castTensor:GT(in[3], lim) toType:F32 name:nil];
            mt anyv = [g reductionMaximumWithTensor:act
                                               axes:@[ @0, @1, @2, @3 ]
                                               name:nil];
            mt go = AND(GT(anyv, K(0.0)), LT(in[4], K(max_it)));
            [out addObjectsFromArray:in];
            return [g reshapeTensor:go withShape:@[] name:nil];
        }
        after:^NSArray<mt> *(NSArray<mt> *in) {
            mt x = in[0], rr = in[1], p = in[2], rz = in[3], it = in[4];
            mt act = GT(rz, lim);
            mt ap = fld_apply(&ops, p);
            mt pap = g_sum3(g, ML(p, ap));
            mt al = SEL(AND(act, GT(pap, K(0.0))), DV(rz, pap), K(0.0));
            mt xn = AD(x, ML(al, p));
            mt rn = SB(rr, ML(al, ap));
            mt zn = DV(rn, dia);
            mt rzn = g_sum3(g, ML(rn, zn));
            mt be = SEL(GT(rz, K(0.0)), DV(rzn, rz), K(0.0));
            mt pn = AD(zn, ML(be, p));
            mt live = AND(act, GT(al, K(0.0)));
            return @[
                SEL(act, xn, x), SEL(act, rn, rr), SEL(act, pn, p),
                SEL(live, rzn, K(0.0)), AD(it, K(1.0))
            ];
        }
                          name:nil];
    bundle_compile(bu, g, fe, ty, @[ MXT(res[0], K(0.0)) ]);
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

static const char *tvs_cand_name(tvs_cand c)
{
    switch (c) {
    case TC_GCD: return "10c.gcd";
    case TC_VFORCE: return "10c.gcd+vforce";
    case TC_VDSP: return "10c.gcd+vdsp";
    case TC_SPARSE: return "acc.sparse.cg+10c.gcd";
    case TC_MPSG_L1: return "mpsg.l1.ev";
    case TC_MPSG_L0: return "mpsg.l0.ev";
    case TC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case TC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static void tvs_release(void *p)
{
    tvs_state *st = (tvs_state *)p;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_transport_free(st->eng);
        for (uint32_t i = 0u; i < TVS_IO; i++) {
            free(st->b[i]);
            free(st->init[i]);
            free(st->chk[i]);
            st->o[i] = nil;
        }
        for (int i = 0; i < 3; i++) st->m_in[i] = nil;
        st->m_e[0] = nil;
        st->m_e[1] = nil;
        free(st->priv);
        free(st->vf);
        free(st->k_sites);
        free(st->k_next);
        free(st->k_q);
        free(st->k_pre);
        free(st->dirs);
        free(st->phi_prev);
        free(st->face);
        free(st->f_kap);
        free(st->f_dia);
        free(st->f_x);
        free(st->f_r);
        free(st->f_z);
        free(st->f_p);
        free(st->f_ap);
        free(st->sp_cs);
        free(st->sp_ri);
        free(st->sp_val);
        free(st->sp_b);
        st->bun = (tvs_bundle){0};
        st->args[0] = (tvs_args){0};
        st->args[1] = (tvs_args){0};
        free(st);
    }
}

#define BR(x) ((__bridge void *)(x))

static void tvs_reset(tvs_state *st, int ours, tvs_cand c);

// Every diffusion call steps the same initial field. Carried from call to
// call, the field settles within about 15 calls; after that a step needs
// no PCG iteration and both sides would time only the setup around it.
static bm_status run_ours(tvs_state *st, bm_transport_info *info)
{
    id<MTLBuffer> __strong *o = st->o;
    if (st->kind == TK_FLD) tvs_reset(st, 1, TC_GCD);
    switch (st->kind) {
    case TK_RAY:
        return bm_gpu_transport_ray_tau_f32(st->eng, st->n, BR(o[0]),
                                            BR(o[1]), BR(o[2]), &st->rp, info);
    case TK_MC:
        return bm_gpu_transport_mc_radiative_f32(st->eng, st->n, BR(o[0]),
                                                 BR(o[1]), BR(o[2]), &st->mp,
                                                 info);
    case TK_KEFF:
        return bm_gpu_transport_mc_keff_f32(st->eng, st->n, BR(o[0]),
                                            BR(o[1]), BR(o[2]), BR(o[3]),
                                            &st->kp, info);
    case TK_SN_GPU:
    case TK_SN_HET:
        return bm_gpu_transport_sn_sweep_f32(st->eng, BR(o[0]), BR(o[1]),
                                             BR(o[2]), BR(o[3]), NULL,
                                             &st->sp, info);
    case TK_FLD:
        return bm_gpu_transport_fld_step_f32(st->eng, BR(o[0]), BR(o[1]),
                                             BR(o[2]), BR(o[3]), NULL,
                                             &st->lp, info);
    }
    return BM_ERR_ARG;
}

static bm_status run_base(tvs_state *st, tvs_cand c)
{
    if (st->kind == TK_FLD) tvs_reset(st, 0, c);
    if (is_mpsg(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_tvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            for (uint32_t s = 0u; s < st->lp.n_steps; s++) {
                const uint32_t par = (st->par + s) & 1u;
                const bm_status es =
                    bundle_encode(mcb, &st->bun, &st->args[par], c);
                if (es != BM_OK) return es;
            }
            const bm_status ws = wait_mps_cb(mcb);
            st->par ^= st->lp.n_steps & 1u;
            return ws;
        }
    }
    switch (st->kind) {
    case TK_RAY: gcd_ray(st, c == TC_VFORCE); break;
    case TK_MC: gcd_mc(st); break;
    case TK_KEFF: gcd_keff(st); break;
    case TK_SN_GPU:
    case TK_SN_HET: gcd_sn(st); break;
    case TK_FLD:
        if (c == TC_SPARSE) return sparse_fld(st);
        gcd_fld(st, c == TC_VDSP);
        break;
    }
    return BM_OK;
}

static bm_status tvs_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns)
{
    tvs_state *st = (tvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            side == VS_OURS ? run_ours(st, NULL) : run_base(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// References and checks
// ---------------------------------------------------------------------------

typedef struct tvs_ref {
    double *v[2];        // ray tau, T; photon flux; S_N phi; diffusion E
    double t[8];         // photon tallies
    double *rows;        // k-eigenvalue rows [n_gen, 4]
    double *sig_k;       // per-generation standard error of k
    uint64_t segs, events, reals;
} tvs_ref;

static void ref_free(tvs_ref *r)
{
    free(r->v[0]);
    free(r->v[1]);
    free(r->rows);
    free(r->sig_k);
}

// Ray: tau by exact plane-crossing walk, T = exp(-tau).
static void ref_ray(const tvs_state *st, tvs_ref *ref, const double *sig)
{
    dgeo g;
    dgeo_init(&g, &st->grid);
    const float *rays = st->b[0];
    const size_t n = st->n;
    uint64_t segs[TVS_THREADS] = {0};
    double ev[TVS_THREADS] = {0};
    uint64_t *segs_p = segs;
    double *ev_p = ev;
    double *tau = ref->v[0], *tr = ref->v[1];
    const double maj = st->maj;
    TVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        uint64_t sg = 0u;
        double e = 0.0;
        for (size_t i = lo; i < hi; i++) {
            const float *r = rays + 8u * i;
            double d[3] = {r[4], r[5], r[6]};
            const double m = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (int a = 0; a < 3; a++) d[a] /= m;
            const double o[3] = {r[0], r[1], r[2]};
            tau[i] = d_walk(&g, o, d, r[3], r[7], sig, NULL, 0.0, &sg);
            tr[i] = exp(-tau[i]);
            double t0 = r[3], t1 = r[7];
            if (d_clip(g.len, o, d, &t0, &t1)) e += maj * (t1 - t0);
        }
        segs_p[tid_] = sg;
        ev_p[tid_] = e;
    });
    for (size_t t = 0u; t < TVS_THREADS; t++) {
        ref->segs += segs[t];
        ref->events += (uint64_t)ev[t];
    }
}

// Photons: a double replay of the same Philox draws through the same
// medium. Collision decisions compare the float products the engines form.
typedef struct d_mc {
    dgeo g;
    const float *med;
    const double *sa, *ss, *gg, *sg;
    const float *sgf;
    double maj, w0, wrr;
    float majf;
    double src[3], det[3];
    uint32_t max_events;
    uint64_t seed;
} d_mc;

static double d_nee(const d_mc *m, const double *x, double w, double pv,
                    uint64_t *segs)
{
    double v[3], r = 0.0;
    for (int a = 0; a < 3; a++) {
        v[a] = m->det[a] - x[a];
        r += v[a] * v[a];
    }
    r = sqrt(r);
    if (!(r > 0.0)) return w * pv * 4.0 / (m->g.hmin * m->g.hmin);
    const double d[3] = {v[0] / r, v[1] / r, v[2] / r};
    const double tau = d_walk(&m->g, x, d, 0.0, r, m->sg, NULL, 0.0, segs);
    const double re = fmax(r, 0.5 * m->g.hmin);
    return w * pv * exp(-tau) / (re * re);
}

static double d_hg_cos(double g, double xi)
{
    if (fabs(g) < 1.0e-3) return 1.0 - 2.0 * xi;
    const double s = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi);
    const double c = (1.0 + g * g - s * s) / (2.0 * g);
    return fmin(1.0, fmax(-1.0, c));
}

static double d_hg_pdf(double g, double mu)
{
    const double den = 1.0 + g * g - 2.0 * g * mu;
    return (1.0 - g * g) / (4.0 * TVS_PI * den * sqrt(den));
}

static void d_rotate(double *d, double ct, double ph)
{
    const double st = sqrt(fmax(0.0, 1.0 - ct * ct));
    const double cp = cos(ph), sp = sin(ph);
    double n[3];
    if (fabs(d[2]) > 0.99999) {
        n[0] = st * cp;
        n[1] = st * sp;
        n[2] = d[2] > 0.0 ? ct : -ct;
    } else {
        const double t = sqrt(1.0 - d[2] * d[2]);
        n[0] = st * (d[0] * d[2] * cp - d[1] * sp) / t + d[0] * ct;
        n[1] = st * (d[1] * d[2] * cp + d[0] * sp) / t + d[1] * ct;
        n[2] = -st * cp * t + d[2] * ct;
    }
    const double m = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    for (int a = 0; a < 3; a++) d[a] = n[a] / m;
}

static void d_iso(px_rng *R, double *d)
{
    const double mu = 1.0 - 2.0 * du_half(R);
    const double ph = 2.0 * TVS_PI * du_half(R);
    const double s = sqrt(fmax(0.0, 1.0 - mu * mu));
    d[0] = s * cos(ph);
    d[1] = s * sin(ph);
    d[2] = mu;
}

static void d_photon(const d_mc *m, uint32_t i, double *flux, double *t,
                     uint64_t *cnt)
{
    px_rng R;
    px_init(&R, m->seed, i, 0u, TVS_TAG_PHOTON);
    double x[3] = {m->src[0], m->src[1], m->src[2]}, d[3];
    d_iso(&R, d);
    double w = m->w0;
    t[0] += w;
    t[5] += d_nee(m, x, w, 1.0 / (4.0 * TVS_PI), &cnt[0]);
    uint32_t real = 0u;
    for (;;) {
        const double s = -log(du_open(&R)) / m->maj;
        const double v = du_half(&R);
        cnt[1]++;
        const double ex = d_exit(&m->g, x, d);
        if (s >= ex) {
            d_walk(&m->g, x, d, 0.0, ex, NULL, flux, w / m->g.vol, &cnt[0]);
            t[2] += w;
            return;
        }
        d_walk(&m->g, x, d, 0.0, s, NULL, flux, w / m->g.vol, &cnt[0]);
        for (int a = 0; a < 3; a++) x[a] += s * d[a];
        const size_t c = d_cell(&m->g, x);
        if (!((float)v * m->majf < m->sgf[c])) continue;
        real++;
        cnt[2]++;
        const double wn = w * (m->ss[c] / m->sg[c]);
        t[1] += w - wn;
        w = wn;
        if (!(w > 0.0)) return;
        double v3[3], r = 0.0;
        for (int a = 0; a < 3; a++) {
            v3[a] = m->det[a] - x[a];
            r += v3[a] * v3[a];
        }
        r = sqrt(r);
        const double mu =
            r > 0.0 ? (d[0] * v3[0] + d[1] * v3[1] + d[2] * v3[2]) / r : d[2];
        t[5] += d_nee(m, x, w, d_hg_pdf(m->gg[c], mu), &cnt[0]);
        const double ct = d_hg_cos(m->gg[c], du_half(&R));
        const double ph = 2.0 * TVS_PI * du_half(&R);
        d_rotate(d, ct, ph);
        t[6] += ct;
        t[7] += 1.0;
        if (w < m->wrr) {
            if (du_half(&R) * m->wrr < w) {
                t[4] += m->wrr - w;
                w = m->wrr;
            } else {
                t[4] -= w;
                return;
            }
        }
        if (real >= m->max_events) {
            t[3] += w;
            return;
        }
    }
}

static bm_status ref_mc(const tvs_state *st, tvs_ref *ref)
{
    const size_t cells = st->cells, n = st->n;
    const float *med = st->b[0];
    double *dd = (double *)malloc(4u * cells * sizeof(double) + 8u);
    float *sgf = (float *)malloc(cells * sizeof(float) + 4u);
    double *grids = (double *)calloc(TVS_THREADS * cells, sizeof(double));
    if (dd == NULL || sgf == NULL || grids == NULL) {
        free(dd);
        free(sgf);
        free(grids);
        return BM_ERR_MEMORY;
    }
    for (size_t c = 0u; c < cells; c++) {
        dd[c] = med[4u * c];
        dd[cells + c] = med[4u * c + 1u];
        dd[2u * cells + c] = med[4u * c + 2u];
        dd[3u * cells + c] = dd[c] + dd[cells + c];
        sgf[c] = med[4u * c] + med[4u * c + 1u];
    }
    d_mc m;
    memset(&m, 0, sizeof m);
    dgeo_init(&m.g, &st->grid);
    m.med = med;
    m.sa = dd;
    m.ss = dd + cells;
    m.gg = dd + 2u * cells;
    m.sg = dd + 3u * cells;
    m.sgf = sgf;
    m.majf = st->maj;
    m.maj = st->maj;
    m.w0 = (double)st->mp.power / (double)n;
    m.wrr = (double)st->mp.rr_weight * m.w0;
    for (int a = 0; a < 3; a++) {
        m.src[a] = st->mp.source[a];
        m.det[a] = st->mp.detector[a];
    }
    m.max_events = st->mp.max_events;
    m.seed = st->mp.seed;
    double tt[TVS_THREADS][8];
    uint64_t cnt[TVS_THREADS][3];
    memset(tt, 0, sizeof tt);
    memset(cnt, 0, sizeof cnt);
    double(*tt_p)[8] = tt;
    uint64_t(*cnt_p)[3] = cnt;
    const d_mc *mp = &m;
    TVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        double *gr = grids + tid_ * cells;
        for (size_t i = lo; i < hi; i++) {
            d_photon(mp, (uint32_t)i, gr, tt_p[tid_], cnt_p[tid_]);
        }
    });
    double *flux = ref->v[0];
    for (size_t c = 0u; c < cells; c++) {
        double s = 0.0;
        for (size_t k = 0u; k < TVS_THREADS; k++) s += grids[k * cells + c];
        flux[c] = s;
    }
    for (size_t k = 0u; k < TVS_THREADS; k++) {
        for (int q = 0; q < 8; q++) ref->t[q] += tt[k][q];
        ref->segs += cnt[k][0];
        ref->events += cnt[k][1];
        ref->reals += cnt[k][2];
    }
    free(dd);
    free(sgf);
    free(grids);
    return BM_OK;
}

// k-eigenvalue: a double replay of every generation with the same draws.
// Group and reaction choices compare the float sums the engines form.
typedef struct d_keff {
    dgeo g;
    const uint32_t *mat;
    const float *xs;
    double *nusf; // [G, cells]
    double maj[TVS_KEFF_G];
    float majf[TVS_KEFF_G];
    uint64_t seed;
} d_keff;

static void d_history(const d_keff *k, uint32_t i, uint32_t gen,
                      const double *x0, double *site, double *W_out,
                      uint32_t *q, double *kt_out, int *leak, uint64_t *cnt)
{
    px_rng R;
    px_init(&R, k->seed, i, gen, TVS_TAG_KEFF);
    double x[3] = {x0[0], x0[1], x0[2]}, d[3];
    const float *row = k->xs + (size_t)k->mat[d_cell(&k->g, x)] * TVS_KEFF_ROW;
    float ctot = 0.0f;
    for (uint32_t h = 0u; h < TVS_KEFF_G; h++) ctot += row[2u * TVS_KEFF_G + h];
    const float u0 = (float)du_half(&R);
    uint32_t g =
        ctot > 0.0f ? f_pick(row + 2u * TVS_KEFF_G, ctot, u0, 0u) : 0u;
    d_iso(&R, d);
    double W = 0.0, kt = 0.0;
    memcpy(site, x, sizeof x);
    uint32_t real = 0u, ev = 0u;
    *leak = 0;
    for (;;) {
        if (ev++ >= TVS_TENTATIVE_CAP) break;
        const double s = -log(du_open(&R)) / k->maj[g];
        const double v = du_half(&R);
        cnt[1]++;
        const double ex = d_exit(&k->g, x, d);
        kt += d_walk(&k->g, x, d, 0.0, fmin(s, ex),
                     k->nusf + (size_t)g * k->g.cells, NULL, 0.0, &cnt[0]);
        if (s >= ex) {
            *leak = 1;
            break;
        }
        for (int a = 0; a < 3; a++) x[a] += s * d[a];
        row = k->xs + (size_t)k->mat[d_cell(&k->g, x)] * TVS_KEFF_ROW;
        const float sgf = row[g];
        if (!((float)v * k->majf[g] < sgf)) continue;
        cnt[2]++;
        const double f = (double)row[TVS_KEFF_G + g] / (double)sgf;
        if (f > 0.0) {
            W += f;
            if (du_half(&R) * W < f) memcpy(site, x, sizeof x);
        }
        const float *ss = row + 3u * TVS_KEFF_G + (size_t)g * TVS_KEFF_G;
        float sst = 0.0f;
        for (uint32_t h = 0u; h < TVS_KEFF_G; h++) sst += ss[h];
        if (!((float)du_half(&R) * sgf < sst)) break;
        g = f_pick(ss, sst, (float)du_half(&R), g);
        d_iso(&R, d);
        if (++real >= BM_TRANSPORT_MAX_EVENTS) break;
    }
    *W_out = W;
    *kt_out = kt;
    const double qf = fmin(floor(W * 1024.0 + du_half(&R)), 2147483648.0);
    *q = (uint32_t)qf;
}

static double d_entropy(const dgeo *g, const double *s, uint32_t n,
                        uint32_t *bins)
{
    uint32_t nb[3];
    for (int a = 0; a < 3; a++) {
        nb[a] = (uint32_t)g->n[a] < BM_TRANSPORT_ENTROPY_BINS
                    ? (uint32_t)g->n[a]
                    : BM_TRANSPORT_ENTROPY_BINS;
    }
    const uint32_t tot = nb[0] * nb[1] * nb[2];
    memset(bins, 0, tot * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t b[3];
        for (int a = 0; a < 3; a++) {
            double f = floor(s[3u * i + a] / g->len[a] * (double)nb[a]);
            f = fmin(fmax(f, 0.0), (double)(nb[a] - 1u));
            b[a] = (uint32_t)f;
        }
        bins[(b[2] * nb[1] + b[1]) * nb[0] + b[0]]++;
    }
    double h = 0.0;
    for (uint32_t q = 0u; q < tot; q++) {
        if (bins[q] == 0u) continue;
        const double pr = (double)bins[q] / (double)n;
        h -= pr * log2(pr);
    }
    return h;
}

static bm_status ref_keff(const tvs_state *st, tvs_ref *ref, const float *src0)
{
    const uint32_t n = st->n, G = TVS_KEFF_G;
    const size_t cells = st->cells;
    d_keff k;
    memset(&k, 0, sizeof k);
    dgeo_init(&k.g, &st->grid);
    k.mat = (const uint32_t *)st->b[0];
    k.xs = st->b[1];
    k.seed = st->kp.seed;
    for (uint32_t g = 0u; g < G; g++) {
        k.maj[g] = st->kmaj[g];
        k.majf[g] = st->kmaj[g];
    }
    k.nusf = (double *)malloc((size_t)G * cells * sizeof(double) + 8u);
    double *cur = (double *)malloc((size_t)n * 3u * sizeof(double) + 8u);
    double *nxt = (double *)malloc((size_t)n * 3u * sizeof(double) + 8u);
    double *sites = (double *)malloc((size_t)n * 3u * sizeof(double) + 8u);
    double *W = (double *)malloc((size_t)n * sizeof(double) + 8u);
    double *kt = (double *)malloc((size_t)n * sizeof(double) + 8u);
    uint32_t *q = (uint32_t *)malloc((size_t)n * sizeof(uint32_t) + 8u);
    uint64_t *pre = (uint64_t *)malloc((size_t)n * sizeof(uint64_t) + 8u);
    int *lk = (int *)malloc((size_t)n * sizeof(int) + 8u);
    uint32_t bins[512];
    bm_status rc = BM_OK;
    if (k.nusf == NULL || cur == NULL || nxt == NULL || sites == NULL ||
        W == NULL || kt == NULL || q == NULL || pre == NULL || lk == NULL) {
        rc = BM_ERR_MEMORY;
        goto done;
    }
    for (uint32_t g = 0u; g < G; g++) {
        for (size_t c = 0u; c < cells; c++) {
            k.nusf[(size_t)g * cells + c] =
                k.xs[(size_t)k.mat[c] * TVS_KEFF_ROW + G + g];
        }
    }
    for (size_t i = 0u; i < 3u * (size_t)n; i++) cur[i] = src0[i];
    for (uint32_t gen = 0u; gen < st->n_gen; gen++) {
        const double H = d_entropy(&k.g, cur, n, bins);
        uint64_t cnt[TVS_THREADS][3];
        memset(cnt, 0, sizeof cnt);
        uint64_t(*cnt_p)[3] = cnt;
        const d_keff *kp = &k;
        const double *cs = cur;
        TVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            for (size_t i = lo; i < hi; i++) {
                d_history(kp, (uint32_t)i, gen, cs + 3u * i, sites + 3u * i,
                          W + i, q + i, kt + i, lk + i, cnt_p[tid_]);
            }
        });
        double kc = 0.0, kk = 0.0, w2 = 0.0, lks = 0.0;
        uint64_t total = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            kc += W[i];
            w2 += W[i] * W[i];
            kk += kt[i];
            lks += lk[i];
            pre[i] = total;
            total += q[i];
        }
        for (size_t t = 0u; t < TVS_THREADS; t++) {
            ref->segs += cnt[t][0];
            ref->events += cnt[t][1];
            ref->reals += cnt[t][2];
        }
        double *row = ref->rows + 4u * (size_t)gen;
        row[0] = kc / n;
        row[1] = kk / n;
        row[2] = H;
        row[3] = lks / n;
        const double var = w2 / n - row[0] * row[0];
        ref->sig_k[gen] = sqrt(fmax(var, 0.0) / n);
        if (total == 0u) {
            rc = BM_ERR_RANGE;
            goto done;
        }
        uint32_t r[4];
        px_philox(0xFFFFFFFFu, 0u, gen, TVS_TAG_COMB, (uint32_t)k.seed,
                  (uint32_t)(k.seed >> 32), r);
        const uint64_t step = total / n, rem = total % n;
        const uint64_t off = comb_off(r[0] >> 8, step);
        for (uint32_t i = 0u; i < n; i++) {
            const uint64_t tt = comb_at(i, step, rem, n, off);
            const uint32_t h = prefix_find(pre, n, tt);
            memcpy(nxt + 3u * (size_t)i, sites + 3u * (size_t)h,
                   3u * sizeof(double));
        }
        double *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
done:
    free(k.nusf);
    free(cur);
    free(nxt);
    free(sites);
    free(W);
    free(kt);
    free(q);
    free(pre);
    free(lk);
    return rc;
}

// S_N: the same source iteration in double.
static bm_status ref_sn(const tvs_state *st, tvs_ref *ref)
{
    const size_t cells = st->cells;
    const int nx = (int)st->grid.nx, ny = (int)st->grid.ny;
    const int nz = (int)st->grid.nz;
    const float *sigt = st->b[0], *sigs = st->b[1], *q = st->b[2];
    double *phi = ref->v[0];
    double *prev = (double *)malloc(cells * sizeof(double) + 8u);
    double *acc = (double *)malloc(TVS_THREADS * cells * sizeof(double) + 8u);
    double *face = (double *)malloc(
        TVS_THREADS * ((size_t)nx + (size_t)nx * ny) * sizeof(double) + 8u);
    if (prev == NULL || acc == NULL || face == NULL) {
        free(prev);
        free(acc);
        free(face);
        return BM_ERR_MEMORY;
    }
    for (size_t c = 0u; c < cells; c++) phi[c] = st->init[3][c];
    const double h_a[3] = {st->grid.dx, st->grid.dy, st->grid.dz};
    const double *h = h_a;
    const size_t fsz = (size_t)nx + (size_t)nx * ny;
    for (uint32_t it = 0u; it < st->sp.n_iters; it++) {
        memcpy(prev, phi, cells * sizeof(double));
        TVS_PAR({
            double *ac = acc + tid_ * cells;
            memset(ac, 0, cells * sizeof(double));
            double *fy = face + tid_ * fsz, *fz = fy + nx;
            for (uint32_t m = (uint32_t)tid_; m < st->A; m += TVS_THREADS) {
                const double mu = st->dirs[4u * m], eta = st->dirs[4u * m + 1u];
                const double xi = st->dirs[4u * m + 2u];
                const double w = st->dirs[4u * m + 3u];
                const double cx = 2.0 * fabs(mu) / h[0];
                const double cy = 2.0 * fabs(eta) / h[1];
                const double cz = 2.0 * fabs(xi) / h[2];
                memset(fz, 0, (size_t)nx * ny * sizeof(double));
                for (int kk = 0; kk < nz; kk++) {
                    const int k = xi > 0.0 ? kk : nz - 1 - kk;
                    memset(fy, 0, (size_t)nx * sizeof(double));
                    for (int jj = 0; jj < ny; jj++) {
                        const int j = eta > 0.0 ? jj : ny - 1 - jj;
                        double fx = 0.0;
                        for (int ii = 0; ii < nx; ii++) {
                            const int i = mu > 0.0 ? ii : nx - 1 - ii;
                            const size_t c = ((size_t)k * ny + j) * nx + i;
                            const double src = (double)sigs[c] * prev[c] + q[c];
                            double *pz = &fz[(size_t)j * nx + i];
                            const double ps =
                                (src + cx * fx + cy * fy[i] + cz * *pz) /
                                ((double)sigt[c] + cx + cy + cz);
                            fx = 2.0 * ps - fx;
                            fy[i] = 2.0 * ps - fy[i];
                            *pz = 2.0 * ps - *pz;
                            ac[c] += w * ps;
                        }
                    }
                }
            }
        });
        for (size_t c = 0u; c < cells; c++) {
            double s = 0.0;
            for (size_t k = 0u; k < TVS_THREADS; k++) s += acc[k * cells + c];
            phi[c] = s;
        }
    }
    free(prev);
    free(acc);
    free(face);
    return BM_OK;
}

// Diffusion: the same backward-Euler steps in double, each solved by
// Jacobi-PCG to a relative residual of 1e-13.
static double d_lam_over_sigma(double s0, double s1, double e0, double e1,
                               double h)
{
    const double sf = 0.5 * (s0 + s1), ef = 0.5 * (e0 + e1);
    const double de = fabs(e1 - e0);
    const double gr = (de > 0.0 && ef > 0.0) ? de / (h * ef) : 0.0;
    const double r = gr / sf;
    double lam;
    if (r < 1.0e-3) {
        lam = 1.0 / 3.0 - r * r / 45.0;
    } else {
        lam = (1.0 / tanh(r) - 1.0 / r) / r;
    }
    return lam / sf;
}

typedef struct d_fld {
    const tvs_state *st;
    size_t cells, strd[3];
    uint32_t nn[3];
    double *kap, *dia;
} d_fld;

static double d_av(const d_fld *f, const double *v, size_t c)
{
    int ijk[3];
    f_ijk(f->st, c, ijk);
    double s = f->dia[c] * v[c];
    for (int a = 0; a < 3; a++) {
        if ((uint32_t)ijk[a] + 1u < f->nn[a]) {
            s -= f->kap[(size_t)a * f->cells + c] * v[c + f->strd[a]];
        }
        if (ijk[a] > 0) {
            s -= f->kap[(size_t)a * f->cells + c - f->strd[a]] *
                 v[c - f->strd[a]];
        }
    }
    return s;
}

static bm_status ref_fld(const tvs_state *st, tvs_ref *ref, uint32_t *iters)
{
    const size_t cells = st->cells;
    const double dt = st->lp.dt, dtc = (double)st->lp.dt * st->lp.c;
    double *E = ref->v[0];
    double *mem = (double *)malloc(10u * cells * sizeof(double) + 8u);
    if (mem == NULL) return BM_ERR_MEMORY;
    d_fld f;
    f.st = st;
    f.cells = cells;
    f.strd[0] = 1u;
    f.strd[1] = st->grid.nx;
    f.strd[2] = (size_t)st->grid.nx * st->grid.ny;
    f.nn[0] = st->grid.nx;
    f.nn[1] = st->grid.ny;
    f.nn[2] = st->grid.nz;
    f.kap = mem;
    f.dia = mem + 3u * cells;
    const d_fld *fp = &f;
    double *kap = f.kap, *dia = f.dia, *x = dia + cells;
    double *r = x + cells, *z = r + cells, *p = z + cells, *ap = p + cells;
    double *b = ap + cells;
    double part[TVS_THREADS][2];
    double(*pp)[2] = part;
    for (size_t i = 0u; i < TVS_FLD_G * cells; i++) E[i] = st->init[0][i];
    *iters = 0u;
    for (uint32_t step = 0u; step < st->lp.n_steps; step++) {
        for (uint32_t g = 0u; g < TVS_FLD_G; g++) {
            const size_t o = (size_t)g * cells;
            double *e = E + o;
            const float *sa = st->b[1] + o, *sg = st->b[2] + o;
            const float *q = st->b[3] + o;
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                for (size_t c = lo; c < hi; c++) {
                    int ijk[3];
                    f_ijk(st, c, ijk);
                    for (int a = 0; a < 3; a++) {
                        double kv = 0.0;
                        if ((uint32_t)ijk[a] + 1u < fp->nn[a]) {
                            const size_t u = c + fp->strd[a];
                            const double h =
                                a == 0 ? st->grid.dx
                                       : (a == 1 ? st->grid.dy : st->grid.dz);
                            kv = dtc / (h * h) *
                                 d_lam_over_sigma(sg[c], sg[u], e[c], e[u], h);
                        }
                        kap[(size_t)a * cells + c] = kv;
                    }
                    b[c] = e[c] + dt * q[c];
                    x[c] = e[c];
                }
            });
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                for (size_t c = lo; c < hi; c++) {
                    int ijk[3];
                    f_ijk(st, c, ijk);
                    double dg = 1.0 + dtc * sa[c];
                    for (int a = 0; a < 3; a++) {
                        dg += kap[(size_t)a * cells + c];
                        if (ijk[a] > 0) {
                            dg += kap[(size_t)a * cells + c - fp->strd[a]];
                        }
                    }
                    dia[c] = dg;
                }
            });
            TVS_PAR({
                const size_t lo = part_lo(cells, tid_);
                const size_t hi = part_lo(cells, tid_ + 1u);
                double d0 = 0.0, d1 = 0.0;
                for (size_t c = lo; c < hi; c++) {
                    r[c] = b[c] - d_av(fp, x, c);
                    z[c] = r[c] / dia[c];
                    p[c] = z[c];
                    d0 += r[c] * z[c];
                    d1 += b[c] * b[c] / dia[c];
                }
                pp[tid_][0] = d0;
                pp[tid_][1] = d1;
            });
            double rz = 0.0, bn = 0.0;
            for (size_t t = 0u; t < TVS_THREADS; t++) {
                rz += part[t][0];
                bn += part[t][1];
            }
            uint32_t it = 0u;
            while (rz > 1e-26 * bn && it < 20000u) {
                TVS_PAR({
                    const size_t lo = part_lo(cells, tid_);
                    const size_t hi = part_lo(cells, tid_ + 1u);
                    double d0 = 0.0;
                    for (size_t c = lo; c < hi; c++) {
                        ap[c] = d_av(fp, p, c);
                        d0 += p[c] * ap[c];
                    }
                    pp[tid_][0] = d0;
                });
                double pap = 0.0;
                for (size_t t = 0u; t < TVS_THREADS; t++) pap += part[t][0];
                if (!(pap > 0.0)) break;
                const double al = rz / pap;
                TVS_PAR({
                    const size_t lo = part_lo(cells, tid_);
                    const size_t hi = part_lo(cells, tid_ + 1u);
                    double d0 = 0.0;
                    for (size_t c = lo; c < hi; c++) {
                        x[c] += al * p[c];
                        r[c] -= al * ap[c];
                        z[c] = r[c] / dia[c];
                        d0 += r[c] * z[c];
                    }
                    pp[tid_][0] = d0;
                });
                double rzn = 0.0;
                for (size_t t = 0u; t < TVS_THREADS; t++) rzn += part[t][0];
                const double be = rzn / rz;
                rz = rzn;
                TVS_PAR({
                    const size_t lo = part_lo(cells, tid_);
                    const size_t hi = part_lo(cells, tid_ + 1u);
                    for (size_t c = lo; c < hi; c++) p[c] = z[c] + be * p[c];
                });
                it++;
            }
            *iters += it;
            for (size_t c = 0u; c < cells; c++) e[c] = fmax(x[c], 0.0);
        }
    }
    free(mem);
    return BM_OK;
}

static void desc_add(char *desc, size_t dsz, size_t *pos, const char *fmt,
                     ...) __attribute__((format(printf, 4, 5)));

static void desc_add(char *desc, size_t dsz, size_t *pos, const char *fmt, ...)
{
    if (*pos + 1u >= dsz) return;
    va_list ap;
    va_start(ap, fmt);
    const int w = vsnprintf(desc + *pos, dsz - *pos, fmt, ap);
    va_end(ap);
    if (w > 0) *pos += (size_t)w < dsz - *pos ? (size_t)w : dsz - *pos - 1u;
}

// Ray: tau and T against the double walk element by element (rel_l2 within
// 1e-5, each |error| within 1e-4 max(1, max |ref|)); the ratio estimates in
// [0, 1] with sum(ratio - T) within 4 of its standard error; the Woodcock
// collision distances -1 or in [t_min, t_max] with the number of rays that
// collide within 4 standard deviations of sum(1 - T).
static void check_ray(const tvs_state *st, const float *out,
                      const tvs_ref *ref, int *pass, char *desc, size_t dsz)
{
    const size_t n = st->n;
    double e2[2] = {0, 0}, r2[2] = {0, 0}, ma = 0.0, mr = 0.0;
    double ds = 0.0, dq = 0.0, hits = 0.0, eh = 0.0, vh = 0.0;
    int ok = 1;
    for (size_t i = 0u; i < n && ok; i++) {
        const float *o = out + 4u * i;
        const float *r = st->b[0] + 8u * i;
        for (int k = 0; k < 4; k++) {
            if (!isfinite(o[k])) ok = 0;
        }
        if (!ok) break;
        for (int k = 0; k < 2; k++) {
            const double rv = ref->v[k][i], d = fabs((double)o[k] - rv);
            e2[k] += d * d;
            r2[k] += rv * rv;
            if (d > ma) ma = d;
            if (fabs(rv) > mr) mr = fabs(rv);
        }
        const double T = ref->v[1][i];
        if (!(o[2] >= 0.0f && o[2] <= 1.0f)) ok = 0;
        ds += (double)o[2] - T;
        dq += ((double)o[2] - T) * ((double)o[2] - T);
        if (o[3] >= 0.0f) {
            hits += 1.0;
            if (o[3] < fmaxf(r[3], 0.0f) * (1.0f - 1e-6f) - 1e-6f ||
                o[3] > r[7] * (1.0f + 1e-6f) + 1e-6f) {
                ok = 0;
            }
        } else if (o[3] != -1.0f) {
            ok = 0;
        }
        eh += 1.0 - T;
        vh += T * (1.0 - T);
    }
    const double rel0 = sqrt(e2[0]) / (sqrt(r2[0]) + 1e-300);
    const double rel1 = sqrt(e2[1]) / (sqrt(r2[1]) + 1e-300);
    const double zr = dq > 0.0 ? ds / sqrt(dq) : 0.0;
    const double zh = vh > 0.0 ? (hits - eh) / sqrt(vh) : 0.0;
    *pass = ok && rel0 <= 1e-5 && rel1 <= 1e-5 &&
            ma <= 1e-4 * fmax(1.0, mr) && fabs(zr) <= 4.0 && fabs(zh) <= 4.0;
    size_t pos = 0u;
    desc[0] = '\0';
    if (!ok) {
        desc_add(desc, dsz, &pos, "invalid or non-finite output; ");
    }
    desc_add(desc, dsz, &pos,
             "tau rel=%.1e T rel=%.1e max=%.1e ratio z=%.2f hit z=%.2f vs "
             "f64 (all %zu)",
             rel0, rel1, ma, zr, zh, 4u * n);
}

// Photons: flux against the double replay (rel_l2 within 1e-4), the eight
// tallies within 1e-4 of the reference (weights relative to the emitted
// weight, the cosine sum and the scatterings relative to the scatterings),
// and the exact energy balance emitted + roulette = absorbed + escaped +
// survived within 1e-5 of the emitted weight.
static void check_mc(const tvs_state *st, const float *flux,
                     const float *tally, const tvs_ref *ref, int *pass,
                     char *desc, size_t dsz)
{
    double rel = 0.0, mx = 0.0, mr = 0.0;
    int fin = 0;
    cmp_f32(flux, ref->v[0], st->cells, &rel, &mx, &mr, &fin);
    double t[8];
    for (int q = 0; q < 8; q++) {
        t[q] = (double)tally[2 * q] + (double)tally[2 * q + 1];
        if (!isfinite(t[q])) fin = 0;
    }
    double tmax = 0.0;
    for (int q = 0; q < 8; q++) {
        double sc = ref->t[0];
        if (q == 5) sc = fabs(ref->t[5]);
        if (q >= 6) sc = ref->t[7];
        const double d = fabs(t[q] - ref->t[q]) / (sc > 0.0 ? sc : 1.0);
        if (!(d <= tmax)) tmax = d;
    }
    const double bal =
        fabs(t[0] + t[4] - t[1] - t[2] - t[3]) / (t[0] > 0.0 ? t[0] : 1.0);
    for (size_t c = 0u; c < st->cells && fin; c++) {
        if (flux[c] < 0.0f) fin = 0;
    }
    *pass = fin && rel <= 1e-4 && tmax <= 1e-4 && bal <= 1e-5;
    size_t pos = 0u;
    desc[0] = '\0';
    if (!fin) desc_add(desc, dsz, &pos, "invalid or non-finite output; ");
    desc_add(desc, dsz, &pos,
             "flux rel=%.1e tally rel=%.1e balance=%.1e vs f64 replay (all "
             "%zu)",
             rel, tmax, bal, st->cells + 16u);
}

// k-eigenvalue: every row finite and in range; the first generation within
// 1e-3 of the double replay (k estimates relative, entropy and leakage
// absolute); every generation's k within 5 standard errors (+ 1e-3) of the
// replay; and every site of the next generation inside the box in a fuel
// cell, the only cells with fission.
static void check_keff(const tvs_state *st, const float *src, const float *gen,
                       const tvs_ref *ref, int *pass, char *desc, size_t dsz)
{
    int ok = 1;
    const double hmax = log2(512.0) + 1e-4;
    double d0 = 0.0, zmax = 0.0;
    for (uint32_t g = 0u; g < st->n_gen; g++) {
        const float *r = gen + 4u * g;
        const double *rr = ref->rows + 4u * g;
        for (int k = 0; k < 4; k++) {
            if (!isfinite(r[k])) ok = 0;
        }
        if (!ok) break;
        if (!(r[0] > 0.0f && r[0] < 10.0f && r[1] > 0.0f && r[1] < 10.0f &&
              r[2] >= 0.0f && r[2] <= hmax && r[3] >= 0.0f && r[3] <= 1.0f)) {
            ok = 0;
        }
        if (g == 0u) {
            d0 = fmax(d0, fabs(r[0] - rr[0]) / rr[0]);
            d0 = fmax(d0, fabs(r[1] - rr[1]) / rr[1]);
            d0 = fmax(d0, fabs(r[2] - rr[2]));
            d0 = fmax(d0, fabs(r[3] - rr[3]));
        }
        const double z =
            (fabs(r[0] - rr[0]) - 1e-3 * rr[0]) / (ref->sig_k[g] + 1e-300);
        zmax = fmax(zmax, z);
    }
    size_t fuel_bad = 0u;
    const uint32_t *mat = (const uint32_t *)st->b[0];
    for (uint32_t i = 0u; i < st->n && ok; i++) {
        const float *x = src + 3u * i;
        for (int a = 0; a < 3; a++) {
            if (!(x[a] >= 0.0f && x[a] <= st->fg.len[a])) ok = 0;
        }
        if (ok && mat[f_cell(&st->fg, x)] != 0u) fuel_bad++;
    }
    *pass = ok && d0 <= 1e-3 && zmax <= 5.0 && fuel_bad == 0u;
    size_t pos = 0u;
    desc[0] = '\0';
    if (!ok) desc_add(desc, dsz, &pos, "invalid or non-finite output; ");
    desc_add(desc, dsz, &pos,
             "gen0 rel=%.1e k z=%.2f off-fuel=%zu vs f64 replay (all %zu)", d0,
             zmax > 0.0 ? zmax : 0.0, fuel_bad,
             4u * (size_t)st->n_gen + 3u * (size_t)st->n);
}

static void check_grid(const char *name, const float *got, const double *ref,
                       size_t n, double tol, int *pass, char *desc,
                       size_t dsz)
{
    double rel = 0.0, mx = 0.0, mr = 0.0;
    int fin = 0;
    cmp_f32(got, ref, n, &rel, &mx, &mr, &fin);
    *pass = fin && rel <= tol && mx <= 10.0 * tol * fmax(mr, 1e-30);
    size_t pos = 0u;
    desc[0] = '\0';
    if (!fin) desc_add(desc, dsz, &pos, "non-finite output; ");
    desc_add(desc, dsz, &pos, "%s rel=%.1e max=%.1e vs f64 (all %zu)", name,
             rel, mx, n);
}

// The arrays a check of side (VS_OURS, or a base candidate) reads; a state
// slot is copied first so a corrupted check never reaches the state the
// timed calls go on from.
static void tvs_outs(tvs_state *st, int ours, tvs_cand c, float *o[TVS_IO])
{
    for (uint32_t k = 0u; k < TVS_IO; k++) o[k] = NULL;
    for (uint32_t k = 0u; k < st->n_slots; k++) {
        if (st->role[k] == 0) continue;
        const float *src;
        if (ours) {
            src = (const float *)st->o[k].contents;
        } else if (is_mpsg(c) && st->kind == TK_FLD && k == 0u) {
            src = (const float *)st->m_e[st->par].contents;
        } else {
            src = st->b[k];
        }
        memcpy(st->chk[k], src, st->len[k] * sizeof(float));
        o[k] = st->chk[k];
    }
}

static void tvs_reset(tvs_state *st, int ours, tvs_cand c)
{
    for (uint32_t k = 0u; k < st->n_slots; k++) {
        if (st->role[k] != 2) continue;
        float *dst;
        if (ours) {
            dst = (float *)st->o[k].contents;
        } else if (is_mpsg(c) && st->kind == TK_FLD && k == 0u) {
            st->par = 0u;
            dst = (float *)st->m_e[0].contents;
        } else {
            dst = st->b[k];
        }
        memcpy(dst, st->init[k], st->len[k] * sizeof(float));
    }
}

static void tvs_verify(const tvs_state *st, float *const o[TVS_IO],
                       const tvs_ref *ref, int *pass, char *desc, size_t dsz)
{
    switch (st->kind) {
    case TK_RAY: check_ray(st, o[2], ref, pass, desc, dsz); return;
    case TK_MC: check_mc(st, o[1], o[2], ref, pass, desc, dsz); return;
    case TK_KEFF: check_keff(st, o[2], o[3], ref, pass, desc, dsz); return;
    case TK_SN_GPU:
    case TK_SN_HET:
        check_grid("phi", o[3], ref->v[0], st->cells, 1e-5, pass, desc, dsz);
        return;
    case TK_FLD:
        check_grid("E", o[0], ref->v[0], TVS_FLD_G * st->cells, 1e-4, pass,
                   desc, dsz);
        return;
    }
}

static bm_status tvs_parse(const vs_request *rq, tvs_kind *kind,
                           uint32_t *dims, char *message, size_t message_size)
{
    static const struct {
        const char *name;
        tvs_kind kind;
        int dims;
        const char *form;
    } tab[] = {
        {"transport.hetero.ray_tau.f32", TK_RAY, 2, "N_raysxGrid"},
        {"transport.hetero.mc_radiative.f32", TK_MC, 2, "N_photonsxGrid"},
        {"gpu.transport.mc_keff.f32", TK_KEFF, 2, "N_neutronsxN_gen"},
        {"gpu.transport.sn_sweep.f32", TK_SN_GPU, 4, "NxxNyxNzxN_angles"},
        {"transport.hetero.sn_sweep.f32", TK_SN_HET, 4, "NxxNyxNzxN_angles"},
        {"gpu.transport.fld_step.f32", TK_FLD, 4, "NxxNyxNzxN_steps"},
    };
    int t = -1;
    for (int i = 0; i < 6; i++) {
        if (strcmp(rq->name, tab[i].name) == 0) t = i;
    }
    if (t < 0) {
        snprintf(message, message_size, "unknown transport case: %s",
                 rq->name);
        return BM_ERR_ARG;
    }
    if (rq->dim_count != tab[t].dims) {
        snprintf(message, message_size, "expected %d dims: %s", tab[t].dims,
                 tab[t].form);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < tab[t].dims; i++) {
        if (rq->dims[i] == 0u || rq->dims[i] > (uint64_t)UINT32_MAX - 1u) {
            snprintf(message, message_size, "dims must be in [1, 2^32 - 1): %s",
                     tab[t].form);
            return BM_ERR_ARG;
        }
        dims[i] = (uint32_t)rq->dims[i];
    }
    *kind = tab[t].kind;
    int ok = 1;
    switch (*kind) {
    case TK_RAY:
    case TK_MC:
        ok = dims[0] >= 1024u && dims[0] <= BM_TRANSPORT_MAX_ITEMS &&
             dims[1] >= 4u && dims[1] <= 256u;
        if (!ok) {
            snprintf(message, message_size,
                     "1024 <= N <= 2^26 and 4 <= Grid <= 256");
        }
        break;
    case TK_KEFF:
        ok = dims[0] >= 1024u && dims[0] <= (1u << 24) && dims[1] >= 1u &&
             dims[1] <= 64u;
        if (!ok) {
            snprintf(message, message_size,
                     "1024 <= N <= 2^24 and 1 <= N_gen <= 64");
        }
        break;
    case TK_SN_GPU:
    case TK_SN_HET:
        for (int a = 0; a < 3; a++) ok = ok && dims[a] >= 2u && dims[a] <= 256u;
        ok = ok && (dims[3] == 8u || dims[3] == 24u || dims[3] == 48u ||
                    dims[3] == 80u);
        if (!ok) {
            snprintf(message, message_size,
                     "2 <= Nx, Ny, Nz <= 256 and N_angles in {8, 24, 48, 80}");
        }
        break;
    case TK_FLD:
        for (int a = 0; a < 3; a++) ok = ok && dims[a] >= 2u && dims[a] <= 256u;
        ok = ok && dims[3] >= 1u && dims[3] <= 64u;
        if (!ok) {
            snprintf(message, message_size,
                     "2 <= Nx, Ny, Nz <= 256 and 1 <= N_steps <= 64");
        }
        break;
    }
    return ok ? BM_OK : BM_ERR_RANGE;
}

static void tvs_layout(tvs_kind kind, const uint32_t *dims, size_t cells,
                       uint32_t *n_slots, size_t *len, int *role)
{
    for (int i = 0; i < TVS_IO; i++) {
        len[i] = 0u;
        role[i] = 0;
    }
    switch (kind) {
    case TK_RAY:
        *n_slots = 3u;
        len[0] = 8u * (size_t)dims[0];
        len[1] = cells;
        len[2] = 4u * (size_t)dims[0];
        role[2] = 1;
        break;
    case TK_MC:
        *n_slots = 3u;
        len[0] = 4u * cells;
        len[1] = cells;
        len[2] = 16u;
        role[1] = role[2] = 1;
        break;
    case TK_KEFF:
        *n_slots = 4u;
        len[0] = cells;
        len[1] = 2u * TVS_KEFF_ROW;
        len[2] = 3u * (size_t)dims[0];
        len[3] = 4u * (size_t)dims[1];
        role[2] = 2;
        role[3] = 1;
        break;
    case TK_SN_GPU:
    case TK_SN_HET:
        *n_slots = 4u;
        len[0] = len[1] = len[2] = len[3] = cells;
        role[3] = 2;
        break;
    case TK_FLD:
        *n_slots = 4u;
        len[0] = len[1] = len[2] = len[3] = TVS_FLD_G * cells;
        role[0] = 2;
        break;
    }
}

// The 4-group fuel and moderator: sigma_t, nu_sigma_f, chi, sigma_s[g][g'].
static const float g_tvs_xs[2][TVS_KEFF_ROW] = {
    {0.30f, 0.45f, 0.80f, 1.20f, 0.010f, 0.005f, 0.060f, 0.180f, 0.75f, 0.25f,
     0.0f, 0.0f, 0.20f, 0.06f, 0.005f, 0.0f, 0.0f, 0.33f, 0.08f, 0.005f, 0.0f,
     0.0f, 0.55f, 0.15f, 0.0f, 0.0f, 0.05f, 0.85f},
    {0.25f, 0.50f, 1.00f, 1.60f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
     0.0f, 0.12f, 0.115f, 0.01f, 0.0f, 0.0f, 0.30f, 0.19f, 0.005f, 0.0f, 0.0f,
     0.62f, 0.37f, 0.0f, 0.0f, 0.08f, 1.37f},
};

static inline int keff_fuel(uint32_t i, uint32_t j, uint32_t k)
{
    return (i % 5u) >= 1u && (i % 5u) <= 3u && (j % 5u) >= 1u &&
           (j % 5u) <= 3u && (k % 5u) >= 1u && (k % 5u) <= 3u;
}

// Seeded inputs; for state slots also their initial values.
static void tvs_fill(tvs_state *st, uint64_t seed)
{
    uint64_t s = seed;
    const bm_transport_grid *g = &st->grid;
    const double len[3] = {st->fg.len[0], st->fg.len[1], st->fg.len[2]};
    const size_t cells = st->cells;
    float **b = st->b;
    blobs bl[3];
    for (int k = 0; k < 3; k++) blobs_make(&s, len, &bl[k]);
    switch (st->kind) {
    case TK_RAY: {
        blobs_fill(&bl[0], g, 0.02f, 0.25f, b[1], 1u);
        float m = 0.0f;
        for (size_t c = 0u; c < cells; c++) m = fmaxf(m, b[1][c]);
        st->maj = m;
        const double L = len[0];
        for (size_t i = 0u; i < st->n; i++) {
            float *r = b[0] + 8u * i;
            for (int a = 0; a < 3; a++) {
                r[a] = (float)(len[a] * (-0.1 + 1.2 * rng_u01(&s)));
            }
            const double mu = 1.0 - 2.0 * rng_u01(&s);
            const double phv = 2.0 * TVS_PI * rng_u01(&s);
            const double sc = 0.5 + 1.5 * rng_u01(&s);
            const double sn = sqrt(fmax(0.0, 1.0 - mu * mu));
            r[4] = (float)(sc * sn * cos(phv));
            r[5] = (float)(sc * sn * sin(phv));
            r[6] = (float)(sc * mu);
            const double t0 = rng_u01(&s) < 0.5 ? 0.0 : 0.2 * L * rng_u01(&s);
            r[3] = (float)t0;
            r[7] = (float)(t0 + L * (0.3 + 1.2 * rng_u01(&s)));
        }
        break;
    }
    case TK_MC: {
        blobs_fill(&bl[0], g, 0.01f, 0.04f, b[0] + 0, 4u);
        blobs_fill(&bl[1], g, 0.01f, 0.08f, b[0] + 1, 4u);
        blobs_fill(&bl[2], g, 0.2f, 0.6f, b[0] + 2, 4u);
        float m = 0.0f;
        for (size_t c = 0u; c < cells; c++) {
            b[0][4u * c + 3u] = 0.0f;
            m = fmaxf(m, b[0][4u * c] + b[0][4u * c + 1u]);
        }
        st->maj = m;
        break;
    }
    case TK_KEFF: {
        uint32_t *mat = (uint32_t *)b[0];
        size_t nf = 0u;
        for (uint32_t k = 0u; k < g->nz; k++)
            for (uint32_t j = 0u; j < g->ny; j++)
                for (uint32_t i = 0u; i < g->nx; i++) {
                    const int f = keff_fuel(i, j, k);
                    mat[((size_t)k * g->ny + j) * g->nx + i] = f ? 0u : 1u;
                    nf += (size_t)f;
                }
        (void)nf;
        memcpy(b[1], g_tvs_xs, sizeof g_tvs_xs);
        for (uint32_t gg = 0u; gg < TVS_KEFF_G; gg++) {
            st->kmaj[gg] = fmaxf(g_tvs_xs[0][gg], g_tvs_xs[1][gg]);
            st->kinv[gg] = 1.0f / st->kmaj[gg];
        }
        // Sites uniform in the fuel blocks.
        for (size_t i = 0u; i < st->n; i++) {
            float *x = b[2] + 3u * i;
            for (int a = 0; a < 3; a++) {
                const uint32_t blk = (uint32_t)(rng_u01(&s) * 4.0);
                const double u = 1.0 + 3.0 * rng_u01(&s);
                x[a] = (float)(((double)(5u * (blk < 4u ? blk : 3u)) + u) *
                               st->fg.h[a]);
            }
        }
        break;
    }
    case TK_SN_GPU:
    case TK_SN_HET: {
        blobs_fill(&bl[0], g, 0.2f, 1.8f, b[0], 1u);
        blobs_fill(&bl[1], g, 0.3f, 0.6f, b[1], 1u);
        blobs_fill(&bl[2], g, 0.0f, 0.5f, b[3], 1u);
        for (size_t c = 0u; c < cells; c++) b[1][c] *= b[0][c];
        for (uint32_t k = 0u; k < g->nz; k++)
            for (uint32_t j = 0u; j < g->ny; j++)
                for (uint32_t i = 0u; i < g->nx; i++) {
                    const int in = 4u * i >= g->nx && 4u * i < 3u * g->nx &&
                                   4u * j >= g->ny && 4u * j < 3u * g->ny &&
                                   4u * k >= g->nz && 4u * k < 3u * g->nz;
                    b[2][((size_t)k * g->ny + j) * g->nx + i] =
                        in ? 1.0f : 0.01f;
                }
        break;
    }
    case TK_FLD: {
        for (uint32_t gg = 0u; gg < TVS_FLD_G; gg++) {
            const size_t o = (size_t)gg * cells;
            blobs_fill(&bl[0], g, 0.5f, 4.5f, b[2] + o, 1u);
            blobs_fill(&bl[1], g, 0.0f, 0.01f, b[3] + o, 1u);
            for (size_t c = 0u; c < cells; c++) {
                b[2][o + c] *= gg == 0u ? 1.0f : 2.0f;
                b[1][o + c] = 0.05f * b[2][o + c];
            }
            const double sw = 0.125 * len[0];
            for (uint32_t k = 0u; k < g->nz; k++)
                for (uint32_t j = 0u; j < g->ny; j++)
                    for (uint32_t i = 0u; i < g->nx; i++) {
                        const double x[3] = {(i + 0.5) * g->dx - 0.45 * len[0],
                                             (j + 0.5) * g->dy - 0.55 * len[1],
                                             (k + 0.5) * g->dz - 0.5 * len[2]};
                        const double r2 = x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
                        b[0][o + ((size_t)k * g->ny + j) * g->nx + i] =
                            (float)((gg == 0u ? 1.0 : 0.5) *
                                        exp(-0.5 * r2 / (sw * sw)) +
                                    1e-3);
                    }
        }
        break;
    }
    }
}

static void tvs_work(const tvs_state *st, const tvs_ref *ref,
                     const bm_transport_info *info, vs_pair *pair)
{
    const double n = st->n, c = (double)st->cells;
    switch (st->kind) {
    case TK_RAY:
        pair->bytes = n * 48.0 + c * 4.0;
        pair->flops = (double)ref->segs * 10.0 + (double)ref->events * 40.0;
        break;
    case TK_MC:
        pair->bytes = c * 20.0 + 64.0;
        pair->flops = (double)ref->segs * 10.0 + (double)ref->events * 40.0 +
                      (double)ref->reals * 120.0;
        break;
    case TK_KEFF:
        pair->bytes = c * 4.0 + n * 24.0 * st->n_gen;
        pair->flops = (double)ref->segs * 10.0 + (double)ref->events * 40.0 +
                      (double)ref->reals * 80.0;
        break;
    case TK_SN_GPU:
    case TK_SN_HET:
        pair->bytes = c * 20.0 * st->sp.n_iters;
        pair->flops = c * st->A * 16.0 * st->sp.n_iters;
        break;
    case TK_FLD: {
        const double it = info != NULL ? info->iterations : 0.0;
        const double gc = c * TVS_FLD_G;
        pair->bytes = st->lp.n_steps * gc * 16.0 + it * c * 36.0;
        pair->flops = st->lp.n_steps * gc * 60.0 + it * c * 26.0;
        break;
    }
    }
}

static double tvs_trial(tvs_state *st, tvs_cand c, uint64_t verify_ns)
{
    if (verify_ns >= 500000000ull) return (double)verify_ns;
    const uint64_t w0 = bm_cpu_now_ns();
    int runs = 0;
    while (runs < 1 ||
           (bm_cpu_now_ns() - w0 < TVS_TRIAL_WARM_NS && runs < 3)) {
        if (run_base(st, c) != BM_OK) return INFINITY;
        runs++;
    }
    double s[TVS_TRIAL_SAMPLES];
    for (int r = 0; r < TVS_TRIAL_SAMPLES; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (run_base(st, c) != BM_OK) return INFINITY;
        s[r] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(s, TVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
    return s[TVS_TRIAL_SAMPLES / 2];
}

static void trials_add(vs_pair *pair, size_t *pos, const char *name,
                       double ns)
{
    if (*pos + 32u >= sizeof pair->trials) return;
    int w = snprintf(pair->trials + *pos, sizeof pair->trials - *pos,
                     "%s%s=%.4g", *pos > 0u ? " " : "", name, ns);
    if (w > 0) {
        const size_t rem = sizeof pair->trials - *pos;
        *pos += (size_t)w < rem ? (size_t)w : rem - 1u;
    }
}

// Bytes the case holds besides MPSGraph: ours, the baseline copy, the state
// slots' initial and check copies, the double references and the
// baselines' scratch; mpsg is MPSGraph's buffers plus the intermediates of
// a diffusion step (about 40 grid-sized tensors).
typedef struct tvs_bytes {
    uint64_t own, mpsg;
} tvs_bytes;

static tvs_bytes tvs_footprint(tvs_kind kind, const uint32_t *dims,
                               uint64_t cells, uint64_t slot_b)
{
    tvs_bytes b = {0u, 0u};
    b.own = 4u * slot_b;
    switch (kind) {
    case TK_RAY:
        b.own += 16u * (uint64_t)dims[0] + 8u * cells +
                 TVS_THREADS * 2u * TVS_VF_BATCH * 4u;
        break;
    case TK_MC: b.own += TVS_THREADS * cells * (4u + 8u) + 40u * cells; break;
    case TK_KEFF:
        b.own += (uint64_t)dims[0] * (12u + 12u + 4u + 8u) +
                 (uint64_t)dims[0] * (72u + 32u) + 32u * cells;
        break;
    case TK_SN_GPU:
    case TK_SN_HET:
        b.own += TVS_THREADS * cells * (4u + 8u) + 32u * cells;
        break;
    case TK_FLD:
        b.own += TVS_FLD_G * cells * (4u * 13u + 4u * 4u + 8u) +
                 cells * 8u * 11u + TVS_FLD_G * cells * 8u;
        b.mpsg = 6u * slot_b / 4u + 48u * TVS_FLD_G * cells * 4u;
        break;
    }
    return b;
}

static bm_status tvs_alloc(tvs_state *st)
{
    const size_t cells = st->cells;
    int ok = 1;
    for (uint32_t i = 0u; i < st->n_slots; i++) {
        st->b[i] = (float *)malloc(st->len[i] * sizeof(float) + 4u);
        st->o[i] = alloc_shared(st->len[i] * sizeof(float));
        ok = ok && st->b[i] != NULL && st->o[i] != nil;
        if (st->role[i] == 2) {
            st->init[i] = (float *)malloc(st->len[i] * sizeof(float) + 4u);
            ok = ok && st->init[i] != NULL;
        }
        if (st->role[i] != 0) {
            st->chk[i] = (float *)malloc(st->len[i] * sizeof(float) + 4u);
            ok = ok && st->chk[i] != NULL;
        }
    }
    switch (st->kind) {
    case TK_RAY:
        st->vf = (float *)malloc(TVS_THREADS * 2u * TVS_VF_BATCH * 4u);
        ok = ok && st->vf != NULL;
        break;
    case TK_MC:
        st->priv = (float *)malloc(TVS_THREADS * cells * sizeof(float) + 4u);
        ok = ok && st->priv != NULL;
        break;
    case TK_KEFF:
        st->k_sites = (float *)malloc((size_t)st->n * 12u + 4u);
        st->k_next = (float *)malloc((size_t)st->n * 12u + 4u);
        st->k_q = (uint32_t *)malloc((size_t)st->n * 4u + 4u);
        st->k_pre = (uint64_t *)malloc((size_t)st->n * 8u + 8u);
        ok = ok && st->k_sites != NULL && st->k_next != NULL &&
             st->k_q != NULL && st->k_pre != NULL;
        break;
    case TK_SN_GPU:
    case TK_SN_HET: {
        const size_t fsz = st->grid.nx + (size_t)st->grid.nx * st->grid.ny;
        st->priv = (float *)malloc(TVS_THREADS * cells * sizeof(float) + 4u);
        st->face = (float *)malloc(TVS_THREADS * fsz * sizeof(float) + 4u);
        st->phi_prev = (float *)malloc(cells * sizeof(float) + 4u);
        st->dirs = (float *)malloc(4u * st->A * sizeof(float) + 4u);
        ok = ok && st->priv != NULL && st->face != NULL &&
             st->phi_prev != NULL && st->dirs != NULL;
        break;
    }
    case TK_FLD: {
        const size_t gc = TVS_FLD_G * cells;
        st->f_kap = (float *)malloc(3u * gc * sizeof(float) + 4u);
        st->f_dia = (float *)malloc(gc * sizeof(float) + 4u);
        st->f_x = (float *)malloc(gc * sizeof(float) + 4u);
        st->f_r = (float *)malloc(gc * sizeof(float) + 4u);
        st->f_z = (float *)malloc(gc * sizeof(float) + 4u);
        st->f_p = (float *)malloc(gc * sizeof(float) + 4u);
        st->f_ap = (float *)malloc(gc * sizeof(float) + 4u);
        st->sp_nnz = sparse_pattern(st, NULL, NULL);
        st->sp_cs = (long *)malloc((cells + 1u) * sizeof(long));
        st->sp_ri = (int *)malloc(st->sp_nnz * sizeof(int));
        st->sp_val =
            (float *)malloc(TVS_FLD_G * st->sp_nnz * sizeof(float) + 4u);
        st->sp_b = (float *)malloc(gc * sizeof(float) + 4u);
        ok = ok && st->f_kap != NULL && st->f_dia != NULL && st->f_x != NULL &&
             st->f_r != NULL && st->f_z != NULL && st->f_p != NULL &&
             st->f_ap != NULL && st->sp_cs != NULL && st->sp_ri != NULL &&
             st->sp_val != NULL && st->sp_b != NULL;
        if (ok) sparse_pattern(st, st->sp_cs, st->sp_ri);
        break;
    }
    }
    return ok ? BM_OK : BM_ERR_MEMORY;
}

static void tvs_params(tvs_state *st)
{
    const bm_transport_grid g = st->grid;
    switch (st->kind) {
    case TK_RAY:
        st->rp = (bm_transport_ray_params){g, st->maj, TVS_SEED, 0u,
                                           BM_TRANSPORT_RAY_TRACK};
        st->inv_maj = 1.0f / st->maj;
        break;
    case TK_MC: {
        bm_transport_mc_params p;
        memset(&p, 0, sizeof p);
        p.grid = g;
        p.source_kind = BM_TRANSPORT_SOURCE_POINT;
        const float L[3] = {st->fg.len[0], st->fg.len[1], st->fg.len[2]};
        p.source[0] = 0.5f * L[0] + 0.37f * g.dx;
        p.source[1] = 0.5f * L[1] - 0.21f * g.dy;
        p.source[2] = 0.5f * L[2] + 0.13f * g.dz;
        p.beam_dir[2] = 1.0f;
        p.detector[0] = 0.72f * L[0] + 0.31f * g.dx;
        p.detector[1] = 0.41f * L[1] + 0.17f * g.dy;
        p.detector[2] = 0.58f * L[2] + 0.23f * g.dz;
        p.power = 1.0f;
        p.sigma_major = st->maj;
        p.rr_weight = 0.1f;
        p.max_events = 1000u;
        p.seed = TVS_SEED;
        p.threads = 0u;
        p.flags = BM_TRANSPORT_MC_NEE;
        st->mp = p;
        st->inv_maj = 1.0f / st->maj;
        st->w0 = p.power / (float)st->n;
        st->w_rr = p.rr_weight * st->w0;
        break;
    }
    case TK_KEFF:
        st->kp = (bm_transport_keff_params){g,
                                            TVS_KEFF_G,
                                            2u,
                                            st->n_gen,
                                            BM_TRANSPORT_VACUUM,
                                            TVS_SEED,
                                            0u,
                                            0u};
        break;
    case TK_SN_GPU:
    case TK_SN_HET: {
        uint32_t order = 2u;
        if (st->A == 24u) order = 4u;
        if (st->A == 48u) order = 6u;
        if (st->A == 80u) order = 8u;
        st->sp = (bm_transport_sn_params){g, order, BM_TRANSPORT_SN_DD,
                                          TVS_SN_ITERS, 0.0f, 0u, 0u};
        break;
    }
    case TK_FLD: {
        bm_transport_fld_params p;
        memset(&p, 0, sizeof p);
        p.grid = g;
        p.n_groups = TVS_FLD_G;
        p.n_steps = st->steps;
        p.max_iters = TVS_FLD_ITERS;
        p.limiter = BM_TRANSPORT_LIMITER_LP;
        p.bc = BM_TRANSPORT_REFLECT;
        p.c = 1.0f;
        p.dt = 10.0f;
        p.tol = TVS_FLD_TOL;
        st->lp = p;
        for (int a = 0; a < 3; a++) {
            const double h = a == 0 ? g.dx : (a == 1 ? g.dy : g.dz);
            st->c_dt_h2[a] = (float)((double)p.dt * p.c / (h * h));
        }
        break;
    }
    }
}

static bm_status tvs_refs(tvs_state *st, tvs_ref *ref, const float *src0,
                          uint32_t *fld_iters)
{
    const size_t cells = st->cells;
    switch (st->kind) {
    case TK_RAY: {
        ref->v[0] = (double *)malloc((size_t)st->n * sizeof(double) + 8u);
        ref->v[1] = (double *)malloc((size_t)st->n * sizeof(double) + 8u);
        double *sig = (double *)malloc(cells * sizeof(double) + 8u);
        if (ref->v[0] == NULL || ref->v[1] == NULL || sig == NULL) {
            free(sig);
            return BM_ERR_MEMORY;
        }
        for (size_t c = 0u; c < cells; c++) sig[c] = st->b[1][c];
        ref_ray(st, ref, sig);
        free(sig);
        return BM_OK;
    }
    case TK_MC:
        ref->v[0] = (double *)calloc(cells, sizeof(double));
        if (ref->v[0] == NULL) return BM_ERR_MEMORY;
        return ref_mc(st, ref);
    case TK_KEFF:
        ref->rows = (double *)malloc(4u * st->n_gen * sizeof(double));
        ref->sig_k = (double *)malloc(st->n_gen * sizeof(double));
        if (ref->rows == NULL || ref->sig_k == NULL) return BM_ERR_MEMORY;
        return ref_keff(st, ref, src0);
    case TK_SN_GPU:
    case TK_SN_HET:
        ref->v[0] = (double *)malloc(cells * sizeof(double) + 8u);
        if (ref->v[0] == NULL) return BM_ERR_MEMORY;
        return ref_sn(st, ref);
    case TK_FLD:
        ref->v[0] =
            (double *)malloc(TVS_FLD_G * cells * sizeof(double) + 8u);
        if (ref->v[0] == NULL) return BM_ERR_MEMORY;
        return ref_fld(st, ref, fld_iters);
    }
    return BM_ERR_ARG;
}

static bm_status tvs_mpsg_setup(tvs_state *st)
{
    const size_t gc = TVS_FLD_G * st->cells;
    MPSShape *shp = @[
        @(TVS_FLD_G), @(st->grid.nz), @(st->grid.ny), @(st->grid.nx)
    ];
    for (int i = 0; i < 2; i++) {
        st->m_e[i] = alloc_shared(gc * sizeof(float));
        if (st->m_e[i] == nil) return BM_ERR_MEMORY;
    }
    memcpy(st->m_e[0].contents, st->init[0], gc * sizeof(float));
    for (int i = 0; i < 3; i++) {
        st->m_in[i] = alloc_shared(gc * sizeof(float));
        if (st->m_in[i] == nil) return BM_ERR_MEMORY;
        memcpy(st->m_in[i].contents, st->b[1 + i], gc * sizeof(float));
    }
    build_fld(&st->bun, st);
    for (uint32_t par = 0u; par < 2u; par++) {
        bundle_args(&st->bun,
                    @[
                        td(st->m_e[par], shp), td(st->m_in[0], shp),
                        td(st->m_in[1], shp), td(st->m_in[2], shp)
                    ],
                    @[ td(st->m_e[par ^ 1u], shp) ], &st->args[par]);
    }
    st->par = 0u;
    return BM_OK;
}

bm_status vs_transport_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status ms = tvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        tvs_kind kind;
        uint32_t dims[4] = {0u, 0u, 0u, 0u};
        ms = tvs_parse(request, &kind, dims, message, message_size);
        if (ms != BM_OK) return ms;
        bm_transport_grid grid;
        uint32_t n = 0u, n_gen = 0u, A = 0u, steps = 0u;
        switch (kind) {
        case TK_RAY:
        case TK_MC:
            grid = (bm_transport_grid){dims[1], dims[1], dims[1],
                                       1.0f, 1.0f, 1.0f};
            n = dims[0];
            break;
        case TK_KEFF:
            grid = (bm_transport_grid){TVS_KEFF_N, TVS_KEFF_N, TVS_KEFF_N,
                                       1.0f, 1.0f, 1.0f};
            n = dims[0];
            n_gen = dims[1];
            break;
        case TK_SN_GPU:
        case TK_SN_HET:
            grid = (bm_transport_grid){dims[0], dims[1], dims[2],
                                       0.5f, 0.5f, 0.5f};
            A = dims[3];
            break;
        case TK_FLD:
            grid = (bm_transport_grid){dims[0], dims[1], dims[2],
                                       1.0f, 1.0f, 1.0f};
            steps = dims[3];
            break;
        }
        const size_t cells = (size_t)grid.nx * grid.ny * grid.nz;
        if (is_sn(kind) && (uint64_t)cells * A > BM_TRANSPORT_SN_MAX_ENTRIES) {
            snprintf(message, message_size,
                     "cells * N_angles exceeds the engine limit");
            return BM_ERR_RANGE;
        }

        // Working-set guard before any allocation: MPSGraph runs only when
        // the whole case still fits under the cap with it.
        uint32_t n_slots = 0u;
        size_t len[TVS_IO];
        int role[TVS_IO];
        tvs_layout(kind, dims, cells, &n_slots, len, role);
        uint64_t slot_b = 0u;
        for (uint32_t i = 0u; i < n_slots; i++) slot_b += len[i] * 4u;
        const tvs_bytes fp = tvs_footprint(kind, dims, cells, slot_b);
        const uint64_t base = fp.own + TVS_OVERHEAD;
        const int mpsg_kind = kind == TK_FLD;
        const int use_mpsg = mpsg_kind && base + fp.mpsg <= TVS_MAX_RAM;
        if (base > TVS_MAX_RAM) {
            snprintf(message, message_size,
                     "estimated working set %.2f GiB exceeds the 6 GiB cap",
                     (double)base / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        tvs_state *st = (tvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->n = n;
        st->n_gen = n_gen;
        st->A = A;
        st->steps = steps;
        st->grid = grid;
        st->cells = cells;
        fgeo_init(&st->fg, &grid);
        st->n_slots = n_slots;
        memcpy(st->len, len, sizeof len);
        memcpy(st->role, role, sizeof role);
        if (tvs_alloc(st) != BM_OK) {
            tvs_release(st);
            snprintf(message, message_size, "buffer allocation failed");
            return BM_ERR_MEMORY;
        }
        const uint64_t seed = TVS_SEED * 0x9E3779B97F4A7C15ull ^
                              ((uint64_t)kind << 56) ^
                              ((uint64_t)dims[0] << 24) ^
                              ((uint64_t)dims[1] << 12) ^ dims[2] ^
                              ((uint64_t)dims[3] << 40);
        tvs_fill(st, seed);
        tvs_params(st);
        if (is_sn(kind)) {
            uint32_t na = 0u;
            bm_transport_sn_quadrature(st->sp.order, st->dirs, &na);
        }
        for (uint32_t i = 0u; i < n_slots; i++) {
            if (role[i] == 2) {
                memcpy(st->init[i], st->b[i], len[i] * sizeof(float));
            }
            memcpy(st->o[i].contents, st->b[i], len[i] * sizeof(float));
        }
        const bm_transport_mode mode =
            (kind == TK_RAY || kind == TK_MC || kind == TK_SN_HET)
                ? BM_TRANSPORT_HETERO
                : BM_TRANSPORT_GPU;
        ms = bm_gpu_transport_create(BR(g_tvs_dev), BR(g_tvs_q), mode,
                                     &st->eng, message, message_size);
        if (ms != BM_OK) {
            tvs_release(st);
            return ms;
        }

        tvs_ref ref;
        memset(&ref, 0, sizeof ref);
        uint32_t fld_iters = 0u;
        ms = tvs_refs(st, &ref, kind == TK_KEFF ? st->init[2] : NULL,
                      &fld_iters);
        if (ms != BM_OK) {
            ref_free(&ref);
            tvs_release(st);
            snprintf(message, message_size, "reference failed: %s",
                     bm_status_str(ms));
            return ms;
        }

        bm_transport_info info;
        memset(&info, 0, sizeof info);
        tvs_reset(st, 1, TC_GCD);
        ms = run_ours(st, &info);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed: %s",
                     bm_status_str(ms));
            ref_free(&ref);
            tvs_release(st);
            return ms;
        }
        float *oo[TVS_IO];
        tvs_outs(st, 1, TC_GCD, oo);
        for (uint32_t k = 0u; k < n_slots; k++) {
            if (request->corrupt == VS_OURS && oo[k] != NULL) {
                oo[k][0] = NAN;
                break;
            }
        }
        tvs_verify(st, oo, &ref, &pair->check_pass[VS_OURS],
                   pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        if (use_mpsg) {
            ms = tvs_mpsg_setup(st);
            st->has_mpsg = ms == BM_OK;
            if (ms != BM_OK) {
                ref_free(&ref);
                tvs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return ms;
            }
        }

        tvs_cand cands[TVS_MAX_CANDS];
        int nc = 0;
        cands[nc++] = TC_GCD;
        if (kind == TK_RAY) cands[nc++] = TC_VFORCE;
        if (kind == TK_FLD) {
            cands[nc++] = TC_VDSP;
            cands[nc++] = TC_SPARSE;
        }
        if (st->has_mpsg) {
            cands[nc++] = TC_MPSG_L1;
            cands[nc++] = TC_MPSG_L0;
            cands[nc++] = TC_MPSG_EX_L1;
            cands[nc++] = TC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const tvs_cand c = cands[ci];
            tvs_reset(st, 0, c);
            const uint64_t v0 = bm_cpu_now_ns();
            const bm_status bs = run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo[TVS_IO];
                tvs_outs(st, 0, c, bo);
                for (uint32_t k = 0u; k < n_slots; k++) {
                    if (request->corrupt == VS_BASE && bo[k] != NULL) {
                        bo[k][0] = NAN;
                        break;
                    }
                }
                tvs_verify(st, bo, &ref, &c_pass, c_chk, sizeof c_chk);
            }
            double med = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                med = tvs_trial(st, c, verify_ns);
            }
            trials_add(pair, &tpos, tvs_cand_name(c), med);
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        if (mpsg_kind && !use_mpsg) {
            trials_add(pair, &tpos, "mpsg.skip.mem", INFINITY);
        }
        tvs_work(st, &ref, &info, pair);
        (void)fld_iters;
        ref_free(&ref);

        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 tvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);
        pair->calls = 1u;
        pair->state = st;
        pair->sample = tvs_sample;
        pair->release = tvs_release;
        return BM_OK;
    }
}
