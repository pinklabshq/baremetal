// SPDX-License-Identifier: Apache-2.0
//
// bm vs cases for the DG-SEM engine. Every hyperbolic and modal operator is
// written once as a tape of array operations over element fields, face
// traces and node pairs, then replayed by a double-precision reference, by
// zero-malloc 10-core GCD loops, by 10-core Accelerate (cblas_sgemm, vDSP,
// vForce), and as an MPSGraph. The SIPG solve races Kronecker-structured
// preconditioned conjugate gradients built from the 1D operators instead.
#ifndef DVS_KERNEL_PASS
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

#include <baremetal/dg.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define DVS_THREADS 10u
#define DVS_TRIAL_SAMPLES 3
#define DVS_TRIAL_WARM_NS 15000000ull
#define DVS_SPIN_TIMEOUT_NS 60000000000ull
#define DVS_MAX_RAM_BYTES (6ull << 30)
#define DVS_CHUNK_FLOATS 16384u
#define DVS_MAX_CHUNK 64u
#define DVS_SLOTS 4
#define DVS_COMPS 4u
#define DVS_PI 3.14159265358979323846264338327950288
#define DVS_TWO_PI 6.28318530717958647692528676655900577
#define DVS_SEED 145u

// Relative L2 bounds against the double reference.
#define DVS_TOL_VOLUME 1.0e-5
#define DVS_TOL_FILTER 1.0e-5
#define DVS_TOL_SENSOR 1.0e-5
#define DVS_TOL_ACOUSTIC 1.0e-5
#define DVS_TOL_EULER 1.0e-5
#define DVS_TOL_SIPG 1.0e-4

typedef enum dvs_kind {
    DK_VOLUME = 0,
    DK_FILTER,
    DK_SIPG,
    DK_ACOUSTIC,
    DK_EULER
} dvs_kind;

typedef enum dvs_cand {
    DC_GCD = 0,
    DC_VDSP,
    DC_MPSG_L1,
    DC_MPSG_L0,
    DC_MPSG_EX_L1,
    DC_MPSG_EX_L0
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

static inline int dvs_is_mpsg(dvs_cand c) { return c >= DC_MPSG_L1; }

static inline uint64_t dvs_sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double dvs_u01(uint64_t *s)
{
    return (double)(dvs_sm64(s) >> 11) * (1.0 / 9007199254740992.0);
}

static int dvs_cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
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

static inline float *dvs_f(id<MTLBuffer> b) { return (float *)b.contents; }

// Commits cb and spins on the shared event until the GPU signals it.
static bm_status dvs_wait(id<MTLCommandBuffer> cb)
{
    const uint64_t sig = ++g_dvs_sig;
    [cb encodeSignalEvent:g_dvs_ev value:sig];
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_dvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > DVS_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// ---------------------------------------------------------------------------
// GLL basis, Legendre transforms and the mesh layout, built independently of
// the engine.
// ---------------------------------------------------------------------------

enum { MAT_D = 0, MAT_VI, MAT_F, MAT_COUNT };
enum { PAT_GAM3 = 0, PAT_GAM3HI, PAT_COUNT };

typedef struct dvs_basis {
    uint32_t p, np, nn, nf;
    double x[8], w[8];
    double mat[MAT_COUNT][64]; // row-major [out][in]
    double pat[PAT_COUNT][512];
} dvs_basis;

typedef struct dvs_mesh {
    uint32_t E, nex, ney, nez;
    uint32_t p, np, nn, nf;
} dvs_mesh;

// P_n(x) and P_{n-1}(x).
static void dvs_leg(uint32_t n, double x, double *pn, double *pn1)
{
    if (n == 0u) {
        *pn = 1.0;
        *pn1 = 0.0;
        return;
    }
    double a = 1.0, b = x;
    for (uint32_t k = 1u; k < n; k++) {
        const double c = ((2.0 * k + 1.0) * x * b - (double)k * a) / (k + 1.0);
        a = b;
        b = c;
    }
    *pn = b;
    *pn1 = a;
}

static int dvs_invert(uint32_t n, const double *a, double *inv)
{
    double m[8][16];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            m[i][j] = a[i * n + j];
            m[i][n + j] = i == j ? 1.0 : 0.0;
        }
    }
    for (uint32_t c = 0u; c < n; c++) {
        uint32_t piv = c;
        for (uint32_t r = c + 1u; r < n; r++) {
            if (fabs(m[r][c]) > fabs(m[piv][c])) piv = r;
        }
        if (!(fabs(m[piv][c]) > 0.0)) return 0;
        if (piv != c) {
            for (uint32_t j = 0u; j < 2u * n; j++) {
                const double t = m[c][j];
                m[c][j] = m[piv][j];
                m[piv][j] = t;
            }
        }
        const double ip = 1.0 / m[c][c];
        for (uint32_t j = 0u; j < 2u * n; j++) m[c][j] *= ip;
        for (uint32_t r = 0u; r < n; r++) {
            if (r == c) continue;
            const double f = m[r][c];
            for (uint32_t j = 0u; j < 2u * n; j++) m[r][j] -= f * m[c][j];
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) inv[i * n + j] = m[i][n + j];
    }
    return 1;
}

// sig: the filter factor per Legendre mode (p + 1 values).
static int dvs_basis_build(dvs_basis *b, uint32_t p, const double *sig)
{
    memset(b, 0, sizeof *b);
    const uint32_t N = p, np = p + 1u;
    b->p = p;
    b->np = np;
    b->nn = np * np * np;
    b->nf = np * np;
    for (uint32_t i = 0u; i <= N; i++) {
        double x = -cos(DVS_PI * (double)i / (double)N), pn, pn1;
        for (int it = 0; it < 200; it++) {
            dvs_leg(N, x, &pn, &pn1);
            const double dx = (x * pn - pn1) / ((double)(N + 1u) * pn);
            x -= dx;
            if (fabs(dx) < 1.0e-16) break;
        }
        if (i == 0u) x = -1.0;
        if (i == N) x = 1.0;
        dvs_leg(N, x, &pn, &pn1);
        b->x[i] = x;
        b->w[i] = 2.0 / ((double)N * (double)(N + 1u) * pn * pn);
    }
    double *D = b->mat[MAT_D];
    for (uint32_t i = 0u; i < np; i++) {
        double pi, pj, t, s = 0.0;
        dvs_leg(N, b->x[i], &pi, &t);
        for (uint32_t j = 0u; j < np; j++) {
            if (j == i) continue;
            dvs_leg(N, b->x[j], &pj, &t);
            D[i * np + j] = (pi / pj) / (b->x[i] - b->x[j]);
            s += D[i * np + j];
        }
        D[i * np + i] = -s;
    }
    double V[64];
    for (uint32_t i = 0u; i < np; i++) {
        for (uint32_t k = 0u; k < np; k++) {
            double pk, t;
            dvs_leg(k, b->x[i], &pk, &t);
            V[i * np + k] = pk;
        }
    }
    if (!dvs_invert(np, V, b->mat[MAT_VI])) return 0;
    for (uint32_t i = 0u; i < np; i++) {
        for (uint32_t j = 0u; j < np; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < np; k++) {
                s += V[i * np + k] * (sig != NULL ? sig[k] : 1.0) *
                     b->mat[MAT_VI][k * np + j];
            }
            b->mat[MAT_F][i * np + j] = s;
        }
    }
    for (uint32_t k = 0u; k < np; k++) {
        for (uint32_t j = 0u; j < np; j++) {
            for (uint32_t i = 0u; i < np; i++) {
                const uint32_t n = (k * np + j) * np + i;
                const double g3 = 8.0 / ((2.0 * i + 1.0) * (2.0 * j + 1.0) *
                                         (2.0 * k + 1.0));
                b->pat[PAT_GAM3][n] = g3;
                b->pat[PAT_GAM3HI][n] = (i == N || j == N || k == N) ? g3 : 0.0;
            }
        }
    }
    return 1;
}

// Splits E elements into a near-cubic nex x ney x nez brick.
static void dvs_factor(uint32_t E, uint32_t *nex, uint32_t *ney, uint32_t *nez)
{
    uint32_t z = 1u, y = 1u;
    for (uint32_t d = 1u; (uint64_t)d * d * d <= E; d++) {
        if (E % d == 0u) z = d;
    }
    const uint32_t R = E / z;
    for (uint32_t d = 1u; (uint64_t)d * d <= R; d++) {
        if (R % d == 0u) y = d;
    }
    *nez = z;
    *ney = y;
    *nex = R / y;
}

// Reference-brick coordinates in [0, 1]^3 of node n of element e.
static void dvs_coords(const dvs_mesh *m, const dvs_basis *bs, uint32_t e,
                       uint32_t n, double *X)
{
    const uint32_t ex = e % m->nex, ey = (e / m->nex) % m->ney;
    const uint32_t ez = e / (m->nex * m->ney);
    const uint32_t i = n % m->np, j = (n / m->np) % m->np, k = n / m->nf;
    X[0] = ((double)ex + 0.5 * (bs->x[i] + 1.0)) / (double)m->nex;
    X[1] = ((double)ey + 0.5 * (bs->x[j] + 1.0)) / (double)m->ney;
    X[2] = ((double)ez + 0.5 * (bs->x[k] + 1.0)) / (double)m->nez;
}

static void dvs_par(size_t n, void (^fn)(size_t lo, size_t hi))
{
    if (n == 0u) return;
    dispatch_apply(DVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t w) {
                       const size_t lo = n * w / DVS_THREADS;
                       const size_t hi = n * (w + 1u) / DVS_THREADS;
                       if (hi > lo) fn(lo, hi);
                   });
}

// ---------------------------------------------------------------------------
// Tape
// ---------------------------------------------------------------------------

enum { VK_FIELD = 0, VK_FACE, VK_PAIR, VK_ELEM, VK_NONE };

// FIELD: [E][nodes]. FACE (axis a): [E][(p + 1)^2], the face between an
// element and its +a neighbour, nodes in natural order with a removed.
// PAIR (axis a): [E][nodes][p + 1], the partner node m on the a-line.
// ELEM: [E].
typedef enum dvs_opc {
    DO_IN = 0,  // field: component comp of input slot arg
    DO_INE,     // elem: component comp of input slot arg ([E][nc])
    DO_OUT,     // field into component comp of output slot arg
    DO_OUTE,    // elem into output slot arg
    DO_ADD,
    DO_SUB,
    DO_MUL,
    DO_DIV,
    DO_MAX,
    DO_ADDC,
    DO_MULC,
    DO_CDIV,    // imm / a
    DO_MAXC,
    DO_SQRT,
    DO_ABS,
    DO_NEG,
    DO_LOG10,
    DO_BCAST,   // elem -> field
    DO_ESUM,    // field -> elem
    DO_MULP,    // field times the per-node pattern arg
    DO_APPLY,   // matrix arg along the axis
    DO_EXPN,    // field -> pair: x_n
    DO_EXPM,    // field -> pair: x_m
    DO_CONTRACT, // pair -> field: sum_m 2 D[n_a][m] y[n][m]
    DO_TRHI,    // field -> face: own high-face trace
    DO_TRLO,    // field -> face: the +a neighbour's low-face trace
    DO_LIFTHI,  // field + face added on the high face
    DO_LIFTLO   // field + the -a neighbour's face added on the low face
} dvs_opc;

typedef struct dvs_op {
    int32_t a, b;
    float imm;
    uint8_t opc, kind, axis, arg, comp;
} dvs_op;

typedef struct dvs_tape {
    dvs_op *ops;
    int32_t n, cap;
    int fail;
    int n_in, n_out;
    uint8_t in_nc[DVS_SLOTS], in_elem[DVS_SLOTS];
    uint8_t out_nc[DVS_SLOTS], out_elem[DVS_SLOTS];
} dvs_tape;

static void tp_free(dvs_tape *t)
{
    free(t->ops);
    t->ops = NULL;
    t->n = t->cap = 0;
}

static int32_t tp_push(dvs_tape *t, int opc, int kind, int axis, int32_t a,
                       int32_t b, float imm, int arg, int comp)
{
    if (t->fail) return 0;
    if (t->n == t->cap) {
        const int32_t cap = t->cap > 0 ? t->cap * 2 : 1024;
        dvs_op *o = (dvs_op *)realloc(t->ops, (size_t)cap * sizeof *o);
        if (o == NULL) {
            t->fail = 1;
            return 0;
        }
        t->ops = o;
        t->cap = cap;
    }
    dvs_op *o = &t->ops[t->n];
    o->a = a;
    o->b = b;
    o->imm = imm;
    o->opc = (uint8_t)opc;
    o->kind = (uint8_t)kind;
    o->axis = (uint8_t)axis;
    o->arg = (uint8_t)arg;
    o->comp = (uint8_t)comp;
    return t->n++;
}

static int tp_kind(const dvs_tape *t, int32_t v, int *axis)
{
    if (t->fail || v < 0 || v >= t->n) return VK_NONE;
    *axis = t->ops[v].axis;
    return t->ops[v].kind;
}

static int32_t tp_in(dvs_tape *t, int slot, int comp)
{
    return tp_push(t, DO_IN, VK_FIELD, 0, -1, -1, 0.0f, slot, comp);
}

static int32_t tp_ine(dvs_tape *t, int slot, int comp)
{
    return tp_push(t, DO_INE, VK_ELEM, 0, -1, -1, 0.0f, slot, comp);
}

static void tp_out(dvs_tape *t, int opc, int32_t x, int slot, int comp)
{
    int ax = 0;
    const int need = opc == DO_OUT ? VK_FIELD : VK_ELEM;
    if (tp_kind(t, x, &ax) != need) {
        t->fail = 1;
        return;
    }
    (void)tp_push(t, opc, VK_NONE, 0, x, -1, 0.0f, slot, comp);
}

static int32_t tp_bin(dvs_tape *t, int opc, int32_t a, int32_t b)
{
    int xa = 0, xb = 0;
    const int ka = tp_kind(t, a, &xa), kb = tp_kind(t, b, &xb);
    if (ka == VK_NONE || ka != kb ||
        ((ka == VK_FACE || ka == VK_PAIR) && xa != xb)) {
        t->fail = 1;
        return 0;
    }
    return tp_push(t, opc, ka, xa, a, b, 0.0f, 0, 0);
}

static int32_t tp_imm(dvs_tape *t, int opc, int32_t a, float c)
{
    int xa = 0;
    const int ka = tp_kind(t, a, &xa);
    if (ka == VK_NONE) {
        t->fail = 1;
        return 0;
    }
    return tp_push(t, opc, ka, xa, a, -1, c, 0, 0);
}

static int32_t tp_conv(dvs_tape *t, int opc, int need, int out_kind,
                       int axis, int32_t a, int arg)
{
    int xa = 0;
    const int ka = tp_kind(t, a, &xa);
    if (ka != need || (need == VK_PAIR && xa != axis)) {
        t->fail = 1;
        return 0;
    }
    return tp_push(t, opc, out_kind, axis, a, -1, 0.0f, arg, 0);
}

static int32_t tp_lift(dvs_tape *t, int opc, int axis, int32_t f, int32_t g)
{
    int xf = 0, xg = 0;
    if (tp_kind(t, f, &xf) != VK_FIELD || tp_kind(t, g, &xg) != VK_FACE ||
        xg != axis) {
        t->fail = 1;
        return 0;
    }
    return tp_push(t, opc, VK_FIELD, axis, f, g, 0.0f, 0, 0);
}

#define TADD(x, y) tp_bin(T, DO_ADD, (x), (y))
#define TSUB(x, y) tp_bin(T, DO_SUB, (x), (y))
#define TMUL(x, y) tp_bin(T, DO_MUL, (x), (y))
#define TDIV(x, y) tp_bin(T, DO_DIV, (x), (y))
#define TVMAX(x, y) tp_bin(T, DO_MAX, (x), (y))
#define TADDC(x, c) tp_imm(T, DO_ADDC, (x), (float)(c))
#define TMULC(x, c) tp_imm(T, DO_MULC, (x), (float)(c))
#define TCDIV(c, x) tp_imm(T, DO_CDIV, (x), (float)(c))
#define TMAXC(x, c) tp_imm(T, DO_MAXC, (x), (float)(c))
#define TSQRT(x) tp_imm(T, DO_SQRT, (x), 0.0f)
#define TABS(x) tp_imm(T, DO_ABS, (x), 0.0f)
#define TNEG(x) tp_imm(T, DO_NEG, (x), 0.0f)
#define TLOG10(x) tp_imm(T, DO_LOG10, (x), 0.0f)
#define TAPPLY(mt, ax, x) tp_conv(T, DO_APPLY, VK_FIELD, VK_FIELD, (ax), (x), (mt))
#define TEXPN(ax, x) tp_conv(T, DO_EXPN, VK_FIELD, VK_PAIR, (ax), (x), 0)
#define TEXPM(ax, x) tp_conv(T, DO_EXPM, VK_FIELD, VK_PAIR, (ax), (x), 0)
#define TCONTRACT(ax, x) tp_conv(T, DO_CONTRACT, VK_PAIR, VK_FIELD, (ax), (x), 0)
#define TTRHI(ax, x) tp_conv(T, DO_TRHI, VK_FIELD, VK_FACE, (ax), (x), 0)
#define TTRLO(ax, x) tp_conv(T, DO_TRLO, VK_FIELD, VK_FACE, (ax), (x), 0)
#define TBCAST(x) tp_conv(T, DO_BCAST, VK_ELEM, VK_FIELD, 0, (x), 0)
#define TESUM(x) tp_conv(T, DO_ESUM, VK_FIELD, VK_ELEM, 0, (x), 0)
#define TMULP(x, pt) tp_conv(T, DO_MULP, VK_FIELD, VK_FIELD, 0, (x), (pt))
#define TLIFTHI(ax, f, g) tp_lift(T, DO_LIFTHI, (ax), (f), (g))
#define TLIFTLO(ax, f, g) tp_lift(T, DO_LIFTLO, (ax), (f), (g))

// r = -(1 / J) sum_a D_a ((J a^a . v) u) per component.
static void tp_build_volume(dvs_tape *T, uint32_t nc, const float *vel)
{
    T->n_in = 2;
    T->in_nc[0] = (uint8_t)nc;
    T->in_nc[1] = 10u;
    T->n_out = 1;
    T->out_nc[0] = (uint8_t)nc;
    int32_t g[10], cv[3];
    for (int r = 0; r < 10; r++) g[r] = tp_in(T, 1, r);
    const int32_t ij = TCDIV(1.0f, g[9]);
    for (int a = 0; a < 3; a++) {
        cv[a] = TADD(TADD(TMULC(g[3 * a], vel[0]), TMULC(g[3 * a + 1], vel[1])),
                     TMULC(g[3 * a + 2], vel[2]));
    }
    for (uint32_t c = 0u; c < nc; c++) {
        const int32_t u = tp_in(T, 0, (int)c);
        int32_t s = TAPPLY(MAT_D, 0, TMUL(cv[0], u));
        s = TADD(s, TAPPLY(MAT_D, 1, TMUL(cv[1], u)));
        s = TADD(s, TAPPLY(MAT_D, 2, TMUL(cv[2], u)));
        tp_out(T, DO_OUT, TMUL(TNEG(s), ij), 0, (int)c);
    }
}

// u_out = (F x F x F) u with F = V diag(sigma) V^-1, and the Persson-Peraire
// indicator of component sc from its Legendre modes.
static void tp_build_filter(dvs_tape *T, uint32_t nc, uint32_t sc)
{
    T->n_in = 1;
    T->in_nc[0] = (uint8_t)nc;
    T->n_out = 2;
    T->out_nc[0] = (uint8_t)nc;
    T->out_nc[1] = 1u;
    T->out_elem[1] = 1u;
    for (uint32_t c = 0u; c < nc; c++) {
        const int32_t u = tp_in(T, 0, (int)c);
        const int32_t y = TAPPLY(MAT_F, 2, TAPPLY(MAT_F, 1, TAPPLY(MAT_F, 0, u)));
        tp_out(T, DO_OUT, y, 0, (int)c);
        if (c != sc) continue;
        const int32_t h = TAPPLY(MAT_VI, 2, TAPPLY(MAT_VI, 1, TAPPLY(MAT_VI, 0, u)));
        const int32_t q = TMUL(h, h);
        const int32_t tot = TESUM(TMULP(q, PAT_GAM3));
        const int32_t hi = TESUM(TMULP(q, PAT_GAM3HI));
        const int32_t ratio = TDIV(hi, TMAXC(tot, FLT_MIN));
        const float floor_ratio = powf(10.0f, BM_DG_SENSOR_FLOOR);
        tp_out(T, DO_OUTE, TLOG10(TMAXC(ratio, floor_ratio)), 1, 0);
    }
}

typedef struct ac_in {
    int32_t g[10], ij, kf, zf, irf;
    float iw;
} ac_in;

// The acoustic right-hand side with exact-Riemann (upwind) face fluxes on a
// periodic brick.
static void tp_ac_rhs(dvs_tape *T, const ac_in *ci, const int32_t *q,
                      int32_t *L)
{
    const int32_t *g = ci->g;
    int32_t f[3];
    for (int a = 0; a < 3; a++) {
        f[a] = TMUL(ci->kf, TADD(TADD(TMUL(g[3 * a], q[1]), TMUL(g[3 * a + 1], q[2])),
                                 TMUL(g[3 * a + 2], q[3])));
    }
    L[0] = TNEG(TADD(TADD(TAPPLY(MAT_D, 0, f[0]), TAPPLY(MAT_D, 1, f[1])),
                     TAPPLY(MAT_D, 2, f[2])));
    const int32_t pir = TMUL(q[0], ci->irf);
    for (int c = 0; c < 3; c++) {
        for (int a = 0; a < 3; a++) f[a] = TMUL(pir, g[3 * a + c]);
        L[1 + c] = TNEG(TADD(TADD(TAPPLY(MAT_D, 0, f[0]), TAPPLY(MAT_D, 1, f[1])),
                             TAPPLY(MAT_D, 2, f[2])));
    }
    for (int a = 0; a < 3; a++) {
        int32_t N[3], nh[3];
        for (int b = 0; b < 3; b++) {
            N[b] = TMULC(TADD(TTRHI(a, g[3 * a + b]), TTRLO(a, g[3 * a + b])), 0.5f);
        }
        const int32_t sm = TSQRT(TADD(TADD(TMUL(N[0], N[0]), TMUL(N[1], N[1])),
                                      TMUL(N[2], N[2])));
        for (int b = 0; b < 3; b++) nh[b] = TDIV(N[b], sm);
        const int32_t pl = TTRHI(a, q[0]), pr = TTRLO(a, q[0]);
        const int32_t vnl =
            TADD(TADD(TMUL(TTRHI(a, q[1]), nh[0]), TMUL(TTRHI(a, q[2]), nh[1])),
                 TMUL(TTRHI(a, q[3]), nh[2]));
        const int32_t vnr =
            TADD(TADD(TMUL(TTRLO(a, q[1]), nh[0]), TMUL(TTRLO(a, q[2]), nh[1])),
                 TMUL(TTRLO(a, q[3]), nh[2]));
        const int32_t zl = TTRHI(a, ci->zf), zr = TTRLO(a, ci->zf);
        const int32_t kl = TTRHI(a, ci->kf), kr = TTRLO(a, ci->kf);
        const int32_t il = TTRHI(a, ci->irf), ir = TTRLO(a, ci->irf);
        const int32_t iz = TCDIV(1.0f, TADD(zl, zr));
        const int32_t ps = TMUL(TADD(TADD(TMUL(zr, pl), TMUL(zl, pr)),
                                     TMUL(TMUL(zl, zr), TSUB(vnl, vnr))),
                                iz);
        const int32_t vs =
            TMUL(TSUB(TADD(TADD(TMUL(zl, vnl), TMUL(zr, vnr)), pl), pr), iz);
        const int32_t fac = TMULC(sm, ci->iw);
        L[0] = TLIFTHI(a, L[0], TNEG(TMUL(TMUL(fac, kl), TSUB(vs, vnl))));
        L[0] = TLIFTLO(a, L[0], TNEG(TMUL(TMUL(fac, kr), TSUB(vnr, vs))));
        const int32_t dl = TMUL(TMUL(fac, il), TSUB(ps, pl));
        const int32_t dr = TMUL(TMUL(fac, ir), TSUB(ps, pr));
        for (int b = 0; b < 3; b++) {
            L[1 + b] = TLIFTHI(a, L[1 + b], TNEG(TMUL(dl, nh[b])));
            L[1 + b] = TLIFTLO(a, L[1 + b], TMUL(dr, nh[b]));
        }
    }
    for (int c = 0; c < 4; c++) L[c] = TMUL(L[c], ci->ij);
}

static const double g_dvs_rk4a[5] = {
    0.0, -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0, -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0};
static const double g_dvs_rk4b[5] = {
    1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0, 3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};

// One five-stage low-storage RK4 step of the acoustic system.
static void tp_build_acoustic(dvs_tape *T, float dt, float iw)
{
    T->n_in = 3;
    T->in_nc[0] = 4u;
    T->in_nc[1] = 2u;
    T->in_elem[1] = 1u;
    T->in_nc[2] = 10u;
    T->n_out = 1;
    T->out_nc[0] = 4u;
    ac_in ci;
    for (int r = 0; r < 10; r++) ci.g[r] = tp_in(T, 2, r);
    ci.ij = TCDIV(1.0f, ci.g[9]);
    const int32_t rho = tp_ine(T, 1, 0), cs = tp_ine(T, 1, 1);
    ci.kf = TBCAST(TMUL(TMUL(rho, cs), cs));
    ci.zf = TBCAST(TMUL(rho, cs));
    ci.irf = TBCAST(TCDIV(1.0f, rho));
    ci.iw = iw;
    int32_t q[4], res[4] = {0, 0, 0, 0}, L[4];
    for (int c = 0; c < 4; c++) q[c] = tp_in(T, 0, c);
    for (int k = 0; k < 5; k++) {
        tp_ac_rhs(T, &ci, q, L);
        for (int c = 0; c < 4; c++) {
            res[c] = k == 0 ? TMULC(L[c], dt)
                            : TADD(TMULC(res[c], (float)g_dvs_rk4a[k]), TMULC(L[c], dt));
            q[c] = TADD(q[c], TMULC(res[c], (float)g_dvs_rk4b[k]));
        }
    }
    for (int c = 0; c < 4; c++) tp_out(T, DO_OUT, q[c], 0, c);
}

typedef struct tprim {
    int32_t u[5], v[3], p, x;
} tprim;

static void tp_prim(dvs_tape *T, const int32_t *u, float gm1, int want_x,
                    tprim *s)
{
    for (int c = 0; c < 5; c++) s->u[c] = u[c];
    const int32_t ir = TCDIV(1.0f, u[0]);
    for (int b = 0; b < 3; b++) s->v[b] = TMUL(u[1 + b], ir);
    const int32_t ke = TADD(TADD(TMUL(u[1], s->v[0]), TMUL(u[2], s->v[1])),
                            TMUL(u[3], s->v[2]));
    s->p = TMULC(TSUB(u[4], TMULC(ke, 0.5f)), gm1);
    s->x = want_x ? TMUL(TADD(u[4], s->p), ir) : -1;
}

static void tp_eflux(dvs_tape *T, const tprim *s, const int32_t *N,
                     int32_t *vn, int32_t *f)
{
    *vn = TADD(TADD(TMUL(s->v[0], N[0]), TMUL(s->v[1], N[1])), TMUL(s->v[2], N[2]));
    f[0] = TMUL(s->u[0], *vn);
    for (int b = 0; b < 3; b++) {
        f[1 + b] = TADD(TMUL(s->u[1 + b], *vn), TMUL(s->p, N[b]));
    }
    f[4] = TMUL(TADD(s->u[4], s->p), *vn);
}

static int32_t tp_avg(dvs_tape *T, int a, int32_t x)
{
    return TMULC(TADD(TEXPN(a, x), TEXPM(a, x)), 0.5f);
}

// The Euler right-hand side: Pirozzoli two-point volume fluxes by flux
// differencing and Rusanov face fluxes on a periodic brick.
static void tp_eu_rhs(dvs_tape *T, const int32_t *g, int32_t ij,
                      const int32_t *U, float gamma, float iw, int32_t *L)
{
    const float gm1 = gamma - 1.0f;
    tprim s;
    tp_prim(T, U, gm1, 1, &s);
    for (int a = 0; a < 3; a++) {
        int32_t vb[3], Nb[3], f[5];
        const int32_t rb = tp_avg(T, a, s.u[0]), pb = tp_avg(T, a, s.p);
        const int32_t xb = tp_avg(T, a, s.x);
        for (int b = 0; b < 3; b++) {
            vb[b] = tp_avg(T, a, s.v[b]);
            Nb[b] = tp_avg(T, a, g[3 * a + b]);
        }
        const int32_t vN = TADD(TADD(TMUL(vb[0], Nb[0]), TMUL(vb[1], Nb[1])),
                                TMUL(vb[2], Nb[2]));
        const int32_t mf = TMUL(rb, vN);
        f[0] = mf;
        for (int k = 0; k < 3; k++) f[1 + k] = TADD(TMUL(mf, vb[k]), TMUL(pb, Nb[k]));
        f[4] = TMUL(mf, xb);
        for (int c = 0; c < 5; c++) {
            const int32_t dc = TCONTRACT(a, f[c]);
            L[c] = a == 0 ? TNEG(dc) : TSUB(L[c], dc);
        }
    }
    for (int a = 0; a < 3; a++) {
        int32_t ul[5], ur[5], N[3], fl[5], fr[5], vl, vr;
        for (int c = 0; c < 5; c++) {
            ul[c] = TTRHI(a, U[c]);
            ur[c] = TTRLO(a, U[c]);
        }
        tprim sl, sr;
        tp_prim(T, ul, gm1, 0, &sl);
        tp_prim(T, ur, gm1, 0, &sr);
        for (int b = 0; b < 3; b++) {
            N[b] = TMULC(TADD(TTRHI(a, g[3 * a + b]), TTRLO(a, g[3 * a + b])), 0.5f);
        }
        tp_eflux(T, &sl, N, &vl, fl);
        tp_eflux(T, &sr, N, &vr, fr);
        const int32_t sm = TSQRT(TADD(TADD(TMUL(N[0], N[0]), TMUL(N[1], N[1])),
                                      TMUL(N[2], N[2])));
        const int32_t cl = TMUL(TSQRT(TDIV(TMULC(sl.p, gamma), ul[0])), sm);
        const int32_t cr = TMUL(TSQRT(TDIV(TMULC(sr.p, gamma), ur[0])), sm);
        const int32_t lam = TVMAX(TADD(TABS(vl), cl), TADD(TABS(vr), cr));
        const int32_t hl = TMULC(lam, 0.5f);
        for (int c = 0; c < 5; c++) {
            const int32_t fs = TSUB(TMULC(TADD(fl[c], fr[c]), 0.5f),
                                    TMUL(hl, TSUB(ur[c], ul[c])));
            L[c] = TLIFTHI(a, L[c], TMULC(TSUB(fs, fl[c]), -iw));
            L[c] = TLIFTLO(a, L[c], TMULC(TSUB(fs, fr[c]), iw));
        }
    }
    for (int c = 0; c < 5; c++) L[c] = TMUL(L[c], ij);
}

// One SSP-RK3 (Shu-Osher) step of the Euler equations.
static void tp_build_euler(dvs_tape *T, float gamma, float dt, float iw)
{
    T->n_in = 2;
    T->in_nc[0] = 5u;
    T->in_nc[1] = 10u;
    T->n_out = 1;
    T->out_nc[0] = 5u;
    int32_t g[10], u0[5], u1[5], u2[5], L[5];
    for (int r = 0; r < 10; r++) g[r] = tp_in(T, 1, r);
    const int32_t ij = TCDIV(1.0f, g[9]);
    for (int c = 0; c < 5; c++) u0[c] = tp_in(T, 0, c);
    tp_eu_rhs(T, g, ij, u0, gamma, iw, L);
    for (int c = 0; c < 5; c++) u1[c] = TADD(u0[c], TMULC(L[c], dt));
    tp_eu_rhs(T, g, ij, u1, gamma, iw, L);
    for (int c = 0; c < 5; c++) {
        const int32_t y = TADD(u1[c], TMULC(L[c], dt));
        u2[c] = TADD(TMULC(u0[c], 0.75f), TMULC(y, 0.25f));
    }
    tp_eu_rhs(T, g, ij, u2, gamma, iw, L);
    for (int c = 0; c < 5; c++) {
        const int32_t y = TADD(u2[c], TMULC(L[c], dt));
        tp_out(T, DO_OUT, TADD(TMULC(u0[c], 1.0f / 3.0f), TMULC(y, 2.0f / 3.0f)),
               0, c);
    }
}

// ---------------------------------------------------------------------------
// CPU replay: ops grouped into phases separated wherever an op reads another
// element's value, each phase run chunk by chunk over elements on 10
// threads. Values used across phases or across elements live in full
// arrays; all others live in a per-thread chunk arena reused by liveness.
// ---------------------------------------------------------------------------

static size_t vk_elems(const dvs_mesh *m, int kind)
{
    switch (kind) {
    case VK_FIELD: return m->nn;
    case VK_FACE: return m->nf;
    case VK_PAIR: return (size_t)m->nn * m->np;
    case VK_ELEM: return 1u;
    default: return 0u;
    }
}

typedef struct dvs_exec {
    const dvs_tape *t;
    dvs_mesh m;
    int dbl;
    size_t es;
    uint32_t C, nchunks;
    int32_t *phase, *last, *slot;
    uint8_t *glob;
    int maxphase;
    int32_t *ph_start, *ph_ops;
    int nslots;
    size_t slot_elems;
    size_t bytes;
    void **gbuf;
    void *arena;
    const void *in[DVS_SLOTS];
    void *out[DVS_SLOTS];
    int32_t *nbp[3], *nbm[3];
    uint16_t fhi[3][64], flo[3][64];
    float fm[MAT_COUNT][64];
    double dm[MAT_COUNT][64];
    float fp[PAT_COUNT][512];
    double dp[PAT_COUNT][512];
    float fc[3][4096];
    double dc[3][4096];
    // Accelerate replay
    float *kr[MAT_COUNT][3];
    vDSP_Length *mp_expn, *mp_expm[3], *mp_trhi[3], *mp_trlo[3], *mp_lift[3];
    vDSP_Length *mp_bcast;
    float *rp_pat[PAT_COUNT], *rp_con[3], *ones, *vtmp;
} dvs_exec;

static void exec_free(dvs_exec *x)
{
    if (x == NULL) return;
    if (x->gbuf != NULL) {
        for (int32_t i = 0; i < x->t->n; i++) free(x->gbuf[i]);
        free(x->gbuf);
    }
    free(x->phase);
    free(x->last);
    free(x->slot);
    free(x->glob);
    free(x->ph_start);
    free(x->ph_ops);
    free(x->arena);
    for (int a = 0; a < 3; a++) {
        free(x->nbp[a]);
        free(x->nbm[a]);
        free(x->mp_expm[a]);
        free(x->mp_trhi[a]);
        free(x->mp_trlo[a]);
        free(x->mp_lift[a]);
        free(x->rp_con[a]);
        for (int k = 0; k < MAT_COUNT; k++) free(x->kr[k][a]);
    }
    for (int k = 0; k < PAT_COUNT; k++) free(x->rp_pat[k]);
    free(x->mp_expn);
    free(x->mp_bcast);
    free(x->ones);
    free(x->vtmp);
    free(x);
}

// Whether op o reads operand which (0: a, 1: b) of another element.
static inline int dvs_cross(const dvs_op *o, int which)
{
    return (o->opc == DO_TRLO && which == 0) || (o->opc == DO_LIFTLO && which == 1);
}

// Phases, liveness and storage sizes; allocates nothing large.
static dvs_exec *exec_plan(const dvs_tape *t, const dvs_mesh *m, int dbl)
{
    dvs_exec *x = (dvs_exec *)calloc(1u, sizeof *x);
    if (x == NULL) return NULL;
    x->t = t;
    x->m = *m;
    x->dbl = dbl;
    x->es = dbl ? sizeof(double) : sizeof(float);
    const int32_t n = t->n;
    const size_t nz = (size_t)(n > 0 ? n : 1);
    x->phase = (int32_t *)calloc(nz, sizeof(int32_t));
    x->last = (int32_t *)calloc(nz, sizeof(int32_t));
    x->slot = (int32_t *)calloc(nz, sizeof(int32_t));
    x->glob = (uint8_t *)calloc(nz, 1u);
    x->ph_ops = (int32_t *)calloc(nz, sizeof(int32_t));
    uint8_t *live = (uint8_t *)calloc(nz, 1u);
    int32_t *freel = (int32_t *)calloc(nz, sizeof(int32_t));
    if (!x->phase || !x->last || !x->slot || !x->glob || !x->ph_ops || !live ||
        !freel) {
        free(live);
        free(freel);
        exec_free(x);
        return NULL;
    }
    for (int32_t i = n - 1; i >= 0; i--) {
        const dvs_op *o = &t->ops[i];
        if (o->opc == DO_OUT || o->opc == DO_OUTE) live[i] = 1u;
        if (!live[i]) continue;
        if (o->a >= 0) live[o->a] = 1u;
        if (o->b >= 0) live[o->b] = 1u;
    }
    x->maxphase = 0;
    for (int32_t i = 0; i < n; i++) {
        const dvs_op *o = &t->ops[i];
        x->last[i] = -1;
        x->slot[i] = -1;
        if (!live[i]) {
            x->phase[i] = -1;
            continue;
        }
        int32_t ph = 0;
        for (int w = 0; w < 2; w++) {
            const int32_t v = w ? o->b : o->a;
            if (v < 0) continue;
            const int32_t q = x->phase[v] + dvs_cross(o, w);
            if (q > ph) ph = q;
        }
        x->phase[i] = ph;
        if (ph > x->maxphase) x->maxphase = ph;
    }
    for (int32_t i = 0; i < n; i++) {
        if (!live[i]) continue;
        const dvs_op *o = &t->ops[i];
        for (int w = 0; w < 2; w++) {
            const int32_t v = w ? o->b : o->a;
            if (v < 0) continue;
            x->last[v] = i;
            if (x->phase[v] < x->phase[i] || dvs_cross(o, w)) x->glob[v] = 1u;
        }
    }
    int nslots = 0;
    for (int32_t ph = 0; ph <= x->maxphase; ph++) {
        int32_t nfree = 0, next = 0;
        for (int32_t i = 0; i < n; i++) {
            if (x->phase[i] != ph) continue;
            const dvs_op *o = &t->ops[i];
            if (o->kind != VK_NONE && !x->glob[i]) {
                x->slot[i] = nfree > 0 ? freel[--nfree] : next++;
            }
            for (int w = 0; w < 2; w++) {
                const int32_t v = w ? o->b : o->a;
                if (v < 0 || x->glob[v] || (w == 1 && o->b == o->a)) continue;
                if (x->last[v] == i) freel[nfree++] = x->slot[v];
            }
        }
        if (next > nslots) nslots = next;
    }
    x->nslots = nslots;
    x->ph_start = (int32_t *)calloc((size_t)x->maxphase + 2u, sizeof(int32_t));
    if (x->ph_start == NULL) {
        free(live);
        free(freel);
        exec_free(x);
        return NULL;
    }
    int32_t k = 0;
    for (int32_t ph = 0; ph <= x->maxphase; ph++) {
        x->ph_start[ph] = k;
        for (int32_t i = 0; i < n; i++) {
            if (x->phase[i] == ph) x->ph_ops[k++] = i;
        }
    }
    x->ph_start[x->maxphase + 1] = k;
    uint32_t C = DVS_CHUNK_FLOATS / (m->nn * m->np);
    if (C < 1u) C = 1u;
    if (C > DVS_MAX_CHUNK) C = DVS_MAX_CHUNK;
    if (C > m->E) C = m->E;
    x->C = C;
    x->nchunks = (m->E + C - 1u) / C;
    x->slot_elems = (size_t)C * m->nn * m->np;
    size_t bytes = (size_t)DVS_THREADS * (size_t)nslots * x->slot_elems * x->es;
    for (int32_t i = 0; i < n; i++) {
        if (x->glob[i]) bytes += (size_t)m->E * vk_elems(m, t->ops[i].kind) * x->es;
    }
    x->bytes = bytes;
    free(live);
    free(freel);
    return x;
}

static inline uint32_t dvs_fnode(uint32_t np, int a, uint32_t idx, uint32_t t)
{
    const uint32_t nf = np * np;
    if (a == 0) return t * np + idx;
    if (a == 1) return (t / np) * nf + idx * np + (t % np);
    return idx * nf + t;
}

static int exec_alloc(dvs_exec *x, const dvs_basis *bs)
{
    const dvs_mesh *m = &x->m;
    const dvs_tape *t = x->t;
    const uint32_t np = m->np, nn = m->nn, nf = m->nf, P = np - 1u;
    x->gbuf = (void **)calloc((size_t)(t->n > 0 ? t->n : 1), sizeof(void *));
    if (x->gbuf == NULL) return 0;
    for (int32_t i = 0; i < t->n; i++) {
        if (!x->glob[i]) continue;
        const size_t len = (size_t)m->E * vk_elems(m, t->ops[i].kind);
        x->gbuf[i] = malloc((len > 0u ? len : 1u) * x->es);
        if (x->gbuf[i] == NULL) return 0;
    }
    if (x->nslots > 0) {
        x->arena = malloc((size_t)DVS_THREADS * (size_t)x->nslots * x->slot_elems * x->es);
        if (x->arena == NULL) return 0;
    }
    for (int a = 0; a < 3; a++) {
        x->nbp[a] = (int32_t *)malloc((size_t)m->E * sizeof(int32_t));
        x->nbm[a] = (int32_t *)malloc((size_t)m->E * sizeof(int32_t));
        if (x->nbp[a] == NULL || x->nbm[a] == NULL) return 0;
    }
    const uint32_t ne[3] = {m->nex, m->ney, m->nez};
    for (uint32_t e = 0u; e < m->E; e++) {
        const uint32_t c[3] = {e % m->nex, (e / m->nex) % m->ney, e / (m->nex * m->ney)};
        for (int a = 0; a < 3; a++) {
            uint32_t cp[3] = {c[0], c[1], c[2]}, cm[3] = {c[0], c[1], c[2]};
            cp[a] = (c[a] + 1u) % ne[a];
            cm[a] = (c[a] + ne[a] - 1u) % ne[a];
            x->nbp[a][e] = (int32_t)((cp[2] * m->ney + cp[1]) * m->nex + cp[0]);
            x->nbm[a][e] = (int32_t)((cm[2] * m->ney + cm[1]) * m->nex + cm[0]);
        }
    }
    for (int a = 0; a < 3; a++) {
        for (uint32_t s = 0u; s < nf; s++) {
            x->fhi[a][s] = (uint16_t)dvs_fnode(np, a, P, s);
            x->flo[a][s] = (uint16_t)dvs_fnode(np, a, 0u, s);
        }
    }
    for (int k = 0; k < MAT_COUNT; k++) {
        for (uint32_t i = 0u; i < np * np; i++) {
            x->dm[k][i] = bs->mat[k][i];
            x->fm[k][i] = (float)bs->mat[k][i];
        }
    }
    for (int k = 0; k < PAT_COUNT; k++) {
        for (uint32_t i = 0u; i < nn; i++) {
            x->dp[k][i] = bs->pat[k][i];
            x->fp[k][i] = (float)bs->pat[k][i];
        }
    }
    for (int a = 0; a < 3; a++) {
        const uint32_t st = a == 0 ? 1u : (a == 1 ? np : nf);
        for (uint32_t n = 0u; n < nn; n++) {
            const uint32_t ia = (n / st) % np;
            for (uint32_t q = 0u; q < np; q++) {
                const double v = 2.0 * bs->mat[MAT_D][ia * np + q];
                x->dc[a][n * np + q] = v;
                x->fc[a][n * np + q] = (float)v;
            }
        }
    }
    return 1;
}

// Index maps and repeated patterns for the Accelerate replay (vDSP_vgathr
// takes 1-based indices).
static int exec_vdsp_init(dvs_exec *x)
{
    const dvs_mesh *m = &x->m;
    const uint32_t np = m->np, nn = m->nn, nf = m->nf, C = x->C, E = m->E;
    const size_t npair = (size_t)C * nn * np;
    x->mp_expn = (vDSP_Length *)malloc(npair * sizeof(vDSP_Length));
    x->mp_bcast = (vDSP_Length *)malloc((size_t)C * nn * sizeof(vDSP_Length));
    x->ones = (float *)malloc(512u * sizeof(float));
    x->vtmp = (float *)malloc((size_t)DVS_THREADS * x->slot_elems * sizeof(float));
    if (!x->mp_expn || !x->mp_bcast || !x->ones || !x->vtmp) return 0;
    for (uint32_t i = 0u; i < 512u; i++) x->ones[i] = 1.0f;
    for (uint32_t e = 0u; e < C; e++) {
        for (uint32_t n = 0u; n < nn; n++) {
            x->mp_bcast[(size_t)e * nn + n] = (vDSP_Length)e + 1u;
            for (uint32_t q = 0u; q < np; q++) {
                x->mp_expn[((size_t)e * nn + n) * np + q] = (vDSP_Length)e * nn + n + 1u;
            }
        }
    }
    for (int k = 0; k < PAT_COUNT; k++) {
        x->rp_pat[k] = (float *)malloc((size_t)C * nn * sizeof(float));
        if (x->rp_pat[k] == NULL) return 0;
        for (uint32_t e = 0u; e < C; e++) {
            memcpy(x->rp_pat[k] + (size_t)e * nn, x->fp[k], nn * sizeof(float));
        }
    }
    for (int a = 0; a < 3; a++) {
        const uint32_t st = a == 0 ? 1u : (a == 1 ? np : nf);
        const uint32_t K = a == 0 ? np : (a == 1 ? nf : nn);
        x->mp_expm[a] = (vDSP_Length *)malloc(npair * sizeof(vDSP_Length));
        x->mp_trhi[a] = (vDSP_Length *)malloc((size_t)C * nf * sizeof(vDSP_Length));
        x->mp_trlo[a] = (vDSP_Length *)malloc((size_t)E * nf * sizeof(vDSP_Length));
        x->mp_lift[a] = (vDSP_Length *)malloc((size_t)E * nf * sizeof(vDSP_Length));
        x->rp_con[a] = (float *)malloc(npair * sizeof(float));
        if (!x->mp_expm[a] || !x->mp_trhi[a] || !x->mp_trlo[a] || !x->mp_lift[a] ||
            !x->rp_con[a]) {
            return 0;
        }
        for (uint32_t e = 0u; e < C; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const uint32_t ia = (n / st) % np, base = n - ia * st;
                for (uint32_t q = 0u; q < np; q++) {
                    const size_t o = ((size_t)e * nn + n) * np + q;
                    x->mp_expm[a][o] = (vDSP_Length)e * nn + base + q * st + 1u;
                }
            }
            memcpy(x->rp_con[a] + (size_t)e * nn * np, x->fc[a], (size_t)nn * np * sizeof(float));
            for (uint32_t s = 0u; s < nf; s++) {
                x->mp_trhi[a][(size_t)e * nf + s] = (vDSP_Length)e * nn + x->fhi[a][s] + 1u;
            }
        }
        for (uint32_t e = 0u; e < E; e++) {
            for (uint32_t s = 0u; s < nf; s++) {
                x->mp_trlo[a][(size_t)e * nf + s] =
                    (vDSP_Length)x->nbp[a][e] * nn + x->flo[a][s] + 1u;
                x->mp_lift[a][(size_t)e * nf + s] =
                    (vDSP_Length)x->nbm[a][e] * nf + s + 1u;
            }
        }
        for (int k = 0; k < MAT_COUNT; k++) {
            x->kr[k][a] = (float *)calloc((size_t)K * K, sizeof(float));
            if (x->kr[k][a] == NULL) return 0;
            const double *M = x->dm[k];
            // out_row = in_row . B, B[in][out].
            for (uint32_t r = 0u; r < K; r++) {
                for (uint32_t c = 0u; c < K; c++) {
                    const uint32_t ir = (r / st) % np, ic = (c / st) % np;
                    if (r - ir * st != c - ic * st) continue;
                    x->kr[k][a][(size_t)r * K + c] = (float)M[ic * np + ir];
                }
            }
        }
    }
    return 1;
}

static inline void *dvs_ptr(const dvs_exec *x, int32_t v, uint32_t e0, size_t w)
{
    const size_t per = vk_elems(&x->m, x->t->ops[v].kind);
    if (x->glob[v]) return (char *)x->gbuf[v] + (size_t)e0 * per * x->es;
    return (char *)x->arena +
           ((w * (size_t)x->nslots + (size_t)x->slot[v]) * x->slot_elems) * x->es;
}

typedef void (*dvs_kfn)(const dvs_exec *, int32_t, uint32_t, uint32_t, size_t);

static void exec_run(const dvs_exec *x, dvs_kfn fn)
{
    for (int32_t ph = 0; ph <= x->maxphase; ph++) {
        const int32_t s0 = x->ph_start[ph], s1 = x->ph_start[ph + 1];
        if (s1 <= s0) continue;
        dispatch_apply(DVS_THREADS,
                       dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                       ^(size_t w) {
                           const uint32_t c0 = (uint32_t)((uint64_t)x->nchunks * w / DVS_THREADS);
                           const uint32_t c1 = (uint32_t)((uint64_t)x->nchunks * (w + 1u) / DVS_THREADS);
                           for (uint32_t c = c0; c < c1; c++) {
                               const uint32_t e0 = c * x->C;
                               const uint32_t e1 = e0 + x->C < x->m.E ? e0 + x->C : x->m.E;
                               for (int32_t k = s0; k < s1; k++) fn(x, x->ph_ops[k], e0, e1, w);
                           }
                       });
    }
}

// ---------------------------------------------------------------------------
// SIPG baselines. On the affine brick with constant kappa the SIPG form is
// the Kronecker sum A = K_x (x) M_y (x) M_z + M_x (x) K_y (x) M_z +
// M_x (x) M_y (x) K_z + lambda M, with K_a the 1D SIPG matrix of the same
// GLL quadrature and M_a the 1D GLL mass, over the tensor-ordered global
// nodes (z, y, x). The baselines run the same Jacobi PCG on it.
// ---------------------------------------------------------------------------

typedef struct dvs_sipg {
    uint32_t n[3];
    size_t N;
    uint32_t iters;
    float lam;
    double lamd;
    float *Kf[3];
    double *Kd[3];
    uint32_t *blo[3], *bhi[3];
    float *mf[3];
    double *md[3];
    float *Wf, *dgf, *Wyz, *Wxz, *Wxy;
    double *Wd, *dgd;
    uint32_t *t2g, *g2t;
    vDSP_Length *t2g_v, *g2t_v;
    float *wk;
} dvs_sipg;

static void sipg_free(dvs_sipg *s)
{
    if (s == NULL) return;
    for (int a = 0; a < 3; a++) {
        free(s->Kf[a]);
        free(s->Kd[a]);
        free(s->blo[a]);
        free(s->bhi[a]);
        free(s->mf[a]);
        free(s->md[a]);
    }
    free(s->Wf);
    free(s->dgf);
    free(s->Wyz);
    free(s->Wxz);
    free(s->Wxy);
    free(s->Wd);
    free(s->dgd);
    free(s->t2g);
    free(s->g2t);
    free(s->t2g_v);
    free(s->g2t_v);
    free(s->wk);
    free(s);
}

// The 1D SIPG form with kappa = 1, face weight 1 and Dirichlet ends.
static void sipg1d_apply(const dvs_basis *bs, uint32_t ne, double h,
                         double pen, const double *u, double *out)
{
    const uint32_t np = bs->np, P = np - 1u;
    const double *D = bs->mat[MAT_D];
    const double s = 2.0 / h, sigma = pen / h, ks = s;
    for (uint32_t i = 0u; i < ne * np; i++) out[i] = 0.0;
    for (uint32_t e = 0u; e < ne; e++) {
        const double *ue = u + (size_t)e * np;
        double *oe = out + (size_t)e * np;
        double gd[8];
        for (uint32_t q = 0u; q < np; q++) {
            double d = 0.0;
            for (uint32_t m = 0u; m < np; m++) d += D[q * np + m] * ue[m];
            gd[q] = d * bs->w[q];
        }
        for (uint32_t i = 0u; i < np; i++) {
            double t = 0.0;
            for (uint32_t q = 0u; q < np; q++) t += D[q * np + i] * gd[q];
            oe[i] += s * t;
        }
        for (int side = 0; side < 2; side++) {
            const int has = side ? e + 1u < ne : e > 0u;
            const double *Dl = D + (side ? P : 0u) * np;
            const double *Dn = D + (side ? 0u : P) * np;
            double dn_o = 0.0;
            for (uint32_t m = 0u; m < np; m++) dn_o += Dl[m] * ue[m];
            const uint32_t end = side ? P : 0u;
            const double uo = ue[end];
            if (has) {
                const double *un = u + (size_t)(side ? e + 1u : e - 1u) * np;
                double dn_n = 0.0;
                for (uint32_t m = 0u; m < np; m++) dn_n += Dn[m] * un[m];
                const double uv = un[side ? 0u : P];
                const double avg = 0.5 * (ks * dn_o + s * dn_n);
                const double ju = side ? uo - uv : uv - uo;
                oe[end] += side ? sigma * ju - avg : avg - sigma * ju;
                const double c = -0.5 * ks * ju;
                for (uint32_t m = 0u; m < np; m++) oe[m] += c * Dl[m];
            } else {
                oe[end] += side ? sigma * uo - ks * dn_o : sigma * uo + ks * dn_o;
                const double c = side ? -ks * uo : ks * uo;
                for (uint32_t m = 0u; m < np; m++) oe[m] += c * Dl[m];
            }
        }
    }
}

static dvs_sipg *sipg_new(const dvs_mesh *m, const dvs_basis *bs,
                          const bm_dg_sipg_params *sp)
{
    dvs_sipg *s = (dvs_sipg *)calloc(1u, sizeof *s);
    if (s == NULL) return NULL;
    const uint32_t np = m->np, nn = m->nn;
    const uint32_t ne[3] = {m->nex, m->ney, m->nez};
    s->iters = sp->max_iters;
    s->lam = sp->lambda;
    s->lamd = (double)sp->lambda;
    s->N = (size_t)m->E * nn;
    const double pen = (double)sp->penalty * (double)np * (double)np;
    int ok = 1;
    for (int a = 0; a < 3 && ok; a++) {
        const uint32_t Na = ne[a] * np;
        s->n[a] = Na;
        const double h = (double)sp->length[a] / (double)ne[a];
        s->Kd[a] = (double *)calloc((size_t)Na * Na, sizeof(double));
        s->Kf[a] = (float *)calloc((size_t)Na * Na, sizeof(float));
        s->blo[a] = (uint32_t *)malloc(Na * sizeof(uint32_t));
        s->bhi[a] = (uint32_t *)malloc(Na * sizeof(uint32_t));
        s->md[a] = (double *)malloc(Na * sizeof(double));
        s->mf[a] = (float *)malloc(Na * sizeof(float));
        double *u = (double *)calloc(Na, sizeof(double));
        double *o = (double *)calloc(Na, sizeof(double));
        ok = s->Kd[a] && s->Kf[a] && s->blo[a] && s->bhi[a] && s->md[a] &&
             s->mf[a] && u && o;
        if (ok) {
            for (uint32_t c = 0u; c < Na; c++) {
                u[c] = 1.0;
                sipg1d_apply(bs, ne[a], h, pen, u, o);
                u[c] = 0.0;
                for (uint32_t r = 0u; r < Na; r++) s->Kd[a][(size_t)r * Na + c] = o[r];
            }
            for (uint32_t r = 0u; r < Na; r++) {
                for (uint32_t c = r + 1u; c < Na; c++) {
                    const double v = 0.5 * (s->Kd[a][(size_t)r * Na + c] +
                                            s->Kd[a][(size_t)c * Na + r]);
                    s->Kd[a][(size_t)r * Na + c] = v;
                    s->Kd[a][(size_t)c * Na + r] = v;
                }
            }
            for (size_t i = 0u; i < (size_t)Na * Na; i++) s->Kf[a][i] = (float)s->Kd[a][i];
            for (uint32_t X = 0u; X < Na; X++) {
                const uint32_t el = X / np;
                s->blo[a][X] = (el > 0u ? el - 1u : 0u) * np;
                s->bhi[a][X] = (el + 2u < ne[a] ? el + 2u : ne[a]) * np;
                s->md[a][X] = 0.5 * h * bs->w[X % np];
                s->mf[a][X] = (float)s->md[a][X];
            }
        }
        free(u);
        free(o);
    }
    const size_t N = s->N;
    if (ok) {
        s->Wf = (float *)malloc(N * sizeof(float));
        s->dgf = (float *)malloc(N * sizeof(float));
        s->Wyz = (float *)malloc(N * sizeof(float));
        s->Wxz = (float *)malloc(N * sizeof(float));
        s->Wxy = (float *)malloc(N * sizeof(float));
        s->Wd = (double *)malloc(N * sizeof(double));
        s->dgd = (double *)malloc(N * sizeof(double));
        s->t2g = (uint32_t *)malloc(N * sizeof(uint32_t));
        s->g2t = (uint32_t *)malloc(N * sizeof(uint32_t));
        s->t2g_v = (vDSP_Length *)malloc(N * sizeof(vDSP_Length));
        s->g2t_v = (vDSP_Length *)malloc(N * sizeof(vDSP_Length));
        s->wk = (float *)malloc(8u * N * sizeof(float));
        ok = s->Wf && s->dgf && s->Wyz && s->Wxz && s->Wxy && s->Wd && s->dgd &&
             s->t2g && s->g2t && s->t2g_v && s->g2t_v && s->wk;
    }
    if (!ok) {
        sipg_free(s);
        return NULL;
    }
    const uint32_t Nx = s->n[0], Ny = s->n[1], Nz = s->n[2];
    for (uint32_t Z = 0u; Z < Nz; Z++) {
        for (uint32_t Y = 0u; Y < Ny; Y++) {
            for (uint32_t X = 0u; X < Nx; X++) {
                const size_t i = ((size_t)Z * Ny + Y) * Nx + X;
                const double mx = s->md[0][X], my = s->md[1][Y], mz = s->md[2][Z];
                s->Wd[i] = mx * my * mz;
                s->dgd[i] = s->Kd[0][(size_t)X * Nx + X] * my * mz +
                            s->Kd[1][(size_t)Y * Ny + Y] * mx * mz +
                            s->Kd[2][(size_t)Z * Nz + Z] * mx * my + s->lamd * s->Wd[i];
                s->Wf[i] = (float)s->Wd[i];
                s->dgf[i] = (float)s->dgd[i];
                s->Wyz[i] = (float)(my * mz);
                s->Wxz[i] = (float)(mx * mz);
                s->Wxy[i] = (float)(mx * my);
            }
        }
    }
    for (uint32_t e = 0u; e < m->E; e++) {
        const uint32_t ex = e % m->nex, ey = (e / m->nex) % m->ney;
        const uint32_t ez = e / (m->nex * m->ney);
        for (uint32_t n = 0u; n < nn; n++) {
            const uint32_t i = n % np, j = (n / np) % np, k = n / m->nf;
            const size_t gi = (size_t)e * nn + n;
            const size_t ti = ((size_t)(ez * np + k) * Ny + (ey * np + j)) * Nx + ex * np + i;
            s->g2t[gi] = (uint32_t)ti;
            s->t2g[ti] = (uint32_t)gi;
            s->g2t_v[gi] = (vDSP_Length)ti + 1u;
            s->t2g_v[ti] = (vDSP_Length)gi + 1u;
        }
    }
    return s;
}

// q = A p by cblas_sgemm mode products and vDSP weighting.
static void sipg_apply_vdsp(const dvs_sipg *s, const float *p, float *q,
                            float *t1, float *t2, float *t3)
{
    const int Nx = (int)s->n[0], Ny = (int)s->n[1], Nz = (int)s->n[2];
    const vDSP_Length N = (vDSP_Length)s->N;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Nz * Ny, Nx, Nx, 1.0f,
                p, Nx, s->Kf[0], Nx, 0.0f, t1, Nx);
    for (int z = 0; z < Nz; z++) {
        const size_t o = (size_t)z * (size_t)Ny * (size_t)Nx;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Ny, Nx, Ny, 1.0f,
                    s->Kf[1], Ny, p + o, Nx, 0.0f, t2 + o, Nx);
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Nz, Ny * Nx, Nz, 1.0f,
                s->Kf[2], Nz, p, Ny * Nx, 0.0f, t3, Ny * Nx);
    vDSP_vmul(t1, 1, s->Wyz, 1, q, 1, N);
    vDSP_vma(t2, 1, s->Wxz, 1, q, 1, q, 1, N);
    vDSP_vma(t3, 1, s->Wxy, 1, q, 1, q, 1, N);
    if (s->lam != 0.0f) {
        vDSP_vmul(p, 1, s->Wf, 1, t1, 1, N);
        vDSP_vsma(t1, 1, &s->lam, q, 1, q, 1, N);
    }
}

static void sipg_run_vdsp(const dvs_sipg *s, const float *f, const float *u0,
                          float *u)
{
    const size_t N = s->N;
    const vDSP_Length n = (vDSP_Length)N;
    float *X = s->wk, *R = X + N, *Pd = X + 2u * N, *Q = X + 3u * N;
    float *Z = X + 4u * N, *T1 = X + 5u * N, *T2 = X + 6u * N, *T3 = X + 7u * N;
    vDSP_vgathr(u0, s->t2g_v, 1, X, 1, n);
    vDSP_vgathr(f, s->t2g_v, 1, R, 1, n);
    vDSP_vmul(R, 1, s->Wf, 1, R, 1, n);
    sipg_apply_vdsp(s, X, Q, T1, T2, T3);
    vDSP_vsub(Q, 1, R, 1, R, 1, n);
    vDSP_vdiv(s->dgf, 1, R, 1, Z, 1, n);
    memcpy(Pd, Z, N * sizeof(float));
    float rz = 0.0f;
    vDSP_dotpr(R, 1, Z, 1, &rz, n);
    for (uint32_t it = 0u; it < s->iters; it++) {
        sipg_apply_vdsp(s, Pd, Q, T1, T2, T3);
        float pq = 0.0f, rzn = 0.0f;
        vDSP_dotpr(Pd, 1, Q, 1, &pq, n);
        const float al = rz / pq, nal = -al;
        vDSP_vsma(Pd, 1, &al, X, 1, X, 1, n);
        vDSP_vsma(Q, 1, &nal, R, 1, R, 1, n);
        vDSP_vdiv(s->dgf, 1, R, 1, Z, 1, n);
        vDSP_dotpr(R, 1, Z, 1, &rzn, n);
        const float be = rzn / rz;
        rz = rzn;
        vDSP_vsma(Pd, 1, &be, Z, 1, Pd, 1, n);
    }
    vDSP_vgathr(X, s->g2t_v, 1, u, 1, n);
}

// ---------------------------------------------------------------------------
// Typed replay kernels and the typed PCG, compiled for float (GCD) and for
// double (reference).
// ---------------------------------------------------------------------------

#define DVS_KERNEL_PASS 1
#define DVS_T float
#define DVS_X(f, d) f
#define DVS_SQRT sqrtf
#define DVS_FABS fabsf
#define DVS_LOG10 log10f
#define DVS_KFN dvs_kernel_f
#define DVS_PCG dvs_pcg_f
#include __FILE__
#undef DVS_T
#undef DVS_X
#undef DVS_SQRT
#undef DVS_FABS
#undef DVS_LOG10
#undef DVS_KFN
#undef DVS_PCG
#define DVS_T double
#define DVS_X(f, d) d
#define DVS_SQRT sqrt
#define DVS_FABS fabs
#define DVS_LOG10 log10
#define DVS_KFN dvs_kernel_d
#define DVS_PCG dvs_pcg_d
#include __FILE__
#undef DVS_T
#undef DVS_X
#undef DVS_SQRT
#undef DVS_FABS
#undef DVS_LOG10
#undef DVS_KFN
#undef DVS_PCG

// Adds g at the face nodes idx of axis a over ce elements, in place.
static void vd_face_add(float *out, const float *g, int a, uint32_t idx,
                        size_t ce, uint32_t np)
{
    const uint32_t nf = np * np, nn = nf * np;
    if (a == 0) {
        vDSP_vadd(out + idx, (vDSP_Stride)np, g, 1, out + idx, (vDSP_Stride)np,
                  (vDSP_Length)(ce * nf));
    } else if (a == 1) {
        for (uint32_t i = 0u; i < np; i++) {
            float *o = out + idx * np + i;
            vDSP_vadd(o, (vDSP_Stride)nf, g + i, (vDSP_Stride)np, o,
                      (vDSP_Stride)nf, (vDSP_Length)(ce * np));
        }
    } else {
        for (uint32_t t = 0u; t < nf; t++) {
            float *o = out + (size_t)idx * nf + t;
            vDSP_vadd(o, (vDSP_Stride)nn, g + t, (vDSP_Stride)nf, o,
                      (vDSP_Stride)nn, (vDSP_Length)ce);
        }
    }
}

static void dvs_kernel_v(const dvs_exec *x, int32_t i, uint32_t e0,
                         uint32_t e1, size_t w)
{
    const dvs_tape *t = x->t;
    const dvs_op *o = &t->ops[i];
    const uint32_t np = x->m.np, nn = x->m.nn, nf = x->m.nf, P = np - 1u;
    const size_t ce = (size_t)(e1 - e0);
    float *out = o->kind != VK_NONE ? (float *)dvs_ptr(x, i, e0, w) : NULL;
    const float *A = o->a >= 0 ? (const float *)dvs_ptr(x, o->a, e0, w) : NULL;
    const float *B = o->b >= 0 ? (const float *)dvs_ptr(x, o->b, e0, w) : NULL;
    const vDSP_Length len = (vDSP_Length)(ce * vk_elems(&x->m, o->kind));
    const float c = o->imm;
    const int ax = o->axis;
    float *tmp = x->vtmp + w * x->slot_elems;
    switch (o->opc) {
    case DO_IN: {
        const size_t nc = t->in_nc[o->arg];
        const float *src = (const float *)x->in[o->arg] + ((size_t)e0 * nc + o->comp) * nn;
        vDSP_mmov(src, out, nn, (vDSP_Length)ce, (vDSP_Length)(nc * nn), nn);
        break;
    }
    case DO_INE: {
        const size_t nc = t->in_nc[o->arg];
        const float *src = (const float *)x->in[o->arg] + (size_t)e0 * nc + o->comp;
        cblas_scopy((int)ce, src, (int)nc, out, 1);
        break;
    }
    case DO_OUT: {
        const size_t nc = t->out_nc[o->arg];
        float *dst = (float *)x->out[o->arg] + ((size_t)e0 * nc + o->comp) * nn;
        vDSP_mmov(A, dst, nn, (vDSP_Length)ce, nn, (vDSP_Length)(nc * nn));
        break;
    }
    case DO_OUTE: {
        const size_t nc = t->out_nc[o->arg];
        float *dst = (float *)x->out[o->arg] + (size_t)e0 * nc + o->comp;
        cblas_scopy((int)ce, A, 1, dst, (int)nc);
        break;
    }
    case DO_ADD: vDSP_vadd(A, 1, B, 1, out, 1, len); break;
    case DO_SUB: vDSP_vsub(B, 1, A, 1, out, 1, len); break;
    case DO_MUL: vDSP_vmul(A, 1, B, 1, out, 1, len); break;
    case DO_DIV: vDSP_vdiv(B, 1, A, 1, out, 1, len); break;
    case DO_MAX: vDSP_vmax(A, 1, B, 1, out, 1, len); break;
    case DO_ADDC: vDSP_vsadd(A, 1, &c, out, 1, len); break;
    case DO_MULC: vDSP_vsmul(A, 1, &c, out, 1, len); break;
    case DO_CDIV: vDSP_svdiv(&c, A, 1, out, 1, len); break;
    case DO_MAXC: vDSP_vthr(A, 1, &c, out, 1, len); break;
    case DO_SQRT: {
        const int n = (int)len;
        vvsqrtf(out, A, &n);
        break;
    }
    case DO_ABS: vDSP_vabs(A, 1, out, 1, len); break;
    case DO_NEG: vDSP_vneg(A, 1, out, 1, len); break;
    case DO_LOG10: {
        const int n = (int)len;
        vvlog10f(out, A, &n);
        break;
    }
    case DO_BCAST:
        vDSP_vgathr(A, x->mp_bcast, 1, out, 1, (vDSP_Length)(ce * nn));
        break;
    case DO_ESUM:
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)ce, (int)nn, 1.0f, A,
                    (int)nn, x->ones, 1, 0.0f, out, 1);
        break;
    case DO_MULP:
        vDSP_vmul(A, 1, x->rp_pat[o->arg], 1, out, 1, (vDSP_Length)(ce * nn));
        break;
    case DO_APPLY: {
        const uint32_t K = ax == 0 ? np : (ax == 1 ? nf : nn);
        const int rows = (int)(ce * nn / K);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, rows, (int)K,
                    (int)K, 1.0f, A, (int)K, x->kr[o->arg][ax], (int)K, 0.0f,
                    out, (int)K);
        break;
    }
    case DO_EXPN:
        vDSP_vgathr(A, x->mp_expn, 1, out, 1, (vDSP_Length)(ce * nn * np));
        break;
    case DO_EXPM:
        vDSP_vgathr(A, x->mp_expm[ax], 1, out, 1, (vDSP_Length)(ce * nn * np));
        break;
    case DO_CONTRACT:
        vDSP_vmul(A, 1, x->rp_con[ax], 1, tmp, 1, (vDSP_Length)(ce * nn * np));
        cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)(ce * nn), (int)np, 1.0f,
                    tmp, (int)np, x->ones, 1, 0.0f, out, 1);
        break;
    case DO_TRHI:
        vDSP_vgathr(A, x->mp_trhi[ax], 1, out, 1, (vDSP_Length)(ce * nf));
        break;
    case DO_TRLO:
        vDSP_vgathr((const float *)x->gbuf[o->a], x->mp_trlo[ax] + (size_t)e0 * nf,
                    1, out, 1, (vDSP_Length)(ce * nf));
        break;
    case DO_LIFTHI:
        memcpy(out, A, ce * nn * sizeof(float));
        vd_face_add(out, B, ax, P, ce, np);
        break;
    case DO_LIFTLO:
        vDSP_vgathr((const float *)x->gbuf[o->b], x->mp_lift[ax] + (size_t)e0 * nf,
                    1, tmp, 1, (vDSP_Length)(ce * nf));
        memcpy(out, A, ce * nn * sizeof(float));
        vd_face_add(out, tmp, ax, 0u, ce, np);
        break;
    default:
        break;
    }
}

// ---------------------------------------------------------------------------
// MPSGraph
// ---------------------------------------------------------------------------

typedef struct dvs_state {
    dvs_kind kind;
    dvs_mesh m;
    dvs_basis bs;
    uint32_t steps;
    uint32_t nc;
    bm_gpu_dg *eng;
    bm_dg_volume_params vp;
    bm_dg_filter_params fp;
    bm_dg_sipg_params sp;
    bm_dg_acoustic_params ap;
    bm_dg_euler_params ep;
    size_t len_in[DVS_SLOTS], len_out[DVS_SLOTS];
    // ours: inputs per slot, outputs, the in-place work state and summary
    id<MTLBuffer> o_i0, o_i1, o_i2, o_o0, o_o1, o_work, o_sum, o_kappa;
    // base: inputs per slot, outputs, step ping-pong
    id<MTLBuffer> b_i0, b_i1, b_i2, b_o0, b_o1, b_pa, b_pb;
    dvs_tape tape;
    dvs_exec *xf;
    dvs_sipg *sg;
    int has_mpsg;
    dvs_cand base_cand;
    MPSGraph *mg;
    NSArray *mg_feeds, *mg_res, *mg_launch;
    MPSGraphExecutionDescriptor *mg_ed1, *mg_ed0;
    MPSGraphExecutable *mg_ex1, *mg_ex0;
} dvs_state;

static id<MTLBuffer> dvs_bin(const dvs_state *st, int s)
{
    return s == 0 ? st->b_i0 : (s == 1 ? st->b_i1 : st->b_i2);
}

static id<MTLBuffer> dvs_bout(const dvs_state *st, int s)
{
    return s == 0 ? st->b_o0 : st->b_o1;
}

static MPSGraphTensor *mg_k(MPSGraph *g, double v)
{
    return [g constantWithScalar:v dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mg_cf(MPSGraph *g, const float *v, size_t n,
                             NSArray<NSNumber *> *shape)
{
    NSData *d = [NSData dataWithBytes:v length:n * sizeof(float)];
    return [g constantWithData:d shape:shape dataType:MPSDataTypeFloat32];
}

// y[e] = x[(e - shift) mod n] along dim.
static MPSGraphTensor *mg_roll(MPSGraph *g, MPSGraphTensor *x, NSUInteger dim,
                               uint32_t n, int shift)
{
    if (n <= 1u) return x;
    const int ni = (int)n;
    const int s = ((shift % ni) + ni) % ni;
    if (s == 0) return x;
    MPSGraphTensor *hi = [g sliceTensor:x dimension:dim start:ni - s length:s name:nil];
    MPSGraphTensor *lo = [g sliceTensor:x dimension:dim start:0 length:ni - s name:nil];
    return [g concatTensors:@[ hi, lo ] dimension:dim name:nil];
}

static MPSGraphTensor *mg_val(NSArray *vals, int32_t k)
{
    id v = vals[(NSUInteger)k];
    return v == (id)[NSNull null] ? nil : (MPSGraphTensor *)v;
}

static int mg_finish(dvs_state *st, MPSGraph *g, NSArray *feeds, NSArray *res)
{
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;
    MPSGraphExecutionDescriptor *ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;
    NSMutableDictionary *tf = [NSMutableDictionary dictionary];
    for (MPSGraphTensor *ph in feeds) {
        tf[ph] = [[MPSGraphShapedType alloc] initWithShape:ph.shape
                                                  dataType:MPSDataTypeFloat32];
    }
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_dvs_dev];
    MPSGraphExecutable *ex1 = [g compileWithDevice:mdev
                                             feeds:tf
                                     targetTensors:res
                                  targetOperations:nil
                             compilationDescriptor:cd1];
    MPSGraphExecutable *ex0 = [g compileWithDevice:mdev
                                             feeds:tf
                                     targetTensors:res
                                  targetOperations:nil
                             compilationDescriptor:cd0];
    if (ex1 == nil || ex0 == nil) return 0;
    st->mg = g;
    st->mg_feeds = feeds;
    st->mg_res = res;
    st->mg_ed1 = ed1;
    st->mg_ed0 = ed0;
    st->mg_ex1 = ex1;
    st->mg_ex0 = ex0;
    return 1;
}

// MPSGraph runs elementwise work on rank-6 and rank-7 tensors far slower
// than on rank 2 or 3, so every value keeps rank 3 or less: a field is [E,
// nn], an element value [E, 1], a face [E, nf], and a pair [E nn, np] (or
// [E nn, 1] before it varies along m). Along axis a an element's nodes view as
// [B, np, R] with B = E np^(2 - a) and R = np^a, so i_a is the middle index.
static NSArray<NSNumber *> *mg_view3(const dvs_mesh *m, int ax)
{
    const uint32_t np = m->np;
    const uint32_t R = ax == 0 ? 1u : (ax == 1 ? np : np * np);
    const size_t B = (size_t)m->E * (m->nn / (np * R));
    return @[ @(B), @(np), @(R) ];
}

// Rolls an element-major tensor of inner values per element along element
// axis ax: y[e] = x[e - shift] along that axis, wrapping.
static MPSGraphTensor *mg_eroll(MPSGraph *g, const dvs_mesh *m, MPSGraphTensor *x,
                                int ax, size_t inner, int shift)
{
    const uint32_t ed[3] = {m->nex, m->ney, m->nez};
    size_t lo = inner, hi = 1u;
    for (int a = 0; a < ax; a++) lo *= ed[a];
    for (int a = ax + 1; a < 3; a++) hi *= ed[a];
    MPSGraphTensor *r = [g reshapeTensor:x withShape:@[ @(hi), @(ed[ax]), @(lo) ] name:nil];
    r = mg_roll(g, r, 1u, ed[ax], shift);
    return [g reshapeTensor:r withShape:x.shape name:nil];
}

static int mg_build_tape(dvs_state *st)
{
    const dvs_tape *t = &st->tape;
    const dvs_mesh *m = &st->m;
    const uint32_t np = m->np, nn = m->nn, nf = m->nf, P = np - 1u, n2 = np * np;
    const size_t E = m->E;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSNumber *nE = @(E), *nP = @(np), *one = @1;
    NSArray<NSNumber *> *fs = @[ nE, @(nn) ];
    NSArray<NSNumber *> *es = @[ nE, one ];
    NSArray<NSNumber *> *ffs = @[ nE, @(nf) ];
    NSMutableArray *feeds = [NSMutableArray array];
    NSMutableArray *slotv = [NSMutableArray array];
    for (int s = 0; s < t->n_in; s++) {
        const uint32_t nc = t->in_nc[s];
        MPSGraphTensor *ph = [g placeholderWithShape:@[ @(st->len_in[s]) ]
                                            dataType:MPSDataTypeFloat32
                                                name:nil];
        [feeds addObject:ph];
        NSArray *sh = t->in_elem[s] ? @[ nE, @(nc) ] : @[ nE, @(nc), @(nn) ];
        [slotv addObject:[g reshapeTensor:ph withShape:sh name:nil]];
    }
    // Per matrix and axis a, the Kronecker-expanded operator that applies M
    // along a as one GEMM, which MPSGraph runs far faster than thin or
    // batched products: (I x M)^T [np^2, np^2] on rows of (j, i) for axis 0,
    // (M x I)^T [np^2, np^2] on the same rows for axis 1, and (M x I x I)^T
    // [nn, nn] on whole elements for axis 2.
    MPSGraphTensor *matc[MAT_COUNT][3];
    float *K2 = (float *)malloc((size_t)nn * nn * sizeof(float));
    if (K2 == NULL) return 0;
    for (int k = 0; k < MAT_COUNT; k++) {
        float M[64], K0[4096], K1[4096];
        for (uint32_t i = 0u; i < np * np; i++) M[i] = (float)st->bs.mat[k][i];
        for (uint32_t a = 0u; a < n2; a++) {
            for (uint32_t b = 0u; b < n2; b++) {
                K0[a * n2 + b] = (a / np == b / np) ? M[(b % np) * np + a % np] : 0.0f;
                K1[a * n2 + b] = (a % np == b % np) ? M[(b / np) * np + a / np] : 0.0f;
            }
        }
        for (uint32_t a = 0u; a < nn; a++) {
            for (uint32_t b = 0u; b < nn; b++) {
                K2[(size_t)a * nn + b] = (a % n2 == b % n2) ? M[(b / n2) * np + a / n2] : 0.0f;
            }
        }
        matc[k][0] = mg_cf(g, K0, (size_t)n2 * n2, @[ @(n2), @(n2) ]);
        matc[k][1] = mg_cf(g, K1, (size_t)n2 * n2, @[ @(n2), @(n2) ]);
        matc[k][2] = mg_cf(g, K2, (size_t)nn * nn, @[ @(nn), @(nn) ]);
    }
    free(K2);
    MPSGraphTensor *patc[PAT_COUNT];
    for (int k = 0; k < PAT_COUNT; k++) {
        float pv[512];
        for (uint32_t i = 0u; i < nn; i++) pv[i] = (float)st->bs.pat[k][i];
        patc[k] = mg_cf(g, pv, nn, @[ one, @(nn) ]);
    }
    // conc[a][n][m] = 2 D[i_a(n)][m]; mask[0] picks i_a = 0, mask[1] i_a = P.
    MPSGraphTensor *conc[3];
    for (int a = 0; a < 3; a++) {
        float cv[4096];
        const uint32_t st_a = a == 0 ? 1u : (a == 1 ? np : n2);
        for (uint32_t n = 0u; n < nn; n++) {
            const uint32_t ia = (n / st_a) % np;
            for (uint32_t q = 0u; q < np; q++) cv[n * np + q] = (float)(2.0 * st->bs.mat[MAT_D][ia * np + q]);
        }
        conc[a] = mg_cf(g, cv, (size_t)nn * np, @[ one, @(nn), nP ]);
    }
    MPSGraphTensor *mask[2];
    {
        float mv[8] = {0};
        mv[0] = 1.0f;
        mask[0] = mg_cf(g, mv, np, @[ one, nP, one ]);
        mv[0] = 0.0f;
        mv[P] = 1.0f;
        mask[1] = mg_cf(g, mv, np, @[ one, nP, one ]);
    }
    NSMutableArray *outs = [NSMutableArray array];
    for (int s = 0; s < t->n_out; s++) {
        NSMutableArray *cs = [NSMutableArray array];
        for (uint32_t c = 0u; c < t->out_nc[s]; c++) [cs addObject:[NSNull null]];
        [outs addObject:cs];
    }
    NSMutableArray *vals = [NSMutableArray arrayWithCapacity:(NSUInteger)t->n];
    for (int32_t i = 0; i < t->n; i++) {
        const dvs_op *o = &t->ops[i];
        MPSGraphTensor *a = o->a >= 0 ? mg_val(vals, o->a) : nil;
        MPSGraphTensor *b = o->b >= 0 ? mg_val(vals, o->b) : nil;
        const int ax = o->axis;
        NSArray<NSNumber *> *v3 = mg_view3(m, ax);
        MPSGraphTensor *y = nil;
        switch (o->opc) {
        case DO_IN:
        case DO_INE: {
            MPSGraphTensor *sl = [g sliceTensor:slotv[o->arg] dimension:1 start:o->comp length:1 name:nil];
            y = [g reshapeTensor:sl withShape:(o->opc == DO_IN ? fs : es) name:nil];
            break;
        }
        case DO_OUT:
        case DO_OUTE:
            if (a != nil) outs[o->arg][o->comp] = a;
            break;
        case DO_ADD: y = [g additionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case DO_SUB: y = [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case DO_MUL: y = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case DO_DIV: y = [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case DO_MAX: y = [g maximumWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case DO_ADDC: y = [g additionWithPrimaryTensor:a secondaryTensor:mg_k(g, o->imm) name:nil]; break;
        case DO_MULC: y = [g multiplicationWithPrimaryTensor:a secondaryTensor:mg_k(g, o->imm) name:nil]; break;
        case DO_CDIV: y = [g divisionWithPrimaryTensor:mg_k(g, o->imm) secondaryTensor:a name:nil]; break;
        case DO_MAXC: y = [g maximumWithPrimaryTensor:a secondaryTensor:mg_k(g, o->imm) name:nil]; break;
        case DO_SQRT: y = [g squareRootWithTensor:a name:nil]; break;
        case DO_ABS: y = [g absoluteWithTensor:a name:nil]; break;
        case DO_NEG: y = [g negativeWithTensor:a name:nil]; break;
        case DO_LOG10: y = [g logarithmBase10WithTensor:a name:nil]; break;
        case DO_BCAST: y = [g broadcastTensor:a toShape:fs name:nil]; break;
        case DO_ESUM: y = [g reductionSumWithTensor:a axis:1 name:nil]; break;
        case DO_MULP: y = [g multiplicationWithPrimaryTensor:a secondaryTensor:patc[o->arg] name:nil]; break;
        case DO_APPLY: {
            MPSGraphTensor *r = a;
            if (ax < 2) r = [g reshapeTensor:a withShape:@[ @(E * np), @(n2) ] name:nil];
            r = [g matrixMultiplicationWithPrimaryTensor:r secondaryTensor:matc[o->arg][ax] name:nil];
            y = [g reshapeTensor:r withShape:fs name:nil];
            break;
        }
        case DO_EXPN:
            y = [g reshapeTensor:a withShape:@[ @(E * nn), one ] name:nil];
            break;
        case DO_EXPM: {
            const NSUInteger R = v3[2].unsignedIntegerValue;
            MPSGraphTensor *r = [g reshapeTensor:a withShape:v3 name:nil];
            if (R > 1u) r = [g transposeTensor:r dimension:1 withDimension:2 name:nil];
            r = [g reshapeTensor:r withShape:@[ v3[0], one, @(R * np) ] name:nil];
            r = [g broadcastTensor:r toShape:@[ v3[0], nP, @(R * np) ] name:nil];
            y = [g reshapeTensor:r withShape:@[ @(E * nn), nP ] name:nil];
            break;
        }
        case DO_CONTRACT: {
            MPSGraphTensor *r = [g reshapeTensor:a withShape:@[ nE, @(nn), a.shape.lastObject ] name:nil];
            r = [g multiplicationWithPrimaryTensor:r secondaryTensor:conc[ax] name:nil];
            r = [g reductionSumWithTensor:r axis:2 name:nil];
            y = [g reshapeTensor:r withShape:fs name:nil];
            break;
        }
        case DO_TRHI:
        case DO_TRLO: {
            MPSGraphTensor *r = [g reshapeTensor:a withShape:v3 name:nil];
            r = [g sliceTensor:r dimension:1 start:(o->opc == DO_TRHI ? (NSInteger)P : 0) length:1 name:nil];
            y = [g reshapeTensor:r withShape:ffs name:nil];
            if (o->opc == DO_TRLO) y = mg_eroll(g, m, y, ax, nf, -1);
            break;
        }
        case DO_LIFTHI:
        case DO_LIFTLO: {
            const int lo = o->opc == DO_LIFTLO;
            MPSGraphTensor *gs = lo ? mg_eroll(g, m, b, ax, nf, 1) : b;
            gs = [g reshapeTensor:gs withShape:@[ v3[0], one, v3[2] ] name:nil];
            gs = [g multiplicationWithPrimaryTensor:gs secondaryTensor:mask[lo ? 0 : 1] name:nil];
            MPSGraphTensor *r = [g reshapeTensor:a withShape:v3 name:nil];
            r = [g additionWithPrimaryTensor:r secondaryTensor:gs name:nil];
            y = [g reshapeTensor:r withShape:fs name:nil];
            break;
        }
        default:
            break;
        }
        [vals addObject:y != nil ? (id)y : (id)[NSNull null]];
    }
    NSMutableArray *res = [NSMutableArray array];
    for (int s = 0; s < t->n_out; s++) {
        NSArray *cs = outs[s];
        for (id c in cs) {
            if (c == (id)[NSNull null]) return 0;
        }
        if (t->out_elem[s]) {
            [res addObject:[g reshapeTensor:cs[0] withShape:@[ @(st->len_out[s]) ] name:nil]];
            continue;
        }
        NSMutableArray *parts = [NSMutableArray array];
        for (MPSGraphTensor *c in cs) {
            [parts addObject:[g reshapeTensor:c withShape:@[ nE, one, @(nn) ] name:nil]];
        }
        MPSGraphTensor *cat = parts.count == 1u ? parts[0] : [g concatTensors:parts dimension:1 name:nil];
        [res addObject:[g reshapeTensor:cat withShape:@[ @(st->len_out[s]) ] name:nil]];
    }
    return mg_finish(st, g, feeds, res);
}

static int mg_build_sipg(dvs_state *st)
{
    const dvs_sipg *s = st->sg;
    const dvs_mesh *m = &st->m;
    const uint32_t np = m->np;
    const uint32_t Nx = s->n[0], Ny = s->n[1], Nz = s->n[2];
    const size_t N = s->N;
    MPSGraph *g = [[MPSGraph alloc] init];
    NSNumber *nX = @(Nx), *nY = @(Ny), *nZ = @(Nz), *one = @1, *nP = @(np);
    NSArray<NSNumber *> *t3 = @[ nZ, nY, nX ];
    MPSGraphTensor *phf = [g placeholderWithShape:@[ @(N) ] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *phu = [g placeholderWithShape:@[ @(N) ] dataType:MPSDataTypeFloat32 name:nil];
    NSArray<NSNumber *> *e6 = @[ @(m->nez), @(m->ney), @(m->nex), nP, nP, nP ];
    MPSGraphTensor * (^to_t)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *v) {
        MPSGraphTensor *r = [g reshapeTensor:v withShape:e6 name:nil];
        r = [g transposeTensor:r permutation:@[ @0, @3, @1, @4, @2, @5 ] name:nil];
        return [g reshapeTensor:r withShape:t3 name:nil];
    };
    float *wyz = (float *)malloc((size_t)Nz * Ny * sizeof(float));
    float *wxz = (float *)malloc((size_t)Nz * Nx * sizeof(float));
    float *wxy = (float *)malloc((size_t)Ny * Nx * sizeof(float));
    if (wyz == NULL || wxz == NULL || wxy == NULL) {
        free(wyz);
        free(wxz);
        free(wxy);
        return 0;
    }
    for (uint32_t z = 0u; z < Nz; z++) {
        for (uint32_t y = 0u; y < Ny; y++) wyz[(size_t)z * Ny + y] = (float)(s->md[1][y] * s->md[2][z]);
        for (uint32_t x = 0u; x < Nx; x++) wxz[(size_t)z * Nx + x] = (float)(s->md[0][x] * s->md[2][z]);
    }
    for (uint32_t y = 0u; y < Ny; y++) {
        for (uint32_t x = 0u; x < Nx; x++) wxy[(size_t)y * Nx + x] = (float)(s->md[0][x] * s->md[1][y]);
    }
    MPSGraphTensor *Kx = mg_cf(g, s->Kf[0], (size_t)Nx * Nx, @[ nX, nX ]);
    MPSGraphTensor *Ky = mg_cf(g, s->Kf[1], (size_t)Ny * Ny, @[ nY, nY ]);
    MPSGraphTensor *Kz = mg_cf(g, s->Kf[2], (size_t)Nz * Nz, @[ nZ, nZ ]);
    MPSGraphTensor *Wyz = mg_cf(g, wyz, (size_t)Nz * Ny, @[ nZ, nY, one ]);
    MPSGraphTensor *Wxz = mg_cf(g, wxz, (size_t)Nz * Nx, @[ nZ, one, nX ]);
    MPSGraphTensor *Wxy = mg_cf(g, wxy, (size_t)Ny * Nx, @[ one, nY, nX ]);
    free(wyz);
    free(wxz);
    free(wxy);
    MPSGraphTensor *Wm = mg_cf(g, s->Wf, N, t3);
    MPSGraphTensor *Dg = mg_cf(g, s->dgf, N, t3);
    const float lam = s->lam;
    MPSGraphTensor * (^apply)(MPSGraphTensor *) = ^MPSGraphTensor *(MPSGraphTensor *p) {
        MPSGraphTensor *a1 = [g matrixMultiplicationWithPrimaryTensor:p secondaryTensor:Kx name:nil];
        MPSGraphTensor *a2 = [g matrixMultiplicationWithPrimaryTensor:Ky secondaryTensor:p name:nil];
        MPSGraphTensor *pz = [g reshapeTensor:p withShape:@[ nZ, @((size_t)Ny * Nx) ] name:nil];
        MPSGraphTensor *a3 = [g reshapeTensor:[g matrixMultiplicationWithPrimaryTensor:Kz secondaryTensor:pz name:nil]
                                    withShape:t3
                                         name:nil];
        MPSGraphTensor *q = [g multiplicationWithPrimaryTensor:a1 secondaryTensor:Wyz name:nil];
        q = [g additionWithPrimaryTensor:q
                         secondaryTensor:[g multiplicationWithPrimaryTensor:a2 secondaryTensor:Wxz name:nil]
                                    name:nil];
        q = [g additionWithPrimaryTensor:q
                         secondaryTensor:[g multiplicationWithPrimaryTensor:a3 secondaryTensor:Wxy name:nil]
                                    name:nil];
        if (lam != 0.0f) {
            MPSGraphTensor *lm = [g multiplicationWithPrimaryTensor:Wm secondaryTensor:mg_k(g, lam) name:nil];
            q = [g additionWithPrimaryTensor:q
                             secondaryTensor:[g multiplicationWithPrimaryTensor:lm secondaryTensor:p name:nil]
                                        name:nil];
        }
        return q;
    };
    MPSGraphTensor * (^dot)(MPSGraphTensor *, MPSGraphTensor *) =
        ^MPSGraphTensor *(MPSGraphTensor *a, MPSGraphTensor *b) {
            return [g reductionSumWithTensor:[g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]
                                        axes:@[ @0, @1, @2 ]
                                        name:nil];
        };
    MPSGraphTensor *x0 = to_t(phu);
    MPSGraphTensor *b0 = [g multiplicationWithPrimaryTensor:to_t(phf) secondaryTensor:Wm name:nil];
    MPSGraphTensor *r0 = [g subtractionWithPrimaryTensor:b0 secondaryTensor:apply(x0) name:nil];
    MPSGraphTensor *z0 = [g divisionWithPrimaryTensor:r0 secondaryTensor:Dg name:nil];
    MPSGraphTensor *rz0 = dot(r0, z0);
    MPSGraphTensor *its = [g constantWithScalar:(double)s->iters dataType:MPSDataTypeInt32];
    NSArray *fin = [g forLoopWithNumberOfIterations:its
                               initialBodyArguments:@[ x0, r0, z0, rz0 ]
                                               body:^NSArray<MPSGraphTensor *> *(MPSGraphTensor *index, NSArray<MPSGraphTensor *> *args) {
                                                   (void)index;
                                                   MPSGraphTensor *x = args[0], *r = args[1], *p = args[2], *rz = args[3];
                                                   MPSGraphTensor *q = apply(p);
                                                   MPSGraphTensor *al = [g divisionWithPrimaryTensor:rz secondaryTensor:dot(p, q) name:nil];
                                                   x = [g additionWithPrimaryTensor:x
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:p name:nil]
                                                                               name:nil];
                                                   r = [g subtractionWithPrimaryTensor:r
                                                                       secondaryTensor:[g multiplicationWithPrimaryTensor:al secondaryTensor:q name:nil]
                                                                                  name:nil];
                                                   MPSGraphTensor *z = [g divisionWithPrimaryTensor:r secondaryTensor:Dg name:nil];
                                                   MPSGraphTensor *rzn = dot(r, z);
                                                   MPSGraphTensor *be = [g divisionWithPrimaryTensor:rzn secondaryTensor:rz name:nil];
                                                   p = [g additionWithPrimaryTensor:z
                                                                    secondaryTensor:[g multiplicationWithPrimaryTensor:be secondaryTensor:p name:nil]
                                                                               name:nil];
                                                   return @[ x, r, p, rzn ];
                                               }
                                               name:nil];
    if (fin.count < 1u) return 0;
    MPSGraphTensor *u = [g reshapeTensor:fin[0]
                               withShape:@[ @(m->nez), nP, @(m->ney), nP, @(m->nex), nP ]
                                    name:nil];
    u = [g transposeTensor:u permutation:@[ @0, @2, @4, @1, @3, @5 ] name:nil];
    u = [g reshapeTensor:u withShape:@[ @(N) ] name:nil];
    return mg_finish(st, g, @[ phf, phu ], @[ u ]);
}

static MPSGraphTensorData *mg_td(id<MTLBuffer> buf, size_t len)
{
    if (buf.length == len * sizeof(float)) {
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                       shape:@[ @(len) ]
                                                    dataType:MPSDataTypeFloat32];
    }
    MPSNDArrayDescriptor *d =
        [MPSNDArrayDescriptor descriptorWithDataType:MPSDataTypeFloat32
                                               shape:@[ @(len) ]];
    MPSNDArray *arr = [[MPSNDArray alloc] initWithBuffer:buf offset:0 descriptor:d];
    if (arr == nil) return nil;
    return [[MPSGraphTensorData alloc] initWithMPSNDArray:arr];
}

// datas reordered to follow order (an executable's feeds or targets).
static NSArray *mg_perm(NSArray *order, NSArray *mine, NSArray *datas)
{
    NSMutableArray *r = [NSMutableArray arrayWithCapacity:order.count];
    for (MPSGraphTensor *tt in order) {
        const NSUInteger k = [mine indexOfObjectIdenticalTo:tt];
        if (k == NSNotFound) return nil;
        [r addObject:datas[k]];
    }
    return r;
}

static int mg_add_launch(dvs_state *st, NSMutableArray *launch, NSArray *ins,
                         NSArray *outs)
{
    if (ins.count != st->mg_feeds.count || outs.count != st->mg_res.count) return 0;
    NSMutableDictionary *fd = [NSMutableDictionary dictionary];
    NSMutableDictionary *rd = [NSMutableDictionary dictionary];
    for (NSUInteger k = 0; k < ins.count; k++) fd[st->mg_feeds[k]] = ins[k];
    for (NSUInteger k = 0; k < outs.count; k++) rd[st->mg_res[k]] = outs[k];
    NSArray *i1 = mg_perm(st->mg_ex1.feedTensors, st->mg_feeds, ins);
    NSArray *o1 = mg_perm(st->mg_ex1.targetTensors, st->mg_res, outs);
    NSArray *i0 = mg_perm(st->mg_ex0.feedTensors, st->mg_feeds, ins);
    NSArray *o0 = mg_perm(st->mg_ex0.targetTensors, st->mg_res, outs);
    if (i1 == nil || o1 == nil || i0 == nil || o0 == nil) return 0;
    [launch addObject:@[ fd, rd, i1, o1, i0, o0 ]];
    return 1;
}

static int mg_launches(dvs_state *st)
{
    NSMutableArray *launch = [NSMutableArray array];
    if (st->kind == DK_SIPG) {
        MPSGraphTensorData *f = mg_td(st->b_i0, st->len_in[0]);
        MPSGraphTensorData *u0 = mg_td(st->b_i1, st->len_in[1]);
        MPSGraphTensorData *u = mg_td(st->b_o0, st->len_out[0]);
        if (f == nil || u0 == nil || u == nil ||
            !mg_add_launch(st, launch, @[ f, u0 ], @[ u ])) {
            return 0;
        }
        st->mg_launch = launch;
        return 1;
    }
    const dvs_tape *t = &st->tape;
    for (uint32_t k = 0u; k < st->steps; k++) {
        NSMutableArray *ins = [NSMutableArray array], *outs = [NSMutableArray array];
        for (int s = 0; s < t->n_in; s++) {
            id<MTLBuffer> b = dvs_bin(st, s);
            if (s == 0 && k > 0u) b = ((k - 1u) & 1u) ? st->b_pb : st->b_pa;
            MPSGraphTensorData *d = mg_td(b, st->len_in[s]);
            if (d == nil) return 0;
            [ins addObject:d];
        }
        for (int s = 0; s < t->n_out; s++) {
            id<MTLBuffer> b = dvs_bout(st, s);
            if (s == 0 && k + 1u < st->steps) b = (k & 1u) ? st->b_pb : st->b_pa;
            MPSGraphTensorData *d = mg_td(b, st->len_out[s]);
            if (d == nil) return 0;
            [outs addObject:d];
        }
        if (!mg_add_launch(st, launch, ins, outs)) return 0;
    }
    st->mg_launch = launch;
    return 1;
}

static bm_status mg_run(dvs_state *st, dvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_dvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    const int ex = c == DC_MPSG_EX_L1 || c == DC_MPSG_EX_L0;
    MPSGraphExecutable *exe = c == DC_MPSG_EX_L1 ? st->mg_ex1 : st->mg_ex0;
    MPSGraphExecutionDescriptor *ed = c == DC_MPSG_L1 ? st->mg_ed1 : st->mg_ed0;
    const NSUInteger io = c == DC_MPSG_EX_L1 ? 2u : 4u;
    for (NSArray *l in st->mg_launch) {
        if (ex) {
            [exe encodeToCommandBuffer:mcb
                           inputsArray:l[io]
                          resultsArray:l[io + 1u]
                   executionDescriptor:nil];
        } else {
            [st->mg encodeToCommandBuffer:mcb
                                    feeds:l[0]
                         targetOperations:nil
                        resultsDictionary:l[1]
                      executionDescriptor:ed];
        }
    }
    return dvs_wait(mcb);
}

// ---------------------------------------------------------------------------
// Ours and the base side
// ---------------------------------------------------------------------------

static void dvs_release(void *ptr)
{
    dvs_state *st = (dvs_state *)ptr;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_dg_free(st->eng);
        st->o_i0 = nil;
        st->o_i1 = nil;
        st->o_i2 = nil;
        st->o_o0 = nil;
        st->o_o1 = nil;
        st->o_work = nil;
        st->o_sum = nil;
        st->o_kappa = nil;
        st->b_i0 = nil;
        st->b_i1 = nil;
        st->b_i2 = nil;
        st->b_o0 = nil;
        st->b_o1 = nil;
        st->b_pa = nil;
        st->b_pb = nil;
        exec_free(st->xf);
        sipg_free(st->sg);
        tp_free(&st->tape);
        st->mg_launch = nil;
        st->mg_ex1 = nil;
        st->mg_ex0 = nil;
        st->mg_ed1 = nil;
        st->mg_ed0 = nil;
        st->mg_feeds = nil;
        st->mg_res = nil;
        st->mg = nil;
        free(st);
    }
}

static bm_status run_ours_once(dvs_state *st, int with_summary)
{
    // info and the summary stay NULL inside every timed call.
    switch (st->kind) {
    case DK_VOLUME:
        return bm_gpu_dg_volume_rhs_f32(st->eng, st->m.E, (__bridge void *)st->o_i0,
                                        (__bridge void *)st->o_i1,
                                        (__bridge void *)st->o_o0, &st->vp, NULL);
    case DK_FILTER:
        return bm_gpu_dg_modal_filter_f32(st->eng, st->m.E, (__bridge void *)st->o_i0,
                                          (__bridge void *)st->o_o0,
                                          (__bridge void *)st->o_o1, &st->fp, NULL);
    default:
        break;
    }
    id<MTLCommandBuffer> cb = [g_dvs_q commandBuffer];
    if (cb == nil) return BM_ERR_METAL;
    // The solve and the steps update their state in place: each call starts
    // again from the same initial state.
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    if (bl == nil) return BM_ERR_METAL;
    id<MTLBuffer> init = st->kind == DK_SIPG ? st->o_i1 : st->o_i0;
    [bl copyFromBuffer:init
          sourceOffset:0
              toBuffer:st->o_work
     destinationOffset:0
                  size:st->len_out[0] * sizeof(float)];
    [bl endEncoding];
    void *sum = with_summary ? (__bridge void *)st->o_sum : NULL;
    bm_status s;
    if (st->kind == DK_SIPG) {
        s = bm_gpu_dg_sipg_solve_f32_encode(st->eng, (__bridge void *)cb,
                                            (__bridge void *)st->o_kappa, 0,
                                            (__bridge void *)st->o_i0, 0,
                                            (__bridge void *)st->o_work, 0, sum, 0,
                                            &st->sp);
    } else if (st->kind == DK_ACOUSTIC) {
        s = bm_gpu_dg_acoustic_step_f32_encode(st->eng, (__bridge void *)cb,
                                               (__bridge void *)st->o_work, 0,
                                               (__bridge void *)st->o_i1, 0,
                                               (__bridge void *)st->o_i2, 0, sum, 0,
                                               &st->ap);
    } else {
        s = bm_gpu_dg_euler_step_f32_encode(st->eng, (__bridge void *)cb,
                                            (__bridge void *)st->o_work, 0,
                                            (__bridge void *)st->o_i1, 0, sum, 0,
                                            &st->ep);
    }
    const bm_status ws = dvs_wait(cb);
    if (s != BM_OK) return s;
    if (ws != BM_OK) return ws;
    if (with_summary) {
        const uint32_t code = ((const uint32_t *)st->o_sum.contents)[2];
        if (code == 1u) return BM_ERR_NONFINITE;
        if (code == 2u) return BM_ERR_RANGE;
    }
    return BM_OK;
}

static void run_tape(dvs_state *st, dvs_kfn fn)
{
    dvs_exec *x = st->xf;
    const dvs_tape *t = &st->tape;
    for (int s = 1; s < t->n_in; s++) x->in[s] = dvs_f(dvs_bin(st, s));
    if (t->n_out > 1) x->out[1] = dvs_f(st->b_o1);
    const float *cur = dvs_f(st->b_i0);
    for (uint32_t k = 0u; k < st->steps; k++) {
        float *dst = k + 1u == st->steps ? dvs_f(st->b_o0)
                                         : dvs_f((k & 1u) ? st->b_pb : st->b_pa);
        x->in[0] = cur;
        x->out[0] = dst;
        exec_run(x, fn);
        cur = dst;
    }
}

static bm_status run_base_cand(dvs_state *st, dvs_cand c)
{
    if (dvs_is_mpsg(c)) return mg_run(st, c);
    if (st->kind == DK_SIPG) {
        if (c == DC_VDSP) {
            sipg_run_vdsp(st->sg, dvs_f(st->b_i0), dvs_f(st->b_i1), dvs_f(st->b_o0));
        } else {
            dvs_pcg_f(st->sg, dvs_f(st->b_i0), dvs_f(st->b_i1), dvs_f(st->b_o0),
                      st->sg->wk);
        }
        return BM_OK;
    }
    run_tape(st, c == DC_VDSP ? dvs_kernel_v : dvs_kernel_f);
    return BM_OK;
}

static const char *dvs_cand_name(const dvs_state *st, dvs_cand c)
{
    switch (c) {
    case DC_GCD: return "gcd.10c";
    case DC_VDSP: return st->kind == DK_SIPG ? "cblas_sgemm+vdsp" : "cblas_sgemm+vdsp+vforce.10c";
    case DC_MPSG_L1: return "mpsg.L1.ev";
    case DC_MPSG_L0: return "mpsg.L0.ev";
    case DC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case DC_MPSG_EX_L0: return "mpsg.exL0.ev";
    }
    return "unknown";
}

static bm_status dvs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    dvs_state *st = (dvs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status ms = side == VS_OURS ? run_ours_once(st, 0)
                                             : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// Relative L2 error of got against ref; NaN when got holds a non-finite.
static double dvs_rel_l2(const float *got, const float *ref, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) return NAN;
        const double d = (double)got[i] - (double)ref[i];
        e2 += d * d;
        r2 += (double)ref[i] * (double)ref[i];
    }
    return r2 > 0.0 ? sqrt(e2 / r2) : sqrt(e2);
}

static void dvs_verify(const dvs_state *st, float *out0, float *out1,
                       const float *ref0, const float *ref1, int corrupt,
                       int *pass, char *chk, size_t chk_sz)
{
    if (corrupt) out0[0] = NAN;
    const double r0 = dvs_rel_l2(out0, ref0, st->len_out[0]);
    switch (st->kind) {
    case DK_VOLUME:
        *pass = isfinite(r0) && r0 <= DVS_TOL_VOLUME;
        snprintf(chk, chk_sz, "rel_l2 r=%.2e", r0);
        break;
    case DK_FILTER: {
        const double r1 = dvs_rel_l2(out1, ref1, st->len_out[1]);
        *pass = isfinite(r0) && isfinite(r1) && r0 <= DVS_TOL_FILTER &&
                r1 <= DVS_TOL_SENSOR;
        snprintf(chk, chk_sz, "rel_l2 u=%.2e S=%.2e", r0, r1);
        break;
    }
    case DK_SIPG:
        *pass = isfinite(r0) && r0 <= DVS_TOL_SIPG;
        snprintf(chk, chk_sz, "rel_l2 u=%.2e", r0);
        break;
    case DK_ACOUSTIC:
        *pass = isfinite(r0) && r0 <= DVS_TOL_ACOUSTIC;
        snprintf(chk, chk_sz, "rel_l2 q=%.2e", r0);
        break;
    default:
        *pass = isfinite(r0) && r0 <= DVS_TOL_EULER;
        snprintf(chk, chk_sz, "rel_l2 U=%.2e", r0);
        break;
    }
}

// The reference: the tape (or the Kronecker PCG) in double from the float
// inputs, converted to float once at the end.
static int dvs_reference(dvs_state *st, float *ref0, float *ref1)
{
    if (st->kind == DK_SIPG) {
        const size_t N = st->sg->N;
        double *f = (double *)malloc(N * sizeof(double));
        double *u0 = (double *)malloc(N * sizeof(double));
        double *u = (double *)malloc(N * sizeof(double));
        double *wk = (double *)malloc(5u * N * sizeof(double));
        const int ok = f && u0 && u && wk;
        if (ok) {
            const float *ff = dvs_f(st->b_i0), *fu = dvs_f(st->b_i1);
            for (size_t i = 0u; i < N; i++) {
                f[i] = ff[i];
                u0[i] = fu[i];
            }
            dvs_pcg_d(st->sg, f, u0, u, wk);
            for (size_t i = 0u; i < N; i++) ref0[i] = (float)u[i];
        }
        free(f);
        free(u0);
        free(u);
        free(wk);
        return ok;
    }
    const dvs_tape *t = &st->tape;
    dvs_exec *x = exec_plan(t, &st->m, 1);
    if (x == NULL) return 0;
    double *din[DVS_SLOTS] = {NULL, NULL, NULL, NULL};
    double *dout[DVS_SLOTS] = {NULL, NULL, NULL, NULL};
    double *pa = NULL, *pb = NULL;
    int ok = exec_alloc(x, &st->bs);
    for (int s = 0; s < t->n_in && ok; s++) {
        din[s] = (double *)malloc(st->len_in[s] * sizeof(double));
        ok = din[s] != NULL;
        if (ok) {
            const float *src = dvs_f(dvs_bin(st, s));
            for (size_t i = 0u; i < st->len_in[s]; i++) din[s][i] = src[i];
        }
    }
    for (int s = 0; s < t->n_out && ok; s++) {
        dout[s] = (double *)malloc(st->len_out[s] * sizeof(double));
        ok = dout[s] != NULL;
    }
    if (ok && st->steps > 1u) {
        pa = (double *)malloc(st->len_out[0] * sizeof(double));
        pb = (double *)malloc(st->len_out[0] * sizeof(double));
        ok = pa != NULL && pb != NULL;
    }
    if (ok) {
        for (int s = 1; s < t->n_in; s++) x->in[s] = din[s];
        if (t->n_out > 1) x->out[1] = dout[1];
        const double *cur = din[0];
        for (uint32_t k = 0u; k < st->steps; k++) {
            double *dst = k + 1u == st->steps ? dout[0] : ((k & 1u) ? pb : pa);
            x->in[0] = cur;
            x->out[0] = dst;
            exec_run(x, dvs_kernel_d);
            cur = dst;
        }
        for (size_t i = 0u; i < st->len_out[0]; i++) ref0[i] = (float)dout[0][i];
        if (t->n_out > 1 && ref1 != NULL) {
            for (size_t i = 0u; i < st->len_out[1]; i++) ref1[i] = (float)dout[1][i];
        }
    }
    for (int s = 0; s < DVS_SLOTS; s++) {
        free(din[s]);
        free(dout[s]);
    }
    free(pa);
    free(pb);
    exec_free(x);
    return ok;
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

// Node coordinates of the brick [0, 1]^3, optionally warped by a periodic
// sine map so every element is curved.
static void dvs_xyz(const dvs_state *st, int warp, float *xyz)
{
    const dvs_mesh *m = &st->m;
    const dvs_basis *bs = &st->bs;
    const uint32_t nn = m->nn;
    dvs_par(m->E, ^(size_t lo, size_t hi) {
        for (size_t e = lo; e < hi; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                double X[3], Y[3];
                dvs_coords(m, bs, (uint32_t)e, n, X);
                const double A = warp ? 0.03 : 0.0;
                Y[0] = X[0] + A * sin(DVS_TWO_PI * X[1]) * sin(DVS_TWO_PI * X[2]);
                Y[1] = X[1] + A * sin(DVS_TWO_PI * X[2]) * sin(DVS_TWO_PI * X[0]);
                Y[2] = X[2] + A * sin(DVS_TWO_PI * X[0]) * sin(DVS_TWO_PI * X[1]);
                for (int d = 0; d < 3; d++) xyz[(e * 3u + (size_t)d) * nn + n] = (float)Y[d];
            }
        }
    });
}

static void dvs_init_state(const dvs_state *st, float *u, float *mat)
{
    const dvs_mesh *m = &st->m;
    const dvs_basis *bs = &st->bs;
    const uint32_t nn = m->nn;
    const dvs_kind kind = st->kind;
    const uint32_t nc = st->nc;
    const float gamma = st->ep.gamma;
    dvs_par(m->E, ^(size_t lo, size_t hi) {
        uint64_t rng = (uint64_t)DVS_SEED ^ ((uint64_t)lo * 0x9E3779B97F4A7C15ull);
        for (size_t e = lo; e < hi; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                double X[3];
                dvs_coords(m, bs, (uint32_t)e, n, X);
                const double sx = sin(DVS_TWO_PI * X[0]), sy = sin(DVS_TWO_PI * X[1]);
                const double sz = sin(DVS_TWO_PI * X[2]);
                if (kind == DK_VOLUME || kind == DK_FILTER) {
                    for (uint32_t c = 0u; c < nc; c++) {
                        double v = sin(DVS_TWO_PI * (X[0] + 0.13 * c)) * cos(DVS_TWO_PI * X[1]) +
                                   0.5 * cos(DVS_TWO_PI * (X[1] + X[2]) + c) + 0.1 * c;
                        if (kind == DK_FILTER) v += 0.05 * (2.0 * dvs_u01(&rng) - 1.0);
                        u[((e * nc) + c) * nn + n] = (float)v;
                    }
                } else if (kind == DK_ACOUSTIC) {
                    float *q = u + e * 4u * nn;
                    q[n] = (float)(cos(DVS_TWO_PI * (X[0] + X[1])) + 0.5 * sz);
                    q[nn + n] = (float)(0.3 * sy);
                    q[2u * nn + n] = (float)(0.3 * cos(DVS_TWO_PI * X[2]));
                    q[3u * nn + n] = (float)(0.2 * sx);
                } else if (kind == DK_EULER) {
                    float *q = u + e * 5u * nn;
                    const double r = 1.0 + 0.2 * sin(DVS_TWO_PI * (X[0] + X[1] + X[2]));
                    const double v[3] = {0.3 + 0.05 * sy, -0.2 + 0.05 * sz, 0.15 + 0.05 * sx};
                    const double p = 1.0 + 0.1 * cos(DVS_TWO_PI * (X[0] - X[1]));
                    q[n] = (float)r;
                    for (int b = 0; b < 3; b++) q[(size_t)(1 + b) * nn + n] = (float)(r * v[b]);
                    q[4u * nn + n] = (float)(p / ((double)gamma - 1.0) +
                                            0.5 * r * (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
                } else {
                    u[e * nn + n] = (float)(3.0 * DVS_PI * DVS_PI * sin(DVS_PI * X[0]) *
                                            sin(DVS_PI * X[1]) * sin(DVS_PI * X[2]));
                }
            }
            if (kind == DK_ACOUSTIC && mat != NULL) {
                mat[2u * e] = (float)(0.8 + 0.4 * dvs_u01(&rng));
                mat[2u * e + 1u] = (float)(0.8 + 0.4 * dvs_u01(&rng));
            }
        }
    });
}

static bm_status dvs_fail(dvs_state *st, bm_status s, float *ref0, float *ref1,
                          char *message, size_t message_size, const char *what)
{
    if (what != NULL) snprintf(message, message_size, "%s", what);
    free(ref0);
    free(ref1);
    dvs_release(st);
    return s;
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

bm_status vs_dg_prepare(const vs_request *request, vs_pair *pair, char *message,
                        size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        dvs_kind kind;
        bm_dg_mode mode;
        int want_dims;
        const char *nm = request->name;
        if (strcmp(nm, "dg.hetero.volume_rhs.f32") == 0) {
            kind = DK_VOLUME;
            mode = BM_DG_HETERO;
            want_dims = 2;
        } else if (strcmp(nm, "dg.hetero.modal_filter.f32") == 0) {
            kind = DK_FILTER;
            mode = BM_DG_HETERO;
            want_dims = 2;
        } else if (strcmp(nm, "gpu.dg.sipg_solve.f32") == 0) {
            kind = DK_SIPG;
            mode = BM_DG_GPU;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.dg.acoustic_step.f32") == 0) {
            kind = DK_ACOUSTIC;
            mode = BM_DG_GPU;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.dg.euler_step.f32") == 0) {
            kind = DK_EULER;
            mode = BM_DG_GPU;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.dg.volume_rhs.f32") == 0) {
            kind = DK_VOLUME;
            mode = BM_DG_GPU;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown dg case %s", nm);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s expects %d dimension(s)", nm,
                     want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size,
                         "dimension %d out of uint32 range", i);
                return BM_ERR_RANGE;
            }
        }
        const uint32_t E = (uint32_t)request->dims[0];
        const uint32_t p = (uint32_t)request->dims[1];
        const uint32_t s3 = want_dims > 2 ? (uint32_t)request->dims[2] : 1u;
        if (p < BM_DG_MIN_P || p > BM_DG_MAX_P) {
            snprintf(message, message_size, "p %u outside [%u, %u]", p,
                     BM_DG_MIN_P, BM_DG_MAX_P);
            return BM_ERR_RANGE;
        }
        if (E > BM_DG_MAX_ELEMS) {
            snprintf(message, message_size, "%u elements exceed %u", E,
                     BM_DG_MAX_ELEMS);
            return BM_ERR_RANGE;
        }
        dvs_mesh m;
        memset(&m, 0, sizeof m);
        m.E = E;
        m.p = p;
        m.np = p + 1u;
        m.nn = m.np * m.np * m.np;
        m.nf = m.np * m.np;
        dvs_factor(E, &m.nex, &m.ney, &m.nez);
        const bm_dg_mesh mesh = {p, m.nex, m.ney, m.nez};
        bm_status ms = bm_dg_mesh_check(&mesh);
        if (ms != BM_OK) {
            snprintf(message, message_size,
                     "%u elements split as %ux%ux%u leave the mesh limits", E,
                     m.nex, m.ney, m.nez);
            return ms;
        }
        const uint32_t nc = kind == DK_EULER ? 5u : (kind == DK_SIPG ? 1u : DVS_COMPS);
        if ((uint64_t)E * nc * m.nn > BM_DG_MAX_ENTRIES) {
            snprintf(message, message_size, "%u elements at p %u exceed %u entries",
                     E, p, BM_DG_MAX_ENTRIES);
            return BM_ERR_RANGE;
        }

        // Problem parameters, checked by the engine's own validators.
        const double hmin = 1.0 / (double)(m.nex > m.ney ? (m.nex > m.nez ? m.nex : m.nez)
                                                        : (m.ney > m.nez ? m.ney : m.nez));
        const double np2 = (double)m.np * (double)m.np;
        bm_dg_volume_params vp;
        bm_dg_filter_params fp;
        bm_dg_sipg_params sp;
        bm_dg_acoustic_params ap;
        bm_dg_euler_params ep;
        memset(&vp, 0, sizeof vp);
        memset(&fp, 0, sizeof fp);
        memset(&sp, 0, sizeof sp);
        memset(&ap, 0, sizeof ap);
        memset(&ep, 0, sizeof ep);
        vp.p = p;
        vp.n_comp = nc;
        vp.velocity[0] = 0.6f;
        vp.velocity[1] = -0.35f;
        vp.velocity[2] = 0.25f;
        fp.p = p;
        fp.n_comp = nc;
        fp.alpha = 36.0f;
        fp.order = 16.0f;
        fp.cutoff = 0u;
        fp.sensor_comp = 0u;
        sp.mesh = mesh;
        for (int a = 0; a < 3; a++) {
            sp.length[a] = 1.0f;
            sp.bc[a] = BM_DG_BC_DIRICHLET;
            ap.bc[a] = BM_DG_BC_PERIODIC;
            ep.bc[a] = BM_DG_BC_PERIODIC;
        }
        sp.lambda = 0.0f;
        sp.penalty = 4.0f;
        sp.max_iters = s3;
        sp.tol = 0.0f;
        ap.mesh = mesh;
        ap.flux = BM_DG_FLUX_UPWIND;
        ap.dt = (float)(0.3 * hmin / (1.2 * np2));
        ap.n_steps = s3;
        ep.mesh = mesh;
        ep.gamma = 1.4f;
        ep.split = BM_DG_SPLIT_PIROZZOLI;
        ep.flux = BM_DG_FLUX_RUSANOV;
        ep.dt = (float)(0.2 * hmin / (2.0 * np2));
        ep.n_steps = s3;
        ep.av_max = 0.0f;
        ep.sensor_s0 = -4.0f;
        ep.sensor_kappa = 1.0f;
        switch (kind) {
        case DK_VOLUME: ms = bm_dg_volume_params_check(&vp); break;
        case DK_FILTER: ms = bm_dg_filter_params_check(&fp); break;
        case DK_SIPG: ms = bm_dg_sipg_params_check(&sp); break;
        case DK_ACOUSTIC: ms = bm_dg_acoustic_params_check(&ap); break;
        default: ms = bm_dg_euler_params_check(&ep); break;
        }
        if (ms != BM_OK) {
            snprintf(message, message_size, "%s parameters out of range (%d)", nm,
                     (int)ms);
            return ms;
        }

        double sig[8];
        for (uint32_t k = 0u; k <= p; k++) {
            if (k <= fp.cutoff) {
                sig[k] = 1.0;
            } else {
                const double xs = (double)(k - fp.cutoff) / (double)(p - fp.cutoff);
                sig[k] = exp(-(double)fp.alpha * pow(xs, (double)fp.order));
            }
        }
        dvs_state *st = (dvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->m = m;
        st->nc = nc;
        st->steps = (kind == DK_ACOUSTIC || kind == DK_EULER) ? s3 : 1u;
        st->vp = vp;
        st->fp = fp;
        st->sp = sp;
        st->ap = ap;
        st->ep = ep;
        if (!dvs_basis_build(&st->bs, p, sig)) {
            return dvs_fail(st, BM_ERR_RANGE, NULL, NULL, message, message_size,
                            "could not build the GLL basis");
        }
        const size_t nodes = (size_t)E * m.nn;
        switch (kind) {
        case DK_VOLUME:
            st->len_in[0] = nodes * nc;
            st->len_in[1] = nodes * 10u;
            st->len_out[0] = nodes * nc;
            break;
        case DK_FILTER:
            st->len_in[0] = nodes * nc;
            st->len_out[0] = nodes * nc;
            st->len_out[1] = E;
            break;
        case DK_SIPG:
            st->len_in[0] = nodes;
            st->len_in[1] = nodes;
            st->len_out[0] = nodes;
            break;
        case DK_ACOUSTIC:
            st->len_in[0] = nodes * 4u;
            st->len_in[1] = (size_t)E * 2u;
            st->len_in[2] = nodes * 10u;
            st->len_out[0] = nodes * 4u;
            break;
        default:
            st->len_in[0] = nodes * 5u;
            st->len_in[1] = nodes * 10u;
            st->len_out[0] = nodes * 5u;
            break;
        }

        // Tape and plan first: they size the replay storage.
        const float iw = (float)(1.0 / st->bs.w[0]);
        uint64_t est = 0u;
        size_t io = 0u;
        for (int s = 0; s < DVS_SLOTS; s++) io += st->len_in[s] + st->len_out[s];
        est += (uint64_t)io * 4u * 3u;
        if (kind == DK_SIPG) {
            const uint64_t na = (uint64_t)m.np * (m.nex > m.ney ? (m.nex > m.nez ? m.nex : m.nez)
                                                                 : (m.ney > m.nez ? m.ney : m.nez));
            est += (uint64_t)nodes * (8u * 4u + 13u * 4u + 2u * 8u + 7u * 8u + 4u) +
                   3u * na * na * 12u;
        } else {
            dvs_tape *T = &st->tape;
            if (kind == DK_VOLUME) {
                tp_build_volume(T, nc, vp.velocity);
            } else if (kind == DK_FILTER) {
                tp_build_filter(T, nc, fp.sensor_comp);
            } else if (kind == DK_ACOUSTIC) {
                tp_build_acoustic(T, ap.dt, iw);
            } else {
                tp_build_euler(T, ep.gamma, ep.dt, iw);
            }
            if (T->fail) {
                return dvs_fail(st, BM_ERR_MEMORY, NULL, NULL, message, message_size,
                                "could not build the tape");
            }
            st->xf = exec_plan(T, &m, 0);
            if (st->xf == NULL) {
                return dvs_fail(st, BM_ERR_MEMORY, NULL, NULL, message, message_size,
                                "out of memory");
            }
            const uint64_t maps = (uint64_t)E * m.nf * 6u * 8u +
                                  (uint64_t)st->xf->C * m.nn * m.np * 4u * 8u;
            // Float replay, double reference, and MPSGraph intermediates.
            est += (uint64_t)st->xf->bytes * 3u + maps +
                   (uint64_t)st->xf->bytes * 2u + (uint64_t)io * 8u;
        }
        if (est > DVS_MAX_RAM_BYTES) {
            return dvs_fail(st, BM_ERR_RANGE, NULL, NULL, message, message_size,
                            "requested size exceeds 6 GiB memory cap");
        }

        ms = dvs_open_metal(message, message_size);
        if (ms != BM_OK) return dvs_fail(st, ms, NULL, NULL, message, message_size, NULL);
        ms = bm_gpu_dg_create((__bridge void *)g_dvs_dev, (__bridge void *)g_dvs_q,
                              mode, &st->eng, message, message_size);
        if (ms != BM_OK) return dvs_fail(st, ms, NULL, NULL, message, message_size, NULL);

        // Ours and the base each get their own shared buffers.
        id<MTLBuffer> oi[3] = {nil, nil, nil}, bi[3] = {nil, nil, nil};
        int ok = 1;
        for (int s = 0; s < 3 && ok; s++) {
            if (st->len_in[s] == 0u) continue;
            oi[s] = dvs_alloc_shared(st->len_in[s] * 4u);
            bi[s] = dvs_alloc_shared(st->len_in[s] * 4u);
            ok = oi[s] != nil && bi[s] != nil;
        }
        st->o_i0 = oi[0];
        st->o_i1 = oi[1];
        st->o_i2 = oi[2];
        st->b_i0 = bi[0];
        st->b_i1 = bi[1];
        st->b_i2 = bi[2];
        if (ok) {
            st->b_o0 = dvs_alloc_shared(st->len_out[0] * 4u);
            st->o_sum = dvs_alloc_shared(BM_DG_SUMMARY_WORDS * 4u);
            ok = st->b_o0 != nil && st->o_sum != nil;
        }
        if (ok && (kind == DK_VOLUME || kind == DK_FILTER)) {
            st->o_o0 = dvs_alloc_shared(st->len_out[0] * 4u);
            ok = st->o_o0 != nil;
        } else if (ok) {
            st->o_work = dvs_alloc_shared(st->len_out[0] * 4u);
            ok = st->o_work != nil;
        }
        if (ok && st->len_out[1] > 0u) {
            st->o_o1 = dvs_alloc_shared(st->len_out[1] * 4u);
            st->b_o1 = dvs_alloc_shared(st->len_out[1] * 4u);
            ok = st->o_o1 != nil && st->b_o1 != nil;
        }
        if (ok && st->steps > 1u) {
            st->b_pa = dvs_alloc_shared(st->len_out[0] * 4u);
            st->b_pb = dvs_alloc_shared(st->len_out[0] * 4u);
            ok = st->b_pa != nil && st->b_pb != nil;
        }
        if (ok && kind == DK_SIPG) {
            st->o_kappa = dvs_alloc_shared((size_t)E * 4u);
            ok = st->o_kappa != nil;
        }
        if (!ok) return dvs_fail(st, BM_ERR_MEMORY, NULL, NULL, message, message_size, "out of memory");

        // Inputs, written once to the base copies and mirrored into ours.
        if (kind == DK_SIPG) {
            dvs_init_state(st, dvs_f(st->b_i0), NULL);
            memset(dvs_f(st->b_i1), 0, st->len_in[1] * 4u);
            float *kp = dvs_f(st->o_kappa);
            for (uint32_t e = 0u; e < E; e++) kp[e] = 1.0f;
        } else {
            const int geom_slot = kind == DK_ACOUSTIC ? 2 : (kind == DK_FILTER ? -1 : 1);
            if (geom_slot >= 0) {
                float *xyz = (float *)malloc(nodes * 3u * sizeof(float));
                if (xyz == NULL) {
                    return dvs_fail(st, BM_ERR_MEMORY, NULL, NULL, message, message_size, "out of memory");
                }
                dvs_xyz(st, 1, xyz);
                ms = bm_dg_geometry_f32(p, E, xyz, dvs_f(dvs_bin(st, geom_slot)), 0u);
                free(xyz);
                if (ms != BM_OK) {
                    return dvs_fail(st, ms, NULL, NULL, message, message_size,
                                    "the warped mesh geometry left its range");
                }
            }
            dvs_init_state(st, dvs_f(st->b_i0), kind == DK_ACOUSTIC ? dvs_f(st->b_i1) : NULL);
        }
        for (int s = 0; s < 3; s++) {
            if (st->len_in[s] > 0u) {
                memcpy(dvs_f(oi[s]), dvs_f(bi[s]), st->len_in[s] * 4u);
            }
        }

        // Base replay storage.
        if (kind == DK_SIPG) {
            st->sg = sipg_new(&m, &st->bs, &sp);
            ok = st->sg != NULL;
        } else {
            ok = exec_alloc(st->xf, &st->bs) && exec_vdsp_init(st->xf);
        }
        float *ref0 = ok ? (float *)malloc(st->len_out[0] * sizeof(float)) : NULL;
        float *ref1 = ok && st->len_out[1] > 0u
                          ? (float *)malloc(st->len_out[1] * sizeof(float))
                          : NULL;
        if (!ok || ref0 == NULL || (st->len_out[1] > 0u && ref1 == NULL)) {
            return dvs_fail(st, BM_ERR_MEMORY, ref0, ref1, message, message_size, "out of memory");
        }
        if (!dvs_reference(st, ref0, ref1)) {
            return dvs_fail(st, BM_ERR_MEMORY, ref0, ref1, message, message_size, "out of memory");
        }

        // MPSGraph: the whole solve, or one step launched once per step.
        st->has_mpsg = kind == DK_SIPG ? mg_build_sipg(st) : mg_build_tape(st);
        if (st->has_mpsg) st->has_mpsg = mg_launches(st);

        // Ours once, every output checked.
        ms = run_ours_once(st, 1);
        if (ms != BM_OK) {
            char what[96];
            snprintf(what, sizeof what, "ours execution failed (%d)", (int)ms);
            return dvs_fail(st, ms, ref0, ref1, message, message_size, what);
        }
        if (kind == DK_SIPG) {
            const uint32_t done = ((const uint32_t *)st->o_sum.contents)[3];
            if (done != st->sp.max_iters) {
                char what[96];
                snprintf(what, sizeof what, "ours stopped after %u of %u iterations",
                         done, st->sp.max_iters);
                return dvs_fail(st, BM_ERR_RANGE, ref0, ref1, message, message_size, what);
            }
        }
        {
            const int sync = kind == DK_VOLUME || kind == DK_FILTER;
            dvs_verify(st, dvs_f(sync ? st->o_o0 : st->o_work),
                       st->o_o1 != nil ? dvs_f(st->o_o1) : NULL, ref0, ref1,
                       request->corrupt == VS_OURS, &pair->check_pass[VS_OURS],
                       pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        }

        dvs_cand cands[6];
        int ncands = 0;
        cands[ncands++] = DC_GCD;
        cands[ncands++] = DC_VDSP;
        if (st->has_mpsg) {
            cands[ncands++] = DC_MPSG_L1;
            cands[ncands++] = DC_MPSG_L0;
            cands[ncands++] = DC_MPSG_EX_L1;
            cands[ncands++] = DC_MPSG_EX_L0;
        }
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const dvs_cand c = cands[ci];
            // A graph compiles on its first encode: keep that out of the trial.
            if (dvs_is_mpsg(c)) (void)run_base_cand(st, c);
            memset(dvs_f(st->b_o0), 0, st->len_out[0] * 4u);
            if (st->b_o1 != nil) memset(dvs_f(st->b_o1), 0, st->len_out[1] * 4u);
            const uint64_t vt0 = bm_cpu_now_ns();
            const bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                dvs_verify(st, dvs_f(st->b_o0), st->b_o1 != nil ? dvs_f(st->b_o1) : NULL,
                           ref0, ref1, request->corrupt == VS_BASE, &c_pass, c_chk,
                           sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    const uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 || (bm_cpu_now_ns() - w0 < DVS_TRIAL_WARM_NS &&
                                          w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[DVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < DVS_TRIAL_SAMPLES; r++) {
                        const uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) {
                            ok_s = 0;
                            break;
                        }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, DVS_TRIAL_SAMPLES, sizeof(double), dvs_cmp_double);
                        med_ns = samples[DVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            const char *cname = dvs_cand_name(st, c);
            if (tpos + 1u < sizeof pair->trials) {
                const size_t rem = sizeof pair->trials - tpos;
                const int nwr = snprintf(pair->trials + tpos, rem, "%s%s=%.4g",
                                         tpos > 0u ? " " : "", cname, med_ns);
                if (nwr > 0) {
                    tpos = (size_t)nwr < rem ? tpos + (size_t)nwr
                                             : sizeof pair->trials - 1u;
                }
            }
            const double sh = isfinite(med_ns) ? dvs_shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        free(ref0);
        free(ref1);
        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            dvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 dvs_cand_name(st, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s", best_chk);

        // Ideal work: one pass over inputs and outputs per stage, and the
        // sum-factorized arithmetic.
        const double nd = (double)nodes, dnp = (double)m.np, steps = (double)s3;
        switch (kind) {
        case DK_VOLUME:
            pair->bytes = nd * (2.0 * nc + 10.0) * 4.0;
            pair->flops = nd * (15.0 + nc * (6.0 * dnp + 6.0));
            break;
        case DK_FILTER:
            pair->bytes = nd * 2.0 * nc * 4.0 + (double)E * 4.0;
            pair->flops = nd * (nc * 12.0 * dnp + 6.0 * dnp + 8.0);
            break;
        case DK_SIPG:
            pair->bytes = steps * nd * 4.0 * 12.0;
            pair->flops = steps * nd * (12.0 * dnp + 30.0);
            break;
        case DK_ACOUSTIC:
            pair->bytes = steps * 5.0 * nd * 4.0 * 26.0;
            pair->flops = steps * 5.0 * nd * (24.0 * dnp + 120.0);
            break;
        default:
            pair->bytes = steps * 3.0 * nd * 4.0 * 25.0;
            pair->flops = steps * 3.0 * nd * (90.0 * dnp + 400.0);
            break;
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = dvs_sample;
        pair->release = dvs_release;
        return BM_OK;
    }
}

#else // DVS_KERNEL_PASS

static void DVS_KFN(const dvs_exec *x, int32_t i, uint32_t e0, uint32_t e1,
                    size_t w)
{
    const dvs_tape *t = x->t;
    const dvs_op *o = &t->ops[i];
    const uint32_t np = x->m.np, nn = x->m.nn, nf = x->m.nf;
    const size_t ce = (size_t)(e1 - e0);
    DVS_T *out = o->kind != VK_NONE ? (DVS_T *)dvs_ptr(x, i, e0, w) : NULL;
    const DVS_T *A = o->a >= 0 ? (const DVS_T *)dvs_ptr(x, o->a, e0, w) : NULL;
    const DVS_T *B = o->b >= 0 ? (const DVS_T *)dvs_ptr(x, o->b, e0, w) : NULL;
    const size_t len = ce * vk_elems(&x->m, o->kind);
    const DVS_T c = (DVS_T)o->imm;
    const int ax = o->axis;
    switch (o->opc) {
    case DO_IN: {
        const size_t nc = t->in_nc[o->arg];
        const DVS_T *src = (const DVS_T *)x->in[o->arg] + ((size_t)e0 * nc + o->comp) * nn;
        for (size_t e = 0u; e < ce; e++) {
            memcpy(out + e * nn, src + e * nc * nn, nn * sizeof(DVS_T));
        }
        break;
    }
    case DO_INE: {
        const size_t nc = t->in_nc[o->arg];
        const DVS_T *src = (const DVS_T *)x->in[o->arg] + (size_t)e0 * nc + o->comp;
        for (size_t e = 0u; e < ce; e++) out[e] = src[e * nc];
        break;
    }
    case DO_OUT: {
        const size_t nc = t->out_nc[o->arg];
        DVS_T *dst = (DVS_T *)x->out[o->arg] + ((size_t)e0 * nc + o->comp) * nn;
        for (size_t e = 0u; e < ce; e++) {
            memcpy(dst + e * nc * nn, A + e * nn, nn * sizeof(DVS_T));
        }
        break;
    }
    case DO_OUTE: {
        const size_t nc = t->out_nc[o->arg];
        DVS_T *dst = (DVS_T *)x->out[o->arg] + (size_t)e0 * nc + o->comp;
        for (size_t e = 0u; e < ce; e++) dst[e * nc] = A[e];
        break;
    }
    case DO_ADD:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] + B[k];
        break;
    case DO_SUB:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] - B[k];
        break;
    case DO_MUL:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] * B[k];
        break;
    case DO_DIV:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] / B[k];
        break;
    case DO_MAX:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] >= B[k] ? A[k] : B[k];
        break;
    case DO_ADDC:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] + c;
        break;
    case DO_MULC:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] * c;
        break;
    case DO_CDIV:
        for (size_t k = 0u; k < len; k++) out[k] = c / A[k];
        break;
    case DO_MAXC:
        for (size_t k = 0u; k < len; k++) out[k] = A[k] >= c ? A[k] : c;
        break;
    case DO_SQRT:
        for (size_t k = 0u; k < len; k++) out[k] = DVS_SQRT(A[k]);
        break;
    case DO_ABS:
        for (size_t k = 0u; k < len; k++) out[k] = DVS_FABS(A[k]);
        break;
    case DO_NEG:
        for (size_t k = 0u; k < len; k++) out[k] = -A[k];
        break;
    case DO_LOG10:
        for (size_t k = 0u; k < len; k++) out[k] = DVS_LOG10(A[k]);
        break;
    case DO_BCAST:
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t n = 0u; n < nn; n++) out[e * nn + n] = A[e];
        }
        break;
    case DO_ESUM:
        for (size_t e = 0u; e < ce; e++) {
            DVS_T s = 0;
            for (uint32_t n = 0u; n < nn; n++) s += A[e * nn + n];
            out[e] = s;
        }
        break;
    case DO_MULP: {
        const DVS_T *pt = DVS_X(x->fp, x->dp)[o->arg];
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t n = 0u; n < nn; n++) out[e * nn + n] = A[e * nn + n] * pt[n];
        }
        break;
    }
    case DO_APPLY: {
        const DVS_T *M = DVS_X(x->fm, x->dm)[o->arg];
        if (ax == 0) {
            const size_t rows = ce * nf;
            for (size_t r = 0u; r < rows; r++) {
                const DVS_T *xr = A + r * np;
                DVS_T *yr = out + r * np;
                for (uint32_t ii = 0u; ii < np; ii++) {
                    DVS_T s = 0;
                    for (uint32_t q = 0u; q < np; q++) s += M[ii * np + q] * xr[q];
                    yr[ii] = s;
                }
            }
        } else if (ax == 1) {
            const size_t blocks = ce * np;
            for (size_t bl = 0u; bl < blocks; bl++) {
                const DVS_T *xb = A + bl * nf;
                DVS_T *yb = out + bl * nf;
                for (uint32_t jj = 0u; jj < np; jj++) {
                    DVS_T *yr = yb + jj * np;
                    for (uint32_t ii = 0u; ii < np; ii++) yr[ii] = 0;
                    for (uint32_t q = 0u; q < np; q++) {
                        const DVS_T cm = M[jj * np + q];
                        const DVS_T *xr = xb + q * np;
                        for (uint32_t ii = 0u; ii < np; ii++) yr[ii] += cm * xr[ii];
                    }
                }
            }
        } else {
            for (size_t e = 0u; e < ce; e++) {
                const DVS_T *xe = A + e * nn;
                DVS_T *ye = out + e * nn;
                for (uint32_t kk = 0u; kk < np; kk++) {
                    DVS_T *yr = ye + kk * nf;
                    for (uint32_t s = 0u; s < nf; s++) yr[s] = 0;
                    for (uint32_t q = 0u; q < np; q++) {
                        const DVS_T cm = M[kk * np + q];
                        const DVS_T *xr = xe + q * nf;
                        for (uint32_t s = 0u; s < nf; s++) yr[s] += cm * xr[s];
                    }
                }
            }
        }
        break;
    }
    case DO_EXPN:
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const DVS_T v = A[e * nn + n];
                DVS_T *y = out + (e * nn + n) * np;
                for (uint32_t q = 0u; q < np; q++) y[q] = v;
            }
        }
        break;
    case DO_EXPM: {
        const uint32_t st = ax == 0 ? 1u : (ax == 1 ? np : nf);
        for (size_t e = 0u; e < ce; e++) {
            const DVS_T *xe = A + e * nn;
            for (uint32_t n = 0u; n < nn; n++) {
                const uint32_t ia = (n / st) % np, base = n - ia * st;
                DVS_T *y = out + (e * nn + n) * np;
                for (uint32_t q = 0u; q < np; q++) y[q] = xe[base + q * st];
            }
        }
        break;
    }
    case DO_CONTRACT: {
        const DVS_T *cp = DVS_X(x->fc, x->dc)[ax];
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t n = 0u; n < nn; n++) {
                const DVS_T *y = A + (e * nn + n) * np;
                const DVS_T *cn = cp + (size_t)n * np;
                DVS_T s = 0;
                for (uint32_t q = 0u; q < np; q++) s += cn[q] * y[q];
                out[e * nn + n] = s;
            }
        }
        break;
    }
    case DO_TRHI: {
        const uint16_t *fh = x->fhi[ax];
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t s = 0u; s < nf; s++) out[e * nf + s] = A[e * nn + fh[s]];
        }
        break;
    }
    case DO_TRLO: {
        const DVS_T *G = (const DVS_T *)x->gbuf[o->a];
        const int32_t *nb = x->nbp[ax];
        const uint16_t *fl = x->flo[ax];
        for (size_t e = 0u; e < ce; e++) {
            const DVS_T *ge = G + (size_t)nb[e0 + e] * nn;
            for (uint32_t s = 0u; s < nf; s++) out[e * nf + s] = ge[fl[s]];
        }
        break;
    }
    case DO_LIFTHI: {
        const uint16_t *fh = x->fhi[ax];
        memcpy(out, A, ce * nn * sizeof(DVS_T));
        for (size_t e = 0u; e < ce; e++) {
            for (uint32_t s = 0u; s < nf; s++) out[e * nn + fh[s]] += B[e * nf + s];
        }
        break;
    }
    case DO_LIFTLO: {
        const DVS_T *G = (const DVS_T *)x->gbuf[o->b];
        const int32_t *nb = x->nbm[ax];
        const uint16_t *fl = x->flo[ax];
        memcpy(out, A, ce * nn * sizeof(DVS_T));
        for (size_t e = 0u; e < ce; e++) {
            const DVS_T *ge = G + (size_t)nb[e0 + e] * nf;
            for (uint32_t s = 0u; s < nf; s++) out[e * nn + fl[s]] += ge[s];
        }
        break;
    }
    default:
        break;
    }
}

// Jacobi PCG on the Kronecker-sum operator from u0, iters iterations, the
// result in the DG layout. wk holds 5 N values.
static void DVS_PCG(const dvs_sipg *s, const DVS_T *f, const DVS_T *u0,
                    DVS_T *u, DVS_T *wk)
{
    const uint32_t Nx = s->n[0], Ny = s->n[1], Nz = s->n[2];
    const size_t N = s->N, rows = (size_t)Ny * Nz;
    DVS_T *const X = wk, *const R = wk + N, *const Pd = wk + 2u * N;
    DVS_T *const Q = wk + 3u * N, *const Z = wk + 4u * N;
    const DVS_T *const K0 = DVS_X(s->Kf[0], s->Kd[0]);
    const DVS_T *const K1 = DVS_X(s->Kf[1], s->Kd[1]);
    const DVS_T *const K2 = DVS_X(s->Kf[2], s->Kd[2]);
    const DVS_T *const m0 = DVS_X(s->mf[0], s->md[0]);
    const DVS_T *const m1 = DVS_X(s->mf[1], s->md[1]);
    const DVS_T *const m2 = DVS_X(s->mf[2], s->md[2]);
    const DVS_T *const W = DVS_X(s->Wf, s->Wd);
    const DVS_T *const dg = DVS_X(s->dgf, s->dgd);
    const DVS_T lam = (DVS_T)DVS_X(s->lam, s->lamd);
    const uint32_t *const t2g = s->t2g, *const g2t = s->g2t;
    double part_s[DVS_THREADS];
    double *const part = part_s;
    dispatch_queue_t gq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    void (^apply)(const DVS_T *, DVS_T *) = ^(const DVS_T *pv, DVS_T *qv) {
        dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
            const size_t r0 = rows * wi / DVS_THREADS, r1 = rows * (wi + 1u) / DVS_THREADS;
            double d = 0.0;
            for (size_t row = r0; row < r1; row++) {
                const uint32_t z = (uint32_t)(row / Ny), y = (uint32_t)(row % Ny);
                const DVS_T *pr = pv + row * Nx;
                DVS_T *qr = qv + row * Nx;
                const DVS_T wyz = m1[y] * m2[z];
                for (uint32_t xx = 0u; xx < Nx; xx++) {
                    DVS_T acc = 0;
                    const DVS_T *kr = K0 + (size_t)xx * Nx;
                    for (uint32_t q = s->blo[0][xx]; q < s->bhi[0][xx]; q++) acc += kr[q] * pr[q];
                    qr[xx] = acc * wyz + lam * m0[xx] * wyz * pr[xx];
                }
                for (uint32_t q = s->blo[1][y]; q < s->bhi[1][y]; q++) {
                    const DVS_T cc = K1[(size_t)y * Ny + q] * m2[z];
                    const DVS_T *pp = pv + ((size_t)z * Ny + q) * Nx;
                    for (uint32_t xx = 0u; xx < Nx; xx++) qr[xx] += cc * m0[xx] * pp[xx];
                }
                for (uint32_t q = s->blo[2][z]; q < s->bhi[2][z]; q++) {
                    const DVS_T cc = K2[(size_t)z * Nz + q] * m1[y];
                    const DVS_T *pp = pv + ((size_t)q * Ny + y) * Nx;
                    for (uint32_t xx = 0u; xx < Nx; xx++) qr[xx] += cc * m0[xx] * pp[xx];
                }
                for (uint32_t xx = 0u; xx < Nx; xx++) d += (double)pr[xx] * (double)qr[xx];
            }
            part[wi] = d;
        });
    };
    double (^total)(void) = ^double(void) {
        double sum = 0.0;
        for (uint32_t k = 0u; k < DVS_THREADS; k++) sum += part[k];
        return sum;
    };
    dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
        const size_t lo = N * wi / DVS_THREADS, hi = N * (wi + 1u) / DVS_THREADS;
        for (size_t i = lo; i < hi; i++) {
            X[i] = u0[t2g[i]];
            R[i] = f[t2g[i]] * W[i];
        }
    });
    apply(X, Q);
    dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
        const size_t lo = N * wi / DVS_THREADS, hi = N * (wi + 1u) / DVS_THREADS;
        double d = 0.0;
        for (size_t i = lo; i < hi; i++) {
            const DVS_T r = R[i] - Q[i];
            R[i] = r;
            const DVS_T z = r / dg[i];
            Pd[i] = z;
            d += (double)r * (double)z;
        }
        part[wi] = d;
    });
    double rz = total();
    for (uint32_t it = 0u; it < s->iters; it++) {
        apply(Pd, Q);
        const double pq = total();
        const DVS_T al = (DVS_T)(rz / pq);
        dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
            const size_t lo = N * wi / DVS_THREADS, hi = N * (wi + 1u) / DVS_THREADS;
            double d = 0.0;
            for (size_t i = lo; i < hi; i++) {
                X[i] += al * Pd[i];
                const DVS_T r = R[i] - al * Q[i];
                R[i] = r;
                const DVS_T z = r / dg[i];
                Z[i] = z;
                d += (double)r * (double)z;
            }
            part[wi] = d;
        });
        const double rzn = total();
        const DVS_T be = (DVS_T)(rzn / rz);
        rz = rzn;
        dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
            const size_t lo = N * wi / DVS_THREADS, hi = N * (wi + 1u) / DVS_THREADS;
            for (size_t i = lo; i < hi; i++) Pd[i] = Z[i] + be * Pd[i];
        });
    }
    dispatch_apply(DVS_THREADS, gq, ^(size_t wi) {
        const size_t lo = N * wi / DVS_THREADS, hi = N * (wi + 1u) / DVS_THREADS;
        for (size_t i = lo; i < hi; i++) u[i] = X[g2t[i]];
    });
}

#endif // DVS_KERNEL_PASS
