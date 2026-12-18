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

#include <baremetal/mhd.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define MVS_THREADS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 15000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull
#define MVS_MAX_RAM_BYTES (6ull << 30)
#define MVS_CHUNK 1024u
#define MVS_MPSG_CHUNK 262144u
#define MVS_PAR_MIN 32768u
#define MVS_WENO_EPS 1.0e-30f
#define MVS_DEGEN_REL 1.0e-6f
#define MVS_TWO_PI 6.28318530717958647692528676655900577

typedef enum mvs_kind {
    MK_HLLC = 0,
    MK_HLLD = 1,
    MK_RECON = 2,
    MK_EULER = 3,
    MK_MHD = 4,
    MK_ENSEMBLE = 5,
} mvs_kind;

typedef enum mvs_cand {
    MC_GCD = 0,
    MC_VDSP = 1,
    MC_MPSG_L1 = 2,
    MC_MPSG_L0 = 3,
    MC_MPSG_EX_L1 = 4,
    MC_MPSG_EX_L0 = 5,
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

// Runs fn over [0, n) split into MVS_THREADS contiguous parts on the GCD
// global queue, or inline when the range is small.
static void mvs_par(size_t n, size_t min_par,
                    void (^fn)(size_t lo, size_t hi, size_t w))
{
    if (n == 0u) return;
    if (n < min_par) {
        fn(0u, n, 0u);
        return;
    }
    dispatch_apply(MVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t w) {
                       const size_t lo = n * w / MVS_THREADS;
                       const size_t hi = n * (w + 1u) / MVS_THREADS;
                       if (hi > lo) fn(lo, hi, w);
                   });
}

// ---------------------------------------------------------------------------
// Tape: each algorithm written once as array operations, then replayed by a
// double-precision reference, by Accelerate vDSP/vForce, and as an MPSGraph.
// Arrays are cell fields over B grids of nz x ny x nx cells with nv
// components; per-grid scalars hold one value per grid; masks hold 0 or 1.
// ---------------------------------------------------------------------------

enum { MV_CELL = 0, MV_PG = 1, MV_MASK = 2 };

typedef enum mvs_opc {
    OP_IN = 0,
    OP_INFACE,
    OP_SLICE,
    OP_CAT,
    OP_ROLL,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_MAX,
    OP_MIN,
    OP_ADDC,
    OP_MULC,
    OP_CSUB,
    OP_CDIV,
    OP_SQRT,
    OP_ABS,
    OP_NEG,
    OP_GTC,
    OP_GEC,
    OP_LTC,
    OP_LEC,
    OP_LE,
    OP_SEL,
    OP_GMAX,
    OP_PGCDIV,
    OP_PGMUL,
    OP_OUT,
    OP_OUTFACE,
    OP_OUTFX,
} mvs_opc;

typedef struct mvs_op {
    uint8_t opc;
    uint8_t nv;
    uint8_t kind;
    int8_t axis;
    // Slice component, roll shift, I/O slot, or first CAT argument.
    int32_t k;
    int32_t a, b, c;
    float imm;
} mvs_op;

typedef struct mvs_tape {
    mvs_op *ops;
    int32_t *args;
    uint32_t n, cap, nargs, cap_args;
    int fail;
} mvs_tape;

static void tp_free(mvs_tape *t)
{
    free(t->ops);
    free(t->args);
    memset(t, 0, sizeof *t);
}

static mvs_op tp_mk(int opc, int nv, int kind)
{
    mvs_op o;
    memset(&o, 0, sizeof o);
    o.opc = (uint8_t)opc;
    o.nv = (uint8_t)nv;
    o.kind = (uint8_t)kind;
    o.a = o.b = o.c = -1;
    return o;
}

static int32_t tp_push(mvs_tape *t, mvs_op o)
{
    if (t->fail) return 0;
    if (t->n == t->cap) {
        const uint32_t nc = t->cap != 0u ? t->cap * 2u : 1024u;
        mvs_op *p = (mvs_op *)realloc(t->ops, (size_t)nc * sizeof *p);
        if (p == NULL) {
            t->fail = 1;
            return 0;
        }
        t->ops = p;
        t->cap = nc;
    }
    t->ops[t->n] = o;
    return (int32_t)t->n++;
}

static int tp_nv(const mvs_tape *t, int32_t v)
{
    return t->fail ? 1 : (int)t->ops[v].nv;
}

static int32_t tp_in(mvs_tape *t, int slot, int nv)
{
    mvs_op o = tp_mk(OP_IN, nv, MV_CELL);
    o.k = slot;
    return tp_push(t, o);
}

static int32_t tp_inface(mvs_tape *t, int axis)
{
    mvs_op o = tp_mk(OP_INFACE, 1, MV_CELL);
    o.axis = (int8_t)axis;
    o.k = 1;
    return tp_push(t, o);
}

static int32_t tp_slice(mvs_tape *t, int32_t a, int k)
{
    mvs_op o = tp_mk(OP_SLICE, 1, MV_CELL);
    o.a = a;
    o.k = k;
    if (!t->fail && k >= tp_nv(t, a)) t->fail = 1;
    return tp_push(t, o);
}

static int32_t tp_cat(mvs_tape *t, const int32_t *v, int n)
{
    if (t->fail) return 0;
    if (t->nargs + (uint32_t)n > t->cap_args) {
        const uint32_t nc = t->cap_args != 0u ? t->cap_args * 2u + (uint32_t)n
                                              : 4096u;
        int32_t *p = (int32_t *)realloc(t->args, (size_t)nc * sizeof *p);
        if (p == NULL) {
            t->fail = 1;
            return 0;
        }
        t->args = p;
        t->cap_args = nc;
    }
    int nv = 0;
    for (int i = 0; i < n; i++) {
        t->args[t->nargs + (uint32_t)i] = v[i];
        nv += tp_nv(t, v[i]);
    }
    if (nv > 8) t->fail = 1;
    mvs_op o = tp_mk(OP_CAT, nv, MV_CELL);
    o.k = (int32_t)t->nargs;
    o.b = n;
    t->nargs += (uint32_t)n;
    return tp_push(t, o);
}

static int32_t tp_roll(mvs_tape *t, int32_t a, int axis, int shift)
{
    mvs_op o = tp_mk(OP_ROLL, tp_nv(t, a), MV_CELL);
    o.a = a;
    o.axis = (int8_t)axis;
    o.k = shift;
    return tp_push(t, o);
}

static int32_t tp_bin(mvs_tape *t, int opc, int32_t a, int32_t b)
{
    if (!t->fail && tp_nv(t, a) != tp_nv(t, b)) t->fail = 1;
    mvs_op o = tp_mk(opc, tp_nv(t, a), opc == OP_LE ? MV_MASK : MV_CELL);
    o.a = a;
    o.b = b;
    return tp_push(t, o);
}

static int32_t tp_imm(mvs_tape *t, int opc, int32_t a, float imm)
{
    const int mask = opc == OP_GTC || opc == OP_GEC || opc == OP_LTC ||
                     opc == OP_LEC;
    mvs_op o = tp_mk(opc, tp_nv(t, a), mask ? MV_MASK : MV_CELL);
    o.a = a;
    o.imm = imm;
    return tp_push(t, o);
}

static int32_t tp_un(mvs_tape *t, int opc, int32_t a)
{
    mvs_op o = tp_mk(opc, tp_nv(t, a), MV_CELL);
    o.a = a;
    return tp_push(t, o);
}

static int32_t tp_sel(mvs_tape *t, int32_t m, int32_t a, int32_t b)
{
    if (!t->fail && (tp_nv(t, a) != tp_nv(t, b) || tp_nv(t, m) != tp_nv(t, a))) {
        t->fail = 1;
    }
    mvs_op o = tp_mk(OP_SEL, tp_nv(t, a), MV_CELL);
    o.a = m;
    o.b = a;
    o.c = b;
    return tp_push(t, o);
}

static int32_t tp_gmax(mvs_tape *t, int32_t a)
{
    mvs_op o = tp_mk(OP_GMAX, 1, MV_PG);
    o.a = a;
    return tp_push(t, o);
}

static int32_t tp_pgcdiv(mvs_tape *t, float c, int32_t pg)
{
    mvs_op o = tp_mk(OP_PGCDIV, 1, MV_PG);
    o.a = pg;
    o.imm = c;
    return tp_push(t, o);
}

static int32_t tp_pgmul(mvs_tape *t, int32_t a, int32_t pg)
{
    mvs_op o = tp_mk(OP_PGMUL, tp_nv(t, a), MV_CELL);
    o.a = a;
    o.b = pg;
    return tp_push(t, o);
}

static void tp_out(mvs_tape *t, int32_t a, int slot)
{
    mvs_op o = tp_mk(OP_OUT, 0, MV_CELL);
    o.a = a;
    o.k = slot;
    tp_push(t, o);
}

static void tp_outface(mvs_tape *t, int32_t bx, int32_t by, int32_t bz,
                       int slot)
{
    mvs_op o = tp_mk(OP_OUTFACE, 0, MV_CELL);
    o.a = bx;
    o.b = by;
    o.c = bz;
    o.k = slot;
    tp_push(t, o);
}

static void tp_outfx(mvs_tape *t, int32_t a, int slot)
{
    mvs_op o = tp_mk(OP_OUTFX, 0, MV_CELL);
    o.a = a;
    o.k = slot;
    tp_push(t, o);
}

#define TADD(x, y) tp_bin(T, OP_ADD, (x), (y))
#define TSUB(x, y) tp_bin(T, OP_SUB, (x), (y))
#define TMUL(x, y) tp_bin(T, OP_MUL, (x), (y))
#define TDIV(x, y) tp_bin(T, OP_DIV, (x), (y))
#define TVMAX(x, y) tp_bin(T, OP_MAX, (x), (y))
#define TVMIN(x, y) tp_bin(T, OP_MIN, (x), (y))
#define TLE(x, y) tp_bin(T, OP_LE, (x), (y))
#define TADDC(x, c) tp_imm(T, OP_ADDC, (x), (float)(c))
#define TMULC(x, c) tp_imm(T, OP_MULC, (x), (float)(c))
#define TCSUB(c, x) tp_imm(T, OP_CSUB, (x), (float)(c))
#define TCDIV(c, x) tp_imm(T, OP_CDIV, (x), (float)(c))
#define TGTC(x, c) tp_imm(T, OP_GTC, (x), (float)(c))
#define TGEC(x, c) tp_imm(T, OP_GEC, (x), (float)(c))
#define TLTC(x, c) tp_imm(T, OP_LTC, (x), (float)(c))
#define TLEC(x, c) tp_imm(T, OP_LEC, (x), (float)(c))
#define TSQRT(x) tp_un(T, OP_SQRT, (x))
#define TABS(x) tp_un(T, OP_ABS, (x))
#define TNEG(x) tp_un(T, OP_NEG, (x))
#define TSEL(m, x, y) tp_sel(T, (m), (x), (y))
#define TSLICE(x, k) tp_slice(T, (x), (k))
#define TROLL(x, ax, s) tp_roll(T, (x), (ax), (s))

typedef struct tprim {
    int32_t r, vn, vt1, vt2, p, bn, bt1, bt2;
} tprim;

typedef struct tflux {
    int32_t f[7]; // rho, mn, mt1, mt2, E, Bt1, Bt2
} tflux;

// Left-biased WENO5-Z value at the upper face of the centre value q0.
static int32_t tp_weno(mvs_tape *T, int32_t qm2, int32_t qm1, int32_t q0,
                       int32_t qp1, int32_t qp2)
{
    const int32_t dm2 = TSUB(qm2, q0), dm1 = TSUB(qm1, q0);
    const int32_t dp1 = TSUB(qp1, q0), dp2 = TSUB(qp2, q0);
    const int32_t p0 =
        TMULC(TSUB(TMULC(dm2, 2.0f), TMULC(dm1, 7.0f)), 1.0f / 6.0f);
    const int32_t p1 = TMULC(TSUB(TMULC(dp1, 2.0f), dm1), 1.0f / 6.0f);
    const int32_t p2 = TMULC(TSUB(TMULC(dp1, 5.0f), dp2), 1.0f / 6.0f);
    const int32_t a0 = TSUB(dm2, TMULC(dm1, 2.0f));
    const int32_t b0 = TSUB(dm2, TMULC(dm1, 4.0f));
    const int32_t a1 = TADD(dm1, dp1), b1 = TSUB(dm1, dp1);
    const int32_t a2 = TSUB(dp2, TMULC(dp1, 2.0f));
    const int32_t b2 = TSUB(dp2, TMULC(dp1, 4.0f));
    const float c13 = 13.0f / 12.0f;
    const int32_t be0 =
        TADD(TMULC(TMUL(a0, a0), c13), TMULC(TMUL(b0, b0), 0.25f));
    const int32_t be1 =
        TADD(TMULC(TMUL(a1, a1), c13), TMULC(TMUL(b1, b1), 0.25f));
    const int32_t be2 =
        TADD(TMULC(TMUL(a2, a2), c13), TMULC(TMUL(b2, b2), 0.25f));
    const int32_t tau = TABS(TSUB(be0, be2));
    const int32_t w0 =
        TMULC(TADDC(TDIV(tau, TADDC(be0, MVS_WENO_EPS)), 1.0f), 0.1f);
    const int32_t w1 =
        TMULC(TADDC(TDIV(tau, TADDC(be1, MVS_WENO_EPS)), 1.0f), 0.6f);
    const int32_t w2 =
        TMULC(TADDC(TDIV(tau, TADDC(be2, MVS_WENO_EPS)), 1.0f), 0.3f);
    const int32_t num = TADD(TADD(TMUL(w0, p0), TMUL(w1, p1)), TMUL(w2, p2));
    const int32_t den = TADD(TADD(w0, w1), w2);
    return TADD(q0, TDIV(num, den));
}

static int32_t tp_v2(mvs_tape *T, const tprim *s)
{
    return TADD(TADD(TMUL(s->vn, s->vn), TMUL(s->vt1, s->vt1)),
                TMUL(s->vt2, s->vt2));
}

static int32_t tp_euler_energy(mvs_tape *T, const tprim *s, float gm1inv)
{
    return TADD(TMULC(s->p, gm1inv), TMUL(TMULC(s->r, 0.5f), tp_v2(T, s)));
}

static void tp_euler_flux(mvs_tape *T, const tprim *s, int32_t e, tflux *f)
{
    const int32_t m = TMUL(s->r, s->vn);
    f->f[0] = m;
    f->f[1] = TADD(TMUL(m, s->vn), s->p);
    f->f[2] = TMUL(m, s->vt1);
    f->f[3] = TMUL(m, s->vt2);
    f->f[4] = TMUL(TADD(e, s->p), s->vn);
    f->f[5] = -1;
    f->f[6] = -1;
}

static void tp_hllc_star(mvs_tape *T, const tprim *s, int32_t e, int32_t S,
                         int32_t SM, int32_t ps, tflux *f)
{
    tp_euler_flux(T, s, e, f);
    const int32_t svn = TSUB(S, s->vn), ssm = TSUB(S, SM);
    const int32_t rs = TDIV(TMUL(s->r, svn), ssm);
    const int32_t es = TDIV(
        TADD(TSUB(TMUL(svn, e), TMUL(s->p, s->vn)), TMUL(ps, SM)), ssm);
    f->f[0] = TADD(f->f[0], TMUL(S, TSUB(rs, s->r)));
    f->f[1] = TADD(f->f[1], TMUL(S, TSUB(TMUL(rs, SM), TMUL(s->r, s->vn))));
    f->f[2] = TADD(f->f[2], TMUL(S, TSUB(TMUL(rs, s->vt1), TMUL(s->r, s->vt1))));
    f->f[3] = TADD(f->f[3], TMUL(S, TSUB(TMUL(rs, s->vt2), TMUL(s->r, s->vt2))));
    f->f[4] = TADD(f->f[4], TMUL(S, TSUB(es, e)));
}

// Toro HLLC with Einfeldt (Roe-average) wave speeds.
static tflux tp_hllc(mvs_tape *T, const tprim *L, const tprim *R, float g)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const int32_t eL = tp_euler_energy(T, L, gm1inv);
    const int32_t eR = tp_euler_energy(T, R, gm1inv);
    const int32_t cL = TSQRT(TDIV(TMULC(L->p, g), L->r));
    const int32_t cR = TSQRT(TDIV(TMULC(R->p, g), R->r));
    const int32_t sl = TSQRT(L->r), sr = TSQRT(R->r);
    const int32_t inv = TCDIV(1.0f, TADD(sl, sr));
    const int32_t un = TMUL(TADD(TMUL(sl, L->vn), TMUL(sr, R->vn)), inv);
    const int32_t u1 = TMUL(TADD(TMUL(sl, L->vt1), TMUL(sr, R->vt1)), inv);
    const int32_t u2 = TMUL(TADD(TMUL(sl, L->vt2), TMUL(sr, R->vt2)), inv);
    const int32_t hL = TDIV(TADD(eL, L->p), L->r);
    const int32_t hR = TDIV(TADD(eR, R->p), R->r);
    const int32_t h = TMUL(TADD(TMUL(sl, hL), TMUL(sr, hR)), inv);
    const int32_t q2 =
        TADD(TADD(TMUL(un, un), TMUL(u1, u1)), TMUL(u2, u2));
    const int32_t c2 = TMULC(TSUB(h, TMULC(q2, 0.5f)), g - 1.0f);
    const int32_t c = TSQRT(TVMAX(c2, TMULC(c2, 0.0f)));
    const int32_t SL = TVMIN(TSUB(L->vn, cL), TSUB(un, c));
    const int32_t SR = TVMAX(TADD(R->vn, cR), TADD(un, c));
    tflux FL, FR, SLf, SRf;
    tp_euler_flux(T, L, eL, &FL);
    tp_euler_flux(T, R, eR, &FR);
    const int32_t dL = TMUL(L->r, TSUB(SL, L->vn));
    const int32_t dR = TMUL(R->r, TSUB(SR, R->vn));
    const int32_t den = TSUB(dR, dL);
    const int32_t SM = TDIV(TSUB(TSUB(TMUL(dR, R->vn), TMUL(dL, L->vn)),
                                 TSUB(R->p, L->p)),
                            den);
    const int32_t ps = TDIV(TADD(TSUB(TMUL(dR, L->p), TMUL(dL, R->p)),
                                 TMUL(TMUL(dL, dR), TSUB(R->vn, L->vn))),
                            den);
    tp_hllc_star(T, L, eL, SL, SM, ps, &SLf);
    tp_hllc_star(T, R, eR, SR, SM, ps, &SRf);
    const int32_t m1 = TGEC(SL, 0.0f), m2 = TLEC(SR, 0.0f), m3 = TGEC(SM, 0.0f);
    tflux out;
    for (int v = 0; v < 5; v++) {
        out.f[v] = TSEL(m1, FL.f[v],
                        TSEL(m2, FR.f[v], TSEL(m3, SLf.f[v], SRf.f[v])));
    }
    out.f[5] = -1;
    out.f[6] = -1;
    return out;
}

static int32_t tp_fast_speed(mvs_tape *T, float g, int32_t p, int32_t r,
                             int32_t bn, int32_t b2)
{
    const int32_t a2 = TDIV(TMULC(p, g), r);
    const int32_t s = TADD(a2, TDIV(b2, r));
    const int32_t q = TMULC(TMUL(TDIV(a2, s), TDIV(TDIV(TMUL(bn, bn), r), s)),
                            4.0f);
    const int32_t om = TCSUB(1.0f, q);
    const int32_t rt = TSQRT(TVMAX(om, TMULC(om, 0.0f)));
    const int32_t cf2 = TMUL(TMULC(s, 0.5f), TADDC(rt, 1.0f));
    return TSQRT(cf2);
}

static void tp_mhd_flux(mvs_tape *T, const tprim *s, int32_t e, int32_t pt,
                        tflux *f)
{
    const int32_t m = TMUL(s->r, s->vn);
    const int32_t vb = TADD(TADD(TMUL(s->vn, s->bn), TMUL(s->vt1, s->bt1)),
                            TMUL(s->vt2, s->bt2));
    f->f[0] = m;
    f->f[1] = TSUB(TADD(TMUL(m, s->vn), pt), TMUL(s->bn, s->bn));
    f->f[2] = TSUB(TMUL(m, s->vt1), TMUL(s->bn, s->bt1));
    f->f[3] = TSUB(TMUL(m, s->vt2), TMUL(s->bn, s->bt2));
    f->f[4] = TSUB(TMUL(TADD(e, pt), s->vn), TMUL(s->bn, vb));
    f->f[5] = TSUB(TMUL(s->bt1, s->vn), TMUL(s->bn, s->vt1));
    f->f[6] = TSUB(TMUL(s->bt2, s->vn), TMUL(s->bn, s->vt2));
}

typedef struct tstar {
    int32_t rs, vt1, vt2, bt1, bt2, es;
} tstar;

static tstar tp_hlld_star(mvs_tape *T, const tprim *s, int32_t e, int32_t pt,
                          int32_t S, int32_t SM, int32_t pts)
{
    tstar o;
    const int32_t bn = s->bn;
    const int32_t ssm = TSUB(S, SM), svn = TSUB(S, s->vn);
    const int32_t d = TMUL(s->r, svn);
    o.rs = TDIV(d, ssm);
    const int32_t bn2 = TMUL(bn, bn);
    const int32_t dss = TMUL(d, ssm);
    const int32_t den = TSUB(dss, bn2);
    const int32_t mag = TADD(TABS(dss), bn2);
    const int32_t degen = TLE(TABS(den), TMULC(mag, MVS_DEGEN_REL));
    const int32_t inv = TCDIV(1.0f, den);
    const int32_t t = TMUL(TMUL(bn, TSUB(SM, s->vn)), inv);
    const int32_t fb = TMUL(TSUB(TMUL(d, svn), bn2), inv);
    o.vt1 = TSEL(degen, s->vt1, TSUB(s->vt1, TMUL(s->bt1, t)));
    o.vt2 = TSEL(degen, s->vt2, TSUB(s->vt2, TMUL(s->bt2, t)));
    o.bt1 = TSEL(degen, s->bt1, TMUL(s->bt1, fb));
    o.bt2 = TSEL(degen, s->bt2, TMUL(s->bt2, fb));
    const int32_t vb = TADD(TADD(TMUL(s->vn, bn), TMUL(s->vt1, s->bt1)),
                            TMUL(s->vt2, s->bt2));
    const int32_t vbs = TADD(TADD(TMUL(SM, bn), TMUL(o.vt1, o.bt1)),
                             TMUL(o.vt2, o.bt2));
    o.es = TDIV(TADD(TADD(TSUB(TMUL(svn, e), TMUL(pt, s->vn)), TMUL(pts, SM)),
                     TMUL(bn, TSUB(vb, vbs))),
                ssm);
    return o;
}

static void tp_hlld_add(mvs_tape *T, const tprim *s, int32_t e, int32_t S,
                        int32_t SM, const tstar *st, tflux *f)
{
    f->f[0] = TADD(f->f[0], TMUL(S, TSUB(st->rs, s->r)));
    f->f[1] = TADD(f->f[1], TMUL(S, TSUB(TMUL(st->rs, SM), TMUL(s->r, s->vn))));
    f->f[2] = TADD(f->f[2],
                   TMUL(S, TSUB(TMUL(st->rs, st->vt1), TMUL(s->r, s->vt1))));
    f->f[3] = TADD(f->f[3],
                   TMUL(S, TSUB(TMUL(st->rs, st->vt2), TMUL(s->r, s->vt2))));
    f->f[4] = TADD(f->f[4], TMUL(S, TSUB(st->es, e)));
    f->f[5] = TADD(f->f[5], TMUL(S, TSUB(st->bt1, s->bt1)));
    f->f[6] = TADD(f->f[6], TMUL(S, TSUB(st->bt2, s->bt2)));
}

// F** = F* + S* (U** - U*) for the double-star state ss on top of star st.
static void tp_hlld_add2(mvs_tape *T, const tstar *st, const tstar *ss,
                         int32_t Ss, int32_t SM, tflux *f)
{
    f->f[0] = TADD(f->f[0], TMUL(Ss, TSUB(ss->rs, st->rs)));
    f->f[1] = TADD(f->f[1],
                   TMUL(Ss, TSUB(TMUL(ss->rs, SM), TMUL(st->rs, SM))));
    f->f[2] = TADD(f->f[2],
                   TMUL(Ss, TSUB(TMUL(ss->rs, ss->vt1), TMUL(st->rs, st->vt1))));
    f->f[3] = TADD(f->f[3],
                   TMUL(Ss, TSUB(TMUL(ss->rs, ss->vt2), TMUL(st->rs, st->vt2))));
    f->f[4] = TADD(f->f[4], TMUL(Ss, TSUB(ss->es, st->es)));
    f->f[5] = TADD(f->f[5], TMUL(Ss, TSUB(ss->bt1, st->bt1)));
    f->f[6] = TADD(f->f[6], TMUL(Ss, TSUB(ss->bt2, st->bt2)));
}

// Miyoshi-Kusano HLLD with Einfeldt-type fast-speed bounds.
static tflux tp_hlld(mvs_tape *T, const tprim *L, const tprim *R, float g)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const int32_t bn = L->bn;
    const int32_t bn2 = TMUL(bn, bn);
    const int32_t b2L = TADD(TADD(bn2, TMUL(L->bt1, L->bt1)), TMUL(L->bt2, L->bt2));
    const int32_t b2R = TADD(TADD(bn2, TMUL(R->bt1, R->bt1)), TMUL(R->bt2, R->bt2));
    const int32_t eL = TADD(tp_euler_energy(T, L, gm1inv), TMULC(b2L, 0.5f));
    const int32_t eR = TADD(tp_euler_energy(T, R, gm1inv), TMULC(b2R, 0.5f));
    const int32_t ptL = TADD(L->p, TMULC(b2L, 0.5f));
    const int32_t ptR = TADD(R->p, TMULC(b2R, 0.5f));
    const int32_t cfL = tp_fast_speed(T, g, L->p, L->r, bn, b2L);
    const int32_t cfR = tp_fast_speed(T, g, R->p, R->r, bn, b2R);
    const int32_t cmax = TVMAX(cfL, cfR);
    const int32_t SL = TSUB(TVMIN(L->vn, R->vn), cmax);
    const int32_t SR = TADD(TVMAX(L->vn, R->vn), cmax);
    tflux FL, FR;
    tp_mhd_flux(T, L, eL, ptL, &FL);
    tp_mhd_flux(T, R, eR, ptR, &FR);
    const int32_t dL = TMUL(L->r, TSUB(SL, L->vn));
    const int32_t dR = TMUL(R->r, TSUB(SR, R->vn));
    const int32_t den = TSUB(dR, dL);
    const int32_t SM = TDIV(TSUB(TSUB(TMUL(dR, R->vn), TMUL(dL, L->vn)),
                                 TSUB(ptR, ptL)),
                            den);
    const int32_t pts = TDIV(TADD(TSUB(TMUL(dR, ptL), TMUL(dL, ptR)),
                                  TMUL(TMUL(dL, dR), TSUB(R->vn, L->vn))),
                             den);
    const tstar sL = tp_hlld_star(T, L, eL, ptL, SL, SM, pts);
    const tstar sR = tp_hlld_star(T, R, eR, ptR, SR, SM, pts);
    const int32_t sqL = TSQRT(sL.rs), sqR = TSQRT(sR.rs);
    const int32_t abn = TABS(bn);
    const int32_t SLs = TSUB(SM, TDIV(abn, sqL));
    const int32_t SRs = TADD(SM, TDIV(abn, sqR));
    const int32_t pos = TGEC(bn, 0.0f);
    const int32_t isum = TCDIV(1.0f, TADD(sqL, sqR));
    // sgn * x as a select between x and -x.
#define SGN(x) TSEL(pos, (x), TNEG(x))
    const int32_t vt1s = TMUL(TADD(TADD(TMUL(sqL, sL.vt1), TMUL(sqR, sR.vt1)),
                                   SGN(TSUB(sR.bt1, sL.bt1))),
                              isum);
    const int32_t vt2s = TMUL(TADD(TADD(TMUL(sqL, sL.vt2), TMUL(sqR, sR.vt2)),
                                   SGN(TSUB(sR.bt2, sL.bt2))),
                              isum);
    const int32_t sqLR = TMUL(sqL, sqR);
    const int32_t bt1s =
        TMUL(TADD(TADD(TMUL(sqL, sR.bt1), TMUL(sqR, sL.bt1)),
                  SGN(TMUL(sqLR, TSUB(sR.vt1, sL.vt1)))),
             isum);
    const int32_t bt2s =
        TMUL(TADD(TADD(TMUL(sqL, sR.bt2), TMUL(sqR, sL.bt2)),
                  SGN(TMUL(sqLR, TSUB(sR.vt2, sL.vt2)))),
             isum);
    const int32_t vbss = TADD(TADD(TMUL(SM, bn), TMUL(vt1s, bt1s)),
                              TMUL(vt2s, bt2s));
    const int32_t vbsL = TADD(TADD(TMUL(SM, bn), TMUL(sL.vt1, sL.bt1)),
                              TMUL(sL.vt2, sL.bt2));
    const int32_t vbsR = TADD(TADD(TMUL(SM, bn), TMUL(sR.vt1, sR.bt1)),
                              TMUL(sR.vt2, sR.bt2));
    tstar ssL = {sL.rs, vt1s, vt2s, bt1s, bt2s,
                 TSUB(sL.es, SGN(TMUL(sqL, TSUB(vbsL, vbss))))};
    tstar ssR = {sR.rs, vt1s, vt2s, bt1s, bt2s,
                 TADD(sR.es, SGN(TMUL(sqR, TSUB(vbsR, vbss))))};
#undef SGN
    tflux FsL = FL, FsR = FR;
    tp_hlld_add(T, L, eL, SL, SM, &sL, &FsL);
    tp_hlld_add(T, R, eR, SR, SM, &sR, &FsR);
    tflux FssL = FsL, FssR = FsR;
    tp_hlld_add2(T, &sL, &ssL, SLs, SM, &FssL);
    tp_hlld_add2(T, &sR, &ssR, SRs, SM, &FssR);
    const int32_t m1 = TGEC(SL, 0.0f), m2 = TLEC(SR, 0.0f);
    const int32_t m3 = TGEC(SLs, 0.0f), m4 = TLEC(SRs, 0.0f);
    const int32_t m5 = TGEC(SM, 0.0f);
    tflux out;
    for (int v = 0; v < 7; v++) {
        out.f[v] = TSEL(
            m1, FL.f[v],
            TSEL(m2, FR.f[v],
                 TSEL(m3, FsL.f[v],
                      TSEL(m4, FsR.f[v], TSEL(m5, FssL.f[v], FssR.f[v])))));
    }
    return out;
}

// Conserved state (5 or 8 slices) to normal-x primitives, as the Riemann
// interface defines them.
static tprim tp_cons_prim(mvs_tape *T, const int32_t *u, int mhd, int32_t bn,
                          float g)
{
    tprim s;
    s.r = u[0];
    const int32_t inv = TCDIV(1.0f, s.r);
    s.vn = TMUL(u[1], inv);
    s.vt1 = TMUL(u[2], inv);
    s.vt2 = TMUL(u[3], inv);
    const int32_t ke = TMULC(
        TADD(TADD(TMUL(u[1], s.vn), TMUL(u[2], s.vt1)), TMUL(u[3], s.vt2)),
        0.5f);
    int32_t rest = TSUB(u[4], ke);
    if (mhd) {
        const int32_t bm = TMULC(
            TADD(TADD(TMUL(u[5], u[5]), TMUL(u[6], u[6])), TMUL(u[7], u[7])),
            0.5f);
        rest = TSUB(rest, bm);
        s.bn = bn;
        s.bt1 = u[6];
        s.bt2 = u[7];
    } else {
        s.bn = s.bt1 = s.bt2 = -1;
    }
    s.p = TMULC(rest, g - 1.0f);
    return s;
}

static void tp_build_riemann(mvs_tape *T, int mhd, float g)
{
    const int nv = mhd ? 8 : 5;
    const int32_t UL = tp_in(T, 0, nv), UR = tp_in(T, 1, nv);
    int32_t ul[8], ur[8];
    for (int v = 0; v < nv; v++) {
        ul[v] = TSLICE(UL, v);
        ur[v] = TSLICE(UR, v);
    }
    const int32_t bn =
        mhd ? TADD(TMULC(ul[5], 0.5f), TMULC(ur[5], 0.5f)) : -1;
    const tprim L = tp_cons_prim(T, ul, mhd, bn, g);
    const tprim R = tp_cons_prim(T, ur, mhd, bn, g);
    const tflux f = mhd ? tp_hlld(T, &L, &R, g) : tp_hllc(T, &L, &R, g);
    int32_t o[8];
    for (int v = 0; v < 5; v++) o[v] = f.f[v];
    if (mhd) {
        o[5] = TMULC(f.f[0], 0.0f);
        o[6] = f.f[5];
        o[7] = f.f[6];
    }
    tp_out(T, tp_cat(T, o, nv), 0);
}

// WENO5-Z along x of every component, periodic: q_left at x-face f comes from
// cell f-1, q_right from cell f (faces 0 .. nx).
static void tp_build_recon(mvs_tape *T, int nv)
{
    const int32_t q = tp_in(T, 0, nv);
    const int32_t p2 = TROLL(q, 0, 2), p1 = TROLL(q, 0, 1);
    const int32_t m1 = TROLL(q, 0, -1), m2 = TROLL(q, 0, -2);
    const int32_t up = tp_weno(T, p2, p1, q, m1, m2);
    const int32_t lo = tp_weno(T, m2, m1, q, p1, p2);
    tp_outfx(T, TROLL(up, 0, 1), 0);
    tp_outfx(T, lo, 1);
}

static int32_t tp_upwind(mvs_tape *T, int32_t m, int32_t lo, int32_t hi)
{
    return TSEL(TGTC(m, 0.0f), lo,
                TSEL(TLTC(m, 0.0f), hi, TMULC(TADD(lo, hi), 0.5f)));
}

// One SSPRK3 step of the periodic WENO5-Z Euler (HLLC) or ideal MHD (HLLD +
// Gardiner-Stone constrained transport) solver with adaptive time step
// dt = cfl / max sum_a (|v_a| + c_a) / d_a per grid.
static void tp_build_step(mvs_tape *T, int mhd, float g, float cfl,
                          const float inv_d[3])
{
    const float a0s[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float a1s[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    const int32_t U = tp_in(T, 0, 5);
    int32_t ub[5], us[5], bb[3] = {-1, -1, -1}, bs[3] = {-1, -1, -1};
    for (int v = 0; v < 5; v++) ub[v] = us[v] = TSLICE(U, v);
    if (mhd) {
        for (int a = 0; a < 3; a++) bb[a] = bs[a] = tp_inface(T, a);
    }
    int32_t dt = -1;
    for (int s = 0; s < 3; s++) {
        const int32_t r = us[0];
        const int32_t inv = TCDIV(1.0f, r);
        int32_t v[3], bc[3] = {-1, -1, -1};
        for (int a = 0; a < 3; a++) v[a] = TMUL(us[1 + a], inv);
        const int32_t ke = TMULC(
            TADD(TADD(TMUL(us[1], v[0]), TMUL(us[2], v[1])), TMUL(us[3], v[2])),
            0.5f);
        int32_t b2 = -1, p;
        if (mhd) {
            for (int a = 0; a < 3; a++) {
                bc[a] = TADD(TMULC(bs[a], 0.5f),
                             TMULC(TROLL(bs[a], a, -1), 0.5f));
            }
            b2 = TADD(TADD(TMUL(bc[0], bc[0]), TMUL(bc[1], bc[1])),
                      TMUL(bc[2], bc[2]));
            p = TMULC(TSUB(TSUB(us[4], ke), TMULC(b2, 0.5f)), g - 1.0f);
        } else {
            p = TMULC(TSUB(us[4], ke), g - 1.0f);
        }
        if (s == 0) {
            int32_t sp = -1;
            for (int a = 0; a < 3; a++) {
                const int32_t ca =
                    mhd ? tp_fast_speed(T, g, p, r, bc[a], b2)
                        : TSQRT(TDIV(TMULC(p, g), r));
                const int32_t term = TMULC(TADD(TABS(v[a]), ca), inv_d[a]);
                sp = sp < 0 ? term : TADD(sp, term);
            }
            dt = tp_pgcdiv(T, cfl, tp_gmax(T, sp));
        }
        int32_t Fv[5][3], E5[3] = {-1, -1, -1}, E6[3] = {-1, -1, -1};
        for (int a = 0; a < 3; a++) {
            const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
            int32_t comp[7] = {r, v[a], v[t1], v[t2], p, -1, -1};
            const int nrec = mhd ? 7 : 5;
            if (mhd) {
                comp[5] = bc[t1];
                comp[6] = bc[t2];
            }
            const int32_t W = tp_cat(T, comp, nrec);
            const int32_t r3 = TROLL(W, a, 3), r2 = TROLL(W, a, 2);
            const int32_t r1 = TROLL(W, a, 1);
            const int32_t q1 = TROLL(W, a, -1), q2 = TROLL(W, a, -2);
            const int32_t Lw = tp_weno(T, r3, r2, r1, W, q1);
            const int32_t Rw = tp_weno(T, q2, q1, W, r1, r2);
            tprim L, R;
            L.r = TSLICE(Lw, 0);
            L.vn = TSLICE(Lw, 1);
            L.vt1 = TSLICE(Lw, 2);
            L.vt2 = TSLICE(Lw, 3);
            L.p = TSLICE(Lw, 4);
            R.r = TSLICE(Rw, 0);
            R.vn = TSLICE(Rw, 1);
            R.vt1 = TSLICE(Rw, 2);
            R.vt2 = TSLICE(Rw, 3);
            R.p = TSLICE(Rw, 4);
            tflux f;
            if (mhd) {
                L.bn = R.bn = bs[a];
                L.bt1 = TSLICE(Lw, 5);
                L.bt2 = TSLICE(Lw, 6);
                R.bt1 = TSLICE(Rw, 5);
                R.bt2 = TSLICE(Rw, 6);
                f = tp_hlld(T, &L, &R, g);
                E5[a] = f.f[6];
                E6[a] = TNEG(f.f[5]);
            } else {
                L.bn = L.bt1 = L.bt2 = R.bn = R.bt1 = R.bt2 = -1;
                f = tp_hllc(T, &L, &R, g);
            }
            Fv[0][a] = f.f[0];
            Fv[1 + a][a] = f.f[1];
            Fv[1 + t1][a] = f.f[2];
            Fv[1 + t2][a] = f.f[3];
            Fv[4][a] = f.f[4];
        }
        int32_t bnew[3] = {-1, -1, -1};
        if (mhd) {
            int32_t ec[3], E[3];
            for (int a = 0; a < 3; a++) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                ec[a] = TSUB(TMUL(v[c], bc[b]), TMUL(v[b], bc[c]));
            }
            for (int a = 0; a < 3; a++) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                const int32_t Eb1 = E6[b], Eb0 = TROLL(E6[b], c, 1);
                const int32_t mb1 = Fv[0][b], mb0 = TROLL(Fv[0][b], c, 1);
                const int32_t Ec1 = E5[c], Ec0 = TROLL(E5[c], b, 1);
                const int32_t mc1 = Fv[0][c], mc0 = TROLL(Fv[0][c], b, 1);
                const int32_t e11 = ec[a], e10 = TROLL(ec[a], c, 1);
                const int32_t e01 = TROLL(ec[a], b, 1);
                const int32_t e00 = TROLL(e01, c, 1);
                const int32_t A1 = tp_upwind(T, mb1, TSUB(e01, Ec0), TSUB(e11, Ec1));
                const int32_t A2 = tp_upwind(T, mb0, TSUB(Ec0, e00), TSUB(Ec1, e10));
                const int32_t B1 = tp_upwind(T, mc1, TSUB(e10, Eb0), TSUB(e11, Eb1));
                const int32_t B2 = tp_upwind(T, mc0, TSUB(Eb0, e00), TSUB(Eb1, e01));
                E[a] = TADD(TADD(TMULC(TADD(TADD(TADD(Eb1, Eb0), Ec1), Ec0), 0.25f),
                                 TMULC(TSUB(A1, A2), 0.25f)),
                            TMULC(TSUB(B1, B2), 0.25f));
            }
            for (int a = 0; a < 3; a++) {
                const int b = (a + 1) % 3, c = (a + 2) % 3;
                const int32_t rhs = TNEG(
                    TSUB(TMULC(TSUB(TROLL(E[c], b, -1), E[c]), inv_d[b]),
                         TMULC(TSUB(TROLL(E[b], c, -1), E[b]), inv_d[c])));
                const int32_t bn = TADD(bs[a], tp_pgmul(T, rhs, dt));
                bnew[a] = s == 0 ? bn
                                 : TADD(TMULC(bb[a], a0s[s]), TMULC(bn, a1s[s]));
            }
        }
        int32_t unew[5];
        for (int q = 0; q < 5; q++) {
            int32_t div = -1;
            for (int a = 0; a < 3; a++) {
                const int32_t term =
                    TMULC(TSUB(TROLL(Fv[q][a], a, -1), Fv[q][a]), inv_d[a]);
                div = div < 0 ? term : TADD(div, term);
            }
            const int32_t un = TSUB(us[q], tp_pgmul(T, div, dt));
            unew[q] = s == 0 ? un
                             : TADD(TMULC(ub[q], a0s[s]), TMULC(un, a1s[s]));
        }
        for (int q = 0; q < 5; q++) us[q] = unew[q];
        if (mhd) {
            for (int a = 0; a < 3; a++) bs[a] = bnew[a];
        }
    }
    tp_out(T, tp_cat(T, us, 5), 0);
    if (mhd) tp_outface(T, bs[0], bs[1], bs[2], 1);
}

// ---------------------------------------------------------------------------
// Host execution plan: every array value gets a run of nv rows (one row is
// one component over all elements) in an arena sized once, so replaying the
// tape allocates nothing. A slice is a view of its source's rows.
// ---------------------------------------------------------------------------

typedef struct mvs_plan {
    uint32_t *base;  // per value: first row, UINT32_MAX for none
    uint32_t *pgi;   // per per-grid value: slot
    uint32_t nrows;
    uint32_t npg;
    uint32_t max_nv;
} mvs_plan;

static void plan_free(mvs_plan *p)
{
    free(p->base);
    free(p->pgi);
    memset(p, 0, sizeof *p);
}

static int32_t plan_root(const mvs_tape *t, int32_t v)
{
    while (t->ops[v].opc == OP_SLICE) v = t->ops[v].a;
    return v;
}

static int plan_build(const mvs_tape *t, mvs_plan *pl)
{
    memset(pl, 0, sizeof *pl);
    const uint32_t n = t->n;
    uint32_t *last = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint8_t *freed = (uint8_t *)calloc(n, 1u);
    uint32_t *fl[9] = {NULL};
    uint32_t fcnt[9] = {0};
    pl->base = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    pl->pgi = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    int ok = last != NULL && freed != NULL && pl->base != NULL &&
             pl->pgi != NULL;
    for (int k = 1; ok && k <= 8; k++) {
        fl[k] = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        ok = fl[k] != NULL;
    }
    if (ok) {
        for (uint32_t i = 0u; i < n; i++) {
            last[i] = i;
            pl->base[i] = UINT32_MAX;
            pl->pgi[i] = UINT32_MAX;
        }
        for (uint32_t i = 0u; i < n; i++) {
            const mvs_op *o = &t->ops[i];
            int32_t refs[3] = {o->a, o->b, o->c};
            if (o->opc == OP_CAT) {
                for (int32_t j = 0; j < o->b; j++) {
                    const int32_t r = plan_root(t, t->args[o->k + j]);
                    if (last[r] < i) last[r] = i;
                }
                continue;
            }
            for (int j = 0; j < 3; j++) {
                if (refs[j] < 0) continue;
                const int32_t r = plan_root(t, refs[j]);
                if (last[r] < i) last[r] = i;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            const mvs_op *o = &t->ops[i];
            if (o->opc == OP_SLICE) {
                pl->base[i] = pl->base[o->a] + (uint32_t)o->k;
            } else if (o->kind == MV_PG) {
                pl->pgi[i] = pl->npg++;
            } else if (o->nv > 0u) {
                const int nv = o->nv;
                if (fcnt[nv] > 0u) {
                    pl->base[i] = fl[nv][--fcnt[nv]];
                } else {
                    pl->base[i] = pl->nrows;
                    pl->nrows += (uint32_t)nv;
                }
                if (pl->max_nv < (uint32_t)nv) pl->max_nv = (uint32_t)nv;
            }
            int32_t refs[3] = {o->a, o->b, o->c};
            const int ncat = o->opc == OP_CAT ? o->b : 0;
            for (int j = 0; j < (ncat > 0 ? ncat : 3); j++) {
                const int32_t x = ncat > 0 ? t->args[o->k + j] : refs[j];
                if (x < 0) continue;
                const int32_t r = plan_root(t, x);
                const mvs_op *ro = &t->ops[r];
                if (last[r] == i && !freed[r] && ro->kind != MV_PG &&
                    ro->nv > 0u) {
                    fl[ro->nv][fcnt[ro->nv]++] = pl->base[r];
                    freed[r] = 1u;
                }
            }
            if (o->opc != OP_SLICE && o->kind != MV_PG && o->nv > 0u &&
                last[i] == i && !freed[i]) {
                fl[o->nv][fcnt[o->nv]++] = pl->base[i];
                freed[i] = 1u;
            }
        }
    }
    free(last);
    free(freed);
    for (int k = 1; k <= 8; k++) free(fl[k]);
    if (!ok) plan_free(pl);
    return ok;
}

// Geometry and I/O of one host replay: B grids of nz x ny x nx elements
// (a pointwise tape uses B = ny = nz = 1 and nx = the chunk length).
typedef struct mvs_hgeo {
    uint32_t B, nx, ny, nz;
    size_t L;
} mvs_hgeo;

static void hgeo_set(mvs_hgeo *g, uint32_t B, uint32_t nx, uint32_t ny,
                     uint32_t nz)
{
    g->B = B;
    g->nx = nx;
    g->ny = ny;
    g->nz = nz;
    g->L = (size_t)B * nz * ny * nx;
}

// Roll geometry along axis: rows of n * inner contiguous elements.
static void roll_geo(const mvs_hgeo *g, int axis, size_t *rows, size_t *n,
                     size_t *inner)
{
    const size_t nx = g->nx, ny = g->ny, nz = g->nz;
    if (axis == 0) {
        *inner = 1u;
        *n = nx;
        *rows = (size_t)g->B * nz * ny;
    } else if (axis == 1) {
        *inner = nx;
        *n = ny;
        *rows = (size_t)g->B * nz;
    } else {
        *inner = nx * ny;
        *n = nz;
        *rows = g->B;
    }
}

static size_t roll_shift(int shift, size_t n)
{
    long s = (long)shift % (long)n;
    if (s < 0) s += (long)n;
    return (size_t)s;
}

// ---------------------------------------------------------------------------
// Double-precision reference replay (plain loops, 10 GCD workers per op).
// I/O is double AoS so multi-step chains never drop to float.
// ---------------------------------------------------------------------------

typedef struct mvs_dref {
    const mvs_tape *t;
    const mvs_plan *pl;
    mvs_hgeo g;
    double *arena;
    double *pg;
    const double *in[2];
    double *out[2];
    size_t min_par;
} mvs_dref;

static void dref_exec(mvs_dref *h)
{
    const mvs_tape *t = h->t;
    const mvs_plan *pl = h->pl;
    const size_t L = h->g.L;
    const size_t mp = h->min_par;
    const uint32_t nx = h->g.nx, ny = h->g.ny, nz = h->g.nz, B = h->g.B;
    for (uint32_t i = 0u; i < t->n; i++) {
        const mvs_op *o = &t->ops[i];
        double *d = NULL;
        if (o->nv > 0u && o->kind != MV_PG && pl->base[i] != UINT32_MAX) {
            d = h->arena + (size_t)pl->base[i] * L;
        }
        const double *a = (o->a >= 0 && t->ops[o->a].kind != MV_PG &&
                           pl->base[o->a] != UINT32_MAX)
                              ? h->arena + (size_t)pl->base[o->a] * L
                              : NULL;
        const double *b = (o->b >= 0 && o->opc != OP_CAT &&
                           t->ops[o->b].kind != MV_PG &&
                           pl->base[o->b] != UINT32_MAX)
                              ? h->arena + (size_t)pl->base[o->b] * L
                              : NULL;
        const double *c = (o->c >= 0 && pl->base[o->c] != UINT32_MAX)
                              ? h->arena + (size_t)pl->base[o->c] * L
                              : NULL;
        const size_t nel = (size_t)o->nv * L;
        const double im = (double)o->imm;
        switch (o->opc) {
        case OP_IN: {
            const double *src = h->in[o->k];
            const uint32_t nv = o->nv;
            mvs_par(L, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t e = lo; e < hi; e++) {
                  for (uint32_t q = 0u; q < nv; q++) {
                      d[(size_t)q * L + e] = src[e * nv + q];
                  }
              }
            });
            break;
        }
        case OP_INFACE: {
            const double *src = h->in[o->k];
            const size_t ox = (size_t)(nx + 1u) * ny * nz;
            const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
            const int ax = o->axis;
            for (size_t e = 0u; e < L; e++) {
                const size_t ix = e % nx, iy = (e / nx) % ny, iz = e / ((size_t)nx * ny);
                size_t f;
                if (ax == 0) {
                    f = (iz * ny + iy) * (nx + 1u) + ix;
                } else if (ax == 1) {
                    f = ox + (iz * (ny + 1u) + iy) * nx + ix;
                } else {
                    f = oy + (iz * ny + iy) * nx + ix;
                }
                d[e] = src[f];
            }
            break;
        }
        case OP_SLICE:
            break;
        case OP_CAT: {
            double *dst = d;
            for (int32_t j = 0; j < o->b; j++) {
                const int32_t v = t->args[o->k + j];
                const size_t cnt = (size_t)t->ops[v].nv * L;
                memcpy(dst, h->arena + (size_t)pl->base[v] * L,
                       cnt * sizeof(double));
                dst += cnt;
            }
            break;
        }
        case OP_ROLL: {
            size_t rows, n, inner;
            roll_geo(&h->g, o->axis, &rows, &n, &inner);
            const size_t s = roll_shift(o->k, n) * inner;
            const size_t len = n * inner;
            const size_t tot = rows * o->nv;
            mvs_par(tot, mp / (len > 0u ? len : 1u) + 1u,
                    ^(size_t lo, size_t hi, size_t w) {
                      (void)w;
                      for (size_t r = lo; r < hi; r++) {
                          const double *sr = a + r * len;
                          double *dr = d + r * len;
                          memcpy(dr + s, sr, (len - s) * sizeof(double));
                          memcpy(dr, sr + (len - s), s * sizeof(double));
                      }
                    });
            break;
        }
#define DREF_EW(EXPR)                                                          \
    mvs_par(nel, mp, ^(size_t lo, size_t hi, size_t w) {                       \
      (void)w;                                                                 \
      for (size_t e = lo; e < hi; e++) d[e] = (EXPR);                          \
    })
        case OP_ADD: DREF_EW(a[e] + b[e]); break;
        case OP_SUB: DREF_EW(a[e] - b[e]); break;
        case OP_MUL: DREF_EW(a[e] * b[e]); break;
        case OP_DIV: DREF_EW(a[e] / b[e]); break;
        case OP_MAX: DREF_EW(fmax(a[e], b[e])); break;
        case OP_MIN: DREF_EW(fmin(a[e], b[e])); break;
        case OP_ADDC: DREF_EW(a[e] + im); break;
        case OP_MULC: DREF_EW(a[e] * im); break;
        case OP_CSUB: DREF_EW(im - a[e]); break;
        case OP_CDIV: DREF_EW(im / a[e]); break;
        case OP_SQRT: DREF_EW(sqrt(a[e])); break;
        case OP_ABS: DREF_EW(fabs(a[e])); break;
        case OP_NEG: DREF_EW(-a[e]); break;
        case OP_GTC: DREF_EW(a[e] > im ? 1.0 : 0.0); break;
        case OP_GEC: DREF_EW(a[e] >= im ? 1.0 : 0.0); break;
        case OP_LTC: DREF_EW(a[e] < im ? 1.0 : 0.0); break;
        case OP_LEC: DREF_EW(a[e] <= im ? 1.0 : 0.0); break;
        case OP_LE: DREF_EW(a[e] <= b[e] ? 1.0 : 0.0); break;
        case OP_SEL: DREF_EW(a[e] != 0.0 ? b[e] : c[e]); break;
#undef DREF_EW
        case OP_GMAX: {
            const size_t Lg = L / B;
            double *pgd = h->pg + (size_t)pl->pgi[i] * B;
            for (uint32_t gi = 0u; gi < B; gi++) {
                double m = 0.0;
                for (size_t e = 0u; e < Lg; e++) m = fmax(m, a[gi * Lg + e]);
                pgd[gi] = m;
            }
            break;
        }
        case OP_PGCDIV: {
            const double *ps = h->pg + (size_t)pl->pgi[o->a] * B;
            double *pgd = h->pg + (size_t)pl->pgi[i] * B;
            for (uint32_t gi = 0u; gi < B; gi++) pgd[gi] = im / ps[gi];
            break;
        }
        case OP_PGMUL: {
            const double *ps = h->pg + (size_t)pl->pgi[o->b] * B;
            const size_t Lg = L / B;
            mvs_par(nel, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t e = lo; e < hi; e++) d[e] = a[e] * ps[(e % L) / Lg];
            });
            break;
        }
        case OP_OUT: {
            double *dst = h->out[o->k];
            const uint32_t nv = t->ops[o->a].nv;
            mvs_par(L, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t e = lo; e < hi; e++) {
                  for (uint32_t q = 0u; q < nv; q++) {
                      dst[e * nv + q] = a[(size_t)q * L + e];
                  }
              }
            });
            break;
        }
        case OP_OUTFACE: {
            double *dst = h->out[o->k];
            const size_t ox = (size_t)(nx + 1u) * ny * nz;
            const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
            for (uint32_t iz = 0u; iz <= nz; iz++) {
                for (uint32_t iy = 0u; iy <= ny; iy++) {
                    for (uint32_t ix = 0u; ix <= nx; ix++) {
                        const uint32_t cx = ix % nx, cy = iy % ny, cz = iz % nz;
                        const size_t ce = ((size_t)cz * ny + cy) * nx + cx;
                        if (iy < ny && iz < nz) {
                            dst[((size_t)iz * ny + iy) * (nx + 1u) + ix] = a[ce];
                        }
                        if (ix < nx && iz < nz) {
                            dst[ox + ((size_t)iz * (ny + 1u) + iy) * nx + ix] = b[ce];
                        }
                        if (ix < nx && iy < ny) {
                            dst[oy + ((size_t)iz * ny + iy) * nx + ix] = c[ce];
                        }
                    }
                }
            }
            break;
        }
        case OP_OUTFX: {
            double *dst = h->out[o->k];
            const uint32_t nv = t->ops[o->a].nv;
            const size_t rows = L / nx;
            mvs_par(rows, 64u, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t r = lo; r < hi; r++) {
                  for (uint32_t f = 0u; f <= nx; f++) {
                      const size_t e = r * nx + (f % nx);
                      for (uint32_t q = 0u; q < nv; q++) {
                          dst[(r * (nx + 1u) + f) * nv + q] = a[(size_t)q * L + e];
                      }
                  }
              }
            });
            break;
        }
        default:
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Accelerate replay: vDSP and vForce over float arrays, strided gathers with
// cblas_scopy, rolls and face copies with vDSP_mmov, each op split across 10
// GCD workers (or, for pointwise tapes, each worker replaying whole chunks).
// ---------------------------------------------------------------------------

typedef struct mvs_vrun {
    const mvs_tape *t;
    const mvs_plan *pl;
    mvs_hgeo g;
    float *arena;
    float *pg;
    float *tmp; // max_nv * L, for face expansion
    const float *in[2];
    float *out[2];
    size_t min_par;
} mvs_vrun;

static void vd_exec(mvs_vrun *h)
{
    const mvs_tape *t = h->t;
    const mvs_plan *pl = h->pl;
    const size_t L = h->g.L;
    const size_t mp = h->min_par;
    const uint32_t nx = h->g.nx, ny = h->g.ny, nz = h->g.nz, B = h->g.B;
    for (uint32_t i = 0u; i < t->n; i++) {
        const mvs_op *o = &t->ops[i];
        float *d = NULL;
        if (o->nv > 0u && o->kind != MV_PG && pl->base[i] != UINT32_MAX) {
            d = h->arena + (size_t)pl->base[i] * L;
        }
        const float *a = (o->a >= 0 && t->ops[o->a].kind != MV_PG &&
                          pl->base[o->a] != UINT32_MAX)
                             ? h->arena + (size_t)pl->base[o->a] * L
                             : NULL;
        const float *b = (o->b >= 0 && o->opc != OP_CAT &&
                          t->ops[o->b].kind != MV_PG &&
                          pl->base[o->b] != UINT32_MAX)
                             ? h->arena + (size_t)pl->base[o->b] * L
                             : NULL;
        const float *c = (o->c >= 0 && pl->base[o->c] != UINT32_MAX)
                             ? h->arena + (size_t)pl->base[o->c] * L
                             : NULL;
        const size_t nel = (size_t)o->nv * L;
        const float im = o->imm;
        switch (o->opc) {
        case OP_IN: {
            const float *src = h->in[o->k];
            const int nv = o->nv;
            mvs_par(L, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (int q = 0; q < nv; q++) {
                  cblas_scopy((int)(hi - lo), src + lo * (size_t)nv + q, nv,
                              d + (size_t)q * L + lo, 1);
              }
            });
            break;
        }
        case OP_INFACE: {
            const float *src = h->in[o->k];
            const size_t ox = (size_t)(nx + 1u) * ny * nz;
            const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
            if (o->axis == 0) {
                vDSP_mmov(src, d, nx, (vDSP_Length)ny * nz, nx + 1u, nx);
            } else if (o->axis == 1) {
                vDSP_mmov(src + ox, d, (vDSP_Length)nx * ny, nz,
                          (vDSP_Length)nx * (ny + 1u), (vDSP_Length)nx * ny);
            } else {
                memcpy(d, src + oy, L * sizeof(float));
            }
            break;
        }
        case OP_SLICE:
            break;
        case OP_CAT: {
            float *dst = d;
            for (int32_t j = 0; j < o->b; j++) {
                const int32_t v = t->args[o->k + j];
                const size_t cnt = (size_t)t->ops[v].nv * L;
                const float *sv = h->arena + (size_t)pl->base[v] * L;
                float *dv = dst;
                mvs_par(cnt, mp, ^(size_t lo, size_t hi, size_t w) {
                  (void)w;
                  memcpy(dv + lo, sv + lo, (hi - lo) * sizeof(float));
                });
                dst += cnt;
            }
            break;
        }
        case OP_ROLL: {
            size_t rows, n, inner;
            roll_geo(&h->g, o->axis, &rows, &n, &inner);
            const size_t s = roll_shift(o->k, n) * inner;
            const size_t len = n * inner;
            const size_t tot = rows * o->nv;
            mvs_par(tot, mp / (len > 0u ? len : 1u) + 1u,
                    ^(size_t lo, size_t hi, size_t w) {
                      (void)w;
                      const vDSP_Length nr = (vDSP_Length)(hi - lo);
                      const float *sr = a + lo * len;
                      float *dr = d + lo * len;
                      if (len - s > 0u) {
                          vDSP_mmov(sr, dr + s, len - s, nr, len, len);
                      }
                      if (s > 0u) {
                          vDSP_mmov(sr + (len - s), dr, s, nr, len, len);
                      }
                    });
            break;
        }
#define VD_RANGE(CALL)                                                         \
    mvs_par(nel, mp, ^(size_t lo, size_t hi, size_t w) {                       \
      (void)w;                                                                 \
      const vDSP_Length cnt = (vDSP_Length)(hi - lo);                          \
      (void)cnt;                                                               \
      CALL;                                                                    \
    })
        case OP_ADD: VD_RANGE(vDSP_vadd(a + lo, 1, b + lo, 1, d + lo, 1, cnt)); break;
        case OP_SUB: VD_RANGE(vDSP_vsub(b + lo, 1, a + lo, 1, d + lo, 1, cnt)); break;
        case OP_MUL: VD_RANGE(vDSP_vmul(a + lo, 1, b + lo, 1, d + lo, 1, cnt)); break;
        case OP_DIV: VD_RANGE(vDSP_vdiv(b + lo, 1, a + lo, 1, d + lo, 1, cnt)); break;
        case OP_MAX: VD_RANGE(vDSP_vmax(a + lo, 1, b + lo, 1, d + lo, 1, cnt)); break;
        case OP_MIN: VD_RANGE(vDSP_vmin(a + lo, 1, b + lo, 1, d + lo, 1, cnt)); break;
        case OP_ADDC: VD_RANGE(vDSP_vsadd(a + lo, 1, &im, d + lo, 1, cnt)); break;
        case OP_MULC: VD_RANGE(vDSP_vsmul(a + lo, 1, &im, d + lo, 1, cnt)); break;
        case OP_CSUB: {
            const float m1 = -1.0f;
            VD_RANGE(vDSP_vsmsa(a + lo, 1, &m1, &im, d + lo, 1, cnt));
            break;
        }
        case OP_CDIV: VD_RANGE(vDSP_svdiv(&im, a + lo, 1, d + lo, 1, cnt)); break;
        case OP_SQRT: {
            VD_RANGE({
                const int ni = (int)cnt;
                vvsqrtf(d + lo, a + lo, &ni);
            });
            break;
        }
        case OP_ABS: VD_RANGE(vDSP_vabs(a + lo, 1, d + lo, 1, cnt)); break;
        case OP_NEG: VD_RANGE(vDSP_vneg(a + lo, 1, d + lo, 1, cnt)); break;
#undef VD_RANGE
#define VD_EW(EXPR)                                                            \
    mvs_par(nel, mp, ^(size_t lo, size_t hi, size_t w) {                       \
      (void)w;                                                                 \
      for (size_t e = lo; e < hi; e++) d[e] = (EXPR);                          \
    })
        case OP_GTC: VD_EW(a[e] > im ? 1.0f : 0.0f); break;
        case OP_GEC: VD_EW(a[e] >= im ? 1.0f : 0.0f); break;
        case OP_LTC: VD_EW(a[e] < im ? 1.0f : 0.0f); break;
        case OP_LEC: VD_EW(a[e] <= im ? 1.0f : 0.0f); break;
        case OP_LE: VD_EW(a[e] <= b[e] ? 1.0f : 0.0f); break;
        case OP_SEL: VD_EW(a[e] != 0.0f ? b[e] : c[e]); break;
#undef VD_EW
        case OP_GMAX: {
            const size_t Lg = L / B;
            float *pgd = h->pg + (size_t)pl->pgi[i] * B;
            for (uint32_t gi = 0u; gi < B; gi++) {
                float part[MVS_THREADS];
                for (uint32_t w = 0u; w < MVS_THREADS; w++) part[w] = 0.0f;
                float *pp = part;
                const float *ag = a + (size_t)gi * Lg;
                mvs_par(Lg, mp, ^(size_t lo, size_t hi, size_t w) {
                  float m = 0.0f;
                  vDSP_maxv(ag + lo, 1, &m, (vDSP_Length)(hi - lo));
                  pp[w] = m;
                });
                float m = 0.0f;
                for (uint32_t w = 0u; w < MVS_THREADS; w++) m = fmaxf(m, part[w]);
                pgd[gi] = m;
            }
            break;
        }
        case OP_PGCDIV: {
            const float *ps = h->pg + (size_t)pl->pgi[o->a] * B;
            float *pgd = h->pg + (size_t)pl->pgi[i] * B;
            for (uint32_t gi = 0u; gi < B; gi++) pgd[gi] = im / ps[gi];
            break;
        }
        case OP_PGMUL: {
            const float *ps = h->pg + (size_t)pl->pgi[o->b] * B;
            const size_t Lg = L / B;
            const size_t blocks = (size_t)o->nv * B;
            mvs_par(blocks, blocks > 1u ? 2u : 1u,
                    ^(size_t lo, size_t hi, size_t w) {
                      (void)w;
                      for (size_t k = lo; k < hi; k++) {
                          vDSP_vsmul(a + k * Lg, 1, &ps[k % B], d + k * Lg, 1,
                                     (vDSP_Length)Lg);
                      }
                    });
            break;
        }
        case OP_OUT: {
            float *dst = h->out[o->k];
            const int nv = t->ops[o->a].nv;
            mvs_par(L, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (int q = 0; q < nv; q++) {
                  cblas_scopy((int)(hi - lo), a + (size_t)q * L + lo, 1,
                              dst + lo * (size_t)nv + q, nv);
              }
            });
            break;
        }
        case OP_OUTFACE: {
            float *dst = h->out[o->k];
            const size_t ox = (size_t)(nx + 1u) * ny * nz;
            const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
            const size_t pl_xy = (size_t)nx * ny;
            vDSP_mmov(a, dst, nx, (vDSP_Length)ny * nz, nx, nx + 1u);
            vDSP_mmov(a, dst + nx, 1, (vDSP_Length)ny * nz, nx, nx + 1u);
            vDSP_mmov(b, dst + ox, pl_xy, nz, pl_xy, pl_xy + nx);
            vDSP_mmov(b, dst + ox + pl_xy, nx, nz, pl_xy, pl_xy + nx);
            memcpy(dst + oy, c, L * sizeof(float));
            memcpy(dst + oy + L, c, pl_xy * sizeof(float));
            break;
        }
        case OP_OUTFX: {
            float *dst = h->out[o->k];
            const int nv = t->ops[o->a].nv;
            float *tmp = h->tmp;
            mvs_par(L, mp, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (int q = 0; q < nv; q++) {
                  cblas_scopy((int)(hi - lo), a + (size_t)q * L + lo, 1,
                              tmp + lo * (size_t)nv + q, nv);
              }
            });
            const size_t rows = L / nx;
            const size_t rl = (size_t)nx * (size_t)nv;
            mvs_par(rows, 64u, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              const vDSP_Length nr = (vDSP_Length)(hi - lo);
              vDSP_mmov(tmp + lo * rl, dst + lo * (rl + (size_t)nv), rl, nr,
                        rl, rl + (size_t)nv);
              vDSP_mmov(tmp + lo * rl, dst + lo * (rl + (size_t)nv) + rl,
                        (vDSP_Length)nv, nr, rl, rl + (size_t)nv);
            });
            break;
        }
        default:
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Case state
// ---------------------------------------------------------------------------

typedef struct mvs_gs {
    uint32_t B, nx, ny, nz;
    size_t nc, N;
    int mhd;
    float g, cfl;
    float inv_d[3];
    float *W;     // N * 8 primitives
    float *F[3];  // N * 7 face fluxes (lower face of each cell)
    float *E[3];  // N edge fields (MHD)
    float *U1, *U2;
    float *Bi[3], *B1[3], *B2[3], *Bo[3]; // compact face fields (MHD)
    float *smax;  // MVS_THREADS * B
    float *dt;    // B
} mvs_gs;

typedef struct mvs_state {
    mvs_kind kind;
    mvs_cand base_cand;
    int mhd;
    int pointwise;
    uint32_t B, nx, ny, nz, steps;
    uint32_t n;
    uint32_t nv_in, nv_out;
    size_t len_in[2], len_out[2];
    float gamma;
    float cfl;

    bm_gpu_mhd *eng;
    bm_mhd_riemann_params rp;
    bm_mhd_reconstruct_params cp;
    bm_mhd_step_params sp;

    // Ours: shared buffers.
    id<MTLBuffer> o_in0, o_in1, o_out0, o_out1;
    // Base: shared buffers every baseline reads and writes, plus the
    // stepper ping-pong pairs between steps.
    id<MTLBuffer> b_in0, b_in1, b_out0, b_out1;
    id<MTLBuffer> b_pa0, b_pa1, b_pb0, b_pb1;

    mvs_tape tape;
    mvs_plan plan;

    // Accelerate replay storage.
    float *vd_arena;
    float *vd_pg;
    float *vd_tmp;

    // GCD fused baseline storage.
    mvs_gs gs;

    // MPSGraph baseline.
    int has_mpsg;
    MPSGraph *mg;
    MPSGraphTensor *mg_feed0, *mg_feed1, *mg_res0, *mg_res1;
    MPSGraphExecutionDescriptor *mg_ed1, *mg_ed0;
    MPSGraphExecutable *mg_ex1, *mg_ex0;
    NSArray *mg_launch;
    int mg_ex_in_swap, mg_ex_out_swap;
} mvs_state;

// ---------------------------------------------------------------------------
// MPSGraph replay of the tape: cell arrays are [B, nz, ny, nx, nv] tensors,
// per-grid values [B, 1, 1, 1, 1]; feeds and results are flat views of the
// shared buffers.
// ---------------------------------------------------------------------------

static MPSGraphTensor *mg_roll(MPSGraph *g, MPSGraphTensor *x, NSUInteger dim,
                               size_t n, int shift)
{
    const size_t s = roll_shift(shift, n);
    if (s == 0u) return x;
    MPSGraphTensor *hi = [g sliceTensor:x
                              dimension:dim
                                  start:(NSInteger)(n - s)
                                 length:(NSInteger)s
                                   name:nil];
    MPSGraphTensor *lo = [g sliceTensor:x
                              dimension:dim
                                  start:0
                                 length:(NSInteger)(n - s)
                                   name:nil];
    return [g concatTensors:@[ hi, lo ] dimension:dim name:nil];
}

static MPSGraphTensor *mg_const(MPSGraph *g, float v)
{
    return [g constantWithScalar:(double)v dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mg_flat(MPSGraph *g, MPSGraphTensor *x, size_t len)
{
    return [g reshapeTensor:x withShape:@[ @(len) ] name:nil];
}

static int mg_build(mvs_state *st, uint32_t B, uint32_t nx, uint32_t ny,
                    uint32_t nz, const size_t gin[2], const size_t gout[2])
{
    const mvs_tape *t = &st->tape;
    MPSGraph *g = [[MPSGraph alloc] init];
    if (g == nil) return 0;
    NSMutableArray *vals = [NSMutableArray arrayWithCapacity:t->n];
    MPSGraphTensor *feed[2] = {nil, nil};
    MPSGraphTensor *res[2] = {nil, nil};
    const size_t ox = (size_t)(nx + 1u) * ny * nz;
    const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
    const size_t nface = oy + (size_t)nx * ny * (nz + 1u);
    for (uint32_t i = 0u; i < t->n; i++) {
        const mvs_op *o = &t->ops[i];
        MPSGraphTensor *x = nil;
        MPSGraphTensor *a = (o->a >= 0 && o->opc != OP_CAT)
                                ? (MPSGraphTensor *)vals[(NSUInteger)o->a]
                                : nil;
        MPSGraphTensor *b = (o->b >= 0 && o->opc != OP_CAT)
                                ? (MPSGraphTensor *)vals[(NSUInteger)o->b]
                                : nil;
        MPSGraphTensor *c = o->c >= 0 ? (MPSGraphTensor *)vals[(NSUInteger)o->c]
                                      : nil;
        NSArray *shape = @[ @(B), @(nz), @(ny), @(nx), @(o->nv) ];
        switch (o->opc) {
        case OP_IN: {
            const int k = o->k;
            if (feed[k] == nil) {
                feed[k] = [g placeholderWithShape:@[ @(gin[k]) ]
                                         dataType:MPSDataTypeFloat32
                                             name:nil];
            }
            x = [g reshapeTensor:feed[k] withShape:shape name:nil];
            break;
        }
        case OP_INFACE: {
            if (feed[1] == nil) {
                feed[1] = [g placeholderWithShape:@[ @(nface) ]
                                         dataType:MPSDataTypeFloat32
                                             name:nil];
            }
            if (o->axis == 0) {
                MPSGraphTensor *s = [g sliceTensor:feed[1] dimension:0 start:0
                                            length:(NSInteger)ox name:nil];
                s = [g reshapeTensor:s
                           withShape:@[ @1, @(nz), @(ny), @(nx + 1u), @1 ]
                                name:nil];
                x = [g sliceTensor:s dimension:3 start:0 length:nx name:nil];
            } else if (o->axis == 1) {
                MPSGraphTensor *s = [g sliceTensor:feed[1]
                                         dimension:0
                                             start:(NSInteger)ox
                                            length:(NSInteger)(oy - ox)
                                              name:nil];
                s = [g reshapeTensor:s
                           withShape:@[ @1, @(nz), @(ny + 1u), @(nx), @1 ]
                                name:nil];
                x = [g sliceTensor:s dimension:2 start:0 length:ny name:nil];
            } else {
                MPSGraphTensor *s = [g sliceTensor:feed[1]
                                         dimension:0
                                             start:(NSInteger)oy
                                            length:(NSInteger)(nface - oy)
                                              name:nil];
                s = [g reshapeTensor:s
                           withShape:@[ @1, @(nz + 1u), @(ny), @(nx), @1 ]
                                name:nil];
                x = [g sliceTensor:s dimension:1 start:0 length:nz name:nil];
            }
            break;
        }
        case OP_SLICE:
            x = [g sliceTensor:a dimension:4 start:o->k length:1 name:nil];
            break;
        case OP_CAT: {
            NSMutableArray *parts = [NSMutableArray arrayWithCapacity:(NSUInteger)o->b];
            for (int32_t j = 0; j < o->b; j++) {
                [parts addObject:vals[(NSUInteger)t->args[o->k + j]]];
            }
            x = [g concatTensors:parts dimension:4 name:nil];
            break;
        }
        case OP_ROLL: {
            const NSUInteger dim = o->axis == 0 ? 3u : (o->axis == 1 ? 2u : 1u);
            const size_t n = o->axis == 0 ? nx : (o->axis == 1 ? ny : nz);
            x = mg_roll(g, a, dim, n, o->k);
            break;
        }
        case OP_ADD: x = [g additionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_SUB: x = [g subtractionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_MUL: x = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_DIV: x = [g divisionWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_MAX: x = [g maximumWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_MIN: x = [g minimumWithPrimaryTensor:a secondaryTensor:b name:nil]; break;
        case OP_ADDC:
            x = [g additionWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_MULC:
            x = [g multiplicationWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_CSUB:
            x = [g subtractionWithPrimaryTensor:mg_const(g, o->imm) secondaryTensor:a name:nil];
            break;
        case OP_CDIV:
        case OP_PGCDIV:
            x = [g divisionWithPrimaryTensor:mg_const(g, o->imm) secondaryTensor:a name:nil];
            break;
        case OP_SQRT: x = [g squareRootWithTensor:a name:nil]; break;
        case OP_ABS: x = [g absoluteWithTensor:a name:nil]; break;
        case OP_NEG: x = [g negativeWithTensor:a name:nil]; break;
        case OP_GTC:
            x = [g greaterThanWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_GEC:
            x = [g greaterThanOrEqualToWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_LTC:
            x = [g lessThanWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_LEC:
            x = [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:mg_const(g, o->imm) name:nil];
            break;
        case OP_LE:
            x = [g lessThanOrEqualToWithPrimaryTensor:a secondaryTensor:b name:nil];
            break;
        case OP_SEL:
            x = [g selectWithPredicateTensor:a truePredicateTensor:b falsePredicateTensor:c name:nil];
            break;
        case OP_GMAX:
            x = [g reductionMaximumWithTensor:a axes:@[ @1, @2, @3, @4 ] name:nil];
            break;
        case OP_PGMUL:
            x = [g multiplicationWithPrimaryTensor:a secondaryTensor:b name:nil];
            break;
        case OP_OUT: {
            res[o->k] = mg_flat(g, a, gout[o->k]);
            break;
        }
        case OP_OUTFACE: {
            MPSGraphTensor *fx = [g concatTensors:@[ a, [g sliceTensor:a dimension:3 start:0 length:1 name:nil] ]
                                        dimension:3
                                             name:nil];
            MPSGraphTensor *fy = [g concatTensors:@[ b, [g sliceTensor:b dimension:2 start:0 length:1 name:nil] ]
                                        dimension:2
                                             name:nil];
            MPSGraphTensor *fz = [g concatTensors:@[ c, [g sliceTensor:c dimension:1 start:0 length:1 name:nil] ]
                                        dimension:1
                                             name:nil];
            res[o->k] = [g concatTensors:@[ mg_flat(g, fx, ox), mg_flat(g, fy, oy - ox),
                                            mg_flat(g, fz, nface - oy) ]
                               dimension:0
                                    name:nil];
            break;
        }
        case OP_OUTFX: {
            MPSGraphTensor *f = [g concatTensors:@[ a, [g sliceTensor:a dimension:3 start:0 length:1 name:nil] ]
                                       dimension:3
                                            name:nil];
            res[o->k] = mg_flat(g, f, gout[o->k]);
            break;
        }
        default:
            break;
        }
        [vals addObject:(x != nil ? (id)x : (id)[NSNull null])];
    }
    if (feed[0] == nil || res[0] == nil) return 0;

    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    MPSGraphExecutionDescriptor *ed1 = [[MPSGraphExecutionDescriptor alloc] init];
    ed1.compilationDescriptor = cd1;
    MPSGraphExecutionDescriptor *ed0 = [[MPSGraphExecutionDescriptor alloc] init];
    ed0.compilationDescriptor = cd0;

    NSMutableDictionary *tf = [NSMutableDictionary dictionary];
    for (int k = 0; k < 2; k++) {
        if (feed[k] == nil) continue;
        tf[feed[k]] = [[MPSGraphShapedType alloc] initWithShape:@[ @(gin[k]) ]
                                                       dataType:MPSDataTypeFloat32];
    }
    NSArray *targets = res[1] != nil ? @[ res[0], res[1] ] : @[ res[0] ];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
    MPSGraphExecutable *ex1 = [g compileWithDevice:mdev
                                             feeds:tf
                                     targetTensors:targets
                                  targetOperations:nil
                             compilationDescriptor:cd1];
    MPSGraphExecutable *ex0 = [g compileWithDevice:mdev
                                             feeds:tf
                                     targetTensors:targets
                                  targetOperations:nil
                             compilationDescriptor:cd0];
    if (ex1 == nil || ex0 == nil) return 0;
    st->mg_ex_in_swap = (feed[1] != nil && ex1.feedTensors.count == 2u &&
                         ex1.feedTensors[0] == feed[1])
                            ? 1
                            : 0;
    st->mg_ex_out_swap = (res[1] != nil && ex1.targetTensors.count == 2u &&
                          ex1.targetTensors[0] == res[1])
                             ? 1
                             : 0;
    st->mg = g;
    st->mg_feed0 = feed[0];
    st->mg_feed1 = feed[1];
    st->mg_res0 = res[0];
    st->mg_res1 = res[1];
    st->mg_ed1 = ed1;
    st->mg_ed0 = ed0;
    st->mg_ex1 = ex1;
    st->mg_ex0 = ex0;
    return 1;
}

static MPSGraphTensorData *mg_td(id<MTLBuffer> buf, size_t off_floats,
                                 size_t len)
{
    if (off_floats == 0u && buf.length == len * sizeof(float)) {
        return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                       shape:@[ @(len) ]
                                                    dataType:MPSDataTypeFloat32];
    }
    MPSNDArrayDescriptor *d =
        [MPSNDArrayDescriptor descriptorWithDataType:MPSDataTypeFloat32
                                               shape:@[ @(len) ]];
    MPSNDArray *arr = [[MPSNDArray alloc] initWithBuffer:buf
                                                  offset:off_floats * sizeof(float)
                                              descriptor:d];
    if (arr == nil) return nil;
    return [[MPSGraphTensorData alloc] initWithMPSNDArray:arr];
}

static bm_status mg_run(mvs_state *st, mvs_cand c)
{
    MPSCommandBuffer *mcb =
        [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    const int ex = c == MC_MPSG_EX_L1 || c == MC_MPSG_EX_L0;
    MPSGraphExecutable *exe = c == MC_MPSG_EX_L1 ? st->mg_ex1 : st->mg_ex0;
    MPSGraphExecutionDescriptor *ed = c == MC_MPSG_L1 ? st->mg_ed1 : st->mg_ed0;
    for (NSArray *l in st->mg_launch) {
        MPSGraphTensorData *i0 = l[0], *o0 = l[2];
        id i1 = l[1], o1 = l[3];
        const int two_in = i1 != (id)[NSNull null];
        const int two_out = o1 != (id)[NSNull null];
        if (ex) {
            NSArray *ins = !two_in ? @[ i0 ]
                                   : (st->mg_ex_in_swap ? @[ i1, i0 ] : @[ i0, i1 ]);
            NSArray *outs = !two_out ? @[ o0 ]
                                     : (st->mg_ex_out_swap ? @[ o1, o0 ] : @[ o0, o1 ]);
            [exe encodeToCommandBuffer:mcb
                           inputsArray:ins
                          resultsArray:outs
                   executionDescriptor:nil];
        } else {
            NSDictionary *feeds = two_in ? @{st->mg_feed0 : i0, st->mg_feed1 : i1}
                                         : @{st->mg_feed0 : i0};
            NSDictionary *res = two_out ? @{st->mg_res0 : o0, st->mg_res1 : o1}
                                        : @{st->mg_res0 : o0};
            [st->mg encodeToCommandBuffer:mcb
                                    feeds:feeds
                         targetOperations:nil
                        resultsDictionary:res
                      executionDescriptor:ed];
        }
    }
    return mvs_wait_mps_cb(mcb);
}

// ---------------------------------------------------------------------------
// Zero-malloc 10-core GCD baselines: fused scalar float code, one pass per
// stage phase, every scratch array allocated once in prepare.
// ---------------------------------------------------------------------------

typedef struct gprim {
    float r, vn, vt1, vt2, p, bn, bt1, bt2;
} gprim;

typedef struct gflux {
    float f[7];
} gflux;

static inline float g_weno(float qm2, float qm1, float q0, float qp1, float qp2)
{
    const float dm2 = qm2 - q0, dm1 = qm1 - q0, dp1 = qp1 - q0, dp2 = qp2 - q0;
    const float p0 = (2.0f * dm2 - 7.0f * dm1) * (1.0f / 6.0f);
    const float p1 = (2.0f * dp1 - dm1) * (1.0f / 6.0f);
    const float p2 = (5.0f * dp1 - dp2) * (1.0f / 6.0f);
    const float a0 = dm2 - 2.0f * dm1, b0 = dm2 - 4.0f * dm1;
    const float a1 = dm1 + dp1, b1 = dm1 - dp1;
    const float a2 = dp2 - 2.0f * dp1, b2 = dp2 - 4.0f * dp1;
    const float c13 = 13.0f / 12.0f;
    const float be0 = c13 * a0 * a0 + 0.25f * b0 * b0;
    const float be1 = c13 * a1 * a1 + 0.25f * b1 * b1;
    const float be2 = c13 * a2 * a2 + 0.25f * b2 * b2;
    const float tau = fabsf(be0 - be2);
    const float w0 = 0.1f * (1.0f + tau / (be0 + MVS_WENO_EPS));
    const float w1 = 0.6f * (1.0f + tau / (be1 + MVS_WENO_EPS));
    const float w2 = 0.3f * (1.0f + tau / (be2 + MVS_WENO_EPS));
    return q0 + (w0 * p0 + w1 * p1 + w2 * p2) / (w0 + w1 + w2);
}

static inline float g_fast(float g, float p, float r, float bn, float b2)
{
    const float a2 = g * p / r;
    const float s = a2 + b2 / r;
    const float q = 4.0f * (a2 / s) * ((bn * bn / r) / s);
    return sqrtf(0.5f * s * (1.0f + sqrtf(fmaxf(1.0f - q, 0.0f))));
}

static inline float g_eint(const gprim *s, float gm1inv)
{
    return s->p * gm1inv +
           0.5f * s->r * (s->vn * s->vn + s->vt1 * s->vt1 + s->vt2 * s->vt2);
}

static inline void g_eflux(const gprim *s, float e, gflux *f)
{
    const float m = s->r * s->vn;
    f->f[0] = m;
    f->f[1] = m * s->vn + s->p;
    f->f[2] = m * s->vt1;
    f->f[3] = m * s->vt2;
    f->f[4] = (e + s->p) * s->vn;
    f->f[5] = 0.0f;
    f->f[6] = 0.0f;
}

static inline gflux g_hllc(const gprim *L, const gprim *R, float g)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const float eL = g_eint(L, gm1inv), eR = g_eint(R, gm1inv);
    const float cL = sqrtf(g * L->p / L->r), cR = sqrtf(g * R->p / R->r);
    const float sl = sqrtf(L->r), sr = sqrtf(R->r);
    const float inv = 1.0f / (sl + sr);
    const float un = (sl * L->vn + sr * R->vn) * inv;
    const float u1 = (sl * L->vt1 + sr * R->vt1) * inv;
    const float u2 = (sl * L->vt2 + sr * R->vt2) * inv;
    const float h = (sl * ((eL + L->p) / L->r) + sr * ((eR + R->p) / R->r)) * inv;
    const float c2 = (g - 1.0f) * (h - 0.5f * (un * un + u1 * u1 + u2 * u2));
    const float c = sqrtf(fmaxf(c2, 0.0f));
    const float SL = fminf(L->vn - cL, un - c);
    const float SR = fmaxf(R->vn + cR, un + c);
    gflux f;
    if (SL >= 0.0f) {
        g_eflux(L, eL, &f);
        return f;
    }
    if (SR <= 0.0f) {
        g_eflux(R, eR, &f);
        return f;
    }
    const float dL = L->r * (SL - L->vn), dR = R->r * (SR - R->vn);
    const float den = dR - dL;
    const float SM = (dR * R->vn - dL * L->vn - (R->p - L->p)) / den;
    const float ps = (dR * L->p - dL * R->p + dL * dR * (R->vn - L->vn)) / den;
    const gprim *s = SM >= 0.0f ? L : R;
    const float e = SM >= 0.0f ? eL : eR, S = SM >= 0.0f ? SL : SR;
    g_eflux(s, e, &f);
    const float rs = s->r * (S - s->vn) / (S - SM);
    const float es = ((S - s->vn) * e - s->p * s->vn + ps * SM) / (S - SM);
    f.f[0] += S * (rs - s->r);
    f.f[1] += S * (rs * SM - s->r * s->vn);
    f.f[2] += S * (rs * s->vt1 - s->r * s->vt1);
    f.f[3] += S * (rs * s->vt2 - s->r * s->vt2);
    f.f[4] += S * (es - e);
    return f;
}

static inline void g_mflux(const gprim *s, float e, float pt, gflux *f)
{
    const float m = s->r * s->vn;
    const float vb = s->vn * s->bn + s->vt1 * s->bt1 + s->vt2 * s->bt2;
    f->f[0] = m;
    f->f[1] = m * s->vn + pt - s->bn * s->bn;
    f->f[2] = m * s->vt1 - s->bn * s->bt1;
    f->f[3] = m * s->vt2 - s->bn * s->bt2;
    f->f[4] = (e + pt) * s->vn - s->bn * vb;
    f->f[5] = s->bt1 * s->vn - s->bn * s->vt1;
    f->f[6] = s->bt2 * s->vn - s->bn * s->vt2;
}

typedef struct gstar {
    float rs, vt1, vt2, bt1, bt2, es;
} gstar;

static inline gstar g_star(const gprim *s, float e, float pt, float S, float SM,
                           float pts)
{
    gstar o;
    const float bn = s->bn;
    const float d = s->r * (S - s->vn);
    o.rs = d / (S - SM);
    const float den = d * (S - SM) - bn * bn;
    const float mag = fabsf(d * (S - SM)) + bn * bn;
    if (fabsf(den) <= MVS_DEGEN_REL * mag) {
        o.vt1 = s->vt1;
        o.vt2 = s->vt2;
        o.bt1 = s->bt1;
        o.bt2 = s->bt2;
    } else {
        const float inv = 1.0f / den;
        const float t = bn * (SM - s->vn) * inv;
        const float fb = (d * (S - s->vn) - bn * bn) * inv;
        o.vt1 = s->vt1 - s->bt1 * t;
        o.vt2 = s->vt2 - s->bt2 * t;
        o.bt1 = s->bt1 * fb;
        o.bt2 = s->bt2 * fb;
    }
    const float vb = s->vn * bn + s->vt1 * s->bt1 + s->vt2 * s->bt2;
    const float vbs = SM * bn + o.vt1 * o.bt1 + o.vt2 * o.bt2;
    o.es = ((S - s->vn) * e - pt * s->vn + pts * SM + bn * (vb - vbs)) / (S - SM);
    return o;
}

static inline void g_add_star(const gprim *s, float e, float S, float SM,
                              const gstar *st, gflux *f)
{
    f->f[0] += S * (st->rs - s->r);
    f->f[1] += S * (st->rs * SM - s->r * s->vn);
    f->f[2] += S * (st->rs * st->vt1 - s->r * s->vt1);
    f->f[3] += S * (st->rs * st->vt2 - s->r * s->vt2);
    f->f[4] += S * (st->es - e);
    f->f[5] += S * (st->bt1 - s->bt1);
    f->f[6] += S * (st->bt2 - s->bt2);
}

static inline gflux g_hlld(const gprim *L, const gprim *R, float g)
{
    const float gm1inv = 1.0f / (g - 1.0f);
    const float bn = L->bn;
    const float b2L = bn * bn + L->bt1 * L->bt1 + L->bt2 * L->bt2;
    const float b2R = bn * bn + R->bt1 * R->bt1 + R->bt2 * R->bt2;
    const float eL = g_eint(L, gm1inv) + 0.5f * b2L;
    const float eR = g_eint(R, gm1inv) + 0.5f * b2R;
    const float ptL = L->p + 0.5f * b2L, ptR = R->p + 0.5f * b2R;
    const float cmax = fmaxf(g_fast(g, L->p, L->r, bn, b2L),
                             g_fast(g, R->p, R->r, bn, b2R));
    const float SL = fminf(L->vn, R->vn) - cmax;
    const float SR = fmaxf(L->vn, R->vn) + cmax;
    gflux f;
    if (SL >= 0.0f) {
        g_mflux(L, eL, ptL, &f);
        return f;
    }
    if (SR <= 0.0f) {
        g_mflux(R, eR, ptR, &f);
        return f;
    }
    const float dL = L->r * (SL - L->vn), dR = R->r * (SR - R->vn);
    const float den = dR - dL;
    const float SM = (dR * R->vn - dL * L->vn - (ptR - ptL)) / den;
    const float pts = (dR * ptL - dL * ptR + dL * dR * (R->vn - L->vn)) / den;
    const gstar sL = g_star(L, eL, ptL, SL, SM, pts);
    const gstar sR = g_star(R, eR, ptR, SR, SM, pts);
    const float sqL = sqrtf(sL.rs), sqR = sqrtf(sR.rs);
    const float abn = fabsf(bn);
    const float SLs = SM - abn / sqL, SRs = SM + abn / sqR;
    if (SLs >= 0.0f) {
        g_mflux(L, eL, ptL, &f);
        g_add_star(L, eL, SL, SM, &sL, &f);
        return f;
    }
    if (SRs <= 0.0f) {
        g_mflux(R, eR, ptR, &f);
        g_add_star(R, eR, SR, SM, &sR, &f);
        return f;
    }
    const float sgn = bn >= 0.0f ? 1.0f : -1.0f;
    const float isum = 1.0f / (sqL + sqR);
    const float vt1s = (sqL * sL.vt1 + sqR * sR.vt1 + (sR.bt1 - sL.bt1) * sgn) * isum;
    const float vt2s = (sqL * sL.vt2 + sqR * sR.vt2 + (sR.bt2 - sL.bt2) * sgn) * isum;
    const float bt1s =
        (sqL * sR.bt1 + sqR * sL.bt1 + sqL * sqR * (sR.vt1 - sL.vt1) * sgn) * isum;
    const float bt2s =
        (sqL * sR.bt2 + sqR * sL.bt2 + sqL * sqR * (sR.vt2 - sL.vt2) * sgn) * isum;
    const float vbss = SM * bn + vt1s * bt1s + vt2s * bt2s;
    const int left = SM >= 0.0f;
    const gprim *s = left ? L : R;
    const gstar *st = left ? &sL : &sR;
    const float e = left ? eL : eR, pt = left ? ptL : ptR;
    const float S = left ? SL : SR, Ss = left ? SLs : SRs;
    const float sq = left ? sqL : sqR;
    const float vbs = SM * bn + st->vt1 * st->bt1 + st->vt2 * st->bt2;
    const float es2 = left ? st->es - sq * (vbs - vbss) * sgn
                           : st->es + sq * (vbs - vbss) * sgn;
    g_mflux(s, e, pt, &f);
    g_add_star(s, e, S, SM, st, &f);
    f.f[0] += Ss * (st->rs - st->rs);
    f.f[1] += Ss * (st->rs * SM - st->rs * SM);
    f.f[2] += Ss * (st->rs * vt1s - st->rs * st->vt1);
    f.f[3] += Ss * (st->rs * vt2s - st->rs * st->vt2);
    f.f[4] += Ss * (es2 - st->es);
    f.f[5] += Ss * (bt1s - st->bt1);
    f.f[6] += Ss * (bt2s - st->bt2);
    return f;
}

static inline void g_cons_prim(const float *u, int mhd, float bn, float g,
                               gprim *s)
{
    s->r = u[0];
    const float inv = 1.0f / s->r;
    s->vn = u[1] * inv;
    s->vt1 = u[2] * inv;
    s->vt2 = u[3] * inv;
    const float ke = 0.5f * (u[1] * s->vn + u[2] * s->vt1 + u[3] * s->vt2);
    float rest = u[4] - ke;
    if (mhd) {
        rest -= 0.5f * (u[5] * u[5] + u[6] * u[6] + u[7] * u[7]);
        s->bn = bn;
        s->bt1 = u[6];
        s->bt2 = u[7];
    } else {
        s->bn = s->bt1 = s->bt2 = 0.0f;
    }
    s->p = rest * (g - 1.0f);
}

static void gcd_riemann(const float *ul, const float *ur, float *out,
                        uint32_t n, int mhd, float g)
{
    const uint32_t nv = mhd ? 8u : 5u;
    mvs_par(n, 4096u, ^(size_t lo, size_t hi, size_t w) {
      (void)w;
      for (size_t i = lo; i < hi; i++) {
          const float *a = ul + i * nv, *b = ur + i * nv;
          float *o = out + i * nv;
          const float bn = mhd ? 0.5f * a[5] + 0.5f * b[5] : 0.0f;
          gprim L, R;
          g_cons_prim(a, mhd, bn, g, &L);
          g_cons_prim(b, mhd, bn, g, &R);
          const gflux f = mhd ? g_hlld(&L, &R, g) : g_hllc(&L, &R, g);
          for (int v = 0; v < 5; v++) o[v] = f.f[v];
          if (mhd) {
              o[5] = 0.0f;
              o[6] = f.f[5];
              o[7] = f.f[6];
          }
      }
    });
}

static void gcd_recon(const float *q, float *ql, float *qr, uint32_t nx,
                      uint32_t ny, uint32_t nz, uint32_t nv)
{
    const size_t rows = (size_t)ny * nz;
    mvs_par(rows, 8u, ^(size_t lo, size_t hi, size_t w) {
      (void)w;
      for (size_t r = lo; r < hi; r++) {
          const float *row = q + r * nx * nv;
          for (uint32_t f = 0u; f <= nx; f++) {
              uint32_t cell[6];
              for (int k = 0; k < 6; k++) {
                  long c = (long)f - 3 + k;
                  c %= (long)nx;
                  if (c < 0) c += (long)nx;
                  cell[k] = (uint32_t)c;
              }
              float *ol = ql + (r * (nx + 1u) + f) * nv;
              float *orr = qr + (r * (nx + 1u) + f) * nv;
              for (uint32_t v = 0u; v < nv; v++) {
                  float s[6];
                  for (int k = 0; k < 6; k++) s[k] = row[cell[k] * nv + v];
                  ol[v] = g_weno(s[0], s[1], s[2], s[3], s[4]);
                  orr[v] = g_weno(s[5], s[4], s[3], s[2], s[1]);
              }
          }
      }
    });
}

static inline size_t gs_nb(const mvs_gs *s, size_t e, int a, int o)
{
    const size_t nx = s->nx, ny = s->ny, nz = s->nz;
    if (a == 0) {
        const size_t i = e % nx;
        long ii = (long)i + o;
        if (ii < 0) ii += (long)nx;
        if (ii >= (long)nx) ii -= (long)nx;
        return e - i + (size_t)ii;
    }
    if (a == 1) {
        const size_t j = (e / nx) % ny;
        long jj = (long)j + o;
        if (jj < 0) jj += (long)ny;
        if (jj >= (long)ny) jj -= (long)ny;
        return (size_t)((long)e + (jj - (long)j) * (long)nx);
    }
    const size_t pl = nx * ny;
    const size_t k = (e / pl) % nz;
    long kk = (long)k + o;
    if (kk < 0) kk += (long)nz;
    if (kk >= (long)nz) kk -= (long)nz;
    return (size_t)((long)e + (kk - (long)k) * (long)pl);
}

static inline float gs_cemf(const float *W, size_t x, int a)
{
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    return W[x * 8u + 1u + (uint32_t)c] * W[x * 8u + 5u + (uint32_t)b] -
           W[x * 8u + 1u + (uint32_t)b] * W[x * 8u + 5u + (uint32_t)c];
}

static inline float gs_upwind(float m, float lo, float hi)
{
    if (m > 0.0f) return lo;
    if (m < 0.0f) return hi;
    return 0.5f * (lo + hi);
}

// Advances B grids by steps SSPRK3 steps. u_in/u_out are AoS cell states;
// for MHD b_in/b_out are face fields in the library layout.
static void gcd_step(mvs_gs *s, const float *u_in, const float *b_in,
                     float *u_out, float *b_out, uint32_t steps)
{
    const size_t N = s->N, nc = s->nc;
    const uint32_t B = s->B, nx = s->nx, ny = s->ny, nz = s->nz;
    const int mhd = s->mhd;
    const float g = s->g;
    const float a0s[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float a1s[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    const size_t ox = (size_t)(nx + 1u) * ny * nz;
    const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
    mvs_gs *S = s;
    if (mhd) {
        vDSP_mmov(b_in, s->Bi[0], nx, (vDSP_Length)ny * nz, nx + 1u, nx);
        vDSP_mmov(b_in + ox, s->Bi[1], (vDSP_Length)nx * ny, nz,
                  (vDSP_Length)nx * (ny + 1u), (vDSP_Length)nx * ny);
        memcpy(s->Bi[2], b_in + oy, N * sizeof(float));
    }
    for (uint32_t step = 0u; step < steps; step++) {
        const float *ub = step == 0u ? u_in : u_out;
        float *const *bb = step == 0u ? s->Bi : s->Bo;
        for (int st = 0; st < 3; st++) {
            const float *us = st == 0 ? ub : (st == 1 ? s->U1 : s->U2);
            float *ud = st == 0 ? s->U1 : (st == 1 ? s->U2 : u_out);
            float *const *bs = st == 0 ? bb : (st == 1 ? s->B1 : s->B2);
            float *const *bd = st == 0 ? s->B1 : (st == 1 ? s->B2 : s->Bo);
            const int want = st == 0;
            const float a0 = a0s[st], a1 = a1s[st];
            const int first = st == 0;
            if (want) {
                for (size_t k = 0u; k < (size_t)MVS_THREADS * B; k++) s->smax[k] = 0.0f;
            }
            mvs_par(N, 2048u, ^(size_t lo, size_t hi, size_t w) {
              for (size_t e = lo; e < hi; e++) {
                  const float *c = us + e * 5u;
                  float *W = S->W + e * 8u;
                  const float r = c[0], inv = 1.0f / r;
                  const float v0 = c[1] * inv, v1 = c[2] * inv, v2 = c[3] * inv;
                  const float ke = 0.5f * (c[1] * v0 + c[2] * v1 + c[3] * v2);
                  float bc[3] = {0.0f, 0.0f, 0.0f};
                  if (mhd) {
                      for (int a = 0; a < 3; a++) {
                          bc[a] = 0.5f * bs[a][e] + 0.5f * bs[a][gs_nb(S, e, a, 1)];
                      }
                  }
                  const float b2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
                  const float p = (c[4] - ke - 0.5f * b2) * (g - 1.0f);
                  W[0] = r;
                  W[1] = v0;
                  W[2] = v1;
                  W[3] = v2;
                  W[4] = p;
                  W[5] = bc[0];
                  W[6] = bc[1];
                  W[7] = bc[2];
                  if (want) {
                      const float v[3] = {v0, v1, v2};
                      float sp = 0.0f;
                      for (int a = 0; a < 3; a++) {
                          const float ca = mhd ? g_fast(g, p, r, bc[a], b2)
                                               : sqrtf(g * p / r);
                          sp += (fabsf(v[a]) + ca) * S->inv_d[a];
                      }
                      float *m = &S->smax[w * B + e / nc];
                      if (sp > *m) *m = sp;
                  }
              }
            });
            if (want) {
                for (uint32_t gi = 0u; gi < B; gi++) {
                    float m = 0.0f;
                    for (uint32_t w = 0u; w < MVS_THREADS; w++) {
                        m = fmaxf(m, s->smax[w * B + gi]);
                    }
                    s->dt[gi] = s->cfl / m;
                }
            }
            mvs_par(N, 2048u, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t e = lo; e < hi; e++) {
                  for (int a = 0; a < 3; a++) {
                      const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
                      const int slot[7] = {0, 1 + a, 1 + t1, 1 + t2, 4, 5 + t1, 5 + t2};
                      const int nrec = mhd ? 7 : 5;
                      size_t cell[6];
                      for (int k = 0; k < 6; k++) cell[k] = gs_nb(S, e, a, k - 3);
                      float lw[7], rw[7];
                      for (int v = 0; v < nrec; v++) {
                          float q[6];
                          for (int k = 0; k < 6; k++) q[k] = S->W[cell[k] * 8u + (uint32_t)slot[v]];
                          lw[v] = g_weno(q[0], q[1], q[2], q[3], q[4]);
                          rw[v] = g_weno(q[5], q[4], q[3], q[2], q[1]);
                      }
                      gprim L = {lw[0], lw[1], lw[2], lw[3], lw[4], 0.0f, 0.0f, 0.0f};
                      gprim R = {rw[0], rw[1], rw[2], rw[3], rw[4], 0.0f, 0.0f, 0.0f};
                      gflux f;
                      if (mhd) {
                          L.bn = R.bn = bs[a][e];
                          L.bt1 = lw[5];
                          L.bt2 = lw[6];
                          R.bt1 = rw[5];
                          R.bt2 = rw[6];
                          f = g_hlld(&L, &R, g);
                      } else {
                          f = g_hllc(&L, &R, g);
                      }
                      float *o = S->F[a] + e * 7u;
                      float m[3];
                      m[a] = f.f[1];
                      m[t1] = f.f[2];
                      m[t2] = f.f[3];
                      o[0] = f.f[0];
                      o[1] = m[0];
                      o[2] = m[1];
                      o[3] = m[2];
                      o[4] = f.f[4];
                      o[5] = f.f[6];
                      o[6] = -f.f[5];
                  }
              }
            });
            if (mhd) {
                mvs_par(N, 2048u, ^(size_t lo, size_t hi, size_t w) {
                  (void)w;
                  for (size_t e = lo; e < hi; e++) {
                      for (int a = 0; a < 3; a++) {
                          const int b = (a + 1) % 3, c = (a + 2) % 3;
                          const size_t ec = gs_nb(S, e, c, -1), eb = gs_nb(S, e, b, -1);
                          const size_t ebc = gs_nb(S, eb, c, -1);
                          const float *fb1 = S->F[b] + e * 7u, *fb0 = S->F[b] + ec * 7u;
                          const float *fc1 = S->F[c] + e * 7u, *fc0 = S->F[c] + eb * 7u;
                          const float e11 = gs_cemf(S->W, e, a), e10 = gs_cemf(S->W, ec, a);
                          const float e01 = gs_cemf(S->W, eb, a), e00 = gs_cemf(S->W, ebc, a);
                          const float Eb0 = fb0[6], Eb1 = fb1[6], Ec0 = fc0[5], Ec1 = fc1[5];
                          const float A1 = gs_upwind(fb1[0], e01 - Ec0, e11 - Ec1);
                          const float A2 = gs_upwind(fb0[0], Ec0 - e00, Ec1 - e10);
                          const float B1 = gs_upwind(fc1[0], e10 - Eb0, e11 - Eb1);
                          const float B2 = gs_upwind(fc0[0], Eb0 - e00, Eb1 - e01);
                          S->E[a][e] = 0.25f * (Eb1 + Eb0 + Ec1 + Ec0) +
                                       0.25f * (A1 - A2) + 0.25f * (B1 - B2);
                      }
                  }
                });
                mvs_par(N, 2048u, ^(size_t lo, size_t hi, size_t w) {
                  (void)w;
                  for (size_t e = lo; e < hi; e++) {
                      const float dt = S->dt[e / nc];
                      for (int a = 0; a < 3; a++) {
                          const int b = (a + 1) % 3, c = (a + 2) % 3;
                          const float rhs =
                              -((S->E[c][gs_nb(S, e, b, 1)] - S->E[c][e]) * S->inv_d[b] -
                                (S->E[b][gs_nb(S, e, c, 1)] - S->E[b][e]) * S->inv_d[c]);
                          const float bn = bs[a][e] + rhs * dt;
                          bd[a][e] = first ? bn : a0 * bb[a][e] + a1 * bn;
                      }
                  }
                });
            }
            mvs_par(N, 2048u, ^(size_t lo, size_t hi, size_t w) {
              (void)w;
              for (size_t e = lo; e < hi; e++) {
                  const float dt = S->dt[e / nc];
                  size_t up[3];
                  for (int a = 0; a < 3; a++) up[a] = gs_nb(S, e, a, 1);
                  for (int v = 0; v < 5; v++) {
                      const float div =
                          (S->F[0][up[0] * 7u + (uint32_t)v] - S->F[0][e * 7u + (uint32_t)v]) * S->inv_d[0] +
                          (S->F[1][up[1] * 7u + (uint32_t)v] - S->F[1][e * 7u + (uint32_t)v]) * S->inv_d[1] +
                          (S->F[2][up[2] * 7u + (uint32_t)v] - S->F[2][e * 7u + (uint32_t)v]) * S->inv_d[2];
                      const float un = us[e * 5u + (uint32_t)v] - div * dt;
                      ud[e * 5u + (uint32_t)v] =
                          first ? un : a0 * ub[e * 5u + (uint32_t)v] + a1 * un;
                  }
              }
            });
        }
    }
    if (mhd) {
        const size_t pxy = (size_t)nx * ny;
        vDSP_mmov(s->Bo[0], b_out, nx, (vDSP_Length)ny * nz, nx, nx + 1u);
        vDSP_mmov(s->Bo[0], b_out + nx, 1, (vDSP_Length)ny * nz, nx, nx + 1u);
        vDSP_mmov(s->Bo[1], b_out + ox, pxy, nz, pxy, pxy + nx);
        vDSP_mmov(s->Bo[1], b_out + ox + pxy, nx, nz, pxy, pxy + nx);
        memcpy(b_out + oy, s->Bo[2], N * sizeof(float));
        memcpy(b_out + oy + N, s->Bo[2], pxy * sizeof(float));
    }
}

// ---------------------------------------------------------------------------
// Release, dispatch and checks
// ---------------------------------------------------------------------------

static void mvs_gs_free(mvs_gs *s)
{
    free(s->W);
    free(s->U1);
    free(s->U2);
    for (int a = 0; a < 3; a++) {
        free(s->F[a]);
        free(s->E[a]);
        free(s->Bi[a]);
        free(s->B1[a]);
        free(s->B2[a]);
        free(s->Bo[a]);
    }
    free(s->smax);
    free(s->dt);
    memset(s, 0, sizeof *s);
}

static void mvs_release(void *ptr)
{
    mvs_state *st = (mvs_state *)ptr;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_mhd_free(st->eng);
        st->o_in0 = nil;
        st->o_in1 = nil;
        st->o_out0 = nil;
        st->o_out1 = nil;
        st->b_in0 = nil;
        st->b_in1 = nil;
        st->b_out0 = nil;
        st->b_out1 = nil;
        st->b_pa0 = nil;
        st->b_pa1 = nil;
        st->b_pb0 = nil;
        st->b_pb1 = nil;
        tp_free(&st->tape);
        plan_free(&st->plan);
        free(st->vd_arena);
        free(st->vd_pg);
        free(st->vd_tmp);
        mvs_gs_free(&st->gs);
        st->mg_launch = nil;
        st->mg_ex1 = nil;
        st->mg_ex0 = nil;
        st->mg_ed1 = nil;
        st->mg_ed0 = nil;
        st->mg_feed0 = nil;
        st->mg_feed1 = nil;
        st->mg_res0 = nil;
        st->mg_res1 = nil;
        st->mg = nil;
        free(st);
    }
}

static float *mvs_f(id<MTLBuffer> b)
{
    return b != nil ? (float *)b.contents : NULL;
}

// Source and destination buffers of step s of a base stepper chain.
static void mvs_step_bufs(mvs_state *st, uint32_t s, id<MTLBuffer> *i0,
                          id<MTLBuffer> *i1, id<MTLBuffer> *o0,
                          id<MTLBuffer> *o1)
{
    id<MTLBuffer> d0, d1, p0, p1;
    if (s + 1u == st->steps) {
        d0 = st->b_out0;
        d1 = st->b_out1;
    } else if (s % 2u == 0u) {
        d0 = st->b_pa0;
        d1 = st->b_pa1;
    } else {
        d0 = st->b_pb0;
        d1 = st->b_pb1;
    }
    if (s == 0u) {
        p0 = st->b_in0;
        p1 = st->b_in1;
    } else if ((s - 1u) % 2u == 0u) {
        p0 = st->b_pa0;
        p1 = st->b_pa1;
    } else {
        p0 = st->b_pb0;
        p1 = st->b_pb1;
    }
    *i0 = p0;
    *i1 = p1;
    *o0 = d0;
    *o1 = d1;
}

static void mvs_run_vdsp(mvs_state *st)
{
    if (st->pointwise) {
        const uint32_t n = st->n, nvi = st->nv_in, nvo = st->nv_out;
        const float *ul = mvs_f(st->b_in0), *ur = mvs_f(st->b_in1);
        float *fo = mvs_f(st->b_out0);
        const mvs_tape *t = &st->tape;
        const mvs_plan *pl = &st->plan;
        float *arena = st->vd_arena;
        const size_t per = (size_t)pl->nrows * MVS_CHUNK;
        mvs_par(n, 1u, ^(size_t lo, size_t hi, size_t w) {
          for (size_t c0 = lo; c0 < hi; c0 += MVS_CHUNK) {
              const size_t len = hi - c0 < MVS_CHUNK ? hi - c0 : MVS_CHUNK;
              mvs_vrun h;
              memset(&h, 0, sizeof h);
              h.t = t;
              h.pl = pl;
              hgeo_set(&h.g, 1u, (uint32_t)len, 1u, 1u);
              h.arena = arena + w * per;
              h.in[0] = ul + c0 * nvi;
              h.in[1] = ur + c0 * nvi;
              h.out[0] = fo + c0 * nvo;
              h.min_par = SIZE_MAX;
              vd_exec(&h);
          }
        });
        return;
    }
    mvs_vrun h;
    memset(&h, 0, sizeof h);
    h.t = &st->tape;
    h.pl = &st->plan;
    hgeo_set(&h.g, st->B, st->nx, st->ny, st->nz);
    h.arena = st->vd_arena;
    h.pg = st->vd_pg;
    h.tmp = st->vd_tmp;
    h.min_par = MVS_PAR_MIN;
    if (st->kind == MK_RECON) {
        h.in[0] = mvs_f(st->b_in0);
        h.out[0] = mvs_f(st->b_out0);
        h.out[1] = mvs_f(st->b_out1);
        vd_exec(&h);
        return;
    }
    for (uint32_t s = 0u; s < st->steps; s++) {
        id<MTLBuffer> i0, i1, o0, o1;
        mvs_step_bufs(st, s, &i0, &i1, &o0, &o1);
        h.in[0] = mvs_f(i0);
        h.in[1] = mvs_f(i1);
        h.out[0] = mvs_f(o0);
        h.out[1] = mvs_f(o1);
        vd_exec(&h);
    }
}

static void mvs_run_gcd(mvs_state *st)
{
    switch (st->kind) {
    case MK_HLLC:
    case MK_HLLD:
        gcd_riemann(mvs_f(st->b_in0), mvs_f(st->b_in1), mvs_f(st->b_out0),
                    st->n, st->mhd, st->gamma);
        break;
    case MK_RECON:
        gcd_recon(mvs_f(st->b_in0), mvs_f(st->b_out0), mvs_f(st->b_out1),
                  st->nx, st->ny, st->nz, st->nv_in);
        break;
    default:
        gcd_step(&st->gs, mvs_f(st->b_in0), mvs_f(st->b_in1),
                 mvs_f(st->b_out0), mvs_f(st->b_out1), st->steps);
        break;
    }
}

static bm_status run_ours_once(mvs_state *st)
{
    // info stays NULL inside every timed path.
    switch (st->kind) {
    case MK_HLLC:
    case MK_HLLD:
        return bm_gpu_mhd_riemann_f32(st->eng, (__bridge void *)st->o_in0,
                                      (__bridge void *)st->o_in1,
                                      (__bridge void *)st->o_out0, &st->rp,
                                      NULL);
    case MK_RECON:
        return bm_gpu_mhd_reconstruct_f32(st->eng, (__bridge void *)st->o_in0,
                                          (__bridge void *)st->o_out0,
                                          (__bridge void *)st->o_out1, &st->cp,
                                          NULL);
    case MK_MHD:
        return bm_gpu_mhd_step_f32(st->eng, (__bridge void *)st->o_in0,
                                   (__bridge void *)st->o_in1,
                                   (__bridge void *)st->o_out0,
                                   (__bridge void *)st->o_out1, &st->sp, NULL);
    default:
        return bm_gpu_mhd_euler_step_f32(st->eng, (__bridge void *)st->o_in0,
                                         (__bridge void *)st->o_out0, &st->sp,
                                         NULL);
    }
}

static bm_status run_base_cand(mvs_state *st, mvs_cand c)
{
    if (mvs_is_mpsg(c)) return mg_run(st, c);
    if (c == MC_VDSP) {
        mvs_run_vdsp(st);
    } else {
        mvs_run_gcd(st);
    }
    return BM_OK;
}

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD: return "gcd.10c";
    case MC_VDSP: return "vdsp+vforce.10c";
    case MC_MPSG_L1: return "mpsg.L1.ev";
    case MC_MPSG_L0: return "mpsg.L0.ev";
    case MC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case MC_MPSG_EX_L0: return "mpsg.exL0.ev";
    }
    return "unknown";
}

static bm_status mvs_sample(void *ptr, int side, uint32_t calls, uint64_t *ns)
{
    mvs_state *st = (mvs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        const bm_status ms = side == VS_OURS ? run_ours_once(st)
                                             : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// Relative L2 error of got against ref; NaN when got holds a non-finite.
static double mvs_rel_l2(const float *got, const float *ref, size_t n)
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

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

static void mvs_prim_to_cons(const double *w, double g, int mhd, float *u)
{
    const double r = w[0];
    double e = w[4] / (g - 1.0) +
               0.5 * r * (w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    u[0] = (float)r;
    u[1] = (float)(r * w[1]);
    u[2] = (float)(r * w[2]);
    u[3] = (float)(r * w[3]);
    if (mhd) {
        e += 0.5 * (w[5] * w[5] + w[6] * w[6] + w[7] * w[7]);
        u[5] = (float)w[5];
        u[6] = (float)w[6];
        u[7] = (float)w[7];
    }
    u[4] = (float)e;
}

// Random interface pairs covering subsonic, supersonic and every star region.
static void init_riemann(float *ul, float *ur, uint32_t n, int mhd, float g)
{
    const uint32_t nv = mhd ? 8u : 5u;
    dispatch_apply(MVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t w) {
                       const size_t lo = (size_t)n * w / MVS_THREADS;
                       const size_t hi = (size_t)n * (w + 1u) / MVS_THREADS;
                       uint64_t rng = 141u ^ (w * 0x9E3779B97F4A7C15ull);
                       for (size_t i = lo; i < hi; i++) {
                           for (int side = 0; side < 2; side++) {
                               double wv[8];
                               wv[0] = 0.3 + 1.7 * mvs_u01(&rng);
                               for (int k = 1; k < 4; k++) {
                                   wv[k] = (mhd ? 1.0 : 1.5) * (2.0 * mvs_u01(&rng) - 1.0);
                               }
                               wv[4] = 0.2 + 1.8 * mvs_u01(&rng);
                               for (int k = 5; k < 8; k++) {
                                   wv[k] = 1.2 * (2.0 * mvs_u01(&rng) - 1.0);
                               }
                               mvs_prim_to_cons(wv, g, mhd, (side == 0 ? ul : ur) + i * nv);
                           }
                       }
                   });
}

static void init_recon(float *q, uint32_t nx, uint32_t ny, uint32_t nz,
                       uint32_t nv)
{
    const size_t nc = (size_t)nx * ny * nz;
    dispatch_apply(MVS_THREADS,
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   ^(size_t w) {
                       const size_t lo = nc * w / MVS_THREADS;
                       const size_t hi = nc * (w + 1u) / MVS_THREADS;
                       uint64_t rng = 0x141ull ^ (w * 0x9E3779B97F4A7C15ull);
                       for (size_t e = lo; e < hi; e++) {
                           const double x = (double)(e % nx) / nx;
                           const double y = (double)((e / nx) % ny) / ny;
                           const double z = (double)(e / ((size_t)nx * ny)) / nz;
                           for (uint32_t v = 0u; v < nv; v++) {
                               const double ph = 0.37 * v;
                               q[e * nv + v] = (float)(
                                   1.0 + 0.3 * sin(MVS_TWO_PI * (x + ph)) * cos(MVS_TWO_PI * y) +
                                   0.2 * sin(MVS_TWO_PI * z + v) +
                                   0.05 * (2.0 * mvs_u01(&rng) - 1.0));
                           }
                       }
                   });
}

static void init_euler(float *u, uint32_t B, uint32_t nx, uint32_t ny,
                       uint32_t nz, float g)
{
    const size_t nc = (size_t)nx * ny * nz;
    for (uint32_t gi = 0u; gi < B; gi++) {
        const double ph = 0.13 * gi;
        for (size_t e = 0u; e < nc; e++) {
            const double x = ((double)(e % nx) + 0.5) / nx;
            const double y = ((double)((e / nx) % ny) + 0.5) / ny;
            const double z = ((double)(e / ((size_t)nx * ny)) + 0.5) / nz;
            double w[8];
            w[0] = 1.0 + 0.25 * sin(MVS_TWO_PI * (x + ph)) * sin(MVS_TWO_PI * y) *
                             cos(MVS_TWO_PI * z) +
                   0.1 * cos(2.0 * MVS_TWO_PI * (y + z));
            w[1] = 0.6 * sin(MVS_TWO_PI * (y + ph));
            w[2] = 0.6 * sin(MVS_TWO_PI * (z + 0.3));
            w[3] = 0.6 * sin(MVS_TWO_PI * (x + 0.7 + ph));
            w[4] = 1.0 + 0.2 * cos(MVS_TWO_PI * (x + y + z + ph));
            mvs_prim_to_cons(w, g, 0, u + ((size_t)gi * nc + e) * 5u);
        }
    }
}

static double ax_pot(double y, double z)
{
    (void)y;
    return 0.25 / MVS_TWO_PI * sin(MVS_TWO_PI * z + 0.4);
}

static double ay_pot(double x, double z)
{
    (void)z;
    return 0.25 / MVS_TWO_PI * sin(MVS_TWO_PI * x + 1.1);
}

static double az_pot(double x, double y)
{
    return 0.25 / MVS_TWO_PI * (sin(MVS_TWO_PI * y + 0.7) + cos(MVS_TWO_PI * x));
}

// Uniform field plus the discrete curl of an edge vector potential, so the
// face field is divergence free to machine precision; energy uses the cell average.
static void init_mhd(float *u, float *bf, uint32_t nx, uint32_t ny,
                     uint32_t nz, float g)
{
    const double dx = 1.0 / nx, dy = 1.0 / ny, dz = 1.0 / nz;
    const double B0[3] = {0.5, 0.3, 0.2};
    const size_t ox = (size_t)(nx + 1u) * ny * nz;
    const size_t oy = ox + (size_t)nx * (ny + 1u) * nz;
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i <= nx; i++) {
                const double x = i * dx, y = (j + 0.5) * dy, z = (k + 0.5) * dz;
                bf[((size_t)k * ny + j) * (nx + 1u) + i] = (float)(
                    B0[0] + (az_pot(x, y + 0.5 * dy) - az_pot(x, y - 0.5 * dy)) / dy -
                    (ay_pot(x, z + 0.5 * dz) - ay_pot(x, z - 0.5 * dz)) / dz);
            }
        }
    }
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j <= ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const double x = (i + 0.5) * dx, y = j * dy, z = (k + 0.5) * dz;
                bf[ox + ((size_t)k * (ny + 1u) + j) * nx + i] = (float)(
                    B0[1] + (ax_pot(y, z + 0.5 * dz) - ax_pot(y, z - 0.5 * dz)) / dz -
                    (az_pot(x + 0.5 * dx, y) - az_pot(x - 0.5 * dx, y)) / dx);
            }
        }
    }
    for (uint32_t k = 0u; k <= nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const double x = (i + 0.5) * dx, y = (j + 0.5) * dy, z = k * dz;
                bf[oy + ((size_t)k * ny + j) * nx + i] = (float)(
                    B0[2] + (ay_pot(x + 0.5 * dx, z) - ay_pot(x - 0.5 * dx, z)) / dx -
                    (ax_pot(y + 0.5 * dy, z) - ax_pot(y - 0.5 * dy, z)) / dy);
            }
        }
    }
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const double x = (i + 0.5) * dx, y = (j + 0.5) * dy, z = (k + 0.5) * dz;
                double w[8];
                w[0] = 1.0 + 0.2 * sin(MVS_TWO_PI * x) * cos(MVS_TWO_PI * (y + z));
                w[1] = 0.4 * sin(MVS_TWO_PI * y);
                w[2] = 0.4 * sin(MVS_TWO_PI * (z + 0.2));
                w[3] = 0.4 * cos(MVS_TWO_PI * x);
                w[4] = 1.0 + 0.15 * cos(MVS_TWO_PI * (x - y + z));
                const size_t fx = ((size_t)k * ny + j) * (nx + 1u) + i;
                const size_t fy = ox + ((size_t)k * (ny + 1u) + j) * nx + i;
                const size_t fz = oy + ((size_t)k * ny + j) * nx + i;
                w[5] = 0.5 * bf[fx] + 0.5 * bf[fx + 1u];
                w[6] = 0.5 * bf[fy] + 0.5 * bf[fy + nx];
                w[7] = 0.5 * bf[fz] + 0.5 * bf[fz + (size_t)nx * ny];
                float c[8];
                mvs_prim_to_cons(w, g, 1, c);
                memcpy(u + (((size_t)k * ny + j) * nx + i) * 5u, c, 5u * sizeof(float));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reference: the tape in double precision, converted to float once at the end.
// ---------------------------------------------------------------------------

static int mvs_reference(mvs_state *st, float *ref0, float *ref1)
{
    const mvs_tape *t = &st->tape;
    const mvs_plan *pl = &st->plan;
    if (st->pointwise) {
        const uint32_t n = st->n, nvi = st->nv_in, nvo = st->nv_out;
        const size_t per = (size_t)pl->nrows * MVS_CHUNK;
        const size_t stage = (size_t)MVS_CHUNK * 8u;
        double *arena = (double *)malloc((size_t)MVS_THREADS * per * sizeof(double));
        double *io = (double *)malloc((size_t)MVS_THREADS * stage * 3u * sizeof(double));
        if (arena == NULL || io == NULL) {
            free(arena);
            free(io);
            return 0;
        }
        const float *ul = mvs_f(st->b_in0), *ur = mvs_f(st->b_in1);
        mvs_par(n, 1u, ^(size_t lo, size_t hi, size_t w) {
          double *a0 = io + w * stage * 3u, *a1 = a0 + stage, *o0 = a1 + stage;
          for (size_t c0 = lo; c0 < hi; c0 += MVS_CHUNK) {
              const size_t len = hi - c0 < MVS_CHUNK ? hi - c0 : MVS_CHUNK;
              for (size_t e = 0u; e < len * nvi; e++) {
                  a0[e] = ul[c0 * nvi + e];
                  a1[e] = ur[c0 * nvi + e];
              }
              mvs_dref h;
              memset(&h, 0, sizeof h);
              h.t = t;
              h.pl = pl;
              hgeo_set(&h.g, 1u, (uint32_t)len, 1u, 1u);
              h.arena = arena + w * per;
              h.in[0] = a0;
              h.in[1] = a1;
              h.out[0] = o0;
              h.min_par = SIZE_MAX;
              dref_exec(&h);
              for (size_t e = 0u; e < len * nvo; e++) ref0[c0 * nvo + e] = (float)o0[e];
          }
        });
        free(arena);
        free(io);
        return 1;
    }
    const size_t L = (size_t)st->B * st->nz * st->ny * st->nx;
    const size_t lin0 = st->len_in[0], lin1 = st->len_in[1];
    const size_t lo0 = st->len_out[0], lo1 = st->len_out[1];
    double *arena = (double *)malloc((size_t)pl->nrows * L * sizeof(double));
    double *pg = (double *)malloc(((size_t)pl->npg + 1u) * st->B * sizeof(double));
    double *cur0 = (double *)malloc((lin0 > lo0 ? lin0 : lo0) * sizeof(double));
    double *cur1 = (double *)malloc(((lin1 > lo1 ? lin1 : lo1) + 1u) * sizeof(double));
    double *nxt0 = (double *)malloc((lo0 > lin0 ? lo0 : lin0) * sizeof(double));
    double *nxt1 = (double *)malloc(((lo1 > lin1 ? lo1 : lin1) + 1u) * sizeof(double));
    int ok = arena != NULL && pg != NULL && cur0 != NULL && cur1 != NULL &&
             nxt0 != NULL && nxt1 != NULL;
    if (ok) {
        const float *i0 = mvs_f(st->b_in0), *i1 = mvs_f(st->b_in1);
        for (size_t e = 0u; e < lin0; e++) cur0[e] = i0[e];
        for (size_t e = 0u; e < lin1; e++) cur1[e] = i1[e];
        mvs_dref h;
        memset(&h, 0, sizeof h);
        h.t = t;
        h.pl = pl;
        hgeo_set(&h.g, st->B, st->nx, st->ny, st->nz);
        h.arena = arena;
        h.pg = pg;
        h.min_par = MVS_PAR_MIN;
        const uint32_t reps = st->kind == MK_RECON ? 1u : st->steps;
        for (uint32_t s = 0u; s < reps; s++) {
            h.in[0] = cur0;
            h.in[1] = cur1;
            h.out[0] = nxt0;
            h.out[1] = nxt1;
            dref_exec(&h);
            if (st->kind != MK_RECON) {
                double *tswap = cur0;
                cur0 = nxt0;
                nxt0 = tswap;
                tswap = cur1;
                cur1 = nxt1;
                nxt1 = tswap;
            }
        }
        const double *r0 = st->kind == MK_RECON ? nxt0 : cur0;
        const double *r1 = st->kind == MK_RECON ? nxt1 : cur1;
        for (size_t e = 0u; e < lo0; e++) ref0[e] = (float)r0[e];
        if (ref1 != NULL) {
            for (size_t e = 0u; e < lo1; e++) ref1[e] = (float)r1[e];
        }
    }
    free(arena);
    free(pg);
    free(cur0);
    free(cur1);
    free(nxt0);
    free(nxt1);
    return ok;
}

// ---------------------------------------------------------------------------
// Public entry point
// ---------------------------------------------------------------------------

static void mvs_verify(const mvs_state *st, float *out0, float *out1,
                       const float *ref0, const float *ref1, int corrupt,
                       int *pass, char *chk, size_t chk_sz)
{
    if (corrupt) out0[0] = NAN;
    const double tol = st->pointwise || st->kind == MK_RECON ? 2.0e-5 : 2.0e-4;
    const double r0 = mvs_rel_l2(out0, ref0, st->len_out[0]);
    double r1 = 0.0;
    if (st->kind == MK_RECON || st->kind == MK_MHD) {
        r1 = mvs_rel_l2(out1, ref1, st->len_out[1]);
    }
    *pass = isfinite(r0) && isfinite(r1) && r0 <= tol && r1 <= tol;
    if (st->kind == MK_RECON) {
        snprintf(chk, chk_sz, "rel_l2 ql=%.2e qr=%.2e", r0, r1);
    } else if (st->kind == MK_MHD) {
        snprintf(chk, chk_sz, "rel_l2 U=%.2e B=%.2e", r0, r1);
    } else if (st->pointwise) {
        snprintf(chk, chk_sz, "rel_l2 flux=%.2e", r0);
    } else {
        snprintf(chk, chk_sz, "rel_l2 U=%.2e", r0);
    }
}

static bm_status mvs_fail(mvs_state *st, bm_status s, float *ref0,
                          float *ref1, char *message, size_t message_size,
                          const char *what)
{
    if (what != NULL) snprintf(message, message_size, "%s", what);
    free(ref0);
    free(ref1);
    mvs_release(st);
    return s;
}

static int mvs_gs_alloc(mvs_gs *s, int mhd)
{
    const size_t N = s->N;
    s->W = (float *)malloc(N * 8u * sizeof(float));
    s->U1 = (float *)malloc(N * 5u * sizeof(float));
    s->U2 = (float *)malloc(N * 5u * sizeof(float));
    s->smax = (float *)malloc((size_t)MVS_THREADS * s->B * sizeof(float));
    s->dt = (float *)malloc((size_t)s->B * sizeof(float));
    int ok = s->W && s->U1 && s->U2 && s->smax && s->dt;
    for (int a = 0; a < 3 && ok; a++) {
        s->F[a] = (float *)malloc(N * 7u * sizeof(float));
        ok = s->F[a] != NULL;
        if (ok && mhd) {
            s->E[a] = (float *)malloc(N * sizeof(float));
            s->Bi[a] = (float *)malloc(N * sizeof(float));
            s->B1[a] = (float *)malloc(N * sizeof(float));
            s->B2[a] = (float *)malloc(N * sizeof(float));
            s->Bo[a] = (float *)malloc(N * sizeof(float));
            ok = s->E[a] && s->Bi[a] && s->B1[a] && s->B2[a] && s->Bo[a];
        }
    }
    return ok;
}

bm_status vs_mhd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        memset(pair, 0, sizeof *pair);
        mvs_kind kind;
        int want_dims;
        const char *nm = request->name;
        if (strcmp(nm, "mhd.hetero.riemann_hllc.f32") == 0) {
            kind = MK_HLLC;
            want_dims = 1;
        } else if (strcmp(nm, "mhd.hetero.riemann_hlld.f32") == 0) {
            kind = MK_HLLD;
            want_dims = 1;
        } else if (strcmp(nm, "mhd.hetero.weno5_reconstruct.f32") == 0) {
            kind = MK_RECON;
            want_dims = 3;
        } else if (strcmp(nm, "gpu.mhd.euler_step.f32") == 0) {
            kind = MK_EULER;
            want_dims = 4;
        } else if (strcmp(nm, "gpu.mhd.ideal_mhd_step.f32") == 0) {
            kind = MK_MHD;
            want_dims = 4;
        } else if (strcmp(nm, "mhd.hetero.euler_ensemble.f32") == 0) {
            kind = MK_ENSEMBLE;
            want_dims = 5;
        } else {
            snprintf(message, message_size, "unknown mhd case %s", nm);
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
        uint32_t d[5] = {1u, 1u, 1u, 1u, 1u};
        for (int i = 0; i < want_dims; i++) d[i] = (uint32_t)request->dims[i];

        uint32_t n = 0u, B = 1u, nx = 1u, ny = 1u, nz = 1u, steps = 1u;
        if (kind == MK_HLLC || kind == MK_HLLD) {
            n = d[0];
            if (n > BM_MHD_MAX_N) {
                snprintf(message, message_size, "n %u exceeds %u", n,
                         BM_MHD_MAX_N);
                return BM_ERR_RANGE;
            }
        } else if (kind == MK_RECON) {
            nx = d[0];
            ny = d[1];
            nz = d[2];
        } else if (kind == MK_ENSEMBLE) {
            B = d[0];
            nx = d[1];
            ny = d[2];
            nz = d[3];
            steps = d[4];
        } else {
            nx = d[0];
            ny = d[1];
            nz = d[2];
            steps = d[3];
        }
        if (kind != MK_HLLC && kind != MK_HLLD) {
            if (nx > BM_MHD_MAX_DIM || ny > BM_MHD_MAX_DIM ||
                nz > BM_MHD_MAX_DIM || B > BM_MHD_MAX_BATCH ||
                steps > BM_MHD_MAX_STEPS ||
                (uint64_t)B * nx * ny * nz > BM_MHD_MAX_CELLS) {
                snprintf(message, message_size,
                         "grid %ux%ux%u x%u, %u steps exceeds the engine limits",
                         nx, ny, nz, B, steps);
                return BM_ERR_RANGE;
            }
        }
        const int mhd = kind == MK_HLLD || kind == MK_MHD;
        const int pointwise = kind == MK_HLLC || kind == MK_HLLD;
        const float gamma = mhd ? 5.0f / 3.0f : 1.4f;
        const float cfl = BM_MHD_DEFAULT_CFL;
        const uint64_t L = pointwise ? 0u : (uint64_t)B * nx * ny * nz;
        const uint64_t nface = mhd && !pointwise ? bm_mhd_face_count(nx, ny, nz) : 0u;

        // The tape and its plan cost no large memory; size them first.
        mvs_tape tape;
        memset(&tape, 0, sizeof tape);
        const float inv_d[3] = {(float)nx, (float)ny, (float)nz};
        if (pointwise) {
            tp_build_riemann(&tape, mhd, gamma);
        } else if (kind == MK_RECON) {
            tp_build_recon(&tape, 5);
        } else {
            tp_build_step(&tape, mhd, gamma, cfl, inv_d);
        }
        mvs_plan plan;
        if (tape.fail || !plan_build(&tape, &plan)) {
            tp_free(&tape);
            snprintf(message, message_size, "could not build the %s tape", nm);
            return BM_ERR_MEMORY;
        }

        size_t len_in[2] = {0u, 0u}, len_out[2] = {0u, 0u};
        uint32_t nv_in = 5u, nv_out = 5u;
        if (pointwise) {
            nv_in = nv_out = mhd ? 8u : 5u;
            len_in[0] = len_in[1] = len_out[0] = (size_t)n * nv_in;
        } else if (kind == MK_RECON) {
            len_in[0] = (size_t)L * 5u;
            len_out[0] = len_out[1] = (size_t)(nx + 1u) * ny * nz * 5u;
        } else {
            len_in[0] = len_out[0] = (size_t)L * 5u;
            if (mhd) len_in[1] = len_out[1] = (size_t)nface;
        }
        const uint64_t io = (uint64_t)(len_in[0] + len_in[1] + len_out[0] + len_out[1]) * 4u;
        uint64_t est = io * 2u + (uint64_t)(len_out[0] + len_out[1]) * 4u;
        if (pointwise) {
            const uint64_t chunk = n < MVS_MPSG_CHUNK ? n : MVS_MPSG_CHUNK;
            est += (uint64_t)MVS_THREADS * plan.nrows * MVS_CHUNK * 12u +
                   (uint64_t)plan.nrows * chunk * 8u;
        } else {
            est += (uint64_t)(len_out[0] + len_out[1]) * 8u +
                   (uint64_t)(len_in[0] + len_in[1] + len_out[0] + len_out[1]) * 16u +
                   (uint64_t)plan.nrows * L * 16u +
                   (uint64_t)plan.max_nv * L * 4u + L * 54u * 4u + L * 640u;
        }
        if (est > MVS_MAX_RAM_BYTES) {
            plan_free(&plan);
            tp_free(&tape);
            snprintf(message, message_size,
                     "requested size exceeds 6 GiB memory cap");
            return BM_ERR_RANGE;
        }

        bm_status ms = mvs_open_metal(message, message_size);
        if (ms != BM_OK) {
            plan_free(&plan);
            tp_free(&tape);
            return ms;
        }
        mvs_state *st = (mvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) {
            plan_free(&plan);
            tp_free(&tape);
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->mhd = mhd;
        st->pointwise = pointwise;
        st->n = n;
        st->B = B;
        st->nx = nx;
        st->ny = ny;
        st->nz = nz;
        st->steps = steps;
        st->nv_in = nv_in;
        st->nv_out = nv_out;
        st->len_in[0] = len_in[0];
        st->len_in[1] = len_in[1];
        st->len_out[0] = len_out[0];
        st->len_out[1] = len_out[1];
        st->gamma = gamma;
        st->cfl = cfl;
        st->tape = tape;
        st->plan = plan;

        const bm_mhd_mode mode =
            (kind == MK_EULER || kind == MK_MHD) ? BM_MHD_GPU : BM_MHD_HETERO;
        ms = bm_gpu_mhd_create((__bridge void *)g_mvs_dev,
                               (__bridge void *)g_mvs_q, mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) return mvs_fail(st, ms, NULL, NULL, message, message_size, NULL);

        if (pointwise) {
            st->rp = (bm_mhd_riemann_params){n, mhd ? BM_MHD_HLLD : BM_MHD_HLLC,
                                             BM_MHD_WAVE_EINFELDT, gamma, 0u, 0u};
        } else if (kind == MK_RECON) {
            st->cp = (bm_mhd_reconstruct_params){nx, ny, nz, 5u, 0u,
                                                 BM_MHD_RECON_WENO5Z,
                                                 BM_MHD_BC_PERIODIC, 0u, 0u, 0u};
        } else {
            bm_mhd_step_params sp;
            memset(&sp, 0, sizeof sp);
            sp.grid.nx = nx;
            sp.grid.ny = ny;
            sp.grid.nz = nz;
            sp.grid.n_batch = B;
            sp.grid.dx = 1.0f / (float)nx;
            sp.grid.dy = 1.0f / (float)ny;
            sp.grid.dz = 1.0f / (float)nz;
            sp.grid.bc_x = sp.grid.bc_y = sp.grid.bc_z = BM_MHD_BC_PERIODIC;
            sp.recon = BM_MHD_RECON_WENO5Z;
            sp.wave_speed = BM_MHD_WAVE_EINFELDT;
            sp.gamma = gamma;
            sp.cfl = cfl;
            sp.n_steps = steps;
            st->sp = sp;
        }

        // Ours and the base each get their own shared buffers.
        st->o_in0 = mvs_alloc_shared(len_in[0] * 4u);
        st->b_in0 = mvs_alloc_shared(len_in[0] * 4u);
        st->o_out0 = mvs_alloc_shared(len_out[0] * 4u);
        st->b_out0 = mvs_alloc_shared(len_out[0] * 4u);
        int ok = st->o_in0 && st->b_in0 && st->o_out0 && st->b_out0;
        if (ok && len_in[1] > 0u) {
            st->o_in1 = mvs_alloc_shared(len_in[1] * 4u);
            st->b_in1 = mvs_alloc_shared(len_in[1] * 4u);
            ok = st->o_in1 && st->b_in1;
        }
        if (ok && len_out[1] > 0u) {
            st->o_out1 = mvs_alloc_shared(len_out[1] * 4u);
            st->b_out1 = mvs_alloc_shared(len_out[1] * 4u);
            ok = st->o_out1 && st->b_out1;
        }
        if (ok && !pointwise && kind != MK_RECON && steps > 1u) {
            st->b_pa0 = mvs_alloc_shared(len_out[0] * 4u);
            st->b_pb0 = mvs_alloc_shared(len_out[0] * 4u);
            ok = st->b_pa0 && st->b_pb0;
            if (ok && mhd) {
                st->b_pa1 = mvs_alloc_shared(len_out[1] * 4u);
                st->b_pb1 = mvs_alloc_shared(len_out[1] * 4u);
                ok = st->b_pa1 && st->b_pb1;
            }
        }
        if (!ok) return mvs_fail(st, BM_ERR_MEMORY, NULL, NULL, message, message_size, "out of memory");

        float *bi0 = mvs_f(st->b_in0), *bi1 = mvs_f(st->b_in1);
        if (pointwise) {
            init_riemann(bi0, bi1, n, mhd, gamma);
        } else if (kind == MK_RECON) {
            init_recon(bi0, nx, ny, nz, 5u);
        } else if (mhd) {
            init_mhd(bi0, bi1, nx, ny, nz, gamma);
        } else {
            init_euler(bi0, B, nx, ny, nz, gamma);
        }
        memcpy(mvs_f(st->o_in0), bi0, len_in[0] * 4u);
        if (len_in[1] > 0u) memcpy(mvs_f(st->o_in1), bi1, len_in[1] * 4u);

        // Accelerate replay storage.
        if (pointwise) {
            st->vd_arena = (float *)malloc((size_t)MVS_THREADS * plan.nrows *
                                           MVS_CHUNK * sizeof(float));
            ok = st->vd_arena != NULL;
        } else {
            st->vd_arena = (float *)malloc((size_t)plan.nrows * L * sizeof(float));
            st->vd_pg = (float *)malloc(((size_t)plan.npg + 1u) * B * sizeof(float));
            st->vd_tmp = (float *)malloc((size_t)(plan.max_nv + 1u) * L * sizeof(float));
            ok = st->vd_arena && st->vd_pg && st->vd_tmp;
        }
        // GCD fused stepper storage.
        if (ok && !pointwise && kind != MK_RECON) {
            mvs_gs *gs = &st->gs;
            gs->B = B;
            gs->nx = nx;
            gs->ny = ny;
            gs->nz = nz;
            gs->nc = (size_t)nx * ny * nz;
            gs->N = (size_t)L;
            gs->mhd = mhd;
            gs->g = gamma;
            gs->cfl = cfl;
            for (int a = 0; a < 3; a++) gs->inv_d[a] = inv_d[a];
            ok = mvs_gs_alloc(gs, mhd);
        }
        float *ref0 = ok ? (float *)malloc(len_out[0] * sizeof(float)) : NULL;
        float *ref1 = ok && len_out[1] > 0u
                          ? (float *)malloc(len_out[1] * sizeof(float))
                          : NULL;
        if (!ok || ref0 == NULL || (len_out[1] > 0u && ref1 == NULL)) {
            return mvs_fail(st, BM_ERR_MEMORY, ref0, ref1, message, message_size, "out of memory");
        }
        if (!mvs_reference(st, ref0, ref1)) {
            return mvs_fail(st, BM_ERR_MEMORY, ref0, ref1, message, message_size, "out of memory");
        }

        // MPSGraph: one graph per launch shape, every launch view made here.
        {
            size_t gin[2], gout[2];
            uint32_t gB = B, gnx = nx, gny = ny, gnz = nz;
            size_t chunk = 0u;
            if (pointwise) {
                chunk = n < MVS_MPSG_CHUNK ? n : MVS_MPSG_CHUNK;
                gB = gny = gnz = 1u;
                gnx = (uint32_t)chunk;
                gin[0] = gin[1] = gout[0] = chunk * nv_in;
                gout[1] = 0u;
            } else {
                gin[0] = len_in[0];
                gin[1] = len_in[1];
                gout[0] = len_out[0];
                gout[1] = len_out[1];
            }
            st->has_mpsg = mg_build(st, gB, gnx, gny, gnz, gin, gout);
            if (st->has_mpsg) {
                NSMutableArray *launch = [NSMutableArray array];
                id nul = [NSNull null];
                if (pointwise) {
                    for (size_t c0 = 0u; c0 < n; c0 += chunk) {
                        const size_t s0 = c0 + chunk > n ? n - chunk : c0;
                        MPSGraphTensorData *a = mg_td(st->b_in0, s0 * nv_in, chunk * nv_in);
                        MPSGraphTensorData *b = mg_td(st->b_in1, s0 * nv_in, chunk * nv_in);
                        MPSGraphTensorData *o = mg_td(st->b_out0, s0 * nv_out, chunk * nv_out);
                        if (a == nil || b == nil || o == nil) {
                            st->has_mpsg = 0;
                            break;
                        }
                        [launch addObject:@[ a, b, o, nul ]];
                    }
                } else if (kind == MK_RECON) {
                    MPSGraphTensorData *a = mg_td(st->b_in0, 0u, len_in[0]);
                    MPSGraphTensorData *o0 = mg_td(st->b_out0, 0u, len_out[0]);
                    MPSGraphTensorData *o1 = mg_td(st->b_out1, 0u, len_out[1]);
                    if (a == nil || o0 == nil || o1 == nil) {
                        st->has_mpsg = 0;
                    } else {
                        [launch addObject:@[ a, nul, o0, o1 ]];
                    }
                } else {
                    for (uint32_t s = 0u; s < steps && st->has_mpsg; s++) {
                        id<MTLBuffer> i0, i1, o0, o1;
                        mvs_step_bufs(st, s, &i0, &i1, &o0, &o1);
                        MPSGraphTensorData *a = mg_td(i0, 0u, len_in[0]);
                        MPSGraphTensorData *c = mg_td(o0, 0u, len_out[0]);
                        id b = nul, e = nul;
                        if (mhd) {
                            b = mg_td(i1, 0u, len_in[1]);
                            e = mg_td(o1, 0u, len_out[1]);
                        }
                        if (a == nil || c == nil || b == nil || e == nil) {
                            st->has_mpsg = 0;
                            break;
                        }
                        [launch addObject:@[ a, b, c, e ]];
                    }
                }
                st->mg_launch = launch;
            }
        }

        // Ours once, every output checked.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            char what[96];
            snprintf(what, sizeof what, "ours execution failed (%d)", (int)ms);
            return mvs_fail(st, ms, ref0, ref1, message, message_size, what);
        }
        mvs_verify(st, mvs_f(st->o_out0), mvs_f(st->o_out1), ref0, ref1,
                   request->corrupt == VS_OURS, &pair->check_pass[VS_OURS],
                   pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        mvs_cand cands[6];
        int ncands = 0;
        cands[ncands++] = MC_GCD;
        cands[ncands++] = MC_VDSP;
        if (st->has_mpsg) {
            cands[ncands++] = MC_MPSG_L1;
            cands[ncands++] = MC_MPSG_L0;
            cands[ncands++] = MC_MPSG_EX_L1;
            cands[ncands++] = MC_MPSG_EX_L0;
        }
        double best_shown = INFINITY;
        int best_idx = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < ncands; ci++) {
            const mvs_cand c = cands[ci];
            // A graph compiles on its first encode: keep that out of the trial.
            if (mvs_is_mpsg(c)) (void)run_base_cand(st, c);
            memset(mvs_f(st->b_out0), 0, len_out[0] * 4u);
            if (len_out[1] > 0u) memset(mvs_f(st->b_out1), 0, len_out[1] * 4u);
            const uint64_t vt0 = bm_cpu_now_ns();
            const bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                mvs_verify(st, mvs_f(st->b_out0), mvs_f(st->b_out1), ref0, ref1,
                           request->corrupt == VS_BASE, &c_pass, c_chk,
                           sizeof c_chk);
            }
            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    const uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 || (bm_cpu_now_ns() - w0 < MVS_TRIAL_WARM_NS &&
                                          w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[MVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < MVS_TRIAL_SAMPLES; r++) {
                        const uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) {
                            ok_s = 0;
                            break;
                        }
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
                const size_t rem = sizeof pair->trials - tpos;
                const int nwr = snprintf(pair->trials + tpos, rem, "%s%s=%.4g",
                                         tpos > 0u ? " " : "", cname, med_ns);
                if (nwr > 0) {
                    tpos = (size_t)nwr < rem ? tpos + (size_t)nwr
                                             : sizeof pair->trials - 1u;
                }
            }
            const double sh = isfinite(med_ns) ? mvs_shown_4g(med_ns) : INFINITY;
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
            mvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 mvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Ideal work: one pass over inputs and outputs, and the arithmetic.
        const double cells = (double)L;
        switch (kind) {
        case MK_HLLC:
            pair->bytes = (double)n * 15.0 * 4.0;
            pair->flops = (double)n * 150.0;
            break;
        case MK_HLLD:
            pair->bytes = (double)n * 24.0 * 4.0;
            pair->flops = (double)n * 450.0;
            break;
        case MK_RECON:
            pair->bytes = (double)(len_in[0] + len_out[0] + len_out[1]) * 4.0;
            pair->flops = (double)len_out[0] * 2.0 * 45.0;
            break;
        case MK_MHD:
            pair->bytes = (double)(len_in[0] + len_in[1] + len_out[0] + len_out[1]) * 4.0;
            pair->flops = (double)steps * 3.0 * cells *
                          (3.0 * (2.0 * 7.0 * 45.0 + 420.0) + 3.0 * 40.0 + 90.0);
            break;
        default:
            pair->bytes = (double)(len_in[0] + len_out[0]) * 4.0;
            pair->flops = (double)steps * 3.0 * cells *
                          (3.0 * (2.0 * 5.0 * 45.0 + 110.0) + 60.0);
            break;
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = mvs_sample;
        pair->release = mvs_release;
        return BM_OK;
    }
}
