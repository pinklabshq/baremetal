// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <dispatch/dispatch.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/mpm.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

// Six MLS-MPM cases: the whole-machine constitutive update (snow), G2P, and
// grid update, and GPU P2G and multi-substep elastic and Drucker-Prager sand
// steps. Every case builds a seeded block of particles at 8 per cell (seed
// 134 mixed with the shape), checks both sides on 100% of the outputs
// against a pure-double reference, and races the fastest passing baseline
// among MPSGraph (L1, L0, executable L1/L0, all waited on a shared event),
// Accelerate ($NEWLAPACK sgesvd_ for the constitutive update), and a
// 10-thread GCD implementation whose timed calls never allocate.

#define MVS_THREADS 10u
#define MVS_TRIAL_SAMPLES 3
#define MVS_TRIAL_WARM_NS 15000000ull
#define MVS_SPIN_TIMEOUT_NS 60000000000ull
#define MVS_MAX_CANDS 8
#define MVS_MAX_RAM (6ull << 30)
#define MVS_OVERHEAD (256ull << 20)
#define MVS_SEED 134ull
#define MVS_MAX_IN 5
#define MVS_MAX_OUT 5
#define MVS_STAGES 4
#define MVS_PAD 3u
#define MVS_SLAB 4u
#define MVS_SWEEPS 4
#define MVS_LWORK 64
#define MVS_DENSITY 1000.0

typedef enum mvs_kind {
    MK_CONS = 0,
    MK_P2G = 1,
    MK_G2P = 2,
    MK_GRID = 3,
    MK_STEPE = 4,
    MK_STEPP = 5,
} mvs_kind;

typedef enum mvs_cand {
    MC_GCD = 0,
    MC_LAPACK = 1,
    MC_MPSG_L1 = 2,
    MC_MPSG_L0 = 3,
    MC_MPSG_EX_L1 = 4,
    MC_MPSG_EX_L0 = 5,
} mvs_cand;

// MPSGraph stages, in the order a step encodes them.
enum { ST_CONS = 0, ST_P2G = 1, ST_GRID = 2, ST_G2P = 3 };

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

static inline int is_mpsg(mvs_cand c)
{
    return c >= MC_MPSG_L1 && c <= MC_MPSG_EX_L0;
}

static inline int is_step(mvs_kind k) { return k == MK_STEPE || k == MK_STEPP; }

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

static inline double rng_sym(uint64_t *s) { return 2.0 * rng_u01(s) - 1.0; }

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
    return [g_mvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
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

// Strict check over every element: finite, rel_l2 within tol_rel, and every
// |error| within tol_abs * max(1, max |ref|).
static void check_f32(const float *got, const double *ref, size_t n,
                      double tol_rel, double tol_abs, int *pass, double *rel,
                      double *mx)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel = INFINITY;
            *mx = INFINITY;
            return;
        }
        const double d = fabs(g - r);
        e2 += d * d;
        r2 += r * r;
        if (d > ma) ma = d;
        if (fabs(r) > mr) mr = fabs(r);
    }
    *rel = sqrt(e2) / (sqrt(r2) + 1e-30);
    *mx = ma;
    *pass = (*rel <= tol_rel) && (ma <= tol_abs * (mr > 1.0 ? mr : 1.0));
}

#define MVS_PAR(...)                                                           \
    dispatch_apply(MVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),   \
                   ^(size_t tid_) __VA_ARGS__)

static inline uint64_t part_lo(uint64_t n, size_t t)
{
    return n * (uint64_t)t / MVS_THREADS;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

typedef struct mvs_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
} mvs_bundle;

typedef struct mvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in, *l1_out, *l0_in, *l0_out;
} mvs_args;

typedef struct mvs_stage {
    mvs_bundle bun;
    mvs_args args[2];
    int used;
} mvs_stage;

// Particles counted per thread by base z-plane, then listed by plane: the
// slabs of MVS_SLAB base planes touch MVS_SLAB + 2 grid planes, so slabs of
// one parity never share a node.
typedef struct mvs_bins {
    uint32_t nzb;
    uint32_t *cnt; // [MVS_THREADS][nzb]
    uint32_t *off; // [nzb + 1]
    uint32_t *idx; // [N]
} mvs_bins;

typedef struct mvs_state {
    mvs_kind kind;
    mvs_cand base_cand;
    uint32_t N, G, S;
    size_t nodes;
    bm_mpm_grid grid;
    bm_mpm_constitutive_params pc;
    bm_mpm_p2g_params pp;
    bm_mpm_grid_params pg;
    bm_mpm_g2p_params pt;
    bm_mpm_step_params ps;
    bm_gpu_mpm *eng;
    uint32_t n_in, n_out;
    size_t in_len[MVS_MAX_IN];
    size_t out_len[MVS_MAX_OUT];
    // Ours: shared buffers; a step updates o_in in place and o_grid is its
    // grid scratch.
    id<MTLBuffer> o_in[MVS_MAX_IN];
    id<MTLBuffer> o_out[MVS_MAX_OUT];
    id<MTLBuffer> o_grid;
    // The CPU baselines' own copies, and for a step the initial state and
    // the copy a check reads.
    float *b_in[MVS_MAX_IN];
    float *b_out[MVS_MAX_OUT];
    float *init[MVS_MAX_IN];
    float *chk[MVS_MAX_OUT];
    float *b_grid, *b_tau, *lp_work;
    mvs_bins bins;
    _Atomic uint32_t slab_next;
    // MPSGraph: a step reads state m_in and writes m_alt in even substeps,
    // and the other way in odd ones; par is the set holding the state.
    int has_mpsg;
    uint32_t par;
    id<MTLBuffer> m_in[MVS_MAX_IN];
    id<MTLBuffer> m_alt[MVS_MAX_IN];
    id<MTLBuffer> m_out[MVS_MAX_OUT];
    id<MTLBuffer> m_tau, m_ft, m_grid, m_grid2;
    mvs_stage stg[MVS_STAGES];
} mvs_state;

// ---------------------------------------------------------------------------
// 3x3 helpers, the SVD, and the models: pure double for the references, and
// float for the GCD and LAPACK baselines.
// ---------------------------------------------------------------------------

static void d_mul(const double *a, const double *b, double *o)
{
    double t[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            t[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] +
                           a[r * 3 + 2] * b[6 + c];
        }
    }
    memcpy(o, t, sizeof t);
}

static void d_mul_bt(const double *a, const double *b, double *o)
{
    double t[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            t[r * 3 + c] = a[r * 3] * b[c * 3] + a[r * 3 + 1] * b[c * 3 + 1] +
                           a[r * 3 + 2] * b[c * 3 + 2];
        }
    }
    memcpy(o, t, sizeof t);
}

static double d_det(const double *f)
{
    return f[0] * (f[4] * f[8] - f[5] * f[7]) -
           f[1] * (f[3] * f[8] - f[5] * f[6]) +
           f[2] * (f[3] * f[7] - f[4] * f[6]);
}

static void d_rot(uint64_t *s, double *r)
{
    double q[4], l = 0.0;
    for (int i = 0; i < 4; i++) {
        q[i] = rng_sym(s);
        l += q[i] * q[i];
    }
    l = sqrt(l > 1e-12 ? l : 1.0);
    const double w = q[0] / l, x = q[1] / l, y = q[2] / l, z = q[3] / l;
    const double m[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - w * z),
                         2 * (x * z + w * y),     2 * (x * y + w * z),
                         1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                         2 * (x * z - w * y),     2 * (y * z + w * x),
                         1 - 2 * (x * x + y * y)};
    memcpy(r, m, sizeof m);
}

#define JAC_ROT(T, SQRT, FABS)                                                 \
    const T apq = *spq;                                                        \
    if (apq == (T)0) return;                                                   \
    const T th = (*sqq - *spp) / ((T)2 * apq);                                 \
    T t = (T)1 / (FABS(th) + SQRT(th * th + (T)1));                            \
    if (th < (T)0) t = -t;                                                     \
    const T c = (T)1 / SQRT(t * t + (T)1), s = t * c;                          \
    *spp -= t * apq;                                                           \
    *sqq += t * apq;                                                           \
    *spq = (T)0;                                                               \
    const T pr = *spr, qr = *sqr;                                              \
    *spr = c * pr - s * qr;                                                    \
    *sqr = s * pr + c * qr;                                                    \
    T *pa[3] = {a0, a1, a2}, *pb[3] = {b0, b1, b2};                            \
    for (int r = 0; r < 3; r++) {                                              \
        const T x = *pa[r], y = *pb[r];                                        \
        *pa[r] = c * x - s * y;                                                \
        *pb[r] = s * x + c * y;                                                \
    }

static void d_jac(double *spp, double *sqq, double *spq, double *spr,
                  double *sqr, double *a0, double *b0, double *a1, double *b1,
                  double *a2, double *b2)
{
    JAC_ROT(double, sqrt, fabs)
}

static void f_jac(float *spp, float *sqq, float *spq, float *spr, float *sqr,
                  float *a0, float *b0, float *a1, float *b1, float *a2,
                  float *b2)
{
    JAC_ROT(float, sqrtf, fabsf)
}

// Sorts the columns of B = A V by norm with sign-keeping swaps, then reduces
// B to upper triangular by Givens rotations accumulated into U.
#define SORT_QR(T, SQRT)                                                       \
    T nrm[3];                                                                  \
    for (int c = 0; c < 3; c++) {                                              \
        nrm[c] = b[c] * b[c] + b[3 + c] * b[3 + c] + b[6 + c] * b[6 + c];      \
    }                                                                          \
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};                   \
    for (int k = 0; k < 3; k++) {                                              \
        const int i = pairs[k][0], j = pairs[k][1];                            \
        if (!(nrm[i] < nrm[j])) continue;                                      \
        for (int r = 0; r < 3; r++) {                                          \
            const T bi = b[r * 3 + i], vi = v[r * 3 + i];                      \
            b[r * 3 + i] = b[r * 3 + j];                                       \
            b[r * 3 + j] = -bi;                                                \
            v[r * 3 + i] = v[r * 3 + j];                                       \
            v[r * 3 + j] = -vi;                                                \
        }                                                                      \
        const T tn = nrm[i];                                                   \
        nrm[i] = nrm[j];                                                       \
        nrm[j] = tn;                                                           \
    }                                                                          \
    for (int k = 0; k < 9; k++) u[k] = (k % 4 == 0) ? (T)1 : (T)0;             \
    for (int k = 0; k < 3; k++) {                                              \
        const int i = pairs[k][0], j = pairs[k][1];                            \
        const T a = b[i * 3 + i], bb = b[j * 3 + i];                           \
        const T rr = SQRT(a * a + bb * bb);                                    \
        const T c = rr > (T)0 ? a / rr : (T)1, s = rr > (T)0 ? bb / rr : (T)0; \
        for (int q = 0; q < 3; q++) {                                          \
            const T x = b[i * 3 + q], y = b[j * 3 + q];                        \
            b[i * 3 + q] = c * x + s * y;                                      \
            b[j * 3 + q] = c * y - s * x;                                      \
            const T p = u[q * 3 + i], w = u[q * 3 + j];                        \
            u[q * 3 + i] = c * p + s * w;                                      \
            u[q * 3 + j] = c * w - s * p;                                      \
        }                                                                      \
    }                                                                          \
    sig[0] = b[0];                                                             \
    sig[1] = b[4];                                                             \
    sig[2] = b[8];

// Converged cyclic Jacobi on A^T A, then the sort and QR above: U and V are
// rotations and the last singular value carries the sign of det A.
static void ref_svd3(const double *a, double *u, double *sig, double *v)
{
    double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    for (int k = 0; k < 3; k++) {
        const double x = a[k * 3], y = a[k * 3 + 1], z = a[k * 3 + 2];
        s00 += x * x;
        s01 += x * y;
        s02 += x * z;
        s11 += y * y;
        s12 += y * z;
        s22 += z * z;
    }
    double vv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sw = 0; sw < 16; sw++) {
        const double off = s01 * s01 + s02 * s02 + s12 * s12;
        const double on = s00 * s00 + s11 * s11 + s22 * s22;
        if (off <= 1e-34 * on) break;
        d_jac(&s00, &s11, &s01, &s02, &s12, &vv[0], &vv[1], &vv[3], &vv[4],
              &vv[6], &vv[7]);
        d_jac(&s00, &s22, &s02, &s01, &s12, &vv[0], &vv[2], &vv[3], &vv[5],
              &vv[6], &vv[8]);
        d_jac(&s11, &s22, &s12, &s01, &s02, &vv[1], &vv[2], &vv[4], &vv[5],
              &vv[7], &vv[8]);
    }
    memcpy(v, vv, sizeof vv);
    double b[9];
    d_mul(a, v, b);
    SORT_QR(double, sqrt)
}

// The float SVD the baselines use: MVS_SWEEPS cyclic Jacobi sweeps.
static void f_svd3(const float *a, float *u, float *sig, float *v)
{
    float s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    for (int k = 0; k < 3; k++) {
        const float x = a[k * 3], y = a[k * 3 + 1], z = a[k * 3 + 2];
        s00 += x * x;
        s01 += x * y;
        s02 += x * z;
        s11 += y * y;
        s12 += y * z;
        s22 += z * z;
    }
    float vv[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int sw = 0; sw < MVS_SWEEPS; sw++) {
        f_jac(&s00, &s11, &s01, &s02, &s12, &vv[0], &vv[1], &vv[3], &vv[4],
              &vv[6], &vv[7]);
        f_jac(&s00, &s22, &s02, &s01, &s12, &vv[0], &vv[2], &vv[3], &vv[5],
              &vv[6], &vv[8]);
        f_jac(&s11, &s22, &s12, &s01, &s02, &vv[1], &vv[2], &vv[4], &vv[5],
              &vv[7], &vv[8]);
    }
    memcpy(v, vv, sizeof vv);
    float b[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            b[r * 3 + c] = a[r * 3] * v[c] + a[r * 3 + 1] * v[3 + c] +
                           a[r * 3 + 2] * v[6 + c];
        }
    }
    SORT_QR(float, sqrtf)
}

// Material constants of one model, in the precision T.
#define MAT_FIELDS(T)                                                          \
    int model;                                                                 \
    T mu, la, lo, hi, hard, cdp

typedef struct dmat {
    MAT_FIELDS(double);
} dmat;

typedef struct fmat {
    MAT_FIELDS(float);
} fmat;

static double sand_cdp(const bm_mpm_material *m)
{
    const double sp = sin((double)m->friction_deg * M_PI / 180.0);
    const double alpha = sqrt(2.0 / 3.0) * 2.0 * sp / (3.0 - sp);
    return (3.0 * (double)m->lambda + 2.0 * (double)m->mu) /
           (2.0 * (double)m->mu) * alpha;
}

static void dmat_init(dmat *d, const bm_mpm_material *m)
{
    d->model = (int)m->model;
    d->mu = m->mu;
    d->la = m->lambda;
    d->lo = 1.0 - (double)m->theta_c;
    d->hi = 1.0 + (double)m->theta_s;
    d->hard = m->hardening;
    d->cdp = m->model == BM_MPM_SAND ? sand_cdp(m) : 0.0;
}

static void fmat_init(fmat *d, const bm_mpm_material *m)
{
    d->model = (int)m->model;
    d->mu = m->mu;
    d->la = m->lambda;
    d->lo = 1.0f - m->theta_c;
    d->hi = 1.0f + m->theta_s;
    d->hard = m->hardening;
    d->cdp = m->model == BM_MPM_SAND ? (float)sand_cdp(m) : 0.0f;
}

// tau = U diag(d) U^T, and F' = U diag(x) V^T when fo is given.
#define UDU(T)                                                                 \
    for (int r = 0; r < 3; r++) {                                              \
        for (int c = 0; c < 3; c++) {                                          \
            tau[r * 3 + c] = u[r * 3] * d[0] * u[c * 3] +                      \
                             u[r * 3 + 1] * d[1] * u[c * 3 + 1] +              \
                             u[r * 3 + 2] * d[2] * u[c * 3 + 2];               \
            if (setf) {                                                        \
                fo[r * 3 + c] = u[r * 3] * xs[0] * v[c * 3] +                  \
                                u[r * 3 + 1] * xs[1] * v[c * 3 + 1] +          \
                                u[r * 3 + 2] * xs[2] * v[c * 3 + 2];           \
            }                                                                  \
        }                                                                      \
    }

// The return mapping and stress of one particle from F = U diag(s) V^T:
// FIXED_COROTATED leaves F and the plastic state alone (setf = 0).
#define MODEL_USV(T, LOG, EXP, SQRT)                                           \
    T d[3], xs[3] = {s[0], s[1], s[2]};                                        \
    int setf = 0;                                                              \
    *plo = pl;                                                                 \
    if (m->model == BM_MPM_FIXED_COROTATED) {                                  \
        const T j = s[0] * s[1] * s[2];                                        \
        for (int k = 0; k < 3; k++) {                                          \
            d[k] = (T)2 * m->mu * (s[k] * s[k] - s[k]) +                       \
                   m->la * (j - (T)1) * j;                                     \
        }                                                                      \
    } else if (m->model == BM_MPM_SNOW) {                                      \
        for (int k = 0; k < 3; k++) {                                          \
            xs[k] = s[k] < m->lo ? m->lo : (s[k] > m->hi ? m->hi : s[k]);      \
        }                                                                      \
        const T jo = s[0] * s[1] * s[2], jn = xs[0] * xs[1] * xs[2];           \
        const T jp = pl * jo / jn;                                             \
        T e = ((T)1 - jp) * m->hard;                                           \
        if (e < -(T)BM_MPM_HARDEN_CAP) e = -(T)BM_MPM_HARDEN_CAP;              \
        if (e > (T)BM_MPM_HARDEN_CAP) e = (T)BM_MPM_HARDEN_CAP;                \
        const T h = EXP(e);                                                    \
        for (int k = 0; k < 3; k++) {                                          \
            d[k] = (T)2 * m->mu * h * (xs[k] * xs[k] - xs[k]) +                \
                   m->la * h * (jn - (T)1) * jn;                               \
        }                                                                      \
        *plo = jp;                                                             \
        setf = 1;                                                              \
    } else {                                                                   \
        T e[3], hh[3], en[3];                                                  \
        for (int k = 0; k < 3; k++) {                                          \
            const T sv = s[k] > (T)BM_MPM_SAND_MIN_SV ? s[k]                   \
                                                      : (T)BM_MPM_SAND_MIN_SV; \
            e[k] = LOG(sv);                                                    \
        }                                                                      \
        const T tr = e[0] + e[1] + e[2];                                       \
        for (int k = 0; k < 3; k++) hh[k] = e[k] - tr / (T)3;                  \
        const T hn = SQRT(hh[0] * hh[0] + hh[1] * hh[1] + hh[2] * hh[2]);      \
        const T dg = hn + m->cdp * tr;                                         \
        T dq = (T)0;                                                           \
        if (tr >= (T)0) {                                                      \
            for (int k = 0; k < 3; k++) en[k] = (T)0;                          \
            dq = SQRT(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);                \
        } else if (dg > (T)0) {                                                \
            for (int k = 0; k < 3; k++) en[k] = e[k] - dg / hn * hh[k];        \
            dq = dg;                                                           \
        } else {                                                               \
            for (int k = 0; k < 3; k++) en[k] = e[k];                          \
        }                                                                      \
        const T trn = en[0] + en[1] + en[2];                                   \
        for (int k = 0; k < 3; k++) {                                          \
            xs[k] = EXP(en[k]);                                                \
            d[k] = (T)2 * m->mu * en[k] + m->la * trn;                         \
        }                                                                      \
        *plo = pl + dq;                                                        \
        setf = 1;                                                              \
    }                                                                          \
    UDU(T)                                                                     \
    return setf;

static int ref_model_usv(const dmat *m, const double *u, const double *s,
                         const double *v, double pl, double *fo, double *plo,
                         double *tau)
{
    MODEL_USV(double, log, exp, sqrt)
}

static int f_model_usv(const fmat *m, const float *u, const float *s,
                       const float *v, float pl, float *fo, float *plo,
                       float *tau)
{
    MODEL_USV(float, logf, expf, sqrtf)
}

// One particle in double: F_out (F itself for FIXED_COROTATED), plastic_out,
// and tau.
static void ref_model(const dmat *m, const double *f, double pl, double *fo,
                      double *plo, double *tau)
{
    double u[9], s[3], v[9];
    ref_svd3(f, u, s, v);
    if (!ref_model_usv(m, u, s, v, pl, fo, plo, tau) && fo != f) {
        memcpy(fo, f, 9 * sizeof(double));
    }
}

// ---------------------------------------------------------------------------
// Grid geometry: base node, weights, and offsets of the quadratic B-spline.
// ---------------------------------------------------------------------------

static inline uint32_t clamp_base_d(double t, uint32_t nmax)
{
    if (!(t >= 0.0)) return 0u;
    if (t > (double)nmax) return nmax;
    return (uint32_t)t;
}

static inline void d_wts(double x, double inv, double dx, uint32_t nmax,
                         uint32_t *b, double *w, double *d)
{
    *b = clamp_base_d(floor(x * inv - 0.5), nmax);
    const double fx = x * inv - (double)*b;
    w[0] = 0.5 * (1.5 - fx) * (1.5 - fx);
    w[1] = 0.75 - (fx - 1.0) * (fx - 1.0);
    w[2] = 0.5 * (fx - 0.5) * (fx - 0.5);
    for (int k = 0; k < 3; k++) d[k] = ((double)k - fx) * dx;
}

static inline uint32_t clamp_base_f(float t, uint32_t nmax)
{
    if (!(t >= 0.0f)) return 0u;
    if (t > (float)nmax) return nmax;
    return (uint32_t)t;
}

static inline void f_wts(float x, float inv, float dx, uint32_t nmax,
                         uint32_t *b, float *w, float *d)
{
    *b = clamp_base_f(floorf(fmaf(x, inv, -0.5f)), nmax);
    const float fx = fmaf(x, inv, -(float)*b);
    const float a = 1.5f - fx, c = fx - 1.0f, e = fx - 0.5f;
    w[0] = 0.5f * a * a;
    w[1] = 0.75f - c * c;
    w[2] = 0.5f * e * e;
    d[0] = -fx * dx;
    d[1] = (1.0f - fx) * dx;
    d[2] = (2.0f - fx) * dx;
}

// ---------------------------------------------------------------------------
// Bins and two-color slabs (shared by the reference and the GCD baseline).
// ---------------------------------------------------------------------------

static void bins_finish(mvs_bins *b)
{
    uint32_t run = 0u;
    for (uint32_t z = 0u; z < b->nzb; z++) {
        b->off[z] = run;
        for (uint32_t t = 0u; t < MVS_THREADS; t++) {
            uint32_t *c = b->cnt + (size_t)t * b->nzb + z;
            const uint32_t v = *c;
            *c = run;
            run += v;
        }
    }
    b->off[b->nzb] = run;
}

static void bins_build_f(mvs_state *st, const float *x)
{
    mvs_bins *b = &st->bins;
    const uint32_t N = st->N, nmax = b->nzb - 1u;
    const float inv = 1.0f / st->grid.dx;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        uint32_t *c = b->cnt + tid_ * b->nzb;
        memset(c, 0, b->nzb * sizeof(uint32_t));
        for (uint32_t p = p0; p < p1; p++) {
            c[clamp_base_f(floorf(fmaf(x[(size_t)p * 3u + 2u], inv, -0.5f)),
                           nmax)]++;
        }
    });
    bins_finish(b);
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        uint32_t *c = b->cnt + tid_ * b->nzb;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t z = clamp_base_f(
                floorf(fmaf(x[(size_t)p * 3u + 2u], inv, -0.5f)), nmax);
            b->idx[c[z]++] = p;
        }
    });
}

static void bins_build_d(mvs_state *st, const double *x)
{
    mvs_bins *b = &st->bins;
    const uint32_t N = st->N, nmax = b->nzb - 1u;
    const double inv = 1.0 / (double)st->grid.dx;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        uint32_t *c = b->cnt + tid_ * b->nzb;
        memset(c, 0, b->nzb * sizeof(uint32_t));
        for (uint32_t p = p0; p < p1; p++) {
            c[clamp_base_d(floor(x[(size_t)p * 3u + 2u] * inv - 0.5), nmax)]++;
        }
    });
    bins_finish(b);
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        uint32_t *c = b->cnt + tid_ * b->nzb;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t z = clamp_base_d(
                floor(x[(size_t)p * 3u + 2u] * inv - 0.5), nmax);
            b->idx[c[z]++] = p;
        }
    });
}

// Runs body over every slab's particle range: even slabs, then odd ones,
// MVS_THREADS workers taking slabs in turn.
static void slab_run(mvs_state *st, void (^body)(uint32_t beg, uint32_t end))
{
    const mvs_bins *b = &st->bins;
    const uint32_t ns = (b->nzb + MVS_SLAB - 1u) / MVS_SLAB;
    for (uint32_t col = 0u; col < 2u; col++) {
        const uint32_t cnt = ns > col ? (ns - col + 1u) / 2u : 0u;
        atomic_store(&st->slab_next, 0u);
        MVS_PAR({
            (void)tid_;
            for (;;) {
                const uint32_t i = atomic_fetch_add(&st->slab_next, 1u);
                if (i >= cnt) break;
                const uint32_t z0 = (2u * i + col) * MVS_SLAB;
                const uint32_t z1 =
                    z0 + MVS_SLAB < b->nzb ? z0 + MVS_SLAB : b->nzb;
                body(b->off[z0], b->off[z1]);
            }
        });
    }
}

static void zero_planes(float *grid, size_t nodes)
{
    MVS_PAR({
        const size_t a = (size_t)part_lo(nodes, tid_) * 4u;
        const size_t e = (size_t)part_lo(nodes, tid_ + 1u) * 4u;
        memset(grid + a, 0, (e - a) * sizeof(float));
    });
}

// ---------------------------------------------------------------------------
// Pure-double references, split over MVS_THREADS workers.
// ---------------------------------------------------------------------------

static void ref_cons_d(const dmat *m, uint32_t N, const double *f,
                       const double *pl, double *fo, double *plo, double *tau)
{
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        for (uint32_t p = p0; p < p1; p++) {
            double o[9], po = 0.0;
            const double pv = pl != NULL ? pl[p] : 1.0;
            ref_model(m, f + (size_t)p * 9u, pv, o, &po, tau + (size_t)p * 9u);
            if (fo != NULL) memcpy(fo + (size_t)p * 9u, o, sizeof o);
            if (plo != NULL) plo[p] = po;
        }
    });
}

static void ref_p2g_d(mvs_state *st, const double *x, const double *v,
                      const double *c, const double *tau, double mass,
                      double coef, double *grid)
{
    const bm_mpm_grid *g = &st->grid;
    const double dx = g->dx, inv = 1.0 / dx;
    const uint32_t nx = g->nx, ny = g->ny;
    const uint32_t nmax_a[3] = {nx - 3u, ny - 3u, g->nz - 3u};
    const uint32_t *nmax = nmax_a;
    bins_build_d(st, x);
    MVS_PAR({
        const size_t a = (size_t)part_lo(st->nodes, tid_) * 4u;
        const size_t e = (size_t)part_lo(st->nodes, tid_ + 1u) * 4u;
        memset(grid + a, 0, (e - a) * sizeof(double));
    });
    const uint32_t *idx = st->bins.idx;
    slab_run(st, ^(uint32_t beg, uint32_t end) {
        for (uint32_t q = beg; q < end; q++) {
            const size_t p = idx[q];
            uint32_t b[3];
            double w[3][3], d[3][3], A[9];
            for (int ax = 0; ax < 3; ax++) {
                d_wts(x[p * 3u + ax], inv, dx, nmax[ax], &b[ax], w[ax], d[ax]);
            }
            for (int k = 0; k < 9; k++) {
                A[k] = mass * c[p * 9u + k] +
                       (tau != NULL ? coef * tau[p * 9u + k] : 0.0);
            }
            for (int k = 0; k < 3; k++) {
                for (int j = 0; j < 3; j++) {
                    for (int i = 0; i < 3; i++) {
                        const double ww = w[0][i] * w[1][j] * w[2][k];
                        double *nd = grid + (((size_t)(b[2] + k) * ny +
                                              (b[1] + j)) * nx + (b[0] + i)) *
                                                4u;
                        for (int r = 0; r < 3; r++) {
                            nd[r] += ww * (mass * v[p * 3u + r] +
                                           A[r * 3] * d[0][i] +
                                           A[r * 3 + 1] * d[1][j] +
                                           A[r * 3 + 2] * d[2][k]);
                        }
                        nd[3] += ww * mass;
                    }
                }
            }
        }
    });
}

static void d_bc(double *v, const double *n, int bc, double mu)
{
    if (bc == BM_MPM_BC_STICKY) {
        v[0] = v[1] = v[2] = 0.0;
        return;
    }
    const double vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    if (!(vn < 0.0)) return;
    double t[3];
    for (int a = 0; a < 3; a++) t[a] = v[a] - vn * n[a];
    if (bc == BM_MPM_BC_SLIP) {
        memcpy(v, t, sizeof t);
        return;
    }
    const double lt = sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (lt + mu * vn <= 0.0) {
        v[0] = v[1] = v[2] = 0.0;
        return;
    }
    for (int a = 0; a < 3; a++) v[a] = t[a] * (1.0 + mu * vn / lt);
}

static int d_inside(const bm_mpm_collider *c, const double *xg, double *n)
{
    double d[3];
    for (int a = 0; a < 3; a++) d[a] = xg[a] - (double)c->center[a];
    if (c->kind == BM_MPM_COLLIDER_SPHERE) {
        const double l = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(l < (double)c->radius) || !(l > 0.0)) return 0;
        for (int a = 0; a < 3; a++) n[a] = d[a] / l;
        return 1;
    }
    if (c->kind == BM_MPM_COLLIDER_BOX) {
        double q[3];
        for (int a = 0; a < 3; a++) {
            q[a] = fabs(d[a]) - (double)c->half[a];
            if (!(q[a] < 0.0)) return 0;
        }
        int ax = 0;
        if (q[1] > q[ax]) ax = 1;
        if (q[2] > q[ax]) ax = 2;
        n[0] = n[1] = n[2] = 0.0;
        n[ax] = d[ax] < 0.0 ? -1.0 : 1.0;
        return 1;
    }
    const double l = sqrt((double)c->normal[0] * c->normal[0] +
                          (double)c->normal[1] * c->normal[1] +
                          (double)c->normal[2] * c->normal[2]);
    for (int a = 0; a < 3; a++) n[a] = (double)c->normal[a] / l;
    return d[0] * n[0] + d[1] * n[1] + d[2] * n[2] < 0.0;
}

// gout may equal gin.
static void ref_grid_d(const mvs_state *st, const bm_mpm_grid_params *p,
                       const double *gin, double *gout)
{
    const bm_mpm_grid *g = &p->grid;
    const double damp = exp(-(double)p->damping * (double)p->dt);
    const uint32_t nn_a[3] = {g->nx, g->ny, g->nz}, *nn = nn_a;
    const size_t nodes = st->nodes;
    MVS_PAR({
        const size_t a0 = (size_t)part_lo(nodes, tid_);
        const size_t a1 = (size_t)part_lo(nodes, tid_ + 1u);
        for (size_t node = a0; node < a1; node++) {
            const size_t o = node * 4u;
            const double m = gin[o + 3];
            if (!(m > 0.0)) {
                for (int a = 0; a < 4; a++) gout[o + a] = 0.0;
                continue;
            }
            const uint32_t idx[3] = {(uint32_t)(node % g->nx),
                                     (uint32_t)(node / g->nx % g->ny),
                                     (uint32_t)(node / g->nx / g->ny)};
            double v[3];
            for (int a = 0; a < 3; a++) {
                v[a] = (gin[o + a] / m + (double)p->dt * p->gravity[a]) * damp;
            }
            for (int a = 0; a < 3; a++) {
                double n[3] = {0.0, 0.0, 0.0};
                if (idx[a] < p->pad) {
                    n[a] = 1.0;
                    d_bc(v, n, (int)p->wall, p->wall_friction);
                }
                if (idx[a] >= nn[a] - p->pad) {
                    n[a] = -1.0;
                    d_bc(v, n, (int)p->wall, p->wall_friction);
                }
            }
            const double xg[3] = {idx[0] * (double)g->dx, idx[1] * (double)g->dx,
                                  idx[2] * (double)g->dx};
            for (uint32_t ci = 0u; ci < p->n_colliders; ci++) {
                const bm_mpm_collider *c = &p->colliders[ci];
                double n[3], rel[3];
                if (!d_inside(c, xg, n)) continue;
                for (int a = 0; a < 3; a++) rel[a] = v[a] - c->velocity[a];
                d_bc(rel, n, (int)c->boundary, c->friction);
                for (int a = 0; a < 3; a++) v[a] = rel[a] + c->velocity[a];
            }
            for (int a = 0; a < 3; a++) gout[o + a] = v[a];
            gout[o + 3] = m;
        }
    });
}

// x_out, f_out may equal x, f.
static void ref_g2p_d(const mvs_state *st, const double *grid,
                      const double *x, const double *f, double *xo,
                      double *vo, double *co, double *fo, double dt,
                      uint32_t pad)
{
    const bm_mpm_grid *g = &st->grid;
    const double dx = g->dx, inv = 1.0 / dx, c4 = 4.0 * inv * inv;
    const uint32_t nx = g->nx, ny = g->ny;
    const uint32_t nn_a[3] = {g->nx, g->ny, g->nz}, *nn = nn_a;
    const uint32_t N = st->N;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        for (size_t p = p0; p < p1; p++) {
            uint32_t b[3];
            double w[3][3], d[3][3], v[3] = {0, 0, 0}, B[9] = {0}, F[9];
            for (int ax = 0; ax < 3; ax++) {
                d_wts(x[p * 3u + ax], inv, dx, nn[ax] - 3u, &b[ax], w[ax],
                      d[ax]);
            }
            for (int k = 0; k < 3; k++) {
                for (int j = 0; j < 3; j++) {
                    for (int i = 0; i < 3; i++) {
                        const double ww = w[0][i] * w[1][j] * w[2][k];
                        const double dp[3] = {d[0][i], d[1][j], d[2][k]};
                        const double *nd =
                            grid + (((size_t)(b[2] + k) * ny + (b[1] + j)) *
                                        nx + (b[0] + i)) * 4u;
                        for (int r = 0; r < 3; r++) {
                            v[r] += ww * nd[r];
                            for (int c = 0; c < 3; c++) {
                                B[r * 3 + c] += ww * nd[r] * dp[c];
                            }
                        }
                    }
                }
            }
            for (int k = 0; k < 9; k++) B[k] *= c4;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    double a = f[p * 9u + r * 3 + c];
                    for (int k = 0; k < 3; k++) {
                        a += dt * B[r * 3 + k] * f[p * 9u + k * 3 + c];
                    }
                    F[r * 3 + c] = a;
                }
            }
            for (int a = 0; a < 3; a++) {
                const double lo = (double)pad * dx;
                const double hi = (double)(nn[a] - 1u - pad) * dx;
                double xn = x[p * 3u + a] + dt * v[a];
                xo[p * 3u + a] = xn < lo ? lo : (xn > hi ? hi : xn);
            }
            memcpy(vo + p * 3u, v, sizeof v);
            memcpy(co + p * 9u, B, sizeof B);
            memcpy(fo + p * 9u, F, sizeof F);
        }
    });
}

// ---------------------------------------------------------------------------
// The 10-core GCD baseline, in float, with every buffer allocated at setup.
// ---------------------------------------------------------------------------

static void gcd_cons(mvs_state *st, const bm_mpm_material *mat,
                     const float *F, const float *pin, float *fo, float *pout,
                     float *tau)
{
    fmat m;
    fmat_init(&m, mat);
    const uint32_t N = st->N;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        for (size_t p = p0; p < p1; p++) {
            float a[9], u[9], s[3], v[9], o[9], po = 1.0f;
            memcpy(a, F + p * 9u, sizeof a);
            f_svd3(a, u, s, v);
            const float pv = pin != NULL ? pin[p] : 1.0f;
            if (f_model_usv(&m, u, s, v, pv, o, &po, tau + p * 9u) &&
                fo != NULL) {
                memcpy(fo + p * 9u, o, sizeof o);
            }
            if (pout != NULL) pout[p] = po;
        }
    });
}

// The same model on Accelerate's $NEWLAPACK sgesvd_, one 3x3 per call, with
// the signs moved so that U and V are rotations.
static void lapack_cons(mvs_state *st, const bm_mpm_material *mat,
                        const float *F, const float *pin, float *fo,
                        float *pout, float *tau)
{
    fmat m;
    fmat_init(&m, mat);
    const uint32_t N = st->N;
    float *wk = st->lp_work;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        float *work = wk + tid_ * MVS_LWORK;
        for (size_t p = p0; p < p1; p++) {
            float a[9], s[3], uc[9], vt[9], u[9], v[9], o[9], po = 1.0f;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) a[c * 3 + r] = F[p * 9u + r * 3 + c];
            }
            __LAPACK_int n3 = 3, lw = MVS_LWORK, info = 0;
            sgesvd_("A", "A", &n3, &n3, a, &n3, s, uc, &n3, vt, &n3, work, &lw,
                    &info);
            if (info != 0) {
                tau[p * 9u] = NAN;
                continue;
            }
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    u[r * 3 + c] = uc[c * 3 + r];
                    v[r * 3 + c] = vt[r * 3 + c];
                }
            }
            double du[9], dv[9];
            for (int k = 0; k < 9; k++) {
                du[k] = u[k];
                dv[k] = v[k];
            }
            if (d_det(du) < 0.0) {
                for (int r = 0; r < 3; r++) u[r * 3 + 2] = -u[r * 3 + 2];
                s[2] = -s[2];
            }
            if (d_det(dv) < 0.0) {
                for (int r = 0; r < 3; r++) v[r * 3 + 2] = -v[r * 3 + 2];
                s[2] = -s[2];
            }
            const float pv = pin != NULL ? pin[p] : 1.0f;
            if (f_model_usv(&m, u, s, v, pv, o, &po, tau + p * 9u) &&
                fo != NULL) {
                memcpy(fo + p * 9u, o, sizeof o);
            }
            if (pout != NULL) pout[p] = po;
        }
    });
}

static void gcd_p2g(mvs_state *st, const float *x, const float *v,
                    const float *c, const float *tau, float *grid)
{
    const bm_mpm_grid *g = &st->grid;
    const float dx = g->dx, inv = 1.0f / dx, mass = st->pp.p_mass;
    const float coef = -st->pp.dt * st->pp.p_vol * 4.0f * inv * inv;
    const uint32_t nx = g->nx, ny = g->ny;
    const uint32_t nmax_a[3] = {g->nx - 3u, g->ny - 3u, g->nz - 3u};
    const uint32_t *nmax = nmax_a;
    bins_build_f(st, x);
    zero_planes(grid, st->nodes);
    const uint32_t *idx = st->bins.idx;
    slab_run(st, ^(uint32_t beg, uint32_t end) {
        for (uint32_t q = beg; q < end; q++) {
            const size_t p = idx[q];
            uint32_t b[3];
            float w[3][3], d[3][3], A[9], mv[3];
            for (int ax = 0; ax < 3; ax++) {
                f_wts(x[p * 3u + ax], inv, dx, nmax[ax], &b[ax], w[ax], d[ax]);
                mv[ax] = mass * v[p * 3u + ax];
            }
            for (int k = 0; k < 9; k++) {
                A[k] = fmaf(coef, tau[p * 9u + k], mass * c[p * 9u + k]);
            }
            for (int k = 0; k < 3; k++) {
                float tz[3];
                for (int r = 0; r < 3; r++) tz[r] = fmaf(A[r * 3 + 2], d[2][k], mv[r]);
                for (int j = 0; j < 3; j++) {
                    float ty[3];
                    for (int r = 0; r < 3; r++) {
                        ty[r] = fmaf(A[r * 3 + 1], d[1][j], tz[r]);
                    }
                    const float wjk = w[1][j] * w[2][k];
                    float *row = grid + (((size_t)(b[2] + k) * ny + (b[1] + j)) *
                                             nx + b[0]) * 4u;
                    for (int i = 0; i < 3; i++) {
                        const float ww = w[0][i] * wjk;
                        float *nd = row + i * 4;
                        for (int r = 0; r < 3; r++) {
                            nd[r] += ww * fmaf(A[r * 3], d[0][i], ty[r]);
                        }
                        nd[3] += ww * mass;
                    }
                }
            }
        }
    });
}

static inline void f_bc(float *v, const float *n, int bc, float mu)
{
    if (bc == BM_MPM_BC_STICKY) {
        v[0] = v[1] = v[2] = 0.0f;
        return;
    }
    const float vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2];
    if (!(vn < 0.0f)) return;
    float t[3];
    for (int a = 0; a < 3; a++) t[a] = v[a] - vn * n[a];
    if (bc == BM_MPM_BC_SLIP) {
        memcpy(v, t, sizeof t);
        return;
    }
    const float lt = sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (lt + mu * vn <= 0.0f) {
        v[0] = v[1] = v[2] = 0.0f;
        return;
    }
    const float sc = 1.0f + mu * vn / lt;
    for (int a = 0; a < 3; a++) v[a] = t[a] * sc;
}

static inline int f_inside(const bm_mpm_collider *c, const float *pn,
                           const float *xg, float *n)
{
    float d[3];
    for (int a = 0; a < 3; a++) d[a] = xg[a] - c->center[a];
    if (c->kind == BM_MPM_COLLIDER_SPHERE) {
        const float l = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        if (!(l < c->radius) || !(l > 0.0f)) return 0;
        for (int a = 0; a < 3; a++) n[a] = d[a] / l;
        return 1;
    }
    if (c->kind == BM_MPM_COLLIDER_BOX) {
        float q[3];
        for (int a = 0; a < 3; a++) {
            q[a] = fabsf(d[a]) - c->half[a];
            if (!(q[a] < 0.0f)) return 0;
        }
        int ax = 0;
        if (q[1] > q[ax]) ax = 1;
        if (q[2] > q[ax]) ax = 2;
        n[0] = n[1] = n[2] = 0.0f;
        n[ax] = d[ax] < 0.0f ? -1.0f : 1.0f;
        return 1;
    }
    memcpy(n, pn, 3u * sizeof(float));
    return d[0] * n[0] + d[1] * n[1] + d[2] * n[2] < 0.0f;
}

// gout may equal gin.
static void gcd_grid(const bm_mpm_grid_params *p, const float *gin,
                     float *gout)
{
    const bm_mpm_grid *g = &p->grid;
    const float damp = expf(-p->damping * p->dt);
    const uint32_t nn_a[3] = {g->nx, g->ny, g->nz}, *nn = nn_a;
    const uint32_t nx = g->nx, ny = g->ny;
    float pn[BM_MPM_MAX_COLLIDERS][3];
    for (uint32_t ci = 0u; ci < p->n_colliders; ci++) {
        const float *q = p->colliders[ci].normal;
        const float l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
        for (int a = 0; a < 3; a++) pn[ci][a] = l > 0.0f ? q[a] / l : 0.0f;
    }
    const float(*pnc)[3] = pn;
    const uint32_t nz = g->nz;
    MVS_PAR({
        const uint32_t z0 = (uint32_t)part_lo(nz, tid_);
        const uint32_t z1 = (uint32_t)part_lo(nz, tid_ + 1u);
        for (uint32_t k = z0; k < z1; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t o = (((size_t)k * ny + j) * nx + i) * 4u;
                    const float m = gin[o + 3];
                    if (!(m > 0.0f)) {
                        gout[o] = gout[o + 1] = gout[o + 2] = gout[o + 3] =
                            0.0f;
                        continue;
                    }
                    float v[3];
                    for (int a = 0; a < 3; a++) {
                        v[a] = (gin[o + a] / m + p->dt * p->gravity[a]) * damp;
                    }
                    const uint32_t idx[3] = {i, j, k};
                    for (int a = 0; a < 3; a++) {
                        float n[3] = {0.0f, 0.0f, 0.0f};
                        if (idx[a] < p->pad) {
                            n[a] = 1.0f;
                            f_bc(v, n, (int)p->wall, p->wall_friction);
                        }
                        if (idx[a] >= nn[a] - p->pad) {
                            n[a] = -1.0f;
                            f_bc(v, n, (int)p->wall, p->wall_friction);
                        }
                    }
                    const float xg[3] = {(float)i * g->dx, (float)j * g->dx,
                                         (float)k * g->dx};
                    for (uint32_t ci = 0u; ci < p->n_colliders; ci++) {
                        const bm_mpm_collider *c = &p->colliders[ci];
                        float n[3];
                        if (!f_inside(c, pnc[ci], xg, n)) continue;
                        float rel[3];
                        for (int a = 0; a < 3; a++) {
                            rel[a] = v[a] - c->velocity[a];
                        }
                        f_bc(rel, n, (int)c->boundary, c->friction);
                        for (int a = 0; a < 3; a++) {
                            v[a] = rel[a] + c->velocity[a];
                        }
                    }
                    gout[o] = v[0];
                    gout[o + 1] = v[1];
                    gout[o + 2] = v[2];
                    gout[o + 3] = m;
                }
            }
        }
    });
}

// x_out, f_out may equal x, f.
static void gcd_g2p(mvs_state *st, const float *grid, const float *x,
                    const float *f, float *xo, float *vo, float *co,
                    float *fo, float dt, uint32_t pad)
{
    const bm_mpm_grid *g = &st->grid;
    const float dx = g->dx, inv = 1.0f / dx, c4 = 4.0f * inv * inv;
    const uint32_t nx = g->nx, ny = g->ny;
    const uint32_t nmax_a[3] = {g->nx - 3u, g->ny - 3u, g->nz - 3u};
    const uint32_t *nmax = nmax_a;
    float lo[3], hi[3];
    const uint32_t nn[3] = {g->nx, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        lo[a] = (float)pad * dx;
        hi[a] = (float)(nn[a] - 1u - pad) * dx;
    }
    const float *lop = lo, *hip = hi;
    const uint32_t N = st->N;
    MVS_PAR({
        const uint32_t p0 = (uint32_t)part_lo(N, tid_);
        const uint32_t p1 = (uint32_t)part_lo(N, tid_ + 1u);
        for (size_t p = p0; p < p1; p++) {
            uint32_t b[3];
            float w[3][3], d[3][3], v[3] = {0, 0, 0}, B[9] = {0}, F[9];
            for (int ax = 0; ax < 3; ax++) {
                f_wts(x[p * 3u + ax], inv, dx, nmax[ax], &b[ax], w[ax], d[ax]);
            }
            for (int k = 0; k < 3; k++) {
                for (int j = 0; j < 3; j++) {
                    const float wjk = w[1][j] * w[2][k];
                    const float *row =
                        grid + (((size_t)(b[2] + k) * ny + (b[1] + j)) * nx +
                                b[0]) * 4u;
                    for (int i = 0; i < 3; i++) {
                        const float ww = w[0][i] * wjk;
                        const float *nd = row + i * 4;
                        for (int r = 0; r < 3; r++) {
                            const float wv = ww * nd[r];
                            v[r] += wv;
                            B[r * 3] = fmaf(wv, d[0][i], B[r * 3]);
                            B[r * 3 + 1] = fmaf(wv, d[1][j], B[r * 3 + 1]);
                            B[r * 3 + 2] = fmaf(wv, d[2][k], B[r * 3 + 2]);
                        }
                    }
                }
            }
            for (int k = 0; k < 9; k++) B[k] *= c4;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    float a = f[p * 9u + r * 3 + c];
                    for (int k = 0; k < 3; k++) {
                        a = fmaf(dt * B[r * 3 + k], f[p * 9u + k * 3 + c], a);
                    }
                    F[r * 3 + c] = a;
                }
            }
            for (int a = 0; a < 3; a++) {
                const float xn = fmaf(dt, v[a], x[p * 3u + a]);
                xo[p * 3u + a] = fminf(fmaxf(xn, lop[a]), hip[a]);
            }
            memcpy(vo + p * 3u, v, sizeof v);
            memcpy(co + p * 9u, B, sizeof B);
            memcpy(fo + p * 9u, F, sizeof F);
        }
    });
}

static void gcd_step(mvs_state *st)
{
    float **s = st->b_in;
    const bm_mpm_step_params *ps = &st->ps;
    const int plast = st->kind == MK_STEPP;
    for (uint32_t sub = 0u; sub < st->S; sub++) {
        gcd_cons(st, &ps->mat, s[3], plast ? s[4] : NULL, plast ? s[3] : NULL,
                 plast ? s[4] : NULL, st->b_tau);
        gcd_p2g(st, s[0], s[1], s[2], st->b_tau, st->b_grid);
        gcd_grid(&ps->grid_op, st->b_grid, st->b_grid);
        gcd_g2p(st, st->b_grid, s[0], s[3], s[0], s[1], s[2], s[3],
                ps->grid_op.dt, ps->grid_op.pad);
    }
}

// ---------------------------------------------------------------------------
// MPSGraph bundles: the graph run directly at optimization level 1 and 0,
// and compiled executables at both levels, with feeds and targets mapped by
// tensor identity into each executable's own order.
// ---------------------------------------------------------------------------

static void bundle_compile(mvs_bundle *b, MPSGraph *g,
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_mvs_dev];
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

static void bundle_args(const mvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, mvs_args *a)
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

static bm_status bundle_encode(MPSCommandBuffer *mcb, const mvs_bundle *b,
                               const mvs_args *a, mvs_cand c)
{
    switch (c) {
    case MC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    case MC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    case MC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case MC_MPSG_EX_L0:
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
#define I32 MPSDataTypeInt32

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
#define KI(v) [g constantWithScalar:(double)(v) dataType:I32]
#define AD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SB(a, b)                                                               \
    [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define ML(a, b)                                                               \
    [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define DV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MXT(a, b) [g maximumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MNT(a, b) [g minimumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LE(a, b)                                                               \
    [g lessThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GT(a, b)                                                               \
    [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GE(a, b)                                                               \
    [g greaterThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define EQ(a, b) [g equalWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define AND(a, b) [g logicalANDWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SEL(c, a, b)                                                           \
    [g selectWithPredicateTensor:(c)                                           \
             truePredicateTensor:(a)                                           \
            falsePredicateTensor:(b)                                           \
                            name:nil]
#define SQRTV(a) [g squareRootWithTensor:(a) name:nil]
#define ABSV(a) [g absoluteWithTensor:(a) name:nil]
#define NEGV(a) [g negativeWithTensor:(a) name:nil]
#define EXPV(a) [g exponentWithTensor:(a) name:nil]
#define LOGV(a) [g logarithmWithTensor:(a) name:nil]
#define FLOORV(a) [g floorWithTensor:(a) name:nil]
#define COL(t, k) [g sliceTensor:(t) dimension:1 start:(k) length:1 name:nil]
#define CAT(arr) [g concatTensors:(arr) dimension:1 name:nil]
#define RSH(t, s) [g reshapeTensor:(t) withShape:(s) name:nil]

typedef MPSGraphTensor *__strong *mtp;

static void g_jac(MPSGraph *g, mtp spp, mtp sqq, mtp spq, mtp spr, mtp sqr,
                  mtp a0, mtp b0, mtp a1, mtp b1, mtp a2, mtp b2)
{
    mt apq = *spq;
    mt z = EQ(apq, K(0));
    mt th = DV(SB(*sqq, *spp), ML(K(2), SEL(z, K(1), apq)));
    mt t = DV(K(1), AD(ABSV(th), SQRTV(AD(ML(th, th), K(1)))));
    t = SEL(LT(th, K(0)), NEGV(t), t);
    t = SEL(z, K(0), t);
    mt c = DV(K(1), SQRTV(AD(ML(t, t), K(1))));
    mt s = ML(t, c);
    mt ta = ML(t, apq);
    *spp = SB(*spp, ta);
    *sqq = AD(*sqq, ta);
    *spq = K(0);
    mt pr = *spr, qr = *sqr;
    *spr = SB(ML(c, pr), ML(s, qr));
    *sqr = AD(ML(s, pr), ML(c, qr));
    mtp pa[3] = {a0, a1, a2}, pb[3] = {b0, b1, b2};
    for (int r = 0; r < 3; r++) {
        mt x = *pa[r], y = *pb[r];
        *pa[r] = SB(ML(c, x), ML(s, y));
        *pb[r] = AD(ML(s, x), ML(c, y));
    }
}

// The SVD of [N, 1] component tensors a[9], on the same algorithm as
// f_svd3, as elementwise graph operations.
static void g_svd(MPSGraph *g, mt __strong a[9], mt __strong u[9],
                  mt __strong sig[3], mt __strong v[9])
{
    mt s00 = nil, s01 = nil, s02 = nil, s11 = nil, s12 = nil, s22 = nil;
    for (int k = 0; k < 3; k++) {
        mt x = a[k * 3], y = a[k * 3 + 1], z = a[k * 3 + 2];
        mt t00 = ML(x, x), t01 = ML(x, y), t02 = ML(x, z), t11 = ML(y, y),
           t12 = ML(y, z), t22 = ML(z, z);
        s00 = s00 ? AD(s00, t00) : t00;
        s01 = s01 ? AD(s01, t01) : t01;
        s02 = s02 ? AD(s02, t02) : t02;
        s11 = s11 ? AD(s11, t11) : t11;
        s12 = s12 ? AD(s12, t12) : t12;
        s22 = s22 ? AD(s22, t22) : t22;
    }
    mt vv[9];
    for (int k = 0; k < 9; k++) vv[k] = K(k % 4 == 0 ? 1 : 0);
    for (int sw = 0; sw < MVS_SWEEPS; sw++) {
        g_jac(g, &s00, &s11, &s01, &s02, &s12, &vv[0], &vv[1], &vv[3], &vv[4],
              &vv[6], &vv[7]);
        g_jac(g, &s00, &s22, &s02, &s01, &s12, &vv[0], &vv[2], &vv[3], &vv[5],
              &vv[6], &vv[8]);
        g_jac(g, &s11, &s22, &s12, &s01, &s02, &vv[1], &vv[2], &vv[4], &vv[5],
              &vv[7], &vv[8]);
    }
    mt b[9], nrm[3];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            b[r * 3 + c] = AD(AD(ML(a[r * 3], vv[c]), ML(a[r * 3 + 1], vv[3 + c])),
                              ML(a[r * 3 + 2], vv[6 + c]));
        }
    }
    for (int c = 0; c < 3; c++) {
        nrm[c] = AD(AD(ML(b[c], b[c]), ML(b[3 + c], b[3 + c])),
                    ML(b[6 + c], b[6 + c]));
    }
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int k = 0; k < 3; k++) {
        const int i = pairs[k][0], j = pairs[k][1];
        mt sw = LT(nrm[i], nrm[j]);
        for (int r = 0; r < 3; r++) {
            mt bi = b[r * 3 + i], vi = vv[r * 3 + i];
            b[r * 3 + i] = SEL(sw, b[r * 3 + j], bi);
            b[r * 3 + j] = SEL(sw, NEGV(bi), b[r * 3 + j]);
            vv[r * 3 + i] = SEL(sw, vv[r * 3 + j], vi);
            vv[r * 3 + j] = SEL(sw, NEGV(vi), vv[r * 3 + j]);
        }
        mt ni = nrm[i];
        nrm[i] = SEL(sw, nrm[j], ni);
        nrm[j] = SEL(sw, ni, nrm[j]);
    }
    for (int k = 0; k < 9; k++) u[k] = K(k % 4 == 0 ? 1 : 0);
    for (int k = 0; k < 3; k++) {
        const int i = pairs[k][0], j = pairs[k][1];
        mt aa = b[i * 3 + i], bb = b[j * 3 + i];
        mt rr = SQRTV(AD(ML(aa, aa), ML(bb, bb)));
        mt pos = GT(rr, K(0));
        mt c = SEL(pos, DV(aa, rr), K(1)), s = SEL(pos, DV(bb, rr), K(0));
        for (int q = 0; q < 3; q++) {
            mt x = b[i * 3 + q], y = b[j * 3 + q];
            b[i * 3 + q] = AD(ML(c, x), ML(s, y));
            b[j * 3 + q] = SB(ML(c, y), ML(s, x));
            mt p = u[q * 3 + i], w = u[q * 3 + j];
            u[q * 3 + i] = AD(ML(c, p), ML(s, w));
            u[q * 3 + j] = SB(ML(c, w), ML(s, p));
        }
    }
    sig[0] = b[0];
    sig[1] = b[4];
    sig[2] = b[8];
    for (int k = 0; k < 9; k++) v[k] = vv[k];
}

// tau = U diag(d) U^T (and F' = U diag(xs) V^T when fo is given).
static void g_udu(MPSGraph *g, mt __strong u[9], mt __strong d[3],
                  mt __strong v[9], mt __strong xs[3], mt __strong tau[9],
                  mt __strong fo[9])
{
    for (int r = 0; r < 3; r++) {
        for (int c = r; c < 3; c++) {
            mt t = AD(AD(ML(ML(u[r * 3], d[0]), u[c * 3]),
                         ML(ML(u[r * 3 + 1], d[1]), u[c * 3 + 1])),
                      ML(ML(u[r * 3 + 2], d[2]), u[c * 3 + 2]));
            tau[r * 3 + c] = t;
            tau[c * 3 + r] = t;
        }
    }
    if (fo == NULL) return;
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            fo[r * 3 + c] = AD(AD(ML(ML(u[r * 3], xs[0]), v[c * 3]),
                                  ML(ML(u[r * 3 + 1], xs[1]), v[c * 3 + 1])),
                               ML(ML(u[r * 3 + 2], xs[2]), v[c * 3 + 2]));
        }
    }
}

// Feeds F [N, 9] (and plastic [N, 1] for SNOW and SAND). Targets: for SNOW
// and SAND F' [N, 9] and plastic' [N, 1], then tau [N, 9].
static void build_cons(mvs_bundle *b, uint32_t N, const bm_mpm_material *m)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt F = ph(g, fe, ty, @[ @(N), @9 ]);
    const int plast = m->model == BM_MPM_SNOW || m->model == BM_MPM_SAND;
    mt pl = plast ? ph(g, fe, ty, @[ @(N), @1 ]) : nil;
    mt a[9], u[9], s[3], v[9], d[3], xs[3], tau[9], fo[9], plo = nil;
    for (int k = 0; k < 9; k++) a[k] = COL(F, k);
    g_svd(g, a, u, s, v);
    const float mu = m->mu, la = m->lambda;
    if (m->model == BM_MPM_FIXED_COROTATED) {
        mt j = ML(ML(s[0], s[1]), s[2]);
        mt vol = ML(ML(K(la), SB(j, K(1))), j);
        for (int k = 0; k < 3; k++) {
            d[k] = AD(ML(K(2.0f * mu), SB(ML(s[k], s[k]), s[k])), vol);
        }
        g_udu(g, u, d, v, NULL, tau, NULL);
    } else if (m->model == BM_MPM_SNOW) {
        const float lo = 1.0f - m->theta_c, hi = 1.0f + m->theta_s;
        for (int k = 0; k < 3; k++) xs[k] = MNT(MXT(s[k], K(lo)), K(hi));
        mt jo = ML(ML(s[0], s[1]), s[2]), jn = ML(ML(xs[0], xs[1]), xs[2]);
        plo = DV(ML(pl, jo), jn);
        mt e = ML(SB(K(1), plo), K(m->hardening));
        e = MNT(MXT(e, K(-BM_MPM_HARDEN_CAP)), K(BM_MPM_HARDEN_CAP));
        mt h = EXPV(e);
        mt vol = ML(ML(ML(K(la), h), SB(jn, K(1))), jn);
        mt sh = ML(K(2.0f * mu), h);
        for (int k = 0; k < 3; k++) {
            d[k] = AD(ML(sh, SB(ML(xs[k], xs[k]), xs[k])), vol);
        }
        g_udu(g, u, d, v, xs, tau, fo);
    } else {
        const float cdp = (float)sand_cdp(m);
        mt e[3], hh[3], en[3];
        for (int k = 0; k < 3; k++) {
            e[k] = LOGV(MXT(s[k], K(BM_MPM_SAND_MIN_SV)));
        }
        mt tr = AD(AD(e[0], e[1]), e[2]);
        mt t3 = DV(tr, K(3));
        for (int k = 0; k < 3; k++) hh[k] = SB(e[k], t3);
        mt hn = SQRTV(AD(AD(ML(hh[0], hh[0]), ML(hh[1], hh[1])),
                         ML(hh[2], hh[2])));
        mt en0 = SQRTV(AD(AD(ML(e[0], e[0]), ML(e[1], e[1])), ML(e[2], e[2])));
        mt dg = AD(hn, ML(K(cdp), tr));
        mt tip = GE(tr, K(0));
        mt proj = GT(dg, K(0));
        mt q = DV(dg, SEL(proj, hn, K(1)));
        for (int k = 0; k < 3; k++) {
            en[k] = SEL(tip, K(0), SEL(proj, SB(e[k], ML(q, hh[k])), e[k]));
        }
        mt dq = SEL(tip, en0, SEL(proj, dg, K(0)));
        plo = AD(pl, dq);
        mt trn = ML(K(la), AD(AD(en[0], en[1]), en[2]));
        for (int k = 0; k < 3; k++) {
            xs[k] = EXPV(en[k]);
            d[k] = AD(ML(K(2.0f * mu), en[k]), trn);
        }
        g_udu(g, u, d, v, xs, tau, fo);
    }
    NSMutableArray<MPSGraphTensor *> *tg = [NSMutableArray array];
    if (plast) {
        [tg addObject:CAT(([NSArray arrayWithObjects:fo count:9]))];
        [tg addObject:plo];
    }
    [tg addObject:CAT(([NSArray arrayWithObjects:tau count:9]))];
    bundle_compile(b, g, fe, ty, tg);
}

// Weights, offsets, and the flat base-node index of x [N, 3].
static void g_wts(MPSGraph *g, mt x, uint32_t N, const bm_mpm_grid *gr,
                  mt __strong w[3][3], mt __strong d[3][3], mtp bidx)
{
    const float dx = gr->dx, inv = 1.0f / dx;
    mt xs = ML(x, K(inv));
    mt bf = FLOORV(SB(xs, K(0.5f)));
    mt fx = SB(xs, bf);
    for (int a = 0; a < 3; a++) {
        mt f = COL(fx, a);
        mt t0 = SB(K(1.5f), f), t1 = SB(f, K(1)), t2 = SB(f, K(0.5f));
        w[a][0] = ML(K(0.5f), ML(t0, t0));
        w[a][1] = SB(K(0.75f), ML(t1, t1));
        w[a][2] = ML(K(0.5f), ML(t2, t2));
        d[a][0] = ML(NEGV(f), K(dx));
        d[a][1] = ML(SB(K(1), f), K(dx));
        d[a][2] = ML(SB(K(2), f), K(dx));
    }
    mt flat = AD(AD(COL(bf, 0), ML(COL(bf, 1), K(gr->nx))),
                 ML(COL(bf, 2), K((double)gr->nx * gr->ny)));
    *bidx = RSH([g castTensor:flat toType:I32 name:nil], @[ @(N) ]);
}

// Feeds x [N, 3], v [N, 3], C [N, 9], tau [N, 9]. Target: grid [nodes, 4],
// 27 scatter-adds of the APIC/MLS momentum and the mass.
static void build_p2g(mvs_bundle *b, uint32_t N, const bm_mpm_grid *gr,
                      float mass, float coef)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    const uint64_t nodes = (uint64_t)gr->nx * gr->ny * gr->nz;
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt v = ph(g, fe, ty, @[ @(N), @3 ]);
    mt C = ph(g, fe, ty, @[ @(N), @9 ]);
    mt tau = ph(g, fe, ty, @[ @(N), @9 ]);
    mt __strong w[3][3], d[3][3], bidx;
    g_wts(g, x, N, gr, w, d, &bidx);
    mt A = AD(ML(C, K(mass)), ML(tau, K(coef)));
    mt z1 = [g constantWithScalar:0.0 shape:@[ @(N), @1 ] dataType:F32];
    mt ac[3];
    for (int c = 0; c < 3; c++) {
        mt col = [g sliceTensor:A
                         starts:@[ @0, @(c) ]
                           ends:@[ @(N), @9 ]
                        strides:@[ @1, @3 ]
                           name:nil];
        ac[c] = CAT((@[ col, z1 ]));
    }
    mt mv = CAT((@[
        ML(v, K(mass)),
        [g constantWithScalar:mass shape:@[ @(N), @1 ] dataType:F32]
    ]));
    mt __strong PQ[3][3], R[3];
    for (int k = 0; k < 3; k++) R[k] = ML(ac[2], d[2][k]);
    for (int i = 0; i < 3; i++) {
        mt P = AD(mv, ML(ac[0], d[0][i]));
        for (int j = 0; j < 3; j++) PQ[i][j] = AD(P, ML(ac[1], d[1][j]));
    }
    mt grid = nil;
    for (int k = 0; k < 3; k++) {
        for (int j = 0; j < 3; j++) {
            mt wjk = ML(w[1][j], w[2][k]);
            for (int i = 0; i < 3; i++) {
                mt upd = ML(AD(PQ[i][j], R[k]), ML(w[0][i], wjk));
                mt id = AD(bidx, KI(i + (int)gr->nx * (j + (int)gr->ny * k)));
                if (grid == nil) {
                    grid = [g scatterWithUpdatesTensor:upd
                                         indicesTensor:id
                                                 shape:@[ @(nodes), @4 ]
                                                  axis:0
                                                  mode:MPSGraphScatterModeAdd
                                                  name:nil];
                } else {
                    grid = [g scatterWithDataTensor:grid
                                      updatesTensor:upd
                                      indicesTensor:id
                                               axis:0
                                               mode:MPSGraphScatterModeAdd
                                               name:nil];
                }
            }
        }
    }
    bundle_compile(b, g, fe, ty, @[ grid ]);
}

// Feeds grid [nodes, 4], x [N, 3], F [N, 9]. Targets: x' [N, 3], v [N, 3],
// C [N, 9], F' [N, 9], from 27 gathers.
static void build_g2p(mvs_bundle *b, uint32_t N, const bm_mpm_grid *gr,
                      float dt, uint32_t pad)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    const uint64_t nodes = (uint64_t)gr->nx * gr->ny * gr->nz;
    const float dx = gr->dx, inv = 1.0f / dx;
    mt grid = ph(g, fe, ty, @[ @(nodes), @4 ]);
    mt x = ph(g, fe, ty, @[ @(N), @3 ]);
    mt F = ph(g, fe, ty, @[ @(N), @9 ]);
    mt __strong w[3][3], d[3][3], bidx;
    g_wts(g, x, N, gr, w, d, &bidx);
    mt vel = nil, bc[3] = {nil, nil, nil};
    mt wdx[3];
    for (int i = 0; i < 3; i++) wdx[i] = ML(w[0][i], d[0][i]);
    for (int k = 0; k < 3; k++) {
        for (int j = 0; j < 3; j++) {
            mt wjk = ML(w[1][j], w[2][k]);
            mt wy = ML(ML(w[1][j], d[1][j]), w[2][k]);
            mt wz = ML(w[1][j], ML(w[2][k], d[2][k]));
            for (int i = 0; i < 3; i++) {
                mt id = AD(bidx, KI(i + (int)gr->nx * (j + (int)gr->ny * k)));
                mt gv = [g gatherWithUpdatesTensor:grid
                                     indicesTensor:id
                                              axis:0
                                   batchDimensions:0
                                              name:nil];
                gv = [g sliceTensor:gv dimension:1 start:0 length:3 name:nil];
                mt t[4] = {ML(gv, ML(w[0][i], wjk)), ML(gv, ML(wdx[i], wjk)),
                           ML(gv, ML(w[0][i], wy)), ML(gv, ML(w[0][i], wz))};
                vel = vel ? AD(vel, t[0]) : t[0];
                for (int c = 0; c < 3; c++) {
                    bc[c] = bc[c] ? AD(bc[c], t[c + 1]) : t[c + 1];
                }
            }
        }
    }
    mt cols[3];
    for (int c = 0; c < 3; c++) cols[c] = RSH(bc[c], (@[ @(N), @3, @1 ]));
    NSArray<MPSGraphTensor *> *cl = @[ cols[0], cols[1], cols[2] ];
    mt C3 = ML([g concatTensors:cl dimension:2 name:nil], K(4.0f * inv * inv));
    mt F3 = RSH(F, (@[ @(N), @3, @3 ]));
    mt dF = [g matrixMultiplicationWithPrimaryTensor:C3
                                     secondaryTensor:F3
                                                name:nil];
    mt Fn = RSH(AD(F3, ML(dF, K(dt))), (@[ @(N), @9 ]));
    const float lo = (float)pad * dx, hi = (float)(gr->nx - 1u - pad) * dx;
    mt xn = MNT(MXT(AD(x, ML(vel, K(dt))), K(lo)), K(hi));
    bundle_compile(b, g, fe, ty, @[ xn, vel, RSH(C3, (@[ @(N), @9 ])), Fn ]);
}

// The wall response at nodes in mask with inward normal sign * e_a.
static void g_wall(MPSGraph *g, mt __strong v[3], int a, float sign,
                   mt mask, int bc, float mu)
{
    if (bc == BM_MPM_BC_STICKY) {
        for (int c = 0; c < 3; c++) v[c] = SEL(mask, K(0), v[c]);
        return;
    }
    mt vn = sign > 0.0f ? v[a] : NEGV(v[a]);
    mt app = AND(mask, LT(vn, K(0)));
    if (bc == BM_MPM_BC_SLIP) {
        v[a] = SEL(app, K(0), v[a]);
        return;
    }
    const int b0 = (a + 1) % 3, b1 = (a + 2) % 3;
    mt lt = SQRTV(AD(ML(v[b0], v[b0]), ML(v[b1], v[b1])));
    mt mvn = ML(K(mu), vn);
    mt stick = LE(AD(lt, mvn), K(0));
    mt sc = AD(K(1), DV(mvn, lt));
    v[b0] = SEL(app, SEL(stick, K(0), ML(v[b0], sc)), v[b0]);
    v[b1] = SEL(app, SEL(stick, K(0), ML(v[b1], sc)), v[b1]);
    v[a] = SEL(app, K(0), v[a]);
}

// The response of relative velocity rel at nodes in mask with normal n.
static void g_bc(MPSGraph *g, mt __strong rel[3], mt __strong n[3], int bc,
                 float mu, mt mask)
{
    if (bc == BM_MPM_BC_STICKY) {
        for (int c = 0; c < 3; c++) rel[c] = SEL(mask, K(0), rel[c]);
        return;
    }
    mt vn = AD(AD(ML(rel[0], n[0]), ML(rel[1], n[1])), ML(rel[2], n[2]));
    mt app = AND(mask, LT(vn, K(0)));
    mt t[3];
    for (int c = 0; c < 3; c++) t[c] = SB(rel[c], ML(vn, n[c]));
    if (bc == BM_MPM_BC_SLIP) {
        for (int c = 0; c < 3; c++) rel[c] = SEL(app, t[c], rel[c]);
        return;
    }
    mt lt = SQRTV(AD(AD(ML(t[0], t[0]), ML(t[1], t[1])), ML(t[2], t[2])));
    mt mvn = ML(K(mu), vn);
    mt stick = LE(AD(lt, mvn), K(0));
    mt sc = AD(K(1), DV(mvn, lt));
    for (int c = 0; c < 3; c++) {
        rel[c] = SEL(app, SEL(stick, K(0), ML(t[c], sc)), rel[c]);
    }
}

// Feeds grid [nodes, 4]. Target: the updated grid [nodes, 4].
static void build_grid(mvs_bundle *b, const bm_mpm_grid_params *p)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    const bm_mpm_grid *gr = &p->grid;
    const uint32_t nn[3] = {gr->nx, gr->ny, gr->nz};
    const uint64_t nodes = (uint64_t)gr->nx * gr->ny * gr->nz;
    mt gin = ph(g, fe, ty, @[ @(nodes), @4 ]);
    mt m = COL(gin, 3);
    mt pos = GT(m, K(0));
    mt sm = SEL(pos, m, K(1));
    const float damp = expf(-p->damping * p->dt);
    mt v[3];
    for (int a = 0; a < 3; a++) {
        v[a] = ML(AD(DV(COL(gin, a), sm), K(p->dt * p->gravity[a])), K(damp));
    }
    MPSShape *sh = @[ @(gr->nz), @(gr->ny), @(gr->nx) ];
    mt idx[3];
    for (int a = 0; a < 3; a++) {
        mt c = [g coordinateAlongAxis:2 - a withShape:sh name:nil];
        idx[a] = [g castTensor:RSH(c, (@[ @(nodes), @1 ])) toType:F32 name:nil];
    }
    for (int a = 0; a < 3; a++) {
        if (p->pad == 0u) break;
        g_wall(g, v, a, 1.0f, LT(idx[a], K(p->pad)), (int)p->wall,
               p->wall_friction);
        g_wall(g, v, a, -1.0f, GT(idx[a], K(nn[a] - p->pad - 1u)),
               (int)p->wall, p->wall_friction);
    }
    mt xg[3];
    for (int a = 0; a < 3; a++) xg[a] = ML(idx[a], K(gr->dx));
    for (uint32_t ci = 0u; ci < p->n_colliders; ci++) {
        const bm_mpm_collider *c = &p->colliders[ci];
        mt dd[3], n[3], rel[3], inside = nil;
        for (int a = 0; a < 3; a++) dd[a] = SB(xg[a], K(c->center[a]));
        if (c->kind == BM_MPM_COLLIDER_SPHERE) {
            mt l = SQRTV(AD(AD(ML(dd[0], dd[0]), ML(dd[1], dd[1])),
                            ML(dd[2], dd[2])));
            inside = AND(LT(l, K(c->radius)), GT(l, K(0)));
            for (int a = 0; a < 3; a++) n[a] = DV(dd[a], l);
        } else if (c->kind == BM_MPM_COLLIDER_BOX) {
            mt q[3];
            for (int a = 0; a < 3; a++) q[a] = SB(ABSV(dd[a]), K(c->half[a]));
            inside = AND(AND(LT(q[0], K(0)), LT(q[1], K(0))), LT(q[2], K(0)));
            mt ax1 = GT(q[1], q[0]);
            mt qm = SEL(ax1, q[1], q[0]);
            mt ax2 = GT(q[2], qm);
            mt sel0 = AND([g notWithTensor:ax1 name:nil],
                          [g notWithTensor:ax2 name:nil]);
            mt sel1 = AND(ax1, [g notWithTensor:ax2 name:nil]);
            mt pick[3] = {sel0, sel1, ax2};
            for (int a = 0; a < 3; a++) {
                mt sg = SEL(LT(dd[a], K(0)), K(-1), K(1));
                n[a] = SEL(pick[a], sg, K(0));
            }
        } else {
            const float *q = c->normal;
            const float l = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
            for (int a = 0; a < 3; a++) n[a] = K(q[a] / l);
            mt phi = AD(AD(ML(dd[0], n[0]), ML(dd[1], n[1])), ML(dd[2], n[2]));
            inside = LT(phi, K(0));
        }
        for (int a = 0; a < 3; a++) rel[a] = SB(v[a], K(c->velocity[a]));
        g_bc(g, rel, n, (int)c->boundary, c->friction, inside);
        for (int a = 0; a < 3; a++) {
            v[a] = SEL(inside, AD(rel[a], K(c->velocity[a])), v[a]);
        }
    }
    mt out = CAT((@[
        SEL(pos, v[0], K(0)), SEL(pos, v[1], K(0)), SEL(pos, v[2], K(0)),
        SEL(pos, m, K(0))
    ]));
    bundle_compile(b, g, fe, ty, @[ out ]);
}

// ---------------------------------------------------------------------------
// Cases
// ---------------------------------------------------------------------------

static const char *mvs_cand_name(mvs_cand c)
{
    switch (c) {
    case MC_GCD: return "10c.gcd";
    case MC_LAPACK: return "10c.gcd+lapack.sgesvd";
    case MC_MPSG_L1: return "mpsg.l1.ev";
    case MC_MPSG_L0: return "mpsg.l0.ev";
    case MC_MPSG_EX_L1: return "mpsg.exl1.ev";
    case MC_MPSG_EX_L0: return "mpsg.exl0.ev";
    }
    return "unknown";
}

static void mvs_release(void *p)
{
    mvs_state *st = (mvs_state *)p;
    if (st == NULL) return;
    @autoreleasepool {
        if (st->eng != NULL) bm_gpu_mpm_free(st->eng);
        for (uint32_t i = 0u; i < MVS_MAX_IN; i++) {
            free(st->b_in[i]);
            free(st->init[i]);
            st->o_in[i] = nil;
            st->m_in[i] = nil;
            st->m_alt[i] = nil;
        }
        for (uint32_t i = 0u; i < MVS_MAX_OUT; i++) {
            free(st->b_out[i]);
            free(st->chk[i]);
            st->o_out[i] = nil;
            st->m_out[i] = nil;
        }
        free(st->b_grid);
        free(st->b_tau);
        free(st->lp_work);
        free(st->bins.cnt);
        free(st->bins.off);
        free(st->bins.idx);
        st->o_grid = nil;
        st->m_tau = nil;
        st->m_ft = nil;
        st->m_grid = nil;
        st->m_grid2 = nil;
        for (uint32_t k = 0u; k < MVS_STAGES; k++) {
            st->stg[k].bun = (mvs_bundle){0};
            st->stg[k].args[0] = (mvs_args){0};
            st->stg[k].args[1] = (mvs_args){0};
        }
        free(st);
    }
}

#define BR(x) ((__bridge void *)(x))

static bm_status run_ours(mvs_state *st)
{
    id<MTLBuffer> __strong *i = st->o_in, *o = st->o_out;
    switch (st->kind) {
    case MK_CONS:
        return bm_gpu_mpm_constitutive_f32(st->eng, st->N, BR(i[0]), BR(i[1]),
                                           BR(o[0]), BR(o[1]), BR(o[2]),
                                           &st->pc, NULL);
    case MK_P2G:
        return bm_gpu_mpm_p2g_f32(st->eng, st->N, BR(i[0]), BR(i[1]),
                                  BR(i[2]), BR(i[3]), BR(o[0]), &st->pp, NULL);
    case MK_G2P:
        return bm_gpu_mpm_g2p_f32(st->eng, st->N, BR(i[0]), BR(i[1]),
                                  BR(i[2]), NULL, BR(o[0]), BR(o[1]), BR(o[2]),
                                  BR(o[3]), NULL, &st->pt, NULL);
    case MK_GRID:
        return bm_gpu_mpm_grid_op_f32(st->eng, BR(i[0]), BR(o[0]), &st->pg,
                                      NULL);
    case MK_STEPE:
    case MK_STEPP:
        return bm_gpu_mpm_step_f32(
            st->eng, st->N, BR(i[0]), BR(i[1]), BR(i[2]), BR(i[3]),
            st->kind == MK_STEPP ? BR(i[4]) : NULL, BR(st->o_grid), &st->ps,
            NULL);
    }
    return BM_ERR_ARG;
}

static bm_status run_base(mvs_state *st, mvs_cand c)
{
    if (is_mpsg(c)) {
        @autoreleasepool {
            MPSCommandBuffer *mcb =
                [MPSCommandBuffer commandBufferFromCommandQueue:g_mvs_q];
            if (mcb == nil) return BM_ERR_METAL;
            const uint32_t subs = is_step(st->kind) ? st->S : 1u;
            for (uint32_t s = 0u; s < subs; s++) {
                const uint32_t par = (st->par + s) & 1u;
                for (uint32_t k = 0u; k < MVS_STAGES; k++) {
                    if (!st->stg[k].used) continue;
                    const bm_status es = bundle_encode(
                        mcb, &st->stg[k].bun, &st->stg[k].args[par], c);
                    if (es != BM_OK) return es;
                }
            }
            const bm_status ws = wait_mps_cb(mcb);
            if (is_step(st->kind)) st->par ^= subs & 1u;
            return ws;
        }
    }
    float **in = st->b_in, **out = st->b_out;
    switch (st->kind) {
    case MK_CONS:
        if (c == MC_GCD) {
            gcd_cons(st, &st->pc.mat, in[0], in[1], out[0], out[1], out[2]);
        } else {
            lapack_cons(st, &st->pc.mat, in[0], in[1], out[0], out[1], out[2]);
        }
        return BM_OK;
    case MK_P2G: gcd_p2g(st, in[0], in[1], in[2], in[3], out[0]); return BM_OK;
    case MK_G2P:
        gcd_g2p(st, in[0], in[1], in[2], out[0], out[1], out[2], out[3],
                st->pt.dt, st->pt.pad);
        return BM_OK;
    case MK_GRID: gcd_grid(&st->pg, in[0], out[0]); return BM_OK;
    case MK_STEPE:
    case MK_STEPP: gcd_step(st); return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status mvs_sample(void *state, int side, uint32_t calls,
                            uint64_t *ns)
{
    mvs_state *st = (mvs_state *)state;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status rc =
            side == VS_OURS ? run_ours(st) : run_base(st, st->base_cand);
        if (rc != BM_OK) return rc;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static const char *const mvs_out_names[6][MVS_MAX_OUT] = {
    {"F", "plastic", "tau", "", ""}, {"grid", "", "", "", ""},
    {"x", "v", "C", "F", ""},        {"grid", "", "", "", ""},
    {"x", "v", "C", "F", ""},        {"x", "v", "C", "F", "plastic"},
};

// Every output element against the pure-double reference: all finite,
// rel_l2 within 1e-4 (1e-5 for the grid update, 1e-3 for the multi-substep
// steps, whose float trajectories drift from the double one), and each
// |error| within ten times that of max(1, max |ref|).
static void mvs_verify(const mvs_state *st, float *const o[MVS_MAX_OUT],
                       double *const r[MVS_MAX_OUT], int *pass, char *desc,
                       size_t dsz)
{
    const double tr =
        is_step(st->kind) ? 1e-3 : (st->kind == MK_GRID ? 1e-5 : 1e-4);
    const double ta = 10.0 * tr;
    int ok = 1;
    size_t pos = 0u, n = 0u;
    desc[0] = '\0';
    for (uint32_t k = 0u; k < st->n_out; k++) {
        int p = 0;
        double rel = 0.0, mx = 0.0;
        check_f32(o[k], r[k], st->out_len[k], tr, ta, &p, &rel, &mx);
        ok = ok && p;
        n += st->out_len[k];
        if (pos + 32u < dsz) {
            int w = snprintf(desc + pos, dsz - pos, "%s%s rel=%.1e max=%.1e",
                             k > 0u ? " " : "", mvs_out_names[st->kind][k],
                             rel, mx);
            if (w > 0) {
                pos += (size_t)w < dsz - pos ? (size_t)w : dsz - pos - 1u;
            }
        }
    }
    if (pos + 24u < dsz) {
        snprintf(desc + pos, dsz - pos, " vs f64 (all %zu)", n);
    }
    *pass = ok;
}

// The arrays a check of side (VS_OURS, or a base candidate) reads. A step's
// state is copied first, so that a corrupted check never reaches the state
// the timed calls go on from.
static void mvs_outs(mvs_state *st, int ours, mvs_cand c,
                     float *o[MVS_MAX_OUT])
{
    for (uint32_t k = 0u; k < MVS_MAX_OUT; k++) o[k] = NULL;
    for (uint32_t k = 0u; k < st->n_out; k++) {
        if (is_step(st->kind)) {
            const float *src =
                ours ? (const float *)st->o_in[k].contents
                     : (is_mpsg(c) ? (const float *)(st->par == 0u
                                                         ? st->m_in[k]
                                                         : st->m_alt[k])
                                         .contents
                                   : st->b_in[k]);
            memcpy(st->chk[k], src, st->out_len[k] * sizeof(float));
            o[k] = st->chk[k];
        } else if (ours) {
            o[k] = (float *)st->o_out[k].contents;
        } else {
            o[k] = is_mpsg(c) ? (float *)st->m_out[k].contents : st->b_out[k];
        }
    }
}

// Puts a step's initial state back into the copy side (or c) runs on.
static void mvs_reset(mvs_state *st, int ours, mvs_cand c)
{
    if (!is_step(st->kind)) return;
    for (uint32_t k = 0u; k < st->n_in; k++) {
        float *dst = ours ? (float *)st->o_in[k].contents
                          : (is_mpsg(c) ? (float *)st->m_in[k].contents
                                        : st->b_in[k]);
        memcpy(dst, st->init[k], st->in_len[k] * sizeof(float));
    }
    if (!ours && is_mpsg(c)) st->par = 0u;
}

// Parses request into the kind and its dimensions.
static bm_status mvs_parse(const vs_request *rq, mvs_kind *kind, uint32_t *N,
                           uint32_t *G, uint32_t *S, char *message,
                           size_t message_size)
{
    static const struct {
        const char *name;
        mvs_kind kind;
        int dims;
        const char *form;
    } tab[] = {
        {"mpm.hetero.constitutive.f32", MK_CONS, 1, "N"},
        {"gpu.mpm.p2g.f32", MK_P2G, 2, "NxG"},
        {"mpm.hetero.g2p.f32", MK_G2P, 2, "NxG"},
        {"mpm.hetero.grid_op.f32", MK_GRID, 1, "G"},
        {"gpu.mpm.step_elastic.f32", MK_STEPE, 3, "NxGxS"},
        {"gpu.mpm.step_plastic.f32", MK_STEPP, 3, "NxGxS"},
    };
    int t = -1;
    for (int i = 0; i < 6; i++) {
        if (strcmp(rq->name, tab[i].name) == 0) t = i;
    }
    if (t < 0) {
        snprintf(message, message_size, "unknown mpm case: %s", rq->name);
        return BM_ERR_ARG;
    }
    if (rq->dim_count != tab[t].dims) {
        snprintf(message, message_size, "expected %d dims: %s", tab[t].dims,
                 tab[t].form);
        return BM_ERR_ARG;
    }
    for (int i = 0; i < tab[t].dims; i++) {
        if (rq->dims[i] == 0u || rq->dims[i] > 0xFFFFFFFFull) {
            snprintf(message, message_size, "dims must be in [1, 2^32): %s",
                     tab[t].form);
            return BM_ERR_ARG;
        }
    }
    *kind = tab[t].kind;
    *N = 0u;
    *G = 16u;
    *S = 1u;
    if (*kind == MK_GRID) {
        *G = (uint32_t)rq->dims[0];
    } else {
        *N = (uint32_t)rq->dims[0];
        if (tab[t].dims > 1) *G = (uint32_t)rq->dims[1];
        if (tab[t].dims > 2) *S = (uint32_t)rq->dims[2];
    }
    if ((*kind != MK_GRID && (*N < 1u || *N > BM_MPM_MAX_PARTICLES)) ||
        *G < 16u || *G > 512u || *S < 1u || *S > 64u) {
        snprintf(message, message_size,
                 "1 <= N <= %u, 16 <= G <= 512, 1 <= S <= 64",
                 BM_MPM_MAX_PARTICLES);
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// Material, transfer, and grid-update parameters of the case.
static void mvs_params(mvs_state *st)
{
    const uint32_t G = st->G;
    const float dx = 1.0f / (float)G;
    st->grid = (bm_mpm_grid){G, G, G, dx};
    st->nodes = (size_t)G * G * G;
    const float vol = 0.125f * dx * dx * dx;
    const float mass = (float)(MVS_DENSITY * (double)vol);

    bm_mpm_material snow = {0};
    snow.model = BM_MPM_SNOW;
    snow.mu = 58333.3f;
    snow.lambda = 38888.9f;
    snow.theta_c = 0.025f;
    snow.theta_s = 0.0075f;
    snow.hardening = 10.0f;
    st->pc = (bm_mpm_constitutive_params){snow, 0u, 0u};
    st->pp = (bm_mpm_p2g_params){st->grid, mass, vol, 1e-4f, 0u, 0u};

    memset(&st->pt, 0, sizeof st->pt);
    st->pt.grid = st->grid;
    st->pt.dt = 1e-3f;
    st->pt.pad = MVS_PAD;

    // Colliders: sphere and box centers on cell centers, the sphere's r^2 a
    // quarter-integer multiple of dx^2, box faces on half-cell planes, and a
    // (1, 5, 1) plane through a half-integer lattice level, so no node lies
    // within half a cell of a surface and every inside test is decided the
    // same way in float and double.
    bm_mpm_grid_params *p = &st->pg;
    memset(p, 0, sizeof *p);
    p->grid = st->grid;
    p->dt = 1e-3f;
    p->gravity[1] = -9.8f;
    p->damping = 0.5f;
    p->pad = MVS_PAD;
    p->wall = BM_MPM_BC_FRICTION;
    p->wall_friction = 0.3f;
    p->n_colliders = 3u;
    const double Gd = G, h = 1.0 / Gd;
    bm_mpm_collider *c = p->colliders;
    c[0].kind = BM_MPM_COLLIDER_SPHERE;
    c[0].boundary = BM_MPM_BC_FRICTION;
    c[0].center[0] = (float)((floor(0.3137 * Gd) + 0.5) * h);
    c[0].center[1] = (float)((floor(0.4719 * Gd) + 0.5) * h);
    c[0].center[2] = (float)((floor(0.5281 * Gd) + 0.5) * h);
    const double M = floor(0.5 + 0.1693 * Gd * 0.1693 * Gd);
    c[0].radius = (float)(sqrt(M + 0.25) * h);
    c[0].velocity[0] = 0.4f;
    c[0].friction = 0.5f;
    c[1].kind = BM_MPM_COLLIDER_BOX;
    c[1].boundary = BM_MPM_BC_STICKY;
    c[1].center[0] = (float)((floor(0.7071 * Gd) + 0.5) * h);
    c[1].center[1] = (float)((floor(0.3319 * Gd) + 0.5) * h);
    c[1].center[2] = (float)((floor(0.4127 * Gd) + 0.5) * h);
    c[1].half[0] = (float)(floor(0.5 + 0.1103 * Gd) * h);
    c[1].half[1] = (float)(floor(0.5 + 0.0717 * Gd) * h);
    c[1].half[2] = (float)(floor(0.5 + 0.1291 * Gd) * h);
    c[1].velocity[2] = -0.2f;
    c[2].kind = BM_MPM_COLLIDER_PLANE;
    c[2].boundary = BM_MPM_BC_SLIP;
    const double nl = sqrt(27.0);
    const double lvl = floor(0.5 + (1.0 + 5.0 * 0.2317) * Gd);
    c[2].center[0] = 0.5f;
    c[2].center[1] = (float)(((lvl + 0.5) * h - 1.0) / 5.0);
    c[2].center[2] = 0.5f;
    c[2].normal[0] = (float)(1.0 / nl);
    c[2].normal[1] = (float)(5.0 / nl);
    c[2].normal[2] = (float)(1.0 / nl);

    // Steps: a jelly block (E = 1e4, nu = 0.3) on slip walls, or a sand
    // block (E = 3.5e4, nu = 0.3, phi = 30) on friction walls, falling
    // under gravity.
    bm_mpm_step_params *s = &st->ps;
    memset(s, 0, sizeof *s);
    if (st->kind == MK_STEPE) {
        s->mat.model = BM_MPM_FIXED_COROTATED;
        s->mat.mu = 3846.15f;
        s->mat.lambda = 5769.23f;
    } else {
        s->mat.model = BM_MPM_SAND;
        s->mat.mu = 13461.5f;
        s->mat.lambda = 20192.3f;
        s->mat.friction_deg = 30.0f;
    }
    s->grid_op.grid = st->grid;
    s->grid_op.dt = 1e-4f;
    s->grid_op.gravity[1] = -9.8f;
    s->grid_op.pad = MVS_PAD;
    s->grid_op.wall =
        st->kind == MK_STEPE ? BM_MPM_BC_SLIP : BM_MPM_BC_FRICTION;
    s->grid_op.wall_friction = 0.5f;
    s->p_mass = mass;
    s->p_vol = vol;
    s->n_substeps = st->S;
}

// A block of N particles at 8 per cell, centered, at most G - 12 cells wide.
static void make_block(const mvs_state *st, uint64_t *s, float *x)
{
    const double G = st->G, h = 1.0 / G;
    double L = cbrt((double)st->N / 8.0);
    if (L > G - 2.0 * MVS_PAD - 6.0) L = G - 2.0 * MVS_PAD - 6.0;
    const double lo = (G - L) * 0.5;
    for (size_t p = 0u; p < (size_t)st->N * 3u; p++) {
        x[p] = (float)((lo + L * rng_u01(s)) * h);
    }
}

// Fills the inputs (a step's initial state) with seeded values.
static void mvs_fill(mvs_state *st, uint64_t seed)
{
    uint64_t s = seed;
    float **in = st->b_in;
    const size_t N = st->N;
    switch (st->kind) {
    case MK_CONS:
        for (size_t p = 0u; p < N; p++) {
            double q1[9], q2[9], d[9] = {0}, t[9];
            d_rot(&s, q1);
            d_rot(&s, q2);
            for (int k = 0; k < 3; k++) d[k * 4] = 0.96 + 0.06 * rng_u01(&s);
            d_mul(q1, d, t);
            d_mul_bt(t, q2, t);
            for (int k = 0; k < 9; k++) in[0][p * 9u + k] = (float)t[k];
            in[1][p] = (float)(1.0 + 0.02 * rng_sym(&s));
        }
        break;
    case MK_P2G:
        make_block(st, &s, in[0]);
        for (size_t p = 0u; p < N * 3u; p++) in[1][p] = (float)(0.5 * rng_sym(&s));
        for (size_t p = 0u; p < N * 9u; p++) {
            in[2][p] = (float)rng_sym(&s);
            in[3][p] = (float)(100.0 * rng_sym(&s));
        }
        break;
    case MK_G2P: {
        const uint32_t G = st->G;
        const double h = 1.0 / G, tp = 2.0 * M_PI;
        for (size_t n = 0u; n < st->nodes; n++) {
            const double x = (double)(n % G) * h, y = (double)(n / G % G) * h,
                         z = (double)(n / G / G) * h;
            in[0][n * 4u] = (float)(0.5 * sin(tp * (y + z)) + 0.05 * rng_sym(&s));
            in[0][n * 4u + 1] =
                (float)(0.5 * sin(tp * (z + x)) + 0.05 * rng_sym(&s));
            in[0][n * 4u + 2] =
                (float)(0.5 * sin(tp * (x + y)) + 0.05 * rng_sym(&s));
            in[0][n * 4u + 3] = 1.0f;
        }
        make_block(st, &s, in[1]);
        for (size_t p = 0u; p < N * 9u; p++) {
            in[2][p] = (float)((p % 9u % 4u == 0u ? 1.0 : 0.0) +
                               0.05 * rng_sym(&s));
        }
        break;
    }
    case MK_GRID:
        for (size_t n = 0u; n < st->nodes; n++) {
            float *o = in[0] + n * 4u;
            if (rng_u01(&s) < 0.3) {
                o[0] = o[1] = o[2] = o[3] = 0.0f;
                continue;
            }
            const double m = 0.05 + rng_u01(&s);
            for (int a = 0; a < 3; a++) o[a] = (float)(m * 2.0 * rng_sym(&s));
            o[3] = (float)m;
        }
        break;
    case MK_STEPE:
    case MK_STEPP:
        make_block(st, &s, in[0]);
        for (size_t p = 0u; p < N * 3u; p++) in[1][p] = (float)(0.05 * rng_sym(&s));
        memset(in[2], 0, N * 9u * sizeof(float));
        for (size_t p = 0u; p < N * 9u; p++) {
            in[3][p] = (float)((p % 9u % 4u == 0u ? 1.0 : 0.0) +
                               0.01 * rng_sym(&s));
        }
        if (st->kind == MK_STEPP) memset(in[4], 0, N * sizeof(float));
        break;
    }
}

static double *to_d(const float *a, size_t n)
{
    double *d = (double *)malloc(n * sizeof(double) + 8u);
    if (d == NULL) return NULL;
    for (size_t i = 0u; i < n; i++) d[i] = (double)a[i];
    return d;
}

// The pure-double outputs of the case from its float inputs.
static bm_status mvs_refs(mvs_state *st, double *ref[MVS_MAX_OUT])
{
    float **in = st->b_in;
    const size_t N = st->N;
    double *tmp[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
    bm_status rc = BM_OK;
    switch (st->kind) {
    case MK_CONS: {
        dmat m;
        dmat_init(&m, &st->pc.mat);
        tmp[0] = to_d(in[0], N * 9u);
        tmp[1] = to_d(in[1], N);
        if (tmp[0] == NULL || tmp[1] == NULL) {
            rc = BM_ERR_MEMORY;
            break;
        }
        ref_cons_d(&m, st->N, tmp[0], tmp[1], ref[0], ref[1], ref[2]);
        break;
    }
    case MK_P2G: {
        const size_t len[4] = {N * 3u, N * 3u, N * 9u, N * 9u};
        for (int k = 0; k < 4; k++) {
            tmp[k] = to_d(in[k], len[k]);
            if (tmp[k] == NULL) rc = BM_ERR_MEMORY;
        }
        if (rc != BM_OK) break;
        const double coef = -(double)st->pp.dt * st->pp.p_vol * 4.0 /
                            ((double)st->grid.dx * st->grid.dx);
        ref_p2g_d(st, tmp[0], tmp[1], tmp[2], tmp[3], st->pp.p_mass, coef,
                  ref[0]);
        break;
    }
    case MK_G2P:
        tmp[0] = to_d(in[0], st->nodes * 4u);
        tmp[1] = to_d(in[1], N * 3u);
        tmp[2] = to_d(in[2], N * 9u);
        if (tmp[0] == NULL || tmp[1] == NULL || tmp[2] == NULL) {
            rc = BM_ERR_MEMORY;
            break;
        }
        ref_g2p_d(st, tmp[0], tmp[1], tmp[2], ref[0], ref[1], ref[2], ref[3],
                  st->pt.dt, st->pt.pad);
        break;
    case MK_GRID:
        tmp[0] = to_d(in[0], st->nodes * 4u);
        if (tmp[0] == NULL) {
            rc = BM_ERR_MEMORY;
            break;
        }
        ref_grid_d(st, &st->pg, tmp[0], ref[0]);
        break;
    case MK_STEPE:
    case MK_STEPP: {
        // ref[] holds the state x, v, C, F (and plastic) in place.
        const bm_mpm_step_params *ps = &st->ps;
        const int plast = st->kind == MK_STEPP;
        for (uint32_t k = 0u; k < st->n_in; k++) {
            for (size_t i = 0u; i < st->in_len[k]; i++) {
                ref[k][i] = (double)st->init[k][i];
            }
        }
        tmp[0] = (double *)malloc(N * 9u * sizeof(double) + 8u);
        tmp[1] = (double *)malloc(st->nodes * 4u * sizeof(double) + 8u);
        if (tmp[0] == NULL || tmp[1] == NULL) {
            rc = BM_ERR_MEMORY;
            break;
        }
        dmat m;
        dmat_init(&m, &ps->mat);
        const double coef = -(double)ps->grid_op.dt * ps->p_vol * 4.0 /
                            ((double)st->grid.dx * st->grid.dx);
        for (uint32_t sub = 0u; sub < st->S; sub++) {
            ref_cons_d(&m, st->N, ref[3], plast ? ref[4] : NULL,
                       plast ? ref[3] : NULL, plast ? ref[4] : NULL, tmp[0]);
            ref_p2g_d(st, ref[0], ref[1], ref[2], tmp[0], ps->p_mass, coef,
                      tmp[1]);
            ref_grid_d(st, &ps->grid_op, tmp[1], tmp[1]);
            ref_g2p_d(st, tmp[1], ref[0], ref[3], ref[0], ref[1], ref[2],
                      ref[3], ps->grid_op.dt, ps->grid_op.pad);
        }
        break;
    }
    }
    for (int k = 0; k < 6; k++) free(tmp[k]);
    return rc;
}

static void mvs_work(const mvs_state *st, vs_pair *pair)
{
    const double N = st->N, nodes = (double)st->nodes, S = st->S;
    const double cons_b = N * 29.0 * 4.0, cons_f = N * 700.0;
    const double p2g_b = N * 24.0 * 4.0 + nodes * 16.0;
    const double p2g_f = N * (27.0 * 14.0 + 60.0);
    const double g2p_b = nodes * 16.0 + N * 36.0 * 4.0;
    const double g2p_f = N * (27.0 * 24.0 + 60.0);
    const double grid_b = nodes * 32.0, grid_f = nodes * 60.0;
    switch (st->kind) {
    case MK_CONS:
        pair->bytes = cons_b;
        pair->flops = cons_f;
        break;
    case MK_P2G:
        pair->bytes = p2g_b;
        pair->flops = p2g_f;
        break;
    case MK_G2P:
        pair->bytes = g2p_b;
        pair->flops = g2p_f;
        break;
    case MK_GRID:
        pair->bytes = grid_b;
        pair->flops = grid_f;
        break;
    case MK_STEPE:
    case MK_STEPP: {
        const double cb = st->kind == MK_STEPP ? N * 29.0 * 4.0 : N * 18.0 * 4.0;
        pair->bytes = S * (cb + p2g_b + grid_b + g2p_b);
        pair->flops = S * (cons_f + p2g_f + grid_f + g2p_f);
        break;
    }
    }
}

static double mvs_trial(mvs_state *st, mvs_cand c, uint64_t verify_ns)
{
    if (verify_ns >= 500000000ull) return (double)verify_ns;
    const uint64_t w0 = bm_cpu_now_ns();
    int runs = 0;
    while (runs < 1 ||
           (bm_cpu_now_ns() - w0 < MVS_TRIAL_WARM_NS && runs < 3)) {
        if (run_base(st, c) != BM_OK) return INFINITY;
        runs++;
    }
    double s[MVS_TRIAL_SAMPLES];
    for (int r = 0; r < MVS_TRIAL_SAMPLES; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        if (run_base(st, c) != BM_OK) return INFINITY;
        s[r] = (double)(bm_cpu_now_ns() - t0);
    }
    qsort(s, MVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
    return s[MVS_TRIAL_SAMPLES / 2];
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

// Bytes the case holds, from the buffers it allocates: own is everything but
// MPSGraph (ours, the GCD copy, the double reference, a step's initial state,
// check copy, grid and tau scratch, and the bins); scratch is what building
// the reference adds for a while; mpsg is MPSGraph's buffers plus the
// intermediates it allocates, per particle (node for the grid update) as
// measured from the process's peak footprint on this machine, rounded up.
typedef struct mvs_bytes {
    uint64_t own, scratch, mpsg;
} mvs_bytes;

static mvs_bytes mvs_footprint(mvs_kind kind, uint64_t N, uint64_t nodes,
                               uint64_t in_b, uint64_t out_b)
{
    mvs_bytes b;
    if (!is_step(kind)) {
        static const uint64_t per[4] = {920u, 600u, 1060u, 0u};
        b.own = 2u * in_b + 2u * out_b + 2u * out_b + 4u * N;
        b.scratch = 2u * in_b;
        b.mpsg = in_b + out_b + per[kind] * N + (kind == MK_GRID ? 240u : 0u) *
                                                    nodes;
        return b;
    }
    const uint64_t tau = 36u * N, plast = kind == MK_STEPP;
    b.own = 4u * in_b + tau + 2u * out_b + 4u * N + 32u * nodes;
    b.scratch = 72u * N + 32u * nodes;
    b.mpsg = 2u * in_b + tau * (1u + plast) + 32u * nodes +
             (plast ? 1900u : 1650u) * N + 240u * nodes;
    return b;
}

// Buffers, graphs, and arguments of every MPSGraph stage the case runs.
static bm_status mvs_mpsg_setup(mvs_state *st)
{
    const uint32_t N = st->N;
    const uint64_t nodes = st->nodes;
    MPSShape *s3 = @[ @(N), @3 ], *s9 = @[ @(N), @9 ], *s1 = @[ @(N), @1 ];
    MPSShape *sg = @[ @(nodes), @4 ];
    for (uint32_t i = 0u; i < st->n_in; i++) {
        st->m_in[i] = alloc_shared(st->in_len[i] * sizeof(float));
        if (st->m_in[i] == nil) return BM_ERR_MEMORY;
        memcpy(st->m_in[i].contents, st->b_in[i],
               st->in_len[i] * sizeof(float));
    }
    id<MTLBuffer> __strong *mi = st->m_in, *mo = st->m_out;
    const float coef_p2g = -st->pp.dt * st->pp.p_vol * 4.0f /
                           (st->grid.dx * st->grid.dx);
    if (!is_step(st->kind)) {
        for (uint32_t i = 0u; i < st->n_out; i++) {
            st->m_out[i] = alloc_shared(st->out_len[i] * sizeof(float));
            if (st->m_out[i] == nil) return BM_ERR_MEMORY;
        }
    }
    switch (st->kind) {
    case MK_CONS: {
        mvs_stage *t = &st->stg[ST_CONS];
        build_cons(&t->bun, N, &st->pc.mat);
        bundle_args(&t->bun, @[ td(mi[0], s9), td(mi[1], s1) ],
                    @[ td(mo[0], s9), td(mo[1], s1), td(mo[2], s9) ],
                    &t->args[0]);
        t->used = 1;
        return BM_OK;
    }
    case MK_P2G: {
        mvs_stage *t = &st->stg[ST_P2G];
        build_p2g(&t->bun, N, &st->grid, st->pp.p_mass, coef_p2g);
        bundle_args(&t->bun,
                    @[
                        td(mi[0], s3), td(mi[1], s3), td(mi[2], s9),
                        td(mi[3], s9)
                    ],
                    @[ td(mo[0], sg) ], &t->args[0]);
        t->used = 1;
        return BM_OK;
    }
    case MK_G2P: {
        mvs_stage *t = &st->stg[ST_G2P];
        build_g2p(&t->bun, N, &st->grid, st->pt.dt, st->pt.pad);
        bundle_args(&t->bun, @[ td(mi[0], sg), td(mi[1], s3), td(mi[2], s9) ],
                    @[
                        td(mo[0], s3), td(mo[1], s3), td(mo[2], s9),
                        td(mo[3], s9)
                    ],
                    &t->args[0]);
        t->used = 1;
        return BM_OK;
    }
    case MK_GRID: {
        mvs_stage *t = &st->stg[ST_GRID];
        build_grid(&t->bun, &st->pg);
        bundle_args(&t->bun, @[ td(mi[0], sg) ], @[ td(mo[0], sg) ],
                    &t->args[0]);
        t->used = 1;
        return BM_OK;
    }
    case MK_STEPE:
    case MK_STEPP: break;
    }
    const bm_mpm_step_params *ps = &st->ps;
    const int plast = st->kind == MK_STEPP;
    for (uint32_t i = 0u; i < st->n_in; i++) {
        st->m_alt[i] = alloc_shared(st->in_len[i] * sizeof(float));
        if (st->m_alt[i] == nil) return BM_ERR_MEMORY;
    }
    st->m_tau = alloc_shared((size_t)N * 36u);
    st->m_ft = alloc_shared(plast ? (size_t)N * 36u : 64u);
    st->m_grid = alloc_shared(nodes * 16u);
    st->m_grid2 = alloc_shared(nodes * 16u);
    if (st->m_tau == nil || st->m_ft == nil || st->m_grid == nil ||
        st->m_grid2 == nil) {
        return BM_ERR_MEMORY;
    }
    const float coef = -ps->grid_op.dt * ps->p_vol * 4.0f /
                       (st->grid.dx * st->grid.dx);
    build_cons(&st->stg[ST_CONS].bun, N, &ps->mat);
    build_p2g(&st->stg[ST_P2G].bun, N, &st->grid, ps->p_mass, coef);
    build_grid(&st->stg[ST_GRID].bun, &ps->grid_op);
    build_g2p(&st->stg[ST_G2P].bun, N, &st->grid, ps->grid_op.dt,
              ps->grid_op.pad);
    MPSShape *shp[MVS_MAX_IN] = {s3, s3, s9, s9, s1};
    for (uint32_t par = 0u; par < 2u; par++) {
        id<MTLBuffer> __strong *cur = par == 0u ? st->m_in : st->m_alt;
        id<MTLBuffer> __strong *nxt = par == 0u ? st->m_alt : st->m_in;
        NSMutableArray<MPSGraphTensorData *> *ci = [NSMutableArray array];
        NSMutableArray<MPSGraphTensorData *> *co = [NSMutableArray array];
        [ci addObject:td(cur[3], s9)];
        if (plast) {
            [ci addObject:td(cur[4], s1)];
            [co addObject:td(st->m_ft, s9)];
            [co addObject:td(nxt[4], s1)];
        }
        [co addObject:td(st->m_tau, s9)];
        bundle_args(&st->stg[ST_CONS].bun, ci, co, &st->stg[ST_CONS].args[par]);
        bundle_args(&st->stg[ST_P2G].bun,
                    @[
                        td(cur[0], shp[0]), td(cur[1], shp[1]),
                        td(cur[2], shp[2]), td(st->m_tau, s9)
                    ],
                    @[ td(st->m_grid, sg) ], &st->stg[ST_P2G].args[par]);
        bundle_args(&st->stg[ST_GRID].bun, @[ td(st->m_grid, sg) ],
                    @[ td(st->m_grid2, sg) ], &st->stg[ST_GRID].args[par]);
        bundle_args(&st->stg[ST_G2P].bun,
                    @[
                        td(st->m_grid2, sg), td(cur[0], s3),
                        td(plast ? st->m_ft : cur[3], s9)
                    ],
                    @[
                        td(nxt[0], s3), td(nxt[1], s3), td(nxt[2], s9),
                        td(nxt[3], s9)
                    ],
                    &st->stg[ST_G2P].args[par]);
    }
    for (uint32_t k = 0u; k < MVS_STAGES; k++) st->stg[k].used = 1;
    st->par = 0u;
    return BM_OK;
}

bm_status vs_mpm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size)
{
    if (request == NULL || pair == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        bm_status ms = mvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        mvs_kind kind;
        uint32_t N = 0u, G = 16u, S = 1u;
        ms = mvs_parse(request, &kind, &N, &G, &S, message, message_size);
        if (ms != BM_OK) return ms;
        const size_t nodes = (size_t)G * G * G;
        size_t in_len[MVS_MAX_IN] = {0}, out_len[MVS_MAX_OUT] = {0};
        uint32_t n_in = 0u, n_out = 0u;
        switch (kind) {
        case MK_CONS:
            n_in = 2u;
            n_out = 3u;
            in_len[0] = out_len[0] = out_len[2] = (size_t)N * 9u;
            in_len[1] = out_len[1] = N;
            break;
        case MK_P2G:
            n_in = 4u;
            n_out = 1u;
            in_len[0] = in_len[1] = (size_t)N * 3u;
            in_len[2] = in_len[3] = (size_t)N * 9u;
            out_len[0] = nodes * 4u;
            break;
        case MK_G2P:
            n_in = 3u;
            n_out = 4u;
            in_len[0] = nodes * 4u;
            in_len[1] = out_len[0] = out_len[1] = (size_t)N * 3u;
            in_len[2] = out_len[2] = out_len[3] = (size_t)N * 9u;
            break;
        case MK_GRID:
            n_in = n_out = 1u;
            in_len[0] = out_len[0] = nodes * 4u;
            break;
        case MK_STEPE:
        case MK_STEPP:
            n_in = n_out = kind == MK_STEPP ? 5u : 4u;
            in_len[0] = in_len[1] = (size_t)N * 3u;
            in_len[2] = in_len[3] = (size_t)N * 9u;
            in_len[4] = N;
            memcpy(out_len, in_len, sizeof out_len);
            break;
        }

        // Working-set guard before any allocation: MPSGraph runs only when
        // the whole case still fits under the cap with it.
        uint64_t in_b = 0u, out_b = 0u;
        for (uint32_t i = 0u; i < n_in; i++) in_b += in_len[i] * 4u;
        for (uint32_t i = 0u; i < n_out; i++) out_b += out_len[i] * 4u;
        const mvs_bytes fp = mvs_footprint(kind, N, nodes, in_b, out_b);
        const uint64_t base = fp.own + MVS_OVERHEAD;
        const uint64_t est = base + fp.scratch;
        const int use_mpsg = base + fp.mpsg <= MVS_MAX_RAM;
        if (est > MVS_MAX_RAM) {
            snprintf(message, message_size,
                     "estimated working set %.2f GiB exceeds the 6 GiB cap",
                     (double)est / (double)(1ull << 30));
            return BM_ERR_RANGE;
        }

        mvs_state *st = (mvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;
        st->N = N;
        st->G = G;
        st->S = S;
        st->n_in = n_in;
        st->n_out = n_out;
        memcpy(st->in_len, in_len, sizeof in_len);
        memcpy(st->out_len, out_len, sizeof out_len);
        atomic_init(&st->slab_next, 0u);
        mvs_params(st);

        int ok = 1;
        for (uint32_t i = 0u; i < n_in; i++) {
            st->b_in[i] = (float *)malloc(in_len[i] * sizeof(float) + 4u);
            st->o_in[i] = alloc_shared(in_len[i] * sizeof(float));
            ok = ok && st->b_in[i] != NULL && st->o_in[i] != nil;
            if (is_step(kind)) {
                st->init[i] = (float *)malloc(in_len[i] * sizeof(float) + 4u);
                ok = ok && st->init[i] != NULL;
            }
        }
        for (uint32_t i = 0u; i < n_out; i++) {
            if (is_step(kind)) {
                st->chk[i] = (float *)malloc(out_len[i] * sizeof(float) + 4u);
                ok = ok && st->chk[i] != NULL;
            } else {
                st->b_out[i] = (float *)malloc(out_len[i] * sizeof(float) + 4u);
                st->o_out[i] = alloc_shared(out_len[i] * sizeof(float));
                ok = ok && st->b_out[i] != NULL && st->o_out[i] != nil;
            }
        }
        st->bins.nzb = G - 2u;
        st->bins.cnt =
            (uint32_t *)malloc((size_t)MVS_THREADS * G * sizeof(uint32_t));
        st->bins.off = (uint32_t *)malloc(((size_t)G + 1u) * sizeof(uint32_t));
        st->bins.idx = (uint32_t *)malloc((size_t)N * sizeof(uint32_t) + 4u);
        ok = ok && st->bins.cnt != NULL && st->bins.off != NULL &&
             st->bins.idx != NULL;
        if (kind == MK_CONS) {
            st->lp_work = (float *)malloc((size_t)MVS_THREADS * MVS_LWORK *
                                          sizeof(float));
            ok = ok && st->lp_work != NULL;
        }
        if (is_step(kind)) {
            st->o_grid = alloc_shared(nodes * 16u);
            st->b_grid = (float *)malloc(nodes * 16u);
            st->b_tau = (float *)malloc((size_t)N * 36u + 4u);
            ok = ok && st->o_grid != nil && st->b_grid != NULL &&
                 st->b_tau != NULL;
        }
        if (!ok) {
            mvs_release(st);
            snprintf(message, message_size, "buffer allocation failed");
            return BM_ERR_MEMORY;
        }
        const bm_mpm_mode mode = (kind == MK_CONS || kind == MK_G2P ||
                                  kind == MK_GRID)
                                     ? BM_MPM_HETERO
                                     : BM_MPM_GPU;
        ms = bm_gpu_mpm_create(BR(g_mvs_dev), BR(g_mvs_q), mode, &st->eng,
                               message, message_size);
        if (ms != BM_OK) {
            mvs_release(st);
            return ms;
        }

        const uint64_t seed = MVS_SEED * 0x9E3779B97F4A7C15ull ^
                              ((uint64_t)kind << 56) ^ ((uint64_t)N << 20) ^
                              ((uint64_t)G << 8) ^ S;
        mvs_fill(st, seed);
        for (uint32_t i = 0u; i < n_in; i++) {
            if (is_step(kind)) {
                memcpy(st->init[i], st->b_in[i], in_len[i] * sizeof(float));
            }
            memcpy(st->o_in[i].contents, st->b_in[i],
                   in_len[i] * sizeof(float));
        }
        double *ref[MVS_MAX_OUT] = {NULL, NULL, NULL, NULL, NULL};
        for (uint32_t k = 0u; k < n_out; k++) {
            ref[k] = (double *)malloc(out_len[k] * sizeof(double) + 8u);
            if (ref[k] == NULL) ms = BM_ERR_MEMORY;
        }
        if (ms == BM_OK) ms = mvs_refs(st, ref);
        if (ms != BM_OK) {
            for (uint32_t k = 0u; k < MVS_MAX_OUT; k++) free(ref[k]);
            mvs_release(st);
            snprintf(message, message_size, "reference allocation failed");
            return ms;
        }

        ms = run_ours(st);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed: %s",
                     bm_status_str(ms));
            for (uint32_t k = 0u; k < MVS_MAX_OUT; k++) free(ref[k]);
            mvs_release(st);
            return ms;
        }
        float *oo[MVS_MAX_OUT];
        mvs_outs(st, 1, MC_GCD, oo);
        if (request->corrupt == VS_OURS) oo[0][0] = NAN;
        mvs_verify(st, oo, ref, &pair->check_pass[VS_OURS],
                   pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        if (use_mpsg) {
            ms = mvs_mpsg_setup(st);
            st->has_mpsg = ms == BM_OK;
            if (ms != BM_OK) {
                for (uint32_t k = 0u; k < MVS_MAX_OUT; k++) free(ref[k]);
                mvs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return ms;
            }
        }

        mvs_cand cands[MVS_MAX_CANDS];
        int nc = 0;
        cands[nc++] = MC_GCD;
        if (kind == MK_CONS) cands[nc++] = MC_LAPACK;
        if (st->has_mpsg) {
            cands[nc++] = MC_MPSG_L1;
            cands[nc++] = MC_MPSG_L0;
            cands[nc++] = MC_MPSG_EX_L1;
            cands[nc++] = MC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const mvs_cand c = cands[ci];
            mvs_reset(st, 0, c);
            const uint64_t v0 = bm_cpu_now_ns();
            const bm_status bs = run_base(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                float *bo[MVS_MAX_OUT];
                mvs_outs(st, 0, c, bo);
                if (request->corrupt == VS_BASE) bo[0][0] = NAN;
                mvs_verify(st, bo, ref, &c_pass, c_chk, sizeof c_chk);
            }
            double med = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                med = mvs_trial(st, c, verify_ns);
            }
            trials_add(pair, &tpos, mvs_cand_name(c), med);
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }
        if (!use_mpsg) trials_add(pair, &tpos, "mpsg.skip.mem", INFINITY);
        for (uint32_t k = 0u; k < MVS_MAX_OUT; k++) free(ref[k]);

        st->base_cand = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 mvs_cand_name(st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);
        mvs_work(st, pair);
        pair->calls = 1u;
        pair->state = st;
        pair->sample = mvs_sample;
        pair->release = mvs_release;
        return BM_OK;
    }
}
