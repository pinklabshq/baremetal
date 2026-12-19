// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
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

#include <baremetal/circuit.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_THREADS 10u
#define CVS_MAX_RAM_BYTES (6ull << 30)
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_DEV_TILE (1u << 19)
#define CVS_VFORCE_STRIP 2048u
#define CVS_CHECK_CKTS 64u
#define CVS_CHECK_DEVS 4096u
#define CVS_PI 3.14159265358979323846
#define CVS_SQRT2 1.41421356237309504880

typedef enum cvs_kind {
    CK_DEV_EVAL = 0,
    CK_DC_HETERO = 1,
    CK_TRANSIENT = 2,
    CK_AC_SWEEP = 3,
    CK_PDN_SOLVE = 4,
    CK_DC_GPU = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_GCD = 0,
    CC_VFORCE = 1,
    CC_VDSP = 2,
    CC_LAPACK = 3,
    CC_SPARSE_CG = 4,
    CC_MPSG_EX_L1 = 5,
    CC_MPSG_EX_L0 = 6,
    CC_MPSG_L1 = 7,
    CC_MPSG_L0 = 8,
} cvs_cand;

static id<MTLDevice> g_cvs_dev;
static id<MTLCommandQueue> g_cvs_q;
static id<MTLSharedEvent> g_cvs_ev;
static uint64_t g_cvs_sig;

static bm_status cvs_open_metal(char *message, size_t message_size)
{
    if (g_cvs_dev != nil) return BM_OK;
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
    g_cvs_dev = dev;
    g_cvs_q = q;
    g_cvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg(cvs_cand c)
{
    return c >= CC_MPSG_EX_L1 && c <= CC_MPSG_L0;
}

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

static inline double rng_range(uint64_t *s, double lo, double hi)
{
    return lo + (hi - lo) * rng_u01(s);
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double shown_4g(double ns)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> alloc_shared(size_t bytes)
{
    return [g_cvs_dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_cvs_sig;
    [mcb encodeSignalEvent:g_cvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_cvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > CVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline size_t part_lo(size_t total, size_t tid)
{
    return (total * tid) / CVS_THREADS;
}

#define CVS_PAR(...)                                                           \
    dispatch_apply(CVS_THREADS,                                                \
                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),     \
                   ^(size_t tid_) __VA_ARGS__)

typedef struct cvs_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feeds;
    NSArray<MPSGraphTensor *> *targets;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} cvs_bundle;

typedef struct cvs_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *l1_in;
    NSArray<MPSGraphTensorData *> *l1_out;
    NSArray<MPSGraphTensorData *> *l0_in;
    NSArray<MPSGraphTensorData *> *l0_out;
} cvs_args;

static void bundle_compile(cvs_bundle *b, MPSGraph *g,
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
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

static void bundle_args(const cvs_bundle *b, NSArray<MPSGraphTensorData *> *in,
                        NSArray<MPSGraphTensorData *> *out, cvs_args *a)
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

static bm_status bundle_encode(MPSCommandBuffer *mcb, const cvs_bundle *b,
                               const cvs_args *a, cvs_cand c)
{
    switch (c) {
    case CC_MPSG_L1:
        [b->g encodeToCommandBuffer:mcb
                               feeds:a->feeds
                    targetOperations:nil
                   resultsDictionary:a->results
                 executionDescriptor:b->ed_l1];
        return BM_OK;
    case CC_MPSG_L0:
        [b->g encodeToCommandBuffer:mcb
                               feeds:a->feeds
                    targetOperations:nil
                   resultsDictionary:a->results
                 executionDescriptor:b->ed_l0];
        return BM_OK;
    case CC_MPSG_EX_L1:
        if (b->ex_l1 == nil || a->l1_in == nil || a->l1_out == nil) {
            return BM_ERR_UNSUPPORTED;
        }
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->l1_in
                           resultsArray:a->l1_out
                    executionDescriptor:nil];
        return BM_OK;
    case CC_MPSG_EX_L0:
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

// ---------------------------------------------------------------------------
// Pure-double independent reference physics & compact models
// ---------------------------------------------------------------------------

static inline void d_diode_exp_lin(double v, double isat, double nvt,
                                   double vmax, double *i_out, double *g_out)
{
    const double xlim = fmin(vmax / nvt, 60.0);
    const double x = v / nvt;
    if (x <= -60.0) {
        *i_out = -isat;
        *g_out = 0.0;
    } else if (x <= xlim) {
        const double ex = exp(x);
        *i_out = isat * expm1(x);
        *g_out = (isat / nvt) * ex;
    } else {
        const double ex = exp(xlim);
        *i_out = isat * (ex * (1.0 + (x - xlim)) - 1.0);
        *g_out = (isat / nvt) * ex;
    }
}

static inline double d_diode_cap(double vd, double cj0, double vj, double mj)
{
    if (cj0 <= 0.0) return 0.0;
    const double u = vd / vj;
    if (u <= 0.5) return cj0 * pow(1.0 - u, -mj);
    const double f1 = pow(0.5, -(1.0 + mj));
    return cj0 * f1 * (0.5 * (1.0 - mj) + mj * u);
}

static inline void d_ekv_q(double x, double *q, double *sig)
{
    if (x > 35.0) {
        *q = x;
        *sig = 1.0;
    } else if (x < -35.0) {
        const double e = (x < -100.0) ? 0.0 : exp(x);
        *q = e;
        *sig = e;
    } else {
        const double e = exp(x);
        *q = log1p(e);
        *sig = e / (1.0 + e);
    }
}

static void ref_eval_device_d(uint32_t kind, const float *v_f, const float *p_f,
                              double out[8])
{
    for (int k = 0; k < 8; k++) out[k] = 0.0;
    if (kind == BM_CIRCUIT_DEV_DIODE) {
        const double vd = (double)v_f[0];
        const double isat = (double)p_f[0], nvt = (double)p_f[1];
        const double gmin = (double)p_f[2], vmax = (double)p_f[3];
        const double cj0 = (double)p_f[4], vj = (double)p_f[5];
        const double mj = (double)p_f[6], tau = (double)p_f[7];
        double ie = 0.0, ge = 0.0;
        d_diode_exp_lin(vd, isat, nvt, vmax, &ie, &ge);
        out[0] = ie + gmin * vd;
        out[1] = ge + gmin;
        out[2] = d_diode_cap(vd, cj0, vj, mj) + tau * out[1];
        out[3] = vd;
        return;
    }
    if (kind == BM_CIRCUIT_DEV_NMOS || kind == BM_CIRCUIT_DEV_PMOS) {
        const double s = (kind == BM_CIRCUIT_DEV_NMOS) ? 1.0 : -1.0;
        const double kp = (double)p_f[0], vth0 = (double)p_f[1];
        const double lam = (double)p_f[2], gam = (double)p_f[3];
        const double phi2 = (double)p_f[4], usub = (double)p_f[5];
        const double cox = (double)p_f[6], gmin = (double)p_f[7];
        const double vgs = s * ((double)v_f[0] - (double)v_f[2]);
        const double vds = s * ((double)v_f[1] - (double)v_f[2]);
        const double vbs = s * ((double)v_f[3] - (double)v_f[2]);
        const double cb = 0.1 * phi2, ub = phi2 - vbs;
        const double rb = hypot(ub, cb);
        const double sb =
            ub >= 0.0 ? 0.5 * (ub + rb) : 0.5 * cb * cb / (rb - ub);
        const double dsb = 0.5 * (1.0 + ub / rb);
        const double rb0 = hypot(phi2, cb);
        const double sb0 = 0.5 * (phi2 + rb0);
        const double sqb = sqrt(sb), sqb0 = sqrt(sb0);
        const double vth = vth0 + gam * (sqb - sqb0);
        const double dvth = -gam * dsb / (2.0 * sqb);
        const double inv2u = 0.5 / usub;
        double qf = 0.0, sf = 0.0, qr = 0.0, sr = 0.0;
        d_ekv_q((vgs - vth) * inv2u, &qf, &sf);
        d_ekv_q((vgs - vds - vth) * inv2u, &qr, &sr);
        const double dif = 2.0 * qf * sf, dir = 2.0 * qr * sr;
        const double dc = 0.01, rc = hypot(vds, dc);
        const double clm = 1.0 + lam * (rc - dc);
        const double dclm = lam * (vds / rc);
        const double ispec = 2.0 * kp * usub * usub, scg = kp * usub;
        const double id_diff = qf * qf - qr * qr;
        const double gm = scg * (dif - dir) * clm;
        const double gds = scg * dir * clm + ispec * id_diff * dclm + gmin;
        const double u2 = 2.0 * usub, a = u2 * qf, b = u2 * qr, ab = a + b;
        const double ab2 = ab * ab, wch = ab2 / (ab2 + u2 * u2);
        const double ra = ab > 1e-30 ? a / ab : 0.5;
        const double rbm = ab > 1e-30 ? b / ab : 0.5;
        out[0] = s * (ispec * id_diff * clm + gmin * vds);
        out[1] = gm;
        out[2] = gds;
        out[3] = -gm * dvth;
        out[4] = wch * (2.0 / 3.0) * cox * (1.0 - rbm * rbm);
        out[5] = wch * (2.0 / 3.0) * cox * (1.0 - ra * ra);
        out[6] = (1.0 - wch) * cox;
        out[7] = vth;
        return;
    }
    const double s = (kind == BM_CIRCUIT_DEV_NPN) ? 1.0 : -1.0;
    const double isat = (double)p_f[0], bf = (double)p_f[1];
    const double br = (double)p_f[2], nvt = (double)p_f[3];
    const double vaf = (double)p_f[4], vmax = (double)p_f[5];
    const double gmin = (double)p_f[6], cje = (double)p_f[7];
    const double vbe = s * ((double)v_f[1] - (double)v_f[2]);
    const double vbc = s * ((double)v_f[1] - (double)v_f[0]);
    const double vce = vbe - vbc;
    double i_f = 0.0, g_f = 0.0, i_r = 0.0, g_r = 0.0;
    d_diode_exp_lin(vbe, isat, nvt, vmax, &i_f, &g_f);
    d_diode_exp_lin(vbc, isat, nvt, vmax, &i_r, &g_r);
    double early = 1.0, dearly = 0.0;
    if (vaf > 0.0) {
        const double t = (1.0 + vce / vaf) - 0.25;
        const double r = hypot(t, 0.1);
        early = 0.25 + (t >= 0.0 ? 0.5 * (t + r) : 0.005 / (r - t));
        dearly = 0.5 * (1.0 + t / r) / vaf;
    }
    const double inv_bf = 1.0 / bf, inv_br = 1.0 / br;
    const double ic = s * ((i_f - i_r) * early - i_r * inv_br - gmin * vbc);
    const double ib = s * (i_f * inv_bf + i_r * inv_br + gmin * (vbe + vbc));
    out[0] = ic;
    out[1] = ib;
    out[2] = g_f * inv_bf + g_r * inv_br + 2.0 * gmin;
    out[3] = (g_f - g_r) * early - g_r * inv_br - gmin;
    out[4] = g_r * early + (i_f - i_r) * dearly + g_r * inv_br + gmin;
    out[5] = g_r * inv_br + gmin;
    out[6] = -(ic + ib);
    out[7] = cje > 0.0 ? d_diode_cap(vbe, cje, 0.7, 1.0 / 3.0) : 0.0;
}

static int ref_solve_lu_d(double *A, double *b, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        double mx = fabs(A[(size_t)k * n + k]);
        for (uint32_t r = k + 1u; r < n; r++) {
            const double v = fabs(A[(size_t)r * n + k]);
            if (v > mx) {
                mx = v;
                piv = r;
            }
        }
        if (mx < 1e-30 || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = k; c < n; c++) {
                const double t = A[(size_t)k * n + c];
                A[(size_t)k * n + c] = A[(size_t)piv * n + c];
                A[(size_t)piv * n + c] = t;
            }
            const double tb = b[k];
            b[k] = b[piv];
            b[piv] = tb;
        }
        const double inv_p = 1.0 / A[(size_t)k * n + k];
        for (uint32_t r = k + 1u; r < n; r++) {
            const double m = A[(size_t)r * n + k] * inv_p;
            for (uint32_t c = k + 1u; c < n; c++) {
                A[(size_t)r * n + c] -= m * A[(size_t)k * n + c];
            }
            b[r] -= m * b[k];
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        double s = b[r];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) {
            s -= A[(size_t)r * n + c] * b[c];
        }
        b[r] = s / A[(size_t)r * n + (uint32_t)r];
    }
    return 1;
}

static int ref_solve_clu_d(double *Ar, double *Ai, double *br, double *bi,
                           uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        double mx = hypot(Ar[(size_t)k * n + k], Ai[(size_t)k * n + k]);
        for (uint32_t r = k + 1u; r < n; r++) {
            const double v = hypot(Ar[(size_t)r * n + k], Ai[(size_t)r * n + k]);
            if (v > mx) {
                mx = v;
                piv = r;
            }
        }
        if (mx < 1e-30 || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = k; c < n; c++) {
                double t = Ar[(size_t)k * n + c];
                Ar[(size_t)k * n + c] = Ar[(size_t)piv * n + c];
                Ar[(size_t)piv * n + c] = t;
                t = Ai[(size_t)k * n + c];
                Ai[(size_t)k * n + c] = Ai[(size_t)piv * n + c];
                Ai[(size_t)piv * n + c] = t;
            }
            double tb = br[k];
            br[k] = br[piv];
            br[piv] = tb;
            tb = bi[k];
            bi[k] = bi[piv];
            bi[piv] = tb;
        }
        const double pr = Ar[(size_t)k * n + k], pi = Ai[(size_t)k * n + k];
        const double den = pr * pr + pi * pi;
        const double ir = pr / den, ii = -pi / den;
        for (uint32_t r = k + 1u; r < n; r++) {
            const double ar = Ar[(size_t)r * n + k], ai = Ai[(size_t)r * n + k];
            const double mr = ar * ir - ai * ii;
            const double mi = ar * ii + ai * ir;
            for (uint32_t c = k + 1u; c < n; c++) {
                const double ur = Ar[(size_t)k * n + c];
                const double ui = Ai[(size_t)k * n + c];
                Ar[(size_t)r * n + c] -= mr * ur - mi * ui;
                Ai[(size_t)r * n + c] -= mr * ui + mi * ur;
            }
            br[r] -= mr * br[k] - mi * bi[k];
            bi[r] -= mr * bi[k] + mi * br[k];
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        double sr = br[r], si = bi[r];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) {
            const double ur = Ar[(size_t)r * n + c];
            const double ui = Ai[(size_t)r * n + c];
            sr -= ur * br[c] - ui * bi[c];
            si -= ur * bi[c] + ui * br[c];
        }
        const double pr = Ar[(size_t)r * n + (uint32_t)r];
        const double pi = Ai[(size_t)r * n + (uint32_t)r];
        const double den = pr * pr + pi * pi;
        br[r] = (sr * pr + si * pi) / den;
        bi[r] = (si * pr - sr * pi) / den;
    }
    return 1;
}

static void ref_stamp_nl_d(uint32_t n_mna, uint32_t n_nl,
                           const bm_circuit_nl_topo *topo, const float *nlp,
                           const double *v, double *J, double *f)
{
    for (uint32_t d = 0u; d < n_nl; d++) {
        const bm_circuit_nl_topo t = topo[d];
        const float *par = nlp + (size_t)d * 8u;
        const double v0 = t.n0 >= 0 ? v[t.n0] : 0.0;
        const double v1 = t.n1 >= 0 ? v[t.n1] : 0.0;
        const double v2 = t.n2 >= 0 ? v[t.n2] : 0.0;
        const double v3 = t.n3 >= 0 ? v[t.n3] : 0.0;
        float tv[4];
        double out[8];
        if (t.type == BM_CIRCUIT_DEV_DIODE) {
            tv[0] = (float)(v0 - v1);
            tv[1] = tv[2] = tv[3] = 0.0f;
            ref_eval_device_d(t.type, tv, par, out);
            const double id = out[0], gd = out[1];
            if (t.n0 >= 0) f[t.n0] += id;
            if (t.n1 >= 0) f[t.n1] -= id;
            if (J != NULL) {
                if (t.n0 >= 0) J[(size_t)t.n0 * n_mna + (size_t)t.n0] += gd;
                if (t.n1 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n1] += gd;
                if (t.n0 >= 0 && t.n1 >= 0) {
                    J[(size_t)t.n0 * n_mna + (size_t)t.n1] -= gd;
                    J[(size_t)t.n1 * n_mna + (size_t)t.n0] -= gd;
                }
            }
        } else if (t.type == BM_CIRCUIT_DEV_NMOS ||
                   t.type == BM_CIRCUIT_DEV_PMOS) {
            tv[0] = (float)v0;
            tv[1] = (float)v1;
            tv[2] = (float)v2;
            tv[3] = (float)v3;
            ref_eval_device_d(t.type, tv, par, out);
            const double id = out[0], gm = out[1], gds = out[2], gmb = out[3];
            if (t.n1 >= 0) f[t.n1] += id;
            if (t.n2 >= 0) f[t.n2] -= id;
            if (J != NULL) {
                const double gs = -(gm + gds + gmb);
                if (t.n1 >= 0) {
                    if (t.n0 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n0] += gm;
                    J[(size_t)t.n1 * n_mna + (size_t)t.n1] += gds;
                    if (t.n2 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n2] += gs;
                    if (t.n3 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n3] += gmb;
                }
                if (t.n2 >= 0) {
                    if (t.n0 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n0] -= gm;
                    if (t.n1 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n1] -= gds;
                    J[(size_t)t.n2 * n_mna + (size_t)t.n2] -= gs;
                    if (t.n3 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n3] -= gmb;
                }
            }
        } else {
            tv[0] = (float)v0;
            tv[1] = (float)v1;
            tv[2] = (float)v2;
            tv[3] = 0.0f;
            ref_eval_device_d(t.type, tv, par, out);
            const double ic = out[0], ib = out[1], gpi = out[2], gm = out[3];
            const double go = out[4], gmu = out[5], ie = out[6];
            if (t.n0 >= 0) f[t.n0] += ic;
            if (t.n1 >= 0) f[t.n1] += ib;
            if (t.n2 >= 0) f[t.n2] += ie;
            if (J != NULL) {
                if (t.n0 >= 0) {
                    J[(size_t)t.n0 * n_mna + (size_t)t.n0] += go;
                    if (t.n1 >= 0) J[(size_t)t.n0 * n_mna + (size_t)t.n1] += gm;
                    if (t.n2 >= 0)
                        J[(size_t)t.n0 * n_mna + (size_t)t.n2] -= (gm + go);
                }
                if (t.n1 >= 0) {
                    if (t.n0 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n0] -= gmu;
                    J[(size_t)t.n1 * n_mna + (size_t)t.n1] += gpi;
                    if (t.n2 >= 0)
                        J[(size_t)t.n1 * n_mna + (size_t)t.n2] -= (gpi - gmu);
                }
                if (t.n2 >= 0) {
                    if (t.n0 >= 0)
                        J[(size_t)t.n2 * n_mna + (size_t)t.n0] -= (go - gmu);
                    if (t.n1 >= 0)
                        J[(size_t)t.n2 * n_mna + (size_t)t.n1] -= (gm + gpi);
                    J[(size_t)t.n2 * n_mna + (size_t)t.n2] +=
                        (gm + go + gpi - gmu);
                }
            }
        }
    }
}

static double ref_dc_kcl_inf(uint32_t n_mna, uint32_t n_nl, const float *G,
                             const float *Isrc, const bm_circuit_nl_topo *topo,
                             const float *nlp, const float *v_f32)
{
    double v[BM_CIRCUIT_MAX_MNA], f[BM_CIRCUIT_MAX_MNA];
    for (uint32_t r = 0u; r < n_mna; r++) v[r] = (double)v_f32[r];
    for (uint32_t r = 0u; r < n_mna; r++) {
        double s = -(double)Isrc[r];
        for (uint32_t c = 0u; c < n_mna; c++) {
            s += (double)G[(size_t)r * n_mna + c] * v[c];
        }
        f[r] = s;
    }
    ref_stamp_nl_d(n_mna, n_nl, topo, nlp, v, NULL, f);
    double mx = 0.0;
    for (uint32_t r = 0u; r < n_mna; r++) {
        const double a = fabs(f[r]);
        if (a > mx) mx = a;
    }
    return mx;
}

static void ref_dc_solve_one_d(uint32_t n_mna, uint32_t n_nl, const float *G,
                               const float *Isrc,
                               const bm_circuit_nl_topo *topo,
                               const float *nlp, const float *v_init,
                               double *v_out)
{
    double v[BM_CIRCUIT_MAX_MNA], f[BM_CIRCUIT_MAX_MNA], dv[BM_CIRCUIT_MAX_MNA];
    double J[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    for (uint32_t r = 0u; r < n_mna; r++) {
        v[r] = v_init ? (double)v_init[r] : 0.0;
    }
    for (uint32_t it = 0u; it < 50u; it++) {
        for (uint32_t r = 0u; r < n_mna; r++) {
            double s = -(double)Isrc[r];
            for (uint32_t c = 0u; c < n_mna; c++) {
                const double g = (double)G[(size_t)r * n_mna + c];
                J[(size_t)r * n_mna + c] = g;
                s += g * v[c];
            }
            f[r] = s;
        }
        ref_stamp_nl_d(n_mna, n_nl, topo, nlp, v, J, f);
        double fmax = 0.0;
        for (uint32_t r = 0u; r < n_mna; r++) {
            fmax = fmax(fmax, fabs(f[r]));
            dv[r] = -f[r];
        }
        if (fmax <= 1e-11) break;
        if (!ref_solve_lu_d(J, dv, n_mna)) break;
        double dvmax = 0.0;
        for (uint32_t r = 0u; r < n_mna; r++) dvmax = fmax(dvmax, fabs(dv[r]));
        const double sc = dvmax > 1.0 ? (1.0 / dvmax) : 1.0;
        for (uint32_t r = 0u; r < n_mna; r++) v[r] += sc * dv[r];
        if (dvmax <= 1e-11 && fmax <= 1e-10) break;
    }
    for (uint32_t r = 0u; r < n_mna; r++) v_out[r] = v[r];
}

static void ref_tr_solve_one_d(uint32_t n_mna, uint32_t n_nl, uint32_t n_steps,
                               float dt_f, float omega_src, float phi_src,
                               uint32_t probe_node, const float *G,
                               const float *C, const float *u_dc,
                               const float *u_ac,
                               const bm_circuit_nl_topo *topo, const float *nlp,
                               const float *x0, double *x_out,
                               double *probe_out)
{
    const double dt = (double)dt_f;
    const double gam = 2.0 - sqrt(2.0);
    const double alpha = 2.0 / gam;
    const double inv_h = alpha / dt;
    const double bg = (1.0 / (gam * (1.0 - gam))) / dt;
    const double bn = ((1.0 - gam) / gam) / dt;
    double x[BM_CIRCUIT_MAX_MNA], xg[BM_CIRCUIT_MAX_MNA];
    double q[BM_CIRCUIT_MAX_MNA], qg[BM_CIRCUIT_MAX_MNA], qd[BM_CIRCUIT_MAX_MNA];
    double rhs[BM_CIRCUIT_MAX_MNA], f[BM_CIRCUIT_MAX_MNA], dv[BM_CIRCUIT_MAX_MNA];
    double J[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    for (uint32_t r = 0u; r < n_mna; r++) x[r] = (double)x0[r];
    // Initial q = C*x0, qd = -F(x0, 0)
    const double s0 = u_ac ? sin((double)phi_src) : 0.0;
    for (uint32_t r = 0u; r < n_mna; r++) {
        double cq = 0.0, gx = -((double)u_dc[r] + (u_ac ? (double)u_ac[r] * s0 : 0.0));
        for (uint32_t c = 0u; c < n_mna; c++) {
            cq += (double)C[(size_t)r * n_mna + c] * x[c];
            gx += (double)G[(size_t)r * n_mna + c] * x[c];
        }
        q[r] = cq;
        f[r] = gx;
    }
    ref_stamp_nl_d(n_mna, n_nl, topo, nlp, x, NULL, f);
    for (uint32_t r = 0u; r < n_mna; r++) {
        int dyn = 0;
        for (uint32_t c = 0u; c < n_mna; c++) {
            if (C[(size_t)r * n_mna + c] != 0.0f) {
                dyn = 1;
                break;
            }
        }
        qd[r] = dyn ? -f[r] : 0.0;
    }
    for (uint32_t s = 0u; s < n_steps; s++) {
        const double tg = ((double)s + gam) * dt;
        const double sg = u_ac ? sin((double)omega_src * tg + (double)phi_src) : 0.0;
        for (uint32_t r = 0u; r < n_mna; r++) {
            const double ui = (double)u_dc[r] + (u_ac ? (double)u_ac[r] * sg : 0.0);
            rhs[r] = ui + inv_h * q[r] + qd[r];
            xg[r] = x[r];
        }
        for (uint32_t it = 0u; it < 20u; it++) {
            for (uint32_t r = 0u; r < n_mna; r++) {
                double res = -rhs[r];
                for (uint32_t c = 0u; c < n_mna; c++) {
                    const double a = inv_h * (double)C[(size_t)r * n_mna + c] +
                                     (double)G[(size_t)r * n_mna + c];
                    J[(size_t)r * n_mna + c] = a;
                    res += a * xg[c];
                }
                f[r] = res;
            }
            ref_stamp_nl_d(n_mna, n_nl, topo, nlp, xg, J, f);
            double fmax = 0.0;
            for (uint32_t r = 0u; r < n_mna; r++) {
                fmax = fmax(fmax, fabs(f[r]));
                dv[r] = -f[r];
            }
            if (fmax <= 1e-10) break;
            if (!ref_solve_lu_d(J, dv, n_mna)) break;
            double dvmax = 0.0;
            for (uint32_t r = 0u; r < n_mna; r++) dvmax = fmax(dvmax, fabs(dv[r]));
            const double sc = dvmax > 1.0 ? (1.0 / dvmax) : 1.0;
            for (uint32_t r = 0u; r < n_mna; r++) xg[r] += sc * dv[r];
            if (dvmax <= 1e-10) break;
        }
        const double t1 = (double)(s + 1u) * dt;
        const double s1 = u_ac ? sin((double)omega_src * t1 + (double)phi_src) : 0.0;
        for (uint32_t r = 0u; r < n_mna; r++) {
            double cq = 0.0;
            for (uint32_t c = 0u; c < n_mna; c++) {
                cq += (double)C[(size_t)r * n_mna + c] * xg[c];
            }
            qg[r] = cq;
            const double ui = (double)u_dc[r] + (u_ac ? (double)u_ac[r] * s1 : 0.0);
            rhs[r] = ui + bg * qg[r] - bn * q[r];
            x[r] = xg[r];
        }
        for (uint32_t it = 0u; it < 20u; it++) {
            for (uint32_t r = 0u; r < n_mna; r++) {
                double res = -rhs[r];
                for (uint32_t c = 0u; c < n_mna; c++) {
                    const double a = inv_h * (double)C[(size_t)r * n_mna + c] +
                                     (double)G[(size_t)r * n_mna + c];
                    J[(size_t)r * n_mna + c] = a;
                    res += a * x[c];
                }
                f[r] = res;
            }
            ref_stamp_nl_d(n_mna, n_nl, topo, nlp, x, J, f);
            double fmax = 0.0;
            for (uint32_t r = 0u; r < n_mna; r++) {
                fmax = fmax(fmax, fabs(f[r]));
                dv[r] = -f[r];
            }
            if (fmax <= 1e-10) break;
            if (!ref_solve_lu_d(J, dv, n_mna)) break;
            double dvmax = 0.0;
            for (uint32_t r = 0u; r < n_mna; r++) dvmax = fmax(dvmax, fabs(dv[r]));
            const double sc = dvmax > 1.0 ? (1.0 / dvmax) : 1.0;
            for (uint32_t r = 0u; r < n_mna; r++) x[r] += sc * dv[r];
            if (dvmax <= 1e-10) break;
        }
        for (uint32_t r = 0u; r < n_mna; r++) {
            double cq = 0.0;
            int dyn = 0;
            for (uint32_t c = 0u; c < n_mna; c++) {
                if (C[(size_t)r * n_mna + c] != 0.0f) dyn = 1;
                cq += (double)C[(size_t)r * n_mna + c] * x[c];
            }
            qd[r] = dyn ? (inv_h * cq - bg * qg[r] + bn * q[r]) : 0.0;
            q[r] = cq;
        }
        if (probe_out != NULL) probe_out[s] = x[probe_node];
    }
    for (uint32_t r = 0u; r < n_mna; r++) x_out[r] = x[r];
}

// ---------------------------------------------------------------------------
// Benchmark state
// ---------------------------------------------------------------------------

typedef struct cvs_acc {
    double d0;
    double d1;
} cvs_acc;

typedef struct cvs_state {
    cvs_kind kind;
    cvs_cand base;
    bm_gpu_circuit *ctx;

    uint32_t n_dev, n_mos, n_dio, n_bjt;
    uint32_t n_ckt, n_mna, n_nl, n_steps, n_freq, ny, nx, max_iters;

    bm_circuit_device_params dev_p;
    bm_circuit_dc_params dc_p;
    bm_circuit_transient_params tr_p;
    bm_circuit_ac_params ac_p;
    bm_circuit_pdn_params pdn_p;

    id<MTLBuffer> o_in[8];
    id<MTLBuffer> o_out[2];

    uint32_t *h_type;
    bm_circuit_nl_topo *h_topo;
    float *h_in[8];
    float *h_out[2];

    float *scratch;
    __LAPACK_int *ipiv;
    cvs_acc acc[CVS_THREADS];

    size_t sp_nnz;
    long *sp_cs;
    int *sp_ri;
    float *sp_val;
    float *sp_b;
    float *pdn_dia;
    float *pdn_r;
    float *pdn_z;
    float *pdn_pv;
    float *pdn_ap;
    float *pdn_tmp;

    int has_mpsg;
    uint32_t dev_tile;
    uint32_t m_tiles, d_tiles, b_tiles;
    cvs_bundle b_mos, b_dio, b_bjt, b_pdn;
    NSMutableArray *mg_in_bufs;
    NSMutableArray *mg_out_bufs;
    cvs_args *a_mos, *a_dio, *a_bjt;
    cvs_args a_pdn;
    id<MTLBuffer> mg_pdn_out;
    uint32_t base_iters;
} cvs_state;

static void cvs_release(void *p)
{
    if (p == NULL) return;
    @autoreleasepool {
        cvs_state *st = (cvs_state *)p;
        bm_gpu_circuit_free(st->ctx);
        for (int i = 0; i < 8; i++) {
            st->o_in[i] = nil;
            free(st->h_in[i]);
        }
        for (int i = 0; i < 2; i++) {
            st->o_out[i] = nil;
            free(st->h_out[i]);
        }
        free(st->h_type);
        free(st->h_topo);
        free(st->scratch);
        free(st->ipiv);
        free(st->sp_cs);
        free(st->sp_ri);
        free(st->sp_val);
        free(st->sp_b);
        free(st->pdn_dia);
        free(st->pdn_r);
        free(st->pdn_z);
        free(st->pdn_pv);
        free(st->pdn_ap);
        free(st->pdn_tmp);
        if (st->a_mos != NULL) {
            for (uint32_t t = 0u; t < st->m_tiles; t++) {
                st->a_mos[t].feeds = nil;
                st->a_mos[t].results = nil;
                st->a_mos[t].l1_in = nil;
                st->a_mos[t].l1_out = nil;
                st->a_mos[t].l0_in = nil;
                st->a_mos[t].l0_out = nil;
            }
            free(st->a_mos);
        }
        if (st->a_dio != NULL) {
            for (uint32_t t = 0u; t < st->d_tiles; t++) {
                st->a_dio[t].feeds = nil;
                st->a_dio[t].results = nil;
                st->a_dio[t].l1_in = nil;
                st->a_dio[t].l1_out = nil;
                st->a_dio[t].l0_in = nil;
                st->a_dio[t].l0_out = nil;
            }
            free(st->a_dio);
        }
        if (st->a_bjt != NULL) {
            for (uint32_t t = 0u; t < st->b_tiles; t++) {
                st->a_bjt[t].feeds = nil;
                st->a_bjt[t].results = nil;
                st->a_bjt[t].l1_in = nil;
                st->a_bjt[t].l1_out = nil;
                st->a_bjt[t].l0_in = nil;
                st->a_bjt[t].l0_out = nil;
            }
            free(st->a_bjt);
        }
        st->a_pdn.feeds = nil;
        st->a_pdn.results = nil;
        st->a_pdn.l1_in = nil;
        st->a_pdn.l1_out = nil;
        st->a_pdn.l0_in = nil;
        st->a_pdn.l0_out = nil;
        st->mg_in_bufs = nil;
        st->mg_out_bufs = nil;
        st->mg_pdn_out = nil;
        cvs_bundle *bs[4] = {&st->b_mos, &st->b_dio, &st->b_bjt, &st->b_pdn};
        for (int i = 0; i < 4; i++) {
            bs[i]->g = nil;
            bs[i]->feeds = nil;
            bs[i]->targets = nil;
            bs[i]->ed_l1 = nil;
            bs[i]->ed_l0 = nil;
            bs[i]->ex_l1 = nil;
            bs[i]->ex_l0 = nil;
        }
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Baseline float compact model evaluator + small dense LU
// ---------------------------------------------------------------------------

static inline void f_diode_exp_lin(float v, float isat, float nvt, float vmax,
                                   float *i_out, float *g_out)
{
    const float xlim = fminf(vmax / nvt, 60.0f);
    const float x = v / nvt;
    if (x <= -60.0f) {
        *i_out = -isat;
        *g_out = 0.0f;
    } else if (x <= xlim) {
        float ex, em1;
        if (fabsf(x) < 1.0e-3f) {
            em1 = x * (1.0f + x * (0.5f + x * (0.16666667f + x * 0.041666668f)));
            ex = 1.0f + em1;
        } else {
            ex = expf(x);
            em1 = ex - 1.0f;
        }
        *i_out = isat * em1;
        *g_out = (isat / nvt) * ex;
    } else {
        const float ex = expf(xlim);
        *i_out = isat * (ex * (1.0f + (x - xlim)) - 1.0f);
        *g_out = (isat / nvt) * ex;
    }
}

static inline float f_diode_cap(float vd, float cj0, float vj, float mj)
{
    if (cj0 <= 0.0f) return 0.0f;
    const float u = vd / vj;
    if (u <= 0.5f) return cj0 * expf(-mj * logf(1.0f - u));
    const float f1 = expf(-(1.0f + mj) * (-0.6931471805599453f));
    return cj0 * f1 * (0.5f * (1.0f - mj) + mj * u);
}

static inline void f_ekv_q(float x, float *q, float *sig)
{
    if (x > 20.0f) {
        *q = x;
        *sig = 1.0f;
    } else if (x < -20.0f) {
        const float ex = x < -80.0f ? 0.0f : expf(x);
        *q = ex;
        *sig = ex;
    } else {
        const float ex = expf(x);
        *q = log1pf(ex);
        *sig = ex / (1.0f + ex);
    }
}

static inline float f_pnjlim(float vnew, float vold, float nvt, float vcrit)
{
    if (vnew > vcrit && fabsf(vnew - vold) > 2.0f * nvt) {
        if (vold > 0.0f) {
            const float arg = 1.0f + (vnew - vold) / nvt;
            return arg > 0.0f ? vold + nvt * logf(arg) : vcrit;
        }
        return nvt * logf(fmaxf(vnew / nvt, 1.0e-30f));
    }
    return vnew;
}

static inline void eval_device_f(uint32_t kind, const float *v, const float *p,
                                 float *out)
{
    out[0] = out[1] = out[2] = out[3] = 0.0f;
    out[4] = out[5] = out[6] = out[7] = 0.0f;
    if (kind == BM_CIRCUIT_DEV_DIODE) {
        const float vd = v[0];
        const float isat = p[0], nvt = p[1], gmin = p[2], vmax = p[3];
        const float cj0 = p[4], vj = p[5], mj = p[6], tau = p[7];
        float ie = 0.0f, ge = 0.0f;
        f_diode_exp_lin(vd, isat, nvt, vmax, &ie, &ge);
        out[0] = ie + gmin * vd;
        out[1] = ge + gmin;
        out[2] = f_diode_cap(vd, cj0, vj, mj) + tau * out[1];
        out[3] = vd;
        return;
    }
    if (kind == BM_CIRCUIT_DEV_NMOS || kind == BM_CIRCUIT_DEV_PMOS) {
        const float s = (kind == BM_CIRCUIT_DEV_NMOS) ? 1.0f : -1.0f;
        const float kp = p[0], vth0 = p[1], lam = p[2], gam = p[3];
        const float phi2 = p[4], usub = p[5], cox = p[6], gmin = p[7];
        const float vgs = s * (v[0] - v[2]);
        const float vds = s * (v[1] - v[2]);
        const float vbs = s * (v[3] - v[2]);
        const float cb = 0.1f * phi2, ub = phi2 - vbs;
        const float rb = sqrtf(ub * ub + cb * cb);
        const float sb =
            ub >= 0.0f ? 0.5f * (ub + rb) : 0.5f * cb * cb / (rb - ub);
        const float dsb = 0.5f * (1.0f + ub / rb);
        const float rb0 = sqrtf(phi2 * phi2 + cb * cb);
        const float sb0 = 0.5f * (phi2 + rb0);
        const float sqb = sqrtf(sb), sqb0 = sqrtf(sb0);
        const float vth = vth0 + gam * (sqb - sqb0);
        const float dvth = -gam * dsb / (2.0f * sqb);
        const float inv2u = 0.5f / usub;
        float qf = 0.0f, sf = 0.0f, qr = 0.0f, sr = 0.0f;
        f_ekv_q((vgs - vth) * inv2u, &qf, &sf);
        f_ekv_q((vgs - vds - vth) * inv2u, &qr, &sr);
        const float dif = 2.0f * qf * sf, dir = 2.0f * qr * sr;
        const float dc = 0.01f, rc = sqrtf(vds * vds + dc * dc);
        const float clm = 1.0f + lam * (rc - dc);
        const float dclm = lam * (vds / rc);
        const float ispec = 2.0f * kp * usub * usub, scg = kp * usub;
        const float id_diff = qf * qf - qr * qr;
        const float gm = scg * (dif - dir) * clm;
        const float gds = scg * dir * clm + ispec * id_diff * dclm + gmin;
        const float u2 = 2.0f * usub, a = u2 * qf, b = u2 * qr, ab = a + b;
        const float ab2 = ab * ab, wch = ab2 / (ab2 + u2 * u2);
        const float ra = ab > 1e-30f ? a / ab : 0.5f;
        const float rbm = ab > 1e-30f ? b / ab : 0.5f;
        out[0] = s * (ispec * id_diff * clm + gmin * vds);
        out[1] = gm;
        out[2] = gds;
        out[3] = -gm * dvth;
        out[4] = wch * (2.0f / 3.0f) * cox * (1.0f - rbm * rbm);
        out[5] = wch * (2.0f / 3.0f) * cox * (1.0f - ra * ra);
        out[6] = (1.0f - wch) * cox;
        out[7] = vth;
        return;
    }
    const float s = (kind == BM_CIRCUIT_DEV_NPN) ? 1.0f : -1.0f;
    const float isat = p[0], bf = p[1], br = p[2], nvt = p[3];
    const float vaf = p[4], vmax = p[5], gmin = p[6], cje = p[7];
    const float vbe = s * (v[1] - v[2]);
    const float vbc = s * (v[1] - v[0]);
    const float vce = vbe - vbc;
    float i_f = 0.0f, g_f = 0.0f, i_r = 0.0f, g_r = 0.0f;
    f_diode_exp_lin(vbe, isat, nvt, vmax, &i_f, &g_f);
    f_diode_exp_lin(vbc, isat, nvt, vmax, &i_r, &g_r);
    float early = 1.0f, dearly = 0.0f;
    if (vaf > 0.0f) {
        const float t = (1.0f + vce / vaf) - 0.25f;
        const float r = sqrtf(t * t + 0.01f);
        early = 0.25f + (t >= 0.0f ? 0.5f * (t + r) : 0.005f / (r - t));
        dearly = 0.5f * (1.0f + t / r) / vaf;
    }
    const float inv_bf = 1.0f / bf, inv_br = 1.0f / br;
    const float ic = s * ((i_f - i_r) * early - i_r * inv_br - gmin * vbc);
    const float ib = s * (i_f * inv_bf + i_r * inv_br + gmin * (vbe + vbc));
    out[0] = ic;
    out[1] = ib;
    out[2] = g_f * inv_bf + g_r * inv_br + 2.0f * gmin;
    out[3] = (g_f - g_r) * early - g_r * inv_br - gmin;
    out[4] = g_r * early + (i_f - i_r) * dearly + g_r * inv_br + gmin;
    out[5] = g_r * inv_br + gmin;
    out[6] = -(ic + ib);
    out[7] = cje > 0.0f ? f_diode_cap(vbe, cje, 0.7f, 0.33333334f) : 0.0f;
}

static void base_dev_gcd(cvs_state *st)
{
    const uint32_t n = st->n_dev;
    const uint32_t *tp = st->h_type;
    const float *vi = st->h_in[0], *mo = st->h_in[1];
    float *oo = st->h_out[0];
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (size_t i = lo; i < hi; i++) {
            eval_device_f(tp[i], vi + 4u * i, mo + 8u * i, oo + 8u * i);
        }
    });
}

static void base_dev_vforce(cvs_state *st)
{
    const uint32_t n_mos = st->n_mos, n_dio = st->n_dio, n_bjt = st->n_bjt;
    const uint32_t *tp = st->h_type;
    const float *vi = st->h_in[0], *mo = st->h_in[1];
    float *oo = st->h_out[0];
    const size_t strip = CVS_VFORCE_STRIP;
    const size_t slot_f = 10u * strip;
    CVS_PAR({
        float *ws = st->scratch + tid_ * slot_f;
        float *a0 = ws + 0u * strip, *a1 = ws + 1u * strip;
        float *a2 = ws + 2u * strip, *a3 = ws + 3u * strip;
        float *a4 = ws + 4u * strip, *a5 = ws + 5u * strip;
        float *a6 = ws + 6u * strip, *a7 = ws + 7u * strip;
        float *a8 = ws + 8u * strip, *a9 = ws + 9u * strip;
        // 1. MOSFET slice
        const size_t mlo = part_lo(n_mos, tid_), mhi = part_lo(n_mos, tid_ + 1u);
        for (size_t off = mlo; off < mhi; off += strip) {
            const int cnt = (int)((mhi - off < strip) ? (mhi - off) : strip);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float phi2 = p[4], cb = 0.1f * phi2;
                const float vds = s * (v[1] - v[2]), vbs = s * (v[3] - v[2]);
                const float ub = phi2 - vbs;
                a0[k] = phi2 * phi2 + cb * cb;
                a1[k] = ub * ub + cb * cb;
                a2[k] = vds * vds + 1.0e-4f;
            }
            vvsqrtf(a3, a0, &cnt);
            vvsqrtf(a4, a1, &cnt);
            vvsqrtf(a5, a2, &cnt);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float phi2 = p[4], cb = 0.1f * phi2;
                const float ub = phi2 - s * (v[3] - v[2]);
                a0[k] = 0.5f * (phi2 + a3[k]);
                a1[k] = ub >= 0.0f ? 0.5f * (ub + a4[k])
                                   : 0.5f * cb * cb / (a4[k] - ub);
            }
            vvsqrtf(a6, a0, &cnt);
            vvsqrtf(a7, a1, &cnt);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float vgs = s * (v[0] - v[2]), vds = s * (v[1] - v[2]);
                const float vth = p[1] + p[3] * (a7[k] - a6[k]);
                const float inv2u = 0.5f / p[5];
                const float xf = (vgs - vth) * inv2u;
                const float xr = (vgs - vds - vth) * inv2u;
                a0[k] = xf;
                a1[k] = xr;
                a8[k] = fminf(fmaxf(xf, -80.0f), 20.0f);
                a9[k] = fminf(fmaxf(xr, -80.0f), 20.0f);
            }
            vvexpf(a2, a8, &cnt);
            vvexpf(a3, a9, &cnt);
            vvlog1pf(a8, a2, &cnt);
            vvlog1pf(a9, a3, &cnt);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float vds = s * (v[1] - v[2]), vbs = s * (v[3] - v[2]);
                const float ub = p[4] - vbs, rb = a4[k], rc = a5[k];
                const float sqb = a7[k], sqb0 = a6[k];
                const float vth = p[1] + p[3] * (sqb - sqb0);
                const float dsb = 0.5f * (1.0f + ub / rb);
                const float dvth = -p[3] * dsb / (2.0f * sqb);
                const float xf = a0[k], xr = a1[k], ef = a2[k], er = a3[k];
                const float qf = xf > 20.0f ? xf : (xf < -20.0f ? ef : a8[k]);
                const float sf = xf > 20.0f ? 1.0f : (xf < -20.0f ? ef : ef / (1.0f + ef));
                const float qr = xr > 20.0f ? xr : (xr < -20.0f ? er : a9[k]);
                const float sr = xr > 20.0f ? 1.0f : (xr < -20.0f ? er : er / (1.0f + er));
                const float dif = 2.0f * qf * sf, dir = 2.0f * qr * sr;
                const float clm = 1.0f + p[2] * (rc - 0.01f);
                const float dclm = p[2] * (vds / rc);
                const float ispec = 2.0f * p[0] * p[5] * p[5], scg = p[0] * p[5];
                const float id_diff = qf * qf - qr * qr;
                const float gm = scg * (dif - dir) * clm;
                const float gds = scg * dir * clm + ispec * id_diff * dclm + p[7];
                const float u2 = 2.0f * p[5], a = u2 * qf, b = u2 * qr, ab = a + b;
                const float ab2 = ab * ab, wch = ab2 / (ab2 + u2 * u2);
                const float ra = ab > 1e-30f ? a / ab : 0.5f;
                const float rbm = ab > 1e-30f ? b / ab : 0.5f;
                float *o = oo + 8u * i;
                o[0] = s * (ispec * id_diff * clm + p[7] * vds);
                o[1] = gm;
                o[2] = gds;
                o[3] = -gm * dvth;
                o[4] = wch * (2.0f / 3.0f) * p[6] * (1.0f - rbm * rbm);
                o[5] = wch * (2.0f / 3.0f) * p[6] * (1.0f - ra * ra);
                o[6] = (1.0f - wch) * p[6];
                o[7] = vth;
            }
        }
        // 2. Diode slice
        const size_t dlo = n_mos + part_lo(n_dio, tid_);
        const size_t dhi = n_mos + part_lo(n_dio, tid_ + 1u);
        for (size_t off = dlo; off < dhi; off += strip) {
            const int cnt = (int)((dhi - off < strip) ? (dhi - off) : strip);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float vd = vi[4u * i], *p = mo + 8u * i;
                const float xlim = fminf(p[3] / p[1], 60.0f);
                const float x = vd / p[1];
                a0[k] = x;
                a1[k] = xlim;
                a2[k] = fminf(fmaxf(x, -60.0f), xlim);
                const float u = vd / p[5];
                a3[k] = u <= 0.5f ? (1.0f - u) : 0.5f;
                a4[k] = u <= 0.5f ? -p[6] : -(1.0f + p[6]);
            }
            vvexpf(a5, a2, &cnt);
            vvpowf(a6, a4, a3, &cnt);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float vd = vi[4u * i], *p = mo + 8u * i;
                const float x = a0[k], xlim = a1[k], ex = a5[k];
                float ie, ge;
                if (x <= -60.0f) {
                    ie = -p[0];
                    ge = 0.0f;
                } else if (x <= xlim) {
                    ie = p[0] * (ex - 1.0f);
                    ge = (p[0] / p[1]) * ex;
                } else {
                    ie = p[0] * (ex * (1.0f + (x - xlim)) - 1.0f);
                    ge = (p[0] / p[1]) * ex;
                }
                const float u = vd / p[5];
                const float cdep =
                    p[4] <= 0.0f
                        ? 0.0f
                        : (u <= 0.5f ? p[4] * a6[k]
                                     : p[4] * a6[k] * (0.5f * (1.0f - p[6]) + p[6] * u));
                float *o = oo + 8u * i;
                o[0] = ie + p[2] * vd;
                o[1] = ge + p[2];
                o[2] = cdep + p[7] * o[1];
                o[3] = vd;
                o[4] = o[5] = o[6] = o[7] = 0.0f;
            }
        }
        // 3. BJT slice
        const size_t blo = n_mos + n_dio + part_lo(n_bjt, tid_);
        const size_t bhi = n_mos + n_dio + part_lo(n_bjt, tid_ + 1u);
        for (size_t off = blo; off < bhi; off += strip) {
            const int cnt = (int)((bhi - off < strip) ? (bhi - off) : strip);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NPN ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float vbe = s * (v[1] - v[2]), vbc = s * (v[1] - v[0]);
                const float xlim = fminf(p[5] / p[3], 60.0f);
                a0[k] = vbe / p[3];
                a1[k] = vbc / p[3];
                a2[k] = fminf(fmaxf(a0[k], -60.0f), xlim);
                a3[k] = fminf(fmaxf(a1[k], -60.0f), xlim);
                const float t = p[4] > 0.0f ? ((1.0f + (vbe - vbc) / p[4]) - 0.25f) : 0.0f;
                a4[k] = t * t + 0.01f;
                const float u = vbe / 0.7f;
                a5[k] = u <= 0.5f ? (1.0f - u) : 0.5f;
                a6[k] = u <= 0.5f ? -0.33333334f : -1.33333334f;
            }
            vvexpf(a7, a2, &cnt);
            vvexpf(a8, a3, &cnt);
            vvsqrtf(a9, a4, &cnt);
            vvpowf(a2, a6, a5, &cnt);
            for (int k = 0; k < cnt; k++) {
                const size_t i = off + (size_t)k;
                const float s = tp[i] == BM_CIRCUIT_DEV_NPN ? 1.0f : -1.0f;
                const float *v = vi + 4u * i, *p = mo + 8u * i;
                const float vbe = s * (v[1] - v[2]), vbc = s * (v[1] - v[0]);
                const float xlim = fminf(p[5] / p[3], 60.0f);
                const float xf = a0[k], xr = a1[k], ef = a7[k], er = a8[k];
                const float i_f = xf <= -60.0f ? -p[0] : (xf <= xlim ? p[0] * (ef - 1.0f) : p[0] * (ef * (1.0f + (xf - xlim)) - 1.0f));
                const float g_f = xf <= -60.0f ? 0.0f : (p[0] / p[3]) * ef;
                const float i_r = xr <= -60.0f ? -p[0] : (xr <= xlim ? p[0] * (er - 1.0f) : p[0] * (er * (1.0f + (xr - xlim)) - 1.0f));
                const float g_r = xr <= -60.0f ? 0.0f : (p[0] / p[3]) * er;
                float early = 1.0f, dearly = 0.0f;
                if (p[4] > 0.0f) {
                    const float t = (1.0f + (vbe - vbc) / p[4]) - 0.25f, r = a9[k];
                    early = 0.25f + (t >= 0.0f ? 0.5f * (t + r) : 0.005f / (r - t));
                    dearly = 0.5f * (1.0f + t / r) / p[4];
                }
                const float inv_bf = 1.0f / p[1], inv_br = 1.0f / p[2];
                const float ic = s * ((i_f - i_r) * early - i_r * inv_br - p[6] * vbc);
                const float ib = s * (i_f * inv_bf + i_r * inv_br + p[6] * (vbe + vbc));
                const float u = vbe / 0.7f;
                const float cbe =
                    p[7] <= 0.0f ? 0.0f
                                 : (u <= 0.5f ? p[7] * a2[k]
                                              : p[7] * a2[k] * (0.5f * (1.0f - 0.33333334f) + 0.33333334f * u));
                float *o = oo + 8u * i;
                o[0] = ic;
                o[1] = ib;
                o[2] = g_f * inv_bf + g_r * inv_br + 2.0f * p[6];
                o[3] = (g_f - g_r) * early - g_r * inv_br - p[6];
                o[4] = g_r * early + (i_f - i_r) * dearly + g_r * inv_br + p[6];
                o[5] = g_r * inv_br + p[6];
                o[6] = -(ic + ib);
                o[7] = cbe;
            }
        }
    });
}

static int solve_lu_f(float *A, float *b, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        float mx = fabsf(A[(size_t)k * n + k]);
        for (uint32_t r = k + 1u; r < n; r++) {
            const float v = fabsf(A[(size_t)r * n + k]);
            if (v > mx) {
                mx = v;
                piv = r;
            }
        }
        if (mx < 1e-30f || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = k; c < n; c++) {
                const float t = A[(size_t)k * n + c];
                A[(size_t)k * n + c] = A[(size_t)piv * n + c];
                A[(size_t)piv * n + c] = t;
            }
            const float tb = b[k];
            b[k] = b[piv];
            b[piv] = tb;
        }
        const float inv_p = 1.0f / A[(size_t)k * n + k];
        for (uint32_t r = k + 1u; r < n; r++) {
            const float m = A[(size_t)r * n + k] * inv_p;
            for (uint32_t c = k + 1u; c < n; c++) {
                A[(size_t)r * n + c] -= m * A[(size_t)k * n + c];
            }
            b[r] -= m * b[k];
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        float s = b[r];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) {
            s -= A[(size_t)r * n + c] * b[c];
        }
        b[r] = s / A[(size_t)r * n + (uint32_t)r];
    }
    return 1;
}

static int solve_lapack_sgesv(float *A_rm, float *A_cm, float *b,
                              __LAPACK_int *ipiv, uint32_t n)
{
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            A_cm[(size_t)c * n + r] = A_rm[(size_t)r * n + c];
        }
    }
    __LAPACK_int ln = (__LAPACK_int)n, nrhs = 1, info = 0;
    sgesv_(&ln, &nrhs, A_cm, &ln, ipiv, b, &ln, &info);
    return info == 0;
}

static void stamp_nl_f(uint32_t n_mna, uint32_t n_nl,
                       const bm_circuit_nl_topo *topo, const float *nlp,
                       const float *v, float *J, float *f)
{
    for (uint32_t d = 0u; d < n_nl; d++) {
        const bm_circuit_nl_topo t = topo[d];
        const float *par = nlp + (size_t)d * 8u;
        const float v0 = t.n0 >= 0 ? v[t.n0] : 0.0f;
        const float v1 = t.n1 >= 0 ? v[t.n1] : 0.0f;
        const float v2 = t.n2 >= 0 ? v[t.n2] : 0.0f;
        const float v3 = t.n3 >= 0 ? v[t.n3] : 0.0f;
        float tv[4], out[8];
        if (t.type == BM_CIRCUIT_DEV_DIODE) {
            tv[0] = v0 - v1;
            tv[1] = tv[2] = tv[3] = 0.0f;
            eval_device_f(t.type, tv, par, out);
            const float id = out[0], gd = out[1];
            if (t.n0 >= 0) f[t.n0] += id;
            if (t.n1 >= 0) f[t.n1] -= id;
            if (J != NULL) {
                if (t.n0 >= 0) J[(size_t)t.n0 * n_mna + (size_t)t.n0] += gd;
                if (t.n1 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n1] += gd;
                if (t.n0 >= 0 && t.n1 >= 0) {
                    J[(size_t)t.n0 * n_mna + (size_t)t.n1] -= gd;
                    J[(size_t)t.n1 * n_mna + (size_t)t.n0] -= gd;
                }
            }
        } else {
            tv[0] = v0;
            tv[1] = v1;
            tv[2] = v2;
            tv[3] = v3;
            eval_device_f(t.type, tv, par, out);
            const float id = out[0], gm = out[1], gds = out[2], gmb = out[3];
            if (t.n1 >= 0) f[t.n1] += id;
            if (t.n2 >= 0) f[t.n2] -= id;
            if (J != NULL) {
                const float gs = -(gm + gds + gmb);
                if (t.n1 >= 0) {
                    if (t.n0 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n0] += gm;
                    J[(size_t)t.n1 * n_mna + (size_t)t.n1] += gds;
                    if (t.n2 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n2] += gs;
                    if (t.n3 >= 0) J[(size_t)t.n1 * n_mna + (size_t)t.n3] += gmb;
                }
                if (t.n2 >= 0) {
                    if (t.n0 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n0] -= gm;
                    if (t.n1 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n1] -= gds;
                    J[(size_t)t.n2 * n_mna + (size_t)t.n2] -= gs;
                    if (t.n3 >= 0) J[(size_t)t.n2 * n_mna + (size_t)t.n3] -= gmb;
                }
            }
        }
    }
}

static void base_dc(cvs_state *st, int use_lapack)
{
    const uint32_t n_ckt = st->n_ckt, n = st->n_mna, n_nl = st->n_nl;
    const uint32_t nn = n * n;
    const float *G_all = st->h_in[0], *I_all = st->h_in[1];
    const float *nlp_all = st->h_in[2], *vi_all = st->h_in[3];
    const bm_circuit_nl_topo *topo = st->h_topo;
    float *vo_all = st->h_out[0];
    const uint32_t max_it = st->dc_p.max_iters;
    const float vtol = st->dc_p.vtol, itol = st->dc_p.itol;
    const float vstep = st->dc_p.vstep_max;
    const size_t slot_f = 2u * (size_t)nn + 3u * (size_t)n;
    CVS_PAR({
        float *ws = st->scratch + tid_ * slot_f;
        float *J = ws, *A_cm = ws + nn;
        float *v = A_cm + nn, *f = v + n, *dv = f + n;
        __LAPACK_int *ip = st->ipiv + tid_ * n;
        const size_t lo = part_lo(n_ckt, tid_), hi = part_lo(n_ckt, tid_ + 1u);
        for (size_t c = lo; c < hi; c++) {
            const float *G = G_all + c * nn;
            const float *Isrc = I_all + c * n;
            const float *np = nlp_all + c * n_nl * 8u;
            const float *vi = vi_all + c * n;
            for (uint32_t r = 0u; r < n; r++) v[r] = vi[r];
            int step_ok = 0;
            for (uint32_t it = 0u; it <= max_it; it++) {
                for (uint32_t r = 0u; r < n; r++) {
                    float s = -Isrc[r];
                    for (uint32_t k = 0u; k < n; k++) {
                        const float g = G[(size_t)r * n + k];
                        J[(size_t)r * n + k] = g;
                        s += g * v[k];
                    }
                    f[r] = s;
                }
                stamp_nl_f(n, n_nl, topo, np, v, J, f);
                float fmax = 0.0f;
                for (uint32_t r = 0u; r < n; r++) {
                    fmax = fmaxf(fmax, fabsf(f[r]));
                    dv[r] = -f[r];
                }
                if (fmax == 0.0f || (it > 0u && step_ok && fmax <= itol)) break;
                if (it == max_it) break;
                const int ok = use_lapack ? solve_lapack_sgesv(J, A_cm, dv, ip, n)
                                          : solve_lu_f(J, dv, n);
                if (!ok) {
                    v[0] = NAN;
                    break;
                }
                float dvmax = 0.0f;
                for (uint32_t r = 0u; r < n; r++) dvmax = fmaxf(dvmax, fabsf(dv[r]));
                float alpha = dvmax > vstep ? (vstep / dvmax) : 1.0f;
                for (uint32_t d = 0u; d < n_nl; d++) {
                    if (topo[d].type == BM_CIRCUIT_DEV_DIODE) {
                        const int32_t n0 = topo[d].n0, n1 = topo[d].n1;
                        const float isat = np[8u * d], nvt = np[8u * d + 1u];
                        const float arg = nvt / ((float)CVS_SQRT2 * isat);
                        const float vcrit = nvt * logf(arg > 1.0f ? arg : 1.0f);
                        const float vd0 = (n0 >= 0 ? v[n0] : 0.0f) - (n1 >= 0 ? v[n1] : 0.0f);
                        const float dvd = (n0 >= 0 ? dv[n0] : 0.0f) - (n1 >= 0 ? dv[n1] : 0.0f);
                        const float vt = vd0 + alpha * dvd;
                        const float vl = f_pnjlim(vt, vd0, nvt, vcrit);
                        if (fabsf(dvd) > 1e-12f && fabsf(vl - vt) > 1e-9f) {
                            const float ad = (vl - vd0) / dvd;
                            if (ad > 0.01f && ad < alpha) alpha = ad;
                        }
                    }
                }
                float sinf = 0.0f, vinf = 0.0f;
                for (uint32_t r = 0u; r < n; r++) {
                    const float step = alpha * dv[r];
                    v[r] += step;
                    sinf = fmaxf(sinf, fabsf(step));
                    vinf = fmaxf(vinf, fabsf(v[r]));
                }
                step_ok = sinf <= vtol * (1.0f + vinf);
            }
            memcpy(vo_all + c * n, v, sizeof(float) * n);
        }
    });
}

static void base_transient(cvs_state *st, int use_lapack)
{
    const uint32_t n_ckt = st->n_ckt, n = st->n_mna, n_nl = st->n_nl;
    const uint32_t n_steps = st->n_steps, nn = n * n;
    const uint32_t probe = st->tr_p.probe_node;
    const float *G_all = st->h_in[0], *C_all = st->h_in[1];
    const float *udc_all = st->h_in[2], *uac_all = st->h_in[3];
    const float *nlp_all = st->h_in[4], *x0_all = st->h_in[5];
    const bm_circuit_nl_topo *topo = st->h_topo;
    float *xo_all = st->h_out[0], *pr_all = st->h_out[1];
    const float dt = st->tr_p.dt, om = st->tr_p.omega_src, phi = st->tr_p.phi_src;
    const float gam = 2.0f - sqrtf(2.0f);
    const float inv_h = (2.0f / gam) / dt;
    const float bg = (1.0f / (gam * (1.0f - gam))) / dt;
    const float bn = ((1.0f - gam) / gam) / dt;
    const uint32_t max_it = st->tr_p.max_nr_iters;
    const float vtol = st->tr_p.vtol, itol = st->tr_p.itol, vstep = st->tr_p.vstep_max;
    const size_t slot_f = 3u * (size_t)nn + 8u * (size_t)n;
    CVS_PAR({
        float *ws = st->scratch + tid_ * slot_f;
        float *A_lin = ws, *J = A_lin + nn, *A_cm = J + nn;
        float *x = A_cm + nn, *q = x + n, *qg = q + n, *qd = qg + n;
        float *rhs = qd + n, *f = rhs + n, *dv = f + n, *qnew = dv + n;
        __LAPACK_int *ip = st->ipiv + tid_ * n;
        const size_t lo = part_lo(n_ckt, tid_), hi = part_lo(n_ckt, tid_ + 1u);
        for (size_t c = lo; c < hi; c++) {
            const float *G = G_all + c * nn, *C = C_all + c * nn;
            const float *udc = udc_all + c * n, *uac = uac_all + c * n;
            const float *np = nlp_all + c * n_nl * 8u;
            float *pr = pr_all + c * n_steps;
            for (uint32_t i = 0u; i < nn; i++) A_lin[i] = G[i] + inv_h * C[i];
            for (uint32_t r = 0u; r < n; r++) x[r] = x0_all[c * n + r];
            const float s0 = sinf(phi);
            for (uint32_t r = 0u; r < n; r++) {
                float cq = 0.0f, gx = -(udc[r] + uac[r] * s0);
                for (uint32_t k = 0u; k < n; k++) {
                    cq += C[(size_t)r * n + k] * x[k];
                    gx += G[(size_t)r * n + k] * x[k];
                }
                q[r] = cq;
                f[r] = gx;
            }
            stamp_nl_f(n, n_nl, topo, np, x, NULL, f);
            for (uint32_t r = 0u; r < n; r++) qd[r] = -f[r];
            for (uint32_t s = 0u; s < n_steps; s++) {
                for (uint32_t stg = 0u; stg < 2u; stg++) {
                    const float tev = stg == 0u ? ((float)s + gam) * dt : (float)(s + 1u) * dt;
                    const float sv = sinf(om * tev + phi);
                    for (uint32_t r = 0u; r < n; r++) {
                        const float ui = udc[r] + uac[r] * sv;
                        rhs[r] = stg == 0u ? (ui + inv_h * q[r] + qd[r])
                                           : (ui + bg * qg[r] - bn * q[r]);
                    }
                    int step_ok = 0;
                    for (uint32_t it = 0u; it <= max_it; it++) {
                        for (uint32_t r = 0u; r < n; r++) {
                            float res = -rhs[r];
                            for (uint32_t k = 0u; k < n; k++) {
                                const float a = A_lin[(size_t)r * n + k];
                                J[(size_t)r * n + k] = a;
                                res += a * x[k];
                            }
                            f[r] = res;
                        }
                        stamp_nl_f(n, n_nl, topo, np, x, J, f);
                        float fmax = 0.0f;
                        for (uint32_t r = 0u; r < n; r++) {
                            fmax = fmaxf(fmax, fabsf(f[r]));
                            dv[r] = -f[r];
                        }
                        if (fmax == 0.0f || (it > 0u && step_ok && fmax <= itol)) break;
                        if (it == max_it) break;
                        const int ok = use_lapack ? solve_lapack_sgesv(J, A_cm, dv, ip, n)
                                                  : solve_lu_f(J, dv, n);
                        if (!ok) {
                            x[0] = NAN;
                            break;
                        }
                        float dvmax = 0.0f;
                        for (uint32_t r = 0u; r < n; r++) dvmax = fmaxf(dvmax, fabsf(dv[r]));
                        const float alpha = dvmax > vstep ? (vstep / dvmax) : 1.0f;
                        float sinf = 0.0f, xinf = 0.0f;
                        for (uint32_t r = 0u; r < n; r++) {
                            const float step = alpha * dv[r];
                            x[r] += step;
                            sinf = fmaxf(sinf, fabsf(step));
                            xinf = fmaxf(xinf, fabsf(x[r]));
                        }
                        step_ok = sinf <= vtol * (1.0f + xinf);
                    }
                    for (uint32_t r = 0u; r < n; r++) {
                        float cq = 0.0f;
                        for (uint32_t k = 0u; k < n; k++) cq += C[(size_t)r * n + k] * x[k];
                        qnew[r] = cq;
                    }
                    if (stg == 0u) {
                        memcpy(qg, qnew, sizeof(float) * n);
                    } else {
                        for (uint32_t r = 0u; r < n; r++) {
                            qd[r] = inv_h * qnew[r] - bg * qg[r] + bn * q[r];
                            q[r] = qnew[r];
                        }
                    }
                }
                pr[s] = x[probe];
            }
            memcpy(xo_all + c * n, x, sizeof(float) * n);
        }
    });
}

static int solve_clu_f(float *A, float *b, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        const float pr0 = A[2u * ((size_t)k * n + k)];
        const float pi0 = A[2u * ((size_t)k * n + k) + 1u];
        float mx = pr0 * pr0 + pi0 * pi0;
        for (uint32_t r = k + 1u; r < n; r++) {
            const float rr = A[2u * ((size_t)r * n + k)];
            const float ri = A[2u * ((size_t)r * n + k) + 1u];
            const float m = rr * rr + ri * ri;
            if (m > mx) {
                mx = m;
                piv = r;
            }
        }
        if (mx < 1e-36f || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = k; c < n; c++) {
                const size_t i0 = 2u * ((size_t)k * n + c);
                const size_t i1 = 2u * ((size_t)piv * n + c);
                float t = A[i0];
                A[i0] = A[i1];
                A[i1] = t;
                t = A[i0 + 1u];
                A[i0 + 1u] = A[i1 + 1u];
                A[i1 + 1u] = t;
            }
            float t = b[2u * k];
            b[2u * k] = b[2u * piv];
            b[2u * piv] = t;
            t = b[2u * k + 1u];
            b[2u * k + 1u] = b[2u * piv + 1u];
            b[2u * piv + 1u] = t;
        }
        const float pr = A[2u * ((size_t)k * n + k)];
        const float pi = A[2u * ((size_t)k * n + k) + 1u];
        const float inv = 1.0f / (pr * pr + pi * pi);
        const float ir = pr * inv, ii = -pi * inv;
        const float brk = b[2u * k], bik = b[2u * k + 1u];
        for (uint32_t r = k + 1u; r < n; r++) {
            const float ar = A[2u * ((size_t)r * n + k)];
            const float ai = A[2u * ((size_t)r * n + k) + 1u];
            const float mr = ar * ir - ai * ii;
            const float mi = ar * ii + ai * ir;
            for (uint32_t c = k + 1u; c < n; c++) {
                const size_t uk = 2u * ((size_t)k * n + c);
                const size_t ur = 2u * ((size_t)r * n + c);
                const float x = A[uk], y = A[uk + 1u];
                A[ur] -= mr * x - mi * y;
                A[ur + 1u] -= mr * y + mi * x;
            }
            b[2u * r] -= mr * brk - mi * bik;
            b[2u * r + 1u] -= mr * bik + mi * brk;
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        float sr = b[2u * (uint32_t)r], si = b[2u * (uint32_t)r + 1u];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) {
            const size_t idx = 2u * ((size_t)(uint32_t)r * n + c);
            const float x = A[idx], y = A[idx + 1u];
            const float vr = b[2u * c], vi = b[2u * c + 1u];
            sr -= x * vr - y * vi;
            si -= x * vi + y * vr;
        }
        const size_t diag = 2u * ((size_t)(uint32_t)r * n + (uint32_t)r);
        const float pr = A[diag], pi = A[diag + 1u];
        const float inv = 1.0f / (pr * pr + pi * pi);
        b[2u * (uint32_t)r] = (sr * pr + si * pi) * inv;
        b[2u * (uint32_t)r + 1u] = (si * pr - sr * pi) * inv;
    }
    return 1;
}

static void base_ac(cvs_state *st, int use_lapack)
{
    const uint32_t n_ckt = st->n_ckt, n_freq = st->n_freq, n = st->n_mna;
    const uint32_t nn = n * n, probe = st->ac_p.probe_node;
    const size_t total = (size_t)n_ckt * n_freq;
    const float *G_all = st->h_in[0], *C_all = st->h_in[1];
    const float *I_all = st->h_in[2], *fr_all = st->h_in[3];
    float *v_all = st->h_out[0], *bode_all = st->h_out[1];
    const size_t slot_f = 2u * (size_t)nn + 2u * (size_t)n;
    const float two_pi = (float)(2.0 * CVS_PI);
    CVS_PAR({
        float *ws = st->scratch + tid_ * slot_f;
        float *A = ws, *b = A + 2u * (size_t)nn;
        __LAPACK_int *ip = st->ipiv + tid_ * n;
        const size_t lo = part_lo(total, tid_), hi = part_lo(total, tid_ + 1u);
        for (size_t idx = lo; idx < hi; idx++) {
            const size_t c = idx / n_freq, k = idx % n_freq;
            const float *G = G_all + c * nn, *C = C_all + c * nn;
            const float *Isrc = I_all + c * 2u * n;
            const float om = two_pi * fr_all[k];
            if (use_lapack) {
                for (uint32_t r = 0u; r < n; r++) {
                    for (uint32_t col = 0u; col < n; col++) {
                        const size_t dst = 2u * ((size_t)col * n + r);
                        const size_t src = (size_t)r * n + col;
                        A[dst] = G[src];
                        A[dst + 1u] = om * C[src];
                    }
                }
                memcpy(b, Isrc, sizeof(float) * 2u * n);
                __LAPACK_int ln = (__LAPACK_int)n, nrhs = 1, info = 0;
                cgesv_(&ln, &nrhs, (__LAPACK_float_complex *)A, &ln, ip,
                       (__LAPACK_float_complex *)b, &ln, &info);
                if (info != 0) b[0] = NAN;
            } else {
                for (uint32_t i = 0u; i < nn; i++) {
                    A[2u * i] = G[i];
                    A[2u * i + 1u] = om * C[i];
                }
                memcpy(b, Isrc, sizeof(float) * 2u * n);
                if (!solve_clu_f(A, b, n)) b[0] = NAN;
            }
            memcpy(v_all + idx * 2u * n, b, sizeof(float) * 2u * n);
            const float pr = b[2u * probe], pi = b[2u * probe + 1u];
            const float m = hypotf(pr, pi);
            bode_all[2u * idx] = 20.0f * log10f(fmaxf(m, 1e-30f));
            bode_all[2u * idx + 1u] = atan2f(pi, pr);
        }
    });
}

// ---------------------------------------------------------------------------
// PDN baselines: Accelerate SparseSolve CG, 10c GCD+vDSP Jacobi, 10c GCD Cheb3
// ---------------------------------------------------------------------------

static inline void pdn_av_row(const cvs_state *st, const float *x, float *y,
                              uint32_t r)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const float *gx = st->h_in[0], *gy = st->h_in[1], *dia = st->pdn_dia;
    const size_t row = (size_t)r * nx;
    for (uint32_t c = 0u; c < nx; c++) {
        const size_t i = row + c;
        float s = dia[i] * x[i];
        if (c > 0u) s -= gx[i - 1u] * x[i - 1u];
        if (c + 1u < nx) s -= gx[i] * x[i + 1u];
        if (r > 0u) s -= gy[i - nx] * x[i - nx];
        if (r + 1u < ny) s -= gy[i] * x[i + nx];
        y[i] = s;
    }
}

static void sparse_ignore_err(const char *msg)
{
    (void)msg;
}

static bm_status base_pdn_sparse(cvs_state *st)
{
    const size_t n = (size_t)st->ny * st->nx;
    float *v = st->h_out[0];
    memset(v, 0, sizeof(float) * n);
    SparseMatrix_Float A;
    memset(&A, 0, sizeof A);
    A.structure.rowCount = (int)n;
    A.structure.columnCount = (int)n;
    A.structure.columnStarts = st->sp_cs;
    A.structure.rowIndices = st->sp_ri;
    A.structure.attributes.kind = SparseSymmetric;
    A.structure.attributes.triangle = SparseLowerTriangle;
    A.structure.blockSize = 1;
    A.data = st->sp_val;
    DenseVector_Float bv = {(int)n, st->sp_b};
    DenseVector_Float xv = {(int)n, v};
    SparseCGOptions opt;
    memset(&opt, 0, sizeof opt);
    opt.maxIterations = (int)st->max_iters;
    opt.rtol = st->pdn_p.rtol;
    opt.atol = 0.0;
    opt.reportError = sparse_ignore_err;
    const SparseIterativeStatus_t ss = SparseSolve(
        SparseConjugateGradient(opt), A, bv, xv, SparsePreconditionerDiagonal);
    if (ss != SparseIterativeConverged &&
        ss != SparseIterativeMaxIterations) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
}

static void base_pdn_gcd_vdsp(cvs_state *st)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const size_t n = (size_t)ny * nx;
    float *x = st->h_out[0];
    const float *b = st->sp_b, *dia = st->pdn_dia;
    float *r = st->pdn_r, *z = st->pdn_z, *p = st->pdn_pv, *ap = st->pdn_ap;
    const double tol2 = (double)st->pdn_p.rtol * st->pdn_p.rtol;
    memset(x, 0, sizeof(float) * n);
    memcpy(r, b, sizeof(float) * n);
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        const vDSP_Length cnt = hi - lo;
        vDSP_vdiv(dia + lo, 1, r + lo, 1, z + lo, 1, cnt);
        memcpy(p + lo, z + lo, sizeof(float) * cnt);
        float d0 = 0.0f, d1 = 0.0f;
        vDSP_dotpr(r + lo, 1, z + lo, 1, &d0, cnt);
        vDSP_dotpr(b + lo, 1, b + lo, 1, &d1, cnt);
        st->acc[tid_].d0 = (double)d0;
        st->acc[tid_].d1 = (double)d1;
    });
    double rz = 0.0, bn2 = 0.0;
    for (size_t t = 0u; t < CVS_THREADS; t++) {
        rz += st->acc[t].d0;
        bn2 += st->acc[t].d1;
    }
    uint32_t it = 0u;
    for (; it < st->max_iters; it++) {
        CVS_PAR({
            const uint32_t rlo = (uint32_t)part_lo(ny, tid_);
            const uint32_t rhi = (uint32_t)part_lo(ny, tid_ + 1u);
            for (uint32_t rr = rlo; rr < rhi; rr++) pdn_av_row(st, p, ap, rr);
            const size_t lo = (size_t)rlo * nx, hi = (size_t)rhi * nx;
            float d0 = 0.0f;
            vDSP_dotpr(p + lo, 1, ap + lo, 1, &d0, hi - lo);
            st->acc[tid_].d0 = (double)d0;
        });
        double pap = 0.0;
        for (size_t t = 0u; t < CVS_THREADS; t++) pap += st->acc[t].d0;
        if (pap <= 1e-30) break;
        const float al = (float)(rz / pap), nal = -al;
        CVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            const vDSP_Length cnt = hi - lo;
            vDSP_vsma(p + lo, 1, &al, x + lo, 1, x + lo, 1, cnt);
            vDSP_vsma(ap + lo, 1, &nal, r + lo, 1, r + lo, 1, cnt);
            vDSP_vdiv(dia + lo, 1, r + lo, 1, z + lo, 1, cnt);
            float d0 = 0.0f, d1 = 0.0f;
            vDSP_dotpr(r + lo, 1, z + lo, 1, &d0, cnt);
            vDSP_dotpr(r + lo, 1, r + lo, 1, &d1, cnt);
            st->acc[tid_].d0 = (double)d0;
            st->acc[tid_].d1 = (double)d1;
        });
        double rzn = 0.0, rr2 = 0.0;
        for (size_t t = 0u; t < CVS_THREADS; t++) {
            rzn += st->acc[t].d0;
            rr2 += st->acc[t].d1;
        }
        if (rr2 <= tol2 * bn2) {
            it++;
            break;
        }
        const float be = (float)(rzn / rz);
        rz = rzn;
        CVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            vDSP_vsma(p + lo, 1, &be, z + lo, 1, p + lo, 1, hi - lo);
        });
    }
    st->base_iters = it;
}

static void pdn_apply_cheb3(cvs_state *st, const float *r, float *z)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const size_t n = (size_t)ny * nx;
    const float *dia = st->pdn_dia;
    float *y0 = st->pdn_tmp, *ay = st->pdn_ap;
    const float inv_c = 1.0f / 1.025f;
    const float w2 = 1.8261642f, w3 = 1.7037062f;
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (size_t i = lo; i < hi; i++) y0[i] = inv_c * (r[i] / dia[i]);
    });
    CVS_PAR({
        const uint32_t rlo = (uint32_t)part_lo(ny, tid_);
        const uint32_t rhi = (uint32_t)part_lo(ny, tid_ + 1u);
        for (uint32_t rr = rlo; rr < rhi; rr++) pdn_av_row(st, y0, ay, rr);
    });
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (size_t i = lo; i < hi; i++) {
            z[i] = w2 * (y0[i] + inv_c * ((r[i] - ay[i]) / dia[i]));
        }
    });
    CVS_PAR({
        const uint32_t rlo = (uint32_t)part_lo(ny, tid_);
        const uint32_t rhi = (uint32_t)part_lo(ny, tid_ + 1u);
        for (uint32_t rr = rlo; rr < rhi; rr++) pdn_av_row(st, z, ay, rr);
    });
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        for (size_t i = lo; i < hi; i++) {
            z[i] = w3 * (z[i] + inv_c * ((r[i] - ay[i]) / dia[i])) +
                   (1.0f - w3) * y0[i];
        }
    });
}

static void base_pdn_gcd_cheb3(cvs_state *st)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const size_t n = (size_t)ny * nx;
    float *x = st->h_out[0];
    const float *b = st->sp_b;
    float *r = st->pdn_r, *z = st->pdn_z, *p = st->pdn_pv, *ap = st->pdn_ap;
    const double tol2 = (double)st->pdn_p.rtol * st->pdn_p.rtol;
    memset(x, 0, sizeof(float) * n);
    memcpy(r, b, sizeof(float) * n);
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        double bn = 0.0;
        for (size_t i = lo; i < hi; i++) bn += (double)b[i] * b[i];
        st->acc[tid_].d1 = bn;
    });
    double bn2 = 0.0;
    for (size_t t = 0u; t < CVS_THREADS; t++) bn2 += st->acc[t].d1;
    pdn_apply_cheb3(st, r, z);
    CVS_PAR({
        const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
        double d0 = 0.0;
        for (size_t i = lo; i < hi; i++) {
            p[i] = z[i];
            d0 += (double)r[i] * z[i];
        }
        st->acc[tid_].d0 = d0;
    });
    double rz = 0.0;
    for (size_t t = 0u; t < CVS_THREADS; t++) rz += st->acc[t].d0;
    uint32_t it = 0u;
    for (; it < st->max_iters; it++) {
        CVS_PAR({
            const uint32_t rlo = (uint32_t)part_lo(ny, tid_);
            const uint32_t rhi = (uint32_t)part_lo(ny, tid_ + 1u);
            for (uint32_t rr = rlo; rr < rhi; rr++) pdn_av_row(st, p, ap, rr);
            const size_t lo = (size_t)rlo * nx, hi = (size_t)rhi * nx;
            double d0 = 0.0;
            for (size_t i = lo; i < hi; i++) d0 += (double)p[i] * ap[i];
            st->acc[tid_].d0 = d0;
        });
        double pap = 0.0;
        for (size_t t = 0u; t < CVS_THREADS; t++) pap += st->acc[t].d0;
        if (pap <= 1e-30) break;
        const float al = (float)(rz / pap);
        CVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            double rr2 = 0.0;
            for (size_t i = lo; i < hi; i++) {
                x[i] = fmaf(al, p[i], x[i]);
                r[i] = fmaf(-al, ap[i], r[i]);
                rr2 += (double)r[i] * r[i];
            }
            st->acc[tid_].d1 = rr2;
        });
        double rr2 = 0.0;
        for (size_t t = 0u; t < CVS_THREADS; t++) rr2 += st->acc[t].d1;
        if (rr2 <= tol2 * bn2) {
            it++;
            break;
        }
        pdn_apply_cheb3(st, r, z);
        CVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            double d0 = 0.0;
            for (size_t i = lo; i < hi; i++) d0 += (double)r[i] * z[i];
            st->acc[tid_].d0 = d0;
        });
        double rzn = 0.0;
        for (size_t t = 0u; t < CVS_THREADS; t++) rzn += st->acc[t].d0;
        const float be = (float)(rzn / rz);
        rz = rzn;
        CVS_PAR({
            const size_t lo = part_lo(n, tid_), hi = part_lo(n, tid_ + 1u);
            for (size_t i = lo; i < hi; i++) p[i] = fmaf(be, p[i], z[i]);
        });
    }
    st->base_iters = it;
}

// ---------------------------------------------------------------------------
// MPSGraph builders: device_eval (MOSFET/Diode/BJT) & PDN 2D Jacobi-PCG
// ---------------------------------------------------------------------------

#define F32 MPSDataTypeFloat32
typedef MPSGraphTensor *mt;

static MPSGraphTensorData *mk_td(id<MTLBuffer> b, MPSShape *shape)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:b
                                                   shape:shape
                                                dataType:F32];
}

static mt mk_ph(MPSGraph *g, NSMutableArray *fe, NSMutableArray *ty,
                MPSShape *shape)
{
    mt t = [g placeholderWithShape:shape dataType:F32 name:nil];
    [fe addObject:t];
    [ty addObject:[[MPSGraphShapedType alloc] initWithShape:shape dataType:F32]];
    return t;
}

#define K(v) [g constantWithScalar:(double)(v) dataType:F32]
#define AD(a, b) [g additionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SB(a, b) [g subtractionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define ML(a, b) [g multiplicationWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define DV(a, b) [g divisionWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MXT(a, b) [g maximumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define MNT(a, b) [g minimumWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LT(a, b) [g lessThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define LE(a, b) [g lessThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GT(a, b) [g greaterThanWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define GE(a, b) [g greaterThanOrEqualToWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define AND(a, b) [g logicalANDWithPrimaryTensor:(a) secondaryTensor:(b) name:nil]
#define SEL(c, a, b)                                                           \
    [g selectWithPredicateTensor:(c)                                           \
             truePredicateTensor:(a)                                           \
            falsePredicateTensor:(b)                                           \
                            name:nil]
#define SQ(a) [g squareWithTensor:(a) name:nil]
#define SQRTV(a) [g squareRootWithTensor:(a) name:nil]
#define EXPV(a) [g exponentWithTensor:(a) name:nil]
#define LOGV(a) [g logarithmWithTensor:(a) name:nil]

static mt g_col(MPSGraph *g, mt t, NSInteger c)
{
    return [g sliceTensor:t dimension:1 start:c length:1 name:nil];
}

static mt g_shift2d(MPSGraph *g, mt v, int dim, int n, int dir)
{
    mt z = ML([g sliceTensor:v dimension:dim start:0 length:1 name:nil], K(0.0));
    if (dir > 0) {
        return [g concatTensor:[g sliceTensor:v dimension:dim start:1 length:n - 1 name:nil]
                    withTensor:z
                     dimension:dim
                          name:nil];
    }
    return [g concatTensor:z
                withTensor:[g sliceTensor:v dimension:dim start:0 length:n - 1 name:nil]
                 dimension:dim
                      name:nil];
}

static void g_diode_exp(MPSGraph *g, mt v, mt isat, mt nvt, mt vmax, mt *i_out,
                        mt *g_out)
{
    mt xlim = MNT(DV(vmax, nvt), K(60.0));
    mt x = DV(v, nvt);
    mt xc = MNT(MXT(x, K(-60.0)), xlim);
    mt ex = EXPV(xc);
    mt is_lo = LE(x, K(-60.0));
    mt is_mid = LE(x, xlim);
    mt ie_mid = ML(isat, SB(ex, K(1.0)));
    mt ie_hi = ML(isat, SB(ML(ex, AD(K(1.0), SB(x, xlim))), K(1.0)));
    mt ge = ML(DV(isat, nvt), ex);
    *i_out = SEL(is_lo, ML(isat, K(-1.0)), SEL(is_mid, ie_mid, ie_hi));
    *g_out = SEL(is_lo, K(0.0), ge);
}

static mt g_diode_cap(MPSGraph *g, mt vd, mt cj0, mt vj, mt mj)
{
    mt u = DV(vd, vj);
    mt lo_u = MXT(SB(K(1.0), u), K(1e-6));
    mt c_lo = ML(cj0, EXPV(ML(ML(mj, K(-1.0)), LOGV(lo_u))));
    mt f1 = EXPV(ML(AD(K(1.0), mj), K(0.6931471805599453)));
    mt c_hi = ML(ML(cj0, f1), AD(ML(K(0.5), SB(K(1.0), mj)), ML(mj, u)));
    return SEL(LE(cj0, K(0.0)), K(0.0), SEL(LE(u, K(0.5)), c_lo, c_hi));
}

static void build_mpsg_mos(cvs_bundle *bu, uint32_t tile)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt V = mk_ph(g, fe, ty, @[ @(tile), @4 ]);
    mt P = mk_ph(g, fe, ty, @[ @(tile), @8 ]);
    mt S = mk_ph(g, fe, ty, @[ @(tile), @1 ]);
    mt vg = g_col(g, V, 0), vd = g_col(g, V, 1), vs = g_col(g, V, 2), vb = g_col(g, V, 3);
    mt kp = g_col(g, P, 0), vth0 = g_col(g, P, 1), lam = g_col(g, P, 2), gam = g_col(g, P, 3);
    mt phi2 = g_col(g, P, 4), usub = g_col(g, P, 5), cox = g_col(g, P, 6), gmin = g_col(g, P, 7);
    mt vgs = ML(S, SB(vg, vs)), vds = ML(S, SB(vd, vs)), vbs = ML(S, SB(vb, vs));
    mt cb = ML(K(0.1), phi2), cb2 = SQ(cb), ub = SB(phi2, vbs);
    mt rb = SQRTV(AD(SQ(ub), cb2));
    mt sb = SEL(GE(ub, K(0.0)), ML(K(0.5), AD(ub, rb)), DV(ML(K(0.5), cb2), SB(rb, ub)));
    mt dsb = ML(K(0.5), AD(K(1.0), DV(ub, rb)));
    mt sb0 = ML(K(0.5), AD(phi2, SQRTV(AD(SQ(phi2), cb2))));
    mt sqb = SQRTV(sb), sqb0 = SQRTV(sb0);
    mt vth = AD(vth0, ML(gam, SB(sqb, sqb0)));
    mt dvth = DV(ML(ML(gam, K(-1.0)), dsb), ML(K(2.0), sqb));
    mt inv2u = DV(K(0.5), usub);
    mt xf = ML(SB(vgs, vth), inv2u), xr = ML(SB(SB(vgs, vds), vth), inv2u);
    mt xfc = MNT(MXT(xf, K(-80.0)), K(20.0)), xrc = MNT(MXT(xr, K(-80.0)), K(20.0));
    mt ef = EXPV(xfc), er = EXPV(xrc);
    mt qf = SEL(GT(xf, K(20.0)), xf, SEL(LT(xf, K(-20.0)), ef, LOGV(AD(K(1.0), ef))));
    mt sf = SEL(GT(xf, K(20.0)), K(1.0), SEL(LT(xf, K(-20.0)), ef, DV(ef, AD(K(1.0), ef))));
    mt qr = SEL(GT(xr, K(20.0)), xr, SEL(LT(xr, K(-20.0)), er, LOGV(AD(K(1.0), er))));
    mt sr = SEL(GT(xr, K(20.0)), K(1.0), SEL(LT(xr, K(-20.0)), er, DV(er, AD(K(1.0), er))));
    mt dif = ML(K(2.0), ML(qf, sf)), dir = ML(K(2.0), ML(qr, sr));
    mt rc = SQRTV(AD(SQ(vds), K(1.0e-4)));
    mt clm = AD(K(1.0), ML(lam, SB(rc, K(0.01))));
    mt dclm = ML(lam, DV(vds, rc));
    mt scg = ML(kp, usub), ispec = ML(K(2.0), ML(scg, usub));
    mt id_diff = SB(SQ(qf), SQ(qr));
    mt ids = ML(S, AD(ML(ML(ispec, id_diff), clm), ML(gmin, vds)));
    mt gm = ML(ML(scg, SB(dif, dir)), clm);
    mt gds = AD(AD(ML(ML(scg, dir), clm), ML(ML(ispec, id_diff), dclm)), gmin);
    mt gmb = ML(ML(gm, K(-1.0)), dvth);
    mt u2 = ML(K(2.0), usub), a = ML(u2, qf), b = ML(u2, qr), ab = AD(a, b);
    mt ab2 = SQ(ab), wch = DV(ab2, AD(ab2, SQ(u2)));
    mt ab_gt = GT(ab, K(1e-30));
    mt ra = SEL(ab_gt, DV(a, ab), K(0.5)), rbm = SEL(ab_gt, DV(b, ab), K(0.5));
    mt c23 = ML(K(2.0 / 3.0), ML(wch, cox));
    mt cgs = ML(c23, SB(K(1.0), SQ(rbm)));
    mt cgd = ML(c23, SB(K(1.0), SQ(ra)));
    mt cgb = ML(SB(K(1.0), wch), cox);
    mt out = [g concatTensors:@[ ids, gm, gds, gmb, cgs, cgd, cgb, vth ] dimension:1 name:nil];
    bundle_compile(bu, g, fe, ty, @[ out ]);
}

static void build_mpsg_dio(cvs_bundle *bu, uint32_t tile)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt V = mk_ph(g, fe, ty, @[ @(tile), @4 ]);
    mt P = mk_ph(g, fe, ty, @[ @(tile), @8 ]);
    mt vd = g_col(g, V, 0);
    mt isat = g_col(g, P, 0), nvt = g_col(g, P, 1), gmin = g_col(g, P, 2), vmax = g_col(g, P, 3);
    mt cj0 = g_col(g, P, 4), vj = g_col(g, P, 5), mj = g_col(g, P, 6), tau = g_col(g, P, 7);
    mt ie = nil, ge = nil;
    g_diode_exp(g, vd, isat, nvt, vmax, &ie, &ge);
    mt idv = AD(ie, ML(gmin, vd));
    mt gdv = AD(ge, gmin);
    mt cjv = AD(g_diode_cap(g, vd, cj0, vj, mj), ML(tau, gdv));
    mt z = ML(vd, K(0.0));
    mt out = [g concatTensors:@[ idv, gdv, cjv, vd, z, z, z, z ] dimension:1 name:nil];
    bundle_compile(bu, g, fe, ty, @[ out ]);
}

static void build_mpsg_bjt(cvs_bundle *bu, uint32_t tile)
{
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    mt V = mk_ph(g, fe, ty, @[ @(tile), @4 ]);
    mt P = mk_ph(g, fe, ty, @[ @(tile), @8 ]);
    mt S = mk_ph(g, fe, ty, @[ @(tile), @1 ]);
    mt vc = g_col(g, V, 0), vb = g_col(g, V, 1), ve = g_col(g, V, 2);
    mt isat = g_col(g, P, 0), bf = g_col(g, P, 1), br = g_col(g, P, 2), nvt = g_col(g, P, 3);
    mt vaf = g_col(g, P, 4), vmax = g_col(g, P, 5), gmin = g_col(g, P, 6), cje = g_col(g, P, 7);
    mt vbe = ML(S, SB(vb, ve)), vbc = ML(S, SB(vb, vc)), vce = SB(vbe, vbc);
    mt i_f = nil, g_f = nil, i_r = nil, g_r = nil;
    g_diode_exp(g, vbe, isat, nvt, vmax, &i_f, &g_f);
    g_diode_exp(g, vbc, isat, nvt, vmax, &i_r, &g_r);
    mt has_va = GT(vaf, K(0.0));
    mt vaf_s = SEL(has_va, vaf, K(1.0));
    mt t = SB(AD(K(1.0), DV(vce, vaf_s)), K(0.25));
    mt r = SQRTV(AD(SQ(t), K(0.01)));
    mt early_v = AD(K(0.25), SEL(GE(t, K(0.0)), ML(K(0.5), AD(t, r)), DV(K(0.005), SB(r, t))));
    mt early = SEL(has_va, early_v, K(1.0));
    mt dearly = SEL(has_va, DV(ML(K(0.5), AD(K(1.0), DV(t, r))), vaf_s), K(0.0));
    mt ibf = DV(K(1.0), bf), ibr = DV(K(1.0), br);
    mt ic = ML(S, SB(SB(ML(SB(i_f, i_r), early), ML(i_r, ibr)), ML(gmin, vbc)));
    mt ib = ML(S, AD(AD(ML(i_f, ibf), ML(i_r, ibr)), ML(gmin, AD(vbe, vbc))));
    mt ie = ML(AD(ic, ib), K(-1.0));
    mt gpi = AD(AD(ML(g_f, ibf), ML(g_r, ibr)), ML(K(2.0), gmin));
    mt gm = SB(SB(ML(SB(g_f, g_r), early), ML(g_r, ibr)), gmin);
    mt go = AD(AD(AD(ML(g_r, early), ML(SB(i_f, i_r), dearly)), ML(g_r, ibr)), gmin);
    mt gmu = AD(ML(g_r, ibr), gmin);
    mt cbe = g_diode_cap(g, vbe, cje, K(0.7), K(1.0 / 3.0));
    mt out = [g concatTensors:@[ ic, ib, gpi, gm, go, gmu, ie, cbe ] dimension:1 name:nil];
    bundle_compile(bu, g, fe, ty, @[ out ]);
}

static int build_mpsg_dev(cvs_state *st)
{
    uint32_t tile = CVS_DEV_TILE;
    if (st->n_mos > 0u && tile > st->n_mos) tile = st->n_mos;
    if (st->n_dio > 0u && tile > st->n_dio) tile = st->n_dio;
    if (st->n_bjt > 0u && tile > st->n_bjt) tile = st->n_bjt;
    if (tile == 0u) return 0;
    st->dev_tile = tile;
    st->m_tiles = (st->n_mos + tile - 1u) / tile;
    st->d_tiles = (st->n_dio + tile - 1u) / tile;
    st->b_tiles = (st->n_bjt + tile - 1u) / tile;
    build_mpsg_mos(&st->b_mos, tile);
    build_mpsg_dio(&st->b_dio, tile);
    build_mpsg_bjt(&st->b_bjt, tile);
    st->mg_in_bufs = [NSMutableArray array];
    st->mg_out_bufs = [NSMutableArray array];
    st->a_mos = (cvs_args *)calloc(st->m_tiles, sizeof(cvs_args));
    st->a_dio = (cvs_args *)calloc(st->d_tiles, sizeof(cvs_args));
    st->a_bjt = (cvs_args *)calloc(st->b_tiles, sizeof(cvs_args));
    if (st->a_mos == NULL || st->a_dio == NULL || st->a_bjt == NULL) return 0;
    MPSShape *sv = @[ @(tile), @4 ], *sp = @[ @(tile), @8 ], *ss = @[ @(tile), @1 ];
    for (uint32_t t = 0u; t < st->m_tiles; t++) {
        id<MTLBuffer> bv = alloc_shared((size_t)tile * 16u);
        id<MTLBuffer> bp = alloc_shared((size_t)tile * 32u);
        id<MTLBuffer> bs = alloc_shared((size_t)tile * 4u);
        id<MTLBuffer> bo = alloc_shared((size_t)tile * 32u);
        if (!bv || !bp || !bs || !bo) return 0;
        float *vp = (float *)bv.contents, *pp = (float *)bp.contents, *sp_ = (float *)bs.contents;
        for (uint32_t i = 0u; i < tile; i++) {
            uint32_t g = t * tile + i;
            if (g >= st->n_mos) g = st->n_mos - 1u;
            memcpy(vp + 4u * i, st->h_in[0] + 4u * (size_t)g, 16u);
            memcpy(pp + 8u * i, st->h_in[1] + 8u * (size_t)g, 32u);
            sp_[i] = st->h_type[g] == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f;
        }
        [st->mg_in_bufs addObjectsFromArray:@[ bv, bp, bs ]];
        [st->mg_out_bufs addObject:bo];
        bundle_args(&st->b_mos, @[ mk_td(bv, sv), mk_td(bp, sp), mk_td(bs, ss) ],
                    @[ mk_td(bo, sp) ], &st->a_mos[t]);
    }
    for (uint32_t t = 0u; t < st->d_tiles; t++) {
        id<MTLBuffer> bv = alloc_shared((size_t)tile * 16u);
        id<MTLBuffer> bp = alloc_shared((size_t)tile * 32u);
        id<MTLBuffer> bo = alloc_shared((size_t)tile * 32u);
        if (!bv || !bp || !bo) return 0;
        float *vp = (float *)bv.contents, *pp = (float *)bp.contents;
        for (uint32_t i = 0u; i < tile; i++) {
            uint32_t g = t * tile + i;
            if (g >= st->n_dio) g = st->n_dio - 1u;
            const size_t gi = (size_t)st->n_mos + g;
            memcpy(vp + 4u * i, st->h_in[0] + 4u * gi, 16u);
            memcpy(pp + 8u * i, st->h_in[1] + 8u * gi, 32u);
        }
        [st->mg_in_bufs addObjectsFromArray:@[ bv, bp ]];
        [st->mg_out_bufs addObject:bo];
        bundle_args(&st->b_dio, @[ mk_td(bv, sv), mk_td(bp, sp) ],
                    @[ mk_td(bo, sp) ], &st->a_dio[t]);
    }
    for (uint32_t t = 0u; t < st->b_tiles; t++) {
        id<MTLBuffer> bv = alloc_shared((size_t)tile * 16u);
        id<MTLBuffer> bp = alloc_shared((size_t)tile * 32u);
        id<MTLBuffer> bs = alloc_shared((size_t)tile * 4u);
        id<MTLBuffer> bo = alloc_shared((size_t)tile * 32u);
        if (!bv || !bp || !bs || !bo) return 0;
        float *vp = (float *)bv.contents, *pp = (float *)bp.contents, *sp_ = (float *)bs.contents;
        for (uint32_t i = 0u; i < tile; i++) {
            uint32_t g = t * tile + i;
            if (g >= st->n_bjt) g = st->n_bjt - 1u;
            const size_t gi = (size_t)st->n_mos + st->n_dio + g;
            memcpy(vp + 4u * i, st->h_in[0] + 4u * gi, 16u);
            memcpy(pp + 8u * i, st->h_in[1] + 8u * gi, 32u);
            sp_[i] = st->h_type[gi] == BM_CIRCUIT_DEV_NPN ? 1.0f : -1.0f;
        }
        [st->mg_in_bufs addObjectsFromArray:@[ bv, bp, bs ]];
        [st->mg_out_bufs addObject:bo];
        bundle_args(&st->b_bjt, @[ mk_td(bv, sv), mk_td(bp, sp), mk_td(bs, ss) ],
                    @[ mk_td(bo, sp) ], &st->a_bjt[t]);
    }
    return 1;
}

static bm_status run_mpsg_dev(cvs_state *st, cvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    for (uint32_t t = 0u; t < st->m_tiles; t++) {
        bm_status s = bundle_encode(mcb, &st->b_mos, &st->a_mos[t], c);
        if (s != BM_OK) return s;
    }
    for (uint32_t t = 0u; t < st->d_tiles; t++) {
        bm_status s = bundle_encode(mcb, &st->b_dio, &st->a_dio[t], c);
        if (s != BM_OK) return s;
    }
    for (uint32_t t = 0u; t < st->b_tiles; t++) {
        bm_status s = bundle_encode(mcb, &st->b_bjt, &st->a_bjt[t], c);
        if (s != BM_OK) return s;
    }
    return wait_mps_cb(mcb);
}

static void gather_mpsg_dev(const cvs_state *st, float *dst)
{
    const uint32_t tile = st->dev_tile;
    NSUInteger ob = 0u;
    for (uint32_t t = 0u; t < st->m_tiles; t++, ob++) {
        id<MTLBuffer> b = st->mg_out_bufs[ob];
        const uint32_t off = t * tile;
        const uint32_t cnt = st->n_mos - off < tile ? st->n_mos - off : tile;
        memcpy(dst + 8u * (size_t)off, b.contents, (size_t)cnt * 32u);
    }
    for (uint32_t t = 0u; t < st->d_tiles; t++, ob++) {
        id<MTLBuffer> b = st->mg_out_bufs[ob];
        const uint32_t off = t * tile;
        const uint32_t cnt = st->n_dio - off < tile ? st->n_dio - off : tile;
        memcpy(dst + 8u * ((size_t)st->n_mos + off), b.contents, (size_t)cnt * 32u);
    }
    for (uint32_t t = 0u; t < st->b_tiles; t++, ob++) {
        id<MTLBuffer> b = st->mg_out_bufs[ob];
        const uint32_t off = t * tile;
        const uint32_t cnt = st->n_bjt - off < tile ? st->n_bjt - off : tile;
        memcpy(dst + 8u * ((size_t)st->n_mos + st->n_dio + off), b.contents, (size_t)cnt * 32u);
    }
}

static int build_mpsg_pdn(cvs_state *st, uint32_t loop_iters)
{
    const int ny = (int)st->ny, nx = (int)st->nx;
    MPSGraph *g = [MPSGraph new];
    NSMutableArray *fe = [NSMutableArray array], *ty = [NSMutableArray array];
    MPSShape *shp = @[ @(ny), @(nx) ];
    mt GX = mk_ph(g, fe, ty, shp);
    mt GY = mk_ph(g, fe, ty, shp);
    mt GTAP = mk_ph(g, fe, ty, shp);
    mt VTAP = mk_ph(g, fe, ty, shp);
    mt IL = mk_ph(g, fe, ty, shp);
    mt gxm = [g concatTensor:[g sliceTensor:GX dimension:1 start:0 length:nx - 1 name:nil]
                  withTensor:ML([g sliceTensor:GX dimension:1 start:nx - 1 length:1 name:nil], K(0.0))
                   dimension:1
                        name:nil];
    mt gym = [g concatTensor:[g sliceTensor:GY dimension:0 start:0 length:ny - 1 name:nil]
                  withTensor:ML([g sliceTensor:GY dimension:0 start:ny - 1 length:1 name:nil], K(0.0))
                   dimension:0
                        name:nil];
    mt gxl = g_shift2d(g, gxm, 1, nx, -1);
    mt gyu = g_shift2d(g, gym, 0, ny, -1);
    mt dia = AD(AD(AD(GTAP, gxm), gxl), AD(gym, gyu));
    mt b = SB(ML(GTAP, VTAP), IL);
    mt (^applyA)(mt) = ^mt(mt v) {
        mt s = ML(dia, v);
        s = SB(s, ML(gxm, g_shift2d(g, v, 1, nx, 1)));
        s = SB(s, ML(gxl, g_shift2d(g, v, 1, nx, -1)));
        s = SB(s, ML(gym, g_shift2d(g, v, 0, ny, 1)));
        s = SB(s, ML(gyu, g_shift2d(g, v, 0, ny, -1)));
        return s;
    };
    mt (^sum2)(mt) = ^mt(mt v) {
        return [g reductionSumWithTensor:v axes:@[ @0, @1 ] name:nil];
    };
    mt x0 = ML(b, K(0.0));
    mt r0 = b;
    mt z0 = DV(r0, dia);
    mt rz0 = sum2(ML(r0, z0));
    mt its = [g constantWithScalar:(double)loop_iters dataType:MPSDataTypeInt32];
    NSArray<mt> *res = [g
        forLoopWithNumberOfIterations:its
                 initialBodyArguments:@[ x0, r0, z0, rz0 ]
                                 body:^NSArray<mt> *(mt idx, NSArray<mt> *in) {
                                     (void)idx;
                                     mt x = in[0], rr = in[1], p = in[2], rz = in[3];
                                     mt ap = applyA(p);
                                     mt pap = sum2(ML(p, ap));
                                     mt al = SEL(GT(pap, K(1e-30)), DV(rz, pap), K(0.0));
                                     mt xn = AD(x, ML(al, p));
                                     mt rn = SB(rr, ML(al, ap));
                                     mt zn = DV(rn, dia);
                                     mt rzn = sum2(ML(rn, zn));
                                     mt be = SEL(GT(rz, K(1e-30)), DV(rzn, rz), K(0.0));
                                     mt pn = AD(zn, ML(be, p));
                                     return @[ xn, rn, pn, rzn ];
                                 }
                                 name:nil];
    bundle_compile(&st->b_pdn, g, fe, ty, @[ res[0] ]);
    st->mg_pdn_out = alloc_shared((size_t)ny * (size_t)nx * 4u);
    if (st->mg_pdn_out == nil) return 0;
    bundle_args(&st->b_pdn,
                @[ mk_td(st->o_in[0], shp), mk_td(st->o_in[1], shp),
                   mk_td(st->o_in[2], shp), mk_td(st->o_in[3], shp),
                   mk_td(st->o_in[4], shp) ],
                @[ mk_td(st->mg_pdn_out, shp) ], &st->a_pdn);
    return 1;
}

static bm_status run_mpsg_pdn(cvs_state *st, cvs_cand c)
{
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
    if (mcb == nil) return BM_ERR_METAL;
    bm_status s = bundle_encode(mcb, &st->b_pdn, &st->a_pdn, c);
    if (s != BM_OK) return s;
    return wait_mps_cb(mcb);
}

// ---------------------------------------------------------------------------
// Deterministic data generators
// ---------------------------------------------------------------------------

static void gen_dev_eval(cvs_state *st)
{
    const uint32_t n = st->n_dev;
    uint32_t *tp = st->h_type;
    float *vi = st->h_in[0], *mo = st->h_in[1];
    uint64_t seed = 0xC1C01D01ull ^ ((uint64_t)n << 16);
    for (uint32_t i = 0u; i < st->n_mos; i++) {
        const int is_n = (i & 1u) == 0u;
        const float s = is_n ? 1.0f : -1.0f;
        tp[i] = is_n ? BM_CIRCUIT_DEV_NMOS : BM_CIRCUIT_DEV_PMOS;
        const float vs = (float)rng_range(&seed, -0.2, 0.2);
        const float vgs = (float)rng_range(&seed, 0.1, 1.6);
        const float vds = (float)rng_range(&seed, 0.0, 1.8);
        const float vbs = (float)rng_range(&seed, -0.6, 0.0);
        vi[4u * i + 0u] = vs + s * vgs;
        vi[4u * i + 1u] = vs + s * vds;
        vi[4u * i + 2u] = vs;
        vi[4u * i + 3u] = vs + s * vbs;
        float *p = mo + 8u * (size_t)i;
        p[0] = (float)rng_range(&seed, 2e-4, 8e-4);
        p[1] = (float)rng_range(&seed, 0.35, 0.60);
        p[2] = (float)rng_range(&seed, 0.02, 0.10);
        p[3] = (float)rng_range(&seed, 0.2, 0.5);
        p[4] = (float)rng_range(&seed, 0.6, 0.8);
        p[5] = (float)rng_range(&seed, 0.030, 0.045);
        p[6] = (float)rng_range(&seed, 5e-14, 2e-13);
        p[7] = 1e-9f;
    }
    for (uint32_t j = 0u; j < st->n_dio; j++) {
        const size_t i = (size_t)st->n_mos + j;
        tp[i] = BM_CIRCUIT_DEV_DIODE;
        vi[4u * i + 0u] = (float)rng_range(&seed, -1.5, 0.85);
        vi[4u * i + 1u] = 0.0f;
        vi[4u * i + 2u] = 0.0f;
        vi[4u * i + 3u] = 0.0f;
        float *p = mo + 8u * i;
        p[0] = (float)rng_range(&seed, 1e-14, 5e-13);
        p[1] = (float)rng_range(&seed, 0.025, 0.032);
        p[2] = 1e-9f;
        p[3] = 0.85f;
        p[4] = (float)rng_range(&seed, 1e-12, 4e-12);
        p[5] = 0.7f;
        p[6] = 0.5f;
        p[7] = 1e-11f;
    }
    for (uint32_t j = 0u; j < st->n_bjt; j++) {
        const size_t i = (size_t)st->n_mos + st->n_dio + j;
        const int is_npn = (j & 1u) == 0u;
        const float s = is_npn ? 1.0f : -1.0f;
        tp[i] = is_npn ? BM_CIRCUIT_DEV_NPN : BM_CIRCUIT_DEV_PNP;
        const float ve = (float)rng_range(&seed, -0.1, 0.1);
        const float vbe = (float)rng_range(&seed, 0.35, 0.72);
        const float vce = (float)rng_range(&seed, 0.2, 2.5);
        vi[4u * i + 0u] = ve + s * vce;
        vi[4u * i + 1u] = ve + s * vbe;
        vi[4u * i + 2u] = ve;
        vi[4u * i + 3u] = 0.0f;
        float *p = mo + 8u * i;
        p[0] = (float)rng_range(&seed, 5e-15, 5e-14);
        p[1] = (float)rng_range(&seed, 60.0, 150.0);
        p[2] = (float)rng_range(&seed, 1.5, 4.0);
        p[3] = (float)rng_range(&seed, 0.025, 0.028);
        p[4] = (float)rng_range(&seed, 40.0, 100.0);
        p[5] = 0.85f;
        p[6] = 1e-9f;
        p[7] = 5e-13f;
    }
}

static void gen_dc(cvs_state *st)
{
    const uint32_t nc = st->n_ckt, n = st->n_mna, nl = st->n_nl;
    const uint32_t nn = n * n;
    float *G_all = st->h_in[0], *I_all = st->h_in[1];
    float *nlp_all = st->h_in[2], *vi_all = st->h_in[3];
    bm_circuit_nl_topo *topo = st->h_topo;
    // Shared PVT analog chain topology: node 0 = VDD rail, nodes 1..n-1 = inverter/clamp chain
    for (uint32_t d = 0u; d < nl; d++) {
        const uint32_t dst = 1u + (d % (n - 1u));
        const uint32_t src = (dst == 1u) ? 0u : (dst - 1u);
        if ((d & 1u) == 0u) {
            topo[d] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_NMOS, (int32_t)src,
                                           (int32_t)dst, -1, -1};
        } else {
            topo[d] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_DIODE, (int32_t)dst,
                                           -1, -1, -1};
        }
    }
    uint64_t seed = 0xDC5017E1ull ^ ((uint64_t)nc << 16) ^ n;
    for (uint32_t c = 0u; c < nc; c++) {
        float *G = G_all + (size_t)c * nn;
        float *Isrc = I_all + (size_t)c * n;
        float *vi = vi_all + (size_t)c * n;
        float *np = nlp_all + (size_t)c * nl * 8u;
        memset(G, 0, sizeof(float) * nn);
        memset(Isrc, 0, sizeof(float) * n);
        const float vdd = (float)rng_range(&seed, 1.65, 1.95);
        // Node 0: VDD Norton rail
        G[0] = 2.0f;
        Isrc[0] = 2.0f * vdd;
        vi[0] = vdd;
        for (uint32_t r = 1u; r < n; r++) {
            const float g_pullup = (float)rng_range(&seed, 1.5e-3, 3.0e-3);
            const float g_gnd = (float)rng_range(&seed, 5.0e-4, 1.5e-3);
            G[(size_t)r * n + r] += g_pullup + g_gnd;
            G[0] += g_pullup;
            G[(size_t)r * n + 0u] -= g_pullup;
            G[0u * n + r] -= g_pullup;
            if (r + 1u < n) {
                const float g_c = (float)rng_range(&seed, 3.0e-4, 8.0e-4);
                G[(size_t)r * n + r] += g_c;
                G[(size_t)(r + 1u) * n + (r + 1u)] += g_c;
                G[(size_t)r * n + (r + 1u)] -= g_c;
                G[(size_t)(r + 1u) * n + r] -= g_c;
            }
            Isrc[r] = (float)rng_range(&seed, -2e-4, 4e-4);
            vi[r] = 0.5f * vdd;
        }
        for (uint32_t d = 0u; d < nl; d++) {
            float *p = np + (size_t)d * 8u;
            if (topo[d].type == BM_CIRCUIT_DEV_NMOS) {
                p[0] = (float)rng_range(&seed, 3e-4, 6e-4);
                p[1] = (float)rng_range(&seed, 0.42, 0.55);
                p[2] = 0.05f;
                p[3] = 0.0f;
                p[4] = 0.7f;
                p[5] = 0.035f;
                p[6] = 0.0f;
                p[7] = 1e-9f;
            } else {
                p[0] = (float)rng_range(&seed, 1e-13, 5e-13);
                p[1] = 0.02585f;
                p[2] = 1e-9f;
                p[3] = 0.85f;
                p[4] = 0.0f;
                p[5] = 0.7f;
                p[6] = 0.5f;
                p[7] = 0.0f;
            }
        }
    }
}

static void gen_transient(cvs_state *st)
{
    const uint32_t nc = st->n_ckt, n = st->n_mna, nl = st->n_nl;
    const uint32_t nn = n * n;
    float *G_all = st->h_in[0], *C_all = st->h_in[1];
    float *udc_all = st->h_in[2], *uac_all = st->h_in[3];
    float *nlp_all = st->h_in[4], *x0_all = st->h_in[5];
    bm_circuit_nl_topo *topo = st->h_topo;
    for (uint32_t d = 0u; d < nl; d++) {
        const uint32_t dst = 1u + (d % (n - 1u));
        const uint32_t src = (dst == 1u) ? 0u : (dst - 1u);
        if ((d & 1u) == 0u) {
            topo[d] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_NMOS, (int32_t)src,
                                           (int32_t)dst, -1, -1};
        } else {
            topo[d] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_DIODE, (int32_t)dst,
                                           -1, -1, -1};
        }
    }
    uint64_t seed = 0x7A451E47ull ^ ((uint64_t)nc << 16) ^ n;
    for (uint32_t c = 0u; c < nc; c++) {
        float *G = G_all + (size_t)c * nn, *C = C_all + (size_t)c * nn;
        float *udc = udc_all + (size_t)c * n, *uac = uac_all + (size_t)c * n;
        float *x0 = x0_all + (size_t)c * n, *np = nlp_all + (size_t)c * nl * 8u;
        memset(G, 0, sizeof(float) * nn);
        memset(C, 0, sizeof(float) * nn);
        memset(udc, 0, sizeof(float) * n);
        memset(uac, 0, sizeof(float) * n);
        for (uint32_t r = 0u; r < n; r++) {
            const float g_gnd = (float)rng_range(&seed, 0.2, 0.5);
            const float c_gnd = (float)rng_range(&seed, 0.8, 1.5);
            G[(size_t)r * n + r] += g_gnd;
            C[(size_t)r * n + r] += c_gnd;
            if (r + 1u < n) {
                const float gc = (float)rng_range(&seed, 0.15, 0.35);
                const float cc = (float)rng_range(&seed, 0.05, 0.12);
                G[(size_t)r * n + r] += gc;
                G[(size_t)(r + 1u) * n + (r + 1u)] += gc;
                G[(size_t)r * n + (r + 1u)] -= gc;
                G[(size_t)(r + 1u) * n + r] -= gc;
                C[(size_t)r * n + r] += cc;
                C[(size_t)(r + 1u) * n + (r + 1u)] += cc;
                C[(size_t)r * n + (r + 1u)] -= cc;
                C[(size_t)(r + 1u) * n + r] -= cc;
            }
            udc[r] = (r == 0u) ? (float)rng_range(&seed, 0.4, 0.7) : 0.05f;
            uac[r] = (r == 0u) ? 0.35f : 0.0f;
            x0[r] = (float)rng_range(&seed, 0.1, 0.3);
        }
        for (uint32_t d = 0u; d < nl; d++) {
            float *p = np + (size_t)d * 8u;
            if (topo[d].type == BM_CIRCUIT_DEV_NMOS) {
                p[0] = (float)rng_range(&seed, 0.05, 0.12);
                p[1] = (float)rng_range(&seed, 0.35, 0.50);
                p[2] = 0.05f;
                p[3] = 0.0f;
                p[4] = 0.7f;
                p[5] = 0.035f;
                p[6] = 0.0f;
                p[7] = 1e-9f;
            } else {
                p[0] = (float)rng_range(&seed, 1e-11, 5e-11);
                p[1] = 0.02585f;
                p[2] = 1e-9f;
                p[3] = 0.85f;
                p[4] = 0.0f;
                p[5] = 0.7f;
                p[6] = 0.5f;
                p[7] = 0.0f;
            }
        }
    }
}

static void gen_ac(cvs_state *st)
{
    const uint32_t nc = st->n_ckt, nf = st->n_freq, n = st->n_mna;
    const uint32_t nn = n * n;
    float *G_all = st->h_in[0], *C_all = st->h_in[1];
    float *I_all = st->h_in[2], *fr_all = st->h_in[3];
    for (uint32_t k = 0u; k < nf; k++) {
        const double t = nf > 1u ? (double)k / (double)(nf - 1u) : 0.0;
        fr_all[k] = (float)(10.0 * pow(1e4, t));
    }
    uint64_t seed = 0xAC5FEEB1ull ^ ((uint64_t)nc << 16) ^ n;
    for (uint32_t c = 0u; c < nc; c++) {
        float *G = G_all + (size_t)c * nn, *C = C_all + (size_t)c * nn;
        float *Isrc = I_all + (size_t)c * 2u * n;
        memset(G, 0, sizeof(float) * nn);
        memset(C, 0, sizeof(float) * nn);
        memset(Isrc, 0, sizeof(float) * 2u * n);
        for (uint32_t r = 0u; r < n; r++) {
            G[(size_t)r * n + r] += (float)rng_range(&seed, 0.3, 0.8);
            C[(size_t)r * n + r] += (float)rng_range(&seed, 1e-5, 4e-5);
            if (r + 1u < n) {
                const float gr = (float)rng_range(&seed, 0.2, 0.6);
                const float gm = (float)rng_range(&seed, -0.05, 0.05);
                G[(size_t)r * n + r] += gr;
                G[(size_t)(r + 1u) * n + (r + 1u)] += gr;
                G[(size_t)r * n + (r + 1u)] -= gr;
                G[(size_t)(r + 1u) * n + r] -= (gr + gm);
                const float cc = (float)rng_range(&seed, 2e-6, 8e-6);
                C[(size_t)r * n + r] += cc;
                C[(size_t)(r + 1u) * n + (r + 1u)] += cc;
                C[(size_t)r * n + (r + 1u)] -= cc;
                C[(size_t)(r + 1u) * n + r] -= cc;
            }
        }
        Isrc[0] = 1.0f;
        Isrc[1] = 0.0f;
    }
}

static int gen_pdn(cvs_state *st)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const size_t n = (size_t)ny * nx;
    float *gx = st->h_in[0], *gy = st->h_in[1], *gt = st->h_in[2];
    float *vt = st->h_in[3], *il = st->h_in[4];
    uint64_t seed = 0xBD4901D5ull ^ ((uint64_t)ny << 16) ^ nx;
    const uint32_t stride = 8u;
    for (uint32_t r = 0u; r < ny; r++) {
        for (uint32_t c = 0u; c < nx; c++) {
            const size_t i = (size_t)r * nx + c;
            gx[i] = (c + 1u < nx) ? (float)rng_range(&seed, 0.85, 1.25) : 0.0f;
            gy[i] = (r + 1u < ny) ? (float)rng_range(&seed, 0.85, 1.25) : 0.0f;
            const int is_bump = ((r % stride) == 0u && (c % stride) == 0u) ||
                                r == 0u || c == 0u || r + 1u == ny || c + 1u == nx;
            gt[i] = is_bump ? 4.0f : 0.0f;
            vt[i] = 1.0f + 0.01f * sinf(0.05f * (float)r + 0.03f * (float)c);
            const float dx = ((float)c / (float)nx) - 0.5f;
            const float dy = ((float)r / (float)ny) - 0.5f;
            const float hot = expf(-12.0f * (dx * dx + dy * dy));
            il[i] = 0.002f + 0.012f * hot + (float)rng_range(&seed, 0.0, 0.002);
        }
    }
    // Pre-compute diagonal, RHS b, and symmetric lower-triangle CSC for Accelerate SparseSolve
    st->pdn_dia = (float *)malloc(sizeof(float) * n);
    st->sp_b = (float *)malloc(sizeof(float) * n);
    st->pdn_r = (float *)malloc(sizeof(float) * n);
    st->pdn_z = (float *)malloc(sizeof(float) * n);
    st->pdn_pv = (float *)malloc(sizeof(float) * n);
    st->pdn_ap = (float *)malloc(sizeof(float) * n);
    st->pdn_tmp = (float *)malloc(sizeof(float) * n);
    st->sp_cs = (long *)malloc(sizeof(long) * (n + 1u));
    const size_t max_nnz = 3u * n;
    st->sp_ri = (int *)malloc(sizeof(int) * max_nnz);
    st->sp_val = (float *)malloc(sizeof(float) * max_nnz);
    if (!st->pdn_dia || !st->sp_b || !st->pdn_r || !st->pdn_z || !st->pdn_pv ||
        !st->pdn_ap || !st->pdn_tmp || !st->sp_cs || !st->sp_ri || !st->sp_val) {
        return 0;
    }
    size_t k = 0u;
    for (uint32_t r = 0u; r < ny; r++) {
        for (uint32_t c = 0u; c < nx; c++) {
            const size_t i = (size_t)r * nx + c;
            float d = gt[i];
            if (c > 0u) d += gx[i - 1u];
            if (c + 1u < nx) d += gx[i];
            if (r > 0u) d += gy[i - nx];
            if (r + 1u < ny) d += gy[i];
            st->pdn_dia[i] = d;
            st->sp_b[i] = gt[i] * vt[i] - il[i];
            st->sp_cs[i] = (long)k;
            st->sp_ri[k] = (int)i;
            st->sp_val[k] = d;
            k++;
            if (c + 1u < nx) {
                st->sp_ri[k] = (int)(i + 1u);
                st->sp_val[k] = -gx[i];
                k++;
            }
            if (r + 1u < ny) {
                st->sp_ri[k] = (int)(i + nx);
                st->sp_val[k] = -gy[i];
                k++;
            }
        }
    }
    st->sp_cs[n] = (long)k;
    st->sp_nnz = k;
    return 1;
}

// ---------------------------------------------------------------------------
// Independent pure-double verification & physics invariants
// ---------------------------------------------------------------------------

static int all_finite(const float *p, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static void verify_dev(const cvs_state *st, const float *got, int *pass,
                       char *msg, size_t msz)
{
    const size_t tot = (size_t)st->n_dev * 8u;
    if (!all_finite(got, tot)) {
        *pass = 0;
        snprintf(msg, msz, "nonfinite output");
        return;
    }
    const uint32_t step = st->n_dev > CVS_CHECK_DEVS ? st->n_dev / CVS_CHECK_DEVS : 1u;
    double err2 = 0.0, ref2 = 0.0;
    for (uint32_t i = 0u; i < st->n_dev; i += step) {
        double ref[8];
        ref_eval_device_d(st->h_type[i], st->h_in[0] + 4u * (size_t)i,
                          st->h_in[1] + 8u * (size_t)i, ref);
        for (int k = 0; k < 8; k++) {
            const double d = (double)got[8u * (size_t)i + (size_t)k] - ref[k];
            err2 += d * d;
            ref2 += ref[k] * ref[k];
        }
    }
    const double rel = sqrt(err2 / fmax(ref2, 1e-30));
    *pass = rel < 1e-4;
    snprintf(msg, msz, "rel_l2=%.2e", rel);
}

static void verify_dc(const cvs_state *st, const float *got, int *pass,
                      char *msg, size_t msz)
{
    const uint32_t nc = st->n_ckt, n = st->n_mna, nl = st->n_nl, nn = n * n;
    if (!all_finite(got, (size_t)nc * n)) {
        *pass = 0;
        snprintf(msg, msz, "nonfinite output");
        return;
    }
    const uint32_t step = nc > CVS_CHECK_CKTS ? nc / CVS_CHECK_CKTS : 1u;
    double err2 = 0.0, ref2 = 0.0, max_kcl = 0.0;
    for (uint32_t c = 0u; c < nc; c += step) {
        const float *G = st->h_in[0] + (size_t)c * nn;
        const float *Isrc = st->h_in[1] + (size_t)c * n;
        const float *np = st->h_in[2] + (size_t)c * nl * 8u;
        const float *vi = st->h_in[3] + (size_t)c * n;
        const float *v = got + (size_t)c * n;
        const double kcl = ref_dc_kcl_inf(n, nl, G, Isrc, st->h_topo, np, v);
        if (kcl > max_kcl) max_kcl = kcl;
        double ref[BM_CIRCUIT_MAX_MNA];
        ref_dc_solve_one_d(n, nl, G, Isrc, st->h_topo, np, vi, ref);
        for (uint32_t r = 0u; r < n; r++) {
            const double d = (double)v[r] - ref[r];
            err2 += d * d;
            ref2 += ref[r] * ref[r];
        }
    }
    const double rel = sqrt(err2 / fmax(ref2, 1e-30));
    *pass = (rel < 1e-4 && max_kcl < 1e-4);
    snprintf(msg, msz, "rel_l2=%.2e kcl=%.2e", rel, max_kcl);
}

static void verify_transient(const cvs_state *st, const float *xo,
                             const float *pr, int *pass, char *msg, size_t msz)
{
    const uint32_t nc = st->n_ckt, n = st->n_mna, nl = st->n_nl;
    const uint32_t ns = st->n_steps, nn = n * n;
    if (!all_finite(xo, (size_t)nc * n) || !all_finite(pr, (size_t)nc * ns)) {
        *pass = 0;
        snprintf(msg, msz, "nonfinite output");
        return;
    }
    const uint32_t step = nc > CVS_CHECK_CKTS ? nc / CVS_CHECK_CKTS : 1u;
    double err2 = 0.0, ref2 = 0.0;
    double *pref = (double *)malloc(sizeof(double) * ns);
    if (pref == NULL) {
        *pass = 0;
        snprintf(msg, msz, "oom");
        return;
    }
    for (uint32_t c = 0u; c < nc; c += step) {
        double xref[BM_CIRCUIT_MAX_MNA];
        ref_tr_solve_one_d(n, nl, ns, st->tr_p.dt, st->tr_p.omega_src,
                           st->tr_p.phi_src, st->tr_p.probe_node,
                           st->h_in[0] + (size_t)c * nn,
                           st->h_in[1] + (size_t)c * nn,
                           st->h_in[2] + (size_t)c * n,
                           st->h_in[3] + (size_t)c * n, st->h_topo,
                           st->h_in[4] + (size_t)c * nl * 8u,
                           st->h_in[5] + (size_t)c * n, xref, pref);
        for (uint32_t r = 0u; r < n; r++) {
            const double d = (double)xo[(size_t)c * n + r] - xref[r];
            err2 += d * d;
            ref2 += xref[r] * xref[r];
        }
        for (uint32_t s = 0u; s < ns; s++) {
            const double d = (double)pr[(size_t)c * ns + s] - pref[s];
            err2 += d * d;
            ref2 += pref[s] * pref[s];
        }
    }
    free(pref);
    const double rel = sqrt(err2 / fmax(ref2, 1e-30));
    *pass = rel < 1e-3;
    snprintf(msg, msz, "rel_l2=%.2e", rel);
}

static void verify_ac(const cvs_state *st, const float *vo, const float *bode,
                      int *pass, char *msg, size_t msz)
{
    const uint32_t nc = st->n_ckt, nf = st->n_freq, n = st->n_mna, nn = n * n;
    const size_t pairs = (size_t)nc * nf;
    if (!all_finite(vo, pairs * 2u * n) || !all_finite(bode, pairs * 2u)) {
        *pass = 0;
        snprintf(msg, msz, "nonfinite output");
        return;
    }
    const size_t step = pairs > CVS_CHECK_CKTS ? pairs / CVS_CHECK_CKTS : 1u;
    double err2 = 0.0, ref2 = 0.0, max_tel = 0.0;
    double Ar[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    double Ai[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    double br[BM_CIRCUIT_MAX_MNA], bi[BM_CIRCUIT_MAX_MNA];
    for (size_t idx = 0u; idx < pairs; idx += step) {
        const size_t c = idx / nf, k = idx % nf;
        const float *G = st->h_in[0] + c * nn, *C = st->h_in[1] + c * nn;
        const float *Isrc = st->h_in[2] + c * 2u * n;
        const double om = 2.0 * CVS_PI * (double)st->h_in[3][k];
        for (uint32_t i = 0u; i < nn; i++) {
            Ar[i] = (double)G[i];
            Ai[i] = om * (double)C[i];
        }
        for (uint32_t r = 0u; r < n; r++) {
            br[r] = (double)Isrc[2u * r];
            bi[r] = (double)Isrc[2u * r + 1u];
        }
        // Tellegen complex power: V^H I == V^H (G + j w C) V
        const float *v = vo + idx * 2u * n;
        double s_lhs_r = 0.0, s_lhs_i = 0.0, s_rhs_r = 0.0, s_rhs_i = 0.0;
        for (uint32_t r = 0u; r < n; r++) {
            const double vr = (double)v[2u * r], vi = (double)v[2u * r + 1u];
            s_lhs_r += vr * br[r] + vi * bi[r];
            s_lhs_i += vr * bi[r] - vi * br[r];
            double avr = 0.0, avi = 0.0;
            for (uint32_t col = 0u; col < n; col++) {
                const double xr = (double)v[2u * col], xi = (double)v[2u * col + 1u];
                const double ar = Ar[(size_t)r * n + col], ai = Ai[(size_t)r * n + col];
                avr += ar * xr - ai * xi;
                avi += ar * xi + ai * xr;
            }
            s_rhs_r += vr * avr + vi * avi;
            s_rhs_i += vr * avi - vi * avr;
        }
        const double tel =
            hypot(s_lhs_r - s_rhs_r, s_lhs_i - s_rhs_i) /
            fmax(hypot(s_lhs_r, s_lhs_i), 1e-30);
        if (tel > max_tel) max_tel = tel;
        ref_solve_clu_d(Ar, Ai, br, bi, n);
        for (uint32_t r = 0u; r < n; r++) {
            const double dr = (double)v[2u * r] - br[r];
            const double di = (double)v[2u * r + 1u] - bi[r];
            err2 += dr * dr + di * di;
            ref2 += br[r] * br[r] + bi[r] * bi[r];
        }
    }
    const double rel = sqrt(err2 / fmax(ref2, 1e-30));
    *pass = (rel < 1e-4 && max_tel < 1e-4);
    snprintf(msg, msz, "rel_l2=%.2e tellegen=%.2e", rel, max_tel);
}

static void verify_pdn(const cvs_state *st, const float *v, int *pass,
                       char *msg, size_t msz)
{
    const uint32_t ny = st->ny, nx = st->nx;
    const size_t n = (size_t)ny * nx;
    if (!all_finite(v, n)) {
        *pass = 0;
        snprintf(msg, msz, "nonfinite output");
        return;
    }
    const float *gx = st->h_in[0], *gy = st->h_in[1];
    const float *gt = st->h_in[2], *vt = st->h_in[3], *il = st->h_in[4];
    double res2 = 0.0, b2 = 0.0;
    double p_src = 0.0, p_tap = 0.0, p_edge = 0.0, p_load = 0.0;
    double vt_max = -1e30, v_max = -1e30;
    for (uint32_t r = 0u; r < ny; r++) {
        for (uint32_t c = 0u; c < nx; c++) {
            const size_t i = (size_t)r * nx + c;
            const double vi = (double)v[i];
            if (vi > v_max) v_max = vi;
            if (gt[i] > 0.0f && (double)vt[i] > vt_max) vt_max = (double)vt[i];
            double av = (double)st->pdn_dia[i] * vi;
            if (c > 0u) av -= (double)gx[i - 1u] * (double)v[i - 1u];
            if (c + 1u < nx) {
                av -= (double)gx[i] * (double)v[i + 1u];
                const double dv = vi - (double)v[i + 1u];
                p_edge += (double)gx[i] * dv * dv;
            }
            if (r > 0u) av -= (double)gy[i - nx] * (double)v[i - nx];
            if (r + 1u < ny) {
                av -= (double)gy[i] * (double)v[i + nx];
                const double dv = vi - (double)v[i + nx];
                p_edge += (double)gy[i] * dv * dv;
            }
            const double bi = (double)gt[i] * (double)vt[i] - (double)il[i];
            const double ri = bi - av;
            res2 += ri * ri;
            b2 += bi * bi;
            if (gt[i] > 0.0f) {
                const double itap = (double)gt[i] * ((double)vt[i] - vi);
                p_src += itap * (double)vt[i];
                p_tap += itap * ((double)vt[i] - vi);
            }
            p_load += vi * (double)il[i];
        }
    }
    const double rel_res = sqrt(res2 / fmax(b2, 1e-30));
    const double p_err =
        fabs(p_src - (p_tap + p_edge + p_load)) / fmax(fabs(p_src), 1e-30);
    const int maxp_ok = v_max <= vt_max + 1e-4;
    *pass = (rel_res < 1e-4 && p_err < 1e-4 && maxp_ok);
    snprintf(msg, msz, "kcl=%.2e pwr=%.2e maxp=%s", rel_res, p_err,
             maxp_ok ? "ok" : "FAIL");
}

// ---------------------------------------------------------------------------
// Drivers & prepare
// ---------------------------------------------------------------------------

static const char *cand_name(cvs_cand c, cvs_kind k)
{
    switch (c) {
    case CC_GCD: return k == CK_PDN_SOLVE ? "10c.gcd.cheb3" : "10c.gcd";
    case CC_VFORCE: return "10c.gcd+vforce";
    case CC_VDSP: return "10c.gcd+vdsp";
    case CC_LAPACK: return k == CK_AC_SWEEP ? "10c.acc.cgesv" : "10c.acc.sgesv";
    case CC_SPARSE_CG: return "acc.sparse.cg";
    case CC_MPSG_EX_L1: return "mpsg.exL1.ev";
    case CC_MPSG_EX_L0: return "mpsg.exL0.ev";
    case CC_MPSG_L1: return "mpsg.L1.ev";
    case CC_MPSG_L0: return "mpsg.L0.ev";
    }
    return "?";
}

static bm_status run_ours_once(cvs_state *st, bm_circuit_info *info)
{
    switch (st->kind) {
    case CK_DEV_EVAL:
        return bm_gpu_circuit_device_eval_f32(
            st->ctx, (__bridge void *)st->o_in[0], (__bridge void *)st->o_in[1],
            (__bridge void *)st->o_in[2], (__bridge void *)st->o_out[0],
            &st->dev_p, info);
    case CK_DC_HETERO:
    case CK_DC_GPU:
        return bm_gpu_circuit_dc_solve_f32(
            st->ctx, (__bridge void *)st->o_in[0], (__bridge void *)st->o_in[1],
            (__bridge void *)st->o_in[2], (__bridge void *)st->o_in[3],
            (__bridge void *)st->o_in[4], (__bridge void *)st->o_out[0],
            &st->dc_p, info);
    case CK_TRANSIENT:
        return bm_gpu_circuit_transient_f32(
            st->ctx, (__bridge void *)st->o_in[0], (__bridge void *)st->o_in[1],
            (__bridge void *)st->o_in[2], (__bridge void *)st->o_in[3],
            (__bridge void *)st->o_in[4], (__bridge void *)st->o_in[5],
            (__bridge void *)st->o_in[6], (__bridge void *)st->o_out[0],
            (__bridge void *)st->o_out[1], &st->tr_p, info);
    case CK_AC_SWEEP:
        return bm_gpu_circuit_ac_sweep_f32(
            st->ctx, (__bridge void *)st->o_in[0], (__bridge void *)st->o_in[1],
            (__bridge void *)st->o_in[2], (__bridge void *)st->o_in[3],
            (__bridge void *)st->o_out[0], (__bridge void *)st->o_out[1],
            &st->ac_p, info);
    case CK_PDN_SOLVE:
        return bm_gpu_circuit_pdn_solve_f32(
            st->ctx, (__bridge void *)st->o_in[0], (__bridge void *)st->o_in[1],
            (__bridge void *)st->o_in[2], (__bridge void *)st->o_in[3],
            (__bridge void *)st->o_in[4], NULL, NULL, NULL,
            (__bridge void *)st->o_out[0], &st->pdn_p, info);
    }
    return BM_ERR_ARG;
}

static bm_status run_base_once(cvs_state *st, cvs_cand c)
{
    switch (st->kind) {
    case CK_DEV_EVAL:
        if (is_mpsg(c)) return run_mpsg_dev(st, c);
        if (c == CC_VFORCE) {
            base_dev_vforce(st);
            return BM_OK;
        }
        base_dev_gcd(st);
        return BM_OK;
    case CK_DC_HETERO:
    case CK_DC_GPU:
        base_dc(st, c == CC_LAPACK);
        return BM_OK;
    case CK_TRANSIENT:
        base_transient(st, c == CC_LAPACK);
        return BM_OK;
    case CK_AC_SWEEP:
        base_ac(st, c == CC_LAPACK);
        return BM_OK;
    case CK_PDN_SOLVE:
        if (is_mpsg(c)) return run_mpsg_pdn(st, c);
        if (c == CC_SPARSE_CG) return base_pdn_sparse(st);
        if (c == CC_VDSP) {
            base_pdn_gcd_vdsp(st);
            return BM_OK;
        }
        base_pdn_gcd_cheb3(st);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static bm_status cvs_sample(void *state, int side, uint32_t calls, uint64_t *ns)
{
    @autoreleasepool {
        cvs_state *st = (cvs_state *)state;
        const uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t k = 0u; k < calls; k++) {
            bm_status s = (side == VS_OURS) ? run_ours_once(st, NULL)
                                            : run_base_once(st, st->base);
            if (s != BM_OK) return s;
        }
        *ns = bm_cpu_now_ns() - t0;
        return BM_OK;
    }
}

bm_status vs_circuit_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            return BM_ERR_ARG;
        }
        cvs_kind kind;
        int want_dims = 0;
        if (strcmp(request->name, "circuit.hetero.device_eval.f32") == 0) {
            kind = CK_DEV_EVAL;
            want_dims = 1;
        } else if (strcmp(request->name, "circuit.hetero.dc_solve.f32") == 0) {
            kind = CK_DC_HETERO;
            want_dims = 2;
        } else if (strcmp(request->name, "gpu.circuit.transient.f32") == 0) {
            kind = CK_TRANSIENT;
            want_dims = 3;
        } else if (strcmp(request->name, "circuit.hetero.ac_sweep.f32") == 0) {
            kind = CK_AC_SWEEP;
            want_dims = 3;
        } else if (strcmp(request->name, "gpu.circuit.pdn_solve.f32") == 0) {
            kind = CK_PDN_SOLVE;
            want_dims = 3;
        } else if (strcmp(request->name, "gpu.circuit.dc_solve.f32") == 0) {
            kind = CK_DC_GPU;
            want_dims = 2;
        } else {
            snprintf(message, message_size, "unknown circuit case '%s'",
                     request->name);
            return BM_ERR_ARG;
        }
        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimension(s)",
                     request->name, want_dims);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0u ||
                request->dims[i] > (uint64_t)UINT32_MAX - 1u) {
                snprintf(message, message_size,
                         "dimension %d out of range", i);
                return BM_ERR_RANGE;
            }
        }

        // Case-specific range & 6 GiB memory budget guards
        uint64_t est_bytes = 0u;
        uint32_t d0 = (uint32_t)request->dims[0];
        uint32_t d1 = want_dims >= 2 ? (uint32_t)request->dims[1] : 0u;
        uint32_t d2 = want_dims >= 3 ? (uint32_t)request->dims[2] : 0u;
        if (kind == CK_DEV_EVAL) {
            if (d0 < 4u || d0 > BM_CIRCUIT_MAX_DEVICES) {
                snprintf(message, message_size, "n_dev must be in [4, %u]",
                         BM_CIRCUIT_MAX_DEVICES);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)d0 * (4u + 16u + 32u + 32u) * 3u;
        } else if (kind == CK_DC_HETERO || kind == CK_DC_GPU) {
            if (d0 > BM_CIRCUIT_MAX_CIRCUITS || d1 < 4u ||
                d1 > BM_CIRCUIT_MAX_MNA) {
                snprintf(message, message_size,
                         "want N_ckt in [1, %u] and N_mna in [4, %u]",
                         BM_CIRCUIT_MAX_CIRCUITS, BM_CIRCUIT_MAX_MNA);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)d0 * ((uint64_t)d1 * d1 * 4u + (uint64_t)d1 * 44u) * 2u;
        } else if (kind == CK_TRANSIENT) {
            if (d0 > BM_CIRCUIT_MAX_CIRCUITS || d1 < 4u ||
                d1 > BM_CIRCUIT_MAX_MNA || d2 > BM_CIRCUIT_MAX_STEPS) {
                snprintf(message, message_size,
                         "want N_ckt in [1, %u], N_mna in [4, %u], N_steps in [1, %u]",
                         BM_CIRCUIT_MAX_CIRCUITS, BM_CIRCUIT_MAX_MNA,
                         BM_CIRCUIT_MAX_STEPS);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)d0 *
                        (2u * (uint64_t)d1 * d1 * 4u + (uint64_t)d1 * 40u +
                         (uint64_t)d2 * 4u) * 2u;
        } else if (kind == CK_AC_SWEEP) {
            if (d0 > BM_CIRCUIT_MAX_CIRCUITS || d1 > BM_CIRCUIT_MAX_FREQS ||
                d2 < 4u || d2 > BM_CIRCUIT_MAX_MNA ||
                (uint64_t)d0 * d1 > 16777216ull) {
                snprintf(message, message_size,
                         "want N_ckt in [1, %u], N_freq in [1, %u], N_mna in [4, %u]",
                         BM_CIRCUIT_MAX_CIRCUITS, BM_CIRCUIT_MAX_FREQS,
                         BM_CIRCUIT_MAX_MNA);
                return BM_ERR_RANGE;
            }
            est_bytes = ((uint64_t)d0 * d2 * d2 * 8u +
                         (uint64_t)d0 * d1 * (d2 * 8u + 8u)) * 2u;
        } else {
            if (d0 < 4u || d0 > BM_CIRCUIT_MAX_PDN_DIM || d1 < 4u ||
                d1 > BM_CIRCUIT_MAX_PDN_DIM ||
                (uint64_t)d0 * d1 > BM_CIRCUIT_MAX_PDN_NODES ||
                d2 > BM_CIRCUIT_MAX_PDN_ITERS) {
                snprintf(message, message_size,
                         "want Ny,Nx in [4, %u] and max_iters in [1, %u]",
                         BM_CIRCUIT_MAX_PDN_DIM, BM_CIRCUIT_MAX_PDN_ITERS);
                return BM_ERR_RANGE;
            }
            est_bytes = (uint64_t)d0 * d1 * 96u;
        }
        if (est_bytes > CVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "size exceeds 6 GiB memory budget (est %.2f GiB)",
                     (double)est_bytes / (double)(1ull << 30));
            return BM_ERR_MEMORY;
        }

        bm_status ms = cvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;
        cvs_state *st = (cvs_state *)calloc(1u, sizeof *st);
        if (st == NULL) return BM_ERR_MEMORY;
        st->kind = kind;

        const bm_circuit_mode mode =
            (kind == CK_DEV_EVAL || kind == CK_DC_HETERO || kind == CK_AC_SWEEP)
                ? BM_CIRCUIT_HETERO
                : BM_CIRCUIT_GPU;
        ms = bm_gpu_circuit_create((__bridge void *)g_cvs_dev,
                                   (__bridge void *)g_cvs_q, mode, &st->ctx,
                                   message, message_size);
        if (ms != BM_OK) {
            cvs_release(st);
            return ms;
        }

        cvs_cand cands[CVS_MAX_CANDS];
        int nc = 0;

        if (kind == CK_DEV_EVAL) {
            st->n_dev = d0;
            st->n_mos = d0 / 2u;
            st->n_dio = d0 / 4u;
            st->n_bjt = d0 - st->n_mos - st->n_dio;
            st->dev_p = (bm_circuit_device_params){d0, 0u, 0u};
            st->h_type = (uint32_t *)malloc((size_t)d0 * 4u);
            st->h_in[0] = (float *)malloc((size_t)d0 * 16u);
            st->h_in[1] = (float *)malloc((size_t)d0 * 32u);
            st->h_out[0] = (float *)malloc((size_t)d0 * 32u);
            st->scratch = (float *)malloc(sizeof(float) * CVS_THREADS * 10u * CVS_VFORCE_STRIP);
            st->o_in[0] = alloc_shared((size_t)d0 * 4u);
            st->o_in[1] = alloc_shared((size_t)d0 * 16u);
            st->o_in[2] = alloc_shared((size_t)d0 * 32u);
            st->o_out[0] = alloc_shared((size_t)d0 * 32u);
            if (!st->h_type || !st->h_in[0] || !st->h_in[1] || !st->h_out[0] ||
                !st->scratch || !st->o_in[0] || !st->o_in[1] || !st->o_in[2] ||
                !st->o_out[0]) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            gen_dev_eval(st);
            memcpy(st->o_in[0].contents, st->h_type, (size_t)d0 * 4u);
            memcpy(st->o_in[1].contents, st->h_in[0], (size_t)d0 * 16u);
            memcpy(st->o_in[2].contents, st->h_in[1], (size_t)d0 * 32u);
            st->has_mpsg = build_mpsg_dev(st);
            cands[nc++] = CC_MPSG_EX_L1;
            cands[nc++] = CC_MPSG_EX_L0;
            cands[nc++] = CC_MPSG_L1;
            cands[nc++] = CC_MPSG_L0;
            cands[nc++] = CC_VFORCE;
            cands[nc++] = CC_GCD;
        } else if (kind == CK_DC_HETERO || kind == CK_DC_GPU) {
            st->n_ckt = d0;
            st->n_mna = d1;
            st->n_nl = d1;
            const uint32_t nn = d1 * d1;
            st->dc_p = (bm_circuit_dc_params){
                d0, d1, d1, d1, 25u, 1e-5f, 1e-5f, 2.0f, 0u,
                BM_CIRCUIT_FLAG_PNJLIM | BM_CIRCUIT_FLAG_SHARED_TOPO};
            st->h_topo = (bm_circuit_nl_topo *)malloc(sizeof(bm_circuit_nl_topo) * d1);
            st->h_in[0] = (float *)malloc((size_t)d0 * nn * 4u);
            st->h_in[1] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_in[2] = (float *)malloc((size_t)d0 * d1 * 32u);
            st->h_in[3] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_out[0] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->scratch = (float *)malloc(sizeof(float) * CVS_THREADS * (2u * nn + 3u * d1));
            st->ipiv = (__LAPACK_int *)malloc(sizeof(__LAPACK_int) * CVS_THREADS * d1);
            st->o_in[0] = alloc_shared((size_t)d0 * nn * 4u);
            st->o_in[1] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_in[2] = alloc_shared(sizeof(bm_circuit_nl_topo) * d1);
            st->o_in[3] = alloc_shared((size_t)d0 * d1 * 32u);
            st->o_in[4] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_out[0] = alloc_shared((size_t)d0 * d1 * 4u);
            if (!st->h_topo || !st->h_in[0] || !st->h_in[1] || !st->h_in[2] ||
                !st->h_in[3] || !st->h_out[0] || !st->scratch || !st->ipiv ||
                !st->o_in[0] || !st->o_in[1] || !st->o_in[2] || !st->o_in[3] ||
                !st->o_in[4] || !st->o_out[0]) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            gen_dc(st);
            memcpy(st->o_in[0].contents, st->h_in[0], (size_t)d0 * nn * 4u);
            memcpy(st->o_in[1].contents, st->h_in[1], (size_t)d0 * d1 * 4u);
            memcpy(st->o_in[2].contents, st->h_topo, sizeof(bm_circuit_nl_topo) * d1);
            memcpy(st->o_in[3].contents, st->h_in[2], (size_t)d0 * d1 * 32u);
            memcpy(st->o_in[4].contents, st->h_in[3], (size_t)d0 * d1 * 4u);
            cands[nc++] = CC_LAPACK;
            cands[nc++] = CC_GCD;
        } else if (kind == CK_TRANSIENT) {
            st->n_ckt = d0;
            st->n_mna = d1;
            st->n_nl = d1 / 2u;
            st->n_steps = d2;
            const uint32_t nn = d1 * d1, nl = st->n_nl;
            st->tr_p = (bm_circuit_transient_params){
                d0, d1, nl, d2, BM_CIRCUIT_INTEG_TRBDF2, 0.05f, 3.0f, 0.0f,
                12u, 1e-5f, 1e-5f, 2.0f, d1 - 1u, 0u,
                BM_CIRCUIT_FLAG_SHARED_TOPO};
            st->h_topo = (bm_circuit_nl_topo *)malloc(sizeof(bm_circuit_nl_topo) * nl);
            st->h_in[0] = (float *)malloc((size_t)d0 * nn * 4u);
            st->h_in[1] = (float *)malloc((size_t)d0 * nn * 4u);
            st->h_in[2] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_in[3] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_in[4] = (float *)malloc((size_t)d0 * nl * 32u);
            st->h_in[5] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_out[0] = (float *)malloc((size_t)d0 * d1 * 4u);
            st->h_out[1] = (float *)malloc((size_t)d0 * d2 * 4u);
            st->scratch = (float *)malloc(sizeof(float) * CVS_THREADS * (3u * nn + 8u * d1));
            st->ipiv = (__LAPACK_int *)malloc(sizeof(__LAPACK_int) * CVS_THREADS * d1);
            st->o_in[0] = alloc_shared((size_t)d0 * nn * 4u);
            st->o_in[1] = alloc_shared((size_t)d0 * nn * 4u);
            st->o_in[2] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_in[3] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_in[4] = alloc_shared(sizeof(bm_circuit_nl_topo) * nl);
            st->o_in[5] = alloc_shared((size_t)d0 * nl * 32u);
            st->o_in[6] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_out[0] = alloc_shared((size_t)d0 * d1 * 4u);
            st->o_out[1] = alloc_shared((size_t)d0 * d2 * 4u);
            if (!st->h_topo || !st->h_in[0] || !st->h_in[1] || !st->h_in[2] ||
                !st->h_in[3] || !st->h_in[4] || !st->h_in[5] || !st->h_out[0] ||
                !st->h_out[1] || !st->scratch || !st->ipiv || !st->o_in[0] ||
                !st->o_in[1] || !st->o_in[2] || !st->o_in[3] || !st->o_in[4] ||
                !st->o_in[5] || !st->o_in[6] || !st->o_out[0] || !st->o_out[1]) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            gen_transient(st);
            memcpy(st->o_in[0].contents, st->h_in[0], (size_t)d0 * nn * 4u);
            memcpy(st->o_in[1].contents, st->h_in[1], (size_t)d0 * nn * 4u);
            memcpy(st->o_in[2].contents, st->h_in[2], (size_t)d0 * d1 * 4u);
            memcpy(st->o_in[3].contents, st->h_in[3], (size_t)d0 * d1 * 4u);
            memcpy(st->o_in[4].contents, st->h_topo, sizeof(bm_circuit_nl_topo) * nl);
            memcpy(st->o_in[5].contents, st->h_in[4], (size_t)d0 * nl * 32u);
            memcpy(st->o_in[6].contents, st->h_in[5], (size_t)d0 * d1 * 4u);
            cands[nc++] = CC_LAPACK;
            cands[nc++] = CC_GCD;
        } else if (kind == CK_AC_SWEEP) {
            st->n_ckt = d0;
            st->n_freq = d1;
            st->n_mna = d2;
            const uint32_t nn = d2 * d2;
            const size_t pairs = (size_t)d0 * d1;
            st->ac_p = (bm_circuit_ac_params){d0, d1, d2, d2 - 1u, 0u, 0u};
            st->h_in[0] = (float *)malloc((size_t)d0 * nn * 4u);
            st->h_in[1] = (float *)malloc((size_t)d0 * nn * 4u);
            st->h_in[2] = (float *)malloc((size_t)d0 * d2 * 8u);
            st->h_in[3] = (float *)malloc((size_t)d1 * 4u);
            st->h_out[0] = (float *)malloc(pairs * d2 * 8u);
            st->h_out[1] = (float *)malloc(pairs * 8u);
            st->scratch = (float *)malloc(sizeof(float) * CVS_THREADS * (2u * nn + 2u * d2));
            st->ipiv = (__LAPACK_int *)malloc(sizeof(__LAPACK_int) * CVS_THREADS * d2);
            st->o_in[0] = alloc_shared((size_t)d0 * nn * 4u);
            st->o_in[1] = alloc_shared((size_t)d0 * nn * 4u);
            st->o_in[2] = alloc_shared((size_t)d0 * d2 * 8u);
            st->o_in[3] = alloc_shared((size_t)d1 * 4u);
            st->o_out[0] = alloc_shared(pairs * d2 * 8u);
            st->o_out[1] = alloc_shared(pairs * 8u);
            if (!st->h_in[0] || !st->h_in[1] || !st->h_in[2] || !st->h_in[3] ||
                !st->h_out[0] || !st->h_out[1] || !st->scratch || !st->ipiv ||
                !st->o_in[0] || !st->o_in[1] || !st->o_in[2] || !st->o_in[3] ||
                !st->o_out[0] || !st->o_out[1]) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            gen_ac(st);
            memcpy(st->o_in[0].contents, st->h_in[0], (size_t)d0 * nn * 4u);
            memcpy(st->o_in[1].contents, st->h_in[1], (size_t)d0 * nn * 4u);
            memcpy(st->o_in[2].contents, st->h_in[2], (size_t)d0 * d2 * 8u);
            memcpy(st->o_in[3].contents, st->h_in[3], (size_t)d1 * 4u);
            cands[nc++] = CC_LAPACK;
            cands[nc++] = CC_GCD;
        } else {
            st->ny = d0;
            st->nx = d1;
            st->max_iters = d2;
            const size_t n = (size_t)d0 * d1;
            st->pdn_p = (bm_circuit_pdn_params){
                d0, d1, d2, 1e-5f, 0.0f, 0u, BM_CIRCUIT_FLAG_PDN_CHEBYSHEV};
            for (int i = 0; i < 5; i++) {
                st->h_in[i] = (float *)malloc(n * 4u);
                st->o_in[i] = alloc_shared(n * 4u);
                if (!st->h_in[i] || !st->o_in[i]) {
                    cvs_release(st);
                    return BM_ERR_MEMORY;
                }
            }
            st->h_out[0] = (float *)malloc(n * 4u);
            st->o_out[0] = alloc_shared(n * 4u);
            if (!st->h_out[0] || !st->o_out[0] || !gen_pdn(st)) {
                cvs_release(st);
                return BM_ERR_MEMORY;
            }
            for (int i = 0; i < 5; i++) memcpy(st->o_in[i].contents, st->h_in[i], n * 4u);
            base_pdn_gcd_vdsp(st);
            const uint32_t mpsg_it = st->base_iters > 0u ? st->base_iters : d2;
            st->has_mpsg = build_mpsg_pdn(st, mpsg_it);
            cands[nc++] = CC_SPARSE_CG;
            cands[nc++] = CC_MPSG_EX_L1;
            cands[nc++] = CC_MPSG_EX_L0;
            cands[nc++] = CC_MPSG_L1;
            cands[nc++] = CC_MPSG_L0;
            cands[nc++] = CC_VDSP;
            cands[nc++] = CC_GCD;
        }

        // Run ours once with diagnostics & verify
        bm_circuit_info info;
        memset(&info, 0, sizeof info);
        ms = run_ours_once(st, &info);
        if (ms != BM_OK) {
            snprintf(message, message_size, "ours failed (%d)", (int)ms);
            cvs_release(st);
            return ms;
        }
        float *o0 = (float *)st->o_out[0].contents;
        float *o1 = st->o_out[1] ? (float *)st->o_out[1].contents : NULL;
        if (request->corrupt == VS_OURS) o0[0] = NAN;
        switch (kind) {
        case CK_DEV_EVAL:
            verify_dev(st, o0, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                       sizeof pair->check[VS_OURS]);
            break;
        case CK_DC_HETERO:
        case CK_DC_GPU:
            verify_dc(st, o0, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                      sizeof pair->check[VS_OURS]);
            break;
        case CK_TRANSIENT:
            verify_transient(st, o0, o1, &pair->check_pass[VS_OURS],
                             pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
            break;
        case CK_AC_SWEEP:
            verify_ac(st, o0, o1, &pair->check_pass[VS_OURS],
                      pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
            break;
        case CK_PDN_SOLVE:
            verify_pdn(st, o0, &pair->check_pass[VS_OURS], pair->check[VS_OURS],
                       sizeof pair->check[VS_OURS]);
            break;
        }
        if (kind == CK_PDN_SOLVE || kind == CK_DC_HETERO || kind == CK_DC_GPU) {
            const size_t used = strlen(pair->check[VS_OURS]);
            snprintf(pair->check[VS_OURS] + used,
                     sizeof pair->check[VS_OURS] - used, " iters=%u",
                     info.iters_used);
        }

        // Trial all baseline candidates and pick fastest passing
        double best_shown = INFINITY;
        int best = -1, best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';
        for (int ci = 0; ci < nc; ci++) {
            const cvs_cand c = cands[ci];
            if (is_mpsg(c) && !st->has_mpsg) continue;
            const uint64_t v0 = bm_cpu_now_ns();
            bm_status bs = run_base_once(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - v0;
            int cp = 0;
            char cc[160] = "failed";
            if (bs == BM_OK) {
                float *b0 = st->h_out[0];
                float *b1 = st->h_out[1];
                if (kind == CK_DEV_EVAL && is_mpsg(c)) gather_mpsg_dev(st, b0);
                if (kind == CK_PDN_SOLVE && is_mpsg(c)) {
                    memcpy(b0, st->mg_pdn_out.contents,
                           (size_t)st->ny * st->nx * 4u);
                }
                if (request->corrupt == VS_BASE) b0[0] = NAN;
                switch (kind) {
                case CK_DEV_EVAL:
                    verify_dev(st, b0, &cp, cc, sizeof cc);
                    break;
                case CK_DC_HETERO:
                case CK_DC_GPU:
                    verify_dc(st, b0, &cp, cc, sizeof cc);
                    break;
                case CK_TRANSIENT:
                    verify_transient(st, b0, b1, &cp, cc, sizeof cc);
                    break;
                case CK_AC_SWEEP:
                    verify_ac(st, b0, b1, &cp, cc, sizeof cc);
                    break;
                case CK_PDN_SOLVE:
                    verify_pdn(st, b0, &cp, cc, sizeof cc);
                    break;
                }
            }
            double med = INFINITY;
            if (bs == BM_OK && (cp || request->corrupt == VS_BASE)) {
                if (verify_ns >= 1000000000ull) {
                    med = (double)verify_ns;
                } else {
                    const uint64_t w0 = bm_cpu_now_ns();
                    int wr = 0;
                    while (wr < 1 ||
                           (bm_cpu_now_ns() - w0 < CVS_TRIAL_WARM_NS && wr < 3)) {
                        if (run_base_once(st, c) != BM_OK) break;
                        wr++;
                    }
                    double smp[CVS_TRIAL_SAMPLES];
                    int ok = 1;
                    for (int r = 0; r < CVS_TRIAL_SAMPLES; r++) {
                        const uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_once(st, c) != BM_OK) {
                            ok = 0;
                            break;
                        }
                        smp[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok) {
                        qsort(smp, CVS_TRIAL_SAMPLES, sizeof(double), cmp_double);
                        med = smp[CVS_TRIAL_SAMPLES / 2];
                    }
                }
            }
            if (tpos + 32u < sizeof pair->trials) {
                const int nw = snprintf(pair->trials + tpos,
                                        sizeof pair->trials - tpos, "%s%s=%.4g",
                                        tpos > 0u ? " " : "",
                                        cand_name(c, kind), med);
                if (nw > 0) {
                    const size_t avail = sizeof pair->trials - 1u - tpos;
                    tpos += (size_t)nw < avail ? (size_t)nw : avail;
                }
            }
            const double sh = isfinite(med) ? shown_4g(med) : INFINITY;
            if ((cp && (!best_pass || sh < best_shown)) || best < 0) {
                best_shown = sh;
                best = ci;
                best_pass = cp;
                snprintf(best_chk, sizeof best_chk, "%s", cc);
            }
        }
        if (best < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            cvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base = cands[best];
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(st->base, kind));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Ideal memory traffic and arithmetic counts
        switch (kind) {
        case CK_DEV_EVAL:
            pair->bytes = (double)st->n_dev * 84.0;
            pair->flops = (double)st->n_dev * 56.0;
            break;
        case CK_DC_HETERO:
        case CK_DC_GPU: {
            const double dn = (double)st->n_mna;
            const double nr = (double)(info.total_nr_iters > 0u
                                           ? info.total_nr_iters
                                           : st->n_ckt * 6u);
            pair->bytes = (double)st->n_ckt * (dn * dn * 4.0 + dn * 44.0);
            pair->flops = nr * ((2.0 / 3.0) * dn * dn * dn + 2.0 * dn * dn +
                                (double)st->n_nl * 50.0);
            break;
        }
        case CK_TRANSIENT: {
            const double dn = (double)st->n_mna;
            const double nr = (double)(info.total_nr_iters > 0u
                                           ? info.total_nr_iters
                                           : st->n_ckt * st->n_steps * 6u);
            pair->bytes = (double)st->n_ckt *
                          (2.0 * dn * dn * 4.0 + dn * 40.0 +
                           (double)st->n_steps * 4.0);
            pair->flops = nr * ((2.0 / 3.0) * dn * dn * dn + 2.0 * dn * dn +
                                (double)st->n_nl * 50.0);
            break;
        }
        case CK_AC_SWEEP: {
            const double dn = (double)st->n_mna;
            const double pairs = (double)st->n_ckt * (double)st->n_freq;
            pair->bytes = (double)st->n_ckt * (2.0 * dn * dn * 4.0 + dn * 8.0) +
                          pairs * (dn * 8.0 + 8.0);
            pair->flops = pairs * ((8.0 / 3.0) * dn * dn * dn + 8.0 * dn * dn);
            break;
        }
        case CK_PDN_SOLVE: {
            const double nodes = (double)st->ny * (double)st->nx;
            const double iters = (double)(info.iters_used > 0u ? info.iters_used : 1u);
            pair->bytes = nodes * 24.0 * (1.0 + 3.0 * iters);
            pair->flops = nodes * (10.0 + 48.0 * iters);
            break;
        }
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        return BM_OK;
    }
}
