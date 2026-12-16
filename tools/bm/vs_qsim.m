// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/qsim.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define QSIMVS_CPU_THREADS 10u
#define QSIMVS_TRIAL_SAMPLES 3
#define QSIMVS_TRIAL_WARM_NS 15000000ull
#define QSIMVS_SPIN_TIMEOUT_NS 60000000000ull
#define QSIMVS_MAX_CANDS 8
#define QSIMVS_MAX_RAM_BYTES (6ull << 30)
#define QSIMVS_MAX_QUBITS 28u
#define QSIMVS_PI_D 3.14159265358979323846264338327950288

typedef enum qsimvs_kind {
    QVS_GATE2Q = 0,
    QVS_GPU_CIRCUIT = 1,
    QVS_HETERO_CIRCUIT = 2,
    QVS_GPU_QFT = 3,
    QVS_HETERO_PAULI = 4,
    QVS_GPU_ADJOINT = 5,
} qsimvs_kind;

typedef enum qsimvs_cand {
    QC_GCD_10C = 0,
    QC_VDSP_10C = 1,
    QC_CPU_1T = 2,
    QC_MPSG_L1 = 3,
    QC_MPSG_L0 = 4,
    QC_MPSG_EX_L1 = 5,
    QC_MPSG_EX_L0 = 6,
} qsimvs_cand;

static id<MTLDevice> g_qvs_dev;
static id<MTLCommandQueue> g_qvs_q;
static id<MTLSharedEvent> g_qvs_ev;
static uint64_t g_qvs_sig;

static bm_status qvs_open_metal(char *message, size_t message_size)
{
    if (g_qvs_dev != nil) return BM_OK;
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
    g_qvs_dev = dev;
    g_qvs_q = q;
    g_qvs_ev = ev;
    return BM_OK;
}

static inline int is_mpsg_cand(qsimvs_cand c)
{
    return c >= QC_MPSG_L1 && c <= QC_MPSG_EX_L0;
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

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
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
    return [g_qvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static bm_status wait_mps_cb(MPSCommandBuffer *mcb)
{
    const uint64_t sig = ++g_qvs_sig;
    [mcb encodeSignalEvent:g_qvs_ev value:sig];
    [mcb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (g_qvs_ev.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > QSIMVS_SPIN_TIMEOUT_NS) {
            [mcb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    return mcb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

// Strict && verification on 100% of elements.
static void check_c32_strict(const bm_qsim_c32 *got, const double *ref_re,
                             const double *ref_im, size_t n, double tol_rel,
                             double tol_abs_scale, int *pass, double *rel_out,
                             double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double gr = (double)got[i].re, gi = (double)got[i].im;
        const double rr = ref_re[i], ri = ref_im[i];
        if (!isfinite(gr) || !isfinite(gi) || !isfinite(rr) || !isfinite(ri)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        const double dr = gr - rr, di = gi - ri;
        const double de2 = dr * dr + di * di;
        const double de = sqrt(de2);
        const double rm = hypot(rr, ri);
        e2 += de2;
        r2 += rr * rr + ri * ri;
        if (de > ma) ma = de;
        if (rm > mr) mr = rm;
    }
    const double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

static void check_f32_strict(const float *got, const double *ref, size_t n,
                             double tol_rel, double tol_abs_scale, int *pass,
                             double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0, mr = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double g = (double)got[i];
        const double r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *pass = 0;
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        const double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
        const double ar = fabs(r);
        if (ar > mr) mr = ar;
    }
    const double rl = sqrt(e2) / (sqrt(r2) + 1e-12);
    const double lim = tol_abs_scale * (mr > 1.0 ? mr : 1.0);
    *rel_out = rl;
    *max_out = ma;
    *pass = (rl <= tol_rel) && (ma <= lim);
}

// ---------------------------------------------------------------------------
// Deterministic Circuit / Gate / State / Hamiltonian Builders
// ---------------------------------------------------------------------------

static void make_state_parallel(uint32_t n_qubits, uint64_t seed,
                                bm_qsim_c32 *psi_out, dispatch_queue_t dq)
{
    const uint64_t N = 1ull << n_qubits;
    double part_n2[QSIMVS_CPU_THREADS] = {0};
    double *part_n2_p = part_n2;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        uint64_t st = seed ^ (0x9E3779B97F4A7C15ull * (part + 1u));
        double n2 = 0.0;
        for (uint64_t i = s; i < e; i++) {
            const float re = (float)rng_sym(&st);
            const float im = (float)rng_sym(&st);
            psi_out[i].re = re;
            psi_out[i].im = im;
            n2 += (double)re * re + (double)im * im;
        }
        part_n2_p[part] = n2;
    });
    double tot = 0.0;
    for (uint32_t i = 0u; i < QSIMVS_CPU_THREADS; i++) tot += part_n2[i];
    const float inv = (float)(1.0 / sqrt(tot));
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        for (uint64_t i = s; i < e; i++) {
            psi_out[i].re *= inv;
            psi_out[i].im *= inv;
        }
    });
}

static void make_haar_u4(uint64_t *seed, bm_qsim_c32 u[16])
{
    double mr[4][4], mi[4][4];
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            mr[r][c] = rng_sym(seed);
            mi[r][c] = rng_sym(seed);
        }
    }
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t p = 0u; p < r; p++) {
            double dr = 0.0, di = 0.0;
            for (uint32_t c = 0u; c < 4u; c++) {
                dr += mr[p][c] * mr[r][c] + mi[p][c] * mi[r][c];
                di += mr[p][c] * mi[r][c] - mi[p][c] * mr[r][c];
            }
            for (uint32_t c = 0u; c < 4u; c++) {
                mr[r][c] -= dr * mr[p][c] - di * mi[p][c];
                mi[r][c] -= dr * mi[p][c] + di * mr[p][c];
            }
        }
        double n2 = 0.0;
        for (uint32_t c = 0u; c < 4u; c++) {
            n2 += mr[r][c] * mr[r][c] + mi[r][c] * mi[r][c];
        }
        const double inv = 1.0 / sqrt(n2);
        for (uint32_t c = 0u; c < 4u; c++) {
            mr[r][c] *= inv;
            mi[r][c] *= inv;
            u[r * 4u + c].re = (float)mr[r][c];
            u[r * 4u + c].im = (float)mi[r][c];
        }
    }
}

static bm_qsim_gate make_g1(bm_qsim_gate_kind k, uint32_t q0, float theta,
                            int32_t pidx)
{
    bm_qsim_gate g;
    memset(&g, 0, sizeof g);
    g.kind = k;
    g.q0 = q0;
    g.theta = theta;
    g.param_idx = pidx;
    return g;
}

static bm_qsim_gate make_g2(bm_qsim_gate_kind k, uint32_t q0, uint32_t q1,
                            float theta, int32_t pidx)
{
    bm_qsim_gate g;
    memset(&g, 0, sizeof g);
    g.kind = k;
    g.q0 = q0;
    g.q1 = q1;
    g.theta = theta;
    g.param_idx = pidx;
    return g;
}

static uint32_t build_brickwork(uint32_t nq, uint32_t depth, uint64_t *seed,
                                bm_qsim_gate *gates, int with_params,
                                uint32_t *n_params_out)
{
    uint32_t cnt = 0u, pidx = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        for (uint32_t q = 0u; q < nq; q++) {
            gates[cnt++] = make_g1(BM_QSIM_GATE_RY, q,
                                   (float)(rng_sym(seed) * 1.8),
                                   with_params ? (int32_t)(pidx++) : -1);
            gates[cnt++] = make_g1(BM_QSIM_GATE_RZ, q,
                                   (float)(rng_sym(seed) * 1.8),
                                   with_params ? (int32_t)(pidx++) : -1);
        }
        const uint32_t st = d & 1u;
        for (uint32_t q = st; q + 1u < nq; q += 2u) {
            if ((d % 3u) == 0u) {
                gates[cnt++] = make_g2(BM_QSIM_GATE_CNOT, q, q + 1u, 0.0f, -1);
            } else if ((d % 3u) == 1u) {
                gates[cnt++] = make_g2(BM_QSIM_GATE_RZZ, q, q + 1u,
                                       (float)(rng_sym(seed) * 1.4),
                                       with_params ? (int32_t)(pidx++) : -1);
            } else {
                gates[cnt++] = make_g2(BM_QSIM_GATE_CRZ, q, q + 1u,
                                       (float)(rng_sym(seed) * 1.4),
                                       with_params ? (int32_t)(pidx++) : -1);
            }
        }
    }
    if (n_params_out) *n_params_out = pidx;
    return cnt;
}

static uint32_t build_qft(uint32_t nq, bm_qsim_gate *gates)
{
    uint32_t cnt = 0u;
    for (int j = (int)nq - 1; j >= 0; j--) {
        gates[cnt++] = make_g1(BM_QSIM_GATE_H, (uint32_t)j, 0.0f, -1);
        for (int k = j - 1; k >= 0; k--) {
            const float ang = (float)(QSIMVS_PI_D / (double)(1ull << (j - k)));
            gates[cnt++] =
                make_g2(BM_QSIM_GATE_CPHASE, (uint32_t)k, (uint32_t)j, ang, -1);
        }
    }
    for (uint32_t j = 0u; j < nq / 2u; j++) {
        gates[cnt++] = make_g2(BM_QSIM_GATE_SWAP, j, nq - 1u - j, 0.0f, -1);
    }
    return cnt;
}

static void build_pauli_ham(uint32_t nq, uint32_t M, uint64_t *seed,
                            bm_qsim_pauli_term *terms)
{
    // Realistic TFIM + Heisenberg chain terms (0, 1, or 2 X/Y qubits so BOTH
    // MPSGraph axis-reverse and vDSP/GCD run at full strength!).
    for (uint32_t m = 0u; m < M; m++) {
        const uint32_t q0 = m % nq;
        const uint32_t q1 = (q0 + 1u + (m / nq)) % nq;
        const uint32_t kind = m % 4u;
        uint32_t xm = 0u, zm = 0u;
        if (kind == 0u) {
            // Z_q0 Z_q1
            zm = (1u << q0) | (1u << q1);
        } else if (kind == 1u) {
            // X_q0
            xm = 1u << q0;
        } else if (kind == 2u) {
            // X_q0 X_q1
            xm = (1u << q0) | (1u << q1);
        } else {
            // Y_q0 Y_q1 (or Y_q0 if q0==q1)
            xm = (1u << q0) | (1u << q1);
            zm = xm;
        }
        terms[m].x_mask = xm;
        terms[m].z_mask = zm;
        terms[m].coeff = (float)(0.2 + 0.8 * rng_sym(seed));
        terms[m].pad = 0u;
    }
}

// ---------------------------------------------------------------------------
// Independent Parallel Pure-Double References (Zero-OOM-Leak Atomic Tracking)
// ---------------------------------------------------------------------------

static inline uint64_t ins2(uint64_t q, uint32_t lo, uint32_t hi)
{
    const uint64_t m0 = (1ull << lo) - 1ull;
    uint64_t b = ((q & ~m0) << 1) | (q & m0);
    const uint64_t m1 = (1ull << hi) - 1ull;
    return ((b & ~m1) << 1) | (b & m1);
}

static void ref_apply_1q_d(double *re, double *im, uint32_t nq, uint32_t q,
                           const bm_qsim_c32 u[4], dispatch_queue_t dq)
{
    const uint64_t np = 1ull << (nq - 1u);
    const uint64_t st = 1ull << q;
    const uint64_t lm = st - 1ull;
    const double u00r = u[0].re, u00i = u[0].im, u01r = u[1].re, u01i = u[1].im;
    const double u10r = u[2].re, u10i = u[2].im, u11r = u[3].re, u11i = u[3].im;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (np * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (np * (part + 1u)) / QSIMVS_CPU_THREADS;
        for (uint64_t p = s; p < e; p++) {
            const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
            const uint64_t i1 = i0 | st;
            const double a0r = re[i0], a0i = im[i0];
            const double a1r = re[i1], a1i = im[i1];
            re[i0] = u00r * a0r - u00i * a0i + u01r * a1r - u01i * a1i;
            im[i0] = u00r * a0i + u00i * a0r + u01r * a1i + u01i * a1r;
            re[i1] = u10r * a0r - u10i * a0i + u11r * a1r - u11i * a1i;
            im[i1] = u10r * a0i + u10i * a0r + u11r * a1i + u11i * a1r;
        }
    });
}

static void ref_apply_2q_d(double *re, double *im, uint32_t nq, uint32_t q0,
                           uint32_t q1, const bm_qsim_c32 u[16],
                           dispatch_queue_t dq)
{
    const uint64_t nqd = 1ull << (nq - 2u);
    const uint32_t lo = q0 < q1 ? q0 : q1;
    const uint32_t hi = q0 < q1 ? q1 : q0;
    const uint64_t s0 = 1ull << q0, s1 = 1ull << q1;
    double ur[16], ui[16];
    for (uint32_t i = 0u; i < 16u; i++) {
        ur[i] = (double)u[i].re;
        ui[i] = (double)u[i].im;
    }
    const double *urp = ur;
    const double *uip = ui;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (nqd * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (nqd * (part + 1u)) / QSIMVS_CPU_THREADS;
        for (uint64_t q = s; q < e; q++) {
            const uint64_t b = ins2(q, lo, hi);
            const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
            const double ar[4] = {re[ix[0]], re[ix[1]], re[ix[2]], re[ix[3]]};
            const double ai[4] = {im[ix[0]], im[ix[1]], im[ix[2]], im[ix[3]]};
            for (uint32_t r = 0u; r < 4u; r++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t c = 0u; c < 4u; c++) {
                    const uint32_t m = r * 4u + c;
                    sr += urp[m] * ar[c] - uip[m] * ai[c];
                    si += urp[m] * ai[c] + uip[m] * ar[c];
                }
                re[ix[r]] = sr;
                im[ix[r]] = si;
            }
        }
    });
}

static void ref_apply_gate_d(double *re, double *im, uint32_t nq,
                             const bm_qsim_gate *g, dispatch_queue_t dq)
{
    if (g->kind >= BM_QSIM_GATE_U2 && g->kind <= BM_QSIM_GATE_U3) {
        bm_qsim_c32 u[4];
        bm_qsim_gate_to_matrix_1q(g, u);
        ref_apply_1q_d(re, im, nq, g->q0, u, dq);
    } else if (g->kind >= BM_QSIM_GATE_U4 && g->kind <= BM_QSIM_GATE_RZZ) {
        bm_qsim_c32 u[16];
        bm_qsim_gate_to_matrix_2q(g, u);
        ref_apply_2q_d(re, im, nq, g->q0, g->q1, u, dq);
    }
}

static double ref_pauli_d(const bm_qsim_c32 *psi, uint32_t nq,
                          const bm_qsim_pauli_term *terms, uint32_t M,
                          dispatch_queue_t dq)
{
    const uint64_t N = 1ull << nq;
    double psum[QSIMVS_CPU_THREADS] = {0};
    double *psum_p = psum;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        double acc = 0.0;
        for (uint32_t m = 0u; m < M; m++) {
            const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
            const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
            const double cm = (double)terms[m].coeff;
            double ts = 0.0;
            for (uint64_t i = s; i < e; i++) {
                const uint32_t u = (uint32_t)i;
                const bm_qsim_c32 a = psi[u];
                const bm_qsim_c32 b = psi[u ^ xm];
                const double sgn = (__builtin_popcount(u & zm) & 1) ? -1.0 : 1.0;
                double v;
                if (ny4 == 0u) v = (double)b.re * a.re + (double)b.im * a.im;
                else if (ny4 == 2u) v = -((double)b.re * a.re + (double)b.im * a.im);
                else if (ny4 == 1u) v = (double)b.im * a.re - (double)b.re * a.im;
                else v = (double)b.re * a.im - (double)b.im * a.re;
                ts += sgn * v;
            }
            acc += cm * ts;
        }
        psum_p[part] = acc;
    });
    double tot = 0.0;
    for (uint32_t i = 0u; i < QSIMVS_CPU_THREADS; i++) tot += psum[i];
    return tot;
}

static bm_status ref_adjoint_d(const bm_qsim_c32 *psi_in, uint32_t nq,
                               const bm_qsim_gate *gates, uint32_t ng,
                               const bm_qsim_pauli_term *terms, uint32_t M,
                               uint32_t np, double *exp_out, double *grad_out,
                               dispatch_queue_t dq)
{
    const uint64_t N = 1ull << nq;
    double *pr = (double *)malloc((size_t)N * sizeof(double));
    double *pi = (double *)malloc((size_t)N * sizeof(double));
    double *lr = (double *)malloc((size_t)N * sizeof(double));
    double *li = (double *)malloc((size_t)N * sizeof(double));
    if (!pr || !pi || !lr || !li) {
        free(pr);
        free(pi);
        free(lr);
        free(li);
        return BM_ERR_MEMORY;
    }
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        for (uint64_t i = s; i < e; i++) {
            pr[i] = (double)psi_in[i].re;
            pi[i] = (double)psi_in[i].im;
        }
    });
    for (uint32_t i = 0u; i < ng; i++) {
        ref_apply_gate_d(pr, pi, nq, &gates[i], dq);
    }

    // |lam> = H |psi>
    double esum[QSIMVS_CPU_THREADS] = {0};
    double *esum_p = esum;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        double es = 0.0;
        for (uint64_t i = s; i < e; i++) {
            const uint32_t u = (uint32_t)i;
            double sr = 0.0, si = 0.0;
            for (uint32_t m = 0u; m < M; m++) {
                const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
                const uint32_t su = u ^ xm;
                const double sgn = (__builtin_popcount(su & zm) & 1)
                                       ? -(double)terms[m].coeff
                                       : (double)terms[m].coeff;
                const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
                const double vr = pr[su], vi = pi[su];
                if (ny4 == 0u) { sr += sgn * vr; si += sgn * vi; }
                else if (ny4 == 2u) { sr -= sgn * vr; si -= sgn * vi; }
                else if (ny4 == 1u) { sr -= sgn * vi; si += sgn * vr; }
                else { sr += sgn * vi; si -= sgn * vr; }
            }
            lr[i] = sr;
            li[i] = si;
            es += pr[i] * sr + pi[i] * si;
        }
        esum_p[part] = es;
    });
    double energy = 0.0;
    for (uint32_t i = 0u; i < QSIMVS_CPU_THREADS; i++) energy += esum[i];
    *exp_out = energy;
    memset(grad_out, 0, (size_t)np * sizeof(double));

    __block int ref_oom = 0;
    double *pgrad = (double *)calloc(QSIMVS_CPU_THREADS, sizeof(double));
    if (!pgrad) {
        free(pr);
        free(pi);
        free(lr);
        free(li);
        return BM_ERR_MEMORY;
    }

    for (int gi = (int)ng - 1; gi >= 0; gi--) {
        const bm_qsim_gate *g = &gates[gi];
        if (g->kind >= BM_QSIM_GATE_U2 && g->kind <= BM_QSIM_GATE_U3) {
            bm_qsim_c32 uf[4], udag[4];
            bm_qsim_gate_to_matrix_1q(g, uf);
            for (uint32_t r = 0u; r < 2u; r++)
                for (uint32_t c = 0u; c < 2u; c++) {
                    udag[r * 2u + c].re = uf[c * 2u + r].re;
                    udag[r * 2u + c].im = -uf[c * 2u + r].im;
                }
            ref_apply_1q_d(pr, pi, nq, g->q0, udag, dq);
            if (g->param_idx >= 0) {
                const double t = (double)g->theta;
                const double hc = 0.5 * cos(0.5 * t), hs = 0.5 * sin(0.5 * t);
                double dr[4] = {0}, di[4] = {0};
                if (g->kind == BM_QSIM_GATE_RY) {
                    dr[0] = -hs; dr[1] = -hc; dr[2] = hc; dr[3] = -hs;
                } else if (g->kind == BM_QSIM_GATE_RZ) {
                    dr[0] = -hs; di[0] = -hc; dr[3] = -hs; di[3] = hc;
                } else if (g->kind == BM_QSIM_GATE_RX) {
                    dr[0] = -hs; di[1] = -hc; di[2] = -hc; dr[3] = -hs;
                }
                const uint64_t npair = 1ull << (nq - 1u);
                const uint64_t st = 1ull << g->q0, lm = st - 1ull;
                const double *drp = dr, *dip = di;
                dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
                    const uint64_t s = (npair * part) / QSIMVS_CPU_THREADS;
                    const uint64_t e = (npair * (part + 1u)) / QSIMVS_CPU_THREADS;
                    double gs = 0.0;
                    for (uint64_t p = s; p < e; p++) {
                        const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
                        const uint64_t i1 = i0 | st;
                        const double a0r = pr[i0], a0i = pi[i0];
                        const double a1r = pr[i1], a1i = pi[i1];
                        const double d0r = drp[0] * a0r - dip[0] * a0i + drp[1] * a1r - dip[1] * a1i;
                        const double d0i = drp[0] * a0i + dip[0] * a0r + drp[1] * a1i + dip[1] * a1r;
                        const double d1r = drp[2] * a0r - dip[2] * a0i + drp[3] * a1r - dip[3] * a1i;
                        const double d1i = drp[2] * a0i + dip[2] * a0r + drp[3] * a1i + dip[3] * a1r;
                        gs += 2.0 * ((lr[i0] * d0r + li[i0] * d0i) +
                                     (lr[i1] * d1r + li[i1] * d1i));
                    }
                    pgrad[part] = gs;
                });
                double totg = 0.0;
                for (uint32_t k = 0u; k < QSIMVS_CPU_THREADS; k++) totg += pgrad[k];
                grad_out[g->param_idx] += totg;
            }
            ref_apply_1q_d(lr, li, nq, g->q0, udag, dq);
        } else if (g->kind >= BM_QSIM_GATE_U4 && g->kind <= BM_QSIM_GATE_RZZ) {
            bm_qsim_c32 uf[16], udag[16];
            bm_qsim_gate_to_matrix_2q(g, uf);
            for (uint32_t r = 0u; r < 4u; r++)
                for (uint32_t c = 0u; c < 4u; c++) {
                    udag[r * 4u + c].re = uf[c * 4u + r].re;
                    udag[r * 4u + c].im = -uf[c * 4u + r].im;
                }
            ref_apply_2q_d(pr, pi, nq, g->q0, g->q1, udag, dq);
            if (g->param_idx >= 0) {
                const double t = (double)g->theta;
                const double hc = 0.5 * cos(0.5 * t), hs = 0.5 * sin(0.5 * t);
                double dr[4] = {0}, di[4] = {0};
                if (g->kind == BM_QSIM_GATE_RZZ) {
                    dr[0] = -hs; di[0] = -hc;
                    dr[1] = -hs; di[1] = hc;
                    dr[2] = -hs; di[2] = hc;
                    dr[3] = -hs; di[3] = -hc;
                } else if (g->kind == BM_QSIM_GATE_CRZ) {
                    dr[2] = -hs; di[2] = -hc;
                    dr[3] = -hs; di[3] = hc;
                }
                const uint64_t nqd = 1ull << (nq - 2u);
                const uint32_t lo = g->q0 < g->q1 ? g->q0 : g->q1;
                const uint32_t hi = g->q0 < g->q1 ? g->q1 : g->q0;
                const uint64_t s0 = 1ull << g->q0, s1 = 1ull << g->q1;
                const double *drp = dr, *dip = di;
                dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
                    const uint64_t s = (nqd * part) / QSIMVS_CPU_THREADS;
                    const uint64_t e = (nqd * (part + 1u)) / QSIMVS_CPU_THREADS;
                    double gs = 0.0;
                    for (uint64_t q = s; q < e; q++) {
                        const uint64_t b = ins2(q, lo, hi);
                        const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
                        for (uint32_t r = 0u; r < 4u; r++) {
                            const double d0r = drp[r] * pr[ix[r]] - dip[r] * pi[ix[r]];
                            const double d0i = drp[r] * pi[ix[r]] + dip[r] * pr[ix[r]];
                            gs += 2.0 * (lr[ix[r]] * d0r + li[ix[r]] * d0i);
                        }
                    }
                    pgrad[part] = gs;
                });
                double totg = 0.0;
                for (uint32_t k = 0u; k < QSIMVS_CPU_THREADS; k++) totg += pgrad[k];
                grad_out[g->param_idx] += totg;
            }
            ref_apply_2q_d(lr, li, nq, g->q0, g->q1, udag, dq);
        }
    }
    free(pgrad);
    free(pr);
    free(pi);
    free(lr);
    free(li);
    return __atomic_load_n(&ref_oom, __ATOMIC_RELAXED) ? BM_ERR_MEMORY : BM_OK;
}


// ---------------------------------------------------------------------------
// MPSGraph Executable Bundle Helpers (L1 / L0 / exL1 / exL0 + .ev)
// ---------------------------------------------------------------------------

typedef struct qvs_mps_bundle {
    MPSGraph *g;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
} qvs_mps_bundle;

typedef struct qvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} qvs_mps_args;

static void bundle_clear(qvs_mps_bundle *b)
{
    b->g = nil;
    b->ed_l1 = nil;
    b->ed_l0 = nil;
    b->ex_l1 = nil;
    b->ex_l0 = nil;
    b->feed_order = nil;
    b->target_order = nil;
}

static void args_clear(qvs_mps_args *a)
{
    a->feeds = nil;
    a->results = nil;
    a->ex_l1_in = nil;
    a->ex_l1_out = nil;
    a->ex_l0_in = nil;
    a->ex_l0_out = nil;
}

static int bundle_compile(qvs_mps_bundle *b, MPSGraph *g,
                          NSArray<MPSGraphTensor *> *feeds,
                          NSArray<MPSGraphShapedType *> *feed_types,
                          NSArray<MPSGraphTensor *> *targets)
{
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
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_qvs_dev];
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
    return (b->g != nil);
}

static NSArray<MPSGraphTensorData *> *map_tensors_in_order(
    NSArray<MPSGraphTensor *> *want_order,
    NSArray<MPSGraphTensor *> *src_tensors,
    NSArray<MPSGraphTensorData *> *src_data)
{
    NSMutableArray<MPSGraphTensorData *> *out =
        [NSMutableArray arrayWithCapacity:want_order.count];
    for (MPSGraphTensor *wt in want_order) {
        MPSGraphTensorData *found = nil;
        for (NSUInteger i = 0u; i < src_tensors.count; i++) {
            if (src_tensors[i] == wt) {
                found = src_data[i];
                break;
            }
        }
        if (found == nil) return nil;
        [out addObject:found];
    }
    return out;
}

static void build_call_args(const qvs_mps_bundle *b,
                            NSArray<MPSGraphTensorData *> *in_vals,
                            NSArray<MPSGraphTensorData *> *out_vals,
                            qvs_mps_args *dst)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) {
        fd[b->feed_order[i]] = in_vals[i];
    }
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) {
        rd[b->target_order[i]] = out_vals[i];
    }
    dst->feeds = fd;
    dst->results = rd;
    dst->ex_l1_in = b->ex_l1 != nil
                        ? map_tensors_in_order(b->ex_l1.feedTensors,
                                               b->feed_order, in_vals)
                        : nil;
    dst->ex_l1_out = b->ex_l1 != nil
                         ? map_tensors_in_order(b->ex_l1.targetTensors,
                                                b->target_order, out_vals)
                         : nil;
    dst->ex_l0_in = b->ex_l0 != nil
                        ? map_tensors_in_order(b->ex_l0.feedTensors,
                                               b->feed_order, in_vals)
                        : nil;
    dst->ex_l0_out = b->ex_l0 != nil
                         ? map_tensors_in_order(b->ex_l0.targetTensors,
                                                b->target_order, out_vals)
                         : nil;
}

static bm_status encode_bundle(MPSCommandBuffer *mcb, const qvs_mps_bundle *b,
                               const qvs_mps_args *a, qsimvs_cand c)
{
    if (c == QC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l1];
        return BM_OK;
    }
    if (c == QC_MPSG_L0) {
        [b->g encodeToCommandBuffer:mcb
                              feeds:a->feeds
                   targetOperations:nil
                  resultsDictionary:a->results
                executionDescriptor:b->ed_l0];
        return BM_OK;
    }
    if (c == QC_MPSG_EX_L1) {
        if (b->ex_l1 == nil || a->ex_l1_in == nil || a->ex_l1_out == nil)
            return BM_ERR_UNSUPPORTED;
        [b->ex_l1 encodeToCommandBuffer:mcb
                            inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out
                    executionDescriptor:nil];
        return BM_OK;
    }
    if (b->ex_l0 == nil || a->ex_l0_in == nil || a->ex_l0_out == nil)
        return BM_ERR_UNSUPPORTED;
    [b->ex_l0 encodeToCommandBuffer:mcb
                        inputsArray:a->ex_l0_in
                       resultsArray:a->ex_l0_out
                executionDescriptor:nil];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Benchmark State & Cleanup (All Buffers Pre-Allocated Outside Timed Loops)
// ---------------------------------------------------------------------------

#define QSIMVS_MAX_MG_STEPS 512u
#define QSIMVS_MAX_MG_BUNDLES 96u

typedef struct qvs_step_rec {
    uint32_t bundle_idx;
    qvs_mps_args args;
} qvs_step_rec;

typedef struct qsimvs_state {
    qsimvs_kind kind;
    qsimvs_cand base_cand;

    uint32_t n_qubits;
    uint32_t depth;
    uint32_t n_gates;
    uint32_t n_terms;
    uint32_t n_params;
    uint32_t g2_q0;
    uint32_t g2_q1;
    bm_qsim_c32 g2_u[16];

    bm_qsim_gate *gates;
    bm_qsim_pauli_term *terms;

    bm_gpu_qsim *eng;
    bm_qsim_circuit_params circ_p;
    bm_qsim_pauli_params pauli_p;
    bm_qsim_adjoint_params adj_p;

    // OURS Metal buffers (disjoint from BASE!)
    id<MTLBuffer> ours_psi;
    id<MTLBuffer> ours_grad_buf;
    float ours_exp;

    // CPU / Accelerate baseline buffers (zero malloc inside timing!)
    bm_qsim_c32 *base_in;
    bm_qsim_c32 *base_work;
    bm_qsim_c32 *base_lam;
    float *base_ws;
    float *base_grad_out;
    float base_exp;

    // MPSGraph baseline state
    int has_mpsg;
    id<MTLBuffer> mg_in;
    id<MTLBuffer> mg_out;
    id<MTLBuffer> mg_re[2];
    id<MTLBuffer> mg_im[2];
    id<MTLBuffer> mg_lre[2];
    id<MTLBuffer> mg_lim[2];
    id<MTLBuffer> mg_exp_buf;
    NSMutableArray<id<MTLBuffer>> *mg_aux_bufs;
    NSMutableArray<id<MTLBuffer>> *mg_grad_bufs;
    uint32_t *mg_grad_offs;
    uint32_t *mg_grad_lens;
    uint32_t mg_n_grad_bufs;

    qvs_mps_bundle mg_bundles[QSIMVS_MAX_MG_BUNDLES];
    uint32_t mg_n_bundles;
    qvs_step_rec mg_steps[QSIMVS_MAX_MG_STEPS];
    uint32_t mg_n_steps;
} qsimvs_state;

static void qsimvs_release(void *ptr)
{
    qsimvs_state *st = (qsimvs_state *)ptr;
    if (!st) return;
    @autoreleasepool {
        bm_gpu_qsim_free(st->eng);
        st->ours_psi = nil;
        st->ours_grad_buf = nil;
        free(st->gates);
        free(st->terms);
        free(st->base_in);
        free(st->base_work);
        free(st->base_lam);
        free(st->base_ws);
        free(st->base_grad_out);
        st->mg_in = nil;
        st->mg_out = nil;
        for (int i = 0; i < 2; i++) {
            st->mg_re[i] = nil;
            st->mg_im[i] = nil;
            st->mg_lre[i] = nil;
            st->mg_lim[i] = nil;
        }
        st->mg_exp_buf = nil;
        st->mg_aux_bufs = nil;
        st->mg_grad_bufs = nil;
        free(st->mg_grad_offs);
        free(st->mg_grad_lens);
        for (uint32_t i = 0u; i < st->mg_n_steps; i++) {
            args_clear(&st->mg_steps[i].args);
        }
        for (uint32_t i = 0u; i < st->mg_n_bundles; i++) {
            bundle_clear(&st->mg_bundles[i]);
        }
        free(st);
    }
}

// ---------------------------------------------------------------------------
// Zero-Malloc 10-Core GCD, Accelerate/vDSP/CBLAS, and 1T CPU Baselines
// ---------------------------------------------------------------------------

static void base_apply_1q_f32(bm_qsim_c32 *psi, uint32_t nq, uint32_t q,
                              const bm_qsim_c32 u[4], dispatch_queue_t dq,
                              uint32_t nthreads)
{
    const uint64_t np = 1ull << (nq - 1u);
    const uint64_t st = 1ull << q;
    const uint64_t lm = st - 1ull;
    const float u00r = u[0].re, u00i = u[0].im, u01r = u[1].re, u01i = u[1].im;
    const float u10r = u[2].re, u10i = u[2].im, u11r = u[3].re, u11i = u[3].im;
    if (nthreads <= 1u) {
        for (uint64_t p = 0u; p < np; p++) {
            const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
            const uint64_t i1 = i0 | st;
            const bm_qsim_c32 a0 = psi[i0], a1 = psi[i1];
            psi[i0].re = u00r * a0.re - u00i * a0.im + u01r * a1.re - u01i * a1.im;
            psi[i0].im = u00r * a0.im + u00i * a0.re + u01r * a1.im + u01i * a1.re;
            psi[i1].re = u10r * a0.re - u10i * a0.im + u11r * a1.re - u11i * a1.im;
            psi[i1].im = u10r * a0.im + u10i * a0.re + u11r * a1.im + u11i * a1.re;
        }
        return;
    }
    dispatch_apply(nthreads, dq, ^(size_t part) {
        const uint64_t s = (np * part) / nthreads;
        const uint64_t e = (np * (part + 1u)) / nthreads;
        for (uint64_t p = s; p < e; p++) {
            const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
            const uint64_t i1 = i0 | st;
            const bm_qsim_c32 a0 = psi[i0], a1 = psi[i1];
            psi[i0].re = u00r * a0.re - u00i * a0.im + u01r * a1.re - u01i * a1.im;
            psi[i0].im = u00r * a0.im + u00i * a0.re + u01r * a1.im + u01i * a1.re;
            psi[i1].re = u10r * a0.re - u10i * a0.im + u11r * a1.re - u11i * a1.im;
            psi[i1].im = u10r * a0.im + u10i * a0.re + u11r * a1.im + u11i * a1.re;
        }
    });
}

static void base_apply_2q_f32(bm_qsim_c32 *psi, uint32_t nq, uint32_t q0,
                              uint32_t q1, const bm_qsim_c32 u[16],
                              dispatch_queue_t dq, uint32_t nthreads)
{
    const uint64_t nqd = 1ull << (nq - 2u);
    const uint32_t lo = q0 < q1 ? q0 : q1;
    const uint32_t hi = q0 < q1 ? q1 : q0;
    const uint64_t s0 = 1ull << q0, s1 = 1ull << q1;
    const bm_qsim_c32 *up = u;
    if (nthreads <= 1u) {
        for (uint64_t q = 0u; q < nqd; q++) {
            const uint64_t b = ins2(q, lo, hi);
            const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
            const bm_qsim_c32 a[4] = {psi[ix[0]], psi[ix[1]], psi[ix[2]],
                                      psi[ix[3]]};
            for (uint32_t r = 0u; r < 4u; r++) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t c = 0u; c < 4u; c++) {
                    const bm_qsim_c32 m = up[r * 4u + c];
                    sr += m.re * a[c].re - m.im * a[c].im;
                    si += m.re * a[c].im + m.im * a[c].re;
                }
                psi[ix[r]].re = sr;
                psi[ix[r]].im = si;
            }
        }
        return;
    }
    dispatch_apply(nthreads, dq, ^(size_t part) {
        const uint64_t s = (nqd * part) / nthreads;
        const uint64_t e = (nqd * (part + 1u)) / nthreads;
        for (uint64_t q = s; q < e; q++) {
            const uint64_t b = ins2(q, lo, hi);
            const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
            const bm_qsim_c32 a[4] = {psi[ix[0]], psi[ix[1]], psi[ix[2]],
                                      psi[ix[3]]};
            for (uint32_t r = 0u; r < 4u; r++) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t c = 0u; c < 4u; c++) {
                    const bm_qsim_c32 m = up[r * 4u + c];
                    sr += m.re * a[c].re - m.im * a[c].im;
                    si += m.re * a[c].im + m.im * a[c].re;
                }
                psi[ix[r]].re = sr;
                psi[ix[r]].im = si;
            }
        }
    });
}

// Fast specialized unfused gate dispatch for CPU baselines (CNOT/SWAP/CPHASE/
// RZZ/CRZ touch only the active amplitudes instead of full 4x4 matvec!).
static void base_apply_gate_f32(bm_qsim_c32 *psi, uint32_t nq,
                                const bm_qsim_gate *g, dispatch_queue_t dq,
                                uint32_t nthreads)
{
    if (g->kind >= BM_QSIM_GATE_U2 && g->kind <= BM_QSIM_GATE_U3) {
        bm_qsim_c32 u[4];
        bm_qsim_gate_to_matrix_1q(g, u);
        base_apply_1q_f32(psi, nq, g->q0, u, dq, nthreads);
        return;
    }
    const uint64_t nqd = 1ull << (nq - 2u);
    const uint32_t lo = g->q0 < g->q1 ? g->q0 : g->q1;
    const uint32_t hi = g->q0 < g->q1 ? g->q1 : g->q0;
    const uint64_t s0 = 1ull << g->q0, s1 = 1ull << g->q1;
    if (g->kind == BM_QSIM_GATE_CNOT) {
        if (nthreads <= 1u) {
            for (uint64_t q = 0u; q < nqd; q++) {
                const uint64_t b = ins2(q, lo, hi);
                const uint64_t i2 = b | s0, i3 = i2 | s1;
                const bm_qsim_c32 tmp = psi[i2];
                psi[i2] = psi[i3];
                psi[i3] = tmp;
            }
        } else {
            dispatch_apply(nthreads, dq, ^(size_t part) {
                const uint64_t s = (nqd * part) / nthreads;
                const uint64_t e = (nqd * (part + 1u)) / nthreads;
                for (uint64_t q = s; q < e; q++) {
                    const uint64_t b = ins2(q, lo, hi);
                    const uint64_t i2 = b | s0, i3 = i2 | s1;
                    const bm_qsim_c32 tmp = psi[i2];
                    psi[i2] = psi[i3];
                    psi[i3] = tmp;
                }
            });
        }
        return;
    }
    if (g->kind == BM_QSIM_GATE_SWAP) {
        if (nthreads <= 1u) {
            for (uint64_t q = 0u; q < nqd; q++) {
                const uint64_t b = ins2(q, lo, hi);
                const uint64_t i1 = b | s1, i2 = b | s0;
                const bm_qsim_c32 tmp = psi[i1];
                psi[i1] = psi[i2];
                psi[i2] = tmp;
            }
        } else {
            dispatch_apply(nthreads, dq, ^(size_t part) {
                const uint64_t s = (nqd * part) / nthreads;
                const uint64_t e = (nqd * (part + 1u)) / nthreads;
                for (uint64_t q = s; q < e; q++) {
                    const uint64_t b = ins2(q, lo, hi);
                    const uint64_t i1 = b | s1, i2 = b | s0;
                    const bm_qsim_c32 tmp = psi[i1];
                    psi[i1] = psi[i2];
                    psi[i2] = tmp;
                }
            });
        }
        return;
    }
    if (g->kind == BM_QSIM_GATE_CPHASE) {
        const float cr = cosf(g->theta), si = sinf(g->theta);
        if (nthreads <= 1u) {
            for (uint64_t q = 0u; q < nqd; q++) {
                const uint64_t i3 = ins2(q, lo, hi) | s0 | s1;
                const bm_qsim_c32 a = psi[i3];
                psi[i3].re = cr * a.re - si * a.im;
                psi[i3].im = cr * a.im + si * a.re;
            }
        } else {
            dispatch_apply(nthreads, dq, ^(size_t part) {
                const uint64_t s = (nqd * part) / nthreads;
                const uint64_t e = (nqd * (part + 1u)) / nthreads;
                for (uint64_t q = s; q < e; q++) {
                    const uint64_t i3 = ins2(q, lo, hi) | s0 | s1;
                    const bm_qsim_c32 a = psi[i3];
                    psi[i3].re = cr * a.re - si * a.im;
                    psi[i3].im = cr * a.im + si * a.re;
                }
            });
        }
        return;
    }
    if (g->kind == BM_QSIM_GATE_RZZ) {
        const float cr = cosf(0.5f * g->theta), si = sinf(0.5f * g->theta);
        if (nthreads <= 1u) {
            for (uint64_t q = 0u; q < nqd; q++) {
                const uint64_t b = ins2(q, lo, hi);
                const uint64_t i0 = b, i1 = b | s1, i2 = b | s0, i3 = i2 | s1;
                bm_qsim_c32 a = psi[i0];
                psi[i0].re = cr * a.re + si * a.im;
                psi[i0].im = cr * a.im - si * a.re;
                a = psi[i1];
                psi[i1].re = cr * a.re - si * a.im;
                psi[i1].im = cr * a.im + si * a.re;
                a = psi[i2];
                psi[i2].re = cr * a.re - si * a.im;
                psi[i2].im = cr * a.im + si * a.re;
                a = psi[i3];
                psi[i3].re = cr * a.re + si * a.im;
                psi[i3].im = cr * a.im - si * a.re;
            }
        } else {
            dispatch_apply(nthreads, dq, ^(size_t part) {
                const uint64_t s = (nqd * part) / nthreads;
                const uint64_t e = (nqd * (part + 1u)) / nthreads;
                for (uint64_t q = s; q < e; q++) {
                    const uint64_t b = ins2(q, lo, hi);
                    const uint64_t i0 = b, i1 = b | s1, i2 = b | s0,
                                   i3 = i2 | s1;
                    bm_qsim_c32 a = psi[i0];
                    psi[i0].re = cr * a.re + si * a.im;
                    psi[i0].im = cr * a.im - si * a.re;
                    a = psi[i1];
                    psi[i1].re = cr * a.re - si * a.im;
                    psi[i1].im = cr * a.im + si * a.re;
                    a = psi[i2];
                    psi[i2].re = cr * a.re - si * a.im;
                    psi[i2].im = cr * a.im + si * a.re;
                    a = psi[i3];
                    psi[i3].re = cr * a.re + si * a.im;
                    psi[i3].im = cr * a.im - si * a.re;
                }
            });
        }
        return;
    }
    if (g->kind == BM_QSIM_GATE_CRZ) {
        const float cr = cosf(0.5f * g->theta), si = sinf(0.5f * g->theta);
        if (nthreads <= 1u) {
            for (uint64_t q = 0u; q < nqd; q++) {
                const uint64_t b = ins2(q, lo, hi);
                const uint64_t i2 = b | s0, i3 = i2 | s1;
                bm_qsim_c32 a = psi[i2];
                psi[i2].re = cr * a.re + si * a.im;
                psi[i2].im = cr * a.im - si * a.re;
                a = psi[i3];
                psi[i3].re = cr * a.re - si * a.im;
                psi[i3].im = cr * a.im + si * a.re;
            }
        } else {
            dispatch_apply(nthreads, dq, ^(size_t part) {
                const uint64_t s = (nqd * part) / nthreads;
                const uint64_t e = (nqd * (part + 1u)) / nthreads;
                for (uint64_t q = s; q < e; q++) {
                    const uint64_t b = ins2(q, lo, hi);
                    const uint64_t i2 = b | s0, i3 = i2 | s1;
                    bm_qsim_c32 a = psi[i2];
                    psi[i2].re = cr * a.re + si * a.im;
                    psi[i2].im = cr * a.im - si * a.re;
                    a = psi[i3];
                    psi[i3].re = cr * a.re - si * a.im;
                    psi[i3].im = cr * a.im + si * a.re;
                }
            });
        }
        return;
    }
    bm_qsim_c32 u[16];
    bm_qsim_gate_to_matrix_2q(g, u);
    base_apply_2q_f32(psi, nq, g->q0, g->q1, u, dq, nthreads);
}

// Accelerate cblas_cgemm 2-qubit gate baseline (zero conversion on adjacent
// high qubits q0 = hi, q1 = lo = hi - 1!).
static void base_gate2q_cblas(qsimvs_state *st)
{
    const uint32_t hi = st->g2_q0 > st->g2_q1 ? st->g2_q0 : st->g2_q1;
    const uint32_t lo = st->g2_q0 < st->g2_q1 ? st->g2_q0 : st->g2_q1;
    const uint64_t A = 1ull << (st->n_qubits - 1u - hi);
    const uint64_t C = 1ull << lo;
    const __LAPACK_float_complex one = 1.0f;
    const __LAPACK_float_complex zero = 0.0f;
    const __LAPACK_float_complex *u = (const __LAPACK_float_complex *)st->g2_u;
    const __LAPACK_float_complex *src =
        (const __LAPACK_float_complex *)st->base_in;
    __LAPACK_float_complex *dst = (__LAPACK_float_complex *)st->base_work;
    for (uint64_t a = 0u; a < A; a++) {
        cblas_cgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 4, (int)C, 4,
                    &one, u, 4, src + a * 4u * C, (int)C, &zero,
                    dst + a * 4u * C, (int)C);
    }
}

static void base_circuit_cpu(qsimvs_state *st, uint32_t nthreads)
{
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    for (uint32_t i = 0u; i < st->n_gates; i++) {
        base_apply_gate_f32(st->base_work, st->n_qubits, &st->gates[i], dq,
                            nthreads);
    }
}

// Accelerate vDSP Pauli expectation baseline: computes |psi|^2 once via
// vDSP_zvmags on strided split-complex view, plus vDSP_dotpr on contiguous
// X-runs and GCD across terms.
static void base_pauli_vdsp(qsimvs_state *st)
{
    const uint64_t N = 1ull << st->n_qubits;
    const uint32_t M = st->n_terms;
    const bm_qsim_c32 *psi = st->base_in;
    const bm_qsim_pauli_term *terms = st->terms;
    float *pbuf = st->base_ws;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    // 1. Precompute |psi_i|^2 once via Accelerate vDSP_zvmags across 10 cores.
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
        const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
        DSPSplitComplex sc;
        sc.realp = (float *)&psi[s].re;
        sc.imagp = (float *)&psi[s].im;
        vDSP_zvmags(&sc, 2, pbuf + s, 1, (vDSP_Length)(e - s));
    });

    // 2. Evaluate all M terms in parallel across 10 cores using vDSP_dotpr /
    //    vDSP_sve on contiguous power-of-two blocks whenever stride >= 16.
    double tsum[QSIMVS_CPU_THREADS] = {0};
    double *tsum_p = tsum;
    dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
        const uint32_t m0 = (uint32_t)(((uint64_t)M * part) / QSIMVS_CPU_THREADS);
        const uint32_t m1 =
            (uint32_t)(((uint64_t)M * (part + 1u)) / QSIMVS_CPU_THREADS);
        double acc = 0.0;
        for (uint32_t m = m0; m < m1; m++) {
            const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
            const double cm = (double)terms[m].coeff;
            double v = 0.0;
            if (xm == 0u) {
                const uint32_t lo_bit = zm ? (uint32_t)__builtin_ctz(zm) : 32u;
                if (lo_bit >= 4u && lo_bit < st->n_qubits) {
                    const uint64_t run = 1ull << lo_bit;
                    for (uint64_t u = 0u; u < N; u += run) {
                        float rs = 0.0f;
                        vDSP_sve(pbuf + u, 1, &rs, (vDSP_Length)run);
                        v += (__builtin_popcount((uint32_t)u & zm) & 1)
                                 ? -(double)rs
                                 : (double)rs;
                    }
                } else {
                    for (uint64_t u = 0u; u < N; u++) {
                        v += (__builtin_popcount((uint32_t)u & zm) & 1)
                                 ? -(double)pbuf[u]
                                 : (double)pbuf[u];
                    }
                }
            } else if (zm == 0u && __builtin_popcount(xm) == 1 &&
                       __builtin_ctz(xm) >= 4) {
                const uint64_t stride = (uint64_t)xm;
                for (uint64_t base = 0u; base < N; base += 2u * stride) {
                    float d = 0.0f;
                    vDSP_dotpr((const float *)&psi[base], 1,
                               (const float *)&psi[base + stride], 1, &d,
                               (vDSP_Length)(2u * stride));
                    v += 2.0 * (double)d;
                }
            } else {
                const uint32_t msb = 1u << (31u - (uint32_t)__builtin_clz(xm));
                const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
                for (uint64_t u = 0u; u < N; u++) {
                    if ((u & msb) != 0u) continue;
                    const bm_qsim_c32 a = psi[u];
                    const bm_qsim_c32 b = psi[u ^ xm];
                    const double sgn =
                        (__builtin_popcount((uint32_t)u & zm) & 1) ? -2.0 : 2.0;
                    double p;
                    if (ny4 == 0u)
                        p = (double)b.re * a.re + (double)b.im * a.im;
                    else if (ny4 == 2u)
                        p = -((double)b.re * a.re + (double)b.im * a.im);
                    else if (ny4 == 1u)
                        p = (double)b.im * a.re - (double)b.re * a.im;
                    else
                        p = (double)b.re * a.im - (double)b.im * a.re;
                    v += sgn * p;
                }
            }
            acc += cm * v;
        }
        tsum_p[part] = acc;
    });
    double tot = 0.0;
    for (uint32_t i = 0u; i < QSIMVS_CPU_THREADS; i++) tot += tsum[i];
    st->base_exp = (float)tot;
}

static void base_pauli_cpu(qsimvs_state *st, uint32_t nthreads)
{
    const uint64_t N = 1ull << st->n_qubits;
    const uint32_t M = st->n_terms;
    const bm_qsim_c32 *psi = st->base_in;
    const bm_qsim_pauli_term *terms = st->terms;
    if (nthreads <= 1u) {
        double acc = 0.0;
        for (uint32_t m = 0u; m < M; m++) {
            const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
            const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
            const double cm = (double)terms[m].coeff;
            double v = 0.0;
            if (xm == 0u) {
                for (uint64_t u = 0u; u < N; u++) {
                    const double p = (double)psi[u].re * psi[u].re +
                                     (double)psi[u].im * psi[u].im;
                    v += (__builtin_popcount((uint32_t)u & zm) & 1) ? -p : p;
                }
            } else {
                const uint32_t msb = 1u << (31u - (uint32_t)__builtin_clz(xm));
                for (uint64_t u = 0u; u < N; u++) {
                    if ((u & msb) != 0u) continue;
                    const bm_qsim_c32 a = psi[u];
                    const bm_qsim_c32 b = psi[u ^ xm];
                    const double sgn =
                        (__builtin_popcount((uint32_t)u & zm) & 1) ? -2.0 : 2.0;
                    double p;
                    if (ny4 == 0u)
                        p = (double)b.re * a.re + (double)b.im * a.im;
                    else if (ny4 == 2u)
                        p = -((double)b.re * a.re + (double)b.im * a.im);
                    else if (ny4 == 1u)
                        p = (double)b.im * a.re - (double)b.re * a.im;
                    else
                        p = (double)b.re * a.im - (double)b.im * a.re;
                    v += sgn * p;
                }
            }
            acc += cm * v;
        }
        st->base_exp = (float)acc;
        return;
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    double psum[QSIMVS_CPU_THREADS] = {0};
    double *psum_p = psum;
    dispatch_apply(nthreads, dq, ^(size_t part) {
        const uint64_t s = (N * part) / nthreads;
        const uint64_t e = (N * (part + 1u)) / nthreads;
        double acc = 0.0;
        for (uint32_t m = 0u; m < M; m++) {
            const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
            const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
            const double cm = (double)terms[m].coeff;
            double v = 0.0;
            if (xm == 0u) {
                for (uint64_t u = s; u < e; u++) {
                    const double p = (double)psi[u].re * psi[u].re +
                                     (double)psi[u].im * psi[u].im;
                    v += (__builtin_popcount((uint32_t)u & zm) & 1) ? -p : p;
                }
            } else {
                const uint32_t msb = 1u << (31u - (uint32_t)__builtin_clz(xm));
                for (uint64_t u = s; u < e; u++) {
                    if ((u & msb) != 0u) continue;
                    const bm_qsim_c32 a = psi[u];
                    const bm_qsim_c32 b = psi[u ^ xm];
                    const double sgn =
                        (__builtin_popcount((uint32_t)u & zm) & 1) ? -2.0 : 2.0;
                    double p;
                    if (ny4 == 0u)
                        p = (double)b.re * a.re + (double)b.im * a.im;
                    else if (ny4 == 2u)
                        p = -((double)b.re * a.re + (double)b.im * a.im);
                    else if (ny4 == 1u)
                        p = (double)b.im * a.re - (double)b.re * a.im;
                    else
                        p = (double)b.re * a.im - (double)b.im * a.re;
                    v += sgn * p;
                }
            }
            acc += cm * v;
        }
        psum_p[part] = acc;
    });
    double tot = 0.0;
    for (uint32_t i = 0u; i < nthreads; i++) tot += psum[i];
    st->base_exp = (float)tot;
}

static void base_adjoint_cpu(qsimvs_state *st, uint32_t nthreads)
{
    const uint32_t nq = st->n_qubits;
    const uint64_t N = 1ull << nq;
    const uint32_t ng = st->n_gates;
    const uint32_t M = st->n_terms;
    const uint32_t np = st->n_params;
    bm_qsim_c32 *psi = st->base_work;
    bm_qsim_c32 *lam = st->base_lam;
    float *grad = st->base_grad_out;
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

    memcpy(psi, st->base_in, (size_t)N * sizeof(bm_qsim_c32));
    for (uint32_t i = 0u; i < ng; i++) {
        base_apply_gate_f32(psi, nq, &st->gates[i], dq, nthreads);
    }

    // |lam> = H |psi>, energy = Re(<psi | lam>)
    double esum[QSIMVS_CPU_THREADS] = {0};
    double *esum_p = esum;
    const bm_qsim_pauli_term *terms = st->terms;
    if (nthreads <= 1u) {
        double es = 0.0;
        for (uint64_t i = 0u; i < N; i++) {
            const uint32_t u = (uint32_t)i;
            float sr = 0.0f, si = 0.0f;
            for (uint32_t m = 0u; m < M; m++) {
                const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
                const uint32_t su = u ^ xm;
                const float sgn = (__builtin_popcount(su & zm) & 1)
                                      ? -terms[m].coeff
                                      : terms[m].coeff;
                const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
                const bm_qsim_c32 v = psi[su];
                if (ny4 == 0u) { sr += sgn * v.re; si += sgn * v.im; }
                else if (ny4 == 2u) { sr -= sgn * v.re; si -= sgn * v.im; }
                else if (ny4 == 1u) { sr -= sgn * v.im; si += sgn * v.re; }
                else { sr += sgn * v.im; si -= sgn * v.re; }
            }
            lam[i].re = sr;
            lam[i].im = si;
            es += (double)psi[i].re * sr + (double)psi[i].im * si;
        }
        st->base_exp = (float)es;
    } else {
        dispatch_apply(nthreads, dq, ^(size_t part) {
            const uint64_t s = (N * part) / nthreads;
            const uint64_t e = (N * (part + 1u)) / nthreads;
            double es = 0.0;
            for (uint64_t i = s; i < e; i++) {
                const uint32_t u = (uint32_t)i;
                float sr = 0.0f, si = 0.0f;
                for (uint32_t m = 0u; m < M; m++) {
                    const uint32_t xm = terms[m].x_mask, zm = terms[m].z_mask;
                    const uint32_t su = u ^ xm;
                    const float sgn = (__builtin_popcount(su & zm) & 1)
                                          ? -terms[m].coeff
                                          : terms[m].coeff;
                    const uint32_t ny4 =
                        (uint32_t)__builtin_popcount(xm & zm) & 3u;
                    const bm_qsim_c32 v = psi[su];
                    if (ny4 == 0u) { sr += sgn * v.re; si += sgn * v.im; }
                    else if (ny4 == 2u) { sr -= sgn * v.re; si -= sgn * v.im; }
                    else if (ny4 == 1u) { sr -= sgn * v.im; si += sgn * v.re; }
                    else { sr += sgn * v.im; si -= sgn * v.re; }
                }
                lam[i].re = sr;
                lam[i].im = si;
                es += (double)psi[i].re * sr + (double)psi[i].im * si;
            }
            esum_p[part] = es;
        });
        double tot = 0.0;
        for (uint32_t i = 0u; i < nthreads; i++) tot += esum[i];
        st->base_exp = (float)tot;
    }

    memset(grad, 0, (size_t)np * sizeof(float));
    double pgrad[QSIMVS_CPU_THREADS];
    double *pgrad_p = pgrad;

    for (int gi = (int)ng - 1; gi >= 0; gi--) {
        const bm_qsim_gate *g = &st->gates[gi];
        bm_qsim_gate gdag = *g;
        gdag.theta = -g->theta;
        base_apply_gate_f32(psi, nq, &gdag, dq, nthreads);
        if (g->param_idx >= 0) {
            const float hc = 0.5f * cosf(0.5f * g->theta);
            const float hs = 0.5f * sinf(0.5f * g->theta);
            if (g->kind == BM_QSIM_GATE_RY || g->kind == BM_QSIM_GATE_RZ ||
                g->kind == BM_QSIM_GATE_RX) {
                float dr[4] = {0}, di[4] = {0};
                if (g->kind == BM_QSIM_GATE_RY) {
                    dr[0] = -hs; dr[1] = -hc; dr[2] = hc; dr[3] = -hs;
                } else if (g->kind == BM_QSIM_GATE_RZ) {
                    dr[0] = -hs; di[0] = -hc; dr[3] = -hs; di[3] = hc;
                } else {
                    dr[0] = -hs; di[1] = -hc; di[2] = -hc; dr[3] = -hs;
                }
                const uint64_t npair = 1ull << (nq - 1u);
                const uint64_t str = 1ull << g->q0, lm = str - 1ull;
                const float *drp = dr, *dip = di;
                if (nthreads <= 1u) {
                    double gs = 0.0;
                    for (uint64_t p = 0u; p < npair; p++) {
                        const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
                        const uint64_t i1 = i0 | str;
                        const bm_qsim_c32 a0 = psi[i0], a1 = psi[i1];
                        const float d0r = drp[0] * a0.re - dip[0] * a0.im +
                                          drp[1] * a1.re - dip[1] * a1.im;
                        const float d0i = drp[0] * a0.im + dip[0] * a0.re +
                                          drp[1] * a1.im + dip[1] * a1.re;
                        const float d1r = drp[2] * a0.re - dip[2] * a0.im +
                                          drp[3] * a1.re - dip[3] * a1.im;
                        const float d1i = drp[2] * a0.im + dip[2] * a0.re +
                                          drp[3] * a1.im + dip[3] * a1.re;
                        gs += 2.0 * ((double)lam[i0].re * d0r +
                                     (double)lam[i0].im * d0i +
                                     (double)lam[i1].re * d1r +
                                     (double)lam[i1].im * d1i);
                    }
                    grad[g->param_idx] += (float)gs;
                } else {
                    dispatch_apply(nthreads, dq, ^(size_t part) {
                        const uint64_t s = (npair * part) / nthreads;
                        const uint64_t e = (npair * (part + 1u)) / nthreads;
                        double gs = 0.0;
                        for (uint64_t p = s; p < e; p++) {
                            const uint64_t i0 = ((p & ~lm) << 1) | (p & lm);
                            const uint64_t i1 = i0 | str;
                            const bm_qsim_c32 a0 = psi[i0], a1 = psi[i1];
                            const float d0r = drp[0] * a0.re - dip[0] * a0.im +
                                              drp[1] * a1.re - dip[1] * a1.im;
                            const float d0i = drp[0] * a0.im + dip[0] * a0.re +
                                              drp[1] * a1.im + dip[1] * a1.re;
                            const float d1r = drp[2] * a0.re - dip[2] * a0.im +
                                              drp[3] * a1.re - dip[3] * a1.im;
                            const float d1i = drp[2] * a0.im + dip[2] * a0.re +
                                              drp[3] * a1.im + dip[3] * a1.re;
                            gs += 2.0 * ((double)lam[i0].re * d0r +
                                         (double)lam[i0].im * d0i +
                                         (double)lam[i1].re * d1r +
                                         (double)lam[i1].im * d1i);
                        }
                        pgrad_p[part] = gs;
                    });
                    double totg = 0.0;
                    for (uint32_t k = 0u; k < nthreads; k++) totg += pgrad[k];
                    grad[g->param_idx] += (float)totg;
                }
            } else if (g->kind == BM_QSIM_GATE_RZZ ||
                       g->kind == BM_QSIM_GATE_CRZ) {
                float dr[4] = {0}, di[4] = {0};
                if (g->kind == BM_QSIM_GATE_RZZ) {
                    dr[0] = -hs; di[0] = -hc;
                    dr[1] = -hs; di[1] = hc;
                    dr[2] = -hs; di[2] = hc;
                    dr[3] = -hs; di[3] = -hc;
                } else {
                    dr[2] = -hs; di[2] = -hc;
                    dr[3] = -hs; di[3] = hc;
                }
                const uint64_t nqd = 1ull << (nq - 2u);
                const uint32_t lo = g->q0 < g->q1 ? g->q0 : g->q1;
                const uint32_t hi = g->q0 < g->q1 ? g->q1 : g->q0;
                const uint64_t s0 = 1ull << g->q0, s1 = 1ull << g->q1;
                const float *drp = dr, *dip = di;
                if (nthreads <= 1u) {
                    double gs = 0.0;
                    for (uint64_t q = 0u; q < nqd; q++) {
                        const uint64_t b = ins2(q, lo, hi);
                        const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
                        for (uint32_t r = 0u; r < 4u; r++) {
                            const float d0r = drp[r] * psi[ix[r]].re -
                                              dip[r] * psi[ix[r]].im;
                            const float d0i = drp[r] * psi[ix[r]].im +
                                              dip[r] * psi[ix[r]].re;
                            gs += 2.0 * ((double)lam[ix[r]].re * d0r +
                                         (double)lam[ix[r]].im * d0i);
                        }
                    }
                    grad[g->param_idx] += (float)gs;
                } else {
                    dispatch_apply(nthreads, dq, ^(size_t part) {
                        const uint64_t s = (nqd * part) / nthreads;
                        const uint64_t e = (nqd * (part + 1u)) / nthreads;
                        double gs = 0.0;
                        for (uint64_t q = s; q < e; q++) {
                            const uint64_t b = ins2(q, lo, hi);
                            const uint64_t ix[4] = {b, b | s1, b | s0,
                                                    b | s0 | s1};
                            for (uint32_t r = 0u; r < 4u; r++) {
                                const float d0r = drp[r] * psi[ix[r]].re -
                                                  dip[r] * psi[ix[r]].im;
                                const float d0i = drp[r] * psi[ix[r]].im +
                                                  dip[r] * psi[ix[r]].re;
                                gs += 2.0 * ((double)lam[ix[r]].re * d0r +
                                             (double)lam[ix[r]].im * d0i);
                            }
                        }
                        pgrad_p[part] = gs;
                    });
                    double totg = 0.0;
                    for (uint32_t k = 0u; k < nthreads; k++) totg += pgrad[k];
                    grad[g->param_idx] += (float)totg;
                }
            }
        }
        base_apply_gate_f32(lam, nq, &gdag, dq, nthreads);
    }
}


// ---------------------------------------------------------------------------
// Apple MPSGraph Builders (Rank <= 5, Pre-Mapped Feeds/Targets, Single-CB)
// ---------------------------------------------------------------------------

static MPSGraphTensorData *td_buf(id<MTLBuffer> buf, NSArray<NSNumber *> *shape)
{
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buf
                                                   shape:shape
                                                dataType:MPSDataTypeFloat32];
}

static MPSGraphShapedType *st_f32(NSArray<NSNumber *> *shape)
{
    return [[MPSGraphShapedType alloc] initWithShape:shape
                                            dataType:MPSDataTypeFloat32];
}

static uint32_t add_bundle(qsimvs_state *st, MPSGraph *g,
                           NSArray<MPSGraphTensor *> *feeds,
                           NSArray<MPSGraphShapedType *> *feed_types,
                           NSArray<MPSGraphTensor *> *targets)
{
    if (st->mg_n_bundles >= QSIMVS_MAX_MG_BUNDLES) return UINT32_MAX;
    uint32_t idx = st->mg_n_bundles++;
    if (!bundle_compile(&st->mg_bundles[idx], g, feeds, feed_types, targets)) {
        return UINT32_MAX;
    }
    return idx;
}

static int add_step(qsimvs_state *st, uint32_t bidx,
                    NSArray<MPSGraphTensorData *> *in_vals,
                    NSArray<MPSGraphTensorData *> *out_vals)
{
    if (bidx >= st->mg_n_bundles || st->mg_n_steps >= QSIMVS_MAX_MG_STEPS)
        return 0;
    qvs_step_rec *rec = &st->mg_steps[st->mg_n_steps++];
    rec->bundle_idx = bidx;
    build_call_args(&st->mg_bundles[bidx], in_vals, out_vals, &rec->args);
    return 1;
}

static MPSGraphTensor *mg_const_f32(MPSGraph *g, const float *vals,
                                    NSArray<NSNumber *> *shape)
{
    size_t n = 1u;
    for (NSNumber *d in shape) n *= (size_t)[d unsignedLongLongValue];
    NSData *data = [NSData dataWithBytes:vals length:n * sizeof(float)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeFloat32];
}

static MPSGraphTensor *mg_const_i32(MPSGraph *g, const int32_t *vals,
                                    NSArray<NSNumber *> *shape)
{
    size_t n = 1u;
    for (NSNumber *d in shape) n *= (size_t)[d unsignedLongLongValue];
    NSData *data = [NSData dataWithBytes:vals length:n * sizeof(int32_t)];
    return [g constantWithData:data shape:shape dataType:MPSDataTypeInt32];
}

// Zero-split/concat 1q RY(a)+RZ(b) gate via [1, 2, 2] complex matmul!
static void mg_apply_ry_rz_1q(MPSGraph *g, MPSGraphTensor *re,
                              MPSGraphTensor *im, uint32_t nq, uint32_t q,
                              MPSGraphTensor *th_ry, MPSGraphTensor *th_rz,
                              int dagger, MPSGraphTensor **re_out,
                              MPSGraphTensor **im_out)
{
    const uint64_t N = 1ull << nq;
    const uint64_t high = 1ull << (nq - 1u - q);
    const uint64_t low = 1ull << q;
    NSArray<NSNumber *> *sh3 = @[@(high), @2, @(low)];
    NSArray<NSNumber *> *sh1 = @[@(N)];
    MPSGraphTensor *half = [g constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ha =
        [g multiplicationWithPrimaryTensor:th_ry secondaryTensor:half name:nil];
    MPSGraphTensor *hb =
        [g multiplicationWithPrimaryTensor:th_rz secondaryTensor:half name:nil];
    MPSGraphTensor *ca = [g cosWithTensor:ha name:nil];
    MPSGraphTensor *sa = [g sinWithTensor:ha name:nil];
    MPSGraphTensor *cb = [g cosWithTensor:hb name:nil];
    MPSGraphTensor *sb = [g sinWithTensor:hb name:nil];

    MPSGraphTensor *cbca =
        [g multiplicationWithPrimaryTensor:cb secondaryTensor:ca name:nil];
    MPSGraphTensor *sbca =
        [g multiplicationWithPrimaryTensor:sb secondaryTensor:ca name:nil];
    MPSGraphTensor *cbsa =
        [g multiplicationWithPrimaryTensor:cb secondaryTensor:sa name:nil];
    MPSGraphTensor *sbsa =
        [g multiplicationWithPrimaryTensor:sb secondaryTensor:sa name:nil];
    MPSGraphTensor *ncbsa = [g negativeWithTensor:cbsa name:nil];
    MPSGraphTensor *nsbca = [g negativeWithTensor:sbca name:nil];
    MPSGraphTensor *nsbsa = [g negativeWithTensor:sbsa name:nil];

    MPSGraphTensor *ur, *ui;
    if (!dagger) {
        ur = [g reshapeTensor:
                    [g concatTensors:@[cbca, ncbsa, cbsa, cbca] dimension:0 name:nil]
                    withShape:@[@1, @2, @2] name:nil];
        ui = [g reshapeTensor:
                    [g concatTensors:@[nsbca, sbsa, sbsa, sbca] dimension:0 name:nil]
                    withShape:@[@1, @2, @2] name:nil];
    } else {
        ur = [g reshapeTensor:
                    [g concatTensors:@[cbca, cbsa, ncbsa, cbca] dimension:0 name:nil]
                    withShape:@[@1, @2, @2] name:nil];
        ui = [g reshapeTensor:
                    [g concatTensors:@[sbca, nsbsa, nsbsa, nsbca] dimension:0 name:nil]
                    withShape:@[@1, @2, @2] name:nil];
    }
    MPSGraphTensor *r3 = [g reshapeTensor:re withShape:sh3 name:nil];
    MPSGraphTensor *i3 = [g reshapeTensor:im withShape:sh3 name:nil];
    MPSGraphTensor *or3 = [g subtractionWithPrimaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ur secondaryTensor:r3 name:nil]
                                          secondaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ui secondaryTensor:i3 name:nil]
                                                     name:nil];
    MPSGraphTensor *oi3 = [g additionWithPrimaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ur secondaryTensor:i3 name:nil]
                                       secondaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ui secondaryTensor:r3 name:nil]
                                                  name:nil];
    *re_out = [g reshapeTensor:or3 withShape:sh1 name:nil];
    *im_out = [g reshapeTensor:oi3 withShape:sh1 name:nil];
}

// Zero-split/concat adjacent entangler chunk: pairs k = p0..p1-1 (q = start+2k).
// ent == 0: CNOT via gatherWithUpdatesTensor; ent == 1/2: RZZ/CRZ via [1,4,1]
// broadcast multiply!
static void mg_apply_ent_range(MPSGraph *g, MPSGraphTensor *re,
                               MPSGraphTensor *im, uint32_t nq, uint32_t start,
                               uint32_t ent, uint32_t p0, uint32_t p1,
                               MPSGraphTensor *th_2q, int dagger,
                               MPSGraphTensor **re_out, MPSGraphTensor **im_out)
{
    const uint64_t N = 1ull << nq;
    NSArray<NSNumber *> *sh1 = @[@(N)];
    MPSGraphTensor *half =
        [g constantWithScalar:(dagger ? -0.5 : 0.5) dataType:MPSDataTypeFloat32];
    const int32_t cnot_perm[4] = {0, 3, 2, 1};
    MPSGraphTensor *cnot_idx =
        (ent == 0u) ? mg_const_i32(g, cnot_perm, @[@4]) : nil;
    MPSGraphTensor *one1 =
        (ent == 2u) ? [g constantWithScalar:1.0 shape:@[@1] dataType:MPSDataTypeFloat32]
                    : nil;
    MPSGraphTensor *zero1 =
        (ent == 2u) ? [g constantWithScalar:0.0 shape:@[@1] dataType:MPSDataTypeFloat32]
                    : nil;
    for (uint32_t k = p0; k < p1; k++) {
        const uint32_t q = start + 2u * k;
        const uint64_t high = 1ull << (nq - 2u - q);
        const uint64_t low = 1ull << q;
        NSArray<NSNumber *> *sh3 = @[@(high), @4, @(low)];
        MPSGraphTensor *r3 = [g reshapeTensor:re withShape:sh3 name:nil];
        MPSGraphTensor *i3 = [g reshapeTensor:im withShape:sh3 name:nil];
        if (ent == 0u) {
            re = [g reshapeTensor:
                        [g gatherWithUpdatesTensor:r3 indicesTensor:cnot_idx
                                              axis:1 batchDimensions:0 name:nil]
                        withShape:sh1 name:nil];
            im = [g reshapeTensor:
                        [g gatherWithUpdatesTensor:i3 indicesTensor:cnot_idx
                                              axis:1 batchDimensions:0 name:nil]
                        withShape:sh1 name:nil];
        } else {
            MPSGraphTensor *th =
                [g sliceTensor:th_2q dimension:0 start:(NSInteger)(k - p0) length:1 name:nil];
            MPSGraphTensor *ht =
                [g multiplicationWithPrimaryTensor:th secondaryTensor:half name:nil];
            MPSGraphTensor *c = [g cosWithTensor:ht name:nil];
            MPSGraphTensor *s = [g sinWithTensor:ht name:nil];
            MPSGraphTensor *ns = [g negativeWithTensor:s name:nil];
            MPSGraphTensor *pr, *pi;
            if (ent == 1u) {
                pr = [g reshapeTensor:
                            [g concatTensors:@[c, c, c, c] dimension:0 name:nil]
                            withShape:@[@1, @4, @1] name:nil];
                pi = [g reshapeTensor:
                            [g concatTensors:@[ns, s, s, ns] dimension:0 name:nil]
                            withShape:@[@1, @4, @1] name:nil];
            } else {
                pr = [g reshapeTensor:
                            [g concatTensors:@[one1, c, one1, c] dimension:0 name:nil]
                            withShape:@[@1, @4, @1] name:nil];
                pi = [g reshapeTensor:
                            [g concatTensors:@[zero1, ns, zero1, s] dimension:0 name:nil]
                            withShape:@[@1, @4, @1] name:nil];
            }
            MPSGraphTensor *or3 = [g subtractionWithPrimaryTensor:
                                         [g multiplicationWithPrimaryTensor:r3 secondaryTensor:pr name:nil]
                                                  secondaryTensor:
                                         [g multiplicationWithPrimaryTensor:i3 secondaryTensor:pi name:nil]
                                                             name:nil];
            MPSGraphTensor *oi3 = [g additionWithPrimaryTensor:
                                         [g multiplicationWithPrimaryTensor:r3 secondaryTensor:pi name:nil]
                                               secondaryTensor:
                                         [g multiplicationWithPrimaryTensor:i3 secondaryTensor:pr name:nil]
                                                          name:nil];
            re = [g reshapeTensor:or3 withShape:sh1 name:nil];
            im = [g reshapeTensor:oi3 withShape:sh1 name:nil];
        }
    }
    *re_out = re;
    *im_out = im;
}

static int build_mpsg_split_concat(qsimvs_state *st, uint32_t *b_split,
                                   uint32_t *b_concat)
{
    const uint64_t N = 1ull << st->n_qubits;
    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shN = @[@(N)];
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *in_t = [g placeholderWithShape:shN2
                                              dataType:MPSDataTypeFloat32
                                                  name:@"in"];
        NSArray<MPSGraphTensor *> *sp =
            [g splitTensor:in_t numSplits:2 axis:1 name:nil];
        MPSGraphTensor *re = [g reshapeTensor:sp[0] withShape:shN name:nil];
        MPSGraphTensor *im = [g reshapeTensor:sp[1] withShape:shN name:nil];
        *b_split = add_bundle(st, g, @[in_t], @[st_f32(shN2)], @[re, im]);
        if (*b_split == UINT32_MAX) return 0;
    }
    if (b_concat != NULL) {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re = [g placeholderWithShape:shN
                                            dataType:MPSDataTypeFloat32
                                                name:@"re"];
        MPSGraphTensor *im = [g placeholderWithShape:shN
                                            dataType:MPSDataTypeFloat32
                                                name:@"im"];
        NSArray<NSNumber *> *shN1 = @[@(N), @1];
        MPSGraphTensor *out_t = [g concatTensors:@[
            [g reshapeTensor:re withShape:shN1 name:nil],
            [g reshapeTensor:im withShape:shN1 name:nil]
        ]
                                       dimension:1
                                            name:nil];
        *b_concat =
            add_bundle(st, g, @[re, im], @[st_f32(shN), st_f32(shN)], @[out_t]);
        if (*b_concat == UINT32_MAX) return 0;
    }
    return 1;
}

static int build_mpsg_gate2q(qsimvs_state *st)
{
    const uint64_t N = 1ull << st->n_qubits;
    const uint32_t hi = st->g2_q0 > st->g2_q1 ? st->g2_q0 : st->g2_q1;
    const uint32_t lo = st->g2_q0 < st->g2_q1 ? st->g2_q0 : st->g2_q1;
    const uint64_t A = 1ull << (st->n_qubits - 1u - hi);
    const uint64_t C = 1ull << lo;
    st->mg_in = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    st->mg_out = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    id<MTLBuffer> ur_buf = alloc_shared(16u * sizeof(float));
    id<MTLBuffer> ui_buf = alloc_shared(16u * sizeof(float));
    if (!st->mg_in || !st->mg_out || !ur_buf || !ui_buf) return 0;
    float *urp = (float *)ur_buf.contents, *uip = (float *)ui_buf.contents;
    for (uint32_t i = 0u; i < 16u; i++) {
        urp[i] = st->g2_u[i].re;
        uip[i] = st->g2_u[i].im;
    }
    [st->mg_aux_bufs addObject:ur_buf];
    [st->mg_aux_bufs addObject:ui_buf];

    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shA4C = @[@(A), @4, @(C)];
    NSArray<NSNumber *> *shU = @[@1, @4, @4];
    NSArray<NSNumber *> *shN1 = @[@(N), @1];

    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *in_t =
        [g placeholderWithShape:shN2 dataType:MPSDataTypeFloat32 name:@"in"];
    MPSGraphTensor *ur_t =
        [g placeholderWithShape:shU dataType:MPSDataTypeFloat32 name:@"ur"];
    MPSGraphTensor *ui_t =
        [g placeholderWithShape:shU dataType:MPSDataTypeFloat32 name:@"ui"];
    NSArray<MPSGraphTensor *> *sp =
        [g splitTensor:in_t numSplits:2 axis:1 name:nil];
    MPSGraphTensor *re = [g reshapeTensor:sp[0] withShape:shA4C name:nil];
    MPSGraphTensor *im = [g reshapeTensor:sp[1] withShape:shA4C name:nil];
    MPSGraphTensor *ore = [g subtractionWithPrimaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ur_t
                                                          secondaryTensor:re
                                                                     name:nil]
                                          secondaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ui_t
                                                          secondaryTensor:im
                                                                     name:nil]
                                                     name:nil];
    MPSGraphTensor *oim = [g additionWithPrimaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ur_t
                                                          secondaryTensor:im
                                                                     name:nil]
                                       secondaryTensor:
                                 [g matrixMultiplicationWithPrimaryTensor:ui_t
                                                          secondaryTensor:re
                                                                     name:nil]
                                                  name:nil];
    MPSGraphTensor *out_t = [g concatTensors:@[
        [g reshapeTensor:ore withShape:shN1 name:nil],
        [g reshapeTensor:oim withShape:shN1 name:nil]
    ]
                                   dimension:1
                                        name:nil];
    uint32_t bidx = add_bundle(
        st, g, @[in_t, ur_t, ui_t],
        @[st_f32(shN2), st_f32(shU), st_f32(shU)], @[out_t]);
    if (bidx == UINT32_MAX) return 0;
    return add_step(st, bidx,
                    @[td_buf(st->mg_in, shN2), td_buf(ur_buf, shU),
                      td_buf(ui_buf, shU)],
                    @[td_buf(st->mg_out, shN2)]);
}

static int build_mpsg_circuit(qsimvs_state *st)
{
    const uint32_t nq = st->n_qubits;
    const uint64_t N = 1ull << nq;
    const uint32_t depth = st->depth;
    st->mg_in = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    st->mg_out = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    for (int i = 0; i < 2; i++) {
        st->mg_re[i] = alloc_shared((size_t)N * sizeof(float));
        st->mg_im[i] = alloc_shared((size_t)N * sizeof(float));
    }
    if (!st->mg_in || !st->mg_out || !st->mg_re[0] || !st->mg_im[0] ||
        !st->mg_re[1] || !st->mg_im[1])
        return 0;

    uint32_t b_split = 0u, b_concat = 0u;
    if (!build_mpsg_split_concat(st, &b_split, &b_concat)) return 0;

    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shN = @[@(N)];
    MPSGraphTensorData *td_re[2] = {td_buf(st->mg_re[0], shN),
                                    td_buf(st->mg_re[1], shN)};
    MPSGraphTensorData *td_im[2] = {td_buf(st->mg_im[0], shN),
                                    td_buf(st->mg_im[1], shN)};

    // Compile chunked 1q sweep graphs (<= 4 qubits per graph -> instant L1 compile!).
    const uint32_t qchunk = 4u;
    const uint32_t nchunks = (nq + qchunk - 1u) / qchunk;
    if (nchunks > 8u) return 0;
    uint32_t b_1q[8];
    for (uint32_t ch = 0u; ch < nchunks; ch++) {
        const uint32_t q0 = ch * qchunk;
        const uint32_t q1 = q0 + qchunk < nq ? q0 + qchunk : nq;
        const uint32_t len = q1 - q0;
        NSArray<NSNumber *> *shTh = @[@(2u * len)];
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
        MPSGraphTensor *im_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
        MPSGraphTensor *th =
            [g placeholderWithShape:shTh dataType:MPSDataTypeFloat32 name:@"th"];
        MPSGraphTensor *re = re_in, *im = im_in;
        for (uint32_t j = 0u; j < len; j++) {
            MPSGraphTensor *ry =
                [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j) length:1 name:nil];
            MPSGraphTensor *rz =
                [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j + 1u) length:1 name:nil];
            mg_apply_ry_rz_1q(g, re, im, nq, q0 + j, ry, rz, 0, &re, &im);
        }
        b_1q[ch] = add_bundle(st, g, @[re_in, im_in, th],
                              @[st_f32(shN), st_f32(shN), st_f32(shTh)],
                              @[re, im]);
        if (b_1q[ch] == UINT32_MAX) return 0;
    }

    // Compile chunked entangler graphs (<= 4 pairs per graph) for (st=d&1, ent=d%3).
    const uint32_t pchunk = 4u;
    uint32_t b_ent[6][4];
    uint32_t n_ech[6] = {0};
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 4; j++) b_ent[i][j] = UINT32_MAX;
    for (uint32_t d = 0u; d < depth; d++) {
        const uint32_t start = d & 1u, ent = d % 3u;
        const uint32_t pat = start * 3u + ent;
        if (n_ech[pat] != 0u) continue;
        const uint32_t npairs = (nq > start + 1u) ? (nq - start) / 2u : 0u;
        const uint32_t ec = npairs > 0u ? (npairs + pchunk - 1u) / pchunk : 0u;
        if (ec > 4u) return 0;
        n_ech[pat] = ec;
        for (uint32_t c = 0u; c < ec; c++) {
            const uint32_t p0 = c * pchunk;
            const uint32_t p1 = p0 + pchunk < npairs ? p0 + pchunk : npairs;
            const uint32_t plen = p1 - p0;
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *re_in =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
            MPSGraphTensor *im_in =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
            if (ent == 0u) {
                MPSGraphTensor *ore = re_in, *oim = im_in;
                mg_apply_ent_range(g, re_in, im_in, nq, start, ent, p0, p1, nil,
                                   0, &ore, &oim);
                b_ent[pat][c] = add_bundle(st, g, @[re_in, im_in],
                                           @[st_f32(shN), st_f32(shN)],
                                           @[ore, oim]);
            } else {
                NSArray<NSNumber *> *shP = @[@(plen)];
                MPSGraphTensor *th2 = [g placeholderWithShape:shP
                                                     dataType:MPSDataTypeFloat32
                                                         name:@"th2"];
                MPSGraphTensor *ore = re_in, *oim = im_in;
                mg_apply_ent_range(g, re_in, im_in, nq, start, ent, p0, p1, th2,
                                   0, &ore, &oim);
                b_ent[pat][c] = add_bundle(
                    st, g, @[re_in, im_in, th2],
                    @[st_f32(shN), st_f32(shN), st_f32(shP)], @[ore, oim]);
            }
            if (b_ent[pat][c] == UINT32_MAX) return 0;
        }
    }

    // Emit step schedule.
    if (!add_step(st, b_split, @[td_buf(st->mg_in, shN2)],
                  @[td_re[0], td_im[0]]))
        return 0;
    uint32_t cur = 0u, gi = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        for (uint32_t ch = 0u; ch < nchunks; ch++) {
            const uint32_t q0 = ch * qchunk;
            const uint32_t q1 = q0 + qchunk < nq ? q0 + qchunk : nq;
            const uint32_t len = q1 - q0;
            id<MTLBuffer> tb = alloc_shared(2u * len * sizeof(float));
            if (!tb) return 0;
            float *tp = (float *)tb.contents;
            for (uint32_t j = 0u; j < len; j++) {
                tp[2u * j] = st->gates[gi++].theta;
                tp[2u * j + 1u] = st->gates[gi++].theta;
            }
            [st->mg_aux_bufs addObject:tb];
            uint32_t nxt = 1u - cur;
            if (!add_step(st, b_1q[ch],
                          @[td_re[cur], td_im[cur], td_buf(tb, @[@(2u * len)])],
                          @[td_re[nxt], td_im[nxt]]))
                return 0;
            cur = nxt;
        }
        const uint32_t start = d & 1u, ent = d % 3u;
        const uint32_t pat = start * 3u + ent;
        const uint32_t npairs = (nq > start + 1u) ? (nq - start) / 2u : 0u;
        for (uint32_t c = 0u; c < n_ech[pat]; c++) {
            const uint32_t p0 = c * pchunk;
            const uint32_t p1 = p0 + pchunk < npairs ? p0 + pchunk : npairs;
            const uint32_t plen = p1 - p0;
            uint32_t nxt = 1u - cur;
            if (ent == 0u) {
                gi += plen;
                if (!add_step(st, b_ent[pat][c], @[td_re[cur], td_im[cur]],
                              @[td_re[nxt], td_im[nxt]]))
                    return 0;
            } else {
                id<MTLBuffer> tb = alloc_shared(plen * sizeof(float));
                if (!tb) return 0;
                float *tp = (float *)tb.contents;
                for (uint32_t k = 0u; k < plen; k++)
                    tp[k] = st->gates[gi++].theta;
                [st->mg_aux_bufs addObject:tb];
                if (!add_step(st, b_ent[pat][c],
                              @[td_re[cur], td_im[cur], td_buf(tb, @[@(plen)])],
                              @[td_re[nxt], td_im[nxt]]))
                    return 0;
            }
            cur = nxt;
        }
    }
    return add_step(st, b_concat, @[td_re[cur], td_im[cur]],
                    @[td_buf(st->mg_out, shN2)]);
}

static int build_mpsg_qft(qsimvs_state *st)
{
    const uint32_t nq = st->n_qubits;
    const uint64_t N = 1ull << nq;
    st->mg_in = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    st->mg_out = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    for (int i = 0; i < 2; i++) {
        st->mg_re[i] = alloc_shared((size_t)N * sizeof(float));
        st->mg_im[i] = alloc_shared((size_t)N * sizeof(float));
    }
    if (!st->mg_in || !st->mg_out || !st->mg_re[0] || !st->mg_im[0] ||
        !st->mg_re[1] || !st->mg_im[1])
        return 0;

    uint32_t b_split = 0u, b_concat = 0u;
    if (!build_mpsg_split_concat(st, &b_split, &b_concat)) return 0;
    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shN = @[@(N)];
    MPSGraphTensorData *td_re[2] = {td_buf(st->mg_re[0], shN),
                                    td_buf(st->mg_re[1], shN)};
    MPSGraphTensorData *td_im[2] = {td_buf(st->mg_im[0], shN),
                                    td_buf(st->mg_im[1], shN)};
    if (!add_step(st, b_split, @[td_buf(st->mg_in, shN2)],
                  @[td_re[0], td_im[0]]))
        return 0;
    uint32_t cur = 0u;

    // Chunk QFT stages j = nq-1..0 into <= 4 stages per graph (zero split/concat!).
    const uint32_t schunk = 4u;
    const float h_mat[4] = {0.7071067811865475244f, 0.7071067811865475244f,
                            0.7071067811865475244f, -0.7071067811865475244f};
    const float row01[2] = {0.0f, 1.0f};
    for (int jhi = (int)nq - 1; jhi >= 0; jhi -= (int)schunk) {
        int jlo = jhi - (int)schunk + 1;
        if (jlo < 0) jlo = 0;
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
        MPSGraphTensor *im_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
        MPSGraphTensor *re = re_in, *im = im_in;
        MPSGraphTensor *uh = mg_const_f32(g, h_mat, @[@1, @2, @2]);
        MPSGraphTensor *m01_3 = mg_const_f32(g, row01, @[@1, @2, @1]);
        for (int j = jhi; j >= jlo; j--) {
            const uint64_t high = 1ull << (nq - 1u - (uint32_t)j);
            const uint64_t low = 1ull << (uint32_t)j;
            NSArray<NSNumber *> *sh3 = @[@(high), @2, @(low)];
            MPSGraphTensor *hr = [g matrixMultiplicationWithPrimaryTensor:uh
                                                          secondaryTensor:[g reshapeTensor:re withShape:sh3 name:nil]
                                                                     name:nil];
            MPSGraphTensor *hi = [g matrixMultiplicationWithPrimaryTensor:uh
                                                          secondaryTensor:[g reshapeTensor:im withShape:sh3 name:nil]
                                                                     name:nil];
            if (j > 0) {
                if (j <= 23) {
                    MPSGraphTensor *coord = [g castTensor:
                                                   [g coordinateAlongAxis:2
                                                                withShape:@[@1, @1, @(low)]
                                                                     name:nil]
                                                   toType:MPSDataTypeFloat32
                                                     name:nil];
                    MPSGraphTensor *sc =
                        [g constantWithScalar:(QSIMVS_PI_D / (double)low)
                                     dataType:MPSDataTypeFloat32];
                    MPSGraphTensor *ang = [g multiplicationWithPrimaryTensor:m01_3
                                                             secondaryTensor:
                                               [g multiplicationWithPrimaryTensor:coord
                                                                  secondaryTensor:sc
                                                                             name:nil]
                                                                        name:nil];
                    MPSGraphTensor *cr = [g cosWithTensor:ang name:nil];
                    MPSGraphTensor *si = [g sinWithTensor:ang name:nil];
                    MPSGraphTensor *pr = [g subtractionWithPrimaryTensor:
                                              [g multiplicationWithPrimaryTensor:hr secondaryTensor:cr name:nil]
                                                       secondaryTensor:
                                              [g multiplicationWithPrimaryTensor:hi secondaryTensor:si name:nil]
                                                                  name:nil];
                    MPSGraphTensor *pi = [g additionWithPrimaryTensor:
                                              [g multiplicationWithPrimaryTensor:hr secondaryTensor:si name:nil]
                                                    secondaryTensor:
                                              [g multiplicationWithPrimaryTensor:hi secondaryTensor:cr name:nil]
                                                               name:nil];
                    re = [g reshapeTensor:pr withShape:shN name:nil];
                    im = [g reshapeTensor:pi withShape:shN name:nil];
                } else {
                    const uint64_t llo = 1ull << 12u;
                    const uint64_t lhi = low >> 12u;
                    NSArray<NSNumber *> *sh4 = @[@(high), @2, @(lhi), @(llo)];
                    MPSGraphTensor *r4 = [g reshapeTensor:hr withShape:sh4 name:nil];
                    MPSGraphTensor *i4 = [g reshapeTensor:hi withShape:sh4 name:nil];
                    MPSGraphTensor *m01_4 = mg_const_f32(g, row01, @[@1, @2, @1, @1]);
                    MPSGraphTensor *ch = [g castTensor:
                                                [g coordinateAlongAxis:2
                                                             withShape:@[@1, @1, @(lhi), @1]
                                                                  name:nil]
                                                toType:MPSDataTypeFloat32
                                                  name:nil];
                    MPSGraphTensor *cl = [g castTensor:
                                                [g coordinateAlongAxis:3
                                                             withShape:@[@1, @1, @1, @(llo)]
                                                                  name:nil]
                                                toType:MPSDataTypeFloat32
                                                  name:nil];
                    MPSGraphTensor *base_ang = [g additionWithPrimaryTensor:
                                                      [g multiplicationWithPrimaryTensor:ch
                                                                         secondaryTensor:
                                                           [g constantWithScalar:(QSIMVS_PI_D / (double)lhi)
                                                                        dataType:MPSDataTypeFloat32]
                                                                                    name:nil]
                                                            secondaryTensor:
                                                      [g multiplicationWithPrimaryTensor:cl
                                                                         secondaryTensor:
                                                           [g constantWithScalar:(QSIMVS_PI_D / (double)low)
                                                                        dataType:MPSDataTypeFloat32]
                                                                                    name:nil]
                                                                       name:nil];
                    MPSGraphTensor *ang =
                        [g multiplicationWithPrimaryTensor:m01_4 secondaryTensor:base_ang name:nil];
                    MPSGraphTensor *cr = [g cosWithTensor:ang name:nil];
                    MPSGraphTensor *si = [g sinWithTensor:ang name:nil];
                    re = [g reshapeTensor:
                                [g subtractionWithPrimaryTensor:
                                       [g multiplicationWithPrimaryTensor:r4 secondaryTensor:cr name:nil]
                                                secondaryTensor:
                                       [g multiplicationWithPrimaryTensor:i4 secondaryTensor:si name:nil]
                                                           name:nil]
                                withShape:shN name:nil];
                    im = [g reshapeTensor:
                                [g additionWithPrimaryTensor:
                                       [g multiplicationWithPrimaryTensor:r4 secondaryTensor:si name:nil]
                                             secondaryTensor:
                                       [g multiplicationWithPrimaryTensor:i4 secondaryTensor:cr name:nil]
                                                        name:nil]
                                withShape:shN name:nil];
                }
            } else {
                re = [g reshapeTensor:hr withShape:shN name:nil];
                im = [g reshapeTensor:hi withShape:shN name:nil];
            }
        }
        uint32_t bidx = add_bundle(st, g, @[re_in, im_in],
                                   @[st_f32(shN), st_f32(shN)], @[re, im]);
        if (bidx == UINT32_MAX) return 0;
        uint32_t nxt = 1u - cur;
        if (!add_step(st, bidx, @[td_re[cur], td_im[cur]],
                      @[td_re[nxt], td_im[nxt]]))
            return 0;
        cur = nxt;
    }

    // Bit-reversal SWAPs via 1-op transposeTensor (dimension 1 <-> 3)!
    const uint32_t nswaps = nq / 2u;
    for (uint32_t s0 = 0u; s0 < nswaps; s0 += 4u) {
        const uint32_t s1 = s0 + 4u < nswaps ? s0 + 4u : nswaps;
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
        MPSGraphTensor *im_in =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
        MPSGraphTensor *re = re_in, *im = im_in;
        for (uint32_t j = s0; j < s1; j++) {
            const uint32_t lo = j, hi = nq - 1u - j;
            const uint64_t A = 1ull << (nq - 1u - hi);
            const uint64_t B = 1ull << (hi - lo - 1u);
            const uint64_t C = 1ull << lo;
            NSArray<NSNumber *> *sh5 = @[@(A), @2, @(B), @2, @(C)];
            re = [g reshapeTensor:
                        [g transposeTensor:[g reshapeTensor:re withShape:sh5 name:nil]
                                 dimension:1
                             withDimension:3
                                      name:nil]
                        withShape:shN name:nil];
            im = [g reshapeTensor:
                        [g transposeTensor:[g reshapeTensor:im withShape:sh5 name:nil]
                                 dimension:1
                             withDimension:3
                                      name:nil]
                        withShape:shN name:nil];
        }
        uint32_t bidx = add_bundle(st, g, @[re_in, im_in],
                                   @[st_f32(shN), st_f32(shN)], @[re, im]);
        if (bidx == UINT32_MAX) return 0;
        uint32_t nxt = 1u - cur;
        if (!add_step(st, bidx, @[td_re[cur], td_im[cur]],
                      @[td_re[nxt], td_im[nxt]]))
            return 0;
        cur = nxt;
    }
    return add_step(st, b_concat, @[td_re[cur], td_im[cur]],
                    @[td_buf(st->mg_out, shN2)]);
}

// Applies a single-qubit X (matmul [[0,1],[1,0]]) or Z (mul [+1,-1]) on
// rank-3 [high, 2, low] — avoids 5D tensors and slow 5D MPSGraph reductions!
static MPSGraphTensor *mg_flip_1q(MPSGraph *g, MPSGraphTensor *t, uint32_t nq,
                                  uint32_t q)
{
    const uint64_t N = 1ull << nq;
    const uint64_t high = 1ull << (nq - 1u - q), low = 1ull << q;
    const float xmat[4] = {0.0f, 1.0f, 1.0f, 0.0f};
    MPSGraphTensor *xm = mg_const_f32(g, xmat, @[@1, @2, @2]);
    MPSGraphTensor *t3 =
        [g reshapeTensor:t withShape:@[@(high), @2, @(low)] name:nil];
    return [g reshapeTensor:
                  [g matrixMultiplicationWithPrimaryTensor:xm secondaryTensor:t3 name:nil]
                  withShape:@[@(N)] name:nil];
}

static MPSGraphTensor *mg_sign_z_1q(MPSGraph *g, MPSGraphTensor *t, uint32_t nq,
                                    uint32_t q)
{
    const uint64_t N = 1ull << nq;
    const uint64_t high = 1ull << (nq - 1u - q), low = 1ull << q;
    const float sgn2[2] = {1.0f, -1.0f};
    MPSGraphTensor *s = mg_const_f32(g, sgn2, @[@1, @2, @1]);
    MPSGraphTensor *t3 =
        [g reshapeTensor:t withShape:@[@(high), @2, @(low)] name:nil];
    return [g reshapeTensor:
                  [g multiplicationWithPrimaryTensor:t3 secondaryTensor:s name:nil]
                  withShape:@[@(N)] name:nil];
}

static MPSGraphTensor *mg_pauli_expect_term(MPSGraph *g, MPSGraphTensor *re,
                                            MPSGraphTensor *im,
                                            MPSGraphTensor *p, uint32_t nq,
                                            const bm_qsim_pauli_term *tm)
{
    const uint32_t xm = tm->x_mask, zm = tm->z_mask;
    if (xm == 0u) {
        MPSGraphTensor *v = p;
        for (uint32_t mask = zm; mask != 0u; mask &= mask - 1u) {
            v = mg_sign_z_1q(g, v, nq, (uint32_t)__builtin_ctz(mask));
        }
        return [g reshapeTensor:[g reductionSumWithTensor:v axes:@[@0] name:nil]
                      withShape:@[@1] name:nil];
    }
    MPSGraphTensor *rr = re, *ir = im;
    for (uint32_t mask = xm; mask != 0u; mask &= mask - 1u) {
        const uint32_t q = (uint32_t)__builtin_ctz(mask);
        rr = mg_flip_1q(g, rr, nq, q);
        ir = mg_flip_1q(g, ir, nq, q);
    }
    const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
    MPSGraphTensor *dot;
    if (ny4 == 0u || ny4 == 2u) {
        dot = [g additionWithPrimaryTensor:
                     [g multiplicationWithPrimaryTensor:re secondaryTensor:rr name:nil]
                           secondaryTensor:
                     [g multiplicationWithPrimaryTensor:im secondaryTensor:ir name:nil]
                                      name:nil];
        if (ny4 == 2u) dot = [g negativeWithTensor:dot name:nil];
    } else if (ny4 == 1u) {
        dot = [g subtractionWithPrimaryTensor:
                     [g multiplicationWithPrimaryTensor:re secondaryTensor:ir name:nil]
                              secondaryTensor:
                     [g multiplicationWithPrimaryTensor:im secondaryTensor:rr name:nil]
                                         name:nil];
    } else {
        dot = [g subtractionWithPrimaryTensor:
                     [g multiplicationWithPrimaryTensor:im secondaryTensor:rr name:nil]
                              secondaryTensor:
                     [g multiplicationWithPrimaryTensor:re secondaryTensor:ir name:nil]
                                         name:nil];
    }
    for (uint32_t mask = zm; mask != 0u; mask &= mask - 1u) {
        dot = mg_sign_z_1q(g, dot, nq, (uint32_t)__builtin_ctz(mask));
    }
    return [g reshapeTensor:[g reductionSumWithTensor:dot axes:@[@0] name:nil]
                  withShape:@[@1] name:nil];
}

static int build_mpsg_pauli(qsimvs_state *st)
{
    const uint32_t nq = st->n_qubits;
    const uint64_t N = 1ull << nq;
    const uint32_t M = st->n_terms;
    st->mg_in = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    st->mg_re[0] = alloc_shared((size_t)N * sizeof(float));
    st->mg_im[0] = alloc_shared((size_t)N * sizeof(float));
    st->mg_re[1] = alloc_shared((size_t)N * sizeof(float)); // stores p = |psi|^2
    st->mg_exp_buf = alloc_shared(64u);
    id<MTLBuffer> acc0 = alloc_shared(64u);
    if (!st->mg_in || !st->mg_re[0] || !st->mg_im[0] || !st->mg_re[1] ||
        !st->mg_exp_buf || !acc0)
        return 0;
    [st->mg_aux_bufs addObject:acc0];

    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shN = @[@(N)];
    NSArray<NSNumber *> *sh1 = @[@1];

    // Step 0: split [N, 2] -> (re, im, p = re^2 + im^2, zero_acc)
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *in_t = [g placeholderWithShape:shN2
                                              dataType:MPSDataTypeFloat32
                                                  name:@"in"];
        NSArray<MPSGraphTensor *> *sp =
            [g splitTensor:in_t numSplits:2 axis:1 name:nil];
        MPSGraphTensor *re = [g reshapeTensor:sp[0] withShape:shN name:nil];
        MPSGraphTensor *im = [g reshapeTensor:sp[1] withShape:shN name:nil];
        MPSGraphTensor *p = [g additionWithPrimaryTensor:
                                   [g multiplicationWithPrimaryTensor:re secondaryTensor:re name:nil]
                                         secondaryTensor:
                                   [g multiplicationWithPrimaryTensor:im secondaryTensor:im name:nil]
                                                    name:nil];
        MPSGraphTensor *z0 =
            [g constantWithScalar:0.0 shape:sh1 dataType:MPSDataTypeFloat32];
        uint32_t b0 = add_bundle(st, g, @[in_t], @[st_f32(shN2)], @[re, im, p, z0]);
        if (b0 == UINT32_MAX) return 0;
        if (!add_step(st, b0, @[td_buf(st->mg_in, shN2)],
                      @[td_buf(st->mg_re[0], shN), td_buf(st->mg_im[0], shN),
                        td_buf(st->mg_re[1], shN), td_buf(acc0, sh1)]))
            return 0;
    }

    // Chunks of <= 4 Pauli terms each to bound MPSGraph workspace safely at n=24.
    const uint32_t csz = 4u;
    id<MTLBuffer> acc_bufs[2] = {acc0, st->mg_exp_buf};
    uint32_t cur_a = 0u;
    for (uint32_t m0 = 0u; m0 < M; m0 += csz) {
        const uint32_t m1 = m0 + csz < M ? m0 + csz : M;
        const int is_last = (m1 == M);
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
        MPSGraphTensor *im =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
        MPSGraphTensor *p =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"p"];
        MPSGraphTensor *acc_in =
            [g placeholderWithShape:sh1 dataType:MPSDataTypeFloat32 name:@"acc"];
        MPSGraphTensor *acc = acc_in;
        for (uint32_t m = m0; m < m1; m++) {
            MPSGraphTensor *ev =
                mg_pauli_expect_term(g, re, im, p, nq, &st->terms[m]);
            MPSGraphTensor *cm =
                [g constantWithScalar:(double)st->terms[m].coeff
                             dataType:MPSDataTypeFloat32];
            acc = [g additionWithPrimaryTensor:acc
                               secondaryTensor:
                                   [g multiplicationWithPrimaryTensor:cm
                                                      secondaryTensor:ev
                                                                 name:nil]
                                          name:nil];
        }
        uint32_t bidx = add_bundle(
            st, g, @[re, im, p, acc_in],
            @[st_f32(shN), st_f32(shN), st_f32(shN), st_f32(sh1)], @[acc]);
        if (bidx == UINT32_MAX) return 0;
        id<MTLBuffer> dst_buf = is_last ? st->mg_exp_buf : acc_bufs[1u - cur_a];
        if (!add_step(st, bidx,
                      @[td_buf(st->mg_re[0], shN), td_buf(st->mg_im[0], shN),
                        td_buf(st->mg_re[1], shN), td_buf(acc_bufs[cur_a], sh1)],
                      @[td_buf(dst_buf, sh1)]))
            return 0;
        cur_a = (dst_buf == acc_bufs[0]) ? 0u : 1u;
    }
    return 1;
}

static void mg_apply_pauli_term_h(MPSGraph *g, MPSGraphTensor *re,
                                  MPSGraphTensor *im, uint32_t nq,
                                  const bm_qsim_pauli_term *tm,
                                  MPSGraphTensor **ore, MPSGraphTensor **oim)
{
    const uint32_t xm = tm->x_mask, zm = tm->z_mask;
    const uint32_t ny4 = (uint32_t)__builtin_popcount(xm & zm) & 3u;
    MPSGraphTensor *tr = re, *ti = im;
    // P |psi> = i^(ny) * X^xm Z^zm |psi>: apply Z first, then X, then coeff * i^(ny)!
    for (uint32_t mask = zm; mask != 0u; mask &= mask - 1u) {
        const uint32_t q = (uint32_t)__builtin_ctz(mask);
        tr = mg_sign_z_1q(g, tr, nq, q);
        ti = mg_sign_z_1q(g, ti, nq, q);
    }
    for (uint32_t mask = xm; mask != 0u; mask &= mask - 1u) {
        const uint32_t q = (uint32_t)__builtin_ctz(mask);
        tr = mg_flip_1q(g, tr, nq, q);
        ti = mg_flip_1q(g, ti, nq, q);
    }
    MPSGraphTensor *cm =
        [g constantWithScalar:(double)tm->coeff dataType:MPSDataTypeFloat32];
    MPSGraphTensor *ncm =
        [g constantWithScalar:-(double)tm->coeff dataType:MPSDataTypeFloat32];
    if (ny4 == 0u) {
        *ore = [g multiplicationWithPrimaryTensor:cm secondaryTensor:tr name:nil];
        *oim = [g multiplicationWithPrimaryTensor:cm secondaryTensor:ti name:nil];
    } else if (ny4 == 2u) {
        *ore = [g multiplicationWithPrimaryTensor:ncm secondaryTensor:tr name:nil];
        *oim = [g multiplicationWithPrimaryTensor:ncm secondaryTensor:ti name:nil];
    } else if (ny4 == 1u) {
        *ore = [g multiplicationWithPrimaryTensor:ncm secondaryTensor:ti name:nil];
        *oim = [g multiplicationWithPrimaryTensor:cm secondaryTensor:tr name:nil];
    } else {
        *ore = [g multiplicationWithPrimaryTensor:cm secondaryTensor:ti name:nil];
        *oim = [g multiplicationWithPrimaryTensor:ncm secondaryTensor:tr name:nil];
    }
}

static int build_mpsg_adjoint(qsimvs_state *st)
{
    const uint32_t nq = st->n_qubits;
    const uint64_t N = 1ull << nq;
    const uint32_t depth = st->depth;
    if (depth > 32u) return 0;
    st->mg_in = alloc_shared((size_t)N * sizeof(bm_qsim_c32));
    st->mg_exp_buf = alloc_shared(64u);
    for (int i = 0; i < 2; i++) {
        st->mg_re[i] = alloc_shared((size_t)N * sizeof(float));
        st->mg_im[i] = alloc_shared((size_t)N * sizeof(float));
        st->mg_lre[i] = alloc_shared((size_t)N * sizeof(float));
        st->mg_lim[i] = alloc_shared((size_t)N * sizeof(float));
    }
    if (!st->mg_in || !st->mg_exp_buf || !st->mg_re[0] || !st->mg_im[0] ||
        !st->mg_re[1] || !st->mg_im[1] || !st->mg_lre[0] || !st->mg_lim[0] ||
        !st->mg_lre[1] || !st->mg_lim[1])
        return 0;

    uint32_t b_split = 0u;
    if (!build_mpsg_split_concat(st, &b_split, NULL)) return 0;

    NSArray<NSNumber *> *shN2 = @[@(N), @2];
    NSArray<NSNumber *> *shN = @[@(N)];
    NSArray<NSNumber *> *sh1 = @[@1];
    MPSGraphTensorData *td_re[2] = {td_buf(st->mg_re[0], shN),
                                    td_buf(st->mg_re[1], shN)};
    MPSGraphTensorData *td_im[2] = {td_buf(st->mg_im[0], shN),
                                    td_buf(st->mg_im[1], shN)};
    MPSGraphTensorData *td_lre[2] = {td_buf(st->mg_lre[0], shN),
                                     td_buf(st->mg_lre[1], shN)};
    MPSGraphTensorData *td_lim[2] = {td_buf(st->mg_lim[0], shN),
                                     td_buf(st->mg_lim[1], shN)};

    // Compile chunked 1q (<= 4 qubits) fwd / unc / autodiff-grad graphs.
    const uint32_t qchunk = 4u;
    const uint32_t nqch = (nq + qchunk - 1u) / qchunk;
    if (nqch > 8u) return 0;
    uint32_t b_1q_fwd[8], b_1q_unc[8], b_1q_grad[8];
    for (uint32_t ch = 0u; ch < nqch; ch++) {
        const uint32_t q0 = ch * qchunk;
        const uint32_t q1 = q0 + qchunk < nq ? q0 + qchunk : nq;
        const uint32_t len = q1 - q0;
        NSArray<NSNumber *> *shTh = @[@(2u * len)];
        // Forward 1q chunk
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *re_in =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
            MPSGraphTensor *im_in =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
            MPSGraphTensor *th =
                [g placeholderWithShape:shTh dataType:MPSDataTypeFloat32 name:@"th"];
            MPSGraphTensor *re = re_in, *im = im_in;
            for (uint32_t j = 0u; j < len; j++) {
                MPSGraphTensor *ry =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j) length:1 name:nil];
                MPSGraphTensor *rz =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j + 1u) length:1 name:nil];
                mg_apply_ry_rz_1q(g, re, im, nq, q0 + j, ry, rz, 0, &re, &im);
            }
            b_1q_fwd[ch] = add_bundle(
                st, g, @[re_in, im_in, th],
                @[st_f32(shN), st_f32(shN), st_f32(shTh)], @[re, im]);
            if (b_1q_fwd[ch] == UINT32_MAX) return 0;
        }
        // Uncompute 1q chunk on (pa, la) -> (pb, lb)
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *pa_r =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"par"];
            MPSGraphTensor *pa_i =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pai"];
            MPSGraphTensor *la_r =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lar"];
            MPSGraphTensor *la_i =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lai"];
            MPSGraphTensor *th =
                [g placeholderWithShape:shTh dataType:MPSDataTypeFloat32 name:@"th"];
            MPSGraphTensor *pb_r = pa_r, *pb_i = pa_i;
            MPSGraphTensor *lb_r = la_r, *lb_i = la_i;
            for (uint32_t j = 0u; j < len; j++) {
                MPSGraphTensor *ry =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j) length:1 name:nil];
                MPSGraphTensor *rz =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j + 1u) length:1 name:nil];
                mg_apply_ry_rz_1q(g, pb_r, pb_i, nq, q0 + j, ry, rz, 1, &pb_r, &pb_i);
                mg_apply_ry_rz_1q(g, lb_r, lb_i, nq, q0 + j, ry, rz, 1, &lb_r, &lb_i);
            }
            b_1q_unc[ch] = add_bundle(
                st, g, @[pa_r, pa_i, la_r, la_i, th],
                @[st_f32(shN), st_f32(shN), st_f32(shN), st_f32(shN),
                  st_f32(shTh)],
                @[pb_r, pb_i, lb_r, lb_i]);
            if (b_1q_unc[ch] == UINT32_MAX) return 0;
        }
        // Native MPSGraph autodiff gradient for 1q chunk
        {
            MPSGraph *g = [[MPSGraph alloc] init];
            MPSGraphTensor *pb_r =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pbr"];
            MPSGraphTensor *pb_i =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pbi"];
            MPSGraphTensor *la_r =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lar"];
            MPSGraphTensor *la_i =
                [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lai"];
            MPSGraphTensor *th =
                [g placeholderWithShape:shTh dataType:MPSDataTypeFloat32 name:@"th"];
            MPSGraphTensor *pf_r = pb_r, *pf_i = pb_i;
            for (uint32_t j = 0u; j < len; j++) {
                MPSGraphTensor *ry =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j) length:1 name:nil];
                MPSGraphTensor *rz =
                    [g sliceTensor:th dimension:0 start:(NSInteger)(2u * j + 1u) length:1 name:nil];
                mg_apply_ry_rz_1q(g, pf_r, pf_i, nq, q0 + j, ry, rz, 0, &pf_r, &pf_i);
            }
            MPSGraphTensor *two =
                [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *dot = [g additionWithPrimaryTensor:
                                         [g multiplicationWithPrimaryTensor:la_r secondaryTensor:pf_r name:nil]
                                               secondaryTensor:
                                         [g multiplicationWithPrimaryTensor:la_i secondaryTensor:pf_i name:nil]
                                                          name:nil];
            MPSGraphTensor *sc = [g multiplicationWithPrimaryTensor:two
                                                    secondaryTensor:
                                        [g reductionSumWithTensor:dot axes:@[@0] name:nil]
                                                               name:nil];
            NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
                [g gradientForPrimaryTensor:sc withTensors:@[th] name:nil];
            MPSGraphTensor *g1 = grads[th];
            if (g1 == nil) return 0;
            b_1q_grad[ch] = add_bundle(
                st, g, @[pb_r, pb_i, la_r, la_i, th],
                @[st_f32(shN), st_f32(shN), st_f32(shN), st_f32(shN),
                  st_f32(shTh)],
                @[g1]);
            if (b_1q_grad[ch] == UINT32_MAX) return 0;
        }
    }

    // Compile chunked entangler (<= 6 pairs) fwd / unc / autodiff-grad graphs.
    const uint32_t pchunk = 6u;
    uint32_t b_e_fwd[6][3], b_e_unc[6][3], b_e_grad[6][3];
    uint32_t n_ech[6] = {0};
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 3; j++) {
            b_e_fwd[i][j] = UINT32_MAX;
            b_e_unc[i][j] = UINT32_MAX;
            b_e_grad[i][j] = UINT32_MAX;
        }
    for (uint32_t d = 0u; d < depth; d++) {
        const uint32_t start = d & 1u, ent = d % 3u;
        const uint32_t pat = start * 3u + ent;
        if (n_ech[pat] != 0u) continue;
        const uint32_t npairs = (nq > start + 1u) ? (nq - start) / 2u : 0u;
        const uint32_t ec = npairs > 0u ? (npairs + pchunk - 1u) / pchunk : 0u;
        if (ec > 3u) return 0;
        n_ech[pat] = ec;
        for (uint32_t c = 0u; c < ec; c++) {
            const uint32_t p0 = c * pchunk;
            const uint32_t p1 = p0 + pchunk < npairs ? p0 + pchunk : npairs;
            const uint32_t plen = p1 - p0;
            NSArray<NSNumber *> *shP = @[@(plen)];
            // Fwd entangler
            {
                MPSGraph *g = [[MPSGraph alloc] init];
                MPSGraphTensor *re_in =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
                MPSGraphTensor *im_in =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
                MPSGraphTensor *th2 =
                    (ent != 0u) ? [g placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"th2"]
                                : nil;
                MPSGraphTensor *ore = re_in, *oim = im_in;
                mg_apply_ent_range(g, re_in, im_in, nq, start, ent, p0, p1, th2,
                                   0, &ore, &oim);
                b_e_fwd[pat][c] =
                    (ent != 0u)
                        ? add_bundle(st, g, @[re_in, im_in, th2],
                                     @[st_f32(shN), st_f32(shN), st_f32(shP)],
                                     @[ore, oim])
                        : add_bundle(st, g, @[re_in, im_in],
                                     @[st_f32(shN), st_f32(shN)], @[ore, oim]);
                if (b_e_fwd[pat][c] == UINT32_MAX) return 0;
            }
            // Uncompute entangler on (pa, la)
            {
                MPSGraph *g = [[MPSGraph alloc] init];
                MPSGraphTensor *pa_r =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"par"];
                MPSGraphTensor *pa_i =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pai"];
                MPSGraphTensor *la_r =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lar"];
                MPSGraphTensor *la_i =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lai"];
                MPSGraphTensor *th2 =
                    (ent != 0u) ? [g placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"th2"]
                                : nil;
                MPSGraphTensor *pb_r = pa_r, *pb_i = pa_i, *lb_r = la_r,
                               *lb_i = la_i;
                mg_apply_ent_range(g, pa_r, pa_i, nq, start, ent, p0, p1, th2,
                                   1, &pb_r, &pb_i);
                mg_apply_ent_range(g, la_r, la_i, nq, start, ent, p0, p1, th2,
                                   1, &lb_r, &lb_i);
                b_e_unc[pat][c] =
                    (ent != 0u)
                        ? add_bundle(st, g, @[pa_r, pa_i, la_r, la_i, th2],
                                     @[st_f32(shN), st_f32(shN), st_f32(shN),
                                       st_f32(shN), st_f32(shP)],
                                     @[pb_r, pb_i, lb_r, lb_i])
                        : add_bundle(st, g, @[pa_r, pa_i, la_r, la_i],
                                     @[st_f32(shN), st_f32(shN), st_f32(shN),
                                       st_f32(shN)],
                                     @[pb_r, pb_i, lb_r, lb_i]);
                if (b_e_unc[pat][c] == UINT32_MAX) return 0;
            }
            // Autodiff grad entangler (when ent != 0)
            if (ent != 0u) {
                MPSGraph *g = [[MPSGraph alloc] init];
                MPSGraphTensor *pb_r =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pbr"];
                MPSGraphTensor *pb_i =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"pbi"];
                MPSGraphTensor *la_r =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lar"];
                MPSGraphTensor *la_i =
                    [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"lai"];
                MPSGraphTensor *th2 =
                    [g placeholderWithShape:shP dataType:MPSDataTypeFloat32 name:@"th2"];
                MPSGraphTensor *pf_r = pb_r, *pf_i = pb_i;
                mg_apply_ent_range(g, pb_r, pb_i, nq, start, ent, p0, p1, th2,
                                   0, &pf_r, &pf_i);
                MPSGraphTensor *two =
                    [g constantWithScalar:2.0 dataType:MPSDataTypeFloat32];
                MPSGraphTensor *dot = [g additionWithPrimaryTensor:
                                             [g multiplicationWithPrimaryTensor:la_r secondaryTensor:pf_r name:nil]
                                                   secondaryTensor:
                                             [g multiplicationWithPrimaryTensor:la_i secondaryTensor:pf_i name:nil]
                                                              name:nil];
                MPSGraphTensor *sc = [g multiplicationWithPrimaryTensor:two
                                                        secondaryTensor:
                                            [g reductionSumWithTensor:dot axes:@[@0] name:nil]
                                                                   name:nil];
                NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads =
                    [g gradientForPrimaryTensor:sc withTensors:@[th2] name:nil];
                MPSGraphTensor *g2 = grads[th2];
                if (g2 == nil) return 0;
                b_e_grad[pat][c] = add_bundle(
                    st, g, @[pb_r, pb_i, la_r, la_i, th2],
                    @[st_f32(shN), st_f32(shN), st_f32(shN), st_f32(shN),
                      st_f32(shP)],
                    @[g2]);
                if (b_e_grad[pat][c] == UINT32_MAX) return 0;
            }
        }
    }

    // Compile H |psi> + energy graph (in 1 bundle of <= 16 zero-split Pauli terms).
    uint32_t b_ham = UINT32_MAX;
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *re =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"re"];
        MPSGraphTensor *im =
            [g placeholderWithShape:shN dataType:MPSDataTypeFloat32 name:@"im"];
        MPSGraphTensor *lr = nil, *li = nil;
        for (uint32_t m = 0u; m < st->n_terms; m++) {
            MPSGraphTensor *tr = nil, *ti = nil;
            mg_apply_pauli_term_h(g, re, im, nq, &st->terms[m], &tr, &ti);
            if (lr == nil) {
                lr = tr;
                li = ti;
            } else {
                lr = [g additionWithPrimaryTensor:lr secondaryTensor:tr name:nil];
                li = [g additionWithPrimaryTensor:li secondaryTensor:ti name:nil];
            }
        }
        MPSGraphTensor *edot = [g additionWithPrimaryTensor:
                                      [g multiplicationWithPrimaryTensor:re secondaryTensor:lr name:nil]
                                            secondaryTensor:
                                      [g multiplicationWithPrimaryTensor:im secondaryTensor:li name:nil]
                                                       name:nil];
        MPSGraphTensor *en =
            [g reshapeTensor:[g reductionSumWithTensor:edot axes:@[@0] name:nil]
                   withShape:sh1 name:nil];
        b_ham = add_bundle(st, g, @[re, im], @[st_f32(shN), st_f32(shN)],
                           @[lr, li, en]);
        if (b_ham == UINT32_MAX) return 0;
    }

    // Pre-allocate per-chunk theta buffers & track offsets.
    const uint32_t max_gbufs = (nqch + 3u) * depth;
    st->mg_grad_offs = (uint32_t *)calloc(max_gbufs, sizeof(uint32_t));
    st->mg_grad_lens = (uint32_t *)calloc(max_gbufs, sizeof(uint32_t));
    if (!st->mg_grad_offs || !st->mg_grad_lens) return 0;
    id<MTLBuffer> th1_b[32][8];
    uint32_t off1_b[32][8], len1_b[32][8];
    id<MTLBuffer> th2_b[32][3];
    uint32_t off2_b[32][3], len2_b[32][3];
    uint32_t gi = 0u, pi = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        for (uint32_t ch = 0u; ch < nqch; ch++) {
            const uint32_t q0 = ch * qchunk;
            const uint32_t q1 = q0 + qchunk < nq ? q0 + qchunk : nq;
            const uint32_t len = 2u * (q1 - q0);
            th1_b[d][ch] = alloc_shared(len * sizeof(float));
            if (!th1_b[d][ch]) return 0;
            float *p = (float *)th1_b[d][ch].contents;
            off1_b[d][ch] = pi;
            len1_b[d][ch] = len;
            for (uint32_t k = 0u; k < len; k++) {
                p[k] = st->gates[gi++].theta;
                pi++;
            }
            [st->mg_aux_bufs addObject:th1_b[d][ch]];
        }
        const uint32_t start = d & 1u, ent = d % 3u;
        const uint32_t pat = start * 3u + ent;
        const uint32_t npairs = (nq > start + 1u) ? (nq - start) / 2u : 0u;
        for (uint32_t c = 0u; c < n_ech[pat]; c++) {
            const uint32_t p0 = c * pchunk;
            const uint32_t p1 = p0 + pchunk < npairs ? p0 + pchunk : npairs;
            const uint32_t plen = p1 - p0;
            len2_b[d][c] = plen;
            if (ent != 0u) {
                th2_b[d][c] = alloc_shared(plen * sizeof(float));
                if (!th2_b[d][c]) return 0;
                float *p = (float *)th2_b[d][c].contents;
                off2_b[d][c] = pi;
                for (uint32_t k = 0u; k < plen; k++) {
                    p[k] = st->gates[gi++].theta;
                    pi++;
                }
                [st->mg_aux_bufs addObject:th2_b[d][c]];
            } else {
                gi += plen;
                th2_b[d][c] = nil;
                off2_b[d][c] = 0u;
            }
        }
    }

    // Emit schedule: split -> forward chunks -> H|psi> -> backward chunks!
    if (!add_step(st, b_split, @[td_buf(st->mg_in, shN2)],
                  @[td_re[0], td_im[0]]))
        return 0;
    uint32_t cur_p = 0u;
    for (uint32_t d = 0u; d < depth; d++) {
        for (uint32_t ch = 0u; ch < nqch; ch++) {
            uint32_t nxt_p = 1u - cur_p;
            if (!add_step(st, b_1q_fwd[ch],
                          @[td_re[cur_p], td_im[cur_p],
                            td_buf(th1_b[d][ch], @[@(len1_b[d][ch])])],
                          @[td_re[nxt_p], td_im[nxt_p]]))
                return 0;
            cur_p = nxt_p;
        }
        const uint32_t pat = (d & 1u) * 3u + (d % 3u);
        const uint32_t ent = d % 3u;
        for (uint32_t c = 0u; c < n_ech[pat]; c++) {
            uint32_t nxt_p = 1u - cur_p;
            NSArray<MPSGraphTensorData *> *ins =
                (ent != 0u) ? @[td_re[cur_p], td_im[cur_p],
                                td_buf(th2_b[d][c], @[@(len2_b[d][c])])]
                            : @[td_re[cur_p], td_im[cur_p]];
            if (!add_step(st, b_e_fwd[pat][c], ins,
                          @[td_re[nxt_p], td_im[nxt_p]]))
                return 0;
            cur_p = nxt_p;
        }
    }
    if (!add_step(st, b_ham, @[td_re[cur_p], td_im[cur_p]],
                  @[td_lre[0], td_lim[0], td_buf(st->mg_exp_buf, sh1)]))
        return 0;
    uint32_t cur_l = 0u;
    for (int di = (int)depth - 1; di >= 0; di--) {
        const uint32_t d = (uint32_t)di;
        const uint32_t pat = (d & 1u) * 3u + (d % 3u);
        const uint32_t ent = d % 3u;
        for (int ci = (int)n_ech[pat] - 1; ci >= 0; ci--) {
            const uint32_t c = (uint32_t)ci;
            uint32_t nxt_p = 1u - cur_p, nxt_l = 1u - cur_l;
            if (ent != 0u) {
                MPSGraphTensorData *td2 = td_buf(th2_b[d][c], @[@(len2_b[d][c])]);
                if (!add_step(st, b_e_unc[pat][c],
                              @[td_re[cur_p], td_im[cur_p], td_lre[cur_l],
                                td_lim[cur_l], td2],
                              @[td_re[nxt_p], td_im[nxt_p], td_lre[nxt_l],
                                td_lim[nxt_l]]))
                    return 0;
                id<MTLBuffer> gb = alloc_shared(len2_b[d][c] * sizeof(float));
                if (!gb) return 0;
                uint32_t gidx = st->mg_n_grad_bufs++;
                [st->mg_grad_bufs addObject:gb];
                st->mg_grad_offs[gidx] = off2_b[d][c];
                st->mg_grad_lens[gidx] = len2_b[d][c];
                if (!add_step(st, b_e_grad[pat][c],
                              @[td_re[nxt_p], td_im[nxt_p], td_lre[cur_l],
                                td_lim[cur_l], td2],
                              @[td_buf(gb, @[@(len2_b[d][c])])]))
                    return 0;
            } else {
                if (!add_step(st, b_e_unc[pat][c],
                              @[td_re[cur_p], td_im[cur_p], td_lre[cur_l],
                                td_lim[cur_l]],
                              @[td_re[nxt_p], td_im[nxt_p], td_lre[nxt_l],
                                td_lim[nxt_l]]))
                    return 0;
            }
            cur_p = nxt_p;
            cur_l = nxt_l;
        }
        for (int chi = (int)nqch - 1; chi >= 0; chi--) {
            const uint32_t ch = (uint32_t)chi;
            uint32_t nxt_p = 1u - cur_p, nxt_l = 1u - cur_l;
            MPSGraphTensorData *td1 = td_buf(th1_b[d][ch], @[@(len1_b[d][ch])]);
            if (!add_step(st, b_1q_unc[ch],
                          @[td_re[cur_p], td_im[cur_p], td_lre[cur_l],
                            td_lim[cur_l], td1],
                          @[td_re[nxt_p], td_im[nxt_p], td_lre[nxt_l],
                            td_lim[nxt_l]]))
                return 0;
            id<MTLBuffer> gb = alloc_shared(len1_b[d][ch] * sizeof(float));
            if (!gb) return 0;
            uint32_t gidx = st->mg_n_grad_bufs++;
            [st->mg_grad_bufs addObject:gb];
            st->mg_grad_offs[gidx] = off1_b[d][ch];
            st->mg_grad_lens[gidx] = len1_b[d][ch];
            if (!add_step(st, b_1q_grad[ch],
                          @[td_re[nxt_p], td_im[nxt_p], td_lre[cur_l],
                            td_lim[cur_l], td1],
                          @[td_buf(gb, @[@(len1_b[d][ch])])]))
                return 0;
            cur_p = nxt_p;
            cur_l = nxt_l;
        }
    }
    return 1;
}


// ---------------------------------------------------------------------------
// Candidate Dispatch, Strict && Verification, Sampling, and vs_qsim_prepare
// ---------------------------------------------------------------------------

static const char *cand_name(qsimvs_kind kind, qsimvs_cand c)
{
    if (c == QC_GCD_10C) return "gcd.10c";
    if (c == QC_VDSP_10C) {
        return kind == QVS_GATE2Q ? "cblas.cgemm" : "vdsp.10c";
    }
    if (c == QC_CPU_1T) return "cpu.1t";
    if (c == QC_MPSG_L1) return "mpsg.l1.ev";
    if (c == QC_MPSG_L0) return "mpsg.l0.ev";
    if (c == QC_MPSG_EX_L1) return "mpsg.exl1.ev";
    return "mpsg.exl0.ev";
}

static bm_status run_ours_once(qsimvs_state *st)
{
    if (st->kind == QVS_GATE2Q) {
        return bm_gpu_qsim_apply_2q_f32(
            st->eng, (__bridge void *)st->ours_psi,
            (__bridge void *)st->ours_psi, st->n_qubits, st->g2_q0, st->g2_q1,
            st->g2_u, 0u);
    }
    if (st->kind == QVS_GPU_CIRCUIT || st->kind == QVS_HETERO_CIRCUIT ||
        st->kind == QVS_GPU_QFT) {
        return bm_gpu_qsim_run_circuit_f32(
            st->eng, (__bridge void *)st->ours_psi,
            (__bridge void *)st->ours_psi, st->gates, &st->circ_p, NULL);
    }
    if (st->kind == QVS_HETERO_PAULI) {
        return bm_gpu_qsim_pauli_expect_f32(
            st->eng, (__bridge void *)st->ours_psi, st->terms, &st->pauli_p,
            &st->ours_exp, NULL, NULL);
    }
    return bm_gpu_qsim_adjoint_grad_f32(
        st->eng, (__bridge void *)st->ours_psi, NULL, st->gates, st->terms,
        &st->ours_exp, (__bridge void *)st->ours_grad_buf, &st->adj_p, NULL);
}

static bm_status run_mpsg_once(qsimvs_state *st, qsimvs_cand c)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferFromCommandQueue:g_qvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        for (uint32_t i = 0u; i < st->mg_n_steps; i++) {
            bm_status es =
                encode_bundle(mcb, &st->mg_bundles[st->mg_steps[i].bundle_idx],
                              &st->mg_steps[i].args, c);
            if (es != BM_OK) return es;
        }
        bm_status ws = wait_mps_cb(mcb);
        if (ws != BM_OK) return ws;
        if (st->kind == QVS_HETERO_PAULI) {
            st->base_exp = ((const float *)st->mg_exp_buf.contents)[0];
        } else if (st->kind == QVS_GPU_ADJOINT) {
            st->base_exp = ((const float *)st->mg_exp_buf.contents)[0];
            for (uint32_t i = 0u; i < st->mg_n_grad_bufs; i++) {
                id<MTLBuffer> gb = st->mg_grad_bufs[i];
                memcpy(st->base_grad_out + st->mg_grad_offs[i], gb.contents,
                       (size_t)st->mg_grad_lens[i] * sizeof(float));
            }
        }
        return BM_OK;
    }
}

static bm_status run_base_cand(qsimvs_state *st, qsimvs_cand c)
{
    if (is_mpsg_cand(c)) {
        return run_mpsg_once(st, c);
    }
    dispatch_queue_t dq =
        dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    if (st->kind == QVS_GATE2Q) {
        if (c == QC_VDSP_10C) {
            base_gate2q_cblas(st);
        } else if (c == QC_GCD_10C) {
            base_apply_2q_f32(st->base_work, st->n_qubits, st->g2_q0, st->g2_q1,
                              st->g2_u, dq, QSIMVS_CPU_THREADS);
        } else {
            base_apply_2q_f32(st->base_work, st->n_qubits, st->g2_q0, st->g2_q1,
                              st->g2_u, dq, 1u);
        }
        return BM_OK;
    }
    if (st->kind == QVS_GPU_CIRCUIT || st->kind == QVS_HETERO_CIRCUIT ||
        st->kind == QVS_GPU_QFT) {
        base_circuit_cpu(st, c == QC_GCD_10C ? QSIMVS_CPU_THREADS : 1u);
        return BM_OK;
    }
    if (st->kind == QVS_HETERO_PAULI) {
        if (c == QC_VDSP_10C) base_pauli_vdsp(st);
        else base_pauli_cpu(st, c == QC_GCD_10C ? QSIMVS_CPU_THREADS : 1u);
        return BM_OK;
    }
    base_adjoint_cpu(st, c == QC_GCD_10C ? QSIMVS_CPU_THREADS : 1u);
    return BM_OK;
}

static bm_status qsimvs_sample(void *ptr, int side, uint32_t calls,
                               uint64_t *ns)
{
    qsimvs_state *st = (qsimvs_state *)ptr;
    const uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t i = 0u; i < calls; i++) {
        bm_status ms = (side == VS_OURS) ? run_ours_once(st)
                                         : run_base_cand(st, st->base_cand);
        if (ms != BM_OK) return ms;
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

static void verify_outputs(const qsimvs_state *st, const bm_qsim_c32 *got_psi,
                           float got_exp, const float *got_grad,
                           const double *ref_re, const double *ref_im,
                           double ref_exp, const double *ref_grad, int *pass,
                           char *buf, size_t buf_sz)
{
    const uint64_t N = 1ull << st->n_qubits;
    if (st->kind == QVS_HETERO_PAULI) {
        double rl = 0.0, ma = 0.0;
        check_f32_strict(&got_exp, &ref_exp, 1u, 1e-4, 1e-4, pass, &rl, &ma);
        snprintf(buf, buf_sz, "%s rel=%.2e max=%.2e (E=%.5f)",
                 *pass ? "pass" : "FAIL", rl, ma, (double)got_exp);
        return;
    }
    if (st->kind == QVS_GPU_ADJOINT) {
        int pe = 0, pg = 0;
        double rle = 0.0, mae = 0.0, rlg = 0.0, mag = 0.0;
        check_f32_strict(&got_exp, &ref_exp, 1u, 1e-4, 1e-4, &pe, &rle, &mae);
        check_f32_strict(got_grad, ref_grad, st->n_params, 1e-3, 1e-3, &pg,
                         &rlg, &mag);
        *pass = (pe && pg);
        snprintf(buf, buf_sz, "%s E_rel=%.2e g_rel=%.2e g_max=%.2e",
                 *pass ? "pass" : "FAIL", rle, rlg, mag);
        return;
    }
    double rl = 0.0, ma = 0.0;
    const double tol_rel = (st->kind == QVS_GPU_QFT) ? 5e-5 : 2e-5;
    const double tol_abs = (st->kind == QVS_GPU_QFT) ? 5e-5 : 2e-5;
    check_c32_strict(got_psi, ref_re, ref_im, (size_t)N, tol_rel, tol_abs, pass,
                     &rl, &ma);
    snprintf(buf, buf_sz, "%s rel_l2=%.2e max_abs=%.2e",
             *pass ? "pass" : "FAIL", rl, ma);
}

static int parse_qsim_case(const char *name, qsimvs_kind *out)
{
    if (strcmp(name, "gpu.qsim.gate2q.f32") == 0) {
        *out = QVS_GATE2Q;
        return 1;
    }
    if (strcmp(name, "gpu.qsim.circuit.f32") == 0) {
        *out = QVS_GPU_CIRCUIT;
        return 1;
    }
    if (strcmp(name, "qsim.hetero.circuit.f32") == 0) {
        *out = QVS_HETERO_CIRCUIT;
        return 1;
    }
    if (strcmp(name, "gpu.qsim.qft.f32") == 0) {
        *out = QVS_GPU_QFT;
        return 1;
    }
    if (strcmp(name, "qsim.hetero.pauli.f32") == 0) {
        *out = QVS_HETERO_PAULI;
        return 1;
    }
    if (strcmp(name, "gpu.qsim.adjoint.f32") == 0) {
        *out = QVS_GPU_ADJOINT;
        return 1;
    }
    return 0;
}

static double gate_flops(const bm_qsim_gate *g, double N)
{
    if (g->kind >= BM_QSIM_GATE_U2 && g->kind <= BM_QSIM_GATE_U3)
        return 14.0 * N;
    if (g->kind == BM_QSIM_GATE_U4) return 30.0 * N;
    if (g->kind == BM_QSIM_GATE_RZZ) return 6.0 * N;
    if (g->kind == BM_QSIM_GATE_CRZ) return 3.0 * N;
    if (g->kind == BM_QSIM_GATE_CPHASE) return 1.5 * N;
    if (g->kind == BM_QSIM_GATE_CNOT || g->kind == BM_QSIM_GATE_SWAP)
        return 0.0;
    return 30.0 * N;
}

bm_status vs_qsim_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    @autoreleasepool {
        qsimvs_kind kind;
        if (!request || !pair || !parse_qsim_case(request->name, &kind)) {
            snprintf(message, message_size, "unknown qsim case: %s",
                     request ? request->name : "(null)");
            return BM_ERR_ARG;
        }
        bm_status ms = qvs_open_metal(message, message_size);
        if (ms != BM_OK) return ms;

        uint32_t nq = 0u, depth = 1u, n_terms = 0u;
        if (kind == QVS_GATE2Q || kind == QVS_GPU_QFT) {
            if (request->dim_count != 1) {
                snprintf(message, message_size, "%s expects 1 dim (n_qubits)",
                         request->name);
                return BM_ERR_ARG;
            }
            nq = (uint32_t)request->dims[0];
        } else if (kind == QVS_HETERO_PAULI) {
            if (request->dim_count != 2) {
                snprintf(message, message_size,
                         "%s expects 2 dims (n_qubits x M_terms)",
                         request->name);
                return BM_ERR_ARG;
            }
            nq = (uint32_t)request->dims[0];
            n_terms = (uint32_t)request->dims[1];
            if (n_terms == 0u || n_terms > BM_QSIM_MAX_PAULI_TERMS) {
                snprintf(message, message_size, "M_terms=%u out of range",
                         n_terms);
                return BM_ERR_ARG;
            }
        } else {
            if (request->dim_count != 2) {
                snprintf(message, message_size,
                         "%s expects 2 dims (n_qubits x depth)", request->name);
                return BM_ERR_ARG;
            }
            nq = (uint32_t)request->dims[0];
            depth = (uint32_t)request->dims[1];
            if (depth == 0u || depth > 64u) {
                snprintf(message, message_size, "depth=%u out of range 1..64",
                         depth);
                return BM_ERR_ARG;
            }
        }
        if (nq < 4u || nq > QSIMVS_MAX_QUBITS) {
            snprintf(message, message_size, "n_qubits=%u out of range 4..%u",
                     nq, QSIMVS_MAX_QUBITS);
            return BM_ERR_ARG;
        }

        // Strict RAM cap <= 6 GiB (safely fits inside 24 GiB unified memory).
        const uint64_t N = 1ull << nq;
        const uint64_t sv_bytes = N * sizeof(bm_qsim_c32);
        const uint64_t mult = (kind == QVS_GPU_ADJOINT) ? 14ull : 9ull;
        if (sv_bytes * mult > QSIMVS_MAX_RAM_BYTES) {
            snprintf(message, message_size,
                     "n_qubits=%u exceeds 6 GiB per-case benchmark RAM cap",
                     nq);
            return BM_ERR_MEMORY;
        }

        qsimvs_state *st = (qsimvs_state *)calloc(1u, sizeof *st);
        if (!st) {
            snprintf(message, message_size, "OOM allocating qsimvs_state");
            return BM_ERR_MEMORY;
        }
        st->kind = kind;
        st->n_qubits = nq;
        st->depth = depth;
        st->mg_aux_bufs = [NSMutableArray array];
        st->mg_grad_bufs = [NSMutableArray array];

        const bm_qsim_mode mode =
            (kind == QVS_HETERO_CIRCUIT || kind == QVS_HETERO_PAULI)
                ? BM_QSIM_HETERO
                : BM_QSIM_GPU;
        ms = bm_gpu_qsim_create((__bridge void *)g_qvs_dev,
                                (__bridge void *)g_qvs_q, mode, &st->eng,
                                message, message_size);
        if (ms != BM_OK) {
            qsimvs_release(st);
            return ms;
        }

        uint64_t seed = 0xC122000012345678ull ^ ((uint64_t)kind << 48) ^
                        ((uint64_t)nq << 16) ^ (uint64_t)depth ^
                        ((uint64_t)n_terms << 8);
        dispatch_queue_t dq =
            dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);

        // Allocate statevector buffers.
        st->ours_psi = alloc_shared((size_t)sv_bytes);
        st->base_in = (bm_qsim_c32 *)malloc((size_t)sv_bytes);
        st->base_work = (kind == QVS_HETERO_PAULI)
                            ? NULL
                            : (bm_qsim_c32 *)malloc((size_t)sv_bytes);
        if (!st->ours_psi || !st->base_in ||
            (kind != QVS_HETERO_PAULI && !st->base_work)) {
            snprintf(message, message_size, "OOM allocating statevectors");
            qsimvs_release(st);
            return BM_ERR_MEMORY;
        }
        make_state_parallel(nq, seed, st->base_in, dq);
        memcpy(st->ours_psi.contents, st->base_in, (size_t)sv_bytes);

        // Build workload & pure-double reference.
        double *ref_re = NULL, *ref_im = NULL, *ref_grad = NULL;
        double ref_exp = 0.0;

        if (kind == QVS_GATE2Q) {
            st->g2_q0 = nq - 2u;
            st->g2_q1 = nq - 3u;
            make_haar_u4(&seed, st->g2_u);
            ref_re = (double *)malloc((size_t)N * sizeof(double));
            ref_im = (double *)malloc((size_t)N * sizeof(double));
            if (!ref_re || !ref_im) {
                free(ref_re); free(ref_im);
                snprintf(message, message_size, "OOM in gate2q ref");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
                const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
                const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
                for (uint64_t i = s; i < e; i++) {
                    ref_re[i] = (double)st->base_in[i].re;
                    ref_im[i] = (double)st->base_in[i].im;
                }
            });
            ref_apply_2q_d(ref_re, ref_im, nq, st->g2_q0, st->g2_q1, st->g2_u,
                           dq);
            st->has_mpsg = build_mpsg_gate2q(st);
        } else if (kind == QVS_GPU_CIRCUIT || kind == QVS_HETERO_CIRCUIT) {
            const uint32_t max_g = depth * (3u * nq);
            st->gates = (bm_qsim_gate *)calloc(max_g, sizeof(bm_qsim_gate));
            if (!st->gates) {
                snprintf(message, message_size, "OOM in circuit gates");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->n_gates = build_brickwork(nq, depth, &seed, st->gates, 0, NULL);
            st->circ_p = (bm_qsim_circuit_params){nq, st->n_gates, 6u, 0u, 0u};
            ref_re = (double *)malloc((size_t)N * sizeof(double));
            ref_im = (double *)malloc((size_t)N * sizeof(double));
            if (!ref_re || !ref_im) {
                free(ref_re); free(ref_im);
                snprintf(message, message_size, "OOM in circuit ref");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
                const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
                const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
                for (uint64_t i = s; i < e; i++) {
                    ref_re[i] = (double)st->base_in[i].re;
                    ref_im[i] = (double)st->base_in[i].im;
                }
            });
            for (uint32_t i = 0u; i < st->n_gates; i++) {
                ref_apply_gate_d(ref_re, ref_im, nq, &st->gates[i], dq);
            }
            st->has_mpsg = build_mpsg_circuit(st);
        } else if (kind == QVS_GPU_QFT) {
            const uint32_t max_g = nq * (nq + 1u) / 2u + nq;
            st->gates = (bm_qsim_gate *)calloc(max_g, sizeof(bm_qsim_gate));
            if (!st->gates) {
                snprintf(message, message_size, "OOM in qft gates");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->n_gates = build_qft(nq, st->gates);
            st->circ_p = (bm_qsim_circuit_params){nq, st->n_gates, 6u, 0u, 0u};
            ref_re = (double *)malloc((size_t)N * sizeof(double));
            ref_im = (double *)malloc((size_t)N * sizeof(double));
            if (!ref_re || !ref_im) {
                free(ref_re); free(ref_im);
                snprintf(message, message_size, "OOM in qft ref");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            dispatch_apply(QSIMVS_CPU_THREADS, dq, ^(size_t part) {
                const uint64_t s = (N * part) / QSIMVS_CPU_THREADS;
                const uint64_t e = (N * (part + 1u)) / QSIMVS_CPU_THREADS;
                for (uint64_t i = s; i < e; i++) {
                    ref_re[i] = (double)st->base_in[i].re;
                    ref_im[i] = (double)st->base_in[i].im;
                }
            });
            for (uint32_t i = 0u; i < st->n_gates; i++) {
                ref_apply_gate_d(ref_re, ref_im, nq, &st->gates[i], dq);
            }
            st->has_mpsg = build_mpsg_qft(st);
        } else if (kind == QVS_HETERO_PAULI) {
            st->n_terms = n_terms;
            st->terms = (bm_qsim_pauli_term *)calloc(
                n_terms, sizeof(bm_qsim_pauli_term));
            st->base_ws = (float *)malloc((size_t)N * sizeof(float));
            if (!st->terms || !st->base_ws) {
                snprintf(message, message_size, "OOM in pauli buffers");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            build_pauli_ham(nq, n_terms, &seed, st->terms);
            st->pauli_p = (bm_qsim_pauli_params){nq, n_terms, 0u, 0u};
            ref_exp = ref_pauli_d(st->base_in, nq, st->terms, n_terms, dq);
            st->has_mpsg = build_mpsg_pauli(st);
        } else {
            // QVS_GPU_ADJOINT
            const uint32_t max_g = depth * (3u * nq);
            st->n_terms = 16u;
            st->gates = (bm_qsim_gate *)calloc(max_g, sizeof(bm_qsim_gate));
            st->terms = (bm_qsim_pauli_term *)calloc(
                st->n_terms, sizeof(bm_qsim_pauli_term));
            st->base_lam = (bm_qsim_c32 *)malloc((size_t)sv_bytes);
            if (!st->gates || !st->terms || !st->base_lam) {
                snprintf(message, message_size, "OOM in adjoint buffers");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->n_gates =
                build_brickwork(nq, depth, &seed, st->gates, 1, &st->n_params);
            build_pauli_ham(nq, st->n_terms, &seed, st->terms);
            st->ours_grad_buf =
                alloc_shared((size_t)st->n_params * sizeof(float));
            st->base_grad_out =
                (float *)calloc(st->n_params, sizeof(float));
            ref_grad = (double *)calloc(st->n_params, sizeof(double));
            if (!st->ours_grad_buf || !st->base_grad_out || !ref_grad) {
                free(ref_grad);
                snprintf(message, message_size, "OOM in adjoint grads");
                qsimvs_release(st);
                return BM_ERR_MEMORY;
            }
            st->adj_p = (bm_qsim_adjoint_params){
                nq, st->n_gates, st->n_terms, st->n_params, 6u, 0u, 0u};
            ms = ref_adjoint_d(st->base_in, nq, st->gates, st->n_gates,
                               st->terms, st->n_terms, st->n_params, &ref_exp,
                               ref_grad, dq);
            if (ms != BM_OK) {
                free(ref_grad);
                snprintf(message, message_size, "OOM in adjoint reference");
                qsimvs_release(st);
                return ms;
            }
            st->has_mpsg = build_mpsg_adjoint(st);
        }

        if (st->has_mpsg && st->mg_in != nil) {
            memcpy(st->mg_in.contents, st->base_in, (size_t)sv_bytes);
        }

        // Run OURS once on fresh input and verify 100% of outputs.
        ms = run_ours_once(st);
        if (ms != BM_OK) {
            free(ref_re); free(ref_im); free(ref_grad);
            snprintf(message, message_size, "ours execution failed (%d)",
                     (int)ms);
            qsimvs_release(st);
            return ms;
        }
        bm_qsim_c32 *op = (bm_qsim_c32 *)st->ours_psi.contents;
        float *og =
            st->ours_grad_buf ? (float *)st->ours_grad_buf.contents : NULL;
        if (request->corrupt == VS_OURS) {
            if (kind == QVS_HETERO_PAULI) st->ours_exp = NAN;
            else if (kind == QVS_GPU_ADJOINT) og[0] = NAN;
            else op[0].re = NAN;
        }
        verify_outputs(st, op, st->ours_exp, og, ref_re, ref_im, ref_exp,
                       ref_grad, &pair->check_pass[VS_OURS],
                       pair->check[VS_OURS], sizeof pair->check[VS_OURS]);
        if (request->corrupt == VS_OURS) {
            memcpy(st->ours_psi.contents, st->base_in, (size_t)sv_bytes);
        }

        // Enumerate, verify, and trial all base candidates; pick fastest passing.
        qsimvs_cand cands[QSIMVS_MAX_CANDS];
        int ncands = 0;
        if (kind == QVS_GATE2Q) {
            cands[ncands++] = QC_GCD_10C;
            cands[ncands++] = QC_VDSP_10C;
            cands[ncands++] = QC_CPU_1T;
        } else if (kind == QVS_HETERO_PAULI) {
            cands[ncands++] = QC_VDSP_10C;
            cands[ncands++] = QC_GCD_10C;
            cands[ncands++] = QC_CPU_1T;
        } else {
            cands[ncands++] = QC_GCD_10C;
            cands[ncands++] = QC_CPU_1T;
        }
        if (st->has_mpsg) {
            cands[ncands++] = QC_MPSG_L1;
            cands[ncands++] = QC_MPSG_L0;
            cands[ncands++] = QC_MPSG_EX_L1;
            cands[ncands++] = QC_MPSG_EX_L0;
        }

        double best_shown = INFINITY;
        int best_idx = -1;
        int best_pass = 0;
        char best_chk[160] = "no passing baseline";
        size_t tpos = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < ncands; ci++) {
            qsimvs_cand c = cands[ci];
            if (!is_mpsg_cand(c) && st->base_work != NULL) {
                memcpy(st->base_work, st->base_in, (size_t)sv_bytes);
            }
            const uint64_t vt0 = bm_cpu_now_ns();
            bm_status bs = run_base_cand(st, c);
            const uint64_t verify_ns = bm_cpu_now_ns() - vt0;
            int c_pass = 0;
            char c_chk[160] = "failed";
            if (bs == BM_OK) {
                bm_qsim_c32 *bp =
                    is_mpsg_cand(c)
                        ? (st->mg_out ? (bm_qsim_c32 *)st->mg_out.contents
                                      : NULL)
                        : st->base_work;
                float bexp = st->base_exp;
                float *bgrad = st->base_grad_out;
                if (request->corrupt == VS_BASE) {
                    if (kind == QVS_HETERO_PAULI) bexp = NAN;
                    else if (kind == QVS_GPU_ADJOINT) bgrad[0] = NAN;
                    else if (bp) bp[0].re = NAN;
                }
                verify_outputs(st, bp, bexp, bgrad, ref_re, ref_im, ref_exp,
                               ref_grad, &c_pass, c_chk, sizeof c_chk);
            }

            double med_ns = INFINITY;
            if (bs == BM_OK && (c_pass || request->corrupt == VS_BASE)) {
                if (verify_ns >= 500000000ull) {
                    med_ns = (double)verify_ns;
                } else {
                    uint64_t w0 = bm_cpu_now_ns();
                    int w_runs = 0;
                    while (w_runs < 1 ||
                           (bm_cpu_now_ns() - w0 < QSIMVS_TRIAL_WARM_NS &&
                            w_runs < 3)) {
                        if (run_base_cand(st, c) != BM_OK) break;
                        w_runs++;
                    }
                    double samples[QSIMVS_TRIAL_SAMPLES];
                    int ok_s = 1;
                    for (int r = 0; r < QSIMVS_TRIAL_SAMPLES; r++) {
                        uint64_t t0 = bm_cpu_now_ns();
                        if (run_base_cand(st, c) != BM_OK) { ok_s = 0; break; }
                        samples[r] = (double)(bm_cpu_now_ns() - t0);
                    }
                    if (ok_s) {
                        qsort(samples, QSIMVS_TRIAL_SAMPLES, sizeof(double),
                              cmp_double);
                        med_ns = samples[QSIMVS_TRIAL_SAMPLES / 2];
                    }
                }
            }

            const char *cname = cand_name(kind, c);
            if (tpos + 32u < sizeof pair->trials) {
                int nwr = snprintf(pair->trials + tpos,
                                   sizeof pair->trials - tpos, "%s%s=%.4g",
                                   tpos > 0u ? " " : "", cname,
                                   isfinite(med_ns) ? med_ns : INFINITY);
                if (nwr > 0) tpos += (size_t)nwr;
            }
            double sh = isfinite(med_ns) ? shown_4g(med_ns) : INFINITY;
            if ((c_pass && (!best_pass || sh < best_shown)) || best_idx < 0) {
                best_shown = sh;
                best_idx = ci;
                best_pass = c_pass;
                snprintf(best_chk, sizeof best_chk, "%s", c_chk);
            }
        }

        free(ref_re);
        free(ref_im);
        free(ref_grad);

        if (best_idx < 0) {
            snprintf(message, message_size, "no baseline candidate succeeded");
            qsimvs_release(st);
            return BM_ERR_UNSUPPORTED;
        }
        st->base_cand = cands[best_idx];
        // Restore clean normalized statevectors for timed in-place unitary runs.
        if (st->base_work != NULL) {
            memcpy(st->base_work, st->base_in, (size_t)sv_bytes);
        }
        memcpy(st->ours_psi.contents, st->base_in, (size_t)sv_bytes);

        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cand_name(kind, st->base_cand));
        pair->check_pass[VS_BASE] = best_pass;
        snprintf(pair->check[VS_BASE], sizeof pair->check[VS_BASE], "%s",
                 best_chk);

        // Effective gate-sweep bytes & arithmetic FLOPs.
        const double dN = (double)N;
        if (kind == QVS_GATE2Q) {
            pair->bytes = 16.0 * dN;
            pair->flops = 30.0 * dN;
        } else if (kind == QVS_GPU_CIRCUIT || kind == QVS_HETERO_CIRCUIT ||
                   kind == QVS_GPU_QFT) {
            pair->bytes = 16.0 * dN * (double)st->n_gates;
            double fl = 0.0;
            for (uint32_t i = 0u; i < st->n_gates; i++) {
                fl += gate_flops(&st->gates[i], dN);
            }
            pair->flops = fl;
        } else if (kind == QVS_HETERO_PAULI) {
            pair->bytes = 8.0 * dN;
            pair->flops = 6.0 * dN * (double)st->n_terms;
        } else {
            double fl = 0.0;
            for (uint32_t i = 0u; i < st->n_gates; i++) {
                fl += gate_flops(&st->gates[i], dN);
            }
            pair->bytes = 16.0 * dN * (double)(3u * st->n_gates);
            pair->flops = 3.0 * fl + 8.0 * dN * (double)st->n_terms +
                          12.0 * dN * (double)st->n_params;
        }
        pair->calls = 1u;
        pair->state = st;
        pair->sample = qsimvs_sample;
        pair->release = qsimvs_release;
        return BM_OK;
    }
}
