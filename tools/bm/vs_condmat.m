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

#include <baremetal/condmat.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define CVS_CPU_THREADS 10u
#define CVS_TRIAL_SAMPLES 3
#define CVS_TRIAL_WARM_NS 15000000ull
#define CVS_SPIN_TIMEOUT_NS 60000000000ull
#define CVS_MAX_CANDS 8
#define CVS_MAX_RAM_BYTES (6ull << 30)
#define CVS_PI 3.14159265358979323846264338327950288
#define CVS_TWO_PI 6.28318530717958647692528676655900577
#define CVS_PHILOX_M0 0xD2511F53u
#define CVS_PHILOX_M1 0xCD9E8D57u
#define CVS_PHILOX_W0 0x9E3779B9u
#define CVS_PHILOX_W1 0xBB67AE85u
#define CVS_PHILOX_TAG 0x434D4154u

typedef enum cvs_kind {
    CVS_BANDS = 0,
    CVS_CHERN = 1,
    CVS_KPM = 2,
    CVS_NEGF = 3,
    CVS_PHONON = 4,
    CVS_BDG = 5,
} cvs_kind;

typedef enum cvs_cand {
    CC_LAPACK_10C = 0,
    CC_VDSP_10C = 1,
    CC_GCD_10C = 2,
    CC_MPSG_EXL1 = 3,
    CC_MPSG_EXL0 = 4,
    CC_MPSG_L1 = 5,
    CC_MPSG_L0 = 6,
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

static const char *cvs_cand_name(cvs_cand c)
{
    switch (c) {
    case CC_LAPACK_10C: return "lapack.10c";
    case CC_VDSP_10C: return "vdsp.10c";
    case CC_GCD_10C: return "gcd.10c";
    case CC_MPSG_EXL1: return "mpsg.exl1";
    case CC_MPSG_EXL0: return "mpsg.exl0";
    case CC_MPSG_L1: return "mpsg.l1.ev";
    case CC_MPSG_L0: return "mpsg.l0.ev";
    }
    return "unknown";
}

static inline uint64_t cvs_sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double cvs_u01(uint64_t *st)
{
    return ((double)(cvs_sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static int cvs_cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double cvs_shown_4g(double ns)
{
    char buf[64];
    snprintf(buf, sizeof buf, "%.4g", ns);
    return strtod(buf, NULL);
}

static id<MTLBuffer> cvs_alloc_shared(size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [g_cvs_dev newBufferWithLength:sz
                                  options:MTLResourceStorageModeShared];
}

static inline bm_condmat_buf cvs_buf(id<MTLBuffer> b)
{
    return (bm_condmat_buf){(__bridge void *)b, 0u};
}

static inline bm_condmat_buf cvs_null(void)
{
    return (bm_condmat_buf){NULL, 0u};
}

static int cvs_all_finite(const float *a, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double cvs_max_abs(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double cvs_rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-30);
}

static bm_status cvs_wait_mps_cb(MPSCommandBuffer *mcb)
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

static inline void cvs_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (uint32_t step = 0u; step < 10u; step++) {
        uint64_t p0 = (uint64_t)CVS_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)CVS_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += CVS_PHILOX_W0;
        k1 += CVS_PHILOX_W1;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

// ---------------------------------------------------------------------------
// Standalone FP64 Linear Algebra Helpers (ZERO libbaremetal calls!)
// ---------------------------------------------------------------------------

static inline double cvs_hypot(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    double mx = aa > ab ? aa : ab;
    if (mx == 0.0) return 0.0;
    double ra = a / mx, rb = b / mx;
    return mx * sqrt(ra * ra + rb * rb);
}

static inline void cvs_cdiv(double nr, double ni, double dr, double di,
                            double *qr, double *qi)
{
    double mx = fabs(dr) > fabs(di) ? fabs(dr) : fabs(di);
    if (!(mx > 0.0)) { *qr = 0.0; *qi = 0.0; return; }
    double sr = dr / mx, si = di / mx;
    double tr = nr / mx, ti = ni / mx;
    double den = sr * sr + si * si;
    *qr = (tr * sr + ti * si) / den;
    *qi = (ti * sr - tr * si) / den;
}

// Standalone FP64 Hermitian M x M Householder tridiagonalization + QL (M <= 32)
static void cvs_herm_eig_d(uint32_t m, double *ar, double *ai, double *d,
                           double *qr, double *qi, int want_q)
{
    if (m == 1u) {
        d[0] = ar[0];
        if (want_q) { qr[0] = 1.0; qi[0] = 0.0; }
        return;
    }
    double e[32], beta[32], sdr[32], sdi[32];
    double vr[32], vi[32], wr[32], wi[32];
    memset(e, 0, sizeof e);
    memset(beta, 0, sizeof beta);
    memset(sdr, 0, sizeof sdr);
    memset(sdi, 0, sizeof sdi);

    for (uint32_t k = 0u; k + 2u < m; k++) {
        double mx = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            double r0 = fabs(ar[i * m + k]), i0 = fabs(ai[i * m + k]);
            if (r0 > mx) mx = r0;
            if (i0 > mx) mx = i0;
        }
        if (mx == 0.0) { beta[k] = 0.0; continue; }
        double n2 = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            vr[i] = ar[i * m + k] / mx;
            vi[i] = ai[i * m + k] / mx;
            n2 += vr[i] * vr[i] + vi[i] * vi[i];
        }
        double s = sqrt(n2);
        double a0 = cvs_hypot(vr[k + 1u], vi[k + 1u]);
        double phr = 1.0, phi = 0.0;
        if (a0 > 0.0) { phr = vr[k + 1u] / a0; phi = vi[k + 1u] / a0; }
        double ap = a0 + s;
        vr[k + 1u] = ap * phr;
        vi[k + 1u] = ap * phi;
        double bt = 1.0 / (s * ap);
        beta[k] = bt;
        sdr[k + 1u] = -mx * s * phr;
        sdi[k + 1u] = -mx * s * phi;
        for (uint32_t i = k + 1u; i < m; i++) {
            ar[i * m + k] = vr[i];
            ai[i * m + k] = vi[i];
        }
        double dot_v = 0.0;
        for (uint32_t i = k + 1u; i < m; i++) {
            double pr = 0.0, pi = 0.0;
            for (uint32_t j = k + 1u; j < m; j++) {
                double hr = ar[i * m + j], hi = ai[i * m + j];
                pr += hr * vr[j] - hi * vi[j];
                pi += hr * vi[j] + hi * vr[j];
            }
            wr[i] = bt * pr;
            wi[i] = bt * pi;
            dot_v += vr[i] * wr[i] + vi[i] * wi[i];
        }
        double al = 0.5 * bt * dot_v;
        for (uint32_t i = k + 1u; i < m; i++) {
            wr[i] -= al * vr[i];
            wi[i] -= al * vi[i];
        }
        for (uint32_t i = k + 1u; i < m; i++) {
            for (uint32_t j = k + 1u; j < m; j++) {
                double ur = vr[i] * wr[j] + vi[i] * wi[j] +
                            wr[i] * vr[j] + wi[i] * vi[j];
                double ui = vi[i] * wr[j] - vr[i] * wi[j] +
                            wi[i] * vr[j] - wr[i] * vi[j];
                ar[i * m + j] -= ur;
                ai[i * m + j] -= ui;
            }
        }
    }
    sdr[m - 1u] = ar[(m - 1u) * m + (m - 2u)];
    sdi[m - 1u] = ai[(m - 1u) * m + (m - 2u)];
    for (uint32_t i = 0u; i < m; i++) d[i] = ar[i * m + i];

    double ph_r[32], ph_i[32];
    ph_r[0] = 1.0; ph_i[0] = 0.0;
    for (uint32_t i = 1u; i < m; i++) {
        double mag = cvs_hypot(sdr[i], sdi[i]);
        e[i - 1u] = mag;
        if (mag > 0.0) {
            double er = sdr[i] / mag, ei = sdi[i] / mag;
            ph_r[i] = ph_r[i - 1u] * er - ph_i[i - 1u] * ei;
            ph_i[i] = ph_r[i - 1u] * ei + ph_i[i - 1u] * er;
        } else {
            ph_r[i] = ph_r[i - 1u];
            ph_i[i] = ph_i[i - 1u];
        }
    }
    e[m - 1u] = 0.0;

    if (want_q) {
        memset(qr, 0, (size_t)m * m * sizeof(double));
        memset(qi, 0, (size_t)m * m * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            qr[i * m + i] = ph_r[i];
            qi[i * m + i] = ph_i[i];
        }
        for (int kk = (int)m - 3; kk >= 0; kk--) {
            uint32_t k = (uint32_t)kk;
            double bt = beta[k];
            if (bt == 0.0) continue;
            for (uint32_t col = k + 1u; col < m; col++) {
                double cr = 0.0, ci = 0.0;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double vri = ar[i * m + k], vii = ai[i * m + k];
                    double qrc = qr[i * m + col], qic = qi[i * m + col];
                    cr += vri * qrc + vii * qic;
                    ci += vri * qic - vii * qrc;
                }
                cr *= bt; ci *= bt;
                for (uint32_t i = k + 1u; i < m; i++) {
                    double vri = ar[i * m + k], vii = ai[i * m + k];
                    qr[i * m + col] -= vri * cr - vii * ci;
                    qi[i * m + col] -= vri * ci + vii * cr;
                }
            }
        }
    }

    // Implicit QL with Wilkinson shift
    for (uint32_t l = 0u; l < m; l++) {
        for (uint32_t iter = 0u; iter < 64u; iter++) {
            uint32_t km = l;
            for (; km + 1u < m; km++) {
                double dd = fabs(d[km]) + fabs(d[km + 1u]);
                if (fabs(e[km]) <= 1e-14 * dd) break;
            }
            if (km == l) break;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = cvs_hypot(g, 1.0);
            g = d[km] - d[l] + e[l] / (g + (g < 0.0 ? -r : r));
            double s = 1.0, c = 1.0, p = 0.0;
            uint32_t i = km;
            int broken = 0;
            while (i > l) {
                i--;
                double f = s * e[i], b = c * e[i];
                r = cvs_hypot(f, g);
                e[i + 1u] = r;
                if (r == 0.0) { d[i + 1u] -= p; e[km] = 0.0; broken = 1; break; }
                s = f / r; c = g / r;
                g = d[i + 1u] - p;
                double rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1u] = g + p;
                g = c * rr - b;
                if (want_q) {
                    for (uint32_t row = 0u; row < m; row++) {
                        double gr0 = qr[row * m + i], gi0 = qi[row * m + i];
                        double fr0 = qr[row * m + i + 1u], fi0 = qi[row * m + i + 1u];
                        qr[row * m + i + 1u] = s * gr0 + c * fr0;
                        qi[row * m + i + 1u] = s * gi0 + c * fi0;
                        qr[row * m + i] = c * gr0 - s * fr0;
                        qi[row * m + i] = c * gi0 - s * fi0;
                    }
                }
            }
            if (!broken) { d[l] -= p; e[l] = g; e[km] = 0.0; }
        }
    }
    for (uint32_t i = 0u; i + 1u < m; i++) {
        uint32_t best = i;
        double bv = d[i];
        for (uint32_t j = i + 1u; j < m; j++) {
            if (d[j] < bv) { bv = d[j]; best = j; }
        }
        if (best != i) {
            d[best] = d[i]; d[i] = bv;
            if (want_q) {
                for (uint32_t row = 0u; row < m; row++) {
                    double tr = qr[row * m + i], ti = qi[row * m + i];
                    qr[row * m + i] = qr[row * m + best];
                    qi[row * m + i] = qi[row * m + best];
                    qr[row * m + best] = tr;
                    qi[row * m + best] = ti;
                }
            }
        }
    }
}

// Standalone FP64 real symmetric Householder tred2 + tql2 (M <= 64)
static void cvs_sym_eig_d(uint32_t m, double *a, double *d)
{
    double e[64];
    memset(e, 0, sizeof e);
    for (uint32_t ii = m - 1u; ii >= 1u; ii--) {
        uint32_t l = ii - 1u;
        double h = 0.0, scale = 0.0;
        if (l > 0u) {
            for (uint32_t k = 0u; k <= l; k++) scale += fabs(a[ii * m + k]);
            if (scale == 0.0) {
                e[ii] = a[ii * m + l];
            } else {
                for (uint32_t k = 0u; k <= l; k++) {
                    a[ii * m + k] /= scale;
                    h += a[ii * m + k] * a[ii * m + k];
                }
                double f = a[ii * m + l];
                double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[ii] = scale * g;
                h -= f * g;
                a[ii * m + l] = f - g;
                double ff = 0.0;
                for (uint32_t j = 0u; j <= l; j++) {
                    a[j * m + ii] = a[ii * m + j] / h;
                    double gg = 0.0;
                    for (uint32_t k = 0u; k <= j; k++) gg += a[j * m + k] * a[ii * m + k];
                    for (uint32_t k = j + 1u; k <= l; k++) gg += a[k * m + j] * a[ii * m + k];
                    e[j] = gg / h;
                    ff += e[j] * a[ii * m + j];
                }
                double hh = ff / (h + h);
                for (uint32_t j = 0u; j <= l; j++) {
                    double fj = a[ii * m + j];
                    double gj = e[j] - hh * fj;
                    e[j] = gj;
                    for (uint32_t k = 0u; k <= j; k++) {
                        a[j * m + k] -= fj * e[k] + gj * a[ii * m + k];
                    }
                }
            }
        } else {
            e[ii] = a[ii * m + l];
        }
        d[ii] = h;
    }
    d[0] = 0.0; e[0] = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        if (d[i] != 0.0) {
            for (uint32_t j = 0u; j < i; j++) {
                double g = 0.0;
                for (uint32_t k = 0u; k < i; k++) g += a[i * m + k] * a[k * m + j];
                for (uint32_t k = 0u; k < i; k++) a[k * m + j] -= g * a[k * m + i];
            }
        }
        d[i] = a[i * m + i];
        a[i * m + i] = 1.0;
        for (uint32_t j = 0u; j < i; j++) { a[j * m + i] = 0.0; a[i * m + j] = 0.0; }
    }
    for (uint32_t i = 1u; i < m; i++) e[i - 1u] = e[i];
    e[m - 1u] = 0.0;
    for (uint32_t l = 0u; l < m; l++) {
        for (uint32_t iter = 0u; iter < 64u; iter++) {
            uint32_t km = l;
            for (; km + 1u < m; km++) {
                double dd = fabs(d[km]) + fabs(d[km + 1u]);
                if (fabs(e[km]) <= 1e-14 * dd) break;
            }
            if (km == l) break;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = cvs_hypot(g, 1.0);
            g = d[km] - d[l] + e[l] / (g + (g < 0.0 ? -r : r));
            double s = 1.0, c = 1.0, p = 0.0;
            uint32_t i = km;
            int broken = 0;
            while (i > l) {
                i--;
                double f = s * e[i], b = c * e[i];
                r = cvs_hypot(f, g);
                e[i + 1u] = r;
                if (r == 0.0) { d[i + 1u] -= p; e[km] = 0.0; broken = 1; break; }
                s = f / r; c = g / r;
                g = d[i + 1u] - p;
                double rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1u] = g + p;
                g = c * rr - b;
                for (uint32_t row = 0u; row < m; row++) {
                    double g0 = a[row * m + i], f0 = a[row * m + i + 1u];
                    a[row * m + i + 1u] = s * g0 + c * f0;
                    a[row * m + i] = c * g0 - s * f0;
                }
            }
            if (!broken) { d[l] -= p; e[l] = g; e[km] = 0.0; }
        }
    }
    for (uint32_t i = 0u; i + 1u < m; i++) {
        uint32_t best = i;
        double bv = d[i];
        for (uint32_t j = i + 1u; j < m; j++) {
            if (d[j] < bv) { bv = d[j]; best = j; }
        }
        if (best != i) {
            d[best] = d[i]; d[i] = bv;
            for (uint32_t row = 0u; row < m; row++) {
                double t = a[row * m + i];
                a[row * m + i] = a[row * m + best];
                a[row * m + best] = t;
            }
        }
    }
}

// Standalone FP64 complex W x W LU inversion (W <= 16)
static int cvs_cmat_inv_d(uint32_t w, const double *ar, const double *ai,
                          double *ir, double *ii)
{
    double ur[256], ui[256];
    uint32_t piv[16];
    memcpy(ur, ar, (size_t)w * w * sizeof(double));
    memcpy(ui, ai, (size_t)w * w * sizeof(double));
    for (uint32_t i = 0u; i < w; i++) piv[i] = i;
    for (uint32_t k = 0u; k < w; k++) {
        uint32_t best = k;
        double bm = cvs_hypot(ur[k * w + k], ui[k * w + k]);
        for (uint32_t i = k + 1u; i < w; i++) {
            double v = cvs_hypot(ur[i * w + k], ui[i * w + k]);
            if (v > bm) { bm = v; best = i; }
        }
        if (!isfinite(bm) || !(bm > 0.0)) return 0;
        if (best != k) {
            uint32_t tp = piv[k]; piv[k] = piv[best]; piv[best] = tp;
            for (uint32_t j = 0u; j < w; j++) {
                double tr = ur[k * w + j], ti = ui[k * w + j];
                ur[k * w + j] = ur[best * w + j]; ui[k * w + j] = ui[best * w + j];
                ur[best * w + j] = tr; ui[best * w + j] = ti;
            }
        }
        double dr = ur[k * w + k], di = ui[k * w + k];
        for (uint32_t i = k + 1u; i < w; i++) {
            double lr, li;
            cvs_cdiv(ur[i * w + k], ui[i * w + k], dr, di, &lr, &li);
            ur[i * w + k] = lr; ui[i * w + k] = li;
            for (uint32_t j = k + 1u; j < w; j++) {
                ur[i * w + j] -= lr * ur[k * w + j] - li * ui[k * w + j];
                ui[i * w + j] -= lr * ui[k * w + j] + li * ur[k * w + j];
            }
        }
    }
    double yr[16], yi[16];
    for (uint32_t col = 0u; col < w; col++) {
        for (uint32_t i = 0u; i < w; i++) {
            double sr = (piv[i] == col) ? 1.0 : 0.0, si = 0.0;
            for (uint32_t j = 0u; j < i; j++) {
                sr -= ur[i * w + j] * yr[j] - ui[i * w + j] * yi[j];
                si -= ur[i * w + j] * yi[j] + ui[i * w + j] * yr[j];
            }
            yr[i] = sr; yi[i] = si;
        }
        for (int idx = (int)w - 1; idx >= 0; idx--) {
            uint32_t i = (uint32_t)idx;
            double sr = yr[i], si = yi[i];
            for (uint32_t j = i + 1u; j < w; j++) {
                sr -= ur[i * w + j] * ir[j * w + col] - ui[i * w + j] * ii[j * w + col];
                si -= ur[i * w + j] * ii[j * w + col] + ui[i * w + j] * ir[j * w + col];
            }
            cvs_cdiv(sr, si, ur[i * w + i], ui[i * w + i],
                     &ir[i * w + col], &ii[i * w + col]);
        }
    }
    return 1;
}

static void cvs_cmat_mul_d(uint32_t w, const double *ar, const double *ai,
                           const double *br, const double *bi,
                           double *cr, double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0u; k < w; k++) {
                sr += ar[i * w + k] * br[k * w + j] - ai[i * w + k] * bi[k * w + j];
                si += ar[i * w + k] * bi[k * w + j] + ai[i * w + k] * br[k * w + j];
            }
            cr[i * w + j] = sr; ci[i * w + j] = si;
        }
    }
}

static void cvs_cmat_mul_dag_b_d(uint32_t w, const double *ar, const double *ai,
                                 const double *br, const double *bi,
                                 double *cr, double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0u; k < w; k++) {
                sr += ar[i * w + k] * br[j * w + k] + ai[i * w + k] * bi[j * w + k];
                si += ai[i * w + k] * br[j * w + k] - ar[i * w + k] * bi[j * w + k];
            }
            cr[i * w + j] = sr; ci[i * w + j] = si;
        }
    }
}

static void cvs_cmat_mul_dag_a_d(uint32_t w, const double *ar, const double *ai,
                                 const double *br, const double *bi,
                                 double *cr, double *ci)
{
    for (uint32_t i = 0u; i < w; i++) {
        for (uint32_t j = 0u; j < w; j++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t k = 0u; k < w; k++) {
                sr += ar[k * w + i] * br[k * w + j] + ai[k * w + i] * bi[k * w + j];
                si += ar[k * w + i] * bi[k * w + j] - ai[k * w + i] * br[k * w + j];
            }
            cr[i * w + j] = sr; ci[i * w + j] = si;
        }
    }
}

static int cvs_solve_small_real_d(uint32_t n, double a[6][6], double b[6],
                                  double x[6])
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t best = k;
        double bm = fabs(a[k][k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            if (fabs(a[i][k]) > bm) { bm = fabs(a[i][k]); best = i; }
        }
        if (!(bm > 1e-24)) return 0;
        if (best != k) {
            for (uint32_t j = k; j < n; j++) {
                double t = a[k][j]; a[k][j] = a[best][j]; a[best][j] = t;
            }
            double tb = b[k]; b[k] = b[best]; b[best] = tb;
        }
        double piv = a[k][k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double fac = a[i][k] / piv;
            for (uint32_t j = k + 1u; j < n; j++) a[i][j] -= fac * a[k][j];
            b[i] -= fac * b[k];
        }
    }
    for (int ii = (int)n - 1; ii >= 0; ii--) {
        uint32_t i = (uint32_t)ii;
        double s = b[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= a[i][j] * x[j];
        x[i] = s / a[i][i];
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

static void cvs_kpm_damping(uint32_t m, double *g)
{
    double mp1 = (double)(m + 1u);
    double ang0 = CVS_PI / mp1;
    double cot0 = cos(ang0) / sin(ang0);
    for (uint32_t n = 0u; n < m; n++) {
        double ang = (CVS_PI * (double)n) / mp1;
        g[n] = ((mp1 - (double)n) * cos(ang) + sin(ang) * cot0) / mp1;
    }
}

static void cvs_kpm_reconstruct(uint32_t m, uint32_t ne, float e_scale,
                                float e_center, const double *g,
                                const double *mu, const float *en, float *dos)
{
    double a = (double)e_scale, b = (double)e_center;
    for (uint32_t k = 0u; k < ne; k++) {
        double x = ((double)en[k] - b) / a;
        double b1 = 0.0, b2 = 0.0;
        for (uint32_t n = m - 1u; n >= 1u; n--) {
            double bn = 2.0 * x * b1 - b2 + 2.0 * g[n] * mu[n];
            b2 = b1; b1 = bn;
        }
        double val = x * b1 - b2 + g[0] * mu[0];
        dos[k] = (float)(val / (CVS_PI * a * sqrt(fmax(1e-30, 1.0 - x * x))));
    }
}

static void cvs_phonon_bose(double w, double hbar, double kb, double temp,
                            double *fm, double *sm, double *cvm, double *um)
{
    if (!(w > 0.0)) { *fm = 0.0; *sm = 0.0; *cvm = 0.0; *um = 0.0; return; }
    double hw = hbar * w, kbt = kb * temp, x = hw / kbt;
    if (x >= 40.0) {
        double ex = exp(-x);
        *fm = 0.5 * hw - kbt * ex;
        *sm = kb * (x * ex + ex);
        *cvm = kb * (x * x * ex);
        *um = hw * (0.5 + ex);
    } else if (x < 1e-4) {
        double x2 = x * x;
        double em = -expm1(-x);
        double log_em = log(em);
        double x_ep = 1.0 - 0.5 * x + x2 / 12.0 - (x2 * x2) / 720.0;
        *fm = 0.5 * hw + kbt * log_em;
        *sm = kb * (x_ep - log_em);
        *cvm = kb * (1.0 - x2 / 12.0 + (x2 * x2) / 240.0);
        *um = 0.5 * hw + kbt * x_ep;
    } else {
        double ex = exp(-x), om = -expm1(-x), log_om = log(om), nb = ex / om;
        *fm = 0.5 * hw + kbt * log_om;
        *sm = kb * (x * nb - log_om);
        double sh = sinh(0.5 * x), r = (0.5 * x) / sh;
        *cvm = kb * r * r;
        *um = hw * (0.5 + nb);
    }
}

// ---------------------------------------------------------------------------
// MPSGraph Bundle Helpers for KPM (exL1 / exL0 / L1 / L0 + .ev)
// ---------------------------------------------------------------------------

typedef struct cvs_mps_bundle {
    MPSGraph *g;
    NSArray<MPSGraphTensor *> *feed_order;
    NSArray<MPSGraphTensor *> *target_order;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
} cvs_mps_bundle;

typedef struct cvs_mps_args {
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    NSArray<MPSGraphTensorData *> *ex_l1_in;
    NSArray<MPSGraphTensorData *> *ex_l1_out;
    NSArray<MPSGraphTensorData *> *ex_l0_in;
    NSArray<MPSGraphTensorData *> *ex_l0_out;
} cvs_mps_args;

static void cvs_mps_bundle_clear(cvs_mps_bundle *b)
{
    b->g = nil; b->feed_order = nil; b->target_order = nil;
    b->ed_l1 = nil; b->ed_l0 = nil; b->ex_l1 = nil; b->ex_l0 = nil;
}

static void cvs_mps_args_clear(cvs_mps_args *a)
{
    a->feeds = nil; a->results = nil;
    a->ex_l1_in = nil; a->ex_l1_out = nil;
    a->ex_l0_in = nil; a->ex_l0_out = nil;
}

static int cvs_bundle_compile(cvs_mps_bundle *b, MPSGraph *g,
                              NSArray<MPSGraphTensor *> *feeds,
                              NSArray<MPSGraphShapedType *> *feed_types,
                              NSArray<MPSGraphTensor *> *targets)
{
    cvs_mps_bundle_clear(b);
    b->g = g; b->feed_order = feeds; b->target_order = targets;
    MPSGraphCompilationDescriptor *cd1 = [[MPSGraphCompilationDescriptor alloc] init];
    cd1.optimizationLevel = MPSGraphOptimizationLevel1;
    MPSGraphCompilationDescriptor *cd0 = [[MPSGraphCompilationDescriptor alloc] init];
    cd0.optimizationLevel = MPSGraphOptimizationLevel0;
    b->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l1.compilationDescriptor = cd1;
    b->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
    b->ed_l0.compilationDescriptor = cd0;
    NSMutableDictionary<MPSGraphTensor *, MPSGraphShapedType *> *fdict =
        [NSMutableDictionary dictionaryWithCapacity:feeds.count];
    for (NSUInteger i = 0u; i < feeds.count; i++) fdict[feeds[i]] = feed_types[i];
    MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_cvs_dev];
    @try {
        b->ex_l1 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd1];
        b->ex_l0 = [g compileWithDevice:mdev feeds:fdict targetTensors:targets
                       targetOperations:nil compilationDescriptor:cd0];
    } @catch (NSException *ex) {
        (void)ex;
        cvs_mps_bundle_clear(b);
        return 0;
    }
    return (b->ex_l1 != nil && b->ex_l0 != nil);
}

static void cvs_args_bind(cvs_mps_args *a, const cvs_mps_bundle *b,
                          NSArray<MPSGraphTensorData *> *in_data,
                          NSArray<MPSGraphTensorData *> *out_data)
{
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *fd =
        [NSMutableDictionary dictionaryWithCapacity:b->feed_order.count];
    for (NSUInteger i = 0u; i < b->feed_order.count; i++) fd[b->feed_order[i]] = in_data[i];
    NSMutableDictionary<MPSGraphTensor *, MPSGraphTensorData *> *rd =
        [NSMutableDictionary dictionaryWithCapacity:b->target_order.count];
    for (NSUInteger i = 0u; i < b->target_order.count; i++) rd[b->target_order[i]] = out_data[i];
    a->feeds = fd; a->results = rd;
    NSMutableArray<MPSGraphTensorData *> *l1i = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.feedTensors) [l1i addObject:fd[t]];
    NSMutableArray<MPSGraphTensorData *> *l1o = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l1.targetTensors) [l1o addObject:rd[t]];
    NSMutableArray<MPSGraphTensorData *> *l0i = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l0.feedTensors) [l0i addObject:fd[t]];
    NSMutableArray<MPSGraphTensorData *> *l0o = [NSMutableArray array];
    for (MPSGraphTensor *t in b->ex_l0.targetTensors) [l0o addObject:rd[t]];
    a->ex_l1_in = l1i; a->ex_l1_out = l1o;
    a->ex_l0_in = l0i; a->ex_l0_out = l0o;
}

static void cvs_bundle_encode(MPSCommandBuffer *mcb, const cvs_mps_bundle *b,
                              const cvs_mps_args *a, cvs_cand cand)
{
    if (cand == CC_MPSG_EXL1) {
        [b->ex_l1 encodeToCommandBuffer:mcb inputsArray:a->ex_l1_in
                           resultsArray:a->ex_l1_out executionDescriptor:nil];
    } else if (cand == CC_MPSG_EXL0) {
        [b->ex_l0 encodeToCommandBuffer:mcb inputsArray:a->ex_l0_in
                           resultsArray:a->ex_l0_out executionDescriptor:nil];
    } else if (cand == CC_MPSG_L1) {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l1];
    } else {
        [b->g encodeToCommandBuffer:mcb feeds:a->feeds targetOperations:nil
                  resultsDictionary:a->results executionDescriptor:b->ed_l0];
    }
}

// ---------------------------------------------------------------------------
// Benchmark State
// ---------------------------------------------------------------------------

typedef struct cvs_state {
    cvs_kind kind;
    bm_gpu_condmat *ctx;
    cvs_cand best_cand;

    bm_condmat_bands_params bands_p;
    bm_condmat_chern_params chern_p;
    bm_condmat_kpm_params kpm_p;
    bm_condmat_negf_params negf_p;
    bm_condmat_phonon_params phonon_p;
    bm_condmat_bdg_params bdg_p;

    // Shared input buffers
    id<MTLBuffer> in0, in1, in2, in3, in4, in5, in6, in7;
    // Ours outputs
    id<MTLBuffer> o0, o1, o2;
    // Base outputs
    id<MTLBuffer> b0, b1, b2;

    // CPU reference outputs
    float *ref0, *ref1, *ref2;
    size_t ref0_n, ref1_n, ref2_n;

    // Pre-allocated per-thread LAPACK / GCD / vDSP scratch
    void *ws_base;
    size_t ws_stride;
    __LAPACK_int lap_lwork, lap_lrwork, lap_liwork;

    // KPM-specific host buffers & MPSGraph bundles
    uint32_t kpm_stride;
    float *kpm_diag_scaled;
    float *kpm_t0_host;
    float *kpm_work_a;
    float *kpm_work_b;
    double *kpm_g_damp;

    int has_mps;
    id<MTLBuffer> mps_diag, mps_t0, mps_ta, mps_tb, mps_dots;
    cvs_mps_bundle mps_init, mps_b8, mps_b1;
    cvs_mps_args mps_init_a;
    cvs_mps_args mps_b8_a[2]; // parity 0: (ta,tb)->(ta,tb), parity 1: (tb,ta)->(tb,ta)
    cvs_mps_args mps_b1_a[2];
    id<MTLBuffer> mps_d_init, mps_d_chunks[64];
    uint32_t mps_n_chunks;
    uint8_t mps_chunk_kind[64]; // 8 = 8-step, 1 = 1-step
    cvs_mps_args mps_chunk_args[64];
} cvs_state;

static void cvs_release(void *raw)
{
    cvs_state *s = (cvs_state *)raw;
    if (s == NULL) return;
    if (s->ctx != NULL) bm_gpu_condmat_free(s->ctx);
    s->in0 = nil; s->in1 = nil; s->in2 = nil; s->in3 = nil;
    s->in4 = nil; s->in5 = nil; s->in6 = nil; s->in7 = nil;
    s->o0 = nil; s->o1 = nil; s->o2 = nil;
    s->b0 = nil; s->b1 = nil; s->b2 = nil;
    free(s->ref0); free(s->ref1); free(s->ref2);
    free(s->ws_base);
    free(s->kpm_diag_scaled); free(s->kpm_t0_host);
    free(s->kpm_work_a); free(s->kpm_work_b); free(s->kpm_g_damp);
    s->mps_diag = nil; s->mps_t0 = nil; s->mps_ta = nil;
    s->mps_tb = nil; s->mps_dots = nil; s->mps_d_init = nil;
    for (uint32_t i = 0u; i < 64u; i++) {
        s->mps_d_chunks[i] = nil;
        cvs_mps_args_clear(&s->mps_chunk_args[i]);
    }
    cvs_mps_bundle_clear(&s->mps_init);
    cvs_mps_bundle_clear(&s->mps_b8);
    cvs_mps_bundle_clear(&s->mps_b1);
    cvs_mps_args_clear(&s->mps_init_a);
    cvs_mps_args_clear(&s->mps_b8_a[0]);
    cvs_mps_args_clear(&s->mps_b8_a[1]);
    cvs_mps_args_clear(&s->mps_b1_a[0]);
    cvs_mps_args_clear(&s->mps_b1_a[1]);
    free(s);
}

// ---------------------------------------------------------------------------
// Pillar 1: Bands (Accelerate $NEWLAPACK cheevd_ + 10C GCD & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static void cvs_bands_lapack_10c(const cvs_state *s, float *ev_out, float *vl_out)
{
    const uint32_t nk = s->bands_p.n_kpts;
    const uint32_t m = s->bands_p.n_orb;
    const uint32_t nr = s->bands_p.n_rvecs;
    const size_t mm = (size_t)m * m;
    const float *kpts = (const float *)s->in0.contents;
    const float *rvecs = (const float *)s->in1.contents;
    const float *hr = (const float *)s->in2.contents;
    const uint32_t nthr = CVS_CPU_THREADS;
    const __LAPACK_int n_i = (__LAPACK_int)m;
    const __LAPACK_int lw = s->lap_lwork, lrw = s->lap_lrwork, liw = s->lap_liwork;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)nk * tid) / nthr);
        uint32_t k1 = (uint32_t)(((uint64_t)nk * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        __LAPACK_float_complex *a = (__LAPACK_float_complex *)ws;
        __LAPACK_float_complex *dhx = a + mm;
        __LAPACK_float_complex *dhy = dhx + mm;
        __LAPACK_float_complex *dhz = dhy + mm;
        __LAPACK_float_complex *work = dhz + mm;
        float *rwork = (float *)(work + lw);
        __LAPACK_int *iwork = (__LAPACK_int *)(rwork + lrw);
        float w[32];

        for (uint32_t k = k0; k < k1; k++) {
            float kx = kpts[3u * k + 0u], ky = kpts[3u * k + 1u], kz = kpts[3u * k + 2u];
            memset(a, 0, mm * sizeof(__LAPACK_float_complex));
            memset(dhx, 0, mm * sizeof(__LAPACK_float_complex));
            memset(dhy, 0, mm * sizeof(__LAPACK_float_complex));
            memset(dhz, 0, mm * sizeof(__LAPACK_float_complex));
            for (uint32_t r = 0u; r < nr; r++) {
                float rx = rvecs[3u * r + 0u], ry = rvecs[3u * r + 1u], rz = rvecs[3u * r + 2u];
                float ang = kx * rx + ky * ry + kz * rz;
                float ct = cosf(ang), sn = sinf(ang);
                const float *hrr = hr + (size_t)r * mm * 2u;
                // Assemble directly in column-major for cheevd_ (a[c*m + row] = H(row, c))
                for (uint32_t row = 0u; row < m; row++) {
                    for (uint32_t col = 0u; col < m; col++) {
                        size_t rm = (size_t)row * m + col;
                        size_t cm = (size_t)col * m + row;
                        float re = hrr[2u * rm + 0u], im = hrr[2u * rm + 1u];
                        float pr = ct * re - sn * im;
                        float pi = ct * im + sn * re;
                        a[cm] += pr + pi * I;
                        float dr = -pi, di = pr; // i * e^{i k.R} H(R)
                        dhx[cm] += (rx * dr) + (rx * di) * I;
                        dhy[cm] += (ry * dr) + (ry * di) * I;
                        dhz[cm] += (rz * dr) + (rz * di) * I;
                    }
                }
            }
            for (uint32_t r0 = 0u; r0 < m; r0++) {
                a[r0 * m + r0] = crealf(a[r0 * m + r0]);
                for (uint32_t c0 = r0 + 1u; c0 < m; c0++) {
                    __LAPACK_float_complex u = a[c0 * m + r0], l = a[r0 * m + c0];
                    __LAPACK_float_complex sym = 0.5f * (u + conjf(l));
                    a[c0 * m + r0] = sym;
                    a[r0 * m + c0] = conjf(sym);
                }
            }
            __LAPACK_int info = 0;
            char jobz = 'V', uplo = 'U';
            cheevd_(&jobz, &uplo, &n_i, a, &n_i, w, work, &lw, rwork, &lrw,
                    iwork, &liw, &info);
            float *eo = ev_out + (size_t)k * m;
            float *vo = vl_out + (size_t)k * m * 3u;
            for (uint32_t n = 0u; n < m; n++) {
                eo[n] = w[n];
                const __LAPACK_float_complex *u = a + (size_t)n * m;
                float vx = 0.0f, vy = 0.0f, vz = 0.0f;
                for (uint32_t c0 = 0u; c0 < m; c0++) {
                    __LAPACK_float_complex uc = u[c0];
                    __LAPACK_float_complex sx = 0, sy = 0, sz = 0;
                    for (uint32_t r0 = 0u; r0 < m; r0++) {
                        __LAPACK_float_complex urc = conjf(u[r0]);
                        sx += urc * dhx[c0 * m + r0];
                        sy += urc * dhy[c0 * m + r0];
                        sz += urc * dhz[c0 * m + r0];
                    }
                    vx += crealf(sx * uc);
                    vy += crealf(sy * uc);
                    vz += crealf(sz * uc);
                }
                vo[3u * n + 0u] = vx;
                vo[3u * n + 1u] = vy;
                vo[3u * n + 2u] = vz;
            }
        }
    });
}

static void cvs_bands_gcd_10c(const cvs_state *s, float *ev_out, float *vl_out)
{
    const uint32_t nk = s->bands_p.n_kpts;
    const uint32_t m = s->bands_p.n_orb;
    const uint32_t nr = s->bands_p.n_rvecs;
    const size_t mm = (size_t)m * m;
    const float *kpts = (const float *)s->in0.contents;
    const float *rvecs = (const float *)s->in1.contents;
    const float *hr = (const float *)s->in2.contents;
    const uint32_t nthr = CVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t k0 = (uint32_t)(((uint64_t)nk * tid) / nthr);
        uint32_t k1 = (uint32_t)(((uint64_t)nk * (tid + 1u)) / nthr);
        double ar[1024], ai[1024], qr[1024], qi[1024], d[32];
        double dxr[1024], dxi[1024], dyr[1024], dyi[1024], dzr[1024], dzi[1024];

        for (uint32_t k = k0; k < k1; k++) {
            double kx = kpts[3u * k], ky = kpts[3u * k + 1u], kz = kpts[3u * k + 2u];
            memset(ar, 0, mm * sizeof(double)); memset(ai, 0, mm * sizeof(double));
            memset(dxr, 0, mm * sizeof(double)); memset(dxi, 0, mm * sizeof(double));
            memset(dyr, 0, mm * sizeof(double)); memset(dyi, 0, mm * sizeof(double));
            memset(dzr, 0, mm * sizeof(double)); memset(dzi, 0, mm * sizeof(double));
            for (uint32_t r = 0u; r < nr; r++) {
                double rx = rvecs[3u * r], ry = rvecs[3u * r + 1u], rz = rvecs[3u * r + 2u];
                double ang = kx * rx + ky * ry + kz * rz;
                double ct = cos(ang), sn = sin(ang);
                const float *hrr = hr + (size_t)r * mm * 2u;
                for (size_t idx = 0u; idx < mm; idx++) {
                    double re = hrr[2u * idx], im = hrr[2u * idx + 1u];
                    double pr = ct * re - sn * im, pi = ct * im + sn * re;
                    ar[idx] += pr; ai[idx] += pi;
                    double dr = -pi, di = pr;
                    dxr[idx] += rx * dr; dxi[idx] += rx * di;
                    dyr[idx] += ry * dr; dyi[idx] += ry * di;
                    dzr[idx] += rz * dr; dzi[idx] += rz * di;
                }
            }
            for (uint32_t r0 = 0u; r0 < m; r0++) {
                ai[r0 * m + r0] = 0.0;
                for (uint32_t c0 = r0 + 1u; c0 < m; c0++) {
                    double mr = 0.5 * (ar[r0 * m + c0] + ar[c0 * m + r0]);
                    double mi = 0.5 * (ai[r0 * m + c0] - ai[c0 * m + r0]);
                    ar[r0 * m + c0] = mr; ai[r0 * m + c0] = mi;
                    ar[c0 * m + r0] = mr; ai[c0 * m + r0] = -mi;
                }
            }
            cvs_herm_eig_d(m, ar, ai, d, qr, qi, 1);
            float *eo = ev_out + (size_t)k * m;
            float *vo = vl_out + (size_t)k * m * 3u;
            for (uint32_t n = 0u; n < m; n++) {
                eo[n] = (float)d[n];
                double vx = 0.0, vy = 0.0, vz = 0.0;
                for (uint32_t r0 = 0u; r0 < m; r0++) {
                    double ur = qr[r0 * m + n], ui = qi[r0 * m + n];
                    double sxr = 0.0, sxi = 0.0, syr = 0.0, syi = 0.0, szr = 0.0, szi = 0.0;
                    for (uint32_t c0 = 0u; c0 < m; c0++) {
                        double vr = qr[c0 * m + n], vi = qi[c0 * m + n];
                        size_t idx = r0 * m + c0;
                        sxr += dxr[idx] * vr - dxi[idx] * vi;
                        sxi += dxr[idx] * vi + dxi[idx] * vr;
                        syr += dyr[idx] * vr - dyi[idx] * vi;
                        syi += dyr[idx] * vi + dyi[idx] * vr;
                        szr += dzr[idx] * vr - dzi[idx] * vi;
                        szi += dzr[idx] * vi + dzi[idx] * vr;
                    }
                    vx += ur * sxr + ui * sxi;
                    vy += ur * syr + ui * syi;
                    vz += ur * szr + ui * szi;
                }
                vo[3u * n + 0u] = (float)vx;
                vo[3u * n + 1u] = (float)vy;
                vo[3u * n + 2u] = (float)vz;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 2: Chern (Accelerate $NEWLAPACK cheevd_ + 10C GCD & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static void cvs_link_norm_2x2(uint32_t m, const double *ar, const double *ai,
                              const double *br, const double *bi,
                              double *ur, double *ui)
{
    // 2x2 overlap matrix S_{pq} = <a_p | b_q>
    double sr[4], si[4];
    for (uint32_t p = 0u; p < 2u; p++) {
        for (uint32_t q = 0u; q < 2u; q++) {
            double r = 0.0, im = 0.0;
            for (uint32_t o = 0u; o < m; o++) {
                double x0 = ar[p * m + o], y0 = ai[p * m + o];
                double x1 = br[q * m + o], y1 = bi[q * m + o];
                r += x0 * x1 + y0 * y1;
                im += x0 * y1 - y0 * x1;
            }
            sr[p * 2u + q] = r; si[p * 2u + q] = im;
        }
    }
    double p0r = sr[0] * sr[3] - si[0] * si[3];
    double p0i = sr[0] * si[3] + si[0] * sr[3];
    double p1r = sr[1] * sr[2] - si[1] * si[2];
    double p1i = sr[1] * si[2] + si[1] * sr[2];
    double dr = p0r - p1r, di = p0i - p1i;
    double mg = cvs_hypot(dr, di);
    if (mg >= (double)FLT_MIN) { *ur = dr / mg; *ui = di / mg; }
    else { *ur = 1.0; *ui = 0.0; }
}

static void cvs_chern_run_10c(const cvs_state *s, int use_lapack,
                              float *chern_out, float *berry_out)
{
    const uint32_t ns = s->chern_p.n_sweeps;
    const uint32_t nx = s->chern_p.nx, ny = s->chern_p.ny;
    const uint32_t m = s->chern_p.n_orb, nr = s->chern_p.n_rvecs;
    const size_t mm = (size_t)m * m;
    const size_t gn = (size_t)nx * ny;
    const size_t occ_s = (size_t)2u * m;
    const float *rvecs = (const float *)s->in0.contents;
    const float *hr = (const float *)s->in1.contents;
    const uint32_t nthr = CVS_CPU_THREADS;
    const __LAPACK_int n_i = (__LAPACK_int)m;
    const __LAPACK_int lw = s->lap_lwork, lrw = s->lap_lrwork, liw = s->lap_liwork;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)ns * tid) / nthr);
        uint32_t s1 = (uint32_t)(((uint64_t)ns * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        double *ur_g = (double *)ws;
        double *ui_g = ur_g + gn * occ_s;
        double *ux_r = ui_g + gn * occ_s;
        double *ux_i = ux_r + gn;
        double *uy_r = ux_i + gn;
        double *uy_i = uy_r + gn;
        double *cos_x = uy_i + gn;
        double *sin_x = cos_x + (size_t)nr * nx;
        double *cos_y = sin_x + (size_t)nr * nx;
        double *sin_y = cos_y + (size_t)nr * ny;
        __LAPACK_float_complex *lap_a =
            (__LAPACK_float_complex *)(sin_y + (size_t)nr * ny);
        __LAPACK_float_complex *lap_work = lap_a + mm;
        float *lap_rwork = (float *)(lap_work + lw);
        __LAPACK_int *lap_iwork = (__LAPACK_int *)(lap_rwork + lrw);

        for (uint32_t r = 0u; r < nr; r++) {
            double rx = rvecs[2u * r], ry = rvecs[2u * r + 1u];
            for (uint32_t i = 0u; i < nx; i++) {
                double ang = (CVS_TWO_PI * (double)i / (double)nx) * rx;
                cos_x[r * nx + i] = cos(ang); sin_x[r * nx + i] = sin(ang);
            }
            for (uint32_t j = 0u; j < ny; j++) {
                double ang = (CVS_TWO_PI * (double)j / (double)ny) * ry;
                cos_y[r * ny + j] = cos(ang); sin_y[r * ny + j] = sin(ang);
            }
        }

        double ar[16], ai[16], qr[16], qi[16], d[4];
        float wf[4];
        for (uint32_t sw = s0; sw < s1; sw++) {
            const float *hs = hr + (size_t)sw * nr * mm * 2u;
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t gidx = (size_t)j * nx + i;
                    double *dr = ur_g + gidx * occ_s;
                    double *di = ui_g + gidx * occ_s;
                    if (use_lapack) {
                        memset(lap_a, 0, mm * sizeof(__LAPACK_float_complex));
                        for (uint32_t r = 0u; r < nr; r++) {
                            float cx = (float)cos_x[r * nx + i], sx = (float)sin_x[r * nx + i];
                            float cy = (float)cos_y[r * ny + j], sy = (float)sin_y[r * ny + j];
                            float ct = cx * cy - sx * sy, sn = sx * cy + cx * sy;
                            const float *hrr = hs + (size_t)r * mm * 2u;
                            for (uint32_t r0 = 0u; r0 < m; r0++) {
                                for (uint32_t c0 = 0u; c0 < m; c0++) {
                                    size_t rm = r0 * m + c0, cm = c0 * m + r0;
                                    float re = hrr[2u * rm], im = hrr[2u * rm + 1u];
                                    lap_a[cm] += (ct * re - sn * im) + (ct * im + sn * re) * I;
                                }
                            }
                        }
                        for (uint32_t r0 = 0u; r0 < m; r0++) {
                            lap_a[r0 * m + r0] = crealf(lap_a[r0 * m + r0]);
                            for (uint32_t c0 = r0 + 1u; c0 < m; c0++) {
                                __LAPACK_float_complex sym =
                                    0.5f * (lap_a[c0 * m + r0] + conjf(lap_a[r0 * m + c0]));
                                lap_a[c0 * m + r0] = sym;
                                lap_a[r0 * m + c0] = conjf(sym);
                            }
                        }
                        __LAPACK_int info = 0;
                        char jobz = 'V', uplo = 'U';
                        cheevd_(&jobz, &uplo, &n_i, lap_a, &n_i, wf, lap_work, &lw,
                                lap_rwork, &lrw, lap_iwork, &liw, &info);
                        for (uint32_t a = 0u; a < 2u; a++) {
                            for (uint32_t o = 0u; o < m; o++) {
                                dr[a * m + o] = (double)crealf(lap_a[a * m + o]);
                                di[a * m + o] = (double)cimagf(lap_a[a * m + o]);
                            }
                        }
                    } else {
                        memset(ar, 0, mm * sizeof(double));
                        memset(ai, 0, mm * sizeof(double));
                        for (uint32_t r = 0u; r < nr; r++) {
                            double cx = cos_x[r * nx + i], sx = sin_x[r * nx + i];
                            double cy = cos_y[r * ny + j], sy = sin_y[r * ny + j];
                            double ct = cx * cy - sx * sy, sn = sx * cy + cx * sy;
                            const float *hrr = hs + (size_t)r * mm * 2u;
                            for (size_t idx = 0u; idx < mm; idx++) {
                                double re = hrr[2u * idx], im = hrr[2u * idx + 1u];
                                ar[idx] += ct * re - sn * im;
                                ai[idx] += ct * im + sn * re;
                            }
                        }
                        for (uint32_t r0 = 0u; r0 < m; r0++) {
                            ai[r0 * m + r0] = 0.0;
                            for (uint32_t c0 = r0 + 1u; c0 < m; c0++) {
                                double mr = 0.5 * (ar[r0 * m + c0] + ar[c0 * m + r0]);
                                double mi = 0.5 * (ai[r0 * m + c0] - ai[c0 * m + r0]);
                                ar[r0 * m + c0] = mr; ai[r0 * m + c0] = mi;
                                ar[c0 * m + r0] = mr; ai[c0 * m + r0] = -mi;
                            }
                        }
                        cvs_herm_eig_d(m, ar, ai, d, qr, qi, 1);
                        for (uint32_t a = 0u; a < 2u; a++) {
                            for (uint32_t o = 0u; o < m; o++) {
                                dr[a * m + o] = qr[o * m + a];
                                di[a * m + o] = qi[o * m + a];
                            }
                        }
                    }
                }
            }
            for (uint32_t j = 0u; j < ny; j++) {
                uint32_t jp = (j + 1u < ny) ? (j + 1u) : 0u;
                for (uint32_t i = 0u; i < nx; i++) {
                    uint32_t ip = (i + 1u < nx) ? (i + 1u) : 0u;
                    size_t id = (size_t)j * nx + i;
                    size_t ix = (size_t)j * nx + ip;
                    size_t iy = (size_t)jp * nx + i;
                    cvs_link_norm_2x2(m, ur_g + id * occ_s, ui_g + id * occ_s,
                                      ur_g + ix * occ_s, ui_g + ix * occ_s,
                                      &ux_r[id], &ux_i[id]);
                    cvs_link_norm_2x2(m, ur_g + id * occ_s, ui_g + id * occ_s,
                                      ur_g + iy * occ_s, ui_g + iy * occ_s,
                                      &uy_r[id], &uy_i[id]);
                }
            }
            double fsum = 0.0;
            float *bo = berry_out + (size_t)sw * gn;
            for (uint32_t j = 0u; j < ny; j++) {
                uint32_t jp = (j + 1u < ny) ? (j + 1u) : 0u;
                for (uint32_t i = 0u; i < nx; i++) {
                    uint32_t ip = (i + 1u < nx) ? (i + 1u) : 0u;
                    size_t id = (size_t)j * nx + i;
                    size_t ix = (size_t)j * nx + ip;
                    size_t iy = (size_t)jp * nx + i;
                    double a_r = ux_r[id] * uy_r[ix] - ux_i[id] * uy_i[ix];
                    double a_i = ux_r[id] * uy_i[ix] + ux_i[id] * uy_r[ix];
                    double b_r = ux_r[iy] * uy_r[id] - ux_i[iy] * uy_i[id];
                    double b_i = ux_r[iy] * uy_i[id] + ux_i[iy] * uy_r[id];
                    double pr = a_r * b_r + a_i * b_i;
                    double pi = a_i * b_r - a_r * b_i;
                    double fxy = atan2(pi == 0.0 ? 0.0 : pi, pr);
                    bo[id] = (float)fxy;
                    fsum += fxy;
                }
            }
            chern_out[sw] = (float)(fsum / CVS_TWO_PI);
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 3: KPM (Apple MPSGraph exL1/exL0/L1/L0 + .ev, vDSP + 10C GCD, GCD)
// ---------------------------------------------------------------------------

static MPSGraphTensor *cvs_mps_roll_axis0(MPSGraph *g, MPSGraphTensor *x,
                                          NSInteger n, NSInteger shift)
{
    // Exact circular roll along axis 0: out[i] = x[(i + shift) mod n]
    NSInteger s = ((shift % n) + n) % n;
    if (s == 0) return x;
    MPSGraphTensor *a = [g sliceTensor:x dimension:0 start:s length:(n - s) name:nil];
    MPSGraphTensor *b = [g sliceTensor:x dimension:0 start:0 length:s name:nil];
    return [g concatTensors:@[a, b] dimension:0 name:nil];
}

static MPSGraphTensor *cvs_mps_apply_htilde(MPSGraph *g, MPSGraphTensor *x,
                                            MPSGraphTensor *diag_s,
                                            MPSGraphTensor *inv_a_t,
                                            NSInteger n, NSInteger stride)
{
    MPSGraphTensor *rp1 = cvs_mps_roll_axis0(g, x, n, 1);
    MPSGraphTensor *rm1 = cvs_mps_roll_axis0(g, x, n, -1);
    MPSGraphTensor *rps = cvs_mps_roll_axis0(g, x, n, stride);
    MPSGraphTensor *rms = cvs_mps_roll_axis0(g, x, n, -stride);
    MPSGraphTensor *s1 = [g additionWithPrimaryTensor:rp1 secondaryTensor:rm1 name:nil];
    MPSGraphTensor *s2 = [g additionWithPrimaryTensor:rps secondaryTensor:rms name:nil];
    MPSGraphTensor *sn = [g additionWithPrimaryTensor:s1 secondaryTensor:s2 name:nil];
    MPSGraphTensor *off = [g multiplicationWithPrimaryTensor:sn secondaryTensor:inv_a_t name:nil];
    MPSGraphTensor *on = [g multiplicationWithPrimaryTensor:diag_s secondaryTensor:x name:nil];
    return [g additionWithPrimaryTensor:on secondaryTensor:off name:nil];
}

static int cvs_build_mps_kpm(cvs_state *s)
{
    const uint32_t n = s->kpm_p.n_sites;
    const uint32_t m = s->kpm_p.n_moments;
    const uint32_t r = s->kpm_p.n_rand_vecs;
    const uint32_t st = s->kpm_stride;
    if (n < 8u || st < 2u || st >= n) return 0;

    NSArray<NSNumber *> *sh_x = @[@(n), @(r)];
    NSArray<NSNumber *> *sh_d = @[@(n), @1];
    MPSGraphShapedType *ty_x =
        [[MPSGraphShapedType alloc] initWithShape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphShapedType *ty_d =
        [[MPSGraphShapedType alloc] initWithShape:sh_d dataType:MPSDataTypeFloat32];
    const float inv_a = -1.0f / s->kpm_p.e_scale;

    // 1. Init graph: (t0, diag) -> (t1, dots[2])
    {
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *t0 = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"t0"];
        MPSGraphTensor *dg = [g placeholderWithShape:sh_d dataType:MPSDataTypeFloat32 name:@"dg"];
        MPSGraphTensor *ia = [g constantWithScalar:inv_a dataType:MPSDataTypeFloat32];
        MPSGraphTensor *t1 = cvs_mps_apply_htilde(g, t0, dg, ia, (NSInteger)n, (NSInteger)st);
        MPSGraphTensor *p0 = [g multiplicationWithPrimaryTensor:t0 secondaryTensor:t0 name:nil];
        MPSGraphTensor *p1 = [g multiplicationWithPrimaryTensor:t1 secondaryTensor:t0 name:nil];
        MPSGraphTensor *d0 = [g reductionSumWithTensor:p0 axes:@[@0, @1] name:nil];
        MPSGraphTensor *d1 = [g reductionSumWithTensor:p1 axes:@[@0, @1] name:nil];
        MPSGraphTensor *d0f = [g reshapeTensor:d0 withShape:@[@1] name:nil];
        MPSGraphTensor *d1f = [g reshapeTensor:d1 withShape:@[@1] name:nil];
        MPSGraphTensor *dots = [g concatTensors:@[d0f, d1f] dimension:0 name:nil];
        if (!cvs_bundle_compile(&s->mps_init, g, @[t0, dg], @[ty_x, ty_d], @[t1, dots])) {
            return 0;
        }
    }

    // Helper to compile a K-step double-step Chebyshev chunk:
    // (t_prev, t_cur, diag) -> (t_prev_out, t_cur_out, dots[2*K])
    // Note: if K is even (K=8), outputs (t_prev_out, t_cur_out) in same ping-pong slots;
    // if K=1, outputs (t_cur, t_next) swapping ping-pong slots!
    for (int ci = 0; ci < 2; ci++) {
        uint32_t ksteps = (ci == 0) ? 8u : 1u;
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tp = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"tp"];
        MPSGraphTensor *tc = [g placeholderWithShape:sh_x dataType:MPSDataTypeFloat32 name:@"tc"];
        MPSGraphTensor *dg = [g placeholderWithShape:sh_d dataType:MPSDataTypeFloat32 name:@"dg"];
        MPSGraphTensor *ia = [g constantWithScalar:inv_a dataType:MPSDataTypeFloat32];
        MPSGraphTensor *two = [g constantWithScalar:2.0f dataType:MPSDataTypeFloat32];
        NSMutableArray<MPSGraphTensor *> *dlist = [NSMutableArray arrayWithCapacity:2u * ksteps];
        MPSGraphTensor *prev = tp, *cur = tc;
        for (uint32_t step = 0u; step < ksteps; step++) {
            MPSGraphTensor *hc = cvs_mps_apply_htilde(g, cur, dg, ia, (NSInteger)n, (NSInteger)st);
            MPSGraphTensor *h2 = [g multiplicationWithPrimaryTensor:two secondaryTensor:hc name:nil];
            MPSGraphTensor *nxt = [g subtractionWithPrimaryTensor:h2 secondaryTensor:prev name:nil];
            MPSGraphTensor *p0 = [g multiplicationWithPrimaryTensor:cur secondaryTensor:cur name:nil];
            MPSGraphTensor *p1 = [g multiplicationWithPrimaryTensor:nxt secondaryTensor:cur name:nil];
            MPSGraphTensor *d0 = [g reshapeTensor:[g reductionSumWithTensor:p0 axes:@[@0, @1] name:nil]
                                        withShape:@[@1] name:nil];
            MPSGraphTensor *d1 = [g reshapeTensor:[g reductionSumWithTensor:p1 axes:@[@0, @1] name:nil]
                                        withShape:@[@1] name:nil];
            [dlist addObject:d0];
            [dlist addObject:d1];
            prev = cur;
            cur = nxt;
        }
        MPSGraphTensor *dots = [g concatTensors:dlist dimension:0 name:nil];
        cvs_mps_bundle *dst = (ci == 0) ? &s->mps_b8 : &s->mps_b1;
        if (!cvs_bundle_compile(dst, g, @[tp, tc, dg], @[ty_x, ty_x, ty_d], @[prev, cur, dots])) {
            return 0;
        }
    }

    size_t xbytes = (size_t)n * r * sizeof(float);
    s->mps_diag = cvs_alloc_shared((size_t)n * sizeof(float));
    s->mps_t0 = cvs_alloc_shared(xbytes);
    s->mps_ta = cvs_alloc_shared(xbytes);
    s->mps_tb = cvs_alloc_shared(xbytes);
    s->mps_dots = cvs_alloc_shared(xbytes);
    s->mps_d_init = cvs_alloc_shared(64u);
    id<MTLBuffer> buf_c1 = cvs_alloc_shared(xbytes);
    if (!s->mps_diag || !s->mps_t0 || !s->mps_ta || !s->mps_tb ||
        !s->mps_dots || !s->mps_d_init || !buf_c1) return 0;
    memcpy(s->mps_diag.contents, s->kpm_diag_scaled, (size_t)n * sizeof(float));
    memcpy(s->mps_t0.contents, s->kpm_t0_host, xbytes);

    uint32_t total_steps = (m > 2u) ? ((m - 1u) / 2u) : 0u;
    if (total_steps > 512u) return 0;
    s->mps_n_chunks = 0u;
    uint32_t rem = total_steps;
    while (rem > 0u && s->mps_n_chunks < 64u) {
        uint32_t ck = (rem >= 8u) ? 8u : 1u;
        uint32_t ci = s->mps_n_chunks++;
        s->mps_chunk_kind[ci] = (uint8_t)ck;
        s->mps_d_chunks[ci] = cvs_alloc_shared((size_t)(2u * ck) * sizeof(float));
        if (!s->mps_d_chunks[ci]) return 0;
        rem -= ck;
    }

    MPSGraphTensorData *td_dg =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_diag shape:sh_d dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_t0 =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_t0 shape:sh_x dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *td_di =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_d_init shape:@[@2] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *w_p[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_ta shape:sh_x dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_dots shape:sh_x dataType:MPSDataTypeFloat32],
    };
    MPSGraphTensorData *w_c[2] = {
        [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_tb shape:sh_x dataType:MPSDataTypeFloat32],
        [[MPSGraphTensorData alloc] initWithMTLBuffer:buf_c1 shape:sh_x dataType:MPSDataTypeFloat32],
    };
    cvs_args_bind(&s->mps_init_a, &s->mps_init, @[td_t0, td_dg], @[w_c[0], td_di]);
    int src = 0;
    for (uint32_t ci = 0u; ci < s->mps_n_chunks; ci++) {
        uint32_t ck = s->mps_chunk_kind[ci];
        int dst = 1 - src;
        MPSGraphTensorData *td_dc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:s->mps_d_chunks[ci]
                                                    shape:@[@(2u * ck)]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *in_p = (ci == 0u) ? td_t0 : w_p[src];
        MPSGraphTensorData *in_c = w_c[src];
        cvs_mps_bundle *bun = (ck == 8u) ? &s->mps_b8 : &s->mps_b1;
        cvs_args_bind(&s->mps_chunk_args[ci], bun, @[in_p, in_c, td_dg],
                      @[w_p[dst], w_c[dst], td_dc]);
        src = dst;
    }
    return 1;
}

static bm_status cvs_kpm_mps_run(const cvs_state *s, cvs_cand cand,
                                 float *mom_out, float *dos_out)
{
    @autoreleasepool {
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:g_cvs_q];
        if (mcb == nil) return BM_ERR_METAL;
        cvs_bundle_encode(mcb, &s->mps_init, &s->mps_init_a, cand);
        for (uint32_t ci = 0u; ci < s->mps_n_chunks; ci++) {
            const cvs_mps_bundle *bun =
                (s->mps_chunk_kind[ci] == 8u) ? &s->mps_b8 : &s->mps_b1;
            cvs_bundle_encode(mcb, bun, &s->mps_chunk_args[ci], cand);
        }
        bm_status st = cvs_wait_mps_cb(mcb);
        if (st != BM_OK) return st;

        const uint32_t m = s->kpm_p.n_moments;
        const double inv_r = 1.0 / (double)s->kpm_p.n_rand_vecs;
        double mu[4096];
        const float *di = (const float *)s->mps_d_init.contents;
        double mu0 = (double)di[0] * inv_r;
        double mu1 = (double)di[1] * inv_r;
        mu[0] = mu0;
        if (m > 1u) mu[1] = mu1;
        uint32_t step = 1u;
        for (uint32_t ci = 0u; ci < s->mps_n_chunks; ci++) {
            uint32_t ck = s->mps_chunk_kind[ci];
            const float *dc = (const float *)s->mps_d_chunks[ci].contents;
            for (uint32_t k = 0u; k < ck; k++, step++) {
                double d0 = (double)dc[2u * k + 0u] * inv_r;
                double d1 = (double)dc[2u * k + 1u] * inv_r;
                if (2u * step < m) mu[2u * step] = 2.0 * d0 - mu0;
                if (2u * step + 1u < m) mu[2u * step + 1u] = 2.0 * d1 - mu1;
            }
        }
        for (uint32_t k = 0u; k < m; k++) mom_out[k] = (float)mu[k];
        cvs_kpm_reconstruct(m, s->kpm_p.n_energies, s->kpm_p.e_scale,
                            s->kpm_p.e_center, s->kpm_g_damp, mu,
                            (const float *)s->in4.contents, dos_out);
        return BM_OK;
    }
}

static void cvs_kpm_cpu_10c(const cvs_state *s, int use_vdsp,
                            float *mom_out, float *dos_out)
{
    const uint32_t n = s->kpm_p.n_sites;
    const uint32_t m = s->kpm_p.n_moments;
    const uint32_t r = s->kpm_p.n_rand_vecs;
    const float inv_a = 1.0f / s->kpm_p.e_scale;
    const float b_cen = s->kpm_p.e_center;
    const uint32_t *rp = (const uint32_t *)s->in0.contents;
    const uint32_t *ci = (const uint32_t *)s->in1.contents;
    const float *vals = (const float *)s->in2.contents;
    const float *en = (const float *)s->in4.contents;
    float *buf_a = s->kpm_work_a;
    float *buf_b = s->kpm_work_b;
    const uint32_t nthr = CVS_CPU_THREADS;
    const uint32_t k0 = (uint32_t)(s->kpm_p.seed & 0xFFFFFFFFull);
    const uint32_t k1 = (uint32_t)(s->kpm_p.seed >> 32);
    const float inv_sn = (float)(1.0 / sqrt((double)n));

    // Init Philox Rademacher t0 into buf_a
    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / nthr);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / nthr);
        for (uint32_t i = i0; i < i1; i++) {
            float *dst = buf_a + (size_t)i * r;
            for (uint32_t rb = 0u; rb < r; rb += 4u) {
                uint32_t pr[4];
                cvs_philox4x32_10(i, rb, 0u, CVS_PHILOX_TAG, k0, k1, pr);
                uint32_t lim = (rb + 4u <= r) ? 4u : (r - rb);
                for (uint32_t j = 0u; j < lim; j++) dst[rb + j] = (pr[j] & 1u) ? inv_sn : -inv_sn;
            }
        }
    });

    double mu[4096];
    double d0_arr[CVS_CPU_THREADS], d1_arr[CVS_CPU_THREADS];
    double *d0_p = d0_arr, *d1_p = d1_arr;

    // Step 0: buf_b = H~ * buf_a
    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / nthr);
        uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / nthr);
        double l0 = 0.0, l1 = 0.0;
        for (uint32_t i = i0; i < i1; i++) {
            uint32_t p0 = rp[i], p1 = rp[i + 1u];
            const float *cur = buf_a + (size_t)i * r;
            float *dst = buf_b + (size_t)i * r;
            if (use_vdsp) {
                float neg_b = -b_cen;
                vDSP_vsmul(cur, 1, &neg_b, dst, 1, r);
                for (uint32_t e = p0; e < p1; e++) {
                    float w = vals[e];
                    vDSP_vsma(buf_a + (size_t)ci[e] * r, 1, &w, dst, 1, dst, 1, r);
                }
                vDSP_vsmul(dst, 1, &inv_a, dst, 1, r);
                float t0 = 0.0f, t1 = 0.0f;
                vDSP_dotpr(cur, 1, cur, 1, &t0, r);
                vDSP_dotpr(dst, 1, cur, 1, &t1, r);
                l0 += (double)t0; l1 += (double)t1;
            } else {
                for (uint32_t rv = 0u; rv < r; rv++) {
                    float acc = 0.0f;
                    for (uint32_t e = p0; e < p1; e++) acc += vals[e] * buf_a[(size_t)ci[e] * r + rv];
                    float y = (acc - b_cen * cur[rv]) * inv_a;
                    dst[rv] = y;
                    l0 += (double)cur[rv] * (double)cur[rv];
                    l1 += (double)y * (double)cur[rv];
                }
            }
        }
        d0_p[tid] = l0; d1_p[tid] = l1;
    });

    double s0 = 0.0, s1 = 0.0;
    for (uint32_t t = 0u; t < nthr; t++) { s0 += d0_p[t]; s1 += d1_p[t]; }
    double mu0 = s0 / (double)r, mu1 = s1 / (double)r;
    mu[0] = mu0;
    if (m > 1u) mu[1] = mu1;

    float *t_prev = buf_a, *t_cur = buf_b;
    const float two_inv_a = 2.0f * inv_a;
    for (uint32_t step = 1u; 2u * step < m; step++) {
        float *in_a = t_cur, *in_b = t_prev;
        dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                       ^(size_t tid) {
            uint32_t i0 = (uint32_t)(((uint64_t)n * tid) / nthr);
            uint32_t i1 = (uint32_t)(((uint64_t)n * (tid + 1u)) / nthr);
            double l0 = 0.0, l1 = 0.0;
            float tmp[64];
            for (uint32_t i = i0; i < i1; i++) {
                uint32_t p0 = rp[i], p1 = rp[i + 1u];
                const float *cur = in_a + (size_t)i * r;
                float *dst = in_b + (size_t)i * r;
                if (use_vdsp && r <= 64u) {
                    float neg_b = -b_cen;
                    vDSP_vsmul(cur, 1, &neg_b, tmp, 1, r);
                    for (uint32_t e = p0; e < p1; e++) {
                        float w = vals[e];
                        vDSP_vsma(in_a + (size_t)ci[e] * r, 1, &w, tmp, 1, tmp, 1, r);
                    }
                    float neg1 = -1.0f;
                    vDSP_vsmul(dst, 1, &neg1, dst, 1, r);
                    vDSP_vsma(tmp, 1, &two_inv_a, dst, 1, dst, 1, r);
                    float u0 = 0.0f, u1 = 0.0f;
                    vDSP_dotpr(cur, 1, cur, 1, &u0, r);
                    vDSP_dotpr(dst, 1, cur, 1, &u1, r);
                    l0 += (double)u0; l1 += (double)u1;
                } else {
                    for (uint32_t rv = 0u; rv < r; rv++) {
                        float acc = 0.0f;
                        for (uint32_t e = p0; e < p1; e++) acc += vals[e] * in_a[(size_t)ci[e] * r + rv];
                        float y = two_inv_a * (acc - b_cen * cur[rv]) - dst[rv];
                        dst[rv] = y;
                        l0 += (double)cur[rv] * (double)cur[rv];
                        l1 += (double)y * (double)cur[rv];
                    }
                }
            }
            d0_p[tid] = l0; d1_p[tid] = l1;
        });
        s0 = 0.0; s1 = 0.0;
        for (uint32_t t = 0u; t < nthr; t++) { s0 += d0_p[t]; s1 += d1_p[t]; }
        mu[2u * step] = 2.0 * (s0 / (double)r) - mu0;
        if (2u * step + 1u < m) mu[2u * step + 1u] = 2.0 * (s1 / (double)r) - mu1;
        float *tmp = t_prev; t_prev = t_cur; t_cur = tmp;
    }
    for (uint32_t k = 0u; k < m; k++) mom_out[k] = (float)mu[k];
    cvs_kpm_reconstruct(m, s->kpm_p.n_energies, s->kpm_p.e_scale,
                        s->kpm_p.e_center, s->kpm_g_damp, mu, en, dos_out);
}

// ---------------------------------------------------------------------------
// Pillar 4: NEGF (Accelerate $NEWLAPACK cgesv_ + 10C GCD & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static int cvs_cmat_inv_lapack(uint32_t w, const __LAPACK_float_complex *a_in,
                               __LAPACK_float_complex *inv_out,
                               __LAPACK_float_complex *a_tmp, __LAPACK_int *ipiv)
{
    const __LAPACK_int n = (__LAPACK_int)w;
    memcpy(a_tmp, a_in, (size_t)w * w * sizeof(__LAPACK_float_complex));
    memset(inv_out, 0, (size_t)w * w * sizeof(__LAPACK_float_complex));
    for (uint32_t i = 0u; i < w; i++) inv_out[i * w + i] = 1.0f;
    __LAPACK_int info = 0;
    cgesv_(&n, &n, a_tmp, &n, ipiv, inv_out, &n, &info);
    return info == 0;
}

static void cvs_cmul_col(uint32_t w, const __LAPACK_float_complex *a,
                         const __LAPACK_float_complex *b,
                         __LAPACK_float_complex *c)
{
    for (uint32_t j = 0u; j < w; j++) {
        for (uint32_t i = 0u; i < w; i++) {
            __LAPACK_float_complex s = 0;
            for (uint32_t k = 0u; k < w; k++) s += a[k * w + i] * b[j * w + k];
            c[j * w + i] = s;
        }
    }
}

static void cvs_negf_lapack_10c(const cvs_state *s, float *tr_out, float *ld_out)
{
    const uint32_t ne = s->negf_p.n_energies;
    const uint32_t w = s->negf_p.n_ch;
    const uint32_t nl = s->negf_p.n_layers;
    const size_t ww = (size_t)w * w;
    const float eta = s->negf_p.eta;
    const float tol = s->negf_p.sr_tol;
    const uint32_t max_it = s->negf_p.max_sr_iters;
    const float *en = (const float *)s->in0.contents;
    const float *h0_l = (const float *)s->in1.contents;
    const float *v_l = (const float *)s->in2.contents;
    const float *h_dev = (const float *)s->in5.contents;
    const float *v_dev = (const float *)s->in6.contents;
    const float *dis = (const float *)s->in7.contents;
    const uint32_t nthr = CVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t e0 = (uint32_t)(((uint64_t)ne * tid) / nthr);
        uint32_t e1 = (uint32_t)(((uint64_t)ne * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        __LAPACK_float_complex *gl_all = (__LAPACK_float_complex *)ws;
        __LAPACK_float_complex es[256], ep[256], al[256], be[256];
        __LAPACK_float_complex zm[256], g[256], t1[256], t2[256], na[256], nb[256];
        __LAPACK_float_complex sig[256], gam[256], vd_c[256], gprop[256], gcur[256], tmp[256];
        __LAPACK_int ipiv[16];

        // Column-major v_l and v_l^dag
        __LAPACK_float_complex vl_cm[256], vld_cm[256];
        for (uint32_t r = 0u; r < w; r++) {
            for (uint32_t c = 0u; c < w; c++) {
                size_t rm = r * w + c, cm = c * w + r;
                vl_cm[cm] = v_l[2u * rm] + v_l[2u * rm + 1u] * I;
                vld_cm[r * w + c] = conjf(vl_cm[cm]);
            }
        }

        for (uint32_t e = e0; e < e1; e++) {
            float ef = en[e];
            // Sancho-Rubio in column-major via cgesv_
            for (uint32_t r = 0u; r < w; r++) {
                for (uint32_t c = 0u; c < w; c++) {
                    size_t rm = r * w + c, cm = c * w + r;
                    __LAPACK_float_complex h = h0_l[2u * rm] + h0_l[2u * rm + 1u] * I;
                    es[cm] = h; ep[cm] = h;
                    al[cm] = vl_cm[cm];
                    be[cm] = vld_cm[cm];
                }
            }
            for (uint32_t it = 0u; it < max_it; it++) {
                for (uint32_t c = 0u; c < w; c++) {
                    for (uint32_t r = 0u; r < w; r++) {
                        size_t cm = c * w + r;
                        zm[cm] = ((r == c) ? (ef + eta * I) : 0.0f) - ep[cm];
                    }
                }
                if (!cvs_cmat_inv_lapack(w, zm, g, tmp, ipiv)) break;
                cvs_cmul_col(w, al, g, t1);
                cvs_cmul_col(w, be, g, t2);
                cvs_cmul_col(w, t1, al, na);
                cvs_cmul_col(w, t2, be, nb);
                cvs_cmul_col(w, t1, be, zm);
                for (size_t i = 0u; i < ww; i++) { es[i] += zm[i]; ep[i] += zm[i]; }
                cvs_cmul_col(w, t2, al, zm);
                float mx = 0.0f;
                for (size_t i = 0u; i < ww; i++) {
                    ep[i] += zm[i];
                    al[i] = na[i]; be[i] = nb[i];
                    float ma = cabsf(al[i]), mb = cabsf(be[i]);
                    if (ma > mx) mx = ma;
                    if (mb > mx) mx = mb;
                }
                if (mx <= tol) break;
            }
            for (uint32_t c = 0u; c < w; c++) {
                for (uint32_t r = 0u; r < w; r++) {
                    size_t cm = c * w + r;
                    zm[cm] = ((r == c) ? (ef + eta * I) : 0.0f) - es[cm];
                }
            }
            cvs_cmat_inv_lapack(w, zm, g, tmp, ipiv);
            // Verify retarded Dyson closure for FP32 cgesv_ Sancho-Rubio; fall back
            // to warm-start SR + damped Dyson near exact subband centers.
            cvs_cmul_col(w, vl_cm, g, t1);
            cvs_cmul_col(w, t1, vld_cm, sig);
            for (uint32_t c = 0u; c < w; c++) {
                for (uint32_t r = 0u; r < w; r++) {
                    size_t rm = r * w + c, cm = c * w + r;
                    __LAPACK_float_complex h = h0_l[2u * rm] + h0_l[2u * rm + 1u] * I;
                    zm[cm] = ((r == c) ? (ef + eta * I) : 0.0f) - h - sig[cm];
                }
            }
            cvs_cmul_col(w, g, zm, t1);
            float dres = 0.0f;
            for (uint32_t c = 0u; c < w; c++) {
                if (cimagf(g[c * w + c]) > 1e-5f) dres = 1.0f;
                for (uint32_t r = 0u; r < w; r++) {
                    __LAPACK_float_complex dv = t1[c * w + r] - ((r == c) ? 1.0f : 0.0f);
                    float mg = cabsf(dv);
                    if (mg > dres) dres = mg;
                }
            }
            if (dres > 1e-4f) {
                float eta_w = eta > 0.05f ? eta : 0.05f;
                for (uint32_t r = 0u; r < w; r++) {
                    for (uint32_t c = 0u; c < w; c++) {
                        size_t rm = r * w + c, cm = c * w + r;
                        __LAPACK_float_complex h = h0_l[2u * rm] + h0_l[2u * rm + 1u] * I;
                        es[cm] = h; ep[cm] = h; al[cm] = vl_cm[cm]; be[cm] = vld_cm[cm];
                    }
                }
                for (uint32_t it = 0u; it < 24u; it++) {
                    for (uint32_t c = 0u; c < w; c++) {
                        for (uint32_t r = 0u; r < w; r++) {
                            zm[c * w + r] = ((r == c) ? (ef + eta_w * I) : 0.0f) - ep[c * w + r];
                        }
                    }
                    if (!cvs_cmat_inv_lapack(w, zm, g, tmp, ipiv)) break;
                    cvs_cmul_col(w, al, g, t1); cvs_cmul_col(w, be, g, t2);
                    cvs_cmul_col(w, t1, al, na); cvs_cmul_col(w, t2, be, nb);
                    cvs_cmul_col(w, t1, be, zm);
                    for (size_t i = 0u; i < ww; i++) { es[i] += zm[i]; ep[i] += zm[i]; }
                    cvs_cmul_col(w, t2, al, zm);
                    float mx = 0.0f;
                    for (size_t i = 0u; i < ww; i++) {
                        ep[i] += zm[i]; al[i] = na[i]; be[i] = nb[i];
                        float ma = cabsf(al[i]), mb = cabsf(be[i]);
                        if (ma > mx) mx = ma;
                        if (mb > mx) mx = mb;
                    }
                    if (mx <= tol) break;
                }
                for (uint32_t c = 0u; c < w; c++) {
                    for (uint32_t r = 0u; r < w; r++) {
                        zm[c * w + r] = ((r == c) ? (ef + eta_w * I) : 0.0f) - es[c * w + r];
                    }
                }
                cvs_cmat_inv_lapack(w, zm, g, tmp, ipiv);
                for (uint32_t dp = 0u; dp < 48u; dp++) {
                    cvs_cmul_col(w, vl_cm, g, t1);
                    cvs_cmul_col(w, t1, vld_cm, sig);
                    for (uint32_t c = 0u; c < w; c++) {
                        for (uint32_t r = 0u; r < w; r++) {
                            size_t rm = r * w + c, cm = c * w + r;
                            __LAPACK_float_complex h = h0_l[2u * rm] + h0_l[2u * rm + 1u] * I;
                            zm[cm] = ((r == c) ? (ef + eta * I) : 0.0f) - h - sig[cm];
                        }
                    }
                    if (!cvs_cmat_inv_lapack(w, zm, na, tmp, ipiv)) break;
                    float dm = 0.0f;
                    for (size_t i = 0u; i < ww; i++) {
                        float d0 = cabsf(na[i] - g[i]);
                        if (d0 > dm) dm = d0;
                        g[i] = 0.5f * (g[i] + na[i]);
                    }
                    if (dm <= tol) break;
                }
                cvs_cmul_col(w, vl_cm, g, t1);
                cvs_cmul_col(w, t1, vld_cm, sig);
            }
            for (uint32_t c = 0u; c < w; c++) {
                for (uint32_t r = 0u; r < w; r++) {
                    __LAPACK_float_complex sij = sig[c * w + r];
                    __LAPACK_float_complex sji = sig[r * w + c];
                    gam[c * w + r] = I * (sij - conjf(sji));
                }
            }

            // Forward RGF sweep
            for (uint32_t l = 0u; l < nl; l++) {
                const float *hl = h_dev + (size_t)l * ww * 2u;
                for (uint32_t c = 0u; c < w; c++) {
                    for (uint32_t r = 0u; r < w; r++) {
                        size_t rm = r * w + c, cm = c * w + r;
                        __LAPACK_float_complex h = hl[2u * rm] + hl[2u * rm + 1u] * I;
                        if (r == c) h += dis[(e * nl + l) * w + r];
                        __LAPACK_float_complex m0 = ((r == c) ? (ef + eta * I) : 0.0f) - h;
                        if (l == 0u) m0 -= sig[cm];
                        if (l + 1u == nl) m0 -= sig[cm];
                        zm[cm] = m0;
                    }
                }
                if (l > 0u) {
                    const float *vl = v_dev + (size_t)(l - 1u) * ww * 2u;
                    for (uint32_t c = 0u; c < w; c++) {
                        for (uint32_t r = 0u; r < w; r++) {
                            size_t rm = r * w + c, cm = c * w + r;
                            vd_c[cm] = vl[2u * rm] + vl[2u * rm + 1u] * I;
                            t2[r * w + c] = conjf(vd_c[cm]); // V^dag in col-major
                        }
                    }
                    cvs_cmul_col(w, t2, gcur, t1);
                    cvs_cmul_col(w, t1, vd_c, na);
                    for (size_t i = 0u; i < ww; i++) zm[i] -= na[i];
                }
                cvs_cmat_inv_lapack(w, zm, gcur, tmp, ipiv);
                memcpy(gl_all + (size_t)l * ww, gcur, ww * sizeof(__LAPACK_float_complex));
                if (l == 0u) {
                    memcpy(gprop, gcur, ww * sizeof(__LAPACK_float_complex));
                } else {
                    cvs_cmul_col(w, t2, gprop, t1);
                    cvs_cmul_col(w, gcur, t1, gprop);
                }
            }
            // T(E) = Re Tr(Gam_R * G_{N-1,0} * Gam_L * G_{N-1,0}^dag)
            cvs_cmul_col(w, gam, gprop, t1);
            cvs_cmul_col(w, t1, gam, t2);
            double tr = 0.0;
            for (size_t i = 0u; i < ww; i++) {
                tr += (double)crealf(t2[i]) * (double)crealf(gprop[i]) +
                      (double)cimagf(t2[i]) * (double)cimagf(gprop[i]);
            }
            tr_out[e] = (float)tr;

            // Backward RGF LDOS sweep
            double im_tr = 0.0;
            for (uint32_t i = 0u; i < w; i++) im_tr += (double)cimagf(gcur[i * w + i]);
            ld_out[(size_t)e * nl + (nl - 1u)] = (float)(-im_tr / CVS_PI);
            for (int ll = (int)nl - 2; ll >= 0; ll--) {
                uint32_t l = (uint32_t)ll;
                const __LAPACK_float_complex *gll = gl_all + (size_t)l * ww;
                const float *vl = v_dev + (size_t)l * ww * 2u;
                for (uint32_t c = 0u; c < w; c++) {
                    for (uint32_t r = 0u; r < w; r++) {
                        size_t rm = r * w + c, cm = c * w + r;
                        vd_c[cm] = vl[2u * rm] + vl[2u * rm + 1u] * I;
                        t2[r * w + c] = conjf(vd_c[cm]);
                    }
                }
                cvs_cmul_col(w, gll, vd_c, t1);
                cvs_cmul_col(w, t1, gcur, na);
                cvs_cmul_col(w, na, t2, t1);
                cvs_cmul_col(w, t1, gll, gcur);
                for (size_t i = 0u; i < ww; i++) gcur[i] += gll[i];
                im_tr = 0.0;
                for (uint32_t i = 0u; i < w; i++) im_tr += (double)cimagf(gcur[i * w + i]);
                ld_out[(size_t)e * nl + l] = (float)(-im_tr / CVS_PI);
            }
        }
    });
}

static void cvs_negf_gcd_10c(const cvs_state *s, float *tr_out, float *ld_out)
{
    const uint32_t ne = s->negf_p.n_energies;
    const uint32_t w = s->negf_p.n_ch;
    const uint32_t nl = s->negf_p.n_layers;
    const size_t ww = (size_t)w * w;
    const double eta = (double)s->negf_p.eta;
    const double tol = (double)s->negf_p.sr_tol;
    const uint32_t max_it = s->negf_p.max_sr_iters;
    const float *en = (const float *)s->in0.contents;
    const float *h0_l = (const float *)s->in1.contents;
    const float *v_l = (const float *)s->in2.contents;
    const float *h_dev = (const float *)s->in5.contents;
    const float *v_dev = (const float *)s->in6.contents;
    const float *dis = (const float *)s->in7.contents;
    const uint32_t nthr = CVS_CPU_THREADS;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t e0 = (uint32_t)(((uint64_t)ne * tid) / nthr);
        uint32_t e1 = (uint32_t)(((uint64_t)ne * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        double *gl_r = (double *)ws;
        double *gl_i = gl_r + (size_t)nl * ww;
        double es_r[256], es_i[256], ep_r[256], ep_i[256];
        double al_r[256], al_i[256], be_r[256], be_i[256];
        double zm_r[256], zm_i[256], g_r[256], g_i[256];
        double t1_r[256], t1_i[256], t2_r[256], t2_i[256];
        double na_r[256], na_i[256], nb_r[256], nb_i[256];
        double sig_r[256], sig_i[256], gam_r[256], gam_i[256];
        double gcur_r[256], gcur_i[256], gpr_r[256], gpr_i[256];
        double vl_r[256], vl_i[256], vd_r[256], vd_i[256];
        for (size_t i = 0u; i < ww; i++) {
            vl_r[i] = v_l[2u * i]; vl_i[i] = v_l[2u * i + 1u];
        }

        for (uint32_t e = e0; e < e1; e++) {
            double ef = (double)en[e];
            for (size_t i = 0u; i < ww; i++) {
                es_r[i] = ep_r[i] = h0_l[2u * i];
                es_i[i] = ep_i[i] = h0_l[2u * i + 1u];
                al_r[i] = vl_r[i]; al_i[i] = vl_i[i];
            }
            for (uint32_t r = 0u; r < w; r++) {
                for (uint32_t c = 0u; c < w; c++) {
                    be_r[r * w + c] = vl_r[c * w + r];
                    be_i[r * w + c] = -vl_i[c * w + r];
                }
            }
            for (uint32_t it = 0u; it < max_it; it++) {
                for (uint32_t r = 0u; r < w; r++) {
                    for (uint32_t c = 0u; c < w; c++) {
                        size_t o = r * w + c;
                        zm_r[o] = (r == c ? ef : 0.0) - ep_r[o];
                        zm_i[o] = (r == c ? eta : 0.0) - ep_i[o];
                    }
                }
                if (!cvs_cmat_inv_d(w, zm_r, zm_i, g_r, g_i)) break;
                cvs_cmat_mul_d(w, al_r, al_i, g_r, g_i, t1_r, t1_i);
                cvs_cmat_mul_d(w, be_r, be_i, g_r, g_i, t2_r, t2_i);
                cvs_cmat_mul_d(w, t1_r, t1_i, al_r, al_i, na_r, na_i);
                cvs_cmat_mul_d(w, t2_r, t2_i, be_r, be_i, nb_r, nb_i);
                cvs_cmat_mul_d(w, t1_r, t1_i, be_r, be_i, zm_r, zm_i);
                for (size_t i = 0u; i < ww; i++) {
                    es_r[i] += zm_r[i]; es_i[i] += zm_i[i];
                    ep_r[i] += zm_r[i]; ep_i[i] += zm_i[i];
                }
                cvs_cmat_mul_d(w, t2_r, t2_i, al_r, al_i, zm_r, zm_i);
                double mx = 0.0;
                for (size_t i = 0u; i < ww; i++) {
                    ep_r[i] += zm_r[i]; ep_i[i] += zm_i[i];
                    al_r[i] = na_r[i]; al_i[i] = na_i[i];
                    be_r[i] = nb_r[i]; be_i[i] = nb_i[i];
                    double ma = cvs_hypot(al_r[i], al_i[i]), mb = cvs_hypot(be_r[i], be_i[i]);
                    if (ma > mx) mx = ma;
                    if (mb > mx) mx = mb;
                }
                if (mx <= tol) break;
            }
            for (uint32_t r = 0u; r < w; r++) {
                for (uint32_t c = 0u; c < w; c++) {
                    size_t o = r * w + c;
                    zm_r[o] = (r == c ? ef : 0.0) - es_r[o];
                    zm_i[o] = (r == c ? eta : 0.0) - es_i[o];
                }
            }
            cvs_cmat_inv_d(w, zm_r, zm_i, g_r, g_i);
            cvs_cmat_mul_d(w, vl_r, vl_i, g_r, g_i, t1_r, t1_i);
            cvs_cmat_mul_dag_b_d(w, t1_r, t1_i, vl_r, vl_i, sig_r, sig_i);
            for (uint32_t r = 0u; r < w; r++) {
                for (uint32_t c = 0u; c < w; c++) {
                    size_t ij = r * w + c, ji = c * w + r;
                    gam_r[ij] = -(sig_i[ij] + sig_i[ji]);
                    gam_i[ij] = (sig_r[ij] - sig_r[ji]);
                }
            }
            for (uint32_t l = 0u; l < nl; l++) {
                const float *hl = h_dev + (size_t)l * ww * 2u;
                for (uint32_t r = 0u; r < w; r++) {
                    for (uint32_t c = 0u; c < w; c++) {
                        size_t o = r * w + c;
                        double hr = hl[2u * o], hi = hl[2u * o + 1u];
                        if (r == c) hr += (double)dis[(e * nl + l) * w + r];
                        zm_r[o] = (r == c ? ef : 0.0) - hr;
                        zm_i[o] = (r == c ? eta : 0.0) - hi;
                        if (l == 0u) { zm_r[o] -= sig_r[o]; zm_i[o] -= sig_i[o]; }
                        if (l + 1u == nl) { zm_r[o] -= sig_r[o]; zm_i[o] -= sig_i[o]; }
                    }
                }
                if (l > 0u) {
                    const float *vl = v_dev + (size_t)(l - 1u) * ww * 2u;
                    for (size_t i = 0u; i < ww; i++) { vd_r[i] = vl[2u * i]; vd_i[i] = vl[2u * i + 1u]; }
                    cvs_cmat_mul_dag_a_d(w, vd_r, vd_i, gcur_r, gcur_i, t1_r, t1_i);
                    cvs_cmat_mul_d(w, t1_r, t1_i, vd_r, vd_i, t2_r, t2_i);
                    for (size_t i = 0u; i < ww; i++) { zm_r[i] -= t2_r[i]; zm_i[i] -= t2_i[i]; }
                }
                cvs_cmat_inv_d(w, zm_r, zm_i, gcur_r, gcur_i);
                memcpy(gl_r + (size_t)l * ww, gcur_r, ww * sizeof(double));
                memcpy(gl_i + (size_t)l * ww, gcur_i, ww * sizeof(double));
                if (l == 0u) {
                    memcpy(gpr_r, gcur_r, ww * sizeof(double));
                    memcpy(gpr_i, gcur_i, ww * sizeof(double));
                } else {
                    cvs_cmat_mul_dag_a_d(w, vd_r, vd_i, gpr_r, gpr_i, t1_r, t1_i);
                    cvs_cmat_mul_d(w, gcur_r, gcur_i, t1_r, t1_i, gpr_r, gpr_i);
                }
            }
            cvs_cmat_mul_d(w, gam_r, gam_i, gpr_r, gpr_i, t1_r, t1_i);
            cvs_cmat_mul_d(w, t1_r, t1_i, gam_r, gam_i, t2_r, t2_i);
            double tr = 0.0;
            for (size_t i = 0u; i < ww; i++) tr += t2_r[i] * gpr_r[i] + t2_i[i] * gpr_i[i];
            tr_out[e] = (float)tr;

            double im_tr = 0.0;
            for (uint32_t i = 0u; i < w; i++) im_tr += gcur_i[i * w + i];
            ld_out[(size_t)e * nl + (nl - 1u)] = (float)(-im_tr / CVS_PI);
            for (int ll = (int)nl - 2; ll >= 0; ll--) {
                uint32_t l = (uint32_t)ll;
                const double *grl = gl_r + (size_t)l * ww, *gil = gl_i + (size_t)l * ww;
                const float *vl = v_dev + (size_t)l * ww * 2u;
                for (size_t i = 0u; i < ww; i++) { vd_r[i] = vl[2u * i]; vd_i[i] = vl[2u * i + 1u]; }
                cvs_cmat_mul_d(w, grl, gil, vd_r, vd_i, t1_r, t1_i);
                cvs_cmat_mul_d(w, t1_r, t1_i, gcur_r, gcur_i, t2_r, t2_i);
                cvs_cmat_mul_dag_b_d(w, t2_r, t2_i, vd_r, vd_i, t1_r, t1_i);
                cvs_cmat_mul_d(w, t1_r, t1_i, grl, gil, gcur_r, gcur_i);
                for (size_t i = 0u; i < ww; i++) { gcur_r[i] += grl[i]; gcur_i[i] += gil[i]; }
                im_tr = 0.0;
                for (uint32_t i = 0u; i < w; i++) im_tr += gcur_i[i * w + i];
                ld_out[(size_t)e * nl + l] = (float)(-im_tr / CVS_PI);
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Pillar 5: Phonon (Accelerate $NEWLAPACK cheevd_ + 10C GCD & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static void cvs_phonon_run_10c(const cvs_state *s, int use_lapack,
                               float *om_out, float *th_out)
{
    const uint32_t nq = s->phonon_p.n_qpts;
    const uint32_t na = s->phonon_p.n_atoms;
    const uint32_t dof = s->phonon_p.dof;
    const uint32_t nm = na * dof;
    const uint32_t nr = s->phonon_p.n_rvecs;
    const uint32_t nt = s->phonon_p.n_temps;
    const size_t mm = (size_t)nm * nm;
    const float *qpts = (const float *)s->in0.contents;
    const float *rvecs = (const float *)s->in1.contents;
    const float *fc = (const float *)s->in2.contents;
    const float *masses = (const float *)s->in3.contents;
    const float *temps = (const float *)s->in4.contents;
    const double hbar = (double)s->phonon_p.hbar, kb = (double)s->phonon_p.k_b;
    const uint32_t nthr = CVS_CPU_THREADS;
    const __LAPACK_int n_i = (__LAPACK_int)nm;
    const __LAPACK_int lw = s->lap_lwork, lrw = s->lap_lrwork, liw = s->lap_liwork;

    double inv_smass[32], asr[1024];
    for (uint32_t a = 0u; a < na; a++) {
        double ism = 1.0 / sqrt((double)masses[a]);
        for (uint32_t d0 = 0u; d0 < dof; d0++) inv_smass[a * dof + d0] = ism;
    }
    memset(asr, 0, mm * sizeof(double));
    if (s->phonon_p.enforce_asr) {
        for (uint32_t a = 0u; a < na; a++) {
            double sblk[9] = {0};
            for (uint32_t r = 0u; r < nr; r++) {
                const float *fr = fc + (size_t)r * mm;
                for (uint32_t b = 0u; b < na; b++) {
                    for (uint32_t d1 = 0u; d1 < dof; d1++) {
                        uint32_t row = a * dof + d1;
                        for (uint32_t d2 = 0u; d2 < dof; d2++) {
                            sblk[d1 * dof + d2] += (double)fr[row * nm + (b * dof + d2)];
                        }
                    }
                }
            }
            for (uint32_t d1 = 0u; d1 < dof; d1++) {
                for (uint32_t d2 = 0u; d2 < dof; d2++) {
                    asr[(a * dof + d1) * nm + (a * dof + d2)] =
                        0.5 * (sblk[d1 * dof + d2] + sblk[d2 * dof + d1]);
                }
            }
        }
    }

    double *part_th = (double *)((uint8_t *)s->ws_base + nthr * s->ws_stride);
    memset(part_th, 0, (size_t)nthr * nt * 4u * sizeof(double));
    const double *inv_sm_p = inv_smass;
    const double *asr_p = asr;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t q0 = (uint32_t)(((uint64_t)nq * tid) / nthr);
        uint32_t q1 = (uint32_t)(((uint64_t)nq * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        __LAPACK_float_complex *lap_a = (__LAPACK_float_complex *)ws;
        __LAPACK_float_complex *lap_work = lap_a + mm;
        float *lap_rwork = (float *)(lap_work + lw);
        __LAPACK_int *lap_iwork = (__LAPACK_int *)(lap_rwork + lrw);
        double *th = part_th + tid * nt * 4u;
        double ar[1024], ai[1024], d[32];
        float wf[32];

        for (uint32_t q = q0; q < q1; q++) {
            double qx = qpts[3u * q], qy = qpts[3u * q + 1u], qz = qpts[3u * q + 2u];
            double dscale = 0.0;
            if (use_lapack) {
                for (uint32_t r0 = 0u; r0 < nm; r0++) {
                    for (uint32_t c0 = 0u; c0 < nm; c0++) {
                        lap_a[c0 * nm + r0] = -(float)asr_p[r0 * nm + c0];
                    }
                }
                for (uint32_t r = 0u; r < nr; r++) {
                    double ang = qx * rvecs[3u * r] + qy * rvecs[3u * r + 1u] + qz * rvecs[3u * r + 2u];
                    float ct = (float)cos(ang), sn = (float)sin(ang);
                    const float *fr = fc + (size_t)r * mm;
                    for (uint32_t r0 = 0u; r0 < nm; r0++) {
                        for (uint32_t c0 = 0u; c0 < nm; c0++) {
                            float fv = fr[r0 * nm + c0];
                            lap_a[c0 * nm + r0] += (fv * ct) + (fv * sn) * I;
                        }
                    }
                }
                for (uint32_t i = 0u; i < nm; i++) {
                    float wi = (float)inv_sm_p[i];
                    float dd = crealf(lap_a[i * nm + i]) * wi * wi;
                    lap_a[i * nm + i] = dd;
                    if (fabs((double)dd) > dscale) dscale = fabs((double)dd);
                    for (uint32_t j = i + 1u; j < nm; j++) {
                        float wij = wi * (float)inv_sm_p[j];
                        __LAPACK_float_complex u = lap_a[j * nm + i], l = lap_a[i * nm + j];
                        __LAPACK_float_complex sym = (0.5f * wij) * (u + conjf(l));
                        lap_a[j * nm + i] = sym;
                        lap_a[i * nm + j] = conjf(sym);
                        double mg = fabs((double)crealf(sym)) + fabs((double)cimagf(sym));
                        if (mg > dscale) dscale = mg;
                    }
                }
                __LAPACK_int info = 0;
                char jobz = 'N', uplo = 'U';
                cheevd_(&jobz, &uplo, &n_i, lap_a, &n_i, wf, lap_work, &lw,
                        lap_rwork, &lrw, lap_iwork, &liw, &info);
                for (uint32_t nu = 0u; nu < nm; nu++) d[nu] = (double)wf[nu];
            } else {
                for (size_t idx = 0u; idx < mm; idx++) { ar[idx] = -asr_p[idx]; ai[idx] = 0.0; }
                for (uint32_t r = 0u; r < nr; r++) {
                    double ang = qx * rvecs[3u * r] + qy * rvecs[3u * r + 1u] + qz * rvecs[3u * r + 2u];
                    double ct = cos(ang), sn = sin(ang);
                    const float *fr = fc + (size_t)r * mm;
                    for (size_t idx = 0u; idx < mm; idx++) {
                        ar[idx] += ct * (double)fr[idx];
                        ai[idx] += sn * (double)fr[idx];
                    }
                }
                for (uint32_t i = 0u; i < nm; i++) {
                    double wi = inv_sm_p[i];
                    ar[i * nm + i] *= wi * wi; ai[i * nm + i] = 0.0;
                    if (fabs(ar[i * nm + i]) > dscale) dscale = fabs(ar[i * nm + i]);
                    for (uint32_t j = i + 1u; j < nm; j++) {
                        double wij = wi * inv_sm_p[j];
                        double mr = 0.5 * wij * (ar[i * nm + j] + ar[j * nm + i]);
                        double mi = 0.5 * wij * (ai[i * nm + j] - ai[j * nm + i]);
                        ar[i * nm + j] = mr; ai[i * nm + j] = mi;
                        ar[j * nm + i] = mr; ai[j * nm + i] = -mi;
                        if (fabs(mr) + fabs(mi) > dscale) dscale = fabs(mr) + fabs(mi);
                    }
                }
                cvs_herm_eig_d(nm, ar, ai, d, NULL, NULL, 0);
            }
            double zthr = 1e-7 * (dscale > 1.0 ? dscale : 1.0);
            float *oo = om_out + (size_t)q * nm;
            for (uint32_t nu = 0u; nu < nm; nu++) {
                double lam = d[nu];
                double wv = (fabs(lam) <= zthr) ? 0.0 : (lam > 0.0 ? sqrt(lam) : -sqrt(-lam));
                oo[nu] = (float)wv;
                if (wv > 0.0) {
                    for (uint32_t t = 0u; t < nt; t++) {
                        double fm, sm, cvm, um;
                        cvs_phonon_bose(wv, hbar, kb, (double)temps[t], &fm, &sm, &cvm, &um);
                        th[4u * t + 0u] += fm; th[4u * t + 1u] += sm;
                        th[4u * t + 2u] += cvm; th[4u * t + 3u] += um;
                    }
                }
            }
        }
    });

    double inv_nq = 1.0 / (double)nq;
    for (uint32_t t = 0u; t < nt; t++) {
        double sf = 0.0, ss = 0.0, sc = 0.0, su = 0.0;
        for (uint32_t p = 0u; p < nthr; p++) {
            const double *pt = part_th + (size_t)p * nt * 4u + 4u * t;
            sf += pt[0]; ss += pt[1]; sc += pt[2]; su += pt[3];
        }
        th_out[4u * t + 0u] = (float)(sf * inv_nq);
        th_out[4u * t + 1u] = (float)(ss * inv_nq);
        th_out[4u * t + 2u] = (float)(sc * inv_nq);
        th_out[4u * t + 3u] = (float)(su * inv_nq);
    }
}

// ---------------------------------------------------------------------------
// Pillar 6: BdG (Accelerate $NEWLAPACK ssyevd_ + 10C GCD & Zero-Malloc GCD)
// ---------------------------------------------------------------------------

static inline double cvs_bdg_th(double e, double bz, double two_kbt, int zt)
{
    double e1 = e - bz, e2 = e + bz;
    if (zt) {
        double s1 = e1 > 0.0 ? 1.0 : (e1 < 0.0 ? -1.0 : 0.0);
        double s2 = e2 > 0.0 ? 1.0 : (e2 < 0.0 ? -1.0 : 0.0);
        return 0.5 * (s1 + s2);
    }
    double x1 = e1 / two_kbt, x2 = e2 / two_kbt;
    double t1 = fabs(x1) >= 20.0 ? (x1 > 0.0 ? 1.0 : -1.0) : tanh(x1);
    double t2 = fabs(x2) >= 20.0 ? (x2 > 0.0 ? 1.0 : -1.0) : tanh(x2);
    return 0.5 * (t1 + t2);
}

static void cvs_bdg_run_10c(const cvs_state *s, int use_lapack,
                            float *delta_out, float *evals_out, float *met_out)
{
    const uint32_t nb = s->bdg_p.n_sweeps;
    const uint32_t ns = s->bdg_p.n_sites;
    const uint32_t m = 2u * ns;
    const uint32_t max_it = s->bdg_p.max_iters;
    const uint32_t and_m = s->bdg_p.anderson_m;
    const double kb = (double)s->bdg_p.k_b;
    const double beta = (double)s->bdg_p.mix_beta;
    const double tol = (double)s->bdg_p.tol;
    const double dinit = (double)s->bdg_p.delta_init;
    const float *h0 = (const float *)s->in0.contents;
    const float *sweeps = (const float *)s->in1.contents;
    const uint32_t nthr = CVS_CPU_THREADS;
    const __LAPACK_int n_i = (__LAPACK_int)m;
    const __LAPACK_int lw = s->lap_lwork, liw = s->lap_liwork;

    dispatch_apply(nthr, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0),
                   ^(size_t tid) {
        uint32_t s0 = (uint32_t)(((uint64_t)nb * tid) / nthr);
        uint32_t s1 = (uint32_t)(((uint64_t)nb * (tid + 1u)) / nthr);
        uint8_t *ws = (uint8_t *)s->ws_base + tid * s->ws_stride;
        float *lap_a = (float *)ws;
        float *lap_work = lap_a + (size_t)m * m;
        __LAPACK_int *lap_iwork = (__LAPACK_int *)(lap_work + lw);
        double h_d[64 * 64], evals_d[64];
        float wf[64];
        double delta[32], f_delta[32], resid[32];
        double hx[5][32], hf[5][32], hr[5][32];

        for (uint32_t sw = s0; sw < s1; sw++) {
            double tk = sweeps[4u * sw + 0u], u_pair = sweeps[4u * sw + 1u];
            double mu = sweeps[4u * sw + 2u], bz = sweeps[4u * sw + 3u];
            int zt = (tk == 0.0);
            double two_kbt = 2.0 * kb * tk;
            for (uint32_t i = 0u; i < ns; i++) delta[i] = dinit;

            uint32_t hcnt = 0u, it_used = 0u;
            int conv = 0;
            double res_inf = 0.0;

            for (uint32_t it = 0u; it < max_it; it++) {
                it_used = it + 1u;
                if (use_lapack) {
                    memset(lap_a, 0, (size_t)m * m * sizeof(float));
                    for (uint32_t c = 0u; c < ns; c++) {
                        for (uint32_t r = 0u; r < ns; r++) {
                            float v = 0.5f * (h0[r * ns + c] + h0[c * ns + r]);
                            if (r == c) v -= (float)mu;
                            lap_a[c * m + r] = v;
                            lap_a[(c + ns) * m + (r + ns)] = -v;
                        }
                        lap_a[(c + ns) * m + c] = (float)delta[c];
                        lap_a[c * m + (c + ns)] = (float)delta[c];
                    }
                    __LAPACK_int info = 0;
                    char jobz = 'V', uplo = 'U';
                    ssyevd_(&jobz, &uplo, &n_i, lap_a, &n_i, wf, lap_work, &lw,
                            lap_iwork, &liw, &info);
                    for (uint32_t n = 0u; n < m; n++) evals_d[n] = (double)wf[n];
                } else {
                    memset(h_d, 0, (size_t)m * m * sizeof(double));
                    for (uint32_t r = 0u; r < ns; r++) {
                        for (uint32_t c = 0u; c < ns; c++) {
                            double v = 0.5 * ((double)h0[r * ns + c] + (double)h0[c * ns + r]);
                            if (r == c) v -= mu;
                            h_d[r * m + c] = v;
                            h_d[(r + ns) * m + (c + ns)] = -v;
                        }
                        h_d[r * m + (r + ns)] = delta[r];
                        h_d[(r + ns) * m + r] = delta[r];
                    }
                    cvs_sym_eig_d(m, h_d, evals_d);
                }

                res_inf = 0.0;
                for (uint32_t i = 0u; i < ns; i++) {
                    double acc = 0.0;
                    for (uint32_t n = 0u; n < m; n++) {
                        double u_ni = use_lapack ? (double)lap_a[n * m + i] : h_d[i * m + n];
                        double v_ni = use_lapack ? (double)lap_a[n * m + (i + ns)]
                                                 : h_d[(i + ns) * m + n];
                        acc += (u_ni * v_ni) * cvs_bdg_th(evals_d[n], bz, two_kbt, zt);
                    }
                    f_delta[i] = 0.5 * u_pair * acc;
                    resid[i] = f_delta[i] - delta[i];
                    if (fabs(resid[i]) > res_inf) res_inf = fabs(resid[i]);
                }
                if (res_inf <= tol) {
                    for (uint32_t i = 0u; i < ns; i++) delta[i] = f_delta[i];
                    conv = 1;
                    break;
                }
                if (it + 1u == max_it) {
                    for (uint32_t i = 0u; i < ns; i++) {
                        delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                    }
                    break;
                }
                // Anderson / DIIS update
                uint32_t cap = and_m + 1u;
                if (and_m == 0u) {
                    for (uint32_t i = 0u; i < ns; i++) {
                        delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                    }
                } else {
                    if (hcnt < cap) {
                        uint32_t id = hcnt++;
                        memcpy(hx[id], delta, ns * sizeof(double));
                        memcpy(hf[id], f_delta, ns * sizeof(double));
                        memcpy(hr[id], resid, ns * sizeof(double));
                    } else {
                        for (uint32_t h = 0u; h + 1u < cap; h++) {
                            memcpy(hx[h], hx[h + 1u], ns * sizeof(double));
                            memcpy(hf[h], hf[h + 1u], ns * sizeof(double));
                            memcpy(hr[h], hr[h + 1u], ns * sizeof(double));
                        }
                        memcpy(hx[cap - 1u], delta, ns * sizeof(double));
                        memcpy(hf[cap - 1u], f_delta, ns * sizeof(double));
                        memcpy(hr[cap - 1u], resid, ns * sizeof(double));
                    }
                    int used = 0;
                    if (hcnt >= 2u) {
                        double mat[6][6], rhs[6], sol[6];
                        memset(mat, 0, sizeof mat); memset(rhs, 0, sizeof rhs);
                        double tr_b = 0.0;
                        for (uint32_t a = 0u; a < hcnt; a++) {
                            for (uint32_t b = a; b < hcnt; b++) {
                                double dot = 0.0;
                                for (uint32_t i = 0u; i < ns; i++) dot += hr[a][i] * hr[b][i];
                                mat[a][b] = dot; mat[b][a] = dot;
                            }
                            tr_b += mat[a][a];
                            mat[a][hcnt] = -1.0; mat[hcnt][a] = 1.0;
                        }
                        double reg = 1e-8 * (tr_b / (double)hcnt) + 1e-18;
                        for (uint32_t a = 0u; a < hcnt; a++) mat[a][a] += reg;
                        rhs[hcnt] = 1.0;
                        if (cvs_solve_small_real_d(hcnt + 1u, mat, rhs, sol)) {
                            double sl1 = 0.0;
                            for (uint32_t a = 0u; a < hcnt; a++) sl1 += fabs(sol[a]);
                            double dbnd = 0.0; int all_pos = 1;
                            for (uint32_t i = 0u; i < ns; i++) {
                                if (fabs(delta[i]) > dbnd) dbnd = fabs(delta[i]);
                                if (fabs(f_delta[i]) > dbnd) dbnd = fabs(f_delta[i]);
                                if (!(delta[i] > 0.0 && f_delta[i] > 0.0)) all_pos = 0;
                            }
                            double lim = 10.0 * dbnd + 1.0;
                            double cand[32]; int ok = (sl1 <= 10.0);
                            for (uint32_t i = 0u; ok && i < ns; i++) {
                                double xb = 0.0, fb = 0.0;
                                for (uint32_t a = 0u; a < hcnt; a++) {
                                    xb += sol[a] * hx[a][i]; fb += sol[a] * hf[a][i];
                                }
                                cand[i] = (1.0 - beta) * xb + beta * fb;
                                if (!isfinite(cand[i]) || fabs(cand[i]) > lim ||
                                    (all_pos && cand[i] <= 0.0)) { ok = 0; break; }
                            }
                            if (ok) { memcpy(delta, cand, ns * sizeof(double)); used = 1; }
                        }
                    }
                    if (!used) {
                        for (uint32_t i = 0u; i < ns; i++) {
                            delta[i] = (1.0 - beta) * delta[i] + beta * f_delta[i];
                        }
                    }
                }
            }
            if (!conv) {
                if (use_lapack) {
                    memset(lap_a, 0, (size_t)m * m * sizeof(float));
                    for (uint32_t c = 0u; c < ns; c++) {
                        for (uint32_t r = 0u; r < ns; r++) {
                            float v = 0.5f * (h0[r * ns + c] + h0[c * ns + r]);
                            if (r == c) v -= (float)mu;
                            lap_a[c * m + r] = v;
                            lap_a[(c + ns) * m + (r + ns)] = -v;
                        }
                        lap_a[(c + ns) * m + c] = (float)delta[c];
                        lap_a[c * m + (c + ns)] = (float)delta[c];
                    }
                    __LAPACK_int info = 0; char jobz = 'N', uplo = 'U';
                    ssyevd_(&jobz, &uplo, &n_i, lap_a, &n_i, wf, lap_work, &lw,
                            lap_iwork, &liw, &info);
                    for (uint32_t n = 0u; n < m; n++) evals_d[n] = (double)wf[n];
                } else {
                    memset(h_d, 0, (size_t)m * m * sizeof(double));
                    for (uint32_t r = 0u; r < ns; r++) {
                        for (uint32_t c = 0u; c < ns; c++) {
                            double v = 0.5 * ((double)h0[r * ns + c] + (double)h0[c * ns + r]);
                            if (r == c) v -= mu;
                            h_d[r * m + c] = v;
                            h_d[(r + ns) * m + (c + ns)] = -v;
                        }
                        h_d[r * m + (r + ns)] = delta[r];
                        h_d[(r + ns) * m + r] = delta[r];
                    }
                    cvs_sym_eig_d(m, h_d, evals_d);
                }
            }
            double mean_abs = 0.0;
            for (uint32_t i = 0u; i < ns; i++) {
                delta_out[sw * ns + i] = (float)delta[i];
                mean_abs += fabs(delta[i]);
            }
            mean_abs /= (double)ns;
            for (uint32_t n = 0u; n < m; n++) evals_out[sw * m + n] = (float)evals_d[n];
            met_out[4u * sw + 0u] = (float)mean_abs;
            met_out[4u * sw + 1u] = (float)res_inf;
            met_out[4u * sw + 2u] = (float)it_used;
            met_out[4u * sw + 3u] = conv ? 1.0f : 0.0f;
        }
    });
}

// ---------------------------------------------------------------------------
// Dispatch Ours, Dispatch Base, Corrupt, Verify, Sample
// ---------------------------------------------------------------------------

static bm_status cvs_run_ours_once(const cvs_state *s)
{
    switch (s->kind) {
    case CVS_BANDS:
        return bm_gpu_condmat_bands_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->o0), cvs_buf(s->o1), cvs_null(), &s->bands_p, NULL);
    case CVS_CHERN:
        return bm_gpu_condmat_chern_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_null(),
            cvs_buf(s->o0), cvs_buf(s->o1), cvs_null(), &s->chern_p, NULL);
    case CVS_KPM:
        return bm_gpu_condmat_kpm_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_null(), cvs_buf(s->in4), cvs_buf(s->o0), cvs_buf(s->o1),
            cvs_null(), &s->kpm_p, NULL);
    case CVS_NEGF:
        return bm_gpu_condmat_negf_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->in5), cvs_buf(s->in6),
            cvs_buf(s->in7), cvs_buf(s->o0), cvs_buf(s->o1), cvs_null(),
            &s->negf_p, NULL);
    case CVS_PHONON:
        return bm_gpu_condmat_phonon_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_buf(s->in2),
            cvs_buf(s->in3), cvs_buf(s->in4), cvs_buf(s->o0), cvs_null(),
            cvs_buf(s->o1), &s->phonon_p, NULL);
    case CVS_BDG:
        return bm_gpu_condmat_bdg_f32(
            s->ctx, cvs_buf(s->in0), cvs_buf(s->in1), cvs_null(), cvs_null(),
            cvs_buf(s->o0), cvs_buf(s->o1), cvs_null(), cvs_buf(s->o2),
            &s->bdg_p, NULL);
    }
    return BM_ERR_ARG;
}

static bm_status cvs_run_base_once(const cvs_state *s, cvs_cand cand)
{
    float *b0 = (float *)s->b0.contents;
    float *b1 = s->b1 != nil ? (float *)s->b1.contents : NULL;
    float *b2 = s->b2 != nil ? (float *)s->b2.contents : NULL;

    switch (s->kind) {
    case CVS_BANDS:
        if (cand == CC_LAPACK_10C) cvs_bands_lapack_10c(s, b0, b1);
        else cvs_bands_gcd_10c(s, b0, b1);
        return BM_OK;
    case CVS_CHERN:
        cvs_chern_run_10c(s, cand == CC_LAPACK_10C, b0, b1);
        return BM_OK;
    case CVS_KPM:
        if (cand == CC_MPSG_EXL1 || cand == CC_MPSG_EXL0 ||
            cand == CC_MPSG_L1 || cand == CC_MPSG_L0) {
            return cvs_kpm_mps_run(s, cand, b0, b1);
        }
        cvs_kpm_cpu_10c(s, cand == CC_VDSP_10C, b0, b1);
        return BM_OK;
    case CVS_NEGF:
        if (cand == CC_LAPACK_10C) cvs_negf_lapack_10c(s, b0, b1);
        else cvs_negf_gcd_10c(s, b0, b1);
        return BM_OK;
    case CVS_PHONON:
        cvs_phonon_run_10c(s, cand == CC_LAPACK_10C, b0, b1);
        return BM_OK;
    case CVS_BDG:
        cvs_bdg_run_10c(s, cand == CC_LAPACK_10C, b0, b1, b2);
        return BM_OK;
    }
    return BM_ERR_ARG;
}

static void cvs_corrupt_side(cvs_state *s, int side)
{
    id<MTLBuffer> tgt = (side == VS_OURS) ? s->o0 : s->b0;
    if (tgt != nil) ((float *)tgt.contents)[0] = NAN;
}

static int cvs_verify_side(const cvs_state *s, int side, char *note, size_t nsz)
{
    const float *p0 = (const float *)((side == VS_OURS) ? s->o0.contents : s->b0.contents);
    const float *p1 = (side == VS_OURS)
                          ? (s->o1 != nil ? (const float *)s->o1.contents : NULL)
                          : (s->b1 != nil ? (const float *)s->b1.contents : NULL);
    const float *p2 = (side == VS_OURS)
                          ? (s->o2 != nil ? (const float *)s->o2.contents : NULL)
                          : (s->b2 != nil ? (const float *)s->b2.contents : NULL);

    if (!cvs_all_finite(p0, s->ref0_n) ||
        (s->ref1_n > 0u && !cvs_all_finite(p1, s->ref1_n)) ||
        (s->ref2_n > 0u && !cvs_all_finite(p2, s->ref2_n))) {
        snprintf(note, nsz, "non-finite output");
        return 0;
    }

    double e0 = 0.0, e1 = 0.0;
    int pass = 0;
    switch (s->kind) {
    case CVS_BANDS:
        e0 = cvs_max_abs(p0, s->ref0, s->ref0_n);
        e1 = cvs_rel_l2(p1, s->ref1, s->ref1_n);
        pass = (e0 < 5e-4 && e1 < 1e-3);
        snprintf(note, nsz, "%s (max_E=%.2e rel_v=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    case CVS_CHERN:
        e0 = cvs_max_abs(p0, s->ref0, s->ref0_n);
        e1 = cvs_rel_l2(p1, s->ref1, s->ref1_n);
        pass = (e0 < 5e-4 && e1 < 1e-3);
        snprintf(note, nsz, "%s (max_C=%.2e rel_F=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    case CVS_KPM:
        e0 = cvs_max_abs(p0, s->ref0, s->ref0_n);
        e1 = cvs_rel_l2(p1, s->ref1, s->ref1_n);
        pass = (e0 < 5e-4 && e1 < 1e-3);
        snprintf(note, nsz, "%s (max_mu=%.2e rel_dos=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    case CVS_NEGF:
        e0 = cvs_rel_l2(p0, s->ref0, s->ref0_n);
        e1 = cvs_rel_l2(p1, s->ref1, s->ref1_n);
        pass = (e0 < 1e-3 && e1 < 1e-3);
        snprintf(note, nsz, "%s (rel_T=%.2e rel_LDOS=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    case CVS_PHONON:
        e0 = cvs_max_abs(p0, s->ref0, s->ref0_n);
        e1 = cvs_rel_l2(p1, s->ref1, s->ref1_n);
        pass = (e0 < 5e-4 && e1 < 5e-4);
        snprintf(note, nsz, "%s (max_w=%.2e rel_th=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    case CVS_BDG:
        e0 = cvs_max_abs(p0, s->ref0, s->ref0_n);
        e1 = cvs_max_abs(p1, s->ref1, s->ref1_n);
        pass = (e0 < 5e-4 && e1 < 5e-4);
        snprintf(note, nsz, "%s (max_D=%.2e max_E=%.2e)", pass ? "pass" : "FAIL", e0, e1);
        return pass;
    }
    snprintf(note, nsz, "unknown kind");
    return 0;
}

static bm_status cvs_sample(void *raw, int side, uint32_t calls, uint64_t *ns)
{
    const cvs_state *s = (const cvs_state *)raw;
    const uint64_t t0 = bm_cpu_now_ns();
    bm_status st = BM_OK;
    for (uint32_t c = 0u; c < calls && st == BM_OK; c++) {
        st = (side == VS_OURS) ? cvs_run_ours_once(s)
                               : cvs_run_base_once(s, s->best_cand);
    }
    const uint64_t t1 = bm_cpu_now_ns();
    if (st != BM_OK) return st;
    *ns = t1 - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Prepare Entry Point
// ---------------------------------------------------------------------------

bm_status vs_condmat_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size)
{
    @autoreleasepool {
        if (request == NULL || pair == NULL || request->name == NULL) {
            snprintf(message, message_size, "invalid condmat vs request");
            return BM_ERR_ARG;
        }
        bm_status st = cvs_open_metal(message, message_size);
        if (st != BM_OK) return st;

        cvs_kind kind;
        int want_dims = 0;
        bm_condmat_mode our_mode = BM_CONDMAT_HETERO;
        if (strcmp(request->name, "condmat.hetero.bands.f32") == 0) {
            kind = CVS_BANDS; want_dims = 2; our_mode = BM_CONDMAT_HETERO;
        } else if (strcmp(request->name, "condmat.hetero.chern.f32") == 0) {
            kind = CVS_CHERN; want_dims = 2; our_mode = BM_CONDMAT_HETERO;
        } else if (strcmp(request->name, "gpu.condmat.kpm.f32") == 0) {
            kind = CVS_KPM; want_dims = 3; our_mode = BM_CONDMAT_GPU;
        } else if (strcmp(request->name, "condmat.hetero.negf.f32") == 0) {
            kind = CVS_NEGF; want_dims = 3; our_mode = BM_CONDMAT_HETERO;
        } else if (strcmp(request->name, "condmat.hetero.phonon.f32") == 0) {
            kind = CVS_PHONON; want_dims = 2; our_mode = BM_CONDMAT_HETERO;
        } else if (strcmp(request->name, "condmat.hetero.bdg.f32") == 0) {
            kind = CVS_BDG; want_dims = 3; our_mode = BM_CONDMAT_HETERO;
        } else {
            snprintf(message, message_size, "unknown condmat case '%s'", request->name);
            return BM_ERR_ARG;
        }

        if (request->dim_count != want_dims) {
            snprintf(message, message_size, "%s wants %d dimensions, got %d",
                     request->name, want_dims, request->dim_count);
            return BM_ERR_ARG;
        }
        for (int i = 0; i < want_dims; i++) {
            if (request->dims[i] == 0ull || request->dims[i] >= (uint64_t)UINT32_MAX) {
                snprintf(message, message_size, "%s dim[%d] out of uint32 range",
                         request->name, i);
                return BM_ERR_ARG;
            }
        }

        cvs_state *s = (cvs_state *)calloc(1u, sizeof *s);
        if (s == NULL) {
            snprintf(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        s->kind = kind;
        char cmsg[256] = "";
        st = bm_gpu_condmat_create((__bridge void *)g_cvs_dev,
                                   (__bridge void *)g_cvs_q, our_mode, &s->ctx,
                                   cmsg, sizeof cmsg);
        if (st != BM_OK) {
            snprintf(message, message_size, "condmat ctx create failed: %s", cmsg);
            cvs_release(s);
            return st;
        }

        uint64_t seed = 1912026ull ^ ((uint64_t)kind * 0x9E3779B9ull);
        cvs_cand cands[CVS_MAX_CANDS];
        int n_cands = 0;
        double bytes = 0.0, flops = 0.0;

        if (kind == CVS_BANDS) {
            uint32_t nk = (uint32_t)request->dims[0];
            uint32_t m = (uint32_t)request->dims[1];
            uint32_t nr = 7u;
            s->bands_p = bm_condmat_bands_params_default(nk, m, nr);
            if (bm_condmat_bands_params_check(&s->bands_p) != BM_OK) {
                snprintf(message, message_size, "bands dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bk = (uint64_t)nk * 3ull * sizeof(float);
            uint64_t br = (uint64_t)nr * 3ull * sizeof(float);
            uint64_t bh = (uint64_t)nr * m * m * 2ull * sizeof(float);
            uint64_t be = (uint64_t)nk * m * sizeof(float);
            uint64_t bv = (uint64_t)nk * m * 3ull * sizeof(float);
            if (bk + br + bh + 3ull * (be + bv) > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bands exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)bk);
            s->in1 = cvs_alloc_shared((size_t)br);
            s->in2 = cvs_alloc_shared((size_t)bh);
            s->o0 = cvs_alloc_shared((size_t)be);
            s->o1 = cvs_alloc_shared((size_t)bv);
            s->b0 = cvs_alloc_shared((size_t)be);
            s->b1 = cvs_alloc_shared((size_t)bv);
            s->ref0 = (float *)malloc((size_t)be);
            s->ref1 = (float *)malloc((size_t)bv);
            s->ref0_n = (size_t)nk * m;
            s->ref1_n = (size_t)nk * m * 3u;

            // Query optimal cheevd_ workspace sizes once
            __LAPACK_int n_i = (__LAPACK_int)m, q1 = -1, info = 0;
            __LAPACK_float_complex wq = 0; float rwq = 0; __LAPACK_int iwq = 0;
            char jobz = 'V', uplo = 'U';
            cheevd_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq, &q1, &rwq, &q1,
                    &iwq, &q1, &info);
            s->lap_lwork = ((__LAPACK_int)crealf(wq) > 64) ? (__LAPACK_int)crealf(wq) : 64;
            s->lap_lrwork = ((__LAPACK_int)rwq > 64) ? (__LAPACK_int)rwq : 64;
            s->lap_liwork = (iwq > 64) ? iwq : 64;
            size_t mm = (size_t)m * m;
            s->ws_stride = (4u * mm + (size_t)s->lap_lwork) * sizeof(__LAPACK_float_complex) +
                           (size_t)s->lap_lrwork * sizeof(float) +
                           (size_t)s->lap_liwork * sizeof(__LAPACK_int) + 64u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->o0 || !s->o1 || !s->b0 ||
                !s->b1 || !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }

            float *kp = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < nk * 3u; i++) {
                kp[i] = (float)(CVS_TWO_PI * (cvs_u01(&seed) - 0.5));
            }
            const float rv7[21] = {
                0, 0, 0,  1, 0, 0,  -1, 0, 0,  0, 1, 0,  0, -1, 0,  0, 0, 1,  0, 0, -1
            };
            memcpy(s->in1.contents, rv7, sizeof rv7);
            float *hr = (float *)s->in2.contents;
            memset(hr, 0, (size_t)bh);
            for (uint32_t i = 0u; i < m; i++) {
                hr[(i * m + i) * 2u] = -1.5f + (3.0f * (float)i) / (float)(m > 1u ? m - 1u : 1u);
                for (uint32_t j = i + 1u; j < m; j++) {
                    float re = (float)(0.25 * (cvs_u01(&seed) - 0.5));
                    float im = (float)(0.25 * (cvs_u01(&seed) - 0.5));
                    hr[(i * m + j) * 2u + 0u] = re; hr[(i * m + j) * 2u + 1u] = im;
                    hr[(j * m + i) * 2u + 0u] = re; hr[(j * m + i) * 2u + 1u] = -im;
                }
            }
            for (uint32_t p = 0u; p < 3u; p++) {
                float *hp = hr + (1u + 2u * p) * mm * 2u;
                float *hm = hr + (2u + 2u * p) * mm * 2u;
                for (uint32_t i = 0u; i < m; i++) {
                    for (uint32_t j = 0u; j < m; j++) {
                        float re = (i == j) ? -0.6f : (float)(0.18 * (cvs_u01(&seed) - 0.5));
                        float im = (i == j) ? 0.0f : (float)(0.12 * (cvs_u01(&seed) - 0.5));
                        hp[(i * m + j) * 2u + 0u] = re; hp[(i * m + j) * 2u + 1u] = im;
                        hm[(j * m + i) * 2u + 0u] = re; hm[(j * m + i) * 2u + 1u] = -im;
                    }
                }
            }
            cvs_bands_gcd_10c(s, s->ref0, s->ref1);
            cands[n_cands++] = CC_LAPACK_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(bk + br + bh + be + bv);
            flops = (double)nk * ((double)nr * 16.0 * (double)mm + 24.0 * (double)m * (double)mm);
        } else if (kind == CVS_CHERN) {
            uint32_t ns = (uint32_t)request->dims[0];
            uint32_t gn = (uint32_t)request->dims[1];
            uint32_t m = 4u, nr = 5u, nocc = 2u;
            s->chern_p = bm_condmat_chern_params_default(ns, gn, gn, m, nr, nocc);
            if (bm_condmat_chern_params_check(&s->chern_p) != BM_OK) {
                snprintf(message, message_size, "chern dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            size_t mm = (size_t)m * m;
            uint64_t br = (uint64_t)nr * 2ull * sizeof(float);
            uint64_t bh = (uint64_t)ns * nr * mm * 2ull * sizeof(float);
            uint64_t bc = (uint64_t)ns * sizeof(float);
            uint64_t bb = (uint64_t)ns * gn * gn * sizeof(float);
            if (br + bh + 3ull * (bc + bb) > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "chern exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)br);
            s->in1 = cvs_alloc_shared((size_t)bh);
            s->o0 = cvs_alloc_shared((size_t)bc);
            s->o1 = cvs_alloc_shared((size_t)bb);
            s->b0 = cvs_alloc_shared((size_t)bc);
            s->b1 = cvs_alloc_shared((size_t)bb);
            s->ref0 = (float *)malloc((size_t)bc);
            s->ref1 = (float *)malloc((size_t)bb);
            s->ref0_n = ns;
            s->ref1_n = (size_t)ns * gn * gn;

            __LAPACK_int n_i = (__LAPACK_int)m, q1 = -1, info = 0;
            __LAPACK_float_complex wq = 0; float rwq = 0; __LAPACK_int iwq = 0;
            char jobz = 'V', uplo = 'U';
            cheevd_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq, &q1, &rwq, &q1,
                    &iwq, &q1, &info);
            s->lap_lwork = ((__LAPACK_int)crealf(wq) > 64) ? (__LAPACK_int)crealf(wq) : 64;
            s->lap_lrwork = ((__LAPACK_int)rwq > 64) ? (__LAPACK_int)rwq : 64;
            s->lap_liwork = (iwq > 64) ? iwq : 64;
            size_t grid_n = (size_t)gn * gn;
            s->ws_stride = (grid_n * (2u * 2u * m + 4u) + 4u * (size_t)nr * gn) * sizeof(double) +
                           (mm + (size_t)s->lap_lwork) * sizeof(__LAPACK_float_complex) +
                           (size_t)s->lap_lrwork * sizeof(float) +
                           (size_t)s->lap_liwork * sizeof(__LAPACK_int) + 128u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->b0 || !s->b1 ||
                !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            const float rv5[10] = {0, 0,  1, 0,  -1, 0,  0, 1,  0, -1};
            memcpy(s->in0.contents, rv5, sizeof rv5);
            float *hr = (float *)s->in1.contents;
            memset(hr, 0, (size_t)bh);
            // Stacked 4-band QWZ sweeps across topological phases m in [-2.6, 2.6] avoiding gapless m in {-2, 0, 2}
            for (uint32_t sw = 0u; sw < ns; sw++) {
                float u = (float)sw / (float)(ns > 1u ? ns - 1u : 1u);
                float mv = -2.6f + 5.2f * u;
                if (fabsf(mv) < 0.25f) mv = mv >= 0.0f ? 0.35f : -0.35f;
                if (fabsf(fabsf(mv) - 2.0f) < 0.25f) mv += (mv > 0.0f ? 0.35f : -0.35f);
                float m2 = (sw & 1u) ? mv : -mv;
                float *dst = hr + (size_t)sw * nr * mm * 2u;
                const float ms[2] = {mv, m2};
                for (int blk = 0; blk < 2; blk++) {
                    int o = 2 * blk;
                    // r=0: m * sigma_z
                    dst[(0 * 16 + (o + 0) * 4 + (o + 0)) * 2 + 0] = ms[blk];
                    dst[(0 * 16 + (o + 1) * 4 + (o + 1)) * 2 + 0] = -ms[blk];
                    // r=1 (+x): 0.5*sigma_z - 0.5i*sigma_x
                    dst[(1 * 16 + (o + 0) * 4 + (o + 0)) * 2 + 0] = 0.5f;
                    dst[(1 * 16 + (o + 1) * 4 + (o + 1)) * 2 + 0] = -0.5f;
                    dst[(1 * 16 + (o + 0) * 4 + (o + 1)) * 2 + 1] = -0.5f;
                    dst[(1 * 16 + (o + 1) * 4 + (o + 0)) * 2 + 1] = -0.5f;
                    // r=2 (-x): 0.5*sigma_z + 0.5i*sigma_x
                    dst[(2 * 16 + (o + 0) * 4 + (o + 0)) * 2 + 0] = 0.5f;
                    dst[(2 * 16 + (o + 1) * 4 + (o + 1)) * 2 + 0] = -0.5f;
                    dst[(2 * 16 + (o + 0) * 4 + (o + 1)) * 2 + 1] = 0.5f;
                    dst[(2 * 16 + (o + 1) * 4 + (o + 0)) * 2 + 1] = 0.5f;
                    // r=3 (+y): 0.5*sigma_z - 0.5i*sigma_y
                    dst[(3 * 16 + (o + 0) * 4 + (o + 0)) * 2 + 0] = 0.5f;
                    dst[(3 * 16 + (o + 1) * 4 + (o + 1)) * 2 + 0] = -0.5f;
                    dst[(3 * 16 + (o + 0) * 4 + (o + 1)) * 2 + 0] = -0.5f;
                    dst[(3 * 16 + (o + 1) * 4 + (o + 0)) * 2 + 0] = 0.5f;
                    // r=4 (-y): 0.5*sigma_z + 0.5i*sigma_y
                    dst[(4 * 16 + (o + 0) * 4 + (o + 0)) * 2 + 0] = 0.5f;
                    dst[(4 * 16 + (o + 1) * 4 + (o + 1)) * 2 + 0] = -0.5f;
                    dst[(4 * 16 + (o + 0) * 4 + (o + 1)) * 2 + 0] = 0.5f;
                    dst[(4 * 16 + (o + 1) * 4 + (o + 0)) * 2 + 0] = -0.5f;
                }
                // Weak Hermitian inter-layer coupling (preserves gap & non-Abelian U(2))
                dst[(0 * 16 + 0 * 4 + 2) * 2 + 0] = 0.06f;
                dst[(0 * 16 + 2 * 4 + 0) * 2 + 0] = 0.06f;
                dst[(0 * 16 + 1 * 4 + 3) * 2 + 1] = 0.04f;
                dst[(0 * 16 + 3 * 4 + 1) * 2 + 1] = -0.04f;
            }
            cvs_chern_run_10c(s, 0, s->ref0, s->ref1);
            cands[n_cands++] = CC_LAPACK_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(br + bh + bc + bb);
            flops = (double)ns * (double)grid_n * (5.0 * 16.0 * 16.0 + 24.0 * 64.0 + 120.0);
        } else if (kind == CVS_KPM) {
            uint32_t n = (uint32_t)request->dims[0];
            uint32_t m = (uint32_t)request->dims[1];
            uint32_t r = (uint32_t)request->dims[2];
            uint32_t nnz = 5u * n;
            uint32_t ne = 128u;
            s->kpm_p = bm_condmat_kpm_params_default(n, nnz, m, r, ne, 4.6f, 0.0f, 19103ull);
            if (bm_condmat_kpm_params_check(&s->kpm_p) != BM_OK) {
                snprintf(message, message_size, "kpm dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t brp = (uint64_t)(n + 1u) * sizeof(uint32_t);
            uint64_t bci = (uint64_t)nnz * sizeof(uint32_t);
            uint64_t bva = (uint64_t)nnz * sizeof(float);
            uint64_t ben = (uint64_t)ne * sizeof(float);
            uint64_t bmo = (uint64_t)m * sizeof(float);
            uint64_t bdo = (uint64_t)ne * sizeof(float);
            uint64_t bwk = (uint64_t)n * r * sizeof(float);
            if (brp + bci + bva + ben + 3ull * (bmo + bdo) + 8ull * bwk > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "kpm exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)brp);
            s->in1 = cvs_alloc_shared((size_t)bci);
            s->in2 = cvs_alloc_shared((size_t)bva);
            s->in4 = cvs_alloc_shared((size_t)ben);
            s->o0 = cvs_alloc_shared((size_t)bmo);
            s->o1 = cvs_alloc_shared((size_t)bdo);
            s->b0 = cvs_alloc_shared((size_t)bmo);
            s->b1 = cvs_alloc_shared((size_t)bdo);
            s->ref0 = (float *)malloc((size_t)bmo);
            s->ref1 = (float *)malloc((size_t)bdo);
            s->ref0_n = m; s->ref1_n = ne;
            s->kpm_diag_scaled = (float *)malloc((size_t)n * sizeof(float));
            s->kpm_t0_host = (float *)malloc((size_t)bwk);
            s->kpm_work_a = (float *)malloc((size_t)bwk);
            s->kpm_work_b = (float *)malloc((size_t)bwk);
            s->kpm_g_damp = (double *)malloc((size_t)m * sizeof(double));
            if (!s->in0 || !s->in1 || !s->in2 || !s->in4 || !s->o0 || !s->o1 ||
                !s->b0 || !s->b1 || !s->ref0 || !s->ref1 || !s->kpm_diag_scaled ||
                !s->kpm_t0_host || !s->kpm_work_a || !s->kpm_work_b || !s->kpm_g_damp) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            uint32_t stride = (uint32_t)sqrt((double)n);
            if (stride < 2u) stride = 2u;
            if (stride >= n) stride = (n > 2u) ? (n - 1u) : 1u;
            s->kpm_stride = stride;
            uint32_t *rp = (uint32_t *)s->in0.contents;
            uint32_t *ci = (uint32_t *)s->in1.contents;
            float *va = (float *)s->in2.contents;
            for (uint32_t i = 0u; i < n; i++) {
                float d = (float)(0.7 * (cvs_u01(&seed) - 0.5));
                s->kpm_diag_scaled[i] = (d - s->kpm_p.e_center) / s->kpm_p.e_scale;
                rp[i] = 5u * i;
                ci[5u * i + 0u] = i;
                ci[5u * i + 1u] = (i + 1u < n) ? (i + 1u) : (i + 1u - n);
                ci[5u * i + 2u] = (i >= 1u) ? (i - 1u) : (i + n - 1u);
                ci[5u * i + 3u] = (i + stride < n) ? (i + stride) : (i + stride - n);
                ci[5u * i + 4u] = (i >= stride) ? (i - stride) : (i + n - stride);
                va[5u * i + 0u] = d;
                va[5u * i + 1u] = -1.0f;
                va[5u * i + 2u] = -1.0f;
                va[5u * i + 3u] = -1.0f;
                va[5u * i + 4u] = -1.0f;
            }
            rp[n] = nnz;
            float *en = (float *)s->in4.contents;
            for (uint32_t k = 0u; k < ne; k++) {
                en[k] = -4.2f + (8.4f * ((float)k + 0.5f)) / (float)ne;
            }
            uint32_t k0 = (uint32_t)(s->kpm_p.seed & 0xFFFFFFFFull);
            uint32_t k1 = (uint32_t)(s->kpm_p.seed >> 32);
            float inv_sn = (float)(1.0 / sqrt((double)n));
            for (uint32_t i = 0u; i < n; i++) {
                float *dst = s->kpm_t0_host + (size_t)i * r;
                for (uint32_t rb = 0u; rb < r; rb += 4u) {
                    uint32_t pr[4];
                    cvs_philox4x32_10(i, rb, 0u, CVS_PHILOX_TAG, k0, k1, pr);
                    uint32_t lim = (rb + 4u <= r) ? 4u : (r - rb);
                    for (uint32_t j = 0u; j < lim; j++) dst[rb + j] = (pr[j] & 1u) ? inv_sn : -inv_sn;
                }
            }
            cvs_kpm_damping(m, s->kpm_g_damp);
            cvs_kpm_cpu_10c(s, 0, s->ref0, s->ref1);
            if (cvs_build_mps_kpm(s)) {
                s->has_mps = 1;
                cands[n_cands++] = CC_MPSG_EXL1;
                cands[n_cands++] = CC_MPSG_EXL0;
                cands[n_cands++] = CC_MPSG_L1;
                cands[n_cands++] = CC_MPSG_L0;
            }
            cands[n_cands++] = CC_VDSP_10C;
            cands[n_cands++] = CC_GCD_10C;
            uint32_t nsteps = (m / 2u);
            bytes = (double)(brp + bci + bva + (uint64_t)nsteps * 3ull * bwk);
            flops = (double)nsteps * (double)r * (2.0 * (double)nnz + 8.0 * (double)n);
        } else if (kind == CVS_NEGF) {
            uint32_t ne = (uint32_t)request->dims[0];
            uint32_t w = (uint32_t)request->dims[1];
            uint32_t nl = (uint32_t)request->dims[2];
            s->negf_p = bm_condmat_negf_params_default(ne, w, nl, 1e-3f);
            s->negf_p.max_sr_iters = 40u;
            s->negf_p.sr_tol = 1e-6f;
            if (bm_condmat_negf_params_check(&s->negf_p) != BM_OK) {
                snprintf(message, message_size, "negf dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t ww2 = (uint64_t)w * w * 2ull;
            uint64_t ben = (uint64_t)ne * sizeof(float);
            uint64_t bmat = ww2 * sizeof(float);
            uint64_t bhd = (uint64_t)nl * bmat;
            uint64_t bvd = (uint64_t)(nl > 1u ? nl - 1u : 1u) * bmat;
            uint64_t bdi = (uint64_t)ne * nl * w * sizeof(float);
            uint64_t btr = (uint64_t)ne * sizeof(float);
            uint64_t bld = (uint64_t)ne * nl * sizeof(float);
            if (ben + 4ull * bmat + bhd + bvd + bdi + 3ull * (btr + bld) > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "negf exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)ben);
            s->in1 = cvs_alloc_shared((size_t)bmat);
            s->in2 = cvs_alloc_shared((size_t)bmat);
            s->in3 = s->in1; // identical leads
            s->in4 = s->in2;
            s->in5 = cvs_alloc_shared((size_t)bhd);
            s->in6 = cvs_alloc_shared((size_t)bvd);
            s->in7 = cvs_alloc_shared((size_t)bdi);
            s->o0 = cvs_alloc_shared((size_t)btr);
            s->o1 = cvs_alloc_shared((size_t)bld);
            s->b0 = cvs_alloc_shared((size_t)btr);
            s->b1 = cvs_alloc_shared((size_t)bld);
            s->ref0 = (float *)malloc((size_t)btr);
            s->ref1 = (float *)malloc((size_t)bld);
            s->ref0_n = ne; s->ref1_n = (size_t)ne * nl;
            s->ws_stride = (size_t)nl * w * w * 2u * sizeof(double) + 64u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in5 || !s->in6 || !s->in7 ||
                !s->o0 || !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            float *en = (float *)s->in0.contents;
            for (uint32_t k = 0u; k < ne; k++) {
                en[k] = -3.2f + (6.4f * ((float)k + 0.5f)) / (float)ne;
            }
            float *h0 = (float *)s->in1.contents, *v0 = (float *)s->in2.contents;
            memset(h0, 0, (size_t)bmat); memset(v0, 0, (size_t)bmat);
            for (uint32_t i = 0u; i < w; i++) {
                v0[(i * w + i) * 2u] = -1.0f;
                if (i + 1u < w) {
                    h0[(i * w + i + 1u) * 2u] = -1.0f;
                    h0[((i + 1u) * w + i) * 2u] = -1.0f;
                }
            }
            for (uint32_t l = 0u; l < nl; l++) memcpy((float *)s->in5.contents + l * ww2, h0, (size_t)bmat);
            for (uint32_t l = 0u; l + 1u < nl; l++) memcpy((float *)s->in6.contents + l * ww2, v0, (size_t)bmat);
            float *di = (float *)s->in7.contents;
            for (uint64_t i = 0u; i < (uint64_t)ne * nl * w; i++) {
                di[i] = (float)(0.25 * (cvs_u01(&seed) - 0.5));
            }
            cvs_negf_gcd_10c(s, s->ref0, s->ref1);
            cands[n_cands++] = CC_LAPACK_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(ben + 2ull * bmat + bhd + bvd + bdi + btr + bld);
            flops = (double)ne * (double)w * (double)w * (double)w * (12.0 * 50.0 + (double)nl * 40.0);
        } else if (kind == CVS_PHONON) {
            uint32_t nq = (uint32_t)request->dims[0];
            uint32_t nm = (uint32_t)request->dims[1];
            uint32_t dof = (nm % 3u == 0u) ? 3u : 1u;
            uint32_t na = nm / dof;
            uint32_t nr = 7u, nt = 8u;
            s->phonon_p = bm_condmat_phonon_params_default(nq, na, dof, nr, nt);
            if (bm_condmat_phonon_params_check(&s->phonon_p) != BM_OK) {
                snprintf(message, message_size, "phonon dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            size_t mm = (size_t)nm * nm;
            uint64_t bq = (uint64_t)nq * 3ull * sizeof(float);
            uint64_t br = (uint64_t)nr * 3ull * sizeof(float);
            uint64_t bf = (uint64_t)nr * mm * sizeof(float);
            uint64_t bm = (uint64_t)na * sizeof(float);
            uint64_t bt = (uint64_t)nt * sizeof(float);
            uint64_t bo = (uint64_t)nq * nm * sizeof(float);
            uint64_t bth = (uint64_t)nt * 4ull * sizeof(float);
            if (bq + br + bf + bm + bt + 3ull * (bo + bth) > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "phonon exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)bq);
            s->in1 = cvs_alloc_shared((size_t)br);
            s->in2 = cvs_alloc_shared((size_t)bf);
            s->in3 = cvs_alloc_shared((size_t)bm);
            s->in4 = cvs_alloc_shared((size_t)bt);
            s->o0 = cvs_alloc_shared((size_t)bo);
            s->o1 = cvs_alloc_shared((size_t)bth);
            s->b0 = cvs_alloc_shared((size_t)bo);
            s->b1 = cvs_alloc_shared((size_t)bth);
            s->ref0 = (float *)malloc((size_t)bo);
            s->ref1 = (float *)malloc((size_t)bth);
            s->ref0_n = (size_t)nq * nm; s->ref1_n = (size_t)nt * 4u;

            __LAPACK_int n_i = (__LAPACK_int)nm, q1 = -1, info = 0;
            __LAPACK_float_complex wq = 0; float rwq = 0; __LAPACK_int iwq = 0;
            char jobz = 'N', uplo = 'U';
            cheevd_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq, &q1, &rwq, &q1,
                    &iwq, &q1, &info);
            s->lap_lwork = ((__LAPACK_int)crealf(wq) > 64) ? (__LAPACK_int)crealf(wq) : 64;
            s->lap_lrwork = ((__LAPACK_int)rwq > 64) ? (__LAPACK_int)rwq : 64;
            s->lap_liwork = (iwq > 64) ? iwq : 64;
            s->ws_stride = (mm + (size_t)s->lap_lwork) * sizeof(__LAPACK_float_complex) +
                           (size_t)s->lap_lrwork * sizeof(float) +
                           (size_t)s->lap_liwork * sizeof(__LAPACK_int) + 64u;
            size_t part_th_bytes = (size_t)CVS_CPU_THREADS * nt * 4u * sizeof(double);
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride + part_th_bytes);
            if (!s->in0 || !s->in1 || !s->in2 || !s->in3 || !s->in4 || !s->o0 ||
                !s->o1 || !s->b0 || !s->b1 || !s->ref0 || !s->ref1 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            float *qp = (float *)s->in0.contents;
            for (uint32_t i = 0u; i < nq * 3u; i++) {
                qp[i] = (float)(0.08 + (CVS_TWO_PI - 0.16) * cvs_u01(&seed));
            }
            const float rv7[21] = {
                0, 0, 0,  1, 0, 0,  -1, 0, 0,  0, 1, 0,  0, -1, 0,  0, 0, 1,  0, 0, -1
            };
            memcpy(s->in1.contents, rv7, sizeof rv7);
            float *fc = (float *)s->in2.contents;
            memset(fc, 0, (size_t)bf);
            for (uint32_t i = 0u; i < nm; i++) {
                fc[i * nm + i] = 8.0f;
                uint32_t j = (i + dof) % nm;
                if (j != i) {
                    fc[i * nm + j] = -0.8f; fc[j * nm + i] = -0.8f;
                }
                for (uint32_t p = 0u; p < 3u; p++) {
                    float *fp = fc + (1u + 2u * p) * mm;
                    float *fm = fc + (2u + 2u * p) * mm;
                    fp[i * nm + j] = -0.7f;
                    fm[j * nm + i] = -0.7f;
                }
            }
            float *ms = (float *)s->in3.contents;
            for (uint32_t a = 0u; a < na; a++) ms[a] = 1.0f + 0.25f * (float)a;
            const float tv8[8] = {0.5f, 1.0f, 2.0f, 5.0f, 15.0f, 50.0f, 150.0f, 500.0f};
            memcpy(s->in4.contents, tv8, sizeof tv8);

            cvs_phonon_run_10c(s, 0, s->ref0, s->ref1);
            cands[n_cands++] = CC_LAPACK_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(bq + br + bf + bm + bt + bo + bth);
            flops = (double)nq * ((double)nr * 6.0 * (double)mm + 16.0 * (double)nm * (double)mm +
                                  (double)nm * (double)nt * 30.0);
        } else {
            // CVS_BDG: Sweeps x Sites x Iters
            uint32_t nb = (uint32_t)request->dims[0];
            uint32_t ns = (uint32_t)request->dims[1];
            uint32_t ni = (uint32_t)request->dims[2];
            uint32_t m = 2u * ns;
            s->bdg_p = bm_condmat_bdg_params_default(nb, ns, ni);
            s->bdg_p.tol = 1e-5f;
            s->bdg_p.anderson_m = 4u;
            if (bm_condmat_bdg_params_check(&s->bdg_p) != BM_OK) {
                snprintf(message, message_size, "bdg dims out of range");
                cvs_release(s); return BM_ERR_ARG;
            }
            uint64_t bh = (uint64_t)ns * ns * sizeof(float);
            uint64_t bsw = (uint64_t)nb * 4ull * sizeof(float);
            uint64_t bdo = (uint64_t)nb * ns * sizeof(float);
            uint64_t bev = (uint64_t)nb * m * sizeof(float);
            uint64_t bme = (uint64_t)nb * 4ull * sizeof(float);
            if (bh + bsw + 3ull * (bdo + bev + bme) > CVS_MAX_RAM_BYTES) {
                snprintf(message, message_size, "bdg exceeds 6 GiB cap");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            s->in0 = cvs_alloc_shared((size_t)bh);
            s->in1 = cvs_alloc_shared((size_t)bsw);
            s->o0 = cvs_alloc_shared((size_t)bdo);
            s->o1 = cvs_alloc_shared((size_t)bev);
            s->o2 = cvs_alloc_shared((size_t)bme);
            s->b0 = cvs_alloc_shared((size_t)bdo);
            s->b1 = cvs_alloc_shared((size_t)bev);
            s->b2 = cvs_alloc_shared((size_t)bme);
            s->ref0 = (float *)malloc((size_t)bdo);
            s->ref1 = (float *)malloc((size_t)bev);
            s->ref2 = (float *)malloc((size_t)bme);
            s->ref0_n = (size_t)nb * ns;
            s->ref1_n = (size_t)nb * m;
            s->ref2_n = (size_t)nb * 4u;

            __LAPACK_int n_i = (__LAPACK_int)m, q1 = -1, info = 0;
            float wq = 0; __LAPACK_int iwq = 0;
            char jobz = 'V', uplo = 'U';
            ssyevd_(&jobz, &uplo, &n_i, NULL, &n_i, NULL, &wq, &q1, &iwq, &q1, &info);
            s->lap_lwork = ((__LAPACK_int)wq > 128) ? (__LAPACK_int)wq : 128;
            s->lap_liwork = (iwq > 128) ? iwq : 128;
            s->ws_stride = ((size_t)m * m + (size_t)s->lap_lwork) * sizeof(float) +
                           (size_t)s->lap_liwork * sizeof(__LAPACK_int) + 64u;
            s->ws_base = malloc(CVS_CPU_THREADS * s->ws_stride);
            if (!s->in0 || !s->in1 || !s->o0 || !s->o1 || !s->o2 || !s->b0 ||
                !s->b1 || !s->b2 || !s->ref0 || !s->ref1 || !s->ref2 || !s->ws_base) {
                snprintf(message, message_size, "out of memory");
                cvs_release(s); return BM_ERR_MEMORY;
            }
            float *h0 = (float *)s->in0.contents;
            memset(h0, 0, (size_t)bh);
            for (uint32_t i = 0u; i < ns; i++) {
                h0[i * ns + ((i + 1u) % ns)] = -1.0f;
                h0[i * ns + ((i + ns - 1u) % ns)] = -1.0f;
            }
            float *sw = (float *)s->in1.contents;
            for (uint32_t i = 0u; i < nb; i++) {
                // Clean superconducting (T in [0.02, 0.08], U in [1.9, 2.4]) & normal (T in [0.35, 0.50])
                int normal = ((i & 7u) == 7u);
                sw[4u * i + 0u] = normal ? (0.35f + 0.15f * (float)(i % 5u) / 4.0f)
                                         : (0.02f + 0.06f * (float)(i % 7u) / 6.0f);
                sw[4u * i + 1u] = 1.9f + 0.5f * (float)((i / 8u) % 5u) / 4.0f;
                sw[4u * i + 2u] = -0.25f + 0.50f * (float)((i / 4u) % 5u) / 4.0f;
                sw[4u * i + 3u] = 0.0f;
            }
            cvs_bdg_run_10c(s, 0, s->ref0, s->ref1, s->ref2);
            cands[n_cands++] = CC_LAPACK_10C;
            cands[n_cands++] = CC_GCD_10C;
            bytes = (double)(bh + bsw + bdo + bev + bme);
            flops = (double)nb * 10.0 * (12.0 * (double)m * (double)m * (double)m);
        }

        // Run ours once, apply optional --corrupt ours, and verify
        st = cvs_run_ours_once(s);
        if (st != BM_OK) {
            snprintf(message, message_size, "ours failed: %s", bm_status_str(st));
            cvs_release(s); return st;
        }
        if (request->corrupt == VS_OURS) cvs_corrupt_side(s, VS_OURS);
        memset(pair, 0, sizeof *pair);
        pair->check_pass[VS_OURS] = cvs_verify_side(
            s, VS_OURS, pair->check[VS_OURS], sizeof pair->check[VS_OURS]);

        // Trial every Apple baseline candidate, pick fastest passing via shown_4g
        double best_shown = INFINITY;
        int best_idx = -1;
        char trials_buf[192] = "";
        size_t tpos = 0u;
        char last_cnote[160] = "none";

        for (int ci = 0; ci < n_cands; ci++) {
            cvs_cand c = cands[ci];
            bm_status cs = cvs_run_base_once(s, c);
            char cnote[160] = "";
            int cpass = (cs == BM_OK) && cvs_verify_side(s, VS_BASE, cnote, sizeof cnote);
            if (!cpass) {
                snprintf(last_cnote, sizeof last_cnote, "%s: st=%d %s",
                         cvs_cand_name(c), (int)cs, cnote);
            }
            double med = INFINITY;
            if (cpass) {
                uint64_t w0 = bm_cpu_now_ns();
                while (bm_cpu_now_ns() - w0 < CVS_TRIAL_WARM_NS) {
                    if (cvs_run_base_once(s, c) != BM_OK) { cpass = 0; break; }
                    if (bm_cpu_now_ns() - w0 > 50000000ull) break;
                }
            }
            if (cpass) {
                double ts[CVS_TRIAL_SAMPLES];
                for (int r = 0; r < CVS_TRIAL_SAMPLES; r++) {
                    uint64_t t0 = bm_cpu_now_ns();
                    cs = cvs_run_base_once(s, c);
                    uint64_t t1 = bm_cpu_now_ns();
                    if (cs != BM_OK) { cpass = 0; break; }
                    ts[r] = (double)(t1 - t0);
                }
                if (cpass) {
                    qsort(ts, CVS_TRIAL_SAMPLES, sizeof(double), cvs_cmp_double);
                    med = ts[CVS_TRIAL_SAMPLES / 2];
                }
            }
            char entry[48];
            if (cpass && isfinite(med)) {
                snprintf(entry, sizeof entry, "%s=%.4g", cvs_cand_name(c), med);
                double sh = cvs_shown_4g(med);
                if (sh < best_shown) { best_shown = sh; best_idx = ci; }
            } else {
                snprintf(entry, sizeof entry, "%s=inf", cvs_cand_name(c));
            }
            if (tpos + strlen(entry) + 2u < sizeof trials_buf) {
                if (tpos > 0u) trials_buf[tpos++] = ' ';
                memcpy(trials_buf + tpos, entry, strlen(entry) + 1u);
                tpos += strlen(entry);
            }
        }

        if (best_idx < 0) {
            snprintf(message, message_size,
                     "all base candidates failed verification (%s)", last_cnote);
            cvs_release(s); return BM_ERR_MISMATCH;
        }
        s->best_cand = cands[best_idx];
        st = cvs_run_base_once(s, s->best_cand);
        if (st != BM_OK) {
            snprintf(message, message_size, "best base candidate failed: %s",
                     bm_status_str(st));
            cvs_release(s); return st;
        }
        if (request->corrupt == VS_BASE) cvs_corrupt_side(s, VS_BASE);
        pair->check_pass[VS_BASE] = cvs_verify_side(
            s, VS_BASE, pair->check[VS_BASE], sizeof pair->check[VS_BASE]);

        // Honest 3-call settle after verify (4 total calls <= 4 cap for --cold)
        for (int w = 0; w < 3; w++) (void)cvs_run_ours_once(s);

        pair->state = s;
        pair->sample = cvs_sample;
        pair->release = cvs_release;
        pair->bytes = bytes;
        pair->flops = flops;
        pair->calls = 1u;
        snprintf(pair->base_call, sizeof pair->base_call, "%s",
                 cvs_cand_name(s->best_cand));
        snprintf(pair->trials, sizeof pair->trials, "%s", trials_buf);
        return BM_OK;
    }
}
