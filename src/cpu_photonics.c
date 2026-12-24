// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/photonics.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational integrated photonics and fiber
// optics engine across multilayer TMM/scattering stacks, 2D FDFD waveguide
// eigenmodes, Pade(1,1) Crank-Nicolson BPM, split-step Fourier GNLSE, 2D
// photonic-crystal PWE bands, and silicon PIC Clements MZI + microring + Kerr
// TCMT circuits. Emits zero SVE instructions and contains zero Apple compute
// framework calls.

#define PHOTONICS_HIDDEN __attribute__((visibility("hidden")))

#define PH_ST_NONFINITE 1u
#define PH_ST_RANGE 2u
#define PH_ST_MEMORY 4u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status, Overlap & Norm Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_ph_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ph_pcores = 1u;

static void detect_ph_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_PHOTONICS_MAX_THREADS) cores = BM_PHOTONICS_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ph_pcores = cores;
}

PHOTONICS_HIDDEN uint32_t bm_photonics_pcores(void)
{
    pthread_once(&g_ph_pcores_once, detect_ph_pcores);
    return g_ph_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_photonics_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

static inline void st_or_atomic(_Atomic uint32_t *st, uint32_t bits)
{
    atomic_fetch_or_explicit(st, bits, memory_order_relaxed);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PH_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int valid_pos_f32(float x)
{
    return isfinite(x) && x >= 1.17549435e-38f && isfinite(1.0f / x);
}

static inline int valid_pos_prod_f32(float a, float b)
{
    float p = a * b;
    return isfinite(p) && p >= 1.17549435e-38f && isfinite(1.0f / p);
}

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < alen;
    return (ua - ub) < blen;
}

typedef struct ph_ptr_range {
    const void *ptr;
    size_t len;
} ph_ptr_range;

static int check_ptr_overlaps(const ph_ptr_range *outs, size_t n_outs,
                              const ph_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, outs[j].ptr,
                                   outs[j].len)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, ins[j].ptr,
                                   ins[j].len)) {
                return 1;
            }
        }
    }
    return 0;
}

static void ssq_add_d(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0 || !isfinite(av)) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
        return;
    }
    if (av > *sc) {
        double r = *sc / av;
        *ss = (*ss) * r * r + 1.0;
        *sc = av;
    } else {
        double r = av / *sc;
        *ss += r * r;
    }
}

static void ssq_merge_d(double *sc, double *ss, double sc1, double ss1)
{
    if (sc1 == 0.0) return;
    if (*sc == 0.0) {
        *sc = sc1;
        *ss = ss1;
        return;
    }
    if (*sc >= sc1) {
        double r = sc1 / *sc;
        *ss += ss1 * r * r;
    } else {
        double r = *sc / sc1;
        *ss = (*ss) * r * r + ss1;
        *sc = sc1;
    }
}

// NEON finite check (strictly pre-checks NaN/Inf before any vminq/vmaxq).
static inline uint32_t neon_check_finite_arr(const float *a, size_t n)
{
    size_t i = 0u;
    float32x4_t v_inf = vdupq_n_f32(INFINITY);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(a + i);
        uint32x4_t not_nan = vceqq_f32(vx, vx);
        uint32x4_t not_inf = vcltq_f32(vabsq_f32(vx), v_inf);
        uint32x4_t ok = vandq_u32(not_nan, not_inf);
        if (vminvq_u32(ok) == 0u) return PH_ST_NONFINITE;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return PH_ST_NONFINITE;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Complex Double Helpers
// ---------------------------------------------------------------------------

typedef struct c64 {
    double re;
    double im;
} c64;

static inline c64 c_make(double r, double i) { return (c64){r, i}; }
static inline c64 c_add(c64 a, c64 b) { return (c64){a.re + b.re, a.im + b.im}; }
static inline c64 c_sub(c64 a, c64 b) { return (c64){a.re - b.re, a.im - b.im}; }
static inline c64 c_neg(c64 a) { return (c64){-a.re, -a.im}; }
static inline c64 c_conj(c64 a) { return (c64){a.re, -a.im}; }
static inline c64 c_scale(c64 a, double s) { return (c64){a.re * s, a.im * s}; }

static inline c64 c_mul(c64 a, c64 b)
{
    return (c64){a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

static inline c64 c_div(c64 a, c64 b)
{
    double br = fabs(b.re), bi = fabs(b.im);
    if (br >= bi) {
        if (br == 0.0) return (c64){0.0, 0.0};
        double t = b.im / b.re;
        double d = b.re + b.im * t;
        return (c64){(a.re + a.im * t) / d, (a.im - a.re * t) / d};
    } else {
        double t = b.re / b.im;
        double d = b.im + b.re * t;
        return (c64){(a.re * t + a.im) / d, (a.im * t - a.re) / d};
    }
}

static inline double c_abs2(c64 a) { return a.re * a.re + a.im * a.im; }
static inline double c_abs(c64 a) { return hypot(a.re, a.im); }

// Physical branch sqrt(u + i*v) with Im >= 0 (and Re >= 0 when Im == 0).
static inline c64 c_sqrt_phys(double u, double v)
{
    double r = hypot(u, v);
    if (r == 0.0) return (c64){0.0, 0.0};
    double a, b;
    if (u >= 0.0) {
        a = sqrt(0.5 * (r + u));
        b = (a > 0.0) ? (0.5 * v / a) : 0.0;
    } else {
        b = sqrt(0.5 * (r - u));
        a = (b > 0.0) ? (0.5 * v / b) : 0.0;
    }
    if (b < 0.0) {
        a = -a;
        b = -b;
    }
    if (b == 0.0 && a < 0.0) a = -a;
    return (c64){a, b};
}

// ---------------------------------------------------------------------------
// Real Symmetric Tridiagonal QR (tred2 + tql2, Double Precision)
// ---------------------------------------------------------------------------

static void sym_tred2(double *z, double *d, double *e, uint32_t n, int want_vec)
{
    for (uint32_t j = 0u; j < n; j++) d[j] = z[(size_t)(n - 1u) * n + j];
    for (int i = (int)n - 1; i > 0; i--) {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; k++) scale += fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; j++) {
                d[j] = z[(size_t)(i - 1) * n + (size_t)j];
                if (want_vec) {
                    z[(size_t)i * n + (size_t)j] = 0.0;
                    z[(size_t)j * n + (size_t)i] = 0.0;
                }
            }
        } else {
            for (int k = 0; k < i; k++) {
                d[k] /= scale;
                h += d[k] * d[k];
            }
            double f = d[i - 1];
            double g = f > 0.0 ? -sqrt(h) : sqrt(h);
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; j++) e[j] = 0.0;
            for (int j = 0; j < i; j++) {
                f = d[j];
                if (want_vec) z[(size_t)j * n + (size_t)i] = f;
                g = e[j] + z[(size_t)j * n + (size_t)j] * f;
                for (int k = j + 1; k < i; k++) {
                    g += z[(size_t)k * n + (size_t)j] * d[k];
                    e[k] += z[(size_t)k * n + (size_t)j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; j++) {
                e[j] /= h;
                f += e[j] * d[j];
            }
            double hh = f / (h + h);
            for (int j = 0; j < i; j++) e[j] -= hh * d[j];
            for (int j = 0; j < i; j++) {
                f = d[j];
                g = e[j];
                for (int k = j; k < i; k++) {
                    z[(size_t)k * n + (size_t)j] -= f * e[k] + g * d[k];
                }
                d[j] = z[(size_t)(i - 1) * n + (size_t)j];
                if (want_vec) z[(size_t)i * n + (size_t)j] = 0.0;
            }
        }
        d[i] = h;
    }
    if (want_vec) {
        for (uint32_t i = 0u; i < n - 1u; i++) {
            z[(size_t)(n - 1u) * n + i] = z[(size_t)i * n + i];
            z[(size_t)i * n + i] = 1.0;
            double h = d[i + 1u];
            if (h != 0.0) {
                for (uint32_t k = 0u; k <= i; k++) {
                    d[k] = z[(size_t)k * n + (i + 1u)] / h;
                }
                for (uint32_t j = 0u; j <= i; j++) {
                    double g = 0.0;
                    for (uint32_t k = 0u; k <= i; k++) {
                        g += z[(size_t)k * n + (i + 1u)] *
                             z[(size_t)k * n + j];
                    }
                    for (uint32_t k = 0u; k <= i; k++) {
                        z[(size_t)k * n + j] -= g * d[k];
                    }
                }
            }
            for (uint32_t k = 0u; k <= i; k++) {
                z[(size_t)k * n + (i + 1u)] = 0.0;
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            d[j] = z[(size_t)(n - 1u) * n + j];
            z[(size_t)(n - 1u) * n + j] = 0.0;
        }
        z[(size_t)(n - 1u) * n + (n - 1u)] = 1.0;
    } else {
        for (uint32_t j = 0u; j < n; j++) {
            d[j] = z[(size_t)j * n + j];
        }
    }
    e[0] = 0.0;
}

// Implicit Wilkinson-shift symmetric tridiagonal QR.
// If q_real != NULL, updates real eigenvectors (n x n, cols are eigenvectors).
// If q_cplx != NULL, updates complex eigenvectors (n x n, cols are eigenvectors).
static void sym_tql2(double *d, double *e, double *q_real, c64 *q_cplx,
                     uint32_t n)
{
    for (uint32_t i = 1u; i < n; i++) e[i - 1u] = e[i];
    e[n - 1u] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = 2.2204460492503131e-16;
    for (uint32_t l = 0u; l < n; l++) {
        tst1 = fmax(tst1, fabs(d[l]) + fabs(e[l]));
        uint32_t m = l;
        while (m < n) {
            if (fabs(e[m]) <= eps * tst1) break;
            m++;
        }
        if (m > l) {
            uint32_t iter = 0u;
            do {
                iter++;
                if (iter > 120u) break;
                double g = d[l];
                double p = (d[l + 1u] - g) / (2.0 * e[l]);
                double r = hypot(p, 1.0);
                if (p < 0.0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1u] = e[l] * (p + r);
                double dl1 = d[l + 1u];
                double h = g - d[l];
                for (uint32_t i = l + 2u; i < n; i++) d[i] -= h;
                f += h;

                p = d[m];
                double c = 1.0, c2 = 1.0, c3 = 1.0;
                double el1 = e[l + 1u], s = 0.0, s2 = 0.0;
                for (int i = (int)m - 1; i >= (int)l; i--) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    if (q_real != NULL) {
                        for (uint32_t k = 0u; k < n; k++) {
                            double q1 = q_real[(size_t)k * n + (size_t)(i + 1)];
                            double q0 = q_real[(size_t)k * n + (size_t)i];
                            q_real[(size_t)k * n + (size_t)(i + 1)] =
                                s * q0 + c * q1;
                            q_real[(size_t)k * n + (size_t)i] =
                                c * q0 - s * q1;
                        }
                    } else if (q_cplx != NULL) {
                        for (uint32_t k = 0u; k < n; k++) {
                            c64 q1 = q_cplx[(size_t)k * n + (size_t)(i + 1)];
                            c64 q0 = q_cplx[(size_t)k * n + (size_t)i];
                            q_cplx[(size_t)k * n + (size_t)(i + 1)] = (c64){
                                s * q0.re + c * q1.re, s * q0.im + c * q1.im};
                            q_cplx[(size_t)k * n + (size_t)i] = (c64){
                                c * q0.re - s * q1.re, c * q0.im - s * q1.im};
                        }
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (fabs(e[l]) > eps * tst1);
        }
        d[l] += f;
        e[l] = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Parameter Validators (Strict ARG -> NONFINITE -> RANGE Precedence)
// ---------------------------------------------------------------------------

bm_status bm_photonics_tmm_params_check(const bm_photonics_tmm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_PHOTONICS_TMM_FLAG_SHARED_STACK |
                      BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->n_sweeps == 0u || p->n_sweeps > BM_PHOTONICS_TMM_MAX_SWEEPS ||
        p->n_layers > BM_PHOTONICS_TMM_MAX_LAYERS ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->n_sub) || !isfinite(p->k_sub)) return BM_ERR_NONFINITE;
    if (!valid_pos_f32(p->n_sub) || p->k_sub < 0.0f) return BM_ERR_RANGE;
    // Guard N_sub^2 overflow in float32
    float n2 = p->n_sub * p->n_sub;
    float k2 = p->k_sub * p->k_sub;
    if (!isfinite(n2) || !isfinite(k2) || !isfinite(n2 + k2) ||
        !(n2 + k2 > 0.0f) || !isfinite(1.0f / (n2 + k2))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_photonics_mode_params_check(const bm_photonics_mode_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_PHOTONICS_MODE_FLAG_NEUMANN_X |
                      BM_PHOTONICS_MODE_FLAG_NEUMANN_Y |
                      BM_PHOTONICS_MODE_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->pol != BM_PHOTONICS_MODE_TE && p->pol != BM_PHOTONICS_MODE_TM_X &&
        p->pol != BM_PHOTONICS_MODE_TM_Y) {
        return BM_ERR_ARG;
    }
    if (p->nx < BM_PHOTONICS_MODE_MIN_NX || p->nx > BM_PHOTONICS_MODE_MAX_N ||
        p->ny == 0u || p->ny > BM_PHOTONICS_MODE_MAX_N || p->n_modes == 0u ||
        p->n_modes > BM_PHOTONICS_MODE_MAX_MODES ||
        p->max_iters > BM_PHOTONICS_MODE_MAX_ITERS ||
        p->cg_iters > BM_PHOTONICS_MODE_MAX_CG ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t nn = (uint64_t)p->nx * (uint64_t)p->ny;
    if (nn < 2ull * (uint64_t)p->n_modes + 4ull) return BM_ERR_ARG;
    uint32_t min_dim = (p->ny > 1u && p->ny < p->nx) ? p->ny : p->nx;
    if (p->pml_layers > min_dim / 4u) return BM_ERR_ARG;

    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->wavelength) ||
        !isfinite(p->n_core_thresh) || !isfinite(p->pml_sigma) ||
        !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dx) || !valid_pos_f32(p->dy) ||
        !valid_pos_f32(p->wavelength) || p->n_core_thresh < 0.0f ||
        p->pml_sigma < 0.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->n_core_thresh > 0.0f && !valid_pos_f32(p->n_core_thresh)) {
        return BM_ERR_RANGE;
    }
    float inv_dx2 = (float)(1.0 / ((double)p->dx * (double)p->dx));
    float inv_dy2 = (float)(1.0 / ((double)p->dy * (double)p->dy));
    double k0_d = (2.0 * M_PI) / (double)p->wavelength;
    float k0_f = (float)k0_d;
    float k0_2 = (float)(k0_d * k0_d);
    if (!valid_pos_f32(inv_dx2) || !valid_pos_f32(inv_dy2) ||
        !valid_pos_f32(k0_f) || !valid_pos_f32(k0_2) ||
        !valid_pos_prod_f32(p->dx, p->dy)) {
        return BM_ERR_RANGE;
    }
    if (p->pml_layers > 0u && p->pml_sigma > 0.0f) {
        float ps2 = p->pml_sigma * p->pml_sigma;
        if (!isfinite(ps2)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_photonics_bpm_params_check(const bm_photonics_bpm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_PHOTONICS_BPM_FLAG_Z_INVARIANT |
                      BM_PHOTONICS_BPM_FLAG_SHARED_INDEX)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->pade_order > 1u) return BM_ERR_ARG;
    if (p->bc != BM_PHOTONICS_BPM_BC_DIRICHLET &&
        p->bc != BM_PHOTONICS_BPM_BC_TBC && p->bc != BM_PHOTONICS_BPM_BC_PML) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->batch > BM_PHOTONICS_BPM_MAX_BATCH ||
        p->nx < BM_PHOTONICS_BPM_MIN_NX || p->nx > BM_PHOTONICS_BPM_MAX_NX ||
        p->n_steps == 0u || p->n_steps > BM_PHOTONICS_BPM_MAX_STEPS ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->pml_cells > p->nx / 4u) return BM_ERR_ARG;

    if (!isfinite(p->dx) || !isfinite(p->dz) || !isfinite(p->wavelength) ||
        !isfinite(p->n_ref) || !isfinite(p->pml_sigma)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dx) || !valid_pos_f32(p->dz) ||
        !valid_pos_f32(p->wavelength) || !valid_pos_f32(p->n_ref) ||
        p->pml_sigma < 0.0f) {
        return BM_ERR_RANGE;
    }
    double k0 = (2.0 * M_PI) / (double)p->wavelength;
    double b0 = k0 * (double)p->n_ref;
    double inv_dx2 = 1.0 / ((double)p->dx * (double)p->dx);
    double xi_im = (double)p->dz / (4.0 * b0);
    double xi_re = p->pade_order ? (1.0 / (4.0 * b0 * b0)) : 0.0;
    if (!valid_pos_f32((float)k0) || !valid_pos_f32((float)(k0 * k0)) ||
        !valid_pos_f32((float)b0) || !valid_pos_f32((float)inv_dx2) ||
        !valid_pos_f32((float)xi_im) ||
        !valid_pos_f32((float)(xi_im * inv_dx2)) ||
        !valid_pos_f32((float)(p->n_ref * p->n_ref))) {
        return BM_ERR_RANGE;
    }
    if (p->pade_order != 0u &&
        (!valid_pos_f32((float)xi_re) ||
         !valid_pos_f32((float)(xi_re * inv_dx2)))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_photonics_nlse_params_check(const bm_photonics_nlse_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->batch > BM_PHOTONICS_NLSE_MAX_BATCH ||
        p->n_fft < BM_PHOTONICS_NLSE_MIN_NFFT ||
        p->n_fft > BM_PHOTONICS_NLSE_MAX_NFFT || !is_pow2_u32(p->n_fft) ||
        p->n_steps == 0u || p->n_steps > BM_PHOTONICS_NLSE_MAX_STEPS ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->dz) || !isfinite(p->raman_tau1) ||
        !isfinite(p->raman_tau2)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dt) || !valid_pos_f32(p->dz) ||
        p->raman_tau1 < 0.0f || p->raman_tau2 < 0.0f) {
        return BM_ERR_RANGE;
    }
    float t1 = p->raman_tau1 == 0.0f ? 12.2e-15f : p->raman_tau1;
    float t2 = p->raman_tau2 == 0.0f ? 32.0e-15f : p->raman_tau2;
    if (!valid_pos_f32(t1) || !valid_pos_f32(t2)) return BM_ERR_RANGE;
    double dw = (2.0 * M_PI) / ((double)p->n_fft * (double)p->dt);
    double w_max = 0.5 * (double)p->n_fft * dw;
    if (!valid_pos_f32((float)dw) || !valid_pos_f32((float)w_max) ||
        !isfinite((float)((double)p->n_fft * (double)p->dt))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_photonics_pwe_params_check(const bm_photonics_pwe_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_PHOTONICS_PWE_FLAG_REAL_SYM) != 0u) return BM_ERR_ARG;
    if (p->pol != BM_PHOTONICS_PWE_TE && p->pol != BM_PHOTONICS_PWE_TM) {
        return BM_ERR_ARG;
    }
    if (p->n_kpts == 0u || p->n_kpts > BM_PHOTONICS_PWE_MAX_KPTS ||
        p->n_pw < BM_PHOTONICS_PWE_MIN_NPW ||
        p->n_pw > BM_PHOTONICS_PWE_MAX_NPW || p->n_bands > p->n_pw ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->lattice_a)) return BM_ERR_NONFINITE;
    if (!valid_pos_f32(p->lattice_a)) return BM_ERR_RANGE;
    float inv_2pi_a = (float)((double)p->lattice_a / (2.0 * M_PI));
    if (!valid_pos_f32(inv_2pi_a)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_photonics_circuit_params_check(
    const bm_photonics_circuit_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH |
                      BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS |
                      BM_PHOTONICS_CIRCUIT_FLAG_CASCADE_RINGS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->kind != BM_PHOTONICS_CIRCUIT_RING &&
        p->kind != BM_PHOTONICS_CIRCUIT_MZI &&
        p->kind != BM_PHOTONICS_CIRCUIT_KERR_TCMT &&
        p->kind != BM_PHOTONICS_CIRCUIT_MZI_RING) {
        return BM_ERR_ARG;
    }
    uint32_t min_p = (p->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                      p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING)
                         ? 2u
                         : BM_PHOTONICS_CIRCUIT_MIN_PORTS;
    if (p->n_sweeps == 0u || p->n_sweeps > BM_PHOTONICS_CIRCUIT_MAX_SWEEPS ||
        p->n_ports < min_p || p->n_ports > BM_PHOTONICS_CIRCUIT_MAX_PORTS ||
        p->threads > BM_PHOTONICS_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
        if (p->n_steps == 0u || p->n_steps > BM_PHOTONICS_CIRCUIT_MAX_STEPS) {
            return BM_ERR_ARG;
        }
    } else if (p->n_steps > BM_PHOTONICS_CIRCUIT_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->lambda_ref)) return BM_ERR_NONFINITE;
    if (p->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
        if (!valid_pos_f32(p->dt) || p->lambda_ref < 0.0f) return BM_ERR_RANGE;
    } else if (p->kind == BM_PHOTONICS_CIRCUIT_MZI ||
               p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) {
        if (p->dt < 0.0f || !valid_pos_f32(p->lambda_ref)) return BM_ERR_RANGE;
    } else {
        if (p->dt < 0.0f || p->lambda_ref < 0.0f) return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Multilayer Optical TMM / Redheffer S-Matrix Engine
// ---------------------------------------------------------------------------

typedef struct tmm_job {
    const float *sweep_in;
    const float *layer_nk_in;
    const float *layer_d_in;
    float *rta_out;
    float *amp_out;
    float *gd_out;
    const bm_photonics_tmm_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_parts;
    int want_stats;
    _Atomic uint32_t st;
    double tot[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
} tmm_job;

static void tmm_worker(void *ctx, uint32_t idx)
{
    tmm_job *j = (tmm_job *)ctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * idx) / j->n_parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / j->n_parts);
    const bm_photonics_tmm_params *p = j->p;
    uint32_t L = p->n_layers;
    int shared_nk = (p->flags & BM_PHOTONICS_TMM_FLAG_SHARED_STACK) != 0u;
    int per_d = (p->flags & BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK) != 0u;
    double n_sub = (double)p->n_sub, k_sub = (double)p->k_sub;
    c64 N_sub = c_make(n_sub, k_sub);
    c64 N_sub2 = c_mul(N_sub, N_sub);
    uint32_t local_st = 0u;

    // Validate sweep and per-sweep layer inputs strictly (NONFINITE > RANGE)
    for (uint32_t b = s0; b < s1; b++) {
        const float *sw = j->sweep_in + (size_t)b * 4u;
        if (!isfinite(sw[0]) || !isfinite(sw[1]) || !isfinite(sw[2]) ||
            !isfinite(sw[3])) {
            local_st |= PH_ST_NONFINITE;
            continue;
        }
        float lam = sw[0], th = sw[1], pol = sw[2], n0 = sw[3];
        if (!valid_pos_f32(lam) || !valid_pos_f32(n0) || th < 0.0f ||
            th >= (float)(0.5 * M_PI) - 1e-6f ||
            (pol != 0.0f && pol != 1.0f)) {
            local_st |= PH_ST_RANGE;
        } else {
            double k_vac = (2.0 * M_PI) / (double)lam;
            float n0_2 = n0 * n0;
            if (!valid_pos_f32((float)k_vac) || !isfinite(n0_2) ||
                !(n0_2 >= 1.17549435e-38f) || !isfinite(1.0f / n0_2)) {
                local_st |= PH_ST_RANGE;
            }
        }
        if (L > 0u && !shared_nk) {
            const float *nk = j->layer_nk_in + (size_t)b * L * 2u;
            uint32_t nf = neon_check_finite_arr(nk, (size_t)L * 2u);
            if (nf != 0u) {
                local_st |= nf;
            } else {
                for (uint32_t l = 0u; l < L; l++) {
                    float nl = nk[l * 2u], kl = nk[l * 2u + 1u];
                    float m2 = nl * nl + kl * kl;
                    if (!valid_pos_f32(nl) || kl < 0.0f || !isfinite(m2) ||
                        !(m2 >= 1.17549435e-38f) || !isfinite(1.0f / m2)) {
                        local_st |= PH_ST_RANGE;
                    }
                }
            }
        }
        if (L > 0u && per_d) {
            const float *dd = j->layer_d_in + (size_t)b * L;
            uint32_t nf = neon_check_finite_arr(dd, (size_t)L);
            if (nf != 0u) {
                local_st |= nf;
            } else {
                for (uint32_t l = 0u; l < L; l++) {
                    if (dd[l] < 0.0f) local_st |= PH_ST_RANGE;
                }
            }
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&j->st, local_st);
        return;
    }
    if (atomic_load_explicit(&j->st, memory_order_relaxed) != 0u) return;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    int want_gd = j->gd_out != NULL;

    for (uint32_t b = s0; b < s1; b++) {
        const float *sw = j->sweep_in + (size_t)b * 4u;
        double lam = (double)sw[0];
        double th = (double)sw[1];
        int is_tm = (sw[2] != 0.0f);
        double n0 = (double)sw[3];
        double k_vac = (2.0 * M_PI) / lam;
        double sin_th = sin(th), cos_th = cos(th);
        double alpha = n0 * sin_th;
        double alpha2 = alpha * alpha;
        double y0 = is_tm ? (cos_th / n0) : (n0 * cos_th);
        c64 Y_prev = c_make(y0, 0.0);

        const float *nk_base =
            L > 0u ? (shared_nk ? j->layer_nk_in
                                : j->layer_nk_in + (size_t)b * L * 2u)
                   : NULL;
        const float *d_base =
            L > 0u ? (per_d ? j->layer_d_in + (size_t)b * L : j->layer_d_in)
                   : NULL;

        // Compute substrate admittance
        c64 nz_sub = c_sqrt_phys(N_sub2.re - alpha2, N_sub2.im);
        c64 Y_sub = is_tm ? c_div(nz_sub, N_sub2) : nz_sub;

        c64 s11, s12, s21, s22;
        c64 ds11 = {0.0, 0.0}, ds12 = {0.0, 0.0};
        c64 ds21 = {0.0, 0.0}, ds22 = {0.0, 0.0};

        if (L == 0u) {
            c64 num = c_sub(Y_prev, Y_sub);
            c64 den = c_add(Y_prev, Y_sub);
            if (c_abs2(den) == 0.0) {
                s11 = c_make(0.0, 0.0);
                s21 = c_make(1.0, 0.0);
            } else {
                s11 = c_div(num, den);
                s21 = c_div(c_scale(Y_prev, 2.0), den);
            }
            s12 = c_make(0.0, 0.0);
            s22 = c_make(0.0, 0.0);
        } else {
            // Interface 0 -> 1
            double n1 = (double)nk_base[0], k1 = (double)nk_base[1];
            c64 N1 = c_make(n1, k1);
            c64 N1_2 = c_mul(N1, N1);
            c64 nz_cur = c_sqrt_phys(N1_2.re - alpha2, N1_2.im);
            c64 Y_cur = is_tm ? c_div(nz_cur, N1_2) : nz_cur;

            c64 den0 = c_add(Y_prev, Y_cur);
            if (c_abs2(den0) == 0.0) {
                s11 = c_make(0.0, 0.0);
                s21 = c_make(1.0, 0.0);
                s12 = c_make(1.0, 0.0);
                s22 = c_make(0.0, 0.0);
            } else {
                s11 = c_div(c_sub(Y_prev, Y_cur), den0);
                s21 = c_add(c_make(1.0, 0.0), s11);
                s12 = c_sub(c_make(1.0, 0.0), s11);
                s22 = c_neg(s11);
            }

            for (uint32_t l = 0u; l < L; l++) {
                double dj = (double)d_base[l];
                // Phase factor p = exp(i * k_vac * nz_cur * dj)
                // Im(nz_cur) >= 0 => |p| = exp(-k_vac * Im(nz_cur) * dj) <= 1
                double ph_re = k_vac * nz_cur.re * dj;
                if (!isfinite((float)ph_re)) {
                    st_or_atomic(&j->st, PH_ST_NONFINITE);
                    return;
                }
                double ph_im = k_vac * nz_cur.im * dj;
                double att = ph_im > 700.0 ? 0.0 : exp(-ph_im);
                c64 pj = c_make(att * cos(ph_re), att * sin(ph_re));
                c64 pj2 = c_mul(pj, pj);

                if (want_gd) {
                    // dp/dk_vac = i * nz_cur * dj * pj
                    c64 inz_d = c_make(-nz_cur.im * dj, nz_cur.re * dj);
                    c64 dpj = c_mul(inz_d, pj);
                    c64 two_p_dp = c_scale(c_mul(pj, dpj), 2.0);
                    ds21 = c_add(c_mul(pj, ds21), c_mul(dpj, s21));
                    ds12 = c_add(c_mul(pj, ds12), c_mul(dpj, s12));
                    ds22 = c_add(c_mul(pj2, ds22), c_mul(two_p_dp, s22));
                }
                s21 = c_mul(pj, s21);
                s12 = c_mul(pj, s12);
                s22 = c_mul(pj2, s22);

                // Next medium admittance
                c64 Y_next;
                c64 nz_next = {0.0, 0.0};
                if (l + 1u < L) {
                    double nn = (double)nk_base[(l + 1u) * 2u];
                    double kn = (double)nk_base[(l + 1u) * 2u + 1u];
                    c64 Nn = c_make(nn, kn);
                    c64 Nn2 = c_mul(Nn, Nn);
                    nz_next = c_sqrt_phys(Nn2.re - alpha2, Nn2.im);
                    Y_next = is_tm ? c_div(nz_next, Nn2) : nz_next;
                } else {
                    Y_next = Y_sub;
                }

                c64 den_i = c_add(Y_cur, Y_next);
                c64 rij = (c_abs2(den_i) == 0.0)
                              ? c_make(0.0, 0.0)
                              : c_div(c_sub(Y_cur, Y_next), den_i);
                c64 tf = c_add(c_make(1.0, 0.0), rij);
                c64 tb = c_sub(c_make(1.0, 0.0), rij);

                c64 denom = c_sub(c_make(1.0, 0.0), c_mul(s22, rij));
                c64 D = (c_abs2(denom) > 1e-300) ? c_div(c_make(1.0, 0.0), denom)
                                                 : c_make(0.0, 0.0);
                c64 D_s21 = c_mul(D, s21);
                c64 s12_D = c_mul(s12, D);

                if (want_gd) {
                    c64 D2 = c_mul(D, D);
                    c64 dD = c_mul(c_mul(D2, rij), ds22);
                    c64 term = c_add(
                        c_add(c_mul(ds12, D_s21),
                              c_mul(c_mul(s12, dD), s21)),
                        c_mul(s12_D, ds21));
                    ds11 = c_add(ds11, c_mul(rij, term));
                    ds21 = c_mul(tf, c_add(c_mul(dD, s21), c_mul(D, ds21)));
                    ds12 = c_mul(tb, c_add(c_mul(ds12, D), c_mul(s12, dD)));
                    ds22 = c_mul(c_mul(tf, tb), c_mul(D2, ds22));
                }

                s11 = c_add(s11, c_mul(c_mul(s12_D, rij), s21));
                s21 = c_mul(tf, D_s21);
                s12 = c_mul(s12_D, tb);
                s22 = c_add(c_neg(rij), c_mul(c_mul(tf, c_mul(s22, D)), tb));

                Y_cur = Y_next;
                nz_cur = nz_next;
            }
        }

        double R = c_abs2(s11);
        double T = (y0 > 0.0 && Y_sub.re > 0.0)
                       ? ((Y_sub.re / y0) * c_abs2(s21))
                       : 0.0;
        double A = 1.0 - R - T;
        double ph_r = atan2(s11.im, s11.re);
        if (!isfinite(R) || !isfinite(T) || !isfinite(A) || !isfinite(ph_r)) {
            st_or_atomic(&j->st, PH_ST_NONFINITE);
            return;
        }

        float *ro = j->rta_out + (size_t)b * 4u;
        ro[0] = (float)R;
        ro[1] = (float)T;
        ro[2] = (float)A;
        ro[3] = (float)ph_r;

        if (j->amp_out != NULL) {
            float *ao = j->amp_out + (size_t)b * 4u;
            ao[0] = (float)s11.re;
            ao[1] = (float)s11.im;
            ao[2] = (float)s21.re;
            ao[3] = (float)s21.im;
        }
        if (want_gd) {
            double gd_r = (R > 1e-30) ? c_div(ds11, s11).im : 0.0;
            double t2 = c_abs2(s21);
            double gd_t = (t2 > 1e-30) ? c_div(ds21, s21).im : 0.0;
            if (!isfinite(gd_r) || !isfinite(gd_t)) {
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            float *go = j->gd_out + (size_t)b * 2u;
            go[0] = (float)gd_r;
            go[1] = (float)gd_t;
        }
        if (j->want_stats) {
            for (int q = 0; q < 4; q++) {
                double v = (double)ro[q];
                tot += v;
                double av = fabs(v);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, v);
            }
        }
    }
    j->tot[idx] = tot;
    j->sc[idx] = sc;
    j->ss[idx] = ss;
    j->pk[idx] = pk;
}

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_tmm_range(
    const float *sweep_in, const float *layer_nk_in, const float *layer_d_in,
    float *rta_out, float *amp_out, float *group_delay_out,
    const bm_photonics_tmm_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t L = params->n_layers;
    int shared_nk = (params->flags & BM_PHOTONICS_TMM_FLAG_SHARED_STACK) != 0u;
    int per_d = (params->flags & BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK) != 0u;

    // Validate shared stack arrays once with strict NONFINITE > RANGE
    uint32_t sh_st = 0u;
    if (L > 0u && shared_nk) {
        sh_st |= neon_check_finite_arr(layer_nk_in, (size_t)L * 2u);
        if (sh_st == 0u) {
            for (uint32_t l = 0u; l < L; l++) {
                float nl = layer_nk_in[l * 2u], kl = layer_nk_in[l * 2u + 1u];
                float m2 = nl * nl + kl * kl;
                if (!valid_pos_f32(nl) || kl < 0.0f || !isfinite(m2) ||
                    !(m2 >= 1.17549435e-38f) || !isfinite(1.0f / m2)) {
                    sh_st |= PH_ST_RANGE;
                }
            }
        }
    }
    if (L > 0u && !per_d) {
        uint32_t nf = neon_check_finite_arr(layer_d_in, (size_t)L);
        sh_st |= nf;
        if (nf == 0u) {
            for (uint32_t l = 0u; l < L; l++) {
                if (layer_d_in[l] < 0.0f) sh_st |= PH_ST_RANGE;
            }
        }
    }
    if ((sh_st & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 32u);
    tmm_job job;
    memset(&job, 0, sizeof job);
    job.sweep_in = sweep_in;
    job.layer_nk_in = layer_nk_in;
    job.layer_d_in = layer_d_in;
    job.rta_out = rta_out;
    job.amp_out = amp_out;
    job.gd_out = group_delay_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.st, sh_st);

    if (n_parts <= 1u) {
        tmm_worker(&job, 0u);
    } else {
        bm_sme_pool_run(tmm_worker, &job, n_parts);
    }
    bm_status st = flags_to_status(atomic_load_explicit(&job.st, memory_order_relaxed));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            tot += job.tot[i];
            if (job.pk[i] > pk) pk = job.pk[i];
            ssq_merge_d(&sc, &ss, job.sc[i], job.ss[i]);
        }
        *tot_out = tot;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_photonics_tmm_f32(
    const float *sweep_in, const float *layer_nk_in, const float *layer_d_in,
    float *rta_out, float *amp_out, float *group_delay_out,
    const bm_photonics_tmm_params *params, bm_photonics_info *info)
{
    bm_status st = bm_photonics_tmm_params_check(params);
    if (st != BM_OK) return st;
    if (sweep_in == NULL || rta_out == NULL) return BM_ERR_ARG;
    uint32_t B = params->n_sweeps, L = params->n_layers;
    if (L > 0u && (layer_nk_in == NULL || layer_d_in == NULL)) {
        return BM_ERR_ARG;
    }
    int shared_nk = (params->flags & BM_PHOTONICS_TMM_FLAG_SHARED_STACK) != 0u;
    int per_d = (params->flags & BM_PHOTONICS_TMM_FLAG_PER_SWEEP_THICK) != 0u;
    size_t nk_len = L > 0u ? (shared_nk ? 1u : (size_t)B) * L * 8u : 0u;
    size_t d_len = L > 0u ? (per_d ? (size_t)B : 1u) * L * 4u : 0u;

    const ph_ptr_range outs[] = {
        {rta_out, (size_t)B * 16u},
        {amp_out, amp_out ? (size_t)B * 16u : 0u},
        {group_delay_out, group_delay_out ? (size_t)B * 8u : 0u},
    };
    const ph_ptr_range ins[] = {
        {sweep_in, (size_t)B * 16u},
        {layer_nk_in, nk_len},
        {layer_d_in, d_len},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_photonics_cpu_tmm_range(
        sweep_in, layer_nk_in, layer_d_in, rta_out, amp_out, group_delay_out,
        params, 0u, B, info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * 4.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: 2D Semi-Vectorial FDFD Waveguide Eigenmode Solver
// ---------------------------------------------------------------------------

typedef struct mode_op_ctx {
    const double *eps;
    const double *n_arr;
    const double *pml_diag;
    const double *x_in;
    double *y_out;
    uint32_t nx, ny, P;
    uint32_t flags;
    bm_photonics_mode_pol pol;
    double inv_dx2, inv_dy2, k0_2, sigma;
    int shifted; // 0: y = A x, 1: y = (sigma I - A) x
    uint32_t n_parts;
} mode_op_ctx;

static void mode_apply_worker(void *vctx, uint32_t idx)
{
    mode_op_ctx *c = (mode_op_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, P = c->P;
    size_t nn = (size_t)nx * ny;
    uint32_t y0 = (uint32_t)(((uint64_t)ny * idx) / c->n_parts);
    uint32_t y1 = (uint32_t)(((uint64_t)ny * (idx + 1u)) / c->n_parts);
    int neu_x = (c->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_X) != 0u;
    int neu_y = (c->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_Y) != 0u;
    double idx2 = c->inv_dx2, idy2 = c->inv_dy2, k0_2 = c->k0_2;
    double sig = c->sigma;
    int shifted = c->shifted;
    bm_photonics_mode_pol pol = c->pol;
    const double *eps = c->eps;
    const double *na = c->n_arr;
    const double *pm = c->pml_diag;

    for (uint32_t iy = y0; iy < y1; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            size_t id = (size_t)iy * nx + ix;
            double ec = eps[id], nc = na[id];
            double cL = 0.0, cR = 0.0, cD = 0.0, cU = 0.0;
            double diag = k0_2 * ec - pm[id];

            // X neighbors
            if (pol == BM_PHOTONICS_MODE_TM_X) {
                if (ix > 0u) {
                    double eL = 0.5 * (ec + eps[id - 1u]);
                    cL = (nc * na[id - 1u]) * idx2 / eL;
                    diag -= (ec / eL) * idx2;
                } else if (!neu_x) {
                    diag -= idx2;
                }
                if (ix + 1u < nx) {
                    double eR = 0.5 * (ec + eps[id + 1u]);
                    cR = (nc * na[id + 1u]) * idx2 / eR;
                    diag -= (ec / eR) * idx2;
                } else if (!neu_x) {
                    diag -= idx2;
                }
            } else {
                if (ix > 0u) { cL = idx2; diag -= idx2; }
                else if (!neu_x) { diag -= idx2; }
                if (ix + 1u < nx) { cR = idx2; diag -= idx2; }
                else if (!neu_x) { diag -= idx2; }
            }

            // Y neighbors (skipped cleanly when ny == 1)
            if (ny > 1u) {
                if (pol == BM_PHOTONICS_MODE_TM_Y) {
                    if (iy > 0u) {
                        double eD = 0.5 * (ec + eps[id - nx]);
                        cD = (nc * na[id - nx]) * idy2 / eD;
                        diag -= (ec / eD) * idy2;
                    } else if (!neu_y) {
                        diag -= idy2;
                    }
                    if (iy + 1u < ny) {
                        double eU = 0.5 * (ec + eps[id + nx]);
                        cU = (nc * na[id + nx]) * idy2 / eU;
                        diag -= (ec / eU) * idy2;
                    } else if (!neu_y) {
                        diag -= idy2;
                    }
                } else {
                    if (iy > 0u) { cD = idy2; diag -= idy2; }
                    else if (!neu_y) { diag -= idy2; }
                    if (iy + 1u < ny) { cU = idy2; diag -= idy2; }
                    else if (!neu_y) { diag -= idy2; }
                }
            }

            for (uint32_t m = 0u; m < P; m++) {
                const double *xm = c->x_in + (size_t)m * nn;
                double acc = diag * xm[id];
                if (ix > 0u) acc += cL * xm[id - 1u];
                if (ix + 1u < nx) acc += cR * xm[id + 1u];
                if (iy > 0u) acc += cD * xm[id - nx];
                if (iy + 1u < ny) acc += cU * xm[id + nx];
                c->y_out[(size_t)m * nn + id] =
                    shifted ? (sig * xm[id] - acc) : acc;
            }
        }
    }
}

static void mode_apply_block(const double *eps, const double *n_arr,
                             const double *pml_diag, const double *x_in,
                             double *y_out, uint32_t nx, uint32_t ny,
                             uint32_t P, uint32_t flags,
                             bm_photonics_mode_pol pol, double inv_dx2,
                             double inv_dy2, double k0_2, double sigma,
                             int shifted, uint32_t n_parts)
{
    mode_op_ctx c = {eps,     n_arr,   pml_diag, x_in, y_out, nx,    ny,
                     P,       flags,   pol,      inv_dx2, inv_dy2, k0_2,
                     sigma,   shifted, n_parts};
    if (n_parts <= 1u || ny < 2u) {
        c.n_parts = 1u;
        mode_apply_worker(&c, 0u);
    } else {
        bm_sme_pool_run(mode_apply_worker, &c, n_parts);
    }
}

static double neon_dot_f64(const double *a, const double *b, size_t n)
{
    size_t i = 0u;
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    for (; i + 4u <= n; i += 4u) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i), vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2u), vld1q_f64(b + i + 2u));
    }
    double s = vaddvq_f64(vaddq_f64(acc0, acc1));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}

static void neon_axpy_f64(double *y, const double *x, double a, size_t n)
{
    size_t i = 0u;
    float64x2_t va = vdupq_n_f64(a);
    for (; i + 4u <= n; i += 4u) {
        vst1q_f64(y + i, vfmaq_f64(vld1q_f64(y + i), va, vld1q_f64(x + i)));
        vst1q_f64(y + i + 2u,
                  vfmaq_f64(vld1q_f64(y + i + 2u), va, vld1q_f64(x + i + 2u)));
    }
    for (; i < n; i++) y[i] += a * x[i];
}

static void mode_orthonorm_mgs(double *Q, size_t nn, uint32_t P,
                               uint64_t *rng_st)
{
    for (uint32_t j = 0u; j < P; j++) {
        double *qj = Q + (size_t)j * nn;
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t i = 0u; i < j; i++) {
                const double *qi = Q + (size_t)i * nn;
                double d = neon_dot_f64(qi, qj, nn);
                neon_axpy_f64(qj, qi, -d, nn);
            }
        }
        double nrm = sqrt(neon_dot_f64(qj, qj, nn));
        if (nrm < 1e-12) {
            // Deterministic fallback orthogonal direction
            for (size_t k = 0u; k < nn; k++) {
                uint64_t x = *rng_st;
                x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                *rng_st = x;
                qj[k] = ((double)((x * 0x2545F4914F6CDD1Dull) >> 40) /
                         16777216.0) - 0.5;
            }
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t i = 0u; i < j; i++) {
                    const double *qi = Q + (size_t)i * nn;
                    double d = neon_dot_f64(qi, qj, nn);
                    neon_axpy_f64(qj, qi, -d, nn);
                }
            }
            nrm = sqrt(neon_dot_f64(qj, qj, nn));
        }
        if (nrm > 0.0) {
            double inv = 1.0 / nrm;
            for (size_t k = 0u; k < nn; k++) qj[k] *= inv;
        }
    }
}

bm_status bm_cpu_photonics_mode_f32(
    const float *n_in, float *neff_out, float *modes_out, float *metrics_out,
    const bm_photonics_mode_params *params, bm_photonics_info *info)
{
    bm_status st = bm_photonics_mode_params_check(params);
    if (st != BM_OK) return st;
    if (n_in == NULL || neff_out == NULL || modes_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t nx = params->nx, ny = params->ny, K = params->n_modes;
    size_t nn = (size_t)nx * ny;

    const ph_ptr_range outs[] = {
        {neff_out, (size_t)K * 4u},
        {modes_out, (size_t)K * nn * 4u},
        {metrics_out, metrics_out ? (size_t)K * 16u : 0u},
    };
    const ph_ptr_range ins[] = {{n_in, nn * 4u}};
    if (check_ptr_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE scan on n_in
    if (neon_check_finite_arr(n_in, nn) != 0u) return BM_ERR_NONFINITE;
    double n_min = DBL_MAX, n_max = 0.0;
    for (size_t i = 0u; i < nn; i++) {
        float nv = n_in[i];
        float n2 = nv * nv;
        if (!valid_pos_f32(nv) || !isfinite(n2) || !(n2 >= 1.17549435e-38f) ||
            !isfinite(1.0f / n2)) {
            return BM_ERR_RANGE;
        }
        if ((double)nv < n_min) n_min = (double)nv;
        if ((double)nv > n_max) n_max = (double)nv;
    }

    uint32_t P = K + 4u;
    if (P > 16u) P = K < 16u ? 16u : K;
    if ((uint64_t)2u * P > nn) P = (uint32_t)(nn / 2u);
    if (P < K) P = K;

    double k0 = (2.0 * M_PI) / (double)params->wavelength;
    double k0_2 = k0 * k0;
    double inv_dx2 = 1.0 / ((double)params->dx * (double)params->dx);
    double inv_dy2 = 1.0 / ((double)params->dy * (double)params->dy);
    double eps_min = n_min * n_min, eps_max = n_max * n_max;
    double margin = fmax(0.05 * k0_2 * (eps_max - eps_min),
                         fmax(0.01 * k0_2 * eps_max,
                              1e-4 * (inv_dx2 + (ny > 1u ? inv_dy2 : 0.0))));
    double sigma = k0_2 * eps_max + margin;
    if (!isfinite((float)sigma) || !isfinite((float)(k0_2 * eps_max))) {
        return BM_ERR_RANGE;
    }

    uint32_t max_it = params->max_iters == 0u ? 12u : params->max_iters;
    uint32_t cg_it = params->cg_iters == 0u ? 24u : params->cg_iters;
    double tol = params->tol == 0.0f ? 1e-5 : (double)params->tol;
    int fixed_it = (params->flags & BM_PHOTONICS_MODE_FLAG_FIXED_ITERS) != 0u;
    int neu_x = (params->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_X) != 0u;
    int neu_y = (params->flags & BM_PHOTONICS_MODE_FLAG_NEUMANN_Y) != 0u;
    uint32_t n_parts = resolve_threads(params->threads, ny, 4u);

    // Allocate workspaces
    double *eps = (double *)malloc(nn * sizeof(double));
    double *n_arr = (double *)malloc(nn * sizeof(double));
    double *pml_d = (double *)calloc(nn, sizeof(double));
    double *inv_md = (double *)malloc(nn * sizeof(double));
    double *Q = (double *)malloc((size_t)P * nn * sizeof(double));
    double *AQ = (double *)malloc((size_t)P * nn * sizeof(double));
    double *W = (double *)malloc((size_t)P * nn * sizeof(double));
    double *AW = (double *)malloc((size_t)P * nn * sizeof(double));
    double *pcg_r = (double *)malloc((size_t)P * nn * sizeof(double));
    double *pcg_z = (double *)malloc((size_t)P * nn * sizeof(double));
    double *pcg_p = (double *)malloc((size_t)P * nn * sizeof(double));
    double *pcg_mp = (double *)malloc((size_t)P * nn * sizeof(double));
    double *Q_new = (double *)malloc((size_t)P * nn * sizeof(double));
    double *AQ_new = (double *)malloc((size_t)P * nn * sizeof(double));
    if (!eps || !n_arr || !pml_d || !inv_md || !Q || !AQ || !W || !AW ||
        !pcg_r || !pcg_z || !pcg_p || !pcg_mp || !Q_new || !AQ_new) {
        free(eps); free(n_arr); free(pml_d); free(inv_md);
        free(Q); free(AQ); free(W); free(AW);
        free(pcg_r); free(pcg_z); free(pcg_p); free(pcg_mp);
        free(Q_new); free(AQ_new);
        return BM_ERR_MEMORY;
    }

    for (size_t i = 0u; i < nn; i++) {
        n_arr[i] = (double)n_in[i];
        eps[i] = n_arr[i] * n_arr[i];
    }
    if (params->pml_layers > 0u && params->pml_sigma > 0.0f) {
        uint32_t pl = params->pml_layers;
        double s2 = (double)params->pml_sigma * (double)params->pml_sigma;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double dy_p = 0.0;
            if (ny > 1u && !neu_y) {
                if (iy < pl) dy_p = (double)(pl - iy) / (double)pl;
                else if (iy >= ny - pl)
                    dy_p = (double)(iy - (ny - pl) + 1u) / (double)pl;
            }
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double dx_p = 0.0;
                if (!neu_x) {
                    if (ix < pl) dx_p = (double)(pl - ix) / (double)pl;
                    else if (ix >= nx - pl)
                        dx_p = (double)(ix - (nx - pl) + 1u) / (double)pl;
                }
                pml_d[(size_t)iy * nx + ix] = s2 * (dx_p * dx_p + dy_p * dy_p);
            }
        }
    }

    // Diagonal Jacobi preconditioner for M = sigma*I - A
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            size_t id = (size_t)iy * nx + ix;
            double ec = eps[id];
            double diag = k0_2 * ec - pml_d[id];
            if (params->pol == BM_PHOTONICS_MODE_TM_X) {
                if (ix > 0u) diag -= (ec / (0.5 * (ec + eps[id - 1u]))) * inv_dx2;
                else if (!neu_x) diag -= inv_dx2;
                if (ix + 1u < nx) diag -= (ec / (0.5 * (ec + eps[id + 1u]))) * inv_dx2;
                else if (!neu_x) diag -= inv_dx2;
            } else {
                if (ix > 0u || !neu_x) diag -= inv_dx2;
                if (ix + 1u < nx || !neu_x) diag -= inv_dx2;
            }
            if (ny > 1u) {
                if (params->pol == BM_PHOTONICS_MODE_TM_Y) {
                    if (iy > 0u) diag -= (ec / (0.5 * (ec + eps[id - nx]))) * inv_dy2;
                    else if (!neu_y) diag -= inv_dy2;
                    if (iy + 1u < ny) diag -= (ec / (0.5 * (ec + eps[id + nx]))) * inv_dy2;
                    else if (!neu_y) diag -= inv_dy2;
                } else {
                    if (iy > 0u || !neu_y) diag -= inv_dy2;
                    if (iy + 1u < ny || !neu_y) diag -= inv_dy2;
                }
            }
            double md = sigma - diag;
            inv_md[id] = md > 1e-30 ? (1.0 / md) : 1.0;
        }
    }

    // Deterministic smooth Fourier x core-weighted initial subspace Q (P cols)
    double eps_span = eps_max - eps_min;
    for (uint32_t m = 0u; m < P; m++) {
        uint32_t mx = 0u, my = 0u;
        if (ny == 1u) {
            mx = m;
            my = 0u;
        } else {
            // Enumerate low-order 2D modes (0,0), (1,0), (0,1), (1,1), (2,0)...
            uint32_t deg = 0u, rem = m;
            while (rem > deg) { rem -= (deg + 1u); deg++; }
            mx = deg - rem;
            my = rem;
        }
        double *qm = Q + (size_t)m * nn;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double fy = 1.0;
            if (ny > 1u) {
                double ty = ((double)iy + 0.5) / (double)ny;
                fy = neu_y ? cos(M_PI * (double)my * ty)
                           : sin(M_PI * (double)(my + 1u) * ty);
            }
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double tx = ((double)ix + 0.5) / (double)nx;
                double fx = neu_x ? cos(M_PI * (double)mx * tx)
                                  : sin(M_PI * (double)(mx + 1u) * tx);
                size_t id = (size_t)iy * nx + ix;
                double wt = eps_span > 1e-12
                                ? (0.15 + 0.85 * ((eps[id] - eps_min) / eps_span))
                                : 1.0;
                qm[id] = fx * fy * wt;
            }
        }
    }
    uint64_t rng_st = 0x5190A5A5C3C31234ull;
    mode_orthonorm_mgs(Q, nn, P, &rng_st);

    // Initial AQ and P x P Rayleigh-Ritz
    mode_apply_block(eps, n_arr, pml_d, Q, AQ, nx, ny, P, params->flags,
                     params->pol, inv_dx2, inv_dy2, k0_2, sigma, 0, n_parts);
    double H[32 * 32], eval[32], ework[32];
    double lam[16];
    for (uint32_t i = 0u; i < P; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double v = neon_dot_f64(Q + (size_t)i * nn, AQ + (size_t)j * nn, nn);
            H[i * P + j] = v;
            H[j * P + i] = v;
        }
    }
    sym_tred2(H, eval, ework, P, 1);
    sym_tql2(eval, ework, H, NULL, P);
    // Sort descending indices
    uint32_t ord[32];
    for (uint32_t i = 0u; i < P; i++) ord[i] = i;
    for (uint32_t i = 0u; i < P; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < P; j++) {
            if (eval[ord[j]] > eval[ord[best]]) best = j;
        }
        uint32_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
    }
    for (uint32_t m = 0u; m < P; m++) {
        lam[m] = eval[ord[m]];
        double *qn = Q_new + (size_t)m * nn;
        double *aqn = AQ_new + (size_t)m * nn;
        memset(qn, 0, nn * sizeof(double));
        memset(aqn, 0, nn * sizeof(double));
        for (uint32_t i = 0u; i < P; i++) {
            double c = H[(size_t)i * P + ord[m]];
            neon_axpy_f64(qn, Q + (size_t)i * nn, c, nn);
            neon_axpy_f64(aqn, AQ + (size_t)i * nn, c, nn);
        }
    }
    memcpy(Q, Q_new, (size_t)P * nn * sizeof(double));
    memcpy(AQ, AQ_new, (size_t)P * nn * sizeof(double));

    // Shift-Invert Block-Davidson Rayleigh-Ritz outer loop
    uint32_t iters_used = 0u;
    double max_rel_res = 0.0;
    for (uint32_t it = 0u; it < max_it; it++) {
        max_rel_res = 0.0;
        for (uint32_t m = 0u; m < P; m++) {
            const double *qm = Q + (size_t)m * nn;
            const double *aqm = AQ + (size_t)m * nn;
            double *rm = pcg_r + (size_t)m * nn;
            double r2 = 0.0, aq2 = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                double rv = aqm[i] - lam[m] * qm[i];
                rm[i] = rv;
                r2 += rv * rv;
                aq2 += aqm[i] * aqm[i];
            }
            if (m < K) {
                double denom = sqrt(aq2);
                double rel = denom > 1e-30 ? sqrt(r2) / denom : sqrt(r2);
                if (rel > max_rel_res) max_rel_res = rel;
            }
        }
        if (!fixed_it && max_rel_res <= tol) break;
        iters_used = it + 1u;

        // Block Jacobi-PCG solving M W = R (M = sigma*I - A, SPD)
        memset(W, 0, (size_t)P * nn * sizeof(double));
        double rz[16];
        for (uint32_t m = 0u; m < P; m++) {
            const double *rm = pcg_r + (size_t)m * nn;
            double *zm = pcg_z + (size_t)m * nn;
            double *pm = pcg_p + (size_t)m * nn;
            double s = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                double zv = inv_md[i] * rm[i];
                zm[i] = zv;
                pm[i] = zv;
                s += rm[i] * zv;
            }
            rz[m] = s;
        }
        for (uint32_t cg = 0u; cg < cg_it; cg++) {
            mode_apply_block(eps, n_arr, pml_d, pcg_p, pcg_mp, nx, ny, P,
                             params->flags, params->pol, inv_dx2, inv_dy2, k0_2,
                             sigma, 1, n_parts);
            for (uint32_t m = 0u; m < P; m++) {
                if (rz[m] <= 1e-300) continue;
                const double *pm = pcg_p + (size_t)m * nn;
                const double *mpm = pcg_mp + (size_t)m * nn;
                double pap = neon_dot_f64(pm, mpm, nn);
                if (pap <= 1e-300) continue;
                double alpha = rz[m] / pap;
                double *wm = W + (size_t)m * nn;
                double *rm = pcg_r + (size_t)m * nn;
                double *zm = pcg_z + (size_t)m * nn;
                neon_axpy_f64(wm, pm, alpha, nn);
                neon_axpy_f64(rm, mpm, -alpha, nn);
                if (cg + 1u < cg_it) {
                    double rz_new = 0.0;
                    for (size_t i = 0u; i < nn; i++) {
                        double zv = inv_md[i] * rm[i];
                        zm[i] = zv;
                        rz_new += rm[i] * zv;
                    }
                    double beta = rz_new / rz[m];
                    double *pm_mut = pcg_p + (size_t)m * nn;
                    for (size_t i = 0u; i < nn; i++) {
                        pm_mut[i] = zm[i] + beta * pm_mut[i];
                    }
                    rz[m] = rz_new;
                }
            }
        }

        // Orthonormalize W against Q (2-pass MGS) and internally
        for (uint32_t j = 0u; j < P; j++) {
            double *wj = W + (size_t)j * nn;
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t i = 0u; i < P; i++) {
                    const double *qi = Q + (size_t)i * nn;
                    double d = neon_dot_f64(qi, wj, nn);
                    neon_axpy_f64(wj, qi, -d, nn);
                }
                for (uint32_t i = 0u; i < j; i++) {
                    const double *wi = W + (size_t)i * nn;
                    double d = neon_dot_f64(wi, wj, nn);
                    neon_axpy_f64(wj, wi, -d, nn);
                }
            }
            double nrm = sqrt(neon_dot_f64(wj, wj, nn));
            if (nrm < 1e-12) {
                for (size_t k = 0u; k < nn; k++) {
                    uint64_t x = rng_st;
                    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                    rng_st = x;
                    wj[k] = ((double)((x * 0x2545F4914F6CDD1Dull) >> 40) /
                             16777216.0) - 0.5;
                }
                for (int pass = 0; pass < 2; pass++) {
                    for (uint32_t i = 0u; i < P; i++) {
                        const double *qi = Q + (size_t)i * nn;
                        neon_axpy_f64(wj, qi, -neon_dot_f64(qi, wj, nn), nn);
                    }
                    for (uint32_t i = 0u; i < j; i++) {
                        const double *wi = W + (size_t)i * nn;
                        neon_axpy_f64(wj, wi, -neon_dot_f64(wi, wj, nn), nn);
                    }
                }
                nrm = sqrt(neon_dot_f64(wj, wj, nn));
            }
            if (nrm > 0.0) {
                double inv = 1.0 / nrm;
                for (size_t k = 0u; k < nn; k++) wj[k] *= inv;
            }
        }

        mode_apply_block(eps, n_arr, pml_d, W, AW, nx, ny, P, params->flags,
                         params->pol, inv_dx2, inv_dy2, k0_2, sigma, 0,
                         n_parts);

        // 2P x 2P Rayleigh-Ritz on [Q, W]
        uint32_t D2 = 2u * P;
        for (uint32_t i = 0u; i < P; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                double v = neon_dot_f64(Q + (size_t)i * nn, AQ + (size_t)j * nn, nn);
                H[i * D2 + j] = v;
                H[j * D2 + i] = v;
            }
            for (uint32_t j = 0u; j < P; j++) {
                double v = neon_dot_f64(Q + (size_t)i * nn, AW + (size_t)j * nn, nn);
                H[i * D2 + (P + j)] = v;
                H[(P + j) * D2 + i] = v;
            }
        }
        for (uint32_t i = 0u; i < P; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                double v = neon_dot_f64(W + (size_t)i * nn, AW + (size_t)j * nn, nn);
                H[(P + i) * D2 + (P + j)] = v;
                H[(P + j) * D2 + (P + i)] = v;
            }
        }
        sym_tred2(H, eval, ework, D2, 1);
        sym_tql2(eval, ework, H, NULL, D2);

        for (uint32_t i = 0u; i < D2; i++) ord[i] = i;
        for (uint32_t i = 0u; i < P; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < D2; j++) {
                if (eval[ord[j]] > eval[ord[best]]) best = j;
            }
            uint32_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
        }
        for (uint32_t m = 0u; m < P; m++) {
            lam[m] = eval[ord[m]];
            double *qn = Q_new + (size_t)m * nn;
            double *aqn = AQ_new + (size_t)m * nn;
            memset(qn, 0, nn * sizeof(double));
            memset(aqn, 0, nn * sizeof(double));
            for (uint32_t i = 0u; i < P; i++) {
                double c1 = H[(size_t)i * D2 + ord[m]];
                double c2 = H[(size_t)(P + i) * D2 + ord[m]];
                neon_axpy_f64(qn, Q + (size_t)i * nn, c1, nn);
                neon_axpy_f64(qn, W + (size_t)i * nn, c2, nn);
                neon_axpy_f64(aqn, AQ + (size_t)i * nn, c1, nn);
                neon_axpy_f64(aqn, AW + (size_t)i * nn, c2, nn);
            }
        }
        memcpy(Q, Q_new, (size_t)P * nn * sizeof(double));
        memcpy(AQ, AQ_new, (size_t)P * nn * sizeof(double));
    }

    // Recompute exact final AQ and metrics for top K modes
    mode_apply_block(eps, n_arr, pml_d, Q, AQ, nx, ny, K, params->flags,
                     params->pol, inv_dx2, inv_dy2, k0_2, sigma, 0, n_parts);
    double n_thresh = params->n_core_thresh > 0.0f
                          ? (double)params->n_core_thresh
                          : 0.5 * (n_min + n_max);
    double cell_area = (double)params->dx * (double)params->dy;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    max_rel_res = 0.0;

    for (uint32_t m = 0u; m < K; m++) {
        double *qm = Q + (size_t)m * nn;
        const double *aqm = AQ + (size_t)m * nn;
        double beta2 = neon_dot_f64(qm, aqm, nn);
        double neff = beta2 > 0.0 ? sqrt(beta2) / k0 : 0.0;

        // Canonical sign: largest-magnitude entry strictly positive
        size_t max_i = 0u;
        double max_v = -1.0;
        for (size_t i = 0u; i < nn; i++) {
            double av = fabs(qm[i]);
            if (av > max_v) { max_v = av; max_i = i; }
        }
        double sgn = qm[max_i] < 0.0 ? -1.0 : 1.0;

        double sum2 = 0.0, sum4 = 0.0, core2 = 0.0, r2 = 0.0, aq2 = 0.0;
        float *mo = modes_out + (size_t)m * nn;
        for (size_t i = 0u; i < nn; i++) {
            double e = sgn * qm[i];
            double ae = sgn * aqm[i];
            mo[i] = (float)e;
            double e2 = e * e;
            sum2 += e2;
            sum4 += e2 * e2;
            if (n_arr[i] >= n_thresh) core2 += e2;
            double rv = ae - beta2 * e;
            r2 += rv * rv;
            aq2 += ae * ae;
        }
        double gamma = sum2 > 0.0 ? (core2 / sum2) : 0.0;
        double a_eff = sum4 > 0.0 ? (cell_area * sum2 * sum2 / sum4) : 0.0;
        double rel = sqrt(aq2) > 1e-30 ? sqrt(r2) / sqrt(aq2) : sqrt(r2);
        if (rel > max_rel_res) max_rel_res = rel;

        float f_neff = (float)neff;
        if (!isfinite(f_neff)) {
            free(eps); free(n_arr); free(pml_d); free(inv_md);
            free(Q); free(AQ); free(W); free(AW);
            free(pcg_r); free(pcg_z); free(pcg_p); free(pcg_mp);
            free(Q_new); free(AQ_new);
            return BM_ERR_NONFINITE;
        }
        neff_out[m] = f_neff;
        if (metrics_out != NULL) {
            float f_b2 = (float)beta2, f_gm = (float)gamma;
            float f_ae = (float)a_eff, f_rl = (float)rel;
            if (!isfinite(f_b2) || !isfinite(f_gm) || !isfinite(f_ae) ||
                !isfinite(f_rl)) {
                free(eps); free(n_arr); free(pml_d); free(inv_md);
                free(Q); free(AQ); free(W); free(AW);
                free(pcg_r); free(pcg_z); free(pcg_p); free(pcg_mp);
                free(Q_new); free(AQ_new);
                return BM_ERR_NONFINITE;
            }
            metrics_out[m * 4u + 0u] = f_b2;
            metrics_out[m * 4u + 1u] = f_gm;
            metrics_out[m * 4u + 2u] = f_ae;
            metrics_out[m * 4u + 3u] = f_rl;
        }
        if (info != NULL) {
            double v = (double)neff_out[m];
            tot += v;
            double av = fabs(v);
            if (av > pk) pk = av;
            ssq_add_d(&sc, &ss, v);
        }
    }

    free(eps); free(n_arr); free(pml_d); free(inv_md);
    free(Q); free(AQ); free(W); free(AW);
    free(pcg_r); free(pcg_z); free(pcg_p); free(pcg_mp);
    free(Q_new); free(AQ_new);

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nn;
        info->iters_used = iters_used;
        info->aux_count = K;
        info->total_value = tot;
        info->aux_value = max_rel_res;
        info->output_rms = sc * sqrt(ss / (double)K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: 2D Wide-Angle Pade(1,1) Crank-Nicolson BPM
// ---------------------------------------------------------------------------

typedef struct bpm_job {
    const float *psi_in;
    const float *n_in;
    float *psi_out;
    float *power_out;
    float *waist_out;
    const bm_photonics_bpm_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_parts;
    int want_stats;
    _Atomic uint32_t st;
    double tot[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
} bpm_job;

static void bpm_worker(void *ctx, uint32_t idx)
{
    bpm_job *j = (bpm_job *)ctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * idx) / j->n_parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / j->n_parts);
    const bm_photonics_bpm_params *p = j->p;
    uint32_t nx = p->nx, n_steps = p->n_steps;
    int z_inv = (p->flags & BM_PHOTONICS_BPM_FLAG_Z_INVARIANT) != 0u;
    int sh_n = (p->flags & BM_PHOTONICS_BPM_FLAG_SHARED_INDEX) != 0u;
    uint32_t n_slices = z_inv ? 1u : n_steps;
    size_t per_b_n = (size_t)n_slices * nx;

    // Validate per-batch psi_in and n_in (NONFINITE > RANGE)
    uint32_t local_st = 0u;
    for (uint32_t b = s0; b < s1; b++) {
        local_st |= neon_check_finite_arr(j->psi_in + (size_t)b * nx * 2u,
                                          (size_t)nx * 2u);
        if (!sh_n) {
            const float *nb = j->n_in + (size_t)b * per_b_n;
            uint32_t nf = neon_check_finite_arr(nb, per_b_n);
            if (nf != 0u) {
                local_st |= nf;
            } else {
                for (size_t i = 0u; i < per_b_n; i++) {
                    float nv = nb[i];
                    float n2 = nv * nv;
                    if (!valid_pos_f32(nv) || !isfinite(n2) ||
                        !(n2 >= 1.17549435e-38f) || !isfinite(1.0f / n2)) {
                        local_st |= PH_ST_RANGE;
                    }
                }
            }
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&j->st, local_st);
        return;
    }
    if (atomic_load_explicit(&j->st, memory_order_relaxed) != 0u) return;

    c64 *psi = (c64 *)malloc((size_t)nx * sizeof(c64));
    c64 *rhs = (c64 *)malloc((size_t)nx * sizeof(c64));
    c64 *cp = (c64 *)malloc((size_t)nx * sizeof(c64));
    double *pml_im = (double *)calloc((size_t)nx, sizeof(double));
    if (!psi || !rhs || !cp || !pml_im) {
        free(psi); free(rhs); free(cp); free(pml_im);
        st_or_atomic(&j->st, PH_ST_MEMORY);
        return;
    }

    double dx = (double)p->dx, dz = (double)p->dz;
    double k0 = (2.0 * M_PI) / (double)p->wavelength;
    double k0_2 = k0 * k0;
    double n_ref2 = (double)p->n_ref * (double)p->n_ref;
    double b0_k = k0 * (double)p->n_ref;
    double inv_dx2 = 1.0 / (dx * dx);
    c64 xi = c_make(p->pade_order ? (1.0 / (4.0 * b0_k * b0_k)) : 0.0,
                    dz / (4.0 * b0_k));
    c64 xi_c = c_conj(xi);
    c64 off_lhs = c_scale(xi_c, inv_dx2);
    c64 off_rhs = c_scale(xi, inv_dx2);

    if (p->bc == BM_PHOTONICS_BPM_BC_PML && p->pml_cells > 0u &&
        p->pml_sigma > 0.0f) {
        uint32_t pc = p->pml_cells;
        for (uint32_t i = 0u; i < nx; i++) {
            double u = 0.0;
            if (i < pc) u = (double)(pc - i) / (double)pc;
            else if (i >= nx - pc) u = (double)(i - (nx - pc) + 1u) / (double)pc;
            pml_im[i] = k0_2 * (double)p->pml_sigma * u * u;
        }
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t b = s0; b < s1; b++) {
        const float *pin = j->psi_in + (size_t)b * nx * 2u;
        for (uint32_t i = 0u; i < nx; i++) {
            psi[i] = c_make((double)pin[i * 2u], (double)pin[i * 2u + 1u]);
        }
        const float *nb_base = sh_n ? j->n_in : j->n_in + (size_t)b * per_b_n;

        for (uint32_t s = 0u; s < n_steps; s++) {
            const float *ns = z_inv ? nb_base : nb_base + (size_t)s * nx;

            // Optional Hadley Transparent Boundary Conditions
            c64 bc_L = {0.0, 0.0}, bc_R = {0.0, 0.0};
            if (p->bc == BM_PHOTONICS_BPM_BC_TBC) {
                double m1 = c_abs2(psi[1]);
                if (m1 > 1e-60) {
                    c64 rat = c_div(psi[0], psi[1]);
                    double ph = atan2(rat.im, rat.re);
                    if (ph < 0.0) ph = 0.0;
                    if (ph > M_PI) ph = M_PI;
                    bc_L = c_scale(c_make(cos(ph), sin(ph)), inv_dx2);
                }
                double m2 = c_abs2(psi[nx - 2u]);
                if (m2 > 1e-60) {
                    c64 rat = c_div(psi[nx - 1u], psi[nx - 2u]);
                    double ph = atan2(rat.im, rat.re);
                    if (ph < 0.0) ph = 0.0;
                    if (ph > M_PI) ph = M_PI;
                    bc_R = c_scale(c_make(cos(ph), sin(ph)), inv_dx2);
                }
            }

            // Build RHS = (I + xi * P) psi and forward Thomas sweep on (I + xi* P)
            for (uint32_t i = 0u; i < nx; i++) {
                double nv = (double)ns[i];
                c64 p_diag = c_make(k0_2 * (nv * nv - n_ref2) - 2.0 * inv_dx2,
                                    pml_im[i]);
                if (i == 0u) p_diag = c_add(p_diag, bc_L);
                if (i + 1u == nx) p_diag = c_add(p_diag, bc_R);

                c64 diag_rhs = c_add(c_make(1.0, 0.0), c_mul(xi, p_diag));
                c64 r = c_mul(diag_rhs, psi[i]);
                if (i > 0u) r = c_add(r, c_mul(off_rhs, psi[i - 1u]));
                if (i + 1u < nx) r = c_add(r, c_mul(off_rhs, psi[i + 1u]));

                c64 b_i = c_add(c_make(1.0, 0.0), c_mul(xi_c, p_diag));
                if (i == 0u) {
                    cp[0] = c_div(off_lhs, b_i);
                    rhs[0] = c_div(r, b_i);
                } else {
                    c64 den = c_sub(b_i, c_mul(off_lhs, cp[i - 1u]));
                    cp[i] = (i + 1u < nx) ? c_div(off_lhs, den)
                                          : c_make(0.0, 0.0);
                    rhs[i] = c_div(c_sub(r, c_mul(off_lhs, rhs[i - 1u])), den);
                }
            }
            // Back substitution
            psi[nx - 1u] = rhs[nx - 1u];
            for (int i = (int)nx - 2; i >= 0; i--) {
                psi[i] = c_sub(rhs[i], c_mul(cp[i], psi[i + 1]));
            }

            if (j->power_out != NULL) {
                double pwr = 0.0;
                for (uint32_t i = 0u; i < nx; i++) pwr += c_abs2(psi[i]);
                float fpwr = (float)(pwr * dx);
                if (!isfinite(fpwr)) {
                    free(psi); free(rhs); free(cp); free(pml_im);
                    st_or_atomic(&j->st, PH_ST_NONFINITE);
                    return;
                }
                j->power_out[(size_t)b * n_steps + s] = fpwr;
            }
        }

        // Write final field & check finiteness
        float *pout = j->psi_out + (size_t)b * nx * 2u;
        double sum_i = 0.0, sum_x = 0.0, sum_x2 = 0.0, peak_i = 0.0;
        double half_nx = 0.5 * (double)(nx - 1u);
        for (uint32_t i = 0u; i < nx; i++) {
            float fr = (float)psi[i].re, fi = (float)psi[i].im;
            if (!isfinite(fr) || !isfinite(fi)) {
                free(psi); free(rhs); free(cp); free(pml_im);
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            pout[i * 2u] = fr;
            pout[i * 2u + 1u] = fi;
            double I = psi[i].re * psi[i].re + psi[i].im * psi[i].im;
            double x = ((double)i - half_nx) * dx;
            sum_i += I;
            sum_x += x * I;
            sum_x2 += x * x * I;
            if (I > peak_i) peak_i = I;
            if (j->want_stats) {
                double vals[2] = {(double)fr, (double)fi};
                for (int q = 0; q < 2; q++) {
                    tot += vals[q];
                    double av = fabs(vals[q]);
                    if (av > pk) pk = av;
                    ssq_add_d(&sc, &ss, vals[q]);
                }
            }
        }
        if (j->waist_out != NULL) {
            double pwr = sum_i * dx;
            double cx = sum_i > 1e-30 ? (sum_x / sum_i) : 0.0;
            double var = sum_i > 1e-30 ? (sum_x2 / sum_i - cx * cx) : 0.0;
            double rms_w = var > 0.0 ? sqrt(var) : 0.0;
            float w0 = (float)pwr, w1 = (float)cx;
            float w2 = (float)rms_w, w3 = (float)peak_i;
            if (!isfinite(w0) || !isfinite(w1) || !isfinite(w2) ||
                !isfinite(w3)) {
                free(psi); free(rhs); free(cp); free(pml_im);
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            float *wo = j->waist_out + (size_t)b * 4u;
            wo[0] = w0;
            wo[1] = w1;
            wo[2] = w2;
            wo[3] = w3;
        }
    }

    free(psi); free(rhs); free(cp); free(pml_im);
    j->tot[idx] = tot;
    j->sc[idx] = sc;
    j->ss[idx] = ss;
    j->pk[idx] = pk;
}

bm_status bm_cpu_photonics_bpm_f32(
    const float *psi_in, const float *n_in, float *psi_out, float *power_out,
    float *waist_out, const bm_photonics_bpm_params *params,
    bm_photonics_info *info)
{
    bm_status st = bm_photonics_bpm_params_check(params);
    if (st != BM_OK) return st;
    if (psi_in == NULL || n_in == NULL || psi_out == NULL) return BM_ERR_ARG;

    uint32_t B = params->batch, nx = params->nx, ns = params->n_steps;
    int z_inv = (params->flags & BM_PHOTONICS_BPM_FLAG_Z_INVARIANT) != 0u;
    int sh_n = (params->flags & BM_PHOTONICS_BPM_FLAG_SHARED_INDEX) != 0u;
    size_t n_elems = (sh_n ? 1u : (size_t)B) * (z_inv ? 1u : (size_t)ns) * nx;

    const ph_ptr_range outs[] = {
        {psi_out, (size_t)B * nx * 8u},
        {power_out, power_out ? (size_t)B * ns * 4u : 0u},
        {waist_out, waist_out ? (size_t)B * 16u : 0u},
    };
    const ph_ptr_range ins[] = {
        {psi_in, (size_t)B * nx * 8u},
        {n_in, n_elems * 4u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    uint32_t sh_st = 0u;
    if (sh_n) {
        sh_st |= neon_check_finite_arr(n_in, n_elems);
        if (sh_st == 0u) {
            for (size_t i = 0u; i < n_elems; i++) {
                float nv = n_in[i];
                float n2 = nv * nv;
                if (!valid_pos_f32(nv) || !isfinite(n2) ||
                    !(n2 >= 1.17549435e-38f) || !isfinite(1.0f / n2)) {
                    sh_st |= PH_ST_RANGE;
                }
            }
        }
    }
    if ((sh_st & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    uint32_t n_parts = resolve_threads(params->threads, B, 1u);
    bpm_job job;
    memset(&job, 0, sizeof job);
    job.psi_in = psi_in;
    job.n_in = n_in;
    job.psi_out = psi_out;
    job.power_out = power_out;
    job.waist_out = waist_out;
    job.p = params;
    job.b0 = 0u;
    job.b1 = B;
    job.n_parts = n_parts;
    job.want_stats = (info != NULL);
    atomic_init(&job.st, sh_st);

    if (n_parts <= 1u) {
        bpm_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bpm_worker, &job, n_parts);
    }
    st = flags_to_status(atomic_load_explicit(&job.st, memory_order_relaxed));
    if (st != BM_OK) return st;

    if (info != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            tot += job.tot[i];
            if (job.pk[i] > pk) pk = job.pk[i];
            ssq_merge_d(&sc, &ss, job.sc[i], job.ss[i]);
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = ns;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * (double)nx * 2.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Split-Step Fourier GNLSE Fiber Optics Engine
// ---------------------------------------------------------------------------

// Custom Apple-free radix-2 Cooley-Tukey in-place complex FFT with stage twiddle recurrence.
// dir = -1.0 for forward DFT, +1.0 for inverse DFT (scaled by 1/N).
static void fft_c64_inplace(c64 *a, uint32_t n, double dir)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; (j & bit) != 0u; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            c64 tmp = a[i];
            a[i] = a[j];
            a[j] = tmp;
        }
    }
    double tw_r[2048], tw_i[2048];
    uint32_t half_n = n >> 1u;
    double step0 = dir * (2.0 * M_PI) / (double)n;
    for (uint32_t j = 0u; j < half_n; j++) {
        double ang = step0 * (double)j;
        tw_r[j] = cos(ang);
        tw_i[j] = sin(ang);
    }
    for (uint32_t len = 2u, stride = half_n; len <= n; len <<= 1u, stride >>= 1u) {
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t tw_idx = j * stride;
                double wr = tw_r[tw_idx], wi = tw_i[tw_idx];
                c64 u = a[i + j];
                c64 v = a[i + j + half];
                c64 tv = {v.re * wr - v.im * wi, v.re * wi + v.im * wr};
                a[i + j] = (c64){u.re + tv.re, u.im + tv.im};
                a[i + j + half] = (c64){u.re - tv.re, u.im - tv.im};
            }
        }
    }
    if (dir > 0.0) {
        double inv_n = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            a[i].re *= inv_n;
            a[i].im *= inv_n;
        }
    }
}

typedef struct nlse_job {
    const float *field_in;
    const float *fiber_in;
    float *field_out;
    float *spec_out;
    float *metrics_out;
    const bm_photonics_nlse_params *p;
    const c64 *raman_H;
    const double *omega;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_parts;
    int want_stats;
    _Atomic uint32_t st;
    double tot[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
} nlse_job;

static void nlse_eval_rhs(const c64 *A, c64 *rhs, c64 *tmp, const c64 *raman_H,
                          const double *omega, uint32_t N, double gamma,
                          double f_r, double tau_sh)
{
    if (gamma == 0.0) {
        memset(rhs, 0, (size_t)N * sizeof(c64));
        return;
    }
    if (f_r > 0.0) {
        for (uint32_t k = 0u; k < N; k++) tmp[k] = c_make(c_abs2(A[k]), 0.0);
        fft_c64_inplace(tmp, N, -1.0);
        for (uint32_t k = 0u; k < N; k++) tmp[k] = c_mul(tmp[k], raman_H[k]);
        fft_c64_inplace(tmp, N, +1.0);
        for (uint32_t k = 0u; k < N; k++) {
            double ieff = (1.0 - f_r) * c_abs2(A[k]) + f_r * tmp[k].re;
            rhs[k] = c_scale(A[k], ieff);
        }
    } else {
        for (uint32_t k = 0u; k < N; k++) {
            rhs[k] = c_scale(A[k], c_abs2(A[k]));
        }
    }
    if (tau_sh > 0.0) {
        // N(A)A = i * gamma * (Q + i * tau_sh * dQ/dt), where Q = I_eff * A
        // In Fourier domain: dQ/dt -> i * omega * Q_hat,
        // so Q + i * tau_sh * dQ/dt -> (1 - tau_sh * omega) * Q_hat
        memcpy(tmp, rhs, (size_t)N * sizeof(c64));
        fft_c64_inplace(tmp, N, -1.0);
        for (uint32_t k = 0u; k < N; k++) {
            double fac = 1.0 - tau_sh * omega[k];
            tmp[k] = c_scale(tmp[k], fac);
        }
        fft_c64_inplace(tmp, N, +1.0);
        for (uint32_t k = 0u; k < N; k++) {
            rhs[k] = c_make(-gamma * tmp[k].im, gamma * tmp[k].re);
        }
    } else {
        for (uint32_t k = 0u; k < N; k++) {
            rhs[k] = c_make(-gamma * rhs[k].im, gamma * rhs[k].re);
        }
    }
}

static void nlse_worker(void *ctx, uint32_t idx)
{
    nlse_job *j = (nlse_job *)ctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * idx) / j->n_parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / j->n_parts);
    const bm_photonics_nlse_params *p = j->p;
    uint32_t N = p->n_fft, ns = p->n_steps;
    int sh_f = (p->flags & BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u;

    uint32_t local_st = 0u;
    for (uint32_t b = s0; b < s1; b++) {
        local_st |= neon_check_finite_arr(j->field_in + (size_t)b * N * 2u,
                                          (size_t)N * 2u);
        if (!sh_f) {
            const float *fb = j->fiber_in + (size_t)b * 6u;
            uint32_t nf = neon_check_finite_arr(fb, 6u);
            if (nf != 0u) {
                local_st |= nf;
            } else {
                if (fb[2] < 0.0f || fb[4] < 0.0f || fb[4] > 1.0f ||
                    fb[5] < 0.0f) {
                    local_st |= PH_ST_RANGE;
                }
            }
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&j->st, local_st);
        return;
    }
    if (atomic_load_explicit(&j->st, memory_order_relaxed) != 0u) return;

    c64 *A = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *D_half = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *D_full = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *tmp = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *k1 = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *k2 = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *k3 = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *k4 = (c64 *)malloc((size_t)N * sizeof(c64));
    c64 *At = (c64 *)malloc((size_t)N * sizeof(c64));
    if (!A || !D_half || !D_full || !tmp || !k1 || !k2 || !k3 || !k4 || !At) {
        free(A); free(D_half); free(D_full); free(tmp);
        free(k1); free(k2); free(k3); free(k4); free(At);
        st_or_atomic(&j->st, PH_ST_MEMORY);
        return;
    }

    double dz = (double)p->dz, dt = (double)p->dt;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s0; b < s1; b++) {
        const float *fin = j->field_in + (size_t)b * N * 2u;
        for (uint32_t i = 0u; i < N; i++) {
            A[i] = c_make((double)fin[i * 2u], (double)fin[i * 2u + 1u]);
        }
        const float *fb = sh_f ? j->fiber_in : j->fiber_in + (size_t)b * 6u;
        double beta2 = (double)fb[0];
        double beta3 = (double)fb[1];
        double alpha = (double)fb[2];
        double gamma = (double)fb[3];
        double f_r = (double)fb[4];
        double tau_sh = (double)fb[5];

        double att_h = (0.25 * alpha * dz > 700.0) ? 0.0 : exp(-0.25 * alpha * dz);
        double att_f = att_h * att_h;
        for (uint32_t k = 0u; k < N; k++) {
            double w = j->omega[k];
            double w2 = w * w;
            double ph = 0.0;
            if (beta2 != 0.0) ph += 0.5 * beta2 * w2;
            if (beta3 != 0.0) ph -= (1.0 / 6.0) * beta3 * w2 * w;
            double ph_h = ph * (0.5 * dz);
            double ph_f = ph * dz;
            D_half[k] = c_make(att_h * cos(ph_h), att_h * sin(ph_h));
            D_full[k] = c_make(att_f * cos(ph_f), att_f * sin(ph_f));
        }

        // Half-step-merged symmetric Strang split-step Fourier integration
        fft_c64_inplace(A, N, -1.0);
        for (uint32_t k = 0u; k < N; k++) A[k] = c_mul(A[k], D_half[k]);
        fft_c64_inplace(A, N, +1.0);

        for (uint32_t s = 0u; s < ns; s++) {
            // Nonlinear substep (exact exponential when tau_shock == 0; RK4 otherwise)
            if (gamma != 0.0) {
                if (tau_sh == 0.0) {
                    if (f_r > 0.0) {
                        for (uint32_t i = 0u; i < N; i++) {
                            tmp[i] = c_make(c_abs2(A[i]), 0.0);
                        }
                        fft_c64_inplace(tmp, N, -1.0);
                        for (uint32_t i = 0u; i < N; i++) {
                            tmp[i] = c_mul(tmp[i], j->raman_H[i]);
                        }
                        fft_c64_inplace(tmp, N, +1.0);
                        for (uint32_t i = 0u; i < N; i++) {
                            double ieff =
                                (1.0 - f_r) * c_abs2(A[i]) + f_r * tmp[i].re;
                            double ph = gamma * ieff * dz;
                            A[i] = c_mul(A[i], c_make(cos(ph), sin(ph)));
                        }
                    } else {
                        for (uint32_t i = 0u; i < N; i++) {
                            double ph = gamma * c_abs2(A[i]) * dz;
                            A[i] = c_mul(A[i], c_make(cos(ph), sin(ph)));
                        }
                    }
                } else {
                    nlse_eval_rhs(A, k1, tmp, j->raman_H, j->omega, N, gamma,
                                  f_r, tau_sh);
                    for (uint32_t i = 0u; i < N; i++) {
                        At[i] = c_add(A[i], c_scale(k1[i], 0.5 * dz));
                    }
                    nlse_eval_rhs(At, k2, tmp, j->raman_H, j->omega, N, gamma,
                                  f_r, tau_sh);
                    for (uint32_t i = 0u; i < N; i++) {
                        At[i] = c_add(A[i], c_scale(k2[i], 0.5 * dz));
                    }
                    nlse_eval_rhs(At, k3, tmp, j->raman_H, j->omega, N, gamma,
                                  f_r, tau_sh);
                    for (uint32_t i = 0u; i < N; i++) {
                        At[i] = c_add(A[i], c_scale(k3[i], dz));
                    }
                    nlse_eval_rhs(At, k4, tmp, j->raman_H, j->omega, N, gamma,
                                  f_r, tau_sh);
                    double c6 = dz / 6.0;
                    for (uint32_t i = 0u; i < N; i++) {
                        A[i].re += c6 * (k1[i].re + 2.0 * k2[i].re +
                                         2.0 * k3[i].re + k4[i].re);
                        A[i].im += c6 * (k1[i].im + 2.0 * k2[i].im +
                                         2.0 * k3[i].im + k4[i].im);
                    }
                }
            }

            // Linear dispersion substep (merged full step or final half step)
            const c64 *D_use = (s + 1u < ns) ? D_full : D_half;
            fft_c64_inplace(A, N, -1.0);
            for (uint32_t k = 0u; k < N; k++) A[k] = c_mul(A[k], D_use[k]);
            if (s + 1u == ns) {
                // Capture exact final spectrum before final IFFT
                if (j->spec_out != NULL) {
                    float *so = j->spec_out + (size_t)b * N * 2u;
                    for (uint32_t k = 0u; k < N; k++) {
                        so[k * 2u] = (float)A[k].re;
                        so[k * 2u + 1u] = (float)A[k].im;
                    }
                }
                if (j->metrics_out != NULL) {
                    memcpy(tmp, A, (size_t)N * sizeof(c64));
                }
            }
            fft_c64_inplace(A, N, +1.0);
        }

        // Write temporal output and metrics
        float *fout = j->field_out + (size_t)b * N * 2u;
        double sum_p = 0.0, sum_t = 0.0, sum_t2 = 0.0, peak_p = 0.0;
        double half_n = 0.5 * (double)N;
        for (uint32_t i = 0u; i < N; i++) {
            float fr = (float)A[i].re, fi = (float)A[i].im;
            if (!isfinite(fr) || !isfinite(fi)) {
                free(A); free(D_half); free(D_full); free(tmp);
                free(k1); free(k2); free(k3); free(k4); free(At);
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            fout[i * 2u] = fr;
            fout[i * 2u + 1u] = fi;
            double P = A[i].re * A[i].re + A[i].im * A[i].im;
            double tv = ((double)i - half_n) * dt;
            sum_p += P;
            sum_t += tv * P;
            sum_t2 += tv * tv * P;
            if (P > peak_p) peak_p = P;
            if (j->want_stats) {
                double vals[2] = {(double)fr, (double)fi};
                for (int q = 0; q < 2; q++) {
                    tot += vals[q];
                    double av = fabs(vals[q]);
                    if (av > pk) pk = av;
                    ssq_add_d(&sc, &ss, vals[q]);
                }
            }
        }
        if (j->metrics_out != NULL) {
            double energy = sum_p * dt;
            double tbar = sum_p > 1e-30 ? (sum_t / sum_p) : 0.0;
            double tvar = sum_p > 1e-30 ? (sum_t2 / sum_p - tbar * tbar) : 0.0;
            double rms_t = tvar > 0.0 ? sqrt(tvar) : 0.0;
            double sw_p = 0.0, sw_1 = 0.0, sw_2 = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                double S = c_abs2(tmp[k]);
                double w = j->omega[k];
                sw_p += S;
                sw_1 += w * S;
                sw_2 += w * w * S;
            }
            double wbar = sw_p > 1e-30 ? (sw_1 / sw_p) : 0.0;
            double wvar = sw_p > 1e-30 ? (sw_2 / sw_p - wbar * wbar) : 0.0;
            double rms_w = wvar > 0.0 ? sqrt(wvar) : 0.0;
            float m0 = (float)energy, m1 = (float)rms_t;
            float m2 = (float)rms_w, m3 = (float)peak_p;
            if (!isfinite(m0) || !isfinite(m1) || !isfinite(m2) ||
                !isfinite(m3)) {
                free(A); free(D_half); free(D_full); free(tmp);
                free(k1); free(k2); free(k3); free(k4); free(At);
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            float *mo = j->metrics_out + (size_t)b * 4u;
            mo[0] = m0;
            mo[1] = m1;
            mo[2] = m2;
            mo[3] = m3;
        }
    }

    free(A); free(D_half); free(D_full); free(tmp);
    free(k1); free(k2); free(k3); free(k4); free(At);
    j->tot[idx] = tot;
    j->sc[idx] = sc;
    j->ss[idx] = ss;
    j->pk[idx] = pk;
}

PHOTONICS_HIDDEN void bm_photonics_build_raman_h(
    uint32_t N, double dt, double tau1, double tau2, float *h_re_im_out)
{
    c64 *h = (c64 *)calloc((size_t)N, sizeof(c64));
    if (h == NULL) return;
    double coeff = (tau1 * tau1 + tau2 * tau2) / (tau1 * tau2 * tau2);
    double sum = 0.0;
    for (uint32_t n = 0u; n < N; n++) {
        double t = (double)n * dt;
        double u = t / tau2;
        double v = u > 700.0 ? 0.0 : coeff * exp(-u) * sin(t / tau1);
        h[n] = c_make(v, 0.0);
        sum += v;
    }
    if (fabs(sum) > 1e-30) {
        double inv = 1.0 / sum;
        for (uint32_t n = 0u; n < N; n++) h[n].re *= inv;
    } else {
        h[0] = c_make(1.0, 0.0);
        for (uint32_t n = 1u; n < N; n++) h[n] = c_make(0.0, 0.0);
    }
    fft_c64_inplace(h, N, -1.0);
    for (uint32_t k = 0u; k < N; k++) {
        h_re_im_out[k * 2u] = (float)h[k].re;
        h_re_im_out[k * 2u + 1u] = (float)h[k].im;
    }
    free(h);
}

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_nlse_range(
    const float *field_in, const float *fiber_in, float *field_out,
    float *spec_out, float *metrics_out, const bm_photonics_nlse_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    int sh_f = (params->flags & BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u;
    uint32_t sh_st = 0u;
    if (sh_f) {
        sh_st |= neon_check_finite_arr(fiber_in, 6u);
        if (sh_st == 0u) {
            if (fiber_in[2] < 0.0f || fiber_in[4] < 0.0f ||
                fiber_in[4] > 1.0f || fiber_in[5] < 0.0f) {
                sh_st |= PH_ST_RANGE;
            }
        }
    }
    if ((sh_st & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    uint32_t N = params->n_fft;
    double dt = (double)params->dt;
    double tau1 = params->raman_tau1 == 0.0f ? 12.2e-15 : (double)params->raman_tau1;
    double tau2 = params->raman_tau2 == 0.0f ? 32.0e-15 : (double)params->raman_tau2;
    c64 *raman_H = (c64 *)calloc((size_t)N, sizeof(c64));
    double *omega = (double *)malloc((size_t)N * sizeof(double));
    if (!raman_H || !omega) {
        free(raman_H); free(omega);
        return BM_ERR_MEMORY;
    }
    double coeff = (tau1 * tau1 + tau2 * tau2) / (tau1 * tau2 * tau2);
    double sum = 0.0;
    for (uint32_t n = 0u; n < N; n++) {
        double t = (double)n * dt;
        double u = t / tau2;
        double v = u > 700.0 ? 0.0 : coeff * exp(-u) * sin(t / tau1);
        raman_H[n] = c_make(v, 0.0);
        sum += v;
    }
    if (fabs(sum) > 1e-30) {
        double inv = 1.0 / sum;
        for (uint32_t n = 0u; n < N; n++) raman_H[n].re *= inv;
    } else {
        raman_H[0] = c_make(1.0, 0.0);
        for (uint32_t n = 1u; n < N; n++) raman_H[n] = c_make(0.0, 0.0);
    }
    fft_c64_inplace(raman_H, N, -1.0);

    double dw = (2.0 * M_PI) / ((double)N * dt);
    for (uint32_t k = 0u; k < N; k++) {
        int sk = (k < N / 2u) ? (int)k : (int)k - (int)N;
        omega[k] = (double)sk * dw;
    }

    uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 1u);
    nlse_job job;
    memset(&job, 0, sizeof job);
    job.field_in = field_in;
    job.fiber_in = fiber_in;
    job.field_out = field_out;
    job.spec_out = spec_out;
    job.metrics_out = metrics_out;
    job.p = params;
    job.raman_H = raman_H;
    job.omega = omega;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.st, sh_st);

    if (n_parts <= 1u) {
        nlse_worker(&job, 0u);
    } else {
        bm_sme_pool_run(nlse_worker, &job, n_parts);
    }
    free(raman_H);
    free(omega);

    bm_status st = flags_to_status(atomic_load_explicit(&job.st, memory_order_relaxed));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            tot += job.tot[i];
            if (job.pk[i] > pk) pk = job.pk[i];
            ssq_merge_d(&sc, &ss, job.sc[i], job.ss[i]);
        }
        *tot_out = tot;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_photonics_nlse_f32(
    const float *field_in, const float *fiber_in, float *field_out,
    float *spec_out, float *metrics_out, const bm_photonics_nlse_params *params,
    bm_photonics_info *info)
{
    bm_status st = bm_photonics_nlse_params_check(params);
    if (st != BM_OK) return st;
    if (field_in == NULL || fiber_in == NULL || field_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_fft;
    int sh_f = (params->flags & BM_PHOTONICS_NLSE_FLAG_SHARED_FIBER) != 0u;
    size_t fb_len = (sh_f ? 1u : (size_t)B) * 24u;

    const ph_ptr_range outs[] = {
        {field_out, (size_t)B * N * 8u},
        {spec_out, spec_out ? (size_t)B * N * 8u : 0u},
        {metrics_out, metrics_out ? (size_t)B * 16u : 0u},
    };
    const ph_ptr_range ins[] = {
        {field_in, (size_t)B * N * 8u},
        {fiber_in, fb_len},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_photonics_cpu_nlse_range(
        field_in, fiber_in, field_out, spec_out, metrics_out, params, 0u, B,
        info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * (double)N * 2.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched 2D Photonic-Crystal Plane-Wave Expansion (PWE) Bands
// ---------------------------------------------------------------------------

// Reduces N x N complex Hermitian A to real symmetric tridiagonal (d, e).
// On exit, if Q_out != NULL, Q_out (row-major, cols are basis vectors) holds
// unitary Q such that Q^H * A_orig * Q = tridiag(d, e).
static void herm_tridiag_c64(c64 *A, double *d, double *e, c64 *Q_out,
                             uint32_t N)
{
    c64 tau_arr[BM_PHOTONICS_PWE_MAX_NPW];
    c64 v_buf[BM_PHOTONICS_PWE_MAX_NPW];
    c64 p_buf[BM_PHOTONICS_PWE_MAX_NPW];
    c64 w_buf[BM_PHOTONICS_PWE_MAX_NPW];
    // Store Householder vectors in strictly-lower triangle of A when Q_out != NULL
    e[0] = 0.0;
    for (uint32_t k = 0u; k + 1u < N; k++) {
        uint32_t m = N - 1u - k;
        // Read subdiagonal column k from conjugated upper-triangle row k
        c64 x0 = c_conj(A[(size_t)k * N + (k + 1u)]);
        double sig2 = 0.0;
        for (uint32_t i = 1u; i < m; i++) {
            sig2 += c_abs2(A[(size_t)k * N + (k + 1u + i)]);
        }
        double x0_abs2 = c_abs2(x0);
        if (sig2 == 0.0 && x0.im == 0.0) {
            e[k + 1u] = x0.re;
            tau_arr[k] = c_make(0.0, 0.0);
            continue;
        }
        double r = sqrt(x0_abs2 + sig2);
        double gamma = (x0.re <= 0.0) ? r : -r;
        e[k + 1u] = gamma;
        c64 tau = c_make((gamma - x0.re) / gamma, -x0.im / gamma);
        tau_arr[k] = tau;
        c64 denom = c_make(x0.re - gamma, x0.im);
        v_buf[0] = c_make(1.0, 0.0);
        for (uint32_t i = 1u; i < m; i++) {
            v_buf[i] = c_div(c_conj(A[(size_t)k * N + (k + 1u + i)]), denom);
            A[(size_t)(k + 1u + i) * N + k] = v_buf[i];
        }
        if (m == 1u) continue;

        // p = tau * A2 * v (using Hermitian upper/full A2)
        for (uint32_t i = 0u; i < m; i++) {
            double sr = 0.0, si = 0.0;
            const c64 *row = A + (size_t)(k + 1u + i) * N + (k + 1u);
            for (uint32_t j = 0u; j < m; j++) {
                c64 aij = (j >= i)
                              ? row[j]
                              : c_conj(A[(size_t)(k + 1u + j) * N + (k + 1u + i)]);
                sr += aij.re * v_buf[j].re - aij.im * v_buf[j].im;
                si += aij.re * v_buf[j].im + aij.im * v_buf[j].re;
            }
            p_buf[i] = c_mul(tau, c_make(sr, si));
        }
        // alpha_c = -0.5 * Re(conj(tau) * (v^H * p))
        c64 vhp = c_make(0.0, 0.0);
        for (uint32_t i = 0u; i < m; i++) {
            vhp.re += v_buf[i].re * p_buf[i].re + v_buf[i].im * p_buf[i].im;
            vhp.im += v_buf[i].re * p_buf[i].im - v_buf[i].im * p_buf[i].re;
        }
        double ac = -0.5 * (tau.re * vhp.re + tau.im * vhp.im);
        for (uint32_t i = 0u; i < m; i++) {
            w_buf[i] = c_make(p_buf[i].re + ac * v_buf[i].re,
                              p_buf[i].im + ac * v_buf[i].im);
        }
        // Hermitian rank-2 update on upper triangle of A2 (i <= j)
        for (uint32_t i = 0u; i < m; i++) {
            c64 *row = A + (size_t)(k + 1u + i) * N + (k + 1u);
            c64 vi = v_buf[i], wi = w_buf[i];
            for (uint32_t j = i; j < m; j++) {
                c64 wjc = c_conj(w_buf[j]);
                c64 vjc = c_conj(v_buf[j]);
                row[j].re -= (vi.re * wjc.re - vi.im * wjc.im) +
                             (wi.re * vjc.re - wi.im * vjc.im);
                row[j].im -= (vi.re * wjc.im + vi.im * wjc.re) +
                             (wi.re * vjc.im + wi.im * vjc.re);
            }
            row[i].im = 0.0;
        }
    }
    for (uint32_t i = 0u; i < N; i++) d[i] = A[(size_t)i * N + i].re;

    if (Q_out != NULL) {
        memset(Q_out, 0, (size_t)N * N * sizeof(c64));
        for (uint32_t i = 0u; i < N; i++) Q_out[(size_t)i * N + i] = c_make(1.0, 0.0);
        for (int k = (int)N - 2; k >= 0; k--) {
            c64 tau = tau_arr[k];
            if (tau.re == 0.0 && tau.im == 0.0) continue;
            uint32_t m = N - 1u - (uint32_t)k;
            v_buf[0] = c_make(1.0, 0.0);
            for (uint32_t i = 1u; i < m; i++) {
                v_buf[i] = A[(size_t)(k + 1 + (int)i) * N + (size_t)k];
            }
            // Q_sub <- (I - tau * v * v^H) * Q_sub for cols j = k+1 .. N-1
            for (uint32_t j = (uint32_t)k + 1u; j < N; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    c64 qij = Q_out[(size_t)(k + 1 + (int)i) * N + j];
                    sr += v_buf[i].re * qij.re + v_buf[i].im * qij.im;
                    si += v_buf[i].re * qij.im - v_buf[i].im * qij.re;
                }
                c64 sc = c_mul(tau, c_make(sr, si));
                for (uint32_t i = 0u; i < m; i++) {
                    c64 *qptr = &Q_out[(size_t)(k + 1 + (int)i) * N + j];
                    qptr->re -= v_buf[i].re * sc.re - v_buf[i].im * sc.im;
                    qptr->im -= v_buf[i].re * sc.im + v_buf[i].im * sc.re;
                }
            }
        }
    }
}

typedef struct pwe_job {
    const float *k_pts_in;
    const float *g_vecs_in;
    const float *eps_inv_in;
    float *freq_out;
    float *eigval_out;
    float *modes_out;
    const bm_photonics_pwe_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_parts;
    int want_stats;
    _Atomic uint32_t st;
    double tot[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
} pwe_job;

static void pwe_worker(void *ctx, uint32_t idx)
{
    pwe_job *j = (pwe_job *)ctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * idx) / j->n_parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / j->n_parts);
    const bm_photonics_pwe_params *p = j->p;
    uint32_t N = p->n_pw;
    uint32_t nb = p->n_bands == 0u ? N : p->n_bands;
    int real_sym = (p->flags & BM_PHOTONICS_PWE_FLAG_REAL_SYM) != 0u;
    int want_vec = j->modes_out != NULL;
    double freq_fac = (double)p->lattice_a / (2.0 * M_PI);

    // Check k_pts_in finiteness strictly
    if (neon_check_finite_arr(j->k_pts_in + (size_t)s0 * 2u,
                              (size_t)(s1 - s0) * 2u) != 0u) {
        st_or_atomic(&j->st, PH_ST_NONFINITE);
        return;
    }
    if (atomic_load_explicit(&j->st, memory_order_relaxed) != 0u) return;

    c64 *M_c = NULL;
    c64 *Q_c = NULL;
    double *M_r = NULL;
    if (real_sym) {
        M_r = (double *)malloc((size_t)N * N * sizeof(double));
        if (!M_r) {
            st_or_atomic(&j->st, PH_ST_MEMORY);
            return;
        }
    } else {
        M_c = (c64 *)malloc((size_t)N * N * sizeof(c64));
        if (want_vec) Q_c = (c64 *)malloc((size_t)N * N * sizeof(c64));
        if (!M_c || (want_vec && !Q_c)) {
            free(M_c); free(Q_c);
            st_or_atomic(&j->st, PH_ST_MEMORY);
            return;
        }
    }

    double d[BM_PHOTONICS_PWE_MAX_NPW], e[BM_PHOTONICS_PWE_MAX_NPW];
    double qx[BM_PHOTONICS_PWE_MAX_NPW], qy[BM_PHOTONICS_PWE_MAX_NPW];
    double qn[BM_PHOTONICS_PWE_MAX_NPW];
    uint32_t ord[BM_PHOTONICS_PWE_MAX_NPW];

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s0; b < s1; b++) {
        double kx = (double)j->k_pts_in[(size_t)b * 2u];
        double ky = (double)j->k_pts_in[(size_t)b * 2u + 1u];
        for (uint32_t m = 0u; m < N; m++) {
            qx[m] = kx + (double)j->g_vecs_in[(size_t)m * 2u];
            qy[m] = ky + (double)j->g_vecs_in[(size_t)m * 2u + 1u];
            qn[m] = hypot(qx[m], qy[m]);
        }

        double max_abs = 0.0;
        if (real_sym) {
            for (uint32_t m = 0u; m < N; m++) {
                for (uint32_t n = m; n < N; n++) {
                    double kfac = (p->pol == BM_PHOTONICS_PWE_TE)
                                      ? (qx[m] * qx[n] + qy[m] * qy[n])
                                      : (qn[m] * qn[n]);
                    double er = 0.5 * ((double)j->eps_inv_in[((size_t)m * N + n) * 2u] +
                                       (double)j->eps_inv_in[((size_t)n * N + m) * 2u]);
                    double v = kfac * er;
                    if (!isfinite((float)v)) {
                        free(M_r);
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                    M_r[(size_t)m * N + n] = v;
                    M_r[(size_t)n * N + m] = v;
                    double av = fabs(v);
                    if (av > max_abs) max_abs = av;
                }
            }
            if (max_abs == 0.0) {
                for (uint32_t m = 0u; m < N; m++) d[m] = 0.0;
                if (want_vec) {
                    memset(M_r, 0, (size_t)N * N * sizeof(double));
                    for (uint32_t m = 0u; m < N; m++) M_r[(size_t)m * N + m] = 1.0;
                }
            } else {
                double inv_s = 1.0 / max_abs;
                for (size_t i = 0u; i < (size_t)N * N; i++) M_r[i] *= inv_s;
                sym_tred2(M_r, d, e, N, want_vec);
                sym_tql2(d, e, want_vec ? M_r : NULL, NULL, N);
                for (uint32_t m = 0u; m < N; m++) d[m] *= max_abs;
            }
        } else {
            for (uint32_t m = 0u; m < N; m++) {
                for (uint32_t n = m; n < N; n++) {
                    double kfac = (p->pol == BM_PHOTONICS_PWE_TE)
                                      ? (qx[m] * qx[n] + qy[m] * qy[n])
                                      : (qn[m] * qn[n]);
                    size_t idx_mn = ((size_t)m * N + n) * 2u;
                    size_t idx_nm = ((size_t)n * N + m) * 2u;
                    double er = 0.5 * ((double)j->eps_inv_in[idx_mn] +
                                       (double)j->eps_inv_in[idx_nm]);
                    double ei = (m == n)
                                    ? 0.0
                                    : 0.5 * ((double)j->eps_inv_in[idx_mn + 1u] -
                                             (double)j->eps_inv_in[idx_nm + 1u]);
                    c64 val = c_make(kfac * er, kfac * ei);
                    if (!isfinite((float)val.re) || !isfinite((float)val.im)) {
                        free(M_c); free(Q_c);
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                    M_c[(size_t)m * N + n] = val;
                    M_c[(size_t)n * N + m] = c_conj(val);
                    double av = hypot(val.re, val.im);
                    if (av > max_abs) max_abs = av;
                }
            }
            if (max_abs == 0.0) {
                for (uint32_t m = 0u; m < N; m++) d[m] = 0.0;
                if (want_vec) {
                    memset(Q_c, 0, (size_t)N * N * sizeof(c64));
                    for (uint32_t m = 0u; m < N; m++) Q_c[(size_t)m * N + m] = c_make(1.0, 0.0);
                }
            } else {
                double inv_s = 1.0 / max_abs;
                for (size_t i = 0u; i < (size_t)N * N; i++) {
                    M_c[i].re *= inv_s;
                    M_c[i].im *= inv_s;
                }
                herm_tridiag_c64(M_c, d, e, want_vec ? Q_c : NULL, N);
                sym_tql2(d, e, NULL, want_vec ? Q_c : NULL, N);
                for (uint32_t m = 0u; m < N; m++) d[m] *= max_abs;
            }
        }

        // Sort eigenvalues ascending
        for (uint32_t m = 0u; m < N; m++) ord[m] = m;
        for (uint32_t m = 0u; m < nb; m++) {
            uint32_t best = m;
            for (uint32_t n = m + 1u; n < N; n++) {
                if (d[ord[n]] < d[ord[best]]) best = n;
            }
            uint32_t tmp = ord[m]; ord[m] = ord[best]; ord[best] = tmp;
        }

        float *fo = j->freq_out + (size_t)b * nb;
        float *eo = j->eigval_out ? (j->eigval_out + (size_t)b * nb) : NULL;
        for (uint32_t m = 0u; m < nb; m++) {
            double ev = d[ord[m]];
            double ev_pos = ev > 0.0 ? ev : 0.0;
            double freq = sqrt(ev_pos) * freq_fac;
            if (!isfinite((float)freq) || !isfinite((float)ev)) {
                free(M_r); free(M_c); free(Q_c);
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            fo[m] = (float)freq;
            if (eo != NULL) eo[m] = (float)ev;
            if (want_vec) {
                float *mo = j->modes_out + (((size_t)b * nb + m) * N) * 2u;
                uint32_t col = ord[m];
                if (real_sym) {
                    size_t pi = 0u;
                    double pv = -1.0;
                    for (uint32_t r = 0u; r < N; r++) {
                        double av = fabs(M_r[(size_t)r * N + col]);
                        if (av > pv) { pv = av; pi = r; }
                    }
                    double sgn = M_r[pi * N + col] < 0.0 ? -1.0 : 1.0;
                    for (uint32_t r = 0u; r < N; r++) {
                        mo[r * 2u] = (float)(sgn * M_r[(size_t)r * N + col]);
                        mo[r * 2u + 1u] = 0.0f;
                    }
                } else {
                    size_t pi = 0u;
                    double pv = -1.0;
                    for (uint32_t r = 0u; r < N; r++) {
                        double av = c_abs(Q_c[(size_t)r * N + col]);
                        if (av > pv) { pv = av; pi = r; }
                    }
                    c64 ph = c_make(1.0, 0.0);
                    if (pv > 0.0) {
                        c64 qmax = Q_c[pi * N + col];
                        ph = c_make(qmax.re / pv, -qmax.im / pv);
                    }
                    for (uint32_t r = 0u; r < N; r++) {
                        c64 qr = c_mul(Q_c[(size_t)r * N + col], ph);
                        mo[r * 2u] = (float)qr.re;
                        mo[r * 2u + 1u] = (float)qr.im;
                    }
                }
            }
            if (j->want_stats) {
                double v = (double)fo[m];
                tot += v;
                double av = fabs(v);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, v);
            }
        }
    }

    free(M_r); free(M_c); free(Q_c);
    j->tot[idx] = tot;
    j->sc[idx] = sc;
    j->ss[idx] = ss;
    j->pk[idx] = pk;
}

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_pwe_range(
    const float *k_pts_in, const float *g_vecs_in, const float *eps_inv_in,
    float *freq_out, float *eigval_out, float *modes_out,
    const bm_photonics_pwe_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t N = params->n_pw;
    uint32_t sh_st = 0u;
    sh_st |= neon_check_finite_arr(g_vecs_in, (size_t)N * 2u);
    sh_st |= neon_check_finite_arr(eps_inv_in, (size_t)N * N * 2u);
    if ((sh_st & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    for (uint32_t m = 0u; m < N; m++) {
        float diag_re = eps_inv_in[((size_t)m * N + m) * 2u];
        if (!valid_pos_f32(diag_re)) sh_st |= PH_ST_RANGE;
    }

    uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 4u);
    pwe_job job;
    memset(&job, 0, sizeof job);
    job.k_pts_in = k_pts_in;
    job.g_vecs_in = g_vecs_in;
    job.eps_inv_in = eps_inv_in;
    job.freq_out = freq_out;
    job.eigval_out = eigval_out;
    job.modes_out = modes_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.st, sh_st);

    if (n_parts <= 1u) {
        pwe_worker(&job, 0u);
    } else {
        bm_sme_pool_run(pwe_worker, &job, n_parts);
    }
    bm_status st = flags_to_status(atomic_load_explicit(&job.st, memory_order_relaxed));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            tot += job.tot[i];
            if (job.pk[i] > pk) pk = job.pk[i];
            ssq_merge_d(&sc, &ss, job.sc[i], job.ss[i]);
        }
        *tot_out = tot;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_photonics_pwe_f32(
    const float *k_pts_in, const float *g_vecs_in, const float *eps_inv_in,
    float *freq_out, float *eigval_out, float *modes_out,
    const bm_photonics_pwe_params *params, bm_photonics_info *info)
{
    bm_status st = bm_photonics_pwe_params_check(params);
    if (st != BM_OK) return st;
    if (k_pts_in == NULL || g_vecs_in == NULL || eps_inv_in == NULL ||
        freq_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t K = params->n_kpts, N = params->n_pw;
    uint32_t nb = params->n_bands == 0u ? N : params->n_bands;

    const ph_ptr_range outs[] = {
        {freq_out, (size_t)K * nb * 4u},
        {eigval_out, eigval_out ? (size_t)K * nb * 4u : 0u},
        {modes_out, modes_out ? (size_t)K * nb * N * 8u : 0u},
    };
    const ph_ptr_range ins[] = {
        {k_pts_in, (size_t)K * 8u},
        {g_vecs_in, (size_t)N * 8u},
        {eps_inv_in, (size_t)N * N * 8u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_photonics_cpu_pwe_range(
        k_pts_in, g_vecs_in, eps_inv_in, freq_out, eigval_out, modes_out,
        params, 0u, K, info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = K;
        info->aux_count = nb;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)K * (double)nb));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Silicon PIC S-Matrix, Clements MZI Mesh & Kerr Cavity TCMT
// ---------------------------------------------------------------------------

typedef struct circuit_job {
    const float *sweep_in;
    const float *mzi_in;
    const float *drive_in;
    const float *ring_in;
    float *smat_out;
    float *power_out;
    const bm_photonics_circuit_params *p;
    uint32_t b0;
    uint32_t b1;
    uint32_t n_parts;
    int want_stats;
    _Atomic uint32_t st;
    double tot[BM_SME_MAX_THREADS];
    double sc[BM_SME_MAX_THREADS];
    double ss[BM_SME_MAX_THREADS];
    double pk[BM_SME_MAX_THREADS];
} circuit_job;

static inline uint32_t validate_ring_arr(const float *r, uint32_t n)
{
    uint32_t nf = neon_check_finite_arr(r, (size_t)n * 4u);
    if (nf != 0u) return nf;
    for (uint32_t i = 0u; i < n; i++) {
        float r1 = r[i * 4u + 0u], r2 = r[i * 4u + 1u];
        float al = r[i * 4u + 2u], opd = r[i * 4u + 3u];
        if (!(r1 >= 1.17549435e-38f && r1 < 1.0f) ||
            !(r2 >= 1.17549435e-38f && r2 <= 1.0f) ||
            !(al >= 1.17549435e-38f && al <= 1.0f) || opd < 0.0f) {
            return PH_ST_RANGE;
        }
    }
    return 0u;
}

static inline uint32_t validate_mzi_arr(const float *m, uint32_t n_mzi)
{
    uint32_t nf = neon_check_finite_arr(m, (size_t)n_mzi * 4u);
    if (nf != 0u) return nf;
    for (uint32_t i = 0u; i < n_mzi; i++) {
        float eta = m[i * 4u + 3u];
        if (!(eta >= 1.17549435e-38f && eta <= 1.0f)) return PH_ST_RANGE;
    }
    return 0u;
}

// Pure ARM64 NEON 4-wide sincos (< 1.5 ULP for |x| <= 1e5, scalar fallback)
static inline void neon_sincos_f32(float32x4_t x, float32x4_t *s_out,
                                   float32x4_t *c_out)
{
    if (vmaxvq_f32(vabsq_f32(x)) > 1.0e5f) {
        float xv[4], sv[4], cv[4];
        vst1q_f32(xv, x);
        for (int k = 0; k < 4; k++) {
            sv[k] = sinf(xv[k]);
            cv[k] = cosf(xv[k]);
        }
        *s_out = vld1q_f32(sv);
        *c_out = vld1q_f32(cv);
        return;
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pio2_1 = vdupq_n_f32(1.5707962512969970703125f);
    const float32x4_t pio2_2 = vdupq_n_f32(7.54978941586159635335e-8f);
    const float32x4_t pio2_3 = vdupq_n_f32(5.39030252995776476554e-15f);
    float32x4_t qf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t qi = vcvtq_s32_f32(qf);
    float32x4_t r = vfmsq_f32(x, qf, pio2_1);
    r = vfmsq_f32(r, qf, pio2_2);
    r = vfmsq_f32(r, qf, pio2_3);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t ps = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), r2,
                               vdupq_n_f32(-1.9515295891e-4f));
    ps = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), r2, ps);
    float32x4_t sv = vfmaq_f32(r, vmulq_f32(r, r2), ps);
    float32x4_t pc = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), r2,
                               vdupq_n_f32(2.443315711809948e-5f));
    pc = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), r2, pc);
    float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), r2, vdupq_n_f32(-0.5f));
    cv = vfmaq_f32(cv, vmulq_f32(r2, r2), pc);
    uint32x4_t swap_m = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    float32x4_t s1 = vbslq_f32(swap_m, cv, sv);
    float32x4_t c1 = vbslq_f32(swap_m, sv, cv);
    uint32x4_t s_neg = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u));
    uint32x4_t c_neg = vtstq_u32(
        vreinterpretq_u32_s32(vaddq_s32(qi, vdupq_n_s32(1))), vdupq_n_u32(2u));
    uint32x4_t sign_bit = vdupq_n_u32(0x80000000u);
    *s_out = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(s1), vandq_u32(s_neg, sign_bit)));
    *c_out = vreinterpretq_f32_u32(
        veorq_u32(vreinterpretq_u32_f32(c1), vandq_u32(c_neg, sign_bit)));
}

static inline void eval_microring(double lam, const float *rp, c64 *t_th,
                                  c64 *t_dr)
{
    double r1 = (double)rp[0], r2 = (double)rp[1];
    double al = (double)rp[2], opd = (double)rp[3];
    double phi = (2.0 * M_PI) * (opd / lam);
    if (!isfinite((float)phi)) {
        *t_th = c_make((double)NAN, (double)NAN);
        *t_dr = c_make((double)NAN, (double)NAN);
        return;
    }
    c64 ephi = c_make(cos(phi), sin(phi));
    c64 ra_e = c_scale(ephi, r2 * al);
    c64 num_th = c_sub(c_make(r1, 0.0), ra_e);
    c64 den = c_sub(c_make(1.0, 0.0), c_scale(ra_e, r1));
    *t_th = c_div(num_th, den);
    if (r2 < 1.0) {
        double k1 = sqrt(fmax(0.0, 1.0 - r1 * r1));
        double k2 = sqrt(fmax(0.0, 1.0 - r2 * r2));
        double sqa = sqrt(al);
        c64 ehalf = c_make(cos(0.5 * phi), sin(0.5 * phi));
        c64 num_dr = c_scale(ehalf, -k1 * k2 * sqa);
        *t_dr = c_div(num_dr, den);
    } else {
        *t_dr = c_make(0.0, 0.0);
    }
}

static void circuit_worker(void *ctx, uint32_t idx)
{
    circuit_job *j = (circuit_job *)ctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * idx) / j->n_parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / j->n_parts);
    const bm_photonics_circuit_params *p = j->p;
    uint32_t N = p->n_ports;
    uint32_t n_mzi = (N * (N - 1u)) / 2u;
    int sh_m = (p->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH) != 0u;
    int sh_r = (p->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS) != 0u;
    int casc = (p->flags & BM_PHOTONICS_CIRCUIT_FLAG_CASCADE_RINGS) != 0u;

    // Validate per-sweep inputs strictly (NONFINITE > RANGE)
    uint32_t local_st = 0u;
    if (p->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
        for (uint32_t b = s0; b < s1; b++) {
            const float *sw = j->sweep_in + (size_t)b * 4u;
            uint32_t nf = neon_check_finite_arr(sw, 4u);
            if (nf != 0u) local_st |= nf;
            else if (!valid_pos_f32(sw[1]) || sw[2] < 0.0f) {
                local_st |= PH_ST_RANGE;
            }
            local_st |= neon_check_finite_arr(
                j->drive_in + (size_t)b * N * 4u, (size_t)N * 4u);
        }
    } else {
        for (uint32_t b = s0; b < s1; b++) {
            float lam = j->sweep_in[b];
            if (!isfinite(lam)) local_st |= PH_ST_NONFINITE;
            else if (!valid_pos_f32(lam) ||
                     !valid_pos_f32((float)((2.0 * M_PI) / (double)lam))) {
                local_st |= PH_ST_RANGE;
            }
            if ((p->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                 p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) && !sh_m) {
                local_st |= validate_mzi_arr(
                    j->mzi_in + (size_t)b * n_mzi * 4u, n_mzi);
                if (j->drive_in != NULL) {
                    local_st |= neon_check_finite_arr(
                        j->drive_in + (size_t)b * N, N);
                }
            }
            if ((p->kind == BM_PHOTONICS_CIRCUIT_RING ||
                 p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) && !sh_r) {
                local_st |= validate_ring_arr(
                    j->ring_in + (size_t)b * N * 4u, N);
            }
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&j->st, local_st);
        return;
    }
    if (atomic_load_explicit(&j->st, memory_order_relaxed) != 0u) return;

    float sr[BM_PHOTONICS_CIRCUIT_MAX_PORTS * BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float si[BM_PHOTONICS_CIRCUIT_MAX_PORTS * BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_th0[2048], sh_dsp[2048], sh_eta[2048];
    float sh_cph[2048], sh_sph[2048];
    float sh_op_c[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_op_s[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_r1[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_r2a[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_r12a[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    float sh_k12a[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    double sh_opd[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
    if ((p->kind == BM_PHOTONICS_CIRCUIT_MZI ||
         p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) &&
        s0 < s1) {
        if (sh_m) {
            uint32_t i = 0u;
            for (; i + 4u <= n_mzi; i += 4u) {
                float32x4x4_t mv = vld4q_f32(j->mzi_in + (size_t)i * 4u);
                vst1q_f32(sh_th0 + i, mv.val[0]);
                vst1q_f32(sh_dsp + i, mv.val[2]);
                vst1q_f32(sh_eta + i, mv.val[3]);
                float32x4_t sv, cv;
                neon_sincos_f32(mv.val[1], &sv, &cv);
                vst1q_f32(sh_sph + i, sv);
                vst1q_f32(sh_cph + i, cv);
            }
            for (; i < n_mzi; i++) {
                const float *mp = j->mzi_in + (size_t)i * 4u;
                sh_th0[i] = mp[0];
                sh_sph[i] = sinf(mp[1]);
                sh_cph[i] = cosf(mp[1]);
                sh_dsp[i] = mp[2];
                sh_eta[i] = mp[3];
            }
            if (j->drive_in != NULL) {
                uint32_t r = 0u;
                for (; r + 4u <= N; r += 4u) {
                    float32x4_t sv, cv;
                    neon_sincos_f32(vld1q_f32(j->drive_in + r), &sv, &cv);
                    vst1q_f32(sh_op_s + r, sv);
                    vst1q_f32(sh_op_c + r, cv);
                }
                for (; r < N; r++) {
                    sh_op_s[r] = sinf(j->drive_in[r]);
                    sh_op_c[r] = cosf(j->drive_in[r]);
                }
            }
        }
        if (p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING && sh_r) {
            for (uint32_t r = 0u; r < N; r++) {
                const float *rp = j->ring_in + (size_t)r * 4u;
                float r1 = rp[0], r2 = rp[1], al = rp[2];
                sh_r1[r] = r1;
                sh_r2a[r] = r2 * al;
                sh_r12a[r] = r1 * r2 * al;
                sh_k12a[r] = (r2 < 1.0f)
                                 ? (fmaxf(0.0f, 1.0f - r1 * r1) *
                                    fmaxf(0.0f, 1.0f - r2 * r2) * al)
                                 : 0.0f;
                sh_opd[r] = (double)rp[3];
            }
        }
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s0; b < s1; b++) {
        if (p->kind == BM_PHOTONICS_CIRCUIT_RING) {
            double lam = (double)j->sweep_in[b];
            const float *rb = sh_r ? j->ring_in : j->ring_in + (size_t)b * N * 4u;
            float *so = j->smat_out + (size_t)b * N * 4u;
            float *po = j->power_out ? (j->power_out + (size_t)b * N * 2u) : NULL;
            c64 acc_th = c_make(1.0, 0.0);
            for (uint32_t q = 0u; q < N; q++) {
                c64 t_th, t_dr;
                eval_microring(lam, rb + (size_t)q * 4u, &t_th, &t_dr);
                if (casc) {
                    acc_th = c_mul(acc_th, t_th);
                    t_th = acc_th;
                }
                so[q * 4u + 0u] = (float)t_th.re;
                so[q * 4u + 1u] = (float)t_th.im;
                so[q * 4u + 2u] = (float)t_dr.re;
                so[q * 4u + 3u] = (float)t_dr.im;
                if (!isfinite(so[q * 4u + 0u]) || !isfinite(so[q * 4u + 1u]) ||
                    !isfinite(so[q * 4u + 2u]) || !isfinite(so[q * 4u + 3u])) {
                    st_or_atomic(&j->st, PH_ST_NONFINITE);
                    return;
                }
                if (po != NULL) {
                    po[q * 2u + 0u] = (float)c_abs2(t_th);
                    po[q * 2u + 1u] = (float)c_abs2(t_dr);
                    if (!isfinite(po[q * 2u + 0u]) ||
                        !isfinite(po[q * 2u + 1u])) {
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                }
                if (j->want_stats) {
                    for (int k = 0; k < 4; k++) {
                        double v = (double)so[q * 4u + (uint32_t)k];
                        tot += v;
                        double av = fabs(v);
                        if (av > pk) pk = av;
                        ssq_add_d(&sc, &ss, v);
                    }
                }
            }
        } else if (p->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT) {
            const float *sw = j->sweep_in + (size_t)b * 4u;
            double delta = (double)sw[0];
            double gamma = (double)sw[1];
            double kappa = (double)sw[2];
            double g_kerr = (double)sw[3];
            double sqk = sqrt(kappa);
            double dt = (double)p->dt;
            uint32_t ns = p->n_steps;
            const float *dr = j->drive_in + (size_t)b * N * 4u;
            float *so = j->smat_out + (size_t)b * N * 4u;
            float *po = j->power_out ? (j->power_out + (size_t)b * N * 2u) : NULL;

            for (uint32_t q = 0u; q < N; q++) {
                c64 a = c_make((double)dr[q * 4u + 0u], (double)dr[q * 4u + 1u]);
                c64 sin_v = c_make((double)dr[q * 4u + 2u], (double)dr[q * 4u + 3u]);
                c64 drv = c_scale(sin_v, sqk);

                for (uint32_t s = 0u; s < ns; s++) {
                    // 4-stage classical RK4 for da/dt = (i*(delta - g*|a|^2) - gamma)*a + sqrt(kappa)*s_in
                    double a2_1 = c_abs2(a);
                    double om1 = delta - (g_kerr != 0.0 ? g_kerr * a2_1 : 0.0);
                    c64 k1 = {(-gamma * a.re - om1 * a.im) + drv.re,
                              (om1 * a.re - gamma * a.im) + drv.im};

                    c64 a2 = {a.re + 0.5 * dt * k1.re, a.im + 0.5 * dt * k1.im};
                    double a2_2 = c_abs2(a2);
                    double om2 = delta - (g_kerr != 0.0 ? g_kerr * a2_2 : 0.0);
                    c64 k2 = {(-gamma * a2.re - om2 * a2.im) + drv.re,
                              (om2 * a2.re - gamma * a2.im) + drv.im};

                    c64 a3 = {a.re + 0.5 * dt * k2.re, a.im + 0.5 * dt * k2.im};
                    double a2_3 = c_abs2(a3);
                    double om3 = delta - (g_kerr != 0.0 ? g_kerr * a2_3 : 0.0);
                    c64 k3 = {(-gamma * a3.re - om3 * a3.im) + drv.re,
                              (om3 * a3.re - gamma * a3.im) + drv.im};

                    c64 a4 = {a.re + dt * k3.re, a.im + dt * k3.im};
                    double a2_4 = c_abs2(a4);
                    double om4 = delta - (g_kerr != 0.0 ? g_kerr * a2_4 : 0.0);
                    c64 k4 = {(-gamma * a4.re - om4 * a4.im) + drv.re,
                              (om4 * a4.re - gamma * a4.im) + drv.im};

                    double c6 = dt / 6.0;
                    a.re += c6 * (k1.re + 2.0 * k2.re + 2.0 * k3.re + k4.re);
                    a.im += c6 * (k1.im + 2.0 * k2.im + 2.0 * k3.im + k4.im);
                }

                c64 sout = c_sub(sin_v, c_scale(a, sqk));
                if (!isfinite((float)a.re) || !isfinite((float)a.im) ||
                    !isfinite((float)sout.re) || !isfinite((float)sout.im)) {
                    st_or_atomic(&j->st, PH_ST_NONFINITE);
                    return;
                }
                so[q * 4u + 0u] = (float)a.re;
                so[q * 4u + 1u] = (float)a.im;
                so[q * 4u + 2u] = (float)sout.re;
                so[q * 4u + 3u] = (float)sout.im;
                if (po != NULL) {
                    po[q * 2u + 0u] = (float)c_abs2(a);
                    po[q * 2u + 1u] = (float)c_abs2(sout);
                }
                if (j->want_stats) {
                    for (int k = 0; k < 4; k++) {
                        double v = (double)so[q * 4u + (uint32_t)k];
                        tot += v;
                        double av = fabs(v);
                        if (av > pk) pk = av;
                        ssq_add_d(&sc, &ss, v);
                    }
                }
            }
        } else {
            // MZI or MZI_RING: N x N Clements rectangular MZI mesh (NEON SoA f32)
            double lam = (double)j->sweep_in[b];
            float dlam_f = j->sweep_in[b] - p->lambda_ref;
            double dlam = lam - (double)p->lambda_ref;
            const float *mb = sh_m ? j->mzi_in : j->mzi_in + (size_t)b * n_mzi * 4u;
            const float *pb = j->drive_in
                                  ? (sh_m ? j->drive_in : j->drive_in + (size_t)b * N)
                                  : NULL;

            float t00r_v[2048], t00i_v[2048], t01_v[2048];
            float t10r_v[2048], t10i_v[2048], t11_v[2048];
            {
                float32x4_t vdlam = vdupq_n_f32(dlam_f);
                float32x4_t vhalf = vdupq_n_f32(0.5f);
                uint32x4_t th_ok = vdupq_n_u32(~0u);
                uint32_t i = 0u;
                if (sh_m) {
                    for (; i + 4u <= n_mzi; i += 4u) {
                        float32x4_t th0 = vld1q_f32(sh_th0 + i);
                        float32x4_t dsp = vld1q_f32(sh_dsp + i);
                        float32x4_t eta = vld1q_f32(sh_eta + i);
                        float32x4_t cph = vld1q_f32(sh_cph + i);
                        float32x4_t sph = vld1q_f32(sh_sph + i);
                        float32x4_t th = vfmaq_f32(th0, dsp, vdlam);
                        float32x4_t dz = vsubq_f32(th, th);
                        th_ok = vandq_u32(th_ok, vceqq_f32(dz, dz));
                        float32x4_t sth, cth;
                        neon_sincos_f32(vmulq_f32(vhalf, th), &sth, &cth);
                        float32x4_t ec = vmulq_f32(eta, cth);
                        float32x4_t es = vmulq_f32(eta, sth);
                        vst1q_f32(t00r_v + i, vmulq_f32(ec, cph));
                        vst1q_f32(t00i_v + i, vmulq_f32(ec, sph));
                        vst1q_f32(t01_v + i, vnegq_f32(es));
                        vst1q_f32(t10r_v + i, vmulq_f32(es, cph));
                        vst1q_f32(t10i_v + i, vmulq_f32(es, sph));
                        vst1q_f32(t11_v + i, ec);
                    }
                } else {
                    for (; i + 4u <= n_mzi; i += 4u) {
                        float32x4x4_t mv = vld4q_f32(mb + (size_t)i * 4u);
                        float32x4_t th = vfmaq_f32(mv.val[0], mv.val[2], vdlam);
                        float32x4_t dz = vsubq_f32(th, th);
                        th_ok = vandq_u32(th_ok, vceqq_f32(dz, dz));
                        float32x4_t sth, cth, sph, cph;
                        neon_sincos_f32(vmulq_f32(vhalf, th), &sth, &cth);
                        neon_sincos_f32(mv.val[1], &sph, &cph);
                        float32x4_t ec = vmulq_f32(mv.val[3], cth);
                        float32x4_t es = vmulq_f32(mv.val[3], sth);
                        vst1q_f32(t00r_v + i, vmulq_f32(ec, cph));
                        vst1q_f32(t00i_v + i, vmulq_f32(ec, sph));
                        vst1q_f32(t01_v + i, vnegq_f32(es));
                        vst1q_f32(t10r_v + i, vmulq_f32(es, cph));
                        vst1q_f32(t10i_v + i, vmulq_f32(es, sph));
                        vst1q_f32(t11_v + i, ec);
                    }
                }
                if (vminvq_u32(th_ok) == 0u) {
                    st_or_atomic(&j->st, PH_ST_NONFINITE);
                    return;
                }
                for (; i < n_mzi; i++) {
                    const float *mp = mb + (size_t)i * 4u;
                    float th_f = (float)((double)mp[0] +
                                         (mp[2] != 0.0f ? (double)mp[2] * dlam : 0.0));
                    if (!isfinite(th_f)) {
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                    float c_th = mp[3] * cosf(0.5f * th_f);
                    float s_th = mp[3] * sinf(0.5f * th_f);
                    float c_ph = sh_m ? sh_cph[i] : cosf(mp[1]);
                    float s_ph = sh_m ? sh_sph[i] : sinf(mp[1]);
                    t00r_v[i] = c_th * c_ph;
                    t00i_v[i] = c_th * s_ph;
                    t01_v[i] = -s_th;
                    t10r_v[i] = s_th * c_ph;
                    t10i_v[i] = s_th * s_ph;
                    t11_v[i] = c_th;
                }
            }

            // Initialize S = I_N (SoA row-major)
            memset(sr, 0, (size_t)N * N * sizeof(float));
            memset(si, 0, (size_t)N * N * sizeof(float));
            for (uint32_t i = 0u; i < N; i++) sr[(size_t)i * N + i] = 1.0f;

            // Apply N alternating layers of 2x2 Clements MZI blocks (4-wide NEON)
            uint32_t mzi_idx = 0u;
            for (uint32_t lay = 0u; lay < N; lay++) {
                uint32_t start = lay & 1u;
                for (uint32_t r0 = start; r0 + 1u < N; r0 += 2u) {
                    float t00r = t00r_v[mzi_idx], t00i = t00i_v[mzi_idx];
                    float t01 = t01_v[mzi_idx];
                    float t10r = t10r_v[mzi_idx], t10i = t10i_v[mzi_idx];
                    float t11 = t11_v[mzi_idx];
                    mzi_idx++;

                    float *r0r = sr + (size_t)r0 * N;
                    float *r0i = si + (size_t)r0 * N;
                    float *r1r = sr + (size_t)(r0 + 1u) * N;
                    float *r1i = si + (size_t)(r0 + 1u) * N;
                    float32x4_t vt00r = vdupq_n_f32(t00r), vt00i = vdupq_n_f32(t00i);
                    float32x4_t vt01 = vdupq_n_f32(t01);
                    float32x4_t vt10r = vdupq_n_f32(t10r), vt10i = vdupq_n_f32(t10i);
                    float32x4_t vt11 = vdupq_n_f32(t11);
                    uint32_t c = 0u;
                    for (; c + 4u <= N; c += 4u) {
                        float32x4_t ur = vld1q_f32(r0r + c), ui = vld1q_f32(r0i + c);
                        float32x4_t vr = vld1q_f32(r1r + c), vi = vld1q_f32(r1i + c);
                        float32x4_t nr0 = vfmaq_f32(
                            vfmsq_f32(vmulq_f32(vt00r, ur), vt00i, ui), vt01, vr);
                        float32x4_t ni0 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(vt00r, ui), vt00i, ur), vt01, vi);
                        float32x4_t nr1 = vfmaq_f32(
                            vfmsq_f32(vmulq_f32(vt10r, ur), vt10i, ui), vt11, vr);
                        float32x4_t ni1 = vfmaq_f32(
                            vfmaq_f32(vmulq_f32(vt10r, ui), vt10i, ur), vt11, vi);
                        vst1q_f32(r0r + c, nr0);
                        vst1q_f32(r0i + c, ni0);
                        vst1q_f32(r1r + c, nr1);
                        vst1q_f32(r1i + c, ni1);
                    }
                    for (; c < N; c++) {
                        float ur = r0r[c], ui = r0i[c], vr = r1r[c], vi = r1i[c];
                        r0r[c] = (t00r * ur - t00i * ui) + t01 * vr;
                        r0i[c] = (t00r * ui + t00i * ur) + t01 * vi;
                        r1r[c] = (t10r * ur - t10i * ui) + t11 * vr;
                        r1i[c] = (t10r * ui + t10i * ur) + t11 * vi;
                    }
                }
            }

            // Combined output phase screen + optional per-port microring filter bank (4-wide NEON)
            float row_fr[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
            float row_fi[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
            float drop_T[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
            int have_row_scale = (pb != NULL || p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
            if (have_row_scale) {
                float op_c_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                float op_s_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                const float *opc = sh_m ? sh_op_c : op_c_loc;
                const float *ops = sh_m ? sh_op_s : op_s_loc;
                if (pb != NULL && !sh_m) {
                    uint32_t r = 0u;
                    for (; r + 4u <= N; r += 4u) {
                        float32x4_t sv, cv;
                        neon_sincos_f32(vld1q_f32(pb + r), &sv, &cv);
                        vst1q_f32(op_s_loc + r, sv);
                        vst1q_f32(op_c_loc + r, cv);
                    }
                    for (; r < N; r++) {
                        op_s_loc[r] = sinf(pb[r]);
                        op_c_loc[r] = cosf(pb[r]);
                    }
                }
                if (p->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) {
                    const float *rb =
                        sh_r ? j->ring_in : j->ring_in + (size_t)b * N * 4u;
                    float phi_red[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                    float r1_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                    float r2a_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                    float r12a_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                    float k12a_loc[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
                    const float *p_r1 = sh_r ? sh_r1 : r1_loc;
                    const float *p_r2a = sh_r ? sh_r2a : r2a_loc;
                    const float *p_r12a = sh_r ? sh_r12a : r12a_loc;
                    const float *p_k12a = sh_r ? sh_k12a : k12a_loc;
                    double inv_lam = 1.0 / lam;
                    for (uint32_t r = 0u; r < N; r++) {
                        double opd = sh_r ? sh_opd[r] : (double)rb[(size_t)r * 4u + 3u];
                        double cyc = opd * inv_lam;
                        double phi_d = (2.0 * M_PI) * cyc;
                        if (!isfinite((float)phi_d)) {
                            st_or_atomic(&j->st, PH_ST_NONFINITE);
                            return;
                        }
                        phi_red[r] = (float)((2.0 * M_PI) * (cyc - rint(cyc)));
                        if (!sh_r) {
                            const float *rp = rb + (size_t)r * 4u;
                            float r1 = rp[0], r2 = rp[1], al = rp[2];
                            r1_loc[r] = r1;
                            r2a_loc[r] = r2 * al;
                            r12a_loc[r] = r1 * r2 * al;
                            k12a_loc[r] = (r2 < 1.0f)
                                              ? (fmaxf(0.0f, 1.0f - r1 * r1) *
                                                 fmaxf(0.0f, 1.0f - r2 * r2) * al)
                                              : 0.0f;
                        }
                    }
                    uint32_t r = 0u;
                    float32x4_t vone = vdupq_n_f32(1.0f);
                    for (; r + 4u <= N; r += 4u) {
                        float32x4_t ep_s, ep_c;
                        neon_sincos_f32(vld1q_f32(phi_red + r), &ep_s, &ep_c);
                        float32x4_t vr1 = vld1q_f32(p_r1 + r);
                        float32x4_t vr2a = vld1q_f32(p_r2a + r);
                        float32x4_t vr12a = vld1q_f32(p_r12a + r);
                        float32x4_t vk12a = vld1q_f32(p_k12a + r);
                        float32x4_t dr = vfmsq_f32(vone, vr12a, ep_c);
                        float32x4_t di = vnegq_f32(vmulq_f32(vr12a, ep_s));
                        float32x4_t dm = vfmaq_f32(vmulq_f32(dr, dr), di, di);
                        float32x4_t nr = vfmsq_f32(vr1, vr2a, ep_c);
                        float32x4_t ni = vnegq_f32(vmulq_f32(vr2a, ep_s));
                        float32x4_t thr = vdivq_f32(
                            vfmaq_f32(vmulq_f32(nr, dr), ni, di), dm);
                        float32x4_t thi = vdivq_f32(
                            vfmsq_f32(vmulq_f32(ni, dr), nr, di), dm);
                        float32x4_t tdr = vdivq_f32(vk12a, dm);
                        if (pb != NULL) {
                            float32x4_t oc = vld1q_f32(opc + r);
                            float32x4_t os = vld1q_f32(ops + r);
                            float32x4_t fr = vfmsq_f32(vmulq_f32(oc, thr), os, thi);
                            float32x4_t fi = vfmaq_f32(vmulq_f32(oc, thi), os, thr);
                            vst1q_f32(row_fr + r, fr);
                            vst1q_f32(row_fi + r, fi);
                        } else {
                            vst1q_f32(row_fr + r, thr);
                            vst1q_f32(row_fi + r, thi);
                        }
                        vst1q_f32(drop_T + r, tdr);
                    }
                    for (; r < N; r++) {
                        float ec = cosf(phi_red[r]), es = sinf(phi_red[r]);
                        float dr = 1.0f - p_r12a[r] * ec;
                        float di = -p_r12a[r] * es;
                        float dm = dr * dr + di * di;
                        float nr = p_r1[r] - p_r2a[r] * ec;
                        float ni = -p_r2a[r] * es;
                        float thr = (nr * dr + ni * di) / dm;
                        float thi = (ni * dr - nr * di) / dm;
                        if (pb != NULL) {
                            row_fr[r] = opc[r] * thr - ops[r] * thi;
                            row_fi[r] = opc[r] * thi + ops[r] * thr;
                        } else {
                            row_fr[r] = thr;
                            row_fi[r] = thi;
                        }
                        drop_T[r] = p_k12a[r] / dm;
                    }
                } else {
                    for (uint32_t r = 0u; r < N; r++) {
                        row_fr[r] = opc[r];
                        row_fi[r] = ops[r];
                        drop_T[r] = 0.0f;
                    }
                }
            } else {
                for (uint32_t r = 0u; r < N; r++) drop_T[r] = 0.0f;
            }

            float col_n2[BM_PHOTONICS_CIRCUIT_MAX_PORTS];
            if (j->power_out != NULL) {
                memset(col_n2, 0, (size_t)N * sizeof(float));
            }
            float *so = j->smat_out + (size_t)b * N * N * 2u;
            uint32x4_t ok_acc = vdupq_n_u32(~0u);
            for (uint32_t r = 0u; r < N; r++) {
                const float *rr = sr + (size_t)r * N;
                const float *ri = si + (size_t)r * N;
                float *dst = so + (size_t)r * N * 2u;
                float fr = have_row_scale ? row_fr[r] : 1.0f;
                float fi = have_row_scale ? row_fi[r] : 0.0f;
                float32x4_t vfr = vdupq_n_f32(fr), vfi = vdupq_n_f32(fi);
                uint32_t c = 0u;
                for (; c + 4u <= N; c += 4u) {
                    float32x4_t xr = vld1q_f32(rr + c), xi = vld1q_f32(ri + c);
                    float32x4_t yr = have_row_scale
                                         ? vfmsq_f32(vmulq_f32(vfr, xr), vfi, xi)
                                         : xr;
                    float32x4_t yi = have_row_scale
                                         ? vfmaq_f32(vmulq_f32(vfr, xi), vfi, xr)
                                         : xi;
                    float32x4_t zr = vsubq_f32(yr, yr);
                    float32x4_t zi = vsubq_f32(yi, yi);
                    ok_acc = vandq_u32(ok_acc, vandq_u32(vceqq_f32(zr, zr),
                                                         vceqq_f32(zi, zi)));
                    float32x4x2_t pair = {{yr, yi}};
                    vst2q_f32(dst + c * 2u, pair);
                    if (j->power_out != NULL) {
                        float32x4_t cn = vld1q_f32(col_n2 + c);
                        cn = vfmaq_f32(vfmaq_f32(cn, yr, yr), yi, yi);
                        vst1q_f32(col_n2 + c, cn);
                    }
                }
                for (; c < N; c++) {
                    float xr = rr[c], xi = ri[c];
                    float yr = have_row_scale ? (fr * xr - fi * xi) : xr;
                    float yi = have_row_scale ? (fr * xi + fi * xr) : xi;
                    if (!isfinite(yr) || !isfinite(yi)) {
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                    dst[c * 2u + 0u] = yr;
                    dst[c * 2u + 1u] = yi;
                    if (j->power_out != NULL) {
                        col_n2[c] += yr * yr + yi * yi;
                    }
                }
            }
            if (vminvq_u32(ok_acc) == 0u) {
                st_or_atomic(&j->st, PH_ST_NONFINITE);
                return;
            }
            if (j->want_stats) {
                size_t nn2 = (size_t)N * N * 2u;
                for (size_t i = 0u; i < nn2; i++) {
                    double v = (double)so[i];
                    tot += v;
                    double av = fabs(v);
                    if (av > pk) pk = av;
                    ssq_add_d(&sc, &ss, v);
                }
            }
            if (j->power_out != NULL) {
                float *po = j->power_out + (size_t)b * N * 2u;
                for (uint32_t c = 0u; c < N; c++) {
                    if (!isfinite(col_n2[c]) || !isfinite(drop_T[c])) {
                        st_or_atomic(&j->st, PH_ST_NONFINITE);
                        return;
                    }
                    po[c * 2u + 0u] = col_n2[c];
                    po[c * 2u + 1u] = drop_T[c];
                }
            }
        }
    }

    j->tot[idx] = tot;
    j->sc[idx] = sc;
    j->ss[idx] = ss;
    j->pk[idx] = pk;
}

PHOTONICS_HIDDEN bm_status bm_photonics_cpu_circuit_range(
    const float *sweep_in, const float *mzi_in, const float *drive_in,
    const float *ring_in, float *smat_out, float *power_out,
    const bm_photonics_circuit_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t N = params->n_ports;
    uint32_t n_mzi = (N * (N - 1u)) / 2u;
    int sh_m = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH) != 0u;
    int sh_r = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS) != 0u;

    uint32_t sh_st = 0u;
    if ((params->kind == BM_PHOTONICS_CIRCUIT_MZI ||
         params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) && sh_m) {
        sh_st |= validate_mzi_arr(mzi_in, n_mzi);
        if (drive_in != NULL) sh_st |= neon_check_finite_arr(drive_in, N);
    }
    if ((params->kind == BM_PHOTONICS_CIRCUIT_RING ||
         params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING) && sh_r) {
        sh_st |= validate_ring_arr(ring_in, N);
    }
    if ((sh_st & PH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    uint32_t span = b1 - b0;
    uint32_t n_parts = resolve_threads(params->threads, span, 8u);
    circuit_job job;
    memset(&job, 0, sizeof job);
    job.sweep_in = sweep_in;
    job.mzi_in = mzi_in;
    job.drive_in = drive_in;
    job.ring_in = ring_in;
    job.smat_out = smat_out;
    job.power_out = power_out;
    job.p = params;
    job.b0 = b0;
    job.b1 = b1;
    job.n_parts = n_parts;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.st, sh_st);

    if (n_parts <= 1u) {
        circuit_worker(&job, 0u);
    } else {
        bm_sme_pool_run(circuit_worker, &job, n_parts);
    }
    bm_status st = flags_to_status(atomic_load_explicit(&job.st, memory_order_relaxed));
    if (st != BM_OK) return st;

    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t i = 0u; i < n_parts; i++) {
            tot += job.tot[i];
            if (job.pk[i] > pk) pk = job.pk[i];
            ssq_merge_d(&sc, &ss, job.sc[i], job.ss[i]);
        }
        *tot_out = tot;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_photonics_circuit_f32(
    const float *sweep_in, const float *mzi_in, const float *drive_in,
    const float *ring_in, float *smat_out, float *power_out,
    const bm_photonics_circuit_params *params, bm_photonics_info *info)
{
    bm_status st = bm_photonics_circuit_params_check(params);
    if (st != BM_OK) return st;
    if (sweep_in == NULL || smat_out == NULL) return BM_ERR_ARG;

    uint32_t B = params->n_sweeps, N = params->n_ports;
    uint32_t n_mzi = (N * (N - 1u)) / 2u;
    int sh_m = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_MESH) != 0u;
    int sh_r = (params->flags & BM_PHOTONICS_CIRCUIT_FLAG_SHARED_RINGS) != 0u;
    int need_mzi = (params->kind == BM_PHOTONICS_CIRCUIT_MZI ||
                    params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
    int need_ring = (params->kind == BM_PHOTONICS_CIRCUIT_RING ||
                     params->kind == BM_PHOTONICS_CIRCUIT_MZI_RING);
    int is_kerr = (params->kind == BM_PHOTONICS_CIRCUIT_KERR_TCMT);

    if (need_mzi && mzi_in == NULL) return BM_ERR_ARG;
    if (need_ring && ring_in == NULL) return BM_ERR_ARG;
    if (is_kerr && drive_in == NULL) return BM_ERR_ARG;

    size_t sw_len = is_kerr ? (size_t)B * 16u : (size_t)B * 4u;
    size_t mzi_len = need_mzi ? (sh_m ? 1u : (size_t)B) * n_mzi * 16u : 0u;
    size_t drv_len = is_kerr
                         ? (size_t)B * N * 16u
                         : (need_mzi && drive_in != NULL
                                ? (sh_m ? 1u : (size_t)B) * N * 4u
                                : 0u);
    size_t rng_len = need_ring ? (sh_r ? 1u : (size_t)B) * N * 16u : 0u;
    size_t out_floats = need_mzi ? (size_t)B * N * N * 2u : (size_t)B * N * 4u;

    const ph_ptr_range outs[] = {
        {smat_out, out_floats * 4u},
        {power_out, power_out ? (size_t)B * N * 8u : 0u},
    };
    const ph_ptr_range ins[] = {
        {sweep_in, sw_len},
        {mzi_in, mzi_len},
        {drive_in, drv_len},
        {ring_in, rng_len},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_photonics_cpu_circuit_range(
        sweep_in, mzi_in, drive_in, ring_in, smat_out, power_out, params, 0u, B,
        info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = is_kerr ? params->n_steps : 0u;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / (double)out_floats);
        info->output_peak = pk;
    }
    return BM_OK;
}
