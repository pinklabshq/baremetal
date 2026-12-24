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

#include <baremetal/fracture.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational fracture mechanics engine across
// 2D phase-field brittle fracture (AT1/AT2 Miehe spectral split), 2D/3D
// bond-based and ordinary state-based peridynamics, batched LEFM domain
// J-integral and M-integral SIF extraction, batched Paris/Walker/NASGRO +
// Wheeler fatigue RUL, batched bilinear BK and Xu-Needleman cohesive zones,
// and 2D half-space FFT Boussinesq-Cerruti Polonsky-Keer elastic contact.
// Emits zero SVE instructions and contains zero Apple compute framework calls.

#define FRACTURE_HIDDEN __attribute__((visibility("hidden")))

#define FR_ST_NONFINITE 1u
#define FR_ST_RANGE 2u
#define FR_ST_MEMORY 4u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status, Validation & Norm Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_fr_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_fr_pcores = 1u;

static void detect_fr_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_FRACTURE_MAX_THREADS) cores = BM_FRACTURE_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_fr_pcores = cores;
}

FRACTURE_HIDDEN uint32_t bm_fracture_pcores(void)
{
    pthread_once(&g_fr_pcores_once, detect_fr_pcores);
    return g_fr_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_fracture_pcores() : requested;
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
    if ((f & FR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & FR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & FR_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Strict >= FLT_MIN check matching Apple G16 Metal FP32 FTZ boundary.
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

typedef struct fr_ptr_range {
    const void *ptr;
    size_t len;
} fr_ptr_range;

static int check_ptr_overlaps(const fr_ptr_range *outs, size_t n_outs,
                              const fr_ptr_range *ins, size_t n_ins)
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

// NEON finite scanner: tests vceqq_f32 before any vminq/vmaxq.
static uint32_t neon_check_finite_arr(const float *a, size_t n)
{
    size_t i = 0u;
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(a + i);
        float32x4_t diff = vsubq_f32(v, v);
        uint32x4_t ok = vceqq_f32(diff, zero);
        if (vminvq_u32(ok) == 0u) return FR_ST_NONFINITE;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return FR_ST_NONFINITE;
    }
    return 0u;
}

static float safe_hypot2_f(float a, float b)
{
    float aa = fabsf(a), bb = fabsf(b);
    float mx = aa > bb ? aa : bb;
    if (mx == 0.0f) return 0.0f;
    float ra = aa / mx, rb = bb / mx;
    return mx * sqrtf(ra * ra + rb * rb);
}

static float safe_hypot3_f(float a, float b, float c)
{
    float aa = fabsf(a), bb = fabsf(b), cc = fabsf(c);
    float mx = aa > bb ? aa : bb;
    if (cc > mx) mx = cc;
    if (mx == 0.0f) return 0.0f;
    float ra = aa / mx, rb = bb / mx, rc = cc / mx;
    return mx * sqrtf(ra * ra + rb * rb + rc * rc);
}

static void host_scan_stats_f32(const float *a, size_t n, size_t stride,
                                double *tot_out, double *sc_out,
                                double *ss_out, double *pk_out)
{
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i * stride];
        tot += v;
        double av = fabs(v);
        if (av > pk) pk = av;
        ssq_add_d(&sc, &ss, v);
    }
    if (tot_out != NULL) *tot_out = tot;
    *sc_out = sc;
    *ss_out = ss;
    *pk_out = pk;
}

// ---------------------------------------------------------------------------
// Parameter Validators (Strict ARG > NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------

bm_status bm_fracture_phasefield_params_check(
    const bm_fracture_phasefield_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->nx < BM_FRACTURE_PF_MIN_N || p->nx > BM_FRACTURE_PF_MAX_N ||
        p->ny < BM_FRACTURE_PF_MIN_N || p->ny > BM_FRACTURE_PF_MAX_N) {
        return BM_ERR_ARG;
    }
    if (p->model != BM_FRACTURE_PF_AT2 && p->model != BM_FRACTURE_PF_AT1) {
        return BM_ERR_ARG;
    }
    if (p->n_stagger < 1u || p->n_stagger > BM_FRACTURE_PF_MAX_STAGGER ||
        p->disp_iters < 1u || p->disp_iters > BM_FRACTURE_PF_MAX_ITERS ||
        p->dmg_iters < 1u || p->dmg_iters > BM_FRACTURE_PF_MAX_ITERS) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~(BM_FRACTURE_PF_FLAG_PLANE_STRESS |
                      BM_FRACTURE_PF_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->young_mod) ||
        !isfinite(p->poisson) || !isfinite(p->gc) || !isfinite(p->l0) ||
        !isfinite(p->k_res) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dx) || !valid_pos_f32(p->dy) ||
        !valid_pos_f32(p->young_mod) || !valid_pos_f32(p->gc) ||
        !valid_pos_f32(p->l0) || p->poisson <= -0.99f || p->poisson >= 0.499f ||
        p->k_res < 0.0f || p->k_res > 1.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_prod_f32(p->dx, p->dy) ||
        !valid_pos_prod_f32(p->dx, p->dx) ||
        !valid_pos_prod_f32(p->dy, p->dy) ||
        !valid_pos_prod_f32(p->gc, p->l0) ||
        !valid_pos_f32(p->gc / p->l0) ||
        !valid_pos_f32(p->dx / p->dy) ||
        !valid_pos_f32(p->dy / p->dx)) {
        return BM_ERR_RANGE;
    }
    float mu = p->young_mod / (2.0f * (1.0f + p->poisson));
    float lam = (p->flags & BM_FRACTURE_PF_FLAG_PLANE_STRESS)
                    ? (p->young_mod * p->poisson) /
                          (1.0f - p->poisson * p->poisson)
                    : (p->young_mod * p->poisson) /
                          ((1.0f + p->poisson) * (1.0f - 2.0f * p->poisson));
    if (!valid_pos_f32(mu) || !isfinite(lam) ||
        !valid_pos_f32(lam + 2.0f * mu)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fracture_peridyn_params_check(const bm_fracture_peridyn_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_particles < 2u || p->n_particles > BM_FRACTURE_PD_MAX_PARTICLES ||
        p->n_bonds < 1u || p->n_bonds > BM_FRACTURE_PD_MAX_BONDS) {
        return BM_ERR_ARG;
    }
    if (p->dim != 2u && p->dim != 3u) return BM_ERR_ARG;
    if (p->model != BM_FRACTURE_PD_BOND && p->model != BM_FRACTURE_PD_OSB) {
        return BM_ERR_ARG;
    }
    if (p->n_steps > BM_FRACTURE_PD_MAX_STEPS) return BM_ERR_ARG;
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~(BM_FRACTURE_PD_FLAG_PLANE_STRESS |
                      BM_FRACTURE_PD_FLAG_NO_BREAK)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->young_mod) || !isfinite(p->poisson) ||
        !isfinite(p->horizon) || !isfinite(p->thickness) || !isfinite(p->s0) ||
        !isfinite(p->density) || !isfinite(p->dt) || !isfinite(p->damping)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->young_mod) || p->poisson <= -0.99f ||
        p->poisson >= 0.499f || !valid_pos_f32(p->horizon) || p->s0 < 0.0f ||
        p->damping < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->s0 > 0.0f && !valid_pos_f32(p->s0)) return BM_ERR_RANGE;
    if (p->dim == 2u && !valid_pos_f32(p->thickness)) return BM_ERR_RANGE;
    if (p->n_steps > 0u) {
        if (!valid_pos_f32(p->density) || !valid_pos_f32(p->dt)) {
            return BM_ERR_RANGE;
        }
        if (!valid_pos_f32(p->dt / p->density)) return BM_ERR_RANGE;
        if (p->damping > 0.0f && !isfinite(p->damping * p->dt)) {
            return BM_ERR_RANGE;
        }
    } else if (p->density < 0.0f || p->dt < 0.0f) {
        return BM_ERR_RANGE;
    }
    float d2 = p->horizon * p->horizon;
    if (!valid_pos_f32(d2)) return BM_ERR_RANGE;
    if (p->model == BM_FRACTURE_PD_BOND) {
        double c_d = 0.0;
        if (p->dim == 3u) {
            double k_mod =
                (double)p->young_mod / (3.0 * (1.0 - 2.0 * (double)p->poisson));
            double d4 = (double)d2 * (double)d2;
            c_d = (18.0 * k_mod) / (M_PI * d4);
        } else {
            double d3 = (double)d2 * (double)p->horizon;
            if ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u) {
                c_d = (9.0 * (double)p->young_mod) /
                      (M_PI * (double)p->thickness * d3);
            } else {
                c_d = (48.0 * (double)p->young_mod) /
                      (5.0 * M_PI * (double)p->thickness * d3);
            }
        }
        float c_f = (float)c_d;
        if (!valid_pos_f32(c_f)) return BM_ERR_RANGE;
    } else {
        float mu = p->young_mod / (2.0f * (1.0f + p->poisson));
        float k_mod =
            p->dim == 3u
                ? p->young_mod / (3.0f * (1.0f - 2.0f * p->poisson))
                : ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u
                       ? p->young_mod / (2.0f * (1.0f - p->poisson))
                       : p->young_mod /
                             (2.0f * (1.0f + p->poisson) *
                              (1.0f - 2.0f * p->poisson)));
        if (!valid_pos_f32(mu) || !valid_pos_f32(k_mod)) return BM_ERR_RANGE;
        float k_sc = (p->dim == 3u ? 3.0f : 2.0f) * k_mod;
        float m_sc = (p->dim == 3u ? 15.0f : 8.0f) * mu;
        if (!valid_pos_f32(k_sc) || !valid_pos_f32(m_sc)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fracture_jintegral_params_check(
    const bm_fracture_jintegral_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_fronts < 1u || p->n_fronts > BM_FRACTURE_JI_MAX_FRONTS ||
        p->n_pts < 1u || p->n_pts > BM_FRACTURE_JI_MAX_PTS ||
        p->n_rings < 1u || p->n_rings > BM_FRACTURE_JI_MAX_RINGS) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~(BM_FRACTURE_JI_FLAG_PLANE_STRESS |
                      BM_FRACTURE_JI_FLAG_SHARED_PTS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->young_mod) || !isfinite(p->poisson)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->young_mod) || p->poisson <= -0.99f ||
        p->poisson >= 0.499f) {
        return BM_ERR_RANGE;
    }
    float mu = p->young_mod / (2.0f * (1.0f + p->poisson));
    float ep = (p->flags & BM_FRACTURE_JI_FLAG_PLANE_STRESS)
                   ? p->young_mod
                   : p->young_mod / (1.0f - p->poisson * p->poisson);
    float lam = (p->flags & BM_FRACTURE_JI_FLAG_PLANE_STRESS)
                    ? (p->young_mod * p->poisson) /
                          (1.0f - p->poisson * p->poisson)
                    : (p->young_mod * p->poisson) /
                          ((1.0f + p->poisson) * (1.0f - 2.0f * p->poisson));
    if (!valid_pos_f32(mu) || !valid_pos_f32(ep) || !isfinite(lam) ||
        !valid_pos_f32(lam + 2.0f * mu)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_fracture_fatigue_params_check(const bm_fracture_fatigue_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_comps < 1u || p->n_comps > BM_FRACTURE_FAT_MAX_COMPS ||
        p->n_blocks < 1u || p->n_blocks > BM_FRACTURE_FAT_MAX_BLOCKS) {
        return BM_ERR_ARG;
    }
    if (p->law != BM_FRACTURE_FATIGUE_PARIS &&
        p->law != BM_FRACTURE_FATIGUE_WALKER &&
        p->law != BM_FRACTURE_FATIGUE_NASGRO) {
        return BM_ERR_ARG;
    }
    if (p->geom != BM_FRACTURE_GEOM_CONST && p->geom != BM_FRACTURE_GEOM_CCT &&
        p->geom != BM_FRACTURE_GEOM_SENT) {
        return BM_ERR_ARG;
    }
    if (p->substeps > 64u) return BM_ERR_ARG;
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~(BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM |
                      BM_FRACTURE_FAT_FLAG_WHEELER |
                      BM_FRACTURE_FAT_FLAG_PLANE_STRAIN_PZ)) != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_fracture_czm_params_check(const bm_fracture_czm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_points < 1u || p->n_points > BM_FRACTURE_CZM_MAX_POINTS) {
        return BM_ERR_ARG;
    }
    if (p->model != BM_FRACTURE_CZM_BILINEAR &&
        p->model != BM_FRACTURE_CZM_XU_NEEDLEMAN) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_FRACTURE_CZM_FLAG_SHARED_MAT) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_fracture_contact_params_check(const bm_fracture_contact_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!is_pow2_u32(p->nx) || p->nx < BM_FRACTURE_CNT_MIN_N ||
        p->nx > BM_FRACTURE_CNT_MAX_N || !is_pow2_u32(p->ny) ||
        p->ny < BM_FRACTURE_CNT_MIN_N || p->ny > BM_FRACTURE_CNT_MAX_N) {
        return BM_ERR_ARG;
    }
    if (p->control != BM_FRACTURE_CONTACT_LOAD &&
        p->control != BM_FRACTURE_CONTACT_INDENT) {
        return BM_ERR_ARG;
    }
    if (p->max_iters < 1u || p->max_iters > BM_FRACTURE_CNT_MAX_ITERS) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_FRACTURE_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_FRACTURE_CNT_FLAG_FIXED_ITERS) != 0u) return BM_ERR_ARG;
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->e_star) ||
        !isfinite(p->poisson) || !isfinite(p->target_load) ||
        !isfinite(p->indentation) || !isfinite(p->z_sub) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dx) || !valid_pos_f32(p->dy) ||
        !valid_pos_f32(p->e_star) || p->poisson <= -0.99f ||
        p->poisson >= 0.499f || p->tol < 0.0f || p->z_sub < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (!valid_pos_prod_f32(p->dx, p->dy)) return BM_ERR_RANGE;
    if (p->control == BM_FRACTURE_CONTACT_LOAD) {
        if (!valid_pos_f32(p->target_load)) return BM_ERR_RANGE;
        float area_tot = (float)((double)p->nx * (double)p->ny *
                                 (double)p->dx * (double)p->dy);
        if (!valid_pos_f32(area_tot) ||
            !valid_pos_f32(p->target_load / area_tot)) {
            return BM_ERR_RANGE;
        }
    }
    // Check Love diagonal K(0,0) = 4*h*asinh(1)/(pi*E*) stays normal float32.
    double k00_est =
        ((double)p->dx + (double)p->dy) / (M_PI * (double)p->e_star);
    if (!valid_pos_f32((float)k00_est)) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: 2D Phase-Field Brittle Fracture (AT1/AT2 Miehe Spectral Split)
// ---------------------------------------------------------------------------

typedef struct pf_elem_mat {
    float c11, c22, c12, c13, c23, c33;
    float sxx, syy, sxy, psi_p;
} pf_elem_mat;

static inline void pf_compute_elem_mat(
    const float *u, const float *d, uint32_t nx, uint32_t ix, uint32_t iy,
    float dx, float dy, float lam, float mu, float k_res, pf_elem_mat *out,
    uint32_t *nonfin)
{
    size_t n00 = (size_t)iy * nx + ix;
    size_t n10 = n00 + 1u;
    size_t n01 = n00 + nx;
    size_t n11 = n01 + 1u;

    float ux00 = u[2u * n00], uy00 = u[2u * n00 + 1u];
    float ux10 = u[2u * n10], uy10 = u[2u * n10 + 1u];
    float ux01 = u[2u * n01], uy01 = u[2u * n01 + 1u];
    float ux11 = u[2u * n11], uy11 = u[2u * n11 + 1u];

    float exx = ((ux10 - ux00) + (ux11 - ux01)) / (2.0f * dx);
    float eyy = ((uy01 - uy00) + (uy11 - uy10)) / (2.0f * dy);
    float gxy = ((ux01 - ux00) + (ux11 - ux10)) / (2.0f * dy) +
                ((uy10 - uy00) + (uy11 - uy01)) / (2.0f * dx);

    float tr = exx + eyy;
    float m = 0.5f * tr;
    float hd = 0.5f * (exx - eyy);
    float exy = 0.5f * gxy;
    float rad = safe_hypot2_f(hd, exy);
    float e1 = m + rad;
    float e2 = m - rad;

    float de = 0.25f * (d[n00] + d[n10] + d[n01] + d[n11]);
    float om = 1.0f - de;
    float g = om * om + k_res;

    float tr_p = tr > 0.0f ? tr : 0.0f;
    float e1_p = e1 > 0.0f ? e1 : 0.0f;
    float e2_p = e2 > 0.0f ? e2 : 0.0f;

    // Zero-coeff guard on lam to prevent 0 * +Inf = NaN.
    float psi_vol = (lam != 0.0f && tr_p > 0.0f) ? (0.5f * lam * tr_p * tr_p)
                                                 : 0.0f;
    float psi_dev = mu * (e1_p * e1_p + e2_p * e2_p);
    float psi_p = psi_vol + psi_dev;

    float c_th = 1.0f, s_th = 0.0f;
    float mag_e = fabsf(e1) + fabsf(e2);
    if (rad > 1e-12f * mag_e + 1e-30f) {
        float c2 = hd / rad;
        if (c2 > 1.0f) c2 = 1.0f;
        if (c2 < -1.0f) c2 = -1.0f;
        c_th = sqrtf(0.5f * (1.0f + c2));
        s_th = sqrtf(0.5f * (1.0f - c2));
        if (exy < 0.0f) s_th = -s_th;
    }

    float lam_e = (tr > 0.0f) ? (g * lam) : lam;
    float mu1 = (e1 > 0.0f) ? (g * mu) : mu;
    float mu2 = (e2 > 0.0f) ? (g * mu) : mu;
    float ep1 = (e1 > 0.0f) ? (g * e1) : e1;
    float ep2 = (e2 > 0.0f) ? (g * e2) : e2;
    float mu12 = (rad > 1e-12f * mag_e + 1e-30f)
                     ? (mu * ((ep1 - ep2) / (e1 - e2)))
                     : mu1;

    float c2 = c_th * c_th, s2 = s_th * s_th, cs = c_th * s_th;
    float dcs = c2 - s2;
    float v1_0 = c2, v1_1 = s2, v1_2 = cs;
    float v2_0 = s2, v2_1 = c2, v2_2 = -cs;
    float v3_0 = -cs, v3_1 = cs, v3_2 = 0.5f * dcs;
    float k1 = 2.0f * mu1, k2 = 2.0f * mu2, k3 = 4.0f * mu12;

    float c11 = lam_e + k1 * v1_0 * v1_0 + k2 * v2_0 * v2_0 + k3 * v3_0 * v3_0;
    float c22 = lam_e + k1 * v1_1 * v1_1 + k2 * v2_1 * v2_1 + k3 * v3_1 * v3_1;
    float c12 = lam_e + k1 * v1_0 * v1_1 + k2 * v2_0 * v2_1 + k3 * v3_0 * v3_1;
    float c13 = k1 * v1_0 * v1_2 + k2 * v2_0 * v2_2 + k3 * v3_0 * v3_2;
    float c23 = k1 * v1_1 * v1_2 + k2 * v2_1 * v2_2 + k3 * v3_1 * v3_2;
    float c33 = k1 * v1_2 * v1_2 + k2 * v2_2 * v2_2 + k3 * v3_2 * v3_2;

    float sxx = c11 * exx + c12 * eyy + c13 * gxy;
    float syy = c12 * exx + c22 * eyy + c23 * gxy;
    float sxy = c13 * exx + c23 * eyy + c33 * gxy;

    if (!isfinite(psi_p) || !isfinite(c11) || !isfinite(c22) ||
        !isfinite(c12) || !isfinite(c13) || !isfinite(c23) || !isfinite(c33) ||
        !isfinite(sxx) || !isfinite(syy) || !isfinite(sxy)) {
        *nonfin = FR_ST_NONFINITE;
    }

    out->c11 = c11; out->c22 = c22; out->c12 = c12;
    out->c13 = c13; out->c23 = c23; out->c33 = c33;
    out->sxx = sxx; out->syy = syy; out->sxy = sxy;
    out->psi_p = psi_p;
}

// Analytical 2x2 Gauss Q4 element contribution at local corner loc in {0..3}
// (0=(0,0), 1=(1,0), 2=(0,1), 3=(1,1)).
static inline void pf_q4_corner_ku(
    const pf_elem_mat *em, const float *u, uint32_t nx, uint32_t ex,
    uint32_t ey, uint32_t loc, float ryx, float rxy, float *fx_io, float *fy_io,
    float *dxx_io, float *dyy_io)
{
    static const float sx_tbl[4] = {-1.0f, 1.0f, -1.0f, 1.0f};
    static const float sy_tbl[4] = {-1.0f, -1.0f, 1.0f, 1.0f};
    size_t n0 = (size_t)ey * nx + ex;
    size_t nd[4] = {n0, n0 + 1u, n0 + nx, n0 + nx + 1u};

    float sxi = sx_tbl[loc], syi = sy_tbl[loc];
    float fx = 0.0f, fy = 0.0f;
    float c11 = em->c11, c22 = em->c22, c12 = em->c12;
    float c13 = em->c13, c23 = em->c23, c33 = em->c33;

    for (uint32_t j = 0u; j < 4u; j++) {
        float sxj = sx_tbl[j], syj = sy_tbl[j];
        float gxx = ryx * (1.0f / 6.0f) * (sxi * sxj) *
                    (syi * syj > 0.0f ? 2.0f : 1.0f);
        float gyy = rxy * (1.0f / 6.0f) * (syi * syj) *
                    (sxi * sxj > 0.0f ? 2.0f : 1.0f);
        float gxy = 0.25f * (sxi * syj);
        float gyx = 0.25f * (syi * sxj);

        float kxx = c11 * gxx + c33 * gyy + c13 * (gxy + gyx);
        float kxy = c12 * gxy + c33 * gyx + c13 * gxx + c23 * gyy;
        float kyx = c12 * gyx + c33 * gxy + c13 * gxx + c23 * gyy;
        float kyy = c33 * gxx + c22 * gyy + c23 * (gxy + gyx);

        float ux = u[2u * nd[j]];
        float uy = u[2u * nd[j] + 1u];
        fx += kxx * ux + kxy * uy;
        fy += kyx * ux + kyy * uy;
        if (j == loc) {
            if (dxx_io != NULL) *dxx_io += kxx;
            if (dyy_io != NULL) *dyy_io += kyy;
        }
    }
    *fx_io += fx;
    *fy_io += fy;
}

typedef struct pf_mat_ctx {
    const float *u;
    const float *d;
    pf_elem_mat *em;
    uint32_t nx, ny, parts;
    float dx, dy, lam, mu, k_res;
    _Atomic uint32_t status;
} pf_mat_ctx;

static void pf_mat_worker(void *vctx, uint32_t idx)
{
    pf_mat_ctx *c = (pf_mat_ctx *)vctx;
    uint32_t ex_n = c->nx - 1u, ey_n = c->ny - 1u;
    uint32_t y0 = (uint32_t)(((uint64_t)idx * ey_n) / c->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)(idx + 1u) * ey_n) / c->parts);
    uint32_t nf = 0u;
    for (uint32_t iy = y0; iy < y1; iy++) {
        for (uint32_t ix = 0u; ix < ex_n; ix++) {
            pf_compute_elem_mat(c->u, c->d, c->nx, ix, iy, c->dx, c->dy,
                                c->lam, c->mu, c->k_res,
                                &c->em[(size_t)iy * ex_n + ix], &nf);
        }
    }
    if (nf != 0u) st_or_atomic(&c->status, nf);
}

typedef struct pf_ku_ctx {
    const pf_elem_mat *em;
    const uint32_t *bc;
    const float *x;
    float *y;
    float *diag;
    uint32_t nx, ny, parts;
    float ryx, rxy;
    int apply_bc_zero;
} pf_ku_ctx;

static void pf_ku_worker(void *vctx, uint32_t idx)
{
    pf_ku_ctx *c = (pf_ku_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, ex_n = nx - 1u, ey_n = ny - 1u;
    uint32_t y0 = (uint32_t)(((uint64_t)idx * ny) / c->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)(idx + 1u) * ny) / c->parts);
    for (uint32_t iy = y0; iy < y1; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            size_t nid = (size_t)iy * nx + ix;
            uint32_t mask = c->bc[nid];
            float fx = 0.0f, fy = 0.0f, dxx = 0.0f, dyy = 0.0f;
            float *pdxx = c->diag != NULL ? &dxx : NULL;
            float *pdyy = c->diag != NULL ? &dyy : NULL;
            if (ix > 0u && iy > 0u) {
                pf_q4_corner_ku(&c->em[(size_t)(iy - 1u) * ex_n + (ix - 1u)],
                                c->x, nx, ix - 1u, iy - 1u, 3u, c->ryx, c->rxy,
                                &fx, &fy, pdxx, pdyy);
            }
            if (ix < ex_n && iy > 0u) {
                pf_q4_corner_ku(&c->em[(size_t)(iy - 1u) * ex_n + ix], c->x, nx,
                                ix, iy - 1u, 2u, c->ryx, c->rxy, &fx, &fy, pdxx,
                                pdyy);
            }
            if (ix > 0u && iy < ey_n) {
                pf_q4_corner_ku(&c->em[(size_t)iy * ex_n + (ix - 1u)], c->x, nx,
                                ix - 1u, iy, 1u, c->ryx, c->rxy, &fx, &fy, pdxx,
                                pdyy);
            }
            if (ix < ex_n && iy < ey_n) {
                pf_q4_corner_ku(&c->em[(size_t)iy * ex_n + ix], c->x, nx, ix,
                                iy, 0u, c->ryx, c->rxy, &fx, &fy, pdxx, pdyy);
            }
            if (c->apply_bc_zero) {
                if ((mask & 1u) != 0u) fx = 0.0f;
                if ((mask & 2u) != 0u) fy = 0.0f;
            }
            c->y[2u * nid] = fx;
            c->y[2u * nid + 1u] = fy;
            if (c->diag != NULL) {
                c->diag[2u * nid] =
                    ((mask & 1u) != 0u || dxx <= 0.0f) ? 1.0f : dxx;
                c->diag[2u * nid + 1u] =
                    ((mask & 2u) != 0u || dyy <= 0.0f) ? 1.0f : dyy;
            }
        }
    }
}

typedef struct pf_dmg_ap_ctx {
    const float *h;
    const uint32_t *bc;
    const float *x;
    float *y;
    float *diag;
    uint32_t nx, ny, parts;
    float area, ryx, rxy, c_mass, c_lap;
} pf_dmg_ap_ctx;

static void pf_dmg_ap_worker(void *vctx, uint32_t idx)
{
    pf_dmg_ap_ctx *c = (pf_dmg_ap_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny;
    uint32_t y0 = (uint32_t)(((uint64_t)idx * ny) / c->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)(idx + 1u) * ny) / c->parts);
    for (uint32_t iy = y0; iy < y1; iy++) {
        float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
            size_t nid = (size_t)iy * nx + ix;
            if ((c->bc[nid] & 4u) != 0u) {
                c->y[nid] = 0.0f;
                if (c->diag != NULL) c->diag[nid] = 1.0f;
                continue;
            }
            float m_i = c->area * wx * wy;
            float xc = c->x[nid];
            float lap_diag = 0.0f;
            float lap_off = 0.0f;
            float wh = c->ryx * wy;
            float wv = c->rxy * wx;
            if (ix > 0u) {
                lap_diag += wh;
                lap_off += wh * c->x[nid - 1u];
            }
            if (ix + 1u < nx) {
                lap_diag += wh;
                lap_off += wh * c->x[nid + 1u];
            }
            if (iy > 0u) {
                lap_diag += wv;
                lap_off += wv * c->x[nid - nx];
            }
            if (iy + 1u < ny) {
                lap_diag += wv;
                lap_off += wv * c->x[nid + nx];
            }
            float a_ii = m_i * (c->c_mass + 2.0f * c->h[nid]) +
                         c->c_lap * lap_diag;
            c->y[nid] = a_ii * xc - c->c_lap * lap_off;
            if (c->diag != NULL) c->diag[nid] = a_ii > 0.0f ? a_ii : 1.0f;
        }
    }
}

bm_status bm_cpu_fracture_phasefield_f32(
    const uint32_t *bc_mask_in, const float *force_in, float *u_io,
    float *d_io, float *h_io, float *stress_out,
    const bm_fracture_phasefield_params *params, bm_fracture_info *info)
{
    bm_status st = bm_fracture_phasefield_params_check(params);
    if (st != BM_OK) return st;
    if (bc_mask_in == NULL || u_io == NULL || d_io == NULL || h_io == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t nx = params->nx, ny = params->ny;
    size_t nn = (size_t)nx * ny;
    size_t ex_n = (size_t)(nx - 1u), ey_n = (size_t)(ny - 1u);
    size_t ne = ex_n * ey_n;

    const fr_ptr_range outs[] = {
        {u_io, nn * 8u},
        {d_io, nn * 4u},
        {h_io, nn * 4u},
        {stress_out, stress_out != NULL ? nn * 16u : 0u},
    };
    const fr_ptr_range ins[] = {
        {bc_mask_in, nn * 4u},
        {force_in, force_in != NULL ? nn * 8u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE scan on all inputs.
    uint32_t err = neon_check_finite_arr(u_io, nn * 2u);
    if (err == 0u) err = neon_check_finite_arr(d_io, nn);
    if (err == 0u) err = neon_check_finite_arr(h_io, nn);
    if (err == 0u && force_in != NULL) {
        err = neon_check_finite_arr(force_in, nn * 2u);
    }
    if (err != 0u) return BM_ERR_NONFINITE;

    for (size_t i = 0u; i < nn; i++) {
        if ((bc_mask_in[i] & ~7u) != 0u) return BM_ERR_RANGE;
        if (d_io[i] < 0.0f || d_io[i] > 1.0f || h_io[i] < 0.0f) {
            return BM_ERR_RANGE;
        }
    }

    pf_elem_mat *em = (pf_elem_mat *)malloc(ne * sizeof(pf_elem_mat));
    float *r_v = (float *)malloc(nn * 2u * sizeof(float));
    float *z_v = (float *)malloc(nn * 2u * sizeof(float));
    float *p_v = (float *)malloc(nn * 2u * sizeof(float));
    float *ap_v = (float *)malloc(nn * 2u * sizeof(float));
    float *diag_v = (float *)malloc(nn * 2u * sizeof(float));
    float *d_old = (float *)malloc(nn * sizeof(float));
    float *d_rhs = (float *)malloc(nn * sizeof(float));
    uint8_t *act = (uint8_t *)malloc(nn * sizeof(uint8_t));
    if (!em || !r_v || !z_v || !p_v || !ap_v || !diag_v || !d_old || !d_rhs ||
        !act) {
        free(em); free(r_v); free(z_v); free(p_v); free(ap_v); free(diag_v);
        free(d_old); free(d_rhs); free(act);
        return BM_ERR_MEMORY;
    }

    float dx = params->dx, dy = params->dy;
    float area = dx * dy, ryx = dy / dx, rxy = dx / dy;
    float nu = params->poisson;
    float mu = params->young_mod / (2.0f * (1.0f + nu));
    float lam = (params->flags & BM_FRACTURE_PF_FLAG_PLANE_STRESS)
                    ? (params->young_mod * nu) / (1.0f - nu * nu)
                    : (params->young_mod * nu) /
                          ((1.0f + nu) * (1.0f - 2.0f * nu));
    float tol = params->tol > 0.0f ? params->tol : 1e-5f;
    int fixed_it = (params->flags & BM_FRACTURE_PF_FLAG_FIXED_ITERS) != 0u;
    int is_at1 = (params->model == BM_FRACTURE_PF_AT1);
    float c_mass = is_at1 ? 0.0f : (params->gc / params->l0);
    float c_lap = is_at1 ? (0.75f * params->gc * params->l0)
                         : (params->gc * params->l0);
    float at1_thr = is_at1 ? (0.375f * params->gc / params->l0) : 0.0f;
    uint32_t parts = resolve_threads(params->threads, ny, 4u);
    uint32_t total_iters = 0u;
    bm_status ret = BM_OK;

    for (uint32_t stag = 0u; stag < params->n_stagger && ret == BM_OK; stag++) {
        // 1. Update element Miehe split & constitutive tensors from current u, d.
        pf_mat_ctx mctx = {u_io, d_io, em, nx, ny, parts, dx, dy, lam, mu,
                           params->k_res, 0u};
        if (parts > 1u) bm_sme_pool_run(pf_mat_worker, &mctx, parts);
        else pf_mat_worker(&mctx, 0u);
        if (atomic_load(&mctx.status) != 0u) {
            ret = BM_ERR_NONFINITE;
            break;
        }

        // 2. Displacement Jacobi-PCG: K(d, u_prev) * u = f with Dirichlet BCs.
        pf_ku_ctx kctx = {em, bc_mask_in, u_io, ap_v, diag_v, nx, ny, parts,
                          ryx, rxy, 1};
        if (parts > 1u) bm_sme_pool_run(pf_ku_worker, &kctx, parts);
        else pf_ku_worker(&kctx, 0u);

        double rz_old = 0.0, b_norm2 = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            uint32_t mask = bc_mask_in[i];
            float fx = force_in != NULL ? force_in[2u * i] : 0.0f;
            float fy = force_in != NULL ? force_in[2u * i + 1u] : 0.0f;
            float rx = (mask & 1u) ? 0.0f : (fx - ap_v[2u * i]);
            float ry = (mask & 2u) ? 0.0f : (fy - ap_v[2u * i + 1u]);
            r_v[2u * i] = rx;
            r_v[2u * i + 1u] = ry;
            float zx = rx / diag_v[2u * i];
            float zy = ry / diag_v[2u * i + 1u];
            z_v[2u * i] = zx;
            z_v[2u * i + 1u] = zy;
            p_v[2u * i] = zx;
            p_v[2u * i + 1u] = zy;
            rz_old += (double)rx * zx + (double)ry * zy;
            b_norm2 += (double)rx * rx + (double)ry * ry;
        }
        if (!isfinite(rz_old) || !isfinite(b_norm2)) {
            ret = BM_ERR_NONFINITE;
            break;
        }
        double tol2 = (double)tol * (double)tol * (b_norm2 > 1e-30 ? b_norm2 : 1.0);
        kctx.x = p_v;
        kctx.y = ap_v;
        kctx.diag = NULL;

        for (uint32_t it = 0u; it < params->disp_iters; it++) {
            total_iters++;
            if (rz_old <= 1e-30 * (b_norm2 > 1.0 ? b_norm2 : 1.0)) {
                if (!fixed_it) break;
                continue;
            }
            if (parts > 1u) bm_sme_pool_run(pf_ku_worker, &kctx, parts);
            else pf_ku_worker(&kctx, 0u);

            double pAp = 0.0;
            for (size_t i = 0u; i < nn * 2u; i++) {
                pAp += (double)p_v[i] * ap_v[i];
            }
            if (!isfinite(pAp)) { ret = BM_ERR_NONFINITE; break; }
            if (pAp <= 1e-30) {
                if (!fixed_it) break;
                continue;
            }
            float alpha = (float)(rz_old / pAp);
            if (!isfinite(alpha)) { ret = BM_ERR_NONFINITE; break; }

            double rz_new = 0.0, r_norm2 = 0.0;
            for (size_t i = 0u; i < nn * 2u; i++) {
                float u_n = u_io[i] + alpha * p_v[i];
                float r_n = r_v[i] - alpha * ap_v[i];
                float z_n = r_n / diag_v[i];
                u_io[i] = u_n;
                r_v[i] = r_n;
                z_v[i] = z_n;
                rz_new += (double)r_n * z_n;
                r_norm2 += (double)r_n * r_n;
            }
            if (!isfinite(rz_new) || !isfinite(r_norm2)) {
                ret = BM_ERR_NONFINITE;
                break;
            }
            if (!fixed_it && r_norm2 <= tol2) break;
            float beta = rz_old > 1e-30 ? (float)(rz_new / rz_old) : 0.0f;
            if (!isfinite(beta) || beta > 100.0f) beta = 0.0f;
            for (size_t i = 0u; i < nn * 2u; i++) {
                p_v[i] = z_v[i] + beta * p_v[i];
            }
            rz_old = rz_new;
        }
        if (ret != BM_OK) break;

        // 3. Recompute psi^+ from updated displacement u and update monotonic H.
        mctx.status = 0u;
        if (parts > 1u) bm_sme_pool_run(pf_mat_worker, &mctx, parts);
        else pf_mat_worker(&mctx, 0u);
        if (atomic_load(&mctx.status) != 0u) {
            ret = BM_ERR_NONFINITE;
            break;
        }
        double db_norm2 = 0.0;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                float sum_p = 0.0f;
                int cnt = 0;
                if (ix > 0u && iy > 0u) {
                    sum_p += em[(size_t)(iy - 1u) * ex_n + (ix - 1u)].psi_p;
                    cnt++;
                }
                if (ix < ex_n && iy > 0u) {
                    sum_p += em[(size_t)(iy - 1u) * ex_n + ix].psi_p;
                    cnt++;
                }
                if (ix > 0u && iy < ey_n) {
                    sum_p += em[(size_t)iy * ex_n + (ix - 1u)].psi_p;
                    cnt++;
                }
                if (ix < ex_n && iy < ey_n) {
                    sum_p += em[(size_t)iy * ex_n + ix].psi_p;
                    cnt++;
                }
                size_t nid = (size_t)iy * nx + ix;
                float psi_n = sum_p / (float)cnt;
                if (!isfinite(psi_n)) { ret = BM_ERR_NONFINITE; break; }
                if (psi_n > h_io[nid]) h_io[nid] = psi_n;
                d_old[nid] = d_io[nid];
                float wx = (ix == 0u || ix == nx - 1u) ? 0.5f : 1.0f;
                float wy = (iy == 0u || iy == ny - 1u) ? 0.5f : 1.0f;
                float rhs_v = (bc_mask_in[nid] & 4u)
                                  ? 0.0f
                                  : (area * wx * wy) * (2.0f * h_io[nid] - at1_thr);
                d_rhs[nid] = rhs_v;
                db_norm2 += (double)rhs_v * rhs_v;
            }
            if (ret != BM_OK) break;
        }
        if (ret != BM_OK) break;
        if (!isfinite(db_norm2)) { ret = BM_ERR_NONFINITE; break; }
        double dtol2 = (double)tol * (double)tol *
                       (db_norm2 > 1e-30 ? db_norm2 : 1.0);

        // 4. Damage Helmholtz / AT1 box-projected Jacobi-PCG on [d_old, 1].
        pf_dmg_ap_ctx dctx = {h_io, bc_mask_in, d_io, ap_v, diag_v, nx, ny,
                              parts, area, ryx, rxy, c_mass, c_lap};
        memset(act, 0, nn);
        double drz_prev = 0.0;
        memset(p_v, 0, nn * sizeof(float));

        for (uint32_t it = 0u; it < params->dmg_iters; it++) {
            total_iters++;
            dctx.x = d_io;
            dctx.y = ap_v;
            dctx.diag = (it == 0u) ? diag_v : NULL;
            if (parts > 1u) bm_sme_pool_run(pf_dmg_ap_worker, &dctx, parts);
            else pf_dmg_ap_worker(&dctx, 0u);

            int act_changed = 0;
            double drz = 0.0, dr_norm2 = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                if ((bc_mask_in[i] & 4u) != 0u) {
                    r_v[i] = 0.0f;
                    z_v[i] = 0.0f;
                    continue;
                }
                float ri = d_rhs[i] - ap_v[i];
                uint8_t a_new = 0u;
                if (d_io[i] <= d_old[i] + 1e-7f && ri <= 0.0f) a_new = 1u;
                else if (d_io[i] >= 1.0f - 1e-7f && ri >= 0.0f) a_new = 2u;
                if (a_new != act[i]) {
                    act[i] = a_new;
                    act_changed = 1;
                }
                float r_free = (a_new == 0u) ? ri : 0.0f;
                float zi = r_free / diag_v[i];
                r_v[i] = r_free;
                z_v[i] = zi;
                drz += (double)r_free * zi;
                dr_norm2 += (double)r_free * r_free;
            }
            if (!isfinite(drz) || !isfinite(dr_norm2)) {
                ret = BM_ERR_NONFINITE;
                break;
            }
            if (!fixed_it && dr_norm2 <= dtol2) {
                break;
            }
            float beta = (it > 0u && !act_changed && drz_prev > 1e-30)
                             ? (float)(drz / drz_prev)
                             : 0.0f;
            if (!isfinite(beta) || beta > 100.0f) beta = 0.0f;
            for (size_t i = 0u; i < nn; i++) {
                p_v[i] = (act[i] == 0u && (bc_mask_in[i] & 4u) == 0u)
                             ? (z_v[i] + beta * p_v[i])
                             : 0.0f;
            }
            dctx.x = p_v;
            dctx.y = ap_v;
            dctx.diag = NULL;
            if (parts > 1u) bm_sme_pool_run(pf_dmg_ap_worker, &dctx, parts);
            else pf_dmg_ap_worker(&dctx, 0u);

            double pAp = 0.0, rp = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                pAp += (double)p_v[i] * ap_v[i];
                rp += (double)r_v[i] * p_v[i];
            }
            if (!isfinite(pAp) || !isfinite(rp)) {
                ret = BM_ERR_NONFINITE;
                break;
            }
            if (pAp <= 1e-30 || rp <= 0.0) {
                if (!fixed_it && pAp <= 1e-30) break;
                drz_prev = 0.0;
                continue;
            }
            float alpha = (float)(rp / pAp);
            if (!isfinite(alpha)) { ret = BM_ERR_NONFINITE; break; }
            int clipped = 0;
            for (size_t i = 0u; i < nn; i++) {
                if ((bc_mask_in[i] & 4u) != 0u) continue;
                float dn = d_io[i] + alpha * p_v[i];
                if (!isfinite(dn)) { ret = BM_ERR_NONFINITE; break; }
                if (dn < d_old[i]) { dn = d_old[i]; clipped = 1; }
                if (dn > 1.0f) { dn = 1.0f; clipped = 1; }
                d_io[i] = dn;
            }
            if (ret != BM_OK) break;
            drz_prev = clipped ? 0.0 : drz;
        }
    }

    if (ret == BM_OK) {
        // Final consistent stress evaluation & crack surface energy functional.
        pf_mat_ctx mctx = {u_io, d_io, em, nx, ny, parts, dx, dy, lam, mu,
                           params->k_res, 0u};
        if (parts > 1u) bm_sme_pool_run(pf_mat_worker, &mctx, parts);
        else pf_mat_worker(&mctx, 0u);
        if (atomic_load(&mctx.status) != 0u) ret = BM_ERR_NONFINITE;
    }

    if (ret == BM_OK && stress_out != NULL) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                float sx = 0.0f, sy = 0.0f, sxy = 0.0f, ps = 0.0f;
                int cnt = 0;
                if (ix > 0u && iy > 0u) {
                    const pf_elem_mat *e =
                        &em[(size_t)(iy - 1u) * ex_n + (ix - 1u)];
                    sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p;
                    cnt++;
                }
                if (ix < ex_n && iy > 0u) {
                    const pf_elem_mat *e = &em[(size_t)(iy - 1u) * ex_n + ix];
                    sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p;
                    cnt++;
                }
                if (ix > 0u && iy < ey_n) {
                    const pf_elem_mat *e = &em[(size_t)iy * ex_n + (ix - 1u)];
                    sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p;
                    cnt++;
                }
                if (ix < ex_n && iy < ey_n) {
                    const pf_elem_mat *e = &em[(size_t)iy * ex_n + ix];
                    sx += e->sxx; sy += e->syy; sxy += e->sxy; ps += e->psi_p;
                    cnt++;
                }
                float inv = 1.0f / (float)cnt;
                size_t nid = (size_t)iy * nx + ix;
                stress_out[4u * nid] = sx * inv;
                stress_out[4u * nid + 1u] = sy * inv;
                stress_out[4u * nid + 2u] = sxy * inv;
                stress_out[4u * nid + 3u] = ps * inv;
            }
        }
    }

    if (ret == BM_OK) {
        if (neon_check_finite_arr(u_io, nn * 2u) != 0u ||
            neon_check_finite_arr(d_io, nn) != 0u ||
            neon_check_finite_arr(h_io, nn) != 0u ||
            (stress_out != NULL &&
             neon_check_finite_arr(stress_out, nn * 4u) != 0u)) {
            ret = BM_ERR_NONFINITE;
        }
    }

    if (ret == BM_OK && info != NULL) {
        double gamma_surf = 0.0;
        for (uint32_t iy = 0u; iy < ey_n; iy++) {
            for (uint32_t ix = 0u; ix < ex_n; ix++) {
                size_t n00 = (size_t)iy * nx + ix;
                float d00 = d_io[n00], d10 = d_io[n00 + 1u];
                float d01 = d_io[n00 + nx], d11 = d_io[n00 + nx + 1u];
                double de = 0.25 * ((double)d00 + d10 + d01 + d11);
                double gdx = 0.5 * (((double)d10 - d00) + ((double)d11 - d01)) /
                             (double)dx;
                double gdy = 0.5 * (((double)d01 - d00) + ((double)d11 - d10)) /
                             (double)dy;
                double g2 = gdx * gdx + gdy * gdy;
                double dens =
                    is_at1 ? (0.375 * (de / (double)params->l0 +
                                       (double)params->l0 * g2))
                           : (0.5 * ((de * de) / (double)params->l0 +
                                     (double)params->l0 * g2));
                gamma_surf += (double)area * dens;
            }
        }
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        host_scan_stats_f32(d_io, nn, 1u, &tot, &sc, &ss, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nn;
        info->iters_used = total_iters;
        info->total_value = tot;
        info->aux_value = gamma_surf;
        info->output_rms = sc * sqrt(ss / (double)nn);
        info->output_peak = pk;
    }

    free(em); free(r_v); free(z_v); free(p_v); free(ap_v); free(diag_v);
    free(d_old); free(d_rhs); free(act);
    return ret;
}

// ---------------------------------------------------------------------------
// Pillar 2: 2D/3D Bond-Based & Ordinary State-Based Peridynamics
// ---------------------------------------------------------------------------

typedef struct pd_hash_entry {
    uint32_t cell_hash;
    int32_t cx, cy, cz;
    uint32_t p_idx;
} pd_hash_entry;

static int pd_cmp_hash(const void *a, const void *b)
{
    const pd_hash_entry *ea = (const pd_hash_entry *)a;
    const pd_hash_entry *eb = (const pd_hash_entry *)b;
    if (ea->cx != eb->cx) return (ea->cx > eb->cx) - (ea->cx < eb->cx);
    if (ea->cy != eb->cy) return (ea->cy > eb->cy) - (ea->cy < eb->cy);
    if (ea->cz != eb->cz) return (ea->cz > eb->cz) - (ea->cz < eb->cz);
    return (ea->p_idx > eb->p_idx) - (ea->p_idx < eb->p_idx);
}

static size_t pd_find_cell_start(const pd_hash_entry *arr, size_t n,
                                 int32_t cx, int32_t cy, int32_t cz)
{
    size_t lo = 0u, hi = n;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        const pd_hash_entry *e = &arr[mid];
        int less = (e->cx < cx) || (e->cx == cx && e->cy < cy) ||
                   (e->cx == cx && e->cy == cy && e->cz < cz);
        if (less) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

bm_status bm_cpu_fracture_peridyn_build_bonds(
    const float *x_ref_in, uint32_t n_particles, uint32_t dim, float horizon,
    uint32_t *row_ptr_out, uint32_t *col_idx_out, uint32_t col_cap,
    uint32_t *n_bonds_out)
{
    if (x_ref_in == NULL || n_bonds_out == NULL || n_particles < 2u ||
        n_particles > BM_FRACTURE_PD_MAX_PARTICLES ||
        (dim != 2u && dim != 3u)) {
        return BM_ERR_ARG;
    }
    if (col_idx_out != NULL && row_ptr_out == NULL) return BM_ERR_ARG;
    if (!isfinite(horizon)) return BM_ERR_NONFINITE;
    if (!valid_pos_f32(horizon)) return BM_ERR_RANGE;
    if (neon_check_finite_arr(x_ref_in, (size_t)n_particles * 4u) != 0u) {
        return BM_ERR_NONFINITE;
    }

    double min_x = (double)x_ref_in[0], min_y = (double)x_ref_in[1];
    double min_z = dim == 3u ? (double)x_ref_in[2] : 0.0;
    for (uint32_t i = 0u; i < n_particles; i++) {
        if (!valid_pos_f32(x_ref_in[4u * i + 3u])) return BM_ERR_RANGE;
        double x = (double)x_ref_in[4u * i];
        double y = (double)x_ref_in[4u * i + 1u];
        double z = dim == 3u ? (double)x_ref_in[4u * i + 2u] : 0.0;
        if (x < min_x) min_x = x;
        if (y < min_y) min_y = y;
        if (z < min_z) min_z = z;
    }

    pd_hash_entry *entries =
        (pd_hash_entry *)malloc((size_t)n_particles * sizeof(pd_hash_entry));
    uint32_t *counts = (uint32_t *)calloc(n_particles, sizeof(uint32_t));
    if (!entries || !counts) {
        free(entries); free(counts);
        return BM_ERR_MEMORY;
    }

    double cell_sz = (double)horizon * (1.0 + 1e-6);
    for (uint32_t i = 0u; i < n_particles; i++) {
        double fx = floor(((double)x_ref_in[4u * i] - min_x) / cell_sz);
        double fy = floor(((double)x_ref_in[4u * i + 1u] - min_y) / cell_sz);
        double fz = dim == 3u
                        ? floor(((double)x_ref_in[4u * i + 2u] - min_z) /
                                cell_sz)
                        : 0.0;
        if (fx > 1e9 || fy > 1e9 || fz > 1e9 || fx < -1e9 || fy < -1e9 ||
            fz < -1e9) {
            free(entries); free(counts);
            return BM_ERR_RANGE;
        }
        entries[i].cx = (int32_t)fx;
        entries[i].cy = (int32_t)fy;
        entries[i].cz = (int32_t)fz;
        entries[i].cell_hash = 0u;
        entries[i].p_idx = i;
    }
    qsort(entries, n_particles, sizeof(pd_hash_entry), pd_cmp_hash);

    double h2 = (double)horizon * (double)horizon * (1.0 + 1e-6);
    int dz_lo = dim == 3u ? -1 : 0;
    int dz_hi = dim == 3u ? 1 : 0;
    uint64_t total_bonds = 0ull;

    for (uint32_t i = 0u; i < n_particles; i++) {
        double xi = (double)x_ref_in[4u * i];
        double yi = (double)x_ref_in[4u * i + 1u];
        double zi = dim == 3u ? (double)x_ref_in[4u * i + 2u] : 0.0;
        int32_t cx0 = (int32_t)floor((xi - min_x) / cell_sz);
        int32_t cy0 = (int32_t)floor((yi - min_y) / cell_sz);
        int32_t cz0 = dim == 3u ? (int32_t)floor((zi - min_z) / cell_sz) : 0;
        uint32_t cnt = 0u;
        for (int dx_c = -1; dx_c <= 1; dx_c++) {
            for (int dy_c = -1; dy_c <= 1; dy_c++) {
                for (int dz_c = dz_lo; dz_c <= dz_hi; dz_c++) {
                    int32_t qx = cx0 + dx_c, qy = cy0 + dy_c, qz = cz0 + dz_c;
                    size_t pos =
                        pd_find_cell_start(entries, n_particles, qx, qy, qz);
                    while (pos < n_particles && entries[pos].cx == qx &&
                           entries[pos].cy == qy && entries[pos].cz == qz) {
                        uint32_t j = entries[pos].p_idx;
                        if (j != i) {
                            double rx = (double)x_ref_in[4u * j] - xi;
                            double ry = (double)x_ref_in[4u * j + 1u] - yi;
                            double rz = dim == 3u
                                            ? ((double)x_ref_in[4u * j + 2u] -
                                               zi)
                                            : 0.0;
                            double r2 = rx * rx + ry * ry + rz * rz;
                            if (r2 > 0.0 && r2 <= h2) cnt++;
                        }
                        pos++;
                    }
                }
            }
        }
        counts[i] = cnt;
        total_bonds += cnt;
    }

    if (total_bonds > BM_FRACTURE_PD_MAX_BONDS) {
        free(entries); free(counts);
        return BM_ERR_RANGE;
    }
    *n_bonds_out = (uint32_t)total_bonds;
    if (row_ptr_out != NULL) {
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < n_particles; i++) {
            row_ptr_out[i] = acc;
            acc += counts[i];
        }
        row_ptr_out[n_particles] = acc;
    }
    if (col_idx_out != NULL) {
        if (col_cap < (uint32_t)total_bonds) {
            free(entries); free(counts);
            return BM_ERR_ARG;
        }
        for (uint32_t i = 0u; i < n_particles; i++) {
            double xi = (double)x_ref_in[4u * i];
            double yi = (double)x_ref_in[4u * i + 1u];
            double zi = dim == 3u ? (double)x_ref_in[4u * i + 2u] : 0.0;
            int32_t cx0 = (int32_t)floor((xi - min_x) / cell_sz);
            int32_t cy0 = (int32_t)floor((yi - min_y) / cell_sz);
            int32_t cz0 = dim == 3u ? (int32_t)floor((zi - min_z) / cell_sz) : 0;
            uint32_t out_k = row_ptr_out[i];
            for (int dx_c = -1; dx_c <= 1; dx_c++) {
                for (int dy_c = -1; dy_c <= 1; dy_c++) {
                    for (int dz_c = dz_lo; dz_c <= dz_hi; dz_c++) {
                        int32_t qx = cx0 + dx_c, qy = cy0 + dy_c;
                        int32_t qz = cz0 + dz_c;
                        size_t pos = pd_find_cell_start(entries, n_particles,
                                                        qx, qy, qz);
                        while (pos < n_particles && entries[pos].cx == qx &&
                               entries[pos].cy == qy && entries[pos].cz == qz) {
                            uint32_t j = entries[pos].p_idx;
                            if (j != i) {
                                double rx = (double)x_ref_in[4u * j] - xi;
                                double ry = (double)x_ref_in[4u * j + 1u] - yi;
                                double rz = dim == 3u
                                                ? ((double)x_ref_in[4u * j + 2u] -
                                                   zi)
                                                : 0.0;
                                double r2 = rx * rx + ry * ry + rz * rz;
                                if (r2 > 0.0 && r2 <= h2) {
                                    col_idx_out[out_k++] = j;
                                }
                            }
                            pos++;
                        }
                    }
                }
            }
        }
    }

    free(entries); free(counts);
    return BM_OK;
}

static inline float pd_bond_micromodulus(const bm_fracture_peridyn_params *p)
{
    double d2 = (double)p->horizon * (double)p->horizon;
    if (p->dim == 3u) {
        double k_mod =
            (double)p->young_mod / (3.0 * (1.0 - 2.0 * (double)p->poisson));
        return (float)((18.0 * k_mod) / (M_PI * d2 * d2));
    }
    double d3 = d2 * (double)p->horizon;
    if ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u) {
        return (float)((9.0 * (double)p->young_mod) /
                       (M_PI * (double)p->thickness * d3));
    }
    return (float)((48.0 * (double)p->young_mod) /
                   (5.0 * M_PI * (double)p->thickness * d3));
}

typedef struct pd_eval_ctx {
    const float *x_ref;
    const float *u;
    const uint32_t *row_ptr;
    const uint32_t *col_idx;
    uint32_t *bond_alive;
    float *m_theta; // [N * 2] = {m_i, theta_i} for OSB
    float *force_out;
    float *damage_out;
    uint32_t b0, b1, n_particles, n_bonds, dim, parts;
    int is_osb, can_break;
    float c_bond, k_mod, mu_mod, s0;
    _Atomic uint32_t status;
    _Atomic uint32_t broken_cnt;
} pd_eval_ctx;

static void pd_bond_worker(void *vctx, uint32_t idx)
{
    pd_eval_ctx *c = (pd_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t i1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u;
    uint32_t brk_loc = 0u;
    int is3d = (c->dim == 3u);
    float c_b = c->c_bond, s0 = c->s0;
    int can_brk = c->can_break;

    for (uint32_t i = i0; i < i1; i++) {
        float xi = c->x_ref[4u * i], yi = c->x_ref[4u * i + 1u];
        float zi = is3d ? c->x_ref[4u * i + 2u] : 0.0f;
        float vi = c->x_ref[4u * i + 3u];
        float uxi = c->u[4u * i], uyi = c->u[4u * i + 1u];
        float uzi = is3d ? c->u[4u * i + 2u] : 0.0f;
        float ufi = c->u[4u * i + 3u];
        if (!isfinite(xi) || !isfinite(yi) || !isfinite(zi) || !isfinite(vi) ||
            !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi) ||
            !isfinite(ufi)) {
            st_loc |= FR_ST_NONFINITE;
            continue;
        }
        if (!valid_pos_f32(vi)) { st_loc |= FR_ST_RANGE; continue; }

        uint32_t rs = c->row_ptr[i], re = c->row_ptr[i + 1u];
        if (re < rs || re > c->n_bonds) { st_loc |= FR_ST_RANGE; continue; }
        double fx = 0.0, fy = 0.0, fz = 0.0, wi = 0.0;
        double v_alive = 0.0, v_tot = 0.0;

        for (uint32_t k = rs; k < re; k++) {
            uint32_t j = c->col_idx[k];
            uint32_t alive = c->bond_alive[k];
            if (j >= c->n_particles || j == i || alive > 1u) {
                st_loc |= FR_ST_RANGE;
                continue;
            }
            float xj = c->x_ref[4u * j], yj = c->x_ref[4u * j + 1u];
            float zj = is3d ? c->x_ref[4u * j + 2u] : 0.0f;
            float vj = c->x_ref[4u * j + 3u];
            float uxj = c->u[4u * j], uyj = c->u[4u * j + 1u];
            float uzj = is3d ? c->u[4u * j + 2u] : 0.0f;
            if (!isfinite(xj) || !isfinite(yj) || !isfinite(zj) ||
                !isfinite(vj) || !isfinite(uxj) || !isfinite(uyj) ||
                !isfinite(uzj)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }
            if (!valid_pos_f32(vj)) { st_loc |= FR_ST_RANGE; continue; }
            v_tot += (double)vj;
            if (alive == 0u) continue;

            float rx = xj - xi;
            float ry = yj - yi;
            float rz = is3d ? (zj - zi) : 0.0f;
            float xi_len = safe_hypot3_f(rx, ry, rz);
            if (!valid_pos_f32(xi_len)) { st_loc |= FR_ST_RANGE; continue; }

            float yx = rx + (uxj - uxi);
            float yy = ry + (uyj - uyi);
            float yz = is3d ? (rz + (uzj - uzi)) : 0.0f;
            float y_len = safe_hypot3_f(yx, yy, yz);
            if (!isfinite(y_len)) { st_loc |= FR_ST_NONFINITE; continue; }

            float s = (y_len - xi_len) / xi_len;
            if (!isfinite(s)) { st_loc |= FR_ST_NONFINITE; continue; }
            if (can_brk && s > s0) {
                c->bond_alive[k] = 0u;
                brk_loc++;
                continue;
            }
            v_alive += (double)vj;
            if (y_len > 1.17549435e-38f) {
                float fmag = (c_b * s) * vj;
                fx += (double)fmag * ((double)yx / (double)y_len);
                fy += (double)fmag * ((double)yy / (double)y_len);
                if (is3d) fz += (double)fmag * ((double)yz / (double)y_len);
                wi += 0.25 * (double)c_b * (double)s * (double)s *
                      (double)xi_len * (double)vj;
            }
        }
        float phi = v_tot > 0.0 ? (float)(1.0 - v_alive / v_tot) : 0.0f;
        if (phi < 0.0f) phi = 0.0f;
        if (phi > 1.0f) phi = 1.0f;
        float fxf = (float)fx, fyf = (float)fy, fzf = is3d ? (float)fz : 0.0f;
        float wif = (float)wi;
        if (!isfinite(fxf) || !isfinite(fyf) || !isfinite(fzf) ||
            !isfinite(wif) || !isfinite(phi)) {
            st_loc |= FR_ST_NONFINITE;
        }
        c->force_out[4u * i] = fxf;
        c->force_out[4u * i + 1u] = fyf;
        c->force_out[4u * i + 2u] = fzf;
        c->force_out[4u * i + 3u] = wif;
        c->damage_out[i] = phi;
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
    if (brk_loc != 0u) {
        atomic_fetch_add_explicit(&c->broken_cnt, brk_loc,
                                  memory_order_relaxed);
    }
}

static void pd_osb_pass1_worker(void *vctx, uint32_t idx)
{
    pd_eval_ctx *c = (pd_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t i1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u, brk_loc = 0u;
    int is3d = (c->dim == 3u);
    float d_f = is3d ? 3.0f : 2.0f;
    float s0 = c->s0;
    int can_brk = c->can_break;

    for (uint32_t i = i0; i < i1; i++) {
        float xi = c->x_ref[4u * i], yi = c->x_ref[4u * i + 1u];
        float zi = is3d ? c->x_ref[4u * i + 2u] : 0.0f;
        float vi = c->x_ref[4u * i + 3u];
        float uxi = c->u[4u * i], uyi = c->u[4u * i + 1u];
        float uzi = is3d ? c->u[4u * i + 2u] : 0.0f;
        float ufi = c->u[4u * i + 3u];
        if (!isfinite(xi) || !isfinite(yi) || !isfinite(zi) || !isfinite(vi) ||
            !isfinite(uxi) || !isfinite(uyi) || !isfinite(uzi) ||
            !isfinite(ufi)) {
            st_loc |= FR_ST_NONFINITE;
            continue;
        }
        if (!valid_pos_f32(vi)) { st_loc |= FR_ST_RANGE; continue; }

        uint32_t rs = c->row_ptr[i], re = c->row_ptr[i + 1u];
        if (re < rs || re > c->n_bonds) { st_loc |= FR_ST_RANGE; continue; }
        double mi = 0.0, num_th = 0.0, v_alive = 0.0, v_tot = 0.0;

        for (uint32_t k = rs; k < re; k++) {
            uint32_t j = c->col_idx[k];
            uint32_t alive = c->bond_alive[k];
            if (j >= c->n_particles || j == i || alive > 1u) {
                st_loc |= FR_ST_RANGE;
                continue;
            }
            float xj = c->x_ref[4u * j], yj = c->x_ref[4u * j + 1u];
            float zj = is3d ? c->x_ref[4u * j + 2u] : 0.0f;
            float vj = c->x_ref[4u * j + 3u];
            float uxj = c->u[4u * j], uyj = c->u[4u * j + 1u];
            float uzj = is3d ? c->u[4u * j + 2u] : 0.0f;
            if (!isfinite(xj) || !isfinite(yj) || !isfinite(zj) ||
                !isfinite(vj) || !isfinite(uxj) || !isfinite(uyj) ||
                !isfinite(uzj)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }
            if (!valid_pos_f32(vj)) { st_loc |= FR_ST_RANGE; continue; }
            v_tot += (double)vj;
            if (alive == 0u) continue;

            float rx = xj - xi;
            float ry = yj - yi;
            float rz = is3d ? (zj - zi) : 0.0f;
            float xi_len = safe_hypot3_f(rx, ry, rz);
            if (!valid_pos_f32(xi_len)) { st_loc |= FR_ST_RANGE; continue; }

            float yx = rx + (uxj - uxi);
            float yy = ry + (uyj - uyi);
            float yz = is3d ? (rz + (uzj - uzi)) : 0.0f;
            float y_len = safe_hypot3_f(yx, yy, yz);
            if (!isfinite(y_len)) { st_loc |= FR_ST_NONFINITE; continue; }

            float ext = y_len - xi_len;
            float s = ext / xi_len;
            if (!isfinite(s)) { st_loc |= FR_ST_NONFINITE; continue; }
            if (can_brk && s > s0) {
                c->bond_alive[k] = 0u;
                brk_loc++;
                continue;
            }
            v_alive += (double)vj;
            mi += (double)xi_len * (double)xi_len * (double)vj;
            num_th += (double)xi_len * (double)ext * (double)vj;
        }
        float m_f = (float)mi;
        float th_f = (mi > 1e-36) ? (float)((double)d_f * (num_th / mi)) : 0.0f;
        float phi = v_tot > 0.0 ? (float)(1.0 - v_alive / v_tot) : 0.0f;
        if (phi < 0.0f) phi = 0.0f;
        if (phi > 1.0f) phi = 1.0f;
        if (!isfinite(m_f) || !isfinite(th_f) || !isfinite(phi)) {
            st_loc |= FR_ST_NONFINITE;
        }
        c->m_theta[2u * i] = m_f;
        c->m_theta[2u * i + 1u] = th_f;
        c->damage_out[i] = phi;
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
    if (brk_loc != 0u) {
        atomic_fetch_add_explicit(&c->broken_cnt, brk_loc,
                                  memory_order_relaxed);
    }
}

static void pd_osb_pass2_worker(void *vctx, uint32_t idx)
{
    pd_eval_ctx *c = (pd_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t i1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u;
    int is3d = (c->dim == 3u);
    float d_f = is3d ? 3.0f : 2.0f;
    float c_vol = d_f * c->k_mod;
    float c_dev = (is3d ? 15.0f : 8.0f) * c->mu_mod;

    for (uint32_t i = i0; i < i1; i++) {
        float xi = c->x_ref[4u * i], yi = c->x_ref[4u * i + 1u];
        float zi = is3d ? c->x_ref[4u * i + 2u] : 0.0f;
        float uxi = c->u[4u * i], uyi = c->u[4u * i + 1u];
        float uzi = is3d ? c->u[4u * i + 2u] : 0.0f;
        float mi = c->m_theta[2u * i], thi = c->m_theta[2u * i + 1u];
        float inv_d = 1.0f / d_f;

        uint32_t rs = c->row_ptr[i], re = c->row_ptr[i + 1u];
        double fx = 0.0, fy = 0.0, fz = 0.0, w_dev = 0.0;

        for (uint32_t k = rs; k < re; k++) {
            if (c->bond_alive[k] == 0u) continue;
            uint32_t j = c->col_idx[k];
            float vj = c->x_ref[4u * j + 3u];
            float mj = c->m_theta[2u * j], thj = c->m_theta[2u * j + 1u];

            float rx = c->x_ref[4u * j] - xi;
            float ry = c->x_ref[4u * j + 1u] - yi;
            float rz = is3d ? (c->x_ref[4u * j + 2u] - zi) : 0.0f;
            float xi_len = safe_hypot3_f(rx, ry, rz);

            float yx = rx + (c->u[4u * j] - uxi);
            float yy = ry + (c->u[4u * j + 1u] - uyi);
            float yz = is3d ? (rz + (c->u[4u * j + 2u] - uzi)) : 0.0f;
            float y_len = safe_hypot3_f(yx, yy, yz);
            float ext = y_len - xi_len;

            float ed_i = ext - (thi * inv_d) * xi_len;
            float ed_j = ext - (thj * inv_d) * xi_len;
            float ti =
                (mi > 1.17549435e-38f)
                    ? ((c_vol * thi * xi_len + c_dev * ed_i) / mi)
                    : 0.0f;
            float tj =
                (mj > 1.17549435e-38f)
                    ? ((c_vol * thj * xi_len + c_dev * ed_j) / mj)
                    : 0.0f;
            if (y_len > 1.17549435e-38f) {
                float fmag = (ti + tj) * vj;
                fx += (double)fmag * ((double)yx / (double)y_len);
                fy += (double)fmag * ((double)yy / (double)y_len);
                if (is3d) fz += (double)fmag * ((double)yz / (double)y_len);
            }
            w_dev += (double)ed_i * (double)ed_i * (double)vj;
        }
        double wi = 0.5 * (double)c->k_mod * (double)thi * (double)thi +
                    (mi > 1e-36 ? (0.5 * (double)c_dev * (w_dev / (double)mi))
                                : 0.0);
        float fxf = (float)fx, fyf = (float)fy, fzf = is3d ? (float)fz : 0.0f;
        float wif = (float)wi;
        if (!isfinite(fxf) || !isfinite(fyf) || !isfinite(fzf) ||
            !isfinite(wif)) {
            st_loc |= FR_ST_NONFINITE;
        }
        c->force_out[4u * i] = fxf;
        c->force_out[4u * i + 1u] = fyf;
        c->force_out[4u * i + 2u] = fzf;
        c->force_out[4u * i + 3u] = wif;
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
}

static bm_status pd_validate_inputs(
    const float *x_ref_in, const float *u_io, const float *v_io,
    const float *b_force_in, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, const uint32_t *bond_alive_io,
    const bm_fracture_peridyn_params *p)
{
    uint32_t n = p->n_particles, m = p->n_bonds;
    if (neon_check_finite_arr(x_ref_in, (size_t)n * 4u) != 0u ||
        neon_check_finite_arr(u_io, (size_t)n * 4u) != 0u ||
        (v_io != NULL && neon_check_finite_arr(v_io, (size_t)n * 4u) != 0u) ||
        (b_force_in != NULL &&
         neon_check_finite_arr(b_force_in, (size_t)n * 4u) != 0u)) {
        return BM_ERR_NONFINITE;
    }
    if (row_ptr_in[0] != 0u || row_ptr_in[n] != m) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < n; i++) {
        if (!valid_pos_f32(x_ref_in[4u * i + 3u])) return BM_ERR_RANGE;
        if (row_ptr_in[i + 1u] < row_ptr_in[i]) return BM_ERR_RANGE;
    }
    for (uint32_t k = 0u; k < m; k++) {
        if (col_idx_in[k] >= n || bond_alive_io[k] > 1u) return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t k = row_ptr_in[i]; k < row_ptr_in[i + 1u]; k++) {
            if (col_idx_in[k] == i) return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_bond_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, uint32_t *bond_alive_io, float *force_out,
    float *damage_out, const bm_fracture_peridyn_params *p, uint32_t b0,
    uint32_t b1, uint32_t *broken_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 64u);
    pd_eval_ctx ctx = {
        x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io, NULL,
        force_out, damage_out, b0, b1, p->n_particles, p->n_bonds, p->dim,
        parts, 0,
        (p->s0 > 0.0f && (p->flags & BM_FRACTURE_PD_FLAG_NO_BREAK) == 0u),
        pd_bond_micromodulus(p), 0.0f, 0.0f, p->s0, 0u, 0u};
    if (parts > 1u) bm_sme_pool_run(pd_bond_worker, &ctx, parts);
    else pd_bond_worker(&ctx, 0u);
    bm_status st = flags_to_status(atomic_load(&ctx.status));
    if (st != BM_OK) return st;
    if (broken_out != NULL) *broken_out = atomic_load(&ctx.broken_cnt);
    if (sc_out != NULL) {
        host_scan_stats_f32(force_out + (size_t)b0 * 4u, (size_t)span * 4u, 1u,
                            tot_out, sc_out, ss_out, pk_out);
    }
    return BM_OK;
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_osb_pass1_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, uint32_t *bond_alive_io, float *m_theta,
    float *damage_out, const bm_fracture_peridyn_params *p, uint32_t b0,
    uint32_t b1, uint32_t *broken_out)
{
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 64u);
    pd_eval_ctx ctx = {
        x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io, m_theta, NULL,
        damage_out, b0, b1, p->n_particles, p->n_bonds, p->dim, parts, 1,
        (p->s0 > 0.0f && (p->flags & BM_FRACTURE_PD_FLAG_NO_BREAK) == 0u),
        0.0f, 0.0f, 0.0f, p->s0, 0u, 0u};
    if (parts > 1u) bm_sme_pool_run(pd_osb_pass1_worker, &ctx, parts);
    else pd_osb_pass1_worker(&ctx, 0u);
    if (broken_out != NULL) *broken_out = atomic_load(&ctx.broken_cnt);
    return flags_to_status(atomic_load(&ctx.status));
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_peridyn_osb_pass2_range(
    const float *x_ref_in, const float *u_io, const uint32_t *row_ptr_in,
    const uint32_t *col_idx_in, const uint32_t *bond_alive_io,
    const float *m_theta, float *force_out, const bm_fracture_peridyn_params *p,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 64u);
    float mu = p->young_mod / (2.0f * (1.0f + p->poisson));
    float k_mod =
        p->dim == 3u
            ? p->young_mod / (3.0f * (1.0f - 2.0f * p->poisson))
            : ((p->flags & BM_FRACTURE_PD_FLAG_PLANE_STRESS) != 0u
                   ? p->young_mod / (2.0f * (1.0f - p->poisson))
                   : p->young_mod /
                         (2.0f * (1.0f + p->poisson) *
                          (1.0f - 2.0f * p->poisson)));
    pd_eval_ctx ctx = {x_ref_in, u_io, row_ptr_in, col_idx_in,
                       (uint32_t *)(uintptr_t)bond_alive_io,
                       (float *)(uintptr_t)m_theta, force_out, NULL, b0, b1,
                       p->n_particles, p->n_bonds, p->dim, parts, 1, 0, 0.0f,
                       k_mod, mu, p->s0, 0u, 0u};
    if (parts > 1u) bm_sme_pool_run(pd_osb_pass2_worker, &ctx, parts);
    else pd_osb_pass2_worker(&ctx, 0u);
    bm_status st = flags_to_status(atomic_load(&ctx.status));
    if (st != BM_OK) return st;
    if (sc_out != NULL) {
        host_scan_stats_f32(force_out + (size_t)b0 * 4u, (size_t)span * 4u, 1u,
                            tot_out, sc_out, ss_out, pk_out);
    }
    return BM_OK;
}

bm_status bm_cpu_fracture_peridyn_f32(
    const float *x_ref_in, float *u_io, float *v_io, const float *b_force_in,
    const uint32_t *row_ptr_in, const uint32_t *col_idx_in,
    uint32_t *bond_alive_io, float *force_out, float *damage_out,
    const bm_fracture_peridyn_params *params, bm_fracture_info *info)
{
    bm_status st = bm_fracture_peridyn_params_check(params);
    if (st != BM_OK) return st;
    if (x_ref_in == NULL || u_io == NULL || row_ptr_in == NULL ||
        col_idx_in == NULL || bond_alive_io == NULL || force_out == NULL ||
        damage_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_steps > 0u && v_io == NULL) return BM_ERR_ARG;

    uint32_t n = params->n_particles, m = params->n_bonds;
    const fr_ptr_range outs[] = {
        {u_io, (size_t)n * 16u},
        {v_io, v_io != NULL ? (size_t)n * 16u : 0u},
        {bond_alive_io, (size_t)m * 4u},
        {force_out, (size_t)n * 16u},
        {damage_out, (size_t)n * 4u},
    };
    const fr_ptr_range ins[] = {
        {x_ref_in, (size_t)n * 16u},
        {b_force_in, b_force_in != NULL ? (size_t)n * 16u : 0u},
        {row_ptr_in, ((size_t)n + 1u) * 4u},
        {col_idx_in, (size_t)m * 4u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    st = pd_validate_inputs(x_ref_in, u_io, v_io, b_force_in, row_ptr_in,
                            col_idx_in, bond_alive_io, params);
    if (st != BM_OK) return st;

    float *m_theta = NULL;
    if (params->model == BM_FRACTURE_PD_OSB) {
        m_theta = (float *)malloc((size_t)n * 2u * sizeof(float));
        if (m_theta == NULL) return BM_ERR_MEMORY;
    }

    uint32_t total_broken = 0u;
    uint32_t brk = 0u;
    if (params->model == BM_FRACTURE_PD_BOND) {
        st = bm_fracture_cpu_peridyn_bond_range(
            x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io, force_out,
            damage_out, params, 0u, n, &brk, NULL, NULL, NULL, NULL);
    } else {
        st = bm_fracture_cpu_peridyn_osb_pass1_range(
            x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io, m_theta,
            damage_out, params, 0u, n, &brk);
        if (st == BM_OK) {
            st = bm_fracture_cpu_peridyn_osb_pass2_range(
                x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io, m_theta,
                force_out, params, 0u, n, NULL, NULL, NULL, NULL);
        }
    }
    total_broken += brk;

    if (st == BM_OK && params->n_steps > 0u) {
        float dt = params->dt;
        float half_dt_rho = 0.5f * (dt / params->density);
        float damp_fac =
            params->damping > 0.0f ? (1.0f / (1.0f + 0.5f * params->damping * dt))
                                   : 1.0f;
        int is3d = (params->dim == 3u);

        for (uint32_t step = 0u; step < params->n_steps && st == BM_OK; step++) {
            // Half-kick + drift
            for (uint32_t i = 0u; i < n; i++) {
                if (u_io[4u * i + 3u] > 0.5f) {
                    v_io[4u * i] = 0.0f;
                    v_io[4u * i + 1u] = 0.0f;
                    v_io[4u * i + 2u] = 0.0f;
                    continue;
                }
                float bx = b_force_in != NULL ? b_force_in[4u * i] : 0.0f;
                float by = b_force_in != NULL ? b_force_in[4u * i + 1u] : 0.0f;
                float bz = (is3d && b_force_in != NULL) ? b_force_in[4u * i + 2u]
                                                        : 0.0f;
                float vx = (v_io[4u * i] + half_dt_rho * (force_out[4u * i] + bx)) *
                           damp_fac;
                float vy = (v_io[4u * i + 1u] +
                            half_dt_rho * (force_out[4u * i + 1u] + by)) *
                           damp_fac;
                float vz = is3d ? ((v_io[4u * i + 2u] +
                                    half_dt_rho * (force_out[4u * i + 2u] + bz)) *
                                   damp_fac)
                                : 0.0f;
                v_io[4u * i] = vx;
                v_io[4u * i + 1u] = vy;
                v_io[4u * i + 2u] = vz;
                u_io[4u * i] += dt * vx;
                u_io[4u * i + 1u] += dt * vy;
                if (is3d) u_io[4u * i + 2u] += dt * vz;
            }
            if (neon_check_finite_arr(u_io, (size_t)n * 4u) != 0u ||
                neon_check_finite_arr(v_io, (size_t)n * 4u) != 0u) {
                st = BM_ERR_NONFINITE;
                break;
            }

            brk = 0u;
            if (params->model == BM_FRACTURE_PD_BOND) {
                st = bm_fracture_cpu_peridyn_bond_range(
                    x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io,
                    force_out, damage_out, params, 0u, n, &brk, NULL, NULL,
                    NULL, NULL);
            } else {
                st = bm_fracture_cpu_peridyn_osb_pass1_range(
                    x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io,
                    m_theta, damage_out, params, 0u, n, &brk);
                if (st == BM_OK) {
                    st = bm_fracture_cpu_peridyn_osb_pass2_range(
                        x_ref_in, u_io, row_ptr_in, col_idx_in, bond_alive_io,
                        m_theta, force_out, params, 0u, n, NULL, NULL, NULL,
                        NULL);
                }
            }
            total_broken += brk;
            if (st != BM_OK) break;

            // Second half-kick
            for (uint32_t i = 0u; i < n; i++) {
                if (u_io[4u * i + 3u] > 0.5f) continue;
                float bx = b_force_in != NULL ? b_force_in[4u * i] : 0.0f;
                float by = b_force_in != NULL ? b_force_in[4u * i + 1u] : 0.0f;
                float bz = (is3d && b_force_in != NULL) ? b_force_in[4u * i + 2u]
                                                        : 0.0f;
                v_io[4u * i] =
                    (v_io[4u * i] + half_dt_rho * (force_out[4u * i] + bx)) *
                    damp_fac;
                v_io[4u * i + 1u] =
                    (v_io[4u * i + 1u] +
                     half_dt_rho * (force_out[4u * i + 1u] + by)) *
                    damp_fac;
                if (is3d) {
                    v_io[4u * i + 2u] =
                        (v_io[4u * i + 2u] +
                         half_dt_rho * (force_out[4u * i + 2u] + bz)) *
                        damp_fac;
                }
            }
            if (neon_check_finite_arr(v_io, (size_t)n * 4u) != 0u) {
                st = BM_ERR_NONFINITE;
                break;
            }
        }
    }

    free(m_theta);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        host_scan_stats_f32(force_out, (size_t)n * 4u, 1u, &tot, &sc, &ss, &pk);
        double w_tot = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            w_tot += (double)force_out[4u * i + 3u] * (double)x_ref_in[4u * i + 3u];
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->iters_used = params->n_steps;
        info->aux_count = total_broken;
        info->total_value = tot;
        info->aux_value = w_tot;
        info->output_rms = sc * sqrt(ss / ((double)n * 4.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched LEFM Domain J-Integral & Interaction M-Integral SIFs
// ---------------------------------------------------------------------------

typedef struct ji_pt_aux {
    float cos_t, sin_t;
    float s1_xx, s1_yy, s1_xy, u1_xx, u1_yx;
    float s2_xx, s2_yy, s2_xy, u2_xx, u2_yx;
    float s3_xz, s3_yz, u3_zx;
    float st_xx, st_yy, st_xy, ut_xx, ut_yx;
    uint32_t ring_mask;
    float qw[BM_FRACTURE_JI_MAX_RINGS];
} ji_pt_aux;

typedef struct ji_eval_ctx {
    const float *pts;
    const float *grad_u;
    const float *rings;
    const ji_pt_aux *aux;
    float *sif_out;
    uint32_t b0, b1, n_pts, n_rings, parts;
    int shared_pts, plane_stress;
    float lam, mu, ep, nup, kappa;
    _Atomic uint32_t status;
} ji_eval_ctx;

static void ji_worker(void *vctx, uint32_t idx)
{
    ji_eval_ctx *c = (ji_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t f0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t f1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u;
    uint32_t n_pts = c->n_pts, n_rings = c->n_rings;
    float lam = c->lam, mu = c->mu, ep = c->ep, nup = c->nup, kap = c->kappa;
    float inv_2mu = 0.5f / mu;
    float inv_pi_ep = (float)(1.0 / (M_PI * (double)ep));
    float inv_pi = (float)(1.0 / M_PI);
    float inv_sqrt_2pi = (float)(1.0 / sqrt(2.0 * M_PI));

    float r_in[BM_FRACTURE_JI_MAX_RINGS];
    float r_out[BM_FRACTURE_JI_MAX_RINGS];
    float inv_dr[BM_FRACTURE_JI_MAX_RINGS];
    for (uint32_t r = 0u; r < n_rings; r++) {
        r_in[r] = c->rings[2u * r];
        r_out[r] = c->rings[2u * r + 1u];
        inv_dr[r] = 1.0f / (r_out[r] - r_in[r]);
    }

    for (uint32_t f = f0; f < f1; f++) {
        const float *fp = c->shared_pts ? c->pts
                                        : (c->pts + (size_t)f * n_pts * 4u);
        const float *fg = c->grad_u + (size_t)f * n_pts * 8u;

        double acc_j[BM_FRACTURE_JI_MAX_RINGS];
        double acc_m1[BM_FRACTURE_JI_MAX_RINGS];
        double acc_m2[BM_FRACTURE_JI_MAX_RINGS];
        double acc_m3[BM_FRACTURE_JI_MAX_RINGS];
        double acc_mt[BM_FRACTURE_JI_MAX_RINGS];
        for (uint32_t r = 0u; r < n_rings; r++) {
            acc_j[r] = acc_m1[r] = acc_m2[r] = acc_m3[r] = acc_mt[r] = 0.0;
        }

        if (c->aux != NULL) {
            const ji_pt_aux *ax = c->aux;
            for (uint32_t p = 0u; p < n_pts; p++) {
                float uxx = fg[8u * p], uxy = fg[8u * p + 1u];
                float uyx = fg[8u * p + 2u], uyy = fg[8u * p + 3u];
                float uzx = fg[8u * p + 4u], uzy = fg[8u * p + 5u];
                if (!isfinite(uxx) || !isfinite(uxy) || !isfinite(uyx) ||
                    !isfinite(uyy) || !isfinite(uzx) || !isfinite(uzy)) {
                    st_loc |= FR_ST_NONFINITE;
                    continue;
                }
                uint32_t rmask = ax[p].ring_mask;
                if (rmask == 0u) continue;
                float tr = uxx + uyy;
                float lam_tr = (lam != 0.0f) ? (lam * tr) : 0.0f;
                float sxx = lam_tr + 2.0f * mu * uxx;
                float syy = lam_tr + 2.0f * mu * uyy;
                float gxy = uxy + uyx;
                float sxy = mu * gxy;
                float sxz = mu * uzx, syz = mu * uzy;
                float w_el = 0.5f * (sxx * uxx + syy * uyy + sxy * gxy +
                                     sxz * uzx + syz * uzy);
                const ji_pt_aux *ap = &ax[p];
                float ct = ap->cos_t, st_s = ap->sin_t;
                float w12_1 = ap->s1_xx * uxx + ap->s1_yy * uyy + ap->s1_xy * gxy;
                float w12_2 = ap->s2_xx * uxx + ap->s2_yy * uyy + ap->s2_xy * gxy;
                float w12_3 = ap->s3_xz * uzx + ap->s3_yz * uzy;
                float w12_t = ap->st_xx * uxx + ap->st_yy * uyy + ap->st_xy * gxy;

                float jp = (sxx * uxx + sxy * uyx + sxz * uzx - w_el) * ct +
                           (sxy * uxx + syy * uyx + syz * uzx) * st_s;
                float m1p = (sxx * ap->u1_xx + sxy * ap->u1_yx + ap->s1_xx * uxx + ap->s1_xy * uyx - w12_1) * ct +
                            (sxy * ap->u1_xx + syy * ap->u1_yx + ap->s1_xy * uxx + ap->s1_yy * uyx) * st_s;
                float m2p = (sxx * ap->u2_xx + sxy * ap->u2_yx + ap->s2_xx * uxx + ap->s2_xy * uyx - w12_2) * ct +
                            (sxy * ap->u2_xx + syy * ap->u2_yx + ap->s2_xy * uxx + ap->s2_yy * uyx) * st_s;
                float m3p = (sxz * ap->u3_zx + ap->s3_xz * uzx - w12_3) * ct +
                            (syz * ap->u3_zx + ap->s3_yz * uzx) * st_s;
                float mtp = (sxx * ap->ut_xx + sxy * ap->ut_yx + ap->st_xx * uxx + ap->st_xy * uyx - w12_t) * ct +
                            (sxy * ap->ut_xx + syy * ap->ut_yx + ap->st_xy * uxx + ap->st_yy * uyx) * st_s;
                if (!isfinite(jp) || !isfinite(m1p) || !isfinite(m2p) ||
                    !isfinite(m3p) || !isfinite(mtp)) {
                    st_loc |= FR_ST_NONFINITE;
                    continue;
                }
                for (uint32_t r = 0u; r < n_rings; r++) {
                    if ((rmask & (1u << r)) == 0u) continue;
                    double qw = (double)ap->qw[r];
                    acc_j[r] += (double)jp * qw;
                    acc_m1[r] += (double)m1p * qw;
                    acc_m2[r] += (double)m2p * qw;
                    acc_m3[r] += (double)m3p * qw;
                    acc_mt[r] += (double)mtp * qw;
                }
            }
        } else {
        for (uint32_t p = 0u; p < n_pts; p++) {
            float x = fp[4u * p], y = fp[4u * p + 1u], w_a = fp[4u * p + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(w_a)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }
            float uxx = fg[8u * p], uxy = fg[8u * p + 1u];
            float uyx = fg[8u * p + 2u], uyy = fg[8u * p + 3u];
            float uzx = fg[8u * p + 4u], uzy = fg[8u * p + 5u];
            if (!isfinite(uxx) || !isfinite(uxy) || !isfinite(uyx) ||
                !isfinite(uyy) || !isfinite(uzx) || !isfinite(uzy)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }
            if (w_a < 0.0f) { st_loc |= FR_ST_RANGE; continue; }
            if (w_a == 0.0f) continue;

            float rad = safe_hypot2_f(x, y);
            if (!isfinite(rad)) { st_loc |= FR_ST_NONFINITE; continue; }

            // Check whether point lies in any annular ring (r_in < rad < r_out).
            uint32_t ring_mask = 0u;
            for (uint32_t r = 0u; r < n_rings; r++) {
                if (rad > r_in[r] && rad < r_out[r]) ring_mask |= (1u << r);
            }
            if (ring_mask == 0u || !valid_pos_f32(rad)) continue;

            // Physical linear-elastic stress and strain energy density.
            float tr = uxx + uyy;
            float lam_tr = (lam != 0.0f) ? (lam * tr) : 0.0f;
            float sxx = lam_tr + 2.0f * mu * uxx;
            float syy = lam_tr + 2.0f * mu * uyy;
            float gxy = uxy + uyx;
            float sxy = mu * gxy;
            float sxz = mu * uzx;
            float syz = mu * uzy;
            float w_el = 0.5f * (sxx * uxx + syy * uyy + sxy * gxy +
                                 sxz * uzx + syz * uzy);

            // Polar coordinates and half-angle trig for Williams fields.
            float cos_t = x / rad;
            float sin_t = y / rad;
            float th = atan2f(y, x);
            float hth = 0.5f * th;
            float ch = cosf(hth), sh = sinf(hth);
            float s3h = sinf(1.5f * th), c3h = cosf(1.5f * th);
            float fac = inv_sqrt_2pi / sqrtf(rad);

            // Auxiliary Mode I (K_I = 1)
            float s1_xx = fac * ch * (1.0f - sh * s3h);
            float s1_yy = fac * ch * (1.0f + sh * s3h);
            float s1_xy = fac * ch * sh * c3h;
            float c_k1 = kap - cos_t;
            float f_u1 = fac * inv_2mu;
            float dur1 = 0.5f * f_u1 * ch * c_k1;
            float dut1 = f_u1 * (-0.5f * sh * c_k1 + ch * sin_t);
            float dvr1 = 0.5f * f_u1 * sh * c_k1;
            float dvt1 = f_u1 * (0.5f * ch * c_k1 + sh * sin_t);
            float u1_xx = cos_t * dur1 - sin_t * dut1;
            float u1_yx = cos_t * dvr1 - sin_t * dvt1;
            float w12_1 = s1_xx * uxx + s1_yy * uyy + s1_xy * gxy;

            // Auxiliary Mode II (K_II = 1)
            float s2_xx = -fac * sh * (2.0f + ch * c3h);
            float s2_yy = fac * sh * ch * c3h;
            float s2_xy = fac * ch * (1.0f - sh * s3h);
            float c_k2a = kap + 2.0f + cos_t;
            float c_k2b = kap - 2.0f + cos_t;
            float dur2 = 0.5f * f_u1 * sh * c_k2a;
            float dut2 = f_u1 * (0.5f * ch * c_k2a - sh * sin_t);
            float dvr2 = -0.5f * f_u1 * ch * c_k2b;
            float dvt2 = -f_u1 * (-0.5f * sh * c_k2b - ch * sin_t);
            float u2_xx = cos_t * dur2 - sin_t * dut2;
            float u2_yx = cos_t * dvr2 - sin_t * dvt2;
            float w12_2 = s2_xx * uxx + s2_yy * uyy + s2_xy * gxy;

            // Auxiliary Mode III (K_III = 1)
            float s3_xz = -fac * sh;
            float s3_yz = fac * ch;
            float u3_zx = s3_xz / mu;
            float w12_3 = s3_xz * uzx + s3_yz * uzy;

            // Auxiliary Flamant T-stress field (f_x = 1)
            float inv_pi_r = inv_pi / rad;
            float c2 = cos_t * cos_t, s2 = sin_t * sin_t;
            float st_xx = -inv_pi_r * c2 * cos_t;
            float st_yy = -inv_pi_r * cos_t * s2;
            float st_xy = -inv_pi_r * c2 * sin_t;
            float inv_pi_ep_r = inv_pi_ep / rad;
            float ut_xx = -inv_pi_ep_r * cos_t * (c2 - nup * s2);
            float ut_yx = inv_pi_ep_r * sin_t * ((1.0f + nup) * s2 - nup);
            float w12_t = st_xx * uxx + st_yy * uyy + st_xy * gxy;

            // Flux vector components (P_{1x}, P_{1y}) for J, M_I, M_II, M_III, M_T
            float jx = sxx * uxx + sxy * uyx + sxz * uzx - w_el;
            float jy = sxy * uxx + syy * uyx + syz * uzx;

            float m1x = sxx * u1_xx + sxy * u1_yx + s1_xx * uxx + s1_xy * uyx - w12_1;
            float m1y = sxy * u1_xx + syy * u1_yx + s1_xy * uxx + s1_yy * uyx;

            float m2x = sxx * u2_xx + sxy * u2_yx + s2_xx * uxx + s2_xy * uyx - w12_2;
            float m2y = sxy * u2_xx + syy * u2_yx + s2_xy * uxx + s2_yy * uyx;

            float m3x = sxz * u3_zx + s3_xz * uzx - w12_3;
            float m3y = syz * u3_zx + s3_yz * uzx;

            float mtx = sxx * ut_xx + sxy * ut_yx + st_xx * uxx + st_xy * uyx - w12_t;
            float mty = sxy * ut_xx + syy * ut_yx + st_xy * uxx + st_yy * uyx;

            // Radial projection: dot(P, grad(q)) = q'(r) * (P_x * cos_t + P_y * sin_t)
            float jp = jx * cos_t + jy * sin_t;
            float m1p = m1x * cos_t + m1y * sin_t;
            float m2p = m2x * cos_t + m2y * sin_t;
            float m3p = m3x * cos_t + m3y * sin_t;
            float mtp = mtx * cos_t + mty * sin_t;

            if (!isfinite(jp) || !isfinite(m1p) || !isfinite(m2p) ||
                !isfinite(m3p) || !isfinite(mtp)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }

            for (uint32_t r = 0u; r < n_rings; r++) {
                if ((ring_mask & (1u << r)) == 0u) continue;
                float t = (rad - r_in[r]) * inv_dr[r];
                float omt = 1.0f - t;
                // Smooth C2 quintic plateau q(t) = 1 - 10t^3 + 15t^4 - 6t^5,
                // dq/dt = -30 t^2 (1 - t)^2.
                float qp = (-30.0f * (t * t) * (omt * omt)) * inv_dr[r];
                double qw = (double)qp * (double)w_a;
                acc_j[r] += (double)jp * qw;
                acc_m1[r] += (double)m1p * qw;
                acc_m2[r] += (double)m2p * qw;
                acc_m3[r] += (double)m3p * qw;
                acc_mt[r] += (double)mtp * qw;
            }
        }
        }

        for (uint32_t r = 0u; r < n_rings; r++) {
            double jv = acc_j[r];
            double ki = 0.5 * (double)ep * acc_m1[r];
            double kii = 0.5 * (double)ep * acc_m2[r];
            double kiii = (double)mu * acc_m3[r];
            double gir = (ki * ki + kii * kii) / (double)ep +
                         (kiii * kiii) / (2.0 * (double)mu);
            double psi = (ki == 0.0 && kii == 0.0) ? 0.0 : atan2(kii, ki);
            double tstr = (double)ep * acc_mt[r];

            float *out = c->sif_out + ((size_t)f * n_rings + r) * 8u;
            out[0] = (float)jv;
            out[1] = (float)ki;
            out[2] = (float)kii;
            out[3] = (float)kiii;
            out[4] = (float)gir;
            out[5] = (float)psi;
            out[6] = (float)tstr;
            out[7] = 0.0f;
            if (!isfinite(out[0]) || !isfinite(out[1]) || !isfinite(out[2]) ||
                !isfinite(out[3]) || !isfinite(out[4]) || !isfinite(out[5]) ||
                !isfinite(out[6])) {
                st_loc |= FR_ST_NONFINITE;
            }
        }
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_jintegral_range(
    const float *pts_in, const float *grad_u_in, const float *rings_in,
    float *sif_out, const bm_fracture_jintegral_params *p, uint32_t b0,
    uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 4u);
    int ps = (p->flags & BM_FRACTURE_JI_FLAG_PLANE_STRESS) != 0u;
    float nu = p->poisson;
    float mu = p->young_mod / (2.0f * (1.0f + nu));
    float ep = ps ? p->young_mod : (p->young_mod / (1.0f - nu * nu));
    float nup = ps ? nu : (nu / (1.0f - nu));
    float kap = ps ? ((3.0f - nu) / (1.0f + nu)) : (3.0f - 4.0f * nu);
    float lam = ps ? (p->young_mod * nu) / (1.0f - nu * nu)
                   : (p->young_mod * nu) / ((1.0f + nu) * (1.0f - 2.0f * nu));

    int shared_pts = (p->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) != 0u;
    ji_pt_aux *aux = NULL;
    uint32_t pre_st = 0u;
    if (shared_pts && span >= 2u) {
        aux = (ji_pt_aux *)calloc((size_t)p->n_pts, sizeof(ji_pt_aux));
        if (aux != NULL) {
            float r_in[BM_FRACTURE_JI_MAX_RINGS], r_out[BM_FRACTURE_JI_MAX_RINGS];
            float inv_dr[BM_FRACTURE_JI_MAX_RINGS];
            for (uint32_t r = 0u; r < p->n_rings; r++) {
                r_in[r] = rings_in[2u * r];
                r_out[r] = rings_in[2u * r + 1u];
                inv_dr[r] = 1.0f / (r_out[r] - r_in[r]);
            }
            const float inv_2mu = 0.5f / mu;
            const float inv_pi_ep = (float)(1.0 / (M_PI * (double)ep));
            const float inv_pi = 1.0f / (float)M_PI;
            const float inv_sqrt_2pi = 0.3989422804014327f;
            for (uint32_t i = 0u; i < p->n_pts; i++) {
                float x = pts_in[4u * i], y = pts_in[4u * i + 1u];
                float w_a = pts_in[4u * i + 2u];
                if (!isfinite(x) || !isfinite(y) || !isfinite(w_a)) {
                    pre_st |= FR_ST_NONFINITE;
                    continue;
                }
                if (w_a < 0.0f) { pre_st |= FR_ST_RANGE; continue; }
                if (w_a == 0.0f) continue;
                float rad = safe_hypot2_f(x, y);
                if (!isfinite(rad)) { pre_st |= FR_ST_NONFINITE; continue; }
                uint32_t rm = 0u;
                for (uint32_t r = 0u; r < p->n_rings; r++) {
                    if (rad > r_in[r] && rad < r_out[r]) rm |= (1u << r);
                }
                if (rm == 0u || !valid_pos_f32(rad)) continue;
                ji_pt_aux *ap = &aux[i];
                float ct = x / rad, st_s = y / rad;
                float th = atan2f(y, x);
                float ch = cosf(0.5f * th), sh = sinf(0.5f * th);
                float s3h = sinf(1.5f * th), c3h = cosf(1.5f * th);
                float fac = inv_sqrt_2pi / sqrtf(rad), f_u1 = fac * inv_2mu;
                ap->cos_t = ct; ap->sin_t = st_s;
                ap->s1_xx = fac * ch * (1.0f - sh * s3h);
                ap->s1_yy = fac * ch * (1.0f + sh * s3h);
                ap->s1_xy = fac * ch * sh * c3h;
                float ck1 = kap - ct;
                float dur1 = 0.5f * f_u1 * ch * ck1;
                float dut1 = f_u1 * (-0.5f * sh * ck1 + ch * st_s);
                float dvr1 = 0.5f * f_u1 * sh * ck1;
                float dvt1 = f_u1 * (0.5f * ch * ck1 + sh * st_s);
                ap->u1_xx = ct * dur1 - st_s * dut1;
                ap->u1_yx = ct * dvr1 - st_s * dvt1;

                ap->s2_xx = -fac * sh * (2.0f + ch * c3h);
                ap->s2_yy = fac * sh * ch * c3h;
                ap->s2_xy = ap->s1_xx;
                float ck2a = kap + 2.0f + ct, ck2b = kap - 2.0f + ct;
                float dur2 = 0.5f * f_u1 * sh * ck2a;
                float dut2 = f_u1 * (0.5f * ch * ck2a - sh * st_s);
                float dvr2 = -0.5f * f_u1 * ch * ck2b;
                float dvt2 = -f_u1 * (-0.5f * sh * ck2b - ch * st_s);
                ap->u2_xx = ct * dur2 - st_s * dut2;
                ap->u2_yx = ct * dvr2 - st_s * dvt2;

                ap->s3_xz = -fac * sh; ap->s3_yz = fac * ch;
                ap->u3_zx = ap->s3_xz / mu;

                float ipr = inv_pi / rad, iper = inv_pi_ep / rad;
                float c2 = ct * ct, s2 = st_s * st_s;
                ap->st_xx = -ipr * c2 * ct;
                ap->st_yy = -ipr * ct * s2;
                ap->st_xy = -ipr * c2 * st_s;
                ap->ut_xx = -iper * ct * (c2 - nup * s2);
                ap->ut_yx = iper * st_s * ((1.0f + nup) * s2 - nup);
                ap->ring_mask = rm;
                for (uint32_t r = 0u; r < p->n_rings; r++) {
                    if ((rm & (1u << r)) == 0u) continue;
                    float t = (rad - r_in[r]) * inv_dr[r];
                    float omt = 1.0f - t;
                    ap->qw[r] = ((-30.0f * (t * t) * (omt * omt)) * inv_dr[r]) * w_a;
                }
            }
        }
    }

    ji_eval_ctx ctx = {pts_in,
                       grad_u_in,
                       rings_in,
                       aux,
                       sif_out,
                       b0,
                       b1,
                       p->n_pts,
                       p->n_rings,
                       parts,
                       shared_pts,
                       ps,
                       lam,
                       mu,
                       ep,
                       nup,
                       kap,
                       pre_st};
    if (parts > 1u) bm_sme_pool_run(ji_worker, &ctx, parts);
    else ji_worker(&ctx, 0u);
    free(aux);
    bm_status st = flags_to_status(atomic_load(&ctx.status));
    if (st != BM_OK) return st;
    if (sc_out != NULL) {
        size_t cnt = (size_t)span * p->n_rings * 8u;
        host_scan_stats_f32(sif_out + (size_t)b0 * p->n_rings * 8u, cnt, 1u,
                            tot_out, sc_out, ss_out, pk_out);
    }
    return BM_OK;
}

bm_status bm_cpu_fracture_jintegral_f32(
    const float *pts_in, const float *grad_u_in, const float *rings_in,
    float *sif_out, const bm_fracture_jintegral_params *params,
    bm_fracture_info *info)
{
    bm_status st = bm_fracture_jintegral_params_check(params);
    if (st != BM_OK) return st;
    if (pts_in == NULL || grad_u_in == NULL || rings_in == NULL ||
        sif_out == NULL) {
        return BM_ERR_ARG;
    }
    int sh_pts = (params->flags & BM_FRACTURE_JI_FLAG_SHARED_PTS) != 0u;
    size_t pts_n = (sh_pts ? 1u : (size_t)params->n_fronts) * params->n_pts;
    size_t gu_n = (size_t)params->n_fronts * params->n_pts;
    size_t out_n = (size_t)params->n_fronts * params->n_rings;

    const fr_ptr_range outs[] = {{sif_out, out_n * 32u}};
    const fr_ptr_range ins[] = {
        {pts_in, pts_n * 16u},
        {grad_u_in, gu_n * 32u},
        {rings_in, (size_t)params->n_rings * 8u},
    };
    if (check_ptr_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

    // Validate rings strictly (NONFINITE before RANGE across all inputs).
    if (neon_check_finite_arr(rings_in, (size_t)params->n_rings * 2u) != 0u) {
        return BM_ERR_NONFINITE;
    }
    int rings_bad = 0;
    for (uint32_t r = 0u; r < params->n_rings; r++) {
        float ri = rings_in[2u * r], ro = rings_in[2u * r + 1u];
        if (!valid_pos_f32(ri) || !valid_pos_f32(ro) || ro <= ri ||
            !valid_pos_f32(ro - ri)) {
            rings_bad = 1;
        }
    }
    if (rings_bad) {
        for (size_t k = 0u; k < pts_n; k++) {
            if (!isfinite(pts_in[4u * k]) || !isfinite(pts_in[4u * k + 1u]) ||
                !isfinite(pts_in[4u * k + 2u])) {
                return BM_ERR_NONFINITE;
            }
        }
        for (size_t k = 0u; k < gu_n; k++) {
            const float *g = grad_u_in + 8u * k;
            if (!isfinite(g[0]) || !isfinite(g[1]) || !isfinite(g[2]) ||
                !isfinite(g[3]) || !isfinite(g[4]) || !isfinite(g[5])) {
                return BM_ERR_NONFINITE;
            }
        }
        return BM_ERR_RANGE;
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_fracture_cpu_jintegral_range(
        pts_in, grad_u_in, rings_in, sif_out, params, 0u, params->n_fronts,
        info != NULL ? &tot : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_fronts;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)out_n * 8.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Paris / Walker / NASGRO + Wheeler Fatigue Crack Growth
// ---------------------------------------------------------------------------

static inline double fat_geom_y(double a, double y0, double w,
                                bm_fracture_fatigue_geom geom)
{
    if (geom == BM_FRACTURE_GEOM_CONST || w <= 0.0) return y0;
    double xi = a / w;
    if (xi < 0.0) xi = 0.0;
    if (xi > 0.95) xi = 0.95;
    if (geom == BM_FRACTURE_GEOM_CCT) {
        double c = cos(0.5 * M_PI * xi);
        if (c < 1e-6) c = 1e-6;
        return y0 / sqrt(c);
    }
    // SENT Tada polynomial
    double xi2 = xi * xi;
    return y0 * (1.12 - 0.231 * xi + 10.55 * xi2 - 21.72 * xi2 * xi +
                 30.39 * xi2 * xi2);
}

static inline double fat_eval_rate(
    double a, double dsig, double R, double sy, double C, double m, double Kic,
    double dKth, double y0, double w, double p_n, double q_n, double gam_f0,
    double wheeler_g, double a_ol_env, bm_fracture_fatigue_law law,
    bm_fracture_fatigue_geom geom, int use_wheeler, double pz_alpha,
    double *kmax_out, int *ruptured_out)
{
    double y = fat_geom_y(a, y0, w, geom);
    double dK = dsig * y * sqrt(M_PI * a);
    double omr = 1.0 - R;
    double Kmax = dK / omr;
    if (kmax_out != NULL) *kmax_out = Kmax;
    if (Kmax >= Kic) {
        if (ruptured_out != NULL) *ruptured_out = 1;
        return 0.0;
    }
    if (ruptured_out != NULL) *ruptured_out = 0;
    if (dK <= dKth || dsig <= 0.0) return 0.0;

    double da_dn = 0.0;
    if (law == BM_FRACTURE_FATIGUE_PARIS) {
        da_dn = C * pow(dK, m);
    } else if (law == BM_FRACTURE_FATIGUE_WALKER) {
        double keff = dK / pow(omr, 1.0 - gam_f0);
        da_dn = C * pow(keff, m);
    } else {
        // Forman-NASGRO with Elber linear closure f(R) = clamp(f0 + (1-f0)*R*0.6, R, 0.95)
        double f_op = gam_f0 + (1.0 - gam_f0) * 0.6 * R;
        if (f_op < R) f_op = R;
        if (f_op > 0.95) f_op = 0.95;
        double dKeff = ((1.0 - f_op) / omr) * dK;
        double thr = 1.0 - dKth / dK;
        double rup = 1.0 - Kmax / Kic;
        if (thr <= 0.0 || rup <= 0.0) return 0.0;
        da_dn = C * pow(dKeff, m) * pow(thr, p_n) / pow(rup, q_n);
    }

    if (use_wheeler && sy > 0.0 && a_ol_env > a) {
        double r_p = (Kmax * Kmax) / (pz_alpha * M_PI * sy * sy);
        double rem = a_ol_env - a;
        if (r_p < rem) {
            double cp = pow(r_p / rem, wheeler_g);
            if (cp > 1.0) cp = 1.0;
            da_dn *= cp;
        }
    }
    return da_dn;
}

typedef struct fat_eval_ctx {
    const float *comp;
    const float *extra;
    const float *blocks;
    float *rul_out;
    uint32_t b0, b1, n_blocks, substeps, parts;
    bm_fracture_fatigue_law law;
    bm_fracture_fatigue_geom geom;
    int shared_spec, use_wheeler, ps_pz;
    _Atomic uint32_t status;
    _Atomic uint32_t failed_cnt;
} fat_eval_ctx;

static void fat_worker(void *vctx, uint32_t idx)
{
    fat_eval_ctx *c = (fat_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t i1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u, fail_loc = 0u;
    double pz_alpha = c->ps_pz ? 3.0 : 1.0;

    for (uint32_t i = i0; i < i1; i++) {
        const float *cp = c->comp + (size_t)i * 8u;
        float a0_f = cp[0], ac_f = cp[1], C_f = cp[2], m_f = cp[3];
        float Kic_f = cp[4], dKth_f = cp[5], Y0_f = cp[6], W_f = cp[7];
        if (!isfinite(a0_f) || !isfinite(ac_f) || !isfinite(C_f) ||
            !isfinite(m_f) || !isfinite(Kic_f) || !isfinite(dKth_f) ||
            !isfinite(Y0_f) || !isfinite(W_f)) {
            st_loc |= FR_ST_NONFINITE;
            continue;
        }
        int item_bad_range = 0;
        if (!valid_pos_f32(a0_f) || !valid_pos_f32(ac_f) || ac_f <= a0_f ||
            !valid_pos_f32(C_f) || m_f <= 0.0f || m_f > 20.0f ||
            !valid_pos_f32(Kic_f) || dKth_f < 0.0f || !valid_pos_f32(Y0_f) ||
            (c->geom != BM_FRACTURE_GEOM_CONST &&
             (!valid_pos_f32(W_f) || W_f <= ac_f))) {
            st_loc |= FR_ST_RANGE;
            item_bad_range = 1;
        }

        float p_n = 0.5f, q_n = 0.5f, gam_f0 = 0.5f, wh_g = 1.5f;
        if (c->extra != NULL) {
            const float *ep = c->extra + (size_t)i * 4u;
            p_n = ep[0]; q_n = ep[1]; gam_f0 = ep[2]; wh_g = ep[3];
            if (!isfinite(p_n) || !isfinite(q_n) || !isfinite(gam_f0) ||
                !isfinite(wh_g)) {
                st_loc |= FR_ST_NONFINITE;
                continue;
            }
            if (p_n < 0.0f || q_n < 0.0f || gam_f0 < 0.0f || gam_f0 > 1.0f ||
                wh_g < 0.0f) {
                st_loc |= FR_ST_RANGE;
                item_bad_range = 1;
            }
        }

        const float *blks =
            c->shared_spec ? c->blocks
                           : (c->blocks + (size_t)i * c->n_blocks * 4u);
        if (item_bad_range) {
            if (!c->shared_spec || i == i0) {
                for (uint32_t b = 0u; b < c->n_blocks; b++) {
                    if (!isfinite(blks[4u * b]) || !isfinite(blks[4u * b + 1u]) ||
                        !isfinite(blks[4u * b + 2u]) || !isfinite(blks[4u * b + 3u])) {
                        st_loc |= FR_ST_NONFINITE;
                        break;
                    }
                }
            }
            continue;
        }
        double a = (double)a0_f;
        double ac = (double)ac_f;
        double N_tot = 0.0;
        double a_ol_env = 0.0;
        double kmax_last = 0.0;
        int failed = 0;
        int any_growth = 0;

        for (uint32_t b = 0u; b < c->n_blocks; b++) {
            float ds_f = blks[4u * b], R_f = blks[4u * b + 1u];
            float dN_f = blks[4u * b + 2u], sy_f = blks[4u * b + 3u];
            if (!isfinite(ds_f) || !isfinite(R_f) || !isfinite(dN_f) ||
                !isfinite(sy_f)) {
                st_loc |= FR_ST_NONFINITE;
                break;
            }
            if (ds_f < 0.0f || R_f < 0.0f || R_f >= 0.99f || dN_f < 0.0f ||
                (c->use_wheeler && !valid_pos_f32(sy_f))) {
                st_loc |= FR_ST_RANGE;
                for (uint32_t b2 = b + 1u; b2 < c->n_blocks; b2++) {
                    if (!isfinite(blks[4u * b2]) || !isfinite(blks[4u * b2 + 1u]) ||
                        !isfinite(blks[4u * b2 + 2u]) || !isfinite(blks[4u * b2 + 3u])) {
                        st_loc |= FR_ST_NONFINITE;
                        break;
                    }
                }
                break;
            }
            if (failed || dN_f == 0.0f) continue;

            double dsig = (double)ds_f, R = (double)R_f, dN_rem = (double)dN_f;
            double sy = (double)sy_f;

            // Update Wheeler overload envelope at start of block if plastic zone exceeds it.
            int rup0 = 0;
            double km0 = 0.0;
            double r0 = fat_eval_rate(
                a, dsig, R, sy, C_f, m_f, Kic_f, dKth_f, Y0_f, W_f, p_n, q_n,
                gam_f0, wh_g, a_ol_env, c->law, c->geom, c->use_wheeler,
                pz_alpha, &km0, &rup0);
            if (!isfinite(r0) || !isfinite(km0)) {
                st_loc |= FR_ST_NONFINITE;
                break;
            }
            kmax_last = km0;
            if (rup0 || a >= ac) {
                failed = 1;
                continue;
            }
            if (c->use_wheeler && sy > 0.0) {
                double rp0 = (km0 * km0) / (pz_alpha * M_PI * sy * sy);
                if (a + rp0 > a_ol_env) a_ol_env = a + rp0;
            }
            if (r0 <= 0.0) continue;

            // Adaptive RK4 substepping across block dN_rem.
            double h_base = dN_rem / (double)c->substeps;
            uint32_t guard = 0u;
            while (dN_rem > 1e-12 && !failed && guard < 2048u) {
                guard++;
                double h = h_base < dN_rem ? h_base : dN_rem;
                int rup = 0;
                double km = 0.0;
                double k1 = fat_eval_rate(
                    a, dsig, R, sy, C_f, m_f, Kic_f, dKth_f, Y0_f, W_f, p_n,
                    q_n, gam_f0, wh_g, a_ol_env, c->law, c->geom,
                    c->use_wheeler, pz_alpha, &km, &rup);
                if (!isfinite(k1) || !isfinite(km)) {
                    st_loc |= FR_ST_NONFINITE;
                    failed = 1;
                    break;
                }
                kmax_last = km;
                if (rup || a >= ac) { failed = 1; break; }
                if (k1 <= 0.0) { dN_rem = 0.0; break; }

                // Limit relative crack increment per RK4 step to <= 4% of a
                // (or <= 40% of remaining margin to a_crit) for < 1e-6 accuracy.
                double max_da = 0.04 * a;
                double rem_ac = ac - a;
                if (0.4 * rem_ac < max_da && rem_ac > 1e-12 * ac) {
                    max_da = 0.4 * rem_ac;
                }
                if (k1 * h > max_da) h = max_da / k1;
                if (h > dN_rem) h = dN_rem;

                int r2 = 0, r3 = 0, r4 = 0;
                double a2 = a + 0.5 * h * k1;
                double k2 = (a2 < ac)
                                ? fat_eval_rate(
                                      a2, dsig, R, sy, C_f, m_f, Kic_f, dKth_f,
                                      Y0_f, W_f, p_n, q_n, gam_f0, wh_g,
                                      a_ol_env, c->law, c->geom, c->use_wheeler,
                                      pz_alpha, NULL, &r2)
                                : 0.0;
                double a3 = a + 0.5 * h * k2;
                double k3 = (!r2 && a2 < ac && a3 < ac)
                                ? fat_eval_rate(
                                      a3, dsig, R, sy, C_f, m_f, Kic_f, dKth_f,
                                      Y0_f, W_f, p_n, q_n, gam_f0, wh_g,
                                      a_ol_env, c->law, c->geom, c->use_wheeler,
                                      pz_alpha, NULL, &r3)
                                : 0.0;
                double a4 = a + h * k3;
                double k4 = (!r2 && !r3 && a2 < ac && a3 < ac && a4 < ac)
                                ? fat_eval_rate(
                                      a4, dsig, R, sy, C_f, m_f, Kic_f, dKth_f,
                                      Y0_f, W_f, p_n, q_n, gam_f0, wh_g,
                                      a_ol_env, c->law, c->geom, c->use_wheeler,
                                      pz_alpha, NULL, &r4)
                                : 0.0;

                double da = (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                double a_next = a + da;
                if (!isfinite(k2) || !isfinite(k3) || !isfinite(k4) ||
                    !isfinite(da) || !isfinite(a_next)) {
                    st_loc |= FR_ST_NONFINITE;
                    failed = 1;
                    break;
                }
                int rup_end = 0;
                double km_end = 0.0;
                if (!r2 && !r3 && !r4 && a_next < ac) {
                    (void)fat_eval_rate(
                        a_next, dsig, R, sy, C_f, m_f, Kic_f, dKth_f, Y0_f,
                        W_f, p_n, q_n, gam_f0, wh_g, a_ol_env, c->law, c->geom,
                        c->use_wheeler, pz_alpha, &km_end, &rup_end);
                }

                if (r2 || r3 || r4 || rup_end || a_next >= ac) {
                    // Locate exact failure cycle inside [0, h] via bisection on RK4 step.
                    double lo = 0.0, hi = h;
                    for (int bi = 0; bi < 24; bi++) {
                        double mid = 0.5 * (lo + hi);
                        int br2 = 0, br3 = 0, br4 = 0, bre = 0;
                        double ba2 = a + 0.5 * mid * k1;
                        double bk2 = (ba2 < ac)
                                         ? fat_eval_rate(
                                               ba2, dsig, R, sy, C_f, m_f,
                                               Kic_f, dKth_f, Y0_f, W_f, p_n,
                                               q_n, gam_f0, wh_g, a_ol_env,
                                               c->law, c->geom, c->use_wheeler,
                                               pz_alpha, NULL, &br2)
                                         : 0.0;
                        double ba3 = a + 0.5 * mid * bk2;
                        double bk3 = (!br2 && ba2 < ac && ba3 < ac)
                                         ? fat_eval_rate(
                                               ba3, dsig, R, sy, C_f, m_f,
                                               Kic_f, dKth_f, Y0_f, W_f, p_n,
                                               q_n, gam_f0, wh_g, a_ol_env,
                                               c->law, c->geom, c->use_wheeler,
                                               pz_alpha, NULL, &br3)
                                         : 0.0;
                        double ba4 = a + mid * bk3;
                        double bk4 = (!br2 && !br3 && ba2 < ac && ba3 < ac &&
                                      ba4 < ac)
                                         ? fat_eval_rate(
                                               ba4, dsig, R, sy, C_f, m_f,
                                               Kic_f, dKth_f, Y0_f, W_f, p_n,
                                               q_n, gam_f0, wh_g, a_ol_env,
                                               c->law, c->geom, c->use_wheeler,
                                               pz_alpha, NULL, &br4)
                                         : 0.0;
                        double bnext =
                            a + (mid / 6.0) * (k1 + 2.0 * bk2 + 2.0 * bk3 + bk4);
                        if (!br2 && !br3 && !br4 && bnext < ac) {
                            (void)fat_eval_rate(
                                bnext, dsig, R, sy, C_f, m_f, Kic_f, dKth_f,
                                Y0_f, W_f, p_n, q_n, gam_f0, wh_g, a_ol_env,
                                c->law, c->geom, c->use_wheeler, pz_alpha,
                                &km_end, &bre);
                        }
                        if (br2 || br3 || br4 || bre || bnext >= ac) hi = mid;
                        else lo = mid;
                    }
                    N_tot += 0.5 * (lo + hi);
                    // Compute crack size at rupture (clamped to ac).
                    double a_rup = a + (0.5 * (lo + hi)) * k1;
                    a = a_rup < ac ? a_rup : ac;
                    double y_f = fat_geom_y(a, Y0_f, W_f, c->geom);
                    kmax_last = (dsig * y_f * sqrt(M_PI * a)) / (1.0 - R);
                    if (kmax_last > Kic_f) kmax_last = (double)Kic_f;
                    any_growth = 1;
                    failed = 1;
                    break;
                }

                a = a_next;
                N_tot += h;
                dN_rem -= h;
                any_growth = 1;
                kmax_last = km_end;
                if (c->use_wheeler && sy > 0.0) {
                    double rp = (km_end * km_end) / (pz_alpha * M_PI * sy * sy);
                    if (a + rp > a_ol_env) a_ol_env = a + rp;
                }
            }
        }

        if (failed) fail_loc++;
        float af = (float)a, nf = (float)N_tot, kf = (float)kmax_last;
        float sf = failed ? 1.0f : (any_growth ? 0.0f : 2.0f);
        if (!isfinite(af) || !isfinite(nf) || !isfinite(kf)) {
            st_loc |= FR_ST_NONFINITE;
        }
        c->rul_out[4u * i] = af;
        c->rul_out[4u * i + 1u] = nf;
        c->rul_out[4u * i + 2u] = sf;
        c->rul_out[4u * i + 3u] = kf;
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
    if (fail_loc != 0u) {
        atomic_fetch_add_explicit(&c->failed_cnt, fail_loc,
                                  memory_order_relaxed);
    }
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_fatigue_range(
    const float *comp_in, const float *extra_in, const float *blocks_in,
    float *rul_out, const bm_fracture_fatigue_params *p, uint32_t b0,
    uint32_t b1, uint32_t *failed_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 32u);
    uint32_t subs = p->substeps == 0u ? 4u : p->substeps;
    fat_eval_ctx ctx = {
        comp_in,
        extra_in,
        blocks_in,
        rul_out,
        b0,
        b1,
        p->n_blocks,
        subs,
        parts,
        p->law,
        p->geom,
        (p->flags & BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM) != 0u,
        (p->flags & BM_FRACTURE_FAT_FLAG_WHEELER) != 0u,
        (p->flags & BM_FRACTURE_FAT_FLAG_PLANE_STRAIN_PZ) != 0u,
        0u,
        0u};
    if (parts > 1u) bm_sme_pool_run(fat_worker, &ctx, parts);
    else fat_worker(&ctx, 0u);
    bm_status st = flags_to_status(atomic_load(&ctx.status));
    if (st != BM_OK) return st;
    if (failed_out != NULL) *failed_out = atomic_load(&ctx.failed_cnt);
    if (sc_out != NULL) {
        host_scan_stats_f32(rul_out + (size_t)b0 * 4u, (size_t)span * 4u, 1u,
                            tot_out, sc_out, ss_out, pk_out);
    }
    return BM_OK;
}

bm_status bm_cpu_fracture_fatigue_f32(
    const float *comp_in, const float *extra_in, const float *blocks_in,
    float *rul_out, const bm_fracture_fatigue_params *params,
    bm_fracture_info *info)
{
    bm_status st = bm_fracture_fatigue_params_check(params);
    if (st != BM_OK) return st;
    if (comp_in == NULL || blocks_in == NULL || rul_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->n_comps;
    int sh = (params->flags & BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM) != 0u;
    size_t blk_n = (sh ? 1u : (size_t)B) * params->n_blocks;

    const fr_ptr_range outs[] = {{rul_out, (size_t)B * 16u}};
    const fr_ptr_range ins[] = {
        {comp_in, (size_t)B * 32u},
        {extra_in, extra_in != NULL ? (size_t)B * 16u : 0u},
        {blocks_in, blk_n * 16u},
    };
    if (check_ptr_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

    // Pre-scan all inputs for strict NONFINITE > RANGE priority across all B items.
    if (neon_check_finite_arr(comp_in, (size_t)B * 8u) != 0u ||
        (extra_in != NULL &&
         neon_check_finite_arr(extra_in, (size_t)B * 4u) != 0u) ||
        neon_check_finite_arr(blocks_in, blk_n * 4u) != 0u) {
        return BM_ERR_NONFINITE;
    }

    uint32_t failed = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_fracture_cpu_fatigue_range(
        comp_in, extra_in, blocks_in, rul_out, params, 0u, B, &failed,
        info != NULL ? &tot : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = failed;
        info->total_value = tot;
        info->aux_value = (double)failed / (double)B;
        info->output_rms = sc * sqrt(ss / ((double)B * 4.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched Cohesive-Zone Interface Traction-Separation (CZM)
// ---------------------------------------------------------------------------

typedef struct czm_d3 {
    double v, d0, d1, d2;
} czm_d3;

static inline czm_d3 d3_const(double c) { return (czm_d3){c, 0.0, 0.0, 0.0}; }
static inline czm_d3 d3_add(czm_d3 a, czm_d3 b)
{
    return (czm_d3){a.v + b.v, a.d0 + b.d0, a.d1 + b.d1, a.d2 + b.d2};
}
static inline czm_d3 d3_sub(czm_d3 a, czm_d3 b)
{
    return (czm_d3){a.v - b.v, a.d0 - b.d0, a.d1 - b.d1, a.d2 - b.d2};
}
static inline czm_d3 d3_mul(czm_d3 a, czm_d3 b)
{
    return (czm_d3){a.v * b.v, a.v * b.d0 + a.d0 * b.v,
                    a.v * b.d1 + a.d1 * b.v, a.v * b.d2 + a.d2 * b.v};
}
static inline czm_d3 d3_div(czm_d3 a, czm_d3 b)
{
    double inv = 1.0 / b.v;
    double q = a.v * inv;
    return (czm_d3){q, (a.d0 - q * b.d0) * inv, (a.d1 - q * b.d1) * inv,
                    (a.d2 - q * b.d2) * inv};
}
static inline czm_d3 d3_sqrt(czm_d3 a)
{
    double s = sqrt(a.v);
    double inv2s = s > 0.0 ? (0.5 / s) : 0.0;
    return (czm_d3){s, a.d0 * inv2s, a.d1 * inv2s, a.d2 * inv2s};
}
static inline czm_d3 d3_powc(czm_d3 a, double p)
{
    if (a.v <= 0.0) return d3_const(0.0);
    double vp = pow(a.v, p);
    double dp = p * vp / a.v;
    return (czm_d3){vp, dp * a.d0, dp * a.d1, dp * a.d2};
}

typedef struct czm_eval_ctx {
    const float *delta;
    const float *mat;
    float *hist;
    float *traction;
    float *tangent;
    uint32_t b0, b1, parts;
    bm_fracture_czm_model model;
    int shared_mat;
    _Atomic uint32_t status;
} czm_eval_ctx;

static int czm_validate_mat(const float *m, bm_fracture_czm_model model)
{
    float smax = m[0], tmax = m[1], g1 = m[2], g2 = m[3];
    float kn = m[4], kt = m[5], eta = m[6], kpen = m[7];
    if (!isfinite(smax) || !isfinite(tmax) || !isfinite(g1) || !isfinite(g2) ||
        !isfinite(kn) || !isfinite(kt) || !isfinite(eta) || !isfinite(kpen)) {
        return FR_ST_NONFINITE;
    }
    if (!valid_pos_f32(smax) || !valid_pos_f32(tmax) || !valid_pos_f32(g1) ||
        !valid_pos_f32(g2) || !valid_pos_f32(kn) || !valid_pos_f32(kt) ||
        eta < 0.0f || eta > 20.0f || !valid_pos_f32(kpen)) {
        return FR_ST_RANGE;
    }
    if (model == BM_FRACTURE_CZM_BILINEAR) {
        double dn0 = (double)smax / (double)kn;
        double dnf = (2.0 * (double)g1) / (double)smax;
        double ds0 = (double)tmax / (double)kt;
        double dsf = (2.0 * (double)g2) / (double)tmax;
        if (!valid_pos_f32((float)dn0) || !valid_pos_f32((float)dnf) ||
            !valid_pos_f32((float)ds0) || !valid_pos_f32((float)dsf) ||
            dnf <= dn0 * (1.0 + 1e-5) || dsf <= ds0 * (1.0 + 1e-5)) {
            return FR_ST_RANGE;
        }
    } else {
        double dnc = (double)g1 / (2.71828182845904523536 * (double)smax);
        double dtc =
            (sqrt(2.0) * (double)g2) / (1.64872127070012814685 * (double)tmax);
        if (!valid_pos_f32((float)dnc) || !valid_pos_f32((float)dtc) ||
            !valid_pos_f32((float)((double)g1 / (dnc * dnc))) ||
            !valid_pos_f32((float)((2.0 * (double)g2) / (dtc * dtc)))) {
            return FR_ST_RANGE;
        }
    }
    return 0;
}

static inline float32x4_t fr_neon_exp_neg_f32(float32x4_t x)
{
    float32x4_t t = vnegq_f32(x);
    uint32x4_t under = vcltq_f32(t, vdupq_n_f32(-87.33654f));
    float32x4_t tc = vmaxq_f32(t, vdupq_n_f32(-87.33654f));
    float32x4_t kf = vrndnq_f32(vmulq_f32(tc, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t r = vfmsq_f32(tc, kf, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, kf, vdupq_n_f32(1.428606765330187045e-6f));
    float32x4_t p = vfmaq_f32(vdupq_n_f32(0.00833333377f), r, vdupq_n_f32(0.00138888892f));
    p = vfmaq_f32(vdupq_n_f32(0.0416666679f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.166666672f), r, p);
    p = vfmaq_f32(vdupq_n_f32(0.5f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    p = vfmaq_f32(vdupq_n_f32(1.0f), r, p);
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t sc =
        vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23));
    return vbslq_f32(under, vdupq_n_f32(0.0f), vmulq_f32(p, sc));
}

static inline uint32x4_t fr_neon_isfinite_f32(float32x4_t x)
{
    return vceqq_f32(vsubq_f32(x, x), vdupq_n_f32(0.0f));
}

static void czm_worker(void *vctx, uint32_t idx)
{
    czm_eval_ctx *c = (czm_eval_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t i0 = c->b0 + (uint32_t)(((uint64_t)idx * span) / c->parts);
    uint32_t i1 = c->b0 + (uint32_t)(((uint64_t)(idx + 1u) * span) / c->parts);
    uint32_t st_loc = 0u;
    int is_bilin = (c->model == BM_FRACTURE_CZM_BILINEAR);

    // 4-wide pure normal-mode ARM64 NEON fast path for shared-material Xu-Needleman
    if (!is_bilin && c->shared_mat && i1 >= i0 + 4u) {
        const float *m = c->mat;
        float smf = m[0], tmf = m[1], g1f = m[2], g2f = m[3], kpf = m[7];
        float dnc = g1f / (2.71828182845904523536f * smf);
        float dtc =
            (1.4142135623730950488f * g2f) / (1.64872127070012814685f * tmf);
        float q = g2f / g1f;
        float cn = g1f / (dnc * dnc);
        float ct = (2.0f * g2f) / (dtc * dtc);
        float idnc = 1.0f / dnc, idtc2 = 1.0f / (dtc * dtc);

        float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f);
        float32x4_t vhalf = vdupq_n_f32(0.5f), vtwo = vdupq_n_f32(2.0f);
        float32x4_t vkpf = vdupq_n_f32(kpf), vg1 = vdupq_n_f32(g1f);
        float32x4_t vq = vdupq_n_f32(q), vomq = vdupq_n_f32(1.0f - q);
        float32x4_t vcn = vdupq_n_f32(cn), vct = vdupq_n_f32(ct);
        float32x4_t vidnc = vdupq_n_f32(idnc), vidtc2 = vdupq_n_f32(idtc2);

        uint32_t i = i0;
        for (; i + 4u <= i1; i += 4u) {
            float32x4x4_t dl = vld4q_f32(c->delta + (size_t)i * 4u);
            float32x4x2_t hi = vld2q_f32(c->hist + (size_t)i * 2u);
            float32x4_t dn = dl.val[0], dt1 = dl.val[1], dt2 = dl.val[2];
            float32x4_t ho = hi.val[0], dold = hi.val[1];

            uint32x4_t ok = vandq_u32(
                vandq_u32(fr_neon_isfinite_f32(dn), fr_neon_isfinite_f32(dt1)),
                vandq_u32(fr_neon_isfinite_f32(dt2),
                          vandq_u32(fr_neon_isfinite_f32(ho),
                                    fr_neon_isfinite_f32(dold))));
            ok = vandq_u32(ok, vandq_u32(vcgeq_f32(ho, vzero),
                                         vandq_u32(vcgeq_f32(dold, vzero),
                                                   vcleq_f32(dold, vone))));
            if (vminvq_u32(ok) == 0u) break;

            uint32x4_t pos_dn = vcgtq_f32(dn, vzero);
            uint32x4_t neg_dn = vcltq_f32(dn, vzero);
            float32x4_t dnp = vbslq_f32(pos_dn, dn, vzero);
            float32x4_t u = vmulq_f32(dnp, vidnc);
            float32x4_t v = vmulq_f32(vfmaq_f32(vmulq_f32(dt1, dt1), dt2, dt2),
                                      vidtc2);
            float32x4_t xi = vaddq_f32(u, v);
            if (vminvq_u32(vandq_u32(fr_neon_isfinite_f32(xi),
                                     vcgeq_f32(xi, ho))) == 0u) {
                break;
            }

            float32x4_t eu = fr_neon_exp_neg_f32(u);
            float32x4_t ev = fr_neon_exp_neg_f32(v);
            float32x4_t em = vmulq_f32(eu, ev);
            float32x4_t gv = vfmaq_f32(vomq, vq, ev);
            float32x4_t dc = vfmsq_f32(vone, vaddq_f32(vone, xi), em);
            if (vminvq_u32(fr_neon_isfinite_f32(dc)) == 0u) break;
            dc = vminq_f32(vmaxq_f32(dc, vzero), vone);
            float32x4_t dnew = vmaxq_f32(dc, dold);

            float32x4_t tn = vbslq_f32(neg_dn, vmulq_f32(vkpf, dn),
                                       vmulq_f32(vmulq_f32(vcn, dnp),
                                                 vmulq_f32(eu, gv)));
            float32x4_t opu = vaddq_f32(vone, u);
            float32x4_t ft = vmulq_f32(vmulq_f32(vct, opu), em);
            float32x4_t t1 = vmulq_f32(ft, dt1);
            float32x4_t t2 = vmulq_f32(ft, dt2);
            float32x4_t phi =
                vmulq_f32(vg1, vfmsq_f32(vone, vmulq_f32(opu, eu), gv));
            float32x4_t tndn = vbslq_f32(pos_dn, vmulq_f32(tn, dnp), vzero);
            float32x4_t wel = vmulq_f32(
                vhalf, vfmaq_f32(vfmaq_f32(tndn, t1, dt1), t2, dt2));
            uint32x4_t out_ok = vandq_u32(
                vandq_u32(fr_neon_isfinite_f32(tn), fr_neon_isfinite_f32(t1)),
                vandq_u32(fr_neon_isfinite_f32(t2),
                          vandq_u32(fr_neon_isfinite_f32(phi),
                                    fr_neon_isfinite_f32(wel))));
            if (vminvq_u32(out_ok) == 0u) break;
            float32x4_t wd = vmaxq_f32(vsubq_f32(phi, wel), vzero);

            if (c->tangent != NULL) {
                float32x4_t k0 = vbslq_f32(
                    neg_dn, vkpf,
                    vmulq_f32(vmulq_f32(vcn, vsubq_f32(vone, u)),
                              vmulq_f32(eu, gv)));
                float32x4_t cnt_v = vbslq_f32(
                    pos_dn,
                    vnegq_f32(vmulq_f32(vmulq_f32(vct, vmulq_f32(u, vidnc)), em)),
                    vzero);
                float32x4_t k1 = vmulq_f32(cnt_v, dt1);
                float32x4_t k2 = vmulq_f32(cnt_v, dt2);
                float32x4_t two_idtc2 = vmulq_f32(vtwo, vidtc2);
                float32x4_t k4 = vmulq_f32(
                    ft, vfmsq_f32(vone, vmulq_f32(dt1, dt1), two_idtc2));
                float32x4_t k5 = vmulq_f32(
                    ft, vnegq_f32(vmulq_f32(vmulq_f32(dt1, dt2), two_idtc2)));
                float32x4_t k8 = vmulq_f32(
                    ft, vfmsq_f32(vone, vmulq_f32(dt2, dt2), two_idtc2));
                uint32x4_t kok = vandq_u32(
                    vandq_u32(fr_neon_isfinite_f32(k0), fr_neon_isfinite_f32(k1)),
                    vandq_u32(fr_neon_isfinite_f32(k2),
                              vandq_u32(fr_neon_isfinite_f32(k4),
                                        vandq_u32(fr_neon_isfinite_f32(k5),
                                                  fr_neon_isfinite_f32(k8)))));
                if (vminvq_u32(kok) == 0u) break;
                float a0[4], a1[4], a2[4], a4[4], a5[4], a8[4];
                vst1q_f32(a0, k0); vst1q_f32(a1, k1); vst1q_f32(a2, k2);
                vst1q_f32(a4, k4); vst1q_f32(a5, k5); vst1q_f32(a8, k8);
                for (uint32_t j = 0u; j < 4u; j++) {
                    float *ko = c->tangent + (size_t)(i + j) * 9u;
                    ko[0] = a0[j]; ko[1] = a1[j]; ko[2] = a2[j];
                    ko[3] = a1[j]; ko[4] = a4[j]; ko[5] = a5[j];
                    ko[6] = a2[j]; ko[7] = a5[j]; ko[8] = a8[j];
                }
            }

            float32x4x2_t ho_out = {{xi, dnew}};
            vst2q_f32(c->hist + (size_t)i * 2u, ho_out);
            float32x4x4_t tr_out = {{tn, t1, t2, wd}};
            vst4q_f32(c->traction + (size_t)i * 4u, tr_out);
        }
        i0 = i;
    }

    for (uint32_t i = i0; i < i1; i++) {
        float dn = c->delta[4u * i];
        float dt1 = c->delta[4u * i + 1u];
        float dt2 = c->delta[4u * i + 2u];
        float h_old = c->hist[2u * i];
        float d_old = c->hist[2u * i + 1u];
        if (!isfinite(dn) || !isfinite(dt1) || !isfinite(dt2) ||
            !isfinite(h_old) || !isfinite(d_old)) {
            st_loc |= FR_ST_NONFINITE;
            continue;
        }
        if (h_old < 0.0f || d_old < 0.0f || d_old > 1.0f) {
            st_loc |= FR_ST_RANGE;
            continue;
        }

        const float *m = c->shared_mat ? c->mat : (c->mat + (size_t)i * 8u);
        if (!c->shared_mat) {
            int ms = czm_validate_mat(m, c->model);
            if (ms != 0) { st_loc |= (uint32_t)ms; continue; }
        }
        double smax = m[0], tmax = m[1], g1 = m[2], g2 = m[3];
        double kn = m[4], kt = m[5], eta = m[6], kpen = m[7];

        double Tn = 0.0, Tt1 = 0.0, Tt2 = 0.0, Wd = 0.0;
        double h_new = (double)h_old, D_new = (double)d_old;
        double K[9] = {0.0};

        if (is_bilin) {
            double dn_p = dn > 0.0f ? (double)dn : 0.0;
            double ds = hypot((double)dt1, (double)dt2);
            double dm = hypot(dn_p, ds);

            if (dm <= 1e-30) {
                Tn = dn < 0.0f ? (kpen * (double)dn) : 0.0;
                Tt1 = 0.0;
                Tt2 = 0.0;
                K[0] = dn < 0.0f ? kpen : (1.0 - D_new) * kn;
                K[4] = (1.0 - D_new) * kt;
                K[8] = (1.0 - D_new) * kt;
                // Keep previous dissipated energy proxy consistent with history.
                double dn0 = smax / kn;
                Wd = 0.5 * D_new * kn * dn0 * h_new;
            } else {
                double sn = dn_p / dm, ss = ds / dm;
                double dn0 = smax / kn, ds0 = tmax / kt;
                double d0 = 1.0 / hypot(sn / dn0, ss / ds0);
                double keff = kn * sn * sn + kt * ss * ss;
                double beta_g = (kt * ss * ss) / keff;
                double gc = g1 + (g2 - g1) * pow(beta_g, eta);
                double df = (2.0 * gc) / (keff * d0);
                if (df <= d0 * (1.0 + 1e-6)) df = d0 * (1.0 + 1e-6);

                double dmax = dm > h_new ? dm : h_new;
                double D_cand = 0.0;
                if (dmax >= df) D_cand = 1.0;
                else if (dmax > d0) D_cand = (df * (dmax - d0)) / (dmax * (df - d0));
                if (D_cand < 0.0) D_cand = 0.0;
                if (D_cand > 1.0) D_cand = 1.0;

                int active_soft = (dm > h_new && D_cand > D_new &&
                                   D_cand > 0.0 && D_cand < 1.0);
                h_new = dmax;
                if (D_cand > D_new) D_new = D_cand;

                double omD = 1.0 - D_new;
                Tn = dn < 0.0f ? (kpen * (double)dn) : (omD * kn * (double)dn);
                Tt1 = omD * kt * (double)dt1;
                Tt2 = omD * kt * (double)dt2;
                Wd = 0.5 * D_new * keff * d0 * h_new;

                if (c->tangent != NULL) {
                    K[0] = dn < 0.0f ? kpen : (omD * kn);
                    K[4] = omD * kt;
                    K[8] = omD * kt;
                    if (active_soft) {
                        // Exact analytical tangent via forward-mode dual numbers.
                        czm_d3 v_dn = dn > 0.0f ? (czm_d3){dn_p, 1.0, 0.0, 0.0}
                                                : d3_const(0.0);
                        czm_d3 v_t1 = {(double)dt1, 0.0, 1.0, 0.0};
                        czm_d3 v_t2 = {(double)dt2, 0.0, 0.0, 1.0};
                        czm_d3 v_ds2 = d3_add(d3_mul(v_t1, v_t1),
                                              d3_mul(v_t2, v_t2));
                        czm_d3 v_dm2 = d3_add(d3_mul(v_dn, v_dn), v_ds2);
                        czm_d3 v_dm = d3_sqrt(v_dm2);
                        czm_d3 v_sn2 = d3_div(d3_mul(v_dn, v_dn), v_dm2);
                        czm_d3 v_ss2 = d3_div(v_ds2, v_dm2);
                        czm_d3 v_inv_d02 = d3_add(
                            d3_mul(v_sn2, d3_const(1.0 / (dn0 * dn0))),
                            d3_mul(v_ss2, d3_const(1.0 / (ds0 * ds0))));
                        czm_d3 v_d0 = d3_div(d3_const(1.0), d3_sqrt(v_inv_d02));
                        czm_d3 v_keff = d3_add(d3_mul(v_sn2, d3_const(kn)),
                                               d3_mul(v_ss2, d3_const(kt)));
                        czm_d3 v_bg = d3_div(d3_mul(v_ss2, d3_const(kt)), v_keff);
                        czm_d3 v_gc = d3_add(
                            d3_const(g1),
                            d3_mul(d3_const(g2 - g1), d3_powc(v_bg, eta)));
                        czm_d3 v_df = d3_div(d3_mul(d3_const(2.0), v_gc),
                                             d3_mul(v_keff, v_d0));
                        czm_d3 v_D = d3_div(
                            d3_mul(v_df, d3_sub(v_dm, v_d0)),
                            d3_mul(v_dm, d3_sub(v_df, v_d0)));

                        double t0[3] = {dn > 0.0f ? (kn * dn_p) : 0.0,
                                        kt * (double)dt1, kt * (double)dt2};
                        double dD[3] = {v_D.d0, v_D.d1, v_D.d2};
                        for (int r = 0; r < 3; r++) {
                            for (int col = 0; col < 3; col++) {
                                K[3 * r + col] -= t0[r] * dD[col];
                            }
                        }
                    }
                }
            }
        } else {
            // Xu-Needleman exponential cohesive potential (fast FP32 path).
            float smf = m[0], tmf = m[1], g1f = m[2], g2f = m[3], kpf = m[7];
            float dnc = g1f / (2.71828182845904523536f * smf);
            float dtc = (1.4142135623730950488f * g2f) / (1.64872127070012814685f * tmf);
            float q = g2f / g1f;
            float cn = g1f / (dnc * dnc);
            float ct = (2.0f * g2f) / (dtc * dtc);
            float idnc = 1.0f / dnc, idtc2 = 1.0f / (dtc * dtc);
            float dnp = dn > 0.0f ? dn : 0.0f;
            float u = dnp * idnc;
            float v = (dt1 * dt1 + dt2 * dt2) * idtc2;
            float xi = u + v;
            float ho = h_old, dold = d_old;

            if (xi >= ho) {
                float hn = xi;
                float eu = expf(-u), ev = expf(-v), em = eu * ev;
                float gv = (1.0f - q) + q * ev;
                float dc = 1.0f - (1.0f + hn) * em;
                if (!isfinite(dc)) { st_loc |= FR_ST_NONFINITE; continue; }
                if (dc < 0.0f) dc = 0.0f;
                if (dc > 1.0f) dc = 1.0f;
                float dnew = dc > dold ? dc : dold;
                float tn_f = dn < 0.0f ? (kpf * dn) : (cn * dnp * eu * gv);
                float ft = ct * (1.0f + u) * em;
                float t1_f = ft * dt1, t2_f = ft * dt2;
                float phi = g1f * (1.0f - (1.0f + u) * eu * gv);
                float wel = 0.5f * ((dn > 0.0f ? tn_f * dnp : 0.0f) + t1_f * dt1 + t2_f * dt2);
                if (!isfinite(phi) || !isfinite(wel)) {
                    st_loc |= FR_ST_NONFINITE;
                    continue;
                }
                float wd_f = phi > wel ? (phi - wel) : 0.0f;
                if (!isfinite(tn_f) || !isfinite(t1_f) || !isfinite(t2_f) ||
                    !isfinite(wd_f) || !isfinite(hn) || !isfinite(dnew)) {
                    st_loc |= FR_ST_NONFINITE;
                    continue;
                }
                c->hist[2u * i] = hn; c->hist[2u * i + 1u] = dnew;
                c->traction[4u * i] = tn_f; c->traction[4u * i + 1u] = t1_f;
                c->traction[4u * i + 2u] = t2_f; c->traction[4u * i + 3u] = wd_f;
                if (c->tangent != NULL) {
                    float *ko = c->tangent + (size_t)i * 9u;
                    float k0 = dn < 0.0f ? kpf : (cn * (1.0f - u) * eu * gv);
                    float cnt_v = dn > 0.0f ? -(ct * (u * idnc)) * em : 0.0f;
                    float k1 = cnt_v * dt1, k2 = cnt_v * dt2;
                    float k4 = ft * (1.0f - 2.0f * dt1 * dt1 * idtc2);
                    float k5 = ft * (-2.0f * dt1 * dt2 * idtc2);
                    float k8 = ft * (1.0f - 2.0f * dt2 * dt2 * idtc2);
                    if (!isfinite(k0) || !isfinite(k1) || !isfinite(k2) ||
                        !isfinite(k4) || !isfinite(k5) || !isfinite(k8)) {
                        st_loc |= FR_ST_NONFINITE;
                    }
                    ko[0] = k0; ko[1] = k1; ko[2] = k2;
                    ko[3] = k1; ko[4] = k4; ko[5] = k5;
                    ko[6] = k2; ko[7] = k5; ko[8] = k8;
                }
                continue;
            } else {
                float es = expf(-ho);
                float dc = 1.0f - (1.0f + ho) * es;
                if (!isfinite(dc)) { st_loc |= FR_ST_NONFINITE; continue; }
                if (dc < 0.0f) dc = 0.0f;
                if (dc > 1.0f) dc = 1.0f;
                float dnew = dc > dold ? dc : dold;
                float tn_f = dn < 0.0f ? (kpf * dn) : (cn * dnp * es);
                float t1_f = ct * dt1 * es, t2_f = ct * dt2 * es;
                float wd_f = g1f * dnew;
                if (!isfinite(tn_f) || !isfinite(t1_f) || !isfinite(t2_f) ||
                    !isfinite(wd_f) || !isfinite(dnew)) {
                    st_loc |= FR_ST_NONFINITE;
                    continue;
                }
                c->hist[2u * i] = ho; c->hist[2u * i + 1u] = dnew;
                c->traction[4u * i] = tn_f; c->traction[4u * i + 1u] = t1_f;
                c->traction[4u * i + 2u] = t2_f; c->traction[4u * i + 3u] = wd_f;
                if (c->tangent != NULL) {
                    float *ko = c->tangent + (size_t)i * 9u;
                    float k0 = dn < 0.0f ? kpf : (cn * es);
                    float kt_s = ct * es;
                    if (!isfinite(k0) || !isfinite(kt_s)) st_loc |= FR_ST_NONFINITE;
                    ko[0] = k0; ko[1] = 0.0f; ko[2] = 0.0f;
                    ko[3] = 0.0f; ko[4] = kt_s; ko[5] = 0.0f;
                    ko[6] = 0.0f; ko[7] = 0.0f; ko[8] = kt_s;
                }
                continue;
            }
        }

        float tn_f = (float)Tn, t1_f = (float)Tt1, t2_f = (float)Tt2;
        float wd_f = (float)Wd, hn_f = (float)h_new, dn_f = (float)D_new;
        if (!isfinite(tn_f) || !isfinite(t1_f) || !isfinite(t2_f) ||
            !isfinite(wd_f) || !isfinite(hn_f) || !isfinite(dn_f)) {
            st_loc |= FR_ST_NONFINITE;
            continue;
        }
        c->hist[2u * i] = hn_f;
        c->hist[2u * i + 1u] = dn_f;
        c->traction[4u * i] = tn_f;
        c->traction[4u * i + 1u] = t1_f;
        c->traction[4u * i + 2u] = t2_f;
        c->traction[4u * i + 3u] = wd_f;
        if (c->tangent != NULL) {
            float *kt_o = c->tangent + (size_t)i * 9u;
            for (int qk = 0; qk < 9; qk++) {
                float kv = (float)K[qk];
                if (!isfinite(kv)) st_loc |= FR_ST_NONFINITE;
                kt_o[qk] = kv;
            }
        }
    }
    if (st_loc != 0u) st_or_atomic(&c->status, st_loc);
}

FRACTURE_HIDDEN bm_status bm_fracture_cpu_czm_range(
    const float *delta_in, const float *mat_in, float *hist_io,
    float *traction_out, float *tangent_out, const bm_fracture_czm_params *p,
    uint32_t b0, uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    int sh = (p->flags & BM_FRACTURE_CZM_FLAG_SHARED_MAT) != 0u;
    if (sh) {
        int ms = czm_validate_mat(mat_in, p->model);
        if (ms != 0) {
            if (ms == FR_ST_RANGE) {
                for (uint32_t i = b0; i < b1; i++) {
                    if (!isfinite(delta_in[4u * i]) ||
                        !isfinite(delta_in[4u * i + 1u]) ||
                        !isfinite(delta_in[4u * i + 2u]) ||
                        !isfinite(hist_io[2u * i]) ||
                        !isfinite(hist_io[2u * i + 1u])) {
                        return BM_ERR_NONFINITE;
                    }
                }
            }
            return flags_to_status((uint32_t)ms);
        }
    }
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(p->threads, span, 256u);
    czm_eval_ctx ctx = {delta_in, mat_in, hist_io, traction_out, tangent_out,
                        b0, b1, parts, p->model, sh, 0u};
    if (parts > 1u) bm_sme_pool_run(czm_worker, &ctx, parts);
    else czm_worker(&ctx, 0u);
    bm_status st = flags_to_status(atomic_load(&ctx.status));
    if (st != BM_OK) return st;
    if (sc_out != NULL) {
        host_scan_stats_f32(traction_out + (size_t)b0 * 4u, (size_t)span * 4u,
                            1u, tot_out, sc_out, ss_out, pk_out);
    }
    return BM_OK;
}

bm_status bm_cpu_fracture_czm_f32(
    const float *delta_in, const float *mat_in, float *hist_io,
    float *traction_out, float *tangent_out,
    const bm_fracture_czm_params *params, bm_fracture_info *info)
{
    bm_status st = bm_fracture_czm_params_check(params);
    if (st != BM_OK) return st;
    if (delta_in == NULL || mat_in == NULL || hist_io == NULL ||
        traction_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t N = params->n_points;
    int sh = (params->flags & BM_FRACTURE_CZM_FLAG_SHARED_MAT) != 0u;
    size_t mat_n = sh ? 1u : (size_t)N;

    const fr_ptr_range outs[] = {
        {hist_io, (size_t)N * 8u},
        {traction_out, (size_t)N * 16u},
        {tangent_out, tangent_out != NULL ? (size_t)N * 36u : 0u},
    };
    const fr_ptr_range ins[] = {
        {delta_in, (size_t)N * 16u},
        {mat_in, mat_n * 32u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    if (neon_check_finite_arr(delta_in, (size_t)N * 4u) != 0u ||
        neon_check_finite_arr(mat_in, mat_n * 8u) != 0u ||
        neon_check_finite_arr(hist_io, (size_t)N * 2u) != 0u) {
        return BM_ERR_NONFINITE;
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_fracture_cpu_czm_range(
        delta_in, mat_in, hist_io, traction_out, tangent_out, params, 0u, N,
        info != NULL ? &tot : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double wd_tot = 0.0;
        for (uint32_t i = 0u; i < N; i++) wd_tot += (double)traction_out[4u * i + 3u];
        memset(info, 0, sizeof *info);
        info->cpu_items = N;
        info->total_value = tot;
        info->aux_value = wd_tot;
        info->output_rms = sc * sqrt(ss / ((double)N * 4.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: 2D Half-Space FFT Boussinesq-Cerruti Elastic Contact Solver
// ---------------------------------------------------------------------------

// Custom Apple-free 1D radix-2 Cooley-Tukey FFT (float32 complex interleaved).
static void fr_fft1d_c2c(float *re, float *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        double ang = sign * (2.0 * M_PI / (double)len);
        float wlen_r = (float)cos(ang), wlen_i = (float)sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            float wr = 1.0f, wi = 0.0f;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j, v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                float nwr = wr * wlen_r - wi * wlen_i;
                float nwi = wr * wlen_i + wi * wlen_r;
                wr = nwr;
                wi = nwi;
            }
        }
    }
    if (inv) {
        float sc = 1.0f / (float)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= sc;
            im[i] *= sc;
        }
    }
}

static inline double love_corner_f(double a, double b)
{
    double t1 = a != 0.0 ? a * (log(fabs(a)) + asinh(b / fabs(a))) : 0.0;
    double t2 = b != 0.0 ? b * (log(fabs(b)) + asinh(a / fabs(b))) : 0.0;
    return t1 + t2;
}

// Builds exact real 2D DFT of zero-padded Love rectangular-patch Boussinesq
// influence kernel K_hat[2*ny][nx + 1] (shared between CPU and GPU).
FRACTURE_HIDDEN int bm_fracture_build_love_khat(
    uint32_t nx, uint32_t ny, float dx, float dy, float e_star,
    float *khat_out)
{
    uint32_t mx = 2u * nx, my = 2u * ny;
    uint32_t hx = nx + 1u;
    float *buf_r = (float *)calloc((size_t)my * mx, sizeof(float));
    float *buf_i = (float *)calloc((size_t)my * mx, sizeof(float));
    float *col_r = (float *)malloc((size_t)my * sizeof(float));
    float *col_i = (float *)malloc((size_t)my * sizeof(float));
    if (!buf_r || !buf_i || !col_r || !col_i) {
        free(buf_r); free(buf_i); free(col_r); free(col_i);
        return 0;
    }

    double fac = 1.0 / (M_PI * (double)e_star);
    double hdx = 0.5 * (double)dx, hdy = 0.5 * (double)dy;

    for (uint32_t iy = 0u; iy < my; iy++) {
        if (iy == ny) continue; // zero Nyquist row
        int32_t sy = iy < ny ? (int32_t)iy : ((int32_t)iy - (int32_t)my);
        double y = (double)sy * (double)dy;
        double yp = y + hdy, ym = y - hdy;
        float *row = buf_r + (size_t)iy * mx;
        for (uint32_t ix = 0u; ix < mx; ix++) {
            if (ix == nx) continue; // zero Nyquist col
            int32_t sx = ix < nx ? (int32_t)ix : ((int32_t)ix - (int32_t)mx);
            double x = (double)sx * (double)dx;
            double xp = x + hdx, xm = x - hdx;
            double val = fac * (love_corner_f(xp, yp) - love_corner_f(xm, yp) -
                                love_corner_f(xp, ym) + love_corner_f(xm, ym));
            row[ix] = (float)val;
        }
    }

    // 1D FFT along X for all my rows
    for (uint32_t iy = 0u; iy < my; iy++) {
        fr_fft1d_c2c(buf_r + (size_t)iy * mx, buf_i + (size_t)iy * mx, mx, 0);
    }
    // 1D FFT along Y for columns [0..nx] (K is real & even -> real K_hat)
    for (uint32_t ix = 0u; ix < hx; ix++) {
        for (uint32_t iy = 0u; iy < my; iy++) {
            col_r[iy] = buf_r[(size_t)iy * mx + ix];
            col_i[iy] = buf_i[(size_t)iy * mx + ix];
        }
        fr_fft1d_c2c(col_r, col_i, my, 0);
        for (uint32_t iy = 0u; iy < my; iy++) {
            khat_out[(size_t)iy * hx + ix] = col_r[iy];
        }
    }

    free(buf_r); free(buf_i); free(col_r); free(col_i);
    return 1;
}

typedef struct cnt_fft_ctx {
    const float *in_grid;
    const float *khat;
    float *spec_r; // [my * (nx + 1)]
    float *spec_i;
    float *out_grid;
    uint32_t nx, ny, parts;
} cnt_fft_ctx;

static void cnt_fft_fwd_x_worker(void *vctx, uint32_t idx)
{
    cnt_fft_ctx *c = (cnt_fft_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, mx = 2u * nx, hx = nx + 1u;
    uint32_t y0 = (uint32_t)(((uint64_t)idx * ny) / c->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)(idx + 1u) * ny) / c->parts);
    float tr[2048], ti[2048];
    for (uint32_t iy = y0; iy < y1; iy++) {
        const float *row = c->in_grid + (size_t)iy * nx;
        for (uint32_t ix = 0u; ix < nx; ix++) { tr[ix] = row[ix]; ti[ix] = 0.0f; }
        for (uint32_t ix = nx; ix < mx; ix++) { tr[ix] = 0.0f; ti[ix] = 0.0f; }
        fr_fft1d_c2c(tr, ti, mx, 0);
        float *dr = c->spec_r + (size_t)iy * hx;
        float *di = c->spec_i + (size_t)iy * hx;
        memcpy(dr, tr, hx * sizeof(float));
        memcpy(di, ti, hx * sizeof(float));
    }
}

static void cnt_fft_col_mul_worker(void *vctx, uint32_t idx)
{
    cnt_fft_ctx *c = (cnt_fft_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, my = 2u * ny, hx = nx + 1u;
    uint32_t x0 = (uint32_t)(((uint64_t)idx * hx) / c->parts);
    uint32_t x1 = (uint32_t)(((uint64_t)(idx + 1u) * hx) / c->parts);
    float tr[2048], ti[2048];
    for (uint32_t ix = x0; ix < x1; ix++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            tr[iy] = c->spec_r[(size_t)iy * hx + ix];
            ti[iy] = c->spec_i[(size_t)iy * hx + ix];
        }
        for (uint32_t iy = ny; iy < my; iy++) { tr[iy] = 0.0f; ti[iy] = 0.0f; }
        fr_fft1d_c2c(tr, ti, my, 0);
        for (uint32_t iy = 0u; iy < my; iy++) {
            float kv = c->khat[(size_t)iy * hx + ix];
            tr[iy] *= kv;
            ti[iy] *= kv;
        }
        fr_fft1d_c2c(tr, ti, my, 1);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            c->spec_r[(size_t)iy * hx + ix] = tr[iy];
            c->spec_i[(size_t)iy * hx + ix] = ti[iy];
        }
    }
}

static void cnt_fft_inv_x_worker(void *vctx, uint32_t idx)
{
    cnt_fft_ctx *c = (cnt_fft_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, mx = 2u * nx, hx = nx + 1u;
    uint32_t y0 = (uint32_t)(((uint64_t)idx * ny) / c->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)(idx + 1u) * ny) / c->parts);
    float tr[2048], ti[2048];
    for (uint32_t iy = y0; iy < y1; iy++) {
        const float *sr = c->spec_r + (size_t)iy * hx;
        const float *si = c->spec_i + (size_t)iy * hx;
        for (uint32_t ix = 0u; ix < hx; ix++) { tr[ix] = sr[ix]; ti[ix] = si[ix]; }
        for (uint32_t ix = 1u; ix < nx; ix++) {
            tr[mx - ix] = sr[ix];
            ti[mx - ix] = -si[ix];
        }
        fr_fft1d_c2c(tr, ti, mx, 1);
        memcpy(c->out_grid + (size_t)iy * nx, tr, nx * sizeof(float));
    }
}

static void cnt_convolve_2d(const float *in_grid, const float *khat,
                            float *spec_r, float *spec_i, float *out_grid,
                            uint32_t nx, uint32_t ny, uint32_t parts)
{
    cnt_fft_ctx ctx = {in_grid, khat, spec_r, spec_i, out_grid, nx, ny, parts};
    if (parts > 1u) {
        bm_sme_pool_run(cnt_fft_fwd_x_worker, &ctx, parts);
        bm_sme_pool_run(cnt_fft_col_mul_worker, &ctx, parts);
        bm_sme_pool_run(cnt_fft_inv_x_worker, &ctx, parts);
    } else {
        cnt_fft_fwd_x_worker(&ctx, 0u);
        cnt_fft_col_mul_worker(&ctx, 0u);
        cnt_fft_inv_x_worker(&ctx, 0u);
    }
}

// Analytical Cardano 3x3 symmetric eigenvalues for exact Tresca tau_max.
static void sym3_tresca_vm(double sxx, double syy, double szz, double sxy,
                           double sxz, double syz, float *vm_out,
                           float *tau_out)
{
    double dxy = sxx - syy, dyz = syy - szz, dzx = szz - sxx;
    double vm = sqrt(0.5 * (dxy * dxy + dyz * dyz + dzx * dzx) +
                     3.0 * (sxy * sxy + sxz * sxz + syz * syz));
    double p1 = sxy * sxy + sxz * sxz + syz * syz;
    double q = (sxx + syy + szz) / 3.0;
    double a00 = sxx - q, a11 = syy - q, a22 = szz - q;
    double p2 = a00 * a00 + a11 * a11 + a22 * a22 + 2.0 * p1;
    double p = sqrt(p2 / 6.0);
    double tau = 0.0;
    if (p > 1e-30) {
        double inv_p = 1.0 / p;
        double b00 = a00 * inv_p, b11 = a11 * inv_p, b22 = a22 * inv_p;
        double b01 = sxy * inv_p, b02 = sxz * inv_p, b12 = syz * inv_p;
        double det = b00 * (b11 * b22 - b12 * b12) -
                     b01 * (b01 * b22 - b12 * b02) +
                     b02 * (b01 * b12 - b11 * b02);
        double r = 0.5 * det;
        if (r < -1.0) r = -1.0;
        if (r > 1.0) r = 1.0;
        double phi = acos(r) / 3.0;
        double e1 = q + 2.0 * p * cos(phi);
        double e3 = q + 2.0 * p * cos(phi + (2.0 * M_PI / 3.0));
        double e2 = 3.0 * q - e1 - e3;
        double emax = e1 > e2 ? e1 : e2;
        if (e3 > emax) emax = e3;
        double emin = e1 < e2 ? e1 : e2;
        if (e3 < emin) emin = e3;
        tau = 0.5 * (emax - emin);
    }
    *vm_out = (float)vm;
    *tau_out = (float)tau;
}

static int cnt_compute_subsurface(const float *p_io, float *subsurface_out,
                                  uint32_t nx, uint32_t ny, float dx, float dy,
                                  float nu, float z_sub)
{
    uint32_t mx = 2u * nx, my = 2u * ny, hx = nx + 1u;
    size_t nn = (size_t)nx * ny;
    size_t sn = (size_t)my * hx;
    float *pr = (float *)calloc(sn, sizeof(float));
    float *pi = (float *)calloc(sn, sizeof(float));
    float *sr = (float *)malloc(sn * sizeof(float));
    float *si = (float *)malloc(sn * sizeof(float));
    float *comp[6] = {NULL};
    for (int c = 0; c < 6; c++) comp[c] = (float *)malloc(nn * sizeof(float));
    if (!pr || !pi || !sr || !si || !comp[0] || !comp[1] || !comp[2] ||
        !comp[3] || !comp[4] || !comp[5]) {
        free(pr); free(pi); free(sr); free(si);
        for (int c = 0; c < 6; c++) free(comp[c]);
        return 0;
    }

    // Forward 2D R2C FFT of zero-padded p_io
    float tr[2048], ti[2048];
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            tr[ix] = p_io[(size_t)iy * nx + ix];
            ti[ix] = 0.0f;
        }
        for (uint32_t ix = nx; ix < mx; ix++) { tr[ix] = 0.0f; ti[ix] = 0.0f; }
        fr_fft1d_c2c(tr, ti, mx, 0);
        memcpy(pr + (size_t)iy * hx, tr, hx * sizeof(float));
        memcpy(pi + (size_t)iy * hx, ti, hx * sizeof(float));
    }
    for (uint32_t ix = 0u; ix < hx; ix++) {
        for (uint32_t iy = 0u; iy < ny; iy++) {
            tr[iy] = pr[(size_t)iy * hx + ix];
            ti[iy] = pi[(size_t)iy * hx + ix];
        }
        for (uint32_t iy = ny; iy < my; iy++) { tr[iy] = 0.0f; ti[iy] = 0.0f; }
        fr_fft1d_c2c(tr, ti, my, 0);
        for (uint32_t iy = 0u; iy < my; iy++) {
            pr[(size_t)iy * hx + ix] = tr[iy];
            pi[(size_t)iy * hx + ix] = ti[iy];
        }
    }

    double dkx = 2.0 * M_PI / ((double)mx * (double)dx);
    double dky = 2.0 * M_PI / ((double)my * (double)dy);
    double z = (double)z_sub;

    // 6 Boussinesq subsurface stress components in Fourier space:
    // 0: sxx, 1: syy, 2: szz, 3: sxy, 4: sxz, 5: syz
    for (int comp_id = 0; comp_id < 6; comp_id++) {
        for (uint32_t iy = 0u; iy < my; iy++) {
            int32_t sy = iy <= ny ? (int32_t)iy : ((int32_t)iy - (int32_t)my);
            double ky = (double)sy * dky;
            for (uint32_t ix = 0u; ix < hx; ix++) {
                double kx = (double)ix * dkx;
                double k2 = kx * kx + ky * ky;
                double k = sqrt(k2);
                double ekz = exp(-k * z);
                double hr = 0.0, hi = 0.0;
                if (k2 == 0.0) {
                    if (comp_id == 0 || comp_id == 1) hr = -0.5 * (1.0 + 2.0 * nu);
                    else if (comp_id == 2) hr = -1.0;
                } else {
                    double kz = k * z;
                    double kx2 = (kx * kx) / k2, ky2 = (ky * ky) / k2;
                    double kxy = (kx * ky) / k2;
                    if (comp_id == 0) {
                        hr = -(kx2 * (1.0 - kz) + 2.0 * nu * ky2) * ekz;
                    } else if (comp_id == 1) {
                        hr = -(ky2 * (1.0 - kz) + 2.0 * nu * kx2) * ekz;
                    } else if (comp_id == 2) {
                        hr = -(1.0 + kz) * ekz;
                    } else if (comp_id == 3) {
                        hr = -kxy * (1.0 - 2.0 * nu - kz) * ekz;
                    } else if (comp_id == 4) {
                        hi = kx * z * ekz;
                    } else {
                        hi = ky * z * ekz;
                    }
                }
                size_t pos = (size_t)iy * hx + ix;
                double phr = pr[pos], phi = pi[pos];
                sr[pos] = (float)(phr * hr - phi * hi);
                si[pos] = (float)(phr * hi + phi * hr);
            }
        }
        // Inverse Y FFT then inverse X C2R FFT
        for (uint32_t ix = 0u; ix < hx; ix++) {
            for (uint32_t iy = 0u; iy < my; iy++) {
                tr[iy] = sr[(size_t)iy * hx + ix];
                ti[iy] = si[(size_t)iy * hx + ix];
            }
            fr_fft1d_c2c(tr, ti, my, 1);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                sr[(size_t)iy * hx + ix] = tr[iy];
                si[(size_t)iy * hx + ix] = ti[iy];
            }
        }
        for (uint32_t iy = 0u; iy < ny; iy++) {
            const float *rr = sr + (size_t)iy * hx;
            const float *ri = si + (size_t)iy * hx;
            for (uint32_t ix = 0u; ix < hx; ix++) { tr[ix] = rr[ix]; ti[ix] = ri[ix]; }
            for (uint32_t ix = 1u; ix < nx; ix++) {
                tr[mx - ix] = rr[ix];
                ti[mx - ix] = -ri[ix];
            }
            fr_fft1d_c2c(tr, ti, mx, 1);
            memcpy(comp[comp_id] + (size_t)iy * nx, tr, nx * sizeof(float));
        }
    }

    for (size_t i = 0u; i < nn; i++) {
        float vm = 0.0f, tau = 0.0f;
        sym3_tresca_vm(comp[0][i], comp[1][i], comp[2][i], comp[3][i],
                       comp[4][i], comp[5][i], &vm, &tau);
        subsurface_out[2u * i] = vm;
        subsurface_out[2u * i + 1u] = tau;
    }

    free(pr); free(pi); free(sr); free(si);
    for (int c = 0; c < 6; c++) free(comp[c]);
    return 1;
}

bm_status bm_cpu_fracture_contact_f32(
    const float *gap0_in, float *p_io, float *u_out, float *gap_out,
    float *subsurface_out, const bm_fracture_contact_params *params,
    bm_fracture_info *info)
{
    bm_status st = bm_fracture_contact_params_check(params);
    if (st != BM_OK) return st;
    if (gap0_in == NULL || p_io == NULL || u_out == NULL) return BM_ERR_ARG;
    if (subsurface_out != NULL && !valid_pos_f32(params->z_sub)) {
        return BM_ERR_RANGE;
    }

    uint32_t nx = params->nx, ny = params->ny;
    size_t nn = (size_t)nx * ny;
    const fr_ptr_range outs[] = {
        {p_io, nn * 4u},
        {u_out, nn * 4u},
        {gap_out, gap_out != NULL ? nn * 4u : 0u},
        {subsurface_out, subsurface_out != NULL ? nn * 8u : 0u},
    };
    const fr_ptr_range ins[] = {{gap0_in, nn * 4u}};
    if (check_ptr_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    if (neon_check_finite_arr(gap0_in, nn) != 0u ||
        neon_check_finite_arr(p_io, nn) != 0u) {
        return BM_ERR_NONFINITE;
    }
    for (size_t i = 0u; i < nn; i++) {
        if (p_io[i] < 0.0f) return BM_ERR_RANGE;
    }

    uint32_t my = 2u * ny, hx = nx + 1u;
    float *khat = (float *)malloc((size_t)my * hx * sizeof(float));
    float *spec_r = (float *)malloc((size_t)my * hx * sizeof(float));
    float *spec_i = (float *)malloc((size_t)my * hx * sizeof(float));
    float *g_v = (float *)malloc(nn * sizeof(float));
    float *t_v = (float *)calloc(nn, sizeof(float));
    float *r_v = (float *)malloc(nn * sizeof(float));
    if (!khat || !spec_r || !spec_i || !g_v || !t_v || !r_v) {
        free(khat); free(spec_r); free(spec_i); free(g_v); free(t_v); free(r_v);
        return BM_ERR_MEMORY;
    }
    if (!bm_fracture_build_love_khat(nx, ny, params->dx, params->dy,
                                     params->e_star, khat)) {
        free(khat); free(spec_r); free(spec_i); free(g_v); free(t_v); free(r_v);
        return BM_ERR_MEMORY;
    }

    uint32_t parts = resolve_threads(params->threads, ny, 4u);
    double cell_a = (double)params->dx * (double)params->dy;
    int is_load = (params->control == BM_FRACTURE_CONTACT_LOAD);
    int fixed_it = (params->flags & BM_FRACTURE_CNT_FLAG_FIXED_ITERS) != 0u;
    float tol = params->tol > 0.0f ? params->tol : 1e-5f;

    // Initialize pressure field cleanly.
    if (is_load) {
        double f_sum = 0.0;
        for (size_t i = 0u; i < nn; i++) f_sum += (double)p_io[i] * cell_a;
        if (f_sum > 1e-30) {
            double sc = (double)params->target_load / f_sum;
            for (size_t i = 0u; i < nn; i++) p_io[i] = (float)((double)p_io[i] * sc);
        } else {
            float p_uni = (float)((double)params->target_load / ((double)nn * cell_a));
            for (size_t i = 0u; i < nn; i++) p_io[i] = p_uni;
        }
    }

    // Initial displacement u = K * p
    cnt_convolve_2d(p_io, khat, spec_r, spec_i, u_out, nx, ny, parts);

    double G_old = 1.0;
    double delta_cur = is_load ? 0.0 : (double)params->indentation;
    uint32_t iters_used = 0u;
    int need_final_u = 0;
    bm_status ret = BM_OK;

    for (uint32_t it = 0u; it < params->max_iters; it++) {
        iters_used = it + 1u;
        double g_sum = 0.0;
        uint32_t n_pos = 0u;
        for (size_t i = 0u; i < nn; i++) {
            double gi = (double)u_out[i] + (double)gap0_in[i];
            g_v[i] = (float)gi;
            if (p_io[i] > 0.0f) {
                g_sum += gi;
                n_pos++;
            }
        }
        if (is_load) {
            if (n_pos > 0u) delta_cur = g_sum / (double)n_pos;
            else {
                double mn = (double)g_v[0];
                for (size_t i = 1u; i < nn; i++) {
                    if ((double)g_v[i] < mn) mn = (double)g_v[i];
                }
                delta_cur = mn;
            }
        }

        double G = 0.0, g_abs_max = 0.0;
        uint32_t n_ol = 0u;
        for (size_t i = 0u; i < nn; i++) {
            double gi = (double)g_v[i] - delta_cur;
            g_v[i] = (float)gi;
            double ag = fabs(gi);
            if (ag > g_abs_max) g_abs_max = ag;
            if (p_io[i] > 0.0f) {
                G += gi * gi;
            } else if (gi < 0.0) {
                n_ol++;
            }
        }
        if (!isfinite(G) || !isfinite(delta_cur)) {
            ret = BM_ERR_NONFINITE;
            break;
        }
        if (!fixed_it && n_ol == 0u &&
            sqrt(G) <= (double)tol * (g_abs_max * sqrt((double)(n_pos > 0u ? n_pos : 1u)) + 1e-30)) {
            break;
        }

        double theta = (it == 0u || n_ol > 0u || G_old <= 1e-30) ? 0.0 : (G / G_old);
        if (theta > 10.0) theta = 10.0;
        G_old = G;

        for (size_t i = 0u; i < nn; i++) {
            if (p_io[i] > 0.0f) {
                t_v[i] = (float)((double)g_v[i] + theta * (double)t_v[i]);
            } else if (g_v[i] < 0.0f) {
                t_v[i] = g_v[i];
            } else {
                t_v[i] = 0.0f;
            }
        }

        // r = K * t
        cnt_convolve_2d(t_v, khat, spec_r, spec_i, r_v, nx, ny, parts);

        double r_bar = 0.0;
        if (is_load && n_pos > 0u) {
            double rs = 0.0;
            for (size_t i = 0u; i < nn; i++) {
                if (p_io[i] > 0.0f) rs += (double)r_v[i];
            }
            r_bar = rs / (double)n_pos;
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            double ti = (double)t_v[i];
            if (ti == 0.0) continue;
            num += (double)g_v[i] * ti;
            den += ((double)r_v[i] - r_bar) * ti;
        }
        if (!isfinite(num) || !isfinite(den)) {
            ret = BM_ERR_NONFINITE;
            break;
        }
        double tau = den > 1e-30 ? (num / den) : 0.0;
        if (tau <= 0.0) {
            if (!fixed_it) break;
            G_old = 0.0;
            continue;
        }

        int clipped = (n_ol > 0u);
        double f_cur = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            double pn = (double)p_io[i] - tau * (double)t_v[i];
            if (pn < 0.0) {
                pn = 0.0;
                clipped = 1;
            }
            p_io[i] = (float)pn;
            f_cur += pn * cell_a;
        }
        if (is_load) {
            if (f_cur <= 1e-30) {
                float p_uni =
                    (float)((double)params->target_load / ((double)nn * cell_a));
                for (size_t i = 0u; i < nn; i++) p_io[i] = p_uni;
                clipped = 1;
            } else {
                double sc = (double)params->target_load / f_cur;
                if (fabs(sc - 1.0) > 1e-6) clipped = 1;
                for (size_t i = 0u; i < nn; i++) {
                    p_io[i] = (float)((double)p_io[i] * sc);
                }
            }
        }
        if (clipped) {
            cnt_convolve_2d(p_io, khat, spec_r, spec_i, u_out, nx, ny, parts);
            need_final_u = 0;
        } else {
            for (size_t i = 0u; i < nn; i++) {
                u_out[i] = (float)((double)u_out[i] - tau * (double)r_v[i]);
            }
            need_final_u = 1;
        }
    }

    if (ret == BM_OK && need_final_u) {
        cnt_convolve_2d(p_io, khat, spec_r, spec_i, u_out, nx, ny, parts);
    }

    if (ret == BM_OK) {
        // Recompute exact final indentation delta_cur and optional gap_out.
        if (is_load) {
            double gs = 0.0;
            uint32_t np = 0u;
            for (size_t i = 0u; i < nn; i++) {
                if (p_io[i] > 0.0f) {
                    gs += (double)u_out[i] + (double)gap0_in[i];
                    np++;
                }
            }
            if (np > 0u) delta_cur = gs / (double)np;
        } else {
            delta_cur = (double)params->indentation;
        }
        if (gap_out != NULL) {
            for (size_t i = 0u; i < nn; i++) {
                gap_out[i] =
                    (float)((double)u_out[i] + (double)gap0_in[i] - delta_cur);
            }
        }
        if (subsurface_out != NULL) {
            if (!cnt_compute_subsurface(p_io, subsurface_out, nx, ny,
                                        params->dx, params->dy, params->poisson,
                                        params->z_sub)) {
                ret = BM_ERR_MEMORY;
            }
        }
    }

    if (ret == BM_OK) {
        if (neon_check_finite_arr(p_io, nn) != 0u ||
            neon_check_finite_arr(u_out, nn) != 0u ||
            (gap_out != NULL && neon_check_finite_arr(gap_out, nn) != 0u) ||
            (subsurface_out != NULL &&
             neon_check_finite_arr(subsurface_out, nn * 2u) != 0u)) {
            ret = BM_ERR_NONFINITE;
        }
    }

    if (ret == BM_OK && info != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        host_scan_stats_f32(p_io, nn, 1u, &tot, &sc, &ss, &pk);
        uint32_t active_cnt = 0u;
        for (size_t i = 0u; i < nn; i++) {
            if (p_io[i] > 0.0f) active_cnt++;
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nn;
        info->iters_used = iters_used;
        info->aux_count = active_cnt;
        info->total_value = tot * cell_a; // exact total normal load F
        info->aux_value = delta_cur;      // exact rigid indentation delta
        info->output_rms = sc * sqrt(ss / (double)nn);
        info->output_peak = pk;           // peak contact pressure p0
    }

    free(khat); free(spec_r); free(spec_i); free(g_v); free(t_v); free(r_v);
    return ret;
}
