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

#include <baremetal/semi.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON semiconductor TCAD, quantum transport &
// computational lithography engine. Emits zero SVE instructions and contains
// zero Apple compute framework calls.

#define SEMI_HIDDEN __attribute__((visibility("hidden")))

#define SEMI_PI 3.14159265358979323846264338327950288
#define SEMI_TWO_PI 6.28318530717958647692528676655900577
#define SEMI_SQRT_2PI 2.50662827463100050241576528481104525
#define SEMI_Q_E 1.602176634e-19
#define SEMI_KB_EV 8.617333262145179e-5
#define SEMI_EPS0_CM 8.8541878128e-14
#define SEMI_HBAR_EV_FS 0.6582119569509066
#define SEMI_HBAR2_OVER_2M0_NM2 0.03809982120877613
#define SEMI_Q2_OVER_H_EV 3.874045864931825e-5
#define SEMI_DOS2D_CM2_EV 4.177316025702375e14

#define SEMI_ST_NONFINITE 1u
#define SEMI_ST_RANGE 2u
#define SEMI_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status Helpers & Scaled Norm Utilities
// ---------------------------------------------------------------------------

static pthread_once_t g_semi_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_semi_pcores = 1u;

static void detect_semi_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_SEMI_MAX_THREADS) cores = BM_SEMI_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_semi_pcores = cores;
}

SEMI_HIDDEN uint32_t bm_semi_pcores(void)
{
    pthread_once(&g_semi_pcores_once, detect_semi_pcores);
    return g_semi_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_semi_pcores() : requested;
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
    if ((f & SEMI_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & SEMI_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & SEMI_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < alen;
    return (ua - ub) < blen;
}

typedef struct semi_ptr_range {
    const void *ptr;
    size_t len;
} semi_ptr_range;

static int check_ptr_overlaps(const semi_ptr_range *outs, size_t n_outs,
                              const semi_ptr_range *ins, size_t n_ins)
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

static inline int is_pow2_u32(uint32_t x)
{
    return x > 0u && (x & (x - 1u)) == 0u;
}

static inline uint32_t ilog2_u32(uint32_t x)
{
    uint32_t r = 0u;
    while ((x >> r) > 1u) r++;
    return r;
}

static void ssq_add_d(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0) return;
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

static void ssq_merge_d(double *sc0, double *ss0, double sc1, double ss1)
{
    if (sc1 == 0.0) return;
    if (*sc0 == 0.0) {
        *sc0 = sc1;
        *ss0 = ss1;
        return;
    }
    if (*sc0 >= sc1) {
        double r = sc1 / *sc0;
        *ss0 += ss1 * r * r;
    } else {
        double r = *sc0 / sc1;
        *ss0 = ss1 + (*ss0) * r * r;
        *sc0 = sc1;
    }
}

static void compute_rms_peak_f32(const float *a, size_t n, double *sc_out,
                                 double *ss_out, double *peak_out)
{
    double sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = (double)a[i];
        double av = fabs(v);
        if (av > pk) pk = av;
        ssq_add_d(&sc, &ss, v);
    }
    *sc_out = sc;
    *ss_out = ss;
    *peak_out = pk;
}

static int check_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(a + i));
        if (vmaxvq_u32(vceqq_u32(vandq_u32(u, exp_m), exp_m)) != 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Parameter Validators (Strict NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------

bm_status bm_semi_dd_params_check(const bm_semi_dd_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_SEMI_DD_FLAG_CONST_MOB) != 0u) return BM_ERR_ARG;
    const float fs[] = {p->dx,        p->dy,       p->v_thermal, p->ni,
                        p->n_ref,     p->eps_si,   p->q_charge,  p->mu_n0,
                        p->mu_p0,     p->v_sat_n,  p->v_sat_p,   p->tau_n,
                        p->tau_p,     p->c_auger_n, p->c_auger_p, p->v_left,
                        p->v_right,   p->omega_p,  p->omega_c,   p->damp_max_vt};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < BM_SEMI_DD_MIN_DIM || p->nx > BM_SEMI_DD_MAX_DIM ||
        p->ny < BM_SEMI_DD_MIN_DIM || p->ny > BM_SEMI_DD_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->nx * (uint64_t)p->ny > BM_SEMI_DD_MAX_CELLS) {
        return BM_ERR_RANGE;
    }
    if (p->n_gummel < 1u || p->n_gummel > BM_SEMI_DD_MAX_GUMMEL ||
        p->n_poisson_sweeps > BM_SEMI_DD_MAX_SWEEPS ||
        p->n_cont_sweeps > BM_SEMI_DD_MAX_SWEEPS ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || p->v_thermal < 0.0f ||
        !(p->ni > 0.0f) || p->n_ref < 0.0f || p->eps_si < 0.0f ||
        p->q_charge < 0.0f || !(p->mu_n0 > 0.0f) || !(p->mu_p0 > 0.0f) ||
        p->v_sat_n < 0.0f || p->v_sat_p < 0.0f || p->tau_n < 0.0f ||
        p->tau_p < 0.0f || p->c_auger_n < 0.0f || p->c_auger_p < 0.0f ||
        p->omega_p < 0.0f || p->omega_p > 1.95f || p->omega_c < 0.0f ||
        p->omega_c > 1.9f || p->damp_max_vt < 0.0f || p->damp_max_vt > 20.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_semi_sp_params_check(const bm_semi_sp_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float fs[] = {p->dz_nm,      p->m_eff,  p->m_dos,
                        p->g_valley,   p->eps_r,  p->temp_k,
                        p->e_fermi_ev, p->mix_alpha, p->tol_ev};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_SEMI_SP_MAX_BATCH ||
        p->nz < BM_SEMI_SP_MIN_NZ || p->nz > BM_SEMI_SP_MAX_NZ ||
        p->n_subbands < 1u || p->n_subbands > BM_SEMI_SP_MAX_SUBBANDS ||
        p->n_subbands > p->nz || p->n_iters > BM_SEMI_SP_MAX_ITERS ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dz_nm > 0.0f) || !(p->m_eff > 0.0f) || p->m_dos < 0.0f ||
        p->g_valley < 0.0f || p->eps_r < 0.0f || p->temp_k < 0.0f ||
        p->mix_alpha < 0.0f || p->mix_alpha > 1.0f || p->tol_ev < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_semi_negf_params_check(const bm_semi_negf_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float fs[] = {p->dz_nm, p->m_eff, p->temp_k, p->eta_ev, p->g_spin};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_SEMI_NEGF_MAX_BATCH ||
        p->n_e < 1u || p->n_e > BM_SEMI_NEGF_MAX_NE ||
        p->nz < BM_SEMI_NEGF_MIN_NZ || p->nz > BM_SEMI_NEGF_MAX_NZ ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dz_nm > 0.0f) || !(p->m_eff > 0.0f) || p->temp_k < 0.0f ||
        p->eta_ev < 0.0f || p->eta_ev > 1.0f || p->g_spin < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_semi_dopant_params_check(const bm_semi_dopant_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->bc_mode < BM_SEMI_DIFF_BC_NEUMANN ||
        p->bc_mode > BM_SEMI_DIFF_BC_DIRICHLET_Z0) {
        return BM_ERR_ARG;
    }
    const float fs[] = {p->dx,     p->dy,    p->dz,    p->dt,
                        p->d0,     p->beta,  p->gamma, p->ni,
                        p->seg_h,  p->seg_m, p->c_surface};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < BM_SEMI_DIFF_MIN_DIM || p->nx > BM_SEMI_DIFF_MAX_XY ||
        p->ny < BM_SEMI_DIFF_MIN_DIM || p->ny > BM_SEMI_DIFF_MAX_XY ||
        p->nz < 1u || p->nz > BM_SEMI_DIFF_MAX_Z ||
        p->n_steps > BM_SEMI_DIFF_MAX_STEPS ||
        p->n_implants > BM_SEMI_DIFF_MAX_IMPLANTS ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz >
        BM_SEMI_DIFF_MAX_VOXELS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->dt > 0.0f) || !(p->d0 > 0.0f) || p->beta < 0.0f ||
        p->gamma < 0.0f || !(p->ni > 0.0f) || p->seg_h < 0.0f ||
        p->seg_m < 0.0f || p->c_surface < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_semi_emc_params_check(const bm_semi_emc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float fs[] = {p->dt_fs,    p->temp_k,      p->m_eff,
                        p->alpha_kane, p->efield_x,  p->efield_y,
                        p->efield_z, p->field_len_nm, p->c_ac,
                        p->c_op1,    p->hw_op1_ev,   p->c_op2,
                        p->hw_op2_ev, p->c_imp,      p->beta_bh_nm,
                        p->gamma0_fs};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->n_particles < 1u || p->n_particles > BM_SEMI_EMC_MAX_PARTICLES ||
        p->n_steps < 1u || p->n_steps > BM_SEMI_EMC_MAX_STEPS ||
        (p->n_field_bins != 0u &&
         (p->n_field_bins < 2u ||
          p->n_field_bins > BM_SEMI_EMC_MAX_FIELD_BINS)) ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt_fs > 0.0f) || !(p->temp_k > 0.0f) || !(p->m_eff > 0.0f) ||
        p->alpha_kane < 0.0f || p->c_ac < 0.0f || p->c_op1 < 0.0f ||
        p->hw_op1_ev < 0.0f || p->c_op2 < 0.0f || p->hw_op2_ev < 0.0f ||
        p->c_imp < 0.0f || p->beta_bh_nm < 0.0f || !(p->gamma0_fs > 0.0f) ||
        p->field_len_nm < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->n_field_bins > 0u && !(p->field_len_nm > 0.0f)) return BM_ERR_RANGE;
    if (p->c_op1 > 0.0f && !(p->hw_op1_ev > 0.0f)) return BM_ERR_RANGE;
    if (p->c_op2 > 0.0f && !(p->hw_op2_ev > 0.0f)) return BM_ERR_RANGE;
    if (p->c_imp > 0.0f && !(p->beta_bh_nm > 0.0f)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_semi_litho_params_check(const bm_semi_litho_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_SEMI_LITHO_FLAG_UNCLAMPED) != 0u) return BM_ERR_ARG;
    const float fs[] = {p->resist_alpha, p->resist_thresh, p->step_size,
                        p->reg_lambda};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->n < BM_SEMI_LITHO_MIN_N || p->n > BM_SEMI_LITHO_MAX_N ||
        !is_pow2_u32(p->n) || p->n_modes < 1u ||
        p->n_modes > BM_SEMI_LITHO_MAX_MODES ||
        p->n_steps > BM_SEMI_LITHO_MAX_STEPS ||
        p->threads > BM_SEMI_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->resist_alpha > 0.0f) || p->step_size < 0.0f ||
        p->reg_lambda < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->n_steps > 0u && !(p->step_size > 0.0f)) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: 2D Scharfetter-Gummel Nonlinear Drift-Diffusion (CPU NEON)
// ---------------------------------------------------------------------------

static inline float semi_bernoulli_f32(float x)
{
    float ax = fabsf(x);
    if (ax < 1.0e-3f) {
        float x2 = x * x;
        return 1.0f - 0.5f * x + x2 * (1.0f / 12.0f - x2 * (1.0f / 720.0f));
    }
    if (x > 80.0f) return 0.0f;
    if (x < -80.0f) return -x;
    return x / expm1f(x);
}

static inline float dd_mob_n_ratio(float dpsi, float cen_h, uint32_t const_mob)
{
    if (const_mob != 0u) return 1.0f;
    float s = fabsf(dpsi) * cen_h;
    if (s > 1.0e18f) return 1.0f / s;
    return 1.0f / sqrtf(1.0f + s * s);
}

static inline float dd_mob_p_ratio(float dpsi, float cep_h, uint32_t const_mob)
{
    if (const_mob != 0u) return 1.0f;
    float s = fabsf(dpsi) * cep_h;
    return 1.0f / (1.0f + s);
}

static inline void dd_eq_carriers(double ndop_n, double ni_n, double *n_eq,
                                  double *p_eq, double *psi_bi)
{
    double two_ni = 2.0 * ni_n;
    double s = hypot(ndop_n, two_ni);
    if (ndop_n >= 0.0) {
        double n0 = 0.5 * (ndop_n + s);
        *n_eq = n0;
        *p_eq = (ni_n * ni_n) / n0;
    } else {
        double p0 = 0.5 * (-ndop_n + s);
        *p_eq = p0;
        *n_eq = (ni_n * ni_n) / p0;
    }
    *psi_bi = asinh(ndop_n / two_ni);
}

typedef struct dd_cpu_ctx {
    uint32_t nx, ny, color, const_mob;
    uint32_t has_eps, has_bc;
    float wx, wy, kappa_p, omega_p, omega_c, damp_max;
    float ni_n, ni2_n, n_scale;
    float cen_x, cen_y, cep_x, cep_y;
    float tau_n, tau_p, ca_n, ca_p, r_scale_n, r_scale_p;
    const float *doping;
    const float *eps_r;
    const uint32_t *bc_mask;
    float *psi;
    float *n_arr;
    float *p_arr;
    _Atomic uint32_t st;
} dd_cpu_ctx;

typedef struct dd_rb_job {
    dd_cpu_ctx *c;
    uint32_t parts;
    int is_poisson;
} dd_rb_job;

static void dd_rb_part(void *arg, uint32_t tid)
{
    dd_rb_job *j = (dd_rb_job *)arg;
    dd_cpu_ctx *c = j->c;
    const uint32_t nx = c->nx, ny = c->ny;
    const uint32_t y0 = (uint32_t)(((uint64_t)ny * tid) / j->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (tid + 1u)) / j->parts);
    const uint32_t color = c->color;
    uint32_t loc = 0u;

    if (j->is_poisson) {
        const float wx = c->wx, wy = c->wy, kp = c->kappa_p;
        const float om = c->omega_p, dmax = c->damp_max;
        const float nsc = c->n_scale;
        for (uint32_t y = y0; y < y1; y++) {
            const uint32_t row = y * nx;
            const uint32_t x_start = ((y & 1u) == color) ? 0u : 1u;
            for (uint32_t x = x_start; x < nx; x += 2u) {
                const uint32_t id = row + x;
                const uint32_t bc = c->has_bc
                                        ? c->bc_mask[id]
                                        : ((x == 0u || x + 1u == nx) ? 1u : 0u);
                if (bc != 0u) continue;
                const float pc = c->psi[id];
                const float nc = c->n_arr[id];
                const float p_c = c->p_arr[id];
                const float ec = c->has_eps ? c->eps_r[id] : 1.0f;
                float lap = 0.0f, wsum = 0.0f;
                if (x > 0u) {
                    float ef = c->has_eps ? 0.5f * (ec + c->eps_r[id - 1u]) : 1.0f;
                    float w = wx * ef;
                    lap += w * (c->psi[id - 1u] - pc);
                    wsum += w;
                }
                if (x + 1u < nx) {
                    float ef = c->has_eps ? 0.5f * (ec + c->eps_r[id + 1u]) : 1.0f;
                    float w = wx * ef;
                    lap += w * (c->psi[id + 1u] - pc);
                    wsum += w;
                }
                if (y > 0u) {
                    float ef = c->has_eps ? 0.5f * (ec + c->eps_r[id - nx]) : 1.0f;
                    float w = wy * ef;
                    lap += w * (c->psi[id - nx] - pc);
                    wsum += w;
                }
                if (y + 1u < ny) {
                    float ef = c->has_eps ? 0.5f * (ec + c->eps_r[id + nx]) : 1.0f;
                    float w = wy * ef;
                    lap += w * (c->psi[id + nx] - pc);
                    wsum += w;
                }
                const float dop_n = c->doping[id] / nsc;
                const float res = lap + kp * (p_c - nc + dop_n);
                const float diag = wsum + kp * (nc + p_c);
                if (!isfinite(res) || !isfinite(diag) || !(diag > 0.0f)) {
                    loc |= SEMI_ST_NONFINITE;
                    continue;
                }
                float dpsi = om * (res / diag);
                if (!isfinite(dpsi)) {
                    loc |= SEMI_ST_NONFINITE;
                    continue;
                }
                if (dpsi > dmax) dpsi = dmax;
                if (dpsi < -dmax) dpsi = -dmax;
                c->psi[id] = pc + dpsi;
                float nn = nc * expf(dpsi);
                float pp = p_c * expf(-dpsi);
                if (!isfinite(nn) || !isfinite(pp)) {
                    loc |= SEMI_ST_NONFINITE;
                    continue;
                }
                if (nn < 1.0e-30f) nn = 1.0e-30f;
                if (pp < 1.0e-30f) pp = 1.0e-30f;
                c->n_arr[id] = nn;
                c->p_arr[id] = pp;
            }
        }
    } else {
        const float wx = c->wx, wy = c->wy, om = c->omega_c;
        const float ni = c->ni_n, ni2 = c->ni2_n;
        const float tn = c->tau_n, tp = c->tau_p;
        const float can = c->ca_n, cap = c->ca_p;
        const float rsn = c->r_scale_n, rsp = c->r_scale_p;
        const int has_srh = (tn > 0.0f || tp > 0.0f);
        for (uint32_t y = y0; y < y1; y++) {
            const uint32_t row = y * nx;
            const uint32_t x_start = ((y & 1u) == color) ? 0u : 1u;
            for (uint32_t x = x_start; x < nx; x += 2u) {
                const uint32_t id = row + x;
                const uint32_t bc = c->has_bc
                                        ? c->bc_mask[id]
                                        : ((x == 0u || x + 1u == nx) ? 1u : 0u);
                if (bc == 1u) continue;
                const float pc = c->psi[id];
                const float nc = c->n_arr[id];
                const float p_c = c->p_arr[id];
                float num_n = 0.0f, den_n = 0.0f;
                float num_p = 0.0f, den_p = 0.0f;
                if (x > 0u) {
                    const uint32_t nb = id - 1u;
                    const float d = c->psi[nb] - pc;
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float gn = wx * dd_mob_n_ratio(d, c->cen_x, c->const_mob);
                    const float gp = wx * dd_mob_p_ratio(d, c->cep_x, c->const_mob);
                    num_n += gn * bp * c->n_arr[nb];
                    den_n += gn * bm;
                    num_p += gp * bm * c->p_arr[nb];
                    den_p += gp * bp;
                }
                if (x + 1u < nx) {
                    const uint32_t nb = id + 1u;
                    const float d = c->psi[nb] - pc;
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float gn = wx * dd_mob_n_ratio(d, c->cen_x, c->const_mob);
                    const float gp = wx * dd_mob_p_ratio(d, c->cep_x, c->const_mob);
                    num_n += gn * bp * c->n_arr[nb];
                    den_n += gn * bm;
                    num_p += gp * bm * c->p_arr[nb];
                    den_p += gp * bp;
                }
                if (y > 0u) {
                    const uint32_t nb = id - nx;
                    const float d = c->psi[nb] - pc;
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float gn = wy * dd_mob_n_ratio(d, c->cen_y, c->const_mob);
                    const float gp = wy * dd_mob_p_ratio(d, c->cep_y, c->const_mob);
                    num_n += gn * bp * c->n_arr[nb];
                    den_n += gn * bm;
                    num_p += gp * bm * c->p_arr[nb];
                    den_p += gp * bp;
                }
                if (y + 1u < ny) {
                    const uint32_t nb = id + nx;
                    const float d = c->psi[nb] - pc;
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float gn = wy * dd_mob_n_ratio(d, c->cen_y, c->const_mob);
                    const float gp = wy * dd_mob_p_ratio(d, c->cep_y, c->const_mob);
                    num_n += gn * bp * c->n_arr[nb];
                    den_n += gn * bm;
                    num_p += gp * bm * c->p_arr[nb];
                    den_p += gp * bp;
                }
                float r_rate = can * nc + cap * p_c;
                if (has_srh) {
                    float sden = tp * (nc + ni) + tn * (p_c + ni);
                    if (sden > 0.0f) r_rate += 1.0f / sden;
                }
                num_n += rsn * r_rate * ni2;
                den_n += rsn * r_rate * p_c;
                num_p += rsp * r_rate * ni2;
                den_p += rsp * r_rate * nc;
                if (!isfinite(num_n) || !isfinite(den_n) || !(den_n > 0.0f) ||
                    !isfinite(num_p) || !isfinite(den_p) || !(den_p > 0.0f)) {
                    loc |= SEMI_ST_NONFINITE;
                    continue;
                }
                float n_gs = num_n / den_n;
                float p_gs = num_p / den_p;
                float nn = (1.0f - om) * nc + om * n_gs;
                float pp = (1.0f - om) * p_c + om * p_gs;
                if (nn <= 0.0f) nn = n_gs;
                if (pp <= 0.0f) pp = p_gs;
                if (!isfinite(nn) || !isfinite(pp)) {
                    loc |= SEMI_ST_NONFINITE;
                    continue;
                }
                if (nn < 1.0e-30f) nn = 1.0e-30f;
                if (pp < 1.0e-30f) pp = 1.0e-30f;
                c->n_arr[id] = nn;
                c->p_arr[id] = pp;
            }
        }
    }
    if (loc != 0u) st_or_atomic(&c->st, loc);
}

bm_status bm_cpu_semi_drift_diff_f32(
    const float *doping_in, const float *psi_init, const float *n_init,
    const float *p_init, const float *eps_r_in, const uint32_t *bc_mask,
    const float *bc_volt, float *psi_out, float *n_out, float *p_out,
    float *jn_out, float *jp_out, float *term_j_out,
    const bm_semi_dd_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_dd_params_check(params);
    if (st != BM_OK) return st;
    if (doping_in == NULL || psi_out == NULL || n_out == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((bc_mask != NULL && bc_volt == NULL) ||
        (bc_mask == NULL && bc_volt != NULL)) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = params->nx, ny = params->ny;
    const size_t cells = (size_t)nx * (size_t)ny;
    const size_t fb = cells * sizeof(float);
    const semi_ptr_range outs[] = {
        {psi_out, fb},
        {n_out, fb},
        {p_out, fb},
        {jn_out, jn_out != NULL ? fb * 2u : 0u},
        {jp_out, jp_out != NULL ? fb * 2u : 0u},
        {term_j_out, term_j_out != NULL ? 2u * sizeof(float) : 0u},
    };
    const semi_ptr_range ins[] = {
        {doping_in, fb},
        {psi_init, psi_init != NULL ? fb : 0u},
        {n_init, n_init != NULL ? fb : 0u},
        {p_init, p_init != NULL ? fb : 0u},
        {eps_r_in, eps_r_in != NULL ? fb : 0u},
        {bc_mask, bc_mask != NULL ? cells * sizeof(uint32_t) : 0u},
        {bc_volt, bc_volt != NULL ? fb : 0u},
    };
    if (check_ptr_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

    uint32_t vflags = 0u;
    if (!check_finite_f32(doping_in, cells)) vflags |= SEMI_ST_NONFINITE;
    if (psi_init != NULL && !check_finite_f32(psi_init, cells)) {
        vflags |= SEMI_ST_NONFINITE;
    }
    if (n_init != NULL) {
        for (size_t i = 0u; i < cells; i++) {
            float v = n_init[i];
            if (!isfinite(v)) vflags |= SEMI_ST_NONFINITE;
            else if (!(v > 0.0f)) vflags |= SEMI_ST_RANGE;
        }
    }
    if (p_init != NULL) {
        for (size_t i = 0u; i < cells; i++) {
            float v = p_init[i];
            if (!isfinite(v)) vflags |= SEMI_ST_NONFINITE;
            else if (!(v > 0.0f)) vflags |= SEMI_ST_RANGE;
        }
    }
    if (eps_r_in != NULL) {
        for (size_t i = 0u; i < cells; i++) {
            float v = eps_r_in[i];
            if (!isfinite(v)) vflags |= SEMI_ST_NONFINITE;
            else if (!(v > 0.0f)) vflags |= SEMI_ST_RANGE;
        }
    }
    if (bc_mask != NULL) {
        for (size_t i = 0u; i < cells; i++) {
            if (!isfinite(bc_volt[i])) vflags |= SEMI_ST_NONFINITE;
            if (bc_mask[i] > 2u) vflags |= SEMI_ST_RANGE;
        }
    }
    if (vflags != 0u) return flags_to_status(vflags);

    const double vt = params->v_thermal > 0.0f ? (double)params->v_thermal : 0.02585199;
    const double ni = (double)params->ni;
    const double n_scale = params->n_ref > 0.0f ? (double)params->n_ref : ni;
    const double eps_si = params->eps_si > 0.0f ? (double)params->eps_si : 1.03594e-12;
    const double q_chg = params->q_charge > 0.0f ? (double)params->q_charge : SEMI_Q_E;
    const double mu_n0 = (double)params->mu_n0;
    const double mu_p0 = (double)params->mu_p0;
    const double vs_n = params->v_sat_n > 0.0f ? (double)params->v_sat_n : 1.07e7;
    const double vs_p = params->v_sat_p > 0.0f ? (double)params->v_sat_p : 8.37e6;
    const double dx = (double)params->dx;
    const double dy = (double)params->dy;
    const double inv_dx2 = 1.0 / (dx * dx);
    const double inv_dy2 = 1.0 / (dy * dy);
    const double a0 = inv_dx2 > inv_dy2 ? inv_dx2 : inv_dy2;
    const double wx = inv_dx2 / a0;
    const double wy = inv_dy2 / a0;
    const double ni_n = ni / n_scale;
    const double kappa_p = (q_chg * n_scale) / (eps_si * vt * a0);
    const double r_scale_n = 1.0 / (vt * mu_n0 * a0);
    const double r_scale_p = 1.0 / (vt * mu_p0 * a0);
    const double ca_n = (double)params->c_auger_n * n_scale * n_scale;
    const double ca_p = (double)params->c_auger_p * n_scale * n_scale;
    const float omega_p = params->omega_p > 0.0f ? params->omega_p : 1.5f;
    const float omega_c = params->omega_c > 0.0f ? params->omega_c : 1.0f;
    const float damp_max = params->damp_max_vt > 0.0f ? params->damp_max_vt : 2.0f;
    const uint32_t np_sw = params->n_poisson_sweeps > 0u ? params->n_poisson_sweeps : 8u;
    const uint32_t nc_sw = params->n_cont_sweeps > 0u ? params->n_cont_sweeps : 4u;
    const uint32_t const_mob = (params->flags & BM_SEMI_DD_FLAG_CONST_MOB) != 0u ? 1u : 0u;

    const double cen_x = (mu_n0 * vt) / (dx * vs_n);
    const double cen_y = (mu_n0 * vt) / (dy * vs_n);
    const double cep_x = (mu_p0 * vt) / (dx * vs_p);
    const double cep_y = (mu_p0 * vt) / (dy * vs_p);
    const double jn_fx_chk = (q_chg * vt * mu_n0 * n_scale) / dx;
    const double jn_fy_chk = (q_chg * vt * mu_n0 * n_scale) / dy;
    const double jp_fx_chk = (q_chg * vt * mu_p0 * n_scale) / dx;
    const double jp_fy_chk = (q_chg * vt * mu_p0 * n_scale) / dy;

    if (!isfinite(kappa_p) || !isfinite((float)kappa_p) ||
        !isfinite((float)ni_n) || !((float)ni_n > 0.0f) ||
        !isfinite((float)(ni_n * ni_n)) || !((float)(ni_n * ni_n) > 0.0f) ||
        !isfinite((float)r_scale_n) || !isfinite((float)r_scale_p) ||
        !isfinite((float)ca_n) || !isfinite((float)ca_p) ||
        !isfinite((float)cen_x) || !isfinite((float)cen_y) ||
        !isfinite((float)cep_x) || !isfinite((float)cep_y) ||
        !isfinite((float)jn_fx_chk) || !isfinite((float)jn_fy_chk) ||
        !isfinite((float)jp_fx_chk) || !isfinite((float)jp_fy_chk)) {
        return BM_ERR_RANGE;
    }

    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t id = (size_t)y * nx + x;
            const double dop_n = (double)doping_in[id] / n_scale;
            double neq = 0.0, peq = 0.0, pbi = 0.0;
            dd_eq_carriers(dop_n, ni_n, &neq, &peq, &pbi);
            const uint32_t bc = bc_mask != NULL
                                    ? bc_mask[id]
                                    : ((x == 0u || x + 1u == nx) ? 1u : 0u);
            double v_app = 0.0;
            if (bc_mask != NULL) {
                v_app = (double)bc_volt[id];
            } else if (x == 0u) {
                v_app = (double)params->v_left;
            } else if (x + 1u == nx) {
                v_app = (double)params->v_right;
            } else {
                double frac = (double)x / (double)(nx - 1u);
                v_app = (1.0 - frac) * (double)params->v_left +
                        frac * (double)params->v_right;
            }
            if (bc == 1u) {
                psi_out[id] = (float)(pbi + v_app / vt);
                n_out[id] = (float)neq;
                p_out[id] = (float)peq;
            } else if (bc == 2u) {
                psi_out[id] = (float)(v_app / vt);
                n_out[id] = n_init != NULL ? (float)((double)n_init[id] / n_scale) : (float)neq;
                p_out[id] = p_init != NULL ? (float)((double)p_init[id] / n_scale) : (float)peq;
            } else {
                psi_out[id] = psi_init != NULL ? (float)((double)psi_init[id] / vt)
                                               : (float)(pbi + v_app / vt);
                n_out[id] = n_init != NULL ? (float)((double)n_init[id] / n_scale) : (float)neq;
                p_out[id] = p_init != NULL ? (float)((double)p_init[id] / n_scale) : (float)peq;
            }
        }
    }

    dd_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.nx = nx;
    ctx.ny = ny;
    ctx.const_mob = const_mob;
    ctx.has_eps = eps_r_in != NULL ? 1u : 0u;
    ctx.has_bc = bc_mask != NULL ? 1u : 0u;
    ctx.wx = (float)wx;
    ctx.wy = (float)wy;
    ctx.kappa_p = (float)kappa_p;
    ctx.omega_p = omega_p;
    ctx.omega_c = omega_c;
    ctx.damp_max = damp_max;
    ctx.ni_n = (float)ni_n;
    ctx.ni2_n = (float)(ni_n * ni_n);
    ctx.n_scale = (float)n_scale;
    ctx.cen_x = (float)((mu_n0 * vt) / (dx * vs_n));
    ctx.cen_y = (float)((mu_n0 * vt) / (dy * vs_n));
    ctx.cep_x = (float)((mu_p0 * vt) / (dx * vs_p));
    ctx.cep_y = (float)((mu_p0 * vt) / (dy * vs_p));
    ctx.tau_n = params->tau_n;
    ctx.tau_p = params->tau_p;
    ctx.ca_n = (float)ca_n;
    ctx.ca_p = (float)ca_p;
    ctx.r_scale_n = (float)r_scale_n;
    ctx.r_scale_p = (float)r_scale_p;
    ctx.doping = doping_in;
    ctx.eps_r = eps_r_in;
    ctx.bc_mask = bc_mask;
    ctx.psi = psi_out;
    ctx.n_arr = n_out;
    ctx.p_arr = p_out;

    const uint32_t parts = resolve_threads(params->threads, ny, 4u);
    for (uint32_t g = 0u; g < params->n_gummel; g++) {
        for (uint32_t s = 0u; s < np_sw; s++) {
            for (uint32_t col = 0u; col < 2u; col++) {
                ctx.color = col;
                dd_rb_job job = {&ctx, parts, 1};
                bm_sme_pool_run(dd_rb_part, &job, parts);
            }
        }
        for (uint32_t s = 0u; s < nc_sw; s++) {
            for (uint32_t col = 0u; col < 2u; col++) {
                ctx.color = col;
                dd_rb_job job = {&ctx, parts, 0};
                bm_sme_pool_run(dd_rb_part, &job, parts);
            }
        }
        uint32_t cur_st = atomic_load_explicit(&ctx.st, memory_order_relaxed);
        if (cur_st != 0u) return flags_to_status(cur_st);
    }

    const double jn_fx = (q_chg * vt * mu_n0 * n_scale) / dx;
    const double jn_fy = (q_chg * vt * mu_n0 * n_scale) / dy;
    const double jp_fx = (q_chg * vt * mu_p0 * n_scale) / dx;
    const double jp_fy = (q_chg * vt * mu_p0 * n_scale) / dy;
    double j_left_sum = 0.0, j_right_sum = 0.0;

    if (jn_out != NULL || jp_out != NULL || term_j_out != NULL || info != NULL) {
        for (uint32_t y = 0u; y < ny; y++) {
            const size_t row = (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                const size_t id = row + x;
                const float pc = psi_out[id];
                const float nc = n_out[id];
                const float p_c = p_out[id];
                float jnx = 0.0f, jny = 0.0f, jpx = 0.0f, jpy = 0.0f;
                int cnt_x = 0, cnt_y = 0;
                if (x + 1u < nx) {
                    const float d = psi_out[id + 1u] - pc;
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float mn = dd_mob_n_ratio(d, ctx.cen_x, const_mob);
                    const float mp = dd_mob_p_ratio(d, ctx.cep_x, const_mob);
                    float fx_n = (float)jn_fx * mn * (bp * n_out[id + 1u] - bm * nc);
                    float fx_p = -(float)jp_fx * mp * (bm * p_out[id + 1u] - bp * p_c);
                    jnx += fx_n;
                    jpx += fx_p;
                    cnt_x++;
                    if (x == 0u) j_left_sum += ((double)fx_n + (double)fx_p) * dy;
                }
                if (x > 0u) {
                    const float d = pc - psi_out[id - 1u];
                    const float bp = semi_bernoulli_f32(d);
                    const float bm = semi_bernoulli_f32(-d);
                    const float mn = dd_mob_n_ratio(d, ctx.cen_x, const_mob);
                    const float mp = dd_mob_p_ratio(d, ctx.cep_x, const_mob);
                    float fx_n = (float)jn_fx * mn * (bp * nc - bm * n_out[id - 1u]);
                    float fx_p = -(float)jp_fx * mp * (bm * p_c - bp * p_out[id - 1u]);
                    jnx += fx_n;
                    jpx += fx_p;
                    cnt_x++;
                    if (x + 1u == nx) {
                        j_right_sum += ((double)fx_n + (double)fx_p) * dy;
                    }
                }
                if (cnt_x == 2) {
                    jnx *= 0.5f;
                    jpx *= 0.5f;
                }
                if (jn_out != NULL || jp_out != NULL) {
                    if (y + 1u < ny) {
                        const float d = psi_out[id + nx] - pc;
                        const float bp = semi_bernoulli_f32(d);
                        const float bm = semi_bernoulli_f32(-d);
                        const float mn = dd_mob_n_ratio(d, ctx.cen_y, const_mob);
                        const float mp = dd_mob_p_ratio(d, ctx.cep_y, const_mob);
                        jny += (float)jn_fy * mn * (bp * n_out[id + nx] - bm * nc);
                        jpy += -(float)jp_fy * mp * (bm * p_out[id + nx] - bp * p_c);
                        cnt_y++;
                    }
                    if (y > 0u) {
                        const float d = pc - psi_out[id - nx];
                        const float bp = semi_bernoulli_f32(d);
                        const float bm = semi_bernoulli_f32(-d);
                        const float mn = dd_mob_n_ratio(d, ctx.cen_y, const_mob);
                        const float mp = dd_mob_p_ratio(d, ctx.cep_y, const_mob);
                        jny += (float)jn_fy * mn * (bp * nc - bm * n_out[id - nx]);
                        jpy += -(float)jp_fy * mp * (bm * p_c - bp * p_out[id - nx]);
                        cnt_y++;
                    }
                    if (cnt_y == 2) {
                        jny *= 0.5f;
                        jpy *= 0.5f;
                    }
                    if (jn_out != NULL) {
                        jn_out[id * 2u + 0u] = jnx;
                        jn_out[id * 2u + 1u] = jny;
                    }
                    if (jp_out != NULL) {
                        jp_out[id * 2u + 0u] = jpx;
                        jp_out[id * 2u + 1u] = jpy;
                    }
                }
            }
        }
    }

    const float vtf = (float)vt;
    const float nsf = (float)n_scale;
    for (size_t i = 0u; i < cells; i++) {
        psi_out[i] *= vtf;
        n_out[i] *= nsf;
        p_out[i] *= nsf;
        if (!isfinite(psi_out[i]) || !isfinite(n_out[i]) || !isfinite(p_out[i])) {
            return BM_ERR_NONFINITE;
        }
    }
    if (term_j_out != NULL) {
        term_j_out[0] = (float)j_left_sum;
        term_j_out[1] = (float)j_right_sum;
        if (!isfinite(term_j_out[0]) || !isfinite(term_j_out[1])) {
            return BM_ERR_NONFINITE;
        }
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(psi_out, cells, &sc, &ss, &pk);
        info->cpu_items = (uint32_t)cells;
        info->iters_used = params->n_gummel;
        info->total_value = j_right_sum;
        info->aux_value = j_left_sum;
        info->output_rms = (cells > 0u && sc > 0.0) ? sc * sqrt(ss / (double)cells) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Self-Consistent 1D Schrodinger-Poisson (CPU Double)
// ---------------------------------------------------------------------------

static inline double sp_softplus_d(double x)
{
    if (x > 35.0) return x;
    if (x < -35.0) return exp(x);
    return x > 0.0 ? (x + log1p(exp(-x))) : log1p(exp(x));
}

static uint32_t sp_sturm_count_d(const double *d_tilde, uint32_t nz, double lam)
{
    uint32_t cnt = 0u;
    double q = d_tilde[0] - lam;
    if (q < 0.0) cnt++;
    for (uint32_t j = 1u; j < nz; j++) {
        if (fabs(q) < 1.0e-30) q = (q < 0.0) ? -1.0e-30 : 1.0e-30;
        q = (d_tilde[j] - lam) - 1.0 / q;
        if (q < 0.0) cnt++;
    }
    return cnt;
}

static void sp_tri_lu_factor_d(const double *d_tilde, uint32_t nz, double lam,
                               double *ud, double *u1, double *u2, double *lm,
                               uint8_t *piv)
{
    double a_diag = d_tilde[0] - lam;
    double a_sup = -1.0;
    for (uint32_t j = 0u; j + 1u < nz; j++) {
        const double b_sub = -1.0;
        const double b_diag = d_tilde[j + 1u] - lam;
        const double b_sup = (j + 2u < nz) ? -1.0 : 0.0;
        if (fabs(a_diag) >= 1.0) {
            piv[j] = 0u;
            double d0 = fabs(a_diag) < 1.0e-14 ? (a_diag < 0.0 ? -1.0e-14 : 1.0e-14)
                                               : a_diag;
            double m = b_sub / d0;
            ud[j] = d0;
            u1[j] = a_sup;
            u2[j] = 0.0;
            lm[j] = m;
            a_diag = b_diag - m * a_sup;
            a_sup = b_sup;
        } else {
            piv[j] = 1u;
            double m = a_diag / b_sub;
            ud[j] = b_sub;
            u1[j] = b_diag;
            u2[j] = b_sup;
            lm[j] = m;
            a_diag = a_sup - m * b_diag;
            a_sup = -m * b_sup;
        }
    }
    ud[nz - 1u] = fabs(a_diag) < 1.0e-14 ? (a_diag < 0.0 ? -1.0e-14 : 1.0e-14) : a_diag;
    u1[nz - 1u] = 0.0;
    u2[nz - 1u] = 0.0;
    lm[nz - 1u] = 0.0;
    piv[nz - 1u] = 0u;
}

static void sp_tri_lu_solve_d(uint32_t nz, const double *ud, const double *u1,
                              const double *u2, const double *lm,
                              const uint8_t *piv, double *x)
{
    for (uint32_t j = 0u; j + 1u < nz; j++) {
        if (piv[j] != 0u) {
            double t = x[j];
            x[j] = x[j + 1u];
            x[j + 1u] = t;
        }
        x[j + 1u] -= lm[j] * x[j];
    }
    for (int j = (int)nz - 1; j >= 0; j--) {
        double s = x[j];
        if ((uint32_t)j + 1u < nz) s -= u1[j] * x[j + 1];
        if ((uint32_t)j + 2u < nz) s -= u2[j] * x[j + 2];
        x[j] = s / ud[j];
    }
}

typedef struct sp_range_ctx {
    const float *v0_in;
    const float *doping_in;
    const float *bc_psi_in;
    float *eigvals_out;
    float *eigvecs_out;
    float *psi_out;
    float *density_out;
    float *subband_n_out;
    float *res_out;
    const bm_semi_sp_params *p;
    uint32_t b0, b1, parts;
    _Atomic uint32_t st;
    _Atomic uint32_t max_it;
    double part_tot[BM_SEMI_MAX_THREADS];
    double part_sc[BM_SEMI_MAX_THREADS];
    double part_ss[BM_SEMI_MAX_THREADS];
    double part_pk[BM_SEMI_MAX_THREADS];
} sp_range_ctx;

static void sp_range_part(void *arg, uint32_t tid)
{
    sp_range_ctx *c = (sp_range_ctx *)arg;
    const bm_semi_sp_params *p = c->p;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t lo = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->parts);
    const uint32_t hi = c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->parts);
    const uint32_t nz = p->nz;
    const uint32_t K = p->n_subbands;
    const double dz_nm = (double)p->dz_nm;
    const double dz_cm = dz_nm * 1.0e-7;
    const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)p->m_eff * dz_nm * dz_nm);
    const double inv_t0 = 1.0 / t0;
    const double m_dos = p->m_dos > 0.0f ? (double)p->m_dos : (double)p->m_eff;
    const double g_val = p->g_valley > 0.0f ? (double)p->g_valley : 1.0;
    const double eps_r = p->eps_r > 0.0f ? (double)p->eps_r : 11.7;
    const double temp_k = p->temp_k > 0.0f ? (double)p->temp_k : 300.0;
    const double kbt = SEMI_KB_EV * temp_k;
    const double ef = (double)p->e_fermi_ev;
    const double alpha = p->mix_alpha > 0.0f ? (double)p->mix_alpha : 0.35;
    const double tol = p->tol_ev > 0.0f ? (double)p->tol_ev : 1.0e-6;
    const double n2d_pref = g_val * m_dos * SEMI_DOS2D_CM2_EV * kbt;
    const double pois_c = (SEMI_Q_E * dz_cm * dz_cm) / (SEMI_EPS0_CM * eps_r);
    const uint32_t max_it = p->n_iters == 0u ? 1u : p->n_iters;

    double psi[BM_SEMI_SP_MAX_NZ];
    double psi_new[BM_SEMI_SP_MAX_NZ];
    double d_tilde[BM_SEMI_SP_MAX_NZ];
    double dens[BM_SEMI_SP_MAX_NZ];
    double eigs[BM_SEMI_SP_MAX_SUBBANDS];
    double eigs_ev[BM_SEMI_SP_MAX_SUBBANDS];
    double nk[BM_SEMI_SP_MAX_SUBBANDS];
    double vecs[BM_SEMI_SP_MAX_SUBBANDS * BM_SEMI_SP_MAX_NZ];
    double ud[BM_SEMI_SP_MAX_NZ], u1[BM_SEMI_SP_MAX_NZ], u2[BM_SEMI_SP_MAX_NZ];
    double lm[BM_SEMI_SP_MAX_NZ], work[BM_SEMI_SP_MAX_NZ];
    uint8_t piv[BM_SEMI_SP_MAX_NZ];

    double tot_acc = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t loc_st = 0u, loc_it = 0u;

    for (uint32_t b = lo; b < hi; b++) {
        const float *v0 = c->v0_in + (size_t)b * nz;
        const float *dop = c->doping_in != NULL ? (c->doping_in + (size_t)b * nz) : NULL;
        const double psi_0 = c->bc_psi_in != NULL ? (double)c->bc_psi_in[b * 2u + 0u] : 0.0;
        const double psi_l = c->bc_psi_in != NULL ? (double)c->bc_psi_in[b * 2u + 1u] : 0.0;

        uint32_t b_bad = 0u;
        for (uint32_t j = 0u; j < nz; j++) {
            if (!isfinite(v0[j])) b_bad |= SEMI_ST_NONFINITE;
            if (dop != NULL && !isfinite(dop[j])) b_bad |= SEMI_ST_NONFINITE;
        }
        if (!isfinite(psi_0) || !isfinite(psi_l)) b_bad |= SEMI_ST_NONFINITE;
        if (b_bad != 0u) {
            loc_st |= b_bad;
            continue;
        }

        for (uint32_t j = 0u; j < nz; j++) {
            double frac = (double)(j + 1u) / (double)(nz + 1u);
            psi[j] = (1.0 - frac) * psi_0 + frac * psi_l;
            dens[j] = 0.0;
        }

        uint32_t used_it = 0u;
        double final_res = 0.0;
        int failed = 0;

        for (uint32_t it = 0u; it < max_it; it++) {
            used_it = it + 1u;
            double vmin = (double)v0[0] - psi[0];
            double vmax = vmin;
            for (uint32_t j = 1u; j < nz; j++) {
                double ve = (double)v0[j] - psi[j];
                if (ve < vmin) vmin = ve;
                if (ve > vmax) vmax = ve;
            }
            for (uint32_t j = 0u; j < nz; j++) {
                d_tilde[j] = 2.0 + (((double)v0[j] - psi[j]) - vmin) * inv_t0;
            }
            const double g_lo = -1.0e-3;
            const double g_hi = 4.0 + (vmax - vmin) * inv_t0 + 1.0e-3;

            for (uint32_t k = 0u; k < K; k++) {
                double blo = (k > 0u) ? eigs[k - 1u] : g_lo;
                double bhi = g_hi;
                for (int bs = 0; bs < 48; bs++) {
                    double mid = 0.5 * (blo + bhi);
                    if (sp_sturm_count_d(d_tilde, nz, mid) <= k) blo = mid;
                    else bhi = mid;
                }
                double lam = 0.5 * (blo + bhi);
                sp_tri_lu_factor_d(d_tilde, nz, lam, ud, u1, u2, lm, piv);
                for (uint32_t j = 0u; j < nz; j++) {
                    double ang1 = (SEMI_PI * (double)(k + 1u) * (double)(j + 1u)) /
                                  (double)(nz + 1u);
                    double ang2 = (SEMI_PI * (double)(k + 2u) * (double)(j + 1u)) /
                                  (double)(nz + 1u);
                    work[j] = sin(ang1) + 0.1 * cos(ang2);
                }
                for (int inv_s = 0; inv_s < 3; inv_s++) {
                    sp_tri_lu_solve_d(nz, ud, u1, u2, lm, piv, work);
                    for (uint32_t prev = 0u; prev < k; prev++) {
                        const double *vp = vecs + (size_t)prev * nz;
                        double dot = 0.0;
                        for (uint32_t j = 0u; j < nz; j++) dot += work[j] * vp[j];
                        for (uint32_t j = 0u; j < nz; j++) work[j] -= dot * vp[j];
                    }
                    double nrm2 = 0.0;
                    for (uint32_t j = 0u; j < nz; j++) nrm2 += work[j] * work[j];
                    double inv_n = nrm2 > 0.0 ? 1.0 / sqrt(nrm2) : 0.0;
                    for (uint32_t j = 0u; j < nz; j++) work[j] *= inv_n;
                }
                double amax = 0.0;
                for (uint32_t j = 0u; j < nz; j++) {
                    double av = fabs(work[j]);
                    if (av > amax) amax = av;
                }
                double sgn = 1.0;
                for (uint32_t j = 0u; j < nz; j++) {
                    if (fabs(work[j]) >= 0.5 * amax) {
                        sgn = (work[j] < 0.0) ? -1.0 : 1.0;
                        break;
                    }
                }
                double *vk = vecs + (size_t)k * nz;
                for (uint32_t j = 0u; j < nz; j++) vk[j] = work[j] * sgn;
                double rq = 0.0;
                for (uint32_t j = 0u; j < nz; j++) {
                    double hv = d_tilde[j] * vk[j];
                    if (j > 0u) hv -= vk[j - 1u];
                    if (j + 1u < nz) hv -= vk[j + 1u];
                    rq += vk[j] * hv;
                }
                eigs[k] = rq;
                eigs_ev[k] = vmin + t0 * rq;
            }

            for (uint32_t j = 0u; j < nz; j++) dens[j] = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                const double x_fd = (ef - eigs_ev[k]) / kbt;
                const double n_sh = n2d_pref * sp_softplus_d(x_fd);
                nk[k] = n_sh;
                const double fac = n_sh / dz_cm;
                const double *vk = vecs + (size_t)k * nz;
                for (uint32_t j = 0u; j < nz; j++) dens[j] += fac * vk[j] * vk[j];
            }

            if (p->n_iters == 0u) {
                final_res = 0.0;
                break;
            }

            for (uint32_t j = 0u; j < nz; j++) {
                double nd = dop != NULL ? (double)dop[j] : 0.0;
                double rhs = pois_c * (nd - dens[j]);
                if (j == 0u) rhs += psi_0;
                if (j + 1u == nz) rhs += psi_l;
                double prev = (j > 0u) ? psi_new[j - 1u] : 0.0;
                psi_new[j] = ((double)(j + 1u) * (rhs + prev)) / (double)(j + 2u);
            }
            for (int j = (int)nz - 2; j >= 0; j--) {
                psi_new[j] += ((double)(j + 1) / (double)(j + 2)) * psi_new[j + 1];
            }

            double max_d = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                double diff = psi_new[j] - psi[j];
                if (!isfinite(diff)) {
                    failed = 1;
                    break;
                }
                double ad = fabs(diff);
                if (ad > max_d) max_d = ad;
                psi[j] += alpha * diff;
            }
            if (failed) break;
            final_res = max_d;
            if (max_d <= tol) break;
        }

        if (failed) {
            loc_st |= SEMI_ST_NONFINITE;
            continue;
        }
        if (used_it > loc_it) loc_it = used_it;

        float *eo = c->eigvals_out + (size_t)b * K;
        float *vo = c->eigvecs_out + (size_t)b * K * nz;
        float *po = c->psi_out + (size_t)b * nz;
        float *no = c->density_out + (size_t)b * nz;
        float *sn = c->subband_n_out != NULL ? (c->subband_n_out + (size_t)b * K) : NULL;

        for (uint32_t k = 0u; k < K; k++) {
            float ev = (float)eigs_ev[k];
            if (!isfinite(ev)) loc_st |= SEMI_ST_NONFINITE;
            eo[k] = ev;
            double av = fabs((double)ev);
            if (av > pk) pk = av;
            ssq_add_d(&sc, &ss, (double)ev);
            tot_acc += nk[k];
            if (sn != NULL) {
                float nkf = (float)nk[k];
                if (!isfinite(nkf)) loc_st |= SEMI_ST_NONFINITE;
                sn[k] = nkf;
            }
            const double *vk = vecs + (size_t)k * nz;
            for (uint32_t j = 0u; j < nz; j++) {
                vo[(size_t)k * nz + j] = (float)vk[j];
            }
        }
        for (uint32_t j = 0u; j < nz; j++) {
            float pf = (float)psi[j];
            float df = (float)dens[j];
            if (!isfinite(pf) || !isfinite(df)) loc_st |= SEMI_ST_NONFINITE;
            po[j] = pf;
            no[j] = df;
        }
        if (c->res_out != NULL) c->res_out[b] = (float)final_res;
    }

    if (loc_st != 0u) st_or_atomic(&c->st, loc_st);
    uint32_t prev = atomic_load_explicit(&c->max_it, memory_order_relaxed);
    while (loc_it > prev &&
           !atomic_compare_exchange_weak_explicit(&c->max_it, &prev, loc_it,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed)) {
    }
    c->part_tot[tid] = tot_acc;
    c->part_sc[tid] = sc;
    c->part_ss[tid] = ss;
    c->part_pk[tid] = pk;
}

SEMI_HIDDEN bm_status bm_semi_cpu_sp_range(
    const float *v0_in, const float *doping_in, const float *bc_psi_in,
    float *eigvals_out, float *eigvecs_out, float *psi_out, float *density_out,
    float *subband_n_out, float *res_out, const bm_semi_sp_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, uint32_t *iters_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    {
        const double dz_nm = (double)params->dz_nm;
        const double dz_cm = dz_nm * 1.0e-7;
        const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)params->m_eff * dz_nm * dz_nm);
        const double m_dos = params->m_dos > 0.0f ? (double)params->m_dos : (double)params->m_eff;
        const double g_val = params->g_valley > 0.0f ? (double)params->g_valley : 1.0;
        const double eps_r = params->eps_r > 0.0f ? (double)params->eps_r : 11.7;
        const double temp_k = params->temp_k > 0.0f ? (double)params->temp_k : 300.0;
        const double kbt = SEMI_KB_EV * temp_k;
        const double n2d_pref = g_val * m_dos * SEMI_DOS2D_CM2_EV * kbt;
        const double pois_c = (SEMI_Q_E * dz_cm * dz_cm) / (SEMI_EPS0_CM * eps_r);
        if (!isfinite((float)t0) || !((float)t0 > 0.0f) ||
            !isfinite((float)(1.0 / t0)) || !((float)(1.0 / t0) > 0.0f) ||
            !isfinite((float)kbt) || !((float)kbt > 0.0f) ||
            !isfinite((float)dz_cm) || !((float)dz_cm > 0.0f) ||
            !isfinite((float)n2d_pref) || !isfinite((float)pois_c)) {
            return BM_ERR_RANGE;
        }
    }
    if (b1 <= b0) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (iters_out != NULL) *iters_out = 0u;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    const uint32_t count = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, count, 1u);
    sp_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.v0_in = v0_in;
    ctx.doping_in = doping_in;
    ctx.bc_psi_in = bc_psi_in;
    ctx.eigvals_out = eigvals_out;
    ctx.eigvecs_out = eigvecs_out;
    ctx.psi_out = psi_out;
    ctx.density_out = density_out;
    ctx.subband_n_out = subband_n_out;
    ctx.res_out = res_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;

    bm_sme_pool_run(sp_range_part, &ctx, parts);
    uint32_t f = atomic_load_explicit(&ctx.st, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        tot += ctx.part_tot[i];
        ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (iters_out != NULL) *iters_out = atomic_load_explicit(&ctx.max_it, memory_order_relaxed);
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_semi_schrodinger_poisson_f32(
    const float *v0_in, const float *doping_in, const float *bc_psi_in,
    float *eigvals_out, float *eigvecs_out, float *psi_out, float *density_out,
    float *subband_n_out, float *res_out, const bm_semi_sp_params *params,
    bm_semi_info *info)
{
    bm_status st = bm_semi_sp_params_check(params);
    if (st != BM_OK) return st;
    if (v0_in == NULL || eigvals_out == NULL || eigvecs_out == NULL ||
        psi_out == NULL || density_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, nz = params->nz, K = params->n_subbands;
    const semi_ptr_range outs[] = {
        {eigvals_out, B * K * sizeof(float)},
        {eigvecs_out, B * K * nz * sizeof(float)},
        {psi_out, B * nz * sizeof(float)},
        {density_out, B * nz * sizeof(float)},
        {subband_n_out, subband_n_out != NULL ? B * K * sizeof(float) : 0u},
        {res_out, res_out != NULL ? B * sizeof(float) : 0u},
    };
    const semi_ptr_range ins[] = {
        {v0_in, B * nz * sizeof(float)},
        {doping_in, doping_in != NULL ? B * nz * sizeof(float) : 0u},
        {bc_psi_in, bc_psi_in != NULL ? B * 2u * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t iters = 0u;
    st = bm_semi_cpu_sp_range(v0_in, doping_in, bc_psi_in, eigvals_out,
                              eigvecs_out, psi_out, density_out, subband_n_out,
                              res_out, params, 0u, params->batch, &tot, &iters,
                              &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iters_used = iters;
        info->total_value = tot;
        info->output_rms = (B * K > 0u && sc > 0.0) ? sc * sqrt(ss / (double)(B * K)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched NEGF Ballistic Quantum Transport via RGF (CPU Double)
// ---------------------------------------------------------------------------

typedef struct semi_c64 {
    double re;
    double im;
} semi_c64;

static inline semi_c64 c64_inv(double ar, double ai)
{
    double far = fabs(ar), fai = fabs(ai);
    if (far >= fai) {
        if (far == 0.0) return (semi_c64){0.0, 0.0};
        double r = ai / ar;
        double den = ar + ai * r;
        return (semi_c64){1.0 / den, -r / den};
    } else {
        double r = ar / ai;
        double den = ai + ar * r;
        return (semi_c64){r / den, -1.0 / den};
    }
}

static inline semi_c64 c64_div(double nr, double ni, double dr, double di)
{
    double fdr = fabs(dr), fdi = fabs(di);
    if (fdr >= fdi) {
        if (fdr == 0.0) return (semi_c64){0.0, 0.0};
        double r = di / dr;
        double den = dr + di * r;
        return (semi_c64){(nr + ni * r) / den, (ni - nr * r) / den};
    } else {
        double r = dr / di;
        double den = di + dr * r;
        return (semi_c64){(nr * r + ni) / den, (ni * r - nr) / den};
    }
}

// Dimensionless retarded lead self-energy sigma_t = Sigma / t0 solving
// sigma_t^2 - delta_t * sigma_t + 1 = 0 with Im(sigma_t) <= 0 and |sigma_t| <= 1.
static inline semi_c64 negf_lead_sigma_t_d(double dr, double di)
{
    if (di == 0.0) {
        if (fabs(dr) < 2.0) {
            return (semi_c64){0.5 * dr, -0.5 * sqrt(4.0 - dr * dr)};
        }
        double s = sqrt(dr * dr - 4.0);
        if (dr >= 0.0) return (semi_c64){2.0 / (dr + s), 0.0};
        return (semi_c64){-2.0 / (-dr + s), 0.0};
    }
    // Complex sqrt of D = delta^2 - 4
    double D_re = dr * dr - di * di - 4.0;
    double D_im = 2.0 * dr * di;
    double rad = hypot(D_re, D_im);
    double sr, si;
    if (D_re >= 0.0) {
        sr = sqrt(0.5 * (rad + D_re));
        si = (sr > 0.0) ? (0.5 * D_im / sr) : 0.0;
    } else {
        si = (D_im >= 0.0 ? 1.0 : -1.0) * sqrt(0.5 * (rad - D_re));
        sr = (fabs(si) > 0.0) ? (0.5 * D_im / si) : 0.0;
    }
    // Pick root z_big = delta +/- s with larger magnitude (zero cancellation)
    double p_re = dr + sr, p_im = di + si;
    double m_re = dr - sr, m_im = di - si;
    double p2 = p_re * p_re + p_im * p_im;
    double m2 = m_re * m_re + m_im * m_im;
    semi_c64 sig = (p2 >= m2) ? c64_div(2.0, 0.0, p_re, p_im)
                              : c64_div(2.0, 0.0, m_re, m_im);
    if (sig.im > 0.0) sig.im = -sig.im;
    return sig;
}

static inline double negf_fermi_d(double e_ev, double mu_ev, double inv_kbt)
{
    double x = (e_ev - mu_ev) * inv_kbt;
    if (x > 40.0) return 0.0;
    if (x < -40.0) return 1.0;
    return 1.0 / (1.0 + exp(x));
}

typedef struct negf_range_ctx {
    const float *u_in;
    const float *e_grid;
    const float *e_weights;
    const float *mu_lr;
    float *trans_out;
    float *ldos_out;
    float *density_out;
    float *current_out;
    const bm_semi_negf_params *p;
    uint32_t b0, b1, parts;
    _Atomic uint32_t st;
    double part_tot[BM_SEMI_MAX_THREADS];
    double part_sc[BM_SEMI_MAX_THREADS];
    double part_ss[BM_SEMI_MAX_THREADS];
    double part_pk[BM_SEMI_MAX_THREADS];
} negf_range_ctx;

static void negf_range_part(void *arg, uint32_t tid)
{
    negf_range_ctx *c = (negf_range_ctx *)arg;
    const bm_semi_negf_params *p = c->p;
    const uint32_t total = c->b1 - c->b0;
    const uint32_t lo = c->b0 + (uint32_t)(((uint64_t)total * tid) / c->parts);
    const uint32_t hi = c->b0 + (uint32_t)(((uint64_t)total * (tid + 1u)) / c->parts);
    const uint32_t ne = p->n_e;
    const uint32_t nz = p->nz;
    const double dz_nm = (double)p->dz_nm;
    const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)p->m_eff * dz_nm * dz_nm);
    const double inv_t0 = 1.0 / t0;
    const double temp_k = p->temp_k > 0.0f ? (double)p->temp_k : 300.0;
    const double inv_kbt = 1.0 / (SEMI_KB_EV * temp_k);
    const double eta_t = (double)p->eta_ev * inv_t0;
    const double g_spin = p->g_spin > 0.0f ? (double)p->g_spin : 2.0;
    const double i_pref = g_spin * SEMI_Q2_OVER_H_EV;
    const double n_pref = g_spin / (SEMI_TWO_PI * dz_nm * t0);
    const double ldos_pref = 1.0 / (SEMI_PI * t0);

    semi_c64 gL[BM_SEMI_NEGF_MAX_NZ];
    semi_c64 gR[BM_SEMI_NEGF_MAX_NZ];
    double dens_acc[BM_SEMI_NEGF_MAX_NZ];
    double u_t[BM_SEMI_NEGF_MAX_NZ];

    double tot_i = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t loc_st = 0u;

    for (uint32_t b = lo; b < hi; b++) {
        const float *ub = c->u_in + (size_t)b * nz;
        const double mu_l = (double)c->mu_lr[b * 2u + 0u];
        const double mu_r = (double)c->mu_lr[b * 2u + 1u];
        uint32_t bad = 0u;
        for (uint32_t j = 0u; j < nz; j++) {
            if (!isfinite(ub[j])) bad |= SEMI_ST_NONFINITE;
            else u_t[j] = (double)ub[j] * inv_t0;
        }
        if (!isfinite(mu_l) || !isfinite(mu_r)) bad |= SEMI_ST_NONFINITE;
        if (bad != 0u) {
            loc_st |= bad;
            continue;
        }

        for (uint32_t j = 0u; j < nz; j++) dens_acc[j] = 0.0;
        double curr_b = 0.0;
        float *to = c->trans_out + (size_t)b * ne;
        float *lo_b = c->ldos_out != NULL ? (c->ldos_out + (size_t)b * ne * nz) : NULL;

        for (uint32_t m = 0u; m < ne; m++) {
            const double ev = (double)c->e_grid[m];
            double w_e = 1.0;
            if (c->e_weights != NULL) {
                w_e = (double)c->e_weights[m];
            } else if (ne >= 2u) {
                if (m == 0u) w_e = 0.5 * fabs((double)c->e_grid[1] - ev);
                else if (m + 1u == ne) w_e = 0.5 * fabs(ev - (double)c->e_grid[m - 1u]);
                else w_e = 0.5 * fabs((double)c->e_grid[m + 1u] - (double)c->e_grid[m - 1u]);
            }
            const double et = ev * inv_t0;
            const double d_l = et - u_t[0] - 2.0;
            const double d_r = et - u_t[nz - 1u] - 2.0;
            const semi_c64 sig_l = negf_lead_sigma_t_d(d_l, eta_t);
            const semi_c64 sig_r = negf_lead_sigma_t_d(d_r, eta_t);
            const double gam_l = -2.0 * sig_l.im > 0.0 ? -2.0 * sig_l.im : 0.0;
            const double gam_r = -2.0 * sig_r.im > 0.0 ? -2.0 * sig_r.im : 0.0;

            // Forward sweep for gL
            double log_prod = 0.0;
            for (uint32_t j = 0u; j < nz; j++) {
                double ar = et - u_t[j] - 2.0;
                double ai = eta_t;
                if (j == 0u) {
                    ar -= sig_l.re;
                    ai -= sig_l.im;
                }
                if (j + 1u == nz) {
                    ar -= sig_r.re;
                    ai -= sig_r.im;
                }
                if (j > 0u) {
                    ar -= gL[j - 1u].re;
                    ai -= gL[j - 1u].im;
                }
                gL[j] = c64_inv(ar, ai);
                double mag2 = gL[j].re * gL[j].re + gL[j].im * gL[j].im;
                log_prod += (mag2 > 0.0) ? log(mag2) : -700.0;
            }
            double trans_m = 0.0;
            if (gam_l > 0.0 && gam_r > 0.0 && log_prod > -700.0) {
                trans_m = gam_l * gam_r * exp(log_prod);
            }
            if (!isfinite(trans_m)) loc_st |= SEMI_ST_NONFINITE;
            to[m] = (float)trans_m;
            double at = fabs(trans_m);
            if (at > pk) pk = at;
            ssq_add_d(&sc, &ss, trans_m);

            const double fl = negf_fermi_d(ev, mu_l, inv_kbt);
            const double fr = negf_fermi_d(ev, mu_r, inv_kbt);
            curr_b += w_e * trans_m * (fl - fr);

            // Backward sweep for gR, full diagonal G^R_{j,j}, and A_R(j)
            double log_gr_r = 0.0;
            for (int j = (int)nz - 1; j >= 0; j--) {
                const uint32_t uj = (uint32_t)j;
                double ar0 = et - u_t[uj] - 2.0;
                double ai0 = eta_t;
                if (uj == 0u) {
                    ar0 -= sig_l.re;
                    ai0 -= sig_l.im;
                }
                if (uj + 1u == nz) {
                    ar0 -= sig_r.re;
                    ai0 -= sig_r.im;
                }
                double ar_r = ar0, ai_r = ai0;
                if (uj + 1u < nz) {
                    ar_r -= gR[uj + 1u].re;
                    ai_r -= gR[uj + 1u].im;
                }
                gR[uj] = c64_inv(ar_r, ai_r);

                if (lo_b != NULL) {
                    double dr = ar_r, di = ai_r;
                    if (uj > 0u) {
                        dr -= gL[uj - 1u].re;
                        di -= gL[uj - 1u].im;
                    }
                    semi_c64 gjj = c64_inv(dr, di);
                    double ld = -ldos_pref * gjj.im;
                    lo_b[(size_t)m * nz + uj] = (float)(ld > 0.0 ? ld : 0.0);
                }

                if (uj + 1u == nz) {
                    double m2 = gL[uj].re * gL[uj].re + gL[uj].im * gL[uj].im;
                    log_gr_r = (m2 > 0.0) ? log(m2) : -700.0;
                } else {
                    double m2 = gL[uj].re * gL[uj].re + gL[uj].im * gL[uj].im;
                    log_gr_r += (m2 > 0.0) ? log(m2) : -700.0;
                }
                if (gam_r > 0.0 && fr > 0.0 && log_gr_r > -700.0) {
                    dens_acc[uj] += w_e * fr * gam_r * exp(log_gr_r);
                }
            }

            // Forward sweep for A_L(j) = gam_l * |G^R_{j,0}|^2 using gR
            if (gam_l > 0.0 && fl > 0.0) {
                double m2_0 = gR[0].re * gR[0].re + gR[0].im * gR[0].im;
                double log_gr_l = (m2_0 > 0.0) ? log(m2_0) : -700.0;
                if (log_gr_l > -700.0) {
                    dens_acc[0] += w_e * fl * gam_l * exp(log_gr_l);
                }
                for (uint32_t j = 1u; j < nz; j++) {
                    double m2 = gR[j].re * gR[j].re + gR[j].im * gR[j].im;
                    log_gr_l += (m2 > 0.0) ? log(m2) : -700.0;
                    if (log_gr_l > -700.0) {
                        dens_acc[j] += w_e * fl * gam_l * exp(log_gr_l);
                    }
                }
            }
        }

        double i_amp = i_pref * curr_b;
        if (!isfinite(i_amp)) loc_st |= SEMI_ST_NONFINITE;
        c->current_out[b] = (float)i_amp;
        tot_i += i_amp;
        float *do_b = c->density_out + (size_t)b * nz;
        for (uint32_t j = 0u; j < nz; j++) {
            float dv = (float)(n_pref * dens_acc[j]);
            if (!isfinite(dv)) loc_st |= SEMI_ST_NONFINITE;
            do_b[j] = dv;
        }
    }

    if (loc_st != 0u) st_or_atomic(&c->st, loc_st);
    c->part_tot[tid] = tot_i;
    c->part_sc[tid] = sc;
    c->part_ss[tid] = ss;
    c->part_pk[tid] = pk;
}

SEMI_HIDDEN bm_status bm_semi_cpu_negf_range(
    const float *u_in, const float *e_grid, const float *e_weights,
    const float *mu_lr, float *trans_out, float *ldos_out, float *density_out,
    float *current_out, const bm_semi_negf_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    {
        const double dz_nm = (double)params->dz_nm;
        const double t0 = SEMI_HBAR2_OVER_2M0_NM2 / ((double)params->m_eff * dz_nm * dz_nm);
        const double temp_k = params->temp_k > 0.0f ? (double)params->temp_k : 300.0;
        const double inv_kbt = 1.0 / (SEMI_KB_EV * temp_k);
        const double g_spin = params->g_spin > 0.0f ? (double)params->g_spin : 2.0;
        const double i_pref = g_spin * SEMI_Q2_OVER_H_EV;
        const double n_pref = g_spin / (SEMI_TWO_PI * dz_nm * t0);
        const double ldos_pref = 1.0 / (SEMI_PI * t0);
        if (!isfinite((float)t0) || !((float)t0 > 0.0f) ||
            !isfinite((float)(1.0 / t0)) || !((float)(1.0 / t0) > 0.0f) ||
            !isfinite((float)inv_kbt) ||
            !isfinite((float)((double)params->eta_ev / t0)) ||
            !isfinite((float)i_pref) || !isfinite((float)n_pref) ||
            !isfinite((float)ldos_pref)) {
            return BM_ERR_RANGE;
        }
    }
    uint32_t ef = 0u;
    for (uint32_t m = 0u; m < params->n_e; m++) {
        if (!isfinite(e_grid[m])) ef |= SEMI_ST_NONFINITE;
        if (e_weights != NULL) {
            float w = e_weights[m];
            if (!isfinite(w)) ef |= SEMI_ST_NONFINITE;
            else if (!(w > 0.0f)) ef |= SEMI_ST_RANGE;
        }
    }
    if (ef != 0u) {
        if ((ef & SEMI_ST_NONFINITE) == 0u && b1 > b0) {
            const size_t u0 = (size_t)b0 * params->nz;
            const size_t u_cnt = (size_t)(b1 - b0) * params->nz;
            if (!check_finite_f32(u_in + u0, u_cnt) ||
                !check_finite_f32(mu_lr + (size_t)b0 * 2u, (size_t)(b1 - b0) * 2u)) {
                ef |= SEMI_ST_NONFINITE;
            }
        }
        return flags_to_status(ef);
    }
    if (b1 <= b0) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    const uint32_t count = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, count, 1u);
    negf_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.u_in = u_in;
    ctx.e_grid = e_grid;
    ctx.e_weights = e_weights;
    ctx.mu_lr = mu_lr;
    ctx.trans_out = trans_out;
    ctx.ldos_out = ldos_out;
    ctx.density_out = density_out;
    ctx.current_out = current_out;
    ctx.p = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;

    bm_sme_pool_run(negf_range_part, &ctx, parts);
    uint32_t f = atomic_load_explicit(&ctx.st, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        tot += ctx.part_tot[i];
        ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
    }
    if (tot_out != NULL) *tot_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_semi_negf_rgf_f32(
    const float *u_in, const float *e_grid, const float *e_weights,
    const float *mu_lr, float *trans_out, float *ldos_out, float *density_out,
    float *current_out, const bm_semi_negf_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_negf_params_check(params);
    if (st != BM_OK) return st;
    if (u_in == NULL || e_grid == NULL || mu_lr == NULL || trans_out == NULL ||
        density_out == NULL || current_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, ne = params->n_e, nz = params->nz;
    const semi_ptr_range outs[] = {
        {trans_out, B * ne * sizeof(float)},
        {ldos_out, ldos_out != NULL ? B * ne * nz * sizeof(float) : 0u},
        {density_out, B * nz * sizeof(float)},
        {current_out, B * sizeof(float)},
    };
    const semi_ptr_range ins[] = {
        {u_in, B * nz * sizeof(float)},
        {e_grid, ne * sizeof(float)},
        {e_weights, e_weights != NULL ? ne * sizeof(float) : 0u},
        {mu_lr, B * 2u * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_semi_cpu_negf_range(u_in, e_grid, e_weights, mu_lr, trans_out,
                                ldos_out, density_out, current_out, params, 0u,
                                params->batch, &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->total_value = tot;
        info->output_rms = (B * ne > 0u && sc > 0.0) ? sc * sqrt(ss / (double)(B * ne)) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: 2D/3D Nonlinear Fickian Dopant Diffusion & Ion Implantation
// ---------------------------------------------------------------------------

static inline float dopant_diffusivity(float c, float d0, float beta,
                                       float gamma, float ni)
{
    float u = c / ni;
    return d0 * fmaf(u, fmaf(gamma, u, beta), 1.0f);
}

typedef struct diff_step_ctx {
    const float *src;
    float *dst;
    uint32_t nx, ny, nz, parts;
    bm_semi_diff_bc bc_mode;
    float rx, ry, rz, d0, beta, gamma, ni;
    float seg_fac, seg_eq, c_surf;
    _Atomic uint32_t st;
} diff_step_ctx;

static void diff_step_part(void *arg, uint32_t tid)
{
    diff_step_ctx *c = (diff_step_ctx *)arg;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)ny * nx;
    const uint32_t total_rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)total_rows * tid) / c->parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)total_rows * (tid + 1u)) / c->parts);
    const float rx = c->rx, ry = c->ry, rz = c->rz;
    const float d0 = c->d0, beta = c->beta, gamma = c->gamma, ni = c->ni;
    const int is_3d = nz > 1u;
    uint32_t loc = 0u;

    for (uint32_t r = r0; r < r1; r++) {
        const uint32_t z = r / ny;
        const uint32_t y = r % ny;
        const size_t base = (size_t)z * plane + (size_t)y * nx;
        const int is_surf = is_3d ? (z == 0u) : (y == 0u);
        if (is_surf && c->bc_mode == BM_SEMI_DIFF_BC_DIRICHLET_Z0) {
            for (uint32_t x = 0u; x < nx; x++) c->dst[base + x] = c->c_surf;
            continue;
        }
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t id = base + x;
            const float cc = c->src[id];
            const float dc = dopant_diffusivity(cc, d0, beta, gamma, ni);
            float flux = 0.0f;
            if (x > 0u) {
                float cn = c->src[id - 1u];
                float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                flux += rx * df * (cn - cc);
            }
            if (x + 1u < nx) {
                float cn = c->src[id + 1u];
                float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                flux += rx * df * (cn - cc);
            }
            if (y > 0u) {
                float cn = c->src[id - nx];
                float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                flux += ry * df * (cn - cc);
            }
            if (y + 1u < ny) {
                float cn = c->src[id + nx];
                float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                flux += ry * df * (cn - cc);
            }
            if (is_3d) {
                if (z > 0u) {
                    float cn = c->src[id - plane];
                    float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                    flux += rz * df * (cn - cc);
                }
                if (z + 1u < nz) {
                    float cn = c->src[id + plane];
                    float df = 0.5f * (dc + dopant_diffusivity(cn, d0, beta, gamma, ni));
                    flux += rz * df * (cn - cc);
                }
            }
            if (is_surf && c->bc_mode == BM_SEMI_DIFF_BC_SEGREGATION) {
                flux -= c->seg_fac * (cc - c->seg_eq);
            }
            float cn_new = cc + flux;
            if (!isfinite(cn_new)) {
                loc |= SEMI_ST_NONFINITE;
            } else if (cn_new < 0.0f) {
                cn_new = 0.0f;
            }
            c->dst[id] = cn_new;
        }
    }
    if (loc != 0u) st_or_atomic(&c->st, loc);
}

bm_status bm_cpu_semi_dopant_diff_f32(
    const float *c_in, const float *implants_in, float *c_out, float *dose_out,
    const bm_semi_dopant_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_dopant_params_check(params);
    if (st != BM_OK) return st;
    if (c_in == NULL || c_out == NULL) return BM_ERR_ARG;
    if (params->n_implants > 0u && implants_in == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t vox = (size_t)nx * (size_t)ny * (size_t)nz;
    const size_t fb = vox * sizeof(float);
    const semi_ptr_range outs[] = {
        {c_out, fb},
        {dose_out, dose_out != NULL ? 2u * sizeof(float) : 0u},
    };
    const semi_ptr_range ins[] = {
        {c_in, fb},
        {implants_in,
         params->n_implants > 0u
             ? (size_t)params->n_implants * BM_SEMI_IMPLANT_STRIDE * sizeof(float)
             : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    const int is_3d_chk = nz > 1u;
    const float seg_m_chk = params->seg_m > 0.0f ? params->seg_m : 1.0f;
    const float h_surf_chk = is_3d_chk ? params->dz : params->dy;
    const float rx_chk = (float)((double)params->dt / ((double)params->dx * (double)params->dx));
    const float ry_chk = (float)((double)params->dt / ((double)params->dy * (double)params->dy));
    const float rz_chk = is_3d_chk ? (float)((double)params->dt / ((double)params->dz * (double)params->dz)) : 0.0f;
    const float seg_fac_chk = params->dt * (params->seg_h / h_surf_chk);
    const float seg_eq_chk = params->c_surface / seg_m_chk;
    const float dvol_chk = (float)((double)params->dx * (double)params->dy * (is_3d_chk ? (double)params->dz : 1.0));
    if (!isfinite(rx_chk) || !isfinite(ry_chk) || !isfinite(rz_chk) ||
        !isfinite(seg_fac_chk) || !isfinite(seg_eq_chk) ||
        !isfinite(dvol_chk) || !isfinite(1.0f / params->ni)) {
        return BM_ERR_RANGE;
    }

    uint32_t vf = 0u;
    for (size_t i = 0u; i < vox; i++) {
        float v = c_in[i];
        if (!isfinite(v)) vf |= SEMI_ST_NONFINITE;
        else if (v < 0.0f) vf |= SEMI_ST_RANGE;
    }
    for (uint32_t m = 0u; m < params->n_implants; m++) {
        const float *imp = implants_in + (size_t)m * BM_SEMI_IMPLANT_STRIDE;
        for (uint32_t k = 0u; k < BM_SEMI_IMPLANT_STRIDE; k++) {
            if (!isfinite(imp[k])) vf |= SEMI_ST_NONFINITE;
        }
        if (imp[0] < 0.0f || !(imp[2] > 0.0f) || !(imp[3] > 0.0f)) {
            vf |= SEMI_ST_RANGE;
        }
    }
    if (vf != 0u) return flags_to_status(vf);

    float *buf_a = (float *)malloc(fb);
    float *buf_b = (params->n_steps > 0u) ? (float *)malloc(fb) : NULL;
    if (buf_a == NULL || (params->n_steps > 0u && buf_b == NULL)) {
        free(buf_a);
        free(buf_b);
        return BM_ERR_MEMORY;
    }
    memcpy(buf_a, c_in, fb);

    // Optional multi-energy LSS joined-half-Gaussian ion implantation
    const int is_3d = nz > 1u;
    if (params->n_implants > 0u) {
        const size_t plane = (size_t)ny * nx;
        for (uint32_t z = 0u; z < nz; z++) {
            const float z_pos = ((float)z + 0.5f) * params->dz;
            for (uint32_t y = 0u; y < ny; y++) {
                const float y_pos = ((float)y + 0.5f) * params->dy;
                const float depth = is_3d ? z_pos : y_pos;
                for (uint32_t x = 0u; x < nx; x++) {
                    const float x_pos = ((float)x + 0.5f) * params->dx;
                    float add = 0.0f;
                    for (uint32_t m = 0u; m < params->n_implants; m++) {
                        const float *imp =
                            implants_in + (size_t)m * BM_SEMI_IMPLANT_STRIDE;
                        if (imp[5] > imp[4] &&
                            (x_pos < imp[4] || x_pos > imp[5])) {
                            continue;
                        }
                        if (is_3d && imp[7] > imp[6] &&
                            (y_pos < imp[6] || y_pos > imp[7])) {
                            continue;
                        }
                        float sig = (depth <= imp[1]) ? imp[2] : imp[3];
                        float zn = (depth - imp[1]) / sig;
                        float pref = (2.0f * imp[0]) /
                                     ((float)SEMI_SQRT_2PI * (imp[2] + imp[3]));
                        add += pref * expf(-0.5f * zn * zn);
                    }
                    buf_a[(size_t)z * plane + (size_t)y * nx + x] += add;
                }
            }
        }
    }

    const double dvol = (double)params->dx * (double)params->dy *
                        (is_3d ? (double)params->dz : 1.0);
    double init_dose = 0.0;
    if (dose_out != NULL || info != NULL) {
        for (size_t i = 0u; i < vox; i++) init_dose += (double)buf_a[i];
        init_dose *= dvol;
    }

    const float seg_m = params->seg_m > 0.0f ? params->seg_m : 1.0f;
    const float h_surf = is_3d ? params->dz : params->dy;
    const uint32_t parts = resolve_threads(params->threads, nz * ny, 4u);
    float *cur = buf_a;
    float *nxt = buf_b;
    bm_status res_st = BM_OK;

    for (uint32_t s = 0u; s < params->n_steps; s++) {
        diff_step_ctx ctx;
        memset(&ctx, 0, sizeof ctx);
        ctx.src = cur;
        ctx.dst = nxt;
        ctx.nx = nx;
        ctx.ny = ny;
        ctx.nz = nz;
        ctx.parts = parts;
        ctx.bc_mode = params->bc_mode;
        ctx.rx = (float)((double)params->dt / ((double)params->dx * (double)params->dx));
        ctx.ry = (float)((double)params->dt / ((double)params->dy * (double)params->dy));
        ctx.rz = is_3d ? (float)((double)params->dt /
                                 ((double)params->dz * (double)params->dz))
                       : 0.0f;
        ctx.d0 = params->d0;
        ctx.beta = params->beta;
        ctx.gamma = params->gamma;
        ctx.ni = params->ni;
        ctx.seg_fac = params->dt * (params->seg_h / h_surf);
        ctx.seg_eq = params->c_surface / seg_m;
        ctx.c_surf = params->c_surface;
        bm_sme_pool_run(diff_step_part, &ctx, parts);
        uint32_t f = atomic_load_explicit(&ctx.st, memory_order_relaxed);
        if (f != 0u) {
            res_st = flags_to_status(f);
            break;
        }
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }

    if (res_st == BM_OK) {
        memcpy(c_out, cur, fb);
    }
    free(buf_a);
    free(buf_b);
    if (res_st != BM_OK) return res_st;

    double final_dose = 0.0;
    if (dose_out != NULL || info != NULL) {
        for (size_t i = 0u; i < vox; i++) final_dose += (double)c_out[i];
        final_dose *= dvol;
    }
    if (dose_out != NULL) {
        dose_out[0] = (float)init_dose;
        dose_out[1] = (float)final_dose;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(c_out, vox, &sc, &ss, &pk);
        info->cpu_items = (uint32_t)vox;
        info->iters_used = params->n_steps;
        info->total_value = final_dose;
        info->aux_value = init_dose;
        info->output_rms = (vox > 0u && sc > 0.0) ? sc * sqrt(ss / (double)vox) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Bit-Identical Philox4x32-10 Ensemble Monte Carlo (EMC)
// Exact bit-for-bit identical RNG & deterministic polynomial math as GPU MSL.
// ---------------------------------------------------------------------------

static inline void semi_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                      uint32_t c3, uint32_t k0, uint32_t k1,
                                      uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (int r = 0; r < 10; r++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        uint32_t n0 = hi1 ^ c1 ^ k0;
        uint32_t n1 = lo1;
        uint32_t n2 = hi0 ^ c3 ^ k1;
        uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float semi_u01_bits(uint32_t w)
{
    return (float)(w >> 8u) * (1.0f / 16777216.0f);
}

static inline float semi_upos_bits(uint32_t w)
{
    return ((float)(w >> 8u) + 0.5f) * (1.0f / 16777216.0f);
}

// Deterministic bit-identical division & sqrt using only IEEE-754 fma/mul/add.
static inline float semi_div_det(float a, float b)
{
    uint32_t ub = 0u;
    memcpy(&ub, &b, sizeof ub);
    uint32_t sign = ub & 0x80000000u;
    int32_t eb = (int32_t)((ub >> 23u) & 0xFFu) - 127;
    uint32_t um = (ub & 0x007FFFFFu) | 0x3F800000u;
    float m = 0.0f;
    memcpy(&m, &um, sizeof m);
    float y = fmaf(m, fmaf(0.33333334f, m, -1.5f), 2.1666667f);
    y = fmaf(y, fmaf(-m, y, 1.0f), y);
    y = fmaf(y, fmaf(-m, y, 1.0f), y);
    y = fmaf(y, fmaf(-m, y, 1.0f), y);
    uint32_t uy = 0u;
    memcpy(&uy, &y, sizeof uy);
    int32_t ey = (int32_t)((uy >> 23u) & 0xFFu) - eb;
    if (ey <= 0) return 0.0f;
    if (ey >= 255) return sign != 0u ? -INFINITY : INFINITY;
    uy = sign | ((uint32_t)ey << 23u) | (uy & 0x007FFFFFu);
    memcpy(&y, &uy, sizeof y);
    float q = a * y;
    return fmaf(fmaf(-b, q, a), y, q);
}

static inline float semi_sqrt_det(float x)
{
    if (!(x > 0.0f)) return 0.0f;
    uint32_t ux = 0u;
    memcpy(&ux, &x, sizeof ux);
    int32_t e = (int32_t)((ux >> 23u) & 0xFFu) - 127;
    int32_t e_half = (e >= 0) ? (e >> 1) : -((1 - e) >> 1);
    int32_t e_rem = e - 2 * e_half;
    uint32_t um = (ux & 0x007FFFFFu) | ((uint32_t)(127 + e_rem) << 23u);
    float m = 0.0f;
    memcpy(&m, &um, sizeof m);
    float r = fmaf(m, fmaf(0.0558f, m, -0.4408f), 1.3850f);
    r = r * fmaf(-0.5f * m, r * r, 1.5f);
    r = r * fmaf(-0.5f * m, r * r, 1.5f);
    r = r * fmaf(-0.5f * m, r * r, 1.5f);
    r = r * fmaf(-0.5f * m, r * r, 1.5f);
    float s = m * r;
    s = fmaf(0.5f * r, fmaf(-s, s, m), s);
    uint32_t us = 0u;
    memcpy(&us, &s, sizeof us);
    int32_t es = (int32_t)((us >> 23u) & 0xFFu) + e_half;
    us = ((uint32_t)es << 23u) | (us & 0x007FFFFFu);
    memcpy(&s, &us, sizeof s);
    return s;
}

// Deterministic minimax log(x) on (0, 1], bit-identical on CPU and GPU.
static inline float semi_logf_det(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    int32_t e = (int32_t)((u >> 23u) & 0xFFu) - 127;
    uint32_t mu = (u & 0x007FFFFFu) | 0x3F800000u;
    float m = 0.0f;
    memcpy(&m, &mu, sizeof m);
    if (m > 1.4142135623730951f) {
        m *= 0.5f;
        e += 1;
    }
    float t = semi_div_det(m - 1.0f, m + 1.0f);
    float t2 = t * t;
    float p = fmaf(t2, 0.11111111f, 0.14285714f);
    p = fmaf(t2, p, 0.20000000f);
    p = fmaf(t2, p, 0.33333334f);
    p = fmaf(t2, p, 1.0f);
    float r = 2.0f * t * p;
    return fmaf((float)e, 0.69314718f, r);
}

// Deterministic sin/cos(2 * pi * u01) for u01 in [0, 1), bit-identical CPU/GPU.
static inline void semi_sincos_u01_det(float u01, float *s_out, float *c_out)
{
    float qf = u01 * 4.0f;
    uint32_t qi = (uint32_t)qf;
    uint32_t q = qi & 3u;
    float r = qf - (float)qi;
    float x = (r - 0.5f) * 1.57079637f;
    float x2 = x * x;
    float sp = fmaf(x2, 2.7557319e-6f, -1.9841270e-4f);
    sp = fmaf(x2, sp, 8.3333338e-3f);
    sp = fmaf(x2, sp, -1.6666667e-1f);
    float sx = fmaf(x * x2, sp, x);
    float cp = fmaf(x2, -2.7557319e-7f, 2.4801588e-5f);
    cp = fmaf(x2, cp, -1.3888889e-3f);
    cp = fmaf(x2, cp, 4.1666668e-2f);
    cp = fmaf(x2, cp, -0.5f);
    float cx = fmaf(x2, cp, 1.0f);
    const float inv_s2 = 0.70710678f;
    float s0 = (sx + cx) * inv_s2;
    float c0 = (cx - sx) * inv_s2;
    if (q == 0u) {
        *s_out = s0;
        *c_out = c0;
    } else if (q == 1u) {
        *s_out = c0;
        *c_out = -s0;
    } else if (q == 2u) {
        *s_out = -s0;
        *c_out = -c0;
    } else {
        *s_out = -c0;
        *c_out = s0;
    }
}

static inline float emc_eval_ex(float px, float ex_uni, const float *ftab,
                                uint32_t nbins, float flen)
{
    if (nbins == 0u) return ex_uni;
    float s = semi_div_det(px, flen) * (float)(nbins - 1u);
    if (s <= 0.0f) return ftab[0];
    if (s >= (float)(nbins - 1u)) return ftab[nbins - 1u];
    uint32_t i0 = (uint32_t)s;
    float frac = s - (float)i0;
    return fmaf(frac, ftab[i0 + 1u] - ftab[i0], ftab[i0]);
}

typedef struct emc_range_ctx {
    const float *pos_in;
    const float *k_in;
    const float *field_tab;
    float *pos_out;
    float *k_out;
    float *vel_out;
    float *energy_out;
    uint32_t *scatter_out;
    const bm_semi_emc_params *p;
    float ck, vel_pref, dk_pref;
    float c_ac_t, cop1_abs, cop1_em, cop2_abs, cop2_em, beta2;
    uint32_t p0, p1, parts;
    _Atomic uint32_t st;
    double part_e[BM_SEMI_MAX_THREADS];
    double part_vx[BM_SEMI_MAX_THREADS];
    double part_sc[BM_SEMI_MAX_THREADS];
    double part_ss[BM_SEMI_MAX_THREADS];
    double part_pk[BM_SEMI_MAX_THREADS];
    uint64_t part_scat[BM_SEMI_MAX_THREADS];
} emc_range_ctx;

static void emc_range_part(void *arg, uint32_t tid)
{
    emc_range_ctx *c = (emc_range_ctx *)arg;
    const bm_semi_emc_params *p = c->p;
    const uint32_t count = c->p1 - c->p0;
    const uint32_t lo = c->p0 + (uint32_t)(((uint64_t)count * tid) / c->parts);
    const uint32_t hi = c->p0 + (uint32_t)(((uint64_t)count * (tid + 1u)) / c->parts);

    const float ck = c->ck;
    const float vel_pref = c->vel_pref;
    const float dk_pref = c->dk_pref;
    const float alpha = p->alpha_kane;
    const float dt_step = p->dt_fs;
    const float g0 = p->gamma0_fs;
    const float c_ac_t = c->c_ac_t;
    const float cop1_a = c->cop1_abs;
    const float cop1_e = c->cop1_em;
    const float hw1 = p->hw_op1_ev;
    const float cop2_a = c->cop2_abs;
    const float cop2_e = c->cop2_em;
    const float hw2 = p->hw_op2_ev;
    const float c_imp = p->c_imp;
    const float beta2 = c->beta2;
    const uint32_t nbins = p->n_field_bins;
    const float flen = p->field_len_nm;
    const float ex_u = p->efield_x, ey_u = p->efield_y, ez_u = p->efield_z;
    const uint32_t k0_rng = p->seed_lo, k1_rng = p->seed_hi;

    double e_sum = 0.0, vx_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint64_t scat_tot = 0ull;
    uint32_t loc_st = 0u;

    for (uint32_t pid = lo; pid < hi; pid++) {
        float px = c->pos_in[(size_t)pid * 3u + 0u];
        float py = c->pos_in[(size_t)pid * 3u + 1u];
        float pz = c->pos_in[(size_t)pid * 3u + 2u];
        float kx = c->k_in[(size_t)pid * 3u + 0u];
        float ky = c->k_in[(size_t)pid * 3u + 1u];
        float kz = c->k_in[(size_t)pid * 3u + 2u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
            !isfinite(kx) || !isfinite(ky) || !isfinite(kz)) {
            loc_st |= SEMI_ST_NONFINITE;
            continue;
        }
        uint32_t n_scat = 0u;

        for (uint32_t step = 0u; step < p->n_steps; step++) {
            float t_rem = dt_step;
            for (uint32_t sub = 0u; sub < 16u && t_rem > 0.0f; sub++) {
                uint32_t rw[4];
                semi_philox4x32_10(pid, step, sub, 0u, k0_rng, k1_rng, rw);
                float dt_f = semi_div_det(-semi_logf_det(semi_upos_bits(rw[0])), g0);
                int do_scat = (dt_f < t_rem) ? 1 : 0;
                float dt = do_scat ? dt_f : t_rem;

                float ex = emc_eval_ex(px, ex_u, c->field_tab, nbins, flen);
                float dkx = -(ex * dk_pref) * dt;
                float dky = -(ey_u * dk_pref) * dt;
                float dkz = -(ez_u * dk_pref) * dt;
                float kmx = fmaf(0.5f, dkx, kx);
                float kmy = fmaf(0.5f, dky, ky);
                float kmz = fmaf(0.5f, dkz, kz);
                float km2 = fmaf(kmx, kmx, fmaf(kmy, kmy, kmz * kmz));
                float gm = ck * km2;
                float d_mid = semi_sqrt_det(fmaf(4.0f * alpha, gm, 1.0f));
                float v_fac = semi_div_det(vel_pref * dt, d_mid);
                px = fmaf(kmx, v_fac, px);
                py = fmaf(kmy, v_fac, py);
                pz = fmaf(kmz, v_fac, pz);
                kx += dkx;
                ky += dky;
                kz += dkz;
                t_rem = do_scat ? (t_rem - dt) : 0.0f;

                if (do_scat) {
                    float k2 = fmaf(kx, kx, fmaf(ky, ky, kz * kz));
                    float gam = ck * k2;
                    float disc = semi_sqrt_det(fmaf(4.0f * alpha, gam, 1.0f));
                    float en = semi_div_det(2.0f * gam, 1.0f + disc);
                    float dos0 = semi_sqrt_det(gam) * disc;
                    float g_ac = c_ac_t * dos0;
                    float g_o1a = 0.0f, g_o1e = 0.0f;
                    if (cop1_a > 0.0f) {
                        float ea = en + hw1;
                        float ga = ea * fmaf(alpha, ea, 1.0f);
                        g_o1a = cop1_a * semi_sqrt_det(ga) * fmaf(2.0f * alpha, ea, 1.0f);
                    }
                    if (cop1_e > 0.0f && en > hw1) {
                        float ee = en - hw1;
                        float ge = ee * fmaf(alpha, ee, 1.0f);
                        g_o1e = cop1_e * semi_sqrt_det(ge) * fmaf(2.0f * alpha, ee, 1.0f);
                    }
                    float g_o2a = 0.0f, g_o2e = 0.0f;
                    if (cop2_a > 0.0f) {
                        float ea = en + hw2;
                        float ga = ea * fmaf(alpha, ea, 1.0f);
                        g_o2a = cop2_a * semi_sqrt_det(ga) * fmaf(2.0f * alpha, ea, 1.0f);
                    }
                    if (cop2_e > 0.0f && en > hw2) {
                        float ee = en - hw2;
                        float ge = ee * fmaf(alpha, ee, 1.0f);
                        g_o2e = cop2_e * semi_sqrt_det(ge) * fmaf(2.0f * alpha, ee, 1.0f);
                    }
                    float g_imp = 0.0f;
                    if (c_imp > 0.0f) {
                        g_imp = semi_div_det(c_imp * dos0,
                                             beta2 * fmaf(4.0f, k2, beta2));
                    }
                    float g_tot = g_ac + g_o1a + g_o1e + g_o2a + g_o2e + g_imp;
                    float g_cap = (g_tot > g0) ? g_tot : g0;
                    float r_pick = semi_u01_bits(rw[1]) * g_cap;

                    if (r_pick < g_tot) {
                        n_scat++;
                        float u_th = semi_u01_bits(rw[2]);
                        float s_phi = 0.0f, c_phi = 0.0f;
                        semi_sincos_u01_det(semi_u01_bits(rw[3]), &s_phi, &c_phi);
                        float t1 = g_ac;
                        float t2 = t1 + g_o1a;
                        float t3 = t2 + g_o1e;
                        float t4 = t3 + g_o2a;
                        float t5 = t4 + g_o2e;

                        if (r_pick >= t5) {
                            // Brooks-Herring anisotropic elastic scattering
                            float kmag = semi_sqrt_det(k2);
                            if (kmag > 1.0e-12f) {
                                float den_bh = fmaf(semi_div_det(4.0f * k2, beta2), u_th, 1.0f);
                                float cth = 1.0f - semi_div_det(2.0f * (1.0f - u_th), den_bh);
                                if (cth > 1.0f) cth = 1.0f;
                                if (cth < -1.0f) cth = -1.0f;
                                float sth = semi_sqrt_det(fmaf(-cth, cth, 1.0f));
                                float ux = semi_div_det(kx, kmag);
                                float uy = semi_div_det(ky, kmag);
                                float uz = semi_div_det(kz, kmag);
                                float p1x, p1y, p1z;
                                if (fabsf(uz) < 0.9f) {
                                    float pn = semi_sqrt_det(fmaf(ux, ux, uy * uy));
                                    p1x = semi_div_det(-uy, pn);
                                    p1y = semi_div_det(ux, pn);
                                    p1z = 0.0f;
                                } else {
                                    float pn = semi_sqrt_det(fmaf(uy, uy, uz * uz));
                                    p1x = 0.0f;
                                    p1y = semi_div_det(-uz, pn);
                                    p1z = semi_div_det(uy, pn);
                                }
                                float p2x = fmaf(uy, p1z, -uz * p1y);
                                float p2y = fmaf(uz, p1x, -ux * p1z);
                                float p2z = fmaf(ux, p1y, -uy * p1x);
                                float a1 = sth * c_phi, a2 = sth * s_phi;
                                kx = kmag * fmaf(cth, ux, fmaf(a1, p1x, a2 * p2x));
                                ky = kmag * fmaf(cth, uy, fmaf(a1, p1y, a2 * p2y));
                                kz = kmag * fmaf(cth, uz, fmaf(a1, p1z, a2 * p2z));
                            }
                        } else {
                            // Isotropic acoustic / optical phonon scattering
                            float en_new = en;
                            if (r_pick < t1) en_new = en;
                            else if (r_pick < t2) en_new = en + hw1;
                            else if (r_pick < t3) en_new = en - hw1;
                            else if (r_pick < t4) en_new = en + hw2;
                            else en_new = en - hw2;
                            if (en_new < 0.0f) en_new = 0.0f;
                            float gam_n = en_new * fmaf(alpha, en_new, 1.0f);
                            float kmag_n = semi_sqrt_det(semi_div_det(gam_n, ck));
                            float cth = fmaf(2.0f, u_th, -1.0f);
                            float sth = semi_sqrt_det(fmaf(-cth, cth, 1.0f));
                            kx = kmag_n * sth * c_phi;
                            ky = kmag_n * sth * s_phi;
                            kz = kmag_n * cth;
                        }
                    }
                }
            }
            if (t_rem > 0.0f) {
                float ex = emc_eval_ex(px, ex_u, c->field_tab, nbins, flen);
                float dkx = -(ex * dk_pref) * t_rem;
                float dky = -(ey_u * dk_pref) * t_rem;
                float dkz = -(ez_u * dk_pref) * t_rem;
                float kmx = fmaf(0.5f, dkx, kx);
                float kmy = fmaf(0.5f, dky, ky);
                float kmz = fmaf(0.5f, dkz, kz);
                float km2 = fmaf(kmx, kmx, fmaf(kmy, kmy, kmz * kmz));
                float gm = ck * km2;
                float d_mid = semi_sqrt_det(fmaf(4.0f * alpha, gm, 1.0f));
                float v_fac = semi_div_det(vel_pref * t_rem, d_mid);
                px = fmaf(kmx, v_fac, px);
                py = fmaf(kmy, v_fac, py);
                pz = fmaf(kmz, v_fac, pz);
                kx += dkx;
                ky += dky;
                kz += dkz;
            }
        }

        float k2f = fmaf(kx, kx, fmaf(ky, ky, kz * kz));
        float gamf = ck * k2f;
        float discf = semi_sqrt_det(fmaf(4.0f * alpha, gamf, 1.0f));
        float enf = semi_div_det(2.0f * gamf, 1.0f + discf);
        float vx = semi_div_det(kx * vel_pref, discf);
        float vy = semi_div_det(ky * vel_pref, discf);
        float vz = semi_div_det(kz * vel_pref, discf);

        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
            !isfinite(kx) || !isfinite(ky) || !isfinite(kz) ||
            !isfinite(enf) || !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
            loc_st |= SEMI_ST_NONFINITE;
            continue;
        }
        c->pos_out[(size_t)pid * 3u + 0u] = px;
        c->pos_out[(size_t)pid * 3u + 1u] = py;
        c->pos_out[(size_t)pid * 3u + 2u] = pz;
        c->k_out[(size_t)pid * 3u + 0u] = kx;
        c->k_out[(size_t)pid * 3u + 1u] = ky;
        c->k_out[(size_t)pid * 3u + 2u] = kz;
        if (c->vel_out != NULL) {
            c->vel_out[(size_t)pid * 3u + 0u] = vx;
            c->vel_out[(size_t)pid * 3u + 1u] = vy;
            c->vel_out[(size_t)pid * 3u + 2u] = vz;
        }
        if (c->energy_out != NULL) c->energy_out[pid] = enf;
        if (c->scatter_out != NULL) c->scatter_out[pid] = n_scat;

        e_sum += (double)enf;
        vx_sum += (double)vx;
        scat_tot += (uint64_t)n_scat;
        double avx = fabs((double)vx);
        if (avx > pk) pk = avx;
        ssq_add_d(&sc, &ss, (double)vx);
    }

    if (loc_st != 0u) st_or_atomic(&c->st, loc_st);
    c->part_e[tid] = e_sum;
    c->part_vx[tid] = vx_sum;
    c->part_sc[tid] = sc;
    c->part_ss[tid] = ss;
    c->part_pk[tid] = pk;
    c->part_scat[tid] = scat_tot;
}

SEMI_HIDDEN bm_status bm_semi_cpu_emc_range(
    const float *pos_in, const float *k_in, const float *field_tab,
    float *pos_out, float *k_out, float *vel_out, float *energy_out,
    uint32_t *scatter_out, const bm_semi_emc_params *params, uint32_t p0,
    uint32_t p1, double *e_sum_out, double *vx_sum_out, uint64_t *scat_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (params->n_field_bins > 0u &&
        !check_finite_f32(field_tab, params->n_field_bins)) {
        return BM_ERR_NONFINITE;
    }
    if (p1 <= p0) {
        if (e_sum_out != NULL) *e_sum_out = 0.0;
        if (vx_sum_out != NULL) *vx_sum_out = 0.0;
        if (scat_out != NULL) *scat_out = 0ull;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    const double kbt = SEMI_KB_EV * (double)params->temp_k;
    const double ck = SEMI_HBAR2_OVER_2M0_NM2 / (double)params->m_eff;
    const double vel_pref = (2.0 * ck) / SEMI_HBAR_EV_FS;
    const double dk_pref = 1.0 / SEMI_HBAR_EV_FS;
    double nq1 = 0.0, nq2 = 0.0;
    if (params->c_op1 > 0.0f) {
        double x = (double)params->hw_op1_ev / kbt;
        nq1 = (x < 60.0) ? (1.0 / expm1(x)) : 0.0;
    }
    if (params->c_op2 > 0.0f) {
        double x = (double)params->hw_op2_ev / kbt;
        nq2 = (x < 60.0) ? (1.0 / expm1(x)) : 0.0;
    }
    const double cop1_a = (double)params->c_op1 * nq1;
    const double cop1_e = (double)params->c_op1 * (nq1 + 1.0);
    const double cop2_a = (double)params->c_op2 * nq2;
    const double cop2_e = (double)params->c_op2 * (nq2 + 1.0);
    const double c_ac_t = (double)params->c_ac * (double)params->temp_k;
    const double beta2 = (double)params->beta_bh_nm * (double)params->beta_bh_nm;

    if (!isfinite((float)ck) || !((float)ck > 0.0f) ||
        !isfinite((float)vel_pref) || !isfinite((float)c_ac_t) ||
        !isfinite((float)cop1_a) || !isfinite((float)cop1_e) ||
        !isfinite((float)cop2_a) || !isfinite((float)cop2_e) ||
        (params->c_imp > 0.0f &&
         (!((float)beta2 > 0.0f) || !((float)(beta2 * beta2) > 0.0f) ||
          !isfinite((float)((double)params->c_imp / (beta2 * beta2)))))) {
        return BM_ERR_RANGE;
    }

    const uint32_t count = p1 - p0;
    const uint32_t parts = resolve_threads(params->threads, count, 64u);
    emc_range_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.pos_in = pos_in;
    ctx.k_in = k_in;
    ctx.field_tab = field_tab;
    ctx.pos_out = pos_out;
    ctx.k_out = k_out;
    ctx.vel_out = vel_out;
    ctx.energy_out = energy_out;
    ctx.scatter_out = scatter_out;
    ctx.p = params;
    ctx.ck = (float)ck;
    ctx.vel_pref = (float)vel_pref;
    ctx.dk_pref = (float)dk_pref;
    ctx.c_ac_t = (float)((double)params->c_ac * (double)params->temp_k);
    ctx.cop1_abs = (float)cop1_a;
    ctx.cop1_em = (float)cop1_e;
    ctx.cop2_abs = (float)cop2_a;
    ctx.cop2_em = (float)cop2_e;
    ctx.beta2 = (float)beta2;
    ctx.p0 = p0;
    ctx.p1 = p1;
    ctx.parts = parts;

    bm_sme_pool_run(emc_range_part, &ctx, parts);
    uint32_t f = atomic_load_explicit(&ctx.st, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    double es = 0.0, vxs = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint64_t sc_cnt = 0ull;
    for (uint32_t i = 0u; i < parts; i++) {
        es += ctx.part_e[i];
        vxs += ctx.part_vx[i];
        sc_cnt += ctx.part_scat[i];
        ssq_merge_d(&sc, &ss, ctx.part_sc[i], ctx.part_ss[i]);
        if (ctx.part_pk[i] > pk) pk = ctx.part_pk[i];
    }
    if (e_sum_out != NULL) *e_sum_out = es;
    if (vx_sum_out != NULL) *vx_sum_out = vxs;
    if (scat_out != NULL) *scat_out = sc_cnt;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_semi_emc_f32(
    const float *pos_in, const float *k_in, const float *field_tab,
    float *pos_out, float *k_out, float *vel_out, float *energy_out,
    uint32_t *scatter_out, const bm_semi_emc_params *params,
    bm_semi_info *info)
{
    bm_status st = bm_semi_emc_params_check(params);
    if (st != BM_OK) return st;
    if (pos_in == NULL || k_in == NULL || pos_out == NULL || k_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_field_bins > 0u && field_tab == NULL) return BM_ERR_ARG;

    const size_t Np = params->n_particles;
    const semi_ptr_range outs[] = {
        {pos_out, Np * 3u * sizeof(float)},
        {k_out, Np * 3u * sizeof(float)},
        {vel_out, vel_out != NULL ? Np * 3u * sizeof(float) : 0u},
        {energy_out, energy_out != NULL ? Np * sizeof(float) : 0u},
        {scatter_out, scatter_out != NULL ? Np * sizeof(uint32_t) : 0u},
    };
    const semi_ptr_range ins[] = {
        {pos_in, Np * 3u * sizeof(float)},
        {k_in, Np * 3u * sizeof(float)},
        {field_tab,
         params->n_field_bins > 0u ? (size_t)params->n_field_bins * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    double es = 0.0, vxs = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint64_t sc_cnt = 0ull;
    st = bm_semi_cpu_emc_range(pos_in, k_in, field_tab, pos_out, k_out, vel_out,
                               energy_out, scatter_out, params, 0u,
                               params->n_particles, &es, &vxs, &sc_cnt, &sc,
                               &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_particles;
        info->iters_used = params->n_steps;
        info->aux_count = (uint32_t)(sc_cnt > UINT32_MAX ? UINT32_MAX : sc_cnt);
        info->total_value = es / (double)Np;
        info->aux_value = vxs / (double)Np;
        info->output_rms = (Np > 0u && sc > 0.0) ? sc * sqrt(ss / (double)Np) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Hopkins SOCS EUV/DUV Photolithography & Adjoint OPC (CPU 2D FFT)
// ---------------------------------------------------------------------------

typedef struct semi_c32 {
    float re;
    float im;
} semi_c32;

static pthread_mutex_t g_semi_tw_lock = PTHREAD_MUTEX_INITIALIZER;
static semi_c32 *g_semi_tw[12]; // N = 2^lg for lg in [0..11] (up to 2048)

static const semi_c32 *get_cpu_twiddles(uint32_t N)
{
    uint32_t lg = ilog2_u32(N);
    if (lg >= 12u) return NULL;
    pthread_mutex_lock(&g_semi_tw_lock);
    if (g_semi_tw[lg] == NULL) {
        semi_c32 *tw = (semi_c32 *)malloc((size_t)N * sizeof(semi_c32));
        if (tw != NULL) {
            for (uint32_t k = 0u; k < N; k++) {
                double ang = -SEMI_TWO_PI * (double)k / (double)N;
                tw[k].re = (float)cos(ang);
                tw[k].im = (float)sin(ang);
            }
            g_semi_tw[lg] = tw;
        }
    }
    const semi_c32 *res = g_semi_tw[lg];
    pthread_mutex_unlock(&g_semi_tw_lock);
    return res;
}

static void cpu_fft_1d_c2c(semi_c32 *x, semi_c32 *tmp, uint32_t N,
                           const semi_c32 *tw, int inv)
{
    semi_c32 *src = x, *dst = tmp;
    uint32_t m = 1u;
    const uint32_t mask = N - 1u;
    while (m < N) {
        if ((N / m) >= 4u) {
            const uint32_t s = N / (4u * m);
            const uint32_t nbf = N >> 2u;
            for (uint32_t t = 0u; t < nbf; t++) {
                const uint32_t j = t / m;
                const uint32_t r = t & (m - 1u);
                semi_c32 v0 = src[(j + 0u * s) * m + r];
                semi_c32 v1 = src[(j + 1u * s) * m + r];
                semi_c32 v2 = src[(j + 2u * s) * m + r];
                semi_c32 v3 = src[(j + 3u * s) * m + r];
                if (m > 1u && r > 0u) {
                    const uint32_t step = r * s;
                    const semi_c32 w1 = tw[(1u * step) & mask];
                    const semi_c32 w2 = tw[(2u * step) & mask];
                    const semi_c32 w3 = tw[(3u * step) & mask];
                    float wi1 = inv ? -w1.im : w1.im;
                    float wi2 = inv ? -w2.im : w2.im;
                    float wi3 = inv ? -w3.im : w3.im;
                    v1 = (semi_c32){fmaf(v1.re, w1.re, -v1.im * wi1),
                                    fmaf(v1.re, wi1, v1.im * w1.re)};
                    v2 = (semi_c32){fmaf(v2.re, w2.re, -v2.im * wi2),
                                    fmaf(v2.re, wi2, v2.im * w2.re)};
                    v3 = (semi_c32){fmaf(v3.re, w3.re, -v3.im * wi3),
                                    fmaf(v3.re, wi3, v3.im * w3.re)};
                }
                semi_c32 a0 = {v0.re + v2.re, v0.im + v2.im};
                semi_c32 a1 = {v0.re - v2.re, v0.im - v2.im};
                semi_c32 a2 = {v1.re + v3.re, v1.im + v3.im};
                semi_c32 a3 = {v1.re - v3.re, v1.im - v3.im};
                const uint32_t ob = j * (4u * m) + r;
                dst[ob + 0u * m] = (semi_c32){a0.re + a2.re, a0.im + a2.im};
                dst[ob + 2u * m] = (semi_c32){a0.re - a2.re, a0.im - a2.im};
                if (!inv) {
                    dst[ob + 1u * m] = (semi_c32){a1.re + a3.im, a1.im - a3.re};
                    dst[ob + 3u * m] = (semi_c32){a1.re - a3.im, a1.im + a3.re};
                } else {
                    dst[ob + 1u * m] = (semi_c32){a1.re - a3.im, a1.im + a3.re};
                    dst[ob + 3u * m] = (semi_c32){a1.re + a3.im, a1.im - a3.re};
                }
            }
            m <<= 2u;
        } else {
            const uint32_t s = N / (2u * m);
            const uint32_t nbf = N >> 1u;
            for (uint32_t t = 0u; t < nbf; t++) {
                const uint32_t j = t / m;
                const uint32_t r = t & (m - 1u);
                semi_c32 v0 = src[(j + 0u * s) * m + r];
                semi_c32 v1 = src[(j + 1u * s) * m + r];
                if (m > 1u && r > 0u) {
                    const semi_c32 w1 = tw[(r * s) & mask];
                    float wi1 = inv ? -w1.im : w1.im;
                    v1 = (semi_c32){fmaf(v1.re, w1.re, -v1.im * wi1),
                                    fmaf(v1.re, wi1, v1.im * w1.re)};
                }
                const uint32_t ob = j * (2u * m) + r;
                dst[ob + 0u * m] = (semi_c32){v0.re + v1.re, v0.im + v1.im};
                dst[ob + 1u * m] = (semi_c32){v0.re - v1.re, v0.im - v1.im};
            }
            m <<= 1u;
        }
        semi_c32 *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != x) memcpy(x, src, (size_t)N * sizeof(semi_c32));
}

typedef struct fft2d_job {
    semi_c32 *buf;
    const semi_c32 *tw;
    uint32_t batch, N, parts;
    int inv, col_pass;
    float scale;
} fft2d_job;

static void fft2d_part(void *arg, uint32_t tid)
{
    fft2d_job *j = (fft2d_job *)arg;
    const uint32_t N = j->N;
    const uint32_t total = j->batch * N;
    const uint32_t i0 = (uint32_t)(((uint64_t)total * tid) / j->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)total * (tid + 1u)) / j->parts);
    semi_c32 line[BM_SEMI_LITHO_MAX_N];
    semi_c32 tmp[BM_SEMI_LITHO_MAX_N];
    const size_t plane = (size_t)N * N;

    if (!j->col_pass) {
        for (uint32_t idx = i0; idx < i1; idx++) {
            semi_c32 *row = j->buf + (size_t)idx * N;
            cpu_fft_1d_c2c(row, tmp, N, j->tw, j->inv);
        }
    } else {
        const float sc = j->scale;
        for (uint32_t idx = i0; idx < i1; idx++) {
            const uint32_t b = idx / N;
            const uint32_t x = idx % N;
            semi_c32 *base = j->buf + (size_t)b * plane + x;
            for (uint32_t y = 0u; y < N; y++) line[y] = base[(size_t)y * N];
            cpu_fft_1d_c2c(line, tmp, N, j->tw, j->inv);
            if (sc != 1.0f) {
                for (uint32_t y = 0u; y < N; y++) {
                    base[(size_t)y * N].re = line[y].re * sc;
                    base[(size_t)y * N].im = line[y].im * sc;
                }
            } else {
                for (uint32_t y = 0u; y < N; y++) base[(size_t)y * N] = line[y];
            }
        }
    }
}

static void cpu_fft2d_batch(semi_c32 *buf, uint32_t batch, uint32_t N,
                            const semi_c32 *tw, int inv, uint32_t threads)
{
    const uint32_t parts = resolve_threads(threads, batch * N, 1u);
    fft2d_job j0 = {buf, tw, batch, N, parts, inv, 0, 1.0f};
    bm_sme_pool_run(fft2d_part, &j0, parts);
    const float sc = inv ? (1.0f / ((float)N * (float)N)) : 1.0f;
    fft2d_job j1 = {buf, tw, batch, N, parts, inv, 1, sc};
    bm_sme_pool_run(fft2d_part, &j1, parts);
}

static inline float litho_sigmoid(float z)
{
    if (z >= 0.0f) {
        float e = expf(-z);
        return 1.0f / (1.0f + e);
    }
    float e = expf(z);
    return e / (1.0f + e);
}

bm_status bm_cpu_semi_litho_opc_f32(
    const float *mask_in, const float *target_in, const float *kernels_in,
    const float *weights_in, float *mask_out, float *aerial_out,
    float *resist_out, float *grad_out, float *loss_out,
    const bm_semi_litho_params *params, bm_semi_info *info)
{
    bm_status st = bm_semi_litho_params_check(params);
    if (st != BM_OK) return st;
    if (mask_in == NULL || target_in == NULL || kernels_in == NULL ||
        weights_in == NULL || mask_out == NULL || aerial_out == NULL ||
        resist_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t N = params->n;
    const uint32_t K = params->n_modes;
    const uint32_t S = params->n_steps;
    const size_t pix = (size_t)N * (size_t)N;
    const size_t fb = pix * sizeof(float);

    const semi_ptr_range outs[] = {
        {mask_out, fb},
        {aerial_out, fb},
        {resist_out, fb},
        {grad_out, grad_out != NULL ? fb : 0u},
        {loss_out, loss_out != NULL ? (size_t)(S + 1u) * sizeof(float) : 0u},
    };
    const semi_ptr_range ins[] = {
        {mask_in, fb},
        {target_in, fb},
        {kernels_in, (size_t)K * pix * 2u * sizeof(float)},
        {weights_in, (size_t)K * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 4u)) return BM_ERR_ARG;

    uint32_t vf = 0u;
    if (!check_finite_f32(mask_in, pix)) vf |= SEMI_ST_NONFINITE;
    if (!check_finite_f32(target_in, pix)) vf |= SEMI_ST_NONFINITE;
    if (!check_finite_f32(kernels_in, (size_t)K * pix * 2u)) vf |= SEMI_ST_NONFINITE;
    for (uint32_t k = 0u; k < K; k++) {
        float w = weights_in[k];
        if (!isfinite(w)) vf |= SEMI_ST_NONFINITE;
        else if (w < 0.0f) vf |= SEMI_ST_RANGE;
    }
    if (vf != 0u) return flags_to_status(vf);

    const semi_c32 *tw = get_cpu_twiddles(N);
    if (tw == NULL) return BM_ERR_MEMORY;

    semi_c32 *m_hat = (semi_c32 *)malloc(pix * sizeof(semi_c32));
    semi_c32 *e_k = (semi_c32 *)malloc((size_t)K * pix * sizeof(semi_c32));
    semi_c32 *g_k = (semi_c32 *)malloc((size_t)K * pix * sizeof(semi_c32));
    float *g_img = (float *)malloc(fb);
    if (m_hat == NULL || e_k == NULL || g_k == NULL || g_img == NULL) {
        free(m_hat);
        free(e_k);
        free(g_k);
        free(g_img);
        return BM_ERR_MEMORY;
    }

    memcpy(mask_out, mask_in, fb);
    const semi_c32 *hk_all = (const semi_c32 *)kernels_in;
    const float alpha = params->resist_alpha;
    const float thresh = params->resist_thresh;
    const float eta = params->step_size;
    const float lam = params->reg_lambda;
    const int do_clamp = (params->flags & BM_SEMI_LITHO_FLAG_UNCLAMPED) == 0u;
    const uint32_t mask_n = N - 1u;
    double last_loss = 0.0;
    double aerial_sum = 0.0;

    for (uint32_t step = 0u; step <= S; step++) {
        for (size_t i = 0u; i < pix; i++) {
            m_hat[i].re = mask_out[i];
            m_hat[i].im = 0.0f;
        }
        cpu_fft2d_batch(m_hat, 1u, N, tw, 0, params->threads);

        for (uint32_t k = 0u; k < K; k++) {
            const semi_c32 *hk = hk_all + (size_t)k * pix;
            semi_c32 *ek = e_k + (size_t)k * pix;
            for (size_t i = 0u; i < pix; i++) {
                ek[i].re = fmaf(hk[i].re, m_hat[i].re, -hk[i].im * m_hat[i].im);
                ek[i].im = fmaf(hk[i].re, m_hat[i].im, hk[i].im * m_hat[i].re);
            }
        }
        cpu_fft2d_batch(e_k, K, N, tw, 1, params->threads);

        double data_loss = 0.0;
        double isum = 0.0;
        for (size_t i = 0u; i < pix; i++) {
            float iv = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                semi_c32 v = e_k[(size_t)k * pix + i];
                iv = fmaf(weights_in[k], fmaf(v.re, v.re, v.im * v.im), iv);
            }
            if (!isfinite(iv)) {
                free(m_hat);
                free(e_k);
                free(g_k);
                free(g_img);
                return BM_ERR_NONFINITE;
            }
            aerial_out[i] = iv;
            isum += (double)iv;
            float rv = litho_sigmoid(alpha * (iv - thresh));
            resist_out[i] = rv;
            float diff = rv - target_in[i];
            data_loss += 0.5 * (double)diff * (double)diff;
            g_img[i] = alpha * diff * rv * (1.0f - rv);
        }
        aerial_sum = isum;

        double reg_loss = 0.0;
        if (lam > 0.0f && (loss_out != NULL || info != NULL)) {
            for (uint32_t y = 0u; y < N; y++) {
                const uint32_t yp = (y + 1u) & mask_n;
                const size_t r0 = (size_t)y * N;
                const size_t r1 = (size_t)yp * N;
                for (uint32_t x = 0u; x < N; x++) {
                    const uint32_t xp = (x + 1u) & mask_n;
                    float mc = mask_out[r0 + x];
                    float dxm = mask_out[r0 + xp] - mc;
                    float dym = mask_out[r1 + x] - mc;
                    reg_loss += 0.5 * (double)lam *
                                ((double)dxm * (double)dxm + (double)dym * (double)dym);
                }
            }
        }
        last_loss = data_loss + reg_loss;
        if (loss_out != NULL) loss_out[step] = (float)last_loss;

        const int need_grad = (step < S) || (grad_out != NULL);
        if (!need_grad) break;

        for (uint32_t k = 0u; k < K; k++) {
            const semi_c32 *ek = e_k + (size_t)k * pix;
            semi_c32 *gk = g_k + (size_t)k * pix;
            for (size_t i = 0u; i < pix; i++) {
                float gi = g_img[i];
                gk[i].re = gi * ek[i].re;
                gk[i].im = gi * ek[i].im;
            }
        }
        cpu_fft2d_batch(g_k, K, N, tw, 0, params->threads);

        for (size_t i = 0u; i < pix; i++) {
            float ar = 0.0f, ai = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float wk = weights_in[k];
                semi_c32 h = hk_all[(size_t)k * pix + i];
                semi_c32 g = g_k[(size_t)k * pix + i];
                // conj(h) * g
                float pr = fmaf(h.re, g.re, h.im * g.im);
                float pi = fmaf(h.re, g.im, -h.im * g.re);
                ar = fmaf(wk, pr, ar);
                ai = fmaf(wk, pi, ai);
            }
            m_hat[i].re = ar;
            m_hat[i].im = ai;
        }
        cpu_fft2d_batch(m_hat, 1u, N, tw, 1, params->threads);

        if (step == S) {
            for (uint32_t y = 0u; y < N; y++) {
                const uint32_t ym = (y - 1u) & mask_n;
                const uint32_t yp = (y + 1u) & mask_n;
                for (uint32_t x = 0u; x < N; x++) {
                    const size_t id = (size_t)y * N + x;
                    float g = 2.0f * m_hat[id].re;
                    if (lam > 0.0f) {
                        const uint32_t xm = (x - 1u) & mask_n;
                        const uint32_t xp = (x + 1u) & mask_n;
                        float lap = mask_out[(size_t)y * N + xm] +
                                    mask_out[(size_t)y * N + xp] +
                                    mask_out[(size_t)ym * N + x] +
                                    mask_out[(size_t)yp * N + x] -
                                    4.0f * mask_out[id];
                        g -= lam * lap;
                    }
                    if (!isfinite(g)) {
                        free(m_hat);
                        free(e_k);
                        free(g_k);
                        free(g_img);
                        return BM_ERR_NONFINITE;
                    }
                    grad_out[id] = g;
                }
            }
            break;
        }

        // Compute full gradient into g_img before updating mask_out in place
        for (uint32_t y = 0u; y < N; y++) {
            const uint32_t ym = (y - 1u) & mask_n;
            const uint32_t yp = (y + 1u) & mask_n;
            for (uint32_t x = 0u; x < N; x++) {
                const size_t id = (size_t)y * N + x;
                float g = 2.0f * m_hat[id].re;
                if (lam > 0.0f) {
                    const uint32_t xm = (x - 1u) & mask_n;
                    const uint32_t xp = (x + 1u) & mask_n;
                    float lap = mask_out[(size_t)y * N + xm] +
                                mask_out[(size_t)y * N + xp] +
                                mask_out[(size_t)ym * N + x] +
                                mask_out[(size_t)yp * N + x] -
                                4.0f * mask_out[id];
                    g -= lam * lap;
                }
                g_img[id] = g;
            }
        }
        for (size_t i = 0u; i < pix; i++) {
            float mv = mask_out[i] - eta * g_img[i];
            if (!isfinite(mv)) {
                free(m_hat);
                free(e_k);
                free(g_k);
                free(g_img);
                return BM_ERR_NONFINITE;
            }
            if (do_clamp) {
                if (mv < 0.0f) mv = 0.0f;
                else if (mv > 1.0f) mv = 1.0f;
            }
            mask_out[i] = mv;
        }
    }

    free(m_hat);
    free(e_k);
    free(g_k);
    free(g_img);

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(aerial_out, pix, &sc, &ss, &pk);
        info->cpu_items = (uint32_t)pix;
        info->iters_used = S;
        info->total_value = last_loss;
        info->aux_value = aerial_sum;
        info->output_rms = (pix > 0u && sc > 0.0) ? sc * sqrt(ss / (double)pix) : 0.0;
        info->output_peak = pk;
    }
    return BM_OK;
}
