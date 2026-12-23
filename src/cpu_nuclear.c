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

#include <baremetal/nuclear.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON nuclear reactor core physics and neutronics
// engine. Emits zero SVE instructions and contains zero Apple compute
// framework calls.

#define NUC_HIDDEN __attribute__((visibility("hidden")))

#define NUC_PI 3.14159265358979323846264338327950288
#define NUC_TWO_PI 6.28318530717958647692528676655900577
#define NUC_FOUR_PI 12.5663706143591729538505735331180115

#define NUC_ST_NONFINITE 1u
#define NUC_ST_RANGE 2u
#define NUC_ST_MEMORY 4u

// Exact Pusa (2011) CRAM-16 poles theta_j, residues alpha_j, and alpha_0 for
// exp(z) on (-inf, 0]: r(z) = alpha_0 + 2 * Re(sum_{j=0}^7 alpha_j / (z - theta_j)).
static const double k_cram16_alpha0 = 2.1248537104952237488e-16;
static const double k_cram16_th_re[8] = {
    -1.0843917078696988026e+01, -5.2649713434426468895e+00,
     5.9481522689511774808e+00,  3.5091036084149180974e+00,
     6.4161776990994341923e+00,  1.4193758971856659786e+00,
     4.9931747377179963991e+00, -1.4139284624888862114e+00,
};
static const double k_cram16_th_im[8] = {
     1.9277446167181652284e+01,  1.6220221473167927305e+01,
     3.5874573620183222829e+00,  8.4361989858843750826e+00,
     1.1941223933701386874e+00,  1.0925363484496722585e+01,
     5.9968817136039422260e+00,  1.3497725698892745389e+01,
};
static const double k_cram16_al_re[8] = {
    -5.0901521865224915650e-07,  2.1151742182466030907e-04,
     1.1339775178483930527e+02,  1.5059585270023467528e+01,
    -6.4500878025539646595e+01, -1.4793007113557999718e+00,
    -6.2518392463207918892e+01,  4.1023136835410021273e-02,
};
static const double k_cram16_al_im[8] = {
    -2.4220017652852287970e-05,  4.3892969647380673918e-03,
     1.0194721704215856450e+02, -5.7514052776421819979e+00,
    -2.2459440762652096026e+02,  1.7686588323782937906e+00,
    -1.1190391094283228480e+01, -1.5743466173455468191e-01,
};

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status Helpers & Scaled Norm Utilities
// ---------------------------------------------------------------------------

static pthread_once_t g_nuc_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_nuc_pcores = 1u;

static void detect_nuc_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_NUCLEAR_MAX_THREADS) cores = BM_NUCLEAR_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_nuc_pcores = cores;
}

NUC_HIDDEN uint32_t bm_nuclear_pcores(void)
{
    pthread_once(&g_nuc_pcores_once, detect_nuc_pcores);
    return g_nuc_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_nuclear_pcores() : requested;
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
    if ((f & NUC_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & NUC_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & NUC_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct nuc_ptr_range {
    const void *ptr;
    size_t len;
} nuc_ptr_range;

static int check_ptr_overlaps(const nuc_ptr_range *outs, size_t n_outs,
                              const nuc_ptr_range *ins, size_t n_ins)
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

static uint32_t scan_f32_flags(const float *a, size_t n, int req_pos,
                               int req_nonneg)
{
    uint32_t flags = 0u;
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t vzero = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vf = vld1q_f32(a + i);
        uint32x4_t vu = vreinterpretq_u32_f32(vf);
        if (vmaxvq_u32(vceqq_u32(vandq_u32(vu, exp_m), exp_m)) != 0u) {
            flags |= NUC_ST_NONFINITE;
            return flags;
        }
        if (req_pos) {
            if (vmaxvq_u32(vcleq_f32(vf, vzero)) != 0u) flags |= NUC_ST_RANGE;
        } else if (req_nonneg) {
            if (vmaxvq_u32(vcltq_f32(vf, vzero)) != 0u) flags |= NUC_ST_RANGE;
        }
    }
    for (; i < n; i++) {
        float v = a[i];
        if (!isfinite(v)) return NUC_ST_NONFINITE;
        if (req_pos && !(v > 0.0f)) flags |= NUC_ST_RANGE;
        else if (req_nonneg && v < 0.0f) flags |= NUC_ST_RANGE;
    }
    return flags;
}

// Overflow-safe harmonic mean 2*a*b / (a+b) for a, b > 0.
static inline float harmonic_mean_f32(float a, float b)
{
    if (a <= b) {
        float r = a / b;
        return a / (0.5f + 0.5f * r);
    }
    float r = b / a;
    return b / (0.5f + 0.5f * r);
}

// Overflow-safe outer-boundary leakage coefficient c_bc (units 1/cm^2) for
// cell diffusion coeff D > 0, mesh width h > 0, and face boundary condition.
static inline float bc_leak_coeff_f32(float d_val, float h, uint32_t bc,
                                      float albedo)
{
    if (bc == BM_NUCLEAR_BC_REFLECTIVE) return 0.0f;
    if (bc == BM_NUCLEAR_BC_ZERO_FLUX) {
        float inv_h2 = 1.0f / (h * h);
        return (2.0f * d_val) * inv_h2;
    }
    float gamma = (bc == BM_NUCLEAR_BC_VACUUM)
                      ? 0.5f
                      : (0.5f * (1.0f - albedo) / (1.0f + albedo));
    if (gamma <= 0.0f) return 0.0f;
    // c_bc = 1 / (h * (1/gamma + h / (2*D)))
    float inv_g = 1.0f / gamma;
    float term = inv_g + (0.5f * h) / d_val;
    return (1.0f / h) / term;
}

// ---------------------------------------------------------------------------
// Parameter Validators (Strict ARG > NONFINITE > RANGE Priority)
// ---------------------------------------------------------------------------

static int check_inv_sq_f32(float h)
{
    float h2 = h * h;
    if (!(h2 > 0.0f) || !isfinite(h2)) return 0;
    float inv = 1.0f / h2;
    return (inv > 0.0f) && isfinite(inv);
}

bm_status bm_nuclear_diff3d_params_check(const bm_nuclear_diff3d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags &
         ~(BM_NUCLEAR_DIFF_FLAG_NO_MG | BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS)) !=
        0u) {
        return BM_ERR_ARG;
    }
    for (int f = 0; f < 6; f++) {
        if (p->bc_type[f] > BM_NUCLEAR_BC_ALBEDO) return BM_ERR_ARG;
    }
    const float fs[] = {p->dx,         p->dy,           p->dz,
                        p->albedo[0],  p->albedo[1],    p->albedo[2],
                        p->albedo[3],  p->albedo[4],    p->albedo[5],
                        p->omega,      p->wielandt_shift, p->tol};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < BM_NUCLEAR_DIFF_MIN_DIM || p->nx > BM_NUCLEAR_DIFF_MAX_DIM ||
        p->ny < BM_NUCLEAR_DIFF_MIN_DIM || p->ny > BM_NUCLEAR_DIFF_MAX_DIM ||
        p->nz < BM_NUCLEAR_DIFF_MIN_DIM || p->nz > BM_NUCLEAR_DIFF_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    uint64_t ncells = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (ncells > BM_NUCLEAR_DIFF_MAX_CELLS) return BM_ERR_RANGE;
    if (p->n_groups < 1u || p->n_groups > BM_NUCLEAR_DIFF_MAX_GROUPS ||
        p->max_outer < 1u || p->max_outer > BM_NUCLEAR_DIFF_MAX_OUTER ||
        p->n_inner > BM_NUCLEAR_DIFF_MAX_INNER ||
        p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !check_inv_sq_f32(p->dx) || !check_inv_sq_f32(p->dy) ||
        !check_inv_sq_f32(p->dz)) {
        return BM_ERR_RANGE;
    }
    for (int f = 0; f < 6; f++) {
        if (p->albedo[f] < 0.0f || p->albedo[f] > 1.0f) return BM_ERR_RANGE;
    }
    if (p->omega < 0.0f || p->omega > 1.95f || p->wielandt_shift < 0.0f ||
        p->wielandt_shift > 0.75f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_nuclear_deplete_params_check(const bm_nuclear_deplete_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_NUCLEAR_DEPLETE_FLAG_CLAMP_NONNEG) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->mode != BM_NUCLEAR_DEPLETE_BATCH_MAT &&
        p->mode != BM_NUCLEAR_DEPLETE_FLUX_LIB) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt)) return BM_ERR_NONFINITE;
    if (p->batch < 1u || p->batch > BM_NUCLEAR_DEPLETE_MAX_BATCH ||
        p->n_nuclides < 1u ||
        p->n_nuclides > BM_NUCLEAR_DEPLETE_MAX_NUCLIDES ||
        p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt > 0.0f)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_nuclear_kinetics_params_check(const bm_nuclear_kinetics_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_NUCLEAR_KIN_FLAG_INIT_EQUIL) != 0u) return BM_ERR_ARG;
    const float fs[] = {p->dt,       p->lambda_gen, p->alpha_doppler,
                        p->kappa_power, p->heat_cap, p->h_cool,
                        p->t_ref};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_NUCLEAR_KIN_MAX_BATCH ||
        p->n_steps < 1u || p->n_steps > BM_NUCLEAR_KIN_MAX_STEPS ||
        p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt > 0.0f) || !(p->lambda_gen > 0.0f) || p->kappa_power < 0.0f ||
        !(p->heat_cap > 0.0f) || p->h_cool < 0.0f || !(p->t_ref > 0.0f)) {
        return BM_ERR_RANGE;
    }
    // Derived-parameter float32 overflow/underflow guards matching GPU.
    float inv_lam = 1.0f / p->lambda_gen;
    float dt_lam = p->dt / p->lambda_gen;
    float kap_m = p->kappa_power / p->heat_cap;
    float hc_m = p->h_cool / p->heat_cap;
    float sq_t0 = sqrtf(p->t_ref);
    if (!isfinite(inv_lam) || !(inv_lam > 0.0f) || !isfinite(dt_lam) ||
        !isfinite(kap_m) || !isfinite(hc_m) || !isfinite(sq_t0) ||
        !(sq_t0 > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_nuclear_nem3d_params_check(const bm_nuclear_nem3d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_NUCLEAR_NEM_FLAG_FIXED_ITERS) != 0u) return BM_ERR_ARG;
    for (int f = 0; f < 6; f++) {
        if (p->bc_type[f] > BM_NUCLEAR_BC_ALBEDO) return BM_ERR_ARG;
    }
    const float fs[] = {p->hx,        p->hy,        p->hz,
                        p->albedo[0], p->albedo[1], p->albedo[2],
                        p->albedo[3], p->albedo[4], p->albedo[5],
                        p->chi1,      p->chi2,      p->omega,
                        p->tol};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < BM_NUCLEAR_NEM_MIN_DIM || p->nx > BM_NUCLEAR_NEM_MAX_DIM ||
        p->ny < BM_NUCLEAR_NEM_MIN_DIM || p->ny > BM_NUCLEAR_NEM_MAX_DIM ||
        p->nz < BM_NUCLEAR_NEM_MIN_DIM || p->nz > BM_NUCLEAR_NEM_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    uint64_t nnodes = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (nnodes > BM_NUCLEAR_NEM_MAX_NODES) return BM_ERR_RANGE;
    if (p->n_cycles < 1u || p->n_cycles > BM_NUCLEAR_NEM_MAX_CYCLES ||
        p->n_cmfd_outer > BM_NUCLEAR_NEM_MAX_OUTER ||
        p->n_cmfd_inner > BM_NUCLEAR_NEM_MAX_INNER ||
        p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->hx > 0.0f) || !(p->hy > 0.0f) || !(p->hz > 0.0f) ||
        !check_inv_sq_f32(p->hx) || !check_inv_sq_f32(p->hy) ||
        !check_inv_sq_f32(p->hz)) {
        return BM_ERR_RANGE;
    }
    for (int f = 0; f < 6; f++) {
        if (p->albedo[f] < 0.0f || p->albedo[f] > 1.0f) return BM_ERR_RANGE;
    }
    if (p->chi1 < 0.0f || p->chi2 < 0.0f || !isfinite(p->chi1 + p->chi2) ||
        p->omega < 0.0f || p->omega > 1.90f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

typedef struct nuc_sub_resolved {
    float dz, a_flow, d_hyd, r_fuel, t_gap, t_clad;
    float r_ci, r_co, h_f, h_fg, t_sat, cp_l;
    float rho_f, rho_g, mu_f, mu_g, k_l, pr_l, beta_l;
    float c0_drift, v_gj, f_rough, gravity;
    float k_fuel0, k_fuel_t, h_gap, k_clad;
    float t_fuel_ref, rho_mod_ref, alpha_doppler, alpha_mod;
    float inv_a_flow, inv_h_fg, inv_cp_l, dz_over_dh;
    float inv_2pi_rco, clad_res_fac, gap_res_fac, inv_4pi_kf0;
    float rho_ratio_m1, mu_ratio_m1, kl_over_dh, pr_pow04, sq_tf_ref;
    float d_in_term;
} nuc_sub_resolved;

static bm_status resolve_subchannel_params(const bm_nuclear_subchannel_params *p,
                                           nuc_sub_resolved *r)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    const float fs[] = {
        p->dz,          p->a_flow,      p->d_hyd,       p->r_fuel,
        p->t_gap,       p->t_clad,      p->h_f,         p->h_fg,
        p->t_sat,       p->cp_l,        p->rho_f,       p->rho_g,
        p->mu_f,        p->mu_g,        p->k_l,         p->pr_l,
        p->beta_l,      p->c0_drift,    p->v_gj,        p->f_rough,
        p->gravity,     p->k_fuel0,     p->k_fuel_t,    p->h_gap,
        p->k_clad,      p->t_fuel_ref,  p->rho_mod_ref, p->alpha_doppler,
        p->alpha_mod};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_NUCLEAR_SUB_MAX_BATCH || p->nz < 1u ||
        p->nz > BM_NUCLEAR_SUB_MAX_NZ || p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dz > 0.0f) || !(p->a_flow > 0.0f) || !(p->d_hyd > 0.0f) ||
        !(p->r_fuel > 0.0f) || p->t_gap < 0.0f || !(p->t_clad > 0.0f) ||
        p->h_f < 0.0f || p->h_fg < 0.0f || p->t_sat < 0.0f || p->cp_l < 0.0f ||
        p->rho_f < 0.0f || p->rho_g < 0.0f || p->mu_f < 0.0f ||
        p->mu_g < 0.0f || p->k_l < 0.0f || p->pr_l < 0.0f || p->beta_l < 0.0f ||
        (p->c0_drift != 0.0f && p->c0_drift < 1.0f) || p->v_gj < 0.0f ||
        p->f_rough < 0.0f || p->gravity < 0.0f || p->k_fuel0 < 0.0f ||
        p->k_fuel_t < 0.0f || p->h_gap < 0.0f || p->k_clad < 0.0f ||
        p->t_fuel_ref < 0.0f || p->rho_mod_ref < 0.0f) {
        return BM_ERR_RANGE;
    }
    r->dz = p->dz;
    r->a_flow = p->a_flow;
    r->d_hyd = p->d_hyd;
    r->r_fuel = p->r_fuel;
    r->t_gap = p->t_gap;
    r->t_clad = p->t_clad;
    r->h_f = p->h_f > 0.0f ? p->h_f : 1.630e6f;
    r->h_fg = p->h_fg > 0.0f ? p->h_fg : 9.660e5f;
    r->t_sat = p->t_sat > 0.0f ? p->t_sat : 617.95f;
    r->cp_l = p->cp_l > 0.0f ? p->cp_l : 8850.0f;
    r->rho_f = p->rho_f > 0.0f ? p->rho_f : 594.4f;
    r->rho_g = p->rho_g > 0.0f ? p->rho_g : 101.9f;
    r->mu_f = p->mu_f > 0.0f ? p->mu_f : 6.80e-5f;
    r->mu_g = p->mu_g > 0.0f ? p->mu_g : 2.31e-5f;
    r->k_l = p->k_l > 0.0f ? p->k_l : 0.459f;
    r->pr_l = p->pr_l > 0.0f ? p->pr_l : 1.31f;
    r->beta_l = p->beta_l;
    r->c0_drift = p->c0_drift > 0.0f ? p->c0_drift : 1.13f;
    r->v_gj = p->v_gj;
    r->f_rough = p->f_rough;
    r->gravity = p->gravity;
    r->k_fuel0 = p->k_fuel0 > 0.0f ? p->k_fuel0 : 3.0f;
    r->k_fuel_t = p->k_fuel_t;
    r->h_gap = p->h_gap > 0.0f ? p->h_gap : 5000.0f;
    r->k_clad = p->k_clad > 0.0f ? p->k_clad : 17.0f;
    r->t_fuel_ref = p->t_fuel_ref > 0.0f ? p->t_fuel_ref : 900.0f;
    r->rho_mod_ref = p->rho_mod_ref > 0.0f ? p->rho_mod_ref : 700.0f;
    r->alpha_doppler = p->alpha_doppler;
    r->alpha_mod = p->alpha_mod;
    if (!(r->rho_g < r->rho_f)) return BM_ERR_RANGE;

    r->r_ci = r->r_fuel + r->t_gap;
    r->r_co = r->r_ci + r->t_clad;
    if (!isfinite(r->r_ci) || !isfinite(r->r_co) || !(r->r_co > r->r_ci)) {
        return BM_ERR_RANGE;
    }
    r->inv_a_flow = 1.0f / r->a_flow;
    r->inv_h_fg = 1.0f / r->h_fg;
    r->inv_cp_l = 1.0f / r->cp_l;
    r->dz_over_dh = r->dz / r->d_hyd;
    float two_pi_rco = (float)NUC_TWO_PI * r->r_co;
    float two_pi_kclad = (float)NUC_TWO_PI * r->k_clad;
    float two_pi_rf_hgap = ((float)NUC_TWO_PI * r->r_fuel) * r->h_gap;
    float four_pi_kf0 = (float)NUC_FOUR_PI * r->k_fuel0;
    float ln_clad = logf(r->r_co / r->r_ci);
    r->inv_2pi_rco = 1.0f / two_pi_rco;
    r->clad_res_fac = ln_clad / two_pi_kclad;
    r->gap_res_fac = 1.0f / two_pi_rf_hgap;
    r->inv_4pi_kf0 = 1.0f / four_pi_kf0;
    r->rho_ratio_m1 = (r->rho_f / r->rho_g) - 1.0f;
    r->mu_ratio_m1 = (r->mu_f / r->mu_g) - 1.0f;
    r->kl_over_dh = r->k_l / r->d_hyd;
    r->pr_pow04 = powf(r->pr_l, 0.4f);
    r->sq_tf_ref = sqrtf(r->t_fuel_ref);
    float d_in = r->d_hyd / 0.0254f;
    r->d_in_term = 0.2664f + 0.8357f * expf(-3.151f * (d_in > 10.0f ? 10.0f : d_in));

    const float derived[] = {
        r->inv_a_flow,  r->inv_h_fg,      r->inv_cp_l,     r->dz_over_dh,
        r->inv_2pi_rco, r->clad_res_fac,  r->gap_res_fac,  r->inv_4pi_kf0,
        r->rho_ratio_m1, r->mu_ratio_m1,  r->kl_over_dh,   r->pr_pow04,
        r->sq_tf_ref,   r->d_in_term};
    for (size_t i = 0u; i < sizeof(derived) / sizeof(derived[0]); i++) {
        if (!isfinite(derived[i])) return BM_ERR_RANGE;
    }
    if (!(r->inv_a_flow > 0.0f) || !(r->inv_h_fg > 0.0f) ||
        !(r->inv_cp_l > 0.0f) || !(r->inv_2pi_rco > 0.0f) ||
        !(r->gap_res_fac > 0.0f) || !(r->inv_4pi_kf0 > 0.0f) ||
        !(r->kl_over_dh > 0.0f) || !(r->pr_pow04 > 0.0f)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_nuclear_subchannel_params_check(const bm_nuclear_subchannel_params *p)
{
    nuc_sub_resolved tmp;
    return resolve_subchannel_params(p, &tmp);
}

bm_status bm_nuclear_adjoint_params_check(const bm_nuclear_adjoint_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags &
         ~(BM_NUCLEAR_DIFF_FLAG_NO_MG | BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS)) !=
        0u) {
        return BM_ERR_ARG;
    }
    for (int f = 0; f < 6; f++) {
        if (p->bc_type[f] > BM_NUCLEAR_BC_ALBEDO) return BM_ERR_ARG;
    }
    const float fs[] = {p->dx,        p->dy,        p->dz,
                        p->albedo[0], p->albedo[1], p->albedo[2],
                        p->albedo[3], p->albedo[4], p->albedo[5],
                        p->keff_fwd,  p->beta_phys, p->omega,
                        p->tol};
    for (size_t i = 0u; i < sizeof(fs) / sizeof(fs[0]); i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < BM_NUCLEAR_DIFF_MIN_DIM || p->nx > BM_NUCLEAR_DIFF_MAX_DIM ||
        p->ny < BM_NUCLEAR_DIFF_MIN_DIM || p->ny > BM_NUCLEAR_DIFF_MAX_DIM ||
        p->nz < BM_NUCLEAR_DIFF_MIN_DIM || p->nz > BM_NUCLEAR_DIFF_MAX_DIM) {
        return BM_ERR_RANGE;
    }
    uint64_t ncells = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (ncells > BM_NUCLEAR_DIFF_MAX_CELLS) return BM_ERR_RANGE;
    if (p->n_groups < 1u || p->n_groups > BM_NUCLEAR_DIFF_MAX_GROUPS ||
        p->n_perturbs > BM_NUCLEAR_ADJ_MAX_PERTURBS || p->max_outer < 1u ||
        p->max_outer > BM_NUCLEAR_DIFF_MAX_OUTER ||
        p->n_inner > BM_NUCLEAR_DIFF_MAX_INNER ||
        p->threads > BM_NUCLEAR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !check_inv_sq_f32(p->dx) || !check_inv_sq_f32(p->dy) ||
        !check_inv_sq_f32(p->dz)) {
        return BM_ERR_RANGE;
    }
    for (int f = 0; f < 6; f++) {
        if (p->albedo[f] < 0.0f || p->albedo[f] > 1.0f) return BM_ERR_RANGE;
    }
    if (p->keff_fwd < 0.0f || p->beta_phys < 0.0f || p->omega < 0.0f ||
        p->omega > 1.95f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared 3D Multi-Group Diffusion Operator & Galerkin Multigrid Engine
// Used by Pillar 1 (Forward k_eff) and Pillar 6 (Adjoint Importance).
// ---------------------------------------------------------------------------

#define NUC_MG_MAX_LEVELS 5u

typedef struct nuc_op_cell {
    float cxp;
    float cyp;
    float czp;
    float diag;
} nuc_op_cell;

typedef struct nuc_mg_level {
    uint32_t nx, ny, nz;
    size_t ncells;
    nuc_op_cell *op; // [G * ncells]
    float *rowsum;   // [G * ncells] (sigma_r + bc terms >= 0)
    float *u;        // [ncells] temporary solution / error
    float *rhs;      // [ncells] temporary RHS / residual
    float *nsf;      // [G * ncells] coarsest only (for FMG warm-start)
    float *ss;       // [G * G * ncells] coarsest only (for FMG warm-start)
} nuc_mg_level;

static void nuc_mg_free(nuc_mg_level *lvs, uint32_t n_lv)
{
    for (uint32_t lv = 0u; lv < n_lv; lv++) {
        free(lvs[lv].op);
        free(lvs[lv].rowsum);
        free(lvs[lv].u);
        free(lvs[lv].rhs);
        free(lvs[lv].nsf);
        free(lvs[lv].ss);
    }
}

typedef struct nuc_rbsor_ctx {
    const nuc_op_cell *op;
    const float *rhs;
    float *u;
    uint32_t nx, ny, nz;
    uint32_t color;
    float omega;
    uint32_t parts;
} nuc_rbsor_ctx;

static void rbsor_part(void *vctx, uint32_t idx)
{
    nuc_rbsor_ctx *c = (nuc_rbsor_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    uint32_t z_beg = (nz * idx) / c->parts;
    uint32_t z_end = (nz * (idx + 1u)) / c->parts;
    size_t xy = (size_t)nx * ny;
    const nuc_op_cell *op = c->op;
    const float *rhs = c->rhs;
    float *u = c->u;
    float om = c->omega;
    float omm1 = 1.0f - om;
    uint32_t col = c->color;

    for (uint32_t iz = z_beg; iz < z_end; iz++) {
        size_t zb = (size_t)iz * xy;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            size_t rb = zb + (size_t)iy * nx;
            uint32_t x0 = (col ^ iz ^ iy) & 1u;
            for (uint32_t ix = x0; ix < nx; ix += 2u) {
                size_t id = rb + ix;
                nuc_op_cell cell = op[id];
                float nb = 0.0f;
                if (ix > 0u) nb += op[id - 1u].cxp * u[id - 1u];
                if (ix + 1u < nx) nb += cell.cxp * u[id + 1u];
                if (iy > 0u) nb += op[id - nx].cyp * u[id - nx];
                if (iy + 1u < ny) nb += cell.cyp * u[id + nx];
                if (iz > 0u) nb += op[id - xy].czp * u[id - xy];
                if (iz + 1u < nz) nb += cell.czp * u[id + xy];
                float unew = (rhs[id] + nb) / cell.diag;
                u[id] = omm1 * u[id] + om * unew;
            }
        }
    }
}

static void run_rbsor_sweeps(const nuc_op_cell *op, const float *rhs, float *u,
                             uint32_t nx, uint32_t ny, uint32_t nz,
                             uint32_t sweeps, float omega, uint32_t threads)
{
    uint32_t parts = resolve_threads(threads, nz, 2u);
    if ((size_t)nx * ny * nz < 4096u) parts = 1u;
    for (uint32_t s = 0u; s < sweeps; s++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            nuc_rbsor_ctx ctx = {op, rhs, u, nx, ny, nz, col, omega, parts};
            if (parts > 1u) bm_sme_pool_run(rbsor_part, &ctx, parts);
            else rbsor_part(&ctx, 0u);
        }
    }
}

static void mg_restrict_res(const nuc_op_cell *op_f, const float *u_f,
                            const float *rhs_f, uint32_t nxf, uint32_t nyf,
                            uint32_t nzf, float *rhs_c, uint32_t nxc,
                            uint32_t nyc, uint32_t nzc)
{
    size_t xyf = (size_t)nxf * nyf;
    size_t xyc = (size_t)nxc * nyc;
    for (uint32_t cz = 0u; cz < nzc; cz++) {
        uint32_t fz0 = cz * 2u;
        uint32_t fz1 = fz0 + 2u <= nzf ? fz0 + 2u : nzf;
        for (uint32_t cy = 0u; cy < nyc; cy++) {
            uint32_t fy0 = cy * 2u;
            uint32_t fy1 = fy0 + 2u <= nyf ? fy0 + 2u : nyf;
            for (uint32_t cx = 0u; cx < nxc; cx++) {
                uint32_t fx0 = cx * 2u;
                uint32_t fx1 = fx0 + 2u <= nxf ? fx0 + 2u : nxf;
                float sum = 0.0f;
                for (uint32_t fz = fz0; fz < fz1; fz++) {
                    size_t zb = (size_t)fz * xyf;
                    for (uint32_t fy = fy0; fy < fy1; fy++) {
                        size_t rb = zb + (size_t)fy * nxf;
                        for (uint32_t fx = fx0; fx < fx1; fx++) {
                            size_t id = rb + fx;
                            nuc_op_cell cell = op_f[id];
                            float nb = 0.0f;
                            if (fx > 0u) nb += op_f[id - 1u].cxp * u_f[id - 1u];
                            if (fx + 1u < nxf) nb += cell.cxp * u_f[id + 1u];
                            if (fy > 0u) nb += op_f[id - nxf].cyp * u_f[id - nxf];
                            if (fy + 1u < nyf) nb += cell.cyp * u_f[id + nxf];
                            if (fz > 0u) nb += op_f[id - xyf].czp * u_f[id - xyf];
                            if (fz + 1u < nzf) nb += cell.czp * u_f[id + xyf];
                            sum += rhs_f[id] - (cell.diag * u_f[id] - nb);
                        }
                    }
                }
                rhs_c[(size_t)cz * xyc + (size_t)cy * nxc + cx] = sum;
            }
        }
    }
}

static void mg_prolong_add(float *u_f, uint32_t nxf, uint32_t nyf, uint32_t nzf,
                           const float *u_c, uint32_t nxc, uint32_t nyc)
{
    size_t xyf = (size_t)nxf * nyf;
    size_t xyc = (size_t)nxc * nyc;
    for (uint32_t fz = 0u; fz < nzf; fz++) {
        size_t cz_b = (size_t)(fz >> 1) * xyc;
        size_t fz_b = (size_t)fz * xyf;
        for (uint32_t fy = 0u; fy < nyf; fy++) {
            size_t cy_b = cz_b + (size_t)(fy >> 1) * nxc;
            size_t fy_b = fz_b + (size_t)fy * nxf;
            for (uint32_t fx = 0u; fx < nxf; fx++) {
                u_f[fy_b + fx] += u_c[cy_b + (fx >> 1)];
            }
        }
    }
}

static void mg_vcycle_group(nuc_mg_level *lvs, uint32_t n_lv, uint32_t g,
                            float *phi_g, const float *rhs_g, uint32_t n_pre,
                            uint32_t n_post, float omega, uint32_t threads)
{
    const nuc_op_cell *op0 = lvs[0].op + (size_t)g * lvs[0].ncells;
    run_rbsor_sweeps(op0, rhs_g, phi_g, lvs[0].nx, lvs[0].ny, lvs[0].nz, n_pre,
                     omega, threads);
    if (n_lv <= 1u) {
        if (n_post > 0u) {
            run_rbsor_sweeps(op0, rhs_g, phi_g, lvs[0].nx, lvs[0].ny, lvs[0].nz,
                             n_post, omega, threads);
        }
        return;
    }

    // Restrict down the V-cycle
    for (uint32_t lv = 0u; lv + 1u < n_lv; lv++) {
        const nuc_op_cell *opf = lvs[lv].op + (size_t)g * lvs[lv].ncells;
        const float *uf = (lv == 0u) ? phi_g : lvs[lv].u;
        const float *rf = (lv == 0u) ? rhs_g : lvs[lv].rhs;
        mg_restrict_res(opf, uf, rf, lvs[lv].nx, lvs[lv].ny, lvs[lv].nz,
                        lvs[lv + 1u].rhs, lvs[lv + 1u].nx, lvs[lv + 1u].ny,
                        lvs[lv + 1u].nz);
        memset(lvs[lv + 1u].u, 0, lvs[lv + 1u].ncells * sizeof(float));
        if (lv + 2u < n_lv) {
            const nuc_op_cell *opc =
                lvs[lv + 1u].op + (size_t)g * lvs[lv + 1u].ncells;
            run_rbsor_sweeps(opc, lvs[lv + 1u].rhs, lvs[lv + 1u].u,
                             lvs[lv + 1u].nx, lvs[lv + 1u].ny, lvs[lv + 1u].nz,
                             2u, omega, threads);
        }
    }

    // Coarsest solve
    uint32_t c_lv = n_lv - 1u;
    const nuc_op_cell *op_c = lvs[c_lv].op + (size_t)g * lvs[c_lv].ncells;
    run_rbsor_sweeps(op_c, lvs[c_lv].rhs, lvs[c_lv].u, lvs[c_lv].nx,
                     lvs[c_lv].ny, lvs[c_lv].nz, 12u, omega, 1u);

    // Prolongate up the V-cycle
    for (uint32_t lv = n_lv - 1u; lv > 0u; lv--) {
        float *uf = (lv == 1u) ? phi_g : lvs[lv - 1u].u;
        const float *rf = (lv == 1u) ? rhs_g : lvs[lv - 1u].rhs;
        const nuc_op_cell *opf =
            lvs[lv - 1u].op + (size_t)g * lvs[lv - 1u].ncells;
        mg_prolong_add(uf, lvs[lv - 1u].nx, lvs[lv - 1u].ny, lvs[lv - 1u].nz,
                       lvs[lv].u, lvs[lv].nx, lvs[lv].ny);
        uint32_t sw = (lv == 1u) ? n_post : 2u;
        if (sw > 0u) {
            run_rbsor_sweeps(opf, rf, uf, lvs[lv - 1u].nx, lvs[lv - 1u].ny,
                             lvs[lv - 1u].nz, sw, omega, threads);
        }
    }
}

static bm_status build_diff_mg_hierarchy(
    const float *d_in, const float *sr_in, const float *nsf_in,
    const float *ss_in, uint32_t nx, uint32_t ny, uint32_t nz, uint32_t G,
    float dx, float dy, float dz, const uint32_t bc_type[6],
    const float albedo[6], int use_mg, nuc_mg_level *lvs, uint32_t *n_lv_out)
{
    memset(lvs, 0, NUC_MG_MAX_LEVELS * sizeof(nuc_mg_level));
    uint32_t n_lv = 1u;
    lvs[0].nx = nx;
    lvs[0].ny = ny;
    lvs[0].nz = nz;
    lvs[0].ncells = (size_t)nx * ny * nz;
    if (use_mg) {
        while (n_lv < NUC_MG_MAX_LEVELS) {
            uint32_t px = lvs[n_lv - 1u].nx;
            uint32_t py = lvs[n_lv - 1u].ny;
            uint32_t pz = lvs[n_lv - 1u].nz;
            if (px <= 8u && py <= 8u && pz <= 8u) break;
            uint32_t cx = (px + 1u) >> 1;
            uint32_t cy = (py + 1u) >> 1;
            uint32_t cz = (pz + 1u) >> 1;
            if (cx < 2u || cy < 2u || cz < 2u) break;
            lvs[n_lv].nx = cx;
            lvs[n_lv].ny = cy;
            lvs[n_lv].nz = cz;
            lvs[n_lv].ncells = (size_t)cx * cy * cz;
            n_lv++;
        }
    }

    for (uint32_t lv = 0u; lv < n_lv; lv++) {
        size_t nc = lvs[lv].ncells;
        lvs[lv].op = (nuc_op_cell *)malloc((size_t)G * nc * sizeof(nuc_op_cell));
        lvs[lv].rowsum = (float *)malloc((size_t)G * nc * sizeof(float));
        if (lv > 0u) {
            lvs[lv].u = (float *)malloc(nc * sizeof(float));
            lvs[lv].rhs = (float *)malloc(nc * sizeof(float));
        }
        if (lvs[lv].op == NULL || lvs[lv].rowsum == NULL ||
            (lv > 0u && (lvs[lv].u == NULL || lvs[lv].rhs == NULL))) {
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_MEMORY;
        }
    }

    // Build level 0 operator
    float inv_dx2 = 1.0f / (dx * dx);
    float inv_dy2 = 1.0f / (dy * dy);
    float inv_dz2 = 1.0f / (dz * dz);
    size_t xy = (size_t)nx * ny;
    size_t nc0 = lvs[0].ncells;

    for (uint32_t g = 0u; g < G; g++) {
        const float *dg = d_in + (size_t)g * nc0;
        const float *srg = sr_in + (size_t)g * nc0;
        nuc_op_cell *opg = lvs[0].op + (size_t)g * nc0;
        float *rsg = lvs[0].rowsum + (size_t)g * nc0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            size_t zb = (size_t)iz * xy;
            for (uint32_t iy = 0u; iy < ny; iy++) {
                size_t rb = zb + (size_t)iy * nx;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = rb + ix;
                    float dc = dg[id];
                    float cxm =
                        ix > 0u ? harmonic_mean_f32(dc, dg[id - 1u]) * inv_dx2
                                : 0.0f;
                    float cxp = ix + 1u < nx
                                    ? harmonic_mean_f32(dc, dg[id + 1u]) *
                                          inv_dx2
                                    : 0.0f;
                    float cym =
                        iy > 0u ? harmonic_mean_f32(dc, dg[id - nx]) * inv_dy2
                                : 0.0f;
                    float cyp = iy + 1u < ny
                                    ? harmonic_mean_f32(dc, dg[id + nx]) *
                                          inv_dy2
                                    : 0.0f;
                    float czm =
                        iz > 0u ? harmonic_mean_f32(dc, dg[id - xy]) * inv_dz2
                                : 0.0f;
                    float czp = iz + 1u < nz
                                    ? harmonic_mean_f32(dc, dg[id + xy]) *
                                          inv_dz2
                                    : 0.0f;
                    float rs = srg[id];
                    if (ix == 0u) {
                        rs += bc_leak_coeff_f32(dc, dx, bc_type[0], albedo[0]);
                    }
                    if (ix + 1u == nx) {
                        rs += bc_leak_coeff_f32(dc, dx, bc_type[1], albedo[1]);
                    }
                    if (iy == 0u) {
                        rs += bc_leak_coeff_f32(dc, dy, bc_type[2], albedo[2]);
                    }
                    if (iy + 1u == ny) {
                        rs += bc_leak_coeff_f32(dc, dy, bc_type[3], albedo[3]);
                    }
                    if (iz == 0u) {
                        rs += bc_leak_coeff_f32(dc, dz, bc_type[4], albedo[4]);
                    }
                    if (iz + 1u == nz) {
                        rs += bc_leak_coeff_f32(dc, dz, bc_type[5], albedo[5]);
                    }
                    float diag = rs + cxm + cxp + cym + cyp + czm + czp;
                    if (!(diag > 0.0f) || !isfinite(diag) || !isfinite(rs) ||
                        !isfinite(cxp) || !isfinite(cyp) || !isfinite(czp)) {
                        nuc_mg_free(lvs, n_lv);
                        return BM_ERR_RANGE;
                    }
                    opg[id] = (nuc_op_cell){cxp, cyp, czp, diag};
                    rsg[id] = rs;
                }
            }
        }
    }

    // Build exact Galerkin piecewise-constant coarse operators
    for (uint32_t lv = 1u; lv < n_lv; lv++) {
        uint32_t nxf = lvs[lv - 1u].nx, nyf = lvs[lv - 1u].ny,
                 nzf = lvs[lv - 1u].nz;
        uint32_t nxc = lvs[lv].nx, nyc = lvs[lv].ny, nzc = lvs[lv].nz;
        size_t xyf = (size_t)nxf * nyf, xyc = (size_t)nxc * nyc;
        size_t ncf = lvs[lv - 1u].ncells, ncc = lvs[lv].ncells;
        for (uint32_t g = 0u; g < G; g++) {
            const nuc_op_cell *opf = lvs[lv - 1u].op + (size_t)g * ncf;
            const float *rsf = lvs[lv - 1u].rowsum + (size_t)g * ncf;
            nuc_op_cell *opc = lvs[lv].op + (size_t)g * ncc;
            float *rsc = lvs[lv].rowsum + (size_t)g * ncc;
            for (uint32_t cz = 0u; cz < nzc; cz++) {
                uint32_t fz0 = cz * 2u;
                uint32_t fz1 = fz0 + 2u <= nzf ? fz0 + 2u : nzf;
                for (uint32_t cy = 0u; cy < nyc; cy++) {
                    uint32_t fy0 = cy * 2u;
                    uint32_t fy1 = fy0 + 2u <= nyf ? fy0 + 2u : nyf;
                    for (uint32_t cx = 0u; cx < nxc; cx++) {
                        uint32_t fx0 = cx * 2u;
                        uint32_t fx1 = fx0 + 2u <= nxf ? fx0 + 2u : nxf;
                        float cxp = 0.0f, cyp = 0.0f, czp = 0.0f, rs = 0.0f;
                        for (uint32_t fz = fz0; fz < fz1; fz++) {
                            size_t zb = (size_t)fz * xyf;
                            for (uint32_t fy = fy0; fy < fy1; fy++) {
                                size_t rb = zb + (size_t)fy * nxf;
                                for (uint32_t fx = fx0; fx < fx1; fx++) {
                                    rs += rsf[rb + fx];
                                }
                                if (cx + 1u < nxc && fx1 - 1u < nxf) {
                                    cxp += opf[rb + (fx1 - 1u)].cxp;
                                }
                            }
                            if (cy + 1u < nyc && fy1 - 1u < nyf) {
                                size_t rb = zb + (size_t)(fy1 - 1u) * nxf;
                                for (uint32_t fx = fx0; fx < fx1; fx++) {
                                    cyp += opf[rb + fx].cyp;
                                }
                            }
                        }
                        if (cz + 1u < nzc && fz1 - 1u < nzf) {
                            size_t zb = (size_t)(fz1 - 1u) * xyf;
                            for (uint32_t fy = fy0; fy < fy1; fy++) {
                                size_t rb = zb + (size_t)fy * nxf;
                                for (uint32_t fx = fx0; fx < fx1; fx++) {
                                    czp += opf[rb + fx].czp;
                                }
                            }
                        }
                        size_t cid = (size_t)cz * xyc + (size_t)cy * nxc + cx;
                        opc[cid] = (nuc_op_cell){cxp, cyp, czp, 0.0f};
                        rsc[cid] = rs;
                    }
                }
            }
            // Populate coarse diag from exact rowsum + 6 face couplings
            for (uint32_t cz = 0u; cz < nzc; cz++) {
                size_t zb = (size_t)cz * xyc;
                for (uint32_t cy = 0u; cy < nyc; cy++) {
                    size_t rb = zb + (size_t)cy * nxc;
                    for (uint32_t cx = 0u; cx < nxc; cx++) {
                        size_t cid = rb + cx;
                        float cxm = cx > 0u ? opc[cid - 1u].cxp : 0.0f;
                        float cym = cy > 0u ? opc[cid - nxc].cyp : 0.0f;
                        float czm = cz > 0u ? opc[cid - xyc].czp : 0.0f;
                        float diag = rsc[cid] + cxm + opc[cid].cxp + cym +
                                     opc[cid].cyp + czm + opc[cid].czp;
                        if (!(diag > 0.0f) || !isfinite(diag)) {
                            nuc_mg_free(lvs, n_lv);
                            return BM_ERR_RANGE;
                        }
                        opc[cid].diag = diag;
                    }
                }
            }
        }
    }

    // Build coarsest-level Galerkin nsf and ss for FMG eigenvalue warm-start
    if (n_lv > 1u && nsf_in != NULL) {
        uint32_t clv = n_lv - 1u;
        uint32_t nxc = lvs[clv].nx, nyc = lvs[clv].ny, nzc = lvs[clv].nz;
        size_t ncc = lvs[clv].ncells, xyc = (size_t)nxc * nyc;
        lvs[clv].nsf = (float *)calloc((size_t)G * ncc, sizeof(float));
        if (ss_in != NULL) {
            lvs[clv].ss =
                (float *)calloc((size_t)G * G * ncc, sizeof(float));
        }
        if (lvs[clv].nsf == NULL || (ss_in != NULL && lvs[clv].ss == NULL)) {
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_MEMORY;
        }
        uint32_t sh = clv;
        for (uint32_t fz = 0u; fz < nz; fz++) {
            uint32_t cz = fz >> sh;
            if (cz >= nzc) cz = nzc - 1u;
            size_t fzb = (size_t)fz * xy;
            for (uint32_t fy = 0u; fy < ny; fy++) {
                uint32_t cy = fy >> sh;
                if (cy >= nyc) cy = nyc - 1u;
                size_t frb = fzb + (size_t)fy * nx;
                for (uint32_t fx = 0u; fx < nx; fx++) {
                    uint32_t cx = fx >> sh;
                    if (cx >= nxc) cx = nxc - 1u;
                    size_t fid = frb + fx;
                    size_t cid = (size_t)cz * xyc + (size_t)cy * nxc + cx;
                    for (uint32_t g = 0u; g < G; g++) {
                        lvs[clv].nsf[(size_t)g * ncc + cid] +=
                            nsf_in[(size_t)g * nc0 + fid];
                    }
                    if (ss_in != NULL) {
                        for (uint32_t gf = 0u; gf < G; gf++) {
                            for (uint32_t gt = 0u; gt < G; gt++) {
                                if (gf == gt) continue;
                                size_t m = (size_t)gf * G + gt;
                                lvs[clv].ss[m * ncc + cid] +=
                                    ss_in[m * nc0 + fid];
                            }
                        }
                    }
                }
            }
        }
    }

    *n_lv_out = n_lv;
    return BM_OK;
}

// Compute max relative eigenvalue residual ||L*phi - (1/k)*F*phi||_2 / ||(1/k)*F*phi||_2
static double compute_diff_residual(const nuc_op_cell *op, const float *nsf,
                                    const float *ss, const float *chi,
                                    const float *phi, double keff, uint32_t nx,
                                    uint32_t ny, uint32_t nz, uint32_t G,
                                    int is_adjoint)
{
    size_t xy = (size_t)nx * ny;
    size_t nc = xy * nz;
    double inv_k = 1.0 / keff;
    double num = 0.0, den = 0.0;
    for (uint32_t iz = 0u; iz < nz; iz++) {
        size_t zb = (size_t)iz * xy;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            size_t rb = zb + (size_t)iy * nx;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t id = rb + ix;
                double sf = 0.0;
                if (!is_adjoint) {
                    for (uint32_t gp = 0u; gp < G; gp++) {
                        sf += (double)nsf[(size_t)gp * nc + id] *
                              (double)phi[(size_t)gp * nc + id];
                    }
                } else {
                    for (uint32_t gp = 0u; gp < G; gp++) {
                        sf += (double)chi[gp] *
                              (double)phi[(size_t)gp * nc + id];
                    }
                }
                for (uint32_t g = 0u; g < G; g++) {
                    const nuc_op_cell *opg = op + (size_t)g * nc;
                    const float *phig = phi + (size_t)g * nc;
                    nuc_op_cell cell = opg[id];
                    double nb = 0.0;
                    if (ix > 0u) nb += (double)opg[id - 1u].cxp * phig[id - 1u];
                    if (ix + 1u < nx) nb += (double)cell.cxp * phig[id + 1u];
                    if (iy > 0u) nb += (double)opg[id - nx].cyp * phig[id - nx];
                    if (iy + 1u < ny) nb += (double)cell.cyp * phig[id + nx];
                    if (iz > 0u) nb += (double)opg[id - xy].czp * phig[id - xy];
                    if (iz + 1u < nz) nb += (double)cell.czp * phig[id + xy];
                    double lphi = (double)cell.diag * phig[id] - nb;
                    if (ss != NULL) {
                        for (uint32_t gp = 0u; gp < G; gp++) {
                            if (gp == g) continue;
                            size_t m = is_adjoint ? ((size_t)g * G + gp)
                                                  : ((size_t)gp * G + g);
                            lphi -= (double)ss[m * nc + id] *
                                    (double)phi[(size_t)gp * nc + id];
                        }
                    }
                    double fphi = inv_k *
                                  (is_adjoint
                                       ? (double)nsf[(size_t)g * nc + id]
                                       : (double)chi[g]) *
                                  sf;
                    double r = lphi - fphi;
                    num += r * r;
                    den += fphi * fphi;
                }
            }
        }
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Pillar 1: 3D Multi-Group Neutron Diffusion k_eff Eigenvalue Solver
// ---------------------------------------------------------------------------

bm_status bm_cpu_nuclear_diff3d_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s_in, const float *chi_in, const float *phi_init,
    float *phi_out, float *power_out, float *keff_out, float *res_out,
    const bm_nuclear_diff3d_params *params, bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_diff3d_params_check(params);
    if (st != BM_OK) return st;
    if (d_in == NULL || sigma_r_in == NULL || nu_sigma_f_in == NULL ||
        chi_in == NULL || phi_out == NULL || keff_out == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    uint32_t G = params->n_groups;
    size_t nc = (size_t)nx * ny * nz;
    size_t gnc = (size_t)G * nc;
    size_t g2nc = (size_t)G * G * nc;

    const nuc_ptr_range outs[] = {
        {phi_out, gnc * sizeof(float)},
        {power_out, power_out != NULL ? nc * sizeof(float) : 0u},
        {keff_out, sizeof(float)},
        {res_out, res_out != NULL ? sizeof(float) : 0u},
    };
    const nuc_ptr_range ins[] = {
        {d_in, gnc * sizeof(float)},
        {sigma_r_in, gnc * sizeof(float)},
        {nu_sigma_f_in, gnc * sizeof(float)},
        {sigma_s_in, sigma_s_in != NULL ? g2nc * sizeof(float) : 0u},
        {chi_in, (size_t)G * sizeof(float)},
        {phi_init, phi_init != NULL ? gnc * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;

    // Validate all inputs strictly with NONFINITE > RANGE priority
    uint32_t fl = 0u;
    fl |= scan_f32_flags(d_in, gnc, 1, 0);
    fl |= scan_f32_flags(sigma_r_in, gnc, 0, 1);
    fl |= scan_f32_flags(nu_sigma_f_in, gnc, 0, 1);
    if (sigma_s_in != NULL) fl |= scan_f32_flags(sigma_s_in, g2nc, 0, 1);
    fl |= scan_f32_flags(chi_in, G, 0, 1);
    if (phi_init != NULL) fl |= scan_f32_flags(phi_init, gnc, 0, 1);
    if (fl != 0u) return flags_to_status(fl);

    double chi_sum = 0.0;
    for (uint32_t g = 0u; g < G; g++) chi_sum += (double)chi_in[g];
    if (!(chi_sum > 0.0) || !isfinite(chi_sum)) return BM_ERR_RANGE;

    double nsf_sum = 0.0;
    for (size_t i = 0u; i < gnc; i++) nsf_sum += (double)nu_sigma_f_in[i];
    if (!(nsf_sum > 0.0) || !isfinite(nsf_sum)) return BM_ERR_RANGE;

    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;
    int fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    float omega = params->omega == 0.0f ? 1.35f : params->omega;
    double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;

    nuc_mg_level lvs[NUC_MG_MAX_LEVELS];
    uint32_t n_lv = 0u;
    st = build_diff_mg_hierarchy(d_in, sigma_r_in, nu_sigma_f_in, sigma_s_in,
                                 nx, ny, nz, G, params->dx, params->dy,
                                 params->dz, params->bc_type, params->albedo,
                                 use_mg, lvs, &n_lv);
    if (st != BM_OK) return st;

    float *sf_cur = (float *)malloc(nc * sizeof(float));
    float *sf_new = (float *)malloc(nc * sizeof(float));
    float *rhs_g = (float *)malloc(nc * sizeof(float));
    if (sf_cur == NULL || sf_new == NULL || rhs_g == NULL) {
        free(sf_cur);
        free(sf_new);
        free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_MEMORY;
    }

    double keff = 1.0;

    // Optional coarsest-level FMG warm-start when phi_init == NULL and n_lv > 1
    if (phi_init != NULL) {
        double psum = 0.0;
        for (size_t i = 0u; i < gnc; i++) {
            phi_out[i] = phi_init[i];
            psum += (double)phi_init[i] * (double)phi_init[i];
        }
        if (!(psum > 0.0) || !isfinite(psum)) {
            free(sf_cur);
            free(sf_new);
            free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_RANGE;
        }
        float inv_rms = (float)(1.0 / sqrt(psum / (double)gnc));
        for (size_t i = 0u; i < gnc; i++) phi_out[i] *= inv_rms;
    } else if (n_lv > 1u) {
        uint32_t clv = n_lv - 1u;
        size_t ncc = lvs[clv].ncells;
        float *cphi = (float *)malloc((size_t)G * ncc * sizeof(float));
        float *csf = (float *)malloc(ncc * sizeof(float));
        float *crhs = (float *)malloc(ncc * sizeof(float));
        if (cphi == NULL || csf == NULL || crhs == NULL) {
            free(cphi);
            free(csf);
            free(crhs);
            free(sf_cur);
            free(sf_new);
            free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < (size_t)G * ncc; i++) cphi[i] = 1.0f;
        for (uint32_t it = 0u; it < 28u; it++) {
            double s_old = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                double s = 0.0;
                for (uint32_t g = 0u; g < G; g++) {
                    s += (double)lvs[clv].nsf[(size_t)g * ncc + c] *
                         (double)cphi[(size_t)g * ncc + c];
                }
                csf[c] = (float)s;
                s_old += s;
            }
            if (!(s_old > 0.0) || !isfinite(s_old)) break;
            float inv_k = (float)(1.0 / keff);
            for (uint32_t g = 0u; g < G; g++) {
                float cg = chi_in[g] * inv_k;
                for (size_t c = 0u; c < ncc; c++) {
                    float q = cg * csf[c];
                    if (lvs[clv].ss != NULL) {
                        for (uint32_t gp = 0u; gp < G; gp++) {
                            if (gp == g) continue;
                            q += lvs[clv].ss[((size_t)gp * G + g) * ncc + c] *
                                 cphi[(size_t)gp * ncc + c];
                        }
                    }
                    crhs[c] = q;
                }
                run_rbsor_sweeps(lvs[clv].op + (size_t)g * ncc, crhs,
                                 cphi + (size_t)g * ncc, lvs[clv].nx,
                                 lvs[clv].ny, lvs[clv].nz, 6u, omega, 1u);
            }
            double s_new = 0.0, p2 = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                double s = 0.0;
                for (uint32_t g = 0u; g < G; g++) {
                    float v = cphi[(size_t)g * ncc + c];
                    s += (double)lvs[clv].nsf[(size_t)g * ncc + c] * (double)v;
                    p2 += (double)v * (double)v;
                }
                s_new += s;
            }
            if (!(s_new > 0.0) || !(p2 > 0.0)) break;
            keff *= s_new / s_old;
            float inv_rms = (float)(1.0 / sqrt(p2 / ((double)G * (double)ncc)));
            for (size_t i = 0u; i < (size_t)G * ncc; i++) cphi[i] *= inv_rms;
        }
        // Prolongate coarsest eigenmode to fine grid
        size_t xy = (size_t)nx * ny;
        size_t xyc = (size_t)lvs[clv].nx * lvs[clv].ny;
        uint32_t sh = clv;
        for (uint32_t g = 0u; g < G; g++) {
            const float *src = cphi + (size_t)g * ncc;
            float *dst = phi_out + (size_t)g * nc;
            for (uint32_t fz = 0u; fz < nz; fz++) {
                uint32_t cz = fz >> sh;
                if (cz >= lvs[clv].nz) cz = lvs[clv].nz - 1u;
                for (uint32_t fy = 0u; fy < ny; fy++) {
                    uint32_t cy = fy >> sh;
                    if (cy >= lvs[clv].ny) cy = lvs[clv].ny - 1u;
                    for (uint32_t fx = 0u; fx < nx; fx++) {
                        uint32_t cx = fx >> sh;
                        if (cx >= lvs[clv].nx) cx = lvs[clv].nx - 1u;
                        dst[(size_t)fz * xy + (size_t)fy * nx + fx] =
                            src[(size_t)cz * xyc + (size_t)cy * lvs[clv].nx +
                                cx];
                    }
                }
            }
        }
        free(cphi);
        free(csf);
        free(crhs);
    } else {
        for (size_t i = 0u; i < gnc; i++) phi_out[i] = 1.0f;
    }

    // Initial fission source
    double sf_sum = 0.0;
    for (size_t c = 0u; c < nc; c++) {
        double s = 0.0;
        for (uint32_t g = 0u; g < G; g++) {
            s += (double)nu_sigma_f_in[(size_t)g * nc + c] *
                 (double)phi_out[(size_t)g * nc + c];
        }
        sf_cur[c] = (float)s;
        sf_sum += s;
    }
    if (!(sf_sum > 0.0) || !isfinite(sf_sum)) {
        free(sf_cur);
        free(sf_new);
        free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_RANGE;
    }

    uint32_t n_pre = (n_inner + 1u) / 2u;
    uint32_t n_post = n_inner - n_pre;
    if (n_lv > 1u && n_post == 0u) n_post = 1u;
    uint32_t iters_used = 0u;
    double rel_res = 1.0;

    for (uint32_t it = 0u; it < params->max_outer; it++) {
        iters_used = it + 1u;
        double inv_k = 1.0 / keff;
        double w_shift =
            (params->wielandt_shift > 0.0f && it >= 1u)
                ? ((double)params->wielandt_shift * inv_k)
                : 0.0;
        double eff_inv_k = inv_k - w_shift;

        for (uint32_t g = 0u; g < G; g++) {
            float cg = (float)((double)chi_in[g] * eff_inv_k);
            float cg_w = (float)((double)chi_in[g] * w_shift);
            for (size_t c = 0u; c < nc; c++) {
                float q = cg * sf_cur[c];
                if (w_shift > 0.0 && chi_in[g] > 0.0f) {
                    float s_cur_g = 0.0f;
                    for (uint32_t gp = 0u; gp < G; gp++) {
                        s_cur_g += nu_sigma_f_in[(size_t)gp * nc + c] *
                                   phi_out[(size_t)gp * nc + c];
                    }
                    q += cg_w * s_cur_g;
                }
                if (sigma_s_in != NULL) {
                    for (uint32_t gp = 0u; gp < G; gp++) {
                        if (gp == g) continue;
                        q += sigma_s_in[((size_t)gp * G + g) * nc + c] *
                             phi_out[(size_t)gp * nc + c];
                    }
                }
                rhs_g[c] = q;
            }
            mg_vcycle_group(lvs, n_lv, g, phi_out + (size_t)g * nc, rhs_g,
                            n_pre, n_post, omega, params->threads);
        }

        double sf_new_sum = 0.0, sf_diff2 = 0.0, sf_norm2 = 0.0, p2 = 0.0;
        for (size_t c = 0u; c < nc; c++) {
            double s = 0.0;
            for (uint32_t g = 0u; g < G; g++) {
                float v = phi_out[(size_t)g * nc + c];
                if (!isfinite(v)) {
                    free(sf_cur);
                    free(sf_new);
                    free(rhs_g);
                    nuc_mg_free(lvs, n_lv);
                    return BM_ERR_RANGE;
                }
                s += (double)nu_sigma_f_in[(size_t)g * nc + c] * (double)v;
                p2 += (double)v * (double)v;
            }
            sf_new[c] = (float)s;
            sf_new_sum += s;
        }
        if (!(sf_new_sum > 0.0) || !(p2 > 0.0) || !isfinite(sf_new_sum) ||
            !isfinite(p2)) {
            free(sf_cur);
            free(sf_new);
            free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_RANGE;
        }
        double keff_new = keff * (sf_new_sum / sf_sum);
        double k_rel = fabs(keff_new - keff) / fabs(keff_new);
        double scale_sf = sf_sum / sf_new_sum;
        for (size_t c = 0u; c < nc; c++) {
            double d = (double)sf_new[c] * scale_sf - (double)sf_cur[c];
            sf_diff2 += d * d;
            sf_norm2 += (double)sf_cur[c] * (double)sf_cur[c];
        }
        double s_rel = sf_norm2 > 0.0 ? sqrt(sf_diff2 / sf_norm2) : 0.0;

        float inv_rms = (float)(1.0 / sqrt(p2 / (double)gnc));
        for (size_t i = 0u; i < gnc; i++) phi_out[i] *= inv_rms;
        double new_sf_sum_scaled = 0.0;
        for (size_t c = 0u; c < nc; c++) {
            sf_cur[c] = sf_new[c] * inv_rms;
            new_sf_sum_scaled += (double)sf_cur[c];
        }
        sf_sum = new_sf_sum_scaled;
        keff = keff_new;
        rel_res = k_rel > s_rel ? k_rel : s_rel;

        if (!fixed_iters && it >= 2u && rel_res <= tol) {
            double exact_res = compute_diff_residual(
                lvs[0].op, nu_sigma_f_in, sigma_s_in, chi_in, phi_out, keff, nx,
                ny, nz, G, 0);
            rel_res = exact_res;
            if (exact_res <= tol) break;
        }
    }

    if (fixed_iters || rel_res > tol || res_out != NULL || info != NULL) {
        rel_res = compute_diff_residual(lvs[0].op, nu_sigma_f_in, sigma_s_in,
                                        chi_in, phi_out, keff, nx, ny, nz, G,
                                        0);
    }

    if (!isfinite(keff) || !(keff > 0.0)) {
        free(sf_cur);
        free(sf_new);
        free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_RANGE;
    }

    keff_out[0] = (float)keff;
    if (res_out != NULL) res_out[0] = (float)rel_res;
    if (power_out != NULL) {
        memcpy(power_out, sf_cur, nc * sizeof(float));
    }

    if (info != NULL) {
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(phi_out, gnc, &sc, &ss, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nc;
        info->iters_used = iters_used;
        info->total_value = keff;
        info->aux_value = rel_res;
        info->output_rms = sc * sqrt(ss / (double)gnc);
        info->output_peak = pk;
    }

    free(sf_cur);
    free(sf_new);
    free(rhs_g);
    nuc_mg_free(lvs, n_lv);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched CRAM-16 Bateman Nuclide Depletion & Burnup Engine
// ---------------------------------------------------------------------------

// Complex Gaussian elimination with partial pivoting in double precision for
// (M x M) system (A*dt - theta*I) y = n0, M <= 64.
static int cram_solve_complex_d(double *mr, double *mi, double *br, double *bi,
                                uint32_t M)
{
    for (uint32_t k = 0u; k < M; k++) {
        uint32_t piv = k;
        double max_a = mr[(size_t)k * M + k] * mr[(size_t)k * M + k] +
                       mi[(size_t)k * M + k] * mi[(size_t)k * M + k];
        for (uint32_t i = k + 1u; i < M; i++) {
            double vr = mr[(size_t)i * M + k], vi = mi[(size_t)i * M + k];
            double a2 = vr * vr + vi * vi;
            if (a2 > max_a) {
                max_a = a2;
                piv = i;
            }
        }
        if (!(max_a > 0.0) || !isfinite(max_a)) return 0;
        if (piv != k) {
            for (uint32_t j = k; j < M; j++) {
                double tr = mr[(size_t)k * M + j];
                mr[(size_t)k * M + j] = mr[(size_t)piv * M + j];
                mr[(size_t)piv * M + j] = tr;
                double ti = mi[(size_t)k * M + j];
                mi[(size_t)k * M + j] = mi[(size_t)piv * M + j];
                mi[(size_t)piv * M + j] = ti;
            }
            double tr = br[k];
            br[k] = br[piv];
            br[piv] = tr;
            double ti = bi[k];
            bi[k] = bi[piv];
            bi[piv] = ti;
        }
        double pr = mr[(size_t)k * M + k], pi = mi[(size_t)k * M + k];
        double denom = pr * pr + pi * pi;
        if (!(denom > 0.0) || !isfinite(denom)) return 0;
        double inv_pr = pr / denom;
        double inv_pi = -pi / denom;
        for (uint32_t i = k + 1u; i < M; i++) {
            double ar = mr[(size_t)i * M + k], ai = mi[(size_t)i * M + k];
            if (ar == 0.0 && ai == 0.0) continue;
            double lr = ar * inv_pr - ai * inv_pi;
            double li = ar * inv_pi + ai * inv_pr;
            mr[(size_t)i * M + k] = 0.0;
            mi[(size_t)i * M + k] = 0.0;
            for (uint32_t j = k + 1u; j < M; j++) {
                double ur = mr[(size_t)k * M + j], ui = mi[(size_t)k * M + j];
                mr[(size_t)i * M + j] -= lr * ur - li * ui;
                mi[(size_t)i * M + j] -= lr * ui + li * ur;
            }
            br[i] -= lr * br[k] - li * bi[k];
            bi[i] -= lr * bi[k] + li * br[k];
        }
    }
    // Back substitution
    for (uint32_t ii = M; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double sr = br[i], si = bi[i];
        for (uint32_t j = i + 1u; j < M; j++) {
            double ur = mr[(size_t)i * M + j], ui = mi[(size_t)i * M + j];
            sr -= ur * br[j] - ui * bi[j];
            si -= ur * bi[j] + ui * br[j];
        }
        double dr = mr[(size_t)i * M + i], di = mi[(size_t)i * M + i];
        double denom = dr * dr + di * di;
        if (!(denom > 0.0) || !isfinite(denom)) return 0;
        br[i] = (sr * dr + si * di) / denom;
        bi[i] = (si * dr - sr * di) / denom;
        if (!isfinite(br[i]) || !isfinite(bi[i])) return 0;
    }
    return 1;
}

typedef struct nuc_dep_ctx {
    const float *n0_in;
    const float *a_in;
    const float *a_xs_in;
    const float *flux_in;
    float *n_out;
    float *tot_out;
    const bm_nuclear_deplete_params *params;
    uint32_t b0, b1;
    uint32_t parts;
    _Atomic uint32_t st_flags;
    double tot_sum[BM_NUCLEAR_MAX_THREADS];
    double ssq_sc[BM_NUCLEAR_MAX_THREADS];
    double ssq_ss[BM_NUCLEAR_MAX_THREADS];
    double peak[BM_NUCLEAR_MAX_THREADS];
    int want_diag;
} nuc_dep_ctx;

static void dep_part(void *vctx, uint32_t idx)
{
    nuc_dep_ctx *c = (nuc_dep_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t lo = c->b0 + (uint32_t)(((uint64_t)span * idx) / c->parts);
    uint32_t hi = c->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / c->parts);
    uint32_t M = c->params->n_nuclides;
    size_t M2 = (size_t)M * M;
    double dt = (double)c->params->dt;
    int flux_mode = (c->params->mode == BM_NUCLEAR_DEPLETE_FLUX_LIB);
    int clamp_nn =
        (c->params->flags & BM_NUCLEAR_DEPLETE_FLAG_CLAMP_NONNEG) != 0u;

    double at_mat[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES *
                  BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];
    double mr[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES *
              BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];
    double mi[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES *
              BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];
    double br[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];
    double bi[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];
    double acc[BM_NUCLEAR_DEPLETE_MAX_NUCLIDES];

    double local_tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t local_fl = 0u;

    for (uint32_t b = lo; b < hi; b++) {
        const float *n0 = c->n0_in + (size_t)b * M;
        float *nout = c->n_out + (size_t)b * M;
        double flx = 0.0;
        int zone_bad = 0;
        if (flux_mode) {
            float fv = c->flux_in[b];
            if (!isfinite(fv)) {
                local_fl |= NUC_ST_NONFINITE;
                zone_bad = 1;
            } else if (fv < 0.0f) {
                local_fl |= NUC_ST_RANGE;
                zone_bad = 1;
            } else {
                flx = (double)fv;
            }
        }
        for (uint32_t i = 0u; i < M; i++) {
            float nv = n0[i];
            if (!isfinite(nv)) {
                local_fl |= NUC_ST_NONFINITE;
                zone_bad = 1;
            } else if (nv < 0.0f) {
                local_fl |= NUC_ST_RANGE;
                zone_bad = 1;
            }
        }
        const float *a_zone = flux_mode ? c->a_in : (c->a_in + (size_t)b * M2);
        for (size_t e = 0u; e < M2; e++) {
            float av = a_zone[e];
            if (!isfinite(av)) {
                local_fl |= NUC_ST_NONFINITE;
                zone_bad = 1;
                continue;
            }
            double val = (double)av;
            if (flux_mode) {
                float xv = c->a_xs_in[e];
                if (!isfinite(xv)) {
                    local_fl |= NUC_ST_NONFINITE;
                    zone_bad = 1;
                    continue;
                }
                val += flx * (double)xv;
            }
            double prod = val * dt;
            if (!isfinite((float)prod)) {
                local_fl |= NUC_ST_RANGE;
                zone_bad = 1;
                continue;
            }
            at_mat[e] = prod;
        }
        if (zone_bad) continue;

        for (uint32_t i = 0u; i < M; i++) {
            acc[i] = k_cram16_alpha0 * (double)n0[i];
        }
        int solve_ok = 1;
        for (int pole = 0; pole < 8; pole++) {
            double thr = k_cram16_th_re[pole];
            double thi = k_cram16_th_im[pole];
            double alr = k_cram16_al_re[pole];
            double ali = k_cram16_al_im[pole];
            memcpy(mr, at_mat, M2 * sizeof(double));
            memset(mi, 0, M2 * sizeof(double));
            for (uint32_t i = 0u; i < M; i++) {
                mr[(size_t)i * M + i] -= thr;
                mi[(size_t)i * M + i] = -thi;
                br[i] = (double)n0[i];
                bi[i] = 0.0;
            }
            if (!cram_solve_complex_d(mr, mi, br, bi, M)) {
                solve_ok = 0;
                break;
            }
            for (uint32_t i = 0u; i < M; i++) {
                acc[i] += 2.0 * (alr * br[i] - ali * bi[i]);
            }
        }
        if (!solve_ok) {
            local_fl |= NUC_ST_RANGE;
            continue;
        }
        double zsum = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            double v = acc[i];
            if (clamp_nn && v < 0.0) v = 0.0;
            float fv = (float)v;
            if (!isfinite(fv)) {
                local_fl |= NUC_ST_RANGE;
                zone_bad = 1;
                break;
            }
            nout[i] = fv;
            zsum += (double)fv;
            if (c->want_diag) {
                double av = fabs((double)fv);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, (double)fv);
            }
        }
        if (zone_bad) continue;
        if (c->tot_out != NULL) {
            float zf = (float)zsum;
            if (!isfinite(zf)) {
                local_fl |= NUC_ST_RANGE;
                continue;
            }
            c->tot_out[b] = zf;
        }
        local_tot += zsum;
    }

    if (local_fl != 0u) st_or_atomic(&c->st_flags, local_fl);
    c->tot_sum[idx] = local_tot;
    c->ssq_sc[idx] = sc;
    c->ssq_ss[idx] = ss;
    c->peak[idx] = pk;
}

NUC_HIDDEN bm_status bm_nuclear_cpu_deplete_range(
    const float *n0_in, const float *a_in, const float *a_xs_in,
    const float *flux_in, float *n_out, float *total_atoms_out,
    const bm_nuclear_deplete_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (b0 >= b1) {
        if (tot_out != NULL) *tot_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 4u);
    nuc_dep_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.n0_in = n0_in;
    ctx.a_in = a_in;
    ctx.a_xs_in = a_xs_in;
    ctx.flux_in = flux_in;
    ctx.n_out = n_out;
    ctx.tot_out = total_atoms_out;
    ctx.params = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    ctx.want_diag = (ssq_sc_out != NULL);
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(dep_part, &ctx, parts);
    else dep_part(&ctx, 0u);

    uint32_t fl = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        tot += ctx.tot_sum[i];
        if (ctx.want_diag) {
            ssq_merge_d(&sc, &ss, ctx.ssq_sc[i], ctx.ssq_ss[i]);
            if (ctx.peak[i] > pk) pk = ctx.peak[i];
        }
    }
    if (tot_out != NULL) *tot_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_nuclear_deplete_f32(
    const float *n0_in, const float *a_in, const float *a_xs_in,
    const float *flux_in, float *n_out, float *total_atoms_out,
    const bm_nuclear_deplete_params *params, bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_deplete_params_check(params);
    if (st != BM_OK) return st;
    if (n0_in == NULL || a_in == NULL || n_out == NULL) return BM_ERR_ARG;
    int flux_mode = (params->mode == BM_NUCLEAR_DEPLETE_FLUX_LIB);
    if (flux_mode && (a_xs_in == NULL || flux_in == NULL)) return BM_ERR_ARG;

    uint32_t B = params->batch, M = params->n_nuclides;
    size_t bm = (size_t)B * M;
    size_t m2 = (size_t)M * M;
    size_t a_len = flux_mode ? m2 : (size_t)B * m2;

    const nuc_ptr_range outs[] = {
        {n_out, bm * sizeof(float)},
        {total_atoms_out,
         total_atoms_out != NULL ? (size_t)B * sizeof(float) : 0u},
    };
    const nuc_ptr_range ins[] = {
        {n0_in, bm * sizeof(float)},
        {a_in, a_len * sizeof(float)},
        {a_xs_in, flux_mode ? m2 * sizeof(float) : 0u},
        {flux_in, flux_mode ? (size_t)B * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_nuclear_cpu_deplete_range(
        n0_in, a_in, a_xs_in, flux_in, n_out, total_atoms_out, params, 0u, B,
        &tot, info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = 8u;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / (double)bm);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Stiff 6-Group Delayed-Precursor & Doppler Reactor Kinetics
// ---------------------------------------------------------------------------

typedef struct nuc_kin_ctx {
    const float *y0_in;
    const float *beta_in;
    const float *lambda_in;
    const float *rho_in;
    const float *rho_tab_in;
    float *y_out;
    float *peak_n_out;
    float *energy_out;
    float *trace_n_out;
    const bm_nuclear_kinetics_params *params;
    uint32_t b0, b1;
    uint32_t parts;
    _Atomic uint32_t st_flags;
    double n_sum[BM_NUCLEAR_MAX_THREADS];
    double e_sum[BM_NUCLEAR_MAX_THREADS];
    double ssq_sc[BM_NUCLEAR_MAX_THREADS];
    double ssq_ss[BM_NUCLEAR_MAX_THREADS];
    double peak[BM_NUCLEAR_MAX_THREADS];
    int want_diag;
} nuc_kin_ctx;

static inline double kin_rho_ext(double r0, double ramp, double tramp,
                                 double t_cur, const float *tab, uint32_t k)
{
    if (tab != NULL) return (double)tab[k];
    double tm = t_cur < tramp ? t_cur : tramp;
    return r0 + ramp * tm;
}

static inline int kin_newton_solve(double bn, const double bC[6], double bT,
                                   double hs, double rho_e, double src,
                                   double inv_lam, double aD, double kap_m,
                                   double hc_m, double T0, double sqT0,
                                   const double beta[6], const double lam[6],
                                   double beta_tot, double *n_io, double C_io[6],
                                   double *dT_io)
{
    double di[6], sum_bd = 0.0;
    for (int i = 0; i < 6; i++) {
        di[i] = 1.0 / (1.0 + hs * lam[i]);
        sum_bd += beta[i] * di[i];
    }
    double dT_fac = 1.0 / (1.0 + hs * hc_m);
    double n = *n_io, dT = *dT_io;
    double C[6];
    for (int i = 0; i < 6; i++) C[i] = C_io[i];

    for (int it = 0; it < 8; it++) {
        if (!isfinite(n) || !isfinite(dT)) return 0;
        double T = T0 + dT;
        if (!(T > 0.0) || !isfinite(T)) T = 1e-30;
        double sqT = sqrt(T);
        double dsqT = dT / (sqT + sqT0);
        double rho = rho_e + aD * dsqT;
        double sum_lC = 0.0;
        for (int i = 0; i < 6; i++) sum_lC += lam[i] * C[i];
        double fn = ((rho - beta_tot) * inv_lam) * n + sum_lC + src;
        double fT = kap_m * n - hc_m * dT;
        double rn = bn - (n - hs * fn);
        double rT = bT - (dT - hs * fT);
        double sum_ldr = 0.0;
        double rC[6];
        for (int i = 0; i < 6; i++) {
            double fCi = (beta[i] * inv_lam) * n - lam[i] * C[i];
            rC[i] = bC[i] - (C[i] - hs * fCi);
            sum_ldr += lam[i] * di[i] * rC[i];
        }
        double gT = (0.5 * aD * n * inv_lam) / sqT;
        // Algebraically cancels (beta - sum(hs*lam*beta/(1+hs*lam))) = sum(beta*di)
        double Dsch = 1.0 - hs * rho * inv_lam + hs * inv_lam * sum_bd -
                      hs * hs * gT * kap_m * dT_fac;
        if (fabs(Dsch) < 1e-30 || !isfinite(Dsch)) return 0;
        double Rsch = rn + hs * sum_ldr + hs * gT * dT_fac * rT;
        double dn = Rsch / Dsch;
        double ddT = dT_fac * (rT + hs * kap_m * dn);
        if (!isfinite(dn) || !isfinite(ddT)) return 0;
        // Guard T = T0 + dT > 0 during damped Newton step
        if (T0 + dT + ddT <= 0.0) {
            double scale = 0.5 * (T0 + dT) / (-ddT);
            if (scale < 0.0) scale = 0.0;
            if (scale > 1.0) scale = 1.0;
            dn *= scale;
            ddT *= scale;
        }
        n += dn;
        dT += ddT;
        for (int i = 0; i < 6; i++) {
            C[i] += di[i] * (rC[i] + (hs * inv_lam * beta[i]) * dn);
        }
        double an = fabs(n) > 1.0 ? fabs(n) : 1.0;
        double aT = (T0 + fabs(dT)) > 1.0 ? (T0 + fabs(dT)) : 1.0;
        if (fabs(dn) <= 1e-9 * an && fabs(ddT) <= 1e-9 * aT) break;
    }
    if (!isfinite(n) || !isfinite(dT) || !(T0 + dT > 0.0)) return 0;
    for (int i = 0; i < 6; i++) {
        if (!isfinite(C[i])) return 0;
    }
    *n_io = n;
    *dT_io = dT;
    for (int i = 0; i < 6; i++) C_io[i] = C[i];
    return 1;
}

static void kin_part(void *vctx, uint32_t idx)
{
    nuc_kin_ctx *c = (nuc_kin_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t lo = c->b0 + (uint32_t)(((uint64_t)span * idx) / c->parts);
    uint32_t hi = c->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / c->parts);
    const bm_nuclear_kinetics_params *p = c->params;
    uint32_t nt = p->n_steps;
    double dt = (double)p->dt;
    double inv_lam = 1.0 / (double)p->lambda_gen;
    double aD = (double)p->alpha_doppler;
    double kap = (double)p->kappa_power;
    double kap_m = kap / (double)p->heat_cap;
    double hc_m = (double)p->h_cool / (double)p->heat_cap;
    double T0 = (double)p->t_ref;
    double sqT0 = sqrt(T0);
    int init_eq = (p->flags & BM_NUCLEAR_KIN_FLAG_INIT_EQUIL) != 0u;

    double beta[6], lam[6], beta_tot = 0.0;
    for (int i = 0; i < 6; i++) {
        beta[i] = (double)c->beta_in[i];
        lam[i] = (double)c->lambda_in[i];
        beta_tot += beta[i];
    }

    const double gam = 2.0 - sqrt(2.0);
    const double hs0 = 0.5 * gam * dt;
    const double w1 = 1.0 / (gam * (2.0 - gam));
    const double w0 = ((1.0 - gam) * (1.0 - gam)) / (gam * (2.0 - gam));
    const double h2 = (2.0 / 3.0) * dt;
    const double c43 = 4.0 / 3.0;
    const double c13 = 1.0 / 3.0;

    double loc_n = 0.0, loc_e = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t loc_fl = 0u;

    for (uint32_t b = lo; b < hi; b++) {
        const float *y0 = c->y0_in + (size_t)b * 8u;
        const float *rp = c->rho_in + (size_t)b * 4u;
        const float *rtab =
            c->rho_tab_in != NULL ? (c->rho_tab_in + (size_t)b * (nt + 1u))
                                  : NULL;
        int bad = 0;
        for (uint32_t i = 0u; i < 8u; i++) {
            if (!isfinite(y0[i])) {
                loc_fl |= NUC_ST_NONFINITE;
                bad = 1;
            }
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            if (!isfinite(rp[i])) {
                loc_fl |= NUC_ST_NONFINITE;
                bad = 1;
            }
        }
        if (rtab != NULL) {
            for (uint32_t k = 0u; k <= nt; k++) {
                if (!isfinite(rtab[k])) {
                    loc_fl |= NUC_ST_NONFINITE;
                    bad = 1;
                    break;
                }
            }
        }
        if (bad) continue;
        if (y0[0] < 0.0f || !(y0[7] > 0.0f) || rp[2] < 0.0f || rp[3] < 0.0f) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        for (uint32_t i = 1u; i <= 6u; i++) {
            if (y0[i] < 0.0f) {
                loc_fl |= NUC_ST_RANGE;
                bad = 1;
            }
        }
        if (bad) continue;
        if (atomic_load_explicit(&c->st_flags, memory_order_relaxed) != 0u) {
            continue;
        }

        double n = (double)y0[0];
        double C[6];
        for (int i = 0; i < 6; i++) {
            if (init_eq) {
                C[i] = (beta[i] > 0.0 && lam[i] > 0.0)
                           ? ((beta[i] * inv_lam / lam[i]) * n)
                           : 0.0;
            } else {
                C[i] = (double)y0[1 + i];
            }
        }
        double dT = (double)y0[7] - T0;
        double E = 0.0;
        double r0 = (double)rp[0], ramp = (double)rp[1], tramp = (double)rp[2],
               src = (double)rp[3];
        double peak_n = n;

        // Step 0: TR-BDF2 (Stage 1: t=0 -> gam*dt, Stage 2: gam*dt -> dt)
        double rho0 = kin_rho_ext(r0, ramp, tramp, 0.0, rtab, 0u);
        double rho1 = kin_rho_ext(r0, ramp, tramp, dt, rtab, 1u);
        double rhog = (rtab != NULL)
                          ? ((1.0 - gam) * rho0 + gam * rho1)
                          : kin_rho_ext(r0, ramp, tramp, gam * dt, NULL, 0u);

        double sqT_init = sqrt(T0 + dT);
        double rho_init = rho0 + aD * (dT / (sqT_init + sqT0));
        double sum_lC0 = 0.0;
        for (int i = 0; i < 6; i++) sum_lC0 += lam[i] * C[i];
        double fn0 = ((rho_init - beta_tot) * inv_lam) * n + sum_lC0 + src;
        double fT0 = kap_m * n - hc_m * dT;
        double bn = n + hs0 * fn0;
        double bC[6];
        for (int i = 0; i < 6; i++) {
            double fCi0 = (beta[i] * inv_lam) * n - lam[i] * C[i];
            bC[i] = C[i] + hs0 * fCi0;
        }
        double bT = dT + hs0 * fT0;

        double ng = n, dTg = dT, Cg[6];
        for (int i = 0; i < 6; i++) Cg[i] = C[i];
        if (!kin_newton_solve(bn, bC, bT, hs0, rhog, src, inv_lam, aD, kap_m,
                              hc_m, T0, sqT0, beta, lam, beta_tot, &ng, Cg,
                              &dTg)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        double Eg = E + hs0 * kap * (n + ng);

        bn = w1 * ng - w0 * n;
        for (int i = 0; i < 6; i++) bC[i] = w1 * Cg[i] - w0 * C[i];
        bT = w1 * dTg - w0 * dT;
        double n1 = ng, dT1 = dTg, C1[6];
        for (int i = 0; i < 6; i++) C1[i] = Cg[i];
        if (!kin_newton_solve(bn, bC, bT, hs0, rho1, src, inv_lam, aD, kap_m,
                              hc_m, T0, sqT0, beta, lam, beta_tot, &n1, C1,
                              &dT1)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        double E1 = w1 * Eg - w0 * E + hs0 * kap * n1;

        double n_prev = n, dT_prev = dT, E_prev = E, C_prev[6];
        for (int i = 0; i < 6; i++) C_prev[i] = C[i];
        n = n1;
        dT = dT1;
        E = E1;
        for (int i = 0; i < 6; i++) C[i] = C1[i];
        if (n > peak_n) peak_n = n;
        if (c->trace_n_out != NULL) {
            float nf = (float)n;
            if (!isfinite(nf)) {
                loc_fl |= NUC_ST_RANGE;
                continue;
            }
            c->trace_n_out[(size_t)b * nt] = nf;
        }

        // Steps 1 .. nt-1: L-stable BDF2-Newton
        int ok = 1;
        for (uint32_t k = 1u; k < nt; k++) {
            double t_next = (double)(k + 1u) * dt;
            double rhok = kin_rho_ext(r0, ramp, tramp, t_next, rtab, k + 1u);
            bn = c43 * n - c13 * n_prev;
            for (int i = 0; i < 6; i++) bC[i] = c43 * C[i] - c13 * C_prev[i];
            bT = c43 * dT - c13 * dT_prev;
            double nn = n, dTn = dT, Cn[6];
            for (int i = 0; i < 6; i++) Cn[i] = C[i];
            if (!kin_newton_solve(bn, bC, bT, h2, rhok, src, inv_lam, aD, kap_m,
                                  hc_m, T0, sqT0, beta, lam, beta_tot, &nn, Cn,
                                  &dTn)) {
                ok = 0;
                break;
            }
            double En = c43 * E - c13 * E_prev + h2 * kap * nn;
            n_prev = n;
            dT_prev = dT;
            E_prev = E;
            for (int i = 0; i < 6; i++) C_prev[i] = C[i];
            n = nn;
            dT = dTn;
            E = En;
            for (int i = 0; i < 6; i++) C[i] = Cn[i];
            if (n > peak_n) peak_n = n;
            if (c->trace_n_out != NULL) {
                float nf = (float)n;
                if (!isfinite(nf)) {
                    ok = 0;
                    break;
                }
                c->trace_n_out[(size_t)b * nt + k] = nf;
            }
        }
        if (!ok) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        float out8[8];
        out8[0] = (float)n;
        for (int i = 0; i < 6; i++) out8[1 + i] = (float)C[i];
        out8[7] = (float)(T0 + dT);
        for (int i = 0; i < 8; i++) {
            if (!isfinite(out8[i])) ok = 0;
        }
        float pkf = (float)peak_n, ef = (float)E;
        if (!ok || !isfinite(pkf) || !isfinite(ef)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        float *yo = c->y_out + (size_t)b * 8u;
        for (int i = 0; i < 8; i++) {
            yo[i] = out8[i];
            if (c->want_diag) {
                double av = fabs((double)out8[i]);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, (double)out8[i]);
            }
        }
        if (c->peak_n_out != NULL) c->peak_n_out[b] = pkf;
        if (c->energy_out != NULL) c->energy_out[b] = ef;
        loc_n += (double)out8[0];
        loc_e += (double)ef;
    }

    if (loc_fl != 0u) st_or_atomic(&c->st_flags, loc_fl);
    c->n_sum[idx] = loc_n;
    c->e_sum[idx] = loc_e;
    c->ssq_sc[idx] = sc;
    c->ssq_ss[idx] = ss;
    c->peak[idx] = pk;
}

NUC_HIDDEN bm_status bm_nuclear_cpu_kinetics_range(
    const float *y0_in, const float *beta_in, const float *lambda_in,
    const float *rho_in, const float *rho_tab_in, float *y_out,
    float *peak_n_out, float *energy_out, float *trace_n_out,
    const bm_nuclear_kinetics_params *params, uint32_t b0, uint32_t b1,
    double *n_sum_out, double *e_sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    // Always validate global beta_in and lambda_in with NONFINITE > RANGE
    uint32_t gfl = 0u;
    for (int i = 0; i < 6; i++) {
        if (!isfinite(beta_in[i]) || !isfinite(lambda_in[i])) {
            gfl |= NUC_ST_NONFINITE;
        } else {
            if (beta_in[i] < 0.0f || lambda_in[i] < 0.0f) gfl |= NUC_ST_RANGE;
            if (beta_in[i] > 0.0f && !(lambda_in[i] > 0.0f)) {
                gfl |= NUC_ST_RANGE;
            }
        }
    }
    if ((gfl & NUC_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    if (b0 >= b1) {
        if (gfl != 0u) return flags_to_status(gfl);
        if (n_sum_out != NULL) *n_sum_out = 0.0;
        if (e_sum_out != NULL) *e_sum_out = 0.0;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 16u);
    nuc_kin_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.y0_in = y0_in;
    ctx.beta_in = beta_in;
    ctx.lambda_in = lambda_in;
    ctx.rho_in = rho_in;
    ctx.rho_tab_in = rho_tab_in;
    ctx.y_out = y_out;
    ctx.peak_n_out = peak_n_out;
    ctx.energy_out = energy_out;
    ctx.trace_n_out = trace_n_out;
    ctx.params = params;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    ctx.want_diag = (ssq_sc_out != NULL);
    atomic_init(&ctx.st_flags, gfl);

    if (parts > 1u) bm_sme_pool_run(kin_part, &ctx, parts);
    else kin_part(&ctx, 0u);

    uint32_t fl = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double ns = 0.0, es = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        ns += ctx.n_sum[i];
        es += ctx.e_sum[i];
        if (ctx.want_diag) {
            ssq_merge_d(&sc, &ss, ctx.ssq_sc[i], ctx.ssq_ss[i]);
            if (ctx.peak[i] > pk) pk = ctx.peak[i];
        }
    }
    if (n_sum_out != NULL) *n_sum_out = ns;
    if (e_sum_out != NULL) *e_sum_out = es;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_nuclear_kinetics_f32(
    const float *y0_in, const float *beta_in, const float *lambda_in,
    const float *rho_in, const float *rho_tab_in, float *y_out,
    float *peak_n_out, float *energy_out, float *trace_n_out,
    const bm_nuclear_kinetics_params *params, bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_kinetics_params_check(params);
    if (st != BM_OK) return st;
    if (y0_in == NULL || beta_in == NULL || lambda_in == NULL ||
        rho_in == NULL || y_out == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t B = params->batch, nt = params->n_steps;
    const nuc_ptr_range outs[] = {
        {y_out, (size_t)B * 8u * sizeof(float)},
        {peak_n_out, peak_n_out != NULL ? (size_t)B * sizeof(float) : 0u},
        {energy_out, energy_out != NULL ? (size_t)B * sizeof(float) : 0u},
        {trace_n_out,
         trace_n_out != NULL ? (size_t)B * nt * sizeof(float) : 0u},
    };
    const nuc_ptr_range ins[] = {
        {y0_in, (size_t)B * 8u * sizeof(float)},
        {beta_in, 6u * sizeof(float)},
        {lambda_in, 6u * sizeof(float)},
        {rho_in, (size_t)B * 4u * sizeof(float)},
        {rho_tab_in,
         rho_tab_in != NULL ? (size_t)B * ((size_t)nt + 1u) * sizeof(float)
                            : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    double ns = 0.0, es = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_nuclear_cpu_kinetics_range(
        y0_in, beta_in, lambda_in, rho_in, rho_tab_in, y_out, peak_n_out,
        energy_out, trace_n_out, params, 0u, B, &ns, &es,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = nt;
        info->total_value = ns;
        info->aux_value = es;
        info->output_rms = sc * sqrt(ss / ((double)B * 8.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: 3D Two-Group Nodal Expansion Method (NEM) & CMFD Assembly Solver
// ---------------------------------------------------------------------------

static inline float bc_gamma_f32(uint32_t bc, float albedo)
{
    if (bc == BM_NUCLEAR_BC_REFLECTIVE) return 0.0f;
    if (bc == BM_NUCLEAR_BC_VACUUM) return 0.5f;
    if (bc == BM_NUCLEAR_BC_ALBEDO) {
        return 0.5f * (1.0f - albedo) / (1.0f + albedo);
    }
    return -1.0f; // sentinel for ZERO_FLUX (gamma = +inf)
}

static inline float cmfd_base_bdry_f32(float d_val, float h, uint32_t bc,
                                       float albedo)
{
    if (bc == BM_NUCLEAR_BC_REFLECTIVE) return 0.0f;
    if (bc == BM_NUCLEAR_BC_ZERO_FLUX) return (2.0f * d_val) / h;
    float gamma = bc_gamma_f32(bc, albedo);
    if (gamma <= 0.0f) return 0.0f;
    return 1.0f / (1.0f / gamma + (0.5f * h) / d_val);
}

static inline float cmfd_dtilde_f32(float dL, float dR, float fL, float fR,
                                    float h)
{
    // 2 * dL * dR / (h * (dL * fR + dR * fL)), overflow-safe
    float dm = dL > dR ? dL : dR;
    float rL = dL / dm, rR = dR / dm;
    float den = h * (rL * fR + rR * fL);
    return (2.0f * rL * dR) / den;
}

typedef struct nuc_nem_rbsor_ctx {
    const float *d_in;
    const float *sr_in;
    const float *adf_in;
    const float *dx_hat;
    const float *dy_hat;
    const float *dz_hat;
    const float *rhs;
    float *phi_g;
    uint32_t nx, ny, nz, g, color, parts;
    float hx, hy, hz, omega, od_scale;
    uint32_t bc[6];
    float alb[6];
} nuc_nem_rbsor_ctx;

static inline float get_adf(const float *adf_in, uint32_t g, uint32_t face,
                            size_t id, size_t nn)
{
    if (adf_in == NULL) return 1.0f;
    return adf_in[((size_t)g * 6u + face) * nn + id];
}

static void nem_rbsor_part(void *vctx, uint32_t idx)
{
    nuc_nem_rbsor_ctx *c = (nuc_nem_rbsor_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, nz = c->nz, g = c->g;
    uint32_t z_beg = (nz * idx) / c->parts;
    uint32_t z_end = (nz * (idx + 1u)) / c->parts;
    size_t xy = (size_t)nx * ny;
    size_t nn = xy * nz;
    size_t nfx = (size_t)(nx + 1u) * ny * nz;
    size_t nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);
    const float *dg = c->d_in + (size_t)g * nn;
    const float *srg = c->sr_in + (size_t)g * nn;
    const float *dhx = c->dx_hat + (size_t)g * nfx;
    const float *dhy = c->dy_hat + (size_t)g * nfy;
    const float *dhz = c->dz_hat + (size_t)g * nfz;
    float inv_hx = 1.0f / c->hx, inv_hy = 1.0f / c->hy, inv_hz = 1.0f / c->hz;
    float om = c->omega, omm1 = 1.0f - om, od = c->od_scale;
    uint32_t col = c->color;

    for (uint32_t iz = z_beg; iz < z_end; iz++) {
        size_t zb = (size_t)iz * xy;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            size_t rb = zb + (size_t)iy * nx;
            uint32_t x0 = (col ^ iz ^ iy) & 1u;
            for (uint32_t ix = x0; ix < nx; ix += 2u) {
                size_t id = rb + ix;
                float dc = dg[id];
                float diag = srg[id];
                float nb = 0.0f;
                // x-
                size_t fxm = ((size_t)iz * ny + iy) * (nx + 1u) + ix;
                if (ix > 0u) {
                    float fL = get_adf(c->adf_in, g, 1u, id - 1u, nn);
                    float fR = get_adf(c->adf_in, g, 0u, id, nn);
                    float dt = od * cmfd_dtilde_f32(dg[id - 1u], dc, fL, fR, c->hx);
                    float dh = dhx[fxm];
                    diag += ((dt - dh) * fR) * inv_hx;
                    nb += ((dt + dh) * fL) * inv_hx * c->phi_g[id - 1u];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hx, c->bc[0], c->alb[0]);
                    diag += (cb + dhx[fxm]) * inv_hx;
                }
                // x+
                size_t fxp = fxm + 1u;
                if (ix + 1u < nx) {
                    float fL = get_adf(c->adf_in, g, 1u, id, nn);
                    float fR = get_adf(c->adf_in, g, 0u, id + 1u, nn);
                    float dt = od * cmfd_dtilde_f32(dc, dg[id + 1u], fL, fR, c->hx);
                    float dh = dhx[fxp];
                    diag += ((dt + dh) * fL) * inv_hx;
                    nb += ((dt - dh) * fR) * inv_hx * c->phi_g[id + 1u];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hx, c->bc[1], c->alb[1]);
                    diag += (cb + dhx[fxp]) * inv_hx;
                }
                // y-
                size_t fym = ((size_t)iz * (ny + 1u) + iy) * nx + ix;
                if (iy > 0u) {
                    float fL = get_adf(c->adf_in, g, 3u, id - nx, nn);
                    float fR = get_adf(c->adf_in, g, 2u, id, nn);
                    float dt = od * cmfd_dtilde_f32(dg[id - nx], dc, fL, fR, c->hy);
                    float dh = dhy[fym];
                    diag += ((dt - dh) * fR) * inv_hy;
                    nb += ((dt + dh) * fL) * inv_hy * c->phi_g[id - nx];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hy, c->bc[2], c->alb[2]);
                    diag += (cb + dhy[fym]) * inv_hy;
                }
                // y+
                size_t fyp = fym + nx;
                if (iy + 1u < ny) {
                    float fL = get_adf(c->adf_in, g, 3u, id, nn);
                    float fR = get_adf(c->adf_in, g, 2u, id + nx, nn);
                    float dt = od * cmfd_dtilde_f32(dc, dg[id + nx], fL, fR, c->hy);
                    float dh = dhy[fyp];
                    diag += ((dt + dh) * fL) * inv_hy;
                    nb += ((dt - dh) * fR) * inv_hy * c->phi_g[id + nx];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hy, c->bc[3], c->alb[3]);
                    diag += (cb + dhy[fyp]) * inv_hy;
                }
                // z-
                size_t fzm = ((size_t)iz * ny + iy) * nx + ix;
                if (iz > 0u) {
                    float fL = get_adf(c->adf_in, g, 5u, id - xy, nn);
                    float fR = get_adf(c->adf_in, g, 4u, id, nn);
                    float dt = od * cmfd_dtilde_f32(dg[id - xy], dc, fL, fR, c->hz);
                    float dh = dhz[fzm];
                    diag += ((dt - dh) * fR) * inv_hz;
                    nb += ((dt + dh) * fL) * inv_hz * c->phi_g[id - xy];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hz, c->bc[4], c->alb[4]);
                    diag += (cb + dhz[fzm]) * inv_hz;
                }
                // z+
                size_t fzp = fzm + xy;
                if (iz + 1u < nz) {
                    float fL = get_adf(c->adf_in, g, 5u, id, nn);
                    float fR = get_adf(c->adf_in, g, 4u, id + xy, nn);
                    float dt = od * cmfd_dtilde_f32(dc, dg[id + xy], fL, fR, c->hz);
                    float dh = dhz[fzp];
                    diag += ((dt + dh) * fL) * inv_hz;
                    nb += ((dt - dh) * fR) * inv_hz * c->phi_g[id + xy];
                } else {
                    float cb = od * cmfd_base_bdry_f32(dc, c->hz, c->bc[5], c->alb[5]);
                    diag += (cb + dhz[fzp]) * inv_hz;
                }
                if (!(diag > 0.0f) || !isfinite(diag)) {
                    c->phi_g[id] = NAN;
                    continue;
                }
                float unew = (c->rhs[id] + nb) / diag;
                c->phi_g[id] = omm1 * c->phi_g[id] + om * unew;
            }
        }
    }
}

static void nem_compute_cmfd_currents(
    const float *d_in, const float *adf_in, const float *phi,
    const float *dx_hat, const float *dy_hat, const float *dz_hat,
    float *jx, float *jy, float *jz, uint32_t nx, uint32_t ny, uint32_t nz,
    float hx, float hy, float hz, float od, const uint32_t bc[6],
    const float alb[6])
{
    size_t xy = (size_t)nx * ny;
    size_t nn = xy * nz;
    size_t nfx = (size_t)(nx + 1u) * ny * nz;
    size_t nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);

    for (uint32_t g = 0u; g < 2u; g++) {
        const float *dg = d_in + (size_t)g * nn;
        const float *pg = phi + (size_t)g * nn;
        const float *dhx = dx_hat + (size_t)g * nfx;
        const float *dhy = dy_hat + (size_t)g * nfy;
        const float *dhz = dz_hat + (size_t)g * nfz;
        float *jxg = jx + (size_t)g * nfx;
        float *jyg = jy + (size_t)g * nfy;
        float *jzg = jz + (size_t)g * nfz;

        // X faces
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                size_t rb = ((size_t)iz * ny + iy) * nx;
                size_t fb = ((size_t)iz * ny + iy) * (nx + 1u);
                float cb0 = od * cmfd_base_bdry_f32(dg[rb], hx, bc[0], alb[0]);
                jxg[fb] = -(cb0 + dhx[fb]) * pg[rb];
                for (uint32_t ix = 1u; ix < nx; ix++) {
                    size_t iL = rb + ix - 1u, iR = rb + ix;
                    float fL = get_adf(adf_in, g, 1u, iL, nn);
                    float fR = get_adf(adf_in, g, 0u, iR, nn);
                    float dt = od * cmfd_dtilde_f32(dg[iL], dg[iR], fL, fR, hx);
                    float dh = dhx[fb + ix];
                    float pL = fL * pg[iL], pR = fR * pg[iR];
                    jxg[fb + ix] = -dt * (pR - pL) + dh * (pR + pL);
                }
                size_t iE = rb + nx - 1u;
                float cb1 = od * cmfd_base_bdry_f32(dg[iE], hx, bc[1], alb[1]);
                jxg[fb + nx] = (cb1 + dhx[fb + nx]) * pg[iE];
            }
        }
        // Y faces
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t i0 = (size_t)iz * xy + ix;
                size_t f0 = (size_t)iz * (ny + 1u) * nx + ix;
                float cb0 = od * cmfd_base_bdry_f32(dg[i0], hy, bc[2], alb[2]);
                jyg[f0] = -(cb0 + dhy[f0]) * pg[i0];
                for (uint32_t iy = 1u; iy < ny; iy++) {
                    size_t iL = (size_t)iz * xy + (size_t)(iy - 1u) * nx + ix;
                    size_t iR = iL + nx;
                    size_t fi = ((size_t)iz * (ny + 1u) + iy) * nx + ix;
                    float fL = get_adf(adf_in, g, 3u, iL, nn);
                    float fR = get_adf(adf_in, g, 2u, iR, nn);
                    float dt = od * cmfd_dtilde_f32(dg[iL], dg[iR], fL, fR, hy);
                    float dh = dhy[fi];
                    float pL = fL * pg[iL], pR = fR * pg[iR];
                    jyg[fi] = -dt * (pR - pL) + dh * (pR + pL);
                }
                size_t iE = (size_t)iz * xy + (size_t)(ny - 1u) * nx + ix;
                size_t fE = ((size_t)iz * (ny + 1u) + ny) * nx + ix;
                float cb1 = od * cmfd_base_bdry_f32(dg[iE], hy, bc[3], alb[3]);
                jyg[fE] = (cb1 + dhy[fE]) * pg[iE];
            }
        }
        // Z faces
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t i0 = (size_t)iy * nx + ix;
                float cb0 = od * cmfd_base_bdry_f32(dg[i0], hz, bc[4], alb[4]);
                jzg[i0] = -(cb0 + dhz[i0]) * pg[i0];
                for (uint32_t iz = 1u; iz < nz; iz++) {
                    size_t iL = (size_t)(iz - 1u) * xy + (size_t)iy * nx + ix;
                    size_t iR = iL + xy;
                    size_t fi = (size_t)iz * xy + (size_t)iy * nx + ix;
                    float fL = get_adf(adf_in, g, 5u, iL, nn);
                    float fR = get_adf(adf_in, g, 4u, iR, nn);
                    float dt = od * cmfd_dtilde_f32(dg[iL], dg[iR], fL, fR, hz);
                    float dh = dhz[fi];
                    float pL = fL * pg[iL], pR = fR * pg[iR];
                    jzg[fi] = -dt * (pR - pL) + dh * (pR + pL);
                }
                size_t iE = (size_t)(nz - 1u) * xy + (size_t)iy * nx + ix;
                size_t fE = (size_t)nz * xy + (size_t)iy * nx + ix;
                float cb1 = od * cmfd_base_bdry_f32(dg[iE], hz, bc[5], alb[5]);
                jzg[fE] = (cb1 + dhz[fE]) * pg[iE];
            }
        }
    }
}

static inline float nem_ghost_Lperp(float lc, float d_val, float h,
                                    uint32_t bc, float alb)
{
    if (bc == BM_NUCLEAR_BC_REFLECTIVE) return lc;
    if (bc == BM_NUCLEAR_BC_ZERO_FLUX) return -lc;
    float gamma = bc_gamma_f32(bc, alb);
    float num = 2.0f * d_val - h * gamma;
    float den = 2.0f * d_val + h * gamma;
    return den > 0.0f ? lc * (num / den) : 0.0f;
}

// 4th-order Finnemann polynomial NEM update along axis (0=x, 1=y, 2=z),
// updating face currents J_ax and CMFD correction Dhat_ax.
static void nem_update_axis(
    const float *d_in, const float *sr_in, const float *nsf_in,
    const float *s12_in, const float *s21_in, const float *adf_in,
    const float *phi, const float *lperp, double keff, float chi1, float chi2,
    uint32_t nx, uint32_t ny, uint32_t nz, float h_ax, uint32_t axis,
    uint32_t bc_lo, float alb_lo, uint32_t bc_hi, float alb_hi, float *ps_m,
    float *ps_p, float *ps_m_tmp, float *ps_p_tmp, float *a3_buf, float *a4_buf,
    float *j_ax, float *dhat_ax)
{
    size_t xy = (size_t)nx * ny;
    size_t nn = xy * nz;
    size_t stride = (axis == 0u) ? 1u : (axis == 1u ? (size_t)nx : xy);
    uint32_t n_ax = (axis == 0u) ? nx : (axis == 1u ? ny : nz);
    uint32_t f_lo = axis * 2u;
    uint32_t f_hi = axis * 2u + 1u;
    float inv_h = 1.0f / h_ax;
    float inv_h2 = inv_h * inv_h;
    float inv_k = (float)(1.0 / keff);

    // Initialize surface fluxes from ADF-continuous pair averages
    for (uint32_t g = 0u; g < 2u; g++) {
        const float *pg = phi + (size_t)g * nn;
        const float *dg = d_in + (size_t)g * nn;
        float *pm = ps_m + (size_t)g * nn;
        float *pp = ps_p + (size_t)g * nn;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                    uint32_t ia = (axis == 0u) ? ix : (axis == 1u ? iy : iz);
                    if (ia > 0u) {
                        size_t idL = id - stride;
                        float fL = get_adf(adf_in, g, f_hi, idL, nn);
                        float fR = get_adf(adf_in, g, f_lo, id, nn);
                        float dL = dg[idL], dR = dg[id];
                        float het = (dL * pg[idL] + dR * pg[id]) /
                                    (dL / fL + dR / fR);
                        pm[id] = het / fR;
                    } else {
                        if (bc_lo == BM_NUCLEAR_BC_ZERO_FLUX) pm[id] = 0.0f;
                        else if (bc_lo == BM_NUCLEAR_BC_REFLECTIVE) {
                            pm[id] = pg[id];
                        } else {
                            float gam = bc_gamma_f32(bc_lo, alb_lo);
                            pm[id] = pg[id] / (1.0f + (0.5f * h_ax * gam) /
                                                          dg[id]);
                        }
                    }
                    if (ia + 1u < n_ax) {
                        size_t idR = id + stride;
                        float fL = get_adf(adf_in, g, f_hi, id, nn);
                        float fR = get_adf(adf_in, g, f_lo, idR, nn);
                        float dL = dg[id], dR = dg[idR];
                        float het = (dL * pg[id] + dR * pg[idR]) /
                                    (dL / fL + dR / fR);
                        pp[id] = het / fL;
                    } else {
                        if (bc_hi == BM_NUCLEAR_BC_ZERO_FLUX) pp[id] = 0.0f;
                        else if (bc_hi == BM_NUCLEAR_BC_REFLECTIVE) {
                            pp[id] = pg[id];
                        } else {
                            float gam = bc_gamma_f32(bc_hi, alb_hi);
                            pp[id] = pg[id] / (1.0f + (0.5f * h_ax * gam) /
                                                          dg[id]);
                        }
                    }
                }
            }
        }
    }

    // Coupled 4th-order NEM moment & symmetric Jacobi face-flux iterations
    for (int outer = 0; outer < 3; outer++) {
        // 1. Solve exact 2x2 weighted-residual equations for (a3, a4) per node
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                    uint32_t ia = (axis == 0u) ? ix : (axis == 1u ? iy : iz);
                    float d0 = d_in[id], d1 = d_in[nn + id];
                    float sr0 = sr_in[id], sr1 = sr_in[nn + id];
                    float nsf0 = nsf_in[id], nsf1 = nsf_in[nn + id];
                    float s12 = s12_in[id];
                    float s21 = s21_in != NULL ? s21_in[id] : 0.0f;

                    float l1[2], l2[2];
                    for (uint32_t g = 0u; g < 2u; g++) {
                        const float *lg = lperp + (size_t)g * nn;
                        float dc = g == 0u ? d0 : d1;
                        float lc = lg[id];
                        float lm = ia > 0u
                                       ? lg[id - stride]
                                       : nem_ghost_Lperp(lc, dc, h_ax, bc_lo,
                                                         alb_lo);
                        float lp = ia + 1u < n_ax
                                       ? lg[id + stride]
                                       : nem_ghost_Lperp(lc, dc, h_ax, bc_hi,
                                                         alb_hi);
                        l1[g] = 0.5f * (lp - lm);
                        l2[g] = (lp - 2.0f * lc + lm) * (1.0f / 6.0f);
                    }

                    float m00 = chi1 * nsf0 * inv_k;
                    float m01 = chi1 * nsf1 * inv_k + s21;
                    float m10 = chi2 * nsf0 * inv_k + s12;
                    float m11 = chi2 * nsf1 * inv_k;

                    float a10 = ps_p[id] - ps_m[id];
                    float a11 = ps_p[nn + id] - ps_m[nn + id];
                    float a20 = ps_p[id] + ps_m[id] - 2.0f * phi[id];
                    float a21 =
                        ps_p[nn + id] + ps_m[nn + id] - 2.0f * phi[nn + id];

                    // w1 moment -> a3
                    double c00 = -6.0 * (double)d0 * inv_h2 -
                                 0.1 * ((double)sr0 - m00);
                    double c01 = 0.1 * (double)m01;
                    double c10 = 0.1 * (double)m10;
                    double c11 = -6.0 * (double)d1 * inv_h2 -
                                 0.1 * ((double)sr1 - m11);
                    double r0 = ((double)m00 - sr0) * a10 + (double)m01 * a11 -
                                l1[0];
                    double r1 = (double)m10 * a10 + ((double)m11 - sr1) * a11 -
                                l1[1];
                    double det1 = c00 * c11 - c01 * c10;
                    if (fabs(det1) > 1e-30) {
                        a3_buf[id] = (float)((r0 * c11 - r1 * c01) / det1);
                        a3_buf[nn + id] =
                            (float)((c00 * r1 - c10 * r0) / det1);
                    } else {
                        a3_buf[id] = 0.0f;
                        a3_buf[nn + id] = 0.0f;
                    }

                    // w2 moment -> a4
                    const double inv35 = 1.0 / 35.0;
                    double e00 = -4.0 * (double)d0 * inv_h2 -
                                 inv35 * ((double)sr0 - m00);
                    double e01 = inv35 * (double)m01;
                    double e10 = inv35 * (double)m10;
                    double e11 = -4.0 * (double)d1 * inv_h2 -
                                 inv35 * ((double)sr1 - m11);
                    double q0 = ((double)m00 - sr0) * a20 + (double)m01 * a21 -
                                l2[0];
                    double q1 = (double)m10 * a20 + ((double)m11 - sr1) * a21 -
                                l2[1];
                    double det2 = e00 * e11 - e01 * e10;
                    if (fabs(det2) > 1e-30) {
                        a4_buf[id] = (float)((q0 * e11 - q1 * e01) / det2);
                        a4_buf[nn + id] =
                            (float)((e00 * q1 - e10 * q0) / det2);
                    } else {
                        a4_buf[id] = 0.0f;
                        a4_buf[nn + id] = 0.0f;
                    }
                }
            }
        }

        // 2. Symmetric Jacobi face-flux continuity sweeps (exact mirror symmetry)
        for (int sw = 0; sw < 10; sw++) {
            for (uint32_t g = 0u; g < 2u; g++) {
                const float *dg = d_in + (size_t)g * nn;
                const float *pg = phi + (size_t)g * nn;
                const float *a3g = a3_buf + (size_t)g * nn;
                const float *a4g = a4_buf + (size_t)g * nn;
                const float *pm = ps_m + (size_t)g * nn;
                const float *pp = ps_p + (size_t)g * nn;
                float *pm_out = ps_m_tmp + (size_t)g * nn;
                float *pp_out = ps_p_tmp + (size_t)g * nn;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    for (uint32_t iy = 0u; iy < ny; iy++) {
                        for (uint32_t ix = 0u; ix < nx; ix++) {
                            size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                            uint32_t ia =
                                (axis == 0u) ? ix : (axis == 1u ? iy : iz);
                            // minus face
                            if (ia > 0u) {
                                size_t iL = id - stride;
                                float fL = get_adf(adf_in, g, f_hi, iL, nn);
                                float fR = get_adf(adf_in, g, f_lo, id, nn);
                                float dL = dg[iL], dR = dg[id];
                                float rhs_f =
                                    dL * (6.0f * pg[iL] - 2.0f * pm[iL] -
                                          0.5f * a3g[iL] - 0.2f * a4g[iL]) +
                                    dR * (6.0f * pg[id] - 2.0f * pp[id] +
                                          0.5f * a3g[id] - 0.2f * a4g[id]);
                                float het =
                                    rhs_f / (4.0f * (dL / fL + dR / fR));
                                pm_out[id] = het / fR;
                            } else if (bc_lo == BM_NUCLEAR_BC_ZERO_FLUX) {
                                pm_out[id] = 0.0f;
                            } else {
                                float gam = bc_gamma_f32(bc_lo, alb_lo);
                                float d0h = dg[id] * inv_h;
                                pm_out[id] =
                                    (d0h * (6.0f * pg[id] - 2.0f * pp[id] +
                                            0.5f * a3g[id] - 0.2f * a4g[id])) /
                                    (4.0f * d0h + gam);
                            }
                            // plus face
                            if (ia + 1u < n_ax) {
                                size_t iR = id + stride;
                                float fL = get_adf(adf_in, g, f_hi, id, nn);
                                float fR = get_adf(adf_in, g, f_lo, iR, nn);
                                float dL = dg[id], dR = dg[iR];
                                float rhs_f =
                                    dL * (6.0f * pg[id] - 2.0f * pm[id] -
                                          0.5f * a3g[id] - 0.2f * a4g[id]) +
                                    dR * (6.0f * pg[iR] - 2.0f * pp[iR] +
                                          0.5f * a3g[iR] - 0.2f * a4g[iR]);
                                float het =
                                    rhs_f / (4.0f * (dL / fL + dR / fR));
                                pp_out[id] = het / fL;
                            } else if (bc_hi == BM_NUCLEAR_BC_ZERO_FLUX) {
                                pp_out[id] = 0.0f;
                            } else {
                                float gam = bc_gamma_f32(bc_hi, alb_hi);
                                float d1h = dg[id] * inv_h;
                                pp_out[id] =
                                    (d1h * (6.0f * pg[id] - 2.0f * pm[id] -
                                            0.5f * a3g[id] - 0.2f * a4g[id])) /
                                    (4.0f * d1h + gam);
                            }
                        }
                    }
                }
            }
            memcpy(ps_m, ps_m_tmp, 2u * nn * sizeof(float));
            memcpy(ps_p, ps_p_tmp, 2u * nn * sizeof(float));
        }
    }

    // 3. Compute exact 4th-order NEM face currents and update CMFD Dhat
    size_t nf_ax = (axis == 0u)   ? ((size_t)(nx + 1u) * ny * nz)
                   : (axis == 1u) ? ((size_t)nx * (ny + 1u) * nz)
                                  : ((size_t)nx * ny * (nz + 1u));
    for (uint32_t g = 0u; g < 2u; g++) {
        const float *dg = d_in + (size_t)g * nn;
        const float *pg = phi + (size_t)g * nn;
        const float *pm = ps_m + (size_t)g * nn;
        const float *pp = ps_p + (size_t)g * nn;
        const float *a3g = a3_buf + (size_t)g * nn;
        const float *a4g = a4_buf + (size_t)g * nn;
        float *jg = j_ax + (size_t)g * nf_ax;
        float *dhg = dhat_ax + (size_t)g * nf_ax;

        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = (size_t)iz * xy + (size_t)iy * nx + ix;
                    uint32_t ia = (axis == 0u) ? ix : (axis == 1u ? iy : iz);
                    size_t f_id_lo, f_id_hi;
                    if (axis == 0u) {
                        f_id_lo = ((size_t)iz * ny + iy) * (nx + 1u) + ix;
                        f_id_hi = f_id_lo + 1u;
                    } else if (axis == 1u) {
                        f_id_lo = ((size_t)iz * (ny + 1u) + iy) * nx + ix;
                        f_id_hi = f_id_lo + nx;
                    } else {
                        f_id_lo = (size_t)iz * xy + (size_t)iy * nx + ix;
                        f_id_hi = f_id_lo + xy;
                    }
                    // Left boundary face (ia == 0)
                    if (ia == 0u) {
                        float jm = -(dg[id] * inv_h) *
                                   (-2.0f * pp[id] - 4.0f * pm[id] +
                                    6.0f * pg[id] + 0.5f * a3g[id] -
                                    0.2f * a4g[id]);
                        if (bc_lo == BM_NUCLEAR_BC_REFLECTIVE) jm = 0.0f;
                        jg[f_id_lo] = jm;
                        float cb =
                            2.5f * cmfd_base_bdry_f32(dg[id], h_ax, bc_lo, alb_lo);
                        float dh = (bc_lo == BM_NUCLEAR_BC_REFLECTIVE ||
                                    !(pg[id] > 0.0f))
                                       ? 0.0f
                                       : ((-jm - cb * pg[id]) / pg[id]);
                        if (cb + dh < 0.0f) dh = -cb;
                        dhg[f_id_lo] = dh;
                    }
                    // Plus face (interior or right boundary)
                    float jp = -(dg[id] * inv_h) *
                               (4.0f * pp[id] + 2.0f * pm[id] - 6.0f * pg[id] +
                                0.5f * a3g[id] + 0.2f * a4g[id]);
                    if (ia + 1u < n_ax) {
                        size_t iR = id + stride;
                        float jmR = -(dg[iR] * inv_h) *
                                    (-2.0f * pp[iR] - 4.0f * pm[iR] +
                                     6.0f * pg[iR] + 0.5f * a3g[iR] -
                                     0.2f * a4g[iR]);
                        float jface = 0.5f * (jp + jmR);
                        jg[f_id_hi] = jface;
                        float fL = get_adf(adf_in, g, f_hi, id, nn);
                        float fR = get_adf(adf_in, g, f_lo, iR, nn);
                        float dt =
                            2.5f * cmfd_dtilde_f32(dg[id], dg[iR], fL, fR, h_ax);
                        float pL = fL * pg[id], pR = fR * pg[iR];
                        float psum = pL + pR;
                        float dh = psum > 0.0f
                                       ? ((jface + dt * (pR - pL)) / psum)
                                       : 0.0f;
                        float lim = 0.95f * dt;
                        if (dh > lim) dh = lim;
                        if (dh < -lim) dh = -lim;
                        dhg[f_id_hi] = dh;
                    } else {
                        if (bc_hi == BM_NUCLEAR_BC_REFLECTIVE) jp = 0.0f;
                        jg[f_id_hi] = jp;
                        float cb =
                            2.5f * cmfd_base_bdry_f32(dg[id], h_ax, bc_hi, alb_hi);
                        float dh = (bc_hi == BM_NUCLEAR_BC_REFLECTIVE ||
                                    !(pg[id] > 0.0f))
                                       ? 0.0f
                                       : ((jp - cb * pg[id]) / pg[id]);
                        if (cb + dh < 0.0f) dh = -cb;
                        dhg[f_id_hi] = dh;
                    }
                }
            }
        }
    }
}

bm_status bm_cpu_nuclear_nem3d_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s12_in, const float *sigma_s21_in, const float *adf_in,
    float *phi_out, float *jx_out, float *jy_out, float *jz_out,
    float *power_out, float *keff_fq_out,
    const bm_nuclear_nem3d_params *params, bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_nem3d_params_check(params);
    if (st != BM_OK) return st;
    if (d_in == NULL || sigma_r_in == NULL || nu_sigma_f_in == NULL ||
        sigma_s12_in == NULL || phi_out == NULL || keff_fq_out == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    size_t xy = (size_t)nx * ny;
    size_t nn = xy * nz;
    size_t gnn = 2u * nn;
    size_t nfx = (size_t)(nx + 1u) * ny * nz;
    size_t nfy = (size_t)nx * (ny + 1u) * nz;
    size_t nfz = (size_t)nx * ny * (nz + 1u);

    const nuc_ptr_range outs[] = {
        {phi_out, gnn * sizeof(float)},
        {jx_out, jx_out != NULL ? 2u * nfx * sizeof(float) : 0u},
        {jy_out, jy_out != NULL ? 2u * nfy * sizeof(float) : 0u},
        {jz_out, jz_out != NULL ? 2u * nfz * sizeof(float) : 0u},
        {power_out, power_out != NULL ? nn * sizeof(float) : 0u},
        {keff_fq_out, 4u * sizeof(float)},
    };
    const nuc_ptr_range ins[] = {
        {d_in, gnn * sizeof(float)},
        {sigma_r_in, gnn * sizeof(float)},
        {nu_sigma_f_in, gnn * sizeof(float)},
        {sigma_s12_in, nn * sizeof(float)},
        {sigma_s21_in, sigma_s21_in != NULL ? nn * sizeof(float) : 0u},
        {adf_in, adf_in != NULL ? 12u * nn * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 6u, ins, 6u)) return BM_ERR_ARG;

    // Validate inputs strictly with NONFINITE > RANGE priority
    uint32_t fl = 0u;
    fl |= scan_f32_flags(d_in, gnn, 1, 0);
    fl |= scan_f32_flags(sigma_r_in, gnn, 0, 1);
    fl |= scan_f32_flags(nu_sigma_f_in, gnn, 0, 1);
    fl |= scan_f32_flags(sigma_s12_in, nn, 0, 1);
    if (sigma_s21_in != NULL) fl |= scan_f32_flags(sigma_s21_in, nn, 0, 1);
    if (adf_in != NULL) fl |= scan_f32_flags(adf_in, 12u * nn, 1, 0);
    if (fl != 0u) return flags_to_status(fl);

    double nsf_sum = 0.0;
    for (size_t i = 0u; i < gnn; i++) nsf_sum += (double)nu_sigma_f_in[i];
    if (!(nsf_sum > 0.0) || !isfinite(nsf_sum)) return BM_ERR_RANGE;

    float chi1 = params->chi1, chi2 = params->chi2;
    if (chi1 == 0.0f && chi2 == 0.0f) chi1 = 1.0f;
    uint32_t n_outer = params->n_cmfd_outer == 0u ? 6u : params->n_cmfd_outer;
    uint32_t n_inner = params->n_cmfd_inner == 0u ? 4u : params->n_cmfd_inner;
    float omega = params->omega == 0.0f ? 1.30f : params->omega;
    double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;
    int fixed_iters = (params->flags & BM_NUCLEAR_NEM_FLAG_FIXED_ITERS) != 0u;

    // Allocate workspace
    float *dx_hat = (float *)calloc(2u * nfx, sizeof(float));
    float *dy_hat = (float *)calloc(2u * nfy, sizeof(float));
    float *dz_hat = (float *)calloc(2u * nfz, sizeof(float));
    float *jx = (float *)calloc(2u * nfx, sizeof(float));
    float *jy = (float *)calloc(2u * nfy, sizeof(float));
    float *jz = (float *)calloc(2u * nfz, sizeof(float));
    float *lx = (float *)malloc(gnn * sizeof(float));
    float *ly = (float *)malloc(gnn * sizeof(float));
    float *lz = (float *)malloc(gnn * sizeof(float));
    float *lperp = (float *)malloc(gnn * sizeof(float));
    float *ps_m = (float *)malloc(gnn * sizeof(float));
    float *ps_p = (float *)malloc(gnn * sizeof(float));
    float *ps_m2 = (float *)malloc(gnn * sizeof(float));
    float *ps_p2 = (float *)malloc(gnn * sizeof(float));
    float *a3_b = (float *)malloc(gnn * sizeof(float));
    float *a4_b = (float *)malloc(gnn * sizeof(float));
    float *sf_cur = (float *)malloc(nn * sizeof(float));
    float *rhs_g = (float *)malloc(nn * sizeof(float));
    if (dx_hat == NULL || dy_hat == NULL || dz_hat == NULL || jx == NULL ||
        jy == NULL || jz == NULL || lx == NULL || ly == NULL || lz == NULL ||
        lperp == NULL || ps_m == NULL || ps_p == NULL || ps_m2 == NULL ||
        ps_p2 == NULL || a3_b == NULL || a4_b == NULL || sf_cur == NULL ||
        rhs_g == NULL) {
        free(dx_hat); free(dy_hat); free(dz_hat); free(jx); free(jy); free(jz);
        free(lx); free(ly); free(lz); free(lperp); free(ps_m); free(ps_p);
        free(ps_m2); free(ps_p2); free(a3_b); free(a4_b); free(sf_cur);
        free(rhs_g);
        return BM_ERR_MEMORY;
    }

    for (size_t i = 0u; i < gnn; i++) phi_out[i] = 1.0f;
    double keff = 1.0;
    uint32_t parts = resolve_threads(params->threads, nz, 2u);
    if (nn < 4096u) parts = 1u;

    // Helper block via inline loop: run CMFD power iterations
    uint32_t init_outer = n_outer * 3u;
    if (init_outer < 16u) init_outer = 16u;
    double inv_hx = 1.0 / (double)params->hx;
    double inv_hy = 1.0 / (double)params->hy;
    double inv_hz = 1.0 / (double)params->hz;

    // Initial CMFD warm-up (with Dhat = 0)
    int nem_bad = 0;
    for (uint32_t it = 0u; it < init_outer; it++) {
        double s_old = 0.0;
        for (size_t c = 0u; c < nn; c++) {
            double s = (double)nu_sigma_f_in[c] * phi_out[c] +
                       (double)nu_sigma_f_in[nn + c] * phi_out[nn + c];
            sf_cur[c] = (float)s;
            s_old += s;
        }
        if (!(s_old > 0.0) || !isfinite(s_old)) {
            nem_bad = 1;
            break;
        }
        float inv_k = (float)(1.0 / keff);
        for (uint32_t g = 0u; g < 2u; g++) {
            float cg = (g == 0u ? chi1 : chi2) * inv_k;
            for (size_t c = 0u; c < nn; c++) {
                float q = cg * sf_cur[c];
                if (g == 0u && sigma_s21_in != NULL) {
                    q += sigma_s21_in[c] * phi_out[nn + c];
                } else if (g == 1u) {
                    q += sigma_s12_in[c] * phi_out[c];
                }
                rhs_g[c] = q;
            }
            for (uint32_t s = 0u; s < n_inner; s++) {
                for (uint32_t c_idx = 0u; c_idx < 2u; c_idx++) {
                    uint32_t col = (s & 1u) ? (1u - c_idx) : c_idx;
                    nuc_nem_rbsor_ctx rctx = {
                        d_in,   sigma_r_in, adf_in,     dx_hat,  dy_hat,
                        dz_hat, rhs_g,      phi_out + (size_t)g * nn,
                        nx,     ny,         nz,         g,       col,
                        parts,  params->hx, params->hy, params->hz, omega,
                        1.0f,
                        {params->bc_type[0], params->bc_type[1],
                         params->bc_type[2], params->bc_type[3],
                         params->bc_type[4], params->bc_type[5]},
                        {params->albedo[0], params->albedo[1],
                         params->albedo[2], params->albedo[3],
                         params->albedo[4], params->albedo[5]}};
                    if (parts > 1u) bm_sme_pool_run(nem_rbsor_part, &rctx, parts);
                    else nem_rbsor_part(&rctx, 0u);
                }
            }
        }
        double s_new = 0.0, p2 = 0.0;
        for (size_t c = 0u; c < nn; c++) {
            double p0 = (double)phi_out[c], p1 = (double)phi_out[nn + c];
            s_new += (double)nu_sigma_f_in[c] * p0 +
                     (double)nu_sigma_f_in[nn + c] * p1;
            p2 += p0 * p0 + p1 * p1;
        }
        if (!(s_new > 0.0) || !(p2 > 0.0) || !isfinite(s_new) || !isfinite(p2)) {
            nem_bad = 1;
            break;
        }
        keff *= s_new / s_old;
        if (!(keff > 0.0) || !isfinite(keff)) {
            nem_bad = 1;
            break;
        }
        float inv_rms = (float)(1.0 / sqrt(p2 / (double)gnn));
        for (size_t i = 0u; i < gnn; i++) phi_out[i] *= inv_rms;
    }

    if (nem_bad) {
        free(dx_hat); free(dy_hat); free(dz_hat); free(jx); free(jy); free(jz);
        free(lx); free(ly); free(lz); free(lperp); free(ps_m); free(ps_p);
        free(ps_m2); free(ps_p2); free(a3_b); free(a4_b); free(sf_cur);
        free(rhs_g);
        return BM_ERR_RANGE;
    }

    nem_compute_cmfd_currents(d_in, adf_in, phi_out, dx_hat, dy_hat, dz_hat, jx,
                              jy, jz, nx, ny, nz, params->hx, params->hy,
                              params->hz, 1.0f, params->bc_type,
                              params->albedo);

    uint32_t cyc_used = 0u;
    double bal_err = 1.0;

    for (uint32_t cyc = 0u; cyc < params->n_cycles; cyc++) {
        cyc_used = cyc + 1u;
        double keff_prev = keff;

        // Compute directional leakages Lx, Ly, Lz from current face currents
        for (uint32_t g = 0u; g < 2u; g++) {
            const float *jxg = jx + (size_t)g * nfx;
            const float *jyg = jy + (size_t)g * nfy;
            const float *jzg = jz + (size_t)g * nfz;
            float *lxg = lx + (size_t)g * nn;
            float *lyg = ly + (size_t)g * nn;
            float *lzg = lz + (size_t)g * nn;
            for (uint32_t iz = 0u; iz < nz; iz++) {
                for (uint32_t iy = 0u; iy < ny; iy++) {
                    size_t rb = (size_t)iz * xy + (size_t)iy * nx;
                    size_t fx_b = ((size_t)iz * ny + iy) * (nx + 1u);
                    size_t fy_b = ((size_t)iz * (ny + 1u) + iy) * nx;
                    size_t fz_b = rb;
                    for (uint32_t ix = 0u; ix < nx; ix++) {
                        size_t id = rb + ix;
                        lxg[id] = (float)(((double)jxg[fx_b + ix + 1u] -
                                           jxg[fx_b + ix]) *
                                          inv_hx);
                        lyg[id] = (float)(((double)jyg[fy_b + nx + ix] -
                                           jyg[fy_b + ix]) *
                                          inv_hy);
                        lzg[id] = (float)(((double)jzg[fz_b + xy + ix] -
                                           jzg[fz_b + ix]) *
                                          inv_hz);
                    }
                }
            }
        }

        // NEM X update (transverse leakage = Ly + Lz)
        for (size_t i = 0u; i < gnn; i++) lperp[i] = ly[i] + lz[i];
        nem_update_axis(d_in, sigma_r_in, nu_sigma_f_in, sigma_s12_in,
                        sigma_s21_in, adf_in, phi_out, lperp, keff, chi1, chi2,
                        nx, ny, nz, params->hx, 0u, params->bc_type[0],
                        params->albedo[0], params->bc_type[1],
                        params->albedo[1], ps_m, ps_p, ps_m2, ps_p2, a3_b, a4_b,
                        jx, dx_hat);

        // NEM Y update (transverse leakage = Lx + Lz)
        for (size_t i = 0u; i < gnn; i++) lperp[i] = lx[i] + lz[i];
        nem_update_axis(d_in, sigma_r_in, nu_sigma_f_in, sigma_s12_in,
                        sigma_s21_in, adf_in, phi_out, lperp, keff, chi1, chi2,
                        nx, ny, nz, params->hy, 1u, params->bc_type[2],
                        params->albedo[2], params->bc_type[3],
                        params->albedo[3], ps_m, ps_p, ps_m2, ps_p2, a3_b, a4_b,
                        jy, dy_hat);

        // NEM Z update (transverse leakage = Lx + Ly)
        for (size_t i = 0u; i < gnn; i++) lperp[i] = lx[i] + ly[i];
        nem_update_axis(d_in, sigma_r_in, nu_sigma_f_in, sigma_s12_in,
                        sigma_s21_in, adf_in, phi_out, lperp, keff, chi1, chi2,
                        nx, ny, nz, params->hz, 2u, params->bc_type[4],
                        params->albedo[4], params->bc_type[5],
                        params->albedo[5], ps_m, ps_p, ps_m2, ps_p2, a3_b, a4_b,
                        jz, dz_hat);

        // CMFD global eigenvalue update with refreshed Dhat
        for (uint32_t it = 0u; it < n_outer; it++) {
            double s_old = 0.0;
            for (size_t c = 0u; c < nn; c++) {
                double s = (double)nu_sigma_f_in[c] * phi_out[c] +
                           (double)nu_sigma_f_in[nn + c] * phi_out[nn + c];
                sf_cur[c] = (float)s;
                s_old += s;
            }
            if (!(s_old > 0.0) || !isfinite(s_old)) {
                nem_bad = 1;
                break;
            }
            float inv_k = (float)(1.0 / keff);
            for (uint32_t g = 0u; g < 2u; g++) {
                float cg = (g == 0u ? chi1 : chi2) * inv_k;
                for (size_t c = 0u; c < nn; c++) {
                    float q = cg * sf_cur[c];
                    if (g == 0u && sigma_s21_in != NULL) {
                        q += sigma_s21_in[c] * phi_out[nn + c];
                    } else if (g == 1u) {
                        q += sigma_s12_in[c] * phi_out[c];
                    }
                    rhs_g[c] = q;
                }
                for (uint32_t s = 0u; s < n_inner; s++) {
                    for (uint32_t c_idx = 0u; c_idx < 2u; c_idx++) {
                        uint32_t col = (s & 1u) ? (1u - c_idx) : c_idx;
                        nuc_nem_rbsor_ctx rctx = {
                            d_in,   sigma_r_in, adf_in,     dx_hat,  dy_hat,
                            dz_hat, rhs_g,      phi_out + (size_t)g * nn,
                            nx,     ny,         nz,         g,       col,
                            parts,  params->hx, params->hy, params->hz, omega,
                            2.5f,
                            {params->bc_type[0], params->bc_type[1],
                             params->bc_type[2], params->bc_type[3],
                             params->bc_type[4], params->bc_type[5]},
                            {params->albedo[0], params->albedo[1],
                             params->albedo[2], params->albedo[3],
                             params->albedo[4], params->albedo[5]}};
                        if (parts > 1u) {
                            bm_sme_pool_run(nem_rbsor_part, &rctx, parts);
                        } else {
                            nem_rbsor_part(&rctx, 0u);
                        }
                    }
                }
            }
            double s_new = 0.0, p2 = 0.0;
            for (size_t c = 0u; c < nn; c++) {
                double p0 = (double)phi_out[c], p1 = (double)phi_out[nn + c];
                s_new += (double)nu_sigma_f_in[c] * p0 +
                         (double)nu_sigma_f_in[nn + c] * p1;
                p2 += p0 * p0 + p1 * p1;
            }
            if (!(s_new > 0.0) || !(p2 > 0.0) || !isfinite(s_new) || !isfinite(p2)) {
                nem_bad = 1;
                break;
            }
            keff *= s_new / s_old;
            if (!(keff > 0.0) || !isfinite(keff)) {
                nem_bad = 1;
                break;
            }
            float inv_rms = (float)(1.0 / sqrt(p2 / (double)gnn));
            for (size_t i = 0u; i < gnn; i++) phi_out[i] *= inv_rms;
        }
        if (nem_bad) break;

        nem_compute_cmfd_currents(d_in, adf_in, phi_out, dx_hat, dy_hat, dz_hat,
                                  jx, jy, jz, nx, ny, nz, params->hx,
                                  params->hy, params->hz, 2.5f, params->bc_type,
                                  params->albedo);

        // Evaluate exact node neutron balance residual
        double max_bal = 0.0, max_ref = 0.0;
        double inv_k = 1.0 / keff;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t iy = 0u; iy < ny; iy++) {
                size_t rb = (size_t)iz * xy + (size_t)iy * nx;
                size_t fx_b = ((size_t)iz * ny + iy) * (nx + 1u);
                size_t fy_b = ((size_t)iz * (ny + 1u) + iy) * nx;
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t id = rb + ix;
                    double sf = (double)nu_sigma_f_in[id] * phi_out[id] +
                                (double)nu_sigma_f_in[nn + id] *
                                    phi_out[nn + id];
                    for (uint32_t g = 0u; g < 2u; g++) {
                        size_t off_x = (size_t)g * nfx + fx_b + ix;
                        size_t off_y = (size_t)g * nfy + fy_b + ix;
                        size_t off_z = (size_t)g * nfz + id;
                        double leak =
                            ((double)jx[off_x + 1u] - jx[off_x]) * inv_hx +
                            ((double)jy[off_y + nx] - jy[off_y]) * inv_hy +
                            ((double)jz[off_z + xy] - jz[off_z]) * inv_hz;
                        double rem = (double)sigma_r_in[(size_t)g * nn + id] *
                                     phi_out[(size_t)g * nn + id];
                        double src = (g == 0u ? (double)chi1 : (double)chi2) *
                                     inv_k * sf;
                        if (g == 0u && sigma_s21_in != NULL) {
                            src += (double)sigma_s21_in[id] * phi_out[nn + id];
                        } else if (g == 1u) {
                            src += (double)sigma_s12_in[id] * phi_out[id];
                        }
                        double e = fabs(leak + rem - src);
                        double rf = fabs(rem) + fabs(src);
                        if (e > max_bal) max_bal = e;
                        if (rf > max_ref) max_ref = rf;
                    }
                }
            }
        }
        bal_err = max_ref > 0.0 ? (max_bal / max_ref) : max_bal;
        double k_rel = fabs(keff - keff_prev) / fabs(keff);
        if (!fixed_iters && cyc >= 1u && bal_err <= tol && k_rel <= tol) break;
    }

    // Compute power distribution and peaking factor F_q = max(P) / mean_active(P)
    double p_sum = 0.0, p_max = 0.0;
    uint32_t active_nodes = 0u;
    for (size_t c = 0u; c < nn; c++) {
        double p = (double)nu_sigma_f_in[c] * phi_out[c] +
                   (double)nu_sigma_f_in[nn + c] * phi_out[nn + c];
        if (!isfinite(p) || !isfinite(phi_out[c]) ||
            !isfinite(phi_out[nn + c])) {
            free(dx_hat); free(dy_hat); free(dz_hat); free(jx); free(jy);
            free(jz); free(lx); free(ly); free(lz); free(lperp); free(ps_m);
            free(ps_p); free(ps_m2); free(ps_p2); free(a3_b); free(a4_b);
            free(sf_cur); free(rhs_g);
            return BM_ERR_RANGE;
        }
        if (power_out != NULL) power_out[c] = (float)p;
        if (nu_sigma_f_in[c] > 0.0f || nu_sigma_f_in[nn + c] > 0.0f) {
            p_sum += p;
            if (p > p_max) p_max = p;
            active_nodes++;
        }
    }
    double fq = (active_nodes > 0u && p_sum > 0.0)
                    ? (p_max / (p_sum / (double)active_nodes))
                    : 1.0;

    if (nem_bad || !isfinite(keff) || !(keff > 0.0) || !isfinite(fq) ||
        !isfinite(bal_err)) {
        free(dx_hat); free(dy_hat); free(dz_hat); free(jx); free(jy); free(jz);
        free(lx); free(ly); free(lz); free(lperp); free(ps_m); free(ps_p);
        free(ps_m2); free(ps_p2); free(a3_b); free(a4_b); free(sf_cur);
        free(rhs_g);
        return BM_ERR_RANGE;
    }

    if (jx_out != NULL) memcpy(jx_out, jx, 2u * nfx * sizeof(float));
    if (jy_out != NULL) memcpy(jy_out, jy, 2u * nfy * sizeof(float));
    if (jz_out != NULL) memcpy(jz_out, jz, 2u * nfz * sizeof(float));
    keff_fq_out[0] = (float)keff;
    keff_fq_out[1] = (float)fq;
    keff_fq_out[2] = (float)bal_err;
    keff_fq_out[3] = (float)cyc_used;

    if (info != NULL) {
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(phi_out, gnn, &sc, &ss, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nn;
        info->iters_used = cyc_used;
        info->aux_count = active_nodes;
        info->total_value = keff;
        info->aux_value = fq;
        info->output_rms = sc * sqrt(ss / (double)gnn);
        info->output_peak = pk;
    }

    free(dx_hat); free(dy_hat); free(dz_hat); free(jx); free(jy); free(jz);
    free(lx); free(ly); free(lz); free(lperp); free(ps_m); free(ps_p);
    free(ps_m2); free(ps_p2); free(a3_b); free(a4_b); free(sf_cur);
    free(rhs_g);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched Thermal-Hydraulic Subchannel, Void Fraction, 5-Ring Fuel
//           Conduction, Tong W-3 DNBR & Doppler/Moderator Feedback Engine
// ---------------------------------------------------------------------------

typedef struct nuc_sub_ctx {
    const float *q_lin_in;
    const float *chan_in;
    float *h_out;
    float *p_out;
    float *void_out;
    float *t_fuel_out;
    float *dnbr_out;
    float *feedback_out;
    float *chan_summary_out;
    nuc_sub_resolved rp;
    uint32_t nz, b0, b1, parts;
    _Atomic uint32_t st_flags;
    double h_exit_sum[BM_NUCLEAR_MAX_THREADS];
    double min_dnbr[BM_NUCLEAR_MAX_THREADS];
    double ssq_sc[BM_NUCLEAR_MAX_THREADS];
    double ssq_ss[BM_NUCLEAR_MAX_THREADS];
    double peak[BM_NUCLEAR_MAX_THREADS];
    int want_diag;
} nuc_sub_ctx;

// Ring outer squared radii fraction: r_m / R_f = m / 5 for m = 0..5.
// delta(r_{m+1}^2 - r_m^2) / R_f^2 = (2*m + 1) / 25.
static const double k_ring_dr2[5] = {1.0 / 25.0, 3.0 / 25.0, 5.0 / 25.0,
                                     7.0 / 25.0, 9.0 / 25.0};

static void sub_part(void *vctx, uint32_t idx)
{
    nuc_sub_ctx *c = (nuc_sub_ctx *)vctx;
    uint32_t span = c->b1 - c->b0;
    uint32_t lo = c->b0 + (uint32_t)(((uint64_t)span * idx) / c->parts);
    uint32_t hi = c->b0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / c->parts);
    uint32_t nz = c->nz;
    const nuc_sub_resolved *r = &c->rp;

    double dz = (double)r->dz;
    double h_f = (double)r->h_f, h_fg = (double)r->h_fg;
    double inv_h_fg = 1.0 / h_fg;
    double t_sat = (double)r->t_sat, inv_cp = 1.0 / (double)r->cp_l;
    double rho_f = (double)r->rho_f, rho_g = (double)r->rho_g;
    double inv_rhof = 1.0 / rho_f, inv_rhog = 1.0 / rho_g;
    double rho_rat_m1 = rho_f / rho_g - 1.0;
    double mu_rat_m1 = (double)r->mu_f / (double)r->mu_g - 1.0;
    double c0 = (double)r->c0_drift, vgj = (double)r->v_gj;
    double beta_l = (double)r->beta_l, grav = (double)r->gravity;
    double kf_t = (double)r->k_fuel_t, tf_ref = (double)r->t_fuel_ref;
    double sq_tf_ref = sqrt(tf_ref);
    double rho_ref = (double)r->rho_mod_ref;
    double aD = (double)r->alpha_doppler, aM = (double)r->alpha_mod;
    double rough_term = pow((double)r->f_rough / 3.7, 1.11);
    double inv_2pi_rco = 1.0 / (NUC_TWO_PI * (double)r->r_co);
    double clad_res = log((double)r->r_co / (double)r->r_ci) /
                      (NUC_TWO_PI * (double)r->k_clad);
    double gap_res = 1.0 / (NUC_TWO_PI * (double)r->r_fuel * (double)r->h_gap);
    double inv_4pi_kf0 = 1.0 / (NUC_FOUR_PI * (double)r->k_fuel0);
    double kl_dh = (double)r->k_l / (double)r->d_hyd;
    double pr04 = pow((double)r->pr_l, 0.4);
    double d_in = (double)r->d_hyd / 0.0254;
    double f4_w3 = 0.2664 + 0.8357 * exp(-3.151 * (d_in > 10.0 ? 10.0 : d_in));

    double loc_he = 0.0, loc_mdnbr = 1e30, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t loc_fl = 0u;

    for (uint32_t b = lo; b < hi; b++) {
        const float *ch = c->chan_in + (size_t)b * 4u;
        const float *ql = c->q_lin_in + (size_t)b * nz;
        int bad = 0;
        for (int i = 0; i < 4; i++) {
            if (!isfinite(ch[i])) {
                loc_fl |= NUC_ST_NONFINITE;
                bad = 1;
            }
        }
        for (uint32_t k = 0u; k < nz; k++) {
            float qv = ql[k];
            if (!isfinite(qv)) {
                loc_fl |= NUC_ST_NONFINITE;
                bad = 1;
            } else if (qv < 0.0f) {
                loc_fl |= NUC_ST_RANGE;
                bad = 1;
            }
        }
        if (bad) continue;
        if (!(ch[0] > 0.0f) || !(ch[1] > 0.0f) || !(ch[2] > 0.0f) ||
            ch[3] < 0.0f) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }

        double mdot = (double)ch[0], h_in = (double)ch[1];
        double p_in = (double)ch[2], q_mult = (double)ch[3];
        double G = mdot / (double)r->a_flow;
        double Re = (G * (double)r->d_hyd) / (double)r->mu_f;
        if (!isfinite((float)G) || !isfinite((float)Re) || !((float)G > 0.0f)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        double fD;
        if (Re < 2300.0) {
            fD = 64.0 / (Re > 1.0 ? Re : 1.0);
        } else {
            double lg = -1.8 * log10(rough_term + 6.9 / Re);
            fD = 1.0 / (lg * lg);
        }
        double h_conv = 0.023 * pow(Re > 1.0 ? Re : 1.0, 0.8) * pr04 * kl_dh;
        double dp_fric_base =
            fD * ((double)r->dz / (double)r->d_hyd) * (0.5 * G * G * inv_rhof);
        if (!((float)h_conv > 0.0f) || !isfinite((float)h_conv) ||
            !isfinite((float)dp_fric_base)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        double G_M = G / 1356.23;
        if (G_M < 1.0) G_M = 1.0;
        if (G_M > 5.0) G_M = 5.0;
        double dh_sub_btu = (h_f - h_in) / 2326.0;
        if (dh_sub_btu < -100.0) dh_sub_btu = -100.0;
        if (dh_sub_btu > 600.0) dh_sub_btu = 600.0;
        double f5_w3 = 0.8258 + 0.000794 * dh_sub_btu;

        double h_cur = h_in;
        double p_cur = p_in;
        double min_dnbr_b = 1e6;
        double max_tcl_b = 0.0;
        double inv_mdot = 1.0 / mdot;
        int chan_ok = 1;

        float *ho = c->h_out + (size_t)b * nz;
        float *po = c->p_out + (size_t)b * nz;
        float *vo = c->void_out + (size_t)b * nz;
        float *to = c->t_fuel_out + (size_t)b * nz * 5u;
        float *dn = c->dnbr_out != NULL ? (c->dnbr_out + (size_t)b * nz) : NULL;
        float *fb =
            c->feedback_out != NULL ? (c->feedback_out + (size_t)b * nz) : NULL;

        for (uint32_t k = 0u; k < nz; k++) {
            double qk = (double)ql[k] * q_mult;
            double dh_k = (qk * dz) * inv_mdot;
            double h_next = h_cur + dh_k;
            double h_mid = 0.5 * (h_cur + h_next);
            h_cur = h_next;

            double xe = (h_mid - h_f) * inv_h_fg;
            double x = xe < 0.0 ? 0.0 : (xe > 1.0 ? 1.0 : xe);

            double t_bulk;
            if (h_mid < h_f) {
                t_bulk = t_sat + (h_mid - h_f) * inv_cp;
                if (t_bulk < 1.0) t_bulk = 1.0;
            } else if (h_mid <= h_f + h_fg) {
                t_bulk = t_sat;
            } else {
                t_bulk = t_sat + (h_mid - (h_f + h_fg)) * inv_cp;
            }

            double alpha, rho_m;
            if (x <= 0.0) {
                alpha = 0.0;
                double d_exp = beta_l * (t_bulk - t_sat);
                if (d_exp < -0.5) d_exp = -0.5;
                if (d_exp > 5.0) d_exp = 5.0;
                rho_m = rho_f / (1.0 + d_exp);
            } else if (x >= 1.0) {
                alpha = 1.0;
                rho_m = rho_g;
            } else {
                double jg = G * x * inv_rhog;
                double jf = G * (1.0 - x) * inv_rhof;
                double j = jg + jf;
                alpha = jg / (c0 * j + vgj);
                if (alpha < 0.0) alpha = 0.0;
                if (alpha > 1.0) alpha = 1.0;
                rho_m = (1.0 - alpha) * rho_f + alpha * rho_g;
            }

            // HEM two-phase friction multiplier + gravity pressure drop
            double phi2_lo = (1.0 + x * rho_rat_m1) *
                             pow(1.0 + x * mu_rat_m1, -0.25);
            double dp_k = phi2_lo * dp_fric_base + rho_m * grav * dz;
            double p_mid = p_cur - 0.5 * dp_k;
            p_cur -= dp_k;

            // Clad -> Gap -> 5-ring cylindrical fuel conduction
            double q_flux = qk * inv_2pi_rco;
            double t_co = t_bulk + q_flux / h_conv;
            double t_ci = t_co + qk * clad_res;
            double t_surf = t_ci + qk * gap_res;

            double t_ring[5];
            double t_outer = t_surf;
            double t_f_vol = 0.0;
            for (int m = 4; m >= 0; m--) {
                double dtheta = qk * inv_4pi_kf0 * k_ring_dr2[m];
                double t_in;
                if (kf_t == 0.0) {
                    t_in = t_outer + dtheta;
                } else {
                    // Exact Kirchhoff integral for k(T) = k0 / (1 + kf_t*(T - Tref))
                    double base = 1.0 + kf_t * (t_outer - tf_ref);
                    if (base < 0.1) base = 0.1;
                    double arg = kf_t * dtheta;
                    if (arg > 40.0) arg = 40.0;
                    t_in = t_outer + (base / kf_t) * expm1(arg);
                }
                t_ring[m] = t_in;
                t_f_vol += k_ring_dr2[m] * 0.5 * (t_in + t_outer);
                t_outer = t_in;
            }
            if (t_ring[0] > max_tcl_b) max_tcl_b = t_ring[0];

            // Tong W-3 DNBR correlation
            double p_psi = (p_mid > 0.0 ? p_mid : p_in) / 6894.757;
            if (p_psi < 1000.0) p_psi = 1000.0;
            if (p_psi > 2300.0) p_psi = 2300.0;
            double xe_c = xe < -0.25 ? -0.25 : (xe > 0.25 ? 0.25 : xe);
            double f1 = (2.022 - 0.0004302 * p_psi) +
                        (0.1722 - 0.0000984 * p_psi) *
                            exp((18.177 - 0.004129 * p_psi) * xe_c);
            double f2 =
                (0.1484 - 1.596 * xe_c + 0.1729 * xe_c * fabs(xe_c)) * G_M +
                1.037;
            double f3 = 1.157 - 0.869 * xe_c;
            double prod_w3 = f1 * f2 * f3 * f4_w3 * f5_w3;
            if (prod_w3 < 0.05) prod_w3 = 0.05;
            double q_chf = 3.15459e6 * prod_w3;
            double dnbr_k =
                q_flux > 1e-12 ? (q_chf / q_flux) : 1e6;
            if (dnbr_k > 1e6) dnbr_k = 1e6;
            if (dnbr_k < min_dnbr_b) min_dnbr_b = dnbr_k;

            // Doppler + moderator density reactivity feedback
            double t_f_pos = t_f_vol > 1.0 ? t_f_vol : 1.0;
            double fb_k =
                aD * (sqrt(t_f_pos) - sq_tf_ref) + aM * (rho_m - rho_ref);

            float hf = (float)h_mid, pf = (float)p_cur, af = (float)alpha;
            float tf0 = (float)t_ring[0], tf1 = (float)t_ring[1],
                  tf2 = (float)t_ring[2], tf3 = (float)t_ring[3],
                  tf4 = (float)t_ring[4];
            float dnf = (float)dnbr_k, fbf = (float)fb_k;
            if (!isfinite(hf) || !isfinite(pf) || !isfinite(af) ||
                !isfinite(tf0) || !isfinite(tf1) || !isfinite(tf2) ||
                !isfinite(tf3) || !isfinite(tf4) || !isfinite(dnf) ||
                !isfinite(fbf)) {
                chan_ok = 0;
                break;
            }
            ho[k] = hf;
            po[k] = pf;
            vo[k] = af;
            to[(size_t)k * 5u + 0u] = tf0;
            to[(size_t)k * 5u + 1u] = tf1;
            to[(size_t)k * 5u + 2u] = tf2;
            to[(size_t)k * 5u + 3u] = tf3;
            to[(size_t)k * 5u + 4u] = tf4;
            if (dn != NULL) dn[k] = dnf;
            if (fb != NULL) fb[k] = fbf;
            if (c->want_diag) {
                double av = fabs((double)tf0);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, (double)tf0);
            }
        }
        if (!chan_ok || !isfinite((float)h_cur) ||
            !isfinite((float)(p_in - p_cur))) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        if (c->chan_summary_out != NULL) {
            float *cs = c->chan_summary_out + (size_t)b * 4u;
            cs[0] = (float)h_cur;
            cs[1] = (float)(p_in - p_cur);
            cs[2] = (float)min_dnbr_b;
            cs[3] = (float)max_tcl_b;
        }
        loc_he += h_cur;
        if (min_dnbr_b < loc_mdnbr) loc_mdnbr = min_dnbr_b;
    }

    if (loc_fl != 0u) st_or_atomic(&c->st_flags, loc_fl);
    c->h_exit_sum[idx] = loc_he;
    c->min_dnbr[idx] = loc_mdnbr;
    c->ssq_sc[idx] = sc;
    c->ssq_ss[idx] = ss;
    c->peak[idx] = pk;
}

NUC_HIDDEN bm_status bm_nuclear_cpu_subchannel_range(
    const float *q_lin_in, const float *chan_in, float *h_out, float *p_out,
    float *void_out, float *t_fuel_out, float *dnbr_out, float *feedback_out,
    float *chan_summary_out, const bm_nuclear_subchannel_params *params,
    uint32_t b0, uint32_t b1, double *h_exit_sum_out, double *min_dnbr_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    nuc_sub_resolved rp;
    bm_status st = resolve_subchannel_params(params, &rp);
    if (st != BM_OK) return st;
    if (b0 >= b1) {
        if (h_exit_sum_out != NULL) *h_exit_sum_out = 0.0;
        if (min_dnbr_out != NULL) *min_dnbr_out = 1e6;
        if (ssq_sc_out != NULL) *ssq_sc_out = 0.0;
        if (ssq_ss_out != NULL) *ssq_ss_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 16u);
    nuc_sub_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.q_lin_in = q_lin_in;
    ctx.chan_in = chan_in;
    ctx.h_out = h_out;
    ctx.p_out = p_out;
    ctx.void_out = void_out;
    ctx.t_fuel_out = t_fuel_out;
    ctx.dnbr_out = dnbr_out;
    ctx.feedback_out = feedback_out;
    ctx.chan_summary_out = chan_summary_out;
    ctx.rp = rp;
    ctx.nz = params->nz;
    ctx.b0 = b0;
    ctx.b1 = b1;
    ctx.parts = parts;
    ctx.want_diag = (ssq_sc_out != NULL);
    for (uint32_t i = 0u; i < parts; i++) ctx.min_dnbr[i] = 1e30;
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(sub_part, &ctx, parts);
    else sub_part(&ctx, 0u);

    uint32_t fl = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double he = 0.0, md = 1e30, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t i = 0u; i < parts; i++) {
        he += ctx.h_exit_sum[i];
        if (ctx.min_dnbr[i] < md) md = ctx.min_dnbr[i];
        if (ctx.want_diag) {
            ssq_merge_d(&sc, &ss, ctx.ssq_sc[i], ctx.ssq_ss[i]);
            if (ctx.peak[i] > pk) pk = ctx.peak[i];
        }
    }
    if (h_exit_sum_out != NULL) *h_exit_sum_out = he;
    if (min_dnbr_out != NULL) *min_dnbr_out = md;
    if (ssq_sc_out != NULL) *ssq_sc_out = sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = ss;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_nuclear_subchannel_f32(
    const float *q_lin_in, const float *chan_in, float *h_out, float *p_out,
    float *void_out, float *t_fuel_out, float *dnbr_out, float *feedback_out,
    float *chan_summary_out, const bm_nuclear_subchannel_params *params,
    bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_subchannel_params_check(params);
    if (st != BM_OK) return st;
    if (q_lin_in == NULL || chan_in == NULL || h_out == NULL || p_out == NULL ||
        void_out == NULL || t_fuel_out == NULL) {
        return BM_ERR_ARG;
    }

    uint32_t B = params->batch, nz = params->nz;
    size_t bnz = (size_t)B * nz;
    const nuc_ptr_range outs[] = {
        {h_out, bnz * sizeof(float)},
        {p_out, bnz * sizeof(float)},
        {void_out, bnz * sizeof(float)},
        {t_fuel_out, bnz * 5u * sizeof(float)},
        {dnbr_out, dnbr_out != NULL ? bnz * sizeof(float) : 0u},
        {feedback_out, feedback_out != NULL ? bnz * sizeof(float) : 0u},
        {chan_summary_out,
         chan_summary_out != NULL ? (size_t)B * 4u * sizeof(float) : 0u},
    };
    const nuc_ptr_range ins[] = {
        {q_lin_in, bnz * sizeof(float)},
        {chan_in, (size_t)B * 4u * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;

    double he = 0.0, md = 1e6, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_nuclear_cpu_subchannel_range(
        q_lin_in, chan_in, h_out, p_out, void_out, t_fuel_out, dnbr_out,
        feedback_out, chan_summary_out, params, 0u, B, &he, &md,
        info != NULL ? &sc : NULL, info != NULL ? &ss : NULL,
        info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = nz;
        info->total_value = he;
        info->aux_value = md;
        info->output_rms = sc * sqrt(ss / (double)bnz);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: 3D Multi-Group Adjoint Neutron Importance & First-Order
//           Perturbation Reactivity Engine
// ---------------------------------------------------------------------------

// Exact derivative d(c_bc)/d(D) for outer boundary face leakage coefficient.
static inline double bc_dleak_dD(double d_val, double h, uint32_t bc,
                                 double albedo)
{
    if (bc == BM_NUCLEAR_BC_REFLECTIVE) return 0.0;
    if (bc == BM_NUCLEAR_BC_ZERO_FLUX) return 2.0 / (h * h);
    double gamma = (bc == BM_NUCLEAR_BC_VACUUM)
                       ? 0.5
                       : (0.5 * (1.0 - albedo) / (1.0 + albedo));
    if (gamma <= 0.0) return 0.0;
    // c_bc = 2*D*gamma / (h * (2*D + h*gamma))
    // d(c_bc)/dD = 2*gamma^2 / (2*D + h*gamma)^2 = 0.5 * (gamma / (D + 0.5*h*gamma))^2
    double b = 0.5 * h * gamma;
    double m = d_val > b ? d_val : b;
    double u = (gamma / m) / ((d_val / m) + (b / m));
    return 0.5 * u * u;
}

typedef struct nuc_pert_ctx {
    const float *d_in;
    const float *chi_in;
    const float *phi_adj;
    const float *phi_fwd;
    const float *d_sr;
    const float *d_nsf;
    const float *d_diff;
    const float *d_scat;
    float *drho_out;
    uint32_t nx, ny, nz, G;
    float dx, dy, dz;
    uint32_t bc[6];
    float alb[6];
    double inv_k0;
    double inv_denom;
    uint32_t p_beg, p_end, parts;
    _Atomic uint32_t st_flags;
} nuc_pert_ctx;

static void pert_part(void *vctx, uint32_t idx)
{
    nuc_pert_ctx *c = (nuc_pert_ctx *)vctx;
    uint32_t span = c->p_end - c->p_beg;
    uint32_t lo = c->p_beg + (uint32_t)(((uint64_t)span * idx) / c->parts);
    uint32_t hi =
        c->p_beg + (uint32_t)(((uint64_t)span * (idx + 1u)) / c->parts);
    uint32_t nx = c->nx, ny = c->ny, nz = c->nz, G = c->G;
    size_t xy = (size_t)nx * ny;
    size_t nc = xy * nz;
    size_t gnc = (size_t)G * nc;
    size_t g2nc = (size_t)G * G * nc;
    double inv_dx2 = 1.0 / ((double)c->dx * c->dx);
    double inv_dy2 = 1.0 / ((double)c->dy * c->dy);
    double inv_dz2 = 1.0 / ((double)c->dz * c->dz);
    uint32_t loc_fl = 0u;

    for (uint32_t pid = lo; pid < hi; pid++) {
        double dF_term = 0.0;
        double dL_term = 0.0;
        int bad = 0;

        const float *dsr_p = c->d_sr != NULL ? (c->d_sr + (size_t)pid * gnc)
                                             : NULL;
        const float *dnsf_p = c->d_nsf != NULL ? (c->d_nsf + (size_t)pid * gnc)
                                               : NULL;
        const float *dd_p = c->d_diff != NULL ? (c->d_diff + (size_t)pid * gnc)
                                              : NULL;
        const float *ds_p = c->d_scat != NULL ? (c->d_scat + (size_t)pid * g2nc)
                                              : NULL;

        if (dsr_p != NULL && scan_f32_flags(dsr_p, gnc, 0, 0) != 0u) bad = 1;
        if (dnsf_p != NULL && scan_f32_flags(dnsf_p, gnc, 0, 0) != 0u) bad = 1;
        if (dd_p != NULL && scan_f32_flags(dd_p, gnc, 0, 0) != 0u) bad = 1;
        if (ds_p != NULL && scan_f32_flags(ds_p, g2nc, 0, 0) != 0u) bad = 1;
        if (bad) {
            loc_fl |= NUC_ST_NONFINITE;
            continue;
        }

        // Removal & fission perturbations
        if (dsr_p != NULL) {
            for (size_t i = 0u; i < gnc; i++) {
                dL_term += (double)c->phi_adj[i] * (double)dsr_p[i] *
                           (double)c->phi_fwd[i];
            }
        }
        if (dnsf_p != NULL) {
            for (size_t cell = 0u; cell < nc; cell++) {
                double s_adj = 0.0, ds_fwd = 0.0;
                for (uint32_t g = 0u; g < G; g++) {
                    size_t off = (size_t)g * nc + cell;
                    s_adj += (double)c->chi_in[g] * (double)c->phi_adj[off];
                    ds_fwd += (double)dnsf_p[off] * (double)c->phi_fwd[off];
                }
                dF_term += s_adj * ds_fwd;
            }
        }
        // Scattering perturbation: -sum_{g'!=g} phi_adj[g] * dSigma_s(g'->g) * phi_fwd[g']
        if (ds_p != NULL) {
            for (uint32_t gf = 0u; gf < G; gf++) {
                for (uint32_t gt = 0u; gt < G; gt++) {
                    if (gf == gt) continue;
                    const float *dsp = ds_p + ((size_t)gf * G + gt) * nc;
                    const float *pf = c->phi_fwd + (size_t)gf * nc;
                    const float *pa = c->phi_adj + (size_t)gt * nc;
                    for (size_t cell = 0u; cell < nc; cell++) {
                        dL_term -= (double)pa[cell] * (double)dsp[cell] *
                                   (double)pf[cell];
                    }
                }
            }
        }
        // Exact first-order Frechet derivative of harmonic face diffusion + BC
        if (dd_p != NULL) {
            for (uint32_t g = 0u; g < G; g++) {
                const float *dg = c->d_in + (size_t)g * nc;
                const float *ddg = dd_p + (size_t)g * nc;
                const float *pf = c->phi_fwd + (size_t)g * nc;
                const float *pa = c->phi_adj + (size_t)g * nc;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    size_t zb = (size_t)iz * xy;
                    for (uint32_t iy = 0u; iy < ny; iy++) {
                        size_t rb = zb + (size_t)iy * nx;
                        for (uint32_t ix = 0u; ix < nx; ix++) {
                            size_t id = rb + ix;
                            double di = (double)dg[id], ddi = (double)ddg[id];
                            double pfi = (double)pf[id], pai = (double)pa[id];
                            if (ix + 1u < nx) {
                                double dj = (double)dg[id + 1u],
                                       ddj = (double)ddg[id + 1u];
                                double sumd = di + dj;
                                double dDij =
                                    2.0 * (dj * dj * ddi + di * di * ddj) /
                                    (sumd * sumd);
                                dL_term += dDij * inv_dx2 *
                                           (pai - (double)pa[id + 1u]) *
                                           (pfi - (double)pf[id + 1u]);
                            }
                            if (iy + 1u < ny) {
                                double dj = (double)dg[id + nx],
                                       ddj = (double)ddg[id + nx];
                                double sumd = di + dj;
                                double dDij =
                                    2.0 * (dj * dj * ddi + di * di * ddj) /
                                    (sumd * sumd);
                                dL_term += dDij * inv_dy2 *
                                           (pai - (double)pa[id + nx]) *
                                           (pfi - (double)pf[id + nx]);
                            }
                            if (iz + 1u < nz) {
                                double dj = (double)dg[id + xy],
                                       ddj = (double)ddg[id + xy];
                                double sumd = di + dj;
                                double dDij =
                                    2.0 * (dj * dj * ddi + di * di * ddj) /
                                    (sumd * sumd);
                                dL_term += dDij * inv_dz2 *
                                           (pai - (double)pa[id + xy]) *
                                           (pfi - (double)pf[id + xy]);
                            }
                            if (ix == 0u) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dx, c->bc[0],
                                                c->alb[0]) *
                                    ddi * pai * pfi;
                            }
                            if (ix + 1u == nx) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dx, c->bc[1],
                                                c->alb[1]) *
                                    ddi * pai * pfi;
                            }
                            if (iy == 0u) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dy, c->bc[2],
                                                c->alb[2]) *
                                    ddi * pai * pfi;
                            }
                            if (iy + 1u == ny) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dy, c->bc[3],
                                                c->alb[3]) *
                                    ddi * pai * pfi;
                            }
                            if (iz == 0u) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dz, c->bc[4],
                                                c->alb[4]) *
                                    ddi * pai * pfi;
                            }
                            if (iz + 1u == nz) {
                                dL_term +=
                                    bc_dleak_dD(di, c->dz, c->bc[5],
                                                c->alb[5]) *
                                    ddi * pai * pfi;
                            }
                        }
                    }
                }
            }
        }
        double drho = (c->inv_k0 * dF_term - dL_term) * c->inv_denom;
        float drf = (float)drho;
        if (!isfinite(drf)) {
            loc_fl |= NUC_ST_RANGE;
            continue;
        }
        c->drho_out[pid] = drf;
    }
    if (loc_fl != 0u) st_or_atomic(&c->st_flags, loc_fl);
}

NUC_HIDDEN bm_status bm_nuclear_cpu_pert_range(
    const float *d_in, const float *chi_in, const float *phi_adj,
    const float *phi_fwd, const float *d_sr, const float *d_nsf,
    const float *d_diff, const float *d_scat, float *drho_out,
    const bm_nuclear_adjoint_params *params, double k0, double denom,
    uint32_t p_beg, uint32_t p_end)
{
    if (p_beg >= p_end) return BM_OK;
    if (!(k0 > 0.0) || !(denom > 0.0) || !isfinite(k0) || !isfinite(denom)) {
        return BM_ERR_RANGE;
    }
    uint32_t span = p_end - p_beg;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    nuc_pert_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.d_in = d_in;
    ctx.chi_in = chi_in;
    ctx.phi_adj = phi_adj;
    ctx.phi_fwd = phi_fwd;
    ctx.d_sr = d_sr;
    ctx.d_nsf = d_nsf;
    ctx.d_diff = d_diff;
    ctx.d_scat = d_scat;
    ctx.drho_out = drho_out;
    ctx.nx = params->nx;
    ctx.ny = params->ny;
    ctx.nz = params->nz;
    ctx.G = params->n_groups;
    ctx.dx = params->dx;
    ctx.dy = params->dy;
    ctx.dz = params->dz;
    for (int f = 0; f < 6; f++) {
        ctx.bc[f] = params->bc_type[f];
        ctx.alb[f] = params->albedo[f];
    }
    ctx.inv_k0 = 1.0 / k0;
    ctx.inv_denom = 1.0 / denom;
    ctx.p_beg = p_beg;
    ctx.p_end = p_end;
    ctx.parts = parts;
    atomic_init(&ctx.st_flags, 0u);

    if (parts > 1u) bm_sme_pool_run(pert_part, &ctx, parts);
    else pert_part(&ctx, 0u);

    uint32_t fl = atomic_load_explicit(&ctx.st_flags, memory_order_relaxed);
    return flags_to_status(fl);
}

bm_status bm_cpu_nuclear_adjoint_f32(
    const float *d_in, const float *sigma_r_in, const float *nu_sigma_f_in,
    const float *sigma_s_in, const float *chi_in, const float *chi_d_in,
    const float *inv_v_in, const float *phi_fwd_in, const float *d_sr_in,
    const float *d_nsf_in, const float *d_diff_in, const float *d_scat_in,
    float *phi_adj_out, float *drho_out, float *kinetics_out,
    const bm_nuclear_adjoint_params *params, bm_nuclear_info *info)
{
    bm_status st = bm_nuclear_adjoint_params_check(params);
    if (st != BM_OK) return st;
    if (d_in == NULL || sigma_r_in == NULL || nu_sigma_f_in == NULL ||
        chi_in == NULL || phi_adj_out == NULL || kinetics_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t P = params->n_perturbs;
    if (P > 0u && (phi_fwd_in == NULL || drho_out == NULL)) return BM_ERR_ARG;

    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    uint32_t G = params->n_groups;
    size_t nc = (size_t)nx * ny * nz;
    size_t gnc = (size_t)G * nc;
    size_t g2nc = (size_t)G * G * nc;

    const nuc_ptr_range outs[] = {
        {phi_adj_out, gnc * sizeof(float)},
        {drho_out, P > 0u ? (size_t)P * sizeof(float) : 0u},
        {kinetics_out, 4u * sizeof(float)},
    };
    const nuc_ptr_range ins[] = {
        {d_in, gnc * sizeof(float)},
        {sigma_r_in, gnc * sizeof(float)},
        {nu_sigma_f_in, gnc * sizeof(float)},
        {sigma_s_in, sigma_s_in != NULL ? g2nc * sizeof(float) : 0u},
        {chi_in, (size_t)G * sizeof(float)},
        {chi_d_in, chi_d_in != NULL ? (size_t)G * sizeof(float) : 0u},
        {inv_v_in, inv_v_in != NULL ? (size_t)G * sizeof(float) : 0u},
        {phi_fwd_in, phi_fwd_in != NULL ? gnc * sizeof(float) : 0u},
        {d_sr_in, (P > 0u && d_sr_in != NULL) ? (size_t)P * gnc * sizeof(float)
                                              : 0u},
        {d_nsf_in,
         (P > 0u && d_nsf_in != NULL) ? (size_t)P * gnc * sizeof(float) : 0u},
        {d_diff_in,
         (P > 0u && d_diff_in != NULL) ? (size_t)P * gnc * sizeof(float) : 0u},
        {d_scat_in,
         (P > 0u && d_scat_in != NULL) ? (size_t)P * g2nc * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 12u)) return BM_ERR_ARG;

    // Validate all active inputs strictly with NONFINITE > RANGE priority
    uint32_t fl = 0u;
    fl |= scan_f32_flags(d_in, gnc, 1, 0);
    fl |= scan_f32_flags(sigma_r_in, gnc, 0, 1);
    fl |= scan_f32_flags(nu_sigma_f_in, gnc, 0, 1);
    if (sigma_s_in != NULL) fl |= scan_f32_flags(sigma_s_in, g2nc, 0, 1);
    fl |= scan_f32_flags(chi_in, G, 0, 1);
    if (chi_d_in != NULL) fl |= scan_f32_flags(chi_d_in, G, 0, 1);
    if (inv_v_in != NULL) fl |= scan_f32_flags(inv_v_in, G, 1, 0);
    if (phi_fwd_in != NULL) fl |= scan_f32_flags(phi_fwd_in, gnc, 0, 0);
    if (P > 0u) {
        if (d_sr_in != NULL) fl |= scan_f32_flags(d_sr_in, (size_t)P * gnc, 0, 0);
        if (d_nsf_in != NULL) fl |= scan_f32_flags(d_nsf_in, (size_t)P * gnc, 0, 0);
        if (d_diff_in != NULL) fl |= scan_f32_flags(d_diff_in, (size_t)P * gnc, 0, 0);
        if (d_scat_in != NULL) fl |= scan_f32_flags(d_scat_in, (size_t)P * g2nc, 0, 0);
    }
    if (fl != 0u) return flags_to_status(fl);

    double chi_sum = 0.0, nsf_sum = 0.0;
    for (uint32_t g = 0u; g < G; g++) chi_sum += (double)chi_in[g];
    for (size_t i = 0u; i < gnc; i++) nsf_sum += (double)nu_sigma_f_in[i];
    if (!(chi_sum > 0.0) || !(nsf_sum > 0.0) || !isfinite(chi_sum) ||
        !isfinite(nsf_sum)) {
        return BM_ERR_RANGE;
    }

    int use_mg = (params->flags & BM_NUCLEAR_DIFF_FLAG_NO_MG) == 0u;
    int fixed_iters = (params->flags & BM_NUCLEAR_DIFF_FLAG_FIXED_ITERS) != 0u;
    uint32_t n_inner = params->n_inner == 0u ? 4u : params->n_inner;
    float omega = params->omega == 0.0f ? 1.35f : params->omega;
    double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;

    nuc_mg_level lvs[NUC_MG_MAX_LEVELS];
    uint32_t n_lv = 0u;
    st = build_diff_mg_hierarchy(d_in, sigma_r_in, nu_sigma_f_in, sigma_s_in,
                                 nx, ny, nz, G, params->dx, params->dy,
                                 params->dz, params->bc_type, params->albedo,
                                 use_mg, lvs, &n_lv);
    if (st != BM_OK) return st;

    float *sf_cur = (float *)malloc(nc * sizeof(float));
    float *sf_new = (float *)malloc(nc * sizeof(float));
    float *rhs_g = (float *)malloc(nc * sizeof(float));
    if (sf_cur == NULL || sf_new == NULL || rhs_g == NULL) {
        free(sf_cur);
        free(sf_new);
        free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_MEMORY;
    }

    double keff = 1.0;

    // Coarsest-level adjoint FMG warm-start when n_lv > 1
    if (n_lv > 1u) {
        uint32_t clv = n_lv - 1u;
        size_t ncc = lvs[clv].ncells;
        float *cphi = (float *)malloc((size_t)G * ncc * sizeof(float));
        float *csf = (float *)malloc(ncc * sizeof(float));
        float *crhs = (float *)malloc(ncc * sizeof(float));
        if (cphi == NULL || csf == NULL || crhs == NULL) {
            free(cphi); free(csf); free(crhs);
            free(sf_cur); free(sf_new); free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_MEMORY;
        }
        for (size_t i = 0u; i < (size_t)G * ncc; i++) cphi[i] = 1.0f;
        for (uint32_t it = 0u; it < 28u; it++) {
            double s_old = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                double s = 0.0;
                for (uint32_t g = 0u; g < G; g++) {
                    s += (double)chi_in[g] * (double)cphi[(size_t)g * ncc + c];
                }
                csf[c] = (float)s;
                s_old += s;
            }
            if (!(s_old > 0.0) || !isfinite(s_old)) break;
            float inv_k = (float)(1.0 / keff);
            // Reverse group order (G-1 -> 0) for transposed scattering sweep!
            for (uint32_t gg = G; gg > 0u; gg--) {
                uint32_t g = gg - 1u;
                for (size_t c = 0u; c < ncc; c++) {
                    float q = (lvs[clv].nsf[(size_t)g * ncc + c] * inv_k) * csf[c];
                    if (lvs[clv].ss != NULL) {
                        for (uint32_t gp = 0u; gp < G; gp++) {
                            if (gp == g) continue;
                            // Transposed scattering: sigma_s(g -> gp)
                            q += lvs[clv].ss[((size_t)g * G + gp) * ncc + c] *
                                 cphi[(size_t)gp * ncc + c];
                        }
                    }
                    crhs[c] = q;
                }
                run_rbsor_sweeps(lvs[clv].op + (size_t)g * ncc, crhs,
                                 cphi + (size_t)g * ncc, lvs[clv].nx,
                                 lvs[clv].ny, lvs[clv].nz, 6u, omega, 1u);
            }
            double s_new = 0.0, p2 = 0.0;
            for (size_t c = 0u; c < ncc; c++) {
                double s = 0.0;
                for (uint32_t g = 0u; g < G; g++) {
                    float v = cphi[(size_t)g * ncc + c];
                    s += (double)chi_in[g] * (double)v;
                    p2 += (double)v * (double)v;
                }
                s_new += s;
            }
            if (!(s_new > 0.0) || !(p2 > 0.0)) break;
            keff *= s_new / s_old;
            float inv_rms = (float)(1.0 / sqrt(p2 / ((double)G * (double)ncc)));
            for (size_t i = 0u; i < (size_t)G * ncc; i++) cphi[i] *= inv_rms;
        }
        size_t xy = (size_t)nx * ny;
        size_t xyc = (size_t)lvs[clv].nx * lvs[clv].ny;
        uint32_t sh = clv;
        for (uint32_t g = 0u; g < G; g++) {
            const float *src = cphi + (size_t)g * ncc;
            float *dst = phi_adj_out + (size_t)g * nc;
            for (uint32_t fz = 0u; fz < nz; fz++) {
                uint32_t cz = fz >> sh;
                if (cz >= lvs[clv].nz) cz = lvs[clv].nz - 1u;
                for (uint32_t fy = 0u; fy < ny; fy++) {
                    uint32_t cy = fy >> sh;
                    if (cy >= lvs[clv].ny) cy = lvs[clv].ny - 1u;
                    for (uint32_t fx = 0u; fx < nx; fx++) {
                        uint32_t cx = fx >> sh;
                        if (cx >= lvs[clv].nx) cx = lvs[clv].nx - 1u;
                        dst[(size_t)fz * xy + (size_t)fy * nx + fx] =
                            src[(size_t)cz * xyc + (size_t)cy * lvs[clv].nx +
                                cx];
                    }
                }
            }
        }
        free(cphi); free(csf); free(crhs);
    } else {
        for (size_t i = 0u; i < gnc; i++) phi_adj_out[i] = 1.0f;
    }

    // Initial adjoint fission source S^*(c) = sum_g chi_g * phi_adj_g(c)
    double sf_sum = 0.0;
    for (size_t c = 0u; c < nc; c++) {
        double s = 0.0;
        for (uint32_t g = 0u; g < G; g++) {
            s += (double)chi_in[g] * (double)phi_adj_out[(size_t)g * nc + c];
        }
        sf_cur[c] = (float)s;
        sf_sum += s;
    }
    if (!(sf_sum > 0.0) || !isfinite(sf_sum)) {
        free(sf_cur); free(sf_new); free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_RANGE;
    }

    uint32_t n_pre = (n_inner + 1u) / 2u;
    uint32_t n_post = n_inner - n_pre;
    if (n_lv > 1u && n_post == 0u) n_post = 1u;
    uint32_t iters_used = 0u;
    double rel_res = 1.0;

    for (uint32_t it = 0u; it < params->max_outer; it++) {
        iters_used = it + 1u;
        float inv_k = (float)(1.0 / keff);
        // Reverse group sweep G-1 -> 0 matches adjoint transposed downscattering
        for (uint32_t gg = G; gg > 0u; gg--) {
            uint32_t g = gg - 1u;
            const float *nsfg = nu_sigma_f_in + (size_t)g * nc;
            for (size_t c = 0u; c < nc; c++) {
                float q = (nsfg[c] * inv_k) * sf_cur[c];
                if (sigma_s_in != NULL) {
                    for (uint32_t gp = 0u; gp < G; gp++) {
                        if (gp == g) continue;
                        q += sigma_s_in[((size_t)g * G + gp) * nc + c] *
                             phi_adj_out[(size_t)gp * nc + c];
                    }
                }
                rhs_g[c] = q;
            }
            mg_vcycle_group(lvs, n_lv, g, phi_adj_out + (size_t)g * nc, rhs_g,
                            n_pre, n_post, omega, params->threads);
        }

        double sf_new_sum = 0.0, sf_diff2 = 0.0, sf_norm2 = 0.0, p2 = 0.0;
        for (size_t c = 0u; c < nc; c++) {
            double s = 0.0;
            for (uint32_t g = 0u; g < G; g++) {
                float v = phi_adj_out[(size_t)g * nc + c];
                if (!isfinite(v)) {
                    free(sf_cur); free(sf_new); free(rhs_g);
                    nuc_mg_free(lvs, n_lv);
                    return BM_ERR_RANGE;
                }
                s += (double)chi_in[g] * (double)v;
                p2 += (double)v * (double)v;
            }
            sf_new[c] = (float)s;
            sf_new_sum += s;
        }
        if (!(sf_new_sum > 0.0) || !(p2 > 0.0) || !isfinite(sf_new_sum) ||
            !isfinite(p2)) {
            free(sf_cur); free(sf_new); free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return BM_ERR_RANGE;
        }
        double keff_new = keff * (sf_new_sum / sf_sum);
        double k_rel = fabs(keff_new - keff) / fabs(keff_new);
        double scale_sf = sf_sum / sf_new_sum;
        for (size_t c = 0u; c < nc; c++) {
            double d = (double)sf_new[c] * scale_sf - (double)sf_cur[c];
            sf_diff2 += d * d;
            sf_norm2 += (double)sf_cur[c] * (double)sf_cur[c];
        }
        double s_rel = sf_norm2 > 0.0 ? sqrt(sf_diff2 / sf_norm2) : 0.0;

        float inv_rms = (float)(1.0 / sqrt(p2 / (double)gnc));
        for (size_t i = 0u; i < gnc; i++) phi_adj_out[i] *= inv_rms;
        double new_sf_sum_scaled = 0.0;
        for (size_t c = 0u; c < nc; c++) {
            sf_cur[c] = sf_new[c] * inv_rms;
            new_sf_sum_scaled += (double)sf_cur[c];
        }
        sf_sum = new_sf_sum_scaled;
        keff = keff_new;
        rel_res = k_rel > s_rel ? k_rel : s_rel;

        if (!fixed_iters && it >= 2u && rel_res <= tol) {
            double exact_res = compute_diff_residual(
                lvs[0].op, nu_sigma_f_in, sigma_s_in, chi_in, phi_adj_out, keff,
                nx, ny, nz, G, 1);
            rel_res = exact_res;
            if (exact_res <= tol) break;
        }
    }

    rel_res = compute_diff_residual(lvs[0].op, nu_sigma_f_in, sigma_s_in,
                                    chi_in, phi_adj_out, keff, nx, ny, nz, G,
                                    1);
    if (!isfinite(keff) || !(keff > 0.0)) {
        free(sf_cur); free(sf_new); free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_RANGE;
    }

    // Compute <phi^*, F phi>, beta_eff, Lambda_eff, and P perturbation worths
    double beta_eff = 0.0, lambda_eff = 0.0;
    double f_denom = 0.0;
    const float *phi_ref = phi_fwd_in != NULL ? phi_fwd_in : phi_adj_out;
    double num_beta = 0.0, num_lam = 0.0;
    for (size_t c = 0u; c < nc; c++) {
        double s_fwd = 0.0, s_adj = 0.0, s_adj_d = 0.0;
        for (uint32_t g = 0u; g < G; g++) {
            size_t off = (size_t)g * nc + c;
            double pf = (double)phi_ref[off];
            double pa = (double)phi_adj_out[off];
            double iv = inv_v_in != NULL ? (double)inv_v_in[g] : 1.0;
            double cd = chi_d_in != NULL ? (double)chi_d_in[g] : (double)chi_in[g];
            s_fwd += (double)nu_sigma_f_in[off] * pf;
            s_adj += (double)chi_in[g] * pa;
            s_adj_d += cd * pa;
            num_lam += iv * pa * pf;
        }
        f_denom += s_adj * s_fwd;
        num_beta += s_adj_d * s_fwd;
    }
    if (f_denom > 0.0 && isfinite(f_denom)) {
        beta_eff = (double)params->beta_phys * (num_beta / f_denom);
        lambda_eff = num_lam / f_denom;
    } else if (P > 0u) {
        free(sf_cur); free(sf_new); free(rhs_g);
        nuc_mg_free(lvs, n_lv);
        return BM_ERR_RANGE;
    }

    if (P > 0u) {
        double k0 = params->keff_fwd > 0.0f ? (double)params->keff_fwd : keff;
        st = bm_nuclear_cpu_pert_range(d_in, chi_in, phi_adj_out, phi_fwd_in,
                                       d_sr_in, d_nsf_in, d_diff_in, d_scat_in,
                                       drho_out, params, k0, f_denom, 0u, P);
        if (st != BM_OK) {
            free(sf_cur); free(sf_new); free(rhs_g);
            nuc_mg_free(lvs, n_lv);
            return st;
        }
    }

    kinetics_out[0] = (float)keff;
    kinetics_out[1] = (float)beta_eff;
    kinetics_out[2] = (float)lambda_eff;
    kinetics_out[3] = (float)rel_res;

    if (info != NULL) {
        double sc = 0.0, ss = 0.0, pk = 0.0;
        compute_rms_peak_f32(phi_adj_out, gnc, &sc, &ss, &pk);
        memset(info, 0, sizeof *info);
        info->cpu_items = P > 0u ? P : (uint32_t)nc;
        info->iters_used = iters_used;
        info->aux_count = P;
        info->total_value = keff;
        info->aux_value = beta_eff;
        info->output_rms = sc * sqrt(ss / (double)gnc);
        info->output_peak = pk;
    }

    free(sf_cur); free(sf_new); free(rhs_g);
    nuc_mg_free(lvs, n_lv);
    return BM_OK;
}
