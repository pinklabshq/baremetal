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

#include <baremetal/econ.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational macroeconomics, dynamic
// programming, heterogeneous-agent equilibrium, DSGE generalized Schur,
// continuous-time mean-field game, and Walrasian equilibrium engine. Emits
// zero SVE instructions and contains zero Apple compute framework calls.

#define ECON_HIDDEN __attribute__((visibility("hidden")))

#define ECON_ST_NONFINITE 1u
#define ECON_ST_RANGE 2u
#define ECON_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status Helpers & Overlap / Norm Utilities
// ---------------------------------------------------------------------------

static pthread_once_t g_econ_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_econ_pcores = 1u;

static void detect_econ_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ECON_MAX_THREADS) cores = BM_ECON_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_econ_pcores = cores;
}

ECON_HIDDEN uint32_t bm_econ_pcores(void)
{
    pthread_once(&g_econ_pcores_once, detect_econ_pcores);
    return g_econ_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_econ_pcores() : requested;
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
    if ((f & ECON_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & ECON_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct econ_ptr_range {
    const void *ptr;
    size_t len;
} econ_ptr_range;

static int check_ptr_overlaps(const econ_ptr_range *outs, size_t n_outs,
                              const econ_ptr_range *ins, size_t n_ins)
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

// NEON finite-check helper (pre-checks NaN/Inf before vminq/vmaxq).
static inline uint32_t neon_check_finite_arr(const float *a, size_t n)
{
    size_t i = 0u;
    float32x4_t v_inf = vdupq_n_f32(INFINITY);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(a + i);
        uint32x4_t not_nan = vceqq_f32(vx, vx);
        uint32x4_t not_inf = vcltq_f32(vabsq_f32(vx), v_inf);
        uint32x4_t ok = vandq_u32(not_nan, not_inf);
        if (vminvq_u32(ok) == 0u) return ECON_ST_NONFINITE;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return ECON_ST_NONFINITE;
    }
    return 0u;
}

static uint32_t validate_strict_grid(const float *g, uint32_t n, int need_pos)
{
    uint32_t st = neon_check_finite_arr(g, n);
    if (st != 0u) return st;
    if (need_pos && g[0] <= 0.0f) st |= ECON_ST_RANGE;
    for (uint32_t i = 1u; i < n; i++) {
        if (!(g[i] > g[i - 1u])) {
            st |= ECON_ST_RANGE;
            break;
        }
    }
    return st;
}

static uint32_t validate_pos_arr(const float *a, size_t n)
{
    uint32_t st = neon_check_finite_arr(a, n);
    if (st != 0u) return st;
    size_t i = 0u;
    float32x4_t vz = vdupq_n_f32(0.0f);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(a + i);
        uint32x4_t gt = vcgtq_f32(vx, vz);
        if (vminvq_u32(gt) == 0u) return ECON_ST_RANGE;
    }
    for (; i < n; i++) {
        if (!(a[i] > 0.0f)) return ECON_ST_RANGE;
    }
    return 0u;
}

static uint32_t validate_markov_mat(const float *pi, uint32_t nz)
{
    uint32_t st = neon_check_finite_arr(pi, (size_t)nz * nz);
    if (st != 0u) return st;
    for (uint32_t r = 0u; r < nz; r++) {
        double sum = 0.0;
        for (uint32_t c = 0u; c < nz; c++) {
            float v = pi[r * nz + c];
            if (v < 0.0f) st |= ECON_ST_RANGE;
            sum += (double)v;
        }
        if (fabs(sum - 1.0) > 1e-3) st |= ECON_ST_RANGE;
    }
    return st;
}

static uint32_t validate_generator_mat(const float *lam, uint32_t nz)
{
    uint32_t st = neon_check_finite_arr(lam, (size_t)nz * nz);
    if (st != 0u) return st;
    for (uint32_t r = 0u; r < nz; r++) {
        double sum = 0.0;
        double diag = fabs((double)lam[r * nz + r]);
        for (uint32_t c = 0u; c < nz; c++) {
            float v = lam[r * nz + c];
            if (c != r && v < 0.0f) st |= ECON_ST_RANGE;
            if (c == r && v > 1e-6f) st |= ECON_ST_RANGE;
            sum += (double)v;
        }
        double scale = diag > 1.0 ? diag : 1.0;
        if (fabs(sum) > 1e-3 * scale) st |= ECON_ST_RANGE;
    }
    return st;
}

static inline double crra_util_d(double c, double gamma)
{
    double om = 1.0 - gamma;
    if (fabs(om) < 1e-6) return log(c);
    if (fabs(om) < 1e-3) return expm1(om * log(c)) / om;
    return (pow(c, om) - 1.0) / om;
}

static inline float crra_util_f(float c, float gamma)
{
    float om = 1.0f - gamma;
    if (fabsf(om) < 1e-6f) return logf(c);
    if (fabsf(om) < 1e-3f) return expm1f(om * logf(c)) / om;
    if (fabsf(gamma - 2.0f) < 1e-6f) return 1.0f - 1.0f / c;
    return (expf(om * logf(c)) - 1.0f) / om;
}

static inline float crra_mu_f(float c, float gamma)
{
    if (fabsf(gamma - 1.0f) < 1e-6f) return 1.0f / c;
    if (fabsf(gamma - 2.0f) < 1e-6f) return 1.0f / (c * c);
    return expf(-gamma * logf(c));
}

static inline float crra_inv_mu_f(float mu, float gamma, float inv_gamma)
{
    if (fabsf(gamma - 1.0f) < 1e-6f) return 1.0f / mu;
    if (fabsf(gamma - 2.0f) < 1e-6f) return 1.0f / sqrtf(mu);
    return expf(-inv_gamma * logf(mu));
}

// ---------------------------------------------------------------------------
// Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_econ_vfi_params_check(const bm_econ_vfi_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_ECON_VFI_FLAG_SHARED_MARKOV |
                      BM_ECON_VFI_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->batch < 1u || p->batch > BM_ECON_VFI_MAX_BATCH ||
        p->n_k < BM_ECON_VFI_MIN_K || p->n_k > BM_ECON_VFI_MAX_K ||
        p->n_z < 1u || p->n_z > BM_ECON_VFI_MAX_Z ||
        p->max_iters < 1u || p->max_iters > BM_ECON_VFI_MAX_ITERS ||
        p->howard_steps > BM_ECON_VFI_MAX_HOWARD ||
        p->threads > BM_ECON_MAX_THREADS || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_econ_egm_params_check(const bm_econ_egm_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_ECON_EGM_FLAG_SHARED_MARKOV |
                      BM_ECON_EGM_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->batch < 1u || p->batch > BM_ECON_EGM_MAX_BATCH ||
        p->n_a < BM_ECON_EGM_MIN_A || p->n_a > BM_ECON_EGM_MAX_A ||
        p->n_z < 1u || p->n_z > BM_ECON_EGM_MAX_Z ||
        p->max_iters < 1u || p->max_iters > BM_ECON_EGM_MAX_ITERS ||
        p->threads > BM_ECON_MAX_THREADS || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_econ_aiyagari_params_check(const bm_econ_aiyagari_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->mode != BM_ECON_AIYAGARI_EQUILIBRIUM &&
        p->mode != BM_ECON_AIYAGARI_DISTRIBUTION) {
        return BM_ERR_ARG;
    }
    if ((p->flags & ~(BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV |
                      BM_ECON_AIYAGARI_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->r_lo) || !isfinite(p->r_hi) || !isfinite(p->tol_ge) ||
        !isfinite(p->tol_egm) || !isfinite(p->tol_dist)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_ECON_AIYAGARI_MAX_BATCH ||
        p->n_a < BM_ECON_AIYAGARI_MIN_A || p->n_a > BM_ECON_AIYAGARI_MAX_A ||
        p->n_z < 1u || p->n_z > BM_ECON_AIYAGARI_MAX_Z ||
        p->max_ge_iters > BM_ECON_AIYAGARI_MAX_GE_ITERS ||
        p->max_egm_iters > BM_ECON_AIYAGARI_MAX_EGM_ITERS ||
        p->max_dist_iters > BM_ECON_AIYAGARI_MAX_DIST_ITERS ||
        p->threads > BM_ECON_MAX_THREADS ||
        p->tol_ge < 0.0f || p->tol_egm < 0.0f || p->tol_dist < 0.0f) {
        return BM_ERR_RANGE;
    }
    if ((p->r_lo != 0.0f || p->r_hi != 0.0f) && !(p->r_lo < p->r_hi)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_econ_dsge_qz_params_check(const bm_econ_dsge_qz_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->qz_cutoff)) return BM_ERR_NONFINITE;
    if (p->batch < 1u || p->batch > BM_ECON_DSGE_MAX_BATCH ||
        p->n_vars < BM_ECON_DSGE_MIN_VARS || p->n_vars > BM_ECON_DSGE_MAX_VARS ||
        p->n_predet < 1u || p->n_predet >= p->n_vars ||
        p->n_shocks < 1u || p->n_shocks > p->n_vars ||
        p->irf_horizon > BM_ECON_DSGE_MAX_IRF ||
        p->threads > BM_ECON_MAX_THREADS ||
        p->qz_cutoff < 0.0f || p->qz_cutoff > 2.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_econ_mfg_hjb_params_check(const bm_econ_mfg_hjb_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_ECON_MFG_FLAG_SHARED_MARKOV |
                      BM_ECON_MFG_FLAG_FIXED_ITERS)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt_hjb) || !isfinite(p->dt_kfe) ||
        !isfinite(p->tol_hjb) || !isfinite(p->tol_kfe)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch < 1u || p->batch > BM_ECON_MFG_MAX_BATCH ||
        p->n_a < BM_ECON_MFG_MIN_A || p->n_a > BM_ECON_MFG_MAX_A ||
        p->n_z < 1u || p->n_z > BM_ECON_MFG_MAX_Z ||
        p->max_hjb_iters < 1u || p->max_hjb_iters > BM_ECON_MFG_MAX_HJB_ITERS ||
        p->max_kfe_iters > BM_ECON_MFG_MAX_KFE_ITERS ||
        p->threads > BM_ECON_MAX_THREADS ||
        p->dt_hjb < 0.0f || p->dt_kfe < 0.0f || p->tol_hjb < 0.0f ||
        p->tol_kfe < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_econ_walras_params_check(const bm_econ_walras_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_ECON_WALRAS_FLAG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->batch < 1u || p->batch > BM_ECON_WALRAS_MAX_BATCH ||
        p->n_goods < BM_ECON_WALRAS_MIN_GOODS ||
        p->n_goods > BM_ECON_WALRAS_MAX_GOODS ||
        p->n_households < 1u ||
        p->n_households > BM_ECON_WALRAS_MAX_HOUSEHOLDS ||
        p->max_iters < 1u || p->max_iters > BM_ECON_WALRAS_MAX_ITERS ||
        p->threads > BM_ECON_MAX_THREADS || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Stochastic Dynamic Programming VFI + Howard Policy Improvement
// ---------------------------------------------------------------------------

// Exact Topkis supermodular divide-and-conquer Bellman maximizer.
static void vfi_dc_maximize(const float *w_row, const float *k_grid,
                            const float *beta_ev, float gamma, uint32_t i_lo,
                            uint32_t i_hi, uint32_t j_lo, uint32_t j_hi,
                            float *v_new_row, uint32_t *pol_row,
                            float *u_pol_row)
{
    if (i_lo > i_hi) return;
    uint32_t im = i_lo + ((i_hi - i_lo) >> 1);
    float wm = w_row[im];
    float c_min = 1e-12f * (wm > 1.0f ? wm : 1.0f);
    float best_v = -INFINITY;
    float best_u = 0.0f;
    uint32_t best_j = j_lo;
    int found = 0;

    for (uint32_t j = j_lo; j <= j_hi; j++) {
        float c = wm - k_grid[j];
        if (c <= c_min) break;
        float u = crra_util_f(c, gamma);
        float cand = u + beta_ev[j];
        if (!found || cand > best_v) {
            best_v = cand;
            best_u = u;
            best_j = j;
            found = 1;
        }
    }
    if (!found) {
        float u = crra_util_f(c_min, gamma);
        best_j = j_lo;
        best_u = u;
        best_v = u + beta_ev[best_j];
    }
    v_new_row[im] = best_v;
    pol_row[im] = best_j;
    u_pol_row[im] = best_u;

    if (im > i_lo) {
        vfi_dc_maximize(w_row, k_grid, beta_ev, gamma, i_lo, im - 1u, j_lo,
                        best_j, v_new_row, pol_row, u_pol_row);
    }
    if (im < i_hi) {
        vfi_dc_maximize(w_row, k_grid, beta_ev, gamma, im + 1u, i_hi, best_j,
                        j_hi, v_new_row, pol_row, u_pol_row);
    }
}

typedef struct vfi_job {
    const float *k_grid;
    const float *z_grid;
    const float *pi;
    const float *ep;
    const float *v_init;
    float *v_out;
    float *pol_k_out;
    uint32_t *pol_idx_out;
    float *pol_c_out;
    float *resid_out;
    const bm_econ_vfi_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t max_iters_used;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
    double aux_parts[BM_SME_MAX_THREADS];
} vfi_job;

static void vfi_worker(void *ctx, uint32_t tid)
{
    vfi_job *job = (vfi_job *)ctx;
    const bm_econ_vfi_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t nk = p->n_k, nz = p->n_z;
    size_t nzk = (size_t)nz * nk;
    int shared_mk = (p->flags & BM_ECON_VFI_FLAG_SHARED_MARKOV) != 0u;
    int fixed_it = (p->flags & BM_ECON_VFI_FLAG_FIXED_ITERS) != 0u;
    float tol = p->tol == 0.0f ? 1e-6f : p->tol;

    // Validate per-economy parameters and inputs first (NONFINITE > RANGE).
    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        const float *ep = job->ep + (size_t)b * 4u;
        for (uint32_t m = 0u; m < 4u; m++) {
            if (!isfinite(ep[m])) local_st |= ECON_ST_NONFINITE;
        }
        if ((local_st & ECON_ST_NONFINITE) == 0u) {
            if (!(ep[0] > 0.0f && ep[0] < 1.0f) || !(ep[1] > 0.0f) ||
                !(ep[2] > 0.0f && ep[2] < 1.0f) ||
                !(ep[3] >= 0.0f && ep[3] <= 1.0f)) {
                local_st |= ECON_ST_RANGE;
            }
        }
        if (!shared_mk) {
            local_st |= validate_pos_arr(job->z_grid + (size_t)b * nz, nz);
            local_st |= validate_markov_mat(job->pi + (size_t)b * nz * nz, nz);
        }
        if (job->v_init != NULL) {
            local_st |= neon_check_finite_arr(job->v_init + (size_t)b * nzk,
                                              nzk);
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    float *v_cur = (float *)malloc(nzk * sizeof(float));
    float *v_nxt = (float *)malloc(nzk * sizeof(float));
    float *u_pol = (float *)malloc(nzk * sizeof(float));
    float *w_mat = (float *)malloc(nzk * sizeof(float));
    float *beta_ev = (float *)malloc((size_t)nk * sizeof(float));
    float *k_pow = (float *)malloc((size_t)nk * sizeof(float));
    uint32_t *pol = (uint32_t *)malloc(nzk * sizeof(uint32_t));
    if (v_cur == NULL || v_nxt == NULL || u_pol == NULL || w_mat == NULL ||
        beta_ev == NULL || k_pow == NULL || pol == NULL) {
        free(v_cur);
        free(v_nxt);
        free(u_pol);
        free(w_mat);
        free(beta_ev);
        free(k_pow);
        free(pol);
        st_or_atomic(&job->status, ECON_ST_MEMORY);
        return;
    }

    uint32_t max_it = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, aux_max = 0.0;

    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        const float *ep = job->ep + (size_t)b * 4u;
        float beta = ep[0], gamma = ep[1], alpha = ep[2], delta = ep[3];
        const float *zg = shared_mk ? job->z_grid : job->z_grid + (size_t)b * nz;
        const float *pi = shared_mk ? job->pi : job->pi + (size_t)b * nz * nz;

        // Precompute k^alpha and resources W(z, i) = z * k^alpha + (1 - delta) * k.
        for (uint32_t i = 0u; i < nk; i++) {
            float kp = powf(job->k_grid[i], alpha);
            if (!isfinite(kp)) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
            k_pow[i] = kp;
        }
        float omd = 1.0f - delta;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float zv = zg[iz];
            float *wr = w_mat + (size_t)iz * nk;
            uint32_t i = 0u;
            float32x4_t vzv = vdupq_n_f32(zv);
            float32x4_t vomd = vdupq_n_f32(omd);
            for (; i + 4u <= nk; i += 4u) {
                float32x4_t vw = vmlaq_f32(
                    vmulq_f32(vomd, vld1q_f32(job->k_grid + i)), vzv,
                    vld1q_f32(k_pow + i));
                vst1q_f32(wr + i, vw);
            }
            for (; i < nk; i++) {
                wr[i] = zv * k_pow[i] + omd * job->k_grid[i];
            }
            if (neon_check_finite_arr(wr, nk) != 0u) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
        }

        if (job->v_init != NULL) {
            memcpy(v_cur, job->v_init + (size_t)b * nzk, nzk * sizeof(float));
        } else {
            memset(v_cur, 0, nzk * sizeof(float));
        }

        float last_res = 0.0f;
        uint32_t it_used = 0u;
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            it_used = it + 1u;
            float max_diff = 0.0f;
            for (uint32_t iz = 0u; iz < nz; iz++) {
                const float *pi_r = pi + (size_t)iz * nz;
                // beta * EV[j] = beta * sum_{zp} Pi[iz, zp] * v_cur[zp][j]
                memset(beta_ev, 0, (size_t)nk * sizeof(float));
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    float w = beta * pi_r[zp];
                    if (w == 0.0f) continue;
                    const float *vr = v_cur + (size_t)zp * nk;
                    float32x4_t vw = vdupq_n_f32(w);
                    uint32_t j = 0u;
                    for (; j + 4u <= nk; j += 4u) {
                        float32x4_t acc = vld1q_f32(beta_ev + j);
                        acc = vmlaq_f32(acc, vw, vld1q_f32(vr + j));
                        vst1q_f32(beta_ev + j, acc);
                    }
                    for (; j < nk; j++) beta_ev[j] += w * vr[j];
                }
                vfi_dc_maximize(w_mat + (size_t)iz * nk, job->k_grid, beta_ev,
                                gamma, 0u, nk - 1u, 0u, nk - 1u,
                                v_nxt + (size_t)iz * nk,
                                pol + (size_t)iz * nk,
                                u_pol + (size_t)iz * nk);
                const float *vo = v_cur + (size_t)iz * nk;
                const float *vn = v_nxt + (size_t)iz * nk;
                for (uint32_t i = 0u; i < nk; i++) {
                    if (!isfinite(vn[i])) {
                        st_or_atomic(&job->status, ECON_ST_RANGE);
                        goto next_b;
                    }
                    double dd = fabs((double)vn[i] - (double)vo[i]);
                    float d = (float)dd;
                    if (!isfinite(d)) {
                        st_or_atomic(&job->status, ECON_ST_RANGE);
                        goto next_b;
                    }
                    if (d > max_diff) max_diff = d;
                }
            }
            memcpy(v_cur, v_nxt, nzk * sizeof(float));
            last_res = max_diff;
            if (!fixed_it && max_diff <= tol) break;

            // Howard policy improvement steps (skip on very last iteration so
            // v_out and resid_out always reflect an exact Bellman step).
            if (p->howard_steps > 0u && it + 1u < p->max_iters) {
                for (uint32_t hs = 0u; hs < p->howard_steps; hs++) {
                    for (uint32_t iz = 0u; iz < nz; iz++) {
                        const float *pi_r = pi + (size_t)iz * nz;
                        memset(beta_ev, 0, (size_t)nk * sizeof(float));
                        for (uint32_t zp = 0u; zp < nz; zp++) {
                            float w = beta * pi_r[zp];
                            if (w == 0.0f) continue;
                            const float *vr = v_cur + (size_t)zp * nk;
                            float32x4_t vw = vdupq_n_f32(w);
                            uint32_t j = 0u;
                            for (; j + 4u <= nk; j += 4u) {
                                float32x4_t acc = vld1q_f32(beta_ev + j);
                                acc = vmlaq_f32(acc, vw, vld1q_f32(vr + j));
                                vst1q_f32(beta_ev + j, acc);
                            }
                            for (; j < nk; j++) beta_ev[j] += w * vr[j];
                        }
                        const uint32_t *pr = pol + (size_t)iz * nk;
                        const float *ur = u_pol + (size_t)iz * nk;
                        float *vn = v_nxt + (size_t)iz * nk;
                        for (uint32_t i = 0u; i < nk; i++) {
                            float hv = ur[i] + beta_ev[pr[i]];
                            if (!isfinite(hv)) {
                                st_or_atomic(&job->status, ECON_ST_RANGE);
                                goto next_b;
                            }
                            vn[i] = hv;
                        }
                    }
                    memcpy(v_cur, v_nxt, nzk * sizeof(float));
                }
            }
        }
        if (it_used > max_it) max_it = it_used;

        float *vo_dst = job->v_out + (size_t)b * nzk;
        float *pk_dst = job->pol_k_out + (size_t)b * nzk;
        uint32_t *pi_dst =
            job->pol_idx_out != NULL ? job->pol_idx_out + (size_t)b * nzk : NULL;
        float *pc_dst =
            job->pol_c_out != NULL ? job->pol_c_out + (size_t)b * nzk : NULL;

        memcpy(vo_dst, v_cur, nzk * sizeof(float));
        for (size_t idx = 0u; idx < nzk; idx++) {
            uint32_t j = pol[idx];
            float kp = job->k_grid[j];
            pk_dst[idx] = kp;
            if (pi_dst != NULL) pi_dst[idx] = j;
            if (pc_dst != NULL) {
                float wv = w_mat[idx];
                float c_min = 1e-12f * (wv > 1.0f ? wv : 1.0f);
                float c = wv - kp;
                pc_dst[idx] = c > c_min ? c : c_min;
            }
            if (job->want_stats) {
                double vv = (double)v_cur[idx];
                tot += vv;
                double av = fabs(vv);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, vv);
            }
        }
        if (job->resid_out != NULL) job->resid_out[b] = last_res;
        if (job->want_stats && (double)last_res > aux_max) {
            aux_max = (double)last_res;
        }
    next_b:;
    }

    uint32_t prev =
        atomic_load_explicit(&job->max_iters_used, memory_order_relaxed);
    while (max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &job->max_iters_used, &prev, max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
    job->aux_parts[tid] = aux_max;

    free(v_cur);
    free(v_nxt);
    free(u_pol);
    free(w_mat);
    free(beta_ev);
    free(k_pow);
    free(pol);
}

ECON_HIDDEN bm_status bm_econ_cpu_vfi_range(
    const float *k_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *policy_k_out, uint32_t *policy_idx_out, float *policy_c_out,
    float *resid_out, const bm_econ_vfi_params *params, uint32_t b0,
    uint32_t b1, uint32_t *iters_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t st = validate_strict_grid(k_grid_in, params->n_k, 1);
    if ((params->flags & BM_ECON_VFI_FLAG_SHARED_MARKOV) != 0u) {
        st |= validate_pos_arr(z_grid_in, params->n_z);
        st |= validate_markov_mat(pi_in, params->n_z);
    }
    if ((st & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    vfi_job job;
    memset(&job, 0, sizeof job);
    job.k_grid = k_grid_in;
    job.z_grid = z_grid_in;
    job.pi = pi_in;
    job.ep = econ_params_in;
    job.v_init = v_init_in;
    job.v_out = v_out;
    job.pol_k_out = policy_k_out;
    job.pol_idx_out = policy_idx_out;
    job.pol_c_out = policy_c_out;
    job.resid_out = resid_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, st);
    atomic_init(&job.max_iters_used, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) vfi_worker(&job, 0u);
    else bm_sme_pool_run(vfi_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (iters_out != NULL) {
        *iters_out = atomic_load_explicit(&job.max_iters_used,
                                          memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, am = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
            if (job.aux_parts[t] > am) am = job.aux_parts[t];
        }
        *tot_out = tot;
        *aux_out = am;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_vfi_f32(
    const float *k_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *policy_k_out, uint32_t *policy_idx_out, float *policy_c_out,
    float *resid_out, const bm_econ_vfi_params *params, bm_econ_info *info)
{
    bm_status st = bm_econ_vfi_params_check(params);
    if (st != BM_OK) return st;
    if (k_grid_in == NULL || z_grid_in == NULL || pi_in == NULL ||
        econ_params_in == NULL || v_out == NULL || policy_k_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, nk = params->n_k, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_VFI_FLAG_SHARED_MARKOV) != 0u;
    size_t bzk = (size_t)B * nz * nk;
    const econ_ptr_range outs[] = {
        {v_out, bzk * sizeof(float)},
        {policy_k_out, bzk * sizeof(float)},
        {policy_idx_out, policy_idx_out != NULL ? bzk * sizeof(uint32_t) : 0u},
        {policy_c_out, policy_c_out != NULL ? bzk * sizeof(float) : 0u},
        {resid_out, resid_out != NULL ? (size_t)B * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {k_grid_in, (size_t)nk * sizeof(float)},
        {z_grid_in, (shared_mk ? (size_t)nz : (size_t)B * nz) * sizeof(float)},
        {pi_in, (shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz) *
                    sizeof(float)},
        {econ_params_in, (size_t)B * 4u * sizeof(float)},
        {v_init_in, v_init_in != NULL ? bzk * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    uint32_t iters = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_vfi_range(
        k_grid_in, z_grid_in, pi_in, econ_params_in, v_init_in, v_out,
        policy_k_out, policy_idx_out, policy_c_out, resid_out, params, 0u, B,
        info != NULL ? &iters : NULL, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = sc * sqrt(ss / (double)bzk);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Carroll Endogenous Grid Method (EGM) Income-Fluctuation Solver
// ---------------------------------------------------------------------------

// Core single-economy Carroll EGM solver (shared by Pillar 2 and Pillar 3).
// Returns 0 on success or ECON_ST_* error bits.
static uint32_t egm_solve_single(
    const float *a_grid, const float *z_grid, const float *pi, float beta,
    float gamma, float r, float w, uint32_t na, uint32_t nz, uint32_t max_iters,
    float tol, int fixed_it, int warm_start, float *c_cur, float *c_nxt,
    float *mu_buf, float *a_end, float *c_end, float *a_prime_out,
    float *euler_err_out, uint32_t *iters_out)
{
    float R = 1.0f + r;
    float a_min = a_grid[0];
    float a_max = a_grid[na - 1u];
    float inv_gamma = 1.0f / gamma;
    float bR = beta * R;
    size_t nza = (size_t)nz * na;

    if (!isfinite(R) || !(R > 0.0f) || !isfinite(bR) || !(bR > 0.0f) ||
        !isfinite(inv_gamma) || !(inv_gamma > 0.0f)) {
        return ECON_ST_RANGE;
    }

    // Validate borrowing-limit & upper-grid budget feasibility for every shock state.
    for (uint32_t iz = 0u; iz < nz; iz++) {
        float y = w * z_grid[iz];
        float m0 = r * a_min + y;
        float m_hi = R * a_max + y - a_min;
        if (!isfinite(y) || !isfinite(m0) || !(m0 > 0.0f) || !isfinite(m_hi)) {
            return ECON_ST_RANGE;
        }
    }

    if (!warm_start) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float y = w * z_grid[iz];
            float *cr = c_cur + (size_t)iz * na;
            for (uint32_t i = 0u; i < na; i++) {
                float avail = R * a_grid[i] + y - a_min;
                float c0 = 0.05f * R * (a_grid[i] - a_min) +
                           0.5f * (r * a_min + y);
                if (c0 > avail) c0 = avail;
                if (c0 < 1e-6f) c0 = 1e-6f;
                cr[i] = c0;
            }
        }
    }

    uint32_t it_used = 0u;
    for (uint32_t it = 0u; it < max_iters; it++) {
        it_used = it + 1u;
        // 1. Marginal utility u'(c) = c^(-gamma)
        for (size_t idx = 0u; idx < nza; idx++) {
            float c = c_cur[idx];
            if (!isfinite(c) || !(c > 0.0f)) return ECON_ST_RANGE;
            float mu = crra_mu_f(c, gamma);
            if (!isfinite(mu) || !(mu > 0.0f)) return ECON_ST_RANGE;
            mu_buf[idx] = mu;
        }

        float max_rel = 0.0f;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            const float *pi_r = pi + (size_t)iz * nz;
            float y = w * z_grid[iz];

            // 2. EMU(j) = beta * R * sum_{zp} Pi[iz, zp] * mu[zp][j]
            memset(c_end, 0, (size_t)na * sizeof(float));
            for (uint32_t zp = 0u; zp < nz; zp++) {
                float wt = bR * pi_r[zp];
                if (wt == 0.0f) continue;
                const float *mr = mu_buf + (size_t)zp * na;
                float32x4_t vwt = vdupq_n_f32(wt);
                uint32_t j = 0u;
                for (; j + 4u <= na; j += 4u) {
                    float32x4_t acc = vld1q_f32(c_end + j);
                    acc = vmlaq_f32(acc, vwt, vld1q_f32(mr + j));
                    vst1q_f32(c_end + j, acc);
                }
                for (; j < na; j++) c_end[j] += wt * mr[j];
            }

            // 3. Invert marginal utility & build endogenous asset grid a_end[j]
            for (uint32_t j = 0u; j < na; j++) {
                float emu = c_end[j];
                if (!isfinite(emu) || !(emu > 0.0f)) return ECON_ST_RANGE;
                float ce = crra_inv_mu_f(emu, gamma, inv_gamma);
                if (!isfinite(ce) || !(ce > 0.0f)) return ECON_ST_RANGE;
                c_end[j] = ce;
                float ae = (ce + a_grid[j] - y) / R;
                if (!isfinite(ae)) return ECON_ST_RANGE;
                a_end[j] = ae;
            }
            // Enforce monotonicity if a pathological c_init caused a kink.
            for (uint32_t j = 1u; j < na; j++) {
                if (a_end[j] <= a_end[j - 1u]) {
                    a_end[j] = a_end[j - 1u] +
                               1e-7f * (fabsf(a_end[j - 1u]) + 1.0f);
                }
            }

            // 4. Two-pointer O(Na) linear interpolation onto exogenous a_grid
            // with exact borrowing constraint (a <= a_end[0]) and upper grid
            // bound (a >= a_end[Na - 1]).
            const float *co = c_cur + (size_t)iz * na;
            float *cn = c_nxt + (size_t)iz * na;
            uint32_t j = 0u;
            for (uint32_t i = 0u; i < na; i++) {
                float ai = a_grid[i];
                float ci;
                if (ai <= a_end[0]) {
                    // Binding borrowing constraint: a' = a_min
                    ci = R * ai + y - a_min;
                } else if (ai >= a_end[na - 1u]) {
                    // Binding upper asset bound: a' = a_max
                    ci = R * ai + y - a_max;
                } else {
                    while (j + 2u < na && a_end[j + 1u] < ai) j++;
                    float denom = a_end[j + 1u] - a_end[j];
                    float t = denom > 0.0f ? (ai - a_end[j]) / denom : 0.0f;
                    if (t < 0.0f) t = 0.0f;
                    if (t > 1.0f) t = 1.0f;
                    ci = (1.0f - t) * c_end[j] + t * c_end[j + 1u];
                }
                float c_hi = R * ai + y - a_min;
                float c_lo = R * ai + y - a_max;
                if (c_lo < 1e-12f) c_lo = 1e-12f;
                if (ci > c_hi) ci = c_hi;
                if (ci < c_lo) ci = c_lo;
                if (!isfinite(ci) || !(ci > 0.0f)) return ECON_ST_RANGE;
                cn[i] = ci;
                float rel = fabsf(ci - co[i]) / (1.0f + fabsf(co[i]));
                if (rel > max_rel) max_rel = rel;
            }
        }
        memcpy(c_cur, c_nxt, nza * sizeof(float));
        if (!fixed_it && max_rel <= tol) break;
    }
    if (iters_out != NULL) *iters_out = it_used;

    // 5. Savings policy a'(a, z) = clamp(R*a + y - c, a_min, a_max)
    for (uint32_t iz = 0u; iz < nz; iz++) {
        float y = w * z_grid[iz];
        const float *cr = c_cur + (size_t)iz * na;
        float *apr = a_prime_out + (size_t)iz * na;
        for (uint32_t i = 0u; i < na; i++) {
            float ap = R * a_grid[i] + y - cr[i];
            if (!isfinite(ap)) return ECON_ST_RANGE;
            if (ap < a_min) ap = a_min;
            if (ap > a_max) ap = a_max;
            apr[i] = ap;
        }
    }

    // 6. Optional exact unconstrained Euler residual
    if (euler_err_out != NULL) {
        double margin_d = 1e-4 * ((double)a_max - (double)a_min);
        float max_eul = 0.0f;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            const float *pi_r = pi + (size_t)iz * nz;
            const float *cr = c_cur + (size_t)iz * na;
            const float *apr = a_prime_out + (size_t)iz * na;
            uint32_t j = 0u;
            for (uint32_t i = 0u; i < na; i++) {
                float ap = apr[i];
                if ((double)ap <= (double)a_min + margin_d ||
                    (double)ap >= (double)a_max - margin_d) {
                    continue;
                }
                while (j + 2u < na && a_grid[j + 1u] < ap) j++;
                while (j > 0u && a_grid[j] > ap) j--;
                float t = (ap - a_grid[j]) / (a_grid[j + 1u] - a_grid[j]);
                if (t < 0.0f) t = 0.0f;
                if (t > 1.0f) t = 1.0f;
                double emu = 0.0;
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    const float *cnxt_r = c_cur + (size_t)zp * na;
                    double c_next = (1.0 - (double)t) * (double)cnxt_r[j] +
                                    (double)t * (double)cnxt_r[j + 1u];
                    emu += (double)pi_r[zp] * pow(c_next, -(double)gamma);
                }
                double c_eul = pow((double)bR * emu, -(double)inv_gamma);
                float err = (float)fabs(1.0 - c_eul / (double)cr[i]);
                if (isfinite(err) && err > max_eul) max_eul = err;
            }
        }
        if (!isfinite(max_eul)) return ECON_ST_RANGE;
        *euler_err_out = max_eul;
    }
    return 0u;
}

typedef struct egm_job {
    const float *a_grid;
    const float *z_grid;
    const float *pi;
    const float *ep;
    const float *c_init;
    float *c_out;
    float *ap_out;
    float *eul_out;
    const bm_econ_egm_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t max_iters_used;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
    double aux_parts[BM_SME_MAX_THREADS];
} egm_job;

static void egm_worker(void *ctx, uint32_t tid)
{
    egm_job *job = (egm_job *)ctx;
    const bm_econ_egm_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t na = p->n_a, nz = p->n_z;
    size_t nza = (size_t)nz * na;
    int shared_mk = (p->flags & BM_ECON_EGM_FLAG_SHARED_MARKOV) != 0u;
    int fixed_it = (p->flags & BM_ECON_EGM_FLAG_FIXED_ITERS) != 0u;
    float tol = p->tol == 0.0f ? 1e-6f : p->tol;

    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        const float *ep = job->ep + (size_t)b * 4u;
        for (uint32_t m = 0u; m < 4u; m++) {
            if (!isfinite(ep[m])) local_st |= ECON_ST_NONFINITE;
        }
        if ((local_st & ECON_ST_NONFINITE) == 0u) {
            if (!(ep[0] > 0.0f && ep[0] < 1.0f) || !(ep[1] > 0.0f) ||
                !(1.0f + ep[2] > 0.0f) || !(ep[3] > 0.0f)) {
                local_st |= ECON_ST_RANGE;
            }
        }
        if (!shared_mk) {
            local_st |= validate_pos_arr(job->z_grid + (size_t)b * nz, nz);
            local_st |= validate_markov_mat(job->pi + (size_t)b * nz * nz, nz);
        }
        if (job->c_init != NULL) {
            local_st |= validate_pos_arr(job->c_init + (size_t)b * nza, nza);
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    float *c_cur = (float *)malloc(nza * sizeof(float));
    float *c_nxt = (float *)malloc(nza * sizeof(float));
    float *mu_buf = (float *)malloc(nza * sizeof(float));
    float *a_end = (float *)malloc((size_t)na * sizeof(float));
    float *c_end = (float *)malloc((size_t)na * sizeof(float));
    if (c_cur == NULL || c_nxt == NULL || mu_buf == NULL || a_end == NULL ||
        c_end == NULL) {
        free(c_cur);
        free(c_nxt);
        free(mu_buf);
        free(a_end);
        free(c_end);
        st_or_atomic(&job->status, ECON_ST_MEMORY);
        return;
    }

    uint32_t max_it = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, aux_max = 0.0;

    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        const float *ep = job->ep + (size_t)b * 4u;
        const float *zg = shared_mk ? job->z_grid : job->z_grid + (size_t)b * nz;
        const float *pi = shared_mk ? job->pi : job->pi + (size_t)b * nz * nz;
        int warm = 0;
        if (job->c_init != NULL) {
            memcpy(c_cur, job->c_init + (size_t)b * nza, nza * sizeof(float));
            warm = 1;
        }
        float eul = 0.0f;
        uint32_t it_used = 0u;
        uint32_t est = egm_solve_single(
            job->a_grid, zg, pi, ep[0], ep[1], ep[2], ep[3], na, nz,
            p->max_iters, tol, fixed_it, warm, c_cur, c_nxt, mu_buf, a_end,
            c_end, job->ap_out + (size_t)b * nza,
            (job->eul_out != NULL || job->want_stats) ? &eul : NULL, &it_used);
        if (est != 0u) {
            st_or_atomic(&job->status, est);
            break;
        }
        if (it_used > max_it) max_it = it_used;
        memcpy(job->c_out + (size_t)b * nza, c_cur, nza * sizeof(float));
        if (job->eul_out != NULL) job->eul_out[b] = eul;
        if (job->want_stats) {
            for (size_t idx = 0u; idx < nza; idx++) {
                double vv = (double)c_cur[idx];
                tot += vv;
                double av = fabs(vv);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, vv);
            }
            if ((double)eul > aux_max) aux_max = (double)eul;
        }
    }

    uint32_t prev =
        atomic_load_explicit(&job->max_iters_used, memory_order_relaxed);
    while (max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &job->max_iters_used, &prev, max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
    job->aux_parts[tid] = aux_max;

    free(c_cur);
    free(c_nxt);
    free(mu_buf);
    free(a_end);
    free(c_end);
}

ECON_HIDDEN bm_status bm_econ_cpu_egm_range(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *c_init_in, float *c_out,
    float *a_prime_out, float *euler_err_out, const bm_econ_egm_params *params,
    uint32_t b0, uint32_t b1, uint32_t *iters_out, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t st = validate_strict_grid(a_grid_in, params->n_a, 0);
    if ((params->flags & BM_ECON_EGM_FLAG_SHARED_MARKOV) != 0u) {
        st |= validate_pos_arr(z_grid_in, params->n_z);
        st |= validate_markov_mat(pi_in, params->n_z);
    }
    if ((st & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    egm_job job;
    memset(&job, 0, sizeof job);
    job.a_grid = a_grid_in;
    job.z_grid = z_grid_in;
    job.pi = pi_in;
    job.ep = econ_params_in;
    job.c_init = c_init_in;
    job.c_out = c_out;
    job.ap_out = a_prime_out;
    job.eul_out = euler_err_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, st);
    atomic_init(&job.max_iters_used, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) egm_worker(&job, 0u);
    else bm_sme_pool_run(egm_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (iters_out != NULL) {
        *iters_out = atomic_load_explicit(&job.max_iters_used,
                                          memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, am = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
            if (job.aux_parts[t] > am) am = job.aux_parts[t];
        }
        *tot_out = tot;
        *aux_out = am;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_egm_f32(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *c_init_in, float *c_out,
    float *a_prime_out, float *euler_err_out, const bm_econ_egm_params *params,
    bm_econ_info *info)
{
    bm_status st = bm_econ_egm_params_check(params);
    if (st != BM_OK) return st;
    if (a_grid_in == NULL || z_grid_in == NULL || pi_in == NULL ||
        econ_params_in == NULL || c_out == NULL || a_prime_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_EGM_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    const econ_ptr_range outs[] = {
        {c_out, bza * sizeof(float)},
        {a_prime_out, bza * sizeof(float)},
        {euler_err_out, euler_err_out != NULL ? (size_t)B * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {a_grid_in, (size_t)na * sizeof(float)},
        {z_grid_in, (shared_mk ? (size_t)nz : (size_t)B * nz) * sizeof(float)},
        {pi_in, (shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz) *
                    sizeof(float)},
        {econ_params_in, (size_t)B * 4u * sizeof(float)},
        {c_init_in, c_init_in != NULL ? bza * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

    uint32_t iters = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_egm_range(
        a_grid_in, z_grid_in, pi_in, econ_params_in, c_init_in, c_out,
        a_prime_out, euler_err_out, params, 0u, B,
        info != NULL ? &iters : NULL, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = sc * sqrt(ss / (double)bza);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Stationary Wealth Distribution (Young Lottery) & Aiyagari GE
// ---------------------------------------------------------------------------

// Compute stationary distribution of Markov transition matrix Pi[nz x nz].
static void markov_stationary(const float *pi, uint32_t nz, double *stat_out)
{
    double tmp[BM_ECON_AIYAGARI_MAX_Z];
    double inv = 1.0 / (double)nz;
    for (uint32_t z = 0u; z < nz; z++) stat_out[z] = inv;
    for (uint32_t it = 0u; it < 400u; it++) {
        for (uint32_t zp = 0u; zp < nz; zp++) {
            double s = 0.0;
            for (uint32_t z = 0u; z < nz; z++) {
                s += stat_out[z] * (double)pi[z * nz + zp];
            }
            tmp[zp] = s;
        }
        double diff = 0.0, sum = 0.0;
        for (uint32_t z = 0u; z < nz; z++) {
            if (tmp[z] < 0.0) tmp[z] = 0.0;
            sum += tmp[z];
        }
        double inv_s = sum > 0.0 ? 1.0 / sum : inv;
        for (uint32_t z = 0u; z < nz; z++) {
            double nv = tmp[z] * inv_s;
            diff += fabs(nv - stat_out[z]);
            stat_out[z] = nv;
        }
        if (diff < 1e-11) break;
    }
}

// Young's non-stochastic 2-point lottery histogram forward operator T*.
static void young_stationary_dist(
    const float *a_grid, const float *pi, const float *a_prime, uint32_t na,
    uint32_t nz, uint32_t max_iters, float tol, int fixed_it, int warm_start,
    float *g_cur, float *h_buf, uint32_t *j_lo_buf, float *w_hi_buf,
    float *k_supply_out, float *gini_out, float *l1_res_out,
    uint32_t *iters_out)
{
    size_t nza = (size_t)nz * na;
    float a_min = a_grid[0], a_max = a_grid[na - 1u];

    // Precompute lottery bracket (j_lo, w_hi) for each (iz, i).
    for (uint32_t iz = 0u; iz < nz; iz++) {
        const float *apr = a_prime + (size_t)iz * na;
        uint32_t *jr = j_lo_buf + (size_t)iz * na;
        float *wr = w_hi_buf + (size_t)iz * na;
        uint32_t j = 0u;
        for (uint32_t i = 0u; i < na; i++) {
            float ap = apr[i];
            if (ap <= a_min) {
                jr[i] = 0u;
                wr[i] = 0.0f;
            } else if (ap >= a_max) {
                jr[i] = na - 2u;
                wr[i] = 1.0f;
            } else {
                while (j + 2u < na && a_grid[j + 1u] < ap) j++;
                while (j > 0u && a_grid[j] > ap) j--;
                float den = a_grid[j + 1u] - a_grid[j];
                float wh = den > 0.0f ? (ap - a_grid[j]) / den : 0.0f;
                if (wh < 0.0f) wh = 0.0f;
                if (wh > 1.0f) wh = 1.0f;
                jr[i] = j;
                wr[i] = wh;
            }
        }
    }

    if (!warm_start) {
        double stat_z[BM_ECON_AIYAGARI_MAX_Z];
        markov_stationary(pi, nz, stat_z);
        float inv_a = 1.0f / (float)na;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            float v = (float)(stat_z[iz] * (double)inv_a);
            float *gr = g_cur + (size_t)iz * na;
            for (uint32_t i = 0u; i < na; i++) gr[i] = v;
        }
    }

    float last_l1 = 0.0f;
    uint32_t it_used = 0u;
    for (uint32_t it = 0u; it < max_iters; it++) {
        it_used = it + 1u;
        // Step 1: Asset push h[iz][j] = sum_i g[iz][i] * w(i -> j)
        memset(h_buf, 0, nza * sizeof(float));
        for (uint32_t iz = 0u; iz < nz; iz++) {
            const float *gr = g_cur + (size_t)iz * na;
            const uint32_t *jr = j_lo_buf + (size_t)iz * na;
            const float *wr = w_hi_buf + (size_t)iz * na;
            float *hr = h_buf + (size_t)iz * na;
            for (uint32_t i = 0u; i < na; i++) {
                float mass = gr[i];
                if (mass == 0.0f) continue;
                uint32_t j = jr[i];
                float wh = wr[i];
                hr[j] += mass * (1.0f - wh);
                hr[j + 1u] += mass * wh;
            }
        }
        // Step 2: Markov transition g_new[zp][j] = sum_iz h[iz][j] * Pi[iz, zp]
        double l1 = 0.0;
        double sum = 0.0;
        for (uint32_t zp = 0u; zp < nz; zp++) {
            float *gr = g_cur + (size_t)zp * na;
            for (uint32_t j = 0u; j < na; j++) {
                float acc = 0.0f;
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    acc += h_buf[(size_t)iz * na + j] * pi[iz * nz + zp];
                }
                if (acc < 0.0f) acc = 0.0f;
                l1 += fabs((double)acc - (double)gr[j]);
                gr[j] = acc;
                sum += (double)acc;
            }
        }
        if (sum > 0.0) {
            float inv_s = (float)(1.0 / sum);
            for (size_t idx = 0u; idx < nza; idx++) g_cur[idx] *= inv_s;
        }
        last_l1 = (float)l1;
        if (!fixed_it && last_l1 <= tol) break;
    }
    if (iters_out != NULL) *iters_out = it_used;
    if (l1_res_out != NULL) *l1_res_out = last_l1;

    // Aggregate capital supply K^s = sum_{i, z} a_i * g(i, z) and Gini.
    double k_sup = 0.0;
    double shift = a_min < 0.0f ? -(double)a_min : 0.0;
    double cum_s = 0.0, num_g = 0.0;
    for (uint32_t i = 0u; i < na; i++) {
        double p_i = 0.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            p_i += (double)g_cur[(size_t)iz * na + i];
        }
        double ai = (double)a_grid[i];
        k_sup += p_i * ai;
        double xi = ai + shift;
        double next_s = cum_s + p_i * xi;
        num_g += p_i * (cum_s + next_s);
        cum_s = next_s;
    }
    double gini = cum_s > 1e-18 ? 1.0 - num_g / cum_s : 0.0;
    if (gini < 0.0) gini = 0.0;
    if (gini > 1.0) gini = 1.0;
    *k_supply_out = (float)k_sup;
    *gini_out = (float)gini;
}

typedef struct aiy_job {
    const float *a_grid;
    const float *z_grid;
    const float *pi;
    const float *ep;
    const float *ap_in;
    float *g_out;
    float *c_out;
    float *ap_out;
    float *eq_out;
    float *resid_out;
    const bm_econ_aiyagari_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t max_iters_used;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
    double aux_parts[BM_SME_MAX_THREADS];
} aiy_job;

static void aiyagari_worker(void *ctx, uint32_t tid)
{
    aiy_job *job = (aiy_job *)ctx;
    const bm_econ_aiyagari_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t na = p->n_a, nz = p->n_z;
    size_t nza = (size_t)nz * na;
    int eq_mode = (p->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    int shared_mk = (p->flags & BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV) != 0u;
    int fixed_it = (p->flags & BM_ECON_AIYAGARI_FLAG_FIXED_ITERS) != 0u;
    uint32_t max_ge = p->max_ge_iters == 0u ? 32u : p->max_ge_iters;
    uint32_t max_egm = p->max_egm_iters == 0u ? 400u : p->max_egm_iters;
    uint32_t max_dist = p->max_dist_iters == 0u ? 2000u : p->max_dist_iters;
    float tol_ge = p->tol_ge == 0.0f ? 1e-5f : p->tol_ge;
    float tol_egm = p->tol_egm == 0.0f ? 1e-6f : p->tol_egm;
    float tol_dist = p->tol_dist == 0.0f ? 1e-6f : p->tol_dist;
    float a_min = job->a_grid[0], a_max = job->a_grid[na - 1u];

    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        if (eq_mode) {
            const float *ep = job->ep + (size_t)b * 5u;
            for (uint32_t m = 0u; m < 5u; m++) {
                if (!isfinite(ep[m])) local_st |= ECON_ST_NONFINITE;
            }
            if ((local_st & ECON_ST_NONFINITE) == 0u) {
                if (!(ep[0] > 0.0f && ep[0] < 1.0f) || !(ep[1] > 0.0f) ||
                    !(ep[2] > 0.0f && ep[2] < 1.0f) ||
                    !(ep[3] > 0.0f && ep[3] <= 1.0f) || !(ep[4] > 0.0f)) {
                    local_st |= ECON_ST_RANGE;
                }
            }
        } else {
            const float *apr = job->ap_in + (size_t)b * nza;
            uint32_t fst = neon_check_finite_arr(apr, nza);
            local_st |= fst;
            if (fst == 0u) {
                for (size_t i = 0u; i < nza; i++) {
                    if (apr[i] < a_min - 1e-5f || apr[i] > a_max + 1e-5f) {
                        local_st |= ECON_ST_RANGE;
                        break;
                    }
                }
            }
        }
        if (!shared_mk) {
            if (eq_mode) {
                local_st |= validate_pos_arr(job->z_grid + (size_t)b * nz, nz);
            }
            local_st |= validate_markov_mat(job->pi + (size_t)b * nz * nz, nz);
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    float *g_cur = (float *)malloc(nza * sizeof(float));
    float *h_buf = (float *)malloc(nza * sizeof(float));
    uint32_t *j_lo = (uint32_t *)malloc(nza * sizeof(uint32_t));
    float *w_hi = (float *)malloc(nza * sizeof(float));
    float *c_cur = eq_mode ? (float *)malloc(nza * sizeof(float)) : NULL;
    float *c_nxt = eq_mode ? (float *)malloc(nza * sizeof(float)) : NULL;
    float *mu_buf = eq_mode ? (float *)malloc(nza * sizeof(float)) : NULL;
    float *ap_cur = eq_mode ? (float *)malloc(nza * sizeof(float)) : NULL;
    float *a_end = eq_mode ? (float *)malloc((size_t)na * sizeof(float)) : NULL;
    float *c_end = eq_mode ? (float *)malloc((size_t)na * sizeof(float)) : NULL;
    if (g_cur == NULL || h_buf == NULL || j_lo == NULL || w_hi == NULL ||
        (eq_mode && (c_cur == NULL || c_nxt == NULL || mu_buf == NULL ||
                     ap_cur == NULL || a_end == NULL || c_end == NULL))) {
        free(g_cur);
        free(h_buf);
        free(j_lo);
        free(w_hi);
        free(c_cur);
        free(c_nxt);
        free(mu_buf);
        free(ap_cur);
        free(a_end);
        free(c_end);
        st_or_atomic(&job->status, ECON_ST_MEMORY);
        return;
    }

    uint32_t max_it = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, aux_max = 0.0;

    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        const float *pi = shared_mk ? job->pi : job->pi + (size_t)b * nz * nz;
        float k_sup = 0.0f, gini = 0.0f, dist_l1 = 0.0f, ge_rel = 0.0f;
        float r_star = 0.0f, w_star = 0.0f;
        uint32_t it_used = 0u;

        if (!eq_mode) {
            young_stationary_dist(job->a_grid, pi, job->ap_in + (size_t)b * nza,
                                  na, nz, max_dist, tol_dist, fixed_it, 0,
                                  g_cur, h_buf, j_lo, w_hi, &k_sup, &gini,
                                  &dist_l1, &it_used);
        } else {
            const float *ep = job->ep + (size_t)b * 5u;
            const float *zg =
                shared_mk ? job->z_grid : job->z_grid + (size_t)b * nz;
            float beta = ep[0], gamma = ep[1], alpha = ep[2], delta = ep[3],
                  tfp = ep[4];
            double stat_z[BM_ECON_AIYAGARI_MAX_Z];
            markov_stationary(pi, nz, stat_z);
            double agg_L = 0.0;
            for (uint32_t z = 0u; z < nz; z++) {
                agg_L += stat_z[z] * (double)zg[z];
            }
            if (!(agg_L > 0.0) || !isfinite(agg_L)) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                break;
            }

            double r_max_nat = (1.0 / (double)beta) - 1.0;
            double r_min_nat = -(double)delta + 1e-4;
            double r_lo, r_hi;
            if (p->r_lo != 0.0f || p->r_hi != 0.0f) {
                r_lo = (double)p->r_lo;
                r_hi = (double)p->r_hi;
                if (r_lo <= -(double)delta || r_hi >= r_max_nat + 1e-4) {
                    st_or_atomic(&job->status, ECON_ST_RANGE);
                    break;
                }
            } else {
                r_hi = r_max_nat - 1e-4;
                r_lo = -0.04;
                if (r_lo < r_min_nat + 2e-3) r_lo = r_min_nat + 2e-3;
                if (r_lo >= r_hi) r_lo = r_min_nat + 0.25 * (r_hi - r_min_nat);
            }

            // Safeguarded bracketed bisection/secant solver for
            // F(r) = K^s(r) - K^d(r) = 0 (strictly increasing in r).
            double fa = 0.0, fb = 0.0;
            int has_a = 0, has_b = 0;
            double r_cur = 0.5 * (r_lo + r_hi);
            double r_prev = r_cur, f_prev = 0.0;
            int have_prev = 0;
            int warm_egm = 0, warm_g = 0;

            for (uint32_t git = 0u; git < max_ge; git++) {
                it_used = git + 1u;
                double r_eval = r_cur;
                if (r_eval <= r_min_nat) r_eval = r_min_nat;
                if (r_eval >= r_max_nat - 1e-6) r_eval = r_max_nat - 1e-6;

                double kl = pow(((double)alpha * (double)tfp) /
                                    (r_eval + (double)delta),
                                1.0 / (1.0 - (double)alpha));
                double kd = agg_L * kl;
                double wage = (1.0 - (double)alpha) * (double)tfp *
                              pow(kl, (double)alpha);
                if (!isfinite(kd) || !isfinite(wage) || !(wage > 0.0) ||
                    !isfinite((float)r_eval) || !isfinite((float)wage) ||
                    !((float)wage > 0.0f)) {
                    st_or_atomic(&job->status, ECON_ST_RANGE);
                    goto next_b;
                }

                uint32_t est = egm_solve_single(
                    job->a_grid, zg, pi, beta, gamma, (float)r_eval,
                    (float)wage, na, nz, max_egm, tol_egm, 0, warm_egm, c_cur,
                    c_nxt, mu_buf, a_end, c_end, ap_cur, NULL, NULL);
                if (est != 0u) {
                    st_or_atomic(&job->status, est);
                    goto next_b;
                }
                warm_egm = 1;

                young_stationary_dist(job->a_grid, pi, ap_cur, na, nz, max_dist,
                                      tol_dist, 0, warm_g, g_cur, h_buf, j_lo,
                                      w_hi, &k_sup, &gini, &dist_l1, NULL);
                warm_g = 1;

                double fval = (double)k_sup - kd;
                ge_rel = (float)(fabs(fval) / (1.0 + fabs(kd)));
                r_star = (float)r_eval;
                w_star = (float)wage;

                if (!fixed_it && ge_rel <= tol_ge) break;

                if (fval < 0.0) {
                    r_lo = r_eval;
                    fa = fval;
                    has_a = 1;
                } else {
                    r_hi = r_eval;
                    fb = fval;
                    has_b = 1;
                }

                // Expand bracket automatically if both endpoints not yet bracketed
                double r_next;
                if (has_a && !has_b) {
                    r_next = 0.5 * (r_eval + r_hi);
                    if (r_hi - r_eval < 1e-5 && r_hi < r_max_nat - 2e-6) {
                        r_hi = r_max_nat - 1e-6;
                        r_next = 0.5 * (r_eval + r_hi);
                    }
                } else if (!has_a && has_b) {
                    r_next = 0.5 * (r_lo + r_eval);
                    if (r_eval - r_lo < 1e-5 && r_lo > r_min_nat + 2e-4) {
                        r_lo = r_min_nat + 1e-4;
                        r_next = 0.5 * (r_lo + r_eval);
                    }
                } else {
                    // Safeguarded secant / regula-falsi with bisection fallback
                    double mid = 0.5 * (r_lo + r_hi);
                    r_next = mid;
                    if (have_prev && fabs(fval - f_prev) > 1e-12) {
                        double sec =
                            r_eval - fval * (r_eval - r_prev) / (fval - f_prev);
                        double margin = 0.05 * (r_hi - r_lo);
                        if (sec > r_lo + margin && sec < r_hi - margin) {
                            r_next = sec;
                        }
                    } else if (fabs(fb - fa) > 1e-12) {
                        double rf =
                            (r_lo * fb - r_hi * fa) / (fb - fa);
                        double margin = 0.05 * (r_hi - r_lo);
                        if (rf > r_lo + margin && rf < r_hi - margin) {
                            r_next = rf;
                        }
                    }
                }
                r_prev = r_eval;
                f_prev = fval;
                have_prev = 1;
                r_cur = r_next;
                if (!fixed_it && fabs(r_hi - r_lo) <= 1e-7) break;
            }
        }
        if (it_used > max_it) max_it = it_used;
        if (!isfinite(k_sup) || !isfinite(gini) || !isfinite(r_star) ||
            !isfinite(w_star) || !isfinite(ge_rel) || !isfinite(dist_l1)) {
            st_or_atomic(&job->status, ECON_ST_RANGE);
            goto next_b;
        }

        memcpy(job->g_out + (size_t)b * nza, g_cur, nza * sizeof(float));
        if (eq_mode && job->c_out != NULL) {
            memcpy(job->c_out + (size_t)b * nza, c_cur, nza * sizeof(float));
        }
        if (eq_mode && job->ap_out != NULL) {
            memcpy(job->ap_out + (size_t)b * nza, ap_cur, nza * sizeof(float));
        }
        float *eq_dst = job->eq_out + (size_t)b * 4u;
        eq_dst[0] = r_star;
        eq_dst[1] = w_star;
        eq_dst[2] = k_sup;
        eq_dst[3] = gini;
        if (job->resid_out != NULL) {
            job->resid_out[(size_t)b * 2u] = ge_rel;
            job->resid_out[(size_t)b * 2u + 1u] = dist_l1;
        }
        if (job->want_stats) {
            tot += (double)k_sup;
            if ((double)gini > aux_max) aux_max = (double)gini;
            for (size_t idx = 0u; idx < nza; idx++) {
                double vv = (double)g_cur[idx];
                double av = fabs(vv);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, vv);
            }
        }
    next_b:;
    }

    uint32_t prev =
        atomic_load_explicit(&job->max_iters_used, memory_order_relaxed);
    while (max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &job->max_iters_used, &prev, max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
    job->aux_parts[tid] = aux_max;

    free(g_cur);
    free(h_buf);
    free(j_lo);
    free(w_hi);
    free(c_cur);
    free(c_nxt);
    free(mu_buf);
    free(ap_cur);
    free(a_end);
    free(c_end);
}

ECON_HIDDEN bm_status bm_econ_cpu_aiyagari_range(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *a_prime_in, float *g_out,
    float *c_out, float *a_prime_out, float *eq_out, float *resid_out,
    const bm_econ_aiyagari_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    int eq_mode = (params->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    uint32_t st = validate_strict_grid(a_grid_in, params->n_a, 0);
    if ((params->flags & BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV) != 0u) {
        if (eq_mode) st |= validate_pos_arr(z_grid_in, params->n_z);
        st |= validate_markov_mat(pi_in, params->n_z);
    }
    if ((st & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    aiy_job job;
    memset(&job, 0, sizeof job);
    job.a_grid = a_grid_in;
    job.z_grid = z_grid_in;
    job.pi = pi_in;
    job.ep = econ_params_in;
    job.ap_in = a_prime_in;
    job.g_out = g_out;
    job.c_out = c_out;
    job.ap_out = a_prime_out;
    job.eq_out = eq_out;
    job.resid_out = resid_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, st);
    atomic_init(&job.max_iters_used, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) aiyagari_worker(&job, 0u);
    else bm_sme_pool_run(aiyagari_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (iters_out != NULL) {
        *iters_out = atomic_load_explicit(&job.max_iters_used,
                                          memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, am = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
            if (job.aux_parts[t] > am) am = job.aux_parts[t];
        }
        *tot_out = tot;
        *aux_out = am;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_aiyagari_f32(
    const float *a_grid_in, const float *z_grid_in, const float *pi_in,
    const float *econ_params_in, const float *a_prime_in, float *g_out,
    float *c_out, float *a_prime_out, float *eq_out, float *resid_out,
    const bm_econ_aiyagari_params *params, bm_econ_info *info)
{
    bm_status st = bm_econ_aiyagari_params_check(params);
    if (st != BM_OK) return st;
    int eq_mode = (params->mode == BM_ECON_AIYAGARI_EQUILIBRIUM);
    if (a_grid_in == NULL || pi_in == NULL || g_out == NULL || eq_out == NULL) {
        return BM_ERR_ARG;
    }
    if (eq_mode && (z_grid_in == NULL || econ_params_in == NULL)) {
        return BM_ERR_ARG;
    }
    if (!eq_mode && a_prime_in == NULL) return BM_ERR_ARG;

    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    const econ_ptr_range outs[] = {
        {g_out, bza * sizeof(float)},
        {c_out, (eq_mode && c_out != NULL) ? bza * sizeof(float) : 0u},
        {a_prime_out,
         (eq_mode && a_prime_out != NULL) ? bza * sizeof(float) : 0u},
        {eq_out, (size_t)B * 4u * sizeof(float)},
        {resid_out, resid_out != NULL ? (size_t)B * 2u * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {a_grid_in, (size_t)na * sizeof(float)},
        {z_grid_in,
         (eq_mode && z_grid_in != NULL)
             ? (shared_mk ? (size_t)nz : (size_t)B * nz) * sizeof(float)
             : 0u},
        {pi_in, (shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz) *
                    sizeof(float)},
        {econ_params_in,
         (eq_mode && econ_params_in != NULL) ? (size_t)B * 5u * sizeof(float)
                                             : 0u},
        {a_prime_in, (!eq_mode && a_prime_in != NULL) ? bza * sizeof(float)
                                                      : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    uint32_t iters = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_aiyagari_range(
        a_grid_in, z_grid_in, pi_in, econ_params_in, a_prime_in, g_out, c_out,
        a_prime_out, eq_out, resid_out, params, 0u, B,
        info != NULL ? &iters : NULL, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = sc * sqrt(ss / (double)bza);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Linear Rational-Expectations DSGE Klein QZ Generalized Schur
// ---------------------------------------------------------------------------

// Givens rotation [c s; -s c] * [a; b] = [r; 0].
static inline void givens_d(double a, double b, double *c_out, double *s_out)
{
    if (b == 0.0) {
        *c_out = 1.0;
        *s_out = 0.0;
        return;
    }
    double r = hypot(a, b);
    *c_out = a / r;
    *s_out = b / r;
}

// Apply left Givens rotation to rows (r1, r2), cols [c_beg, ncols).
static inline void rot_rows_d(double *M, uint32_t ld, uint32_t r1, uint32_t r2,
                              uint32_t c_beg, uint32_t ncols, double c,
                              double s)
{
    double *row1 = M + (size_t)r1 * ld;
    double *row2 = M + (size_t)r2 * ld;
    for (uint32_t j = c_beg; j < ncols; j++) {
        double v1 = row1[j], v2 = row2[j];
        row1[j] = c * v1 + s * v2;
        row2[j] = -s * v1 + c * v2;
    }
}

// Apply right Givens rotation to cols (c1, c2), rows [0, nrows).
static inline void rot_cols_d(double *M, uint32_t ld, uint32_t c1, uint32_t c2,
                              uint32_t nrows, double c, double s)
{
    for (uint32_t i = 0u; i < nrows; i++) {
        double *row = M + (size_t)i * ld;
        double v1 = row[c1], v2 = row[c2];
        row[c1] = c * v1 + s * v2;
        row[c2] = -s * v1 + c * v2;
    }
}

// Check if 2x2 generalized pencil (T_2, S_2) has real eigenvalues; if so, split
// into upper-triangular 2x2 via exact real generalized eigenvector Givens pair.
static int qz_try_split_2x2_d(double *S, double *T, double *Z, double *Cr,
                              uint32_t N, uint32_t ns, uint32_t k,
                              double eps_s)
{
    double s11 = S[k * N + k], s12 = S[k * N + k + 1u],
           s22 = S[(k + 1u) * N + k + 1u];
    double t11 = T[k * N + k], t12 = T[k * N + k + 1u],
           t21 = T[(k + 1u) * N + k], t22 = T[(k + 1u) * N + k + 1u];
    if (fabs(s11) <= eps_s || fabs(s22) <= eps_s) return 0;

    // Characteristic polynomial of T_2 * S_2^{-1}:
    // det(T_2 - lam * S_2) = (s11*s22)*lam^2 - (t11*s22 + t22*s11 - t21*s12)*lam
    //                        + (t11*t22 - t12*t21) = 0
    double qa = s11 * s22;
    double qb = -(t11 * s22 + t22 * s11 - t21 * s12);
    double qc = t11 * t22 - t12 * t21;
    double disc = qb * qb - 4.0 * qa * qc;
    if (disc < 0.0) return 0; // genuinely complex conjugate pair

    double sq = sqrt(disc);
    double lam = (-qb + (qb >= 0.0 ? -sq : sq)) / (2.0 * qa);
    // Null vector of (T_2 - lam * S_2):
    double m11 = t11 - lam * s11, m12 = t12 - lam * s12;
    double m21 = t21, m22 = t22 - lam * s22;
    double r1n = hypot(m11, m12), r2n = hypot(m21, m22);
    double vx, vy;
    if (r1n >= r2n) {
        vx = -m12;
        vy = m11;
    } else {
        vx = -m22;
        vy = m21;
    }
    if (vx == 0.0 && vy == 0.0) {
        vx = 1.0;
        vy = 0.0;
    }
    // Right Givens Z2 such that Z2 * e1 || (vx, vy):
    // rot_cols transforms [v1, v2] -> [c*v1 + s*v2, -s*v1 + c*v2], so first
    // column is c*col1 + s*col2 => choose (c, s) || (vx, vy).
    double cr, sr;
    givens_d(vx, vy, &cr, &sr);
    rot_cols_d(S, N, k, k + 1u, k + 2u, cr, sr);
    rot_cols_d(T, N, k, k + 1u, k + 2u, cr, sr);
    rot_cols_d(Z, N, k, k + 1u, N, cr, sr);

    // Zero (k+1, k) entry of whichever column (S or T) has larger norm.
    double sn = hypot(S[k * N + k], S[(k + 1u) * N + k]);
    double tn = hypot(T[k * N + k], T[(k + 1u) * N + k]);
    double cl, sl;
    if (sn >= tn) givens_d(S[k * N + k], S[(k + 1u) * N + k], &cl, &sl);
    else givens_d(T[k * N + k], T[(k + 1u) * N + k], &cl, &sl);
    rot_rows_d(S, N, k, k + 1u, k, N, cl, sl);
    rot_rows_d(T, N, k, k + 1u, k, N, cl, sl);
    rot_rows_d(Cr, ns, k, k + 1u, 0u, ns, cl, sl);
    S[(k + 1u) * N + k] = 0.0;
    T[(k + 1u) * N + k] = 0.0;
    return 1;
}

// Small dense Gaussian elimination with complete pivoting (dim <= 8).
static int solve_small_d(double *M, double *rhs, uint32_t dim)
{
    uint32_t col_perm[8];
    for (uint32_t i = 0u; i < dim; i++) col_perm[i] = i;
    for (uint32_t k = 0u; k < dim; k++) {
        uint32_t pr = k, pc = k;
        double mx = 0.0;
        for (uint32_t r = k; r < dim; r++) {
            for (uint32_t c = k; c < dim; c++) {
                double av = fabs(M[r * dim + c]);
                if (av > mx) {
                    mx = av;
                    pr = r;
                    pc = c;
                }
            }
        }
        if (mx < 1e-14) return 0;
        if (pr != k) {
            for (uint32_t c = k; c < dim; c++) {
                double t = M[k * dim + c];
                M[k * dim + c] = M[pr * dim + c];
                M[pr * dim + c] = t;
            }
            double tr = rhs[k];
            rhs[k] = rhs[pr];
            rhs[pr] = tr;
        }
        if (pc != k) {
            for (uint32_t r = 0u; r < dim; r++) {
                double t = M[r * dim + k];
                M[r * dim + k] = M[r * dim + pc];
                M[r * dim + pc] = t;
            }
            uint32_t tp = col_perm[k];
            col_perm[k] = col_perm[pc];
            col_perm[pc] = tp;
        }
        double piv = M[k * dim + k];
        for (uint32_t r = k + 1u; r < dim; r++) {
            double f = M[r * dim + k] / piv;
            M[r * dim + k] = 0.0;
            for (uint32_t c = k + 1u; c < dim; c++) {
                M[r * dim + c] -= f * M[k * dim + c];
            }
            rhs[r] -= f * rhs[k];
        }
    }
    double sol[8];
    for (int k = (int)dim - 1; k >= 0; k--) {
        double s = rhs[k];
        for (uint32_t c = (uint32_t)k + 1u; c < dim; c++) {
            s -= M[(uint32_t)k * dim + c] * sol[c];
        }
        sol[k] = s / M[(uint32_t)k * dim + (uint32_t)k];
    }
    for (uint32_t i = 0u; i < dim; i++) rhs[col_perm[i]] = sol[i];
    return 1;
}

// Re-triangularize a 2x2 block of S at (k, k) using a right Givens rotation.
static void retri_s_2x2_d(double *S, double *T, double *Z, uint32_t N,
                          uint32_t k)
{
    double a = S[(k + 1u) * N + k], b = S[(k + 1u) * N + k + 1u];
    if (fabs(a) == 0.0) return;
    double c, s;
    givens_d(b, a, &c, &s);
    // [a, b] * [c -s; s c]^T -> we want entry (k+1, k) = c*a - s*b = 0:
    // rot_cols computes col1' = c*col1 + s*col2 => choose c*a + s*b = 0 => (c, -s)
    // With givens_d(b, a): c = b/r, s = a/r => c*a - s*b = 0!
    // Apply rot_cols with (c, -s): col1' = c*col1 - s*col2!
    rot_cols_d(S, N, k, k + 1u, k + 2u, c, -s);
    rot_cols_d(T, N, k, k + 1u, k + 2u, c, -s);
    rot_cols_d(Z, N, k, k + 1u, N, c, -s);
    S[(k + 1u) * N + k] = 0.0;
}

// Swap two adjacent diagonal blocks of sizes (p1, p2) in {1, 2} at index k
// (Kagstrom-Poromaa generalized Sylvester method, exact for all 4 cases).
static void qz_swap_blocks_d(double *S, double *T, double *Z, double *Cr,
                             uint32_t N, uint32_t ns, uint32_t k, uint32_t p1,
                             uint32_t p2)
{
    if (p1 == 1u && p2 == 1u) {
        double s11 = S[k * N + k], s12 = S[k * N + k + 1u],
               s22 = S[(k + 1u) * N + k + 1u];
        double t11 = T[k * N + k], t12 = T[k * N + k + 1u],
               t22 = T[(k + 1u) * N + k + 1u];
        double vx = -(s22 * t12 - t22 * s12);
        double vy = s22 * t11 - t22 * s11;
        if (vx == 0.0 && vy == 0.0) {
            vx = 1.0;
            vy = 0.0;
        }
        double cr, sr;
        givens_d(vx, vy, &cr, &sr);
        rot_cols_d(S, N, k, k + 1u, k + 2u, cr, sr);
        rot_cols_d(T, N, k, k + 1u, k + 2u, cr, sr);
        rot_cols_d(Z, N, k, k + 1u, N, cr, sr);

        double sn = hypot(S[k * N + k], S[(k + 1u) * N + k]);
        double tn = hypot(T[k * N + k], T[(k + 1u) * N + k]);
        double cl, sl;
        if (sn >= tn) givens_d(S[k * N + k], S[(k + 1u) * N + k], &cl, &sl);
        else givens_d(T[k * N + k], T[(k + 1u) * N + k], &cl, &sl);
        rot_rows_d(S, N, k, k + 1u, k, N, cl, sl);
        rot_rows_d(T, N, k, k + 1u, k, N, cl, sl);
        rot_rows_d(Cr, ns, k, k + 1u, 0u, ns, cl, sl);
        S[(k + 1u) * N + k] = 0.0;
        T[(k + 1u) * N + k] = 0.0;
        return;
    }

    // General (p1, p2) in {(1,2), (2,1), (2,2)}: m = p1 + p2 <= 4.
    // Solve S_11*R - L*S_22 = S_12 and T_11*R - L*T_22 = T_12 (dim = 2*p1*p2 <= 8).
    uint32_t m = p1 + p2;
    uint32_t nb = p1 * p2;
    uint32_t dim = 2u * nb;
    double sys[64];
    double rhs[8];
    memset(sys, 0, sizeof sys);
    memset(rhs, 0, sizeof rhs);

    for (uint32_t i = 0u; i < p1; i++) {
        for (uint32_t j = 0u; j < p2; j++) {
            uint32_t eq1 = i * p2 + j;
            uint32_t eq2 = nb + eq1;
            rhs[eq1] = S[(k + i) * N + (k + p1 + j)];
            rhs[eq2] = T[(k + i) * N + (k + p1 + j)];
            // + S_11(i, r) * R(r, j)
            for (uint32_t r = 0u; r < p1; r++) {
                uint32_t vr = r * p2 + j;
                sys[eq1 * dim + vr] += S[(k + i) * N + (k + r)];
                sys[eq2 * dim + vr] += T[(k + i) * N + (k + r)];
            }
            // - L(i, c) * S_22(c, j)
            for (uint32_t c = 0u; c < p2; c++) {
                uint32_t vl = nb + i * p2 + c;
                sys[eq1 * dim + vl] -= S[(k + p1 + c) * N + (k + p1 + j)];
                sys[eq2 * dim + vl] -= T[(k + p1 + c) * N + (k + p1 + j)];
            }
        }
    }
    if (!solve_small_d(sys, rhs, dim)) return;

    // Build Bz = [-R; I_{p2}] (m x p2) and Bq = [-L; I_{p2}] (m x p2) and
    // find orthogonal Zm, Qm (m x m) via QR so first p2 cols span Bz, Bq.
    // We want Qm^T * [S_11 S_12; 0 S_22] * Zm block upper-triangular with
    // block (2) moved to top-left:
    //   [S_11 S_12; 0 S_22] * [-R; I] = [-S_11*R + S_12; S_22] = [-L*S_22; S_22]
    //                                 = [-L; I] * S_22.
    // Similarly [T_11 T_12; 0 T_22] * [-R; I] = [-L; I] * T_22.
    // So if Zm = QR([-R; I]) and Qm = QR([-L; I]), then Qm^T * S_loc * Zm and
    // Qm^T * T_loc * Zm both have exact ZERO bottom-left (p1 x p2) block!
    double Bz[16], Bq[16], Zm[16], Qm[16];
    memset(Bz, 0, sizeof Bz);
    memset(Bq, 0, sizeof Bq);
    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            Zm[i * m + j] = (i == j) ? 1.0 : 0.0;
            Qm[i * m + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint32_t i = 0u; i < p1; i++) {
        for (uint32_t j = 0u; j < p2; j++) {
            Bz[i * p2 + j] = -rhs[i * p2 + j];
            Bq[i * p2 + j] = -rhs[nb + i * p2 + j];
        }
    }
    for (uint32_t j = 0u; j < p2; j++) {
        Bz[(p1 + j) * p2 + j] = 1.0;
        Bq[(p1 + j) * p2 + j] = 1.0;
    }

    // QR of Bz (m x p2) -> Zm (m x m), QR of Bq (m x p2) -> Qm (m x m).
    for (uint32_t col = 0u; col < p2; col++) {
        for (uint32_t row = m - 1u; row > col; row--) {
            double c, s;
            givens_d(Bz[(row - 1u) * p2 + col], Bz[row * p2 + col], &c, &s);
            rot_rows_d(Bz, p2, row - 1u, row, col, p2, c, s);
            rot_cols_d(Zm, m, row - 1u, row, m, c, s);

            givens_d(Bq[(row - 1u) * p2 + col], Bq[row * p2 + col], &c, &s);
            rot_rows_d(Bq, p2, row - 1u, row, col, p2, c, s);
            rot_cols_d(Qm, m, row - 1u, row, m, c, s);
        }
    }

    // Apply Qm^T on left to rows [k, k+m) of S, T, Cr
    double tmp[4 * BM_ECON_DSGE_MAX_VARS];
    for (uint32_t j = k; j < N; j++) {
        for (uint32_t i = 0u; i < m; i++) {
            double s_acc = 0.0, t_acc = 0.0;
            for (uint32_t r = 0u; r < m; r++) {
                double qv = Qm[r * m + i];
                s_acc += qv * S[(k + r) * N + j];
                t_acc += qv * T[(k + r) * N + j];
            }
            tmp[i] = s_acc;
            tmp[4u + i] = t_acc;
        }
        for (uint32_t i = 0u; i < m; i++) {
            S[(k + i) * N + j] = tmp[i];
            T[(k + i) * N + j] = tmp[4u + i];
        }
    }
    for (uint32_t j = 0u; j < ns; j++) {
        for (uint32_t i = 0u; i < m; i++) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < m; r++) {
                acc += Qm[r * m + i] * Cr[(k + r) * ns + j];
            }
            tmp[i] = acc;
        }
        for (uint32_t i = 0u; i < m; i++) Cr[(k + i) * ns + j] = tmp[i];
    }

    // Apply Zm on right to cols [k, k+m) of S, T (rows 0..k+m) and Z (rows 0..N)
    for (uint32_t i = 0u; i < k + m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double s_acc = 0.0, t_acc = 0.0;
            for (uint32_t r = 0u; r < m; r++) {
                double zv = Zm[r * m + j];
                s_acc += S[i * N + (k + r)] * zv;
                t_acc += T[i * N + (k + r)] * zv;
            }
            tmp[j] = s_acc;
            tmp[4u + j] = t_acc;
        }
        for (uint32_t j = 0u; j < m; j++) {
            S[i * N + (k + j)] = tmp[j];
            T[i * N + (k + j)] = tmp[4u + j];
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            double acc = 0.0;
            for (uint32_t r = 0u; r < m; r++) {
                acc += Z[i * N + (k + r)] * Zm[r * m + j];
            }
            tmp[j] = acc;
        }
        for (uint32_t j = 0u; j < m; j++) Z[i * N + (k + j)] = tmp[j];
    }

    // Clean exact zeros in the bottom-left (p1 x p2) block and re-triangularize
    // any 2x2 diagonal blocks of S.
    for (uint32_t i = p2; i < m; i++) {
        for (uint32_t j = 0u; j < p2; j++) {
            S[(k + i) * N + (k + j)] = 0.0;
            T[(k + i) * N + (k + j)] = 0.0;
        }
    }
    if (p2 == 2u) retri_s_2x2_d(S, T, Z, N, k);
    if (p1 == 2u) retri_s_2x2_d(S, T, Z, N, k + p2);
}

// Complete baremetal real QZ decomposition + Klein policy + IRF + Lyapunov
// for one N x N economy (N <= 32).
static uint32_t dsge_qz_solve_single(
    const float *a_in, const float *b_in, const float *c_in, uint32_t N,
    uint32_t n1, uint32_t ns, uint32_t irf_h, double cutoff, float *p_out,
    float *q_out, uint32_t *bk_out, float *irf_out, float *cov_out,
    float *resid_out)
{
    double S[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double T[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double Z[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double Cr[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];

    // Copy and compute unified scale max(||A||_inf, ||B||_inf) to preserve
    // eigenvalue ratios while avoiding overflow/underflow.
    double scale = 0.0;
    for (uint32_t i = 0u; i < N * N; i++) {
        double av = (double)a_in[i], bv = (double)b_in[i];
        if (fabs(av) > scale) scale = fabs(av);
        if (fabs(bv) > scale) scale = fabs(bv);
    }
    double inv_sc = scale > 0.0 ? 1.0 / scale : 1.0;
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            S[i * N + j] = (double)a_in[i * N + j] * inv_sc;
            T[i * N + j] = (double)b_in[i * N + j] * inv_sc;
            Z[i * N + j] = (i == j) ? 1.0 : 0.0;
        }
        for (uint32_t j = 0u; j < ns; j++) {
            Cr[i * ns + j] = (double)c_in[i * ns + j] * inv_sc;
        }
    }

    // Stage 1a: Reduce S to upper triangular via Givens QR (updating T, Cr).
    for (uint32_t j = 0u; j < N; j++) {
        for (uint32_t i = N - 1u; i > j; i--) {
            double c, s;
            givens_d(S[(i - 1u) * N + j], S[i * N + j], &c, &s);
            rot_rows_d(S, N, i - 1u, i, j, N, c, s);
            S[i * N + j] = 0.0;
            rot_rows_d(T, N, i - 1u, i, 0u, N, c, s);
            rot_rows_d(Cr, ns, i - 1u, i, 0u, ns, c, s);
        }
    }

    // Stage 1b: Reduce (T, S) to Hessenberg-Triangular form.
    for (uint32_t j = 0u; j + 2u < N; j++) {
        for (uint32_t i = N - 1u; i >= j + 2u; i--) {
            double c, s;
            givens_d(T[(i - 1u) * N + j], T[i * N + j], &c, &s);
            rot_rows_d(T, N, i - 1u, i, j, N, c, s);
            T[i * N + j] = 0.0;
            rot_rows_d(S, N, i - 1u, i, i - 1u, N, c, s);
            rot_rows_d(Cr, ns, i - 1u, i, 0u, ns, c, s);

            // Restore S upper-triangular (zero S[i, i-1]) via right Givens.
            givens_d(S[i * N + i], S[i * N + i - 1u], &c, &s);
            rot_cols_d(S, N, i - 1u, i, i + 1u, c, -s);
            S[i * N + i - 1u] = 0.0;
            rot_cols_d(T, N, i - 1u, i, N, c, -s);
            rot_cols_d(Z, N, i - 1u, i, N, c, -s);
        }
    }

    // Stage 2: Implicit Francis/Moler-Stewart QZ iteration on active block
    // [il, ih].
    double s_norm = 0.0, t_norm = 0.0;
    for (uint32_t i = 0u; i < N * N; i++) {
        if (fabs(S[i]) > s_norm) s_norm = fabs(S[i]);
        if (fabs(T[i]) > t_norm) t_norm = fabs(T[i]);
    }
    double eps_t = 1e-13 * (t_norm > 1.0 ? t_norm : 1.0);
    double eps_s = 1e-13 * (s_norm > 1.0 ? s_norm : 1.0);

    int ih = (int)N - 1;
    uint32_t iter_since_defl = 0u;
    uint32_t total_iters = 0u;
    uint32_t max_qz_iters = 80u * N;

    while (ih >= 0 && total_iters < max_qz_iters) {
        total_iters++;
        // Deflate trailing small subdiagonal of T
        int il = ih;
        while (il > 0) {
            double off = fabs(T[il * (int)N + (il - 1)]);
            double diag = fabs(T[(il - 1) * (int)N + (il - 1)]) +
                          fabs(T[il * (int)N + il]);
            if (off <= 1e-13 * diag || off <= eps_t) {
                T[il * (int)N + (il - 1)] = 0.0;
                break;
            }
            il--;
        }
        if (il == ih) {
            ih--;
            iter_since_defl = 0u;
            continue;
        }
        if (il + 1 == ih) {
            qz_try_split_2x2_d(S, T, Z, Cr, N, ns, (uint32_t)il, eps_s);
            ih -= 2;
            iter_since_defl = 0u;
            continue;
        }

        // Check for zero diagonal in S inside [il, ih] (infinite eigenvalue)
        int zero_s = -1;
        for (int k = ih; k >= il; k--) {
            if (fabs(S[k * (int)N + k]) <= eps_s) {
                S[k * (int)N + k] = 0.0;
                zero_s = k;
                break;
            }
        }
        if (zero_s >= 0) {
            // Chase zero S diagonal down to ih so T[ih, ih-1] becomes 0.
            for (int k = zero_s; k < ih; k++) {
                double c, s;
                givens_d(S[k * (int)N + k + 1], S[(k + 1) * (int)N + k + 1], &c,
                         &s);
                rot_rows_d(S, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k + 1), N, c, s);
                S[(k + 1) * (int)N + k + 1] = 0.0;
                rot_rows_d(T, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k > il ? k - 1 : il), N, c, s);
                rot_rows_d(Cr, ns, (uint32_t)k, (uint32_t)(k + 1), 0u, ns, c,
                           s);
                if (k > il) {
                    givens_d(T[(k + 1) * (int)N + k],
                             T[(k + 1) * (int)N + k - 1], &c, &s);
                    rot_cols_d(T, N, (uint32_t)(k - 1), (uint32_t)k,
                               (uint32_t)(k + 2), c, -s);
                    T[(k + 1) * (int)N + k - 1] = 0.0;
                    rot_cols_d(S, N, (uint32_t)(k - 1), (uint32_t)k,
                               (uint32_t)(k + 1), c, -s);
                    rot_cols_d(Z, N, (uint32_t)(k - 1), (uint32_t)k, N, c, -s);
                }
            }
            // Zero T[ih, ih-1] via right Givens on cols (ih-1, ih)
            double c, s;
            givens_d(T[ih * (int)N + ih], T[ih * (int)N + ih - 1], &c, &s);
            rot_cols_d(T, N, (uint32_t)(ih - 1), (uint32_t)ih,
                       (uint32_t)(ih + 1), c, -s);
            T[ih * (int)N + ih - 1] = 0.0;
            rot_cols_d(S, N, (uint32_t)(ih - 1), (uint32_t)ih, (uint32_t)ih, c,
                       -s);
            rot_cols_d(Z, N, (uint32_t)(ih - 1), (uint32_t)ih, N, c, -s);
            ih--;
            iter_since_defl = 0u;
            continue;
        }

        // Compute Moler-Stewart implicit double shift from trailing 2x2 block
        iter_since_defl++;
        double v0, v1, v2;
        if ((iter_since_defl % 10u) == 0u) {
            // Ad-hoc exceptional shift to break any symmetry cycle
            double s_ad = 0.75 * fabs(T[ih * (int)N + ih - 1]) +
                          0.25 * fabs(T[(ih - 1) * (int)N + ih - 2]);
            double s_sc = S[il * (int)N + il];
            v0 = T[il * (int)N + il] / s_sc - s_ad;
            v1 = T[(il + 1) * (int)N + il] / s_sc;
            v2 = 0.0;
        } else {
            double s11 = S[(ih - 1) * (int)N + ih - 1];
            double s12 = S[(ih - 1) * (int)N + ih];
            double s22 = S[ih * (int)N + ih];
            double t11 = T[(ih - 1) * (int)N + ih - 1];
            double t12 = T[(ih - 1) * (int)N + ih];
            double t21 = T[ih * (int)N + ih - 1];
            double t22 = T[ih * (int)N + ih];

            // M_trail = T_2x2 * S_2x2^{-1}:
            double m11 = t11 / s11;
            double m12 = (t12 - m11 * s12) / s22;
            double m21 = t21 / s11;
            double m22 = (t22 - m21 * s12) / s22;
            double tr = m11 + m22;
            double det = m11 * m22 - m12 * m21;

            // Leading 2x2 of T * S^{-1} at [il, il+1]:
            double a11 = T[il * (int)N + il] / S[il * (int)N + il];
            double a21 = T[(il + 1) * (int)N + il] / S[il * (int)N + il];
            double a12 = (T[il * (int)N + il + 1] -
                          a11 * S[il * (int)N + il + 1]) /
                         S[(il + 1) * (int)N + il + 1];
            double a22 = (T[(il + 1) * (int)N + il + 1] -
                          a21 * S[il * (int)N + il + 1]) /
                         S[(il + 1) * (int)N + il + 1];
            double a32 = T[(il + 2) * (int)N + il + 1] /
                         S[(il + 1) * (int)N + il + 1];

            v0 = (a11 - tr) * a11 + a12 * a21 + det;
            v1 = a21 * (a11 + a22 - tr);
            v2 = a21 * a32;
        }

        // Implicit Francis bulge chase from k = il to ih - 2
        for (int k = il; k <= ih - 1; k++) {
            int nr = (k + 2 <= ih) ? 3 : 2;
            double c1, s1, c2, s2;
            if (nr == 3) {
                // Zero v2 into v1, then v1 into v0 via left Givens on
                // (k+1, k+2) and (k, k+1)
                givens_d(v1, v2, &c2, &s2);
                double v1n = c2 * v1 + s2 * v2;
                givens_d(v0, v1n, &c1, &s1);
                uint32_t cbeg = (uint32_t)(k > il ? k - 1 : il);
                rot_rows_d(T, N, (uint32_t)(k + 1), (uint32_t)(k + 2), cbeg, N,
                           c2, s2);
                rot_rows_d(S, N, (uint32_t)(k + 1), (uint32_t)(k + 2),
                           (uint32_t)k, N, c2, s2);
                rot_rows_d(Cr, ns, (uint32_t)(k + 1), (uint32_t)(k + 2), 0u, ns,
                           c2, s2);

                rot_rows_d(T, N, (uint32_t)k, (uint32_t)(k + 1), cbeg, N, c1,
                           s1);
                rot_rows_d(S, N, (uint32_t)k, (uint32_t)(k + 1), (uint32_t)k, N,
                           c1, s1);
                rot_rows_d(Cr, ns, (uint32_t)k, (uint32_t)(k + 1), 0u, ns, c1,
                           s1);
                if (k > il) {
                    T[(k + 1) * (int)N + k - 1] = 0.0;
                    T[(k + 2) * (int)N + k - 1] = 0.0;
                }

                // Restore S upper-triangular: zero S[k+2, k], S[k+2, k+1],
                // S[k+1, k] using right Givens rotations.
                uint32_t rlim = (uint32_t)(k + 3 < (int)N ? k + 4 : (int)N);
                // 1) zero S[k+2, k] against S[k+2, k+1]
                givens_d(S[(k + 2) * (int)N + k + 1], S[(k + 2) * (int)N + k],
                         &c1, &s1);
                rot_cols_d(S, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k + 3), c1, -s1);
                S[(k + 2) * (int)N + k] = 0.0;
                rot_cols_d(T, N, (uint32_t)k, (uint32_t)(k + 1), rlim, c1, -s1);
                rot_cols_d(Z, N, (uint32_t)k, (uint32_t)(k + 1), N, c1, -s1);

                // 2) zero S[k+2, k+1] against S[k+2, k+2]
                givens_d(S[(k + 2) * (int)N + k + 2],
                         S[(k + 2) * (int)N + k + 1], &c2, &s2);
                rot_cols_d(S, N, (uint32_t)(k + 1), (uint32_t)(k + 2),
                           (uint32_t)(k + 3), c2, -s2);
                S[(k + 2) * (int)N + k + 1] = 0.0;
                rot_cols_d(T, N, (uint32_t)(k + 1), (uint32_t)(k + 2), rlim, c2,
                           -s2);
                rot_cols_d(Z, N, (uint32_t)(k + 1), (uint32_t)(k + 2), N, c2,
                           -s2);

                // 3) zero S[k+1, k] against S[k+1, k+1]
                givens_d(S[(k + 1) * (int)N + k + 1], S[(k + 1) * (int)N + k],
                         &c1, &s1);
                rot_cols_d(S, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k + 2), c1, -s1);
                S[(k + 1) * (int)N + k] = 0.0;
                rot_cols_d(T, N, (uint32_t)k, (uint32_t)(k + 1), rlim, c1, -s1);
                rot_cols_d(Z, N, (uint32_t)k, (uint32_t)(k + 1), N, c1, -s1);

                // Next bulge entries in column k of T
                v0 = T[(k + 1) * (int)N + k];
                v1 = T[(k + 2) * (int)N + k];
                v2 = (k + 3 <= ih) ? T[(k + 3) * (int)N + k] : 0.0;
            } else {
                // Final 2-row step at k == ih - 1
                givens_d(v0, v1, &c1, &s1);
                uint32_t cbeg = (uint32_t)(k > il ? k - 1 : il);
                rot_rows_d(T, N, (uint32_t)k, (uint32_t)(k + 1), cbeg, N, c1,
                           s1);
                rot_rows_d(S, N, (uint32_t)k, (uint32_t)(k + 1), (uint32_t)k, N,
                           c1, s1);
                rot_rows_d(Cr, ns, (uint32_t)k, (uint32_t)(k + 1), 0u, ns, c1,
                           s1);
                if (k > il) T[(k + 1) * (int)N + k - 1] = 0.0;

                givens_d(S[(k + 1) * (int)N + k + 1], S[(k + 1) * (int)N + k],
                         &c2, &s2);
                rot_cols_d(S, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k + 2), c2, -s2);
                S[(k + 1) * (int)N + k] = 0.0;
                rot_cols_d(T, N, (uint32_t)k, (uint32_t)(k + 1),
                           (uint32_t)(k + 2), c2, -s2);
                rot_cols_d(Z, N, (uint32_t)k, (uint32_t)(k + 1), N, c2, -s2);
            }
        }
    }

    // Ensure all 2x2 real-eigenvalue blocks are split cleanly.
    for (uint32_t i = 0u; i + 1u < N; i++) {
        if (fabs(T[(i + 1u) * N + i]) > eps_t) {
            if (!qz_try_split_2x2_d(S, T, Z, Cr, N, ns, i, eps_s)) {
                i++;
            }
        } else {
            T[(i + 1u) * N + i] = 0.0;
        }
    }

    // Stage 3: Identify diagonal blocks and bubble-sort stable blocks
    // (|lambda| < cutoff) to top-left via Kagstrom-Poromaa adjacent swaps.
    uint32_t b_pos[BM_ECON_DSGE_MAX_VARS];
    uint32_t b_sz[BM_ECON_DSGE_MAX_VARS];
    int b_stab[BM_ECON_DSGE_MAX_VARS];
    uint32_t n_blk = 0u;
    for (uint32_t i = 0u; i < N;) {
        b_pos[n_blk] = i;
        if (i + 1u < N && fabs(T[(i + 1u) * N + i]) > eps_t) {
            b_sz[n_blk] = 2u;
            double det_t = T[i * N + i] * T[(i + 1u) * N + i + 1u] -
                           T[i * N + i + 1u] * T[(i + 1u) * N + i];
            double det_s = S[i * N + i] * S[(i + 1u) * N + i + 1u];
            b_stab[n_blk] =
                (fabs(det_s) > eps_s * eps_s &&
                 fabs(det_t) < cutoff * cutoff * fabs(det_s))
                    ? 1
                    : 0;
            i += 2u;
        } else {
            b_sz[n_blk] = 1u;
            double sv = fabs(S[i * N + i]), tv = fabs(T[i * N + i]);
            b_stab[n_blk] = (sv > eps_s && tv < cutoff * sv) ? 1 : 0;
            i += 1u;
        }
        n_blk++;
    }

    uint32_t n_stable = 0u;
    for (uint32_t b = 0u; b < n_blk; b++) {
        if (b_stab[b]) n_stable += b_sz[b];
    }

    // Bubble stable blocks toward index 0
    for (uint32_t pass = 0u; pass < n_blk; pass++) {
        int swapped = 0;
        for (uint32_t b = 0u; b + 1u < n_blk; b++) {
            if (!b_stab[b] && b_stab[b + 1u]) {
                uint32_t k = b_pos[b];
                uint32_t p1 = b_sz[b], p2 = b_sz[b + 1u];
                qz_swap_blocks_d(S, T, Z, Cr, N, ns, k, p1, p2);
                b_sz[b] = p2;
                b_sz[b + 1u] = p1;
                b_pos[b + 1u] = k + p2;
                b_stab[b] = 1;
                b_stab[b + 1u] = 0;
                swapped = 1;
            }
        }
        if (!swapped) break;
    }

    // Stage 4: Blanchard-Kahn check & Klein policy extraction.
    size_t n2 = (size_t)N * N;
    size_t nns = (size_t)N * ns;
    memset(p_out, 0, n2 * sizeof(float));
    memset(q_out, 0, nns * sizeof(float));
    if (irf_out != NULL && irf_h > 0u) {
        memset(irf_out, 0, (size_t)irf_h * nns * sizeof(float));
    }
    if (cov_out != NULL) memset(cov_out, 0, n2 * sizeof(float));
    if (resid_out != NULL) {
        resid_out[0] = 0.0f;
        resid_out[1] = 0.0f;
    }

    if (n_stable != n1) {
        *bk_out = (n_stable > n1) ? (uint32_t)BM_ECON_DSGE_INDETERMINATE
                                  : (uint32_t)BM_ECON_DSGE_EXPLOSIVE;
        return 0u;
    }

    // Factorize Z11 (n1 x n1) with partial pivoting to solve Z11^{-1}.
    double Z11[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double Z11_inv[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    for (uint32_t i = 0u; i < n1; i++) {
        for (uint32_t j = 0u; j < n1; j++) {
            Z11[i * n1 + j] = Z[i * N + j];
            Z11_inv[i * n1 + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint32_t k = 0u; k < n1; k++) {
        uint32_t piv = k;
        double mx = fabs(Z11[k * n1 + k]);
        for (uint32_t r = k + 1u; r < n1; r++) {
            double av = fabs(Z11[r * n1 + k]);
            if (av > mx) {
                mx = av;
                piv = r;
            }
        }
        if (mx < 1e-12) {
            *bk_out = (uint32_t)BM_ECON_DSGE_EXPLOSIVE;
            return 0u;
        }
        if (piv != k) {
            for (uint32_t c = 0u; c < n1; c++) {
                double t = Z11[k * n1 + c];
                Z11[k * n1 + c] = Z11[piv * n1 + c];
                Z11[piv * n1 + c] = t;
                t = Z11_inv[k * n1 + c];
                Z11_inv[k * n1 + c] = Z11_inv[piv * n1 + c];
                Z11_inv[piv * n1 + c] = t;
            }
        }
        double d = Z11[k * n1 + k];
        for (uint32_t c = 0u; c < n1; c++) {
            Z11[k * n1 + c] /= d;
            Z11_inv[k * n1 + c] /= d;
        }
        for (uint32_t r = 0u; r < n1; r++) {
            if (r == k) continue;
            double f = Z11[r * n1 + k];
            if (f == 0.0) continue;
            for (uint32_t c = 0u; c < n1; c++) {
                Z11[r * n1 + c] -= f * Z11[k * n1 + c];
                Z11_inv[r * n1 + c] -= f * Z11_inv[k * n1 + c];
            }
        }
    }

    // Solve S_11^{-1} * T_11 (upper-triangular S_11 back-substitution)
    double SinvT[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    for (uint32_t col = 0u; col < n1; col++) {
        for (int r = (int)n1 - 1; r >= 0; r--) {
            double s = T[(uint32_t)r * N + col];
            for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) {
                s -= S[(uint32_t)r * N + c] * SinvT[c * n1 + col];
            }
            double diag = S[(uint32_t)r * N + (uint32_t)r];
            if (fabs(diag) <= eps_s) {
                *bk_out = (uint32_t)BM_ECON_DSGE_EXPLOSIVE;
                return 0u;
            }
            SinvT[(uint32_t)r * n1 + col] = s / diag;
        }
    }

    // Solve S_11^{-1} * Cr1 (n1 x ns)
    double SinvC[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    for (uint32_t col = 0u; col < ns; col++) {
        for (int r = (int)n1 - 1; r >= 0; r--) {
            double s = Cr[(uint32_t)r * ns + col];
            for (uint32_t c = (uint32_t)r + 1u; c < n1; c++) {
                s -= S[(uint32_t)r * N + c] * SinvC[c * ns + col];
            }
            SinvC[(uint32_t)r * ns + col] =
                s / S[(uint32_t)r * N + (uint32_t)r];
        }
    }

    // P = [Z11; Z21] * SinvT * [Z11^{-1}, 0]  (N x N)
    // Q = [Z11; Z21] * SinvC                  (N x ns)
    // Gx = Z11 * SinvT * Z11^{-1}             (n1 x n1)
    // F  = Z21 * Z11^{-1}                     ((N - n1) x n1)
    double tmp_m[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double P_d[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    double Q_d[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
    memset(P_d, 0, sizeof P_d);
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < n1; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n1; k++) {
                s += Z[i * N + k] * SinvT[k * n1 + j];
            }
            tmp_m[i * n1 + j] = s;
        }
        for (uint32_t j = 0u; j < ns; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n1; k++) {
                s += Z[i * N + k] * SinvC[k * ns + j];
            }
            Q_d[i * ns + j] = s;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < n1; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n1; k++) {
                s += tmp_m[i * n1 + k] * Z11_inv[k * n1 + j];
            }
            P_d[i * N + j] = s;
        }
    }

    *bk_out = (uint32_t)BM_ECON_DSGE_DETERMINATE;
    for (size_t i = 0u; i < n2; i++) {
        float pv = (float)P_d[i];
        if (!isfinite(pv)) return ECON_ST_RANGE;
        p_out[i] = pv;
    }
    for (size_t i = 0u; i < nns; i++) {
        float qv = (float)Q_d[i];
        if (!isfinite(qv)) return ECON_ST_RANGE;
        q_out[i] = qv;
    }

    // Optional IRF: R_0 = Q, R_h = P * R_{h-1}
    if (irf_out != NULL && irf_h > 0u) {
        double cur[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        double nxt[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        memcpy(cur, Q_d, nns * sizeof(double));
        for (uint32_t h = 0u; h < irf_h; h++) {
            float *dst = irf_out + (size_t)h * nns;
            for (size_t i = 0u; i < nns; i++) {
                float rv = (float)cur[i];
                if (!isfinite(rv)) return ECON_ST_RANGE;
                dst[i] = rv;
            }
            if (h + 1u < irf_h) {
                for (uint32_t i = 0u; i < N; i++) {
                    for (uint32_t j = 0u; j < ns; j++) {
                        double s = 0.0;
                        for (uint32_t k = 0u; k < n1; k++) {
                            s += P_d[i * N + k] * cur[k * ns + j];
                        }
                        nxt[i * ns + j] = s;
                    }
                }
                memcpy(cur, nxt, nns * sizeof(double));
            }
        }
    }

    // Optional Unconditional Covariance Sigma via reduced n1 x n1 Smith
    // discrete Lyapunov doubling: Sigma11 = Gx * Sigma11 * Gx^T + Q1 * Q1^T.
    double lyap_res = 0.0;
    if (cov_out != NULL || resid_out != NULL) {
        double X[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        double Ak[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        double W[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        double Ak2[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        for (uint32_t i = 0u; i < n1; i++) {
            for (uint32_t j = 0u; j < n1; j++) {
                Ak[i * n1 + j] = P_d[i * N + j];
                double qqt = 0.0;
                for (uint32_t s = 0u; s < ns; s++) {
                    qqt += Q_d[i * ns + s] * Q_d[j * ns + s];
                }
                X[i * n1 + j] = qqt;
            }
        }
        for (uint32_t it = 0u; it < 28u; it++) {
            // W = Ak * X
            for (uint32_t i = 0u; i < n1; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        s += Ak[i * n1 + k] * X[k * n1 + j];
                    }
                    W[i * n1 + j] = s;
                }
            }
            // X += W * Ak^T (symmetrized)
            for (uint32_t i = 0u; i < n1; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        s += W[i * n1 + k] * Ak[j * n1 + k];
                    }
                    X[i * n1 + j] += s;
                }
            }
            double anorm = 0.0;
            for (uint32_t i = 0u; i < n1; i++) {
                for (uint32_t j = 0u; j < n1; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        s += Ak[i * n1 + k] * Ak[k * n1 + j];
                    }
                    Ak2[i * n1 + j] = s;
                    if (fabs(s) > anorm) anorm = fabs(s);
                }
            }
            memcpy(Ak, Ak2, (size_t)n1 * n1 * sizeof(double));
            if (anorm < 1e-12) break;
        }
        // Full Sigma = H * X * H^T where H = [I_n1; F] = [Z11; Z21] * Z11^{-1}
        double H[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < n1; j++) {
                if (i < n1) {
                    H[i * n1 + j] = (i == j) ? 1.0 : 0.0;
                } else {
                    double s = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        s += Z[i * N + k] * Z11_inv[k * n1 + j];
                    }
                    H[i * n1 + j] = s;
                }
            }
        }
        double HX[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        double Sig[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < n1; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n1; k++) {
                    s += H[i * n1 + k] * X[k * n1 + j];
                }
                HX[i * n1 + j] = s;
            }
        }
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < N; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n1; k++) {
                    s += HX[i * n1 + k] * H[j * n1 + k];
                }
                Sig[i * N + j] = s;
                if (cov_out != NULL) {
                    float cv = (float)s;
                    if (!isfinite(cv)) return ECON_ST_RANGE;
                    cov_out[i * N + j] = cv;
                }
            }
        }

        if (resid_out != NULL) {
            // ||Sigma - P * Sigma * P^T - Q * Q^T||_inf
            double PS[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    double s = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        s += P_d[i * N + k] * Sig[k * N + j];
                    }
                    PS[i * N + j] = s;
                }
            }
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < N; j++) {
                    double pspt = 0.0;
                    for (uint32_t k = 0u; k < n1; k++) {
                        pspt += PS[i * N + k] * P_d[j * N + k];
                    }
                    double qqt = 0.0;
                    for (uint32_t s = 0u; s < ns; s++) {
                        qqt += Q_d[i * ns + s] * Q_d[j * ns + s];
                    }
                    double d = fabs(Sig[i * N + j] - pspt - qqt);
                    if (d > lyap_res) lyap_res = d;
                }
            }
        }
    }

    if (resid_out != NULL) {
        // ||A * P^2 - B * P||_inf
        double P2[BM_ECON_DSGE_MAX_VARS * BM_ECON_DSGE_MAX_VARS];
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < N; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n1; k++) {
                    s += P_d[i * N + k] * P_d[k * N + j];
                }
                P2[i * N + j] = s;
            }
        }
        double re_res = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < N; j++) {
                double ap2 = 0.0, bp = 0.0;
                for (uint32_t k = 0u; k < N; k++) {
                    ap2 += (double)a_in[i * N + k] * P2[k * N + j];
                    bp += (double)b_in[i * N + k] * P_d[k * N + j];
                }
                double d = fabs(ap2 - bp);
                if (d > re_res) re_res = d;
            }
        }
        float re_f = (float)re_res;
        float ly_f = (float)lyap_res;
        if (!isfinite(re_f) || !isfinite(ly_f)) return ECON_ST_RANGE;
        resid_out[0] = re_f;
        resid_out[1] = ly_f;
    }
    return 0u;
}

typedef struct dsge_job {
    const float *a_in;
    const float *b_in;
    const float *c_in;
    float *p_out;
    float *q_out;
    uint32_t *bk_out;
    float *irf_out;
    float *cov_out;
    float *resid_out;
    const bm_econ_dsge_qz_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t det_count;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
} dsge_job;

static void dsge_worker(void *ctx, uint32_t tid)
{
    dsge_job *job = (dsge_job *)ctx;
    const bm_econ_dsge_qz_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t N = p->n_vars, n1 = p->n_predet, ns = p->n_shocks;
    uint32_t irf_h = p->irf_horizon;
    size_t n2 = (size_t)N * N;
    size_t nns = (size_t)N * ns;
    double cutoff = p->qz_cutoff == 0.0f ? 1.0 : (double)p->qz_cutoff;

    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        local_st |= neon_check_finite_arr(job->a_in + (size_t)b * n2, n2);
        local_st |= neon_check_finite_arr(job->b_in + (size_t)b * n2, n2);
        local_st |= neon_check_finite_arr(job->c_in + (size_t)b * nns, nns);
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    uint32_t det = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        float *po = job->p_out + (size_t)b * n2;
        float *qo = job->q_out + (size_t)b * nns;
        uint32_t *bko = job->bk_out + b;
        float *irfo =
            (job->irf_out != NULL && irf_h > 0u)
                ? job->irf_out + (size_t)b * irf_h * nns
                : NULL;
        float *covo = job->cov_out != NULL ? job->cov_out + (size_t)b * n2 : NULL;
        float *reso =
            job->resid_out != NULL ? job->resid_out + (size_t)b * 2u : NULL;

        uint32_t est = dsge_qz_solve_single(
            job->a_in + (size_t)b * n2, job->b_in + (size_t)b * n2,
            job->c_in + (size_t)b * nns, N, n1, ns, irf_h, cutoff, po, qo, bko,
            irfo, covo, reso);
        if (est != 0u) {
            st_or_atomic(&job->status, est);
            break;
        }
        if (*bko == (uint32_t)BM_ECON_DSGE_DETERMINATE) det++;
        if (job->want_stats) {
            for (size_t i = 0u; i < n2; i++) {
                double vv = (double)po[i];
                tot += vv;
                double av = fabs(vv);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, vv);
            }
        }
    }
    atomic_fetch_add_explicit(&job->det_count, det, memory_order_relaxed);
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
}

ECON_HIDDEN bm_status bm_econ_cpu_dsge_qz_range(
    const float *a_in, const float *b_in, const float *c_in, float *p_out,
    float *q_out, uint32_t *bk_status_out, float *irf_out, float *cov_out,
    float *resid_out, const bm_econ_dsge_qz_params *params, uint32_t b0,
    uint32_t b1, uint32_t *det_out, double *tot_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    dsge_job job;
    memset(&job, 0, sizeof job);
    job.a_in = a_in;
    job.b_in = b_in;
    job.c_in = c_in;
    job.p_out = p_out;
    job.q_out = q_out;
    job.bk_out = bk_status_out;
    job.irf_out = irf_out;
    job.cov_out = cov_out;
    job.resid_out = resid_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, 0u);
    atomic_init(&job.det_count, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) dsge_worker(&job, 0u);
    else bm_sme_pool_run(dsge_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (det_out != NULL) {
        *det_out = atomic_load_explicit(&job.det_count, memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
        }
        *tot_out = tot;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_dsge_qz_f32(
    const float *a_in, const float *b_in, const float *c_in, float *p_out,
    float *q_out, uint32_t *bk_status_out, float *irf_out, float *cov_out,
    float *resid_out, const bm_econ_dsge_qz_params *params,
    bm_econ_info *info)
{
    bm_status st = bm_econ_dsge_qz_params_check(params);
    if (st != BM_OK) return st;
    if (a_in == NULL || b_in == NULL || c_in == NULL || p_out == NULL ||
        q_out == NULL || bk_status_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_vars, ns = params->n_shocks;
    uint32_t H = params->irf_horizon;
    size_t bn2 = (size_t)B * N * N;
    size_t bnns = (size_t)B * N * ns;
    const econ_ptr_range outs[] = {
        {p_out, bn2 * sizeof(float)},
        {q_out, bnns * sizeof(float)},
        {bk_status_out, (size_t)B * sizeof(uint32_t)},
        {irf_out, (irf_out != NULL && H > 0u) ? bnns * H * sizeof(float) : 0u},
        {cov_out, cov_out != NULL ? bn2 * sizeof(float) : 0u},
        {resid_out, resid_out != NULL ? (size_t)B * 2u * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {a_in, bn2 * sizeof(float)},
        {b_in, bn2 * sizeof(float)},
        {c_in, bnns * sizeof(float)},
    };
    if (check_ptr_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    uint32_t det = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_dsge_qz_range(
        a_in, b_in, c_in, p_out, q_out, bk_status_out, irf_out, cov_out,
        resid_out, params, 0u, B, info != NULL ? &det : NULL,
        info != NULL ? &tot : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->aux_count = det;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / (double)bn2);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Continuous-Time Achdou-Moll Mean-Field Game (HJB + Adjoint KFE)
// ---------------------------------------------------------------------------

// Invert small nz x nz matrix A into A_inv via partial-pivoting Gauss-Jordan
// (nz <= BM_ECON_MFG_MAX_Z = 16). Returns 1 on success.
static int inv_small_d(double *A, double *A_inv, uint32_t nz)
{
    for (uint32_t i = 0u; i < nz; i++) {
        for (uint32_t j = 0u; j < nz; j++) {
            A_inv[i * nz + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint32_t k = 0u; k < nz; k++) {
        uint32_t piv = k;
        double mx = fabs(A[k * nz + k]);
        for (uint32_t r = k + 1u; r < nz; r++) {
            double av = fabs(A[r * nz + k]);
            if (av > mx) {
                mx = av;
                piv = r;
            }
        }
        if (!(mx > 1e-30) || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = 0u; c < nz; c++) {
                double t = A[k * nz + c];
                A[k * nz + c] = A[piv * nz + c];
                A[piv * nz + c] = t;
                t = A_inv[k * nz + c];
                A_inv[k * nz + c] = A_inv[piv * nz + c];
                A_inv[piv * nz + c] = t;
            }
        }
        double d = A[k * nz + k];
        for (uint32_t c = 0u; c < nz; c++) {
            A[k * nz + c] /= d;
            A_inv[k * nz + c] /= d;
        }
        for (uint32_t r = 0u; r < nz; r++) {
            if (r == k) continue;
            double f = A[r * nz + k];
            if (f == 0.0) continue;
            for (uint32_t c = 0u; c < nz; c++) {
                A[r * nz + c] -= f * A[k * nz + c];
                A_inv[r * nz + c] -= f * A_inv[k * nz + c];
            }
        }
    }
    return 1;
}

// Exact block-tridiagonal Thomas solver where sub-diagonal L_i and
// super-diagonal U_i are DIAGONAL nz x nz matrices and diagonal blocks are
// diag(d_i) + C_mat (where C_mat = -Lambda for HJB, or -dt*Lambda^T for KFE).
// Solves: L_i * x_{i-1} + (diag(d_i) + C_mat) * x_i + U_i * x_{i+1} = rhs_i
// for i = 0 .. na - 1. Workspace W_blk has size na * nz * nz, y_vec has na*nz.
static int block_tridiag_diag_off_solve(
    uint32_t na, uint32_t nz, const double *L_diag, const double *D_diag,
    const double *U_diag, const double *C_mat, const double *rhs, double *x_out,
    double *W_blk, double *y_vec)
{
    double Dp[BM_ECON_MFG_MAX_Z * BM_ECON_MFG_MAX_Z];
    double Dinv[BM_ECON_MFG_MAX_Z * BM_ECON_MFG_MAX_Z];
    double r_mod[BM_ECON_MFG_MAX_Z];
    size_t nz2 = (size_t)nz * nz;

    for (uint32_t i = 0u; i < na; i++) {
        // Build Dp = diag(D_diag[i]) + C_mat - diag(L_diag[i]) * W_{i-1}
        for (uint32_t r = 0u; r < nz; r++) {
            double lv = (i > 0u) ? L_diag[(size_t)i * nz + r] : 0.0;
            const double *wp =
                (i > 0u) ? W_blk + (size_t)(i - 1u) * nz2 + (size_t)r * nz
                         : NULL;
            for (uint32_t c = 0u; c < nz; c++) {
                double v = C_mat[(size_t)r * nz + c];
                if (r == c) v += D_diag[(size_t)i * nz + r];
                if (i > 0u) v -= lv * wp[c];
                Dp[(size_t)r * nz + c] = v;
            }
            double rv = rhs[(size_t)i * nz + r];
            if (i > 0u) rv -= lv * y_vec[(size_t)(i - 1u) * nz + r];
            r_mod[r] = rv;
        }
        if (!inv_small_d(Dp, Dinv, nz)) return 0;

        // y_i = Dinv * r_mod
        double *yi = y_vec + (size_t)i * nz;
        for (uint32_t r = 0u; r < nz; r++) {
            double s = 0.0;
            for (uint32_t c = 0u; c < nz; c++) {
                s += Dinv[(size_t)r * nz + c] * r_mod[c];
            }
            yi[r] = s;
        }
        // W_i = Dinv * diag(U_diag[i]) (column scaling)
        if (i + 1u < na) {
            double *wi = W_blk + (size_t)i * nz2;
            const double *ui = U_diag + (size_t)i * nz;
            for (uint32_t r = 0u; r < nz; r++) {
                for (uint32_t c = 0u; c < nz; c++) {
                    wi[(size_t)r * nz + c] = Dinv[(size_t)r * nz + c] * ui[c];
                }
            }
        }
    }

    // Back substitution: x_{na-1} = y_{na-1}; x_i = y_i - W_i * x_{i+1}
    memcpy(x_out + (size_t)(na - 1u) * nz, y_vec + (size_t)(na - 1u) * nz,
           (size_t)nz * sizeof(double));
    for (int i = (int)na - 2; i >= 0; i--) {
        const double *wi = W_blk + (size_t)i * nz2;
        const double *yi = y_vec + (size_t)i * nz;
        const double *xn = x_out + (size_t)(i + 1) * nz;
        double *xi = x_out + (size_t)i * nz;
        for (uint32_t r = 0u; r < nz; r++) {
            double s = yi[r];
            for (uint32_t c = 0u; c < nz; c++) {
                s -= wi[(size_t)r * nz + c] * xn[c];
            }
            xi[r] = s;
        }
    }
    return 1;
}

typedef struct mfg_job {
    const float *a_grid;
    const float *z_grid;
    const float *lam;
    const float *ep;
    const float *v_init;
    float *v_out;
    float *c_out;
    float *g_out;
    float *s_out;
    float *resid_out;
    const bm_econ_mfg_hjb_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t max_iters_used;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
    double aux_parts[BM_SME_MAX_THREADS];
} mfg_job;

static void mfg_build_upwind(
    const float *a_grid, const float *zg, double r, double w, double gamma,
    uint32_t na, uint32_t nz, const double *v_az, double *l_az, double *u_az,
    double *c_az, double *s_az, double *util_az)
{
    double inv_g = 1.0 / gamma;
    for (uint32_t i = 0u; i < na; i++) {
        double ai = (double)a_grid[i];
        double daf = (i + 1u < na) ? ((double)a_grid[i + 1u] - ai) : 1.0;
        double dab = (i > 0u) ? (ai - (double)a_grid[i - 1u]) : 1.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            size_t idx = (size_t)i * nz + iz;
            double inc = r * ai + w * (double)zg[iz];
            double c0 = inc > 1e-12 ? inc : 1e-12;
            double mu0 = pow(c0, -gamma);
            double dvf =
                (i + 1u < na) ? (v_az[(size_t)(i + 1u) * nz + iz] - v_az[idx]) /
                                    daf
                              : mu0;
            double dvb =
                (i > 0u) ? (v_az[idx] - v_az[(size_t)(i - 1u) * nz + iz]) / dab
                         : mu0;

            double cf = pow(dvf > 1e-12 ? dvf : 1e-12, -inv_g);
            double cb = pow(dvb > 1e-12 ? dvb : 1e-12, -inv_g);
            double sf = (i + 1u < na) ? (inc - cf) : 0.0;
            double sb = (i > 0u) ? (inc - cb) : 0.0;

            int use_f = (sf > 0.0);
            int use_b = (sb < 0.0);
            if (use_f && use_b) {
                double hf = crra_util_d(cf, gamma) + dvf * sf;
                double hb = crra_util_d(cb, gamma) + dvb * sb;
                if (hf >= hb) use_b = 0;
                else use_f = 0;
            }
            double c_sel, s_sel, lp = 0.0, up = 0.0;
            if (use_f) {
                c_sel = cf;
                s_sel = sf;
                up = sf / daf;
            } else if (use_b) {
                c_sel = cb;
                s_sel = sb;
                lp = (-sb) / dab;
            } else {
                c_sel = c0;
                s_sel = 0.0;
            }
            l_az[idx] = lp;
            u_az[idx] = up;
            c_az[idx] = c_sel;
            s_az[idx] = s_sel;
            util_az[idx] = crra_util_d(c_sel, gamma);
        }
    }
}

static void mfg_worker(void *ctx, uint32_t tid)
{
    mfg_job *job = (mfg_job *)ctx;
    const bm_econ_mfg_hjb_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t na = p->n_a, nz = p->n_z;
    size_t nza = (size_t)na * nz;
    int shared_mk = (p->flags & BM_ECON_MFG_FLAG_SHARED_MARKOV) != 0u;
    int fixed_it = (p->flags & BM_ECON_MFG_FLAG_FIXED_ITERS) != 0u;
    uint32_t max_kfe = p->max_kfe_iters == 0u ? 200u : p->max_kfe_iters;
    double dt_hjb = p->dt_hjb == 0.0f ? 100.0 : (double)p->dt_hjb;
    double dt_kfe = p->dt_kfe == 0.0f ? 50.0 : (double)p->dt_kfe;
    double tol_hjb = p->tol_hjb == 0.0f ? 1e-6 : (double)p->tol_hjb;
    double tol_kfe = p->tol_kfe == 0.0f ? 1e-6 : (double)p->tol_kfe;
    double a_min = (double)job->a_grid[0];

    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        const float *ep = job->ep + (size_t)b * 4u;
        for (uint32_t m = 0u; m < 4u; m++) {
            if (!isfinite(ep[m])) local_st |= ECON_ST_NONFINITE;
        }
        if ((local_st & ECON_ST_NONFINITE) == 0u) {
            if (!(ep[0] > 0.0f) || !(ep[1] > 0.0f) || !(ep[3] > 0.0f)) {
                local_st |= ECON_ST_RANGE;
            }
        }
        if (!shared_mk) {
            local_st |= validate_pos_arr(job->z_grid + (size_t)b * nz, nz);
            local_st |=
                validate_generator_mat(job->lam + (size_t)b * nz * nz, nz);
        }
        if (job->v_init != NULL) {
            local_st |= neon_check_finite_arr(job->v_init + (size_t)b * nza,
                                              nza);
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    // Internal [i][z] layout matches block-tridiagonal Thomas contiguously.
    double *v_az = (double *)malloc(nza * sizeof(double));
    double *v_nxt = (double *)malloc(nza * sizeof(double));
    double *l_az = (double *)malloc(nza * sizeof(double));
    double *u_az = (double *)malloc(nza * sizeof(double));
    double *c_az = (double *)malloc(nza * sizeof(double));
    double *s_az = (double *)malloc(nza * sizeof(double));
    double *util_az = (double *)malloc(nza * sizeof(double));
    double *L_d = (double *)malloc(nza * sizeof(double));
    double *D_d = (double *)malloc(nza * sizeof(double));
    double *U_d = (double *)malloc(nza * sizeof(double));
    double *rhs = (double *)malloc(nza * sizeof(double));
    double *W_blk = (double *)malloc((size_t)na * nz * nz * sizeof(double));
    double *y_vec = (double *)malloc(nza * sizeof(double));
    double *g_az = (double *)malloc(nza * sizeof(double));
    double *g_nxt = (double *)malloc(nza * sizeof(double));
    if (v_az == NULL || v_nxt == NULL || l_az == NULL || u_az == NULL ||
        c_az == NULL || s_az == NULL || util_az == NULL || L_d == NULL ||
        D_d == NULL || U_d == NULL || rhs == NULL || W_blk == NULL ||
        y_vec == NULL || g_az == NULL || g_nxt == NULL) {
        free(v_az);
        free(v_nxt);
        free(l_az);
        free(u_az);
        free(c_az);
        free(s_az);
        free(util_az);
        free(L_d);
        free(D_d);
        free(U_d);
        free(rhs);
        free(W_blk);
        free(y_vec);
        free(g_az);
        free(g_nxt);
        st_or_atomic(&job->status, ECON_ST_MEMORY);
        return;
    }

    uint32_t max_it = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, aux_max = 0.0;

    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        const float *ep = job->ep + (size_t)b * 4u;
        const float *zg = shared_mk ? job->z_grid : job->z_grid + (size_t)b * nz;
        const float *lm = shared_mk ? job->lam : job->lam + (size_t)b * nz * nz;
        double rho = (double)ep[0], gamma = (double)ep[1], r = (double)ep[2],
               w = (double)ep[3];

        // Check borrowing-limit feasibility r * a_min + w * z > 0.
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double inc0 = r * a_min + w * (double)zg[iz];
            if (!isfinite(inc0) || !(inc0 > 0.0)) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
        }

        // Exact zero-row-sum projection of Lambda in double so 1^T A^T = 0
        // holds to machine precision.
        double C_hjb[BM_ECON_MFG_MAX_Z * BM_ECON_MFG_MAX_Z];
        double C_kfe[BM_ECON_MFG_MAX_Z * BM_ECON_MFG_MAX_Z];
        double L_ex[BM_ECON_MFG_MAX_Z * BM_ECON_MFG_MAX_Z];
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double off_s = 0.0;
            for (uint32_t zp = 0u; zp < nz; zp++) {
                if (zp == iz) continue;
                double v = (double)lm[(size_t)iz * nz + zp];
                L_ex[(size_t)iz * nz + zp] = v;
                off_s += v;
            }
            L_ex[(size_t)iz * nz + iz] = -off_s;
        }
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t zp = 0u; zp < nz; zp++) {
                C_hjb[(size_t)iz * nz + zp] = -L_ex[(size_t)iz * nz + zp];
                C_kfe[(size_t)iz * nz + zp] =
                    -dt_kfe * L_ex[(size_t)zp * nz + iz];
            }
        }

        // Initialize v_az[i][z]
        if (job->v_init != NULL) {
            const float *vi = job->v_init + (size_t)b * nza;
            for (uint32_t iz = 0u; iz < nz; iz++) {
                for (uint32_t i = 0u; i < na; i++) {
                    v_az[(size_t)i * nz + iz] = (double)vi[(size_t)iz * na + i];
                }
            }
        } else {
            for (uint32_t i = 0u; i < na; i++) {
                double ai = (double)job->a_grid[i];
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    double inc = r * ai + w * (double)zg[iz];
                    if (inc < 1e-12) inc = 1e-12;
                    v_az[(size_t)i * nz + iz] = crra_util_d(inc, gamma) / rho;
                }
            }
        }

        double inv_dt = 1.0 / dt_hjb;
        if (!isfinite(inv_dt) || !(inv_dt > 0.0) || !isfinite(1.0f / (float)gamma)) {
            st_or_atomic(&job->status, ECON_ST_RANGE);
            goto next_b;
        }
        for (size_t idx = 0u; idx < nza; idx++) {
            if (!isfinite(v_az[idx]) || !isfinite((float)v_az[idx])) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
        }
        double hjb_res = 0.0;
        uint32_t it_used = 0u;
        for (uint32_t it = 0u; it < p->max_hjb_iters; it++) {
            it_used = it + 1u;
            mfg_build_upwind(job->a_grid, zg, r, w, gamma, na, nz, v_az, l_az,
                             u_az, c_az, s_az, util_az);

            // Build implicit HJB block-tridiagonal system:
            // ((rho + 1/dt) I - A) v^{n+1} = u(c^n) + (1/dt) v^n
            for (uint32_t i = 0u; i < na; i++) {
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    size_t idx = (size_t)i * nz + iz;
                    L_d[idx] = -l_az[idx];
                    U_d[idx] = -u_az[idx];
                    D_d[idx] = rho + inv_dt + l_az[idx] + u_az[idx];
                    rhs[idx] = util_az[idx] + inv_dt * v_az[idx];
                }
            }
            if (!block_tridiag_diag_off_solve(na, nz, L_d, D_d, U_d, C_hjb, rhs,
                                              v_nxt, W_blk, y_vec)) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
            double max_dv = 0.0;
            for (size_t idx = 0u; idx < nza; idx++) {
                if (!isfinite(v_nxt[idx])) {
                    st_or_atomic(&job->status, ECON_ST_RANGE);
                    goto next_b;
                }
                double dv = fabs(v_nxt[idx] - v_az[idx]) /
                            (1.0 + fabs(v_az[idx]));
                if (dv > max_dv) max_dv = dv;
                v_az[idx] = v_nxt[idx];
            }
            if (!fixed_it && max_dv <= tol_hjb) break;
        }
        if (it_used > max_it) max_it = it_used;

        // Rebuild exact upwind generator at converged v and compute exact HJB
        // residual ||rho*v - u(c) - A*v||_inf.
        mfg_build_upwind(job->a_grid, zg, r, w, gamma, na, nz, v_az, l_az, u_az,
                         c_az, s_az, util_az);
        hjb_res = 0.0;
        for (uint32_t i = 0u; i < na; i++) {
            for (uint32_t iz = 0u; iz < nz; iz++) {
                size_t idx = (size_t)i * nz + iz;
                double av = -(l_az[idx] + u_az[idx]) * v_az[idx];
                if (i > 0u) av += l_az[idx] * v_az[(size_t)(i - 1u) * nz + iz];
                if (i + 1u < na) {
                    av += u_az[idx] * v_az[(size_t)(i + 1u) * nz + iz];
                }
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    av += L_ex[(size_t)iz * nz + zp] *
                          v_az[(size_t)i * nz + zp];
                }
                double res = fabs(rho * v_az[idx] - util_az[idx] - av) /
                             (1.0 + fabs(util_az[idx]));
                if (res > hjb_res) hjb_res = res;
            }
        }

        // Exact Discrete Adjoint KFE: (I - dt_kfe * A^T) g^{k+1} = g^k.
        // Note A^T row (i, iz) receives:
        //   +u_{i-1, iz} from (i-1, iz)  => L_kfe[i, iz] = -dt_kfe * u_{i-1, iz}
        //   +l_{i+1, iz} from (i+1, iz)  => U_kfe[i, iz] = -dt_kfe * l_{i+1, iz}
        //   -(l_{i, iz} + u_{i, iz}) on diag => D_kfe = 1 + dt_kfe * (l + u)
        //   +Lambda^T off-diagonal       => C_kfe = -dt_kfe * Lambda^T.
        for (uint32_t i = 0u; i < na; i++) {
            for (uint32_t iz = 0u; iz < nz; iz++) {
                size_t idx = (size_t)i * nz + iz;
                L_d[idx] =
                    (i > 0u) ? -dt_kfe * u_az[(size_t)(i - 1u) * nz + iz] : 0.0;
                U_d[idx] = (i + 1u < na)
                               ? -dt_kfe * l_az[(size_t)(i + 1u) * nz + iz]
                               : 0.0;
                D_d[idx] = 1.0 + dt_kfe * (l_az[idx] + u_az[idx]);
                g_az[idx] = 1.0 / (double)nza;
            }
        }

        double kfe_l1 = 0.0;
        for (uint32_t kit = 0u; kit < max_kfe; kit++) {
            if (!block_tridiag_diag_off_solve(na, nz, L_d, D_d, U_d, C_kfe,
                                              g_az, g_nxt, W_blk, y_vec)) {
                st_or_atomic(&job->status, ECON_ST_RANGE);
                goto next_b;
            }
            double sum = 0.0, l1_step = 0.0;
            for (size_t idx = 0u; idx < nza; idx++) {
                double gv = g_nxt[idx];
                if (!isfinite(gv)) {
                    st_or_atomic(&job->status, ECON_ST_RANGE);
                    goto next_b;
                }
                if (gv < 0.0) gv = 0.0;
                sum += gv;
                g_nxt[idx] = gv;
            }
            double inv_s = sum > 0.0 ? 1.0 / sum : (1.0 / (double)nza);
            for (size_t idx = 0u; idx < nza; idx++) {
                double gv = g_nxt[idx] * inv_s;
                l1_step += fabs(gv - g_az[idx]);
                g_az[idx] = gv;
            }
            if (!fixed_it && l1_step <= tol_kfe * 0.25) break;
        }

        // Exact discrete adjoint KFE residual ||A^T g||_1 and aggregate wealth
        kfe_l1 = 0.0;
        double k_agg = 0.0;
        for (uint32_t i = 0u; i < na; i++) {
            double ai = (double)job->a_grid[i];
            for (uint32_t iz = 0u; iz < nz; iz++) {
                size_t idx = (size_t)i * nz + iz;
                double atg = -(l_az[idx] + u_az[idx]) * g_az[idx];
                if (i > 0u) {
                    atg += u_az[(size_t)(i - 1u) * nz + iz] *
                           g_az[(size_t)(i - 1u) * nz + iz];
                }
                if (i + 1u < na) {
                    atg += l_az[(size_t)(i + 1u) * nz + iz] *
                           g_az[(size_t)(i + 1u) * nz + iz];
                }
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    atg += L_ex[(size_t)zp * nz + iz] *
                           g_az[(size_t)i * nz + zp];
                }
                kfe_l1 += fabs(atg);
                k_agg += ai * g_az[idx];
            }
        }

        // Write outputs in public [b][z][i] layout (reject any FP32 overflow)
        float *vo = job->v_out + (size_t)b * nza;
        float *co = job->c_out + (size_t)b * nza;
        float *go = job->g_out + (size_t)b * nza;
        float *so = job->s_out != NULL ? job->s_out + (size_t)b * nza : NULL;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t i = 0u; i < na; i++) {
                size_t src_i = (size_t)i * nz + iz;
                size_t dst_i = (size_t)iz * na + i;
                float vf = (float)v_az[src_i];
                float cf = (float)c_az[src_i];
                float gf = (float)g_az[src_i];
                float sf = (float)s_az[src_i];
                if (!isfinite(vf) || !isfinite(cf) || !isfinite(gf) ||
                    (so != NULL && !isfinite(sf))) {
                    st_or_atomic(&job->status, ECON_ST_RANGE);
                    goto next_b;
                }
                vo[dst_i] = vf;
                co[dst_i] = cf;
                go[dst_i] = gf;
                if (so != NULL) so[dst_i] = sf;
                if (job->want_stats) {
                    double vv = v_az[src_i];
                    tot += vv;
                    double av = fabs(vv);
                    if (av > pk) pk = av;
                    ssq_add_d(&sc, &ss, vv);
                }
            }
        }
        if (!isfinite((float)hjb_res) || !isfinite((float)kfe_l1) ||
            !isfinite((float)k_agg)) {
            st_or_atomic(&job->status, ECON_ST_RANGE);
            goto next_b;
        }
        if (job->resid_out != NULL) {
            job->resid_out[(size_t)b * 3u] = (float)hjb_res;
            job->resid_out[(size_t)b * 3u + 1u] = (float)kfe_l1;
            job->resid_out[(size_t)b * 3u + 2u] = (float)k_agg;
        }
        if (job->want_stats && kfe_l1 > aux_max) aux_max = kfe_l1;
    next_b:;
    }

    uint32_t prev =
        atomic_load_explicit(&job->max_iters_used, memory_order_relaxed);
    while (max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &job->max_iters_used, &prev, max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
    job->aux_parts[tid] = aux_max;

    free(v_az);
    free(v_nxt);
    free(l_az);
    free(u_az);
    free(c_az);
    free(s_az);
    free(util_az);
    free(L_d);
    free(D_d);
    free(U_d);
    free(rhs);
    free(W_blk);
    free(y_vec);
    free(g_az);
    free(g_nxt);
}

ECON_HIDDEN bm_status bm_econ_cpu_mfg_hjb_range(
    const float *a_grid_in, const float *z_grid_in, const float *lambda_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *c_out, float *g_out, float *s_out, float *resid_out,
    const bm_econ_mfg_hjb_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    uint32_t st = validate_strict_grid(a_grid_in, params->n_a, 0);
    if ((params->flags & BM_ECON_MFG_FLAG_SHARED_MARKOV) != 0u) {
        st |= validate_pos_arr(z_grid_in, params->n_z);
        st |= validate_generator_mat(lambda_in, params->n_z);
    }
    if ((st & ECON_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    mfg_job job;
    memset(&job, 0, sizeof job);
    job.a_grid = a_grid_in;
    job.z_grid = z_grid_in;
    job.lam = lambda_in;
    job.ep = econ_params_in;
    job.v_init = v_init_in;
    job.v_out = v_out;
    job.c_out = c_out;
    job.g_out = g_out;
    job.s_out = s_out;
    job.resid_out = resid_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, st);
    atomic_init(&job.max_iters_used, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) mfg_worker(&job, 0u);
    else bm_sme_pool_run(mfg_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (iters_out != NULL) {
        *iters_out = atomic_load_explicit(&job.max_iters_used,
                                          memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, am = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
            if (job.aux_parts[t] > am) am = job.aux_parts[t];
        }
        *tot_out = tot;
        *aux_out = am;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_mfg_hjb_f32(
    const float *a_grid_in, const float *z_grid_in, const float *lambda_in,
    const float *econ_params_in, const float *v_init_in, float *v_out,
    float *c_out, float *g_out, float *s_out, float *resid_out,
    const bm_econ_mfg_hjb_params *params, bm_econ_info *info)
{
    bm_status st = bm_econ_mfg_hjb_params_check(params);
    if (st != BM_OK) return st;
    if (a_grid_in == NULL || z_grid_in == NULL || lambda_in == NULL ||
        econ_params_in == NULL || v_out == NULL || c_out == NULL ||
        g_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, na = params->n_a, nz = params->n_z;
    int shared_mk = (params->flags & BM_ECON_MFG_FLAG_SHARED_MARKOV) != 0u;
    size_t bza = (size_t)B * nz * na;
    const econ_ptr_range outs[] = {
        {v_out, bza * sizeof(float)},
        {c_out, bza * sizeof(float)},
        {g_out, bza * sizeof(float)},
        {s_out, s_out != NULL ? bza * sizeof(float) : 0u},
        {resid_out, resid_out != NULL ? (size_t)B * 3u * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {a_grid_in, (size_t)na * sizeof(float)},
        {z_grid_in, (shared_mk ? (size_t)nz : (size_t)B * nz) * sizeof(float)},
        {lambda_in, (shared_mk ? (size_t)nz * nz : (size_t)B * nz * nz) *
                        sizeof(float)},
        {econ_params_in, (size_t)B * 4u * sizeof(float)},
        {v_init_in, v_init_in != NULL ? bza * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    uint32_t iters = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_mfg_hjb_range(
        a_grid_in, z_grid_in, lambda_in, econ_params_in, v_init_in, v_out,
        c_out, g_out, s_out, resid_out, params, 0u, B,
        info != NULL ? &iters : NULL, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = sc * sqrt(ss / (double)bza);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Walrasian Arrow-Debreu Pure-Exchange Homotopy-Newton Solver
// ---------------------------------------------------------------------------

// Dense Gaussian elimination with partial pivoting for m x m linear system
// (m = N - 1 <= 127). Overwrites A and rhs with solution in rhs.
static int solve_lu_d(double *A, double *rhs, uint32_t m)
{
    for (uint32_t k = 0u; k < m; k++) {
        uint32_t piv = k;
        double mx = fabs(A[(size_t)k * m + k]);
        for (uint32_t r = k + 1u; r < m; r++) {
            double av = fabs(A[(size_t)r * m + k]);
            if (av > mx) {
                mx = av;
                piv = r;
            }
        }
        if (!(mx > 1e-14) || !isfinite(mx)) return 0;
        if (piv != k) {
            for (uint32_t c = k; c < m; c++) {
                double t = A[(size_t)k * m + c];
                A[(size_t)k * m + c] = A[(size_t)piv * m + c];
                A[(size_t)piv * m + c] = t;
            }
            double tr = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tr;
        }
        double d = A[(size_t)k * m + k];
        for (uint32_t r = k + 1u; r < m; r++) {
            double f = A[(size_t)r * m + k] / d;
            A[(size_t)r * m + k] = 0.0;
            double *rr = A + (size_t)r * m;
            const double *rk = A + (size_t)k * m;
            for (uint32_t c = k + 1u; c < m; c++) rr[c] -= f * rk[c];
            rhs[r] -= f * rhs[k];
        }
    }
    for (int k = (int)m - 1; k >= 0; k--) {
        double s = rhs[k];
        const double *rk = A + (size_t)k * m;
        for (uint32_t c = (uint32_t)k + 1u; c < m; c++) s -= rk[c] * rhs[c];
        rhs[k] = s / rk[k];
    }
    return 1;
}

// Evaluate simplex prices p(q), expenditure excess demand G_j = p_j * Z_j,
// physical excess demand Z_j, and optional exact analytical Jacobian
// J_{j,k} = dG_j / dq_k (for j, k < N - 1).
static void walras_eval(
    const float *alpha_b, const float *endow_b, const float *sigma_b,
    const double *E_agg, uint32_t N, uint32_t H, const double *q, double *p_out,
    double *G_out, double *Z_out, double *J_red_out)
{
    uint32_t m = N - 1u;
    double qmax = q[0];
    for (uint32_t j = 1u; j < N; j++) {
        if (q[j] > qmax) qmax = q[j];
    }
    double psum = 0.0;
    for (uint32_t j = 0u; j < N; j++) {
        p_out[j] = exp(q[j] - qmax);
        psum += p_out[j];
    }
    double inv_ps = 1.0 / psum;
    for (uint32_t j = 0u; j < N; j++) p_out[j] *= inv_ps;

    for (uint32_t j = 0u; j < N; j++) G_out[j] = -p_out[j] * E_agg[j];
    if (J_red_out != NULL) {
        memset(J_red_out, 0, (size_t)m * m * sizeof(double));
        for (uint32_t j = 0u; j < m; j++) {
            J_red_out[(size_t)j * m + j] = -p_out[j] * E_agg[j];
        }
    }

    double sh[BM_ECON_WALRAS_MAX_GOODS];
    double pe[BM_ECON_WALRAS_MAX_GOODS];
    double lgt[BM_ECON_WALRAS_MAX_GOODS];

    for (uint32_t h = 0u; h < H; h++) {
        const float *ah = alpha_b + (size_t)h * N;
        const float *eh = endow_b + (size_t)h * N;
        double sig = (double)sigma_b[h];
        double oms = 1.0 - sig;

        double mh = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            double v = p_out[j] * (double)eh[j];
            pe[j] = v;
            mh += v;
        }
        // Log-space shifted expenditure shares s_{h,j}
        if (fabs(oms) < 1e-5) {
            double asum = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                sh[j] = (double)ah[j];
                asum += sh[j];
            }
            double inv_a = 1.0 / asum;
            for (uint32_t j = 0u; j < N; j++) sh[j] *= inv_a;
        } else {
            double lmax = -INFINITY;
            for (uint32_t j = 0u; j < N; j++) {
                double a = (double)ah[j];
                if (a > 0.0) {
                    double t = log(a) + oms * q[j];
                    lgt[j] = t;
                    if (t > lmax) lmax = t;
                } else {
                    lgt[j] = -INFINITY;
                }
            }
            double wsum = 0.0;
            if (isfinite(lmax)) {
                for (uint32_t j = 0u; j < N; j++) {
                    double w = isfinite(lgt[j]) ? exp(lgt[j] - lmax) : 0.0;
                    sh[j] = w;
                    wsum += w;
                }
            }
            double inv_w = (wsum > 0.0 && isfinite(wsum)) ? (1.0 / wsum) : NAN;
            for (uint32_t j = 0u; j < N; j++) sh[j] *= inv_w;
        }

        for (uint32_t j = 0u; j < N; j++) G_out[j] += sh[j] * mh;

        if (J_red_out != NULL) {
            double c_om = oms * mh;
            for (uint32_t j = 0u; j < m; j++) {
                double sj = sh[j];
                if (sj == 0.0) continue;
                double *jr = J_red_out + (size_t)j * m;
                double sj_com = c_om * sj;
                jr[j] += sj_com;
                for (uint32_t k = 0u; k < m; k++) {
                    jr[k] += sj * pe[k] - sj_com * sh[k];
                }
            }
        }
    }

    if (Z_out != NULL) {
        for (uint32_t j = 0u; j < N; j++) {
            Z_out[j] = (p_out[j] > 0.0) ? (G_out[j] / p_out[j]) : NAN;
        }
    }
}

typedef struct walras_job {
    const float *alpha_in;
    const float *endow_in;
    const float *sigma_in;
    const float *p_init_in;
    float *p_out;
    float *z_out;
    float *stats_out;
    const bm_econ_walras_params *params;
    uint32_t b0, b1, parts;
    int want_stats;
    _Atomic uint32_t status;
    _Atomic uint32_t max_iters_used;
    double tot_parts[BM_SME_MAX_THREADS];
    double sc_parts[BM_SME_MAX_THREADS];
    double ss_parts[BM_SME_MAX_THREADS];
    double pk_parts[BM_SME_MAX_THREADS];
    double aux_parts[BM_SME_MAX_THREADS];
} walras_job;

static void walras_worker(void *ctx, uint32_t tid)
{
    walras_job *job = (walras_job *)ctx;
    const bm_econ_walras_params *p = job->params;
    uint32_t span = job->b1 - job->b0;
    uint32_t s = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    uint32_t e = job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    if (s >= e) return;

    uint32_t N = p->n_goods, H = p->n_households;
    uint32_t m = N - 1u;
    size_t hn = (size_t)H * N;
    int fixed_it = (p->flags & BM_ECON_WALRAS_FLAG_FIXED_ITERS) != 0u;
    double tol = p->tol == 0.0f ? 1e-6 : (double)p->tol;

    // Validate all inputs in [s, e) with strict NONFINITE > RANGE priority.
    uint32_t local_st = 0u;
    for (uint32_t b = s; b < e; b++) {
        const float *ab = job->alpha_in + (size_t)b * hn;
        const float *eb = job->endow_in + (size_t)b * hn;
        const float *sb = job->sigma_in + (size_t)b * H;
        uint32_t st_a = neon_check_finite_arr(ab, hn);
        uint32_t st_e = neon_check_finite_arr(eb, hn);
        uint32_t st_s = neon_check_finite_arr(sb, H);
        uint32_t st_p = job->p_init_in != NULL
                            ? neon_check_finite_arr(
                                  job->p_init_in + (size_t)b * N, N)
                            : 0u;
        local_st |= st_a | st_e | st_s | st_p;
        if ((st_a | st_e | st_s | st_p) != 0u) continue;

        double col_e[BM_ECON_WALRAS_MAX_GOODS];
        memset(col_e, 0, (size_t)N * sizeof(double));
        for (uint32_t h = 0u; h < H; h++) {
            if (!(sb[h] > 0.0f)) local_st |= ECON_ST_RANGE;
            double ra = 0.0, re = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                float av = ab[(size_t)h * N + j];
                float ev = eb[(size_t)h * N + j];
                if (av < 0.0f || ev < 0.0f) local_st |= ECON_ST_RANGE;
                ra += (double)av;
                re += (double)ev;
                col_e[j] += (double)ev;
            }
            if (!(ra > 0.0) || !(re > 0.0)) local_st |= ECON_ST_RANGE;
        }
        for (uint32_t j = 0u; j < N; j++) {
            if (!(col_e[j] > 0.0) || !isfinite(col_e[j]) ||
                !isfinite((float)col_e[j])) {
                local_st |= ECON_ST_RANGE;
            }
        }
        if (job->p_init_in != NULL) {
            const float *pi = job->p_init_in + (size_t)b * N;
            for (uint32_t j = 0u; j < N; j++) {
                if (!(pi[j] > 0.0f)) local_st |= ECON_ST_RANGE;
            }
        }
    }
    if (local_st != 0u) {
        st_or_atomic(&job->status, local_st);
        return;
    }

    double *J_red = (double *)malloc((size_t)m * m * sizeof(double));
    double *J_copy = (double *)malloc((size_t)m * m * sizeof(double));
    if (J_red == NULL || J_copy == NULL) {
        free(J_red);
        free(J_copy);
        st_or_atomic(&job->status, ECON_ST_MEMORY);
        return;
    }

    uint32_t max_it = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, aux_max = 0.0;

    for (uint32_t b = s; b < e; b++) {
        if (atomic_load_explicit(&job->status, memory_order_relaxed) != 0u) {
            break;
        }
        const float *ab = job->alpha_in + (size_t)b * hn;
        const float *eb = job->endow_in + (size_t)b * hn;
        const float *sb = job->sigma_in + (size_t)b * H;

        double E_agg[BM_ECON_WALRAS_MAX_GOODS];
        memset(E_agg, 0, (size_t)N * sizeof(double));
        for (uint32_t h = 0u; h < H; h++) {
            const float *eh = eb + (size_t)h * N;
            for (uint32_t j = 0u; j < N; j++) E_agg[j] += (double)eh[j];
        }

        double q[BM_ECON_WALRAS_MAX_GOODS];
        double q_try[BM_ECON_WALRAS_MAX_GOODS];
        double pv[BM_ECON_WALRAS_MAX_GOODS];
        double G[BM_ECON_WALRAS_MAX_GOODS];
        double Z[BM_ECON_WALRAS_MAX_GOODS];
        double G_try[BM_ECON_WALRAS_MAX_GOODS];
        double dq[BM_ECON_WALRAS_MAX_GOODS];

        if (job->p_init_in != NULL) {
            const float *pi = job->p_init_in + (size_t)b * N;
            double lref = log((double)pi[N - 1u]);
            for (uint32_t j = 0u; j < N; j++) {
                q[j] = log((double)pi[j]) - lref;
            }
            q[N - 1u] = 0.0;
        } else {
            for (uint32_t j = 0u; j < N; j++) q[j] = 0.0;
        }

        uint32_t it_used = 0u;
        double z_inf = 0.0;
        for (uint32_t it = 0u; it < p->max_iters; it++) {
            it_used = it + 1u;
            walras_eval(ab, eb, sb, E_agg, N, H, q, pv, G, Z, J_red);
            z_inf = 0.0;
            double g2 = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                double az = fabs(Z[j]);
                if (az > z_inf) z_inf = az;
                g2 += G[j] * G[j];
            }
            if (!fixed_it && z_inf <= tol) break;

            // Solve J_red * dq = -G_red
            for (uint32_t j = 0u; j < m; j++) dq[j] = -G[j];
            memcpy(J_copy, J_red, (size_t)m * m * sizeof(double));
            int ok = solve_lu_d(J_copy, dq, m);
            if (!ok) {
                // Regularized Levenberg-Marquardt (J^T J + mu I) dq = -J^T G
                double diag_max = 1e-6;
                for (uint32_t j = 0u; j < m; j++) {
                    double v = fabs(J_red[(size_t)j * m + j]);
                    if (v > diag_max) diag_max = v;
                }
                double mu = 1e-4 * diag_max * diag_max;
                for (uint32_t r = 0u; r < m; r++) {
                    double g_acc = 0.0;
                    for (uint32_t i = 0u; i < m; i++) {
                        g_acc -= J_red[(size_t)i * m + r] * G[i];
                    }
                    dq[r] = g_acc;
                    for (uint32_t c = 0u; c < m; c++) {
                        double acc = (r == c) ? mu : 0.0;
                        for (uint32_t i = 0u; i < m; i++) {
                            acc += J_red[(size_t)i * m + r] *
                                   J_red[(size_t)i * m + c];
                        }
                        J_copy[(size_t)r * m + c] = acc;
                    }
                }
                ok = solve_lu_d(J_copy, dq, m);
            }

            // Cap max log-price jump for numerical safety
            if (ok) {
                double dmax = 0.0;
                for (uint32_t j = 0u; j < m; j++) {
                    if (!isfinite(dq[j])) {
                        ok = 0;
                        break;
                    }
                    if (fabs(dq[j]) > dmax) dmax = fabs(dq[j]);
                }
                if (ok && dmax > 2.5) {
                    double sc_d = 2.5 / dmax;
                    for (uint32_t j = 0u; j < m; j++) dq[j] *= sc_d;
                }
            }

            int accepted = 0;
            if (ok) {
                double step = 1.0;
                for (uint32_t ls = 0u; ls < 12u; ls++) {
                    for (uint32_t j = 0u; j < m; j++) {
                        q_try[j] = q[j] + step * dq[j];
                    }
                    q_try[N - 1u] = 0.0;
                    walras_eval(ab, eb, sb, E_agg, N, H, q_try, pv, G_try, NULL,
                                NULL);
                    double g2_try = 0.0;
                    for (uint32_t j = 0u; j < N; j++) {
                        g2_try += G_try[j] * G_try[j];
                    }
                    if (isfinite(g2_try) && g2_try < g2 * (1.0 - 1e-4 * step)) {
                        memcpy(q, q_try, (size_t)N * sizeof(double));
                        accepted = 1;
                        break;
                    }
                    step *= 0.5;
                }
            }
            if (!accepted) {
                // Safeguarded log-tatonnement fallback step
                double zref = Z[N - 1u] / E_agg[N - 1u];
                for (uint32_t j = 0u; j < m; j++) {
                    double dz = Z[j] / E_agg[j] - zref;
                    if (dz > 1.0) dz = 1.0;
                    if (dz < -1.0) dz = -1.0;
                    q[j] += 0.25 * dz;
                }
                q[N - 1u] = 0.0;
            }
        }
        if (it_used > max_it) max_it = it_used;

        // Final evaluation at converged q
        walras_eval(ab, eb, sb, E_agg, N, H, q, pv, G, Z, NULL);
        z_inf = 0.0;
        double wlaw = 0.0;
        float *po = job->p_out + (size_t)b * N;
        float *zo = job->z_out + (size_t)b * N;
        int bad_out = 0;
        for (uint32_t j = 0u; j < N; j++) {
            float pf = (float)pv[j];
            float zf = (float)Z[j];
            if (!isfinite(pf) || !(pf > 0.0f) || !isfinite(zf)) {
                bad_out = 1;
                break;
            }
            po[j] = pf;
            zo[j] = zf;
            double az = fabs(Z[j]);
            if (az > z_inf) z_inf = az;
            wlaw += pv[j] * Z[j];
            if (job->want_stats) {
                tot += pv[j];
                double av = fabs(pv[j]);
                if (av > pk) pk = av;
                ssq_add_d(&sc, &ss, pv[j]);
            }
        }
        if (bad_out || !isfinite((float)z_inf) || !isfinite((float)fabs(wlaw))) {
            st_or_atomic(&job->status, ECON_ST_RANGE);
            continue;
        }
        if (job->stats_out != NULL) {
            job->stats_out[(size_t)b * 3u] = (float)z_inf;
            job->stats_out[(size_t)b * 3u + 1u] = (float)fabs(wlaw);
            job->stats_out[(size_t)b * 3u + 2u] = (float)it_used;
        }
        if (job->want_stats && z_inf > aux_max) aux_max = z_inf;
    }

    uint32_t prev =
        atomic_load_explicit(&job->max_iters_used, memory_order_relaxed);
    while (max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &job->max_iters_used, &prev, max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    job->tot_parts[tid] = tot;
    job->sc_parts[tid] = sc;
    job->ss_parts[tid] = ss;
    job->pk_parts[tid] = pk;
    job->aux_parts[tid] = aux_max;

    free(J_red);
    free(J_copy);
}

ECON_HIDDEN bm_status bm_econ_cpu_walras_range(
    const float *alpha_in, const float *endow_in, const float *sigma_in,
    const float *p_init_in, float *p_out, float *z_out, float *stats_out,
    const bm_econ_walras_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    walras_job job;
    memset(&job, 0, sizeof job);
    job.alpha_in = alpha_in;
    job.endow_in = endow_in;
    job.sigma_in = sigma_in;
    job.p_init_in = p_init_in;
    job.p_out = p_out;
    job.z_out = z_out;
    job.stats_out = stats_out;
    job.params = params;
    job.b0 = b0;
    job.b1 = b1;
    job.want_stats = (tot_out != NULL);
    atomic_init(&job.status, 0u);
    atomic_init(&job.max_iters_used, 0u);

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    job.parts = parts;
    if (parts <= 1u) walras_worker(&job, 0u);
    else bm_sme_pool_run(walras_worker, &job, parts);

    bm_status res =
        flags_to_status(atomic_load_explicit(&job.status, memory_order_relaxed));
    if (res != BM_OK) return res;

    if (iters_out != NULL) {
        *iters_out = atomic_load_explicit(&job.max_iters_used,
                                          memory_order_relaxed);
    }
    if (tot_out != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, am = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot_parts[t];
            ssq_merge_d(&sc, &ss, job.sc_parts[t], job.ss_parts[t]);
            if (job.pk_parts[t] > pk) pk = job.pk_parts[t];
            if (job.aux_parts[t] > am) am = job.aux_parts[t];
        }
        *tot_out = tot;
        *aux_out = am;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_econ_walras_f32(
    const float *alpha_in, const float *endow_in, const float *sigma_in,
    const float *p_init_in, float *p_out, float *z_out, float *stats_out,
    const bm_econ_walras_params *params, bm_econ_info *info)
{
    bm_status st = bm_econ_walras_params_check(params);
    if (st != BM_OK) return st;
    if (alpha_in == NULL || endow_in == NULL || sigma_in == NULL ||
        p_out == NULL || z_out == NULL) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_goods, H = params->n_households;
    size_t bhn = (size_t)B * H * N;
    size_t bn = (size_t)B * N;
    const econ_ptr_range outs[] = {
        {p_out, bn * sizeof(float)},
        {z_out, bn * sizeof(float)},
        {stats_out, stats_out != NULL ? (size_t)B * 3u * sizeof(float) : 0u},
    };
    const econ_ptr_range ins[] = {
        {alpha_in, bhn * sizeof(float)},
        {endow_in, bhn * sizeof(float)},
        {sigma_in, (size_t)B * H * sizeof(float)},
        {p_init_in, p_init_in != NULL ? bn * sizeof(float) : 0u},
    };
    if (check_ptr_overlaps(outs, 3u, ins, 4u)) return BM_ERR_ARG;

    uint32_t iters = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_econ_cpu_walras_range(
        alpha_in, endow_in, sigma_in, p_init_in, p_out, z_out, stats_out,
        params, 0u, B, info != NULL ? &iters : NULL, info != NULL ? &tot : NULL,
        info != NULL ? &aux : NULL, info != NULL ? &sc : NULL,
        info != NULL ? &ss : NULL, info != NULL ? &pk : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = iters;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = sc * sqrt(ss / (double)bn);
        info->output_peak = pk;
    }
    return BM_OK;
}
